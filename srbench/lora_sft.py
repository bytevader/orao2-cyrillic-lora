"""Small, readable LoRA fine-tuning + evaluation loop (no Trainer, so every step is visible).

Runs in the separate training environment (`.venv-train`: torch, transformers, peft). It LOADS A MODEL IN
THIS PROCESS, so it has its own safety rails: a host-memory guard (aborts above --mem-limit, default 90%),
no container is touched, and the vLLM servers are only ever used by other scripts over HTTP.

    .venv-train/bin/python -m srbench.lora_sft eval  --model procesaur/Vrabac2 --out results/lora/base
    .venv-train/bin/python -m srbench.lora_sft train --model procesaur/Vrabac2 --out results/lora/run1 --target all
    .venv-train/bin/python -m srbench.lora_sft eval  --model procesaur/Vrabac2 --adapter results/lora/run1 --out results/lora/run1_eval

`eval` generates greedily (thinking off, like the servers) for the held-out dev prompts and scores them with
the same script checks as ``srbench.compare``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

from .compare import ROOT, MemoryLimit, mem_used_fraction, run_check

TARGETS = {  # names are suffixes of module names in the Qwen3.5-style architecture (linear + full attention, MLP)
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"],
    "all+head": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj", "lm_head"],
}
DEFAULT_DEV = ROOT / "data" / "cyr_sft" / "dev_compare.jsonl"
DEFAULT_TRAIN = ROOT / "data" / "cyr_sft" / "train.jsonl"
STOP = "<|im_end|>"


def guard(limit: float) -> None:
    used = mem_used_fraction()
    if used > limit:
        raise MemoryLimit(f"host memory {used:.0%} > {limit:.0%}")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def prompt_text(tok, messages: list[dict]) -> str:
    """Exactly what the servers send: chat template, generation prompt, thinking switched off."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode_example(tok, messages: list[dict], max_len: int):
    """(input_ids, labels) with the loss only on the assistant answer (+ end token). None if too long."""
    prompt = tok(prompt_text(tok, messages[:-1]), add_special_tokens=False)["input_ids"]
    answer = tok(messages[-1]["content"] + STOP + "\n", add_special_tokens=False)["input_ids"]
    ids = prompt + answer
    if len(ids) > max_len:
        return None
    return ids, [-100] * len(prompt) + answer[:-1] + [-100]  # the trailing "\n" is not trained on


def batches(rows: list[tuple], batch_size: int, rng: random.Random):
    """Length-bucketed batches (less padding), shuffled each epoch."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]) + rng.random())
    chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(chunks)
    return [[rows[i] for i in c] for c in chunks]


def collate(batch, pad_id: int, device):
    import torch
    n = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, :len(i)], lab[k, :len(l)], att[k, :len(i)] = torch.tensor(i), torch.tensor(l), 1
    return ids.to(device), lab.to(device), att.to(device)


def lr_at(step: int, total: int, peak: float, warmup: int = 10) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup))))


def load_tokenizer(model_id: str, mode: str):
    """'srna' = the model's own tokenizer class (Cyrillic written as <csta>latin<cend>, trust_remote_code).
    'plain' = tokenizer.json only, i.e. what a vLLM server without the custom class does: Cyrillic is ordinary tokens
    and decoding is a plain decode (skip_special_tokens=True), so what the model learns is what the server returns."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    if mode == "srna":
        return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    from huggingface_hub import snapshot_download
    path = snapshot_download(model_id, allow_patterns=["tokenizer*", "*.jinja", "special_tokens_map.json", "added_tokens.json"])
    tok = PreTrainedTokenizerFast.from_pretrained(path)
    if not tok.chat_template:
        tok.chat_template = (Path(path) / "chat_template.jinja").read_text(encoding="utf-8")
    return tok


def load(model_id: str, adapter: str | None, tok_mode: str = "srna"):
    import torch
    from transformers import AutoModelForCausalLM
    tok = load_tokenizer(model_id, tok_mode)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.to("cuda")


def decode_answer(tok, new_ids, mode: str = "srna") -> str:
    """Decode generated ids, cutting at the end token.

    srna mode must NOT use ``skip_special_tokens=True``: the SRNA tokenizer writes Cyrillic as <csta>latin<cend> and
    converts back only while decoding, so dropping the markers first turns every Cyrillic answer into Latin
    (this bug made the first Vrabac2 numbers wrong). plain mode is a normal decode, like a vLLM server does.
    """
    ids = new_ids.tolist() if hasattr(new_ids, "tolist") else list(new_ids)
    end = tok.convert_tokens_to_ids(STOP)
    if end in ids:
        ids = ids[:ids.index(end)]
    if mode == "plain":
        return tok.decode(ids, skip_special_tokens=True).strip()
    return tok.decode(ids, skip_special_tokens=False).replace("<|endoftext|>", "").strip()


# --------------------------------------------------------------------------- train


def cmd_train(a) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    guard(a.mem_limit)
    random.seed(a.seed); torch.manual_seed(a.seed)
    tok, model = load(a.model, None, a.tokenizer)
    raw = read_jsonl(Path(a.data))
    if a.max_examples:
        random.Random(a.seed).shuffle(raw)
        raw = raw[:a.max_examples]
    rows = [e for e in (encode_example(tok, r["messages"], a.max_len) for r in raw) if e]
    print(f"{len(rows)}/{len(raw)} examples fit in {a.max_len} tokens; target={a.target}, rank={a.rank}, lr={a.lr}, epochs={a.epochs}")
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=TARGETS[a.target], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    rng = random.Random(a.seed)
    micro = max(1, a.batch_size // a.grad_accum)           # sequences per forward pass; the effective batch stays batch_size
    steps_per_epoch = math.ceil(len(rows) / (micro * a.grad_accum))
    total = steps_per_epoch * a.epochs
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    # No model.train(): in transformers 5 it triggers a download of precompiled hub "kernels" (code we have not
    # reviewed). The model has no dropout besides LoRA's (set to 0), so eval mode computes the same thing.
    log, step, t0 = [], 0, time.time()
    for ep in range(a.epochs):
        chunks = batches(rows, micro, rng)
        for k in range(0, len(chunks), a.grad_accum):
            group, step_loss = chunks[k:k + a.grad_accum], 0.0
            n_tok = sum(sum(1 for x in l if x != -100) for c in group for _, l in c) or 1
            for c in group:
                guard(a.mem_limit)
                ids, lab, att = collate(c, pad, "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=ids, attention_mask=att).logits
                # token-weighted loss over the whole accumulation group (same as one big batch)
                loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100, reduction="sum") / n_tok
                loss.backward()
                step_loss += loss.item()
                del logits, loss
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, a.lr)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            log.append({"step": step, "epoch": ep + 1, "loss": round(step_loss, 4)})
            if step % 10 == 0 or step == total:
                recent = sum(x["loss"] for x in log[-10:]) / len(log[-10:])
                print(f"step {step}/{total} ep {ep + 1} loss {recent:.3f}  host {mem_used_fraction():.0%}  gpu peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB  {time.time() - t0:.0f}s", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    (out / "train_log.json").write_text(json.dumps({"args": vars(a), "log": log, "seconds": round(time.time() - t0), "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}, indent=1))
    print(f"saved adapter to {out}")
    return 0


# --------------------------------------------------------------------------- eval


def cmd_eval(a) -> int:
    import torch
    guard(a.mem_limit)
    tok, model = load(a.model, a.adapter, a.tokenizer)
    model.eval()
    tok.padding_side = "left"
    items = read_jsonl(Path(a.data))[:a.limit or None]
    rows, t0 = [], time.time()
    for s in range(0, len(items), a.batch_size):
        guard(a.mem_limit)
        chunk = items[s:s + a.batch_size]
        texts = [prompt_text(tok, ([{"role": "system", "content": it["system"]}] if it.get("system") else []) + [{"role": "user", "content": it["prompt"]}]) for it in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id or 0)
        for it, o in zip(chunk, out):
            resp = decode_answer(tok, o[enc.input_ids.shape[1]:], a.tokenizer)
            ok, why = run_check(it["check"], resp)
            rows.append({"id": it["id"], "cat": it["cat"], "ok": ok, "why": why, "response": resp})
        print(f"  {len(rows)}/{len(items)}  host {mem_used_fraction():.0%}  {time.time() - t0:.0f}s", flush=True)
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "raw.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lines = [f"model {a.model}" + (f" + adapter {a.adapter}" if a.adapter else " (base)"), ""]
    for cat in sorted({r["cat"] for r in rows}):
        sub = [r for r in rows if r["cat"] == cat]
        lines.append(f"{cat}: {sum(r['ok'] for r in sub)}/{len(sub)}")
    lines.append(f"ALL: {sum(r['ok'] for r in rows)}/{len(rows)}")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--mem-limit", type=float, default=0.90)
        s.add_argument("--seed", type=int, default=1234)
        s.add_argument("--tokenizer", choices=["srna", "plain"], default="srna", help="plain = what a vLLM server does (see load_tokenizer)")
    t = sub.choices["train"]
    t.add_argument("--data", default=str(DEFAULT_TRAIN))
    t.add_argument("--target", choices=list(TARGETS), default="all")
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--batch-size", type=int, default=8, help="effective batch (sequences per optimizer step)")
    t.add_argument("--grad-accum", type=int, default=1, help="split each step into this many forward passes to save memory")
    t.add_argument("--max-len", type=int, default=768)
    t.add_argument("--max-examples", type=int, default=0)
    e = sub.choices["eval"]
    e.add_argument("--data", default=str(DEFAULT_DEV))
    e.add_argument("--adapter")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--batch-size", type=int, default=16)
    e.add_argument("--max-new-tokens", type=int, default=160)
    a = p.parse_args(argv)
    try:
        return cmd_train(a) if a.cmd == "train" else cmd_eval(a)
    except MemoryLimit as ex:
        print(f"STOPPED by memory guard: {ex}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
