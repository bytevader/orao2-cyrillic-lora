"""Replay ("keep your old habits") data to fix the side effects of the Cyrillic fine-tune.

Side effects seen after the first LoRA run (see docs/lora-rehearsal.md):
  1. summaries became longer than the requested limit (4/4 -> 1/4 within 40 words);
  2. some short answers to plain Latin questions (no script requested) came back in Cyrillic (2 of 35).
The first training set never showed the model "a plain Latin question gets a Latin answer" or "obey a word limit",
so those habits drifted. Replay data restores them: the prompts are ordinary Latin tasks and the answers are the
BASE model's own answers (served by orao2 on :8001, HTTP only, 2 requests at a time), kept only if they obey the
rule (Latin, plain, within the word limit). Because the targets are the model's own outputs this teaches no new
facts; it only anchors behaviour. Held-out dev prompts for both rules are written next to it.

    python -m srbench.replay_data                      # -> data/cyr_sft/replay.jsonl + dev_replay_compare.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from .compare import MAX_CONCURRENCY, MemoryLimit, detect_model, mem_used_fraction, script_ratio
from .sft_data import ROOT, Teacher, _msg, clean, contaminated, is_plain, lat_ok, run_all, test_prompt_keys, words
from .translit import cyr_to_lat

SNAPSHOT = next(iter((ROOT / ".hf-home" / "hub").glob("datasets--gordicaleksa--serbian-llm-eval-v1/snapshots/*")), ROOT)
QUESTION_FILES = ["nq_open_train_partial_0_87924_end.jsonl", "triviaqa_train_partial_0_138383_end.jsonl"]
LIMITS = [25, 30, 40, 40, 50]
SUM_TEMPLATES = ["Sažmi sledeći tekst u jednoj rečenici, najviše {n} reči.\n\nTekst: {p}",
                 "Sažmi tekst ispod u najviše {n} reči.\n\n{p}",
                 "Napiši kratak rezime sledećeg teksta (do {n} reči).\n\nTekst: {p}"]
QA_SUFFIXES = ["", "", "", " Odgovori kratko.", " Odgovori jednom rečenicom."]


def load_questions(n: int, seed: int) -> list[str]:
    qs: list[str] = []
    for name in QUESTION_FILES:
        for line in (SNAPSHOT / name).read_text(encoding="utf-8").splitlines():
            q = json.loads(line)["question"].strip().strip('"„“”')
            c, l = script_ratio(q)
            if 25 <= len(q) <= 150 and c == 0 and l > 15 and "http" not in q:
                qs.append(q if q[-1] in "?.!" else q + "?")
    qs = sorted(set(qs))
    random.Random(seed).shuffle(qs)
    return qs[:n]


def train_passages(data_dir: Path) -> tuple[list[str], list[str]]:
    """(train passages, dev passages) from the teacher cache, split exactly like the SFT data (by source id)."""
    split = {}
    for name in ("train", "dev"):
        for line in (data_dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            split[json.loads(line)["meta"]["src"]] = name
    out = {"train": [], "dev": []}
    for line in (data_dir / "teacher_cache.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["k"].startswith("passage|") and r["v"]:
            src = f"p{hashlib.sha1(r['v'].encode()).hexdigest()[:10]}"
            if src in split:
                out[split[src]].append(r["v"])
    return out["train"], out["dev"]


def valid_answer(ans: str, max_w: int) -> bool:
    return is_plain(ans) and lat_ok(ans, 3) and 1 <= words(ans) <= max_w


def build(teacher: Teacher, data_dir: Path, n_qa: int, n_dev_qa: int, n_sum: int, n_dev_sum: int, seed: int, concurrency: int, log=print):
    rng = random.Random(seed)
    stats = {"dropped": {}}

    def drop(why):
        stats["dropped"][why] = stats["dropped"].get(why, 0) + 1

    keys = test_prompt_keys(ROOT / "data")
    qs = load_questions(n_qa + n_dev_qa, seed)
    qa_train, qa_dev = qs[:n_qa], qs[n_qa:]
    tp, dp = train_passages(data_dir)
    rng.shuffle(tp); rng.shuffle(dp)
    tp, dp = tp[:n_sum], dp[:n_dev_sum]

    def qa_prompt(q):
        return q + rng.choice(QA_SUFFIXES)

    def sum_prompt(p):
        n = rng.choice(LIMITS)
        return rng.choice(SUM_TEMPLATES).format(n=n, p=cyr_to_lat(p)), n

    jobs, meta = [], []
    for split, group in (("train", qa_train), ("dev", qa_dev)):
        for q in group:
            pr = qa_prompt(q)
            jobs.append(("replay_qa", pr, pr, 120)); meta.append(("qa", split, pr, 60))
    for split, group in (("train", tp), ("dev", dp)):
        for p in group:
            pr, n = sum_prompt(p)
            jobs.append(("replay_sum", pr, pr, 200)); meta.append(("sum", split, pr, n))
    log(f"base-model calls: {len(jobs)}")
    answers = run_all(teacher, jobs, concurrency)
    train, dev_items = [], []
    for (kind, split, pr, limit), ans in zip(meta, answers):
        ans = clean(ans)
        if not valid_answer(ans, limit):
            drop(f"{kind}: base answer not Latin/plain/within {limit} words")
            continue
        if split == "train":
            ex = {"messages": _msg(pr, ans), "meta": {"type": f"replay_{kind}", "src": f"r{hashlib.sha1(pr.encode()).hexdigest()[:10]}", "want": "lat"}}
            if contaminated(ex, keys):
                drop("overlaps a test prompt"); continue
            train.append(ex)
        else:
            check = {"script": "lat", "min_words": 1, **({"max_words": limit} if kind == "sum" else {})}
            dev_items.append({"id": f"replaydev-{kind}-{len(dev_items):03d}", "cat": f"dev_default_{kind}", "prompt": pr, "check": check, "max_tokens": 200})
    return train, dev_items, stats


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--endpoint", default="http://127.0.0.1:8001/v1", help="the BASE model server (orao2)")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "cyr_sft")
    p.add_argument("--qa", type=int, default=320)
    p.add_argument("--dev-qa", type=int, default=60)
    p.add_argument("--sum", type=int, default=120)
    p.add_argument("--dev-sum", type=int, default=24)
    p.add_argument("--seed", type=int, default=4321)
    p.add_argument("--mem-limit", type=float, default=0.90)
    a = p.parse_args(argv)
    used = mem_used_fraction()
    print(f"memory used {used:.0%} (limit {a.mem_limit:.0%})")
    if used > a.mem_limit:
        print("memory above limit, not starting", file=sys.stderr)
        return 3
    model = detect_model(a.endpoint)
    teacher = Teacher(a.endpoint, model, a.data_dir / "replay_cache.jsonl", a.mem_limit)
    try:
        train, dev_items, stats = build(teacher, a.data_dir, a.qa, a.dev_qa, a.sum, a.dev_sum, a.seed, MAX_CONCURRENCY)
    except MemoryLimit as e:
        print(f"STOPPED: {e} (cached answers are kept; rerun resumes)", file=sys.stderr)
        return 3
    (a.data_dir / "replay.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8")
    (a.data_dir / "dev_replay_compare.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev_items), encoding="utf-8")
    print(f"replay train examples: {len(train)}  held-out dev items: {len(dev_items)} (model {model})")
    for why, n in sorted(stats["dropped"].items(), key=lambda x: -x[1]):
        print(f"  dropped {n} x {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
