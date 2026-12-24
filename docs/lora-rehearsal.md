# LoRA rehearsal on Vrabac2 (0.9B), 2026-12-13

Goal: learn the whole loop (data -> LoRA -> held-out test) on a small model before touching Orao2.
Vrabac2 has the same Qwen3.5 architecture as Orao2 (linear + full attention) and the same failure,
so it is a fair stand-in. Code: `srbench/lora_sft.py` (run inside `.venv-train`).

## Setup
- Data: `data/cyr_sft/train.jsonl` (1,680 synthetic examples, teacher qwen4). Dev: `dev_compare.jsonl` (215 prompts, never trained on).
- LoRA rank 16, lr 2e-4, 2 epochs, batch 8, bf16. About 3.5 minutes per run, GPU peak about 21 GB, host memory peak 69%.

## Results (single run each, greedy decoding)

| model | dev: asked Cyrillic | dev: asked Latin | real test set (`compare_sr.jsonl`, 101 items) | script category (6) |
|---|---|---|---|---|
| base Vrabac2 | 15/101 | 95/114 | 40/101 | 1/6 |
| LoRA attention layers only (4.9M params) | **101/101** | **112/114** | **50/101** | **6/6** |
| LoRA all layers (10.2M) | 100/101 | 107/114 | 40/101 | 5/6 |
| LoRA all layers + output head (14.2M) | 96/101 | 107/114 | not run | not run |

## What it teaches
- The behaviour was learnable with a small adapter and 1,680 examples. The lightest adapter was best here;
  the guess that output-head training is needed was not supported for this model (it has tied embeddings).
- Caution: one seed, small sets. 213 vs 207 on dev is a gap of 6 prompts. MCQ items (30 per set) moved by about
  3 either way, which is noise. Not shown: other abilities (knowledge, JSON, spelling) did not improve.
- The dev set is the same task family as the training data (same teacher, same topics), so it is the easy test.
  The real test set's `script` category (6 hand-written items) is the more honest signal.
- Training loss alone misleads: all-layers reached 0.17, attention-only 0.74, and the lower loss generalized worse.

## Lessons / traps hit on the way
1. **Tokenizer decoding.** Vrabac2's SRNA tokenizer writes Cyrillic as `<csta>` + Latin pieces + `<cend>` and
   converts back only when decoding. Decoding with `skip_special_tokens=True` silently produced Latin, so my
   first numbers (0/101 for the base AND the trained model) were wrong. Fixed in `decode_answer`.
   Orao2 uses the same scheme: see "The real run" below for what that means for its 0/101 over HTTP.
2. **Hidden downloads.** In transformers 5, `model.train()` tries to fetch precompiled kernels from the hub.
   The script avoids train mode (no dropout is used) so no unreviewed code is downloaded.
3. **Memory.** Batch 8 with the 248k-token vocabulary hit 92% host memory while both vLLM servers were up and the
   guard stopped the run. With qwen4 stopped the same run peaks at 69%.

## The real run: Orao2 (9B), attention-only LoRA, plain tokenizer

Training tokenization matters. Orao2's own SRNA tokenizer writes Cyrillic as `<csta>latin<cend>` and converts back
only when decoding. The vLLM server here tokenizes and decodes plainly (no markers), so it can never show that
Cyrillic. Training therefore uses `--tokenizer plain` (what the server does), and evaluation decodes like the server.
Check: local plain-mode eval of base Orao2 = 0/101 Cyrillic, 114/114 Latin, identical to the HTTP server's numbers.
(Local eval with the native SRNA tokenizer gives 14/101, so the model itself is weak but not zero at it.)

Setup: rank 16, lr 2e-4, 2 epochs, effective batch 8 (micro-batch 2 x 4 accumulation), 14.9M trainable parameters,
about 17 minutes, GPU peak 33.7 GB, host memory peak 37% (both vLLM containers stopped). Adapter: `results/lora/orao2_attn`.

| Orao2 | dev: asked Cyrillic | dev: asked Latin | real test set (101) | script (6) | summary (4) | pravopis (7) |
|---|---|---|---|---|---|---|
| base | 0/101 | 114/114 | 76/101 | 3/6 | 4/4 | 3/7 |
| + LoRA | **99/101** | 114/114 | 81/101 | **6/6** | **1/4** | 2/7 |

Side effects to watch: on 35 plain Latin questions with no script request, 2 were answered in Cyrillic after tuning (0 before). Also: three summaries now exceed the 40-word limit (43, 50, 51 words). Pravopis and JSON moved by
1 item each way (noise at this size). Gains elsewhere (facts, MCQ) are within noise. Single run, one seed.

Not done: the adapter is not served anywhere. vLLM needs either `--enable-lora` or a merged copy of the weights
(a compose change). The adapter must carry CC-BY-SA-4.0 (Orao2's licence) if you publish it.

## v2: fixing the side effects with replay data

Cause: the first training set never showed "a plain Latin question gets a Latin answer" or "obey a word limit".
Fix (`srbench/replay_data.py`): 392 extra examples (312 short Latin Q&A, 80 length-limited summaries) whose answers are
the BASE model's own, kept only if Latin, plain and within the limit; plus held-out checks for both rules
(`data/cyr_sft/dev_replay_compare.jsonl`, 78 items). Retrained on 2,072 examples (518 steps, 19 minutes).

| Orao2 | base | v1 (no replay) | v2 (with replay) |
|---|---|---|---|
| dev: asked Cyrillic | 0/101 | 99/101 | 97/101 |
| dev: asked Latin | 114/114 | 114/114 | 114/114 |
| default-behaviour dev (Latin Q&A 60, limited summaries 18) | 78/78 | 71/78 (QA 59/60, sum 12/18) | 77/78 (QA 60/60, sum 17/18) |
| real test set (101) | 76 | 81 | 80 |
| of which script (6) / summary (4) | 3 / 4 | 6 / 1 | 6 / 4 |
| plain Latin questions answered in Cyrillic, of 35 | 0 | 2 | 0 |
| document tests, text parts (52) | 48 | 46 | 50 |

Cost of the fix: 2 points on the Cyrillic dev set. Other categories stay within 1 item of each other (noise).
Remaining misses in v2: one doc_script item and one txt_lat item. Single run per model; Cyrillic spelling not measured.
