# What we did, and what it teaches (2026-12-13)

A walkthrough for learning how to improve a model. Numbers come from saved runs in `results/`; nothing here is estimated unless marked.

## The loop in one picture

```
measure  ->  find a failure  ->  find its real cause  ->  make training data  ->  small fine-tune  ->  re-measure on held-out data
```

The order matters. Most of the work was the first three steps and the last one; the training itself took 17 minutes.

## 1. Measure first (before touching the model)

- Built a test: `data/compare_sr.jsonl`, 101 items (41 hand-written Serbian items with automatic checks, 60 multiple-choice from public sets), run over HTTP against two servers (`srbench/compare.py`).
- Result: qwen4 (a much larger general model) 88/101, Orao2 (9B Serbian assistant) 77/101. On the 60 multiple-choice items they were close: 50 vs 48.
- Lesson: a test that checks answers automatically is what lets you *prove* an improvement later. Without it, "it feels better" is all you have.

## 2. Find a failure worth fixing

Through my vLLM server, Orao2 never wrote Cyrillic when asked to (0 of 5 on the original script items, 0/101 on the later bigger set), and prompt tricks (Cyrillic instruction, an example, a system prompt, forcing the first word) all failed. Part of that was my setup, not the model: see section 3. With its own tokenizer it gets 14/101, all of them on the 30 requests that were themselves written in Cyrillic (0/71 when the request is in Latin).

Failures come in three kinds, and each has a different fix:

| kind | example | fix |
|---|---|---|
| behaviour (it can, but doesn't) | answers Latin when asked for Cyrillic | fine-tune on examples (this project) |
| knowledge (it doesn't know) | wrong facts | more or better data, much harder |
| efficiency (it works but is costly) | Cyrillic uses 1.8x the tokens of Latin | tokenizer change, not fine-tuning |

## 3. Find the real cause (the most valuable detour)

Two traps, both found by checking instead of assuming:

1. **Tokenizer.** Orao2's own tokenizer writes Cyrillic as `<csta>` + Latin pieces + `<cend>` and converts back when decoding. The vLLM server here decodes plainly, so it can never show that Cyrillic. Locally with the native tokenizer Orao2 reaches 14/101; through the server 0/101. Training must match what the server does (plain tokens), or the result would never appear to users.
2. **My own evaluation bug.** On the small practice model (Vrabac2) my first numbers said "training did nothing" (0/101 before and after). The model was writing Cyrillic correctly, but my decoding threw the marker tokens away. Lesson: when a result looks too bad, test the measuring tool before blaming the model. I found it by printing the raw token ids.

## 4. Make training data (`srbench/sft_data.py`)

- Teacher: qwen4, over HTTP, 2 requests at a time. First attempt used factual questions; the pilot kept 4 of 20 because the teacher's facts were often wrong. Switched to tasks that do not need facts: write a short passage, then summarise it, title it, or list keywords.
- Latin versions are made by an exact converter (`translit.py`), never by the model, so both scripts carry identical content.
- Each text becomes several examples: Latin input asking for Cyrillic, Cyrillic input asking for Latin, same-script cases, plus plain conversion tasks.
- Filters on every example: script check, plain text only, length, ekavian-only, and no overlap with your test prompts. 1,680 train and 318 dev examples; dev is split by source text so nothing leaks.

## 5. Fine-tune with LoRA (`srbench/lora_sft.py`)

- LoRA trains small add-on matrices instead of all 9B weights: 14.9M trainable parameters (0.17%), saved as a 60 MB adapter.
- Rehearsal first on a 0.9B model (Vrabac2), which has the same architecture and the same failure. Cheap mistakes happen there: a memory stop at 92%, a hidden download that I blocked, the decoding bug.
- Rehearsal comparison of how many layers to train: attention only (4.9M) beat all layers (10.2M) and all layers plus output head (14.2M). The lower training loss of the bigger runs came from memorising the training texts and did not generalise. One seed each, so treat the ordering as a hint.
- Real run on Orao2: 2 epochs, effective batch 8 (micro-batch 2 with accumulation 4 to save memory), 17 minutes, GPU peak 33.7 GB.

## 6. Re-measure on data the model never saw

| Orao2 | before | after |
|---|---|---|
| held-out dev, asked for Cyrillic | 0/101 | **99/101** |
| held-out dev, asked for Latin | 114/114 | 114/114 |
| hand-written script items (real test) | 3/6 | **6/6** |
| whole 101-item real test | 76/101 | 81/101 |
| summaries (limit 40 words) | 4/4 | **1/4** |

Reading it honestly:
- The target behaviour is fixed on data the model never saw, and it transferred to the hand-written items.
- The overall +5 is within noise at this size (single run, small sets). Do not present it as "better overall".
- Side effect: three summaries now exceed the 40-word limit. Training changed answer length, which nobody asked for. This is the usual cost of fine-tuning: it moves things you did not aim at, which is why you re-run the *whole* test, not just the target.
- Second side effect: on 35 plain Latin questions with no script request in the real test set, 2 were now answered in Cyrillic (facts-03, facts-07; 0 before). Mild, but the model now sometimes picks Cyrillic by default for short factual answers.
- The Cyrillic itself has small slips (for example "компютера"); the checks measure the script, not spelling quality. The teacher's text carries those slips into the training data.

## 6b. Fixing the side effects (v2)

Both side effects came from what the training set did not contain. The fix is **replay data**: 392 ordinary Latin tasks (short questions, word-limited summaries) answered by the *original* model, kept only if they obey the rule. Retraining with them: summaries 4/4 again, unasked-Cyrillic 0 of 35, document tests 50/52 (base 48), at a cost of 2 points on the Cyrillic dev set (99 to 97 of 101). See `docs/lora-rehearsal.md` for the full table. Lesson: when training shifts something you did not aim at, add examples of the behaviour you want to keep, then measure it with a held-out check written for that behaviour.

## 7. Safety habits that paid off

Memory guard that aborts above 90% (it fired once, correctly); separate environment for training; no unreviewed downloaded code; server configuration changes were made one at a time and backed up.

## What to learn next

1. Repeat the run with 2 or 3 seeds to see how much the numbers move by chance.
2. Use real Serbian text instead of qwen4's text so the Cyrillic spelling improves too.
3. Decide how to serve it: vLLM with `--enable-lora` or a merged copy of the weights (a compose change).

Files: `srbench/compare.py`, `srbench/sft_data.py`, `srbench/lora_sft.py`, `docs/lora-rehearsal.md`, `results/lora/`.
