# Teaching Orao2 to answer in Cyrillic on request

A small LoRA fine-tune of [Orao2](https://huggingface.co/procesaur/Orao2), an open 9B Serbian model by Mihailo Škorić. This is a learning project: the scripts, the data and the raw results are all here, including the parts that went wrong.

It started with [Mihailo's post announcing Orao2](https://www.linkedin.com/posts/mihailos_tu-je-i-orao2-zvani%C4%8Dno-pole%C4%87e-danas-ako-share-7532443497203847168-Bpu5/), which said the model still needed more detailed testing.

## The problem

Ask Orao2 in Latin script to "answer in Cyrillic" and it answers in Latin: 0 of 71 held-out requests, with its own Srna tokenizer. When the request is itself written in Cyrillic, it succeeds on 14 of 30.

Part of what I first measured was my own setup. My vLLM server did not use the Srna tokenizer, which is what turns Orao2's internal markers back into Cyrillic, so through that server the score was 0 of 101.

## Results

All numbers are measured the way that server works (plain tokenization). One run per model, greedy decoding.

| Test | Orao2 | v1 | v2 (final) |
|---|---|---|---|
| Held-out requests for Cyrillic | 0/101 | 99/101 | **97/101** |
| Held-out requests for Latin | 114/114 | 114/114 | 114/114 |
| Hand-written script items | 3/6 | 6/6 | 6/6 |
| Summaries within 40 words | 4/4 | 1/4 | 4/4 |
| Plain Latin questions answered in Cyrillic (lower is better) | 0/35 | 2/35 | 0/35 |
| Full 101-item Serbian test | 76 | 81 | 80 |

v1 fixed the script but broke two habits. v2 adds 392 "replay" examples, which are ordinary tasks with the original model's own answers, and that restored both.

What this does **not** show:

- That the model is better overall. 76 to 80 is within noise for a test this size.
- That the Cyrillic is spelled correctly. The checks only measure which script was used, and I have seen small slips.
- That image input still works as before. It was not tested after training.

## Data

| File in `data/cyr_sft/` | What it is |
|---|---|
| `train_v2.jsonl` | 2,072 training examples for the final run (`train.jsonl` + `replay.jsonl`) |
| `train.jsonl` | 1,680 script-switching examples, used for v1 |
| `replay.jsonl` | 392 ordinary tasks answered by the original Orao2 |
| `dev_compare.jsonl` | 215 held-out requests, split from training by source text |
| `dev_replay_compare.jsonl` | 78 held-out checks for default behaviour |
| `dev.jsonl`, `stats.md` | Held-out examples with target answers, and counts by type |
| `teacher_cache.jsonl`, `replay_cache.jsonl` | Raw model answers, so the data can be rebuilt without asking again |

The training text is synthetic. A Qwen4 35B model wrote it in Cyrillic, and `srbench/translit.py` made every Latin version, so both scripts carry the same content. It contains some noise, such as stray English words inside Serbian sentences.

The wider tests are `data/compare_sr.jsonl` (101 items) and `data/compare_docs*_sr.jsonl` (questions about public Serbian documents, with page images in `data/docs_img/`).

## Run it

The training and evaluation scripts load the full model. Training peaked at 33.6 GB of GPU memory and took 19 minutes on an ASUS GX10 (128 GB unified memory). Both stop if host memory use passes 90%.

```bash
python -m venv .venv-train && . .venv-train/bin/activate
pip install -r requirements-train.txt

# train the final version
python -m srbench.lora_sft train --model procesaur/Orao2 --tokenizer plain --target attn \
  --data data/cyr_sft/train_v2.jsonl --batch-size 8 --grad-accum 4 --out results/lora/my_run

# score it on the held-out requests
python -m srbench.lora_sft eval --model procesaur/Orao2 --tokenizer plain \
  --adapter results/lora/my_run --out results/lora/my_run_dev
```

Leave out `--adapter` to score the original model. Use `--tokenizer srna` to score it with its own tokenizer.

Rebuilding the data needs two OpenAI-compatible servers, a teacher on port 8000 and the original Orao2 on port 8001:

```bash
python -m srbench.sft_data
hf download gordicaleksa/serbian-llm-eval-v1 --repo-type dataset --cache-dir .hf-home/hub
python -m srbench.replay_data
```

Tests need no model or server: `pip install pytest && python -m pytest`.

## Layout

- `srbench/`: data builders (`sft_data.py`, `replay_data.py`), training and evaluation (`lora_sft.py`), scoring and HTTP comparison (`compare.py`), script conversion (`translit.py`)
- `results/lora/`: raw answers and scores for every Orao2 number above, plus the training logs
- `results/compare/full/`: the first comparison of Orao2 with a larger general model (77 vs 88 of 101)
- `docs/what-we-did.md`: the whole process as a walkthrough
- `docs/lora-rehearsal.md`: the practice run on a 0.9B model, and the detailed tables

The trained adapter is not in this repository.

## Credits and licences

- **Orao2** by Mihailo Škorić, CC-BY-SA-4.0. Its development was funded by the Science Fund of the Republic of Serbia through the TESLA project. An adapter trained from it has to carry the same licence and credit.
- **Vrabac2**, the small model used for practice, Apache-2.0.
- **Questions** in `replay.jsonl` and 30 items of `compare_sr.jsonl` come from [serbian-llm-eval](https://huggingface.co/datasets/gordicaleksa/serbian-llm-eval-v1) by Aleksa Gordić (Apache-2.0), which translates existing English datasets including Natural Questions, TriviaQA and ARC.
- **OZ eval** items, 30 of `compare_sr.jsonl`, come from [datatab/serbian-llm-benchmark](https://huggingface.co/datasets/datatab/serbian-llm-benchmark) (CC-BY-SA-4.0).
- **Code** in this repository: Apache-2.0, see `LICENSE`. **Data** in `data/`: CC-BY-SA-4.0, except where a source above says otherwise.

The code and data were made with the help of an AI coding assistant.
