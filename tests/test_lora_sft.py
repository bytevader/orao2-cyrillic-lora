"""Offline tests for the pure parts of srbench.lora_sft (no torch, no model)."""

import random

from srbench import lora_sft as L


class FakeTok:
    """Characters as ids; chat template mimics Qwen's layout with thinking switched off."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        assert tokenize is False and enable_thinking is False
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def convert_tokens_to_ids(self, t):
        return 1

    def decode(self, ids, skip_special_tokens=False):
        self.skip = skip_special_tokens
        return "".join(chr(i) for i in ids)


def test_encode_masks_prompt_and_trains_on_answer_and_end_token():
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
    ids, labels = L.encode_example(FakeTok(), msgs, 500)
    assert len(ids) == len(labels)
    answer = [ord(c) for c in "ok" + L.STOP]
    n_prompt = len(ids) - len(answer) - 1  # the trailing newline is not part of the loss
    assert labels[:n_prompt] == [-100] * n_prompt
    assert labels[n_prompt:n_prompt + len(answer)] == answer
    assert labels[-1] == -100


def test_encode_drops_too_long_examples():
    msgs = [{"role": "user", "content": "x" * 100}, {"role": "assistant", "content": "y"}]
    assert L.encode_example(FakeTok(), msgs, 50) is None


def test_decode_answer_cuts_at_end_token_and_keeps_markers():
    tok = FakeTok()
    tok.convert_tokens_to_ids = lambda t: 0
    assert L.decode_answer(tok, [104, 105, 0, 120, 121]) == "hi"
    assert L.decode_answer(tok, [104, 105]) == "hi"
    assert tok.skip is False  # srna mode keeps marker tokens so the tokenizer can transliterate back
    L.decode_answer(tok, [104, 105], "plain")
    assert tok.skip is True  # plain mode = what a vLLM server does


def test_lr_schedule_warms_up_then_decays():
    peak, total = 1e-3, 100
    assert L.lr_at(0, total, peak) < L.lr_at(9, total, peak) <= peak
    assert L.lr_at(10, total, peak) > L.lr_at(60, total, peak) > L.lr_at(99, total, peak) >= 0.1 * peak - 1e-12


def test_batches_cover_every_row_once():
    rows = [([1] * n, [1] * n) for n in (3, 9, 4, 7, 5, 8, 2)]
    out = L.batches(rows, 3, random.Random(0))
    flat = [r for b in out for r in b]
    assert sorted(map(lambda r: len(r[0]), flat)) == sorted(len(r[0]) for r in rows)
    assert all(len(b) <= 3 for b in out)


def test_target_sets_nest():
    assert set(L.TARGETS["attn"]) < set(L.TARGETS["all"]) < set(L.TARGETS["all+head"])
