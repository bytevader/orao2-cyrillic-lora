"""Offline tests for srbench.sft_data (no real teacher: a fake OpenAI-style HTTP server)."""

import json
import random
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from srbench import sft_data as S
from srbench.translit import cyr_to_lat

PASSAGE = ("Дунав је друга најдужа река у Европи и важан је пловни пут. "
           "Кроз Србију тече више стотина километара и пролази поред Новог Сада и Београда. "
           "Реку користе бродови, рибари и туристи током целе године.")


def test_cyr_ok_and_lat_ok():
    assert S.cyr_ok("Ово је сасвим обична реченица.")
    assert not S.cyr_ok("Ovo je obična rečenica.")
    assert not S.cyr_ok("Ово је реченица са latin речима и још latin слова ovde")
    assert S.lat_ok("Ovo je obična rečenica.")
    assert not S.lat_ok("Ovo je obična реченица.")  # any Cyrillic fails a Latin target
    assert not S.cyr_ok("Да")  # too short to count as evidence


def test_is_plain_rejects_formatting():
    assert S.is_plain("Једна обична реченица.")
    for bad in ["- ставка", "**наслов**", "ред један\nред два", "", "<think>x</think>"]:
        assert not S.is_plain(bad), bad


def test_ijekavian_filter():
    assert S.IJEKAVIAN.search("Mlijeko je zdravo")
    assert S.IJEKAVIAN.search("bilo je to prije rata")
    assert not S.IJEKAVIAN.search("Mleko je zdravo, a pre rata je bilo drugačije")
    assert not S.IJEKAVIAN.search("Dijana voli dijalekt")


def test_variants_cover_both_directions_and_scripts_match_targets():
    rng = random.Random(1)
    ex = S.variants(rng, "sum", "p1", f"Сажми.\n\nТекст: {PASSAGE}", "Дунав је важна река.")
    assert len(ex) == 4
    types = {e["meta"]["type"] for e in ex}
    assert {"sum_req_cyr", "sum_req_lat"} <= types
    for e in ex:
        assert S.validate_example(e), e["meta"]
    req_cyr = next(e for e in ex if e["meta"]["type"] == "sum_req_cyr")
    # Latin input asking for Cyrillic: the passage inside the prompt is Latin, the target Cyrillic
    assert S.script_ratio(req_cyr["messages"][-2]["content"])[0] == 0
    assert S.cyr_ok(req_cyr["messages"][-1]["content"])
    req_lat = next(e for e in ex if e["meta"]["type"] == "sum_req_lat")
    assert S.lat_ok(req_lat["messages"][-1]["content"])


def test_latin_versions_are_exact_transliteration():
    rng = random.Random(2)
    ex = S.passage_examples(rng, "p1", PASSAGE, {})
    to_lat = next(e for e in ex if e["meta"]["type"] == "tr_to_lat")
    assert to_lat["messages"][-1]["content"] == cyr_to_lat(PASSAGE)
    to_cyr = next(e for e in ex if e["meta"]["type"] == "tr_to_cyr")
    assert to_cyr["messages"][-1]["content"] == PASSAGE
    assert cyr_to_lat(PASSAGE) in to_cyr["messages"][-2]["content"]


def test_validate_example_catches_wrong_script():
    bad = {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "Ovo je latinica."}],
           "meta": {"want": "cyr"}}
    assert not S.validate_example(bad)


def test_split_is_stable_and_by_source():
    srcs = [f"s{i}" for i in range(400)]
    dev = S.split_sources(srcs, 0.15, 7)
    assert 30 < len(dev) < 90
    assert S.split_sources(srcs[:200], 0.15, 7) == {s for s in dev if s in set(srcs[:200])}  # adding data never moves old items


def test_contamination_check(tmp_path):
    (tmp_path / "compare_x.jsonl").write_text(json.dumps({"id": "a", "prompt": "Koji je glavni grad Srbije?"}) + "\n")
    keys = S.test_prompt_keys(tmp_path)
    ex = {"messages": [{"role": "user", "content": "koji je glavni grad srbije"}, {"role": "assistant", "content": "x"}]}
    assert S.contaminated(ex, keys)
    ex["messages"][0]["content"] = "Nešto sasvim drugo"
    assert not S.contaminated(ex, keys)


def test_real_test_prompts_are_loaded_from_repo():
    assert len(S.test_prompt_keys(S.ROOT / "data")) > 100


def test_dev_items_have_script_checks(tmp_path):
    rng = random.Random(3)
    ex = S.variants(rng, "write", "w1", "Напиши две реченице о теми: Дунав.", "Дунав је река. Тече кроз Србију.")
    items = S.to_compare_items(ex)
    assert items and all(it["check"]["script"] in ("cyr", "lat") for it in items)
    for it in items:
        assert it["prompt"]
        want_cyr = it["check"]["script"] == "cyr"
        # a response in the wanted script passes the real checker, the wrong one fails
        from srbench.compare import run_check
        good = "Дунав је река. Тече кроз Србију." if want_cyr else "Dunav je reka. Teče kroz Srbiju."
        bad = "Dunav je reka. Teče kroz Srbiju." if want_cyr else "Дунав је река. Тече кроз Србију."
        assert run_check(it["check"], good)[0] and not run_check(it["check"], bad)[0]


# ---- end to end against a fake teacher


class _Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "fake"}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = req["messages"][-1]["content"]
        if "пасус" in prompt:
            text = PASSAGE
        elif "Наведи три кључне" in prompt:
            text = "Дунав, река, брод"
        elif "наслов" in prompt:
            text = "Дунав и пловидба"
        elif "Сажми" in prompt:
            text = "Дунав је значајна река кроз Србију."
        else:
            text = "Ово је кратак одговор о теми, написан ћирилицом."
        body = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                           "usage": {"completion_tokens": 5}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


@pytest.fixture()
def fake_url():
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_build_end_to_end_and_resume(fake_url, tmp_path):
    t = S.Teacher(fake_url, "fake", tmp_path / "cache.jsonl", mem_limit=1.0)
    examples, stats = S.build(t, n_passages=3, n_prompts=4, seed=5, concurrency=2, log=lambda *_: None)
    assert examples and all(S.validate_example(e) for e in examples)
    train, dev, items = S.write_outputs(tmp_path / "out", examples, stats, 5, 0.3, fake_url, "fake")
    assert len(train) + len(dev) == len(examples)
    assert not ({e["meta"]["src"] for e in train} & {e["meta"]["src"] for e in dev})
    assert (tmp_path / "out" / "stats.md").read_text().startswith("# Cyrillic/Latin SFT data")
    # rerun with only the cache: no HTTP needed
    calls_before = len((tmp_path / "cache.jsonl").read_text().splitlines())
    t2 = S.Teacher("http://127.0.0.1:1/v1", "fake", tmp_path / "cache.jsonl", mem_limit=1.0)
    again, _ = S.build(t2, n_passages=3, n_prompts=4, seed=5, concurrency=2, log=lambda *_: None)
    assert len(again) == len(examples)
    assert len((tmp_path / "cache.jsonl").read_text().splitlines()) == calls_before


def test_memory_guard_stops_teacher(fake_url, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "mem_used_fraction", lambda: 0.95)
    t = S.Teacher(fake_url, "fake", tmp_path / "c.jsonl", mem_limit=0.90)
    with pytest.raises(S.MemoryLimit):
        S.run_all(t, [("passage", "x", "пасус", 50)], 2)
    assert not (tmp_path / "c.jsonl").exists()


def test_concurrency_is_capped():
    t = type("T", (), {"get": lambda self, *a: "x", "stop": threading.Event()})()
    assert S.run_all(t, [("a", "b", "c")] * 3, concurrency=50) == ["x"] * 3
    assert S.MAX_CONCURRENCY == 2
