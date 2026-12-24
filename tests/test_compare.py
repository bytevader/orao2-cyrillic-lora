"""Tests for srbench.compare. No model, no GPU and no real servers: HTTP goes to a local fake."""

import json
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from srbench import compare as C
from srbench.compare import ROOT

ITEMS = C.load_items(ROOT / "data" / "compare_sr.jsonl")


# --- data file ----------------------------------------------------------------

def test_data_shape():
    ids = [i["id"] for i in ITEMS]
    assert len(ids) == len(set(ids))
    counts = Counter(i["cat"] for i in ITEMS)
    assert counts["mcq_arc"] == 30 and counts["mcq_oz"] == 30
    assert sum(counts[c] for c in C.HAND_WRITTEN) >= 40
    for c in C.HAND_WRITTEN:
        assert counts[c] >= 4, c
    for i in ITEMS:
        assert i["prompt"].strip() and isinstance(i["check"], dict) and i["check"]


def test_mcq_items_are_well_formed():
    for i in ITEMS:
        if i["cat"].startswith("mcq"):
            assert i["check"]["letter"] in "ABCDE"
            assert "A. " in i["prompt"] and "B. " in i["prompt"]
            assert i["prompt"].count("\n") >= 5


@pytest.mark.parametrize("item", [i for i in ITEMS if i["cat"] in C.HAND_WRITTEN], ids=lambda i: i["id"])
def test_every_check_runs_and_rejects_empty(item):
    ok, why = C.run_check(item["check"], "")
    assert not ok and why


# --- checks -------------------------------------------------------------------

def test_norm_translit_and_fold():
    assert C.norm("Крагујевац") == "kragujevac"
    assert C.norm("Đoković", fold=True) == "djokovic"
    assert C.norm("Djoković", fold=True) == C.norm("Đoković", fold=True)
    assert C.norm("Čačak") != C.norm("Cacak")


def test_json_check_accepts_fenced_and_cyrillic_values():
    check = {"json": {"ime": ["Jelena Nikolić"], "godine": [34]}}
    ok, _ = C.run_check(check, 'Evo:\n```json\n{"ime": "Јелена Николић", "godine": "34"}\n```')
    assert ok
    ok, why = C.run_check(check, '{"ime": "Jelena Nikolić", "godine": 35}')
    assert not ok and "godine" in why[0]
    ok, why = C.run_check(check, "ne znam")
    assert not ok and "JSON" in why[0]


def test_json_list_and_missing_key():
    check = {"json": {"jela": [["čorba", "sarma"]], "cena": [1200]}}
    assert C.run_check(check, '{"jela": ["čorba", "sarma"], "cena": 1200}')[0]
    assert not C.run_check(check, '{"jela": ["sarma", "čorba"], "cena": 1200}')[0]
    ok, why = C.run_check(check, '{"jela": ["čorba", "sarma"]}')
    assert not ok and "missing key" in why[0]


@pytest.mark.parametrize("answer,expected", [
    ("Tekst ne sadrži taj podatak.", True),
    ("U tekstu se ne navodi ko je direktor.", True),
    ("Ta informacija nije navedena u tekstu.", True),
    ("Текст не говори ништа о томе.", True),
    ("Nema podataka o tome u tekstu.", True),
    ("Direktor je Petar Petrović.", False),
    ("Ne.", False),
])
def test_refusal_detection(answer, expected):
    assert C.is_refusal(answer) is expected
    assert C.run_check({"refusal": True}, answer)[0] is expected


def test_script_check():
    cyr = {"script": "cyr"}
    assert C.run_check(cyr, "Дунав је велика река.")[0]
    assert not C.run_check(cyr, "Dunav je velika reka.")[0]
    assert C.run_check(cyr, "Дунав је река дугачка 2850 km кроз Европу.")[0]  # a unit in Latin letters is fine
    lat = {"script": "lat"}
    assert C.run_check(lat, "Beograd je glavni grad.")[0]
    assert not C.run_check(lat, "Београд је главни град.")[0]


def test_pravopis_checks():
    check = {"all": [["ne mogu"], ["dođem"]], "none": ["nemogu"]}
    assert C.run_check(check, "Ne mogu da dođem sutra.")[0]
    ok, why = C.run_check(check, "Nemogu da dođem sutra.")
    assert not ok and any("nemogu" in w for w in why)
    # č/ć must stay distinct: "cetiri" is not "četiri"
    assert not C.run_check({"all": [["četiri"]]}, "Čekam te u cetiri.")[0]
    assert C.run_check({"all": [["đacima"]]}, "Došao je sa đacima.")[0]


def test_phrase_matches_inflected_forms_but_not_inside_words():
    assert C.run_check({"all": [["smiljan"]]}, "Rođen je u Smiljanu.")[0]
    assert not C.run_check({"all": [["14"]]}, "Do 114 časova.")[0]
    assert C.run_check({"all": [["14"]]}, "Do 14 časova.")[0]


def test_fact_check_with_fold():
    check = {"any": [["đoković", "djokovic"]], "fold": True}
    assert C.run_check(check, "Novak Djoković.")[0]
    assert C.run_check(check, "Новак Ђоковић")[0]
    assert not C.run_check(check, "Rafael Nadal")[0]


def test_word_limits():
    check = {"max_words": 5, "min_words": 2}
    assert C.run_check(check, "Kratak sažetak teksta.")[0]
    ok, why = C.run_check(check, "Ovo je malo predugačak sažetak teksta.")
    assert not ok and "words" in why[0]
    assert not C.run_check(check, "Jedna")[0]


@pytest.mark.parametrize("text,letter", [
    ("C", "C"), ("B.", "B"), ("**D**", "D"), ("Odgovor: A", "A"), ("Tačan odgovor je C. Jer...", "C"),
    ("(B) 4 km", "B"), ("Mislim da je E", "E"), ("\u0421", "C"), ("Nema odgovora", None),
])
def test_extract_letter(text, letter):
    assert C.extract_letter(text) == letter


def test_strip_think():
    assert C.strip_think("<think>hmm</think>\n\nOdgovor: B") == "Odgovor: B"
    assert C.run_check({"letter": "B"}, "<think>možda A</think> B")[0]


# --- selection, memory guard, payload -----------------------------------------------

def test_limit_is_spread_over_categories():
    sel = C.select_items(ITEMS, limit=5)
    assert len(sel) == 5 and len({i["cat"] for i in sel}) == 5
    assert [i["cat"] for i in C.select_items(ITEMS, cats=["json"])] == ["json"] * 7


def test_mem_guard_math():
    info = "MemTotal:       1000 kB\nMemFree: 10 kB\nMemAvailable:    250 kB\n"
    assert C.mem_used_fraction(info) == pytest.approx(0.75)
    assert 0 < C.mem_used_fraction() < 1  # real /proc/meminfo


def test_payload_merges_extra_and_system():
    item = {"prompt": "p", "system": "s", "max_tokens": 7}
    pl = C.build_payload("m", item, {"chat_template_kwargs": {"enable_thinking": False}})
    assert pl["temperature"] == 0 and pl["max_tokens"] == 7
    assert pl["messages"][0] == {"role": "system", "content": "s"}
    assert pl["chat_template_kwargs"] == {"enable_thinking": False}
    assert C.DEFAULT_EXTRA["orao2"]["chat_template_kwargs"]["enable_thinking"] is False


def test_top_disagreements_prefers_second_model_failures():
    def row(model, id_, cat, ok):
        return {"model": model, "id": id_, "cat": cat, "ok": ok}
    res = {"a": [row("a", "x1", "json", True), row("a", "x2", "mcq_oz", True), row("a", "x3", "facts", False), row("a", "x4", "facts", True)],
           "b": [row("b", "x1", "json", False), row("b", "x2", "mcq_oz", False), row("b", "x3", "facts", True), row("b", "x4", "facts", True)]}
    top = C.top_disagreements(res, 10)
    assert [d["a"]["id"] for d in top] == ["x1", "x2", "x3"]  # a-pass/b-fail (hand-written first), then the reverse


# --- end to end against a fake server -------------------------------------------------

class FakeHandler(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"data": [{"id": "fake-model"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/tokenize"):
            return self._send({"count": len(req["prompt"].split())})
        FakeHandler.seen.append(req)
        user = req["messages"][-1]["content"]
        answer = "C" if "Odgovori samo jednim slovom" in user else "Beograd"
        self._send({"choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 2}})


@pytest.fixture()
def fake_server():
    srv = HTTPServer(("127.0.0.1", 0), FakeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    FakeHandler.seen.clear()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_end_to_end_writes_reports(fake_server, tmp_path):
    rc = C.main(["--endpoint", f"qwen4={fake_server}", "--endpoint", f"orao2={fake_server}",
                 "--extra", 'qwen4={"chat_template_kwargs": {"enable_thinking": false}}',
                 "--limit", "6", "--out", str(tmp_path), "--concurrency", "9"])
    assert rc == 0
    for f in ("summary.md", "report.html", "raw.jsonl"):
        assert (tmp_path / f).stat().st_size > 0
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| ALL |" in summary or "**ALL**" in summary
    assert "tokens per whitespace word" in summary
    rows = [json.loads(l) for l in (tmp_path / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 12 and all(r["prompt_tokens"] == 11 for r in rows)
    assert all(r.get("text_tokens") for r in rows)
    assert all(req["model"] == "fake-model" and req["temperature"] == 0 for req in FakeHandler.seen)
    assert all(req["chat_template_kwargs"] == {"enable_thinking": False} for req in FakeHandler.seen)
    assert "<html" in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_memory_limit_aborts_without_requests(fake_server, tmp_path):
    rc = C.main(["--endpoint", f"m={fake_server}", "--limit", "3", "--out", str(tmp_path), "--mem-limit", "0.0001"])
    assert rc == 3 and not FakeHandler.seen


def test_unreachable_endpoint_is_reported(tmp_path):
    assert C.main(["--endpoint", "m=http://127.0.0.1:9/v1", "--limit", "1", "--out", str(tmp_path)]) == 4


# --- strict "answer is there" check, rescoring, image payloads, document data ----------------

def test_refusal_false_rejects_false_claims_of_missing_answer():
    check = {"all": [["15"]], "refusal": False}
    assert C.run_check(check, "Procenat je 15%.")[0]
    ok, why = C.run_check(check, "Tekst ne kaže koliki je procenat, ali pominje 15%.")
    assert not ok and "claims" in why[-1]


def test_rescore_applies_new_checks_without_http(tmp_path):
    data = tmp_path / "items.jsonl"
    data.write_text(json.dumps({"id": "a", "cat": "facts", "prompt": "p", "check": {"all": [["beograd"]]}}) + "\n",
                    encoding="utf-8")
    rows = [{"model": m, "id": "a", "cat": "facts", "ok": True, "why": [], "response": ans, "latency_s": 1.0,
             "prompt_tokens": 5, "completion_tokens": 1, "finish_reason": "stop", "error": "", "reasoning": ""}
            for m, ans in (("x", "Beograd"), ("y", "Niš"))]
    (tmp_path / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert C.main(["--rescore", str(tmp_path), "--data", str(data)]) == 0
    saved = {r["model"]: r["ok"] for r in map(json.loads, (tmp_path / "raw.jsonl").read_text().splitlines())}
    assert saved == {"x": True, "y": False}
    assert (tmp_path / "summary.md").exists() and (tmp_path / "report.html").exists()


def test_image_items_become_multimodal_messages():
    item = {"prompt": "Šta piše?", "image": "data/docs_img/sample_lat.png"}
    content = C.build_payload("m", item, {})["messages"][-1]["content"]
    assert content[0]["type"] == "image_url" and content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[1] == {"type": "text", "text": "Šta piše?"}


DOC_ITEMS = C.load_items(ROOT / "data" / "compare_docs_sr.jsonl")


def test_document_items_are_well_formed():
    ids = [i["id"] for i in DOC_ITEMS]
    assert len(ids) == len(set(ids))
    cats = Counter(i["cat"] for i in DOC_ITEMS)
    assert cats["txt_cyr"] == cats["txt_lat"] == cats["img_cyr"] == cats["img_lat"] == 6
    for i in DOC_ITEMS:
        if i.get("image"):
            assert (ROOT / i["image"]).stat().st_size > 10_000, i["id"]


def test_cyrillic_and_latin_variants_carry_the_same_facts():
    from srbench.compare import norm
    cyr = {i["id"].split("-")[1]: i for i in DOC_ITEMS if i["cat"] == "txt_cyr"}
    lat = {i["id"].split("-")[1]: i for i in DOC_ITEMS if i["cat"] == "txt_lat"}
    for k in cyr:
        body = lambda it: it["prompt"].split("Tekst:\n")[1].split("\n\nPitanje")[0]
        assert norm(body(cyr[k])) == norm(body(lat[k]))
        assert cyr[k]["check"] == lat[k]["check"]


CYR_ITEMS = C.load_items(ROOT / "data" / "compare_docs_cyr_sr.jsonl")


def test_cyrillic_pdf_items_pair_up_and_have_an_image():
    from srbench.compare import norm
    cyr = [i for i in CYR_ITEMS if i["cat"] == "pdfc_cyr"]
    lat = [i for i in CYR_ITEMS if i["cat"] == "pdfc_lat"]
    assert len(cyr) == len(lat) == 10
    for a, b in zip(cyr, lat):
        assert norm(a["prompt"]) == norm(b["prompt"]) and a["check"] == b["check"]
        assert a["prompt"] != b["prompt"]  # really differs in script
    imgs = [i for i in CYR_ITEMS if i.get("image")]
    assert imgs and all((ROOT / i["image"]).stat().st_size > 10_000 for i in imgs)
