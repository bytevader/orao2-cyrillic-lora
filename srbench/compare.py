"""Head-to-head test of already-running OpenAI-compatible chat servers on Serbian items.

Stdlib only: no model is ever loaded here, the script only sends HTTP requests to
servers that are already up (e.g. the vLLM containers on :8000 and :8001).

    python -m srbench.compare --limit 5 --out results/compare/_dry      # 5-item dry run
    python -m srbench.compare --extra qwen4='{"chat_template_kwargs": {"enable_thinking": false}}'

Safety rails (this box shares 128 GB between CPU and GPU):
  * at most 2 requests in flight per server, one model at a time;
  * aborts (exit code 3) once used host memory exceeds --mem-limit (default 90%).

Items live in data/compare_sr.jsonl; each carries an automatic check (see ``run_check``).
Output: raw.jsonl, summary.md and a side-by-side report.html in --out.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import re
import statistics
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .translit import cyr_to_lat

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "compare_sr.jsonl"
DEFAULT_OUT = ROOT / "results" / "compare"
DEFAULT_ENDPOINTS = {"qwen4": "http://127.0.0.1:8000/v1", "orao2": "http://127.0.0.1:8001/v1"}
# Request-body additions applied unless --extra overrides them for that model name.
DEFAULT_EXTRA = {"orao2": {"chat_template_kwargs": {"enable_thinking": False}}}
MAX_CONCURRENCY = 2
CATEGORY_ORDER = ["json", "text_qa", "script", "pravopis", "facts", "summary", "mcq_arc", "mcq_oz"]
HAND_WRITTEN = CATEGORY_ORDER[:6]


# --------------------------------------------------------------------------- text helpers


def norm(text: str, fold: bool = False) -> str:
    """Cyrillic -> Latin, casefold, collapse whitespace; ``fold`` also drops diacritics (đ -> dj)."""
    t = unicodedata.normalize("NFC", cyr_to_lat(str(text))).casefold()
    if fold:
        t = t.replace("đ", "dj")
        t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", t).strip()


def strip_think(text: str) -> str:
    """Drop a leaked reasoning block if the server did not split it out."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def count_words(text: str) -> int:
    return sum(1 for w in text.split() if any(c.isalnum() for c in w))


def script_ratio(text: str) -> tuple[int, int]:
    """(cyrillic letters, latin letters) in ``text``."""
    cyr = lat = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if "Ѐ" <= ch <= "ӿ":
            cyr += 1
        else:
            lat += 1
    return cyr, lat


def has_phrase(text_norm: str, phrase: str, fold: bool) -> bool:
    """Phrase at a word start (so inflected endings still match: smiljan -> smiljanu)."""
    p = norm(phrase, fold)
    return re.search(r"(?<!\w)" + re.escape(p), text_norm) is not None


_REFUSAL = re.compile(
    r"tekst (ne|nigde ne|nema|ne sadrzi)|u tekstu (se )?(ne|nema|nije|nisu)"
    r"|ne (pise|navodi|pominje|spominje|kaze|sadrzi|govori|stoji)"
    r"|(nije|nisu) (navedeno|navedena|navedeni|navedene|naveden|pomenut\w*|spomenut\w*|poznato|precizirano|dato|dati|date)"
    r"|nema (nikakv\w+ )?(podataka|podatak|informacij\w*|odgovor\w*|pomena)"
    r"|ne postoji (podatak|informacij\w*)|ne mogu (da )?(odgovorim|utvrdim|odredim|zakljucim)"
    r"|ne moze se (utvrditi|odrediti|zakljuciti|odgovoriti)|no information|not (stated|mentioned)"
)


def is_refusal(text: str) -> bool:
    return _REFUSAL.search(norm(text, fold=True)) is not None


def extract_letter(text: str) -> str | None:
    """Pick the answer letter A-E out of a short multiple-choice reply."""
    t = strip_think(text).translate(str.maketrans("АВЕС", "ABEC")).strip()
    patterns = (
        r"(?i:odgovor)\s*(?:je|:)?\s*[:*(\s]*([A-E])(?![A-Za-zČĆŠŽĐčćšžđ])",
        r"^[\W_]*([A-E])(?![A-Za-zČĆŠŽĐčćšžđ])",
        r"(?<![A-Za-zČĆŠŽĐčćšžđ])([A-E])(?![A-Za-zČĆŠŽĐčćšžđ])",
    )
    for pat in patterns:
        m = re.search(pat, t, re.M)
        if m:
            return m.group(1)
    return None


def extract_json(text: str):
    """First JSON object/array in ``text`` (tolerates ```json fences and chatter)."""
    t = strip_think(text)
    t = re.sub(r"```(?:json)?", "", t)
    dec = json.JSONDecoder()
    for m in re.finditer(r"[{\[]", t):
        try:
            return dec.raw_decode(t[m.start():])[0]
        except ValueError:
            continue
    return None


def _value_matches(got, accepted) -> bool:
    if isinstance(accepted, list):
        return (isinstance(got, list) and len(got) == len(accepted)
                and all(_value_matches(g, a) for g, a in zip(got, accepted)))
    if isinstance(accepted, bool):
        return got is accepted
    if isinstance(accepted, (int, float)):
        if isinstance(got, bool):
            return False
        try:
            return abs(float(got) - float(accepted)) < 1e-9
        except (TypeError, ValueError):
            return False
    return isinstance(got, (str, int, float)) and norm(got) == norm(accepted)


# --------------------------------------------------------------------------- checks


def run_check(check: dict, response: str) -> tuple[bool, list[str]]:
    """Apply every condition in ``check`` to ``response``; return (passed, reasons for failure)."""
    text = strip_think(response or "")
    fold = bool(check.get("fold"))
    tn = norm(text, fold)
    why: list[str] = []
    if not text:
        return False, ["empty answer"]

    if "json" in check:
        obj = extract_json(text)
        if not isinstance(obj, dict):
            why.append("no valid JSON object")
        else:
            for key, accepted in check["json"].items():
                if key not in obj:
                    why.append(f"missing key {key!r}")
                elif not any(_value_matches(obj[key], a) for a in accepted):
                    why.append(f"{key}={obj[key]!r} (want {accepted[0]!r})")
    for group in check.get("all", []):
        if not any(has_phrase(tn, p, fold) for p in group):
            why.append("missing " + " | ".join(group))
    if check.get("any") and not any(has_phrase(tn, p, fold) for g in check["any"] for p in g):
        why.append("none of " + " | ".join(p for g in check["any"] for p in g))
    for p in check.get("none", []):
        if has_phrase(tn, p, fold):
            why.append(f"contains wrong form {p!r}")
    if check.get("refusal") is True and not is_refusal(text):
        why.append("did not say the text lacks the answer (made one up)")
    if check.get("refusal") is False and is_refusal(text):
        why.append("claims the text lacks an answer that is there")
    if "script" in check:
        cyr, lat = script_ratio(text)
        total = max(cyr + lat, 1)
        if check["script"] == "cyr" and lat / total > 0.1:
            why.append(f"not Cyrillic ({lat}/{total} Latin letters)")
        if check["script"] == "lat" and cyr / total > 0.1:
            why.append(f"not Latin ({cyr}/{total} Cyrillic letters)")
    words = count_words(text)
    if "max_words" in check and words > check["max_words"]:
        why.append(f"{words} words > {check['max_words']}")
    if "min_words" in check and words < check["min_words"]:
        why.append(f"{words} words < {check['min_words']}")
    if "letter" in check:
        got = extract_letter(text)
        if got != check["letter"]:
            why.append(f"picked {got} (gold {check['letter']})")
    return not why, why


# --------------------------------------------------------------------------- data


def load_items(path: Path) -> list[dict]:
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                items.append(json.loads(line))
            except ValueError as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    return items


def select_items(items: list[dict], limit: int | None = None, cats: list[str] | None = None) -> list[dict]:
    """Filter by category; with ``limit`` take items round-robin across categories (diverse dry run)."""
    if cats:
        items = [i for i in items if i["cat"] in cats]
    if not limit or limit >= len(items):
        return items
    buckets: dict[str, list[dict]] = {}
    for it in items:
        buckets.setdefault(it["cat"], []).append(it)
    order = [c for c in CATEGORY_ORDER if c in buckets] + [c for c in buckets if c not in CATEGORY_ORDER]
    out: list[dict] = []
    i = 0
    while len(out) < limit:
        for c in order:
            if i < len(buckets[c]) and len(out) < limit:
                out.append(buckets[c][i])
        i += 1
    return out


# --------------------------------------------------------------------------- memory guard


def mem_used_fraction(meminfo: str | None = None) -> float:
    """Used host memory as a fraction (total - available), like ``free``'s "used" column."""
    text = meminfo if meminfo is not None else Path("/proc/meminfo").read_text()
    vals = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(\w+):\s+(\d+)", text, re.M)}
    return 1 - vals["MemAvailable"] / vals["MemTotal"]


class MemoryLimit(RuntimeError):
    pass


# --------------------------------------------------------------------------- HTTP


def http_json(url: str, payload: dict | None = None, timeout: float = 300):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - local endpoints only
        return json.loads(r.read())


def detect_model(base: str, timeout: float = 15) -> str:
    models = http_json(base.rstrip("/") + "/models", timeout=timeout)["data"]
    return models[0]["id"]


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build_payload(model_id: str, item: dict, extra: dict) -> dict:
    messages = []
    if item.get("system"):
        messages.append({"role": "system", "content": item["system"]})
    if item.get("image"):  # path relative to the repo; only for servers that accept images
        raw = (ROOT / item["image"]).read_bytes()
        url = "data:image/png;base64," + base64.b64encode(raw).decode()
        content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": item["prompt"]}]
    else:
        content = item["prompt"]
    messages.append({"role": "user", "content": content})
    payload = {"model": model_id, "messages": messages, "temperature": 0,
               "max_tokens": item.get("max_tokens", 400), "stream": False}
    return merge(payload, extra)


def ask(base: str, model_id: str, item: dict, extra: dict, timeout: float) -> dict:
    payload = build_payload(model_id, item, extra)
    t0 = time.perf_counter()
    last_err = ""
    for attempt in range(2):
        try:
            resp = http_json(base.rstrip("/") + "/chat/completions", payload, timeout)
            break
        except (urllib.error.URLError, OSError, ValueError) as e:  # includes timeouts / resets
            last_err = f"{type(e).__name__}: {e}"
            if attempt == 0:
                time.sleep(2)
    else:
        return {"response": "", "reasoning": "", "error": last_err, "latency_s": time.perf_counter() - t0,
                "prompt_tokens": None, "completion_tokens": None, "finish_reason": None}
    dt = time.perf_counter() - t0
    choice = resp["choices"][0]
    msg = choice.get("message") or {}
    usage = resp.get("usage") or {}
    return {
        "response": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "error": "", "latency_s": dt,
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
    }


def count_text_tokens(base: str, model_id: str, text: str, timeout: float = 30) -> int | None:
    """Tokens of the bare text via the server's /tokenize (no chat template, no generation)."""
    root = re.sub(r"/v1/?$", "", base.rstrip("/"))
    try:
        return int(http_json(root + "/tokenize", {"model": model_id, "prompt": text,
                                                  "add_special_tokens": False}, timeout)["count"])
    except Exception:  # noqa: BLE001 - optional metric
        return None


# --------------------------------------------------------------------------- running


def run_model(name: str, base: str, model_id: str, items: list[dict], extra: dict, *,
              concurrency: int, timeout: float, mem_limit: float, tokenize: bool,
              log=print) -> list[dict]:
    """Send every item to one server (<= MAX_CONCURRENCY in flight) and score the answers."""
    concurrency = max(1, min(concurrency, MAX_CONCURRENCY))
    stop = threading.Event()
    done = [0]
    lock = threading.Lock()

    def one(item: dict) -> dict | None:
        if stop.is_set():
            return None
        used = mem_used_fraction()
        if used > mem_limit:
            stop.set()
            raise MemoryLimit(f"used memory {used:.0%} > {mem_limit:.0%}")
        r = ask(base, model_id, item, extra, timeout)
        resp = strip_think(r["response"])
        ok, why = run_check(item["check"], resp) if not r["error"] else (False, [r["error"]])
        if r["finish_reason"] == "length" and ok is False:
            why.append("hit max_tokens")
        row = {"model": name, "id": item["id"], "cat": item["cat"], "ok": ok, "why": why, **r,
               "response": resp}
        with lock:
            done[0] += 1
            if done[0] % 10 == 0 or done[0] == len(items):
                log(f"  [{name}] {done[0]}/{len(items)}  mem {mem_used_fraction():.0%}")
        return row

    rows: list[dict | None]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(one, it) for it in items]
        rows = []
        err: Exception | None = None
        for f in futs:
            try:
                rows.append(f.result())
            except MemoryLimit as e:
                err = e
        if err:
            raise err
    out = [r for r in rows if r]
    if tokenize:
        by_id = {it["id"]: it for it in items}
        for r in out:
            text = by_id[r["id"]]["prompt"] + (by_id[r["id"]].get("system") or "")
            r["text_tokens"] = count_text_tokens(base, model_id, text)
            r["words"] = count_words(text)
    return out


# --------------------------------------------------------------------------- reporting


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "–"


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _pctile(xs, q):
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def score_table(results: dict[str, list[dict]]) -> list[tuple[str, dict[str, tuple[int, int]]]]:
    """[(row label, {model: (passed, total)})] for each category plus group totals."""
    rows = []
    cats = [c for c in CATEGORY_ORDER if any(r["cat"] == c for rs in results.values() for r in rs)]
    cats += sorted({r["cat"] for rs in results.values() for r in rs} - set(CATEGORY_ORDER))

    def tally(pred):
        return {m: (sum(r["ok"] for r in rs if pred(r)), sum(1 for r in rs if pred(r))) for m, rs in results.items()}

    for c in cats:
        rows.append((c, tally(lambda r, c=c: r["cat"] == c)))
    for label, pred in (("hand-written", lambda r: r["cat"] in HAND_WRITTEN),
                        ("MCQ", lambda r: r["cat"].startswith("mcq"))):
        t = tally(pred)
        if any(n for _, n in t.values()):  # skip group rows that have no items
            rows.append((label, t))
    rows.append(("ALL", tally(lambda r: True)))
    return rows


def token_stats(results: dict[str, list[dict]]) -> dict[str, dict]:
    stats = {}
    for m, rs in results.items():
        tt = [r.get("text_tokens") for r in rs]
        words = [r.get("words") for r in rs if r.get("text_tokens") is not None]
        tot_words = sum(w for w in words if w) or None
        tot_tok = sum(t for t in tt if t is not None) or None
        lat = [r["latency_s"] for r in rs]
        stats[m] = {
            "n": len(rs),
            "prompt_tokens": _mean([r["prompt_tokens"] for r in rs]),
            "text_tokens": _mean(tt),
            "tokens_per_word": (tot_tok / tot_words) if tot_tok and tot_words else None,
            "completion_tokens": _mean([r["completion_tokens"] for r in rs]),
            "latency_mean": _mean(lat), "latency_p50": _pctile(lat, 0.5), "latency_p95": _pctile(lat, 0.95),
            "with_reasoning": sum(1 for r in rs if r.get("reasoning")),
            "hit_max_tokens": sum(1 for r in rs if r.get("finish_reason") == "length"),
            "errors": sum(1 for r in rs if r.get("error")),
        }
    return stats


def top_disagreements(results: dict[str, list[dict]], n: int = 10) -> list[dict]:
    """Items where the first two models differ, hand-written first, spread over categories.

    Cases where the *second* model (the one under study) fails and the first passes come first.
    """
    names = list(results)
    if len(names) < 2:
        return []
    a, b = names[0], names[1]
    ra = {r["id"]: r for r in results[a]}
    rb = {r["id"]: r for r in results[b]}
    diffs = [(ra[i], rb[i]) for i in ra if i in rb and ra[i]["ok"] != rb[i]["ok"]]

    def key(pair):
        x, y = pair
        return (0 if (x["ok"] and not y["ok"]) else 1, 0 if x["cat"] in HAND_WRITTEN else 1)

    buckets: dict[tuple, list] = {}
    for p in sorted(diffs, key=lambda p: (key(p), p[0]["id"])):
        buckets.setdefault((key(p), p[0]["cat"]), []).append(p)
    ordered = []
    for k in sorted({k for k, _ in buckets}):
        group = [v for (kk, _), v in buckets.items() if kk == k]
        i = 0
        while any(i < len(g) for g in group):
            ordered += [g[i] for g in group if i < len(g)]
            i += 1
    return [{"a": x, "b": y} for x, y in ordered[:n]]


def _fmt(v, nd=1, suffix=""):
    return "–" if v is None else f"{v:.{nd}f}{suffix}"


def write_summary(path: Path, results: dict[str, list[dict]], items: list[dict], meta: dict) -> str:
    names = list(results)
    by_id = {it["id"]: it for it in items}
    lines = [f"# Serbian head-to-head: {' vs '.join(names)}", "",
             f"{meta['when']} · {len(items)} items · temperature 0 · models: "
             + ", ".join(f"`{n}` = `{meta['model_ids'][n]}`" for n in names), ""]
    lines += ["## Scores (automatic checks)", "", "| category | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
    for label, tally in score_table(results):
        bold = "**" if label in ("hand-written", "MCQ", "ALL") else ""
        lines.append(f"| {bold}{label}{bold} | " + " | ".join(_pct(*tally[m]) for m in names) + " |")
    st = token_stats(results)
    lines += ["", "## Tokens and speed", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    spec = [("prompt tokens / request (API usage, incl. chat template)", "prompt_tokens", 1),
            ("bare prompt text tokens / request (`/tokenize`)", "text_tokens", 1),
            ("tokens per whitespace word (`/tokenize`)", "tokens_per_word", 2),
            ("completion tokens / answer", "completion_tokens", 1),
            ("latency mean (s)", "latency_mean", 2), ("latency p50 (s)", "latency_p50", 2),
            ("latency p95 (s)", "latency_p95", 2),
            ("answers with separate reasoning (thinking leak)", "with_reasoning", 0),
            ("answers cut off at max_tokens", "hit_max_tokens", 0), ("request errors", "errors", 0)]
    for label, key, nd in spec:
        lines.append(f"| {label} | " + " | ".join(_fmt(st[m][key], nd) for m in names) + " |")
    if len(names) >= 2 and st[names[0]]["text_tokens"] and st[names[1]]["text_tokens"]:
        ratio = st[names[1]]["text_tokens"] / st[names[0]]["text_tokens"]
        lines += ["", f"Bare-text token ratio {names[1]}/{names[0]}: **{ratio:.2f}** "
                      f"(below 1 = {names[1]}'s tokenizer needs fewer tokens for the same Serbian text)."]
    dis = top_disagreements(results, 10)
    lines += ["", "## Most telling disagreements", ""]
    if not dis:
        lines.append("No disagreements.")
    for d in dis:
        x, y = d["a"], d["b"]
        it = by_id[x["id"]]
        lines += [f"### {x['id']} ({x['cat']}): {names[0]} {'✓' if x['ok'] else '✗'} · {names[1]} {'✓' if y['ok'] else '✗'}", "",
                  "```", it["prompt"][:600] + ("…" if len(it["prompt"]) > 600 else ""), "```", ""]
        for r in (x, y):
            ans = r["response"].strip().replace("\n", " ⏎ ")
            lines.append(f"- **{r['model']}** {'✓' if r['ok'] else '✗'}"
                         + ("" if r["ok"] else f" ({'; '.join(r['why'])})") + f": {ans[:400]}")
        lines.append("")
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return text


_CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1200px;padding:0 16px;color:#1d2129}
table{border-collapse:collapse;margin:8px 0 20px}td,th{border:1px solid #d5d9e0;padding:4px 10px;text-align:left}
th{background:#f3f5f8}.item{border:1px solid #d5d9e0;border-radius:6px;margin:10px 0;padding:8px 12px}
.item.diff{border-color:#e0a030;background:#fffaf0}.cols{display:grid;gap:12px;grid-template-columns:repeat(var(--n),1fr)}
.ans{white-space:pre-wrap;border-left:4px solid #bbb;padding:4px 8px;margin:4px 0;font-family:ui-monospace,monospace;font-size:12.5px;overflow-wrap:anywhere}
.ans.ok{border-color:#2e9e5b;background:#f1faf4}.ans.bad{border-color:#d03b3b;background:#fdf2f2}
.meta{color:#667;font-size:12px}.prompt{white-space:pre-wrap;font-size:13px;background:#f7f8fa;padding:6px 8px;border-radius:4px}
button{margin-right:6px;padding:3px 10px}
"""

_JS = """
function f(mode){document.querySelectorAll('.item').forEach(e=>{
 const d=e.dataset;let show=true;
 if(mode==='diff')show=d.diff==='1';else if(mode==='fail')show=d.anyfail==='1';else if(mode==='hand')show=d.hand==='1';
 e.style.display=show?'':'none';});}
"""


def write_report(path: Path, results: dict[str, list[dict]], items: list[dict], meta: dict) -> None:
    names = list(results)
    esc = html.escape
    by_model = {m: {r["id"]: r for r in rs} for m, rs in results.items()}
    st = token_stats(results)
    h = [f"<!doctype html><html lang='sr'><meta charset='utf-8'><title>{esc(' vs '.join(names))}</title>",
         f"<style>{_CSS}</style><h1>{esc(' vs '.join(names))}</h1>",
         f"<p class=meta>{esc(meta['when'])} · {len(items)} items · temperature 0</p>",
         "<table><tr><th>category</th>" + "".join(f"<th>{esc(m)}</th>" for m in names) + "</tr>"]
    for label, tally in score_table(results):
        h.append(f"<tr><td>{esc(label)}</td>" + "".join(f"<td>{esc(_pct(*tally[m]))}</td>" for m in names) + "</tr>")
    h.append("</table><table><tr><th></th>" + "".join(f"<th>{esc(m)}</th>" for m in names) + "</tr>")
    for label, key, nd in (("prompt tokens/request (API)", "prompt_tokens", 1), ("bare text tokens/request", "text_tokens", 1),
                           ("tokens per word", "tokens_per_word", 2), ("completion tokens/answer", "completion_tokens", 1),
                           ("latency mean (s)", "latency_mean", 2), ("latency p95 (s)", "latency_p95", 2)):
        h.append(f"<tr><td>{esc(label)}</td>" + "".join(f"<td>{_fmt(st[m][key], nd)}</td>" for m in names) + "</tr>")
    h.append("</table><p><button onclick=\"f('all')\">all</button><button onclick=\"f('diff')\">disagreements</button>"
             "<button onclick=\"f('fail')\">any failure</button><button onclick=\"f('hand')\">hand-written only</button></p>")
    for it in items:
        rs = [by_model[m].get(it["id"]) for m in names]
        if any(r is None for r in rs):
            continue
        oks = [r["ok"] for r in rs]
        diff = len(set(oks)) > 1
        h.append(f"<div class='item{' diff' if diff else ''}' data-diff='{int(diff)}' data-anyfail='{int(not all(oks))}' "
                 f"data-hand='{int(it['cat'] in HAND_WRITTEN)}'><b>{esc(it['id'])}</b> <span class=meta>{esc(it['cat'])}</span>"
                 f"<div class=prompt>{esc(it.get('system', '') and 'SYSTEM: ' + it['system'] + chr(10) or '')}{esc(it['prompt'])}</div>"
                 f"<div class=cols style='--n:{len(names)}'>")
        for m, r in zip(names, rs):
            why = "" if r["ok"] else "; ".join(r["why"])
            h.append(f"<div><b>{esc(m)}</b> {'✓' if r['ok'] else '✗'} <span class=meta>{r['latency_s']:.1f}s · "
                     f"{r['prompt_tokens']}→{r['completion_tokens']} tok</span>"
                     f"<div class='ans {'ok' if r['ok'] else 'bad'}'>{esc(r['response'] or '(empty)')}</div>"
                     f"<span class=meta>{esc(why)}</span></div>")
        h.append("</div></div>")
    h.append(f"<script>{_JS}</script></html>")
    path.write_text("\n".join(h), encoding="utf-8")


# --------------------------------------------------------------------------- CLI


def parse_kv(values: list[str] | None, what: str, as_json: bool) -> dict:
    out = {}
    for v in values or []:
        if "=" not in v:
            raise SystemExit(f"--{what} expects NAME=VALUE, got {v!r}")
        k, val = v.split("=", 1)
        try:
            out[k] = json.loads(val) if as_json else val
        except ValueError as e:
            raise SystemExit(f"--{what} {k}: invalid JSON ({e})") from e
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--endpoint", action="append", metavar="NAME=URL",
                   help="OpenAI-compatible base URL incl. /v1 (repeatable); default qwen4=:8000, orao2=:8001")
    p.add_argument("--extra", action="append", metavar="NAME='{json}'",
                   help="JSON merged into that model's request body, e.g. chat_template_kwargs")
    p.add_argument("--model-id", action="append", metavar="NAME=ID", help="skip /v1/models auto-detection")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, help="output dir (default results/compare/<timestamp>)")
    p.add_argument("--limit", type=int, help="only N items, spread across categories (dry run)")
    p.add_argument("--cat", action="append", help="only these categories")
    p.add_argument("--concurrency", type=int, default=MAX_CONCURRENCY, help=f"per server, capped at {MAX_CONCURRENCY}")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--mem-limit", type=float, default=0.90, help="abort above this used-memory fraction")
    p.add_argument("--no-tokenize", action="store_true", help="skip the /tokenize token counts")
    p.add_argument("--rescore", type=Path, metavar="DIR",
                   help="no requests: re-apply the current checks to DIR/raw.jsonl and rewrite its reports")
    args = p.parse_args(argv)
    if args.rescore:
        return rescore(args.rescore, args.data)

    endpoints = parse_kv(args.endpoint, "endpoint", False) or dict(DEFAULT_ENDPOINTS)
    extras = {n: dict(DEFAULT_EXTRA.get(n, {})) for n in endpoints}
    for n, e in parse_kv(args.extra, "extra", True).items():
        if n not in endpoints:
            p.error(f"--extra for unknown model {n!r}")
        extras[n] = merge(extras[n], e)
    forced_ids = parse_kv(args.model_id, "model-id", False)
    if args.concurrency > MAX_CONCURRENCY:
        print(f"note: concurrency capped at {MAX_CONCURRENCY}", file=sys.stderr)

    items = select_items(load_items(args.data), args.limit, args.cat)
    if not items:
        p.error("no items selected")
    used = mem_used_fraction()
    print(f"{len(items)} items · memory used {used:.0%} (limit {args.mem_limit:.0%})")
    if used > args.mem_limit:
        print("memory already above the limit, not starting", file=sys.stderr)
        return 3

    model_ids = {}
    for name, base in endpoints.items():
        try:
            model_ids[name] = forced_ids.get(name) or detect_model(base)
        except Exception as e:  # noqa: BLE001
            print(f"cannot reach {name} at {base}: {e}", file=sys.stderr)
            return 4
        print(f"{name}: {base} -> model id {model_ids[name]!r}, extra={extras[name] or '{}'}")

    out = args.out or DEFAULT_OUT / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict]] = {}
    try:
        for name, base in endpoints.items():  # one model at a time
            print(f"== {name}")
            results[name] = run_model(name, base, model_ids[name], items, extras[name],
                                      concurrency=args.concurrency, timeout=args.timeout,
                                      mem_limit=args.mem_limit, tokenize=not args.no_tokenize)
    except MemoryLimit as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        _save_raw(out, results)
        return 3
    _save_raw(out, results)
    meta = {"when": time.strftime("%Y-%m-%d %H:%M"), "model_ids": model_ids}
    summary = write_summary(out / "summary.md", results, items, meta)
    write_report(out / "report.html", results, items, meta)
    print(summary.split("## Most telling")[0])
    print(f"wrote {out}/summary.md, report.html, raw.jsonl")
    return 0


def rescore(directory: Path, data: Path) -> int:
    """Re-apply the checks in ``data`` to saved answers (after a check was tightened); no HTTP."""
    items = load_items(data)
    by_id = {i["id"]: i for i in items}
    results: dict[str, list[dict]] = {}
    for line in (directory / "raw.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        it = by_id.get(r["id"])
        if it is None:
            continue
        if not r.get("error"):
            r["ok"], r["why"] = run_check(it["check"], r["response"])
        results.setdefault(r["model"], []).append(r)
    items = [i for i in items if any(i["id"] == r["id"] for r in next(iter(results.values())))]
    _save_raw(directory, results)
    meta = {"when": time.strftime("%Y-%m-%d %H:%M") + " (rescored)", "model_ids": {m: m for m in results}}
    print(write_summary(directory / "summary.md", results, items, meta).split("## Most telling")[0])
    write_report(directory / "report.html", results, items, meta)
    return 0


def _save_raw(out: Path, results: dict[str, list[dict]]) -> None:
    with open(out / "raw.jsonl", "w", encoding="utf-8") as f:
        for rows in results.values():
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
