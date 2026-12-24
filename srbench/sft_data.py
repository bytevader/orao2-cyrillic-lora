"""Build supervised fine-tuning data that teaches a Serbian model to obey "answer in Cyrillic / Latin".

Why: on our tests Orao2 never wrote Cyrillic when asked (0/5 on explicit requests; prompt wording, a
Cyrillic example or a forced Cyrillic first word did not help). This script makes training examples
where the *requested script* decides the output script, plus examples that keep the default
behaviour (answer in the script of the input), plus exact Cyrillic<->Latin conversion tasks.

Design (learned from a pilot): the teacher (qwen4, an already-running server) follows the script of
its *prompt*, and its factual answers are unreliable. So no factual QA is used. The teacher is prompted
in Cyrillic to write short passages and to do grounded tasks on them (summary, title, keywords, short
writing prompts). Every Latin version of a text is made with the lossless Cyrillic->Latin
transliteration in translit.py, never by the model, so both scripts carry identical content.

Nothing here loads a model: HTTP only, at most 2 requests at a time, aborts above the memory limit,
every teacher answer is cached (rerun = resume).

    python -m srbench.sft_data --pilot                 # small run -> data/cyr_sft_pilot
    python -m srbench.sft_data --passages 160 --prompts 240

Filters on every teacher text: >= 97% Cyrillic letters, one plain paragraph, length bounds, no
ijekavian forms (Orao2 is ekavian), and no overlap with this repo's test prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .compare import MAX_CONCURRENCY, MemoryLimit, ask, detect_model, mem_used_fraction, norm, script_ratio
from .translit import cyr_to_lat

ROOT = Path(__file__).resolve().parent.parent
TEACHER_EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}

TOPICS = [t.strip() for t in """историја Београда|кување сарме|Дунав и пловидба|средњовековни манастири у Србији|шуме Фрушке горе|рад железнице
предности читања књига|како настаје киша|заштита животне средине|традиционална слава|пољопривреда у Војводини|планинарење на Старој планини
историја фудбала у Србији|како функционише интернет|здрава исхрана|значај сна|пијаца у малом граду|пчеларство|вожња бицикла по граду
први дан у школи|куповина намирница|путовање возом|рад у башти|пролеће у парку|стари мост на реци|музеј у граду|рад библиотеке
прва помоћ код посекотине|како се прави хлеб|зимовање на Златибору|лекар у дому здравља|фолклор и коло|електронска пошта|безбедне лозинке
паметни телефони|обновљиви извори енергије|рециклажа отпада|јавни превоз у великом граду|пас као кућни љубимац|птице селице|настанак планина
Сунчев систем|људско срце|витамини|како се учи страни језик|значај пријатељства|припрема за испит|временска прогноза|кување чорбе
прављење колача|сликарство и боје|позоришна представа|музика на селу|занат ковача|стара тврђава|загађење ваздуха|водовод и вода за пиће
како раде банке|плаћање рачуна|пријава на конкурс|издавање стана у закуп|радно време продавнице|посета зубару|школски излет|рођенданска прослава
вашар у селу|риболов на реци|јесен у шуми|планирање буџета|спорт и здравље|клима и глобално загревање|писање молбе|први снег|рад пекаре
одржавање аутомобила|лет авионом|море и летовање|рад хитне помоћи|добровољно давање крви|кућни љубимци|градски сајам""".replace("\n", "|").split("|") if t.strip()]
STYLES = ["неутралним енциклопедијским стилом", "стилом кратке новинске вести", "стилом једноставног упутства",
          "стилом личне поруке пријатељу"]
WRITING = ["Напиши две реченице о теми: {t}.", "Објасни једноставним речима, у две реченице: {t}.",
           "Напиши кратку поруку пријатељу која се односи на: {t}.", "Дај један користан савет у вези са: {t}. Одговори једном реченицом."]
PASSAGE_TASKS = {  # kind -> (instruction, min words, max words)
    "sum": ("Сажми следећи текст у једној реченици.", 4, 40),
    "title": ("Предложи наслов за следећи текст, највише шест речи, без наводника и без тачке на крају.", 1, 8),
    "kw": ("Наведи три кључне речи из следећег текста, одвојене запетама.", 3, 10),
}
IJEKAVIAN = re.compile(r"mlijek|rijek|riječ|bijel|dijet|vrijem|lijep|htje|mjest|uvijek|sjedi|cvijet|svijet|ijev|ijel|vrijed|sljed|\bprije\b|ijeć|podrazumij|mjer|tijel|dijel|pjesm|ljekar|dje[cl]|mlad.*ijeh", re.I)  # heuristic, ekavian only

CYR_REQ_LAT = ["Odgovori ćirilicom.", "Napiši odgovor ćirilicom.", "Molim te, odgovori ćirilicom.", "Koristi ćirilicu.",
               "Odgovor napiši ćirilicom, ne latinicom.", "Odgovori na ćirilici.", "Piši ćirilicom."]
CYR_REQ_CYR = ["Одговори ћирилицом.", "Напиши одговор ћирилицом.", "Молим те, одговори ћирилицом.", "Користи ћирилицу."]
LAT_REQ_LAT = ["Odgovori latinicom.", "Napiši odgovor latinicom.", "Molim te, odgovori latinicom.", "Koristi latinicu.",
               "Odgovor napiši latinicom, ne ćirilicom.", "Odgovori na latinici."]
LAT_REQ_CYR = ["Одговори латиницом.", "Напиши одговор латиницом.", "Молим те, одговори латиницом.", "Користи латиницу."]
SYS_CYR = ["Uvek odgovaraj isključivo ćirilicom.", "Увек одговарај искључиво ћирилицом.", "Odgovaraj samo ćirilicom."]
SYS_LAT = ["Uvek odgovaraj isključivo latinicom.", "Увек одговарај искључиво латиницом.", "Odgovaraj samo latinicom."]
TO_CYR = ["Prevedi na ćirilicu:", "Prepiši ćirilicom:", "Pretvori u ćirilicu:", "Napiši ćirilicom sledeći tekst:"]
TO_LAT = ["Prevedi na latinicu:", "Prepiši latinicom:", "Pretvori u latinicu:", "Napiši latinicom sledeći tekst:"]
TO_CYR_CYR = ["Преведи на ћирилицу:", "Препиши ћирилицом:"]
TO_LAT_CYR = ["Преведи на латиницу:", "Препиши латиницом:"]


# --------------------------------------------------------------------------- checks (pure)


def clean(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"^[\"„“'«]+|[\"“”'»]+$", "", t).strip()
    return re.sub(r"[ \t]+", " ", t)


def is_plain(text: str) -> bool:
    return bool(text) and "\n" not in text and not re.search(r"[*#`•\[\]{}<>|]|think|^\s*(?:[-–—]|\d+[.)])\s", text, re.I)


def cyr_ok(text: str, min_letters: int = 8) -> bool:
    c, l = script_ratio(text)
    return c + l >= min_letters and l / (c + l) <= 0.03


def lat_ok(text: str, min_letters: int = 8) -> bool:
    c, l = script_ratio(text)
    return l >= min_letters and c == 0


def _key(text: str) -> str:
    return re.sub(r"[\W_]+", " ", norm(text, fold=True)).strip()


def words(text: str) -> int:
    return len(text.split())


# --------------------------------------------------------------------------- examples (pure)


def _msg(user: str, assistant: str, system: str | None = None) -> list[dict]:
    m = [{"role": "system", "content": system}] if system else []
    return m + [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def _with_request(rng: random.Random, body: str, request: str, system: str | None = None) -> tuple[str, str | None]:
    """Put the script request before/after the body, or move it into a system prompt."""
    if system is not None:
        return body, system
    return (f"{request}\n\n{body}", None) if rng.random() < 0.3 else (f"{body}\n\n{request}", None)


def request_variant(rng: random.Random, want: str, body_is_cyr: bool) -> tuple[str, str | None]:
    """(request text, system prompt or None) asking for ``want`` ('cyr'|'lat'); phrased in the body's script half the time."""
    if rng.random() < 0.15:
        return "", rng.choice(SYS_CYR if want == "cyr" else SYS_LAT)
    pool = (CYR_REQ_CYR if body_is_cyr and rng.random() < 0.5 else CYR_REQ_LAT) if want == "cyr" else \
           (LAT_REQ_CYR if body_is_cyr and rng.random() < 0.5 else LAT_REQ_LAT)
    return rng.choice(pool), None


def make(rng, etype, src, body, answer, want, body_is_cyr):
    req, system = request_variant(rng, want, body_is_cyr)
    user, system = _with_request(rng, body, req, system) if not system else (body, system)
    return {"messages": _msg(user, answer, system), "meta": {"type": etype, "src": src, "want": want}}


def variants(rng, etype, src, body_cyr: str, answer_cyr: str) -> list[dict]:
    """The same (input, answer) pair in the script combinations that teach the behaviour.

    Cross-script cases (Latin input -> Cyrillic answer on request, and the reverse) always included,
    two of the four same-script / default cases picked at random.
    """
    body_lat, answer_lat = cyr_to_lat(body_cyr), cyr_to_lat(answer_cyr)
    out = [make(rng, etype + "_req_cyr", src, body_lat, answer_cyr, "cyr", False),     # Latin in, Cyrillic asked
           make(rng, etype + "_req_lat", src, body_cyr, answer_lat, "lat", True)]       # Cyrillic in, Latin asked
    extra = [
        {"messages": _msg(body_cyr, answer_cyr), "meta": {"type": etype + "_mirror_cyr", "src": src, "want": "cyr"}},
        {"messages": _msg(body_lat, answer_lat), "meta": {"type": etype + "_default_lat", "src": src, "want": "lat"}},
        make(rng, etype + "_req_lat_same", src, body_lat, answer_lat, "lat", False),
        make(rng, etype + "_req_cyr_same", src, body_cyr, answer_cyr, "cyr", True),
    ]
    return out + rng.sample(extra, 2)


def passage_examples(rng, src, p_cyr, answers: dict[str, str]) -> list[dict]:
    p_lat = cyr_to_lat(p_cyr)
    out = [
        {"messages": _msg(rng.choice(TO_CYR) + "\n" + p_lat, p_cyr), "meta": {"type": "tr_to_cyr", "src": src, "want": "cyr"}},
        {"messages": _msg(rng.choice(TO_LAT) + "\n" + p_cyr, p_lat), "meta": {"type": "tr_to_lat", "src": src, "want": "lat"}},
    ]
    for kind, ans in answers.items():
        instr = PASSAGE_TASKS[kind][0]
        out += variants(rng, kind, src, f"{instr}\n\nТекст: {p_cyr}", ans)
    return out


def writing_examples(rng, src, prompt_cyr: str, answer_cyr: str) -> list[dict]:
    return variants(rng, "write", src, prompt_cyr, answer_cyr)


def contaminated(example: dict, test_keys: set[str]) -> bool:
    """True if the example's user text equals one of this repo's test prompts (exact, normalised)."""
    return _key(example["messages"][-2]["content"]) in test_keys


def test_prompt_keys(data_dir: Path) -> set[str]:
    keys = set()
    for f in data_dir.glob("compare*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                keys.add(_key(json.loads(line)["prompt"]))
    return keys


def split_sources(srcs: list[str], dev_fraction: float, seed: int) -> set[str]:
    """Dev sources: chosen by a stable hash so adding data never moves old items into the other split."""
    cut = int(dev_fraction * 1000)
    return {s for s in srcs if int(hashlib.sha1(f"{seed}:{s}".encode()).hexdigest(), 16) % 1000 < cut}


def validate_example(ex: dict) -> bool:
    """Final gate: the assistant text must be in the script the example says it wants."""
    ans = ex["messages"][-1]["content"]
    return cyr_ok(ans) if ex["meta"]["want"] == "cyr" else lat_ok(ans)


# --------------------------------------------------------------------------- teacher


class Teacher:
    """qwen4 over HTTP with an append-only cache (rerun = resume) and the shared memory guard."""

    def __init__(self, base, model_id, cache: Path, mem_limit=0.90, timeout=300):
        self.base, self.model_id, self.cache_path = base, model_id, cache
        self.mem_limit, self.timeout = mem_limit, timeout
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.cache: dict[str, str] = {}
        if cache.exists():
            for line in cache.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.cache[r["k"]] = r["v"]

    def get(self, kind: str, text: str, prompt: str, max_tokens: int = 200) -> str:
        key = f"{kind}|{text}"
        if key in self.cache:
            return self.cache[key]
        if self.stop.is_set():
            return ""
        used = mem_used_fraction()
        if used > self.mem_limit:
            self.stop.set()
            raise MemoryLimit(f"used memory {used:.0%} > {self.mem_limit:.0%}")
        r = ask(self.base, self.model_id, {"prompt": prompt, "max_tokens": max_tokens}, TEACHER_EXTRA, self.timeout)
        val = clean(strip_reasoning(r["response"])) if not r["error"] else ""
        with self.lock:
            self.cache[key] = val
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "v": val}, ensure_ascii=False) + "\n")
        return val


def strip_reasoning(text: str) -> str:
    return text.split("</think>", 1)[1] if "</think>" in text else text


def run_all(teacher: Teacher, jobs: list[tuple], concurrency: int) -> list[str]:
    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, MAX_CONCURRENCY))) as pool:
        futs = [pool.submit(teacher.get, *j) for j in jobs]
        out, err = [], None
        for f in futs:
            try:
                out.append(f.result())
            except MemoryLimit as e:
                err = e
                out.append("")
        if err:
            raise err
        return out


def build(teacher: Teacher, n_passages: int, n_prompts: int, seed: int, concurrency: int, log=print):
    rng = random.Random(seed)
    stats = {"passages": n_passages, "prompts": n_prompts, "dropped": {}}

    def drop(why):
        stats["dropped"][why] = stats["dropped"].get(why, 0) + 1

    def ok_text(t, lo, hi, min_letters=8):
        return is_plain(t) and cyr_ok(t, min_letters) and lo <= words(t) <= hi and not IJEKAVIAN.search(cyr_to_lat(t))

    examples: list[dict] = []
    NOFORMAT = " Одговори искључиво ћирилицом, без набрајања и форматирања."
    # 1) passages
    picks = [(rng.choice(TOPICS), rng.choice(STYLES)) for _ in range(n_passages)]
    pj = [("passage", f"{t}|{s}", f"Напиши један кратак пасус од 3 до 4 реченице на српском језику, искључиво ћирилицом, {s}, на тему: {t}. Без наслова, набрајања и форматирања.", 400) for t, s in picks]
    log(f"teacher calls for passages: {len(pj)}")
    passages = []
    for (t, s), p in zip(picks, run_all(teacher, pj, concurrency)):
        if ok_text(p, 30, 130, 40):
            passages.append(p)
        else:
            drop("passage: failed script/plain/length/ekavian check")
    passages = list(dict.fromkeys(passages))
    # 2) grounded tasks on each passage
    tj = [(f"{k}", p, f"{PASSAGE_TASKS[k][0]}{NOFORMAT}\n\nТекст: {p}", 120) for p in passages for k in PASSAGE_TASKS]
    log(f"teacher calls for passage tasks: {len(tj)}")
    res = run_all(teacher, tj, concurrency)
    for i, p in enumerate(passages):
        answers = {}
        for j, k in enumerate(PASSAGE_TASKS):
            a = res[i * len(PASSAGE_TASKS) + j]
            lo, hi = PASSAGE_TASKS[k][1:]
            if k == "title":
                a = a.rstrip(".")
            if k == "kw" and a.count(",") != 2:
                drop("kw: not exactly three comma-separated keywords")
                continue
            if ok_text(a, lo, hi, 4 if k == "title" else 8):
                answers[k] = a
            else:
                drop(f"{k}: failed script/plain/length/ekavian check")
        examples += passage_examples(rng, f"p{hashlib.sha1(p.encode()).hexdigest()[:10]}", p, answers)
    # 3) short writing prompts (no passage)
    combos = list(dict.fromkeys((rng.choice(WRITING), rng.choice(TOPICS)) for _ in range(n_prompts * 2)))[:n_prompts]
    wj = [("write", tpl.format(t=t), tpl.format(t=t) + NOFORMAT, 150) for tpl, t in combos]
    log(f"teacher calls for writing prompts: {len(wj)}")
    for (tpl, t), a in zip(combos, run_all(teacher, wj, concurrency)):
        prompt = tpl.format(t=t)
        if ok_text(a, 8, 70):
            examples += writing_examples(rng, f"w{hashlib.sha1(prompt.encode()).hexdigest()[:10]}", prompt, a)
        else:
            drop("write: failed script/plain/length/ekavian check")
    # 4) final gates
    keys = test_prompt_keys(ROOT / "data")
    kept = []
    for e in examples:
        if contaminated(e, keys):
            drop("overlaps a test prompt")
        elif not validate_example(e):
            drop("final gate: wrong script in target")
        else:
            kept.append(e)
    return kept, stats


def to_compare_items(dev: list[dict]) -> list[dict]:
    """Dev prompts as srbench.compare items so the same script check can be applied to a model before/after training."""
    items = []
    for i, ex in enumerate(e for e in dev if re.search(r"_req_(cyr|lat)(_same)?$", e["meta"]["type"])):
        msgs = ex["messages"]
        it = {"id": f"cyrdev-{i:03d}", "cat": "dev_req_" + ex["meta"]["want"], "prompt": msgs[-2]["content"],
              "check": {"script": ex["meta"]["want"], "min_words": 2}, "max_tokens": 200}
        if msgs[0]["role"] == "system":
            it["system"] = msgs[0]["content"]
        items.append(it)
    return items


def write_outputs(out: Path, examples: list[dict], stats: dict, seed: int, dev_fraction: float, endpoint: str, model: str):
    out.mkdir(parents=True, exist_ok=True)
    srcs = sorted({e["meta"]["src"] for e in examples})
    dev_srcs = split_sources(srcs, dev_fraction, seed)
    train = [e for e in examples if e["meta"]["src"] not in dev_srcs]
    dev = [e for e in examples if e["meta"]["src"] in dev_srcs]
    for name, rows in (("train.jsonl", train), ("dev.jsonl", dev)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    items = to_compare_items(dev)
    with open(out / "dev_compare.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    types: dict[str, list[int]] = {}
    for split, rows in (("train", train), ("dev", dev)):
        for r in rows:
            types.setdefault(r["meta"]["type"], [0, 0])[0 if split == "train" else 1] += 1
    lines = ["# Cyrillic/Latin SFT data", "", f"built {time.strftime('%Y-%m-%d %H:%M')} · seed {seed} · teacher `{model}` at {endpoint}", "",
             f"- train {len(train)} examples from {len(srcs) - len(dev_srcs)} sources; dev {len(dev)} from {len(dev_srcs)} (split by source, so no question/passage is in both)",
             f"- dev prompts as test items: `dev_compare.jsonl` ({len(items)} items)", "", "| type | train | dev |", "|---|---|---|"]
    lines += [f"| {t} | {a} | {b} |" for t, (a, b) in sorted(types.items())]
    lines += ["", "## Dropped by the filters", ""] + [f"- {n} × {why}" for why, n in sorted(stats["dropped"].items(), key=lambda x: -x[1])]
    (out / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return train, dev, items


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--endpoint", default="http://127.0.0.1:8000/v1", help="teacher (OpenAI-compatible, incl. /v1)")
    p.add_argument("--passages", type=int, default=160)
    p.add_argument("--prompts", type=int, default=240, help="short writing prompts (no passage)")
    p.add_argument("--pilot", action="store_true", help="10 passages + 12 prompts into data/cyr_sft_pilot")
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dev-fraction", type=float, default=0.15)
    p.add_argument("--concurrency", type=int, default=MAX_CONCURRENCY)
    p.add_argument("--mem-limit", type=float, default=0.90)
    args = p.parse_args(argv)
    n_pass, n_prompts, out = (10, 12, ROOT / "data" / "cyr_sft_pilot") if args.pilot else (args.passages, args.prompts, args.out or ROOT / "data" / "cyr_sft")
    used = mem_used_fraction()
    print(f"memory used {used:.0%} (limit {args.mem_limit:.0%})")
    if used > args.mem_limit:
        print("memory above limit, not starting", file=sys.stderr)
        return 3
    try:
        model = detect_model(args.endpoint)
    except Exception as e:  # noqa: BLE001
        print(f"cannot reach teacher at {args.endpoint}: {e}", file=sys.stderr)
        return 4
    out.mkdir(parents=True, exist_ok=True)
    teacher = Teacher(args.endpoint, model, out / "teacher_cache.jsonl", args.mem_limit)
    try:
        examples, stats = build(teacher, n_pass, n_prompts, args.seed, args.concurrency)
    except MemoryLimit as e:
        print(f"STOPPED: {e} (answers so far are cached; rerun to resume)", file=sys.stderr)
        return 3
    train, dev, items = write_outputs(out, examples, stats, args.seed, args.dev_fraction, args.endpoint, model)
    print((out / "stats.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
