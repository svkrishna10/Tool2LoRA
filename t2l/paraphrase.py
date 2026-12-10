"""Natural-phrasing paraphrases of the templated requests (no GPU code here).

The generator (an instruct LLM on Modal, see modal_run/paraphrase_app.py) rewrites each request the way a
real user would type it. A paraphrase is kept only if every argument value of the gold call can still be
read from it (names, IDs, titles, numbers and enum words verbatim; dates and times in any common wording)
and it introduces no new numbers, so the gold call stays correct without a second labelling pass.

  build_prompt(rec, manifest)      -> chat messages for the generator
  check(rec, text)                 -> (ok, reason)
  make_records(rec, texts, k, tag) -> up to k validated paraphrase records
"""
from __future__ import annotations

import re

from .common import gold_call, request_text

SYSTEM = (
    "You rewrite requests that a user sends to an AI assistant inside a mobile app. Make each rewrite "
    "sound like something a real person would actually type or say: casual or polite, a question or a "
    "command, sometimes with a short reason or context. Describe what the person wants in everyday words "
    "instead of repeating the app's feature name (for example \"How much would a ride to the airport "
    "cost?\" instead of \"Estimate the ride fare to the airport\").\n"
    "Rules:\n"
    "1. Keep exactly the same request and every detail in it. Do not add new details, options or requests, "
    "and do not drop any.\n"
    "2. Copy every specific value exactly as written in the original: names, IDs, quoted titles, numbers, "
    "amounts, dates, times and category words (e.g. 'comedy', 'XL', 'time reached').\n"
    "3. If the original says \"rather than X\" or \"not X\", the rewrite must still ask only for the second thing.\n"
    "4. At most 35 words. Output only the rewritten request, nothing else."
)

_WORDS = {n: w for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                     "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_ISO = re.compile(r"\d{4}-\d\d-\d\d(?:T\d\d:\d\d(?::\d\d)?)?$")


def norm(s: str) -> str:
    s = s.lower().replace("_", " ").replace("\u2014", " ").replace("\u2019", "'")
    return re.sub(r"\s+", " ", s)


def build_prompt(rec: dict, manifest: dict) -> list[dict]:
    call = gold_call(rec)
    tool = next(t for t in manifest["tools"] if t["name"] == call["name"])
    user = (f"App: {manifest['name']} ({manifest['description']})\n"
            f"Feature used: {tool['description']}\n"
            f"Original request: {request_text(rec)}\n"
            "Rewrite:")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def _number_forms(v, orig: str) -> list[str]:
    cands = [str(v), f"{v:,}", f"{v:g}"]
    if isinstance(v, float):
        cands += [f"{v:.2f}", f"{v:,.2f}", f"{v:.1f}"]
        if v.is_integer():
            cands.append(str(int(v)))
    if isinstance(v, int) and v in _WORDS:
        cands.append(_WORDS[v])
    return [c for c in cands if re.search(rf"(?<![\w.]){re.escape(c)}(?![\w]|\.\d)", orig)]


def date_ok(value: str, text: str) -> bool:
    """The text states the same date (and time) as the ISO value, in any common wording."""
    t = norm(text)
    mo, d = int(value[5:7]), int(value[8:10])
    if value[:10] in t:
        date_hit = True
    else:
        mon = _MONTHS[mo - 1] + r"[a-z]*\.?"
        dd = rf"0?{d}(?:st|nd|rd|th)?"
        date_hit = bool(re.search(rf"\b{mon}\s+(?:the\s+)?{dd}\b|\b{dd}\s+(?:of\s+)?{mon}\b|\b0?{mo}/0?{d}\b", t))
    if not date_hit:
        return False
    if len(value) <= 10:
        return True
    h, mi = int(value[11:13]), int(value[14:16])
    h12, ap = (h % 12 or 12), ("am" if h < 12 else "pm")
    pats = [rf"\b0?{h}:{mi:02d}\b", rf"\b{h12}:{mi:02d}\s*{ap}\b"]
    if mi == 0:
        pats += [rf"\b{h12}\s*{ap}\b", rf"\b{h12}\s*o'clock\b"]
        pats += [r"\bnoon\b"] if h == 12 else []
        pats += [r"\bmidnight\b"] if h == 0 else []
    return any(re.search(p, t) for p in pats)


def required_spans(rec: dict) -> list[str]:
    """Surface strings (normalized) that a valid paraphrase of `rec` must contain (dates: see date_ok)."""
    orig = norm(request_text(rec))
    spans = []
    for v in gold_call(rec)["arguments"].values():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            forms = _number_forms(v, orig)
            if forms:
                spans.append(forms[0])
            continue
        for item in (v if isinstance(v, list) else [v]):
            s = norm(str(item))
            if not _ISO.match(str(item)) and s in orig:
                spans.append(s)
    return list(dict.fromkeys(spans))


def _numbers(text: str) -> set[int]:
    return {int(float(x.replace(",", ""))) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def check(rec: dict, text: str) -> tuple[bool, str]:
    t = text.strip().strip('"').strip()
    if not t or "\n" in t or len(t) > 320:
        return False, "format"
    if norm(t) == norm(request_text(rec)):
        return False, "identical"
    if re.search(r"\b(rewrite|original request|feature used)\b", t, re.I):
        return False, "leak"
    nt = norm(t)
    for s in required_spans(rec):
        if s not in nt:
            return False, f"missing:{s}"
    args = gold_call(rec)["arguments"].values()
    isos = [v for v in args if isinstance(v, str) and _ISO.match(v)]
    if not all(date_ok(v, t) for v in isos):
        return False, "missing:date"
    # no invented numbers (amounts, counts, times): each number must be in the original or part of a date value
    allowed = _numbers(request_text(rec))
    for v in isos:
        allowed |= {int(v[:4]), int(v[5:7]), int(v[8:10])}
        if len(v) > 10:
            allowed |= {int(v[11:13]), int(v[11:13]) % 12 or 12, int(v[14:16])}
    if _numbers(t) - allowed:
        return False, "new_number"
    return True, "ok"


def tool_phrase_overlap(rec: dict, text: str) -> bool:
    """True if the paraphrase still contains the tool name as a phrase (e.g. 'estimate ride fare')."""
    return norm(gold_call(rec)["name"]) in norm(text)


def make_records(rec: dict, texts: list[str], k: int, tag: str) -> list[dict]:
    seen, ok = set(), []
    for t in texts:
        t = t.strip().strip('"').strip()
        if norm(t) in seen or not check(rec, t)[0]:
            continue
        seen.add(norm(t))
        ok.append(t)
    ok.sort(key=lambda t: tool_phrase_overlap(rec, t))  # prefer rewrites that avoid the tool's own words
    out = []
    for i, t in enumerate(ok[:k]):
        r = {**rec, "record_id": f"{rec['record_id']}-{tag}{i}", "messages": [{"role": "user", "content": t}]}
        r["metadata"] = {**rec["metadata"], "paraphrase_of": rec["record_id"], "natural": True,
                         "generator_tag": tag, "tool_phrase": tool_phrase_overlap(rec, t)}
        out.append(r)
    return out
