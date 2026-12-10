"""Build dataset v3.2 from v3.1: scripted clean-up + fixed evaluation subsets.

Fixes (see docs/PLAN.md §1):
  * U+FFFD replacement chars (corrupted em dashes) -> "—"
  * number-word percentages ("ten% brightness") -> digits
  * records whose end date precedes the start date are dropped
Adds:
  * metadata.lexical_hard = True when the no-model lexical baseline picks the wrong tool
  * eval subsets: test_800 (5/tool), val_160 (2/tool), deterministic

Usage:  python -m t2l.data_clean
"""
from __future__ import annotations

import collections
import json
import random
import re
import shutil

from .common import DATA, SRC_DATA, gold_call, lexical_pick, load_jsonl, load_manifests, request_text, save_jsonl

NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
NUM_WORDS.update({"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
                  "eighty": 80, "ninety": 90})
DATE_PAIRS = [("check_in_date", "check_out_date"), ("start_date", "end_date"), ("pickup_date", "return_date"),
              ("departure_date", "return_date"), ("start_time", "end_time")]


def fix_text(t: str) -> str:
    t = t.replace("�", "—")
    t = re.sub(r"\b(%s)%%" % "|".join(NUM_WORDS), lambda m: f"{NUM_WORDS[m.group(1).lower()]}%", t,
               flags=re.I)
    return t


def reversed_dates(args: dict) -> bool:
    return any(a in args and b in args and str(args[b]) < str(args[a]) for a, b in DATE_PAIRS)


def main():
    out_m = DATA / "manifests"
    out_m.mkdir(parents=True, exist_ok=True)
    for p in (SRC_DATA / "manifests").glob("*.json"):
        shutil.copy(p, out_m / p.name)
    shutil.copy(SRC_DATA / "metadata" / "split_assignments.json", DATA / "split_assignments.json")
    manifests = load_manifests(out_m)

    report = collections.defaultdict(dict)
    for split in ("train", "validation", "test"):
        rows = load_jsonl(SRC_DATA / "data" / f"{split}.jsonl")
        kept, n_fffd, n_numw, n_dates = [], 0, 0, 0
        for r in rows:
            q = request_text(r)
            if "�" in q:
                n_fffd += 1
            new = fix_text(q)
            if new != q.replace("�", "—"):
                n_numw += 1
            if reversed_dates(gold_call(r)["arguments"]):
                n_dates += 1
                continue
            r["messages"][0]["content"] = new
            r["metadata"]["example_type"] = r["metadata"]["quality_flags"][0].split(":")[1]
            r["metadata"]["lexical_hard"] = lexical_pick(manifests[r["app_id"]], new) != gold_call(r)["name"]
            kept.append(r)
        save_jsonl(kept, DATA / f"{split}.jsonl")
        report[split] = {"in": len(rows), "out": len(kept), "fixed_fffd": n_fffd, "fixed_number_word_pct": n_numw,
                         "dropped_reversed_dates": n_dates,
                         "lexical_hard": sum(r["metadata"]["lexical_hard"] for r in kept)}

    # fixed evaluation subsets, stratified per tool
    rng = random.Random(0)
    for split, per_tool, name in (("test", 5, "test_800"), ("validation", 2, "val_160")):
        by_tool = collections.defaultdict(list)
        for r in load_jsonl(DATA / f"{split}.jsonl"):
            by_tool[(r["app_id"], gold_call(r)["name"])].append(r)
        sub = []
        for k in sorted(by_tool):
            sub += rng.sample(by_tool[k], per_tool)
        save_jsonl(sub, DATA / f"{name}.jsonl")
        report[name] = {"n": len(sub), "lexical_hard": sum(r["metadata"]["lexical_hard"] for r in sub)}

    (DATA / "clean_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
