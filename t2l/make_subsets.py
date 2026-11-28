"""Extra fixed evaluation subsets (does not touch the existing ones).

  val_320: 4 records per validation tool (80 tools), used for model selection in the mode-C
           experiments. 160 records give ~±4% noise, too coarse to separate experiments.

  python -m t2l.make_subsets
"""
from __future__ import annotations

import collections
import random

from .common import DATA, gold_call, load_jsonl, save_jsonl


def main():
    by_tool = collections.defaultdict(list)
    for r in load_jsonl(DATA / "validation.jsonl"):
        by_tool[(r["app_id"], gold_call(r)["name"])].append(r)
    rng = random.Random(320)
    sub = []
    for k in sorted(by_tool):
        sub += rng.sample(by_tool[k], 4)
    save_jsonl(sub, DATA / "val_320.jsonl")
    print(f"val_320: {len(sub)} records, {sum(r['metadata']['lexical_hard'] for r in sub)} lexical-hard")


if __name__ == "__main__":
    main()
