"""Error buckets: *why* a predicted call is wrong.

Per record, every applicable label (multi-label) plus one primary bucket in this priority order:
  parse_fail       no parsable tool call
  invented_tool    tool name that is not in the app
  wrong_tool       another of the app's tools
  unknown_param    argument key not in the tool's schema (e.g. `language_level` for `reading_level`)
  missing_required a required argument the gold call has is absent
  wrong_value      key right, value wrong (sub-typed: enum / number / date / string / other)
  missing_optional an optional argument the gold call has is absent
  extra_optional   a valid optional argument the gold call doesn't have

  python -m t2l.errors results/E0_C_val.preds.jsonl
"""
from __future__ import annotations

import collections
import json
import sys

from .common import _norm, load_jsonl, load_manifests, tool_schema

PRIORITY = ["parse_fail", "invented_tool", "wrong_tool", "unknown_param", "missing_required", "wrong_value",
            "missing_optional", "extra_optional"]


def value_kind(spec: dict) -> str:
    if "enum" in spec:
        return "enum"
    if spec.get("type") in ("integer", "number"):
        return "number"
    if spec.get("format") in ("date", "date-time"):
        return "date"
    if spec.get("type") == "string":
        return "string"
    return "other"


def classify(pred: dict | None, gold: dict, manifest: dict) -> dict:
    tools = {t["name"]: t for t in manifest["tools"]}
    if pred is None:
        return {"labels": ["parse_fail"], "primary": "parse_fail", "value_kinds": []}
    if pred["name"] != gold["name"]:
        lab = "wrong_tool" if pred["name"] in tools else "invented_tool"
        return {"labels": [lab], "primary": lab, "value_kinds": []}
    schema = tool_schema(tools[gold["name"]])
    props, req = schema.get("properties", {}), set(schema.get("required", []))
    p, g = pred["arguments"], gold["arguments"]
    labels, kinds = [], []
    if any(k not in props for k in p):
        labels.append("unknown_param")
    if any(k in req and k not in p for k in g):
        labels.append("missing_required")
    wrong = [k for k in g if k in p and _norm(p[k]) != _norm(g[k])]
    if wrong:
        labels.append("wrong_value")
        kinds = [value_kind(props.get(k, {})) for k in wrong]
    if any(k not in req and k not in p for k in g):
        labels.append("missing_optional")
    if any(k in props and k not in g for k in p):
        labels.append("extra_optional")
    primary = next((l for l in PRIORITY if l in labels), None)
    return {"labels": labels, "primary": primary, "value_kinds": kinds}


def bucket_summary(preds: list[dict], manifests: dict) -> dict:
    """Counts over the *wrong* predictions (exact == 0)."""
    wrong = [p for p in preds if not p["score"]["exact"]]
    prim, multi, kinds = collections.Counter(), collections.Counter(), collections.Counter()
    for p in wrong:
        c = classify(p["pred"], p["gold"], manifests[p["app_id"]])
        prim[c["primary"]] += 1
        multi.update(c["labels"])
        kinds.update(c["value_kinds"])
    n = len(preds)
    return {"n": n, "n_wrong": len(wrong),
            "primary": {k: prim[k] for k in PRIORITY if prim[k]},
            "primary_pct_of_all": {k: round(100 * prim[k] / max(n, 1), 1) for k in PRIORITY if prim[k]},
            "any_label": {k: multi[k] for k in PRIORITY if multi[k]},
            "wrong_value_kinds": dict(kinds)}


def main():
    preds = load_jsonl(sys.argv[1])
    print(json.dumps(bucket_summary(preds, load_manifests()), indent=2))


if __name__ == "__main__":
    main()
