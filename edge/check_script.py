"""Run the demo script (demo/script.jsonl) through the edge engine and report which sentences work.

A sentence passes if the tool is right and every expected argument has the expected value
(extra optional arguments are listed but allowed: the app can show them).

  python -m edge.check_script --run modal_run/outputs/runs/E6 --model edge_assets/qwen3-0.6b-q8_0.gguf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from t2l.common import _norm, load_manifest, load_manifests

from .engine import Engine

ROOT = Path(__file__).resolve().parents[1]
DEMO_APPS = {"cityride": ROOT / "data" / "v3_2" / "manifests" / "cityride.json",
             "snackrun": ROOT / "sample_apps" / "snackrun.json"}


def check(call, exp):
    if not call or call["name"] != exp["name"]:
        return False, []
    got = {k: _norm(v) for k, v in call["arguments"].items()}
    ok = all(k in got and got[k] == _norm(v) for k, v in exp["arguments"].items())
    extra = [k for k in got if k not in exp["arguments"]]
    return ok, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="modal_run/outputs/runs/E6")
    ap.add_argument("--model", default="edge_assets/qwen3-0.6b-q8_0.gguf")
    ap.add_argument("--script", default="demo/script.jsonl")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mode", default="C", choices=["A", "B", "C"])
    ap.add_argument("--no_adapter", action="store_true", help="base model only (baseline)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    items = [json.loads(l) for l in open(ROOT / args.script, encoding="utf-8") if l.strip()]
    eng = Engine(args.run, args.model, threads=args.threads)
    eng.install([load_manifest(DEMO_APPS[a]) for a in sorted({i["app_id"] for i in items})])
    rows, n_ok = [], {True: 0, False: 0}
    for it in items:
        row = {"app_id": it["app_id"], "request": it["request"], "expected": it["expected"]}
        for g in (True, False):
            r = eng.call(it["app_id"], it["request"], grammar=g, mode=args.mode, use_adapter=not args.no_adapter)
            ok, extra = check(r["call"], it["expected"])
            n_ok[g] += ok
            row["grammar" if g else "no_grammar"] = {"call": r["call"], "ok": ok, "extra_args": extra,
                                                    "timings": r["timings"]}
        rows.append(row)
        g = row["grammar"]
        print(f"[{'PASS' if g['ok'] else 'FAIL'}] {it['app_id']:9s} {it['request']}\n"
              f"        -> {json.dumps(g['call'])}  (no grammar: {'ok' if row['no_grammar']['ok'] else 'x'})",
              flush=True)
    eng.close()
    summary = {"mode": args.mode, "adapter": not args.no_adapter, "n": len(items), "pass_grammar": n_ok[True], "pass_no_grammar": n_ok[False]}
    print(json.dumps(summary))
    out = ROOT / (args.out or f"results_edge/demo_script_{args.mode}{'_base' if args.no_adapter else ''}.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
