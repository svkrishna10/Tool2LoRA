"""Phase 0: does the system work on real-service schemas? Runs agent/phase0/requests.jsonl through the edge engine.

Scores per request (grammar on, as deployed):
  tool     right tool
  pass     right tool and every expected argument has the expected value (extra optional arguments allowed,
           as in edge/check_script.py)
  lenient  like pass, but free-text strings match if one contains the other after dropping punctuation, and
           "T15:00" equals "T15:00:00"

  python -m agent.phase0.evaluate --run modal_run/outputs/runs/E6p --model edge_assets/qwen3-0.6b-q4_k_m.gguf
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from edge.engine import Engine
from t2l.common import _norm, load_manifest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def _soft(v):
    if isinstance(v, str):
        s = re.sub(r"[^\w@:.\- ]", "", v.casefold()).strip()
        s = re.sub(r"T(\d\d:\d\d)$", r"T\1:00", s, flags=re.I)  # 15:00 == 15:00:00
        return re.sub(r"\s+", " ", s)
    if isinstance(v, list):
        return [_soft(x) for x in v]
    if isinstance(v, dict):
        return {k: _soft(x) for k, x in v.items()}
    return _norm(v)


def _match(got, exp, lenient):
    if not lenient:
        return _norm(got) == _norm(exp)
    g, e = _soft(got), _soft(exp)
    if isinstance(g, str) and isinstance(e, str) and g and e:
        return g == e or g in e or e in g
    return g == e


def check(call, exp, lenient=False):
    if not call or call["name"] != exp["name"]:
        return False
    args = call["arguments"]
    return all(k in args and _match(args[k], v, lenient) for k, v in exp["arguments"].items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="modal_run/outputs/runs/E6p")
    ap.add_argument("--model", default="edge_assets/qwen3-0.6b-q4_k_m.gguf")
    ap.add_argument("--modes", default="B,C")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(HERE / "requests.jsonl", encoding="utf-8") if l.strip()]
    manifests = [load_manifest(p) for p in sorted((HERE / "manifests").glob("*.json"))]
    eng = Engine(ROOT / args.run, ROOT / args.model, threads=args.threads)
    ev = eng.install(manifests)
    print("installed:", [(a["app_id"], a.get("rank")) for a in ev["adapters"]], f"{ev['total_seconds']}s", flush=True)

    rows, summary = [], {}
    for mode in args.modes.split(","):
        per_app = defaultdict(lambda: defaultdict(int))
        for it in items:
            r = eng.call(it["app_id"], it["request"], grammar=True, mode=mode)
            exps = [it["expected"]] + it["also_ok"]
            res = {"tool": bool(r["call"]) and r["call"]["name"] == it["expected"]["name"],
                   "pass": any(check(r["call"], e) for e in exps),
                   "lenient": any(check(r["call"], e, lenient=True) for e in exps)}
            c = per_app[it["app_id"]]
            c["n"] += 1
            for k, v in res.items():
                c[k] += v
            c["prompt_tokens"] += r["prompt_tokens"] or 0
            c["wall_ms"] += r["timings"]["wall_ms"]
            rows.append({"mode": mode, **it, "call": r["call"], **res, "prompt_tokens": r["prompt_tokens"],
                         "wall_ms": r["timings"]["wall_ms"]})
            mark = "PASS" if res["pass"] else ("~ok" if res["lenient"] else ("tool" if res["tool"] else "FAIL"))
            print(f"[{mode}] [{mark:4s}] {it['app_id']:13s} {it['request']}\n"
                  f"             -> {json.dumps(r['call'], ensure_ascii=False)}", flush=True)
        tot = defaultdict(int)
        for c in per_app.values():
            for k, v in c.items():
                tot[k] += v
        fmt = lambda c: {"n": c["n"], "tool": c["tool"], "pass": c["pass"], "lenient": c["lenient"],  # noqa: E731
                         "prompt_tokens_avg": round(c["prompt_tokens"] / c["n"]),
                         "wall_ms_avg": round(c["wall_ms"] / c["n"])}
        summary[mode] = {"all": fmt(tot), **{a: fmt(c) for a, c in sorted(per_app.items())}}
    eng.close()

    print("\n" + json.dumps(summary, indent=1))
    out = ROOT / (args.out or f"results_edge/phase0_{Path(args.run).name}.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"run": args.run, "model": args.model, "install": ev, "summary": summary,
                               "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
