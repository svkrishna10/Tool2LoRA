"""Does the llama.cpp edge path give the same answers as the PyTorch evaluation? And how fast is it?

Runs mode C (+/- grammar) through Engine on the first N test records of every test app and compares with
the PyTorch predictions for the same checkpoint (results/<exp>_C_test[_g].preds.jsonl).

  python -m edge.parity --run modal_run/outputs/runs/E6 --exp E6 --model edge_assets/qwen3-0.6b-q8_0.gguf
Writes results_edge/parity_<exp>_<model>.json (+ .preds.jsonl).
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import time
from pathlib import Path

from t2l.common import DATA, _norm, gold_call, load_jsonl, load_manifests, request_text, score_call

from .engine import Engine

ROOT = Path(__file__).resolve().parents[1]


def same_call(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a["name"] == b["name"] and {k: _norm(v) for k, v in a["arguments"].items()} == \
        {k: _norm(v) for k, v in b["arguments"].items()}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--exp", required=True, help="name of the PyTorch results, e.g. E6")
    ap.add_argument("--model", default="edge_assets/qwen3-0.6b-q8_0.gguf")
    ap.add_argument("--pt_results", default="modal_run/outputs/results")
    ap.add_argument("--per_app", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results_edge")
    args = ap.parse_args()

    manifests = load_manifests()
    recs = load_jsonl(DATA / "test_800.jsonl")
    per = collections.defaultdict(list)
    for r in recs:
        if len(per[r["app_id"]]) < args.per_app:
            per[r["app_id"]].append(r)
    sample = [r for a in sorted(per) for r in per[a]]

    eng = Engine(args.run, args.model, threads=args.threads)
    install = eng.install([manifests[a] for a in sorted(per)])
    print(json.dumps({k: v for k, v in install.items() if k != "adapters"}), flush=True)

    out = {"exp": args.exp, "model": Path(args.model).name, "threads": args.threads, "n": len(sample),
           "install": install, "server_rss_mb": None, "modes": {}}
    rows = []
    for grammar in (True, False):
        pt_file = Path(args.pt_results) / f"{args.exp}_C_test{'_g' if grammar else ''}.preds.jsonl"
        pt = {p["record_id"]: p for p in load_jsonl(pt_file)} if pt_file.exists() else {}
        scores, agree, lat = [], [], collections.defaultdict(list)
        t0 = time.time()
        for r in sample:
            m = manifests[r["app_id"]]
            res = eng.call(r["app_id"], request_text(r), grammar=grammar, cache=False)
            sc = score_call(res["call"], gold_call(r), {t["name"]: t for t in m["tools"]})
            scores.append(sc)
            if r["record_id"] in pt:
                agree.append(int(same_call(res["call"], pt[r["record_id"]]["pred"])))
            for k, v in res["timings"].items():
                lat[k].append(v)
            lat["prompt_tokens"].append(res["prompt_tokens"])
            rows.append({"record_id": r["record_id"], "grammar": grammar, "request": res["request"],
                         "gold": gold_call(r), "pred": res["call"], "pt_pred": pt.get(r["record_id"], {}).get("pred"),
                         "score": sc, "timings": res["timings"], "prompt_tokens": res["prompt_tokens"]})
        pt_exact = [pt[r["record_id"]]["score"]["exact"] for r in sample if r["record_id"] in pt]
        key = "grammar" if grammar else "no_grammar"
        out["modes"][key] = {
            "edge_exact": sum(s["exact"] for s in scores) / len(scores),
            "edge_tool_acc": sum(s["tool"] for s in scores) / len(scores),
            "pytorch_exact_same_records": (sum(pt_exact) / len(pt_exact)) if pt_exact else None,
            "agreement_with_pytorch": (sum(agree) / len(agree)) if agree else None,
            "latency_ms": {k: {"median": statistics.median(v), "p90": pct(v, 0.9)} for k, v in lat.items()
                           if v and all(x is not None for x in v)},
            "seconds": round(time.time() - t0, 1)}
        print(key, json.dumps(out["modes"][key]), flush=True)
    out["server_rss_mb"] = eng.server.memory_mb()
    eng.close()
    od = ROOT / args.out
    od.mkdir(exist_ok=True)
    stem = f"parity_{args.exp}_{Path(args.model).stem}_t{args.threads}"
    (od / f"{stem}.json").write_text(json.dumps(out, indent=2))
    with open(od / f"{stem}.preds.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("wrote", od / f"{stem}.json")


if __name__ == "__main__":
    main()
