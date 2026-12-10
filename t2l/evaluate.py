"""Evaluate one configuration on a fixed subset and write metrics + predictions.

  python -m t2l.evaluate --lexical                                   # no-model baseline
  python -m t2l.evaluate --mode A --name zeroshot_A                  # base model, full schemas in context
  python -m t2l.evaluate --mode B --run runs/hyper_BC --name hyper_B # generated LoRA + signatures
  python -m t2l.evaluate --mode C --run runs/hyper_BC --name hyper_C # generated LoRA only

Results go to results/<name>.json and results/<name>.preds.jsonl. `python -m t2l.evaluate --table`
prints a comparison table of everything in results/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .common import DATA, ROOT, data_file, aggregate, gold_call, lexical_pick, load_jsonl, load_manifests, request_text, save_jsonl

RESULTS = ROOT / "results"


def lexical(records, manifests):
    scores = []
    for r in records:
        ok = int(lexical_pick(manifests[r["app_id"]], request_text(r)) == gold_call(r)["name"])
        scores.append({"parsed": 1, "tool": ok, "exact": 0, "tp": 0, "fp": 0, "fn": 0, "schema_valid": 0,
                       "hallucinated_keys": 0})
    return {"overall": aggregate(scores)}


def table():
    rows = []
    for p in sorted(RESULTS.glob("*.json")):
        m = json.loads(p.read_text())
        o = m["overall"]
        h = m.get("lexical_hard", {})
        rows.append((p.stem, o["tool_acc"], o["exact_match"], o["arg_f1"], o.get("schema_valid", 0),
                     h.get("exact_match", float("nan")), m.get("mean_prompt_tokens", 0), m.get("n_records", o["n"])))
    hdr = f"{'config':28s} {'tool':>6s} {'exact':>6s} {'argF1':>6s} {'valid':>6s} {'hardEM':>7s} {'ptoks':>6s} {'n':>5s}"
    print(hdr + "\n" + "-" * len(hdr))
    for r in rows:
        print(f"{r[0]:28s} {r[1]:6.3f} {r[2]:6.3f} {r[3]:6.3f} {r[4]:6.3f} {r[5]:7.3f} {r[6]:6.0f} {r[7]:5d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="test_800", help="file in data/v3_2 without .jsonl, or a .jsonl path")
    ap.add_argument("--mode", choices=["A", "B", "C"])
    ap.add_argument("--run", help="training run dir (uses best.pt) or a .pt path; omit for the plain base model")
    ap.add_argument("--model", default=None, help="base model; defaults to the one the run was trained on")
    ap.add_argument("--name")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lexical", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--grammar", action="store_true", help="schema-constrained decoding from the app manifest")
    args = ap.parse_args()

    if args.table:
        return table()
    RESULTS.mkdir(exist_ok=True)
    manifests = load_manifests()
    recs = load_jsonl(data_file(args.subset))
    if args.limit:
        recs = recs[: args.limit]

    if args.lexical:
        met = lexical(recs, manifests)
        name = args.name or f"lexical_{args.subset}"
        (RESULTS / f"{name}.json").write_text(json.dumps(met, indent=2))
        print(json.dumps(met["overall"], indent=2))
        return

    from .errors import bucket_summary
    from .runtime import DEFAULT_MODEL, evaluate, load_base, load_for_checkpoint

    hn = enc = None
    if args.run:  # base model wired exactly as the checkpoint was trained (rank, alpha, targets)
        B, hn, enc, _ = load_for_checkpoint(args.run, args.model)
    else:
        B = load_base(args.model or DEFAULT_MODEL)
    gcache = None
    if args.grammar:
        from .grammar import GrammarCache
        gcache = GrammarCache(B["tok"])
    t0 = time.time()
    met, preds = evaluate(B, recs, manifests, args.mode, hn, enc, batch_size=args.batch_size, log_every=80,
                          gcache=gcache)
    met["error_buckets"] = bucket_summary(preds, manifests)
    met.update({"mode": args.mode, "run": args.run, "model": B["model_name"], "subset": args.subset,
                "grammar": bool(args.grammar), "n_records": len(recs), "wall_s": round(time.time() - t0, 1)})
    name = args.name or f"{Path(args.run).name if args.run else 'base'}_{args.mode}"
    (RESULTS / f"{name}.json").write_text(json.dumps(met, indent=2))
    save_jsonl(preds, RESULTS / f"{name}.preds.jsonl")
    print(json.dumps(met["overall"], indent=2))
    if "lexical_hard" in met:
        print("lexical-hard exact:", round(met["lexical_hard"]["exact_match"], 3))


if __name__ == "__main__":
    main()
