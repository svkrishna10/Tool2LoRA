"""Try a trained hypernetwork on any app manifest (e.g. the hand-written sample apps).

  python -m t2l.infer --run runs/hyper_BC --manifest sample_apps/snackrun.json --query "two veggie burritos from Casa Verde"
  python -m t2l.infer --run runs/hyper_BC --apps sample_apps --mode B        # runs sample_apps/queries.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .common import load_jsonl, load_manifest, parse_call, render_prompt, score_call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="hypernet run dir / .pt (omit for the plain base model)")
    ap.add_argument("--manifest")
    ap.add_argument("--query")
    ap.add_argument("--apps", help="folder with <app>.json manifests and queries.jsonl")
    ap.add_argument("--mode", default="B", choices=["A", "B", "C"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--grammar", action="store_true", help="schema-constrained decoding from the manifest")
    args = ap.parse_args()

    from .runtime import DEFAULT_MODEL, app_weights, generate, load_base, load_for_checkpoint

    hn = enc = None
    if args.run:
        B, hn, enc, _ = load_for_checkpoint(args.run, args.model)
    else:
        B = load_base(args.model or DEFAULT_MODEL)
    gcache = None
    if args.grammar:
        from .grammar import GrammarCache
        gcache = GrammarCache(B["tok"])

    if args.apps:
        folder = Path(args.apps)
        manifests = {p.stem: load_manifest(p) for p in folder.glob("*.json")}
        jobs = [(manifests[q["app_id"]], q["request"], q.get("expected")) for q in load_jsonl(folder / "queries.jsonl")]
    else:
        jobs = [(load_manifest(args.manifest), args.query, None)]

    cache, scores = {}, []
    for m, q, gold in jobs:
        if m["app_id"] not in cache:
            t0 = time.time()
            cache[m["app_id"]] = app_weights(hn, enc, m, B["device"])
            if hn:
                print(f"[{m['app_id']}] adapter generated in {time.time() - t0:.2f}s")
        t0 = time.time()
        prompt = render_prompt(B["tok"], args.mode, m, m["tools"], q)
        g = (gcache, gcache.get(m)) if gcache else None
        (txt,), (plen,) = generate(B, [prompt], cache[m["app_id"]], grammar=g)
        call = parse_call(txt)
        line = {"app": m["app_id"], "request": q, "call": call, "prompt_tokens": plen,
                "latency_s": round(time.time() - t0, 2)}
        if gold:
            s = score_call(call, gold, {t["name"]: t for t in m["tools"]})
            scores.append(s)
            line["tool_ok"], line["exact"] = s["tool"], s["exact"]
        print(json.dumps(line, ensure_ascii=False))
    if scores:
        print(f"tool acc {sum(s['tool'] for s in scores) / len(scores):.3f}  "
              f"exact {sum(s['exact'] for s in scores) / len(scores):.3f}  (n={len(scores)})")


if __name__ == "__main__":
    main()
