"""Latency / memory benchmark of the edge path (llama.cpp on CPU), cold prompts (no KV-cache reuse).

Systems compared on the same requests (1 per test app = 20 requests, each answered once):
  A_base      base model, full JSON schemas in the prompt (what you'd do without our method)
  B_base      base model, one-line signatures in the prompt
  B_lora_g    generated LoRA + signatures + grammar
  C_lora_g    generated LoRA, no tool info, grammar      <- ours (default)
  C_lora      generated LoRA, no tool info, no grammar

  python -m edge.bench --model edge_assets/qwen3-0.6b-q8_0.gguf
Writes results_edge/bench_<model>_t<threads>.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from t2l.common import DATA, load_jsonl, load_manifests, request_text

from .engine import Engine

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {  # name: (mode, use_adapter, grammar)
    "A_base": ("A", False, False),
    "B_base": ("B", False, False),
    "B_lora_g": ("B", True, True),
    "C_lora_g": ("C", True, True),
    "C_lora": ("C", True, False),
}


def med(xs):
    return round(statistics.median(xs), 1) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="modal_run/outputs/runs/E6")
    ap.add_argument("--model", default="edge_assets/qwen3-0.6b-q8_0.gguf")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--per_app", type=int, default=1)
    args = ap.parse_args()

    ms = load_manifests()
    recs, seen = [], {}
    for r in load_jsonl(DATA / "test_800.jsonl"):
        if seen.get(r["app_id"], 0) < args.per_app:
            seen[r["app_id"]] = seen.get(r["app_id"], 0) + 1
            recs.append(r)

    import psutil
    eng = Engine(args.run, args.model, threads=args.threads, port=8097, ctx=4096)
    py_rss_before = psutil.Process(os.getpid()).memory_info().rss / 1e6

    # install timing: every test app individually (hypernet + GGUF write), then one server (re)start
    builds = []
    for a in sorted(seen):
        t0 = time.time()
        meta = eng.factory.build(ms[a], force=True)
        builds.append({"app_id": a, "n_tools": meta["n_tools"], "rank": meta["rank"], "bytes": meta["bytes"],
                       "hypernet_ms": 1000 * meta["hypernet_seconds"], "write_ms": 1000 * meta["write_seconds"],
                       "total_ms": 1000 * (time.time() - t0)})
    ev = eng.install([ms[a] for a in sorted(seen)])
    t_one = eng.server.start([eng.apps[sorted(seen)[0]]["meta"]["path"]])
    t_all = eng.server.start([eng.apps[a]["meta"]["path"] for a in sorted(eng.apps)])

    out = {"model": Path(args.model).name, "model_bytes": Path(args.model).stat().st_size, "threads": args.threads,
           "n_requests": len(recs), "install": {
               "hypernet_ms_median": med([b["hypernet_ms"] for b in builds]),
               "write_ms_median": med([b["write_ms"] for b in builds]),
               "adapter_bytes_median": med([b["bytes"] for b in builds]),
               "adapter_rank_range": [min(b["rank"] for b in builds), max(b["rank"] for b in builds)],
               "server_start_s_1_adapter": round(t_one, 2), f"server_start_s_{len(builds)}_adapters": round(t_all, 2),
               "factory_load_s": round(eng.factory.load_seconds, 2)}, "systems": {}}
    for name, (mode, ada, gram) in SYSTEMS.items():
        rows = []
        for r in recs:
            res = eng.call(r["app_id"], request_text(r), grammar=gram, mode=mode, use_adapter=ada, cache=False)
            rows.append({"prompt_tokens": res["prompt_tokens"], **res["timings"]})
        out["systems"][name] = {
            "prompt_tokens": med([x["prompt_tokens"] for x in rows]),
            "prompt_ms": med([x["prompt_ms"] for x in rows]),
            "gen_ms": med([x["gen_ms"] for x in rows]),
            "gen_tokens": med([x["gen_tokens"] for x in rows]),
            "gen_tok_per_s": med([x["gen_tok_per_s"] for x in rows]),
            "wall_ms": med([x["wall_ms"] for x in rows]),
            "wall_ms_p90": sorted(x["wall_ms"] for x in rows)[int(0.9 * len(rows)) - 1]}
        print(name, json.dumps(out["systems"][name]), flush=True)
    out["memory_mb"] = {"llama_server_rss": round(eng.server.memory_mb() or 0),
                        "python_rss_hypernet_minilm": round(psutil.Process(os.getpid()).memory_info().rss / 1e6),
                        "python_rss_before_install": round(py_rss_before)}
    eng.close()
    od = ROOT / "results_edge"
    od.mkdir(exist_ok=True)
    p = od / f"bench_{Path(args.model).stem}_t{args.threads}.json"
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["install"]), json.dumps(out["memory_mb"]))
    print("wrote", p)


if __name__ == "__main__":
    main()
