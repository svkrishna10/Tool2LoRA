"""Mode-C experiment comparison: one Markdown report + plots from results/<exp>_C_{val,test}[_g].json.

  python report/mode_c_report.py --results modal_run/outputs/results
Writes report/mode_c_report.md and report/mode_c_*.png.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["E0", "E1", "E3", "E4a", "E4b", "E6", "E7", "E12"]
DESC = {"E0": "v1 (B+C mixed, 256-d, rank 8 q,v)", "E1": "train on mode C only", "E3": "app vector 1024",
        "E4a": "rank 16, q,k,v,o", "E4b": "rank 16, q,k,v,o + MLP up/down", "E6": "per-tool LoRA slices",
        "E7": "per-layer cross-attention", "E12": "Qwen hidden-state encoder"}
BUCKETS = ["parse_fail", "invented_tool", "wrong_tool", "unknown_param", "missing_required", "wrong_value",
           "missing_optional", "extra_optional"]


def load(results: Path):
    out = {}
    for p in results.glob("*_C_*.json"):
        m = re.fullmatch(r"(.+)_C_(val|test)(_g)?", p.stem)
        if m:
            out.setdefault(m.group(1), {})[m.group(2) + ("_g" if m.group(3) else "")] = json.loads(p.read_text())
    return out


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    data = load(Path(args.results))
    exps = sorted(data, key=lambda e: (ORDER.index(e) if e in ORDER else 99, e))
    g = lambda e, k, met="exact_match": data[e].get(k, {}).get("overall", {}).get(met)

    L = ["# Mode C experiments", "",
         "Mode C = no tool information in the prompt; only the hypernetwork-generated LoRA. "
         "`+G` = grammar-constrained decoding from the manifest (0 prompt tokens). "
         "val = val_320 (10 unseen validation apps, used for selection); test = test_800 (20 unseen test apps).", "",
         "## Exact match (%)", "",
         "| Exp | Change | val | val +G | **test** | **test +G** | test tool acc | test arg F1 | test hard EM |",
         "|---|---|---|---|---|---|---|---|---|"]
    for e in exps:
        hard = data[e].get("test", {}).get("lexical_hard", {}).get("exact_match")
        L.append(f"| {e} | {DESC.get(e, '')} | {pct(g(e, 'val'))} | {pct(g(e, 'val_g'))} | **{pct(g(e, 'test'))}** | "
                 f"**{pct(g(e, 'test_g'))}** | {pct(g(e, 'test', 'tool_acc'))} | {pct(g(e, 'test', 'arg_f1'))} | "
                 f"{pct(hard)} |")
    L += ["", "## Why calls fail (test, % of all records, primary bucket)", "",
          "| Exp | grammar | " + " | ".join(BUCKETS) + " |", "|---|---|" + "---|" * len(BUCKETS)]
    for e in exps:
        for k in ("test", "test_g"):
            eb = data[e].get(k, {}).get("error_buckets", {}).get("primary_pct_of_all", {})
            if k in data[e]:
                L.append(f"| {e} | {'yes' if k.endswith('_g') else 'no'} | "
                         + " | ".join(str(eb.get(b, 0)) for b in BUCKETS) + " |")
    (HERE / "mode_c_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: skipped plots)")
        return
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(exps)), 4))
    w = 0.38
    xs = range(len(exps))
    ax.bar([x - w / 2 for x in xs], [100 * (g(e, "test") or 0) for e in exps], w, label="test")
    ax.bar([x + w / 2 for x in xs], [100 * (g(e, "test_g") or 0) for e in exps], w, label="test + grammar")
    ax.set_xticks(list(xs), exps)
    ax.set_ylabel("exact match (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Mode C on 20 unseen test apps")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "mode_c_exact.png", dpi=150)
    print("wrote", HERE / "mode_c_exact.png")


if __name__ == "__main__":
    main()
