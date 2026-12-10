"""Figures for the README and the paper, read from the result files in the repository.

  python report/figures.py   -> docs/figures/*.png (README) and paper/figures/*.pdf (paper)

Accuracy: results/gpu/*.json (test_800, constrained decoding on). Latency: results_edge/pi/bench_*.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GPU = ROOT / "results" / "gpu"
OUT_PNG = ROOT / "docs" / "figures"
OUT_PDF = ROOT / "paper" / "figures"

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def res(name):
    d = json.loads((GPU / f"{name}.json").read_text())
    return d["mean_prompt_tokens"], 100 * d["overall"]["exact_match"]


def save(fig, stem):
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=220)
    fig.savefig(OUT_PDF / f"{stem}.pdf")
    plt.close(fig)


def acc_vs_tokens():
    pts = [("Zero-shot A", "zeroshot_A_g", "base"), ("Zero-shot B", "zeroshot_B_g", "base"),
           ("Zero-shot C", "zeroshot_C_g", "base"), ("Shared LoRA A", "sftA_A_g", "lora"),
           ("Shared LoRA B", "generic_B_g", "lora"), ("Shared LoRA C", "generic_C_g", "lora"),
           ("Ours B", "E6_B_g", "ours"), ("Ours C", "E6_C_test_g", "ours")]
    style = {"base": dict(marker="o", mfc="white", mec="0.45", ms=5),
             "lora": dict(marker="s", mfc="0.65", mec="0.25", ms=5),
             "ours": dict(marker="D", mfc="black", mec="black", ms=5.5)}
    offs = {"Zero-shot A": (-6, 6, "right"), "Zero-shot B": (6, 3, "left"), "Zero-shot C": (6, -10, "left"),
            "Shared LoRA A": (0, 6, "center"), "Shared LoRA B": (7, -9, "left"), "Shared LoRA C": (6, -10, "left"),
            "Ours B": (-7, 3, "right"), "Ours C": (6, 3, "left")}
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for mode_x in (63, 281, 1257):
        ax.axvline(mode_x, color="0.88", lw=0.6, zorder=0)
    for label, f, kind in pts:
        x, y = res(f)
        ax.plot([x], [y], linestyle="none", zorder=3, **style[kind])
        dx, dy, ha = offs[label]
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks([63, 281, 1257])
    ax.set_xticklabels(["63\n(C)", "281\n(B)", "1,257\n(A)"])
    ax.set_xlim(40, 2600)
    ax.set_ylim(40, 105)
    ax.set_xlabel("Prompt tokens (mode)")
    ax.set_ylabel("Exact match (%)")
    save(fig, "acc_vs_tokens")


def pi_latency():
    d = json.loads((ROOT / "results_edge" / "pi" / "bench_qwen3-0.6b-q4_k_m_t4.json").read_text())["systems"]
    rows = [("Base model, mode A", "A_base"), ("Base model, mode B", "B_base"),
            ("Ours, mode B", "B_lora_g"), ("Ours, mode C", "C_lora_g")]
    fig, ax = plt.subplots(figsize=(3.4, 1.55))
    for i, (label, k) in enumerate(rows):
        p, g = d[k]["prompt_ms"] / 1000, d[k]["gen_ms"] / 1000
        y = len(rows) - 1 - i
        ax.barh(y, p, color="0.15", height=0.6, label="Prompt processing" if i == 0 else None)
        ax.barh(y, g, left=p, color="0.72", height=0.6, label="Generation" if i == 0 else None)
        ax.text(p + g + 0.8, y, f"{d[k]['wall_ms'] / 1000:.1f} s", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 60)
    ax.set_xlabel("Seconds per request")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "pi_latency")


if __name__ == "__main__":
    acc_vs_tokens()
    pi_latency()
    print("wrote", sorted(p.name for p in OUT_PNG.glob("*.png")))
