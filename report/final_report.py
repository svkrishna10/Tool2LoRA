"""Full comparison report: accuracy (GPU eval, test_800), edge parity + latency (llama.cpp CPU), demo script.

  python report/final_report.py
Reads modal_run/outputs/results, modal_run/outputs/results_grammar_v1, results_edge.
Writes report/final_report.md and report/final_*.png.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "report"
RES = ROOT / "results" / "gpu"  # metric files copied from the Modal volume (modal_run/outputs/results)
RES_V1 = ROOT / "modal_run" / "outputs" / "results_grammar_v1"  # local only; section 4 is skipped without it
RES_NAT = ROOT / "results" / "gpu_nat"
EDGE = ROOT / "results_edge"
BUCKETS = ["parse_fail", "invented_tool", "wrong_tool", "unknown_param", "missing_required", "wrong_value",
           "missing_optional", "extra_optional"]


def load(name, d=RES):
    p = d / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def m(r, k="exact_match"):
    return None if r is None else r.get("overall", {}).get(k)


def hard(r):
    return None if r is None else r.get("lexical_hard", {}).get("exact_match")


def toks(r):
    return None if r is None else r.get("mean_prompt_tokens")


def pct(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f}"


# system name -> (result name, description, family)
SYSTEMS = [
    ("lexical", "lexical", "word-overlap tool picker (no model)", "baseline"),
    ("zero-shot A", "zeroshot_A", "base model, full JSON schemas in prompt", "baseline"),
    ("zero-shot B", "zeroshot_B", "base model, one-line signatures", "baseline"),
    ("zero-shot C", "zeroshot_C", "base model, no tool info", "baseline"),
    ("SFT A", "sftA_A", "one fine-tuned LoRA for all apps, full schemas in prompt", "baseline"),
    ("generic LoRA B", "generic_B", "one fine-tuned LoRA for all apps, signatures", "baseline"),
    ("generic LoRA C", "generic_C", "one fine-tuned LoRA for all apps, no tool info", "baseline"),
    ("ours v1, B", "E0_B", "hypernetwork LoRA (v1) + signatures", "ours"),
    ("ours E6, B", "E6_B", "hypernetwork LoRA (E6 slices) + signatures", "ours"),
    ("ours v1, C", "E0_C_test", "hypernetwork LoRA (v1), no tool info", "ours"),
    ("ours E6, C", "E6_C_test", "hypernetwork LoRA (E6 slices), no tool info", "ours"),
]
EXPS = [("E0", "v1: B+C, 256-d, rank 8 q,v"), ("E1", "train mode C only"), ("E3", "app vector 1024-d"),
        ("E4a", "rank 16 q,k,v,o"), ("E4b", "rank 16 q,k,v,o + MLP"), ("E6", "per-tool LoRA slices (4 + 2/tool)"),
        ("E7", "per-layer cross-attention"), ("E12", "Qwen hidden-state encoder"),
        ("E6q", "E6 on q,k,v,o"), ("E6r8", "E6 with app rank 8"), ("E0r4", "v1 at rank 4 (control for E6)")]


def gname(n):
    return n + "_g" if not n.endswith("_test") else n + "_g"


def main():
    L = ["# Tool-to-LoRA: final comparison", "",
         "Test set: `test_800` = 800 requests on **20 apps never seen in training**. Exact match = right tool and "
         "exactly the right arguments. `+G` = grammar-constrained decoding built from the app manifest "
         "(0 prompt tokens; grammar v2 = any key order + trailing newline, see section 4). "
         "Accuracy numbers come from the PyTorch/GPU evaluation; section 5 checks that llama.cpp on a CPU matches it.", ""]

    L += ["## Key findings", "",
          "1. **No tool info in the prompt (mode C) works on unseen apps**: hypernetwork LoRA + grammar reaches "
          "87–89% exact (E6: 88.0 ± 0.7 over 3 seeds) with ~63 prompt tokens, vs 96.6% for a fine-tuned model "
          "that reads ~1,260 tokens of full schemas (20× more prompt).",
          "2. **The grammar does most of the work; the per-app adapter adds little**: with the same grammar v2, one "
          "generic LoRA reaches 85.5% and the base model 50.5%. The hypernetwork adds only ~+2 points (87.2, or "
          "88.0 over 3 seeds; equal on lexically hard requests, 84.6 vs 84.6). Under the buggy grammar v1 the gap "
          "looked like +7 (79.8 for the generic LoRA).",
          "3. **Without the grammar, mode C fails on parameter names** (~45% of requests invent a name such as "
          "`theme` for `art_theme`). The grammar, built from the same manifest at 0 prompt tokens, removes that class.",
          "4. **Hypernetwork architecture barely matters on this benchmark**: all variants (v1, per-tool slices, "
          "cross-attention, bigger adapters, Qwen encoder) land within ~2 points; differences are close to seed noise.",
          "5. **Caveat: the benchmark's requests are templated** and mostly contain the tool's own words (a generic LoRA "
          "picks the right tool 95% of the time without seeing the manifest). On a natural rewrite of the test set "
          "mode C + grammar drops to 44%. Training on natural paraphrases (section 7) lifts it to 62% and the "
          "demo sentences from 9/21 to 13/21, but then **a single generic LoRA does as well (60%, 15/21)**: the "
          "hypernetwork's advantage on the templated benchmark does not carry over to natural requests.",
          "6. **It runs on a Raspberry Pi 5**: mode B ~3.6 s and mode C ~1.7 s per request vs ~52 s with full "
          "schemas in the prompt (32 s just to read it); installing an app takes ~0.5 s of hypernetwork + ~2 s "
          "llama-server reload; ~2.2 GB RAM in total. On the laptop CPU: llama.cpp reproduces the PyTorch calls (99% identical with Q8), ~1 s per request "
          "on a laptop with Q4 vs ~20 s when the full schemas are in the prompt (11 s of that is just reading the prompt); an app installs in ~0.2 s "
          "(hypernetwork) + <1 s (llama-server reload); ~1.3 GB RAM for llama-server.", ""]

    # 1. main table
    L += ["## 1. All systems (test_800)", "",
          "| System | What | prompt tokens | exact | **exact +G** | tool acc +G | arg F1 +G | hard exact +G |",
          "|---|---|---|---|---|---|---|---|"]
    points = []
    for label, name, what, fam in SYSTEMS:
        r, rg = load(name), load(gname(name))
        if r is None and rg is None:
            continue
        tk = toks(r) or toks(rg)
        L.append(f"| {label} | {what} | {tk:.0f} | {pct(m(r))} | **{pct(m(rg))}** | {pct(m(rg, 'tool_acc'))} | "
                 f"{pct(m(rg, 'arg_f1'))} | {pct(hard(rg))} |" if tk else
                 f"| {label} | {what} | 0 | {pct(m(r))} | **{pct(m(rg))}** | {pct(m(r, 'tool_acc'))} | — | — |")
        if tk and (m(rg) is not None or m(r) is not None):
            points.append((label, tk, max(x for x in (m(r), m(rg)) if x is not None), fam))
    L += ["", "*Lexical only picks a tool (no arguments), so its exact match is 0; its tool accuracy is shown.*", ""]

    # 2. mode-C experiments
    L += ["## 2. Mode-C experiments (no tool info in the prompt)", "",
          "| Exp | Change | val exact +G | test exact | **test exact +G** | test tool acc +G | test hard +G |",
          "|---|---|---|---|---|---|---|"]
    for e, d in EXPS:
        r, rg, vg = load(f"{e}_C_test"), load(f"{e}_C_test_g"), load(f"{e}_C_val_g")
        if r is None and rg is None:
            continue
        L.append(f"| {e} | {d} | {pct(m(vg))} | {pct(m(r))} | **{pct(m(rg))}** | {pct(m(rg, 'tool_acc'))} | {pct(hard(rg))} |")
    seeds = [m(load(n)) for n in ("E6_C_test_g", "E6_s1_C_test_g", "E6_s2_C_test_g")]
    seeds_ng = [m(load(n)) for n in ("E6_C_test", "E6_s1_C_test", "E6_s2_C_test")]
    v1s = [m(load("E0_C_test_g"))]
    if all(s is not None for s in seeds):
        L += ["", f"**E6 over 3 seeds:** test exact +G = {100 * statistics.mean(seeds):.1f} ± "
                  f"{100 * statistics.stdev(seeds):.1f} (seeds: {', '.join(pct(s) for s in seeds)}); "
                  f"without grammar {100 * statistics.mean(seeds_ng):.1f} ± {100 * statistics.stdev(seeds_ng):.1f}. "
                  f"v1 (1 seed): {pct(v1s[0])}."]
    L.append("")

    # 3. error buckets
    L += ["## 3. Why calls fail (test, % of all records)", "",
          "| System | grammar | " + " | ".join(BUCKETS) + " |", "|---|---|" + "---|" * len(BUCKETS)]
    for label, name in [("ours E6, C", "E6_C_test"), ("ours v1, C", "E0_C_test"), ("ours E6, B", "E6_B"),
                        ("SFT A", "sftA_A"), ("zero-shot A", "zeroshot_A")]:
        for g in (False, True):
            r = load(gname(name) if g else name)
            if r and "error_buckets" in r:
                eb = r["error_buckets"]["primary_pct_of_all"]
                L.append(f"| {label} | {'yes' if g else 'no'} | " + " | ".join(str(eb.get(b, 0)) for b in BUCKETS) + " |")
    L.append("")

    # 4. grammar v1 -> v2
    L += ["## 4. Grammar fix (v1 → v2)", "",
          "v1 compiled the JSON schema directly: keys had to follow schema order (3.7% of gold calls were "
          "unreachable) and the JSON had to end exactly at `}`, which forbade the model's natural closing token "
          "`\"}}\\n\"`, so it kept adding optional arguments. v2 (`t2l/gbnf.py`) allows any key order (each key once, "
          "required keys enforced) and a trailing newline; all 28,727 gold calls are accepted.", "",
          "| System | exact +G (v1) | exact +G (v2) | extra_optional v1 → v2 |", "|---|---|---|---|"]
    for label, name in [("ours E6, C", "E6_C_test"), ("ours v1, C", "E0_C_test"), ("ours v1, B", "E0_B"),
                        ("SFT A", "sftA_A"), ("zero-shot A", "zeroshot_A"), ("zero-shot B", "zeroshot_B")]:
        a, b = load(gname(name), RES_V1), load(gname(name))
        if a and b:
            ea = a.get("error_buckets", {}).get("primary_pct_of_all", {}).get("extra_optional", "—")
            eb = b.get("error_buckets", {}).get("primary_pct_of_all", {}).get("extra_optional", "—")
            L.append(f"| {label} | {pct(m(a))} | {pct(m(b))} | {ea} → {eb} |")
    L.append("")

    # 5. edge
    L += ["## 5. On-device path (llama.cpp on CPU, 4 threads)", "",
          "Laptop: Intel i5-1135G7, on battery. Raspberry Pi 5: 8 GB, Cortex-A76 @ 2.4 GHz, desk fan "
          "(max 70.8 °C, no throttling during the runs; `results_edge/pi/thermal.log`).", ""]
    for f, dev in [(f, "laptop") for f in sorted(EDGE.glob("parity_*.json"))] +                   [(f, "Raspberry Pi 5") for f in sorted((EDGE / "pi").glob("parity_*.json"))]:
        d = json.loads(f.read_text())
        L += [f"**Parity on the {dev}, {d['exp']} on {d['model']}** ({d['n']} test requests, 5 per test app):", "",
              "| decoding | llama.cpp exact | PyTorch exact (same requests) | same call as PyTorch | median latency |",
              "|---|---|---|---|---|"]
        for k, v in d["modes"].items():
            L.append(f"| {k} | {pct(v['edge_exact'])} | {pct(v['pytorch_exact_same_records'])} | "
                     f"{pct(v['agreement_with_pytorch'])} | {v['latency_ms']['wall_ms']['median']:.0f} ms |")
        L.append("")
    for f, dev in [(f, "laptop") for f in sorted(EDGE.glob("bench_*.json"))] +                   [(f, "Raspberry Pi 5") for f in sorted((EDGE / "pi").glob("bench_*.json"))]:
        d = json.loads(f.read_text())
        ins = d["install"]
        L += [f"**Latency on the {dev}, {d['model']}** ({d['model_bytes'] / 1e6:.0f} MB, {d['threads']} threads, cold prompts, "
              f"median over {d['n_requests']} requests):", "",
              "| System | prompt tokens | prompt (ms) | generate (ms) | tok/s | total (ms) |", "|---|---|---|---|---|---|"]
        for k, v in d["systems"].items():
            L.append(f"| {k} | {v['prompt_tokens']:.0f} | {v['prompt_ms']:.0f} | {v['gen_ms']:.0f} | "
                     f"{v['gen_tok_per_s']} | **{v['wall_ms']:.0f}** |")
        caps = [k for k, v in d["systems"].items() if v.get("gen_tokens") and v["gen_tokens"] >= 160]
        if caps:
            L += ["", f"*{', '.join(caps)}: the base model usually does not stop after the call and runs to the "
                      f"160-token limit, so its generate time is an upper bound; its prompt time alone is the fair "
                      f"comparison.*"]
        L += ["", f"Install an app: hypernetwork {ins['hypernet_ms_median']:.0f} ms + GGUF write "
                  f"{ins['write_ms_median']:.0f} ms (adapter {ins['adapter_bytes_median'] / 1e6:.1f} MB, rank "
                  f"{ins['adapter_rank_range'][0]}–{ins['adapter_rank_range'][1]}); llama-server start "
                  f"{ins['server_start_s_1_adapter']} s with 1 adapter. Memory: llama-server "
                  f"{d['memory_mb']['llama_server_rss']} MB, hypernetwork + MiniLM process "
                  f"{d['memory_mb']['python_rss_hypernet_minilm']} MB.", ""]

    # 6. demo script
    rows = []
    for f, label in [("demo_script_C.json", "ours E6, C"), ("demo_script_B.json", "ours E6, B"),
                     ("demo_script_C_E6p.json", "ours E6p (+paraphrases), C"),
                     ("demo_script_B_E6p.json", "ours E6p (+paraphrases), B"),
                     ("demo_script_C_generic_p.json", "generic LoRA (+paraphrases), C"),
                     ("pi/demo_script_B_E6p.json", "ours E6p, B — on the Raspberry Pi (Q4)"),
                     ("pi/demo_script_C_E6p.json", "ours E6p, C — on the Raspberry Pi (Q4)"),
                     ("demo_script_A_base.json", "zero-shot A"), ("demo_script_B_base.json", "zero-shot B")]:
        p = EDGE / f
        if p.exists():
            s = json.loads(p.read_text())["summary"]
            rows.append(f"| {label} | {s['pass_grammar']}/{s['n']} | {s['pass_no_grammar']}/{s['n']} |")
    if rows:
        L += ["## 6. Natural demo sentences (CityRide = training app, SnackRun = never seen)", "",
              "21 hand-written, natural requests (`demo/script.jsonl`), run through llama.cpp. Pass = right tool "
              "and every expected argument right.", "", "| System | pass +G | pass, no grammar |", "|---|---|---|",
              *rows, "",
              "The gap to the test set comes from phrasing: training requests are templated "
              "(\"Schedule a ride pickup picking up at X to Y starting at ...\"), demo requests are not.", ""]

    # 7. natural phrasing
    nat = [("zero-shot A", None, "zeroshot_A_nat"), ("zero-shot B", None, "zeroshot_B_nat"),
           ("SFT A", "sftA_A_g", "sftA_A_nat"), ("ours v1, B", "E0_B_g", "E0_B_nat"), ("ours E6, B", "E6_B_g", "E6_B_nat"),
           ("ours E6p, B", "E6p_B_g", "E6p_B_nat"), ("generic LoRA (+para), B", "generic_p_B_g", "generic_p_B_nat"),
           ("generic LoRA, C", "generic_C_g", "generic_C_nat"), ("ours E6, C", "E6_C_test_g", "E6_C_nat"),
           ("generic LoRA (+para), C", "generic_p_C_g", "generic_p_C_nat"), ("ours E6p, C", "E6p_C_g", "E6p_C_nat")]
    if load("E6p_C_nat_g", RES_NAT):
        stats = {k: json.loads((ROOT / "data" / "v3_2_nat" / f"{k}.stats.json").read_text())
                 for k in ("train_nat", "test_800_nat")}
        L += ["## 7. Natural phrasing (paraphrase training)", "",
              f"`test_800_nat`: each test request rewritten the way a person would say it by Qwen3-8B "
              f"(`modal_run/paraphrase_app.py`, `t2l/paraphrase.py`); a rewrite is kept only if every argument value "
              f"can still be read from it and no new numbers appear, so the gold call stays valid. "
              f"{stats['test_800_nat']['kept']} of 800 requests kept; only "
              f"{pct(stats['test_800_nat']['tool_phrase_rate'])}% still contain the tool name. Training rewrites come "
              f"from a different model (Qwen2.5-7B): {stats['train_nat']['kept']:,} rewrites of "
              f"{stats['train_nat']['records_with_paraphrase']:,} training requests. `+para` runs train on the "
              f"original requests plus these rewrites and select on original + natural validation requests "
              f"(1 seed each).", "",
              "| System | test_800 exact +G | **test_800_nat exact +G** | nat tool acc +G | nat exact, no grammar |",
              "|---|---|---|---|---|"]
        for label, orig, n in nat:
            rg, r0 = load(n + "_g", RES_NAT), load(n, RES_NAT)
            o = load(orig) or load(orig, RES_NAT) if orig else load(n.replace("_nat", "") + "_g")
            L.append(f"| {label} | {pct(m(o))} | **{pct(m(rg))}** | {pct(m(rg, 'tool_acc'))} | {pct(m(r0))} |")
        L += ["", "Paraphrase training fixes most of the phrasing gap in mode B (66 → 87) and part of it in mode C "
                  "(44 → 62), at a cost of ~6 points on the templated test set. With the same data, a single generic "
                  "LoRA matches the hypernetwork in mode C (60 vs 62, within seed noise): on natural requests the "
                  "remaining errors are mostly wrong tools (tool accuracy ~77%), and the grammar, which lists the "
                  "app's tool names, carries most of the per-app information.", ""]

    (HERE / "final_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    plot(points)


def plot(points):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: skipped plots)")
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for label, tk, acc, fam in points:
        c = "#1d6bff" if fam == "ours" else "#8a93a6"
        ax.scatter(tk, 100 * acc, s=60, color=c, zorder=3)
        ax.annotate(label, (tk, 100 * acc), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("prompt tokens per request (log scale)")
    ax.set_ylabel("best exact match on unseen apps (%)")
    ax.set_title("Accuracy vs prompt size (blue = ours)")
    ax.grid(alpha=.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "final_acc_vs_tokens.png", dpi=150)
    print("wrote", HERE / "final_acc_vs_tokens.png")


if __name__ == "__main__":
    main()
