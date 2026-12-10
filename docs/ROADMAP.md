# Tool-to-LoRA: Roadmap v3, focused on mode C

**Goal:** make mode C work (no tool information in the prompt, only the generated LoRA) on apps the hypernetwork has never seen. Starting point, hypernetwork v1 (`hyper_BC`) on the 10 validation apps: **90.0% right tool, 56.9% exact call, 0.69 argument F1**.

**Hardware rule:** whatever wins must deploy as *base GGUF + a standard LoRA (any rank) + an optional grammar*, run by llama.cpp; the hypernetwork runs once per app install on the CPU.

**Deferred** (later, for the full report): word-matching baseline, zero-shot with full schemas / signatures, in-context SFT, one generic LoRA for all apps.

**Dropped** (decided 2026-11-27): renaming augmentation, longer training, alternative sentence encoders (bge/gte, Qwen3-Embedding), token-level sentence encoder, context distillation, generated training apps / scaling curve.

**Status 2026-12-02:** Phases 0–3 done, baselines run, grammar v2 (any key order + trailing newline,
`t2l/gbnf.py`), edge runtime + llama.cpp parity + CPU latency done, demo built (`EDGE.md`). Results:
`report/final_report.md`.

**Status 2026-12-03:** paraphrase training done (`t2l/paraphrase.py`, `modal_run/paraphrase_app.py`, data in
`data/v3_2_nat/`). Natural test set: mode C + grammar 44 → 62 (E6p), mode B 66 → 87; demo sentences C 9 → 13/21,
B 15 → 17/21. A generic LoRA trained on the same data matches E6p in mode C (60, 15/21). Open: moving to the Pi.

---

## Phase 0: Measurement infrastructure (code only)

| # | What | Why |
|---|---|---|
| 0.1 | **Error buckets**: every mode-C miss → wrong tool / unknown parameter name / missing required arg / extra optional arg / wrong value (enum, number, date, string) | Shows *why* C fails |
| 0.2 | **Constrained decoding** flag in eval (`--grammar`): output forced valid against the app's JSON Schema (`lm-format-enforcer` in HF; llama.cpp GBNF on the Pi) | Second column for every experiment, at zero prompt cost |
| 0.3 | **`val_320`** (4 per tool) for model selection; `test_800` (20 unseen apps) for final numbers | 160 records ≈ ±4% noise |
| 0.4 | **Experiment jobs** on Modal: train → eval mode C on val_320 + test_800, ± grammar → error buckets, saved under the experiment name | One command per experiment, run in parallel |
| 0.5 | `report/mode_c_report.py`: comparison table + plots across experiments | Running comparison |

**E0:** v1 scored this way (mode C, ± grammar, error buckets). The reference for everything below.

---

## Phase 1: One-change experiments (run in parallel)

Each starts from v1's settings and changes one thing.

| ID | Change | Hypothesis | Pi impact |
|---|---|---|---|
| **E1** | Train on **mode C only** (v1 mixed B and C 50/50) | All capacity goes to C | none |
| **E3** | **App vector 256 → 1024** | Control: does the vector size limit C? | hypernet slightly larger |
| **E4a** | **Bigger adapter**: rank 16, modules q,k,v,o | More room in the weights for names | adapter ~5 MB |
| **E4b** | E4a + MLP up/down projections | Even more room | adapter ~15 MB |

≈ $0.80 per run on an L4 (E4b a bit more).

## Phase 2: Architecture

| ID | Change | What it tests | Pi impact |
|---|---|---|---|
| **E6** | **Per-tool LoRA slices**: `ΔW = B_app A_app (rank 4) + Σ_tools B_t A_t (rank 2 each)`, rank = 4 + 2·n_tools | Capacity that grows with the number of tools | plain LoRA, variable rank |
| **E7** | **Per-layer cross-attention** (Perceiver): each (layer, module) has its own learned query over all tool/param vectors, no single pooled vector | Removes the single bottleneck | none at runtime |
| **E12** | **Base model's own hidden states as the encoder** (Doc-to-LoRA style): manifest text → frozen Qwen3-0.6B → per-token states → hypernet (replaces MiniLM) | Exact identifiers survive as the model's own token representations | one extra Qwen forward per install; llama.cpp can output per-token embeddings |

Phase 1 results decide the Phase 2 starting config (e.g. if E1 wins, Phase 2 trains on C only).

## Phase 3: Combine, confirm, check deployability

1. **v2 = stack of the winners** (winner = beats E0 on val_320 by more than the noise).
2. v2 with **3 seeds**; report mean ± spread on test_800, ± grammar.
3. **Ablate back**: remove each component from v2 once.
4. **Deployment check**: export v2 adapters to GGUF, base Q8_0 / Q4_K_M, mode C + grammar in llama.cpp on the laptop CPU; confirm accuracy survives; measure adapter-generation time on the CPU.
5. Sample apps (Snackrun, PlantPal, TuneBox) with v2.

---

## Metrics per experiment (mode C)
Tool accuracy, exact match, argument P/R/F1, schema-valid rate, hallucinated keys per call, error buckets; each **± grammar**; val_320 + test_800; easy vs. lexical-hard; plus training time, hypernet size, adapter size, adapter-generation time.

## Budget
| Step | Modal cost (est.) |
|---|---|
| Phase 0 + E0 | ~$0.50 |
| Phase 1 (E1, E3, E4a, E4b) | ~$4 |
| Phase 2 (E6, E7, E12) | ~$4 |
| Phase 3 (v2 × 3 seeds + ablations) | ~$5 |
| **Total** | **~$13–14** of the $30 |
