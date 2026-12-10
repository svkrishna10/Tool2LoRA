# Tool-to-LoRA: Project Plan

**Goal:** When an app is installed on an edge device, a hypernetwork reads the app's tool manifest and produces a LoRA adapter for it. At query time, a router picks the app, its adapter is loaded, and a small Qwen model emits the tool call **without the app's full tool schema in the prompt**. A live visual demo shows each step.

Target hardware: Raspberry Pi 5 (8 GB) is the main device. The iPhone 17 and Galaxy A34 serve as the demo screen, and are a stretch goal as LLM hosts (see §8).

---

## ⚡ WEEKEND PLAN (deadline Sun 2026-11-29). This section overrides the rest

The sections below are the full plan. Anything not listed here becomes "future work" in the report.

**Compute:** MX450 (2 GB) can't train an LLM, so it's only for local scripts and running the demo. **Training happens on Colab.** Colab Pro (~$10, L4/A100, longer sessions) is strongly recommended for this week. A free T4 also works for 0.6B, but sessions can drop mid-run. Save checkpoints to Google Drive every N steps.

**Scope cuts:**
| Full plan | Weekend version |
|---|---|
| Qwen3-1.7B + 0.6B | **Qwen3-0.6B only** (trains on a T4 in fp16/fp32; fast on the Pi) |
| LLM-paraphrased dataset v4 | **Scripted clean-up (v3.2)**: drop 73 reversed-date records, fix "ten%"-style numbers, add a "current year" system line, + **tool-subset augmentation** (60 → ~1,500 virtual training apps). No LLM rewrite. The word-matching problem is reported honestly, alongside the lexical baseline. |
| External datasets, negatives, router data | Skipped. The router = embedding similarity, no training. |
| Modes A, A′, B, C | **A (baseline) vs B (ours)**; C if time allows (same model, different prompt, so it's cheap to evaluate) |
| SFT + KL distillation + reconstruction | **SFT loss only** (end-to-end through the frozen base) |
| ONNX export | Hypernetwork runs in **PyTorch on the Pi CPU** (encoder MiniLM 22M + head ~15M params) |
| Full ablations | Rank (4 vs 8) + number of training apps (60 real vs augmented), if time allows |
| 5–7 demo apps, phones as LLM hosts | **3 mini apps + 1 "new install"** app from the test split; phone used only as the screen |
| Eval on all 6,400 test records | Eval on a fixed **800-record test subset** (5 per tool × 160 tools) |

**Hypernetwork (weekend version):** each tool's canonical text → frozen `all-MiniLM-L6-v2` → 384-d embedding → 2-layer self-attention over the tool set + mean pool → app code `z` (512-d) → per-(layer, module) MLP head conditioned on learned layer and module embeddings → LoRA A, B (r = 8) for `q_proj` and `v_proj` in all 28 layers. Qwen3-0.6B: ≈1.15M LoRA params ≈ **2.3 MB f16 per app**. Training uses a batch mixing several apps, with per-sample LoRA applied through `bmm` hooks, so each query in the batch gets its own app's adapter.

**Baselines (same 800 test records):** (1) lexical tool-selection baseline; (2) Qwen3-0.6B zero-shot, Mode A; (3) multi-task SFT LoRA, Mode A (the strong baseline); (4) one generic LoRA for all apps, Mode B (shows whether app-specific weights matter); (5) **hypernetwork LoRA, Mode B (ours)**.

**Day-by-day:**
| Day | Claude (code) | You |
|---|---|---|
| **Mon 23** | Dataset v3.2 cleaner + augmentation + validator; eval harness; Colab training notebook | Set up the Pi: flash OS, `llama.cpp` build, download the Qwen3-0.6B GGUF; get Colab Pro + Drive folder |
| **Tue 24** | Baseline + hypernetwork code finished; Pi speed-test script | Run the baselines and the first hypernetwork run on Colab; run the Pi speed test (Mode A vs B prompt lengths) |
| **Wed 25** | Fix whatever run 1 shows; PEFT → GGUF export; Pi runtime (FastAPI + llama.cpp + adapter factory + router) | Run 2 on Colab; copy the checkpoint to the Pi |
| **Thu 26** (Thanksgiving) | Demo UI: phone shell, 3 animated mini apps, agent trace panel, install flow | Light day |
| **Fri 27** | Integration on the Pi, bug fixes, metrics capture (latency, RAM, adapter-gen time) | Test the demo end-to-end, power meter if available |
| **Sat 28** | Results tables + plots, report draft, slides | Record the demo video |
| **Sun 29** | Buffer / polish | Submit |

**Critical path / risks:** (1) runtime LoRA loading in llama.cpp on the Pi. Test this on Tuesday with a dummy adapter. Fallback: `llama-cpp-python` loading the adapter per app, or keep one server per cached app. (2) Hypernetwork underperforms the generic LoRA on unseen apps. That's still a valid, honest result: report it and keep the demo working with the best available adapter. (3) Colab disconnects. Mitigation: Drive checkpoints and short runs (~1–2 h).

---

## 0. The research claim (fix this first)

Everything else depends on getting the claim right.

Doc-to-LoRA's core idea is **context distillation into generated weights**: a document that would otherwise sit in the prompt is turned into a LoRA by a hypernetwork, so the prompt gets shorter. For us:

| Mode | Prompt contains | Cost per query on Pi | Storage per app |
|---|---|---|---|
| **A. In-context (baseline)** | Full manifest (~1.4–1.7k tokens for 8 tools; grows linearly with tool count) | Full prefill every query (tens of seconds for 1.7B on Pi) | 0 |
| **A′. In-context + cached KV prefix** | Full manifest, prefill cached once per app | Low latency | ~170 MB of KV cache per app (Qwen3-1.7B, 1.5k tokens, f16) |
| **B. Generated LoRA + compact signatures** | `name(req_param, opt_param?)` per tool, ~150 tokens | ~10× less prefill | ~3 MB LoRA |
| **C. Generated LoRA only** | Query only | Minimal | ~3 MB LoRA |

**Main hypothesis:** for **unseen** apps, B (and ideally C) get close to A's accuracy at a small fraction of A's latency and A′'s memory. The gap grows with tool count, so we also run a scaling experiment with 8/16/32 tools per app.

Honest risk: mode C asks the hypernetwork to write exact parameter names of an app it has never seen into the weights. That is hard. Mode B is the realistic headline result. C is the ambitious one, and we report it either way.

> Note: the dataset prompt (prompt1.txt §1.2) says the base LLM receives the full tool definitions alongside the generated adapter. That is Mode A + LoRA. It mostly tests whether the LoRA helps, not whether it *replaces* the context, which is your stated motivation. We evaluate all modes, but B/C are the headline.

---

## 1. Dataset audit (edge_tool_dataset_v3_1)

### What is good
- Structure is clean: 90 apps × 8 tools × 40 examples, no app leaks across splits, every target is schema-valid, 5 example types are balanced.
- Apps really are distinct. Test apps have ≥7 of 8 tools that appear in no training app, which is the right setup for "unseen app" generalization.
- Manifests are real JSON Schema (enums, ranges, formats, required/optional), which works as hypernetwork input.

### Problems found (measured over all 28,800 records with `audit.py`)

| # | Problem | Evidence | Severity |
|---|---|---|---|
| 1 | **Tool selection is mostly string matching.** The request repeats the tool name's words ("build a lighting scene" → `build_lighting_scene`). | 95.6% of requests contain every word of the tool name. A bag-of-words baseline with no model picks the right tool **93.1% of the time on test apps**. | **Critical.** Tool-selection accuracy will saturate for every method, so the hypernetwork's contribution can't be shown. Only argument filling would discriminate. |
| 2 | ~~Broken characters~~ **(retracted)** | The 4,534 "`�`" were correct em dashes (—) that the Windows console displayed wrongly. Not a defect. | None |
| 3 | Logically invalid values | 73 records have end dates before start dates (e.g. check-out May 13, check-in June 1). Number-word percents like "ten% brightness" (12). Values with nonsense units ("learn Spanish targeting $100.00" → `goal_amount`). | Medium |
| 4 | Underspecified requests | "rate a show in the comedy genre" (which show?). `loanwise`-style tools with identical schemas: **28 of 90 apps** have ≥2 tools with byte-identical parameter schemas. | Medium |
| 5 | Template regularity | Same openers everywhere ("I need", "Can you", "Could you", "Help me" ≈ 37% of requests). Mean request is 13 words. | Medium: an in-domain model will overfit to the phrasing |
| 6 | Too few apps for a hypernetwork | 60 training apps = 60 manifest→adapter training points. Text-to-LoRA used ~480 tasks and still struggled with zero-shot. | **Critical for generalization** |
| 7 | Missing data types | No "no tool applies" or "wrong app" examples. No data for routing between apps. No "today's date" context, even though 100% of dates resolve to 2026. | High for the demo (router and refusals) |
| 8 | Thin descriptions | Tool descriptions average 9.5 words; parameter descriptions average 3 words ("Pet name."). | Low–medium: the hypernetwork has little to work with |

**Verdict:** the dataset is a fine *skeleton* (manifests, splits, schema validity) but **not good enough to train on as-is**. Fixes go into v4 (§2). The manifests are mostly reusable. The requests need rewriting.

---

## 2. Dataset v4: what to change

Keep the 90 manifests and splits as the core. Change the following:

1. **Rewrite requests with an LLM paraphraser** (Qwen2.5-7B/Qwen3-8B locally on a GPU, or an API model). Hard constraints:
   - Every argument value must stay present. Check it automatically and drop records that fail.
   - In ≥60% of records, no word of the tool name may appear verbatim (e.g. "my water bowl's been low, how much has Bella drunk since Monday?" → `track_water_intake`).
   - Keep the existing records as an "easy" subset. Report results on **easy / hard** splits, where hard = records the lexical baseline gets wrong.
2. **Clean up:** reject reversed date ranges and number-word percents; re-check value/unit plausibility per parameter.
3. **Add a fixed "today" date** to the system prompt (e.g. `Today is 2026-11-23`) so relative dates resolve deterministically. Optionally vary it per record.
4. **Enrich manifests:** 1–2 sentence tool descriptions and real parameter descriptions. Fix identical-schema tool pairs by adding a distinguishing parameter, or document them as intentional verb-only disambiguation.
5. **Add negative and edge examples (~10–15% of data):**
   - `no_call`: the request belongs to a different app. Target is a fixed `{"kind":"no_tool"}` response, which in the demo triggers "re-route".
   - `clarify` (optional): a required argument is missing → ask for it.
6. **Router data:** every request labeled with `app_id`, plus cross-app hard negatives within the same domain.
7. **More training apps.** This is the most important change for the hypernetwork:
   - **Tool-subset augmentation:** from each training app, sample many "virtual apps" (random 4–8 tool subsets, shuffled order, paraphrased descriptions). 60 apps → ~2–5k distinct manifests. Cheap and effective.
   - **Import external function-calling data** grouped into pseudo-apps by API/category: Salesforce xLAM/APIGen-60k (~3.6k APIs), ToolACE, Glaive-function-calling. Check licenses. This adds hundreds of real-looking apps.
   - Keep the original 20 test apps strictly untouched as the held-out set.
8. **Scaling set:** for ~5 test apps, build 16- and 32-tool versions (merge sibling apps or generate more tools) to show how Mode A degrades while B/C stay flat.

Deliverables: `data_v4/` folder, `build_v4.py`, `validate_v4.py`, and the audit report with before/after numbers.

---

## 3. App packaging: how apps expose tools

An installed app ships an **app package**:

```
apps/<app_id>/
  manifest.json      # tools (what the hypernetwork + executor see)
  ui/                # demo-only: the mini app's UI + tool implementations
  icon.svg
```

### manifest.json (v2 format, MCP-aligned)

Keep the current schema and align field names with the Model Context Protocol tool format, so an "MCP server" can be described as an app later:

```json
{
  "schema_version": "2.0",
  "app_id": "petcare", "app_version": "1.0.0",
  "name": "PetCare",
  "description": "Smart feeding, water, activity and vet reminders for your pets.",
  "domain": "smart_home",
  "tools": [{
    "name": "track_water_intake",
    "description": "Report how much water a pet has drunk from the smart bowl over a period. Use for hydration questions, not feeding.",
    "inputSchema": { "type": "object", "properties": {...}, "required": [...] },
    "annotations": { "readOnlyHint": true, "destructiveHint": false, "requiresConfirmation": false },
    "permissions": ["pets.read"]
  }]
}
```

`execution.risk_level` maps to the annotations. A destructive tool (cancel, delete, pay) gets a confirmation dialog in the demo, which shows safe agent design.

### What goes into the hypernetwork (input)
A **canonical text form** of the manifest. It is deterministic, so the same manifest always gives the same adapter, and the adapter cache is keyed by `sha256(canonical manifest)`:

```
APP PetCare: Smart feeding, water, activity and vet reminders for your pets.
TOOL track_water_intake: Report how much water ... | pet_name:string(req) "Pet name" | start_date:date "..." | water_ml:int[50..2000] "..."
TOOL ...
```

Permissions and timeouts are stripped. They are executor concerns, not language concerns.

Encoded as **one embedding per tool plus one per app header** (a set, order-invariant). See §5.

### What comes out (output)
A standard PEFT LoRA: rank r (8 by default), α = 16, on `q_proj, v_proj` (ablation: + `k,o`, + MLP) for all layers of the base model. It is saved as:
- `adapters/<app_id>@<hash>.safetensors` (PEFT format, used for evaluation in PyTorch)
- `adapters/<app_id>@<hash>.gguf` (llama.cpp runtime adapter on Pi)
- `adapter_meta.json`: base model + hash, rank, generation time, hypernetwork version

Size for Qwen3-1.7B, r=8, q+v, 28 layers ≈ 1.6M params ≈ **3.2 MB f16** per app.

### Compact signatures (Mode B prompt)
Auto-generated from the manifest: `track_water_intake(pet_name, start_date?, water_ml?)`. About 15–25 tokens per tool, compared with about 180 for the full schema.

---

## 4. Base model choice

| Model | Q4_K_M size | Pi 5 decode (est.) | Role |
|---|---|---|---|
| **Qwen3-1.7B** (instruct, native `<tool_call>` format) | ~1.1 GB | ~8–12 tok/s | **Primary** |
| Qwen3-0.6B | ~0.4 GB | ~20–30 tok/s | Fast variant + ablation |
| Qwen2.5-0.5B/1.5B-Instruct | similar | similar | Fallback; T2L/D2L have prior work on Qwen2.5 |

Use Qwen3 with thinking disabled. A tool call is ~30–60 output tokens, so decode takes only a few seconds; **prefill dominates**, which is exactly what LoRA removes. Phase 0 measures the real Pi numbers and replaces these estimates.

Output format: Qwen's native `<tool_call>{"name":..., "arguments":{...}}</tool_call>`, so the chat template works unchanged in llama.cpp. Optional: grammar-constrained decoding (llama.cpp GBNF generated from the manifest's JSON Schema) guarantees valid JSON and valid enum values. It's cheap and makes the demo bulletproof; report results with and without it.

---

## 5. Hypernetwork design

Following Text-to-LoRA (Sakana, 2025) and Doc-to-LoRA:

```
manifest ─► canonical text ─► per-tool chunks ─► Encoder (frozen) ─► tool embeddings {e_1..e_n}
                                                                         │
                                         Set Transformer / Perceiver pooling (order-invariant, any n)
                                                                         │ app code z
             for each (layer ℓ, module m):  MLP( z ⊕ emb(ℓ) ⊕ emb(m) ) ─► A_ℓm (r×d_in), B_ℓm (d_out×r)
```

- **Encoder:** a small frozen text embedder (e.g. Qwen3-Embedding-0.6B or gte-small/MiniLM for speed). Ablation: mean-pooled hidden states of the base LLM itself, which needs no extra model on device.
- **Shared output head** across layers, conditioned on layer and module embeddings (T2L's "L"/"M" variants). Hypernetwork ≈ 20–60M params, small enough to export to ONNX and run on a Pi CPU in seconds.
- B starts near zero, so a freshly initialized hypernetwork ≈ the base model.

### Training objective (staged)
1. **Teacher:** fine-tune the base once with LoRA on all training apps **with the full manifest in context** (multi-task SFT). This is also our strongest baseline.
2. **Hypernetwork loss** = SFT cross-entropy on the tool-call tokens, for a student that sees only the Mode B/C prompt and uses the generated LoRA
   **+ λ · KL(teacher with manifest ‖ student with generated LoRA)** on the same target tokens. This is the context-distillation term, the Doc-to-LoRA recipe, and it gives a much richer signal than labels alone.
3. **Optional reconstruction warm-start:** train per-app "oracle" LoRAs and regress them first. T2L found SFT-trained hypernetworks generalize better than reconstruction-only, so use this only if training is unstable.

Gradient flows through the frozen base model into the hypernetwork. Each step: sample a batch of (virtual) apps → generate their LoRAs → run the student on queries from those apps. Compute: a single 24–48 GB GPU (UMass Unity cluster / Colab A100) handles 1.7B in bf16 with a frozen base. Estimated a few GPU-hours per run.

### Baselines and upper bounds (all evaluated on the 20 unseen test apps)
1. Base model, zero-shot, Mode A.
2. Multi-task SFT model, Mode A (strong baseline; also the teacher).
3. Multi-task SFT model, Mode B (do signatures alone suffice?).
4. Generic LoRA (one adapter for all apps), Mode B/C. This shows whether an *app-specific* adapter matters.
5. **Hypernetwork LoRA, Mode B/C (ours).**
6. Oracle per-app LoRA trained on test-app examples (upper bound, not deployable for new apps).
7. Lexical baseline (tool selection only), for calibration.

---

## 6. Evaluation

**Accuracy** (per split: train apps / validation apps / unseen test apps; per example type; easy vs. hard):
- Tool selection accuracy
- Exact-match full call (name + all arguments)
- Argument precision/recall/F1 (key-level and value-level)
- JSON / schema validity, hallucinated argument rate
- `no_tool` precision/recall
- Router top-1/top-3 with all 90 apps installed

**On-device efficiency** (Pi 5; this is the "on-device" part of the course):
- Time to first token, prefill tok/s, decode tok/s, end-to-end latency per query, for modes A / A′ / B / C
- Peak RAM; storage per app (LoRA vs. KV cache vs. nothing)
- Adapter generation time on the Pi (encoder + hypernetwork), adapter swap/load time
- Energy per query with a USB-C power meter (cheap, and a strong slide)
- Effect of quantization: base model Q8_0 / Q4_K_M / Q4_0; LoRA f16 vs. q8

**Ablations:** LoRA rank (2/4/8/16); target modules; encoder choice; number of training apps (15/30/60/augmented ~2k). The scaling curve is the key evidence that the hypernetwork generalizes. Also: manifest components dropped (no descriptions / no enums), and tool count (8/16/32).

---

## 7. On-device system architecture (Pi 5)

```
┌──────────────────────── Raspberry Pi 5 ────────────────────────┐
│ FastAPI "Agent Runtime"  (WebSocket event stream to the UI)    │
│  ├─ App Registry: installed manifests, hashes, icons           │
│  ├─ Router: query embedding vs. app/tool embeddings (same      │
│  │   encoder as the hypernetwork) → top-k apps + scores        │
│  ├─ Adapter Factory: encoder + hypernet (ONNX Runtime) →       │
│  │   safetensors → GGUF; cached by manifest hash               │
│  ├─ LLM Engine: llama.cpp (llama-server or llama-cpp-python),  │
│  │   base Qwen GGUF + hot-swapped LoRA, GBNF grammar           │
│  ├─ Executor: validate args vs. schema → confirm if risky →    │
│  │   dispatch tool to the app's UI automation                  │
│  └─ Metrics: per-stage timings, RAM, tokens/s                  │
└────────────────────────────────────────────────────────────────┘
               ▲ WebSocket / HTTP on LAN
┌──────── Browser (phone or laptop) ─────────┐
│  "Edge Phone" UI: home screen of mini apps │
│  + Agent panel with a live trace           │
└────────────────────────────────────────────┘
```

Phase 0 must verify **runtime LoRA hot-swap** in llama.cpp. llama.cpp loads LoRA adapters at runtime and `llama-server` can change per-adapter scales per request. Swapping a *newly generated* adapter in without restarting may need `llama-cpp-python` or the C API. Fallback: restart the server (~1–2 s with mmap) or merge the adapter into a cached copy.

---

## 8. The demo ("Muse-style", but reliable)

Instead of driving real websites, which is fragile, slow, and against their terms, we build **original mini apps** as web components inside a phone-shaped UI. Each app's tools are JavaScript functions that **animate the UI the way a user would**: a ghost cursor moves, the search box gets typed into character by character, lists scroll, a card is highlighted and clicked, a confirmation sheet slides up. The agent calls tools, and the tools perform visible UI actions. The result looks like an agent operating the app, and it's deterministic.

**Demo apps (original names, 5–7):** e.g. a food-delivery app ("Snackrun": search restaurants, view menu, add to cart, checkout with confirmation), a ride app, a smart-home app (lights animate), a notes/tasks app, a music player, a travel app. Use test-split manifests for some, so the demo *is* the generalization claim.

**Demo script (≈3 minutes):**
1. **Home screen** with 4 installed apps. The agent panel shows the Pi's stats (model, RAM, adapters cached).
2. **Query:** "get me two veggie burritos from somewhere nearby under $15." The panel animates:
   router bars (Snackrun 0.91, Ridely 0.12 …) → "Loading Snackrun adapter (3.1 MB, 40 ms)" → tool-call tokens streaming → Snackrun opens → cursor types "veggie burrito" → results scroll → filter by price → item added to cart → **confirmation sheet for checkout** → user taps confirm.
3. **Install a new app live:** open the "App Store", install a never-seen app, say "PlantPal". The panel shows "Generating adapter on device…" with the hypernetwork stages and a timer (e.g. 4.2 s). The new adapter appears in the cache.
4. **Query the new app** immediately ("water the fern in the living room every 3 days") → it works with no training.
5. **Side-by-side switch:** the same query in Mode A (full manifest in context), with a visible latency bar: e.g. 24 s vs. 3 s. This is the money shot for an on-device course.
6. Optional: a `no_tool` query gets re-routed or declined gracefully.

Recording: screen capture plus a phone filming the Pi, so the audience sees it run on the device.

**Phones:**
- **100% feasible:** a phone as the demo screen (open the Pi's web UI in Safari/Chrome; looks native, add-to-home-screen).
- **Likely feasible (stretch):** Galaxy A34 running llama.cpp in Termux with precomputed GGUF adapters. The A34's Dimensity 1080 is roughly Pi-class or faster.
- **Hard (stretch-of-stretch):** hypernetwork + LLM natively on iPhone (MLX-Swift or llama.cpp in a Swift app). Possible, but it costs ~1–2 weeks of iOS work that doesn't strengthen the research result. Only if everything else is done.

---

## 9. Implementation phases

Today is 2026-11-23. Times below assume roughly 3–4 weeks to the deadline. Adjust once we know the real date.

| Phase | Work | Output | Est. |
|---|---|---|---|
| **0. Feasibility spikes** | llama.cpp on Pi with Qwen3-0.6B/1.7B Q4 → measure prefill/decode for a 1.5k-token manifest prompt; load a dummy PEFT LoRA → GGUF → runtime swap; ONNX hypernetwork-sized MLP on the Pi | Latency table, swap method decided | 2–3 days |
| **1. Dataset v4** | Fixes in §2 (clean-up, LLM paraphrase, negatives, router labels, augmentation, external import) + validator | `data_v4/`, audit before/after | 4–5 days (parallel with Phase 0) |
| **2. Baselines** | Eval harness; zero-shot; multi-task SFT (teacher); generic LoRA; a few oracle per-app LoRAs | Baseline table | 3 days |
| **3. Hypernetwork** | Encoder + set pooling + LoRA head; SFT + KL training; checkpoint selection on validation apps | First Mode B/C results on test apps | 5–7 days |
| **4. On-device pipeline** | ONNX export, adapter factory, router, FastAPI runtime, GBNF, cache | Working CLI agent on the Pi | 3–4 days (overlaps Phase 3) |
| **5. Demo UI** | Phone shell, 5–7 mini apps with animated tool functions, agent trace panel, app store install flow | Demo | 4–5 days (overlaps) |
| **6. Experiments + write-up** | Ablations, Pi efficiency numbers, energy, report, slides, video | Final deliverables | 3–4 days |

**Minimum viable path** if time gets short: Qwen3-0.6B; Mode B only; tool-subset augmentation (skip external import); 3 demo apps; skip phones.

### Repo layout

```
project/
  data/            v3_1 (original, read-only) + v4 + builders/validators
  manifests/       app packages (manifest.json) incl. demo apps
  t2l/             encoder, hypernet, training (PyTorch), eval harness
  baselines/       zero-shot, multitask SFT, oracle LoRA scripts
  edge/            ONNX export, adapter factory, GGUF convert, router, runtime (FastAPI)
  demo/            web UI (phone shell, mini apps, agent panel)
  experiments/     configs + results (json/csv) + plots
  report/
```

---

## 10. Decisions needed before implementation

1. **Deadline and team size.** This sets how much of §9 we do.
2. **Headline mode:** B (compact signatures) as the main claim with C as the stretch. Recommended.
3. **Dataset fix approach:** LLM paraphrasing. Which generator is available: a local GPU model or an API?
4. **Compute:** Unity cluster / Colab / own GPU for training?
5. **Base model:** Qwen3-1.7B primary + 0.6B fast variant. Recommended.
