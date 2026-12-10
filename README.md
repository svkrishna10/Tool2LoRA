# Tool-to-LoRA

**Tool calling for unseen apps on a Raspberry Pi, with the tool descriptions moved out of the prompt and into a generated adapter.**

A small language model normally learns about an app's tools by reading their JSON schemas in its prompt. On an edge device that prompt is the main cost: for a typical app it is about 1,250 tokens, and reading it takes 32 seconds on a Raspberry Pi 5 before the model writes a single word.

Tool-to-LoRA moves that knowledge out of the prompt. A hypernetwork reads the app's manifest once, at install time, and generates a LoRA adapter for **Qwen3-0.6B**. With the adapter in place, the model calls the app's tools from a much shorter prompt, or from no tool description at all.

| Prompt mode | What the prompt contains | Prompt tokens | Exact match, unseen apps | Pi 5 latency |
|---|---|---|---|---|
| **A**: full schemas (fine-tuned shared LoRA) | every tool's JSON schema | 1,257 | 96.6 % | 51.7 s ¹ |
| **B**: signatures (ours) | one line per tool: `name(arg: type, opt?: type)` | 281 | 96.1 % | **3.6 s** |
| **C**: nothing (ours) | the app's name only | 63 | 87.2 % (88.0 ± 0.7, 3 seeds) | **1.7 s** |

<sub>Accuracy: 800 requests on 20 apps never seen in training (`test_800`). Latency: median per request on a Raspberry Pi 5 (8 GB), Q4_K_M model, 4 threads. ¹ Base model with full schemas; the prompt alone takes 32.4 s.</sub>

---

## Contents
1. [How it works](#1-how-it-works)
2. [Implementation](#2-implementation)
3. [Setup](#3-setup)
4. [Performance analysis](#4-performance-analysis)
5. [Repository layout](#5-repository-layout)
6. [Limitations and next steps](#6-limitations-and-next-steps)

---

## 1. How it works

### Install time: manifest → adapter (once per app)

```mermaid
flowchart LR
    M["App manifest<br/>(tools + JSON schemas)"] --> E["Split into elements<br/>app · tool · parameter"]
    E --> ENC["MiniLM encoder<br/>(frozen, 384-d)"]
    ENC --> SET["Set encoder<br/>2-layer transformer"]
    SET --> APP["App-level LoRA<br/>rank 4"]
    SET --> TOOL["Per-tool LoRA slices<br/>rank 2 each"]
    APP --> CAT["Concatenate on the rank axis<br/>rank = 4 + 2 × tools"]
    TOOL --> CAT
    CAT --> G["GGUF LoRA file<br/>(5.7 MB for 8 tools)"]
    M --> GR["GBNF grammar<br/>of valid calls"]
```

### Request time: request → tool call

```mermaid
flowchart LR
    U["User request"] --> P["Prompt in mode A, B or C"]
    P --> L["llama-server<br/>Qwen3-0.6B (Q4_K_M)<br/>+ the app's LoRA"]
    GR["App grammar"] --> L
    L --> C["Tool call<br/>{name, arguments}"]
    C --> X["App executes it"]
```

### The three prompt modes

The central question of the project is how much of the tool description has to stay in the prompt once an adapter carries it.

| Mode | System prompt | Who carries the tool knowledge |
|---|---|---|
| **A** | Qwen's native tool template with every tool's full JSON schema | the prompt |
| **B** | one compact signature per tool, e.g. `estimate_ride_fare(origin: string, destination: string, ride_type?: economy\|xl\|lux)` | shared: names and types in the prompt, usage in the adapter |
| **C** | `You are the assistant for the CityRide app.` and nothing about the tools | the adapter alone |

Mode B is about 4.5× shorter than A, and mode C about 20× shorter.

### The hypernetwork (E6, per-tool slices)

- **Input.** The manifest becomes a *set* of short texts: one for the app, one per tool, and one per parameter (name, type, required or optional, description, allowed values). A frozen MiniLM encodes each text, and a learned embedding marks its kind.
- **Set encoder.** A 2-layer transformer (d = 256, 4 heads) lets the elements attend to each other. Pooling gives an app vector; each tool keeps its own vector.
- **Output.** For every layer and target module (`q_proj` and `v_proj` in all 28 layers), an MLP over [app vector + slot embedding] produces a rank-4 app-level LoRA. A second MLP over [tool vector + slot embedding] produces a rank-2 slice per tool. The slices are concatenated on the rank axis:

  ΔW = B_app A_app + Σ_t B_t A_t,  rank = 4 + 2 × (number of tools)

  So the adapter grows with the app, and each tool owns a dedicated part of it. The result is an ordinary LoRA: nothing about the hypernetwork is needed at inference time.
- **Size.** 18.2 M trainable parameters. Qwen3-0.6B and MiniLM stay frozen.

### Constrained decoding

At install time the manifest is also compiled into a grammar of valid calls: tool names, parameter names, types, enums and required fields. Arguments may appear in any order. Decoding is constrained by this grammar for every system we evaluate, baselines included. The same grammar text drives XGrammar in the GPU evaluation and llama.cpp on the device ([`t2l/gbnf.py`](t2l/gbnf.py)), and it adds no prompt tokens.

---

## 2. Implementation

### Training ([`t2l/train.py`](t2l/train.py), run on Modal GPUs)
- **Virtual apps.** Every step samples random subsets (at least 3 tools) of training apps, and uses the full manifest with probability 0.3. The hypernetwork therefore sees many app shapes and cannot memorise the 60 training apps.
- **Modes B and C mixed** in each batch: 4 apps × 4 requests per step, 2,000 steps, AdamW, lr 1e-4, 100 warm-up steps. The checkpoint is selected on validation mode C.
- **Natural phrasing.** The deployed checkpoint (**E6p**) is also trained on 32,573 paraphrases of the training requests, rewritten by Qwen2.5-7B. A rewrite is kept only if every argument value can still be read from it ([`t2l/paraphrase.py`](t2l/paraphrase.py), [`modal_run/paraphrase_app.py`](modal_run/paraphrase_app.py)).
- **Hardware.** One NVIDIA L4 on Modal, about 1.5 h per run. All jobs are defined in [`modal_run/app.py`](modal_run/app.py).

### Edge runtime ([`edge/`](edge/), CPU only: laptop and Raspberry Pi 5)

| Part | File |
|---|---|
| Manifest → LoRA + grammar, cached by manifest hash | [`edge/factory.py`](edge/factory.py) |
| LoRA written straight to GGUF (bit-identical to llama.cpp's own converter) | [`edge/gguf_lora.py`](edge/gguf_lora.py) |
| `llama-server` manager: all adapters loaded, one selected per request | [`edge/llama.py`](edge/llama.py) |
| Engine: install apps, answer requests in mode A, B or C | [`edge/engine.py`](edge/engine.py) |
| Parity with PyTorch, latency benchmark, demo-sentence check | [`edge/parity.py`](edge/parity.py), [`edge/bench.py`](edge/bench.py), [`edge/check_script.py`](edge/check_script.py) |

Optimisations that mattered on the Pi:
- **Quantisation:** Qwen3-0.6B as Q4_K_M (484 MB) or Q8_0 (805 MB).
- **Shorter prompts:** modes B and C are the largest single latency saving.
- **No reload between apps:** all installed adapters are preloaded (`--lora a,b --lora-init-without-apply`) and each request picks its app's adapter.
- **Memory:** the host prompt cache is off (`--cache-ram 0`), which takes llama-server from 6.4 GB to 1.3 GB.
- **Native build:** llama.cpp is compiled for the Cortex-A76 (`GGML_NATIVE=ON`).

### Demo ([`demo/`](demo/))
A FastAPI server with a phone-friendly web page. Two apps are available:
- **CityRide**, a training app, pre-installed.
- **SnackRun**, never seen in training, installed live from its manifest: the adapter is generated in 0.4 s and llama-server reloads in about 2 s.

A toggle switches between modes B and C, and the page shows each call with its latency.

---

## 3. Setup

### 3.1 Laptop (Windows or Linux, CPU)
```bash
python -m venv .venv
.venv/Scripts/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu   # Linux: .venv/bin/pip
.venv/Scripts/pip install -r requirements.txt
```

### 3.2 llama.cpp and the model files
```bash
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
git -C third_party/llama.cpp checkout ee4671584cbb7da8a281e7ee846c61083fb63f58
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build third_party/llama.cpp/build -j --target llama-server llama-quantize
# Qwen3-0.6B → GGUF
python third_party/llama.cpp/convert_hf_to_gguf.py <Qwen3-0.6B dir> --outtype f16 --outfile edge_assets/qwen3-0.6b-f16.gguf
third_party/llama.cpp/build/bin/llama-quantize edge_assets/qwen3-0.6b-f16.gguf edge_assets/qwen3-0.6b-q4_k_m.gguf Q4_K_M
```
On Windows with MinGW, build into `build-noomp` with `-DGGML_OPENMP=OFF`, which is about 2× faster; [`edge/llama.py`](edge/llama.py) looks there. Full notes are in [docs/EDGE.md](docs/EDGE.md).

### 3.3 Hypernetwork checkpoints
Checkpoints are not stored in git. Either download them from the repository's **Releases** page (`E6p.zip`) and unpack into `modal_run/outputs/runs/E6p/`, or train them yourself (§3.5).

### 3.4 Run the demo
```bash
.venv/Scripts/python -m demo.server --model edge_assets/qwen3-0.6b-q4_k_m.gguf
# open http://localhost:8000 (phones on the same network: http://<computer-ip>:8000)
```

### 3.5 Train and evaluate on Modal
```bash
pip install modal && modal setup                 # once
modal deploy modal_run/app.py
python modal_run/launch.py E6p                   # train + evaluate; runs detached on Modal
python modal_run/launch.py --status
modal volume get tool2lora runs/E6p modal_run/outputs/runs/E6p
```
To evaluate a single configuration (needs a GPU):
```bash
python -m t2l.evaluate --subset test_800 --mode C --run runs/E6 --grammar --name E6_C_test_g
```
Every job used for the results is listed in `JOBS` in [`modal_run/app.py`](modal_run/app.py).

### 3.6 Raspberry Pi 5
Tested on Raspberry Pi OS 64-bit (Debian 13), Python 3.13. Nothing needs root.
```bash
# on the Pi
mkdir -p ~/t2l && cd ~/t2l && python3 -m venv .venv && .venv/bin/pip install cmake ninja
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
git -C third_party/llama.cpp checkout ee4671584cbb7da8a281e7ee846c61083fb63f58
.venv/bin/cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -G Ninja \
  -DCMAKE_MAKE_PROGRAM=$HOME/t2l/.venv/bin/ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
.venv/bin/cmake --build third_party/llama.cpp/build -j4 --target llama-server        # about 10 minutes
.venv/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install transformers==5.20.2 sentence-transformers==6.3.0 fastapi uvicorn gguf psutil jsonschema
```
```bash
# from the laptop: code, manifests, checkpoint and model
tar --exclude=__pycache__ -cf - t2l edge demo sample_apps pi data/v3_2/manifests modal_run/outputs/runs/E6p \
  | ssh <pi> "tar xf - -C ~/t2l"
scp edge_assets/qwen3-0.6b-q4_k_m.gguf <pi>:t2l/edge_assets/
```
```bash
# on the Pi: start (or restart) the demo in the background
~/t2l/pi/reset_demo.sh            # then open http://<pi-address>:8000
```
The Pi reaches 85 °C and throttles within minutes under full load without a fan. With a fan it stayed at or below 70.8 °C.

**Classroom or offline use.** The phone, the Pi and the laptop only need to share a network, and a phone hotspot works. Save the hotspot on the Pi once with `sudo nmcli con add type wifi ...` (see [docs/EDGE.md](docs/EDGE.md)); from then on the Pi joins it automatically. Open the demo by IP address, because `.local` names do not resolve on iPhone hotspots.

---

## 4. Performance analysis

All accuracy numbers use constrained decoding for every system. **Exact match** means the right tool and exactly the right arguments. Result files: [`results/gpu/`](results/gpu/), [`results/gpu_nat/`](results/gpu_nat/), [`results_edge/`](results_edge/); every table is regenerated by `python report/final_report.py`.

### 4.1 Prompt modes on unseen apps (test_800: 800 requests, 20 apps)

![Accuracy versus prompt length](docs/figures/acc_vs_tokens.png)

| System | Mode | Prompt tokens | Exact match | Tool accuracy | Argument F1 |
|---|---|---|---|---|---|
| Base model (zero-shot) | A | 1,257 | 50.2 | 99.5 | 80.9 |
| Base model (zero-shot) | B | 281 | 48.2 | 99.9 | 81.5 |
| Base model (zero-shot) | C | 63 | 50.5 | 94.0 | 74.3 |
| Shared LoRA, fine-tuned | A | 1,257 | 96.6 | 99.8 | 98.2 |
| Shared LoRA, fine-tuned | B | 281 | 96.4 | 100.0 | 98.1 |
| Shared LoRA, fine-tuned | C | 63 | 85.5 | 98.8 | 92.1 |
| **Ours (hypernetwork, E6)** | **B** | **281** | **96.1** | **100.0** | **98.0** |
| **Ours (hypernetwork, E6)** | **C** | **63** | **87.2** | **99.0** | **93.3** |

- **Mode B matches the full-schema model at 4.5× fewer tokens.** It scores 96.1 against 96.6, with the right tool every time.
- **Mode C keeps 87–88 % with 20× fewer tokens.** That is 88.0 ± 0.7 over three seeds, while the model sees nothing about the tools.
- **Adapter vs no adapter in mode C:** the base model cannot do mode C (50.5 %); with a generated adapter it reaches 87.2 %.
- **Per-app vs shared adapter in mode C:** the per-app adapter beats one shared LoRA trained on the same data (85.5 %).
- **Comparison with prior practice.** Zero-shot prompting and a fine-tuned shared LoRA are the two standard ways to give a small model tools, so both are re-implemented on our data as baselines. The shared LoRA follows the usual tool-use fine-tuning recipe.

### 4.2 Natural phrasing

The benchmark's requests are templated. To test realistic wording, each test request was rewritten the way a person would say it by a different model (Qwen3-8B). This gives `test_800_nat`: 698 requests, keeping only rewrites whose arguments can still be read from the text. These models were trained on the original requests plus 32,573 paraphrases.

| System | Mode | test_800 | **test_800_nat** | Tool accuracy (nat) |
|---|---|---|---|---|
| Base model (zero-shot), reference | A | 50.2 | 39.4 | 97.9 |
| Shared LoRA, full schemas, reference | A | 96.6 | 79.1 | 95.8 |
| Shared LoRA + paraphrases | B | 89.0 | 85.8 | 97.6 |
| **Ours E6p (+ paraphrases)** | **B** | **91.1** | **86.8** | **97.7** |
| Shared LoRA + paraphrases | C | 80.8 | 60.0 | 76.2 |
| **Ours E6p (+ paraphrases)** | **C** | **81.0** | **62.0** | **77.5** |

On natural requests, mode B with a generated adapter is the most accurate system: 86.8 % with 281 tokens, against 79.1 % for the full-schema model with 1,257. Mode C is much weaker on natural phrasing. Without the tool list in the prompt, the model has to infer which tool is meant from everyday wording, and it does so correctly 77.5 % of the time. This is why the demo starts in mode B.

The **21 hand-written demo requests** were run end-to-end through llama.cpp:

| | Mode B | Mode C |
|---|---|---|
| Laptop (Q8_0) | 17 / 21 | 13 / 21 |
| Raspberry Pi 5 (Q4) | 17 / 21 | 12 / 21 |
| Base model, mode A (reference) | | 3 / 21 |

### 4.3 Latency on the Raspberry Pi 5

![Latency on the Raspberry Pi 5](docs/figures/pi_latency.png)

| System | Prompt tokens | Prompt (s) | Generate (s) | tok/s | **Total (s)** |
|---|---|---|---|---|---|
| Base model, mode A | 1,242 | 32.4 | 19.3 | 8.3 | **51.7** |
| Base model, mode B | 278 | 6.6 | 11.2 | 14.1 | **17.8** |
| Ours, mode B | 280 | 2.1 | 1.5 | 20.5 | **3.6** |
| Ours, mode C | 66 | 0.5 | 1.2 | 25.8 | **1.7** |

<sub>Median of 20 requests, Q4_K_M, 4 threads, cold prompts (`results_edge/pi/bench_*.json`). The base model does not stop after the call and runs to the 160-token limit; ours stops after a ~33-token call.</sub>

Two effects compound:
- **Shorter prompts:** going from 1,242 to 66 tokens cuts prompt processing from 32.4 s to 0.5 s.
- **Shorter answers:** the adapted model emits only the call.

On the laptop (Intel i5-1135G7, Q4), the same three configurations take 20.8 s (mode A), 2.1 s (mode B) and 1.0 s (mode C).

### 4.4 Resources

| | Raspberry Pi 5 | Laptop |
|---|---|---|
| llama-server, resident memory | 1,467 MB | 1,309 MB |
| Hypernetwork + MiniLM process | 782 MB | 736 MB |
| Model file (Q4_K_M / Q8_0) | 484 / 805 MB | same |
| Adapter per app (8 tools, rank 20) | 5.7 MB | same |
| Hypernetwork checkpoint | 73 MB | same |
| Install a new app: generate + write + reload | 0.39 + 0.08 + 1.9 s | 0.30 + 0.04 + 1.2 s |
| Peak temperature (with fan) | 70.8 °C, no throttling | – |

The whole system uses about 2.2 GB of the Pi's 8 GB. Energy was not measured.

### 4.5 Accuracy after deployment

The same 100 test requests (5 per test app) were run through PyTorch on the GPU and through llama.cpp on the CPU:

| Device | Model | Exact, GPU → device | Same call as GPU |
|---|---|---|---|
| Laptop | E6, Q8_0, mode C | 88 → 89 | 99 % |
| Laptop | E6, Q4_K_M, mode C | 88 → 89 | 93 % |
| Raspberry Pi 5 | E6p, Q4_K_M, mode C | 74 → 72 | 87 % |

Quantisation changes individual calls, but not overall accuracy.

### 4.6 Ablations (mode C, test_800)

| Variant | Change | Exact match |
|---|---|---|
| E0 | Text-to-LoRA-style hypernetwork, rank 8 | 87.2 |
| E1 | trained on mode C only (instead of B + C) | 87.9 |
| E3 | app vector 1024-d instead of 256-d | 87.1 |
| E4a / E4b | rank 16 on q, k, v, o (/ + MLP) | 87.2 / 86.4 |
| **E6** | **per-tool slices, rank 4 + 2/tool** | **87.2 (88.0 ± 0.7, 3 seeds)** |
| E6r8 | E6 with app rank 8 | 88.8 |
| E6q | E6 on q, k, v, o | 87.2 |
| E7 | per-layer cross-attention over manifest elements | 86.4 |
| E12 | Qwen hidden states instead of MiniLM | 83.9 |
| E0r4 | E0 at rank 4 (control for E6) | 87.0 |

The variants land within about two points of each other, close to seed noise. E6 was kept because its adapter grows with the number of tools, it gives every tool a dedicated part of the adapter, and it deploys as a plain LoRA.

### 4.7 Trade-offs

- **Mode B vs mode C.** Signatures cost 215 extra prompt tokens and 1.9 s per request on the Pi. In exchange they add 25 points on natural requests (86.8 vs 62.0). Mode C is the fastest when requests name the tool plainly; mode B is the robust default.
- **Q4 vs Q8.** Q4 is 40 % smaller and is faster on the Pi, with the same accuracy. About 7 % of individual calls differ.
- **Generated vs shared adapter.** The generated adapter costs a 0.5 s install step and 5.7 MB per app. In return it is about 2 points more accurate, and apps can be added without retraining.

---

## 5. Repository layout
```
t2l/              training and evaluation (PyTorch)
  common.py         manifests → element sets, prompts for modes A/B/C, parsing, metrics
  hypernet.py       hypernetwork (v1), per-row LoRA injection, MiniLM encoder
  hypernet_v2.py    variants: per-tool slices (E6), cross-attention (E7), Qwen encoder (E12)
  train.py          hypernetwork and shared-LoRA training
  evaluate.py       evaluation on test_800 / test_800_nat
  gbnf.py, grammar.py   manifest → grammar for constrained decoding
  paraphrase.py     natural-phrasing data: prompts and checks
edge/             CPU runtime: GGUF LoRA writer, llama-server manager, engine, benchmarks
demo/             phone demo (FastAPI + web page)
pi/               Raspberry Pi helpers (demo restart, LED test)
modal_run/        Modal GPU jobs (training, evaluation, paraphrasing)
agent/phase0/     feasibility test on real-service schemas (Home Assistant, Calendar, ...)
data/v3_2/        dataset: 90 apps × 8 tools, train / val / test split by app
data/v3_2_nat/    natural-phrasing test and validation sets
sample_apps/      hand-written unseen apps for the demo
results/, results_edge/   result files behind every table
report/           report and figure scripts
docs/             design notes, roadmap, edge deployment notes, dataset specification
paper/            workshop paper (LaTeX)
tests/            regression test for the evaluation pipeline
```

**Dataset.** The data is synthetic: 90 apps with 8 tools each, generated from the specification in [docs/dataset_generation_prompt.txt](docs/dataset_generation_prompt.txt) and cleaned by [`t2l/data_clean.py`](t2l/data_clean.py). It is split by app into 60 training, 10 validation and 20 test apps, with 19,131 training requests of five request types.

---

## 6. Limitations and next steps

- **Synthetic benchmark.** The benchmark is synthetic, and its requests are templated. Natural phrasing lowers every system, and mode C the most.
- **One call per request.** A request maps to exactly one call. Multi-step use, such as searching first and then acting on the result, is future work.
- **Untested beyond 8 tools.** Apps with more tools, and real-service conventions, are untested in training. A first check on five real services is in [`agent/phase0/`](agent/phase0/).
- **No energy figures** yet, and the natural-phrasing runs use one seed each.

Next: multi-turn use in mode B, connectors for real software (Home Assistant, calendars, music), and energy measurement on the Pi.

## License
MIT
