# Edge runtime and demo

Everything here runs on a **CPU only** (laptop now, Raspberry Pi 5 later) with the same code and files.

```
app manifest.json ──► edge/factory.py: MiniLM + hypernetwork (PyTorch CPU, ~0.2-0.4 s)
                         ├─► app LoRA, written straight to GGUF (edge/gguf_lora.py, ~5 MB)
                         └─► GBNF grammar from the manifest (t2l/gbnf.py)
user request ──► edge/engine.py: mode-C prompt (~60 tokens) ──► llama-server (Qwen3-0.6B GGUF + that LoRA,
                                                                 grammar-constrained) ──► tool call JSON
```

| Part | File |
|---|---|
| GGUF LoRA writer (bit-identical to llama.cpp's `convert_lora_to_gguf.py`) | `edge/gguf_lora.py` |
| Manifest → adapter + grammar (cached by manifest hash) | `edge/factory.py` |
| `llama-server` process manager (adapters, per-request LoRA, grammar) | `edge/llama.py` |
| Engine: install apps, answer requests | `edge/engine.py` |
| Grammar (same text drives XGrammar in evaluation and llama.cpp on device) | `t2l/gbnf.py`, `t2l/grammar.py` |
| Parity vs PyTorch / latency benchmark / demo-script check | `edge/parity.py`, `edge/bench.py`, `edge/check_script.py` |
| Demo (FastAPI + phone web UI, CityRide + SnackRun) | `demo/server.py`, `demo/static/` |

## Laptop (Windows, done)

```powershell
# 1. llama.cpp (CPU build; MinGW gcc from MSYS2, cmake/ninja from pip)
git clone --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
.venv\Scripts\pip install cmake ninja sentencepiece ./third_party/llama.cpp/gguf-py fastapi uvicorn psutil
#    configure with -G Ninja -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -D_WIN32_WINNT=0x0A00 (see note), build target llama-server
# 2. base model -> GGUF
.venv\Scripts\python third_party/llama.cpp/convert_hf_to_gguf.py <HF Qwen3-0.6B dir> --outtype q8_0 --outfile edge_assets/qwen3-0.6b-q8_0.gguf
.venv\Scripts\python third_party/llama.cpp/convert_hf_to_gguf.py <HF Qwen3-0.6B dir> --outtype f16 --outfile edge_assets/qwen3-0.6b-f16.gguf
third_party\llama.cpp\build\bin\llama-quantize edge_assets/qwen3-0.6b-f16.gguf edge_assets/qwen3-0.6b-q4_k_m.gguf Q4_K_M
# 3. demo
.venv\Scripts\python -m demo.server      # http://localhost:8000, phones: http://<laptop-ip>:8000
```

Notes: with MinGW, `GGML_OPENMP=OFF` is ~2x faster for generation (48 vs 21 tok/s). Built binaries live in
`third_party/llama.cpp/build-noomp/bin` (`edge/llama.py` looks there, or in `$LLAMA_BIN_DIR`).

## Raspberry Pi 5 (to do when the Pi arrives)

```bash
sudo apt install -y git cmake build-essential python3-venv
git clone <this project> && cd project
git clone --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-noomp -DLLAMA_CURL=OFF -DGGML_NATIVE=ON
cmake --build third_party/llama.cpp/build-noomp -j4 --target llama-server
python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install transformers sentence-transformers safetensors fastapi uvicorn psutil ./third_party/llama.cpp/gguf-py
# copy from the laptop: edge_assets/qwen3-0.6b-*.gguf, modal_run/outputs/runs/E6/best.pt (+ args.json),
# and the HF caches for Qwen/Qwen3-0.6B (tokenizer only) and all-MiniLM-L6-v2 (~/.cache/huggingface)
.venv/bin/python -m edge.bench --threads 4      # Pi latency numbers for the report
.venv/bin/python -m demo.server --threads 4     # phones open http://<pi-ip>:8000
```

Same model files, same adapters, same grammar: only llama.cpp is recompiled (ARM). Expect the Pi to be
slower than the laptop; the numbers in the report must be re-measured there.

## Known limits

* llama-server loads adapters at start-up only, so installing an app restarts it (~0.8 s with 2 adapters on
  the laptop). Switching between installed apps needs no restart (per-request `lora`).
* Mode C is trained on templated requests. Natural phrasings ("Where is my order SR-48213?") fail more often
  than the test set suggests; mode B (one-line signatures, ~3x the prompt of C, still ~5x less than full
  schemas) is more robust. Both are switchable in the demo.
* Relative dates ("tomorrow") are not in the training data; the app should resolve them or use explicit dates.
