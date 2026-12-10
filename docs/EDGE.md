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

## Raspberry Pi 5 (8 GB, Raspberry Pi OS 64-bit / Debian 13, done 2026-12-06)

Everything is pushed from the laptop over SSH (`ssh t2l-pi`, key in `~/.ssh/t2l_pi_ed25519`); nothing
needs sudo. Project lives in `~/t2l` on the Pi.

```bash
# on the Pi: venv with cmake/ninja from pip (the OS has gcc/git/python3-venv but no cmake)
mkdir -p ~/t2l/third_party && cd ~/t2l && python3 -m venv .venv
.venv/bin/pip install cmake ninja
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
git -C third_party/llama.cpp checkout ee4671584cbb7da8a281e7ee846c61083fb63f58   # same commit as the laptop
.venv/bin/cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -G Ninja     -DCMAKE_MAKE_PROGRAM=$HOME/t2l/.venv/bin/ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF     -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
.venv/bin/cmake --build third_party/llama.cpp/build -j4 --target llama-server llama-bench   # ~10 min
.venv/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install transformers==5.20.2 sentence-transformers==6.3.0 fastapi uvicorn gguf psutil jsonschema
```
```powershell
# from the laptop (project root): code, manifests, test sets, checkpoints, models
tar --exclude=__pycache__ -cf - t2l edge demo sample_apps pi data/v3_2/manifests data/v3_2/test_800.jsonl data/v3_2_nat/test_800_nat.jsonl modal_run/outputs/runs/E6 modal_run/outputs/runs/E6p | ssh t2l-pi "tar xf - -C ~/t2l"
scp edge_assets/qwen3-0.6b-q4_k_m.gguf edge_assets/qwen3-0.6b-q8_0.gguf t2l-pi:t2l/edge_assets/
```
```bash
# on the Pi (tokenizer + MiniLM are downloaded from Hugging Face on first run)
.venv/bin/python -m demo.server --model edge_assets/qwen3-0.6b-q4_k_m.gguf --threads 4   # http://t2l-pi.local:8000
```

`edge/llama.py` uses `build/bin` on Linux and `build-noomp/bin` on Windows. Adapters are cached per
checkpoint in `edge_assets/adapters/<run>/`. **Cooling:** without a fan the Pi reaches 85 °C and throttles
within a few minutes of full load (seen during the build); keep a fan on it for benchmarks and the demo.
Pi measurements: `results_edge/pi/`.

## Phone hotspot (classroom or anywhere without shared Wi-Fi)

Campus Wi-Fi usually blocks devices from reaching each other, so put the Pi, the laptop and the phone on the
phone's hotspot. Save the hotspot on the Pi once, while still connected at home (otherwise the SSH session
drops before the password can be entered). The SSID is copied from a scan, which avoids mistyping the curly
apostrophe in iPhone names:

```bash
sudo nmcli dev wifi rescan; nmcli -f SSID,BSSID,SIGNAL dev wifi list | grep -i iphone
read -rsp "Hotspot password: " P; echo
sudo nmcli con add type wifi ifname wlan0 con-name iphone \
  ssid "$(nmcli -g SSID dev wifi list | grep -i iphone | head -1)" \
  wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$P" connection.autoconnect-priority 10; unset P
sudo setsid nohup nmcli con up iphone >/dev/null 2>&1 &
```

From then on the Pi joins the hotspot by itself whenever it is on (keep the iPhone's Personal Hotspot screen
open and "Maximize Compatibility" on when the Pi boots). `.local` names do not resolve on iPhone hotspots:
find the Pi's address (172.20.10.x) on the hotspot screen or with a ping sweep, then open
`http://<address>:8000` and restart the demo with `ssh <user>@<address> "~/t2l/reset_demo.sh"`.

## Known limits

* llama-server loads adapters at start-up only, so installing an app restarts it (~0.8 s with 2 adapters on
  the laptop). Switching between installed apps needs no restart (per-request `lora`).
* Mode C is weaker on natural phrasing even after paraphrase training (62% vs 87% for mode B on the natural
  test set); the demo starts in mode B and can switch to C.
* Relative dates ("tomorrow") are not in the training data; the app should resolve them or use explicit dates.
