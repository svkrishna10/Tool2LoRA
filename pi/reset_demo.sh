#!/bin/sh
# Reset the Tool-to-LoRA demo: stop any running demo/llama server and start a fresh one (detached).
pkill -f '[d]emo\.server'
pkill -f '[l]lama-server'
sleep 2
cd ~/t2l || exit 1
setsid nohup .venv/bin/python -m demo.server --model edge_assets/qwen3-0.6b-q4_k_m.gguf --threads 4 > demo.log 2>&1 < /dev/null &
echo "demo restarting; open http://t2l-pi.local:8000 in ~15 s"
