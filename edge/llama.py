"""Thin manager for a local `llama-server` process (llama.cpp). Same binary/flags on the laptop and the Pi.

llama-server loads LoRA adapters at start-up only (`--lora a.gguf --lora b.gguf ...`); each request then
picks its adapter with `"lora": [{"id": i, "scale": 1}]` (all others default to 0). Installing a new app
therefore means restarting the server with one more `--lora`, which takes about a second for a 0.6B model.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Windows/MinGW: GGML_OPENMP=OFF build is 2x faster; Linux (Pi): the default gcc build (see docs/EDGE.md)
DEFAULT_BIN = ROOT / "third_party" / "llama.cpp" / ("build-noomp" if platform.system() == "Windows" else "build") / "bin"


def server_binary(bin_dir=None) -> Path:
    exe = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
    return Path(bin_dir or os.environ.get("LLAMA_BIN_DIR") or DEFAULT_BIN) / exe


class LlamaServer:
    def __init__(self, model, port=8089, threads=4, ctx=4096, bin_dir=None, log_path=None):
        self.model, self.port, self.threads, self.ctx = str(Path(model).resolve()), port, threads, ctx
        self.bin = server_binary(bin_dir)
        self.proc = None
        self.adapters: list[str] = []
        self.log_path = Path(log_path or ROOT / "edge_assets" / "llama-server.log")

    # ------------------------------------------------------------------ lifecycle
    def start(self, adapters=()) -> float:
        self.stop()
        self.adapters = [str(Path(a).resolve()) for a in adapters]
        cmd = [str(self.bin), "-m", self.model, "--host", "127.0.0.1", "--port", str(self.port),
               "-t", str(self.threads), "-c", str(self.ctx), "-np", "1", "--no-webui",
               "--cache-ram", "0"]  # host prompt cache defaults to 8 GiB: too much for an 8 GB Pi
        if self.adapters:
            cmd += ["--lora", ",".join(self.adapters)]
        if self.adapters:
            cmd.append("--lora-init-without-apply")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT,
                                     cwd=str(self.bin.parent))
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited ({self.proc.returncode}); see {self.log_path}")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            if time.time() - t0 > 120:
                raise TimeoutError("llama-server did not become healthy")
            time.sleep(0.05)
        return time.time() - t0

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def memory_mb(self) -> float | None:
        if not self.proc:
            return None
        try:
            import psutil
            return psutil.Process(self.proc.pid).memory_info().rss / 1e6
        except Exception:
            return None

    # ------------------------------------------------------------------ requests
    def _post(self, path, body):
        req = urllib.request.Request(f"{self.url}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def complete(self, prompt: str, lora_id: int | None = None, json_schema=None, grammar: str | None = None, n_predict=160, cache=True,
                 stop=("</tool_call>", "<|im_end|>")) -> dict:
        body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "top_k": 1, "seed": 0,
                "cache_prompt": cache, "stop": list(stop),
                "lora": [] if lora_id is None else [{"id": lora_id, "scale": 1.0}]}
        if grammar is not None:
            body["grammar"] = grammar
        elif json_schema is not None:
            body["json_schema"] = json_schema
        return self._post("/completion", body)

    def tokenize(self, text: str) -> list[int]:
        return self._post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
