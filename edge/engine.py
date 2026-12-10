"""The on-device tool-calling engine: install apps (manifest -> adapter + grammar), then answer requests.

    eng = Engine(checkpoint="modal_run/outputs/runs/E6", model="edge_assets/qwen3-0.6b-q8_0.gguf")
    eng.install([snackrun_manifest, cityride_manifest])
    eng.call("snackrun", "I'm craving a veggie burrito under $15")
    -> {"call": {"name": "search_restaurants", "arguments": {...}}, "timings": {...}, ...}

Prompt = mode C (no tool information, ~53 tokens) + `<tool_call>\\n`; decoding constrained by the app's
JSON schema (llama.cpp converts it to a GBNF grammar). Everything runs on the CPU.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from t2l.common import parse_call, render_prompt
from t2l.grammar import CALL_PREFIX

from .factory import AdapterFactory
from .llama import LlamaServer

ROOT = Path(__file__).resolve().parents[1]


def load_tokenizer(name="Qwen/Qwen3-0.6B"):
    """Only the chat template is needed (llama-server tokenizes); the HF tokenizer files are ~10 MB."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


class Engine:
    def __init__(self, checkpoint, model, port=8089, threads=4, adapter_dir=None, ctx=4096):
        # adapters are cached by manifest hash, so each checkpoint gets its own folder (E6 keeps the old one)
        if adapter_dir is None:
            name = Path(checkpoint).name if Path(checkpoint).suffix != ".pt" else Path(checkpoint).parent.name
            adapter_dir = ROOT / "edge_assets" / "adapters" / ("" if name == "E6" else name)
        self.factory = AdapterFactory(checkpoint, out_dir=adapter_dir, threads=threads)
        self.server = LlamaServer(model, port=port, threads=threads, ctx=ctx)
        self.tok = load_tokenizer()
        self.apps: dict[str, dict] = {}   # app_id -> {"manifest", "meta", "lora_id"}
        self.events: list[dict] = []

    # ------------------------------------------------------------------ install
    def install(self, manifests, restart=True, force=False) -> dict:
        """Build adapters (cached by manifest hash) and (re)start llama-server with all of them."""
        t0 = time.time()
        built = []
        for m in manifests:
            meta = self.factory.build(m, force=force)
            self.apps[m["app_id"]] = {"manifest": m, "meta": meta}
            built.append({k: v for k, v in meta.items() if k != "schema"})
        t_build = time.time() - t0
        order = sorted(self.apps)
        for i, a in enumerate(order):
            self.apps[a]["lora_id"] = i
        t_srv = self.server.start([self.apps[a]["meta"]["path"] for a in order]) if restart else 0.0
        ev = {"event": "install", "apps": [b["app_id"] for b in built], "adapters": built,
              "build_seconds": round(t_build, 3), "server_start_seconds": round(t_srv, 3),
              "total_seconds": round(time.time() - t0, 3)}
        self.events.append(ev)
        return ev

    def uninstall(self, app_id) -> dict:
        self.apps.pop(app_id, None)
        return self.install([], restart=True) if self.apps else {"event": "uninstall", "apps": []}

    # ------------------------------------------------------------------ inference
    def prompt(self, app_id, text, mode="C", grammar=True) -> str:
        m = self.apps[app_id]["manifest"]
        p = render_prompt(self.tok, mode, m, m["tools"], text)
        return p + CALL_PREFIX if grammar else p

    def call(self, app_id, text, grammar=True, mode="C", use_adapter=True, manifest=None, cache=True) -> dict:
        """mode/use_adapter/manifest exist for baselines (e.g. base model with full schemas, mode A)."""
        app = self.apps.get(app_id)
        m = manifest or app["manifest"]
        p = render_prompt(self.tok, mode, m, m["tools"], text)
        if grammar:
            p += CALL_PREFIX
        gbnf = None
        if grammar:  # same grammar text as the PyTorch evaluation (t2l/gbnf.py)
            if app and "gbnf" in app["meta"]:
                gbnf = app["meta"]["gbnf"]
            else:
                from t2l.gbnf import schema_to_gbnf
                from t2l.grammar import app_call_schema
                gbnf = schema_to_gbnf(app_call_schema(m))
        t0 = time.time()
        r = self.server.complete(p, lora_id=app["lora_id"] if (use_adapter and app) else None, grammar=gbnf,
                                 cache=cache)
        wall = time.time() - t0
        content = r.get("content", "")
        raw = f"{CALL_PREFIX}{content.rstrip()}\n</tool_call>" if grammar else content + (
            "" if "</tool_call>" in content else "</tool_call>")
        t = r.get("timings", {})
        return {"app_id": app_id, "request": text, "call": parse_call(raw), "raw": raw,
                "prompt_tokens": t.get("prompt_n"), "cached_tokens": r.get("tokens_cached"),
                "timings": {"prompt_ms": round(t.get("prompt_ms", 0), 1),
                            "gen_ms": round(t.get("predicted_ms", 0), 1),
                            "gen_tokens": t.get("predicted_n"),
                            "gen_tok_per_s": round(t.get("predicted_per_second", 0), 1),
                            "wall_ms": round(1000 * wall, 1)}}

    def close(self):
        self.server.stop()


def load_app_manifests(paths) -> list[dict]:
    return [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
