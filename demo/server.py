"""Tool-to-LoRA demo server: two realistic phone apps driven by the on-device model.

    python -m demo.server                      # laptop: http://localhost:8000 (phones: http://<laptop-ip>:8000)
    python -m demo.server --model edge_assets/qwen3-0.6b-q4_k_m.gguf --threads 4

CityRide (ride-hailing; one of the training apps) is pre-installed. SnackRun (food delivery; a manifest the
model has never seen) sits in the "store": installing it runs the hypernetwork on its manifest, writes the
LoRA, compiles the grammar and reloads llama.cpp, all on this machine. Nothing leaves the device.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from edge.engine import Engine
from t2l.common import load_manifest, render_prompt

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
APPS = {  # app_id -> (manifest path, preinstalled)
    "cityride": (ROOT / "data" / "v3_2" / "manifests" / "cityride.json", True),
    "snackrun": (ROOT / "sample_apps" / "snackrun.json", False),
}
SEEN_IN_TRAINING = {"cityride"}


class Ask(BaseModel):
    app_id: str
    text: str
    mode: str = "B"
    grammar: bool = True


class AppReq(BaseModel):
    app_id: str


def create_app(args) -> FastAPI:
    eng = Engine(args.run, args.model, port=args.llama_port, threads=args.threads, ctx=2048)
    manifests = {a: load_manifest(p) for a, (p, _) in APPS.items()}
    lock = threading.Lock()
    boot = eng.install([manifests[a] for a, (_, pre) in APPS.items() if pre])
    history = [boot]
    api = FastAPI(title="Tool-to-LoRA demo")

    def app_info(a):
        m = manifests[a]
        info = {"app_id": a, "name": m.get("name", a), "description": m.get("description", ""),
                "n_tools": len(m["tools"]), "tools": [{"name": t["name"], "description": t.get("description", ""),
                                                        "params": list(t["parameters"].get("properties", {}))}
                                                       for t in m["tools"]],
                "installed": a in eng.apps, "seen_in_training": a in SEEN_IN_TRAINING,
                "manifest_bytes": len(json.dumps(m))}
        if a in eng.apps:
            meta = eng.apps[a]["meta"]
            info["adapter"] = {k: meta[k] for k in ("rank", "bytes", "n_params", "hypernet_seconds", "manifest_hash")}
        return info

    def token_counts(a, text):
        m = manifests[a]
        return {mode: len(eng.tok(render_prompt(eng.tok, mode, m, m["tools"], text), add_special_tokens=False)
                          .input_ids) for mode in ("A", "B", "C")}

    @api.get("/api/state")
    def state():
        return {"apps": [app_info(a) for a in APPS], "history": history[-10:], "model": Path(args.model).name,
                "threads": args.threads, "checkpoint": str(args.run), "memory_mb": memory()}

    def memory():
        try:
            import psutil
            return {"llama_server": round(eng.server.memory_mb() or 0),
                    "python": round(psutil.Process(os.getpid()).memory_info().rss / 1e6)}
        except Exception:
            return None

    @api.post("/api/install")
    def install(req: AppReq):
        if req.app_id not in manifests:
            raise HTTPException(404, "unknown app")
        with lock:
            ev = eng.install([manifests[req.app_id]], force=True)  # live: run the hypernetwork now
        history.append(ev)
        return {"event": ev, "app": app_info(req.app_id)}

    @api.post("/api/uninstall")
    def uninstall(req: AppReq):
        with lock:
            eng.apps.pop(req.app_id, None)
            ev = eng.install([])
        history.append({"event": "uninstall", "app": req.app_id, **ev})
        return {"ok": True}

    @api.post("/api/ask")
    def ask(req: Ask):
        if req.app_id not in eng.apps:
            raise HTTPException(400, "app not installed")
        if req.mode not in ("B", "C"):
            raise HTTPException(400, "mode must be B or C")
        with lock:
            r = eng.call(req.app_id, req.text, grammar=req.grammar, mode=req.mode)
        r["token_counts"] = token_counts(req.app_id, req.text)
        r["mode"], r["grammar"] = req.mode, req.grammar
        r["memory_mb"] = memory()
        return r

    @api.get("/api/manifest/{app_id}")
    def manifest(app_id: str):
        if app_id not in manifests:
            raise HTTPException(404)
        return JSONResponse(manifests[app_id])

    @api.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    api.mount("/static", StaticFiles(directory=STATIC), name="static")
    api.state.engine = eng
    return api


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "modal_run" / "outputs" / "runs" / "E6p"))  # E6 + paraphrase training
    ap.add_argument("--model", default=str(ROOT / "edge_assets" / "qwen3-0.6b-q8_0.gguf"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--llama_port", type=int, default=8091)
    args = ap.parse_args()
    t0 = time.time()
    api = create_app(args)
    print(f"ready in {time.time() - t0:.1f}s -> http://localhost:{args.port}", flush=True)
    try:
        uvicorn.run(api, host=args.host, port=args.port, log_level="warning")
    finally:
        api.state.engine.close()


if __name__ == "__main__":
    main()
