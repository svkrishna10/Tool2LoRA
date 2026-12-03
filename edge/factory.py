"""Adapter factory: app manifest -> hypernetwork (CPU) -> GGUF LoRA file + JSON schema for the grammar.

This is the "install an app" step. It runs once per app (and again only if the manifest changes:
the cache key is the manifest hash).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from t2l.common import manifest_elements, manifest_hash
from t2l.gbnf import schema_to_gbnf
from t2l.grammar import app_call_schema

from .gguf_lora import write_gguf_lora


class AdapterFactory:
    def __init__(self, checkpoint, out_dir="edge_assets/adapters", threads: int | None = None):
        from t2l.hypernet import ElementEncoder, load_hypernet
        if threads:
            torch.set_num_threads(threads)
        t0 = time.time()
        ck = Path(checkpoint)
        ck = ck / "best.pt" if ck.is_dir() else ck
        self.hn, extra = load_hypernet(ck, device="cpu")
        if self.hn.config.get("encoder", "minilm") != "minilm":
            raise SystemExit("edge factory supports MiniLM-encoder checkpoints (v1 / E6 / E7)")
        a = extra.get("args", {})
        self.rank, self.alpha = a.get("rank", self.hn.rank), a.get("alpha", 16)
        self.enc = ElementEncoder(device="cpu")
        self.out = Path(out_dir)
        self.load_seconds = time.time() - t0

    def adapter_path(self, manifest) -> Path:
        return self.out / f"{manifest['app_id']}@{manifest_hash(manifest)}.gguf"

    def build(self, manifest, force=False) -> dict:
        path = self.adapter_path(manifest)
        meta_path = path.with_suffix(".json")
        if path.exists() and meta_path.exists() and not force:
            meta = json.loads(meta_path.read_text())
            meta["cached"] = True
            return meta
        t0 = time.time()
        with torch.no_grad():
            W = self.hn(*self.enc.batch([manifest_elements(manifest)], "cpu"))
        t_gen = time.time() - t0
        one = {k: (A[0], B[0]) for k, (A, B) in W.items()}
        r = next(iter(one.values()))[0].shape[0]  # E6: rank grows with the number of tools
        alpha = self.alpha * r / self.rank         # keep the trained scale alpha/rank
        t1 = time.time()  # adapter file + grammar text
        size = write_gguf_lora(one, path, alpha, f"{manifest['app_id']}@{manifest_hash(manifest)}")
        meta = {"app_id": manifest["app_id"], "name": manifest.get("name"), "path": str(path),
                "manifest_hash": manifest_hash(manifest), "n_tools": len(manifest["tools"]), "rank": r,
                "alpha": alpha, "n_params": sum(A.numel() + B.numel() for A, B in one.values()), "bytes": size,
                "hypernet_seconds": round(t_gen, 3), "write_seconds": round(time.time() - t1, 3),
                "schema": app_call_schema(manifest), "gbnf": schema_to_gbnf(app_call_schema(manifest)),
                "cached": False}
        meta_path.write_text(json.dumps(meta, indent=2))
        return meta
