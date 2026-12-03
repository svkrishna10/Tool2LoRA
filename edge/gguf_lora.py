"""Write a generated LoRA straight to llama.cpp's GGUF adapter format (no HF model folder, no converter).

Layout matches `convert_lora_to_gguf.py` for Qwen3: tensors `blk.{L}.{attn_q|...}.weight.lora_{a,b}`,
lora_a = A (r x d_in), lora_b = B (d_out x r), plus `adapter.lora.alpha`. Checked tensor-for-tensor
against the official converter in edge/selftest.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

GGUF_MODULE = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
               "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}


def write_gguf_lora(weights, path, alpha: float, name: str, arch: str = "qwen3", dtype=np.float16) -> int:
    """weights: {(layer, module): (A (r,d_in), B (d_out,r))} as tensors/arrays for ONE app. Returns bytes."""
    import gguf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(path), arch)
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(alpha))
    w.add_name(name)
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    for (layer, mod), (A, B) in sorted(weights.items()):
        base = f"blk.{layer}.{GGUF_MODULE[mod]}.weight"
        w.add_tensor(f"{base}.lora_a", _np(A, dtype))
        w.add_tensor(f"{base}.lora_b", _np(B, dtype))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path.stat().st_size


def _np(t, dtype):
    if hasattr(t, "detach"):
        t = t.detach().float().cpu().numpy()
    return np.ascontiguousarray(np.asarray(t, dtype=np.float32).astype(dtype))
