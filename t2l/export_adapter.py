"""Adapter factory: manifest -> generated LoRA -> standard PEFT adapter folder.

The PEFT folder (adapter_model.safetensors + adapter_config.json) is what the edge runtime converts to
GGUF for llama.cpp (`convert_lora_to_gguf.py --base <hf-model-dir> <adapter-dir>`). The cache key is
the manifest hash, so an app update produces a new adapter automatically.

  python -m t2l.export_adapter --run runs/hyper_BC --manifest sample_apps/snackrun.json --out adapters
  python -m t2l.export_adapter --run runs/hyper_BC --manifest sample_apps/snackrun.json --out adapters --verify
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .common import load_manifest, manifest_elements, manifest_hash
from .hypernet import module_path


def generate_lora_state(hn, enc, manifest, device="cpu"):
    """-> (peft-style state dict {key: tensor}, seconds)."""
    t0 = time.time()
    inp = enc.batch([manifest_elements(manifest)], device)
    with torch.no_grad():
        W = hn(*inp)
    sd = {}
    for (layer, mod), (A, B) in W.items():
        pre = f"base_model.model.model.layers.{layer}.{module_path(mod)}"
        sd[f"{pre}.lora_A.weight"] = A[0].float().cpu().contiguous()
        sd[f"{pre}.lora_B.weight"] = B[0].float().cpu().contiguous()
    return sd, time.time() - t0


def save_peft_adapter(sd, out_dir, manifest, model_name, rank, alpha, gen_seconds, dtype=torch.float16):
    from safetensors.torch import save_file
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(dtype) for k, v in sd.items()}, str(out_dir / "adapter_model.safetensors"))
    mods = sorted({k.split(".")[-3] for k in sd})
    # per-tool slices (E6) make the actual rank depend on the app; keep the trained scale alpha/rank
    r_actual = next(v.shape[0] for k, v in sd.items() if k.endswith("lora_A.weight"))
    alpha, rank = alpha * r_actual / rank, r_actual
    alpha = int(alpha) if float(alpha).is_integer() else alpha
    (out_dir / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": alpha, "lora_dropout": 0.0,
        "target_modules": mods, "bias": "none", "fan_in_fan_out": False, "inference_mode": True,
        "base_model_name_or_path": model_name}, indent=2))
    size = (out_dir / "adapter_model.safetensors").stat().st_size
    meta = {"app_id": manifest["app_id"], "app_version": manifest.get("app_version"),
            "manifest_hash": manifest_hash(manifest), "base_model": model_name, "rank": rank, "alpha": alpha,
            "n_params": sum(v.numel() for v in sd.values()), "bytes": size,
            "generation_seconds": round(gen_seconds, 3)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def verify(adapter_dir, model_name, hn, enc, manifest, prompt_text, alpha=16):
    """Check that PEFT loading of the exported adapter reproduces the hook-injected logits."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .runtime import load_base, app_weights
    from .hypernet import HyperNet, hn_targets
    tok = AutoTokenizer.from_pretrained(model_name)
    x = tok(prompt_text, return_tensors="pt")
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    peft = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    with torch.no_grad():
        l_peft = peft(**x).logits
    del peft, base
    B = load_base(model_name, device="cpu", rank=hn.rank, alpha=alpha, targets=hn_targets(hn))
    W = app_weights(hn, enc, manifest, "cpu")
    with torch.no_grad(), B["ctx"].use(HyperNet.expand(W, torch.zeros(1, dtype=torch.long))):
        l_hook = B["model"](**x).logits
    with torch.no_grad():
        l_base = B["model"](**x).logits
    return {"max_abs_diff_peft_vs_hook": float((l_peft - l_hook).abs().max()),
            "max_abs_diff_lora_vs_base": float((l_hook - l_base).abs().max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--out", default="adapters")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    from .hypernet import ElementEncoder, load_hypernet
    from .runtime import load_for_checkpoint
    ck = Path(args.run)
    ck = ck / "best.pt" if ck.is_dir() else ck
    hn, extra = load_hypernet(ck)
    model_name = extra.get("model", "Qwen/Qwen3-0.6B")
    a = extra.get("args", {})
    rank, alpha = a.get("rank", hn.rank), a.get("alpha", 16)
    if hn.config.get("encoder", "minilm") == "minilm":
        enc = ElementEncoder(device="cpu")
    else:  # E12: the encoder is the base model itself
        _, hn, enc, _ = load_for_checkpoint(ck, device="cpu")
    for mp in args.manifest:
        m = load_manifest(mp)
        sd, secs = generate_lora_state(hn, enc, m)
        d = Path(args.out) / f"{m['app_id']}@{manifest_hash(m)}"
        meta = save_peft_adapter(sd, d, m, model_name, rank, alpha, secs)
        print(json.dumps(meta))
        if args.verify:
            print(json.dumps(verify(d, model_name, hn, enc, m, "Hello, find me something to eat.", alpha)))


if __name__ == "__main__":
    main()
