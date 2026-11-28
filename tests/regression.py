"""Regression guard: v1 behaviour must not change while new experiment options are added.

Fingerprints (CPU, deterministic):
  1. losses of a 3-step training run with the v1 command line
  2. sha256 of the LoRA tensors that v1's best.pt generates for sample_apps/snackrun.json
  3. raw generated text for 6 validation records in mode B and mode C with v1's best.pt

  .venv\\Scripts\\python tests/regression.py --record   # once, on the v1-baseline code
  .venv\\Scripts\\python tests/regression.py            # after changes: must print ALL MATCH
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FP = ROOT / "tests" / "baseline_fingerprints.json"
V1_CKPT = ROOT / "modal_run" / "outputs" / "hyper_BC" / "best.pt"


def train_losses():
    with tempfile.TemporaryDirectory() as d:
        cmd = [sys.executable, "-m", "t2l.train", "--out", d, "--steps", "3", "--apps_per_batch", "2",
               "--q_per_app", "2", "--grad_accum", "2", "--grad_ckpt", "--warmup", "1", "--eval_n", "2",
               "--log_every", "1", "--eval_every", "99"]
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
        rows = [json.loads(l) for l in open(Path(d) / "train_log.jsonl")]
    return [r["loss"] for r in rows if "loss" in r]


def adapter_hash():
    import torch
    from t2l.common import load_manifest
    from t2l.export_adapter import generate_lora_state
    from t2l.hypernet import ElementEncoder, load_hypernet
    hn, _ = load_hypernet(V1_CKPT)
    sd, _ = generate_lora_state(hn, ElementEncoder(), load_manifest(ROOT / "sample_apps" / "snackrun.json"))
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].to(torch.float16).numpy().tobytes())
    return h.hexdigest()


def generations():
    from t2l.common import DATA, load_jsonl, load_manifests, render_prompt, request_text
    from t2l.hypernet import ElementEncoder, load_hypernet
    from t2l.runtime import app_weights, generate, load_base
    hn, _ = load_hypernet(V1_CKPT)
    B = load_base("Qwen/Qwen3-0.6B", device="cpu", rank=hn.rank)
    enc = ElementEncoder()
    ms = load_manifests()
    recs = load_jsonl(DATA / "val_160.jsonl")[::27][:6]
    out = {}
    for mode in ("B", "C"):
        texts = []
        for r in recs:
            m = ms[r["app_id"]]
            (t,), _ = generate(B, [render_prompt(B["tok"], mode, m, m["tools"], request_text(r))],
                               app_weights(hn, enc, m, "cpu"))
            texts.append(t)
        out[mode] = texts
    return out


def main():
    cur = {"train_losses": train_losses(), "adapter_sha256": adapter_hash(), "generations": generations()}
    if "--record" in sys.argv:
        FP.write_text(json.dumps(cur, indent=2, ensure_ascii=False))
        print("recorded", FP)
        print(json.dumps(cur, indent=2, ensure_ascii=False))
        return
    ref = json.loads(FP.read_text())
    ok = True
    for k in ref:
        same = ref[k] == cur[k]
        ok &= same
        print(f"{k:16s} {'MATCH' if same else 'DIFFERENT'}")
        if not same:
            print("   ref:", ref[k])
            print("   now:", cur[k])
    print("ALL MATCH" if ok else "REGRESSION")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
