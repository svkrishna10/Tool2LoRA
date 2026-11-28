"""Run the Tool-to-LoRA pipeline on Modal GPUs, without touching the rest of the project.

The existing code (t2l/, data/v3_2/, sample_apps/) is copied read-only into the container and run
unchanged with `python -m t2l.<script> ...`. All outputs go to the Modal Volume "tool2lora":

    /vol/runs/<job>/      best.pt, last.pt, train_log.jsonl, args.json
    /vol/results/         evaluation metrics + predictions
    /vol/adapters/        exported PEFT adapters
    /vol/hf_cache/        Hugging Face model cache (shared by all jobs)

Usage (from the project root, with the modal_run venv):
    modal_run\\.venv\\Scripts\\modal run modal_run/app.py --job smoke
    modal_run\\.venv\\Scripts\\modal run --detach modal_run/app.py --job hyper_BC
    modal_run\\.venv\\Scripts\\modal run modal_run/app.py --job list
See modal_run/README.md for downloading results.
"""
from __future__ import annotations

import pathlib

import modal

PROJ = pathlib.Path(__file__).resolve().parents[1]
GPU = "L4"
TIMEOUT_S = 4 * 3600  # hard cap per job so a stuck run can't drain credits

vol = modal.Volume.from_name("tool2lora", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers>=4.51", "peft", "sentence-transformers", "safetensors", "jsonschema",
                 "accelerate")
    .env({"HF_HOME": "/vol/hf_cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(PROJ / "t2l", "/root/proj/t2l", ignore=["**/__pycache__"])
    .add_local_dir(PROJ / "data" / "v3_2", "/root/proj/data/v3_2")
    .add_local_dir(PROJ / "sample_apps", "/root/proj/sample_apps")
)

app = modal.App("tool2lora", image=image)

# Each job is the exact command the Colab notebook runs (minus "python -m").
JOBS: dict[str, list[list[str]]] = {
    # ~5 min: checks GPU, memory (peak_gb), volume writes, validation
    "smoke": [["t2l.train", "--out", "runs/modal_smoke", "--modes", "B,C", "--steps", "20", "--log_every", "5",
               "--eval_every", "20", "--eval_n", "16"]],
    "hyper_BC": [["t2l.train", "--out", "runs/hyper_BC", "--modes", "B,C", "--steps", "2000"]],
    "generic_BC": [["t2l.train", "--out", "runs/generic_BC", "--modes", "B,C", "--generic", "--steps", "2000"]],
    "sft_A": [["t2l.train", "--out", "runs/sft_A", "--modes", "A", "--generic", "--steps", "600",
               "--apps_per_batch", "4", "--q_per_app", "2", "--grad_ckpt", "--eval_every", "200", "--eval_n", "80"]],
    "eval_zeroshot": [["t2l.evaluate", "--lexical", "--name", "lexical"],
                      ["t2l.evaluate", "--mode", "A", "--name", "zeroshot_A"],
                      ["t2l.evaluate", "--mode", "B", "--name", "zeroshot_B"]],
    "eval_hyper": [["t2l.evaluate", "--mode", "B", "--run", "runs/hyper_BC", "--name", "hyper_B"],
                   ["t2l.evaluate", "--mode", "C", "--run", "runs/hyper_BC", "--name", "hyper_C"],
                   ["t2l.infer", "--run", "runs/hyper_BC", "--apps", "sample_apps", "--mode", "B"],
                   ["t2l.infer", "--run", "runs/hyper_BC", "--apps", "sample_apps", "--mode", "C"],
                   ["t2l.export_adapter", "--run", "runs/hyper_BC", "--manifest", "sample_apps/snackrun.json",
                    "sample_apps/plantpal.json", "sample_apps/tunebox.json", "--out", "adapters", "--verify"],
                   ["t2l.evaluate", "--table"]],
}


@app.function(gpu=GPU, volumes={"/vol": vol}, timeout=TIMEOUT_S)
def run_commands(commands: list[list[str]], label: str) -> list[int]:
    import os
    import subprocess
    import threading

    os.chdir("/root/proj")
    for d in ("runs", "results", "adapters", "hf_cache"):
        os.makedirs(f"/vol/{d}", exist_ok=True)
        if d != "hf_cache" and not os.path.exists(d):
            os.symlink(f"/vol/{d}", d)

    # commit the volume every 5 min so checkpoints survive a crash / preemption
    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            try:
                vol.commit()
            except Exception as e:  # never let a commit hiccup kill training
                print(f"[modal] volume commit failed: {e}", flush=True)

    threading.Thread(target=committer, daemon=True).start()
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    codes = []
    try:
        for cmd in commands:
            print(f"\n[modal:{label}] $ python -m {' '.join(cmd)}", flush=True)
            codes.append(subprocess.run(["python", "-u", "-m", *cmd]).returncode)
            print(f"[modal:{label}] exit code {codes[-1]}", flush=True)
            vol.commit()
    finally:
        stop.set()
        vol.commit()
    return codes


@app.local_entrypoint()
def main(job: str = "smoke"):
    if job == "list":
        for k, v in JOBS.items():
            print(f"{k:14s} " + " ; ".join(" ".join(c) for c in v))
        return
    if job not in JOBS:
        raise SystemExit(f"unknown job {job!r}; choose from {', '.join(JOBS)}")
    codes = run_commands.remote(JOBS[job], job)
    print(f"[{job}] exit codes: {codes}")
    if any(codes):
        raise SystemExit(1)
