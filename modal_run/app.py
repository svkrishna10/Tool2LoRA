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
                 "accelerate", "xgrammar")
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

# ---------------------------------------------------------------- mode-C experiments (docs/ROADMAP.md)
# Each experiment = (optional) training run + mode-C evaluation on val_320 and test_800, each with and
# without grammar-constrained decoding. Results: /vol/results/<exp>_C_{val,test}[_g].json (+ .preds.jsonl).
SELECT = ["--val_subset", "val_320", "--eval_n", "320", "--select_modes", "C"]
ATTN4 = "q_proj,k_proj,v_proj,o_proj"
EXPERIMENTS: dict[str, dict] = {
    "E0": {"run": "runs/hyper_BC"},  # v1, already trained
    "E1": {"train": ["--modes", "C"] + SELECT},
    "E3": {"train": ["--modes", "B,C", "--hn_d", "1024"] + SELECT},
    "E4a": {"train": ["--modes", "B,C", "--rank", "16", "--alpha", "32", "--targets", ATTN4] + SELECT},
    "E4b": {"train": ["--modes", "B,C", "--rank", "16", "--alpha", "32", "--targets",
                      ATTN4 + ",up_proj,down_proj"] + SELECT},
}


def experiment_commands(name: str, spec: dict) -> list[list[str]]:
    run = spec.get("run", f"runs/{name}")
    cmds = []
    if "train" in spec:
        cmds.append(["t2l.train", "--out", run, "--steps", "2000"] + spec["train"])
    for subset, tag in (("val_320", "val"), ("test_800", "test")):
        for grammar in (False, True):
            cmds.append(["t2l.evaluate", "--subset", subset, "--mode", "C", "--run", run,
                         "--name", f"{name}_C_{tag}{'_g' if grammar else ''}"] + (["--grammar"] if grammar else []))
    return cmds


# Phase 2 (architecture). PHASE2_BASE is the starting config; it is set from the Phase-1 results
# (e.g. switch to ["--modes", "C"] if E1 wins) before launching.
PHASE2_BASE = ["--modes", "B,C"]
EXPERIMENTS.update({
    "E6": {"train": PHASE2_BASE + ["--arch", "slices", "--rank", "4", "--alpha", "8", "--tool_rank", "2"] + SELECT},
    "E7": {"train": PHASE2_BASE + ["--arch", "xattn"] + SELECT},
    "E12": {"train": PHASE2_BASE + ["--encoder", "qwen"] + SELECT},
})

# Phase 3 (confirm): E6 variants, a control that separates "per-tool slices" from "lower app rank", and
# extra seeds of E6 so the headline number is a mean over 3 runs.
E6_ARGS = ["--arch", "slices", "--rank", "4", "--alpha", "8", "--tool_rank", "2"]
EXPERIMENTS.update({
    "E6q": {"train": PHASE2_BASE + E6_ARGS + ["--targets", ATTN4] + SELECT},          # E6 on q,k,v,o
    "E6r8": {"train": PHASE2_BASE + ["--arch", "slices", "--rank", "8", "--alpha", "16", "--tool_rank", "2"]
             + SELECT},                                                                 # E6, app rank 8
    "E0r4": {"train": PHASE2_BASE + ["--rank", "4", "--alpha", "8"] + SELECT},         # v1 at rank 4 (control)
    "E6_s1": {"train": PHASE2_BASE + E6_ARGS + ["--seed", "1"] + SELECT},
    "E6_s2": {"train": PHASE2_BASE + E6_ARGS + ["--seed", "2"] + SELECT},
})

JOBS.update({name: experiment_commands(name, spec) for name, spec in EXPERIMENTS.items()})

# Baselines for the final comparison (all on test_800). Names: <system>_<mode>[_g].
def _ev(mode, name, run=None, grammar=False):
    return (["t2l.evaluate", "--subset", "test_800", "--mode", mode, "--name", name + ("_g" if grammar else "")]
            + (["--run", run] if run else []) + (["--grammar"] if grammar else []))


JOBS["baselines_zeroshot"] = [["t2l.evaluate", "--subset", "test_800", "--lexical", "--name", "lexical"]] + [
    _ev(m, f"zeroshot_{m}", grammar=g) for m in ("A", "B", "C") for g in (False, True)]
JOBS["baseline_sft_A"] = JOBS["sft_A"] + [_ev("A", "sftA_A", "runs/sft_A", g) for g in (False, True)]
JOBS["baseline_generic"] = JOBS["generic_BC"] + [_ev(m, f"generic_{m}", "runs/generic_BC", g)
                                                 for m in ("B", "C") for g in (False, True)]
# Grammar v2 (any key order + trailing newline, t2l/gbnf.py): redo every grammar evaluation.
_RUNS = {"E0": "runs/hyper_BC", **{e: f"runs/{e}" for e in ("E1", "E3", "E4a", "E4b", "E6", "E7", "E12", "E6q", "E6r8",
                                                            "E0r4", "E6_s1", "E6_s2")}}


def _regrammar(exps):
    return [["t2l.evaluate", "--subset", s, "--mode", "C", "--run", _RUNS[e], "--name", f"{e}_C_{t}_g", "--grammar"]
            for e in exps for s, t in (("val_320", "val"), ("test_800", "test"))]


JOBS["regrammar2_a"] = _regrammar(["E0", "E1", "E3", "E4a"])
JOBS["regrammar2_b"] = _regrammar(["E4b", "E6", "E7", "E12"])
JOBS["regrammar2_base"] = [_ev(m, f"zeroshot_{m}", grammar=True) for m in ("A", "B", "C")] + [
    _ev("A", "sftA_A", "runs/sft_A", True), _ev("B", "E0_B", "runs/hyper_BC", True), _ev("B", "E6_B", "runs/E6", True)]
JOBS["regrammar2_p3"] = _regrammar(["E6q", "E6r8", "E0r4", "E6_s1", "E6_s2"]) + [
    _ev(m, f"generic_{m}", "runs/generic_BC", True) for m in ("B", "C")]
JOBS["modeB_E0_E6"] =[_ev("B", f"{e}_B", f"runs/{r}", g) for e, r in (("E0", "hyper_BC"), ("E6", "E6"))
                       for g in (False, True)]
JOBS["regrammar_p1"] = [  # grammar columns of Phase 1 again, after the date-time/maxLength grammar fix
    ["t2l.evaluate", "--subset", subset, "--mode", "C", "--run", EXPERIMENTS[e].get("run", f"runs/{e}"),
     "--name", f"{e}_C_{tag}_g", "--grammar"]
    for e in ("E0", "E1", "E3", "E4a", "E4b") for subset, tag in (("val_320", "val"), ("test_800", "test"))
]
JOBS["p2_smoke"] = [  # 10 steps of each Phase-2 variant + tiny grammar eval, to catch GPU-only issues
    cmd
    for arch, extra in (("E6", ["--arch", "slices", "--rank", "4", "--alpha", "8"]), ("E7", ["--arch", "xattn"]),
                        ("E12", ["--encoder", "qwen"]))
    for cmd in (["t2l.train", "--out", f"runs/p2_smoke_{arch}", "--steps", "10", "--log_every", "5", "--eval_every",
                 "10", "--val_subset", "val_320", "--eval_n", "16", "--select_modes", "C"] + extra,
                ["t2l.evaluate", "--subset", "val_320", "--limit", "32", "--mode", "C", "--run",
                 f"runs/p2_smoke_{arch}", "--name", f"p2_smoke_{arch}_C_g", "--grammar"])
]
JOBS["exp_smoke"] = [  # 10 steps of the most complex config + tiny grammar eval: catches wiring bugs cheaply
    ["t2l.train", "--out", "runs/exp_smoke", "--steps", "10", "--log_every", "5", "--eval_every", "10",
     "--rank", "16", "--alpha", "32", "--targets", ATTN4 + ",up_proj,down_proj", "--hn_d", "1024"] + SELECT[:2]
    + ["--eval_n", "16", "--select_modes", "C"],
    ["t2l.evaluate", "--subset", "val_320", "--limit", "32", "--mode", "C", "--run", "runs/exp_smoke",
     "--name", "exp_smoke_C_g", "--grammar"],
]


# Natural phrasing (paraphrase_app.py writes /vol/para): retrain on templated + natural requests, and score
# every system on the natural test set. Names: <system>_<mode>_nat[_g] for test_800_nat.
NAT_TEST = "para/test_800_nat.jsonl"


def _evn(mode, name, run=None, grammar=False):
    return _ev(mode, name, run, grammar)[:2] + [NAT_TEST] + _ev(mode, name, run, grammar)[3:]


JOBS["nat_eval_old"] = [["t2l.evaluate", "--subset", NAT_TEST, "--lexical", "--name", "lexical_nat"]] + [
    _evn("C", "E6_C_nat", "runs/E6", g) for g in (False, True)] + [
    _evn("C", "generic_C_nat", "runs/generic_BC", True), _evn("B", "E6_B_nat", "runs/E6", True),
    _evn("B", "E0_B_nat", "runs/hyper_BC", True), _evn("A", "sftA_A_nat", "runs/sft_A", True),
    _evn("A", "zeroshot_A_nat", None, True), _evn("B", "zeroshot_B_nat", None, True)]
PARA = ["--train_extra", "para/train_nat.jsonl", "--val_subset", "para/val_mix.jsonl", "--eval_n", "640",
        "--select_modes", "C"]


def _para_job(name, train_args, generic=False):
    run = f"runs/{name}"
    modes = ("B", "C") if not generic else ("B", "C")
    return [["t2l.train", "--out", run, "--steps", "2000"] + train_args + PARA] + [
        f(m, f"{name}_{m}" + suffix, run, g) for m in modes for f, suffix in ((_ev, ""), (_evn, "_nat"))
        for g in ((False, True) if m == "C" else (True,))]


JOBS["E6p"] = _para_job("E6p", PHASE2_BASE + E6_ARGS)
JOBS["E6p_s1"] = _para_job("E6p_s1", PHASE2_BASE + E6_ARGS + ["--seed", "1"])
JOBS["E6p_s2"] = _para_job("E6p_s2", PHASE2_BASE + E6_ARGS + ["--seed", "2"])
JOBS["generic_p"] = _para_job("generic_p", ["--modes", "B,C", "--generic"], generic=True)
JOBS["generic_p_eval"] = JOBS["generic_p"][1:]  # generic_p was preempted after its training had finished
JOBS["nat_smoke"] = [  # 10 steps with paraphrase data + tiny natural eval (needs the paraphrase smoke files)
    ["t2l.train", "--out", "runs/nat_smoke", "--steps", "10", "--log_every", "5", "--eval_every", "10",
     "--train_extra", "para/train_nat_smoke.jsonl", "--val_subset", "para/val_mix_smoke.jsonl", "--eval_n", "16",
     "--select_modes", "C"] + E6_ARGS,
    ["t2l.evaluate", "--subset", "para/test_800_nat_smoke.jsonl", "--limit", "16", "--mode", "C", "--run",
     "runs/nat_smoke", "--name", "nat_smoke_C_g", "--grammar"]]


@app.function(gpu=GPU, volumes={"/vol": vol}, timeout=TIMEOUT_S)
def run_commands(commands: list[list[str]], label: str) -> list[int]:
    import os
    import subprocess
    import threading

    os.chdir("/root/proj")
    for d in ("runs", "results", "adapters", "hf_cache", "para"):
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
            # a preempted job is restarted with the same commands: never retrain over a finished run
            done = f"{cmd[cmd.index('--out') + 1]}/.done" if cmd[0] == "t2l.train" else None
            if done and os.path.exists(done):
                print(f"[modal:{label}] skip (already trained): {' '.join(cmd)}", flush=True)
                codes.append(0)
                continue
            print(f"\n[modal:{label}] $ python -m {' '.join(cmd)}", flush=True)
            codes.append(subprocess.run(["python", "-u", "-m", *cmd]).returncode)
            if done and codes[-1] == 0:
                open(done, "w").close()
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
