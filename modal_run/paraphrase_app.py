"""Generate natural-phrasing paraphrases of the dataset on Modal (vLLM), into the "tool2lora" volume.

Training requests are rewritten by one model (Qwen2.5-7B-Instruct) and validation/test requests by a
different one (Qwen3-8B), so the natural test set does not share the training paraphraser's style.
Prompting and the keep/reject check live in t2l/paraphrase.py (every argument value must survive verbatim).

Outputs (/vol/para/):  <subset>_nat.jsonl   validated paraphrase records (same format as data/v3_2)
                       <subset>_nat.stats.json
                       val_mix.jsonl         val_320 + val_320_nat (model selection for the retraining)

  modal_run\\.venv\\Scripts\\modal run --detach modal_run/paraphrase_app.py              # everything
  modal_run\\.venv\\Scripts\\modal run modal_run/paraphrase_app.py --part smoke          # 40 records each
"""
from __future__ import annotations

import pathlib

import modal

PROJ = pathlib.Path(__file__).resolve().parents[1]
vol = modal.Volume.from_name("tool2lora", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.9.2", "transformers==4.53.2", "jsonschema")
    .env({"HF_HOME": "/vol/hf_cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(PROJ / "t2l", "/root/proj/t2l", ignore=["**/__pycache__"])
    .add_local_dir(PROJ / "data" / "v3_2", "/root/proj/data/v3_2")
)
app = modal.App("tool2lora-para", image=image)

TRAIN_MODEL = "Qwen/Qwen2.5-7B-Instruct"
EVAL_MODEL = "Qwen/Qwen3-8B"
# (subset, samples per request, paraphrases kept per request)
PARTS = {
    "eval": (EVAL_MODEL, [("val_320", 5, 1), ("test_800", 5, 1)]),
    "train": (TRAIN_MODEL, [("train", 5, 2)]),
}


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=3 * 3600)
def generate(model: str, jobs: list, limit: int = 0, suffix: str = "") -> dict:
    import collections
    import json
    import os
    import sys
    import time

    sys.path.insert(0, "/root/proj")
    os.chdir("/root/proj")
    from vllm import LLM, SamplingParams

    from t2l.common import DATA, load_jsonl, load_manifests
    from t2l.paraphrase import build_prompt, check, make_records

    os.makedirs("/vol/para", exist_ok=True)
    manifests = load_manifests()
    llm = LLM(model=model, dtype="bfloat16", max_model_len=1024, gpu_memory_utilization=0.92,
              enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    kw = {"enable_thinking": False} if "Qwen3" in model else {}
    summary = {}
    for subset, n, k in jobs:
        recs = load_jsonl(DATA / f"{subset}.jsonl")
        if limit:
            recs = recs[:limit]
        prompts = [tok.apply_chat_template(build_prompt(r, manifests[r["app_id"]]), tokenize=False,
                                           add_generation_prompt=True, **kw) for r in recs]
        sp = SamplingParams(n=n, temperature=0.9, top_p=0.95, max_tokens=80, seed=1, stop=["\n"])
        t0 = time.time()
        outs = llm.generate(prompts, sp)
        reasons, kept, raw = collections.Counter(), [], []
        for r, o in zip(recs, outs):
            texts = [c.text for c in o.outputs]
            for t in texts:
                reasons[check(r, t)[1].split(":")[0]] += 1
            new = make_records(r, texts, k, "nat")
            kept += new
            raw.append({"record_id": r["record_id"], "original": r["messages"][0]["content"], "samples": texts,
                        "kept": [x["messages"][0]["content"] for x in new]})
        name = f"{subset}_nat{suffix}"
        with open(f"/vol/para/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in kept)
        with open(f"/vol/para/{name}.raw.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in raw)
        covered = len({x["metadata"]["paraphrase_of"] for x in kept})
        stats = {"model": model, "subset": subset, "records": len(recs), "samples_per_record": n,
                 "kept": len(kept), "records_with_paraphrase": covered,
                 "coverage": round(covered / max(1, len(recs)), 4),
                 "tool_phrase_rate": round(sum(x["metadata"]["tool_phrase"] for x in kept) / max(1, len(kept)), 4),
                 "sample_check": dict(reasons.most_common(12)), "gen_s": round(time.time() - t0, 1)}
        with open(f"/vol/para/{name}.stats.json", "w") as f:
            json.dump(stats, f, indent=2)
        print(json.dumps(stats), flush=True)
        summary[name] = stats
        if subset == "val_320":  # selection set for the retraining: original + natural validation requests
            with open(f"/vol/para/val_mix{suffix}.jsonl", "w", encoding="utf-8") as f:
                for x in load_jsonl(DATA / "val_320.jsonl")[: limit or None] + kept:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
        vol.commit()
    return summary


@app.local_entrypoint()
def main(part: str = "all"):
    if part == "smoke":
        calls = [generate.spawn(m, [(s, n, k) for s, n, k in jobs], 40, "_smoke") for m, jobs in PARTS.values()]
    else:
        calls = [generate.spawn(*PARTS[p]) for p in (PARTS if part == "all" else [part])]
    for c in calls:
        print(c.get())
