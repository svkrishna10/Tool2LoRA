"""Base-model loading, tokenisation, batched generation with per-app LoRA, and evaluation."""
from __future__ import annotations

import collections
import contextlib
import time

import torch

from .common import (aggregate, gold_call, manifest_elements, parse_call, render_prompt, render_target,
                     request_text, score_call)
from .hypernet import TARGET_MODULES, HyperNet, LoRAContext, inject_lora

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def precision_setup(device):
    """-> (base_dtype, autocast_dtype or None, use_grad_scaler)."""
    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, torch.bfloat16, False
        return torch.float32, torch.float16, True  # T4: fp32 weights, fp16 autocast
    return torch.float32, None, False


def autocast(device, dtype):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device, dtype=dtype)


def load_base(model_name=DEFAULT_MODEL, device=None, rank=8, alpha=16, targets=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or pick_device()
    base_dtype, ac_dtype, use_scaler = precision_setup(device)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=base_dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ctx = LoRAContext(scale=alpha / rank)
    specs = inject_lora(model, ctx, tuple(targets) if targets else TARGET_MODULES)
    gc = model.generation_config
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k = False, None, None, None
    return dict(tok=tok, model=model, ctx=ctx, specs=specs, device=device, ac_dtype=ac_dtype,
                use_scaler=use_scaler, model_name=model_name, rank=rank, alpha=alpha)


def load_for_checkpoint(ckpt, model_name=None, device=None):
    """Load a hypernet checkpoint + a base model wired exactly as it was trained
    (same rank, alpha and target modules). Returns (B, hn, enc, extra)."""
    from pathlib import Path

    from .hypernet import ElementEncoder, hn_targets, load_hypernet
    ck = Path(ckpt)
    ck = ck / "best.pt" if ck.is_dir() else ck
    hn, extra = load_hypernet(ck)
    a = extra.get("args", {})
    B = load_base(model_name or extra.get("model", DEFAULT_MODEL), device=device, rank=hn.rank,
                  alpha=a.get("alpha", 16), targets=hn_targets(hn))
    hn.to(B["device"])
    return B, hn, ElementEncoder(device=B["device"]), extra


# ------------------------------------------------------------------ training batches
def encode_example(tok, mode, manifest, tools, user_text, call, max_len=2048):
    p = tok(render_prompt(tok, mode, manifest, tools, user_text), add_special_tokens=False).input_ids
    t = tok(render_target(call), add_special_tokens=False).input_ids
    if len(p) + len(t) > max_len:
        p = p[-(max_len - len(t)):]
    return p + t, [-100] * len(p) + t


def collate(examples, pad_id, device):
    L = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), L), pad_id, dtype=torch.long)
    lab = torch.full((len(examples), L), -100, dtype=torch.long)
    att = torch.zeros((len(examples), L), dtype=torch.long)
    for i, (x, y) in enumerate(examples):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids.to(device), att.to(device), lab.to(device)


# ------------------------------------------------------------------ generation / eval
def app_weights(hn: HyperNet | None, enc, manifest, device, tools=None):
    if hn is None:
        return None
    emb, kinds, pad = enc.batch([manifest_elements(manifest, tools)], device)
    with torch.no_grad():
        return hn(emb, kinds, pad)


@torch.no_grad()
def generate(B, prompts: list[str], weights_one_app=None, max_new_tokens=160, grammar=None):
    """grammar: optional (GrammarCache, compiled_grammar) for schema-constrained decoding."""
    tok, model, device = B["tok"], B["model"], B["device"]
    kw = {}
    if grammar is not None:
        from .grammar import CALL_PREFIX, GrammarLogitsProcessor
        prompts = [p + CALL_PREFIX for p in prompts]
    tok.padding_side = "left"
    x = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    if grammar is not None:
        from transformers import LogitsProcessorList
        kw["logits_processor"] = LogitsProcessorList(
            [GrammarLogitsProcessor(grammar[0], grammar[1], len(prompts), x.input_ids.shape[1])])
    w = None
    if weights_one_app is not None:
        w = HyperNet.expand(weights_one_app, torch.zeros(len(prompts), dtype=torch.long, device=device))
    with B["ctx"].use(w), autocast(device, B["ac_dtype"]):
        out = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                             **kw)
    tok.padding_side = "right"
    texts = tok.batch_decode(out[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    plens = x.attention_mask.sum(1).tolist()
    if grammar is not None:  # report the same text format as unconstrained decoding
        texts = [f"{CALL_PREFIX}{t.strip()}\n</tool_call>" for t in texts]
        plens = [n - len(tok(CALL_PREFIX, add_special_tokens=False).input_ids) for n in plens]
    return texts, plens


def evaluate(B, records, manifests, mode, hn=None, enc=None, batch_size=8, max_new_tokens=160, log_every=0,
             gcache=None):
    """Returns (metrics, predictions). Metrics are reported overall, per example type, and on the
    lexical-hard subset (requests where the no-model word-overlap baseline picks the wrong tool)."""
    by_app = collections.defaultdict(list)
    for r in records:
        by_app[r["app_id"]].append(r)
    preds, t0, done = [], time.time(), 0
    for app, rs in by_app.items():
        m = manifests[app]
        W = app_weights(hn, enc, m, B["device"])
        tool_by_name = {t["name"]: t for t in m["tools"]}
        for i in range(0, len(rs), batch_size):
            chunk = rs[i:i + batch_size]
            prompts = [render_prompt(B["tok"], mode, m, m["tools"], request_text(r)) for r in chunk]
            g = (gcache, gcache.get(m)) if gcache is not None else None
            texts, plens = generate(B, prompts, W, max_new_tokens, grammar=g)
            for r, txt, plen in zip(chunk, texts, plens):
                pc = parse_call(txt)
                preds.append({"record_id": r["record_id"], "app_id": app, "request": request_text(r),
                              "gold": gold_call(r), "pred": pc, "raw": txt, "prompt_tokens": plen,
                              "example_type": r["metadata"].get("example_type"),
                              "lexical_hard": r["metadata"].get("lexical_hard", False),
                              "score": score_call(pc, gold_call(r), tool_by_name)})
            done += len(chunk)
            if log_every and done % log_every < batch_size:
                print(f"  eval {done}/{len(records)}  {time.time() - t0:.0f}s", flush=True)
    return summarize(preds), preds


def summarize(preds):
    out = {"overall": aggregate([p["score"] for p in preds])}
    hard = [p["score"] for p in preds if p.get("lexical_hard")]
    if hard:
        out["lexical_hard"] = aggregate(hard)
    types = collections.defaultdict(list)
    for p in preds:
        types[p.get("example_type")].append(p["score"])
    out["by_type"] = {k: aggregate(v) for k, v in types.items()}
    out["mean_prompt_tokens"] = sum(p["prompt_tokens"] for p in preds) / max(len(preds), 1)
    return out
