"""Train the hypernetwork (or the generic-LoRA / in-context SFT baselines) end-to-end through the frozen base.

Every step samples several *virtual apps*: a random subset (>= min_tools) of one training app's tools
that always contains the target tools of the sampled queries, in shuffled order. That turns 60
training apps into thousands of distinct manifests, which is what the hypernetwork needs to generalise.

Examples
  # ours: manifest-conditioned LoRA, compact signatures (B) and no-tools (C) prompts mixed
  python -m t2l.train --out runs/hyper_BC --modes B,C
  # ablation: one shared LoRA for all apps (same parameterisation, no manifest input)
  python -m t2l.train --out runs/generic_BC --modes B,C --generic
  # strong baseline: shared LoRA with full JSON schemas in context (in-context multitask SFT)
  python -m t2l.train --out runs/sft_A --modes A --generic --apps_per_batch 4 --q_per_app 2 --steps 800
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from pathlib import Path

import torch

from .common import DATA, data_file, gold_call, load_jsonl, load_manifests, manifest_elements, request_text
from .hypernet import HyperNet, build_hypernet, make_encoder, save_hypernet
from .runtime import DEFAULT_MODEL, autocast, collate, encode_example, evaluate, load_base


def sample_virtual_app(rng, manifest, needed_names, min_tools, p_full):
    tools = manifest["tools"]
    if rng.random() < p_full:
        return list(tools)
    needed = [t for t in tools if t["name"] in needed_names]
    others = [t for t in tools if t["name"] not in needed_names]
    k = rng.randint(max(len(needed), min_tools), len(tools))
    sub = needed + rng.sample(others, k - len(needed))
    rng.shuffle(sub)
    return sub


def target_only_loss(model, ids, att, lab):
    """Cross-entropy on the tool-call tokens only.

    `model(labels=...)` projects *every* position onto the 152k-entry vocabulary (16 x 300 x 152k fp32
    = ~3 GB, plus a copy inside the loss), which OOMs a T4. Only ~15% of positions are targets, so we
    run the decoder, keep the hidden states at target positions, and apply lm_head to those only.
    """
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]
    sel = tgt != -100
    logits = model.lm_head(h[sel]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[sel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="B,C", help="comma list of prompt modes to train on (A,B,C)")
    ap.add_argument("--generic", action="store_true", help="ablation: one learned adapter for all apps")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--targets", default="q_proj,v_proj",
                    help="LoRA target modules, e.g. q_proj,k_proj,v_proj,o_proj[,up_proj,down_proj]")
    ap.add_argument("--hn_d", type=int, default=256, help="width of the app vector / set encoder")
    ap.add_argument("--arch", default="v1", choices=["v1", "slices", "xattn"],
                    help="hypernetwork: v1 | slices (E6 per-tool LoRA slices) | xattn (E7 per-layer cross-attention)")
    ap.add_argument("--tool_rank", type=int, default=2, help="rank of each per-tool slice (--arch slices)")
    ap.add_argument("--encoder", default="minilm", choices=["minilm", "qwen"],
                    help="manifest encoder: minilm (v1) | qwen (E12, base model's own token states)")
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--apps_per_batch", type=int, default=4)
    ap.add_argument("--q_per_app", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--min_tools", type=int, default=3)
    ap.add_argument("--p_full", type=float, default=0.3, help="prob. of using the complete app manifest")
    ap.add_argument("--train_apps", type=int, default=0, help="use only N training apps (scaling ablation)")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_n", type=int, default=160, help="validation records used for model selection")
    ap.add_argument("--val_subset", default="val_160", help="validation file in data/v3_2 used for selection")
    ap.add_argument("--train_extra", default="",
                    help="comma list of extra .jsonl files appended to train.jsonl (e.g. natural paraphrases)")
    ap.add_argument("--select_modes", default="", help="modes whose exact match picks best.pt (default: all trained)")
    ap.add_argument("--grad_ckpt", action="store_true", help="force gradient checkpointing")
    ap.add_argument("--no_grad_ckpt", action="store_true",
                    help="disable the automatic gradient checkpointing used on GPUs with < 24 GB")
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=25)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    modes = args.modes.split(",")

    B = load_base(args.model, rank=args.rank, alpha=args.alpha, targets=args.targets.split(","))
    dev, tok, model = B["device"], B["tok"], B["model"]
    small_gpu = dev == "cuda" and torch.cuda.get_device_properties(0).total_memory < 24e9
    ckpt = args.grad_ckpt or (small_gpu and not args.no_grad_ckpt)
    if ckpt:
        print("gradient checkpointing: on", flush=True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        # HF only checkpoints when module.training is True. Qwen3 has no dropout, so train mode is
        # numerically identical to eval mode here; base weights stay frozen.
        model.train()
    if small_gpu and args.grad_accum == 1 and args.apps_per_batch >= 4:
        # same effective batch, half the activation memory per forward pass
        args.apps_per_batch //= 2
        args.grad_accum = 2
        print(f"small GPU: micro-batching {args.apps_per_batch} apps x {args.q_per_app} queries, "
              f"grad_accum {args.grad_accum}", flush=True)
    enc = make_encoder(args.encoder, B)
    extra_kw = {"tool_rank": args.tool_rank} if args.arch == "slices" else {}
    hn = build_hypernet(args.arch, B["specs"], emb_dim=enc.dim, rank=args.rank, d=args.hn_d, generic=args.generic,
                        encoder=args.encoder, **extra_kw).to(dev)
    n_params = sum(p.numel() for p in hn.parameters())
    print(f"hypernet params: {n_params / 1e6:.1f}M  lora params/app: "
          f"{sum(args.rank * (s[2] + s[3]) for s in B['specs']) / 1e6:.2f}M  device={dev}", flush=True)

    manifests = load_manifests()
    train = load_jsonl(DATA / "train.jsonl")
    for extra in filter(None, args.train_extra.split(",")):
        train += load_jsonl(extra)
    by_app = collections.defaultdict(list)
    for r in train:
        by_app[r["app_id"]].append(r)
    apps = sorted(by_app)
    if args.train_apps:
        apps = sorted(random.Random(123).sample(apps, args.train_apps))
    val = load_jsonl(data_file(args.val_subset))[: args.eval_n]
    print(f"train apps: {len(apps)}  train records: {sum(len(by_app[a]) for a in apps)}", flush=True)

    opt = torch.optim.AdamW(hn.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    scaler = torch.amp.GradScaler("cuda") if B["use_scaler"] else None

    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    best, t0, run_loss = -1.0, time.time(), []
    for step in range(1, args.steps + 1):
        hn.train()
        for _ in range(args.grad_accum):
            batch_apps = rng.sample(apps, min(args.apps_per_batch, len(apps)))
            examples, el_lists, index = [], [], []
            for ai, app in enumerate(batch_apps):
                recs = rng.sample(by_app[app], args.q_per_app)
                m = manifests[app]
                tools = sample_virtual_app(rng, m, {gold_call(r)["name"] for r in recs}, args.min_tools, args.p_full)
                mode = rng.choice(modes)
                el_lists.append(manifest_elements(m, tools))
                for r in recs:
                    examples.append(encode_example(tok, mode, m, tools, request_text(r), gold_call(r), args.max_len))
                    index.append(ai)
            ids, att, lab = collate(examples, tok.pad_token_id, dev)
            inp = enc.batch(el_lists, dev)
            with autocast(dev, B["ac_dtype"]):
                W = HyperNet.expand(hn(*inp), torch.tensor(index, device=dev))
            # backward must run while the LoRA context is active: gradient checkpointing re-runs each
            # layer's forward during backward, and that recomputation has to see the same adapters
            with B["ctx"].use(W):
                with autocast(dev, B["ac_dtype"]):
                    loss = target_only_loss(model, ids, att, lab) / args.grad_accum
                (scaler.scale(loss) if scaler else loss).backward()
            run_loss.append(loss.item() * args.grad_accum)
        if scaler:
            scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(hn.parameters(), 1.0)
        (scaler.step(opt), scaler.update()) if scaler else opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()

        if step % args.log_every == 0:
            l = sum(run_loss) / len(run_loss)
            run_loss = []
            rec = {"step": step, "loss": round(l, 4), "grad_norm": round(float(gn), 3),
                   "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)}
            if dev == "cuda":
                rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

        if step % args.eval_every == 0 or step == args.steps:
            hn.eval()
            model.eval()  # eval mode re-enables the KV cache for generation
            res = {}
            for mode in modes:
                met, _ = evaluate(B, val, manifests, mode, hn, enc, batch_size=16)
                res[mode] = {k: round(met["overall"][k], 4) for k in ("tool_acc", "exact_match", "arg_f1")}
            if ckpt:
                model.train()
            if dev == "cuda":
                torch.cuda.empty_cache()
            sel = args.select_modes.split(",") if args.select_modes else list(res)
            score = sum(res[m]["exact_match"] for m in sel) / len(sel)
            rec = {"step": step, "val": res, "val_score": score}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            save_hypernet(hn, out / "last.pt", {"step": step, "args": vars(args), "model": args.model})
            if score > best:
                best = score
                save_hypernet(hn, out / "best.pt", {"step": step, "val": res, "args": vars(args), "model": args.model})
                print(f"  new best {best:.4f} -> {out / 'best.pt'}", flush=True)
    print(f"done in {time.time() - t0:.0f}s, best val exact {best:.4f}")


if __name__ == "__main__":
    main()
