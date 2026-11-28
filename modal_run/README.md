# Tool-to-LoRA on Modal

This folder is self-contained. It runs the existing `t2l/` code unchanged on Modal GPUs. Nothing outside `modal_run/` is modified. Outputs live in the Modal Volume **`tool2lora`**.

All commands run from the project root in PowerShell.

## Jobs
```powershell
modal_run\.venv\Scripts\modal run modal_run/app.py --job list
```
| Job | What | GPU time (L4, est.) |
|---|---|---|
| `smoke` | 20 steps + small validation: checks GPU, memory, volume | ~5 min |
| `hyper_BC` | **ours**: hypernetwork, modes B+C, 2000 steps | ~1–1.5 h |
| `generic_BC` | baseline: one shared LoRA, modes B+C | ~1–1.5 h |
| `sft_A` | baseline: shared LoRA with full schemas in context | ~1 h |
| `eval_zeroshot` | lexical + zero-shot A/B on test_800 | ~20 min |
| `eval_hyper` | test_800 for hyper B/C, sample apps, adapter export, table | ~20 min |

Launch in the background (keeps running if you close the laptop):
```powershell
modal_run\.venv\Scripts\modal run --detach modal_run/app.py --job hyper_BC
```
Live logs: Modal dashboard → Apps → `tool2lora`.

## Where results are
```
tool2lora volume
  runs/<job>/   best.pt  last.pt  train_log.jsonl  args.json
  results/      <name>.json  <name>.preds.jsonl
  adapters/     <app>@<hash>/adapter_model.safetensors ...
  hf_cache/     model downloads (not needed locally)
```
Browse:
```powershell
modal_run\.venv\Scripts\modal volume ls tool2lora runs/hyper_BC
```
Download into `modal_run/outputs/` (never into the main project folders):
```powershell
modal_run\.venv\Scripts\modal volume get tool2lora runs/hyper_BC modal_run/outputs/
```
```powershell
modal_run\.venv\Scripts\modal volume get tool2lora results modal_run/outputs/
```

## Notes
- Each job has a 4-hour cap (`TIMEOUT_S` in `app.py`).
- The volume is committed every 5 minutes, so a crash loses at most 5 minutes of checkpoints.
- On an L4 (24 GB) the trainer uses bf16 and the full batch of 16 without gradient checkpointing, so the numbers can differ slightly from the Colab T4 (fp16 + checkpointing) run.
