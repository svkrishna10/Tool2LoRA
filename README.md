# Tool-to-LoRA

A hypernetwork reads an app's tool manifest and generates a LoRA adapter for **Qwen3-0.6B**, so the model can call that app's tools without the full JSON schemas in its prompt. See [PLAN.md](PLAN.md) for the research design.

## Layout
```
t2l/                 code
  common.py          manifest -> hypernet text set, prompts (modes A/B/C), parsing, metrics
  data_clean.py      dataset v3.1 -> v3.2 (clean-up + fixed eval subsets)
  hypernet.py        HyperNet, per-sequence LoRA injection, sentence-encoder wrapper
  runtime.py         base model loading, batched generation, evaluation loop
  train.py           trains the hypernetwork / generic-LoRA / in-context SFT baselines
  evaluate.py        evaluates a configuration -> results/<name>.json, comparison table
  infer.py           try a trained hypernet on any manifest (sample_apps/)
  export_adapter.py  manifest -> PEFT adapter folder (-> GGUF for llama.cpp on the Pi)
data/v3_2/           cleaned dataset, manifests, test_800 / val_160 eval subsets
sample_apps/         3 hand-written unseen apps + 19 test queries (demo apps)
notebooks/colab_train.ipynb   the full training + evaluation pipeline for Colab
edge_tool_dataset_v3_1/       original dataset (read-only)
```

## Prompt modes
| Mode | What's in the system prompt | Role |
|---|---|---|
| A | full JSON schemas (Qwen native tool template) | baseline, ~1.5k tokens |
| B | one-line signatures `name(arg: type, opt?: a|b)` | **ours**, ~10x shorter |
| C | app name only | ours, the adapter carries everything |

## Colab workflow
```
python make_colab_bundle.py      # -> colab_bundle.zip; upload to MyDrive/tool2lora/
```
Then open `notebooks/colab_train.ipynb` in Colab with a GPU runtime and run all cells.

## Local (CPU) smoke test
```
python -m venv .venv && .venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install "transformers>=4.51" peft sentence-transformers safetensors jsonschema accelerate
.venv\Scripts\python -m t2l.train --out runs/smoke --steps 3 --apps_per_batch 2 --q_per_app 2 --eval_every 3 --eval_n 4
```

## On-device runtime and demo

See [EDGE.md](EDGE.md). In short: `edge/` turns a manifest into a GGUF LoRA + GBNF grammar on the CPU and
serves requests through `llama-server`; `python -m demo.server` starts the phone demo (CityRide, a training
app, pre-installed; SnackRun, never seen, installable live). Results: [report/final_report.md](report/final_report.md)
(`python report/final_report.py`).
