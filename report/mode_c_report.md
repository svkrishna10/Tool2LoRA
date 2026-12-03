# Mode C experiments

Mode C = no tool information in the prompt; only the hypernetwork-generated LoRA. `+G` = grammar-constrained decoding from the manifest (0 prompt tokens). val = val_320 (10 unseen validation apps, used for selection); test = test_800 (20 unseen test apps).

## Exact match (%)

| Exp | Change | val | val +G | **test** | **test +G** | test tool acc | test arg F1 | test hard EM |
|---|---|---|---|---|---|---|---|---|
| E0 | v1 (B+C mixed, 256-d, rank 8 q,v) | 53.4 | 85.0 | **47.4** | **80.5** | 94.6 | 64.8 | 50.0 |
| E1 | train on mode C only | 54.7 | 83.8 | **48.1** | **78.9** | 95.2 | 65.2 | 55.8 |
| E3 | app vector 1024 | 55.9 | 77.2 | **49.2** | **68.4** | 95.0 | 67.5 | 57.7 |
| E4a | rank 16, q,k,v,o | 53.4 | 86.9 | **50.5** | **82.5** | 95.5 | 67.6 | 59.6 |
| E4b | rank 16, q,k,v,o + MLP up/down | 55.3 | 82.5 | **52.2** | **74.8** | 96.0 | 70.9 | 63.5 |
| E6 | per-tool LoRA slices | 55.0 | 87.2 | **50.6** | **89.0** | 94.1 | 67.1 | 61.5 |
| E7 | per-layer cross-attention | 54.7 | 78.1 | **47.6** | **74.4** | 94.2 | 64.5 | 57.7 |
| E12 | Qwen hidden-state encoder | 54.1 | 81.9 | **45.4** | **79.1** | 94.6 | 63.8 | 51.9 |

## Why calls fail (test, % of all records, primary bucket)

| Exp | grammar | parse_fail | invented_tool | wrong_tool | unknown_param | missing_required | wrong_value | missing_optional | extra_optional |
|---|---|---|---|---|---|---|---|---|---|
| E0 | no | 0.1 | 5.2 | 0 | 46.8 | 0.4 | 0.1 | 0 | 0 |
| E0 | yes | 3.2 | 0 | 1.4 | 0 | 0 | 6.4 | 4.0 | 4.5 |
| E1 | no | 0 | 4.8 | 0 | 46.1 | 0 | 0.8 | 0.2 | 0 |
| E1 | yes | 5.5 | 0 | 1.6 | 0 | 0 | 4.2 | 3.9 | 5.9 |
| E3 | no | 0 | 5.0 | 0 | 45.4 | 0.2 | 0.1 | 0 | 0 |
| E3 | yes | 0.4 | 0 | 1.5 | 0 | 0 | 9.6 | 4.5 | 15.6 |
| E4a | no | 0 | 4.5 | 0 | 43.9 | 0.4 | 0.6 | 0.1 | 0 |
| E4a | yes | 3.6 | 0 | 1.4 | 0 | 0 | 6.6 | 5.1 | 0.8 |
| E4b | no | 0 | 4.0 | 0 | 43.1 | 0.2 | 0.2 | 0.1 | 0 |
| E4b | yes | 0.2 | 0 | 0.9 | 0 | 0 | 11.1 | 3.5 | 9.5 |
| E6 | no | 0.8 | 5.1 | 0 | 43.2 | 0.1 | 0.1 | 0 | 0 |
| E6 | yes | 0 | 0 | 1.0 | 0 | 0 | 4.0 | 4.4 | 1.6 |
| E7 | no | 0 | 5.8 | 0 | 46.0 | 0.4 | 0.1 | 0.1 | 0 |
| E7 | yes | 0 | 0 | 1.5 | 0 | 0 | 4.5 | 4.5 | 15.1 |
| E12 | no | 0 | 5.4 | 0 | 48.4 | 0.5 | 0.1 | 0.2 | 0 |
| E12 | yes | 0 | 0 | 1.9 | 0 | 0 | 5.0 | 4.6 | 9.4 |
