# Tool-to-LoRA: final comparison

Test set: `test_800` = 800 requests on **20 apps never seen in training**. Exact match = right tool and exactly the right arguments. `+G` = grammar-constrained decoding built from the app manifest (0 prompt tokens; grammar v2 = any key order + trailing newline, see section 4). Accuracy numbers come from the PyTorch/GPU evaluation; section 5 checks that llama.cpp on a CPU matches it.

## Key findings

1. **No tool info in the prompt (mode C) works on unseen apps**: hypernetwork LoRA + grammar reaches 87–89% exact (E6: 88.0 ± 0.7 over 3 seeds) with ~63 prompt tokens, vs 96.6% for a fine-tuned model that reads ~1,260 tokens of full schemas (20× more prompt).
2. **The grammar does most of the work; the per-app adapter adds little**: with the same grammar v2, one generic LoRA reaches 85.5% and the base model 50.5%. The hypernetwork adds only ~+2 points (87.2, or 88.0 over 3 seeds; equal on lexically hard requests, 84.6 vs 84.6). Under the buggy grammar v1 the gap looked like +7 (79.8 for the generic LoRA).
3. **Without the grammar, mode C fails on parameter names** (~45% of requests invent a name such as `theme` for `art_theme`). The grammar, built from the same manifest at 0 prompt tokens, removes that class.
4. **Hypernetwork architecture barely matters on this benchmark**: all variants (v1, per-tool slices, cross-attention, bigger adapters, Qwen encoder) land within ~2 points; differences are close to seed noise.
5. **Caveat: the benchmark's requests are templated** and mostly contain the tool's own words (a generic LoRA picks the right tool 95% of the time without seeing the manifest). On a natural rewrite of the test set mode C + grammar drops to 44%. Training on natural paraphrases (section 7) lifts it to 62% and the demo sentences from 9/21 to 13/21, but then **a single generic LoRA does as well (60%, 15/21)**: the hypernetwork's advantage on the templated benchmark does not carry over to natural requests.
6. **It runs on a Raspberry Pi 5**: mode B ~3.6 s and mode C ~1.7 s per request vs ~52 s with full schemas in the prompt (32 s just to read it); installing an app takes ~0.5 s of hypernetwork + ~2 s llama-server reload; ~2.2 GB RAM in total. On the laptop CPU: llama.cpp reproduces the PyTorch calls (99% identical with Q8), ~1 s per request on a laptop with Q4 vs ~20 s when the full schemas are in the prompt (11 s of that is just reading the prompt); an app installs in ~0.2 s (hypernetwork) + <1 s (llama-server reload); ~1.3 GB RAM for llama-server.

## 1. All systems (test_800)

| System | What | prompt tokens | exact | **exact +G** | tool acc +G | arg F1 +G | hard exact +G |
|---|---|---|---|---|---|---|---|
| lexical | word-overlap tool picker (no model) | 0 | 0.0 | **—** | 93.5 | — | — |
| zero-shot A | base model, full JSON schemas in prompt | 1257 | 45.6 | **50.2** | 99.5 | 80.9 | 53.8 |
| zero-shot B | base model, one-line signatures | 281 | 52.9 | **48.2** | 99.9 | 81.5 | 40.4 |
| zero-shot C | base model, no tool info | 63 | 0.0 | **50.5** | 94.0 | 74.3 | 38.5 |
| SFT A | one fine-tuned LoRA for all apps, full schemas in prompt | 1257 | 95.5 | **96.6** | 99.8 | 98.2 | 96.2 |
| generic LoRA B | one fine-tuned LoRA for all apps, signatures | 281 | 96.2 | **96.4** | 100.0 | 98.1 | 96.2 |
| generic LoRA C | one fine-tuned LoRA for all apps, no tool info | 63 | 48.9 | **85.5** | 98.8 | 92.1 | 84.6 |
| ours v1, B | hypernetwork LoRA (v1) + signatures | 281 | 98.0 | **98.1** | 100.0 | 99.0 | 98.1 |
| ours E6, B | hypernetwork LoRA (E6 slices) + signatures | 281 | 95.9 | **96.1** | 100.0 | 98.0 | 96.2 |
| ours v1, C | hypernetwork LoRA (v1), no tool info | 63 | 47.4 | **87.2** | 98.6 | 93.2 | 82.7 |
| ours E6, C | hypernetwork LoRA (E6 slices), no tool info | 63 | 50.6 | **87.2** | 99.0 | 93.3 | 84.6 |

*Lexical only picks a tool (no arguments), so its exact match is 0; its tool accuracy is shown.*

## 2. Mode-C experiments (no tool info in the prompt)

| Exp | Change | val exact +G | test exact | **test exact +G** | test tool acc +G | test hard +G |
|---|---|---|---|---|---|---|
| E0 | v1: B+C, 256-d, rank 8 q,v | 90.3 | 47.4 | **87.2** | 98.6 | 82.7 |
| E1 | train mode C only | 90.3 | 48.1 | **87.9** | 98.4 | 84.6 |
| E3 | app vector 1024-d | 89.4 | 49.2 | **87.1** | 98.5 | 84.6 |
| E4a | rank 16 q,k,v,o | 90.3 | 50.5 | **87.2** | 98.6 | 78.8 |
| E4b | rank 16 q,k,v,o + MLP | 92.8 | 52.2 | **86.4** | 99.1 | 76.9 |
| E6 | per-tool LoRA slices (4 + 2/tool) | 91.2 | 50.6 | **87.2** | 99.0 | 84.6 |
| E7 | per-layer cross-attention | 88.4 | 47.6 | **86.4** | 98.5 | 82.7 |
| E12 | Qwen hidden-state encoder | 90.3 | 45.4 | **83.9** | 98.1 | 78.8 |
| E6q | E6 on q,k,v,o | 88.1 | 50.7 | **87.2** | 98.5 | 82.7 |
| E6r8 | E6 with app rank 8 | 91.6 | 50.9 | **88.8** | 98.6 | 78.8 |
| E0r4 | v1 at rank 4 (control for E6) | 92.2 | 46.4 | **87.0** | 98.6 | 86.5 |

**E6 over 3 seeds:** test exact +G = 88.0 ± 0.7 (seeds: 87.2, 88.6, 88.0); without grammar 51.2 ± 1.5. v1 (1 seed): 87.2.

## 3. Why calls fail (test, % of all records)

| System | grammar | parse_fail | invented_tool | wrong_tool | unknown_param | missing_required | wrong_value | missing_optional | extra_optional |
|---|---|---|---|---|---|---|---|---|---|
| ours E6, C | no | 0.8 | 5.1 | 0 | 43.2 | 0.1 | 0.1 | 0 | 0 |
| ours E6, C | yes | 0 | 0 | 1.0 | 0 | 0 | 5.2 | 0.6 | 5.9 |
| ours v1, C | no | 0.1 | 5.2 | 0 | 46.8 | 0.4 | 0.1 | 0 | 0 |
| ours v1, C | yes | 0 | 0 | 1.4 | 0 | 0 | 3.9 | 0.6 | 6.9 |
| ours E6, B | no | 0 | 0 | 0 | 0.4 | 0 | 3.5 | 0.2 | 0 |
| ours E6, B | yes | 0 | 0 | 0 | 0 | 0 | 3.6 | 0.2 | 0 |
| SFT A | no | 0 | 0 | 0.2 | 0.9 | 0.4 | 2.2 | 0.6 | 0.1 |
| SFT A | yes | 0 | 0 | 0.2 | 0 | 0 | 2.1 | 0.6 | 0.4 |
| zero-shot A | no | 10.2 | 0 | 0.5 | 0.1 | 0 | 12.5 | 1.4 | 29.6 |
| zero-shot A | yes | 0 | 0 | 0.5 | 0 | 0 | 12.8 | 1.4 | 35.1 |

## 4. Grammar fix (v1 → v2)

v1 compiled the JSON schema directly: keys had to follow schema order (3.7% of gold calls were unreachable) and the JSON had to end exactly at `}`, which forbade the model's natural closing token `"}}\n"`, so it kept adding optional arguments. v2 (`t2l/gbnf.py`) allows any key order (each key once, required keys enforced) and a trailing newline; all 28,727 gold calls are accepted.

| System | exact +G (v1) | exact +G (v2) | extra_optional v1 → v2 |
|---|---|---|---|
| ours E6, C | 89.0 | 87.2 | 1.6 → 5.9 |
| ours v1, C | 86.9 | 87.2 | 4.5 → 6.9 |
| ours v1, B | 93.0 | 98.1 | 3.2 → — |
| SFT A | 64.4 | 96.6 | 30.1 → 0.4 |
| zero-shot A | 28.6 | 50.2 | 58.0 → 35.1 |
| zero-shot B | 32.4 | 48.2 | 53.8 → 36.9 |

## 5. On-device path (llama.cpp on CPU, 4 threads)

Laptop: Intel i5-1135G7, on battery. Raspberry Pi 5: 8 GB, Cortex-A76 @ 2.4 GHz, desk fan (max 70.8 °C, no throttling during the runs; `results_edge/pi/thermal.log`).

**Parity on the laptop, E6 on qwen3-0.6b-q4_k_m.gguf** (100 test requests, 5 per test app):

| decoding | llama.cpp exact | PyTorch exact (same requests) | same call as PyTorch | median latency |
|---|---|---|---|---|
| grammar | 89.0 | 88.0 | 93.0 | 875 ms |
| no_grammar | 44.0 | 54.0 | 69.0 | 864 ms |

**Parity on the laptop, E6 on qwen3-0.6b-q8_0.gguf** (100 test requests, 5 per test app):

| decoding | llama.cpp exact | PyTorch exact (same requests) | same call as PyTorch | median latency |
|---|---|---|---|---|
| grammar | 89.0 | 88.0 | 99.0 | 1215 ms |
| no_grammar | 54.0 | 54.0 | 96.0 | 1220 ms |

**Parity on the Raspberry Pi 5, E6p on qwen3-0.6b-q4_k_m.gguf** (100 test requests, 5 per test app):

| decoding | llama.cpp exact | PyTorch exact (same requests) | same call as PyTorch | median latency |
|---|---|---|---|---|
| grammar | 72.0 | 74.0 | 87.0 | 1941 ms |
| no_grammar | 35.0 | 47.0 | 51.0 | 1728 ms |

**Latency on the laptop, qwen3-0.6b-q4_k_m.gguf** (484 MB, 4 threads, cold prompts, median over 20 requests):

| System | prompt tokens | prompt (ms) | generate (ms) | tok/s | total (ms) |
|---|---|---|---|---|---|
| A_base | 1242 | 11504 | 9375 | 16.9 | **20763** |
| B_base | 278 | 2499 | 7425 | 21.4 | **10080** |
| B_lora_g | 280 | 1267 | 848 | 37.0 | **2130** |
| C_lora_g | 66 | 310 | 732 | 43.3 | **1034** |
| C_lora | 64 | 266 | 640 | 52.3 | **926** |

*A_base, B_base: the base model usually does not stop after the call and runs to the 160-token limit, so its generate time is an upper bound; its prompt time alone is the fair comparison.*

Install an app: hypernetwork 300 ms + GGUF write 36 ms (adapter 5.7 MB, rank 20–20); llama-server start 1.21 s with 1 adapter. Memory: llama-server 1309 MB, hypernetwork + MiniLM process 736 MB.

**Latency on the laptop, qwen3-0.6b-q8_0.gguf** (805 MB, 4 threads, cold prompts, median over 20 requests):

| System | prompt tokens | prompt (ms) | generate (ms) | tok/s | total (ms) |
|---|---|---|---|---|---|
| A_base | 1242 | 11325 | 8301 | 19.1 | **19596** |
| B_base | 278 | 2299 | 5931 | 26.8 | **8268** |
| B_lora_g | 280 | 1566 | 824 | 37.3 | **2466** |
| C_lora_g | 66 | 325 | 747 | 41.9 | **1084** |
| C_lora | 64 | 351 | 706 | 45.4 | **1054** |

*A_base, B_base: the base model usually does not stop after the call and runs to the 160-token limit, so its generate time is an upper bound; its prompt time alone is the fair comparison.*

Install an app: hypernetwork 263 ms + GGUF write 26 ms (adapter 5.7 MB, rank 20–20); llama-server start 0.73 s with 1 adapter. Memory: llama-server 1053 MB, hypernetwork + MiniLM process 723 MB.

**Latency on the Raspberry Pi 5, qwen3-0.6b-q4_k_m.gguf** (484 MB, 4 threads, cold prompts, median over 20 requests):

| System | prompt tokens | prompt (ms) | generate (ms) | tok/s | total (ms) |
|---|---|---|---|---|---|
| A_base | 1242 | 32434 | 19256 | 8.3 | **51693** |
| B_base | 278 | 6617 | 11241 | 14.1 | **17767** |
| B_lora_g | 280 | 2065 | 1514 | 20.5 | **3649** |
| C_lora_g | 66 | 476 | 1242 | 25.8 | **1688** |
| C_lora | 64 | 444 | 1247 | 26.7 | **1694** |

*A_base, B_base: the base model usually does not stop after the call and runs to the 160-token limit, so its generate time is an upper bound; its prompt time alone is the fair comparison.*

Install an app: hypernetwork 388 ms + GGUF write 80 ms (adapter 5.7 MB, rank 20–20); llama-server start 1.94 s with 1 adapter. Memory: llama-server 1467 MB, hypernetwork + MiniLM process 782 MB.

## 6. Natural demo sentences (CityRide = training app, SnackRun = never seen)

21 hand-written, natural requests (`demo/script.jsonl`), run through llama.cpp. Pass = right tool and every expected argument right.

| System | pass +G | pass, no grammar |
|---|---|---|
| ours E6, C | 9/21 | 2/21 |
| ours E6, B | 15/21 | 14/21 |
| ours E6p (+paraphrases), C | 13/21 | 5/21 |
| ours E6p (+paraphrases), B | 17/21 | 15/21 |
| generic LoRA (+paraphrases), C | 15/21 | 6/21 |
| ours E6p, B — on the Raspberry Pi (Q4) | 17/21 | 15/21 |
| ours E6p, C — on the Raspberry Pi (Q4) | 12/21 | 5/21 |
| zero-shot A | 3/21 | 1/21 |
| zero-shot B | 4/21 | 0/21 |

The gap to the test set comes from phrasing: training requests are templated ("Schedule a ride pickup picking up at X to Y starting at ..."), demo requests are not.

## 7. Natural phrasing (paraphrase training)

`test_800_nat`: each test request rewritten the way a person would say it by Qwen3-8B (`modal_run/paraphrase_app.py`, `t2l/paraphrase.py`); a rewrite is kept only if every argument value can still be read from it and no new numbers appear, so the gold call stays valid. 698 of 800 requests kept; only 2.6% still contain the tool name. Training rewrites come from a different model (Qwen2.5-7B): 32,573 rewrites of 17,054 training requests. `+para` runs train on the original requests plus these rewrites and select on original + natural validation requests (1 seed each).

| System | test_800 exact +G | **test_800_nat exact +G** | nat tool acc +G | nat exact, no grammar |
|---|---|---|---|---|
| zero-shot A | 50.2 | **39.4** | 97.9 | — |
| zero-shot B | 48.2 | **38.8** | 97.1 | — |
| SFT A | 96.6 | **79.1** | 95.8 | — |
| ours v1, B | 98.1 | **73.2** | 95.6 | — |
| ours E6, B | 96.1 | **65.9** | 92.4 | — |
| ours E6p, B | 91.1 | **86.8** | 97.7 | — |
| generic LoRA (+para), B | 89.0 | **85.8** | 97.6 | — |
| generic LoRA, C | 85.5 | **46.7** | 73.6 | — |
| ours E6, C | 87.2 | **44.0** | 73.5 | 4.9 |
| generic LoRA (+para), C | 80.8 | **60.0** | 76.2 | 11.9 |
| ours E6p, C | 81.0 | **62.0** | 77.5 | 12.8 |

Paraphrase training fixes most of the phrasing gap in mode B (66 → 87) and part of it in mode C (44 → 62), at a cost of ~6 points on the templated test set. With the same data, a single generic LoRA matches the hypernetwork in mode C (60 vs 62, within seed noise): on natural requests the remaining errors are mostly wrong tools (tool accuracy ~77%), and the grammar, which lists the app's tool names, carries most of the per-app information.

