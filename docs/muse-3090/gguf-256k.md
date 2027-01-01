# Muse Glimmer 1.5 30B at 256K on one RTX 3090

**IQ3_S is the practical starting point on this card.** On 19 long dialogue questions it tied Q6_K and Q8_0 and left more memory for the desktop. Larger GGUF files can run with part of their feed-forward weights in system RAM. This experimental CUDA path trades PCIe bandwidth for capacity.

## Try a larger GGUF

Build the [standalone CUDA runner](guide.md#linux) with `./muse.sh setup`. Keep the model directory for its tokenizer. Use a compatible 52-layer Muse target and the Q4_K DFlash-2 draft. Set `TARGET` and `DRAFT` to local file paths.

```bash
./muse.sh serve 256k --gguf "$TARGET" --draft-gguf "$DRAFT" \
  --kv-type int8 --reasoning-effort high --temperature 1 --max-tokens 0 \
  --draft-pair-scale 0.5 --fast-tree-attention --adaptive-prefill \
  --host-ffn-layers 5 --ffn-cache-until 131072 --bounded-prefix
```

This example uses five staged layers for extra headroom on UD-Q5_K_XL. If the weights already fit, omit the last line. Allow for pinned RAM, the input embedding table, the desktop and any vision workloads. Check free memory throughout a request. Very small margins can cause failures when another app uses the GPU.

* `--host-ffn-layers N` stages the original GGUF weights of N feed-forward layers through two GPU buffers. The GPU still computes the projections. The other weights retain their original formats. The input embedding table can be BF16, Q4_K, Q6_K or Q8_0.
* `--ffn-cache-until N` uses spare global KV space for staged tiles while the active sequence is short enough. As the model approaches N positions, the runner moves the live prefix, expands the KV layout and recaptures the decode graph. The configured window stays available. A subsequent shorter request can switch back. Transfers increase after expansion.
* `--bounded-prefix` keeps sparse checkpoints with extra recovery points for recent edits at up to 256K. A deep edit can require reprocessing part of the prompt. Always send the full conversation.
* With staged weights, `--overlap-ffn` moves gate and up projections on a second stream. `--mapped-draft-tables` puts DFlash-2 selector codebooks in pinned RAM and sizes the upload buffers to the actual weights. See [runner options](../../engine/src/glimmer15/runner/README.md#native-mixed-gguf-optional).

All five options default to off. They require a single CUDA GPU, a GGUF target and draft, INT8 KV and no automatic VRAM budget. Tested on Linux with an RTX 3090, 24 GiB VRAM and 32 GiB system RAM. Windows via WSL2 was not tested. These options do not apply to the Metal launcher.

## Five quantizations

December 27–28, 2026. All runs used the local niksan/Strata CUDA runner. The control added GGUF embedding conversion and weight staging to a6e7cc9f1. This was an internal comparison of two builds of the fork. The separate [512K coding results](benchmarks.md#40-coding-tasks) compare against upstream.

| Control target | FFN layers in RAM | Correct | Prefill, tok/s | Decode, tok/s |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ3_S | 0 | 16/19 | 1,914.8 | 161.0 |
| UD-Q5_K_L | 0 | 15/19 | 1,478.1 | 122.9 |
| UD-Q5_K_XL | 5 | 15/19 | 1,047.0 | 26.1 |
| Q6_K | 9 | 16/19 | 871.6 | 16.3 |
| Q8_0 | 22 | 16/19 | 520.7 | 5.8 |

IQ3_S, Q6_K and Q8_0 missed the same three questions. One answer changes the score by 5.3 percentage points. This small, single-seed sample cannot establish quality equivalence or predict performance on a coding agent.

## Paired reruns

The experiment used `--bounded-prefix` for all targets and `--ffn-cache-until 131072` for staged targets. Q6_K and Q8_0 also used overlapping transfers and mapped draft tables. The final reruns included the fix for masked attention reading stale scaling factors. The public CLI names were added after the measurements.

| Target | Questions | Staged layers, before → after | Prefill, tok/s | Decode, tok/s |
|---|---:|---:|---:|---:|
| IQ3_S | 19 | 0 → 0 | 1,914.8 → 1,937.0 | 161.0 → 159.3 |
| UD-Q5_K_L | 19 | 0 → 0 | 1,478.1 → 1,469.3 | 122.9 → 119.1 |
| UD-Q5_K_XL | 19 | 3 → 3 | 1,221.1 → 1,445.4 | 38.1 → 109.9 |
| Q6_K | 1 | 9 → 8 | 847.1 → 1,278.1 | 14.4 → 25.0 |
| Q8_0 | 1 | 22 → 21 | 520.5 → 654.6 | 6.4 → 7.3 |

The UD-Q5_K_XL control was repeated with three staged layers to isolate the effect of the new layout at equal placement. Only 25 MiB of free GPU memory remained at one point in the optimized run. Its longest sequence used 125,193 positions including generated tokens. These speeds apply below the layout switch. Q6_K and Q8_0 used a single 114,668-token input and changed the number of staged layers, so those results are preliminary. Desktop load varied across runs.

All 59 pairs matched on the complete generated token ID sequences, including reasoning, totaling 180,958 tokens per side. In a separate synthetic test at 261,763 input tokens, the optimized XL runner reused 261,759 positions and produced the same 88 tokens as a cold run.

## Method and files

* [LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2), all 19 Dialogue history QA questions, [authors' zero-shot template and answer parser](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e). One full history per question, 114,477–118,341 input tokens. This subset uses local sampling settings and is separate from the leaderboard.
* [IQ3_S and Q4_K draft](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1), [both Q5 variants and Q8_0](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a), [Q6_K](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/tree/1afcb99ff4ce4c5071354418836ea2819b5e2911).
* One slot, 262,144 positions, INT8 KV, high, temperature 1, top-p 0.95, top-k 64, seed 42, remaining context for generation. The same DFlash-2 draft, pair scale 0.5, fast tree attention and adaptive prefill on both sides. No prefix reuse between questions.
* Divide total input tokens by total prefill seconds. For decode, divide total generated tokens excluding the first token of each response by total decode seconds. [95 control measurements](gguf-256k.csv) · [59 paired comparisons](gguf-256k-pairs.csv). The CSV files contain counters and question IDs only.

## Check the memory transition

The optional GPU regression uses a small 8,192-position switch inside a 256K allocation to exercise both layouts, a transition during generation and cached continuation. Run this with the server stopped.

```bash
G=engine/src/glimmer15
"$G/.venv/bin/python" "$G/tests/check_ffn_cache.py" \
  --runner "$G/build/glimmer_runner" --model-dir "${MODEL_DIR:-models/glimmer}" \
  --gguf "$TARGET" --draft-gguf "$DRAFT" --host-ffn-layers 5 \
  --overlap-ffn --mapped-draft-tables
```
