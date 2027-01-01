<p align="center"><img src="../media/models/qwen.svg" width="56" height="56" alt="Qwen4-35B-A3B"></p>
<h1 align="center">Qwen4-35B-A3B</h1>
<p align="center"><b>UD-IQ4_XS</b> &nbsp; · &nbsp; DFlash-2 &nbsp; · &nbsp; INT8 KV &nbsp; · &nbsp; 512K</p>
<p align="center"><a href="../../README.md#models">← All models</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#setup">Setup</a> · <a href="#ampere">Ampere</a> · <a href="../gagarin/model-runs.md">Method</a> · <a href="qwen4-35b-a3b.ru.md">Русский</a></p>

## Benchmarks

Two runs averaged **2,421 tokens/s on input** and **277.9 tokens/s on output**. The 512K configuration kept 7,779 of 10,240 experts in VRAM on the first run and 7,963 on the second. The remaining experts were in system memory.

![512K — prefill 2,421, generation 277.9 tok/s](../media/benchmarks/qwen4.svg)

One RTX 3090 24 GB, Ryzen 5 3600, 32 GB RAM, Ubuntu 26.04, CUDA 13.4. Two runs of `common-3` with a fresh server and one warmup each. High reasoning, temperature 0.6, seed 42. Every measured request reported zero cached tokens.

| Window | Request | Input | Output¹ | Prefill, tok/s | Decode, tok/s | Passed |
|---|---|---:|---:|---:|---:|---:|
| 512K | Scheduler `algo03` | 764 | 1,144 / 1,264 | 1,745 | 255.6 | 2/2 |
| 512K | Record diff `algo08` | 688 | 2,663 / 1,624 | 1,911 | 294.3 | 2/2 |
| 512K | LongBench v2 `a07` | 27,726 | 98 / 927 | 2,464 | 270.3 | 2/2 |
| **512K** | **All three** | **29,178** | **3,905 / 3,815** | **2,421** | **277.9** | **6/6** |

¹ Token counts are per run and include reasoning. When lengths differ, the two values follow run order. Rates use total tokens divided by total phase time across both runs. Six checks cover three distinct requests.

[Per-request CSV](../gagarin/qwen4-rtx3090.csv) · [Timing and scoring](../gagarin/model-runs.md)

### Long reasoning and Python

Eight programming problems with `high` reasoning and no separate output cap. The two algorithm tasks reuse run 2 above. Truncated answers count as failures. The output includes reasoning.

| Window | Passed | Output tokens | Reasoning¹ | Prefill, tok/s | Decode, tok/s | Total time, s |
|---|---:|---:|---:|---:|---:|---:|
| 512K | 8/8 | 55,482 | 44,925 | 1,701 | 276.6 | 204.7 |

¹ Token counts from the server’s usage field.

<details><summary>Individual problems and answer lengths</summary>

| Window | Task | Input | Output | Reasoning¹ | Decode, tok/s | Result |
|---|---|---:|---:|---:|---:|---|
| 512K | `algo03` | 764 | 1,264 | 696 | 259.6 | Pass |
| 512K | `algo08` | 688 | 1,624 | 958 | 314.7 | Pass |
| 512K | `parse03` | 982 | 13,894 | 11,709 | 289.6 | Pass |
| 512K | `parse08` | 1,007 | 7,412 | 5,958 | 268.8 | Pass |
| 512K | `biz03` | 647 | 4,837 | 3,329 | 281.1 | Pass |
| 512K | `biz08` | 847 | 13,036 | 11,533 | 277.8 | Pass |
| 512K | `web03` | 762 | 7,739 | 6,377 | 267.3 | Pass |
| 512K | `web08` | 997 | 5,676 | 4,365 | 259.2 | Pass |

See [the eight tasks](../gagarin/test-suites.md#python) and the CSV for input timings.

</details>

### Long inputs

The LongBench v2 dialogue `d01` tests comprehension. A failing grade includes a wrong answer or an answer outside the [accepted format](../gagarin/test-suites.md#longbench-v2). The separate synthetic check asks for one archive key placed halfway through a list of numbered records. Finding one key says little about reasoning over a full document.

| Window | Test | Input | Output | Prefill, tok/s | Decode, tok/s | Answer |
|---|---|---:|---:|---:|---:|---|
| 512K | d01 | 121,982 | 8,051 | 2,297 | 252.7 | Fail |
| 512K | Archive key | 522,267 | 25 | 2,190 | 143.0 | Correct |

## Ampere

**Ampere profile update.** The table in this section predates `STRATA_KV_PREFETCH=1`. The engine now stages the next layer’s KV on a separate CUDA stream. With 522,267 input tokens, prefill rose from 3,664 to 4,354 tokens/s (**+18.8%**). Across two pairs in A/B and B/A order, prefill took 142.73 and 142.32 s with the feature off and 119.99 and 119.93 s with it on. All four requests returned the key. A separate `extended-10` run matched all ten message hashes including reasoning. Both settings passed all eight Python problems and failed `d01`. [Per-request measurements](../gagarin/qwen4-kv-prefetch.csv).

The optional [512K profile](../gagarin/qwen4-ud-iq4-xs-512k-ampere.json) uses the same UD-IQ4_XS files, DFlash-2 and Gagarin HTTP server. The [build script](../../tools/qwen4/build-ampere.sh) compiles the MIT-licensed [Qwen4 backend](https://github.com/Niko1221/Strata/tree/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/engine) for SM86 in a separate directory and applies [Gagarin’s prefill change](../../tools/qwen4/short-prefill.patch). Cold, single-client prompts up to 1,024 tokens use blocks of at most 512. Longer prompts use up to 4,096. Keeping 131,072 KV positions on the GPU and 5.16 GiB of pinned system RAM for the full cache let all 10,240 experts fit in VRAM on our 3090.

| Workload | Passed | Total input | Total output | Prefill, tok/s | Decode, tok/s | Time, s |
|---|---:|---:|---:|---:|---:|---:|
| Two runs of `common-3` | 6/6 | 58,356 | 11,894 | 6,044 | 349.7 | 43.74 |
| Eight Python problems | 8/8 | 6,694 | 56,856 | 1,900 | 311.6 | 186.08 |
| LongBench v2 `d01` | 0/1 | 121,982 | 13,319 | 5,335 | 268.4 | 72.62 |
| Archive key | 1/1 | 522,267 | 25 | 3,671 | 157.9 | 142.76 |

The Python answers included 45,583 reasoning tokens. Keeping the original short blocks restored the test for `biz08`, which failed with fixed 4,096-row prefill. The archive answer is too short to estimate sustained generation speed. The setup and tables above share the same [protocol](../gagarin/model-runs.md). The Python row includes both coding tasks from the second run. [Per-request CSV](../gagarin/qwen4-ampere-rtx3090.csv).

Prepare the UD-IQ4_XS weights below first. Stop the server, activate the project virtual environment and use Ninja with CUDA 13.4. The bundled engine stays available through the original profile.

```bash
bash tools/qwen4/build-ampere.sh
./gagarin qwen4 --profile ampere --port 8081
```

## Setup

Complete the [shared installation](../../README.md#install) first. Run the following commands from the repository root with the virtual environment active.

[ISTA-DASLab · GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth · Dynamic](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Weight sources](../../QWEN.md#weight-sources) · [IQ3_S · 32K](../gagarin/qwen4.json)

### UD-IQ4_XS · 512K (measured)

Use both shards from the pinned [Unsloth revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS) and [RadixArk DFlash-2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Allow about 33 GB for downloads and another 21 GB for the prepared files. The [512K profile](../gagarin/qwen4-ud-iq4-xs-512k.json) keeps these files separate from the IQ3_S trunk and pack.

```bash
cmake -S engine -B build/qwen4 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64
cmake --build build/qwen4 --target strata -j3

hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --local-dir models/qwen4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision e2d573467f835d61d460885e34eb2b0fdd52f187 \
  model.safetensors config.json --local-dir models/qwen4/dflash2

python terminal/tools/dflash2_pack.py models/qwen4/dflash2/model.safetensors \
  models/qwen4/dflash2/config.json models/qwen4/dflash2-q4_0-sel4.pack \
  --q4_0 --q4_0-selector
python terminal/tools/qwen4_split_gguf.py \
  --gguf models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out models/qwen4/UD-IQ4_XS/trunk40.gguf
python terminal/tools/iq_pack.py --gguf models/qwen4/UD-IQ4_XS/trunk40.gguf \
  --out models/qwen4/UD-IQ4_XS/pack --compat-bf16
./gagarin qwen4 --profile builtin --port 8081
```

This build can print a 262,144-token RoPE warning. The [fallback value](../../engine/include/strata/kernels/rope_scaling.hpp) differs from the 1,048,576 positions in the source and prepared GGUF metadata and the [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B). The test used the default rotary settings.

<details><summary><b>Alternative setup · GSQ-RCO IQ3_S · 32K</b></summary>

Download IQ3_S from ISTA-DASLab, the IQ4_NL table from Unsloth and [DFlash-2 from RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). The second Unsloth shard contains only the n-gram table. The expert profile ships with Gagarin. Allow 28.9 GB for downloads and another 18 GB for the prepared model.

```bash
cmake -S engine -B build/qwen4 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64
cmake --build build/qwen4 --target strata -j3

hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --revision 57c1c9fe6aeb68330d48cbe970f17e514896ba88 \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --local-dir models/qwen4
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --local-dir models/qwen4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision e2d573467f835d61d460885e34eb2b0fdd52f187 \
  model.safetensors config.json --local-dir models/qwen4/dflash2

python terminal/tools/dflash2_pack.py models/qwen4/dflash2/model.safetensors \
  models/qwen4/dflash2/config.json models/qwen4/dflash2-q4_0-sel4.pack \
  --q4_0 --q4_0-selector
python terminal/tools/qwen4_split_gguf.py \
  --gguf models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --out models/qwen4/trunk40.gguf
python terminal/tools/iq_pack.py --gguf models/qwen4/trunk40.gguf \
  --out models/qwen4/pack --compat-bf16
./gagarin qwen4 --config docs/gagarin/qwen4.json --port 8081
```

To reuse an existing installation, point `--config` at a local profile. Keep the matching trunk and pack together. The default profile is `~/.config/gagarin/qwen4.json`.

</details>

## Repeat the benchmark

In another terminal, with the [local test data](../gagarin/test-suites.md) prepared, run

```bash
source .venv/bin/activate
python tools/bench/gagarin_cases.py common-3 --model qwen4 --port 8081 --run build/results/qwen4-A1
python tools/bench/gagarin_cases.py common-3 --grade build/results/qwen4-A1
```

For the published warmup, second run and longer inputs, see the [measurement steps](../gagarin/model-runs.md).

[← All models](../../README.md#models) · [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.md) · [Mistral 5 NemoChonk Nano](mistral-5-nano-95b.md)
