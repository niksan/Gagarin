<p align="center"><img src="../media/models/mistral.svg" width="56" height="56" alt="Mistral 5 NemoChonk Nano"></p>
<h1 align="center">Mistral 5 NemoChonk Nano</h1>
<p align="center"><b>GSQ-RCO IQ2_XXS</b> &nbsp; · &nbsp; DMTP-5 &nbsp; · &nbsp; BF16 KV &nbsp; · &nbsp; 256K / 512K</p>
<p align="center"><a href="../../README.md#models">← All models</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#setup">Setup</a> · <a href="../gagarin/model-runs.md">Method</a> · <a href="mistral-5-nano-95b.ru.md">Русский</a></p>

## Benchmarks

**256K or 512K?** On the same three requests, generation averaged 173.6 tokens/s at 256K and 163.1 at 512K. At 256K the KV cache grows in VRAM. At 512K the server moved most of it to system RAM and kept 16,384 positions on the GPU.

![256K — prefill 3,878, generation 173.6 tok/s · 512K — prefill 3,656, generation 163.1 tok/s](../media/benchmarks/nemochonk.svg)

One RTX 3090 24 GB, Ryzen 5 3600, 32 GB RAM, Ubuntu 26.04, CUDA 13.4. Two runs of `common-3` with a fresh server and one warmup each. High reasoning, temperature 1.0, seed 42. Every measured request reported zero cached tokens.

| Window | Request | Input | Output¹ | Prefill, tok/s | Decode, tok/s | Passed |
|---|---|---:|---:|---:|---:|---:|
| 256K | Scheduler `algo03` | 720 | 2,684 | 2,128 | 171.8 | 2/2 |
| 256K | Record diff `algo08` | 665 | 3,186 | 2,420 | 177.9 | 2/2 |
| 256K | LongBench v2 `a07` | 23,265 | 266 | 4,051 | 146.6 | 2/2 |
| **256K** | **All three** | **24,650** | **6,136** | **3,878** | **173.6** | **6/6** |
| 512K | Scheduler `algo03` | 720 | 2,684 | 1,949 | 163.5 | 2/2 |
| 512K | Record diff `algo08` | 665 | 3,186 | 2,081 | 167.5 | 2/2 |
| 512K | LongBench v2 `a07` | 23,265 | 266 | 3,843 | 122.0 | 2/2 |
| **512K** | **All three** | **24,650** | **6,136** | **3,656** | **163.1** | **6/6** |

¹ Token counts are per run and include reasoning. When lengths differ, the two values follow run order. Rates use total tokens divided by total phase time across both runs. Six checks cover three distinct requests.

[Per-request CSV](../gagarin/nemochonk-rtx3090.csv) · [Timing and scoring](../gagarin/model-runs.md)

### Long reasoning and Python

Eight programming problems with `high` reasoning and no separate output cap. The two algorithm tasks reuse run 2 above. Truncated answers count as failures. The output includes reasoning.

| Window | Passed | Output tokens | Reasoning¹ | Prefill, tok/s | Decode, tok/s | Total time, s |
|---|---:|---:|---:|---:|---:|---:|
| 256K | 8/8 | 72,133 | 66,157 | 2,499 | 172.4 | 421.4 |
| 512K | 8/8 | 70,424 | 64,381 | 1,979 | 158.6 | 447.8 |

For eight Python tasks, 256K finished in 7 min 1 s and 512K in 7 min 28 s. Both passed all eight. The answers differed in length.

¹ Token counts from the server’s usage field.

<details><summary>Individual problems and answer lengths</summary>

| Window | Task | Input | Output | Reasoning¹ | Decode, tok/s | Result |
|---|---|---:|---:|---:|---:|---|
| 256K | `algo03` | 720 | 2,684 | 2,338 | 169.2 | Pass |
| 256K | `algo08` | 665 | 3,186 | 2,721 | 180.8 | Pass |
| 256K | `parse03` | 944 | 10,187 | 8,949 | 174.6 | Pass |
| 256K | `parse08` | 978 | 16,701 | 15,697 | 168.8 | Pass |
| 256K | `biz03` | 604 | 5,765 | 5,171 | 175.4 | Pass |
| 256K | `biz08` | 751 | 15,257 | 14,197 | 170.8 | Pass |
| 256K | `web03` | 756 | 4,935 | 4,562 | 179.8 | Pass |
| 256K | `web08` | 972 | 13,418 | 12,522 | 171.9 | Pass |
| 512K | `algo03` | 720 | 2,684 | 2,338 | 161.7 | Pass |
| 512K | `algo08` | 665 | 3,186 | 2,721 | 167.7 | Pass |
| 512K | `parse03` | 944 | 10,187 | 8,949 | 157.6 | Pass |
| 512K | `parse08` | 978 | 16,843 | 15,854 | 155.5 | Pass |
| 512K | `biz03` | 604 | 5,765 | 5,171 | 160.0 | Pass |
| 512K | `biz08` | 751 | 13,406 | 12,264 | 154.6 | Pass |
| 512K | `web03` | 756 | 4,935 | 4,562 | 167.8 | Pass |
| 512K | `web08` | 972 | 13,418 | 12,522 | 160.7 | Pass |

See [the eight tasks](../gagarin/test-suites.md#python) and the CSV for input timings.

</details>

### Long inputs

The LongBench v2 dialogue `d01` tests comprehension. A failing grade includes a wrong answer or an answer outside the [accepted format](../gagarin/test-suites.md#longbench-v2). The separate synthetic check asks for one archive key placed halfway through a list of numbered records. Finding one key says little about reasoning over a full document.

| Window | Test | Input | Output | Prefill, tok/s | Decode, tok/s | Answer |
|---|---|---:|---:|---:|---:|---|
| 256K | d01 | 119,619 | 3,503 | 3,970 | 152.4 | Fail |
| 512K | d01 | 119,619 | 3,503 | 3,476 | 115.7 | Fail |
| 256K | Archive key | 260,111 | 62 | 3,289 | 71.6 | Correct |
| 512K | Archive key | 522,261 | 91 | 2,780 | 55.8 | Correct |

## Setup

Complete the [shared installation](../../README.md#install) first. Run the following commands from the repository root with the virtual environment active.

[Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [ISTA-DASLab · IQ2_XXS](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Strata · DMTP-5](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata)

Experimental 95B-A7B text profile for a single 24 GB card. Install CMake 3.24+, Ninja and CUDA. The build script keeps [NCX and its matching Strata server](https://github.com/Niko1221/Strata/tree/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/engine/src/nemochonk) in an isolated directory. The model, draft and tokenizer take about 27.3 GiB. With 24 GiB VRAM, some experts stay in system RAM.

```bash
bash tools/nemo/build.sh
hf download ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF \
  --revision e91443894077fb5c48c426c242fe05e277bf9137 \
  NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf LICENSE.md --local-dir models/nemo
hf download strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata \
  --revision d3b310494081437ae27c6617e733d733ce43a098 \
  NemoChonk-Nano-95B-A7B-DMTP5.strata tokenizer/chat_template.jinja \
  tokenizer/tekken.json tokenizer/tokenizer.json tokenizer/params.json \
  tokenizer/config.json tokenizer/generation_config.json \
  tokenizer/preprocessor_config.json tokenizer/tokenizer_config.json --local-dir models/nemo
python tools/nemo/prepare.py --model-dir models/nemo --ctx 262144
./gagarin nemo --port 8082
```

This profile reserves 10 GiB of system RAM for the expert cache. To use 14 GiB, add `--ram-gib 14` to the preparation command.

To reuse an existing download, skip both `hf download` commands and pass its root to `--model-dir` during preparation. The script checks SHA-256 and saves the profile to `build/nemo/runner.json`. To supply your own profile, use `./gagarin nemo --config /path/to/profile.json`.

### Switch to 512K

Stop the server and reuse the same files. The preparation step rewrites `build/nemo/runner.json`. Omitting `--ctx` restores the 32K default.

```bash
python tools/nemo/prepare.py --model-dir models/nemo --ctx 524288
./gagarin nemo --port 8082
```

### 512K with on-demand KV allocation

With `--kv-grow`, NCX allocates GPU pages for KV as the context grows. The profile is saved separately from `runner.json`. Use the same downloaded weights.

```bash
python tools/nemo/prepare.py --model-dir models/nemo --ctx 524288 --kv-grow
./gagarin nemo --config build/nemo/runner-512k-grow.json --port 8082
```

| Workload | Passed | Total input | Total output | Prefill, tok/s | Decode, tok/s | Time, s |
|---|---:|---:|---:|---:|---:|---:|
| Two runs of `common-3` | 6/6 | 49,300 | 12,272 | 3,941 | 179.5 | 81.58 |
| Eight Python problems | 8/8 | 6,390 | 72,834 | 2,387 | 171.3 | 428.75 |
| LongBench v2 `d01` | 0/1 | 119,619 | 3,503 | 3,869 | 153.0 | 54.58 |
| Archive key | 1/1 | 522,261 | 91 | 2,888 | 54.4 | 183.30 |

The eight Python tasks finished 19 seconds sooner than with the standard 512K profile. At 522,261 input tokens, the number of expert slots in VRAM fell from 10,504 to 7,679. Prefill improved while generation on the short archive answer fell from 55.8 to 54.4 tokens/s. The 256K profile already allocates KV on demand. [Method](../gagarin/model-runs.md) · [CSV](../gagarin/nemochonk-elastic-rtx3090.csv)

## Repeat the benchmark

In another terminal, with the [local test data](../gagarin/test-suites.md) prepared, run

```bash
source .venv/bin/activate
python tools/bench/gagarin_cases.py common-3 --model nemo --port 8082 --run build/results/nemo-256k-A1
python tools/bench/gagarin_cases.py common-3 --grade build/results/nemo-256k-A1
```

For the 512K run, use `build/results/nemo-512k-A1` in both commands.

For the published warmup, second run and longer inputs, see the [measurement steps](../gagarin/model-runs.md).

[← All models](../../README.md#models) · [Qwen4-35B-A3B](qwen4-35b-a3b.md) · [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.md)
