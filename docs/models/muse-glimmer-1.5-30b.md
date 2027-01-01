<p align="center"><img src="../media/models/meta.svg" width="56" height="56" alt="Muse Glimmer 1.5 30B"></p>
<h1 align="center">Muse Glimmer 1.5 30B</h1>
<p align="center"><b>GSQ-RCO IQ3_S</b> &nbsp; · &nbsp; DFlash-2 &nbsp; · &nbsp; INT8 KV &nbsp; · &nbsp; 512K</p>
<p align="center"><a href="../../README.md#models">← All models</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#setup">Setup</a> · <a href="../gagarin/model-runs.md">Method</a> · <a href="muse-glimmer-1.5-30b.ru.md">Русский</a></p>

## Benchmarks

Two runs averaged **2,232 tokens/s on input** and **191.7 tokens/s on output**. The 512K window uses the INT8 KV cache. The three requests cover two Python problems and one question about a long agent history.

![512K — prefill 2,232, generation 191.7 tok/s](../media/benchmarks/muse-glimmer.svg)

One RTX 3090 24 GB, Ryzen 5 3600, 32 GB RAM, Ubuntu 26.04, CUDA 13.4. Two runs of `common-3` with a fresh server and one warmup each. High reasoning, temperature 1.0, seed 42. Every measured request reported zero cached tokens.

| Window | Request | Input | Output¹ | Prefill, tok/s | Decode, tok/s | Passed |
|---|---|---:|---:|---:|---:|---:|
| 512K | Scheduler `algo03` | 816 | 1,741 | 2,096 | 280.6 | 2/2 |
| 512K | Record diff `algo08` | 771 | 27,640 | 2,148 | 184.5 | 2/2 |
| 512K | LongBench v2 `a07` | 23,371 | 1,884 | 2,240 | 268.1 | 2/2 |
| **512K** | **All three** | **24,958** | **31,265** | **2,232** | **191.7** | **6/6** |

¹ Token counts are per run and include reasoning. When lengths differ, the two values follow run order. Rates use total tokens divided by total phase time across both runs. Six checks cover three distinct requests.

[Per-request CSV](../gagarin/muse-glimmer-rtx3090.csv) · [Timing and scoring](../gagarin/model-runs.md)

### Long reasoning and Python

Eight programming problems with `high` reasoning and no separate output cap. The two algorithm tasks reuse run 2 above. Truncated answers count as failures. The output includes reasoning.

| Window | Passed | Output tokens | Reasoning¹ | Prefill, tok/s | Decode, tok/s | Total time, s |
|---|---:|---:|---:|---:|---:|---:|
| 512K | 8/8 | 79,030 | 72,013 | 2,211 | 204.8 | 389.2 |

¹ Estimated by encoding the reasoning field again with the Muse tokenizer.

<details><summary>Individual problems and answer lengths</summary>

| Window | Task | Input | Output | Reasoning¹ | Decode, tok/s | Result |
|---|---|---:|---:|---:|---:|---|
| 512K | `algo03` | 816 | 1,741 | 1,438 | 282.1 | Pass |
| 512K | `algo08` | 771 | 27,640 | 26,942 | 187.7 | Pass |
| 512K | `parse03` | 1,016 | 7,927 | 6,566 | 237.1 | Pass |
| 512K | `parse08` | 1,020 | 10,639 | 9,487 | 199.9 | Pass |
| 512K | `biz03` | 710 | 9,189 | 8,156 | 223.2 | Pass |
| 512K | `biz08` | 839 | 9,494 | 8,397 | 203.7 | Pass |
| 512K | `web03` | 839 | 4,405 | 4,044 | 212.2 | Pass |
| 512K | `web08` | 1,039 | 7,995 | 6,983 | 214.3 | Pass |

See [the eight tasks](../gagarin/test-suites.md#python) and the CSV for input timings.

</details>

### Long inputs

The LongBench v2 dialogue `d01` tests comprehension. A failing grade includes a wrong answer or an answer outside the [accepted format](../gagarin/test-suites.md#longbench-v2). The separate synthetic check asks for one archive key placed halfway through a list of numbered records. Finding one key says little about reasoning over a full document.

| Window | Test | Input | Output | Prefill, tok/s | Decode, tok/s | Answer |
|---|---|---:|---:|---:|---:|---|
| 512K | d01 | 117,374 | 3,747 | 2,011 | 188.5 | Fail |
| 512K | Archive key | 522,398 | 202 | 1,339 | 113.0 | Correct |

### Follow-up questions on the same document

On one RTX 3090 the median time to the first nonempty streamed delta, including reasoning, fell from **203.5 to 164.1 ms** (19.3% less) for a short follow-up. Both versions reused 30,720 KV positions out of 30,882 input tokens. B also reused the tokenized history and its serialized IDs on the CPU. The measurement includes the local HTTP request.

We started four servers in A–B–B–A order with the same runner, IQ3_S target, Q4_K draft (SHA-256 prefix `0293c28e24ed`), 512K window, high effort, temperature 1 and seed 42. Each server received a warmup and seven queries. The median excludes the first document load, leaving 12 follow-ups per version. All 28 answers had the correct key and corresponding streams matched.

To repeat, use the [synthetic archive](../../tools/bench/gagarin_window.py) for Muse with size 32768. Send the records in a system message and the final instruction in a separate user message, prefixed with `Check 0. ` through `Check 6. `. Enable streaming and prefix reuse. [Per-request timings](../gagarin/muse-ttft.csv).

### Earlier five-request run

The [five-request series](../gagarin/benchmarks.md) used temperature 1 and included a 117,374-token dialogue. It reached 2,096 input tokens/s and 246.4 output tokens/s. Python passed 2/2 and LongBench v2 passed 1/3. Median time to runner readiness was 6.95 s with a warm file cache.

[Earlier 40 Python tasks](../muse-3090/benchmarks.md) · [Five quantizations on 19 dialogues](../muse-3090/gguf-256k.md)

## Setup

Complete the [shared installation](../../README.md#install) first. Run the following commands from the repository root with the virtual environment active.

[ISTA-DASLab · GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Model terms](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [Context and memory](../muse-3090/guide.md#memory)

Build the runner for SM86.

```bash
cmake -S engine/src/glimmer15 -B build/muse -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DGLIMMER_GGUF=ON
cmake --build build/muse --target runner -j3
```

Download IQ3_S and the Q4_K draft from ISTA-DASLab and the tokenizer from Meta. These commands pin a compatible draft and download about 15.1 GB. If both GGUFs and the `packed-int4/` tokenizer directory are already together, pass their parent directory to `--model-dir`.

```bash
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
  --revision 50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1 \
  Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --local-dir models/muse
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf \
  tokenizer.json tokenizer_config.json chat_template.jinja \
  config.json processor_config.json --local-dir models/muse/packed-int4
./gagarin muse --model-dir models/muse
```

The default directory is `~/.local/share/gagarin/muse`. To reduce the window, add `--max-ctx 131072`. The [CPU image encoder](../../engine/src/glimmer15/runner/README.md) needs additional weights and Python packages.

## Repeat the benchmark

In another terminal, with the [local test data](../gagarin/test-suites.md) prepared, run

```bash
source .venv/bin/activate
python tools/bench/gagarin_cases.py common-3 --model muse --port 8080 --muse-tokenizer models/muse/packed-int4/tokenizer.json --run build/results/muse-A1
python tools/bench/gagarin_cases.py common-3 --grade build/results/muse-A1
```

For the published warmup, second run and longer inputs, see the [measurement steps](../gagarin/model-runs.md).

[← All models](../../README.md#models) · [Qwen4-35B-A3B](qwen4-35b-a3b.md) · [Mistral 5 NemoChonk Nano](mistral-5-nano-95b.md)
