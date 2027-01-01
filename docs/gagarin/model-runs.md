# How to reproduce the RTX 3090 model benchmarks

[All models](../../README.md#models) · [Qwen4](../models/qwen4-35b-a3b.md) · [Muse](../models/muse-glimmer-1.5-30b.md) · [NemoChonk](../models/mistral-5-nano-95b.md) · [Русский](model-runs.ru.md)

We measured a single client on one RTX 3090 with 24 GB VRAM, a Ryzen 5 3600, 32 GB RAM, Ubuntu 26.04, CUDA 13.4 and a 390 W power limit. The card also drove the desktop. The engine sources are from [Gagarin 563f643bc](https://github.com/niksan/Gagarin/tree/563f643bcf7017ceeccc5d3cf07970edbe1958a0). The linked guides specify the weight revisions, draft models and launch options used here.

## Sampling and workload

Every request uses high reasoning and seed 42. Neither warmup nor measured requests set an output or reasoning token limit. Generation can use the space left by the prompt and the engine’s internal reserve. A server stop at the context boundary counts as an incomplete answer. The window size is capacity. See the input column for the number of tokens the engine actually read.

| Profile | Window | Temperature | Top-p | Top-k | Min-p | CSV |
|---|---:|---:|---:|---:|---:|---|
| Qwen4 UD-IQ4_XS | 512K | 0.6 | 0.95 | 20 | default | [Qwen4](qwen4-rtx3090.csv) |
| Muse IQ3_S | 512K | 1.0 | 0.95 | 64 | default | [Muse](muse-glimmer-rtx3090.csv) |
| NemoChonk IQ2_XXS | 256K and 512K | 1.0 | 1.0 | 0 | 0.005 | [NemoChonk](nemochonk-rtx3090.csv) |

Run the commands below from the repository root in an activated virtual environment. Prepare the [local corpus](test-suites.md) first. The Python problems require the owner’s local files. The archive probe needs only the configured model. Use separate server processes for each of the following three steps and run only one server at a time. Each step begins with the same arithmetic warmup, excluded from the results.

To count Muse reasoning tokens, add `--muse-tokenizer models/muse/packed-int4/tokenizer.json` to the `--run` and `gagarin_window.py` commands. The client keeps the token count and discards the reasoning text.

1. Start the server using its model guide. Run `common-3` and grade the saved answers. These commands illustrate the Qwen4 profile. For Muse use `muse` and port 8080, for Mistral use `nemo` and port 8082. Give each run its own output directory.

```bash
python tools/bench/gagarin_cases.py common-3 --model qwen4 --port 8081 --run build/results/qwen4-first
python tools/bench/gagarin_cases.py common-3 --grade build/results/qwen4-first
```

2. Restart the server and run `extended-10`. Its first three requests are the second `common-3` pass. Then come LongBench v2 dialogue `d01` and the six remaining Python tasks. The eight-problem table combines the two Python tasks in this second pass with those six. Each problem runs once in this table.

```bash
python tools/bench/gagarin_cases.py extended-10 --model qwen4 --port 8081 --run build/results/qwen4-second
python tools/bench/gagarin_cases.py extended-10 --grade build/results/qwen4-second
```

3. Restart the server again. Set `--ctx` on the probe to the same window as the running server (262144 for 256K, 524288 for 512K). The probe places a key halfway through numbered records, requests an exact match and checks the reported input length reaches 99% of capacity. It never sets a completion budget.

```bash
python tools/bench/gagarin_window.py --model qwen4 --port 8081 --ctx 524288 --run build/results/qwen4-window
```

## Reporting a run

Use the [offline report](../../tools/bench/gagarin_report.py) for any model. The JSON shows individual requests and pooled totals. The optional CSV contains only settings and metrics. It keeps the first 20 columns of the published tables and adds model ID, both token rates and GPU measurements.

```bash
python tools/bench/gagarin_report.py build/results/qwen4-first --ctx 512k --csv build/results/qwen4-first.csv
```

For repeats, list directories of the same suite in run order. The CSV keeps each suite together, including `extended-10`. Use a new output file each time. Pass the configured window with `--ctx` to label ordinary runs. The archive probe already records it. Missing grades, window size and GPU measurements leave empty CSV cells. Keep the original directories for comparisons.

## Comparing local builds

Use the same weights, launch settings and suite for both builds. For one pair, run and grade `common-3` on A and B in separate directories. To repeat, measure A1, B1, B2, A2 in that order, restarting the server before each run. Give [the comparison tool](../../tools/bench/gagarin_compare.py) the directories in pairs. For a single pair, use only the first line and remove its trailing backslash.

```bash
python tools/bench/gagarin_compare.py build/results/qwen4-A1 build/results/qwen4-B1 \
  build/results/qwen4-A2 build/results/qwen4-B2
```

The report lists each pair and combined totals. `delta_pct` is the percentage change from A to B. Check `graded` against `requests` before using `passed`. The comparison reads the `grades.json` saved by `--grade`, checks its file hashes and never executes model output. With no grades, `passed` is null. For two saved archive probes it checks the key and input length directly. Keep all run directories private and outside Git.

The tool rejects incomplete suites, unfinished answers, missing or nonzero cache counts, invalid timings and differences in model ID, request settings, input hashes or input token counts. Verify server configuration separately. `changed` lists differences in visible text, the full message including reasoning, output length and grades. Use `--require-identical` for a nonzero exit on text, message or length changes, or a missing full-message hash in older files. SHA-256 checks on messages cannot establish token ID or logit parity.

Optionally add `--gpu 0` to both runs, including the archive command if needed. The client samples `nvidia-smi` memory usage before each measured request and waits 250 ms between samples. `gpu_peak_mib` is the highest observed value for the entire card, including other processes. Brief peaks can fall between samples.

## Reading the results

- `window` is the configured context. `series` separates the repeated three requests, the long dialogue, the six remaining problems and the archive probe. `run` is the repeat number within that series. The [manifest](suites.json) maps case names to the dataset IDs and Python entry points.
- `n` and `out` count input and output tokens including chat formatting and reasoning. `think` is the reasoning portion when available. Muse reports no separate count, so its value is an estimate from re-encoding the reasoning field with the Muse tokenizer. The files contain metrics only.
- Divide the sum of `n` by the sum of `pp_s` for prefill. Divide the sum of `timed` by the sum of `tg_s` for generation. The Muse runner starts its timer after the first token. The Qwen4 and NCX HTTP servers report the full output count against their decode timer. `wall_s` includes the whole non-streaming request and excludes model startup and grading. Bar lengths are relative to the largest value within each panel.
- `cached` must be zero. `passed` records a successful Python test, a correct multiple-choice answer or an exact key match. Grading Python requires Linux, bubblewrap and prlimit. A repeated question is still one unique question. Sampling and routing can change answer lengths. These measurements cover specific requests. General model quality requires a broader evaluation.
