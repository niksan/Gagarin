# Choosing a launch profile

[Models and setup](../../README.md#models) · [Benchmark protocol](model-runs.md) · [Русский](profiles.ru.md)

After preparing the model, run one server at a time from the project root. `--ctx` is the capacity of the entire context, including input and output. `512k`, `512K` and `524288` mean the same thing.

| Model | Command | Selection |
|---|---|---|
| Qwen4 | `./gagarin qwen4 --ctx 512k` | Prefers UD-IQ4_XS. Uses the SM86 [Ampere build](../models/qwen4-35b-a3b.md#ampere) on a compatible card. Falls back to the bundled build. |
| Qwen4 | `./gagarin qwen4 --ctx 32k` | Prefers IQ3_S from the setup guide. |
| Muse | `./gagarin muse` | IQ3_S with DFlash-2 and INT8 KV. Without `--model-dir`, uses `muse` under `GAGARIN_DATA` or `~/.local/share/gagarin`. |
| NemoChonk | `./gagarin nemo --ctx 256k` | Reuses the prepared weights and tokenizer. |
| NemoChonk | `./gagarin nemo --ctx 512k` | Uses on-demand GPU KV allocation on the tested GPU class. The regular runner manages memory on other known GPUs. |

Qwen4 and NemoChonk accept 32K, 256K and 512K. Muse also accepts token counts supported by its runner. The launcher checks installed files and queries a single visible NVIDIA GPU with `nvidia-smi`. Automatic Ampere and elastic selection targets SM 8.6 with at least 24,000 MiB of VRAM. If the device is ambiguous or the query fails, selection falls back to installed profiles and skips calibration. Nothing downloads at launch.

For a managed Ampere launch, available memory determines how much of the INT8 KV cache stays on the GPU. The rest of the window remains backed by host RAM. The estimates below start from the RTX 3090 profile and 660 MiB per 64K positions. The launcher cannot guarantee that a busy GPU will fit the model.

| Free VRAM at launch | GPU KV positions |
|---|---|
| At least 23,000 MiB | 131,072 |
| 22,340–22,999 MiB | 65,536 |
| Below 22,340 MiB | 32,768 |

## Pinning a configuration

Use an explicit profile for comparisons. Qwen4 offers `--profile ampere` (UD-IQ4_XS at 256K or 512K), `--profile builtin` (UD-IQ4_XS) and `--profile iq3-s`. NemoChonk offers `--profile auto` for the regular runner and `--profile elastic` for on-demand KV allocation. The latter defaults to 512K.

```bash
./gagarin qwen4 --ctx 512k --profile ampere --show-profile
./gagarin nemo --ctx 512k --profile elastic --show-profile
./gagarin muse --ctx 256k --dry-run
```

`--show-profile` displays selected settings as JSON. A null value means the setting is left to the backend or does not apply. `--dry-run` prints the server command. Neither preview loads weights or creates files. A derived JSON path may only exist after the first real launch.

## Local prefill calibration

Calibration is optional. Start with an idle GPU and prepared weights on Linux. Run one command at a time. Each command starts four temporary loopback servers in sequence and exits. Normal launches only look up the result.

```bash
./gagarin qwen4 --ctx 512k --calibrate
./gagarin muse --calibrate
./gagarin nemo --ctx 512k --calibrate
./gagarin qwen4 --ctx 512k --show-profile
```

The test alternates the default and one candidate in A–B–B–A order. For Qwen4 it compares prefill limits of 4096 and 8192 on Ampere or 512 and 2048 on the bundled build. Muse compares adaptive prefill up to 512 rows with a cap of 256. NCX compares its automatic policy (up to 8192 rows on CUDA) with a 4096-row cap. The engine can use smaller blocks. `prefill` in the preview is a maximum.

Each server runs a warmup and two synthetic archive lookups (roughly 6K and 30K input tokens). They use the benchmark sampler, seed 42, high effort, no prefix reuse and no output cap. Correct answers, identical complete messages and token counts are required. The prefill gain must exceed both 3% and the observed run-to-run spread for each pair and overall. A generation slowdown or wall-time increase above 3% rules out a change. The probe covers these two inputs only. Use the [full suites](test-suites.md) to evaluate reasoning and coding.

`calibrated_width` shows the saved decision, including a verified baseline. An invalid run exits with a nonzero status and saves nothing. Only a fingerprint and width are cached under `$XDG_CACHE_HOME/gagarin/prefill` (default `~/.cache/gagarin/prefill`). Changing the GPU, driver, runner, weights or effective profile can invalidate the entry. Manual `--profile`, `--config` and forwarded server flags bypass reuse. Pinning the Ampere profile also fixes the GPU KV allocation at 128K.

## Existing commands

For a managed launch the default effort is `high`. Requests can override temperature (0.6 for Qwen4, 1.0 for Muse and NemoChonk). No output budget is imposed by the launcher.

Without `--ctx` or `--profile`, Qwen4 first looks for `$XDG_CONFIG_HOME/gagarin/qwen4.json` (default `~/.config/gagarin/qwen4.json`). If the file is absent, Qwen4 prefers UD-IQ4_XS at 512K or uses the installed IQ3_S at 32K. With a single prepared quantization, `--ctx` uses that quantization. NemoChonk keeps `build/nemo/runner.json` when present. Muse defaults to 512K and falls back to `models/muse` if neither a data directory nor `GAGARIN_DATA` is set. Existing `--config PATH` and Muse `--max-ctx` commands still work. Choose either a custom JSON or managed options.

Derived JSONs live under `build/profiles/`. They keep the prepared configuration intact. Keep this directory private, as a derived file can inherit local settings. Store custom changes separately and pass them through `--config`.

The [catalog](../../profiles/) supplies model names and benchmark sampling presets. The launcher applies the [Qwen4](../../profiles/qwen4/profile.json), [Muse](../../profiles/muse/profile.json) and [NemoChonk](../../profiles/nemo/profile.json) adapters. [Backend builds](backends.md) share a pinned dependency revision.
