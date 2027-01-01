# Choosing a launch profile

[Models and setup](../../README.md#models) · [Benchmark protocol](model-runs.md) · [Русский](profiles.ru.md)

After preparing the model, run one server at a time from the project root. `--ctx` is the capacity of the entire context, including input and output. `512k`, `512K` and `524288` mean the same thing.

| Model | Command | Selection |
|---|---|---|
| Qwen4 | `./gagarin qwen4 --ctx 512k` | Prefers UD-IQ4_XS. Uses the SM86 [Ampere build](../models/qwen4-35b-a3b.md#ampere) when installed, otherwise the bundled build. |
| Qwen4 | `./gagarin qwen4 --ctx 32k` | Prefers IQ3_S from the setup guide. |
| Muse | `./gagarin muse` | IQ3_S with DFlash-2 and INT8 KV. Without `--model-dir`, uses `muse` under `GAGARIN_DATA` or `~/.local/share/gagarin`. |
| NemoChonk | `./gagarin nemo --ctx 256k` | Reuses the prepared weights and tokenizer. |
| NemoChonk | `./gagarin nemo --ctx 512k` | Enables on-demand GPU KV allocation, using the existing elastic profile or deriving it from the prepared runner. |

Qwen4 and NemoChonk accept 32K, 256K and 512K. Muse also accepts token counts supported by its runner. The launcher selects installed files. It does not measure free VRAM or download a missing model. On other GPUs choose a compatible build explicitly.

## Pinning a configuration

Use an explicit profile for comparisons. Qwen4 offers `--profile ampere` (UD-IQ4_XS at 256K or 512K), `--profile builtin` (UD-IQ4_XS) and `--profile iq3-s`. NemoChonk offers `--profile auto` for the regular runner and `--profile elastic` for on-demand KV allocation. The latter defaults to 512K.

```bash
./gagarin qwen4 --ctx 512k --profile ampere --show-profile
./gagarin nemo --ctx 512k --profile elastic --show-profile
./gagarin muse --ctx 256k --dry-run
```

`--show-profile` displays selected settings as JSON. A null value means the setting is left to the backend or does not apply. `--dry-run` prints the server command. Neither preview loads weights or creates files. A derived JSON path may only exist after the first real launch.

## Existing commands

For a managed launch the default effort is `high`. Requests can override temperature (0.6 for Qwen4, 1.0 for Muse and NemoChonk). No output budget is imposed by the launcher.

Without `--ctx` or `--profile`, Qwen4 first looks for `$XDG_CONFIG_HOME/gagarin/qwen4.json` (default `~/.config/gagarin/qwen4.json`). If the file is absent, Qwen4 prefers UD-IQ4_XS at 512K or uses the installed IQ3_S at 32K. With a single prepared quantization, `--ctx` uses that quantization. NemoChonk keeps `build/nemo/runner.json` when present. Muse defaults to 512K and falls back to `models/muse` if neither a data directory nor `GAGARIN_DATA` is set. Existing `--config PATH` and Muse `--max-ctx` commands still work. Choose either a custom JSON or managed options.

Derived JSONs live under `build/profiles/`. They keep the prepared configuration intact. Keep this directory private, as a derived file can inherit local settings. Store custom changes separately and pass them through `--config`.

The [catalog](../../profiles/) supplies model names and benchmark sampling presets. The launcher applies the [Qwen4](../../profiles/qwen4/profile.json), [Muse](../../profiles/muse/profile.json) and [NemoChonk](../../profiles/nemo/profile.json) adapters. [Backend builds](backends.md) share a pinned dependency revision.
