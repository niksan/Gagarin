# Where to change Gagarin

[Launch profiles](profiles.md) · [Backend builds](backends.md) · [Reproduce a measurement](model-runs.md)

The launcher chooses a server and passes a profile. The server formats the request, manages the model process and exposes the HTTP API. The native runner owns the computation. Keep model IDs and the GEN and HTTP protocols stable when changing any one of these layers.

| Concern | Entry point | What to check |
|---|---|---|
| Model IDs, weight names and sampling | [Profile catalog](../../profiles/) and [selection rules](../../tools/gagarin_runtime/profiles.py) | Check the effective profile with `--show-profile`. Keep user settings and prepared files intact. |
| Server command and terminal banner | [Launcher](../../tools/gagarin_runtime/launch.py) and [renderer](../../tools/gagarin_runtime/banner.py) | Check `--dry-run` and shell invocation from another directory. |
| GPU and KV selection | [Device discovery](../../tools/gagarin_runtime/hardware.py) | Test overrides, headroom thresholds and missing telemetry. |
| Prefill calibration | [Launcher integration](../../tools/gagarin_runtime/autotune.py), [local probes](../../tools/gagarin_runtime/probe.py), [decision and cache](../../tools/gagarin_runtime/calibration.py) | Change the cache version when the inputs or decision rules change. Verify both pairs and the pooled result. |
| Qwen4 and NCX builds | [Build driver](../../tools/backends/build.py) and [dependency lock](../../tools/backends/strata.lock.json) | Verify the pin and patch. Each backend gets an isolated source tree. |
| Model-specific GEN keys | [Sampler](../../terminal/serve/server_parts/sampling.py) | Test every dialect, including the split parser. |
| Request and cache statistics | [Request accounting](../../terminal/serve/server_parts/core.py), [cache log](../../terminal/serve/server_parts/conversation_cache.py), [Prometheus](../../terminal/serve/prometheus.py) | Keep native continuations separate from HTTP request counts. The two Prometheus formats use distinct metric names. |
| Local benchmark reports | [Validation](../../tools/bench/gagarin_metrics.py), [aggregation](../../tools/bench/gagarin_results.py), [CSV export](../../tools/bench/gagarin_report.py) | Compare complete runs with identical settings and explicit zero cache reuse. |

## Native runners

Check which executable the launcher selects before changing a kernel. The bundled Qwen4 build and the optional Ampere build have separate source trees. The latter uses Gagarin's HTTP server and a patched, pinned backend. NCX uses its matching server. Muse uses the [Glimmer frontend](../../engine/src/glimmer15/glimmer_serve.py). Building the bundled engine alone does not replace the other executables.

| Decision | Bundled Qwen4 | Muse Glimmer |
|---|---|---|
| Prompt sizing | [Fit rules](../../engine/include/strata/prefill/fit_out_rule.hpp), [plans](../../engine/include/strata/program/prefill_plan.hpp) | [Prefill tails and graph sizes](../../engine/src/glimmer15/runner/schedule.hpp) |
| Working memory | [Buffer plan](../../engine/include/strata/prefill/buffer_plan.hpp), [KV loans](../../engine/include/strata/program/serve_kv_loan.hpp) | [Memory plan](../../engine/src/glimmer15/runner/memory_plan.hpp) |
| Speculation | [DFlash rounds](../../engine/include/strata/spec/dflash_round.hpp), [lookup](../../engine/include/strata/spec/lookup_window.hpp), [verification](../../engine/include/strata/program/verify_window.hpp) | [Draft scheduling](../../engine/src/glimmer15/runner/schedule.hpp) and [runner](../../engine/src/glimmer15/runner/glimmer_runner.cu) |

For a numerical regression check, pin the same compiler, GPU and weights. On the bundled Qwen4 engine, `STRATA_SPEC_FIXED=1` makes the cost table independent of previous step times. Keep the same setting on both sides. Measure normal performance separately with the usual adaptive policy. A message fingerprint checks the HTTP result. A token-level test must also compare the ID stream from the native runner.
