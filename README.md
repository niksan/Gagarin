# Gagarin

[Русский](README.ru.md) · [Muse GGUF](docs/muse-3090/guide.md) · [Qwen4 weight preparation](QWEN.md) · [License](LICENSE)

Gagarin is an independent local inference project for **Muse Glimmer 1.5 30B** and **Qwen4-35B-A3B**. The first target is a single NVIDIA RTX 3090 on Linux. Gagarin keeps the Strata engine interfaces and model IDs so existing clients can use the same API.

## Run Muse

Use Python 3.12, a C++20 compiler with OpenMP, CMake, CUDA Toolkit 13, and OpenSSL development headers. From the project root run

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt tokenizers==0.22.2
cmake -S engine/src/glimmer15 -B build/muse -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DGLIMMER_GGUF=ON
cmake --build build/muse --target runner -j3
./gagarin muse --model-dir /path/to/muse
```

The [Muse model directory](docs/muse-3090/guide.md#iq3_s) must contain `packed-int4/`, `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` and `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`. The default path is `~/.local/share/gagarin/muse`. The profile uses one GPU, DFlash-2, INT8 KV, adaptive prefill, fast tree attention and a 524,288-token capacity. Use `--max-ctx` for a smaller window. The optional CPU vision encoder needs its own dependencies and weights.

The local API is at `http://127.0.0.1:8080/v1`. The Muse model ID is `muse-glimmer`. Use `--dry-run` to see the command or Ctrl+C to stop the server.

## Run Qwen4

```bash
cmake -S engine -B build/qwen4 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64
cmake --build build/qwen4 --target strata -j3
./gagarin qwen4 --config /path/to/qwen4.json --port 8081
```

The JSON profile selects the `build/qwen4/strata` executable, arguments, working directory and tokenizer. The default profile is `~/.config/gagarin/qwen4.json`. Supply local weights, including the matching n-gram shard. See [QWEN.md](QWEN.md) for inherited model preparation tools.

## Project history

Gagarin starts from [niksan/Strata](https://github.com/niksan/Strata/tree/9a60cdd5e) plus seven local commits through `5e037986b`. The original sources include [Niko1221/Strata](https://github.com/Niko1221/Strata) and [alesha-pro/Strata](https://github.com/alesha-pro/Strata). Experimental GPU changes are compared with fixed inputs and checked for output parity. Historical Strata documentation, desktop packages, URLs and benchmark results describe their respective projects.

The code retains its [MIT notices](notices/) and [Glimmer license](engine/src/glimmer15/LICENSE). Model weights have separate terms.
