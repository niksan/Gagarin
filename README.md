<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/gagarin-wordmark-dark.svg">
    <img src="docs/media/gagarin-wordmark-light.svg" width="430" alt="Gagarin">
  </picture>
</p>
<h3 align="center">Local LLM inference on a single RTX 3090</h3>
<p align="center"><a href="#why-gagarin">Why Gagarin</a> · <a href="#install">Install</a> · <a href="#models">Models &amp; benchmarks</a> · <a href="#api">API</a> · <a href="#hardware">Hardware</a></p>
<p align="center">
  <img src="docs/media/gagarin-nvidia.svg" alt="NVIDIA SM 86">
  <img src="docs/media/gagarin-cuda.svg" alt="CUDA 13.4">
  <img src="docs/media/gagarin-linux.svg" alt="Linux x86_64">
  <a href="LICENSE"><img src="docs/media/gagarin-license.svg" alt="MIT License"></a>
</p>
<p align="center"><b>English</b> · <a href="README.ru.md">Русский</a></p>

**Run Qwen4, Muse Glimmer 1.5 and Mistral 5 NemoChonk Nano on a single RTX 3090.** Gagarin exposes a local OpenAI-compatible chat API. Once the files are ready, start a model with `./gagarin qwen4`, `./gagarin muse` or `./gagarin nemo`.

## Why Gagarin

- **Long documents.** Muse starts with a 512K window and INT8 KV. Use `--cache-prompt-ids` when you keep the same document and change the question.
- **Two Qwen4 profiles.** The first shard takes 15.47 GiB for GSQ-RCO IQ3_S or 19.11 GiB for UD-IQ4_XS. Both share the same 10.73 GiB n-gram table.
- **Mistral 5 Nano.** NCX splits the experts of a 95B model between GPU and system memory. Choose a 256K or 512K window for long documents.

## Install

On Linux x86_64, install the [build dependencies](#hardware) and run these commands once. Then follow the setup link for your model.

```bash
git clone https://github.com/niksan/Gagarin.git gagarin
cd gagarin
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r terminal/requirements.txt tokenizers==0.22.2 huggingface_hub
```

## Models

Expand a model for the launch command. Each report includes setup instructions, prefill and generation speeds, and test results. Stop the active server with Ctrl+C before switching on one GPU.

<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b> &nbsp; · &nbsp; <a href="docs/models/qwen4-35b-a3b.md#benchmarks">Benchmarks ↗</a></summary>

**[Build and download weights](docs/models/qwen4-35b-a3b.md#setup)** · [Raw measurements](docs/gagarin/qwen4-rtx3090.csv) · [Ampere · RTX 3090](docs/models/qwen4-35b-a3b.md#ampere)

UD-IQ4_XS at 512K and a smaller IQ3_S profile at 32K. Both use DFlash-2.

```bash
./gagarin qwen4 --config docs/gagarin/qwen4-ud-iq4-xs-512k.json --port 8081
```

</details>

<details><summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse Glimmer 1.5 30B</b> &nbsp; · &nbsp; <a href="docs/models/muse-glimmer-1.5-30b.md#benchmarks">Benchmarks ↗</a></summary>

**[Build and download weights](docs/models/muse-glimmer-1.5-30b.md#setup)** · [Raw measurements](docs/gagarin/muse-glimmer-rtx3090.csv)

IQ3_S with a 512K window, INT8 KV cache and DFlash-2.

```bash
./gagarin muse --model-dir models/muse
```

</details>

<details><summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano 95B-A7B</b> &nbsp; · &nbsp; <a href="docs/models/mistral-5-nano-95b.md#benchmarks">Benchmarks ↗</a></summary>

**[Build and download weights](docs/models/mistral-5-nano-95b.md#setup)** · [Raw measurements](docs/gagarin/nemochonk-rtx3090.csv)

IQ2_XXS and DMTP-5. The guide compares 256K and 512K on the same GPU.

```bash
./gagarin nemo --port 8082
```

</details>

Run `./gagarin muse --banner` to preview the terminal rocket without loading a model.

## API

For Muse use `http://127.0.0.1:8080/v1` and `muse-glimmer`. The Qwen4 example uses port `8081` and `qwen4-35b-a3b`. The NemoChonk example uses port `8082` and model ID `nemochonk-gsq-rco-iq2_xxs`. Check the active model with `GET /v1/models`.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"17 + 25?"}],"temperature":0}'
```

## Hardware

Tested on Ubuntu 26.04, RTX 3090 24 GB, Ryzen 5 3600, 32 GB RAM and CUDA 13.4. Use a matching NVIDIA driver, CUDA Toolkit 13 with `nvcc`, Git, CMake 3.20+, a C++20 compiler with OpenMP, OpenSSL headers and Python 3.12 with `venv`.

## Credits

Gagarin is an independent project based on [niksan/Strata](https://github.com/niksan/Strata) and the [Strata engine](https://github.com/Niko1221/Strata). Older guides and desktop installers refer to Strata. [MIT license](LICENSE) · [Glimmer license](engine/src/glimmer15/LICENSE) · [Third-party notices](notices/)
