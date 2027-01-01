<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/gagarin-wordmark-dark.svg">
    <img src="docs/media/gagarin-wordmark-light.svg" width="430" alt="Gagarin">
  </picture>
</p>
<h3 align="center">Local LLM inference on a single RTX 3090</h3>
<p align="center"><a href="#why-gagarin">Why Gagarin</a> · <a href="#install">Install</a> · <a href="#models">Models</a> · <a href="#api">API</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#hardware">Hardware</a></p>
<p align="center">
  <img src="docs/media/gagarin-nvidia.svg" alt="NVIDIA SM 86">
  <img src="docs/media/gagarin-cuda.svg" alt="CUDA 13.4">
  <img src="docs/media/gagarin-linux.svg" alt="Linux x86_64">
  <a href="LICENSE"><img src="docs/media/gagarin-license.svg" alt="MIT License"></a>
</p>
<p align="center"><b>English</b> · <a href="README.ru.md">Русский</a></p>

**Run Muse Glimmer 1.5 30B or Qwen4-35B-A3B locally on a 24 GB GPU.** Gagarin pairs GGUF weights with DFlash-2 and exposes an OpenAI-compatible chat API. With the default model paths, start with `./gagarin muse` or `./gagarin qwen4`.

## Why Gagarin

- **Long documents.** Muse starts with a 512K window and INT8 KV. Use `--cache-prompt-ids` when you keep the same document and change the question.
- **Two Qwen4 profiles.** The first shard takes 15.47 GiB for GSQ-RCO IQ3_S or 19.11 GiB for UD-IQ4_XS. Both share the same 10.73 GiB n-gram table.
- **Measured on real requests.** Muse processed **2,096 input tokens/s** and generated **246.4 tokens/s** across three LongBench v2 examples and two Python problems. [How we measured](#benchmarks)

## Install

On Linux x86_64, install the [build dependencies](#hardware) and run these commands once. Then build just the model you want below.

```bash
git clone https://github.com/niksan/Gagarin.git gagarin
cd gagarin
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r terminal/requirements.txt tokenizers==0.22.2 huggingface_hub
```

## Models

Choose a model to see the weights, setup instructions and launch command. Muse and Qwen4 run through `./gagarin`. Stop the active server with Ctrl+C before switching on one GPU.

The other language models use the included [Strata CLI](docs/TERMINAL_LAUNCH.md). We checked their `--plan` commands offline. To download components and start a model, check the resource estimate and replace `--plan` with `--yes --no-tui`. Full inference was tested on Muse and Qwen4.

<details><summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse Glimmer 1.5 30B</b></summary>

**[Weights](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata)** · [Model terms](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [Context and memory](docs/muse-3090/guide.md#memory)

Build the runner for SM86.

```bash
cmake -S engine/src/glimmer15 -B build/muse -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DGLIMMER_GGUF=ON
cmake --build build/muse --target runner -j3
```

For a new text installation, download the target, draft and tokenizer (about 15.1 GB). If you already have both GGUF files and the `packed-int4/` tokenizer directory together, skip the download and point `--model-dir` to their parent directory.

```bash
hf download alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata \
  "gsq-rco-gguf/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf" \
  "gsq-rco-gguf/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" \
  packed-int4/tokenizer.json packed-int4/tokenizer_config.json \
  packed-int4/chat_template.jinja packed-int4/config.json \
  packed-int4/processor_config.json --local-dir models/muse
ln -s ../packed-int4 models/muse/gsq-rco-gguf/packed-int4
./gagarin muse --model-dir models/muse/gsq-rco-gguf
```

The default directory is `~/.local/share/gagarin/muse`. To reduce the window, add `--max-ctx 131072`. The [CPU image encoder](engine/src/glimmer15/runner/README.md) needs additional weights and Python packages.

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

**[GSQ-RCO weights](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)** · [Unsloth Dynamic](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF) · [Server profile](docs/gagarin/qwen4.json)

Build the Qwen4 engine. Its executable retains the name `strata` for compatibility. The IQ3_S example downloads about 28.4 GB and needs roughly 18 GB more for the prepared model.

```bash
cmake -S engine -B build/qwen4 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64
cmake --build build/qwen4 --target strata -j3

hf download alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  dflash2-q4_0-sel4.pack expert-profile-40x256.bin --local-dir models/qwen4
python terminal/tools/qwen4_split_gguf.py \
  --gguf models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --out models/qwen4/trunk40.gguf
python terminal/tools/iq_pack.py --gguf models/qwen4/trunk40.gguf \
  --out models/qwen4/pack --compat-bf16
./gagarin qwen4 --config docs/gagarin/qwen4.json --port 8081
```

To reuse an existing installation, point `--config` at a local profile. Keep the matching trunk and pack together. The default profile is `~/.config/gagarin/qwen4.json`.

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next 125B-A6B</b></summary>

**[Model details](docs/MODELS.md#qwen38-flash-next)** · [Weights](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)

Two GGUF shards, including an SSD-backed n-gram table. Unsloth, Gyro and NVFP4 variants are also available.

```bash
python terminal/strata.py launch --plan --family qwen --model Q2_0
```

Other Flash-Next builds use their own family names.

```bash
python terminal/strata.py launch --plan --family unsloth --model UD-IQ4_XS
python terminal/strata.py launch --plan --family gyro --model Gyro-S
python terminal/strata.py launch --plan --family nvfp4 --model NVFP4
```

NVFP4 requires NVIDIA hardware. [OrcaRouter IQ3_XXS](docs/ORCA.md) requires manual conversion.

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>UkisAI Swift 1.5</b></summary>

**[Model details](docs/MODELS.md#swift-15)** · [Weights](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)

Flash-Next fine-tune with its own weights and image projector.

```bash
python terminal/strata.py launch --plan --family swift --model IQ2_XS
```

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>ISTA-DASLab Flash-Next Coder</b></summary>

**[Model details](docs/MODELS.md#coder)** · [Weights](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)

256 of 512 experts per layer. Plan for 32 GB of system RAM.

```bash
python terminal/strata.py launch --plan --family coder --model IQ1_M
```

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**[Model details](docs/QWEN36.md)** · [Weights](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)

Unsloth GGUF with built-in MTP and hybrid CPU/GPU inference.

```bash
python terminal/strata.py launch --plan --family qwen36 --model UD-Q4_K_XL
```

</details>
<details><summary><img src="docs/media/models/ornith.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**[Model details](docs/MODELS.md#ornith-15-35b-a3b)** · [Weights](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF)

Ornith AI GGUF with MTP on the Qwen3.6 engine path.

```bash
python terminal/strata.py launch --plan --family ornith --model Q4_K_M
```

</details>
<details><summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash 220B-A12B</b></summary>

**[Model details](docs/MODELS.md#tencent-hy4-flash)** · [Weights](https://huggingface.co/strata-engine/Hy4-Flash-Strata) · [GGUF](docs/hy4-flash/README.md)

`strata-hy4` and the 67.6 GB Engram shard. For [GGUF](docs/hy4-flash/README.md), pass `--model-path` with the first of two shards.

```bash
python terminal/strata.py launch --plan --family hy4-flash --model SQ-64
```

For a local AngelSlim GGUF, point to the first shard.

```bash
python terminal/strata.py launch --plan --family hy4-flash --model-path /path/to/first.gguf
```

</details>
<details><summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" width="22" alt="" align="middle"></picture> &nbsp;<b>Thinking Machines Inkling-2-Mini</b></summary>

**[Model details](docs/MODELS.md#inkling-2-mini)** · [Weights](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

`strata-inkling`, an SQ pack or a compatible GGUF. Supports DFlash-2.

```bash
python terminal/strata.py launch --plan --family inkling-2-mini --model SQ-15
```

</details>
<details><summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>inclusionAI Ling-3.2-Air 104B-A7.4B</b></summary>

**[Model details](terminal/strata_control/ling32_family.py)** · [Weights](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata) · [CMake](engine/src/ling32/CMakeLists.txt)

`strata-ling32`, an 86.85 GB main file and separate MTP and vision files.

```bash
python terminal/strata.py launch --plan --family ling-3.2-air --model SQ-96
```

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen-Image-2.1-Turbo</b></summary>

**[Image generation](docs/IMAGES.md)** · [Hugging Face](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) · `POST /v1/images/generations`

Optional image generation via the external `sd-cli` program from stable-diffusion.cpp. The following command adds it to an existing server profile.

```bash
python terminal/tools/image/install.py --config /path/to/profile.json
```

</details>

## API

For Muse use `http://127.0.0.1:8080/v1` and `muse-glimmer`. The Qwen4 example uses port `8081` and `qwen4-35b-a3b`. Check the active model with `GET /v1/models`.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"17 + 25?"}],"temperature":0}'
```

## Benchmarks

![Muse on RTX 3090. Prefill 2,096 tok/s, generation 246.4 tok/s, runner startup 6.95 s.](docs/media/gagarin.svg)

The [engine in the first Gagarin build](https://github.com/niksan/Gagarin/commit/5e037986b2cf292c20b9de53e38feb659ea79e66) ran each set twice with DFlash-2 and no prefix reuse. Each run processed 165,824 input tokens and generated 10,084 tokens. The longest input was 117,374 tokens. **512K is the configured capacity.** Startup is the median of four new processes with a warm file cache.

| Muse workload | Cases | Correct |
|---|---:|---:|
| LongBench v2 | 3 | 1 |
| Python | 2 | 2 |

These five cases measure runtime on a fixed workload. They are too few to rank model quality. [Per-request measurements](docs/gagarin/muse-3090.csv) · [Method](docs/gagarin/benchmarks.md) · [Earlier Strata tests](docs/muse-3090/benchmarks.md)

## Hardware

Tested on Ubuntu 26.04, RTX 3090 24 GB, Ryzen 5 3600, 32 GB RAM and CUDA 13.4. Use a matching NVIDIA driver, CUDA Toolkit 13 with `nvcc`, Git, CMake 3.20+, a C++20 compiler with OpenMP, OpenSSL headers and Python 3.12 with `venv`.

## Credits

Gagarin is an independent project built on [niksan/Strata](https://github.com/niksan/Strata), [alesha-pro/Strata](https://github.com/alesha-pro/Strata) and [Niko1221/Strata](https://github.com/Niko1221/Strata). Older guides and desktop installers refer to Strata. [MIT license](LICENSE) · [Glimmer license](engine/src/glimmer15/LICENSE) · [Third-party notices](notices/)
