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

**Run Qwen4, Muse Glimmer 1.5 and Mistral 5 NemoChonk Nano on a single RTX 3090.** Gagarin exposes a local OpenAI-compatible chat API. Once the files are ready, start a model with `./gagarin qwen4`, `./gagarin muse` or `./gagarin nemo`.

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

Run `./gagarin muse --banner` to preview the terminal rocket without loading a model.

Expand a model to download its weights and start the server. On a single GPU, stop the running server with Ctrl+C before switching models.

<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

[ISTA-DASLab · GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth · Dynamic](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Weight sources](QWEN.md#weight-sources) · [Server profile](docs/gagarin/qwen4.json)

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

<details><summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse Glimmer 1.5 30B</b></summary>

[ISTA-DASLab · GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Model terms](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [Context and memory](docs/muse-3090/guide.md#memory)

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

The default directory is `~/.local/share/gagarin/muse`. To reduce the window, add `--max-ctx 131072`. The [CPU image encoder](engine/src/glimmer15/runner/README.md) needs additional weights and Python packages.

</details>

<details><summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano 95B-A7B</b></summary>

[Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [ISTA-DASLab · IQ2_XXS](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Strata · DMTP-5](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata)

Experimental 95B-A7B text profile with a 32,768-token window. Install CMake 3.24+, Ninja and CUDA. The build script keeps [NCX and its matching Strata server](https://github.com/Niko1221/Strata/tree/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/engine/src/nemochonk) in an isolated directory. The model, draft and tokenizer take about 27.3 GiB. With 24 GiB VRAM, some experts stay in system RAM.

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
python tools/nemo/prepare.py --model-dir models/nemo
./gagarin nemo --port 8082
```

This profile reserves 10 GiB of system RAM for the expert cache. To use 14 GiB, add `--ram-gib 14` to the preparation command.

To reuse an existing download, skip both `hf download` commands and pass its root to `--model-dir` during preparation. The script checks SHA-256 and saves the profile to `build/nemo/runner.json`. To supply your own profile, use `./gagarin nemo --config /path/to/profile.json`.

</details>

## API

For Muse use `http://127.0.0.1:8080/v1` and `muse-glimmer`. The Qwen4 example uses port `8081` and `qwen4-35b-a3b`. The NemoChonk example uses port `8082` and model ID `nemochonk-gsq-rco-iq2_xxs`. Check the active model with `GET /v1/models`.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"17 + 25?"}],"temperature":0}'
```

## Benchmarks

Compare builds with the [LongBench v2 and Python test suites](docs/gagarin/test-suites.md). Start with `common-3` for all three models.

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

Gagarin is an independent project based on [niksan/Strata](https://github.com/niksan/Strata) and the [Strata engine](https://github.com/Niko1221/Strata). Older guides and desktop installers refer to Strata. [MIT license](LICENSE) · [Glimmer license](engine/src/glimmer15/LICENSE) · [Third-party notices](notices/)
