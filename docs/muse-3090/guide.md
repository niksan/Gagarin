[← Home](../../README.md) · **English** · [Русский](guide.ru.md)

# Running Muse with muse.sh

[Linux](#linux) · [IQ3_S](#iq3_s) · [API](#connect-a-client) · [Memory](#memory) · [WSL 2](#wsl-2) · [macOS](#macos) · [Benchmarks](benchmarks.md)

## Linux

Tested on Linux x86‑64 with one 24 GB RTX 3090 and 32 GB of system RAM. You need a compatible NVIDIA driver, CUDA Toolkit 13 with `nvcc` on PATH, CMake 3.20+, a C++20 compiler with OpenMP, OpenSSL development headers and Python 3.10+ with `venv`. On Ubuntu the host build packages are `build-essential`, `cmake`, `libssl-dev` and `python3-venv`.

```bash
git clone https://github.com/niksan/Gagarin.git
cd Gagarin
./muse.sh setup
./muse.sh download
./muse.sh serve 64k
```

[The launcher](../../muse.sh) builds the standalone runner in `engine/src/glimmer15/build` and creates a Python environment next to it in `.venv`. No `sudo` is required. The script leaves the driver and other Strata installations alone.

- Run `./muse.sh download --dry-run` to check the download size. Meta’s [packed INT4 model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) and [DFlash‑2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928) take about 17.8 GB under `models/glimmer`. Review the model license and usage policy.
- **Already have the weights?** Skip the download and run `export MODEL_DIR=/path/to/model` in each terminal. That directory must contain `packed-int4` and `packed-int4-assistant`.
- Stop the server with Ctrl+C before switching presets. Pick one of the commands below for interactive chat or a longer context.

```bash
./muse.sh chat 64k --prompt 'What is 37 times 19?'
./muse.sh serve 512k
./muse.sh serve 1m --host-embed
```

## IQ3_S

To reproduce the banner result, download the weights below and use the [optimized 512K command](#cuda-optimizations). Use the 1M command for long-context tests.

For a new checkout, follow the quick start through the weight download. To update an existing checkout, run `git pull --ff-only` and rerun `./muse.sh setup`.

Keep the same model root for the tokenizer. Download the [IQ3_S target and Q4_K draft](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1) separately or reuse local copies. Point `GGUF` at their directory. For 512K, replace `1m` with `512k`. GGUF uses host memory for input embeddings by default. Omit `--host-embed`.

```bash
GGUF="${MODEL_DIR:-$PWD/models/glimmer}/gsq-rco-gguf"
engine/src/glimmer15/.venv/bin/hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
  --revision 50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1 \
  Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --local-dir "$GGUF"
./muse.sh serve 1m --reasoning-effort high --max-tokens 0 \
  --gguf "$GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf" \
  --draft-gguf "$GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" --kv-type int8
```

### CUDA optimizations

This is the configuration tested on a single 24 GB RTX 3090. Set `GGUF` to the directory containing both files. The tokenizer still comes from the model directory.

```bash
./muse.sh serve 512k --reasoning-effort high --max-tokens 0 \
  --gguf "$GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf" \
  --draft-gguf "$GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" \
  --kv-type int8 --draft-pair-scale 0.5 --fast-tree-attention --adaptive-prefill
```

- `--draft-pair-scale 0.5` halves the weight DFlash‑2 gives to adjacent token pairs when ranking proposals. The default weight is 1.
- `--fast-tree-attention` includes `--draft-tree`. Muse verifies several continuations in one round. The kernel handles the history shared by all branches separately and keeps only the path Muse selects.
- `--adaptive-prefill` includes `--fast-prefill`. It reads text in 512-row blocks where possible and uses smaller blocks near the end to preserve cache checkpoints. At 512K this used about **73 MiB** more VRAM than the 256-row setting.

The `muse.sh` launcher leaves these optimizations off by default. The two flags require one CUDA GPU, GGUF target and draft files, INT8 KV and no `--vram-budget`. You can enable either one independently. On other GPUs, try one flag at a time with the same prompt and seed. Check `timings.fast_tree_attention` and `timings.adaptive_prefill` in the API response. [Runner details and GPU checks](../../engine/src/glimmer15/runner/README.md#tree-verification-and-wide-prompt-tails)

### Larger GGUF weights at 256K on CUDA

The experimental loader also supports Muse files with Q4_K, Q6_K or Q8_0 input embeddings. Try `./muse.sh serve 256k` with the same GGUF options as above. If the weights do not fit, `--host-ffn-layers N` can stream part of the feed-forward weights from RAM. `--ffn-cache-until 131072` lets them use spare GPU memory until the context needs it. Both options are off by default.

On 19 long dialogue questions, IQ3_S answered 16 correctly, as did Q6_K and Q8_0. Both Q5 variants answered 15 correctly. IQ3_S had the most VRAM headroom of the five. [Commands, memory limits and paired results](gguf-256k.md)

## Connect a client

Use `http://127.0.0.1:18000/v1` as the OpenAI-compatible base URL and `muse-glimmer` as the model ID. By default the server listens on localhost. Wait for the weights to load and for the server to print `Serving on`, then open another terminal.

```bash
curl -sS http://127.0.0.1:18000/health
curl -sS http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"What is 37 times 19?"}]}'
```

### DFlash‑2 with sampling on CUDA

On one GPU the draft stays active at **any temperature from 0 to 2**. Chat and API requests use [Meta’s recommended Muse Glimmer 1.5 settings](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) by default — **`temperature=1.0`, `top_p=0.95`, `top_k=64`**. For greedy decoding, pass `--temperature 0` at startup or send `"temperature": 0` in the request.

The [original Ampere implementation](https://github.com/niksan/Gagarin/blob/bf172658fe448c9697a03ee63ec41270eeee2924/engine/src/glimmer15/runner/glimmer_runner.cu#L1384) switches Muse to single-token decoding at every positive temperature. Here DFlash‑2 continues to propose tokens, and Muse samples the final output.

This example uses the default sampling settings with high reasoning effort.

```bash
./muse.sh serve 512k --reasoning-effort high --max-tokens 0
```

API requests override individual settings. With a positive temperature, look for `timings.sample_dflash: true` and `timings.mode: "graph"`. The average tokens per round appear in `timings.tau`. Use `--serial-sampling` to compare against single-token sampling. With multiple GPUs or `--no-draft`, positive temperatures use serial sampling automatically.

The launcher defaults to `xhigh` and an output budget of 16,384 tokens including reasoning. Use `--reasoning-effort high --max-tokens 0` to select high and let the response use the rest of the window, less 16 slots. A client can still specify a smaller budget. Both chat and the API report prefill and generation speed. In API responses, `timings.prefill_tok_s` counts newly processed input tokens and `timings.tok_s` excludes the first output token.

## Memory

CUDA context presets. The reply budget includes reasoning.

| Preset | Context slots | Max input with 16,384 reserved for output | Prompt prefix reuse |
|---|---:|---:|---|
| `64k` | 65,536 | 49,136 | Yes |
| `256k` | 262,144 | 245,744 | Yes |
| `512k` | 524,288 | 507,888 | Yes, with checkpoints |
| `1m` | 1,048,576 | 1,032,176 | Yes, with checkpoints |

The experimental `512k` and `1m` presets reuse the previous request in the same server process. IQ3_S can also reuse the generated reply on an exact continuation. Packed INT4 reads the reply again from a prompt checkpoint to preserve rounding. After an edit it resumes at a saved position before the change. Always send the full conversation. Chat formatting counts toward the input length. Speculative decoding reserves another 16 slots.

![Global KV memory on packed INT4 and IQ3_S](../media/muse-memory-en.svg)

`--host-embed` maps the packed input embedding table, including its scales and offsets, from pinned system RAM. This saves 693,428,736 bytes of VRAM. The output projection, remaining layer weights and global KV cache stay on the GPU. Use this flag with packed INT4 only. If the model still runs out of VRAM, try a smaller window.

### Reusing long prompts

At 512K and 1M the engine saves local attention and draft state in system RAM near the end of the prompt and roughly every 32,768 tokens. The maximum storage for these snapshots is 1.85 GiB at 512K with packed INT4, 3.69 GiB at 1M, or 1.28 GiB at 512K and 2.55 GiB at 1M with IQ3_S. These figures exclude weights and other buffers. Snapshots are allocated as needed and their memory is retained until shutdown.

Check `timings.cached_tokens` for the number of input tokens reused and `timings.prefix_bytes` for allocated snapshot storage. A change to the beginning of a document can require a full read. To force a cold read, send `"prefix_cache": false`. In extended mode this also discards the previous entry and skips saving the current one. For a GPU validation see [the runner guide](../../engine/src/glimmer15/runner/README.md#extended-text-context-on-one-gpu).

## Check the context window

Start the server, then run a check from the repository root in another terminal. Use the same preset in both. For a server started with `./muse.sh serve 1m --host-embed`, run the following commands.

```bash
./muse.sh check 1m --input-tokens 4096
./muse.sh check 1m
```

The first command sends a short input. The second fills the available input budget and can take over an hour. [The test](../../engine/src/glimmer15/tests/check_context.py) generates a fresh key, sizes the prompt with the model tokenizer and compares the visible answer with that key.

- `exact` reports a match. The check exits with code 1 on a mismatch.
- `prefill_tok_s` reports the prefill rate for newly processed tokens. `timings.pp_s` is the prefill duration in seconds.
- `timings.tok_s` reports decode speed after the first token. `http_s` includes the full HTTP round trip.

### Check five keys and prompt reuse on CUDA

Start the IQ3_S server above with `1m` and leave it idle until the check.
Run this in another terminal with the same model directory.

```bash
./muse.sh check 1m --reasoning-effort high --check-reuse
```

The check puts random codes at 5%, 25%, 50%, 75% and 95% of the records. It asks for the middle key first, then replaces just the final question four times. Each JSON line reports a result. The first request must start cold. The other four must reuse the document to within 1,024 tokens of the end. Use `--input-tokens 73728` for a shorter check. Restart the server before another reuse check. The check command defaults to `xhigh` unless you specify the effort.

## WSL 2

Experimental Linux setup on Windows. The [native app](https://github.com/niksan/Strata/releases/tag/windows-v0.2.46.4) runs without WSL.

These steps run the `muse.sh` server in Ubuntu. We measured its 512K and 1M presets on Linux. We haven’t tested the fork on WSL.

1. Update the NVIDIA driver in Windows. In [PowerShell as Administrator](https://learn.microsoft.com/en-us/windows/wsl/install), run `wsl --install -d Ubuntu-24.04`. After rebooting, run `wsl -l -v` and check that Ubuntu uses WSL **2**.
2. Open Ubuntu. If `nvidia-smi` lists your GPU, install the [CUDA Toolkit for WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). Keep the GPU driver on the Windows side only.

```bash
cd ~
nvidia-smi
sudo apt update
sudo apt install -y git wget build-essential cmake libssl-dev python3-venv
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update && sudo apt install -y cuda-toolkit-13-3
export PATH="/usr/local/cuda-13.3/bin:$PATH"
nvcc --version
```

In the same Ubuntu shell, follow the [Linux steps](#linux) starting with `git clone`. Start with `64k`. From Windows, [check the server](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-linux-networking-apps-from-windows-localhost) at `http://localhost:18000/health`. WSL limits the amount of pinned system memory available to applications.

## macOS

**Experimental. We haven’t tested this integration on a Mac.** You need Apple Silicon, macOS 15 or later, Git and native arm64 Python 3.10+ with `venv`. Intel Macs and Python under Rosetta are unsupported.

```bash
git clone https://github.com/niksan/Gagarin.git
cd Gagarin
./muse.sh setup
./muse.sh download
./muse.sh chat 64k --reasoning-effort high --prompt 'What is 37 times 19?'
./muse.sh serve 64k --reasoning-effort high
```

The launcher selects Metal automatically. You can skip CUDA and the Strata desktop installer. `setup` verifies the SHA‑256 of the [Strata Glimmer 0.1.91 component](https://github.com/Niko1221/Strata/releases/download/v0.2.39/strata-glimmer-0.1.91-macos-arm64-metal.tar.gz), runs `--version` and installs it inside the checkout. `download` fetches the tokenizer, chat template and [IQ3_S weights with the Q4_K DFlash‑2 draft](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1). The download is about 15.1 GB. Allow additional unified memory for the cache and working buffers.

Once the server is ready, open a second terminal in the checkout and run `./muse.sh check 64k --input-tokens 4096 --reasoning-effort high`. Follow [Connect a client](#connect-a-client) for the API. Look for `timings.mode` set to `metal` in the response.

- Text only, one request at a time. Defaults are `temperature=1.0`, `top_p=0.95` and `top_k=64`. Add `--no-draft` to `chat` or `serve` to save memory.
- Start with `64k`. You can request `512k` or `1m`, but the usable context depends on available memory. `--max-tokens 0` can allocate space for the entire window up front.
- Metal manages its own cache and may reread an edited prompt. CUDA checkpoints, packed INT4, `--host-embed`, `--cvec` and `--serial-sampling` are unavailable here.

## Scope and credits

Gagarin builds on [Alexey Fateev’s Ampere implementation at bf172658f](https://github.com/niksan/Gagarin/commit/bf172658fe448c9697a03ee63ec41270eeee2924) and [Niko1221/Strata](https://github.com/Niko1221/Strata). [Meta's model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) describes long-context support. The upper limit here comes from `max_position_embeddings` in the text model configuration.

On CUDA, contexts above 256K require one GPU and DFlash‑2. Both packed INT4 with q4 KV and GGUF with INT8 KV support up to 1M. Multi-GPU and offline plans retain the earlier cap. The stock desktop app and `strata launch` do not select this backend. The [niksan Windows build](https://github.com/niksan/Strata/releases/tag/windows-v0.2.46.4) supports IQ3_S up to 512K. The original Qwen code is also in this repository.

[Runner reference](../../engine/src/glimmer15/runner/README.md) · [Glimmer manual and upstream benchmarks](../../GLIMMER.md) · [Qwen4 guide](../../QWEN.md) · [Engine license](../../engine/src/glimmer15/LICENSE)
