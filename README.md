**English** · [Русский](README.ru.md) · [Linux benchmarks](docs/muse-3090/benchmarks.md)

[![Strata for Muse Glimmer 1.5 30B on one RTX 3090. Linux with IQ3_S solved 40 of 40 coding tasks at 207.93 tokens/s.](docs/media/muse-3090.svg?v=20261225-20793)](docs/muse-3090/benchmarks.md)

**[Download for Windows x64](https://github.com/niksan/Strata/releases/download/windows-v0.2.46.4/Strata-niksan-0.2.46.4-Muse-windows-x64-setup.exe)** · [Linux](#linux) · [macOS](#macos)

Run **Muse Glimmer 1.5 30B** locally on one 24 GB RTX 3090. Use Strata Desktop on Windows (up to **512K**) or the command line and API on Linux (up to **1M**).

## Quick start

### Windows x64

Install WebView2 and NVIDIA driver 580 or newer. You can skip WSL and the CUDA Toolkit. The Strata Desktop 0.2.46.4 installer is unsigned. [SHA-256](https://github.com/niksan/Strata/releases/download/windows-v0.2.46.4/Strata-niksan-0.2.46.4-Muse-windows-x64-setup.exe.sha256) · [Release notes](https://github.com/niksan/Strata/releases/tag/windows-v0.2.46.4)

1. Quit Strata, including the system tray icon, and run the installer.
2. Select **Meta Muse-Glimmer 1.5 30B → GSQ-RCO IQ3_S → DFlash-2**. Install the Glimmer component and both weight files (about 15 GB). Use an ASCII-only path for the weights.
3. Start with **128K**, **KV Auto** and one parallel request. Turn off image input.

Other settings may select the stock engine. [Check which engine is running](tools/windows-muse-native/README.md#выбор-движка) (in Russian).

### Linux

You need CUDA Toolkit 13, Git, CMake 3.20+, C++20 with OpenMP, OpenSSL headers and Python 3.10+ with `venv`. These commands download **packed INT4** with DFlash-2 (about 17.8 GB).

```bash
git clone https://github.com/niksan/Strata.git Strata-Muse
cd Strata-Muse
./muse.sh setup
./muse.sh download
./muse.sh serve 64k
```

Once you see `Serving on`, connect an OpenAI-compatible client to `http://127.0.0.1:18000/v1` with model ID `muse-glimmer`. To chat in the terminal, replace the last command with `./muse.sh chat 64k`.

### macOS

[Apple Silicon with Metal](docs/muse-3090/guide.md#macos) is experimental and requires macOS 15 or newer. We haven’t tested it on a Mac yet.

## 40 coding tasks

On Linux with [IQ3_S and CUDA optimizations](docs/muse-3090/guide.md#iq3_s), Muse solved all 40 tasks in 21 min 55 s with a 512K window. Inputs ranged from 631 to 1,143 tokens. [Method and comparison with Strata 0.2.42](docs/muse-3090/benchmarks.md)

## More

[Setup and API](docs/muse-3090/guide.md) · [Memory and cache](docs/muse-3090/guide.md#memory) · [1M context on Linux](docs/muse-3090/README.md) · [WSL 2](docs/muse-3090/guide.md#wsl-2) · [Qwen](QWEN.md)

Based on [alesha-pro/Strata](https://github.com/alesha-pro/Strata) and [Niko1221/Strata](https://github.com/Niko1221/Strata). [Engine license](engine/src/glimmer15/LICENSE) · [Model terms](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
