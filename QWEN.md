# Qwen4-35B-A3B on Gagarin

[Setup and launch](README.md#models) · [Инструкция на русском](README.ru.md#модели) · [Server profile](docs/gagarin/qwen4.json)

## Weight sources

The example uses a 32,768-token window, INT8 KV cache and DFlash-2 on one RTX 3090. The profile keeps all 10,240 experts resident when memory allows. Run the commands in the Qwen4 section of the README from the repository root. They pin these components of [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B).

| Component | Source | Use |
|---|---|---|
| GSQ-RCO IQ3_S | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/57c1c9fe6aeb68330d48cbe970f17e514896ba88) | The first shard contains the model and a separate MTP layer. [The splitter](terminal/tools/qwen4_split_gguf.py) keeps the 40 main layers. |
| IQ4_NL | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ4_XS) | Shard 2 holds the n-gram table shared across the IQ3_S and UD-IQ4_XS profiles. |
| DFlash-2 | [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187) | [The packer](terminal/tools/dflash2_pack.py) converts the draft and selector to Q4_0 locally. |
| Expert ranking | [Bundled STRP file](terminal/data/qwen4_strp_ranks.bin) | The engine reads the load order for 40 layers with 256 experts each. |

## Existing installations

A custom profile can point to your existing files. Always pair the prepared trunk with its own pack and tokenizer. If you have an older layout, keep the same paths in your own JSON file and pass it with `--config`. In particular, `--ple-gguf` can point to your existing IQ4_NL file. The default profile lives in `~/.config/gagarin/qwen4.json`.

```bash
./gagarin qwen4 --config docs/gagarin/qwen4.json --port 8081
```

Check the server from another terminal.

```bash
curl -fsS http://127.0.0.1:8081/v1/models
```

## Historical measurements

The following measurements and engineering notes come from the [original Qwen guide archived in this repository](https://github.com/niksan/Gagarin/blob/9f5014495dfca3085ee9fb60c7e7fade3c0ab221/QWEN.md). They describe Alexey Fateev’s earlier Strata configurations, including multi-GPU and batched runs. Use the Gagarin profile above to reproduce the current single-card setup.

### Benchmarks

<img src="assets/benchmarks-sm86.png" alt="Qwen4-35B-A3B RTX 3090 Throughput" width="100%">

<br>

Measured on **NVIDIA RTX 3090** (stock clocks, no GPU overclock, 10,240/10,240 experts resident, 0% offload, FP32 GDN state, shared `IQ4_NL` n-gram table across all quants):

| Model | GPU Size | 5-Seg PPL ↓ | Solo 1x 3090 *(prose / code / JSON / edit)* | 256K 1x 3090 | Batch 1x 3090 *(c=16 / c=24)* | Batch 2x 3090 *(c=32 / c=48)* |
|---|---:|---:|---|---|---|---|
| **`GSQ-RCO-IQ3_XXS`** ⭐ | **14.03 GB** | **`8.369`** | `265 / 298 / 409 / 1,004` *(JSON-edit `981`)* | **Full `int8`: `264 / 295 / 407 / 952`** | `506 (int8) / 550` | **`967 (int8) / 1,026 tok/s`** |
| `GSQ-RCO-IQ3_S` | 15.11 GB | `8.539` | `260 / 278 / 399 / 954` | Full `int8`: `261 / 278 / 399 / 937` | - | - |
| `UD-IQ4_XS` | 19.00 GB | `8.552` | **`285 / 317 / 393 / 1,039`** | `q4_0`: `241 / 279 / 409 / 937` | **`518 / 581`** | **`970 / 1,072 tok/s`** |
| `UD-Q4_K_XL` *(ref)* | 23.00 GB | `8.538` | 2x 3090 256K `int8`: `243 / 284 / 439 / 519` | needs 2x 3090 | - | - |

- **Cold prefill (1x RTX 3090, `UD-IQ4_XS`):** `pp2048` **4,075 tok/s** (`+63%` vs `0.2.25`), `pp8192` **5,057 tok/s** (`+68%`).
- **Control vector (`qwen4-35b-a3b-cvec-nht.gguf:1.0`, layers `1..39`, `--cvec-mode project`) on `GSQ-RCO-IQ3_XXS`:** `harmful-train` `62/64 -> 0/64 (0.0%)`, JailbreakBench `67/82 -> 1/82 (1.2%)`, `harmless-train` `0/32 (0.0%)`, zero speed loss.

---

### Technical breakdown

<details>
<summary><strong>Click to expand full kernel & engine engineering list</strong></summary>

<br>

- **Native GSQ-RCO `IQ2/IQ3` & `IQ4_XS` CUDA kernels (`iq_kernels.cu`, `i8_expert.cuh`, `moe_fused_iq.cu`, `moe_sh9_q4.cuh`, `drafting.py`):** unlocked `IQ2_XXS (16)`, `IQ2_XS (17)`, `IQ2_S (22)`, `IQ3_XXS (18)`, `IQ3_S (21)`, and `IQ4_XS (23)` native down kernels in fused prefill, `native_expert_i8`, and `STRATA_MOE_SH9`, plus fixed `q4_lite_draft_mode` so `serve/server.py` keeps DFlash 2 active on GSQ-RCO GGUFs.
- **1,000+ tok/s Continuous Batching (`verify.cpp`, `verify_kernels.cu`, `nv_defaults.cpp`, `replicas.py`):**
  - Self-commit + grouped GDN `QFUSE` (eliminates 30 redundant quantize launches/step at `c=16`).
  - Chunked `GdnGroups` (16-slot chunks) + opt-in `STRATA_BATCH_WIN_MAX=24` unlocking 24-row batch windows per card (**550-581 tok/s** on 1x 3090, **1,026-1,072 tok/s** on 2x 3090).
  - `sm_86` batch defaults (`STRATA_BATCH_SIDE_MIXER=1`, `STRATA_BATCH_QSA_STREAM_OPT=1`, `STRATA_BATCH_SLOT_RUNS=1`) and `sm >= 68` gating for high-SM defaults.
  - Slot-aware replica routing fix in `replicas.py` eliminating `19/13` long-prefix skew (`-> 16/16`).
- **Solo, DFlash 2 & Prefill (`dflash2.cu`, `fused_gr.cu`, `native_mmvq.cu`, `qsa_prompt_attn.cu`, `suffix_drafter.cpp`, `generate.cpp`, `prefill.cpp`):**
  - 0-ULP empty attention-chunk elimination in `dflash2.cu` + `--q4_0-selector` pack (`213 MiB`, `-174 MiB` VRAM).
  - Multi-GPU `--layer-split` DFlash 2 deferred-draft tap gathering fix and `--prefill-head-alias` support with `--draft dflash2`.
  - `SuffixDrafter v5` (6-gram + cursor) combined with lazy JSON/diff shadow drafter (**981 tok/s** on JSON `write_file`, **1,004-1,039 tok/s** on code edits).
  - `w2_3090` `q4_lite` GR down/mid/up kernels, `sm_86` interleaved MMVQ + hoisted `Q8_0`, `BV=8` 1-warp GDN recurrence, `prompt_attn_i8v3` for `G <= 8`, and zero-borrow owned-chunk prefill.
  - Pending residual guard before PLE writes for full control-vector correctness, plus `kGdnQkv` prefill LoRA stride fix (`ssm_conv_channels`).
- **Strict Quality Preservation:** Gated DeltaNet recurrent state remains strictly **FP32** (FP16/BF16 GDN rounding degraded PPL from `8.552` to `8.710`/`8.797` and was rejected).

</details>

---

## Credits

- **Upstream engine:** [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT)
- **Models & drafters:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Community contributors to this fork:** `@aiordanescu`, `@osnoser1`, `@Umnov91`, `@mikhashev`, `@wzhizhi`, `@wolffahrer`, `@memoriaru`, `@TheLeperMessiah`, `@ambu50`
