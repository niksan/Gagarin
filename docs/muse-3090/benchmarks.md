[← Home](../../README.md) · **English** · [Русский](benchmarks.ru.md)

# Muse on one RTX 3090 with Linux

[IQ3_S command](guide.md#cuda-optimizations) · [1M retrieval](README.md) · [GGUF comparison](gguf-256k.md)

## 40 coding tasks

With the linked IQ3_S command, niksan/Strata was **71.07% faster at decode** and **64.68% faster at prefill** than [official Strata 0.2.42](https://github.com/Niko1221/Strata/releases/tag/v0.2.42). The 512K setting is the window size. The coding prompts used 620–1,143 tokens.

![Decode and prefill on one RTX 3090, in tok/s. Official Strata 0.2.42 reached 121.54 and 1,318.37. The previous build reached 191.85 and 1,991.97. The optimized fork reached 207.93 and 2,171.16. All three passed 40/40 tasks.](../media/muse-coding-en.svg?v=20261225-20793)

<details>
<summary>Measurements and method · gains relative to official Strata 0.2.42</summary>

| Build | Decode, tok/s | Prefill, tok/s | Total response time | Passed |
|---|---:|---:|---:|---:|
| Official Strata 0.2.42 | 121.54 | 1,318.37 | 37 min 09 s | 40/40 |
| niksan/Strata [24d922c2](https://github.com/niksan/Strata/tree/24d922c2428e134f17bbe7e110ee17f02d293681) | 191.85 (+57.84%) | 1,991.97 (+51.09%) | 23 min 45 s | 40/40 |
| **niksan/Strata optimized** | **207.93 (+71.07%)** | **2,171.16 (+64.68%)** | **21 min 55 s** | **40/40** |

We sent the same 40 prompts to each build on one RTX 3090 with IQ3_S weights, a Q4_K DFlash‑2 draft, a 512K window, one client, high reasoning, temperature 1.0, top‑p 0.95, top‑k 64 and seed 42. Every request started with zero cached tokens and no separate output limit. Official Strata selected `Q4_1` for global KV. Both fork runs used INT8 KV. Prompt lengths after formatting were 620–1,132 tokens on official Strata and 631–1,143 on the fork.

The first two rows use results recorded earlier on the same card. The previous fork used `--draft-pair-scale 0.5 --draft-tree --fast-prefill`. Both fork runs produced identical answers and reasoning, with 270,161 output tokens and 54,875 DFlash‑2 rounds each. Official Strata generated 267,897 tokens. Each solution passed the tests under 16 different Python hash seeds.

For each stage we divided total tokens by total time. Official Strata counts the first output token in decode. The fork excludes it. Gains use unrounded rates. Total response time is the sum of client request times, excluding model loading and grading.

**Same-build check.** To isolate the effect of the two new flags, we also ran four full tasks twice on the same binary. Decode went from 201.65 to 207.30 tok/s and prefill from 2,016.08 to 2,074.78 tok/s. All 22,434 output token IDs matched. GPU clocks and other run conditions also affect the difference between the two 40-task runs.

[Aggregate counters (CSV)](coding-40.csv) · [Per-task measurements (CSV)](coding-40-tasks.csv)

</details>

<details>
<summary>DFlash‑2 and serial sampling · two short prompts</summary>

On the same RTX 3090, we warmed up each mode and measured one uncached request per prompt with the settings above. Serial sampling and DFlash‑2 produced identical token IDs on both prompts.

| Prompt | Output tokens | Serial, tok/s | DFlash‑2, tok/s |
|---|---:|---:|---:|
| Count from 1 to 50 | 604 | 54.53 | 366.81 |
| Python function | 826 | 54.24 | 209.18 |

Speed varies with the prompt. [Reproduce the check](../../engine/src/glimmer15/runner/README.md#tree-verification-and-wide-prompt-tails)

</details>

## Prefill and cache reuse at 512K

We asked Muse to find a key in the same long document, once per build with an empty cache. All three found it. The optimized fork read 507,888 tokens in **6 min 14 s**. Official Strata read the same text in **10 min 18 s**. The chat templates account for the 11-token difference.

![Cold prefill near 512K. Official Strata 0.2.42 read 821.16 tok/s, the previous fork 1,257.10 tok/s and the optimized fork 1,357.48 tok/s.](../media/muse-window-en.svg?v=20261225-20793)

We also measured **time to the first token** on three documents of about 131,000 tokens each. The table shows medians in seconds, including the first reasoning token. All three builds returned the correct key on all 12 requests.

| Request | Official 0.2.42 | Fork 24d922c2 | Optimized fork |
|---|---:|---:|---:|
| Open a new document | 100.074 | 75.621 | **66.920** |
| Continue the conversation | **0.543** | 0.582 | 0.546 |
| Replace the final question | **0.362** | 0.530 | 0.492 |
| Edit a record inside the document | 99.811 | 40.976 | **36.394** |

When only the question changed, official Strata processed just 14 new tokens. After an edit inside the document it reread the entire input. The fork reused 32,768–65,536 tokens from checkpoints.

[Cold prefill measurements (CSV)](retrieval-512k.csv) · [Cache measurements (CSV)](cache-512k.csv)

## 1M context

**Earlier IQ3_S test at 1M with prompt reuse.** The first request with 1,032,176 input tokens took 19 min 43 s. Prefill averaged 876.42 tok/s. After changing only the question at the end, median time to the complete reply was 5.75 seconds. The model returned 5 of 5 random codes exactly. [All five requests and memory use](README.md)
