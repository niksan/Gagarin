# Muse Glimmer 1.5 on RTX 3090 · January 2027 baseline

[English README](../../README.md) · [Русский](#русский) · [CSV](muse-3090.csv) · [Test suites and commands](test-suites.md)

[Current Muse benchmarks](../models/muse-glimmer-1.5-30b.md) · [Qwen4](../models/qwen4-35b-a3b.md) · [Mistral 5 Nano](../models/mistral-5-nano-95b.md)

![Earlier Muse benchmark on RTX 3090](../media/gagarin.svg)

The banner summarizes two runs of the inference code at [5e037986b](https://github.com/niksan/Gagarin/commit/5e037986b2cf292c20b9de53e38feb659ea79e66), the checked-in baseline for Gagarin. Measured on 1 January 2027 on Ubuntu 26.04, Ryzen 5 3600, 32 GB RAM, one RTX 3090 24 GB and CUDA 13.4. The power limit was 390 W.

The runner used GSQ-RCO IQ3_S weights, DFlash-2 Q4_K, INT8 KV, a 524,288-token window, fast tree attention, adaptive prefill and draft pair scale 0.5. We used one client, high reasoning, temperature 1, top-k 64, top-p 0.95 and seed 42. Each process ran one warmup request before the five measured requests. Prompt reuse was off. The two runs returned the same 10,084 token IDs.

| Input | Tokens in | Tokens out | Result |
|---|---:|---:|---|
| LongBench v2, agent history a07 | 23,371 | 2,067 | D, correct |
| LongBench v2, agent history a02 | 23,492 | 1,696 | A, expected D |
| LongBench v2, dialogue history d01 | 117,374 | 2,070 | B, expected C |
| Python, priority scheduler | 816 | 1,618 | Passed |
| Python, sequence comparison | 771 | 2,633 | Passed |

The [LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2) examples used the full prompts. The short case names are local labels. Python solutions were checked against held-out tests in a network-isolated environment. This is a fixed runtime sample, not the full benchmark.

## Reading the CSV

- `name` identifies the process and `key` identifies the task. `n` is the input length, `count` includes reasoning tokens and `rounds` counts verification steps.
- Prefill throughput is the sum of `n` divided by the sum of `pp_s`. Decode throughput is the sum of `count - 1` divided by the sum of `seconds`. The first token is available after prefill. These engine measurements exclude HTTP, tokenization and startup.
- Startup was measured separately from launching a new runner to its ready signal. With eight OpenMP threads and a warm filesystem cache, four launches took 6.955, 6.939, 6.958 and 6.938 seconds. The median was 6.947 seconds.

## Русский

[Как повторить тесты LongBench v2 и Python](test-suites.md) · [Имена заданий и контрольные суммы](suites.json)

[Новые замеры Muse](../models/muse-glimmer-1.5-30b.ru.md) · [Qwen4](../models/qwen4-35b-a3b.ru.md) · [Mistral 5 Nano](../models/mistral-5-nano-95b.ru.md)

![Ранний замер Muse на RTX 3090](../media/gagarin-ru.svg)

Баннер показывает два прогона кода [5e037986b](https://github.com/niksan/Gagarin/commit/5e037986b2cf292c20b9de53e38feb659ea79e66), который вошёл в первую сборку Gagarin. Измерения выполнены 1 января 2027 года на Ubuntu 26.04, Ryzen 5 3600, 32 ГБ RAM, одной RTX 3090 24 ГБ и CUDA 13.4. Лимит мощности — 390 Вт.

Модель GSQ-RCO IQ3_S, драфтер DFlash-2 Q4_K, INT8 KV, ёмкость окна 524 288 токенов. Включены Fast Tree Attention и Adaptive Prefill. Вес пар — 0,5. Один клиент, режим high, температура 1, top-k 64, top-p 0,95 и seed 42. Перед каждым прогоном выполнялся один прогревочный запрос. Префикс между запросами не переиспользовался. В обоих прогонах совпали все 10 084 выходных ID.

В таблице приведены три полных примера [LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2) с локальными именами и две задачи Python. Ответы по истории агента правильны в одном случае из двух, ответ по истории диалога ошибочен. Оба решения на Python прошли скрытые тесты в изоляции без сети. Пять примеров не заменяют полный бенчмарк.

В [CSV](muse-3090.csv) скорость префилла равна сумме входных токенов `n`, делённой на сумму `pp_s`. Для скорости генерации из длины каждого ответа `count` вычитается первый токен, сумма делится на суммарное время `seconds`. Включены токены рассуждений. HTTP, токенизация и запуск измеряются отдельно.

От запуска процесса до готовности движка с восемью потоками OpenMP и прогретым файловым кешем прошло 6,955, 6,939, 6,958 и 6,938 с. Медиана — 6,947 с.
