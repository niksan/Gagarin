<p align="center"><img src="../media/models/qwen.svg" width="56" height="56" alt="Qwen4-35B-A3B"></p>
<h1 align="center">Qwen4-35B-A3B</h1>
<p align="center"><b>UD-IQ4_XS</b> &nbsp; · &nbsp; DFlash-2 &nbsp; · &nbsp; INT8 KV &nbsp; · &nbsp; 512K</p>
<p align="center"><a href="../../README.ru.md#модели">← Все модели</a> · <a href="#замеры">Замеры</a> · <a href="#установка">Установка</a> · <a href="#ampere">Ampere</a> · <a href="../gagarin/model-runs.ru.md">Методика</a> · <a href="qwen4-35b-a3b.md">English</a></p>

## Замеры

В двух прогонах префилл составил **2 421 ток/с**, генерация — **277,9 ток/с**. При окне 512K в видеопамяти разместились 7 779 из 10 240 экспертов в первом прогоне и 7 963 во втором. Остальные эксперты находились в оперативной памяти.

![512K — префилл 2 421, генерация 277,9 ток/с](../media/benchmarks/qwen4.ru.svg)

RTX 3090 24 ГБ, Ryzen 5 3600, 32 ГБ ОЗУ, Ubuntu 26.04, CUDA 13.4. Перед каждым из двух прогонов `common-3` сервер запускали заново и отправляли один прогревочный запрос. Режим high, температура 0,6, seed 42. На всех измеренных запросах кеш входных токенов был пуст.

| Окно | Запрос | Вход | Выход¹ | Префилл, ток/с | Генерация, ток/с | Пройдено |
|---|---|---:|---:|---:|---:|---:|
| 512K | Планировщик `algo03` | 764 | 1 144 / 1 264 | 1 745 | 255,6 | 2/2 |
| 512K | Сравнение записей `algo08` | 688 | 2 663 / 1 624 | 1 911 | 294,3 | 2/2 |
| 512K | LongBench v2 `a07` | 27 726 | 98 / 927 | 2 464 | 270,3 | 2/2 |
| **512K** | **Все три** | **29 178** | **3 905 / 3 815** | **2 421** | **277,9** | **6/6** |

¹ Количество токенов указано за один прогон с учётом рассуждений. Если длины различаются, значения приведены в порядке прогонов. Скорость рассчитана по сумме токенов и сумме времени этапа за оба прогона. Шесть проверок относятся к трём разным запросам.

[Замеры по запросам в CSV](../gagarin/qwen4-rtx3090.csv) · [Подсчёт скорости и проверка ответов](../gagarin/model-runs.ru.md)

### Длинные рассуждения и Python

По одному прогону восьми сложных задач с уровнем рассуждений `high` без отдельного ограничения длины ответа. Две задачи на алгоритмы взяты из второго прогона выше. Незавершённые ответы считаются ошибками. Длина выхода включает рассуждения.

| Окно | Пройдено | Выход, токены | Рассуждения¹ | Префилл, ток/с | Генерация, ток/с | Время, с |
|---|---:|---:|---:|---:|---:|---:|
| 512K | 8/8 | 55 482 | 44 925 | 1 701 | 276,6 | 204,7 |

¹ Число токенов по счётчику сервера.

<details><summary>Отдельные задачи и длины ответов</summary>

| Окно | Задача | Вход | Выход | Рассуждения¹ | Генерация, ток/с | Результат |
|---|---|---:|---:|---:|---:|---|
| 512K | `algo03` | 764 | 1 264 | 696 | 259,6 | Зачёт |
| 512K | `algo08` | 688 | 1 624 | 958 | 314,7 | Зачёт |
| 512K | `parse03` | 982 | 13 894 | 11 709 | 289,6 | Зачёт |
| 512K | `parse08` | 1 007 | 7 412 | 5 958 | 268,8 | Зачёт |
| 512K | `biz03` | 647 | 4 837 | 3 329 | 281,1 | Зачёт |
| 512K | `biz08` | 847 | 13 036 | 11 533 | 277,8 | Зачёт |
| 512K | `web03` | 762 | 7 739 | 6 377 | 267,3 | Зачёт |
| 512K | `web08` | 997 | 5 676 | 4 365 | 259,2 | Зачёт |

[Описание задач](../gagarin/test-suites.md#python). В CSV есть также время префилла.

</details>

### Длинный ввод

Диалог `d01` из LongBench v2 проверяет понимание текста. Ответ не засчитывается при ошибке в выборе варианта или нарушении [формата ответа](../gagarin/test-suites.md#longbench-v2). Отдельный синтетический тест просит найти один ключ в середине списка пронумерованных записей. Поиск одного ключа сам по себе не оценивает качество рассуждений по всему документу.

| Окно | Тест | Вход | Выход | Префилл, ток/с | Генерация, ток/с | Ответ |
|---|---|---:|---:|---:|---:|---|
| 512K | d01 | 121 982 | 8 051 | 2 297 | 252,7 | Не зачтён |
| 512K | Ключ | 522 267 | 25 | 2 190 | 143,0 | Верный |

## Ampere

**Обновление профиля Ampere.** Основная таблица этого раздела отражает замеры до включения `STRATA_KV_PREFETCH=1`. Теперь движок заранее загружает KV следующего слоя в отдельном потоке CUDA. На входе 522 267 токенов префилл ускорился с 3 664 до 4 354 ток/с (**+18,8%**). В двух парах A/B и B/A время сократилось со 142,73 и 142,32 с до 119,99 и 119,93 с. Во всех четырёх случаях ключ найден. В дополнительной серии `extended-10` совпали хеши всех десяти ответов с рассуждениями. Восемь решений Python прошли проверку в обоих режимах, `d01` не зачтён в обоих. [Замеры по запросам](../gagarin/qwen4-kv-prefetch.csv).

В отдельном [профиле 512K](../gagarin/qwen4-ud-iq4-xs-512k-ampere.json) используются те же UD-IQ4_XS, DFlash-2 и HTTP-сервер Gagarin. [Скрипт](../../tools/qwen4/build-ampere.sh) собирает [бэкенд Qwen4](https://github.com/Niko1221/Strata/tree/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/engine) под SM86 в отдельном каталоге по лицензии MIT и применяет [изменение префилла Gagarin](../../tools/qwen4/short-prefill.patch). Для одного клиента на холодном вводе до 1 024 токенов используются блоки до 512 токенов, на длинных запросах — до 4 096. На GPU остаются 131 072 позиции KV-кеша. Под весь кеш в оперативной памяти закреплено 5,16 ГиБ. На тестовой RTX 3090 в VRAM поместились все 10 240 экспертов.

| Набор | Пройдено | Всего на входе | Всего на выходе | Префилл, ток/с | Генерация, ток/с | Время, с |
|---|---:|---:|---:|---:|---:|---:|
| Два прогона `common-3` | 6/6 | 58 356 | 11 894 | 6 044 | 349,7 | 43,74 |
| Восемь задач Python | 8/8 | 6 694 | 56 856 | 1 900 | 311,6 | 186,08 |
| LongBench v2 `d01` | 0/1 | 121 982 | 13 319 | 5 335 | 268,4 | 72,62 |
| Ключ | 1/1 | 522 267 | 25 | 3 671 | 157,9 | 142,76 |

На рассуждения в задачах Python ушло 45 583 токена. Возврат к коротким блокам позволил пройти `biz08`, где при фиксированном размере 4 096 проверка не прошла. Ответ с ключом слишком короток для оценки длительной генерации. [Методика](../gagarin/model-runs.ru.md) совпадает с основной серией. В восемь задач Python включены две задачи из второго прогона. [CSV по каждому запросу](../gagarin/qwen4-ampere-rtx3090.csv).

Сначала подготовьте веса UD-IQ4_XS по инструкции ниже. Остановите сервер, активируйте окружение проекта и используйте Ninja с CUDA 13.4. Исходная сборка доступна через прежний профиль.

```bash
bash tools/qwen4/build-ampere.sh
./gagarin qwen4 --profile ampere --port 8081
```

## Установка

Пройдите [общую установку](../../README.ru.md#установка) и выполните команды ниже из корня Gagarin с активным виртуальным окружением.

[ISTA-DASLab · GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth · Dynamic](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Источники весов](../../QWEN.md#weight-sources) · [IQ3_S · 32K](../gagarin/qwen4.json)

### UD-IQ4_XS · 512K (проверенный профиль)

Скачайте оба шарда из проверенной [ревизии Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS) и [драфтер RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Загрузка займёт около 33 ГБ, подготовленные файлы — ещё около 21 ГБ. [Профиль 512K](../gagarin/qwen4-ud-iq4-xs-512k.json) использует отдельный каталог для trunk и pack, чтобы не смешать их с IQ3_S.

```bash
cmake -S engine -B build/qwen4 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64
cmake --build build/qwen4 --target strata -j3

hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --local-dir models/qwen4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision e2d573467f835d61d460885e34eb2b0fdd52f187 \
  model.safetensors config.json --local-dir models/qwen4/dflash2

python terminal/tools/dflash2_pack.py models/qwen4/dflash2/model.safetensors \
  models/qwen4/dflash2/config.json models/qwen4/dflash2-q4_0-sel4.pack \
  --q4_0 --q4_0-selector
python terminal/tools/qwen4_split_gguf.py \
  --gguf models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out models/qwen4/UD-IQ4_XS/trunk40.gguf
python terminal/tools/iq_pack.py --gguf models/qwen4/UD-IQ4_XS/trunk40.gguf \
  --out models/qwen4/UD-IQ4_XS/pack --compat-bf16
./gagarin qwen4 --profile builtin --port 8081
```

В этой сборке возможно предупреждение RoPE о 262 144 токенах. [Резервное значение в движке](../../engine/include/strata/kernels/rope_scaling.hpp) отличается от 1 048 576 позиций в метаданных исходного и подготовленного GGUF и в [карточке Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B). В замерах параметры вращения позиций оставлены штатными.

<details><summary><b>Другой вариант · GSQ-RCO IQ3_S · 32K</b></summary>

Скачайте модель IQ3_S у ISTA-DASLab, таблицу IQ4_NL у Unsloth и [драфтер DFlash-2 у RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Второй файл Unsloth содержит только таблицу n-gram. Профиль экспертов уже в репозитории. Загрузка займёт около 28,9 ГБ, подготовка модели потребует ещё 18 ГБ.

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

Для готовой модели передайте свой файл через `--config`. Используйте trunk и pack от одной и той же версии весов. По умолчанию профиль читается из `~/.config/gagarin/qwen4.json`.

</details>

## Повторить замер

Во втором терминале с [подготовленными наборами](../gagarin/test-suites.md) выполните

```bash
source .venv/bin/activate
python tools/bench/gagarin_cases.py common-3 --model qwen4 --port 8081 --run build/results/qwen4-A1
python tools/bench/gagarin_cases.py common-3 --grade build/results/qwen4-A1
```

Прогрев, второй прогон и длинные запросы описаны в [протоколе измерений](../gagarin/model-runs.ru.md).

[← Все модели](../../README.ru.md#модели) · [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.ru.md) · [Mistral 5 NemoChonk Nano](mistral-5-nano-95b.ru.md)
