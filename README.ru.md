<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/gagarin-wordmark-dark.svg">
    <img src="docs/media/gagarin-wordmark-light.svg" width="430" alt="Gagarin">
  </picture>
</p>
<h3 align="center">Локальный запуск языковых моделей на одной RTX 3090</h3>
<p align="center"><a href="#о-проекте">О проекте</a> · <a href="#установка">Установка</a> · <a href="#модели">Модели</a> · <a href="#api">API</a> · <a href="#замеры">Замеры</a> · <a href="#оборудование">Оборудование</a></p>
<p align="center">
  <img src="docs/media/gagarin-nvidia.svg" alt="NVIDIA SM 86">
  <img src="docs/media/gagarin-cuda.svg" alt="CUDA 13.4">
  <img src="docs/media/gagarin-linux.svg" alt="Linux x86_64">
  <a href="LICENSE"><img src="docs/media/gagarin-license.svg" alt="MIT License"></a>
</p>
<p align="center"><a href="README.md">English</a> · <b>Русский</b></p>

**Запускайте Muse Glimmer 1.5 30B или Qwen4-35B-A3B локально на видеокарте с 24 ГБ памяти.** Gagarin работает с весами GGUF, поддерживает DFlash-2 и предоставляет совместимый с OpenAI API для чата. Профили по умолчанию запускаются командами `./gagarin muse` и `./gagarin qwen4`.

## О проекте

- **Большие документы.** Muse запускается с окном 512K и кешем INT8 KV. Если меняете вопрос к одному и тому же документу, добавьте `--cache-prompt-ids`.
- **Два профиля Qwen4.** Первый шард GSQ-RCO IQ3_S занимает 15,47 ГиБ, UD-IQ4_XS — 19,11 ГиБ. Таблица n-gram на 10,73 ГиБ подходит для обоих вариантов.
- **Замеры на реальных запросах.** На трёх примерах LongBench v2 и двух задачах Python скорость Muse составила **2 096 ток/с на входе** и **246,4 ток/с при генерации**. [Методика](#замеры)

## Установка

На Linux x86_64 установите [зависимости для сборки](#оборудование) и один раз выполните команды ниже. Затем соберите движок для выбранной модели.

```bash
git clone https://github.com/niksan/Gagarin.git gagarin
cd gagarin
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r terminal/requirements.txt tokenizers==0.22.2 huggingface_hub
```

## Модели

Раскройте нужную модель, чтобы выбрать веса и скопировать команды. Для Muse и Qwen4 есть запуск через `./gagarin`. При смене модели на одной карте остановите предыдущий сервер через Ctrl+C.

Для остальных языковых моделей доступен [CLI Strata](docs/TERMINAL_LAUNCH.md). Команды с `--plan` проверены без сети. Сверьте требования к памяти и диску, затем замените `--plan` на `--yes --no-tui`, чтобы скачать компоненты и запустить модель. Полный инференс проверен на Muse и Qwen4.

<details><summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse Glimmer 1.5 30B</b></summary>

**[Веса](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata)** · [Условия использования](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [Память и контекст](docs/muse-3090/guide.ru.md#память)

Соберите движок для SM86.

```bash
cmake -S engine/src/glimmer15 -B build/muse -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DGLIMMER_GGUF=ON
cmake --build build/muse --target runner -j3
```

Для текстового чата скачайте целевую модель, драфтер и токенизатор (около 15,1 ГБ). Если оба GGUF и папка токенизатора `packed-int4/` уже лежат рядом, пропустите загрузку и передайте их общий каталог через `--model-dir`.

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

Каталог по умолчанию — `~/.local/share/gagarin/muse`. Для окна 128K добавьте `--max-ctx 131072`. Для [обработки изображений на CPU](engine/src/glimmer15/runner/README.md) нужны дополнительные веса и пакеты Python.

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

**[Веса GSQ-RCO](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)** · [Unsloth Dynamic](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF) · [Профиль сервера](docs/gagarin/qwen4.json)

Соберите движок Qwen4. Для совместимости исполняемый файл сохранил имя `strata`. В примере для IQ3_S загрузка занимает около 28,4 ГБ, подготовленные файлы — ещё около 18 ГБ.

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

Для готовой модели передайте свой файл через `--config`. Используйте trunk и pack от одной и той же версии весов. По умолчанию профиль читается из `~/.config/gagarin/qwen4.json`.

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next 125B-A6B</b></summary>

**[О модели](docs/MODELS.md#qwen38-flash-next)** · [Веса](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)

Два шарда GGUF, включая таблицу n-gram на SSD. В каталоге также есть сборки Unsloth, Gyro и NVFP4.

```bash
python terminal/strata.py launch --plan --family qwen --model Q2_0
```

Другие сборки Flash-Next выбираются отдельными параметрами.

```bash
python terminal/strata.py launch --plan --family unsloth --model UD-IQ4_XS
python terminal/strata.py launch --plan --family gyro --model Gyro-S
python terminal/strata.py launch --plan --family nvfp4 --model NVFP4
```

Для NVFP4 нужна видеокарта NVIDIA. [OrcaRouter IQ3_XXS](docs/ORCA.md) требует ручной конвертации.

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>UkisAI Swift 1.5</b></summary>

**[О модели](docs/MODELS.md#swift-15)** · [Веса](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)

Дообученная Flash-Next. Собственные веса и проектор изображений.

```bash
python terminal/strata.py launch --plan --family swift --model IQ2_XS
```

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>ISTA-DASLab Flash-Next Coder</b></summary>

**[О модели](docs/MODELS.md#coder)** · [Веса](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)

256 из 512 экспертов на слой. Ориентир — 32 ГБ системной памяти.

```bash
python terminal/strata.py launch --plan --family coder --model IQ1_M
```

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**[О модели](docs/QWEN36.md)** · [Веса](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)

GGUF Unsloth со встроенным MTP, гибридное выполнение на GPU и CPU.

```bash
python terminal/strata.py launch --plan --family qwen36 --model UD-Q4_K_XL
```

</details>
<details><summary><img src="docs/media/models/ornith.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**[О модели](docs/MODELS.md#ornith-15-35b-a3b)** · [Веса](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF)

GGUF Ornith AI с MTP для той же архитектуры.

```bash
python terminal/strata.py launch --plan --family ornith --model Q4_K_M
```

</details>
<details><summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash 220B-A12B</b></summary>

**[О модели](docs/MODELS.md#tencent-hy4-flash)** · [Веса](https://huggingface.co/strata-engine/Hy4-Flash-Strata) · [GGUF](docs/hy4-flash/README.md)

Отдельный движок `strata-hy4` и шард Engram 67,6 ГБ. Для [GGUF](docs/hy4-flash/README.md) передайте `--model-path` и первый из двух шардов.

```bash
python terminal/strata.py launch --plan --family hy4-flash --model SQ-64
```

Для локального GGUF AngelSlim укажите первый шард.

```bash
python terminal/strata.py launch --plan --family hy4-flash --model-path /path/to/first.gguf
```

</details>
<details><summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" width="22" alt="" align="middle"></picture> &nbsp;<b>Thinking Machines Inkling-2-Mini</b></summary>

**[О модели](docs/MODELS.md#inkling-2-mini)** · [Веса](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

`strata-inkling`, нативный формат SQ или совместимый GGUF. Доступен DFlash-2.

```bash
python terminal/strata.py launch --plan --family inkling-2-mini --model SQ-15
```

</details>
<details><summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>inclusionAI Ling-3.2-Air 104B-A7.4B</b></summary>

**[О модели](terminal/strata_control/ling32_family.py)** · [Веса](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata) · [CMake](engine/src/ling32/CMakeLists.txt)

`strata-ling32`, основной файл 86,85 ГБ и отдельные файлы для MTP и изображений.

```bash
python terminal/strata.py launch --plan --family ling-3.2-air --model SQ-96
```

</details>
<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen-Image-2.1-Turbo</b></summary>

**[Генерация изображений](docs/IMAGES.md)** · [Hugging Face](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) · `POST /v1/images/generations`

Для генерации изображений используется внешняя программа `sd-cli` из stable-diffusion.cpp. Следующая команда подключает её к готовому профилю сервера.

```bash
python terminal/tools/image/install.py --config /path/to/profile.json
```

</details>

## API

Для Muse используйте `http://127.0.0.1:8080/v1` и имя `muse-glimmer`. В примере Qwen4 порт — `8081`, имя модели — `qwen4-35b-a3b`. Текущую модель можно проверить запросом `GET /v1/models`.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"17 + 25?"}],"temperature":0}'
```

## Замеры

![Muse на RTX 3090. Префилл 2 096 ток/с, генерация 246,4 ток/с, запуск движка 6,95 с.](docs/media/gagarin-ru.svg)

[Движок первой сборки Gagarin](https://github.com/niksan/Gagarin/commit/5e037986b2cf292c20b9de53e38feb659ea79e66) дважды прошёл набор с DFlash-2 без повторного использования префикса. За проход обработано 165 824 входных токена и сгенерировано 10 084 токена. Самый длинный ввод — 117 374 токена. **512K — настроенная ёмкость окна.** Время запуска — медиана четырёх стартов с прогретым файловым кешем.

| Задания Muse | Всего | Решено |
|---|---:|---:|
| LongBench v2 | 3 | 1 |
| Python | 2 | 2 |

Эти пять заданий позволяют сравнить скорость на одинаковой нагрузке. Для оценки качества всей модели выборка слишком мала. [Измерения по запросам](docs/gagarin/muse-3090.csv) · [Методика](docs/gagarin/benchmarks.md#русский) · [Прежние тесты Strata](docs/muse-3090/benchmarks.ru.md)

## Оборудование

Проверено на Ubuntu 26.04, RTX 3090 24 ГБ, Ryzen 5 3600 и 32 ГБ RAM с CUDA 13.4. Для сборки нужны совместимый драйвер NVIDIA, CUDA Toolkit 13 с `nvcc`, Git, CMake 3.20+, компилятор C++20 с OpenMP, заголовки OpenSSL и Python 3.12 с `venv`.

## Сведения о проекте

Gagarin — самостоятельный проект на основе [niksan/Strata](https://github.com/niksan/Strata), [alesha-pro/Strata](https://github.com/alesha-pro/Strata) и [Niko1221/Strata](https://github.com/Niko1221/Strata). Прежние руководства и установщики настольного приложения относятся к Strata. [Лицензия MIT](LICENSE) · [Лицензия Glimmer](engine/src/glimmer15/LICENSE) · [Сторонние компоненты](notices/)
