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

**Запускайте Qwen4, Muse Glimmer 1.5 и Mistral 5 NemoChonk Nano на одной RTX 3090.** Gagarin предоставляет локальный OpenAI-совместимый API. После подготовки модели запустите `./gagarin qwen4`, `./gagarin muse` или `./gagarin nemo`.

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

Посмотреть ракету в терминале без загрузки модели можно командой `./gagarin muse --banner`.

Раскройте раздел, чтобы скачать веса и запустить модель. Перед сменой модели на одной видеокарте остановите сервер сочетанием Ctrl+C.

<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

[ISTA-DASLab · GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth · Dynamic](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Источники весов](QWEN.md#weight-sources) · [Профиль сервера](docs/gagarin/qwen4.json)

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

<details><summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse Glimmer 1.5 30B</b></summary>

[ISTA-DASLab · GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Условия использования](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [Память и контекст](docs/muse-3090/guide.ru.md#память)

Соберите движок для SM86.

```bash
cmake -S engine/src/glimmer15 -B build/muse -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DGLIMMER_GGUF=ON
cmake --build build/muse --target runner -j3
```

Скачайте IQ3_S и драфтер Q4_K у ISTA-DASLab, а токенизатор у Meta. Команды загружают около 15,1 ГБ и фиксируют совместимую версию драфтера. Если оба GGUF и каталог `packed-int4/` уже лежат рядом, передайте их общий каталог через `--model-dir`.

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

Каталог по умолчанию — `~/.local/share/gagarin/muse`. Для окна 128K добавьте `--max-ctx 131072`. Для [обработки изображений на CPU](engine/src/glimmer15/runner/README.md) нужны дополнительные веса и пакеты Python.

</details>

<details><summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano 95B-A7B</b></summary>

[Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [ISTA-DASLab · IQ2_XXS](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Strata · DMTP-5](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata)

Экспериментальный текстовый профиль 95B-A7B с окном 32 768 токенов. Для сборки нужны CMake 3.24+, Ninja и CUDA. Скрипт собирает [NCX и соответствующий сервер Strata](https://github.com/Niko1221/Strata/tree/0ad1f3d24c201765f14a0946cff9b4547b2c0daf/engine/src/nemochonk) в отдельном каталоге. Веса, драфтер и токенизатор занимают около 27,3 ГиБ. На 24 ГиБ VRAM часть экспертов остаётся в оперативной памяти.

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

Профиль отводит 10 ГиБ системной памяти под кеш экспертов. Для варианта с 14 ГиБ добавьте `--ram-gib 14` к команде подготовки.

Если файлы уже скачаны, пропустите обе команды `hf download` и передайте их общий каталог через `--model-dir` при подготовке. Скрипт проверяет SHA-256 и сохраняет профиль в `build/nemo/runner.json`. Для своего профиля используйте `./gagarin nemo --config /путь/к/профилю.json`.

</details>

## API

Для Muse используйте `http://127.0.0.1:8080/v1` и имя `muse-glimmer`. В примере Qwen4 порт — `8081`, имя модели — `qwen4-35b-a3b`. В примере для NemoChonk используются порт `8082` и имя `nemochonk-gsq-rco-iq2_xxs`. Текущую модель можно проверить запросом `GET /v1/models`.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"17 + 25?"}],"temperature":0}'
```

## Замеры

Для сравнения сборок используйте [наборы LongBench v2 и Python](docs/gagarin/test-suites.md). Начните с `common-3` для всех трёх моделей.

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

Gagarin — самостоятельный проект на основе [niksan/Strata](https://github.com/niksan/Strata) и [Niko1221/Strata](https://github.com/Niko1221/Strata). Прежние руководства и установщики настольного приложения относятся к Strata. [Лицензия MIT](LICENSE) · [Лицензия Glimmer](engine/src/glimmer15/LICENSE) · [Сторонние компоненты](notices/)
