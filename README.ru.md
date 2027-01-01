<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/gagarin-wordmark-dark.svg">
    <img src="docs/media/gagarin-wordmark-light.svg" width="430" alt="Gagarin">
  </picture>
</p>
<h3 align="center">Локальный запуск языковых моделей на одной RTX 3090</h3>
<p align="center"><a href="#о-проекте">О проекте</a> · <a href="#установка">Установка</a> · <a href="#модели">Модели и замеры</a> · <a href="#api">API</a> · <a href="#оборудование">Оборудование</a></p>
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
- **Mistral 5 Nano.** NCX распределяет экспертов модели на 95 млрд параметров между видеопамятью и оперативной памятью. Для длинных документов можно выбрать окно 256K или 512K.

## Установка

На Linux x86_64 установите [зависимости для сборки](#оборудование) и один раз выполните команды ниже. Затем откройте инструкцию для нужной модели.

```bash
git clone https://github.com/niksan/Gagarin.git gagarin
cd gagarin
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r terminal/requirements.txt tokenizers==0.22.2 huggingface_hub
```

## Модели

Раскройте модель, чтобы скопировать команду запуска. На странице каждой модели приведены команды установки, скорость префилла и генерации, а также результаты тестов. Перед сменой модели на одной карте остановите сервер сочетанием Ctrl+C.

<details><summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b> &nbsp; · &nbsp; <a href="docs/models/qwen4-35b-a3b.ru.md#замеры">Замеры ↗</a></summary>

**[Сборка и загрузка весов](docs/models/qwen4-35b-a3b.ru.md#установка)** · [Исходные замеры](docs/gagarin/qwen4-rtx3090.csv) · [Ampere · RTX 3090](docs/models/qwen4-35b-a3b.ru.md#ampere)

UD-IQ4_XS с окном 512K и более компактный IQ3_S с окном 32K. Оба профиля используют DFlash-2.

```bash
./gagarin qwen4 --config docs/gagarin/qwen4-ud-iq4-xs-512k.json --port 8081
```

</details>

<details><summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse Glimmer 1.5 30B</b> &nbsp; · &nbsp; <a href="docs/models/muse-glimmer-1.5-30b.ru.md#замеры">Замеры ↗</a></summary>

**[Сборка и загрузка весов](docs/models/muse-glimmer-1.5-30b.ru.md#установка)** · [Исходные замеры](docs/gagarin/muse-glimmer-rtx3090.csv)

IQ3_S, окно 512K, кеш INT8 KV и DFlash-2.

```bash
./gagarin muse --model-dir models/muse
```

</details>

<details><summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano 95B-A7B</b> &nbsp; · &nbsp; <a href="docs/models/mistral-5-nano-95b.ru.md#замеры">Замеры ↗</a></summary>

**[Сборка и загрузка весов](docs/models/mistral-5-nano-95b.ru.md#установка)** · [Исходные замеры](docs/gagarin/nemochonk-rtx3090.csv)

IQ2_XXS и DMTP-5. В инструкции сравниваются окна 256K и 512K на одной карте.

```bash
./gagarin nemo --port 8082
```

</details>

Посмотреть ракету в терминале без загрузки модели можно командой `./gagarin muse --banner`.

## API

Для Muse используйте `http://127.0.0.1:8080/v1` и имя `muse-glimmer`. В примере Qwen4 порт — `8081`, имя модели — `qwen4-35b-a3b`. В примере для NemoChonk используются порт `8082` и имя `nemochonk-gsq-rco-iq2_xxs`. Текущую модель можно проверить запросом `GET /v1/models`.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"17 + 25?"}],"temperature":0}'
```

## Оборудование

Проверено на Ubuntu 26.04, RTX 3090 24 ГБ, Ryzen 5 3600 и 32 ГБ RAM с CUDA 13.4. Для сборки нужны совместимый драйвер NVIDIA, CUDA Toolkit 13 с `nvcc`, Git, CMake 3.20+, компилятор C++20 с OpenMP, заголовки OpenSSL и Python 3.12 с `venv`.

## Сведения о проекте

Gagarin — самостоятельный проект на основе [niksan/Strata](https://github.com/niksan/Strata) и [Niko1221/Strata](https://github.com/Niko1221/Strata). Прежние руководства и установщики настольного приложения относятся к Strata. [Лицензия MIT](LICENSE) · [Лицензия Glimmer](engine/src/glimmer15/LICENSE) · [Сторонние компоненты](notices/)
