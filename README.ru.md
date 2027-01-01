# Gagarin

[English](README.md) · [Подготовка Muse](docs/muse-3090/guide.md) · [Подготовка Qwen4](QWEN.md) · [Лицензия](LICENSE)

Gagarin — самостоятельный проект для локального запуска **Muse Glimmer 1.5 30B** и **Qwen4-35B-A3B**. Основная конфигурация — Linux и одна RTX 3090. Имена моделей и протокол движка сохранены для совместимости с клиентами Strata.

## Запуск Muse

Понадобятся Python 3.12, компилятор C++20 с OpenMP, CMake, CUDA Toolkit 13 и заголовки OpenSSL. Выполните в каталоге проекта

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt tokenizers==0.22.2
cmake -S engine/src/glimmer15 -B build/muse -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DGLIMMER_GGUF=ON
cmake --build build/muse --target runner -j3
./gagarin muse --model-dir /путь/к/muse
```

В [каталоге весов](docs/muse-3090/guide.md#iq3_s) нужны папка `packed-int4/`, файл `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` и драфтер `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`. По умолчанию используется `~/.local/share/gagarin/muse`. Включены DFlash-2, INT8 KV, адаптивный префилл и Fast Tree Attention. Ёмкость окна — 524 288 токенов. Уменьшить её можно через `--max-ctx`. Для обработки изображений на CPU нужны дополнительные зависимости и веса.

Адрес API — `http://127.0.0.1:8080/v1`, идентификатор модели — `muse-glimmer`. Флаг `--dry-run` показывает команду без загрузки модели. Для остановки нажмите Ctrl+C.

## Запуск Qwen4

```bash
cmake -S engine -B build/qwen4 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64
cmake --build build/qwen4 --target strata -j3
./gagarin qwen4 --config /путь/к/qwen4.json --port 8081
```

В профиле JSON укажите файл `build/qwen4/strata`, аргументы, рабочий каталог и токенизатор. Профиль по умолчанию — `~/.config/gagarin/qwen4.json`. Для модели нужна соответствующая таблица n-gram. Инструкции по подготовке весов унаследованы от [Strata](QWEN.md).

## История проекта

За основу взят [niksan/Strata](https://github.com/niksan/Strata/tree/9a60cdd5e) с семью дополнительными локальными коммитами до `5e037986b`. В истории сохранён код [Niko1221/Strata](https://github.com/Niko1221/Strata) и [alesha-pro/Strata](https://github.com/alesha-pro/Strata). Ускорения проверяем на одинаковых входах с контролем выходных токенов. Унаследованные инструкции, установщики и результаты замеров Strata относятся к прежним версиям этих проектов.

Сохранены [уведомления о лицензиях](notices/) и [лицензия движка Glimmer](engine/src/glimmer15/LICENSE). У весов моделей свои условия использования.
