[English](README.md) · **Русский** · [Тесты на Linux](docs/muse-3090/benchmarks.ru.md)

[![Strata для Muse Glimmer 1.5 30B на RTX 3090. На Linux с IQ3_S решены 40 из 40 задач, скорость генерации 207,93 ток/с.](docs/media/muse-3090-ru.svg?v=20261225-20793)](docs/muse-3090/benchmarks.ru.md)

**[Скачать для Windows x64](https://github.com/niksan/Strata/releases/download/windows-v0.2.46.4/Strata-niksan-0.2.46.4-Muse-windows-x64-setup.exe)** · [Linux](#linux) · [macOS](#macos)

**Muse Glimmer 1.5 30B** работает локально на одной RTX 3090 с 24 ГБ памяти. В Windows доступен чат с контекстом до **512K**, в Linux — чат и API до **1M**.

## Быстрый запуск

### Windows x64

Нужны WebView2 и драйвер NVIDIA 580 или новее. WSL и CUDA Toolkit не нужны. Установщик Strata Desktop 0.2.46.4 не подписан. [SHA-256](https://github.com/niksan/Strata/releases/download/windows-v0.2.46.4/Strata-niksan-0.2.46.4-Muse-windows-x64-setup.exe.sha256) · [Описание релиза](https://github.com/niksan/Strata/releases/tag/windows-v0.2.46.4)

1. Закройте Strata, включая значок в трее, и запустите установщик.
2. Выберите **Meta Muse-Glimmer 1.5 30B → GSQ-RCO IQ3_S → DFlash-2**. Установите компонент Glimmer и оба файла весов (около 15 ГБ). Используйте путь из символов ASCII, например `C:\Models`.
3. Выберите контекст **128K**, **KV Auto** и одно параллельное задание. Отключите «Читать изображения».

При других настройках приложение может выбрать стандартный движок. [Как проверить ускорение](tools/windows-muse-native/README.md#выбор-движка)

### Linux

Для сборки нужны CUDA Toolkit 13, Git, CMake 3.20+, C++20 с OpenMP, заголовки OpenSSL и Python 3.10+ с `venv`. Команды ниже скачивают **packed INT4** с DFlash-2 (около 17,8 ГБ).

```bash
git clone https://github.com/niksan/Strata.git Strata-Muse
cd Strata-Muse
./muse.sh setup
./muse.sh download
./muse.sh serve 64k
```

Когда появится `Serving on`, подключите OpenAI-совместимый клиент к `http://127.0.0.1:18000/v1`. Имя модели — `muse-glimmer`. Для чата в терминале замените последнюю команду на `./muse.sh chat 64k`.

### macOS

[Запуск на Apple Silicon с Metal](docs/muse-3090/guide.ru.md#macos) экспериментальный. Нужна macOS 15 или новее. На реальном Mac пока не проверяли.

## 40 задач по программированию

На Linux с [IQ3_S и ускорением CUDA](docs/muse-3090/guide.ru.md#iq3_s) модель решила все 40 задач за 21 мин 55 с при окне 512K. Длина запросов составляла от 631 до 1 143 токенов. [Методика и сравнение со Strata 0.2.42](docs/muse-3090/benchmarks.ru.md)

## Подробнее

[Настройка и API](docs/muse-3090/guide.ru.md) · [Память и кеш](docs/muse-3090/guide.ru.md#память) · [Контекст 1M на Linux](docs/muse-3090/README.ru.md) · [WSL 2](docs/muse-3090/guide.ru.md#wsl-2) · [Qwen](QWEN.md)

Форк [alesha-pro/Strata](https://github.com/alesha-pro/Strata) и [Niko1221/Strata](https://github.com/Niko1221/Strata). [Лицензия движка](engine/src/glimmer15/LICENSE) · [Условия использования модели](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
