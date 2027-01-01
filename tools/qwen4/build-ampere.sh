#!/usr/bin/env bash
# Build the optional Qwen4 engine in build/qwen4-ampere. Keep Gagarin's server.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
exec python3 "$root/tools/backends/build.py" qwen4-ampere "$@"
