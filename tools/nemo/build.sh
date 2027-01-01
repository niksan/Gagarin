#!/usr/bin/env bash
# Build NCX with its matching Strata service in build/nemo.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
exec python3 "$root/tools/backends/build.py" nemo "$@"
