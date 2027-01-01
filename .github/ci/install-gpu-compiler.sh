#!/usr/bin/env bash
# GitHub-hosted Ubuntu 24.04 x86-64 build VMs. Install compiler and BLAS
# packages directly so a Docker registry failure cannot block the checks.
set -euo pipefail

case "${1:-}" in
  12.9|13.0)
    repo=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
    key_url=$repo/3bf863cc.pub
    fingerprint=EB693B3035CD5710E231E123A4B469963BF863CC
    source="$repo /"
    series=${1/./-}
    if [[ $1 == 12.9 ]]; then
      nvcc=12.9.86-1
      blas=12.9.1.4-1
    else
      nvcc=13.0.88-1
      blas=13.0.2.14-1
    fi
    packages=("cuda-nvcc-$series=$nvcc" "cuda-cudart-dev-$series"
              "libcublas-dev-$series=$blas" "libcublas-$series=$blas")
    ;;
  7.2.4)
    key_url=https://repo.radeon.com/rocm/rocm.gpg.key
    fingerprint=CA8BB4727A47B4D09B4EE8969386B48A1A693C5C
    source="https://repo.radeon.com/rocm/apt/$1 noble main"
    packages=(hip-dev rocm-device-libs hipblas-dev rocblas-dev hipblaslt-dev)
    ;;
  *) echo "Unsupported compiler version: ${1:-missing}" >&2; exit 2 ;;
esac

key=$(mktemp)
trap 'rm -f "$key"' EXIT
curl -fsSL --retry 5 --retry-all-errors --connect-timeout 15 --max-time 90 "$key_url" -o "$key"
actual=$(gpg --batch --show-keys --with-colons "$key" |
  awk -F: '$1=="pub"{pub=1} pub && $1=="fpr"{print $10; pub=0}')
if [[ $actual != "$fingerprint" ]]; then
  echo "Unexpected signing key for $source" >&2
  exit 1
fi
keyring=/etc/apt/keyrings/gagarin-gpu.asc
sudo install -m 0644 "$key" "$keyring"
echo "deb [arch=amd64 signed-by=$keyring] $source" |
  sudo tee /etc/apt/sources.list.d/gagarin-gpu.list >/dev/null
if [[ $1 == 7.2.4 ]]; then
  # Prefer AMD's hipcc and rocminfo over the older Ubuntu toolchain.
  printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' |
    sudo tee /etc/apt/preferences.d/gagarin-rocm >/dev/null
fi
apt=(sudo env DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=5)
"${apt[@]}" update -o APT::Update::Error-Mode=any
"${apt[@]}" install -y --no-install-recommends build-essential cmake ninja-build ccache "${packages[@]}"
if [[ $1 == 7.2.4 ]]; then
  echo "/opt/rocm/bin" >> "$GITHUB_PATH"
else
  echo "/usr/local/cuda-$1/bin" >> "$GITHUB_PATH"
fi
