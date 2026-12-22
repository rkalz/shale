#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TC="$ROOT/toolchain"
mkdir -p "$TC"

# 1. Microsoft DirectX-Headers v1.621.0 (shared with Windows; includes wsl/winadapter.h)
if [ ! -f "$TC/DirectX-Headers-1.621.0/include/directx/d3d12.h" ]; then
    echo "[FETCH] DirectX-Headers v1.621.0"
    curl -L --fail --retry 3 "https://github.com/microsoft/DirectX-Headers/archive/refs/tags/v1.621.0.tar.gz" -o "$TC/dxheaders.tar.gz"
    tar -xzf "$TC/dxheaders.tar.gz" -C "$TC"
    rm -f "$TC/dxheaders.tar.gz"
else
    echo "[OK] DirectX-Headers v1.621.0 already present"
fi

# 2. Microsoft DirectX Shader Compiler (Linux x86_64) v1.10.2611
if [ ! -x "$TC/dxc-linux/bin/dxc" ]; then
    echo "[FETCH] DXC Linux v1.10.2611"
    mkdir -p "$TC/dxc-linux"
    curl -L --fail --retry 3 "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.10.2611/linux_dxc_2026_11_25.x86_x64.tar.gz" -o "$TC/dxc-linux.tar.gz"
    tar -xzf "$TC/dxc-linux.tar.gz" -C "$TC/dxc-linux"
    rm -f "$TC/dxc-linux.tar.gz"
else
    echo "[OK] DXC Linux v1.10.2611 already present"
fi

echo "[DONE] WSL2/Linux toolchain ready in $TC"
g++ --version | head -n 1
LD_LIBRARY_PATH="$TC/dxc-linux/lib" "$TC/dxc-linux/bin/dxc" --version
