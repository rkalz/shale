#!/bin/sh
# Build the freestanding WebAssembly engine -> build/web/shale.wasm
# Needs clang with the wasm32 target and wasm-ld (e.g. `brew install lld`).
# Env: WASM_LD=/path/to/wasm-ld  CLANG=clang  WASM_SIMD=0|1 (default 1)
set -e
cd "$(dirname "$0")/../.."
mkdir -p build/web
WASMLD="${WASM_LD:-$(command -v wasm-ld || true)}"
if [ -z "$WASMLD" ]; then
  for p in /opt/homebrew/opt/lld/bin/wasm-ld /opt/homebrew/opt/lld@*/bin/wasm-ld /usr/local/opt/lld/bin/wasm-ld; do
    [ -x "$p" ] && WASMLD="$p" && break
  done
fi
[ -n "$WASMLD" ] || { echo "wasm-ld not found (set WASM_LD)"; exit 1; }
CLANG="${CLANG:-clang}"
FLAGS="-O3 -Wall -Wextra -Werror --target=wasm32 -nostdlib -ffreestanding -fno-builtin -mbulk-memory"
[ "${WASM_SIMD:-1}" = 1 ] && FLAGS="$FLAGS -msimd128"
# shellcheck disable=SC2086
$CLANG $FLAGS -fuse-ld="$WASMLD" -Wl,--no-entry -Wl,--export-dynamic -Wl,--allow-undefined \
  -Wl,--initial-memory=1048576 -Wl,-z,stack-size=65536 \
  -o build/web/shale.wasm src/backends/wasm/wasm_engine.c
ls -l build/web/shale.wasm

# tokenizer: the unmodified src/core/bpe.c + a tiny libc shim (src/backends/wasm/libc)
$CLANG -O2 -Wall -Wextra -Werror --target=wasm32 -nostdlib -ffreestanding -nostdlibinc -fno-builtin \
  -isystem src/backends/wasm/libc -Isrc -DSIL_NO_OPENCL -DSIL_NO_X86_SIMD -DSIL_SINGLE_THREAD \
  -fuse-ld="$WASMLD" -Wl,--no-entry -Wl,--export-dynamic -Wl,--initial-memory=1048576 -Wl,-z,stack-size=65536 \
  -o build/web/shale_bpe.wasm src/backends/wasm/wasm_bpe.c src/backends/wasm/libc/wasm_libc.c src/core/bpe.c
ls -l build/web/shale_bpe.wasm
