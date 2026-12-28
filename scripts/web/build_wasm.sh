#!/bin/sh
# Build the freestanding WebAssembly engines -> build/web/shale.wasm + shale_mt.wasm + shale_bpe.wasm
# Needs clang with the wasm32 target and wasm-ld (e.g. `apt install clang lld` or `brew install llvm lld`).
# Env: WASM_LD=/path/to/wasm-ld  CLANG=clang  WASM_SIMD=0|1 (default 1)
set -e
cd "$(dirname "$0")/../.."
mkdir -p build/web

WASMLD="${WASM_LD:-}"
if [ -z "$WASMLD" ]; then
  for c in wasm-ld /opt/homebrew/opt/lld/bin/wasm-ld /opt/homebrew/opt/lld@*/bin/wasm-ld /usr/local/opt/lld/bin/wasm-ld \
           wasm-ld-20 wasm-ld-19 wasm-ld-18 wasm-ld-17 wasm-ld-16; do
    p="$(command -v "$c" 2>/dev/null || true)"
    if [ -n "$p" ] && [ -x "$p" ]; then WASMLD="$p"; break; fi
    if [ -x "$c" ]; then WASMLD="$c"; break; fi
  done
fi
[ -n "$WASMLD" ] || { echo "wasm-ld not found (install lld or set WASM_LD)"; exit 1; }

supports_wasm32() {
  echo "int shale_probe;" > "build/web/.wasm_probe_$$.c"
  "$1" --target=wasm32 -c "build/web/.wasm_probe_$$.c" -o "build/web/.wasm_probe_$$.o" >/dev/null 2>&1
  rc=$?
  rm -f "build/web/.wasm_probe_$$.c" "build/web/.wasm_probe_$$.o"
  return $rc
}

CLANG_BIN="${CLANG:-}"
if [ -z "$CLANG_BIN" ] || ! supports_wasm32 "$CLANG_BIN"; then
  CLANG_BIN=""
  for c in /opt/homebrew/opt/llvm/bin/clang /opt/homebrew/opt/llvm@*/bin/clang /usr/local/opt/llvm/bin/clang \
           clang clang-20 clang-19 clang-18 clang-17 clang-16; do
    p="$(command -v "$c" 2>/dev/null || true)"
    cand="${p:-$c}"
    if [ -x "$cand" ] && supports_wasm32 "$cand"; then CLANG_BIN="$cand"; break; fi
  done
fi
[ -n "$CLANG_BIN" ] || { echo "No clang with wasm32 target found (install llvm/clang or set CLANG)"; exit 1; }

FLAGS="-O3 -Wall -Wextra -Werror --target=wasm32 -nostdlib -ffreestanding -fno-builtin -mbulk-memory"
[ "${WASM_SIMD:-1}" = 1 ] && FLAGS="$FLAGS -msimd128"
WASM_SRCS="$(sed -n 's/^SHALE_WASM_C += //p' scripts/sources.mk | tr -d '\r' | tr '\n' ' ')"
[ -n "$WASM_SRCS" ] || { echo "SHALE_WASM_C is empty in scripts/sources.mk"; exit 1; }

# 1. Standalone unshared-memory WASM module (works everywhere, including non-Cross-Origin-Isolated pages)
# shellcheck disable=SC2086
"$CLANG_BIN" $FLAGS -fuse-ld="$WASMLD" -Wl,--no-entry -Wl,--export-dynamic -Wl,--allow-undefined \
  -Wl,--initial-memory=1048576 -Wl,-z,stack-size=65536 \
  -o build/web/shale.wasm $WASM_SRCS
ls -l build/web/shale.wasm

# 2. SharedArrayBuffer multi-worker WASM module (-matomics + imported shared memory + exported __stack_pointer)
# shellcheck disable=SC2086
"$CLANG_BIN" $FLAGS -matomics -mmutable-globals -fuse-ld="$WASMLD" \
  -Wl,--no-entry -Wl,--export-dynamic -Wl,--allow-undefined \
  -Wl,--import-memory -Wl,--shared-memory \
  -Wl,--initial-memory=1048576 -Wl,--max-memory=2147483648 \
  -Wl,-z,stack-size=65536 -Wl,--export=__stack_pointer \
  -o build/web/shale_mt.wasm $WASM_SRCS
ls -l build/web/shale_mt.wasm

# 3. Tokenizer: the unmodified src/core/bpe.c + a tiny libc shim (src/backends/wasm/libc)
"$CLANG_BIN" -O2 -Wall -Wextra -Werror --target=wasm32 -nostdlib -ffreestanding -nostdlibinc -fno-builtin \
  -isystem src/backends/wasm/libc -Isrc -DSIL_NO_OPENCL -DSIL_NO_X86_SIMD -DSIL_SINGLE_THREAD \
  -fuse-ld="$WASMLD" -Wl,--no-entry -Wl,--export-dynamic -Wl,--initial-memory=1048576 -Wl,-z,stack-size=65536 \
  -o build/web/shale_bpe.wasm src/backends/wasm/wasm_bpe.c src/backends/wasm/libc/wasm_libc.c src/core/bpe_tables.c src/core/bpe_io.c src/core/bpe.c
ls -l build/web/shale_bpe.wasm
