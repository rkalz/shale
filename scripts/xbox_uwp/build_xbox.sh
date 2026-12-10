#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
XWIN_DIR="${XWIN_DIR:-$HOME/.xwin}"
BUILD_DIR="$ROOT_DIR/build/xbox"
OBJ_DIR="$BUILD_DIR/obj"
STAGE_DIR="$BUILD_DIR/stage"

CLANG_CL="${CLANG_CL:-/opt/homebrew/opt/llvm/bin/clang-cl}"
if [ -x "/opt/homebrew/opt/lld/bin/lld-link" ]; then
  LLD_LINK="${LLD_LINK:-/opt/homebrew/opt/lld/bin/lld-link}"
elif [ -x "/opt/homebrew/opt/lld@22/bin/lld-link" ]; then
  LLD_LINK="${LLD_LINK:-/opt/homebrew/opt/lld@22/bin/lld-link}"
elif command -v lld-link >/dev/null 2>&1; then
  LLD_LINK="${LLD_LINK:-$(command -v lld-link)}"
else
  LLD_LINK="${LLD_LINK:-/opt/homebrew/opt/llvm/bin/lld-link}"
fi
LLVM_READOBJ="${LLVM_READOBJ:-/opt/homebrew/opt/llvm/bin/llvm-readobj}"

if [ ! -d "$XWIN_DIR/sdk" ]; then
  echo "[ERROR] XWIN_DIR not found at $XWIN_DIR. Run: xwin --accept-license --arch x86_64 splat --output $XWIN_DIR" >&2
  exit 1
fi

rm -rf "$OBJ_DIR" "$STAGE_DIR"
mkdir -p "$OBJ_DIR" "$STAGE_DIR/Assets"

echo "[1/5] Generating UWP tile assets..."
python3 "$ROOT_DIR/scripts/xbox_uwp/gen_assets.py"

COMMON_FLAGS=(
  --target=x86_64-pc-windows-msvc
  -march=btver2 -mtune=btver2 -mavx -mf16c -msse4.2 -mssse3 -mbmi -mpopcnt -mlzcnt
  /O2 /MT /W3
  "/I$ROOT_DIR/src"
  "/imsvc$XWIN_DIR/crt/include"
  "/imsvc$XWIN_DIR/sdk/include/ucrt"
  "/imsvc$XWIN_DIR/sdk/include/um"
  "/imsvc$XWIN_DIR/sdk/include/shared"
  "/imsvc$XWIN_DIR/sdk/include/winrt"
  -DSIL_XBOX_UWP
  -DSIL_NO_OPENCL
  -DSIL_HAVE_JAGUAR=1
  -DSIL_HAVE_D3D12=1
  -DWINAPI_FAMILY=WINAPI_FAMILY_APP
  -D_CRT_SECURE_NO_WARNINGS
)

C_SRCS=(
  "$ROOT_DIR/src/core/silicon_format.c"
  "$ROOT_DIR/src/core/bpe.c"
  "$ROOT_DIR/src/compat/gguf.c"
  "$ROOT_DIR/src/backends/cpu/cpu_scalar.c"
  "$ROOT_DIR/src/backends/cpu/cpu_avx1.c"
  "$ROOT_DIR/src/backends/cpu/cpu_jaguar.c"
  "$ROOT_DIR/src/backends/backend.c"
  "$ROOT_DIR/src/backends/opencl/gpu_engine.c"
  "$ROOT_DIR/src/runtime/speculative.c"
  "$ROOT_DIR/src/runtime/rag.c"
  "$ROOT_DIR/src/eval/eval.c"
  "$ROOT_DIR/src/bench/bench.c"
  "$ROOT_DIR/src/train/train.c"
  "$ROOT_DIR/src/ui/xbox_uwp/xbox_log.c"
  "$ROOT_DIR/src/ui/xbox_uwp/xbox_runner.c"
  "$ROOT_DIR/src/ui/xbox_uwp/xbox_ui.c"
  "$ROOT_DIR/src/ui/xbox_uwp/xbox_server.c"
)

echo "[2/5] Cross-compiling C & C++ sources for AMD Jaguar + GCN 1.1 D3D12..."
for src in "${C_SRCS[@]}"; do
  obj="$OBJ_DIR/$(basename "${src%.c}").obj"
  "$CLANG_CL" "${COMMON_FLAGS[@]}" /c "/Fo$obj" -- "$src"
done

CPP_SRCS=(
  "$ROOT_DIR/src/backends/d3d12/d3d12_engine.cpp"
  "$ROOT_DIR/src/backends/d3d12/d3d12_train.cpp"
  "$ROOT_DIR/src/ui/xbox_uwp/xbox_main.cpp"
)
for src in "${CPP_SRCS[@]}"; do
  obj="$OBJ_DIR/$(basename "${src%.cpp}").obj"
  "$CLANG_CL" "${COMMON_FLAGS[@]}" /EHsc /std:c++17 /c "/Fo$obj" -- "$src"
done

echo "[3/5] Linking AppContainer UWP executable..."
"$LLD_LINK" \
  "/OUT:$BUILD_DIR/shale_xbox.exe" \
  /SUBSYSTEM:WINDOWS,6.02 \
  /OSVERSION:6.02 \
  /ENTRY:wWinMainCRTStartup \
  /APPCONTAINER \
  /NODEFAULTLIB:libucrt.lib \
  "/LIBPATH:$XWIN_DIR/crt/lib/x86_64" \
  "/LIBPATH:$XWIN_DIR/sdk/lib/ucrt/x86_64" \
  "/LIBPATH:$XWIN_DIR/sdk/lib/um/x86_64" \
  "$OBJ_DIR"/*.obj \
  WindowsApp.lib d3d11.lib dxgi.lib ws2_32.lib \
  libcmt.lib libvcruntime.lib ucrt.lib

echo "[AUDIT] Checking PE COFF imports..."
IMPORTS="$("$LLVM_READOBJ" --coff-imports "$BUILD_DIR/shale_xbox.exe" | grep 'Name:' || true)"
echo "$IMPORTS"
if echo "$IMPORTS" | grep -qiE "KERNEL32\.dll|USER32\.dll|GDI32\.dll|WINMM\.dll|POWRPROF\.dll|VCRUNTIME140|MSVCP140|d3d12\.dll|D3DCOMPILER_47\.dll|api-ms-win-core-console|api-ms-win-core-namedpipe"; then
  echo "[ERROR] Forbidden desktop or non-AppMode DLL import detected!" >&2
  exit 1
fi

echo "[4/5] Signing executable, generating CodeIntegrity.cat, and packing MSIX..."
KEY_PEM="$BUILD_DIR/shale_xbox_dev.key"
CERT_PEM="$BUILD_DIR/shale_xbox_dev.pem"
CERT_CER="$BUILD_DIR/shale_xbox_dev.cer"
CERT_PFX="$BUILD_DIR/shale_xbox_dev.pfx"

if [ ! -f "$CERT_PFX" ] || [ ! -f "$CERT_CER" ]; then
  EXT_CFG="$BUILD_DIR/codesign_ext.cnf"
  cat > "$EXT_CFG" << 'EOF'
[req]
distinguished_name = dn
x509_extensions = v3_req
prompt = no

[dn]
CN = ShaleXboxDev

[v3_req]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
EOF
  openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 3650 \
    -keyout "$KEY_PEM" -out "$CERT_PEM" -config "$EXT_CFG" >/dev/null 2>&1
  openssl x509 -in "$CERT_PEM" -outform DER -out "$CERT_CER"
  openssl pkcs12 -export -out "$CERT_PFX" -inkey "$KEY_PEM" -in "$CERT_PEM" -passout pass:shale
fi

mkdir -p "$STAGE_DIR/kernels" "$STAGE_DIR/AppxMetadata"
rm -f "$STAGE_DIR/shale_xbox.exe" "$STAGE_DIR/AppxMetadata/CodeIntegrity.cat" "$BUILD_DIR/CodeIntegrity_unsigned.cat"
osslsigncode sign \
  -pkcs12 "$CERT_PFX" \
  -pass "shale" \
  -h sha256 \
  -n "Shale Xbox One S" \
  -in "$BUILD_DIR/shale_xbox.exe" \
  -out "$STAGE_DIR/shale_xbox.exe"

python3 "$ROOT_DIR/scripts/xbox_uwp/gen_code_integrity_cat.py" "$STAGE_DIR/shale_xbox.exe" "$BUILD_DIR/CodeIntegrity_unsigned.cat"
osslsigncode sign \
  -pkcs12 "$CERT_PFX" \
  -pass "shale" \
  -h sha256 \
  -in "$BUILD_DIR/CodeIntegrity_unsigned.cat" \
  -out "$STAGE_DIR/AppxMetadata/CodeIntegrity.cat"
osslsigncode verify -CAfile "$CERT_PEM" -in "$STAGE_DIR/AppxMetadata/CodeIntegrity.cat"

REV_FILE="$BUILD_DIR/version_rev.txt"
REV=1
if [ -f "$REV_FILE" ]; then
  REV=$(( $(cat "$REV_FILE") + 1 ))
fi
echo "$REV" > "$REV_FILE"
sed "s/Version=\"1\.0\.0\.0\"/Version=\"1.0.0.${REV}\"/" "$ROOT_DIR/src/ui/xbox_uwp/AppxManifest.xml" > "$STAGE_DIR/AppxManifest.xml"
echo "[MSIX] Staged AppxManifest.xml Version=1.0.0.${REV}"
cp "$ROOT_DIR/src/ui/xbox_uwp/Assets/"*.png "$STAGE_DIR/Assets/"
cp "$ROOT_DIR/kernels/gcn1_infer.hlsl" "$STAGE_DIR/kernels/"
cp "$ROOT_DIR/kernels/gcn1_train.hlsl" "$STAGE_DIR/kernels/"
if [ -d "$ROOT_DIR/build/xbox/cso" ] && compgen -G "$ROOT_DIR/build/xbox/cso/*.cso" >/dev/null; then
  INFER_HASH="$(python3 -c 'import sys; d=open(sys.argv[1],"rb").read(); h=14695981039346656037
for b in d: h=((h^b)*1099511628211)&0xFFFFFFFFFFFFFFFF
print(f"{h:016x}")' "$ROOT_DIR/kernels/gcn1_infer.hlsl")"
  TRAIN_HASH="$(python3 -c 'import sys; d=open(sys.argv[1],"rb").read(); h=14695981039346656037
for b in d: h=((h^b)*1099511628211)&0xFFFFFFFFFFFFFFFF
print(f"{h:016x}")' "$ROOT_DIR/kernels/gcn1_train.hlsl")"
  mkdir -p "$STAGE_DIR/kernels/cso"
  cp "$ROOT_DIR/build/xbox/cso/"*"_${INFER_HASH}.cso" "$STAGE_DIR/kernels/cso/" 2>/dev/null || true
  cp "$ROOT_DIR/build/xbox/cso/"*"_${TRAIN_HASH}.cso" "$STAGE_DIR/kernels/cso/" 2>/dev/null || true
  CSO_CNT="$(find "$STAGE_DIR/kernels/cso" -maxdepth 1 -name '*.cso' | wc -l | tr -d ' ')"
  if [ "$CSO_CNT" -gt 0 ]; then
    echo "[MSIX] Staged $CSO_CNT hash-matched pre-compiled .cso shaders."
  else
    rmdir "$STAGE_DIR/kernels/cso" 2>/dev/null || true
  fi
fi

UNSIGNED_MSIX="$BUILD_DIR/shale_xbox_unsigned.msix"
SIGNED_MSIX="$BUILD_DIR/shale_xbox.msix"
rm -f "$UNSIGNED_MSIX" "$SIGNED_MSIX"
MAKEMSIX_BIN="$(command -v makemsix || true)"
if [ -z "$MAKEMSIX_BIN" ] && [ -x "$HOME/.cache/msix-packaging/.vs/bin/makemsix" ]; then
  MAKEMSIX_BIN="$HOME/.cache/msix-packaging/.vs/bin/makemsix"
fi
if [ -n "$MAKEMSIX_BIN" ]; then
  echo "[MSIX] Packing with official makemsix: $MAKEMSIX_BIN"
  "$MAKEMSIX_BIN" pack -d "$STAGE_DIR" -p "$UNSIGNED_MSIX"
else
  python3 "$ROOT_DIR/scripts/xbox_uwp/pack_msix.py" "$STAGE_DIR" "$UNSIGNED_MSIX"
fi

echo "[5/5] Signing MSIX with self-signed dev certificate..."

osslsigncode sign \
  -pkcs12 "$CERT_PFX" \
  -pass "shale" \
  -h sha256 \
  -n "Shale Xbox One S" \
  -in "$UNSIGNED_MSIX" \
  -out "$SIGNED_MSIX"

osslsigncode verify -CAfile "$CERT_PEM" -in "$SIGNED_MSIX"
echo "[DONE] Built & signed: $SIGNED_MSIX"
echo "[CERT] Trust this on Xbox Device Portal if needed: $CERT_CER"
