#!/bin/sh
# Stage a self-contained static bundle for GitHub Pages (or any subpath static host).
#   scripts/web/stage_pages.sh [out_dir=build/web/pages]
# Copies compiled WASM, browser JS modules, WGSL kernels, COI service worker, fixtures,
# and all < 95 MiB .sil / .silbpe models (staying safely under GitHub Pages' 100 MiB per-file limit),
# placing root index.html / bench.html / parity.html entry points alongside /src/ui/web/*.html.
set -e
cd "$(dirname "$0")/../.."
OUT="${1:-build/web/pages}"
MAX_FILE_BYTES=99614720 # 95 MiB (< 100 MiB GitHub Pages per-file cap)

for req in build/web/shale.wasm build/web/shale_bpe.wasm build/web/js/src/ui/web/web_app.js kernels/webgpu_infer.wgsl; do
  [ -f "$req" ] || { echo "missing $req — run 'make web-wasm web-ts' first"; exit 1; }
done

rm -rf "$OUT"
mkdir -p "$OUT/build/web/js" "$OUT/kernels" "$OUT/models" "$OUT/src/ui/web"
: > "$OUT/.nojekyll"

# 1. Root & /src/ui/web/ HTML entry points + Cross-Origin-Isolation Service Worker
cp src/ui/web/coi_sw.js "$OUT/coi_sw.js"
cp src/ui/web/coi_sw.js "$OUT/src/ui/web/coi_sw.js"
for page in index.html bench.html parity.html; do
  cp "src/ui/web/$page" "$OUT/src/ui/web/$page"
  sed 's|\.\./\.\./\.\./build/web/js/|./build/web/js/|g' "src/ui/web/$page" > "$OUT/$page"
done

# 2. Freestanding WASM modules, WGSL kernels, and browser ES modules (excluding Node-only scripts/)
cp build/web/shale.wasm build/web/shale_bpe.wasm "$OUT/build/web/"
if [ -f build/web/shale_mt.wasm ]; then
  cp build/web/shale_mt.wasm "$OUT/build/web/"
fi
cp kernels/webgpu_infer.wgsl "$OUT/kernels/"
cp -R build/web/js/src "$OUT/build/web/js/src"

# 3. Optional synthetic parity & tokenizer fixtures (enables /parity.html on the deployed site)
for opt_dir in fixtures tokenizer_fixtures tokenizer_refs; do
  if [ -d "build/web/$opt_dir" ]; then
    cp -R "build/web/$opt_dir" "$OUT/build/web/$opt_dir"
  fi
done

# 4. Bundle < 95 MiB .sil & .silbpe models + matching native C99 scalar .ref.json files
if [ -d models ]; then
  mkdir -p "$OUT/build/web/refs"
  for f in models/*.sil models/*.silbpe; do
    [ -f "$f" ] || continue
    sz="$(wc -c < "$f" | tr -d ' ')"
    if [ "$sz" -le "$MAX_FILE_BYTES" ]; then
      base="$(basename "$f")"
      cp "$f" "$OUT/models/$base"
      case "$base" in
        *.sil)
          stem="${base%.sil}"
          if [ -f "build/web/refs/$stem.ref.json" ]; then
            cp "build/web/refs/$stem.ref.json" "$OUT/build/web/refs/$stem.ref.json"
          fi
          ;;
      esac
    else
      echo "skipping >95 MiB model for Pages bundle: $f ($sz bytes)"
    fi
  done
fi
./scripts/web/make_manifest.sh "$OUT/models"

echo "staged GitHub Pages bundle at $OUT:"
du -sh "$OUT" "$OUT/models" "$OUT/build/web"
