#!/bin/sh
# Download the open-source GGUF reference models (EXTERNAL-MODELS.md) and convert them to .sil
# (Q4_0 Split-SoA + BPE2 tokenizer) with the native importer.  See EXTERNAL-MODELS.md.
#   scripts/web/fetch_external_models.sh [models_dir=models] [--large]
#   LARGE=1 scripts/web/fetch_external_models.sh [models_dir=models]   # also fetches SmolLM2-1.7B-Instruct-Q4_0
# Needs a native build: make PORTABLE=1  (build/shale_portable) or SHALE=/path/to/shale
set -e
cd "$(dirname "$0")/../.."
MODELS="models"
LARGE="${LARGE:-0}"
for arg in "$@"; do
  case "$arg" in
    --large) LARGE=1 ;;
    *) MODELS="$arg" ;;
  esac
done
SHALE="${SHALE:-build/shale_portable}"
[ -x "$SHALE" ] || { echo "native shale binary not found at $SHALE (run: make PORTABLE=1)"; exit 1; }
mkdir -p "$MODELS/gguf"
import_one() {
  gguf="$1"; url="$2"; out="$3"
  [ -f "$MODELS/gguf/$gguf" ] || { echo "downloading $gguf"; curl -fL --retry 3 -o "$MODELS/gguf/$gguf" "$url"; }
  if [ -f "$MODELS/$out.sil" ] && [ "$MODELS/$out.sil" -nt "$MODELS/gguf/$gguf" ]; then echo "ok (cached) $out.sil"; return 0; fi
  echo "importing $out"
  "$SHALE" --import-gguf "$MODELS/gguf/$gguf" "$MODELS/$out.sil" "$MODELS/$out.silbpe" --quant q4_0 --ctx 512
}

import_one "SmolLM2-135M-Instruct-Q8_0.gguf" "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf?download=true" "smollm2_135m_q4"
import_one "SmolLM2-360M-Instruct-Q4_0.gguf" "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_0.gguf?download=true" "smollm2_360m_q4"
import_one "tinyllama-1.1b-chat-v1.0.Q4_0.gguf" "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf?download=true" "tinyllama_1b_q4"

if [ "$LARGE" = "1" ]; then
  import_one "SmolLM2-1.7B-Instruct-Q4_0.gguf" "https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q4_0.gguf?download=true" "smollm2_1_7b_q4"
fi

scripts/web/make_manifest.sh "$MODELS"
