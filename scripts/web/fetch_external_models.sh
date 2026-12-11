#!/bin/sh
# Download the open-source GGUF reference models used by the PC/Xbox ports and convert them to .sil
# (Q4_0 Split-SoA + BPE2 tokenizer) with the native importer.  See EXTERNAL-MODELS.md.
#   scripts/web/fetch_external_models.sh [models_dir=models]
# Needs a native build: make PORTABLE=1  (build/shale_portable) or SHALE=/path/to/shale
set -e
cd "$(dirname "$0")/../.."
MODELS="${1:-models}"
SHALE="${SHALE:-build/shale_portable}"
[ -x "$SHALE" ] || { echo "native shale binary not found at $SHALE (run: make PORTABLE=1)"; exit 1; }
mkdir -p "$MODELS/gguf"
# name | url | out base
while IFS='|' read -r gguf url out; do
  [ -f "$MODELS/gguf/$gguf" ] || { echo "downloading $gguf"; curl -fL --retry 3 -o "$MODELS/gguf/$gguf" "$url"; }
  if [ -f "$MODELS/$out.sil" ] && [ "$MODELS/$out.sil" -nt "$MODELS/gguf/$gguf" ]; then echo "ok (cached) $out.sil"; continue; fi
  echo "importing $out"
  "$SHALE" --import-gguf "$MODELS/gguf/$gguf" "$MODELS/$out.sil" "$MODELS/$out.silbpe" --quant q4_0 --ctx 512
done <<'EOF'
SmolLM2-135M-Instruct-Q8_0.gguf|https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf?download=true|smollm2_135m_q4
SmolLM2-360M-Instruct-Q4_0.gguf|https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_0.gguf?download=true|smollm2_360m_q4
tinyllama-1.1b-chat-v1.0.Q4_0.gguf|https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf?download=true|tinyllama_1b_q4
EOF
scripts/web/make_manifest.sh "$MODELS"
