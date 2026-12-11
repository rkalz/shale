#!/bin/sh
# Generate scalar-backend reference logits for every downloaded model (used by `verify` in the web bench).
#   scripts/web/make_refs.sh [models_dir=models] [out_dir=build/web/refs] [n_tokens=16]
set -e
cd "$(dirname "$0")/../.."
MODELS="${1:-models}"; OUT="${2:-build/web/refs}"; N="${3:-16}"
make -s web-fixtures >/dev/null
mkdir -p "$OUT"
for f in "$MODELS"/*.sil; do
  name="$(basename "$f" .sil)"
  [ -f "$OUT/$name.ref.json" ] && [ "$OUT/$name.ref.json" -nt "$f" ] && { echo "cached $name"; continue; }
  build/web/gen_reference --model "$f" "$OUT/$name.ref.json" "$N"
done
