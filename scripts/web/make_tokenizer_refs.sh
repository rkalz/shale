#!/bin/sh
# Native reference token ids for synthetic CI fixtures + any downloaded models/*.silbpe (used by web_tokenizer_cli.ts).
set -e
cd "$(dirname "$0")/../.."
mkdir -p build/web/tokenizer_refs build/web/tokenizer_fixtures
${CC:-cc} -O2 -std=c99 -Wall -Wextra -Isrc -DSIL_NO_OPENCL -DSIL_NO_X86_SIMD -DSIL_SINGLE_THREAD \
  scripts/web/gen_tokenizer_ref.c src/core/bpe_tables.c src/core/bpe_io.c src/core/bpe.c -o build/web/gen_tokenizer_ref -lm
build/web/gen_tokenizer_ref --synth build/web/tokenizer_fixtures build/web/tokenizer_refs
if [ -d "${1:-models}" ]; then
  for f in "${1:-models}"/*.silbpe; do
    [ -f "$f" ] || continue
    build/web/gen_tokenizer_ref "$f" "build/web/tokenizer_refs/$(basename "$f" .silbpe).json"
  done
fi
echo "tokenizer references written to build/web/tokenizer_refs"
