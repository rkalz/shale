#!/bin/sh
# Write models/manifest.json (name + size of every .sil) for the web UI's model dropdown.
#   scripts/web/make_manifest.sh [models_dir=models]
set -e
cd "$(dirname "$0")/../.."
DEST="${1:-models}"
{
  printf '{"models":['
  first=1
  for f in "$DEST"/*.sil; do
    [ -f "$f" ] || continue
    [ $first = 1 ] || printf ','
    first=0
    printf '{"name":"%s","bytes":%s}' "$(basename "$f" .sil)" "$(wc -c < "$f" | tr -d ' ')"
  done
  printf ']}\n'
} > "$DEST/manifest.json"
echo "wrote $DEST/manifest.json"
