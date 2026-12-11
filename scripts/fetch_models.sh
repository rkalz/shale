#!/bin/sh
# Download pretrained Shale models + tokenizers from the GitHub release and verify SHA256.
#   scripts/fetch_models.sh [tag=v1.0.0] [dest=models]
# Existing files whose checksum matches are skipped.
set -e
cd "$(dirname "$0")/.."
TAG="${1:-v1.0.0}"
DEST="${2:-models}"
BASE="https://github.com/rkalz/shale/releases/download/$TAG"
mkdir -p "$DEST"
curl -fsSL "$BASE/SHA256SUMS.txt" | tr -d '\r' > "$DEST/.SHA256SUMS.$TAG"
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
FAIL=0
while read -r want name; do
  name="${name#\*}"
  case "$name" in *.sil|*.silbpe) ;; *) continue ;; esac
  if [ -f "$DEST/$name" ] && [ "$(sha "$DEST/$name")" = "$want" ]; then echo "ok (cached)  $name"; continue; fi
  echo "downloading  $name"
  curl -fsSL "$BASE/$name" -o "$DEST/$name"
  got="$(sha "$DEST/$name")"
  if [ "$got" != "$want" ]; then echo "CHECKSUM MISMATCH $name ($got != $want)"; FAIL=1; else echo "ok           $name"; fi
done < "$DEST/.SHA256SUMS.$TAG"
# manifest for the web UI's model dropdown (static servers cannot list directories)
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
exit $FAIL
