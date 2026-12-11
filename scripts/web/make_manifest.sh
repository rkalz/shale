#!/bin/sh
# Write models/manifest.json (probed .sil models + .silbpe tokenizers for the web UI catalog).
#   scripts/web/make_manifest.sh [models_dir=models]
set -e
cd "$(dirname "$0")/../.."
DEST="${1:-models}"
node - "$DEST" <<'EOF' > "$DEST/manifest.json"
const fs = require('fs'), path = require('path');
const dir = process.argv[2];
const Q = ['FP32', 'Q4_0', 'T158'];
const models = [], bpes = [];
for (const f of fs.readdirSync(dir).sort()) {
  const p = path.join(dir, f);
  const st = fs.statSync(p);
  if (!st.isFile()) continue;
  if (f.endsWith('.sil')) {
    const fd = fs.openSync(p, 'r');
    const b = Buffer.alloc(64);
    fs.readSync(fd, b, 0, Math.min(64, st.size), 0);
    fs.closeSync(fd);
    if (b.readUInt32LE(0) === 0x314c4953) {
      models.push({
        name: f.slice(0, -4), file: f, bytes: st.size,
        vocab: b.readInt32LE(8), dModel: b.readInt32LE(12), nLayers: b.readInt32LE(16),
        nHeads: b.readInt32LE(20), nKvHeads: b.readInt32LE(24), headDim: b.readInt32LE(28),
        dFf: b.readInt32LE(32), maxSeq: b.readInt32LE(36),
        quant: Q[b.readInt32LE(48)] || 'UNK', flags: b.readUInt32LE(60),
      });
    }
  } else if (f.endsWith('.silbpe')) {
    const fd = fs.openSync(p, 'r');
    const b = Buffer.alloc(16);
    fs.readSync(fd, b, 0, Math.min(16, st.size), 0);
    fs.closeSync(fd);
    const m = b.readUInt32LE(0);
    const vocab = m === 0x31455042 ? b.readInt32LE(4) : (m === 0x32455042 ? b.readInt32LE(8) : 0);
    if (vocab > 0) bpes.push({ name: f, bytes: st.size, vocab });
  }
}
process.stdout.write(JSON.stringify({ models, bpes }, null, 2) + '\n');
EOF
echo "wrote $DEST/manifest.json"
