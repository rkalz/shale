// Node CLI: tokenizer parity (wasm bpe.c vs native bpe.c) for every models/*.silbpe with a reference.
//   node build/web/js/scripts/web/web_tokenizer_cli.js [models_dir] [refs_dir]
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { WebTokenizer } from '../../src/backends/wasm/wasm_tokenizer.js';
import { readArrayBuffer, repoRoot } from './web_node_host.js';

const models = path.resolve(process.argv[2] ?? path.join(repoRoot, 'models'));
const refs = path.resolve(process.argv[3] ?? path.join(repoRoot, 'build/web/tokenizer_refs'));
const wasm = readFileSync(path.join(repoRoot, 'build/web/shale_bpe.wasm'));
let bad = 0, total = 0;
for (const f of readdirSync(models).filter((n) => n.endsWith('.silbpe'))) {
  const refPath = path.join(refs, f.replace(/\.silbpe$/, '.json'));
  let ref: { cases: { text: string; ids: number[] }[] };
  try { ref = JSON.parse(readFileSync(refPath, 'utf8')); } catch { console.log(`skip ${f} (no reference)`); continue; }
  const tok = await WebTokenizer.create(wasm, readArrayBuffer(path.join(models, f)));
  let ok = 0;
  for (const c of ref.cases) {
    total++;
    const ids = tok.encode(c.text, false);
    const same = ids.length === c.ids.length && ids.every((v, i) => v === c.ids[i]);
    if (same) ok++; else { bad++; console.log(`  MISMATCH ${f} ${JSON.stringify(c.text)}\n    wasm   ${ids.join(',')}\n    native ${c.ids.join(',')}`); }
  }
  // round trip: decode(encode(text)) must reproduce the text for ASCII inputs
  const s = tok.stream(); let out = '';
  for (const id of tok.encode('Hello, world!', false)) out += s.push(id);
  out += s.flush();
  console.log(`${ok === ref.cases.length ? 'PASS' : 'FAIL'} ${f}: ${ok}/${ref.cases.length} encodings match; decode("Hello, world!") = ${JSON.stringify(out)}`);
}
process.exit(bad ? 1 : 0);
