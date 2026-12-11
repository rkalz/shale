// Node CLI: tokenizer parity (wasm bpe.c vs native bpe.c) across synthetic CI fixtures + downloaded models/*.silbpe.
//   node build/web/js/scripts/web/web_tokenizer_cli.js [models_dir] [refs_dir]
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { WebTokenizer } from '../../src/backends/wasm/wasm_tokenizer.js';
import { readArrayBuffer, repoRoot } from './web_node_host.js';

const extraDir = process.argv[2] ? [path.resolve(process.argv[2])] : [
  path.join(repoRoot, 'build/web/tokenizer_fixtures'),
  path.join(repoRoot, 'models'),
];
const refs = path.resolve(process.argv[3] ?? path.join(repoRoot, 'build/web/tokenizer_refs'));
const wasm = readFileSync(path.join(repoRoot, 'build/web/shale_bpe.wasm'));

let bad = 0, tested = 0;
for (const dir of extraDir) {
  if (!existsSync(dir)) continue;
  for (const f of readdirSync(dir).filter((n) => n.endsWith('.silbpe')).sort()) {
    const refPath = path.join(refs, f.replace(/\.silbpe$/, '.json'));
    if (!existsSync(refPath)) { console.log(`skip ${f} (no reference)`); continue; }
    const ref = JSON.parse(readFileSync(refPath, 'utf8')) as { cases: { text: string; ids: number[] }[] };
    const tok = await WebTokenizer.create(wasm, readArrayBuffer(path.join(dir, f)));
    let ok = 0;
    for (const c of ref.cases) {
      tested++;
      const ids = tok.encode(c.text, false);
      const same = ids.length === c.ids.length && ids.every((v, i) => v === c.ids[i]);
      if (same) ok++;
      else {
        bad++;
        console.log(`  MISMATCH ${f} ${JSON.stringify(c.text)}\n    wasm   ${ids.join(',')}\n    native ${c.ids.join(',')}`);
      }
    }
    const s = tok.stream(); let out = '';
    for (const id of tok.encode('Hello, world!', false)) out += s.push(id);
    out += s.flush();
    console.log(`${ok === ref.cases.length ? 'PASS' : 'FAIL'} ${f}: ${ok}/${ref.cases.length} encodings match; decode("Hello, world!") = ${JSON.stringify(out)}`);
  }
}
if (tested === 0) { console.error('ERROR: 0 tokenizer cases tested'); process.exit(1); }
process.exit(bad ? 1 : 0);
