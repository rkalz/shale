// Node CLI: WASM parity vs native scalar reference logits (WebGPU/hybrid parity runs in the browser: ui/web/parity.html).
//   node build/web/js/scripts/web/web_parity_cli.js [fixtures_dir]
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { runParity } from '../../src/bench/web_parity.js';
import { nodeEngineFactory, repoRoot } from './web_node_host.js';

const dir = path.resolve(process.argv[2] ?? path.join(repoRoot, 'build/web/fixtures'));
async function load(f: string, kind: 'buffer'): Promise<ArrayBuffer>;
async function load(f: string, kind: 'json'): Promise<never>;
async function load(f: string, kind: 'buffer' | 'json'): Promise<ArrayBuffer | unknown> {
  const b = await readFile(path.join(dir, f));
  return kind === 'json' ? JSON.parse(b.toString()) : b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}
const res = await runParity({ load, createEngine: nodeEngineFactory(), backends: ['wasm'], tol: 1e-4 });
const failed = res.filter((r) => !r.pass).length;
console.log(`${res.length - failed}/${res.length} passed`);
process.exit(failed ? 1 : 0);
