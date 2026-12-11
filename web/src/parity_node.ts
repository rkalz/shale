// Node runner (WASM only; Node has no WebGPU):  node web/dist/parity_node.js [fixtures_dir]
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { runParity } from './parity_core.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const dir = path.resolve(process.argv[2] ?? path.join(here, '../../build/web/fixtures'));
const wasm = await readFile(path.join(here, '../shale.wasm'));
async function load(f: string, kind: 'buffer'): Promise<ArrayBuffer>;
async function load(f: string, kind: 'json'): Promise<never>;
async function load(f: string, kind: 'buffer' | 'json'): Promise<ArrayBuffer | unknown> {
  const b = await readFile(path.join(dir, f));
  return kind === 'json' ? JSON.parse(b.toString()) : b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}
const res = await runParity({ load, wasm, backends: ['wasm'], tol: 1e-4 });
const failed = res.filter((r) => !r.pass).length;
console.log(`${res.length - failed}/${res.length} passed`);
process.exit(failed ? 1 : 0);
