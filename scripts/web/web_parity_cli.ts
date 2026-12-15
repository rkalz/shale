// Node CLI: WASM parity (1-thread + 4-thread SharedArrayBuffer pool) vs native scalar reference logits.
//   node build/web/js/scripts/web/web_parity_cli.js [fixtures_dir]
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { canUseSharedWasmMemory } from '../../src/backends/wasm/wasm_pool.js';
import { runParity } from '../../src/bench/web_parity.js';
import { nodeEngineFactory, repoRoot, wasmMtPath } from './web_node_host.js';

const dir = path.resolve(process.argv[2] ?? path.join(repoRoot, 'build/web/fixtures'));
async function load(f: string, kind: 'buffer'): Promise<ArrayBuffer>;
async function load(f: string, kind: 'json'): Promise<never>;
async function load(f: string, kind: 'buffer' | 'json'): Promise<ArrayBuffer | unknown> {
  const b = await readFile(path.join(dir, f));
  return kind === 'json' ? JSON.parse(b.toString()) : b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}

const res1 = await runParity({ load, createEngine: nodeEngineFactory({ threads: 1 }), backends: ['wasm'], tol: 1e-4 });
let resMt: typeof res1 = [];
if (existsSync(wasmMtPath) && canUseSharedWasmMemory()) {
  console.log('--- Testing 4-worker SharedArrayBuffer WASM SIMD128 pool ---');
  resMt = await runParity({ load, createEngine: nodeEngineFactory({ threads: 4 }), backends: ['wasm'], tol: 1e-4 });
}
const all = [...res1, ...resMt];
const failed = all.filter((r) => !r.pass).length;
console.log(`${all.length - failed}/${all.length} passed`);
process.exit(failed ? 1 : 0);
