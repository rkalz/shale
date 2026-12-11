// Node CLI (WASM backend only; WebGPU/hybrid need a browser -> browser_runner.ts).
//   node build/web/js/scripts/web/web_bench_cli.js --models models/a.sil[,b.sil] [--backends wasm]
//        [--prompt 32] [--decode 64] [--repeats 3] [--refs build/web/refs] [--label name] [--out results.json]
import { writeFileSync, existsSync, readFileSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { runBench, type ModelInput, type Ref } from '../../src/bench/web_bench.js';
import type { Backend } from '../../src/backends/web_backend.js';
import { nodeEngineFactory, nodeEnv, readArrayBuffer, repoRoot } from './web_node_host.js';

const a = new Map<string, string>();
for (let i = 2; i < process.argv.length; i += 2) a.set(process.argv[i].replace(/^--/, ''), process.argv[i + 1]);
const models = (a.get('models') ?? '').split(',').filter(Boolean);
if (!models.length) { console.error('--models <a.sil,b.sil> required'); process.exit(2); }
const refsDir = a.get('refs') ?? path.join(repoRoot, 'build/web/refs');
const inputs: ModelInput[] = models.map((p) => {
  const name = path.basename(p, '.sil'), refPath = path.join(refsDir, name + '.ref.json');
  return { name, sil: readArrayBuffer(p), ref: existsSync(refPath) ? (JSON.parse(readFileSync(refPath, 'utf8')) as Ref) : undefined };
});
const rep = await runBench({
  models: inputs, createEngine: nodeEngineFactory(), env: nodeEnv(),
  backends: (a.get('backends') ?? 'wasm').split(',') as Backend[],
  promptTokens: Number(a.get('prompt') ?? 32), decodeTokens: Number(a.get('decode') ?? 64), repeats: Number(a.get('repeats') ?? 3),
});
rep.label = a.get('label') ?? 'node-wasm';
const out = a.get('out') ?? path.join(repoRoot, 'build/web/results', `${rep.timestamp.replace(/[:.]/g, '-')}-${rep.label}.json`);
mkdirSync(path.dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify(rep, null, 1));
console.log('wrote ' + out);
