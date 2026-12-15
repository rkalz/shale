// Node CLI (WASM backend only; WebGPU/hybrid need a browser -> web_browser_runner.ts).
//   node build/web/js/scripts/web/web_bench_cli.js --models models/a.sil[,b.sil]|suite|extended|shale|all [--backends wasm]
//        [--prompt 32] [--decode 64] [--repeats 3] [--adaptive 1] [--refs build/web/refs] [--label name] [--out results.json] [--md-out path.md]
import { writeFileSync, existsSync, readFileSync, mkdirSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { runBench, resolveSuiteModels, type ModelInput, type Ref, type SuitePreset } from '../../src/bench/web_bench.js';
import { renderReport } from '../../src/bench/web_report.js';
import type { Backend } from '../../src/backends/web_backend.js';
import { nodeEngineFactory, nodeEnv, silInputFromFile, repoRoot } from './web_node_host.js';

const a = new Map<string, string>();
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (!argv[i].startsWith('--')) continue;
  const k = argv[i].slice(2), v = argv[i + 1];
  if (v === undefined || v.startsWith('--')) a.set(k, '1'); else { a.set(k, v); i++; }
}

if (a.has('suite')) {
  if (!a.has('models')) a.set('models', 'suite');
  if (!a.has('adaptive')) a.set('adaptive', '1');
  if (!a.has('repeats')) a.set('repeats', '1');
  if (!a.has('label')) a.set('label', 'node-suite');
}

const rawModels = (a.get('models') ?? '').trim();
if (!rawModels) { console.error('--models <a.sil,b.sil|suite|extended|shale|all> required'); process.exit(2); }

const modelsDir = path.join(repoRoot, 'models');
let modelPaths: string[];
if (['suite', 'canonical', 'extended', 'shale', 'all'].includes(rawModels)) {
  const preset: SuitePreset = rawModels === 'suite' ? 'canonical' : (rawModels as SuitePreset);
  const avail = existsSync(modelsDir)
    ? readdirSync(modelsDir)
        .filter((f) => f.endsWith('.sil'))
        .map((f) => ({ name: path.basename(f, '.sil'), bytes: statSync(path.join(modelsDir, f)).size }))
    : [];
  modelPaths = resolveSuiteModels(preset, avail).map((n) => path.join(modelsDir, `${n}.sil`));
} else {
  modelPaths = rawModels.split(',').filter(Boolean).map((p) => (existsSync(p) ? p : path.join(modelsDir, p.endsWith('.sil') ? p : `${p}.sil`)));
}
if (!modelPaths.length) { console.error('No matching .sil models found under models/'); process.exit(2); }

const refsDir = a.get('refs') ?? path.join(repoRoot, 'build/web/refs');
const inputs: ModelInput[] = modelPaths.map((p) => {
  const name = path.basename(p, '.sil');
  const refPath = path.join(refsDir, name + '.ref.json');
  return {
    name,
    load: async () => ({
      sil: silInputFromFile(p),
      ref: existsSync(refPath) ? (JSON.parse(readFileSync(refPath, 'utf8')) as Ref) : undefined,
    }),
  };
});

const rep = await runBench({
  models: inputs,
  createEngine: nodeEngineFactory({
    threads: a.has('threads') ? (a.get('threads') === 'auto' ? 'auto' : Number(a.get('threads'))) : 'auto',
  }),
  env: nodeEnv(),
  backends: (a.get('backends') ?? 'wasm').split(',') as Backend[],
  promptTokens: Number(a.get('prompt') ?? 32),
  decodeTokens: Number(a.get('decode') ?? 64),
  repeats: Number(a.get('repeats') ?? 3),
  adaptiveTokens: a.get('adaptive') === '1',
});
rep.label = a.get('label') ?? 'node-wasm';
const out = a.get('out') ?? path.join(repoRoot, 'build/web/results', `${rep.timestamp.replace(/[:.]/g, '-')}-${rep.label}.json`);
mkdirSync(path.dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify(rep, null, 1));
const mdOut = a.get('md-out');
if (mdOut) {
  mkdirSync(path.dirname(mdOut), { recursive: true });
  writeFileSync(mdOut, renderReport(rep).md + '\n');
  console.log('wrote ' + mdOut);
}
console.log('wrote ' + out);
