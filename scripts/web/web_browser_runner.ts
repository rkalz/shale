// Automated cross-browser benchmark runner: serves the repo, launches Chrome / Firefox / Ladybird headlessly,
// runs `src/ui/web/bench.html`, and saves the JSON report (+ optional Markdown).
//   node build/web/js/scripts/web/web_browser_runner.js [options]
//   --browser chrome|firefox|ladybird   (default: chrome)
//   --suite                             run canonical multi-model suite (2M -> 1.1B) with adaptive token budgets
//   --models a,b|suite|shale|all        model names under models/ (default shale_13m_15k_best_t158)
//   --backends auto|wasm,webgpu,hybrid,webnn-cpu,webnn-gpu,webnn-npu
//   --splits auto|sweep|1,2,3   --prompt 32 --decode 64 --repeats 3 --adaptive 1
//   --label name   --chrome / --executable /path/to/bin   --headed   --out file.json   --md-out docs/ports/web/BENCHMARKS.md
import http from 'node:http';
import { createReadStream, existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { BenchReport } from '../../src/bench/web_bench.js';
import { renderReport } from '../../src/bench/web_report.js';
import { launchBrowserSession, type BrowserKind } from './web_browser_driver.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../../../../..');
const args = new Map<string, string>();
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (!argv[i].startsWith('--')) continue;
  const k = argv[i].slice(2), v = argv[i + 1];
  if (v === undefined || v.startsWith('--')) args.set(k, '1');
  else { args.set(k, v); i++; }
}

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.wgsl': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
};
const rootWithSep = root.endsWith(path.sep) ? root : root + path.sep;
const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent((req.url ?? '/').split('?')[0]);
  if (urlPath === '/favicon.ico') { res.writeHead(204); res.end(); return; }
  const p = path.resolve(root, urlPath.replace(/^\/+/, ''));
  if ((p !== root && !p.startsWith(rootWithSep)) || !existsSync(p) || !statSync(p).isFile()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, {
    'content-type': MIME[path.extname(p)] ?? 'application/octet-stream',
    'content-length': statSync(p).size,
    'cross-origin-opener-policy': 'same-origin',
    'cross-origin-embedder-policy': 'require-corp',
    'cross-origin-resource-policy': 'same-origin',
  });
  createReadStream(p).pipe(res);
});
const port = Number(args.get('port') ?? 0);
await new Promise<void>((r) => server.listen(port, '127.0.0.1', r));
const base = `http://127.0.0.1:${(server.address() as { port: number }).port}`;

const browserKind = (args.get('browser') ?? 'chrome').toLowerCase() as BrowserKind;
const extraArgs: string[] = [];
if (browserKind === 'chrome' && process.platform === 'darwin') extraArgs.push('--use-angle=metal');

const sess = await launchBrowserSession({
  browser: browserKind,
  executablePath: args.get('executable') ?? args.get('chrome'),
  headless: !args.has('headed'),
  extraArgs,
});

let code = 0;
try {
  const q = new URLSearchParams({ auto: '1' });
  if (args.has('suite')) {
    if (!args.has('models')) args.set('models', 'suite');
    if (!args.has('adaptive')) args.set('adaptive', '1');
    if (!args.has('repeats')) args.set('repeats', '1');
    if (!args.has('decode')) args.set('decode', '32');
    if (!args.has('prompt')) args.set('prompt', '16');
    if (!args.has('label')) args.set('label', 'suite');
  }
  if (!args.has('backends')) args.set('backends', 'auto');
  for (const k of ['models', 'backends', 'splits', 'prompt', 'decode', 'repeats', 'adaptive', 'label']) {
    const v = args.get(k);
    if (v) q.set(k, v);
  }
  await sess.goto(`${base}/src/ui/web/bench.html?${q}`);
  let seen = 0;
  const timeoutMs = Number(args.get('timeout') ?? 900) * 1000, t0 = Date.now();
  for (;;) {
    const st = await sess.evalSync(
      () => ({ done: window.__BENCH_DONE__ === true, log: document.getElementById('log')?.textContent ?? '' }),
      'return { done: window.__BENCH_DONE__ === true, log: (document.getElementById("log") && document.getElementById("log").textContent) || "" };',
    );
    const lines = st.log.split('\n');
    for (; seen < lines.length; seen++) if (lines[seen]) console.log(lines[seen]);
    if (st.done) break;
    if (Date.now() - t0 > timeoutMs) throw new Error(`${browserKind} benchmark timed out`);
    await new Promise((r) => setTimeout(r, 500));
  }
  const err = await sess.evalSync(
    () => window.__BENCH_ERROR__ ?? null,
    'return window.__BENCH_ERROR__ || null;',
  );
  if (err) throw new Error(err);
  const repJson = await sess.evalSync(
    () => JSON.stringify(window.__BENCH_RESULT__),
    'return JSON.stringify(window.__BENCH_RESULT__);',
  );
  const rep = JSON.parse(repJson) as BenchReport;
  const stamp = rep.timestamp.replace(/[:.]/g, '-');
  const out = args.get('out') ?? path.join(root, 'build/web/results', `${stamp}-${rep.label}.json`);
  mkdirSync(path.dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify(rep, null, 1));
  const { md, failures } = renderReport(rep);
  const mdOut = args.get('md-out');
  if (mdOut) {
    mkdirSync(path.dirname(mdOut), { recursive: true });
    writeFileSync(mdOut, md + '\n');
    console.log(`wrote ${mdOut}`);
  }
  console.log(`wrote ${out}`);
  if (failures.length) { console.error(failures.join('\n')); code = 1; }
} catch (e) {
  console.error(e instanceof Error ? e.message : e);
  code = 1;
} finally {
  await sess.close();
  server.close();
}
process.exit(code);
