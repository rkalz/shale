// Automated browser benchmark: serves the repo, launches Chrome with WebGPU, runs src/ui/web/bench.html and
// saves the JSON report (+ Markdown).   node build/web/js/scripts/web/web_browser_runner.js [options]
//   --suite             run canonical multi-model suite (2M -> 1.1B) with adaptive token budgets
//   --models a,b|suite|shale|all   model names under models/ (default shale_13m_15k_best_t158)
//   --backends wasm,webgpu,hybrid   --splits auto|sweep|1,2,3   --prompt 32 --decode 64 --repeats 3 --adaptive 1
//   --label name   --chrome /path/to/chrome   --headed   --out file.json   --md-out docs/ports/web/BENCHMARKS.md   --port 8137
import http from 'node:http';
import { createReadStream, existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import type { BenchReport } from '../../src/bench/web_bench.js';
import { renderReport } from '../../src/bench/web_report.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../../../../..'); // build/web/js/scripts/web -> repo root
const args = new Map<string, string>();
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (!argv[i].startsWith('--')) continue;
  const k = argv[i].slice(2), v = argv[i + 1];
  if (v === undefined || v.startsWith('--')) args.set(k, '1'); else { args.set(k, v); i++; }
}

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.wgsl': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
};
const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent((req.url ?? '/').split('?')[0]);
  if (urlPath === '/favicon.ico') { res.writeHead(204); res.end(); return; }
  const p = path.join(root, urlPath);
  if (!p.startsWith(root) || !existsSync(p) || !statSync(p).isFile()) { res.writeHead(404); res.end(); return; }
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

const candidates = [args.get('chrome'), process.env.CHROME_PATH, '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome', '/usr/bin/chromium', 'C:/Program Files/Google/Chrome/Application/chrome.exe'];
const exe = candidates.find((c) => c && existsSync(c));
if (!exe) { console.error('Chrome not found; pass --chrome or set CHROME_PATH'); process.exit(2); }

const chromeArgs = [
  '--enable-unsafe-webgpu', '--enable-features=WebGPU',
  '--enable-dawn-features=allow_unsafe_apis,disable_timestamp_query_conversion',
  '--ignore-gpu-blocklist', '--no-first-run',
];
if (process.platform === 'darwin') chromeArgs.push('--use-angle=metal');
const browser = await puppeteer.launch({
  executablePath: exe, headless: !args.has('headed'),
  args: chromeArgs,
});
let code = 0;
try {
  const page = await browser.newPage();
  page.on('console', (m) => { if (m.type() === 'error') console.error('[page]', m.text()); });
  page.on('pageerror', (e) => console.error('[pageerror]', String(e)));
  const q = new URLSearchParams({ auto: '1' });
  if (args.has('suite')) {
    if (!args.has('models')) args.set('models', 'suite');
    if (!args.has('adaptive')) args.set('adaptive', '1');
    if (!args.has('repeats')) args.set('repeats', '1');
    if (!args.has('decode')) args.set('decode', '32');
    if (!args.has('prompt')) args.set('prompt', '16');
    if (!args.has('label')) args.set('label', 'suite');
  }
  for (const k of ['models', 'backends', 'splits', 'prompt', 'decode', 'repeats', 'adaptive', 'label']) { const v = args.get(k); if (v) q.set(k, v); }
  await page.goto(`${base}/src/ui/web/bench.html?${q}`);
  let seen = 0;
  const timeoutMs = Number(args.get('timeout') ?? 900) * 1000, t0 = Date.now();
  for (;;) {
    const st = await page.evaluate(() => ({ done: window.__BENCH_DONE__ === true, log: document.getElementById('log')?.textContent ?? '' }));
    const lines = st.log.split('\n');
    for (; seen < lines.length; seen++) if (lines[seen]) console.log(lines[seen]);
    if (st.done) break;
    if (Date.now() - t0 > timeoutMs) throw new Error('benchmark timed out');
    await new Promise((r) => setTimeout(r, 500));
  }
  const err = await page.evaluate(() => window.__BENCH_ERROR__);
  if (err) throw new Error(err);
  const rep = await page.evaluate(() => window.__BENCH_RESULT__) as BenchReport;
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
  console.error(e instanceof Error ? e.message : e); code = 1;
} finally {
  await browser.close(); server.close();
}
process.exit(code);
