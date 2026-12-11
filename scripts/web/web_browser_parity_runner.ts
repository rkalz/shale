// Automated browser WebGPU + Hybrid + WASM parity runner: serves the repo, launches headless Chrome
// (Metal on macOS, Mesa Lavapipe / SwiftShader Vulkan on Linux CI), runs src/ui/web/parity.html,
// and exits 0 iff all 40 checks (6 architectures x wasm/webgpu/hybrid fixed+auto+adversarial KV-migration) pass.
import http from 'node:http';
import { createReadStream, existsSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../../../../..');

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.wgsl': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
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

await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${(server.address() as { port: number }).port}`;

const candidates = [
  process.env.CHROME_PATH,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/google-chrome-stable',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
];
const exe = candidates.find((c) => c && existsSync(c));
if (!exe) { console.error('Chrome/Chromium not found; set CHROME_PATH'); process.exit(2); }

const baseArgs = [
  '--no-sandbox',
  '--disable-setuid-sandbox',
  '--disable-dev-shm-usage',
  '--enable-unsafe-webgpu',
  '--enable-features=WebGPU,Vulkan',
  '--ignore-gpu-blocklist',
  '--no-first-run',
];

const attempts: string[][] = process.platform === 'darwin'
  ? [['--use-angle=metal']]
  : process.platform === 'linux'
    ? [
        ['--use-angle=vulkan'],
        ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-webgpu-adapter=swiftshader'],
      ]
    : [[]];

async function tryRun(extraArgs: string[]): Promise<{ ok: boolean; lines: string[] }> {
  const browser = await puppeteer.launch({ executablePath: exe!, headless: true, args: [...baseArgs, ...extraArgs] });
  const collected: string[] = [];
  try {
    const page = await browser.newPage();
    page.on('console', (m) => { if (m.type() === 'error') collected.push('[page] ' + m.text()); });
    page.on('pageerror', (e) => collected.push('[pageerror] ' + String(e)));
    await page.goto(`${base}/src/ui/web/parity.html`);
    const t0 = Date.now();
    for (;;) {
      const st = await page.evaluate(() => ({
        title: document.title,
        txt: document.getElementById('o')?.textContent ?? '',
      }));
      if (st.title === 'PARITY-OK') {
        return { ok: true, lines: st.txt.split('\n').filter((l) => l && l !== 'running…') };
      }
      if (st.title === 'PARITY-FAIL' || st.title === 'PARITY-ERROR') {
        return { ok: false, lines: [...collected, ...st.txt.split('\n').filter(Boolean)] };
      }
      if (Date.now() - t0 > 120_000) {
        return { ok: false, lines: [...collected, 'ERROR browser parity timed out'] };
      }
      await new Promise((r) => setTimeout(r, 250));
    }
  } finally {
    await browser.close();
  }
}

let passed = false;
let lastLines: string[] = [];
for (const extra of attempts) {
  const res = await tryRun(extra);
  lastLines = res.lines;
  if (res.ok) { passed = true; break; }
}
for (const l of lastLines) console.log(l);
server.close();
process.exit(passed ? 0 : 1);
