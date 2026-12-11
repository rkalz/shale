// Automated multi-browser parity & UI capability-hiding runner:
// Serves the repo and runs `src/ui/web/parity.html` + `src/ui/web/index.html` backend-option audit across:
//   --browser chrome|firefox|ladybird|all   (default: chrome)
//   --backends auto|wasm,webgpu,hybrid,...  (default: auto)
//   --require-gpu                           fail if WebGPU adapter is missing (default on chrome unless --backends wasm)
//   --require-webnn                         fail if WebNN NPU context is missing
//   --executable /path/to/browser-or-driver
import http from 'node:http';
import { createReadStream, existsSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchBrowserSession, resolveBrowserExecutable, type BrowserKind } from './web_browser_driver.js';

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

await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${(server.address() as { port: number }).port}`;

function chromeAttemptArgs(): string[][] {
  if (process.platform === 'darwin') return [['--use-angle=metal']];
  if (process.platform === 'linux') {
    return [
      ['--use-angle=vulkan'],
      ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-webgpu-adapter=swiftshader'],
    ];
  }
  if (process.platform === 'win32') {
    return [
      ['--use-angle=d3d11'],
      ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-webgpu-adapter=swiftshader'],
    ];
  }
  return [[]];
}

async function runSingleBrowserAttempt(
  kind: BrowserKind,
  extraArgs: string[],
): Promise<{ ok: boolean; lines: string[] }> {
  const sess = await launchBrowserSession({
    browser: kind,
    executablePath: args.get('executable'),
    headless: !args.has('headed'),
    extraArgs,
  });
  try {
    const q = new URLSearchParams();
    const bks = args.get('backends');
    if (bks) q.set('backends', bks);
    const defaultReqGpu = kind === 'chrome' && (!bks || bks === 'auto' || bks.includes('webgpu') || bks.includes('hybrid'));
    if (args.has('require-gpu') || defaultReqGpu) q.set('require_gpu', '1');
    if (args.has('require-webnn')) q.set('require_webnn', '1');

    await sess.goto(`${base}/src/ui/web/parity.html${q.toString() ? '?' + q.toString() : ''}`);
    const t0 = Date.now();
    let parityLines: string[] = [];
    let parityOk = false;
    for (;;) {
      const st = await sess.evalSync(
        () => ({ title: document.title, txt: document.getElementById('o')?.textContent ?? '' }),
        'return { title: document.title, txt: (document.getElementById("o") && document.getElementById("o").textContent) || "" };',
      );
      if (st.title === 'PARITY-OK') {
        parityOk = true;
        parityLines = st.txt.split('\n').filter((l) => l && l !== 'running…');
        break;
      }
      if (st.title === 'PARITY-FAIL' || st.title === 'PARITY-ERROR') {
        return { ok: false, lines: [...sess.errors, ...st.txt.split('\n').filter(Boolean)] };
      }
      if (Date.now() - t0 > 180_000) {
        return { ok: false, lines: [...sess.errors, `ERROR ${kind} browser parity timed out`] };
      }
      await new Promise((r) => setTimeout(r, 250));
    }

    // Verify index.html dynamically hides unavailable backends in <select id="r_bk">
    const capsLine = parityLines.find((l) => l.startsWith('CAPS ')) ?? '';
    const hasGpu = capsLine.includes('webgpu=yes');
    const hasWnCpu = /webnn=\[[^\]]*cpu/.test(capsLine);
    const hasWnGpu = /webnn=\[[^\]]*gpu/.test(capsLine);
    const hasWnNpu = /webnn=\[[^\]]*npu/.test(capsLine);

    const hasDefaultModel = existsSync(path.join(root, 'models', 'shale_13m_15k_best_t158.sil'));
    await sess.goto(`${base}/src/ui/web/index.html`);
    let uiOpts: string[] = [];
    let uiBadges: Record<string, boolean> = {};
    let uiCards: { titles: string[]; off: Record<string, boolean> } = { titles: [], off: {} };
    let profBarCount = 0;
    const tUi0 = Date.now();
    for (;;) {
      const uiState = await sess.evalSync(
        () => ({
          ready: document.getElementById('hwBadges')?.getAttribute('data-ready') === '1',
          opts: Array.from(document.querySelectorAll('#r_bk option')).map((o) => (o as HTMLOptionElement).value),
          cards: {
            titles: ['c_cpu', 'c_gpu', 'c_npu'].map((id) => document.querySelector(`#${id} .card-t`)?.textContent ?? ''),
            off: {
              cpu: document.getElementById('c_cpu')?.classList.contains('off') ?? true,
              gpu: document.getElementById('c_gpu')?.classList.contains('off') ?? true,
              npu: document.getElementById('c_npu')?.classList.contains('off') ?? true,
            },
          },
          profBars: document.querySelectorAll('#profBars .pbar').length,
          badges: {
            wasm: document.getElementById('b_wasm')?.classList.contains('on') ?? false,
            webgpu: document.getElementById('b_webgpu')?.classList.contains('on') ?? false,
            'webnn-cpu': document.getElementById('b_wn_cpu')?.classList.contains('on') ?? false,
            'webnn-gpu': document.getElementById('b_wn_gpu')?.classList.contains('on') ?? false,
            'webnn-npu': document.getElementById('b_wn_npu')?.classList.contains('on') ?? false,
          },
        }),
        'var hb = document.getElementById("hwBadges"); var os = document.querySelectorAll("#r_bk option"); var arr = []; for (var i = 0; i < os.length; i++) arr.push(os[i].value); var hasCls = function(id, c) { var e = document.getElementById(id); return !!(e && e.classList.contains(c)); }; var cTitle = function(id) { var e = document.querySelector("#" + id + " .card-t"); return e ? e.textContent : ""; }; return { ready: !!(hb && hb.getAttribute("data-ready") === "1"), opts: arr, cards: { titles: [cTitle("c_cpu"), cTitle("c_gpu"), cTitle("c_npu")], off: { cpu: hasCls("c_cpu", "off"), gpu: hasCls("c_gpu", "off"), npu: hasCls("c_npu", "off") } }, profBars: document.querySelectorAll("#profBars .pbar").length, badges: { wasm: hasCls("b_wasm", "on"), webgpu: hasCls("b_webgpu", "on"), "webnn-cpu": hasCls("b_wn_cpu", "on"), "webnn-gpu": hasCls("b_wn_gpu", "on"), "webnn-npu": hasCls("b_wn_npu", "on") } };',
      );
      if (uiState.ready && (!hasDefaultModel || uiState.profBars === 10)) {
        uiOpts = uiState.opts;
        uiBadges = uiState.badges;
        uiCards = uiState.cards;
        profBarCount = uiState.profBars;
        break;
      }
      if (Date.now() - tUi0 > 20_000) {
        uiOpts = uiState.opts;
        uiBadges = uiState.badges;
        uiCards = uiState.cards;
        profBarCount = uiState.profBars;
        break;
      }
      await new Promise((r) => setTimeout(r, 200));
    }

    const expectedOpts: string[] = [];
    if (hasGpu) expectedOpts.push('hybrid', 'webgpu');
    if (hasWnCpu) expectedOpts.push('webnn-cpu');
    if (hasWnGpu) expectedOpts.push('webnn-gpu');
    if (hasWnNpu) expectedOpts.push('webnn-npu');
    expectedOpts.push('wasm');

    const expectedBadges: Record<string, boolean> = {
      wasm: true,
      webgpu: hasGpu,
      'webnn-cpu': hasWnCpu,
      'webnn-gpu': hasWnGpu,
      'webnn-npu': hasWnNpu,
    };
    const badgeKeys = Object.keys(expectedBadges);
    const badgesMatch = badgeKeys.every((k) => uiBadges[k] === expectedBadges[k]);
    const badgeSummary = badgeKeys.map((k) => `${k}:${uiBadges[k] ? 'green' : 'gray'}`).join(',');
    const cardTitlesOk = uiCards.titles.join(',') === 'CPU,GPU,NPU';
    const cardsOffOk = uiCards.off.cpu === false
      && uiCards.off.gpu === !(hasGpu || hasWnGpu)
      && uiCards.off.npu === !hasWnNpu;
    const tmAndProfOk = cardTitlesOk && cardsOffOk && (!hasDefaultModel || profBarCount === 10);

    const uiMatch = uiOpts.length === expectedOpts.length && uiOpts.every((v, idx) => v === expectedOpts[idx]);
    parityLines.push(`${uiMatch ? 'PASS' : 'FAIL'} ui/backend-options  shown=[${uiOpts.join(',')}] expected=[${expectedOpts.join(',')}]`);
    parityLines.push(`${badgesMatch ? 'PASS' : 'FAIL'} ui/compute-badges   [${badgeSummary}]`);
    parityLines.push(`${tmAndProfOk ? 'PASS' : 'FAIL'} ui/tm-cards-and-prof cards=[${uiCards.titles.join(',')}] off=[cpu:${uiCards.off.cpu},gpu:${uiCards.off.gpu},npu:${uiCards.off.npu}] default_prof_bars=${profBarCount}`);

    return { ok: parityOk && uiMatch && badgesMatch && tmAndProfOk, lines: parityLines };
  } finally {
    await sess.close();
  }
}

const requested = (args.get('browser') ?? 'chrome').toLowerCase();
const browserList: BrowserKind[] = requested === 'all'
  ? (['chrome', 'firefox', 'ladybird'] as const).filter((k) => Boolean(resolveBrowserExecutable(k)))
  : (requested.split(',').map((s) => s.trim()).filter(Boolean) as BrowserKind[]);

if (!browserList.length) {
  console.error('No browsers discovered on host');
  server.close();
  process.exit(2);
}

for (const kind of browserList) {
  if (!resolveBrowserExecutable(kind, args.get('executable'))) {
    console.error(`${kind} executable not found; install ${kind} or pass --executable`);
    server.close();
    process.exit(2);
  }
}

async function runBrowserWithFallbacks(kind: BrowserKind): Promise<{ kind: BrowserKind; ok: boolean; lines: string[] }> {
  const attempts = kind === 'chrome' ? chromeAttemptArgs() : [[]];
  let lastLines: string[] = [];
  for (const extra of attempts) {
    try {
      const res = await runSingleBrowserAttempt(kind, extra);
      lastLines = res.lines;
      if (res.ok) return { kind, ok: true, lines: lastLines };
    } catch (e) {
      lastLines = [`ERROR launching ${kind}: ${e instanceof Error ? e.message : String(e)}`];
    }
  }
  return { kind, ok: false, lines: lastLines };
}

// Run all requested browsers concurrently
const results = await Promise.all(browserList.map((kind) => runBrowserWithFallbacks(kind)));
let allPassed = true;
for (const res of results) {
  console.log(`=== [${res.kind.toUpperCase()}] Headless Browser Parity & UI Capability Audit ===`);
  for (const l of res.lines) console.log(l);
  if (!res.ok) allPassed = false;
}

server.close();
process.exit(allPassed ? 0 : 1);
