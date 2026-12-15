// Unified cross-browser headless automation driver for Chrome (CDP/Puppeteer + WebGPU + WebNN),
// Firefox (WebDriver BiDi / Puppeteer), and Ladybird (`ladybird-driver` W3C WebDriver HTTP).
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { createReadStream, existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import type http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import puppeteer, { type Browser, type Page } from 'puppeteer-core';

export type BrowserKind = 'chrome' | 'firefox' | 'ladybird';

export const CHROME_WEBNN_FEATURES =
  'WebMachineLearningNeuralNetwork,WebMachineLearningNeuralNetworkExperimental,WebNNCoreML,WebNNCoreMLExplicitGPUOrNPU';

export interface LaunchBrowserOptions {
  browser: BrowserKind;
  executablePath?: string;
  headless?: boolean;
  extraArgs?: string[];
}

export interface BrowserSession {
  readonly browser: BrowserKind;
  readonly executablePath: string;
  readonly errors: string[];
  goto(url: string): Promise<void>;
  evalSync<T>(puppeteerFn: () => T, webdriverReturnBody: string): Promise<T>;
  close(): Promise<void>;
}

const STATIC_MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.wgsl': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
  '.sil': 'application/octet-stream',
  '.silbpe': 'application/octet-stream',
};

/**
 * Serve static repository files with COOP/COEP headers (`SharedArrayBuffer` enabled) and
 * RFC 7233 `Range: bytes=start-end` (`206 Partial Content`) for >2 GiB `.sil` model streaming.
 */
export function serveStaticFileWithRange(root: string, req: http.IncomingMessage, res: http.ServerResponse): void {
  const rootWithSep = root.endsWith(path.sep) ? root : root + path.sep;
  const urlPath = decodeURIComponent((req.url ?? '/').split('?')[0]);
  if (urlPath === '/favicon.ico') { res.writeHead(204); res.end(); return; }
  const p = path.resolve(root, urlPath.replace(/^\/+/, ''));
  if ((p !== root && !p.startsWith(rootWithSep)) || !existsSync(p) || !statSync(p).isFile()) {
    res.writeHead(404);
    res.end();
    return;
  }
  const total = statSync(p).size;
  const baseHeaders: Record<string, string | number> = {
    'content-type': STATIC_MIME[path.extname(p)] ?? 'application/octet-stream',
    'accept-ranges': 'bytes',
    'cross-origin-opener-policy': 'same-origin',
    'cross-origin-embedder-policy': 'require-corp',
    'cross-origin-resource-policy': 'same-origin',
  };
  const rangeHdr = req.headers.range;
  if (typeof rangeHdr === 'string') {
    const m = /^bytes=(\d+)-(\d*)$/.exec(rangeHdr.trim());
    if (m) {
      const start = Number(m[1]);
      const end = m[2] ? Math.min(total - 1, Number(m[2])) : (total - 1);
      if (start >= total || start > end) {
        res.writeHead(416, { ...baseHeaders, 'content-range': `bytes */${total}` });
        res.end();
        return;
      }
      res.writeHead(206, {
        ...baseHeaders,
        'content-range': `bytes ${start}-${end}/${total}`,
        'content-length': end - start + 1,
      });
      createReadStream(p, { start, end }).pipe(res);
      return;
    }
  }
  res.writeHead(200, { ...baseHeaders, 'content-length': total });
  createReadStream(p).pipe(res);
}

function chromeManagedPolicyBlocksLoopback(): boolean {
  if (process.platform !== 'linux') return false;
  for (const dir of ['/etc/chromium/policies/managed', '/etc/opt/chrome/policies/managed']) {
    if (!existsSync(dir)) continue;
    try {
      for (const f of readdirSync(dir)) {
        if (!f.endsWith('.json')) continue;
        const txt = readFileSync(path.join(dir, f), 'utf8');
        if (txt.includes('URLBlocklist') && (txt.includes('127.0.0.1') || txt.includes('localhost'))) {
          return true;
        }
      }
    } catch { /* ignore */ }
  }
  return false;
}

/**
 * Return the loopback origin + any browser flags required to reach `127.0.0.1:<port>` as a Secure Context.
 * Automatically maps `shale.test -> 127.0.0.1` when managed Linux Chrome policy blocks `localhost`/`127.0.0.1`.
 */
export function resolveLocalTestOrigin(port: number, kind: BrowserKind): { origin: string; extraArgs: string[] } {
  if (kind === 'chrome' && chromeManagedPolicyBlocksLoopback()) {
    const origin = `http://shale.test:${port}`;
    return {
      origin,
      extraArgs: [
        '--host-resolver-rules=MAP shale.test 127.0.0.1',
        `--unsafely-treat-insecure-origin-as-secure=${origin}`,
      ],
    };
  }
  return { origin: `http://127.0.0.1:${port}`, extraArgs: [] };
}

function detectHeadlessLinuxVulkanIcd(): string | undefined {
  if (process.platform !== 'linux' || process.env.VK_ICD_FILENAMES || existsSync('/dev/dri')) return undefined;
  for (const icd of [
    '/usr/share/vulkan/icd.d/lvp_icd.x86_64.json',
    '/usr/share/vulkan/icd.d/lvp_icd.aarch64.json',
    '/usr/share/vulkan/icd.d/lvp_icd.json',
  ]) {
    if (existsSync(icd)) return icd;
  }
  return undefined;
}

function tryWhich(cmd: string): string | null {
  try {
    const bin = process.platform === 'win32' ? 'where.exe' : 'which';
    const out = execFileSync(bin, [cmd], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })
      .split(/\r?\n/)[0]?.trim() ?? '';
    return out && existsSync(out) ? out : null;
  } catch {
    return null;
  }
}

function tryDpkgFind(pkg: string, suffix: string): string | null {
  if (process.platform !== 'linux') return null;
  try {
    const out = execFileSync('dpkg', ['-L', pkg], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
    const hit = out.split('\n').map((s) => s.trim()).find((s) => s.endsWith(suffix) && existsSync(s));
    return hit ?? null;
  } catch {
    return null;
  }
}

export function resolveBrowserExecutable(kind: BrowserKind, explicit?: string): string | null {
  if (explicit && existsSync(explicit)) return explicit;
  if (kind === 'chrome') {
    const cands = [
      process.env.CHROME_PATH,
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      '/usr/bin/google-chrome',
      '/usr/bin/google-chrome-stable',
      '/usr/bin/chromium',
      '/usr/bin/chromium-browser',
      'C:/Program Files/Google/Chrome/Application/chrome.exe',
      'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    ];
    return cands.find((c): c is string => Boolean(c && existsSync(c))) ?? tryWhich('google-chrome') ?? tryWhich('chromium') ?? tryWhich('chrome');
  }
  if (kind === 'firefox') {
    const cands = [
      process.env.FIREFOX_PATH,
      '/Applications/Firefox.app/Contents/MacOS/firefox',
      '/usr/bin/firefox',
      '/usr/bin/firefox-esr',
      '/usr/local/bin/firefox',
      '/snap/bin/firefox',
      'C:/Program Files/Mozilla Firefox/firefox.exe',
      'C:/Program Files (x86)/Mozilla Firefox/firefox.exe',
    ];
    return cands.find((c): c is string => Boolean(c && existsSync(c))) ?? tryWhich('firefox') ?? tryWhich('firefox-esr');
  }
  // ladybird (`ladybird-driver` W3C WebDriver binary)
  const lbCands = [
    process.env.LADYBIRD_DRIVER_PATH,
    '/Applications/Ladybird.app/Contents/MacOS/ladybird-driver',
    '/usr/libexec/ladybird-driver',
    '/usr/lib/ladybird/ladybird-driver',
    '/usr/lib/x86_64-linux-gnu/ladybird/ladybird-driver',
    '/usr/lib/aarch64-linux-gnu/ladybird/ladybird-driver',
    '/opt/ladybird/libexec/ladybird-driver',
    '/opt/ladybird/bin/ladybird-driver',
    '/usr/bin/ladybird-driver',
    '/usr/local/libexec/ladybird-driver',
    '/usr/local/bin/ladybird-driver',
  ];
  return lbCands.find((c): c is string => Boolean(c && existsSync(c)))
    ?? tryWhich('ladybird-driver')
    ?? tryDpkgFind('ladybird', '/ladybird-driver');
}

async function allocateFreePort(): Promise<number> {
  return new Promise<number>((resolve, reject) => {
    const srv = net.createServer();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const port = (srv.address() as net.AddressInfo).port;
      srv.close(() => resolve(port));
    });
  });
}

async function launchPuppeteerSession(
  kind: 'chrome' | 'firefox',
  exe: string,
  headless: boolean,
  extraArgs: string[],
): Promise<BrowserSession> {
  const errors: string[] = [];
  let browser: Browser;
  if (kind === 'chrome') {
    const vulkanFeat = process.platform === 'linux' ? ',Vulkan' : '';
    const baseArgs = [
      '--no-sandbox',
      '--disable-setuid-sandbox',
      '--disable-dev-shm-usage',
      '--no-first-run',
      '--ignore-gpu-blocklist',
      '--enable-unsafe-webgpu',
      '--enable-dawn-features=allow_unsafe_apis,disable_timestamp_query_conversion',
      '--disable_webnn_for_npu=0',
      `--enable-features=PdfOopif,WebGPU${vulkanFeat},${CHROME_WEBNN_FEATURES}`,
    ];
    const lvpIcd = detectHeadlessLinuxVulkanIcd();
    const launchEnv = lvpIcd ? { ...process.env, VK_ICD_FILENAMES: lvpIcd } : process.env;
    browser = await puppeteer.launch({
      browser: 'chrome',
      executablePath: exe,
      headless,
      env: launchEnv,
      ignoreDefaultArgs: ['--enable-features=PdfOopif'],
      args: [...baseArgs, ...extraArgs],
    });
  } else {
    browser = await puppeteer.launch({
      browser: 'firefox',
      executablePath: exe,
      headless,
      extraPrefsFirefox: {
        'dom.webgpu.enabled': true,
      },
    });
  }
  const page: Page = await browser.newPage();
  page.on('console', (m) => { if (m.type() === 'error') errors.push(`[${kind}] ${m.text()}`); });
  page.on('pageerror', (e) => errors.push(`[${kind}:pageerror] ${String(e)}`));

  return {
    browser: kind,
    executablePath: exe,
    errors,
    async goto(url: string): Promise<void> {
      await page.goto(url);
    },
    async evalSync<T>(puppeteerFn: () => T): Promise<T> {
      return page.evaluate(puppeteerFn);
    },
    async close(): Promise<void> {
      await browser.close();
    },
  };
}

async function launchLadybirdSession(
  exe: string,
  headless: boolean,
  extraArgs: string[],
): Promise<BrowserSession> {
  const errors: string[] = [];
  const port = await allocateFreePort();
  const profileDir = mkdtempSync(path.join(os.tmpdir(), 'shale-ladybird-'));
  const driverArgs = [
    '--disable-sandbox',
    '--force-cpu-painting',
    '--listen-address', '127.0.0.1',
    '--port', String(port),
    '--profile-path', profileDir,
    ...(headless ? ['--headless'] : []),
    ...extraArgs,
  ];

  const childEnv: NodeJS.ProcessEnv = {
    ...process.env,
    ...(process.platform === 'linux' && !process.env.DISPLAY && !process.env.WAYLAND_DISPLAY
      ? { QT_QPA_PLATFORM: process.env.QT_QPA_PLATFORM ?? 'offscreen' }
      : {}),
  };
  const proc: ChildProcess = spawn(exe, driverArgs, { stdio: ['ignore', 'pipe', 'pipe'], env: childEnv });
  let driverLog = '';
  proc.stdout?.on('data', (d: Buffer) => { driverLog += d.toString(); });
  proc.stderr?.on('data', (d: Buffer) => { driverLog += d.toString(); });

  const baseUrl = `http://127.0.0.1:${port}`;
  const wdRequest = async <R>(method: string, route: string, body?: unknown): Promise<R> => {
    const resp = await fetch(`${baseUrl}${route}`, {
      method,
      headers: { 'content-type': 'application/json' },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const json = (await resp.json()) as { value?: unknown };
    if (!resp.ok) {
      const errDetail = typeof json?.value === 'object' && json.value !== null ? JSON.stringify(json.value) : resp.statusText;
      throw new Error(`Ladybird WebDriver ${method} ${route} -> HTTP ${resp.status}: ${errDetail}`);
    }
    return ('value' in json ? json.value : json) as R;
  };

  let ready = false;
  for (let i = 0; i < 60; i++) {
    if (proc.exitCode !== null) {
      throw new Error(`ladybird-driver exited prematurely (code ${proc.exitCode}):\n${driverLog}`);
    }
    try {
      const st = await wdRequest<{ ready?: boolean }>('GET', '/status');
      if (st && st.ready !== false) { ready = true; break; }
    } catch { /* wait for socket */ }
    await new Promise((r) => setTimeout(r, 250));
  }
  if (!ready) {
    proc.kill();
    rmSync(profileDir, { recursive: true, force: true });
    throw new Error(`ladybird-driver failed to listen on 127.0.0.1:${port}:\n${driverLog}`);
  }

  let sessionId = '';
  try {
    const sess = await wdRequest<{ sessionId?: string }>('POST', '/session', {
      capabilities: { alwaysMatch: {} },
    });
    sessionId = sess.sessionId ?? '';
    if (!sessionId) throw new Error('ladybird-driver returned empty sessionId');
  } catch (e) {
    proc.kill();
    rmSync(profileDir, { recursive: true, force: true });
    throw e;
  }

  return {
    browser: 'ladybird',
    executablePath: exe,
    errors,
    async goto(url: string): Promise<void> {
      await wdRequest('POST', `/session/${sessionId}/url`, { url });
    },
    async evalSync<T>(_puppeteerFn: () => T, webdriverReturnBody: string): Promise<T> {
      return wdRequest<T>('POST', `/session/${sessionId}/execute/sync`, {
        script: webdriverReturnBody,
        args: [],
      });
    },
    async close(): Promise<void> {
      try {
        if (sessionId) await wdRequest('DELETE', `/session/${sessionId}`);
      } catch { /* ignore */ }
      try { proc.kill(); } catch { /* ignore */ }
      try { rmSync(profileDir, { recursive: true, force: true }); } catch { /* ignore */ }
    },
  };
}

export async function launchBrowserSession(opts: LaunchBrowserOptions): Promise<BrowserSession> {
  const exe = resolveBrowserExecutable(opts.browser, opts.executablePath);
  if (!exe) {
    throw new Error(`${opts.browser} executable not found; install ${opts.browser} or set ${opts.browser.toUpperCase()}_PATH`);
  }
  const headless = opts.headless ?? true;
  const extraArgs = opts.extraArgs ?? [];
  if (opts.browser === 'ladybird') {
    return launchLadybirdSession(exe, headless, extraArgs);
  }
  return launchPuppeteerSession(opts.browser, exe, headless, extraArgs);
}
