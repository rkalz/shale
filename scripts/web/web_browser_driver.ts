// Unified cross-browser headless automation driver for Chrome (CDP/Puppeteer + WebGPU + WebNN),
// Firefox (WebDriver BiDi / Puppeteer), and Ladybird (`ladybird-driver` W3C WebDriver HTTP).
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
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
    browser = await puppeteer.launch({
      browser: 'chrome',
      executablePath: exe,
      headless,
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
