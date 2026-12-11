// Logging + lightweight profiling shared by every Shale web engine and the UI.
// Zero dependencies; engines accept an optional Telemetry and fall back to a silent one.

export type LogLevel = 'debug' | 'info' | 'warn' | 'error';
const LEVELS: Record<LogLevel, number> = { debug: 0, info: 1, warn: 2, error: 3 };

export interface LogEntry { t: number; level: LogLevel; msg: string; data?: unknown }
export interface PhaseStat { count: number; total: number; last: number; max: number; ema: number }
export type TelemetryEvent = { type: 'log'; entry: LogEntry } | { type: 'token'; ms: number };
export interface TelemetrySnapshot {
  tokPerSec: number;
  phases: Record<string, PhaseStat>;
  gauges: Record<string, number | string>;
  tokenMs: number[];
}

export class Telemetry {
  level: LogLevel;
  entries: LogEntry[] = [];
  phases = new Map<string, PhaseStat>();
  gauges = new Map<string, number | string>();
  tokenMs: number[] = [];
  private listeners = new Set<(e: TelemetryEvent) => void>();
  private t0 = performance.now();

  constructor(private opts: { level?: LogLevel; capacity?: number; console?: boolean } = {}) {
    this.level = opts.level ?? 'info';
  }
  get capacity(): number { return this.opts.capacity ?? 1000; }

  on(fn: (e: TelemetryEvent) => void): () => void { this.listeners.add(fn); return () => { this.listeners.delete(fn); }; }
  log(level: LogLevel, msg: string, data?: unknown): void {
    if (LEVELS[level] < LEVELS[this.level]) return;
    const e: LogEntry = { t: performance.now() - this.t0, level, msg, data };
    this.entries.push(e);
    if (this.entries.length > this.capacity) this.entries.shift();
    if (this.opts.console) console[level === 'debug' ? 'log' : level](`[shale ${e.t.toFixed(0)}ms] ${msg}`, data ?? '');
    for (const fn of this.listeners) fn({ type: 'log', entry: e });
  }
  debug(m: string, d?: unknown): void { this.log('debug', m, d); }
  info(m: string, d?: unknown): void { this.log('info', m, d); }
  warn(m: string, d?: unknown): void { this.log('warn', m, d); }
  error(m: string, d?: unknown): void { this.log('error', m, d); }

  record(name: string, ms: number): void {
    let p = this.phases.get(name);
    if (!p) { p = { count: 0, total: 0, last: 0, max: 0, ema: ms }; this.phases.set(name, p); }
    p.count++; p.total += ms; p.last = ms; if (ms > p.max) p.max = ms; p.ema = p.ema * 0.9 + ms * 0.1;
  }
  /** Time an async function under a phase name. */
  async time<T>(name: string, fn: () => Promise<T>): Promise<T> {
    const s = performance.now();
    try { return await fn(); } finally { this.record(name, performance.now() - s); }
  }
  timeSync<T>(name: string, fn: () => T): T {
    const s = performance.now();
    try { return fn(); } finally { this.record(name, performance.now() - s); }
  }
  token(ms: number): void {
    this.tokenMs.push(ms); if (this.tokenMs.length > 256) this.tokenMs.shift();
    for (const fn of this.listeners) fn({ type: 'token', ms });
  }
  gauge(name: string, v: number | string): void { this.gauges.set(name, v); }

  tokPerSec(): number {
    const w = this.tokenMs.slice(-32);
    if (!w.length) return 0;
    return 1000 * w.length / w.reduce((a, b) => a + b, 0);
  }
  snapshot(): TelemetrySnapshot {
    return {
      tokPerSec: this.tokPerSec(),
      phases: Object.fromEntries(this.phases),
      gauges: Object.fromEntries(this.gauges),
      tokenMs: this.tokenMs.slice(),
    };
  }
  reset(): void { this.phases.clear(); this.tokenMs.length = 0; }
  dump(): string {
    return this.entries.map((e) => `${(e.t / 1000).toFixed(3)} ${e.level.toUpperCase()} ${e.msg}${e.data ? ' ' + JSON.stringify(e.data) : ''}`).join('\n');
  }
}

export const silent = new Telemetry({ level: 'error', capacity: 1 });
