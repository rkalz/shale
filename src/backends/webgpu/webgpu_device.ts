// WebGPU-specific: adapter/device acquisition and capability reporting (needs `navigator.gpu`).

export interface WebGpuInfo {
  vendor?: string; architecture?: string; device?: string; description?: string;
  features: string[]; limits: Record<string, number>;
}

export interface WebGpuDiagnosis {
  reason: 'insecure-context' | 'no-api' | 'no-adapter';
  message: string;
  httpsUrl?: string;
}

/** Explain why WebGPU is unavailable (most commonly plain HTTP over LAN on iPhone / iPad / mobile). */
export function diagnoseWebGpuUnavailable(hadApi: boolean): WebGpuDiagnosis {
  if (typeof window !== 'undefined' && !window.isSecureContext) {
    const httpsPort = location.port === '8137' ? '8443' : (location.port || '8443');
    const httpsUrl = `https://${location.hostname}:${httpsPort}${location.pathname}${location.search}`;
    return {
      reason: 'insecure-context',
      httpsUrl,
      message: `WebGPU requires HTTPS on LAN / mobile devices (current origin ${location.origin} is plain HTTP, so Safari/Chrome hide navigator.gpu). Run "make web-serve" and open ${httpsUrl}.`,
    };
  }
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const isIos = /\b(iPhone|iPad|iPod)\b/i.test(ua) || (/Macintosh/i.test(ua) && typeof navigator !== 'undefined' && navigator.maxTouchPoints > 1);
  if (isIos) {
    return {
      reason: hadApi ? 'no-adapter' : 'no-api',
      message: 'WebGPU is unavailable in iOS Safari. If on iOS < 18.2, enable Settings → Apps → Safari → Advanced → Feature Flags → WebGPU and reload over HTTPS.',
    };
  }
  return {
    reason: hadApi ? 'no-adapter' : 'no-api',
    message: hadApi
      ? 'navigator.gpu is present, but requestAdapter() returned null (GPU blocklisted or unavailable).'
      : 'WebGPU (navigator.gpu) is not exposed by this browser.',
  };
}

/** Snapshot of what this browser's WebGPU offers (for the UI / bug reports). */
export async function describeWebGpu(): Promise<WebGpuInfo | null> {
  if (typeof navigator === 'undefined' || !navigator.gpu) return null;
  let adapter: GPUAdapter | null = null;
  try {
    adapter = await navigator.gpu.requestAdapter();
  } catch {
    return null;
  }
  if (!adapter) return null;
  const info = adapter.info;
  return {
    vendor: info?.vendor, architecture: info?.architecture, device: info?.device, description: info?.description,
    features: [...adapter.features],
    limits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX,
    },
  };
}

const isFirefoxWebGpu = typeof navigator !== 'undefined' && /\bFirefox\//i.test(navigator.userAgent);
const ffChannel: MessageChannel | null = isFirefoxWebGpu && typeof MessageChannel !== 'undefined' ? new MessageChannel() : null;

/**
 * Work around Firefox Bug 1870699 (`POLL_TIME_MS = 100` in `dom/webgpu/ipc/WebGPUParent.cpp`):
 * Firefox resolves `mapAsync` and `onSubmittedWorkDone` on a 100 ms (10 Hz) timer unless a
 * `queue.submit([])` IPC message triggers an immediate `wgpu` device poll.
 * Uses `MessageChannel` (~0.3 ms) for the first 15 ms to avoid HTML5's 4 ms `setTimeout` clamp on
 * sub-millisecond models, then `setTimeout(..., 1)` for longer dispatches. Zero cost on Chrome/Safari.
 */
export function awaitGpu<T>(device: GPUDevice, promise: Promise<T>): Promise<T> {
  if (!isFirefoxWebGpu) return promise;
  let done = false;
  let timer = 0;
  const tStart = performance.now();
  let lastSubmit = tStart;
  const poll = (): void => {
    if (done) return;
    const now = performance.now();
    if (now - lastSubmit >= 0.3) {
      lastSubmit = now;
      try { device.queue.submit([]); } catch { return; }
    }
    if (ffChannel && now - tStart < 15.0) {
      ffChannel.port1.onmessage = poll;
      ffChannel.port2.postMessage(0);
    } else {
      timer = setTimeout(poll, 1) as unknown as number;
    }
  };
  if (ffChannel) {
    ffChannel.port1.onmessage = poll;
    ffChannel.port2.postMessage(0);
  } else {
    timer = setTimeout(poll, 0) as unknown as number;
  }
  return promise.finally(() => {
    done = true;
    if (ffChannel && ffChannel.port1.onmessage === poll) ffChannel.port1.onmessage = null;
    if (timer) clearTimeout(timer);
  });
}

let cachedDevice: GPUDevice | null = null;

export async function requestDevice(): Promise<GPUDevice> {
  if (cachedDevice) return cachedDevice;
  if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU is not available in this environment');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter found');
  const l = adapter.limits;
  const requiredFeatures: GPUFeatureName[] = [];
  if (adapter.features.has('timestamp-query')) requiredFeatures.push('timestamp-query');
  if (adapter.features.has('subgroups' as GPUFeatureName)) requiredFeatures.push('subgroups' as GPUFeatureName);
  const requiredLimits = {
    maxStorageBufferBindingSize: l.maxStorageBufferBindingSize,
    maxBufferSize: l.maxBufferSize,
  };
  let dev: GPUDevice;
  try {
    dev = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  } catch {
    const tsOnly: GPUFeatureName[] = adapter.features.has('timestamp-query') ? ['timestamp-query'] : [];
    try {
      dev = await adapter.requestDevice({ requiredFeatures: tsOnly, requiredLimits });
    } catch {
      try {
        dev = await adapter.requestDevice({ requiredLimits });
      } catch {
        dev = await adapter.requestDevice();
      }
    }
  }
  cachedDevice = dev;
  void dev.lost.then(() => { if (cachedDevice === dev) cachedDevice = null; });
  return dev;
}

/** Environment description for benchmark reports (browser UA, adapter info, device features). */
export async function describeWebGpuEnv(device: GPUDevice | null): Promise<Record<string, unknown>> {
  const env: Record<string, unknown> = {
    userAgent: navigator.userAgent, platform: navigator.platform, hardwareConcurrency: navigator.hardwareConcurrency,
  };
  if (device) {
    env.gpuFeatures = [...device.features];
    env.timestampQuery = device.features.has('timestamp-query');
    env.subgroups = device.features.has('subgroups' as GPUFeatureName);
    env.gpu = (await describeWebGpu()) ?? null;
  }
  return env;
}
