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

let cachedDevice: GPUDevice | null = null;

export async function requestDevice(): Promise<GPUDevice> {
  if (cachedDevice) return cachedDevice;
  if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU is not available in this environment');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter found');
  const l = adapter.limits;
  const requiredFeatures: GPUFeatureName[] = adapter.features.has('timestamp-query') ? ['timestamp-query'] : [];
  const requiredLimits = {
    maxStorageBufferBindingSize: l.maxStorageBufferBindingSize,
    maxBufferSize: l.maxBufferSize,
  };
  let dev: GPUDevice;
  try {
    dev = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  } catch {
    // iOS Safari / WebKit can reject optional timestamp-query or adapter-max limit requests under Jetsam caps
    try {
      dev = await adapter.requestDevice({ requiredLimits });
    } catch {
      dev = await adapter.requestDevice();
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
    env.gpu = (await describeWebGpu()) ?? null;
  }
  return env;
}
