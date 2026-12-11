// WebGPU-specific: adapter/device acquisition and capability reporting (needs `navigator.gpu`).

export interface WebGpuInfo {
  vendor?: string; architecture?: string; device?: string; description?: string;
  features: string[]; limits: Record<string, number>;
}

/** Snapshot of what this browser's WebGPU offers (for the UI / bug reports). */
export async function describeWebGpu(): Promise<WebGpuInfo | null> {
  if (typeof navigator === 'undefined' || !navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter();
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
  const dev = await adapter.requestDevice({ requiredFeatures, requiredLimits: {
    maxStorageBufferBindingSize: l.maxStorageBufferBindingSize, maxBufferSize: l.maxBufferSize } });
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
