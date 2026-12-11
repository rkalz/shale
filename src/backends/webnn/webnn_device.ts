// WebNN NPU device & context acquisition (`navigator.ml.createContext({ deviceType: 'npu' })`).
// Self-contained W3C WebNN TypeScript declarations so strict `tsc` needs no experimental DOM typings.

export type MLDataType = 'float32' | 'float16' | 'int32' | 'uint32' | 'int8' | 'uint8' | 'int4' | 'uint4';
export type MLDeviceType = 'npu' | 'gpu' | 'cpu';

export interface MLOperandDescriptor {
  dataType: MLDataType;
  shape: readonly number[];
}

export interface MLTensorDescriptor extends MLOperandDescriptor {
  readable?: boolean;
  writable?: boolean;
}

export interface MLOperand {
  dataType: MLDataType;
  shape: readonly number[];
}

export interface MLTensor {
  dataType: MLDataType;
  shape: readonly number[];
  readable: boolean;
  writable: boolean;
  destroy(): void;
}

export interface MLGraph {
  destroy?(): void;
}

export interface MLOpLimits {
  dataTypes?: readonly MLDataType[];
  rankRange?: { min: number; max: number };
}

export interface MLOpSupportLimits {
  preferredInputLayout?: string;
  maxTensorByteLength?: number;
  gemm?: { a?: MLOpLimits; b?: MLOpLimits; output?: MLOpLimits };
  matmul?: { a?: MLOpLimits; b?: MLOpLimits; output?: MLOpLimits };
  scatterElements?: { input?: MLOpLimits; indices?: MLOpLimits; updates?: MLOpLimits };
}

export interface MLContext {
  createTensor(descriptor: MLTensorDescriptor): Promise<MLTensor>;
  writeTensor(tensor: MLTensor, data: ArrayBuffer | ArrayBufferView): void;
  readTensor(tensor: MLTensor): Promise<ArrayBuffer>;
  dispatch(graph: MLGraph, inputs: Record<string, MLTensor>, outputs: Record<string, MLTensor>): void;
  opSupportLimits?(): MLOpSupportLimits;
  destroy?(): void;
  readonly lost?: Promise<{ message?: string }>;
}

export interface MLGraphBuilder {
  input(name: string, descriptor: MLOperandDescriptor): MLOperand;
  constant(descriptor: MLOperandDescriptor, buffer: ArrayBufferView): MLOperand;
  build(outputs: Record<string, MLOperand>): Promise<MLGraph>;
  add(a: MLOperand, b: MLOperand): MLOperand;
  sub(a: MLOperand, b: MLOperand): MLOperand;
  mul(a: MLOperand, b: MLOperand): MLOperand;
  div(a: MLOperand, b: MLOperand): MLOperand;
  matmul(a: MLOperand, b: MLOperand): MLOperand;
  gemm(a: MLOperand, b: MLOperand, options?: { c?: MLOperand; alpha?: number; beta?: number; aTranspose?: boolean; bTranspose?: boolean }): MLOperand;
  reduceMean(input: MLOperand, options?: { axes?: readonly number[]; keepDimensions?: boolean }): MLOperand;
  sqrt(input: MLOperand): MLOperand;
  relu(input: MLOperand): MLOperand;
  sigmoid(input: MLOperand): MLOperand;
  tanh(input: MLOperand): MLOperand;
  softmax(input: MLOperand, axis: number): MLOperand;
  reshape(input: MLOperand, newShape: readonly number[]): MLOperand;
  transpose(input: MLOperand, options?: { permutation?: readonly number[] }): MLOperand;
  slice(input: MLOperand, starts: readonly number[], sizes: readonly number[]): MLOperand;
  concat(inputs: readonly MLOperand[], axis: number): MLOperand;
  scatterElements(input: MLOperand, indices: MLOperand, updates: MLOperand, options?: { axis?: number }): MLOperand;
  cast(input: MLOperand, type: MLDataType): MLOperand;
  dequantizeLinear(input: MLOperand, scale: MLOperand, zeroPoint: MLOperand): MLOperand;
}

export interface ML {
  createContext(options?: { deviceType?: MLDeviceType; powerPreference?: 'default' | 'high-performance' | 'low-power' }): Promise<MLContext>;
}

export interface WebNnDeviceInfo {
  deviceType: MLDeviceType;
  maxTensorByteLength: number;
  float16Gemm: boolean;
}

export interface WebNnCapabilities {
  available: boolean;
  cpu: WebNnDeviceInfo | null;
  gpu: WebNnDeviceInfo | null;
  npu: WebNnDeviceInfo | null;
}

export const WEBNN_CHROME_FLAGS =
  '--enable-features=WebMachineLearningNeuralNetwork,WebMachineLearningNeuralNetworkExperimental,WebNNCoreML,WebNNCoreMLExplicitGPUOrNPU';

function getNavigatorMl(): ML | null {
  if (typeof navigator === 'undefined') return null;
  const nav = navigator as unknown as { ml?: ML };
  if (!nav.ml || typeof (globalThis as unknown as { MLGraphBuilder?: unknown }).MLGraphBuilder !== 'function') {
    return null;
  }
  return nav.ml;
}

export function createGraphBuilder(context: MLContext): MLGraphBuilder {
  const Ctor = (globalThis as unknown as { MLGraphBuilder: new (ctx: MLContext) => MLGraphBuilder }).MLGraphBuilder;
  return new Ctor(context);
}

const cachedContexts = new Map<MLDeviceType, Promise<MLContext>>();

/**
 * Acquire and cache a hardware WebNN `MLContext` for `deviceType` (`'cpu' | 'gpu' | 'npu'`).
 * Rejects cleanly when WebNN is disabled or the requested device type is unsupported on the host.
 */
export async function requestWebNnContext(deviceType: MLDeviceType = 'npu'): Promise<MLContext> {
  let pending = cachedContexts.get(deviceType);
  if (!pending) {
    pending = (async () => {
      const ml = getNavigatorMl();
      if (!ml) {
        throw new Error(`WebNN API (navigator.ml) is not available; launch Chrome with ${WEBNN_CHROME_FLAGS}`);
      }
      const ctx = await ml.createContext({ deviceType });
      ctx.lost?.then(() => { cachedContexts.delete(deviceType); });
      return ctx;
    })().catch((err) => {
      cachedContexts.delete(deviceType);
      throw err;
    });
    cachedContexts.set(deviceType, pending);
  }
  return pending;
}

export async function describeWebNnDevice(deviceType: MLDeviceType): Promise<WebNnDeviceInfo | null> {
  if (!getNavigatorMl()) return null;
  try {
    const ctx = await requestWebNnContext(deviceType);
    // Smoke-build a tiny 2x2 gemm graph + tensor to confirm the OS/driver backend can compile & allocate on this device
    const bd = createGraphBuilder(ctx);
    const a = bd.input('a', { dataType: 'float32', shape: [1, 2] });
    const b = bd.constant({ dataType: 'float32', shape: [2, 2] }, new Float32Array([1, 0, 0, 1]));
    const g = await bd.build({ y: bd.gemm(a, b, { bTranspose: true }) });
    const t = await ctx.createTensor({ dataType: 'float32', shape: [1, 2], readable: true, writable: true });
    t.destroy();
    g.destroy?.();
    const lim = ctx.opSupportLimits?.();
    const float16Gemm = lim?.gemm?.a?.dataTypes ? lim.gemm.a.dataTypes.includes('float16') : true;
    return {
      deviceType,
      maxTensorByteLength: lim?.maxTensorByteLength ?? 2147483647,
      float16Gemm,
    };
  } catch {
    cachedContexts.delete(deviceType);
    return null;
  }
}

/**
 * Non-throwing probe across all three WebNN device targets (`cpu`, `gpu`, `npu`),
 * used at startup to hide unsupported backend options and populate benchmark suites.
 */
export async function probeWebNnDevices(): Promise<WebNnCapabilities> {
  if (!getNavigatorMl()) {
    return { available: false, cpu: null, gpu: null, npu: null };
  }
  const [cpu, gpu, npu] = await Promise.all([
    describeWebNnDevice('cpu'),
    describeWebNnDevice('gpu'),
    describeWebNnDevice('npu'),
  ]);
  return {
    available: Boolean(cpu || gpu || npu),
    cpu,
    gpu,
    npu,
  };
}
