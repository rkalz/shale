// Shared WebGPU constants, buffer/op types, WGSL subgroup adaptation, and kernel splitter.
import type { TokenEmbedTable } from '../../core/web_silicon_format.js';

export const USAGE_STORAGE = 0x80 | 0x08 | 0x04; // STORAGE | COPY_DST | COPY_SRC
export const USAGE_UNIFORM = 0x40 | 0x08;        // UNIFORM | COPY_DST
export const MAX_RECENT_PENALTY = 64;
export const MAX_BURST_STEPS = 32;
export const MAX_GPU_EMB_BYTES = 32 * 1024 * 1024;
export const PREFILL_BATCH = 16;
export const AUTO_KV_FP16_BYTES = 128 * 1024 * 1024;

/** Pad activation dimensions to a multiple of 160 floats (`lcm(32, 80)`), guaranteeing 16-byte `vec4<f32>` alignment. */
export const padDim = (d: number): number => Math.max(160, Math.ceil(d / 160) * 160);

export type Word = number | { f: number };
export interface MatChunk { rowOff: number; rows: number; cols: number; pcols: number; qt: number; w?: GPUBuffer; qs?: GPUBuffer; sc?: GPUBuffer }
export type MatBufs = MatChunk[];
export interface QkvBuf { qt: number; cols: number; pcols: number; w?: GPUBuffer; qs?: GPUBuffer; sc?: GPUBuffer }
export interface LayerBufs {
  rmsAtt: GPUBuffer; rmsFfn: GPUBuffer; rmsSubAtt?: GPUBuffer; rmsSubFfn?: GPUBuffer;
  wqkv: QkvBuf; wo: MatBufs; w1: MatChunk; w3: MatChunk; w2: MatBufs;
}
export interface Op { pipeline: GPUComputePipeline; bind: GPUBindGroup; groups: [number, number, number]; kind: string; layer: number }
export interface ReadSpec { src: GPUBuffer; srcOffset?: number; dstOffset: number; bytes: number }

export interface WebGpuOptions {
  /** number of layers to run on GPU (default: all) */
  nLayers?: number;
  /** whether the GPU also runs final norm + lm_head (default: true iff all layers are on GPU) */
  head?: boolean;
  /** contents of kernels/webgpu_infer.wgsl */
  kernels?: string;
  /** optional pre-extracted `TokenEmbedTable` or `Float32Array` shared with HybridEngine */
  tokEmb?: Float32Array | TokenEmbedTable;
  /** detach `token_emb` from backing `.sil` buffer (compressing >512 MiB tables to FP16) */
  detachHostBuffer?: boolean;
  /** KV cache precision: `true` = FP16 (`pack2x16float`), `false` = FP32, `'auto'` = FP16 when total FP32 KV >= 128 MiB */
  kvFp16?: boolean | 'auto';
  /** optional override for max single storage buffer binding bytes (for testing row-chunked split bindings) */
  maxBindingBytes?: number;
}

const TREE_RED4_64 = `  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];`;

const SUBGROUP_RED4_64 = `  let _sgs = subgroupAdd(acc);
  if (sg_lane == 0u) { red4[lane / sg_size] = _sgs; }
  workgroupBarrier();
  var sum4 = vec4<f32>(0.0);
  if (lane == 0u) {
    let _nsg = (64u + sg_size - 1u) / sg_size;
    for (var _k = 0u; _k < _nsg; _k = _k + 1u) { sum4 = sum4 + red4[_k]; }
  }`;

const TREE_DUAL4_64 = `    red4[lane] = acc_g;
    red4_b[lane] = acc_u;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
      if (lane < s) {
        red4[lane] = red4[lane] + red4[lane + s];
        red4_b[lane] = red4_b[lane] + red4_b[lane + s];
      }
      workgroupBarrier();
    }`;

const SUBGROUP_DUAL4_64 = `    let _sgg = subgroupAdd(acc_g);
    let _sgu = subgroupAdd(acc_u);
    if (sg_lane == 0u) {
      let _sgi = lane / sg_size;
      red4[_sgi] = _sgg;
      red4_b[_sgi] = _sgu;
    }
    workgroupBarrier();
    if (lane == 0u) {
      var _sumg = vec4<f32>(0.0);
      var _sumu = vec4<f32>(0.0);
      let _nsg2 = (64u + sg_size - 1u) / sg_size;
      for (var _k2 = 0u; _k2 < _nsg2; _k2 = _k2 + 1u) {
        _sumg = _sumg + red4[_k2];
        _sumu = _sumu + red4_b[_k2];
      }
      red4[0] = _sumg;
      red4_b[0] = _sumu;
    }`;

const TREE_GATE4_64 = `  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let gate4 = red4[0];`;

const SUBGROUP_GATE4_64 = `  let _sgs1 = subgroupAdd(acc);
  if (sg_lane == 0u) { red4[lane / sg_size] = _sgs1; }
  workgroupBarrier();
  if (lane == 0u) {
    var _sum1 = vec4<f32>(0.0);
    let _nsg1 = (64u + sg_size - 1u) / sg_size;
    for (var _k1 = 0u; _k1 < _nsg1; _k1 = _k1 + 1u) { _sum1 = _sum1 + red4[_k1]; }
    red4[0] = _sum1;
  }
  workgroupBarrier();
  let gate4 = red4[0];`;

const TREE_GATE4_T158_64 = `  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let gate4 = red4[0] * s1;`;

const SUBGROUP_GATE4_T158_64 = `  let _sgs1 = subgroupAdd(acc);
  if (sg_lane == 0u) { red4[lane / sg_size] = _sgs1; }
  workgroupBarrier();
  if (lane == 0u) {
    var _sum1 = vec4<f32>(0.0);
    let _nsg1 = (64u + sg_size - 1u) / sg_size;
    for (var _k1 = 0u; _k1 < _nsg1; _k1 = _k1 + 1u) { _sum1 = _sum1 + red4[_k1]; }
    red4[0] = _sum1;
  }
  workgroupBarrier();
  let gate4 = red4[0] * s1;`;

export function adaptSubgroups64(code: string): string {
  const sig = 'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {';
  if (!code.includes(sig) || !code.includes(TREE_RED4_64)) return code;
  let out = 'enable subgroups;\n' + code.replace(
    sig,
    'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_invocation_id) sg_lane: u32, @builtin(subgroup_size) sg_size: u32) {',
  );
  if (out.includes(TREE_DUAL4_64)) out = out.replace(TREE_DUAL4_64, SUBGROUP_DUAL4_64);
  if (out.includes(TREE_GATE4_T158_64)) out = out.replace(TREE_GATE4_T158_64, SUBGROUP_GATE4_T158_64);
  else if (out.includes(TREE_GATE4_64)) out = out.replace(TREE_GATE4_64, SUBGROUP_GATE4_64);
  out = out.replace(TREE_RED4_64, SUBGROUP_RED4_64);
  return out;
}

/** Split kernels/webgpu_infer.wgsl into its `// @kernel NAME` sections. */
export function parseKernels(src: string): Record<string, string> {
  const out: Record<string, string> = {};
  const parts = src.split(/^\/\/ @kernel (\w+)\s*$/m);
  for (let i = 1; i < parts.length; i += 2) out[parts[i]] = parts[i + 1];
  return out;
}
