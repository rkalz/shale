// WGSL kernels for the Shale WebGPU backend. Mirrors the CPU scalar math op-for-op;
// the only difference is parallel (tree) summation order inside reductions.

const WG = 64;

const gemvHeader = `
struct P { rows: u32, cols: u32, pcols: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
`;

const rowPrologue = `
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;
`;

const reduce = `
  red[lane] = acc;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
`;

export const GEMV_FP32 = `${gemvHeader}
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, ${WG}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  ${rowPrologue}
  var acc = 0.0;
  for (var c = lane; c < p.cols; c = c + ${WG}u) { acc = acc + w[row * p.cols + c] * x[c]; }
  ${reduce}
  if (lane == 0u) { y[row] = red[0]; }
}`;

const byteAt = `
fn byte_at(i: u32) -> u32 { return (qs[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}
`;

export const GEMV_Q4 = `${gemvHeader}
@group(0) @binding(2) var<storage, read> qs: array<u32>;
@group(0) @binding(3) var<storage, read> sc: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, ${WG}>;
${byteAt}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  ${rowPrologue}
  let nb = p.pcols / 32u;
  let rbase = row * (p.pcols / 2u);
  var acc = 0.0;
  for (var b = lane; b < nb; b = b + ${WG}u) {
    let scale = half_at(row * nb + b);
    var bs = 0.0;
    for (var i = 0u; i < 16u; i = i + 1u) {
      let byte = byte_at(rbase + b * 16u + i);
      let xi = b * 32u + 2u * i;
      var x0 = 0.0; var x1 = 0.0;
      if (xi < p.cols) { x0 = x[xi]; }
      if (xi + 1u < p.cols) { x1 = x[xi + 1u]; }
      bs = bs + f32(i32(byte & 15u) - 8) * x0 + f32(i32(byte >> 4u) - 8) * x1;
    }
    acc = acc + bs * scale;
  }
  ${reduce}
  if (lane == 0u) { y[row] = red[0]; }
}`;

export const GEMV_T158 = `${gemvHeader}
@group(0) @binding(2) var<storage, read> qs: array<u32>;
@group(0) @binding(3) var<storage, read> sc: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, ${WG}>;
${byteAt}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  ${rowPrologue}
  let ng = p.pcols / 5u;
  var acc = 0.0;
  for (var g = lane; g < ng; g = g + ${WG}u) {
    var code = byte_at(row * ng + g);
    for (var k = 0u; k < 5u; k = k + 1u) {
      let t = code % 3u;
      code = code / 3u;
      let xi = g * 5u + k;
      if (xi < p.cols) { acc = acc + f32(i32(t) - 1) * x[xi]; }
    }
  }
  ${reduce}
  if (lane == 0u) { y[row] = red[0] * half_at(row); }
}`;

export const RMSNORM = `
struct P { n: u32, eps: f32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let lane = lid.x;
  var acc = 0.0;
  for (var i = lane; i < p.n; i = i + 256u) { acc = acc + x[i] * x[i]; }
  red[lane] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(red[0] / f32(p.n) + p.eps);
  for (var i = lane; i < p.n; i = i + 256u) { o[i] = x[i] * inv * w[i]; }
}`;

// Split-half RoPE (+ optional parameter-free QK RMSNorm); one thread per (q|k) head.
export const ROPE_QK = `
struct P { n_heads: u32, n_kv: u32, hd: u32, qknorm: u32, eps: f32, p0: u32, p1: u32, p2: u32 }
struct Dyn { pos: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> d: Dyn;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read> rcos: array<f32>;
@group(0) @binding(5) var<storage, read> rsin: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n_heads + p.n_kv) { return; }
  let half = p.hd / 2u;
  let cbase = d.pos * half;
  if (i < p.n_heads) {
    let b = i * p.hd;
    for (var j = 0u; j < half; j = j + 1u) {
      let v0 = q[b + j]; let v1 = q[b + j + half];
      q[b + j] = v0 * rcos[cbase + j] - v1 * rsin[cbase + j];
      q[b + j + half] = v0 * rsin[cbase + j] + v1 * rcos[cbase + j];
    }
    if (p.qknorm != 0u) {
      var ss = 0.0;
      for (var j = 0u; j < p.hd; j = j + 1u) { ss = ss + q[b + j] * q[b + j]; }
      let inv = 1.0 / sqrt(ss / f32(p.hd) + p.eps);
      for (var j = 0u; j < p.hd; j = j + 1u) { q[b + j] = q[b + j] * inv; }
    }
  } else {
    let b = (i - p.n_heads) * p.hd;
    for (var j = 0u; j < half; j = j + 1u) {
      let v0 = k[b + j]; let v1 = k[b + j + half];
      k[b + j] = v0 * rcos[cbase + j] - v1 * rsin[cbase + j];
      k[b + j + half] = v0 * rsin[cbase + j] + v1 * rcos[cbase + j];
    }
    if (p.qknorm != 0u) {
      var ss = 0.0;
      for (var j = 0u; j < p.hd; j = j + 1u) { ss = ss + k[b + j] * k[b + j]; }
      let inv = 1.0 / sqrt(ss / f32(p.hd) + p.eps);
      for (var j = 0u; j < p.hd; j = j + 1u) { k[b + j] = k[b + j] * inv; }
    }
  }
}`;

// Value-residual (mode 1: save V0, mode 2: V = 0.5 (V + V0)) then append K/V to the FP32 cache.
export const KV_STORE = `
struct P { kv_dim: u32, max_seq: u32, layer_off: u32, vres: u32 }
struct Dyn { pos: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> d: Dyn;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> v0: array<f32>;
@group(0) @binding(5) var<storage, read_write> kc: array<f32>;
@group(0) @binding(6) var<storage, read_write> vc: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.kv_dim) { return; }
  var val = v[i];
  if (p.vres == 1u) { v0[i] = val; }
  if (p.vres == 2u) { val = 0.5 * (val + v0[i]); v[i] = val; }
  let at = p.layer_off + d.pos * p.kv_dim + i;
  kc[at] = k[i];
  vc[at] = val;
}`;

// Causal GQA attention; one workgroup per query head.
export const ATTENTION = `
struct P { n_heads: u32, n_kv: u32, hd: u32, max_seq: u32, layer_off: u32, inv_sqrt_hd: f32, p0: u32, p1: u32 }
struct Dyn { pos: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> d: Dyn;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kc: array<f32>;
@group(0) @binding(4) var<storage, read> vc: array<f32>;
@group(0) @binding(5) var<storage, read_write> att: array<f32>;
@group(0) @binding(6) var<storage, read_write> o: array<f32>;
var<workgroup> red: array<f32, ${WG}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let lane = lid.x;
  let kv_dim = p.n_kv * p.hd;
  let kvh = h / (p.n_heads / p.n_kv);
  let ab = h * p.max_seq;
  let n = d.pos + 1u;

  var mx = -1e30;
  for (var t = lane; t < n; t = t + ${WG}u) {
    let kb = p.layer_off + t * kv_dim + kvh * p.hd;
    var dot = 0.0;
    for (var i = 0u; i < p.hd; i = i + 1u) { dot = dot + q[h * p.hd + i] * kc[kb + i]; }
    dot = dot * p.inv_sqrt_hd;
    att[ab + t] = dot;
    mx = max(mx, dot);
  }
  red[lane] = mx;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = max(red[lane], red[lane + s]); }
    workgroupBarrier();
  }
  let m = red[0];
  workgroupBarrier();

  var sum = 0.0;
  for (var t = lane; t < n; t = t + ${WG}u) {
    let e = exp(att[ab + t] - m);
    att[ab + t] = e;
    sum = sum + e;
  }
  red[lane] = sum;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let inv = 1.0 / red[0];
  storageBarrier();
  workgroupBarrier();

  for (var i = lane; i < p.hd; i = i + ${WG}u) {
    var acc = 0.0;
    for (var t = 0u; t < n; t = t + 1u) {
      acc = acc + att[ab + t] * inv * vc[p.layer_off + t * kv_dim + kvh * p.hd + i];
    }
    o[h * p.hd + i] = acc;
  }
}`;

// mode 0: Shale ReLU^2 GLU (g>0 ? g*g*u : 0); mode 1: SwiGLU (silu(g)*u)
export const GLU = `
struct P { n: u32, mode: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> g: array<f32>;
@group(0) @binding(2) var<storage, read> u: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let a = g[i];
  if (p.mode == 0u) {
    if (a <= 0.0) { g[i] = 0.0; } else { g[i] = (a * a) * u[i]; }
  } else {
    g[i] = (a / (1.0 + exp(-a))) * u[i];
  }
}`;

export const ADD = `
struct P { n: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> dlt: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < p.n) { x[i] = x[i] + dlt[i]; }
}`;

export const WORKGROUP = WG;
