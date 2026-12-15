// Shale WebGPU inference kernels (WGSL). Loaded at runtime like the OpenCL/HLSL kernels in this directory.
// Each `// @kernel NAME` section is compiled as its own shader module (workgroup size 64 unless noted).

// @kernel GEMV_FP32
struct P { rows: u32, cols: u32, pcols: u32, accum: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;

  let base = row * p.pcols;
  var acc = 0.0;
  for (var c = lane; c < p.cols; c = c + 64u) { acc = acc + w[base + c] * x[c]; }

  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let red0 = red[0];
  if (lane == 0u) {
    if (p.accum != 0u) { y[row] = y[row] + red0; } else { y[row] = red0; }
  }
}

// @kernel GEMV_Q4
struct P { rows: u32, cols: u32, pcols: u32, accum: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> qs: array<u32>;
@group(0) @binding(3) var<storage, read> sc: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;

fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

fn q4_word_dot(word: u32, xi: u32, cols: u32) -> f32 {
  let b0 = word & 255u;
  let b1 = (word >> 8u) & 255u;
  let b2 = (word >> 16u) & 255u;
  let b3 = word >> 24u;
  let w0 = vec4<f32>(
    f32(i32(b0 & 15u) - 8), f32(i32(b0 >> 4u) - 8),
    f32(i32(b1 & 15u) - 8), f32(i32(b1 >> 4u) - 8)
  );
  let w1 = vec4<f32>(
    f32(i32(b2 & 15u) - 8), f32(i32(b2 >> 4u) - 8),
    f32(i32(b3 & 15u) - 8), f32(i32(b3 >> 4u) - 8)
  );
  if (xi + 7u < cols) {
    let x0 = vec4<f32>(x[xi], x[xi + 1u], x[xi + 2u], x[xi + 3u]);
    let x1 = vec4<f32>(x[xi + 4u], x[xi + 5u], x[xi + 6u], x[xi + 7u]);
    return dot(w0, x0) + dot(w1, x1);
  }
  let x0 = vec4<f32>(
    select(0.0, x[xi], xi < cols),
    select(0.0, x[xi + 1u], xi + 1u < cols),
    select(0.0, x[xi + 2u], xi + 2u < cols),
    select(0.0, x[xi + 3u], xi + 3u < cols)
  );
  let x1 = vec4<f32>(
    select(0.0, x[xi + 4u], xi + 4u < cols),
    select(0.0, x[xi + 5u], xi + 5u < cols),
    select(0.0, x[xi + 6u], xi + 6u < cols),
    select(0.0, x[xi + 7u], xi + 7u < cols)
  );
  return dot(w0, x0) + dot(w1, x1);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;

  let nb = p.pcols / 32u;
  let nw = p.pcols / 8u;
  let wbase = row * nw;
  let sbase = row * nb;
  var acc = 0.0;
  for (var w = lane; w < nw; w = w + 64u) {
    let scale = half_at(sbase + (w >> 2u));
    acc = acc + q4_word_dot(qs[wbase + w], w * 8u, p.cols) * scale;
  }

  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let red0 = red[0];
  if (lane == 0u) {
    if (p.accum != 0u) { y[row] = y[row] + red0; } else { y[row] = red0; }
  }
}

// @kernel GEMV_T158
struct P { rows: u32, cols: u32, pcols: u32, accum: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> qs: array<u32>;
@group(0) @binding(3) var<storage, read> sc: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;

fn byte_at(i: u32) -> u32 { return (qs[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

fn t158_byte_dot(code: u32, xi: u32, cols: u32) -> f32 {
  let q0 = (code * 171u) >> 9u; let t0 = f32(i32(code - q0 * 3u) - 1);
  let q1 = (q0 * 171u) >> 9u;   let t1 = f32(i32(q0 - q1 * 3u) - 1);
  let q2 = (q1 * 171u) >> 9u;   let t2 = f32(i32(q1 - q2 * 3u) - 1);
  let q3 = (q2 * 171u) >> 9u;   let t3 = f32(i32(q2 - q3 * 3u) - 1);
  let t4 = f32(i32(q3) - 1);
  if (xi + 4u < cols) {
    return t0 * x[xi] + t1 * x[xi + 1u] + t2 * x[xi + 2u] + t3 * x[xi + 3u] + t4 * x[xi + 4u];
  }
  var s = 0.0;
  if (xi < cols) { s = s + t0 * x[xi]; }
  if (xi + 1u < cols) { s = s + t1 * x[xi + 1u]; }
  if (xi + 2u < cols) { s = s + t2 * x[xi + 2u]; }
  if (xi + 3u < cols) { s = s + t3 * x[xi + 3u]; }
  if (xi + 4u < cols) { s = s + t4 * x[xi + 4u]; }
  return s;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;

  let ng = p.pcols / 5u;
  let rbase = row * ng;
  var acc = 0.0;
  for (var g = lane; g < ng; g = g + 64u) {
    acc = acc + t158_byte_dot(byte_at(rbase + g), g * 5u, p.cols);
  }

  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let red0 = red[0];
  if (lane == 0u) {
    let val = red0 * half_at(row);
    if (p.accum != 0u) { y[row] = y[row] + val; } else { y[row] = val; }
  }
}

// @kernel GEMV_QKV_FP32
struct P { q_rows: u32, kv_rows: u32, cols: u32, pcols: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> q: array<f32>;
@group(0) @binding(4) var<storage, read_write> k: array<f32>;
@group(0) @binding(5) var<storage, read_write> v: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  let tot_rows = p.q_rows + 2u * p.kv_rows;
  if (row >= tot_rows) { return; }
  let lane = lid.x;

  let base = row * p.pcols;
  var acc = 0.0;
  for (var c = lane; c < p.cols; c = c + 64u) { acc = acc + w[base + c] * x[c]; }

  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let red0 = red[0];
  if (lane == 0u) {
    if (row < p.q_rows) { q[row] = red0; }
    else if (row < p.q_rows + p.kv_rows) { k[row - p.q_rows] = red0; }
    else { v[row - p.q_rows - p.kv_rows] = red0; }
  }
}

// @kernel GEMV_QKV_Q4
struct P { q_rows: u32, kv_rows: u32, cols: u32, pcols: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> qs: array<u32>;
@group(0) @binding(3) var<storage, read> sc: array<u32>;
@group(0) @binding(4) var<storage, read_write> q: array<f32>;
@group(0) @binding(5) var<storage, read_write> k: array<f32>;
@group(0) @binding(6) var<storage, read_write> v: array<f32>;
var<workgroup> red: array<f32, 64>;

fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

fn q4_word_dot(word: u32, xi: u32, cols: u32) -> f32 {
  let b0 = word & 255u;
  let b1 = (word >> 8u) & 255u;
  let b2 = (word >> 16u) & 255u;
  let b3 = word >> 24u;
  let w0 = vec4<f32>(
    f32(i32(b0 & 15u) - 8), f32(i32(b0 >> 4u) - 8),
    f32(i32(b1 & 15u) - 8), f32(i32(b1 >> 4u) - 8)
  );
  let w1 = vec4<f32>(
    f32(i32(b2 & 15u) - 8), f32(i32(b2 >> 4u) - 8),
    f32(i32(b3 & 15u) - 8), f32(i32(b3 >> 4u) - 8)
  );
  if (xi + 7u < cols) {
    let x0 = vec4<f32>(x[xi], x[xi + 1u], x[xi + 2u], x[xi + 3u]);
    let x1 = vec4<f32>(x[xi + 4u], x[xi + 5u], x[xi + 6u], x[xi + 7u]);
    return dot(w0, x0) + dot(w1, x1);
  }
  let x0 = vec4<f32>(
    select(0.0, x[xi], xi < cols),
    select(0.0, x[xi + 1u], xi + 1u < cols),
    select(0.0, x[xi + 2u], xi + 2u < cols),
    select(0.0, x[xi + 3u], xi + 3u < cols)
  );
  let x1 = vec4<f32>(
    select(0.0, x[xi + 4u], xi + 4u < cols),
    select(0.0, x[xi + 5u], xi + 5u < cols),
    select(0.0, x[xi + 6u], xi + 6u < cols),
    select(0.0, x[xi + 7u], xi + 7u < cols)
  );
  return dot(w0, x0) + dot(w1, x1);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  let tot_rows = p.q_rows + 2u * p.kv_rows;
  if (row >= tot_rows) { return; }
  let lane = lid.x;

  let nb = p.pcols / 32u;
  let nw = p.pcols / 8u;
  let wbase = row * nw;
  let sbase = row * nb;
  var acc = 0.0;
  for (var w = lane; w < nw; w = w + 64u) {
    let scale = half_at(sbase + (w >> 2u));
    acc = acc + q4_word_dot(qs[wbase + w], w * 8u, p.cols) * scale;
  }

  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let red0 = red[0];
  if (lane == 0u) {
    if (row < p.q_rows) { q[row] = red0; }
    else if (row < p.q_rows + p.kv_rows) { k[row - p.q_rows] = red0; }
    else { v[row - p.q_rows - p.kv_rows] = red0; }
  }
}

// @kernel GEMV_QKV_T158
struct P { q_rows: u32, kv_rows: u32, cols: u32, pcols: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> qs: array<u32>;
@group(0) @binding(3) var<storage, read> sc: array<u32>;
@group(0) @binding(4) var<storage, read_write> q: array<f32>;
@group(0) @binding(5) var<storage, read_write> k: array<f32>;
@group(0) @binding(6) var<storage, read_write> v: array<f32>;
var<workgroup> red: array<f32, 64>;

fn byte_at(i: u32) -> u32 { return (qs[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

fn t158_byte_dot(code: u32, xi: u32, cols: u32) -> f32 {
  let q0 = (code * 171u) >> 9u; let t0 = f32(i32(code - q0 * 3u) - 1);
  let q1 = (q0 * 171u) >> 9u;   let t1 = f32(i32(q0 - q1 * 3u) - 1);
  let q2 = (q1 * 171u) >> 9u;   let t2 = f32(i32(q1 - q2 * 3u) - 1);
  let q3 = (q2 * 171u) >> 9u;   let t3 = f32(i32(q2 - q3 * 3u) - 1);
  let t4 = f32(i32(q3) - 1);
  if (xi + 4u < cols) {
    return t0 * x[xi] + t1 * x[xi + 1u] + t2 * x[xi + 2u] + t3 * x[xi + 3u] + t4 * x[xi + 4u];
  }
  var s = 0.0;
  if (xi < cols) { s = s + t0 * x[xi]; }
  if (xi + 1u < cols) { s = s + t1 * x[xi + 1u]; }
  if (xi + 2u < cols) { s = s + t2 * x[xi + 2u]; }
  if (xi + 3u < cols) { s = s + t3 * x[xi + 3u]; }
  if (xi + 4u < cols) { s = s + t4 * x[xi + 4u]; }
  return s;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  let tot_rows = p.q_rows + 2u * p.kv_rows;
  if (row >= tot_rows) { return; }
  let lane = lid.x;

  let ng = p.pcols / 5u;
  let rbase = row * ng;
  var acc = 0.0;
  for (var g = lane; g < ng; g = g + 64u) {
    acc = acc + t158_byte_dot(byte_at(rbase + g), g * 5u, p.cols);
  }

  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let red0 = red[0];
  if (lane == 0u) {
    let val = red0 * half_at(row);
    if (row < p.q_rows) { q[row] = val; }
    else if (row < p.q_rows + p.kv_rows) { k[row - p.q_rows] = val; }
    else { v[row - p.q_rows - p.kv_rows] = val; }
  }
}

// @kernel GEMV_FFN_FP32
struct P { rows: u32, cols: u32, pcols: u32, mode: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w1: array<f32>;
@group(0) @binding(3) var<storage, read> w3: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;
  let base = row * p.pcols;

  var acc = 0.0;
  for (var c = lane; c < p.cols; c = c + 64u) { acc = acc + w1[base + c] * x[c]; }
  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let gate = red[0];
  workgroupBarrier();

  acc = 0.0;
  if (p.mode != 0u || gate > 0.0) {
    for (var c = lane; c < p.cols; c = c + 64u) { acc = acc + w3[base + c] * x[c]; }
  }
  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let red0 = red[0];
  if (lane == 0u) {
    if (p.mode == 0u) {
      y[row] = select(0.0, (gate * gate) * red0, gate > 0.0);
    } else {
      y[row] = (gate / (1.0 + exp(-gate))) * red0;
    }
  }
}

// @kernel GEMV_FFN_Q4
struct P { rows: u32, cols: u32, pcols: u32, mode: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> qs1: array<u32>;
@group(0) @binding(3) var<storage, read> sc1: array<u32>;
@group(0) @binding(4) var<storage, read> qs3: array<u32>;
@group(0) @binding(5) var<storage, read> sc3: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;

fn half_at_1(i: u32) -> f32 {
  let pr = unpack2x16float(sc1[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}
fn half_at_3(i: u32) -> f32 {
  let pr = unpack2x16float(sc3[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}
fn q4_word_dot(word: u32, xi: u32, cols: u32) -> f32 {
  let b0 = word & 255u;
  let b1 = (word >> 8u) & 255u;
  let b2 = (word >> 16u) & 255u;
  let b3 = word >> 24u;
  let w0 = vec4<f32>(
    f32(i32(b0 & 15u) - 8), f32(i32(b0 >> 4u) - 8),
    f32(i32(b1 & 15u) - 8), f32(i32(b1 >> 4u) - 8)
  );
  let w1 = vec4<f32>(
    f32(i32(b2 & 15u) - 8), f32(i32(b2 >> 4u) - 8),
    f32(i32(b3 & 15u) - 8), f32(i32(b3 >> 4u) - 8)
  );
  if (xi + 7u < cols) {
    let x0 = vec4<f32>(x[xi], x[xi + 1u], x[xi + 2u], x[xi + 3u]);
    let x1 = vec4<f32>(x[xi + 4u], x[xi + 5u], x[xi + 6u], x[xi + 7u]);
    return dot(w0, x0) + dot(w1, x1);
  }
  let x0 = vec4<f32>(
    select(0.0, x[xi], xi < cols),
    select(0.0, x[xi + 1u], xi + 1u < cols),
    select(0.0, x[xi + 2u], xi + 2u < cols),
    select(0.0, x[xi + 3u], xi + 3u < cols)
  );
  let x1 = vec4<f32>(
    select(0.0, x[xi + 4u], xi + 4u < cols),
    select(0.0, x[xi + 5u], xi + 5u < cols),
    select(0.0, x[xi + 6u], xi + 6u < cols),
    select(0.0, x[xi + 7u], xi + 7u < cols)
  );
  return dot(w0, x0) + dot(w1, x1);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;

  let nb = p.pcols / 32u;
  let nw = p.pcols / 8u;
  let wbase = row * nw;
  let sbase = row * nb;

  var acc = 0.0;
  for (var w = lane; w < nw; w = w + 64u) {
    let scale = half_at_1(sbase + (w >> 2u));
    acc = acc + q4_word_dot(qs1[wbase + w], w * 8u, p.cols) * scale;
  }
  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let gate = red[0];
  workgroupBarrier();

  acc = 0.0;
  if (p.mode != 0u || gate > 0.0) {
    for (var w = lane; w < nw; w = w + 64u) {
      let scale = half_at_3(sbase + (w >> 2u));
      acc = acc + q4_word_dot(qs3[wbase + w], w * 8u, p.cols) * scale;
    }
  }
  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let red0 = red[0];
  if (lane == 0u) {
    if (p.mode == 0u) {
      y[row] = select(0.0, (gate * gate) * red0, gate > 0.0);
    } else {
      y[row] = (gate / (1.0 + exp(-gate))) * red0;
    }
  }
}

// @kernel GEMV_FFN_T158
struct P { rows: u32, cols: u32, pcols: u32, mode: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> qs1: array<u32>;
@group(0) @binding(3) var<storage, read> sc1: array<u32>;
@group(0) @binding(4) var<storage, read> qs3: array<u32>;
@group(0) @binding(5) var<storage, read> sc3: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;

fn byte_at_1(i: u32) -> u32 { return (qs1[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
fn byte_at_3(i: u32) -> u32 { return (qs3[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
fn half_at_1(i: u32) -> f32 {
  let pr = unpack2x16float(sc1[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}
fn half_at_3(i: u32) -> f32 {
  let pr = unpack2x16float(sc3[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}
fn t158_byte_dot(code: u32, xi: u32, cols: u32) -> f32 {
  let q0 = (code * 171u) >> 9u; let t0 = f32(i32(code - q0 * 3u) - 1);
  let q1 = (q0 * 171u) >> 9u;   let t1 = f32(i32(q0 - q1 * 3u) - 1);
  let q2 = (q1 * 171u) >> 9u;   let t2 = f32(i32(q1 - q2 * 3u) - 1);
  let q3 = (q2 * 171u) >> 9u;   let t3 = f32(i32(q2 - q3 * 3u) - 1);
  let t4 = f32(i32(q3) - 1);
  if (xi + 4u < cols) {
    return t0 * x[xi] + t1 * x[xi + 1u] + t2 * x[xi + 2u] + t3 * x[xi + 3u] + t4 * x[xi + 4u];
  }
  var s = 0.0;
  if (xi < cols) { s = s + t0 * x[xi]; }
  if (xi + 1u < cols) { s = s + t1 * x[xi + 1u]; }
  if (xi + 2u < cols) { s = s + t2 * x[xi + 2u]; }
  if (xi + 3u < cols) { s = s + t3 * x[xi + 3u]; }
  if (xi + 4u < cols) { s = s + t4 * x[xi + 4u]; }
  return s;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;

  let ng = p.pcols / 5u;
  let rbase = row * ng;

  var acc = 0.0;
  for (var g = lane; g < ng; g = g + 64u) {
    acc = acc + t158_byte_dot(byte_at_1(rbase + g), g * 5u, p.cols);
  }
  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let gate = red[0] * half_at_1(row);
  workgroupBarrier();

  acc = 0.0;
  if (p.mode != 0u || gate > 0.0) {
    for (var g = lane; g < ng; g = g + 64u) {
      acc = acc + t158_byte_dot(byte_at_3(rbase + g), g * 5u, p.cols);
    }
  }
  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let red0 = red[0];
  if (lane == 0u) {
    let up = red0 * half_at_3(row);
    if (p.mode == 0u) {
      y[row] = select(0.0, (gate * gate) * up, gate > 0.0);
    } else {
      y[row] = (gate / (1.0 + exp(-gate))) * up;
    }
  }
}

// @kernel RMSNORM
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
}

// @kernel ROPE_QK_KV
struct P { n_heads: u32, n_kv: u32, hd: u32, qknorm: u32, eps: f32, max_seq: u32, layer_off: u32, vres: u32 }
struct Dyn { pos: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> d: Dyn;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@group(0) @binding(5) var<storage, read_write> v0: array<f32>;
@group(0) @binding(6) var<storage, read> rcos: array<f32>;
@group(0) @binding(7) var<storage, read> rsin: array<f32>;
@group(0) @binding(8) var<storage, read_write> kc: array<f32>;
@group(0) @binding(9) var<storage, read_write> vc: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let kv_dim = p.n_kv * p.hd;
  let qk_heads = p.n_heads + p.n_kv;
  if (i >= qk_heads + kv_dim) { return; }

  if (i < p.n_heads) {
    let half = p.hd / 2u;
    let cbase = d.pos * half;
    let b = i * p.hd;
    for (var j = 0u; j < half; j = j + 1u) {
      let a0 = q[b + j]; let a1 = q[b + j + half];
      q[b + j] = a0 * rcos[cbase + j] - a1 * rsin[cbase + j];
      q[b + j + half] = a0 * rsin[cbase + j] + a1 * rcos[cbase + j];
    }
    if (p.qknorm != 0u) {
      var ss = 0.0;
      for (var j = 0u; j < p.hd; j = j + 1u) { ss = ss + q[b + j] * q[b + j]; }
      let inv = 1.0 / sqrt(ss / f32(p.hd) + p.eps);
      for (var j = 0u; j < p.hd; j = j + 1u) { q[b + j] = q[b + j] * inv; }
    }
    return;
  }

  if (i < qk_heads) {
    let kh = i - p.n_heads;
    let half = p.hd / 2u;
    let cbase = d.pos * half;
    let b = kh * p.hd;
    for (var j = 0u; j < half; j = j + 1u) {
      let a0 = k[b + j]; let a1 = k[b + j + half];
      k[b + j] = a0 * rcos[cbase + j] - a1 * rsin[cbase + j];
      k[b + j + half] = a0 * rsin[cbase + j] + a1 * rcos[cbase + j];
    }
    var inv = 1.0;
    if (p.qknorm != 0u) {
      var ss = 0.0;
      for (var j = 0u; j < p.hd; j = j + 1u) { ss = ss + k[b + j] * k[b + j]; }
      inv = 1.0 / sqrt(ss / f32(p.hd) + p.eps);
    }
    let kc_base = p.layer_off + d.pos * kv_dim + b;
    for (var j = 0u; j < p.hd; j = j + 1u) {
      let kv = k[b + j] * inv;
      if (p.qknorm != 0u) { k[b + j] = kv; }
      kc[kc_base + j] = kv;
    }
    return;
  }

  let vi = i - qk_heads;
  var val = v[vi];
  if (p.vres == 1u) { v0[vi] = val; }
  if (p.vres == 2u) { val = 0.5 * (val + v0[vi]); v[vi] = val; }
  vc[p.layer_off + d.pos * kv_dim + vi] = val;
}

// @kernel ROPE_QK
struct P { n_heads: u32, n_kv: u32, hd: u32, qknorm: u32, eps: f32, p0: u32, p1: u32, p2: u32 }
struct Dyn { pos: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> d: Dyn;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read> rcos: array<f32>;
@group(0) @binding(5) var<storage, read> rsin: array<f32>;
@compute @workgroup_size(64)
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
}

// @kernel KV_STORE
struct P { kv_dim: u32, max_seq: u32, layer_off: u32, vres: u32 }
struct Dyn { pos: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> d: Dyn;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> v0: array<f32>;
@group(0) @binding(5) var<storage, read_write> kc: array<f32>;
@group(0) @binding(6) var<storage, read_write> vc: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.kv_dim) { return; }
  var val = v[i];
  if (p.vres == 1u) { v0[i] = val; }
  if (p.vres == 2u) { val = 0.5 * (val + v0[i]); v[i] = val; }
  let at = p.layer_off + d.pos * p.kv_dim + i;
  kc[at] = k[i];
  vc[at] = val;
}

// @kernel ATTENTION
struct P { n_heads: u32, n_kv: u32, hd: u32, max_seq: u32, layer_off: u32, inv_sqrt_hd: f32, p0: u32, p1: u32 }
struct Dyn { pos: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> d: Dyn;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kc: array<f32>;
@group(0) @binding(4) var<storage, read> vc: array<f32>;
@group(0) @binding(5) var<storage, read_write> att: array<f32>;
@group(0) @binding(6) var<storage, read_write> o: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let lane = lid.x;
  let kv_dim = p.n_kv * p.hd;
  let kvh = h / (p.n_heads / p.n_kv);
  let ab = h * p.max_seq;
  let n = d.pos + 1u;

  var mx = -1e30;
  for (var t = lane; t < n; t = t + 64u) {
    let kb = p.layer_off + t * kv_dim + kvh * p.hd;
    var dot = 0.0;
    for (var i = 0u; i < p.hd; i = i + 1u) { dot = dot + q[h * p.hd + i] * kc[kb + i]; }
    dot = dot * p.inv_sqrt_hd;
    att[ab + t] = dot;
    mx = max(mx, dot);
  }
  red[lane] = mx;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = max(red[lane], red[lane + s]); }
    workgroupBarrier();
  }
  let m = red[0];
  workgroupBarrier();

  var sum = 0.0;
  for (var t = lane; t < n; t = t + 64u) {
    let e = exp(att[ab + t] - m);
    att[ab + t] = e;
    sum = sum + e;
  }
  red[lane] = sum;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let inv = 1.0 / red[0];
  workgroupBarrier();

  for (var i = lane; i < p.hd; i = i + 64u) {
    var acc = 0.0;
    for (var t = 0u; t < n; t = t + 1u) {
      acc = acc + att[ab + t] * inv * vc[p.layer_off + t * kv_dim + kvh * p.hd + i];
    }
    o[h * p.hd + i] = acc;
  }
}

// @kernel GLU
struct P { n: u32, mode: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> g: array<f32>;
@group(0) @binding(2) var<storage, read> u: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let a = g[i];
  if (p.mode == 0u) {
    if (a <= 0.0) { g[i] = 0.0; } else { g[i] = (a * a) * u[i]; }
  } else {
    g[i] = (a / (1.0 + exp(-a))) * u[i];
  }
}

// @kernel ADD
struct P { n: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> dlt: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < p.n) { x[i] = x[i] + dlt[i]; }
}

// @kernel ARGMAX
struct P { vocab: u32, softcap: u32, p0: u32, p1: u32 }
struct ArgDyn { out_slot: u32, n_recent: u32, rep_pen: f32, p0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> ad: ArgDyn;
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;
@group(0) @binding(3) var<storage, read> recent: array<u32>;
@group(0) @binding(4) var<storage, read_write> arg_out: array<u32>;
var<workgroup> r_val: array<f32, 256>;
var<workgroup> r_idx: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let lane = lid.x;
  if (p.softcap != 0u) {
    for (var i = lane; i < p.vocab; i = i + 256u) {
      logits[i] = 30.0 * tanh(logits[i] / 30.0);
    }
    workgroupBarrier();
  }
  if (ad.n_recent > 0u) {
    if (lane < ad.n_recent) {
      let id = recent[lane];
      if (id < p.vocab) {
        let lv = logits[id];
        logits[id] = select(lv * ad.rep_pen, lv / ad.rep_pen, lv > 0.0);
      }
    }
    workgroupBarrier();
  }
  var bv = -3.402823e+38;
  var bi = 0xffffffffu;
  for (var i = lane; i < p.vocab; i = i + 256u) {
    let v = logits[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  r_val[lane] = bv;
  r_idx[lane] = bi;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (lane < s) {
      let ov = r_val[lane + s];
      let oi = r_idx[lane + s];
      if (ov > r_val[lane] || (ov == r_val[lane] && oi < r_idx[lane])) {
        r_val[lane] = ov;
        r_idx[lane] = oi;
      }
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    arg_out[ad.out_slot] = select(0u, r_idx[0], r_idx[0] < p.vocab);
  }
}

// @kernel EMBED_STEP
struct P { d_model: u32, vocab: u32, p0: u32, p1: u32 }
struct StepDyn { tok_slot: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> sd: StepDyn;
@group(0) @binding(2) var<storage, read> emb: array<f32>;
@group(0) @binding(3) var<storage, read> tok_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> x_out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.d_model) { return; }
  var tok = tok_buf[sd.tok_slot];
  if (tok >= p.vocab) { tok = 0u; }
  x_out[i] = emb[tok * p.d_model + i];
}
