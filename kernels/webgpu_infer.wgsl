// Shale WebGPU inference kernels (WGSL — Wave 6).
// - 4-row/workgroup vectorized decode GEMV (`vec4<f32>` row accumulators + branchless `vec4<f32>` activation reuse)
// - Single-pass fused `SwiGLU` (`W1 + W3` sharing one `x` read) + 2-phase `ReLU^2` `W3` zero-skipping
// - Zero-scratch Online FlashDecoding `ATTENTION` (`hd <= 256`, 8-way sequence-parallel coalesced subtiles)
// - Universal WGSL 1.0 `KV-FP16` (`ROPE_QK_KV_F16`, `ATTENTION_F16`, `ROPE_QK_KV_BATCH_F16`, `ATTENTION_BATCH_F16`)
// - True `B <= 16` batched prefill GEMM (`RMSNORM_BATCH`, `GEMM_*_BATCH`, `ROPE_QK_KV_BATCH*`, `ATTENTION_BATCH*`)
// - `row_off` split-binding support for `maxStorageBufferBindingSize`-constrained GPUs & FP16 `EMBED_STEP`

// @kernel GEMV_FP32
struct P { rows: u32, cols: u32, pcols: u32, accum: u32, row_off: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> red4: array<vec4<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r0 = (wid.y * 65535u + wid.x) * 4u;
  if (r0 >= p.rows) { return; }
  let lane = lid.x;
  let r1 = min(r0 + 1u, p.rows - 1u);
  let r2 = min(r0 + 2u, p.rows - 1u);
  let r3 = min(r0 + 3u, p.rows - 1u);

  let b0 = r0 * p.pcols;
  let b1 = r1 * p.pcols;
  let b2 = r2 * p.pcols;
  let b3 = r3 * p.pcols;
  var acc = vec4<f32>(0.0);
  for (var c = lane; c < p.cols; c = c + 64u) {
    let xv = x[c];
    acc = acc + vec4<f32>(w[b0 + c], w[b1 + c], w[b2 + c], w[b3 + c]) * xv;
  }

  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];
  if (lane == 0u) {
    let dst = p.row_off + r0;
    if (p.accum != 0u) {
      y[dst] = y[dst] + sum4.x;
      if (r0 + 1u < p.rows) { y[dst + 1u] = y[dst + 1u] + sum4.y; }
      if (r0 + 2u < p.rows) { y[dst + 2u] = y[dst + 2u] + sum4.z; }
      if (r0 + 3u < p.rows) { y[dst + 3u] = y[dst + 3u] + sum4.w; }
    } else {
      y[dst] = sum4.x;
      if (r0 + 1u < p.rows) { y[dst + 1u] = sum4.y; }
      if (r0 + 2u < p.rows) { y[dst + 2u] = sum4.z; }
      if (r0 + 3u < p.rows) { y[dst + 3u] = sum4.w; }
    }
  }
}

// @kernel GEMV_Q4
struct P { rows: u32, cols: u32, pcols: u32, accum: u32, row_off: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> qs: array<u32>;
@group(0) @binding(3) var<storage, read> sc: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red4: array<vec4<f32>, 64>;

fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

fn q4_word_dot_v4(word: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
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
  return dot(w0, x0) + dot(w1, x1);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r0 = (wid.y * 65535u + wid.x) * 4u;
  if (r0 >= p.rows) { return; }
  let lane = lid.x;
  let r1 = min(r0 + 1u, p.rows - 1u);
  let r2 = min(r0 + 2u, p.rows - 1u);
  let r3 = min(r0 + 3u, p.rows - 1u);

  let nb = p.pcols / 32u;
  let nw = p.pcols / 8u;
  let wb0 = r0 * nw; let wb1 = r1 * nw; let wb2 = r2 * nw; let wb3 = r3 * nw;
  let sb0 = r0 * nb; let sb1 = r1 * nb; let sb2 = r2 * nb; let sb3 = r3 * nb;

  var acc = vec4<f32>(0.0);
  for (var w = lane; w < nw; w = w + 64u) {
    let x0 = x[w * 2u];
    let x1 = x[w * 2u + 1u];
    let blk = w >> 2u;
    acc = acc + vec4<f32>(
      q4_word_dot_v4(qs[wb0 + w], x0, x1) * half_at(sb0 + blk),
      q4_word_dot_v4(qs[wb1 + w], x0, x1) * half_at(sb1 + blk),
      q4_word_dot_v4(qs[wb2 + w], x0, x1) * half_at(sb2 + blk),
      q4_word_dot_v4(qs[wb3 + w], x0, x1) * half_at(sb3 + blk)
    );
  }

  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];
  if (lane == 0u) {
    let dst = p.row_off + r0;
    if (p.accum != 0u) {
      y[dst] = y[dst] + sum4.x;
      if (r0 + 1u < p.rows) { y[dst + 1u] = y[dst + 1u] + sum4.y; }
      if (r0 + 2u < p.rows) { y[dst + 2u] = y[dst + 2u] + sum4.z; }
      if (r0 + 3u < p.rows) { y[dst + 3u] = y[dst + 3u] + sum4.w; }
    } else {
      y[dst] = sum4.x;
      if (r0 + 1u < p.rows) { y[dst + 1u] = sum4.y; }
      if (r0 + 2u < p.rows) { y[dst + 2u] = sum4.z; }
      if (r0 + 3u < p.rows) { y[dst + 3u] = sum4.w; }
    }
  }
}

// @kernel GEMV_T158
struct P { rows: u32, cols: u32, pcols: u32, accum: u32, row_off: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> qs: array<u32>;
@group(0) @binding(3) var<storage, read> sc: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red4: array<vec4<f32>, 64>;

fn byte_at(i: u32) -> u32 { return (qs[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

fn t158_dot5(code: u32, x0: f32, x1: f32, x2: f32, x3: f32, x4: f32) -> f32 {
  let q0 = (code * 171u) >> 9u; let t0 = f32(i32(code - q0 * 3u) - 1);
  let q1 = (q0 * 171u) >> 9u;   let t1 = f32(i32(q0 - q1 * 3u) - 1);
  let q2 = (q1 * 171u) >> 9u;   let t2 = f32(i32(q1 - q2 * 3u) - 1);
  let q3 = (q2 * 171u) >> 9u;   let t3 = f32(i32(q2 - q3 * 3u) - 1);
  let t4 = f32(i32(q3) - 1);
  return t0 * x0 + t1 * x1 + t2 * x2 + t3 * x3 + t4 * x4;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r0 = (wid.y * 65535u + wid.x) * 4u;
  if (r0 >= p.rows) { return; }
  let lane = lid.x;
  let r1 = min(r0 + 1u, p.rows - 1u);
  let r2 = min(r0 + 2u, p.rows - 1u);
  let r3 = min(r0 + 3u, p.rows - 1u);

  let ng = p.pcols / 5u;
  let rb0 = r0 * ng; let rb1 = r1 * ng; let rb2 = r2 * ng; let rb3 = r3 * ng;
  var acc = vec4<f32>(0.0);
  for (var g = lane; g < ng; g = g + 64u) {
    let xi = g * 5u;
    let x0 = x[xi]; let x1 = x[xi + 1u]; let x2 = x[xi + 2u]; let x3 = x[xi + 3u]; let x4 = x[xi + 4u];
    acc = acc + vec4<f32>(
      t158_dot5(byte_at(rb0 + g), x0, x1, x2, x3, x4),
      t158_dot5(byte_at(rb1 + g), x0, x1, x2, x3, x4),
      t158_dot5(byte_at(rb2 + g), x0, x1, x2, x3, x4),
      t158_dot5(byte_at(rb3 + g), x0, x1, x2, x3, x4)
    );
  }

  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];
  if (lane == 0u) {
    let v0 = sum4.x * half_at(r0);
    let v1 = sum4.y * half_at(r1);
    let v2 = sum4.z * half_at(r2);
    let v3 = sum4.w * half_at(r3);
    let dst = p.row_off + r0;
    if (p.accum != 0u) {
      y[dst] = y[dst] + v0;
      if (r0 + 1u < p.rows) { y[dst + 1u] = y[dst + 1u] + v1; }
      if (r0 + 2u < p.rows) { y[dst + 2u] = y[dst + 2u] + v2; }
      if (r0 + 3u < p.rows) { y[dst + 3u] = y[dst + 3u] + v3; }
    } else {
      y[dst] = v0;
      if (r0 + 1u < p.rows) { y[dst + 1u] = v1; }
      if (r0 + 2u < p.rows) { y[dst + 2u] = v2; }
      if (r0 + 3u < p.rows) { y[dst + 3u] = v3; }
    }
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
var<workgroup> red4: array<vec4<f32>, 64>;

fn write_qkv_row(r: u32, val: f32) {
  if (r < p.q_rows) { q[r] = val; }
  else if (r < p.q_rows + p.kv_rows) { k[r - p.q_rows] = val; }
  else { v[r - p.q_rows - p.kv_rows] = val; }
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tot_rows = p.q_rows + 2u * p.kv_rows;
  let r0 = (wid.y * 65535u + wid.x) * 4u;
  if (r0 >= tot_rows) { return; }
  let lane = lid.x;
  let r1 = min(r0 + 1u, tot_rows - 1u);
  let r2 = min(r0 + 2u, tot_rows - 1u);
  let r3 = min(r0 + 3u, tot_rows - 1u);

  let b0 = r0 * p.pcols; let b1 = r1 * p.pcols; let b2 = r2 * p.pcols; let b3 = r3 * p.pcols;
  var acc = vec4<f32>(0.0);
  for (var c = lane; c < p.cols; c = c + 64u) {
    let xv = x[c];
    acc = acc + vec4<f32>(w[b0 + c], w[b1 + c], w[b2 + c], w[b3 + c]) * xv;
  }

  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];
  if (lane == 0u) {
    write_qkv_row(r0, sum4.x);
    if (r0 + 1u < tot_rows) { write_qkv_row(r0 + 1u, sum4.y); }
    if (r0 + 2u < tot_rows) { write_qkv_row(r0 + 2u, sum4.z); }
    if (r0 + 3u < tot_rows) { write_qkv_row(r0 + 3u, sum4.w); }
  }
}

// @kernel GEMV_QKV_Q4
struct P { q_rows: u32, kv_rows: u32, cols: u32, pcols: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> qs: array<u32>;
@group(0) @binding(3) var<storage, read> sc: array<u32>;
@group(0) @binding(4) var<storage, read_write> q: array<f32>;
@group(0) @binding(5) var<storage, read_write> k: array<f32>;
@group(0) @binding(6) var<storage, read_write> v: array<f32>;
var<workgroup> red4: array<vec4<f32>, 64>;

fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

fn q4_word_dot_v4(word: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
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
  return dot(w0, x0) + dot(w1, x1);
}

fn write_qkv_row(r: u32, val: f32) {
  if (r < p.q_rows) { q[r] = val; }
  else if (r < p.q_rows + p.kv_rows) { k[r - p.q_rows] = val; }
  else { v[r - p.q_rows - p.kv_rows] = val; }
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tot_rows = p.q_rows + 2u * p.kv_rows;
  let r0 = (wid.y * 65535u + wid.x) * 4u;
  if (r0 >= tot_rows) { return; }
  let lane = lid.x;
  let r1 = min(r0 + 1u, tot_rows - 1u);
  let r2 = min(r0 + 2u, tot_rows - 1u);
  let r3 = min(r0 + 3u, tot_rows - 1u);

  let nb = p.pcols / 32u;
  let nw = p.pcols / 8u;
  let wb0 = r0 * nw; let wb1 = r1 * nw; let wb2 = r2 * nw; let wb3 = r3 * nw;
  let sb0 = r0 * nb; let sb1 = r1 * nb; let sb2 = r2 * nb; let sb3 = r3 * nb;
  var acc = vec4<f32>(0.0);
  for (var w = lane; w < nw; w = w + 64u) {
    let x0 = x[w * 2u];
    let x1 = x[w * 2u + 1u];
    let blk = w >> 2u;
    acc = acc + vec4<f32>(
      q4_word_dot_v4(qs[wb0 + w], x0, x1) * half_at(sb0 + blk),
      q4_word_dot_v4(qs[wb1 + w], x0, x1) * half_at(sb1 + blk),
      q4_word_dot_v4(qs[wb2 + w], x0, x1) * half_at(sb2 + blk),
      q4_word_dot_v4(qs[wb3 + w], x0, x1) * half_at(sb3 + blk)
    );
  }

  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];
  if (lane == 0u) {
    write_qkv_row(r0, sum4.x);
    if (r0 + 1u < tot_rows) { write_qkv_row(r0 + 1u, sum4.y); }
    if (r0 + 2u < tot_rows) { write_qkv_row(r0 + 2u, sum4.z); }
    if (r0 + 3u < tot_rows) { write_qkv_row(r0 + 3u, sum4.w); }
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
var<workgroup> red4: array<vec4<f32>, 64>;

fn byte_at(i: u32) -> u32 { return (qs[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

fn t158_dot5(code: u32, x0: f32, x1: f32, x2: f32, x3: f32, x4: f32) -> f32 {
  let q0 = (code * 171u) >> 9u; let t0 = f32(i32(code - q0 * 3u) - 1);
  let q1 = (q0 * 171u) >> 9u;   let t1 = f32(i32(q0 - q1 * 3u) - 1);
  let q2 = (q1 * 171u) >> 9u;   let t2 = f32(i32(q1 - q2 * 3u) - 1);
  let q3 = (q2 * 171u) >> 9u;   let t3 = f32(i32(q2 - q3 * 3u) - 1);
  let t4 = f32(i32(q3) - 1);
  return t0 * x0 + t1 * x1 + t2 * x2 + t3 * x3 + t4 * x4;
}

fn write_qkv_row(r: u32, val: f32) {
  if (r < p.q_rows) { q[r] = val; }
  else if (r < p.q_rows + p.kv_rows) { k[r - p.q_rows] = val; }
  else { v[r - p.q_rows - p.kv_rows] = val; }
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tot_rows = p.q_rows + 2u * p.kv_rows;
  let r0 = (wid.y * 65535u + wid.x) * 4u;
  if (r0 >= tot_rows) { return; }
  let lane = lid.x;
  let r1 = min(r0 + 1u, tot_rows - 1u);
  let r2 = min(r0 + 2u, tot_rows - 1u);
  let r3 = min(r0 + 3u, tot_rows - 1u);

  let ng = p.pcols / 5u;
  let rb0 = r0 * ng; let rb1 = r1 * ng; let rb2 = r2 * ng; let rb3 = r3 * ng;
  var acc = vec4<f32>(0.0);
  for (var g = lane; g < ng; g = g + 64u) {
    let xi = g * 5u;
    let x0 = x[xi]; let x1 = x[xi + 1u]; let x2 = x[xi + 2u]; let x3 = x[xi + 3u]; let x4 = x[xi + 4u];
    acc = acc + vec4<f32>(
      t158_dot5(byte_at(rb0 + g), x0, x1, x2, x3, x4),
      t158_dot5(byte_at(rb1 + g), x0, x1, x2, x3, x4),
      t158_dot5(byte_at(rb2 + g), x0, x1, x2, x3, x4),
      t158_dot5(byte_at(rb3 + g), x0, x1, x2, x3, x4)
    );
  }

  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];
  if (lane == 0u) {
    write_qkv_row(r0, sum4.x * half_at(r0));
    if (r0 + 1u < tot_rows) { write_qkv_row(r0 + 1u, sum4.y * half_at(r1)); }
    if (r0 + 2u < tot_rows) { write_qkv_row(r0 + 2u, sum4.z * half_at(r2)); }
    if (r0 + 3u < tot_rows) { write_qkv_row(r0 + 3u, sum4.w * half_at(r3)); }
  }
}

// @kernel GEMV_FFN_FP32
struct P { rows: u32, cols: u32, pcols: u32, mode: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w1: array<f32>;
@group(0) @binding(3) var<storage, read> w3: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red4: array<vec4<f32>, 64>;
var<workgroup> red4_b: array<vec4<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r0 = (wid.y * 65535u + wid.x) * 4u;
  if (r0 >= p.rows) { return; }
  let lane = lid.x;
  let r1 = min(r0 + 1u, p.rows - 1u);
  let r2 = min(r0 + 2u, p.rows - 1u);
  let r3 = min(r0 + 3u, p.rows - 1u);
  let b0 = r0 * p.pcols; let b1 = r1 * p.pcols; let b2 = r2 * p.pcols; let b3 = r3 * p.pcols;

  if (p.mode != 0u) {
    var acc_g = vec4<f32>(0.0);
    var acc_u = vec4<f32>(0.0);
    for (var c = lane; c < p.cols; c = c + 64u) {
      let xv = x[c];
      acc_g = acc_g + vec4<f32>(w1[b0 + c], w1[b1 + c], w1[b2 + c], w1[b3 + c]) * xv;
      acc_u = acc_u + vec4<f32>(w3[b0 + c], w3[b1 + c], w3[b2 + c], w3[b3 + c]) * xv;
    }
    red4[lane] = acc_g;
    red4_b[lane] = acc_u;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
      if (lane < s) {
        red4[lane] = red4[lane] + red4[lane + s];
        red4_b[lane] = red4_b[lane] + red4_b[lane + s];
      }
      workgroupBarrier();
    }
    if (lane == 0u) {
      let g = red4[0];
      let u = red4_b[0];
      let o = (g / (vec4<f32>(1.0) + exp(-g))) * u;
      y[r0] = o.x;
      if (r0 + 1u < p.rows) { y[r0 + 1u] = o.y; }
      if (r0 + 2u < p.rows) { y[r0 + 2u] = o.z; }
      if (r0 + 3u < p.rows) { y[r0 + 3u] = o.w; }
    }
    return;
  }

  var acc = vec4<f32>(0.0);
  for (var c = lane; c < p.cols; c = c + 64u) {
    let xv = x[c];
    acc = acc + vec4<f32>(w1[b0 + c], w1[b1 + c], w1[b2 + c], w1[b3 + c]) * xv;
  }
  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let gate4 = red4[0];
  workgroupBarrier();

  acc = vec4<f32>(0.0);
  if (any(gate4 > vec4<f32>(0.0))) {
    for (var c = lane; c < p.cols; c = c + 64u) {
      let xv = x[c];
      let u0 = select(0.0, w3[b0 + c] * xv, gate4.x > 0.0);
      let u1 = select(0.0, w3[b1 + c] * xv, gate4.y > 0.0);
      let u2 = select(0.0, w3[b2 + c] * xv, gate4.z > 0.0);
      let u3 = select(0.0, w3[b3 + c] * xv, gate4.w > 0.0);
      acc = acc + vec4<f32>(u0, u1, u2, u3);
    }
  }
  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];
  if (lane == 0u) {
    let gpos = max(gate4, vec4<f32>(0.0));
    let o = (gpos * gpos) * sum4;
    y[r0] = o.x;
    if (r0 + 1u < p.rows) { y[r0 + 1u] = o.y; }
    if (r0 + 2u < p.rows) { y[r0 + 2u] = o.z; }
    if (r0 + 3u < p.rows) { y[r0 + 3u] = o.w; }
  }
}

// @kernel GEMV_FFN_Q4
struct P { rows: u32, cols: u32, pcols: u32, mode: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> qs1: array<u32>;
@group(0) @binding(3) var<storage, read> sc1: array<u32>;
@group(0) @binding(4) var<storage, read> qs3: array<u32>;
@group(0) @binding(5) var<storage, read> sc3: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
var<workgroup> red4: array<vec4<f32>, 64>;
var<workgroup> red4_b: array<vec4<f32>, 64>;

fn half_at_1(i: u32) -> f32 {
  let pr = unpack2x16float(sc1[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}
fn half_at_3(i: u32) -> f32 {
  let pr = unpack2x16float(sc3[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}
fn q4_word_dot_v4(word: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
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
  return dot(w0, x0) + dot(w1, x1);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r0 = (wid.y * 65535u + wid.x) * 4u;
  if (r0 >= p.rows) { return; }
  let lane = lid.x;
  let r1 = min(r0 + 1u, p.rows - 1u);
  let r2 = min(r0 + 2u, p.rows - 1u);
  let r3 = min(r0 + 3u, p.rows - 1u);

  let nb = p.pcols / 32u;
  let nw = p.pcols / 8u;
  let wb0 = r0 * nw; let wb1 = r1 * nw; let wb2 = r2 * nw; let wb3 = r3 * nw;
  let sb0 = r0 * nb; let sb1 = r1 * nb; let sb2 = r2 * nb; let sb3 = r3 * nb;

  if (p.mode != 0u) {
    // Single-pass 4-row SwiGLU: loads `x` ONCE across 8 dot products (4 gate rows + 4 up rows)!
    var acc_g = vec4<f32>(0.0);
    var acc_u = vec4<f32>(0.0);
    for (var w = lane; w < nw; w = w + 64u) {
      let x0 = x[w * 2u];
      let x1 = x[w * 2u + 1u];
      let blk = w >> 2u;
      acc_g = acc_g + vec4<f32>(
        q4_word_dot_v4(qs1[wb0 + w], x0, x1) * half_at_1(sb0 + blk),
        q4_word_dot_v4(qs1[wb1 + w], x0, x1) * half_at_1(sb1 + blk),
        q4_word_dot_v4(qs1[wb2 + w], x0, x1) * half_at_1(sb2 + blk),
        q4_word_dot_v4(qs1[wb3 + w], x0, x1) * half_at_1(sb3 + blk)
      );
      acc_u = acc_u + vec4<f32>(
        q4_word_dot_v4(qs3[wb0 + w], x0, x1) * half_at_3(sb0 + blk),
        q4_word_dot_v4(qs3[wb1 + w], x0, x1) * half_at_3(sb1 + blk),
        q4_word_dot_v4(qs3[wb2 + w], x0, x1) * half_at_3(sb2 + blk),
        q4_word_dot_v4(qs3[wb3 + w], x0, x1) * half_at_3(sb3 + blk)
      );
    }
    red4[lane] = acc_g;
    red4_b[lane] = acc_u;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
      if (lane < s) {
        red4[lane] = red4[lane] + red4[lane + s];
        red4_b[lane] = red4_b[lane] + red4_b[lane + s];
      }
      workgroupBarrier();
    }
    if (lane == 0u) {
      let g = red4[0];
      let u = red4_b[0];
      let o = (g / (vec4<f32>(1.0) + exp(-g))) * u;
      y[r0] = o.x;
      if (r0 + 1u < p.rows) { y[r0 + 1u] = o.y; }
      if (r0 + 2u < p.rows) { y[r0 + 2u] = o.z; }
      if (r0 + 3u < p.rows) { y[r0 + 3u] = o.w; }
    }
    return;
  }

  var acc = vec4<f32>(0.0);
  for (var w = lane; w < nw; w = w + 64u) {
    let x0 = x[w * 2u];
    let x1 = x[w * 2u + 1u];
    let blk = w >> 2u;
    acc = acc + vec4<f32>(
      q4_word_dot_v4(qs1[wb0 + w], x0, x1) * half_at_1(sb0 + blk),
      q4_word_dot_v4(qs1[wb1 + w], x0, x1) * half_at_1(sb1 + blk),
      q4_word_dot_v4(qs1[wb2 + w], x0, x1) * half_at_1(sb2 + blk),
      q4_word_dot_v4(qs1[wb3 + w], x0, x1) * half_at_1(sb3 + blk)
    );
  }
  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let gate4 = red4[0];
  workgroupBarrier();

  acc = vec4<f32>(0.0);
  if (any(gate4 > vec4<f32>(0.0))) {
    for (var w = lane; w < nw; w = w + 64u) {
      let x0 = x[w * 2u];
      let x1 = x[w * 2u + 1u];
      let blk = w >> 2u;
      let u0 = select(0.0, q4_word_dot_v4(qs3[wb0 + w], x0, x1) * half_at_3(sb0 + blk), gate4.x > 0.0);
      let u1 = select(0.0, q4_word_dot_v4(qs3[wb1 + w], x0, x1) * half_at_3(sb1 + blk), gate4.y > 0.0);
      let u2 = select(0.0, q4_word_dot_v4(qs3[wb2 + w], x0, x1) * half_at_3(sb2 + blk), gate4.z > 0.0);
      let u3 = select(0.0, q4_word_dot_v4(qs3[wb3 + w], x0, x1) * half_at_3(sb3 + blk), gate4.w > 0.0);
      acc = acc + vec4<f32>(u0, u1, u2, u3);
    }
  }
  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];
  if (lane == 0u) {
    let gpos = max(gate4, vec4<f32>(0.0));
    let o = (gpos * gpos) * sum4;
    y[r0] = o.x;
    if (r0 + 1u < p.rows) { y[r0 + 1u] = o.y; }
    if (r0 + 2u < p.rows) { y[r0 + 2u] = o.z; }
    if (r0 + 3u < p.rows) { y[r0 + 3u] = o.w; }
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
var<workgroup> red4: array<vec4<f32>, 64>;
var<workgroup> red4_b: array<vec4<f32>, 64>;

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
fn t158_dot5(code: u32, x0: f32, x1: f32, x2: f32, x3: f32, x4: f32) -> f32 {
  let q0 = (code * 171u) >> 9u; let t0 = f32(i32(code - q0 * 3u) - 1);
  let q1 = (q0 * 171u) >> 9u;   let t1 = f32(i32(q0 - q1 * 3u) - 1);
  let q2 = (q1 * 171u) >> 9u;   let t2 = f32(i32(q1 - q2 * 3u) - 1);
  let q3 = (q2 * 171u) >> 9u;   let t3 = f32(i32(q2 - q3 * 3u) - 1);
  let t4 = f32(i32(q3) - 1);
  return t0 * x0 + t1 * x1 + t2 * x2 + t3 * x3 + t4 * x4;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r0 = (wid.y * 65535u + wid.x) * 4u;
  if (r0 >= p.rows) { return; }
  let lane = lid.x;
  let r1 = min(r0 + 1u, p.rows - 1u);
  let r2 = min(r0 + 2u, p.rows - 1u);
  let r3 = min(r0 + 3u, p.rows - 1u);

  let ng = p.pcols / 5u;
  let rb0 = r0 * ng; let rb1 = r1 * ng; let rb2 = r2 * ng; let rb3 = r3 * ng;
  let s1 = vec4<f32>(half_at_1(r0), half_at_1(r1), half_at_1(r2), half_at_1(r3));
  let s3 = vec4<f32>(half_at_3(r0), half_at_3(r1), half_at_3(r2), half_at_3(r3));

  if (p.mode != 0u) {
    var acc_g = vec4<f32>(0.0);
    var acc_u = vec4<f32>(0.0);
    for (var g = lane; g < ng; g = g + 64u) {
      let xi = g * 5u;
      let x0 = x[xi]; let x1 = x[xi + 1u]; let x2 = x[xi + 2u]; let x3 = x[xi + 3u]; let x4 = x[xi + 4u];
      acc_g = acc_g + vec4<f32>(
        t158_dot5(byte_at_1(rb0 + g), x0, x1, x2, x3, x4),
        t158_dot5(byte_at_1(rb1 + g), x0, x1, x2, x3, x4),
        t158_dot5(byte_at_1(rb2 + g), x0, x1, x2, x3, x4),
        t158_dot5(byte_at_1(rb3 + g), x0, x1, x2, x3, x4)
      );
      acc_u = acc_u + vec4<f32>(
        t158_dot5(byte_at_3(rb0 + g), x0, x1, x2, x3, x4),
        t158_dot5(byte_at_3(rb1 + g), x0, x1, x2, x3, x4),
        t158_dot5(byte_at_3(rb2 + g), x0, x1, x2, x3, x4),
        t158_dot5(byte_at_3(rb3 + g), x0, x1, x2, x3, x4)
      );
    }
    red4[lane] = acc_g;
    red4_b[lane] = acc_u;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
      if (lane < s) {
        red4[lane] = red4[lane] + red4[lane + s];
        red4_b[lane] = red4_b[lane] + red4_b[lane + s];
      }
      workgroupBarrier();
    }
    if (lane == 0u) {
      let g = red4[0] * s1;
      let u = red4_b[0] * s3;
      let o = (g / (vec4<f32>(1.0) + exp(-g))) * u;
      y[r0] = o.x;
      if (r0 + 1u < p.rows) { y[r0 + 1u] = o.y; }
      if (r0 + 2u < p.rows) { y[r0 + 2u] = o.z; }
      if (r0 + 3u < p.rows) { y[r0 + 3u] = o.w; }
    }
    return;
  }

  var acc = vec4<f32>(0.0);
  for (var g = lane; g < ng; g = g + 64u) {
    let xi = g * 5u;
    let x0 = x[xi]; let x1 = x[xi + 1u]; let x2 = x[xi + 2u]; let x3 = x[xi + 3u]; let x4 = x[xi + 4u];
    acc = acc + vec4<f32>(
      t158_dot5(byte_at_1(rb0 + g), x0, x1, x2, x3, x4),
      t158_dot5(byte_at_1(rb1 + g), x0, x1, x2, x3, x4),
      t158_dot5(byte_at_1(rb2 + g), x0, x1, x2, x3, x4),
      t158_dot5(byte_at_1(rb3 + g), x0, x1, x2, x3, x4)
    );
  }
  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let gate4 = red4[0] * s1;
  workgroupBarrier();

  acc = vec4<f32>(0.0);
  if (any(gate4 > vec4<f32>(0.0))) {
    for (var g = lane; g < ng; g = g + 64u) {
      let xi = g * 5u;
      let x0 = x[xi]; let x1 = x[xi + 1u]; let x2 = x[xi + 2u]; let x3 = x[xi + 3u]; let x4 = x[xi + 4u];
      let u0 = select(0.0, t158_dot5(byte_at_3(rb0 + g), x0, x1, x2, x3, x4), gate4.x > 0.0);
      let u1 = select(0.0, t158_dot5(byte_at_3(rb1 + g), x0, x1, x2, x3, x4), gate4.y > 0.0);
      let u2 = select(0.0, t158_dot5(byte_at_3(rb2 + g), x0, x1, x2, x3, x4), gate4.z > 0.0);
      let u3 = select(0.0, t158_dot5(byte_at_3(rb3 + g), x0, x1, x2, x3, x4), gate4.w > 0.0);
      acc = acc + vec4<f32>(u0, u1, u2, u3);
    }
  }
  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];
  if (lane == 0u) {
    let up = sum4 * s3;
    let gpos = max(gate4, vec4<f32>(0.0));
    let o = (gpos * gpos) * up;
    y[r0] = o.x;
    if (r0 + 1u < p.rows) { y[r0 + 1u] = o.y; }
    if (r0 + 2u < p.rows) { y[r0 + 2u] = o.z; }
    if (r0 + 3u < p.rows) { y[r0 + 3u] = o.w; }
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

// @kernel ROPE_QK_KV_F16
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
@group(0) @binding(8) var<storage, read_write> kc_f16: array<u32>;
@group(0) @binding(9) var<storage, read_write> vc_f16: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let kv_dim = p.n_kv * p.hd;
  let kv_pairs = kv_dim >> 1u;
  let qk_heads = p.n_heads + p.n_kv;
  if (i >= qk_heads + kv_pairs) { return; }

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
    let kc_pair_base = (p.layer_off + d.pos * kv_dim + b) >> 1u;
    for (var p2 = 0u; p2 < half; p2 = p2 + 1u) {
      let kv0 = k[b + p2 * 2u] * inv;
      let kv1 = k[b + p2 * 2u + 1u] * inv;
      if (p.qknorm != 0u) {
        k[b + p2 * 2u] = kv0;
        k[b + p2 * 2u + 1u] = kv1;
      }
      kc_f16[kc_pair_base + p2] = pack2x16float(vec2<f32>(kv0, kv1));
    }
    return;
  }

  let vp = i - qk_heads;
  let vi0 = vp * 2u;
  let vi1 = vi0 + 1u;
  var val0 = v[vi0];
  var val1 = v[vi1];
  if (p.vres == 1u) { v0[vi0] = val0; v0[vi1] = val1; }
  if (p.vres == 2u) {
    val0 = 0.5 * (val0 + v0[vi0]); v[vi0] = val0;
    val1 = 0.5 * (val1 + v0[vi1]); v[vi1] = val1;
  }
  vc_f16[((p.layer_off + d.pos * kv_dim) >> 1u) + vp] = pack2x16float(vec2<f32>(val0, val1));
}

// @kernel ATTENTION
struct P { n_heads: u32, n_kv: u32, hd: u32, max_seq: u32, layer_off: u32, inv_sqrt_hd: f32, p0: u32, p1: u32 }
struct Dyn { pos: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> d: Dyn;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kc: array<f32>;
@group(0) @binding(4) var<storage, read> vc: array<f32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;
var<workgroup> sq: array<f32, 256>;
var<workgroup> so: array<f32, 2048>;
var<workgroup> sdot: array<f32, 64>;
var<workgroup> sm: array<f32, 8>;
var<workgroup> sls: array<f32, 8>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let lane = lid.x;
  let sub = lane >> 3u;
  let sl = lane & 7u;
  let hd = p.hd;
  let kv_dim = p.n_kv * hd;
  let kvh = h / (p.n_heads / p.n_kv);
  let n = d.pos + 1u;

  for (var idx = lane; idx < hd; idx = idx + 64u) {
    sq[idx] = q[h * hd + idx] * p.inv_sqrt_hd;
  }
  for (var idx = sl; idx < hd; idx = idx + 8u) {
    so[sub * hd + idx] = 0.0;
  }
  workgroupBarrier();

  var m_i = -1e30;
  var l_i = 0.0;
  for (var t_base = 0u; t_base < n; t_base = t_base + 8u) {
    let t = t_base + sub;
    var pd = 0.0;
    let kb = p.layer_off + t * kv_dim + kvh * hd;
    if (t < n) {
      for (var idx = sl; idx < hd; idx = idx + 8u) {
        pd = pd + sq[idx] * kc[kb + idx];
      }
    }
    sdot[lane] = pd;
    workgroupBarrier();

    if (t < n) {
      let sb = sub * 8u;
      let score = sdot[sb] + sdot[sb + 1u] + sdot[sb + 2u] + sdot[sb + 3u]
                + sdot[sb + 4u] + sdot[sb + 5u] + sdot[sb + 6u] + sdot[sb + 7u];
      let m_new = max(m_i, score);
      let alpha = select(exp(m_i - m_new), 0.0, l_i == 0.0);
      let beta = exp(score - m_new);
      l_i = l_i * alpha + beta;
      m_i = m_new;
      let ob = sub * hd;
      for (var idx = sl; idx < hd; idx = idx + 8u) {
        so[ob + idx] = so[ob + idx] * alpha + beta * vc[kb + idx];
      }
    }
    workgroupBarrier();
  }

  if (sl == 0u) {
    sm[sub] = m_i;
    sls[sub] = l_i;
  }
  workgroupBarrier();

  var m_all = -1e30;
  for (var s = 0u; s < 8u; s = s + 1u) {
    if (sls[s] > 0.0) { m_all = max(m_all, sm[s]); }
  }
  var den = 0.0;
  for (var s = 0u; s < 8u; s = s + 1u) {
    if (sls[s] > 0.0) { den = den + sls[s] * exp(sm[s] - m_all); }
  }
  let inv_den = select(1.0 / den, 0.0, den <= 0.0);
  for (var idx = lane; idx < hd; idx = idx + 64u) {
    var num = 0.0;
    for (var s = 0u; s < 8u; s = s + 1u) {
      if (sls[s] > 0.0) {
        num = num + so[s * hd + idx] * exp(sm[s] - m_all);
      }
    }
    o[h * hd + idx] = num * inv_den;
  }
}

// @kernel ATTENTION_F16
struct P { n_heads: u32, n_kv: u32, hd: u32, max_seq: u32, layer_off: u32, inv_sqrt_hd: f32, p0: u32, p1: u32 }
struct Dyn { pos: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> d: Dyn;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kc_f16: array<u32>;
@group(0) @binding(4) var<storage, read> vc_f16: array<u32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;
var<workgroup> sq: array<f32, 256>;
var<workgroup> so: array<f32, 2048>;
var<workgroup> sdot: array<f32, 64>;
var<workgroup> sm: array<f32, 8>;
var<workgroup> sls: array<f32, 8>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let lane = lid.x;
  let sub = lane >> 3u;
  let sl = lane & 7u;
  let hd = p.hd;
  let half_hd = hd >> 1u;
  let kv_dim = p.n_kv * hd;
  let kvh = h / (p.n_heads / p.n_kv);
  let n = d.pos + 1u;

  for (var idx = lane; idx < hd; idx = idx + 64u) {
    sq[idx] = q[h * hd + idx] * p.inv_sqrt_hd;
  }
  for (var idx = sl; idx < hd; idx = idx + 8u) {
    so[sub * hd + idx] = 0.0;
  }
  workgroupBarrier();

  var m_i = -1e30;
  var l_i = 0.0;
  for (var t_base = 0u; t_base < n; t_base = t_base + 8u) {
    let t = t_base + sub;
    var pd = 0.0;
    let kp_base = (p.layer_off + t * kv_dim + kvh * hd) >> 1u;
    if (t < n) {
      for (var p2 = sl; p2 < half_hd; p2 = p2 + 8u) {
        let kp = unpack2x16float(kc_f16[kp_base + p2]);
        pd = pd + sq[p2 * 2u] * kp.x + sq[p2 * 2u + 1u] * kp.y;
      }
    }
    sdot[lane] = pd;
    workgroupBarrier();

    if (t < n) {
      let sb = sub * 8u;
      let score = sdot[sb] + sdot[sb + 1u] + sdot[sb + 2u] + sdot[sb + 3u]
                + sdot[sb + 4u] + sdot[sb + 5u] + sdot[sb + 6u] + sdot[sb + 7u];
      let m_new = max(m_i, score);
      let alpha = select(exp(m_i - m_new), 0.0, l_i == 0.0);
      let beta = exp(score - m_new);
      l_i = l_i * alpha + beta;
      m_i = m_new;
      let ob = sub * hd;
      for (var p2 = sl; p2 < half_hd; p2 = p2 + 8u) {
        let vp = unpack2x16float(vc_f16[kp_base + p2]);
        so[ob + p2 * 2u] = so[ob + p2 * 2u] * alpha + beta * vp.x;
        so[ob + p2 * 2u + 1u] = so[ob + p2 * 2u + 1u] * alpha + beta * vp.y;
      }
    }
    workgroupBarrier();
  }

  if (sl == 0u) {
    sm[sub] = m_i;
    sls[sub] = l_i;
  }
  workgroupBarrier();

  var m_all = -1e30;
  for (var s = 0u; s < 8u; s = s + 1u) {
    if (sls[s] > 0.0) { m_all = max(m_all, sm[s]); }
  }
  var den = 0.0;
  for (var s = 0u; s < 8u; s = s + 1u) {
    if (sls[s] > 0.0) { den = den + sls[s] * exp(sm[s] - m_all); }
  }
  let inv_den = select(1.0 / den, 0.0, den <= 0.0);
  for (var idx = lane; idx < hd; idx = idx + 64u) {
    var num = 0.0;
    for (var s = 0u; s < 8u; s = s + 1u) {
      if (sls[s] > 0.0) {
        num = num + so[s * hd + idx] * exp(sm[s] - m_all);
      }
    }
    o[h * hd + idx] = num * inv_den;
  }
}

// @kernel RMSNORM_BATCH
struct P { n: u32, stride: u32, eps: f32, p0: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.x;
  if (b >= bd.batch) { return; }
  let lane = lid.x;
  let base = b * p.stride;
  var acc = 0.0;
  for (var i = lane; i < p.n; i = i + 256u) {
    let v = x[base + i];
    acc = acc + v * v;
  }
  red[lane] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(red[0] / f32(p.n) + p.eps);
  for (var i = lane; i < p.n; i = i + 256u) { o[base + i] = x[base + i] * inv * w[i]; }
}

// @kernel GEMM_BATCH_FP32
struct P { rows: u32, cols: u32, pcols: u32, accum: u32, row_off: u32, x_stride: u32, y_stride: u32, p0: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red16: array<vec4<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;
  let nb = bd.batch;
  let base = row * p.pcols;
  var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
  for (var c = lane; c < p.cols; c = c + 64u) {
    let wv = w[base + c];
    a0.x = a0.x + wv * x[c];
    if (nb > 1u)  { a0.y = a0.y + wv * x[1u * p.x_stride + c]; }
    if (nb > 2u)  { a0.z = a0.z + wv * x[2u * p.x_stride + c]; }
    if (nb > 3u)  { a0.w = a0.w + wv * x[3u * p.x_stride + c]; }
    if (nb > 4u)  { a1.x = a1.x + wv * x[4u * p.x_stride + c]; }
    if (nb > 5u)  { a1.y = a1.y + wv * x[5u * p.x_stride + c]; }
    if (nb > 6u)  { a1.z = a1.z + wv * x[6u * p.x_stride + c]; }
    if (nb > 7u)  { a1.w = a1.w + wv * x[7u * p.x_stride + c]; }
    if (nb > 8u)  { a2.x = a2.x + wv * x[8u * p.x_stride + c]; }
    if (nb > 9u)  { a2.y = a2.y + wv * x[9u * p.x_stride + c]; }
    if (nb > 10u) { a2.z = a2.z + wv * x[10u * p.x_stride + c]; }
    if (nb > 11u) { a2.w = a2.w + wv * x[11u * p.x_stride + c]; }
    if (nb > 12u) { a3.x = a3.x + wv * x[12u * p.x_stride + c]; }
    if (nb > 13u) { a3.y = a3.y + wv * x[13u * p.x_stride + c]; }
    if (nb > 14u) { a3.z = a3.z + wv * x[14u * p.x_stride + c]; }
    if (nb > 15u) { a3.w = a3.w + wv * x[15u * p.x_stride + c]; }
  }
  let dst_r = p.row_off + row;
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    if (g4 * 4u < nb) {
      red16[lane] = select(select(select(a0, a1, g4 == 1u), a2, g4 == 2u), a3, g4 == 3u);
      workgroupBarrier();
      for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
        workgroupBarrier();
      }
      if (lane == 0u) {
        let v = red16[0];
        let b0 = g4 * 4u;
        for (var k = 0u; k < 4u; k = k + 1u) {
          if (b0 + k < nb) {
            let val = select(select(select(v.x, v.y, k == 1u), v.z, k == 2u), v.w, k == 3u);
            let idx = (b0 + k) * p.y_stride + dst_r;
            if (p.accum != 0u) { y[idx] = y[idx] + val; } else { y[idx] = val; }
          }
        }
      }
      workgroupBarrier();
    }
  }
}

// @kernel GEMM_BATCH_Q4
struct P { rows: u32, cols: u32, pcols: u32, accum: u32, row_off: u32, x_stride: u32, y_stride: u32, p0: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> qs: array<u32>;
@group(0) @binding(4) var<storage, read> sc: array<u32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> red16: array<vec4<f32>, 64>;

fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;
  let nb_tok = bd.batch;
  let nb_blk = p.pcols / 32u;
  let nw = p.pcols / 8u;
  let wbase = row * nw;
  let sbase = row * nb_blk;
  let xvs = p.x_stride >> 2u;

  var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
  for (var w = lane; w < nw; w = w + 64u) {
    let word = qs[wbase + w];
    let scale = half_at(sbase + (w >> 2u));
    let b0 = word & 255u; let b1 = (word >> 8u) & 255u; let b2 = (word >> 16u) & 255u; let b3 = word >> 24u;
    let w0 = vec4<f32>(
      f32(i32(b0 & 15u) - 8), f32(i32(b0 >> 4u) - 8),
      f32(i32(b1 & 15u) - 8), f32(i32(b1 >> 4u) - 8)
    ) * scale;
    let w1 = vec4<f32>(
      f32(i32(b2 & 15u) - 8), f32(i32(b2 >> 4u) - 8),
      f32(i32(b3 & 15u) - 8), f32(i32(b3 >> 4u) - 8)
    ) * scale;
    let xw = w * 2u;
    a0.x = a0.x + dot(w0, x[xw]) + dot(w1, x[xw + 1u]);
    if (nb_tok > 1u)  { let o = 1u * xvs + xw;  a0.y = a0.y + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 2u)  { let o = 2u * xvs + xw;  a0.z = a0.z + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 3u)  { let o = 3u * xvs + xw;  a0.w = a0.w + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 4u)  { let o = 4u * xvs + xw;  a1.x = a1.x + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 5u)  { let o = 5u * xvs + xw;  a1.y = a1.y + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 6u)  { let o = 6u * xvs + xw;  a1.z = a1.z + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 7u)  { let o = 7u * xvs + xw;  a1.w = a1.w + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 8u)  { let o = 8u * xvs + xw;  a2.x = a2.x + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 9u)  { let o = 9u * xvs + xw;  a2.y = a2.y + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 10u) { let o = 10u * xvs + xw; a2.z = a2.z + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 11u) { let o = 11u * xvs + xw; a2.w = a2.w + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 12u) { let o = 12u * xvs + xw; a3.x = a3.x + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 13u) { let o = 13u * xvs + xw; a3.y = a3.y + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 14u) { let o = 14u * xvs + xw; a3.z = a3.z + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 15u) { let o = 15u * xvs + xw; a3.w = a3.w + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
  }
  let dst_r = p.row_off + row;
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    if (g4 * 4u < nb_tok) {
      red16[lane] = select(select(select(a0, a1, g4 == 1u), a2, g4 == 2u), a3, g4 == 3u);
      workgroupBarrier();
      for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
        workgroupBarrier();
      }
      if (lane == 0u) {
        let v = red16[0];
        let b0 = g4 * 4u;
        for (var k = 0u; k < 4u; k = k + 1u) {
          if (b0 + k < nb_tok) {
            let val = select(select(select(v.x, v.y, k == 1u), v.z, k == 2u), v.w, k == 3u);
            let idx = (b0 + k) * p.y_stride + dst_r;
            if (p.accum != 0u) { y[idx] = y[idx] + val; } else { y[idx] = val; }
          }
        }
      }
      workgroupBarrier();
    }
  }
}

// @kernel GEMM_BATCH_T158
struct P { rows: u32, cols: u32, pcols: u32, accum: u32, row_off: u32, x_stride: u32, y_stride: u32, p0: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> qs: array<u32>;
@group(0) @binding(4) var<storage, read> sc: array<u32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> red16: array<vec4<f32>, 64>;

fn byte_at(i: u32) -> u32 { return (qs[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;
  let nb_tok = bd.batch;
  let ng = p.pcols / 5u;
  let rbase = row * ng;
  var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
  for (var g = lane; g < ng; g = g + 64u) {
    let code = byte_at(rbase + g);
    let q0 = (code * 171u) >> 9u; let t0 = f32(i32(code - q0 * 3u) - 1);
    let q1 = (q0 * 171u) >> 9u;   let t1 = f32(i32(q0 - q1 * 3u) - 1);
    let q2 = (q1 * 171u) >> 9u;   let t2 = f32(i32(q1 - q2 * 3u) - 1);
    let q3 = (q2 * 171u) >> 9u;   let t3 = f32(i32(q2 - q3 * 3u) - 1);
    let t4 = f32(i32(q3) - 1);
    let xi = g * 5u;
    a0.x = a0.x + t0 * x[xi] + t1 * x[xi + 1u] + t2 * x[xi + 2u] + t3 * x[xi + 3u] + t4 * x[xi + 4u];
    if (nb_tok > 1u)  { let o = 1u * p.x_stride + xi;  a0.y = a0.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 2u)  { let o = 2u * p.x_stride + xi;  a0.z = a0.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 3u)  { let o = 3u * p.x_stride + xi;  a0.w = a0.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 4u)  { let o = 4u * p.x_stride + xi;  a1.x = a1.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 5u)  { let o = 5u * p.x_stride + xi;  a1.y = a1.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 6u)  { let o = 6u * p.x_stride + xi;  a1.z = a1.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 7u)  { let o = 7u * p.x_stride + xi;  a1.w = a1.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 8u)  { let o = 8u * p.x_stride + xi;  a2.x = a2.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 9u)  { let o = 9u * p.x_stride + xi;  a2.y = a2.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 10u) { let o = 10u * p.x_stride + xi; a2.z = a2.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 11u) { let o = 11u * p.x_stride + xi; a2.w = a2.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 12u) { let o = 12u * p.x_stride + xi; a3.x = a3.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 13u) { let o = 13u * p.x_stride + xi; a3.y = a3.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 14u) { let o = 14u * p.x_stride + xi; a3.z = a3.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 15u) { let o = 15u * p.x_stride + xi; a3.w = a3.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
  }
  let rscale = half_at(row);
  let dst_r = p.row_off + row;
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    if (g4 * 4u < nb_tok) {
      red16[lane] = select(select(select(a0, a1, g4 == 1u), a2, g4 == 2u), a3, g4 == 3u);
      workgroupBarrier();
      for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
        workgroupBarrier();
      }
      if (lane == 0u) {
        let v = red16[0] * rscale;
        let b0 = g4 * 4u;
        for (var k = 0u; k < 4u; k = k + 1u) {
          if (b0 + k < nb_tok) {
            let val = select(select(select(v.x, v.y, k == 1u), v.z, k == 2u), v.w, k == 3u);
            let idx = (b0 + k) * p.y_stride + dst_r;
            if (p.accum != 0u) { y[idx] = y[idx] + val; } else { y[idx] = val; }
          }
        }
      }
      workgroupBarrier();
    }
  }
}

// @kernel GEMM_QKV_BATCH_FP32
struct P { q_rows: u32, kv_rows: u32, cols: u32, pcols: u32, x_stride: u32, q_stride: u32, kv_stride: u32, p0: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> q: array<f32>;
@group(0) @binding(5) var<storage, read_write> k: array<f32>;
@group(0) @binding(6) var<storage, read_write> v: array<f32>;
var<workgroup> red16: array<vec4<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tot_rows = p.q_rows + 2u * p.kv_rows;
  let row = wid.y * 65535u + wid.x;
  if (row >= tot_rows) { return; }
  let lane = lid.x;
  let nb_tok = bd.batch;
  let base = row * p.pcols;
  var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
  for (var c = lane; c < p.cols; c = c + 64u) {
    let wv = w[base + c];
    a0.x = a0.x + wv * x[c];
    if (nb_tok > 1u)  { a0.y = a0.y + wv * x[1u * p.x_stride + c]; }
    if (nb_tok > 2u)  { a0.z = a0.z + wv * x[2u * p.x_stride + c]; }
    if (nb_tok > 3u)  { a0.w = a0.w + wv * x[3u * p.x_stride + c]; }
    if (nb_tok > 4u)  { a1.x = a1.x + wv * x[4u * p.x_stride + c]; }
    if (nb_tok > 5u)  { a1.y = a1.y + wv * x[5u * p.x_stride + c]; }
    if (nb_tok > 6u)  { a1.z = a1.z + wv * x[6u * p.x_stride + c]; }
    if (nb_tok > 7u)  { a1.w = a1.w + wv * x[7u * p.x_stride + c]; }
    if (nb_tok > 8u)  { a2.x = a2.x + wv * x[8u * p.x_stride + c]; }
    if (nb_tok > 9u)  { a2.y = a2.y + wv * x[9u * p.x_stride + c]; }
    if (nb_tok > 10u) { a2.z = a2.z + wv * x[10u * p.x_stride + c]; }
    if (nb_tok > 11u) { a2.w = a2.w + wv * x[11u * p.x_stride + c]; }
    if (nb_tok > 12u) { a3.x = a3.x + wv * x[12u * p.x_stride + c]; }
    if (nb_tok > 13u) { a3.y = a3.y + wv * x[13u * p.x_stride + c]; }
    if (nb_tok > 14u) { a3.z = a3.z + wv * x[14u * p.x_stride + c]; }
    if (nb_tok > 15u) { a3.w = a3.w + wv * x[15u * p.x_stride + c]; }
  }
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    if (g4 * 4u < nb_tok) {
      red16[lane] = select(select(select(a0, a1, g4 == 1u), a2, g4 == 2u), a3, g4 == 3u);
      workgroupBarrier();
      for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
        workgroupBarrier();
      }
      if (lane == 0u) {
        let vr = red16[0];
        let b0 = g4 * 4u;
        for (var kk = 0u; kk < 4u; kk = kk + 1u) {
          let bi = b0 + kk;
          if (bi < nb_tok) {
            let val = select(select(select(vr.x, vr.y, kk == 1u), vr.z, kk == 2u), vr.w, kk == 3u);
            if (row < p.q_rows) { q[bi * p.q_stride + row] = val; }
            else if (row < p.q_rows + p.kv_rows) { k[bi * p.kv_stride + (row - p.q_rows)] = val; }
            else { v[bi * p.kv_stride + (row - p.q_rows - p.kv_rows)] = val; }
          }
        }
      }
      workgroupBarrier();
    }
  }
}

// @kernel GEMM_QKV_BATCH_Q4
struct P { q_rows: u32, kv_rows: u32, cols: u32, pcols: u32, x_stride: u32, q_stride: u32, kv_stride: u32, p0: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> qs: array<u32>;
@group(0) @binding(4) var<storage, read> sc: array<u32>;
@group(0) @binding(5) var<storage, read_write> q: array<f32>;
@group(0) @binding(6) var<storage, read_write> k: array<f32>;
@group(0) @binding(7) var<storage, read_write> v: array<f32>;
var<workgroup> red16: array<vec4<f32>, 64>;

fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tot_rows = p.q_rows + 2u * p.kv_rows;
  let row = wid.y * 65535u + wid.x;
  if (row >= tot_rows) { return; }
  let lane = lid.x;
  let nb_tok = bd.batch;
  let nb_blk = p.pcols / 32u;
  let nw = p.pcols / 8u;
  let wbase = row * nw;
  let sbase = row * nb_blk;
  let xvs = p.x_stride >> 2u;

  var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
  for (var w = lane; w < nw; w = w + 64u) {
    let word = qs[wbase + w];
    let scale = half_at(sbase + (w >> 2u));
    let b0 = word & 255u; let b1 = (word >> 8u) & 255u; let b2 = (word >> 16u) & 255u; let b3 = word >> 24u;
    let w0 = vec4<f32>(
      f32(i32(b0 & 15u) - 8), f32(i32(b0 >> 4u) - 8),
      f32(i32(b1 & 15u) - 8), f32(i32(b1 >> 4u) - 8)
    ) * scale;
    let w1 = vec4<f32>(
      f32(i32(b2 & 15u) - 8), f32(i32(b2 >> 4u) - 8),
      f32(i32(b3 & 15u) - 8), f32(i32(b3 >> 4u) - 8)
    ) * scale;
    let xw = w * 2u;
    a0.x = a0.x + dot(w0, x[xw]) + dot(w1, x[xw + 1u]);
    if (nb_tok > 1u)  { let o = 1u * xvs + xw;  a0.y = a0.y + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 2u)  { let o = 2u * xvs + xw;  a0.z = a0.z + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 3u)  { let o = 3u * xvs + xw;  a0.w = a0.w + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 4u)  { let o = 4u * xvs + xw;  a1.x = a1.x + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 5u)  { let o = 5u * xvs + xw;  a1.y = a1.y + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 6u)  { let o = 6u * xvs + xw;  a1.z = a1.z + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 7u)  { let o = 7u * xvs + xw;  a1.w = a1.w + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 8u)  { let o = 8u * xvs + xw;  a2.x = a2.x + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 9u)  { let o = 9u * xvs + xw;  a2.y = a2.y + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 10u) { let o = 10u * xvs + xw; a2.z = a2.z + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 11u) { let o = 11u * xvs + xw; a2.w = a2.w + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 12u) { let o = 12u * xvs + xw; a3.x = a3.x + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 13u) { let o = 13u * xvs + xw; a3.y = a3.y + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 14u) { let o = 14u * xvs + xw; a3.z = a3.z + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
    if (nb_tok > 15u) { let o = 15u * xvs + xw; a3.w = a3.w + dot(w0, x[o]) + dot(w1, x[o + 1u]); }
  }
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    if (g4 * 4u < nb_tok) {
      red16[lane] = select(select(select(a0, a1, g4 == 1u), a2, g4 == 2u), a3, g4 == 3u);
      workgroupBarrier();
      for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
        workgroupBarrier();
      }
      if (lane == 0u) {
        let vr = red16[0];
        let b0 = g4 * 4u;
        for (var kk = 0u; kk < 4u; kk = kk + 1u) {
          let bi = b0 + kk;
          if (bi < nb_tok) {
            let val = select(select(select(vr.x, vr.y, kk == 1u), vr.z, kk == 2u), vr.w, kk == 3u);
            if (row < p.q_rows) { q[bi * p.q_stride + row] = val; }
            else if (row < p.q_rows + p.kv_rows) { k[bi * p.kv_stride + (row - p.q_rows)] = val; }
            else { v[bi * p.kv_stride + (row - p.q_rows - p.kv_rows)] = val; }
          }
        }
      }
      workgroupBarrier();
    }
  }
}

// @kernel GEMM_QKV_BATCH_T158
struct P { q_rows: u32, kv_rows: u32, cols: u32, pcols: u32, x_stride: u32, q_stride: u32, kv_stride: u32, p0: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> qs: array<u32>;
@group(0) @binding(4) var<storage, read> sc: array<u32>;
@group(0) @binding(5) var<storage, read_write> q: array<f32>;
@group(0) @binding(6) var<storage, read_write> k: array<f32>;
@group(0) @binding(7) var<storage, read_write> v: array<f32>;
var<workgroup> red16: array<vec4<f32>, 64>;

fn byte_at(i: u32) -> u32 { return (qs[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
fn half_at(i: u32) -> f32 {
  let pr = unpack2x16float(sc[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tot_rows = p.q_rows + 2u * p.kv_rows;
  let row = wid.y * 65535u + wid.x;
  if (row >= tot_rows) { return; }
  let lane = lid.x;
  let nb_tok = bd.batch;
  let ng = p.pcols / 5u;
  let rbase = row * ng;
  var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
  for (var g = lane; g < ng; g = g + 64u) {
    let code = byte_at(rbase + g);
    let q0 = (code * 171u) >> 9u; let t0 = f32(i32(code - q0 * 3u) - 1);
    let q1 = (q0 * 171u) >> 9u;   let t1 = f32(i32(q0 - q1 * 3u) - 1);
    let q2 = (q1 * 171u) >> 9u;   let t2 = f32(i32(q1 - q2 * 3u) - 1);
    let q3 = (q2 * 171u) >> 9u;   let t3 = f32(i32(q2 - q3 * 3u) - 1);
    let t4 = f32(i32(q3) - 1);
    let xi = g * 5u;
    a0.x = a0.x + t0 * x[xi] + t1 * x[xi + 1u] + t2 * x[xi + 2u] + t3 * x[xi + 3u] + t4 * x[xi + 4u];
    if (nb_tok > 1u)  { let o = 1u * p.x_stride + xi;  a0.y = a0.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 2u)  { let o = 2u * p.x_stride + xi;  a0.z = a0.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 3u)  { let o = 3u * p.x_stride + xi;  a0.w = a0.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 4u)  { let o = 4u * p.x_stride + xi;  a1.x = a1.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 5u)  { let o = 5u * p.x_stride + xi;  a1.y = a1.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 6u)  { let o = 6u * p.x_stride + xi;  a1.z = a1.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 7u)  { let o = 7u * p.x_stride + xi;  a1.w = a1.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 8u)  { let o = 8u * p.x_stride + xi;  a2.x = a2.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 9u)  { let o = 9u * p.x_stride + xi;  a2.y = a2.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 10u) { let o = 10u * p.x_stride + xi; a2.z = a2.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 11u) { let o = 11u * p.x_stride + xi; a2.w = a2.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 12u) { let o = 12u * p.x_stride + xi; a3.x = a3.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 13u) { let o = 13u * p.x_stride + xi; a3.y = a3.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 14u) { let o = 14u * p.x_stride + xi; a3.z = a3.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 15u) { let o = 15u * p.x_stride + xi; a3.w = a3.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
  }
  let rscale = half_at(row);
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    if (g4 * 4u < nb_tok) {
      red16[lane] = select(select(select(a0, a1, g4 == 1u), a2, g4 == 2u), a3, g4 == 3u);
      workgroupBarrier();
      for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
        workgroupBarrier();
      }
      if (lane == 0u) {
        let vr = red16[0] * rscale;
        let b0 = g4 * 4u;
        for (var kk = 0u; kk < 4u; kk = kk + 1u) {
          let bi = b0 + kk;
          if (bi < nb_tok) {
            let val = select(select(select(vr.x, vr.y, kk == 1u), vr.z, kk == 2u), vr.w, kk == 3u);
            if (row < p.q_rows) { q[bi * p.q_stride + row] = val; }
            else if (row < p.q_rows + p.kv_rows) { k[bi * p.kv_stride + (row - p.q_rows)] = val; }
            else { v[bi * p.kv_stride + (row - p.q_rows - p.kv_rows)] = val; }
          }
        }
      }
      workgroupBarrier();
    }
  }
}

// @kernel GEMM_FFN_BATCH_FP32
struct P { rows: u32, cols: u32, pcols: u32, mode: u32, x_stride: u32, y_stride: u32, p0: u32, p1: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> w1: array<f32>;
@group(0) @binding(4) var<storage, read> w3: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> red16: array<vec4<f32>, 64>;
var<workgroup> gate_sh: array<vec4<f32>, 4>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;
  let nb_tok = bd.batch;
  let base = row * p.pcols;
  var g0 = vec4<f32>(0.0); var g1 = vec4<f32>(0.0); var g2 = vec4<f32>(0.0); var g3 = vec4<f32>(0.0);
  for (var c = lane; c < p.cols; c = c + 64u) {
    let wv = w1[base + c];
    g0.x = g0.x + wv * x[c];
    if (nb_tok > 1u)  { g0.y = g0.y + wv * x[1u * p.x_stride + c]; }
    if (nb_tok > 2u)  { g0.z = g0.z + wv * x[2u * p.x_stride + c]; }
    if (nb_tok > 3u)  { g0.w = g0.w + wv * x[3u * p.x_stride + c]; }
    if (nb_tok > 4u)  { g1.x = g1.x + wv * x[4u * p.x_stride + c]; }
    if (nb_tok > 5u)  { g1.y = g1.y + wv * x[5u * p.x_stride + c]; }
    if (nb_tok > 6u)  { g1.z = g1.z + wv * x[6u * p.x_stride + c]; }
    if (nb_tok > 7u)  { g1.w = g1.w + wv * x[7u * p.x_stride + c]; }
    if (nb_tok > 8u)  { g2.x = g2.x + wv * x[8u * p.x_stride + c]; }
    if (nb_tok > 9u)  { g2.y = g2.y + wv * x[9u * p.x_stride + c]; }
    if (nb_tok > 10u) { g2.z = g2.z + wv * x[10u * p.x_stride + c]; }
    if (nb_tok > 11u) { g2.w = g2.w + wv * x[11u * p.x_stride + c]; }
    if (nb_tok > 12u) { g3.x = g3.x + wv * x[12u * p.x_stride + c]; }
    if (nb_tok > 13u) { g3.y = g3.y + wv * x[13u * p.x_stride + c]; }
    if (nb_tok > 14u) { g3.z = g3.z + wv * x[14u * p.x_stride + c]; }
    if (nb_tok > 15u) { g3.w = g3.w + wv * x[15u * p.x_stride + c]; }
  }
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    red16[lane] = select(select(select(g0, g1, g4 == 1u), g2, g4 == 2u), g3, g4 == 3u);
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
      if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
      workgroupBarrier();
    }
    if (lane == 0u) { gate_sh[g4] = red16[0]; }
    workgroupBarrier();
  }
  let gt0 = gate_sh[0]; let gt1 = gate_sh[1]; let gt2 = gate_sh[2]; let gt3 = gate_sh[3];
  var u0 = vec4<f32>(0.0); var u1 = vec4<f32>(0.0); var u2 = vec4<f32>(0.0); var u3 = vec4<f32>(0.0);
  let need_w3 = p.mode != 0u || any(gt0 > vec4<f32>(0.0)) || (nb_tok > 4u && any(gt1 > vec4<f32>(0.0))) || (nb_tok > 8u && any(gt2 > vec4<f32>(0.0))) || (nb_tok > 12u && any(gt3 > vec4<f32>(0.0)));
  if (need_w3) {
    for (var c = lane; c < p.cols; c = c + 64u) {
      let wv = w3[base + c];
      u0.x = u0.x + wv * x[c];
      if (nb_tok > 1u)  { u0.y = u0.y + wv * x[1u * p.x_stride + c]; }
      if (nb_tok > 2u)  { u0.z = u0.z + wv * x[2u * p.x_stride + c]; }
      if (nb_tok > 3u)  { u0.w = u0.w + wv * x[3u * p.x_stride + c]; }
      if (nb_tok > 4u)  { u1.x = u1.x + wv * x[4u * p.x_stride + c]; }
      if (nb_tok > 5u)  { u1.y = u1.y + wv * x[5u * p.x_stride + c]; }
      if (nb_tok > 6u)  { u1.z = u1.z + wv * x[6u * p.x_stride + c]; }
      if (nb_tok > 7u)  { u1.w = u1.w + wv * x[7u * p.x_stride + c]; }
      if (nb_tok > 8u)  { u2.x = u2.x + wv * x[8u * p.x_stride + c]; }
      if (nb_tok > 9u)  { u2.y = u2.y + wv * x[9u * p.x_stride + c]; }
      if (nb_tok > 10u) { u2.z = u2.z + wv * x[10u * p.x_stride + c]; }
      if (nb_tok > 11u) { u2.w = u2.w + wv * x[11u * p.x_stride + c]; }
      if (nb_tok > 12u) { u3.x = u3.x + wv * x[12u * p.x_stride + c]; }
      if (nb_tok > 13u) { u3.y = u3.y + wv * x[13u * p.x_stride + c]; }
      if (nb_tok > 14u) { u3.z = u3.z + wv * x[14u * p.x_stride + c]; }
      if (nb_tok > 15u) { u3.w = u3.w + wv * x[15u * p.x_stride + c]; }
    }
  }
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    if (g4 * 4u < nb_tok) {
      red16[lane] = select(select(select(u0, u1, g4 == 1u), u2, g4 == 2u), u3, g4 == 3u);
      workgroupBarrier();
      for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
        workgroupBarrier();
      }
      if (lane == 0u) {
        let up = red16[0];
        let gt = gate_sh[g4];
        var out4: vec4<f32>;
        if (p.mode == 0u) {
          let gp = max(gt, vec4<f32>(0.0));
          out4 = (gp * gp) * up;
        } else {
          out4 = (gt / (vec4<f32>(1.0) + exp(-gt))) * up;
        }
        let b0 = g4 * 4u;
        for (var kk = 0u; kk < 4u; kk = kk + 1u) {
          if (b0 + kk < nb_tok) {
            y[(b0 + kk) * p.y_stride + row] = select(select(select(out4.x, out4.y, kk == 1u), out4.z, kk == 2u), out4.w, kk == 3u);
          }
        }
      }
      workgroupBarrier();
    }
  }
}

// @kernel GEMM_FFN_BATCH_Q4
struct P { rows: u32, cols: u32, pcols: u32, mode: u32, x_stride: u32, y_stride: u32, p0: u32, p1: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> qs1: array<u32>;
@group(0) @binding(4) var<storage, read> sc1: array<u32>;
@group(0) @binding(5) var<storage, read> qs3: array<u32>;
@group(0) @binding(6) var<storage, read> sc3: array<u32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;
var<workgroup> red16: array<vec4<f32>, 64>;
var<workgroup> gate_sh: array<vec4<f32>, 4>;

fn half_at_1(i: u32) -> f32 {
  let pr = unpack2x16float(sc1[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}
fn half_at_3(i: u32) -> f32 {
  let pr = unpack2x16float(sc3[i >> 1u]);
  return select(pr.x, pr.y, (i & 1u) == 1u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;
  let nb_tok = bd.batch;
  let nb_blk = p.pcols / 32u;
  let nw = p.pcols / 8u;
  let wbase = row * nw;
  let sbase = row * nb_blk;
  let xvs = p.x_stride >> 2u;

  var g0 = vec4<f32>(0.0); var g1 = vec4<f32>(0.0); var g2 = vec4<f32>(0.0); var g3 = vec4<f32>(0.0);
  var u0 = vec4<f32>(0.0); var u1 = vec4<f32>(0.0); var u2 = vec4<f32>(0.0); var u3 = vec4<f32>(0.0);

  if (p.mode != 0u) {
    for (var w = lane; w < nw; w = w + 64u) {
      let word1 = qs1[wbase + w];
      let scale1 = half_at_1(sbase + (w >> 2u));
      let b10 = word1 & 255u; let b11 = (word1 >> 8u) & 255u; let b12 = (word1 >> 16u) & 255u; let b13 = word1 >> 24u;
      let wg0 = vec4<f32>(f32(i32(b10 & 15u) - 8), f32(i32(b10 >> 4u) - 8), f32(i32(b11 & 15u) - 8), f32(i32(b11 >> 4u) - 8)) * scale1;
      let wg1 = vec4<f32>(f32(i32(b12 & 15u) - 8), f32(i32(b12 >> 4u) - 8), f32(i32(b13 & 15u) - 8), f32(i32(b13 >> 4u) - 8)) * scale1;

      let word3 = qs3[wbase + w];
      let scale3 = half_at_3(sbase + (w >> 2u));
      let b30 = word3 & 255u; let b31 = (word3 >> 8u) & 255u; let b32 = (word3 >> 16u) & 255u; let b33 = word3 >> 24u;
      let wu0 = vec4<f32>(f32(i32(b30 & 15u) - 8), f32(i32(b30 >> 4u) - 8), f32(i32(b31 & 15u) - 8), f32(i32(b31 >> 4u) - 8)) * scale3;
      let wu1 = vec4<f32>(f32(i32(b32 & 15u) - 8), f32(i32(b32 >> 4u) - 8), f32(i32(b33 & 15u) - 8), f32(i32(b33 >> 4u) - 8)) * scale3;

      let xw = w * 2u;
      let x00 = x[xw]; let x01 = x[xw + 1u];
      g0.x = g0.x + dot(wg0, x00) + dot(wg1, x01);
      u0.x = u0.x + dot(wu0, x00) + dot(wu1, x01);
      if (nb_tok > 1u)  { let o = 1u * xvs + xw;  let xa = x[o]; let xb = x[o + 1u]; g0.y = g0.y + dot(wg0, xa) + dot(wg1, xb); u0.y = u0.y + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 2u)  { let o = 2u * xvs + xw;  let xa = x[o]; let xb = x[o + 1u]; g0.z = g0.z + dot(wg0, xa) + dot(wg1, xb); u0.z = u0.z + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 3u)  { let o = 3u * xvs + xw;  let xa = x[o]; let xb = x[o + 1u]; g0.w = g0.w + dot(wg0, xa) + dot(wg1, xb); u0.w = u0.w + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 4u)  { let o = 4u * xvs + xw;  let xa = x[o]; let xb = x[o + 1u]; g1.x = g1.x + dot(wg0, xa) + dot(wg1, xb); u1.x = u1.x + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 5u)  { let o = 5u * xvs + xw;  let xa = x[o]; let xb = x[o + 1u]; g1.y = g1.y + dot(wg0, xa) + dot(wg1, xb); u1.y = u1.y + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 6u)  { let o = 6u * xvs + xw;  let xa = x[o]; let xb = x[o + 1u]; g1.z = g1.z + dot(wg0, xa) + dot(wg1, xb); u1.z = u1.z + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 7u)  { let o = 7u * xvs + xw;  let xa = x[o]; let xb = x[o + 1u]; g1.w = g1.w + dot(wg0, xa) + dot(wg1, xb); u1.w = u1.w + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 8u)  { let o = 8u * xvs + xw;  let xa = x[o]; let xb = x[o + 1u]; g2.x = g2.x + dot(wg0, xa) + dot(wg1, xb); u2.x = u2.x + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 9u)  { let o = 9u * xvs + xw;  let xa = x[o]; let xb = x[o + 1u]; g2.y = g2.y + dot(wg0, xa) + dot(wg1, xb); u2.y = u2.y + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 10u) { let o = 10u * xvs + xw; let xa = x[o]; let xb = x[o + 1u]; g2.z = g2.z + dot(wg0, xa) + dot(wg1, xb); u2.z = u2.z + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 11u) { let o = 11u * xvs + xw; let xa = x[o]; let xb = x[o + 1u]; g2.w = g2.w + dot(wg0, xa) + dot(wg1, xb); u2.w = u2.w + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 12u) { let o = 12u * xvs + xw; let xa = x[o]; let xb = x[o + 1u]; g3.x = g3.x + dot(wg0, xa) + dot(wg1, xb); u3.x = u3.x + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 13u) { let o = 13u * xvs + xw; let xa = x[o]; let xb = x[o + 1u]; g3.y = g3.y + dot(wg0, xa) + dot(wg1, xb); u3.y = u3.y + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 14u) { let o = 14u * xvs + xw; let xa = x[o]; let xb = x[o + 1u]; g3.z = g3.z + dot(wg0, xa) + dot(wg1, xb); u3.z = u3.z + dot(wu0, xa) + dot(wu1, xb); }
      if (nb_tok > 15u) { let o = 15u * xvs + xw; let xa = x[o]; let xb = x[o + 1u]; g3.w = g3.w + dot(wg0, xa) + dot(wg1, xb); u3.w = u3.w + dot(wu0, xa) + dot(wu1, xb); }
    }
    for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
      if (g4 * 4u < nb_tok) {
        red16[lane] = select(select(select(g0, g1, g4 == 1u), g2, g4 == 2u), g3, g4 == 3u);
        workgroupBarrier();
        for (var s = 32u; s > 0u; s = s >> 1u) {
          if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
          workgroupBarrier();
        }
        if (lane == 0u) { gate_sh[g4] = red16[0]; }
        workgroupBarrier();
        red16[lane] = select(select(select(u0, u1, g4 == 1u), u2, g4 == 2u), u3, g4 == 3u);
        workgroupBarrier();
        for (var s = 32u; s > 0u; s = s >> 1u) {
          if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
          workgroupBarrier();
        }
        if (lane == 0u) {
          let gt = gate_sh[g4];
          let up = red16[0];
          let out4 = (gt / (vec4<f32>(1.0) + exp(-gt))) * up;
          let b0 = g4 * 4u;
          for (var kk = 0u; kk < 4u; kk = kk + 1u) {
            if (b0 + kk < nb_tok) {
              y[(b0 + kk) * p.y_stride + row] = select(select(select(out4.x, out4.y, kk == 1u), out4.z, kk == 2u), out4.w, kk == 3u);
            }
          }
        }
        workgroupBarrier();
      }
    }
    return;
  }

  for (var w = lane; w < nw; w = w + 64u) {
    let word1 = qs1[wbase + w];
    let scale1 = half_at_1(sbase + (w >> 2u));
    let b10 = word1 & 255u; let b11 = (word1 >> 8u) & 255u; let b12 = (word1 >> 16u) & 255u; let b13 = word1 >> 24u;
    let wg0 = vec4<f32>(f32(i32(b10 & 15u) - 8), f32(i32(b10 >> 4u) - 8), f32(i32(b11 & 15u) - 8), f32(i32(b11 >> 4u) - 8)) * scale1;
    let wg1 = vec4<f32>(f32(i32(b12 & 15u) - 8), f32(i32(b12 >> 4u) - 8), f32(i32(b13 & 15u) - 8), f32(i32(b13 >> 4u) - 8)) * scale1;
    let xw = w * 2u;
    g0.x = g0.x + dot(wg0, x[xw]) + dot(wg1, x[xw + 1u]);
    if (nb_tok > 1u)  { let o = 1u * xvs + xw;  g0.y = g0.y + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 2u)  { let o = 2u * xvs + xw;  g0.z = g0.z + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 3u)  { let o = 3u * xvs + xw;  g0.w = g0.w + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 4u)  { let o = 4u * xvs + xw;  g1.x = g1.x + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 5u)  { let o = 5u * xvs + xw;  g1.y = g1.y + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 6u)  { let o = 6u * xvs + xw;  g1.z = g1.z + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 7u)  { let o = 7u * xvs + xw;  g1.w = g1.w + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 8u)  { let o = 8u * xvs + xw;  g2.x = g2.x + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 9u)  { let o = 9u * xvs + xw;  g2.y = g2.y + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 10u) { let o = 10u * xvs + xw; g2.z = g2.z + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 11u) { let o = 11u * xvs + xw; g2.w = g2.w + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 12u) { let o = 12u * xvs + xw; g3.x = g3.x + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 13u) { let o = 13u * xvs + xw; g3.y = g3.y + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 14u) { let o = 14u * xvs + xw; g3.z = g3.z + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
    if (nb_tok > 15u) { let o = 15u * xvs + xw; g3.w = g3.w + dot(wg0, x[o]) + dot(wg1, x[o + 1u]); }
  }
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    red16[lane] = select(select(select(g0, g1, g4 == 1u), g2, g4 == 2u), g3, g4 == 3u);
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
      if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
      workgroupBarrier();
    }
    if (lane == 0u) { gate_sh[g4] = red16[0]; }
    workgroupBarrier();
  }
  let gt0 = gate_sh[0]; let gt1 = gate_sh[1]; let gt2 = gate_sh[2]; let gt3 = gate_sh[3];
  if (any(gt0 > vec4<f32>(0.0)) || (nb_tok > 4u && any(gt1 > vec4<f32>(0.0))) || (nb_tok > 8u && any(gt2 > vec4<f32>(0.0))) || (nb_tok > 12u && any(gt3 > vec4<f32>(0.0)))) {
    for (var w = lane; w < nw; w = w + 64u) {
      let word3 = qs3[wbase + w];
      let scale3 = half_at_3(sbase + (w >> 2u));
      let b30 = word3 & 255u; let b31 = (word3 >> 8u) & 255u; let b32 = (word3 >> 16u) & 255u; let b33 = word3 >> 24u;
      let wu0 = vec4<f32>(f32(i32(b30 & 15u) - 8), f32(i32(b30 >> 4u) - 8), f32(i32(b31 & 15u) - 8), f32(i32(b31 >> 4u) - 8)) * scale3;
      let wu1 = vec4<f32>(f32(i32(b32 & 15u) - 8), f32(i32(b32 >> 4u) - 8), f32(i32(b33 & 15u) - 8), f32(i32(b33 >> 4u) - 8)) * scale3;
      let xw = w * 2u;
      u0.x = u0.x + dot(wu0, x[xw]) + dot(wu1, x[xw + 1u]);
      if (nb_tok > 1u)  { let o = 1u * xvs + xw;  u0.y = u0.y + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 2u)  { let o = 2u * xvs + xw;  u0.z = u0.z + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 3u)  { let o = 3u * xvs + xw;  u0.w = u0.w + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 4u)  { let o = 4u * xvs + xw;  u1.x = u1.x + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 5u)  { let o = 5u * xvs + xw;  u1.y = u1.y + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 6u)  { let o = 6u * xvs + xw;  u1.z = u1.z + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 7u)  { let o = 7u * xvs + xw;  u1.w = u1.w + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 8u)  { let o = 8u * xvs + xw;  u2.x = u2.x + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 9u)  { let o = 9u * xvs + xw;  u2.y = u2.y + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 10u) { let o = 10u * xvs + xw; u2.z = u2.z + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 11u) { let o = 11u * xvs + xw; u2.w = u2.w + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 12u) { let o = 12u * xvs + xw; u3.x = u3.x + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 13u) { let o = 13u * xvs + xw; u3.y = u3.y + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 14u) { let o = 14u * xvs + xw; u3.z = u3.z + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
      if (nb_tok > 15u) { let o = 15u * xvs + xw; u3.w = u3.w + dot(wu0, x[o]) + dot(wu1, x[o + 1u]); }
    }
  }
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    if (g4 * 4u < nb_tok) {
      red16[lane] = select(select(select(u0, u1, g4 == 1u), u2, g4 == 2u), u3, g4 == 3u);
      workgroupBarrier();
      for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
        workgroupBarrier();
      }
      if (lane == 0u) {
        let gp = max(gate_sh[g4], vec4<f32>(0.0));
        let out4 = (gp * gp) * red16[0];
        let b0 = g4 * 4u;
        for (var kk = 0u; kk < 4u; kk = kk + 1u) {
          if (b0 + kk < nb_tok) {
            y[(b0 + kk) * p.y_stride + row] = select(select(select(out4.x, out4.y, kk == 1u), out4.z, kk == 2u), out4.w, kk == 3u);
          }
        }
      }
      workgroupBarrier();
    }
  }
}

// @kernel GEMM_FFN_BATCH_T158
struct P { rows: u32, cols: u32, pcols: u32, mode: u32, x_stride: u32, y_stride: u32, p0: u32, p1: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> qs1: array<u32>;
@group(0) @binding(4) var<storage, read> sc1: array<u32>;
@group(0) @binding(5) var<storage, read> qs3: array<u32>;
@group(0) @binding(6) var<storage, read> sc3: array<u32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;
var<workgroup> red16: array<vec4<f32>, 64>;
var<workgroup> gate_sh: array<vec4<f32>, 4>;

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

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * 65535u + wid.x;
  if (row >= p.rows) { return; }
  let lane = lid.x;
  let nb_tok = bd.batch;
  let ng = p.pcols / 5u;
  let rbase = row * ng;
  let s1 = half_at_1(row);
  let s3 = half_at_3(row);

  var g0 = vec4<f32>(0.0); var g1 = vec4<f32>(0.0); var g2 = vec4<f32>(0.0); var g3 = vec4<f32>(0.0);
  for (var g = lane; g < ng; g = g + 64u) {
    let code = byte_at_1(rbase + g);
    let q0 = (code * 171u) >> 9u; let t0 = f32(i32(code - q0 * 3u) - 1);
    let q1 = (q0 * 171u) >> 9u;   let t1 = f32(i32(q0 - q1 * 3u) - 1);
    let q2 = (q1 * 171u) >> 9u;   let t2 = f32(i32(q1 - q2 * 3u) - 1);
    let q3 = (q2 * 171u) >> 9u;   let t3 = f32(i32(q2 - q3 * 3u) - 1);
    let t4 = f32(i32(q3) - 1);
    let xi = g * 5u;
    g0.x = g0.x + t0 * x[xi] + t1 * x[xi + 1u] + t2 * x[xi + 2u] + t3 * x[xi + 3u] + t4 * x[xi + 4u];
    if (nb_tok > 1u)  { let o = 1u * p.x_stride + xi;  g0.y = g0.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 2u)  { let o = 2u * p.x_stride + xi;  g0.z = g0.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 3u)  { let o = 3u * p.x_stride + xi;  g0.w = g0.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 4u)  { let o = 4u * p.x_stride + xi;  g1.x = g1.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 5u)  { let o = 5u * p.x_stride + xi;  g1.y = g1.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 6u)  { let o = 6u * p.x_stride + xi;  g1.z = g1.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 7u)  { let o = 7u * p.x_stride + xi;  g1.w = g1.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 8u)  { let o = 8u * p.x_stride + xi;  g2.x = g2.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 9u)  { let o = 9u * p.x_stride + xi;  g2.y = g2.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 10u) { let o = 10u * p.x_stride + xi; g2.z = g2.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 11u) { let o = 11u * p.x_stride + xi; g2.w = g2.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 12u) { let o = 12u * p.x_stride + xi; g3.x = g3.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 13u) { let o = 13u * p.x_stride + xi; g3.y = g3.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 14u) { let o = 14u * p.x_stride + xi; g3.z = g3.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    if (nb_tok > 15u) { let o = 15u * p.x_stride + xi; g3.w = g3.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
  }
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    red16[lane] = select(select(select(g0, g1, g4 == 1u), g2, g4 == 2u), g3, g4 == 3u);
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
      if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
      workgroupBarrier();
    }
    if (lane == 0u) { gate_sh[g4] = red16[0] * s1; }
    workgroupBarrier();
  }
  let gt0 = gate_sh[0]; let gt1 = gate_sh[1]; let gt2 = gate_sh[2]; let gt3 = gate_sh[3];
  var u0 = vec4<f32>(0.0); var u1 = vec4<f32>(0.0); var u2 = vec4<f32>(0.0); var u3 = vec4<f32>(0.0);
  if (p.mode != 0u || any(gt0 > vec4<f32>(0.0)) || (nb_tok > 4u && any(gt1 > vec4<f32>(0.0))) || (nb_tok > 8u && any(gt2 > vec4<f32>(0.0))) || (nb_tok > 12u && any(gt3 > vec4<f32>(0.0)))) {
    for (var g = lane; g < ng; g = g + 64u) {
      let code = byte_at_3(rbase + g);
      let q0 = (code * 171u) >> 9u; let t0 = f32(i32(code - q0 * 3u) - 1);
      let q1 = (q0 * 171u) >> 9u;   let t1 = f32(i32(q0 - q1 * 3u) - 1);
      let q2 = (q1 * 171u) >> 9u;   let t2 = f32(i32(q1 - q2 * 3u) - 1);
      let q3 = (q2 * 171u) >> 9u;   let t3 = f32(i32(q2 - q3 * 3u) - 1);
      let t4 = f32(i32(q3) - 1);
      let xi = g * 5u;
      u0.x = u0.x + t0 * x[xi] + t1 * x[xi + 1u] + t2 * x[xi + 2u] + t3 * x[xi + 3u] + t4 * x[xi + 4u];
      if (nb_tok > 1u)  { let o = 1u * p.x_stride + xi;  u0.y = u0.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 2u)  { let o = 2u * p.x_stride + xi;  u0.z = u0.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 3u)  { let o = 3u * p.x_stride + xi;  u0.w = u0.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 4u)  { let o = 4u * p.x_stride + xi;  u1.x = u1.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 5u)  { let o = 5u * p.x_stride + xi;  u1.y = u1.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 6u)  { let o = 6u * p.x_stride + xi;  u1.z = u1.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 7u)  { let o = 7u * p.x_stride + xi;  u1.w = u1.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 8u)  { let o = 8u * p.x_stride + xi;  u2.x = u2.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 9u)  { let o = 9u * p.x_stride + xi;  u2.y = u2.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 10u) { let o = 10u * p.x_stride + xi; u2.z = u2.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 11u) { let o = 11u * p.x_stride + xi; u2.w = u2.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 12u) { let o = 12u * p.x_stride + xi; u3.x = u3.x + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 13u) { let o = 13u * p.x_stride + xi; u3.y = u3.y + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 14u) { let o = 14u * p.x_stride + xi; u3.z = u3.z + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
      if (nb_tok > 15u) { let o = 15u * p.x_stride + xi; u3.w = u3.w + t0 * x[o] + t1 * x[o + 1u] + t2 * x[o + 2u] + t3 * x[o + 3u] + t4 * x[o + 4u]; }
    }
  }
  for (var g4 = 0u; g4 < 4u; g4 = g4 + 1u) {
    if (g4 * 4u < nb_tok) {
      red16[lane] = select(select(select(u0, u1, g4 == 1u), u2, g4 == 2u), u3, g4 == 3u);
      workgroupBarrier();
      for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lane < s) { red16[lane] = red16[lane] + red16[lane + s]; }
        workgroupBarrier();
      }
      if (lane == 0u) {
        let up = red16[0] * s3;
        let gt = gate_sh[g4];
        var out4: vec4<f32>;
        if (p.mode == 0u) {
          let gp = max(gt, vec4<f32>(0.0));
          out4 = (gp * gp) * up;
        } else {
          out4 = (gt / (vec4<f32>(1.0) + exp(-gt))) * up;
        }
        let b0 = g4 * 4u;
        for (var kk = 0u; kk < 4u; kk = kk + 1u) {
          if (b0 + kk < nb_tok) {
            y[(b0 + kk) * p.y_stride + row] = select(select(select(out4.x, out4.y, kk == 1u), out4.z, kk == 2u), out4.w, kk == 3u);
          }
        }
      }
      workgroupBarrier();
    }
  }
}

// @kernel ROPE_QK_KV_BATCH
struct P { n_heads: u32, n_kv: u32, hd: u32, qknorm: u32, eps: f32, max_seq: u32, layer_off: u32, vres: u32, q_stride: u32, kv_stride: u32, p0: u32, p1: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@group(0) @binding(5) var<storage, read_write> v0: array<f32>;
@group(0) @binding(6) var<storage, read> rcos: array<f32>;
@group(0) @binding(7) var<storage, read> rsin: array<f32>;
@group(0) @binding(8) var<storage, read_write> kc: array<f32>;
@group(0) @binding(9) var<storage, read_write> vc: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let bi = wid.y;
  if (bi >= bd.batch) { return; }
  let i = gid.x;
  let kv_dim = p.n_kv * p.hd;
  let qk_heads = p.n_heads + p.n_kv;
  if (i >= qk_heads + kv_dim) { return; }
  let pos = min(bd.pos + bi, p.max_seq - 1u);
  let q_off = bi * p.q_stride;
  let kv_off = bi * p.kv_stride;

  if (i < p.n_heads) {
    let half = p.hd / 2u;
    let cbase = pos * half;
    let b = q_off + i * p.hd;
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
    let cbase = pos * half;
    let b = kv_off + kh * p.hd;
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
    let kc_base = p.layer_off + pos * kv_dim + kh * p.hd;
    for (var j = 0u; j < p.hd; j = j + 1u) {
      let kv = k[b + j] * inv;
      if (p.qknorm != 0u) { k[b + j] = kv; }
      kc[kc_base + j] = kv;
    }
    return;
  }

  let vi = i - qk_heads;
  var val = v[kv_off + vi];
  if (p.vres == 1u) { v0[kv_off + vi] = val; }
  if (p.vres == 2u) { val = 0.5 * (val + v0[kv_off + vi]); v[kv_off + vi] = val; }
  vc[p.layer_off + pos * kv_dim + vi] = val;
}

// @kernel ROPE_QK_KV_BATCH_F16
struct P { n_heads: u32, n_kv: u32, hd: u32, qknorm: u32, eps: f32, max_seq: u32, layer_off: u32, vres: u32, q_stride: u32, kv_stride: u32, p0: u32, p1: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@group(0) @binding(5) var<storage, read_write> v0: array<f32>;
@group(0) @binding(6) var<storage, read> rcos: array<f32>;
@group(0) @binding(7) var<storage, read> rsin: array<f32>;
@group(0) @binding(8) var<storage, read_write> kc_f16: array<u32>;
@group(0) @binding(9) var<storage, read_write> vc_f16: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let bi = wid.y;
  if (bi >= bd.batch) { return; }
  let i = gid.x;
  let kv_dim = p.n_kv * p.hd;
  let kv_pairs = kv_dim >> 1u;
  let qk_heads = p.n_heads + p.n_kv;
  if (i >= qk_heads + kv_pairs) { return; }
  let pos = min(bd.pos + bi, p.max_seq - 1u);
  let q_off = bi * p.q_stride;
  let kv_off = bi * p.kv_stride;

  if (i < p.n_heads) {
    let half = p.hd / 2u;
    let cbase = pos * half;
    let b = q_off + i * p.hd;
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
    let cbase = pos * half;
    let b = kv_off + kh * p.hd;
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
    let kc_pair_base = (p.layer_off + pos * kv_dim + kh * p.hd) >> 1u;
    for (var p2 = 0u; p2 < half; p2 = p2 + 1u) {
      let kv0 = k[b + p2 * 2u] * inv;
      let kv1 = k[b + p2 * 2u + 1u] * inv;
      if (p.qknorm != 0u) {
        k[b + p2 * 2u] = kv0;
        k[b + p2 * 2u + 1u] = kv1;
      }
      kc_f16[kc_pair_base + p2] = pack2x16float(vec2<f32>(kv0, kv1));
    }
    return;
  }

  let vp = i - qk_heads;
  let vi0 = vp * 2u;
  let vi1 = vi0 + 1u;
  var val0 = v[kv_off + vi0];
  var val1 = v[kv_off + vi1];
  if (p.vres == 1u) { v0[kv_off + vi0] = val0; v0[kv_off + vi1] = val1; }
  if (p.vres == 2u) {
    val0 = 0.5 * (val0 + v0[kv_off + vi0]); v[kv_off + vi0] = val0;
    val1 = 0.5 * (val1 + v0[kv_off + vi1]); v[kv_off + vi1] = val1;
  }
  vc_f16[((p.layer_off + pos * kv_dim) >> 1u) + vp] = pack2x16float(vec2<f32>(val0, val1));
}

// @kernel ATTENTION_BATCH
struct P { n_heads: u32, n_kv: u32, hd: u32, max_seq: u32, layer_off: u32, inv_sqrt_hd: f32, q_stride: u32, p0: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kc: array<f32>;
@group(0) @binding(4) var<storage, read> vc: array<f32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;
var<workgroup> sq: array<f32, 256>;
var<workgroup> so: array<f32, 2048>;
var<workgroup> sdot: array<f32, 64>;
var<workgroup> sm: array<f32, 8>;
var<workgroup> sls: array<f32, 8>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let bi = wid.y;
  if (bi >= bd.batch) { return; }
  let lane = lid.x;
  let sub = lane >> 3u;
  let sl = lane & 7u;
  let hd = p.hd;
  let kv_dim = p.n_kv * hd;
  let kvh = h / (p.n_heads / p.n_kv);
  let pos = min(bd.pos + bi, p.max_seq - 1u);
  let n = pos + 1u;
  let q_base = bi * p.q_stride + h * hd;

  for (var idx = lane; idx < hd; idx = idx + 64u) {
    sq[idx] = q[q_base + idx] * p.inv_sqrt_hd;
  }
  for (var idx = sl; idx < hd; idx = idx + 8u) {
    so[sub * hd + idx] = 0.0;
  }
  workgroupBarrier();

  var m_i = -1e30;
  var l_i = 0.0;
  for (var t_base = 0u; t_base < n; t_base = t_base + 8u) {
    let t = t_base + sub;
    var pd = 0.0;
    let kb = p.layer_off + t * kv_dim + kvh * hd;
    if (t < n) {
      for (var idx = sl; idx < hd; idx = idx + 8u) {
        pd = pd + sq[idx] * kc[kb + idx];
      }
    }
    sdot[lane] = pd;
    workgroupBarrier();

    if (t < n) {
      let sb = sub * 8u;
      let score = sdot[sb] + sdot[sb + 1u] + sdot[sb + 2u] + sdot[sb + 3u]
                + sdot[sb + 4u] + sdot[sb + 5u] + sdot[sb + 6u] + sdot[sb + 7u];
      let m_new = max(m_i, score);
      let alpha = select(exp(m_i - m_new), 0.0, l_i == 0.0);
      let beta = exp(score - m_new);
      l_i = l_i * alpha + beta;
      m_i = m_new;
      let ob = sub * hd;
      for (var idx = sl; idx < hd; idx = idx + 8u) {
        so[ob + idx] = so[ob + idx] * alpha + beta * vc[kb + idx];
      }
    }
    workgroupBarrier();
  }

  if (sl == 0u) {
    sm[sub] = m_i;
    sls[sub] = l_i;
  }
  workgroupBarrier();

  var m_all = -1e30;
  for (var s = 0u; s < 8u; s = s + 1u) {
    if (sls[s] > 0.0) { m_all = max(m_all, sm[s]); }
  }
  var den = 0.0;
  for (var s = 0u; s < 8u; s = s + 1u) {
    if (sls[s] > 0.0) { den = den + sls[s] * exp(sm[s] - m_all); }
  }
  let inv_den = select(1.0 / den, 0.0, den <= 0.0);
  for (var idx = lane; idx < hd; idx = idx + 64u) {
    var num = 0.0;
    for (var s = 0u; s < 8u; s = s + 1u) {
      if (sls[s] > 0.0) {
        num = num + so[s * hd + idx] * exp(sm[s] - m_all);
      }
    }
    o[q_base + idx] = num * inv_den;
  }
}

// @kernel ATTENTION_BATCH_F16
struct P { n_heads: u32, n_kv: u32, hd: u32, max_seq: u32, layer_off: u32, inv_sqrt_hd: f32, q_stride: u32, p0: u32 }
struct BatchDyn { pos: u32, batch: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> bd: BatchDyn;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kc_f16: array<u32>;
@group(0) @binding(4) var<storage, read> vc_f16: array<u32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;
var<workgroup> sq: array<f32, 256>;
var<workgroup> so: array<f32, 2048>;
var<workgroup> sdot: array<f32, 64>;
var<workgroup> sm: array<f32, 8>;
var<workgroup> sls: array<f32, 8>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let bi = wid.y;
  if (bi >= bd.batch) { return; }
  let lane = lid.x;
  let sub = lane >> 3u;
  let sl = lane & 7u;
  let hd = p.hd;
  let half_hd = hd >> 1u;
  let kv_dim = p.n_kv * hd;
  let kvh = h / (p.n_heads / p.n_kv);
  let pos = min(bd.pos + bi, p.max_seq - 1u);
  let n = pos + 1u;
  let q_base = bi * p.q_stride + h * hd;

  for (var idx = lane; idx < hd; idx = idx + 64u) {
    sq[idx] = q[q_base + idx] * p.inv_sqrt_hd;
  }
  for (var idx = sl; idx < hd; idx = idx + 8u) {
    so[sub * hd + idx] = 0.0;
  }
  workgroupBarrier();

  var m_i = -1e30;
  var l_i = 0.0;
  for (var t_base = 0u; t_base < n; t_base = t_base + 8u) {
    let t = t_base + sub;
    var pd = 0.0;
    let kp_base = (p.layer_off + t * kv_dim + kvh * hd) >> 1u;
    if (t < n) {
      for (var p2 = sl; p2 < half_hd; p2 = p2 + 8u) {
        let kp = unpack2x16float(kc_f16[kp_base + p2]);
        pd = pd + sq[p2 * 2u] * kp.x + sq[p2 * 2u + 1u] * kp.y;
      }
    }
    sdot[lane] = pd;
    workgroupBarrier();

    if (t < n) {
      let sb = sub * 8u;
      let score = sdot[sb] + sdot[sb + 1u] + sdot[sb + 2u] + sdot[sb + 3u]
                + sdot[sb + 4u] + sdot[sb + 5u] + sdot[sb + 6u] + sdot[sb + 7u];
      let m_new = max(m_i, score);
      let alpha = select(exp(m_i - m_new), 0.0, l_i == 0.0);
      let beta = exp(score - m_new);
      l_i = l_i * alpha + beta;
      m_i = m_new;
      let ob = sub * hd;
      for (var p2 = sl; p2 < half_hd; p2 = p2 + 8u) {
        let vp = unpack2x16float(vc_f16[kp_base + p2]);
        so[ob + p2 * 2u] = so[ob + p2 * 2u] * alpha + beta * vp.x;
        so[ob + p2 * 2u + 1u] = so[ob + p2 * 2u + 1u] * alpha + beta * vp.y;
      }
    }
    workgroupBarrier();
  }

  if (sl == 0u) {
    sm[sub] = m_i;
    sls[sub] = l_i;
  }
  workgroupBarrier();

  var m_all = -1e30;
  for (var s = 0u; s < 8u; s = s + 1u) {
    if (sls[s] > 0.0) { m_all = max(m_all, sm[s]); }
  }
  var den = 0.0;
  for (var s = 0u; s < 8u; s = s + 1u) {
    if (sls[s] > 0.0) { den = den + sls[s] * exp(sm[s] - m_all); }
  }
  let inv_den = select(1.0 / den, 0.0, den <= 0.0);
  for (var idx = lane; idx < hd; idx = idx + 64u) {
    var num = 0.0;
    for (var s = 0u; s < 8u; s = s + 1u) {
      if (sls[s] > 0.0) {
        num = num + so[s * hd + idx] * exp(sm[s] - m_all);
      }
    }
    o[q_base + idx] = num * inv_den;
  }
}

// @kernel KV_UNPACK_F16
struct P { count_pairs: u32, src_pair_off: u32, dst_f32_off: u32, p0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src_f16: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_f32: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.count_pairs) { return; }
  let pr = unpack2x16float(src_f16[p.src_pair_off + i]);
  dst_f32[p.dst_f32_off + i * 2u] = pr.x;
  dst_f32[p.dst_f32_off + i * 2u + 1u] = pr.y;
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
struct P { d_model: u32, vocab: u32, is_f16: u32, p0: u32 }
struct StepDyn { tok_slot: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<uniform> sd: StepDyn;
@group(0) @binding(2) var<storage, read> emb_u32: array<u32>;
@group(0) @binding(3) var<storage, read> tok_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> x_out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.d_model) { return; }
  var tok = tok_buf[sd.tok_slot];
  if (tok >= p.vocab) { tok = 0u; }
  let idx = tok * p.d_model + i;
  if (p.is_f16 != 0u) {
    let pr = unpack2x16float(emb_u32[idx >> 1u]);
    x_out[i] = select(pr.x, pr.y, (idx & 1u) == 1u);
  } else {
    x_out[i] = bitcast<f32>(emb_u32[idx]);
  }
}
