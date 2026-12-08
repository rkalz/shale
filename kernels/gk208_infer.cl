/*
 * gk208_infer.cl — Hyper-Optimized Kepler GK208 (GT 740M, sm_35) Inference Kernels
 * Features:
 *   - Inline PTX: ld.global.nc.v4.u32, ld.global.nc.v4.f32, shfl.down.b32, fma.rn.f32
 *   - Zero-Multiply T158-TMAC 15.2 KB Shared-Memory LUT (5 trits/byte, 80 weights/uint4)
 *   - Split-SoA Q4_0 128-bit coalesced warp-shuffle GEMV + Batched K-token GEMM
 *   - Fused RoPE + KV-Cache + GQA Online-Softmax Attention
 *   - Persistent Single-Launch 2-SMX Megakernel (1024 threads = 2x512, L2 atomic barrier)
 */

inline float fp16_to_f32(ushort h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

inline uint ldg_u32(const __global uint* p) {
    uint r;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

inline uint4 ldg_u4(const __global uint4* p) {
    uint4 r;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

inline float4 ldg_f4(const __global float4* p) {
    float4 r;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

inline float ptx_fma(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

inline float warp_reduce_sum(float v) {
    float t;
    asm volatile("shfl.down.b32 %0, %1, 16, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 8, 31;"  : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 4, 31;"  : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 2, 31;"  : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 1, 31;"  : "=f"(t) : "f"(v)); v += t;
    return v;
}

inline float warp16_reduce_sum(float v) {
    float t;
    asm volatile("shfl.down.b32 %0, %1, 8, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 4, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 2, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 1, 31;" : "=f"(t) : "f"(v)); v += t;
    return v;
}

inline float warp8_reduce_sum(float v) {
    float t;
    asm volatile("shfl.down.b32 %0, %1, 4, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 2, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 1, 31;" : "=f"(t) : "f"(v)); v += t;
    return v;
}

inline float warp4_reduce_sum(float v) {
    float t;
    asm volatile("shfl.down.b32 %0, %1, 2, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 1, 31;" : "=f"(t) : "f"(v)); v += t;
    return v;
}

/* Mirror-Symmetry Half-LUT: 16 groups * 122 entries (7.69 KB SLM, stride 123 = zero bank conflicts) */
inline void build_t158_half_lut(__local float* lut, const __global float* x, int tile_base, int cols, int lid, int lsz) {
    for (int idx = lid; idx < 16 * 122; idx += lsz) {
        int g = idx / 122;
        int b = idx - g * 122;
        int cbase = tile_base + g * 5;
        int r0 = b / 3;  int t0 = (b  - r0 * 3) - 1;
        int r1 = r0 / 3; int t1 = (r0 - r1 * 3) - 1;
        int r2 = r1 / 3; int t2 = (r1 - r2 * 3) - 1;
        int r3 = r2 / 3; int t3 = (r2 - r3 * 3) - 1;
        int t4 = r3 - 1;
        float v = 0.0f;
        if (cbase + 0 < cols) v += (float)t0 * x[cbase + 0];
        if (cbase + 1 < cols) v += (float)t1 * x[cbase + 1];
        if (cbase + 2 < cols) v += (float)t2 * x[cbase + 2];
        if (cbase + 3 < cols) v += (float)t3 * x[cbase + 3];
        if (cbase + 4 < cols) v += (float)t4 * x[cbase + 4];
        lut[g * 123 + b] = v;
    }
}

/* ======================== STANDARD FUSED KERNELS ======================== */

__kernel void embed_lookup(__global const float* emb, __global float* out, int tok, int d_model) {
    int i = get_global_id(0);
    if (i < d_model) out[i] = emb[(size_t)tok * d_model + i];
}

__kernel void rmsnorm_sm35(__global const float* x, __global const float* w, __global float* o, int n, float eps) {
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float smem[16];

    float ss = 0.0f;
    for (int i = lid; i < n; i += lsz) {
        float v = x[i];
        ss = ptx_fma(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrt(v / (float)n + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv = smem[0];
    for (int i = lid; i < n; i += lsz) {
        o[i] = x[i] * inv * w[i];
    }
}

__kernel void gemv_fp32_sm35(__global const float* W, __global const float* x, __global float* y,
                             int rows, int cols, int add_res) {
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    int row = wg * (get_local_size(0) >> 5) + wid;
    if (row >= rows) return;

    const __global float* wrow = W + (size_t)row * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc = ptx_fma(wrow[c], x[c], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = add_res ? (y[row] + acc) : acc;
    }
}

/* Q4_0 Split-SoA GEMV: 8 threads per row, each thread reads 1 uint4 (32 weights) */
__kernel void gemv_q4_0_sm35(__global const uint4* qs, __global const ushort* scales,
                             __global const float* x, __global float* y,
                             int rows, int cols, int pcols, int add_res) {
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int sub_id = lid >> 3;
    int sub_lane = lid & 7;
    int rows_per_wg = get_local_size(0) >> 3;
    int row = wg * rows_per_wg + sub_id;
    if (row >= rows) return;

    int nb = pcols >> 5; /* blocks of 32 per row */
    const __global uint4* qrow = qs + (size_t)row * nb;
    const __global ushort* srow = scales + (size_t)row * nb;
    const __global float4* x4 = (const __global float4*)x;

    float acc = 0.0f;
    for (int b = sub_lane; b < nb; b += 8) {
        uint4 v = ldg_u4(qrow + b);
        float d = fp16_to_f32(srow[b]);
        float bsum = 0.0f;
        int xbase = b << 3; /* 8 float4s per 32 weights */

        uint words[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            uint w = words[k];
            float4 xv0 = ldg_f4(x4 + xbase + k * 2 + 0);
            float4 xv1 = ldg_f4(x4 + xbase + k * 2 + 1);
            bsum = ptx_fma((float)((int)((w >> 0)  & 0xF) - 8), xv0.x, bsum);
            bsum = ptx_fma((float)((int)((w >> 4)  & 0xF) - 8), xv0.y, bsum);
            bsum = ptx_fma((float)((int)((w >> 8)  & 0xF) - 8), xv0.z, bsum);
            bsum = ptx_fma((float)((int)((w >> 12) & 0xF) - 8), xv0.w, bsum);
            bsum = ptx_fma((float)((int)((w >> 16) & 0xF) - 8), xv1.x, bsum);
            bsum = ptx_fma((float)((int)((w >> 20) & 0xF) - 8), xv1.y, bsum);
            bsum = ptx_fma((float)((int)((w >> 24) & 0xF) - 8), xv1.z, bsum);
            bsum = ptx_fma((float)((int)((w >> 28) & 0xF) - 8), xv1.w, bsum);
        }
        acc = ptx_fma(bsum, d, acc);
    }
    acc = warp8_reduce_sum(acc);
    if (sub_lane == 0) {
        y[row] = add_res ? (y[row] + acc) : acc;
    }
}

/* Zero-Multiply T158-TMAC Half-LUT GEMV: 7.69 KB __local LUT, 4 threads/row via ldg_u32 (64 rows/WG) */
__kernel void gemv_t158_sm35(__global const uchar* qs, __global const ushort* scales,
                             __global const float* x, __global float* y,
                             int rows, int cols, int pcols, int add_res) {
    __local float lut[16 * 123]; /* 7,872 bytes */
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wg  = get_group_id(0);

    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int rows_per_wg = lsz >> 2;
    int row = wg * rows_per_wg + sub_id;

    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;
    float acc = 0.0f;

    for (int t = 0; t < ntiles; t++) {
        build_t158_half_lut(lut, x, t * 80, cols, lid, lsz);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (row < rows) {
            uint w = ldg_u32((const __global uint*)(qs + (size_t)row * row_qbytes + t * 16 + sub_lane * 4));
            uint b0 = w & 0xFFu;
            uint b1 = (w >> 8) & 0xFFu;
            uint b2 = (w >> 16) & 0xFFu;
            uint b3 = (w >> 24) & 0xFFu;
            int g0 = (sub_lane << 2) * 123;
            acc += (b0 <= 121u) ? lut[g0 + b0]       : -lut[g0 + (242u - b0)];
            acc += (b1 <= 121u) ? lut[g0 + 123 + b1] : -lut[g0 + 123 + (242u - b1)];
            acc += (b2 <= 121u) ? lut[g0 + 246 + b2] : -lut[g0 + 246 + (242u - b2)];
            acc += (b3 <= 121u) ? lut[g0 + 369 + b3] : -lut[g0 + 369 + (242u - b3)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < rows) {
        acc = warp4_reduce_sum(acc);
        if (sub_lane == 0) {
            float sc = fp16_to_f32(scales[row]);
            float res = acc * sc;
            y[row] = add_res ? (y[row] + res) : res;
        }
    }
}

/* ======================== BATCHED K-TOKEN GEMM (FOR SPECULATIVE VERIFY) ======================== */

#define MAX_BATCH 8

__kernel void gemm_batch_q4_0_sm35(__global const uint4* qs, __global const ushort* scales,
                                   __global const float* X, __global float* Y,
                                   int rows, int cols, int pcols, int K, int stride_x, int stride_y, int add_res) {
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int sub_id = lid >> 3;
    int sub_lane = lid & 7;
    int row = wg * (get_local_size(0) >> 3) + sub_id;
    if (row >= rows) return;

    int nb = pcols >> 5;
    const __global uint4* qrow = qs + (size_t)row * nb;
    const __global ushort* srow = scales + (size_t)row * nb;

    float acc[MAX_BATCH];
    for (int j = 0; j < K; j++) acc[j] = 0.0f;

    for (int b = sub_lane; b < nb; b += 8) {
        uint4 v = ldg_u4(qrow + b);
        float d = fp16_to_f32(srow[b]);
        uint words[4] = { v.x, v.y, v.z, v.w };
        float bsum[MAX_BATCH];
        for (int j = 0; j < K; j++) bsum[j] = 0.0f;

        int xbase = b << 5;
        for (int k = 0; k < 4; k++) {
            uint w = words[k];
            float w0 = (float)((int)((w >> 0)  & 0xF) - 8);
            float w1 = (float)((int)((w >> 4)  & 0xF) - 8);
            float w2 = (float)((int)((w >> 8)  & 0xF) - 8);
            float w3 = (float)((int)((w >> 12) & 0xF) - 8);
            float w4 = (float)((int)((w >> 16) & 0xF) - 8);
            float w5 = (float)((int)((w >> 20) & 0xF) - 8);
            float w6 = (float)((int)((w >> 24) & 0xF) - 8);
            float w7 = (float)((int)((w >> 28) & 0xF) - 8);
            int c0 = xbase + k * 8;
            for (int j = 0; j < K; j++) {
                const __global float4* x4 = (const __global float4*)(X + (size_t)j * stride_x + c0);
                float4 xv0 = ldg_f4(x4 + 0);
                float4 xv1 = ldg_f4(x4 + 1);
                bsum[j] = ptx_fma(w0, xv0.x, bsum[j]);
                bsum[j] = ptx_fma(w1, xv0.y, bsum[j]);
                bsum[j] = ptx_fma(w2, xv0.z, bsum[j]);
                bsum[j] = ptx_fma(w3, xv0.w, bsum[j]);
                bsum[j] = ptx_fma(w4, xv1.x, bsum[j]);
                bsum[j] = ptx_fma(w5, xv1.y, bsum[j]);
                bsum[j] = ptx_fma(w6, xv1.z, bsum[j]);
                bsum[j] = ptx_fma(w7, xv1.w, bsum[j]);
            }
        }
        for (int j = 0; j < K; j++) acc[j] = ptx_fma(bsum[j], d, acc[j]);
    }
    for (int j = 0; j < K; j++) {
        float r = warp8_reduce_sum(acc[j]);
        if (sub_lane == 0) {
            int out_idx = j * stride_y + row;
            Y[out_idx] = add_res ? (Y[out_idx] + r) : r;
        }
    }
}

__kernel void gemm_batch_t158_sm35(__global const uchar* qs, __global const ushort* scales,
                                   __global const float* X, __global float* Y,
                                   int rows, int cols, int pcols, int K, int stride_x, int stride_y, int add_res) {
    /* 16 threads per row, loads each T158 weight byte ONCE for all K tokens */
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int sub_id = lid >> 4;
    int sub_lane = lid & 15;
    int row = wg * (get_local_size(0) >> 4) + sub_id;
    if (row >= rows) return;

    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;
    float acc[MAX_BATCH];
    for (int j = 0; j < K; j++) acc[j] = 0.0f;

    for (int t = 0; t < ntiles; t++) {
        uchar b = qs[(size_t)row * row_qbytes + t * 16 + sub_lane];
        int r0 = b / 3;  int t0 = (b  - r0 * 3) - 1;
        int r1 = r0 / 3; int t1 = (r0 - r1 * 3) - 1;
        int r2 = r1 / 3; int t2 = (r1 - r2 * 3) - 1;
        int r3 = r2 / 3; int t3 = (r2 - r3 * 3) - 1;
        int t4 = r3 - 1;
        float w0 = (float)t0, w1 = (float)t1, w2 = (float)t2, w3 = (float)t3, w4 = (float)t4;
        int cbase = t * 80 + sub_lane * 5;
        for (int j = 0; j < K; j++) {
            const __global float* xj = X + (size_t)j * stride_x + cbase;
            acc[j] = ptx_fma(w0, xj[0], acc[j]);
            acc[j] = ptx_fma(w1, xj[1], acc[j]);
            acc[j] = ptx_fma(w2, xj[2], acc[j]);
            acc[j] = ptx_fma(w3, xj[3], acc[j]);
            acc[j] = ptx_fma(w4, xj[4], acc[j]);
        }
    }
    float sc = fp16_to_f32(scales[row]);
    for (int j = 0; j < K; j++) {
        float r = warp16_reduce_sum(acc[j]) * sc;
        if (sub_lane == 0) {
            int out_idx = j * stride_y + row;
            Y[out_idx] = add_res ? (Y[out_idx] + r) : r;
        }
    }
}

__kernel void gemm_batch_fp32_sm35(__global const float* W, __global const float* X, __global float* Y,
                                   int rows, int cols, int K, int stride_x, int stride_y, int add_res) {
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    int row = wg * (get_local_size(0) >> 5) + wid;
    if (row >= rows) return;

    const __global float* wrow = W + (size_t)row * cols;
    float acc[MAX_BATCH];
    for (int j = 0; j < K; j++) acc[j] = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        float w = wrow[c];
        for (int j = 0; j < K; j++) acc[j] = ptx_fma(w, X[(size_t)j * stride_x + c], acc[j]);
    }
    for (int j = 0; j < K; j++) {
        float r = warp_reduce_sum(acc[j]);
        if (lane == 0) {
            int out_idx = j * stride_y + row;
            Y[out_idx] = add_res ? (Y[out_idx] + r) : r;
        }
    }
}

/* ======================== FUSED ROPE + KV + GQA ATTENTION ======================== */

__kernel void rope_kv_write_sm35(__global float* q, __global float* k, __global const float* v,
                                 __global float* k_cache, __global float* v_cache,
                                 __global const float* rope_cos, __global const float* rope_sin,
                                 int pos, int n_heads, int n_kv_heads, int head_dim, int layer_kv_off) {
    int tid = get_global_id(0);
    int half_hd = head_dim >> 1;
    int total_q = n_heads * half_hd;
    int total_kv = n_kv_heads * half_hd;
    int kv_dim = n_kv_heads * head_dim;

    if (tid < total_q) {
        int h = tid / half_hd;
        int i = tid - h * half_hd;
        float c = rope_cos[pos * half_hd + i];
        float s = rope_sin[pos * half_hd + i];
        int idx = h * head_dim + i;
        float q0 = q[idx];
        float q1 = q[idx + half_hd];
        q[idx]           = q0 * c - q1 * s;
        q[idx + half_hd] = q0 * s + q1 * c;
    }
    if (tid < total_kv) {
        int h = tid / half_hd;
        int i = tid - h * half_hd;
        float c = rope_cos[pos * half_hd + i];
        float s = rope_sin[pos * half_hd + i];
        int idx = h * head_dim + i;
        float k0 = k[idx];
        float k1 = k[idx + half_hd];
        float rk0 = k0 * c - k1 * s;
        float rk1 = k0 * s + k1 * c;
        k[idx]           = rk0;
        k[idx + half_hd] = rk1;
        int dst = layer_kv_off + pos * kv_dim + idx;
        k_cache[dst]           = rk0;
        k_cache[dst + half_hd] = rk1;
        v_cache[dst]           = v[idx];
        v_cache[dst + half_hd] = v[idx + half_hd];
    }
}

/* One workgroup (32 lanes = 1 warp) per attention head! Supports head_dim <= 64 cleanly */
__kernel void gqa_attn_sm35(__global const float* q, __global const float* k_cache, __global const float* v_cache,
                            __global float* out, int pos, int n_heads, int n_kv_heads, int head_dim,
                            int layer_kv_off, __global float* att_scratch, int max_seq) {
    int h = get_group_id(0);
    int lane = get_local_id(0);
    if (h >= n_heads) return;

    int kv_mul = n_heads / n_kv_heads;
    int kvh = h / kv_mul;
    int kv_dim = n_kv_heads * head_dim;
    float inv_sqrt = rsqrt((float)head_dim);
    const __global float* qh = q + h * head_dim;
    __global float* ah = att_scratch + h * max_seq;

    float q0 = (lane < head_dim) ? qh[lane] : 0.0f;
    float q1 = (lane + 32 < head_dim) ? qh[lane + 32] : 0.0f;

    float max_s = -1e30f;
    for (int t = 0; t <= pos; t++) {
        const __global float* kh = k_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        float dot = 0.0f;
        if (lane < head_dim)      dot = ptx_fma(q0, kh[lane], dot);
        if (lane + 32 < head_dim) dot = ptx_fma(q1, kh[lane + 32], dot);
        dot = warp_reduce_sum(dot) * inv_sqrt;
        float bcast;
        asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast) : "f"(dot));
        dot = bcast;
        if (lane == 0) ah[t] = dot;
        if (dot > max_s) max_s = dot;
    }
    mem_fence(CLK_GLOBAL_MEM_FENCE);

    float sum_e = 0.0f;
    for (int t = lane; t <= pos; t += 32) {
        float e = exp(ah[t] - max_s);
        ah[t] = e;
        sum_e += e;
    }
    sum_e = warp_reduce_sum(sum_e);
    float bcast_se;
    asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast_se) : "f"(sum_e));
    float inv_se = 1.0f / bcast_se;
    mem_fence(CLK_GLOBAL_MEM_FENCE);

    float o0 = 0.0f, o1 = 0.0f;
    for (int t = 0; t <= pos; t++) {
        float a = ah[t] * inv_se;
        const __global float* vh = v_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        if (lane < head_dim)      o0 = ptx_fma(a, vh[lane], o0);
        if (lane + 32 < head_dim) o1 = ptx_fma(a, vh[lane + 32], o1);
    }
    __global float* oh = out + h * head_dim;
    if (lane < head_dim)      oh[lane]      = o0;
    if (lane + 32 < head_dim) oh[lane + 32] = o1;
}

__kernel void swiglu_sm35(__global float* gate, __global const float* up, int n) {
    int i = get_global_id(0);
    if (i < n) {
        float g = gate[i];
        float r = fmax(g, 0.0f);
        gate[i] = (r * r) * up[i];
    }
}

__kernel void rmsnorm_batch_sm35(__global const float* x, __global const float* w, __global float* o,
                                  int n, int stride, float eps) {
    int j = get_group_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float smem[16];
    const __global float* xj = x + (size_t)j * stride;
    __global float* oj = o + (size_t)j * stride;

    float ss = 0.0f;
    for (int i = lid; i < n; i += lsz) {
        float v = xj[i];
        ss = ptx_fma(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrt(v / (float)n + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = smem[0];
    for (int i = lid; i < n; i += lsz) oj[i] = xj[i] * inv * w[i];
}

__kernel void swiglu_batch_sm35(__global float* gate, __global const float* up, int n, int stride, int K) {
    int i = get_global_id(0);
    if (i < n) {
        for (int j = 0; j < K; j++) {
            int idx = j * stride + i;
            float g = gate[idx];
            float r = fmax(g, 0.0f);
            gate[idx] = (r * r) * up[idx];
        }
    }
}

__kernel void embed_batch_sm35(__global const float* emb, __global float* out,
                               __global const int* tokens, int d_model, int K) {
    int tid = get_global_id(0);
    int total = K * d_model;
    if (tid < total) {
        int j = tid / d_model;
        int i = tid - j * d_model;
        int tok = tokens[j];
        out[tid] = emb[(size_t)tok * d_model + i];
    }
}

__kernel void rope_kv_batch_sm35(__global float* q_batch, __global float* k_batch, __global const float* v_batch,
                                 __global float* k_cache, __global float* v_cache,
                                 __global const float* rope_cos, __global const float* rope_sin,
                                 int start_pos, int K, int n_heads, int n_kv_heads, int head_dim, int layer_kv_off) {
    int j = get_group_id(0);
    int tid = get_local_id(0);
    int lsz = get_local_size(0);
    if (j >= K) return;
    int pos = start_pos + j;
    int half_hd = head_dim >> 1;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int total_q = n_heads * half_hd;
    int total_kv = n_kv_heads * half_hd;

    __global float* q = q_batch + (size_t)j * q_dim;
    __global float* k = k_batch + (size_t)j * kv_dim;
    const __global float* v = v_batch + (size_t)j * kv_dim;

    for (int p = tid; p < total_q; p += lsz) {
        int h = p / half_hd;
        int i = p - h * half_hd;
        float c = rope_cos[pos * half_hd + i];
        float s = rope_sin[pos * half_hd + i];
        int idx = h * head_dim + i;
        float q0 = q[idx], q1 = q[idx + half_hd];
        q[idx]           = q0 * c - q1 * s;
        q[idx + half_hd] = q0 * s + q1 * c;
    }
    for (int p = tid; p < total_kv; p += lsz) {
        int h = p / half_hd;
        int i = p - h * half_hd;
        float c = rope_cos[pos * half_hd + i];
        float s = rope_sin[pos * half_hd + i];
        int idx = h * head_dim + i;
        float k0 = k[idx], k1 = k[idx + half_hd];
        float rk0 = k0 * c - k1 * s;
        float rk1 = k0 * s + k1 * c;
        int dst = layer_kv_off + pos * kv_dim + idx;
        k_cache[dst]           = rk0;
        k_cache[dst + half_hd] = rk1;
        v_cache[dst]           = v[idx];
        v_cache[dst + half_hd] = v[idx + half_hd];
    }
}

__kernel void gqa_attn_batch_sm35(__global const float* q_batch, __global const float* k_cache, __global const float* v_cache,
                                  __global float* out_batch, int start_pos, int K, int n_heads, int n_kv_heads, int head_dim,
                                  int layer_kv_off, __global float* att_scratch, int max_seq) {
    int wg = get_group_id(0);
    int j = wg / n_heads;
    int h = wg - j * n_heads;
    int lane = get_local_id(0);
    if (j >= K) return;

    int pos = start_pos + j;
    int kv_mul = n_heads / n_kv_heads;
    int kvh = h / kv_mul;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    float inv_sqrt = rsqrt((float)head_dim);

    const __global float* qh = q_batch + (size_t)j * q_dim + h * head_dim;
    __global float* ah = att_scratch + ((size_t)j * n_heads + h) * max_seq;

    float q0 = (lane < head_dim) ? qh[lane] : 0.0f;
    float q1 = (lane + 32 < head_dim) ? qh[lane + 32] : 0.0f;

    float max_s = -1e30f;
    for (int t = 0; t <= pos; t++) {
        const __global float* kh = k_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        float dot = 0.0f;
        if (lane < head_dim)      dot = ptx_fma(q0, kh[lane], dot);
        if (lane + 32 < head_dim) dot = ptx_fma(q1, kh[lane + 32], dot);
        dot = warp_reduce_sum(dot) * inv_sqrt;
        float bcast;
        asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast) : "f"(dot));
        dot = bcast;
        if (lane == 0) ah[t] = dot;
        if (dot > max_s) max_s = dot;
    }
    mem_fence(CLK_GLOBAL_MEM_FENCE);

    float sum_e = 0.0f;
    for (int t = lane; t <= pos; t += 32) {
        float e = exp(ah[t] - max_s);
        ah[t] = e;
        sum_e += e;
    }
    sum_e = warp_reduce_sum(sum_e);
    float bcast_se;
    asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast_se) : "f"(sum_e));
    float inv_se = 1.0f / bcast_se;
    mem_fence(CLK_GLOBAL_MEM_FENCE);

    float o0 = 0.0f, o1 = 0.0f;
    for (int t = 0; t <= pos; t++) {
        float a = ah[t] * inv_se;
        const __global float* vh = v_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        if (lane < head_dim)      o0 = ptx_fma(a, vh[lane], o0);
        if (lane + 32 < head_dim) o1 = ptx_fma(a, vh[lane + 32], o1);
    }
    __global float* oh = out_batch + (size_t)j * q_dim + h * head_dim;
    if (lane < head_dim)      oh[lane]      = o0;
    if (lane + 32 < head_dim) oh[lane + 32] = o1;
}

__kernel void argmax_sm35(__global const float* logits, __global int* out_tok, int vocab_size) {
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float sval[16];
    __local int   sidx[16];

    float bv = -1e30f;
    int   bi = 0;
    for (int i = lid; i < vocab_size; i += lsz) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov; int oi;
        asm volatile("shfl.down.b32 %0, %1, %2, 31;" : "=f"(ov) : "f"(bv), "r"(off));
        asm volatile("shfl.down.b32 %0, %1, %2, 31;" : "=r"(oi) : "r"(bi), "r"(off));
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sval[wid] = bv; sidx[wid] = bi; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? sval[lane] : -1e30f;
        int   i = (lane < (lsz >> 5)) ? sidx[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov; int oi;
            asm volatile("shfl.down.b32 %0, %1, %2, 31;" : "=f"(ov) : "f"(v), "r"(off));
            asm volatile("shfl.down.b32 %0, %1, %2, 31;" : "=r"(oi) : "r"(i), "r"(off));
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) out_tok[0] = i;
    }
}

/* ======================== PERSISTENT 2-SMX MEGAKERNEL ======================== */
/*
 * Executed with EXACTLY global_size=1024, local_size=512 (2 workgroups = 1 per SMX on GK208).
 * Layer offset table layout: 16 ints per layer:
 *   [0..1]   rms_att_off, rms_ffn_off (in floats inside norms buffer)
 *   [2..8]   q_off for wq, wk, wv, wo, w1, w3, w2 (in bytes inside all_qs, or float elements for FP32)
 *   [9..15]  s_off for wq, wk, wv, wo, w1, w3, w2 (in uint16 elements inside all_scales)
 */

inline void global_sync(__global volatile int* bar_cnt, __global volatile int* bar_gen, int lid, int* local_gen) {
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    if (lid == 0) {
        mem_fence(CLK_GLOBAL_MEM_FENCE);
        int next_g = *local_gen + 1;
        int old = atom_inc((__global int*)bar_cnt);
        if (old == 1) {
            atom_xchg((__global int*)bar_cnt, 0);
            mem_fence(CLK_GLOBAL_MEM_FENCE);
            atom_xchg((__global int*)bar_gen, next_g);
        } else {
            while (atom_add((__global int*)bar_gen, 0) < next_g) { }
        }
        *local_gen = next_g;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}

inline void mega_rmsnorm(__local float* smem, __global const float* x, __global const float* w,
                         __global float* o, int n, float eps, int lid) {
    int wid = lid >> 5;
    int lane = lid & 31;
    float ss = 0.0f;
    for (int i = lid; i < n; i += 512) {
        float v = x[i];
        ss = ptx_fma(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < 16) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrt(v / (float)n + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = smem[0];
    for (int i = lid; i < n; i += 512) o[i] = x[i] * inv * w[i];
}

inline void mega_gemv_t158(__local float* lut, __global const uchar* qs, __global const ushort* scales,
                           __global const float* x, __global float* y,
                           int rows, int cols, int pcols, int add_res, int wg, int lid) {
    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;
    int rows_per_step = 256; /* 2 WGs * 128 rows/WG (512/4 = 128) */

    for (int rbase = 0; rbase < rows; rbase += rows_per_step) {
        int row = rbase + wg * 128 + sub_id;
        float acc = 0.0f;
        for (int t = 0; t < ntiles; t++) {
            build_t158_half_lut(lut, x, t * 80, cols, lid, 512);
            barrier(CLK_LOCAL_MEM_FENCE);
            if (row < rows) {
                uint w = ldg_u32((const __global uint*)(qs + (size_t)row * row_qbytes + t * 16 + sub_lane * 4));
                uint b0 = w & 0xFFu;
                uint b1 = (w >> 8) & 0xFFu;
                uint b2 = (w >> 16) & 0xFFu;
                uint b3 = (w >> 24) & 0xFFu;
                int g0 = (sub_lane << 2) * 123;
                acc += (b0 <= 121u) ? lut[g0 + b0]       : -lut[g0 + (242u - b0)];
                acc += (b1 <= 121u) ? lut[g0 + 123 + b1] : -lut[g0 + 123 + (242u - b1)];
                acc += (b2 <= 121u) ? lut[g0 + 246 + b2] : -lut[g0 + 246 + (242u - b2)];
                acc += (b3 <= 121u) ? lut[g0 + 369 + b3] : -lut[g0 + 369 + (242u - b3)];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (row < rows) {
            acc = warp4_reduce_sum(acc);
            if (sub_lane == 0) {
                float res = acc * fp16_to_f32(scales[row]);
                y[row] = add_res ? (y[row] + res) : res;
            }
        }
    }
}

inline void mega_gemv_q4(__global const uint4* qs, __global const ushort* scales,
                         __global const float* x, __global float* y,
                         int rows, int pcols, int add_res, int gid) {
    int sub_id = gid >> 3;
    int sub_lane = gid & 7;
    int nb = pcols >> 5;
    int total_rows_step = 128; /* 1024 / 8 */
    const __global float4* x4 = (const __global float4*)x;

    for (int row = sub_id; row < rows; row += total_rows_step) {
        const __global uint4* qrow = qs + (size_t)row * nb;
        const __global ushort* srow = scales + (size_t)row * nb;
        float acc = 0.0f;
        for (int b = sub_lane; b < nb; b += 8) {
            uint4 v = ldg_u4(qrow + b);
            float d = fp16_to_f32(srow[b]);
            float bsum = 0.0f;
            int xbase = b << 3;
            uint words[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                uint w = words[k];
                float4 xv0 = x4[xbase + k * 2 + 0];
                float4 xv1 = x4[xbase + k * 2 + 1];
                bsum = ptx_fma((float)((int)((w >> 0)  & 0xF) - 8), xv0.x, bsum);
                bsum = ptx_fma((float)((int)((w >> 4)  & 0xF) - 8), xv0.y, bsum);
                bsum = ptx_fma((float)((int)((w >> 8)  & 0xF) - 8), xv0.z, bsum);
                bsum = ptx_fma((float)((int)((w >> 12) & 0xF) - 8), xv0.w, bsum);
                bsum = ptx_fma((float)((int)((w >> 16) & 0xF) - 8), xv1.x, bsum);
                bsum = ptx_fma((float)((int)((w >> 20) & 0xF) - 8), xv1.y, bsum);
                bsum = ptx_fma((float)((int)((w >> 24) & 0xF) - 8), xv1.z, bsum);
                bsum = ptx_fma((float)((int)((w >> 28) & 0xF) - 8), xv1.w, bsum);
            }
            acc = ptx_fma(bsum, d, acc);
        }
        acc = warp8_reduce_sum(acc);
        if (sub_lane == 0) y[row] = add_res ? (y[row] + acc) : acc;
    }
}

inline void mega_gemv_fp32(__global const float* W, __global const float* x, __global float* y,
                           int rows, int cols, int add_res, int gid) {
    int wid = gid >> 5;
    int lane = gid & 31;
    for (int row = wid; row < rows; row += 32) {
        const __global float* wrow = W + (size_t)row * cols;
        float acc = 0.0f;
        for (int c = lane; c < cols; c += 32) acc = ptx_fma(wrow[c], x[c], acc);
        acc = warp_reduce_sum(acc);
        if (lane == 0) y[row] = add_res ? (y[row] + acc) : acc;
    }
}

__kernel void gk208_megakernel(
    __global const float*  token_emb,
    __global const float*  all_norms,
    __global const uchar*  all_qs,
    __global const ushort* all_scales,
    __global const int*    layer_meta, /* 16 ints per layer */
    __global const float*  rope_cos,
    __global const float*  rope_sin,
    __global float*        act_x,
    __global float*        act_xb,
    __global float*        act_xb2,
    __global float*        act_hb,
    __global float*        act_hb2,
    __global float*        act_q,
    __global float*        act_k,
    __global float*        act_v,
    __global float*        att_scratch,
    __global float*        k_cache,
    __global float*        v_cache,
    __global float*        logits,
    __global volatile int* bar_cnt,
    __global volatile int* bar_gen,
    __global int*          out_tok,
    int token, int pos, int quant_type,
    int vocab_size, int d_model, int n_layers, int n_heads, int n_kv_heads, int head_dim, int d_ff, int max_seq,
    float rms_eps, int lm_qoff_bytes, int lm_soff, int rms_final_off)
{
    __local float smem[16 * 123]; /* 7.69 KB shared memory (also holds rmsnorm 16 floats) */
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int gid = get_global_id(0);
    int local_gen = atom_add((__global int*)bar_gen, 0);

    int q_dim  = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int kv_mul = n_heads / n_kv_heads;
    int half_hd = head_dim >> 1;

    int p_d  = (quant_type == 2) ? (((d_model + 79) / 80) * 80) : ((d_model + 31) & ~31);
    int p_q  = (quant_type == 2) ? (((q_dim + 79) / 80) * 80)   : ((q_dim + 31) & ~31);
    int p_ff = (quant_type == 2) ? (((d_ff + 79) / 80) * 80)    : ((d_ff + 31) & ~31);

    /* 1. Embedding lookup */
    for (int i = gid; i < d_model; i += 1024) {
        act_x[i] = token_emb[(size_t)token * d_model + i];
    }
    global_sync(bar_cnt, bar_gen, lid, &local_gen);

    float inv_sqrt_hd = rsqrt((float)head_dim);

    for (int l = 0; l < n_layers; l++) {
        __global const int* M = layer_meta + l * 16;

        /* RMSNorm att */
        if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + M[0], act_xb, d_model, rms_eps, lid);
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        /* Q, K, V */
        if (quant_type == 2) {
            mega_gemv_t158(smem, all_qs + M[2], all_scales + M[9],  act_xb, act_q, q_dim,  d_model, p_d, 0, wg, lid);
            mega_gemv_t158(smem, all_qs + M[3], all_scales + M[10], act_xb, act_k, kv_dim, d_model, p_d, 0, wg, lid);
            mega_gemv_t158(smem, all_qs + M[4], all_scales + M[11], act_xb, act_v, kv_dim, d_model, p_d, 0, wg, lid);
        } else if (quant_type == 1) {
            mega_gemv_q4((const __global uint4*)(all_qs + M[2]), all_scales + M[9],  act_xb, act_q, q_dim,  p_d, 0, gid);
            mega_gemv_q4((const __global uint4*)(all_qs + M[3]), all_scales + M[10], act_xb, act_k, kv_dim, p_d, 0, gid);
            mega_gemv_q4((const __global uint4*)(all_qs + M[4]), all_scales + M[11], act_xb, act_v, kv_dim, p_d, 0, gid);
        } else {
            mega_gemv_fp32((const __global float*)(all_qs + M[2]), act_xb, act_q, q_dim,  d_model, 0, gid);
            mega_gemv_fp32((const __global float*)(all_qs + M[3]), act_xb, act_k, kv_dim, d_model, 0, gid);
            mega_gemv_fp32((const __global float*)(all_qs + M[4]), act_xb, act_v, kv_dim, d_model, 0, gid);
        }
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        /* RoPE + KV Cache write */
        int layer_kv_off = l * max_seq * kv_dim;
        if (gid < n_heads * half_hd) {
            int h = gid / half_hd;
            int i = gid - h * half_hd;
            float c = rope_cos[pos * half_hd + i];
            float s = rope_sin[pos * half_hd + i];
            int idx = h * head_dim + i;
            float q0 = act_q[idx], q1 = act_q[idx + half_hd];
            act_q[idx]           = q0 * c - q1 * s;
            act_q[idx + half_hd] = q0 * s + q1 * c;
        }
        if (gid < n_kv_heads * half_hd) {
            int h = gid / half_hd;
            int i = gid - h * half_hd;
            float c = rope_cos[pos * half_hd + i];
            float s = rope_sin[pos * half_hd + i];
            int idx = h * head_dim + i;
            float k0 = act_k[idx], k1 = act_k[idx + half_hd];
            float rk0 = k0 * c - k1 * s;
            float rk1 = k0 * s + k1 * c;
            int dst = layer_kv_off + pos * kv_dim + idx;
            k_cache[dst]           = rk0;
            k_cache[dst + half_hd] = rk1;
            v_cache[dst]           = act_v[idx];
            v_cache[dst + half_hd] = act_v[idx + half_hd];
        }
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        /* Multi-head GQA attention (1 warp per head across 32 warps total) */
        int warp_id = gid >> 5;
        int lane = gid & 31;
        if (warp_id < n_heads) {
            int h = warp_id;
            int kvh = h / kv_mul;
            const __global float* qh = act_q + h * head_dim;
            __global float* ah = att_scratch + h * max_seq;
            float q0 = (lane < head_dim) ? qh[lane] : 0.0f;
            float q1 = (lane + 32 < head_dim) ? qh[lane + 32] : 0.0f;
            float max_s = -1e30f;
            for (int t = 0; t <= pos; t++) {
                const __global float* kh = k_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
                float dot = 0.0f;
                if (lane < head_dim)      dot = ptx_fma(q0, kh[lane], dot);
                if (lane + 32 < head_dim) dot = ptx_fma(q1, kh[lane + 32], dot);
                dot = warp_reduce_sum(dot) * inv_sqrt_hd;
                float bcast;
                asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast) : "f"(dot));
                dot = bcast;
                if (lane == 0) ah[t] = dot;
                if (dot > max_s) max_s = dot;
            }
            mem_fence(CLK_GLOBAL_MEM_FENCE);
            float sum_e = 0.0f;
            for (int t = lane; t <= pos; t += 32) {
                float e = exp(ah[t] - max_s);
                ah[t] = e;
                sum_e += e;
            }
            sum_e = warp_reduce_sum(sum_e);
            float bcast_se;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast_se) : "f"(sum_e));
            float inv_se = 1.0f / bcast_se;
            mem_fence(CLK_GLOBAL_MEM_FENCE);
            float o0 = 0.0f, o1 = 0.0f;
            for (int t = 0; t <= pos; t++) {
                float a = ah[t] * inv_se;
                const __global float* vh = v_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
                if (lane < head_dim)      o0 = ptx_fma(a, vh[lane], o0);
                if (lane + 32 < head_dim) o1 = ptx_fma(a, vh[lane + 32], o1);
            }
            __global float* oh = act_xb2 + h * head_dim;
            if (lane < head_dim)      oh[lane]      = o0;
            if (lane + 32 < head_dim) oh[lane + 32] = o1;
        }
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        /* O-proj + residual */
        if (quant_type == 2) {
            mega_gemv_t158(smem, all_qs + M[5], all_scales + M[12], act_xb2, act_x, d_model, q_dim, p_q, 1, wg, lid);
        } else if (quant_type == 1) {
            mega_gemv_q4((const __global uint4*)(all_qs + M[5]), all_scales + M[12], act_xb2, act_x, d_model, p_q, 1, gid);
        } else {
            mega_gemv_fp32((const __global float*)(all_qs + M[5]), act_xb2, act_x, d_model, q_dim, 1, gid);
        }
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        /* RMSNorm FFN */
        if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + M[1], act_xb, d_model, rms_eps, lid);
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        /* W1, W3 */
        if (quant_type == 2) {
            mega_gemv_t158(smem, all_qs + M[6], all_scales + M[13], act_xb, act_hb,  d_ff, d_model, p_d, 0, wg, lid);
            mega_gemv_t158(smem, all_qs + M[7], all_scales + M[14], act_xb, act_hb2, d_ff, d_model, p_d, 0, wg, lid);
        } else if (quant_type == 1) {
            mega_gemv_q4((const __global uint4*)(all_qs + M[6]), all_scales + M[13], act_xb, act_hb,  d_ff, p_d, 0, gid);
            mega_gemv_q4((const __global uint4*)(all_qs + M[7]), all_scales + M[14], act_xb, act_hb2, d_ff, p_d, 0, gid);
        } else {
            mega_gemv_fp32((const __global float*)(all_qs + M[6]), act_xb, act_hb,  d_ff, d_model, 0, gid);
            mega_gemv_fp32((const __global float*)(all_qs + M[7]), act_xb, act_hb2, d_ff, d_model, 0, gid);
        }
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        /* ReLU^2-GLU */
        for (int i = gid; i < d_ff; i += 1024) {
            float g = act_hb[i];
            float r = fmax(g, 0.0f);
            act_hb[i] = (r * r) * act_hb2[i];
        }
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        /* W2 + residual */
        if (quant_type == 2) {
            mega_gemv_t158(smem, all_qs + M[8], all_scales + M[15], act_hb, act_x, d_model, d_ff, p_ff, 1, wg, lid);
        } else if (quant_type == 1) {
            mega_gemv_q4((const __global uint4*)(all_qs + M[8]), all_scales + M[15], act_hb, act_x, d_model, p_ff, 1, gid);
        } else {
            mega_gemv_fp32((const __global float*)(all_qs + M[8]), act_hb, act_x, d_model, d_ff, 1, gid);
        }
        global_sync(bar_cnt, bar_gen, lid, &local_gen);
    }

    /* Final RMSNorm */
    if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + rms_final_off, act_xb, d_model, rms_eps, lid);
    global_sync(bar_cnt, bar_gen, lid, &local_gen);

    /* LM Head */
    if (quant_type == 2) {
        mega_gemv_t158(smem, all_qs + lm_qoff_bytes, all_scales + lm_soff, act_xb, logits, vocab_size, d_model, p_d, 0, wg, lid);
    } else if (quant_type == 1) {
        mega_gemv_q4((const __global uint4*)(all_qs + lm_qoff_bytes), all_scales + lm_soff, act_xb, logits, vocab_size, p_d, 0, gid);
    } else {
        mega_gemv_fp32((const __global float*)(all_qs + lm_qoff_bytes), act_xb, logits, vocab_size, d_model, 0, gid);
    }
    global_sync(bar_cnt, bar_gen, lid, &local_gen);

    /* Argmax on WG 0 */
    if (wg == 0) {
        int wid = lid >> 5;
        int lane = lid & 31;
        __local float* sval = smem;
        __local int*   sidx = (__local int*)(smem + 16);
        float bv = -1e30f; int bi = 0;
        for (int i = lid; i < vocab_size; i += 512) {
            float v = logits[i];
            if (v > bv) { bv = v; bi = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov; int oi;
            asm volatile("shfl.down.b32 %0, %1, %2, 31;" : "=f"(ov) : "f"(bv), "r"(off));
            asm volatile("shfl.down.b32 %0, %1, %2, 31;" : "=r"(oi) : "r"(bi), "r"(off));
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sval[wid] = bv; sidx[wid] = bi; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (wid == 0) {
            float v = (lane < 16) ? sval[lane] : -1e30f;
            int   i = (lane < 16) ? sidx[lane] : 0;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov; int oi;
                asm volatile("shfl.down.b32 %0, %1, %2, 31;" : "=f"(ov) : "f"(v), "r"(off));
                asm volatile("shfl.down.b32 %0, %1, %2, 31;" : "=r"(oi) : "r"(i), "r"(off));
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0) out_tok[0] = i;
        }
    }
}
