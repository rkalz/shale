/*
 * hd4000_infer.cl — Intel HD Graphics 4000 (Ivy Bridge GT2, 16 EUs, 64KB SLM) Inference Kernels
 * Standard OpenCL 1.2 (no PTX), 15.2 KB SLM T158-TMAC LUT, vectorized Q4_0, zero-copy friendly.
 */

inline float fp16_to_f32(ushort h) {
    uint sign = ((uint)(h & 0x8000u)) << 16;
    uint exp  = (h >> 10) & 0x1Fu;
    uint mant = h & 0x3FFu;
    uint res;
    if (exp == 0u) {
        if (mant == 0u) {
            res = sign;
        } else {
            exp = 1u;
            while ((mant & 0x400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            res = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        res = sign | 0x7F800000u | (mant << 13);
    } else {
        res = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(res);
}

inline void build_t158_half_lut(__local float* lut, const __global float* x, int tile_base, int cols, int lid, int lsz) {
    /* Mirror-symmetry Half-LUT: 16 groups * 122 entries = 1952 entries (7.69 KB SLM, stride 123) */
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

__kernel void embed_lookup(__global const float* emb, __global float* out, int tok, int d_model) {
    int i = get_global_id(0);
    if (i < d_model) out[i] = emb[(size_t)tok * d_model + i];
}

__kernel void rmsnorm_hd4000(__global const float* x, __global const float* w, __global float* o, int n, float eps) {
    __local float sdata[128];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    float ss = 0.0f;
    for (int i = lid; i < n; i += lsz) {
        float v = x[i];
        ss = mad(v, v, ss);
    }
    sdata[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = native_rsqrt(sdata[0] / (float)n + eps);
    for (int i = lid; i < n; i += lsz) {
        o[i] = x[i] * inv * w[i];
    }
}

__kernel void gemv_fp32_hd4000(__global const float* W, __global const float* x, __global float* y,
                               int rows, int cols, int add_res) {
    /* 16 threads per row, 128 threads/WG = 8 rows/WG */
    __local float sdata[128];
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int sub_id = lid >> 4;
    int sub_lane = lid & 15;
    int row = wg * (get_local_size(0) >> 4) + sub_id;

    float acc = 0.0f;
    if (row < rows) {
        const __global float* wrow = W + (size_t)row * cols;
        for (int c = sub_lane; c < cols; c += 16) {
            acc = mad(wrow[c], x[c], acc);
        }
    }
    sdata[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane < 8) sdata[lid] += sdata[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane < 4) sdata[lid] += sdata[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) {
        float sum = sdata[lid] + sdata[lid + 1];
        y[row] = add_res ? (y[row] + sum) : sum;
    }
}

__kernel void gemv_q4_0_hd4000(__global const uint4* qs, __global const ushort* scales,
                               __global const float* x, __global float* y,
                               int rows, int cols, int pcols, int add_res) {
    /* 8 threads per row, 128 threads/WG = 16 rows/WG */
    __local float sdata[128];
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int sub_id = lid >> 3;
    int sub_lane = lid & 7;
    int row = wg * (get_local_size(0) >> 3) + sub_id;

    int nb = pcols >> 5;
    float acc = 0.0f;
    if (row < rows) {
        const __global uint4* qrow = qs + (size_t)row * nb;
        const __global ushort* srow = scales + (size_t)row * nb;
        const __global float4* x4 = (const __global float4*)x;
        for (int b = sub_lane; b < nb; b += 8) {
            uint4 v = qrow[b];
            float d = fp16_to_f32(srow[b]);
            float bsum = 0.0f;
            int xbase = b << 3;
            uint words[4] = { v.x, v.y, v.z, v.w };
            for (int k = 0; k < 4; k++) {
                uint w = words[k];
                float4 xv0 = x4[xbase + k * 2 + 0];
                float4 xv1 = x4[xbase + k * 2 + 1];
                bsum = mad((float)((int)((w >> 0)  & 0xF) - 8), xv0.x, bsum);
                bsum = mad((float)((int)((w >> 4)  & 0xF) - 8), xv0.y, bsum);
                bsum = mad((float)((int)((w >> 8)  & 0xF) - 8), xv0.z, bsum);
                bsum = mad((float)((int)((w >> 12) & 0xF) - 8), xv0.w, bsum);
                bsum = mad((float)((int)((w >> 16) & 0xF) - 8), xv1.x, bsum);
                bsum = mad((float)((int)((w >> 20) & 0xF) - 8), xv1.y, bsum);
                bsum = mad((float)((int)((w >> 24) & 0xF) - 8), xv1.z, bsum);
                bsum = mad((float)((int)((w >> 28) & 0xF) - 8), xv1.w, bsum);
            }
            acc = mad(bsum, d, acc);
        }
    }
    sdata[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 4) sdata[lid] += sdata[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) {
        float sum = sdata[lid] + sdata[lid + 1];
        y[row] = add_res ? (y[row] + sum) : sum;
    }
}

/* Zero-Multiply T158-TMAC Half-LUT GEMV using 7.69 KB SLM! 16 threads/row, 128 threads/WG = 8 rows/WG */
__kernel void gemv_t158_hd4000(__global const uchar* qs, __global const ushort* scales,
                               __global const float* x, __global float* y,
                               int rows, int cols, int pcols, int add_res) {
    __local float lut[16 * 123]; /* 7,872 bytes */
    __local float sdata[128];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wg  = get_group_id(0);
    int sub_id = lid >> 4;
    int sub_lane = lid & 15;
    int row = wg * (lsz >> 4) + sub_id;

    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;
    float acc = 0.0f;

    for (int t = 0; t < ntiles; t++) {
        build_t158_half_lut(lut, x, t * 80, cols, lid, lsz);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (row < rows) {
            uchar b = qs[(size_t)row * row_qbytes + t * 16 + sub_lane];
            acc += (b <= 121) ? lut[sub_lane * 123 + b] : -lut[sub_lane * 123 + (242 - b)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    sdata[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 8) sdata[lid] += sdata[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 4) sdata[lid] += sdata[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) {
        float sum = (sdata[lid] + sdata[lid + 1]) * fp16_to_f32(scales[row]);
        y[row] = add_res ? (y[row] + sum) : sum;
    }
}

__kernel void rope_kv_write_hd4000(__global float* q, __global float* k, __global const float* v,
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
        float q0 = q[idx], q1 = q[idx + half_hd];
        q[idx]           = q0 * c - q1 * s;
        q[idx + half_hd] = q0 * s + q1 * c;
    }
    if (tid < total_kv) {
        int h = tid / half_hd;
        int i = tid - h * half_hd;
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

/* 1 workgroup (64 threads) per attention head */
__kernel void gqa_attn_hd4000(__global const float* q, __global const float* k_cache, __global const float* v_cache,
                              __global float* out, int pos, int n_heads, int n_kv_heads, int head_dim,
                              int layer_kv_off, __global float* att_scratch, int max_seq) {
    __local float sdata[64];
    int h = get_group_id(0);
    int lid = get_local_id(0);
    if (h >= n_heads) return;

    int kv_mul = n_heads / n_kv_heads;
    int kvh = h / kv_mul;
    int kv_dim = n_kv_heads * head_dim;
    float inv_sqrt = native_rsqrt((float)head_dim);
    const __global float* qh = q + h * head_dim;
    __global float* ah = att_scratch + h * max_seq;
    float ql = (lid < head_dim) ? qh[lid] : 0.0f;

    float max_s = -1e30f;
    for (int t = 0; t <= pos; t++) {
        const __global float* kh = k_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        float d = (lid < head_dim) ? (ql * kh[lid]) : 0.0f;
        sdata[lid] = d;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 32) sdata[lid] += sdata[lid + 32];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 16) sdata[lid] += sdata[lid + 16];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 8)  sdata[lid] += sdata[lid + 8];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 4)  sdata[lid] += sdata[lid + 4];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 2)  sdata[lid] += sdata[lid + 2];
        barrier(CLK_LOCAL_MEM_FENCE);
        float dot = (sdata[0] + sdata[1]) * inv_sqrt;
        if (lid == 0) ah[t] = dot;
        if (dot > max_s) max_s = dot;
    }

    float sum_e = 0.0f;
    for (int t = lid; t <= pos; t += 64) {
        float e = native_exp(ah[t] - max_s);
        ah[t] = e;
        sum_e += e;
    }
    sdata[lid] = sum_e;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 32) sdata[lid] += sdata[lid + 32];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) sdata[lid] += sdata[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8)  sdata[lid] += sdata[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 4)  sdata[lid] += sdata[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 2)  sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_se = native_recip(sdata[0] + sdata[1]);
    barrier(CLK_GLOBAL_MEM_FENCE);

    float acc = 0.0f;
    for (int t = 0; t <= pos; t++) {
        float a = ah[t] * inv_se;
        const __global float* vh = v_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        if (lid < head_dim) acc = mad(a, vh[lid], acc);
    }
    if (lid < head_dim) out[h * head_dim + lid] = acc;
}

__kernel void swiglu_hd4000(__global float* gate, __global const float* up, int n) {
    int i = get_global_id(0);
    if (i < n) {
        float g = gate[i];
        float r = fmax(g, 0.0f);
        gate[i] = (r * r) * up[i];
    }
}

__kernel void argmax_hd4000(__global const float* logits, __global int* out_tok, int vocab_size) {
    __local float sval[128];
    __local int   sidx[128];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    float bv = -1e30f; int bi = 0;
    for (int i = lid; i < vocab_size; i += lsz) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sval[lid] = bv; sidx[lid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            if (sval[lid + s] > sval[lid] || (sval[lid + s] == sval[lid] && sidx[lid + s] < sidx[lid])) {
                sval[lid] = sval[lid + s];
                sidx[lid] = sidx[lid + s];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out_tok[0] = sidx[0];
}
