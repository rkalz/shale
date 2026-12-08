/*
 * hd4000_infer.cl — Intel HD Graphics 4000 (Ivy Bridge GT2, 16 EUs, 64KB SLM) Inference Kernels
 * Standard OpenCL 1.2 (no PTX), Zero-Multiply T2+T3 Split-Byte SLM T-MAC LUT (23.5 KB SLM),
 * vectorized Q4_0, zero-copy friendly.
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

#ifdef SIL_GPU_KV_FP16
typedef ushort kv_t;
#define KV_LOAD_AT(ptr, idx)       vload_half((size_t)(idx), (const __global half*)(ptr))
#define KV_STORE_AT(ptr, idx, val) vstore_half((val), (size_t)(idx), (__global half*)(ptr))
#elif defined(SIL_GPU_KV_INT8)
typedef char kv_t;
#define KV_LOAD_AT(ptr, idx)       ((float)((ptr)[(idx)]))
#define KV_STORE_AT(ptr, idx, val) ((ptr)[(idx)] = (char)clamp((int)rint(val), -127, 127))
#else
typedef float kv_t;
#define KV_LOAD_AT(ptr, idx)       ((ptr)[(idx)])
#define KV_STORE_AT(ptr, idx, val) ((ptr)[(idx)] = (val))
#endif

/* Split-Byte Zero-Multiply T2+T3 GPU T-MAC LUT:
 * Splits 5 trits/byte (0..242) into base-9 low pair (t0,t1 -> 9 entries) & high triple (t2,t3,t4 -> 27 entries). */
inline void build_t23_lut(__local float* lut2, __local float* lut3,
                          const __global float* x, int g_base, int ng, int cols,
                          int lid, int lsz) {
    int total_jobs = ng << 2;
    for (int job = lid; job < total_jobs; job += lsz) {
        int lg = job >> 2;
        int part = job & 3;
        int cb = (g_base + lg) * 5;
        if (part == 0) {
            float x0 = (cb + 0 < cols) ? x[cb + 0] : 0.0f;
            float x1 = (cb + 1 < cols) ? x[cb + 1] : 0.0f;
            __local float* o = lut2 + lg * 9;
            o[0] = -x0 - x1; o[1] = -x1;  o[2] = x0 - x1;
            o[3] = -x0;      o[4] = 0.0f; o[5] = x0;
            o[6] = -x0 + x1; o[7] =  x1;  o[8] = x0 + x1;
        } else {
            float x2 = (cb + 2 < cols) ? x[cb + 2] : 0.0f;
            float x3 = (cb + 3 < cols) ? x[cb + 3] : 0.0f;
            float x4 = (cb + 4 < cols) ? x[cb + 4] : 0.0f;
            float off = (part == 1) ? -x4 : ((part == 2) ? 0.0f : x4);
            __local float* o = lut3 + lg * 27 + (part - 1) * 9;
            o[0] = (-x2 - x3) + off; o[1] = (-x3) + off; o[2] = (x2 - x3) + off;
            o[3] = (-x2)      + off; o[4] = off;         o[5] = (x2)      + off;
            o[6] = (-x2 + x3) + off; o[7] = (x3)  + off; o[8] = (x2 + x3) + off;
        }
    }
}

#define T23_ACCUM_BYTE(b_val, lg_idx, l2, l3, acc_var) do { \
    uint _b = (uint)(b_val); \
    uint _hi = (_b * 228u) >> 11; \
    uint _lo = _b - _hi * 9u; \
    (acc_var) += (l2)[(lg_idx) * 9 + _lo] + (l3)[(lg_idx) * 27 + _hi]; \
} while (0)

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
    /* 8 threads per row, 128 threads/WG = 16 rows/WG, SLM sx[2048] + bias-folded sx_bias[64] */
    __local float sx[2048];
    __local float sx_bias[64];
    __local float sdata[128];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wg  = get_group_id(0);
    int nb = pcols >> 5;

    for (int c = lid; c < pcols; c += lsz) sx[c] = (c < cols) ? x[c] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = lid; b < nb; b += lsz) {
        float bs = 0.0f;
        int bb = b << 5;
        for (int i = 0; i < 32; i++) bs += sx[bb + i];
        sx_bias[b] = -8.0f * bs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int sub_id = lid >> 3;
    int sub_lane = lid & 7;
    int row = wg * (lsz >> 3) + sub_id;

    float acc = 0.0f;
    if (row < rows) {
        const __global uint4* qrow = qs + (size_t)row * nb;
        const __global ushort* srow = scales + (size_t)row * nb;
        for (int b = sub_lane; b < nb; b += 8) {
            uint4 v = qrow[b];
            float d = fp16_to_f32(srow[b]);
            float bsum = sx_bias[b];
            int xbase = b << 5;
            uint words[4] = { v.x, v.y, v.z, v.w };
            for (int k = 0; k < 4; k++) {
                uint w = words[k];
                int xb = xbase + (k << 3);
                bsum = mad((float)((w >> 0)  & 0xFu), sx[xb + 0], bsum);
                bsum = mad((float)((w >> 4)  & 0xFu), sx[xb + 1], bsum);
                bsum = mad((float)((w >> 8)  & 0xFu), sx[xb + 2], bsum);
                bsum = mad((float)((w >> 12) & 0xFu), sx[xb + 3], bsum);
                bsum = mad((float)((w >> 16) & 0xFu), sx[xb + 4], bsum);
                bsum = mad((float)((w >> 20) & 0xFu), sx[xb + 5], bsum);
                bsum = mad((float)((w >> 24) & 0xFu), sx[xb + 6], bsum);
                bsum = mad((float)((w >> 28) & 0xFu), sx[xb + 7], bsum);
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

/* Zero-Multiply T2+T3 Split-Byte SLM T-MAC GEMV on HD 4000: 4 threads/row = 32 rows/WG (9.22 KB SLM for high EU occupancy) */
__kernel void gemv_t158_hd4000(__global const uchar* qs, __global const ushort* scales,
                               __global const float* x, __global float* y,
                               int rows, int cols, int pcols, int add_res) {
    __local float lut2[64 * 9];
    __local float lut3[64 * 27];
    __local float sdata[128];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wg  = get_group_id(0);

    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int row = wg * (lsz >> 2) + sub_id;
    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;
    const __global uint4* qrow = (const __global uint4*)(qs + (size_t)((row < rows) ? row : 0) * row_qbytes);

    float acc = 0.0f;
    for (int t0 = 0; t0 < ntiles; t0 += 4) {
        int nt = ntiles - t0;
        if (nt > 4) nt = 4;
        build_t23_lut(lut2, lut3, x, t0 * 16, nt * 16, cols, lid, lsz);
        barrier(CLK_LOCAL_MEM_FENCE);

        if (row < rows) {
            for (int dt = sub_lane; dt < nt; dt += 4) {
                uint4 v = qrow[t0 + dt];
                int gbase = dt * 16;
                uint words[4] = { v.x, v.y, v.z, v.w };
                for (int wi = 0; wi < 4; wi++) {
                    uint w = words[wi];
                    int lg = gbase + (wi << 2);
                    T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc);
                    T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc);
                    T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc);
                    T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc);
                }
            }
        }
        if (t0 + 4 < ntiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    sdata[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) {
        float sum = (sdata[lid] + sdata[lid + 1]) * fp16_to_f32(scales[row]);
        y[row] = add_res ? (y[row] + sum) : sum;
    }
}

/* Fused Sparse-Gated ReLU^2 FFN on HD 4000: W1 + exact gate-driven W3 zero-skipping (unconditional barriers!) */
__kernel void ffn_gate_up_fp32_hd4000(__global const float* W1, __global const float* W3,
                                      __global const float* x, __global float* y,
                                      int rows, int cols) {
    __local float sdata[128];
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int sub_id = lid >> 4;
    int sub_lane = lid & 15;
    int row = wg * (get_local_size(0) >> 4) + sub_id;

    float acc1 = 0.0f;
    if (row < rows) {
        const __global float* w1row = W1 + (size_t)row * cols;
        for (int c = sub_lane; c < cols; c += 16) acc1 = mad(w1row[c], x[c], acc1);
    }
    sdata[lid] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 8) sdata[lid] += sdata[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 4) sdata[lid] += sdata[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    float g0 = (row < rows && sub_lane == 0) ? (sdata[lid] + sdata[lid + 1]) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) sdata[lid] = g0;
    barrier(CLK_LOCAL_MEM_FENCE);
    float g = (row < rows) ? sdata[lid & ~15] : 0.0f;

    float acc3 = 0.0f;
    if (row < rows && g > 0.0f) {
        const __global float* w3row = W3 + (size_t)row * cols;
        for (int c = sub_lane; c < cols; c += 16) acc3 = mad(w3row[c], x[c], acc3);
    }
    sdata[lid] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 8) sdata[lid] += sdata[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 4) sdata[lid] += sdata[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) {
        y[row] = (g > 0.0f) ? ((g * g) * (sdata[lid] + sdata[lid + 1])) : 0.0f;
    }
}

__kernel void ffn_gate_up_q4_0_hd4000(__global const uint4* qs1, __global const ushort* scales1,
                                      __global const uint4* qs3, __global const ushort* scales3,
                                      __global const float* x, __global float* y,
                                      int rows, int cols, int pcols) {
    __local float sx[2048];
    __local float sx_bias[64];
    __local float sdata[128];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wg  = get_group_id(0);
    int nb = pcols >> 5;

    for (int c = lid; c < pcols; c += lsz) sx[c] = (c < cols) ? x[c] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = lid; b < nb; b += lsz) {
        float bs = 0.0f;
        int bb = b << 5;
        for (int i = 0; i < 32; i++) bs += sx[bb + i];
        sx_bias[b] = -8.0f * bs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int sub_id = lid >> 3;
    int sub_lane = lid & 7;
    int row = wg * (lsz >> 3) + sub_id;

    float acc1 = 0.0f;
    if (row < rows) {
        const __global uint4* qrow1 = qs1 + (size_t)row * nb;
        const __global ushort* srow1 = scales1 + (size_t)row * nb;
        for (int b = sub_lane; b < nb; b += 8) {
            uint4 v = qrow1[b];
            float d = fp16_to_f32(srow1[b]);
            float bsum = sx_bias[b];
            int xbase = b << 5;
            uint words[4] = { v.x, v.y, v.z, v.w };
            for (int k = 0; k < 4; k++) {
                uint w = words[k];
                int xb = xbase + (k << 3);
                bsum = mad((float)((w >> 0)  & 0xFu), sx[xb + 0], bsum);
                bsum = mad((float)((w >> 4)  & 0xFu), sx[xb + 1], bsum);
                bsum = mad((float)((w >> 8)  & 0xFu), sx[xb + 2], bsum);
                bsum = mad((float)((w >> 12) & 0xFu), sx[xb + 3], bsum);
                bsum = mad((float)((w >> 16) & 0xFu), sx[xb + 4], bsum);
                bsum = mad((float)((w >> 20) & 0xFu), sx[xb + 5], bsum);
                bsum = mad((float)((w >> 24) & 0xFu), sx[xb + 6], bsum);
                bsum = mad((float)((w >> 28) & 0xFu), sx[xb + 7], bsum);
            }
            acc1 = mad(bsum, d, acc1);
        }
    }
    sdata[lid] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 4) sdata[lid] += sdata[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    float g0 = (row < rows && sub_lane == 0) ? (sdata[lid] + sdata[lid + 1]) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) sdata[lid] = g0;
    barrier(CLK_LOCAL_MEM_FENCE);
    float g = (row < rows) ? sdata[lid & ~7] : 0.0f;

    float acc3 = 0.0f;
    if (row < rows && g > 0.0f) {
        const __global uint4* qrow3 = qs3 + (size_t)row * nb;
        const __global ushort* srow3 = scales3 + (size_t)row * nb;
        for (int b = sub_lane; b < nb; b += 8) {
            uint4 v = qrow3[b];
            float d = fp16_to_f32(srow3[b]);
            float bsum = sx_bias[b];
            int xbase = b << 5;
            uint words[4] = { v.x, v.y, v.z, v.w };
            for (int k = 0; k < 4; k++) {
                uint w = words[k];
                int xb = xbase + (k << 3);
                bsum = mad((float)((w >> 0)  & 0xFu), sx[xb + 0], bsum);
                bsum = mad((float)((w >> 4)  & 0xFu), sx[xb + 1], bsum);
                bsum = mad((float)((w >> 8)  & 0xFu), sx[xb + 2], bsum);
                bsum = mad((float)((w >> 12) & 0xFu), sx[xb + 3], bsum);
                bsum = mad((float)((w >> 16) & 0xFu), sx[xb + 4], bsum);
                bsum = mad((float)((w >> 20) & 0xFu), sx[xb + 5], bsum);
                bsum = mad((float)((w >> 24) & 0xFu), sx[xb + 6], bsum);
                bsum = mad((float)((w >> 28) & 0xFu), sx[xb + 7], bsum);
            }
            acc3 = mad(bsum, d, acc3);
        }
    }
    sdata[lid] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 4) sdata[lid] += sdata[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) {
        y[row] = (g > 0.0f) ? ((g * g) * (sdata[lid] + sdata[lid + 1])) : 0.0f;
    }
}

__kernel void ffn_gate_up_t158_hd4000(__global const uchar* qs1, __global const ushort* scales1,
                                      __global const uchar* qs3, __global const ushort* scales3,
                                      __global const float* x, __global float* y,
                                      int rows, int cols, int pcols) {
    __local float lut2[64 * 9];
    __local float lut3[64 * 27];
    __local float sdata[128];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wg  = get_group_id(0);

    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int row = wg * (lsz >> 2) + sub_id;
    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;

    if (ntiles <= 4) {
        build_t23_lut(lut2, lut3, x, 0, ntiles * 16, cols, lid, lsz);
        barrier(CLK_LOCAL_MEM_FENCE);

        float acc1 = 0.0f;
        if (row < rows) {
            const __global uint4* qrow1 = (const __global uint4*)(qs1 + (size_t)row * row_qbytes);
            for (int t = sub_lane; t < ntiles; t += 4) {
                uint4 v = qrow1[t];
                int gbase = t * 16;
                uint words[4] = { v.x, v.y, v.z, v.w };
                for (int wi = 0; wi < 4; wi++) {
                    uint w = words[wi];
                    int lg = gbase + (wi << 2);
                    T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc1);
                    T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc1);
                    T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc1);
                    T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc1);
                }
            }
        }
        sdata[lid] = acc1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
        barrier(CLK_LOCAL_MEM_FENCE);
        float g0 = (row < rows && sub_lane == 0) ? ((sdata[lid] + sdata[lid + 1]) * fp16_to_f32(scales1[row])) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (row < rows && sub_lane == 0) sdata[lid] = g0;
        barrier(CLK_LOCAL_MEM_FENCE);
        float g = (row < rows) ? sdata[lid & ~3] : 0.0f;

        float acc3 = 0.0f;
        if (row < rows && g > 0.0f) {
            const __global uint4* qrow3 = (const __global uint4*)(qs3 + (size_t)row * row_qbytes);
            for (int t = sub_lane; t < ntiles; t += 4) {
                uint4 v = qrow3[t];
                int gbase = t * 16;
                uint words[4] = { v.x, v.y, v.z, v.w };
                for (int wi = 0; wi < 4; wi++) {
                    uint w = words[wi];
                    int lg = gbase + (wi << 2);
                    T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc3);
                    T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc3);
                    T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc3);
                    T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc3);
                }
            }
        }
        sdata[lid] = acc3;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (row < rows && sub_lane == 0) {
            float u = (sdata[lid] + sdata[lid + 1]) * fp16_to_f32(scales3[row]);
            y[row] = (g > 0.0f) ? ((g * g) * u) : 0.0f;
        }
        return;
    }

    /* Multi-tile fallback (ntiles > 4, unconditional barriers) */
    const __global uint4* qrow1 = (const __global uint4*)(qs1 + (size_t)((row < rows) ? row : 0) * row_qbytes);
    float acc1 = 0.0f;
    for (int t0 = 0; t0 < ntiles; t0 += 4) {
        int nt = ntiles - t0;
        if (nt > 4) nt = 4;
        build_t23_lut(lut2, lut3, x, t0 * 16, nt * 16, cols, lid, lsz);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (row < rows) {
            for (int dt = sub_lane; dt < nt; dt += 4) {
                uint4 v = qrow1[t0 + dt];
                int gbase = dt * 16;
                uint words[4] = { v.x, v.y, v.z, v.w };
                for (int wi = 0; wi < 4; wi++) {
                    uint w = words[wi];
                    int lg = gbase + (wi << 2);
                    T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc1);
                    T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc1);
                    T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc1);
                    T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    sdata[lid] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    float g0 = (row < rows && sub_lane == 0) ? ((sdata[lid] + sdata[lid + 1]) * fp16_to_f32(scales1[row])) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) sdata[lid] = g0;
    barrier(CLK_LOCAL_MEM_FENCE);
    float g = (row < rows) ? sdata[lid & ~3] : 0.0f;

    const __global uint4* qrow3 = (const __global uint4*)(qs3 + (size_t)((row < rows) ? row : 0) * row_qbytes);
    float acc3 = 0.0f;
    for (int t0 = 0; t0 < ntiles; t0 += 4) {
        int nt = ntiles - t0;
        if (nt > 4) nt = 4;
        build_t23_lut(lut2, lut3, x, t0 * 16, nt * 16, cols, lid, lsz);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (row < rows && g > 0.0f) {
            for (int dt = sub_lane; dt < nt; dt += 4) {
                uint4 v = qrow3[t0 + dt];
                int gbase = dt * 16;
                uint words[4] = { v.x, v.y, v.z, v.w };
                for (int wi = 0; wi < 4; wi++) {
                    uint w = words[wi];
                    int lg = gbase + (wi << 2);
                    T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc3);
                    T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc3);
                    T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc3);
                    T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc3);
                }
            }
        }
        if (t0 + 4 < ntiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    sdata[lid] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) {
        float u = (sdata[lid] + sdata[lid + 1]) * fp16_to_f32(scales3[row]);
        y[row] = (g > 0.0f) ? ((g * g) * u) : 0.0f;
    }
}

__kernel void rope_kv_write_hd4000(__global float* q, __global float* k, __global const float* v,
                                   __global kv_t* k_cache, __global kv_t* v_cache,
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
        k[idx]           = rk0;
        k[idx + half_hd] = rk1;
        int dst = layer_kv_off + pos * kv_dim + idx;
        KV_STORE_AT(k_cache, dst,           rk0);
        KV_STORE_AT(k_cache, dst + half_hd, rk1);
        KV_STORE_AT(v_cache, dst,           v[idx]);
        KV_STORE_AT(v_cache, dst + half_hd, v[idx + half_hd]);
    }
}

/* 1 workgroup (64 threads) per attention head */
__kernel void gqa_attn_hd4000(__global const float* q, __global const kv_t* k_cache, __global const kv_t* v_cache,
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
        const __global kv_t* kh = k_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        float d = (lid < head_dim) ? (ql * KV_LOAD_AT(kh, lid)) : 0.0f;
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
        const __global kv_t* vh = v_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        if (lid < head_dim) acc = mad(a, KV_LOAD_AT(vh, lid), acc);
    }
    if (lid < head_dim) out[h * head_dim + lid] = acc;
}

__kernel void swiglu_hd4000(__global float* gate, __global const float* up, int n, int use_silu) {
    int i = get_global_id(0);
    if (i < n) {
        float g = gate[i];
        float act;
        if (use_silu) {
            act = g / (1.0f + exp(-g));
        } else {
            float r = fmax(g, 0.0f);
            act = r * r;
        }
        gate[i] = act * up[i];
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

__kernel void qknorm_vres_hd4000(__global float* q, __global float* k, __global kv_t* k_cache, __global kv_t* v_cache,
                                 __global const float* v, int pos, int n_heads, int n_kv_heads, int head_dim,
                                 int layer_kv_off, int layer_idx, int arch_flags, float eps) {
    __local float sdata[64];
    int h = get_group_id(0);
    int lid = get_local_id(0);
    if (h >= n_heads) return;
    int kv_dim = n_kv_heads * head_dim;
    if (arch_flags & 1) {
        __global float* qh = q + h * head_dim;
        float x = (lid < head_dim) ? qh[lid] : 0.0f;
        sdata[lid] = x * x;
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
        float iq = native_rsqrt((sdata[0] + sdata[1]) / (float)head_dim + eps);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < head_dim) qh[lid] = x * iq;
        if (h < n_kv_heads) {
            __global float* kh = k + h * head_dim;
            __global kv_t* kc = k_cache + layer_kv_off + pos * kv_dim + h * head_dim;
            float kv = (lid < head_dim) ? kh[lid] : 0.0f;
            sdata[lid] = kv * kv;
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
            float ik = native_rsqrt((sdata[0] + sdata[1]) / (float)head_dim + eps);
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid < head_dim) { float nv = kv * ik; kh[lid] = nv; KV_STORE_AT(kc, lid, nv); }
        }
    }
    if ((arch_flags & 2) && layer_idx > 0 && h < n_kv_heads) {
        const __global float* vh = v + h * head_dim;
        __global kv_t* vc = v_cache + layer_kv_off + pos * kv_dim + h * head_dim;
        const __global kv_t* vc0 = v_cache + pos * kv_dim + h * head_dim;
        if (lid < head_dim) KV_STORE_AT(vc, lid, 0.5f * (vh[lid] + KV_LOAD_AT(vc0, lid)));
    }
}

__kernel void softcap_logits_hd4000(__global float* logits, int total, float cap) {
    int i = get_global_id(0);
    if (i < total) logits[i] = cap * tanh(logits[i] / cap);
}


/* =========================================================================
 * Single-Workgroup Persistent Megakernels for Intel HD Graphics 4000 (Gen7)
 * Eliminates ~140-260 WDDM kernel launches per token; 100% SLM-resident
 * activations & zero global atomic barriers. Total SLM <= 42.3 KB (< 64 KB).
 * ========================================================================= */

inline void build_t23_lut_local(__local float* lut2, __local float* lut3,
                                const __local float* x, int col_off, int ng, int cols,
                                int lid, int lsz) {
    int total_jobs = ng << 2;
    for (int job = lid; job < total_jobs; job += lsz) {
        int lg = job >> 2;
        int part = job & 3;
        int cb = col_off + lg * 5;
        if (part == 0) {
            float x0 = (cb + 0 < cols) ? x[cb + 0] : 0.0f;
            float x1 = (cb + 1 < cols) ? x[cb + 1] : 0.0f;
            __local float* o = lut2 + lg * 9;
            o[0] = -x0 - x1; o[1] = -x1;  o[2] = x0 - x1;
            o[3] = -x0;      o[4] = 0.0f; o[5] = x0;
            o[6] = -x0 + x1; o[7] =  x1;  o[8] = x0 + x1;
        } else {
            float x2 = (cb + 2 < cols) ? x[cb + 2] : 0.0f;
            float x3 = (cb + 3 < cols) ? x[cb + 3] : 0.0f;
            float x4 = (cb + 4 < cols) ? x[cb + 4] : 0.0f;
            float off = (part == 1) ? -x4 : ((part == 2) ? 0.0f : x4);
            __local float* o = lut3 + lg * 27 + (part - 1) * 9;
            o[0] = (-x2 - x3) + off; o[1] = (-x3) + off; o[2] = (x2 - x3) + off;
            o[3] = (-x2)      + off; o[4] = off;         o[5] = (x2)      + off;
            o[6] = (-x2 + x3) + off; o[7] = (x3)  + off; o[8] = (x2 + x3) + off;
        }
    }
}

inline void hd4k_rmsnorm(__local float* red, const __local float* x, __global const float* w,
                         __local float* o, int n, float eps, int lid, int lsz) {
    float ss = 0.0f;
    for (int i = lid; i < n; i += lsz) {
        float v = x[i];
        ss = mad(v, v, ss);
    }
    red[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = native_rsqrt(red[0] / (float)n + eps);
    for (int i = lid; i < n; i += lsz) {
        o[i] = x[i] * inv * w[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

inline float hd4k_t158_dot_tile(const __global uint4* qrow, int t0, int nt,
                                const __local float* lut2, const __local float* lut3) {
    float acc = 0.0f;
    for (int dt = 0; dt < nt; dt++) {
        uint4 v = qrow[t0 + dt];
        int gbase = dt * 16;
        uint words[4] = { v.x, v.y, v.z, v.w };
        for (int wi = 0; wi < 4; wi++) {
            uint w = words[wi];
            int lg = gbase + (wi << 2);
            T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc);
            T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc);
            T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc);
            T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc);
        }
    }
    return acc;
}

inline float hd4k_q4_dot(const __global uint4* qrow, const __global ushort* srow,
                         const __local float* sx, const __local float* sx_bias, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        uint4 v = qrow[b];
        float d = fp16_to_f32(srow[b]);
        float bsum = sx_bias[b];
        int xbase = b << 5;
        uint words[4] = { v.x, v.y, v.z, v.w };
        for (int k = 0; k < 4; k++) {
            uint w = words[k];
            int xb = xbase + (k << 3);
            bsum = mad((float)((w >> 0)  & 0xFu), sx[xb + 0], bsum);
            bsum = mad((float)((w >> 4)  & 0xFu), sx[xb + 1], bsum);
            bsum = mad((float)((w >> 8)  & 0xFu), sx[xb + 2], bsum);
            bsum = mad((float)((w >> 12) & 0xFu), sx[xb + 3], bsum);
            bsum = mad((float)((w >> 16) & 0xFu), sx[xb + 4], bsum);
            bsum = mad((float)((w >> 20) & 0xFu), sx[xb + 5], bsum);
            bsum = mad((float)((w >> 24) & 0xFu), sx[xb + 6], bsum);
            bsum = mad((float)((w >> 28) & 0xFu), sx[xb + 7], bsum);
        }
        acc = mad(bsum, d, acc);
    }
    return acc;
}

inline void hd4k_q4_build_bias(__local float* sx_bias, const __local float* sx, int nb, int lid, int lsz) {
    for (int b = lid; b < nb; b += lsz) {
        float bs = 0.0f;
        int bb = b << 5;
        for (int i = 0; i < 32; i++) bs += sx[bb + i];
        sx_bias[b] = -8.0f * bs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

inline void hd4k_rope_attn_tiled(
    __local float* s_q, __local float* s_k, __local float* s_v, __local float* s_hb,
    __local float* s_kv_scratch, int scratch_cap,
    __global kv_t* k_cache, __global kv_t* v_cache,
    __global const float* rope_cos, __global const float* rope_sin, __local float* s_red,
    int pos, int n_heads, int n_kv_heads, int head_dim, int max_seq, int n_layers,
    int layer_kv_off, float inv_sqrt_hd, int arch_flags, int layer_idx, float rms_eps,
    int lid, int lsz)
{
    int half_hd = head_dim >> 1;
    int kv_dim  = n_kv_heads * head_dim;
    int kv_mul  = n_heads / n_kv_heads;
    int n_subs  = lsz >> 5;
    int sub     = lid >> 5;
    int lane    = lid & 31;

    for (int i = lid; i < n_heads * half_hd; i += lsz) {
        int h = i / half_hd;
        int d = i - h * half_hd;
        float c = rope_cos[pos * half_hd + d];
        float s = rope_sin[pos * half_hd + d];
        int idx = h * head_dim + d;
        float q0 = s_q[idx], q1 = s_q[idx + half_hd];
        s_q[idx]           = q0 * c - q1 * s;
        s_q[idx + half_hd] = q0 * s + q1 * c;
    }
    for (int i = lid; i < n_kv_heads * half_hd; i += lsz) {
        int h = i / half_hd;
        int d = i - h * half_hd;
        float c = rope_cos[pos * half_hd + d];
        float s = rope_sin[pos * half_hd + d];
        int idx = h * head_dim + d;
        float k0 = s_k[idx], k1 = s_k[idx + half_hd];
        s_k[idx]           = k0 * c - k1 * s;
        s_k[idx + half_hd] = k0 * s + k1 * c;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (arch_flags & 1) {
        for (int h_base = 0; h_base < n_heads; h_base += n_subs) {
            int h = h_base + sub;
            int active = (h < n_heads);
            float q0 = (active && lane < head_dim) ? s_q[h * head_dim + lane] : 0.0f;
            float q1 = (active && lane + 32 < head_dim) ? s_q[h * head_dim + lane + 32] : 0.0f;
            s_red[lid] = q0 * q0 + q1 * q1;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < 16) s_red[lid] += s_red[lid + 16]; barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < 8)  s_red[lid] += s_red[lid + 8];  barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < 4)  s_red[lid] += s_red[lid + 4];  barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < 2)  s_red[lid] += s_red[lid + 2];  barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < 1)  s_red[lid] += s_red[lid + 1];  barrier(CLK_LOCAL_MEM_FENCE);
            float iq = native_rsqrt(s_red[sub << 5] / (float)head_dim + rms_eps);
            if (active && lane < head_dim)      s_q[h * head_dim + lane]      = q0 * iq;
            if (active && lane + 32 < head_dim) s_q[h * head_dim + lane + 32] = q1 * iq;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (int h_base = 0; h_base < n_kv_heads; h_base += n_subs) {
            int h = h_base + sub;
            int active = (h < n_kv_heads);
            float k0 = (active && lane < head_dim) ? s_k[h * head_dim + lane] : 0.0f;
            float k1 = (active && lane + 32 < head_dim) ? s_k[h * head_dim + lane + 32] : 0.0f;
            s_red[lid] = k0 * k0 + k1 * k1;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < 16) s_red[lid] += s_red[lid + 16]; barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < 8)  s_red[lid] += s_red[lid + 8];  barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < 4)  s_red[lid] += s_red[lid + 4];  barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < 2)  s_red[lid] += s_red[lid + 2];  barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < 1)  s_red[lid] += s_red[lid + 1];  barrier(CLK_LOCAL_MEM_FENCE);
            float ik = native_rsqrt(s_red[sub << 5] / (float)head_dim + rms_eps);
            if (active && lane < head_dim)      s_k[h * head_dim + lane]      = k0 * ik;
            if (active && lane + 32 < head_dim) s_k[h * head_dim + lane + 32] = k1 * ik;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

#ifdef SIL_GPU_KV_INT8
    size_t kv_scale_off = (((size_t)n_layers * (size_t)max_seq * (size_t)kv_dim) + 127u) & ~127u;
    __global float* k_scales = (__global float*)(k_cache + kv_scale_off);
    __global float* v_scales = (__global float*)(v_cache + kv_scale_off);
    if ((arch_flags & 2) && layer_idx > 0) {
        for (int i = lid; i < kv_dim; i += lsz) {
            int kvh = i / head_dim;
            float v0 = (float)v_cache[(size_t)pos * kv_dim + i] * v_scales[(size_t)pos * n_kv_heads + kvh];
            s_v[i] = 0.5f * (s_v[i] + v0);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid < n_kv_heads) {
        int h = lid;
        float mxk = 0.0f, mxv = 0.0f;
        for (int j = 0; j < head_dim; j++) {
            float ak = fabs(s_k[h * head_dim + j]);
            float av = fabs(s_v[h * head_dim + j]);
            if (ak > mxk) mxk = ak;
            if (av > mxv) mxv = av;
        }
        float ks = (mxk > 1e-12f) ? (mxk / 127.0f) : 1.0f;
        float vs = (mxv > 1e-12f) ? (mxv / 127.0f) : 1.0f;
        size_t s_pos = ((size_t)layer_idx * max_seq + pos) * n_kv_heads + h;
        k_scales[s_pos] = ks;
        v_scales[s_pos] = vs;
        s_red[h]      = 1.0f / ks;
        s_red[64 + h] = 1.0f / vs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int dst_base = layer_kv_off + pos * kv_dim;
    for (int i = lid; i < kv_dim; i += lsz) {
        int h = i / head_dim;
        float fk = s_k[i] * s_red[h];
        float fv = s_v[i] * s_red[64 + h];
        int qk = (int)(fk >= 0.0f ? (fk + 0.5f) : (fk - 0.5f));
        int qv = (int)(fv >= 0.0f ? (fv + 0.5f) : (fv - 0.5f));
        k_cache[dst_base + i] = (char)clamp(qk, -127, 127);
        v_cache[dst_base + i] = (char)clamp(qv, -127, 127);
    }
#else
    (void)n_layers;
    if ((arch_flags & 2) && layer_idx > 0) {
        for (int i = lid; i < kv_dim; i += lsz) {
            s_v[i] = 0.5f * (s_v[i] + KV_LOAD_AT(v_cache, (size_t)pos * kv_dim + i));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int dst_base = layer_kv_off + pos * kv_dim;
    for (int i = lid; i < kv_dim; i += lsz) {
        KV_STORE_AT(k_cache, dst_base + i, s_k[i]);
        KV_STORE_AT(v_cache, dst_base + i, s_v[i]);
    }
#endif
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    int t_tile = 16;
    while (t_tile > 1 && (2 * t_tile * kv_dim + n_heads * t_tile > scratch_cap || n_heads * t_tile > lsz)) {
        t_tile >>= 1;
    }

    __local float* s_Kt      = s_kv_scratch;
    __local float* s_Vt      = s_Kt + t_tile * kv_dim;
    __local float* s_sc      = s_Vt + t_tile * kv_dim;
    __local float* s_m       = s_red;
    __local float* s_l       = s_red + 64;
    __local float* s_old_arr = s_red + 128;

    if (lid < n_heads) {
        s_m[lid] = -1e30f;
        s_l[lid] = 0.0f;
    }
    for (int idx = lid; idx < n_heads * head_dim; idx += lsz) {
        s_hb[idx] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int q_dim = n_heads * head_dim;
    for (int t0 = 0; t0 <= pos; t0 += t_tile) {
        int tlen = pos + 1 - t0;
        if (tlen > t_tile) tlen = t_tile;

        int total_kv_tile = tlen * kv_dim;
        for (int idx = lid; idx < total_kv_tile; idx += lsz) {
            int dt = idx / kv_dim;
            int c  = idx - dt * kv_dim;
            size_t gidx = (size_t)layer_kv_off + (size_t)(t0 + dt) * kv_dim + c;
#ifdef SIL_GPU_KV_INT8
            int kvh = c / head_dim;
            size_t sidx = ((size_t)layer_idx * max_seq + (t0 + dt)) * n_kv_heads + kvh;
            s_Kt[idx] = (float)k_cache[gidx] * k_scales[sidx];
            s_Vt[idx] = (float)v_cache[gidx] * v_scales[sidx];
#else
            s_Kt[idx] = KV_LOAD_AT(k_cache, gidx);
            s_Vt[idx] = KV_LOAD_AT(v_cache, gidx);
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        int total_pairs = n_heads * tlen;
        if (lid < total_pairs) {
            int h   = lid / tlen;
            int dt  = lid - h * tlen;
            int kvh = h / kv_mul;
            const __local float* qh = s_q + h * head_dim;
            const __local float* kh = s_Kt + dt * kv_dim + kvh * head_dim;
            float dot = 0.0f;
            for (int j = 0; j < head_dim; j++) {
                dot = mad(qh[j], kh[j], dot);
            }
            s_sc[lid] = dot * inv_sqrt_hd;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < n_heads) {
            int h = lid;
            float tm = -1e30f;
            for (int dt = 0; dt < tlen; dt++) {
                tm = fmax(tm, s_sc[h * tlen + dt]);
            }
            float om    = s_m[h];
            float nm    = (t0 == 0) ? tm : fmax(om, tm);
            float s_old = (t0 == 0) ? 0.0f : native_exp(om - nm);
            float l_tile = 0.0f;
            for (int dt = 0; dt < tlen; dt++) {
                float p = native_exp(s_sc[h * tlen + dt] - nm);
                s_sc[h * tlen + dt] = p;
                l_tile += p;
            }
            s_m[h]       = nm;
            s_l[h]       = s_l[h] * s_old + l_tile;
            s_old_arr[h] = s_old;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int idx = lid; idx < q_dim; idx += lsz) {
            int h   = idx / head_dim;
            int j   = idx - h * head_dim;
            int kvh = h / kv_mul;
            float acc = (t0 == 0) ? 0.0f : (s_hb[idx] * s_old_arr[h]);
            const __local float* ph = s_sc + h * tlen;
            const __local float* vb = s_Vt + kvh * head_dim + j;
            for (int dt = 0; dt < tlen; dt++) {
                acc = mad(ph[dt], vb[dt * kv_dim], acc);
            }
            s_hb[idx] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int idx = lid; idx < q_dim; idx += lsz) {
        int h = idx / head_dim;
        float inv_l = (s_l[h] > 0.0f) ? native_recip(s_l[h]) : 0.0f;
        s_hb[idx] *= inv_l;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

/* Single-Workgroup Persistent Megakernel on HD 4000: T158 Ternary (42.25 KB SLM < 64 KB) */
__kernel void hd4000_megakernel_t158(
    __global const float*  token_emb,
    __global const float*  all_norms,
    __global const uchar*  all_qs,
    __global const ushort* all_scales,
    __global const int*    layer_meta,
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
    __global kv_t*         k_cache,
    __global kv_t*         v_cache,
    __global float*        logits,
    __global volatile int* bar_cnt,
    __global volatile int* bar_gen,
    __global volatile int* out_tok,
    int token, int pos, int arch_flags,
    int vocab_size, int d_model, int n_layers, int n_heads, int n_kv_heads, int head_dim, int d_ff, int max_seq,
    float rms_eps, int lm_qoff_bytes, int lm_soff, int rms_final_off, int n_steps)
{
    __local float lut2[144 * 9];
    __local float lut3[144 * 27];
    __local float s_x[1024];
    __local float s_hb[2048];
    __local float s_q[1024];
    __local float s_k[256];
    __local float s_v[256];
    __local float s_red[512];
    __local int   s_idx[512];

    (void)act_x; (void)act_xb; (void)act_xb2; (void)act_hb;
    (void)act_q; (void)act_k; (void)act_v; (void)att_scratch; (void)bar_cnt; (void)bar_gen;

    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int q_dim  = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int p_d    = ((d_model + 79) / 80) * 80;
    int p_q    = ((q_dim + 79) / 80) * 80;
    int p_ff   = ((d_ff + 79) / 80) * 80;
    int nt_d   = p_d / 80;
    int nt_q   = p_q / 80;
    int nt_ff  = p_ff / 80;
    int qb_d   = p_d / 5;
    int qb_q   = p_q / 5;
    int qb_ff  = p_ff / 5;
    float inv_sqrt_hd = native_rsqrt((float)head_dim);

    int is_prefill = (n_steps < 0);
    int total_steps = is_prefill ? (-n_steps) : n_steps;
    int cur_tok = is_prefill ? out_tok[0] : token;
    for (int step = 0; step < total_steps; step++) {
        int cur_pos = pos + step;
        for (int i = lid; i < d_model; i += lsz) {
            s_x[i] = token_emb[(size_t)cur_tok * d_model + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int l = 0; l < n_layers; l++) {
            __global const int* M = layer_meta + l * 18;

            /* 1. RMSNorm Att -> s_hb[0..d_model-1] */
            hd4k_rmsnorm(s_red, s_x, all_norms + M[0], s_hb, d_model, rms_eps, lid, lsz);

            /* 2. Fused Q, K, V GEMV -> s_q, s_k, s_v */
            int total_qkv = q_dim + 2 * kv_dim;
            for (int idx = lid; idx < total_qkv; idx += lsz) {
                if (idx < q_dim) s_q[idx] = 0.0f;
                else if (idx < q_dim + kv_dim) s_k[idx - q_dim] = 0.0f;
                else s_v[idx - q_dim - kv_dim] = 0.0f;
            }
            for (int t0 = 0; t0 < nt_d; t0 += 9) {
                int nt = nt_d - t0;
                if (nt > 9) nt = 9;
                build_t23_lut_local(lut2, lut3, s_hb, t0 * 80, nt * 16, d_model, lid, lsz);
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int idx = lid; idx < total_qkv; idx += lsz) {
                    if (idx < q_dim) {
                        const __global uint4* qr = (const __global uint4*)(all_qs + M[2] + (size_t)idx * qb_d);
                        s_q[idx] += hd4k_t158_dot_tile(qr, t0, nt, lut2, lut3);
                    } else if (idx < q_dim + kv_dim) {
                        int r = idx - q_dim;
                        const __global uint4* qr = (const __global uint4*)(all_qs + M[3] + (size_t)r * qb_d);
                        s_k[r] += hd4k_t158_dot_tile(qr, t0, nt, lut2, lut3);
                    } else {
                        int r = idx - q_dim - kv_dim;
                        const __global uint4* qr = (const __global uint4*)(all_qs + M[4] + (size_t)r * qb_d);
                        s_v[r] += hd4k_t158_dot_tile(qr, t0, nt, lut2, lut3);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            for (int idx = lid; idx < total_qkv; idx += lsz) {
                if (idx < q_dim) {
                    s_q[idx] *= fp16_to_f32(all_scales[M[9] + idx]);
                } else if (idx < q_dim + kv_dim) {
                    int r = idx - q_dim;
                    s_k[r] *= fp16_to_f32(all_scales[M[10] + r]);
                } else {
                    int r = idx - q_dim - kv_dim;
                    s_v[r] *= fp16_to_f32(all_scales[M[11] + r]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            /* 3. RoPE + QKNorm/VRes + KV write + Tiled SLM FlashAttention -> s_hb[0..q_dim-1] */
            int layer_kv_off = l * max_seq * kv_dim;
            hd4k_rope_attn_tiled(s_q, s_k, s_v, s_hb, lut3, 144 * 27, k_cache, v_cache, rope_cos, rope_sin, s_red,
                                 cur_pos, n_heads, n_kv_heads, head_dim, max_seq, n_layers, layer_kv_off,
                                 inv_sqrt_hd, arch_flags, l, rms_eps, lid, lsz);

            /* 4. Optional SubLN att -> in-place s_hb[0..q_dim-1] */
            if (M[16] >= 0) {
                hd4k_rmsnorm(s_red, s_hb, all_norms + M[16], s_hb, q_dim, rms_eps, lid, lsz);
            }

            /* 5. Wo GEMV + residual add into s_x[0..d_model-1] */
            for (int r = lid; r < d_model; r += lsz) s_q[r] = 0.0f;
            for (int t0 = 0; t0 < nt_q; t0 += 9) {
                int nt = nt_q - t0;
                if (nt > 9) nt = 9;
                build_t23_lut_local(lut2, lut3, s_hb, t0 * 80, nt * 16, q_dim, lid, lsz);
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int r = lid; r < d_model; r += lsz) {
                    const __global uint4* qr = (const __global uint4*)(all_qs + M[5] + (size_t)r * qb_q);
                    s_q[r] += hd4k_t158_dot_tile(qr, t0, nt, lut2, lut3);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            for (int r = lid; r < d_model; r += lsz) {
                s_x[r] += s_q[r] * fp16_to_f32(all_scales[M[12] + r]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            /* 6. RMSNorm FFN -> s_q[0..d_model-1] */
            hd4k_rmsnorm(s_red, s_x, all_norms + M[1], s_q, d_model, rms_eps, lid, lsz);

            /* 7. Fused W1 + ReLU^2/SiLU + W3 -> s_hb[0..d_ff-1] */
            int use_silu = (arch_flags & 8) ? 1 : 0;
            if (nt_d <= 9) {
                build_t23_lut_local(lut2, lut3, s_q, 0, nt_d * 16, d_model, lid, lsz);
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int r = lid; r < d_ff; r += lsz) {
                    const __global uint4* qr1 = (const __global uint4*)(all_qs + M[6] + (size_t)r * qb_d);
                    float g = hd4k_t158_dot_tile(qr1, 0, nt_d, lut2, lut3) * fp16_to_f32(all_scales[M[13] + r]);
                    if (use_silu || g > 0.0f) {
                        const __global uint4* qr3 = (const __global uint4*)(all_qs + M[7] + (size_t)r * qb_d);
                        float u = hd4k_t158_dot_tile(qr3, 0, nt_d, lut2, lut3) * fp16_to_f32(all_scales[M[14] + r]);
                        float act = use_silu ? (g / (1.0f + exp(-g))) : (g * g);
                        s_hb[r] = act * u;
                    } else {
                        s_hb[r] = 0.0f;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            } else {
                for (int r = lid; r < d_ff; r += lsz) { s_hb[r] = 0.0f; act_hb2[r] = 0.0f; }
                for (int t0 = 0; t0 < nt_d; t0 += 9) {
                    int nt = nt_d - t0;
                    if (nt > 9) nt = 9;
                    build_t23_lut_local(lut2, lut3, s_q, t0 * 80, nt * 16, d_model, lid, lsz);
                    barrier(CLK_LOCAL_MEM_FENCE);
                    for (int r = lid; r < d_ff; r += lsz) {
                        const __global uint4* qr1 = (const __global uint4*)(all_qs + M[6] + (size_t)r * qb_d);
                        s_hb[r] += hd4k_t158_dot_tile(qr1, t0, nt, lut2, lut3);
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                for (int r = lid; r < d_ff; r += lsz) s_hb[r] *= fp16_to_f32(all_scales[M[13] + r]);
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int t0 = 0; t0 < nt_d; t0 += 9) {
                    int nt = nt_d - t0;
                    if (nt > 9) nt = 9;
                    build_t23_lut_local(lut2, lut3, s_q, t0 * 80, nt * 16, d_model, lid, lsz);
                    barrier(CLK_LOCAL_MEM_FENCE);
                    for (int r = lid; r < d_ff; r += lsz) {
                        if (use_silu || s_hb[r] > 0.0f) {
                            const __global uint4* qr3 = (const __global uint4*)(all_qs + M[7] + (size_t)r * qb_d);
                            act_hb2[r] += hd4k_t158_dot_tile(qr3, t0, nt, lut2, lut3);
                        }
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                for (int r = lid; r < d_ff; r += lsz) {
                    float g = s_hb[r];
                    if (use_silu || g > 0.0f) {
                        float act = use_silu ? (g / (1.0f + exp(-g))) : (g * g);
                        s_hb[r] = act * (act_hb2[r] * fp16_to_f32(all_scales[M[14] + r]));
                    } else {
                        s_hb[r] = 0.0f;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            /* 8. Optional SubLN ffn */
            if (M[17] >= 0) {
                hd4k_rmsnorm(s_red, s_hb, all_norms + M[17], s_hb, d_ff, rms_eps, lid, lsz);
            }

            /* 9. W2 GEMV + residual add into s_x[0..d_model-1] */
            for (int r = lid; r < d_model; r += lsz) s_q[r] = 0.0f;
            for (int t0 = 0; t0 < nt_ff; t0 += 9) {
                int nt = nt_ff - t0;
                if (nt > 9) nt = 9;
                build_t23_lut_local(lut2, lut3, s_hb, t0 * 80, nt * 16, d_ff, lid, lsz);
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int r = lid; r < d_model; r += lsz) {
                    const __global uint4* qr = (const __global uint4*)(all_qs + M[8] + (size_t)r * qb_ff);
                    s_q[r] += hd4k_t158_dot_tile(qr, t0, nt, lut2, lut3);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            for (int r = lid; r < d_model; r += lsz) {
                s_x[r] += s_q[r] * fp16_to_f32(all_scales[M[15] + r]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        if (is_prefill) {
            if (step + 1 < total_steps) cur_tok = out_tok[step + 1];
            continue;
        }

        /* Final RMSNorm -> s_hb[0..d_model-1] */
        hd4k_rmsnorm(s_red, s_x, all_norms + rms_final_off, s_hb, d_model, rms_eps, lid, lsz);

        /* LM Head + Softcap + Inline Argmax */
        float bv = -1e30f; int bi = 0;
        if (nt_d <= 9) {
            build_t23_lut_local(lut2, lut3, s_hb, 0, nt_d * 16, d_model, lid, lsz);
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int r = lid; r < vocab_size; r += lsz) {
                const __global uint4* qr = (const __global uint4*)(all_qs + lm_qoff_bytes + (size_t)r * qb_d);
                float val = hd4k_t158_dot_tile(qr, 0, nt_d, lut2, lut3) * fp16_to_f32(all_scales[lm_soff + r]);
                if (arch_flags & 4) val = 30.0f * tanh(val / 30.0f);
                logits[r] = val;
                if (val > bv) { bv = val; bi = r; }
            }
        } else {
            for (int r = lid; r < vocab_size; r += lsz) logits[r] = 0.0f;
            for (int t0 = 0; t0 < nt_d; t0 += 9) {
                int nt = nt_d - t0;
                if (nt > 9) nt = 9;
                build_t23_lut_local(lut2, lut3, s_hb, t0 * 80, nt * 16, d_model, lid, lsz);
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int r = lid; r < vocab_size; r += lsz) {
                    const __global uint4* qr = (const __global uint4*)(all_qs + lm_qoff_bytes + (size_t)r * qb_d);
                    logits[r] += hd4k_t158_dot_tile(qr, t0, nt, lut2, lut3);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            for (int r = lid; r < vocab_size; r += lsz) {
                float val = logits[r] * fp16_to_f32(all_scales[lm_soff + r]);
                if (arch_flags & 4) val = 30.0f * tanh(val / 30.0f);
                logits[r] = val;
                if (val > bv) { bv = val; bi = r; }
            }
        }
        s_red[lid] = bv; s_idx[lid] = bi;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = lsz >> 1; s > 0; s >>= 1) {
            if (lid < s) {
                float ov = s_red[lid + s];
                int   oi = s_idx[lid + s];
                if (ov > s_red[lid] || (ov == s_red[lid] && oi < s_idx[lid])) {
                    s_red[lid] = ov;
                    s_idx[lid] = oi;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) out_tok[step] = s_idx[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        cur_tok = s_idx[0];
    }
}

/* Single-Workgroup Persistent Megakernel on HD 4000: Q4_0 */
__kernel void hd4000_megakernel_q4(
    __global const float*  token_emb,
    __global const float*  all_norms,
    __global const uchar*  all_qs,
    __global const ushort* all_scales,
    __global const int*    layer_meta,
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
    __global kv_t*         k_cache,
    __global kv_t*         v_cache,
    __global float*        logits,
    __global volatile int* bar_cnt,
    __global volatile int* bar_gen,
    __global volatile int* out_tok,
    int token, int pos, int arch_flags,
    int vocab_size, int d_model, int n_layers, int n_heads, int n_kv_heads, int head_dim, int d_ff, int max_seq,
    float rms_eps, int lm_qoff_bytes, int lm_soff, int rms_final_off, int n_steps)
{
    __local float s_x[1024];
    __local float s_hb[2048];
    __local float s_q[1024];
    __local float s_k[256];
    __local float s_v[256];
    __local float s_bias[128];
    __local float s_red[512];
    __local float s_kv_tile[2560];
    __local int   s_idx[512];

    (void)act_x; (void)act_xb; (void)act_xb2; (void)act_hb; (void)act_hb2;
    (void)act_q; (void)act_k; (void)act_v; (void)att_scratch; (void)bar_cnt; (void)bar_gen;

    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int q_dim  = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int nb_d   = ((d_model + 31) / 32);
    int nb_q   = ((q_dim + 31) / 32);
    int nb_ff  = ((d_ff + 31) / 32);
    float inv_sqrt_hd = native_rsqrt((float)head_dim);

    int is_prefill = (n_steps < 0);
    int total_steps = is_prefill ? (-n_steps) : n_steps;
    int cur_tok = is_prefill ? out_tok[0] : token;
    for (int step = 0; step < total_steps; step++) {
        int cur_pos = pos + step;
        for (int i = lid; i < d_model; i += lsz) {
            s_x[i] = token_emb[(size_t)cur_tok * d_model + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int l = 0; l < n_layers; l++) {
            __global const int* M = layer_meta + l * 18;

            hd4k_rmsnorm(s_red, s_x, all_norms + M[0], s_hb, d_model, rms_eps, lid, lsz);
            for (int c = d_model + lid; c < (nb_d << 5); c += lsz) s_hb[c] = 0.0f;
            barrier(CLK_LOCAL_MEM_FENCE);
            hd4k_q4_build_bias(s_bias, s_hb, nb_d, lid, lsz);

            int total_qkv = q_dim + 2 * kv_dim;
            for (int idx = lid; idx < total_qkv; idx += lsz) {
                if (idx < q_dim) {
                    s_q[idx] = hd4k_q4_dot((const __global uint4*)(all_qs + M[2]) + (size_t)idx * nb_d,
                                           all_scales + M[9] + (size_t)idx * nb_d, s_hb, s_bias, nb_d);
                } else if (idx < q_dim + kv_dim) {
                    int r = idx - q_dim;
                    s_k[r] = hd4k_q4_dot((const __global uint4*)(all_qs + M[3]) + (size_t)r * nb_d,
                                         all_scales + M[10] + (size_t)r * nb_d, s_hb, s_bias, nb_d);
                } else {
                    int r = idx - q_dim - kv_dim;
                    s_v[r] = hd4k_q4_dot((const __global uint4*)(all_qs + M[4]) + (size_t)r * nb_d,
                                         all_scales + M[11] + (size_t)r * nb_d, s_hb, s_bias, nb_d);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            int layer_kv_off = l * max_seq * kv_dim;
            hd4k_rope_attn_tiled(s_q, s_k, s_v, s_hb, s_kv_tile, 2560, k_cache, v_cache, rope_cos, rope_sin, s_red,
                                 cur_pos, n_heads, n_kv_heads, head_dim, max_seq, n_layers, layer_kv_off,
                                 inv_sqrt_hd, arch_flags, l, rms_eps, lid, lsz);

            if (M[16] >= 0) hd4k_rmsnorm(s_red, s_hb, all_norms + M[16], s_hb, q_dim, rms_eps, lid, lsz);
            for (int c = q_dim + lid; c < (nb_q << 5); c += lsz) s_hb[c] = 0.0f;
            barrier(CLK_LOCAL_MEM_FENCE);
            hd4k_q4_build_bias(s_bias, s_hb, nb_q, lid, lsz);
            for (int r = lid; r < d_model; r += lsz) {
                s_x[r] += hd4k_q4_dot((const __global uint4*)(all_qs + M[5]) + (size_t)r * nb_q,
                                      all_scales + M[12] + (size_t)r * nb_q, s_hb, s_bias, nb_q);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            hd4k_rmsnorm(s_red, s_x, all_norms + M[1], s_q, d_model, rms_eps, lid, lsz);
            for (int c = d_model + lid; c < (nb_d << 5); c += lsz) s_q[c] = 0.0f;
            barrier(CLK_LOCAL_MEM_FENCE);
            hd4k_q4_build_bias(s_bias, s_q, nb_d, lid, lsz);
            int use_silu = (arch_flags & 8) ? 1 : 0;
            for (int r = lid; r < d_ff; r += lsz) {
                float g = hd4k_q4_dot((const __global uint4*)(all_qs + M[6]) + (size_t)r * nb_d,
                                      all_scales + M[13] + (size_t)r * nb_d, s_q, s_bias, nb_d);
                if (use_silu || g > 0.0f) {
                    float u = hd4k_q4_dot((const __global uint4*)(all_qs + M[7]) + (size_t)r * nb_d,
                                          all_scales + M[14] + (size_t)r * nb_d, s_q, s_bias, nb_d);
                    float act = use_silu ? (g / (1.0f + exp(-g))) : (g * g);
                    s_hb[r] = act * u;
                } else {
                    s_hb[r] = 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (M[17] >= 0) hd4k_rmsnorm(s_red, s_hb, all_norms + M[17], s_hb, d_ff, rms_eps, lid, lsz);
            for (int c = d_ff + lid; c < (nb_ff << 5); c += lsz) s_hb[c] = 0.0f;
            barrier(CLK_LOCAL_MEM_FENCE);
            hd4k_q4_build_bias(s_bias, s_hb, nb_ff, lid, lsz);
            for (int r = lid; r < d_model; r += lsz) {
                s_x[r] += hd4k_q4_dot((const __global uint4*)(all_qs + M[8]) + (size_t)r * nb_ff,
                                      all_scales + M[15] + (size_t)r * nb_ff, s_hb, s_bias, nb_ff);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        if (is_prefill) {
            if (step + 1 < total_steps) cur_tok = out_tok[step + 1];
            continue;
        }

        hd4k_rmsnorm(s_red, s_x, all_norms + rms_final_off, s_hb, d_model, rms_eps, lid, lsz);
        for (int c = d_model + lid; c < (nb_d << 5); c += lsz) s_hb[c] = 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        hd4k_q4_build_bias(s_bias, s_hb, nb_d, lid, lsz);

        float bv = -1e30f; int bi = 0;
        for (int r = lid; r < vocab_size; r += lsz) {
            float val = hd4k_q4_dot((const __global uint4*)(all_qs + lm_qoff_bytes) + (size_t)r * nb_d,
                                    all_scales + lm_soff + (size_t)r * nb_d, s_hb, s_bias, nb_d);
            if (arch_flags & 4) val = 30.0f * tanh(val / 30.0f);
            logits[r] = val;
            if (val > bv) { bv = val; bi = r; }
        }
        s_red[lid] = bv; s_idx[lid] = bi;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = lsz >> 1; s > 0; s >>= 1) {
            if (lid < s) {
                float ov = s_red[lid + s];
                int   oi = s_idx[lid + s];
                if (ov > s_red[lid] || (ov == s_red[lid] && oi < s_idx[lid])) {
                    s_red[lid] = ov;
                    s_idx[lid] = oi;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) out_tok[step] = s_idx[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        cur_tok = s_idx[0];
    }
}

/* Single-Workgroup Persistent Megakernel on HD 4000: FP32 */
__kernel void hd4000_megakernel_fp32(
    __global const float*  token_emb,
    __global const float*  all_norms,
    __global const uchar*  all_qs,
    __global const ushort* all_scales,
    __global const int*    layer_meta,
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
    __global kv_t*         k_cache,
    __global kv_t*         v_cache,
    __global float*        logits,
    __global volatile int* bar_cnt,
    __global volatile int* bar_gen,
    __global volatile int* out_tok,
    int token, int pos, int arch_flags,
    int vocab_size, int d_model, int n_layers, int n_heads, int n_kv_heads, int head_dim, int d_ff, int max_seq,
    float rms_eps, int lm_qoff_bytes, int lm_soff, int rms_final_off, int n_steps)
{
    __local float s_x[1024];
    __local float s_hb[2048];
    __local float s_q[1024];
    __local float s_k[256];
    __local float s_v[256];
    __local float s_red[512];
    __local float s_kv_tile[2560];
    __local int   s_idx[512];

    (void)all_scales; (void)lm_soff;
    (void)act_x; (void)act_xb; (void)act_xb2; (void)act_hb; (void)act_hb2;
    (void)act_q; (void)act_k; (void)act_v; (void)att_scratch; (void)bar_cnt; (void)bar_gen;

    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int q_dim  = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    float inv_sqrt_hd = native_rsqrt((float)head_dim);

    int is_prefill = (n_steps < 0);
    int total_steps = is_prefill ? (-n_steps) : n_steps;
    int cur_tok = is_prefill ? out_tok[0] : token;
    for (int step = 0; step < total_steps; step++) {
        int cur_pos = pos + step;
        for (int i = lid; i < d_model; i += lsz) {
            s_x[i] = token_emb[(size_t)cur_tok * d_model + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int l = 0; l < n_layers; l++) {
            __global const int* M = layer_meta + l * 18;

            hd4k_rmsnorm(s_red, s_x, all_norms + M[0], s_hb, d_model, rms_eps, lid, lsz);

            int total_qkv = q_dim + 2 * kv_dim;
            for (int idx = lid; idx < total_qkv; idx += lsz) {
                if (idx < q_dim) {
                    const __global float* wr = (const __global float*)(all_qs + M[2]) + (size_t)idx * d_model;
                    float acc = 0.0f;
                    for (int c = 0; c < d_model; c++) acc = mad(wr[c], s_hb[c], acc);
                    s_q[idx] = acc;
                } else if (idx < q_dim + kv_dim) {
                    int r = idx - q_dim;
                    const __global float* wr = (const __global float*)(all_qs + M[3]) + (size_t)r * d_model;
                    float acc = 0.0f;
                    for (int c = 0; c < d_model; c++) acc = mad(wr[c], s_hb[c], acc);
                    s_k[r] = acc;
                } else {
                    int r = idx - q_dim - kv_dim;
                    const __global float* wr = (const __global float*)(all_qs + M[4]) + (size_t)r * d_model;
                    float acc = 0.0f;
                    for (int c = 0; c < d_model; c++) acc = mad(wr[c], s_hb[c], acc);
                    s_v[r] = acc;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            int layer_kv_off = l * max_seq * kv_dim;
            hd4k_rope_attn_tiled(s_q, s_k, s_v, s_hb, s_kv_tile, 2560, k_cache, v_cache, rope_cos, rope_sin, s_red,
                                 cur_pos, n_heads, n_kv_heads, head_dim, max_seq, n_layers, layer_kv_off,
                                 inv_sqrt_hd, arch_flags, l, rms_eps, lid, lsz);

            if (M[16] >= 0) hd4k_rmsnorm(s_red, s_hb, all_norms + M[16], s_hb, q_dim, rms_eps, lid, lsz);
            for (int r = lid; r < d_model; r += lsz) {
                const __global float* wr = (const __global float*)(all_qs + M[5]) + (size_t)r * q_dim;
                float acc = 0.0f;
                for (int c = 0; c < q_dim; c++) acc = mad(wr[c], s_hb[c], acc);
                s_x[r] += acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            hd4k_rmsnorm(s_red, s_x, all_norms + M[1], s_q, d_model, rms_eps, lid, lsz);
            int use_silu = (arch_flags & 8) ? 1 : 0;
            for (int r = lid; r < d_ff; r += lsz) {
                const __global float* wr1 = (const __global float*)(all_qs + M[6]) + (size_t)r * d_model;
                float g = 0.0f;
                for (int c = 0; c < d_model; c++) g = mad(wr1[c], s_q[c], g);
                if (use_silu || g > 0.0f) {
                    const __global float* wr3 = (const __global float*)(all_qs + M[7]) + (size_t)r * d_model;
                    float u = 0.0f;
                    for (int c = 0; c < d_model; c++) u = mad(wr3[c], s_q[c], u);
                    float act = use_silu ? (g / (1.0f + exp(-g))) : (g * g);
                    s_hb[r] = act * u;
                } else {
                    s_hb[r] = 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (M[17] >= 0) hd4k_rmsnorm(s_red, s_hb, all_norms + M[17], s_hb, d_ff, rms_eps, lid, lsz);
            for (int r = lid; r < d_model; r += lsz) {
                const __global float* wr = (const __global float*)(all_qs + M[8]) + (size_t)r * d_ff;
                float acc = 0.0f;
                for (int c = 0; c < d_ff; c++) acc = mad(wr[c], s_hb[c], acc);
                s_x[r] += acc;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        if (is_prefill) {
            if (step + 1 < total_steps) cur_tok = out_tok[step + 1];
            continue;
        }

        hd4k_rmsnorm(s_red, s_x, all_norms + rms_final_off, s_hb, d_model, rms_eps, lid, lsz);

        float bv = -1e30f; int bi = 0;
        for (int r = lid; r < vocab_size; r += lsz) {
            const __global float* wr = (const __global float*)(all_qs + lm_qoff_bytes) + (size_t)r * d_model;
            float val = 0.0f;
            for (int c = 0; c < d_model; c++) val = mad(wr[c], s_hb[c], val);
            if (arch_flags & 4) val = 30.0f * tanh(val / 30.0f);
            logits[r] = val;
            if (val > bv) { bv = val; bi = r; }
        }
        s_red[lid] = bv; s_idx[lid] = bi;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = lsz >> 1; s > 0; s >>= 1) {
            if (lid < s) {
                float ov = s_red[lid + s];
                int   oi = s_idx[lid + s];
                if (ov > s_red[lid] || (ov == s_red[lid] && oi < s_idx[lid])) {
                    s_red[lid] = ov;
                    s_idx[lid] = oi;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) out_tok[step] = s_idx[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        cur_tok = s_idx[0];
    }
}
