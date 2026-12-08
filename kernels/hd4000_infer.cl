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

/* Zero-Multiply T2+T3 Split-Byte SLM T-MAC GEMV on HD 4000: 4 threads/row = 32 rows/WG (23.54 KB SLM) */
__kernel void gemv_t158_hd4000(__global const uchar* qs, __global const ushort* scales,
                               __global const float* x, __global float* y,
                               int rows, int cols, int pcols, int add_res) {
    __local float lut2[160 * 9];
    __local float lut3[160 * 27];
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
    for (int t0 = 0; t0 < ntiles; t0 += 10) {
        int nt = ntiles - t0;
        if (nt > 10) nt = 10;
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
        if (t0 + 10 < ntiles) barrier(CLK_LOCAL_MEM_FENCE);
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
    __local float lut2[160 * 9];
    __local float lut3[160 * 27];
    __local float sdata[128];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wg  = get_group_id(0);

    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int row = wg * (lsz >> 2) + sub_id;
    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;

    if (ntiles <= 10) {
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

    /* Multi-tile fallback (ntiles > 10, unconditional barriers) */
    const __global uint4* qrow1 = (const __global uint4*)(qs1 + (size_t)((row < rows) ? row : 0) * row_qbytes);
    float acc1 = 0.0f;
    for (int t0 = 0; t0 < ntiles; t0 += 10) {
        int nt = ntiles - t0;
        if (nt > 10) nt = 10;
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
    for (int t0 = 0; t0 < ntiles; t0 += 10) {
        int nt = ntiles - t0;
        if (nt > 10) nt = 10;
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
        if (t0 + 10 < ntiles) barrier(CLK_LOCAL_MEM_FENCE);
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
        k[idx]           = rk0;
        k[idx + half_hd] = rk1;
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

__kernel void qknorm_vres_hd4000(__global float* q, __global float* k, __global float* k_cache, __global float* v_cache,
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
            __global float* kc = k_cache + layer_kv_off + pos * kv_dim + h * head_dim;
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
            if (lid < head_dim) { float nv = kv * ik; kh[lid] = nv; kc[lid] = nv; }
        }
    }
    if ((arch_flags & 2) && layer_idx > 0 && h < n_kv_heads) {
        const __global float* vh = v + h * head_dim;
        __global float* vc = v_cache + layer_kv_off + pos * kv_dim + h * head_dim;
        const __global float* vc0 = v_cache + pos * kv_dim + h * head_dim;
        if (lid < head_dim) vc[lid] = 0.5f * (vh[lid] + vc0[lid]);
    }
}

__kernel void softcap_logits_hd4000(__global float* logits, int total, float cap) {
    int i = get_global_id(0);
    if (i < total) logits[i] = cap * tanh(logits[i] / cap);
}
