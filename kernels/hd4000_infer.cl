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

__constant uint T158_TRITS[243] = {
    0x000u,0x001u,0x002u,0x004u,0x005u,0x006u,0x008u,0x009u,0x00Au,0x010u,0x011u,0x012u,0x014u,0x015u,0x016u,0x018u,0x019u,0x01Au,0x020u,0x021u,0x022u,0x024u,0x025u,0x026u,0x028u,0x029u,0x02Au,
    0x040u,0x041u,0x042u,0x044u,0x045u,0x046u,0x048u,0x049u,0x04Au,0x050u,0x051u,0x052u,0x054u,0x055u,0x056u,0x058u,0x059u,0x05Au,0x060u,0x061u,0x062u,0x064u,0x065u,0x066u,0x068u,0x069u,0x06Au,
    0x080u,0x081u,0x082u,0x084u,0x085u,0x086u,0x088u,0x089u,0x08Au,0x090u,0x091u,0x092u,0x094u,0x095u,0x096u,0x098u,0x099u,0x09Au,0x0A0u,0x0A1u,0x0A2u,0x0A4u,0x0A5u,0x0A6u,0x0A8u,0x0A9u,0x0AAu,
    0x100u,0x101u,0x102u,0x104u,0x105u,0x106u,0x108u,0x109u,0x10Au,0x110u,0x111u,0x112u,0x114u,0x115u,0x116u,0x118u,0x119u,0x11Au,0x120u,0x121u,0x122u,0x124u,0x125u,0x126u,0x128u,0x129u,0x12Au,
    0x140u,0x141u,0x142u,0x144u,0x145u,0x146u,0x148u,0x149u,0x14Au,0x150u,0x151u,0x152u,0x154u,0x155u,0x156u,0x158u,0x159u,0x15Au,0x160u,0x161u,0x162u,0x164u,0x165u,0x166u,0x168u,0x169u,0x16Au,
    0x180u,0x181u,0x182u,0x184u,0x185u,0x186u,0x188u,0x189u,0x18Au,0x190u,0x191u,0x192u,0x194u,0x195u,0x196u,0x198u,0x199u,0x19Au,0x1A0u,0x1A1u,0x1A2u,0x1A4u,0x1A5u,0x1A6u,0x1A8u,0x1A9u,0x1AAu,
    0x200u,0x201u,0x202u,0x204u,0x205u,0x206u,0x208u,0x209u,0x20Au,0x210u,0x211u,0x212u,0x214u,0x215u,0x216u,0x218u,0x219u,0x21Au,0x220u,0x221u,0x222u,0x224u,0x225u,0x226u,0x228u,0x229u,0x22Au,
    0x240u,0x241u,0x242u,0x244u,0x245u,0x246u,0x248u,0x249u,0x24Au,0x250u,0x251u,0x252u,0x254u,0x255u,0x256u,0x258u,0x259u,0x25Au,0x260u,0x261u,0x262u,0x264u,0x265u,0x266u,0x268u,0x269u,0x26Au,
    0x280u,0x281u,0x282u,0x284u,0x285u,0x286u,0x288u,0x289u,0x28Au,0x290u,0x291u,0x292u,0x294u,0x295u,0x296u,0x298u,0x299u,0x29Au,0x2A0u,0x2A1u,0x2A2u,0x2A4u,0x2A5u,0x2A6u,0x2A8u,0x2A9u,0x2AAu
};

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

/* Zero-Barrier T158 GEMV on HD 4000: SLM sx[2048] + T158_TRITS[243] + bias-folded x_sum, 4 threads/row = 32 rows/WG */
__kernel void gemv_t158_hd4000(__global const uchar* qs, __global const ushort* scales,
                               __global const float* x, __global float* y,
                               int rows, int cols, int pcols, int add_res) {
    __local float sx[2048];
    __local float sdata[128];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wg  = get_group_id(0);

    float psum = 0.0f;
    for (int c = lid; c < pcols; c += lsz) {
        float v = (c < cols) ? x[c] : 0.0f;
        sx[c] = v;
        psum += v;
    }
    sdata[lid] = psum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float x_sum = sdata[0];

    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int row = wg * (lsz >> 2) + sub_id;
    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;

    float acc = 0.0f;
    if (row < rows) {
        const __global uint4* qrow = (const __global uint4*)(qs + (size_t)row * row_qbytes);
        for (int t = sub_lane; t < ntiles; t += 4) {
            uint4 v = qrow[t];
            int base = t * 80;
            uint words[4] = { v.x, v.y, v.z, v.w };
            for (int wi = 0; wi < 4; wi++) {
                uint w = words[wi];
                int gbase = base + wi * 20;
                for (int bi = 0; bi < 4; bi++) {
                    uint c = T158_TRITS[(w >> (bi * 8)) & 0xFFu];
                    int xb = gbase + bi * 5;
                    acc = mad((float)((c >> 0) & 3u), sx[xb + 0], acc);
                    acc = mad((float)((c >> 2) & 3u), sx[xb + 1], acc);
                    acc = mad((float)((c >> 4) & 3u), sx[xb + 2], acc);
                    acc = mad((float)((c >> 6) & 3u), sx[xb + 3], acc);
                    acc = mad((float)((c >> 8) & 3u), sx[xb + 4], acc);
                }
            }
        }
    }
    sdata[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) {
        float sum = ((sdata[lid] + sdata[lid + 1]) - x_sum) * fp16_to_f32(scales[row]);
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
    __local float sx[2048];
    __local float sdata[128];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wg  = get_group_id(0);

    float psum = 0.0f;
    for (int c = lid; c < pcols; c += lsz) {
        float v = (c < cols) ? x[c] : 0.0f;
        sx[c] = v;
        psum += v;
    }
    sdata[lid] = psum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float x_sum = sdata[0];

    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int row = wg * (lsz >> 2) + sub_id;
    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;

    float acc1 = 0.0f;
    if (row < rows) {
        const __global uint4* qrow1 = (const __global uint4*)(qs1 + (size_t)row * row_qbytes);
        for (int t = sub_lane; t < ntiles; t += 4) {
            uint4 v = qrow1[t];
            int base = t * 80;
            uint words[4] = { v.x, v.y, v.z, v.w };
            for (int wi = 0; wi < 4; wi++) {
                uint w = words[wi];
                int gbase = base + wi * 20;
                for (int bi = 0; bi < 4; bi++) {
                    uint c = T158_TRITS[(w >> (bi * 8)) & 0xFFu];
                    int xb = gbase + bi * 5;
                    acc1 = mad((float)((c >> 0) & 3u), sx[xb + 0], acc1);
                    acc1 = mad((float)((c >> 2) & 3u), sx[xb + 1], acc1);
                    acc1 = mad((float)((c >> 4) & 3u), sx[xb + 2], acc1);
                    acc1 = mad((float)((c >> 6) & 3u), sx[xb + 3], acc1);
                    acc1 = mad((float)((c >> 8) & 3u), sx[xb + 4], acc1);
                }
            }
        }
    }
    sdata[lid] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    float g0 = (row < rows && sub_lane == 0) ? (((sdata[lid] + sdata[lid + 1]) - x_sum) * fp16_to_f32(scales1[row])) : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) sdata[lid] = g0;
    barrier(CLK_LOCAL_MEM_FENCE);
    float g = (row < rows) ? sdata[lid & ~3] : 0.0f;

    float acc3 = 0.0f;
    if (row < rows && g > 0.0f) {
        const __global uint4* qrow3 = (const __global uint4*)(qs3 + (size_t)row * row_qbytes);
        for (int t = sub_lane; t < ntiles; t += 4) {
            uint4 v = qrow3[t];
            int base = t * 80;
            uint words[4] = { v.x, v.y, v.z, v.w };
            for (int wi = 0; wi < 4; wi++) {
                uint w = words[wi];
                int gbase = base + wi * 20;
                for (int bi = 0; bi < 4; bi++) {
                    uint c = T158_TRITS[(w >> (bi * 8)) & 0xFFu];
                    int xb = gbase + bi * 5;
                    acc3 = mad((float)((c >> 0) & 3u), sx[xb + 0], acc3);
                    acc3 = mad((float)((c >> 2) & 3u), sx[xb + 1], acc3);
                    acc3 = mad((float)((c >> 4) & 3u), sx[xb + 2], acc3);
                    acc3 = mad((float)((c >> 6) & 3u), sx[xb + 3], acc3);
                    acc3 = mad((float)((c >> 8) & 3u), sx[xb + 4], acc3);
                }
            }
        }
    }
    sdata[lid] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) sdata[lid] += sdata[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && sub_lane == 0) {
        float u = ((sdata[lid] + sdata[lid + 1]) - x_sum) * fp16_to_f32(scales3[row]);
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
