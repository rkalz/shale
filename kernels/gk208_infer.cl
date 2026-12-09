/*
 * gk208_infer.cl — Hyper-Optimized Kepler GK208 (GT 740M, sm_35) Inference Kernels
 * Features:
 *   - Inline PTX: ld.global.nc.v4.u32, ld.global.nc.v4.f32, shfl.down.b32, fma.rn.f32
 *   - Zero-Multiply T2+T3 Split-Byte SLM GPU T-MAC LUT (5 trits/byte -> 9 + 27 floats, 80 weights/uint4)
 *   - Split-SoA Q4_0 128-bit coalesced warp-shuffle GEMV + Batched K-token GEMM
 *   - Fused RoPE + KV-Cache + GQA Online-Softmax Attention
 *   - Persistent Single-Launch 2-SMX Megakernel (1024 threads = 2x512, L2 atomic barrier)
 */

inline float fp16_to_f32(ushort h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

inline ushort f32_to_fp16(float f) {
    ushort h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

#ifdef SIL_GPU_KV_FP16
typedef ushort kv_t;
#define KV_LOAD(x)  fp16_to_f32(x)
#define KV_STORE(x) f32_to_fp16(x)
#else
typedef float kv_t;
#define KV_LOAD(x)  (x)
#define KV_STORE(x) (x)
#endif

/* 5 unsigned trits packed 2-bits each: u_k = w_k + 1 in {0, 1, 2} for {-1, 0, +1} */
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

/* Split-Byte Zero-Multiply T2+T3 GPU T-MAC LUT:
 * Splits 5 trits/byte (0..242) into base-9 low pair (t0,t1 -> 9 entries) & high triple (t2,t3,t4 -> 27 entries).
 * Eliminates constant-cache stalls, uint->float conversions, x_sum reductions, and all weight multiplies. */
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

/* Q4_0 Split-SoA GEMV: Zero-Barrier Direct Reads, ldg_u4 (32 rows/WG = 8 threads/row) */
__kernel void gemv_q4_0_sm35(__global const uint4* qs, __global const ushort* scales,
                             __global const float* x, __global float* y,
                             int rows, int cols, int pcols, int add_res) {
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int sub_id = lid >> 3;
    int sub_lane = lid & 7;
    int row = wg * (get_local_size(0) >> 3) + sub_id;
    if (row >= rows) return;

    int nb = pcols >> 5;
    const __global uint4* qrow = qs + (size_t)row * nb;
    const __global ushort* srow = scales + (size_t)row * nb;

    float acc = 0.0f;
    for (int b = sub_lane; b < nb; b += 8) {
        uint4 v = ldg_u4(qrow + b);
        float d = fp16_to_f32(srow[b]);
        float bsum = 0.0f;
        int xbase = b << 5;
        uint words[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            uint w = words[k];
            int xb = xbase + (k << 3);
            float4 xv0 = ldg_f4((const __global float4*)(x + xb));
            float4 xv1 = ldg_f4((const __global float4*)(x + xb + 4));
            bsum = ptx_fma((float)((int)((w >> 0)  & 0xFu) - 8), xv0.x, bsum);
            bsum = ptx_fma((float)((int)((w >> 4)  & 0xFu) - 8), xv0.y, bsum);
            bsum = ptx_fma((float)((int)((w >> 8)  & 0xFu) - 8), xv0.z, bsum);
            bsum = ptx_fma((float)((int)((w >> 12) & 0xFu) - 8), xv0.w, bsum);
            bsum = ptx_fma((float)((int)((w >> 16) & 0xFu) - 8), xv1.x, bsum);
            bsum = ptx_fma((float)((int)((w >> 20) & 0xFu) - 8), xv1.y, bsum);
            bsum = ptx_fma((float)((int)((w >> 24) & 0xFu) - 8), xv1.z, bsum);
            bsum = ptx_fma((float)((int)((w >> 28) & 0xFu) - 8), xv1.w, bsum);
        }
        acc = ptx_fma(bsum, d, acc);
    }
    acc = warp8_reduce_sum(acc);
    if (sub_lane == 0) {
        y[row] = add_res ? (y[row] + acc) : acc;
    }
}

/* Zero-Multiply T2+T3 Split-Byte SLM T-MAC GEMV: 4 threads/row via ldg_u4 (64 rows/WG, 22.5 KB SMEM) */
__kernel void gemv_t158_sm35(__global const uchar* qs, __global const ushort* scales,
                             __global const float* x, __global float* y,
                             int rows, int cols, int pcols, int add_res) {
    __local float lut2[160 * 9];
    __local float lut3[160 * 27];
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
                uint4 v = ldg_u4(qrow + t0 + dt);
                int gbase = dt * 16;
                uint words[4] = { v.x, v.y, v.z, v.w };
                #pragma unroll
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
    if (row < rows) {
        acc = warp4_reduce_sum(acc);
        if (sub_lane == 0) {
            float res = acc * fp16_to_f32(scales[row]);
            y[row] = add_res ? (y[row] + res) : res;
        }
    }
}

/* Fused Sparse-Gated ReLU^2 FFN (Standalone GT 740M Fused): W1 + exact gate-driven W3 zero-skipping */
__kernel void ffn_gate_up_fp32_sm35(__global const float* W1, __global const float* W3,
                                    __global const float* x, __global float* y,
                                    int rows, int cols) {
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    int row = wg * (get_local_size(0) >> 5) + wid;
    if (row >= rows) return;

    const __global float* w1row = W1 + (size_t)row * cols;
    float acc1 = 0.0f;
    for (int c = lane; c < cols; c += 32) acc1 = ptx_fma(w1row[c], x[c], acc1);
    acc1 = warp_reduce_sum(acc1);
    float g_b;
    asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(g_b) : "f"(acc1));
    if (g_b <= 0.0f) {
        if (lane == 0) y[row] = 0.0f;
        return;
    }
    const __global float* w3row = W3 + (size_t)row * cols;
    float acc3 = 0.0f;
    for (int c = lane; c < cols; c += 32) acc3 = ptx_fma(w3row[c], x[c], acc3);
    acc3 = warp_reduce_sum(acc3);
    if (lane == 0) y[row] = (g_b * g_b) * acc3;
}

__kernel void ffn_gate_up_q4_0_sm35(__global const uint4* qs1, __global const ushort* scales1,
                                    __global const uint4* qs3, __global const ushort* scales3,
                                    __global const float* x, __global float* y,
                                    int rows, int cols, int pcols) {
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int sub_id = lid >> 3;
    int sub_lane = lid & 7;
    int base_lane = (lid & 31) & ~7;
    int row = wg * (get_local_size(0) >> 3) + sub_id;
    if (row >= rows) return;
    (void)cols;

    int nb = pcols >> 5;
    const __global uint4* qrow1 = qs1 + (size_t)row * nb;
    const __global ushort* srow1 = scales1 + (size_t)row * nb;
    float acc1 = 0.0f;
    for (int b = sub_lane; b < nb; b += 8) {
        uint4 v = ldg_u4(qrow1 + b);
        float d = fp16_to_f32(srow1[b]);
        float bsum = 0.0f;
        int xbase = b << 5;
        uint words[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            uint w = words[k];
            int xb = xbase + (k << 3);
            float4 xv0 = ldg_f4((const __global float4*)(x + xb));
            float4 xv1 = ldg_f4((const __global float4*)(x + xb + 4));
            bsum = ptx_fma((float)((int)((w >> 0)  & 0xFu) - 8), xv0.x, bsum);
            bsum = ptx_fma((float)((int)((w >> 4)  & 0xFu) - 8), xv0.y, bsum);
            bsum = ptx_fma((float)((int)((w >> 8)  & 0xFu) - 8), xv0.z, bsum);
            bsum = ptx_fma((float)((int)((w >> 12) & 0xFu) - 8), xv0.w, bsum);
            bsum = ptx_fma((float)((int)((w >> 16) & 0xFu) - 8), xv1.x, bsum);
            bsum = ptx_fma((float)((int)((w >> 20) & 0xFu) - 8), xv1.y, bsum);
            bsum = ptx_fma((float)((int)((w >> 24) & 0xFu) - 8), xv1.z, bsum);
            bsum = ptx_fma((float)((int)((w >> 28) & 0xFu) - 8), xv1.w, bsum);
        }
        acc1 = ptx_fma(bsum, d, acc1);
    }
    acc1 = warp8_reduce_sum(acc1);
    float g_b;
    asm volatile("shfl.idx.b32 %0, %1, %2, 31;" : "=f"(g_b) : "f"(acc1), "r"(base_lane));
    if (g_b <= 0.0f) {
        if (sub_lane == 0) y[row] = 0.0f;
        return;
    }

    const __global uint4* qrow3 = qs3 + (size_t)row * nb;
    const __global ushort* srow3 = scales3 + (size_t)row * nb;
    float acc3 = 0.0f;
    for (int b = sub_lane; b < nb; b += 8) {
        uint4 v = ldg_u4(qrow3 + b);
        float d = fp16_to_f32(srow3[b]);
        float bsum = 0.0f;
        int xbase = b << 5;
        uint words[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            uint w = words[k];
            int xb = xbase + (k << 3);
            float4 xv0 = ldg_f4((const __global float4*)(x + xb));
            float4 xv1 = ldg_f4((const __global float4*)(x + xb + 4));
            bsum = ptx_fma((float)((int)((w >> 0)  & 0xFu) - 8), xv0.x, bsum);
            bsum = ptx_fma((float)((int)((w >> 4)  & 0xFu) - 8), xv0.y, bsum);
            bsum = ptx_fma((float)((int)((w >> 8)  & 0xFu) - 8), xv0.z, bsum);
            bsum = ptx_fma((float)((int)((w >> 12) & 0xFu) - 8), xv0.w, bsum);
            bsum = ptx_fma((float)((int)((w >> 16) & 0xFu) - 8), xv1.x, bsum);
            bsum = ptx_fma((float)((int)((w >> 20) & 0xFu) - 8), xv1.y, bsum);
            bsum = ptx_fma((float)((int)((w >> 24) & 0xFu) - 8), xv1.z, bsum);
            bsum = ptx_fma((float)((int)((w >> 28) & 0xFu) - 8), xv1.w, bsum);
        }
        acc3 = ptx_fma(bsum, d, acc3);
    }
    acc3 = warp8_reduce_sum(acc3);
    if (sub_lane == 0) y[row] = (g_b * g_b) * acc3;
}

__kernel void ffn_gate_up_t158_sm35(__global const uchar* qs1, __global const ushort* scales1,
                                    __global const uchar* qs3, __global const ushort* scales3,
                                    __global const float* x, __global float* y,
                                    int rows, int cols, int pcols) {
    __local float lut2[160 * 9];
    __local float lut3[160 * 27];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int lane = lid & 31;
    int wg  = get_group_id(0);

    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int base_lane = lane & ~3;
    int row = wg * (lsz >> 2) + sub_id;
    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;

    if (ntiles <= 10) {
        build_t23_lut(lut2, lut3, x, 0, ntiles * 16, cols, lid, lsz);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (row >= rows) return;

        const __global uint4* qrow1 = (const __global uint4*)(qs1 + (size_t)row * row_qbytes);
        float acc1 = 0.0f;
        for (int t = sub_lane; t < ntiles; t += 4) {
            uint4 v = ldg_u4(qrow1 + t);
            int gbase = t * 16;
            uint words[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                uint w = words[wi];
                int lg = gbase + (wi << 2);
                T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc1);
                T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc1);
                T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc1);
                T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc1);
            }
        }
        acc1 = warp4_reduce_sum(acc1);
        float g = (sub_lane == 0) ? (acc1 * fp16_to_f32(scales1[row])) : 0.0f;
        float g_b;
        asm volatile("shfl.idx.b32 %0, %1, %2, 31;" : "=f"(g_b) : "f"(g), "r"(base_lane));
        if (g_b <= 0.0f) {
            if (sub_lane == 0) y[row] = 0.0f;
            return;
        }

        const __global uint4* qrow3 = (const __global uint4*)(qs3 + (size_t)row * row_qbytes);
        float acc3 = 0.0f;
        for (int t = sub_lane; t < ntiles; t += 4) {
            uint4 v = ldg_u4(qrow3 + t);
            int gbase = t * 16;
            uint words[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                uint w = words[wi];
                int lg = gbase + (wi << 2);
                T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc3);
                T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc3);
                T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc3);
                T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc3);
            }
        }
        acc3 = warp4_reduce_sum(acc3);
        if (sub_lane == 0) {
            float u = acc3 * fp16_to_f32(scales3[row]);
            y[row] = (g_b * g_b) * u;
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
                uint4 v = ldg_u4(qrow1 + t0 + dt);
                int gbase = dt * 16;
                uint words[4] = { v.x, v.y, v.z, v.w };
                #pragma unroll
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
    float g_b = 0.0f;
    if (row < rows) {
        acc1 = warp4_reduce_sum(acc1);
        float g = (sub_lane == 0) ? (acc1 * fp16_to_f32(scales1[row])) : 0.0f;
        asm volatile("shfl.idx.b32 %0, %1, %2, 31;" : "=f"(g_b) : "f"(g), "r"(base_lane));
    }

    const __global uint4* qrow3 = (const __global uint4*)(qs3 + (size_t)((row < rows) ? row : 0) * row_qbytes);
    float acc3 = 0.0f;
    for (int t0 = 0; t0 < ntiles; t0 += 10) {
        int nt = ntiles - t0;
        if (nt > 10) nt = 10;
        build_t23_lut(lut2, lut3, x, t0 * 16, nt * 16, cols, lid, lsz);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (row < rows && g_b > 0.0f) {
            for (int dt = sub_lane; dt < nt; dt += 4) {
                uint4 v = ldg_u4(qrow3 + t0 + dt);
                int gbase = dt * 16;
                uint words[4] = { v.x, v.y, v.z, v.w };
                #pragma unroll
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
    if (row < rows && sub_lane == 0) {
        y[row] = (g_b > 0.0f) ? ((g_b * g_b) * (acc3 * fp16_to_f32(scales3[row]))) : 0.0f;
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
    /* Vec-LUT (ACM MobiSys 2026): K-token vectorized T2+T3 SLM T-MAC LUT (18.4 KB SMEM, 4 threads/row = 64 rows/WG) */
    __local float lut2[MAX_BATCH * 16 * 9];
    __local float lut3[MAX_BATCH * 16 * 27];
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wg  = get_group_id(0);
    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int row = wg * (lsz >> 2) + sub_id;

    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;
    float acc[MAX_BATCH];
    for (int j = 0; j < K; j++) acc[j] = 0.0f;

    const __global uint* qrow_u32 = (const __global uint*)(qs + (size_t)((row < rows) ? row : 0) * row_qbytes);
    int total_jobs = K * 64; /* K tokens * 16 groups/tile * 4 build parts */

    for (int t = 0; t < ntiles; t++) {
        for (int job = lid; job < total_jobs; job += lsz) {
            int j = job >> 6;
            int rem = job & 63;
            int lg = rem >> 2;
            int part = rem & 3;
            int cb = (t * 16 + lg) * 5;
            const __global float* xj = X + (size_t)j * stride_x;
            if (part == 0) {
                float x0 = (cb + 0 < cols) ? xj[cb + 0] : 0.0f;
                float x1 = (cb + 1 < cols) ? xj[cb + 1] : 0.0f;
                __local float* o = lut2 + j * 144 + lg * 9;
                o[0] = -x0 - x1; o[1] = -x1;  o[2] = x0 - x1;
                o[3] = -x0;      o[4] = 0.0f; o[5] = x0;
                o[6] = -x0 + x1; o[7] =  x1;  o[8] = x0 + x1;
            } else {
                float x2 = (cb + 2 < cols) ? xj[cb + 2] : 0.0f;
                float x3 = (cb + 3 < cols) ? xj[cb + 3] : 0.0f;
                float x4 = (cb + 4 < cols) ? xj[cb + 4] : 0.0f;
                float off = (part == 1) ? -x4 : ((part == 2) ? 0.0f : x4);
                __local float* o = lut3 + j * 432 + lg * 27 + (part - 1) * 9;
                o[0] = (-x2 - x3) + off; o[1] = (-x3) + off; o[2] = (x2 - x3) + off;
                o[3] = (-x2)      + off; o[4] = off;         o[5] = (x2)      + off;
                o[6] = (-x2 + x3) + off; o[7] = (x3)  + off; o[8] = (x2 + x3) + off;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (row < rows) {
            uint w = ldg_u32(qrow_u32 + t * 4 + sub_lane);
            #pragma unroll
            for (int bi = 0; bi < 4; bi++) {
                uint b = (w >> (bi * 8)) & 0xFFu;
                uint hi = (b * 228u) >> 11;
                uint lo = b - hi * 9u;
                int lg = (sub_lane << 2) + bi;
                int off2 = lg * 9 + (int)lo;
                int off3 = lg * 27 + (int)hi;
                for (int j = 0; j < K; j++) {
                    acc[j] += lut2[j * 144 + off2] + lut3[j * 432 + off3];
                }
            }
        }
        if (t + 1 < ntiles) barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < rows) {
        float sc = fp16_to_f32(scales[row]);
        for (int j = 0; j < K; j++) {
            float r = warp4_reduce_sum(acc[j]) * sc;
            if (sub_lane == 0) {
                int out_idx = j * stride_y + row;
                Y[out_idx] = add_res ? (Y[out_idx] + r) : r;
            }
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
        k_cache[dst]           = KV_STORE(rk0);
        k_cache[dst + half_hd] = KV_STORE(rk1);
        v_cache[dst]           = KV_STORE(v[idx]);
        v_cache[dst + half_hd] = KV_STORE(v[idx + half_hd]);
    }
}

/* One workgroup (32 lanes = 1 warp) per attention head! Supports head_dim <= 64 cleanly */
__kernel void gqa_attn_sm35(__global const float* q, __global const kv_t* k_cache, __global const kv_t* v_cache,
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
    float q2 = (lane + 64 < head_dim) ? qh[lane + 64] : 0.0f;
    float q3 = (lane + 96 < head_dim) ? qh[lane + 96] : 0.0f;

    float max_s = -1e30f;
    for (int t = 0; t <= pos; t++) {
        const __global kv_t* kh = k_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        float dot = 0.0f;
        if (lane < head_dim)       dot = ptx_fma(q0, KV_LOAD(kh[lane]), dot);
        if (lane + 32 < head_dim)  dot = ptx_fma(q1, KV_LOAD(kh[lane + 32]), dot);
        if (lane + 64 < head_dim)  dot = ptx_fma(q2, KV_LOAD(kh[lane + 64]), dot);
        if (lane + 96 < head_dim)  dot = ptx_fma(q3, KV_LOAD(kh[lane + 96]), dot);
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

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int t = 0; t <= pos; t++) {
        float a = ah[t] * inv_se;
        const __global kv_t* vh = v_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        if (lane < head_dim)       o0 = ptx_fma(a, KV_LOAD(vh[lane]), o0);
        if (lane + 32 < head_dim)  o1 = ptx_fma(a, KV_LOAD(vh[lane + 32]), o1);
        if (lane + 64 < head_dim)  o2 = ptx_fma(a, KV_LOAD(vh[lane + 64]), o2);
        if (lane + 96 < head_dim)  o3 = ptx_fma(a, KV_LOAD(vh[lane + 96]), o3);
    }
    __global float* oh = out + h * head_dim;
    if (lane < head_dim)       oh[lane]      = o0;
    if (lane + 32 < head_dim)  oh[lane + 32] = o1;
    if (lane + 64 < head_dim)  oh[lane + 64] = o2;
    if (lane + 96 < head_dim)  oh[lane + 96] = o3;
}

__kernel void swiglu_sm35(__global float* gate, __global const float* up, int n, int use_silu) {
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

__kernel void swiglu_batch_sm35(__global float* gate, __global const float* up, int n, int stride, int K, int use_silu) {
    int i = get_global_id(0);
    if (i < n) {
        for (int j = 0; j < K; j++) {
            int idx = j * stride + i;
            float g = gate[idx];
            float act;
            if (use_silu) {
                act = g / (1.0f + exp(-g));
            } else {
                float r = fmax(g, 0.0f);
                act = r * r;
            }
            gate[idx] = act * up[idx];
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
                                 __global kv_t* k_cache, __global kv_t* v_cache,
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
        k[idx]           = rk0;
        k[idx + half_hd] = rk1;
        int dst = layer_kv_off + pos * kv_dim + idx;
        k_cache[dst]           = KV_STORE(rk0);
        k_cache[dst + half_hd] = KV_STORE(rk1);
        v_cache[dst]           = KV_STORE(v[idx]);
        v_cache[dst + half_hd] = KV_STORE(v[idx + half_hd]);
    }
}

__kernel void gqa_attn_batch_sm35(__global const float* q_batch, __global const kv_t* k_cache, __global const kv_t* v_cache,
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
    float q2 = (lane + 64 < head_dim) ? qh[lane + 64] : 0.0f;
    float q3 = (lane + 96 < head_dim) ? qh[lane + 96] : 0.0f;

    float max_s = -1e30f;
    for (int t = 0; t <= pos; t++) {
        const __global kv_t* kh = k_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        float dot = 0.0f;
        if (lane < head_dim)       dot = ptx_fma(q0, KV_LOAD(kh[lane]), dot);
        if (lane + 32 < head_dim)  dot = ptx_fma(q1, KV_LOAD(kh[lane + 32]), dot);
        if (lane + 64 < head_dim)  dot = ptx_fma(q2, KV_LOAD(kh[lane + 64]), dot);
        if (lane + 96 < head_dim)  dot = ptx_fma(q3, KV_LOAD(kh[lane + 96]), dot);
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

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int t = 0; t <= pos; t++) {
        float a = ah[t] * inv_se;
        const __global kv_t* vh = v_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
        if (lane < head_dim)       o0 = ptx_fma(a, KV_LOAD(vh[lane]), o0);
        if (lane + 32 < head_dim)  o1 = ptx_fma(a, KV_LOAD(vh[lane + 32]), o1);
        if (lane + 64 < head_dim)  o2 = ptx_fma(a, KV_LOAD(vh[lane + 64]), o2);
        if (lane + 96 < head_dim)  o3 = ptx_fma(a, KV_LOAD(vh[lane + 96]), o3);
    }
    __global float* oh = out_batch + (size_t)j * q_dim + h * head_dim;
    if (lane < head_dim)       oh[lane]      = o0;
    if (lane + 32 < head_dim)  oh[lane + 32] = o1;
    if (lane + 64 < head_dim)  oh[lane + 64] = o2;
    if (lane + 96 < head_dim)  oh[lane + 96] = o3;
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
    for (int i = lid; i < n; i += 1024) {
        float v = x[i];
        ss = ptx_fma(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = smem[lane];
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrt(v / (float)n + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = smem[0];
    for (int i = lid; i < n; i += 1024) o[i] = x[i] * inv * w[i];
}

/* Fused Dual-SMX RMSNorm -> Single-Read SLM s_xn -> T2+T3 SLM LUT (eliminates act_xb round-trip & global_sync!) */
inline void mega_rmsnorm_to_t23_lut(__local float* smem, __local float* s_xn, __local float* lut2, __local float* lut3,
                                    __global const float* x, __global const float* w,
                                    int n, int ng, float eps, int lid) {
    int wid = lid >> 5;
    int lane = lid & 31;
    int pcols = ng * 5;
    float ss = 0.0f;
    for (int i = lid; i < n; i += 1024) {
        float v = x[i];
        ss = ptx_fma(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = smem[lane];
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrt(v / (float)n + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = smem[0];

    for (int i = lid; i < pcols; i += 1024) {
        s_xn[i] = (i < n) ? (x[i] * inv * w[i]) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int total_jobs = ng << 2;
    for (int job = lid; job < total_jobs; job += 1024) {
        int lg = job >> 2;
        int part = job & 3;
        int cb = lg * 5;
        if (part == 0) {
            float x0 = s_xn[cb + 0];
            float x1 = s_xn[cb + 1];
            __local float* o = lut2 + lg * 9;
            o[0] = -x0 - x1; o[1] = -x1;  o[2] = x0 - x1;
            o[3] = -x0;      o[4] = 0.0f; o[5] = x0;
            o[6] = -x0 + x1; o[7] =  x1;  o[8] = x0 + x1;
        } else {
            float x2 = s_xn[cb + 2];
            float x3 = s_xn[cb + 3];
            float x4 = s_xn[cb + 4];
            float off = (part == 1) ? -x4 : ((part == 2) ? 0.0f : x4);
            __local float* o = lut3 + lg * 27 + (part - 1) * 9;
            o[0] = (-x2 - x3) + off; o[1] = (-x3) + off; o[2] = (x2 - x3) + off;
            o[3] = (-x2)      + off; o[4] = off;         o[5] = (x2)      + off;
            o[6] = (-x2 + x3) + off; o[7] = (x3)  + off; o[8] = (x2 + x3) + off;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

/* Fused Dual-SMX RMSNorm -> Q4_0 SLM sx + sx_bias (eliminates act_xb round-trip & global_sync!) */
inline void mega_rmsnorm_to_q4_sx(__local float* smem, __local float* sx,
                                  __global const float* x, __global const float* w,
                                  int n, int pcols, float eps, int lid) {
    int wid = lid >> 5;
    int lane = lid & 31;
    float ss = 0.0f;
    for (int i = lid; i < n; i += 1024) {
        float v = x[i];
        ss = ptx_fma(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = smem[lane];
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrt(v / (float)n + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = smem[0];
    for (int c = lid; c < pcols; c += 1024) {
        sx[c] = (c < n) ? (x[c] * inv * w[c]) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int nb = pcols >> 5;
    for (int b = lid; b < nb; b += 1024) {
        float bs = 0.0f;
        int bb = b << 5;
        #pragma unroll
        for (int i = 0; i < 32; i++) bs += sx[bb + i];
        smem[b] = -8.0f * bs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

inline void mega_gemv_t158(__local float* lut2, __local float* lut3,
                           __global const uchar* qs, __global const ushort* scales,
                           __global const float* x, __global float* y,
                           int rows, int cols, int pcols, int add_res, int reuse_lut, int wg, int lid) {
    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;
    int half_r = (rows + 1) >> 1;
    int r_start = (wg == 0) ? 0 : half_r;
    int r_end   = (wg == 0) ? half_r : rows;

    if (ntiles <= 15) {
        if (!reuse_lut) {
            build_t23_lut(lut2, lut3, x, 0, ntiles * 16, cols, lid, 1024);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (int row = r_start + sub_id; row < r_end; row += 256) {
            const __global uint4* qrow = (const __global uint4*)(qs + (size_t)row * row_qbytes);
            float acc = 0.0f;
            for (int t = sub_lane; t < ntiles; t += 4) {
                uint4 v = ldg_u4(qrow + t);
                int gbase = t * 16;
                uint words[4] = { v.x, v.y, v.z, v.w };
                #pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint w = words[wi];
                    int lg = gbase + (wi << 2);
                    T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc);
                    T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc);
                    T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc);
                    T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc);
                }
            }
            acc = warp4_reduce_sum(acc);
            if (sub_lane == 0) {
                float res = acc * fp16_to_f32(scales[row]);
                y[row] = add_res ? (y[row] + res) : res;
            }
        }
        return;
    }

    /* Multi-tile fallback (ntiles > 15, e.g. Stress-110M W2: 50/50 SMX split + unconditional barriers!) */
    int max_iters = (half_r + 255) >> 8;
    for (int it = 0; it < max_iters; it++) {
        int row = r_start + it * 256 + sub_id;
        const __global uint4* qrow = (const __global uint4*)(qs + (size_t)((row < r_end) ? row : 0) * row_qbytes);
        float acc = 0.0f;
        for (int t0 = 0; t0 < ntiles; t0 += 15) {
            int nt = ntiles - t0;
            if (nt > 15) nt = 15;
            build_t23_lut(lut2, lut3, x, t0 * 16, nt * 16, cols, lid, 1024);
            barrier(CLK_LOCAL_MEM_FENCE);
            if (row < r_end) {
                for (int dt = sub_lane; dt < nt; dt += 4) {
                    uint4 v = ldg_u4(qrow + t0 + dt);
                    int gbase = dt * 16;
                    uint words[4] = { v.x, v.y, v.z, v.w };
                    #pragma unroll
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
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (row < r_end) {
            acc = warp4_reduce_sum(acc);
            if (sub_lane == 0) {
                float res = acc * fp16_to_f32(scales[row]);
                y[row] = add_res ? (y[row] + res) : res;
            }
        }
    }
}

/* Single-WG helper (ntiles <= 15, LUT already resident in SMEM): allows Wk & Wv to run concurrently on SMX0 & SMX1 */
inline void mega_gemv_t158_single_wg(__local float* lut2, __local float* lut3,
                                     __global const uchar* qs, __global const ushort* scales,
                                     __global float* y, int rows, int pcols, int lid) {
    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;
    for (int row = sub_id; row < rows; row += 256) {
        const __global uint4* qrow = (const __global uint4*)(qs + (size_t)row * row_qbytes);
        float acc = 0.0f;
        for (int t = sub_lane; t < ntiles; t += 4) {
            uint4 v = ldg_u4(qrow + t);
            int gbase = t * 16;
            uint words[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                uint w = words[wi];
                int lg = gbase + (wi << 2);
                T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc);
                T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc);
                T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc);
                T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc);
            }
        }
        acc = warp4_reduce_sum(acc);
        if (sub_lane == 0) y[row] = acc * fp16_to_f32(scales[row]);
    }
}

inline void mega_gemv_q4(__local float* sx, __local float* sx_bias,
                         __global const uint4* qs, __global const ushort* scales,
                         __global const float* x, __global float* y,
                         int rows, int cols, int pcols, int add_res, int reuse_sx, int lid, int gid) {
    int nb = pcols >> 5;
    if (!reuse_sx) {
        for (int c = lid; c < pcols; c += 1024) sx[c] = (c < cols) ? x[c] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int b = lid; b < nb; b += 1024) {
            float bs = 0.0f;
            int bb = b << 5;
            #pragma unroll
            for (int i = 0; i < 32; i++) bs += sx[bb + i];
            sx_bias[b] = -8.0f * bs;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int sub_id = gid >> 3;
    int sub_lane = gid & 7;
    int total_rows_step = 256; /* 2048 / 8 */

    for (int row = sub_id; row < rows; row += total_rows_step) {
        const __global uint4* qrow = qs + (size_t)row * nb;
        const __global ushort* srow = scales + (size_t)row * nb;
        float acc = 0.0f;
        for (int b = sub_lane; b < nb; b += 8) {
            uint4 v = ldg_u4(qrow + b);
            float d = fp16_to_f32(srow[b]);
            float bsum = sx_bias[b];
            int xbase = b << 5;
            uint words[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                uint w = words[k];
                int xb = xbase + (k << 3);
                bsum = ptx_fma((float)((w >> 0)  & 0xFu), sx[xb + 0], bsum);
                bsum = ptx_fma((float)((w >> 4)  & 0xFu), sx[xb + 1], bsum);
                bsum = ptx_fma((float)((w >> 8)  & 0xFu), sx[xb + 2], bsum);
                bsum = ptx_fma((float)((w >> 12) & 0xFu), sx[xb + 3], bsum);
                bsum = ptx_fma((float)((w >> 16) & 0xFu), sx[xb + 4], bsum);
                bsum = ptx_fma((float)((w >> 20) & 0xFu), sx[xb + 5], bsum);
                bsum = ptx_fma((float)((w >> 24) & 0xFu), sx[xb + 6], bsum);
                bsum = ptx_fma((float)((w >> 28) & 0xFu), sx[xb + 7], bsum);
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
    for (int row = wid; row < rows; row += 64) {
        const __global float* wrow = W + (size_t)row * cols;
        float acc = 0.0f;
        for (int c = lane; c < cols; c += 32) acc = ptx_fma(wrow[c], x[c], acc);
        acc = warp_reduce_sum(acc);
        if (lane == 0) y[row] = add_res ? (y[row] + acc) : acc;
    }
}

/* PowerInfer/TurboSparse Exact Gate-Driven ReLU^2 FFN Fusion + W3 Zero-Skipping (T2+T3 Split-Byte LUT, 50/50 SMX Split) */
inline void mega_ffn_gate_up_t158(__local float* lut2, __local float* lut3,
                                  __global const uchar* qs1, __global const ushort* scales1,
                                  __global const uchar* qs3, __global const ushort* scales3,
                                  __global const float* x, __global float* y,
                                  int rows, int cols, int pcols, int reuse_lut, int use_silu, int wg, int lid) {
    int lane = lid & 31;
    int sub_id = lid >> 2;
    int sub_lane = lid & 3;
    int base_lane = lane & ~3;
    int ntiles = pcols / 80;
    int row_qbytes = pcols / 5;
    int half_r = (rows + 1) >> 1;
    int r_start = (wg == 0) ? 0 : half_r;
    int r_end   = (wg == 0) ? half_r : rows;

    if (ntiles <= 15) {
        if (!reuse_lut) {
            build_t23_lut(lut2, lut3, x, 0, ntiles * 16, cols, lid, 1024);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (int row = r_start + sub_id; row < r_end; row += 256) {
            const __global uint4* qrow1 = (const __global uint4*)(qs1 + (size_t)row * row_qbytes);
            float acc1 = 0.0f;
            for (int t = sub_lane; t < ntiles; t += 4) {
                uint4 v = ldg_u4(qrow1 + t);
                int gbase = t * 16;
                uint words[4] = { v.x, v.y, v.z, v.w };
                #pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint w = words[wi];
                    int lg = gbase + (wi << 2);
                    T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc1);
                    T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc1);
                    T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc1);
                    T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc1);
                }
            }
            acc1 = warp4_reduce_sum(acc1);
            float g = (sub_lane == 0) ? (acc1 * fp16_to_f32(scales1[row])) : 0.0f;
            float g_b;
            asm volatile("shfl.idx.b32 %0, %1, %2, 31;" : "=f"(g_b) : "f"(g), "r"(base_lane));
            if (!use_silu && g_b <= 0.0f) {
                if (sub_lane == 0) y[row] = 0.0f;
            } else {
                const __global uint4* qrow3 = (const __global uint4*)(qs3 + (size_t)row * row_qbytes);
                float acc3 = 0.0f;
                for (int t = sub_lane; t < ntiles; t += 4) {
                    uint4 v = ldg_u4(qrow3 + t);
                    int gbase = t * 16;
                    uint words[4] = { v.x, v.y, v.z, v.w };
                    #pragma unroll
                    for (int wi = 0; wi < 4; wi++) {
                        uint w = words[wi];
                        int lg = gbase + (wi << 2);
                        T23_ACCUM_BYTE((w >>  0) & 0xFFu, lg + 0, lut2, lut3, acc3);
                        T23_ACCUM_BYTE((w >>  8) & 0xFFu, lg + 1, lut2, lut3, acc3);
                        T23_ACCUM_BYTE((w >> 16) & 0xFFu, lg + 2, lut2, lut3, acc3);
                        T23_ACCUM_BYTE((w >> 24) & 0xFFu, lg + 3, lut2, lut3, acc3);
                    }
                }
                acc3 = warp4_reduce_sum(acc3);
                if (sub_lane == 0) {
                    float u = acc3 * fp16_to_f32(scales3[row]);
                    float act = use_silu ? (g_b / (1.0f + exp(-g_b))) : (g_b * g_b);
                    y[row] = act * u;
                }
            }
        }
        return;
    }

    /* Multi-tile fallback (ntiles > 15, unconditional barriers) */
    int max_iters = (half_r + 255) >> 8;
    for (int it = 0; it < max_iters; it++) {
        int row = r_start + it * 256 + sub_id;
        const __global uint4* qrow1 = (const __global uint4*)(qs1 + (size_t)((row < r_end) ? row : 0) * row_qbytes);
        float acc1 = 0.0f;
        for (int t0 = 0; t0 < ntiles; t0 += 15) {
            int nt = ntiles - t0;
            if (nt > 15) nt = 15;
            build_t23_lut(lut2, lut3, x, t0 * 16, nt * 16, cols, lid, 1024);
            barrier(CLK_LOCAL_MEM_FENCE);
            if (row < r_end) {
                for (int dt = sub_lane; dt < nt; dt += 4) {
                    uint4 v = ldg_u4(qrow1 + t0 + dt);
                    int gbase = dt * 16;
                    uint words[4] = { v.x, v.y, v.z, v.w };
                    #pragma unroll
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
        float g_b = 0.0f;
        if (row < r_end) {
            acc1 = warp4_reduce_sum(acc1);
            float g = (sub_lane == 0) ? (acc1 * fp16_to_f32(scales1[row])) : 0.0f;
            asm volatile("shfl.idx.b32 %0, %1, %2, 31;" : "=f"(g_b) : "f"(g), "r"(base_lane));
        }

        const __global uint4* qrow3 = (const __global uint4*)(qs3 + (size_t)((row < r_end) ? row : 0) * row_qbytes);
        float acc3 = 0.0f;
        for (int t0 = 0; t0 < ntiles; t0 += 15) {
            int nt = ntiles - t0;
            if (nt > 15) nt = 15;
            build_t23_lut(lut2, lut3, x, t0 * 16, nt * 16, cols, lid, 1024);
            barrier(CLK_LOCAL_MEM_FENCE);
            if (row < r_end && (use_silu || g_b > 0.0f)) {
                for (int dt = sub_lane; dt < nt; dt += 4) {
                    uint4 v = ldg_u4(qrow3 + t0 + dt);
                    int gbase = dt * 16;
                    uint words[4] = { v.x, v.y, v.z, v.w };
                    #pragma unroll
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
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (row < r_end && sub_lane == 0) {
            if (!use_silu && g_b <= 0.0f) {
                y[row] = 0.0f;
            } else {
                float act = use_silu ? (g_b / (1.0f + exp(-g_b))) : (g_b * g_b);
                y[row] = act * (acc3 * fp16_to_f32(scales3[row]));
            }
        }
    }
}

inline void mega_ffn_gate_up_q4(__local float* sx, __local float* sx_bias,
                                __global const uint4* qs1, __global const ushort* scales1,
                                __global const uint4* qs3, __global const ushort* scales3,
                                __global const float* x, __global float* y,
                                int rows, int cols, int pcols, int reuse_sx, int use_silu, int lid, int gid) {
    int nb = pcols >> 5;
    if (!reuse_sx) {
        for (int c = lid; c < pcols; c += 1024) sx[c] = (c < cols) ? x[c] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int b = lid; b < nb; b += 1024) {
            float bs = 0.0f;
            int bb = b << 5;
            #pragma unroll
            for (int i = 0; i < 32; i++) bs += sx[bb + i];
            sx_bias[b] = -8.0f * bs;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int sub_id = gid >> 3;
    int sub_lane = gid & 7;
    int base_lane = (lid & 31) & ~7;
    int total_rows_step = 256;

    for (int row = sub_id; row < rows; row += total_rows_step) {
        const __global uint4* qrow1 = qs1 + (size_t)row * nb;
        const __global ushort* srow1 = scales1 + (size_t)row * nb;
        float acc1 = 0.0f;
        for (int b = sub_lane; b < nb; b += 8) {
            uint4 v = ldg_u4(qrow1 + b);
            float d = fp16_to_f32(srow1[b]);
            float bsum = sx_bias[b];
            int xbase = b << 5;
            uint words[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                uint w = words[k];
                int xb = xbase + (k << 3);
                bsum = ptx_fma((float)((w >> 0)  & 0xFu), sx[xb + 0], bsum);
                bsum = ptx_fma((float)((w >> 4)  & 0xFu), sx[xb + 1], bsum);
                bsum = ptx_fma((float)((w >> 8)  & 0xFu), sx[xb + 2], bsum);
                bsum = ptx_fma((float)((w >> 12) & 0xFu), sx[xb + 3], bsum);
                bsum = ptx_fma((float)((w >> 16) & 0xFu), sx[xb + 4], bsum);
                bsum = ptx_fma((float)((w >> 20) & 0xFu), sx[xb + 5], bsum);
                bsum = ptx_fma((float)((w >> 24) & 0xFu), sx[xb + 6], bsum);
                bsum = ptx_fma((float)((w >> 28) & 0xFu), sx[xb + 7], bsum);
            }
            acc1 = ptx_fma(bsum, d, acc1);
        }
        acc1 = warp8_reduce_sum(acc1);
        float g_b;
        asm volatile("shfl.idx.b32 %0, %1, %2, 31;" : "=f"(g_b) : "f"(acc1), "r"(base_lane));
        if (!use_silu && g_b <= 0.0f) {
            if (sub_lane == 0) y[row] = 0.0f;
        } else {
            const __global uint4* qrow3 = qs3 + (size_t)row * nb;
            const __global ushort* srow3 = scales3 + (size_t)row * nb;
            float acc3 = 0.0f;
            for (int b = sub_lane; b < nb; b += 8) {
                uint4 v = ldg_u4(qrow3 + b);
                float d = fp16_to_f32(srow3[b]);
                float bsum = sx_bias[b];
                int xbase = b << 5;
                uint words[4] = { v.x, v.y, v.z, v.w };
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    uint w = words[k];
                    int xb = xbase + (k << 3);
                    bsum = ptx_fma((float)((w >> 0)  & 0xFu), sx[xb + 0], bsum);
                    bsum = ptx_fma((float)((w >> 4)  & 0xFu), sx[xb + 1], bsum);
                    bsum = ptx_fma((float)((w >> 8)  & 0xFu), sx[xb + 2], bsum);
                    bsum = ptx_fma((float)((w >> 12) & 0xFu), sx[xb + 3], bsum);
                    bsum = ptx_fma((float)((w >> 16) & 0xFu), sx[xb + 4], bsum);
                    bsum = ptx_fma((float)((w >> 20) & 0xFu), sx[xb + 5], bsum);
                    bsum = ptx_fma((float)((w >> 24) & 0xFu), sx[xb + 6], bsum);
                    bsum = ptx_fma((float)((w >> 28) & 0xFu), sx[xb + 7], bsum);
                }
                acc3 = ptx_fma(bsum, d, acc3);
            }
            acc3 = warp8_reduce_sum(acc3);
            if (sub_lane == 0) {
                float act = use_silu ? (g_b / (1.0f + exp(-g_b))) : (g_b * g_b);
                y[row] = act * acc3;
            }
        }
    }
}

inline void mega_ffn_gate_up_fp32(__global const float* W1, __global const float* W3,
                                  __global const float* x, __global float* y,
                                  int rows, int cols, int use_silu, int gid) {
    int wid = gid >> 5;
    int lane = gid & 31;
    for (int row = wid; row < rows; row += 64) {
        const __global float* w1row = W1 + (size_t)row * cols;
        float acc1 = 0.0f;
        for (int c = lane; c < cols; c += 32) acc1 = ptx_fma(w1row[c], x[c], acc1);
        acc1 = warp_reduce_sum(acc1);
        float g_b;
        asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(g_b) : "f"(acc1));
        if (!use_silu && g_b <= 0.0f) {
            if (lane == 0) y[row] = 0.0f;
        } else {
            const __global float* w3row = W3 + (size_t)row * cols;
            float acc3 = 0.0f;
            for (int c = lane; c < cols; c += 32) acc3 = ptx_fma(w3row[c], x[c], acc3);
            acc3 = warp_reduce_sum(acc3);
            if (lane == 0) {
                float act = use_silu ? (g_b / (1.0f + exp(-g_b))) : (g_b * g_b);
                y[row] = act * acc3;
            }
        }
    }
}

/* Dual-SMX Zero-Global-Barrier RoPE + KV Cache + Split-K SLM FlashDecoding (runs on BOTH wg == 0 & wg == 1) */
inline void mega_rope_attn_flash(__local float* ah_pool,
                                 __global float* act_q, __global const float* act_k, __global const float* act_v,
                                 __global kv_t* k_cache, __global kv_t* v_cache, __global float* act_xb2,
                                 __global const float* rope_cos, __global const float* rope_sin,
                                 int pos, int n_heads, int n_kv_heads, int head_dim, int max_seq,
                                 int layer_kv_off, float inv_sqrt_hd, int arch_flags, int layer_idx, float rms_eps,
                                 int wg, int lid) {
    int kv_dim  = n_kv_heads * head_dim;
    int kv_mul  = n_heads / n_kv_heads;
    int half_hd = head_dim >> 1;

    __local float* s_kpos = ah_pool;
    __local float* s_vpos = ah_pool + kv_dim;
    __local float* s_m    = ah_pool + 2 * kv_dim;
    __local float* s_l    = ah_pool + 2 * kv_dim + 32;
    __local float* s_o    = ah_pool + 2 * kv_dim + 64;

    int h_mid    = (n_heads + 1) >> 1;
    int h_start  = (wg == 0) ? 0 : h_mid;
    int h_end    = (wg == 0) ? h_mid : n_heads;
    int wg_heads = h_end - h_start;

    if (lid < wg_heads * half_hd) {
        int lh  = lid / half_hd;
        int i   = lid - lh * half_hd;
        float c = rope_cos[pos * half_hd + i];
        float s = rope_sin[pos * half_hd + i];
        int idx = (h_start + lh) * head_dim + i;
        float q0 = act_q[idx], q1 = act_q[idx + half_hd];
        act_q[idx]           = q0 * c - q1 * s;
        act_q[idx + half_hd] = q0 * s + q1 * c;
    }
    if (lid < n_kv_heads * half_hd) {
        int h   = lid / half_hd;
        int i   = lid - h * half_hd;
        float c = rope_cos[pos * half_hd + i];
        float s = rope_sin[pos * half_hd + i];
        int idx = h * head_dim + i;
        float k0 = act_k[idx], k1 = act_k[idx + half_hd];
        s_kpos[idx]           = k0 * c - k1 * s;
        s_kpos[idx + half_hd] = k0 * s + k1 * c;
        float v0 = act_v[idx], v1 = act_v[idx + half_hd];
        if ((arch_flags & 2) && layer_idx > 0) {
            int dst0 = pos * kv_dim + idx;
            v0 = 0.5f * (v0 + KV_LOAD(v_cache[dst0]));
            v1 = 0.5f * (v1 + KV_LOAD(v_cache[dst0 + half_hd]));
        }
        s_vpos[idx]           = v0;
        s_vpos[idx + half_hd] = v1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (arch_flags & 1) {
        int qk_warp = lid >> 5;
        int qk_lane = lid & 31;
        if (qk_warp < wg_heads) {
            __global float* qh = act_q + (h_start + qk_warp) * head_dim;
            float q0 = (qk_lane < head_dim) ? qh[qk_lane] : 0.0f;
            float q1 = (qk_lane + 32 < head_dim) ? qh[qk_lane + 32] : 0.0f;
            float ssq = warp_reduce_sum(q0 * q0 + q1 * q1);
            float bssq;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bssq) : "f"(ssq));
            float iq = rsqrt(bssq / (float)head_dim + rms_eps);
            if (qk_lane < head_dim)      qh[qk_lane]      = q0 * iq;
            if (qk_lane + 32 < head_dim) qh[qk_lane + 32] = q1 * iq;
        }
        if (qk_warp < n_kv_heads) {
            __local float* kc = s_kpos + qk_warp * head_dim;
            float k0 = (qk_lane < head_dim) ? kc[qk_lane] : 0.0f;
            float k1 = (qk_lane + 32 < head_dim) ? kc[qk_lane + 32] : 0.0f;
            float ssk = warp_reduce_sum(k0 * k0 + k1 * k1);
            float bssk;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bssk) : "f"(ssk));
            float ik = rsqrt(bssk / (float)head_dim + rms_eps);
            if (qk_lane < head_dim)      kc[qk_lane]      = k0 * ik;
            if (qk_lane + 32 < head_dim) kc[qk_lane + 32] = k1 * ik;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid < kv_dim) {
        kv_t kq = KV_STORE(s_kpos[lid]);
        kv_t vq = KV_STORE(s_vpos[lid]);
        s_kpos[lid] = KV_LOAD(kq);
        s_vpos[lid] = KV_LOAD(vq);
        if (wg == 0) {
            int dst = layer_kv_off + pos * kv_dim + lid;
            k_cache[dst] = kq;
            v_cache[dst] = vq;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    (void)max_seq;
    if (wg_heads <= 0) return;

    int splits = 1;
    if (pos >= 16) {
        splits = 32 / wg_heads;
        int lim = (pos + 1 + 7) >> 3;
        if (splits > lim) splits = lim;
        if (splits < 1) splits = 1;
    }

    int warp_id = lid >> 5;
    int lane    = lid & 31;
    int lh      = warp_id / splits;
    int sp      = warp_id - lh * splits;

    if (lh < wg_heads) {
        int h   = h_start + lh;
        int kvh = h / kv_mul;
        const __global float* qh = act_q + h * head_dim;
        float q0 = (lane < head_dim) ? qh[lane] : 0.0f;
        float q1 = (lane + 32 < head_dim) ? qh[lane + 32] : 0.0f;

        int total_t = pos + 1;
        int chunk   = (total_t + splits - 1) / splits;
        int t_start = sp * chunk;
        int t_end   = t_start + chunk;
        if (t_end > total_t) t_end = total_t;

        float m = -1e30f, l_sum = 0.0f, o0 = 0.0f, o1 = 0.0f;
        for (int t = t_start; t < t_end; t++) {
            float k0, k1, v0, v1;
            if (t < pos) {
                int koff = layer_kv_off + t * kv_dim + kvh * head_dim;
                k0 = (lane < head_dim)      ? KV_LOAD(k_cache[koff + lane])      : 0.0f;
                k1 = (lane + 32 < head_dim) ? KV_LOAD(k_cache[koff + lane + 32]) : 0.0f;
                v0 = (lane < head_dim)      ? KV_LOAD(v_cache[koff + lane])      : 0.0f;
                v1 = (lane + 32 < head_dim) ? KV_LOAD(v_cache[koff + lane + 32]) : 0.0f;
            } else {
                int koff = kvh * head_dim;
                k0 = (lane < head_dim)      ? s_kpos[koff + lane]      : 0.0f;
                k1 = (lane + 32 < head_dim) ? s_kpos[koff + lane + 32] : 0.0f;
                v0 = (lane < head_dim)      ? s_vpos[koff + lane]      : 0.0f;
                v1 = (lane + 32 < head_dim) ? s_vpos[koff + lane + 32] : 0.0f;
            }
            float dot = ptx_fma(q0, k0, ptx_fma(q1, k1, 0.0f));
            dot = warp_reduce_sum(dot) * inv_sqrt_hd;
            float bcast;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast) : "f"(dot));
            dot = bcast;
            if (t == t_start) {
                m = dot;
                l_sum = 1.0f;
                o0 = v0;
                o1 = v1;
            } else {
                float nm = fmax(m, dot);
                float so = exp(m - nm);
                float p  = exp(dot - nm);
                l_sum = l_sum * so + p;
                o0 = ptx_fma(p, v0, o0 * so);
                o1 = ptx_fma(p, v1, o1 * so);
                m = nm;
            }
        }

        if (splits == 1) {
            float inv_se = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            __global float* oh = act_xb2 + h * head_dim;
            if (lane < head_dim)      oh[lane]      = o0 * inv_se;
            if (lane + 32 < head_dim) oh[lane + 32] = o1 * inv_se;
        } else {
            if (lane == 0) {
                s_m[warp_id] = m;
                s_l[warp_id] = l_sum;
            }
            if (lane < head_dim)      s_o[warp_id * head_dim + lane]      = o0;
            if (lane + 32 < head_dim) s_o[warp_id * head_dim + lane + 32] = o1;
        }
    }

    if (splits > 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lh < wg_heads && sp == 0) {
            int h = h_start + lh;
            float gm = -1e30f, gl = 0.0f, go0 = 0.0f, go1 = 0.0f;
            for (int s = 0; s < splits; s++) {
                int w = lh * splits + s;
                float wl = s_l[w];
                if (wl <= 0.0f) continue;
                float wm  = s_m[w];
                float wo0 = (lane < head_dim)      ? s_o[w * head_dim + lane]      : 0.0f;
                float wo1 = (lane + 32 < head_dim) ? s_o[w * head_dim + lane + 32] : 0.0f;
                if (gl == 0.0f) {
                    gm = wm; gl = wl; go0 = wo0; go1 = wo1;
                } else {
                    float nm = fmax(gm, wm);
                    float s0 = exp(gm - nm);
                    float s1 = exp(wm - nm);
                    gl  = gl * s0 + wl * s1;
                    go0 = go0 * s0 + wo0 * s1;
                    go1 = go1 * s0 + wo1 * s1;
                    gm  = nm;
                }
            }
            float inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            __global float* oh = act_xb2 + h * head_dim;
            if (lane < head_dim)      oh[lane]      = go0 * inv_gl;
            if (lane + 32 < head_dim) oh[lane + 32] = go1 * inv_gl;
        }
    }
}

/* Global-scratch fallback RoPE + GQA Attention (for large n_heads / max_seq outside SLM pool) */
inline void mega_rope_attn_global(__global float* act_q, __global const float* act_k, __global const float* act_v,
                                  __global kv_t* k_cache, __global kv_t* v_cache, __global float* act_xb2,
                                  __global float* att_scratch, __global const float* rope_cos, __global const float* rope_sin,
                                  int pos, int n_heads, int n_kv_heads, int head_dim, int max_seq,
                                  int layer_kv_off, float inv_sqrt_hd, int arch_flags, int layer_idx, float rms_eps, int gid, int lid,
                                  __global volatile int* bar_cnt, __global volatile int* bar_gen, int* local_gen) {
    int kv_dim  = n_kv_heads * head_dim;
    int kv_mul  = n_heads / n_kv_heads;
    int half_hd = head_dim >> 1;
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
        k_cache[dst]           = KV_STORE(rk0);
        k_cache[dst + half_hd] = KV_STORE(rk1);
        float v0 = act_v[idx], v1 = act_v[idx + half_hd];
        if ((arch_flags & 2) && layer_idx > 0) {
            int dst0 = pos * kv_dim + idx;
            v0 = 0.5f * (v0 + KV_LOAD(v_cache[dst0]));
            v1 = 0.5f * (v1 + KV_LOAD(v_cache[dst0 + half_hd]));
        }
        v_cache[dst]           = KV_STORE(v0);
        v_cache[dst + half_hd] = KV_STORE(v1);
    }
    global_sync(bar_cnt, bar_gen, lid, local_gen);

    if (arch_flags & 1) {
        int qk_warp = gid >> 5;
        int qk_lane = gid & 31;
        if (qk_warp < n_heads) {
            __global float* qh = act_q + qk_warp * head_dim;
            float q0 = (qk_lane < head_dim) ? qh[qk_lane] : 0.0f;
            float q1 = (qk_lane + 32 < head_dim) ? qh[qk_lane + 32] : 0.0f;
            float ssq = warp_reduce_sum(q0 * q0 + q1 * q1);
            float bssq;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bssq) : "f"(ssq));
            float iq = rsqrt(bssq / (float)head_dim + rms_eps);
            if (qk_lane < head_dim)      qh[qk_lane]      = q0 * iq;
            if (qk_lane + 32 < head_dim) qh[qk_lane + 32] = q1 * iq;
        }
        if (qk_warp < n_kv_heads) {
            __global kv_t* kc = k_cache + layer_kv_off + pos * kv_dim + qk_warp * head_dim;
            float k0 = (qk_lane < head_dim) ? KV_LOAD(kc[qk_lane]) : 0.0f;
            float k1 = (qk_lane + 32 < head_dim) ? KV_LOAD(kc[qk_lane + 32]) : 0.0f;
            float ssk = warp_reduce_sum(k0 * k0 + k1 * k1);
            float bssk;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bssk) : "f"(ssk));
            float ik = rsqrt(bssk / (float)head_dim + rms_eps);
            if (qk_lane < head_dim)      kc[qk_lane]      = KV_STORE(k0 * ik);
            if (qk_lane + 32 < head_dim) kc[qk_lane + 32] = KV_STORE(k1 * ik);
        }
        global_sync(bar_cnt, bar_gen, lid, local_gen);
    }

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
            const __global kv_t* kh = k_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
            float dot = 0.0f;
            if (lane < head_dim)      dot = ptx_fma(q0, KV_LOAD(kh[lane]), dot);
            if (lane + 32 < head_dim) dot = ptx_fma(q1, KV_LOAD(kh[lane + 32]), dot);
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
            const __global kv_t* vh = v_cache + layer_kv_off + t * kv_dim + kvh * head_dim;
            if (lane < head_dim)      o0 = ptx_fma(a, KV_LOAD(vh[lane]), o0);
            if (lane + 32 < head_dim) o1 = ptx_fma(a, KV_LOAD(vh[lane + 32]), o1);
        }
        __global float* oh = act_xb2 + h * head_dim;
        if (lane < head_dim)      oh[lane]      = o0;
        if (lane + 32 < head_dim) oh[lane + 32] = o1;
    }
    global_sync(bar_cnt, bar_gen, lid, local_gen);
}

inline void mega_argmax_wg0(__local float* smem, __global const float* logits, __global volatile int* out_tok, int vocab_size, int lid) {
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float* sval = smem;
    __local int*   sidx = (__local int*)(smem + 32);
    float bv = -1e30f; int bi = 0;
    for (int i = lid; i < vocab_size; i += 1024) {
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
        float v = sval[lane];
        int   i = sidx[lane];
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

/* Specialized Zero-Spill Persistent 2-SMX Megakernel: T158 Ternary (Multi-Step + Sparse W2^T) */
__kernel void gk208_megakernel_t158(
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
    __local float lut2[240 * 9];   /* 8.44 KB */
    __local float lut3[240 * 27];  /* 25.31 KB (also holds ah[h*max_seq] during Attention) */
    __local float s_xn[1200];      /* 4.69 KB single-read RMSNorm buffer */
    __local float smem[64];        /* 256 B reduction buffer */
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int gid = get_global_id(0);
    int local_gen = atom_add((__global int*)bar_gen, 0);
    (void)act_hb2;

    int q_dim   = n_heads * head_dim;
    int kv_dim  = n_kv_heads * head_dim;
    int half_hd = head_dim >> 1;
    int p_d  = ((d_model + 79) / 80) * 80;
    int p_q  = ((q_dim + 79) / 80) * 80;
    int p_ff = ((d_ff + 79) / 80) * 80;
    float inv_sqrt_hd = rsqrt((float)head_dim);

    int is_prefill = (n_steps < 0);
    int total_steps = is_prefill ? (-n_steps) : n_steps;
    int cur_tok = is_prefill ? out_tok[0] : token;
    for (int step = 0; step < total_steps; step++) {
        int cur_pos = pos + step;
        for (int i = gid; i < d_model; i += 2048) act_x[i] = token_emb[(size_t)cur_tok * d_model + i];
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        for (int l = 0; l < n_layers; l++) {
            __global const int* M = layer_meta + l * 18;

            if (p_d <= 1200) {
                mega_rmsnorm_to_t23_lut(smem, s_xn, lut2, lut3, act_x, all_norms + M[0], d_model, p_d / 5, rms_eps, lid);
                mega_gemv_t158(lut2, lut3, all_qs + M[2], all_scales + M[9], act_xb, act_q, q_dim, d_model, p_d, 0, 1, wg, lid);
                if (wg == 0) mega_gemv_t158_single_wg(lut2, lut3, all_qs + M[3], all_scales + M[10], act_k, kv_dim, p_d, lid);
                else         mega_gemv_t158_single_wg(lut2, lut3, all_qs + M[4], all_scales + M[11], act_v, kv_dim, p_d, lid);
            } else {
                if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + M[0], act_xb, d_model, rms_eps, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
                mega_gemv_t158(lut2, lut3, all_qs + M[2], all_scales + M[9],  act_xb, act_q, q_dim,  d_model, p_d, 0, 0, wg, lid);
                mega_gemv_t158(lut2, lut3, all_qs + M[3], all_scales + M[10], act_xb, act_k, kv_dim, d_model, p_d, 0, 0, wg, lid);
                mega_gemv_t158(lut2, lut3, all_qs + M[4], all_scales + M[11], act_xb, act_v, kv_dim, d_model, p_d, 0, 0, wg, lid);
            }
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            int layer_kv_off = l * max_seq * kv_dim;
            if (n_heads <= 32 && head_dim <= 64 && 2 * kv_dim + 64 + 32 * head_dim <= 240 * 27) {
                mega_rope_attn_flash(lut3, act_q, act_k, act_v, k_cache, v_cache, act_xb2,
                                     rope_cos, rope_sin, cur_pos, n_heads, n_kv_heads, head_dim, max_seq,
                                     layer_kv_off, inv_sqrt_hd, arch_flags, l, rms_eps, wg, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
            } else {
                mega_rope_attn_global(act_q, act_k, act_v, k_cache, v_cache, act_xb2, att_scratch,
                                      rope_cos, rope_sin, cur_pos, n_heads, n_kv_heads, head_dim, max_seq,
                                      layer_kv_off, inv_sqrt_hd, arch_flags, l, rms_eps, gid, lid, bar_cnt, bar_gen, &local_gen);
            }

            if (M[16] >= 0) {
                if (wg == 0) mega_rmsnorm(smem, act_xb2, all_norms + M[16], act_xb2, q_dim, rms_eps, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
            }
            mega_gemv_t158(lut2, lut3, all_qs + M[5], all_scales + M[12], act_xb2, act_x, d_model, q_dim, p_q, 1, 0, wg, lid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            if (p_d <= 1200) {
                mega_rmsnorm_to_t23_lut(smem, s_xn, lut2, lut3, act_x, all_norms + M[1], d_model, p_d / 5, rms_eps, lid);
                mega_ffn_gate_up_t158(lut2, lut3, all_qs + M[6], all_scales + M[13], all_qs + M[7], all_scales + M[14],
                                      act_xb, act_hb, d_ff, d_model, p_d, 1, (arch_flags & 8) ? 1 : 0, wg, lid);
            } else {
                if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + M[1], act_xb, d_model, rms_eps, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
                mega_ffn_gate_up_t158(lut2, lut3, all_qs + M[6], all_scales + M[13], all_qs + M[7], all_scales + M[14],
                                      act_xb, act_hb, d_ff, d_model, p_d, 0, (arch_flags & 8) ? 1 : 0, wg, lid);
            }
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            if (M[17] >= 0) {
                if (wg == 0) mega_rmsnorm(smem, act_hb, all_norms + M[17], act_hb, d_ff, rms_eps, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
            }
            mega_gemv_t158(lut2, lut3, all_qs + M[8], all_scales + M[15], act_hb, act_x, d_model, d_ff, p_ff, 1, 0, wg, lid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
        }

        if (is_prefill) {
            if (step + 1 < total_steps) cur_tok = out_tok[step + 1];
            continue;
        }

        if (p_d <= 1200) {
            mega_rmsnorm_to_t23_lut(smem, s_xn, lut2, lut3, act_x, all_norms + rms_final_off, d_model, p_d / 5, rms_eps, lid);
            mega_gemv_t158(lut2, lut3, all_qs + lm_qoff_bytes, all_scales + lm_soff, act_xb, logits, vocab_size, d_model, p_d, 0, 1, wg, lid);
        } else {
            if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + rms_final_off, act_xb, d_model, rms_eps, lid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
            mega_gemv_t158(lut2, lut3, all_qs + lm_qoff_bytes, all_scales + lm_soff, act_xb, logits, vocab_size, d_model, p_d, 0, 0, wg, lid);
        }
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        if (arch_flags & 4) {
            for (int i = gid; i < vocab_size; i += 2048) logits[i] = 30.0f * tanh(logits[i] / 30.0f);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
        }
        if (wg == 0) mega_argmax_wg0(smem, logits, out_tok + step, vocab_size, lid);
        if (step + 1 < total_steps) {
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
            cur_tok = out_tok[step];
        }
    }
}

/* Specialized Zero-Spill Persistent 2-SMX Megakernel: Q4_0 */
__kernel void gk208_megakernel_q4(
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
    __local float sx[2560];
    __local float smem[64];
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int gid = get_global_id(0);
    int local_gen = atom_add((__global int*)bar_gen, 0);
    (void)act_hb2;

    int q_dim   = n_heads * head_dim;
    int kv_dim  = n_kv_heads * head_dim;
    int half_hd = head_dim >> 1;
    int p_d  = (d_model + 31) & ~31;
    int p_q  = (q_dim + 31) & ~31;
    int p_ff = (d_ff + 31) & ~31;
    float inv_sqrt_hd = rsqrt((float)head_dim);

    int is_prefill = (n_steps < 0);
    int total_steps = is_prefill ? (-n_steps) : n_steps;
    int cur_tok = is_prefill ? out_tok[0] : token;
    for (int step = 0; step < total_steps; step++) {
        int cur_pos = pos + step;
        for (int i = gid; i < d_model; i += 2048) act_x[i] = token_emb[(size_t)cur_tok * d_model + i];
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        for (int l = 0; l < n_layers; l++) {
            __global const int* M = layer_meta + l * 18;

            if (p_d <= 2048) {
                mega_rmsnorm_to_q4_sx(smem, sx, act_x, all_norms + M[0], d_model, p_d, rms_eps, lid);
                mega_gemv_q4(sx, smem, (const __global uint4*)(all_qs + M[2]), all_scales + M[9],  act_xb, act_q, q_dim,  d_model, p_d, 0, 1, lid, gid);
                mega_gemv_q4(sx, smem, (const __global uint4*)(all_qs + M[3]), all_scales + M[10], act_xb, act_k, kv_dim, d_model, p_d, 0, 1, lid, gid);
                mega_gemv_q4(sx, smem, (const __global uint4*)(all_qs + M[4]), all_scales + M[11], act_xb, act_v, kv_dim, d_model, p_d, 0, 1, lid, gid);
            } else {
                if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + M[0], act_xb, d_model, rms_eps, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
                mega_gemv_q4(sx, smem, (const __global uint4*)(all_qs + M[2]), all_scales + M[9],  act_xb, act_q, q_dim,  d_model, p_d, 0, 0, lid, gid);
                mega_gemv_q4(sx, smem, (const __global uint4*)(all_qs + M[3]), all_scales + M[10], act_xb, act_k, kv_dim, d_model, p_d, 0, 0, lid, gid);
                mega_gemv_q4(sx, smem, (const __global uint4*)(all_qs + M[4]), all_scales + M[11], act_xb, act_v, kv_dim, d_model, p_d, 0, 0, lid, gid);
            }
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            int layer_kv_off = l * max_seq * kv_dim;
            if (n_heads <= 32 && head_dim <= 64 && 2 * kv_dim + 64 + 32 * head_dim <= 2560) {
                mega_rope_attn_flash(sx, act_q, act_k, act_v, k_cache, v_cache, act_xb2,
                                     rope_cos, rope_sin, cur_pos, n_heads, n_kv_heads, head_dim, max_seq,
                                     layer_kv_off, inv_sqrt_hd, arch_flags, l, rms_eps, wg, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
            } else {
                mega_rope_attn_global(act_q, act_k, act_v, k_cache, v_cache, act_xb2, att_scratch,
                                      rope_cos, rope_sin, cur_pos, n_heads, n_kv_heads, head_dim, max_seq,
                                      layer_kv_off, inv_sqrt_hd, arch_flags, l, rms_eps, gid, lid, bar_cnt, bar_gen, &local_gen);
            }

            if (M[16] >= 0) {
                if (wg == 0) mega_rmsnorm(smem, act_xb2, all_norms + M[16], act_xb2, q_dim, rms_eps, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
            }
            mega_gemv_q4(sx, smem, (const __global uint4*)(all_qs + M[5]), all_scales + M[12], act_xb2, act_x, d_model, q_dim, p_q, 1, 0, lid, gid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            if (p_d <= 2048) {
                mega_rmsnorm_to_q4_sx(smem, sx, act_x, all_norms + M[1], d_model, p_d, rms_eps, lid);
                mega_ffn_gate_up_q4(sx, smem, (const __global uint4*)(all_qs + M[6]), all_scales + M[13],
                                    (const __global uint4*)(all_qs + M[7]), all_scales + M[14],
                                    act_xb, act_hb, d_ff, d_model, p_d, 1, (arch_flags & 8) ? 1 : 0, lid, gid);
            } else {
                if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + M[1], act_xb, d_model, rms_eps, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
                mega_ffn_gate_up_q4(sx, smem, (const __global uint4*)(all_qs + M[6]), all_scales + M[13],
                                    (const __global uint4*)(all_qs + M[7]), all_scales + M[14],
                                    act_xb, act_hb, d_ff, d_model, p_d, 0, (arch_flags & 8) ? 1 : 0, lid, gid);
            }
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            if (M[17] >= 0) {
                if (wg == 0) mega_rmsnorm(smem, act_hb, all_norms + M[17], act_hb, d_ff, rms_eps, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
            }
            mega_gemv_q4(sx, smem, (const __global uint4*)(all_qs + M[8]), all_scales + M[15], act_hb, act_x, d_model, d_ff, p_ff, 1, 0, lid, gid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
        }

        if (is_prefill) {
            if (step + 1 < total_steps) cur_tok = out_tok[step + 1];
            continue;
        }

        if (p_d <= 2048) {
            mega_rmsnorm_to_q4_sx(smem, sx, act_x, all_norms + rms_final_off, d_model, p_d, rms_eps, lid);
            mega_gemv_q4(sx, smem, (const __global uint4*)(all_qs + lm_qoff_bytes), all_scales + lm_soff, act_xb, logits, vocab_size, d_model, p_d, 0, 1, lid, gid);
        } else {
            if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + rms_final_off, act_xb, d_model, rms_eps, lid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
            mega_gemv_q4(sx, smem, (const __global uint4*)(all_qs + lm_qoff_bytes), all_scales + lm_soff, act_xb, logits, vocab_size, d_model, p_d, 0, 0, lid, gid);
        }
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        if (arch_flags & 4) {
            for (int i = gid; i < vocab_size; i += 2048) logits[i] = 30.0f * tanh(logits[i] / 30.0f);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
        }
        if (wg == 0) mega_argmax_wg0(smem, logits, out_tok + step, vocab_size, lid);
        if (step + 1 < n_steps) {
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
            cur_tok = out_tok[step];
        }
    }
}

/* Specialized Zero-Spill Persistent 2-SMX Megakernel: FP32 */
__kernel void gk208_megakernel_fp32(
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
    __local float s_att[2560];
    __local float smem[64];
    int lid = get_local_id(0);
    int wg  = get_group_id(0);
    int gid = get_global_id(0);
    int local_gen = atom_add((__global int*)bar_gen, 0);
    (void)all_scales; (void)act_hb2; (void)lm_soff;

    int q_dim   = n_heads * head_dim;
    int kv_dim  = n_kv_heads * head_dim;
    int half_hd = head_dim >> 1;
    float inv_sqrt_hd = rsqrt((float)head_dim);

    int is_prefill = (n_steps < 0);
    int total_steps = is_prefill ? (-n_steps) : n_steps;
    int cur_tok = is_prefill ? out_tok[0] : token;
    for (int step = 0; step < total_steps; step++) {
        int cur_pos = pos + step;
        for (int i = gid; i < d_model; i += 2048) act_x[i] = token_emb[(size_t)cur_tok * d_model + i];
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        for (int l = 0; l < n_layers; l++) {
            __global const int* M = layer_meta + l * 18;

            if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + M[0], act_xb, d_model, rms_eps, lid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            mega_gemv_fp32((const __global float*)(all_qs + M[2]), act_xb, act_q, q_dim,  d_model, 0, gid);
            mega_gemv_fp32((const __global float*)(all_qs + M[3]), act_xb, act_k, kv_dim, d_model, 0, gid);
            mega_gemv_fp32((const __global float*)(all_qs + M[4]), act_xb, act_v, kv_dim, d_model, 0, gid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            int layer_kv_off = l * max_seq * kv_dim;
            if (n_heads <= 32 && head_dim <= 64 && 2 * kv_dim + 64 + 32 * head_dim <= 2560) {
                mega_rope_attn_flash(s_att, act_q, act_k, act_v, k_cache, v_cache, act_xb2,
                                     rope_cos, rope_sin, cur_pos, n_heads, n_kv_heads, head_dim, max_seq,
                                     layer_kv_off, inv_sqrt_hd, arch_flags, l, rms_eps, wg, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
            } else {
                mega_rope_attn_global(act_q, act_k, act_v, k_cache, v_cache, act_xb2, att_scratch,
                                      rope_cos, rope_sin, cur_pos, n_heads, n_kv_heads, head_dim, max_seq,
                                      layer_kv_off, inv_sqrt_hd, arch_flags, l, rms_eps, gid, lid, bar_cnt, bar_gen, &local_gen);
            }

            if (M[16] >= 0) {
                if (wg == 0) mega_rmsnorm(smem, act_xb2, all_norms + M[16], act_xb2, q_dim, rms_eps, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
            }
            mega_gemv_fp32((const __global float*)(all_qs + M[5]), act_xb2, act_x, d_model, q_dim, 1, gid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + M[1], act_xb, d_model, rms_eps, lid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            mega_ffn_gate_up_fp32((const __global float*)(all_qs + M[6]), (const __global float*)(all_qs + M[7]),
                                  act_xb, act_hb, d_ff, d_model, (arch_flags & 8) ? 1 : 0, gid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);

            if (M[17] >= 0) {
                if (wg == 0) mega_rmsnorm(smem, act_hb, all_norms + M[17], act_hb, d_ff, rms_eps, lid);
                global_sync(bar_cnt, bar_gen, lid, &local_gen);
            }
            mega_gemv_fp32((const __global float*)(all_qs + M[8]), act_hb, act_x, d_model, d_ff, 1, gid);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
        }

        if (is_prefill) {
            if (step + 1 < total_steps) cur_tok = out_tok[step + 1];
            continue;
        }

        if (wg == 0) mega_rmsnorm(smem, act_x, all_norms + rms_final_off, act_xb, d_model, rms_eps, lid);
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        mega_gemv_fp32((const __global float*)(all_qs + lm_qoff_bytes), act_xb, logits, vocab_size, d_model, 0, gid);
        global_sync(bar_cnt, bar_gen, lid, &local_gen);

        if (arch_flags & 4) {
            for (int i = gid; i < vocab_size; i += 2048) logits[i] = 30.0f * tanh(logits[i] / 30.0f);
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
        }
        if (wg == 0) mega_argmax_wg0(smem, logits, out_tok + step, vocab_size, lid);
        if (step + 1 < n_steps) {
            global_sync(bar_cnt, bar_gen, lid, &local_gen);
            cur_tok = out_tok[step];
        }
    }
}

__kernel void qknorm_vres_sm35(__global float* q, __global float* k, __global kv_t* k_cache, __global kv_t* v_cache,
                               __global const float* v, int pos, int n_heads, int n_kv_heads, int head_dim,
                               int layer_kv_off, int layer_idx, int arch_flags, float eps) {
    int h = get_group_id(0);
    int lane = get_local_id(0);
    if (h >= n_heads) return;
    int kv_dim = n_kv_heads * head_dim;
    if (arch_flags & 1) {
        __global float* qh = q + h * head_dim;
        float ssq = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            float x = qh[i];
            ssq += x * x;
        }
        ssq = warp_reduce_sum(ssq);
        float bssq;
        asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bssq) : "f"(ssq));
        float iq = rsqrt(bssq / (float)head_dim + eps);
        for (int i = lane; i < head_dim; i += 32) qh[i] *= iq;

        if (h < n_kv_heads) {
            __global float* kh = k + h * head_dim;
            __global kv_t* kc = k_cache + layer_kv_off + pos * kv_dim + h * head_dim;
            float ssk = 0.0f;
            for (int i = lane; i < head_dim; i += 32) {
                float x = kh[i];
                ssk += x * x;
            }
            ssk = warp_reduce_sum(ssk);
            float bssk;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bssk) : "f"(ssk));
            float ik = rsqrt(bssk / (float)head_dim + eps);
            for (int i = lane; i < head_dim; i += 32) {
                float nv = kh[i] * ik;
                kh[i] = nv;
                kc[i] = KV_STORE(nv);
            }
        }
    }
    if ((arch_flags & 2) && layer_idx > 0 && h < n_kv_heads) {
        const __global float* vh = v + h * head_dim;
        __global kv_t* vc = v_cache + layer_kv_off + pos * kv_dim + h * head_dim;
        const __global kv_t* vc0 = v_cache + pos * kv_dim + h * head_dim;
        for (int i = lane; i < head_dim; i += 32) vc[i] = KV_STORE(0.5f * (vh[i] + KV_LOAD(vc0[i])));
    }
}

__kernel void qknorm_vres_batch_sm35(__global float* q, __global float* k, __global kv_t* k_cache, __global kv_t* v_cache,
                                     __global const float* v, int start_pos, int K, int n_heads, int n_kv_heads, int head_dim,
                                     int layer_kv_off, int layer_idx, int arch_flags, float eps) {
    int gid = get_group_id(0);
    int tok = gid / n_heads;
    int h = gid - tok * n_heads;
    int lane = get_local_id(0);
    if (tok >= K) return;
    int pos = start_pos + tok;
    int kv_dim = n_kv_heads * head_dim;
    if (arch_flags & 1) {
        __global float* qh = q + (size_t)tok * n_heads * head_dim + h * head_dim;
        float ssq = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            float x = qh[i];
            ssq += x * x;
        }
        ssq = warp_reduce_sum(ssq);
        float bssq;
        asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bssq) : "f"(ssq));
        float iq = rsqrt(bssq / (float)head_dim + eps);
        for (int i = lane; i < head_dim; i += 32) qh[i] *= iq;

        if (h < n_kv_heads) {
            __global float* kh = k + (size_t)tok * kv_dim + h * head_dim;
            __global kv_t* kc = k_cache + layer_kv_off + pos * kv_dim + h * head_dim;
            float ssk = 0.0f;
            for (int i = lane; i < head_dim; i += 32) {
                float x = kh[i];
                ssk += x * x;
            }
            ssk = warp_reduce_sum(ssk);
            float bssk;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bssk) : "f"(ssk));
            float ik = rsqrt(bssk / (float)head_dim + eps);
            for (int i = lane; i < head_dim; i += 32) {
                float nv = kh[i] * ik;
                kh[i] = nv;
                kc[i] = KV_STORE(nv);
            }
        }
    }
    if ((arch_flags & 2) && layer_idx > 0 && h < n_kv_heads) {
        const __global float* vh = v + (size_t)tok * kv_dim + h * head_dim;
        __global kv_t* vc = v_cache + layer_kv_off + pos * kv_dim + h * head_dim;
        const __global kv_t* vc0 = v_cache + pos * kv_dim + h * head_dim;
        for (int i = lane; i < head_dim; i += 32) vc[i] = KV_STORE(0.5f * (vh[i] + KV_LOAD(vc0[i])));
    }
}

__kernel void softcap_logits_sm35(__global float* logits, int total, float cap) {
    int i = get_global_id(0);
    if (i < total) logits[i] = cap * tanh(logits[i] / cap);
}

__kernel void argmax_batch_sm35(__global const float* logits, __global int* out_toks, int K, int vocab_size) {
    int k = get_group_id(0);
    if (k >= K) return;
    int lid = get_local_id(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float s_val[8];
    __local int   s_idx[8];

    const __global float* row = logits + (size_t)k * vocab_size;
    float best_v = -1e30f;
    int   best_i = 0;
    for (int i = lid; i < vocab_size; i += 256) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov; int oi;
        asm("shfl.down.b32 %0, %1, %2, 31;" : "=f"(ov) : "f"(best_v), "r"(off));
        asm("shfl.down.b32 %0, %1, %2, 31;" : "=r"(oi) : "r"(best_i), "r"(off));
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e30f;
        int   i = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov; int oi;
            asm("shfl.down.b32 %0, %1, %2, 31;" : "=f"(ov) : "f"(v), "r"(off));
            asm("shfl.down.b32 %0, %1, %2, 31;" : "=r"(oi) : "r"(i), "r"(off));
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) out_toks[k] = i;
    }
}
