/* Shale Desktop Direct3D 12 SM 6.6 Inference Kernels
 * Shared 100% identically between Native Windows (WDDM) and WSL2 (/dev/dxg).
 * Compiled twice via DXC:
 *   -DSIL_WAVE32 -> AMD Radeon RX 7900 XTX (RDNA 3, Wave32, 96 CUs / 6144 lanes)
 *   (no flag)    -> Wave-size-agnostic for Intel UHD Graphics 770 (Xe-LP, Wave16, 32 EUs)
 *
 * Root Signature (zero descriptor-heap overhead):
 *   b0       : 16 x 32-bit root constants
 *   t0..t7   : ByteAddressBuffer (raw GPU VA SRVs)
 *   u0..u3   : RWByteAddressBuffer (raw GPU VA UAVs)
 */

cbuffer Push : register(b0) {
    uint p0, p1, p2, p3;
    uint p4, p5, p6, p7;
    uint p8, p9, p10, p11;
    uint p12, p13, p14, p15;
};

ByteAddressBuffer t0 : register(t0);
ByteAddressBuffer t1 : register(t1);
ByteAddressBuffer t2 : register(t2);
ByteAddressBuffer t3 : register(t3);
ByteAddressBuffer t4 : register(t4);
ByteAddressBuffer t5 : register(t5);
ByteAddressBuffer t6 : register(t6);
ByteAddressBuffer t7 : register(t7);

RWByteAddressBuffer u0 : register(u0);
RWByteAddressBuffer u1 : register(u1);
RWByteAddressBuffer u2 : register(u2);
RWByteAddressBuffer u3 : register(u3);

#ifdef SIL_WAVE32
  #define SIL_WAVESIZE_ATTR [WaveSize(32)]
#else
  #define SIL_WAVESIZE_ATTR
#endif

groupshared float g_wave[32];

float read_f16_buf(ByteAddressBuffer buf, uint elem_idx) {
    uint word = buf.Load((elem_idx >> 1) << 2);
    uint h = (elem_idx & 1u) ? (word >> 16) : (word & 0xFFFFu);
    return f16tof32(h);
}

void write_f16_buf(RWByteAddressBuffer buf, uint elem_idx, float val) {
    uint addr = (elem_idx >> 1) << 2;
    uint h = f32tof16(val);
    if ((elem_idx & 1u) == 0u) {
        buf.InterlockedAnd(addr, 0xFFFF0000u);
        buf.InterlockedOr(addr, h & 0xFFFFu);
    } else {
        buf.InterlockedAnd(addr, 0x0000FFFFu);
        buf.InterlockedOr(addr, h << 16);
    }
}

float unpack_f16_pair_lo(uint w) { return f16tof32(w & 0xFFFFu); }
float unpack_f16_pair_hi(uint w) { return f16tof32(w >> 16); }

/* Safe multi-wave threadgroup sum reduction using WaveActiveSum + g_wave[32].
 * Works identically on Wave16 (Intel UHD 770), Wave32 (RDNA 3), and Wave64. */
float wg_sum(float v, uint tid, uint nthreads) {
    float ws = WaveActiveSum(v);
    uint lane = WaveGetLaneIndex();
    uint wsize = WaveGetLaneCount();
    uint wid = tid / wsize;
    if (lane == 0u) g_wave[wid] = ws;
    GroupMemoryBarrierWithGroupSync();
    uint nwaves = (nthreads + wsize - 1u) / wsize;
    float total = 0.0f;
    if (tid == 0u) {
        for (uint i = 0u; i < nwaves; i++) total += g_wave[i];
        g_wave[0] = total;
    }
    GroupMemoryBarrierWithGroupSync();
    return g_wave[0];
}

float wg_max(float v, uint tid, uint nthreads) {
    float wm = WaveActiveMax(v);
    uint lane = WaveGetLaneIndex();
    uint wsize = WaveGetLaneCount();
    uint wid = tid / wsize;
    if (lane == 0u) g_wave[wid] = wm;
    GroupMemoryBarrierWithGroupSync();
    uint nwaves = (nthreads + wsize - 1u) / wsize;
    float total = -1e30f;
    if (tid == 0u) {
        for (uint i = 0u; i < nwaves; i++) total = max(total, g_wave[i]);
        g_wave[0] = total;
    }
    GroupMemoryBarrierWithGroupSync();
    return g_wave[0];
}

/* ---------------- 1. Embedding Lookup ----------------
 * p0 = d_model, p1 = token_id (when p3 == 0), p2 = vocab_size, p3 = read_from_t1 (burst mode)
 * t0 = token_emb [V, d] FP32, t1 = out_tok buffer (when p3 != 0), u0 = x [d] */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void embed_lookup_rdna3(uint3 gid : SV_DispatchThreadID) {
    uint d = p0;
    uint tok = (p3 != 0u) ? t1.Load(p1 << 2) : p1;
    if (tok >= p2) tok = 0u;
    uint base = tok * d;
    for (uint i = gid.x; i < d; i += 256u) {
        float val = asfloat(t0.Load((base + i) << 2));
        u0.Store(i << 2, asuint(val));
    }
}

/* ---------------- 2. RMSNorm (+ optional residual add x += delta) ----------------
 * p0 = n, p1 = asuint(eps), p2 = batch_B, p3 = has_residual (1: x += t2 before norm)
 * t0 = x [B, n], t1 = weight [n], t2 = delta [B, n] (if p3 != 0)
 * u0 = out [B, n], u1 = x_io [B, n] (updated if p3 != 0) */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void rmsnorm_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint n = p0;
    float eps = asfloat(p1);
    uint b = gpid.x;
    uint row_off = b * n;
    uint tid = gtid.x;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float v = asfloat(t0.Load((row_off + i) << 2));
        if (p3 != 0u) {
            v += asfloat(t2.Load((row_off + i) << 2));
            u1.Store((row_off + i) << 2, asuint(v));
        }
        ss += v * v;
    }
    float total_ss = wg_sum(ss, tid, 256u);
    float inv = rsqrt(total_ss / (float)n + eps);
    for (uint i = tid; i < n; i += 256u) {
        float v = (p3 != 0u)
            ? asfloat(u1.Load((row_off + i) << 2))
            : asfloat(t0.Load((row_off + i) << 2));
        float w = asfloat(t1.Load(i << 2));
        u0.Store((row_off + i) << 2, asuint(v * inv * w));
    }
}

#include "rdna3_hlsl/infer_gemv.hlsli"
#include "rdna3_hlsl/infer_glu_kv.hlsli"
#include "rdna3_hlsl/infer_gemm_attn.hlsli"
#include "rdna3_hlsl/infer_batch_attn.hlsli"
#include "rdna3_hlsl/infer_batch_moe.hlsli"
#include "rdna3_hlsl/infer_sieve_attn.hlsli"
#include "rdna3_hlsl/infer_score_opsd.hlsli"
