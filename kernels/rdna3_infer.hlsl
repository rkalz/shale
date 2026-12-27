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

/* ---------------- 3. GEMV FP32 ----------------
 * p5 = route_slot (0=dense, 1..4=MoE routed slot), p6 = expert_stride_bytes, p8 = apply_route_w
 * t5 = moe_route_buf (uint[0..3]=idx, float[4..7]=weight)
 * SIL_WAVE32 (RX 7900 XTX): 4 rows/WG (4 x Wave32), ZERO groupshared, ZERO barriers!
 * Wave-agnostic (Intel UHD 770 Wave16): 1 row/WG (64 threads) with wg_sum. */
#ifdef SIL_WAVE32
[WaveSize(32)]
[numthreads(128, 1, 1)]
void gemv_fp32_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1, out_off = p3, accum = p4;
    uint r = (gpid.x << 2) + (gtid.x >> 5);
    if (r >= rows) return;
    uint lane = gtid.x & 31u;
    uint w_byte_off = 0u;
    float rw = 1.0f;
    if (p5 != 0u) {
        uint slot = p5 - 1u;
        uint e = t5.Load(slot << 2);
        w_byte_off = e * p6;
        if (p8 != 0u) rw = asfloat(t5.Load((4u + slot) << 2));
    }
    uint rbase = r * cols;
    float sum = 0.0f;
    uint c4 = cols >> 2;
    for (uint i = lane; i < c4; i += 32u) {
        float4 wv = asfloat(t0.Load4(w_byte_off + ((rbase + (i << 2)) << 2)));
        float4 xv = asfloat(t1.Load4((i << 2) << 2));
        sum += dot(wv, xv);
    }
    for (uint c = (c4 << 2) + lane; c < cols; c += 32u) {
        sum += asfloat(t0.Load(w_byte_off + ((rbase + c) << 2))) * asfloat(t1.Load(c << 2));
    }
    float total = WaveActiveSum(sum);
    if (lane == 0u) {
        uint oi = out_off + r;
        float prev = (accum != 0u) ? asfloat(u0.Load(oi << 2)) : 0.0f;
        u0.Store(oi << 2, asuint(prev + total * rw));
    }
}
#else
[numthreads(64, 1, 1)]
void gemv_fp32_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1, out_off = p3, accum = p4;
    uint r = gpid.x;
    if (r >= rows) return;
    uint tid = gtid.x;
    uint w_byte_off = 0u;
    float rw = 1.0f;
    if (p5 != 0u) {
        uint slot = p5 - 1u;
        uint e = t5.Load(slot << 2);
        w_byte_off = e * p6;
        if (p8 != 0u) rw = asfloat(t5.Load((4u + slot) << 2));
    }
    uint rbase = r * cols;
    float sum = 0.0f;
    uint c4 = cols >> 2;
    for (uint i = tid; i < c4; i += 64u) {
        float4 wv = asfloat(t0.Load4(w_byte_off + ((rbase + (i << 2)) << 2)));
        float4 xv = asfloat(t1.Load4((i << 2) << 2));
        sum += dot(wv, xv);
    }
    for (uint c = (c4 << 2) + tid; c < cols; c += 64u) {
        sum += asfloat(t0.Load(w_byte_off + ((rbase + c) << 2))) * asfloat(t1.Load(c << 2));
    }
    float total = wg_sum(sum, tid, 64u);
    if (tid == 0u) {
        uint oi = out_off + r;
        float prev = (accum != 0u) ? asfloat(u0.Load(oi << 2)) : 0.0f;
        u0.Store(oi << 2, asuint(prev + total * rw));
    }
}
#endif

/* ---------------- 3b. GEMV FP16 ----------------
 * SIL_WAVE32 (RX 7900 XTX): 4 rows/WG (4 x Wave32), ZERO groupshared, ZERO barriers!
 * Wave-agnostic (Intel UHD 770 Wave16): 1 row/WG (64 threads) with wg_sum. */
#ifdef SIL_WAVE32
[WaveSize(32)]
[numthreads(128, 1, 1)]
void gemv_fp16_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1, out_off = p3, accum = p4;
    uint r = (gpid.x << 2) + (gtid.x >> 5);
    if (r >= rows) return;
    uint lane = gtid.x & 31u;
    uint rbase = r * cols;
    float sum = 0.0f;
    uint c8 = cols >> 3;
    for (uint i = lane; i < c8; i += 32u) {
        uint col = i << 3;
        uint4 hw = t0.Load4((rbase + col) << 1);
        float4 x0 = asfloat(t1.Load4(col << 2));
        float4 x1 = asfloat(t1.Load4((col + 4u) << 2));
        float4 w0 = float4(f16tof32(hw.x & 0xFFFFu), f16tof32(hw.x >> 16),
                           f16tof32(hw.y & 0xFFFFu), f16tof32(hw.y >> 16));
        float4 w1 = float4(f16tof32(hw.z & 0xFFFFu), f16tof32(hw.z >> 16),
                           f16tof32(hw.w & 0xFFFFu), f16tof32(hw.w >> 16));
        sum += dot(w0, x0) + dot(w1, x1);
    }
    for (uint c = (c8 << 3) + lane; c < cols; c += 32u) {
        sum += read_f16_buf(t0, rbase + c) * asfloat(t1.Load(c << 2));
    }
    float total = WaveActiveSum(sum);
    if (lane == 0u) {
        uint oi = out_off + r;
        float prev = (accum != 0u) ? asfloat(u0.Load(oi << 2)) : 0.0f;
        u0.Store(oi << 2, asuint(prev + total));
    }
}
#else
[numthreads(64, 1, 1)]
void gemv_fp16_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1, out_off = p3, accum = p4;
    uint r = gpid.x;
    if (r >= rows) return;
    uint tid = gtid.x;
    uint rbase = r * cols;
    float sum = 0.0f;
    uint c8 = cols >> 3;
    for (uint i = tid; i < c8; i += 64u) {
        uint col = i << 3;
        uint4 hw = t0.Load4((rbase + col) << 1);
        float4 x0 = asfloat(t1.Load4(col << 2));
        float4 x1 = asfloat(t1.Load4((col + 4u) << 2));
        float4 w0 = float4(f16tof32(hw.x & 0xFFFFu), f16tof32(hw.x >> 16),
                           f16tof32(hw.y & 0xFFFFu), f16tof32(hw.y >> 16));
        float4 w1 = float4(f16tof32(hw.z & 0xFFFFu), f16tof32(hw.z >> 16),
                           f16tof32(hw.w & 0xFFFFu), f16tof32(hw.w >> 16));
        sum += dot(w0, x0) + dot(w1, x1);
    }
    for (uint c = (c8 << 3) + tid; c < cols; c += 64u) {
        sum += read_f16_buf(t0, rbase + c) * asfloat(t1.Load(c << 2));
    }
    float total = wg_sum(sum, tid, 64u);
    if (tid == 0u) {
        uint oi = out_off + r;
        float prev = (accum != 0u) ? asfloat(u0.Load(oi << 2)) : 0.0f;
        u0.Store(oi << 2, asuint(prev + total));
    }
}
#endif

/* ---------------- 4. GEMV Q4_0 ----------------
 * p5 = route_slot (0=dense, 1..4=MoE slot), p6 = q_stride_bytes, p7 = s_stride_elems, p8 = apply_route_w
 * t5 = moe_route_buf (uint[0..3]=idx, float[4..7]=weight)
 * SIL_WAVE32 (RX 7900 XTX): 4 rows/WG (4 x Wave32), ZERO LDS, ZERO barriers!
 *   x stays hot in RDNA 3 L0/L1/L2/Infinity Cache; avoids LDS barriers & keeps 4x more WGs in flight.
 * Wave-agnostic (Intel UHD 770 Wave16): 16 rows/WG with LDS sX[512] cache (~3x faster on Xe-LP). */
#ifdef SIL_WAVE32
[WaveSize(32)]
[numthreads(128, 1, 1)]
void gemv_q4_0_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, padded_cols = p2, out_off = p3, accum = p4;
    uint r = (gpid.x << 2) + (gtid.x >> 5);
    if (r >= rows) return;
    uint lane = gtid.x & 31u;
    uint q_off = 0u, s_off = 0u;
    float rw = 1.0f;
    if (p5 != 0u) {
        uint slot = p5 - 1u;
        uint e = t5.Load(slot << 2);
        q_off = e * p6;
        s_off = e * p7;
        if (p8 != 0u) rw = asfloat(t5.Load((4u + slot) << 2));
    }
    uint nb = padded_cols >> 5;
    uint row_qb = padded_cols >> 1;
    uint qbase = q_off + r * row_qb;
    uint sbase = s_off + r * nb;

    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        uint4 q4 = t0.Load4(qbase + (b << 4));
        float sc = read_f16_buf(t1, sbase + b);
        uint xbase = (b << 5) << 2;
        float bs = 0.0f;
        [unroll]
        for (uint w = 0u; w < 4u; w++) {
            uint word = (w == 0u) ? q4.x : ((w == 1u) ? q4.y : ((w == 2u) ? q4.z : q4.w));
            uint xb = xbase + (w << 5);
            float4 x0 = asfloat(t2.Load4(xb));
            float4 x1 = asfloat(t2.Load4(xb + 16u));
            bs += ((float)((word >>  0) & 0xFu) - 8.0f) * x0.x;
            bs += ((float)((word >>  4) & 0xFu) - 8.0f) * x0.y;
            bs += ((float)((word >>  8) & 0xFu) - 8.0f) * x0.z;
            bs += ((float)((word >> 12) & 0xFu) - 8.0f) * x0.w;
            bs += ((float)((word >> 16) & 0xFu) - 8.0f) * x1.x;
            bs += ((float)((word >> 20) & 0xFu) - 8.0f) * x1.y;
            bs += ((float)((word >> 24) & 0xFu) - 8.0f) * x1.z;
            bs += ((float)((word >> 28) & 0xFu) - 8.0f) * x1.w;
        }
        sum += bs * sc;
    }
    float total = WaveActiveSum(sum);
    if (lane == 0u) {
        uint oi = out_off + r;
        float prev = (accum != 0u) ? asfloat(u0.Load(oi << 2)) : 0.0f;
        u0.Store(oi << 2, asuint(prev + total * rw));
    }
}
#else
groupshared float sX[512];
groupshared float s_red[256];

[numthreads(256, 1, 1)]
void gemv_q4_0_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, padded_cols = p2, out_off = p3, accum = p4;
    uint tid = gtid.x;
    uint r_local = tid >> 4;
    uint lane = tid & 15u;
    uint r = (gpid.x << 4) + r_local;
    uint q_off = 0u, s_off = 0u;
    float rw = 1.0f;
    if (p5 != 0u) {
        uint slot = p5 - 1u;
        uint e = t5.Load(slot << 2);
        q_off = e * p6;
        s_off = e * p7;
        if (p8 != 0u) rw = asfloat(t5.Load((4u + slot) << 2));
    }
    uint nb = padded_cols >> 5;
    uint row_qb = padded_cols >> 1;
    uint qbase = q_off + r * row_qb;
    uint sbase = s_off + r * nb;

    float sum = 0.0f;
    for (uint b0 = 0u; b0 < nb; b0 += 16u) {
        if (tid < 128u) {
            uint bl = tid >> 3;
            uint off4 = (tid & 7u) << 2;
            uint bi = b0 + bl;
            float4 xv = (bi < nb) ? asfloat(t2.Load4(((bi << 5) + off4) << 2)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint sb = (bl << 5) + off4;
            sX[sb + 0u] = xv.x;
            sX[sb + 1u] = xv.y;
            sX[sb + 2u] = xv.z;
            sX[sb + 3u] = xv.w;
        }
        GroupMemoryBarrierWithGroupSync();

        uint b = b0 + lane;
        if (r < rows && b < nb) {
            uint4 q4 = t0.Load4(qbase + (b << 4));
            float sc = read_f16_buf(t1, sbase + b);
            uint xb = lane << 5;
            float bs = 0.0f;
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                uint word = (w == 0u) ? q4.x : ((w == 1u) ? q4.y : ((w == 2u) ? q4.z : q4.w));
                uint xo = xb + (w << 3);
                bs += ((float)((word >>  0) & 0xFu) - 8.0f) * sX[xo + 0u];
                bs += ((float)((word >>  4) & 0xFu) - 8.0f) * sX[xo + 1u];
                bs += ((float)((word >>  8) & 0xFu) - 8.0f) * sX[xo + 2u];
                bs += ((float)((word >> 12) & 0xFu) - 8.0f) * sX[xo + 3u];
                bs += ((float)((word >> 16) & 0xFu) - 8.0f) * sX[xo + 4u];
                bs += ((float)((word >> 20) & 0xFu) - 8.0f) * sX[xo + 5u];
                bs += ((float)((word >> 24) & 0xFu) - 8.0f) * sX[xo + 6u];
                bs += ((float)((word >> 28) & 0xFu) - 8.0f) * sX[xo + 7u];
            }
            sum += bs * sc;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_red[tid] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        float tot = 0.0f;
        [unroll]
        for (uint i = 0u; i < 16u; i++) tot += s_red[(r_local << 4) + i];
        sum = tot;
    }
    if (lane == 0u && r < rows) {
        uint oi = out_off + r;
        float prev = (accum != 0u) ? asfloat(u0.Load(oi << 2)) : 0.0f;
        u0.Store(oi << 2, asuint(prev + sum * rw));
    }
}
#endif

/* ---------------- 5. GEMV T158 (T2+T3 Split-Byte groupshared LUT, 16 rows/WG) ----------------
 * p5 = route_slot (0=dense, 1..4=MoE slot), p6 = q_stride_bytes, p7 = s_stride_elems, p8 = apply_route_w
 * t5 = moe_route_buf (uint[0..3]=idx, float[4..7]=weight)
 * Splits each base-3 byte b in [0..242] via exact hi3 = (b * 228u) >> 11, lo2 = b - hi3 * 9u
 * into s_lut2[64][9] (2.25 KB) + s_lut3[64][27] (6.75 KB) = 9 KB LDS per tile of 64 groups (320 cols). */
groupshared float s_lut2[64][9];
groupshared float s_lut3[64][27];

SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void gemv_t158_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1, padded_cols = p2, out_off = p3, accum = p4;
    uint tid = gtid.x;
    uint r_local = tid >> 4;
    uint lane = tid & 15u;
    uint r = (gpid.x << 4) + r_local;
    uint q_off = 0u, s_off = 0u;
    float rw = 1.0f;
    if (p5 != 0u) {
        uint slot = p5 - 1u;
        uint e = t5.Load(slot << 2);
        q_off = e * p6;
        s_off = e * p7;
        if (p8 != 0u) rw = asfloat(t5.Load((4u + slot) << 2));
    }
    uint ng = padded_cols / 5u;
    uint qbase = q_off + r * ng;

    float sum = 0.0f;
    for (uint tile_g = 0u; tile_g < ng; tile_g += 64u) {
        uint g = tid >> 2;
        uint sub = tid & 3u;
        uint g_abs = tile_g + g;
        if (g_abs < ng) {
            uint c = g_abs * 5u;
            if (sub == 0u) {
                float x0 = (c + 0u < cols) ? asfloat(t2.Load((c + 0u) << 2)) : 0.0f;
                float x1 = (c + 1u < cols) ? asfloat(t2.Load((c + 1u) << 2)) : 0.0f;
                s_lut2[g][0] = -x0 - x1; s_lut2[g][1] = -x1; s_lut2[g][2] =  x0 - x1;
                s_lut2[g][3] = -x0;      s_lut2[g][4] = 0.0f; s_lut2[g][5] =  x0;
                s_lut2[g][6] = -x0 + x1; s_lut2[g][7] =  x1; s_lut2[g][8] =  x0 + x1;
            } else {
                float x2 = (c + 2u < cols) ? asfloat(t2.Load((c + 2u) << 2)) : 0.0f;
                float x3 = (c + 3u < cols) ? asfloat(t2.Load((c + 3u) << 2)) : 0.0f;
                float x4 = (c + 4u < cols) ? asfloat(t2.Load((c + 4u) << 2)) : 0.0f;
                uint d4 = sub - 1u;
                float s4 = ((float)d4 - 1.0f) * x4;
                uint base3 = d4 * 9u;
                s_lut3[g][base3 + 0u] = s4 - x2 - x3; s_lut3[g][base3 + 1u] = s4 - x3; s_lut3[g][base3 + 2u] = s4 + x2 - x3;
                s_lut3[g][base3 + 3u] = s4 - x2;      s_lut3[g][base3 + 4u] = s4;      s_lut3[g][base3 + 5u] = s4 + x2;
                s_lut3[g][base3 + 6u] = s4 - x2 + x3; s_lut3[g][base3 + 7u] = s4 + x3; s_lut3[g][base3 + 8u] = s4 + x2 + x3;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        uint g4 = tile_g + (lane << 2);
        if (r < rows && g4 < ng) {
            uint word = t0.Load(qbase + g4);
            uint lg0 = lane << 2;
            [unroll]
            for (uint k = 0u; k < 4u; k++) {
                uint b = (word >> (k << 3)) & 0xFFu;
                uint hi3 = (b * 228u) >> 11;
                uint lo2 = b - hi3 * 9u;
                uint lg = lg0 + k;
                sum += s_lut2[lg][lo2] + s_lut3[lg][hi3];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

#ifdef SIL_WAVE32
    uint wl = WaveGetLaneIndex();
    sum += WaveReadLaneAt(sum, wl ^ 8u);
    sum += WaveReadLaneAt(sum, wl ^ 4u);
    sum += WaveReadLaneAt(sum, wl ^ 2u);
    sum += WaveReadLaneAt(sum, wl ^ 1u);
#else
    s_red[tid] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        float tot = 0.0f;
        [unroll]
        for (uint i = 0u; i < 16u; i++) tot += s_red[(r_local << 4) + i];
        sum = tot;
    }
#endif
    if (lane == 0u && r < rows) {
        float sc = read_f16_buf(t1, s_off + r);
        uint oi = out_off + r;
        float prev = (accum != 0u) ? asfloat(u0.Load(oi << 2)) : 0.0f;
        u0.Store(oi << 2, asuint(prev + sum * sc * rw));
    }
}

/* ---------------- 5b. Fused FFN GLU Kernels (W1 + W3 + Activation in 1 dispatch) ----------------
 * p0 = d_ff, p1 = cols, p2 = padded_cols, p3 = is_silu
 * p4 = route_slot (0=dense, 1..4=MoE slot), p5 = q_stride_bytes, p6 = s_stride_elems
 * t0 = w1.q, t1 = w1.scales, t2 = x, t3 = w3.q, t4 = w3.scales, t5 = moe_route_buf, u0 = hb */
#ifdef SIL_WAVE32
[WaveSize(32)]
[numthreads(128, 1, 1)]
void gemv_glu_q4_0_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, padded_cols = p2, is_silu = p3;
    uint r = (gpid.x << 2) + (gtid.x >> 5);
    if (r >= rows) return;
    uint lane = gtid.x & 31u;
    uint q_off = 0u, s_off = 0u;
    if (p4 != 0u) {
        uint e = t5.Load((p4 - 1u) << 2);
        q_off = e * p5;
        s_off = e * p6;
    }
    uint nb = padded_cols >> 5;
    uint row_qb = padded_cols >> 1;
    uint qbase = q_off + r * row_qb;
    uint sbase = s_off + r * nb;

    float sum_g = 0.0f;
    float sum_u = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        uint4 qg = t0.Load4(qbase + (b << 4));
        uint4 qu = t3.Load4(qbase + (b << 4));
        float sg = read_f16_buf(t1, sbase + b);
        float su = read_f16_buf(t4, sbase + b);
        uint xbase = (b << 5) << 2;
        float bsg = 0.0f, bsu = 0.0f;
        [unroll]
        for (uint w = 0u; w < 4u; w++) {
            uint wg = (w == 0u) ? qg.x : ((w == 1u) ? qg.y : ((w == 2u) ? qg.z : qg.w));
            uint wu = (w == 0u) ? qu.x : ((w == 1u) ? qu.y : ((w == 2u) ? qu.z : qu.w));
            uint xb = xbase + (w << 5);
            float4 x0 = asfloat(t2.Load4(xb));
            float4 x1 = asfloat(t2.Load4(xb + 16u));
            bsg += ((float)((wg >>  0) & 0xFu) - 8.0f) * x0.x + ((float)((wg >>  4) & 0xFu) - 8.0f) * x0.y
                 + ((float)((wg >>  8) & 0xFu) - 8.0f) * x0.z + ((float)((wg >> 12) & 0xFu) - 8.0f) * x0.w
                 + ((float)((wg >> 16) & 0xFu) - 8.0f) * x1.x + ((float)((wg >> 20) & 0xFu) - 8.0f) * x1.y
                 + ((float)((wg >> 24) & 0xFu) - 8.0f) * x1.z + ((float)((wg >> 28) & 0xFu) - 8.0f) * x1.w;
            bsu += ((float)((wu >>  0) & 0xFu) - 8.0f) * x0.x + ((float)((wu >>  4) & 0xFu) - 8.0f) * x0.y
                 + ((float)((wu >>  8) & 0xFu) - 8.0f) * x0.z + ((float)((wu >> 12) & 0xFu) - 8.0f) * x0.w
                 + ((float)((wu >> 16) & 0xFu) - 8.0f) * x1.x + ((float)((wu >> 20) & 0xFu) - 8.0f) * x1.y
                 + ((float)((wu >> 24) & 0xFu) - 8.0f) * x1.z + ((float)((wu >> 28) & 0xFu) - 8.0f) * x1.w;
        }
        sum_g += bsg * sg;
        sum_u += bsu * su;
    }
    sum_g = WaveActiveSum(sum_g);
    sum_u = WaveActiveSum(sum_u);
    if (lane == 0u) {
        float out_v = (is_silu != 0u)
            ? ((sum_g / (1.0f + exp(-sum_g))) * sum_u)
            : ((sum_g > 0.0f) ? (sum_g * sum_g * sum_u) : 0.0f);
        u0.Store(r << 2, asuint(out_v));
    }
}
#else
[numthreads(256, 1, 1)]
void gemv_glu_q4_0_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, padded_cols = p2, is_silu = p3;
    uint tid = gtid.x;
    uint r_local = tid >> 4;
    uint lane = tid & 15u;
    uint r = (gpid.x << 4) + r_local;
    uint q_off = 0u, s_off = 0u;
    if (p4 != 0u) {
        uint e = t5.Load((p4 - 1u) << 2);
        q_off = e * p5;
        s_off = e * p6;
    }
    uint nb = padded_cols >> 5;
    uint row_qb = padded_cols >> 1;
    uint qbase = q_off + r * row_qb;
    uint sbase = s_off + r * nb;

    float sum_g = 0.0f;
    float sum_u = 0.0f;
    for (uint b0 = 0u; b0 < nb; b0 += 16u) {
        if (tid < 128u) {
            uint bl = tid >> 3;
            uint off4 = (tid & 7u) << 2;
            uint bi = b0 + bl;
            float4 xv = (bi < nb) ? asfloat(t2.Load4(((bi << 5) + off4) << 2)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint sb = (bl << 5) + off4;
            sX[sb + 0u] = xv.x;
            sX[sb + 1u] = xv.y;
            sX[sb + 2u] = xv.z;
            sX[sb + 3u] = xv.w;
        }
        GroupMemoryBarrierWithGroupSync();

        uint b = b0 + lane;
        if (r < rows && b < nb) {
            uint4 qg = t0.Load4(qbase + (b << 4));
            uint4 qu = t3.Load4(qbase + (b << 4));
            float sg = read_f16_buf(t1, sbase + b);
            float su = read_f16_buf(t4, sbase + b);
            uint xb = lane << 5;
            float bsg = 0.0f, bsu = 0.0f;
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                uint wg = (w == 0u) ? qg.x : ((w == 1u) ? qg.y : ((w == 2u) ? qg.z : qg.w));
                uint wu = (w == 0u) ? qu.x : ((w == 1u) ? qu.y : ((w == 2u) ? qu.z : qu.w));
                uint xo = xb + (w << 3);
                float x0 = sX[xo + 0u], x1 = sX[xo + 1u], x2 = sX[xo + 2u], x3 = sX[xo + 3u];
                float x4 = sX[xo + 4u], x5 = sX[xo + 5u], x6 = sX[xo + 6u], x7 = sX[xo + 7u];
                bsg += ((float)((wg >>  0) & 0xFu) - 8.0f) * x0 + ((float)((wg >>  4) & 0xFu) - 8.0f) * x1
                     + ((float)((wg >>  8) & 0xFu) - 8.0f) * x2 + ((float)((wg >> 12) & 0xFu) - 8.0f) * x3
                     + ((float)((wg >> 16) & 0xFu) - 8.0f) * x4 + ((float)((wg >> 20) & 0xFu) - 8.0f) * x5
                     + ((float)((wg >> 24) & 0xFu) - 8.0f) * x6 + ((float)((wg >> 28) & 0xFu) - 8.0f) * x7;
                bsu += ((float)((wu >>  0) & 0xFu) - 8.0f) * x0 + ((float)((wu >>  4) & 0xFu) - 8.0f) * x1
                     + ((float)((wu >>  8) & 0xFu) - 8.0f) * x2 + ((float)((wu >> 12) & 0xFu) - 8.0f) * x3
                     + ((float)((wu >> 16) & 0xFu) - 8.0f) * x4 + ((float)((wu >> 20) & 0xFu) - 8.0f) * x5
                     + ((float)((wu >> 24) & 0xFu) - 8.0f) * x6 + ((float)((wu >> 28) & 0xFu) - 8.0f) * x7;
            }
            sum_g += bsg * sg;
            sum_u += bsu * su;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_red[tid] = sum_g;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        float tot = 0.0f;
        [unroll] for (uint i = 0u; i < 16u; i++) tot += s_red[(r_local << 4) + i];
        sum_g = tot;
    }
    GroupMemoryBarrierWithGroupSync();
    s_red[tid] = sum_u;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        float tot = 0.0f;
        [unroll] for (uint i = 0u; i < 16u; i++) tot += s_red[(r_local << 4) + i];
        sum_u = tot;
    }
    if (lane == 0u && r < rows) {
        float out_v = (is_silu != 0u)
            ? ((sum_g / (1.0f + exp(-sum_g))) * sum_u)
            : ((sum_g > 0.0f) ? (sum_g * sum_g * sum_u) : 0.0f);
        u0.Store(r << 2, asuint(out_v));
    }
}
#endif

SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void gemv_glu_t158_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1, padded_cols = p2, is_silu = p3;
    uint tid = gtid.x;
    uint r_local = tid >> 4;
    uint lane = tid & 15u;
    uint r = (gpid.x << 4) + r_local;
    uint q_off = 0u, s_off = 0u;
    if (p4 != 0u) {
        uint e = t5.Load((p4 - 1u) << 2);
        q_off = e * p5;
        s_off = e * p6;
    }
    uint ng = padded_cols / 5u;
    uint qbase = q_off + r * ng;

    float sum_g = 0.0f;
    float sum_u = 0.0f;
    for (uint tile_g = 0u; tile_g < ng; tile_g += 64u) {
        uint g = tid >> 2;
        uint sub = tid & 3u;
        uint g_abs = tile_g + g;
        if (g_abs < ng) {
            uint c = g_abs * 5u;
            if (sub == 0u) {
                float x0 = (c + 0u < cols) ? asfloat(t2.Load((c + 0u) << 2)) : 0.0f;
                float x1 = (c + 1u < cols) ? asfloat(t2.Load((c + 1u) << 2)) : 0.0f;
                s_lut2[g][0] = -x0 - x1; s_lut2[g][1] = -x1; s_lut2[g][2] =  x0 - x1;
                s_lut2[g][3] = -x0;      s_lut2[g][4] = 0.0f; s_lut2[g][5] =  x0;
                s_lut2[g][6] = -x0 + x1; s_lut2[g][7] =  x1; s_lut2[g][8] =  x0 + x1;
            } else {
                float x2 = (c + 2u < cols) ? asfloat(t2.Load((c + 2u) << 2)) : 0.0f;
                float x3 = (c + 3u < cols) ? asfloat(t2.Load((c + 3u) << 2)) : 0.0f;
                float x4 = (c + 4u < cols) ? asfloat(t2.Load((c + 4u) << 2)) : 0.0f;
                uint d4 = sub - 1u;
                float s4 = ((float)d4 - 1.0f) * x4;
                uint base3 = d4 * 9u;
                s_lut3[g][base3 + 0u] = s4 - x2 - x3; s_lut3[g][base3 + 1u] = s4 - x3; s_lut3[g][base3 + 2u] = s4 + x2 - x3;
                s_lut3[g][base3 + 3u] = s4 - x2;      s_lut3[g][base3 + 4u] = s4;      s_lut3[g][base3 + 5u] = s4 + x2;
                s_lut3[g][base3 + 6u] = s4 - x2 + x3; s_lut3[g][base3 + 7u] = s4 + x3; s_lut3[g][base3 + 8u] = s4 + x2 + x3;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        uint g4 = tile_g + (lane << 2);
        if (r < rows && g4 < ng) {
            uint wg = t0.Load(qbase + g4);
            uint wu = t3.Load(qbase + g4);
            uint lg0 = lane << 2;
            [unroll]
            for (uint k = 0u; k < 4u; k++) {
                uint bg = (wg >> (k << 3)) & 0xFFu;
                uint hi_g = (bg * 228u) >> 11;
                uint lo_g = bg - hi_g * 9u;
                uint bu = (wu >> (k << 3)) & 0xFFu;
                uint hi_u = (bu * 228u) >> 11;
                uint lo_u = bu - hi_u * 9u;
                uint lg = lg0 + k;
                sum_g += s_lut2[lg][lo_g] + s_lut3[lg][hi_g];
                sum_u += s_lut2[lg][lo_u] + s_lut3[lg][hi_u];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

#ifdef SIL_WAVE32
    uint wl = WaveGetLaneIndex();
    sum_g += WaveReadLaneAt(sum_g, wl ^ 8u); sum_u += WaveReadLaneAt(sum_u, wl ^ 8u);
    sum_g += WaveReadLaneAt(sum_g, wl ^ 4u); sum_u += WaveReadLaneAt(sum_u, wl ^ 4u);
    sum_g += WaveReadLaneAt(sum_g, wl ^ 2u); sum_u += WaveReadLaneAt(sum_u, wl ^ 2u);
    sum_g += WaveReadLaneAt(sum_g, wl ^ 1u); sum_u += WaveReadLaneAt(sum_u, wl ^ 1u);
#else
    s_red[tid] = sum_g;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        float tot = 0.0f;
        [unroll] for (uint i = 0u; i < 16u; i++) tot += s_red[(r_local << 4) + i];
        sum_g = tot;
    }
    GroupMemoryBarrierWithGroupSync();
    s_red[tid] = sum_u;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        float tot = 0.0f;
        [unroll] for (uint i = 0u; i < 16u; i++) tot += s_red[(r_local << 4) + i];
        sum_u = tot;
    }
#endif
    if (lane == 0u && r < rows) {
        float g = sum_g * read_f16_buf(t1, s_off + r);
        float u = sum_u * read_f16_buf(t4, s_off + r);
        float out_v = (is_silu != 0u)
            ? ((g / (1.0f + exp(-g))) * u)
            : ((g > 0.0f) ? (g * g * u) : 0.0f);
        u0.Store(r << 2, asuint(out_v));
    }
}

/* ---------------- 6. Fused FFN Activation (ReLU^2 or SwiGLU) ----------------
 * p0 = d_ff, p1 = is_silu (0: ReLU^2(gate)*up, 1: SiLU(gate)*up)
 * t0 = gate [B, d_ff], t1 = up [B, d_ff], u0 = out [B, d_ff] */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void ffn_act_rdna3(uint3 gid : SV_DispatchThreadID) {
    uint total = p0 * max(p2, 1u);
    uint idx = gid.x;
    if (idx >= total) return;
    float g = asfloat(t0.Load(idx << 2));
    float u = asfloat(t1.Load(idx << 2));
    float out_v;
    if (p1 != 0u) {
        out_v = (g / (1.0f + exp(-g))) * u;
    } else {
        out_v = (g > 0.0f) ? (g * g * u) : 0.0f;
    }
    u0.Store(idx << 2, asuint(out_v));
}

/* ---------------- 7. Residual Vector Add: u0 += t0 ---------------- */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void vec_add_rdna3(uint3 gid : SV_DispatchThreadID) {
    uint n = p0;
    if (gid.x >= n) return;
    float a = asfloat(u0.Load(gid.x << 2));
    float b = asfloat(t0.Load(gid.x << 2));
    u0.Store(gid.x << 2, asuint(a + b));
}

/* ---------------- 8. Fused RoPE + Optional QKNorm + Optional VRes + KV Store ----------------
 * p0 = n_heads, p1 = n_kv_heads, p2 = head_dim, p3 = pos, p4 = max_seq_len
 * p5 = arch_flags, p6 = layer_idx, p7 = kv_type (0=FP32 direct to KV, >0 write FP32 into u1/u2 temp), p8 = asuint(rms_eps)
 * p10 = k_in_off (0 when separate, q_dim when fused qkv), p11 = v_in_off (0 when separate, q_dim+kv_dim when fused qkv)
 * p12 = v0_off (0 for single-token decode, k * kv_dim for batched prefill)
 * t0 = q_in, t1 = k_in, t2 = v_in, t3 = rope_cos, t4 = rope_sin
 * u0 = q_out, u1 = k_dst (k_cache for FP32, k_tmp for FP16/INT8), u2 = v_dst, u3 = v0_cur (for VRes) */
SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void rope_qk_kv_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint n_heads = p0, n_kv = p1, hd = p2, pos = p3;
    uint flags = p5, layer_idx = p6, kv_type = p7;
    float eps = asfloat(p8);
    uint k_in_off = p10;
    uint v_in_off = p11;
    uint v0_off = p12;
    uint tid = gtid.x;
    uint h = gpid.x;
    uint half_hd = hd >> 1;
    uint kv_dim = n_kv * hd;
    uint rope_base = pos * half_hd;

    if (h < n_heads) {
        uint qbase = h * hd;
        float ss = 0.0f;
        for (uint i = tid; i < half_hd; i += 64u) {
            float v0 = asfloat(t0.Load((qbase + i) << 2));
            float v1 = asfloat(t0.Load((qbase + i + half_hd) << 2));
            float cs = asfloat(t3.Load((rope_base + i) << 2));
            float sn = asfloat(t4.Load((rope_base + i) << 2));
            float r0 = v0 * cs - v1 * sn;
            float r1 = v0 * sn + v1 * cs;
            u0.Store((qbase + i) << 2, asuint(r0));
            u0.Store((qbase + i + half_hd) << 2, asuint(r1));
            ss += r0 * r0 + r1 * r1;
        }
        if ((flags & 1u) != 0u) {
            float inv = rsqrt(wg_sum(ss, tid, 64u) / (float)hd + eps);
            for (uint i = tid; i < hd; i += 64u) {
                float qv = asfloat(u0.Load((qbase + i) << 2));
                u0.Store((qbase + i) << 2, asuint(qv * inv));
            }
        }
    } else {
        uint kvh = h - n_heads;
        if (kvh >= n_kv) return;
        uint kbase = kvh * hd;
        uint slot = (kv_type == 0u) ? (pos * kv_dim + kbase) : kbase;

        float k_ss = 0.0f;
        for (uint i = tid; i < half_hd; i += 64u) {
            float k0 = asfloat(t1.Load((k_in_off + kbase + i) << 2));
            float k1 = asfloat(t1.Load((k_in_off + kbase + i + half_hd) << 2));
            float cs = asfloat(t3.Load((rope_base + i) << 2));
            float sn = asfloat(t4.Load((rope_base + i) << 2));
            float rk0 = k0 * cs - k1 * sn;
            float rk1 = k0 * sn + k1 * cs;
            k_ss += rk0 * rk0 + rk1 * rk1;
            u1.Store((slot + i) << 2, asuint(rk0));
            u1.Store((slot + i + half_hd) << 2, asuint(rk1));
        }
        if ((flags & 1u) != 0u) {
            float inv = rsqrt(wg_sum(k_ss, tid, 64u) / (float)hd + eps);
            for (uint i = tid; i < hd; i += 64u) {
                float kv = asfloat(u1.Load((slot + i) << 2)) * inv;
                u1.Store((slot + i) << 2, asuint(kv));
            }
        }
        for (uint i = tid; i < hd; i += 64u) {
            float vv = asfloat(t2.Load((v_in_off + kbase + i) << 2));
            if ((flags & 2u) != 0u) {
                if (layer_idx == 0u) {
                    u3.Store((v0_off + kbase + i) << 2, asuint(vv));
                } else {
                    float v0 = asfloat(u3.Load((v0_off + kbase + i) << 2));
                    vv = 0.5f * (vv + v0);
                }
            }
            u2.Store((slot + i) << 2, asuint(vv));
        }
    }
}

/* Separate clean FP16/INT8 KV quantize pass to avoid in-place overwrite races */
SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void kv_pack_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = n_kv, p1 = hd, p2 = pos, p3 = kv_type (1=FP16, 2=INT8), p4 = scale_off_bytes */
    uint n_kv = p0, hd = p1, pos = p2, kv_type = p3, scale_off_bytes = p4;
    uint kvh = gpid.x;
    if (kvh >= n_kv) return;
    uint tid = gtid.x;
    uint kv_dim = n_kv * hd;
    uint slot = pos * kv_dim + kvh * hd;
    uint src_off = kvh * hd;

    if (kv_type == 1u) {
        /* Pack pairs of FP16 safely (each thread owns an even index 2*i) */
        uint h2 = hd >> 1;
        for (uint i = tid; i < h2; i += 64u) {
            float k0 = asfloat(t0.Load((src_off + 2u * i) << 2));
            float k1 = asfloat(t0.Load((src_off + 2u * i + 1u) << 2));
            float v0 = asfloat(t1.Load((src_off + 2u * i) << 2));
            float v1 = asfloat(t1.Load((src_off + 2u * i + 1u) << 2));
            uint pk = (f32tof16(k0) & 0xFFFFu) | (f32tof16(k1) << 16);
            uint pv = (f32tof16(v0) & 0xFFFFu) | (f32tof16(v1) << 16);
            u0.Store((slot + 2u * i) << 1, pk);
            u1.Store((slot + 2u * i) << 1, pv);
        }
    } else if (kv_type == 2u) {
        float kmx = 0.0f, vmx = 0.0f;
        for (uint i = tid; i < hd; i += 64u) {
            kmx = max(kmx, abs(asfloat(t0.Load((src_off + i) << 2))));
            vmx = max(vmx, abs(asfloat(t1.Load((src_off + i) << 2))));
        }
        float ks = wg_max(kmx, tid, 64u);
        float vs = wg_max(vmx, tid, 64u);
        ks = (ks > 1e-12f) ? (ks / 127.0f) : 1.0f;
        vs = (vs > 1e-12f) ? (vs / 127.0f) : 1.0f;
        if (tid == 0u) {
            uint soff = scale_off_bytes + ((pos * n_kv + kvh) << 2);
            u0.Store(soff, asuint(ks));
            u1.Store(soff, asuint(vs));
        }
        float iks = 1.0f / ks, ivs = 1.0f / vs;
        uint h4 = hd >> 2;
        for (uint i = tid; i < h4; i += 64u) {
            uint pk = 0u, pv = 0u;
            [unroll]
            for (uint j = 0u; j < 4u; j++) {
                float kf = asfloat(t0.Load((src_off + 4u * i + j) << 2)) * iks;
                float vf = asfloat(t1.Load((src_off + 4u * i + j) << 2)) * ivs;
                int kq = clamp((int)(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f)), -127, 127);
                int vq = clamp((int)(vf >= 0.0f ? (vf + 0.5f) : (vf - 0.5f)), -127, 127);
                pk |= ((uint)(kq & 0xFF)) << (j << 3);
                pv |= ((uint)(vq & 0xFF)) << (j << 3);
            }
            u0.Store(slot + (i << 2), pk);
            u1.Store(slot + (i << 2), pv);
        }
    }
}

/* ---------------- 9. Online FlashDecoding GQA Attention (hd <= 256, FP32/FP16/INT8 KV) ----------------
 * p0 = n_heads, p1 = n_kv, p2 = hd, p3 = pos, p4 = kv_type (0=FP32, 1=FP16, 2=INT8), p5 = scale_off_bytes
 * t0 = q [n_heads * hd], t1 = k_cache, t2 = v_cache, u0 = xb2 [n_heads * hd] */
float load_kv_val(ByteAddressBuffer buf, uint elem_idx, uint kv_type, float i8_scale) {
    if (kv_type == 1u) {
        return read_f16_buf(buf, elem_idx);
    } else if (kv_type == 2u) {
        uint word = buf.Load(elem_idx & ~3u);
        int b = ((int)(word << (24u - ((elem_idx & 3u) << 3)))) >> 24;
        return (float)b * i8_scale;
    }
    return asfloat(buf.Load(elem_idx << 2));
}

SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void gqa_attn_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint n_heads = p0, n_kv = p1, hd = p2, pos = p3, kv_type = p4, scale_off_bytes = p5;
    uint h = gpid.x;
    if (h >= n_heads) return;
    uint tid = gtid.x;
    uint kv_mul = n_heads / n_kv;
    uint kvh = h / kv_mul;
    uint kv_dim = n_kv * hd;
    float inv_sqrt_hd = rsqrt((float)hd);
    uint qbase = h * hd;

    float q_reg[4];
    float o_reg[4];
    [unroll]
    for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 64u;
        q_reg[j] = (idx < hd) ? asfloat(t0.Load((qbase + idx) << 2)) : 0.0f;
        o_reg[j] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (uint t = 0u; t <= pos; t++) {
        uint toff = t * kv_dim + kvh * hd;
        float ks = 1.0f, vs = 1.0f;
        if (kv_type == 2u) {
            uint soff = scale_off_bytes + ((t * n_kv + kvh) << 2);
            ks = asfloat(t1.Load(soff));
            vs = asfloat(t2.Load(soff));
        }
        float partial = 0.0f;
        [unroll]
        for (uint j = 0u; j < 4u; j++) {
            uint idx = tid + j * 64u;
            if (idx < hd) {
                partial += q_reg[j] * load_kv_val(t1, toff + idx, kv_type, ks);
            }
        }
        float score = wg_sum(partial, tid, 64u) * inv_sqrt_hd;
        float new_m = max(m_max, score);
        float alpha = exp(m_max - new_m);
        float beta  = exp(score - new_m);
        l_sum = l_sum * alpha + beta;
        m_max = new_m;
        [unroll]
        for (uint j = 0u; j < 4u; j++) {
            uint idx = tid + j * 64u;
            if (idx < hd) {
                o_reg[j] = o_reg[j] * alpha + beta * load_kv_val(t2, toff + idx, kv_type, vs);
            }
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    [unroll]
    for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 64u;
        if (idx < hd) {
            u0.Store((qbase + idx) << 2, asuint(o_reg[j] * inv_l));
        }
    }
}

/* ---------------- 10. Batched Prefill GEMM (B <= 16 tokens share one weight sweep) ----------------
 * Grid: (rows, 1, 1); numthreads(64). One WG loads row r weights once and updates B=p3 outputs!
 * p0 = rows, p1 = cols, p2 = padded_cols, p3 = B (<= 16), p4 = out_stride, p5 = in_stride */
SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void gemm_fp32_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1, B = p3, out_str = p4, in_str = p5;
    uint r = gpid.x;
    if (r >= rows) return;
    uint tid = gtid.x;
    float acc[16];
    [unroll] for (uint k = 0u; k < 16u; k++) acc[k] = 0.0f;
    uint rbase = r * cols;
    for (uint c = tid; c < cols; c += 64u) {
        float w = asfloat(t0.Load((rbase + c) << 2));
        for (uint k = 0u; k < B; k++) {
            acc[k] += w * asfloat(t1.Load((k * in_str + c) << 2));
        }
    }
    for (uint k = 0u; k < B; k++) {
        float tot = wg_sum(acc[k], tid, 64u);
        if (tid == 0u) u0.Store((k * out_str + r) << 2, asuint(tot));
    }
}

SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void gemm_q4_0_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, padded_cols = p2, B = p3, out_str = p4, in_str = p5;
    uint r = gpid.x;
    if (r >= rows) return;
    uint tid = gtid.x;
    uint nb = padded_cols >> 5;
    uint qbase = r * (padded_cols >> 1);
    uint sbase = r * nb;
    float acc[16];
    [unroll] for (uint k = 0u; k < 16u; k++) acc[k] = 0.0f;
    for (uint b = tid; b < nb; b += 64u) {
        uint4 q4 = t0.Load4(qbase + (b << 4));
        float sc = read_f16_buf(t1, sbase + b);
        float wv[32];
        [unroll]
        for (uint w = 0u; w < 4u; w++) {
            uint word = (w == 0u) ? q4.x : ((w == 1u) ? q4.y : ((w == 2u) ? q4.z : q4.w));
            [unroll]
            for (uint j = 0u; j < 8u; j++) {
                wv[(w << 3) + j] = ((float)((word >> (j << 2)) & 0xFu) - 8.0f) * sc;
            }
        }
        for (uint k = 0u; k < B; k++) {
            uint xb = k * in_str + (b << 5);
            float bs = 0.0f;
            [unroll]
            for (uint j = 0u; j < 32u; j++) {
                bs += wv[j] * asfloat(t2.Load((xb + j) << 2));
            }
            acc[k] += bs;
        }
    }
    for (uint k = 0u; k < B; k++) {
        float tot = wg_sum(acc[k], tid, 64u);
        if (tid == 0u) u0.Store((k * out_str + r) << 2, asuint(tot));
    }
}

SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void gemm_t158_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1, padded_cols = p2, B = p3, out_str = p4, in_str = p5;
    uint r = gpid.x;
    if (r >= rows) return;
    uint tid = gtid.x;
    uint ng = padded_cols / 5u;
    uint n16 = ng >> 4;
    uint qbase = r * ng;
    float acc[16];
    [unroll] for (uint k = 0u; k < 16u; k++) acc[k] = 0.0f;
    for (uint blk = tid; blk < n16; blk += 64u) {
        uint4 q4 = t0.Load4(qbase + (blk << 4));
        uint cbase = blk * 80u;
        [unroll]
        for (uint w = 0u; w < 4u; w++) {
            uint word = (w == 0u) ? q4.x : ((w == 1u) ? q4.y : ((w == 2u) ? q4.z : q4.w));
            [unroll]
            for (uint m = 0u; m < 4u; m++) {
                uint c = cbase + ((w << 2) + m) * 5u;
                uint qb = (word >> (m << 3)) & 0xFFu;
                uint q0 = (qb * 0xAAABu) >> 17; float tr0 = (float)(qb - q0 * 3u) - 1.0f;
                uint q1 = (q0 * 0xAAABu) >> 17; float tr1 = (float)(q0 - q1 * 3u) - 1.0f;
                uint q2 = (q1 * 0xAAABu) >> 17; float tr2 = (float)(q1 - q2 * 3u) - 1.0f;
                uint q3 = (q2 * 0xAAABu) >> 17; float tr3 = (float)(q2 - q3 * 3u) - 1.0f;
                float tr4 = (float)q3 - 1.0f;
                for (uint k = 0u; k < B; k++) {
                    uint xb = k * in_str + c;
                    float s = 0.0f;
                    if (c + 0u < cols) s += tr0 * asfloat(t2.Load((xb + 0u) << 2));
                    if (c + 1u < cols) s += tr1 * asfloat(t2.Load((xb + 1u) << 2));
                    if (c + 2u < cols) s += tr2 * asfloat(t2.Load((xb + 2u) << 2));
                    if (c + 3u < cols) s += tr3 * asfloat(t2.Load((xb + 3u) << 2));
                    if (c + 4u < cols) s += tr4 * asfloat(t2.Load((xb + 4u) << 2));
                    acc[k] += s;
                }
            }
        }
    }
    float sc = read_f16_buf(t1, r);
    for (uint k = 0u; k < B; k++) {
        float tot = wg_sum(acc[k], tid, 64u);
        if (tid == 0u) u0.Store((k * out_str + r) << 2, asuint(tot * sc));
    }
}

/* ---------------- 2b. Block Attention Residuals (arXiv:2603.15031) ----------------
 * p0 = d, p1 = n_comp, p2 = has_p, p3 = asuint(eps), p4 = dst_off_elems, p5 = mode, p6 = B_stride (0/1 for decode)
 *   mode 0: DepthAttn from t0 (ar_pool[8,B,d]) + t1 (ar_p[B,d]) with query t2 (w_q[d]) -> u0[b*d..]
 *   mode 1: Copy t0[b*d..] -> u0[dst_off + b*d..] (init ar_pool[0] from x)
 *   mode 2: Copy t1[b*d..] -> u0[dst_off + b*d..] (commit ar_p -> ar_pool[n_comp]) */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void attnres_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint d = p0, n_comp = p1, has_p = p2, dst_off = p4, mode = p5;
    uint B_stride = (p6 > 0u) ? p6 : 1u;
    uint b = gpid.x;
    uint b_off = b * d;
    float eps = asfloat(p3);
    uint tid = gtid.x;
    if (mode == 1u) {
        for (uint i = tid; i < d; i += 256u) u0.Store((dst_off + b_off + i) << 2, t0.Load((b_off + i) << 2));
        return;
    }
    if (mode == 2u) {
        for (uint i = tid; i < d; i += 256u) u0.Store((dst_off + b_off + i) << 2, t1.Load((b_off + i) << 2));
        return;
    }
    uint K = n_comp + has_p;
    if (K <= 1u) {
        for (uint i = tid; i < d; i += 256u) u0.Store((b_off + i) << 2, t0.Load((b_off + i) << 2));
        return;
    }
    float z[8];
    float alpha[8];
    float mx = -1e30f;
    for (uint k = 0u; k < K; k++) {
        float ss = 0.0f;
        float dw = 0.0f;
        uint sbase = (k < n_comp) ? ((k * B_stride + b) * d) : b_off;
        for (uint i = tid; i < d; i += 256u) {
            float v = (k < n_comp) ? asfloat(t0.Load((sbase + i) << 2)) : asfloat(t1.Load((sbase + i) << 2));
            ss += v * v;
            dw += asfloat(t2.Load(i << 2)) * v;
        }
        float inv_k = rsqrt(wg_sum(ss, tid, 256u) / (float)d + eps);
        float zk = wg_sum(dw, tid, 256u) * inv_k;
        z[k] = zk;
        if (zk > mx) mx = zk;
    }
    float se = 0.0f;
    for (uint k = 0u; k < K; k++) {
        alpha[k] = exp(z[k] - mx);
        se += alpha[k];
    }
    float inv_se = 1.0f / se;
    for (uint k = 0u; k < K; k++) alpha[k] *= inv_se;

    for (uint i = tid; i < d; i += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < K; k++) {
            uint sbase = (k < n_comp) ? ((k * B_stride + b) * d) : b_off;
            float v = (k < n_comp) ? asfloat(t0.Load((sbase + i) << 2)) : asfloat(t1.Load((sbase + i) << 2));
            acc += alpha[k] * v;
        }
        u0.Store((b_off + i) << 2, asuint(acc));
    }
}

/* ---------------- 10b. MoE Router (DeepSeek-V3 style, zero CPU sync) ----------------
 * p0 = d_model, p1 = n_experts (<=32), p2 = top_k (<=4)
 * t0 = x [d], t1 = router_w [E, d], t2 = router_bias [E]
 * u0 = moe_route_buf: uint[0..3] = expert idx, float[4..7] = normalized weight */
groupshared float g_moe_s[32];
groupshared float g_moe_b[32];

SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void moe_route_rdna3(uint3 gtid : SV_GroupThreadID) {
    uint d = p0;
    uint E = min(p1, 32u);
    uint K = min(p2, min(4u, E));
    uint tid = gtid.x;
    for (uint e = 0u; e < E; e++) {
        uint rbase = e * d;
        float dot_v = 0.0f;
        for (uint c = tid; c < d; c += 256u) {
            dot_v += asfloat(t1.Load((rbase + c) << 2)) * asfloat(t0.Load(c << 2));
        }
        float tot = wg_sum(dot_v, tid, 256u);
        if (tid == 0u) {
            float se = 1.0f / (1.0f + exp(-tot));
            g_moe_s[e] = se;
            g_moe_b[e] = se + asfloat(t2.Load(e << 2));
        }
    }
    if (tid == 0u) {
        uint idx[4] = { 0u, 0u, 0u, 0u };
        float sum_s = 0.0f;
        for (uint j = 0u; j < K; j++) {
            uint best_e = 0u;
            float best_v = -1e30f;
            for (uint e = 0u; e < E; e++) {
                bool used = false;
                for (uint p = 0u; p < j; p++) {
                    if (idx[p] == e) used = true;
                }
                if (used) continue;
                if (g_moe_b[e] > best_v) {
                    best_v = g_moe_b[e];
                    best_e = e;
                }
            }
            idx[j] = best_e;
            sum_s += g_moe_s[best_e];
        }
        float inv = 1.0f / (sum_s + 1e-6f);
        for (uint j = 0u; j < K; j++) {
            u0.Store(j << 2, idx[j]);
            u0.Store((4u + j) << 2, asuint(g_moe_s[idx[j]] * inv));
        }
    }
}

/* ---------------- 11. Softcap & GPU Argmax ---------------- */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void softcap_rdna3(uint3 gid : SV_DispatchThreadID) {
    uint total = p0 * max(p1, 1u);
    if (gid.x >= total) return;
    float v = asfloat(u0.Load(gid.x << 2));
    u0.Store(gid.x << 2, asuint(30.0f * tanh(v / 30.0f)));
}

groupshared float g_am_val[256];
groupshared uint  g_am_idx[256];

SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void argmax_rdna3(uint3 gtid : SV_GroupThreadID) {
    uint V = p0;
    uint out_slot = p1; /* index inside u0 uint array for burst output */
    uint temp_u = p2;   /* 0u = bit-exact greedy argmax; else asuint(temp) */
    uint min_p_u = p3;  /* asuint(min_p) */
    uint rng_seed = p4;
    uint tid = gtid.x;
    float bv = -1e30f;
    uint  bi = 0u;
    for (uint i = tid; i < V; i += 256u) {
        float v = asfloat(t0.Load(i << 2));
        if (v > bv) { bv = v; bi = i; }
    }
    g_am_val[tid] = bv;
    g_am_idx[tid] = bi;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float rv = g_am_val[tid + s];
            uint  ri = g_am_idx[tid + s];
            if (rv > g_am_val[tid] || (rv == g_am_val[tid] && ri < g_am_idx[tid])) {
                g_am_val[tid] = rv;
                g_am_idx[tid] = ri;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (temp_u == 0u) {
        if (tid == 0u) u0.Store(out_slot << 2, g_am_idx[0]);
        return;
    }

    float max_v = g_am_val[0];
    uint  max_i = g_am_idx[0];
    GroupMemoryBarrierWithGroupSync();

    float temp = max(asfloat(temp_u), 1e-6f);
    float min_p = asfloat(min_p_u);
    float cut = (min_p > 0.0f) ? (max_v + temp * log(min_p)) : -1e30f;

    float sbv = -1e30f;
    uint  sbi = max_i;
    for (uint i = tid; i < V; i += 256u) {
        float v = asfloat(t0.Load(i << 2));
        if (v >= cut) {
            uint h = rng_seed ^ (out_slot * 2654435761u) ^ (i * 2246822519u);
            h ^= h >> 16;
            h *= 2246822507u;
            h ^= h >> 13;
            h *= 3266489909u;
            h ^= h >> 16;
            float u = ((float)(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
            float score = (v - max_v) / temp - log(-log(u));
            if (score > sbv || (score == sbv && i < sbi)) {
                sbv = score;
                sbi = i;
            }
        }
    }
    g_am_val[tid] = sbv;
    g_am_idx[tid] = sbi;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float rv = g_am_val[tid + s];
            uint  ri = g_am_idx[tid + s];
            if (rv > g_am_val[tid] || (rv == g_am_val[tid] && ri < g_am_idx[tid])) {
                g_am_val[tid] = rv;
                g_am_idx[tid] = ri;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) u0.Store(out_slot << 2, g_am_idx[0]);
}

/* ============================================================================
 * 12. Batched Decode Kernels (B <= 8 lockstep streams, shared weight sweeps)
 * ============================================================================ */

/* ---- 12a. GEMM FP16 (B <= 16, e.g. FP16 lm_head) ----
 * p0 = rows, p1 = cols, p2 = padded_cols, p3 = B (<= 16), p4 = out_stride, p5 = in_stride
 * t0 = W FP16 [rows, cols], t1 = in_x [B, in_stride], u0 = out_y [B, out_stride] */
SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void gemm_fp16_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1, B = min(p3, 16u), out_str = p4, in_str = p5;
    uint r = gpid.x;
    if (r >= rows) return;
    uint tid = gtid.x;
    float acc[16];
    [unroll] for (uint k = 0u; k < 16u; k++) acc[k] = 0.0f;
    uint rbase = r * cols;
    if ((cols & 7u) == 0u && (in_str & 3u) == 0u) {
        uint c8 = cols >> 3;
        for (uint i = tid; i < c8; i += 64u) {
            uint col = i << 3;
            uint4 hw = t0.Load4((rbase + col) << 1);
            float4 w0 = float4(f16tof32(hw.x & 0xFFFFu), f16tof32(hw.x >> 16),
                               f16tof32(hw.y & 0xFFFFu), f16tof32(hw.y >> 16));
            float4 w1 = float4(f16tof32(hw.z & 0xFFFFu), f16tof32(hw.z >> 16),
                               f16tof32(hw.w & 0xFFFFu), f16tof32(hw.w >> 16));
            for (uint k = 0u; k < B; k++) {
                uint xb = (k * in_str + col) << 2;
                float4 x0 = asfloat(t1.Load4(xb));
                float4 x1 = asfloat(t1.Load4(xb + 16u));
                acc[k] += dot(w0, x0) + dot(w1, x1);
            }
        }
    } else {
        for (uint c = tid; c < cols; c += 64u) {
            float w = read_f16_buf(t0, rbase + c);
            for (uint k = 0u; k < B; k++) {
                acc[k] += w * asfloat(t1.Load((k * in_str + c) << 2));
            }
        }
    }
    for (uint k = 0u; k < B; k++) {
        float tot = wg_sum(acc[k], tid, 64u);
        if (tid == 0u) u0.Store((k * out_str + r) << 2, asuint(tot));
    }
}

/* ---- 12b. Batched Embedding Lookup (B <= 8) ----
 * p0 = d_model, p1 = B (<= 8), p2 = vocab_size, p3 = read_from_t1 (0: p6..p13, 1: t1[p4 + b])
 * p4 = prev_slot_base (in out_tok uint elems), p6..p13 = first_tokens[0..7]
 * t0 = token_emb [V, d] FP32, t1 = b_out_tok, u0 = px [B, d] */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void embed_lookup_batch_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint d = p0, B = min(p1, 8u);
    uint b = gpid.x;
    if (b >= B) return;
    uint tok = 0u;
    if (p3 != 0u) {
        tok = t1.Load((p4 + b) << 2);
    } else {
        uint ftoks[8] = { p6, p7, p8, p9, p10, p11, p12, p13 };
        tok = ftoks[b];
    }
    if (tok >= p2) tok = 0u;
    uint sbase = tok * d;
    uint dbase = b * d;
    for (uint i = gtid.x; i < d; i += 256u) {
        u0.Store((dbase + i) << 2, t0.Load((sbase + i) << 2));
    }
}

/* ---- 12c. Batched RoPE + Optional QKNorm + Optional VRes + KV Store (FP32/FP16/INT8) ----
 * Grid: (n_heads + n_kv_heads, B, 1), numthreads(64, 1, 1). head_dim <= 256.
 * p0 = n_heads, p1 = n_kv_heads, p2 = head_dim, p3 = pos, p4 = B
 * p5 = arch_flags, p6 = layer_idx, p7 = kv_type (0=FP32, 1=FP16, 2=INT8), p8 = asuint(rms_eps)
 * p9 = scale_off_bytes, p10 = k_in_off (q_dim), p11 = v_in_off (q_dim+kv_dim)
 * p12 = kv_stride_bytes (per-stream KV cache byte stride, 256B aligned), p13 = qkv_dim
 * t0 = pqkv [B, qkv_dim], t3 = rope_cos, t4 = rope_sin
 * u0 = pq_rot [B, q_dim], u1 = b_k_cache, u2 = b_v_cache, u3 = pv0 [B, kv_dim] */
groupshared float g_brk[256];
groupshared float g_brv[256];

SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void rope_qk_kv_batch_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint n_heads = p0, n_kv = p1, hd = p2, pos = p3, B = p4;
    uint flags = p5, layer_idx = p6, kv_type = p7;
    float eps = asfloat(p8);
    uint scale_off_bytes = p9;
    uint k_in_off = p10, v_in_off = p11;
    uint kv_stride_bytes = p12, qkv_dim = p13;

    uint h = gpid.x;
    uint bi = gpid.y;
    if (bi >= B) return;
    uint tid = gtid.x;
    uint half_hd = hd >> 1;
    uint q_dim = n_heads * hd;
    uint kv_dim = n_kv * hd;
    uint rope_base = pos * half_hd;
    uint qkv_base = bi * qkv_dim;

    if (h < n_heads) {
        uint qin = qkv_base + h * hd;
        uint qout = bi * q_dim + h * hd;
        float ss = 0.0f;
        for (uint i = tid; i < half_hd; i += 64u) {
            float v0 = asfloat(t0.Load((qin + i) << 2));
            float v1 = asfloat(t0.Load((qin + i + half_hd) << 2));
            float cs = asfloat(t3.Load((rope_base + i) << 2));
            float sn = asfloat(t4.Load((rope_base + i) << 2));
            float r0 = v0 * cs - v1 * sn;
            float r1 = v0 * sn + v1 * cs;
            u0.Store((qout + i) << 2, asuint(r0));
            u0.Store((qout + i + half_hd) << 2, asuint(r1));
            ss += r0 * r0 + r1 * r1;
        }
        if ((flags & 1u) != 0u) {
            float inv = rsqrt(wg_sum(ss, tid, 64u) / (float)hd + eps);
            for (uint i = tid; i < hd; i += 64u) {
                float qv = asfloat(u0.Load((qout + i) << 2));
                u0.Store((qout + i) << 2, asuint(qv * inv));
            }
        }
    } else {
        uint kvh = h - n_heads;
        if (kvh >= n_kv) return;
        uint kbase = kvh * hd;
        uint kin = qkv_base + k_in_off + kbase;
        uint vin = qkv_base + v_in_off + kbase;
        uint v0_off = bi * kv_dim + kbase;
        uint kv_base_bytes = bi * kv_stride_bytes;
        uint slot = pos * kv_dim + kbase;

        float k_ss = 0.0f;
        for (uint i = tid; i < half_hd; i += 64u) {
            float k0 = asfloat(t0.Load((kin + i) << 2));
            float k1 = asfloat(t0.Load((kin + i + half_hd) << 2));
            float cs = asfloat(t3.Load((rope_base + i) << 2));
            float sn = asfloat(t4.Load((rope_base + i) << 2));
            float rk0 = k0 * cs - k1 * sn;
            float rk1 = k0 * sn + k1 * cs;
            k_ss += rk0 * rk0 + rk1 * rk1;
            if (kv_type == 0u) {
                u1.Store(kv_base_bytes + ((slot + i) << 2), asuint(rk0));
                u1.Store(kv_base_bytes + ((slot + i + half_hd) << 2), asuint(rk1));
            } else {
                g_brk[i] = rk0;
                g_brk[i + half_hd] = rk1;
            }
        }
        if ((flags & 1u) != 0u) {
            float inv = rsqrt(wg_sum(k_ss, tid, 64u) / (float)hd + eps);
            for (uint i = tid; i < hd; i += 64u) {
                if (kv_type == 0u) {
                    uint addr = kv_base_bytes + ((slot + i) << 2);
                    u1.Store(addr, asuint(asfloat(u1.Load(addr)) * inv));
                } else {
                    g_brk[i] *= inv;
                }
            }
        }
        for (uint i = tid; i < hd; i += 64u) {
            float vv = asfloat(t0.Load((vin + i) << 2));
            if ((flags & 2u) != 0u) {
                if (layer_idx == 0u) {
                    u3.Store((v0_off + i) << 2, asuint(vv));
                } else {
                    float v0 = asfloat(u3.Load((v0_off + i) << 2));
                    vv = 0.5f * (vv + v0);
                }
            }
            if (kv_type == 0u) {
                u2.Store(kv_base_bytes + ((slot + i) << 2), asuint(vv));
            } else {
                g_brv[i] = vv;
            }
        }
        if (kv_type == 1u) {
            GroupMemoryBarrierWithGroupSync();
            uint h2 = hd >> 1;
            for (uint i = tid; i < h2; i += 64u) {
                uint pk = (f32tof16(g_brk[2u * i]) & 0xFFFFu) | (f32tof16(g_brk[2u * i + 1u]) << 16);
                uint pv = (f32tof16(g_brv[2u * i]) & 0xFFFFu) | (f32tof16(g_brv[2u * i + 1u]) << 16);
                u1.Store(kv_base_bytes + ((slot + 2u * i) << 1), pk);
                u2.Store(kv_base_bytes + ((slot + 2u * i) << 1), pv);
            }
        } else if (kv_type == 2u) {
            GroupMemoryBarrierWithGroupSync();
            float kmx = 0.0f, vmx = 0.0f;
            for (uint i = tid; i < hd; i += 64u) {
                kmx = max(kmx, abs(g_brk[i]));
                vmx = max(vmx, abs(g_brv[i]));
            }
            float ks = wg_max(kmx, tid, 64u);
            float vs = wg_max(vmx, tid, 64u);
            ks = (ks > 1e-12f) ? (ks / 127.0f) : 1.0f;
            vs = (vs > 1e-12f) ? (vs / 127.0f) : 1.0f;
            if (tid == 0u) {
                uint soff = kv_base_bytes + scale_off_bytes + ((pos * n_kv + kvh) << 2);
                u1.Store(soff, asuint(ks));
                u2.Store(soff, asuint(vs));
            }
            float iks = 1.0f / ks, ivs = 1.0f / vs;
            uint h4 = hd >> 2;
            for (uint i = tid; i < h4; i += 64u) {
                uint pk = 0u, pv = 0u;
                [unroll]
                for (uint j = 0u; j < 4u; j++) {
                    float kf = g_brk[4u * i + j] * iks;
                    float vf = g_brv[4u * i + j] * ivs;
                    int kq = clamp((int)(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f)), -127, 127);
                    int vq = clamp((int)(vf >= 0.0f ? (vf + 0.5f) : (vf - 0.5f)), -127, 127);
                    pk |= ((uint)(kq & 0xFF)) << (j << 3);
                    pv |= ((uint)(vq & 0xFF)) << (j << 3);
                }
                u1.Store(kv_base_bytes + slot + (i << 2), pk);
                u2.Store(kv_base_bytes + slot + (i << 2), pv);
            }
        }
    }
}

/* ---- 12d. Batched Online FlashDecoding GQA Attention (hd <= 256, FP32/FP16/INT8 KV) ----
 * Grid: (n_heads, B, 1), numthreads(64, 1, 1).
 * p0 = n_heads, p1 = n_kv, p2 = hd, p3 = pos, p4 = kv_type, p5 = scale_off_bytes
 * p6 = kv_stride_bytes, p7 = B
 * t0 = pq_rot [B, q_dim], t1 = b_k_cache, t2 = b_v_cache, u0 = pxb2 [B, q_dim] */
float load_kv_val_off(ByteAddressBuffer buf, uint base_bytes, uint elem_idx, uint kv_type, float i8_scale) {
    if (kv_type == 1u) {
        uint bo = base_bytes + (elem_idx << 1);
        uint word = buf.Load(bo & ~3u);
        uint hv = (bo & 2u) ? (word >> 16) : (word & 0xFFFFu);
        return f16tof32(hv);
    } else if (kv_type == 2u) {
        uint bo = base_bytes + elem_idx;
        uint word = buf.Load(bo & ~3u);
        int bv = ((int)(word << (24u - ((bo & 3u) << 3)))) >> 24;
        return (float)bv * i8_scale;
    }
    return asfloat(buf.Load(base_bytes + (elem_idx << 2)));
}

SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void gqa_attn_batch_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint n_heads = p0, n_kv = p1, hd = p2, pos = p3, kv_type = p4, scale_off_bytes = p5;
    uint kv_stride_bytes = p6, B = p7;
    uint h = gpid.x;
    uint bi = gpid.y;
    if (h >= n_heads || bi >= B) return;
    uint tid = gtid.x;
    uint kv_mul = n_heads / n_kv;
    uint kvh = h / kv_mul;
    uint q_dim = n_heads * hd;
    uint kv_dim = n_kv * hd;
    float inv_sqrt_hd = rsqrt((float)hd);
    uint qbase = bi * q_dim + h * hd;
    uint kv_base_bytes = bi * kv_stride_bytes;

    float q_reg[4];
    float o_reg[4];
    [unroll]
    for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 64u;
        q_reg[j] = (idx < hd) ? asfloat(t0.Load((qbase + idx) << 2)) : 0.0f;
        o_reg[j] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (uint t = 0u; t <= pos; t++) {
        uint toff = t * kv_dim + kvh * hd;
        float ks = 1.0f, vs = 1.0f;
        if (kv_type == 2u) {
            uint soff = kv_base_bytes + scale_off_bytes + ((t * n_kv + kvh) << 2);
            ks = asfloat(t1.Load(soff));
            vs = asfloat(t2.Load(soff));
        }
        float partial = 0.0f;
        [unroll]
        for (uint j = 0u; j < 4u; j++) {
            uint idx = tid + j * 64u;
            if (idx < hd) {
                partial += q_reg[j] * load_kv_val_off(t1, kv_base_bytes, toff + idx, kv_type, ks);
            }
        }
        float score = wg_sum(partial, tid, 64u) * inv_sqrt_hd;
        float new_m = max(m_max, score);
        float alpha = exp(m_max - new_m);
        float beta  = exp(score - new_m);
        l_sum = l_sum * alpha + beta;
        m_max = new_m;
        [unroll]
        for (uint j = 0u; j < 4u; j++) {
            uint idx = tid + j * 64u;
            if (idx < hd) {
                o_reg[j] = o_reg[j] * alpha + beta * load_kv_val_off(t2, kv_base_bytes, toff + idx, kv_type, vs);
            }
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    [unroll]
    for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 64u;
        if (idx < hd) {
            u0.Store((qbase + idx) << 2, asuint(o_reg[j] * inv_l));
        }
    }
}

/* ---- 12e. Batched MoE Router (Grid: (B, 1, 1), numthreads(256, 1, 1)) ----
 * p0 = d_model, p1 = n_experts (<= 32), p2 = top_k (<= 4), p3 = B
 * t0 = pxb [B, d], t1 = router_w [E, d], t2 = router_bias [E]
 * u0 = b_moe_route_buf [B * 8 uints]: per item b at byte off b*32: uint[0..3]=idx, float[4..7]=weight */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void moe_route_batch_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint d = p0;
    uint E = min(p1, 32u);
    uint K = min(p2, min(4u, E));
    uint bi = gpid.x;
    if (bi >= p3) return;
    uint tid = gtid.x;
    uint xbase = bi * d;
    for (uint e = 0u; e < E; e++) {
        uint rbase = e * d;
        float dot_v = 0.0f;
        for (uint c = tid; c < d; c += 256u) {
            dot_v += asfloat(t1.Load((rbase + c) << 2)) * asfloat(t0.Load((xbase + c) << 2));
        }
        float tot = wg_sum(dot_v, tid, 256u);
        if (tid == 0u) {
            float se = 1.0f / (1.0f + exp(-tot));
            g_moe_s[e] = se;
            g_moe_b[e] = se + asfloat(t2.Load(e << 2));
        }
    }
    if (tid == 0u) {
        uint idx[4] = { 0u, 0u, 0u, 0u };
        float sum_s = 0.0f;
        for (uint j = 0u; j < K; j++) {
            uint best_e = 0u;
            float best_v = -1e30f;
            for (uint e = 0u; e < E; e++) {
                bool used = false;
                for (uint q = 0u; q < j; q++) {
                    if (idx[q] == e) used = true;
                }
                if (used) continue;
                if (g_moe_b[e] > best_v) {
                    best_v = g_moe_b[e];
                    best_e = e;
                }
            }
            idx[j] = best_e;
            sum_s += g_moe_s[best_e];
        }
        float inv = 1.0f / (sum_s + 1e-6f);
        uint ob = bi << 3;
        for (uint j = 0u; j < K; j++) {
            u0.Store((ob + j) << 2, idx[j]);
            u0.Store((ob + 4u + j) << 2, asuint(g_moe_s[idx[j]] * inv));
        }
    }
}

/* ---- 12f. Expert-Coalesced MoE GEMM T158 (B <= 8, Grid: (rows, E, 1)) ----
 * Skips any expert not selected by any stream in ~5 cycles; sweeps each active expert row ONCE!
 * p0 = rows, p1 = cols, p2 = padded_cols, p3 = B (<= 8), p4 = K (<= 4)
 * p5 = out_stride, p6 = in_stride, p7 = q_stride_bytes, p8 = s_stride_elems
 * p9 = in_from_slot (0: in_idx = b, 1: in_idx = b*K+j), p10 = apply_route_w (0: 1.0, 1: route_w)
 * t0 = exp_q, t1 = exp_scales FP16, t2 = in_x, t5 = b_moe_route_buf, u0 = out_y [B*K, out_stride] */
groupshared uint  g_m_nact;
groupshared uint  g_m_in[8];
groupshared uint  g_m_out[8];
groupshared float g_m_w[8];

SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void gemm_t158_moe_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1, padded_cols = p2;
    uint B = min(p3, 8u), K = min(p4, 4u);
    uint out_str = p5, in_str = p6, q_stride = p7, s_stride = p8;
    uint in_from_slot = p9, apply_rw = p10;
    uint r = gpid.x;
    uint e = gpid.y;
    if (r >= rows) return;
    uint tid = gtid.x;

    if (tid == 0u) {
        uint nact = 0u;
        for (uint bi = 0u; bi < B; bi++) {
            uint rb = bi << 3;
            for (uint j = 0u; j < K; j++) {
                if (t5.Load((rb + j) << 2) == e && nact < 8u) {
                    uint oidx = bi * K + j;
                    g_m_in[nact] = (in_from_slot != 0u) ? oidx : bi;
                    g_m_out[nact] = oidx;
                    g_m_w[nact] = (apply_rw != 0u) ? asfloat(t5.Load((rb + 4u + j) << 2)) : 1.0f;
                    nact++;
                }
            }
        }
        g_m_nact = nact;
    }
    GroupMemoryBarrierWithGroupSync();
    uint nact = g_m_nact;
    if (nact == 0u) return;

    uint ng = padded_cols / 5u;
    uint n16 = ng >> 4;
    uint qbase = e * q_stride + r * ng;
    float acc[8];
    [unroll] for (uint k = 0u; k < 8u; k++) acc[k] = 0.0f;

    for (uint blk = tid; blk < n16; blk += 64u) {
        uint4 q4 = t0.Load4(qbase + (blk << 4));
        uint cbase = blk * 80u;
        [unroll]
        for (uint w = 0u; w < 4u; w++) {
            uint word = (w == 0u) ? q4.x : ((w == 1u) ? q4.y : ((w == 2u) ? q4.z : q4.w));
            [unroll]
            for (uint m = 0u; m < 4u; m++) {
                uint c = cbase + ((w << 2) + m) * 5u;
                uint qb = (word >> (m << 3)) & 0xFFu;
                uint q0 = (qb * 0xAAABu) >> 17; float tr0 = (float)(qb - q0 * 3u) - 1.0f;
                uint q1 = (q0 * 0xAAABu) >> 17; float tr1 = (float)(q0 - q1 * 3u) - 1.0f;
                uint q2 = (q1 * 0xAAABu) >> 17; float tr2 = (float)(q1 - q2 * 3u) - 1.0f;
                uint q3 = (q2 * 0xAAABu) >> 17; float tr3 = (float)(q2 - q3 * 3u) - 1.0f;
                float tr4 = (float)q3 - 1.0f;
                for (uint k = 0u; k < nact; k++) {
                    uint xb = g_m_in[k] * in_str + c;
                    float s = 0.0f;
                    if (c + 0u < cols) s += tr0 * asfloat(t2.Load((xb + 0u) << 2));
                    if (c + 1u < cols) s += tr1 * asfloat(t2.Load((xb + 1u) << 2));
                    if (c + 2u < cols) s += tr2 * asfloat(t2.Load((xb + 2u) << 2));
                    if (c + 3u < cols) s += tr3 * asfloat(t2.Load((xb + 3u) << 2));
                    if (c + 4u < cols) s += tr4 * asfloat(t2.Load((xb + 4u) << 2));
                    acc[k] += s;
                }
            }
        }
    }
    float sc = read_f16_buf(t1, e * s_stride + r);
    for (uint k = 0u; k < nact; k++) {
        float tot = wg_sum(acc[k], tid, 64u);
        if (tid == 0u) u0.Store((g_m_out[k] * out_str + r) << 2, asuint(tot * sc * g_m_w[k]));
    }
}

/* ---- 12g. Expert-Coalesced MoE GEMM FP32 (B <= 8, Grid: (rows, E, 1)) ----
 * Same constants & bindings as gemm_t158_moe_rdna3 (t1 unused). */
SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void gemm_fp32_moe_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1;
    uint B = min(p3, 8u), K = min(p4, 4u);
    uint out_str = p5, in_str = p6, q_stride = p7;
    uint in_from_slot = p9, apply_rw = p10;
    uint r = gpid.x;
    uint e = gpid.y;
    if (r >= rows) return;
    uint tid = gtid.x;

    if (tid == 0u) {
        uint nact = 0u;
        for (uint bi = 0u; bi < B; bi++) {
            uint rb = bi << 3;
            for (uint j = 0u; j < K; j++) {
                if (t5.Load((rb + j) << 2) == e && nact < 8u) {
                    uint oidx = bi * K + j;
                    g_m_in[nact] = (in_from_slot != 0u) ? oidx : bi;
                    g_m_out[nact] = oidx;
                    g_m_w[nact] = (apply_rw != 0u) ? asfloat(t5.Load((rb + 4u + j) << 2)) : 1.0f;
                    nact++;
                }
            }
        }
        g_m_nact = nact;
    }
    GroupMemoryBarrierWithGroupSync();
    uint nact = g_m_nact;
    if (nact == 0u) return;

    uint w_byte_off = e * q_stride;
    uint rbase = r * cols;
    float acc[8];
    [unroll] for (uint k = 0u; k < 8u; k++) acc[k] = 0.0f;
    for (uint c = tid; c < cols; c += 64u) {
        float w = asfloat(t0.Load(w_byte_off + ((rbase + c) << 2)));
        for (uint k = 0u; k < nact; k++) {
            acc[k] += w * asfloat(t2.Load((g_m_in[k] * in_str + c) << 2));
        }
    }
    for (uint k = 0u; k < nact; k++) {
        float tot = wg_sum(acc[k], tid, 64u);
        if (tid == 0u) u0.Store((g_m_out[k] * out_str + r) << 2, asuint(tot * g_m_w[k]));
    }
}

/* ---- 12h. Deterministic MoE Slot Accumulate: u0[b, col] += sum_{j<K} t0[b*K+j, col] ----
 * p0 = d_model, p1 = B, p2 = K (<= 4) */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void moe_accum_batch_rdna3(uint3 gid : SV_DispatchThreadID) {
    uint d = p0, B = p1, K = p2;
    uint idx = gid.x;
    if (idx >= d * B) return;
    uint bi = idx / d;
    uint col = idx - bi * d;
    float acc = asfloat(u0.Load(idx << 2));
    uint base = bi * K * d + col;
    for (uint j = 0u; j < K; j++) {
        acc += asfloat(t0.Load((base + j * d) << 2));
    }
    u0.Store(idx << 2, asuint(acc));
}

/* ---- 12i. Batched GPU Argmax / Min-P Gumbel-Max Sampler ----
 * Grid: (B, 1, 1), numthreads(256, 1, 1).
 * p0 = V, p1 = out_slot_base (step * B), p2 = temp_u (0u = greedy), p3 = min_p_u, p4 = rng_seed, p5 = B
 * t0 = b_logits [B, V], u0 = b_out_tok */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void argmax_batch_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint V = p0, B = p5;
    uint bi = gpid.x;
    if (bi >= B) return;
    uint out_slot = p1 + bi;
    uint temp_u = p2;
    uint min_p_u = p3;
    uint rng_seed = p4;
    uint lbase = bi * V;
    uint tid = gtid.x;

    float bv = -1e30f;
    uint  bi_idx = 0u;
    for (uint i = tid; i < V; i += 256u) {
        float v = asfloat(t0.Load((lbase + i) << 2));
        if (v > bv) { bv = v; bi_idx = i; }
    }
    g_am_val[tid] = bv;
    g_am_idx[tid] = bi_idx;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float rv = g_am_val[tid + s];
            uint  ri = g_am_idx[tid + s];
            if (rv > g_am_val[tid] || (rv == g_am_val[tid] && ri < g_am_idx[tid])) {
                g_am_val[tid] = rv;
                g_am_idx[tid] = ri;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (temp_u == 0u) {
        if (tid == 0u) u0.Store(out_slot << 2, g_am_idx[0]);
        return;
    }

    float max_v = g_am_val[0];
    uint  max_i = g_am_idx[0];
    GroupMemoryBarrierWithGroupSync();

    float temp = max(asfloat(temp_u), 1e-6f);
    float min_p = asfloat(min_p_u);
    float cut = (min_p > 0.0f) ? (max_v + temp * log(min_p)) : -1e30f;

    float sbv = -1e30f;
    uint  sbi = max_i;
    for (uint i = tid; i < V; i += 256u) {
        float v = asfloat(t0.Load((lbase + i) << 2));
        if (v >= cut) {
            uint h = rng_seed ^ (out_slot * 2654435761u) ^ (i * 2246822519u);
            h ^= h >> 16;
            h *= 2246822507u;
            h ^= h >> 13;
            h *= 3266489909u;
            h ^= h >> 16;
            float u = ((float)(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
            float score = (v - max_v) / temp - log(-log(u));
            if (score > sbv || (score == sbv && i < sbi)) {
                sbv = score;
                sbi = i;
            }
        }
    }
    g_am_val[tid] = sbv;
    g_am_idx[tid] = sbi;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float rv = g_am_val[tid + s];
            uint  ri = g_am_idx[tid + s];
            if (rv > g_am_val[tid] || (rv == g_am_val[tid] && ri < g_am_idx[tid])) {
                g_am_val[tid] = rv;
                g_am_idx[tid] = ri;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) u0.Store(out_slot << 2, g_am_idx[0]);
}
