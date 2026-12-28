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
