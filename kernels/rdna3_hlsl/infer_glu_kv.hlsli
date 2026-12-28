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
