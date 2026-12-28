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
