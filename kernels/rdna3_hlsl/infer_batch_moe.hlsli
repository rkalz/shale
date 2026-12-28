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
