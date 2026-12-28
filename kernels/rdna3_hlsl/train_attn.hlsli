/* ---------------- 7. Causal GQA Attention Fwd & Bwd (supports S <= 512, hd <= 128) ----------------
 * Wave32 (RDNA 3): single Wave32 [numthreads(32,1,1)], 4 floats/lane, ZERO LDS, ZERO barriers!
 * Non-Wave32 (Intel Xe Wave16): [numthreads(64,1,1)], 2 floats/lane, wg_sum. */
#ifdef SIL_WAVE32

[WaveSize(32)]
[numthreads(32, 1, 1)]
void attn_fwd_tr_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint B = p0, S = p1, nh = p2, n_kv = p3, hd = p4;
    uint b = gpid.z, h = gpid.y, qpos = gpid.x;
    if (b >= B || h >= nh || qpos >= S) return;
    uint tid = gtid.x;
    uint kvh = h / (nh / n_kv);
    uint qdim = nh * hd;
    uint kvdim = n_kv * hd;
    float inv_sqrt_hd = rsqrt((float)hd);
    uint qrow = (b * S + qpos) * qdim + h * hd;

    float qreg[4], oreg[4];
    [unroll] for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 32u;
        qreg[j] = (idx < hd) ? asfloat(t0.Load((qrow + idx) << 2)) : 0.0f;
        oreg[j] = 0.0f;
    }

    float m_max = -1e30f, l_sum = 0.0f;
    for (uint t = 0u; t <= qpos; t++) {
        uint krow = (b * S + t) * kvdim + kvh * hd;
        float dot_p = 0.0f;
        [unroll] for (uint j = 0u; j < 4u; j++) {
            uint idx = tid + j * 32u;
            if (idx < hd) dot_p += qreg[j] * asfloat(t1.Load((krow + idx) << 2));
        }
        float sc = WaveActiveSum(dot_p) * inv_sqrt_hd;
        float nm = max(m_max, sc);
        float a = exp(m_max - nm);
        float bt = exp(sc - nm);
        l_sum = l_sum * a + bt;
        m_max = nm;
        [unroll] for (uint j = 0u; j < 4u; j++) {
            uint idx = tid + j * 32u;
            if (idx < hd) oreg[j] = oreg[j] * a + bt * asfloat(t2.Load((krow + idx) << 2));
        }
    }
    float inv_l = 1.0f / l_sum;
    if (tid == 0u) u1.Store(((b * S + qpos) * nh + h) << 2, asuint(m_max + log(l_sum)));
    [unroll] for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 32u;
        if (idx < hd) u0.Store((qrow + idx) << 2, asuint(oreg[j] * inv_l));
    }
}

[WaveSize(32)]
[numthreads(32, 1, 1)]
void attn_bwd_dq_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint B = p0, S = p1, nh = p2, n_kv = p3, hd = p4;
    uint b = gpid.z, h = gpid.y, qpos = gpid.x;
    if (b >= B || h >= nh || qpos >= S) return;
    uint tid = gtid.x;
    uint kvh = h / (nh / n_kv);
    uint qdim = nh * hd;
    uint kvdim = n_kv * hd;
    float inv_sqrt_hd = rsqrt((float)hd);
    uint qrow = (b * S + qpos) * qdim + h * hd;
    float lse = asfloat(t5.Load(((b * S + qpos) * nh + h) << 2));

    float doreg[4], oreg[4], dqreg[4];
    float dp = 0.0f;
    [unroll] for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 32u;
        doreg[j] = (idx < hd) ? asfloat(t4.Load((qrow + idx) << 2)) : 0.0f;
        oreg[j]  = (idx < hd) ? asfloat(t3.Load((qrow + idx) << 2)) : 0.0f;
        dqreg[j] = 0.0f;
        dp += doreg[j] * oreg[j];
    }
    float D = WaveActiveSum(dp);
    if (tid == 0u) u1.Store(((b * S + qpos) * nh + h) << 2, asuint(D));

    float qreg[4];
    [unroll] for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 32u;
        qreg[j] = (idx < hd) ? asfloat(t0.Load((qrow + idx) << 2)) : 0.0f;
    }

    for (uint t = 0u; t <= qpos; t++) {
        uint krow = (b * S + t) * kvdim + kvh * hd;
        float dot_qk = 0.0f, dot_dv = 0.0f;
        float kreg[4];
        [unroll] for (uint j = 0u; j < 4u; j++) {
            uint idx = tid + j * 32u;
            kreg[j] = (idx < hd) ? asfloat(t1.Load((krow + idx) << 2)) : 0.0f;
            if (idx < hd) {
                dot_qk += qreg[j] * kreg[j];
                dot_dv += doreg[j] * asfloat(t2.Load((krow + idx) << 2));
            }
        }
        float p_val = exp(WaveActiveSum(dot_qk) * inv_sqrt_hd - lse);
        float ds = p_val * (WaveActiveSum(dot_dv) - D) * inv_sqrt_hd;
        [unroll] for (uint j = 0u; j < 4u; j++) {
            dqreg[j] += ds * kreg[j];
        }
    }
    [unroll] for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 32u;
        if (idx < hd) u0.Store((qrow + idx) << 2, asuint(dqreg[j]));
    }
}

[WaveSize(32)]
[numthreads(32, 1, 1)]
void attn_bwd_dkv_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint B = p0, S = p1, nh = p2, n_kv = p3, hd = p4;
    uint b = gpid.z, kvh = gpid.y, kpos = gpid.x;
    if (b >= B || kvh >= n_kv || kpos >= S) return;
    uint tid = gtid.x;
    uint kv_mul = nh / n_kv;
    uint qdim = nh * hd;
    uint kvdim = n_kv * hd;
    float inv_sqrt_hd = rsqrt((float)hd);
    uint krow = (b * S + kpos) * kvdim + kvh * hd;

    float kreg[4], vreg[4], dkreg[4], dvreg[4];
    [unroll] for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 32u;
        kreg[j] = (idx < hd) ? asfloat(t1.Load((krow + idx) << 2)) : 0.0f;
        vreg[j] = (idx < hd) ? asfloat(t2.Load((krow + idx) << 2)) : 0.0f;
        dkreg[j] = 0.0f;
        dvreg[j] = 0.0f;
    }

    for (uint g = 0u; g < kv_mul; g++) {
        uint h = kvh * kv_mul + g;
        for (uint qpos = kpos; qpos < S; qpos++) {
            uint qrow = (b * S + qpos) * qdim + h * hd;
            float lse = asfloat(t4.Load(((b * S + qpos) * nh + h) << 2));
            float D   = asfloat(t5.Load(((b * S + qpos) * nh + h) << 2));
            float dot_qk = 0.0f, dot_dv = 0.0f;
            float qreg[4], doreg[4];
            [unroll] for (uint j = 0u; j < 4u; j++) {
                uint idx = tid + j * 32u;
                qreg[j]  = (idx < hd) ? asfloat(t0.Load((qrow + idx) << 2)) : 0.0f;
                doreg[j] = (idx < hd) ? asfloat(t3.Load((qrow + idx) << 2)) : 0.0f;
                dot_qk += qreg[j] * kreg[j];
                dot_dv += doreg[j] * vreg[j];
            }
            float p_val = exp(WaveActiveSum(dot_qk) * inv_sqrt_hd - lse);
            float ds = p_val * (WaveActiveSum(dot_dv) - D) * inv_sqrt_hd;
            [unroll] for (uint j = 0u; j < 4u; j++) {
                dkreg[j] += ds * qreg[j];
                dvreg[j] += p_val * doreg[j];
            }
        }
    }
    [unroll] for (uint j = 0u; j < 4u; j++) {
        uint idx = tid + j * 32u;
        if (idx < hd) {
            u0.Store((krow + idx) << 2, asuint(dkreg[j]));
            u1.Store((krow + idx) << 2, asuint(dvreg[j]));
        }
    }
}

#else

SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void attn_fwd_tr_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = B, p1 = S, p2 = n_heads, p3 = n_kv, p4 = hd
     * t0 = Q [B*S, nh*hd], t1 = K [B*S, n_kv*hd], t2 = V [B*S, n_kv*hd]
     * u0 = O [B*S, nh*hd], u1 = LSE [B*S, nh] (stores log-sum-exp for exact backward) */
    uint B = p0, S = p1, nh = p2, n_kv = p3, hd = p4;
    uint b = gpid.z, h = gpid.y, qpos = gpid.x;
    if (b >= B || h >= nh || qpos >= S) return;
    uint tid = gtid.x;
    uint kvh = h / (nh / n_kv);
    uint qdim = nh * hd;
    uint kvdim = n_kv * hd;
    float inv_sqrt_hd = rsqrt((float)hd);
    uint qrow = (b * S + qpos) * qdim + h * hd;

    float qreg[2], oreg[2];
    [unroll] for (uint j = 0u; j < 2u; j++) {
        uint idx = tid + j * 64u;
        qreg[j] = (idx < hd) ? asfloat(t0.Load((qrow + idx) << 2)) : 0.0f;
        oreg[j] = 0.0f;
    }

    float m_max = -1e30f, l_sum = 0.0f;
    for (uint t = 0u; t <= qpos; t++) {
        uint krow = (b * S + t) * kvdim + kvh * hd;
        float dot_p = 0.0f;
        [unroll] for (uint j = 0u; j < 2u; j++) {
            uint idx = tid + j * 64u;
            if (idx < hd) dot_p += qreg[j] * asfloat(t1.Load((krow + idx) << 2));
        }
        float sc = wg_sum(dot_p, tid, 64u) * inv_sqrt_hd;
        float nm = max(m_max, sc);
        float a = exp(m_max - nm);
        float bt = exp(sc - nm);
        l_sum = l_sum * a + bt;
        m_max = nm;
        [unroll] for (uint j = 0u; j < 2u; j++) {
            uint idx = tid + j * 64u;
            if (idx < hd) oreg[j] = oreg[j] * a + bt * asfloat(t2.Load((krow + idx) << 2));
        }
    }
    float inv_l = 1.0f / l_sum;
    if (tid == 0u) u1.Store(((b * S + qpos) * nh + h) << 2, asuint(m_max + log(l_sum)));
    [unroll] for (uint j = 0u; j < 2u; j++) {
        uint idx = tid + j * 64u;
        if (idx < hd) u0.Store((qrow + idx) << 2, asuint(oreg[j] * inv_l));
    }
}

SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void attn_bwd_dq_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = B, p1 = S, p2 = n_heads, p3 = n_kv, p4 = hd
     * t0 = Q, t1 = K, t2 = V, t3 = O, t4 = dO, t5 = LSE
     * u0 = dQ, u1 = D_vec [B*S, nh] (rowsum(dO * O)) */
    uint B = p0, S = p1, nh = p2, n_kv = p3, hd = p4;
    uint b = gpid.z, h = gpid.y, qpos = gpid.x;
    if (b >= B || h >= nh || qpos >= S) return;
    uint tid = gtid.x;
    uint kvh = h / (nh / n_kv);
    uint qdim = nh * hd;
    uint kvdim = n_kv * hd;
    float inv_sqrt_hd = rsqrt((float)hd);
    uint qrow = (b * S + qpos) * qdim + h * hd;
    float lse = asfloat(t5.Load(((b * S + qpos) * nh + h) << 2));

    float doreg[2], oreg[2], dqreg[2];
    float dp = 0.0f;
    [unroll] for (uint j = 0u; j < 2u; j++) {
        uint idx = tid + j * 64u;
        doreg[j] = (idx < hd) ? asfloat(t4.Load((qrow + idx) << 2)) : 0.0f;
        oreg[j]  = (idx < hd) ? asfloat(t3.Load((qrow + idx) << 2)) : 0.0f;
        dqreg[j] = 0.0f;
        dp += doreg[j] * oreg[j];
    }
    float D = wg_sum(dp, tid, 64u);
    if (tid == 0u) u1.Store(((b * S + qpos) * nh + h) << 2, asuint(D));

    float qreg[2];
    [unroll] for (uint j = 0u; j < 2u; j++) {
        uint idx = tid + j * 64u;
        qreg[j] = (idx < hd) ? asfloat(t0.Load((qrow + idx) << 2)) : 0.0f;
    }

    for (uint t = 0u; t <= qpos; t++) {
        uint krow = (b * S + t) * kvdim + kvh * hd;
        float dot_qk = 0.0f, dot_dv = 0.0f;
        [unroll] for (uint j = 0u; j < 2u; j++) {
            uint idx = tid + j * 64u;
            if (idx < hd) {
                dot_qk += qreg[j] * asfloat(t1.Load((krow + idx) << 2));
                dot_dv += doreg[j] * asfloat(t2.Load((krow + idx) << 2));
            }
        }
        float p_val = exp(wg_sum(dot_qk, tid, 64u) * inv_sqrt_hd - lse);
        float ds = p_val * (wg_sum(dot_dv, tid, 64u) - D) * inv_sqrt_hd;
        [unroll] for (uint j = 0u; j < 2u; j++) {
            uint idx = tid + j * 64u;
            if (idx < hd) dqreg[j] += ds * asfloat(t1.Load((krow + idx) << 2));
        }
    }
    [unroll] for (uint j = 0u; j < 2u; j++) {
        uint idx = tid + j * 64u;
        if (idx < hd) u0.Store((qrow + idx) << 2, asuint(dqreg[j]));
    }
}

SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void attn_bwd_dkv_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* Parallel over (b, kvh, kpos) — zero atomics, handles GQA natively!
     * p0 = B, p1 = S, p2 = n_heads, p3 = n_kv, p4 = hd
     * t0 = Q, t1 = K, t2 = V, t3 = dO, t4 = LSE, t5 = D_vec
     * u0 = dK, u1 = dV */
    uint B = p0, S = p1, nh = p2, n_kv = p3, hd = p4;
    uint b = gpid.z, kvh = gpid.y, kpos = gpid.x;
    if (b >= B || kvh >= n_kv || kpos >= S) return;
    uint tid = gtid.x;
    uint kv_mul = nh / n_kv;
    uint qdim = nh * hd;
    uint kvdim = n_kv * hd;
    float inv_sqrt_hd = rsqrt((float)hd);
    uint krow = (b * S + kpos) * kvdim + kvh * hd;

    float kreg[2], vreg[2], dkreg[2], dvreg[2];
    [unroll] for (uint j = 0u; j < 2u; j++) {
        uint idx = tid + j * 64u;
        kreg[j] = (idx < hd) ? asfloat(t1.Load((krow + idx) << 2)) : 0.0f;
        vreg[j] = (idx < hd) ? asfloat(t2.Load((krow + idx) << 2)) : 0.0f;
        dkreg[j] = 0.0f;
        dvreg[j] = 0.0f;
    }

    for (uint g = 0u; g < kv_mul; g++) {
        uint h = kvh * kv_mul + g;
        for (uint qpos = kpos; qpos < S; qpos++) {
            uint qrow = (b * S + qpos) * qdim + h * hd;
            float lse = asfloat(t4.Load(((b * S + qpos) * nh + h) << 2));
            float D   = asfloat(t5.Load(((b * S + qpos) * nh + h) << 2));
            float dot_qk = 0.0f, dot_dv = 0.0f;
            float qreg[2], doreg[2];
            [unroll] for (uint j = 0u; j < 2u; j++) {
                uint idx = tid + j * 64u;
                qreg[j]  = (idx < hd) ? asfloat(t0.Load((qrow + idx) << 2)) : 0.0f;
                doreg[j] = (idx < hd) ? asfloat(t3.Load((qrow + idx) << 2)) : 0.0f;
                dot_qk += qreg[j] * kreg[j];
                dot_dv += doreg[j] * vreg[j];
            }
            float p_val = exp(wg_sum(dot_qk, tid, 64u) * inv_sqrt_hd - lse);
            float ds = p_val * (wg_sum(dot_dv, tid, 64u) - D) * inv_sqrt_hd;
            [unroll] for (uint j = 0u; j < 2u; j++) {
                dkreg[j] += ds * qreg[j];
                dvreg[j] += p_val * doreg[j];
            }
        }
    }
    [unroll] for (uint j = 0u; j < 2u; j++) {
        uint idx = tid + j * 64u;
        if (idx < hd) {
            u0.Store((krow + idx) << 2, asuint(dkreg[j]));
            u1.Store((krow + idx) << 2, asuint(dvreg[j]));
        }
    }
}

#endif
