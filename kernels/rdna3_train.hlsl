/* Shale Desktop Direct3D 12 SM 6.6 Training Kernels (RDNA 3 RX 7900 XTX & Xe-LP UHD 770)
 * Shared 100% identically between Native Windows and WSL2.
 * Same root signature as rdna3_infer.hlsl:
 *   b0       : 16 x 32-bit root constants
 *   t0..t7   : ByteAddressBuffer
 *   u0..u3   : RWByteAddressBuffer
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

/* ---------------- 1. Tiled 128x128 SGEMM (float4 vectorized, 8x8/thread, BK=16, bank-conflict-free LDS) ----------------
 * p0 = M, p1 = N, p2 = K, p3 = mode (0=NN: A*B, 1=NT: A*B^T, 2=TN: A^T*B), p4 = accum (1: C += AB)
 * t0 = A, t1 = B, u0 = C [M, N] row-major */
groupshared float sA[16][132];
groupshared float sB[16][132];

SIL_WAVESIZE_ATTR
[numthreads(16, 16, 1)]
void sgemm_128_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint M = p0, N = p1, K = p2, mode = p3, accum = p4;
    uint tx = gtid.x, ty = gtid.y;
    uint tid = ty * 16u + tx;
    uint m0 = gpid.y * 128u;
    uint n0 = gpid.x * 128u;

    float acc[8][8];
    [unroll] for (uint i = 0u; i < 8u; i++)
        [unroll] for (uint j = 0u; j < 8u; j++)
            acc[i][j] = 0.0f;

    bool dims_aligned4 = ((M & 3u) == 0u) && ((N & 3u) == 0u) && ((K & 3u) == 0u);

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        if (dims_aligned4 && (m0 + 128u <= M) && (n0 + 128u <= N) && (k0 + 16u <= K)) {
            /* Fast 128-bit float4 loads: 256 threads x 2 loads = 512 float4 = 128x16 floats */
            [unroll]
            for (uint l = 0u; l < 2u; l++) {
                uint idx4 = tid + l * 256u;
                float4 av, bv;
                if (mode == 2u) {
                    uint kr = idx4 >> 5;
                    uint r4 = (idx4 & 31u) << 2;
                    av = asfloat(t0.Load4(((k0 + kr) * M + m0 + r4) << 2));
                    sA[kr][r4 + 0u] = av.x; sA[kr][r4 + 1u] = av.y;
                    sA[kr][r4 + 2u] = av.z; sA[kr][r4 + 3u] = av.w;
                } else {
                    uint r = idx4 >> 2;
                    uint c4 = (idx4 & 3u) << 2;
                    av = asfloat(t0.Load4(((m0 + r) * K + k0 + c4) << 2));
                    sA[c4 + 0u][r] = av.x; sA[c4 + 1u][r] = av.y;
                    sA[c4 + 2u][r] = av.z; sA[c4 + 3u][r] = av.w;
                }
                if (mode == 1u) {
                    uint r = idx4 >> 2;
                    uint c4 = (idx4 & 3u) << 2;
                    bv = asfloat(t1.Load4(((n0 + r) * K + k0 + c4) << 2));
                    sB[c4 + 0u][r] = bv.x; sB[c4 + 1u][r] = bv.y;
                    sB[c4 + 2u][r] = bv.z; sB[c4 + 3u][r] = bv.w;
                } else {
                    uint kr = idx4 >> 5;
                    uint r4 = (idx4 & 31u) << 2;
                    bv = asfloat(t1.Load4(((k0 + kr) * N + n0 + r4) << 2));
                    sB[kr][r4 + 0u] = bv.x; sB[kr][r4 + 1u] = bv.y;
                    sB[kr][r4 + 2u] = bv.z; sB[kr][r4 + 3u] = bv.w;
                }
            }
        } else {
            /* Safe scalar fallback for unaligned dimensions or partial edge tiles */
            [unroll]
            for (uint l = 0u; l < 8u; l++) {
                uint idx = tid + l * 256u;
                uint r = idx >> 4;
                uint c = idx & 15u;
                float av = 0.0f, bv = 0.0f;
                uint kk = k0 + c;
                if (mode == 2u) {
                    if (kk < K && (m0 + r) < M) av = asfloat(t0.Load((kk * M + m0 + r) << 2));
                    if (kk < K && (n0 + r) < N) bv = asfloat(t1.Load((kk * N + n0 + r) << 2));
                } else if (mode == 1u) {
                    if ((m0 + r) < M && kk < K) av = asfloat(t0.Load(((m0 + r) * K + kk) << 2));
                    if ((n0 + r) < N && kk < K) bv = asfloat(t1.Load(((n0 + r) * K + kk) << 2));
                } else {
                    if ((m0 + r) < M && kk < K) av = asfloat(t0.Load(((m0 + r) * K + kk) << 2));
                    if (kk < K && (n0 + r) < N) bv = asfloat(t1.Load((kk * N + n0 + r) << 2));
                }
                sA[c][r] = av;
                sB[c][r] = bv;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint kk = 0u; kk < 16u; kk++) {
            float a_reg[8], b_reg[8];
            [unroll] for (uint i = 0u; i < 8u; i++) a_reg[i] = sA[kk][ty * 8u + i];
            [unroll] for (uint j = 0u; j < 8u; j++) b_reg[j] = sB[kk][tx * 8u + j];
            [unroll] for (uint i = 0u; i < 8u; i++)
                [unroll] for (uint j = 0u; j < 8u; j++)
                    acc[i][j] += a_reg[i] * b_reg[j];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (accum == 0u && ((N & 3u) == 0u) && (n0 + tx * 8u + 8u <= N)) {
        uint col0 = n0 + tx * 8u;
        [unroll]
        for (uint i = 0u; i < 8u; i++) {
            uint row = m0 + ty * 8u + i;
            if (row >= M) continue;
            uint base = (row * N + col0) << 2;
            u0.Store4(base,       asuint(float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3])));
            u0.Store4(base + 16u, asuint(float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7])));
        }
    } else {
        [unroll]
        for (uint i = 0u; i < 8u; i++) {
            uint row = m0 + ty * 8u + i;
            if (row >= M) continue;
            [unroll]
            for (uint j = 0u; j < 8u; j++) {
                uint col = n0 + tx * 8u + j;
                if (col >= N) continue;
                uint off = (row * N + col) << 2;
                float val = acc[i][j];
                if (accum != 0u) val += asfloat(u0.Load(off));
                u0.Store(off, asuint(val));
            }
        }
    }
}

/* ---------------- 2. Utility Kernels ---------------- */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void zero_buf_rdna3(uint3 gid : SV_DispatchThreadID) {
    uint n = p0;
    if (gid.x >= n) return;
    u0.Store(gid.x << 2, 0u);
}

SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void vec_add_tr_rdna3(uint3 gid : SV_DispatchThreadID) {
    uint n = p0;
    if (gid.x >= n) return;
    u0.Store(gid.x << 2, asuint(asfloat(u0.Load(gid.x << 2)) + asfloat(t0.Load(gid.x << 2))));
}

/* ---------------- 3. BitNet b1.58 STE Ternary Quantization ----------------
 * p0 = rows, p1 = cols. t0 = W_fp32 [rows, cols], u0 = W_q_ste [rows, cols] */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void ste_t158_quant_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    uint rows = p0, cols = p1;
    uint r = gpid.x;
    if (r >= rows) return;
    uint tid = gtid.x;
    uint base = r * cols;
    float sum_abs = 0.0f;
    for (uint c = tid; c < cols; c += 256u) {
        sum_abs += abs(asfloat(t0.Load((base + c) << 2)));
    }
    float gamma = wg_sum(sum_abs, tid, 256u) / (float)cols;
    gamma = max(gamma, 1e-7f);
    float inv_g = 1.0f / gamma;
    for (uint c = tid; c < cols; c += 256u) {
        float w = asfloat(t0.Load((base + c) << 2));
        float q = clamp(round(w * inv_g), -1.0f, 1.0f) * gamma;
        u0.Store((base + c) << 2, asuint(q));
    }
}

/* ---------------- 4. Embedding Fwd & Bwd ---------------- */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void embed_fwd_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = BS, p1 = d_model, t0 = token_emb [V, d], t1 = ids [BS], u0 = out [BS, d] */
    uint BS = p0, d = p1;
    uint t = gpid.x;
    if (t >= BS) return;
    uint tok = t1.Load(t << 2);
    uint dst = t * d;
    uint src = tok * d;
    for (uint i = gtid.x; i < d; i += 256u) {
        u0.Store((dst + i) << 2, t0.Load((src + i) << 2));
    }
}

/* Deterministic atomic-free float accumulation via CAS loop (works on all D3D12 SM6 GPUs) */
void atomic_add_float(RWByteAddressBuffer buf, uint byte_addr, float delta) {
    uint expected = buf.Load(byte_addr);
    for (;;) {
        uint desired = asuint(asfloat(expected) + delta);
        uint orig = 0u;
        buf.InterlockedCompareExchange(byte_addr, expected, desired, orig);
        if (orig == expected) break;
        expected = orig;
    }
}

SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void embed_bwd_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = BS, p1 = d_model, t0 = dX [BS, d], t1 = ids [BS], u0 = dEmb [V, d] */
    uint BS = p0, d = p1;
    uint t = gpid.x;
    if (t >= BS) return;
    uint tok = t1.Load(t << 2);
    uint src = t * d;
    uint dst = tok * d;
    for (uint i = gtid.x; i < d; i += 256u) {
        float g = asfloat(t0.Load((src + i) << 2));
        atomic_add_float(u0, (dst + i) << 2, g);
    }
}

/* ---------------- 5. RMSNorm Fwd & Bwd ---------------- */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void rmsnorm_fwd_tr_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = BS, p1 = n, p2 = asuint(eps). t0 = X, t1 = W, u0 = Y, u1 = inv_rms [BS] */
    uint BS = p0, n = p1;
    float eps = asfloat(p2);
    uint r = gpid.x;
    if (r >= BS) return;
    uint tid = gtid.x;
    uint base = r * n;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float v = asfloat(t0.Load((base + i) << 2));
        ss += v * v;
    }
    float inv = rsqrt(wg_sum(ss, tid, 256u) / (float)n + eps);
    if (tid == 0u) u1.Store(r << 2, asuint(inv));
    for (uint i = tid; i < n; i += 256u) {
        float v = asfloat(t0.Load((base + i) << 2));
        float w = asfloat(t1.Load(i << 2));
        u0.Store((base + i) << 2, asuint(v * inv * w));
    }
}

SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void rmsnorm_bwd_dx_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = BS, p1 = n, p2 = accum (1: dX += ...). t0 = dY, t1 = X, t2 = W, t3 = inv_rms, u0 = dX */
    uint BS = p0, n = p1, accum = p2;
    uint r = gpid.x;
    if (r >= BS) return;
    uint tid = gtid.x;
    uint base = r * n;
    float inv = asfloat(t3.Load(r << 2));
    float dot_s = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float dy = asfloat(t0.Load((base + i) << 2));
        float xv = asfloat(t1.Load((base + i) << 2));
        float wv = asfloat(t2.Load(i << 2));
        dot_s += (dy * wv) * (xv * inv);
    }
    float mean_d = wg_sum(dot_s, tid, 256u) / (float)n;
    for (uint i = tid; i < n; i += 256u) {
        float dy = asfloat(t0.Load((base + i) << 2));
        float xv = asfloat(t1.Load((base + i) << 2));
        float wv = asfloat(t2.Load(i << 2));
        float dx = inv * (dy * wv - (xv * inv) * mean_d);
        if (accum != 0u) dx += asfloat(u0.Load((base + i) << 2));
        u0.Store((base + i) << 2, asuint(dx));
    }
}

SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void rmsnorm_bwd_dw_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = BS, p1 = n. One WG per column c = gpid.x (deterministic, zero atomics!)
     * t0 = dY, t1 = X, t2 = inv_rms, u0 = dW [n] (accumulated +=) */
    uint BS = p0, n = p1;
    uint c = gpid.x;
    if (c >= n) return;
    uint tid = gtid.x;
    float acc = 0.0f;
    for (uint r = tid; r < BS; r += 256u) {
        float inv = asfloat(t2.Load(r << 2));
        float dy = asfloat(t0.Load((r * n + c) << 2));
        float xv = asfloat(t1.Load((r * n + c) << 2));
        acc += dy * (xv * inv);
    }
    float tot = wg_sum(acc, tid, 256u);
    if (tid == 0u) {
        float prev = asfloat(u0.Load(c << 2));
        u0.Store(c << 2, asuint(prev + tot));
    }
}

/* ---------------- 6. RoPE Fwd & Bwd ---------------- */
SIL_WAVESIZE_ATTR
[numthreads(64, 1, 1)]
void rope_tr_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = BS, p1 = S, p2 = n_heads, p3 = head_dim, p4 = is_bwd (0=fwd, 1=bwd)
     * t0 = rope_cos [S, hd/2], t1 = rope_sin [S, hd/2], u0 = Q_or_K [BS, n_heads*hd] */
    uint BS = p0, S = p1, nh = p2, hd = p3, is_bwd = p4;
    uint row = gpid.y;
    uint h = gpid.x;
    if (row >= BS || h >= nh) return;
    uint pos = row % S;
    uint half_hd = hd >> 1;
    uint rbase = pos * half_hd;
    uint base = (row * nh + h) * hd;
    float sgn = (is_bwd != 0u) ? -1.0f : 1.0f;
    for (uint i = gtid.x; i < half_hd; i += 64u) {
        float v0 = asfloat(u0.Load((base + i) << 2));
        float v1 = asfloat(u0.Load((base + i + half_hd) << 2));
        float cs = asfloat(t0.Load((rbase + i) << 2));
        float sn = asfloat(t1.Load((rbase + i) << 2)) * sgn;
        u0.Store((base + i) << 2, asuint(v0 * cs - v1 * sn));
        u0.Store((base + i + half_hd) << 2, asuint(v0 * sn + v1 * cs));
    }
}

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

/* ---------------- 8. ReLU^2-GLU Fwd & Bwd ---------------- */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void relu2_glu_fwd_rdna3(uint3 gid : SV_DispatchThreadID) {
    /* p0 = n. t0 = gate, t1 = up, u0 = out */
    if (gid.x >= p0) return;
    float g = asfloat(t0.Load(gid.x << 2));
    float u = asfloat(t1.Load(gid.x << 2));
    u0.Store(gid.x << 2, asuint((g > 0.0f) ? (g * g * u) : 0.0f));
}

SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void relu2_glu_bwd_rdna3(uint3 gid : SV_DispatchThreadID) {
    /* p0 = n. t0 = dOut, t1 = gate, t2 = up, u0 = dGate, u1 = dUp */
    if (gid.x >= p0) return;
    float dout = asfloat(t0.Load(gid.x << 2));
    float g = asfloat(t1.Load(gid.x << 2));
    float u = asfloat(t2.Load(gid.x << 2));
    float dg = (g > 0.0f) ? (dout * (2.0f * g) * u) : 0.0f;
    float du = (g > 0.0f) ? (dout * (g * g)) : 0.0f;
    u0.Store(gid.x << 2, asuint(dg));
    u1.Store(gid.x << 2, asuint(du));
}

/* ---------------- 9. Cross-Entropy Fwd + Bwd (masked target < 0 supported) ---------------- */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void cross_entropy_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = BS, p1 = V, p2 = asuint(inv_valid_count), p3 = write_grad (1 or 0)
     * t0 = logits [BS, V], t1 = targets [BS] (int32, <0 ignored)
     * u0 = dLogits [BS, V], u1 = losses [BS] */
    uint BS = p0, V = p1, write_g = p3;
    float scale = asfloat(p2);
    uint r = gpid.x;
    if (r >= BS) return;
    uint tid = gtid.x;
    int tgt = asint(t1.Load(r << 2));
    uint base = r * V;

    if (tgt < 0 || (uint)tgt >= V) {
        if (tid == 0u) u1.Store(r << 2, 0u);
        if (write_g != 0u) {
            for (uint i = tid; i < V; i += 256u) u0.Store((base + i) << 2, 0u);
        }
        return;
    }

    float lm = -1e30f;
    for (uint i = tid; i < V; i += 256u) lm = max(lm, asfloat(t0.Load((base + i) << 2)));
    float wm = WaveActiveMax(lm);
    uint lane = WaveGetLaneIndex(), wsize = WaveGetLaneCount();
    if (lane == 0u) g_wave[tid / wsize] = wm;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        float mx = -1e30f;
        uint nw = (256u + wsize - 1u) / wsize;
        for (uint i = 0u; i < nw; i++) mx = max(mx, g_wave[i]);
        g_wave[0] = mx;
    }
    GroupMemoryBarrierWithGroupSync();
    float max_l = g_wave[0];

    float ls = 0.0f;
    for (uint i = tid; i < V; i += 256u) ls += exp(asfloat(t0.Load((base + i) << 2)) - max_l);
    float sum_e = wg_sum(ls, tid, 256u);
    float inv_s = 1.0f / sum_e;

    if (tid == 0u) {
        float tl = asfloat(t0.Load((base + (uint)tgt) << 2));
        u1.Store(r << 2, asuint(-(tl - max_l - log(sum_e))));
    }
    if (write_g != 0u) {
        for (uint i = tid; i < V; i += 256u) {
            float p = exp(asfloat(t0.Load((base + i) << 2)) - max_l) * inv_s;
            if ((int)i == tgt) p -= 1.0f;
            u0.Store((base + i) << 2, asuint(p * scale));
        }
    }
}

/* ---------------- 10. AdamW Optimizer Step ---------------- */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void adamw_step_rdna3(uint3 gid : SV_DispatchThreadID) {
    /* p0 = n, p1 = lr, p2 = beta1, p3 = beta2, p4 = eps, p5 = wd, p6 = bc1, p7 = bc2, p8 = grad_scale
     * t0 = grad [n], u0 = param [n], u1 = m [n], u2 = v [n] */
    uint i = gid.x;
    if (i >= p0) return;
    float lr = asfloat(p1), b1 = asfloat(p2), b2 = asfloat(p3);
    float eps = asfloat(p4), wd = asfloat(p5), bc1 = asfloat(p6), bc2 = asfloat(p7), gs = asfloat(p8);
    float g = asfloat(t0.Load(i << 2)) * gs;
    float w = asfloat(u0.Load(i << 2));
    float m = asfloat(u1.Load(i << 2));
    float v = asfloat(u2.Load(i << 2));
    m = b1 * m + (1.0f - b1) * g;
    v = b2 * v + (1.0f - b2) * g * g;
    float mh = m / bc1;
    float vh = v / bc2;
    w = w * (1.0f - lr * wd) - lr * (mh / (sqrt(vh) + eps));
    u0.Store(i << 2, asuint(w));
    u1.Store(i << 2, asuint(m));
    u2.Store(i << 2, asuint(v));
}

/* ---------------- 11. Grad Norm Squared Reduction ---------------- */
SIL_WAVESIZE_ATTR
[numthreads(256, 1, 1)]
void grad_norm_sq_rdna3(uint3 gtid : SV_GroupThreadID, uint3 gpid : SV_GroupID) {
    /* p0 = n. t0 = grad [n], u0 = partial_sum [1] (atomic_add_float) */
    uint n = p0, tid = gtid.x, gid = gpid.x * 256u + tid;
    float v = (gid < n) ? asfloat(t0.Load(gid << 2)) : 0.0f;
    float tot = wg_sum(v * v, tid, 256u);
    if (tid == 0u) atomic_add_float(u0, 0u, tot);
}
