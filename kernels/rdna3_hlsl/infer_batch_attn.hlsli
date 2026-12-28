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
