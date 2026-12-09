/* Shale AMD GCN 1.1 (Xbox One S 12 CU) Direct3D 12 Compute Inference Shaders (cs_5_1)
 * - Wave64-aligned threadgroups (64 or 256 threads)
 * - <= 32 KB LDS per threadgroup
 * - Split-SoA T158 Split-Byte T2+T3 LDS LUT (9 + 27 floats/group)
 */

cbuffer RootConsts : register(b0) {
    uint  p0; /* M / rows / n / tok / pos */
    uint  p1; /* K / cols / d_model / kv_dim */
    uint  p2; /* flags / n_heads / vocab_size */
    uint  p3; /* n_kv_heads / head_dim / layer_idx */
    uint  p4; /* head_dim / stride / kv_type */
    uint  p5; /* max_seq_len / arch_flags */
    float f0; /* eps / rope_theta / cap / scale */
    float f1; /* unused / aux */
};

ByteAddressBuffer   srv0 : register(t0); /* weights qs / emb / q */
ByteAddressBuffer   srv1 : register(t1); /* scales / x / k_cache */
ByteAddressBuffer   srv2 : register(t2); /* rope_cos / v_cache / aux */
ByteAddressBuffer   srv3 : register(t3); /* rope_sin / v0_cur / aux */

RWByteAddressBuffer uav0 : register(u0); /* primary output */
RWByteAddressBuffer uav1 : register(u1); /* secondary output (k_cache / v_cache) */
RWByteAddressBuffer uav2 : register(u2); /* tertiary output (v_cache) */

float read_f32(ByteAddressBuffer buf, uint idx) {
    return asfloat(buf.Load(idx * 4u));
}

float rw_read_f32(RWByteAddressBuffer buf, uint idx) {
    return asfloat(buf.Load(idx * 4u));
}

void rw_write_f32(RWByteAddressBuffer buf, uint idx, float v) {
    buf.Store(idx * 4u, asuint(v));
}

float read_f16(ByteAddressBuffer buf, uint idx) {
    uint word = buf.Load((idx >> 1u) * 4u);
    uint h = (idx & 1u) ? (word >> 16u) : (word & 0xFFFFu);
    return f16tof32(h);
}

float rw_read_f16(RWByteAddressBuffer buf, uint idx) {
    uint word = buf.Load((idx >> 1u) * 4u);
    uint h = (idx & 1u) ? (word >> 16u) : (word & 0xFFFFu);
    return f16tof32(h);
}

/* Note: f32tof16 writes to 16-bit halves; each thread owns a distinct even/odd pair or 2-elem stride */
void rw_write_f16_pair(RWByteAddressBuffer buf, uint pair_idx, float v0, float v1) {
    uint p = (f32tof16(v0) & 0xFFFFu) | ((f32tof16(v1) & 0xFFFFu) << 16u);
    buf.Store(pair_idx * 4u, p);
}

/* 1. Token Embedding Lookup: p0=tok, p1=d_model */
[numthreads(64, 1, 1)]
void embed_lookup(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < p1) {
        rw_write_f32(uav0, i, read_f32(srv0, p0 * p1 + i));
    }
}

/* 2. RMSNorm: p0=n, f0=eps. srv0=x, srv1=w, uav0=out */
groupshared float s_rms[256];
[numthreads(256, 1, 1)]
void rmsnorm_gcn(uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    float ss = 0.0f;
    for (uint i = lid; i < p0; i += 256u) {
        float v = read_f32(srv0, i);
        ss += v * v;
    }
    s_rms[lid] = ss;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) s_rms[lid] += s_rms[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv = rsqrt(s_rms[0] / (float)p0 + f0);
    for (uint i = lid; i < p0; i += 256u) {
        rw_write_f32(uav0, i, read_f32(srv0, i) * inv * read_f32(srv1, i));
    }
}

/* 3. FP32 GEMV: p0=rows, p1=cols, p2=flags (bit0: residual add). srv0=W, srv1=x, uav0=y */
groupshared float s_gemv64[64];
[numthreads(64, 1, 1)]
void gemv_fp32_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    uint lid = gtid.x;
    if (row >= p0) return;

    float acc = 0.0f;
    uint base = row * p1;
    for (uint c = lid; c < p1; c += 64u) {
        acc += read_f32(srv0, base + c) * read_f32(srv1, c);
    }
    s_gemv64[lid] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) s_gemv64[lid] += s_gemv64[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        float val = s_gemv64[0];
        if (p2 & 1u) val += rw_read_f32(uav0, row);
        rw_write_f32(uav0, row, val);
    }
}

/* 4. Q4_0 Split-SoA GEMV: p0=rows, p1=padded_cols, p2=flags (bit0: residual add)
 *    srv0=qs (16 bytes per 32 weights), srv1=scales (FP16 per row), srv2=x, uav0=y */
[numthreads(64, 1, 1)]
void gemv_q4_0_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    uint lid = gtid.x;
    if (row >= p0) return;

    uint n_blocks = p1 / 32u;
    uint row_qbytes = n_blocks * 16u;
    uint base_b = row * row_qbytes;

    float acc = 0.0f;
    for (uint blk = lid; blk < n_blocks; blk += 64u) {
        uint4 q4 = srv0.Load4(base_b + blk * 16u);
        uint xbase = blk * 32u;
        float bsum = 0.0f;
        [unroll]
        for (uint w = 0u; w < 4u; w++) {
            uint word = (w == 0u) ? q4.x : ((w == 1u) ? q4.y : ((w == 2u) ? q4.z : q4.w));
            [unroll]
            for (uint j = 0u; j < 4u; j++) {
                uint byte_v = (word >> (j * 8u)) & 0xFFu;
                float q0 = (float)((int)(byte_v & 0xFu) - 8);
                float q1 = (float)((int)(byte_v >> 4u) - 8);
                uint c0 = xbase + w * 4u + j;
                uint c1 = c0 + 16u;
                bsum += q0 * read_f32(srv2, c0) + q1 * read_f32(srv2, c1);
            }
        }
        acc += bsum;
    }
    s_gemv64[lid] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) s_gemv64[lid] += s_gemv64[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        float sc = read_f16(srv1, row);
        float val = s_gemv64[0] * sc;
        if (p2 & 1u) val += rw_read_f32(uav0, row);
        rw_write_f32(uav0, row, val);
    }
}

/* 5. T158 Split-SoA GEMV with Split-Byte T2+T3 LDS LUT (9 + 27 = 36 floats/group, 64-group tiles = 9.2 KB LDS)
 *    4 wavefronts per threadgroup (256 threads) -> 4 output rows per threadgroup.
 *    p0=rows, p1=padded_cols, p2=flags (bit0: residual add).
 *    srv0=qs (5 trits/byte), srv1=scales (FP16 per row), srv2=x, uav0=y */
groupshared float s_lut2[64 * 9];
groupshared float s_lut3[64 * 27];
groupshared float s_t158_red[256];

[numthreads(256, 1, 1)]
void gemv_t158_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    uint wf = lid >> 6u;      /* 0..3 */
    uint lane = lid & 63u;    /* 0..63 */
    uint row = gid.x * 4u + wf;
    uint ng = p1 / 5u;

    float acc = 0.0f;
    for (uint tg = 0u; tg < ng; tg += 64u) {
        uint g_tile = min(64u, ng - tg);
        /* Cooperative load of T2 (9) + T3 (27) LUT into LDS */
        for (uint idx = lid; idx < g_tile * 36u; idx += 256u) {
            uint g_local = idx / 36u;
            uint slot = idx - g_local * 36u;
            uint xbase = (tg + g_local) * 5u;
            if (slot < 9u) {
                int t0 = (int)(slot % 3u) - 1;
                int t1 = (int)((slot / 3u) % 3u) - 1;
                s_lut2[g_local * 9u + slot] = (float)t0 * read_f32(srv2, xbase + 0u)
                                            + (float)t1 * read_f32(srv2, xbase + 1u);
            } else {
                uint s3 = slot - 9u;
                int t2 = (int)(s3 % 3u) - 1;
                int t3 = (int)((s3 / 3u) % 3u) - 1;
                int t4 = (int)((s3 / 9u) % 3u) - 1;
                s_lut3[g_local * 27u + s3] = (float)t2 * read_f32(srv2, xbase + 2u)
                                           + (float)t3 * read_f32(srv2, xbase + 3u)
                                           + (float)t4 * read_f32(srv2, xbase + 4u);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (row < p0) {
            uint row_base = row * ng + tg;
            for (uint g_local = lane; g_local < g_tile; g_local += 64u) {
                uint byte_addr = row_base + g_local;
                uint word = srv0.Load((byte_addr >> 2u) * 4u);
                uint b = (word >> ((byte_addr & 3u) * 8u)) & 0xFFu;
                uint t3 = (b * 228u) >> 11u; /* exact floor(b / 9) for b in 0..242 */
                uint t2 = b - t3 * 9u;
                acc += s_lut2[g_local * 9u + t2] + s_lut3[g_local * 27u + t3];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_t158_red[lid] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lane < s) s_t158_red[lid] += s_t158_red[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u && row < p0) {
        float sc = read_f16(srv1, row);
        float val = s_t158_red[wf * 64u] * sc;
        if (p2 & 1u) val += rw_read_f32(uav0, row);
        rw_write_f32(uav0, row, val);
    }
}

/* 6. RoPE + Optional QK-Norm + Optional Value Residual + KV Cache Write
 *    p0=pos, p1=n_heads, p2=n_kv_heads, p3=head_dim, p4=kv_type (0=FP32,1=FP16), p5=arch_flags
 *    f0=rms_eps
 *    srv0=rope_cos (at pos*(head_dim/2)), srv1=rope_sin, srv2=k_in, srv3=v_in
 *    uav0=q (in/out), uav1=k_cache, uav2=v_cache
 */
[numthreads(64, 1, 1)]
void rope_kv_write_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint hd = p3;
    uint half_hd = hd >> 1u;
    uint q_dim = p1 * hd;
    uint kv_dim = p2 * hd;

    if (i < q_dim) {
        uint h = i / hd;
        uint d = i - h * hd;
        if (d < half_hd) {
            uint i0 = h * hd + d;
            uint i1 = i0 + half_hd;
            float q0 = rw_read_f32(uav0, i0);
            float q1 = rw_read_f32(uav0, i1);
            float c = read_f32(srv0, p0 * half_hd + d);
            float s = read_f32(srv1, p0 * half_hd + d);
            rw_write_f32(uav0, i0, q0 * c - q1 * s);
            rw_write_f32(uav0, i1, q0 * s + q1 * c);
        }
    }

    if (i < kv_dim) {
        uint h = i / hd;
        uint d = i - h * hd;
        uint dst_off = p0 * kv_dim + i;
        float k_val = read_f32(srv2, i);
        if (d < half_hd) {
            float k0 = read_f32(srv2, h * hd + d);
            float k1 = read_f32(srv2, h * hd + d + half_hd);
            float c = read_f32(srv0, p0 * half_hd + d);
            float s = read_f32(srv1, p0 * half_hd + d);
            k_val = k0 * c - k1 * s;
            float k_hi = k0 * s + k1 * c;
            uint dst_hi = p0 * kv_dim + h * hd + d + half_hd;
            if (p4 == 1u) {
                /* Wait: pairs for FP16 must not race on 32-bit word; handle pair at d%2==0 */
                if ((d & 1u) == 0u) {
                    float k0_b = read_f32(srv2, h * hd + d + 1u);
                    float k1_b = read_f32(srv2, h * hd + d + 1u + half_hd);
                    float c_b = read_f32(srv0, p0 * half_hd + d + 1u);
                    float s_b = read_f32(srv1, p0 * half_hd + d + 1u);
                    rw_write_f16_pair(uav1, dst_off >> 1u, k_val, k0_b * c_b - k1_b * s_b);
                    rw_write_f16_pair(uav1, dst_hi >> 1u, k_hi, k0_b * s_b + k1_b * c_b);
                }
            } else {
                rw_write_f32(uav1, dst_off, k_val);
                rw_write_f32(uav1, dst_hi, k_hi);
            }
        }
        float v_val = read_f32(srv3, i);
        if (p4 == 1u) {
            if ((i & 1u) == 0u) {
                float v_b = (i + 1u < kv_dim) ? read_f32(srv3, i + 1u) : 0.0f;
                rw_write_f16_pair(uav2, dst_off >> 1u, v_val, v_b);
            }
        } else {
            rw_write_f32(uav2, dst_off, v_val);
        }
    }
}

/* 7. Causal GQA Attention (1 wavefront = 64 lanes per query head)
 *    p0=pos, p1=n_heads, p2=n_kv_heads, p3=head_dim, p4=kv_type (0=FP32,1=FP16)
 *    f0=inv_sqrt_hd
 *    srv0=q, srv1=k_cache, srv2=v_cache, uav0=xb2
 */
groupshared float s_att[64];
groupshared float s_q[64];
[numthreads(64, 1, 1)]
void gqa_attn_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint h = gid.x;
    uint lane = gtid.x;
    if (h >= p1) return;

    uint hd = p3;
    uint kv_mul = p1 / p2;
    uint kv_h = h / kv_mul;
    uint kv_dim = p2 * hd;

    if (lane < hd) s_q[lane] = read_f32(srv0, h * hd + lane);
    GroupMemoryBarrierWithGroupSync();

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float out_v = 0.0f;

    for (uint t = 0u; t <= p0; t++) {
        uint k_off = t * kv_dim + kv_h * hd;
        float partial = 0.0f;
        if (lane < hd) {
            float kv = (p4 == 1u) ? read_f16(srv1, k_off + lane) : read_f32(srv1, k_off + lane);
            partial = s_q[lane] * kv;
        }
        s_att[lane] = partial;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lane < s) s_att[lane] += s_att[lane + s];
            GroupMemoryBarrierWithGroupSync();
        }
        float score = s_att[0] * f0;
        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float p_val = exp(score - m_new);
        l_sum = l_sum * alpha + p_val;
        if (lane < hd) {
            float vv = (p4 == 1u) ? read_f16(srv2, k_off + lane) : read_f32(srv2, k_off + lane);
            out_v = out_v * alpha + p_val * vv;
        }
        m_max = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane < hd) {
        rw_write_f32(uav0, h * hd + lane, out_v / max(l_sum, 1e-12f));
    }
}

/* 8. FFN Activation: p0=d_ff, p1=use_silu. uav0=gate (hb), srv0=up (hb2) */
[numthreads(64, 1, 1)]
void ffn_act_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p0) return;
    float g = rw_read_f32(uav0, i);
    float u = read_f32(srv0, i);
    float a = (p1 != 0u) ? (g / (1.0f + exp(-g))) : ((g > 0.0f) ? (g * g) : 0.0f);
    rw_write_f32(uav0, i, a * u);
}

/* 9. Logit Softcap: p0=vocab_size, f0=cap. uav0=logits */
[numthreads(64, 1, 1)]
void softcap_logits_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p0) return;
    float x = rw_read_f32(uav0, i);
    float y = f0 * tanh(x / f0);
    rw_write_f32(uav0, i, y);
}

/* 10. Argmax: p0=vocab_size. srv0=logits, uav0=out_tok */
groupshared float s_am_v[256];
groupshared uint  s_am_i[256];
[numthreads(256, 1, 1)]
void argmax_gcn(uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    float bv = -1e30f;
    uint  bi = 0u;
    for (uint i = lid; i < p0; i += 256u) {
        float v = read_f32(srv0, i);
        if (v > bv) { bv = v; bi = i; }
    }
    s_am_v[lid] = bv;
    s_am_i[lid] = bi;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            if (s_am_v[lid + s] > s_am_v[lid]) {
                s_am_v[lid] = s_am_v[lid + s];
                s_am_i[lid] = s_am_i[lid + s];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
        uav0.Store(0u, s_am_i[0]);
    }
}
