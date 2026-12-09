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
ByteAddressBuffer   srv1 : register(t1); /* scales / x / k_cache / out_tok */
ByteAddressBuffer   srv2 : register(t2); /* rope_cos / v_cache / w3.qs */
ByteAddressBuffer   srv3 : register(t3); /* rope_sin / v0_cur / w3.scales */
ByteAddressBuffer   srv4 : register(t4); /* fused glu x */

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

/* 1. Token Embedding Lookup: p0=tok, p1=d_model, p2=use_indirect_tok (from srv1[0]), p3=vocab_size */
[numthreads(64, 1, 1)]
void embed_lookup(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < p1) {
        uint tok = (p2 != 0u) ? srv1.Load(0u) : p0;
        if (p3 > 0u && tok >= p3) tok = 0u;
        rw_write_f32(uav0, i, read_f32(srv0, tok * p1 + i));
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
    for (uint i2 = lid; i2 < p0; i2 += 256u) {
        rw_write_f32(uav0, i2, read_f32(srv0, i2) * inv * read_f32(srv1, i2));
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
    if ((p1 & 3u) == 0u) {
        uint n4 = p1 >> 2u;
        for (uint c4 = lid; c4 < n4; c4 += 64u) {
            uint4 wv = srv0.Load4((base + c4 * 4u) * 4u);
            uint4 xv = srv1.Load4((c4 * 4u) * 4u);
            acc += dot(asfloat(wv), asfloat(xv));
        }
    } else {
        for (uint c = lid; c < p1; c += 64u) {
            acc += read_f32(srv0, base + c) * read_f32(srv1, c);
        }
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

/* 4. Q4_0 Split-SoA GEMV (32 output rows/TG, 8 row-groups x 32 lanes, 4 rows/thread, zero K-loop barriers, 1 KB LDS)
 *    p0=rows, p1=padded_cols, p2=flags (bit0: residual add)
 *    srv0=qs (16 bytes per 32 weights), srv1=scales (FP16 per 32-weight block), srv2=x, uav0=y */
groupshared float s_q4_red[256];
groupshared float s_q4_red2[256];
groupshared float4 s_q4_red4[256];

float q4_word_dot(uint wd, float4 xa, float4 xb) {
    uint b0 = wd & 0xFFu;
    uint b1 = (wd >> 8u) & 0xFFu;
    uint b2 = (wd >> 16u) & 0xFFu;
    uint b3 = wd >> 24u;
    return (float)(b0 & 0xFu) * xa.x + (float)(b0 >> 4u) * xa.y
         + (float)(b1 & 0xFu) * xa.z + (float)(b1 >> 4u) * xa.w
         + (float)(b2 & 0xFu) * xb.x + (float)(b2 >> 4u) * xb.y
         + (float)(b3 & 0xFu) * xb.z + (float)(b3 >> 4u) * xb.w;
}

[numthreads(256, 1, 1)]
void gemv_q4_0_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid    = gtid.x;
    uint rg     = lid >> 5u;   /* 0..7  */
    uint lane32 = lid & 31u;   /* 0..31 */
    uint row0   = (gid.x * 8u + rg) * 4u;

    uint n_blocks = p1 / 32u;
    uint stride_b = n_blocks * 16u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint bl = lane32; bl < n_blocks; bl += 32u) {
        uint boff = bl * 16u;
        uint4 q0 = (row0 + 0u < p0) ? srv0.Load4((row0 + 0u) * stride_b + boff) : uint4(0u, 0u, 0u, 0u);
        uint4 q1 = (row0 + 1u < p0) ? srv0.Load4((row0 + 1u) * stride_b + boff) : uint4(0u, 0u, 0u, 0u);
        uint4 q2 = (row0 + 2u < p0) ? srv0.Load4((row0 + 2u) * stride_b + boff) : uint4(0u, 0u, 0u, 0u);
        uint4 q3 = (row0 + 3u < p0) ? srv0.Load4((row0 + 3u) * stride_b + boff) : uint4(0u, 0u, 0u, 0u);

        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, sx = 0.0f;
        [unroll]
        for (uint w = 0u; w < 4u; w++) {
            float4 xa = asfloat(srv2.Load4((bl * 32u + w * 8u) * 4u));
            float4 xb = asfloat(srv2.Load4((bl * 32u + w * 8u + 4u) * 4u));
            sx += xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
            uint w0 = (w == 0u) ? q0.x : ((w == 1u) ? q0.y : ((w == 2u) ? q0.z : q0.w));
            uint w1 = (w == 0u) ? q1.x : ((w == 1u) ? q1.y : ((w == 2u) ? q1.z : q1.w));
            uint w2 = (w == 0u) ? q2.x : ((w == 1u) ? q2.y : ((w == 2u) ? q2.z : q2.w));
            uint w3 = (w == 0u) ? q3.x : ((w == 1u) ? q3.y : ((w == 2u) ? q3.z : q3.w));
            b0 += q4_word_dot(w0, xa, xb);
            b1 += q4_word_dot(w1, xa, xb);
            b2 += q4_word_dot(w2, xa, xb);
            b3 += q4_word_dot(w3, xa, xb);
        }
        float sub8 = 8.0f * sx;
        if (row0 + 0u < p0) acc0 += (b0 - sub8) * read_f16(srv1, (row0 + 0u) * n_blocks + bl);
        if (row0 + 1u < p0) acc1 += (b1 - sub8) * read_f16(srv1, (row0 + 1u) * n_blocks + bl);
        if (row0 + 2u < p0) acc2 += (b2 - sub8) * read_f16(srv1, (row0 + 2u) * n_blocks + bl);
        if (row0 + 3u < p0) acc3 += (b3 - sub8) * read_f16(srv1, (row0 + 3u) * n_blocks + bl);
    }

    /* 5-barrier float4 tree reduction across all 4 rows in lockstep */
    s_q4_red4[lid] = float4(acc0, acc1, acc2, acc3);
    GroupMemoryBarrierWithGroupSync();
    if (lane32 < 16u) s_q4_red4[lid] += s_q4_red4[lid + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane32 < 8u)  s_q4_red4[lid] += s_q4_red4[lid + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane32 < 4u)  s_q4_red4[lid] += s_q4_red4[lid + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane32 < 2u)  s_q4_red4[lid] += s_q4_red4[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane32 == 0u) {
        float4 tot = s_q4_red4[lid] + s_q4_red4[lid + 1u];
        float vals[4] = { tot.x, tot.y, tot.z, tot.w };
        [unroll]
        for (uint r = 0u; r < 4u; r++) {
            if (row0 + r < p0) {
                float val = vals[r];
                if (p2 & 1u) val += rw_read_f32(uav0, row0 + r);
                rw_write_f32(uav0, row0 + r, val);
            }
        }
    }
}

/* 4b. Fused Q4_0 W1+W3+Act GLU (16 output rows/TG, 8 row-groups x 32 lanes, 2 rows/thread, zero K-loop barriers)
 *     p0=d_ff, p1=padded_cols, p2=use_silu
 *     srv0=w1.qs, srv1=w1.scales, srv2=w3.qs, srv3=w3.scales, srv4=x, uav0=hb */
[numthreads(256, 1, 1)]
void gemv_q4_0_glu_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid    = gtid.x;
    uint rg     = lid >> 5u;
    uint lane32 = lid & 31u;
    uint row0   = (gid.x * 8u + rg) * 2u;

    uint n_blocks = p1 / 32u;
    uint stride_b = n_blocks * 16u;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint bl = lane32; bl < n_blocks; bl += 32u) {
        uint boff = bl * 16u;
        uint off0 = (row0 + 0u) * stride_b + boff;
        uint off1 = (row0 + 1u) * stride_b + boff;
        uint4 qg0 = (row0 + 0u < p0) ? srv0.Load4(off0) : uint4(0u, 0u, 0u, 0u);
        uint4 qg1 = (row0 + 1u < p0) ? srv0.Load4(off1) : uint4(0u, 0u, 0u, 0u);
        uint4 qu0 = (row0 + 0u < p0) ? srv2.Load4(off0) : uint4(0u, 0u, 0u, 0u);
        uint4 qu1 = (row0 + 1u < p0) ? srv2.Load4(off1) : uint4(0u, 0u, 0u, 0u);

        float bg0 = 0.0f, bg1 = 0.0f, bu0 = 0.0f, bu1 = 0.0f, sx = 0.0f;
        [unroll]
        for (uint w = 0u; w < 4u; w++) {
            float4 xa = asfloat(srv4.Load4((bl * 32u + w * 8u) * 4u));
            float4 xb = asfloat(srv4.Load4((bl * 32u + w * 8u + 4u) * 4u));
            sx += xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
            uint wg0 = (w == 0u) ? qg0.x : ((w == 1u) ? qg0.y : ((w == 2u) ? qg0.z : qg0.w));
            uint wg1 = (w == 0u) ? qg1.x : ((w == 1u) ? qg1.y : ((w == 2u) ? qg1.z : qg1.w));
            uint wu0 = (w == 0u) ? qu0.x : ((w == 1u) ? qu0.y : ((w == 2u) ? qu0.z : qu0.w));
            uint wu1 = (w == 0u) ? qu1.x : ((w == 1u) ? qu1.y : ((w == 2u) ? qu1.z : qu1.w));
            bg0 += q4_word_dot(wg0, xa, xb);
            bg1 += q4_word_dot(wg1, xa, xb);
            bu0 += q4_word_dot(wu0, xa, xb);
            bu1 += q4_word_dot(wu1, xa, xb);
        }
        float sub8 = 8.0f * sx;
        if (row0 + 0u < p0) {
            uint si0 = (row0 + 0u) * n_blocks + bl;
            ag0 += (bg0 - sub8) * read_f16(srv1, si0);
            au0 += (bu0 - sub8) * read_f16(srv3, si0);
        }
        if (row0 + 1u < p0) {
            uint si1 = (row0 + 1u) * n_blocks + bl;
            ag1 += (bg1 - sub8) * read_f16(srv1, si1);
            au1 += (bu1 - sub8) * read_f16(srv3, si1);
        }
    }

    /* 5-barrier float4 tree reduction across both (gate, up) output rows in lockstep */
    s_q4_red4[lid] = float4(ag0, au0, ag1, au1);
    GroupMemoryBarrierWithGroupSync();
    if (lane32 < 16u) s_q4_red4[lid] += s_q4_red4[lid + 16u];
    GroupMemoryBarrierWithGroupSync();
    if (lane32 < 8u)  s_q4_red4[lid] += s_q4_red4[lid + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane32 < 4u)  s_q4_red4[lid] += s_q4_red4[lid + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane32 < 2u)  s_q4_red4[lid] += s_q4_red4[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane32 == 0u) {
        float4 tot = s_q4_red4[lid] + s_q4_red4[lid + 1u];
        if (row0 + 0u < p0) {
            float g = tot.x, u = tot.y;
            float a = (p2 != 0u) ? (g / (1.0f + exp(-g))) : ((g > 0.0f) ? (g * g) : 0.0f);
            rw_write_f32(uav0, row0 + 0u, a * u);
        }
        if (row0 + 1u < p0) {
            float g = tot.z, u = tot.w;
            float a = (p2 != 0u) ? (g / (1.0f + exp(-g))) : ((g > 0.0f) ? (g * g) : 0.0f);
            rw_write_f32(uav0, row0 + 1u, a * u);
        }
    }
}

/* 5. T158 Split-SoA GEMV (128 output rows/TG, 64 row-groups x 4 lanes, 2 rows/thread, cooperative T2+T3 LDS LUT + Load4)
 *    p0=rows, p1=padded_cols, p2=flags (bit0: residual add).
 *    srv0=qs (5 trits/byte), srv1=scales (FP16 per row), srv2=x, uav0=y */
groupshared float s_tx[320];
groupshared float s_lut2[64 * 9];
groupshared float s_lut3[64 * 27];
groupshared float s_t158_red[256];
groupshared float s_t158_red2[256];

uint load_u8(ByteAddressBuffer buf, uint byte_addr) {
    uint w = buf.Load(byte_addr & ~3u);
    return (w >> ((byte_addr & 3u) * 8u)) & 0xFFu;
}

[numthreads(256, 1, 1)]
void gemv_t158_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;  /* 0..63 */
    uint lane4   = lid & 3u;   /* 0..3  */
    uint row     = gid.x * 64u + r_local;
    uint ng      = p1 / 5u;

    float acc = 0.0f;
    for (uint tg = 0u; tg < ng; tg += 64u) {
        uint g_tile = min(64u, ng - tg);
        uint x_cnt  = g_tile * 5u;
        for (uint i = lid; i < x_cnt; i += 256u) {
            s_tx[i] = read_f32(srv2, tg * 5u + i);
        }
        GroupMemoryBarrierWithGroupSync();

        uint g_loc = lid >> 2u;
        uint sub   = lid & 3u;
        if (g_loc < g_tile) {
            uint xb = g_loc * 5u;
            if (sub == 0u) {
                float x0 = s_tx[xb + 0u];
                float x1 = s_tx[xb + 1u];
                uint lb = g_loc * 9u;
                s_lut2[lb + 0u] = -x1 - x0;
                s_lut2[lb + 1u] = -x1;
                s_lut2[lb + 2u] = -x1 + x0;
                s_lut2[lb + 3u] = -x0;
                s_lut2[lb + 4u] =  0.0f;
                s_lut2[lb + 5u] =  x0;
                s_lut2[lb + 6u] =  x1 - x0;
                s_lut2[lb + 7u] =  x1;
                s_lut2[lb + 8u] =  x1 + x0;
            } else {
                float t4v = (sub == 1u) ? -1.0f : ((sub == 2u) ? 0.0f : 1.0f);
                float t4x4 = t4v * s_tx[xb + 4u];
                float x2 = s_tx[xb + 2u];
                float x3 = s_tx[xb + 3u];
                uint lb = g_loc * 27u + (sub - 1u) * 9u;
                s_lut3[lb + 0u] = t4x4 - x3 - x2;
                s_lut3[lb + 1u] = t4x4 - x3;
                s_lut3[lb + 2u] = t4x4 - x3 + x2;
                s_lut3[lb + 3u] = t4x4 - x2;
                s_lut3[lb + 4u] = t4x4;
                s_lut3[lb + 5u] = t4x4 + x2;
                s_lut3[lb + 6u] = t4x4 + x3 - x2;
                s_lut3[lb + 7u] = t4x4 + x3;
                s_lut3[lb + 8u] = t4x4 + x3 + x2;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (row < p0 && lane4 * 16u + 16u <= g_tile && (ng & 3u) == 0u) {
            uint4 qw = srv0.Load4(row * ng + tg + lane4 * 16u);
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                uint word = (w == 0u) ? qw.x : ((w == 1u) ? qw.y : ((w == 2u) ? qw.z : qw.w));
                [unroll]
                for (uint j = 0u; j < 4u; j++) {
                    uint g_idx = lane4 * 16u + w * 4u + j;
                    uint b = (word >> (j * 8u)) & 0xFFu;
                    uint t3 = (b * 228u) >> 11u;
                    uint t2 = b - t3 * 9u;
                    acc += s_lut2[g_idx * 9u + t2] + s_lut3[g_idx * 27u + t3];
                }
            }
        } else if (row < p0) {
            uint g_start = lane4 * 16u;
            uint g_end   = min(g_start + 16u, g_tile);
            for (uint g_idx = g_start; g_idx < g_end; g_idx++) {
                uint b = load_u8(srv0, row * ng + tg + g_idx);
                uint t3 = (b * 228u) >> 11u;
                uint t2 = b - t3 * 9u;
                acc += s_lut2[g_idx * 9u + t2] + s_lut3[g_idx * 27u + t3];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_t158_red[lid] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) s_t158_red[lid] += s_t158_red[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane4 == 0u && row < p0) {
        float sc = read_f16(srv1, row);
        float val = (s_t158_red[lid] + s_t158_red[lid + 1u]) * sc;
        if (p2 & 1u) val += rw_read_f32(uav0, row);
        rw_write_f32(uav0, row, val);
    }
}

[numthreads(256, 1, 1)]
void gemv_t158_2r_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;  /* 0..63 */
    uint lane4   = lid & 3u;   /* 0..3  */
    uint row0    = gid.x * 128u + r_local;
    uint row1    = row0 + 64u;
    uint ng      = p1 / 5u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint tg = 0u; tg < ng; tg += 64u) {
        uint g_tile = min(64u, ng - tg);
        uint x_cnt  = g_tile * 5u;
        for (uint i = lid; i < x_cnt; i += 256u) {
            s_tx[i] = read_f32(srv2, tg * 5u + i);
        }
        GroupMemoryBarrierWithGroupSync();

        uint g_loc = lid >> 2u;
        uint sub   = lid & 3u;
        if (g_loc < g_tile) {
            uint xb = g_loc * 5u;
            if (sub == 0u) {
                float x0 = s_tx[xb + 0u];
                float x1 = s_tx[xb + 1u];
                uint lb = g_loc * 9u;
                s_lut2[lb + 0u] = -x1 - x0;
                s_lut2[lb + 1u] = -x1;
                s_lut2[lb + 2u] = -x1 + x0;
                s_lut2[lb + 3u] = -x0;
                s_lut2[lb + 4u] =  0.0f;
                s_lut2[lb + 5u] =  x0;
                s_lut2[lb + 6u] =  x1 - x0;
                s_lut2[lb + 7u] =  x1;
                s_lut2[lb + 8u] =  x1 + x0;
            } else {
                float t4v = (sub == 1u) ? -1.0f : ((sub == 2u) ? 0.0f : 1.0f);
                float t4x4 = t4v * s_tx[xb + 4u];
                float x2 = s_tx[xb + 2u];
                float x3 = s_tx[xb + 3u];
                uint lb = g_loc * 27u + (sub - 1u) * 9u;
                s_lut3[lb + 0u] = t4x4 - x3 - x2;
                s_lut3[lb + 1u] = t4x4 - x3;
                s_lut3[lb + 2u] = t4x4 - x3 + x2;
                s_lut3[lb + 3u] = t4x4 - x2;
                s_lut3[lb + 4u] = t4x4;
                s_lut3[lb + 5u] = t4x4 + x2;
                s_lut3[lb + 6u] = t4x4 + x3 - x2;
                s_lut3[lb + 7u] = t4x4 + x3;
                s_lut3[lb + 8u] = t4x4 + x3 + x2;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (lane4 * 16u + 16u <= g_tile && (ng & 3u) == 0u) {
            uint4 qw0 = (row0 < p0) ? srv0.Load4(row0 * ng + tg + lane4 * 16u) : uint4(0u, 0u, 0u, 0u);
            uint4 qw1 = (row1 < p0) ? srv0.Load4(row1 * ng + tg + lane4 * 16u) : uint4(0u, 0u, 0u, 0u);
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                uint word0 = (w == 0u) ? qw0.x : ((w == 1u) ? qw0.y : ((w == 2u) ? qw0.z : qw0.w));
                uint word1 = (w == 0u) ? qw1.x : ((w == 1u) ? qw1.y : ((w == 2u) ? qw1.z : qw1.w));
                [unroll]
                for (uint j = 0u; j < 4u; j++) {
                    uint g_idx = lane4 * 16u + w * 4u + j;
                    uint b0 = (word0 >> (j * 8u)) & 0xFFu;
                    uint b1 = (word1 >> (j * 8u)) & 0xFFu;
                    uint t3_0 = (b0 * 228u) >> 11u;
                    uint t2_0 = b0 - t3_0 * 9u;
                    uint t3_1 = (b1 * 228u) >> 11u;
                    uint t2_1 = b1 - t3_1 * 9u;
                    acc0 += s_lut2[g_idx * 9u + t2_0] + s_lut3[g_idx * 27u + t3_0];
                    acc1 += s_lut2[g_idx * 9u + t2_1] + s_lut3[g_idx * 27u + t3_1];
                }
            }
        } else {
            uint g_start = lane4 * 16u;
            uint g_end   = min(g_start + 16u, g_tile);
            for (uint g_idx = g_start; g_idx < g_end; g_idx++) {
                if (row0 < p0) {
                    uint b0 = load_u8(srv0, row0 * ng + tg + g_idx);
                    uint t3_0 = (b0 * 228u) >> 11u;
                    uint t2_0 = b0 - t3_0 * 9u;
                    acc0 += s_lut2[g_idx * 9u + t2_0] + s_lut3[g_idx * 27u + t3_0];
                }
                if (row1 < p0) {
                    uint b1 = load_u8(srv0, row1 * ng + tg + g_idx);
                    uint t3_1 = (b1 * 228u) >> 11u;
                    uint t2_1 = b1 - t3_1 * 9u;
                    acc1 += s_lut2[g_idx * 9u + t2_1] + s_lut3[g_idx * 27u + t3_1];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_t158_red[lid]  = acc0;
    s_t158_red2[lid] = acc1;
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) {
        s_t158_red[lid]  += s_t158_red[lid + 2u];
        s_t158_red2[lid] += s_t158_red2[lid + 2u];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane4 == 0u) {
        if (row0 < p0) {
            float val = (s_t158_red[lid] + s_t158_red[lid + 1u]) * read_f16(srv1, row0);
            if (p2 & 1u) val += rw_read_f32(uav0, row0);
            rw_write_f32(uav0, row0, val);
        }
        if (row1 < p0) {
            float val = (s_t158_red2[lid] + s_t158_red2[lid + 1u]) * read_f16(srv1, row1);
            if (p2 & 1u) val += rw_read_f32(uav0, row1);
            rw_write_f32(uav0, row1, val);
        }
    }
}

/* 5b. Fused T158 W1+W3+Act GLU (64 output rows/TG, 4 lanes/row)
 *     p0=d_ff, p1=padded_cols, p2=use_silu
 *     srv0=w1.qs, srv1=w1.scales, srv2=w3.qs, srv3=w3.scales, srv4=x, uav0=hb */
[numthreads(256, 1, 1)]
void gemv_t158_glu_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;
    uint lane4   = lid & 3u;
    uint row     = gid.x * 64u + r_local;
    uint ng      = p1 / 5u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint tg = 0u; tg < ng; tg += 64u) {
        uint g_tile = min(64u, ng - tg);
        uint x_cnt  = g_tile * 5u;
        for (uint i = lid; i < x_cnt; i += 256u) {
            s_tx[i] = read_f32(srv4, tg * 5u + i);
        }
        GroupMemoryBarrierWithGroupSync();

        uint g_loc = lid >> 2u;
        uint sub   = lid & 3u;
        if (g_loc < g_tile) {
            uint xb = g_loc * 5u;
            if (sub == 0u) {
                float x0 = s_tx[xb + 0u];
                float x1 = s_tx[xb + 1u];
                uint lb = g_loc * 9u;
                s_lut2[lb + 0u] = -x1 - x0;
                s_lut2[lb + 1u] = -x1;
                s_lut2[lb + 2u] = -x1 + x0;
                s_lut2[lb + 3u] = -x0;
                s_lut2[lb + 4u] =  0.0f;
                s_lut2[lb + 5u] =  x0;
                s_lut2[lb + 6u] =  x1 - x0;
                s_lut2[lb + 7u] =  x1;
                s_lut2[lb + 8u] =  x1 + x0;
            } else {
                float t4v = (sub == 1u) ? -1.0f : ((sub == 2u) ? 0.0f : 1.0f);
                float t4x4 = t4v * s_tx[xb + 4u];
                float x2 = s_tx[xb + 2u];
                float x3 = s_tx[xb + 3u];
                uint lb = g_loc * 27u + (sub - 1u) * 9u;
                s_lut3[lb + 0u] = t4x4 - x3 - x2;
                s_lut3[lb + 1u] = t4x4 - x3;
                s_lut3[lb + 2u] = t4x4 - x3 + x2;
                s_lut3[lb + 3u] = t4x4 - x2;
                s_lut3[lb + 4u] = t4x4;
                s_lut3[lb + 5u] = t4x4 + x2;
                s_lut3[lb + 6u] = t4x4 + x3 - x2;
                s_lut3[lb + 7u] = t4x4 + x3;
                s_lut3[lb + 8u] = t4x4 + x3 + x2;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (row < p0 && lane4 * 16u + 16u <= g_tile && (ng & 3u) == 0u) {
            uint byte_addr = row * ng + tg + lane4 * 16u;
            uint4 qwg = srv0.Load4(byte_addr);
            uint4 qwu = srv2.Load4(byte_addr);
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                uint wg = (w == 0u) ? qwg.x : ((w == 1u) ? qwg.y : ((w == 2u) ? qwg.z : qwg.w));
                uint wu = (w == 0u) ? qwu.x : ((w == 1u) ? qwu.y : ((w == 2u) ? qwu.z : qwu.w));
                [unroll]
                for (uint j = 0u; j < 4u; j++) {
                    uint g_idx = lane4 * 16u + w * 4u + j;
                    uint bg = (wg >> (j * 8u)) & 0xFFu;
                    uint bu = (wu >> (j * 8u)) & 0xFFu;
                    uint t3g = (bg * 228u) >> 11u;
                    uint t2g = bg - t3g * 9u;
                    uint t3u = (bu * 228u) >> 11u;
                    uint t2u = bu - t3u * 9u;
                    acc_g += s_lut2[g_idx * 9u + t2g] + s_lut3[g_idx * 27u + t3g];
                    acc_u += s_lut2[g_idx * 9u + t2u] + s_lut3[g_idx * 27u + t3u];
                }
            }
        } else if (row < p0) {
            uint g_start = lane4 * 16u;
            uint g_end   = min(g_start + 16u, g_tile);
            for (uint g_idx = g_start; g_idx < g_end; g_idx++) {
                uint bg = load_u8(srv0, row * ng + tg + g_idx);
                uint bu = load_u8(srv2, row * ng + tg + g_idx);
                uint t3g = (bg * 228u) >> 11u;
                uint t2g = bg - t3g * 9u;
                uint t3u = (bu * 228u) >> 11u;
                uint t2u = bu - t3u * 9u;
                acc_g += s_lut2[g_idx * 9u + t2g] + s_lut3[g_idx * 27u + t3g];
                acc_u += s_lut2[g_idx * 9u + t2u] + s_lut3[g_idx * 27u + t3u];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_t158_red[lid]  = acc_g;
    s_t158_red2[lid] = acc_u;
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) {
        s_t158_red[lid]  += s_t158_red[lid + 2u];
        s_t158_red2[lid] += s_t158_red2[lid + 2u];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane4 == 0u && row < p0) {
        float g = (s_t158_red[lid]  + s_t158_red[lid + 1u])  * read_f16(srv1, row);
        float u = (s_t158_red2[lid] + s_t158_red2[lid + 1u]) * read_f16(srv3, row);
        float a = (p2 != 0u) ? (g / (1.0f + exp(-g))) : ((g > 0.0f) ? (g * g) : 0.0f);
        rw_write_f32(uav0, row, a * u);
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
groupshared float s_q[256];
[numthreads(64, 1, 1)]
void gqa_attn_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint h = gid.x;
    uint lane = gtid.x;
    if (h >= p1) return;

    uint hd = p3;
    uint kv_mul = p1 / p2;
    uint kv_h = h / kv_mul;
    uint kv_dim = p2 * hd;

    for (uint d = lane; d < hd; d += 64u) {
        s_q[d] = read_f32(srv0, h * hd + d);
    }
    GroupMemoryBarrierWithGroupSync();

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;

    for (uint t = 0u; t <= p0; t++) {
        uint k_off = t * kv_dim + kv_h * hd;
        float partial = 0.0f;
        for (uint d2 = lane; d2 < hd; d2 += 64u) {
            float kv = (p4 == 1u) ? read_f16(srv1, k_off + d2) : read_f32(srv1, k_off + d2);
            partial += s_q[d2] * kv;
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
            float vv0 = (p4 == 1u) ? read_f16(srv2, k_off + lane) : read_f32(srv2, k_off + lane);
            out0 = out0 * alpha + p_val * vv0;
        }
        if (lane + 64u < hd) {
            float vv1 = (p4 == 1u) ? read_f16(srv2, k_off + lane + 64u) : read_f32(srv2, k_off + lane + 64u);
            out1 = out1 * alpha + p_val * vv1;
        }
        if (lane + 128u < hd) {
            float vv2 = (p4 == 1u) ? read_f16(srv2, k_off + lane + 128u) : read_f32(srv2, k_off + lane + 128u);
            out2 = out2 * alpha + p_val * vv2;
        }
        if (lane + 192u < hd) {
            float vv3 = (p4 == 1u) ? read_f16(srv2, k_off + lane + 192u) : read_f32(srv2, k_off + lane + 192u);
            out3 = out3 * alpha + p_val * vv3;
        }
        m_max = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    float inv_l = 1.0f / max(l_sum, 1e-12f);
    if (lane < hd)        rw_write_f32(uav0, h * hd + lane,        out0 * inv_l);
    if (lane + 64u < hd)  rw_write_f32(uav0, h * hd + lane + 64u,  out1 * inv_l);
    if (lane + 128u < hd) rw_write_f32(uav0, h * hd + lane + 128u, out2 * inv_l);
    if (lane + 192u < hd) rw_write_f32(uav0, h * hd + lane + 192u, out3 * inv_l);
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
        uav0.Store(4u, asuint(s_am_v[0]));
    }
}

/* 11. Batched Prefill GEMM (B <= 8 tokens per submit, reading weights once across B tokens)
 *     p0=rows, p1=padded_cols, p2=flags (bit0: residual add), p3=batch (1..8), p4=x_stride_f32, p5=y_stride_f32 */
[numthreads(64, 1, 1)]
void gemm_fp32_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    uint lid = gtid.x;
    if (row >= p0) return;

    float acc[8];
    [unroll] for (uint b0 = 0u; b0 < 8u; b0++) acc[b0] = 0.0f;

    uint base = row * p1;
    if ((p1 & 3u) == 0u) {
        uint n4 = p1 >> 2u;
        for (uint c4 = lid; c4 < n4; c4 += 64u) {
            float4 wf = asfloat(srv0.Load4((base + c4 * 4u) * 4u));
            for (uint bt = 0u; bt < p3; bt++) {
                float4 xf = asfloat(srv1.Load4((bt * p4 + c4 * 4u) * 4u));
                acc[bt] += dot(wf, xf);
            }
        }
    } else {
        for (uint c = lid; c < p1; c += 64u) {
            float wv = read_f32(srv0, base + c);
            for (uint bt2 = 0u; bt2 < p3; bt2++) {
                acc[bt2] += wv * read_f32(srv1, bt2 * p4 + c);
            }
        }
    }

    for (uint br = 0u; br < p3; br++) {
        s_gemv64[lid] = acc[br];
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lid < s) s_gemv64[lid] += s_gemv64[lid + s];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lid == 0u) {
            uint y_idx = br * p5 + row;
            float val = s_gemv64[0];
            if (p2 & 1u) val += rw_read_f32(uav0, y_idx);
            rw_write_f32(uav0, y_idx, val);
        }
    }
}

groupshared float s_qx_b[8 * 256];
[numthreads(256, 1, 1)]
void gemm_q4_0_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    uint r_local = lid >> 3u;
    uint lane8   = lid & 7u;
    uint row     = gid.x * 32u + r_local;

    uint n_blocks = p1 / 32u;
    uint base_b   = row * (n_blocks * 16u);

    float acc[8];
    [unroll] for (uint bi = 0u; bi < 8u; bi++) acc[bi] = 0.0f;

    for (uint b0 = 0u; b0 < n_blocks; b0 += 8u) {
        uint b_tile = min(8u, n_blocks - b0);
        uint n_vec4 = b_tile * 8u;
        for (uint bt = 0u; bt < p3; bt++) {
            for (uint v = lid; v < n_vec4; v += 256u) {
                uint4 xv = srv2.Load4((bt * p4 + b0 * 32u + v * 4u) * 4u);
                uint sb = bt * 256u + v * 4u;
                s_qx_b[sb + 0u] = asfloat(xv.x);
                s_qx_b[sb + 1u] = asfloat(xv.y);
                s_qx_b[sb + 2u] = asfloat(xv.z);
                s_qx_b[sb + 3u] = asfloat(xv.w);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (row < p0) {
            for (uint bl = lane8; bl < b_tile; bl += 8u) {
                uint4 q4 = srv0.Load4(base_b + (b0 + bl) * 16u);
                float sc = read_f16(srv1, row * n_blocks + b0 + bl);
                uint xbase = bl * 32u;
                float bsum[8];
                [unroll] for (uint bi2 = 0u; bi2 < 8u; bi2++) bsum[bi2] = 0.0f;
                [unroll]
                for (uint w = 0u; w < 4u; w++) {
                    uint word = (w == 0u) ? q4.x : ((w == 1u) ? q4.y : ((w == 2u) ? q4.z : q4.w));
                    [unroll]
                    for (uint j = 0u; j < 4u; j++) {
                        uint byte_v = (word >> (j * 8u)) & 0xFFu;
                        float q0 = (float)((int)(byte_v & 0xFu) - 8);
                        float q1 = (float)((int)(byte_v >> 4u) - 8);
                        uint c0 = xbase + (w * 4u + j) * 2u;
                        for (uint bt2 = 0u; bt2 < p3; bt2++) {
                            uint sb2 = bt2 * 256u + c0;
                            bsum[bt2] += q0 * s_qx_b[sb2] + q1 * s_qx_b[sb2 + 1u];
                        }
                    }
                }
                for (uint bt3 = 0u; bt3 < p3; bt3++) {
                    acc[bt3] += bsum[bt3] * sc;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    for (uint br = 0u; br < p3; br++) {
        s_q4_red[lid] = acc[br];
        GroupMemoryBarrierWithGroupSync();
        if (lane8 < 4u) s_q4_red[lid] += s_q4_red[lid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (lane8 < 2u) s_q4_red[lid] += s_q4_red[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (lane8 == 0u && row < p0) {
            uint y_idx = br * p5 + row;
            float val = s_q4_red[lid] + s_q4_red[lid + 1u];
            if (p2 & 1u) val += rw_read_f32(uav0, y_idx);
            rw_write_f32(uav0, y_idx, val);
        }
    }
}

groupshared float s_tx_b[8 * 320];
[numthreads(256, 1, 1)]
void gemm_t158_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;
    uint lane4   = lid & 3u;
    uint row     = gid.x * 64u + r_local;
    uint ng      = p1 / 5u;

    float acc[8];
    [unroll] for (uint bi = 0u; bi < 8u; bi++) acc[bi] = 0.0f;

    for (uint tg = 0u; tg < ng; tg += 64u) {
        uint g_tile = min(64u, ng - tg);
        uint x_cnt  = g_tile * 5u;
        for (uint bt = 0u; bt < p3; bt++) {
            for (uint i = lid; i < x_cnt; i += 256u) {
                s_tx_b[bt * 320u + i] = read_f32(srv2, bt * p4 + tg * 5u + i);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (row < p0 && (lane4 * 16u) < g_tile) {
            uint4 qw = srv0.Load4(row * ng + tg + lane4 * 16u);
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                uint word = (w == 0u) ? qw.x : ((w == 1u) ? qw.y : ((w == 2u) ? qw.z : qw.w));
                [unroll]
                for (uint j = 0u; j < 4u; j++) {
                    uint g_idx = lane4 * 16u + w * 4u + j;
                    uint b = (word >> (j * 8u)) & 0xFFu;
                    uint t0u = b % 3u; uint r0 = b / 3u;
                    uint t1u = r0 % 3u; uint r1 = r0 / 3u;
                    uint t2u = r1 % 3u; uint r2 = r1 / 3u;
                    uint t3u = r2 % 3u; uint t4u = r2 / 3u;
                    float t0 = (float)((int)t0u - 1);
                    float t1 = (float)((int)t1u - 1);
                    float t2 = (float)((int)t2u - 1);
                    float t3 = (float)((int)t3u - 1);
                    float t4 = (float)((int)t4u - 1);
                    uint xb = g_idx * 5u;
                    for (uint bt2 = 0u; bt2 < p3; bt2++) {
                        uint sb = bt2 * 320u + xb;
                        acc[bt2] += t0 * s_tx_b[sb + 0u] + t1 * s_tx_b[sb + 1u]
                                  + t2 * s_tx_b[sb + 2u] + t3 * s_tx_b[sb + 3u]
                                  + t4 * s_tx_b[sb + 4u];
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float sc = (row < p0) ? read_f16(srv1, row) : 0.0f;
    for (uint br = 0u; br < p3; br++) {
        s_t158_red[lid] = acc[br];
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) s_t158_red[lid] += s_t158_red[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            uint y_idx = br * p5 + row;
            float val = (s_t158_red[lid] + s_t158_red[lid + 1u]) * sc;
            if (p2 & 1u) val += rw_read_f32(uav0, y_idx);
            rw_write_f32(uav0, y_idx, val);
        }
    }
}
