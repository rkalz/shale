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

/* 1. Token Embedding Lookup: p0=tok, p1=d_model, p2=use_indirect_tok (from srv1[0]), p3=vocab_size, p4=is_fp16 */
[numthreads(64, 1, 1)]
void embed_lookup(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < p1) {
        uint tok = (p2 != 0u) ? srv1.Load(0u) : p0;
        if (p3 > 0u && tok >= p3) tok = 0u;
        float val = (p4 != 0u) ? read_f16(srv0, tok * p1 + i) : read_f32(srv0, tok * p1 + i);
        rw_write_f32(uav0, i, val);
    }
}

float read_i8(ByteAddressBuffer buf, uint byte_idx) {
    uint word = buf.Load(byte_idx & ~3u);
    int s = (int)(word << (24u - (byte_idx & 3u) * 8u)) >> 24;
    return (float)s;
}

float4 unpack_i8_x4(uint w) {
    int iw = (int)w;
    return float4((float)((iw << 24) >> 24),
                  (float)((iw << 16) >> 24),
                  (float)((iw << 8)  >> 24),
                  (float)(iw >> 24));
}

/* 2. RMSNorm: p0=n, p1=stride_f32 (0=single, >0=batched per gid.x), f0=eps. srv0=x, srv1=w, uav0=out */
groupshared float s_rms[256];
[numthreads(256, 1, 1)]
void rmsnorm_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    uint x_off = gid.x * p1;
    float ss = 0.0f;
    if ((p0 & 3u) == 0u && (x_off & 3u) == 0u) {
        uint n4 = p0 >> 2u;
        uint off4 = x_off >> 2u;
        for (uint i4 = lid; i4 < n4; i4 += 256u) {
            float4 v = asfloat(srv0.Load4((off4 + i4) * 16u));
            ss += dot(v, v);
        }
    } else {
        for (uint i = lid; i < p0; i += 256u) {
            float v = read_f32(srv0, x_off + i);
            ss += v * v;
        }
    }
    s_rms[lid] = ss;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) s_rms[lid] += s_rms[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv = rsqrt(s_rms[0] / (float)p0 + f0);
    if ((p0 & 3u) == 0u && (x_off & 3u) == 0u) {
        uint n4 = p0 >> 2u;
        uint off4 = x_off >> 2u;
        for (uint j4 = lid; j4 < n4; j4 += 256u) {
            float4 xv = asfloat(srv0.Load4((off4 + j4) * 16u));
            float4 wv = asfloat(srv1.Load4(j4 * 16u));
            uav0.Store4((off4 + j4) * 16u, asuint(xv * inv * wv));
        }
    } else {
        for (uint i2 = lid; i2 < p0; i2 += 256u) {
            rw_write_f32(uav0, x_off + i2, read_f32(srv0, x_off + i2) * inv * read_f32(srv1, i2));
        }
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

/* 4. Q4_0 Split-SoA GEMV (32 output rows/TG, 16 row-groups x 16 lanes, 2 rows/thread, zero K-loop barriers, 2 KB LDS -> 40 waves/CU)
 *    p0=rows, p1=padded_cols, p2=flags (bit0: residual add)
 *    srv0=qs (16 bytes per 32 weights), srv1=scales (FP16 per 32-weight block), srv2=x, uav0=y */
groupshared float  s_q4_red[256];
groupshared float  s_q4_red2[256];
groupshared float4 s_q4_red4[256];
groupshared float2 s_q4_red2v[256];

float q4_word_dot(uint wd, float4 xa, float4 xb) {
    float4 w_lo = float4((float)(wd & 0xFu), (float)((wd >> 4u) & 0xFu),
                         (float)((wd >> 8u) & 0xFu), (float)((wd >> 12u) & 0xFu));
    float4 w_hi = float4((float)((wd >> 16u) & 0xFu), (float)((wd >> 20u) & 0xFu),
                         (float)((wd >> 24u) & 0xFu), (float)(wd >> 28u));
    return dot(w_lo, xa) + dot(w_hi, xb);
}

[numthreads(256, 1, 1)]
void gemv_q4_0_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid    = gtid.x;
    uint rg     = lid >> 4u;   /* 0..15 */
    uint lane16 = lid & 15u;   /* 0..15 */
    uint row0   = (gid.x * 16u + rg) * 2u;

    uint n_blocks = p1 / 32u;
    uint stride_b = n_blocks * 16u;
    uint rot      = ((n_blocks & 15u) == 0u && n_blocks >= 64u) ? ((rg & 3u) * 16u) : 0u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint bl0 = lane16; bl0 < n_blocks; bl0 += 16u) {
        uint bl = bl0 + rot;
        if (bl >= n_blocks) bl -= n_blocks;
        uint boff = bl * 16u;
        uint4 q0 = (row0 + 0u < p0) ? srv0.Load4((row0 + 0u) * stride_b + boff) : uint4(0u, 0u, 0u, 0u);
        uint4 q1 = (row0 + 1u < p0) ? srv0.Load4((row0 + 1u) * stride_b + boff) : uint4(0u, 0u, 0u, 0u);

        float b0 = 0.0f, b1 = 0.0f, sx = 0.0f;
        [unroll]
        for (uint w = 0u; w < 4u; w++) {
            float4 xa = asfloat(srv2.Load4((bl * 32u + w * 8u) * 4u));
            float4 xb = asfloat(srv2.Load4((bl * 32u + w * 8u + 4u) * 4u));
            sx += xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
            uint w0 = (w == 0u) ? q0.x : ((w == 1u) ? q0.y : ((w == 2u) ? q0.z : q0.w));
            uint w1 = (w == 0u) ? q1.x : ((w == 1u) ? q1.y : ((w == 2u) ? q1.z : q1.w));
            b0 += q4_word_dot(w0, xa, xb);
            b1 += q4_word_dot(w1, xa, xb);
        }
        float sub8 = 8.0f * sx;
        if (row0 + 0u < p0) acc0 += (b0 - sub8) * read_f16(srv1, (row0 + 0u) * n_blocks + bl);
        if (row0 + 1u < p0) acc1 += (b1 - sub8) * read_f16(srv1, (row0 + 1u) * n_blocks + bl);
    }

    /* 4-barrier float2 tree reduction across both rows (2 KB LDS -> 10 WGs / 40 waves per CU) */
    s_q4_red2v[lid] = float2(acc0, acc1);
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 8u)  s_q4_red2v[lid] += s_q4_red2v[lid + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 4u)  s_q4_red2v[lid] += s_q4_red2v[lid + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 2u)  s_q4_red2v[lid] += s_q4_red2v[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 == 0u) {
        float2 tot = s_q4_red2v[lid] + s_q4_red2v[lid + 1u];
        if (row0 + 0u < p0) {
            float v0 = tot.x;
            if (p2 & 1u) v0 += rw_read_f32(uav0, row0 + 0u);
            rw_write_f32(uav0, row0 + 0u, v0);
        }
        if (row0 + 1u < p0) {
            float v1 = tot.y;
            if (p2 & 1u) v1 += rw_read_f32(uav0, row0 + 1u);
            rw_write_f32(uav0, row0 + 1u, v1);
        }
    }
}

/* 4b. Fused Q4_0 W1+W3+Act GLU (16 rows/TG 256T 2 KB float2 LDS -> 40 waves/CU, plus Wave64 4 rows/TG 512 B LDS variant)
 *     p0=d_ff, p1=padded_cols, p2=use_silu
 *     srv0=w1.qs, srv1=w1.scales, srv2=w3.qs, srv3=w3.scales, srv4=x, uav0=hb */
[numthreads(256, 1, 1)]
void gemv_q4_0_glu_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid    = gtid.x;
    uint row    = gid.x * 16u + (lid >> 4u);
    uint lane16 = lid & 15u;

    uint n_blocks = p1 / 32u;
    uint stride_b = n_blocks * 16u;
    uint rot      = ((n_blocks & 15u) == 0u && n_blocks >= 64u) ? ((row & 3u) * 16u) : 0u;

    float ag = 0.0f, au = 0.0f;
    if (row < p0) {
        for (uint bl0 = lane16; bl0 < n_blocks; bl0 += 16u) {
            uint bl = bl0 + rot;
            if (bl >= n_blocks) bl -= n_blocks;
            uint off = row * stride_b + bl * 16u;
            uint4 qg = srv0.Load4(off);
            uint4 qu = srv2.Load4(off);

            float bg = 0.0f, bu = 0.0f, sx = 0.0f;
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                float4 xa = asfloat(srv4.Load4((bl * 32u + w * 8u) * 4u));
                float4 xb = asfloat(srv4.Load4((bl * 32u + w * 8u + 4u) * 4u));
                sx += xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
                uint wg = (w == 0u) ? qg.x : ((w == 1u) ? qg.y : ((w == 2u) ? qg.z : qg.w));
                uint wu = (w == 0u) ? qu.x : ((w == 1u) ? qu.y : ((w == 2u) ? qu.z : qu.w));
                bg += q4_word_dot(wg, xa, xb);
                bu += q4_word_dot(wu, xa, xb);
            }
            float sub8 = 8.0f * sx;
            uint si = row * n_blocks + bl;
            ag += (bg - sub8) * read_f16(srv1, si);
            au += (bu - sub8) * read_f16(srv3, si);
        }
    }

    s_q4_red2v[lid] = float2(ag, au);
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 8u)  s_q4_red2v[lid] += s_q4_red2v[lid + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 4u)  s_q4_red2v[lid] += s_q4_red2v[lid + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 2u)  s_q4_red2v[lid] += s_q4_red2v[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 == 0u && row < p0) {
        float2 tot = s_q4_red2v[lid] + s_q4_red2v[lid + 1u];
        float g = tot.x, u = tot.y;
        float a = (p2 != 0u) ? (g / (1.0f + exp(-g))) : ((g > 0.0f) ? (g * g) : 0.0f);
        rw_write_f32(uav0, row, a * u);
    }
}

groupshared float2 s_q4_glu64[64];
[numthreads(64, 1, 1)]
void gemv_q4_0_glu_w64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid    = gtid.x;
    uint row    = gid.x * 4u + (lid >> 4u);
    uint lane16 = lid & 15u;

    uint n_blocks = p1 / 32u;
    uint stride_b = n_blocks * 16u;
    uint rot      = ((n_blocks & 15u) == 0u && n_blocks >= 64u) ? ((row & 3u) * 16u) : 0u;

    float ag = 0.0f, au = 0.0f;
    if (row < p0) {
        for (uint bl0 = lane16; bl0 < n_blocks; bl0 += 16u) {
            uint bl = bl0 + rot;
            if (bl >= n_blocks) bl -= n_blocks;
            uint off = row * stride_b + bl * 16u;
            uint4 qg = srv0.Load4(off);
            uint4 qu = srv2.Load4(off);

            float bg = 0.0f, bu = 0.0f, sx = 0.0f;
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                float4 xa = asfloat(srv4.Load4((bl * 32u + w * 8u) * 4u));
                float4 xb = asfloat(srv4.Load4((bl * 32u + w * 8u + 4u) * 4u));
                sx += xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
                uint wg = (w == 0u) ? qg.x : ((w == 1u) ? qg.y : ((w == 2u) ? qg.z : qg.w));
                uint wu = (w == 0u) ? qu.x : ((w == 1u) ? qu.y : ((w == 2u) ? qu.z : qu.w));
                bg += q4_word_dot(wg, xa, xb);
                bu += q4_word_dot(wu, xa, xb);
            }
            float sub8 = 8.0f * sx;
            uint si = row * n_blocks + bl;
            ag += (bg - sub8) * read_f16(srv1, si);
            au += (bu - sub8) * read_f16(srv3, si);
        }
    }

    s_q4_glu64[lid] = float2(ag, au);
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 8u)  s_q4_glu64[lid] += s_q4_glu64[lid + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 4u)  s_q4_glu64[lid] += s_q4_glu64[lid + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 2u)  s_q4_glu64[lid] += s_q4_glu64[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 == 0u && row < p0) {
        float2 tot = s_q4_glu64[lid] + s_q4_glu64[lid + 1u];
        float g = tot.x, u = tot.y;
        float a = (p2 != 0u) ? (g / (1.0f + exp(-g))) : ((g > 0.0f) ? (g * g) : 0.0f);
        rw_write_f32(uav0, row, a * u);
    }
}

/* 4c. Wave64 4-Row Q4_0 GEMV with Row-Staggered Block Rotation (breaks 1024B DDR3/cache set aliasing) */
groupshared float s_q4_w64[64];
[numthreads(64, 1, 1)]
void gemv_q4_0_w64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid    = gtid.x;
    uint rg     = lid >> 4u;
    uint lane16 = lid & 15u;
    uint row    = gid.x * 4u + rg;

    uint n_blocks = p1 / 32u;
    uint stride_b = n_blocks * 16u;
    uint rot      = ((n_blocks & 15u) == 0u && n_blocks >= 64u) ? ((row & 3u) * 16u) : 0u;

    float acc = 0.0f;
    if (row < p0) {
        for (uint bl0 = lane16; bl0 < n_blocks; bl0 += 16u) {
            uint bl = bl0 + rot;
            if (bl >= n_blocks) bl -= n_blocks;
            uint4 q0 = srv0.Load4(row * stride_b + bl * 16u);
            float b0 = 0.0f, sx = 0.0f;
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                float4 xa = asfloat(srv2.Load4((bl * 32u + w * 8u) * 4u));
                float4 xb = asfloat(srv2.Load4((bl * 32u + w * 8u + 4u) * 4u));
                sx += xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
                uint w0 = (w == 0u) ? q0.x : ((w == 1u) ? q0.y : ((w == 2u) ? q0.z : q0.w));
                b0 += q4_word_dot(w0, xa, xb);
            }
            acc += (b0 - 8.0f * sx) * read_f16(srv1, row * n_blocks + bl);
        }
    }

    s_q4_w64[lid] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 8u) s_q4_w64[lid] += s_q4_w64[lid + 8u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 4u) s_q4_w64[lid] += s_q4_w64[lid + 4u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 < 2u) s_q4_w64[lid] += s_q4_w64[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane16 == 0u && row < p0) {
        float v = s_q4_w64[lid] + s_q4_w64[lid + 1u];
        if (p2 & 1u) v += rw_read_f32(uav0, row);
        rw_write_f32(uav0, row, v);
    }
}

/* 5. T158 Split-SoA GEMV (64 or 128 output rows/TG, 64 row-groups x 4 lanes, 64-group 320-col 9.0 KB LUT -> 3 WGs/CU, 2 barriers/tile)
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

void load_t158_tx_lut64(ByteAddressBuffer xbuf, uint tg, uint g_tile, uint lid) {
    uint x_cnt = g_tile * 5u;
    if ((x_cnt & 3u) == 0u) {
        if (lid < (x_cnt >> 2u)) {
            float4 xv = asfloat(xbuf.Load4((tg * 5u + lid * 4u) * 4u));
            uint b4 = lid * 4u;
            s_tx[b4 + 0u] = xv.x;
            s_tx[b4 + 1u] = xv.y;
            s_tx[b4 + 2u] = xv.z;
            s_tx[b4 + 3u] = xv.w;
        }
    } else {
        for (uint i = lid; i < x_cnt; i += 256u) {
            s_tx[i] = read_f32(xbuf, tg * 5u + i);
        }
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
}

float t158_lut_acc16(uint4 qw, uint g_base) {
    float sum = 0.0f;
    [unroll]
    for (uint w = 0u; w < 4u; w++) {
        uint word = (w == 0u) ? qw.x : ((w == 1u) ? qw.y : ((w == 2u) ? qw.z : qw.w));
        [unroll]
        for (uint j = 0u; j < 4u; j++) {
            uint g_idx = g_base + w * 4u + j;
            uint b = (word >> (j * 8u)) & 0xFFu;
            uint t3 = (b * 228u) >> 11u;
            uint t2 = b - t3 * 9u;
            sum += s_lut2[g_idx * 9u + t2] + s_lut3[g_idx * 27u + t3];
        }
    }
    return sum;
}

[numthreads(256, 1, 1)]
void gemv_t158_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;  /* 0..63 */
    uint lane4   = lid & 3u;   /* 0..3  */
    uint row     = gid.x * 64u + r_local;
    uint ng      = p1 / 5u;
    uint g_base  = lane4 * 16u;

    float acc = 0.0f;
    for (uint tg = 0u; tg < ng; tg += 64u) {
        uint g_tile = min(64u, ng - tg);
        load_t158_tx_lut64(srv2, tg, g_tile, lid);
        GroupMemoryBarrierWithGroupSync();

        if (row < p0) {
            if (g_base + 16u <= g_tile && (ng & 3u) == 0u) {
                uint4 qw = srv0.Load4(row * ng + tg + g_base);
                acc += t158_lut_acc16(qw, g_base);
            } else if (g_base < g_tile) {
                uint g_end = min(g_base + 16u, g_tile);
                for (uint g_idx = g_base; g_idx < g_end; g_idx++) {
                    uint b = load_u8(srv0, row * ng + tg + g_idx);
                    uint t3 = (b * 228u) >> 11u;
                    uint t2 = b - t3 * 9u;
                    acc += s_lut2[g_idx * 9u + t2] + s_lut3[g_idx * 27u + t3];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_lut3[lid] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) s_lut3[lid] += s_lut3[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane4 == 0u && row < p0) {
        float sc = read_f16(srv1, row);
        float val = (s_lut3[lid] + s_lut3[lid + 1u]) * sc;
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
    uint g_base  = lane4 * 16u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint tg = 0u; tg < ng; tg += 64u) {
        uint g_tile = min(64u, ng - tg);
        load_t158_tx_lut64(srv2, tg, g_tile, lid);
        GroupMemoryBarrierWithGroupSync();

        if (g_base + 16u <= g_tile && (ng & 3u) == 0u) {
            uint goff = tg + g_base;
            uint4 qw0 = (row0 < p0) ? srv0.Load4(row0 * ng + goff) : uint4(0u, 0u, 0u, 0u);
            uint4 qw1 = (row1 < p0) ? srv0.Load4(row1 * ng + goff) : uint4(0u, 0u, 0u, 0u);
            if (row0 < p0) acc0 += t158_lut_acc16(qw0, g_base);
            if (row1 < p0) acc1 += t158_lut_acc16(qw1, g_base);
        } else if (g_base < g_tile) {
            uint g_end = min(g_base + 16u, g_tile);
            for (uint g_idx = g_base; g_idx < g_end; g_idx++) {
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

    s_lut3[lid]        = acc0;
    s_lut3[256u + lid] = acc1;
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) {
        s_lut3[lid]        += s_lut3[lid + 2u];
        s_lut3[256u + lid] += s_lut3[256u + lid + 2u];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane4 == 0u) {
        if (row0 < p0) {
            float val = (s_lut3[lid] + s_lut3[lid + 1u]) * read_f16(srv1, row0);
            if (p2 & 1u) val += rw_read_f32(uav0, row0);
            rw_write_f32(uav0, row0, val);
        }
        if (row1 < p0) {
            float val = (s_lut3[256u + lid] + s_lut3[256u + lid + 1u]) * read_f16(srv1, row1);
            if (p2 & 1u) val += rw_read_f32(uav0, row1);
            rw_write_f32(uav0, row1, val);
        }
    }
}

[numthreads(256, 1, 1)]
void gemv_t158_direct_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;  /* 0..63 */
    uint lane4   = lid & 3u;   /* 0..3  */
    uint row0    = gid.x * 128u + r_local;
    uint row1    = row0 + 64u;
    uint ng      = p1 / 5u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint tg = 0u; tg < ng; tg += 64u) {
        uint g_tile = min(64u, ng - tg);
        uint x_cnt  = g_tile * 5u;
        for (uint i = lid; i < x_cnt; i += 256u) {
            s_tx[i] = read_f32(srv2, tg * 5u + i);
        }
        GroupMemoryBarrierWithGroupSync();

        if (lane4 * 16u + 16u <= g_tile && (ng & 3u) == 0u) {
            uint goff = tg + lane4 * 16u;
            uint4 qw0 = (row0 < p0) ? srv0.Load4(row0 * ng + goff) : uint4(0u, 0u, 0u, 0u);
            uint4 qw1 = (row1 < p0) ? srv0.Load4(row1 * ng + goff) : uint4(0u, 0u, 0u, 0u);
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                uint word0 = (w == 0u) ? qw0.x : ((w == 1u) ? qw0.y : ((w == 2u) ? qw0.z : qw0.w));
                uint word1 = (w == 0u) ? qw1.x : ((w == 1u) ? qw1.y : ((w == 2u) ? qw1.z : qw1.w));
                [unroll]
                for (uint j = 0u; j < 4u; j++) {
                    uint xb = (lane4 * 16u + w * 4u + j) * 5u;
                    float x0 = s_tx[xb + 0u], x1 = s_tx[xb + 1u], x2 = s_tx[xb + 2u], x3 = s_tx[xb + 3u], x4 = s_tx[xb + 4u];

                    uint b0 = (word0 >> (j * 8u)) & 0xFFu;
                    uint q0 = (b0 * 171u) >> 9u; float t0 = (float)((int)(b0 - q0 * 3u) - 1);
                    uint q1 = (q0 * 171u) >> 9u; float t1 = (float)((int)(q0 - q1 * 3u) - 1);
                    uint q2 = (q1 * 171u) >> 9u; float t2 = (float)((int)(q1 - q2 * 3u) - 1);
                    uint q3 = (q2 * 171u) >> 9u; float t3 = (float)((int)(q2 - q3 * 3u) - 1);
                    float t4 = (float)((int)q3 - 1);
                    acc0 += t0 * x0 + t1 * x1 + t2 * x2 + t3 * x3 + t4 * x4;

                    uint b1 = (word1 >> (j * 8u)) & 0xFFu;
                    uint r0 = (b1 * 171u) >> 9u; float s0 = (float)((int)(b1 - r0 * 3u) - 1);
                    uint r1 = (r0 * 171u) >> 9u; float s1 = (float)((int)(r0 - r1 * 3u) - 1);
                    uint r2 = (r1 * 171u) >> 9u; float s2 = (float)((int)(r1 - r2 * 3u) - 1);
                    uint r3 = (r2 * 171u) >> 9u; float s3 = (float)((int)(r2 - r3 * 3u) - 1);
                    float s4 = (float)((int)r3 - 1);
                    acc1 += s0 * x0 + s1 * x1 + s2 * x2 + s3 * x3 + s4 * x4;
                }
            }
        } else {
            uint g_start = lane4 * 16u;
            uint g_end   = min(g_start + 16u, g_tile);
            for (uint g_idx = g_start; g_idx < g_end; g_idx++) {
                uint xb = g_idx * 5u;
                float x0 = s_tx[xb + 0u], x1 = s_tx[xb + 1u], x2 = s_tx[xb + 2u], x3 = s_tx[xb + 3u], x4 = s_tx[xb + 4u];
                if (row0 < p0) {
                    uint b0 = load_u8(srv0, row0 * ng + tg + g_idx);
                    uint q0 = (b0 * 171u) >> 9u; float t0 = (float)((int)(b0 - q0 * 3u) - 1);
                    uint q1 = (q0 * 171u) >> 9u; float t1 = (float)((int)(q0 - q1 * 3u) - 1);
                    uint q2 = (q1 * 171u) >> 9u; float t2 = (float)((int)(q1 - q2 * 3u) - 1);
                    uint q3 = (q2 * 171u) >> 9u; float t3 = (float)((int)(q2 - q3 * 3u) - 1);
                    float t4 = (float)((int)q3 - 1);
                    acc0 += t0 * x0 + t1 * x1 + t2 * x2 + t3 * x3 + t4 * x4;
                }
                if (row1 < p0) {
                    uint b1 = load_u8(srv0, row1 * ng + tg + g_idx);
                    uint r0 = (b1 * 171u) >> 9u; float s0 = (float)((int)(b1 - r0 * 3u) - 1);
                    uint r1 = (r0 * 171u) >> 9u; float s1 = (float)((int)(r0 - r1 * 3u) - 1);
                    uint r2 = (r1 * 171u) >> 9u; float s2 = (float)((int)(r1 - r2 * 3u) - 1);
                    uint r3 = (r2 * 171u) >> 9u; float s3 = (float)((int)(r2 - r3 * 3u) - 1);
                    float s4 = (float)((int)r3 - 1);
                    acc1 += s0 * x0 + s1 * x1 + s2 * x2 + s3 * x3 + s4 * x4;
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

/* 5b. Fused T158 W1+W3+Act GLU (64 output rows/TG, 4 lanes/row, Load4 s_tx + 10.25 KB LDS -> 3 WGs/CU)
 *     p0=d_ff, p1=padded_cols, p2=use_silu
 *     srv0=w1.qs, srv1=w1.scales, srv2=w3.qs, srv3=w3.scales, srv4=x, uav0=hb */
[numthreads(256, 1, 1)]
void gemv_t158_glu_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;
    uint lane4   = lid & 3u;
    uint row     = gid.x * 64u + r_local;
    uint ng      = p1 / 5u;
    uint g_base  = lane4 * 16u;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint tg = 0u; tg < ng; tg += 64u) {
        uint g_tile = min(64u, ng - tg);
        load_t158_tx_lut64(srv4, tg, g_tile, lid);
        GroupMemoryBarrierWithGroupSync();

        if (row < p0 && g_base + 16u <= g_tile && (ng & 3u) == 0u) {
            uint byte_addr = row * ng + tg + g_base;
            uint4 qwg = srv0.Load4(byte_addr);
            uint4 qwu = srv2.Load4(byte_addr);
            acc_g += t158_lut_acc16(qwg, g_base);
            acc_u += t158_lut_acc16(qwu, g_base);
        } else if (row < p0 && g_base < g_tile) {
            uint g_end = min(g_base + 16u, g_tile);
            for (uint g_idx = g_base; g_idx < g_end; g_idx++) {
                uint bg = load_u8(srv0, row * ng + tg + g_idx);
                uint bu = load_u8(srv2, row * ng + tg + g_idx);
                uint t3g = (bg * 228u) >> 11u; uint t2g = bg - t3g * 9u;
                uint t3u = (bu * 228u) >> 11u; uint t2u = bu - t3u * 9u;
                acc_g += s_lut2[g_idx * 9u + t2g] + s_lut3[g_idx * 27u + t3g];
                acc_u += s_lut2[g_idx * 9u + t2u] + s_lut3[g_idx * 27u + t3u];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_lut3[lid]        = acc_g;
    s_lut3[256u + lid] = acc_u;
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) {
        s_lut3[lid]        += s_lut3[lid + 2u];
        s_lut3[256u + lid] += s_lut3[256u + lid + 2u];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane4 == 0u && row < p0) {
        float g = (s_lut3[lid]        + s_lut3[lid + 1u])        * read_f16(srv1, row);
        float u = (s_lut3[256u + lid] + s_lut3[256u + lid + 1u]) * read_f16(srv3, row);
        float a = (p2 != 0u) ? (g / (1.0f + exp(-g))) : ((g > 0.0f) ? (g * g) : 0.0f);
        rw_write_f32(uav0, row, a * u);
    }
}

/* 6. RoPE + Optional QK-Norm + Optional Value Residual + KV Cache Write
 *    p0=pos, p1=n_heads, p2=n_kv_heads, p3=head_dim, p4=kv_type (0=FP32,1=FP16), p5=arch_flags
 *    f0=asfloat(q_stride_f32), f1=asfloat(kv_stride_f32) (0 for single-token, >0 for 2D gid.y batch)
 *    srv0=rope_cos, srv1=rope_sin, srv2=k_in, srv3=v_in
 *    uav0=q (in/out), uav1=k_cache, uav2=v_cache
 */
[numthreads(64, 1, 1)]
void rope_kv_write_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint tok_y = tid.y;
    uint pos = p0 + tok_y;
    uint q_base = tok_y * asuint(f0);
    uint kv_base = tok_y * asuint(f1);
    uint hd = p3;
    uint half_hd = hd >> 1u;
    uint q_dim = p1 * hd;
    uint kv_dim = p2 * hd;

    if (i < q_dim) {
        uint h = i / hd;
        uint d = i - h * hd;
        if (d < half_hd) {
            uint i0 = q_base + h * hd + d;
            uint i1 = i0 + half_hd;
            float q0 = rw_read_f32(uav0, i0);
            float q1 = rw_read_f32(uav0, i1);
            float c = read_f32(srv0, pos * half_hd + d);
            float s = read_f32(srv1, pos * half_hd + d);
            rw_write_f32(uav0, i0, q0 * c - q1 * s);
            rw_write_f32(uav0, i1, q0 * s + q1 * c);
        }
    }

    if (i < kv_dim) {
        uint h = i / hd;
        uint d = i - h * hd;
        uint dst_off = pos * kv_dim + i;
        float k_val = read_f32(srv2, kv_base + i);
        if (d < half_hd) {
            float k0 = read_f32(srv2, kv_base + h * hd + d);
            float k1 = read_f32(srv2, kv_base + h * hd + d + half_hd);
            float c = read_f32(srv0, pos * half_hd + d);
            float s = read_f32(srv1, pos * half_hd + d);
            k_val = k0 * c - k1 * s;
            float k_hi = k0 * s + k1 * c;
            uint dst_hi = pos * kv_dim + h * hd + d + half_hd;
            if (p4 == 1u) {
                /* Wait: pairs for FP16 must not race on 32-bit word; handle pair at d%2==0 */
                if ((d & 1u) == 0u) {
                    float k0_b = read_f32(srv2, kv_base + h * hd + d + 1u);
                    float k1_b = read_f32(srv2, kv_base + h * hd + d + 1u + half_hd);
                    float c_b = read_f32(srv0, pos * half_hd + d + 1u);
                    float s_b = read_f32(srv1, pos * half_hd + d + 1u);
                    rw_write_f16_pair(uav1, dst_off >> 1u, k_val, k0_b * c_b - k1_b * s_b);
                    rw_write_f16_pair(uav1, dst_hi >> 1u, k_hi, k0_b * s_b + k1_b * c_b);
                }
            } else {
                rw_write_f32(uav1, dst_off, k_val);
                rw_write_f32(uav1, dst_hi, k_hi);
            }
        }
        float v_val = read_f32(srv3, kv_base + i);
        if (p4 == 1u) {
            if ((i & 1u) == 0u) {
                float v_b = (i + 1u < kv_dim) ? read_f32(srv3, kv_base + i + 1u) : 0.0f;
                rw_write_f16_pair(uav2, dst_off >> 1u, v_val, v_b);
            }
        } else {
            rw_write_f32(uav2, dst_off, v_val);
        }
    }
}

groupshared float s_att[64];
groupshared float s_q[256];

/* 6b. RoPE + INT8 Symmetric KV Quantized Cache Write (1 wavefront = 64 lanes per head)
 *     p0=pos, p1=n_heads, p2=n_kv_heads, p3=head_dim, p4=2, p5=kv_i8_scale_off
 *     f0=asfloat(q_stride_f32), f1=asfloat(kv_stride_f32)
 *     srv0=rope_cos, srv1=rope_sin, srv2=k_in, srv3=v_in
 *     uav0=q (in/out), uav1=k_cache+scales, uav2=v_cache+scales */
[numthreads(64, 1, 1)]
void rope_kv_write_i8_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint h = gid.x;
    uint tok_y = gid.y;
    uint pos = p0 + tok_y;
    uint q_base = tok_y * asuint(f0);
    uint kv_base = tok_y * asuint(f1);
    uint lane = gtid.x;
    if (h >= p1) return;

    uint hd = p3;
    uint half_hd = hd >> 1u;
    uint kv_dim = p2 * hd;

    for (uint d = lane; d < half_hd; d += 64u) {
        uint i0 = q_base + h * hd + d;
        uint i1 = i0 + half_hd;
        float q0 = rw_read_f32(uav0, i0);
        float q1 = rw_read_f32(uav0, i1);
        float c = read_f32(srv0, pos * half_hd + d);
        float s = read_f32(srv1, pos * half_hd + d);
        rw_write_f32(uav0, i0, q0 * c - q1 * s);
        rw_write_f32(uav0, i1, q0 * s + q1 * c);
    }

    if (h < p2) {
        for (uint dk = lane; dk < half_hd; dk += 64u) {
            float k0 = read_f32(srv2, kv_base + h * hd + dk);
            float k1 = read_f32(srv2, kv_base + h * hd + dk + half_hd);
            float c = read_f32(srv0, pos * half_hd + dk);
            float s = read_f32(srv1, pos * half_hd + dk);
            s_q[dk]           = k0 * c - k1 * s;
            s_q[dk + half_hd] = k0 * s + k1 * c;
        }
        GroupMemoryBarrierWithGroupSync();

        float kmax = 0.0f;
        for (uint d2 = lane; d2 < hd; d2 += 64u) kmax = max(kmax, abs(s_q[d2]));
        s_att[lane] = kmax;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lane < s) s_att[lane] = max(s_att[lane], s_att[lane + s]);
            GroupMemoryBarrierWithGroupSync();
        }
        float k_scale = max(s_att[0] / 127.0f, 1e-8f);
        float inv_ks = 1.0f / k_scale;
        if (lane == 0u) uav1.Store(p5 + (pos * p2 + h) * 4u, asuint(k_scale));
        uint k_byte_base = pos * kv_dim + h * hd;
        for (uint w = lane; w < (hd >> 2u); w += 64u) {
            uint b0 = (uint)(int)clamp(round(s_q[w * 4u + 0u] * inv_ks), -127.0f, 127.0f) & 0xFFu;
            uint b1 = (uint)(int)clamp(round(s_q[w * 4u + 1u] * inv_ks), -127.0f, 127.0f) & 0xFFu;
            uint b2 = (uint)(int)clamp(round(s_q[w * 4u + 2u] * inv_ks), -127.0f, 127.0f) & 0xFFu;
            uint b3 = (uint)(int)clamp(round(s_q[w * 4u + 3u] * inv_ks), -127.0f, 127.0f) & 0xFFu;
            uav1.Store(k_byte_base + w * 4u, b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
        }
        GroupMemoryBarrierWithGroupSync();

        float vmax = 0.0f;
        for (uint dv = lane; dv < hd; dv += 64u) {
            float vv = read_f32(srv3, kv_base + h * hd + dv);
            s_q[dv] = vv;
            vmax = max(vmax, abs(vv));
        }
        s_att[lane] = vmax;
        GroupMemoryBarrierWithGroupSync();
        for (uint s2 = 32u; s2 > 0u; s2 >>= 1u) {
            if (lane < s2) s_att[lane] = max(s_att[lane], s_att[lane + s2]);
            GroupMemoryBarrierWithGroupSync();
        }
        float v_scale = max(s_att[0] / 127.0f, 1e-8f);
        float inv_vs = 1.0f / v_scale;
        if (lane == 0u) uav2.Store(p5 + (pos * p2 + h) * 4u, asuint(v_scale));
        for (uint w2 = lane; w2 < (hd >> 2u); w2 += 64u) {
            uint b0 = (uint)(int)clamp(round(s_q[w2 * 4u + 0u] * inv_vs), -127.0f, 127.0f) & 0xFFu;
            uint b1 = (uint)(int)clamp(round(s_q[w2 * 4u + 1u] * inv_vs), -127.0f, 127.0f) & 0xFFu;
            uint b2 = (uint)(int)clamp(round(s_q[w2 * 4u + 2u] * inv_vs), -127.0f, 127.0f) & 0xFFu;
            uint b3 = (uint)(int)clamp(round(s_q[w2 * 4u + 3u] * inv_vs), -127.0f, 127.0f) & 0xFFu;
            uav2.Store(k_byte_base + w2 * 4u, b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
        }
    }
}

/* 7. Causal GQA Attention (1 wavefront = 64 lanes per query head, 4-token-batched float4 reduction)
 *    p0=pos, p1=n_heads, p2=n_kv_heads, p3=head_dim, p4=kv_type (0=FP32,1=FP16,2=INT8), p5=kv_i8_scale_off
 *    f0=inv_sqrt_hd, f1=asfloat((out_stride << 16) | q_stride)
 *    srv0=q, srv1=k_cache, srv2=v_cache, uav0=xb2
 */
groupshared float4 s_att4[64];

float read_kv_elem(ByteAddressBuffer buf, uint kv_type, uint idx) {
    return (kv_type == 2u) ? read_i8(buf, idx) : ((kv_type == 1u) ? read_f16(buf, idx) : read_f32(buf, idx));
}

[numthreads(64, 1, 1)]
void gqa_attn_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint h = gid.x;
    uint tok_y = gid.y;
    uint pos = p0 + tok_y;
    uint strides = asuint(f1);
    uint q_base = tok_y * (strides & 0xFFFFu);
    uint out_base = tok_y * (strides >> 16u);
    uint lane = gtid.x;
    if (h >= p1) return;

    uint hd = p3;
    uint kv_mul = p1 / p2;
    uint kv_h = h / kv_mul;
    uint kv_dim = p2 * hd;

    if (p4 == 1u && hd == 64u) {
        uint sub4 = lane >> 4u;
        uint l16  = lane & 15u;
        float4 q4 = asfloat(srv0.Load4((q_base + h * 64u + l16 * 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = 0u; t0 <= pos; t0 += 4u) {
            uint tc = t0 + sub4;
            bool valid = (tc <= pos);
            uint kv_b = (tc * kv_dim + kv_h * 64u) * 2u + l16 * 8u;
            float pd = 0.0f;
            if (valid) {
                uint2 kp = srv1.Load2(kv_b);
                float4 k4 = float4(f16tof32(kp.x & 0xFFFFu), f16tof32(kp.x >> 16u),
                                   f16tof32(kp.y & 0xFFFFu), f16tof32(kp.y >> 16u));
                pd = dot(q4, k4);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 8u) s_att[lane] += s_att[lane + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub4 * 16u] + s_att[sub4 * 16u + 1u]) * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                uint2 vp = srv2.Load2(kv_b);
                float4 v4 = float4(f16tof32(vp.x & 0xFFFFu), f16tof32(vp.x >> 16u),
                                   f16tof32(vp.y & 0xFFFFu), f16tof32(vp.y >> 16u));
                o4 = o4 * alpha + pv * v4;
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l16 == 0u) {
            s_att[sub4] = m_i;
            s_att[4u + sub4] = l_i;
        }
        s_att4[lane] = o4;
        GroupMemoryBarrierWithGroupSync();
        if (sub4 == 0u) {
            float m_g = -1e30f;
            [unroll] for (uint s0 = 0u; s0 < 4u; s0++) {
                if (s_att[4u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float l_g = 0.0f;
            float4 o_tot = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 4u; s1++) {
                float ls = s_att[4u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot += s_att4[s1 * 16u + l16] * w_s;
                }
            }
            uav0.Store4((out_base + h * 64u + l16 * 4u) * 4u, asuint(o_tot / max(l_g, 1e-12f)));
        }
        return;
    }

    if (p4 == 1u && hd == 32u) {
        uint sub8 = lane >> 3u;
        uint l8   = lane & 7u;
        float4 q4 = asfloat(srv0.Load4((q_base + h * 32u + l8 * 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = 0u; t0 <= pos; t0 += 8u) {
            uint tc = t0 + sub8;
            bool valid = (tc <= pos);
            uint kv_b = (tc * kv_dim + kv_h * 32u) * 2u + l8 * 8u;
            float pd = 0.0f;
            if (valid) {
                uint2 kp = srv1.Load2(kv_b);
                float4 k4 = float4(f16tof32(kp.x & 0xFFFFu), f16tof32(kp.x >> 16u),
                                   f16tof32(kp.y & 0xFFFFu), f16tof32(kp.y >> 16u));
                pd = dot(q4, k4);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l8 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l8 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub8 * 8u] + s_att[sub8 * 8u + 1u]) * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                uint2 vp = srv2.Load2(kv_b);
                float4 v4 = float4(f16tof32(vp.x & 0xFFFFu), f16tof32(vp.x >> 16u),
                                   f16tof32(vp.y & 0xFFFFu), f16tof32(vp.y >> 16u));
                o4 = o4 * alpha + pv * v4;
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l8 == 0u) {
            s_att[sub8] = m_i;
            s_att[8u + sub8] = l_i;
        }
        s_att4[lane] = o4;
        GroupMemoryBarrierWithGroupSync();
        if (sub8 == 0u) {
            float m_g = -1e30f;
            [unroll] for (uint s0 = 0u; s0 < 8u; s0++) {
                if (s_att[8u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float l_g = 0.0f;
            float4 o_tot = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 8u; s1++) {
                float ls = s_att[8u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot += s_att4[s1 * 8u + l8] * w_s;
                }
            }
            uav0.Store4((out_base + h * 32u + l8 * 4u) * 4u, asuint(o_tot / max(l_g, 1e-12f)));
        }
        return;
    }

    if (p4 == 1u && hd == 128u) {
        uint sub4 = lane >> 4u;
        uint l16  = lane & 15u;
        float4 q4a = asfloat(srv0.Load4((q_base + h * 128u + l16 * 8u + 0u) * 4u));
        float4 q4b = asfloat(srv0.Load4((q_base + h * 128u + l16 * 8u + 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4a = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o4b = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = 0u; t0 <= pos; t0 += 4u) {
            uint tc = t0 + sub4;
            bool valid = (tc <= pos);
            uint kv_b = (tc * kv_dim + kv_h * 128u) * 2u + l16 * 16u;
            float pd = 0.0f;
            if (valid) {
                uint4 kp = srv1.Load4(kv_b);
                float4 k4a = float4(f16tof32(kp.x & 0xFFFFu), f16tof32(kp.x >> 16u),
                                    f16tof32(kp.y & 0xFFFFu), f16tof32(kp.y >> 16u));
                float4 k4b = float4(f16tof32(kp.z & 0xFFFFu), f16tof32(kp.z >> 16u),
                                    f16tof32(kp.w & 0xFFFFu), f16tof32(kp.w >> 16u));
                pd = dot(q4a, k4a) + dot(q4b, k4b);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 8u) s_att[lane] += s_att[lane + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub4 * 16u] + s_att[sub4 * 16u + 1u]) * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                uint4 vp = srv2.Load4(kv_b);
                float4 v4a = float4(f16tof32(vp.x & 0xFFFFu), f16tof32(vp.x >> 16u),
                                    f16tof32(vp.y & 0xFFFFu), f16tof32(vp.y >> 16u));
                float4 v4b = float4(f16tof32(vp.z & 0xFFFFu), f16tof32(vp.z >> 16u),
                                    f16tof32(vp.w & 0xFFFFu), f16tof32(vp.w >> 16u));
                o4a = o4a * alpha + pv * v4a;
                o4b = o4b * alpha + pv * v4b;
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l16 == 0u) {
            s_att[sub4] = m_i;
            s_att[4u + sub4] = l_i;
        }
        s_att4[lane] = o4a;
        GroupMemoryBarrierWithGroupSync();
        float m_g = -1e30f;
        float l_g = 0.0f;
        if (sub4 == 0u) {
            [unroll] for (uint s0 = 0u; s0 < 4u; s0++) {
                if (s_att[4u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float4 o_tot_a = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 4u; s1++) {
                float ls = s_att[4u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot_a += s_att4[s1 * 16u + l16] * w_s;
                }
            }
            uav0.Store4((out_base + h * 128u + l16 * 8u + 0u) * 4u, asuint(o_tot_a / max(l_g, 1e-12f)));
        }
        GroupMemoryBarrierWithGroupSync();
        s_att4[lane] = o4b;
        GroupMemoryBarrierWithGroupSync();
        if (sub4 == 0u) {
            float4 o_tot_b = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s2 = 0u; s2 < 4u; s2++) {
                float ls = s_att[4u + s2];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s2] - m_g);
                    o_tot_b += s_att4[s2 * 16u + l16] * w_s;
                }
            }
            uav0.Store4((out_base + h * 128u + l16 * 8u + 4u) * 4u, asuint(o_tot_b / max(l_g, 1e-12f)));
        }
        return;
    }

    if (p4 == 2u && hd == 64u) {
        uint sub4 = lane >> 4u;
        uint l16  = lane & 15u;
        uint sc_base = p5 >> 2u;
        float4 q4 = asfloat(srv0.Load4((q_base + h * 64u + l16 * 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = 0u; t0 <= pos; t0 += 4u) {
            uint tc = t0 + sub4;
            bool valid = (tc <= pos);
            uint kv_b = tc * kv_dim + kv_h * 64u + l16 * 4u;
            float pd = 0.0f;
            float ks = 1.0f;
            if (valid) {
                float4 k4 = unpack_i8_x4(srv1.Load(kv_b));
                pd = dot(q4, k4);
                ks = read_f32(srv1, sc_base + tc * p2 + kv_h);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 8u) s_att[lane] += s_att[lane + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub4 * 16u] + s_att[sub4 * 16u + 1u]) * ks * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                float vs = read_f32(srv2, sc_base + tc * p2 + kv_h);
                float4 v4 = unpack_i8_x4(srv2.Load(kv_b));
                o4 = o4 * alpha + (pv * vs) * v4;
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l16 == 0u) {
            s_att[sub4] = m_i;
            s_att[4u + sub4] = l_i;
        }
        s_att4[lane] = o4;
        GroupMemoryBarrierWithGroupSync();
        if (sub4 == 0u) {
            float m_g = -1e30f;
            [unroll] for (uint s0 = 0u; s0 < 4u; s0++) {
                if (s_att[4u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float l_g = 0.0f;
            float4 o_tot = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 4u; s1++) {
                float ls = s_att[4u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot += s_att4[s1 * 16u + l16] * w_s;
                }
            }
            uav0.Store4((out_base + h * 64u + l16 * 4u) * 4u, asuint(o_tot / max(l_g, 1e-12f)));
        }
        return;
    }

    if (p4 == 2u && hd == 32u) {
        uint sub8 = lane >> 3u;
        uint l8   = lane & 7u;
        uint sc_base = p5 >> 2u;
        float4 q4 = asfloat(srv0.Load4((q_base + h * 32u + l8 * 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = 0u; t0 <= pos; t0 += 8u) {
            uint tc = t0 + sub8;
            bool valid = (tc <= pos);
            uint kv_b = tc * kv_dim + kv_h * 32u + l8 * 4u;
            float pd = 0.0f;
            float ks = 1.0f;
            if (valid) {
                float4 k4 = unpack_i8_x4(srv1.Load(kv_b));
                pd = dot(q4, k4);
                ks = read_f32(srv1, sc_base + tc * p2 + kv_h);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l8 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l8 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub8 * 8u] + s_att[sub8 * 8u + 1u]) * ks * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                float vs = read_f32(srv2, sc_base + tc * p2 + kv_h);
                float4 v4 = unpack_i8_x4(srv2.Load(kv_b));
                o4 = o4 * alpha + (pv * vs) * v4;
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l8 == 0u) {
            s_att[sub8] = m_i;
            s_att[8u + sub8] = l_i;
        }
        s_att4[lane] = o4;
        GroupMemoryBarrierWithGroupSync();
        if (sub8 == 0u) {
            float m_g = -1e30f;
            [unroll] for (uint s0 = 0u; s0 < 8u; s0++) {
                if (s_att[8u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float l_g = 0.0f;
            float4 o_tot = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 8u; s1++) {
                float ls = s_att[8u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot += s_att4[s1 * 8u + l8] * w_s;
                }
            }
            uav0.Store4((out_base + h * 32u + l8 * 4u) * 4u, asuint(o_tot / max(l_g, 1e-12f)));
        }
        return;
    }

    if (p4 == 2u && hd == 128u) {
        uint sub4 = lane >> 4u;
        uint l16  = lane & 15u;
        uint sc_base = p5 >> 2u;
        float4 q4a = asfloat(srv0.Load4((q_base + h * 128u + l16 * 8u + 0u) * 4u));
        float4 q4b = asfloat(srv0.Load4((q_base + h * 128u + l16 * 8u + 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4a = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o4b = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = 0u; t0 <= pos; t0 += 4u) {
            uint tc = t0 + sub4;
            bool valid = (tc <= pos);
            uint kv_b = tc * kv_dim + kv_h * 128u + l16 * 8u;
            float pd = 0.0f;
            float ks = 1.0f;
            if (valid) {
                uint2 kp = srv1.Load2(kv_b);
                pd = dot(q4a, unpack_i8_x4(kp.x)) + dot(q4b, unpack_i8_x4(kp.y));
                ks = read_f32(srv1, sc_base + tc * p2 + kv_h);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 8u) s_att[lane] += s_att[lane + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub4 * 16u] + s_att[sub4 * 16u + 1u]) * ks * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                float vs = read_f32(srv2, sc_base + tc * p2 + kv_h);
                uint2 vp = srv2.Load2(kv_b);
                float pvs = pv * vs;
                o4a = o4a * alpha + pvs * unpack_i8_x4(vp.x);
                o4b = o4b * alpha + pvs * unpack_i8_x4(vp.y);
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l16 == 0u) {
            s_att[sub4] = m_i;
            s_att[4u + sub4] = l_i;
        }
        s_att4[lane] = o4a;
        GroupMemoryBarrierWithGroupSync();
        float m_g = -1e30f;
        float l_g = 0.0f;
        if (sub4 == 0u) {
            [unroll] for (uint s0 = 0u; s0 < 4u; s0++) {
                if (s_att[4u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float4 o_tot_a = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 4u; s1++) {
                float ls = s_att[4u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot_a += s_att4[s1 * 16u + l16] * w_s;
                }
            }
            uav0.Store4((out_base + h * 128u + l16 * 8u + 0u) * 4u, asuint(o_tot_a / max(l_g, 1e-12f)));
        }
        GroupMemoryBarrierWithGroupSync();
        s_att4[lane] = o4b;
        GroupMemoryBarrierWithGroupSync();
        if (sub4 == 0u) {
            float4 o_tot_b = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s2 = 0u; s2 < 4u; s2++) {
                float ls = s_att[4u + s2];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s2] - m_g);
                    o_tot_b += s_att4[s2 * 16u + l16] * w_s;
                }
            }
            uav0.Store4((out_base + h * 128u + l16 * 8u + 4u) * 4u, asuint(o_tot_b / max(l_g, 1e-12f)));
        }
        return;
    }

    for (uint d = lane; d < hd; d += 64u) {
        s_q[d] = read_f32(srv0, q_base + h * hd + d);
    }
    GroupMemoryBarrierWithGroupSync();

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;

    uint t = 0u;
    for (; t + 3u <= pos; t += 4u) {
        uint k_off0 = (t + 0u) * kv_dim + kv_h * hd;
        uint k_off1 = (t + 1u) * kv_dim + kv_h * hd;
        uint k_off2 = (t + 2u) * kv_dim + kv_h * hd;
        uint k_off3 = (t + 3u) * kv_dim + kv_h * hd;
        float4 ks4 = (p4 == 2u)
            ? float4(read_f32(srv1, (p5 >> 2u) + (t + 0u) * p2 + kv_h),
                     read_f32(srv1, (p5 >> 2u) + (t + 1u) * p2 + kv_h),
                     read_f32(srv1, (p5 >> 2u) + (t + 2u) * p2 + kv_h),
                     read_f32(srv1, (p5 >> 2u) + (t + 3u) * p2 + kv_h))
            : float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 vs4 = (p4 == 2u)
            ? float4(read_f32(srv2, (p5 >> 2u) + (t + 0u) * p2 + kv_h),
                     read_f32(srv2, (p5 >> 2u) + (t + 1u) * p2 + kv_h),
                     read_f32(srv2, (p5 >> 2u) + (t + 2u) * p2 + kv_h),
                     read_f32(srv2, (p5 >> 2u) + (t + 3u) * p2 + kv_h))
            : float4(1.0f, 1.0f, 1.0f, 1.0f);

        float4 partial4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint d2 = lane; d2 < hd; d2 += 64u) {
            float qv = s_q[d2];
            partial4.x += qv * read_kv_elem(srv1, p4, k_off0 + d2);
            partial4.y += qv * read_kv_elem(srv1, p4, k_off1 + d2);
            partial4.z += qv * read_kv_elem(srv1, p4, k_off2 + d2);
            partial4.w += qv * read_kv_elem(srv1, p4, k_off3 + d2);
        }
        s_att4[lane] = partial4;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lane < s) s_att4[lane] += s_att4[lane + s];
            GroupMemoryBarrierWithGroupSync();
        }
        float4 scores = (s_att4[0] * ks4) * f0;
        float m_blk = max(max(scores.x, scores.y), max(scores.z, scores.w));
        float m_new = max(m_max, m_blk);
        float alpha = exp(m_max - m_new);
        float4 p4v = exp(scores - m_new);
        float4 pv4 = p4v * vs4;
        l_sum = l_sum * alpha + (p4v.x + p4v.y + p4v.z + p4v.w);
        if (lane < hd) {
            out0 = out0 * alpha
                 + pv4.x * read_kv_elem(srv2, p4, k_off0 + lane)
                 + pv4.y * read_kv_elem(srv2, p4, k_off1 + lane)
                 + pv4.z * read_kv_elem(srv2, p4, k_off2 + lane)
                 + pv4.w * read_kv_elem(srv2, p4, k_off3 + lane);
        }
        if (lane + 64u < hd) {
            uint d64 = lane + 64u;
            out1 = out1 * alpha
                 + pv4.x * read_kv_elem(srv2, p4, k_off0 + d64)
                 + pv4.y * read_kv_elem(srv2, p4, k_off1 + d64)
                 + pv4.z * read_kv_elem(srv2, p4, k_off2 + d64)
                 + pv4.w * read_kv_elem(srv2, p4, k_off3 + d64);
        }
        if (lane + 128u < hd) {
            uint d128 = lane + 128u;
            out2 = out2 * alpha
                 + pv4.x * read_kv_elem(srv2, p4, k_off0 + d128)
                 + pv4.y * read_kv_elem(srv2, p4, k_off1 + d128)
                 + pv4.z * read_kv_elem(srv2, p4, k_off2 + d128)
                 + pv4.w * read_kv_elem(srv2, p4, k_off3 + d128);
        }
        if (lane + 192u < hd) {
            uint d192 = lane + 192u;
            out3 = out3 * alpha
                 + pv4.x * read_kv_elem(srv2, p4, k_off0 + d192)
                 + pv4.y * read_kv_elem(srv2, p4, k_off1 + d192)
                 + pv4.z * read_kv_elem(srv2, p4, k_off2 + d192)
                 + pv4.w * read_kv_elem(srv2, p4, k_off3 + d192);
        }
        m_max = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    for (; t <= pos; t++) {
        uint k_off = t * kv_dim + kv_h * hd;
        float ks = (p4 == 2u) ? read_f32(srv1, (p5 >> 2u) + t * p2 + kv_h) : 1.0f;
        float vs = (p4 == 2u) ? read_f32(srv2, (p5 >> 2u) + t * p2 + kv_h) : 1.0f;
        float partial = 0.0f;
        for (uint d2 = lane; d2 < hd; d2 += 64u) {
            partial += s_q[d2] * read_kv_elem(srv1, p4, k_off + d2);
        }
        s_att[lane] = partial;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lane < s) s_att[lane] += s_att[lane + s];
            GroupMemoryBarrierWithGroupSync();
        }
        float score = (s_att[0] * ks) * f0;
        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float p_val = exp(score - m_new);
        float pv = p_val * vs;
        l_sum = l_sum * alpha + p_val;
        if (lane < hd)        out0 = out0 * alpha + pv * read_kv_elem(srv2, p4, k_off + lane);
        if (lane + 64u < hd)  out1 = out1 * alpha + pv * read_kv_elem(srv2, p4, k_off + lane + 64u);
        if (lane + 128u < hd) out2 = out2 * alpha + pv * read_kv_elem(srv2, p4, k_off + lane + 128u);
        if (lane + 192u < hd) out3 = out3 * alpha + pv * read_kv_elem(srv2, p4, k_off + lane + 192u);
        m_max = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    float inv_l = 1.0f / max(l_sum, 1e-12f);
    if (lane < hd)        rw_write_f32(uav0, out_base + h * hd + lane,        out0 * inv_l);
    if (lane + 64u < hd)  rw_write_f32(uav0, out_base + h * hd + lane + 64u,  out1 * inv_l);
    if (lane + 128u < hd) rw_write_f32(uav0, out_base + h * hd + lane + 128u, out2 * inv_l);
    if (lane + 192u < hd) rw_write_f32(uav0, out_base + h * hd + lane + 192u, out3 * inv_l);
}

/* 7b. Split-K FlashDecoding (p0 = pos | (num_splits << 24), gid.x = head, gid.y = split)
 *     uav0 = splitk_out [num_splits, n_heads, hd], uav1 = splitk_ml [num_splits, n_heads, 2] */
[numthreads(64, 1, 1)]
void gqa_attn_splitk_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint h = gid.x;
    uint sp = gid.y;
    uint lane = gtid.x;
    uint pos = p0 & 0xFFFFFFu;
    uint num_splits = max(1u, p0 >> 24u);
    if (h >= p1 || sp >= num_splits) return;

    uint hd = p3;
    uint kv_mul = p1 / p2;
    uint kv_h = h / kv_mul;
    uint kv_dim = p2 * hd;

    uint total_toks = pos + 1u;
    uint t_start = (total_toks * sp) / num_splits;
    uint t_end   = (total_toks * (sp + 1u)) / num_splits;

    if (p4 == 1u && hd == 64u) {
        uint sub4 = lane >> 4u;
        uint l16  = lane & 15u;
        float4 q4 = asfloat(srv0.Load4((h * 64u + l16 * 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = t_start; t0 < t_end; t0 += 4u) {
            uint tc = t0 + sub4;
            bool valid = (tc < t_end);
            uint kv_b = (tc * kv_dim + kv_h * 64u) * 2u + l16 * 8u;
            float pd = 0.0f;
            if (valid) {
                uint2 kp = srv1.Load2(kv_b);
                float4 k4 = float4(f16tof32(kp.x & 0xFFFFu), f16tof32(kp.x >> 16u),
                                   f16tof32(kp.y & 0xFFFFu), f16tof32(kp.y >> 16u));
                pd = dot(q4, k4);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 8u) s_att[lane] += s_att[lane + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub4 * 16u] + s_att[sub4 * 16u + 1u]) * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                uint2 vp = srv2.Load2(kv_b);
                float4 v4 = float4(f16tof32(vp.x & 0xFFFFu), f16tof32(vp.x >> 16u),
                                   f16tof32(vp.y & 0xFFFFu), f16tof32(vp.y >> 16u));
                o4 = o4 * alpha + pv * v4;
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l16 == 0u) {
            s_att[sub4] = m_i;
            s_att[4u + sub4] = l_i;
        }
        s_att4[lane] = o4;
        GroupMemoryBarrierWithGroupSync();
        if (sub4 == 0u) {
            float m_g = -1e30f;
            [unroll] for (uint s0 = 0u; s0 < 4u; s0++) {
                if (s_att[4u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float l_g = 0.0f;
            float4 o_tot = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 4u; s1++) {
                float ls = s_att[4u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot += s_att4[s1 * 16u + l16] * w_s;
                }
            }
            uint out_b = (sp * p1 + h) * 64u;
            uav0.Store4((out_b + l16 * 4u) * 4u, asuint(o_tot));
            if (l16 == 0u) {
                uint ml_b = (sp * p1 + h) * 2u;
                rw_write_f32(uav1, ml_b + 0u, m_g);
                rw_write_f32(uav1, ml_b + 1u, l_g);
            }
        }
        return;
    }

    if (p4 == 1u && hd == 32u) {
        uint sub8 = lane >> 3u;
        uint l8   = lane & 7u;
        float4 q4 = asfloat(srv0.Load4((h * 32u + l8 * 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = t_start; t0 < t_end; t0 += 8u) {
            uint tc = t0 + sub8;
            bool valid = (tc < t_end);
            uint kv_b = (tc * kv_dim + kv_h * 32u) * 2u + l8 * 8u;
            float pd = 0.0f;
            if (valid) {
                uint2 kp = srv1.Load2(kv_b);
                float4 k4 = float4(f16tof32(kp.x & 0xFFFFu), f16tof32(kp.x >> 16u),
                                   f16tof32(kp.y & 0xFFFFu), f16tof32(kp.y >> 16u));
                pd = dot(q4, k4);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l8 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l8 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub8 * 8u] + s_att[sub8 * 8u + 1u]) * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                uint2 vp = srv2.Load2(kv_b);
                float4 v4 = float4(f16tof32(vp.x & 0xFFFFu), f16tof32(vp.x >> 16u),
                                   f16tof32(vp.y & 0xFFFFu), f16tof32(vp.y >> 16u));
                o4 = o4 * alpha + pv * v4;
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l8 == 0u) {
            s_att[sub8] = m_i;
            s_att[8u + sub8] = l_i;
        }
        s_att4[lane] = o4;
        GroupMemoryBarrierWithGroupSync();
        if (sub8 == 0u) {
            float m_g = -1e30f;
            [unroll] for (uint s0 = 0u; s0 < 8u; s0++) {
                if (s_att[8u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float l_g = 0.0f;
            float4 o_tot = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 8u; s1++) {
                float ls = s_att[8u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot += s_att4[s1 * 8u + l8] * w_s;
                }
            }
            uint out_b = (sp * p1 + h) * 32u;
            uav0.Store4((out_b + l8 * 4u) * 4u, asuint(o_tot));
            if (l8 == 0u) {
                uint ml_b = (sp * p1 + h) * 2u;
                rw_write_f32(uav1, ml_b + 0u, m_g);
                rw_write_f32(uav1, ml_b + 1u, l_g);
            }
        }
        return;
    }

    if (p4 == 1u && hd == 128u) {
        uint sub4 = lane >> 4u;
        uint l16  = lane & 15u;
        float4 q4a = asfloat(srv0.Load4((h * 128u + l16 * 8u + 0u) * 4u));
        float4 q4b = asfloat(srv0.Load4((h * 128u + l16 * 8u + 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4a = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o4b = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = t_start; t0 < t_end; t0 += 4u) {
            uint tc = t0 + sub4;
            bool valid = (tc < t_end);
            uint kv_b = (tc * kv_dim + kv_h * 128u) * 2u + l16 * 16u;
            float pd = 0.0f;
            if (valid) {
                uint4 kp = srv1.Load4(kv_b);
                float4 k4a = float4(f16tof32(kp.x & 0xFFFFu), f16tof32(kp.x >> 16u),
                                    f16tof32(kp.y & 0xFFFFu), f16tof32(kp.y >> 16u));
                float4 k4b = float4(f16tof32(kp.z & 0xFFFFu), f16tof32(kp.z >> 16u),
                                    f16tof32(kp.w & 0xFFFFu), f16tof32(kp.w >> 16u));
                pd = dot(q4a, k4a) + dot(q4b, k4b);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 8u) s_att[lane] += s_att[lane + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub4 * 16u] + s_att[sub4 * 16u + 1u]) * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                uint4 vp = srv2.Load4(kv_b);
                float4 v4a = float4(f16tof32(vp.x & 0xFFFFu), f16tof32(vp.x >> 16u),
                                    f16tof32(vp.y & 0xFFFFu), f16tof32(vp.y >> 16u));
                float4 v4b = float4(f16tof32(vp.z & 0xFFFFu), f16tof32(vp.z >> 16u),
                                    f16tof32(vp.w & 0xFFFFu), f16tof32(vp.w >> 16u));
                o4a = o4a * alpha + pv * v4a;
                o4b = o4b * alpha + pv * v4b;
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l16 == 0u) {
            s_att[sub4] = m_i;
            s_att[4u + sub4] = l_i;
        }
        s_att4[lane] = o4a;
        GroupMemoryBarrierWithGroupSync();
        uint out_b = (sp * p1 + h) * 128u;
        float m_g = -1e30f;
        float l_g = 0.0f;
        if (sub4 == 0u) {
            [unroll] for (uint s0 = 0u; s0 < 4u; s0++) {
                if (s_att[4u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float4 o_tot_a = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 4u; s1++) {
                float ls = s_att[4u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot_a += s_att4[s1 * 16u + l16] * w_s;
                }
            }
            uav0.Store4((out_b + l16 * 8u + 0u) * 4u, asuint(o_tot_a));
            if (l16 == 0u) {
                uint ml_b = (sp * p1 + h) * 2u;
                rw_write_f32(uav1, ml_b + 0u, m_g);
                rw_write_f32(uav1, ml_b + 1u, l_g);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        s_att4[lane] = o4b;
        GroupMemoryBarrierWithGroupSync();
        if (sub4 == 0u) {
            float4 o_tot_b = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s2 = 0u; s2 < 4u; s2++) {
                float ls = s_att[4u + s2];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s2] - m_g);
                    o_tot_b += s_att4[s2 * 16u + l16] * w_s;
                }
            }
            uav0.Store4((out_b + l16 * 8u + 4u) * 4u, asuint(o_tot_b));
        }
        return;
    }

    if (p4 == 2u && hd == 64u) {
        uint sub4 = lane >> 4u;
        uint l16  = lane & 15u;
        uint sc_base = p5 >> 2u;
        float4 q4 = asfloat(srv0.Load4((h * 64u + l16 * 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = t_start; t0 < t_end; t0 += 4u) {
            uint tc = t0 + sub4;
            bool valid = (tc < t_end);
            uint kv_b = tc * kv_dim + kv_h * 64u + l16 * 4u;
            float pd = 0.0f;
            float ks = 1.0f;
            if (valid) {
                float4 k4 = unpack_i8_x4(srv1.Load(kv_b));
                pd = dot(q4, k4);
                ks = read_f32(srv1, sc_base + tc * p2 + kv_h);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 8u) s_att[lane] += s_att[lane + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub4 * 16u] + s_att[sub4 * 16u + 1u]) * ks * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                float vs = read_f32(srv2, sc_base + tc * p2 + kv_h);
                float4 v4 = unpack_i8_x4(srv2.Load(kv_b));
                o4 = o4 * alpha + (pv * vs) * v4;
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l16 == 0u) {
            s_att[sub4] = m_i;
            s_att[4u + sub4] = l_i;
        }
        s_att4[lane] = o4;
        GroupMemoryBarrierWithGroupSync();
        if (sub4 == 0u) {
            float m_g = -1e30f;
            [unroll] for (uint s0 = 0u; s0 < 4u; s0++) {
                if (s_att[4u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float l_g = 0.0f;
            float4 o_tot = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 4u; s1++) {
                float ls = s_att[4u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot += s_att4[s1 * 16u + l16] * w_s;
                }
            }
            uint out_b = (sp * p1 + h) * 64u;
            uav0.Store4((out_b + l16 * 4u) * 4u, asuint(o_tot));
            if (l16 == 0u) {
                uint ml_b = (sp * p1 + h) * 2u;
                rw_write_f32(uav1, ml_b + 0u, m_g);
                rw_write_f32(uav1, ml_b + 1u, l_g);
            }
        }
        return;
    }

    if (p4 == 2u && hd == 32u) {
        uint sub8 = lane >> 3u;
        uint l8   = lane & 7u;
        uint sc_base = p5 >> 2u;
        float4 q4 = asfloat(srv0.Load4((h * 32u + l8 * 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = t_start; t0 < t_end; t0 += 8u) {
            uint tc = t0 + sub8;
            bool valid = (tc < t_end);
            uint kv_b = tc * kv_dim + kv_h * 32u + l8 * 4u;
            float pd = 0.0f;
            float ks = 1.0f;
            if (valid) {
                float4 k4 = unpack_i8_x4(srv1.Load(kv_b));
                pd = dot(q4, k4);
                ks = read_f32(srv1, sc_base + tc * p2 + kv_h);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l8 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l8 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub8 * 8u] + s_att[sub8 * 8u + 1u]) * ks * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                float vs = read_f32(srv2, sc_base + tc * p2 + kv_h);
                float4 v4 = unpack_i8_x4(srv2.Load(kv_b));
                o4 = o4 * alpha + (pv * vs) * v4;
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l8 == 0u) {
            s_att[sub8] = m_i;
            s_att[8u + sub8] = l_i;
        }
        s_att4[lane] = o4;
        GroupMemoryBarrierWithGroupSync();
        if (sub8 == 0u) {
            float m_g = -1e30f;
            [unroll] for (uint s0 = 0u; s0 < 8u; s0++) {
                if (s_att[8u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float l_g = 0.0f;
            float4 o_tot = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 8u; s1++) {
                float ls = s_att[8u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot += s_att4[s1 * 8u + l8] * w_s;
                }
            }
            uint out_b = (sp * p1 + h) * 32u;
            uav0.Store4((out_b + l8 * 4u) * 4u, asuint(o_tot));
            if (l8 == 0u) {
                uint ml_b = (sp * p1 + h) * 2u;
                rw_write_f32(uav1, ml_b + 0u, m_g);
                rw_write_f32(uav1, ml_b + 1u, l_g);
            }
        }
        return;
    }

    if (p4 == 2u && hd == 128u) {
        uint sub4 = lane >> 4u;
        uint l16  = lane & 15u;
        uint sc_base = p5 >> 2u;
        float4 q4a = asfloat(srv0.Load4((h * 128u + l16 * 8u + 0u) * 4u));
        float4 q4b = asfloat(srv0.Load4((h * 128u + l16 * 8u + 4u) * 4u));
        float m_i = -1e30f;
        float l_i = 0.0f;
        float4 o4a = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o4b = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint t0 = t_start; t0 < t_end; t0 += 4u) {
            uint tc = t0 + sub4;
            bool valid = (tc < t_end);
            uint kv_b = tc * kv_dim + kv_h * 128u + l16 * 8u;
            float pd = 0.0f;
            float ks = 1.0f;
            if (valid) {
                uint2 kp = srv1.Load2(kv_b);
                pd = dot(q4a, unpack_i8_x4(kp.x)) + dot(q4b, unpack_i8_x4(kp.y));
                ks = read_f32(srv1, sc_base + tc * p2 + kv_h);
            }
            s_att[lane] = pd;
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 8u) s_att[lane] += s_att[lane + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 4u) s_att[lane] += s_att[lane + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (l16 < 2u) s_att[lane] += s_att[lane + 2u];
            GroupMemoryBarrierWithGroupSync();
            float score = (s_att[sub4 * 16u] + s_att[sub4 * 16u + 1u]) * ks * f0;
            GroupMemoryBarrierWithGroupSync();
            if (valid) {
                float m_new = max(m_i, score);
                float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
                float pv = exp(score - m_new);
                float vs = read_f32(srv2, sc_base + tc * p2 + kv_h);
                uint2 vp = srv2.Load2(kv_b);
                float pvs = pv * vs;
                o4a = o4a * alpha + pvs * unpack_i8_x4(vp.x);
                o4b = o4b * alpha + pvs * unpack_i8_x4(vp.y);
                l_i = l_i * alpha + pv;
                m_i = m_new;
            }
        }
        if (l16 == 0u) {
            s_att[sub4] = m_i;
            s_att[4u + sub4] = l_i;
        }
        s_att4[lane] = o4a;
        GroupMemoryBarrierWithGroupSync();
        uint out_b = (sp * p1 + h) * 128u;
        float m_g = -1e30f;
        float l_g = 0.0f;
        if (sub4 == 0u) {
            [unroll] for (uint s0 = 0u; s0 < 4u; s0++) {
                if (s_att[4u + s0] > 0.0f && s_att[s0] > m_g) m_g = s_att[s0];
            }
            float4 o_tot_a = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s1 = 0u; s1 < 4u; s1++) {
                float ls = s_att[4u + s1];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s1] - m_g);
                    l_g += ls * w_s;
                    o_tot_a += s_att4[s1 * 16u + l16] * w_s;
                }
            }
            uav0.Store4((out_b + l16 * 8u + 0u) * 4u, asuint(o_tot_a));
            if (l16 == 0u) {
                uint ml_b = (sp * p1 + h) * 2u;
                rw_write_f32(uav1, ml_b + 0u, m_g);
                rw_write_f32(uav1, ml_b + 1u, l_g);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        s_att4[lane] = o4b;
        GroupMemoryBarrierWithGroupSync();
        if (sub4 == 0u) {
            float4 o_tot_b = float4(0.0f, 0.0f, 0.0f, 0.0f);
            [unroll] for (uint s2 = 0u; s2 < 4u; s2++) {
                float ls = s_att[4u + s2];
                if (ls > 0.0f) {
                    float w_s = exp(s_att[s2] - m_g);
                    o_tot_b += s_att4[s2 * 16u + l16] * w_s;
                }
            }
            uav0.Store4((out_b + l16 * 8u + 4u) * 4u, asuint(o_tot_b));
        }
        return;
    }

    for (uint d = lane; d < hd; d += 64u) {
        s_q[d] = read_f32(srv0, h * hd + d);
    }
    GroupMemoryBarrierWithGroupSync();

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;

    uint t = t_start;
    for (; t + 3u < t_end; t += 4u) {
        uint k_off0 = (t + 0u) * kv_dim + kv_h * hd;
        uint k_off1 = (t + 1u) * kv_dim + kv_h * hd;
        uint k_off2 = (t + 2u) * kv_dim + kv_h * hd;
        uint k_off3 = (t + 3u) * kv_dim + kv_h * hd;
        float4 ks4 = (p4 == 2u)
            ? float4(read_f32(srv1, (p5 >> 2u) + (t + 0u) * p2 + kv_h),
                     read_f32(srv1, (p5 >> 2u) + (t + 1u) * p2 + kv_h),
                     read_f32(srv1, (p5 >> 2u) + (t + 2u) * p2 + kv_h),
                     read_f32(srv1, (p5 >> 2u) + (t + 3u) * p2 + kv_h))
            : float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 vs4 = (p4 == 2u)
            ? float4(read_f32(srv2, (p5 >> 2u) + (t + 0u) * p2 + kv_h),
                     read_f32(srv2, (p5 >> 2u) + (t + 1u) * p2 + kv_h),
                     read_f32(srv2, (p5 >> 2u) + (t + 2u) * p2 + kv_h),
                     read_f32(srv2, (p5 >> 2u) + (t + 3u) * p2 + kv_h))
            : float4(1.0f, 1.0f, 1.0f, 1.0f);

        float4 partial4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint d2 = lane; d2 < hd; d2 += 64u) {
            float qv = s_q[d2];
            partial4.x += qv * read_kv_elem(srv1, p4, k_off0 + d2);
            partial4.y += qv * read_kv_elem(srv1, p4, k_off1 + d2);
            partial4.z += qv * read_kv_elem(srv1, p4, k_off2 + d2);
            partial4.w += qv * read_kv_elem(srv1, p4, k_off3 + d2);
        }
        s_att4[lane] = partial4;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lane < s) s_att4[lane] += s_att4[lane + s];
            GroupMemoryBarrierWithGroupSync();
        }
        float4 scores = (s_att4[0] * ks4) * f0;
        float m_blk = max(max(scores.x, scores.y), max(scores.z, scores.w));
        float m_new = max(m_max, m_blk);
        float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
        float4 p4v = exp(scores - m_new);
        float4 pv4 = p4v * vs4;
        l_sum = l_sum * alpha + (p4v.x + p4v.y + p4v.z + p4v.w);
        if (lane < hd) {
            out0 = out0 * alpha
                 + pv4.x * read_kv_elem(srv2, p4, k_off0 + lane)
                 + pv4.y * read_kv_elem(srv2, p4, k_off1 + lane)
                 + pv4.z * read_kv_elem(srv2, p4, k_off2 + lane)
                 + pv4.w * read_kv_elem(srv2, p4, k_off3 + lane);
        }
        if (lane + 64u < hd) {
            uint d64 = lane + 64u;
            out1 = out1 * alpha
                 + pv4.x * read_kv_elem(srv2, p4, k_off0 + d64)
                 + pv4.y * read_kv_elem(srv2, p4, k_off1 + d64)
                 + pv4.z * read_kv_elem(srv2, p4, k_off2 + d64)
                 + pv4.w * read_kv_elem(srv2, p4, k_off3 + d64);
        }
        if (lane + 128u < hd) {
            uint d128 = lane + 128u;
            out2 = out2 * alpha
                 + pv4.x * read_kv_elem(srv2, p4, k_off0 + d128)
                 + pv4.y * read_kv_elem(srv2, p4, k_off1 + d128)
                 + pv4.z * read_kv_elem(srv2, p4, k_off2 + d128)
                 + pv4.w * read_kv_elem(srv2, p4, k_off3 + d128);
        }
        if (lane + 192u < hd) {
            uint d192 = lane + 192u;
            out3 = out3 * alpha
                 + pv4.x * read_kv_elem(srv2, p4, k_off0 + d192)
                 + pv4.y * read_kv_elem(srv2, p4, k_off1 + d192)
                 + pv4.z * read_kv_elem(srv2, p4, k_off2 + d192)
                 + pv4.w * read_kv_elem(srv2, p4, k_off3 + d192);
        }
        m_max = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    for (; t < t_end; t++) {
        uint k_off = t * kv_dim + kv_h * hd;
        float ks = (p4 == 2u) ? read_f32(srv1, (p5 >> 2u) + t * p2 + kv_h) : 1.0f;
        float vs = (p4 == 2u) ? read_f32(srv2, (p5 >> 2u) + t * p2 + kv_h) : 1.0f;
        float partial = 0.0f;
        for (uint d2 = lane; d2 < hd; d2 += 64u) {
            partial += s_q[d2] * read_kv_elem(srv1, p4, k_off + d2);
        }
        s_att[lane] = partial;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lane < s) s_att[lane] += s_att[lane + s];
            GroupMemoryBarrierWithGroupSync();
        }
        float score = (s_att[0] * ks) * f0;
        float m_new = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
        float p_val = exp(score - m_new);
        float pv = p_val * vs;
        l_sum = l_sum * alpha + p_val;
        if (lane < hd)        out0 = out0 * alpha + pv * read_kv_elem(srv2, p4, k_off + lane);
        if (lane + 64u < hd)  out1 = out1 * alpha + pv * read_kv_elem(srv2, p4, k_off + lane + 64u);
        if (lane + 128u < hd) out2 = out2 * alpha + pv * read_kv_elem(srv2, p4, k_off + lane + 128u);
        if (lane + 192u < hd) out3 = out3 * alpha + pv * read_kv_elem(srv2, p4, k_off + lane + 192u);
        m_max = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    uint out_base = (sp * p1 + h) * hd;
    if (lane < hd)        rw_write_f32(uav0, out_base + lane,        out0);
    if (lane + 64u < hd)  rw_write_f32(uav0, out_base + lane + 64u,  out1);
    if (lane + 128u < hd) rw_write_f32(uav0, out_base + lane + 128u, out2);
    if (lane + 192u < hd) rw_write_f32(uav0, out_base + lane + 192u, out3);
    if (lane == 0u) {
        uint ml_base = (sp * p1 + h) * 2u;
        rw_write_f32(uav1, ml_base + 0u, m_max);
        rw_write_f32(uav1, ml_base + 1u, l_sum);
    }
}

/* 7c. Split-K FlashDecoding Reduce (p0=num_splits, p1=n_heads, p2=head_dim)
 *     srv0 = splitk_out, srv1 = splitk_ml, uav0 = xb2 */
[numthreads(64, 1, 1)]
void gqa_attn_reduce_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint h = gid.x;
    uint lane = gtid.x;
    if (h >= p1) return;

    uint nsp = p0;
    uint hd = p2;
    float m_global = -1e30f;
    for (uint s0 = 0u; s0 < nsp; s0++) {
        float ms = read_f32(srv1, (s0 * p1 + h) * 2u + 0u);
        float ls = read_f32(srv1, (s0 * p1 + h) * 2u + 1u);
        if (ls > 0.0f && ms > m_global) m_global = ms;
    }

    float l_global = 0.0f;
    for (uint s1 = 0u; s1 < nsp; s1++) {
        float ms = read_f32(srv1, (s1 * p1 + h) * 2u + 0u);
        float ls = read_f32(srv1, (s1 * p1 + h) * 2u + 1u);
        if (ls > 0.0f) l_global += ls * exp(ms - m_global);
    }
    float inv_l = 1.0f / max(l_global, 1e-12f);

    for (uint d = lane; d < hd; d += 64u) {
        float acc = 0.0f;
        for (uint s2 = 0u; s2 < nsp; s2++) {
            float ms = read_f32(srv1, (s2 * p1 + h) * 2u + 0u);
            float ls = read_f32(srv1, (s2 * p1 + h) * 2u + 1u);
            if (ls > 0.0f) {
                acc += read_f32(srv0, (s2 * p1 + h) * hd + d) * exp(ms - m_global);
            }
        }
        rw_write_f32(uav0, h * hd + d, acc * inv_l);
    }
}

/* 8. FFN Activation: p0=d_ff, p1=use_silu, p2=stride_f32 (0=single, >0=batched per gid.y). uav0=gate (hb), srv0=up (hb2) */
[numthreads(64, 1, 1)]
void ffn_act_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint i = gid.x * 64u + gtid.x;
    if (i >= p0) return;
    uint idx = gid.y * p2 + i;
    float g = rw_read_f32(uav0, idx);
    float u = read_f32(srv0, idx);
    float a = (p1 != 0u) ? (g / (1.0f + exp(-g))) : ((g > 0.0f) ? (g * g) : 0.0f);
    rw_write_f32(uav0, idx, a * u);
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

/* 10. Argmax: p0=vocab_size, p1=row_stride (0 for single-token, plogits_stride for batched). srv0=logits, uav0=out_tok */
groupshared float s_am_v[256];
groupshared uint  s_am_i[256];
[numthreads(256, 1, 1)]
void argmax_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    uint base = (p1 > 0u) ? (gid.x * p1) : 0u;
    float bv = -1e30f;
    uint  bi = 0u;
    if ((p0 & 3u) == 0u && (base & 3u) == 0u) {
        uint n4 = p0 >> 2u;
        for (uint i4 = lid; i4 < n4; i4 += 256u) {
            uint idx0 = i4 * 4u;
            float4 v4 = asfloat(srv0.Load4((base + idx0) * 4u));
            if (v4.x > bv) { bv = v4.x; bi = idx0 + 0u; }
            if (v4.y > bv) { bv = v4.y; bi = idx0 + 1u; }
            if (v4.z > bv) { bv = v4.z; bi = idx0 + 2u; }
            if (v4.w > bv) { bv = v4.w; bi = idx0 + 3u; }
        }
    } else {
        for (uint i = lid; i < p0; i += 256u) {
            float v = read_f32(srv0, base + i);
            if (v > bv) { bv = v; bi = i; }
        }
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
        if (p1 > 0u) {
            uav0.Store(gid.x * 4u, s_am_i[0]);
        } else {
            uav0.Store(0u, s_am_i[0]);
            uav0.Store(4u, asuint(s_am_v[0]));
        }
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
        GroupMemoryBarrierWithGroupSync();
    }
}

groupshared float4 s_qx_b4[16 * 32];
groupshared float  s_qx_sub4[16][4];
#pragma warning(disable : 4714)
[numthreads(256, 1, 1)]
void gemm_q4_0_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;
    uint lane4   = lid & 3u;
    uint row     = gid.x * 64u + r_local;

    uint n_blocks = p1 / 32u;
    uint base_b   = row * (n_blocks * 16u);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
    bool b4  = (p3 > 4u);
    bool b8  = (p3 > 8u);
    bool b12 = (p3 > 12u);

    for (uint b0 = 0u; b0 < n_blocks; b0 += 4u) {
        uint b_tile = min(4u, n_blocks - b0);
        if (b_tile == 4u) {
            for (uint iv = lid; iv < (p3 << 5u); iv += 256u) {
                uint bt = iv >> 5u;
                uint v  = iv & 31u;
                s_qx_b4[iv] = asfloat(srv2.Load4((bt * p4 + b0 * 32u + v * 4u) * 4u));
            }
        } else {
            uint n_vec4 = b_tile * 8u;
            for (uint bt = 0u; bt < p3; bt++) {
                if (lid < n_vec4) {
                    s_qx_b4[bt * 32u + lid] = asfloat(srv2.Load4((bt * p4 + b0 * 32u + lid * 4u) * 4u));
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lid < 64u) {
            uint bt_s = lid >> 2u;
            uint bl_s = lid & 3u;
            if (bt_s < p3 && bl_s < b_tile) {
                uint xb4 = bt_s * 32u + bl_s * 8u;
                float4 sx4 = s_qx_b4[xb4 + 0u] + s_qx_b4[xb4 + 1u] + s_qx_b4[xb4 + 2u] + s_qx_b4[xb4 + 3u]
                           + s_qx_b4[xb4 + 4u] + s_qx_b4[xb4 + 5u] + s_qx_b4[xb4 + 6u] + s_qx_b4[xb4 + 7u];
                s_qx_sub4[bt_s][bl_s] = 8.0f * (sx4.x + sx4.y + sx4.z + sx4.w);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (row < p0 && lane4 < b_tile) {
            uint4 q4 = srv0.Load4(base_b + (b0 + lane4) * 16u);
            float sc = read_f16(srv1, row * n_blocks + b0 + lane4);
            uint xbase4 = lane4 * 8u;

            float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                uint word = (w == 0u) ? q4.x : ((w == 1u) ? q4.y : ((w == 2u) ? q4.z : q4.w));
                k0 += q4_word_dot(word, s_qx_b4[0u * 32u + xbase4 + w * 2u], s_qx_b4[0u * 32u + xbase4 + w * 2u + 1u]);
                if (p3 > 1u) k1 += q4_word_dot(word, s_qx_b4[1u * 32u + xbase4 + w * 2u], s_qx_b4[1u * 32u + xbase4 + w * 2u + 1u]);
                if (p3 > 2u) k2 += q4_word_dot(word, s_qx_b4[2u * 32u + xbase4 + w * 2u], s_qx_b4[2u * 32u + xbase4 + w * 2u + 1u]);
                if (p3 > 3u) k3 += q4_word_dot(word, s_qx_b4[3u * 32u + xbase4 + w * 2u], s_qx_b4[3u * 32u + xbase4 + w * 2u + 1u]);
            }
            a0 += (k0 - s_qx_sub4[0][lane4]) * sc;
            if (p3 > 1u) a1 += (k1 - s_qx_sub4[1][lane4]) * sc;
            if (p3 > 2u) a2 += (k2 - s_qx_sub4[2][lane4]) * sc;
            if (p3 > 3u) a3 += (k3 - s_qx_sub4[3][lane4]) * sc;

            if (b4) {
                k0 = 0.0f; k1 = 0.0f; k2 = 0.0f; k3 = 0.0f;
                [unroll]
                for (uint w1 = 0u; w1 < 4u; w1++) {
                    uint word = (w1 == 0u) ? q4.x : ((w1 == 1u) ? q4.y : ((w1 == 2u) ? q4.z : q4.w));
                    k0 += q4_word_dot(word, s_qx_b4[4u * 32u + xbase4 + w1 * 2u], s_qx_b4[4u * 32u + xbase4 + w1 * 2u + 1u]);
                    if (p3 > 5u) k1 += q4_word_dot(word, s_qx_b4[5u * 32u + xbase4 + w1 * 2u], s_qx_b4[5u * 32u + xbase4 + w1 * 2u + 1u]);
                    if (p3 > 6u) k2 += q4_word_dot(word, s_qx_b4[6u * 32u + xbase4 + w1 * 2u], s_qx_b4[6u * 32u + xbase4 + w1 * 2u + 1u]);
                    if (p3 > 7u) k3 += q4_word_dot(word, s_qx_b4[7u * 32u + xbase4 + w1 * 2u], s_qx_b4[7u * 32u + xbase4 + w1 * 2u + 1u]);
                }
                a4 += (k0 - s_qx_sub4[4][lane4]) * sc;
                if (p3 > 5u) a5 += (k1 - s_qx_sub4[5][lane4]) * sc;
                if (p3 > 6u) a6 += (k2 - s_qx_sub4[6][lane4]) * sc;
                if (p3 > 7u) a7 += (k3 - s_qx_sub4[7][lane4]) * sc;
            }

            if (b8) {
                k0 = 0.0f; k1 = 0.0f; k2 = 0.0f; k3 = 0.0f;
                [unroll]
                for (uint w2 = 0u; w2 < 4u; w2++) {
                    uint word = (w2 == 0u) ? q4.x : ((w2 == 1u) ? q4.y : ((w2 == 2u) ? q4.z : q4.w));
                    k0 += q4_word_dot(word, s_qx_b4[8u * 32u + xbase4 + w2 * 2u], s_qx_b4[8u * 32u + xbase4 + w2 * 2u + 1u]);
                    if (p3 > 9u)  k1 += q4_word_dot(word, s_qx_b4[9u * 32u  + xbase4 + w2 * 2u], s_qx_b4[9u * 32u  + xbase4 + w2 * 2u + 1u]);
                    if (p3 > 10u) k2 += q4_word_dot(word, s_qx_b4[10u * 32u + xbase4 + w2 * 2u], s_qx_b4[10u * 32u + xbase4 + w2 * 2u + 1u]);
                    if (p3 > 11u) k3 += q4_word_dot(word, s_qx_b4[11u * 32u + xbase4 + w2 * 2u], s_qx_b4[11u * 32u + xbase4 + w2 * 2u + 1u]);
                }
                a8 += (k0 - s_qx_sub4[8][lane4]) * sc;
                if (p3 > 9u)  a9  += (k1 - s_qx_sub4[9][lane4]) * sc;
                if (p3 > 10u) a10 += (k2 - s_qx_sub4[10][lane4]) * sc;
                if (p3 > 11u) a11 += (k3 - s_qx_sub4[11][lane4]) * sc;
            }

            if (b12) {
                k0 = 0.0f; k1 = 0.0f; k2 = 0.0f; k3 = 0.0f;
                [unroll]
                for (uint w3 = 0u; w3 < 4u; w3++) {
                    uint word = (w3 == 0u) ? q4.x : ((w3 == 1u) ? q4.y : ((w3 == 2u) ? q4.z : q4.w));
                    k0 += q4_word_dot(word, s_qx_b4[12u * 32u + xbase4 + w3 * 2u], s_qx_b4[12u * 32u + xbase4 + w3 * 2u + 1u]);
                    if (p3 > 13u) k1 += q4_word_dot(word, s_qx_b4[13u * 32u + xbase4 + w3 * 2u], s_qx_b4[13u * 32u + xbase4 + w3 * 2u + 1u]);
                    if (p3 > 14u) k2 += q4_word_dot(word, s_qx_b4[14u * 32u + xbase4 + w3 * 2u], s_qx_b4[14u * 32u + xbase4 + w3 * 2u + 1u]);
                    if (p3 > 15u) k3 += q4_word_dot(word, s_qx_b4[15u * 32u + xbase4 + w3 * 2u], s_qx_b4[15u * 32u + xbase4 + w3 * 2u + 1u]);
                }
                a12 += (k0 - s_qx_sub4[12][lane4]) * sc;
                if (p3 > 13u) a13 += (k1 - s_qx_sub4[13][lane4]) * sc;
                if (p3 > 14u) a14 += (k2 - s_qx_sub4[14][lane4]) * sc;
                if (p3 > 15u) a15 += (k3 - s_qx_sub4[15][lane4]) * sc;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_q4_red4[lid] = float4(a0, a1, a2, a3);
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane4 == 0u && row < p0) {
        float4 tot = s_q4_red4[lid] + s_q4_red4[lid + 1u];
        float v0 = tot.x; if (p2 & 1u) v0 += rw_read_f32(uav0, 0u * p5 + row); rw_write_f32(uav0, 0u * p5 + row, v0);
        if (p3 > 1u) { float v1 = tot.y; if (p2 & 1u) v1 += rw_read_f32(uav0, 1u * p5 + row); rw_write_f32(uav0, 1u * p5 + row, v1); }
        if (p3 > 2u) { float v2 = tot.z; if (p2 & 1u) v2 += rw_read_f32(uav0, 2u * p5 + row); rw_write_f32(uav0, 2u * p5 + row, v2); }
        if (p3 > 3u) { float v3 = tot.w; if (p2 & 1u) v3 += rw_read_f32(uav0, 3u * p5 + row); rw_write_f32(uav0, 3u * p5 + row, v3); }
    }
    if (b4) {
        GroupMemoryBarrierWithGroupSync();
        s_q4_red4[lid] = float4(a4, a5, a6, a7);
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float4 tot2 = s_q4_red4[lid] + s_q4_red4[lid + 1u];
            float v4 = tot2.x; if (p2 & 1u) v4 += rw_read_f32(uav0, 4u * p5 + row); rw_write_f32(uav0, 4u * p5 + row, v4);
            if (p3 > 5u) { float v5 = tot2.y; if (p2 & 1u) v5 += rw_read_f32(uav0, 5u * p5 + row); rw_write_f32(uav0, 5u * p5 + row, v5); }
            if (p3 > 6u) { float v6 = tot2.z; if (p2 & 1u) v6 += rw_read_f32(uav0, 6u * p5 + row); rw_write_f32(uav0, 6u * p5 + row, v6); }
            if (p3 > 7u) { float v7 = tot2.w; if (p2 & 1u) v7 += rw_read_f32(uav0, 7u * p5 + row); rw_write_f32(uav0, 7u * p5 + row, v7); }
        }
    }
    if (b8) {
        GroupMemoryBarrierWithGroupSync();
        s_q4_red4[lid] = float4(a8, a9, a10, a11);
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float4 tot3 = s_q4_red4[lid] + s_q4_red4[lid + 1u];
            float v8 = tot3.x; if (p2 & 1u) v8 += rw_read_f32(uav0, 8u * p5 + row); rw_write_f32(uav0, 8u * p5 + row, v8);
            if (p3 > 9u)  { float v9  = tot3.y; if (p2 & 1u) v9  += rw_read_f32(uav0, 9u  * p5 + row); rw_write_f32(uav0, 9u  * p5 + row, v9); }
            if (p3 > 10u) { float v10 = tot3.z; if (p2 & 1u) v10 += rw_read_f32(uav0, 10u * p5 + row); rw_write_f32(uav0, 10u * p5 + row, v10); }
            if (p3 > 11u) { float v11 = tot3.w; if (p2 & 1u) v11 += rw_read_f32(uav0, 11u * p5 + row); rw_write_f32(uav0, 11u * p5 + row, v11); }
        }
    }
    if (b12) {
        GroupMemoryBarrierWithGroupSync();
        s_q4_red4[lid] = float4(a12, a13, a14, a15);
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float4 tot4 = s_q4_red4[lid] + s_q4_red4[lid + 1u];
            float v12 = tot4.x; if (p2 & 1u) v12 += rw_read_f32(uav0, 12u * p5 + row); rw_write_f32(uav0, 12u * p5 + row, v12);
            if (p3 > 13u) { float v13 = tot4.y; if (p2 & 1u) v13 += rw_read_f32(uav0, 13u * p5 + row); rw_write_f32(uav0, 13u * p5 + row, v13); }
            if (p3 > 14u) { float v14 = tot4.z; if (p2 & 1u) v14 += rw_read_f32(uav0, 14u * p5 + row); rw_write_f32(uav0, 14u * p5 + row, v14); }
            if (p3 > 15u) { float v15 = tot4.w; if (p2 & 1u) v15 += rw_read_f32(uav0, 15u * p5 + row); rw_write_f32(uav0, 15u * p5 + row, v15); }
        }
    }
}

/* Fused Batched Q4_0 W1+W3+Act GLU (64 rows/WG x 4 lanes, batch=1..16)
 * p0=d_ff, p1=padded_cols, p2=use_silu, p3=batch, p4=x_stride_f32, p5=y_stride_f32
 * srv0=w1.qs, srv1=w1.scales, srv2=w3.qs, srv3=w3.scales, srv4=x, uav0=y */
#pragma warning(disable : 4714)
[numthreads(256, 1, 1)]
void gemm_q4_0_glu_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;
    uint lane4   = lid & 3u;
    uint row     = gid.x * 64u + r_local;

    uint n_blocks = p1 / 32u;
    uint base_b   = row * (n_blocks * 16u);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float g8 = 0.0f, g9 = 0.0f, g10 = 0.0f, g11 = 0.0f;
    float g12 = 0.0f, g13 = 0.0f, g14 = 0.0f, g15 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    float u8 = 0.0f, u9 = 0.0f, u10 = 0.0f, u11 = 0.0f;
    float u12 = 0.0f, u13 = 0.0f, u14 = 0.0f, u15 = 0.0f;
    bool b4  = (p3 > 4u);
    bool b8  = (p3 > 8u);
    bool b12 = (p3 > 12u);

    for (uint b0 = 0u; b0 < n_blocks; b0 += 4u) {
        uint b_tile = min(4u, n_blocks - b0);
        if (b_tile == 4u) {
            for (uint iv = lid; iv < (p3 << 5u); iv += 256u) {
                uint bt = iv >> 5u;
                uint v  = iv & 31u;
                s_qx_b4[iv] = asfloat(srv4.Load4((bt * p4 + b0 * 32u + v * 4u) * 4u));
            }
        } else {
            uint n_vec4 = b_tile * 8u;
            for (uint bt = 0u; bt < p3; bt++) {
                if (lid < n_vec4) {
                    s_qx_b4[bt * 32u + lid] = asfloat(srv4.Load4((bt * p4 + b0 * 32u + lid * 4u) * 4u));
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lid < 64u) {
            uint bt_s = lid >> 2u;
            uint bl_s = lid & 3u;
            if (bt_s < p3 && bl_s < b_tile) {
                uint xb4 = bt_s * 32u + bl_s * 8u;
                float4 sx4 = s_qx_b4[xb4 + 0u] + s_qx_b4[xb4 + 1u] + s_qx_b4[xb4 + 2u] + s_qx_b4[xb4 + 3u]
                           + s_qx_b4[xb4 + 4u] + s_qx_b4[xb4 + 5u] + s_qx_b4[xb4 + 6u] + s_qx_b4[xb4 + 7u];
                s_qx_sub4[bt_s][bl_s] = 8.0f * (sx4.x + sx4.y + sx4.z + sx4.w);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (row < p0 && lane4 < b_tile) {
            uint off = base_b + (b0 + lane4) * 16u;
            uint4 qg = srv0.Load4(off);
            uint4 qu = srv2.Load4(off);
            float sg = read_f16(srv1, row * n_blocks + b0 + lane4);
            float su = read_f16(srv3, row * n_blocks + b0 + lane4);
            uint xbase4 = lane4 * 8u;

            float kg0 = 0.0f, kg1 = 0.0f, kg2 = 0.0f, kg3 = 0.0f;
            float ku0 = 0.0f, ku1 = 0.0f, ku2 = 0.0f, ku3 = 0.0f;
            [unroll]
            for (uint w = 0u; w < 4u; w++) {
                uint wg = (w == 0u) ? qg.x : ((w == 1u) ? qg.y : ((w == 2u) ? qg.z : qg.w));
                uint wu = (w == 0u) ? qu.x : ((w == 1u) ? qu.y : ((w == 2u) ? qu.z : qu.w));
                float4 xa = s_qx_b4[0u * 32u + xbase4 + w * 2u];
                float4 xb = s_qx_b4[0u * 32u + xbase4 + w * 2u + 1u];
                kg0 += q4_word_dot(wg, xa, xb); ku0 += q4_word_dot(wu, xa, xb);
                if (p3 > 1u) {
                    float4 x1a = s_qx_b4[1u * 32u + xbase4 + w * 2u];
                    float4 x1b = s_qx_b4[1u * 32u + xbase4 + w * 2u + 1u];
                    kg1 += q4_word_dot(wg, x1a, x1b); ku1 += q4_word_dot(wu, x1a, x1b);
                }
                if (p3 > 2u) {
                    float4 x2a = s_qx_b4[2u * 32u + xbase4 + w * 2u];
                    float4 x2b = s_qx_b4[2u * 32u + xbase4 + w * 2u + 1u];
                    kg2 += q4_word_dot(wg, x2a, x2b); ku2 += q4_word_dot(wu, x2a, x2b);
                }
                if (p3 > 3u) {
                    float4 x3a = s_qx_b4[3u * 32u + xbase4 + w * 2u];
                    float4 x3b = s_qx_b4[3u * 32u + xbase4 + w * 2u + 1u];
                    kg3 += q4_word_dot(wg, x3a, x3b); ku3 += q4_word_dot(wu, x3a, x3b);
                }
            }
            g0 += (kg0 - s_qx_sub4[0][lane4]) * sg; u0 += (ku0 - s_qx_sub4[0][lane4]) * su;
            if (p3 > 1u) { g1 += (kg1 - s_qx_sub4[1][lane4]) * sg; u1 += (ku1 - s_qx_sub4[1][lane4]) * su; }
            if (p3 > 2u) { g2 += (kg2 - s_qx_sub4[2][lane4]) * sg; u2 += (ku2 - s_qx_sub4[2][lane4]) * su; }
            if (p3 > 3u) { g3 += (kg3 - s_qx_sub4[3][lane4]) * sg; u3 += (ku3 - s_qx_sub4[3][lane4]) * su; }

            if (b4) {
                kg0 = 0.0f; kg1 = 0.0f; kg2 = 0.0f; kg3 = 0.0f;
                ku0 = 0.0f; ku1 = 0.0f; ku2 = 0.0f; ku3 = 0.0f;
                [unroll]
                for (uint w1 = 0u; w1 < 4u; w1++) {
                    uint wg = (w1 == 0u) ? qg.x : ((w1 == 1u) ? qg.y : ((w1 == 2u) ? qg.z : qg.w));
                    uint wu = (w1 == 0u) ? qu.x : ((w1 == 1u) ? qu.y : ((w1 == 2u) ? qu.z : qu.w));
                    float4 x4a = s_qx_b4[4u * 32u + xbase4 + w1 * 2u];
                    float4 x4b = s_qx_b4[4u * 32u + xbase4 + w1 * 2u + 1u];
                    kg0 += q4_word_dot(wg, x4a, x4b); ku0 += q4_word_dot(wu, x4a, x4b);
                    if (p3 > 5u) {
                        float4 x5a = s_qx_b4[5u * 32u + xbase4 + w1 * 2u];
                        float4 x5b = s_qx_b4[5u * 32u + xbase4 + w1 * 2u + 1u];
                        kg1 += q4_word_dot(wg, x5a, x5b); ku1 += q4_word_dot(wu, x5a, x5b);
                    }
                    if (p3 > 6u) {
                        float4 x6a = s_qx_b4[6u * 32u + xbase4 + w1 * 2u];
                        float4 x6b = s_qx_b4[6u * 32u + xbase4 + w1 * 2u + 1u];
                        kg2 += q4_word_dot(wg, x6a, x6b); ku2 += q4_word_dot(wu, x6a, x6b);
                    }
                    if (p3 > 7u) {
                        float4 x7a = s_qx_b4[7u * 32u + xbase4 + w1 * 2u];
                        float4 x7b = s_qx_b4[7u * 32u + xbase4 + w1 * 2u + 1u];
                        kg3 += q4_word_dot(wg, x7a, x7b); ku3 += q4_word_dot(wu, x7a, x7b);
                    }
                }
                g4 += (kg0 - s_qx_sub4[4][lane4]) * sg; u4 += (ku0 - s_qx_sub4[4][lane4]) * su;
                if (p3 > 5u) { g5 += (kg1 - s_qx_sub4[5][lane4]) * sg; u5 += (ku1 - s_qx_sub4[5][lane4]) * su; }
                if (p3 > 6u) { g6 += (kg2 - s_qx_sub4[6][lane4]) * sg; u6 += (ku2 - s_qx_sub4[6][lane4]) * su; }
                if (p3 > 7u) { g7 += (kg3 - s_qx_sub4[7][lane4]) * sg; u7 += (ku3 - s_qx_sub4[7][lane4]) * su; }
            }

            if (b8) {
                kg0 = 0.0f; kg1 = 0.0f; kg2 = 0.0f; kg3 = 0.0f;
                ku0 = 0.0f; ku1 = 0.0f; ku2 = 0.0f; ku3 = 0.0f;
                [unroll]
                for (uint w2 = 0u; w2 < 4u; w2++) {
                    uint wg = (w2 == 0u) ? qg.x : ((w2 == 1u) ? qg.y : ((w2 == 2u) ? qg.z : qg.w));
                    uint wu = (w2 == 0u) ? qu.x : ((w2 == 1u) ? qu.y : ((w2 == 2u) ? qu.z : qu.w));
                    float4 x8a = s_qx_b4[8u * 32u + xbase4 + w2 * 2u];
                    float4 x8b = s_qx_b4[8u * 32u + xbase4 + w2 * 2u + 1u];
                    kg0 += q4_word_dot(wg, x8a, x8b); ku0 += q4_word_dot(wu, x8a, x8b);
                    if (p3 > 9u) {
                        float4 x9a = s_qx_b4[9u * 32u + xbase4 + w2 * 2u];
                        float4 x9b = s_qx_b4[9u * 32u + xbase4 + w2 * 2u + 1u];
                        kg1 += q4_word_dot(wg, x9a, x9b); ku1 += q4_word_dot(wu, x9a, x9b);
                    }
                    if (p3 > 10u) {
                        float4 x10a = s_qx_b4[10u * 32u + xbase4 + w2 * 2u];
                        float4 x10b = s_qx_b4[10u * 32u + xbase4 + w2 * 2u + 1u];
                        kg2 += q4_word_dot(wg, x10a, x10b); ku2 += q4_word_dot(wu, x10a, x10b);
                    }
                    if (p3 > 11u) {
                        float4 x11a = s_qx_b4[11u * 32u + xbase4 + w2 * 2u];
                        float4 x11b = s_qx_b4[11u * 32u + xbase4 + w2 * 2u + 1u];
                        kg3 += q4_word_dot(wg, x11a, x11b); ku3 += q4_word_dot(wu, x11a, x11b);
                    }
                }
                g8 += (kg0 - s_qx_sub4[8][lane4]) * sg; u8 += (ku0 - s_qx_sub4[8][lane4]) * su;
                if (p3 > 9u)  { g9  += (kg1 - s_qx_sub4[9][lane4]) * sg;  u9  += (ku1 - s_qx_sub4[9][lane4]) * su; }
                if (p3 > 10u) { g10 += (kg2 - s_qx_sub4[10][lane4]) * sg; u10 += (ku2 - s_qx_sub4[10][lane4]) * su; }
                if (p3 > 11u) { g11 += (kg3 - s_qx_sub4[11][lane4]) * sg; u11 += (ku3 - s_qx_sub4[11][lane4]) * su; }
            }

            if (b12) {
                kg0 = 0.0f; kg1 = 0.0f; kg2 = 0.0f; kg3 = 0.0f;
                ku0 = 0.0f; ku1 = 0.0f; ku2 = 0.0f; ku3 = 0.0f;
                [unroll]
                for (uint w3 = 0u; w3 < 4u; w3++) {
                    uint wg = (w3 == 0u) ? qg.x : ((w3 == 1u) ? qg.y : ((w3 == 2u) ? qg.z : qg.w));
                    uint wu = (w3 == 0u) ? qu.x : ((w3 == 1u) ? qu.y : ((w3 == 2u) ? qu.z : qu.w));
                    float4 x12a = s_qx_b4[12u * 32u + xbase4 + w3 * 2u];
                    float4 x12b = s_qx_b4[12u * 32u + xbase4 + w3 * 2u + 1u];
                    kg0 += q4_word_dot(wg, x12a, x12b); ku0 += q4_word_dot(wu, x12a, x12b);
                    if (p3 > 13u) {
                        float4 x13a = s_qx_b4[13u * 32u + xbase4 + w3 * 2u];
                        float4 x13b = s_qx_b4[13u * 32u + xbase4 + w3 * 2u + 1u];
                        kg1 += q4_word_dot(wg, x13a, x13b); ku1 += q4_word_dot(wu, x13a, x13b);
                    }
                    if (p3 > 14u) {
                        float4 x14a = s_qx_b4[14u * 32u + xbase4 + w3 * 2u];
                        float4 x14b = s_qx_b4[14u * 32u + xbase4 + w3 * 2u + 1u];
                        kg2 += q4_word_dot(wg, x14a, x14b); ku2 += q4_word_dot(wu, x14a, x14b);
                    }
                    if (p3 > 15u) {
                        float4 x15a = s_qx_b4[15u * 32u + xbase4 + w3 * 2u];
                        float4 x15b = s_qx_b4[15u * 32u + xbase4 + w3 * 2u + 1u];
                        kg3 += q4_word_dot(wg, x15a, x15b); ku3 += q4_word_dot(wu, x15a, x15b);
                    }
                }
                g12 += (kg0 - s_qx_sub4[12][lane4]) * sg; u12 += (ku0 - s_qx_sub4[12][lane4]) * su;
                if (p3 > 13u) { g13 += (kg1 - s_qx_sub4[13][lane4]) * sg; u13 += (ku1 - s_qx_sub4[13][lane4]) * su; }
                if (p3 > 14u) { g14 += (kg2 - s_qx_sub4[14][lane4]) * sg; u14 += (ku2 - s_qx_sub4[14][lane4]) * su; }
                if (p3 > 15u) { g15 += (kg3 - s_qx_sub4[15][lane4]) * sg; u15 += (ku3 - s_qx_sub4[15][lane4]) * su; }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    s_q4_red4[lid] = float4(g0, g1, g2, g3);
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    float4 gt0 = (lane4 == 0u) ? (s_q4_red4[lid] + s_q4_red4[lid + 1u]) : float4(0.0f, 0.0f, 0.0f, 0.0f);

    GroupMemoryBarrierWithGroupSync();
    s_q4_red4[lid] = float4(u0, u1, u2, u3);
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
    GroupMemoryBarrierWithGroupSync();
    if (lane4 == 0u && row < p0) {
        float4 ut0 = s_q4_red4[lid] + s_q4_red4[lid + 1u];
        float a0v = (p2 != 0u) ? ((gt0.x / (1.0f + exp(-gt0.x))) * ut0.x) : ((max(gt0.x, 0.0f) * max(gt0.x, 0.0f)) * ut0.x);
        rw_write_f32(uav0, 0u * p5 + row, a0v);
        if (p3 > 1u) {
            float a1v = (p2 != 0u) ? ((gt0.y / (1.0f + exp(-gt0.y))) * ut0.y) : ((max(gt0.y, 0.0f) * max(gt0.y, 0.0f)) * ut0.y);
            rw_write_f32(uav0, 1u * p5 + row, a1v);
        }
        if (p3 > 2u) {
            float a2v = (p2 != 0u) ? ((gt0.z / (1.0f + exp(-gt0.z))) * ut0.z) : ((max(gt0.z, 0.0f) * max(gt0.z, 0.0f)) * ut0.z);
            rw_write_f32(uav0, 2u * p5 + row, a2v);
        }
        if (p3 > 3u) {
            float a3v = (p2 != 0u) ? ((gt0.w / (1.0f + exp(-gt0.w))) * ut0.w) : ((max(gt0.w, 0.0f) * max(gt0.w, 0.0f)) * ut0.w);
            rw_write_f32(uav0, 3u * p5 + row, a3v);
        }
    }

    if (b4) {
        GroupMemoryBarrierWithGroupSync();
        s_q4_red4[lid] = float4(g4, g5, g6, g7);
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        float4 gt1 = (lane4 == 0u) ? (s_q4_red4[lid] + s_q4_red4[lid + 1u]) : float4(0.0f, 0.0f, 0.0f, 0.0f);

        GroupMemoryBarrierWithGroupSync();
        s_q4_red4[lid] = float4(u4, u5, u6, u7);
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float4 ut1 = s_q4_red4[lid] + s_q4_red4[lid + 1u];
            float a4v = (p2 != 0u) ? ((gt1.x / (1.0f + exp(-gt1.x))) * ut1.x) : ((max(gt1.x, 0.0f) * max(gt1.x, 0.0f)) * ut1.x);
            rw_write_f32(uav0, 4u * p5 + row, a4v);
            if (p3 > 5u) {
                float a5v = (p2 != 0u) ? ((gt1.y / (1.0f + exp(-gt1.y))) * ut1.y) : ((max(gt1.y, 0.0f) * max(gt1.y, 0.0f)) * ut1.y);
                rw_write_f32(uav0, 5u * p5 + row, a5v);
            }
            if (p3 > 6u) {
                float a6v = (p2 != 0u) ? ((gt1.z / (1.0f + exp(-gt1.z))) * ut1.z) : ((max(gt1.z, 0.0f) * max(gt1.z, 0.0f)) * ut1.z);
                rw_write_f32(uav0, 6u * p5 + row, a6v);
            }
            if (p3 > 7u) {
                float a7v = (p2 != 0u) ? ((gt1.w / (1.0f + exp(-gt1.w))) * ut1.w) : ((max(gt1.w, 0.0f) * max(gt1.w, 0.0f)) * ut1.w);
                rw_write_f32(uav0, 7u * p5 + row, a7v);
            }
        }
    }

    if (b8) {
        GroupMemoryBarrierWithGroupSync();
        s_q4_red4[lid] = float4(g8, g9, g10, g11);
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        float4 gt2 = (lane4 == 0u) ? (s_q4_red4[lid] + s_q4_red4[lid + 1u]) : float4(0.0f, 0.0f, 0.0f, 0.0f);

        GroupMemoryBarrierWithGroupSync();
        s_q4_red4[lid] = float4(u8, u9, u10, u11);
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float4 ut2 = s_q4_red4[lid] + s_q4_red4[lid + 1u];
            float a8v = (p2 != 0u) ? ((gt2.x / (1.0f + exp(-gt2.x))) * ut2.x) : ((max(gt2.x, 0.0f) * max(gt2.x, 0.0f)) * ut2.x);
            rw_write_f32(uav0, 8u * p5 + row, a8v);
            if (p3 > 9u) {
                float a9v = (p2 != 0u) ? ((gt2.y / (1.0f + exp(-gt2.y))) * ut2.y) : ((max(gt2.y, 0.0f) * max(gt2.y, 0.0f)) * ut2.y);
                rw_write_f32(uav0, 9u * p5 + row, a9v);
            }
            if (p3 > 10u) {
                float a10v = (p2 != 0u) ? ((gt2.z / (1.0f + exp(-gt2.z))) * ut2.z) : ((max(gt2.z, 0.0f) * max(gt2.z, 0.0f)) * ut2.z);
                rw_write_f32(uav0, 10u * p5 + row, a10v);
            }
            if (p3 > 11u) {
                float a11v = (p2 != 0u) ? ((gt2.w / (1.0f + exp(-gt2.w))) * ut2.w) : ((max(gt2.w, 0.0f) * max(gt2.w, 0.0f)) * ut2.w);
                rw_write_f32(uav0, 11u * p5 + row, a11v);
            }
        }
    }

    if (b12) {
        GroupMemoryBarrierWithGroupSync();
        s_q4_red4[lid] = float4(g12, g13, g14, g15);
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        float4 gt3 = (lane4 == 0u) ? (s_q4_red4[lid] + s_q4_red4[lid + 1u]) : float4(0.0f, 0.0f, 0.0f, 0.0f);

        GroupMemoryBarrierWithGroupSync();
        s_q4_red4[lid] = float4(u12, u13, u14, u15);
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) s_q4_red4[lid] += s_q4_red4[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float4 ut3 = s_q4_red4[lid] + s_q4_red4[lid + 1u];
            float a12v = (p2 != 0u) ? ((gt3.x / (1.0f + exp(-gt3.x))) * ut3.x) : ((max(gt3.x, 0.0f) * max(gt3.x, 0.0f)) * ut3.x);
            rw_write_f32(uav0, 12u * p5 + row, a12v);
            if (p3 > 13u) {
                float a13v = (p2 != 0u) ? ((gt3.y / (1.0f + exp(-gt3.y))) * ut3.y) : ((max(gt3.y, 0.0f) * max(gt3.y, 0.0f)) * ut3.y);
                rw_write_f32(uav0, 13u * p5 + row, a13v);
            }
            if (p3 > 14u) {
                float a14v = (p2 != 0u) ? ((gt3.z / (1.0f + exp(-gt3.z))) * ut3.z) : ((max(gt3.z, 0.0f) * max(gt3.z, 0.0f)) * ut3.z);
                rw_write_f32(uav0, 14u * p5 + row, a14v);
            }
            if (p3 > 15u) {
                float a15v = (p2 != 0u) ? ((gt3.w / (1.0f + exp(-gt3.w))) * ut3.w) : ((max(gt3.w, 0.0f) * max(gt3.w, 0.0f)) * ut3.w);
                rw_write_f32(uav0, 15u * p5 + row, a15v);
            }
        }
    }
}

/* Batched T158 Prefill GEMM & Fused GLU (64 rows/WG x 4 lanes, g_tile=32 [160 cols], batch=1..16, 10 KB LDS -> 3 WGs/CU) */
groupshared float s_tx_b[16 * 160];

void load_t158_batch_tx32(ByteAddressBuffer xbuf, uint tg, uint g_tile, uint batch, uint x_stride, uint lid) {
    uint x_cnt = g_tile * 5u;
    if (g_tile == 32u && (x_stride & 3u) == 0u) {
        uint total_v4 = batch * 40u;
        for (uint iv = lid; iv < total_v4; iv += 256u) {
            uint bt = iv / 40u;
            uint v  = iv - bt * 40u;
            uint4 xv = xbuf.Load4((bt * x_stride + tg * 5u + v * 4u) * 4u);
            uint sb = bt * 160u + v * 4u;
            s_tx_b[sb + 0u] = asfloat(xv.x);
            s_tx_b[sb + 1u] = asfloat(xv.y);
            s_tx_b[sb + 2u] = asfloat(xv.z);
            s_tx_b[sb + 3u] = asfloat(xv.w);
        }
    } else if (((x_cnt & 3u) == 0u) && ((x_stride & 3u) == 0u)) {
        uint n_vec4 = x_cnt >> 2u;
        uint total_v4 = batch * n_vec4;
        for (uint iv = lid; iv < total_v4; iv += 256u) {
            uint bt = iv / n_vec4;
            uint v  = iv - bt * n_vec4;
            uint4 xv = xbuf.Load4((bt * x_stride + tg * 5u + v * 4u) * 4u);
            uint sb = bt * 160u + v * 4u;
            s_tx_b[sb + 0u] = asfloat(xv.x);
            s_tx_b[sb + 1u] = asfloat(xv.y);
            s_tx_b[sb + 2u] = asfloat(xv.z);
            s_tx_b[sb + 3u] = asfloat(xv.w);
        }
    } else {
        for (uint bt2 = 0u; bt2 < batch; bt2++) {
            for (uint i = lid; i < x_cnt; i += 256u) {
                s_tx_b[bt2 * 160u + i] = read_f32(xbuf, bt2 * x_stride + tg * 5u + i);
            }
        }
    }
}

#pragma warning(disable : 4714)
[numthreads(256, 1, 1)]
void gemm_t158_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;
    uint lane4   = lid & 3u;
    uint row     = gid.x * 64u + r_local;
    uint ng      = p1 / 5u;
    uint g_base  = lane4 * 8u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
    bool b4  = (p3 > 4u);
    bool b8  = (p3 > 8u);
    bool b12 = (p3 > 12u);

    for (uint tg = 0u; tg < ng; tg += 32u) {
        uint g_tile = min(32u, ng - tg);
        load_t158_batch_tx32(srv2, tg, g_tile, p3, p4, lid);
        GroupMemoryBarrierWithGroupSync();

        if (row < p0 && g_base + 8u <= g_tile) {
            uint2 qw = srv0.Load2(row * ng + tg + g_base);
            [unroll]
            for (uint w = 0u; w < 2u; w++) {
                uint word = (w == 0u) ? qw.x : qw.y;
                for (uint j = 0u; j < 4u; j++) {
                    uint g_idx = g_base + w * 4u + j;
                    uint b = (word >> (j * 8u)) & 0xFFu;
                    uint q0 = (b * 171u) >> 9u;  float t0 = (float)((int)(b  - q0 * 3u) - 1);
                    uint q1 = (q0 * 171u) >> 9u; float t1 = (float)((int)(q0 - q1 * 3u) - 1);
                    uint q2 = (q1 * 171u) >> 9u; float t2 = (float)((int)(q1 - q2 * 3u) - 1);
                    uint q3 = (q2 * 171u) >> 9u; float t3 = (float)((int)(q2 - q3 * 3u) - 1);
                    float t4 = (float)((int)q3 - 1);
                    uint xb = g_idx * 5u;
                    a0 += t0 * s_tx_b[0u * 160u + xb + 0u] + t1 * s_tx_b[0u * 160u + xb + 1u] + t2 * s_tx_b[0u * 160u + xb + 2u] + t3 * s_tx_b[0u * 160u + xb + 3u] + t4 * s_tx_b[0u * 160u + xb + 4u];
                    if (p3 > 1u) a1 += t0 * s_tx_b[1u * 160u + xb + 0u] + t1 * s_tx_b[1u * 160u + xb + 1u] + t2 * s_tx_b[1u * 160u + xb + 2u] + t3 * s_tx_b[1u * 160u + xb + 3u] + t4 * s_tx_b[1u * 160u + xb + 4u];
                    if (p3 > 2u) a2 += t0 * s_tx_b[2u * 160u + xb + 0u] + t1 * s_tx_b[2u * 160u + xb + 1u] + t2 * s_tx_b[2u * 160u + xb + 2u] + t3 * s_tx_b[2u * 160u + xb + 3u] + t4 * s_tx_b[2u * 160u + xb + 4u];
                    if (p3 > 3u) a3 += t0 * s_tx_b[3u * 160u + xb + 0u] + t1 * s_tx_b[3u * 160u + xb + 1u] + t2 * s_tx_b[3u * 160u + xb + 2u] + t3 * s_tx_b[3u * 160u + xb + 3u] + t4 * s_tx_b[3u * 160u + xb + 4u];
                    if (b4) {
                        a4 += t0 * s_tx_b[4u * 160u + xb + 0u] + t1 * s_tx_b[4u * 160u + xb + 1u] + t2 * s_tx_b[4u * 160u + xb + 2u] + t3 * s_tx_b[4u * 160u + xb + 3u] + t4 * s_tx_b[4u * 160u + xb + 4u];
                        if (p3 > 5u) a5 += t0 * s_tx_b[5u * 160u + xb + 0u] + t1 * s_tx_b[5u * 160u + xb + 1u] + t2 * s_tx_b[5u * 160u + xb + 2u] + t3 * s_tx_b[5u * 160u + xb + 3u] + t4 * s_tx_b[5u * 160u + xb + 4u];
                        if (p3 > 6u) a6 += t0 * s_tx_b[6u * 160u + xb + 0u] + t1 * s_tx_b[6u * 160u + xb + 1u] + t2 * s_tx_b[6u * 160u + xb + 2u] + t3 * s_tx_b[6u * 160u + xb + 3u] + t4 * s_tx_b[6u * 160u + xb + 4u];
                        if (p3 > 7u) a7 += t0 * s_tx_b[7u * 160u + xb + 0u] + t1 * s_tx_b[7u * 160u + xb + 1u] + t2 * s_tx_b[7u * 160u + xb + 2u] + t3 * s_tx_b[7u * 160u + xb + 3u] + t4 * s_tx_b[7u * 160u + xb + 4u];
                    }
                    if (b8) {
                        a8 += t0 * s_tx_b[8u * 160u + xb + 0u] + t1 * s_tx_b[8u * 160u + xb + 1u] + t2 * s_tx_b[8u * 160u + xb + 2u] + t3 * s_tx_b[8u * 160u + xb + 3u] + t4 * s_tx_b[8u * 160u + xb + 4u];
                        if (p3 > 9u)  a9  += t0 * s_tx_b[9u  * 160u + xb + 0u] + t1 * s_tx_b[9u  * 160u + xb + 1u] + t2 * s_tx_b[9u  * 160u + xb + 2u] + t3 * s_tx_b[9u  * 160u + xb + 3u] + t4 * s_tx_b[9u  * 160u + xb + 4u];
                        if (p3 > 10u) a10 += t0 * s_tx_b[10u * 160u + xb + 0u] + t1 * s_tx_b[10u * 160u + xb + 1u] + t2 * s_tx_b[10u * 160u + xb + 2u] + t3 * s_tx_b[10u * 160u + xb + 3u] + t4 * s_tx_b[10u * 160u + xb + 4u];
                        if (p3 > 11u) a11 += t0 * s_tx_b[11u * 160u + xb + 0u] + t1 * s_tx_b[11u * 160u + xb + 1u] + t2 * s_tx_b[11u * 160u + xb + 2u] + t3 * s_tx_b[11u * 160u + xb + 3u] + t4 * s_tx_b[11u * 160u + xb + 4u];
                    }
                    if (b12) {
                        a12 += t0 * s_tx_b[12u * 160u + xb + 0u] + t1 * s_tx_b[12u * 160u + xb + 1u] + t2 * s_tx_b[12u * 160u + xb + 2u] + t3 * s_tx_b[12u * 160u + xb + 3u] + t4 * s_tx_b[12u * 160u + xb + 4u];
                        if (p3 > 13u) a13 += t0 * s_tx_b[13u * 160u + xb + 0u] + t1 * s_tx_b[13u * 160u + xb + 1u] + t2 * s_tx_b[13u * 160u + xb + 2u] + t3 * s_tx_b[13u * 160u + xb + 3u] + t4 * s_tx_b[13u * 160u + xb + 4u];
                        if (p3 > 14u) a14 += t0 * s_tx_b[14u * 160u + xb + 0u] + t1 * s_tx_b[14u * 160u + xb + 1u] + t2 * s_tx_b[14u * 160u + xb + 2u] + t3 * s_tx_b[14u * 160u + xb + 3u] + t4 * s_tx_b[14u * 160u + xb + 4u];
                        if (p3 > 15u) a15 += t0 * s_tx_b[15u * 160u + xb + 0u] + t1 * s_tx_b[15u * 160u + xb + 1u] + t2 * s_tx_b[15u * 160u + xb + 2u] + t3 * s_tx_b[15u * 160u + xb + 3u] + t4 * s_tx_b[15u * 160u + xb + 4u];
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    /* Reuse s_tx_b[0..1023] for reduction so total LDS stays 10.0 KB (3 WGs/CU) */
    float sc = (row < p0) ? read_f16(srv1, row) : 0.0f;
    s_tx_b[0u * 256u + lid] = a0; s_tx_b[1u * 256u + lid] = a1; s_tx_b[2u * 256u + lid] = a2; s_tx_b[3u * 256u + lid] = a3;
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) {
        s_tx_b[0u * 256u + lid] += s_tx_b[0u * 256u + lid + 2u];
        s_tx_b[1u * 256u + lid] += s_tx_b[1u * 256u + lid + 2u];
        s_tx_b[2u * 256u + lid] += s_tx_b[2u * 256u + lid + 2u];
        s_tx_b[3u * 256u + lid] += s_tx_b[3u * 256u + lid + 2u];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane4 == 0u && row < p0) {
        float v0 = (s_tx_b[0u * 256u + lid] + s_tx_b[0u * 256u + lid + 1u]) * sc; if (p2 & 1u) v0 += rw_read_f32(uav0, 0u * p5 + row); rw_write_f32(uav0, 0u * p5 + row, v0);
        if (p3 > 1u) { float v1 = (s_tx_b[1u * 256u + lid] + s_tx_b[1u * 256u + lid + 1u]) * sc; if (p2 & 1u) v1 += rw_read_f32(uav0, 1u * p5 + row); rw_write_f32(uav0, 1u * p5 + row, v1); }
        if (p3 > 2u) { float v2 = (s_tx_b[2u * 256u + lid] + s_tx_b[2u * 256u + lid + 1u]) * sc; if (p2 & 1u) v2 += rw_read_f32(uav0, 2u * p5 + row); rw_write_f32(uav0, 2u * p5 + row, v2); }
        if (p3 > 3u) { float v3 = (s_tx_b[3u * 256u + lid] + s_tx_b[3u * 256u + lid + 1u]) * sc; if (p2 & 1u) v3 += rw_read_f32(uav0, 3u * p5 + row); rw_write_f32(uav0, 3u * p5 + row, v3); }
    }
    if (b4) {
        GroupMemoryBarrierWithGroupSync();
        s_tx_b[0u * 256u + lid] = a4; s_tx_b[1u * 256u + lid] = a5; s_tx_b[2u * 256u + lid] = a6; s_tx_b[3u * 256u + lid] = a7;
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) {
            s_tx_b[0u * 256u + lid] += s_tx_b[0u * 256u + lid + 2u];
            s_tx_b[1u * 256u + lid] += s_tx_b[1u * 256u + lid + 2u];
            s_tx_b[2u * 256u + lid] += s_tx_b[2u * 256u + lid + 2u];
            s_tx_b[3u * 256u + lid] += s_tx_b[3u * 256u + lid + 2u];
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float v4 = (s_tx_b[0u * 256u + lid] + s_tx_b[0u * 256u + lid + 1u]) * sc; if (p2 & 1u) v4 += rw_read_f32(uav0, 4u * p5 + row); rw_write_f32(uav0, 4u * p5 + row, v4);
            if (p3 > 5u) { float v5 = (s_tx_b[1u * 256u + lid] + s_tx_b[1u * 256u + lid + 1u]) * sc; if (p2 & 1u) v5 += rw_read_f32(uav0, 5u * p5 + row); rw_write_f32(uav0, 5u * p5 + row, v5); }
            if (p3 > 6u) { float v6 = (s_tx_b[2u * 256u + lid] + s_tx_b[2u * 256u + lid + 1u]) * sc; if (p2 & 1u) v6 += rw_read_f32(uav0, 6u * p5 + row); rw_write_f32(uav0, 6u * p5 + row, v6); }
            if (p3 > 7u) { float v7 = (s_tx_b[3u * 256u + lid] + s_tx_b[3u * 256u + lid + 1u]) * sc; if (p2 & 1u) v7 += rw_read_f32(uav0, 7u * p5 + row); rw_write_f32(uav0, 7u * p5 + row, v7); }
        }
    }
    if (b8) {
        GroupMemoryBarrierWithGroupSync();
        s_tx_b[0u * 256u + lid] = a8; s_tx_b[1u * 256u + lid] = a9; s_tx_b[2u * 256u + lid] = a10; s_tx_b[3u * 256u + lid] = a11;
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) {
            s_tx_b[0u * 256u + lid] += s_tx_b[0u * 256u + lid + 2u];
            s_tx_b[1u * 256u + lid] += s_tx_b[1u * 256u + lid + 2u];
            s_tx_b[2u * 256u + lid] += s_tx_b[2u * 256u + lid + 2u];
            s_tx_b[3u * 256u + lid] += s_tx_b[3u * 256u + lid + 2u];
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float v8 = (s_tx_b[0u * 256u + lid] + s_tx_b[0u * 256u + lid + 1u]) * sc; if (p2 & 1u) v8 += rw_read_f32(uav0, 8u * p5 + row); rw_write_f32(uav0, 8u * p5 + row, v8);
            if (p3 > 9u)  { float v9  = (s_tx_b[1u * 256u + lid] + s_tx_b[1u * 256u + lid + 1u]) * sc; if (p2 & 1u) v9  += rw_read_f32(uav0, 9u  * p5 + row); rw_write_f32(uav0, 9u  * p5 + row, v9); }
            if (p3 > 10u) { float v10 = (s_tx_b[2u * 256u + lid] + s_tx_b[2u * 256u + lid + 1u]) * sc; if (p2 & 1u) v10 += rw_read_f32(uav0, 10u * p5 + row); rw_write_f32(uav0, 10u * p5 + row, v10); }
            if (p3 > 11u) { float v11 = (s_tx_b[3u * 256u + lid] + s_tx_b[3u * 256u + lid + 1u]) * sc; if (p2 & 1u) v11 += rw_read_f32(uav0, 11u * p5 + row); rw_write_f32(uav0, 11u * p5 + row, v11); }
        }
    }
    if (b12) {
        GroupMemoryBarrierWithGroupSync();
        s_tx_b[0u * 256u + lid] = a12; s_tx_b[1u * 256u + lid] = a13; s_tx_b[2u * 256u + lid] = a14; s_tx_b[3u * 256u + lid] = a15;
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) {
            s_tx_b[0u * 256u + lid] += s_tx_b[0u * 256u + lid + 2u];
            s_tx_b[1u * 256u + lid] += s_tx_b[1u * 256u + lid + 2u];
            s_tx_b[2u * 256u + lid] += s_tx_b[2u * 256u + lid + 2u];
            s_tx_b[3u * 256u + lid] += s_tx_b[3u * 256u + lid + 2u];
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float v12 = (s_tx_b[0u * 256u + lid] + s_tx_b[0u * 256u + lid + 1u]) * sc; if (p2 & 1u) v12 += rw_read_f32(uav0, 12u * p5 + row); rw_write_f32(uav0, 12u * p5 + row, v12);
            if (p3 > 13u) { float v13 = (s_tx_b[1u * 256u + lid] + s_tx_b[1u * 256u + lid + 1u]) * sc; if (p2 & 1u) v13 += rw_read_f32(uav0, 13u * p5 + row); rw_write_f32(uav0, 13u * p5 + row, v13); }
            if (p3 > 14u) { float v14 = (s_tx_b[2u * 256u + lid] + s_tx_b[2u * 256u + lid + 1u]) * sc; if (p2 & 1u) v14 += rw_read_f32(uav0, 14u * p5 + row); rw_write_f32(uav0, 14u * p5 + row, v14); }
            if (p3 > 15u) { float v15 = (s_tx_b[3u * 256u + lid] + s_tx_b[3u * 256u + lid + 1u]) * sc; if (p2 & 1u) v15 += rw_read_f32(uav0, 15u * p5 + row); rw_write_f32(uav0, 15u * p5 + row, v15); }
        }
    }
}

/* Fused Batched T158 W1+W3+Act GLU (64 rows/WG x 4 lanes, g_tile=32 [160 cols], batch=1..16, 10 KB LDS -> 3 WGs/CU)
 * p0=d_ff, p1=padded_cols, p2=use_silu, p3=batch, p4=x_stride_f32, p5=y_stride_f32
 * srv0=w1.qs, srv1=w1.scales, srv2=w3.qs, srv3=w3.scales, srv4=x, uav0=y */
#pragma warning(disable : 4714)
[numthreads(256, 1, 1)]
void gemm_t158_glu_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid     = gtid.x;
    uint r_local = lid >> 2u;
    uint lane4   = lid & 3u;
    uint row     = gid.x * 64u + r_local;
    uint ng      = p1 / 5u;
    uint g_base  = lane4 * 8u;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float g8 = 0.0f, g9 = 0.0f, g10 = 0.0f, g11 = 0.0f;
    float g12 = 0.0f, g13 = 0.0f, g14 = 0.0f, g15 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    float u8 = 0.0f, u9 = 0.0f, u10 = 0.0f, u11 = 0.0f;
    float u12 = 0.0f, u13 = 0.0f, u14 = 0.0f, u15 = 0.0f;
    bool b4  = (p3 > 4u);
    bool b8  = (p3 > 8u);
    bool b12 = (p3 > 12u);

    for (uint tg = 0u; tg < ng; tg += 32u) {
        uint g_tile = min(32u, ng - tg);
        load_t158_batch_tx32(srv4, tg, g_tile, p3, p4, lid);
        GroupMemoryBarrierWithGroupSync();

        if (row < p0 && g_base + 8u <= g_tile) {
            uint off = row * ng + tg + g_base;
            uint2 qwg = srv0.Load2(off);
            uint2 qwu = srv2.Load2(off);
            [unroll]
            for (uint w = 0u; w < 2u; w++) {
                uint wg = (w == 0u) ? qwg.x : qwg.y;
                uint wu = (w == 0u) ? qwu.x : qwu.y;
                for (uint j = 0u; j < 4u; j++) {
                    uint g_idx = g_base + w * 4u + j;
                    uint bg = (wg >> (j * 8u)) & 0xFFu;
                    uint bu = (wu >> (j * 8u)) & 0xFFu;
                    uint qg0 = (bg * 171u) >> 9u;  float tg0 = (float)((int)(bg  - qg0 * 3u) - 1);
                    uint qg1 = (qg0 * 171u) >> 9u; float tg1 = (float)((int)(qg0 - qg1 * 3u) - 1);
                    uint qg2 = (qg1 * 171u) >> 9u; float tg2 = (float)((int)(qg1 - qg2 * 3u) - 1);
                    uint qg3 = (qg2 * 171u) >> 9u; float tg3 = (float)((int)(qg2 - qg3 * 3u) - 1);
                    float tg4 = (float)((int)qg3 - 1);

                    uint qu0 = (bu * 171u) >> 9u;  float tu0 = (float)((int)(bu  - qu0 * 3u) - 1);
                    uint qu1 = (qu0 * 171u) >> 9u; float tu1 = (float)((int)(qu0 - qu1 * 3u) - 1);
                    uint qu2 = (qu1 * 171u) >> 9u; float tu2 = (float)((int)(qu1 - qu2 * 3u) - 1);
                    uint qu3 = (qu2 * 171u) >> 9u; float tu3 = (float)((int)(qu2 - qu3 * 3u) - 1);
                    float tu4 = (float)((int)qu3 - 1);

                    uint xb = g_idx * 5u;
                    float x0 = s_tx_b[0u * 160u + xb + 0u], x1 = s_tx_b[0u * 160u + xb + 1u], x2 = s_tx_b[0u * 160u + xb + 2u], x3 = s_tx_b[0u * 160u + xb + 3u], x4 = s_tx_b[0u * 160u + xb + 4u];
                    g0 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                    u0 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                    if (p3 > 1u) {
                        x0 = s_tx_b[1u * 160u + xb + 0u]; x1 = s_tx_b[1u * 160u + xb + 1u]; x2 = s_tx_b[1u * 160u + xb + 2u]; x3 = s_tx_b[1u * 160u + xb + 3u]; x4 = s_tx_b[1u * 160u + xb + 4u];
                        g1 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                        u1 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                    }
                    if (p3 > 2u) {
                        x0 = s_tx_b[2u * 160u + xb + 0u]; x1 = s_tx_b[2u * 160u + xb + 1u]; x2 = s_tx_b[2u * 160u + xb + 2u]; x3 = s_tx_b[2u * 160u + xb + 3u]; x4 = s_tx_b[2u * 160u + xb + 4u];
                        g2 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                        u2 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                    }
                    if (p3 > 3u) {
                        x0 = s_tx_b[3u * 160u + xb + 0u]; x1 = s_tx_b[3u * 160u + xb + 1u]; x2 = s_tx_b[3u * 160u + xb + 2u]; x3 = s_tx_b[3u * 160u + xb + 3u]; x4 = s_tx_b[3u * 160u + xb + 4u];
                        g3 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                        u3 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                    }
                    if (b4) {
                        x0 = s_tx_b[4u * 160u + xb + 0u]; x1 = s_tx_b[4u * 160u + xb + 1u]; x2 = s_tx_b[4u * 160u + xb + 2u]; x3 = s_tx_b[4u * 160u + xb + 3u]; x4 = s_tx_b[4u * 160u + xb + 4u];
                        g4 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                        u4 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        if (p3 > 5u) {
                            x0 = s_tx_b[5u * 160u + xb + 0u]; x1 = s_tx_b[5u * 160u + xb + 1u]; x2 = s_tx_b[5u * 160u + xb + 2u]; x3 = s_tx_b[5u * 160u + xb + 3u]; x4 = s_tx_b[5u * 160u + xb + 4u];
                            g5 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                            u5 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        }
                        if (p3 > 6u) {
                            x0 = s_tx_b[6u * 160u + xb + 0u]; x1 = s_tx_b[6u * 160u + xb + 1u]; x2 = s_tx_b[6u * 160u + xb + 2u]; x3 = s_tx_b[6u * 160u + xb + 3u]; x4 = s_tx_b[6u * 160u + xb + 4u];
                            g6 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                            u6 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        }
                        if (p3 > 7u) {
                            x0 = s_tx_b[7u * 160u + xb + 0u]; x1 = s_tx_b[7u * 160u + xb + 1u]; x2 = s_tx_b[7u * 160u + xb + 2u]; x3 = s_tx_b[7u * 160u + xb + 3u]; x4 = s_tx_b[7u * 160u + xb + 4u];
                            g7 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                            u7 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        }
                    }
                    if (b8) {
                        x0 = s_tx_b[8u * 160u + xb + 0u]; x1 = s_tx_b[8u * 160u + xb + 1u]; x2 = s_tx_b[8u * 160u + xb + 2u]; x3 = s_tx_b[8u * 160u + xb + 3u]; x4 = s_tx_b[8u * 160u + xb + 4u];
                        g8 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                        u8 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        if (p3 > 9u) {
                            x0 = s_tx_b[9u * 160u + xb + 0u]; x1 = s_tx_b[9u * 160u + xb + 1u]; x2 = s_tx_b[9u * 160u + xb + 2u]; x3 = s_tx_b[9u * 160u + xb + 3u]; x4 = s_tx_b[9u * 160u + xb + 4u];
                            g9 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                            u9 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        }
                        if (p3 > 10u) {
                            x0 = s_tx_b[10u * 160u + xb + 0u]; x1 = s_tx_b[10u * 160u + xb + 1u]; x2 = s_tx_b[10u * 160u + xb + 2u]; x3 = s_tx_b[10u * 160u + xb + 3u]; x4 = s_tx_b[10u * 160u + xb + 4u];
                            g10 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                            u10 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        }
                        if (p3 > 11u) {
                            x0 = s_tx_b[11u * 160u + xb + 0u]; x1 = s_tx_b[11u * 160u + xb + 1u]; x2 = s_tx_b[11u * 160u + xb + 2u]; x3 = s_tx_b[11u * 160u + xb + 3u]; x4 = s_tx_b[11u * 160u + xb + 4u];
                            g11 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                            u11 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        }
                    }
                    if (b12) {
                        x0 = s_tx_b[12u * 160u + xb + 0u]; x1 = s_tx_b[12u * 160u + xb + 1u]; x2 = s_tx_b[12u * 160u + xb + 2u]; x3 = s_tx_b[12u * 160u + xb + 3u]; x4 = s_tx_b[12u * 160u + xb + 4u];
                        g12 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                        u12 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        if (p3 > 13u) {
                            x0 = s_tx_b[13u * 160u + xb + 0u]; x1 = s_tx_b[13u * 160u + xb + 1u]; x2 = s_tx_b[13u * 160u + xb + 2u]; x3 = s_tx_b[13u * 160u + xb + 3u]; x4 = s_tx_b[13u * 160u + xb + 4u];
                            g13 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                            u13 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        }
                        if (p3 > 14u) {
                            x0 = s_tx_b[14u * 160u + xb + 0u]; x1 = s_tx_b[14u * 160u + xb + 1u]; x2 = s_tx_b[14u * 160u + xb + 2u]; x3 = s_tx_b[14u * 160u + xb + 3u]; x4 = s_tx_b[14u * 160u + xb + 4u];
                            g14 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                            u14 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        }
                        if (p3 > 15u) {
                            x0 = s_tx_b[15u * 160u + xb + 0u]; x1 = s_tx_b[15u * 160u + xb + 1u]; x2 = s_tx_b[15u * 160u + xb + 2u]; x3 = s_tx_b[15u * 160u + xb + 3u]; x4 = s_tx_b[15u * 160u + xb + 4u];
                            g15 += tg0 * x0 + tg1 * x1 + tg2 * x2 + tg3 * x3 + tg4 * x4;
                            u15 += tu0 * x0 + tu1 * x1 + tu2 * x2 + tu3 * x3 + tu4 * x4;
                        }
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float sg = (row < p0) ? read_f16(srv1, row) : 0.0f;
    float su = (row < p0) ? read_f16(srv3, row) : 0.0f;

    /* Simultaneous gate+up 2-barrier reduction in s_tx_b[0..2047] (10.0 KB total LDS -> 3 WGs/CU) */
    s_tx_b[0u * 256u + lid] = g0; s_tx_b[1u * 256u + lid] = g1; s_tx_b[2u * 256u + lid] = g2; s_tx_b[3u * 256u + lid] = g3;
    s_tx_b[4u * 256u + lid] = u0; s_tx_b[5u * 256u + lid] = u1; s_tx_b[6u * 256u + lid] = u2; s_tx_b[7u * 256u + lid] = u3;
    GroupMemoryBarrierWithGroupSync();
    if (lane4 < 2u) {
        [unroll] for (uint k = 0u; k < 8u; k++) s_tx_b[k * 256u + lid] += s_tx_b[k * 256u + lid + 2u];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane4 == 0u && row < p0) {
        float gv0 = (s_tx_b[0u * 256u + lid] + s_tx_b[0u * 256u + lid + 1u]) * sg;
        float uv0 = (s_tx_b[4u * 256u + lid] + s_tx_b[4u * 256u + lid + 1u]) * su;
        rw_write_f32(uav0, 0u * p5 + row, ((p2 != 0u) ? (gv0 / (1.0f + exp(-gv0))) : (max(gv0, 0.0f) * max(gv0, 0.0f))) * uv0);
        if (p3 > 1u) {
            float gv1 = (s_tx_b[1u * 256u + lid] + s_tx_b[1u * 256u + lid + 1u]) * sg;
            float uv1 = (s_tx_b[5u * 256u + lid] + s_tx_b[5u * 256u + lid + 1u]) * su;
            rw_write_f32(uav0, 1u * p5 + row, ((p2 != 0u) ? (gv1 / (1.0f + exp(-gv1))) : (max(gv1, 0.0f) * max(gv1, 0.0f))) * uv1);
        }
        if (p3 > 2u) {
            float gv2 = (s_tx_b[2u * 256u + lid] + s_tx_b[2u * 256u + lid + 1u]) * sg;
            float uv2 = (s_tx_b[6u * 256u + lid] + s_tx_b[6u * 256u + lid + 1u]) * su;
            rw_write_f32(uav0, 2u * p5 + row, ((p2 != 0u) ? (gv2 / (1.0f + exp(-gv2))) : (max(gv2, 0.0f) * max(gv2, 0.0f))) * uv2);
        }
        if (p3 > 3u) {
            float gv3 = (s_tx_b[3u * 256u + lid] + s_tx_b[3u * 256u + lid + 1u]) * sg;
            float uv3 = (s_tx_b[7u * 256u + lid] + s_tx_b[7u * 256u + lid + 1u]) * su;
            rw_write_f32(uav0, 3u * p5 + row, ((p2 != 0u) ? (gv3 / (1.0f + exp(-gv3))) : (max(gv3, 0.0f) * max(gv3, 0.0f))) * uv3);
        }
    }

    if (b4) {
        GroupMemoryBarrierWithGroupSync();
        s_tx_b[0u * 256u + lid] = g4; s_tx_b[1u * 256u + lid] = g5; s_tx_b[2u * 256u + lid] = g6; s_tx_b[3u * 256u + lid] = g7;
        s_tx_b[4u * 256u + lid] = u4; s_tx_b[5u * 256u + lid] = u5; s_tx_b[6u * 256u + lid] = u6; s_tx_b[7u * 256u + lid] = u7;
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) {
            [unroll] for (uint k1 = 0u; k1 < 8u; k1++) s_tx_b[k1 * 256u + lid] += s_tx_b[k1 * 256u + lid + 2u];
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float gv4 = (s_tx_b[0u * 256u + lid] + s_tx_b[0u * 256u + lid + 1u]) * sg;
            float uv4 = (s_tx_b[4u * 256u + lid] + s_tx_b[4u * 256u + lid + 1u]) * su;
            rw_write_f32(uav0, 4u * p5 + row, ((p2 != 0u) ? (gv4 / (1.0f + exp(-gv4))) : (max(gv4, 0.0f) * max(gv4, 0.0f))) * uv4);
            if (p3 > 5u) {
                float gv5 = (s_tx_b[1u * 256u + lid] + s_tx_b[1u * 256u + lid + 1u]) * sg;
                float uv5 = (s_tx_b[5u * 256u + lid] + s_tx_b[5u * 256u + lid + 1u]) * su;
                rw_write_f32(uav0, 5u * p5 + row, ((p2 != 0u) ? (gv5 / (1.0f + exp(-gv5))) : (max(gv5, 0.0f) * max(gv5, 0.0f))) * uv5);
            }
            if (p3 > 6u) {
                float gv6 = (s_tx_b[2u * 256u + lid] + s_tx_b[2u * 256u + lid + 1u]) * sg;
                float uv6 = (s_tx_b[6u * 256u + lid] + s_tx_b[6u * 256u + lid + 1u]) * su;
                rw_write_f32(uav0, 6u * p5 + row, ((p2 != 0u) ? (gv6 / (1.0f + exp(-gv6))) : (max(gv6, 0.0f) * max(gv6, 0.0f))) * uv6);
            }
            if (p3 > 7u) {
                float gv7 = (s_tx_b[3u * 256u + lid] + s_tx_b[3u * 256u + lid + 1u]) * sg;
                float uv7 = (s_tx_b[7u * 256u + lid] + s_tx_b[7u * 256u + lid + 1u]) * su;
                rw_write_f32(uav0, 7u * p5 + row, ((p2 != 0u) ? (gv7 / (1.0f + exp(-gv7))) : (max(gv7, 0.0f) * max(gv7, 0.0f))) * uv7);
            }
        }
    }

    if (b8) {
        GroupMemoryBarrierWithGroupSync();
        s_tx_b[0u * 256u + lid] = g8;  s_tx_b[1u * 256u + lid] = g9;  s_tx_b[2u * 256u + lid] = g10; s_tx_b[3u * 256u + lid] = g11;
        s_tx_b[4u * 256u + lid] = u8;  s_tx_b[5u * 256u + lid] = u9;  s_tx_b[6u * 256u + lid] = u10; s_tx_b[7u * 256u + lid] = u11;
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) {
            [unroll] for (uint k2 = 0u; k2 < 8u; k2++) s_tx_b[k2 * 256u + lid] += s_tx_b[k2 * 256u + lid + 2u];
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float gv8 = (s_tx_b[0u * 256u + lid] + s_tx_b[0u * 256u + lid + 1u]) * sg;
            float uv8 = (s_tx_b[4u * 256u + lid] + s_tx_b[4u * 256u + lid + 1u]) * su;
            rw_write_f32(uav0, 8u * p5 + row, ((p2 != 0u) ? (gv8 / (1.0f + exp(-gv8))) : (max(gv8, 0.0f) * max(gv8, 0.0f))) * uv8);
            if (p3 > 9u) {
                float gv9 = (s_tx_b[1u * 256u + lid] + s_tx_b[1u * 256u + lid + 1u]) * sg;
                float uv9 = (s_tx_b[5u * 256u + lid] + s_tx_b[5u * 256u + lid + 1u]) * su;
                rw_write_f32(uav0, 9u * p5 + row, ((p2 != 0u) ? (gv9 / (1.0f + exp(-gv9))) : (max(gv9, 0.0f) * max(gv9, 0.0f))) * uv9);
            }
            if (p3 > 10u) {
                float gv10 = (s_tx_b[2u * 256u + lid] + s_tx_b[2u * 256u + lid + 1u]) * sg;
                float uv10 = (s_tx_b[6u * 256u + lid] + s_tx_b[6u * 256u + lid + 1u]) * su;
                rw_write_f32(uav0, 10u * p5 + row, ((p2 != 0u) ? (gv10 / (1.0f + exp(-gv10))) : (max(gv10, 0.0f) * max(gv10, 0.0f))) * uv10);
            }
            if (p3 > 11u) {
                float gv11 = (s_tx_b[3u * 256u + lid] + s_tx_b[3u * 256u + lid + 1u]) * sg;
                float uv11 = (s_tx_b[7u * 256u + lid] + s_tx_b[7u * 256u + lid + 1u]) * su;
                rw_write_f32(uav0, 11u * p5 + row, ((p2 != 0u) ? (gv11 / (1.0f + exp(-gv11))) : (max(gv11, 0.0f) * max(gv11, 0.0f))) * uv11);
            }
        }
    }

    if (b12) {
        GroupMemoryBarrierWithGroupSync();
        s_tx_b[0u * 256u + lid] = g12; s_tx_b[1u * 256u + lid] = g13; s_tx_b[2u * 256u + lid] = g14; s_tx_b[3u * 256u + lid] = g15;
        s_tx_b[4u * 256u + lid] = u12; s_tx_b[5u * 256u + lid] = u13; s_tx_b[6u * 256u + lid] = u14; s_tx_b[7u * 256u + lid] = u15;
        GroupMemoryBarrierWithGroupSync();
        if (lane4 < 2u) {
            [unroll] for (uint k3 = 0u; k3 < 8u; k3++) s_tx_b[k3 * 256u + lid] += s_tx_b[k3 * 256u + lid + 2u];
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane4 == 0u && row < p0) {
            float gv12 = (s_tx_b[0u * 256u + lid] + s_tx_b[0u * 256u + lid + 1u]) * sg;
            float uv12 = (s_tx_b[4u * 256u + lid] + s_tx_b[4u * 256u + lid + 1u]) * su;
            rw_write_f32(uav0, 12u * p5 + row, ((p2 != 0u) ? (gv12 / (1.0f + exp(-gv12))) : (max(gv12, 0.0f) * max(gv12, 0.0f))) * uv12);
            if (p3 > 13u) {
                float gv13 = (s_tx_b[1u * 256u + lid] + s_tx_b[1u * 256u + lid + 1u]) * sg;
                float uv13 = (s_tx_b[5u * 256u + lid] + s_tx_b[5u * 256u + lid + 1u]) * su;
                rw_write_f32(uav0, 13u * p5 + row, ((p2 != 0u) ? (gv13 / (1.0f + exp(-gv13))) : (max(gv13, 0.0f) * max(gv13, 0.0f))) * uv13);
            }
            if (p3 > 14u) {
                float gv14 = (s_tx_b[2u * 256u + lid] + s_tx_b[2u * 256u + lid + 1u]) * sg;
                float uv14 = (s_tx_b[6u * 256u + lid] + s_tx_b[6u * 256u + lid + 1u]) * su;
                rw_write_f32(uav0, 14u * p5 + row, ((p2 != 0u) ? (gv14 / (1.0f + exp(-gv14))) : (max(gv14, 0.0f) * max(gv14, 0.0f))) * uv14);
            }
            if (p3 > 15u) {
                float gv15 = (s_tx_b[3u * 256u + lid] + s_tx_b[3u * 256u + lid + 1u]) * sg;
                float uv15 = (s_tx_b[7u * 256u + lid] + s_tx_b[7u * 256u + lid + 1u]) * su;
                rw_write_f32(uav0, 15u * p5 + row, ((p2 != 0u) ? (gv15 / (1.0f + exp(-gv15))) : (max(gv15, 0.0f) * max(gv15, 0.0f))) * uv15);
            }
        }
    }
}
