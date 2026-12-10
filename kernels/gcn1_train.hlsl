/* Shale AMD GCN 1.1 (Xbox One S 12 CU) Direct3D 12 Compute Training Shaders (cs_5_1)
 * - 64x64 Tiled SGEMM (As[16][64] + Bs[16][64] = 8 KB LDS < 32 KB)
 * - BitNet b1.58 STE QAT, RMSNorm, RoPE, Causal GQA Attn, ReLU^2 GLU, Cross-Entropy, AdamW
 */

cbuffer RootConsts : register(b0) {
    uint  p0; /* M / N_tok / rows / total */
    uint  p1; /* N / d_model / cols / n_heads */
    uint  p2; /* K / n_kv_heads / seq_len / dir */
    uint  p3; /* head_dim / vocab_size / flags */
    uint  p4; /* beta_int (0 or 1) / batch_seq */
    uint  p5; /* aux */
    float f0; /* alpha / eps / lr / grad_clip */
    float f1; /* beta / beta1 / weight_decay */
};

ByteAddressBuffer   srv0 : register(t0);
ByteAddressBuffer   srv1 : register(t1);
ByteAddressBuffer   srv2 : register(t2);
ByteAddressBuffer   srv3 : register(t3);

RWByteAddressBuffer uav0 : register(u0);
RWByteAddressBuffer uav1 : register(u1);
RWByteAddressBuffer uav2 : register(u2);
RWByteAddressBuffer uav3 : register(u3);

float r_f32(ByteAddressBuffer b, uint i) { return asfloat(b.Load(i * 4u)); }
float rw_f32(RWByteAddressBuffer b, uint i) { return asfloat(b.Load(i * 4u)); }
void  w_f32(RWByteAddressBuffer b, uint i, float v) { b.Store(i * 4u, asuint(v)); }

void atomic_add_f32(RWByteAddressBuffer b, uint idx, float val) {
    uint addr = idx * 4u;
    uint expected = b.Load(addr);
    [allow_uav_condition]
    while (true) {
        float sum = asfloat(expected) + val;
        uint prev = 0u;
        b.InterlockedCompareExchange(addr, expected, asuint(sum), prev);
        if (prev == expected) break;
        expected = prev;
    }
}

/* 1. Tiled 64x64 SGEMM: C[M,N] = alpha * op(A) * op(B) + beta * C[M,N]
 *    p0=M, p1=N, p2=K, f0=alpha, f1=beta
 *    srv0=A, srv1=B, uav0=C */
groupshared float s_A[2][16][66];
groupshared float s_B[2][16][66];

[numthreads(16, 16, 1)]
void sgemm_nn_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint row0 = gid.y * 64u + ly * 4u;
    uint col0 = gid.x * 64u + lx * 4u;
    uint tid = ly * 16u + lx;
    bool b_aligned = ((p1 & 3u) == 0u) && ((gid.x * 64u + 64u) <= p1);
    bool k16_aligned = (p2 >= 16u) && ((p2 & 15u) == 0u);

    float acc[4][4];
    [unroll] for (uint i = 0; i < 4; i++) [unroll] for (uint j = 0; j < 4; j++) acc[i][j] = 0.0f;

    if (b_aligned && k16_aligned) {
        uint r_loc = tid >> 2u;
        uint k_loc = (tid & 3u) * 4u;
        uint gr = gid.y * 64u + r_loc;
        bool gr_ok = (gr < p0);
        uint br = tid >> 4u;
        uint bc4 = (tid & 15u) * 4u;
        uint gbc = gid.x * 64u + bc4;

        /* Preload tile 0 into buffer 0 */
        if (gr_ok) {
            uint4 av0 = srv0.Load4((gr * p2 + k_loc) * 4u);
            s_A[0][k_loc + 0u][r_loc] = asfloat(av0.x);
            s_A[0][k_loc + 1u][r_loc] = asfloat(av0.y);
            s_A[0][k_loc + 2u][r_loc] = asfloat(av0.z);
            s_A[0][k_loc + 3u][r_loc] = asfloat(av0.w);
        } else {
            s_A[0][k_loc + 0u][r_loc] = 0.0f; s_A[0][k_loc + 1u][r_loc] = 0.0f;
            s_A[0][k_loc + 2u][r_loc] = 0.0f; s_A[0][k_loc + 3u][r_loc] = 0.0f;
        }
        uint4 bv0 = srv1.Load4((br * p1 + gbc) * 4u);
        s_B[0][br][bc4 + 0u] = asfloat(bv0.x);
        s_B[0][br][bc4 + 1u] = asfloat(bv0.y);
        s_B[0][br][bc4 + 2u] = asfloat(bv0.z);
        s_B[0][br][bc4 + 3u] = asfloat(bv0.w);
        GroupMemoryBarrierWithGroupSync();

        uint cur = 0u;
        for (uint k0 = 0u; k0 < p2; k0 += 16u) {
            uint k_next = k0 + 16u;
            bool has_next = (k_next < p2);
            uint4 av_nxt = uint4(0u, 0u, 0u, 0u);
            uint4 bv_nxt = uint4(0u, 0u, 0u, 0u);
            if (has_next) {
                if (gr_ok) av_nxt = srv0.Load4((gr * p2 + k_next + k_loc) * 4u);
                bv_nxt = srv1.Load4(((k_next + br) * p1 + gbc) * 4u);
            }
            [unroll]
            for (uint k = 0u; k < 16u; k++) {
                float a0 = s_A[cur][k][ly * 4u + 0u], a1 = s_A[cur][k][ly * 4u + 1u];
                float a2 = s_A[cur][k][ly * 4u + 2u], a3 = s_A[cur][k][ly * 4u + 3u];
                float b0 = s_B[cur][k][lx * 4u + 0u], b1 = s_B[cur][k][lx * 4u + 1u];
                float b2 = s_B[cur][k][lx * 4u + 2u], b3 = s_B[cur][k][lx * 4u + 3u];
                acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
                acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
                acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
                acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
            }
            if (has_next) {
                uint nxt = 1u - cur;
                s_A[nxt][k_loc + 0u][r_loc] = asfloat(av_nxt.x);
                s_A[nxt][k_loc + 1u][r_loc] = asfloat(av_nxt.y);
                s_A[nxt][k_loc + 2u][r_loc] = asfloat(av_nxt.z);
                s_A[nxt][k_loc + 3u][r_loc] = asfloat(av_nxt.w);
                s_B[nxt][br][bc4 + 0u] = asfloat(bv_nxt.x);
                s_B[nxt][br][bc4 + 1u] = asfloat(bv_nxt.y);
                s_B[nxt][br][bc4 + 2u] = asfloat(bv_nxt.z);
                s_B[nxt][br][bc4 + 3u] = asfloat(bv_nxt.w);
                GroupMemoryBarrierWithGroupSync();
                cur = nxt;
            }
        }
    } else {
        for (uint k0 = 0u; k0 < p2; k0 += 16u) {
            for (uint idx = tid; idx < 1024u; idx += 256u) {
                uint ar = idx / 16u, ac = idx & 15u;
                uint gr = gid.y * 64u + ar, gc = k0 + ac;
                s_A[0][ac][ar] = (gr < p0 && gc < p2) ? r_f32(srv0, gr * p2 + gc) : 0.0f;

                uint br = idx / 64u, bc = idx & 63u;
                uint gbr = k0 + br, gbc = gid.x * 64u + bc;
                s_B[0][br][bc] = (gbr < p2 && gbc < p1) ? r_f32(srv1, gbr * p1 + gbc) : 0.0f;
            }
            GroupMemoryBarrierWithGroupSync();
            [unroll]
            for (uint k2 = 0u; k2 < 16u; k2++) {
                float a0 = s_A[0][k2][ly * 4u + 0u], a1 = s_A[0][k2][ly * 4u + 1u];
                float a2 = s_A[0][k2][ly * 4u + 2u], a3 = s_A[0][k2][ly * 4u + 3u];
                float b0 = s_B[0][k2][lx * 4u + 0u], b1 = s_B[0][k2][lx * 4u + 1u];
                float b2 = s_B[0][k2][lx * 4u + 2u], b3 = s_B[0][k2][lx * 4u + 3u];
                acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
                acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
                acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
                acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (((p1 & 3u) == 0u) && ((col0 + 4u) <= p1)) {
        for (uint oi = 0u; oi < 4u; oi++) {
            uint gr = row0 + oi;
            if (gr >= p0) continue;
            uint byte_off = (gr * p1 + col0) * 4u;
            if (f1 == 0.0f) {
                uint4 ov = uint4(asuint(f0 * acc[oi][0]), asuint(f0 * acc[oi][1]),
                                 asuint(f0 * acc[oi][2]), asuint(f0 * acc[oi][3]));
                uav0.Store4(byte_off, ov);
            } else {
                uint4 prev = (p4 == 1u) ? srv2.Load4(byte_off) : uav0.Load4(byte_off);
                uint4 ov2 = uint4(asuint(f0 * acc[oi][0] + f1 * asfloat(prev.x)),
                                  asuint(f0 * acc[oi][1] + f1 * asfloat(prev.y)),
                                  asuint(f0 * acc[oi][2] + f1 * asfloat(prev.z)),
                                  asuint(f0 * acc[oi][3] + f1 * asfloat(prev.w)));
                uav0.Store4(byte_off, ov2);
            }
        }
    } else {
        for (uint oi2 = 0u; oi2 < 4u; oi2++) {
            uint gr = row0 + oi2;
            if (gr >= p0) continue;
            for (uint oj = 0u; oj < 4u; oj++) {
                uint gc = col0 + oj;
                if (gc >= p1) continue;
                float v = f0 * acc[oi2][oj];
                if (f1 != 0.0f) v += f1 * ((p4 == 1u) ? r_f32(srv2, gr * p1 + gc) : rw_f32(uav0, gr * p1 + gc));
                w_f32(uav0, gr * p1 + gc, v);
            }
        }
    }
}


[numthreads(16, 16, 1)]
void sgemm_nt_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint row0 = gid.y * 64u + ly * 4u;
    uint col0 = gid.x * 64u + lx * 4u;
    uint tid = ly * 16u + lx;
    bool k16_aligned = (p2 >= 16u) && ((p2 & 15u) == 0u);

    float acc[4][4];
    [unroll] for (uint i = 0; i < 4; i++) [unroll] for (uint j = 0; j < 4; j++) acc[i][j] = 0.0f;

    if (k16_aligned) {
        uint r_loc = tid >> 2u;
        uint k_loc = (tid & 3u) * 4u;
        uint gr = gid.y * 64u + r_loc;
        uint gbn = gid.x * 64u + r_loc;
        bool gr_ok = (gr < p0);
        bool gbn_ok = (gbn < p1);

        if (gr_ok) {
            uint4 av0 = srv0.Load4((gr * p2 + k_loc) * 4u);
            s_A[0][k_loc + 0u][r_loc] = asfloat(av0.x);
            s_A[0][k_loc + 1u][r_loc] = asfloat(av0.y);
            s_A[0][k_loc + 2u][r_loc] = asfloat(av0.z);
            s_A[0][k_loc + 3u][r_loc] = asfloat(av0.w);
        } else {
            s_A[0][k_loc + 0u][r_loc] = 0.0f; s_A[0][k_loc + 1u][r_loc] = 0.0f;
            s_A[0][k_loc + 2u][r_loc] = 0.0f; s_A[0][k_loc + 3u][r_loc] = 0.0f;
        }
        if (gbn_ok) {
            uint4 bv0 = srv1.Load4((gbn * p2 + k_loc) * 4u);
            s_B[0][k_loc + 0u][r_loc] = asfloat(bv0.x);
            s_B[0][k_loc + 1u][r_loc] = asfloat(bv0.y);
            s_B[0][k_loc + 2u][r_loc] = asfloat(bv0.z);
            s_B[0][k_loc + 3u][r_loc] = asfloat(bv0.w);
        } else {
            s_B[0][k_loc + 0u][r_loc] = 0.0f; s_B[0][k_loc + 1u][r_loc] = 0.0f;
            s_B[0][k_loc + 2u][r_loc] = 0.0f; s_B[0][k_loc + 3u][r_loc] = 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        uint cur = 0u;
        for (uint k0 = 0u; k0 < p2; k0 += 16u) {
            uint k_next = k0 + 16u;
            bool has_next = (k_next < p2);
            uint4 av_nxt = uint4(0u, 0u, 0u, 0u);
            uint4 bv_nxt = uint4(0u, 0u, 0u, 0u);
            if (has_next) {
                if (gr_ok) av_nxt = srv0.Load4((gr * p2 + k_next + k_loc) * 4u);
                if (gbn_ok) bv_nxt = srv1.Load4((gbn * p2 + k_next + k_loc) * 4u);
            }
            [unroll]
            for (uint k = 0u; k < 16u; k++) {
                float a0 = s_A[cur][k][ly * 4u + 0u], a1 = s_A[cur][k][ly * 4u + 1u];
                float a2 = s_A[cur][k][ly * 4u + 2u], a3 = s_A[cur][k][ly * 4u + 3u];
                float b0 = s_B[cur][k][lx * 4u + 0u], b1 = s_B[cur][k][lx * 4u + 1u];
                float b2 = s_B[cur][k][lx * 4u + 2u], b3 = s_B[cur][k][lx * 4u + 3u];
                acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
                acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
                acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
                acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
            }
            if (has_next) {
                uint nxt = 1u - cur;
                s_A[nxt][k_loc + 0u][r_loc] = asfloat(av_nxt.x);
                s_A[nxt][k_loc + 1u][r_loc] = asfloat(av_nxt.y);
                s_A[nxt][k_loc + 2u][r_loc] = asfloat(av_nxt.z);
                s_A[nxt][k_loc + 3u][r_loc] = asfloat(av_nxt.w);
                s_B[nxt][k_loc + 0u][r_loc] = asfloat(bv_nxt.x);
                s_B[nxt][k_loc + 1u][r_loc] = asfloat(bv_nxt.y);
                s_B[nxt][k_loc + 2u][r_loc] = asfloat(bv_nxt.z);
                s_B[nxt][k_loc + 3u][r_loc] = asfloat(bv_nxt.w);
                GroupMemoryBarrierWithGroupSync();
                cur = nxt;
            }
        }
    } else {
        for (uint k0 = 0u; k0 < p2; k0 += 16u) {
            for (uint idx = tid; idx < 1024u; idx += 256u) {
                uint ar = idx / 16u, ac = idx & 15u;
                uint gr = gid.y * 64u + ar, gc = k0 + ac;
                s_A[0][ac][ar] = (gr < p0 && gc < p2) ? r_f32(srv0, gr * p2 + gc) : 0.0f;

                uint bc = idx / 16u, bk = idx & 15u;
                uint gbn = gid.x * 64u + bc, gbk = k0 + bk;
                s_B[0][bk][bc] = (gbn < p1 && gbk < p2) ? r_f32(srv1, gbn * p2 + gbk) : 0.0f;
            }
            GroupMemoryBarrierWithGroupSync();
            [unroll]
            for (uint k2 = 0u; k2 < 16u; k2++) {
                float a0 = s_A[0][k2][ly * 4u + 0u], a1 = s_A[0][k2][ly * 4u + 1u];
                float a2 = s_A[0][k2][ly * 4u + 2u], a3 = s_A[0][k2][ly * 4u + 3u];
                float b0 = s_B[0][k2][lx * 4u + 0u], b1 = s_B[0][k2][lx * 4u + 1u];
                float b2 = s_B[0][k2][lx * 4u + 2u], b3 = s_B[0][k2][lx * 4u + 3u];
                acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
                acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
                acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
                acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (((p1 & 3u) == 0u) && ((col0 + 4u) <= p1)) {
        for (uint oi = 0u; oi < 4u; oi++) {
            uint gr = row0 + oi;
            if (gr >= p0) continue;
            uint byte_off = (gr * p1 + col0) * 4u;
            if (f1 == 0.0f) {
                uint4 ov = uint4(asuint(f0 * acc[oi][0]), asuint(f0 * acc[oi][1]),
                                 asuint(f0 * acc[oi][2]), asuint(f0 * acc[oi][3]));
                uav0.Store4(byte_off, ov);
            } else {
                uint4 prev = (p4 == 1u) ? srv2.Load4(byte_off) : uav0.Load4(byte_off);
                uint4 ov2 = uint4(asuint(f0 * acc[oi][0] + f1 * asfloat(prev.x)),
                                  asuint(f0 * acc[oi][1] + f1 * asfloat(prev.y)),
                                  asuint(f0 * acc[oi][2] + f1 * asfloat(prev.z)),
                                  asuint(f0 * acc[oi][3] + f1 * asfloat(prev.w)));
                uav0.Store4(byte_off, ov2);
            }
        }
    } else {
        for (uint oi2 = 0u; oi2 < 4u; oi2++) {
            uint gr = row0 + oi2;
            if (gr >= p0) continue;
            for (uint oj = 0u; oj < 4u; oj++) {
                uint gc = col0 + oj;
                if (gc >= p1) continue;
                float v = f0 * acc[oi2][oj];
                if (f1 != 0.0f) v += f1 * ((p4 == 1u) ? r_f32(srv2, gr * p1 + gc) : rw_f32(uav0, gr * p1 + gc));
                w_f32(uav0, gr * p1 + gc, v);
            }
        }
    }
}


[numthreads(16, 16, 1)]
void sgemm_tn_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint row0 = gid.y * 64u + ly * 4u;
    uint col0 = gid.x * 64u + lx * 4u;
    uint tid = ly * 16u + lx;
    bool mn_aligned = ((p0 & 3u) == 0u) && ((p1 & 3u) == 0u) &&
                      ((gid.y * 64u + 64u) <= p0) && ((gid.x * 64u + 64u) <= p1);
    bool k16_aligned = (p2 >= 16u) && ((p2 & 15u) == 0u);

    float acc[4][4];
    [unroll] for (uint i = 0; i < 4; i++) [unroll] for (uint j = 0; j < 4; j++) acc[i][j] = 0.0f;

    if (mn_aligned && k16_aligned) {
        uint ak = tid >> 4u, am4 = (tid & 15u) * 4u;
        uint gam = gid.y * 64u + am4;
        uint gbc = gid.x * 64u + am4;

        uint4 av0 = srv0.Load4((ak * p0 + gam) * 4u);
        s_A[0][ak][am4 + 0u] = asfloat(av0.x);
        s_A[0][ak][am4 + 1u] = asfloat(av0.y);
        s_A[0][ak][am4 + 2u] = asfloat(av0.z);
        s_A[0][ak][am4 + 3u] = asfloat(av0.w);
        uint4 bv0 = srv1.Load4((ak * p1 + gbc) * 4u);
        s_B[0][ak][am4 + 0u] = asfloat(bv0.x);
        s_B[0][ak][am4 + 1u] = asfloat(bv0.y);
        s_B[0][ak][am4 + 2u] = asfloat(bv0.z);
        s_B[0][ak][am4 + 3u] = asfloat(bv0.w);
        GroupMemoryBarrierWithGroupSync();

        uint cur = 0u;
        for (uint k0 = 0u; k0 < p2; k0 += 16u) {
            uint k_next = k0 + 16u;
            bool has_next = (k_next < p2);
            uint4 av_nxt = uint4(0u, 0u, 0u, 0u);
            uint4 bv_nxt = uint4(0u, 0u, 0u, 0u);
            if (has_next) {
                av_nxt = srv0.Load4(((k_next + ak) * p0 + gam) * 4u);
                bv_nxt = srv1.Load4(((k_next + ak) * p1 + gbc) * 4u);
            }
            [unroll]
            for (uint k = 0u; k < 16u; k++) {
                float a0 = s_A[cur][k][ly * 4u + 0u], a1 = s_A[cur][k][ly * 4u + 1u];
                float a2 = s_A[cur][k][ly * 4u + 2u], a3 = s_A[cur][k][ly * 4u + 3u];
                float b0 = s_B[cur][k][lx * 4u + 0u], b1 = s_B[cur][k][lx * 4u + 1u];
                float b2 = s_B[cur][k][lx * 4u + 2u], b3 = s_B[cur][k][lx * 4u + 3u];
                acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
                acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
                acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
                acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
            }
            if (has_next) {
                uint nxt = 1u - cur;
                s_A[nxt][ak][am4 + 0u] = asfloat(av_nxt.x);
                s_A[nxt][ak][am4 + 1u] = asfloat(av_nxt.y);
                s_A[nxt][ak][am4 + 2u] = asfloat(av_nxt.z);
                s_A[nxt][ak][am4 + 3u] = asfloat(av_nxt.w);
                s_B[nxt][ak][am4 + 0u] = asfloat(bv_nxt.x);
                s_B[nxt][ak][am4 + 1u] = asfloat(bv_nxt.y);
                s_B[nxt][ak][am4 + 2u] = asfloat(bv_nxt.z);
                s_B[nxt][ak][am4 + 3u] = asfloat(bv_nxt.w);
                GroupMemoryBarrierWithGroupSync();
                cur = nxt;
            }
        }
    } else {
        for (uint k0 = 0u; k0 < p2; k0 += 16u) {
            for (uint idx = tid; idx < 1024u; idx += 256u) {
                uint ak = idx / 64u, am = idx & 63u;
                uint gak = k0 + ak, gam = gid.y * 64u + am;
                s_A[0][ak][am] = (gak < p2 && gam < p0) ? r_f32(srv0, gak * p0 + gam) : 0.0f;

                uint br = idx / 64u, bc = idx & 63u;
                uint gbr = k0 + br, gbc = gid.x * 64u + bc;
                s_B[0][br][bc] = (gbr < p2 && gbc < p1) ? r_f32(srv1, gbr * p1 + gbc) : 0.0f;
            }
            GroupMemoryBarrierWithGroupSync();
            [unroll]
            for (uint k2 = 0u; k2 < 16u; k2++) {
                float a0 = s_A[0][k2][ly * 4u + 0u], a1 = s_A[0][k2][ly * 4u + 1u];
                float a2 = s_A[0][k2][ly * 4u + 2u], a3 = s_A[0][k2][ly * 4u + 3u];
                float b0 = s_B[0][k2][lx * 4u + 0u], b1 = s_B[0][k2][lx * 4u + 1u];
                float b2 = s_B[0][k2][lx * 4u + 2u], b3 = s_B[0][k2][lx * 4u + 3u];
                acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
                acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
                acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
                acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (((p1 & 3u) == 0u) && ((col0 + 4u) <= p1)) {
        for (uint oi = 0u; oi < 4u; oi++) {
            uint gr = row0 + oi;
            if (gr >= p0) continue;
            uint byte_off = (gr * p1 + col0) * 4u;
            if (f1 == 0.0f) {
                uint4 ov = uint4(asuint(f0 * acc[oi][0]), asuint(f0 * acc[oi][1]),
                                 asuint(f0 * acc[oi][2]), asuint(f0 * acc[oi][3]));
                uav0.Store4(byte_off, ov);
            } else {
                uint4 prev = (p4 == 1u) ? srv2.Load4(byte_off) : uav0.Load4(byte_off);
                uint4 ov2 = uint4(asuint(f0 * acc[oi][0] + f1 * asfloat(prev.x)),
                                  asuint(f0 * acc[oi][1] + f1 * asfloat(prev.y)),
                                  asuint(f0 * acc[oi][2] + f1 * asfloat(prev.z)),
                                  asuint(f0 * acc[oi][3] + f1 * asfloat(prev.w)));
                uav0.Store4(byte_off, ov2);
            }
        }
    } else {
        for (uint oi2 = 0u; oi2 < 4u; oi2++) {
            uint gr = row0 + oi2;
            if (gr >= p0) continue;
            for (uint oj = 0u; oj < 4u; oj++) {
                uint gc = col0 + oj;
                if (gc >= p1) continue;
                float v = f0 * acc[oi2][oj];
                if (f1 != 0.0f) v += f1 * ((p4 == 1u) ? r_f32(srv2, gr * p1 + gc) : rw_f32(uav0, gr * p1 + gc));
                w_f32(uav0, gr * p1 + gc, v);
            }
        }
    }
}

/* 1b. High-AI 128x128 (8x8 register-blocked, double-buffered BK=8, float4 LDS reads) SGEMM
 *     Precondition: (M & 3) == 0, (N & 3) == 0, (K & 7) == 0, K >= 8 */
groupshared float  s_A8[2][8][132];
groupshared float  s_B8_nt[2][8][132];
groupshared float4 s_A8_4[2][8][33];
groupshared float4 s_B8_4[2][8][33];

#pragma warning(disable : 4714)
[numthreads(16, 16, 1)]
void sgemm_nn_128_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint tid = ly * 16u + lx;
    uint row0 = gid.y * 128u + ly * 4u;
    uint row1 = row0 + 64u;
    uint col0 = gid.x * 128u + lx * 4u;
    uint col1 = col0 + 64u;

    float acc[8][8];
    [unroll] for (uint ai = 0u; ai < 8u; ai++) [unroll] for (uint aj = 0u; aj < 8u; aj++) acc[ai][aj] = 0.0f;

    uint ar  = tid >> 1u;
    uint ak  = (tid & 1u) * 4u;
    uint gr  = gid.y * 128u + ar;
    bool gr_ok = (gr < p0);

    uint bk  = tid >> 5u;
    uint bc4 = tid & 31u;
    uint gbc = gid.x * 128u + bc4 * 4u;
    bool gbc_ok = (gbc + 4u <= p1);

    uint4 av0 = gr_ok  ? srv0.Load4((gr * p2 + ak) * 4u)       : uint4(0u, 0u, 0u, 0u);
    uint4 bv0 = gbc_ok ? srv1.Load4((bk * p1 + gbc) * 4u)      : uint4(0u, 0u, 0u, 0u);
    s_A8[0][ak + 0u][ar] = asfloat(av0.x); s_A8[0][ak + 1u][ar] = asfloat(av0.y);
    s_A8[0][ak + 2u][ar] = asfloat(av0.z); s_A8[0][ak + 3u][ar] = asfloat(av0.w);
    s_B8_4[0][bk][bc4] = asfloat(bv0);
    GroupMemoryBarrierWithGroupSync();

    uint cur = 0u;
    for (uint k0 = 0u; k0 < p2; k0 += 8u) {
        uint k_next = k0 + 8u;
        bool has_next = (k_next < p2);
        uint4 av_nxt = uint4(0u, 0u, 0u, 0u);
        uint4 bv_nxt = uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (gr_ok)  av_nxt = srv0.Load4((gr * p2 + k_next + ak) * 4u);
            if (gbc_ok) bv_nxt = srv1.Load4(((k_next + bk) * p1 + gbc) * 4u);
        }
        [unroll]
        for (uint kk = 0u; kk < 8u; kk++) {
            float a[8];
            [unroll] for (uint p = 0u; p < 4u; p++) {
                a[p]      = s_A8[cur][kk][ly * 4u + p];
                a[p + 4u] = s_A8[cur][kk][ly * 4u + 64u + p];
            }
            float4 b4_0 = s_B8_4[cur][kk][lx];
            float4 b4_1 = s_B8_4[cur][kk][lx + 16u];
            [unroll] for (uint m0 = 0u; m0 < 8u; m0++) {
                float am = a[m0];
                acc[m0][0] += am * b4_0.x; acc[m0][1] += am * b4_0.y; acc[m0][2] += am * b4_0.z; acc[m0][3] += am * b4_0.w;
                acc[m0][4] += am * b4_1.x; acc[m0][5] += am * b4_1.y; acc[m0][6] += am * b4_1.z; acc[m0][7] += am * b4_1.w;
            }
        }
        if (has_next) {
            uint nxt = 1u - cur;
            s_A8[nxt][ak + 0u][ar] = asfloat(av_nxt.x); s_A8[nxt][ak + 1u][ar] = asfloat(av_nxt.y);
            s_A8[nxt][ak + 2u][ar] = asfloat(av_nxt.z); s_A8[nxt][ak + 3u][ar] = asfloat(av_nxt.w);
            s_B8_4[nxt][bk][bc4] = asfloat(bv_nxt);
            GroupMemoryBarrierWithGroupSync();
            cur = nxt;
        }
    }

    for (uint qy = 0u; qy < 2u; qy++) {
        uint rbase = (qy == 0u) ? row0 : row1;
        for (uint oi = 0u; oi < 4u; oi++) {
            uint r = rbase + oi;
            if (r >= p0) continue;
            uint ridx = qy * 4u + oi;
            if (col0 + 4u <= p1) {
                uint byte_off = (r * p1 + col0) * 4u;
                if (f1 == 0.0f) {
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0]), asuint(f0 * acc[ridx][1]),
                                                asuint(f0 * acc[ridx][2]), asuint(f0 * acc[ridx][3])));
                } else {
                    uint4 prev = uav0.Load4(byte_off);
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0] + f1 * asfloat(prev.x)),
                                                asuint(f0 * acc[ridx][1] + f1 * asfloat(prev.y)),
                                                asuint(f0 * acc[ridx][2] + f1 * asfloat(prev.z)),
                                                asuint(f0 * acc[ridx][3] + f1 * asfloat(prev.w))));
                }
            }
            if (col1 + 4u <= p1) {
                uint byte_off2 = (r * p1 + col1) * 4u;
                if (f1 == 0.0f) {
                    uav0.Store4(byte_off2, uint4(asuint(f0 * acc[ridx][4]), asuint(f0 * acc[ridx][5]),
                                                 asuint(f0 * acc[ridx][6]), asuint(f0 * acc[ridx][7])));
                } else {
                    uint4 prev2 = uav0.Load4(byte_off2);
                    uav0.Store4(byte_off2, uint4(asuint(f0 * acc[ridx][4] + f1 * asfloat(prev2.x)),
                                                 asuint(f0 * acc[ridx][5] + f1 * asfloat(prev2.y)),
                                                 asuint(f0 * acc[ridx][6] + f1 * asfloat(prev2.z)),
                                                 asuint(f0 * acc[ridx][7] + f1 * asfloat(prev2.w))));
                }
            }
        }
    }
}

#pragma warning(disable : 4714)
[numthreads(16, 16, 1)]
void sgemm_nt_128_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint tid = ly * 16u + lx;
    uint row0 = gid.y * 128u + ly * 4u;
    uint row1 = row0 + 64u;
    uint col0 = gid.x * 128u + lx * 4u;
    uint col1 = col0 + 64u;

    float acc[8][8];
    [unroll] for (uint ai = 0u; ai < 8u; ai++) [unroll] for (uint aj = 0u; aj < 8u; aj++) acc[ai][aj] = 0.0f;

    uint ar  = tid >> 1u;
    uint ak  = (tid & 1u) * 4u;
    uint gr  = gid.y * 128u + ar;
    uint gbn = gid.x * 128u + ar;
    bool gr_ok  = (gr < p0);
    bool gbn_ok = (gbn < p1);

    uint4 av0 = gr_ok  ? srv0.Load4((gr * p2 + ak) * 4u)  : uint4(0u, 0u, 0u, 0u);
    uint4 bv0 = gbn_ok ? srv1.Load4((gbn * p2 + ak) * 4u) : uint4(0u, 0u, 0u, 0u);
    s_A8[0][ak + 0u][ar] = asfloat(av0.x); s_A8[0][ak + 1u][ar] = asfloat(av0.y);
    s_A8[0][ak + 2u][ar] = asfloat(av0.z); s_A8[0][ak + 3u][ar] = asfloat(av0.w);
    s_B8_nt[0][ak + 0u][ar] = asfloat(bv0.x); s_B8_nt[0][ak + 1u][ar] = asfloat(bv0.y);
    s_B8_nt[0][ak + 2u][ar] = asfloat(bv0.z); s_B8_nt[0][ak + 3u][ar] = asfloat(bv0.w);
    GroupMemoryBarrierWithGroupSync();

    uint cur = 0u;
    for (uint k0 = 0u; k0 < p2; k0 += 8u) {
        uint k_next = k0 + 8u;
        bool has_next = (k_next < p2);
        uint4 av_nxt = uint4(0u, 0u, 0u, 0u);
        uint4 bv_nxt = uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (gr_ok)  av_nxt = srv0.Load4((gr * p2 + k_next + ak) * 4u);
            if (gbn_ok) bv_nxt = srv1.Load4((gbn * p2 + k_next + ak) * 4u);
        }
        [unroll]
        for (uint kk = 0u; kk < 8u; kk++) {
            float a[8], b[8];
            [unroll] for (uint p = 0u; p < 4u; p++) {
                a[p]      = s_A8[cur][kk][ly * 4u + p];
                a[p + 4u] = s_A8[cur][kk][ly * 4u + 64u + p];
                b[p]      = s_B8_nt[cur][kk][lx * 4u + p];
                b[p + 4u] = s_B8_nt[cur][kk][lx * 4u + 64u + p];
            }
            [unroll] for (uint m0 = 0u; m0 < 8u; m0++) {
                [unroll] for (uint n0 = 0u; n0 < 8u; n0++) {
                    acc[m0][n0] += a[m0] * b[n0];
                }
            }
        }
        if (has_next) {
            uint nxt = 1u - cur;
            s_A8[nxt][ak + 0u][ar] = asfloat(av_nxt.x); s_A8[nxt][ak + 1u][ar] = asfloat(av_nxt.y);
            s_A8[nxt][ak + 2u][ar] = asfloat(av_nxt.z); s_A8[nxt][ak + 3u][ar] = asfloat(av_nxt.w);
            s_B8_nt[nxt][ak + 0u][ar] = asfloat(bv_nxt.x); s_B8_nt[nxt][ak + 1u][ar] = asfloat(bv_nxt.y);
            s_B8_nt[nxt][ak + 2u][ar] = asfloat(bv_nxt.z); s_B8_nt[nxt][ak + 3u][ar] = asfloat(bv_nxt.w);
            GroupMemoryBarrierWithGroupSync();
            cur = nxt;
        }
    }

    for (uint qy = 0u; qy < 2u; qy++) {
        uint rbase = (qy == 0u) ? row0 : row1;
        for (uint oi = 0u; oi < 4u; oi++) {
            uint r = rbase + oi;
            if (r >= p0) continue;
            uint ridx = qy * 4u + oi;
            if (col0 + 4u <= p1) {
                uint byte_off = (r * p1 + col0) * 4u;
                if (f1 == 0.0f) {
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0]), asuint(f0 * acc[ridx][1]),
                                                asuint(f0 * acc[ridx][2]), asuint(f0 * acc[ridx][3])));
                } else {
                    uint4 prev = (p4 == 1u) ? srv2.Load4(byte_off) : uav0.Load4(byte_off);
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0] + f1 * asfloat(prev.x)),
                                                asuint(f0 * acc[ridx][1] + f1 * asfloat(prev.y)),
                                                asuint(f0 * acc[ridx][2] + f1 * asfloat(prev.z)),
                                                asuint(f0 * acc[ridx][3] + f1 * asfloat(prev.w))));
                }
            }
            if (col1 + 4u <= p1) {
                uint byte_off2 = (r * p1 + col1) * 4u;
                if (f1 == 0.0f) {
                    uav0.Store4(byte_off2, uint4(asuint(f0 * acc[ridx][4]), asuint(f0 * acc[ridx][5]),
                                                 asuint(f0 * acc[ridx][6]), asuint(f0 * acc[ridx][7])));
                } else {
                    uint4 prev2 = (p4 == 1u) ? srv2.Load4(byte_off2) : uav0.Load4(byte_off2);
                    uav0.Store4(byte_off2, uint4(asuint(f0 * acc[ridx][4] + f1 * asfloat(prev2.x)),
                                                 asuint(f0 * acc[ridx][5] + f1 * asfloat(prev2.y)),
                                                 asuint(f0 * acc[ridx][6] + f1 * asfloat(prev2.z)),
                                                 asuint(f0 * acc[ridx][7] + f1 * asfloat(prev2.w))));
                }
            }
        }
    }
}

#pragma warning(disable : 4714)
[numthreads(16, 16, 1)]
void sgemm_tn_128_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint tid = ly * 16u + lx;
    uint row0 = gid.y * 128u + ly * 4u;
    uint row1 = row0 + 64u;
    uint col0 = gid.x * 128u + lx * 4u;
    uint col1 = col0 + 64u;

    float acc[8][8];
    [unroll] for (uint ai = 0u; ai < 8u; ai++) [unroll] for (uint aj = 0u; aj < 8u; aj++) acc[ai][aj] = 0.0f;

    uint bk  = tid >> 5u;
    uint bc4 = tid & 31u;
    uint bc  = bc4 * 4u;
    uint gar = gid.y * 128u + bc;
    uint gbc = gid.x * 128u + bc;
    bool gar_ok = (gar + 4u <= p0);
    bool gbc_ok = (gbc + 4u <= p1);

    uint4 av0 = gar_ok ? srv0.Load4((bk * p0 + gar) * 4u) : uint4(0u, 0u, 0u, 0u);
    uint4 bv0 = gbc_ok ? srv1.Load4((bk * p1 + gbc) * 4u) : uint4(0u, 0u, 0u, 0u);
    s_A8_4[0][bk][bc4] = asfloat(av0);
    s_B8_4[0][bk][bc4] = asfloat(bv0);
    GroupMemoryBarrierWithGroupSync();

    uint cur = 0u;
    for (uint k0 = 0u; k0 < p2; k0 += 8u) {
        uint k_next = k0 + 8u;
        bool has_next = (k_next < p2);
        uint4 av_nxt = uint4(0u, 0u, 0u, 0u);
        uint4 bv_nxt = uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (gar_ok) av_nxt = srv0.Load4(((k_next + bk) * p0 + gar) * 4u);
            if (gbc_ok) bv_nxt = srv1.Load4(((k_next + bk) * p1 + gbc) * 4u);
        }
        [unroll]
        for (uint kk = 0u; kk < 8u; kk++) {
            float4 a4_0 = s_A8_4[cur][kk][ly];
            float4 a4_1 = s_A8_4[cur][kk][ly + 16u];
            float4 b4_0 = s_B8_4[cur][kk][lx];
            float4 b4_1 = s_B8_4[cur][kk][lx + 16u];
            acc[0][0] += a4_0.x * b4_0.x; acc[0][1] += a4_0.x * b4_0.y; acc[0][2] += a4_0.x * b4_0.z; acc[0][3] += a4_0.x * b4_0.w;
            acc[0][4] += a4_0.x * b4_1.x; acc[0][5] += a4_0.x * b4_1.y; acc[0][6] += a4_0.x * b4_1.z; acc[0][7] += a4_0.x * b4_1.w;
            acc[1][0] += a4_0.y * b4_0.x; acc[1][1] += a4_0.y * b4_0.y; acc[1][2] += a4_0.y * b4_0.z; acc[1][3] += a4_0.y * b4_0.w;
            acc[1][4] += a4_0.y * b4_1.x; acc[1][5] += a4_0.y * b4_1.y; acc[1][6] += a4_0.y * b4_1.z; acc[1][7] += a4_0.y * b4_1.w;
            acc[2][0] += a4_0.z * b4_0.x; acc[2][1] += a4_0.z * b4_0.y; acc[2][2] += a4_0.z * b4_0.z; acc[2][3] += a4_0.z * b4_0.w;
            acc[2][4] += a4_0.z * b4_1.x; acc[2][5] += a4_0.z * b4_1.y; acc[2][6] += a4_0.z * b4_1.z; acc[2][7] += a4_0.z * b4_1.w;
            acc[3][0] += a4_0.w * b4_0.x; acc[3][1] += a4_0.w * b4_0.y; acc[3][2] += a4_0.w * b4_0.z; acc[3][3] += a4_0.w * b4_0.w;
            acc[3][4] += a4_0.w * b4_1.x; acc[3][5] += a4_0.w * b4_1.y; acc[3][6] += a4_0.w * b4_1.z; acc[3][7] += a4_0.w * b4_1.w;
            acc[4][0] += a4_1.x * b4_0.x; acc[4][1] += a4_1.x * b4_0.y; acc[4][2] += a4_1.x * b4_0.z; acc[4][3] += a4_1.x * b4_0.w;
            acc[4][4] += a4_1.x * b4_1.x; acc[4][5] += a4_1.x * b4_1.y; acc[4][6] += a4_1.x * b4_1.z; acc[4][7] += a4_1.x * b4_1.w;
            acc[5][0] += a4_1.y * b4_0.x; acc[5][1] += a4_1.y * b4_0.y; acc[5][2] += a4_1.y * b4_0.z; acc[5][3] += a4_1.y * b4_0.w;
            acc[5][4] += a4_1.y * b4_1.x; acc[5][5] += a4_1.y * b4_1.y; acc[5][6] += a4_1.y * b4_1.z; acc[5][7] += a4_1.y * b4_1.w;
            acc[6][0] += a4_1.z * b4_0.x; acc[6][1] += a4_1.z * b4_0.y; acc[6][2] += a4_1.z * b4_0.z; acc[6][3] += a4_1.z * b4_0.w;
            acc[6][4] += a4_1.z * b4_1.x; acc[6][5] += a4_1.z * b4_1.y; acc[6][6] += a4_1.z * b4_1.z; acc[6][7] += a4_1.z * b4_1.w;
            acc[7][0] += a4_1.w * b4_0.x; acc[7][1] += a4_1.w * b4_0.y; acc[7][2] += a4_1.w * b4_0.z; acc[7][3] += a4_1.w * b4_0.w;
            acc[7][4] += a4_1.w * b4_1.x; acc[7][5] += a4_1.w * b4_1.y; acc[7][6] += a4_1.w * b4_1.z; acc[7][7] += a4_1.w * b4_1.w;
        }
        if (has_next) {
            uint nxt = 1u - cur;
            s_A8_4[nxt][bk][bc4] = asfloat(av_nxt);
            s_B8_4[nxt][bk][bc4] = asfloat(bv_nxt);
            GroupMemoryBarrierWithGroupSync();
            cur = nxt;
        }
    }

    for (uint qy = 0u; qy < 2u; qy++) {
        uint rbase = (qy == 0u) ? row0 : row1;
        for (uint oi = 0u; oi < 4u; oi++) {
            uint r = rbase + oi;
            if (r >= p0) continue;
            uint ridx = qy * 4u + oi;
            if (col0 + 4u <= p1) {
                uint byte_off = (r * p1 + col0) * 4u;
                if (f1 == 0.0f) {
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0]), asuint(f0 * acc[ridx][1]),
                                                asuint(f0 * acc[ridx][2]), asuint(f0 * acc[ridx][3])));
                } else {
                    uint4 prev = uav0.Load4(byte_off);
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0] + f1 * asfloat(prev.x)),
                                                asuint(f0 * acc[ridx][1] + f1 * asfloat(prev.y)),
                                                asuint(f0 * acc[ridx][2] + f1 * asfloat(prev.z)),
                                                asuint(f0 * acc[ridx][3] + f1 * asfloat(prev.w))));
                }
            }
            if (col1 + 4u <= p1) {
                uint byte_off2 = (r * p1 + col1) * 4u;
                if (f1 == 0.0f) {
                    uav0.Store4(byte_off2, uint4(asuint(f0 * acc[ridx][4]), asuint(f0 * acc[ridx][5]),
                                                 asuint(f0 * acc[ridx][6]), asuint(f0 * acc[ridx][7])));
                } else {
                    uint4 prev2 = uav0.Load4(byte_off2);
                    uav0.Store4(byte_off2, uint4(asuint(f0 * acc[ridx][4] + f1 * asfloat(prev2.x)),
                                                 asuint(f0 * acc[ridx][5] + f1 * asfloat(prev2.y)),
                                                 asuint(f0 * acc[ridx][6] + f1 * asfloat(prev2.z)),
                                                 asuint(f0 * acc[ridx][7] + f1 * asfloat(prev2.w))));
                }
            }
        }
    }
}

/* 1c. High-Occupancy 128x64 (8x4 register-blocked, single-buffered BK=16 with register prefetch) SGEMM
 *     Precondition: (M & 3) == 0, (N & 3) == 0, (K & 15) == 0, K >= 16 */
groupshared float  s_A16[16][130];
groupshared float  s_B16_nt[16][66];
groupshared float4 s_A16_4[16][33];
groupshared float4 s_B16_4[16][17];

#pragma warning(disable : 4714)
[numthreads(16, 16, 1)]
void sgemm_nn_128x64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint tid = ly * 16u + lx;
    uint row0 = gid.y * 128u + ly * 4u;
    uint row1 = row0 + 64u;
    uint col0 = gid.x * 64u + lx * 4u;

    float acc[8][4];
    [unroll] for (uint ai = 0u; ai < 8u; ai++) [unroll] for (uint aj = 0u; aj < 4u; aj++) acc[ai][aj] = 0.0f;

    uint ar = tid >> 2u;
    uint ak = (tid & 3u) * 4u;
    uint gr0 = gid.y * 128u + ar;
    uint gr1 = gr0 + 64u;
    bool gr0_ok = (gr0 < p0);
    bool gr1_ok = (gr1 < p0);

    uint bk = tid >> 4u;
    uint bc4 = tid & 15u;
    uint gbc = gid.x * 64u + bc4 * 4u;
    bool gbc_ok = (gbc + 4u <= p1);

    uint4 av0 = gr0_ok ? srv0.Load4((gr0 * p2 + ak) * 4u) : uint4(0u, 0u, 0u, 0u);
    uint4 av1 = gr1_ok ? srv0.Load4((gr1 * p2 + ak) * 4u) : uint4(0u, 0u, 0u, 0u);
    uint4 bv0 = gbc_ok ? srv1.Load4((bk * p1 + gbc) * 4u) : uint4(0u, 0u, 0u, 0u);
    s_A16[ak + 0u][ar] = asfloat(av0.x); s_A16[ak + 1u][ar] = asfloat(av0.y);
    s_A16[ak + 2u][ar] = asfloat(av0.z); s_A16[ak + 3u][ar] = asfloat(av0.w);
    s_A16[ak + 0u][ar + 64u] = asfloat(av1.x); s_A16[ak + 1u][ar + 64u] = asfloat(av1.y);
    s_A16[ak + 2u][ar + 64u] = asfloat(av1.z); s_A16[ak + 3u][ar + 64u] = asfloat(av1.w);
    s_B16_4[bk][bc4] = asfloat(bv0);
    GroupMemoryBarrierWithGroupSync();

    for (uint k0 = 0u; k0 < p2; k0 += 16u) {
        uint k_next = k0 + 16u;
        bool has_next = (k_next < p2);
        uint4 av_nxt0 = uint4(0u, 0u, 0u, 0u);
        uint4 av_nxt1 = uint4(0u, 0u, 0u, 0u);
        uint4 bv_nxt  = uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (gr0_ok) av_nxt0 = srv0.Load4((gr0 * p2 + k_next + ak) * 4u);
            if (gr1_ok) av_nxt1 = srv0.Load4((gr1 * p2 + k_next + ak) * 4u);
            if (gbc_ok) bv_nxt  = srv1.Load4(((k_next + bk) * p1 + gbc) * 4u);
        }
        [unroll]
        for (uint kk = 0u; kk < 16u; kk++) {
            float a[8];
            [unroll] for (uint p = 0u; p < 4u; p++) {
                a[p]      = s_A16[kk][ly * 4u + p];
                a[p + 4u] = s_A16[kk][ly * 4u + 64u + p];
            }
            float4 b4 = s_B16_4[kk][lx];
            [unroll] for (uint m0 = 0u; m0 < 8u; m0++) {
                float am = a[m0];
                acc[m0][0] += am * b4.x;
                acc[m0][1] += am * b4.y;
                acc[m0][2] += am * b4.z;
                acc[m0][3] += am * b4.w;
            }
        }
        if (has_next) {
            GroupMemoryBarrierWithGroupSync();
            s_A16[ak + 0u][ar] = asfloat(av_nxt0.x); s_A16[ak + 1u][ar] = asfloat(av_nxt0.y);
            s_A16[ak + 2u][ar] = asfloat(av_nxt0.z); s_A16[ak + 3u][ar] = asfloat(av_nxt0.w);
            s_A16[ak + 0u][ar + 64u] = asfloat(av_nxt1.x); s_A16[ak + 1u][ar + 64u] = asfloat(av_nxt1.y);
            s_A16[ak + 2u][ar + 64u] = asfloat(av_nxt1.z); s_A16[ak + 3u][ar + 64u] = asfloat(av_nxt1.w);
            s_B16_4[bk][bc4] = asfloat(bv_nxt);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (col0 + 4u <= p1) {
        for (uint qy = 0u; qy < 2u; qy++) {
            uint rbase = (qy == 0u) ? row0 : row1;
            for (uint oi = 0u; oi < 4u; oi++) {
                uint r = rbase + oi;
                if (r >= p0) continue;
                uint ridx = qy * 4u + oi;
                uint byte_off = (r * p1 + col0) * 4u;
                if (f1 == 0.0f) {
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0]), asuint(f0 * acc[ridx][1]),
                                                asuint(f0 * acc[ridx][2]), asuint(f0 * acc[ridx][3])));
                } else {
                    uint4 prev = uav0.Load4(byte_off);
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0] + f1 * asfloat(prev.x)),
                                                asuint(f0 * acc[ridx][1] + f1 * asfloat(prev.y)),
                                                asuint(f0 * acc[ridx][2] + f1 * asfloat(prev.z)),
                                                asuint(f0 * acc[ridx][3] + f1 * asfloat(prev.w))));
                }
            }
        }
    }
}

#pragma warning(disable : 4714)
[numthreads(16, 16, 1)]
void sgemm_nt_128x64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint tid = ly * 16u + lx;
    uint row0 = gid.y * 128u + ly * 4u;
    uint row1 = row0 + 64u;
    uint col0 = gid.x * 64u + lx * 4u;

    float acc[8][4];
    [unroll] for (uint ai = 0u; ai < 8u; ai++) [unroll] for (uint aj = 0u; aj < 4u; aj++) acc[ai][aj] = 0.0f;

    uint ar = tid >> 2u;
    uint ak = (tid & 3u) * 4u;
    uint gr0 = gid.y * 128u + ar;
    uint gr1 = gr0 + 64u;
    uint gbn = gid.x * 64u + ar;
    bool gr0_ok = (gr0 < p0);
    bool gr1_ok = (gr1 < p0);
    bool gbn_ok = (gbn < p1);

    uint4 av0 = gr0_ok ? srv0.Load4((gr0 * p2 + ak) * 4u) : uint4(0u, 0u, 0u, 0u);
    uint4 av1 = gr1_ok ? srv0.Load4((gr1 * p2 + ak) * 4u) : uint4(0u, 0u, 0u, 0u);
    uint4 bv0 = gbn_ok ? srv1.Load4((gbn * p2 + ak) * 4u) : uint4(0u, 0u, 0u, 0u);
    s_A16[ak + 0u][ar] = asfloat(av0.x); s_A16[ak + 1u][ar] = asfloat(av0.y);
    s_A16[ak + 2u][ar] = asfloat(av0.z); s_A16[ak + 3u][ar] = asfloat(av0.w);
    s_A16[ak + 0u][ar + 64u] = asfloat(av1.x); s_A16[ak + 1u][ar + 64u] = asfloat(av1.y);
    s_A16[ak + 2u][ar + 64u] = asfloat(av1.z); s_A16[ak + 3u][ar + 64u] = asfloat(av1.w);
    s_B16_nt[ak + 0u][ar] = asfloat(bv0.x); s_B16_nt[ak + 1u][ar] = asfloat(bv0.y);
    s_B16_nt[ak + 2u][ar] = asfloat(bv0.z); s_B16_nt[ak + 3u][ar] = asfloat(bv0.w);
    GroupMemoryBarrierWithGroupSync();

    for (uint k0 = 0u; k0 < p2; k0 += 16u) {
        uint k_next = k0 + 16u;
        bool has_next = (k_next < p2);
        uint4 av_nxt0 = uint4(0u, 0u, 0u, 0u);
        uint4 av_nxt1 = uint4(0u, 0u, 0u, 0u);
        uint4 bv_nxt  = uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (gr0_ok) av_nxt0 = srv0.Load4((gr0 * p2 + k_next + ak) * 4u);
            if (gr1_ok) av_nxt1 = srv0.Load4((gr1 * p2 + k_next + ak) * 4u);
            if (gbn_ok) bv_nxt  = srv1.Load4((gbn * p2 + k_next + ak) * 4u);
        }
        [unroll]
        for (uint kk = 0u; kk < 16u; kk++) {
            float a[8], b[4];
            [unroll] for (uint p = 0u; p < 4u; p++) {
                a[p]      = s_A16[kk][ly * 4u + p];
                a[p + 4u] = s_A16[kk][ly * 4u + 64u + p];
                b[p]      = s_B16_nt[kk][lx * 4u + p];
            }
            [unroll] for (uint m0 = 0u; m0 < 8u; m0++) {
                float am = a[m0];
                acc[m0][0] += am * b[0];
                acc[m0][1] += am * b[1];
                acc[m0][2] += am * b[2];
                acc[m0][3] += am * b[3];
            }
        }
        if (has_next) {
            GroupMemoryBarrierWithGroupSync();
            s_A16[ak + 0u][ar] = asfloat(av_nxt0.x); s_A16[ak + 1u][ar] = asfloat(av_nxt0.y);
            s_A16[ak + 2u][ar] = asfloat(av_nxt0.z); s_A16[ak + 3u][ar] = asfloat(av_nxt0.w);
            s_A16[ak + 0u][ar + 64u] = asfloat(av_nxt1.x); s_A16[ak + 1u][ar + 64u] = asfloat(av_nxt1.y);
            s_A16[ak + 2u][ar + 64u] = asfloat(av_nxt1.z); s_A16[ak + 3u][ar + 64u] = asfloat(av_nxt1.w);
            s_B16_nt[ak + 0u][ar] = asfloat(bv_nxt.x); s_B16_nt[ak + 1u][ar] = asfloat(bv_nxt.y);
            s_B16_nt[ak + 2u][ar] = asfloat(bv_nxt.z); s_B16_nt[ak + 3u][ar] = asfloat(bv_nxt.w);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (col0 + 4u <= p1) {
        for (uint qy = 0u; qy < 2u; qy++) {
            uint rbase = (qy == 0u) ? row0 : row1;
            for (uint oi = 0u; oi < 4u; oi++) {
                uint r = rbase + oi;
                if (r >= p0) continue;
                uint ridx = qy * 4u + oi;
                uint byte_off = (r * p1 + col0) * 4u;
                if (f1 == 0.0f) {
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0]), asuint(f0 * acc[ridx][1]),
                                                asuint(f0 * acc[ridx][2]), asuint(f0 * acc[ridx][3])));
                } else {
                    uint4 prev = (p4 == 1u) ? srv2.Load4(byte_off) : uav0.Load4(byte_off);
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0] + f1 * asfloat(prev.x)),
                                                asuint(f0 * acc[ridx][1] + f1 * asfloat(prev.y)),
                                                asuint(f0 * acc[ridx][2] + f1 * asfloat(prev.z)),
                                                asuint(f0 * acc[ridx][3] + f1 * asfloat(prev.w))));
                }
            }
        }
    }
}

#pragma warning(disable : 4714)
[numthreads(16, 16, 1)]
void sgemm_tn_128x64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint tid = ly * 16u + lx;
    uint row0 = gid.y * 128u + ly * 4u;
    uint row1 = row0 + 64u;
    uint col0 = gid.x * 64u + lx * 4u;

    float acc[8][4];
    [unroll] for (uint ai = 0u; ai < 8u; ai++) [unroll] for (uint aj = 0u; aj < 4u; aj++) acc[ai][aj] = 0.0f;

    uint ak = tid >> 4u;
    uint ac4 = tid & 15u;
    uint gar0 = gid.y * 128u + ac4 * 4u;
    uint gar1 = gar0 + 64u;
    uint gbc  = gid.x * 64u  + ac4 * 4u;
    bool gar0_ok = (gar0 + 4u <= p0);
    bool gar1_ok = (gar1 + 4u <= p0);
    bool gbc_ok  = (gbc  + 4u <= p1);

    uint4 av0 = gar0_ok ? srv0.Load4((ak * p0 + gar0) * 4u) : uint4(0u, 0u, 0u, 0u);
    uint4 av1 = gar1_ok ? srv0.Load4((ak * p0 + gar1) * 4u) : uint4(0u, 0u, 0u, 0u);
    uint4 bv0 = gbc_ok  ? srv1.Load4((ak * p1 + gbc) * 4u)  : uint4(0u, 0u, 0u, 0u);
    s_A16_4[ak][ac4]       = asfloat(av0);
    s_A16_4[ak][ac4 + 16u] = asfloat(av1);
    s_B16_4[ak][ac4]       = asfloat(bv0);
    GroupMemoryBarrierWithGroupSync();

    for (uint k0 = 0u; k0 < p2; k0 += 16u) {
        uint k_next = k0 + 16u;
        bool has_next = (k_next < p2);
        uint4 av_nxt0 = uint4(0u, 0u, 0u, 0u);
        uint4 av_nxt1 = uint4(0u, 0u, 0u, 0u);
        uint4 bv_nxt  = uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (gar0_ok) av_nxt0 = srv0.Load4(((k_next + ak) * p0 + gar0) * 4u);
            if (gar1_ok) av_nxt1 = srv0.Load4(((k_next + ak) * p0 + gar1) * 4u);
            if (gbc_ok)  bv_nxt  = srv1.Load4(((k_next + ak) * p1 + gbc) * 4u);
        }
        [unroll]
        for (uint kk = 0u; kk < 16u; kk++) {
            float4 a4_0 = s_A16_4[kk][ly];
            float4 a4_1 = s_A16_4[kk][ly + 16u];
            float4 b4   = s_B16_4[kk][lx];
            acc[0][0] += a4_0.x * b4.x; acc[0][1] += a4_0.x * b4.y; acc[0][2] += a4_0.x * b4.z; acc[0][3] += a4_0.x * b4.w;
            acc[1][0] += a4_0.y * b4.x; acc[1][1] += a4_0.y * b4.y; acc[1][2] += a4_0.y * b4.z; acc[1][3] += a4_0.y * b4.w;
            acc[2][0] += a4_0.z * b4.x; acc[2][1] += a4_0.z * b4.y; acc[2][2] += a4_0.z * b4.z; acc[2][3] += a4_0.z * b4.w;
            acc[3][0] += a4_0.w * b4.x; acc[3][1] += a4_0.w * b4.y; acc[3][2] += a4_0.w * b4.z; acc[3][3] += a4_0.w * b4.w;
            acc[4][0] += a4_1.x * b4.x; acc[4][1] += a4_1.x * b4.y; acc[4][2] += a4_1.x * b4.z; acc[4][3] += a4_1.x * b4.w;
            acc[5][0] += a4_1.y * b4.x; acc[5][1] += a4_1.y * b4.y; acc[5][2] += a4_1.y * b4.z; acc[5][3] += a4_1.y * b4.w;
            acc[6][0] += a4_1.z * b4.x; acc[6][1] += a4_1.z * b4.y; acc[6][2] += a4_1.z * b4.z; acc[6][3] += a4_1.z * b4.w;
            acc[7][0] += a4_1.w * b4.x; acc[7][1] += a4_1.w * b4.y; acc[7][2] += a4_1.w * b4.z; acc[7][3] += a4_1.w * b4.w;
        }
        if (has_next) {
            GroupMemoryBarrierWithGroupSync();
            s_A16_4[ak][ac4]       = asfloat(av_nxt0);
            s_A16_4[ak][ac4 + 16u] = asfloat(av_nxt1);
            s_B16_4[ak][ac4]       = asfloat(bv_nxt);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (col0 + 4u <= p1) {
        for (uint qy = 0u; qy < 2u; qy++) {
            uint rbase = (qy == 0u) ? row0 : row1;
            for (uint oi = 0u; oi < 4u; oi++) {
                uint r = rbase + oi;
                if (r >= p0) continue;
                uint ridx = qy * 4u + oi;
                uint byte_off = (r * p1 + col0) * 4u;
                if (f1 == 0.0f) {
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0]), asuint(f0 * acc[ridx][1]),
                                                asuint(f0 * acc[ridx][2]), asuint(f0 * acc[ridx][3])));
                } else {
                    uint4 prev = uav0.Load4(byte_off);
                    uav0.Store4(byte_off, uint4(asuint(f0 * acc[ridx][0] + f1 * asfloat(prev.x)),
                                                asuint(f0 * acc[ridx][1] + f1 * asfloat(prev.y)),
                                                asuint(f0 * acc[ridx][2] + f1 * asfloat(prev.z)),
                                                asuint(f0 * acc[ridx][3] + f1 * asfloat(prev.w))));
                }
            }
        }
    }
}

/* 2. BitNet b1.58 STE Quantize: p0=rows, p1=cols. srv0=W_master, uav0=W_q */
groupshared float s_red256[256];
groupshared float s_red64[64];
[numthreads(256, 1, 1)]
void quantize_ste_t158_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    uint lid = gtid.x;
    if (row >= p0) return;

    uint base = row * p1;
    if ((p1 & 3u) == 0u && (p1 >> 2u) <= 512u) {
        uint n4 = p1 >> 2u;
        float4 w0 = (lid < n4) ? asfloat(srv0.Load4((base + lid * 4u) * 4u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 w1 = (lid + 256u < n4) ? asfloat(srv0.Load4((base + (lid + 256u) * 4u) * 4u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a0 = abs(w0), a1 = abs(w1);
        s_red256[lid] = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid < s) s_red256[lid] += s_red256[lid + s];
            GroupMemoryBarrierWithGroupSync();
        }
        float mean_abs = s_red256[0] / (float)p1;
        float inv = (mean_abs > 1e-8f) ? (1.0f / mean_abs) : 0.0f;
        if (lid < n4) {
            float4 q0 = clamp(round(w0 * inv), -1.0f, 1.0f) * mean_abs;
            uav0.Store4((base + lid * 4u) * 4u, asuint(q0));
        }
        if (lid + 256u < n4) {
            float4 q1 = clamp(round(w1 * inv), -1.0f, 1.0f) * mean_abs;
            uav0.Store4((base + (lid + 256u) * 4u) * 4u, asuint(q1));
        }
    } else {
        float sum_abs = 0.0f;
        for (uint c = lid; c < p1; c += 256u) {
            sum_abs += abs(r_f32(srv0, base + c));
        }
        s_red256[lid] = sum_abs;
        GroupMemoryBarrierWithGroupSync();
        for (uint s2 = 128u; s2 > 0u; s2 >>= 1u) {
            if (lid < s2) s_red256[lid] += s_red256[lid + s2];
            GroupMemoryBarrierWithGroupSync();
        }
        float mean_abs2 = s_red256[0] / (float)p1;
        float inv2 = (mean_abs2 > 1e-8f) ? (1.0f / mean_abs2) : 0.0f;
        for (uint c2 = lid; c2 < p1; c2 += 256u) {
            float w = r_f32(srv0, base + c2);
            float q = clamp(round(w * inv2), -1.0f, 1.0f) * mean_abs2;
            w_f32(uav0, base + c2, q);
        }
    }
}

/* 3. Embed Fwd & Bwd: p0=N_tok, p1=d_model */
[numthreads(64, 1, 1)]
void embed_fwd_gcn(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= p0 * p1) return;
    uint t = idx / p1;
    uint d = idx - t * p1;
    int tok = asint(srv1.Load(t * 4u));
    float v = (tok >= 0) ? r_f32(srv0, (uint)tok * p1 + d) : 0.0f;
    w_f32(uav0, idx, v);
}

[numthreads(64, 1, 1)]
void embed_bwd_gcn(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= p0 * p1) return;
    uint t = idx / p1;
    uint d = idx - t * p1;
    int tok = asint(srv0.Load(t * 4u));
    if (tok >= 0) {
        float g = r_f32(srv1, idx);
        atomic_add_f32(uav0, (uint)tok * p1 + d, g);
    }
}

/* 4. RMSNorm Fwd & Bwd: p0=N_tok, p1=d, f0=eps */
groupshared float s_rmsdw[16][17];
[numthreads(64, 1, 1)]
void rmsnorm_fwd_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint t = gid.x;
    uint lid = gtid.x;
    if (t >= p0) return;

    if ((p1 & 3u) == 0u) {
        uint n4 = p1 >> 2u;
        uint base4 = t * n4;
        if (n4 <= 128u) {
            float4 x0 = (lid < n4) ? asfloat(srv0.Load4((base4 + lid) * 16u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 x1 = (lid + 64u < n4) ? asfloat(srv0.Load4((base4 + lid + 64u) * 16u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_red64[lid] = dot(x0, x0) + dot(x1, x1);
            GroupMemoryBarrierWithGroupSync();
            for (uint s = 32u; s > 0u; s >>= 1u) {
                if (lid < s) s_red64[lid] += s_red64[lid + s];
                GroupMemoryBarrierWithGroupSync();
            }
            float inv = rsqrt(s_red64[0] / (float)p1 + f0);
            if (lid == 0u) w_f32(uav1, t, inv);
            if (lid < n4) {
                float4 w0 = asfloat(srv1.Load4(lid * 16u));
                uav0.Store4((base4 + lid) * 16u, asuint(x0 * inv * w0));
            }
            if (lid + 64u < n4) {
                float4 w1 = asfloat(srv1.Load4((lid + 64u) * 16u));
                uav0.Store4((base4 + lid + 64u) * 16u, asuint(x1 * inv * w1));
            }
        } else {
            float ss = 0.0f;
            for (uint i4 = lid; i4 < n4; i4 += 64u) {
                float4 xv = asfloat(srv0.Load4((base4 + i4) * 16u));
                ss += dot(xv, xv);
            }
            s_red64[lid] = ss;
            GroupMemoryBarrierWithGroupSync();
            for (uint s2 = 32u; s2 > 0u; s2 >>= 1u) {
                if (lid < s2) s_red64[lid] += s_red64[lid + s2];
                GroupMemoryBarrierWithGroupSync();
            }
            float inv2 = rsqrt(s_red64[0] / (float)p1 + f0);
            if (lid == 0u) w_f32(uav1, t, inv2);
            for (uint j4 = lid; j4 < n4; j4 += 64u) {
                float4 xv2 = asfloat(srv0.Load4((base4 + j4) * 16u));
                float4 wv2 = asfloat(srv1.Load4(j4 * 16u));
                uav0.Store4((base4 + j4) * 16u, asuint(xv2 * inv2 * wv2));
            }
        }
        return;
    }

    uint base = t * p1;
    float ss = 0.0f;
    for (uint i = lid; i < p1; i += 64u) {
        float x = r_f32(srv0, base + i);
        ss += x * x;
    }
    s_red64[lid] = ss;
    GroupMemoryBarrierWithGroupSync();
    for (uint s3 = 32u; s3 > 0u; s3 >>= 1u) {
        if (lid < s3) s_red64[lid] += s_red64[lid + s3];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv3 = rsqrt(s_red64[0] / (float)p1 + f0);
    if (lid == 0u) w_f32(uav1, t, inv3);
    for (uint i2 = lid; i2 < p1; i2 += 64u) {
        w_f32(uav0, base + i2, r_f32(srv0, base + i2) * inv3 * r_f32(srv1, i2));
    }
}

/* rmsnorm_bwd_dx: srv0=dY, srv1=X, srv2=W, srv3=inv_rms, uav0=dX (accumulates!) */
[numthreads(64, 1, 1)]
void rmsnorm_bwd_dx_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint t = gid.x;
    uint lid = gtid.x;
    if (t >= p0) return;

    float inv = r_f32(srv3, t);
    if ((p1 & 3u) == 0u) {
        uint n4 = p1 >> 2u;
        uint base4 = t * n4;
        if (n4 <= 128u) {
            float4 dy0 = (lid < n4) ? asfloat(srv0.Load4((base4 + lid) * 16u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 x0  = (lid < n4) ? asfloat(srv1.Load4((base4 + lid) * 16u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 w0  = (lid < n4) ? asfloat(srv2.Load4(lid * 16u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 dy1 = (lid + 64u < n4) ? asfloat(srv0.Load4((base4 + lid + 64u) * 16u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 x1  = (lid + 64u < n4) ? asfloat(srv1.Load4((base4 + lid + 64u) * 16u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 w1  = (lid + 64u < n4) ? asfloat(srv2.Load4((lid + 64u) * 16u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_red64[lid] = dot(dy0 * w0, x0) + dot(dy1 * w1, x1);
            GroupMemoryBarrierWithGroupSync();
            for (uint s = 32u; s > 0u; s >>= 1u) {
                if (lid < s) s_red64[lid] += s_red64[lid + s];
                GroupMemoryBarrierWithGroupSync();
            }
            float coeff = (s_red64[0] * inv * inv) / (float)p1;
            if (lid < n4) {
                uint off0 = (base4 + lid) * 16u;
                float4 prev0 = asfloat(uav0.Load4(off0));
                float4 dx0 = inv * (dy0 * w0 - x0 * coeff);
                uav0.Store4(off0, asuint(prev0 + dx0));
            }
            if (lid + 64u < n4) {
                uint off1 = (base4 + lid + 64u) * 16u;
                float4 prev1 = asfloat(uav0.Load4(off1));
                float4 dx1 = inv * (dy1 * w1 - x1 * coeff);
                uav0.Store4(off1, asuint(prev1 + dx1));
            }
        } else {
            float dot_sum = 0.0f;
            for (uint i4 = lid; i4 < n4; i4 += 64u) {
                float4 dyv = asfloat(srv0.Load4((base4 + i4) * 16u));
                float4 xv  = asfloat(srv1.Load4((base4 + i4) * 16u));
                float4 wv  = asfloat(srv2.Load4(i4 * 16u));
                dot_sum += dot(dyv * wv, xv);
            }
            s_red64[lid] = dot_sum;
            GroupMemoryBarrierWithGroupSync();
            for (uint s2 = 32u; s2 > 0u; s2 >>= 1u) {
                if (lid < s2) s_red64[lid] += s_red64[lid + s2];
                GroupMemoryBarrierWithGroupSync();
            }
            float coeff2 = (s_red64[0] * inv * inv) / (float)p1;
            for (uint j4 = lid; j4 < n4; j4 += 64u) {
                uint off = (base4 + j4) * 16u;
                float4 dyv2 = asfloat(srv0.Load4(off));
                float4 xv2  = asfloat(srv1.Load4(off));
                float4 wv2  = asfloat(srv2.Load4(j4 * 16u));
                float4 prev = asfloat(uav0.Load4(off));
                uav0.Store4(off, asuint(prev + inv * (dyv2 * wv2 - xv2 * coeff2)));
            }
        }
        return;
    }

    uint base = t * p1;
    float dot_sum = 0.0f;
    for (uint i = lid; i < p1; i += 64u) {
        float dy = r_f32(srv0, base + i);
        float x  = r_f32(srv1, base + i);
        float w  = r_f32(srv2, i);
        dot_sum += dy * w * x;
    }
    s_red64[lid] = dot_sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s3 = 32u; s3 > 0u; s3 >>= 1u) {
        if (lid < s3) s_red64[lid] += s_red64[lid + s3];
        GroupMemoryBarrierWithGroupSync();
    }
    float coeff3 = (s_red64[0] * inv * inv) / (float)p1;
    for (uint i2 = lid; i2 < p1; i2 += 64u) {
        float dy = r_f32(srv0, base + i2);
        float x  = r_f32(srv1, base + i2);
        float w  = r_f32(srv2, i2);
        float dx = inv * (dy * w - x * coeff3);
        w_f32(uav0, base + i2, rw_f32(uav0, base + i2) + dx);
    }
}

/* rmsnorm_bwd_dw: p0=N_tok, p1=d. srv0=dY, srv1=X, srv2=inv_rms, uav0=dW (accumulates!) */
[numthreads(16, 16, 1)]
void rmsnorm_bwd_dw_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint col = gid.x * 16u + gtid.x;
    uint ly  = gtid.y;
    float acc = 0.0f;
    if (col < p1) {
        for (uint t = ly; t < p0; t += 16u) {
            float dy  = r_f32(srv0, t * p1 + col);
            float x   = r_f32(srv1, t * p1 + col);
            float inv = r_f32(srv2, t);
            acc += dy * x * inv;
        }
    }
    s_rmsdw[ly][gtid.x] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (ly < 8u) s_rmsdw[ly][gtid.x] += s_rmsdw[ly + 8u][gtid.x];
    GroupMemoryBarrierWithGroupSync();
    if (ly < 4u) s_rmsdw[ly][gtid.x] += s_rmsdw[ly + 4u][gtid.x];
    GroupMemoryBarrierWithGroupSync();
    if (ly < 2u) s_rmsdw[ly][gtid.x] += s_rmsdw[ly + 2u][gtid.x];
    GroupMemoryBarrierWithGroupSync();
    if (ly == 0u && col < p1) {
        w_f32(uav0, col, rw_f32(uav0, col) + s_rmsdw[0][gtid.x] + s_rmsdw[1][gtid.x]);
    }
}

/* 5. RoPE Fwd/Bwd: p0=N_tok, p1=n_heads, p2=head_dim, p3=seq_len, p4=dir (+1 or -1), p5=vec4_flag
 *    srv0=rope_cos, srv1=rope_sin, uav0=X */
[numthreads(64, 1, 1)]
void rope_fwd_bwd_gcn(uint3 tid : SV_DispatchThreadID) {
    uint half_hd = p2 >> 1u;
    uint idx = tid.x;
    float dir_sign = (p4 == 0u) ? 1.0f : -1.0f;
    if (p5 != 0u && (half_hd & 3u) == 0u) {
        uint h4 = half_hd >> 2u;
        uint total4 = p0 * p1 * h4;
        if (idx >= total4) return;
        uint d4  = idx % h4;
        uint tmp4 = idx / h4;
        uint h   = tmp4 % p1;
        uint t   = tmp4 / p1;
        uint pos = t % p3;
        uint d   = d4 * 4u;
        uint base = (t * p1 + h) * p2;
        uint off0 = (base + d) * 4u;
        uint off1 = (base + d + half_hd) * 4u;
        uint coff = (pos * half_hd + d) * 4u;
        float4 x0 = asfloat(uav0.Load4(off0));
        float4 x1 = asfloat(uav0.Load4(off1));
        float4 c  = asfloat(srv0.Load4(coff));
        float4 s  = asfloat(srv1.Load4(coff)) * dir_sign;
        uav0.Store4(off0, asuint(x0 * c - x1 * s));
        uav0.Store4(off1, asuint(x0 * s + x1 * c));
        return;
    }

    uint total = p0 * p1 * half_hd;
    if (idx >= total) return;

    uint d = idx % half_hd;
    uint tmp = idx / half_hd;
    uint h = tmp % p1;
    uint t = tmp / p1;
    uint pos = t % p3;

    uint base = (t * p1 + h) * p2;
    float x0 = rw_f32(uav0, base + d);
    float x1 = rw_f32(uav0, base + d + half_hd);
    float c = r_f32(srv0, pos * half_hd + d);
    float s = r_f32(srv1, pos * half_hd + d) * dir_sign;
    w_f32(uav0, base + d, x0 * c - x1 * s);
    w_f32(uav0, base + d + half_hd, x0 * s + x1 * c);
}

/* 6. Causal GQA Attention Forward & Backward
 *    p0=B, p1=S, p2=n_heads, p3=n_kv_heads, p4=head_dim, f0=inv_sqrt_hd */
[numthreads(64, 1, 1)]
void attn_fwd_gcn(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint total = p0 * p1 * p2;
    if (idx >= total) return;

    uint h = idx % p2;
    uint tmp = idx / p2;
    uint s = tmp % p1;
    uint b = tmp / p1;

    uint hd = p4;
    uint kv_mul = p2 / p3;
    uint kv_h = h / kv_mul;
    uint q_dim = p2 * hd;
    uint kv_dim = p3 * hd;

    uint t_q = b * p1 + s;
    uint q_base = t_q * q_dim + h * hd;
    uint p_base = (t_q * p2 + h) * p1;

    if (hd == 32u) {
        float4 qr0 = asfloat(srv0.Load4((q_base +  0u) * 4u));
        float4 qr1 = asfloat(srv0.Load4((q_base +  4u) * 4u));
        float4 qr2 = asfloat(srv0.Load4((q_base +  8u) * 4u));
        float4 qr3 = asfloat(srv0.Load4((q_base + 12u) * 4u));
        float4 qr4 = asfloat(srv0.Load4((q_base + 16u) * 4u));
        float4 qr5 = asfloat(srv0.Load4((q_base + 20u) * 4u));
        float4 qr6 = asfloat(srv0.Load4((q_base + 24u) * 4u));
        float4 qr7 = asfloat(srv0.Load4((q_base + 28u) * 4u));

        float m_max = -1e30f;
        for (uint jf = 0u; jf <= s; jf++) {
            uint kb = (b * p1 + jf) * kv_dim + kv_h * 32u;
            float dt = dot(qr0, asfloat(srv1.Load4((kb +  0u) * 4u)))
                     + dot(qr1, asfloat(srv1.Load4((kb +  4u) * 4u)))
                     + dot(qr2, asfloat(srv1.Load4((kb +  8u) * 4u)))
                     + dot(qr3, asfloat(srv1.Load4((kb + 12u) * 4u)))
                     + dot(qr4, asfloat(srv1.Load4((kb + 16u) * 4u)))
                     + dot(qr5, asfloat(srv1.Load4((kb + 20u) * 4u)))
                     + dot(qr6, asfloat(srv1.Load4((kb + 24u) * 4u)))
                     + dot(qr7, asfloat(srv1.Load4((kb + 28u) * 4u)));
            float sc = dt * f0;
            w_f32(uav1, p_base + jf, sc);
            if (sc > m_max) m_max = sc;
        }

        float l_sum = 0.0f;
        float4 oa0 = float4(0.0f, 0.0f, 0.0f, 0.0f), oa1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 oa2 = float4(0.0f, 0.0f, 0.0f, 0.0f), oa3 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 oa4 = float4(0.0f, 0.0f, 0.0f, 0.0f), oa5 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 oa6 = float4(0.0f, 0.0f, 0.0f, 0.0f), oa7 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint jf2 = 0u; jf2 <= s; jf2++) {
            float e = exp(rw_f32(uav1, p_base + jf2) - m_max);
            w_f32(uav1, p_base + jf2, e);
            l_sum += e;
            uint vb = (b * p1 + jf2) * kv_dim + kv_h * 32u;
            oa0 += e * asfloat(srv2.Load4((vb +  0u) * 4u));
            oa1 += e * asfloat(srv2.Load4((vb +  4u) * 4u));
            oa2 += e * asfloat(srv2.Load4((vb +  8u) * 4u));
            oa3 += e * asfloat(srv2.Load4((vb + 12u) * 4u));
            oa4 += e * asfloat(srv2.Load4((vb + 16u) * 4u));
            oa5 += e * asfloat(srv2.Load4((vb + 20u) * 4u));
            oa6 += e * asfloat(srv2.Load4((vb + 24u) * 4u));
            oa7 += e * asfloat(srv2.Load4((vb + 28u) * 4u));
        }
        float inv_l = 1.0f / max(l_sum, 1e-12f);
        for (uint jf3 = 0u; jf3 <= s; jf3++) {
            w_f32(uav1, p_base + jf3, rw_f32(uav1, p_base + jf3) * inv_l);
        }
        uav0.Store4((q_base +  0u) * 4u, asuint(oa0 * inv_l));
        uav0.Store4((q_base +  4u) * 4u, asuint(oa1 * inv_l));
        uav0.Store4((q_base +  8u) * 4u, asuint(oa2 * inv_l));
        uav0.Store4((q_base + 12u) * 4u, asuint(oa3 * inv_l));
        uav0.Store4((q_base + 16u) * 4u, asuint(oa4 * inv_l));
        uav0.Store4((q_base + 20u) * 4u, asuint(oa5 * inv_l));
        uav0.Store4((q_base + 24u) * 4u, asuint(oa6 * inv_l));
        uav0.Store4((q_base + 28u) * 4u, asuint(oa7 * inv_l));
        return;
    }

    float m_max = -1e30f;
    for (uint j = 0u; j <= s; j++) {
        uint k_base = (b * p1 + j) * kv_dim + kv_h * hd;
        float dot_v = 0.0f;
        for (uint d = 0u; d < hd; d++) dot_v += r_f32(srv0, q_base + d) * r_f32(srv1, k_base + d);
        float sc = dot_v * f0;
        if (sc > m_max) m_max = sc;
    }

    float l_sum = 0.0f;
    for (uint j2 = 0u; j2 <= s; j2++) {
        uint k_base = (b * p1 + j2) * kv_dim + kv_h * hd;
        float dot_v2 = 0.0f;
        for (uint d2 = 0u; d2 < hd; d2++) dot_v2 += r_f32(srv0, q_base + d2) * r_f32(srv1, k_base + d2);
        float p = exp(dot_v2 * f0 - m_max);
        w_f32(uav1, p_base + j2, p);
        l_sum += p;
    }
    float inv_l = 1.0f / max(l_sum, 1e-12f);
    for (uint j3 = 0u; j3 <= s; j3++) {
        uint pidx = p_base + j3;
        w_f32(uav1, pidx, rw_f32(uav1, pidx) * inv_l);
    }

    for (uint d3 = 0u; d3 < hd; d3++) {
        float acc = 0.0f;
        for (uint j4 = 0u; j4 <= s; j4++) {
            float p = rw_f32(uav1, p_base + j4);
            float v = r_f32(srv2, (b * p1 + j4) * kv_dim + kv_h * hd + d3);
            acc += p * v;
        }
        w_f32(uav0, q_base + d3, acc);
    }
}

/* attn_bwd_dq: srv0=dO, srv1=Q, srv2=K, srv3=V, uav0=probs(in), uav1=dQ, uav2=d_attn_dot */
[numthreads(64, 1, 1)]
void attn_bwd_dq_gcn(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint total = p0 * p1 * p2;
    if (idx >= total) return;

    uint h = idx % p2;
    uint tmp = idx / p2;
    uint s = tmp % p1;
    uint b = tmp / p1;

    uint hd = p4;
    uint kv_mul = p2 / p3;
    uint kv_h = h / kv_mul;
    uint q_dim = p2 * hd;
    uint kv_dim = p3 * hd;

    uint t_q = b * p1 + s;
    uint q_base = t_q * q_dim + h * hd;
    uint p_base = (t_q * p2 + h) * p1;

    if (hd == 32u) {
        float4 dor0 = asfloat(srv0.Load4((q_base +  0u) * 4u));
        float4 dor1 = asfloat(srv0.Load4((q_base +  4u) * 4u));
        float4 dor2 = asfloat(srv0.Load4((q_base +  8u) * 4u));
        float4 dor3 = asfloat(srv0.Load4((q_base + 12u) * 4u));
        float4 dor4 = asfloat(srv0.Load4((q_base + 16u) * 4u));
        float4 dor5 = asfloat(srv0.Load4((q_base + 20u) * 4u));
        float4 dor6 = asfloat(srv0.Load4((q_base + 24u) * 4u));
        float4 dor7 = asfloat(srv0.Load4((q_base + 28u) * 4u));

        float d_dot = 0.0f;
        for (uint jq = 0u; jq <= s; jq++) {
            float p = rw_f32(uav0, p_base + jq);
            uint vb = (b * p1 + jq) * kv_dim + kv_h * 32u;
            float dp = dot(dor0, asfloat(srv3.Load4((vb +  0u) * 4u)))
                     + dot(dor1, asfloat(srv3.Load4((vb +  4u) * 4u)))
                     + dot(dor2, asfloat(srv3.Load4((vb +  8u) * 4u)))
                     + dot(dor3, asfloat(srv3.Load4((vb + 12u) * 4u)))
                     + dot(dor4, asfloat(srv3.Load4((vb + 16u) * 4u)))
                     + dot(dor5, asfloat(srv3.Load4((vb + 20u) * 4u)))
                     + dot(dor6, asfloat(srv3.Load4((vb + 24u) * 4u)))
                     + dot(dor7, asfloat(srv3.Load4((vb + 28u) * 4u)));
            d_dot += p * dp;
        }
        w_f32(uav2, t_q * p2 + h, d_dot);

        float4 dqa0 = float4(0.0f, 0.0f, 0.0f, 0.0f), dqa1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dqa2 = float4(0.0f, 0.0f, 0.0f, 0.0f), dqa3 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dqa4 = float4(0.0f, 0.0f, 0.0f, 0.0f), dqa5 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dqa6 = float4(0.0f, 0.0f, 0.0f, 0.0f), dqa7 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint jq2 = 0u; jq2 <= s; jq2++) {
            float p = rw_f32(uav0, p_base + jq2);
            uint kvb = (b * p1 + jq2) * kv_dim + kv_h * 32u;
            float dp = dot(dor0, asfloat(srv3.Load4((kvb +  0u) * 4u)))
                     + dot(dor1, asfloat(srv3.Load4((kvb +  4u) * 4u)))
                     + dot(dor2, asfloat(srv3.Load4((kvb +  8u) * 4u)))
                     + dot(dor3, asfloat(srv3.Load4((kvb + 12u) * 4u)))
                     + dot(dor4, asfloat(srv3.Load4((kvb + 16u) * 4u)))
                     + dot(dor5, asfloat(srv3.Load4((kvb + 20u) * 4u)))
                     + dot(dor6, asfloat(srv3.Load4((kvb + 24u) * 4u)))
                     + dot(dor7, asfloat(srv3.Load4((kvb + 28u) * 4u)));
            float ds = p * (dp - d_dot) * f0;
            dqa0 += ds * asfloat(srv2.Load4((kvb +  0u) * 4u));
            dqa1 += ds * asfloat(srv2.Load4((kvb +  4u) * 4u));
            dqa2 += ds * asfloat(srv2.Load4((kvb +  8u) * 4u));
            dqa3 += ds * asfloat(srv2.Load4((kvb + 12u) * 4u));
            dqa4 += ds * asfloat(srv2.Load4((kvb + 16u) * 4u));
            dqa5 += ds * asfloat(srv2.Load4((kvb + 20u) * 4u));
            dqa6 += ds * asfloat(srv2.Load4((kvb + 24u) * 4u));
            dqa7 += ds * asfloat(srv2.Load4((kvb + 28u) * 4u));
        }
        uav1.Store4((q_base +  0u) * 4u, asuint(dqa0));
        uav1.Store4((q_base +  4u) * 4u, asuint(dqa1));
        uav1.Store4((q_base +  8u) * 4u, asuint(dqa2));
        uav1.Store4((q_base + 12u) * 4u, asuint(dqa3));
        uav1.Store4((q_base + 16u) * 4u, asuint(dqa4));
        uav1.Store4((q_base + 20u) * 4u, asuint(dqa5));
        uav1.Store4((q_base + 24u) * 4u, asuint(dqa6));
        uav1.Store4((q_base + 28u) * 4u, asuint(dqa7));
        return;
    }

    float d_dot = 0.0f;
    for (uint j = 0u; j <= s; j++) {
        float p = rw_f32(uav0, p_base + j);
        uint v_base = (b * p1 + j) * kv_dim + kv_h * hd;
        float dp = 0.0f;
        for (uint d = 0u; d < hd; d++) dp += r_f32(srv0, q_base + d) * r_f32(srv3, v_base + d);
        d_dot += p * dp;
    }
    w_f32(uav2, t_q * p2 + h, d_dot);

    for (uint d2 = 0u; d2 < hd; d2++) w_f32(uav1, q_base + d2, 0.0f);
    for (uint j2 = 0u; j2 <= s; j2++) {
        float p = rw_f32(uav0, p_base + j2);
        uint k_base = (b * p1 + j2) * kv_dim + kv_h * hd;
        uint v_base = k_base;
        float dp = 0.0f;
        for (uint d3 = 0u; d3 < hd; d3++) dp += r_f32(srv0, q_base + d3) * r_f32(srv3, v_base + d3);
        float ds = p * (dp - d_dot) * f0;
        for (uint d4 = 0u; d4 < hd; d4++) {
            w_f32(uav1, q_base + d4, rw_f32(uav1, q_base + d4) + ds * r_f32(srv2, k_base + d4));
        }
    }
}

/* attn_bwd_dkv: srv0=dO, srv1=Q, srv2=d_attn_dot, srv3=V, uav0=probs, uav1=dK, uav2=dV */
[numthreads(64, 1, 1)]
void attn_bwd_dkv_gcn(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint total = p0 * p1 * p3;
    if (idx >= total) return;

    uint kv_h = idx % p3;
    uint tmp = idx / p3;
    uint j = tmp % p1;
    uint b = tmp / p1;

    uint hd = p4;
    uint kv_mul = p2 / p3;
    uint q_dim = p2 * hd;
    uint kv_dim = p3 * hd;
    uint kv_base = (b * p1 + j) * kv_dim + kv_h * hd;

    if (hd == 32u) {
        float4 vr0 = asfloat(srv3.Load4((kv_base +  0u) * 4u));
        float4 vr1 = asfloat(srv3.Load4((kv_base +  4u) * 4u));
        float4 vr2 = asfloat(srv3.Load4((kv_base +  8u) * 4u));
        float4 vr3 = asfloat(srv3.Load4((kv_base + 12u) * 4u));
        float4 vr4 = asfloat(srv3.Load4((kv_base + 16u) * 4u));
        float4 vr5 = asfloat(srv3.Load4((kv_base + 20u) * 4u));
        float4 vr6 = asfloat(srv3.Load4((kv_base + 24u) * 4u));
        float4 vr7 = asfloat(srv3.Load4((kv_base + 28u) * 4u));

        float4 dka0 = float4(0.0f, 0.0f, 0.0f, 0.0f), dka1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dka2 = float4(0.0f, 0.0f, 0.0f, 0.0f), dka3 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dka4 = float4(0.0f, 0.0f, 0.0f, 0.0f), dka5 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dka6 = float4(0.0f, 0.0f, 0.0f, 0.0f), dka7 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dva0 = float4(0.0f, 0.0f, 0.0f, 0.0f), dva1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dva2 = float4(0.0f, 0.0f, 0.0f, 0.0f), dva3 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dva4 = float4(0.0f, 0.0f, 0.0f, 0.0f), dva5 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dva6 = float4(0.0f, 0.0f, 0.0f, 0.0f), dva7 = float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (uint sk = j; sk < p1; sk++) {
            uint t_qk = b * p1 + sk;
            for (uint hmk = 0u; hmk < kv_mul; hmk++) {
                uint hk = kv_h * kv_mul + hmk;
                uint qb = t_qk * q_dim + hk * 32u;
                float pk = rw_f32(uav0, (t_qk * p2 + hk) * p1 + j);
                float d_dotk = r_f32(srv2, t_qk * p2 + hk);

                float4 do0 = asfloat(srv0.Load4((qb +  0u) * 4u));
                float4 do1 = asfloat(srv0.Load4((qb +  4u) * 4u));
                float4 do2 = asfloat(srv0.Load4((qb +  8u) * 4u));
                float4 do3 = asfloat(srv0.Load4((qb + 12u) * 4u));
                float4 do4 = asfloat(srv0.Load4((qb + 16u) * 4u));
                float4 do5 = asfloat(srv0.Load4((qb + 20u) * 4u));
                float4 do6 = asfloat(srv0.Load4((qb + 24u) * 4u));
                float4 do7 = asfloat(srv0.Load4((qb + 28u) * 4u));

                float dp = dot(do0, vr0) + dot(do1, vr1) + dot(do2, vr2) + dot(do3, vr3)
                         + dot(do4, vr4) + dot(do5, vr5) + dot(do6, vr6) + dot(do7, vr7);
                float dsk = pk * (dp - d_dotk) * f0;

                dva0 += pk * do0; dva1 += pk * do1; dva2 += pk * do2; dva3 += pk * do3;
                dva4 += pk * do4; dva5 += pk * do5; dva6 += pk * do6; dva7 += pk * do7;

                dka0 += dsk * asfloat(srv1.Load4((qb +  0u) * 4u));
                dka1 += dsk * asfloat(srv1.Load4((qb +  4u) * 4u));
                dka2 += dsk * asfloat(srv1.Load4((qb +  8u) * 4u));
                dka3 += dsk * asfloat(srv1.Load4((qb + 12u) * 4u));
                dka4 += dsk * asfloat(srv1.Load4((qb + 16u) * 4u));
                dka5 += dsk * asfloat(srv1.Load4((qb + 20u) * 4u));
                dka6 += dsk * asfloat(srv1.Load4((qb + 24u) * 4u));
                dka7 += dsk * asfloat(srv1.Load4((qb + 28u) * 4u));
            }
        }
        uav1.Store4((kv_base +  0u) * 4u, asuint(dka0)); uav1.Store4((kv_base +  4u) * 4u, asuint(dka1));
        uav1.Store4((kv_base +  8u) * 4u, asuint(dka2)); uav1.Store4((kv_base + 12u) * 4u, asuint(dka3));
        uav1.Store4((kv_base + 16u) * 4u, asuint(dka4)); uav1.Store4((kv_base + 20u) * 4u, asuint(dka5));
        uav1.Store4((kv_base + 24u) * 4u, asuint(dka6)); uav1.Store4((kv_base + 28u) * 4u, asuint(dka7));
        uav2.Store4((kv_base +  0u) * 4u, asuint(dva0)); uav2.Store4((kv_base +  4u) * 4u, asuint(dva1));
        uav2.Store4((kv_base +  8u) * 4u, asuint(dva2)); uav2.Store4((kv_base + 12u) * 4u, asuint(dva3));
        uav2.Store4((kv_base + 16u) * 4u, asuint(dva4)); uav2.Store4((kv_base + 20u) * 4u, asuint(dva5));
        uav2.Store4((kv_base + 24u) * 4u, asuint(dva6)); uav2.Store4((kv_base + 28u) * 4u, asuint(dva7));
        return;
    }

    for (uint d = 0u; d < hd; d++) {
        w_f32(uav1, kv_base + d, 0.0f);
        w_f32(uav2, kv_base + d, 0.0f);
    }

    for (uint s = j; s < p1; s++) {
        uint t_q = b * p1 + s;
        for (uint hm = 0u; hm < kv_mul; hm++) {
            uint h = kv_h * kv_mul + hm;
            uint q_base = t_q * q_dim + h * hd;
            float p = rw_f32(uav0, (t_q * p2 + h) * p1 + j);
            float d_dot = r_f32(srv2, t_q * p2 + h);

            float dp = 0.0f;
            for (uint d2 = 0u; d2 < hd; d2++) dp += r_f32(srv0, q_base + d2) * r_f32(srv3, kv_base + d2);
            float ds = p * (dp - d_dot) * f0;

            for (uint d3 = 0u; d3 < hd; d3++) {
                float do_v = r_f32(srv0, q_base + d3);
                float q_v  = r_f32(srv1, q_base + d3);
                w_f32(uav2, kv_base + d3, rw_f32(uav2, kv_base + d3) + p * do_v);
                w_f32(uav1, kv_base + d3, rw_f32(uav1, kv_base + d3) + ds * q_v);
            }
        }
    }
}

/* 6b. 64-Lane Wavefront-Cooperative Causal GQA Attention for hd=64 & hd=128 (4-way float4 batched) */
groupshared float  s_att64[64];
groupshared float4 s_att4[64];
groupshared float  s_att_p[256];
groupshared float  s_att_dp[256];

[numthreads(64, 1, 1)]
void attn_fwd_64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = gid.x;
    uint lid = gtid.x;

    uint h = idx % p2;
    uint tmp = idx / p2;
    uint s = tmp % p1;
    uint b = tmp / p1;

    uint hd = p4;
    bool is128 = (hd == 128u);
    uint kv_mul = p2 / p3;
    uint kv_h = h / kv_mul;
    uint q_dim = p2 * hd;
    uint kv_dim = p3 * hd;

    uint t_q = b * p1 + s;
    uint q_base = t_q * q_dim + h * hd;
    uint p_base = (t_q * p2 + h) * p1;

    float q0 = r_f32(srv0, q_base + lid);
    float q1 = is128 ? r_f32(srv0, q_base + lid + 64u) : 0.0f;

    if (p1 <= 256u) {
        float m_max = -1e30f;
        uint kv_stride_h = kv_dim;
        uint kv_off0 = (b * p1) * kv_stride_h + kv_h * hd;
        uint jf = 0u;
        for (; jf + 3u <= s; jf += 4u) {
            uint kb0 = kv_off0 + (jf + 0u) * kv_stride_h;
            uint kb1 = kv_off0 + (jf + 1u) * kv_stride_h;
            uint kb2 = kv_off0 + (jf + 2u) * kv_stride_h;
            uint kb3 = kv_off0 + (jf + 3u) * kv_stride_h;
            float4 prod4 = float4(
                q0 * r_f32(srv1, kb0 + lid),
                q0 * r_f32(srv1, kb1 + lid),
                q0 * r_f32(srv1, kb2 + lid),
                q0 * r_f32(srv1, kb3 + lid));
            if (is128) {
                prod4 += float4(
                    q1 * r_f32(srv1, kb0 + lid + 64u),
                    q1 * r_f32(srv1, kb1 + lid + 64u),
                    q1 * r_f32(srv1, kb2 + lid + 64u),
                    q1 * r_f32(srv1, kb3 + lid + 64u));
            }
            s_att4[lid] = prod4;
            GroupMemoryBarrierWithGroupSync();
            if (lid < 32u) s_att4[lid] += s_att4[lid + 32u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 16u) s_att4[lid] += s_att4[lid + 16u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 8u)  s_att4[lid] += s_att4[lid + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 4u)  s_att4[lid] += s_att4[lid + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 2u)  s_att4[lid] += s_att4[lid + 2u];
            GroupMemoryBarrierWithGroupSync();
            float4 sc4 = (s_att4[0] + s_att4[1]) * f0;
            if (lid == 0u) {
                s_att_p[jf + 0u] = sc4.x;
                s_att_p[jf + 1u] = sc4.y;
                s_att_p[jf + 2u] = sc4.z;
                s_att_p[jf + 3u] = sc4.w;
            }
            m_max = max(m_max, max(max(sc4.x, sc4.y), max(sc4.z, sc4.w)));
            GroupMemoryBarrierWithGroupSync();
        }
        for (; jf <= s; jf++) {
            uint kb = kv_off0 + jf * kv_stride_h;
            float prod = q0 * r_f32(srv1, kb + lid);
            if (is128) prod += q1 * r_f32(srv1, kb + lid + 64u);
            s_att64[lid] = prod;
            GroupMemoryBarrierWithGroupSync();
            if (lid < 32u) s_att64[lid] += s_att64[lid + 32u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 16u) s_att64[lid] += s_att64[lid + 16u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 8u)  s_att64[lid] += s_att64[lid + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 4u)  s_att64[lid] += s_att64[lid + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 2u)  s_att64[lid] += s_att64[lid + 2u];
            GroupMemoryBarrierWithGroupSync();
            float sc = (s_att64[0] + s_att64[1]) * f0;
            if (lid == 0u) s_att_p[jf] = sc;
            if (sc > m_max) m_max = sc;
            GroupMemoryBarrierWithGroupSync();
        }

        float l_sum = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;
        for (uint jf2 = 0u; jf2 <= s; jf2++) {
            float e = exp(s_att_p[jf2] - m_max);
            l_sum += e;
            uint vb = kv_off0 + jf2 * kv_stride_h;
            o0 += e * r_f32(srv2, vb + lid);
            if (is128) o1 += e * r_f32(srv2, vb + lid + 64u);
        }
        float inv_l = 1.0f / max(l_sum, 1e-12f);
        for (uint jw = lid; jw <= s; jw += 64u) {
            w_f32(uav1, p_base + jw, exp(s_att_p[jw] - m_max) * inv_l);
        }
        w_f32(uav0, q_base + lid, o0 * inv_l);
        if (is128) w_f32(uav0, q_base + lid + 64u, o1 * inv_l);
        return;
    }

    float m_max = -1e30f;
    for (uint jf = 0u; jf <= s; jf++) {
        uint kb = (b * p1 + jf) * kv_dim + kv_h * hd;
        float prod = q0 * r_f32(srv1, kb + lid);
        if (is128) prod += q1 * r_f32(srv1, kb + lid + 64u);
        s_att64[lid] = prod;
        GroupMemoryBarrierWithGroupSync();
        if (lid < 32u) s_att64[lid] += s_att64[lid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 16u) s_att64[lid] += s_att64[lid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 8u)  s_att64[lid] += s_att64[lid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 4u)  s_att64[lid] += s_att64[lid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 2u)  s_att64[lid] += s_att64[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        float sc = (s_att64[0] + s_att64[1]) * f0;
        if (lid == 0u) w_f32(uav1, p_base + jf, sc);
        if (sc > m_max) m_max = sc;
        GroupMemoryBarrierWithGroupSync();
    }

    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (uint jf2 = 0u; jf2 <= s; jf2++) {
        float e = exp(rw_f32(uav1, p_base + jf2) - m_max);
        if (lid == 0u) w_f32(uav1, p_base + jf2, e);
        l_sum += e;
        uint vb = (b * p1 + jf2) * kv_dim + kv_h * hd;
        o0 += e * r_f32(srv2, vb + lid);
        if (is128) o1 += e * r_f32(srv2, vb + lid + 64u);
    }
    float inv_l = 1.0f / max(l_sum, 1e-12f);
    if (lid == 0u) {
        for (uint jf3 = 0u; jf3 <= s; jf3++) {
            w_f32(uav1, p_base + jf3, rw_f32(uav1, p_base + jf3) * inv_l);
        }
    }
    w_f32(uav0, q_base + lid, o0 * inv_l);
    if (is128) w_f32(uav0, q_base + lid + 64u, o1 * inv_l);
}

[numthreads(64, 1, 1)]
void attn_bwd_dq_64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = gid.x;
    uint lid = gtid.x;

    uint h = idx % p2;
    uint tmp = idx / p2;
    uint s = tmp % p1;
    uint b = tmp / p1;

    uint hd = p4;
    bool is128 = (hd == 128u);
    uint kv_mul = p2 / p3;
    uint kv_h = h / kv_mul;
    uint q_dim = p2 * hd;
    uint kv_dim = p3 * hd;

    uint t_q = b * p1 + s;
    uint q_base = t_q * q_dim + h * hd;
    uint p_base = (t_q * p2 + h) * p1;

    float do0 = r_f32(srv0, q_base + lid);
    float do1 = is128 ? r_f32(srv0, q_base + lid + 64u) : 0.0f;

    if (p1 <= 256u) {
        uint kv_off0 = (b * p1) * kv_dim + kv_h * hd;
        float d_dot = 0.0f;
        uint jq = 0u;
        for (; jq + 3u <= s; jq += 4u) {
            uint vb0 = kv_off0 + (jq + 0u) * kv_dim;
            uint vb1 = kv_off0 + (jq + 1u) * kv_dim;
            uint vb2 = kv_off0 + (jq + 2u) * kv_dim;
            uint vb3 = kv_off0 + (jq + 3u) * kv_dim;
            float4 prod4 = float4(
                do0 * r_f32(srv3, vb0 + lid),
                do0 * r_f32(srv3, vb1 + lid),
                do0 * r_f32(srv3, vb2 + lid),
                do0 * r_f32(srv3, vb3 + lid));
            if (is128) {
                prod4 += float4(
                    do1 * r_f32(srv3, vb0 + lid + 64u),
                    do1 * r_f32(srv3, vb1 + lid + 64u),
                    do1 * r_f32(srv3, vb2 + lid + 64u),
                    do1 * r_f32(srv3, vb3 + lid + 64u));
            }
            s_att4[lid] = prod4;
            GroupMemoryBarrierWithGroupSync();
            if (lid < 32u) s_att4[lid] += s_att4[lid + 32u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 16u) s_att4[lid] += s_att4[lid + 16u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 8u)  s_att4[lid] += s_att4[lid + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 4u)  s_att4[lid] += s_att4[lid + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 2u)  s_att4[lid] += s_att4[lid + 2u];
            GroupMemoryBarrierWithGroupSync();
            float4 dp4 = s_att4[0] + s_att4[1];
            float p0v = rw_f32(uav0, p_base + jq + 0u);
            float p1v = rw_f32(uav0, p_base + jq + 1u);
            float p2v = rw_f32(uav0, p_base + jq + 2u);
            float p3v = rw_f32(uav0, p_base + jq + 3u);
            if (lid == 0u) {
                s_att_dp[jq + 0u] = dp4.x; s_att_p[jq + 0u] = p0v;
                s_att_dp[jq + 1u] = dp4.y; s_att_p[jq + 1u] = p1v;
                s_att_dp[jq + 2u] = dp4.z; s_att_p[jq + 2u] = p2v;
                s_att_dp[jq + 3u] = dp4.w; s_att_p[jq + 3u] = p3v;
            }
            d_dot += p0v * dp4.x + p1v * dp4.y + p2v * dp4.z + p3v * dp4.w;
            GroupMemoryBarrierWithGroupSync();
        }
        for (; jq <= s; jq++) {
            float p = rw_f32(uav0, p_base + jq);
            uint vb = kv_off0 + jq * kv_dim;
            float prod = do0 * r_f32(srv3, vb + lid);
            if (is128) prod += do1 * r_f32(srv3, vb + lid + 64u);
            s_att64[lid] = prod;
            GroupMemoryBarrierWithGroupSync();
            if (lid < 32u) s_att64[lid] += s_att64[lid + 32u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 16u) s_att64[lid] += s_att64[lid + 16u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 8u)  s_att64[lid] += s_att64[lid + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 4u)  s_att64[lid] += s_att64[lid + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 2u)  s_att64[lid] += s_att64[lid + 2u];
            GroupMemoryBarrierWithGroupSync();
            float dpv = s_att64[0] + s_att64[1];
            if (lid == 0u) { s_att_dp[jq] = dpv; s_att_p[jq] = p; }
            d_dot += p * dpv;
            GroupMemoryBarrierWithGroupSync();
        }
        if (lid == 0u) w_f32(uav2, t_q * p2 + h, d_dot);

        float dq0 = 0.0f, dq1 = 0.0f;
        for (uint jq2 = 0u; jq2 <= s; jq2++) {
            float ds = s_att_p[jq2] * (s_att_dp[jq2] - d_dot) * f0;
            uint kvb = kv_off0 + jq2 * kv_dim;
            dq0 += ds * r_f32(srv2, kvb + lid);
            if (is128) dq1 += ds * r_f32(srv2, kvb + lid + 64u);
        }
        w_f32(uav1, q_base + lid, dq0);
        if (is128) w_f32(uav1, q_base + lid + 64u, dq1);
        return;
    }

    float d_dot = 0.0f;
    for (uint jq = 0u; jq <= s; jq++) {
        float p = rw_f32(uav0, p_base + jq);
        uint vb = (b * p1 + jq) * kv_dim + kv_h * hd;
        float prod = do0 * r_f32(srv3, vb + lid);
        if (is128) prod += do1 * r_f32(srv3, vb + lid + 64u);
        s_att64[lid] = prod;
        GroupMemoryBarrierWithGroupSync();
        if (lid < 32u) s_att64[lid] += s_att64[lid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 16u) s_att64[lid] += s_att64[lid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 8u)  s_att64[lid] += s_att64[lid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 4u)  s_att64[lid] += s_att64[lid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 2u)  s_att64[lid] += s_att64[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        d_dot += p * (s_att64[0] + s_att64[1]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) w_f32(uav2, t_q * p2 + h, d_dot);

    float dq0 = 0.0f, dq1 = 0.0f;
    for (uint jq2 = 0u; jq2 <= s; jq2++) {
        float p = rw_f32(uav0, p_base + jq2);
        uint kvb = (b * p1 + jq2) * kv_dim + kv_h * hd;
        float prod2 = do0 * r_f32(srv3, kvb + lid);
        if (is128) prod2 += do1 * r_f32(srv3, kvb + lid + 64u);
        s_att64[lid] = prod2;
        GroupMemoryBarrierWithGroupSync();
        if (lid < 32u) s_att64[lid] += s_att64[lid + 32u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 16u) s_att64[lid] += s_att64[lid + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 8u)  s_att64[lid] += s_att64[lid + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 4u)  s_att64[lid] += s_att64[lid + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (lid < 2u)  s_att64[lid] += s_att64[lid + 2u];
        GroupMemoryBarrierWithGroupSync();
        float ds = p * ((s_att64[0] + s_att64[1]) - d_dot) * f0;
        dq0 += ds * r_f32(srv2, kvb + lid);
        if (is128) dq1 += ds * r_f32(srv2, kvb + lid + 64u);
        GroupMemoryBarrierWithGroupSync();
    }
    w_f32(uav1, q_base + lid, dq0);
    if (is128) w_f32(uav1, q_base + lid + 64u, dq1);
}

[numthreads(64, 1, 1)]
void attn_bwd_dkv_64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = gid.x;
    uint lid = gtid.x;

    uint kv_h = idx % p3;
    uint tmp = idx / p3;
    uint j = tmp % p1;
    uint b = tmp / p1;

    uint hd = p4;
    bool is128 = (hd == 128u);
    uint kv_mul = p2 / p3;
    uint q_dim = p2 * hd;
    uint kv_dim = p3 * hd;
    uint kv_base = (b * p1 + j) * kv_dim + kv_h * hd;

    float v0 = r_f32(srv3, kv_base + lid);
    float v1 = is128 ? r_f32(srv3, kv_base + lid + 64u) : 0.0f;
    float dk0 = 0.0f, dk1 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;

    for (uint hmk = 0u; hmk < kv_mul; hmk++) {
        uint hk = kv_h * kv_mul + hmk;
        uint sk = j;
        for (; sk + 3u < p1; sk += 4u) {
            uint t0 = b * p1 + (sk + 0u);
            uint t1 = b * p1 + (sk + 1u);
            uint t2 = b * p1 + (sk + 2u);
            uint t3 = b * p1 + (sk + 3u);
            uint qb0 = t0 * q_dim + hk * hd;
            uint qb1 = t1 * q_dim + hk * hd;
            uint qb2 = t2 * q_dim + hk * hd;
            uint qb3 = t3 * q_dim + hk * hd;
            float do0_0 = r_f32(srv0, qb0 + lid);
            float do0_1 = r_f32(srv0, qb1 + lid);
            float do0_2 = r_f32(srv0, qb2 + lid);
            float do0_3 = r_f32(srv0, qb3 + lid);
            float4 prod4 = float4(do0_0 * v0, do0_1 * v0, do0_2 * v0, do0_3 * v0);
            float do1_0 = 0.0f, do1_1 = 0.0f, do1_2 = 0.0f, do1_3 = 0.0f;
            if (is128) {
                do1_0 = r_f32(srv0, qb0 + lid + 64u);
                do1_1 = r_f32(srv0, qb1 + lid + 64u);
                do1_2 = r_f32(srv0, qb2 + lid + 64u);
                do1_3 = r_f32(srv0, qb3 + lid + 64u);
                prod4 += float4(do1_0 * v1, do1_1 * v1, do1_2 * v1, do1_3 * v1);
            }
            s_att4[lid] = prod4;
            GroupMemoryBarrierWithGroupSync();
            if (lid < 32u) s_att4[lid] += s_att4[lid + 32u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 16u) s_att4[lid] += s_att4[lid + 16u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 8u)  s_att4[lid] += s_att4[lid + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 4u)  s_att4[lid] += s_att4[lid + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 2u)  s_att4[lid] += s_att4[lid + 2u];
            GroupMemoryBarrierWithGroupSync();
            float4 dvp4 = s_att4[0] + s_att4[1];
            float pk0 = rw_f32(uav0, (t0 * p2 + hk) * p1 + j);
            float pk1 = rw_f32(uav0, (t1 * p2 + hk) * p1 + j);
            float pk2 = rw_f32(uav0, (t2 * p2 + hk) * p1 + j);
            float pk3 = rw_f32(uav0, (t3 * p2 + hk) * p1 + j);
            float dsk0 = pk0 * (dvp4.x - r_f32(srv2, t0 * p2 + hk)) * f0;
            float dsk1 = pk1 * (dvp4.y - r_f32(srv2, t1 * p2 + hk)) * f0;
            float dsk2 = pk2 * (dvp4.z - r_f32(srv2, t2 * p2 + hk)) * f0;
            float dsk3 = pk3 * (dvp4.w - r_f32(srv2, t3 * p2 + hk)) * f0;
            dv0 += pk0 * do0_0 + pk1 * do0_1 + pk2 * do0_2 + pk3 * do0_3;
            dk0 += dsk0 * r_f32(srv1, qb0 + lid) + dsk1 * r_f32(srv1, qb1 + lid)
                 + dsk2 * r_f32(srv1, qb2 + lid) + dsk3 * r_f32(srv1, qb3 + lid);
            if (is128) {
                dv1 += pk0 * do1_0 + pk1 * do1_1 + pk2 * do1_2 + pk3 * do1_3;
                dk1 += dsk0 * r_f32(srv1, qb0 + lid + 64u) + dsk1 * r_f32(srv1, qb1 + lid + 64u)
                     + dsk2 * r_f32(srv1, qb2 + lid + 64u) + dsk3 * r_f32(srv1, qb3 + lid + 64u);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        for (; sk < p1; sk++) {
            uint t_qk = b * p1 + sk;
            uint qb = t_qk * q_dim + hk * hd;
            float pk = rw_f32(uav0, (t_qk * p2 + hk) * p1 + j);
            float d_dotk = r_f32(srv2, t_qk * p2 + hk);
            float do0 = r_f32(srv0, qb + lid);
            float do1 = is128 ? r_f32(srv0, qb + lid + 64u) : 0.0f;
            float prod = do0 * v0 + (is128 ? (do1 * v1) : 0.0f);
            s_att64[lid] = prod;
            GroupMemoryBarrierWithGroupSync();
            if (lid < 32u) s_att64[lid] += s_att64[lid + 32u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 16u) s_att64[lid] += s_att64[lid + 16u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 8u)  s_att64[lid] += s_att64[lid + 8u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 4u)  s_att64[lid] += s_att64[lid + 4u];
            GroupMemoryBarrierWithGroupSync();
            if (lid < 2u)  s_att64[lid] += s_att64[lid + 2u];
            GroupMemoryBarrierWithGroupSync();
            float dsk = pk * ((s_att64[0] + s_att64[1]) - d_dotk) * f0;
            dv0 += pk * do0;
            dk0 += dsk * r_f32(srv1, qb + lid);
            if (is128) {
                dv1 += pk * do1;
                dk1 += dsk * r_f32(srv1, qb + lid + 64u);
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    w_f32(uav1, kv_base + lid, dk0);
    w_f32(uav2, kv_base + lid, dv0);
    if (is128) {
        w_f32(uav1, kv_base + lid + 64u, dk1);
        w_f32(uav2, kv_base + lid + 64u, dv1);
    }
}

/* 6c. 1-Wavefront Tiled FlashAttention-2 in LDS (hd == 64, Br = 8, Bc = 8, 64 threads/WG, ~9 KB LDS) */
groupshared float4 s_fa_q[8][17];
groupshared float4 s_fa_k[8][17];
groupshared float4 s_fa_v[8][17];
groupshared float4 s_fa_do[8][17];
groupshared float  s_fa_p[8][9];
groupshared float  s_fa_s[8][9];

#pragma warning(disable : 4714)
[numthreads(8, 8, 1)]
void attn_fwd_tile64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint n_qblk = (p1 + 7u) >> 3u;
    uint idx = gid.x;
    uint q_blk = idx % n_qblk;
    uint tmp = idx / n_qblk;
    uint h = tmp % p2;
    uint b = tmp / p2;

    uint s0 = q_blk * 8u;
    uint sq = s0 + ly;
    bool q_ok = (sq < p1);
    uint kv_mul = p2 / p3;
    uint kv_h = h / kv_mul;
    uint q_dim = p2 * 64u;
    uint kv_dim = p3 * 64u;

    if (q_ok) {
        uint qb = ((b * p1 + sq) * q_dim + h * 64u) * 4u;
        s_fa_q[ly][lx]      = asfloat(srv0.Load4(qb + lx * 16u));
        s_fa_q[ly][lx + 8u] = asfloat(srv0.Load4(qb + (lx + 8u) * 16u));
    } else {
        s_fa_q[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_fa_q[ly][lx + 8u] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float4 o0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint k_limit = min(p1, s0 + 8u);

    for (uint k0 = 0u; k0 < k_limit; k0 += 8u) {
        uint sk = k0 + ly;
        bool k_ok = (sk < p1);
        uint kvb = ((b * p1 + sk) * kv_dim + kv_h * 64u) * 4u;
        if (k_ok) {
            s_fa_k[ly][lx]      = asfloat(srv1.Load4(kvb + lx * 16u));
            s_fa_k[ly][lx + 8u] = asfloat(srv1.Load4(kvb + (lx + 8u) * 16u));
            s_fa_v[ly][lx]      = asfloat(srv2.Load4(kvb + lx * 16u));
            s_fa_v[ly][lx + 8u] = asfloat(srv2.Load4(kvb + (lx + 8u) * 16u));
        } else {
            s_fa_k[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f); s_fa_k[ly][lx + 8u] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_fa_v[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f); s_fa_v[ly][lx + 8u] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        GroupMemoryBarrierWithGroupSync();

        float dot_qk = 0.0f;
        [unroll] for (uint d4 = 0u; d4 < 16u; d4++) dot_qk += dot(s_fa_q[ly][d4], s_fa_k[lx][d4]);
        bool valid_qk = q_ok && ((k0 + lx) <= sq) && ((k0 + lx) < p1);
        s_fa_s[ly][lx] = valid_qk ? (dot_qk * f0) : -1e30f;
        GroupMemoryBarrierWithGroupSync();

        float m_blk = -1e30f;
        [unroll] for (uint j0 = 0u; j0 < 8u; j0++) m_blk = max(m_blk, s_fa_s[ly][j0]);
        float m_new = max(m_i, m_blk);
        float alpha = (m_i > -1e20f) ? exp(m_i - m_new) : 0.0f;
        float sv_me = s_fa_s[ly][lx];
        s_fa_p[ly][lx] = (valid_qk && sv_me > -1e20f) ? exp(sv_me - m_new) : 0.0f;
        GroupMemoryBarrierWithGroupSync();
        float l_blk = 0.0f;
        [unroll] for (uint j1 = 0u; j1 < 8u; j1++) l_blk += s_fa_p[ly][j1];

        o0 = o0 * alpha;
        o1 = o1 * alpha;
        [unroll] for (uint j2 = 0u; j2 < 8u; j2++) {
            float pv = s_fa_p[ly][j2];
            o0 += pv * s_fa_v[j2][lx];
            o1 += pv * s_fa_v[j2][lx + 8u];
        }
        l_i = l_i * alpha + l_blk;
        m_i = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    if (q_ok) {
        float inv_l = 1.0f / max(l_i, 1e-12f);
        uint qb = ((b * p1 + sq) * q_dim + h * 64u) * 4u;
        uav0.Store4(qb + lx * 16u, asuint(o0 * inv_l));
        uav0.Store4(qb + (lx + 8u) * 16u, asuint(o1 * inv_l));
        if (lx == 0u) w_f32(uav1, (b * p1 + sq) * p2 + h, m_i + log(max(l_i, 1e-12f)));
    }
}

#pragma warning(disable : 4714)
[numthreads(8, 8, 1)]
void attn_bwd_dq_tile64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint n_qblk = (p1 + 7u) >> 3u;
    uint idx = gid.x;
    uint q_blk = idx % n_qblk;
    uint tmp = idx / n_qblk;
    uint h = tmp % p2;
    uint b = tmp / p2;

    uint s0 = q_blk * 8u;
    uint sq = s0 + ly;
    bool q_ok = (sq < p1);
    uint kv_mul = p2 / p3;
    uint kv_h = h / kv_mul;
    uint q_dim = p2 * 64u;
    uint kv_dim = p3 * 64u;
    uint qb = ((b * p1 + sq) * q_dim + h * 64u) * 4u;

    if (q_ok) {
        float4 do0 = asfloat(srv0.Load4(qb + lx * 16u));
        float4 do1 = asfloat(srv0.Load4(qb + (lx + 8u) * 16u));
        float4 ov0 = asfloat(uav3.Load4(qb + lx * 16u));
        float4 ov1 = asfloat(uav3.Load4(qb + (lx + 8u) * 16u));
        s_fa_do[ly][lx]      = do0;
        s_fa_do[ly][lx + 8u] = do1;
        s_fa_s[ly][lx] = dot(do0, ov0) + dot(do1, ov1);
        s_fa_q[ly][lx]      = asfloat(srv1.Load4(qb + lx * 16u));
        s_fa_q[ly][lx + 8u] = asfloat(srv1.Load4(qb + (lx + 8u) * 16u));
    } else {
        s_fa_do[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f); s_fa_do[ly][lx + 8u] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_fa_q[ly][lx]  = float4(0.0f, 0.0f, 0.0f, 0.0f); s_fa_q[ly][lx + 8u]  = float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_fa_s[ly][lx]  = 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    float D_i = 0.0f;
    [unroll] for (uint jd = 0u; jd < 8u; jd++) D_i += s_fa_s[ly][jd];
    if (q_ok && lx == 0u) w_f32(uav2, (b * p1 + sq) * p2 + h, D_i);
    float lse_i = q_ok ? rw_f32(uav0, (b * p1 + sq) * p2 + h) : 0.0f;

    float4 dq0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dq1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint k_limit = min(p1, s0 + 8u);
    for (uint k0 = 0u; k0 < k_limit; k0 += 8u) {
        uint sk = k0 + ly;
        bool k_ok = (sk < p1);
        uint kvb = ((b * p1 + sk) * kv_dim + kv_h * 64u) * 4u;
        if (k_ok) {
            s_fa_k[ly][lx]      = asfloat(srv2.Load4(kvb + lx * 16u));
            s_fa_k[ly][lx + 8u] = asfloat(srv2.Load4(kvb + (lx + 8u) * 16u));
            s_fa_v[ly][lx]      = asfloat(srv3.Load4(kvb + lx * 16u));
            s_fa_v[ly][lx + 8u] = asfloat(srv3.Load4(kvb + (lx + 8u) * 16u));
        } else {
            s_fa_k[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f); s_fa_k[ly][lx + 8u] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_fa_v[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f); s_fa_v[ly][lx + 8u] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        GroupMemoryBarrierWithGroupSync();

        float dot_qk = 0.0f, dp = 0.0f;
        [unroll] for (uint d4 = 0u; d4 < 16u; d4++) {
            dot_qk += dot(s_fa_q[ly][d4], s_fa_k[lx][d4]);
            dp += dot(s_fa_do[ly][d4], s_fa_v[lx][d4]);
        }
        bool valid_qk = q_ok && ((k0 + lx) <= sq) && ((k0 + lx) < p1);
        float p_val = valid_qk ? exp(dot_qk * f0 - lse_i) : 0.0f;
        s_fa_s[ly][lx] = p_val * (dp - D_i) * f0;
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint j1 = 0u; j1 < 8u; j1++) {
            float ds = s_fa_s[ly][j1];
            dq0 += ds * s_fa_k[j1][lx];
            dq1 += ds * s_fa_k[j1][lx + 8u];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (q_ok) {
        uav1.Store4(qb + lx * 16u, asuint(dq0));
        uav1.Store4(qb + (lx + 8u) * 16u, asuint(dq1));
    }
}

#pragma warning(disable : 4714)
[numthreads(8, 8, 1)]
void attn_bwd_dkv_tile64_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint n_kblk = (p1 + 7u) >> 3u;
    uint idx = gid.x;
    uint k_blk = idx % n_kblk;
    uint tmp = idx / n_kblk;
    uint kv_h = tmp % p3;
    uint b = tmp / p3;

    uint j0 = k_blk * 8u;
    uint sk_load = j0 + ly;
    uint sk_col  = j0 + lx;
    uint kv_mul = p2 / p3;
    uint q_dim = p2 * 64u;
    uint kv_dim = p3 * 64u;

    bool kv_ok = (sk_load < p1);
    uint kvb = ((b * p1 + sk_load) * kv_dim + kv_h * 64u) * 4u;
    if (kv_ok) {
        s_fa_k[ly][lx]      = asfloat(uav3.Load4(kvb + lx * 16u));
        s_fa_k[ly][lx + 8u] = asfloat(uav3.Load4(kvb + (lx + 8u) * 16u));
        s_fa_v[ly][lx]      = asfloat(srv3.Load4(kvb + lx * 16u));
        s_fa_v[ly][lx + 8u] = asfloat(srv3.Load4(kvb + (lx + 8u) * 16u));
    } else {
        s_fa_k[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f); s_fa_k[ly][lx + 8u] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_fa_v[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f); s_fa_v[ly][lx + 8u] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float4 dk0 = float4(0.0f, 0.0f, 0.0f, 0.0f), dk1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dv0 = float4(0.0f, 0.0f, 0.0f, 0.0f), dv1 = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint hmk = 0u; hmk < kv_mul; hmk++) {
        uint hk = kv_h * kv_mul + hmk;
        for (uint q0 = j0; q0 < p1; q0 += 8u) {
            uint sq = q0 + ly;
            bool q_ok = (sq < p1);
            uint qb = ((b * p1 + sq) * q_dim + hk * 64u) * 4u;
            if (q_ok) {
                s_fa_do[ly][lx]      = asfloat(srv0.Load4(qb + lx * 16u));
                s_fa_do[ly][lx + 8u] = asfloat(srv0.Load4(qb + (lx + 8u) * 16u));
                s_fa_q[ly][lx]       = asfloat(srv1.Load4(qb + lx * 16u));
                s_fa_q[ly][lx + 8u]  = asfloat(srv1.Load4(qb + (lx + 8u) * 16u));
            } else {
                s_fa_do[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f); s_fa_do[ly][lx + 8u] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                s_fa_q[ly][lx]  = float4(0.0f, 0.0f, 0.0f, 0.0f); s_fa_q[ly][lx + 8u]  = float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            GroupMemoryBarrierWithGroupSync();

            float dot_qk = 0.0f, dp = 0.0f;
            [unroll] for (uint d4 = 0u; d4 < 16u; d4++) {
                dot_qk += dot(s_fa_q[ly][d4], s_fa_k[lx][d4]);
                dp += dot(s_fa_do[ly][d4], s_fa_v[lx][d4]);
            }
            bool valid = q_ok && (sk_col < p1) && (sq >= sk_col);
            float lse_q = q_ok ? rw_f32(uav0, (b * p1 + sq) * p2 + hk) : 0.0f;
            float D_q   = q_ok ? r_f32(srv2, (b * p1 + sq) * p2 + hk) : 0.0f;
            float p_val = valid ? exp(dot_qk * f0 - lse_q) : 0.0f;
            s_fa_p[ly][lx] = p_val;
            s_fa_s[ly][lx] = p_val * (dp - D_q) * f0;
            GroupMemoryBarrierWithGroupSync();

            [unroll] for (uint qj = 0u; qj < 8u; qj++) {
                float pv = s_fa_p[qj][ly];
                float ds = s_fa_s[qj][ly];
                dv0 += pv * s_fa_do[qj][lx];
                dv1 += pv * s_fa_do[qj][lx + 8u];
                dk0 += ds * s_fa_q[qj][lx];
                dk1 += ds * s_fa_q[qj][lx + 8u];
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (kv_ok) {
        uav1.Store4(kvb + lx * 16u, asuint(dk0));
        uav1.Store4(kvb + (lx + 8u) * 16u, asuint(dk1));
        uav2.Store4(kvb + lx * 16u, asuint(dv0));
        uav2.Store4(kvb + (lx + 8u) * 16u, asuint(dv1));
    }
}

/* 6d. 1-Wavefront Tiled FlashAttention-2 in LDS (hd == 32, Br = 8, Bc = 8, 64 threads/WG, ~4.9 KB LDS) */
groupshared float4 s_fa32_q[8][9];
groupshared float4 s_fa32_k[8][9];
groupshared float4 s_fa32_v[8][9];
groupshared float4 s_fa32_do[8][9];
groupshared float  s_fa32_p[8][9];
groupshared float  s_fa32_s[8][9];
groupshared float  s_fa32_lse[8];
groupshared float  s_fa32_d[8];

#pragma warning(disable : 4714)
[numthreads(8, 8, 1)]
void attn_fwd_tile32_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint n_qblk = (p1 + 7u) >> 3u;
    uint idx = gid.x;
    uint q_blk = idx % n_qblk;
    uint tmp = idx / n_qblk;
    uint h = tmp % p2;
    uint b = tmp / p2;

    uint s0 = q_blk * 8u;
    uint sq = s0 + ly;
    bool q_ok = (sq < p1);
    uint kv_mul = p2 / p3;
    uint kv_h = h / kv_mul;
    uint q_dim = p2 * 32u;
    uint kv_dim = p3 * 32u;

    if (q_ok) {
        uint qb = ((b * p1 + sq) * q_dim + h * 32u) * 4u;
        s_fa32_q[ly][lx] = asfloat(srv0.Load4(qb + lx * 16u));
    } else {
        s_fa32_q[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float4 o0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint k_limit = min(p1, s0 + 8u);

    for (uint k0 = 0u; k0 < k_limit; k0 += 8u) {
        uint sk = k0 + ly;
        bool k_ok = (sk < p1);
        uint kvb = ((b * p1 + sk) * kv_dim + kv_h * 32u) * 4u;
        if (k_ok) {
            s_fa32_k[ly][lx] = asfloat(srv1.Load4(kvb + lx * 16u));
            s_fa32_v[ly][lx] = asfloat(srv2.Load4(kvb + lx * 16u));
        } else {
            s_fa32_k[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_fa32_v[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        GroupMemoryBarrierWithGroupSync();

        float dot_qk = 0.0f;
        [unroll] for (uint d4 = 0u; d4 < 8u; d4++) dot_qk += dot(s_fa32_q[ly][d4], s_fa32_k[lx][d4]);
        bool valid_qk = q_ok && ((k0 + lx) <= sq) && ((k0 + lx) < p1);
        s_fa32_s[ly][lx] = valid_qk ? (dot_qk * f0) : -1e30f;
        GroupMemoryBarrierWithGroupSync();

        float m_blk = -1e30f;
        [unroll] for (uint j0 = 0u; j0 < 8u; j0++) m_blk = max(m_blk, s_fa32_s[ly][j0]);
        float m_new = max(m_i, m_blk);
        float alpha = (m_i > -1e20f) ? exp(m_i - m_new) : 0.0f;
        float sv_me = s_fa32_s[ly][lx];
        s_fa32_p[ly][lx] = (valid_qk && sv_me > -1e20f) ? exp(sv_me - m_new) : 0.0f;
        GroupMemoryBarrierWithGroupSync();
        float l_blk = 0.0f;
        [unroll] for (uint j1 = 0u; j1 < 8u; j1++) l_blk += s_fa32_p[ly][j1];

        o0 = o0 * alpha;
        [unroll] for (uint j2 = 0u; j2 < 8u; j2++) {
            o0 += s_fa32_p[ly][j2] * s_fa32_v[j2][lx];
        }
        l_i = l_i * alpha + l_blk;
        m_i = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    if (q_ok) {
        float inv_l = 1.0f / max(l_i, 1e-12f);
        uint qb = ((b * p1 + sq) * q_dim + h * 32u) * 4u;
        uav0.Store4(qb + lx * 16u, asuint(o0 * inv_l));
        if (lx == 0u) w_f32(uav1, (b * p1 + sq) * p2 + h, m_i + log(max(l_i, 1e-12f)));
    }
}

#pragma warning(disable : 4714)
[numthreads(8, 8, 1)]
void attn_bwd_dq_tile32_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint n_qblk = (p1 + 7u) >> 3u;
    uint idx = gid.x;
    uint q_blk = idx % n_qblk;
    uint tmp = idx / n_qblk;
    uint h = tmp % p2;
    uint b = tmp / p2;

    uint s0 = q_blk * 8u;
    uint sq = s0 + ly;
    bool q_ok = (sq < p1);
    uint kv_mul = p2 / p3;
    uint kv_h = h / kv_mul;
    uint q_dim = p2 * 32u;
    uint kv_dim = p3 * 32u;
    uint qb = ((b * p1 + sq) * q_dim + h * 32u) * 4u;

    if (q_ok) {
        float4 do0 = asfloat(srv0.Load4(qb + lx * 16u));
        float4 ov0 = asfloat(uav3.Load4(qb + lx * 16u));
        s_fa32_do[ly][lx] = do0;
        s_fa32_s[ly][lx]  = dot(do0, ov0);
        s_fa32_q[ly][lx]  = asfloat(srv1.Load4(qb + lx * 16u));
    } else {
        s_fa32_do[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_fa32_q[ly][lx]  = float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_fa32_s[ly][lx]  = 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    float D_i = 0.0f;
    [unroll] for (uint jd = 0u; jd < 8u; jd++) D_i += s_fa32_s[ly][jd];
    if (q_ok && lx == 0u) w_f32(uav2, (b * p1 + sq) * p2 + h, D_i);
    float lse_i = q_ok ? rw_f32(uav0, (b * p1 + sq) * p2 + h) : 0.0f;

    float4 dq0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint k_limit = min(p1, s0 + 8u);
    for (uint k0 = 0u; k0 < k_limit; k0 += 8u) {
        uint sk = k0 + ly;
        bool k_ok = (sk < p1);
        uint kvb = ((b * p1 + sk) * kv_dim + kv_h * 32u) * 4u;
        if (k_ok) {
            s_fa32_k[ly][lx] = asfloat(srv2.Load4(kvb + lx * 16u));
            s_fa32_v[ly][lx] = asfloat(srv3.Load4(kvb + lx * 16u));
        } else {
            s_fa32_k[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_fa32_v[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        GroupMemoryBarrierWithGroupSync();

        float dot_qk = 0.0f, dp = 0.0f;
        [unroll] for (uint d4 = 0u; d4 < 8u; d4++) {
            dot_qk += dot(s_fa32_q[ly][d4], s_fa32_k[lx][d4]);
            dp += dot(s_fa32_do[ly][d4], s_fa32_v[lx][d4]);
        }
        bool valid_qk = q_ok && ((k0 + lx) <= sq) && ((k0 + lx) < p1);
        float p_val = valid_qk ? exp(dot_qk * f0 - lse_i) : 0.0f;
        s_fa32_s[ly][lx] = p_val * (dp - D_i) * f0;
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint j1 = 0u; j1 < 8u; j1++) {
            dq0 += s_fa32_s[ly][j1] * s_fa32_k[j1][lx];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (q_ok) {
        uav1.Store4(qb + lx * 16u, asuint(dq0));
    }
}

#pragma warning(disable : 4714)
[numthreads(8, 8, 1)]
void attn_bwd_dkv_tile32_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint n_kblk = (p1 + 7u) >> 3u;
    uint idx = gid.x;
    uint k_blk = idx % n_kblk;
    uint tmp = idx / n_kblk;
    uint kv_h = tmp % p3;
    uint b = tmp / p3;

    uint j0 = k_blk * 8u;
    uint sk_load = j0 + ly;
    uint sk_col  = j0 + lx;
    uint kv_mul = p2 / p3;
    uint q_dim = p2 * 32u;
    uint kv_dim = p3 * 32u;

    bool kv_ok = (sk_load < p1);
    uint kvb = ((b * p1 + sk_load) * kv_dim + kv_h * 32u) * 4u;
    if (kv_ok) {
        s_fa32_k[ly][lx] = asfloat(uav3.Load4(kvb + lx * 16u));
        s_fa32_v[ly][lx] = asfloat(srv3.Load4(kvb + lx * 16u));
    } else {
        s_fa32_k[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_fa32_v[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float4 dk0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dv0 = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint hmk = 0u; hmk < kv_mul; hmk++) {
        uint hk = kv_h * kv_mul + hmk;
        for (uint q0 = j0; q0 < p1; q0 += 8u) {
            uint sq = q0 + ly;
            bool q_ok = (sq < p1);
            uint qb = ((b * p1 + sq) * q_dim + hk * 32u) * 4u;
            if (q_ok) {
                s_fa32_do[ly][lx] = asfloat(srv0.Load4(qb + lx * 16u));
                s_fa32_q[ly][lx]  = asfloat(srv1.Load4(qb + lx * 16u));
                if (lx == 0u) {
                    s_fa32_lse[ly] = rw_f32(uav0, (b * p1 + sq) * p2 + hk);
                    s_fa32_d[ly]   = r_f32(srv2, (b * p1 + sq) * p2 + hk);
                }
            } else {
                s_fa32_do[ly][lx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                s_fa32_q[ly][lx]  = float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (lx == 0u) {
                    s_fa32_lse[ly] = 0.0f;
                    s_fa32_d[ly]   = 0.0f;
                }
            }
            GroupMemoryBarrierWithGroupSync();

            float dot_qk = 0.0f, dp = 0.0f;
            [unroll] for (uint d4 = 0u; d4 < 8u; d4++) {
                dot_qk += dot(s_fa32_q[ly][d4], s_fa32_k[lx][d4]);
                dp += dot(s_fa32_do[ly][d4], s_fa32_v[lx][d4]);
            }
            bool valid = q_ok && (sk_col < p1) && (sq >= sk_col);
            float p_val = valid ? exp(dot_qk * f0 - s_fa32_lse[ly]) : 0.0f;
            s_fa32_p[ly][lx] = p_val;
            s_fa32_s[ly][lx] = p_val * (dp - s_fa32_d[ly]) * f0;
            GroupMemoryBarrierWithGroupSync();

            [unroll] for (uint qj = 0u; qj < 8u; qj++) {
                dv0 += s_fa32_p[qj][ly] * s_fa32_do[qj][lx];
                dk0 += s_fa32_s[qj][ly] * s_fa32_q[qj][lx];
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (kv_ok) {
        uav1.Store4(kvb + lx * 16u, asuint(dk0));
        uav2.Store4(kvb + lx * 16u, asuint(dv0));
    }
}

/* 7. ReLU^2 GLU Fwd & Bwd: p0=total */
[numthreads(64, 1, 1)]
void relu2_glu_fwd_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i0 = tid.x * 4u;
    if (i0 + 4u <= p0) {
        uint off = i0 * 4u;
        float4 h1 = asfloat(srv0.Load4(off));
        float4 h3 = asfloat(srv1.Load4(off));
        float4 r  = max(h1, float4(0.0f, 0.0f, 0.0f, 0.0f));
        uav0.Store4(off, asuint((r * r) * h3));
    } else {
        for (uint k = i0; k < p0 && k < i0 + 4u; k++) {
            float h1 = r_f32(srv0, k);
            float h3 = r_f32(srv1, k);
            float a = (h1 > 0.0f) ? (h1 * h1) : 0.0f;
            w_f32(uav0, k, a * h3);
        }
    }
}

/* srv0=h1, srv1=h3, srv2=d_out, uav0=d_h1, uav1=d_h3 */
[numthreads(64, 1, 1)]
void relu2_glu_bwd_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i0 = tid.x * 4u;
    if (i0 + 4u <= p0) {
        uint off = i0 * 4u;
        float4 h1 = asfloat(srv0.Load4(off));
        float4 h3 = asfloat(srv1.Load4(off));
        float4 d  = asfloat(srv2.Load4(off));
        float4 r  = max(h1, float4(0.0f, 0.0f, 0.0f, 0.0f));
        float4 a  = r * r;
        float4 da = 2.0f * r;
        uav0.Store4(off, asuint(d * h3 * da));
        uav1.Store4(off, asuint(d * a));
    } else {
        for (uint k = i0; k < p0 && k < i0 + 4u; k++) {
            float h1 = r_f32(srv0, k);
            float h3 = r_f32(srv1, k);
            float d  = r_f32(srv2, k);
            float a  = (h1 > 0.0f) ? (h1 * h1) : 0.0f;
            float da = (h1 > 0.0f) ? (2.0f * h1) : 0.0f;
            w_f32(uav0, k, d * h3 * da);
            w_f32(uav1, k, d * a);
        }
    }
}

/* 8. Vector Add & Zero: p0=n */
[numthreads(64, 1, 1)]
void vec_add_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < p0) w_f32(uav0, i, rw_f32(uav0, i) + r_f32(srv0, i));
}

[numthreads(64, 1, 1)]
void zero_buf_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i0 = tid.x * 4u;
    if (i0 + 4u <= p0) {
        uav0.Store4(i0 * 4u, uint4(0u, 0u, 0u, 0u));
    } else {
        for (uint k = i0; k < p0 && k < i0 + 4u; k++) w_f32(uav0, k, 0.0f);
    }
}

/* 9. Cross-Entropy Fwd/Bwd: p0=N_tok, p1=V, f0=inv_valid_count
 *    srv0=targets, uav0=logits (overwritten with d_logits!), uav1=loss_out[N_tok] */
groupshared float s_ce_tgt;

[numthreads(256, 1, 1)]
void cross_entropy_fwd_bwd_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint t = gid.x;
    uint lid = gtid.x;
    if (t >= p0) return;

    int tgt = asint(srv0.Load(t * 4u));
    uint base = t * p1;
    if (tgt < 0 || (uint)tgt >= p1) {
        if (lid == 0u) w_f32(uav1, t, 0.0f);
        for (uint v = lid; v < p1; v += 256u) w_f32(uav0, base + v, 0.0f);
        return;
    }

    if (lid == 0u) s_ce_tgt = rw_f32(uav0, base + (uint)tgt);
    float mx = -1e30f;
    for (uint v2 = lid; v2 < p1; v2 += 256u) {
        float x = rw_f32(uav0, base + v2);
        if (x > mx) mx = x;
    }
    s_red256[lid] = mx;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s && s_red256[lid + s] > s_red256[lid]) s_red256[lid] = s_red256[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float row_max = s_red256[0];

    float sum_exp = 0.0f;
    for (uint v3 = lid; v3 < p1; v3 += 256u) {
        float ev = exp(rw_f32(uav0, base + v3) - row_max);
        w_f32(uav0, base + v3, ev);
        sum_exp += ev;
    }
    s_red256[lid] = sum_exp;
    GroupMemoryBarrierWithGroupSync();
    for (uint s2 = 128u; s2 > 0u; s2 >>= 1u) {
        if (lid < s2) s_red256[lid] += s_red256[lid + s2];
        GroupMemoryBarrierWithGroupSync();
    }
    float lsum = max(s_red256[0], 1e-12f);
    float inv_l = 1.0f / lsum;
    if (lid == 0u) {
        w_f32(uav1, t, -(s_ce_tgt - row_max - log(lsum)));
    }
    for (uint v4 = lid; v4 < p1; v4 += 256u) {
        float p = rw_f32(uav0, base + v4) * inv_l;
        float g = (p - ((v4 == (uint)tgt) ? 1.0f : 0.0f)) * f0;
        w_f32(uav0, base + v4, g);
    }
}

/* 10. AdamW Step: p0=n, f0=lr, f1=wd; srv0=lr_scale_buf[0] (or unused), uav0=W, uav1=dW, uav2=M, uav3=V
 *     Wait: pack beta1, beta2, eps, bc1, bc2 via srv0 params buffer! */
[numthreads(256, 1, 1)]
void adamw_step_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i0 = tid.x * 4u;
    if (i0 >= p0) return;
    float4 ap0 = asfloat(srv0.Load4(0u));
    float4 ap1 = asfloat(srv0.Load4(16u));
    float lr = ap0.x, wd = ap0.y, b1 = ap0.z, b2 = ap0.w;
    float ep = ap1.x, inv_bc1 = ap1.y, inv_bc2 = ap1.z, gs = ap1.w;
    float wd_mul = 1.0f - lr * wd;
    float om_b1 = 1.0f - b1;
    float om_b2 = 1.0f - b2;

    if (i0 + 4u <= p0) {
        uint off = i0 * 4u;
        float4 w = asfloat(uav0.Load4(off));
        float4 g = asfloat(uav1.Load4(off)) * gs;
        float4 m = asfloat(uav2.Load4(off));
        float4 v = asfloat(uav3.Load4(off));
        m = b1 * m + om_b1 * g;
        v = b2 * v + om_b2 * (g * g);
        float4 mhat = m * inv_bc1;
        float4 vhat = v * inv_bc2;
        w = w * wd_mul - lr * (mhat / (sqrt(vhat) + ep));
        uav0.Store4(off, asuint(w));
        uav2.Store4(off, asuint(m));
        uav3.Store4(off, asuint(v));
    } else {
        for (uint k = i0; k < p0 && k < i0 + 4u; k++) {
            float w = rw_f32(uav0, k);
            float g = rw_f32(uav1, k) * gs;
            float m = rw_f32(uav2, k);
            float v = rw_f32(uav3, k);
            m = b1 * m + om_b1 * g;
            v = b2 * v + om_b2 * g * g;
            float mhat = m * inv_bc1;
            float vhat = v * inv_bc2;
            w = w * wd_mul - lr * (mhat / (sqrt(vhat) + ep));
            w_f32(uav0, k, w);
            w_f32(uav2, k, m);
            w_f32(uav3, k, v);
        }
    }
}

/* 11. Muon (NS5) Optimizer Kernels */
[numthreads(64, 1, 1)]
void muon_nesterov_prep_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p0) return;
    float g = r_f32(srv0, i);
    float m = f0 * rw_f32(uav0, i) + g;
    w_f32(uav0, i, m);
    w_f32(uav1, i, g + f0 * m);
}

[numthreads(256, 1, 1)]
void muon_frob_partial_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    uint idx = gid.x * 256u + lid;
    uint stride = max(p1, 1u) * 256u;
    float ss = 0.0f;
    for (uint i = idx; i < p0; i += stride) {
        float x = r_f32(srv0, i);
        ss += x * x;
    }
    s_red256[lid] = ss;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) s_red256[lid] += s_red256[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) w_f32(uav0, gid.x, s_red256[0]);
}

groupshared float s_red64_m[64];
[numthreads(64, 1, 1)]
void muon_frob_inv_gcn(uint3 gtid : SV_GroupThreadID) {
    uint lid = gtid.x;
    float ss = 0.0f;
    for (uint i = lid; i < p0; i += 64u) ss += r_f32(srv0, i);
    s_red64_m[lid] = ss;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) s_red64_m[lid] += s_red64_m[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) w_f32(uav0, 0u, 1.0f / (sqrt(s_red64_m[0]) + 1e-7f));
}

[numthreads(64, 1, 1)]
void muon_scale_buf_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p0) return;
    w_f32(uav0, i, rw_f32(uav0, i) * r_f32(srv0, 0u));
}

[numthreads(64, 1, 1)]
void muon_axpby_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p0) return;
    float a = (p1 != 0u) ? rw_f32(uav0, i) : r_f32(srv0, i);
    float b = r_f32(srv1, i);
    w_f32(uav0, i, f0 * a + f1 * b);
}

[numthreads(64, 1, 1)]
void muon_apply_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p0) return;
    w_f32(uav0, i, rw_f32(uav0, i) * f1 - f0 * r_f32(srv0, i));
}
