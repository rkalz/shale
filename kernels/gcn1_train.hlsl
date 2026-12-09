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
groupshared float s_A[16][65];
groupshared float s_B[16][65];

[numthreads(16, 16, 1)]
void sgemm_nn_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lx = gtid.x, ly = gtid.y;
    uint row0 = gid.y * 64u + ly * 4u;
    uint col0 = gid.x * 64u + lx * 4u;
    uint tid = ly * 16u + lx;
    bool b_aligned = ((p1 & 3u) == 0u) && ((gid.x * 64u + 64u) <= p1);
    bool a_k_aligned = ((p2 & 3u) == 0u);

    float acc[4][4];
    [unroll] for (uint i = 0; i < 4; i++) [unroll] for (uint j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0u; k0 < p2; k0 += 16u) {
        if (b_aligned && a_k_aligned && (k0 + 16u) <= p2) {
            uint r_loc = tid >> 2u;
            uint k_loc = (tid & 3u) * 4u;
            uint gr = gid.y * 64u + r_loc;
            if (gr < p0) {
                uint4 av = srv0.Load4((gr * p2 + k0 + k_loc) * 4u);
                s_A[k_loc + 0u][r_loc] = asfloat(av.x);
                s_A[k_loc + 1u][r_loc] = asfloat(av.y);
                s_A[k_loc + 2u][r_loc] = asfloat(av.z);
                s_A[k_loc + 3u][r_loc] = asfloat(av.w);
            } else {
                s_A[k_loc + 0u][r_loc] = 0.0f; s_A[k_loc + 1u][r_loc] = 0.0f;
                s_A[k_loc + 2u][r_loc] = 0.0f; s_A[k_loc + 3u][r_loc] = 0.0f;
            }
            uint br = tid >> 4u, bc4 = (tid & 15u) * 4u;
            uint4 bv = srv1.Load4(((k0 + br) * p1 + (gid.x * 64u + bc4)) * 4u);
            s_B[br][bc4 + 0u] = asfloat(bv.x);
            s_B[br][bc4 + 1u] = asfloat(bv.y);
            s_B[br][bc4 + 2u] = asfloat(bv.z);
            s_B[br][bc4 + 3u] = asfloat(bv.w);
        } else {
            for (uint idx = tid; idx < 1024u; idx += 256u) {
                uint ar = idx / 16u, ac = idx & 15u;
                uint gr = gid.y * 64u + ar, gc = k0 + ac;
                s_A[ac][ar] = (gr < p0 && gc < p2) ? r_f32(srv0, gr * p2 + gc) : 0.0f;

                uint br = idx / 64u, bc = idx & 63u;
                uint gbr = k0 + br, gbc = gid.x * 64u + bc;
                s_B[br][bc] = (gbr < p2 && gbc < p1) ? r_f32(srv1, gbr * p1 + gbc) : 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint k = 0u; k < 16u; k++) {
            float a0 = s_A[k][ly * 4u + 0u], a1 = s_A[k][ly * 4u + 1u];
            float a2 = s_A[k][ly * 4u + 2u], a3 = s_A[k][ly * 4u + 3u];
            float b0 = s_B[k][lx * 4u + 0u], b1 = s_B[k][lx * 4u + 1u];
            float b2 = s_B[k][lx * 4u + 2u], b3 = s_B[k][lx * 4u + 3u];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (((p1 & 3u) == 0u) && ((col0 + 4u) <= p1) && (f1 == 0.0f)) {
        for (uint oi = 0u; oi < 4u; oi++) {
            uint gr = row0 + oi;
            if (gr >= p0) continue;
            uint4 ov = uint4(asuint(f0 * acc[oi][0]), asuint(f0 * acc[oi][1]),
                             asuint(f0 * acc[oi][2]), asuint(f0 * acc[oi][3]));
            uav0.Store4((gr * p1 + col0) * 4u, ov);
        }
    } else {
        for (uint oi2 = 0u; oi2 < 4u; oi2++) {
            uint gr = row0 + oi2;
            if (gr >= p0) continue;
            for (uint oj = 0u; oj < 4u; oj++) {
                uint gc = col0 + oj;
                if (gc >= p1) continue;
                float v = f0 * acc[oi2][oj];
                if (f1 != 0.0f) v += f1 * rw_f32(uav0, gr * p1 + gc);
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
    bool k_aligned = ((p2 & 3u) == 0u);

    float acc[4][4];
    [unroll] for (uint i = 0; i < 4; i++) [unroll] for (uint j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0u; k0 < p2; k0 += 16u) {
        if (k_aligned && (k0 + 16u) <= p2) {
            uint r_loc = tid >> 2u;
            uint k_loc = (tid & 3u) * 4u;
            uint gr = gid.y * 64u + r_loc;
            if (gr < p0) {
                uint4 av = srv0.Load4((gr * p2 + k0 + k_loc) * 4u);
                s_A[k_loc + 0u][r_loc] = asfloat(av.x);
                s_A[k_loc + 1u][r_loc] = asfloat(av.y);
                s_A[k_loc + 2u][r_loc] = asfloat(av.z);
                s_A[k_loc + 3u][r_loc] = asfloat(av.w);
            } else {
                s_A[k_loc + 0u][r_loc] = 0.0f; s_A[k_loc + 1u][r_loc] = 0.0f;
                s_A[k_loc + 2u][r_loc] = 0.0f; s_A[k_loc + 3u][r_loc] = 0.0f;
            }
            uint gbn = gid.x * 64u + r_loc;
            if (gbn < p1) {
                uint4 bv = srv1.Load4((gbn * p2 + k0 + k_loc) * 4u);
                s_B[k_loc + 0u][r_loc] = asfloat(bv.x);
                s_B[k_loc + 1u][r_loc] = asfloat(bv.y);
                s_B[k_loc + 2u][r_loc] = asfloat(bv.z);
                s_B[k_loc + 3u][r_loc] = asfloat(bv.w);
            } else {
                s_B[k_loc + 0u][r_loc] = 0.0f; s_B[k_loc + 1u][r_loc] = 0.0f;
                s_B[k_loc + 2u][r_loc] = 0.0f; s_B[k_loc + 3u][r_loc] = 0.0f;
            }
        } else {
            for (uint idx = tid; idx < 1024u; idx += 256u) {
                uint ar = idx / 16u, ac = idx & 15u;
                uint gr = gid.y * 64u + ar, gc = k0 + ac;
                s_A[ac][ar] = (gr < p0 && gc < p2) ? r_f32(srv0, gr * p2 + gc) : 0.0f;

                /* B is [N, K], so B^T[k, n] = B[n, k] */
                uint bc = idx / 16u, bk = idx & 15u;
                uint gbn = gid.x * 64u + bc, gbk = k0 + bk;
                s_B[bk][bc] = (gbn < p1 && gbk < p2) ? r_f32(srv1, gbn * p2 + gbk) : 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint k = 0u; k < 16u; k++) {
            float a0 = s_A[k][ly * 4u + 0u], a1 = s_A[k][ly * 4u + 1u];
            float a2 = s_A[k][ly * 4u + 2u], a3 = s_A[k][ly * 4u + 3u];
            float b0 = s_B[k][lx * 4u + 0u], b1 = s_B[k][lx * 4u + 1u];
            float b2 = s_B[k][lx * 4u + 2u], b3 = s_B[k][lx * 4u + 3u];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (((p1 & 3u) == 0u) && ((col0 + 4u) <= p1) && (f1 == 0.0f)) {
        for (uint oi = 0u; oi < 4u; oi++) {
            uint gr = row0 + oi;
            if (gr >= p0) continue;
            uint4 ov = uint4(asuint(f0 * acc[oi][0]), asuint(f0 * acc[oi][1]),
                             asuint(f0 * acc[oi][2]), asuint(f0 * acc[oi][3]));
            uav0.Store4((gr * p1 + col0) * 4u, ov);
        }
    } else {
        for (uint oi2 = 0u; oi2 < 4u; oi2++) {
            uint gr = row0 + oi2;
            if (gr >= p0) continue;
            for (uint oj = 0u; oj < 4u; oj++) {
                uint gc = col0 + oj;
                if (gc >= p1) continue;
                float v = f0 * acc[oi2][oj];
                if (f1 != 0.0f) v += f1 * rw_f32(uav0, gr * p1 + gc);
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

    float acc[4][4];
    [unroll] for (uint i = 0; i < 4; i++) [unroll] for (uint j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (uint k0 = 0u; k0 < p2; k0 += 16u) {
        if (mn_aligned && (k0 + 16u) <= p2) {
            uint ak = tid >> 4u, am4 = (tid & 15u) * 4u;
            uint4 av = srv0.Load4(((k0 + ak) * p0 + (gid.y * 64u + am4)) * 4u);
            s_A[ak][am4 + 0u] = asfloat(av.x);
            s_A[ak][am4 + 1u] = asfloat(av.y);
            s_A[ak][am4 + 2u] = asfloat(av.z);
            s_A[ak][am4 + 3u] = asfloat(av.w);

            uint4 bv = srv1.Load4(((k0 + ak) * p1 + (gid.x * 64u + am4)) * 4u);
            s_B[ak][am4 + 0u] = asfloat(bv.x);
            s_B[ak][am4 + 1u] = asfloat(bv.y);
            s_B[ak][am4 + 2u] = asfloat(bv.z);
            s_B[ak][am4 + 3u] = asfloat(bv.w);
        } else {
            for (uint idx = tid; idx < 1024u; idx += 256u) {
                /* A is [K, M], so A^T[m, k] = A[k, m] */
                uint ak = idx / 64u, am = idx & 63u;
                uint gak = k0 + ak, gam = gid.y * 64u + am;
                s_A[ak][am] = (gak < p2 && gam < p0) ? r_f32(srv0, gak * p0 + gam) : 0.0f;

                uint br = idx / 64u, bc = idx & 63u;
                uint gbr = k0 + br, gbc = gid.x * 64u + bc;
                s_B[br][bc] = (gbr < p2 && gbc < p1) ? r_f32(srv1, gbr * p1 + gbc) : 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint k = 0u; k < 16u; k++) {
            float a0 = s_A[k][ly * 4u + 0u], a1 = s_A[k][ly * 4u + 1u];
            float a2 = s_A[k][ly * 4u + 2u], a3 = s_A[k][ly * 4u + 3u];
            float b0 = s_B[k][lx * 4u + 0u], b1 = s_B[k][lx * 4u + 1u];
            float b2 = s_B[k][lx * 4u + 2u], b3 = s_B[k][lx * 4u + 3u];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (((p1 & 3u) == 0u) && ((col0 + 4u) <= p1) && (f1 == 0.0f)) {
        for (uint oi = 0u; oi < 4u; oi++) {
            uint gr = row0 + oi;
            if (gr >= p0) continue;
            uint4 ov = uint4(asuint(f0 * acc[oi][0]), asuint(f0 * acc[oi][1]),
                             asuint(f0 * acc[oi][2]), asuint(f0 * acc[oi][3]));
            uav0.Store4((gr * p1 + col0) * 4u, ov);
        }
    } else {
        for (uint oi2 = 0u; oi2 < 4u; oi2++) {
            uint gr = row0 + oi2;
            if (gr >= p0) continue;
            for (uint oj = 0u; oj < 4u; oj++) {
                uint gc = col0 + oj;
                if (gc >= p1) continue;
                float v = f0 * acc[oi2][oj];
                if (f1 != 0.0f) v += f1 * rw_f32(uav0, gr * p1 + gc);
                w_f32(uav0, gr * p1 + gc, v);
            }
        }
    }
}

/* 2. BitNet b1.58 STE Quantize: p0=rows, p1=cols. srv0=W_master, uav0=W_q */
groupshared float s_red256[256];
[numthreads(256, 1, 1)]
void quantize_ste_t158_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    uint lid = gtid.x;
    if (row >= p0) return;

    uint base = row * p1;
    float sum_abs = 0.0f;
    for (uint c = lid; c < p1; c += 256u) {
        sum_abs += abs(r_f32(srv0, base + c));
    }
    s_red256[lid] = sum_abs;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) s_red256[lid] += s_red256[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float mean_abs = s_red256[0] / (float)p1;
    float inv = (mean_abs > 1e-8f) ? (1.0f / mean_abs) : 0.0f;
    for (uint c2 = lid; c2 < p1; c2 += 256u) {
        float w = r_f32(srv0, base + c2);
        float q = clamp(round(w * inv), -1.0f, 1.0f) * mean_abs;
        w_f32(uav0, base + c2, q);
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
[numthreads(256, 1, 1)]
void rmsnorm_fwd_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint t = gid.x;
    uint lid = gtid.x;
    if (t >= p0) return;

    uint base = t * p1;
    float ss = 0.0f;
    for (uint i = lid; i < p1; i += 256u) {
        float x = r_f32(srv0, base + i);
        ss += x * x;
    }
    s_red256[lid] = ss;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) s_red256[lid] += s_red256[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv = rsqrt(s_red256[0] / (float)p1 + f0);
    if (lid == 0u) w_f32(uav1, t, inv);
    for (uint i2 = lid; i2 < p1; i2 += 256u) {
        w_f32(uav0, base + i2, r_f32(srv0, base + i2) * inv * r_f32(srv1, i2));
    }
}

/* rmsnorm_bwd_dx: srv0=dY, srv1=X, srv2=W, srv3=inv_rms, uav0=dX (accumulates!) */
[numthreads(256, 1, 1)]
void rmsnorm_bwd_dx_gcn(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint t = gid.x;
    uint lid = gtid.x;
    if (t >= p0) return;

    uint base = t * p1;
    float inv = r_f32(srv3, t);
    float dot_sum = 0.0f;
    for (uint i = lid; i < p1; i += 256u) {
        float dy = r_f32(srv0, base + i);
        float x  = r_f32(srv1, base + i);
        float w  = r_f32(srv2, i);
        dot_sum += dy * w * x;
    }
    s_red256[lid] = dot_sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) s_red256[lid] += s_red256[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float coeff = (s_red256[0] * inv * inv) / (float)p1;
    for (uint i2 = lid; i2 < p1; i2 += 256u) {
        float dy = r_f32(srv0, base + i2);
        float x  = r_f32(srv1, base + i2);
        float w  = r_f32(srv2, i2);
        float dx = inv * (dy * w - x * coeff);
        w_f32(uav0, base + i2, rw_f32(uav0, base + i2) + dx);
    }
}

/* rmsnorm_bwd_dw: p0=N_tok, p1=d. srv0=dY, srv1=X, srv2=inv_rms, uav0=dW (accumulates!) */
[numthreads(64, 1, 1)]
void rmsnorm_bwd_dw_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p1) return;
    float acc = 0.0f;
    for (uint t = 0u; t < p0; t++) {
        float dy  = r_f32(srv0, t * p1 + i);
        float x   = r_f32(srv1, t * p1 + i);
        float inv = r_f32(srv2, t);
        acc += dy * x * inv;
    }
    w_f32(uav0, i, rw_f32(uav0, i) + acc);
}

/* 5. RoPE Fwd/Bwd: p0=N_tok, p1=n_heads, p2=head_dim, p3=seq_len, p4=dir (+1 or -1)
 *    srv0=rope_cos, srv1=rope_sin, uav0=X */
[numthreads(64, 1, 1)]
void rope_fwd_bwd_gcn(uint3 tid : SV_DispatchThreadID) {
    uint half_hd = p2 >> 1u;
    uint idx = tid.x;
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
    float s = r_f32(srv1, pos * half_hd + d) * ((p4 == 0u) ? 1.0f : -1.0f);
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

    float m_max = -1e30f;
    for (uint j = 0u; j <= s; j++) {
        uint k_base = (b * p1 + j) * kv_dim + kv_h * hd;
        float dot = 0.0f;
        for (uint d = 0u; d < hd; d++) dot += r_f32(srv0, q_base + d) * r_f32(srv1, k_base + d);
        float sc = dot * f0;
        if (sc > m_max) m_max = sc;
    }

    float l_sum = 0.0f;
    for (uint j2 = 0u; j2 <= s; j2++) {
        uint k_base = (b * p1 + j2) * kv_dim + kv_h * hd;
        float dot = 0.0f;
        for (uint d2 = 0u; d2 < hd; d2++) dot += r_f32(srv0, q_base + d2) * r_f32(srv1, k_base + d2);
        float p = exp(dot * f0 - m_max);
        w_f32(uav1, (t_q * p2 + h) * p1 + j2, p);
        l_sum += p;
    }
    float inv_l = 1.0f / max(l_sum, 1e-12f);
    for (uint j3 = 0u; j3 <= s; j3++) {
        uint pidx = (t_q * p2 + h) * p1 + j3;
        w_f32(uav1, pidx, rw_f32(uav1, pidx) * inv_l);
    }

    for (uint d3 = 0u; d3 < hd; d3++) {
        float acc = 0.0f;
        for (uint j4 = 0u; j4 <= s; j4++) {
            float p = rw_f32(uav1, (t_q * p2 + h) * p1 + j4);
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

    float d_dot = 0.0f;
    for (uint j = 0u; j <= s; j++) {
        float p = rw_f32(uav0, (t_q * p2 + h) * p1 + j);
        uint v_base = (b * p1 + j) * kv_dim + kv_h * hd;
        float dp = 0.0f;
        for (uint d = 0u; d < hd; d++) dp += r_f32(srv0, q_base + d) * r_f32(srv3, v_base + d);
        d_dot += p * dp;
    }
    w_f32(uav2, t_q * p2 + h, d_dot);

    for (uint d2 = 0u; d2 < hd; d2++) w_f32(uav1, q_base + d2, 0.0f);
    for (uint j2 = 0u; j2 <= s; j2++) {
        float p = rw_f32(uav0, (t_q * p2 + h) * p1 + j2);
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

/* 7. ReLU^2 GLU Fwd & Bwd: p0=total */
[numthreads(64, 1, 1)]
void relu2_glu_fwd_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p0) return;
    float h1 = r_f32(srv0, i);
    float h3 = r_f32(srv1, i);
    float a = (h1 > 0.0f) ? (h1 * h1) : 0.0f;
    w_f32(uav0, i, a * h3);
}

/* srv0=h1, srv1=h3, srv2=d_out, uav0=d_h1, uav1=d_h3 */
[numthreads(64, 1, 1)]
void relu2_glu_bwd_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p0) return;
    float h1 = r_f32(srv0, i);
    float h3 = r_f32(srv1, i);
    float d  = r_f32(srv2, i);
    float a  = (h1 > 0.0f) ? (h1 * h1) : 0.0f;
    float da = (h1 > 0.0f) ? (2.0f * h1) : 0.0f;
    w_f32(uav0, i, d * h3 * da);
    w_f32(uav1, i, d * a);
}

/* 8. Vector Add & Zero: p0=n */
[numthreads(64, 1, 1)]
void vec_add_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < p0) w_f32(uav0, i, rw_f32(uav0, i) + r_f32(srv0, i));
}

[numthreads(64, 1, 1)]
void zero_buf_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < p0) w_f32(uav0, i, 0.0f);
}

/* 9. Cross-Entropy Fwd/Bwd: p0=N_tok, p1=V, f0=inv_valid_count
 *    srv0=targets, uav0=logits (overwritten with d_logits!), uav1=loss_out[N_tok] */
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
        sum_exp += exp(rw_f32(uav0, base + v3) - row_max);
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
        float lt = rw_f32(uav0, base + (uint)tgt);
        w_f32(uav1, t, -(lt - row_max - log(lsum)));
    }
    for (uint v4 = lid; v4 < p1; v4 += 256u) {
        float p = exp(rw_f32(uav0, base + v4) - row_max) * inv_l;
        float g = (p - ((v4 == (uint)tgt) ? 1.0f : 0.0f)) * f0;
        w_f32(uav0, base + v4, g);
    }
}

/* 10. AdamW Step: p0=n, f0=lr, f1=wd; srv0=lr_scale_buf[0] (or unused), uav0=W, uav1=dW, uav2=M, uav3=V
 *     Wait: pack beta1, beta2, eps, bc1, bc2 via srv0 params buffer! */
[numthreads(64, 1, 1)]
void adamw_step_gcn(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p0) return;
    /* srv0[0]=lr, srv0[1]=wd, srv0[2]=beta1, srv0[3]=beta2, srv0[4]=eps, srv0[5]=bc1, srv0[6]=bc2, srv0[7]=grad_scale */
    float lr = r_f32(srv0, 0u);
    float wd = r_f32(srv0, 1u);
    float b1 = r_f32(srv0, 2u);
    float b2 = r_f32(srv0, 3u);
    float ep = r_f32(srv0, 4u);
    float bc1 = r_f32(srv0, 5u);
    float bc2 = r_f32(srv0, 6u);
    float gs = r_f32(srv0, 7u);

    float w  = rw_f32(uav0, i);
    float g  = rw_f32(uav1, i) * gs;
    float m  = rw_f32(uav2, i);
    float v  = rw_f32(uav3, i);

    m = b1 * m + (1.0f - b1) * g;
    v = b2 * v + (1.0f - b2) * g * g;
    float mhat = m / bc1;
    float vhat = v / bc2;
    w = w * (1.0f - lr * wd) - lr * (mhat / (sqrt(vhat) + ep));

    w_f32(uav0, i, w);
    w_f32(uav2, i, m);
    w_f32(uav3, i, v);
}
