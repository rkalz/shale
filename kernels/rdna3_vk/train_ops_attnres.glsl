/* ============================================================================
 * 25. OP_ATTNRES_FWD: Register-Cached Single-Pass Block AttnRes (arXiv:2603.15031)
 *     + Batched Reduction (2 barriers total) + Optional Fused RMSNorm+FP16
 *     p0 = BS, p1 = d, p2 = n_comp (1..7), p3 = has_p (0/1), p4 = asuint(eps), p5 = fuse_rms (0/1)
 *     b0 = src_pool[8, BS, d], b1 = partial[BS, d], b2 = w_q[d],
 *     b3 = y_out[BS, d], b4 = meta[BS * 24],
 *     b5 = rms_w[d], b6 = inv_rms[BS], b7 = y_norm_f16_u32[BS, d/2] (when fuse_rms != 0)
 *     Dispatch: (BS, 1, 1)
 * ============================================================================ */
#if defined(OP_ATTNRES_FWD)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
shared float g_ar[16][16];
void main() {
    uint BS = pc.p0, d = pc.p1, n_comp = pc.p2, has_p = pc.p3, fuse_rms = pc.p5, pool_f16 = pc.p6;
    float eps = uintBitsToFloat(pc.p4);
    uint K = n_comp + has_p;
    uint r = gl_WorkGroupID.x;
    if (r >= BS) return;
    uint tid = gl_LocalInvocationID.x;
    uint sg = gl_SubgroupID;
    uint nw = (256u + gl_SubgroupSize - 1u) / gl_SubgroupSize;

    if (d <= 1024u && (d & 1u) == 0u) {
        uint n2 = d >> 1;
        uint i2_0 = tid, i2_1 = tid + 256u;
        bool h0 = (i2_0 < n2), h1 = (i2_1 < n2);
        uint c0 = i2_0 << 1, c1 = i2_1 << 1;
        uint ob = r * d;
        vec2 w0 = h0 ? vec2(LD_F(b2, c0), LD_F(b2, c0 + 1u)) : vec2(0.0);
        vec2 w1 = h1 ? vec2(LD_F(b2, c1), LD_F(b2, c1 + 1u)) : vec2(0.0);
        vec2 s0[8], s1[8];

        #define AR_FWD_LOAD(k) if ((k) < K) { \
            uint sb_ = ((k) < n_comp) ? (((k) * BS + r) * d) : ob; \
            uint sb2_ = sb_ >> 1; \
            vec2 a0_ = vec2(0.0), a1_ = vec2(0.0); \
            if (h0) a0_ = ((k) < n_comp) \
                ? ((pool_f16 != 0u) ? unpackHalf2x16(b0.u[sb2_ + i2_0]) : vec2(LD_F(b0, sb_ + c0), LD_F(b0, sb_ + c0 + 1u))) \
                : vec2(LD_F(b1, sb_ + c0), LD_F(b1, sb_ + c0 + 1u)); \
            if (h1) a1_ = ((k) < n_comp) \
                ? ((pool_f16 != 0u) ? unpackHalf2x16(b0.u[sb2_ + i2_1]) : vec2(LD_F(b0, sb_ + c1), LD_F(b0, sb_ + c1 + 1u))) \
                : vec2(LD_F(b1, sb_ + c1), LD_F(b1, sb_ + c1 + 1u)); \
            s0[k] = a0_; s1[k] = a1_; \
            float ss_ = dot(a0_, a0_) + dot(a1_, a1_); \
            float dw_ = dot(w0, a0_) + dot(w1, a1_); \
            float wss_ = subgroupAdd(ss_); \
            float wdw_ = subgroupAdd(dw_); \
            if (subgroupElect()) { g_ar[k][sg] = wss_; g_ar[8u + (k)][sg] = wdw_; } \
        }
        AR_FWD_LOAD(0u); AR_FWD_LOAD(1u); AR_FWD_LOAD(2u); AR_FWD_LOAD(3u);
        AR_FWD_LOAD(4u); AR_FWD_LOAD(5u); AR_FWD_LOAD(6u); AR_FWD_LOAD(7u);
        #undef AR_FWD_LOAD

        barrier();
        if (tid < 16u) {
            float t = 0.0;
            for (uint j = 0u; j < nw; j++) t += g_ar[tid][j];
            g_ar[tid][0] = t;
        }
        barrier();

        float inv_arr[8], z_arr[8], alpha[8];
        float mx = -1e30;
        for (uint k = 0u; k < K; k++) {
            float inv_k = inversesqrt(g_ar[k][0] / float(d) + eps);
            float z_k = g_ar[8u + k][0] * inv_k;
            inv_arr[k] = inv_k;
            z_arr[k] = z_k;
            if (z_k > mx) mx = z_k;
        }
        float se = 0.0;
        for (uint k = 0u; k < K; k++) {
            float e = exp(z_arr[k] - mx);
            alpha[k] = e;
            se += e;
        }
        float inv_se = 1.0 / se;
        for (uint k = 0u; k < K; k++) alpha[k] *= inv_se;

        if (tid == 0u) {
            uint mb = r * 24u;
            for (uint k = 0u; k < K; k++) {
                ST_F(b4, mb + k,       inv_arr[k]);
                ST_F(b4, mb + 8u + k,  alpha[k]);
                ST_F(b4, mb + 16u + k, z_arr[k]);
            }
        }

        vec2 y0 = vec2(0.0), y1 = vec2(0.0);
        #define AR_FWD_ACC(k) if ((k) < K) { y0 += alpha[k] * s0[k]; y1 += alpha[k] * s1[k]; }
        AR_FWD_ACC(0u); AR_FWD_ACC(1u); AR_FWD_ACC(2u); AR_FWD_ACC(3u);
        AR_FWD_ACC(4u); AR_FWD_ACC(5u); AR_FWD_ACC(6u); AR_FWD_ACC(7u);
        #undef AR_FWD_ACC

        if (h0) { ST_F(b3, ob + c0, y0.x); ST_F(b3, ob + c0 + 1u, y0.y); }
        if (h1) { ST_F(b3, ob + c1, y1.x); ST_F(b3, ob + c1 + 1u, y1.y); }

        if (fuse_rms != 0u) {
            float ssy = dot(y0, y0) + dot(y1, y1);
            float inv_y = inversesqrt(wg_sum(ssy, tid, 256u) / float(d) + eps);
            if (tid == 0u) ST_F(b6, r, inv_y);
            if (h0) {
                vec2 rw = vec2(LD_F(b5, c0), LD_F(b5, c0 + 1u));
                b7.u[r * n2 + i2_0] = packHalf2x16(y0 * (inv_y * rw));
            }
            if (h1) {
                vec2 rw = vec2(LD_F(b5, c1), LD_F(b5, c1 + 1u));
                b7.u[r * n2 + i2_1] = packHalf2x16(y1 * (inv_y * rw));
            }
        }
        return;
    }

    float inv_arr[8], z_arr[8], alpha[8];
    float mx = -1e30;
    for (uint k = 0u; k < K; k++) {
        float ss = 0.0, dot_w = 0.0;
        uint sbase = (k < n_comp) ? ((k * BS + r) * d) : (r * d);
        for (uint i = tid; i < d; i += 256u) {
            float sv;
            if (k < n_comp) {
                if (pool_f16 != 0u) {
                    vec2 pv = unpackHalf2x16(b0.u[(sbase + i) >> 1]);
                    sv = ((i & 1u) != 0u) ? pv.y : pv.x;
                } else sv = LD_F(b0, sbase + i);
            } else {
                sv = LD_F(b1, sbase + i);
            }
            ss += sv * sv;
            dot_w += LD_F(b2, i) * sv;
        }
        float inv_k = inversesqrt(wg_sum(ss, tid, 256u) / float(d) + eps);
        float z_k = wg_sum(dot_w, tid, 256u) * inv_k;
        inv_arr[k] = inv_k;
        z_arr[k] = z_k;
        if (z_k > mx) mx = z_k;
    }
    float se = 0.0;
    for (uint k = 0u; k < K; k++) {
        float e = exp(z_arr[k] - mx);
        alpha[k] = e;
        se += e;
    }
    float inv_se = 1.0 / se;
    for (uint k = 0u; k < K; k++) alpha[k] *= inv_se;

    if (tid == 0u) {
        uint mb = r * 24u;
        for (uint k = 0u; k < K; k++) {
            ST_F(b4, mb + k,       inv_arr[k]);
            ST_F(b4, mb + 8u + k,  alpha[k]);
            ST_F(b4, mb + 16u + k, z_arr[k]);
        }
    }
    uint ob = r * d;
    for (uint i = tid; i < d; i += 256u) {
        float acc = 0.0;
        for (uint k = 0u; k < K; k++) {
            float sv;
            if (k < n_comp) {
                uint off = (k * BS + r) * d + i;
                if (pool_f16 != 0u) {
                    vec2 pv = unpackHalf2x16(b0.u[off >> 1]);
                    sv = ((i & 1u) != 0u) ? pv.y : pv.x;
                } else sv = LD_F(b0, off);
            } else {
                sv = LD_F(b1, ob + i);
            }
            acc += alpha[k] * sv;
        }
        ST_F(b3, ob + i, acc);
    }
    if (fuse_rms != 0u && (d & 1u) == 0u) {
        float ssy = 0.0;
        for (uint i = tid; i < d; i += 256u) {
            float yv = LD_F(b3, ob + i);
            ssy += yv * yv;
        }
        float inv_y = inversesqrt(wg_sum(ssy, tid, 256u) / float(d) + eps);
        if (tid == 0u) ST_F(b6, r, inv_y);
        uint n2 = d >> 1;
        for (uint i2 = tid; i2 < n2; i2 += 256u) {
            uint i0 = i2 << 1;
            float y0 = LD_F(b3, ob + i0)      * inv_y * LD_F(b5, i0);
            float y1 = LD_F(b3, ob + i0 + 1u) * inv_y * LD_F(b5, i0 + 1u);
            b7.u[r * n2 + i2] = packHalf2x16(vec2(y0, y1));
        }
    }
}

/* ============================================================================
 * 26. OP_ATTNRES_BWD_DX: Register-Cached Single-Pass Block AttnRes Backward dS + dz
 *     + Batched Reduction (2 barriers total, accum += into d_src_pool & d_partial)
 *     p0 = BS, p1 = d, p2 = n_comp, p3 = has_p
 *     b0 = src_pool, b1 = partial, b2 = w_q, b3 = dy, b4 = meta[BS * 24],
 *     b5 = d_src_pool (accum+=), b6 = d_partial (accum+=), b7 = dz[BS * 8]
 *     Dispatch: (BS, 1, 1)
 * ============================================================================ */
#elif defined(OP_ATTNRES_BWD_DX)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
shared float g_ar[16][16];
shared float s_meta[32]; /* 0..7=inv, 8..15=alpha, 16..23=z, 24..31=dz */
void main() {
    uint BS = pc.p0, d = pc.p1, n_comp = pc.p2, has_p = pc.p3, pool_f16 = pc.p6;
    uint K = n_comp + has_p;
    uint r = gl_WorkGroupID.x;
    if (r >= BS) return;
    uint tid = gl_LocalInvocationID.x;
    uint sg = gl_SubgroupID;
    uint nw = (256u + gl_SubgroupSize - 1u) / gl_SubgroupSize;
    uint mb = r * 24u;
    uint rb = r * d;

    if (tid < 24u) {
        uint k_m = tid & 7u;
        s_meta[tid] = (k_m < K) ? LD_F(b4, mb + tid) : 0.0;
    }

    if (d <= 1024u && (d & 1u) == 0u) {
        uint n2 = d >> 1;
        uint i2_0 = tid, i2_1 = tid + 256u;
        bool h0 = (i2_0 < n2), h1 = (i2_1 < n2);
        uint c0 = i2_0 << 1, c1 = i2_1 << 1;
        vec2 dy0 = h0 ? vec2(LD_F(b3, rb + c0), LD_F(b3, rb + c0 + 1u)) : vec2(0.0);
        vec2 dy1 = h1 ? vec2(LD_F(b3, rb + c1), LD_F(b3, rb + c1 + 1u)) : vec2(0.0);
        vec2 w0  = h0 ? vec2(LD_F(b2, c0), LD_F(b2, c0 + 1u)) : vec2(0.0);
        vec2 w1  = h1 ? vec2(LD_F(b2, c1), LD_F(b2, c1 + 1u)) : vec2(0.0);
        /* Zero-array unrolled scalar VGPR locals to prevent AMD LLVM scratch spills */
        vec2 s0_0 = vec2(0.0), s0_1 = vec2(0.0), s0_2 = vec2(0.0), s0_3 = vec2(0.0);
        vec2 s0_4 = vec2(0.0), s0_5 = vec2(0.0), s0_6 = vec2(0.0), s0_7 = vec2(0.0);
        vec2 s1_0 = vec2(0.0), s1_1 = vec2(0.0), s1_2 = vec2(0.0), s1_3 = vec2(0.0);
        vec2 s1_4 = vec2(0.0), s1_5 = vec2(0.0), s1_6 = vec2(0.0), s1_7 = vec2(0.0);

        #define AR_BWD_LOAD(k, a0v, a1v) if ((k) < K) { \
            uint sb_ = ((k) < n_comp) ? (((k) * BS + r) * d) : rb; \
            uint sb2_ = sb_ >> 1; \
            if (h0) a0v = ((k) < n_comp) \
                ? ((pool_f16 != 0u) ? unpackHalf2x16(b0.u[sb2_ + i2_0]) : vec2(LD_F(b0, sb_ + c0), LD_F(b0, sb_ + c0 + 1u))) \
                : vec2(LD_F(b1, sb_ + c0), LD_F(b1, sb_ + c0 + 1u)); \
            if (h1) a1v = ((k) < n_comp) \
                ? ((pool_f16 != 0u) ? unpackHalf2x16(b0.u[sb2_ + i2_1]) : vec2(LD_F(b0, sb_ + c1), LD_F(b0, sb_ + c1 + 1u))) \
                : vec2(LD_F(b1, sb_ + c1), LD_F(b1, sb_ + c1 + 1u)); \
            float wdp_ = subgroupAdd(dot(dy0, a0v) + dot(dy1, a1v)); \
            if (subgroupElect()) g_ar[k][sg] = wdp_; \
        }
        AR_BWD_LOAD(0u, s0_0, s1_0); AR_BWD_LOAD(1u, s0_1, s1_1);
        AR_BWD_LOAD(2u, s0_2, s1_2); AR_BWD_LOAD(3u, s0_3, s1_3);
        AR_BWD_LOAD(4u, s0_4, s1_4); AR_BWD_LOAD(5u, s0_5, s1_5);
        AR_BWD_LOAD(6u, s0_6, s1_6); AR_BWD_LOAD(7u, s0_7, s1_7);
        #undef AR_BWD_LOAD

        barrier();
        if (tid == 0u) {
            float m_alpha = 0.0;
            for (uint k = 0u; k < K; k++) {
                float t = 0.0;
                for (uint j = 0u; j < nw; j++) t += g_ar[k][j];
                g_ar[k][0] = t;
                m_alpha += s_meta[8u + k] * t;
            }
            for (uint k = 0u; k < K; k++) {
                float dzv = s_meta[8u + k] * (g_ar[k][0] - m_alpha);
                s_meta[24u + k] = dzv;
                ST_F(b7, r * 8u + k, dzv);
            }
        }
        barrier();

        float inv_d = 1.0 / float(d);
        #define AR_BWD_ST(k, a0v, a1v) if ((k) < K) { \
            float inv_k_ = s_meta[k]; \
            float al_k_  = s_meta[8u + k]; \
            float z_d_   = s_meta[16u + k] * inv_d; \
            float dz_k_  = s_meta[24u + k]; \
            float c_sc_  = z_d_ * inv_k_; \
            vec2 ds0_ = al_k_ * dy0 + (dz_k_ * inv_k_) * (w0 - c_sc_ * a0v); \
            vec2 ds1_ = al_k_ * dy1 + (dz_k_ * inv_k_) * (w1 - c_sc_ * a1v); \
            if ((k) < n_comp) { \
                uint sb_ = ((k) * BS + r) * d; \
                if (h0) { ST_F(b5, sb_ + c0, LD_F(b5, sb_ + c0) + ds0_.x); ST_F(b5, sb_ + c0 + 1u, LD_F(b5, sb_ + c0 + 1u) + ds0_.y); } \
                if (h1) { ST_F(b5, sb_ + c1, LD_F(b5, sb_ + c1) + ds1_.x); ST_F(b5, sb_ + c1 + 1u, LD_F(b5, sb_ + c1 + 1u) + ds1_.y); } \
            } else { \
                if (h0) { ST_F(b6, rb + c0, LD_F(b6, rb + c0) + ds0_.x); ST_F(b6, rb + c0 + 1u, LD_F(b6, rb + c0 + 1u) + ds0_.y); } \
                if (h1) { ST_F(b6, rb + c1, LD_F(b6, rb + c1) + ds1_.x); ST_F(b6, rb + c1 + 1u, LD_F(b6, rb + c1 + 1u) + ds1_.y); } \
            } \
        }
        AR_BWD_ST(0u, s0_0, s1_0); AR_BWD_ST(1u, s0_1, s1_1);
        AR_BWD_ST(2u, s0_2, s1_2); AR_BWD_ST(3u, s0_3, s1_3);
        AR_BWD_ST(4u, s0_4, s1_4); AR_BWD_ST(5u, s0_5, s1_5);
        AR_BWD_ST(6u, s0_6, s1_6); AR_BWD_ST(7u, s0_7, s1_7);
        #undef AR_BWD_ST
        return;
    }

    barrier();
    float m_alpha = 0.0;
    for (uint k = 0u; k < K; k++) {
        float dp = 0.0;
        uint sbase = (k < n_comp) ? ((k * BS + r) * d) : rb;
        for (uint i = tid; i < d; i += 256u) {
            float sv;
            if (k < n_comp) {
                if (pool_f16 != 0u) {
                    vec2 pv = unpackHalf2x16(b0.u[(sbase + i) >> 1]);
                    sv = ((i & 1u) != 0u) ? pv.y : pv.x;
                } else sv = LD_F(b0, sbase + i);
            } else {
                sv = LD_F(b1, sbase + i);
            }
            dp += LD_F(b3, rb + i) * sv;
        }
        float ga_k = wg_sum(dp, tid, 256u);
        if (tid == 0u) g_ar[k][0] = ga_k;
        m_alpha += s_meta[8u + k] * ga_k;
    }
    if (tid == 0u) {
        for (uint k = 0u; k < K; k++) {
            float dzv = s_meta[8u + k] * (g_ar[k][0] - m_alpha);
            s_meta[24u + k] = dzv;
            ST_F(b7, r * 8u + k, dzv);
        }
    }
    barrier();
    float inv_d = 1.0 / float(d);
    for (uint i = tid; i < d; i += 256u) {
        float dy_i = LD_F(b3, rb + i);
        float w_i  = LD_F(b2, i);
        for (uint k = 0u; k < K; k++) {
            float inv_k = s_meta[k];
            float al_k  = s_meta[8u + k];
            float z_d   = s_meta[16u + k] * inv_d;
            float dz_k  = s_meta[24u + k];
            if (k < n_comp) {
                uint off = (k * BS + r) * d + i;
                float s_i;
                if (pool_f16 != 0u) {
                    vec2 pv = unpackHalf2x16(b0.u[off >> 1]);
                    s_i = ((i & 1u) != 0u) ? pv.y : pv.x;
                } else s_i = LD_F(b0, off);
                float ds_i = al_k * dy_i + dz_k * inv_k * (w_i - z_d * inv_k * s_i);
                ST_F(b5, off, LD_F(b5, off) + ds_i);
            } else {
                uint off = rb + i;
                float s_i = LD_F(b1, off);
                float ds_i = al_k * dy_i + dz_k * inv_k * (w_i - z_d * inv_k * s_i);
                ST_F(b6, off, LD_F(b6, off) + ds_i);
            }
        }
    }
}

/* ============================================================================
 * 27. OP_ATTNRES_BWD_DW: Coalesced [32,16] zero-atomic Block AttnRes dW_q reduction
 *     p0 = BS, p1 = d, p2 = n_comp, p3 = has_p
 *     b0 = src_pool, b1 = partial, b2 = meta[BS * 24], b3 = dz[BS * 8], b4 = dw_q[d] (accum+=)
 *     Dispatch: ((d + 31) / 32, 1, 1)
 * ============================================================================ */
#elif defined(OP_ATTNRES_BWD_DW)
layout(local_size_x = 32, local_size_y = 16, local_size_z = 1) in;
shared float s_col[16][32];
void main() {
    uint BS = pc.p0, d = pc.p1, n_comp = pc.p2, has_p = pc.p3, pool_f16 = pc.p6;
    uint K = n_comp + has_p;
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint c = gl_WorkGroupID.x * 32u + lx;
    float acc = 0.0;
    if (c < d) {
        for (uint r = ly; r < BS; r += 16u) {
            uint mb = r * 24u;
            uint zb = r * 8u;
            for (uint k = 0u; k < K; k++) {
                float sv;
                if (k < n_comp) {
                    uint off = (k * BS + r) * d + c;
                    if (pool_f16 != 0u) {
                        vec2 pv = unpackHalf2x16(b0.u[off >> 1]);
                        sv = ((c & 1u) != 0u) ? pv.y : pv.x;
                    } else sv = LD_F(b0, off);
                } else {
                    sv = LD_F(b1, r * d + c);
                }
                acc += LD_F(b3, zb + k) * LD_F(b2, mb + k) * sv;
            }
        }
    }
    s_col[ly][lx] = acc;
    barrier();
    if (ly == 0u && c < d) {
        float tot = 0.0;
        for (uint j = 0u; j < 16u; j++) tot += s_col[j][lx];
        ST_F(b4, c, LD_F(b4, c) + tot);
    }
}

#endif
