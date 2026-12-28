/* ============================================================================
 * 17. OP_CE: Cross-Entropy Fwd + Bwd (masked target < 0, V_stride even, direct FP16 dLogits)
 *     p0 = BS, p1 = V, p2 = V_stride, p3 = asuint(scale), p4 = write_grad, p5 = use_softcap
 *     b0 = logits[BS, V_stride], b1 = targets[BS], b2 = dLogits_f16_u32[BS, V_stride/2], b3 = losses[BS]
 *     Dispatch: (BS, 1, 1)
 * ============================================================================ */
#if defined(OP_CE)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint BS = pc.p0, V = pc.p1, V_st = pc.p2, write_g = pc.p4, scap = pc.p5;
    uint V_st2 = V_st >> 1;
    float scale = uintBitsToFloat(pc.p3);
    uint r = gl_WorkGroupID.x;
    if (r >= BS) return;
    uint tid = gl_LocalInvocationID.x;
    int tgt = int(b1.u[r]);
    uint base = r * V_st;
    uint base2 = r * V_st2;

    if (tgt < 0 || uint(tgt) >= V) {
        if (tid == 0u) b3.u[r] = 0u;
        if (write_g != 0u) {
            for (uint i2 = tid; i2 < V_st2; i2 += 256u) b2.u[base2 + i2] = 0u;
        }
        return;
    }

    if (V_st <= 4096u) {
        /* Zero-array unrolled VGPR fast path: 1 VRAM read, 1 exp/elem, 0 tanh in bwd */
        vec2 z0 = vec2(0.0), z1 = vec2(0.0), z2 = vec2(0.0), z3 = vec2(0.0);
        vec2 z4 = vec2(0.0), z5 = vec2(0.0), z6 = vec2(0.0), z7 = vec2(0.0);
        vec2 e0 = vec2(0.0), e1 = vec2(0.0), e2 = vec2(0.0), e3 = vec2(0.0);
        vec2 e4 = vec2(0.0), e5 = vec2(0.0), e6 = vec2(0.0), e7 = vec2(0.0);
        float lm = -1e30;

        #define CE_LD(k, zv) { \
            uint i2_ = tid + uint(k) * 256u; \
            if (i2_ < V_st2) { \
                uint i0_ = i2_ << 1; \
                if (i0_ < V) { \
                    float v_ = LD_F(b0, base + i0_); \
                    if (scap != 0u) v_ = 30.0 * tanh(v_ * (1.0 / 30.0)); \
                    (zv).x = v_; lm = max(lm, v_); \
                } \
                if (i0_ + 1u < V) { \
                    float v_ = LD_F(b0, base + i0_ + 1u); \
                    if (scap != 0u) v_ = 30.0 * tanh(v_ * (1.0 / 30.0)); \
                    (zv).y = v_; lm = max(lm, v_); \
                } \
            } \
        }
        CE_LD(0, z0); CE_LD(1, z1); CE_LD(2, z2); CE_LD(3, z3);
        CE_LD(4, z4); CE_LD(5, z5); CE_LD(6, z6); CE_LD(7, z7);
        #undef CE_LD

        float max_l = wg_max(lm, tid, 256u);
        float ls = 0.0;

        #define CE_EXP(k, zv, ev) { \
            uint i2_ = tid + uint(k) * 256u; \
            if (i2_ < V_st2) { \
                uint i0_ = i2_ << 1; \
                if (i0_ < V)      { float p_ = exp((zv).x - max_l); (ev).x = p_; ls += p_; } \
                if (i0_ + 1u < V) { float p_ = exp((zv).y - max_l); (ev).y = p_; ls += p_; } \
            } \
        }
        CE_EXP(0, z0, e0); CE_EXP(1, z1, e1); CE_EXP(2, z2, e2); CE_EXP(3, z3, e3);
        CE_EXP(4, z4, e4); CE_EXP(5, z5, e5); CE_EXP(6, z6, e6); CE_EXP(7, z7, e7);
        #undef CE_EXP

        float sum_e = wg_sum(ls, tid, 256u);
        float inv_s = 1.0 / sum_e;
        if (tid == 0u) {
            float tl = LD_F(b0, base + uint(tgt));
            if (scap != 0u) tl = 30.0 * tanh(tl * (1.0 / 30.0));
            ST_F(b3, r, -(tl - max_l - log(sum_e)));
        }
        if (write_g != 0u) {
            #define CE_ST(k, zv, ev) { \
                uint i2_ = tid + uint(k) * 256u; \
                if (i2_ < V_st2) { \
                    uint i0_ = i2_ << 1; \
                    float g0_ = 0.0, g1_ = 0.0; \
                    if (i0_ < V) { \
                        float p_ = (ev).x * inv_s; \
                        if (int(i0_) == tgt) p_ -= 1.0; \
                        if (scap != 0u) { float t_ = (zv).x * (1.0 / 30.0); p_ *= (1.0 - t_ * t_); } \
                        g0_ = p_ * scale; \
                    } \
                    uint i1_ = i0_ + 1u; \
                    if (i1_ < V) { \
                        float p_ = (ev).y * inv_s; \
                        if (int(i1_) == tgt) p_ -= 1.0; \
                        if (scap != 0u) { float t_ = (zv).y * (1.0 / 30.0); p_ *= (1.0 - t_ * t_); } \
                        g1_ = p_ * scale; \
                    } \
                    b2.u[base2 + i2_] = packHalf2x16(vec2(g0_, g1_)); \
                } \
            }
            CE_ST(0, z0, e0); CE_ST(1, z1, e1); CE_ST(2, z2, e2); CE_ST(3, z3, e3);
            CE_ST(4, z4, e4); CE_ST(5, z5, e5); CE_ST(6, z6, e6); CE_ST(7, z7, e7);
            #undef CE_ST
        }
        return;
    }

    float lm = -1e30, ls = 0.0;
    for (uint i = tid; i < V; i += 256u) {
        float z = LD_F(b0, base + i);
        if (scap != 0u) z = 30.0 * tanh(z * (1.0 / 30.0));
        if (z > lm) { ls = (lm > -1e29) ? (ls * exp(lm - z) + 1.0) : 1.0; lm = z; }
        else        { ls += exp(z - lm); }
    }
    float max_l = wg_max(lm, tid, 256u);
    float sum_e = wg_sum((lm > -1e29) ? (ls * exp(lm - max_l)) : 0.0, tid, 256u);
    float inv_s = 1.0 / sum_e;

    if (tid == 0u) {
        float tl = LD_F(b0, base + uint(tgt));
        if (scap != 0u) tl = 30.0 * tanh(tl * (1.0 / 30.0));
        ST_F(b3, r, -(tl - max_l - log(sum_e)));
    }
    if (write_g != 0u) {
        for (uint i2 = tid; i2 < V_st2; i2 += 256u) {
            uint i0 = i2 << 1;
            float g0 = 0.0, g1 = 0.0;
            if (i0 < V) {
                float raw_z = LD_F(b0, base + i0);
                float t_sc = 0.0; float z = raw_z;
                if (scap != 0u) { t_sc = tanh(raw_z * (1.0 / 30.0)); z = 30.0 * t_sc; }
                float p = exp(z - max_l) * inv_s;
                if (int(i0) == tgt) p -= 1.0;
                if (scap != 0u) p *= (1.0 - t_sc * t_sc);
                g0 = p * scale;
            }
            uint i1 = i0 + 1u;
            if (i1 < V) {
                float raw_z = LD_F(b0, base + i1);
                float t_sc = 0.0; float z = raw_z;
                if (scap != 0u) { t_sc = tanh(raw_z * (1.0 / 30.0)); z = 30.0 * t_sc; }
                float p = exp(z - max_l) * inv_s;
                if (int(i1) == tgt) p -= 1.0;
                if (scap != 0u) p *= (1.0 - t_sc * t_sc);
                g1 = p * scale;
            }
            b2.u[base2 + i2] = packHalf2x16(vec2(g0, g1));
        }
    }
}

/* ============================================================================
 * 18. OP_ADAMW: Coalesced 4-float/thread (stride 256/WG)
 *     p0=n, p1=lr, p2=b1, p3=b2, p4=eps, p5=wd, p6=bc1, p7=bc2, p8=gs
 *     b0=G, b1=W, b2=M, b3=V
 * ============================================================================ */
#elif defined(OP_ADAMW)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint n = pc.p0;
    float lr = uintBitsToFloat(pc.p1), beta1 = uintBitsToFloat(pc.p2), beta2 = uintBitsToFloat(pc.p3);
    float eps = uintBitsToFloat(pc.p4), wd = uintBitsToFloat(pc.p5);
    float bc1 = uintBitsToFloat(pc.p6), bc2 = uintBitsToFloat(pc.p7), gs = uintBitsToFloat(pc.p8);
    float inv_bc1 = 1.0 / bc1, inv_bc2 = 1.0 / bc2, decay = 1.0 - lr * wd;
    uint wbase = gl_WorkGroupID.x * 1024u + gl_LocalInvocationID.x;
    for (uint k = 0u; k < 4u; k++) {
        uint i = wbase + k * 256u;
        if (i >= n) break;
        float g = LD_F(b0, i) * gs;
        float w = LD_F(b1, i);
        float m = beta1 * LD_F(b2, i) + (1.0 - beta1) * g;
        float v = beta2 * LD_F(b3, i) + (1.0 - beta2) * g * g;
        w = w * decay - lr * ((m * inv_bc1) / (sqrt(v * inv_bc2) + eps));
        ST_F(b1, i, w);
        ST_F(b2, i, m);
        ST_F(b3, i, v);
    }
}

/* ============================================================================
 * 19. OP_GNORM: Zero-atomic grid-stride sum of squares -> partials[dst_off + wg]
 *     p0 = n, p1 = dst_offset, p2 = grid_x (<= 256). b0 = G, b1 = partials[]
 * ============================================================================ */
#elif defined(OP_GNORM)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint n = pc.p0, dst_off = pc.p1, gx = pc.p2;
    uint tid = gl_LocalInvocationID.x;
    uint batch = gl_WorkGroupID.y;
    uint base = batch * n;
    uint stride = gx * 256u;
    float s = 0.0;
    for (uint i = gl_WorkGroupID.x * 256u + tid; i < n; i += stride) {
        float v = LD_F(b0, base + i);
        s += v * v;
    }
    float tot = wg_sum(s, tid, 256u);
    if (tid == 0u) ST_F(b1, dst_off + batch * 256u + gl_WorkGroupID.x, tot);
}

/* ============================================================================
 * 19b. OP_REDUCE_SUM: Deterministic stage-2 reduction (zero atomics!)
 *      p0 = count, p1 = src_base, p2 = src_stride, p3 = dst_base
 *      b0 = partials[], b1 = out_sums[]. Dispatch: (batch_count, 1, 1)
 * ============================================================================ */
#elif defined(OP_REDUCE_SUM)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint slot = gl_WorkGroupID.x;
    uint off = pc.p1 + slot * pc.p2;
    float s = 0.0;
    for (uint i = tid; i < pc.p0; i += 256u) {
        s += LD_F(b0, off + i);
    }
    float tot = wg_sum(s, tid, 256u);
    if (tid == 0u) ST_F(b1, pc.p3 + slot, tot);
}

/* ============================================================================
 * 23. OP_ADD_RMS_FWD: Fused Residual Add + Register-Cached RMSNorm Fwd + Optional FP16
 *     p0 = BS, p1 = n, p2 = asuint(eps), p3 = write_f16
 *     b0 = x_a, b1 = x_b, b2 = W, b3 = x_out, b4 = y_norm, b5 = inv_rms[BS], b6 = y_f16_u32
 *     Dispatch: (BS, 1, 1)
 * ============================================================================ */
#elif defined(OP_ADD_RMS_FWD)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint BS = pc.p0, n = pc.p1, write_f16 = pc.p3;
    float eps = uintBitsToFloat(pc.p2);
    uint r = gl_WorkGroupID.x;
    if (r >= BS) return;
    uint tid = gl_LocalInvocationID.x;
    uint base = r * n;
    if (n <= 1024u && (n & 1u) == 0u) {
        uint n2 = n >> 1;
        vec2 vr[2];
        uint cnt = 0u;
        float ss = 0.0;
        for (uint i2 = tid; i2 < n2; i2 += 256u) {
            uint i0 = i2 << 1;
            float v0 = LD_F(b0, base + i0)      + LD_F(b1, base + i0);
            float v1 = LD_F(b0, base + i0 + 1u) + LD_F(b1, base + i0 + 1u);
            ST_F(b3, base + i0,      v0);
            ST_F(b3, base + i0 + 1u, v1);
            vr[cnt++] = vec2(v0, v1);
            ss += v0 * v0 + v1 * v1;
        }
        float inv = inversesqrt(wg_sum(ss, tid, 256u) / float(n) + eps);
        if (tid == 0u) ST_F(b5, r, inv);
        cnt = 0u;
        for (uint i2 = tid; i2 < n2; i2 += 256u) {
            uint i0 = i2 << 1;
            vec2 v = vr[cnt++];
            float y0 = v.x * inv * LD_F(b2, i0);
            float y1 = v.y * inv * LD_F(b2, i0 + 1u);
            if (write_f16 != 2u) {
                ST_F(b4, base + i0,      y0);
                ST_F(b4, base + i0 + 1u, y1);
            }
            if (write_f16 != 0u) b6.u[r * n2 + i2] = packHalf2x16(vec2(y0, y1));
        }
        return;
    }
    float ss = 0.0;
    for (uint i = tid; i < n; i += 256u) {
        float v = LD_F(b0, base + i) + LD_F(b1, base + i);
        ST_F(b3, base + i, v);
        ss += v * v;
    }
    float inv = inversesqrt(wg_sum(ss, tid, 256u) / float(n) + eps);
    if (tid == 0u) ST_F(b5, r, inv);
    if (write_f16 != 0u && (n & 1u) == 0u) {
        uint n2 = n >> 1;
        for (uint i2 = tid; i2 < n2; i2 += 256u) {
            uint i0 = i2 << 1;
            float y0 = LD_F(b3, base + i0)      * inv * LD_F(b2, i0);
            float y1 = LD_F(b3, base + i0 + 1u) * inv * LD_F(b2, i0 + 1u);
            if (write_f16 != 2u) {
                ST_F(b4, base + i0,      y0);
                ST_F(b4, base + i0 + 1u, y1);
            }
            b6.u[r * n2 + i2] = packHalf2x16(vec2(y0, y1));
        }
    } else {
        for (uint i = tid; i < n; i += 256u) {
            ST_F(b4, base + i, LD_F(b3, base + i) * inv * LD_F(b2, i));
        }
    }
}

/* ============================================================================
 * 20. OP_MUON_PREP: Coalesced 4-float/thread Nesterov momentum for Muon/NorMuon
 *     p0 = n, p1 = asuint(beta), p2 = asuint(grad_scale)
 *     b0 = G, b1 = M (in/out), b2 = X_out. Dispatch: ((n + 1023) / 1024, 1, 1)
 * ============================================================================ */
#elif defined(OP_MUON_PREP)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint n = pc.p0;
    float beta = uintBitsToFloat(pc.p1);
    float gs = uintBitsToFloat(pc.p2);
    uint m_bf16 = pc.p3;
    if (m_bf16 != 0u && (n & 1u) == 0u) {
        uint n2 = n >> 1;
        uint wbase2 = gl_WorkGroupID.x * 512u + gl_LocalInvocationID.x;
        for (uint k = 0u; k < 2u; k++) {
            uint i2 = wbase2 + k * 256u;
            if (i2 >= n2) break;
            uint i0 = i2 << 1;
            uint pk = b1.u[i2];
            float m0 = uintBitsToFloat((pk & 0xFFFFu) << 16);
            float m1 = uintBitsToFloat(pk & 0xFFFF0000u);
            float g0 = LD_F(b0, i0)      * gs;
            float g1 = LD_F(b0, i0 + 1u) * gs;
            m0 = beta * m0 + g0;
            m1 = beta * m1 + g1;
            uint u0 = floatBitsToUint(m0); u0 += 0x7FFFu + ((u0 >> 16) & 1u);
            uint u1 = floatBitsToUint(m1); u1 += 0x7FFFu + ((u1 >> 16) & 1u);
            b1.u[i2] = (u0 >> 16) | (u1 & 0xFFFF0000u);
            ST_F(b2, i0,      g0 + beta * m0);
            ST_F(b2, i0 + 1u, g1 + beta * m1);
        }
        return;
    }
    uint wbase = gl_WorkGroupID.x * 1024u + gl_LocalInvocationID.x;
    for (uint k = 0u; k < 4u; k++) {
        uint i = wbase + k * 256u;
        if (i >= n) break;
        float g = LD_F(b0, i) * gs;
        float m = beta * LD_F(b1, i) + g;
        ST_F(b1, i, m);
        ST_F(b2, i, g + beta * m);
    }
}

/* ============================================================================
 * 21. OP_MUON_SCALE: Coalesced divide X by safety * sqrt(frob_sq[frob_idx]) + 1e-7
 *     + optional direct FP16 output (b2)
 *     p0 = n, p1 = asuint(safety), p2 = frob_idx, p3 = write_f16 (0 or 1)
 *     b0 = frob_sq[], b1 = X (in-place f32), b2 = X_f16_u32
 *     Dispatch: ((n + 1023) / 1024, 1, 1) (f32) or (((n >> 1) + 511) / 512, 1, 1) (f16)
 * ============================================================================ */
#elif defined(OP_MUON_SCALE)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint n = pc.p0, write_f16 = pc.p3;
    uint batch = gl_WorkGroupID.y;
    float safety = uintBitsToFloat(pc.p1);
    float inv = 1.0 / (safety * sqrt(max(LD_F(b0, pc.p2 + batch), 0.0)) + 1e-7);
    uint f_off = batch * n;
    if (write_f16 != 0u && (n & 1u) == 0u) {
        uint n2 = n >> 1;
        uint h_off = batch * n2;
        uint wbase = gl_WorkGroupID.x * 512u + gl_LocalInvocationID.x;
        for (uint k = 0u; k < 2u; k++) {
            uint i2 = wbase + k * 256u;
            if (i2 >= n2) break;
            uint i0 = f_off + (i2 << 1);
            float v0 = LD_F(b1, i0)      * inv;
            float v1 = LD_F(b1, i0 + 1u) * inv;
            ST_F(b1, i0,      v0);
            ST_F(b1, i0 + 1u, v1);
            b2.u[h_off + i2] = packHalf2x16(vec2(v0, v1));
        }
        return;
    }
    uint wbase = gl_WorkGroupID.x * 1024u + gl_LocalInvocationID.x;
    for (uint k = 0u; k < 4u; k++) {
        uint i = wbase + k * 256u;
        if (i >= n) break;
        ST_F(b1, f_off + i, LD_F(b1, f_off + i) * inv);
    }
}

/* ============================================================================
 * 22. OP_NORMUON_APPLY: NorMuon (arXiv:2510.05491) row-wise variance normalization
 *     + Muon aspect-ratio scaling + optional ASM (arXiv:2612.34357) + decoupled weight decay
 *     p0 = M, p1 = N, p2 = asuint(lr), p3 = asuint(wd), p4 = asuint(beta2),
 *     p5 = use_normuon (0=raw Muon, 1=NorMuon), p6 = asuint(muon_scale), p7 = asuint(bc2),
 *     p8 = asuint(asm_scale), p9 = frob_idx, p10 = frob_stride
 *     b0 = O[batch,M,N] (orthogonalized), b1 = W[batch,M,N], b2 = v_row[batch,M],
 *     b3 = pe_frob[] ([0..fstr-1]=||W||_F^2, [fstr..2*fstr-1]=||O||_F^2)
 *     Dispatch: (M, batch, 1)
 * ============================================================================ */
#elif defined(OP_NORMUON_APPLY)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint M = pc.p0, N = pc.p1, use_nm = pc.p5;
    float lr = uintBitsToFloat(pc.p2);
    float wd = uintBitsToFloat(pc.p3);
    float beta2 = uintBitsToFloat(pc.p4);
    float ms = uintBitsToFloat(pc.p6);
    float bc2 = uintBitsToFloat(pc.p7);
    if (bc2 <= 1e-6) bc2 = 1.0;
    uint r = gl_WorkGroupID.x;
    if (r >= M) return;
    uint rg = gl_WorkGroupID.y * M + r;
    uint tid = gl_LocalInvocationID.x;
    uint base = rg * N;

    float asm_scale = uintBitsToFloat(pc.p8);
    float ms_eff = ms;
    if (asm_scale > 0.0) {
        uint fidx = pc.p9 + gl_WorkGroupID.y;
        uint fstr = pc.p10;
        float w_norm = sqrt(max(LD_F(b3, fidx), 0.0));
        float o_norm = sqrt(max(LD_F(b3, fstr + fidx), 0.0));
        if (w_norm > 1e-8 && o_norm > 1e-8) {
            ms_eff = asm_scale * (w_norm / o_norm);
        }
    }
    float scale_r = ms_eff;
    if (use_nm != 0u) {
        float ss = 0.0;
        for (uint c = tid; c < N; c += 256u) {
            float ov = LD_F(b0, base + c);
            ss += ov * ov;
        }
        float row_ms = wg_sum(ss, tid, 256u) / float(N);
        float vr = beta2 * LD_F(b2, rg) + (1.0 - beta2) * row_ms;
        if (tid == 0u) ST_F(b2, rg, vr);
        float vr_hat = vr / bc2;
        /* Match expected semi-orthogonal row RMS: sqrt(1 / max(M, N)), clamped to prevent dead-row spikes */
        float rms_ref = inversesqrt(float(max(M, N)));
        float ratio = clamp(rms_ref / (sqrt(max(vr_hat, 0.0)) + 1e-6), 0.25, 2.0);
        scale_r = ms_eff * ratio;
    }

    float decay = 1.0 - lr * wd;
    for (uint c = tid; c < N; c += 256u) {
        float w = LD_F(b1, base + c);
        float u = LD_F(b0, base + c) * scale_r;
        ST_F(b1, base + c, w * decay - lr * u);
    }
}

/* ============================================================================
 * 24. OP_SPLITK_ACCUM: Deterministic Split-K partial reduction (coalesced 4-float/thread)
 *     p0 = MN, p1 = SK, p2 = accum. b0 = partials[SK * MN], b1 = dst[MN]
 *     Dispatch: ((MN + 1023) / 1024, 1, 1)
 * ============================================================================ */
#elif defined(OP_SPLITK_ACCUM)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint MN = pc.p0, SK = pc.p1, accum = pc.p2;
    uint wbase = gl_WorkGroupID.x * 1024u + gl_LocalInvocationID.x;
    for (uint k = 0u; k < 4u; k++) {
        uint i = wbase + k * 256u;
        if (i >= MN) break;
        float s = (accum != 0u) ? LD_F(b1, i) : 0.0;
        for (uint sk = 0u; sk < SK; sk++) {
            s += LD_F(b0, sk * MN + i);
        }
        ST_F(b1, i, s);
    }
}

#endif
