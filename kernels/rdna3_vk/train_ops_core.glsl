/* ============================================================================
 * 1. OP_CAST_F16: Coalesced 2-uint (4 FP16) per thread (stride 256/WG)
 *    p0 = R, p1 = C, p2 = R_pad, p3 = C_pad. b0 = src_f32, b1 = dst_f16_u32
 * ============================================================================ */
#if defined(OP_CAST_F16)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint R = pc.p0, C = pc.p1, R_pad = pc.p2, C_pad = pc.p3;
    uint C2 = C_pad >> 1;
    uint total = R_pad * C2;
    uint wbase = gl_WorkGroupID.x * 512u + gl_LocalInvocationID.x;
    for (uint k = 0u; k < 2u; k++) {
        uint gid = wbase + k * 256u;
        if (gid >= total) break;
        uint r = gid / C2;
        uint c = (gid - r * C2) << 1;
        float v0 = 0.0, v1 = 0.0;
        if (r < R) {
            if (c < C) v0 = LD_F(b0, r * C + c);
            if (c + 1u < C) v1 = LD_F(b0, r * C + c + 1u);
        }
        b1.u[gid] = packHalf2x16(vec2(v0, v1));
    }
}

/* ============================================================================
 * 2. OP_STE_F16: Fused BitNet b1.58 STE + RelaxQAT continuous annealing -> FP16
 *    p0 = R, p1 = C, p2 = R_pad, p3 = C_pad, p4 = asuint(alpha)
 *    alpha = 0.0 -> pure FP32->FP16; alpha = 1.0 -> exact BitNet b1.58 STE
 *    b0 = W_f32 [R, C], b1 = W_f16_u32 [R_pad, C_pad/2]
 *    Dispatch: (R_pad, 1, 1)
 * ============================================================================ */
#elif defined(OP_STE_F16)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint R = pc.p0, C = pc.p1, R_pad = pc.p2, C_pad = pc.p3;
    float alpha = uintBitsToFloat(pc.p4);
    uint r = gl_WorkGroupID.x;
    if (r >= R_pad) return;
    uint tid = gl_LocalInvocationID.x;
    uint C2 = C_pad >> 1;
    uint dbase = r * C2;

    if (r >= R) {
        for (uint i = tid; i < C2; i += 256u) b1.u[dbase + i] = 0u;
        return;
    }

    uint sbase = r * C;
    float gamma = 1.0;
    if (alpha > 0.0) {
        float abs_sum = 0.0;
        for (uint i = tid; i < C; i += 256u) {
            abs_sum += abs(LD_F(b0, sbase + i));
        }
        gamma = max(wg_sum(abs_sum, tid, 256u) / float(C), 1e-6);
    }
    float inv_g = 1.0 / gamma;

    for (uint i = tid; i < C2; i += 256u) {
        uint c = i << 1;
        float v0 = 0.0, v1 = 0.0;
        if (c < C) {
            float w = LD_F(b0, sbase + c);
            if (alpha > 0.0) {
                float q = clamp(round(w * inv_g), -1.0, 1.0) * gamma;
                v0 = mix(w, q, alpha);
            } else {
                v0 = w;
            }
        }
        if (c + 1u < C) {
            float w = LD_F(b0, sbase + c + 1u);
            if (alpha > 0.0) {
                float q = clamp(round(w * inv_g), -1.0, 1.0) * gamma;
                v1 = mix(w, q, alpha);
            } else {
                v1 = w;
            }
        }
        b1.u[dbase + i] = packHalf2x16(vec2(v0, v1));
    }
}

/* ============================================================================
 * 3. OP_ZERO: Coalesced 4-float/thread (stride 256/WG) b0[0..p0-1] = p1
 * ============================================================================ */
#elif defined(OP_ZERO)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint n = pc.p0;
    uint val = pc.p1;
    uint wbase = gl_WorkGroupID.x * 1024u + gl_LocalInvocationID.x;
    for (uint k = 0u; k < 4u; k++) {
        uint i = wbase + k * 256u;
        if (i < n) b0.u[i] = val;
    }
}

/* ============================================================================
 * 4. OP_ADD: Coalesced 4-float/thread (stride 256/WG) b0[i] += sc * b1[i]
 * ============================================================================ */
#elif defined(OP_ADD)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint n = pc.p0;
    float sc = uintBitsToFloat(pc.p1);
    uint wbase = gl_WorkGroupID.x * 1024u + gl_LocalInvocationID.x;
    for (uint k = 0u; k < 4u; k++) {
        uint i = wbase + k * 256u;
        if (i < n) ST_F(b0, i, LD_F(b0, i) + sc * LD_F(b1, i));
    }
}

/* ============================================================================
 * 5. OP_AXPBY: Coalesced 4-float/thread (stride 256/WG) + optional direct FP16 output
 *    p0 = n, p1 = asuint(a), p2 = asuint(b), p3 = write_f16 (0=f32, 1=both, 2=f16 only)
 *    b0 = dst_f32, b1 = x, b2 = y, b3 = dst_f16_u32
 * ============================================================================ */
#elif defined(OP_AXPBY)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint n = pc.p0, write_f16 = pc.p3;
    float a = uintBitsToFloat(pc.p1);
    float b = uintBitsToFloat(pc.p2);
    if (write_f16 != 0u && (n & 1u) == 0u) {
        uint n2 = n >> 1;
        uint wbase = gl_WorkGroupID.x * 512u + gl_LocalInvocationID.x;
        for (uint k = 0u; k < 2u; k++) {
            uint i2 = wbase + k * 256u;
            if (i2 >= n2) break;
            uint i0 = i2 << 1;
            float v0 = a * LD_F(b1, i0)      + b * LD_F(b2, i0);
            float v1 = a * LD_F(b1, i0 + 1u) + b * LD_F(b2, i0 + 1u);
            if (write_f16 != 2u) {
                ST_F(b0, i0,      v0);
                ST_F(b0, i0 + 1u, v1);
            }
            b3.u[i2] = packHalf2x16(vec2(v0, v1));
        }
        return;
    }
    uint wbase = gl_WorkGroupID.x * 1024u + gl_LocalInvocationID.x;
    for (uint k = 0u; k < 4u; k++) {
        uint i = wbase + k * 256u;
        if (i < n) ST_F(b0, i, a * LD_F(b1, i) + b * LD_F(b2, i));
    }
}

/* ============================================================================
 * 6. OP_EMBED_FWD: b0 = Emb[V,d], b1 = ids[BS], b2 = out[BS,d]
 *    p0 = BS, p1 = d. Dispatch: (BS, 1, 1)
 * ============================================================================ */
#elif defined(OP_EMBED_FWD)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint BS = pc.p0, d = pc.p1;
    uint t = gl_WorkGroupID.x;
    if (t >= BS) return;
    uint tok = b1.u[t];
    uint src = tok * d;
    uint dst = t * d;
    for (uint i = gl_LocalInvocationID.x; i < d; i += 256u) {
        b2.u[dst + i] = b0.u[src + i];
    }
}

/* ============================================================================
 * 7. OP_EMBED_BWD: Zero-atomic deterministic CSR mode (p2=1) or legacy atomic (p2=0)
 *    CSR:    p0 = n_uniq, p1 = d, p2 = 1. Dispatch: (n_uniq, 1, 1)
 *            b0 = dX[BS,d], b1 = sorted_pos[BS], b2 = dEmb[V,d],
 *            b3 = active_toks[n_uniq], b4 = tok_off[n_uniq + 1]
 *    Legacy: p0 = BS, p1 = d, p2 = 0. Dispatch: (BS, 1, 1)
 *            b0 = dX[BS,d], b1 = ids[BS], b2 = dEmb[V,d]
 * ============================================================================ */
#elif defined(OP_EMBED_BWD)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint d = pc.p1;
    if (pc.p2 != 0u) {
        uint n_chunks = pc.p0;
        uint u = gl_WorkGroupID.x;
        if (u >= n_chunks) return;
        uint raw_tok = b3.u[u];
        bool use_at = (raw_tok & 0x80000000u) != 0u;
        uint tok = raw_tok & 0x7FFFFFFFu;
        uint beg = b4.u[u];
        uint end = b4.u[u + 1u];
        uint dst = tok * d;
        for (uint i = gl_LocalInvocationID.x; i < d; i += 256u) {
            float acc = 0.0;
            for (uint p = beg; p < end; p++) {
                acc += LD_F(b0, b1.u[p] * d + i);
            }
            if (use_at) atomic_add_f_b2(dst + i, acc);
            else        ST_F(b2, dst + i, LD_F(b2, dst + i) + acc);
        }
        return;
    }
    uint BS = pc.p0;
    uint t = gl_WorkGroupID.x;
    if (t >= BS) return;
    uint tok = b1.u[t];
    uint src = t * d;
    uint dst = tok * d;
    for (uint i = gl_LocalInvocationID.x; i < d; i += 256u) {
        atomic_add_f_b2(dst + i, LD_F(b0, src + i));
    }
}

/* ============================================================================
 * 8. OP_RMS_FWD: Register-cached + optional fused FP16 output
 *    p0 = BS, p1 = n, p2 = asuint(eps), p3 = has_weight (0 for QKNorm), p4 = write_f16
 *    b0 = X, b1 = W, b2 = Y, b3 = inv_rms[BS], b4 = Y_f16_u32. Dispatch: (BS, 1, 1)
 * ============================================================================ */
#elif defined(OP_RMS_FWD)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint BS = pc.p0, n = pc.p1, has_w = pc.p3, write_f16 = pc.p4;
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
            float v0 = LD_F(b0, base + i0);
            float v1 = LD_F(b0, base + i0 + 1u);
            vr[cnt++] = vec2(v0, v1);
            ss += v0 * v0 + v1 * v1;
        }
        float inv = inversesqrt(wg_sum(ss, tid, 256u) / float(n) + eps);
        if (tid == 0u) ST_F(b3, r, inv);
        cnt = 0u;
        for (uint i2 = tid; i2 < n2; i2 += 256u) {
            uint i0 = i2 << 1;
            vec2 v = vr[cnt++];
            float w0 = (has_w != 0u) ? LD_F(b1, i0) : 1.0;
            float w1 = (has_w != 0u) ? LD_F(b1, i0 + 1u) : 1.0;
            float y0 = v.x * inv * w0;
            float y1 = v.y * inv * w1;
            if (write_f16 != 2u) {
                ST_F(b2, base + i0, y0);
                ST_F(b2, base + i0 + 1u, y1);
            }
            if (write_f16 != 0u) b4.u[r * n2 + i2] = packHalf2x16(vec2(y0, y1));
        }
        return;
    }
    float ss = 0.0;
    for (uint i = tid; i < n; i += 256u) {
        float v = LD_F(b0, base + i);
        ss += v * v;
    }
    float inv = inversesqrt(wg_sum(ss, tid, 256u) / float(n) + eps);
    if (tid == 0u) ST_F(b3, r, inv);
    if (write_f16 != 0u && (n & 1u) == 0u) {
        uint n2 = n >> 1;
        for (uint i2 = tid; i2 < n2; i2 += 256u) {
            uint i0 = i2 << 1;
            float w0 = (has_w != 0u) ? LD_F(b1, i0) : 1.0;
            float w1 = (has_w != 0u) ? LD_F(b1, i0 + 1u) : 1.0;
            float y0 = LD_F(b0, base + i0) * inv * w0;
            float y1 = LD_F(b0, base + i0 + 1u) * inv * w1;
            if (write_f16 != 2u) {
                ST_F(b2, base + i0, y0);
                ST_F(b2, base + i0 + 1u, y1);
            }
            b4.u[r * n2 + i2] = packHalf2x16(vec2(y0, y1));
        }
    } else {
        for (uint i = tid; i < n; i += 256u) {
            float v = LD_F(b0, base + i);
            float w = (has_w != 0u) ? LD_F(b1, i) : 1.0;
            ST_F(b2, base + i, v * inv * w);
        }
    }
}

/* ============================================================================
 * 9. OP_RMS_BWD_DX: Register-cached for n <= 1024 + optional direct FP16 dX output
 *    p0 = BS, p1 = n, p2 = accum, p3 = has_weight, p4 = write_f16
 *    b0 = dY, b1 = X, b2 = W, b3 = inv_rms, b4 = dX, b5 = dX_f16_u32. Dispatch: (BS, 1, 1)
 * ============================================================================ */
#elif defined(OP_RMS_BWD_DX)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint BS = pc.p0, n = pc.p1, accum = pc.p2, has_w = pc.p3, write_f16 = pc.p4;
    uint r = gl_WorkGroupID.x;
    if (r >= BS) return;
    uint tid = gl_LocalInvocationID.x;
    uint base = r * n;
    float inv = LD_F(b3, r);
    if (n <= 1024u && (n & 1u) == 0u) {
        uint n2 = n >> 1;
        vec2 dyr[2], xvr[2], wvr[2];
        uint cnt = 0u;
        float dot_s = 0.0;
        for (uint i2 = tid; i2 < n2; i2 += 256u) {
            uint i0 = i2 << 1;
            float dy0 = LD_F(b0, base + i0),      dy1 = LD_F(b0, base + i0 + 1u);
            float xv0 = LD_F(b1, base + i0),      xv1 = LD_F(b1, base + i0 + 1u);
            float wv0 = (has_w != 0u) ? LD_F(b2, i0)      : 1.0;
            float wv1 = (has_w != 0u) ? LD_F(b2, i0 + 1u) : 1.0;
            dyr[cnt] = vec2(dy0, dy1);
            xvr[cnt] = vec2(xv0, xv1);
            wvr[cnt] = vec2(wv0, wv1);
            cnt++;
            dot_s += (dy0 * wv0) * (xv0 * inv) + (dy1 * wv1) * (xv1 * inv);
        }
        float mean_d = wg_sum(dot_s, tid, 256u) / float(n);
        cnt = 0u;
        for (uint i2 = tid; i2 < n2; i2 += 256u) {
            uint i0 = i2 << 1;
            vec2 dyv = dyr[cnt], xvv = xvr[cnt], wvv = wvr[cnt];
            cnt++;
            float dx0 = inv * (dyv.x * wvv.x - (xvv.x * inv) * mean_d);
            float dx1 = inv * (dyv.y * wvv.y - (xvv.y * inv) * mean_d);
            if (accum != 0u) {
                dx0 += LD_F(b4, base + i0);
                dx1 += LD_F(b4, base + i0 + 1u);
            }
            ST_F(b4, base + i0,      dx0);
            ST_F(b4, base + i0 + 1u, dx1);
            if (write_f16 != 0u) b5.u[r * n2 + i2] = packHalf2x16(vec2(dx0, dx1));
        }
        return;
    }
    float dot_s = 0.0;
    for (uint i = tid; i < n; i += 256u) {
        float dy = LD_F(b0, base + i);
        float xv = LD_F(b1, base + i);
        float wv = (has_w != 0u) ? LD_F(b2, i) : 1.0;
        dot_s += (dy * wv) * (xv * inv);
    }
    float mean_d = wg_sum(dot_s, tid, 256u) / float(n);
    if (write_f16 != 0u && (n & 1u) == 0u) {
        uint n2 = n >> 1;
        for (uint i2 = tid; i2 < n2; i2 += 256u) {
            uint i0 = i2 << 1;
            float wv0 = (has_w != 0u) ? LD_F(b2, i0)      : 1.0;
            float wv1 = (has_w != 0u) ? LD_F(b2, i0 + 1u) : 1.0;
            float dx0 = inv * (LD_F(b0, base + i0)      * wv0 - (LD_F(b1, base + i0)      * inv) * mean_d);
            float dx1 = inv * (LD_F(b0, base + i0 + 1u) * wv1 - (LD_F(b1, base + i0 + 1u) * inv) * mean_d);
            if (accum != 0u) {
                dx0 += LD_F(b4, base + i0);
                dx1 += LD_F(b4, base + i0 + 1u);
            }
            ST_F(b4, base + i0,      dx0);
            ST_F(b4, base + i0 + 1u, dx1);
            b5.u[r * n2 + i2] = packHalf2x16(vec2(dx0, dx1));
        }
    } else {
        for (uint i = tid; i < n; i += 256u) {
            float dy = LD_F(b0, base + i);
            float xv = LD_F(b1, base + i);
            float wv = (has_w != 0u) ? LD_F(b2, i) : 1.0;
            float dx = inv * (dy * wv - (xv * inv) * mean_d);
            if (accum != 0u) dx += LD_F(b4, base + i);
            ST_F(b4, base + i, dx);
        }
    }
}

/* ============================================================================
 * 10. OP_RMS_BWD_DW: Coalesced 2D [32, 16] tile (128 B burst per Wave32, zero atomics!)
 *     p0 = BS, p1 = n. b0 = dY, b1 = X, b2 = inv_rms, b3 = dW (accum +=)
 *     Dispatch: ((n + 31) / 32, 1, 1)
 * ============================================================================ */
#elif defined(OP_RMS_BWD_DW)
layout(local_size_x = 32, local_size_y = 16, local_size_z = 1) in;
shared float s_col[16][32];
void main() {
    uint BS = pc.p0, n = pc.p1;
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint c = gl_WorkGroupID.x * 32u + lx;
    float acc = 0.0;
    if (c < n) {
        for (uint r = ly; r < BS; r += 16u) {
            float inv = LD_F(b2, r);
            acc += LD_F(b0, r * n + c) * (LD_F(b1, r * n + c) * inv);
        }
    }
    s_col[ly][lx] = acc;
    barrier();
    if (ly == 0u && c < n) {
        float tot = 0.0;
        for (uint j = 0u; j < 16u; j++) tot += s_col[j][lx];
        ST_F(b3, c, LD_F(b3, c) + tot);
    }
}

#endif
