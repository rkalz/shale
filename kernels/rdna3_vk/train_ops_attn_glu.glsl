/* ============================================================================
 * 11. OP_ROPE: Full-Wave32 (4 heads/WG) + optional direct FP16 output
 *     p0 = BS, p1 = S, p2 = nh, p3 = hd, p4 = is_bwd, p5 = write_f16 (0=f32, 1=both, 2=f16 only)
 *     b0 = cos, b1 = sin, b2 = QK (in-place f32), b3 = out_f16_u32. Dispatch: ((BS * nh + 3) / 4, 1, 1)
 * ============================================================================ */
#if defined(OP_ROPE)
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
void main() {
    uint BS = pc.p0, S = pc.p1, nh = pc.p2, hd = pc.p3, is_bwd = pc.p4, write_f16 = pc.p5;
    uint idx = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
    if (idx >= BS * nh) return;
    uint row = idx / nh;
    uint h = idx - row * nh;
    uint pos = row % S;
    uint half_hd = hd >> 1;
    uint rbase = pos * half_hd;
    uint base = (row * nh + h) * hd;
    float sgn = (is_bwd != 0u) ? -1.0 : 1.0;
    uint lx = gl_LocalInvocationID.x;
    for (uint bi = 0u; bi < half_hd; bi += 32u) {
        uint i = bi + lx;
        bool act = (i < half_hd);
        float r0 = 0.0, r1 = 0.0;
        if (act) {
            float v0 = LD_F(b2, base + i);
            float v1 = LD_F(b2, base + i + half_hd);
            float cs = LD_F(b0, rbase + i);
            float sn = LD_F(b1, rbase + i) * sgn;
            r0 = v0 * cs - v1 * sn;
            r1 = v0 * sn + v1 * cs;
            if (write_f16 != 2u) {
                ST_F(b2, base + i,           r0);
                ST_F(b2, base + i + half_hd, r1);
            }
        }
        if (write_f16 != 0u && (half_hd & 1u) == 0u) {
            float r0_hi = subgroupShuffleXor(r0, 1u);
            float r1_hi = subgroupShuffleXor(r1, 1u);
            if (act && ((lx & 1u) == 0u)) {
                b3.u[(base + i) >> 1]           = packHalf2x16(vec2(r0, r0_hi));
                b3.u[(base + i + half_hd) >> 1] = packHalf2x16(vec2(r1, r1_hi));
            }
        }
    }
}

/* ============================================================================
 * 11b. OP_ATTN_PRE_D: Precompute D_vec = rowsum(O * dO) (4 rows/WG, zero barriers)
 *      p0 = BS_nh, p1 = hd, p2 = o_is_f16 (0=fp32, 1=packed fp16).
 *      b0 = O, b1 = dO, b2 = D_vec. Dispatch: ((BS_nh + 3) / 4, 1, 1)
 * ============================================================================ */
#elif defined(OP_ATTN_PRE_D)
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
void main() {
    uint r = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
    if (r >= pc.p0) return;
    uint lx = gl_LocalInvocationID.x;
    uint hd = pc.p1;
    uint o_is_f16 = pc.p2;
    uint base = r * hd;
    float s = 0.0;
    if (o_is_f16 != 0u && (hd & 1u) == 0u) {
        uint hd2 = hd >> 1;
        uint base2 = base >> 1;
        for (uint i2 = lx; i2 < hd2; i2 += 32u) {
            vec2 ov = unpackHalf2x16(b0.u[base2 + i2]);
            uint i0 = i2 << 1;
            s += ov.x * LD_F(b1, base + i0) + ov.y * LD_F(b1, base + i0 + 1u);
        }
    } else {
        for (uint i = lx; i < hd; i += 32u) {
            s += LD_F(b0, base + i) * LD_F(b1, base + i);
        }
    }
    float D = subgroupAdd(s);
    if (lx == 0u) ST_F(b2, r, D);
}

/* ============================================================================
 * 12. OP_ATTN_FWD: Tiled Multi-Wave32 LDS FlashAttention (4 Wave32s x 16-key tile)
 *     4 queries share each K/V tile in LDS (4x less VRAM traffic, 16x fewer barriers!)
 *     p0 = B, p1 = S, p2 = nh, p3 = n_kv, p4 = hd (<= 128)
 *     b0 = Q, b1 = K, b2 = V, b3 = O, b4 = LSE. Dispatch: ((S + 3) / 4, nh, B)
 * ============================================================================ */
#elif defined(OP_ATTN_FWD)
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
shared float sK[16][128];
shared float sV[16][128];
void main() {
    uint B = pc.p0, S = pc.p1, nh = pc.p2, n_kv = pc.p3, hd = pc.p4;
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint b = gl_WorkGroupID.z, h = gl_WorkGroupID.y;
    uint q_base = gl_WorkGroupID.x * 4u;
    uint qpos = q_base + ly;
    bool is_active = (b < B && h < nh && qpos < S);
    uint q_max = min(q_base + 3u, S - 1u);
    uint kvh = h / (nh / n_kv);
    uint qdim = nh * hd;
    uint kvdim = n_kv * hd;
    float inv_sqrt_hd_l2 = inversesqrt(float(hd)) * 1.4426950408889634;
    uint qrow = (b * S + min(qpos, S - 1u)) * qdim + h * hd;

    float qreg[4], oreg[4];
    for (uint j = 0u; j < 4u; j++) {
        uint idx = lx + j * 32u;
        qreg[j] = (is_active && idx < hd) ? LD_F(b0, qrow + idx) : 0.0;
        oreg[j] = 0.0;
    }

    float m_max = -1e30, l_sum = 0.0;
    for (uint t0 = 0u; t0 <= q_max; t0 += 16u) {
        uint t_end = min(16u, q_max - t0 + 1u);
        for (uint tt = ly; tt < t_end; tt += 4u) {
            uint krow = (b * S + t0 + tt) * kvdim + kvh * hd;
            for (uint j = 0u; j < 4u; j++) {
                uint c = lx + j * 32u;
                if (c >= hd) break;
                sK[tt][c] = LD_F(b1, krow + c);
                sV[tt][c] = LD_F(b2, krow + c);
            }
        }
        barrier();
        if (is_active) {
            uint lim = (t0 + t_end <= qpos + 1u) ? t_end : ((qpos >= t0) ? (qpos - t0 + 1u) : 0u);
            for (uint tt = 0u; tt < lim; tt++) {
                float dot_p = 0.0;
                for (uint j = 0u; j < 4u; j++) {
                    if (j * 32u >= hd) break;
                    dot_p += qreg[j] * sK[tt][lx + j * 32u];
                }
                float sc = subgroupAdd(dot_p) * inv_sqrt_hd_l2;
                float nm = max(m_max, sc);
                float a = exp2(m_max - nm);
                float bt = exp2(sc - nm);
                l_sum = l_sum * a + bt;
                m_max = nm;
                for (uint j = 0u; j < 4u; j++) {
                    if (j * 32u >= hd) break;
                    oreg[j] = oreg[j] * a + bt * sV[tt][lx + j * 32u];
                }
            }
        }
        barrier();
    }
    if (is_active) {
        float inv_l = 1.0 / l_sum;
        if (lx == 0u) ST_F(b4, (b * S + qpos) * nh + h, (m_max * 0.6931471805599453) + log(l_sum));
        for (uint j = 0u; j < 4u; j++) {
            uint idx = lx + j * 32u;
            if (idx < hd) ST_F(b3, qrow + idx, oreg[j] * inv_l);
        }
    }
}

/* ============================================================================
 * 13. OP_ATTN_BWD_DQ: Tiled Multi-Wave32 LDS FlashAttention dQ (4 Wave32s x 16-key tile)
 *     b0=Q, b1=K, b2=V, b3=O, b4=dO, b5=LSE, b6=dQ, b7=D_vec. Dispatch: ((S + 3) / 4, nh, B)
 * ============================================================================ */
#elif defined(OP_ATTN_BWD_DQ)
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
shared float sK[16][128];
shared float sV[16][128];
void main() {
    uint B = pc.p0, S = pc.p1, nh = pc.p2, n_kv = pc.p3, hd = pc.p4;
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint b = gl_WorkGroupID.z, h = gl_WorkGroupID.y;
    uint q_base = gl_WorkGroupID.x * 4u;
    uint qpos = q_base + ly;
    bool is_active = (b < B && h < nh && qpos < S);
    uint q_max = min(q_base + 3u, S - 1u);
    uint kvh = h / (nh / n_kv);
    uint qdim = nh * hd;
    uint kvdim = n_kv * hd;
    float inv_sqrt_hd = inversesqrt(float(hd));
    float inv_sqrt_hd_l2 = inv_sqrt_hd * 1.4426950408889634;
    uint qrow = (b * S + min(qpos, S - 1u)) * qdim + h * hd;
    float lse_l2 = is_active ? (LD_F(b5, (b * S + qpos) * nh + h) * 1.4426950408889634) : 0.0;

    float doreg[4], dqreg[4], qreg[4];
    for (uint j = 0u; j < 4u; j++) {
        uint idx = lx + j * 32u;
        doreg[j] = (is_active && idx < hd) ? LD_F(b4, qrow + idx) : 0.0;
        qreg[j]  = (is_active && idx < hd) ? LD_F(b0, qrow + idx) : 0.0;
        dqreg[j] = 0.0;
    }
    float D = is_active ? LD_F(b7, (b * S + qpos) * nh + h) : 0.0;

    for (uint t0 = 0u; t0 <= q_max; t0 += 16u) {
        uint t_end = min(16u, q_max - t0 + 1u);
        for (uint tt = ly; tt < t_end; tt += 4u) {
            uint krow = (b * S + t0 + tt) * kvdim + kvh * hd;
            for (uint j = 0u; j < 4u; j++) {
                uint c = lx + j * 32u;
                if (c >= hd) break;
                sK[tt][c] = LD_F(b1, krow + c);
                sV[tt][c] = LD_F(b2, krow + c);
            }
        }
        barrier();
        if (is_active) {
            uint lim = (t0 + t_end <= qpos + 1u) ? t_end : ((qpos >= t0) ? (qpos - t0 + 1u) : 0u);
            for (uint tt = 0u; tt < lim; tt++) {
                float dot_qk = 0.0, dot_dv = 0.0;
                for (uint j = 0u; j < 4u; j++) {
                    if (j * 32u >= hd) break;
                    uint c = lx + j * 32u;
                    dot_qk += qreg[j] * sK[tt][c];
                    dot_dv += doreg[j] * sV[tt][c];
                }
                float p_val = exp2(subgroupAdd(dot_qk) * inv_sqrt_hd_l2 - lse_l2);
                float ds = p_val * (subgroupAdd(dot_dv) - D) * inv_sqrt_hd;
                for (uint j = 0u; j < 4u; j++) {
                    if (j * 32u >= hd) break;
                    dqreg[j] += ds * sK[tt][lx + j * 32u];
                }
            }
        }
        barrier();
    }
    if (is_active) {
        for (uint j = 0u; j < 4u; j++) {
            uint idx = lx + j * 32u;
            if (idx < hd) ST_F(b6, qrow + idx, dqreg[j]);
        }
    }
}

/* ============================================================================
 * 14. OP_ATTN_BWD_DKV: Tiled Multi-Wave32 LDS FlashAttention dK/dV (4 keys/WG x 16-query tile)
 *     b0=Q, b1=K, b2=V, b3=dO, b4=LSE, b5=D_vec, b6=dK, b7=dV. Dispatch: ((S + 3) / 4, n_kv, B)
 * ============================================================================ */
#elif defined(OP_ATTN_BWD_DKV)
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
shared float sQ[16][128];
shared float sdO[16][128];
shared float sLSE[16];
shared float sD[16];
void main() {
    uint B = pc.p0, S = pc.p1, nh = pc.p2, n_kv = pc.p3, hd = pc.p4;
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint b = gl_WorkGroupID.z, kvh = gl_WorkGroupID.y;
    uint k_base = gl_WorkGroupID.x * 4u;
    uint kpos = k_base + ly;
    bool is_active = (b < B && kvh < n_kv && kpos < S);
    uint kv_mul = nh / n_kv;
    uint qdim = nh * hd;
    uint kvdim = n_kv * hd;
    float inv_sqrt_hd = inversesqrt(float(hd));
    float inv_sqrt_hd_l2 = inv_sqrt_hd * 1.4426950408889634;
    uint krow = (b * S + min(kpos, S - 1u)) * kvdim + kvh * hd;

    float kreg[4], vreg[4], dkreg[4], dvreg[4];
    for (uint j = 0u; j < 4u; j++) {
        uint idx = lx + j * 32u;
        kreg[j]  = (is_active && idx < hd) ? LD_F(b1, krow + idx) : 0.0;
        vreg[j]  = (is_active && idx < hd) ? LD_F(b2, krow + idx) : 0.0;
        dkreg[j] = 0.0;
        dvreg[j] = 0.0;
    }

    for (uint g = 0u; g < kv_mul; g++) {
        uint h = kvh * kv_mul + g;
        for (uint q0 = k_base; q0 < S; q0 += 16u) {
            uint q_end = min(16u, S - q0);
            for (uint qq = ly; qq < q_end; qq += 4u) {
                uint qp = q0 + qq;
                uint qrow = (b * S + qp) * qdim + h * hd;
                if (lx == 0u) {
                    sLSE[qq] = LD_F(b4, (b * S + qp) * nh + h) * 1.4426950408889634;
                    sD[qq]   = LD_F(b5, (b * S + qp) * nh + h);
                }
                for (uint j = 0u; j < 4u; j++) {
                    uint c = lx + j * 32u;
                    if (c >= hd) break;
                    sQ[qq][c]  = LD_F(b0, qrow + c);
                    sdO[qq][c] = LD_F(b3, qrow + c);
                }
            }
            barrier();
            if (is_active) {
                uint start_q = (kpos > q0) ? (kpos - q0) : 0u;
                for (uint qq = start_q; qq < q_end; qq++) {
                    float dot_qk = 0.0, dot_dv = 0.0;
                    for (uint j = 0u; j < 4u; j++) {
                        if (j * 32u >= hd) break;
                        uint c = lx + j * 32u;
                        dot_qk += sQ[qq][c] * kreg[j];
                        dot_dv += sdO[qq][c] * vreg[j];
                    }
                    float p_val = exp2(subgroupAdd(dot_qk) * inv_sqrt_hd_l2 - sLSE[qq]);
                    float ds = p_val * (subgroupAdd(dot_dv) - sD[qq]) * inv_sqrt_hd;
                    for (uint j = 0u; j < 4u; j++) {
                        if (j * 32u >= hd) break;
                        uint c = lx + j * 32u;
                        dkreg[j] += ds * sQ[qq][c];
                        dvreg[j] += p_val * sdO[qq][c];
                    }
                }
            }
            barrier();
        }
    }
    if (is_active) {
        for (uint j = 0u; j < 4u; j++) {
            uint idx = lx + j * 32u;
            if (idx < hd) {
                ST_F(b6, krow + idx, dkreg[j]);
                ST_F(b7, krow + idx, dvreg[j]);
            }
        }
    }
}

/* ============================================================================
 * 15. OP_GLU_FWD: Coalesced 2-pair (4-float)/thread + optional fused FP16 output
 *     p0 = n (even), p1 = use_silu, p2 = write_f16
 *     b0 = gate, b1 = up, b2 = out_f32, b3 = out_f16_u32
 *     Dispatch: (((n >> 1) + 511) / 512, 1, 1)
 * ============================================================================ */
#elif defined(OP_GLU_FWD)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint n2 = pc.p0 >> 1, us = pc.p1, write_f16 = pc.p2;
    uint wbase = gl_WorkGroupID.x * 512u + gl_LocalInvocationID.x;
    for (uint k = 0u; k < 2u; k++) {
        uint i2 = wbase + k * 256u;
        if (i2 >= n2) break;
        uint i0 = i2 << 1;
        float g0 = LD_F(b0, i0),      u0 = LD_F(b1, i0);
        float g1 = LD_F(b0, i0 + 1u), u1 = LD_F(b1, i0 + 1u);
        float a0 = (us != 0u) ? (g0 / (1.0 + exp(-g0)) * u0) : ((g0 > 0.0) ? (g0 * g0 * u0) : 0.0);
        float a1 = (us != 0u) ? (g1 / (1.0 + exp(-g1)) * u1) : ((g1 > 0.0) ? (g1 * g1 * u1) : 0.0);
        if (write_f16 != 2u) {
            ST_F(b2, i0,      a0);
            ST_F(b2, i0 + 1u, a1);
        }
        if (write_f16 != 0u) b3.u[i2] = packHalf2x16(vec2(a0, a1));
    }
}

/* ============================================================================
 * 16. OP_GLU_BWD: Coalesced 2-pair (4-float)/thread + direct packed FP16 output
 *     p0 = n (even), p1 = use_silu, p2 = out_f16
 *     b0 = dOut, b1 = gate, b2 = up, b3 = dGate (f16 u32 or f32), b4 = dUp (f16 u32 or f32)
 *     Dispatch: (((n >> 1) + 511) / 512, 1, 1)
 * ============================================================================ */
#elif defined(OP_GLU_BWD)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint n2 = pc.p0 >> 1, us = pc.p1, out_f16 = pc.p2;
    uint wbase = gl_WorkGroupID.x * 512u + gl_LocalInvocationID.x;
    for (uint k = 0u; k < 2u; k++) {
        uint i2 = wbase + k * 256u;
        if (i2 >= n2) break;
        uint i0 = i2 << 1;
        float dout0 = LD_F(b0, i0),      g0 = LD_F(b1, i0),      u0 = LD_F(b2, i0);
        float dout1 = LD_F(b0, i0 + 1u), g1 = LD_F(b1, i0 + 1u), u1 = LD_F(b2, i0 + 1u);
        float dg0, du0, dg1, du1;
        if (us != 0u) {
            float sg0 = 1.0 / (1.0 + exp(-g0)); float si0 = g0 * sg0;
            du0 = dout0 * si0; dg0 = dout0 * u0 * (sg0 + si0 * (1.0 - sg0));
            float sg1 = 1.0 / (1.0 + exp(-g1)); float si1 = g1 * sg1;
            du1 = dout1 * si1; dg1 = dout1 * u1 * (sg1 + si1 * (1.0 - sg1));
        } else {
            dg0 = (g0 > 0.0) ? (dout0 * (2.0 * g0) * u0) : 0.0;
            du0 = (g0 > 0.0) ? (dout0 * (g0 * g0)) : 0.0;
            dg1 = (g1 > 0.0) ? (dout1 * (2.0 * g1) * u1) : 0.0;
            du1 = (g1 > 0.0) ? (dout1 * (g1 * g1)) : 0.0;
        }
        if (out_f16 != 0u) {
            b3.u[i2] = packHalf2x16(vec2(dg0, dg1));
            b4.u[i2] = packHalf2x16(vec2(du0, du1));
        } else {
            ST_F(b3, i0,      dg0); ST_F(b3, i0 + 1u, dg1);
            ST_F(b4, i0,      du0); ST_F(b4, i0 + 1u, du1);
        }
    }
}

#endif
