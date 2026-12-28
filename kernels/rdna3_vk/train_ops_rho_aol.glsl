/* ============================================================================
 * 28. OP_SCALE_ROWS_F16: Scale packed FP16 d_logits16 rows by per-sequence ORPO weight
 *     or per-token Rho-1 mask.
 *     p0 = BS, p1 = S, p2 = V_pad, p3 = per_tok (0 = b1[tok / S], 1 = b1[tok])
 *     b0 = uint d_logits16[BS * (V_pad/2)], b1 = float scales[]
 *     Dispatch: ((BS * (V_pad >> 1) + 255) / 256, 1, 1)
 * ============================================================================ */
#if defined(OP_SCALE_ROWS_F16)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint BS = pc.p0, S = pc.p1, V_pad2 = pc.p2 >> 1, per_tok = pc.p3, row_off = pc.p4;
    uint idx = gl_GlobalInvocationID.x;
    uint total = BS * V_pad2;
    if (idx >= total) return;
    uint tok = idx / V_pad2;
    float sc = (per_tok != 0u) ? LD_F(b1, tok) : LD_F(b1, (tok + row_off) / S);
    b0.u[idx] = packHalf2x16(unpackHalf2x16(b0.u[idx]) * sc);
}

/* ============================================================================
 * 29. OP_RHO_MASK: Single-WG GPU histogram Rho-1 excess-loss selective token mask
 *     Zero CPU-GPU sync!
 *     p0 = BS, p1 = asuint(rho_keep), p2 = asuint(drop_top_frac), p3 = has_ref (0/1)
 *     b0 = losses[BS], b1 = ref_losses[BS], b2 = targets[BS] (i32, <0 masked),
 *     b3 = out_mask[BS] (f32 0.0/1.0), b4 = out_stats[4] {kept_cnt, kept_loss_sum, raw_loss_sum, n_valid}
 *     Dispatch: (1, 1, 1)
 * ============================================================================ */
#elif defined(OP_RHO_MASK)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
shared uint s_hist[256];
shared uint s_lo_bin;
shared uint s_hi_bin;
void main() {
    uint BS = pc.p0;
    float rho_keep = uintBitsToFloat(pc.p1);
    float drop_top_frac = uintBitsToFloat(pc.p2);
    uint has_ref = pc.p3;
    uint accum_stats = pc.p4;
    uint tid = gl_LocalInvocationID.x;

    float mn = 1e30, mx = -1e30, raw_sum = 0.0;
    uint n_val = 0u;
    for (uint i = tid; i < BS; i += 256u) {
        if (int(b2.u[i]) >= 0) {
            float l = LD_F(b0, i);
            float sc = l - ((has_ref != 0u) ? LD_F(b1, i) : 0.0);
            mn = min(mn, sc);
            mx = max(mx, sc);
            raw_sum += l;
            n_val++;
        }
    }
    float min_s = wg_min(mn, tid, 256u);
    float max_s = wg_max(mx, tid, 256u);
    float total_raw = wg_sum(raw_sum, tid, 256u);
    uint total_val = uint(round(wg_sum(float(n_val), tid, 256u)));

    if (total_val == 0u) {
        for (uint i = tid; i < BS; i += 256u) b3.u[i] = 0u;
        if (tid == 0u && accum_stats == 0u) {
            ST_F(b4, 0u, 0.0); ST_F(b4, 1u, 0.0); ST_F(b4, 2u, 0.0); ST_F(b4, 3u, 0.0);
        }
        return;
    }

    float span = max_s - min_s;
    if (span < 1e-6) {
        for (uint i = tid; i < BS; i += 256u) {
            ST_F(b3, i, (int(b2.u[i]) >= 0) ? 1.0 : 0.0);
        }
        if (tid == 0u) {
            float p0s = (accum_stats != 0u) ? LD_F(b4, 0u) : 0.0;
            float p1s = (accum_stats != 0u) ? LD_F(b4, 1u) : 0.0;
            float p2s = (accum_stats != 0u) ? LD_F(b4, 2u) : 0.0;
            float p3s = (accum_stats != 0u) ? LD_F(b4, 3u) : 0.0;
            ST_F(b4, 0u, p0s + float(total_val));
            ST_F(b4, 1u, p1s + total_raw);
            ST_F(b4, 2u, p2s + total_raw);
            ST_F(b4, 3u, p3s + float(total_val));
        }
        return;
    }

    float inv_span = 255.0 / span;
    s_hist[tid] = 0u;
    barrier();

    for (uint i = tid; i < BS; i += 256u) {
        if (int(b2.u[i]) >= 0) {
            float sc = LD_F(b0, i) - ((has_ref != 0u) ? LD_F(b1, i) : 0.0);
            uint bin = uint(clamp((sc - min_s) * inv_span, 0.0, 255.0));
            atomicAdd(s_hist[bin], 1u);
        }
    }
    barrier();

    if (tid == 0u) {
        uint target_drop = (drop_top_frac > 0.0) ? uint(float(total_val) * drop_top_frac) : 0u;
        uint target_keep = max(1u, uint(round(rho_keep * float(total_val))));
        uint dropped = 0u;
        int hi = 255;
        if (target_drop > 0u) {
            while (hi > 0 && dropped + s_hist[hi] <= target_drop) {
                dropped += s_hist[hi];
                hi--;
            }
        }
        uint acc = 0u;
        int lo = hi;
        for (int b = hi; b >= 0; b--) {
            acc += s_hist[b];
            lo = b;
            if (acc >= target_keep) break;
        }
        s_lo_bin = uint(lo);
        s_hi_bin = uint(hi);
    }
    barrier();

    uint lo_b = s_lo_bin, hi_b = s_hi_bin;
    uint k_cnt = 0u;
    float k_loss = 0.0;
    for (uint i = tid; i < BS; i += 256u) {
        bool keep = false;
        if (int(b2.u[i]) >= 0) {
            float l = LD_F(b0, i);
            float sc = l - ((has_ref != 0u) ? LD_F(b1, i) : 0.0);
            uint bin = uint(clamp((sc - min_s) * inv_span, 0.0, 255.0));
            if (bin >= lo_b && bin <= hi_b) {
                keep = true;
                k_cnt++;
                k_loss += l;
            }
        }
        ST_F(b3, i, keep ? 1.0 : 0.0);
    }
    float total_kept = wg_sum(float(k_cnt), tid, 256u);
    float total_kloss = wg_sum(k_loss, tid, 256u);
    if (tid == 0u) {
        float p0s = (accum_stats != 0u) ? LD_F(b4, 0u) : 0.0;
        float p1s = (accum_stats != 0u) ? LD_F(b4, 1u) : 0.0;
        float p2s = (accum_stats != 0u) ? LD_F(b4, 2u) : 0.0;
        float p3s = (accum_stats != 0u) ? LD_F(b4, 3u) : 0.0;
        ST_F(b4, 0u, p0s + total_kept);
        ST_F(b4, 1u, p1s + total_kloss);
        ST_F(b4, 2u, p2s + total_raw);
        ST_F(b4, 3u, p3s + float(total_val));
    }
}


/* ============================================================================
 * 36. OP_MUON_AOL_ROWS: Turbo-Muon (arXiv:2512.04632) AOL scaling vector
 *     p0 = gdim (M<=N ? M : N). b0 = A [B, gdim, gdim], b1 = s [B, gdim]
 *     Dispatch: (gdim, B, 1)
 * ============================================================================ */
#elif defined(OP_MUON_AOL_ROWS)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint g = pc.p0;
    uint r = gl_WorkGroupID.x;
    uint b = gl_WorkGroupID.y;
    if (r >= g) return;
    uint tid = gl_LocalInvocationID.x;
    uint base = (b * g + r) * g;
    float sum_a = 0.0;
    for (uint c = tid; c < g; c += 256u) sum_a += abs(LD_F(b0, base + c));
    float tot = wg_sum(sum_a, tid, 256u);
    if (tid == 0u) ST_F(b1, b * g + r, inversesqrt(max(tot, 1e-7)));
}

/* ============================================================================
 * 37. OP_MUON_AOL_APPLY: Apply s[i]*s[j] to A[B,g,g] and pack FP16 A_f16
 *     p0 = gdim (even). b0 = A [B, g, g], b1 = s [B, g], b2 = A_f16 [B, g, g/2]
 *     Dispatch: (gdim, B, 1)
 * ============================================================================ */
#elif defined(OP_MUON_AOL_APPLY)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint g = pc.p0;
    uint g2 = g >> 1;
    uint r = gl_WorkGroupID.x;
    uint b = gl_WorkGroupID.y;
    if (r >= g) return;
    uint tid = gl_LocalInvocationID.x;
    uint sb = b * g;
    float sr = LD_F(b1, sb + r);
    uint abase = (sb + r) * g;
    uint hbase = (sb + r) * g2;
    for (uint c2 = tid; c2 < g2; c2 += 256u) {
        uint c = c2 << 1;
        float v0 = LD_F(b0, abase + c)      * sr * LD_F(b1, sb + c);
        float v1 = LD_F(b0, abase + c + 1u) * sr * LD_F(b1, sb + c + 1u);
        ST_F(b0, abase + c,      v0);
        ST_F(b0, abase + c + 1u, v1);
        b2.u[hbase + c2] = packHalf2x16(vec2(v0, v1));
    }
}

/* ============================================================================
 * 38. OP_MUON_AOL_X: Apply row (M<=N) or col (M>N) AOL scale s to X & pack FP16
 *     p0 = M, p1 = N (even), p2 = scale_rows (1 if M<=N else 0)
 *     b0 = X [B, M, N], b1 = s [B, g], b2 = X_f16 [B, M, N/2]
 *     Dispatch: (M, B, 1)
 * ============================================================================ */
#elif defined(OP_MUON_AOL_X)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint M = pc.p0, N = pc.p1, scale_rows = pc.p2;
    uint N2 = N >> 1;
    uint r = gl_WorkGroupID.x;
    uint b = gl_WorkGroupID.y;
    if (r >= M) return;
    uint tid = gl_LocalInvocationID.x;
    uint xbase = (b * M + r) * N;
    uint hbase = (b * M + r) * N2;
    if (scale_rows != 0u) {
        float sr = LD_F(b1, b * M + r);
        for (uint c2 = tid; c2 < N2; c2 += 256u) {
            uint c = c2 << 1;
            float v0 = LD_F(b0, xbase + c)      * sr;
            float v1 = LD_F(b0, xbase + c + 1u) * sr;
            ST_F(b0, xbase + c,      v0);
            ST_F(b0, xbase + c + 1u, v1);
            b2.u[hbase + c2] = packHalf2x16(vec2(v0, v1));
        }
    } else {
        uint sb = b * N;
        for (uint c2 = tid; c2 < N2; c2 += 256u) {
            uint c = c2 << 1;
            float v0 = LD_F(b0, xbase + c)      * LD_F(b1, sb + c);
            float v1 = LD_F(b0, xbase + c + 1u) * LD_F(b1, sb + c + 1u);
            ST_F(b0, xbase + c,      v0);
            ST_F(b0, xbase + c + 1u, v1);
            b2.u[hbase + c2] = packHalf2x16(vec2(v0, v1));
        }
    }
}

/* ============================================================================
 * 39. OP_MOE_GATE_GRAD_CENTER: Zero common-mode drift on router weight grads
 *     p0 = E, p1 = d. b0 = d_w_gate [E, d]. Dispatch: ((d + 255) / 256, 1, 1)
 * ============================================================================ */
#elif defined(OP_MOE_GATE_GRAD_CENTER)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint E = pc.p0, d = pc.p1;
    uint c = gl_GlobalInvocationID.x;
    if (c >= d || E == 0u) return;
    float sum = 0.0;
    for (uint e = 0u; e < E; e++) sum += LD_F(b0, e * d + c);
    float mean = sum / float(E);
    for (uint e = 0u; e < E; e++) ST_F(b0, e * d + c, LD_F(b0, e * d + c) - mean);
}

#endif
