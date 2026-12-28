/* ============================================================================
 * 30. OP_MOE_GATE_FWD: DeepSeek-V3 sigmoid top-k router + capacity slot assignment
 *     p0 = BS, p1 = d (even), p2 = E (<=32), p3 = K (<=4), p4 = C_cap
 *     b0 = xn_f16 [BS, d/2], b1 = w_gate [E, d], b2 = b_gate [E],
 *     b3 = topk_meta [BS * K * 4] {e_id, w_norm, s_raw, slot_or_ffffffff},
 *     b4 = slot_tok [E * C_cap] (pre-filled 0xFFFFFFFF),
 *     b5 = slot_cursor [E] (pre-zeroed), b6 = true_counts [E] (pre-zeroed)
 *     Dispatch: (BS, 1, 1)
 * ============================================================================ */
#if defined(OP_MOE_GATE_FWD)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
shared float s_moe_w[32][16];
shared float s_moe_s[32];
shared float s_moe_b[32];
void main() {
    uint BS = pc.p0, d = pc.p1, E = min(pc.p2, 32u), K = min(pc.p3, min(4u, E)), C_cap = pc.p4;
    uint t = gl_WorkGroupID.x;
    if (t >= BS) return;
    uint tid = gl_LocalInvocationID.x;
    uint n2 = d >> 1;
    uint xbase = t * n2;
    if (d <= 1024u && (d & 1u) == 0u) {
        uint nw = (256u + gl_SubgroupSize - 1u) / gl_SubgroupSize;
        uint sg = gl_SubgroupID;
        bool h0 = (tid < n2);
        bool h1 = (tid + 256u < n2);
        vec2 x0 = h0 ? unpackHalf2x16(b0.u[xbase + tid]) : vec2(0.0);
        vec2 x1 = h1 ? unpackHalf2x16(b0.u[xbase + tid + 256u]) : vec2(0.0);
        uint c0 = tid << 1;
        uint c1 = (tid + 256u) << 1;
        for (uint e = 0u; e < E; e++) {
            uint wbase = e * d;
            float acc = 0.0;
            if (h0) acc += x0.x * LD_F(b1, wbase + c0) + x0.y * LD_F(b1, wbase + c0 + 1u);
            if (h1) acc += x1.x * LD_F(b1, wbase + c1) + x1.y * LD_F(b1, wbase + c1 + 1u);
            float ws = subgroupAdd(acc);
            if (subgroupElect()) s_moe_w[e][sg] = ws;
        }
        barrier();
        if (tid < E) {
            float dot_v = 0.0;
            for (uint s = 0u; s < nw; s++) dot_v += s_moe_w[tid][s];
            float se = 1.0 / (1.0 + exp(-dot_v));
            s_moe_s[tid] = se;
            s_moe_b[tid] = se + LD_F(b2, tid);
        }
        barrier();
    } else {
        for (uint e = 0u; e < E; e++) {
            uint wbase = e * d;
            float acc = 0.0;
            for (uint i2 = tid; i2 < n2; i2 += 256u) {
                vec2 xv = unpackHalf2x16(b0.u[xbase + i2]);
                uint c = i2 << 1;
                acc += xv.x * LD_F(b1, wbase + c) + xv.y * LD_F(b1, wbase + c + 1u);
            }
            float dot_v = wg_sum(acc, tid, 256u);
            if (tid == 0u) {
                float se = 1.0 / (1.0 + exp(-dot_v));
                s_moe_s[e] = se;
                s_moe_b[e] = se + LD_F(b2, e);
            }
        }
        barrier();
    }
    if (tid == 0u) {
        uint idx[4] = uint[4](0u, 0u, 0u, 0u);
        float sum_s = 0.0;
        for (uint j = 0u; j < K; j++) {
            uint best_e = 0u;
            float best_v = -1e30;
            for (uint e = 0u; e < E; e++) {
                bool used = false;
                for (uint p = 0u; p < j; p++) {
                    if (idx[p] == e) used = true;
                }
                if (used) continue;
                if (s_moe_b[e] > best_v) {
                    best_v = s_moe_b[e];
                    best_e = e;
                }
            }
            idx[j] = best_e;
            sum_s += s_moe_s[best_e];
        }
        float inv = 1.0 / (sum_s + 1e-6);
        for (uint j = 0u; j < K; j++) {
            uint e = idx[j];
            uint mb = (t * K + j) * 4u;
            b3.u[mb + 0u] = e;
            ST_F(b3, mb + 1u, s_moe_s[e] * inv);
            ST_F(b3, mb + 2u, s_moe_s[e]);
            b3.u[mb + 3u] = 0xFFFFFFFFu;
        }
    }
}

/* ============================================================================
 * 30b. OP_MOE_ASSIGN_SLOTS: E-WG x 256T deterministic slot & load assignment
 *      Zero atomics, zero races, bit-identical t-ascending order!
 *      p0 = BS, p1 = E (<=32), p2 = K (<=4), p3 = C_cap
 *      b0 = topk_meta [BS * K * 4] (updates [3]), b1 = slot_tok [E * C_cap] (pre-filled 0xFFFFFFFF),
 *      b2 = true_counts [E] (accum +=)
 *      Dispatch: (E, 1, 1)
 * ============================================================================ */
#elif defined(OP_MOE_ASSIGN_SLOTS)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
shared uint s_as_tot[16];
shared uint s_as_off[16];
shared uint s_as_chunk;
void main() {
    uint BS = pc.p0, E = min(pc.p1, 32u), K = min(pc.p2, min(4u, E)), C_cap = pc.p3;
    uint e = gl_WorkGroupID.x;
    if (e >= E) return;
    uint tid = gl_LocalInvocationID.x;
    uint sg = gl_SubgroupID;
    uint nw = (256u + gl_SubgroupSize - 1u) / gl_SubgroupSize;
    uint cnt = 0u;
    uint base_slot = e * C_cap;
    for (uint t0 = 0u; t0 < BS; t0 += 256u) {
        uint t = t0 + tid;
        uint hit = 0u;
        uint hit_mb = 0u;
        if (t < BS) {
            for (uint j = 0u; j < K; j++) {
                uint mb = (t * K + j) * 4u;
                if (b0.u[mb] == e) {
                    hit = 1u;
                    hit_mb = mb;
                    break;
                }
            }
        }
        uint sg_ex = subgroupExclusiveAdd(hit);
        uint sg_tot = subgroupAdd(hit);
        if (subgroupElect()) s_as_tot[sg] = sg_tot;
        barrier();
        if (tid == 0u) {
            uint run = 0u;
            for (uint s = 0u; s < nw; s++) {
                s_as_off[s] = run;
                run += s_as_tot[s];
            }
            s_as_chunk = run;
        }
        barrier();
        if (hit != 0u) {
            uint slot = cnt + s_as_off[sg] + sg_ex;
            if (slot < C_cap) {
                b1.u[base_slot + slot] = t;
                b0.u[hit_mb + 3u] = slot;
            }
        }
        cnt += s_as_chunk;
        barrier();
    }
    if (tid == 0u) {
        b2.u[e] += cnt;
        b3.u[e] = min(cnt, C_cap);
    }
}

/* ============================================================================
 * 31. OP_MOE_GATHER_F16: Gather token FP16 rows into per-expert contiguous buffers
 *     p0 = E * C_cap, p1 = row_dim (even)
 *     b0 = src_f16 [BS, row_dim/2], b1 = slot_tok [E * C_cap], b2 = dst_f16 [E * C_cap, row_dim/2]
 *     Dispatch: (E * C_cap, 1, 1)
 * ============================================================================ */
#elif defined(OP_MOE_GATHER_F16)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint total_slots = pc.p0, n2 = pc.p1 >> 1;
    uint s = gl_WorkGroupID.x;
    if (s >= total_slots) return;
    uint tid = gl_LocalInvocationID.x;
    uint tok = b1.u[s];
    uint dst = s * n2;
    if (tok == 0xFFFFFFFFu) {
        for (uint i = tid; i < n2; i += 256u) b2.u[dst + i] = 0u;
    } else {
        uint src = tok * n2;
        for (uint i = tid; i < n2; i += 256u) b2.u[dst + i] = b0.u[src + i];
    }
}

/* ============================================================================
 * 32. OP_MOE_SCATTER_ADD: Zero-atomic token-per-WG weighted expert output combine
 *     p0 = BS, p1 = d, p2 = K (<=4), p3 = C_cap, p4 = mode (0: dst += sum, 1: dst = base + sum)
 *     b0 = exp_out [E * C_cap, d], b1 = topk_meta [BS * K * 4],
 *     b2 = dst [BS, d], b3 = base [BS, d] (mode==1)
 *     Dispatch: (BS, 1, 1)
 * ============================================================================ */
#elif defined(OP_MOE_SCATTER_ADD)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint BS = pc.p0, d = pc.p1, K = min(pc.p2, 4u), C_cap = pc.p3, mode = pc.p4;
    uint t = gl_WorkGroupID.x;
    if (t >= BS) return;
    uint tid = gl_LocalInvocationID.x;
    uint e_id[4];
    uint slot[4];
    float rw[4];
    for (uint j = 0u; j < K; j++) {
        uint mb = (t * K + j) * 4u;
        e_id[j] = b1.u[mb + 0u];
        rw[j]   = LD_F(b1, mb + 1u);
        slot[j] = b1.u[mb + 3u];
    }
    uint tbase = t * d;
    for (uint c = tid; c < d; c += 256u) {
        float acc = (mode != 0u) ? LD_F(b3, tbase + c) : LD_F(b2, tbase + c);
        for (uint j = 0u; j < K; j++) {
            if (slot[j] != 0xFFFFFFFFu) {
                uint sr = e_id[j] * C_cap + slot[j];
                acc += rw[j] * LD_F(b0, sr * d + c);
            }
        }
        ST_F(b2, tbase + c, acc);
    }
}

/* ============================================================================
 * 33. OP_MOE_BWD_PREP: Compute d_exp_out_f16 (pre-zeroed!) & d_rw[BS * K]
 *     p0 = BS, p1 = d (even), p2 = K (<=4), p3 = C_cap
 *     b0 = dy_f32 [BS, d], b1 = exp_out_f32 [E * C_cap, d], b2 = topk_meta [BS * K * 4],
 *     b3 = d_exp_out_f16 [E * C_cap, d/2], b4 = d_rw [BS * K]
 *     Dispatch: (BS, 1, 1)
 * ============================================================================ */
#elif defined(OP_MOE_BWD_PREP)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint BS = pc.p0, d = pc.p1, K = min(pc.p2, 4u), C_cap = pc.p3;
    uint t = gl_WorkGroupID.x;
    if (t >= BS) return;
    uint tid = gl_LocalInvocationID.x;
    uint n2 = d >> 1;
    uint tbase = t * d;
    for (uint j = 0u; j < K; j++) {
        uint mb = (t * K + j) * 4u;
        uint e = b2.u[mb + 0u];
        float rw = LD_F(b2, mb + 1u);
        uint slot = b2.u[mb + 3u];
        if (slot == 0xFFFFFFFFu) {
            if (tid == 0u) ST_F(b4, t * K + j, 0.0);
            continue;
        }
        uint sr = e * C_cap + slot;
        uint sbase = sr * d;
        uint dbase = sr * n2;
        float dp = 0.0;
        for (uint i2 = tid; i2 < n2; i2 += 256u) {
            uint c = i2 << 1;
            float dy0 = LD_F(b0, tbase + c);
            float dy1 = LD_F(b0, tbase + c + 1u);
            dp += dy0 * LD_F(b1, sbase + c) + dy1 * LD_F(b1, sbase + c + 1u);
            b3.u[dbase + i2] = packHalf2x16(vec2(dy0 * rw, dy1 * rw));
        }
        float tot = wg_sum(dp, tid, 256u);
        if (tid == 0u) ST_F(b4, t * K + j, tot);
    }
}

/* ============================================================================
 * 34. OP_MOE_BWD_SCATTER: Combine d_xn_exp + exact sigmoid top-k router d_x
 *     p0 = BS, p1 = d, p2 = K (<=4), p3 = C_cap, p4 = accum_dst (0 overwrite, 1 +=)
 *     b0 = d_xn_exp [E * C_cap, d], b1 = topk_meta [BS * K * 4], b2 = d_rw [BS * K],
 *     b3 = w_gate [E, d], b4 = d_xn [BS, d], b5 = d_z_out [BS * K]
 *     Dispatch: (BS, 1, 1)
 * ============================================================================ */
#elif defined(OP_MOE_BWD_SCATTER)
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint BS = pc.p0, d = pc.p1, K = min(pc.p2, 4u), C_cap = pc.p3, accum = pc.p4;
    uint t = gl_WorkGroupID.x;
    if (t >= BS) return;
    uint tid = gl_LocalInvocationID.x;
    uint e_id[4];
    uint slot[4];
    float rw[4];
    float sraw[4];
    float drw[4];
    float sum_s = 0.0;
    float mu = 0.0;
    for (uint j = 0u; j < K; j++) {
        uint mb = (t * K + j) * 4u;
        e_id[j] = b1.u[mb + 0u];
        rw[j]   = LD_F(b1, mb + 1u);
        sraw[j] = LD_F(b1, mb + 2u);
        slot[j] = b1.u[mb + 3u];
        drw[j]  = LD_F(b2, t * K + j);
        sum_s += sraw[j];
        mu += rw[j] * drw[j];
    }
    float inv_s = 1.0 / (sum_s + 1e-6);
    float dz[4];
    for (uint j = 0u; j < K; j++) {
        float ds = (drw[j] - mu) * inv_s;
        dz[j] = ds * sraw[j] * (1.0 - sraw[j]);
        if (tid == 0u) ST_F(b5, t * K + j, dz[j]);
    }
    uint tbase = t * d;
    for (uint c = tid; c < d; c += 256u) {
        float acc = (accum != 0u) ? LD_F(b4, tbase + c) : 0.0;
        for (uint j = 0u; j < K; j++) {
            if (slot[j] != 0xFFFFFFFFu) {
                uint sr = e_id[j] * C_cap + slot[j];
                acc += LD_F(b0, sr * d + c);
            }
            acc += dz[j] * LD_F(b3, e_id[j] * d + c);
        }
        ST_F(b4, tbase + c, acc);
    }
}

/* ============================================================================
 * 35. OP_MOE_GATE_BWD_DW: Zero-atomic router weight gradient d_w_gate[E, d] +=
 *     p0 = BS, p1 = d (even), p2 = E, p3 = K (<=4)
 *     b0 = xn_f16 [BS, d/2], b1 = topk_meta [BS * K * 4], b2 = d_z [BS * K], b3 = d_w_gate [E, d]
 *     Dispatch: ((d + 63) / 64, E, 1)
 * ============================================================================ */
#elif defined(OP_MOE_GATE_BWD_DW)
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
shared uint s_dw_tok[64];
shared float s_dw_dz[64];
shared uint s_dw_tot[4];
shared uint s_dw_off[4];
shared uint s_dw_nhit;
void main() {
    uint BS = pc.p0, d = pc.p1, E = pc.p2, K = min(pc.p3, 4u);
    uint tid = gl_LocalInvocationID.x;
    uint c = gl_WorkGroupID.x * 64u + tid;
    uint e = gl_WorkGroupID.y;
    if (e >= E) return;
    uint sg = gl_SubgroupID;
    uint nw = (64u + gl_SubgroupSize - 1u) / gl_SubgroupSize;
    uint n2 = d >> 1;
    uint c2 = c >> 1;
    bool hi = ((c & 1u) != 0u);
    bool valid_c = (c < d);
    float acc = 0.0;
    for (uint t0 = 0u; t0 < BS; t0 += 64u) {
        uint t = t0 + tid;
        uint hit = 0u;
        float hdz = 0.0;
        if (t < BS) {
            for (uint j = 0u; j < K; j++) {
                uint mb = (t * K + j) * 4u;
                if (b1.u[mb] == e) {
                    float dz = LD_F(b2, t * K + j);
                    if (dz != 0.0) {
                        hit = 1u;
                        hdz = dz;
                    }
                    break;
                }
            }
        }
        uint sg_ex = subgroupExclusiveAdd(hit);
        uint sg_tot = subgroupAdd(hit);
        if (subgroupElect()) s_dw_tot[sg] = sg_tot;
        barrier();
        if (tid == 0u) {
            uint run = 0u;
            for (uint s = 0u; s < nw; s++) {
                s_dw_off[s] = run;
                run += s_dw_tot[s];
            }
            s_dw_nhit = run;
        }
        barrier();
        if (hit != 0u) {
            uint idx = s_dw_off[sg] + sg_ex;
            s_dw_tok[idx] = t;
            s_dw_dz[idx] = hdz;
        }
        barrier();
        if (valid_c) {
            uint nh = s_dw_nhit;
            for (uint i = 0u; i < nh; i++) {
                vec2 xv = unpackHalf2x16(b0.u[s_dw_tok[i] * n2 + c2]);
                acc += s_dw_dz[i] * (hi ? xv.y : xv.x);
            }
        }
        barrier();
    }
    if (valid_c) {
        uint out_i = e * d + c;
        ST_F(b3, out_i, LD_F(b3, out_i) + acc);
    }
}

#endif
