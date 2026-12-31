#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

static void vk_train_prepare_microbatch(VkTrainState& s, uint32_t& valid_cnt, uint32_t& valid_t2,
                                        uint32_t& n_chunks, uint64_t& total_grpo_segs) {
    const SilTrainOpts* opts = s.opts;
    const uint32_t B = s.B, S = s.S, BS = s.BS, V = s.V;
    valid_cnt = 0u; valid_t2 = 0u;
    if (s.orpo_ok) {
        uint32_t n_pairs = B / 2u;
        for (uint32_t p = 0; p < n_pairs; p++) {
            size_t si = (size_t)(vk_xorshift32(&s.rng) % (uint32_t)opts->orpo_n_pairs);
            uint32_t rw = 2u * p, rl = 2u * p + 1u;
            const int32_t* wi = opts->orpo_w_in + si * (size_t)S;
            const int32_t* wt = opts->orpo_w_tgt + si * (size_t)S;
            const int32_t* li = opts->orpo_l_in + si * (size_t)S;
            const int32_t* lt = opts->orpo_l_tgt + si * (size_t)S;
            for (uint32_t k = 0; k < S; k++) {
                int32_t ti = wi[k], tt = wt[k];
                s.h_in[rw * S + k] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                if (tt >= 0 && (uint32_t)tt < V) { s.h_tgt[rw * S + k] = tt; valid_cnt++; }
                else s.h_tgt[rw * S + k] = -1;
                ti = li[k]; tt = lt[k];
                s.h_in[rl * S + k] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                if (tt >= 0 && (uint32_t)tt < V) { s.h_tgt[rl * S + k] = tt; valid_cnt++; }
                else s.h_tgt[rl * S + k] = -1;
            }
        }
    } else if (s.grpo_ok) {
        double grpo_den = (opts->grpo_norm_len > 0) ? (double)opts->grpo_norm_len : (double)S;
        for (uint32_t b = 0; b < B; b++) {
            size_t si = (size_t)(vk_xorshift32(&s.rng) % (uint32_t)opts->grpo_n_seqs);
            const int32_t* gi_row = opts->grpo_in + si * (size_t)S;
            const int32_t* gt_row = opts->grpo_tgt + si * (size_t)S;
            const float*   ga_row = opts->grpo_tok_adv ? (opts->grpo_tok_adv + si * (size_t)S) : nullptr;
            float row_adv = opts->grpo_adv[si];
            if (row_adv > s.grpo_clip) row_adv = s.grpo_clip;
            else if (row_adv < -s.grpo_clip) row_adv = -s.grpo_clip;
            for (uint32_t k = 0; k < S; k++) {
                int32_t ti = gi_row[k], tt = gt_row[k];
                s.h_in[b * S + k] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                if (tt >= 0 && (uint32_t)tt < V) {
                    s.h_tgt[b * S + k] = tt;
                    valid_cnt++;
                    float adv = ga_row ? ga_row[k] : row_adv;
                    if (adv > s.grpo_clip) adv = s.grpo_clip;
                    else if (adv < -s.grpo_clip) adv = -s.grpo_clip;
                    if (s.crema_ok) {
                        s.h_raw_adv[b * S + k] = adv;
                        s.h_ref_nll[b * S + k] = s.grpo_ref_nll[si * (size_t)S + k];
                        s.h_seq_scales[b * S + k] = 0.0f;
                    } else {
                        s.h_seq_scales[b * S + k] = (float)((double)adv * (s.grpo_amp / grpo_den));
                    }
                } else {
                    s.h_tgt[b * S + k] = -1;
                    if (s.crema_ok) { s.h_raw_adv[b * S + k] = 0.0f; s.h_ref_nll[b * S + k] = 0.0f; }
                    s.h_seq_scales[b * S + k] = 0.0f;
                }
            }
        }
    } else if (s.sft_ok) {
        for (uint32_t b = 0; b < B; b++) {
            size_t si = (size_t)(vk_xorshift32(&s.rng) % (uint32_t)opts->sft_n_seqs);
            const int32_t* si_row = opts->sft_in + si * (size_t)S;
            const int32_t* st_row = opts->sft_tgt + si * (size_t)S;
            for (uint32_t k = 0; k < S; k++) {
                int32_t ti = si_row[k], tt = st_row[k];
                s.h_in[b * S + k] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                if (tt >= 0 && (uint32_t)tt < V) { s.h_tgt[b * S + k] = tt; valid_cnt++; }
                else s.h_tgt[b * S + k] = -1;
            }
        }
    } else {
        uint64_t max_off = s.win_len - (uint64_t)S - 1ULL;
        for (uint32_t b = 0; b < B; b++) {
            uint64_t r64 = ((uint64_t)vk_xorshift32(&s.rng) << 32) | (uint64_t)vk_xorshift32(&s.rng);
            uint64_t off = (max_off > 0ULL) ? (r64 % (max_off + 1ULL)) : 0ULL;
            uint64_t base_idx = s.win_off + off;
            for (uint32_t k = 0; k < S; k++) {
                int32_t ti = s.get_tok(base_idx + (uint64_t)k);
                int32_t tt = s.get_tok(base_idx + (uint64_t)k + 1ULL);
                s.h_in[b * S + k] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                s.h_tgt[b * S + k] = (tt >= 0 && (uint32_t)tt < V) ? tt : 0;
                valid_cnt++;
                if (s.use_rho_ref) {
                    uint64_t ridx = base_idx + (uint64_t)k;
                    s.h_ref_loss[b * S + k] = (ridx < opts->rho_ref_n)
                        ? ((float)opts->rho_ref_u8[ridx] * s.rho_ref_scale) : 0.0f;
                }
            }
        }
    }
    if (s.use_doc_mask) {
        for (uint32_t b = 0; b < B; b++) {
            uint32_t doc = 0u;
            for (uint32_t k = 0; k < S; k++) {
                s.h_doc_id[b * S + k] = doc;
                if (s.h_in[b * S + k] == opts->eot_id) doc++;
            }
        }
    }
    if (s.grpo_ok) {
        for (uint32_t b = 0; b < B; b++) {
            if (s.use_doc_mask) {
                uint32_t last_doc = 0xFFFFFFFFu;
                for (uint32_t k = 0; k < S; k++) {
                    if (s.h_tgt[b * S + k] >= 0 && s.h_doc_id[b * S + k] != last_doc) {
                        last_doc = s.h_doc_id[b * S + k];
                        total_grpo_segs++;
                    }
                }
            } else {
                for (uint32_t k = 0; k < S; k++) {
                    if (s.h_tgt[b * S + k] >= 0) { total_grpo_segs++; break; }
                }
            }
        }
    }
    if (s.use_mtp) {
        for (uint32_t b = 0; b < B; b++) {
            uint32_t rb = b * S;
            for (uint32_t k = 0; k < S; k++) {
                int32_t t1 = s.h_tgt[rb + k];
                s.h_mtp_in[rb + k] = (t1 >= 0 && (uint32_t)t1 < V) ? t1 : 0;
                if (k + 1u < S && t1 >= 0 && s.h_tgt[rb + k + 1u] >= 0) {
                    s.h_tgt2[rb + k] = s.h_tgt[rb + k + 1u];
                    valid_t2++;
                } else {
                    s.h_tgt2[rb + k] = -1;
                }
            }
        }
    }
    static constexpr uint32_t MAX_CSR_CHUNK = 64u;
    uint32_t n_uniq = 0u;
    for (uint32_t i = 0; i < BS; i++) {
        uint32_t tok = (uint32_t)s.h_in[i];
        if (s.h_csr_cnt[tok] == 0u) s.h_csr_uniq[n_uniq++] = tok;
        s.h_csr_cnt[tok]++;
    }
    uint32_t run = 0u;
    n_chunks = 0u;
    for (uint32_t u = 0; u < n_uniq; u++) {
        uint32_t tok = s.h_csr_uniq[u], cnt = s.h_csr_cnt[tok];
        s.h_csr_wpos[tok] = run;
        if (cnt <= MAX_CSR_CHUNK) {
            s.h_csr_toks[n_chunks] = tok;
            s.h_csr_off[n_chunks] = run;
            n_chunks++;
        } else {
            for (uint32_t off = 0; off < cnt; off += MAX_CSR_CHUNK) {
                s.h_csr_toks[n_chunks] = tok | 0x80000000u;
                s.h_csr_off[n_chunks] = run + off;
                n_chunks++;
            }
        }
        run += cnt;
        s.h_csr_cnt[tok] = 0u;
    }
    s.h_csr_off[n_chunks] = run;
    for (uint32_t i = 0; i < BS; i++) {
        uint32_t tok = (uint32_t)s.h_in[i];
        s.h_csr_pos[s.h_csr_wpos[tok]++] = i;
    }
}

static void vk_train_zero_and_quant_grads(VkTrainState& s, float qat_alpha) {
    VkTrCtx& ctx = s.ctx;
    ctx.zero(&s.p_emb.g, s.p_emb.g_n, false);
    ctx.zero(&s.p_rms_f.g, s.p_rms_f.g_n, false);
    if (s.use_attnres) ctx.zero(&s.p_ar_final.g, s.p_ar_final.n, false);
    if (!s.tied) ctx.zero(&s.p_lm.g, s.p_lm.g_n, false);
    if (s.use_mtp) {
        ctx.zero(&s.p_mtp_rms_h.g, s.p_mtp_rms_h.n, false);
        ctx.zero(&s.p_mtp_rms_e.g, s.p_mtp_rms_e.n, false);
        ctx.zero(&s.p_mtp_rms_o.g, s.p_mtp_rms_o.n, false);
        ctx.zero(&s.p_mtp_wh.g, s.p_mtp_wh.n, false);
        ctx.zero(&s.p_mtp_we.g, s.p_mtp_we.n, false);
        ctx.cast_f16(&s.p_mtp_wh.w, &s.p_mtp_wh.w16, s.d, s.d, s.d, s.d, false);
        ctx.cast_f16(&s.p_mtp_we.w, &s.p_mtp_we.w16, s.d, s.d, s.d, s.d, false);
    }
    ctx.cast_f16(&s.lm_ptr->w, &s.lm_ptr->w16, s.V, s.d, s.V_pad, s.d, false);
    for (uint32_t l = 0; l < s.L; l++) {
        VkLayer& ly = s.layers[l];
        ctx.zero(&ly.rms_att.g, ly.rms_att.n, false);
        ctx.zero(&ly.rms_ffn.g, ly.rms_ffn.n, false);
        if (s.use_attnres) {
            ctx.zero(&ly.ar_att.g, ly.ar_att.n, false);
            ctx.zero(&ly.ar_ffn.g, ly.ar_ffn.n, false);
        }
        ctx.zero(&ly.wq.g, ly.wq.n, false); ctx.zero(&ly.wk.g, ly.wk.n, false);
        ctx.zero(&ly.wv.g, ly.wv.n, false); ctx.zero(&ly.wo.g, ly.wo.n, false);
        ctx.ste_f16(&ly.wq.w, &ly.wq.w16, s.qdim, s.d, s.qdim, s.d, qat_alpha, false);
        ctx.ste_f16(&ly.wk.w, &ly.wk.w16, s.kvdim, s.d, s.kvdim, s.d, qat_alpha, false);
        ctx.ste_f16(&ly.wv.w, &ly.wv.w16, s.kvdim, s.d, s.kvdim, s.d, qat_alpha, false);
        ctx.ste_f16(&ly.wo.w, &ly.wo.w16, s.d, s.qdim, s.d, s.qdim, qat_alpha, false);
        if (!ly.is_moe || s.d_ff_s > 0u) {
            uint32_t l_dff = ly.is_moe ? s.d_ff_s : s.dff;
            ctx.zero(&ly.w1.g, ly.w1.n, false); ctx.zero(&ly.w3.g, ly.w3.n, false); ctx.zero(&ly.w2.g, ly.w2.n, false);
            ctx.ste_f16(&ly.w1.w, &ly.w1.w16, l_dff, s.d, l_dff, s.d, qat_alpha, false);
            ctx.ste_f16(&ly.w3.w, &ly.w3.w16, l_dff, s.d, l_dff, s.d, qat_alpha, false);
            ctx.ste_f16(&ly.w2.w, &ly.w2.w16, s.d, l_dff, s.d, l_dff, qat_alpha, false);
        }
        if (ly.is_moe) {
            ctx.zero(&ly.w_gate.g, ly.w_gate.n, false);
            ctx.zero(&ly.true_counts, s.E, false);
            if (s.persist_exp_w16) {
                ctx.ste_f16(&ly.ew1_all.w, &ly.ew1_all.w16, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.d, qat_alpha, false);
                ctx.ste_f16(&ly.ew3_all.w, &ly.ew3_all.w16, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.d, qat_alpha, false);
                ctx.ste_f16(&ly.ew2_all.w, &ly.ew2_all.w16, s.E * s.d, s.d_ff_e, s.E * s.d, s.d_ff_e, qat_alpha, false);
            }
        }
    }
    ctx.bar();
}

static void vk_train_gnorm_record(VkTrainState& s) {
    VkTrCtx& ctx = s.ctx;
    uint32_t part_off = 0u;
    part_off += ctx.gnorm_part(&s.p_emb.g, &s.gnorm_part_buf, s.p_emb.n, part_off, false);
    part_off += ctx.gnorm_part(&s.p_rms_f.g, &s.gnorm_part_buf, s.p_rms_f.n, part_off, false);
    if (s.use_attnres) part_off += ctx.gnorm_part(&s.p_ar_final.g, &s.gnorm_part_buf, s.p_ar_final.n, part_off, false);
    if (!s.tied) part_off += ctx.gnorm_part(&s.p_lm.g, &s.gnorm_part_buf, s.p_lm.n, part_off, false);
    if (s.use_mtp) {
        part_off += ctx.gnorm_part(&s.p_mtp_rms_h.g, &s.gnorm_part_buf, s.p_mtp_rms_h.n, part_off, false);
        part_off += ctx.gnorm_part(&s.p_mtp_rms_e.g, &s.gnorm_part_buf, s.p_mtp_rms_e.n, part_off, false);
        part_off += ctx.gnorm_part(&s.p_mtp_rms_o.g, &s.gnorm_part_buf, s.p_mtp_rms_o.n, part_off, false);
        part_off += ctx.gnorm_part(&s.p_mtp_wh.g, &s.gnorm_part_buf, s.p_mtp_wh.n, part_off, false);
        part_off += ctx.gnorm_part(&s.p_mtp_we.g, &s.gnorm_part_buf, s.p_mtp_we.n, part_off, false);
    }
    for (uint32_t l = 0; l < s.L; l++) {
        VkLayer& ly = s.layers[l];
        part_off += ctx.gnorm_part(&ly.rms_att.g, &s.gnorm_part_buf, ly.rms_att.n, part_off, false);
        part_off += ctx.gnorm_part(&ly.rms_ffn.g, &s.gnorm_part_buf, ly.rms_ffn.n, part_off, false);
        if (s.use_attnres) {
            part_off += ctx.gnorm_part(&ly.ar_att.g, &s.gnorm_part_buf, ly.ar_att.n, part_off, false);
            part_off += ctx.gnorm_part(&ly.ar_ffn.g, &s.gnorm_part_buf, ly.ar_ffn.n, part_off, false);
        }
        part_off += ctx.gnorm_part(&ly.wq.g, &s.gnorm_part_buf, ly.wq.n, part_off, false);
        part_off += ctx.gnorm_part(&ly.wk.g, &s.gnorm_part_buf, ly.wk.n, part_off, false);
        part_off += ctx.gnorm_part(&ly.wv.g, &s.gnorm_part_buf, ly.wv.n, part_off, false);
        part_off += ctx.gnorm_part(&ly.wo.g, &s.gnorm_part_buf, ly.wo.n, part_off, false);
        if (!ly.is_moe || s.d_ff_s > 0u) {
            part_off += ctx.gnorm_part(&ly.w1.g, &s.gnorm_part_buf, ly.w1.n, part_off, false);
            part_off += ctx.gnorm_part(&ly.w3.g, &s.gnorm_part_buf, ly.w3.n, part_off, false);
            part_off += ctx.gnorm_part(&ly.w2.g, &s.gnorm_part_buf, ly.w2.n, part_off, false);
        }
        if (ly.is_moe) {
            part_off += ctx.gnorm_part(&ly.w_gate.g, &s.gnorm_part_buf, ly.w_gate.n, part_off, false);
            part_off += ctx.gnorm_part(&ly.ew1_all.g, &s.gnorm_part_buf, ly.ew1_all.n, part_off, false);
            part_off += ctx.gnorm_part(&ly.ew3_all.g, &s.gnorm_part_buf, ly.ew3_all.n, part_off, false);
            part_off += ctx.gnorm_part(&ly.ew2_all.g, &s.gnorm_part_buf, ly.ew2_all.n, part_off, false);
        }
    }
    ctx.bar();
    ctx.reduce_sum(&s.gnorm_part_buf, &s.gnorm_sq, part_off, 0u, 0u, 0u, 1u, true);
    ctx.bar_c2t();
    ctx.copy_buf(&s.gnorm_sq, &ctx.stage_rb, 4ULL, 0, (VkDeviceSize)s.ga * s.BS * 4ULL);
    if (s.use_moe && s.n_moe_layers > 0u) {
        for (uint32_t l = 0; l < s.L; l++) {
            if (!s.layers[l].is_moe) continue;
            ctx.copy_buf(&s.layers[l].true_counts, &ctx.stage_rb, (VkDeviceSize)s.E * 4ULL, 0,
                         s.moe_cnt_rb_off + (VkDeviceSize)s.moe_layer_idx[l] * s.E * 4ULL);
        }
    }
}

extern "C" SilModel* vk_wmma_train_model(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                                         const SilTrainOpts* opts, const char* spv_dir) {
    VkTrainState s;
    s.cfg = cfg; s.tokens = tokens; s.n_tokens = n_tokens; s.opts = opts;
    if (!vk_train_parse_and_init_weights(s, spv_dir)) return nullptr;
    vk_train_alloc_buffers(s);
    if (s.ctx.alloc_failed) {
        fprintf(stderr, "[VK-TRAIN] FATAL: GPU allocation failed (allocated %.1f MB). Reduce --batch or --seq-len.\n",
                (double)s.ctx.alloc_bytes / (1024.0 * 1024.0));
        vk_train_state_release(s);
        return nullptr;
    }
    vk_train_build_ckpt_list(s);
    if (!vk_train_resume_ckpt(s)) { vk_train_state_release(s); return nullptr; }
    if (!vk_train_crema_precompute(s)) { vk_train_state_release(s); return nullptr; }

    VkTrCtx& ctx = s.ctx;
    double t_start = sil_now_sec();
    const VkDeviceSize off_ref    = (VkDeviceSize)(5u * s.BS + 520u) * 4ULL;
    const VkDeviceSize off_mtpi   = (VkDeviceSize)(6u * s.BS + 520u) * 4ULL;
    const VkDeviceSize off_tgt2   = (VkDeviceSize)(7u * s.BS + 520u) * 4ULL;
    const VkDeviceSize off_scales = (VkDeviceSize)(8u * s.BS + 520u) * 4ULL;
    const VkDeviceSize off_doc    = (VkDeviceSize)(9u * s.BS + 524u) * 4ULL;

    for (int step = s.start_step + 1; step <= opts->steps; step++) {
        float qat_alpha = 0.0f;
        if (opts->qat_t158 && step > opts->qat_after) {
            qat_alpha = (opts->qat_warmup > 0 && step <= opts->qat_after + opts->qat_warmup)
                        ? ((float)(step - opts->qat_after) / (float)opts->qat_warmup) : 1.0f;
        }
        s.cur_qat_alpha = qat_alpha;
        const bool rho_active = (s.use_rho && step > opts->rho_after);
        const float mtp_w_eff = s.use_mtp
            ? ((opts->mtp_warmup > 0 && step <= opts->mtp_warmup)
               ? (s.mtp_weight * (float)step / (float)opts->mtp_warmup) : s.mtp_weight)
            : 0.0f;
        double step_loss = 0.0, step_mtp_loss = 0.0, orpo_step_loss = 0.0, crema_step_kl = 0.0;
        float sq_sum = 0.0f;
        uint64_t total_valid_toks = 0, total_orpo_pairs = 0, total_grpo_segs = 0;

        for (int g = 0; g < s.ga; g++) {
            uint32_t valid_cnt = 0u, valid_t2 = 0u, n_chunks = 0u;
            vk_train_prepare_microbatch(s, valid_cnt, valid_t2, n_chunks, total_grpo_segs);
            int slot = g & 1;
            ctx.select_slot(slot);
            ctx.wait_slot(slot);
            uint8_t* up_b = (uint8_t*)ctx.stage_up_ring_ptr[slot];
            memcpy(up_b, s.h_in, (size_t)s.BS * 4u);
            memcpy(up_b + (size_t)s.BS * 4u, s.h_tgt, (size_t)s.BS * 4u);
            memcpy(up_b + (size_t)(2u * s.BS) * 4u, s.h_csr_toks, (size_t)n_chunks * 4u);
            memcpy(up_b + (size_t)(3u * s.BS + 256u) * 4u, s.h_csr_off, (size_t)(n_chunks + 1u) * 4u);
            memcpy(up_b + (size_t)(4u * s.BS + 516u) * 4u, s.h_csr_pos, (size_t)s.BS * 4u);
            if (s.use_rho_ref) memcpy(up_b + off_ref, s.h_ref_loss, (size_t)s.BS * 4u);
            if (s.grpo_ok) memcpy(up_b + off_scales, s.h_seq_scales.data(), (size_t)s.BS * 4u);
            if (s.use_doc_mask) memcpy(up_b + off_doc, s.h_doc_id, (size_t)s.BS * 4u);
            if (s.use_mtp) { memcpy(up_b + off_mtpi, s.h_mtp_in, (size_t)s.BS * 4u); memcpy(up_b + off_tgt2, s.h_tgt2, (size_t)s.BS * 4u); }

            bool do_prof = (opts->profile_gpu != 0 && step == 2 && g == 0);
            if (do_prof) { ctx.wait_all_slots(); ctx.prof_active = true; memset(ctx.prof_ms, 0, sizeof(ctx.prof_ms)); }
            else ctx.prof_active = false;
            ctx.begin();
            if (ctx.prof_active) ctx.prof_begin_cb();
            ctx.cur_wmma_bkt = 2;
            if (g == 0) vk_train_zero_and_quant_grads(s, qat_alpha);

            ctx.copy_buf(&ctx.stage_up_ring[slot], &s.ids_in, (VkDeviceSize)s.BS * 4ULL, 0, 0);
            ctx.copy_buf(&ctx.stage_up_ring[slot], &s.ids_tgt, (VkDeviceSize)s.BS * 4ULL, (VkDeviceSize)s.BS * 4ULL, 0);
            ctx.copy_buf(&ctx.stage_up_ring[slot], &s.emb_toks, (VkDeviceSize)n_chunks * 4ULL, (VkDeviceSize)(2u * s.BS) * 4ULL, 0);
            ctx.copy_buf(&ctx.stage_up_ring[slot], &s.emb_off, (VkDeviceSize)(n_chunks + 1u) * 4ULL, (VkDeviceSize)(3u * s.BS + 256u) * 4ULL, 0);
            ctx.copy_buf(&ctx.stage_up_ring[slot], &s.emb_pos, (VkDeviceSize)s.BS * 4ULL, (VkDeviceSize)(4u * s.BS + 516u) * 4ULL, 0);
            if (s.use_rho_ref) ctx.copy_buf(&ctx.stage_up_ring[slot], &s.d_ref_losses, (VkDeviceSize)s.BS * 4ULL, off_ref, 0);
            if (s.grpo_ok) ctx.copy_buf(&ctx.stage_up_ring[slot], &s.d_seq_scales_ring[slot], (VkDeviceSize)s.BS * 4ULL, off_scales, 0);
            if (s.use_doc_mask) ctx.copy_buf(&ctx.stage_up_ring[slot], &s.d_doc_id, (VkDeviceSize)s.BS * 4ULL, off_doc, 0);
            if (s.use_mtp) {
                ctx.copy_buf(&ctx.stage_up_ring[slot], &s.ids_mtp_in, (VkDeviceSize)s.BS * 4ULL, off_mtpi, 0);
                ctx.copy_buf(&ctx.stage_up_ring[slot], &s.ids_tgt2, (VkDeviceSize)s.BS * 4ULL, off_tgt2, 0);
            }
            ctx.bar_t2c();
            s.mb_valid[(size_t)g] = valid_cnt;
            s.mb_valid_t2[(size_t)g] = valid_t2;
            total_valid_toks += (uint64_t)valid_cnt;

            vk_train_run_fwd_graph(s, valid_cnt, true, s.use_doc_mask);
            vk_train_loss_and_head_bwd(s, g, valid_cnt, valid_t2, rho_active, mtp_w_eff,
                                       orpo_step_loss, crema_step_kl, total_orpo_pairs);
            vk_train_run_layers_bwd(s, g, qat_alpha, n_chunks);
            ctx.bar_c2t();
            ctx.copy_buf(&s.losses, &ctx.stage_rb, (VkDeviceSize)s.BS * 4ULL, 0, (VkDeviceSize)g * s.BS * 4ULL);
            if (g == s.ga - 1) vk_train_gnorm_record(s);
            else ctx.bar();
            if (do_prof) { ctx.end_and_wait(); ctx.prof_harvest(); }
            else ctx.submit_async();
        }
        ctx.wait_all_slots();
        ctx.select_slot(0);
        uint64_t rho_kept_toks = 0;
        float moe_min_pct = 0.0f, moe_max_pct = 0.0f;
        void* rp = nullptr;
        if (ctx.vkMapMemory(ctx.dev, ctx.stage_rb.mem, 0, s.rb_total_bytes, 0, &rp) == VK_SUCCESS) {
            const float* lf = (const float*)rp;
            for (int gg = 0; gg < s.ga; gg++) {
                double ml = 0.0;
                const float* row = lf + (size_t)gg * s.BS;
                for (uint32_t i = 0; i < s.BS; i++) ml += row[i];
                step_loss += (s.mb_valid[(size_t)gg] > 0u) ? (ml / (double)s.mb_valid[(size_t)gg]) : 0.0;
            }
            memcpy(&sq_sum, (const uint8_t*)rp + (size_t)s.ga * s.BS * 4u, 4u);
            if (rho_active) {
                const float* rs = lf + (size_t)s.ga * s.BS + 4u;
                for (int gg = 0; gg < s.ga; gg++) if (rs[gg * 2] > 0.0f) rho_kept_toks += (uint64_t)(rs[gg * 2] + 0.5f);
            }
            if (s.use_mtp) {
                const float* ms = lf + (size_t)s.ga * s.BS + 4u + (size_t)s.ga * 2u;
                for (int gg = 0; gg < s.ga; gg++) {
                    step_mtp_loss += (s.mb_valid_t2[(size_t)gg] > 0u) ? ((double)ms[gg] / (double)s.mb_valid_t2[(size_t)gg]) : 0.0;
                }
            }
            if (s.use_moe && s.n_moe_layers > 0u) {
                memcpy(s.h_moe_counts.data(), (const uint8_t*)rp + s.moe_cnt_rb_off, (size_t)s.n_moe_layers * s.E * 4u);
            }
            ctx.vkUnmapMemory(ctx.dev, ctx.stage_rb.mem);
        }
        bool update_moe_bias = (s.use_moe && s.n_moe_layers > 0u && s.moe_bias_lr > 0.0f && opts->lr_sched != 2 && opts->lr_sched != 4);
        if (s.use_moe && s.n_moe_layers > 0u) {
            double total_assign = (double)s.BS * (double)s.K_moe * (double)s.ga;
            double avg_load = total_assign / (double)s.E;
            moe_min_pct = 100.0f; moe_max_pct = 0.0f;
            for (uint32_t ml = 0; ml < s.n_moe_layers; ml++) {
                for (uint32_t e = 0; e < s.E; e++) {
                    double cnt = (double)s.h_moe_counts[(size_t)ml * s.E + e];
                    float pct = (total_assign > 0.0) ? (float)(100.0 * cnt / total_assign) : 0.0f;
                    if (pct < moe_min_pct) moe_min_pct = pct;
                    if (pct > moe_max_pct) moe_max_pct = pct;
                    if (update_moe_bias) {
                        if (avg_load > cnt) s.h_b_gate[(size_t)ml * s.E + e] += s.moe_bias_lr;
                        else if (avg_load < cnt) s.h_b_gate[(size_t)ml * s.E + e] -= s.moe_bias_lr;
                    }
                }
            }
        }
        if (rho_active && rho_kept_toks > 0u) total_valid_toks = rho_kept_toks;
        float last_loss = s.orpo_ok ? (float)(orpo_step_loss / (double)s.ga) : (float)(step_loss / (double)s.ga);
        float last_mtp_loss = s.use_mtp ? (float)(step_mtp_loss / (double)s.ga) : 0.0f;
        float inv_tok = s.orpo_ok
            ? (1.0f / (float)(s.orpo_amp * (double)(total_orpo_pairs > 0u ? total_orpo_pairs : 1u)))
            : (s.grpo_ok
               ? (1.0f / (float)(s.grpo_amp * (double)(total_grpo_segs > 0u ? total_grpo_segs : 1u)))
               : ((total_valid_toks > 0u) ? (1.0f / (float)total_valid_toks) : 1.0f));
        float norm = sqrtf(sq_sum) * inv_tok;
        float clip = (opts->grad_clip > 0.0f) ? opts->grad_clip : 1.0f;
        float gscale = ((norm > clip) ? (clip / (norm + 1e-6f)) : 1.0f) * inv_tok;
        float lr = vk_train_compute_lr(s, step);
        float bc1 = 1.0f - powf(0.9f, (float)step);
        float bc2 = 1.0f - powf(0.95f, (float)step);

        vk_train_optimizer_step(s, step, lr, bc1, bc2, gscale, update_moe_bias);

        int log_every = (opts->steps >= 1000) ? 50 : 10;
        if (step == s.start_step + 1 || step == opts->steps || (step % log_every == 0)) {
            double dt = sil_now_sec() - t_start;
            double tok_s = ((double)(step - s.start_step) * s.BS * s.ga) / (dt > 1e-6 ? dt : 1e-6);
            float last_crema_kl = s.crema_ok ? (float)(crema_step_kl / (double)s.ga) : 0.0f;
            if (s.use_mtp && s.use_moe)
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | mtp=%.4f | moe_load=%.1f..%.1f%% | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, last_mtp_loss, moe_min_pct, moe_max_pct, lr, tok_s, qat_alpha);
            else if (s.crema_ok && s.use_moe)
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | kl=%.4f | moe_load=%.1f..%.1f%% | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, last_crema_kl, moe_min_pct, moe_max_pct, lr, tok_s, qat_alpha);
            else if (s.crema_ok)
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | kl=%.4f | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, last_crema_kl, lr, tok_s, qat_alpha);
            else if (s.use_moe)
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | moe_load=%.1f..%.1f%% | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, moe_min_pct, moe_max_pct, lr, tok_s, qat_alpha);
            else if (s.use_mtp)
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | mtp=%.4f | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, last_mtp_loss, lr, tok_s, qat_alpha);
            else
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, lr, tok_s, qat_alpha);
            fflush(stdout);
        }
        if (s.eval_toks && opts->eval_every > 0 && ((step % opts->eval_every == 0) || step == opts->steps)) {
            vk_train_run_eval(s, step, qat_alpha);
        }
        if (opts->ckpt_every > 0 && opts->out_prefix && ((step % opts->ckpt_every == 0) || step == opts->steps)) {
            vk_train_save_ckpt_async(s, step, t_start);
        }
    }

    if (s.ckpt_thread) { WaitForSingleObject(s.ckpt_thread, INFINITE); CloseHandle(s.ckpt_thread); s.ckpt_thread = nullptr; }
    SilModel* out = export_vk_fp32_model(ctx, cfg, s.use_moe ? &s.moe_cfg : nullptr, s.tied,
                                         s.p_emb, s.p_rms_f, s.p_ar_final, s.p_lm, s.layers);
    vk_train_state_release(s);
    return out;
}

#endif
