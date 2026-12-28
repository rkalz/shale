#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

bool vk_train_crema_precompute(VkTrainState& s) {
    if (!s.crema_ok) return true;
    VkTrCtx& ctx = s.ctx;
    const SilConfig* cfg = s.cfg;
    const SilTrainOpts* opts = s.opts;
    bool swapped_ref = false;
    if (opts->crema_ref_path && opts->crema_ref_path[0] &&
        (!opts->init_path || strcmp(opts->crema_ref_path, opts->init_path) != 0)) {
        if (!opts->init_path || !opts->init_path[0]) {
            fprintf(stderr, "[VK-TRAIN] --crema-ref requires --init-from so trainer weights can be restored\n");
            return false;
        }
        SilModel* ref_m = sil_model_load(opts->crema_ref_path);
        if (!ref_m || ref_m->cfg.quant_type != SIL_QUANT_FP32 ||
            ref_m->cfg.vocab_size != cfg->vocab_size || ref_m->cfg.d_model != cfg->d_model ||
            ref_m->cfg.n_layers != cfg->n_layers || ref_m->cfg.n_heads != cfg->n_heads ||
            ref_m->cfg.n_kv_heads != cfg->n_kv_heads || ref_m->cfg.head_dim != cfg->head_dim ||
            ref_m->cfg.d_ff != cfg->d_ff ||
            (s.use_moe && ((ref_m->cfg.arch_flags & SIL_FLAG_MOE) == 0u ||
                           memcmp(&ref_m->moe, &s.moe_cfg, sizeof(SilMoeConfig)) != 0))) {
            fprintf(stderr, "[VK-TRAIN] --crema-ref mismatch or failed to load: %s\n", opts->crema_ref_path);
            if (ref_m) sil_model_free(ref_m);
            return false;
        }
        vk_train_upload_fp32_weights(s, ref_m);
        sil_model_free(ref_m);
        swapped_ref = true;
    }

    float ref_qat_a = (opts->qat_t158 && opts->qat_after == 0 && opts->qat_warmup == 0) ? 1.0f : 0.0f;
    ctx.begin();
    ctx.cast_f16(&s.lm_ptr->w, &s.lm_ptr->w16, s.V, s.d, s.V_pad, s.d, false);
    for (uint32_t l = 0; l < s.L; l++) {
        VkLayer& ly = s.layers[l];
        ctx.ste_f16(&ly.wq.w, &ly.wq.w16, s.qdim, s.d, s.qdim, s.d, ref_qat_a, false);
        ctx.ste_f16(&ly.wk.w, &ly.wk.w16, s.kvdim, s.d, s.kvdim, s.d, ref_qat_a, false);
        ctx.ste_f16(&ly.wv.w, &ly.wv.w16, s.kvdim, s.d, s.kvdim, s.d, ref_qat_a, false);
        ctx.ste_f16(&ly.wo.w, &ly.wo.w16, s.d, s.qdim, s.d, s.qdim, ref_qat_a, false);
        if (!ly.is_moe || s.d_ff_s > 0u) {
            uint32_t l_dff = ly.is_moe ? s.d_ff_s : s.dff;
            ctx.ste_f16(&ly.w1.w, &ly.w1.w16, l_dff, s.d, l_dff, s.d, ref_qat_a, false);
            ctx.ste_f16(&ly.w3.w, &ly.w3.w16, l_dff, s.d, l_dff, s.d, ref_qat_a, false);
            ctx.ste_f16(&ly.w2.w, &ly.w2.w16, s.d, l_dff, s.d, l_dff, ref_qat_a, false);
        }
        if (ly.is_moe && s.persist_exp_w16) {
            ctx.ste_f16(&ly.ew1_all.w, &ly.ew1_all.w16, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.d, ref_qat_a, false);
            ctx.ste_f16(&ly.ew3_all.w, &ly.ew3_all.w16, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.d, ref_qat_a, false);
            ctx.ste_f16(&ly.ew2_all.w, &ly.ew2_all.w16, s.E * s.d, s.d_ff_e, s.E * s.d, s.d_ff_e, ref_qat_a, false);
        }
    }
    ctx.bar();
    ctx.end_and_wait();

    s.grpo_ref_nll.assign(opts->grpo_n_seqs * (size_t)s.S, 0.0f);
    const VkDeviceSize off_doc_pre = (VkDeviceSize)(9u * s.BS + 524u) * 4ULL;
    for (size_t si0 = 0; si0 < opts->grpo_n_seqs; si0 += (size_t)s.B) {
        uint32_t vcnt = 0u;
        for (uint32_t b = 0; b < s.B; b++) {
            size_t si = (si0 + (size_t)b < opts->grpo_n_seqs) ? (si0 + (size_t)b) : (opts->grpo_n_seqs - 1u);
            const int32_t* gi_row = opts->grpo_in + si * (size_t)s.S;
            const int32_t* gt_row = opts->grpo_tgt + si * (size_t)s.S;
            for (uint32_t k = 0; k < s.S; k++) {
                int32_t ti = gi_row[k], tt = gt_row[k];
                s.h_in[b * s.S + k] = (ti >= 0 && (uint32_t)ti < s.V) ? ti : 0;
                if (tt >= 0 && (uint32_t)tt < s.V) { s.h_tgt[b * s.S + k] = tt; vcnt++; }
                else s.h_tgt[b * s.S + k] = -1;
            }
            if (s.use_doc_mask) {
                uint32_t doc = 0u;
                for (uint32_t k = 0; k < s.S; k++) {
                    s.h_doc_id[b * s.S + k] = doc;
                    if (s.h_in[b * s.S + k] == opts->eot_id) doc++;
                }
            }
        }
        uint8_t* up_b = (uint8_t*)ctx.stage_up_ring_ptr[0];
        memcpy(up_b, s.h_in, (size_t)s.BS * 4u);
        memcpy(up_b + (size_t)s.BS * 4u, s.h_tgt, (size_t)s.BS * 4u);
        if (s.use_doc_mask) memcpy(up_b + off_doc_pre, s.h_doc_id, (size_t)s.BS * 4u);
        ctx.select_slot(0);
        ctx.begin();
        ctx.copy_buf(&ctx.stage_up_ring[0], &s.ids_in, (VkDeviceSize)s.BS * 4ULL, 0, 0);
        ctx.copy_buf(&ctx.stage_up_ring[0], &s.ids_tgt, (VkDeviceSize)s.BS * 4ULL, (VkDeviceSize)s.BS * 4ULL, 0);
        if (s.use_doc_mask) ctx.copy_buf(&ctx.stage_up_ring[0], &s.d_doc_id, (VkDeviceSize)s.BS * 4ULL, off_doc_pre, 0);
        ctx.bar_t2c();
        vk_train_run_fwd_graph(s, vcnt, false, s.use_doc_mask);
        ctx.bar_c2t();
        ctx.copy_buf(&s.losses, &ctx.stage_rb, (VkDeviceSize)s.BS * 4ULL, 0, 0);
        ctx.end_and_wait();
        void* rp = nullptr;
        if (ctx.vkMapMemory(ctx.dev, ctx.stage_rb.mem, 0, (VkDeviceSize)s.BS * 4ULL, 0, &rp) == VK_SUCCESS) {
            const float* lf = (const float*)rp;
            for (uint32_t b = 0; b < s.B; b++) {
                size_t si = si0 + (size_t)b;
                if (si < opts->grpo_n_seqs) {
                    memcpy(&s.grpo_ref_nll[si * (size_t)s.S], lf + (size_t)b * s.S, (size_t)s.S * 4u);
                }
            }
            ctx.vkUnmapMemory(ctx.dev, ctx.stage_rb.mem);
        }
    }
    if (swapped_ref) {
        SilModel* cur_m = sil_model_load(opts->init_path);
        if (!cur_m) {
            fprintf(stderr, "[VK-TRAIN] Failed to restore trainer weights from %s\n", opts->init_path);
            return false;
        }
        vk_train_upload_fp32_weights(s, cur_m);
        sil_model_free(cur_m);
    }
    printf("[VK-TRAIN] CREMA ref NLL precomputed on %zu seqs (beta=%.4g, center=%d, kl_clip=%.1f)\n",
           opts->grpo_n_seqs, s.crema_beta, s.crema_center, s.crema_kl_clip);
    fflush(stdout);
    return true;
}

void vk_train_loss_and_head_bwd(VkTrainState& s, int g, uint32_t valid_cnt, uint32_t valid_t2,
                               bool rho_active, float mtp_w_eff,
                               double& orpo_step_loss, double& crema_step_kl,
                               uint64_t& total_orpo_pairs) {
    VkTrCtx& ctx = s.ctx;
    const uint32_t B = s.B, S = s.S, BS = s.BS, d = s.d, V = s.V, V_pad = s.V_pad, ce_chunk = s.ce_chunk;
    const int ga = s.ga;
    int slot = g & 1;

    if (s.orpo_ok) {
        for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
            VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
            VkTBuf tgt_sl = s.ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            VkTBuf los_sl = s.losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            ctx.dispatch_wmma(1u, &h_sl, &s.lm_ptr->w16, &s.logits, ce_chunk, V_pad, d, 0u);
            uint32_t p[16] = { ce_chunk, V, V_pad, 0u, 0u, s.use_softcap };
            const VkTBuf* b[8] = { &s.logits, &tgt_sl, &ctx.f16_A, &los_sl };
            ctx.dispatch_op(ctx.p_ce, p, b, ce_chunk);
        }
        ctx.bar_c2t();
        ctx.copy_buf(&s.losses, &ctx.stage_rb, (VkDeviceSize)BS * 4ULL, 0, (VkDeviceSize)g * BS * 4ULL);
        ctx.end_and_wait();
        double mb_orpo = 0.0;
        uint32_t mb_pairs = 0u, n_pairs = B / 2u;
        std::fill(s.h_seq_scales.begin(), s.h_seq_scales.end(), 0.0f);
        void* rp = nullptr;
        if (ctx.vkMapMemory(ctx.dev, ctx.stage_rb.mem, (VkDeviceSize)g * BS * 4ULL, (VkDeviceSize)BS * 4ULL, 0, &rp) == VK_SUCCESS) {
            const float* lf = (const float*)rp;
            for (uint32_t p = 0; p < n_pairs; p++) {
                uint32_t rw = 2u * p, rl = 2u * p + 1u, max_d = 0u;
                std::fill(s.orpo_sw.begin(), s.orpo_sw.end(), 0.0);
                std::fill(s.orpo_sl.begin(), s.orpo_sl.end(), 0.0);
                std::fill(s.orpo_cw.begin(), s.orpo_cw.end(), 0u);
                std::fill(s.orpo_cl.begin(), s.orpo_cl.end(), 0u);
                std::fill(s.orpo_scw.begin(), s.orpo_scw.end(), 0.0f);
                std::fill(s.orpo_scl.begin(), s.orpo_scl.end(), 0.0f);
                for (uint32_t k = 0; k < S; k++) {
                    if (s.h_tgt[rw * S + k] >= 0) {
                        uint32_t dw = s.use_doc_mask ? s.h_doc_id[rw * S + k] : 0u;
                        if (dw < S) { s.orpo_sw[dw] += lf[rw * S + k]; s.orpo_cw[dw]++; if (dw > max_d) max_d = dw; }
                    }
                    if (s.h_tgt[rl * S + k] >= 0) {
                        uint32_t dl = s.use_doc_mask ? s.h_doc_id[rl * S + k] : 0u;
                        if (dl < S) { s.orpo_sl[dl] += lf[rl * S + k]; s.orpo_cl[dl]++; if (dl > max_d) max_d = dl; }
                    }
                }
                for (uint32_t d_idx = 0; d_idx <= max_d; d_idx++) {
                    uint32_t cw = s.orpo_cw[d_idx], cl = s.orpo_cl[d_idx];
                    if (cw == 0u || cl == 0u) continue;
                    double avg_w = s.orpo_sw[d_idx] / (double)cw, avg_l = s.orpo_sl[d_idx] / (double)cl;
                    double pw = exp(-avg_w), pl = exp(-avg_l);
                    if (pw < 1e-7) pw = 1e-7; else if (pw > 1.0 - 1e-4) pw = 1.0 - 1e-4;
                    if (pl < 1e-7) pl = 1e-7; else if (pl > 1.0 - 1e-4) pl = 1.0 - 1e-4;
                    double delta = log(pw / (1.0 - pw)) - log(pl / (1.0 - pl));
                    double l_or = (delta >= 0.0) ? log1p(exp(-delta)) : (-delta + log1p(exp(delta)));
                    double g_coef = (double)s.orpo_lam / (1.0 + exp(delta));
                    s.orpo_scw[d_idx] = (float)((1.0 + g_coef / (1.0 - pw)) * (s.orpo_amp / (double)cw));
                    s.orpo_scl[d_idx] = (float)((-g_coef / (1.0 - pl)) * (s.orpo_amp / (double)cl));
                    mb_orpo += avg_w + (double)s.orpo_lam * l_or;
                    mb_pairs++; total_orpo_pairs++;
                }
                for (uint32_t k = 0; k < S; k++) {
                    if (s.h_tgt[rw * S + k] >= 0) {
                        uint32_t dw = s.use_doc_mask ? s.h_doc_id[rw * S + k] : 0u;
                        if (dw < S) s.h_seq_scales[rw * S + k] = s.orpo_scw[dw];
                    }
                    if (s.h_tgt[rl * S + k] >= 0) {
                        uint32_t dl = s.use_doc_mask ? s.h_doc_id[rl * S + k] : 0u;
                        if (dl < S) s.h_seq_scales[rl * S + k] = s.orpo_scl[dl];
                    }
                }
            }
            ctx.vkUnmapMemory(ctx.dev, ctx.stage_rb.mem);
        }
        orpo_step_loss += (mb_pairs > 0u) ? (mb_orpo / (double)mb_pairs) : 0.0;
        ctx.upload(&s.d_seq_scales, s.h_seq_scales.data(), (VkDeviceSize)BS * 4ULL);
        ctx.begin();
        for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
            VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
            VkTBuf tgt_sl = s.ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            VkTBuf los_sl = s.losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            VkTBuf din_sl = s.d_in.sub((VkDeviceSize)c0 * d * 4ULL, (VkDeviceSize)ce_chunk * d * 4ULL);
            VkTBuf sc_sl  = s.d_seq_scales.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            ctx.dispatch_wmma(1u, &h_sl, &s.lm_ptr->w16, &s.logits, ce_chunk, V_pad, d, 0u);
            float ce_scale = (valid_cnt > 0u) ? 1.0f : 0.0f;
            uint32_t p_ce[16] = { ce_chunk, V, V_pad, vk_as_u32(ce_scale), 1u, s.use_softcap };
            const VkTBuf* b_ce[8] = { &s.logits, &tgt_sl, &ctx.f16_A, &los_sl };
            ctx.dispatch_op(ctx.p_ce, p_ce, b_ce, ce_chunk);
            uint32_t p_sc[16] = { ce_chunk, S, V_pad, 1u, 0u };
            const VkTBuf* b_sc[8] = { &ctx.f16_A, &sc_sl };
            ctx.dispatch_op(ctx.p_scale_rows_f16, p_sc, b_sc, (ce_chunk * (V_pad >> 1) + 255u) / 256u, 1u, 1u, true);
            ctx.cur_wmma_bkt = 3;
            ctx.dispatch_wmma(2u, &ctx.f16_A, &h_sl, &s.lm_ptr->g, V_pad, d, ce_chunk, 1u, false);
            ctx.cur_wmma_bkt = 4;
            ctx.dispatch_wmma(0u, &ctx.f16_A, &s.lm_ptr->w16, &din_sl, ce_chunk, d, V_pad, 0u, false);
            ctx.bar();
        }
    } else if (s.crema_ok) {
        for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
            VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
            VkTBuf tgt_sl = s.ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            VkTBuf los_sl = s.losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            ctx.dispatch_wmma(1u, &h_sl, &s.lm_ptr->w16, &s.logits, ce_chunk, V_pad, d, 0u);
            uint32_t p_ce[16] = { ce_chunk, V, V_pad, 0u, 0u, s.use_softcap };
            const VkTBuf* b_ce[8] = { &s.logits, &tgt_sl, &ctx.f16_A, &los_sl };
            ctx.dispatch_op(ctx.p_ce, p_ce, b_ce, ce_chunk);
        }
        ctx.bar_c2t();
        ctx.copy_buf(&s.losses, &ctx.stage_rb, (VkDeviceSize)BS * 4ULL, 0, (VkDeviceSize)g * BS * 4ULL);
        ctx.end_and_wait();
        double grpo_den = (s.opts->grpo_norm_len > 0) ? (double)s.opts->grpo_norm_len : (double)S;
        void* rp = nullptr;
        if (ctx.vkMapMemory(ctx.dev, ctx.stage_rb.mem, (VkDeviceSize)g * BS * 4ULL, (VkDeviceSize)BS * 4ULL, 0, &rp) == VK_SUCCESS) {
            double mb_kl = 0.0;
            sil_crema_compute_scales(s.h_tgt, s.h_raw_adv.data(), (const float*)rp, s.h_ref_nll.data(), BS,
                                     s.crema_beta, s.crema_kl_clip, s.crema_center,
                                     s.grpo_amp / grpo_den, s.h_seq_scales.data(), &mb_kl, nullptr);
            crema_step_kl += mb_kl;
            ctx.vkUnmapMemory(ctx.dev, ctx.stage_rb.mem);
        }
        ctx.upload(&s.d_seq_scales, s.h_seq_scales.data(), (VkDeviceSize)BS * 4ULL);
        ctx.begin();
        for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
            VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
            VkTBuf tgt_sl = s.ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            VkTBuf los_sl = s.losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            VkTBuf din_sl = s.d_in.sub((VkDeviceSize)c0 * d * 4ULL, (VkDeviceSize)ce_chunk * d * 4ULL);
            VkTBuf sc_sl  = s.d_seq_scales.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            ctx.dispatch_wmma(1u, &h_sl, &s.lm_ptr->w16, &s.logits, ce_chunk, V_pad, d, 0u);
            float ce_scale = (valid_cnt > 0u) ? 1.0f : 0.0f;
            uint32_t p_ce[16] = { ce_chunk, V, V_pad, vk_as_u32(ce_scale), 1u, s.use_softcap };
            const VkTBuf* b_ce[8] = { &s.logits, &tgt_sl, &ctx.f16_A, &los_sl };
            ctx.dispatch_op(ctx.p_ce, p_ce, b_ce, ce_chunk);
            uint32_t p_sc[16] = { ce_chunk, S, V_pad, 1u, 0u };
            const VkTBuf* b_sc[8] = { &ctx.f16_A, &sc_sl };
            ctx.dispatch_op(ctx.p_scale_rows_f16, p_sc, b_sc, (ce_chunk * (V_pad >> 1) + 255u) / 256u, 1u, 1u, true);
            ctx.cur_wmma_bkt = 3;
            ctx.dispatch_wmma(2u, &ctx.f16_A, &h_sl, &s.lm_ptr->g, V_pad, d, ce_chunk, 1u, false);
            ctx.cur_wmma_bkt = 4;
            ctx.dispatch_wmma(0u, &ctx.f16_A, &s.lm_ptr->w16, &din_sl, ce_chunk, d, V_pad, 0u, false);
            ctx.bar();
        }
    } else {
        for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
            VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
            VkTBuf tgt_sl = s.ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            VkTBuf los_sl = s.losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            VkTBuf din_sl = s.d_in.sub((VkDeviceSize)c0 * d * 4ULL, (VkDeviceSize)ce_chunk * d * 4ULL);
            if (ce_chunk < BS) {
                ctx.dispatch_wmma(1u, &h_sl, &s.lm_ptr->w16, &s.logits, ce_chunk, V_pad, d, 0u);
                float ce_scale = (valid_cnt > 0u) ? 1.0f : 0.0f;
                uint32_t p_ce[16] = { ce_chunk, V, V_pad, vk_as_u32(ce_scale), 1u, s.use_softcap };
                const VkTBuf* b_ce[8] = { &s.logits, &tgt_sl, &ctx.f16_A, &los_sl };
                ctx.dispatch_op(ctx.p_ce, p_ce, b_ce, ce_chunk);
            }
            if (rho_active) {
                VkTBuf ref_sl = s.use_rho_ref ? s.d_ref_losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL) : ctx.dummy;
                VkTBuf msk_sl = s.d_tok_mask.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                uint32_t p_rm[16] = { ce_chunk, vk_as_u32(s.opts->rho_keep), vk_as_u32(s.rho_drop_top), s.use_rho_ref ? 1u : 0u, (c0 > 0u) ? 1u : 0u };
                const VkTBuf* b_rm[8] = { &los_sl, s.use_rho_ref ? &ref_sl : &ctx.dummy, &tgt_sl, &msk_sl, &s.d_rho_stats };
                ctx.dispatch_op(ctx.p_rho_mask, p_rm, b_rm, 1u, 1u, 1u, true);
                uint32_t p_sc[16] = { ce_chunk, S, V_pad, 1u, 0u };
                const VkTBuf* b_sc[8] = { &ctx.f16_A, &msk_sl };
                ctx.dispatch_op(ctx.p_scale_rows_f16, p_sc, b_sc, (ce_chunk * (V_pad >> 1) + 255u) / 256u, 1u, 1u, true);
            } else if (s.grpo_ok) {
                VkTBuf sc_sl = s.d_seq_scales_ring[slot].sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                uint32_t p_sc[16] = { ce_chunk, S, V_pad, 1u, 0u };
                const VkTBuf* b_sc[8] = { &ctx.f16_A, &sc_sl };
                ctx.dispatch_op(ctx.p_scale_rows_f16, p_sc, b_sc, (ce_chunk * (V_pad >> 1) + 255u) / 256u, 1u, 1u, true);
            }
            ctx.cur_wmma_bkt = 3;
            ctx.dispatch_wmma(2u, &ctx.f16_A, &h_sl, &s.lm_ptr->g, V_pad, d, ce_chunk, 1u, false);
            ctx.cur_wmma_bkt = 4;
            ctx.dispatch_wmma(0u, &ctx.f16_A, &s.lm_ptr->w16, &din_sl, ce_chunk, d, V_pad, 0u, false);
            ctx.bar();
        }
        if (rho_active) {
            ctx.bar_c2t();
            ctx.copy_buf(&s.d_rho_stats, &ctx.stage_rb, 8ULL, 0,
                         (VkDeviceSize)((uint64_t)ga * BS + 4ULL + (uint64_t)g * 2ULL) * 4ULL);
            ctx.bar_t2c();
        }
    }

    ctx.rms_bwd_dx(&s.d_in, &s.x_f, &s.p_rms_f.w, &s.inv_f, &s.d_tmp, BS, d, 0u, 1u, false, (s.use_attnres || s.use_mtp) ? nullptr : &ctx.f16_A);
    ctx.rms_bwd_dw(&s.d_in, &s.x_f, &s.inv_f, &s.p_rms_f.g, BS, d, false);
    ctx.bar();
    ctx.bar_c2t(); ctx.copy_buf(&s.d_tmp, &s.d_in, (VkDeviceSize)BS * d * 4ULL); ctx.bar_t2c();

    if (s.use_mtp) {
        ctx.rms_fwd(&s.x_f, &s.p_mtp_rms_h.w, &ctx.dummy, &s.mtp_inv_h, BS, d, s.cfg->rms_eps, 1u, &s.mtp_h_f16, false, 2u);
        uint32_t pe[16] = { BS, d };
        const VkTBuf* be[8] = { &s.p_emb.w, &s.ids_mtp_in, &s.mtp_e };
        ctx.dispatch_op(ctx.p_emb_f, pe, be, BS, 1u, 1u, true);
        ctx.rms_fwd(&s.mtp_e, &s.p_mtp_rms_e.w, &ctx.dummy, &s.mtp_inv_e, BS, d, s.cfg->rms_eps, 1u, &s.mtp_e_f16, true, 2u);
        ctx.dispatch_wmma(1u, &s.mtp_h_f16, &s.p_mtp_wh.w16, &s.mtp_u, BS, d, d, 0u, true);
        ctx.dispatch_wmma(1u, &s.mtp_e_f16, &s.p_mtp_we.w16, &s.mtp_u, BS, d, d, 1u, true);
        ctx.rms_fwd(&s.mtp_u, &s.p_mtp_rms_o.w, &ctx.dummy, &s.mtp_inv_o, BS, d, s.cfg->rms_eps, 1u, &ctx.f16_B, true, 2u);

        float mtp_sc = (valid_t2 > 0u) ? (mtp_w_eff * (rho_active ? s.opts->rho_keep : 1.0f)) : 0.0f;
        for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
            VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
            VkTBuf tgt_sl = s.ids_tgt2.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            VkTBuf los_sl = s.mtp_losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
            VkTBuf tmp_sl = s.d_tmp.sub((VkDeviceSize)c0 * d * 4ULL, (VkDeviceSize)ce_chunk * d * 4ULL);
            ctx.dispatch_wmma(1u, &h_sl, &s.lm_ptr->w16, &s.logits, ce_chunk, V_pad, d, 0u, true);
            uint32_t pm[16] = { ce_chunk, V, V_pad, vk_as_u32(mtp_sc), 1u, s.use_softcap };
            const VkTBuf* bm[8] = { &s.logits, &tgt_sl, &ctx.f16_A, &los_sl };
            ctx.dispatch_op(ctx.p_ce, pm, bm, ce_chunk, 1u, 1u, true);
            ctx.cur_wmma_bkt = 3;
            ctx.dispatch_wmma(2u, &ctx.f16_A, &h_sl, &s.lm_ptr->g, V_pad, d, ce_chunk, 1u, false);
            ctx.cur_wmma_bkt = 4;
            ctx.dispatch_wmma(0u, &ctx.f16_A, &s.lm_ptr->w16, &tmp_sl, ce_chunk, d, V_pad, 0u, false);
            ctx.bar();
        }
        ctx.reduce_sum(&s.mtp_losses, &s.mtp_loss_sum, BS, 0u, 0u, 0u, 1u, true);
        ctx.bar_c2t();
        ctx.copy_buf(&s.mtp_loss_sum, &ctx.stage_rb, 4ULL, 0,
                     (VkDeviceSize)((uint64_t)ga * BS + 4ULL + (uint64_t)ga * 2ULL + (uint64_t)g) * 4ULL);
        ctx.bar_t2c();

        ctx.rms_bwd_dx(&s.d_tmp, &s.mtp_u, &s.p_mtp_rms_o.w, &s.mtp_inv_o, &s.mtp_de, BS, d, 0u, 1u, false, &ctx.f16_A);
        ctx.rms_bwd_dw(&s.d_tmp, &s.mtp_u, &s.mtp_inv_o, &s.p_mtp_rms_o.g, BS, d, false);
        ctx.bar();
        ctx.cur_wmma_bkt = 3;
        ctx.dispatch_wmma(2u, &ctx.f16_A, &s.mtp_h_f16, &s.p_mtp_wh.g, d, d, BS, 1u, false);
        ctx.dispatch_wmma(2u, &ctx.f16_A, &s.mtp_e_f16, &s.p_mtp_we.g, d, d, BS, 1u, false);
        ctx.cur_wmma_bkt = 4;
        ctx.dispatch_wmma(0u, &ctx.f16_A, &s.p_mtp_we.w16, &s.d_tmp, BS, d, d, 0u, false);
        ctx.bar();
        ctx.rms_bwd_dx(&s.d_tmp, &s.mtp_e, &s.p_mtp_rms_e.w, &s.mtp_inv_e, &s.mtp_de, BS, d, 0u, 1u, false, nullptr);
        ctx.rms_bwd_dw(&s.d_tmp, &s.mtp_e, &s.mtp_inv_e, &s.p_mtp_rms_e.g, BS, d, false);
        ctx.bar();
        uint32_t pb[16] = { BS, d, 0u };
        const VkTBuf* bb[8] = { &s.mtp_de, &s.ids_mtp_in, &s.p_emb.g };
        ctx.dispatch_op(ctx.p_emb_b, pb, bb, BS, 1u, 1u, false);
        ctx.dispatch_wmma(0u, &ctx.f16_A, &s.p_mtp_wh.w16, &s.d_tmp, BS, d, d, 0u, false);
        ctx.bar();
        ctx.rms_bwd_dx(&s.d_tmp, &s.x_f, &s.p_mtp_rms_h.w, &s.mtp_inv_h, &s.d_in, BS, d, 1u, 1u, false, s.use_attnres ? nullptr : &ctx.f16_A);
        ctx.rms_bwd_dw(&s.d_tmp, &s.x_f, &s.mtp_inv_h, &s.p_mtp_rms_h.g, BS, d, false);
        ctx.bar();
    }
}

void vk_train_run_eval(VkTrainState& s, int step, float qat_alpha) {
    VkTrCtx& ctx = s.ctx;
    int n_eb = (int)((s.eval_n - 1u) / s.BS);
    if (n_eb < 1) n_eb = 1;
    if (n_eb > 16) n_eb = 16;
    double ev_sum = 0.0; uint32_t ev_cnt = 0;
    for (int eb = 0; eb < n_eb; eb++) {
        size_t eoff = ((size_t)eb * (size_t)s.BS) % (s.eval_n - (size_t)s.S - 1u);
        for (uint32_t b = 0; b < s.B; b++) {
            size_t boff = (eoff + (size_t)b * s.S) % (s.eval_n - (size_t)s.S - 1u);
            for (uint32_t k = 0; k < s.S; k++) {
                int32_t ti = s.eval_toks[boff + k], tt = s.eval_toks[boff + k + 1u];
                s.h_in[b * s.S + k] = (ti >= 0 && (uint32_t)ti < s.V) ? ti : 0;
                s.h_tgt[b * s.S + k] = (tt >= 0 && (uint32_t)tt < s.V) ? tt : 0;
            }
        }
        uint8_t* up_b = (uint8_t*)ctx.stage_up_ptr;
        memcpy(up_b, s.h_in, (size_t)s.BS * 4u);
        memcpy(up_b + (size_t)s.BS * 4u, s.h_tgt, (size_t)s.BS * 4u);
        ctx.begin();
        ctx.cast_f16(&s.lm_ptr->w, &s.lm_ptr->w16, s.V, s.d, s.V_pad, s.d, false);
        for (uint32_t l = 0; l < s.L; l++) {
            VkLayer& ly = s.layers[l];
            ctx.ste_f16(&ly.wq.w, &ly.wq.w16, s.qdim, s.d, s.qdim, s.d, qat_alpha, false);
            ctx.ste_f16(&ly.wk.w, &ly.wk.w16, s.kvdim, s.d, s.kvdim, s.d, qat_alpha, false);
            ctx.ste_f16(&ly.wv.w, &ly.wv.w16, s.kvdim, s.d, s.kvdim, s.d, qat_alpha, false);
            ctx.ste_f16(&ly.wo.w, &ly.wo.w16, s.d, s.qdim, s.d, s.qdim, qat_alpha, false);
            if (!ly.is_moe || s.d_ff_s > 0u) {
                uint32_t l_dff = ly.is_moe ? s.d_ff_s : s.dff;
                ctx.ste_f16(&ly.w1.w, &ly.w1.w16, l_dff, s.d, l_dff, s.d, qat_alpha, false);
                ctx.ste_f16(&ly.w3.w, &ly.w3.w16, l_dff, s.d, l_dff, s.d, qat_alpha, false);
                ctx.ste_f16(&ly.w2.w, &ly.w2.w16, s.d, l_dff, s.d, l_dff, qat_alpha, false);
            }
            if (ly.is_moe && s.persist_exp_w16) {
                ctx.ste_f16(&ly.ew1_all.w, &ly.ew1_all.w16, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.d, qat_alpha, false);
                ctx.ste_f16(&ly.ew3_all.w, &ly.ew3_all.w16, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.d, qat_alpha, false);
                ctx.ste_f16(&ly.ew2_all.w, &ly.ew2_all.w16, s.E * s.d, s.d_ff_e, s.E * s.d, s.d_ff_e, qat_alpha, false);
            }
        }
        ctx.bar();
        ctx.copy_buf(&ctx.stage_up_ring[0], &s.ids_in, (VkDeviceSize)s.BS * 4ULL, 0, 0);
        ctx.copy_buf(&ctx.stage_up_ring[0], &s.ids_tgt, (VkDeviceSize)s.BS * 4ULL, (VkDeviceSize)s.BS * 4ULL, 0);
        ctx.bar_t2c();
        vk_train_run_fwd_graph(s, s.BS, false, false);
        ctx.bar_c2t();
        ctx.copy_buf(&s.losses, &ctx.stage_rb, (VkDeviceSize)s.BS * 4ULL, 0, 0);
        ctx.end_and_wait();
        if (ctx.prof_active) ctx.prof_harvest();
        void* rp = nullptr;
        if (ctx.vkMapMemory(ctx.dev, ctx.stage_rb.mem, 0, (VkDeviceSize)s.BS * 4ULL, 0, &rp) == VK_SUCCESS) {
            memcpy(s.h_loss, rp, (size_t)s.BS * 4u);
            ctx.vkUnmapMemory(ctx.dev, ctx.stage_rb.mem);
        }
        for (uint32_t i = 0; i < s.BS; i++) { ev_sum += s.h_loss[i]; ev_cnt++; }
    }
    float val_loss = (ev_cnt > 0u) ? (float)(ev_sum / (double)ev_cnt) : 0.0f;
    if (val_loss < s.best_val_loss) s.best_val_loss = val_loss;
    printf("  [EVAL]     step %4d/%4d | val_loss=%.4f | val_ppl=%.2f (%d batches)\n",
           step, s.opts->steps, val_loss, expf(val_loss), n_eb);
    fflush(stdout);
}

#endif
