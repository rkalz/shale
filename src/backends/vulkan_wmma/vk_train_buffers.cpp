#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

void vk_train_alloc_buffers(VkTrainState& s) {
    VkTrCtx& ctx = s.ctx;
    const uint32_t BS = s.BS, d = s.d, V = s.V, V_pad = s.V_pad;
    const uint32_t qdim = s.qdim, kvdim = s.kvdim, L = s.L;
    const uint32_t E = s.E, d_ff_e = s.d_ff_e, K_moe = s.K_moe, EC = s.EC;
    const uint32_t max_dense_ff = s.max_dense_ff, ce_chunk = s.ce_chunk;
    auto umax64 = [](VkDeviceSize a, VkDeviceSize b) { return a > b ? a : b; };
    auto umin = [](uint32_t a, uint32_t b) { return a < b ? a : b; };
    auto umax = [](uint32_t a, uint32_t b) { return a > b ? a : b; };

    if (s.use_moe && s.n_moe_layers > 0u) {
        if (!s.persist_exp_w16) {
            ctx.alloc_buf(&s.exp_w16_1_all, (VkDeviceSize)E * d_ff_e * d * 2ULL);
            ctx.alloc_buf(&s.exp_w16_3_all, (VkDeviceSize)E * d_ff_e * d * 2ULL);
            ctx.alloc_buf(&s.exp_w16_2_all, (VkDeviceSize)E * d * d_ff_e * 2ULL);
        }
        ctx.alloc_buf(&s.moe_slot_cursor, (VkDeviceSize)E * 4ULL);
        ctx.alloc_buf(&s.moe_dout_f16, (VkDeviceSize)EC * d * 2ULL);
        ctx.alloc_buf(&s.moe_dffn, (VkDeviceSize)EC * d_ff_e * 4ULL);
        ctx.alloc_buf(&s.moe_dg_f16, (VkDeviceSize)EC * d_ff_e * 2ULL);
        ctx.alloc_buf(&s.moe_du_f16, (VkDeviceSize)EC * d_ff_e * 2ULL);
        ctx.alloc_buf(&s.moe_dxn, (VkDeviceSize)EC * d * 4ULL);
        ctx.alloc_buf(&s.moe_drw, (VkDeviceSize)BS * K_moe * 4ULL);
        ctx.alloc_buf(&s.moe_dz, (VkDeviceSize)BS * K_moe * 4ULL);
    }

    s.pe_slots = (s.muon_mode != 0) ? (s.use_moe ? 8u : (L < 24u ? (L ? L : 1u) : 24u)) : 0u;
    {
        VkDeviceSize max_sk = 4ULL * umax64((VkDeviceSize)max_dense_ff * d, (VkDeviceSize)qdim * d) * 4ULL;
        for (int k = 0; k < 3; k++) ctx.alloc_buf(&s.sk_buf[k], max_sk);
    }
    if (s.use_attnres) {
        ctx.alloc_buf(&s.ar_pool, (VkDeviceSize)SIL_ATTNRES_MAX_SRC * BS * d * 2ULL);
        ctx.alloc_buf(&s.d_ar_pool, (VkDeviceSize)SIL_ATTNRES_MAX_SRC * BS * d * 4ULL);
        ctx.alloc_buf(&s.ar_meta_final, (VkDeviceSize)BS * 24ULL * 4ULL);
        ctx.alloc_buf(&s.ar_dz, (VkDeviceSize)BS * 8ULL * 4ULL);
        ctx.alloc_buf(&s.d_p, (VkDeviceSize)BS * d * 4ULL);
    }

    ctx.alloc_buf(&s.x_f, (VkDeviceSize)BS * d * 4);
    ctx.alloc_buf(&s.inv_f, (VkDeviceSize)BS * 4);
    ctx.alloc_buf(&s.logits, (VkDeviceSize)ce_chunk * V_pad * 4);
    ctx.alloc_buf(&s.losses, (VkDeviceSize)BS * 4);
    ctx.alloc_buf(&s.d_in, (VkDeviceSize)BS * d * 4);
    ctx.alloc_buf(&s.d_tmp, (VkDeviceSize)BS * d * 4);
    ctx.alloc_buf(&s.d_q, (VkDeviceSize)BS * qdim * 4);
    ctx.alloc_buf(&s.d_k, (VkDeviceSize)BS * kvdim * 4);
    ctx.alloc_buf(&s.d_v, (VkDeviceSize)BS * kvdim * 4);
    ctx.alloc_buf(&s.d_ao, (VkDeviceSize)BS * qdim * 4);
    ctx.alloc_buf(&s.d_ffn, (VkDeviceSize)BS * max_dense_ff * 4);
    ctx.alloc_buf(&s.attn_out, (VkDeviceSize)BS * d * 4);
    ctx.alloc_buf(&s.ids_in, (VkDeviceSize)BS * 4);
    ctx.alloc_buf(&s.ids_tgt, (VkDeviceSize)BS * 4);
    if (s.use_doc_mask) ctx.alloc_buf(&s.d_doc_id, (VkDeviceSize)BS * 4);
    ctx.alloc_buf(&s.emb_toks, (VkDeviceSize)(BS + 256u) * 4);
    ctx.alloc_buf(&s.emb_off, (VkDeviceSize)(BS + 257u) * 4);
    ctx.alloc_buf(&s.emb_pos, (VkDeviceSize)BS * 4);
    ctx.alloc_buf(&s.gnorm_part_buf, (VkDeviceSize)(9u + L * 15u) * 256ULL * 4ULL);
    ctx.alloc_buf(&s.gnorm_sq, 256);
    if (s.orpo_ok || s.crema_ok) ctx.alloc_buf(&s.d_seq_scales, (VkDeviceSize)BS * 4ULL);
    if (s.grpo_ok) {
        ctx.alloc_buf(&s.d_seq_scales_ring[0], (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&s.d_seq_scales_ring[1], (VkDeviceSize)BS * 4ULL);
    }
    if (s.use_rho) {
        ctx.alloc_buf(&s.d_ref_losses, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&s.d_tok_mask, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&s.d_rho_stats, 256ULL);
    }
    if (s.use_mtp) {
        ctx.alloc_buf(&s.ids_mtp_in, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&s.ids_tgt2, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&s.mtp_e, (VkDeviceSize)BS * d * 4ULL);
        ctx.alloc_buf(&s.mtp_u, (VkDeviceSize)BS * d * 4ULL);
        ctx.alloc_buf(&s.mtp_de, (VkDeviceSize)BS * d * 4ULL);
        ctx.alloc_buf(&s.mtp_h_f16, (VkDeviceSize)BS * d * 2ULL);
        ctx.alloc_buf(&s.mtp_e_f16, (VkDeviceSize)BS * d * 2ULL);
        ctx.alloc_buf(&s.mtp_inv_h, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&s.mtp_inv_e, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&s.mtp_inv_o, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&s.mtp_losses, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&s.mtp_loss_sum, 256ULL);
    }
    if (s.use_vres) {
        ctx.alloc_buf(&s.v0_saved, (VkDeviceSize)BS * kvdim * 4);
        ctx.alloc_buf(&s.dv0_acc, (VkDeviceSize)BS * kvdim * 4);
    }
    if (s.muon_mode != 0) {
        uint32_t pe_max_ff = umax(max_dense_ff, d_ff_e);
        uint32_t max_mn = umax(umax(qdim * d, kvdim * d), pe_max_ff * d);
        uint32_t max_g  = umax(umax(umin(qdim, d), umin(kvdim, d)), umin(pe_max_ff, d));
        uint32_t e_g    = umin(d_ff_e, d);
        VkDeviceSize mn_slot_b = ((VkDeviceSize)max_mn * 4ULL + 511ULL) & ~511ULL;
        VkDeviceSize g_slot_b  = ((VkDeviceSize)max_g * max_g * 4ULL + 511ULL) & ~511ULL;
        VkDeviceSize f16a_slot_b = ((VkDeviceSize)max_mn * 2ULL + 511ULL) & ~511ULL;
        VkDeviceSize f16b_slot_b = ((VkDeviceSize)max_g * max_g * 2ULL + 511ULL) & ~511ULL;
        VkDeviceSize blk_x_b = umax64((VkDeviceSize)s.pe_slots * mn_slot_b, (VkDeviceSize)E * d_ff_e * d * 4ULL);
        VkDeviceSize blk_a_b = umax64((VkDeviceSize)s.pe_slots * g_slot_b,  (VkDeviceSize)E * e_g * e_g * 4ULL);
        VkDeviceSize blk_f16a_b = umax64((VkDeviceSize)s.pe_slots * f16a_slot_b, (VkDeviceSize)E * d_ff_e * d * 2ULL);
        VkDeviceSize blk_f16b_b = umax64((VkDeviceSize)s.pe_slots * f16b_slot_b, (VkDeviceSize)E * e_g * e_g * 2ULL);
        ctx.alloc_buf(&s.pe_blk_X, blk_x_b);
        ctx.alloc_buf(&s.pe_blk_X2, blk_x_b);
        ctx.alloc_buf(&s.pe_blk_A, blk_a_b);
        ctx.alloc_buf(&s.pe_blk_A2, blk_a_b);
        ctx.alloc_buf(&s.pe_blk_f16_A, blk_f16a_b);
        ctx.alloc_buf(&s.pe_blk_f16_B, blk_f16b_b);
        for (uint32_t i = 0; i < s.pe_slots; i++) {
            s.pe_X[i]     = s.pe_blk_X.sub((VkDeviceSize)i * mn_slot_b, mn_slot_b);
            s.pe_X2[i]    = s.pe_blk_X2.sub((VkDeviceSize)i * mn_slot_b, mn_slot_b);
            s.pe_A[i]     = s.pe_blk_A.sub((VkDeviceSize)i * g_slot_b, g_slot_b);
            s.pe_A2[i]    = s.pe_blk_A2.sub((VkDeviceSize)i * g_slot_b, g_slot_b);
            s.pe_f16_A[i] = s.pe_blk_f16_A.sub((VkDeviceSize)i * f16a_slot_b, f16a_slot_b);
            s.pe_f16_B[i] = s.pe_blk_f16_B.sub((VkDeviceSize)i * f16b_slot_b, f16b_slot_b);
        }
        uint32_t pe_cnt_max = (s.pe_slots > E) ? s.pe_slots : E;
        s.pe_frob_stride = pe_cnt_max;
        ctx.alloc_buf(&s.pe_part, (VkDeviceSize)pe_cnt_max * 256ULL * 4ULL);
        ctx.alloc_buf(&s.pe_frob, (VkDeviceSize)pe_cnt_max * 2ULL * 4ULL);
        uint32_t aol_stride = (max_g > 1024u) ? max_g : 1024u;
        ctx.alloc_buf(&s.pe_aol_s, (VkDeviceSize)pe_cnt_max * aol_stride * 4ULL);
    }

    s.moe_cnt_rb_off = (((VkDeviceSize)((uint64_t)s.ga * BS + 8ULL + (uint64_t)s.ga * 3ULL) * 4ULL) + 15ULL) & ~15ULL;
    s.rb_total_bytes = s.moe_cnt_rb_off + (VkDeviceSize)s.n_moe_layers * E * 4ULL;
    VkDeviceSize up_need = (VkDeviceSize)(10u * BS + 528u) * 4ULL;
    if ((VkDeviceSize)s.n_moe_layers * E * 4ULL > up_need) up_need = (VkDeviceSize)s.n_moe_layers * E * 4ULL;
    ctx.ensure_up(up_need);
    ctx.ensure_rb(s.rb_total_bytes);
    {
        VkDeviceSize max_f16_body = (VkDeviceSize)BS * max_dense_ff;
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)BS * qdim);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)BS * d);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)V_pad * d);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)max_dense_ff * d);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)d_ff_e * d);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)qdim * d);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)d * d);
        VkDeviceSize max_f16_vocab = umax64((VkDeviceSize)ce_chunk * V_pad, max_f16_body);
        ctx.ensure_f16(&ctx.f16_A, max_f16_vocab * 2ULL);
        ctx.ensure_f16(&ctx.f16_B, max_f16_body * 2ULL);
        ctx.ensure_f16(&ctx.f16_C, max_f16_body * 2ULL);
        ctx.ensure_f16(&ctx.f16_D, max_f16_body * 2ULL);
    }

    size_t rsz = (size_t)s.S * (s.hd / 2u);
    float* rcos = (float*)malloc(rsz * 4);
    float* rsin = (float*)malloc(rsz * 4);
    sil_layer_rope_build_tables(rcos, rsin, (int32_t)s.S, (int32_t)s.hd, s.cfg->rope_theta);
    ctx.alloc_buf(&s.rope_cos, rsz * 4); ctx.upload(&s.rope_cos, rcos, rsz * 4);
    ctx.alloc_buf(&s.rope_sin, rsz * 4); ctx.upload(&s.rope_sin, rsin, rsz * 4);
    free(rcos); free(rsin);

    if (s.opts->eval_every > 0 && s.opts->corpus_path && s.opts->bpe && !s.orpo_ok && !s.grpo_ok) {
        s.eval_toks = vk_load_eval_tail(s.opts->bpe, s.opts->corpus_path, (size_t)s.S + 1u, &s.eval_n);
        if (s.eval_toks) printf("[EVAL] Loaded %zu held-out validation tokens from %s\n", s.eval_n, s.opts->corpus_path);
    }

    s.h_in = (int32_t*)malloc((size_t)BS * 4);
    s.h_tgt = (int32_t*)malloc((size_t)BS * 4);
    s.h_doc_id = s.use_doc_mask ? (uint32_t*)malloc((size_t)BS * 4) : nullptr;
    s.h_ref_loss = s.use_rho_ref ? (float*)malloc((size_t)BS * 4) : nullptr;
    s.h_mtp_in = s.use_mtp ? (int32_t*)malloc((size_t)BS * 4) : nullptr;
    s.h_tgt2 = s.use_mtp ? (int32_t*)malloc((size_t)BS * 4) : nullptr;
    s.h_loss = (float*)malloc((size_t)BS * 4);
    s.h_csr_cnt  = (uint32_t*)calloc((size_t)V, 4);
    s.h_csr_wpos = (uint32_t*)malloc((size_t)V * 4);
    s.h_csr_uniq = (uint32_t*)malloc((size_t)BS * 4);
    s.h_csr_toks = (uint32_t*)malloc((size_t)(BS + 256u) * 4);
    s.h_csr_off  = (uint32_t*)malloc((size_t)(BS + 257u) * 4);
    s.h_csr_pos  = (uint32_t*)malloc((size_t)BS * 4);

    s.mb_valid.assign((size_t)s.ga, 0u);
    s.mb_valid_t2.assign((size_t)s.ga, 0u);
    s.h_seq_scales.assign((size_t)BS, 0.0f);
    s.h_raw_adv.assign(s.crema_ok ? (size_t)BS : 0u, 0.0f);
    s.h_ref_nll.assign(s.crema_ok ? (size_t)BS : 0u, 0.0f);
    s.orpo_sw.assign((size_t)s.S, 0.0); s.orpo_sl.assign((size_t)s.S, 0.0);
    s.orpo_cw.assign((size_t)s.S, 0u);  s.orpo_cl.assign((size_t)s.S, 0u);
    s.orpo_scw.assign((size_t)s.S, 0.0f); s.orpo_scl.assign((size_t)s.S, 0.0f);
}

void vk_train_build_ckpt_list(VkTrainState& s) {
    s.ckpt_params.clear();
    s.ckpt_params.push_back(&s.p_emb);
    s.ckpt_params.push_back(&s.p_rms_f);
    if (s.use_attnres) s.ckpt_params.push_back(&s.p_ar_final);
    if (!s.tied) s.ckpt_params.push_back(&s.p_lm);
    if (s.use_mtp) {
        s.ckpt_params.push_back(&s.p_mtp_rms_h);
        s.ckpt_params.push_back(&s.p_mtp_rms_e);
        s.ckpt_params.push_back(&s.p_mtp_rms_o);
        s.ckpt_params.push_back(&s.p_mtp_wh);
        s.ckpt_params.push_back(&s.p_mtp_we);
    }
    for (uint32_t l = 0; l < s.L; l++) {
        VkLayer& ly = s.layers[l];
        s.ckpt_params.push_back(&ly.rms_att);
        s.ckpt_params.push_back(&ly.rms_ffn);
        if (s.use_attnres) {
            s.ckpt_params.push_back(&ly.ar_att);
            s.ckpt_params.push_back(&ly.ar_ffn);
        }
        s.ckpt_params.push_back(&ly.wq);
        s.ckpt_params.push_back(&ly.wk);
        s.ckpt_params.push_back(&ly.wv);
        s.ckpt_params.push_back(&ly.wo);
        if (!ly.is_moe) {
            s.ckpt_params.push_back(&ly.w1);
            s.ckpt_params.push_back(&ly.w3);
            s.ckpt_params.push_back(&ly.w2);
        } else {
            if (s.d_ff_s > 0u) {
                s.ckpt_params.push_back(&ly.w1);
                s.ckpt_params.push_back(&ly.w3);
                s.ckpt_params.push_back(&ly.w2);
            }
            s.ckpt_params.push_back(&ly.w_gate);
            s.ckpt_params.push_back(&ly.ew1_all);
            s.ckpt_params.push_back(&ly.ew3_all);
            s.ckpt_params.push_back(&ly.ew2_all);
        }
    }
}

void vk_train_state_release(VkTrainState& s) {
    if (s.ckpt_thread) { WaitForSingleObject(s.ckpt_thread, INFINITE); CloseHandle(s.ckpt_thread); s.ckpt_thread = nullptr; }
    VkTrCtx& ctx = s.ctx;
    if (s.eval_toks) free(s.eval_toks);
    free(s.h_in); free(s.h_tgt); free(s.h_loss);
    if (s.h_doc_id) free(s.h_doc_id);
    if (s.h_ref_loss) free(s.h_ref_loss);
    if (s.h_mtp_in) free(s.h_mtp_in);
    if (s.h_tgt2) free(s.h_tgt2);
    free(s.h_csr_cnt); free(s.h_csr_wpos); free(s.h_csr_uniq);
    free(s.h_csr_toks); free(s.h_csr_off); free(s.h_csr_pos);
    s.p_emb.release(ctx); s.p_rms_f.release(ctx); s.p_ar_final.release(ctx);
    if (!s.tied) s.p_lm.release(ctx);
    s.p_mtp_rms_h.release(ctx); s.p_mtp_rms_e.release(ctx); s.p_mtp_rms_o.release(ctx);
    s.p_mtp_wh.release(ctx); s.p_mtp_we.release(ctx);
    s.scratch_act.release(ctx);
    if (s.layers) {
        for (uint32_t l = 0; l < s.L; l++) s.layers[l].release(ctx);
        delete[] s.layers;
        s.layers = nullptr;
    }
    if (s.use_moe && s.n_moe_layers > 0u) {
        ctx.free_buf(&s.exp_w16_1_all); ctx.free_buf(&s.exp_w16_3_all); ctx.free_buf(&s.exp_w16_2_all);
        ctx.free_buf(&s.moe_slot_cursor); ctx.free_buf(&s.moe_dout_f16); ctx.free_buf(&s.moe_dffn);
        ctx.free_buf(&s.moe_dg_f16); ctx.free_buf(&s.moe_du_f16); ctx.free_buf(&s.moe_dxn);
        ctx.free_buf(&s.moe_drw); ctx.free_buf(&s.moe_dz);
    }
    ctx.free_buf(&s.x_f); ctx.free_buf(&s.inv_f); ctx.free_buf(&s.logits);
    ctx.free_buf(&s.losses); ctx.free_buf(&s.d_in); ctx.free_buf(&s.d_tmp);
    ctx.free_buf(&s.d_q); ctx.free_buf(&s.d_k); ctx.free_buf(&s.d_v); ctx.free_buf(&s.d_ao);
    ctx.free_buf(&s.d_ffn); ctx.free_buf(&s.attn_out);
    ctx.free_buf(&s.ids_in); ctx.free_buf(&s.ids_tgt); ctx.free_buf(&s.d_doc_id);
    ctx.free_buf(&s.emb_toks); ctx.free_buf(&s.emb_off); ctx.free_buf(&s.emb_pos);
    ctx.free_buf(&s.gnorm_part_buf); ctx.free_buf(&s.gnorm_sq);
    ctx.free_buf(&s.rope_cos); ctx.free_buf(&s.rope_sin);
    ctx.free_buf(&s.v0_saved); ctx.free_buf(&s.dv0_acc);
    for (int k = 0; k < 3; k++) ctx.free_buf(&s.sk_buf[k]);
    ctx.free_buf(&s.ar_pool); ctx.free_buf(&s.d_ar_pool); ctx.free_buf(&s.ar_meta_final);
    ctx.free_buf(&s.ar_dz); ctx.free_buf(&s.d_p);
    if (s.orpo_ok || s.crema_ok) ctx.free_buf(&s.d_seq_scales);
    if (s.grpo_ok) { ctx.free_buf(&s.d_seq_scales_ring[0]); ctx.free_buf(&s.d_seq_scales_ring[1]); }
    ctx.free_buf(&s.d_ref_losses); ctx.free_buf(&s.d_tok_mask); ctx.free_buf(&s.d_rho_stats);
    ctx.free_buf(&s.ids_mtp_in); ctx.free_buf(&s.ids_tgt2);
    ctx.free_buf(&s.mtp_e); ctx.free_buf(&s.mtp_u); ctx.free_buf(&s.mtp_de);
    ctx.free_buf(&s.mtp_h_f16); ctx.free_buf(&s.mtp_e_f16);
    ctx.free_buf(&s.mtp_inv_h); ctx.free_buf(&s.mtp_inv_e); ctx.free_buf(&s.mtp_inv_o);
    ctx.free_buf(&s.mtp_losses); ctx.free_buf(&s.mtp_loss_sum);
    ctx.free_buf(&s.pe_blk_X); ctx.free_buf(&s.pe_blk_X2); ctx.free_buf(&s.pe_blk_A); ctx.free_buf(&s.pe_blk_A2);
    ctx.free_buf(&s.pe_blk_f16_A); ctx.free_buf(&s.pe_blk_f16_B);
    ctx.free_buf(&s.pe_part); ctx.free_buf(&s.pe_frob); ctx.free_buf(&s.pe_aol_s);
}

#endif
