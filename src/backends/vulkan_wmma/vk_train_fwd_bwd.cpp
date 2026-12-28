#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

void vk_train_prepare_layer_exp_w16(VkTrainState& s, uint32_t l, float alpha) {
    if (s.persist_exp_w16) return;
    VkLayer& ly = s.layers[l];
    s.ctx.ste_f16(&ly.ew1_all.w, &s.exp_w16_1_all, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.d, alpha, false);
    s.ctx.ste_f16(&ly.ew3_all.w, &s.exp_w16_3_all, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.d, alpha, false);
    s.ctx.ste_f16(&ly.ew2_all.w, &s.exp_w16_2_all, s.E * s.d, s.d_ff_e, s.E * s.d, s.d_ff_e, alpha, false);
    s.ctx.bar();
}

void vk_train_run_layer_fwd(VkTrainState& s, uint32_t l, VkLayerAct& act, bool write_next, bool is_recomp, bool doc_on) {
    VkTrCtx& ctx = s.ctx;
    const uint32_t B = s.B, S = s.S, BS = s.BS, d = s.d, nh = s.nh, n_kv = s.n_kv, hd = s.hd;
    const uint32_t qdim = s.qdim, kvdim = s.kvdim, dff = s.dff, L = s.L;
    const uint32_t E = s.E, K_moe = s.K_moe, C_cap = s.C_cap, EC = s.EC, d_ff_e = s.d_ff_e, d_ff_s = s.d_ff_s;
    VkLayer& ly = s.layers[l];
    VkTBuf* x_in_ptr = (s.use_attnres && ly.use_sac) ? &act.x_in_ar : &ly.x_in;
    const VkTBuf* doc_ptr = doc_on ? &s.d_doc_id : nullptr;
    uint32_t doc_flag = doc_on ? 1u : 0u;
    if (s.use_attnres) {
        ctx.ar_fwd(&s.ar_pool, &ly.ar_p_att, &ly.ar_att.w, x_in_ptr, &act.ar_meta_att,
                   BS, d, s.ar_nc_att[l], s.ar_hp_att[l], s.cfg->rms_eps, true,
                   &ly.rms_att.w, &act.inv_att, &act.xn_att_f16, 1u);
    } else if (l == 0 || is_recomp) {
        ctx.rms_fwd(&ly.x_in, &ly.rms_att.w, &ctx.dummy, &act.inv_att, BS, d, s.cfg->rms_eps, 1u, &act.xn_att_f16, true, 2u);
    }
    VkTBuf* q_dst = s.use_qknorm ? &act.q_pre : &act.q;
    VkTBuf* k_dst = s.use_qknorm ? &act.k_pre : &act.k;
    ctx.dispatch_wmma(1u, &act.xn_att_f16, &ly.wq.w16, q_dst, BS, qdim, d, 0u, false);
    ctx.dispatch_wmma(1u, &act.xn_att_f16, &ly.wk.w16, k_dst, BS, kvdim, d, 0u, false);
    ctx.dispatch_wmma(1u, &act.xn_att_f16, &ly.wv.w16, &act.v, BS, kvdim, d, 0u, false);
    ctx.bar();

    ctx.rope(q_dst, &s.rope_cos, &s.rope_sin, BS, S, nh, hd, 0u, false);
    ctx.rope(k_dst, &s.rope_cos, &s.rope_sin, BS, S, n_kv, hd, 0u, false);
    ctx.bar();
    if (s.use_qknorm) {
        ctx.rms_fwd(&act.q_pre, &ctx.dummy, &act.q, &act.inv_q, BS * nh, hd, s.cfg->rms_eps, 0u, nullptr, false);
        ctx.rms_fwd(&act.k_pre, &ctx.dummy, &act.k, &act.inv_k, BS * n_kv, hd, s.cfg->rms_eps, 0u, nullptr, true);
    }
    if (s.use_vres) {
        if (l == 0) {
            if (!is_recomp) {
                ctx.bar_c2t(); ctx.copy_buf(&act.v, &s.v0_saved, (VkDeviceSize)BS * kvdim * 4ULL); ctx.bar_t2c();
            }
        } else {
            ctx.axpby(&act.v, &act.v, &s.v0_saved, BS * kvdim, 0.5f, 0.5f);
        }
    }

    VkTBuf* ao_f16_ptr = ly.use_sac ? &ly.sac_ao_f16 : &act.ao_f16;
    VkTBuf* lse_ptr    = ly.use_sac ? &ly.sac_lse    : &act.lse;
    if (!(is_recomp && ly.use_sac)) {
        ctx.attn_fwd(&act.q, &act.k, &act.v, &act.ao, lse_ptr, B, S, nh, n_kv, hd, ao_f16_ptr, doc_ptr, doc_flag);
    }
    ctx.dispatch_wmma(1u, ao_f16_ptr, &ly.wo.w16, &s.attn_out, BS, d, qdim, 0u);
    if (s.use_attnres) {
        if (s.ar_hp_att[l] == 0u) {
            ctx.bar_c2t(); ctx.copy_buf(&s.attn_out, &act.ar_p_ffn, (VkDeviceSize)BS * d * 4ULL); ctx.bar_t2c();
        } else {
            ctx.axpby(&act.ar_p_ffn, &ly.ar_p_att, &s.attn_out, BS * d, 1.0f, 1.0f);
        }
        ctx.ar_fwd(&s.ar_pool, &act.ar_p_ffn, &ly.ar_ffn.w, &act.x_mid, &act.ar_meta_ffn,
                   BS, d, s.ar_nc_att[l], 1u, s.cfg->rms_eps, true,
                   &ly.rms_ffn.w, &act.inv_ffn, &act.xn_ffn_f16, 1u);
    } else {
        ctx.add_rms_fwd(&ly.x_in, &s.attn_out, &ly.rms_ffn.w, &act.x_mid, &ctx.dummy, &act.inv_ffn, BS, d, s.cfg->rms_eps, &act.xn_ffn_f16, true, 2u);
    }

    if (!ly.is_moe) {
        ctx.dispatch_wmma(1u, &act.xn_ffn_f16, &ly.w1.w16, &act.g_out, BS, dff, d, 0u, false);
        ctx.dispatch_wmma(1u, &act.xn_ffn_f16, &ly.w3.w16, &act.u_out, BS, dff, d, 0u, false);
        ctx.bar();
        {
            uint32_t p[16] = { BS * dff, s.use_silu, 2u };
            const VkTBuf* b[8] = { &act.g_out, &act.u_out, &ctx.dummy, &act.ffn_act_f16 };
            ctx.dispatch_op(ctx.p_glu_f, p, b, ((BS * dff >> 1) + 511u) / 512u);
        }
        if (!write_next) return;
        VkTBuf* ffn_y = s.use_attnres ? &s.x_f : ((l + 1u < L) ? &s.layers[l + 1u].x_in : &s.x_f);
        ctx.dispatch_wmma(1u, &act.ffn_act_f16, &ly.w2.w16, ffn_y, BS, d, dff, 0u);
    } else {
        vk_train_prepare_layer_exp_w16(s, l, s.cur_qat_alpha);
        if (!is_recomp) {
            ctx.zero(&ly.moe_slot_tok, EC, true, 0xFFFFFFFFu);
            uint32_t pg[16] = { BS, d, E, K_moe, C_cap };
            const VkTBuf* bg[8] = { &act.xn_ffn_f16, &ly.w_gate.w, &ly.b_gate, &ly.moe_topk_meta, &ly.moe_slot_tok, &s.moe_slot_cursor, &ly.true_counts };
            ctx.dispatch_op(ctx.p_moe_gate_f, pg, bg, BS, 1u, 1u, true);
            uint32_t pa[16] = { BS, E, K_moe, C_cap };
            const VkTBuf* ba[8] = { &ly.moe_topk_meta, &ly.moe_slot_tok, &ly.true_counts, &ly.moe_mb_counts };
            ctx.dispatch_op(ctx.p_moe_assign, pa, ba, E, 1u, 1u, true);
        }
        {
            uint32_t pga[16] = { EC, d };
            const VkTBuf* bga[8] = { &act.xn_ffn_f16, &ly.moe_slot_tok, &act.moe_xn_f16 };
            ctx.dispatch_op(ctx.p_moe_gather_f16, pga, bga, EC, 1u, 1u, true);
        }
        if (d_ff_s > 0u) {
            ctx.dispatch_wmma(1u, &act.xn_ffn_f16, &ly.w1.w16, &act.g_out, BS, d_ff_s, d, 0u, false);
            ctx.dispatch_wmma(1u, &act.xn_ffn_f16, &ly.w3.w16, &act.u_out, BS, d_ff_s, d, 0u, false);
        }
        const VkTBuf* ew1_16 = s.persist_exp_w16 ? &ly.ew1_all.w16 : &s.exp_w16_1_all;
        const VkTBuf* ew3_16 = s.persist_exp_w16 ? &ly.ew3_all.w16 : &s.exp_w16_3_all;
        const VkTBuf* ew2_16 = s.persist_exp_w16 ? &ly.ew2_all.w16 : &s.exp_w16_2_all;
        ctx.dispatch_wmma(1u, &act.moe_xn_f16, ew1_16, &act.moe_g, C_cap, d_ff_e, d, 0u, false, false, E, &ly.moe_mb_counts, 1u);
        ctx.dispatch_wmma(1u, &act.moe_xn_f16, ew3_16, &act.moe_u, C_cap, d_ff_e, d, 0u, false, false, E, &ly.moe_mb_counts, 1u);
        ctx.bar();
        if (d_ff_s > 0u) {
            uint32_t ps[16] = { BS * d_ff_s, s.use_silu, 2u };
            const VkTBuf* bs[8] = { &act.g_out, &act.u_out, &ctx.dummy, &act.ffn_act_f16 };
            ctx.dispatch_op(ctx.p_glu_f, ps, bs, ((BS * d_ff_s >> 1) + 511u) / 512u, 1u, 1u, false);
        }
        {
            uint32_t pm[16] = { EC * d_ff_e, s.use_silu, 2u };
            const VkTBuf* bm[8] = { &act.moe_g, &act.moe_u, &ctx.dummy, &act.moe_act_f16 };
            ctx.dispatch_op(ctx.p_glu_f, pm, bm, ((EC * d_ff_e >> 1) + 511u) / 512u, 1u, 1u, true);
        }
        if (write_next && d_ff_s > 0u) {
            ctx.dispatch_wmma(1u, &act.ffn_act_f16, &ly.w2.w16, &s.attn_out, BS, d, d_ff_s, 0u, false);
        }
        ctx.dispatch_wmma(1u, &act.moe_act_f16, ew2_16, &act.moe_out, C_cap, d, d_ff_e, 0u, false, false, E, &ly.moe_mb_counts, 1u);
        ctx.bar();
        if (!write_next) return;
        VkTBuf* ffn_y = s.use_attnres ? &s.x_f : ((l + 1u < L) ? &s.layers[l + 1u].x_in : &s.x_f);
        if (d_ff_s > 0u) {
            uint32_t psc[16] = { BS, d, K_moe, C_cap, 1u };
            const VkTBuf* bsc[8] = { &act.moe_out, &ly.moe_topk_meta, ffn_y, &s.attn_out };
            ctx.dispatch_op(ctx.p_moe_scatter_add, psc, bsc, BS, 1u, 1u, true);
        } else {
            ctx.zero(ffn_y, BS * d, true);
            uint32_t psc[16] = { BS, d, K_moe, C_cap, 0u };
            const VkTBuf* bsc[8] = { &act.moe_out, &ly.moe_topk_meta, ffn_y, &ctx.dummy };
            ctx.dispatch_op(ctx.p_moe_scatter_add, psc, bsc, BS, 1u, 1u, true);
        }
    }
    if (s.use_attnres) {
        if (s.ar_commit[l]) {
            ctx.axpby(&s.d_tmp, &act.ar_p_ffn, &s.x_f, BS * d, 1.0f, 1.0f);
            VkTBuf dst_s = s.ar_pool.sub((VkDeviceSize)s.ar_commit_slot[l] * BS * d * 2ULL, (VkDeviceSize)BS * d * 2ULL);
            ctx.cast_f16(&s.d_tmp, &dst_s, BS, d, BS, d, true);
        } else {
            ctx.axpby(&s.layers[l + 1u].ar_p_att, &act.ar_p_ffn, &s.x_f, BS * d, 1.0f, 1.0f);
        }
    } else if (l + 1u < L) {
        VkLayer& nly = s.layers[l + 1u];
        VkLayerAct& nact = nly.use_sac ? s.scratch_act : nly.act;
        ctx.add_rms_fwd(&nly.x_in, &act.x_mid, &nly.rms_att.w, &nly.x_in, &ctx.dummy, &nact.inv_att, BS, d, s.cfg->rms_eps, &nact.xn_att_f16, true, 2u);
    } else {
        ctx.add_rms_fwd(&s.x_f, &act.x_mid, &s.p_rms_f.w, &s.x_f, &ctx.dummy, &s.inv_f, BS, d, s.cfg->rms_eps, &ctx.f16_B, true, 2u);
    }
}

void vk_train_run_fwd_graph(VkTrainState& s, uint32_t valid_cnt, bool with_loss_grad, bool doc_on) {
    VkTrCtx& ctx = s.ctx;
    {
        uint32_t p[16] = { s.BS, s.d };
        const VkTBuf* b[8] = { &s.p_emb.w, &s.ids_in, s.use_attnres ? &s.d_tmp : &s.layers[0].x_in };
        ctx.dispatch_op(ctx.p_emb_f, p, b, s.BS);
        if (s.use_attnres) {
            VkTBuf ar0 = s.ar_pool.sub(0, (VkDeviceSize)s.BS * s.d * 2ULL);
            ctx.cast_f16(&s.d_tmp, &ar0, s.BS, s.d, s.BS, s.d, true);
        }
    }
    for (uint32_t l = 0; l < s.L; l++) {
        VkLayerAct& act = s.layers[l].use_sac ? s.scratch_act : s.layers[l].act;
        vk_train_run_layer_fwd(s, l, act, true, false, doc_on);
    }
    if (s.use_attnres) {
        ctx.ar_fwd(&s.ar_pool, &ctx.dummy, &s.p_ar_final.w, &s.x_f, &s.ar_meta_final,
                   s.BS, s.d, s.ar_final_nc, 0u, s.cfg->rms_eps, true,
                   &s.p_rms_f.w, &s.inv_f, &ctx.f16_B, 1u);
    }
    if (!with_loss_grad || (s.ce_chunk == s.BS && !s.orpo_ok && !s.crema_ok)) {
        for (uint32_t c0 = 0; c0 < s.BS; c0 += s.ce_chunk) {
            VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * s.d * 2ULL, (VkDeviceSize)s.ce_chunk * s.d * 2ULL);
            VkTBuf tgt_sl = s.ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)s.ce_chunk * 4ULL);
            VkTBuf los_sl = s.losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)s.ce_chunk * 4ULL);
            ctx.dispatch_wmma(1u, &h_sl, &s.lm_ptr->w16, &s.logits, s.ce_chunk, s.V_pad, s.d, 0u);
            float ce_scale = (with_loss_grad && valid_cnt > 0u) ? 1.0f : 0.0f;
            uint32_t p[16] = { s.ce_chunk, s.V, s.V_pad, vk_as_u32(ce_scale), with_loss_grad ? 1u : 0u, s.use_softcap };
            const VkTBuf* b[8] = { &s.logits, &tgt_sl, &ctx.f16_A, &los_sl };
            ctx.dispatch_op(ctx.p_ce, p, b, s.ce_chunk);
        }
    }
}

void vk_train_run_layers_bwd(VkTrainState& s, int g, float qat_alpha, uint32_t n_chunks) {
    VkTrCtx& ctx = s.ctx;
    const uint32_t B = s.B, S = s.S, BS = s.BS, d = s.d, nh = s.nh, n_kv = s.n_kv, hd = s.hd;
    const uint32_t qdim = s.qdim, kvdim = s.kvdim, dff = s.dff, L = s.L;
    const uint32_t E = s.E, K_moe = s.K_moe, C_cap = s.C_cap, EC = s.EC, d_ff_e = s.d_ff_e, d_ff_s = s.d_ff_s;

    if (s.use_vres) ctx.zero(&s.dv0_acc, BS * kvdim);
    if (s.use_attnres) {
        ctx.zero(&s.d_ar_pool, SIL_ATTNRES_MAX_SRC * BS * d, false);
        ctx.zero(&s.d_p, BS * d, false);
        ctx.bar();
        ctx.ar_bwd_dx(&s.ar_pool, &ctx.dummy, &s.p_ar_final.w, &s.d_in, &s.ar_meta_final,
                      &s.d_ar_pool, &ctx.dummy, &s.ar_dz, BS, d, s.ar_final_nc, 0u, true, 1u);
        ctx.ar_bwd_dw(&s.ar_pool, &ctx.dummy, &s.ar_meta_final, &s.ar_dz, &s.p_ar_final.g,
                      BS, d, s.ar_final_nc, 0u, true, 1u);
    }

    auto t128_cnt = [](uint32_t M, uint32_t N) { return ((M + 127u) / 128u) * ((N + 127u) / 128u); };
    auto pick_sk = [&](uint32_t M, uint32_t N) -> uint32_t {
        if (BS < 4096u) return 1u;
        uint32_t t = t128_cnt(M, N);
        if (t <= 16u) return 4u;
        if (t <= 40u) return 2u;
        return 1u;
    };

    for (int32_t l = (int32_t)L - 1; l >= 0; l--) {
        VkLayer& ly = s.layers[l];
        VkLayerAct& act = ly.use_sac ? s.scratch_act : ly.act;
        if (ly.use_sac) {
            vk_train_run_layer_fwd(s, (uint32_t)l, s.scratch_act, false, true, s.use_doc_mask);
        }
        VkTBuf* x_in_ref = (s.use_attnres && ly.use_sac) ? &act.x_in_ar : &ly.x_in;
        VkTBuf* ao_f16_ptr = ly.use_sac ? &ly.sac_ao_f16 : &act.ao_f16;
        VkTBuf* lse_ptr    = ly.use_sac ? &ly.sac_lse    : &act.lse;
        const VkTBuf* doc_ptr = s.use_doc_mask ? &s.d_doc_id : nullptr;
        uint32_t doc_flag = s.use_doc_mask ? 1u : 0u;

        if (s.use_attnres) {
            if (s.ar_commit[l]) {
                ctx.bar_c2t();
                ctx.copy_buf(&s.d_ar_pool, &s.d_p, (VkDeviceSize)BS * d * 4ULL,
                             (VkDeviceSize)s.ar_commit_slot[l] * BS * d * 4ULL, 0);
                ctx.bar_t2c();
            }
            ctx.cast_f16(&s.d_p, &ctx.f16_A, BS, d, BS, d, true);
        }

        if (!ly.is_moe) {
            uint32_t sk_w2 = pick_sk(d, dff);
            ctx.cur_wmma_bkt = 3;
            if (sk_w2 > 1u) ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &act.ffn_act_f16, &s.sk_buf[0], d, dff, BS, sk_w2, false);
            else            ctx.dispatch_wmma(2u, &ctx.f16_A, &act.ffn_act_f16, &ly.w2.g, d, dff, BS, 1u, false);
            ctx.cur_wmma_bkt = 4;
            ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.w2.w16, &s.d_ffn, BS, dff, d, 0u, false);
            ctx.bar();
            if (sk_w2 > 1u) ctx.splitk_accum(&s.sk_buf[0], &ly.w2.g, d * dff, sk_w2, 1u, false);
            {
                uint32_t p[16] = { BS * dff, s.use_silu, 1u };
                const VkTBuf* b[8] = { &s.d_ffn, &act.g_out, &act.u_out, &ctx.f16_A, &ctx.f16_B };
                ctx.dispatch_op(ctx.p_glu_b, p, b, ((BS * dff >> 1) + 511u) / 512u, 1u, 1u, true);
            }
            uint32_t sk_w13 = pick_sk(dff, d);
            ctx.cur_wmma_bkt = 3;
            if (sk_w13 > 1u) {
                ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &act.xn_ffn_f16, &s.sk_buf[0], dff, d, BS, sk_w13, false);
                ctx.dispatch_wmma_tn_sk(&ctx.f16_B, &act.xn_ffn_f16, &s.sk_buf[1], dff, d, BS, sk_w13, false);
            } else {
                ctx.dispatch_wmma(2u, &ctx.f16_A, &act.xn_ffn_f16, &ly.w1.g, dff, d, BS, 1u, false);
                ctx.dispatch_wmma(2u, &ctx.f16_B, &act.xn_ffn_f16, &ly.w3.g, dff, d, BS, 1u, false);
            }
            ctx.cur_wmma_bkt = 4;
            ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.w1.w16, &s.d_tmp, BS, d, dff, 0u, false);
            ctx.bar();
            if (sk_w13 > 1u) {
                ctx.splitk_accum(&s.sk_buf[0], &ly.w1.g, dff * d, sk_w13, 1u, false);
                ctx.splitk_accum(&s.sk_buf[1], &ly.w3.g, dff * d, sk_w13, 1u, false);
            }
            ctx.dispatch_wmma(0u, &ctx.f16_B, &ly.w3.w16, &s.d_tmp, BS, d, dff, 1u, false);
            ctx.bar();
        } else {
            if (!ly.use_sac) vk_train_prepare_layer_exp_w16(s, (uint32_t)l, qat_alpha);
            if (d_ff_s > 0u) {
                uint32_t sk_w2 = pick_sk(d, d_ff_s);
                ctx.cur_wmma_bkt = 3;
                if (sk_w2 > 1u) ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &act.ffn_act_f16, &s.sk_buf[0], d, d_ff_s, BS, sk_w2, false);
                else            ctx.dispatch_wmma(2u, &ctx.f16_A, &act.ffn_act_f16, &ly.w2.g, d, d_ff_s, BS, 1u, false);
                ctx.cur_wmma_bkt = 4;
                ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.w2.w16, &s.d_ffn, BS, d_ff_s, d, 0u, false);
                ctx.bar();
                if (sk_w2 > 1u) ctx.splitk_accum(&s.sk_buf[0], &ly.w2.g, d * d_ff_s, sk_w2, 1u, false);
                {
                    uint32_t p[16] = { BS * d_ff_s, s.use_silu, 1u };
                    const VkTBuf* b[8] = { &s.d_ffn, &act.g_out, &act.u_out, &ctx.f16_A, &ctx.f16_B };
                    ctx.dispatch_op(ctx.p_glu_b, p, b, ((BS * d_ff_s >> 1) + 511u) / 512u, 1u, 1u, true);
                }
                uint32_t sk_w13 = pick_sk(d_ff_s, d);
                ctx.cur_wmma_bkt = 3;
                if (sk_w13 > 1u) {
                    ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &act.xn_ffn_f16, &s.sk_buf[0], d_ff_s, d, BS, sk_w13, false);
                    ctx.dispatch_wmma_tn_sk(&ctx.f16_B, &act.xn_ffn_f16, &s.sk_buf[1], d_ff_s, d, BS, sk_w13, false);
                } else {
                    ctx.dispatch_wmma(2u, &ctx.f16_A, &act.xn_ffn_f16, &ly.w1.g, d_ff_s, d, BS, 1u, false);
                    ctx.dispatch_wmma(2u, &ctx.f16_B, &act.xn_ffn_f16, &ly.w3.g, d_ff_s, d, BS, 1u, false);
                }
                ctx.cur_wmma_bkt = 4;
                ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.w1.w16, &s.d_tmp, BS, d, d_ff_s, 0u, false);
                ctx.bar();
                if (sk_w13 > 1u) {
                    ctx.splitk_accum(&s.sk_buf[0], &ly.w1.g, d_ff_s * d, sk_w13, 1u, false);
                    ctx.splitk_accum(&s.sk_buf[1], &ly.w3.g, d_ff_s * d, sk_w13, 1u, false);
                }
                ctx.dispatch_wmma(0u, &ctx.f16_B, &ly.w3.w16, &s.d_tmp, BS, d, d_ff_s, 1u, false);
                ctx.bar();
            }
            ctx.zero(&s.moe_dout_f16, EC * (d >> 1), true);
            {
                uint32_t bp[16] = { BS, d, K_moe, C_cap };
                const VkTBuf* bb[8] = { s.use_attnres ? &s.d_p : &s.d_in, &act.moe_out, &ly.moe_topk_meta, &s.moe_dout_f16, &s.moe_drw };
                ctx.dispatch_op(ctx.p_moe_bwd_prep, bp, bb, BS, 1u, 1u, true);
            }
            uint32_t exp_dw_acc = (g > 0) ? 1u : 0u;
            const VkTBuf* ew1_16 = s.persist_exp_w16 ? &ly.ew1_all.w16 : &s.exp_w16_1_all;
            const VkTBuf* ew3_16 = s.persist_exp_w16 ? &ly.ew3_all.w16 : &s.exp_w16_3_all;
            const VkTBuf* ew2_16 = s.persist_exp_w16 ? &ly.ew2_all.w16 : &s.exp_w16_2_all;
            ctx.cur_wmma_bkt = 3;
            ctx.dispatch_wmma(2u, &s.moe_dout_f16, &act.moe_act_f16, &ly.ew2_all.g, d, d_ff_e, C_cap, exp_dw_acc, false, false, E, &ly.moe_mb_counts, 2u);
            ctx.dispatch_wmma(0u, &s.moe_dout_f16, ew2_16, &s.moe_dffn, C_cap, d_ff_e, d, 0u, false, false, E, &ly.moe_mb_counts, 1u);
            ctx.bar();
            {
                uint32_t pg[16] = { EC * d_ff_e, s.use_silu, 1u };
                const VkTBuf* bg[8] = { &s.moe_dffn, &act.moe_g, &act.moe_u, &s.moe_dg_f16, &s.moe_du_f16 };
                ctx.dispatch_op(ctx.p_glu_b, pg, bg, ((EC * d_ff_e >> 1) + 511u) / 512u, 1u, 1u, true);
            }
            ctx.cur_wmma_bkt = 3;
            ctx.dispatch_wmma(2u, &s.moe_dg_f16, &act.moe_xn_f16, &ly.ew1_all.g, d_ff_e, d, C_cap, exp_dw_acc, false, false, E, &ly.moe_mb_counts, 2u);
            ctx.dispatch_wmma(2u, &s.moe_du_f16, &act.moe_xn_f16, &ly.ew3_all.g, d_ff_e, d, C_cap, exp_dw_acc, false, false, E, &ly.moe_mb_counts, 2u);
            ctx.dispatch_wmma(0u, &s.moe_dg_f16, ew1_16, &s.moe_dxn, C_cap, d, d_ff_e, 0u, false, false, E, &ly.moe_mb_counts, 1u);
            ctx.bar();
            ctx.cur_wmma_bkt = 4;
            ctx.dispatch_wmma(0u, &s.moe_du_f16, ew3_16, &s.moe_dxn, C_cap, d, d_ff_e, 1u, false, false, E, &ly.moe_mb_counts, 1u);
            ctx.bar();
            {
                uint32_t ps[16] = { BS, d, K_moe, C_cap, (d_ff_s > 0u) ? 1u : 0u };
                const VkTBuf* bs[8] = { &s.moe_dxn, &ly.moe_topk_meta, &s.moe_drw, &ly.w_gate.w, &s.d_tmp, &s.moe_dz };
                ctx.dispatch_op(ctx.p_moe_bwd_scatter, ps, bs, BS, 1u, 1u, true);
            }
            {
                uint32_t pd[16] = { BS, d, E, K_moe };
                const VkTBuf* bd[8] = { &act.xn_ffn_f16, &ly.moe_topk_meta, &s.moe_dz, &ly.w_gate.g };
                ctx.dispatch_op(ctx.p_moe_gate_dw, pd, bd, (d + 63u) / 64u, E, 1u, true);
            }
        }
        ctx.rms_bwd_dx(&s.d_tmp, &act.x_mid, &ly.rms_ffn.w, &act.inv_ffn, &s.d_in, BS, d, s.use_attnres ? 0u : 1u, 1u, false,
                       s.use_attnres ? nullptr : &ctx.f16_A);
        ctx.rms_bwd_dw(&s.d_tmp, &act.x_mid, &act.inv_ffn, &ly.rms_ffn.g, BS, d, false);
        ctx.bar();

        if (s.use_attnres) {
            ctx.ar_bwd_dx(&s.ar_pool, &act.ar_p_ffn, &ly.ar_ffn.w, &s.d_in, &act.ar_meta_ffn,
                          &s.d_ar_pool, &s.d_p, &s.ar_dz, BS, d, s.ar_nc_att[l], 1u, true, 1u);
            ctx.ar_bwd_dw(&s.ar_pool, &act.ar_p_ffn, &act.ar_meta_ffn, &s.ar_dz, &ly.ar_ffn.g,
                          BS, d, s.ar_nc_att[l], 1u, false, 1u);
            ctx.cast_f16(&s.d_p, &ctx.f16_A, BS, d, BS, d, false);
            ctx.bar();
        }

        uint32_t sk_wo = pick_sk(d, qdim);
        ctx.cur_wmma_bkt = 3;
        if (sk_wo > 1u) ctx.dispatch_wmma_tn_sk(&ctx.f16_A, ao_f16_ptr, &s.sk_buf[0], d, qdim, BS, sk_wo, false);
        else            ctx.dispatch_wmma(2u, &ctx.f16_A, ao_f16_ptr, &ly.wo.g, d, qdim, BS, 1u, false);
        ctx.cur_wmma_bkt = 4;
        ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.wo.w16, &s.d_ao, BS, qdim, d, 0u, false);
        ctx.bar();
        if (sk_wo > 1u) ctx.splitk_accum(&s.sk_buf[0], &ly.wo.g, d * qdim, sk_wo, 1u, false);
        ctx.attn_pre_d(ao_f16_ptr, &s.d_ao, &act.dvec, BS * nh, hd, false, 1u);
        ctx.bar();
        ctx.attn_bwd_dq(&act.q, &act.k, &act.v, &act.ao, &s.d_ao, lse_ptr, &s.d_q, &act.dvec, B, S, nh, n_kv, hd, false, doc_ptr, doc_flag);
        ctx.attn_bwd_dkv(&act.q, &act.k, &act.v, &s.d_ao, lse_ptr, &act.dvec, &s.d_k, &s.d_v, B, S, nh, n_kv, hd, false, doc_ptr, doc_flag);
        ctx.bar();

        if (s.use_vres) {
            if (l > 0) {
                ctx.add_scaled(&s.dv0_acc, &s.d_v, BS * kvdim, 0.5f);
                ctx.axpby(&s.d_v, &s.d_v, &s.d_v, BS * kvdim, 0.5f, 0.0f);
            } else {
                ctx.add_scaled(&s.d_v, &s.dv0_acc, BS * kvdim, 1.0f);
            }
        }
        if (s.use_qknorm) {
            ctx.rms_bwd_dx(&s.d_q, &act.q_pre, &ctx.dummy, &act.inv_q, &s.d_q, BS * nh, hd, 0u, 0u, false);
            ctx.rms_bwd_dx(&s.d_k, &act.k_pre, &ctx.dummy, &act.inv_k, &s.d_k, BS * n_kv, hd, 0u, 0u, false);
            ctx.bar();
        }
        if ((hd & 3u) == 0u) {
            ctx.rope(&s.d_q, &s.rope_cos, &s.rope_sin, BS, S, nh, hd, 1u, false, &ctx.f16_A, 2u);
            ctx.rope(&s.d_k, &s.rope_cos, &s.rope_sin, BS, S, n_kv, hd, 1u, false, &ctx.f16_B, 2u);
            ctx.cast_f16(&s.d_v, &ctx.f16_C, BS, kvdim, BS, kvdim, false);
            ctx.bar();
        } else {
            ctx.rope(&s.d_q, &s.rope_cos, &s.rope_sin, BS, S, nh, hd, 1u, false);
            ctx.rope(&s.d_k, &s.rope_cos, &s.rope_sin, BS, S, n_kv, hd, 1u, false);
            ctx.bar();
            ctx.cast_f16(&s.d_q, &ctx.f16_A, BS, qdim, BS, qdim, false);
            ctx.cast_f16(&s.d_k, &ctx.f16_B, BS, kvdim, BS, kvdim, false);
            ctx.cast_f16(&s.d_v, &ctx.f16_C, BS, kvdim, BS, kvdim, false);
            ctx.bar();
        }

        uint32_t sk_wq = pick_sk(qdim, d);
        uint32_t sk_wk = pick_sk(kvdim, d);
        ctx.cur_wmma_bkt = 3;
        if (sk_wq > 1u) ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &act.xn_att_f16, &s.sk_buf[0], qdim, d, BS, sk_wq, false);
        else            ctx.dispatch_wmma(2u, &ctx.f16_A, &act.xn_att_f16, &ly.wq.g, qdim, d, BS, 1u, false);
        if (sk_wk > 1u) {
            ctx.dispatch_wmma_tn_sk(&ctx.f16_B, &act.xn_att_f16, &s.sk_buf[1], kvdim, d, BS, sk_wk, false);
            ctx.dispatch_wmma_tn_sk(&ctx.f16_C, &act.xn_att_f16, &s.sk_buf[2], kvdim, d, BS, sk_wk, false);
        } else {
            ctx.dispatch_wmma(2u, &ctx.f16_B, &act.xn_att_f16, &ly.wk.g, kvdim, d, BS, 1u, false);
            ctx.dispatch_wmma(2u, &ctx.f16_C, &act.xn_att_f16, &ly.wv.g, kvdim, d, BS, 1u, false);
        }
        ctx.cur_wmma_bkt = 4;
        ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.wq.w16, &s.d_tmp, BS, d, qdim, 0u, false);
        ctx.bar();
        if (sk_wq > 1u) ctx.splitk_accum(&s.sk_buf[0], &ly.wq.g, qdim * d, sk_wq, 1u, false);
        if (sk_wk > 1u) {
            ctx.splitk_accum(&s.sk_buf[1], &ly.wk.g, kvdim * d, sk_wk, 1u, false);
            ctx.splitk_accum(&s.sk_buf[2], &ly.wv.g, kvdim * d, sk_wk, 1u, false);
        }
        ctx.dispatch_wmma(0u, &ctx.f16_B, &ly.wk.w16, &s.d_tmp, BS, d, kvdim, 1u, false);
        ctx.bar();
        ctx.dispatch_wmma(0u, &ctx.f16_C, &ly.wv.w16, &s.d_tmp, BS, d, kvdim, 1u, true);
        ctx.rms_bwd_dx(&s.d_tmp, x_in_ref, &ly.rms_att.w, &act.inv_att, &s.d_in, BS, d, s.use_attnres ? 0u : 1u, 1u, false,
                       (!s.use_attnres && l > 0) ? &ctx.f16_A : nullptr);
        ctx.rms_bwd_dw(&s.d_tmp, x_in_ref, &act.inv_att, &ly.rms_att.g, BS, d, false);
        ctx.bar();

        if (s.use_attnres) {
            ctx.ar_bwd_dx(&s.ar_pool, &ly.ar_p_att, &ly.ar_att.w, &s.d_in, &act.ar_meta_att,
                          &s.d_ar_pool, (s.ar_hp_att[l] != 0u) ? &s.d_p : &ctx.dummy, &s.ar_dz,
                          BS, d, s.ar_nc_att[l], s.ar_hp_att[l], true, 1u);
            ctx.ar_bwd_dw(&s.ar_pool, &ly.ar_p_att, &act.ar_meta_att, &s.ar_dz, &ly.ar_att.g,
                          BS, d, s.ar_nc_att[l], s.ar_hp_att[l], (l == 0), 1u);
        }
    }

    {
        uint32_t p[16] = { n_chunks, d, 1u };
        const VkTBuf* b[8] = { s.use_attnres ? &s.d_ar_pool : &s.d_in, &s.emb_pos, &s.p_emb.g, &s.emb_toks, &s.emb_off };
        ctx.dispatch_op(ctx.p_emb_b, p, b, n_chunks);
    }
}

#endif
