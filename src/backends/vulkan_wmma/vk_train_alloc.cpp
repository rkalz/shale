#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

void VkParam::init(VkTrCtx& ctx, uint32_t r, uint32_t c, uint32_t r_pad, int w16_on, int muon_on, const float* data, int m_bf16_on) {
    rows = r; cols = c; rows_pad = r_pad;
    n = r * c;
    g_n = r_pad * c;
    use_w16 = w16_on;
    use_muon_state = muon_on;
    m_bf16 = (m_bf16_on && muon_on && ((n & 1u) == 0u)) ? 1 : 0;
    uint32_t m_u32 = m_bf16 ? (n >> 1) : n;
    ctx.alloc_buf(&w, (VkDeviceSize)n * 4ULL);
    ctx.alloc_buf(&g, (VkDeviceSize)g_n * 4ULL);
    ctx.alloc_buf(&m, (VkDeviceSize)m_u32 * 4ULL);
    if (!muon_on) ctx.alloc_buf(&v, (VkDeviceSize)n * 4ULL);
    else ctx.alloc_buf(&v_row, (VkDeviceSize)r * 4ULL);
    if (w16_on) ctx.alloc_buf(&w16, (VkDeviceSize)r_pad * c * 2ULL);
    if (data) ctx.upload(&w, data, (VkDeviceSize)n * 4ULL);
    ctx.begin();
    ctx.zero(&m, m_u32); ctx.zero(&g, g_n);
    if (!muon_on) ctx.zero(&v, n);
    else ctx.zero(&v_row, r);
    ctx.end_and_wait();
}

void VkParam::release(VkTrCtx& ctx) {
    ctx.free_buf(&w); ctx.free_buf(&w16); ctx.free_buf(&g);
    ctx.free_buf(&m); ctx.free_buf(&v); ctx.free_buf(&v_row);
}

void VkLayerAct::alloc(VkTrCtx& ctx, uint32_t BS, uint32_t d, uint32_t qdim, uint32_t kvdim, uint32_t nh, uint32_t n_kv,
                       uint32_t act_dff, uint32_t use_qknorm, uint32_t use_attnres, bool need_x_in_ar,
                       bool alloc_moe, uint32_t EC, uint32_t d_ff_e) {
    ctx.alloc_buf(&xn_att_f16, (VkDeviceSize)BS * d * 2ULL);
    ctx.alloc_buf(&inv_att, (VkDeviceSize)BS * 4ULL);
    ctx.alloc_buf(&q, (VkDeviceSize)BS * qdim * 4ULL);
    ctx.alloc_buf(&k, (VkDeviceSize)BS * kvdim * 4ULL);
    ctx.alloc_buf(&v, (VkDeviceSize)BS * kvdim * 4ULL);
    if (use_qknorm) {
        ctx.alloc_buf(&q_pre, (VkDeviceSize)BS * qdim * 4ULL);
        ctx.alloc_buf(&k_pre, (VkDeviceSize)BS * kvdim * 4ULL);
        ctx.alloc_buf(&inv_q, (VkDeviceSize)BS * nh * 4ULL);
        ctx.alloc_buf(&inv_k, (VkDeviceSize)BS * n_kv * 4ULL);
    }
    ctx.alloc_buf(&ao, (VkDeviceSize)BS * qdim * 4ULL);
    ctx.alloc_buf(&ao_f16, (VkDeviceSize)BS * qdim * 2ULL);
    ctx.alloc_buf(&lse, (VkDeviceSize)BS * nh * 4ULL);
    ctx.alloc_buf(&dvec, (VkDeviceSize)BS * nh * 4ULL);
    ctx.alloc_buf(&x_mid, (VkDeviceSize)BS * d * 4ULL);
    ctx.alloc_buf(&xn_ffn_f16, (VkDeviceSize)BS * d * 2ULL);
    ctx.alloc_buf(&inv_ffn, (VkDeviceSize)BS * 4ULL);
    if (act_dff > 0u) {
        ctx.alloc_buf(&g_out, (VkDeviceSize)BS * act_dff * 4ULL);
        ctx.alloc_buf(&u_out, (VkDeviceSize)BS * act_dff * 4ULL);
        ctx.alloc_buf(&ffn_act_f16, (VkDeviceSize)BS * act_dff * 2ULL);
    }
    if (use_attnres) {
        ctx.alloc_buf(&ar_p_ffn, (VkDeviceSize)BS * d * 4ULL);
        ctx.alloc_buf(&ar_meta_att, (VkDeviceSize)BS * 24ULL * 4ULL);
        ctx.alloc_buf(&ar_meta_ffn, (VkDeviceSize)BS * 24ULL * 4ULL);
        if (need_x_in_ar) ctx.alloc_buf(&x_in_ar, (VkDeviceSize)BS * d * 4ULL);
    }
    if (alloc_moe && EC > 0u && d_ff_e > 0u) {
        ctx.alloc_buf(&moe_xn_f16, (VkDeviceSize)EC * d * 2ULL);
        ctx.alloc_buf(&moe_g, (VkDeviceSize)EC * d_ff_e * 4ULL);
        ctx.alloc_buf(&moe_u, (VkDeviceSize)EC * d_ff_e * 4ULL);
        ctx.alloc_buf(&moe_act_f16, (VkDeviceSize)EC * d_ff_e * 2ULL);
        ctx.alloc_buf(&moe_out, (VkDeviceSize)EC * d * 4ULL);
    }
}

void VkLayerAct::release(VkTrCtx& ctx) {
    ctx.free_buf(&xn_att_f16); ctx.free_buf(&inv_att);
    ctx.free_buf(&q_pre); ctx.free_buf(&k_pre); ctx.free_buf(&inv_q); ctx.free_buf(&inv_k);
    ctx.free_buf(&q); ctx.free_buf(&k); ctx.free_buf(&v); ctx.free_buf(&ao); ctx.free_buf(&ao_f16);
    ctx.free_buf(&lse); ctx.free_buf(&dvec);
    ctx.free_buf(&x_mid); ctx.free_buf(&xn_ffn_f16); ctx.free_buf(&inv_ffn);
    ctx.free_buf(&g_out); ctx.free_buf(&u_out); ctx.free_buf(&ffn_act_f16);
    ctx.free_buf(&ar_p_ffn); ctx.free_buf(&ar_meta_att); ctx.free_buf(&ar_meta_ffn);
    ctx.free_buf(&x_in_ar);
    ctx.free_buf(&moe_xn_f16); ctx.free_buf(&moe_g); ctx.free_buf(&moe_u);
    ctx.free_buf(&moe_act_f16); ctx.free_buf(&moe_out);
}

void VkLayer::release(VkTrCtx& ctx) {
    rms_att.release(ctx); rms_ffn.release(ctx);
    ar_att.release(ctx); ar_ffn.release(ctx);
    wq.release(ctx); wk.release(ctx); wv.release(ctx); wo.release(ctx);
    w1.release(ctx); w3.release(ctx); w2.release(ctx);
    ctx.free_buf(&x_in);
    ctx.free_buf(&ar_p_att);
    w_gate.release(ctx);
    ctx.free_buf(&b_gate);
    ctx.free_buf(&true_counts);
    ctx.free_buf(&moe_mb_counts);
    ctx.free_buf(&moe_topk_meta);
    ctx.free_buf(&moe_slot_tok);
    ctx.free_buf(&sac_ao_f16);
    ctx.free_buf(&sac_lse);
    ew1_all.release(ctx); ew3_all.release(ctx); ew2_all.release(ctx);
    act.release(ctx);
}

bool vk_train_parse_and_init_weights(VkTrainState& s, const char* spv_dir) {
    const SilConfig* cfg = s.cfg;
    const SilTrainOpts* opts = s.opts;
    if (!cfg || !opts) return false;
    s.B = (uint32_t)(opts->batch_size > 0 ? opts->batch_size : 4);
    s.S = (uint32_t)(opts->seq_len > 0 ? opts->seq_len : 64);
    s.sft_ok = (opts->sft_mode && opts->sft_in && opts->sft_tgt && opts->sft_n_seqs > 0);
    s.orpo_ok = (opts->orpo_mode && opts->orpo_n_pairs > 0 && opts->orpo_w_in && opts->orpo_w_tgt &&
                 opts->orpo_l_in && opts->orpo_l_tgt && s.B >= 2u && (s.B & 1u) == 0u);
    s.grpo_ok = (!s.orpo_ok && opts->grpo_mode != 0 && opts->grpo_in && opts->grpo_tgt &&
                 opts->grpo_adv && opts->grpo_n_seqs > 0);
    s.use_u16 = (s.tokens == nullptr && opts->tokens_u16 != nullptr && opts->n_tokens_u16 > 0ULL);
    s.total_toks = s.use_u16 ? opts->n_tokens_u16 : (uint64_t)s.n_tokens;
    if (!s.sft_ok && !s.orpo_ok && !s.grpo_ok && ((!s.tokens && !s.use_u16) || s.total_toks < (uint64_t)s.S + 1ULL)) return false;
    s.win_off = (!s.sft_ok && !s.orpo_ok && !s.grpo_ok && opts->data_offset < s.total_toks) ? opts->data_offset : 0ULL;
    uint64_t win_avail = (s.total_toks > s.win_off) ? (s.total_toks - s.win_off) : 0ULL;
    s.win_len = (!s.sft_ok && !s.orpo_ok && !s.grpo_ok && opts->data_len > 0ULL && opts->data_len < win_avail)
                ? opts->data_len : win_avail;
    if (!s.sft_ok && !s.orpo_ok && !s.grpo_ok && s.win_len < (uint64_t)s.S + 1ULL) {
        fprintf(stderr, "[VK-TRAIN] Token window too small (off=%llu len=%llu total=%llu S=%u)\n",
                (unsigned long long)s.win_off, (unsigned long long)s.win_len, (unsigned long long)s.total_toks, s.S);
        return false;
    }
    s.orpo_lam = (s.orpo_ok && opts->orpo_lambda > 0.0f) ? opts->orpo_lambda : 0.1f;
    s.orpo_amp = 128.0;
    s.grpo_clip = (opts->grpo_adv_clip > 0.0f) ? opts->grpo_adv_clip : 2.0f;
    s.grpo_amp = 128.0;
    s.crema_ok = (s.grpo_ok && opts->crema_kl_beta > 0.0f);
    s.crema_beta = s.crema_ok ? opts->crema_kl_beta : 0.0f;
    s.crema_kl_clip = (opts->crema_kl_clip > 0.0f) ? opts->crema_kl_clip : 10.0f;
    s.crema_center = opts->crema_score_center;
    s.BS = s.B * s.S;
    s.d = (uint32_t)cfg->d_model;
    s.V = (uint32_t)cfg->vocab_size;
    s.V_pad = vk_align16(s.V);
    s.nh = (uint32_t)cfg->n_heads;
    s.n_kv = (uint32_t)cfg->n_kv_heads;
    s.hd = (uint32_t)cfg->head_dim;
    s.qdim = s.nh * s.hd;
    s.kvdim = s.n_kv * s.hd;
    s.dff = (uint32_t)cfg->d_ff;
    s.L = (uint32_t)cfg->n_layers;
    s.ga = (opts->grad_accum > 0) ? opts->grad_accum : 1;
    s.tied = cfg->tied_embeddings ? 1 : 0;
    s.use_qknorm = (cfg->arch_flags & SIL_FLAG_QKNORM) ? 1u : 0u;
    s.use_vres = (cfg->arch_flags & SIL_FLAG_VRES) ? 1u : 0u;
    s.use_softcap = (cfg->arch_flags & SIL_FLAG_SOFTCAP) ? 1u : 0u;
    s.use_silu = (cfg->arch_flags & SIL_FLAG_SILU) ? 1u : 0u;
    s.use_attnres = (cfg->arch_flags & SIL_FLAG_ATTNRES) ? 1u : 0u;
    s.use_moe = (cfg->arch_flags & SIL_FLAG_MOE) != 0u;
    if (s.use_moe) {
        s.moe_cfg.n_experts = (opts->moe_n_experts > 0) ? opts->moe_n_experts : 16;
        s.moe_cfg.top_k = (opts->moe_top_k > 0) ? opts->moe_top_k : 2;
        s.moe_cfg.d_ff_expert = (opts->moe_d_ff_expert > 0) ? opts->moe_d_ff_expert : (int32_t)s.dff;
        s.moe_cfg.d_ff_shared = (opts->moe_d_ff_shared >= 0) ? opts->moe_d_ff_shared : 0;
        s.moe_cfg.first_moe_layer = (opts->moe_first_layer >= 0) ? opts->moe_first_layer : 1;
        if (s.moe_cfg.n_experts > SIL_MOE_MAX_EXPERTS) s.moe_cfg.n_experts = SIL_MOE_MAX_EXPERTS;
        if (s.moe_cfg.top_k > SIL_MOE_MAX_TOPK) s.moe_cfg.top_k = SIL_MOE_MAX_TOPK;
        if (s.moe_cfg.top_k > s.moe_cfg.n_experts) s.moe_cfg.top_k = s.moe_cfg.n_experts;
    }
    s.E = s.use_moe ? (uint32_t)s.moe_cfg.n_experts : 0u;
    s.K_moe = s.use_moe ? (uint32_t)s.moe_cfg.top_k : 0u;
    s.d_ff_e = s.use_moe ? (uint32_t)s.moe_cfg.d_ff_expert : 0u;
    s.d_ff_s = s.use_moe ? (uint32_t)s.moe_cfg.d_ff_shared : 0u;
    s.first_moe = s.use_moe ? (uint32_t)s.moe_cfg.first_moe_layer : s.L;
    s.freeze_router = (opts->moe_freeze_router != 0);
    s.moe_bias_lr = s.freeze_router ? 0.0f : ((opts->moe_bias_lr >= 0.0f) ? opts->moe_bias_lr : 1e-3f);
    s.moe_pe_steps = (opts->moe_pe_steps >= 3 && opts->moe_pe_steps <= 5) ? (uint32_t)opts->moe_pe_steps : 5u;
    s.n_moe_layers = 0u;
    s.moe_layer_idx.assign((size_t)s.L, -1);
    if (s.use_moe) {
        for (uint32_t l = 0; l < s.L; l++) {
            if (l >= s.first_moe) s.moe_layer_idx[l] = (int32_t)(s.n_moe_layers++);
        }
    }
    s.moe_cap_fac = (opts->moe_cap_factor >= 1.0f) ? opts->moe_cap_factor : 1.25f;
    if (s.use_moe && s.E > 0u) {
        s.C_cap = vk_align16((uint32_t)ceil((double)s.BS * (double)s.K_moe / (double)s.E * (double)s.moe_cap_fac));
        if (s.C_cap < 16u) s.C_cap = 16u;
        if (s.C_cap > s.BS) s.C_cap = s.BS;
    }
    s.EC = s.E * s.C_cap;
    s.use_grad_ckpt = (opts->grad_ckpt != 0);
    s.sac_full_n = (s.use_grad_ckpt && opts->sac_full_layers > 0)
                   ? ((uint32_t)opts->sac_full_layers < s.L ? (uint32_t)opts->sac_full_layers : s.L) : 0u;
    s.ce_chunk = (s.BS >= 1024u && (s.BS % 1024u) == 0u) ? 1024u : s.BS;
    s.use_rho = (!s.orpo_ok && !s.grpo_ok && opts->rho_keep > 0.0f && opts->rho_keep < 0.999f);
    s.use_rho_ref = (s.use_rho && opts->rho_ref_u8 != nullptr && opts->rho_ref_n > 0ULL && !s.sft_ok);
    s.rho_ref_scale = (opts->rho_ref_scale > 0.0f) ? opts->rho_ref_scale : 0.05f;
    s.rho_drop_top = (opts->rho_drop_top >= 0.0f) ? opts->rho_drop_top : (s.use_rho_ref ? 0.0f : 0.02f);
    s.use_doc_mask = (opts->eot_id >= 0);
    s.use_mtp = (opts->mtp_enable != 0 && !s.orpo_ok && !s.grpo_ok);
    s.mtp_weight = (opts->mtp_weight > 0.0f) ? opts->mtp_weight : 0.3f;
    s.ar_s_blk = (uint32_t)sil_attnres_block_size((int32_t)s.L);
    s.muon_mode = opts->use_muon;
    s.muon_asm_scale = (opts->muon_asm_scale > 0.0f) ? opts->muon_asm_scale : 0.0f;
    s.persist_exp_w16 = (s.use_moe && s.n_moe_layers > 0u && s.muon_mode != 0);

    if ((s.BS & 15u) || (s.d & 15u) || (s.qdim & 15u) || (s.kvdim & 15u) || (s.dff & 15u) || s.hd > 128u ||
        (s.use_moe && ((s.d_ff_e & 15u) || (s.d_ff_s > 0u && (s.d_ff_s & 15u)) || (s.C_cap & 15u)))) {
        fprintf(stderr, "[VK-TRAIN] Shape not 16-aligned (BS=%u d=%u qdim=%u kvdim=%u dff=%u dffe=%u dffs=%u C=%u hd=%u); use --train-backend d3d12.\n",
                s.BS, s.d, s.qdim, s.kvdim, s.dff, s.d_ff_e, s.d_ff_s, s.C_cap, s.hd);
        return false;
    }

    if (!s.ctx.init(spv_dir)) return false;

    SilModel* init_m = nullptr;
    if (opts->init_path && opts->init_path[0]) {
        init_m = sil_model_load(opts->init_path);
        if (!init_m || init_m->cfg.quant_type != SIL_QUANT_FP32 ||
            init_m->cfg.vocab_size != cfg->vocab_size || init_m->cfg.d_model != cfg->d_model ||
            init_m->cfg.n_layers != cfg->n_layers || init_m->cfg.n_heads != cfg->n_heads ||
            init_m->cfg.n_kv_heads != cfg->n_kv_heads || init_m->cfg.head_dim != cfg->head_dim ||
            init_m->cfg.d_ff != cfg->d_ff ||
            (s.use_moe && ((init_m->cfg.arch_flags & SIL_FLAG_MOE) == 0u ||
                           memcmp(&init_m->moe, &s.moe_cfg, sizeof(SilMoeConfig)) != 0))) {
            fprintf(stderr, "[VK-TRAIN] --init-from mismatch or failed to load: %s\n", opts->init_path);
            if (init_m) sil_model_free(init_m);
            return false;
        }
        printf("[VK-TRAIN] Initialized weights from %s\n", opts->init_path);
    }

    printf("[VK-TRAIN] %s | WMMA 128x128 FP16->FP32 | Wave32 FlashAttn | opt=%s | qat=%d (warmup=%d) | grad_ckpt=%d(sac_full=%u) | ce_chunk=%u | doc=%d | rho=%.2f(drop=%.2f)%s | mtp=%d(w=%.2f) | flags=0x%x\n",
           s.ctx.dev_props.deviceName,
           (s.muon_mode == 2) ? (s.muon_asm_scale > 0.0f ? "normuon+asm(polar-express)" : "normuon(polar-express)") :
                                ((s.muon_mode == 1) ? (s.muon_asm_scale > 0.0f ? "muon+asm(polar-express)" : "muon(polar-express)") : "adamw"),
           opts->qat_t158, opts->qat_warmup, s.use_grad_ckpt ? 1 : 0, s.sac_full_n, s.ce_chunk,
           s.use_doc_mask ? 1 : 0,
           s.use_rho ? opts->rho_keep : 1.0f, s.use_rho ? s.rho_drop_top : 0.0f, s.use_rho_ref ? "(ref)" : "",
           s.use_mtp ? 1 : 0, s.use_mtp ? s.mtp_weight : 0.0f, cfg->arch_flags);
    if (s.use_moe) {
        printf("[VK-TRAIN] MoE: %u/%u layers routed | E=%u top_k=%u C_cap=%u(cap=%.2f) | d_ff_e=%u d_ff_s=%u | bias_lr=%.4g | pe=%u%s%s\n",
               s.n_moe_layers, s.L, s.E, s.K_moe, s.C_cap, s.moe_cap_fac, s.d_ff_e, s.d_ff_s, s.moe_bias_lr, s.moe_pe_steps,
               s.persist_exp_w16 ? " | persist_w16+m_bf16" : "",
               s.freeze_router ? " | freeze_router=1" : "");
    }
    if (s.grpo_ok) {
        printf("[VK-TRAIN] GRPO RLVR mode: seqs=%zu | adv_clip=%.2f%s\n",
               opts->grpo_n_seqs, s.grpo_clip, s.crema_ok ? " | CREMA=ON" : "");
    }
    if (!s.sft_ok && !s.orpo_ok && !s.grpo_ok && (s.win_off > 0ULL || opts->data_len > 0ULL)) {
        printf("[VK-TRAIN] Data window: offset=%llu len=%llu / total=%llu tokens (%s)\n",
               (unsigned long long)s.win_off, (unsigned long long)s.win_len,
               (unsigned long long)s.total_toks, s.use_u16 ? "u16-mmap" : "i32");
    }

    if (s.use_attnres && s.L <= 64u) {
        uint32_t nc = 1u, hp = 0u;
        for (uint32_t l = 0; l < s.L; l++) {
            s.ar_nc_att[l] = nc;
            s.ar_hp_att[l] = hp;
            hp = 1u;
            if (((l + 1u) % s.ar_s_blk == 0u) || (l == s.L - 1u)) {
                s.ar_commit[l] = true;
                s.ar_commit_slot[l] = nc;
                nc++;
                hp = 0u;
            }
        }
        s.ar_final_nc = nc;
    }

    s.rng = opts->seed ? opts->seed : 1337u;
    auto init_rand = [&](uint32_t n, float sc) {
        float* buf = (float*)malloc((size_t)n * 4u);
        for (uint32_t i = 0; i < n; i++) buf[i] = vk_rand_u(&s.rng, sc);
        return buf;
    };
    auto init_ones = [&](uint32_t n) {
        float* buf = (float*)malloc((size_t)n * 4u);
        for (uint32_t i = 0; i < n; i++) buf[i] = 1.0f;
        return buf;
    };
    auto init_zeros = [&](uint32_t n) { return (float*)calloc((size_t)n, 4u); };

    if (init_m) {
        s.p_emb.init(s.ctx, s.V, s.d, s.tied ? s.V_pad : s.V, s.tied, 0, init_m->token_emb);
        s.p_rms_f.init(s.ctx, 1, s.d, 1, 0, 0, init_m->rms_final);
        if (s.use_attnres) s.p_ar_final.init(s.ctx, 1, s.d, 1, 0, 0, init_m->attnres_final);
        if (!s.tied) s.p_lm.init(s.ctx, s.V, s.d, s.V_pad, 1, 0, init_m->lm_head.f32);
    } else {
        { float* t = init_rand(s.V * s.d, 0.02f); s.p_emb.init(s.ctx, s.V, s.d, s.tied ? s.V_pad : s.V, s.tied, 0, t); free(t); }
        { float* t = init_ones(s.d); s.p_rms_f.init(s.ctx, 1, s.d, 1, 0, 0, t); free(t); }
        if (s.use_attnres) { float* t = init_zeros(s.d); s.p_ar_final.init(s.ctx, 1, s.d, 1, 0, 0, t); free(t); }
        if (!s.tied) { float* t = init_rand(s.V * s.d, 0.02f); s.p_lm.init(s.ctx, s.V, s.d, s.V_pad, 1, 0, t); free(t); }
    }
    if (s.use_mtp) {
        float* t;
        t = init_ones(s.d); s.p_mtp_rms_h.init(s.ctx, 1, s.d, 1, 0, 0, t); free(t);
        t = init_ones(s.d); s.p_mtp_rms_e.init(s.ctx, 1, s.d, 1, 0, 0, t); free(t);
        t = init_ones(s.d); s.p_mtp_rms_o.init(s.ctx, 1, s.d, 1, 0, 0, t); free(t);
        float ms_mtp = 0.02f / sqrtf(2.0f);
        t = init_rand(s.d * s.d, ms_mtp); s.p_mtp_wh.init(s.ctx, s.d, s.d, s.d, 1, 0, t); free(t);
        t = init_rand(s.d * s.d, ms_mtp); s.p_mtp_we.init(s.ctx, s.d, s.d, s.d, 1, 0, t); free(t);
    }
    s.lm_ptr = s.tied ? &s.p_emb : &s.p_lm;

    s.layers = new VkLayer[s.L];
    s.max_dense_ff = (s.use_moe && s.d_ff_s > s.dff) ? s.d_ff_s : s.dff;
    if (s.use_grad_ckpt) {
        s.scratch_act.alloc(s.ctx, s.BS, s.d, s.qdim, s.kvdim, s.nh, s.n_kv, s.max_dense_ff, s.use_qknorm, s.use_attnres, true,
                            s.use_moe && s.n_moe_layers > 0u, s.EC, s.d_ff_e);
    }
    s.h_b_gate.assign((size_t)s.n_moe_layers * (size_t)s.E, 0.0f);
    s.h_moe_counts.assign((size_t)s.n_moe_layers * (size_t)s.E, 0u);
    float ws = 0.02f / sqrtf((float)s.L);
    for (uint32_t l = 0; l < s.L; l++) {
        VkLayer& ly = s.layers[l];
        ly.is_moe = (s.use_moe && l >= s.first_moe);
        ly.n_exp = ly.is_moe ? (int32_t)s.E : 0;
        uint32_t l_dff = ly.is_moe ? s.d_ff_s : s.dff;
        if (init_m) {
            const SilLayer* il = &init_m->layers[l];
            ly.rms_att.init(s.ctx, 1, s.d, 1, 0, 0, il->rms_att);
            ly.rms_ffn.init(s.ctx, 1, s.d, 1, 0, 0, il->rms_ffn);
            if (s.use_attnres) {
                ly.ar_att.init(s.ctx, 1, s.d, 1, 0, 0, il->attnres_att);
                ly.ar_ffn.init(s.ctx, 1, s.d, 1, 0, 0, il->attnres_ffn);
            }
            ly.wq.init(s.ctx, s.qdim, s.d, s.qdim, 1, s.muon_mode != 0, il->wq.f32);
            ly.wk.init(s.ctx, s.kvdim, s.d, s.kvdim, 1, s.muon_mode != 0, il->wk.f32);
            ly.wv.init(s.ctx, s.kvdim, s.d, s.kvdim, 1, s.muon_mode != 0, il->wv.f32);
            ly.wo.init(s.ctx, s.d, s.qdim, s.d, 1, s.muon_mode != 0, il->wo.f32);
            if (l_dff > 0u) {
                ly.w1.init(s.ctx, l_dff, s.d, l_dff, 1, s.muon_mode != 0, il->w1.f32);
                ly.w3.init(s.ctx, l_dff, s.d, l_dff, 1, s.muon_mode != 0, il->w3.f32);
                ly.w2.init(s.ctx, s.d, l_dff, s.d, 1, s.muon_mode != 0, il->w2.f32);
            }
            if (ly.is_moe) {
                ly.w_gate.init(s.ctx, s.E, s.d, s.E, 0, 0, il->router_w);
                s.ctx.alloc_buf(&ly.b_gate, (VkDeviceSize)s.E * 4ULL);
                s.ctx.upload(&ly.b_gate, il->router_bias, (VkDeviceSize)s.E * 4ULL);
                memcpy(&s.h_b_gate[(size_t)s.moe_layer_idx[l] * s.E], il->router_bias, (size_t)s.E * 4u);
                size_t en = (size_t)s.d_ff_e * s.d;
                float* t1 = (float*)malloc((size_t)s.E * en * 4u);
                float* t3 = (float*)malloc((size_t)s.E * en * 4u);
                float* t2 = (float*)malloc((size_t)s.E * en * 4u);
                for (uint32_t e = 0; e < s.E; e++) {
                    memcpy(t1 + (size_t)e * en, il->exp_w1[e].f32, en * 4u);
                    memcpy(t3 + (size_t)e * en, il->exp_w3[e].f32, en * 4u);
                    memcpy(t2 + (size_t)e * en, il->exp_w2[e].f32, en * 4u);
                }
                ly.ew1_all.init(s.ctx, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.persist_exp_w16 ? 1 : 0, s.muon_mode != 0, t1, s.persist_exp_w16 ? 1 : 0);
                ly.ew3_all.init(s.ctx, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.persist_exp_w16 ? 1 : 0, s.muon_mode != 0, t3, s.persist_exp_w16 ? 1 : 0);
                ly.ew2_all.init(s.ctx, s.E * s.d, s.d_ff_e, s.E * s.d, s.persist_exp_w16 ? 1 : 0, s.muon_mode != 0, t2, s.persist_exp_w16 ? 1 : 0);
                free(t1); free(t3); free(t2);
            }
        } else {
            float* t;
            t = init_ones(s.d); ly.rms_att.init(s.ctx, 1, s.d, 1, 0, 0, t); free(t);
            t = init_ones(s.d); ly.rms_ffn.init(s.ctx, 1, s.d, 1, 0, 0, t); free(t);
            if (s.use_attnres) {
                t = init_zeros(s.d); ly.ar_att.init(s.ctx, 1, s.d, 1, 0, 0, t); free(t);
                t = init_zeros(s.d); ly.ar_ffn.init(s.ctx, 1, s.d, 1, 0, 0, t); free(t);
            }
            t = init_rand(s.qdim * s.d, 0.02f);  ly.wq.init(s.ctx, s.qdim, s.d, s.qdim, 1, s.muon_mode != 0, t); free(t);
            t = init_rand(s.kvdim * s.d, 0.02f); ly.wk.init(s.ctx, s.kvdim, s.d, s.kvdim, 1, s.muon_mode != 0, t); free(t);
            t = init_rand(s.kvdim * s.d, 0.02f); ly.wv.init(s.ctx, s.kvdim, s.d, s.kvdim, 1, s.muon_mode != 0, t); free(t);
            t = init_rand(s.d * s.qdim, ws);     ly.wo.init(s.ctx, s.d, s.qdim, s.d, 1, s.muon_mode != 0, t); free(t);
            if (l_dff > 0u) {
                t = init_rand(l_dff * s.d, 0.02f); ly.w1.init(s.ctx, l_dff, s.d, l_dff, 1, s.muon_mode != 0, t); free(t);
                t = init_rand(l_dff * s.d, 0.02f); ly.w3.init(s.ctx, l_dff, s.d, l_dff, 1, s.muon_mode != 0, t); free(t);
                t = init_rand(s.d * l_dff, ws);    ly.w2.init(s.ctx, s.d, l_dff, s.d, 1, s.muon_mode != 0, t); free(t);
            }
            if (ly.is_moe) {
                t = init_rand(s.E * s.d, 0.02f); ly.w_gate.init(s.ctx, s.E, s.d, s.E, 0, 0, t); free(t);
                s.ctx.alloc_buf(&ly.b_gate, (VkDeviceSize)s.E * 4ULL);
                s.ctx.begin(); s.ctx.zero(&ly.b_gate, s.E); s.ctx.end_and_wait();
                size_t en = (size_t)s.d_ff_e * s.d;
                float* t1 = (float*)malloc((size_t)s.E * en * 4u);
                float* t3 = (float*)malloc((size_t)s.E * en * 4u);
                float* t2 = (float*)malloc((size_t)s.E * en * 4u);
                for (uint32_t e = 0; e < s.E; e++) {
                    for (size_t i = 0; i < en; i++) t1[(size_t)e * en + i] = vk_rand_u(&s.rng, 0.02f);
                    for (size_t i = 0; i < en; i++) t3[(size_t)e * en + i] = vk_rand_u(&s.rng, 0.02f);
                    for (size_t i = 0; i < en; i++) t2[(size_t)e * en + i] = vk_rand_u(&s.rng, ws);
                }
                ly.ew1_all.init(s.ctx, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.persist_exp_w16 ? 1 : 0, s.muon_mode != 0, t1, s.persist_exp_w16 ? 1 : 0);
                ly.ew3_all.init(s.ctx, s.E * s.d_ff_e, s.d, s.E * s.d_ff_e, s.persist_exp_w16 ? 1 : 0, s.muon_mode != 0, t3, s.persist_exp_w16 ? 1 : 0);
                ly.ew2_all.init(s.ctx, s.E * s.d, s.d_ff_e, s.E * s.d, s.persist_exp_w16 ? 1 : 0, s.muon_mode != 0, t2, s.persist_exp_w16 ? 1 : 0);
                free(t1); free(t3); free(t2);
            }
        }
        if (ly.is_moe) {
            s.ctx.alloc_buf(&ly.true_counts, (VkDeviceSize)s.E * 4ULL);
            s.ctx.alloc_buf(&ly.moe_mb_counts, (VkDeviceSize)s.E * 4ULL);
            s.ctx.alloc_buf(&ly.moe_topk_meta, (VkDeviceSize)s.BS * s.K_moe * 4ULL * 4ULL);
            s.ctx.alloc_buf(&ly.moe_slot_tok, (VkDeviceSize)s.EC * 4ULL);
            s.ctx.begin(); s.ctx.zero(&ly.true_counts, s.E); s.ctx.zero(&ly.moe_mb_counts, s.E); s.ctx.end_and_wait();
        }
        bool layer_ckpt = (s.use_grad_ckpt && (l < s.L - s.sac_full_n));
        if (!s.use_attnres || !layer_ckpt) s.ctx.alloc_buf(&ly.x_in, (VkDeviceSize)s.BS * s.d * 4ULL);
        if (s.use_attnres && (!layer_ckpt || s.ar_hp_att[l] != 0u)) s.ctx.alloc_buf(&ly.ar_p_att, (VkDeviceSize)s.BS * s.d * 4ULL);
        if (!layer_ckpt) {
            ly.use_sac = false;
            ly.act.alloc(s.ctx, s.BS, s.d, s.qdim, s.kvdim, s.nh, s.n_kv, l_dff, s.use_qknorm, s.use_attnres, false,
                         ly.is_moe, s.EC, s.d_ff_e);
        } else {
            ly.use_sac = true;
            s.ctx.alloc_buf(&ly.sac_ao_f16, (VkDeviceSize)s.BS * s.qdim * 2ULL);
            s.ctx.alloc_buf(&ly.sac_lse, (VkDeviceSize)s.BS * s.nh * 4ULL);
        }
    }
    if (init_m) sil_model_free(init_m);
    return true;
}

#endif
