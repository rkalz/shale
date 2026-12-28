#include "backends/d3d12_pc/d3d12_pc_train_internal.h"

extern "C" SilModel* d3d12_pc_train_model(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                                          const SilTrainOpts* opts, const char* kernel_dir) {
    if (!cfg || !opts) return nullptr;
    const bool sft_ok = (opts->sft_mode && opts->sft_in && opts->sft_tgt && opts->sft_n_seqs > 0);
    if (!sft_ok && (!tokens || n_tokens < (size_t)opts->seq_len + 1u)) return nullptr;

    TrCtx ctx;
    if (!ctx.init(0, kernel_dir)) return nullptr;

    const uint32_t B = (uint32_t)(opts->batch_size > 0 ? opts->batch_size : 4);
    const uint32_t S = (uint32_t)(opts->seq_len > 0 ? opts->seq_len : 64);
    const uint32_t BS = B * S;
    const uint32_t d = (uint32_t)cfg->d_model;
    const uint32_t V = (uint32_t)cfg->vocab_size;
    const uint32_t nh = (uint32_t)cfg->n_heads;
    const uint32_t n_kv = (uint32_t)cfg->n_kv_heads;
    const uint32_t hd = (uint32_t)cfg->head_dim;
    const uint32_t qdim = nh * hd;
    const uint32_t kvdim = n_kv * hd;
    const uint32_t dff = (uint32_t)cfg->d_ff;
    const uint32_t L = (uint32_t)cfg->n_layers;
    const int ga = (opts->grad_accum > 0) ? opts->grad_accum : 1;
    const int tied = cfg->tied_embeddings ? 1 : 0;

    SilModel* init_m = nullptr;
    if (opts->init_path && opts->init_path[0]) {
        init_m = sil_model_load(opts->init_path);
        if (!init_m) {
            fprintf(stderr, "[TRAIN] Failed to load --init-from model: %s\n", opts->init_path);
            return nullptr;
        }
        if (init_m->cfg.quant_type != SIL_QUANT_FP32 ||
            init_m->cfg.vocab_size != cfg->vocab_size ||
            init_m->cfg.d_model != cfg->d_model ||
            init_m->cfg.n_layers != cfg->n_layers ||
            init_m->cfg.n_heads != cfg->n_heads ||
            init_m->cfg.n_kv_heads != cfg->n_kv_heads ||
            init_m->cfg.head_dim != cfg->head_dim ||
            init_m->cfg.d_ff != cfg->d_ff) {
            fprintf(stderr, "[TRAIN] --init-from model shape/quant mismatch (must be matching FP32).\n");
            sil_model_free(init_m);
            return nullptr;
        }
        printf("[TRAIN] Initialized weights from %s\n", opts->init_path);
    }

    uint32_t rng = opts->seed ? opts->seed : 1337u;
    auto init_rand = [&](uint32_t n, float sc) {
        float* buf = (float*)malloc((size_t)n * sizeof(float));
        for (uint32_t i = 0; i < n; i++) buf[i] = rand_normalish(&rng, sc);
        return buf;
    };
    auto init_ones = [&](uint32_t n) {
        float* buf = (float*)malloc((size_t)n * sizeof(float));
        for (uint32_t i = 0; i < n; i++) buf[i] = 1.0f;
        return buf;
    };

    /* Parameters */
    ParamTensor p_emb, p_rms_f, p_lm;
    if (init_m) {
        p_emb.init(ctx, V, d, 0, init_m->token_emb);
        p_rms_f.init(ctx, 1, d, 0, init_m->rms_final);
        if (!tied) p_lm.init(ctx, V, d, 0, init_m->lm_head.f32);
    } else {
        { float* t = init_rand(V * d, 0.02f); p_emb.init(ctx, V, d, 0, t); free(t); }
        { float* t = init_ones(d); p_rms_f.init(ctx, 1, d, 0, t); free(t); }
        if (!tied) { float* t = init_rand(V * d, 0.02f); p_lm.init(ctx, V, d, 0, t); free(t); }
    }
    ParamTensor* lm_ptr = tied ? &p_emb : &p_lm;

    TrLayer* layers = new TrLayer[L];
    float ws = 0.02f / sqrtf((float)L);
    for (uint32_t l = 0; l < L; l++) {
        TrLayer& ly = layers[l];
        if (init_m) {
            const SilLayer* il = &init_m->layers[l];
            ly.rms_att.init(ctx, 1, d, 0, il->rms_att);
            ly.rms_ffn.init(ctx, 1, d, 0, il->rms_ffn);
            ly.wq.init(ctx, qdim, d, 1, il->wq.f32);
            ly.wk.init(ctx, kvdim, d, 1, il->wk.f32);
            ly.wv.init(ctx, kvdim, d, 1, il->wv.f32);
            ly.wo.init(ctx, d, qdim, 1, il->wo.f32);
            ly.w1.init(ctx, dff, d, 1, il->w1.f32);
            ly.w3.init(ctx, dff, d, 1, il->w3.f32);
            ly.w2.init(ctx, d, dff, 1, il->w2.f32);
        } else {
            float* t;
            t = init_ones(d); ly.rms_att.init(ctx, 1, d, 0, t); free(t);
            t = init_ones(d); ly.rms_ffn.init(ctx, 1, d, 0, t); free(t);
            t = init_rand(qdim * d, 0.02f); ly.wq.init(ctx, qdim, d, 1, t); free(t);
            t = init_rand(kvdim * d, 0.02f); ly.wk.init(ctx, kvdim, d, 1, t); free(t);
            t = init_rand(kvdim * d, 0.02f); ly.wv.init(ctx, kvdim, d, 1, t); free(t);
            t = init_rand(d * qdim, ws); ly.wo.init(ctx, d, qdim, 1, t); free(t);
            t = init_rand(dff * d, 0.02f); ly.w1.init(ctx, dff, d, 1, t); free(t);
            t = init_rand(dff * d, 0.02f); ly.w3.init(ctx, dff, d, 1, t); free(t);
            t = init_rand(d * dff, ws); ly.w2.init(ctx, d, dff, 1, t); free(t);
        }

        ctx.alloc_buf(&ly.x_in, (uint64_t)BS * d * 4);
        ctx.alloc_buf(&ly.xn_att, (uint64_t)BS * d * 4);
        ctx.alloc_buf(&ly.inv_att, (uint64_t)BS * 4);
        ctx.alloc_buf(&ly.q, (uint64_t)BS * qdim * 4);
        ctx.alloc_buf(&ly.k, (uint64_t)BS * kvdim * 4);
        ctx.alloc_buf(&ly.v, (uint64_t)BS * kvdim * 4);
        ctx.alloc_buf(&ly.ao, (uint64_t)BS * qdim * 4);
        ctx.alloc_buf(&ly.attn_out, (uint64_t)BS * d * 4);
        ctx.alloc_buf(&ly.lse, (uint64_t)BS * nh * 4);
        ctx.alloc_buf(&ly.dvec, (uint64_t)BS * nh * 4);
        ctx.alloc_buf(&ly.x_mid, (uint64_t)BS * d * 4);
        ctx.alloc_buf(&ly.xn_ffn, (uint64_t)BS * d * 4);
        ctx.alloc_buf(&ly.inv_ffn, (uint64_t)BS * 4);
        ctx.alloc_buf(&ly.g_out, (uint64_t)BS * dff * 4);
        ctx.alloc_buf(&ly.u_out, (uint64_t)BS * dff * 4);
        ctx.alloc_buf(&ly.ffn_act, (uint64_t)BS * dff * 4);
    }
    if (init_m) { sil_model_free(init_m); init_m = nullptr; }

    /* Shared activations & grads */
    TrBuf x_f, inv_f, logits, dlogits, losses, d_in, d_tmp, d_q, d_k, d_v, d_ao, d_g, d_u, d_ffn, ids_in, ids_tgt, gnorm_sq;
    TrBuf rope_cos, rope_sin;
    ctx.alloc_buf(&x_f, (uint64_t)BS * d * 4);
    ctx.alloc_buf(&inv_f, (uint64_t)BS * 4);
    ctx.alloc_buf(&logits, (uint64_t)BS * V * 4);
    ctx.alloc_buf(&dlogits, (uint64_t)BS * V * 4);
    ctx.alloc_buf(&losses, (uint64_t)BS * 4);
    ctx.alloc_buf(&d_in, (uint64_t)BS * d * 4);
    ctx.alloc_buf(&d_tmp, (uint64_t)BS * d * 4);
    ctx.alloc_buf(&d_q, (uint64_t)BS * qdim * 4);
    ctx.alloc_buf(&d_k, (uint64_t)BS * kvdim * 4);
    ctx.alloc_buf(&d_v, (uint64_t)BS * kvdim * 4);
    ctx.alloc_buf(&d_ao, (uint64_t)BS * qdim * 4);
    ctx.alloc_buf(&d_g, (uint64_t)BS * dff * 4);
    ctx.alloc_buf(&d_u, (uint64_t)BS * dff * 4);
    ctx.alloc_buf(&d_ffn, (uint64_t)BS * dff * 4);
    ctx.alloc_buf(&ids_in, (uint64_t)BS * 4);
    ctx.alloc_buf(&ids_tgt, (uint64_t)BS * 4);
    ctx.alloc_buf(&gnorm_sq, 256);

    ctx.ensure_up((uint64_t)BS * 8ULL);
    ctx.ensure_rb((uint64_t)(BS + 4u) * 4ULL);

    size_t rsz = (size_t)S * (hd / 2u);
    float* rcos = (float*)malloc(rsz * 4);
    float* rsin = (float*)malloc(rsz * 4);
    sil_layer_rope_build_tables(rcos, rsin, (int32_t)S, (int32_t)hd, cfg->rope_theta);
    ctx.alloc_buf(&rope_cos, rsz * 4); ctx.upload(&rope_cos, rcos, rsz * 4);
    ctx.alloc_buf(&rope_sin, rsz * 4); ctx.upload(&rope_sin, rsin, rsz * 4);
    free(rcos); free(rsin);

    int32_t* eval_toks = nullptr;
    size_t eval_n = 0;
    if (opts->eval_every > 0 && opts->corpus_path && opts->bpe && !sft_ok) {
        eval_toks = load_eval_tail_tokens(opts->bpe, opts->corpus_path, (size_t)S + 1u, &eval_n);
        if (eval_toks) printf("[EVAL] Loaded %zu held-out validation tokens from %s\n", eval_n, opts->corpus_path);
    }

    int32_t* h_in = (int32_t*)malloc((size_t)BS * 4);
    int32_t* h_tgt = (int32_t*)malloc((size_t)BS * 4);
    float* h_loss = (float*)malloc((size_t)BS * 4);

    double t_start = sil_now_sec();
    float last_loss = 0.0f;

    for (int step = 1; step <= opts->steps; step++) {
        int qat = (opts->qat_t158 && step > opts->qat_after) ? 1 : 0;
        double step_loss = 0.0;
        float sq_sum = 0.0f;

        for (int g = 0; g < ga; g++) {
            uint32_t valid_cnt = 0;
            if (sft_ok) {
                for (uint32_t b = 0; b < B; b++) {
                    size_t si = (size_t)(xorshift32(&rng) % (uint32_t)opts->sft_n_seqs);
                    const int32_t* si_row = opts->sft_in + si * (size_t)S;
                    const int32_t* st_row = opts->sft_tgt + si * (size_t)S;
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = si_row[s];
                        int32_t tt = st_row[s];
                        h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        if (tt >= 0 && (uint32_t)tt < V) {
                            h_tgt[b * S + s] = tt;
                            valid_cnt++;
                        } else {
                            h_tgt[b * S + s] = -1;
                        }
                    }
                }
            } else {
                size_t max_off = n_tokens - (size_t)S - 1u;
                for (uint32_t b = 0; b < B; b++) {
                    size_t off = (max_off > 0) ? (size_t)(xorshift32(&rng) % (uint32_t)(max_off + 1u)) : 0u;
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = tokens[off + s];
                        int32_t tt = tokens[off + s + 1u];
                        h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        h_tgt[b * S + s] = (tt >= 0 && (uint32_t)tt < V) ? tt : 0;
                        valid_cnt++;
                    }
                }
            }

            /* Stage both input IDs and targets into a single mapped upload buffer */
            uint8_t* up_b = (uint8_t*)ctx.stage_up_ptr;
            memcpy(up_b, h_in, (size_t)BS * 4u);
            memcpy(up_b + (size_t)BS * 4u, h_tgt, (size_t)BS * 4u);

            ctx.begin();
            if (g == 0) {
                ctx.zero(&p_emb.g, p_emb.n);
                ctx.zero(&p_rms_f.g, p_rms_f.n);
                if (!tied) ctx.zero(&p_lm.g, p_lm.n);
                for (uint32_t l = 0; l < L; l++) {
                    TrLayer& ly = layers[l];
                    ctx.zero(&ly.rms_att.g, ly.rms_att.n);
                    ctx.zero(&ly.rms_ffn.g, ly.rms_ffn.n);
                    ctx.zero(&ly.wq.g, ly.wq.n); ctx.zero(&ly.wk.g, ly.wk.n);
                    ctx.zero(&ly.wv.g, ly.wv.n); ctx.zero(&ly.wo.g, ly.wo.n);
                    ctx.zero(&ly.w1.g, ly.w1.n); ctx.zero(&ly.w3.g, ly.w3.n); ctx.zero(&ly.w2.g, ly.w2.n);
                }
                if (qat) {
                    for (uint32_t l = 0; l < L; l++) {
                        TrLayer& ly = layers[l];
                        ctx.ste(&ly.wq.w, &ly.wq.wq, ly.wq.rows, ly.wq.cols);
                        ctx.ste(&ly.wk.w, &ly.wk.wq, ly.wk.rows, ly.wk.cols);
                        ctx.ste(&ly.wv.w, &ly.wv.wq, ly.wv.rows, ly.wv.cols);
                        ctx.ste(&ly.wo.w, &ly.wo.wq, ly.wo.rows, ly.wo.cols);
                        ctx.ste(&ly.w1.w, &ly.w1.wq, ly.w1.rows, ly.w1.cols);
                        ctx.ste(&ly.w3.w, &ly.w3.wq, ly.w3.rows, ly.w3.cols);
                        ctx.ste(&ly.w2.w, &ly.w2.wq, ly.w2.rows, ly.w2.cols);
                    }
                }
            }

            ctx.cl->CopyBufferRegion(ids_in.res, 0, ctx.stage_up, 0, (uint64_t)BS * 4ULL);
            ctx.cl->CopyBufferRegion(ids_tgt.res, 0, ctx.stage_up, (uint64_t)BS * 4ULL, (uint64_t)BS * 4ULL);
            ctx.bar_transition(ids_in.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            ctx.bar_transition(ids_tgt.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            /* Forward */
            d3d12_tr_record_fwd(ctx, cfg, layers, p_emb, p_rms_f, lm_ptr,
                                ids_in, rope_cos, rope_sin, x_f, d_tmp, inv_f, logits,
                                B, S, BS, L, d, V, nh, n_kv, hd, qdim, kvdim, dff, qat);

            /* Cross-entropy */
            ctx.cl->SetPipelineState(ctx.pso_ce);
            float ce_scale = (valid_cnt > 0u) ? (1.0f / (float)(valid_cnt * (uint32_t)ga)) : 0.0f;
            uint32_t cce[16] = { BS, V, as_u32_tr(ce_scale), 1u }; ctx.pc(cce);
            ctx.srv(0, logits.va); ctx.srv(1, ids_tgt.va);
            ctx.uav(0, dlogits.va); ctx.uav(1, losses.va);
            ctx.cl->Dispatch(BS, 1, 1); ctx.bar();

            /* Backward LM head & final RMSNorm */
            ctx.sgemm(&dlogits, &d_tmp, &lm_ptr->g, V, d, BS, 2, 1);
            ctx.sgemm(&dlogits, &lm_ptr->w, &d_in, BS, d, V, 0, 0);
            ctx.rms_bwd(&d_in, &x_f, &p_rms_f.w, &inv_f, &d_tmp, &p_rms_f.g, BS, d, 0);
            ctx.cl->CopyResource(d_in.res, d_tmp.res); ctx.bar();

            for (int32_t l = (int32_t)L - 1; l >= 0; l--) {
                TrLayer& ly = layers[l];
                /* FFN backward */
                ctx.sgemm(&d_in, &ly.ffn_act, &ly.w2.g, d, dff, BS, 2, 1);
                ctx.sgemm(&d_in, ly.w2.fwd_w(qat), &d_ffn, BS, dff, d, 0, 0);

                ctx.cl->SetPipelineState(ctx.pso_glu_b);
                uint32_t cgb[16] = { BS * dff }; ctx.pc(cgb);
                ctx.srv(0, d_ffn.va); ctx.srv(1, ly.g_out.va); ctx.srv(2, ly.u_out.va);
                ctx.uav(0, d_g.va); ctx.uav(1, d_u.va);
                ctx.cl->Dispatch((BS * dff + 255u) / 256u, 1, 1); ctx.bar();

                ctx.sgemm(&d_g, &ly.xn_ffn, &ly.w1.g, dff, d, BS, 2, 1);
                ctx.sgemm(&d_u, &ly.xn_ffn, &ly.w3.g, dff, d, BS, 2, 1);
                ctx.sgemm(&d_g, ly.w1.fwd_w(qat), &d_tmp, BS, d, dff, 0, 0);
                ctx.sgemm(&d_u, ly.w3.fwd_w(qat), &d_tmp, BS, d, dff, 0, 1);
                ctx.rms_bwd(&d_tmp, &ly.x_mid, &ly.rms_ffn.w, &ly.inv_ffn, &d_in, &ly.rms_ffn.g, BS, d, 1);

                /* Attention backward */
                ctx.sgemm(&d_in, &ly.ao, &ly.wo.g, d, qdim, BS, 2, 1);
                ctx.sgemm(&d_in, ly.wo.fwd_w(qat), &d_ao, BS, qdim, d, 0, 0);

                uint32_t ca[16] = { B, S, nh, n_kv, hd };
                ctx.cl->SetPipelineState(ctx.pso_attn_dq); ctx.pc(ca);
                ctx.srv(0, ly.q.va); ctx.srv(1, ly.k.va); ctx.srv(2, ly.v.va);
                ctx.srv(3, ly.ao.va); ctx.srv(4, d_ao.va); ctx.srv(5, ly.lse.va);
                ctx.uav(0, d_q.va); ctx.uav(1, ly.dvec.va);
                ctx.cl->Dispatch(S, nh, B); ctx.bar();

                ctx.cl->SetPipelineState(ctx.pso_attn_dkv); ctx.pc(ca);
                ctx.srv(0, ly.q.va); ctx.srv(1, ly.k.va); ctx.srv(2, ly.v.va);
                ctx.srv(3, d_ao.va); ctx.srv(4, ly.lse.va); ctx.srv(5, ly.dvec.va);
                ctx.uav(0, d_k.va); ctx.uav(1, d_v.va);
                ctx.cl->Dispatch(S, n_kv, B); ctx.bar();

                ctx.rope(&d_q, &rope_cos, &rope_sin, BS, S, nh, hd, 1);
                ctx.rope(&d_k, &rope_cos, &rope_sin, BS, S, n_kv, hd, 1);

                ctx.sgemm(&d_q, &ly.xn_att, &ly.wq.g, qdim, d, BS, 2, 1);
                ctx.sgemm(&d_k, &ly.xn_att, &ly.wk.g, kvdim, d, BS, 2, 1);
                ctx.sgemm(&d_v, &ly.xn_att, &ly.wv.g, kvdim, d, BS, 2, 1);
                ctx.sgemm(&d_q, ly.wq.fwd_w(qat), &d_tmp, BS, d, qdim, 0, 0);
                ctx.sgemm(&d_k, ly.wk.fwd_w(qat), &d_tmp, BS, d, kvdim, 0, 1);
                ctx.sgemm(&d_v, ly.wv.fwd_w(qat), &d_tmp, BS, d, kvdim, 0, 1);
                ctx.rms_bwd(&d_tmp, &ly.x_in, &ly.rms_att.w, &ly.inv_att, &d_in, &ly.rms_att.g, BS, d, 1);
            }

            ctx.cl->SetPipelineState(ctx.pso_emb_b);
            uint32_t ceb[16] = { BS, d }; ctx.pc(ceb);
            ctx.srv(0, d_in.va); ctx.srv(1, ids_in.va); ctx.uav(0, p_emb.g.va);
            ctx.cl->Dispatch(BS, 1, 1); ctx.bar();

            ctx.bar_transition(losses.res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            ctx.cl->CopyBufferRegion(ctx.stage_rb, 0, losses.res, 0, (uint64_t)BS * 4ULL);

            if (g == ga - 1) {
                ctx.zero(&gnorm_sq, 1);
                ctx.gnorm(&p_emb.g, &gnorm_sq, p_emb.n);
                ctx.gnorm(&p_rms_f.g, &gnorm_sq, p_rms_f.n);
                if (!tied) ctx.gnorm(&p_lm.g, &gnorm_sq, p_lm.n);
                for (uint32_t l = 0; l < L; l++) {
                    TrLayer& ly = layers[l];
                    ctx.gnorm(&ly.rms_att.g, &gnorm_sq, ly.rms_att.n);
                    ctx.gnorm(&ly.rms_ffn.g, &gnorm_sq, ly.rms_ffn.n);
                    ctx.gnorm(&ly.wq.g, &gnorm_sq, ly.wq.n); ctx.gnorm(&ly.wk.g, &gnorm_sq, ly.wk.n);
                    ctx.gnorm(&ly.wv.g, &gnorm_sq, ly.wv.n); ctx.gnorm(&ly.wo.g, &gnorm_sq, ly.wo.n);
                    ctx.gnorm(&ly.w1.g, &gnorm_sq, ly.w1.n); ctx.gnorm(&ly.w3.g, &gnorm_sq, ly.w3.n); ctx.gnorm(&ly.w2.g, &gnorm_sq, ly.w2.n);
                }
                ctx.bar_transition(gnorm_sq.res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                ctx.cl->CopyBufferRegion(ctx.stage_rb, (uint64_t)BS * 4ULL, gnorm_sq.res, 0, 4ULL);
            }
            ctx.end_and_wait();

            /* Single map readback for losses (and gnorm_sq on last microbatch) */
            void* rp = nullptr;
            SIZE_T read_sz = (g == ga - 1) ? ((SIZE_T)(BS + 1u) * 4u) : ((SIZE_T)BS * 4u);
            D3D12_RANGE rr = { 0, read_sz };
            if (SUCCEEDED(ctx.stage_rb->Map(0, &rr, &rp))) {
                memcpy(h_loss, rp, (size_t)BS * 4u);
                if (g == ga - 1) memcpy(&sq_sum, (const uint8_t*)rp + (size_t)BS * 4u, 4u);
                D3D12_RANGE wr = { 0, 0 };
                ctx.stage_rb->Unmap(0, &wr);
            }
            double ml = 0.0;
            for (uint32_t i = 0; i < BS; i++) ml += h_loss[i];
            step_loss += (valid_cnt > 0u) ? (ml / (double)valid_cnt) : 0.0;
        }
        last_loss = (float)(step_loss / (double)ga);

        float norm = sqrtf(sq_sum);
        float clip = (opts->grad_clip > 0.0f) ? opts->grad_clip : 1.0f;
        float gscale = (norm > clip) ? (clip / (norm + 1e-6f)) : 1.0f;

        /* LR schedule (WSD or cosine) */
        float lr = opts->lr > 0.0f ? opts->lr : 1e-3f;
        float min_lr = opts->min_lr > 0.0f ? opts->min_lr : lr * 0.1f;
        if (opts->steps > 1) {
            float prog = (float)(step - 1) / (float)(opts->steps - 1);
            if (opts->lr_sched == 0) {
                lr = min_lr + 0.5f * (lr - min_lr) * (1.0f + cosf(3.14159265f * prog));
            } else if (prog > 0.8f) {
                float dp = (prog - 0.8f) / 0.2f;
                lr = lr + (min_lr - lr) * dp;
            }
        }
        float bc1 = 1.0f - powf(0.9f, (float)step);
        float bc2 = 1.0f - powf(0.95f, (float)step);

        ctx.begin();
        ctx.adamw(&p_emb.w, &p_emb.m, &p_emb.v, &p_emb.g, p_emb.n, lr, 0.0f, bc1, bc2, gscale);
        ctx.adamw(&p_rms_f.w, &p_rms_f.m, &p_rms_f.v, &p_rms_f.g, p_rms_f.n, lr, 0.0f, bc1, bc2, gscale);
        if (!tied) ctx.adamw(&p_lm.w, &p_lm.m, &p_lm.v, &p_lm.g, p_lm.n, lr, opts->weight_decay, bc1, bc2, gscale);
        for (uint32_t l = 0; l < L; l++) {
            TrLayer& ly = layers[l];
            ctx.adamw(&ly.rms_att.w, &ly.rms_att.m, &ly.rms_att.v, &ly.rms_att.g, ly.rms_att.n, lr, 0.0f, bc1, bc2, gscale);
            ctx.adamw(&ly.rms_ffn.w, &ly.rms_ffn.m, &ly.rms_ffn.v, &ly.rms_ffn.g, ly.rms_ffn.n, lr, 0.0f, bc1, bc2, gscale);
            ctx.adamw(&ly.wq.w, &ly.wq.m, &ly.wq.v, &ly.wq.g, ly.wq.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.wk.w, &ly.wk.m, &ly.wk.v, &ly.wk.g, ly.wk.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.wv.w, &ly.wv.m, &ly.wv.v, &ly.wv.g, ly.wv.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.wo.w, &ly.wo.m, &ly.wo.v, &ly.wo.g, ly.wo.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.w1.w, &ly.w1.m, &ly.w1.v, &ly.w1.g, ly.w1.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.w3.w, &ly.w3.m, &ly.w3.v, &ly.w3.g, ly.w3.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.w2.w, &ly.w2.m, &ly.w2.v, &ly.w2.g, ly.w2.n, lr, opts->weight_decay, bc1, bc2, gscale);
        }
        ctx.end_and_wait();

        if (step == 1 || step == opts->steps || (step % 10 == 0)) {
            double dt = sil_now_sec() - t_start;
            double tok_s = ((double)step * BS * ga) / (dt > 1e-6 ? dt : 1e-6);
            printf("  [TRAIN] step %4d/%4d | loss=%.4f | lr=%.5f | %.1f tok/s | qat=%d\n",
                   step, opts->steps, last_loss, lr, tok_s, qat);
        }

        if (eval_toks && opts->eval_every > 0 && ((step % opts->eval_every == 0) || step == opts->steps)) {
            int n_eb = (int)((eval_n - 1u) / BS);
            if (n_eb < 1) n_eb = 1;
            if (n_eb > 16) n_eb = 16;
            double ev_sum = 0.0;
            uint32_t ev_cnt = 0;
            for (int eb = 0; eb < n_eb; eb++) {
                size_t eoff = ((size_t)eb * (size_t)BS) % (eval_n - (size_t)S - 1u);
                for (uint32_t b = 0; b < B; b++) {
                    size_t boff = (eoff + (size_t)b * S) % (eval_n - (size_t)S - 1u);
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = eval_toks[boff + s];
                        int32_t tt = eval_toks[boff + s + 1u];
                        h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        h_tgt[b * S + s] = (tt >= 0 && (uint32_t)tt < V) ? tt : 0;
                    }
                }
                uint8_t* up_b = (uint8_t*)ctx.stage_up_ptr;
                memcpy(up_b, h_in, (size_t)BS * 4u);
                memcpy(up_b + (size_t)BS * 4u, h_tgt, (size_t)BS * 4u);

                ctx.begin();
                ctx.cl->CopyBufferRegion(ids_in.res, 0, ctx.stage_up, 0, (uint64_t)BS * 4ULL);
                ctx.cl->CopyBufferRegion(ids_tgt.res, 0, ctx.stage_up, (uint64_t)BS * 4ULL, (uint64_t)BS * 4ULL);
                ctx.bar_transition(ids_in.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                ctx.bar_transition(ids_tgt.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                d3d12_tr_record_fwd(ctx, cfg, layers, p_emb, p_rms_f, lm_ptr,
                                    ids_in, rope_cos, rope_sin, x_f, d_tmp, inv_f, logits,
                                    B, S, BS, L, d, V, nh, n_kv, hd, qdim, kvdim, dff, qat);

                ctx.cl->SetPipelineState(ctx.pso_ce);
                uint32_t cce[16] = { BS, V, as_u32_tr(0.0f), 0u }; ctx.pc(cce);
                ctx.srv(0, logits.va); ctx.srv(1, ids_tgt.va);
                ctx.uav(0, dlogits.va); ctx.uav(1, losses.va);
                ctx.cl->Dispatch(BS, 1, 1); ctx.bar();
                ctx.bar_transition(losses.res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                ctx.cl->CopyBufferRegion(ctx.stage_rb, 0, losses.res, 0, (uint64_t)BS * 4ULL);
                ctx.end_and_wait();

                void* rp = nullptr;
                D3D12_RANGE rr = { 0, (SIZE_T)BS * 4u };
                if (SUCCEEDED(ctx.stage_rb->Map(0, &rr, &rp))) {
                    memcpy(h_loss, rp, (size_t)BS * 4u);
                    D3D12_RANGE wr = { 0, 0 };
                    ctx.stage_rb->Unmap(0, &wr);
                }
                for (uint32_t i = 0; i < BS; i++) { ev_sum += h_loss[i]; ev_cnt++; }
            }
            float val_loss = (ev_cnt > 0u) ? (float)(ev_sum / (double)ev_cnt) : 0.0f;
            printf("  [EVAL]  step %4d/%4d | val_loss=%.4f | val_ppl=%.2f (%d batches)\n",
                   step, opts->steps, val_loss, expf(val_loss), n_eb);
        }

        if (opts->ckpt_every > 0 && opts->out_prefix && (step % opts->ckpt_every == 0) && step < opts->steps) {
            SilModel* ck = export_d3d12_fp32_model(ctx, cfg, tied, p_emb, p_rms_f, p_lm, layers);
            if (ck) {
                char ctmp[512], cdst[512];
                snprintf(ctmp, sizeof(ctmp), "%s_ckpt_fp32.sil.tmp", opts->out_prefix);
                snprintf(cdst, sizeof(cdst), "%s_ckpt_fp32.sil", opts->out_prefix);
                if (sil_model_save(ck, ctmp) == 0 && sil_atomic_replace_file(ctmp, cdst) == 0) {
                    printf("  [CKPT]  Saved %s (step %d)\n", cdst, step);
                }
                sil_model_free(ck);
            }
        }
    }

    SilModel* out = export_d3d12_fp32_model(ctx, cfg, tied, p_emb, p_rms_f, p_lm, layers);

    if (eval_toks) free(eval_toks);
    free(h_in); free(h_tgt); free(h_loss);
    p_emb.release(); p_rms_f.release();
    if (!tied) p_lm.release();
    for (uint32_t l = 0; l < L; l++) layers[l].release();
    delete[] layers;
    x_f.release(); inv_f.release(); logits.release(); dlogits.release(); losses.release();
    d_in.release(); d_tmp.release(); d_q.release(); d_k.release(); d_v.release();
    d_ao.release(); d_g.release(); d_u.release(); d_ffn.release();
    ids_in.release(); ids_tgt.release(); gnorm_sq.release();
    rope_cos.release(); rope_sin.release();
    return out;
}
