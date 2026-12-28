#include "train/train_internal.h"

#if SIL_HAVE_OPENCL

SilModel* train_model_gt740m(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                             const SilTrainOpts* opts, const char* kernel_dir) {
    TrainOcl ocl;
    if (train_init_ocl(&ocl, kernel_dir, opts->profile_gpu, 0) != 0) return NULL;

    SilConfig fcfg = *cfg;
    fcfg.quant_type = SIL_QUANT_FP32;
    SilModel* m = sil_model_create_synthetic(&fcfg, opts->seed);

    /* Optional warm-start from FP32 .sil model (fresh Adam m=0, v=0) */
    if (!opts->resume_path && opts->init_path) {
        SilModel* im = sil_model_load(opts->init_path);
        if (!im || im->cfg.quant_type != SIL_QUANT_FP32 ||
            im->cfg.vocab_size != fcfg.vocab_size || im->cfg.d_model != fcfg.d_model ||
            im->cfg.n_layers != fcfg.n_layers || im->cfg.d_ff != fcfg.d_ff) {
            fprintf(stderr, "[TRAIN] --init-from model missing or config mismatch: %s\n", opts->init_path);
            if (im) sil_model_free(im);
            sil_model_free(m);
            train_free_ocl(&ocl);
            return NULL;
        }
        memcpy(m->token_emb, im->token_emb, (size_t)fcfg.vocab_size * fcfg.d_model * sizeof(float));
        memcpy(m->lm_head.f32, im->token_emb, (size_t)fcfg.vocab_size * fcfg.d_model * sizeof(float));
        memcpy(m->rms_final, im->rms_final, (size_t)fcfg.d_model * sizeof(float));
        for (int l = 0; l < fcfg.n_layers; l++) {
            const SilLayer* src = &im->layers[l];
            SilLayer* dst = &m->layers[l];
            memcpy(dst->rms_att, src->rms_att, (size_t)fcfg.d_model * sizeof(float));
            memcpy(dst->rms_ffn, src->rms_ffn, (size_t)fcfg.d_model * sizeof(float));
            if (fcfg.use_subln && im->cfg.use_subln) {
                memcpy(dst->rms_sub_att, src->rms_sub_att, (size_t)(fcfg.n_heads * fcfg.head_dim) * sizeof(float));
                memcpy(dst->rms_sub_ffn, src->rms_sub_ffn, (size_t)fcfg.d_ff * sizeof(float));
            }
            memcpy(dst->wq.f32, src->wq.f32, src->wq.q_bytes);
            memcpy(dst->wk.f32, src->wk.f32, src->wk.q_bytes);
            memcpy(dst->wv.f32, src->wv.f32, src->wv.q_bytes);
            memcpy(dst->wo.f32, src->wo.f32, src->wo.q_bytes);
            memcpy(dst->w1.f32, src->w1.f32, src->w1.q_bytes);
            memcpy(dst->w3.f32, src->w3.f32, src->w3.q_bytes);
            memcpy(dst->w2.f32, src->w2.f32, src->w2.q_bytes);
        }
        printf("[TRAIN] Initialized weights from %s (fresh AdamW states)\n", opts->init_path);
        sil_model_free(im);
    }

    int B = opts->batch_size;
    if (opts->orpo_mode) {
        if (B < 2) B = 2;
        if (B & 1) B &= ~1;
    }
    int S = opts->seq_len;
    int N_tok = B * S;
    int d = fcfg.d_model;
    int q_dim = fcfg.n_heads * fcfg.head_dim;
    int d_ff = fcfg.d_ff;
    int L = fcfg.n_layers;
    int qat = opts->qat_t158;
    int subln = fcfg.use_subln;
    uint32_t arch_flags = fcfg.arch_flags;
    int grad_ckpt = opts->grad_ckpt;
    if (grad_ckpt && (arch_flags & SIL_FLAG_VRES)) {
        printf("[TRAIN] Disabling --grad-ckpt (incompatible with --vres)\n");
        grad_ckpt = 0;
    }

    TrainDevCtx nv;
    train_init_dev_ctx(&nv, &ocl, &fcfg, m, B, S, qat, 0, grad_ckpt);

    cl_mem d_partial  = train_buf_create_f32(ocl.ctx, (size_t)(2 + 11 * L + 8) * 8u, NULL);
    cl_mem d_scale_norm = train_buf_create_f32(ocl.ctx, 2, NULL);

    cl_mem d_mu_X = NULL, d_mu_X2 = NULL, d_mu_A = NULL, d_mu_A2 = NULL, d_mu_B = NULL, d_mu_inv = NULL;
    if (opts->use_muon) {
        size_t mu_elem = (size_t)d * (size_t)d;
        if ((size_t)d * (size_t)d_ff  > mu_elem) mu_elem = (size_t)d * (size_t)d_ff;
        if ((size_t)d * (size_t)q_dim > mu_elem) mu_elem = (size_t)d * (size_t)q_dim;
        int gmax = (d > q_dim) ? d : q_dim;
        size_t mu_gram = (size_t)gmax * (size_t)gmax;
        d_mu_X   = train_buf_create_f32(ocl.ctx, mu_elem, NULL);
        d_mu_X2  = train_buf_create_f32(ocl.ctx, mu_elem, NULL);
        d_mu_A   = train_buf_create_f32(ocl.ctx, mu_gram, NULL);
        d_mu_A2  = train_buf_create_f32(ocl.ctx, mu_gram, NULL);
        d_mu_B   = train_buf_create_f32(ocl.ctx, mu_gram, NULL);
        d_mu_inv = train_buf_create_f32(ocl.ctx, 1, NULL);
    }

    int grad_accum = (opts->grad_accum > 1) ? opts->grad_accum : 1;
    int32_t* h_in_all  = (int32_t*)malloc((size_t)grad_accum * N_tok * sizeof(int32_t));
    int32_t* h_tgt_all = (int32_t*)malloc((size_t)grad_accum * N_tok * sizeof(int32_t));
    int32_t* h_doc_all = (int32_t*)malloc((size_t)grad_accum * N_tok * sizeof(int32_t));
    int*     active_tgts_all = (int*)malloc((size_t)grad_accum * sizeof(int));

    size_t max_elems = nv.p_emb.elems;
    if ((size_t)d_ff * d > max_elems) max_elems = (size_t)d_ff * d;
    if ((size_t)q_dim * d > max_elems) max_elems = (size_t)q_dim * d;
    float* ckpt_stage = (float*)malloc(max_elems * sizeof(float));

    uint32_t rng = opts->seed ? opts->seed : 12345u;
    int start_step = 0;
    double best_val_loss = 1e30;
    double prior_elapsed = 0.0;
    int no_improve = 0;

    if (opts->resume_path) {
        if (train_load_checkpoint(opts->resume_path, &ocl, &fcfg, &start_step, &rng, &best_val_loss, &prior_elapsed,
                            &nv.p_emb, &nv.p_rms_final, nv.tlayers, ckpt_stage) != 0) {
            free(ckpt_stage); free(h_in_all); free(h_tgt_all); free(h_doc_all); free(active_tgts_all);
            train_free_dev_ctx(&nv);
            sil_model_free(m);
            train_free_ocl(&ocl);
            return NULL;
        }
    }

    /* Optional Dual-GPU asymmetric data-parallel setup (GT 740M + Intel HD 4000) */
    int dual_active = 0, dual_auto_bal = 0, dual_fp16 = 0, ga_i = 0, ga_nv = grad_accum;
    double ema_nv_mb = 0.0, ema_hd_mb = 0.0;
    int bal_cooldown = 0;
    TrainOcl ocl_i;
    TrainDevCtx hd;
    DualParamSlot* slots = NULL;
    int n_slots = 0;
    size_t pack_elems = 0, emb_q_pack_off = 0;
    float* h_pack = NULL;
    uint16_t* h_pack16 = NULL;
    cl_mem d_dw_rx = NULL, d_pack16_nv = NULL, d_pack16_hd = NULL;
    if (opts->dual_gpu) {
        if (grad_accum < 2 || subln || arch_flags != 0 || S > 256) {
            printf("[DUAL-GPU] Falling back to single GPU (requires grad_accum>=2, subln=0, flags=0, S<=256)\n");
        } else if (train_init_ocl_dev(&ocl_i, SIL_DEV_INTEL_GPU, kernel_dir, 0, 0) == 0) {
            if (opts->hd4000_ga > 0 && opts->hd4000_ga < grad_accum) {
                ga_i = opts->hd4000_ga;
                dual_auto_bal = 0;
            } else {
                ga_i = (grad_accum >= 8) ? ((grad_accum * 3) / 8)
                     : ((grad_accum >= 4) ? (grad_accum / 3) : 1);
                if (ga_i < 1) ga_i = 1;
                if (ga_i >= grad_accum) ga_i = grad_accum - 1;
                dual_auto_bal = (grad_accum >= 3) ? 1 : 0;
            }
            ga_nv = grad_accum - ga_i;
            train_init_dev_ctx(&hd, &ocl_i, &fcfg, m, B, S, qat, 1, grad_ckpt);
            n_slots = 2 + 9 * L;
            slots = (DualParamSlot*)malloc((size_t)n_slots * sizeof(DualParamSlot));
            int si = 0;
            slots[si++] = (DualParamSlot){ &nv.p_emb,       &hd.p_emb,       0, nv.p_emb.elems,       1, 0 };
            slots[si++] = (DualParamSlot){ &nv.p_rms_final, &hd.p_rms_final, 0, nv.p_rms_final.elems, 0, 1 };
            for (int l = 0; l < L; l++) {
                TrainLayer* NTL = &nv.tlayers[l], *HTL = &hd.tlayers[l];
                slots[si++] = (DualParamSlot){ &NTL->rms_att, &HTL->rms_att, 0, NTL->rms_att.elems, 0, 1 };
                slots[si++] = (DualParamSlot){ &NTL->rms_ffn, &HTL->rms_ffn, 0, NTL->rms_ffn.elems, 0, 1 };
                slots[si++] = (DualParamSlot){ &NTL->wq, &HTL->wq, 0, NTL->wq.elems, 0, 0 };
                slots[si++] = (DualParamSlot){ &NTL->wk, &HTL->wk, 0, NTL->wk.elems, 0, 0 };
                slots[si++] = (DualParamSlot){ &NTL->wv, &HTL->wv, 0, NTL->wv.elems, 0, 0 };
                slots[si++] = (DualParamSlot){ &NTL->wo, &HTL->wo, 0, NTL->wo.elems, 0, 0 };
                slots[si++] = (DualParamSlot){ &NTL->w1, &HTL->w1, 0, NTL->w1.elems, 0, 0 };
                slots[si++] = (DualParamSlot){ &NTL->w3, &HTL->w3, 0, NTL->w3.elems, 0, 0 };
                slots[si++] = (DualParamSlot){ &NTL->w2, &HTL->w2, 0, NTL->w2.elems, 0, 0 };
            }
            for (int s = 0; s < n_slots; s++) {
                slots[s].off = pack_elems;
                pack_elems += slots[s].elems;
            }
            if (qat) {
                emb_q_pack_off = pack_elems;
                pack_elems += nv.p_emb.elems;
            }
            if (opts->dual_fp16 && ocl.k_pack_f16 && ocl_i.k_pack_f16 && ocl_i.k_unpack_f16 && ocl.k_vec_add_f16) {
                cl_int err16 = 0;
                size_t pbytes16 = (max_elems * sizeof(uint16_t) > 64u) ? (max_elems * sizeof(uint16_t)) : 64u;
                h_pack16    = (uint16_t*)malloc(pack_elems * sizeof(uint16_t));
                d_pack16_nv = g_ocl.clCreateBuffer(ocl.ctx,   CL_MEM_READ_WRITE, pbytes16, NULL, &err16);
                d_pack16_hd = g_ocl.clCreateBuffer(ocl_i.ctx, CL_MEM_READ_WRITE, pbytes16, NULL, &err16);
                dual_fp16 = 1;
            } else {
                h_pack  = (float*)malloc(pack_elems * sizeof(float));
                d_dw_rx = train_buf_create_f32(ocl.ctx, max_elems, NULL);
            }
            dual_active = 1;
        }
    }

    int qat_after  = (opts->qat_after > 0) ? opts->qat_after : 0;
    size_t max_start = (n_tokens > (size_t)(S + 1)) ? (n_tokens - (size_t)S - 1) : 1;
    int prof_target_step = 0;
    if (opts->profile_gpu && start_step < opts->steps) {
        prof_target_step = (opts->steps - start_step >= 2) ? (start_step + 2) : (start_step + 1);
    }

    SilProfCtx prof;
    memset(&prof, 0, sizeof(prof));

    double t_start = t_now();
    double overhead_sec = 0.0;
    float last_loss = 0.0f;

    float orpo_lam = opts->orpo_mode ? (opts->orpo_lambda > 0.0f ? opts->orpo_lambda : 0.1f) : 0.0f;

    printf("[TRAIN] Config: B=%d S=%d ga=%d%s d=%d L=%d qat=%d (after=%d) ckpt=%d eot=%d subln=%d flags=0x%x sft=%d orpo=%d opt=%s sched=%s steps=%d\n",
           B, S, grad_accum, dual_active ? " [DUAL-GPU]" : "", d, L, qat, qat_after, grad_ckpt, (int)opts->eot_id,
           subln, arch_flags, opts->sft_mode ? 1 : 0, opts->orpo_mode ? 1 : 0, opts->use_muon ? "muon" : "adamw",
           opts->lr_sched ? "wsd" : "cosine", opts->steps);
    if (dual_active) {
        printf("[DUAL-GPU] Active: GT 740M = %d microbatches, Intel HD 4000 = %d microbatches (%s, %s %.1f MB pack sync/step)\n",
               ga_nv, ga_i, dual_auto_bal ? "auto-rebalance" : "fixed",
               dual_fp16 ? "FP16" : "FP32",
               (double)pack_elems * (dual_fp16 ? 2.0 : 4.0) / (1024.0 * 1024.0));
    }
    fflush(stdout);

    for (int step = start_step + 1; step <= opts->steps; step++) {
        prof.active = (opts->profile_gpu && step == prof_target_step) ? 1 : 0;
        prof.count = 0;
        SilProfCtx* pp = prof.active ? &prof : NULL;
        int step_qat = (qat && step > qat_after) ? 1 : 0;
        int log_due  = (step == start_step + 1 || step % 20 == 0 || step == opts->steps);
        int eval_due = (opts->eval_every > 0 && opts->bpe && opts->corpus_path &&
                        (step % opts->eval_every == 0 || step == opts->steps));
        int ckpt_due = (opts->out_prefix && ((opts->ckpt_every > 0 && step % opts->ckpt_every == 0) || step == opts->steps));
        int read_loss = (log_due || eval_due);

        if (step_qat) {
            train_ste_quant(&ocl, &nv.p_emb, pp);
            for (int l = 0; l < L; l++) {
                train_ste_quant(&ocl, &nv.tlayers[l].wq, pp); train_ste_quant(&ocl, &nv.tlayers[l].wk, pp);
                train_ste_quant(&ocl, &nv.tlayers[l].wv, pp); train_ste_quant(&ocl, &nv.tlayers[l].wo, pp);
                train_ste_quant(&ocl, &nv.tlayers[l].w1, pp); train_ste_quant(&ocl, &nv.tlayers[l].w3, pp);
                train_ste_quant(&ocl, &nv.tlayers[l].w2, pp);
            }
        }

        train_sample_microbatches(opts, tokens, n_tokens, max_start, B, S, grad_accum, N_tok,
                                  &rng, h_in_all, h_tgt_all, h_doc_all, active_tgts_all);

        double loss_accum = 0.0;
        double d_wsync_ms = 0.0, d_nv_ms = 0.0, d_hd_ms = 0.0, d_gsync_ms = 0.0;
        if (dual_active) {
            double ts0 = t_now();
            if (dual_fp16) {
                float wscale = 1.0f;
                for (int s = 0; s < n_slots; s++) {
                    cl_mem src = (!slots[s].is_emb && !slots[s].is_norm && step_qat) ? slots[s].nv->q : slots[s].nv->w;
                    int ne = (int)slots[s].elems;
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 0, sizeof(cl_mem), &src);
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 1, sizeof(cl_mem), &d_pack16_nv);
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 2, sizeof(int), &ne);
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 3, sizeof(float), &wscale);
                    size_t l256 = 256, g256 = ((size_t)(ne + 255) / 256) * 256;
                    train_enqueue_k(&ocl, ocl.k_pack_f16, 1, &g256, &l256, pp, PROF_ELEM);
                    g_ocl.clEnqueueReadBuffer(ocl.queue, d_pack16_nv, CL_FALSE, 0, slots[s].elems * sizeof(uint16_t), h_pack16 + slots[s].off, 0, NULL, NULL);
                }
                if (step_qat) {
                    int ne = (int)nv.p_emb.elems;
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 0, sizeof(cl_mem), &nv.p_emb.q);
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 1, sizeof(cl_mem), &d_pack16_nv);
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 2, sizeof(int), &ne);
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 3, sizeof(float), &wscale);
                    size_t l256 = 256, g256 = ((size_t)(ne + 255) / 256) * 256;
                    train_enqueue_k(&ocl, ocl.k_pack_f16, 1, &g256, &l256, pp, PROF_ELEM);
                    g_ocl.clEnqueueReadBuffer(ocl.queue, d_pack16_nv, CL_FALSE, 0, nv.p_emb.elems * sizeof(uint16_t), h_pack16 + emb_q_pack_off, 0, NULL, NULL);
                }
                g_ocl.clFinish(ocl.queue);
                for (int s = 0; s < n_slots; s++) {
                    int ne = (int)slots[s].elems;
                    g_ocl.clEnqueueWriteBuffer(ocl_i.queue, d_pack16_hd, CL_FALSE, 0, slots[s].elems * sizeof(uint16_t), h_pack16 + slots[s].off, 0, NULL, NULL);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 0, sizeof(cl_mem), &d_pack16_hd);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 1, sizeof(cl_mem), &slots[s].hd->w);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 2, sizeof(int), &ne);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 3, sizeof(float), &wscale);
                    size_t l256 = 256, g256 = ((size_t)(ne + 255) / 256) * 256;
                    train_enqueue_k(&ocl_i, ocl_i.k_unpack_f16, 1, &g256, &l256, NULL, PROF_ELEM);
                }
                if (step_qat) {
                    int ne = (int)nv.p_emb.elems;
                    g_ocl.clEnqueueWriteBuffer(ocl_i.queue, d_pack16_hd, CL_FALSE, 0, nv.p_emb.elems * sizeof(uint16_t), h_pack16 + emb_q_pack_off, 0, NULL, NULL);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 0, sizeof(cl_mem), &d_pack16_hd);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 1, sizeof(cl_mem), &hd.p_emb.q);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 2, sizeof(int), &ne);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 3, sizeof(float), &wscale);
                    size_t l256 = 256, g256 = ((size_t)(ne + 255) / 256) * 256;
                    train_enqueue_k(&ocl_i, ocl_i.k_unpack_f16, 1, &g256, &l256, NULL, PROF_ELEM);
                }
                g_ocl.clFinish(ocl_i.queue);
            } else {
                for (int s = 0; s < n_slots; s++) {
                    cl_mem src = (!slots[s].is_emb && !slots[s].is_norm && step_qat) ? slots[s].nv->q : slots[s].nv->w;
                    g_ocl.clEnqueueReadBuffer(ocl.queue, src, CL_FALSE, 0, slots[s].elems * sizeof(float), h_pack + slots[s].off, 0, NULL, NULL);
                }
                if (step_qat) {
                    g_ocl.clEnqueueReadBuffer(ocl.queue, nv.p_emb.q, CL_FALSE, 0, nv.p_emb.elems * sizeof(float), h_pack + emb_q_pack_off, 0, NULL, NULL);
                }
                g_ocl.clFinish(ocl.queue);
                for (int s = 0; s < n_slots; s++) {
                    g_ocl.clEnqueueWriteBuffer(ocl_i.queue, slots[s].hd->w, CL_FALSE, 0, slots[s].elems * sizeof(float), h_pack + slots[s].off, 0, NULL, NULL);
                }
                if (step_qat) {
                    g_ocl.clEnqueueWriteBuffer(ocl_i.queue, hd.p_emb.q, CL_FALSE, 0, nv.p_emb.elems * sizeof(float), h_pack + emb_q_pack_off, 0, NULL, NULL);
                }
                g_ocl.clFinish(ocl_i.queue);
            }
            d_wsync_ms = (t_now() - ts0) * 1000.0;

            Hd4kWorkerArgs wargs = { &hd, h_in_all, h_tgt_all, h_doc_all, active_tgts_all,
                                     ga_nv, ga_i, grad_accum, step_qat, read_loss, orpo_lam, 0.0, 0.0, CL_SUCCESS };
            SilThread th = sil_thread_create(train_hd4k_worker_fn, &wargs);

            double tnv0 = t_now();
            for (int ga = 0; ga < ga_nv; ga++) {
                float dw_beta = (ga == 0) ? 0.0f : 1.0f;
                double ml = 0.0;
                train_run_fwd_bwd_microbatch(&nv,
                                       h_in_all  + (size_t)ga * N_tok,
                                       h_tgt_all + (size_t)ga * N_tok,
                                       h_doc_all + (size_t)ga * N_tok,
                                       active_tgts_all[ga], grad_accum, step_qat, dw_beta, orpo_lam, 0, read_loss, &ml, pp);
                loss_accum += ml;
            }
            g_ocl.clFinish(ocl.queue);
            d_nv_ms = (t_now() - tnv0) * 1000.0;

            sil_thread_join(th);
            d_hd_ms = wargs.elapsed_ms;
            if (wargs.err != CL_SUCCESS || d_hd_ms < 5.0) {
                fprintf(stderr, "[DUAL-GPU] ERROR: Intel HD 4000 worker failed (err=%d, hd4k=%.1fms) - aborting training!\n",
                        (int)wargs.err, d_hd_ms);
                break;
            }
            loss_accum += wargs.loss_accum;

            double tg0 = t_now();
            if (dual_fp16) {
                float gscale = 64.0f, ginv = 1.0f / 64.0f;
                for (int s = 0; s < n_slots; s++) {
                    int ne = (int)slots[s].elems;
                    g_ocl.clSetKernelArg(ocl_i.k_pack_f16, 0, sizeof(cl_mem), &slots[s].hd->dw);
                    g_ocl.clSetKernelArg(ocl_i.k_pack_f16, 1, sizeof(cl_mem), &d_pack16_hd);
                    g_ocl.clSetKernelArg(ocl_i.k_pack_f16, 2, sizeof(int), &ne);
                    g_ocl.clSetKernelArg(ocl_i.k_pack_f16, 3, sizeof(float), &gscale);
                    size_t l256 = 256, g256 = ((size_t)(ne + 255) / 256) * 256;
                    train_enqueue_k(&ocl_i, ocl_i.k_pack_f16, 1, &g256, &l256, NULL, PROF_ELEM);
                    g_ocl.clEnqueueReadBuffer(ocl_i.queue, d_pack16_hd, CL_FALSE, 0, slots[s].elems * sizeof(uint16_t), h_pack16 + slots[s].off, 0, NULL, NULL);
                }
                g_ocl.clFinish(ocl_i.queue);
                for (int s = 0; s < n_slots; s++) {
                    int ne = (int)slots[s].elems;
                    g_ocl.clEnqueueWriteBuffer(ocl.queue, d_pack16_nv, CL_FALSE, 0, slots[s].elems * sizeof(uint16_t), h_pack16 + slots[s].off, 0, NULL, NULL);
                    g_ocl.clSetKernelArg(ocl.k_vec_add_f16, 0, sizeof(cl_mem), &slots[s].nv->dw);
                    g_ocl.clSetKernelArg(ocl.k_vec_add_f16, 1, sizeof(cl_mem), &d_pack16_nv);
                    g_ocl.clSetKernelArg(ocl.k_vec_add_f16, 2, sizeof(int), &ne);
                    g_ocl.clSetKernelArg(ocl.k_vec_add_f16, 3, sizeof(float), &ginv);
                    size_t l256 = 256, g256 = ((size_t)(ne + 255) / 256) * 256;
                    train_enqueue_k(&ocl, ocl.k_vec_add_f16, 1, &g256, &l256, pp, PROF_ELEM);
                }
                if (log_due) g_ocl.clFinish(ocl.queue);
            } else {
                for (int s = 0; s < n_slots; s++) {
                    g_ocl.clEnqueueReadBuffer(ocl_i.queue, slots[s].hd->dw, CL_FALSE, 0, slots[s].elems * sizeof(float), h_pack + slots[s].off, 0, NULL, NULL);
                }
                g_ocl.clFinish(ocl_i.queue);
                for (int s = 0; s < n_slots; s++) {
                    int ne = (int)slots[s].elems;
                    g_ocl.clEnqueueWriteBuffer(ocl.queue, d_dw_rx, CL_FALSE, 0, slots[s].elems * sizeof(float), h_pack + slots[s].off, 0, NULL, NULL);
                    g_ocl.clSetKernelArg(ocl.k_vec_add, 0, sizeof(cl_mem), &slots[s].nv->dw);
                    g_ocl.clSetKernelArg(ocl.k_vec_add, 1, sizeof(cl_mem), &d_dw_rx);
                    g_ocl.clSetKernelArg(ocl.k_vec_add, 2, sizeof(int), &ne);
                    size_t l256 = 256, g256 = ((size_t)(ne + 255) / 256) * 256;
                    train_enqueue_k(&ocl, ocl.k_vec_add, 1, &g256, &l256, pp, PROF_ELEM);
                }
                if (log_due) g_ocl.clFinish(ocl.queue);
            }
            d_gsync_ms = (t_now() - tg0) * 1000.0;
        } else {
            for (int ga = 0; ga < grad_accum; ga++) {
                float dw_beta = (ga == 0) ? 0.0f : 1.0f;
                double ml = 0.0;
                train_run_fwd_bwd_microbatch(&nv,
                                       h_in_all  + (size_t)ga * N_tok,
                                       h_tgt_all + (size_t)ga * N_tok,
                                       h_doc_all + (size_t)ga * N_tok,
                                       active_tgts_all[ga], grad_accum, step_qat, dw_beta, orpo_lam, 0, read_loss, &ml, pp);
                loss_accum += ml;
            }
        }

        float lr = train_clip_and_update(&ocl, &nv, opts, L, subln, step, d_partial, d_scale_norm,
                                         d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);

        if (prof.active) {
            g_ocl.clFinish(ocl.queue);
            double p0 = t_now();
            train_prof_finish_and_print(&ocl, &prof, step, B, S, d, L);
            overhead_sec += (t_now() - p0);
        }

        if (log_due || eval_due) {
            float sn[2] = { 1.0f, 0.0f };
            g_ocl.clEnqueueReadBuffer(ocl.queue, d_scale_norm, CL_TRUE, 0, 2 * sizeof(float), sn, 0, NULL, NULL);
            last_loss = (float)(loss_accum / (double)grad_accum);

            if (log_due) {
                double train_elapsed = (t_now() - t_start) - overhead_sec;
                if (train_elapsed < 0.001) train_elapsed = 0.001;
                double total_elapsed = prior_elapsed + train_elapsed;
                double tok_s = ((double)(step - start_step) * N_tok * (double)grad_accum) / train_elapsed;
                printf("[TRAIN%s] step %4d/%d | loss=%.4f | gnorm=%.3f | lr=%.2e | %.0f tok/s | %.1fs\n",
                       step_qat ? "-QAT" : "", step, opts->steps, last_loss, sn[1], lr, tok_s, total_elapsed);
                if (dual_active) {
                    printf("[DUAL-GPU] split=%d+%d | nv=%.0fms hd4k=%.0fms sync=%.0fms (w=%.0f+g=%.0f)\n",
                           ga_nv, ga_i, d_nv_ms, d_hd_ms, d_wsync_ms + d_gsync_ms, d_wsync_ms, d_gsync_ms);
                }
                fflush(stdout);
            }
            if (isnan(last_loss) || isinf(last_loss)) {
                fprintf(stderr, "[TRAIN] Divergence detected!\n");
                break;
            }
        }

        if (dual_active && dual_auto_bal) {
            train_rebalance_dual_gpu(step, start_step, grad_accum, &ga_nv, &ga_i, d_nv_ms, d_hd_ms,
                                     &ema_nv_mb, &ema_hd_mb, &bal_cooldown);
        }

        train_run_eval_and_ckpt(&ocl, &nv, &fcfg, opts, m, step, qat, eval_due, ckpt_due,
                                last_loss, lr, rng, &best_val_loss, &no_improve,
                                prior_elapsed, t_start, &overhead_sec, ckpt_stage);
    }

    /* Read final trained weights back to SilModel */
    train_read_weights_to_model(&ocl, &nv.p_emb, &nv.p_rms_final, nv.tlayers, m);

    /* Cleanup */
    free(ckpt_stage); free(h_in_all); free(h_tgt_all); free(h_doc_all); free(active_tgts_all);
    g_ocl.clReleaseMemObject(d_partial);
    g_ocl.clReleaseMemObject(d_scale_norm);
    if (d_mu_X) {
        g_ocl.clReleaseMemObject(d_mu_X);  g_ocl.clReleaseMemObject(d_mu_X2);
        g_ocl.clReleaseMemObject(d_mu_A);  g_ocl.clReleaseMemObject(d_mu_A2);
        g_ocl.clReleaseMemObject(d_mu_B);  g_ocl.clReleaseMemObject(d_mu_inv);
    }
    if (dual_active) {
        if (h_pack) free(h_pack);
        if (h_pack16) free(h_pack16);
        free(slots);
        if (d_dw_rx) g_ocl.clReleaseMemObject(d_dw_rx);
        if (d_pack16_nv) g_ocl.clReleaseMemObject(d_pack16_nv);
        if (d_pack16_hd) g_ocl.clReleaseMemObject(d_pack16_hd);
        train_free_dev_ctx(&hd);
        train_free_ocl(&ocl_i);
    }
    train_free_dev_ctx(&nv);
    train_free_ocl(&ocl);

    if (isnan(last_loss) || isinf(last_loss)) {
        sil_model_free(m);
        return NULL;
    }
    return m;
}

#elif SIL_HAVE_D3D12
#include "backends/d3d12/d3d12_engine.h"
#include <stdio.h>

int train_sanity_check(const char* kernel_dir) {
    return d3d12_train_sanity_check(kernel_dir);
}

SilModel* train_model_gt740m(const SilConfig* cfg, const int32_t* train_tokens, size_t n_tokens,
                             const SilTrainOpts* opts, const char* kernel_dir) {
    return d3d12_train_model(cfg, train_tokens, n_tokens, opts, kernel_dir, NULL, NULL, NULL);
}

#else
int train_sanity_check(const char* kernel_dir) {
    (void)kernel_dir;
    fprintf(stderr, "[TRAIN-CHECK] Built with SIL_NO_OPENCL; OpenCL training kernels disabled.\n");
    return -1;
}
int train_sanity_check_hd4000(const char* kernel_dir) {
    (void)kernel_dir;
    fprintf(stderr, "[HD4000-CHECK] Built with SIL_NO_OPENCL; OpenCL training kernels disabled.\n");
    return -1;
}
SilModel* train_model_gt740m(const SilConfig* cfg, const int32_t* train_tokens, size_t n_tokens,
                             const SilTrainOpts* opts, const char* kernel_dir) {
    (void)cfg; (void)train_tokens; (void)n_tokens; (void)opts; (void)kernel_dir;
    fprintf(stderr, "[TRAIN] Built with SIL_NO_OPENCL; GPU training unavailable.\n");
    return NULL;
}
#endif
