#include "backends/d3d12/d3d12_train_internal.hpp"
#if defined(SIL_XBOX_UWP)
#include "ui/xbox_uwp/xbox_runner.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

SilModel* d3d12_train_model(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                            const SilTrainOpts* opts, const char* kernel_dir,
                            volatile int* cancel_flag,
                            SilD3d12TrainProgressFn progress_cb, void* progress_user) {
    if (!cfg || !tokens || n_tokens < 256 || !opts) return nullptr;
    D3d12TrainCtx* c = d3d12_train_create_ctx(kernel_dir);
    if (!c) return nullptr;

    SilConfig use_cfg = *cfg;
    use_cfg.quant_type = SIL_QUANT_FP32;
    SilModel* model = sil_model_create(&use_cfg);
    if (!model) { d3d12_train_free_ctx(c); return nullptr; }

    uint32_t rng = opts->seed ? opts->seed : 2026u;
    auto randf = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return ((float)(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.02f;
    };
    int32_t d = cfg->d_model, ff = cfg->d_ff, q_dim = cfg->n_heads * cfg->head_dim, kv_dim = cfg->n_kv_heads * cfg->head_dim;
    for (int32_t i = 0; i < cfg->vocab_size * d; i++) model->token_emb[i] = randf();
    for (int32_t i = 0; i < d; i++) model->rms_final[i] = 1.0f;
    for (int32_t i = 0; i < cfg->vocab_size * d; i++) model->lm_head.f32[i] = model->token_emb[i];

    for (int32_t l = 0; l < cfg->n_layers; l++) {
        SilLayer* L = &model->layers[l];
        for (int32_t i = 0; i < d; i++) { L->rms_att[i] = 1.0f; L->rms_ffn[i] = 1.0f; }
        for (int32_t i = 0; i < q_dim * d; i++)  L->wq.f32[i] = randf();
        for (int32_t i = 0; i < kv_dim * d; i++) L->wk.f32[i] = randf();
        for (int32_t i = 0; i < kv_dim * d; i++) L->wv.f32[i] = randf();
        for (int32_t i = 0; i < d * q_dim; i++)  L->wo.f32[i] = randf();
        for (int32_t i = 0; i < ff * d; i++)     L->w1.f32[i] = randf();
        for (int32_t i = 0; i < ff * d; i++)     L->w3.f32[i] = randf();
        for (int32_t i = 0; i < d * ff; i++)     L->w2.f32[i] = randf();
    }

    int B = opts->batch_size > 0 ? opts->batch_size : 4;
    int S = opts->seq_len > 0 ? opts->seq_len : 128;
    int N_tok = B * S;
    int qat = opts->qat_t158;

    GpuParam p_emb = {}, p_rms_f = {};
    d3d12_train_alloc_param(c, &p_emb, (size_t)cfg->vocab_size * d, model->token_emb, 0);
    d3d12_train_alloc_param(c, &p_rms_f, (size_t)d, model->rms_final, 0);

    LParams* lp = (LParams*)calloc((size_t)cfg->n_layers, sizeof(LParams));
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        SilLayer* L = &model->layers[l];
        d3d12_train_alloc_param(c, &lp[l].rms_att, (size_t)d, L->rms_att, 0);
        d3d12_train_alloc_param(c, &lp[l].rms_ffn, (size_t)d, L->rms_ffn, 0);
        d3d12_train_alloc_param(c, &lp[l].wq, (size_t)q_dim * d,  L->wq.f32, qat);
        d3d12_train_alloc_param(c, &lp[l].wk, (size_t)kv_dim * d, L->wk.f32, qat);
        d3d12_train_alloc_param(c, &lp[l].wv, (size_t)kv_dim * d, L->wv.f32, qat);
        d3d12_train_alloc_param(c, &lp[l].wo, (size_t)d * q_dim,  L->wo.f32, qat);
        d3d12_train_alloc_param(c, &lp[l].w1, (size_t)ff * d,     L->w1.f32, qat);
        d3d12_train_alloc_param(c, &lp[l].w3, (size_t)ff * d,     L->w3.f32, qat);
        d3d12_train_alloc_param(c, &lp[l].w2, (size_t)d * ff,     L->w2.f32, qat);
    }

    D3d12TrainRunState rs = {};
    rs.c = c; rs.cfg = cfg; rs.use_cfg = use_cfg;
    rs.B = B; rs.S = S; rs.N_tok = N_tok;
    rs.d = d; rs.ff = ff; rs.q_dim = q_dim; rs.kv_dim = kv_dim;
    rs.half_hd = cfg->head_dim / 2; rs.qat = qat;
    rs.p_emb = &p_emb; rs.p_rms_f = &p_rms_f; rs.lp = lp;

    TrainBuf d_adam = {};
    d3d12_train_alloc_shared_buf(c, (size_t)N_tok * sizeof(int32_t), &rs.d_toks);
    d3d12_train_alloc_shared_buf(c, (size_t)N_tok * sizeof(int32_t), &rs.d_tgts);
    d3d12_train_alloc_shared_buf(c, 64, &d_adam);

    float* rcos = (float*)malloc((size_t)S * rs.half_hd * sizeof(float));
    float* rsin = (float*)malloc((size_t)S * rs.half_hd * sizeof(float));
    for (int p = 0; p < S; p++) {
        for (int j = 0; j < rs.half_hd; j++) {
            float fr = 1.0f / powf(cfg->rope_theta, (float)(2 * j) / (float)cfg->head_dim);
            rcos[p * rs.half_hd + j] = cosf((float)p * fr);
            rsin[p * rs.half_hd + j] = sinf((float)p * fr);
        }
    }
    d3d12_train_alloc_buf(c, (size_t)S * rs.half_hd * sizeof(float), &rs.d_rcos);
    d3d12_train_alloc_buf(c, (size_t)S * rs.half_hd * sizeof(float), &rs.d_rsin);
    d3d12_train_upload_bytes(c, rcos, (size_t)S * rs.half_hd * sizeof(float), &rs.d_rcos);
    d3d12_train_upload_bytes(c, rsin, (size_t)S * rs.half_hd * sizeof(float), &rs.d_rsin);

    int use_fa64 = (cfg->head_dim == 64 && S > 128 && c->pso_attn_fwd_tile64 && c->pso_attn_dq_tile64 && c->pso_attn_dkv_tile64);
    int use_fa32 = (cfg->head_dim == 32 && S >= 128 && c->pso_attn_fwd_tile32 && c->pso_attn_dq_tile32 && c->pso_attn_dkv_tile32);
    rs.use_fa32 = use_fa32;
    rs.use_fa_all = use_fa64 || use_fa32;
    size_t probs_bytes = rs.use_fa_all ? ((size_t)N_tok * cfg->n_heads * 4u)
                                       : ((size_t)N_tok * cfg->n_heads * S * 4u);
    rs.la = (LActs*)calloc((size_t)cfg->n_layers, sizeof(LActs));
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        d3d12_train_alloc_buf(c, (size_t)N_tok * d * 4u, &rs.la[l].x_in);
        d3d12_train_alloc_buf(c, (size_t)N_tok * d * 4u, &rs.la[l].x_att);
        d3d12_train_alloc_buf(c, (size_t)N_tok * 4u,     &rs.la[l].inv_att);
        d3d12_train_alloc_buf(c, (size_t)N_tok * q_dim * 4u, &rs.la[l].q);
        d3d12_train_alloc_buf(c, (size_t)N_tok * kv_dim * 4u, &rs.la[l].k);
        d3d12_train_alloc_buf(c, (size_t)N_tok * kv_dim * 4u, &rs.la[l].v);
        d3d12_train_alloc_buf(c, probs_bytes,                &rs.la[l].probs);
        d3d12_train_alloc_buf(c, (size_t)N_tok * q_dim * 4u, &rs.la[l].att_out);
        d3d12_train_alloc_buf(c, (size_t)N_tok * d * 4u, &rs.la[l].x_mid);
        d3d12_train_alloc_buf(c, (size_t)N_tok * d * 4u, &rs.la[l].x_ffn);
        d3d12_train_alloc_buf(c, (size_t)N_tok * 4u,     &rs.la[l].inv_ffn);
        d3d12_train_alloc_buf(c, (size_t)N_tok * ff * 4u, &rs.la[l].h1);
        d3d12_train_alloc_buf(c, (size_t)N_tok * ff * 4u, &rs.la[l].h3);
        d3d12_train_alloc_buf(c, (size_t)N_tok * ff * 4u, &rs.la[l].glu);
    }

    d3d12_train_alloc_buf(c, (size_t)N_tok * d * 4u, &rs.x_final);
    d3d12_train_alloc_buf(c, (size_t)N_tok * d * 4u, &rs.x_norm);
    d3d12_train_alloc_buf(c, (size_t)N_tok * 4u,     &rs.inv_final);
    d3d12_train_alloc_buf(c, (size_t)N_tok * cfg->vocab_size * 4u, &rs.logits);
    d3d12_train_alloc_shared_buf(c, (size_t)N_tok * 4u, &rs.losses);
    d3d12_train_alloc_buf(c, (size_t)N_tok * d * 4u, &rs.dx);
    d3d12_train_alloc_buf(c, (size_t)N_tok * d * 4u, &rs.d_tmp);
    d3d12_train_alloc_buf(c, (size_t)N_tok * q_dim * 4u, &rs.dq);
    d3d12_train_alloc_buf(c, (size_t)N_tok * kv_dim * 4u, &rs.dk);
    d3d12_train_alloc_buf(c, (size_t)N_tok * kv_dim * 4u, &rs.dv);
    d3d12_train_alloc_buf(c, (size_t)N_tok * cfg->n_heads * 4u, &rs.d_attn_dot);
    d3d12_train_alloc_buf(c, (size_t)N_tok * ff * 4u, &rs.d_h1);
    d3d12_train_alloc_buf(c, (size_t)N_tok * ff * 4u, &rs.d_h3);
    d3d12_train_alloc_buf(c, (size_t)N_tok * ff * 4u, &rs.d_glu);

    int grad_accum = (opts->grad_accum > 1) ? opts->grad_accum : 1;
    rs.h_in_all  = (int32_t*)malloc((size_t)grad_accum * N_tok * sizeof(int32_t));
    rs.h_tgt_all = (int32_t*)malloc((size_t)grad_accum * N_tok * sizeof(int32_t));
    rs.h_loss    = (float*)malloc((size_t)N_tok * sizeof(float));

    int dual_active = (opts->dual_gpu && grad_accum >= 2) ? 1 : 0;
    int dual_auto_bal = 0, ga_cpu = 0, ga_gpu = grad_accum;
    if (dual_active) {
        if (opts->hd4000_ga > 0 && opts->hd4000_ga < grad_accum) {
            ga_cpu = opts->hd4000_ga;
        } else {
            ga_cpu = 1;
            dual_auto_bal = (grad_accum >= 3) ? 1 : 0;
        }
        ga_gpu = grad_accum - ga_cpu;
    }

    ParamOffs po = {};
    d3d12_cpu_compute_param_offs(cfg, &po);
    size_t max_single_bytes = (size_t)cfg->vocab_size * d * sizeof(float);
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        size_t szs[9] = {
            (size_t)d * 4u, (size_t)d * 4u,
            (size_t)q_dim * d * 4u, (size_t)kv_dim * d * 4u, (size_t)kv_dim * d * 4u, (size_t)d * q_dim * 4u,
            (size_t)ff * d * 4u, (size_t)ff * d * 4u, (size_t)d * ff * 4u
        };
        for (int k = 0; k < 9; k++) if (szs[k] > max_single_bytes) max_single_bytes = szs[k];
    }
    size_t stage_up_bytes = dual_active ? po.total_bytes : max_single_bytes;
    if ((size_t)N_tok * sizeof(int32_t) > stage_up_bytes) stage_up_bytes = (size_t)N_tok * sizeof(int32_t);
    if (stage_up_bytes < 256u) stage_up_bytes = 256u;
    size_t stage_rb_bytes = dual_active ? po.total_bytes : max_single_bytes;
    if ((size_t)N_tok * 4u > stage_rb_bytes) stage_rb_bytes = (size_t)N_tok * 4u;

    rs.stage_up = d3d12_train_alloc_stage_buf(c, stage_up_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    rs.stage_rb = d3d12_train_alloc_stage_buf(c, stage_rb_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    uint8_t* rb_ptr = nullptr;
    TrainBuf d_cpu_dw_all = {};
    CpuTrainCtx* ct = nullptr;
    uint8_t* h_dw_pack = nullptr;
    int prev_prio = GetThreadPriority(GetCurrentThread());
    if (dual_active) {
        d3d12_train_alloc_shared_buf(c, po.total_bytes, &d_cpu_dw_all);
        if (!d_cpu_dw_all.cpu_ptr) h_dw_pack = (uint8_t*)sil_os_alloc_aligned(po.total_bytes, 64);
        if (c->uma && rs.losses.cpu_ptr) {
            void* p_rb = nullptr;
            if (SUCCEEDED(rs.stage_rb->Map(0, nullptr, &p_rb)) && p_rb) rb_ptr = (uint8_t*)p_rb;
        }
        ct = d3d12_cpu_train_alloc(cfg, B, S, qat, grad_accum, rcos, rsin, &po, (uint8_t*)d_cpu_dw_all.cpu_ptr);
        memcpy(ct->emb_w, model->token_emb, (size_t)cfg->vocab_size * d * sizeof(float));
        memcpy(ct->rms_f_w, model->rms_final, (size_t)d * sizeof(float));
        for (int32_t l = 0; l < cfg->n_layers; l++) {
            const SilLayer* SL = &model->layers[l];
            CpuTrainLayer* CL = &ct->L[l];
            memcpy(CL->rms_att_w, SL->rms_att, (size_t)d * sizeof(float));
            memcpy(CL->rms_ffn_w, SL->rms_ffn, (size_t)d * sizeof(float));
            memcpy(CL->wq_w, SL->wq.f32, (size_t)q_dim * d * sizeof(float));
            memcpy(CL->wk_w, SL->wk.f32, (size_t)kv_dim * d * sizeof(float));
            memcpy(CL->wv_w, SL->wv.f32, (size_t)kv_dim * d * sizeof(float));
            memcpy(CL->wo_w, SL->wo.f32, (size_t)d * q_dim * sizeof(float));
            memcpy(CL->w1_w, SL->w1.f32, (size_t)ff * d * sizeof(float));
            memcpy(CL->w3_w, SL->w3.f32, (size_t)ff * d * sizeof(float));
            memcpy(CL->w2_w, SL->w2.f32, (size_t)d * ff * sizeof(float));
        }
        if (prev_prio < THREAD_PRIORITY_NORMAL) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
    }
    free(rcos); free(rsin);

    double ema_gpu_mb = 0.0, ema_cpu_mb = 0.0;
    size_t n_val_toks = (n_tokens >= 20480u) ? (n_tokens / 10u) : 0u;
    if (n_val_toks > 65536u) n_val_toks = 65536u;
    if (n_val_toks < (size_t)S + 2u) n_val_toks = 0u;
    size_t n_train_toks = n_tokens - n_val_toks;
    rs.val_toks = tokens + n_train_toks;
    rs.n_val_toks = n_val_toks;

    int start_step = 0;
    double best_val_loss = 1e30, prior_elapsed = 0.0;
    d3d12_train_set_val_stats(0.0f, 0.0f, 0.0f);

    int use_muon = (opts->use_muon && c->pso_muon_prep) ? 1 : 0;
    TrainBuf mu_X = {}, mu_X2 = {}, mu_A = {}, mu_A2 = {}, mu_B = {}, mu_partial = {}, mu_inv = {};
    if (use_muon) {
        uint32_t max_mn = (uint32_t)(ff * d);
        if ((uint32_t)(q_dim * d) > max_mn) max_mn = (uint32_t)(q_dim * d);
        uint32_t max_g = (uint32_t)d;
        if ((uint32_t)ff < max_g) max_g = (uint32_t)ff;
        d3d12_train_alloc_buf(c, (uint64_t)max_mn * 4ull, &mu_X);
        d3d12_train_alloc_buf(c, (uint64_t)max_mn * 4ull, &mu_X2);
        d3d12_train_alloc_buf(c, (uint64_t)max_g * max_g * 4ull, &mu_A);
        d3d12_train_alloc_buf(c, (uint64_t)max_g * max_g * 4ull, &mu_A2);
        d3d12_train_alloc_buf(c, (uint64_t)max_g * max_g * 4ull, &mu_B);
        d3d12_train_alloc_buf(c, 64ull, &mu_partial);
        d3d12_train_alloc_buf(c, 64ull, &mu_inv);
    }

    float* ckpt_tmp = (opts->out_prefix || opts->resume_path) ? (float*)malloc(max_single_bytes) : nullptr;
    d3d12_train_resume_ckpt(&rs, opts->resume_path, ckpt_tmp, &start_step, &rng, &best_val_loss, &prior_elapsed);
    int end_step = (opts->steps > start_step) ? opts->steps : (start_step + opts->steps);

    printf("[D3D12-TRAIN] Starting %d->%d steps (B=%d, S=%d, ga=%d, opt=%s%s, d=%d, L=%d, qat=%d, val=%zu, UMA=%d%s) on %s\n",
           start_step + 1, end_step, B, S, grad_accum, use_muon ? "muon" : "adamw",
           dual_active ? " [HYBRID GPU+CPU]" : "", d, cfg->n_layers, qat, n_val_toks,
           c->uma ? 1 : 0, c->cache_coherent_uma ? ":CC" : "", c->dev_name);
    if (dual_active) {
        printf("[HYBRID-GPU+CPU] Initial split: GCN 1.1=%d microbatches, Jaguar %dT=%d microbatches (%s, zero_copy_dw=%d)\n",
               ga_gpu, ct->n_threads, ga_cpu, dual_auto_bal ? "auto-rebalance" : "fixed", d_cpu_dw_all.cpu_ptr ? 1 : 0);
    }

    int last_done_step = start_step;
    for (int step = start_step + 1; step <= end_step; step++) {
        if (cancel_flag && *cancel_flag) break;
        double ts0 = sil_now_sec();
        int prof_step = (opts->profile_gpu && (step == start_step + 2 || (end_step == start_step + 1 && step == end_step))) ? 1 : 0;
        if (prof_step) {
            c->prof_active = true; c->prof_n_spans = 0; c->prof_slot = 0;
            memset(c->prof_ms, 0, sizeof(c->prof_ms));
        } else {
            c->prof_active = false;
        }

        for (int ga = 0; ga < grad_accum; ga++) {
            int32_t* hi = rs.h_in_all + (size_t)ga * N_tok;
            int32_t* ht = rs.h_tgt_all + (size_t)ga * N_tok;
            for (int b = 0; b < B; b++) {
                size_t off = (size_t)((rng ^ (uint32_t)((step * grad_accum + ga) * 997 + b * 131)) % (n_train_toks - (size_t)S - 1u));
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                for (int s = 0; s < S; s++) {
                    hi[b * S + s] = tokens[off + (size_t)s];
                    ht[b * S + s] = tokens[off + (size_t)s + 1u];
                }
            }
        }

        float t_frac = (float)step / (float)(end_step > 0 ? end_step : 1);
        float lr = opts->min_lr + 0.5f * (opts->lr - opts->min_lr) * (1.0f + cosf(3.14159265f * t_frac));
        float b1 = 0.9f, b2 = 0.95f;
        float ap[8] = { lr, opts->weight_decay, b1, b2, 1e-8f,
                        1.0f / (1.0f - powf(b1, (float)step)), 1.0f / (1.0f - powf(b2, (float)step)), 1.0f };
        d3d12_train_upload_stage_sync(c, rs.stage_up, ap, sizeof(ap), &d_adam);

        if (dual_active && ga_cpu > 0) {
            ct->h_in_all = rs.h_in_all; ct->h_tgt_all = rs.h_tgt_all;
            ct->ga_start = ga_gpu; ct->ga_count = ga_cpu; ct->step_qat = qat;
            ResetEvent(ct->coord_done_ev);
            SetEvent(ct->coord_start_ev);
        }

        double tg0 = sil_now_sec();
        bool coalesced_bwd_opt = (!dual_active && !use_muon && ga_gpu > 0);
        double gpu_loss_sum = d3d12_train_run_microbatches(&rs, grad_accum, ga_gpu, coalesced_bwd_opt, dual_active);
        double gpu_ms = (sil_now_sec() - tg0) * 1000.0;

        double merge_ms = 0.0, rb_ms = 0.0;
        if (dual_active && ga_cpu > 0) {
            WaitForSingleObject(ct->coord_done_ev, INFINITE);
            double tm0 = sil_now_sec();
            if (!d_cpu_dw_all.cpu_ptr) d3d12_train_upload_stage_sync(c, rs.stage_up, ct->dw_base, po.total_bytes, &d_cpu_dw_all);
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            auto merge_dw = [&](GpuParam& p, size_t byte_off) {
                TrainRC rc = {}; rc.p0 = (uint32_t)p.elems;
                c->list->SetPipelineState(c->pso_vec_add);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_cpu_dw_all.va + (UINT64)byte_off);
                c->list->SetComputeRootUnorderedAccessView(5, p.dw.va);
                c->list->Dispatch((uint32_t)((p.elems + 63u) / 64u), 1, 1);
                d3d12_train_uav_barrier(c, p.dw.res);
            };
            merge_dw(p_emb, po.emb);
            merge_dw(p_rms_f, po.rms_f);
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                merge_dw(lp[l].rms_att, po.L[l].ra); merge_dw(lp[l].rms_ffn, po.L[l].rf);
                merge_dw(lp[l].wq, po.L[l].wq); merge_dw(lp[l].wk, po.L[l].wk); merge_dw(lp[l].wv, po.L[l].wv);
                merge_dw(lp[l].wo, po.L[l].wo); merge_dw(lp[l].w1, po.L[l].w1); merge_dw(lp[l].w3, po.L[l].w3); merge_dw(lp[l].w2, po.L[l].w2);
            }
            merge_ms = (sil_now_sec() - tm0) * 1000.0;
        } else if (!coalesced_bwd_opt) {
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        }

        double tm1 = sil_now_sec();
        {
            int po_s = d3d12_train_prof_begin(c, 6);
            d3d12_train_dispatch_adamw(c, &p_emb, &d_adam);
            d3d12_train_dispatch_adamw(c, &p_rms_f, &d_adam);
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                d3d12_train_dispatch_adamw(c, &lp[l].rms_att, &d_adam);
                d3d12_train_dispatch_adamw(c, &lp[l].rms_ffn, &d_adam);
                if (!use_muon) {
                    d3d12_train_dispatch_adamw(c, &lp[l].wq, &d_adam);
                    d3d12_train_dispatch_adamw(c, &lp[l].wk, &d_adam);
                    d3d12_train_dispatch_adamw(c, &lp[l].wv, &d_adam);
                    d3d12_train_dispatch_adamw(c, &lp[l].wo, &d_adam);
                    d3d12_train_dispatch_adamw(c, &lp[l].w1, &d_adam);
                    d3d12_train_dispatch_adamw(c, &lp[l].w3, &d_adam);
                    d3d12_train_dispatch_adamw(c, &lp[l].w2, &d_adam);
                }
            }
            d3d12_train_prof_end(c, po_s);
        }
        if (use_muon) {
            d3d12_train_sync_submit(c);
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
                int pm = d3d12_train_prof_begin(c, 6);
                d3d12_train_dispatch_muon_ns5(c, &lp[l].wq, (uint32_t)q_dim,  (uint32_t)d, lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                d3d12_train_dispatch_muon_ns5(c, &lp[l].wk, (uint32_t)kv_dim, (uint32_t)d, lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                d3d12_train_dispatch_muon_ns5(c, &lp[l].wv, (uint32_t)kv_dim, (uint32_t)d, lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                d3d12_train_dispatch_muon_ns5(c, &lp[l].wo, (uint32_t)d, (uint32_t)q_dim,  lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                d3d12_train_dispatch_muon_ns5(c, &lp[l].w1, (uint32_t)ff, (uint32_t)d,     lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                d3d12_train_dispatch_muon_ns5(c, &lp[l].w3, (uint32_t)ff, (uint32_t)d,     lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                d3d12_train_dispatch_muon_ns5(c, &lp[l].w2, (uint32_t)d, (uint32_t)ff,     lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                d3d12_train_prof_end(c, pm);
                d3d12_train_sync_submit(c);
            }
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        }

        int need_rb = (dual_active && ga_cpu > 0 && step < end_step && !(cancel_flag && *cancel_flag)) ? 1 : 0;
        if (need_rb) {
            d3d12_train_uav_barrier(c, nullptr);
            auto q_rb = [&](const TrainBuf* src, size_t elems, size_t byte_off) {
                c->list->CopyBufferRegion(rs.stage_rb, (UINT64)byte_off, src->res, 0, elems * sizeof(float));
            };
            q_rb(&p_emb.w, (size_t)cfg->vocab_size * d, po.emb);
            q_rb(&p_rms_f.w, (size_t)d, po.rms_f);
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                q_rb(&lp[l].rms_att.w, (size_t)d, po.L[l].ra); q_rb(&lp[l].rms_ffn.w, (size_t)d, po.L[l].rf);
                q_rb(&lp[l].wq.w, (size_t)q_dim * d, po.L[l].wq); q_rb(&lp[l].wk.w, (size_t)kv_dim * d, po.L[l].wk);
                q_rb(&lp[l].wv.w, (size_t)kv_dim * d, po.L[l].wv); q_rb(&lp[l].wo.w, (size_t)d * q_dim, po.L[l].wo);
                q_rb(&lp[l].w1.w, (size_t)ff * d, po.L[l].w1); q_rb(&lp[l].w3.w, (size_t)ff * d, po.L[l].w3); q_rb(&lp[l].w2.w, (size_t)d * ff, po.L[l].w2);
            }
        }
        d3d12_train_sync_submit(c);
        merge_ms += (sil_now_sec() - tm1) * 1000.0;
        if (coalesced_bwd_opt) {
            d3d12_train_readback_stage_sync(c, rs.stage_rb, &rs.losses, (size_t)N_tok * sizeof(float), rs.h_loss);
            double lsum = 0.0;
            for (int i = 0; i < N_tok; i++) lsum += rs.h_loss[i];
            gpu_loss_sum += lsum / (double)N_tok;
        }
        if (need_rb) {
            double tr0 = sil_now_sec();
            uint8_t* mp = rb_ptr;
            int mapped_temp = 0;
            if (!mp && SUCCEEDED(rs.stage_rb->Map(0, nullptr, (void**)&mp)) && mp) mapped_temp = 1;
            if (mp) {
                if (ct->worker_wake_ev) SetEvent(ct->worker_wake_ev);
                CpuCopyTask cp = { ct->w_base, mp, po.total_bytes };
                d3d12_cpu_train_par(ct, d3d12_cpu_copy_worker, &cp);
                if (ct->worker_wake_ev) ResetEvent(ct->worker_wake_ev);
                if (mapped_temp) { D3D12_RANGE empty = { 0, 0 }; rs.stage_rb->Unmap(0, &empty); }
            }
            rb_ms = (sil_now_sec() - tr0) * 1000.0;
        }

        float avg_loss = (float)((gpu_loss_sum + ((dual_active && ga_cpu > 0) ? ct->loss_sum : 0.0)) / (double)grad_accum);
        double dt = sil_now_sec() - ts0;
        double tps = (double)(N_tok * grad_accum) / (dt > 1e-6 ? dt : 1e-6);
        d3d12_train_set_hybrid_stats(dual_active ? ga_gpu : grad_accum, dual_active ? ga_cpu : 0,
                                     gpu_ms, (dual_active && ga_cpu > 0) ? ct->elapsed_ms : 0.0);
#if defined(SIL_XBOX_UWP)
        xbox_telemetry_add_mem_bytes((uint64_t)po.total_bytes * 3ull * (uint64_t)grad_accum);
#endif
        if (progress_cb) progress_cb(step, end_step, avg_loss, tps, progress_user);
        if (step == start_step + 1 || step == end_step || (step % 5) == 0) {
            if (dual_active) {
                printf("[HYBRID-GPU+CPU] step %4d/%d | loss=%.4f | lr=%.5f | %.1f tok/s | split=%dG+%dC (gpu=%.0fms cpu=%.0fms merge=%.0fms rb=%.0fms | sgemm=%.0f ce=%.0f attn=%.0f)\n",
                       step, end_step, avg_loss, lr, tps, ga_gpu, ga_cpu,
                       gpu_ms, (ga_cpu > 0) ? ct->elapsed_ms : 0.0, merge_ms, rb_ms,
                       (ga_cpu > 0) ? ct->t_sgemm_ms : 0.0, (ga_cpu > 0) ? ct->t_ce_ms : 0.0, (ga_cpu > 0) ? ct->t_attn_ms : 0.0);
            } else {
                printf("[D3D12-TRAIN] step %4d/%d | loss=%.4f | lr=%.5f | %.1f tok/s\n",
                       step, end_step, avg_loss, lr, tps);
            }
        }
        if (prof_step) {
            double ptot = 0.0;
            for (int pi = 0; pi < 7; pi++) ptot += c->prof_ms[pi];
            if (ptot > 0.0) {
                printf("[D3D12-PROF] step %d GPU=%.1fms | SGEMM=%.1fms (%.0f%%) | Attn=%.1fms (%.0f%%) | STE=%.1fms | CE=%.1fms | RMS=%.1fms | RoPE/GLU/Emb=%.1fms | Opt=%.1fms\n",
                       step, ptot, c->prof_ms[0], c->prof_ms[0] * 100.0 / ptot,
                       c->prof_ms[1], c->prof_ms[1] * 100.0 / ptot,
                       c->prof_ms[2], c->prof_ms[3], c->prof_ms[4], c->prof_ms[5], c->prof_ms[6]);
                fflush(stdout);
            }
            c->prof_active = false;
        }
        prior_elapsed += dt;
        last_done_step = step;
        if (opts->eval_every > 0 && ((step % opts->eval_every) == 0 || step == end_step)) {
            d3d12_train_eval_val(&rs, step, &best_val_loss);
        }
        if (opts->ckpt_every > 0 && (step % opts->ckpt_every) == 0 && step < end_step) {
            d3d12_train_save_ckpt(&rs, opts->out_prefix, ckpt_tmp, step, end_step, opts->lr_sched, rng, best_val_loss, prior_elapsed);
        }
        if (dual_active && dual_auto_bal && ga_gpu > 0 && ga_cpu > 0) {
            double g_mb = gpu_ms / (double)ga_gpu, c_mb = ct->elapsed_ms / (double)ga_cpu;
            ema_gpu_mb = (ema_gpu_mb <= 0.0) ? g_mb : (0.7 * ema_gpu_mb + 0.3 * g_mb);
            ema_cpu_mb = (ema_cpu_mb <= 0.0) ? c_mb : (0.7 * ema_cpu_mb + 0.3 * c_mb);
            if (step == 1 && c_mb > g_mb * (double)grad_accum) {
                ga_cpu = 0; ga_gpu = grad_accum;
            } else if (step == 2 || (step % 3) == 0) {
                int best_c = ga_cpu; double best_t = 1e18;
                for (int ci = 0; ci < grad_accum; ci++) {
                    double tg = (double)(grad_accum - ci) * ema_gpu_mb, tc = (double)ci * ema_cpu_mb;
                    double mx = (tg > tc) ? tg : tc;
                    if (mx < best_t) { best_t = mx; best_c = ci; }
                }
                if (best_c != ga_cpu) { ga_cpu = best_c; ga_gpu = grad_accum - ga_cpu; }
            }
        }
        Sleep(4);
    }

    if (last_done_step > start_step) {
        d3d12_train_save_ckpt(&rs, opts->out_prefix, ckpt_tmp, last_done_step, end_step, opts->lr_sched, rng, best_val_loss, prior_elapsed);
    }
    free(ckpt_tmp);
    if (use_muon) {
        d3d12_train_free_buf(&mu_X); d3d12_train_free_buf(&mu_X2); d3d12_train_free_buf(&mu_A);
        d3d12_train_free_buf(&mu_A2); d3d12_train_free_buf(&mu_B); d3d12_train_free_buf(&mu_partial); d3d12_train_free_buf(&mu_inv);
    }

    d3d12_train_readback_bytes(c, &p_emb.w, (size_t)cfg->vocab_size * d * sizeof(float), model->token_emb);
    d3d12_train_readback_bytes(c, &p_rms_f.w, (size_t)d * sizeof(float), model->rms_final);
    memcpy(model->lm_head.f32, model->token_emb, (size_t)cfg->vocab_size * d * sizeof(float));
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        SilLayer* L = &model->layers[l];
        d3d12_train_readback_bytes(c, &lp[l].rms_att.w, (size_t)d * sizeof(float), L->rms_att);
        d3d12_train_readback_bytes(c, &lp[l].rms_ffn.w, (size_t)d * sizeof(float), L->rms_ffn);
        d3d12_train_readback_bytes(c, &lp[l].wq.w, (size_t)q_dim * d * sizeof(float), L->wq.f32);
        d3d12_train_readback_bytes(c, &lp[l].wk.w, (size_t)kv_dim * d * sizeof(float), L->wk.f32);
        d3d12_train_readback_bytes(c, &lp[l].wv.w, (size_t)kv_dim * d * sizeof(float), L->wv.f32);
        d3d12_train_readback_bytes(c, &lp[l].wo.w, (size_t)d * q_dim * sizeof(float), L->wo.f32);
        d3d12_train_readback_bytes(c, &lp[l].w1.w, (size_t)ff * d * sizeof(float), L->w1.f32);
        d3d12_train_readback_bytes(c, &lp[l].w3.w, (size_t)ff * d * sizeof(float), L->w3.f32);
        d3d12_train_readback_bytes(c, &lp[l].w2.w, (size_t)d * ff * sizeof(float), L->w2.f32);
    }

    if (dual_active) {
        d3d12_train_set_hybrid_stats(0, 0, 0.0, 0.0);
        SetThreadPriority(GetCurrentThread(), prev_prio);
        if (rb_ptr) { D3D12_RANGE empty = { 0, 0 }; rs.stage_rb->Unmap(0, &empty); }
        d3d12_cpu_train_free(ct);
        d3d12_train_free_buf(&d_cpu_dw_all);
        if (h_dw_pack) sil_os_free_aligned(h_dw_pack);
    }
    SafeRelT(rs.stage_up); SafeRelT(rs.stage_rb);
    free(rs.h_in_all); free(rs.h_tgt_all); free(rs.h_loss);
    d3d12_train_free_buf(&rs.d_toks); d3d12_train_free_buf(&rs.d_tgts);
    d3d12_train_free_buf(&rs.d_rcos); d3d12_train_free_buf(&rs.d_rsin); d3d12_train_free_buf(&d_adam);
    d3d12_train_free_buf(&rs.x_final); d3d12_train_free_buf(&rs.x_norm); d3d12_train_free_buf(&rs.inv_final);
    d3d12_train_free_buf(&rs.logits); d3d12_train_free_buf(&rs.losses);
    d3d12_train_free_buf(&rs.dx); d3d12_train_free_buf(&rs.d_tmp);
    d3d12_train_free_buf(&rs.dq); d3d12_train_free_buf(&rs.dk); d3d12_train_free_buf(&rs.dv);
    d3d12_train_free_buf(&rs.d_attn_dot); d3d12_train_free_buf(&rs.d_h1); d3d12_train_free_buf(&rs.d_h3); d3d12_train_free_buf(&rs.d_glu);
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        d3d12_train_free_buf(&rs.la[l].x_in); d3d12_train_free_buf(&rs.la[l].x_att); d3d12_train_free_buf(&rs.la[l].inv_att);
        d3d12_train_free_buf(&rs.la[l].q); d3d12_train_free_buf(&rs.la[l].k); d3d12_train_free_buf(&rs.la[l].v);
        d3d12_train_free_buf(&rs.la[l].probs); d3d12_train_free_buf(&rs.la[l].att_out); d3d12_train_free_buf(&rs.la[l].x_mid);
        d3d12_train_free_buf(&rs.la[l].x_ffn); d3d12_train_free_buf(&rs.la[l].inv_ffn); d3d12_train_free_buf(&rs.la[l].h1);
        d3d12_train_free_buf(&rs.la[l].h3); d3d12_train_free_buf(&rs.la[l].glu);
        d3d12_train_free_param(&lp[l].rms_att); d3d12_train_free_param(&lp[l].rms_ffn);
        d3d12_train_free_param(&lp[l].wq); d3d12_train_free_param(&lp[l].wk); d3d12_train_free_param(&lp[l].wv);
        d3d12_train_free_param(&lp[l].wo); d3d12_train_free_param(&lp[l].w1); d3d12_train_free_param(&lp[l].w3); d3d12_train_free_param(&lp[l].w2);
    }
    free(rs.la); free(lp);
    d3d12_train_free_param(&p_emb); d3d12_train_free_param(&p_rms_f);
    d3d12_train_free_ctx(c);
    return model;
}
