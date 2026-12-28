#include "backends/d3d12/d3d12_train_internal.hpp"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void d3d12_cpu_compute_param_offs(const SilConfig* cfg, ParamOffs* po) {
    int d = cfg->d_model, ff = cfg->d_ff, qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    size_t off = 0;
    auto add_off = [&](size_t elems) -> size_t {
        size_t cur = off;
        off += (elems * sizeof(float) + 255u) & ~255u;
        return cur;
    };
    po->emb = add_off((size_t)cfg->vocab_size * d);
    po->rms_f = add_off((size_t)d);
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        po->L[l].ra = add_off((size_t)d);
        po->L[l].rf = add_off((size_t)d);
        po->L[l].wq = add_off((size_t)qd * d);
        po->L[l].wk = add_off((size_t)kvd * d);
        po->L[l].wv = add_off((size_t)kvd * d);
        po->L[l].wo = add_off((size_t)d * qd);
        po->L[l].w1 = add_off((size_t)ff * d);
        po->L[l].w3 = add_off((size_t)ff * d);
        po->L[l].w2 = add_off((size_t)d * ff);
    }
    po->total_bytes = off;
}

static SilThreadRet SIL_THREAD_CALL cpu_train_worker_proc(void* param) {
    struct WArg { CpuTrainCtx* owner; int tid; }* wa = (struct WArg*)param;
    CpuTrainCtx* ct = wa->owner;
    int tid = wa->tid;
    int32_t last_seq = 0;
    for (;;) {
        int spin = 0;
        while (sil_atomic_load(&ct->job_seq) == last_seq) {
            if (sil_atomic_load(&ct->shutdown)) return (SilThreadRet)0;
            if (spin < 2048) {
                sil_cpu_pause();
                spin++;
            } else {
                WaitForSingleObject(ct->worker_wake_ev, 1);
            }
        }
        if (sil_atomic_load(&ct->shutdown)) return (SilThreadRet)0;
        last_seq = sil_atomic_load(&ct->job_seq);
#if SIL_HAVE_JAGUAR
        SIL_JAGUAR_TIME_BEGIN();
#endif
        ct->cur_fn(ct->cur_ctx, tid, ct->n_threads);
#if SIL_HAVE_JAGUAR
        SIL_JAGUAR_TIME_END(tid);
#endif
        sil_atomic_inc(&ct->done_count);
    }
}

void d3d12_cpu_train_par(CpuTrainCtx* ct, CpuTrainFn fn, void* ctx) {
    if (ct->n_threads <= 1) {
#if SIL_HAVE_JAGUAR
        SIL_JAGUAR_TIME_BEGIN();
#endif
        fn(ctx, 0, 1);
#if SIL_HAVE_JAGUAR
        SIL_JAGUAR_TIME_END(0);
#endif
        return;
    }
    ct->cur_fn = fn;
    ct->cur_ctx = ctx;
    sil_atomic_store(&ct->done_count, 0);
    sil_mem_barrier();
    sil_atomic_inc(&ct->job_seq);
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_BEGIN();
#endif
    fn(ctx, 0, ct->n_threads);
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_END(0);
#endif
    int32_t target = (int32_t)(ct->n_threads - 1);
    int spin = 0;
    while (sil_atomic_load(&ct->done_count) < target) {
        sil_cpu_pause();
        if ((++spin & 4095) == 0) Sleep(0);
    }
}

static void cpu_microbatch_run(CpuTrainCtx* ct) {
    double t0 = sil_now_sec();
    ct->t_sgemm_ms = 0.0;
    ct->t_ce_ms = 0.0;
    ct->t_attn_ms = 0.0;
    ct->t_other_ms = 0.0;

    const SilConfig* cfg = ct->cfg;
    int B = ct->B, S = ct->S, N = ct->N_tok;
    int d = cfg->d_model, ff = cfg->d_ff, qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    int V = cfg->vocab_size;

    {
        CpuZeroTask zt = { ct->dw_base, ct->po.total_bytes };
        d3d12_cpu_train_par(ct, d3d12_cpu_zero_worker, &zt);
    }
    if (ct->step_qat) {
        for (int l = 0; l < cfg->n_layers; l++) {
            CpuTrainLayer* ly = &ct->L[l];
            d3d12_cpu_quant_ste(ct, ly->wq_w, ly->wq_q, qd, d);
            d3d12_cpu_quant_ste(ct, ly->wk_w, ly->wk_q, kvd, d);
            d3d12_cpu_quant_ste(ct, ly->wv_w, ly->wv_q, kvd, d);
            d3d12_cpu_quant_ste(ct, ly->wo_w, ly->wo_q, d, qd);
            d3d12_cpu_quant_ste(ct, ly->w1_w, ly->w1_q, ff, d);
            d3d12_cpu_quant_ste(ct, ly->w3_w, ly->w3_q, ff, d);
            d3d12_cpu_quant_ste(ct, ly->w2_w, ly->w2_q, d, ff);
        }
    }

    ct->loss_sum = 0.0;
    float inv_N = 1.0f / (float)(N * ct->grad_accum);
    float attn_sc = 1.0f / sqrtf((float)cfg->head_dim);

    for (int gi = 0; gi < ct->ga_count; gi++) {
        int ga = ct->ga_start + gi;
        const int32_t* toks = ct->h_in_all + (size_t)ga * N;
        const int32_t* tgts = ct->h_tgt_all + (size_t)ga * N;

        {
            CpuEmbedFwdTask et = { toks, ct->emb_w, ct->L[0].x_in, N, d, V };
            d3d12_cpu_train_par(ct, d3d12_cpu_embed_fwd_worker, &et);
        }

        for (int l = 0; l < cfg->n_layers; l++) {
            CpuTrainLayer* ly = &ct->L[l];
            float* x_nxt = (l + 1 < cfg->n_layers) ? ct->L[l + 1].x_in : ct->x_final;
            const float* wq = ct->step_qat ? ly->wq_q : ly->wq_w;
            const float* wk = ct->step_qat ? ly->wk_q : ly->wk_w;
            const float* wv = ct->step_qat ? ly->wv_q : ly->wv_w;
            const float* wo = ct->step_qat ? ly->wo_q : ly->wo_w;
            const float* w1 = ct->step_qat ? ly->w1_q : ly->w1_w;
            const float* w3 = ct->step_qat ? ly->w3_q : ly->w3_w;
            const float* w2 = ct->step_qat ? ly->w2_q : ly->w2_w;

            d3d12_cpu_rmsnorm_fwd(ct, ly->x_in, ly->rms_att_w, ly->x_att, ly->inv_att, N, d, cfg->rms_eps);
            d3d12_cpu_sgemm(ct, 0, 1, N, qd, d, ly->x_att, wq, ly->q, 1.0f, 0.0f);
            d3d12_cpu_sgemm(ct, 0, 1, N, kvd, d, ly->x_att, wk, ly->k, 1.0f, 0.0f);
            d3d12_cpu_sgemm(ct, 0, 1, N, kvd, d, ly->x_att, wv, ly->v, 1.0f, 0.0f);
            d3d12_cpu_rope_fwd_bwd(ct, ly->q, ct->rcos, ct->rsin, N, cfg->n_heads, cfg->head_dim, S, 0);
            d3d12_cpu_rope_fwd_bwd(ct, ly->k, ct->rcos, ct->rsin, N, cfg->n_kv_heads, cfg->head_dim, S, 0);

            {
                double ta0 = sil_now_sec();
                CpuAttnTask at = { ct, ly, B, S, cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, attn_sc };
                d3d12_cpu_train_par(ct, d3d12_cpu_attn_fwd_worker, &at);
                ct->t_attn_ms += (sil_now_sec() - ta0) * 1000.0;
            }

            {
                CpuCopyTask cp = { (uint8_t*)ly->x_mid, (const uint8_t*)ly->x_in, (size_t)N * d * sizeof(float) };
                d3d12_cpu_train_par(ct, d3d12_cpu_copy_worker, &cp);
            }
            d3d12_cpu_sgemm(ct, 0, 1, N, d, qd, ly->att_out, wo, ly->x_mid, 1.0f, 1.0f);
            d3d12_cpu_rmsnorm_fwd(ct, ly->x_mid, ly->rms_ffn_w, ly->x_ffn, ly->inv_ffn, N, d, cfg->rms_eps);
            d3d12_cpu_sgemm(ct, 0, 1, N, ff, d, ly->x_ffn, w1, ly->h1, 1.0f, 0.0f);
            d3d12_cpu_sgemm(ct, 0, 1, N, ff, d, ly->x_ffn, w3, ly->h3, 1.0f, 0.0f);
            {
                CpuGluFwdTask gt = { ly->h1, ly->h3, ly->glu, N * ff };
                d3d12_cpu_train_par(ct, d3d12_cpu_glu_fwd_worker, &gt);
            }
            {
                CpuCopyTask cp = { (uint8_t*)x_nxt, (const uint8_t*)ly->x_mid, (size_t)N * d * sizeof(float) };
                d3d12_cpu_train_par(ct, d3d12_cpu_copy_worker, &cp);
            }
            d3d12_cpu_sgemm(ct, 0, 1, N, d, ff, ly->glu, w2, x_nxt, 1.0f, 1.0f);
        }

        d3d12_cpu_rmsnorm_fwd(ct, ct->x_final, ct->rms_f_w, ct->x_norm, ct->inv_final, N, d, cfg->rms_eps);
        d3d12_cpu_sgemm(ct, 0, 1, N, V, d, ct->x_norm, ct->emb_w, ct->logits, 1.0f, 0.0f);

        {
            double tc0 = sil_now_sec();
            CpuCeTask cet = { ct->logits, tgts, ct->losses, N, V, inv_N };
            d3d12_cpu_train_par(ct, d3d12_cpu_ce_worker, &cet);
            double mloss = 0.0;
            for (int t = 0; t < N; t++) mloss += (double)ct->losses[t];
            ct->loss_sum += mloss / (double)N;
            ct->t_ce_ms += (sil_now_sec() - tc0) * 1000.0;
        }

        d3d12_cpu_sgemm(ct, 0, 0, N, d, V, ct->logits, ct->emb_w, ct->d_tmp, 1.0f, 0.0f);
        d3d12_cpu_sgemm(ct, 1, 0, V, d, N, ct->logits, ct->x_norm, ct->emb_dw, 1.0f, 1.0f);
        memset(ct->dx, 0, (size_t)N * d * sizeof(float));
        d3d12_cpu_rmsnorm_bwd(ct, ct->d_tmp, ct->x_final, ct->rms_f_w, ct->inv_final, ct->dx, ct->rms_f_dw, N, d);

        for (int l = cfg->n_layers - 1; l >= 0; l--) {
            CpuTrainLayer* ly = &ct->L[l];
            const float* wq = ct->step_qat ? ly->wq_q : ly->wq_w;
            const float* wk = ct->step_qat ? ly->wk_q : ly->wk_w;
            const float* wv = ct->step_qat ? ly->wv_q : ly->wv_w;
            const float* wo = ct->step_qat ? ly->wo_q : ly->wo_w;
            const float* w1 = ct->step_qat ? ly->w1_q : ly->w1_w;
            const float* w3 = ct->step_qat ? ly->w3_q : ly->w3_w;
            const float* w2 = ct->step_qat ? ly->w2_q : ly->w2_w;

            d3d12_cpu_sgemm(ct, 0, 0, N, ff, d, ct->dx, w2, ct->d_glu, 1.0f, 0.0f);
            d3d12_cpu_sgemm(ct, 1, 0, d, ff, N, ct->dx, ly->glu, ly->w2_dw, 1.0f, 1.0f);
            {
                CpuGluBwdTask gb = { ly->h1, ly->h3, ct->d_glu, ct->d_h1, ct->d_h3, N * ff };
                d3d12_cpu_train_par(ct, d3d12_cpu_glu_bwd_worker, &gb);
            }
            d3d12_cpu_sgemm(ct, 0, 0, N, d, ff, ct->d_h1, w1, ct->d_tmp, 1.0f, 0.0f);
            d3d12_cpu_sgemm(ct, 0, 0, N, d, ff, ct->d_h3, w3, ct->d_tmp, 1.0f, 1.0f);
            d3d12_cpu_sgemm(ct, 1, 0, ff, d, N, ct->d_h1, ly->x_ffn, ly->w1_dw, 1.0f, 1.0f);
            d3d12_cpu_sgemm(ct, 1, 0, ff, d, N, ct->d_h3, ly->x_ffn, ly->w3_dw, 1.0f, 1.0f);
            d3d12_cpu_rmsnorm_bwd(ct, ct->d_tmp, ly->x_mid, ly->rms_ffn_w, ly->inv_ffn, ct->dx, ly->rms_ffn_dw, N, d);

            d3d12_cpu_sgemm(ct, 0, 0, N, qd, d, ct->dx, wo, ct->d_h1, 1.0f, 0.0f);
            d3d12_cpu_sgemm(ct, 1, 0, d, qd, N, ct->dx, ly->att_out, ly->wo_dw, 1.0f, 1.0f);

            {
                double ta0 = sil_now_sec();
                CpuAttnTask at = { ct, ly, B, S, cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, attn_sc };
                d3d12_cpu_train_par(ct, d3d12_cpu_attn_dq_worker, &at);
                d3d12_cpu_train_par(ct, d3d12_cpu_attn_dkv_worker, &at);
                ct->t_attn_ms += (sil_now_sec() - ta0) * 1000.0;
            }
            d3d12_cpu_rope_fwd_bwd(ct, ct->dq, ct->rcos, ct->rsin, N, cfg->n_heads, cfg->head_dim, S, 1);
            d3d12_cpu_rope_fwd_bwd(ct, ct->dk, ct->rcos, ct->rsin, N, cfg->n_kv_heads, cfg->head_dim, S, 1);

            d3d12_cpu_sgemm(ct, 0, 0, N, d, qd, ct->dq, wq, ct->d_tmp, 1.0f, 0.0f);
            d3d12_cpu_sgemm(ct, 0, 0, N, d, kvd, ct->dk, wk, ct->d_tmp, 1.0f, 1.0f);
            d3d12_cpu_sgemm(ct, 0, 0, N, d, kvd, ct->dv, wv, ct->d_tmp, 1.0f, 1.0f);
            d3d12_cpu_sgemm(ct, 1, 0, qd, d, N, ct->dq, ly->x_att, ly->wq_dw, 1.0f, 1.0f);
            d3d12_cpu_sgemm(ct, 1, 0, kvd, d, N, ct->dk, ly->x_att, ly->wk_dw, 1.0f, 1.0f);
            d3d12_cpu_sgemm(ct, 1, 0, kvd, d, N, ct->dv, ly->x_att, ly->wv_dw, 1.0f, 1.0f);
            d3d12_cpu_rmsnorm_bwd(ct, ct->d_tmp, ly->x_in, ly->rms_att_w, ly->inv_att, ct->dx, ly->rms_att_dw, N, d);
        }

        for (int t = 0; t < N; t++) {
            int tok = toks[t];
            if (tok >= 0 && tok < V) {
                d3d12_cpu_axpy_avx1(ct->emb_dw + (size_t)tok * d, ct->dx + (size_t)t * d, 1.0f, d);
            }
        }
    }
    ct->elapsed_ms = (sil_now_sec() - t0) * 1000.0;
    ct->t_other_ms = ct->elapsed_ms - ct->t_sgemm_ms - ct->t_ce_ms - ct->t_attn_ms;
    if (ct->t_other_ms < 0.0) ct->t_other_ms = 0.0;
}

static SilThreadRet SIL_THREAD_CALL cpu_microbatch_coord_loop(void* arg) {
    CpuTrainCtx* ct = (CpuTrainCtx*)arg;
    for (;;) {
        WaitForSingleObject(ct->coord_start_ev, INFINITE);
        if (sil_atomic_load(&ct->shutdown)) break;
        if (ct->worker_wake_ev) SetEvent(ct->worker_wake_ev);
        cpu_microbatch_run(ct);
        if (ct->worker_wake_ev) ResetEvent(ct->worker_wake_ev);
        if (ct->coord_done_ev) SetEvent(ct->coord_done_ev);
    }
    return (SilThreadRet)0;
}

CpuTrainCtx* d3d12_cpu_train_alloc(const SilConfig* cfg, int B, int S, int qat, int grad_accum,
                                   const float* rcos, const float* rsin,
                                   const ParamOffs* po, uint8_t* external_dw_base) {
    CpuTrainCtx* ct = (CpuTrainCtx*)calloc(1, sizeof(CpuTrainCtx));
    ct->cfg = cfg;
    ct->B = B; ct->S = S; ct->N_tok = B * S; ct->qat = qat; ct->grad_accum = grad_accum;
    ct->n_threads = CPU_TRAIN_MAX_THREADS;
    ct->po = *po;
    int d = cfg->d_model, ff = cfg->d_ff, qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    int N = ct->N_tok, V = cfg->vocab_size;

    ct->rcos = (float*)malloc((size_t)S * (cfg->head_dim / 2) * sizeof(float));
    ct->rsin = (float*)malloc((size_t)S * (cfg->head_dim / 2) * sizeof(float));
    memcpy(ct->rcos, rcos, (size_t)S * (cfg->head_dim / 2) * sizeof(float));
    memcpy(ct->rsin, rsin, (size_t)S * (cfg->head_dim / 2) * sizeof(float));

    ct->w_base = (uint8_t*)sil_os_alloc_aligned(po->total_bytes, 64);
    if (external_dw_base) {
        ct->dw_base = external_dw_base;
        ct->dw_is_external = 1;
    } else {
        ct->dw_base = (uint8_t*)sil_os_alloc_aligned(po->total_bytes, 64);
        ct->dw_is_external = 0;
    }

    ct->emb_w = (float*)(ct->w_base + po->emb);
    ct->emb_dw = (float*)(ct->dw_base + po->emb);
    ct->rms_f_w = (float*)(ct->w_base + po->rms_f);
    ct->rms_f_dw = (float*)(ct->dw_base + po->rms_f);
    ct->dw_scratch = (float*)calloc((size_t)CPU_TRAIN_MAX_THREADS * d, sizeof(float));

    ct->L = (CpuTrainLayer*)calloc((size_t)cfg->n_layers, sizeof(CpuTrainLayer));
    for (int l = 0; l < cfg->n_layers; l++) {
        CpuTrainLayer* ly = &ct->L[l];
        const LayerParamOffs* lo = &po->L[l];
        ly->rms_att_w  = (float*)(ct->w_base + lo->ra);
        ly->rms_att_dw = (float*)(ct->dw_base + lo->ra);
        ly->rms_ffn_w  = (float*)(ct->w_base + lo->rf);
        ly->rms_ffn_dw = (float*)(ct->dw_base + lo->rf);
        ly->wq_w  = (float*)(ct->w_base + lo->wq); ly->wq_dw = (float*)(ct->dw_base + lo->wq);
        ly->wk_w  = (float*)(ct->w_base + lo->wk); ly->wk_dw = (float*)(ct->dw_base + lo->wk);
        ly->wv_w  = (float*)(ct->w_base + lo->wv); ly->wv_dw = (float*)(ct->dw_base + lo->wv);
        ly->wo_w  = (float*)(ct->w_base + lo->wo); ly->wo_dw = (float*)(ct->dw_base + lo->wo);
        ly->w1_w  = (float*)(ct->w_base + lo->w1); ly->w1_dw = (float*)(ct->dw_base + lo->w1);
        ly->w3_w  = (float*)(ct->w_base + lo->w3); ly->w3_dw = (float*)(ct->dw_base + lo->w3);
        ly->w2_w  = (float*)(ct->w_base + lo->w2); ly->w2_dw = (float*)(ct->dw_base + lo->w2);
        if (qat) {
            ly->wq_q = (float*)malloc((size_t)qd * d * sizeof(float));
            ly->wk_q = (float*)malloc((size_t)kvd * d * sizeof(float));
            ly->wv_q = (float*)malloc((size_t)kvd * d * sizeof(float));
            ly->wo_q = (float*)malloc((size_t)d * qd * sizeof(float));
            ly->w1_q = (float*)malloc((size_t)ff * d * sizeof(float));
            ly->w3_q = (float*)malloc((size_t)ff * d * sizeof(float));
            ly->w2_q = (float*)malloc((size_t)d * ff * sizeof(float));
        }

        ly->x_in = (float*)malloc((size_t)N * d * 4u);
        ly->x_att = (float*)malloc((size_t)N * d * 4u);
        ly->inv_att = (float*)malloc((size_t)N * 4u);
        ly->q = (float*)malloc((size_t)N * qd * 4u);
        ly->k = (float*)malloc((size_t)N * kvd * 4u);
        ly->v = (float*)malloc((size_t)N * kvd * 4u);
        ly->probs = (float*)malloc((size_t)N * cfg->n_heads * S * 4u);
        ly->att_out = (float*)malloc((size_t)N * qd * 4u);
        ly->x_mid = (float*)malloc((size_t)N * d * 4u);
        ly->x_ffn = (float*)malloc((size_t)N * d * 4u);
        ly->inv_ffn = (float*)malloc((size_t)N * 4u);
        ly->h1 = (float*)malloc((size_t)N * ff * 4u);
        ly->h3 = (float*)malloc((size_t)N * ff * 4u);
        ly->glu = (float*)malloc((size_t)N * ff * 4u);
    }
    ct->x_final = (float*)malloc((size_t)N * d * 4u);
    ct->x_norm = (float*)malloc((size_t)N * d * 4u);
    ct->inv_final = (float*)malloc((size_t)N * 4u);
    ct->logits = (float*)malloc((size_t)N * V * 4u);
    ct->losses = (float*)malloc((size_t)N * 4u);
    ct->dx = (float*)malloc((size_t)N * d * 4u);
    ct->d_tmp = (float*)malloc((size_t)N * d * 4u);
    ct->dq = (float*)malloc((size_t)N * qd * 4u);
    ct->dk = (float*)malloc((size_t)N * kvd * 4u);
    ct->dv = (float*)malloc((size_t)N * kvd * 4u);
    ct->d_attn_dot = (float*)malloc((size_t)N * cfg->n_heads * 4u);
    ct->d_h1 = (float*)malloc((size_t)N * ff * 4u);
    ct->d_h3 = (float*)malloc((size_t)N * ff * 4u);
    ct->d_glu = (float*)malloc((size_t)N * ff * 4u);

    ct->coord_start_ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    ct->coord_done_ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    ct->worker_wake_ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);

    static struct { CpuTrainCtx* owner; int tid; } wargs[CPU_TRAIN_MAX_THREADS];
    for (int t = 1; t < ct->n_threads; t++) {
        wargs[t].owner = ct;
        wargs[t].tid = t;
        ct->workers[t] = sil_thread_create(cpu_train_worker_proc, &wargs[t]);
        sil_thread_pin_and_boost(ct->workers[t], t);
    }
    ct->coord_th = sil_thread_create(cpu_microbatch_coord_loop, ct);
    sil_thread_pin_and_boost(ct->coord_th, 0);
    return ct;
}

void d3d12_cpu_train_free(CpuTrainCtx* ct) {
    if (!ct) return;
    sil_atomic_store(&ct->shutdown, 1);
    sil_mem_barrier();
    sil_atomic_inc(&ct->job_seq);
    if (ct->worker_wake_ev) SetEvent(ct->worker_wake_ev);
    if (ct->coord_start_ev) SetEvent(ct->coord_start_ev);
    if (ct->coord_th) sil_thread_join(ct->coord_th);
    for (int t = 1; t < ct->n_threads; t++) {
        sil_thread_join(ct->workers[t]);
    }
    if (ct->coord_start_ev) CloseHandle(ct->coord_start_ev);
    if (ct->coord_done_ev) CloseHandle(ct->coord_done_ev);
    if (ct->worker_wake_ev) CloseHandle(ct->worker_wake_ev);

    free(ct->rcos); free(ct->rsin);
    free(ct->dw_scratch);
    sil_os_free_aligned(ct->w_base);
    if (!ct->dw_is_external) sil_os_free_aligned(ct->dw_base);
    for (int l = 0; l < ct->cfg->n_layers; l++) {
        CpuTrainLayer* ly = &ct->L[l];
        free(ly->wq_q); free(ly->wk_q); free(ly->wv_q); free(ly->wo_q);
        free(ly->w1_q); free(ly->w3_q); free(ly->w2_q);
        free(ly->x_in); free(ly->x_att); free(ly->inv_att);
        free(ly->q); free(ly->k); free(ly->v);
        free(ly->probs); free(ly->att_out); free(ly->x_mid);
        free(ly->x_ffn); free(ly->inv_ffn); free(ly->h1);
        free(ly->h3); free(ly->glu);
    }
    free(ct->L);
    free(ct->x_final); free(ct->x_norm); free(ct->inv_final); free(ct->logits); free(ct->losses);
    free(ct->dx); free(ct->d_tmp); free(ct->dq); free(ct->dk); free(ct->dv);
    free(ct->d_attn_dot); free(ct->d_h1); free(ct->d_h3); free(ct->d_glu);
    free(ct);
}
