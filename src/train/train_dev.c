#include "train/train_internal.h"

#if SIL_HAVE_OPENCL

void train_init_worker_param(TrainOcl* ocl, TrainParam* p, int rows, int cols, const float* init_w, int needs_q) {
    p->rows = rows;
    p->cols = cols;
    p->elems = (size_t)rows * (size_t)cols;
    float* zeros = (float*)calloc(p->elems, sizeof(float));
    p->w  = train_buf_create_f32(ocl->ctx, p->elems, init_w ? init_w : zeros);
    p->dw = train_buf_create_f32(ocl->ctx, p->elems, zeros);
    p->m  = NULL;
    p->v  = NULL;
    p->q  = needs_q ? train_buf_create_f32(ocl->ctx, p->elems, init_w ? init_w : zeros) : NULL;
    free(zeros);
}

void train_enqueue_zero(TrainOcl* ocl, cl_mem buf, int n, SilProfCtx* pp) {
    g_ocl.clSetKernelArg(ocl->k_zero, 0, sizeof(cl_mem), &buf);
    g_ocl.clSetKernelArg(ocl->k_zero, 1, sizeof(int), &n);
    size_t lws = 256, gws = ((size_t)(n + 255) / 256) * 256;
    train_enqueue_k(ocl, ocl->k_zero, 1, &gws, &lws, pp, PROF_ELEM);
}

void train_init_dev_ctx(TrainDevCtx* ctx, TrainOcl* ocl, const SilConfig* cfg, const SilModel* m,
                         int B, int S, int qat, int is_worker, int grad_ckpt) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->ocl        = ocl;
    ctx->cfg        = cfg;
    ctx->B          = B;
    ctx->S          = S;
    ctx->N_tok      = B * S;
    ctx->qat        = qat;
    ctx->subln      = cfg->use_subln;
    ctx->use_qknorm = (cfg->arch_flags & SIL_FLAG_QKNORM) != 0;
    ctx->use_vres   = (cfg->arch_flags & SIL_FLAG_VRES) != 0;
    ctx->grad_ckpt  = grad_ckpt;
    ctx->softcap    = (cfg->arch_flags & SIL_FLAG_SOFTCAP) ? SIL_SOFTCAP_VAL : 0.0f;

    int N_tok  = ctx->N_tok;
    int d      = cfg->d_model;
    int q_dim  = cfg->n_heads * cfg->head_dim;
    int kv_dim = cfg->n_kv_heads * cfg->head_dim;
    int d_ff   = cfg->d_ff;
    int V      = cfg->vocab_size;
    int L      = cfg->n_layers;

    if (is_worker) {
        train_init_worker_param(ocl, &ctx->p_emb, V, d, m->token_emb, qat);
        train_init_worker_param(ocl, &ctx->p_rms_final, 1, d, m->rms_final, 0);
    } else {
        train_init_param(ocl, &ctx->p_emb, V, d, m->token_emb, qat);
        train_init_param(ocl, &ctx->p_rms_final, 1, d, m->rms_final, 0);
    }

    ctx->tlayers = (TrainLayer*)calloc((size_t)L, sizeof(TrainLayer));
    ctx->d_x_act = (cl_mem*)calloc((size_t)(L + 1), sizeof(cl_mem));
    for (int l = 0; l <= L; l++) ctx->d_x_act[l] = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);

    for (int l = 0; l < L; l++) {
        TrainLayer* TL = &ctx->tlayers[l];
        const SilLayer* SL = &m->layers[l];
        int need_acts = (!grad_ckpt || l == 0);
        if (is_worker) {
            train_init_worker_param(ocl, &TL->rms_att, 1, d, SL->rms_att, 0);
            train_init_worker_param(ocl, &TL->rms_ffn, 1, d, SL->rms_ffn, 0);
            train_init_worker_param(ocl, &TL->wq, q_dim, d, SL->wq.f32, 0);
            train_init_worker_param(ocl, &TL->wk, kv_dim, d, SL->wk.f32, 0);
            train_init_worker_param(ocl, &TL->wv, kv_dim, d, SL->wv.f32, 0);
            train_init_worker_param(ocl, &TL->wo, d, q_dim, SL->wo.f32, 0);
            train_init_worker_param(ocl, &TL->w1, d_ff, d, SL->w1.f32, 0);
            train_init_worker_param(ocl, &TL->w3, d_ff, d, SL->w3.f32, 0);
            train_init_worker_param(ocl, &TL->w2, d, d_ff, SL->w2.f32, 0);
        } else {
            train_init_param(ocl, &TL->rms_att, 1, d, SL->rms_att, 0);
            train_init_param(ocl, &TL->rms_ffn, 1, d, SL->rms_ffn, 0);
            if (ctx->subln) {
                train_init_param(ocl, &TL->rms_sub_att, 1, q_dim, SL->rms_sub_att, 0);
                train_init_param(ocl, &TL->rms_sub_ffn, 1, d_ff,  SL->rms_sub_ffn, 0);
                if (need_acts) {
                    TL->att_sub     = train_buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL);
                    TL->inv_sub_att = train_buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
                    TL->ffn_sub     = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
                    TL->inv_sub_ffn = train_buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
                }
            }
            train_init_param(ocl, &TL->wq, q_dim, d, SL->wq.f32, qat);
            train_init_param(ocl, &TL->wk, kv_dim, d, SL->wk.f32, qat);
            train_init_param(ocl, &TL->wv, kv_dim, d, SL->wv.f32, qat);
            train_init_param(ocl, &TL->wo, d, q_dim, SL->wo.f32, qat);
            train_init_param(ocl, &TL->w1, d_ff, d, SL->w1.f32, qat);
            train_init_param(ocl, &TL->w3, d_ff, d, SL->w3.f32, qat);
            train_init_param(ocl, &TL->w2, d, d_ff, SL->w2.f32, qat);
        }
        if (need_acts) {
            TL->x_mid   = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
            TL->xb_att  = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
            TL->xb_ffn  = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
            TL->inv_att = train_buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
            TL->inv_ffn = train_buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
            if (ctx->use_qknorm) {
                TL->inv_q = train_buf_create_f32(ocl->ctx, (size_t)N_tok * cfg->n_heads, NULL);
                TL->inv_k = train_buf_create_f32(ocl->ctx, (size_t)N_tok * cfg->n_kv_heads, NULL);
            }
            TL->q       = train_buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL);
            TL->k       = train_buf_create_f32(ocl->ctx, (size_t)N_tok * kv_dim, NULL);
            TL->v       = train_buf_create_f32(ocl->ctx, (size_t)N_tok * kv_dim, NULL);
            TL->att_out = train_buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL);
            TL->p_probs = train_buf_create_f32(ocl->ctx, (size_t)B * cfg->n_heads * S * S, NULL);
            TL->h1      = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
            TL->h3      = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
            TL->h_silu  = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
        }
    }

    ctx->d_xb_final  = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
    ctx->d_inv_final = train_buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
    ctx->d_logits    = train_buf_create_f32(ocl->ctx, (size_t)N_tok * V, NULL);
    ctx->d_losses    = train_buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
    ctx->d_x_cur     = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
    ctx->d_xb        = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
    ctx->d_q         = train_buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL);
    ctx->d_k         = train_buf_create_f32(ocl->ctx, (size_t)N_tok * kv_dim, NULL);
    ctx->d_v         = train_buf_create_f32(ocl->ctx, (size_t)N_tok * kv_dim, NULL);
    ctx->d_att_out   = train_buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL);
    ctx->d_s_buf     = train_buf_create_f32(ocl->ctx, (size_t)B * cfg->n_heads * S * S, NULL);
    ctx->d_h1        = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
    ctx->d_h3        = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
    ctx->d_h_silu    = train_buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
    ctx->d_att_sub   = ctx->subln    ? train_buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL) : NULL;
    ctx->d_ffn_sub   = ctx->subln    ? train_buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff,  NULL) : NULL;
    ctx->d_dv0_acc   = ctx->use_vres ? train_buf_create_f32(ocl->ctx, (size_t)N_tok * kv_dim, NULL) : NULL;

    cl_int err = 0;
    ctx->d_in_toks   = g_ocl.clCreateBuffer(ocl->ctx, CL_MEM_READ_ONLY, (size_t)N_tok * sizeof(int32_t), NULL, &err);
    ctx->d_tgt_toks  = g_ocl.clCreateBuffer(ocl->ctx, CL_MEM_READ_ONLY, (size_t)N_tok * sizeof(int32_t), NULL, &err);
    ctx->d_doc_ids   = g_ocl.clCreateBuffer(ocl->ctx, CL_MEM_READ_ONLY, (size_t)N_tok * sizeof(int32_t), NULL, &err);
    ctx->d_seq_scales = g_ocl.clCreateBuffer(ocl->ctx, CL_MEM_READ_ONLY, (size_t)B * sizeof(float), NULL, &err);
    ctx->h_losses     = (float*)malloc((size_t)N_tok * sizeof(float));
    ctx->h_seq_scales = (float*)malloc((size_t)B * sizeof(float));

    int32_t half_hd = cfg->head_dim / 2;
    float* rcos = (float*)malloc((size_t)S * half_hd * sizeof(float));
    float* rsin = (float*)malloc((size_t)S * half_hd * sizeof(float));
    for (int s = 0; s < S; s++) {
        for (int i = 0; i < half_hd; i++) {
            float freq = 1.0f / powf(cfg->rope_theta, (float)(2 * i) / (float)cfg->head_dim);
            rcos[s * half_hd + i] = cosf((float)s * freq);
            rsin[s * half_hd + i] = sinf((float)s * freq);
        }
    }
    ctx->d_rcos = train_buf_create_f32(ocl->ctx, (size_t)S * half_hd, rcos);
    ctx->d_rsin = train_buf_create_f32(ocl->ctx, (size_t)S * half_hd, rsin);
    free(rcos); free(rsin);
}

void train_free_dev_ctx(TrainDevCtx* ctx) {
    int L = ctx->cfg->n_layers;
    free(ctx->h_losses);
    free(ctx->h_seq_scales);
    g_ocl.clReleaseMemObject(ctx->d_rcos);     g_ocl.clReleaseMemObject(ctx->d_rsin);
    g_ocl.clReleaseMemObject(ctx->d_in_toks);  g_ocl.clReleaseMemObject(ctx->d_tgt_toks);
    g_ocl.clReleaseMemObject(ctx->d_doc_ids);  g_ocl.clReleaseMemObject(ctx->d_seq_scales);
    g_ocl.clReleaseMemObject(ctx->d_xb_final); g_ocl.clReleaseMemObject(ctx->d_inv_final);
    g_ocl.clReleaseMemObject(ctx->d_logits);   g_ocl.clReleaseMemObject(ctx->d_losses);
    g_ocl.clReleaseMemObject(ctx->d_x_cur);    g_ocl.clReleaseMemObject(ctx->d_xb);
    g_ocl.clReleaseMemObject(ctx->d_q);        g_ocl.clReleaseMemObject(ctx->d_k);
    g_ocl.clReleaseMemObject(ctx->d_v);        g_ocl.clReleaseMemObject(ctx->d_att_out);
    g_ocl.clReleaseMemObject(ctx->d_s_buf);
    g_ocl.clReleaseMemObject(ctx->d_h1);       g_ocl.clReleaseMemObject(ctx->d_h3);
    g_ocl.clReleaseMemObject(ctx->d_h_silu);
    if (ctx->d_att_sub) g_ocl.clReleaseMemObject(ctx->d_att_sub);
    if (ctx->d_ffn_sub) g_ocl.clReleaseMemObject(ctx->d_ffn_sub);
    if (ctx->d_dv0_acc) g_ocl.clReleaseMemObject(ctx->d_dv0_acc);
    for (int l = 0; l <= L; l++) g_ocl.clReleaseMemObject(ctx->d_x_act[l]);
    free(ctx->d_x_act);
    for (int l = 0; l < L; l++) {
        TrainLayer* TL = &ctx->tlayers[l];
        train_free_param(&TL->rms_att); train_free_param(&TL->rms_ffn);
        if (TL->rms_sub_att.w) train_free_param(&TL->rms_sub_att);
        if (TL->rms_sub_ffn.w) train_free_param(&TL->rms_sub_ffn);
        if (TL->att_sub) {
            g_ocl.clReleaseMemObject(TL->att_sub); g_ocl.clReleaseMemObject(TL->inv_sub_att);
            g_ocl.clReleaseMemObject(TL->ffn_sub); g_ocl.clReleaseMemObject(TL->inv_sub_ffn);
        }
        train_free_param(&TL->wq); train_free_param(&TL->wk); train_free_param(&TL->wv); train_free_param(&TL->wo);
        train_free_param(&TL->w1); train_free_param(&TL->w3); train_free_param(&TL->w2);
        if (TL->x_mid)   g_ocl.clReleaseMemObject(TL->x_mid);
        if (TL->xb_att)  g_ocl.clReleaseMemObject(TL->xb_att);
        if (TL->xb_ffn)  g_ocl.clReleaseMemObject(TL->xb_ffn);
        if (TL->inv_att) g_ocl.clReleaseMemObject(TL->inv_att);
        if (TL->inv_ffn) g_ocl.clReleaseMemObject(TL->inv_ffn);
        if (TL->inv_q)   g_ocl.clReleaseMemObject(TL->inv_q);
        if (TL->inv_k)   g_ocl.clReleaseMemObject(TL->inv_k);
        if (TL->q)       g_ocl.clReleaseMemObject(TL->q);
        if (TL->k)       g_ocl.clReleaseMemObject(TL->k);
        if (TL->v)       g_ocl.clReleaseMemObject(TL->v);
        if (TL->att_out) g_ocl.clReleaseMemObject(TL->att_out);
        if (TL->p_probs) g_ocl.clReleaseMemObject(TL->p_probs);
        if (TL->h1)      g_ocl.clReleaseMemObject(TL->h1);
        if (TL->h3)      g_ocl.clReleaseMemObject(TL->h3);
        if (TL->h_silu)  g_ocl.clReleaseMemObject(TL->h_silu);
    }
    free(ctx->tlayers);
    train_free_param(&ctx->p_emb);
    train_free_param(&ctx->p_rms_final);
}

void train_run_layer_fwd(TrainDevCtx* dev, int l, int act_l, int step_qat, int is_worker, SilProfCtx* pp) {
    TrainOcl* ocl = dev->ocl;
    const SilConfig* fcfg = dev->cfg;
    int B = dev->B, S = dev->S, N_tok = dev->N_tok;
    int d = fcfg->d_model, q_dim = fcfg->n_heads * fcfg->head_dim;
    int kv_dim = fcfg->n_kv_heads * fcfg->head_dim, d_ff = fcfg->d_ff;
    int subln = dev->subln, use_qknorm = dev->use_qknorm, use_vres = dev->use_vres;
    size_t l_rf = 128, g_rf = (size_t)N_tok * 128;

    TrainLayer* TL = &dev->tlayers[l];
    TrainLayer* AT = &dev->tlayers[act_l];
    cl_mem wq = (!is_worker && step_qat) ? TL->wq.q : TL->wq.w;
    cl_mem wk = (!is_worker && step_qat) ? TL->wk.q : TL->wk.w;
    cl_mem wv = (!is_worker && step_qat) ? TL->wv.q : TL->wv.w;
    cl_mem wo = (!is_worker && step_qat) ? TL->wo.q : TL->wo.w;
    cl_mem w1 = (!is_worker && step_qat) ? TL->w1.q : TL->w1.w;
    cl_mem w3 = (!is_worker && step_qat) ? TL->w3.q : TL->w3.w;
    cl_mem w2 = (!is_worker && step_qat) ? TL->w2.q : TL->w2.w;

    /* RMSNorm att */
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 0, sizeof(cl_mem), &dev->d_x_act[l]);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 1, sizeof(cl_mem), &TL->rms_att.w);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 2, sizeof(cl_mem), &AT->xb_att);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 3, sizeof(cl_mem), &AT->inv_att);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 4, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 5, sizeof(int), &d);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 6, sizeof(float), &fcfg->rms_eps);
    train_enqueue_k(ocl, ocl->k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);

    train_run_sgemm(ocl, SGEMM_NT, AT->xb_att, wq, AT->q, AT->q, N_tok, q_dim,  d, 0.0f, pp, PROF_SGEMM_NT);
    train_run_sgemm(ocl, SGEMM_NT, AT->xb_att, wk, AT->k, AT->k, N_tok, kv_dim, d, 0.0f, pp, PROF_SGEMM_NT);
    train_run_sgemm(ocl, SGEMM_NT, AT->xb_att, wv, AT->v, AT->v, N_tok, kv_dim, d, 0.0f, pp, PROF_SGEMM_NT);

    int is_bwd = 0;
    g_ocl.clSetKernelArg(ocl->k_rope, 0, sizeof(cl_mem), &AT->q);
    g_ocl.clSetKernelArg(ocl->k_rope, 1, sizeof(cl_mem), &dev->d_rcos);
    g_ocl.clSetKernelArg(ocl->k_rope, 2, sizeof(cl_mem), &dev->d_rsin);
    g_ocl.clSetKernelArg(ocl->k_rope, 3, sizeof(int), &B);
    g_ocl.clSetKernelArg(ocl->k_rope, 4, sizeof(int), &S);
    g_ocl.clSetKernelArg(ocl->k_rope, 5, sizeof(int), &fcfg->n_heads);
    g_ocl.clSetKernelArg(ocl->k_rope, 6, sizeof(int), &fcfg->head_dim);
    g_ocl.clSetKernelArg(ocl->k_rope, 7, sizeof(int), &is_bwd);
    size_t l_rp = 128, g_rpq = ((size_t)(N_tok * q_dim / 2 + 127) / 128) * 128;
    train_enqueue_k(ocl, ocl->k_rope, 1, &g_rpq, &l_rp, pp, PROF_ELEM);

    g_ocl.clSetKernelArg(ocl->k_rope, 0, sizeof(cl_mem), &AT->k);
    g_ocl.clSetKernelArg(ocl->k_rope, 5, sizeof(int), &fcfg->n_kv_heads);
    size_t g_rpk = ((size_t)(N_tok * kv_dim / 2 + 127) / 128) * 128;
    train_enqueue_k(ocl, ocl->k_rope, 1, &g_rpk, &l_rp, pp, PROF_ELEM);

    if (use_qknorm) {
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 0, sizeof(cl_mem), &AT->q);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 1, sizeof(cl_mem), &AT->inv_q);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 2, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 3, sizeof(int), &fcfg->n_heads);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 4, sizeof(int), &fcfg->head_dim);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 5, sizeof(float), &fcfg->rms_eps);
        size_t l32 = 32, g_qk = (size_t)N_tok * fcfg->n_heads * 32u;
        train_enqueue_k(ocl, ocl->k_qknorm_fwd, 1, &g_qk, &l32, pp, PROF_ELEM);

        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 0, sizeof(cl_mem), &AT->k);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 1, sizeof(cl_mem), &AT->inv_k);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 3, sizeof(int), &fcfg->n_kv_heads);
        size_t g_kk = (size_t)N_tok * fcfg->n_kv_heads * 32u;
        train_enqueue_k(ocl, ocl->k_qknorm_fwd, 1, &g_kk, &l32, pp, PROF_ELEM);
    }
    if (use_vres && l > 0) {
        int vrn = N_tok * kv_dim;
        g_ocl.clSetKernelArg(ocl->k_vres_fwd, 0, sizeof(cl_mem), &AT->v);
        g_ocl.clSetKernelArg(ocl->k_vres_fwd, 1, sizeof(cl_mem), &dev->tlayers[0].v);
        g_ocl.clSetKernelArg(ocl->k_vres_fwd, 2, sizeof(int), &vrn);
        size_t l256 = 256, g256 = ((size_t)(vrn + 255) / 256) * 256;
        train_enqueue_k(ocl, ocl->k_vres_fwd, 1, &g256, &l256, pp, PROF_ELEM);
    }

    cl_kernel k_af = (fcfg->head_dim <= 32 && S <= 128) ? ocl->k_attn_fwd : ocl->k_attn_fwd_s256;
    int a = 0;
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &AT->q);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &AT->k);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &AT->v);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &AT->att_out);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &AT->p_probs);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &dev->d_doc_ids);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(int), &B);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(int), &S);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(int), &fcfg->n_heads);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(int), &fcfg->n_kv_heads);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(int), &fcfg->head_dim);
    size_t l_af = 256, g_af = (size_t)B * fcfg->n_heads * (((size_t)S + 15u) / 16u) * 256u;
    train_enqueue_k(ocl, k_af, 1, &g_af, &l_af, pp, PROF_ATTN_FWD);

    if (subln) {
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 0, sizeof(cl_mem), &AT->att_out);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 1, sizeof(cl_mem), &TL->rms_sub_att.w);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 2, sizeof(cl_mem), &AT->att_sub);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 3, sizeof(cl_mem), &AT->inv_sub_att);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 5, sizeof(int), &q_dim);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 6, sizeof(float), &fcfg->rms_eps);
        train_enqueue_k(ocl, ocl->k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);
    }
    train_run_sgemm(ocl, SGEMM_NT, subln ? AT->att_sub : AT->att_out, wo, dev->d_x_act[l], AT->x_mid, N_tok, d, q_dim, 1.0f, pp, PROF_SGEMM_NT);

    /* RMSNorm FFN */
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 0, sizeof(cl_mem), &AT->x_mid);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 1, sizeof(cl_mem), &TL->rms_ffn.w);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 2, sizeof(cl_mem), &AT->xb_ffn);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 3, sizeof(cl_mem), &AT->inv_ffn);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 4, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 5, sizeof(int), &d);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 6, sizeof(float), &fcfg->rms_eps);
    train_enqueue_k(ocl, ocl->k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);

    train_run_sgemm(ocl, SGEMM_NT, AT->xb_ffn, w1, AT->h1, AT->h1, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NT);
    train_run_sgemm(ocl, SGEMM_NT, AT->xb_ffn, w3, AT->h3, AT->h3, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NT);

    int total_ff = N_tok * d_ff;
    if ((total_ff & 3) == 0) {
        int n4 = total_ff >> 2;
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd_f4, 0, sizeof(cl_mem), &AT->h1);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd_f4, 1, sizeof(cl_mem), &AT->h3);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd_f4, 2, sizeof(cl_mem), &AT->h_silu);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd_f4, 3, sizeof(int), &n4);
        size_t l_sf = 256, g_sf = ((size_t)(n4 + 255) / 256) * 256;
        train_enqueue_k(ocl, ocl->k_swiglu_fwd_f4, 1, &g_sf, &l_sf, pp, PROF_ELEM);
    } else {
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd, 0, sizeof(cl_mem), &AT->h1);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd, 1, sizeof(cl_mem), &AT->h3);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd, 2, sizeof(cl_mem), &AT->h_silu);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd, 3, sizeof(int), &total_ff);
        size_t l_sf = 256, g_sf = ((size_t)(total_ff + 255) / 256) * 256;
        train_enqueue_k(ocl, ocl->k_swiglu_fwd, 1, &g_sf, &l_sf, pp, PROF_ELEM);
    }

    if (subln) {
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 0, sizeof(cl_mem), &AT->h_silu);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 1, sizeof(cl_mem), &TL->rms_sub_ffn.w);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 2, sizeof(cl_mem), &AT->ffn_sub);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 3, sizeof(cl_mem), &AT->inv_sub_ffn);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 5, sizeof(int), &d_ff);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 6, sizeof(float), &fcfg->rms_eps);
        train_enqueue_k(ocl, ocl->k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);
    }
    train_run_sgemm(ocl, SGEMM_NT, subln ? AT->ffn_sub : AT->h_silu, w2, AT->x_mid, dev->d_x_act[l + 1], N_tok, d, d_ff, 1.0f, pp, PROF_SGEMM_NT);
}


#endif /* SIL_HAVE_OPENCL */
