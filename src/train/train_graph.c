#include "train/train_internal.h"

#if SIL_HAVE_OPENCL

void train_run_fwd_bwd_microbatch(TrainDevCtx* dev,
                                   const int32_t* h_in, const int32_t* h_tgt, const int32_t* h_doc,
                                   int active_tgts, int grad_accum, int step_qat, float dw_beta,
                                   float orpo_lambda, int is_worker, int read_loss, double* out_loss, SilProfCtx* pp) {
    TrainOcl* ocl = dev->ocl;
    const SilConfig* fcfg = dev->cfg;
    int B = dev->B, S = dev->S, N_tok = dev->N_tok;
    int d = fcfg->d_model, q_dim = fcfg->n_heads * fcfg->head_dim;
    int kv_dim = fcfg->n_kv_heads * fcfg->head_dim, d_ff = fcfg->d_ff;
    int V = fcfg->vocab_size, L = fcfg->n_layers;
    int subln = dev->subln, use_qknorm = dev->use_qknorm, use_vres = dev->use_vres;
    float softcap = dev->softcap;

    if (dw_beta == 0.0f && is_worker) {
        train_enqueue_zero(ocl, dev->p_rms_final.dw, (int)dev->p_rms_final.elems, pp);
        for (int l = 0; l < L; l++) {
            train_enqueue_zero(ocl, dev->tlayers[l].rms_att.dw, (int)dev->tlayers[l].rms_att.elems, pp);
            train_enqueue_zero(ocl, dev->tlayers[l].rms_ffn.dw, (int)dev->tlayers[l].rms_ffn.elems, pp);
        }
    }

    g_ocl.clEnqueueWriteBuffer(ocl->queue, dev->d_in_toks,  CL_FALSE, 0, (size_t)N_tok * sizeof(int32_t), h_in,  0, NULL, NULL);
    g_ocl.clEnqueueWriteBuffer(ocl->queue, dev->d_tgt_toks, CL_FALSE, 0, (size_t)N_tok * sizeof(int32_t), h_tgt, 0, NULL, NULL);
    g_ocl.clEnqueueWriteBuffer(ocl->queue, dev->d_doc_ids,  CL_FALSE, 0, (size_t)N_tok * sizeof(int32_t), h_doc, 0, NULL, NULL);

    /* Embed fwd */
    g_ocl.clSetKernelArg(ocl->k_emb_fwd, 0, sizeof(cl_mem), &dev->p_emb.w);
    g_ocl.clSetKernelArg(ocl->k_emb_fwd, 1, sizeof(cl_mem), &dev->d_in_toks);
    g_ocl.clSetKernelArg(ocl->k_emb_fwd, 2, sizeof(cl_mem), &dev->d_x_act[0]);
    g_ocl.clSetKernelArg(ocl->k_emb_fwd, 3, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_emb_fwd, 4, sizeof(int), &d);
    size_t l_ef = 256, g_ef = ((size_t)(N_tok * d + 255) / 256) * 256;
    train_enqueue_k(ocl, ocl->k_emb_fwd, 1, &g_ef, &l_ef, pp, PROF_ELEM);

    size_t l_rf = 128, g_rf = (size_t)N_tok * 128;
    for (int l = 0; l < L; l++) {
        train_run_layer_fwd(dev, l, dev->grad_ckpt ? 0 : l, step_qat, is_worker, pp);
    }

    /* Final RMSNorm + LM Head + Cross Entropy */
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 0, sizeof(cl_mem), &dev->d_x_act[L]);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 1, sizeof(cl_mem), &dev->p_rms_final.w);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 2, sizeof(cl_mem), &dev->d_xb_final);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 3, sizeof(cl_mem), &dev->d_inv_final);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 4, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 5, sizeof(int), &d);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 6, sizeof(float), &fcfg->rms_eps);
    train_enqueue_k(ocl, ocl->k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);

    cl_mem w_lm = step_qat ? dev->p_emb.q : dev->p_emb.w;
    train_run_sgemm(ocl, SGEMM_NT, dev->d_xb_final, w_lm, dev->d_logits, dev->d_logits, N_tok, V, d, 0.0f, pp, PROF_SGEMM_NT);

    int is_orpo = (orpo_lambda > 0.0f && B >= 2 && (B & 1) == 0);
    float inv_N = is_orpo ? 1.0f : (1.0f / (float)(active_tgts * grad_accum));
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 0, sizeof(cl_mem), &dev->d_logits);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 1, sizeof(cl_mem), &dev->d_tgt_toks);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 2, sizeof(cl_mem), &dev->d_losses);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 3, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 4, sizeof(int), &V);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 5, sizeof(float), &inv_N);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 6, sizeof(float), &softcap);
    size_t l_ce = 256, g_ce = (size_t)N_tok * 256;
    train_enqueue_k(ocl, ocl->k_ce_fwd_bwd, 1, &g_ce, &l_ce, pp, PROF_CE);

    double orpo_loss_val = 0.0;
    if (is_orpo) {
        g_ocl.clEnqueueReadBuffer(ocl->queue, dev->d_losses, CL_TRUE, 0, (size_t)N_tok * sizeof(float), dev->h_losses, 0, NULL, NULL);
        int n_pairs = B / 2;
        for (int p = 0; p < n_pairs; p++) {
            int rw = 2 * p, rl = 2 * p + 1;
            double sw = 0.0, sl = 0.0;
            int cw = 0, cl = 0;
            for (int s = 0; s < S; s++) {
                if (h_tgt[rw * S + s] >= 0) { sw += dev->h_losses[rw * S + s]; cw++; }
                if (h_tgt[rl * S + s] >= 0) { sl += dev->h_losses[rl * S + s]; cl++; }
            }
            double avg_w = (cw > 0) ? (sw / (double)cw) : 0.0;
            double avg_l = (cl > 0) ? (sl / (double)cl) : 0.0;
            double pw = exp(-avg_w);
            double pl = exp(-avg_l);
            if (pw < 1e-7) pw = 1e-7; else if (pw > 1.0 - 1e-4) pw = 1.0 - 1e-4;
            if (pl < 1e-7) pl = 1e-7; else if (pl > 1.0 - 1e-4) pl = 1.0 - 1e-4;
            double delta = log(pw / (1.0 - pw)) - log(pl / (1.0 - pl));
            double l_or = (delta >= 0.0) ? log1p(exp(-delta)) : (-delta + log1p(exp(delta)));
            double sig_neg = 1.0 / (1.0 + exp(delta));
            double g_coef = (double)orpo_lambda * sig_neg;
            double denom = (double)n_pairs * (double)grad_accum;
            dev->h_seq_scales[rw] = (cw > 0) ? (float)((1.0 + g_coef / (1.0 - pw)) / ((double)cw * denom)) : 0.0f;
            dev->h_seq_scales[rl] = (cl > 0) ? (float)((-g_coef / (1.0 - pl)) / ((double)cl * denom)) : 0.0f;
            orpo_loss_val += avg_w + (double)orpo_lambda * l_or;
        }
        orpo_loss_val /= (double)n_pairs;
        g_ocl.clEnqueueWriteBuffer(ocl->queue, dev->d_seq_scales, CL_FALSE, 0, (size_t)B * sizeof(float), dev->h_seq_scales, 0, NULL, NULL);
        g_ocl.clSetKernelArg(ocl->k_scale_rows_by_seq, 0, sizeof(cl_mem), &dev->d_logits);
        g_ocl.clSetKernelArg(ocl->k_scale_rows_by_seq, 1, sizeof(cl_mem), &dev->d_seq_scales);
        g_ocl.clSetKernelArg(ocl->k_scale_rows_by_seq, 2, sizeof(int), &B);
        g_ocl.clSetKernelArg(ocl->k_scale_rows_by_seq, 3, sizeof(int), &S);
        g_ocl.clSetKernelArg(ocl->k_scale_rows_by_seq, 4, sizeof(int), &V);
        size_t total_dl = (size_t)N_tok * (size_t)V;
        size_t l_sr = 256, g_sr = ((total_dl + 255u) / 256u) * 256u;
        train_enqueue_k(ocl, ocl->k_scale_rows_by_seq, 1, &g_sr, &l_sr, pp, PROF_CE);
    }

    /* Backward: LM Head -> Final RMSNorm -> Layers -> Embed */
    train_run_sgemm(ocl, SGEMM_NN, dev->d_logits, w_lm, dev->d_xb, dev->d_xb, N_tok, d, V, 0.0f, pp, PROF_SGEMM_NN);
    train_run_sgemm(ocl, SGEMM_TN, dev->d_logits, dev->d_xb_final, dev->p_emb.dw, dev->p_emb.dw, V, d, N_tok, dw_beta, pp, PROF_SGEMM_TN);

    train_enqueue_zero(ocl, dev->d_x_cur, N_tok * d, pp);

    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 0, sizeof(cl_mem), &dev->d_xb);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 1, sizeof(cl_mem), &dev->d_x_act[L]);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 2, sizeof(cl_mem), &dev->p_rms_final.w);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 3, sizeof(cl_mem), &dev->d_inv_final);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 4, sizeof(cl_mem), &dev->d_x_cur);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 5, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 6, sizeof(int), &d);
    train_enqueue_k(ocl, ocl->k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 0, sizeof(cl_mem), &dev->d_xb);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 1, sizeof(cl_mem), &dev->d_x_act[L]);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 2, sizeof(cl_mem), &dev->d_inv_final);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 3, sizeof(cl_mem), &dev->p_rms_final.dw);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 4, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 5, sizeof(int), &d);
    size_t l_dw[2] = { 32, 8 };
    size_t g_dw[2] = { ((size_t)(d + 31) / 32) * 32, 8 };
    train_enqueue_k(ocl, ocl->k_rms_bwd_dw, 2, g_dw, l_dw, pp, PROF_ELEM);

    if (use_vres) train_enqueue_zero(ocl, dev->d_dv0_acc, N_tok * kv_dim, pp);

    for (int l = L - 1; l >= 0; l--) {
        int act_l = dev->grad_ckpt ? 0 : l;
        if (dev->grad_ckpt) train_run_layer_fwd(dev, l, 0, step_qat, is_worker, pp);
        TrainLayer* TL = &dev->tlayers[l];
        TrainLayer* AT = &dev->tlayers[act_l];
        cl_mem wq = (!is_worker && step_qat) ? TL->wq.q : TL->wq.w;
        cl_mem wk = (!is_worker && step_qat) ? TL->wk.q : TL->wk.w;
        cl_mem wv = (!is_worker && step_qat) ? TL->wv.q : TL->wv.w;
        cl_mem wo = (!is_worker && step_qat) ? TL->wo.q : TL->wo.w;
        cl_mem w1 = (!is_worker && step_qat) ? TL->w1.q : TL->w1.w;
        cl_mem w3 = (!is_worker && step_qat) ? TL->w3.q : TL->w3.w;
        cl_mem w2 = (!is_worker && step_qat) ? TL->w2.q : TL->w2.w;

        /* FFN bwd */
        if (subln) {
            train_run_sgemm(ocl, SGEMM_NN, dev->d_x_cur, w2, dev->d_ffn_sub, dev->d_ffn_sub, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NN);
            train_run_sgemm(ocl, SGEMM_TN, dev->d_x_cur, AT->ffn_sub, TL->w2.dw, TL->w2.dw, d, d_ff, N_tok, dw_beta, pp, PROF_SGEMM_TN);
            train_enqueue_zero(ocl, dev->d_h_silu, N_tok * d_ff, pp);

            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 0, sizeof(cl_mem), &dev->d_ffn_sub);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 1, sizeof(cl_mem), &AT->h_silu);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_sub_ffn.w);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 3, sizeof(cl_mem), &AT->inv_sub_ffn);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 4, sizeof(cl_mem), &dev->d_h_silu);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 5, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 6, sizeof(int), &d_ff);
            train_enqueue_k(ocl, ocl->k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 0, sizeof(cl_mem), &dev->d_ffn_sub);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 1, sizeof(cl_mem), &AT->h_silu);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 2, sizeof(cl_mem), &AT->inv_sub_ffn);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_sub_ffn.dw);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 5, sizeof(int), &d_ff);
            size_t g_dw_ff[2] = { ((size_t)(d_ff + 31) / 32) * 32, 8 };
            train_enqueue_k(ocl, ocl->k_rms_bwd_dw, 2, g_dw_ff, l_dw, pp, PROF_ELEM);
        } else {
            train_run_sgemm(ocl, SGEMM_NN, dev->d_x_cur, w2, dev->d_h_silu, dev->d_h_silu, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NN);
            train_run_sgemm(ocl, SGEMM_TN, dev->d_x_cur, AT->h_silu, TL->w2.dw, TL->w2.dw, d, d_ff, N_tok, dw_beta, pp, PROF_SGEMM_TN);
        }

        int total_ff = N_tok * d_ff;
        if ((total_ff & 3) == 0) {
            int n4 = total_ff >> 2;
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd_f4, 0, sizeof(cl_mem), &AT->h1);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd_f4, 1, sizeof(cl_mem), &AT->h3);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd_f4, 2, sizeof(cl_mem), &dev->d_h_silu);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd_f4, 3, sizeof(cl_mem), &dev->d_h1);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd_f4, 4, sizeof(cl_mem), &dev->d_h3);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd_f4, 5, sizeof(int), &n4);
            size_t l_sf = 256, g_sf = ((size_t)(n4 + 255) / 256) * 256;
            train_enqueue_k(ocl, ocl->k_swiglu_bwd_f4, 1, &g_sf, &l_sf, pp, PROF_ELEM);
        } else {
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 0, sizeof(cl_mem), &AT->h1);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 1, sizeof(cl_mem), &AT->h3);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 2, sizeof(cl_mem), &dev->d_h_silu);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 3, sizeof(cl_mem), &dev->d_h1);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 4, sizeof(cl_mem), &dev->d_h3);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 5, sizeof(int), &total_ff);
            size_t l_sf = 256, g_sf = ((size_t)(total_ff + 255) / 256) * 256;
            train_enqueue_k(ocl, ocl->k_swiglu_bwd, 1, &g_sf, &l_sf, pp, PROF_ELEM);
        }

        train_run_sgemm(ocl, SGEMM_NN, dev->d_h1, w1, dev->d_xb, dev->d_xb, N_tok, d, d_ff, 0.0f, pp, PROF_SGEMM_NN);
        train_run_sgemm(ocl, SGEMM_NN, dev->d_h3, w3, dev->d_xb, dev->d_xb, N_tok, d, d_ff, 1.0f, pp, PROF_SGEMM_NN);
        train_run_sgemm(ocl, SGEMM_TN, dev->d_h1, AT->xb_ffn, TL->w1.dw, TL->w1.dw, d_ff, d, N_tok, dw_beta, pp, PROF_SGEMM_TN);
        train_run_sgemm(ocl, SGEMM_TN, dev->d_h3, AT->xb_ffn, TL->w3.dw, TL->w3.dw, d_ff, d, N_tok, dw_beta, pp, PROF_SGEMM_TN);

        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 0, sizeof(cl_mem), &dev->d_xb);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 1, sizeof(cl_mem), &AT->x_mid);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_ffn.w);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 3, sizeof(cl_mem), &AT->inv_ffn);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 4, sizeof(cl_mem), &dev->d_x_cur);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 5, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 6, sizeof(int), &d);
        train_enqueue_k(ocl, ocl->k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 0, sizeof(cl_mem), &dev->d_xb);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 1, sizeof(cl_mem), &AT->x_mid);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 2, sizeof(cl_mem), &AT->inv_ffn);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_ffn.dw);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 5, sizeof(int), &d);
        train_enqueue_k(ocl, ocl->k_rms_bwd_dw, 2, g_dw, l_dw, pp, PROF_ELEM);

        /* Attention bwd */
        if (subln) {
            train_run_sgemm(ocl, SGEMM_NN, dev->d_x_cur, wo, dev->d_att_sub, dev->d_att_sub, N_tok, q_dim, d, 0.0f, pp, PROF_SGEMM_NN);
            train_run_sgemm(ocl, SGEMM_TN, dev->d_x_cur, AT->att_sub, TL->wo.dw, TL->wo.dw, d, q_dim, N_tok, dw_beta, pp, PROF_SGEMM_TN);
            train_enqueue_zero(ocl, dev->d_att_out, N_tok * q_dim, pp);

            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 0, sizeof(cl_mem), &dev->d_att_sub);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 1, sizeof(cl_mem), &AT->att_out);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_sub_att.w);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 3, sizeof(cl_mem), &AT->inv_sub_att);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 4, sizeof(cl_mem), &dev->d_att_out);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 5, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 6, sizeof(int), &q_dim);
            train_enqueue_k(ocl, ocl->k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 0, sizeof(cl_mem), &dev->d_att_sub);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 1, sizeof(cl_mem), &AT->att_out);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 2, sizeof(cl_mem), &AT->inv_sub_att);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_sub_att.dw);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 5, sizeof(int), &q_dim);
            size_t g_dw_q[2] = { ((size_t)(q_dim + 31) / 32) * 32, 8 };
            train_enqueue_k(ocl, ocl->k_rms_bwd_dw, 2, g_dw_q, l_dw, pp, PROF_ELEM);
        } else {
            train_run_sgemm(ocl, SGEMM_NN, dev->d_x_cur, wo, dev->d_att_out, dev->d_att_out, N_tok, q_dim, d, 0.0f, pp, PROF_SGEMM_NN);
            train_run_sgemm(ocl, SGEMM_TN, dev->d_x_cur, AT->att_out, TL->wo.dw, TL->wo.dw, d, q_dim, N_tok, dw_beta, pp, PROF_SGEMM_TN);
        }

        cl_kernel k_dq = (fcfg->head_dim <= 32 && S <= 128) ? ocl->k_attn_bwd_dq : ocl->k_attn_bwd_dq_s256;
        int a = 0;
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &dev->d_att_out);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &AT->k);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &AT->v);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &AT->p_probs);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &dev->d_s_buf);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &dev->d_q);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &dev->d_doc_ids);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(int), &B);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(int), &S);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(int), &fcfg->n_heads);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(int), &fcfg->n_kv_heads);
        g_ocl.clSetKernelArg(k_dq, a++, sizeof(int), &fcfg->head_dim);
        size_t l_af = 256, g_af = (size_t)B * fcfg->n_heads * (((size_t)S + 15u) / 16u) * 256u;
        train_enqueue_k(ocl, k_dq, 1, &g_af, &l_af, pp, PROF_ATTN_DQ);

        a = 0;
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &dev->d_att_out);
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &AT->q);
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &AT->p_probs);
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &dev->d_s_buf);
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &dev->d_k);
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &dev->d_v);
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(int), &B);
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(int), &S);
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(int), &fcfg->n_heads);
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(int), &fcfg->n_kv_heads);
        g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(int), &fcfg->head_dim);
        size_t l_dkv = 128, g_dkv = (size_t)B * fcfg->n_kv_heads * (((size_t)S + 15u) / 16u) * 128u;
        train_enqueue_k(ocl, ocl->k_attn_bwd_dkv, 1, &g_dkv, &l_dkv, pp, PROF_ATTN_DKV);

        if (use_vres) {
            int vrn = N_tok * kv_dim;
            size_t l256 = 256, g256 = ((size_t)(vrn + 255) / 256) * 256;
            if (l > 0) {
                g_ocl.clSetKernelArg(ocl->k_vres_bwd, 0, sizeof(cl_mem), &dev->d_v);
                g_ocl.clSetKernelArg(ocl->k_vres_bwd, 1, sizeof(cl_mem), &dev->d_dv0_acc);
                g_ocl.clSetKernelArg(ocl->k_vres_bwd, 2, sizeof(int), &vrn);
                train_enqueue_k(ocl, ocl->k_vres_bwd, 1, &g256, &l256, pp, PROF_ELEM);
            } else {
                g_ocl.clSetKernelArg(ocl->k_vec_add, 0, sizeof(cl_mem), &dev->d_v);
                g_ocl.clSetKernelArg(ocl->k_vec_add, 1, sizeof(cl_mem), &dev->d_dv0_acc);
                g_ocl.clSetKernelArg(ocl->k_vec_add, 2, sizeof(int), &vrn);
                train_enqueue_k(ocl, ocl->k_vec_add, 1, &g256, &l256, pp, PROF_ELEM);
            }
        }
        if (use_qknorm) {
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 0, sizeof(cl_mem), &dev->d_q);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 1, sizeof(cl_mem), &AT->q);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 2, sizeof(cl_mem), &AT->inv_q);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 3, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 4, sizeof(int), &fcfg->n_heads);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 5, sizeof(int), &fcfg->head_dim);
            size_t l32 = 32, g_qk = (size_t)N_tok * fcfg->n_heads * 32u;
            train_enqueue_k(ocl, ocl->k_qknorm_bwd, 1, &g_qk, &l32, pp, PROF_ELEM);

            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 0, sizeof(cl_mem), &dev->d_k);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 1, sizeof(cl_mem), &AT->k);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 2, sizeof(cl_mem), &AT->inv_k);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 4, sizeof(int), &fcfg->n_kv_heads);
            size_t g_kk = (size_t)N_tok * fcfg->n_kv_heads * 32u;
            train_enqueue_k(ocl, ocl->k_qknorm_bwd, 1, &g_kk, &l32, pp, PROF_ELEM);
        }

        int is_bwd = 1;
        g_ocl.clSetKernelArg(ocl->k_rope, 0, sizeof(cl_mem), &dev->d_q);
        g_ocl.clSetKernelArg(ocl->k_rope, 1, sizeof(cl_mem), &dev->d_rcos);
        g_ocl.clSetKernelArg(ocl->k_rope, 2, sizeof(cl_mem), &dev->d_rsin);
        g_ocl.clSetKernelArg(ocl->k_rope, 3, sizeof(int), &B);
        g_ocl.clSetKernelArg(ocl->k_rope, 4, sizeof(int), &S);
        g_ocl.clSetKernelArg(ocl->k_rope, 5, sizeof(int), &fcfg->n_heads);
        g_ocl.clSetKernelArg(ocl->k_rope, 6, sizeof(int), &fcfg->head_dim);
        g_ocl.clSetKernelArg(ocl->k_rope, 7, sizeof(int), &is_bwd);
        size_t l_rp = 128, g_rpq = ((size_t)(N_tok * q_dim / 2 + 127) / 128) * 128;
        train_enqueue_k(ocl, ocl->k_rope, 1, &g_rpq, &l_rp, pp, PROF_ELEM);

        g_ocl.clSetKernelArg(ocl->k_rope, 0, sizeof(cl_mem), &dev->d_k);
        g_ocl.clSetKernelArg(ocl->k_rope, 5, sizeof(int), &fcfg->n_kv_heads);
        size_t g_rpk = ((size_t)(N_tok * kv_dim / 2 + 127) / 128) * 128;
        train_enqueue_k(ocl, ocl->k_rope, 1, &g_rpk, &l_rp, pp, PROF_ELEM);

        train_run_sgemm(ocl, SGEMM_NN, dev->d_q, wq, dev->d_xb, dev->d_xb, N_tok, d, q_dim,  0.0f, pp, PROF_SGEMM_NN);
        train_run_sgemm(ocl, SGEMM_NN, dev->d_k, wk, dev->d_xb, dev->d_xb, N_tok, d, kv_dim, 1.0f, pp, PROF_SGEMM_NN);
        train_run_sgemm(ocl, SGEMM_NN, dev->d_v, wv, dev->d_xb, dev->d_xb, N_tok, d, kv_dim, 1.0f, pp, PROF_SGEMM_NN);
        train_run_sgemm(ocl, SGEMM_TN, dev->d_q, AT->xb_att, TL->wq.dw, TL->wq.dw, q_dim,  d, N_tok, dw_beta, pp, PROF_SGEMM_TN);
        train_run_sgemm(ocl, SGEMM_TN, dev->d_k, AT->xb_att, TL->wk.dw, TL->wk.dw, kv_dim, d, N_tok, dw_beta, pp, PROF_SGEMM_TN);
        train_run_sgemm(ocl, SGEMM_TN, dev->d_v, AT->xb_att, TL->wv.dw, TL->wv.dw, kv_dim, d, N_tok, dw_beta, pp, PROF_SGEMM_TN);

        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 0, sizeof(cl_mem), &dev->d_xb);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 1, sizeof(cl_mem), &dev->d_x_act[l]);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_att.w);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 3, sizeof(cl_mem), &AT->inv_att);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 4, sizeof(cl_mem), &dev->d_x_cur);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 5, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 6, sizeof(int), &d);
        train_enqueue_k(ocl, ocl->k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 0, sizeof(cl_mem), &dev->d_xb);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 1, sizeof(cl_mem), &dev->d_x_act[l]);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 2, sizeof(cl_mem), &AT->inv_att);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_att.dw);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 5, sizeof(int), &d);
        train_enqueue_k(ocl, ocl->k_rms_bwd_dw, 2, g_dw, l_dw, pp, PROF_ELEM);
    }

    /* Embed bwd */
    g_ocl.clSetKernelArg(ocl->k_emb_bwd, 0, sizeof(cl_mem), &dev->p_emb.dw);
    g_ocl.clSetKernelArg(ocl->k_emb_bwd, 1, sizeof(cl_mem), &dev->d_in_toks);
    g_ocl.clSetKernelArg(ocl->k_emb_bwd, 2, sizeof(cl_mem), &dev->d_x_cur);
    g_ocl.clSetKernelArg(ocl->k_emb_bwd, 3, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_emb_bwd, 4, sizeof(int), &d);
    size_t l_eb = 128, g_eb = ((size_t)(d + 127) / 128) * 128;
    train_enqueue_k(ocl, ocl->k_emb_bwd, 1, &g_eb, &l_eb, pp, PROF_ELEM);

    if (is_orpo) {
        *out_loss = orpo_loss_val;
    } else if (read_loss) {
        g_ocl.clEnqueueReadBuffer(ocl->queue, dev->d_losses, CL_TRUE, 0, (size_t)N_tok * sizeof(float), dev->h_losses, 0, NULL, NULL);
        double sum_l = 0.0;
        for (int i = 0; i < N_tok; i++) sum_l += dev->h_losses[i];
        *out_loss = sum_l / (double)active_tgts;
    } else {
        *out_loss = 0.0;
    }
}


SilThreadRet SIL_THREAD_CALL train_hd4k_worker_fn(void* arg) {
    Hd4kWorkerArgs* w = (Hd4kWorkerArgs*)arg;
    double t0 = t_now();
    double la = 0.0;
    size_t N_tok = (size_t)w->hd->N_tok;
    for (int i = 0; i < w->ga_count; i++) {
        int ga = w->ga_start + i;
        float dw_beta = (i == 0) ? 0.0f : 1.0f;
        double ml = 0.0;
        train_run_fwd_bwd_microbatch(w->hd,
                               w->h_in_all  + (size_t)ga * N_tok,
                               w->h_tgt_all + (size_t)ga * N_tok,
                               w->h_doc_all + (size_t)ga * N_tok,
                               w->active_tgts_all[ga],
                               w->grad_accum, w->step_qat, dw_beta, w->orpo_lambda, 1, w->read_loss, &ml, NULL);
        cl_int e = g_ocl.clFinish(w->hd->ocl->queue);
        if (e != CL_SUCCESS && w->err == CL_SUCCESS) w->err = e;
        la += ml;
    }
    w->elapsed_ms = (t_now() - t0) * 1000.0;
    w->loss_accum = la;
    return (SilThreadRet)0;
}


void train_rebalance_dual_gpu(int step, int start_step, int grad_accum,
                              int* ga_nv, int* ga_i, double d_nv_ms, double d_hd_ms,
                              double* ema_nv_mb, double* ema_hd_mb, int* bal_cooldown) {
    double cur_nv_mb = d_nv_ms / (double)(*ga_nv);
    double cur_hd_mb = d_hd_ms / (double)(*ga_i);
    if (cur_nv_mb >= 10.0 && cur_hd_mb >= 10.0) {
        if (*ema_nv_mb <= 0.0) { *ema_nv_mb = cur_nv_mb; *ema_hd_mb = cur_hd_mb; }
        else { *ema_nv_mb = 0.75 * (*ema_nv_mb) + 0.25 * cur_nv_mb; *ema_hd_mb = 0.75 * (*ema_hd_mb) + 0.25 * cur_hd_mb; }
        if (*bal_cooldown > 0) (*bal_cooldown)--;
        if (*bal_cooldown == 0 && (step - start_step) >= 5) {
            double cur_mk = ((*ga_nv) * (*ema_nv_mb) > (*ga_i) * (*ema_hd_mb)) ? ((*ga_nv) * (*ema_nv_mb)) : ((*ga_i) * (*ema_hd_mb));
            int best_i = *ga_i;
            double best_mk = cur_mk;
            for (int ci = 1; ci < grad_accum; ci++) {
                double p_nv = (double)(grad_accum - ci) * (*ema_nv_mb);
                double p_hd = (double)ci * (*ema_hd_mb);
                double mk = (p_nv > p_hd) ? p_nv : p_hd;
                if (mk < best_mk) { best_mk = mk; best_i = ci; }
            }
            if (best_i != *ga_i && best_mk < cur_mk * 0.94) {
                int next_i = *ga_i + ((best_i > *ga_i) ? 1 : -1);
                int next_nv = grad_accum - next_i;
                double next_mk = (next_nv * (*ema_nv_mb) > next_i * (*ema_hd_mb)) ? (next_nv * (*ema_nv_mb)) : (next_i * (*ema_hd_mb));
                printf("[DUAL-GPU] Rebalance after step %d: %d+%d -> %d+%d (nv=%.0fms/mb, hd4k=%.0fms/mb, pred %.0fms -> %.0fms)\n",
                       step, *ga_nv, *ga_i, next_nv, next_i, *ema_nv_mb, *ema_hd_mb, cur_mk, next_mk);
                fflush(stdout);
                *ga_i = next_i; *ga_nv = next_nv; *bal_cooldown = 10;
            }
        }
    }
}

#endif /* SIL_HAVE_OPENCL */
