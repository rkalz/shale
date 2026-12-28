#include "backends/opencl/gpu_engine_internal.h"

#if SIL_HAVE_OPENCL

void gpu_enqueue_gemv(SilGpuState* st, const GpuMat* gm, cl_mem x, cl_mem y, int add_res) {
    int quant = st->m->cfg.quant_type;
    cl_kernel k = st->k_gemv;
    int arg = 0;
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &gm->qs);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &gm->scales);
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &x);
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &y);
    g_ocl.clSetKernelArg(k, arg++, sizeof(int), &gm->rows);
    g_ocl.clSetKernelArg(k, arg++, sizeof(int), &gm->cols);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, arg++, sizeof(int), &gm->pcols);
    g_ocl.clSetKernelArg(k, arg++, sizeof(int), &add_res);

    size_t lws = (st->backend == SIL_BACKEND_HD4000) ? 128 : 256;
    size_t rows_per_wg;
    if (st->backend == SIL_BACKEND_HD4000) {
        rows_per_wg = (quant == SIL_QUANT_T158) ? 32 : ((quant == SIL_QUANT_Q4_0) ? 16 : 8);
    } else {
        rows_per_wg = (quant == SIL_QUANT_T158) ? 64 : (quant == SIL_QUANT_Q4_0 ? 32 : 8);
    }
    size_t gws = ((size_t)(gm->rows + rows_per_wg - 1) / rows_per_wg) * lws;
    g_ocl.clEnqueueNDRangeKernel(st->queue, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

void gpu_enqueue_ffn_gate_up(SilGpuState* st, const GpuMat* w1, const GpuMat* w3, cl_mem x, cl_mem y) {
    int quant = st->m->cfg.quant_type;
    cl_kernel k = st->k_ffn_gate_up;
    int arg = 0;
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &w1->qs);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &w1->scales);
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &w3->qs);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &w3->scales);
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &x);
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &y);
    g_ocl.clSetKernelArg(k, arg++, sizeof(int), &w1->rows);
    g_ocl.clSetKernelArg(k, arg++, sizeof(int), &w1->cols);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, arg++, sizeof(int), &w1->pcols);

    size_t lws = (st->backend == SIL_BACKEND_HD4000) ? 128 : 256;
    size_t rows_per_wg;
    if (st->backend == SIL_BACKEND_HD4000) {
        rows_per_wg = (quant == SIL_QUANT_T158) ? 32 : ((quant == SIL_QUANT_Q4_0) ? 16 : 8);
    } else {
        rows_per_wg = (quant == SIL_QUANT_T158) ? 64 : (quant == SIL_QUANT_Q4_0 ? 32 : 8);
    }
    size_t gws = ((size_t)(w1->rows + rows_per_wg - 1) / rows_per_wg) * lws;
    g_ocl.clEnqueueNDRangeKernel(st->queue, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

void gpu_enqueue_mega_tokens(SilGpuState* st, int32_t start_tok, int32_t start_pos, int n_steps_arg) {
    const SilConfig* c = &st->m->cfg;
    cl_kernel k = st->k_mega;
    int a = 0;
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_token_emb);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_all_norms);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_all_qs);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_all_scales);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_layer_meta);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_rope_cos);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_rope_sin);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_x);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_xb);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_xb2);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_hb);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_hb2);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_q);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_k);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_v);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_att);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_k_cache);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_v_cache);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_logits);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_bar_cnt);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_bar_gen);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_out_tok);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &start_tok);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &start_pos);
    int af = (int)c->arch_flags;
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &af);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->vocab_size);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->d_model);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->n_layers);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->n_heads);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->n_kv_heads);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->head_dim);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->d_ff);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->max_seq_len);
    g_ocl.clSetKernelArg(k, a++, sizeof(float), &c->rms_eps);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &st->mega_lm_qoff);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &st->mega_lm_soff);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &st->mega_rms_final_off);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &n_steps_arg);

    size_t lws = st->mega_lws ? st->mega_lws : 256;
    size_t gws = (st->backend == SIL_BACKEND_GT740M_MEGA) ? 2048 : lws;
    g_ocl.clEnqueueNDRangeKernel(st->queue, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

int gpu_forward_tokens_mega(SilGpuState* st, int32_t start_tok, int32_t start_pos, int n_steps, int32_t* out_toks) {
    if (!st || (st->backend != SIL_BACKEND_GT740M_MEGA && st->backend != SIL_BACKEND_HD4000_MEGA) || !out_toks) return -1;
    const SilConfig* c = &st->m->cfg;
    if (n_steps < 1 || n_steps > 256 || start_pos < 0 || start_pos + n_steps > c->max_seq_len) return -1;
    if (start_tok < 0 || start_tok >= c->vocab_size) start_tok = 0;

    gpu_enqueue_mega_tokens(st, start_tok, start_pos, n_steps);
    g_ocl.clEnqueueReadBuffer(st->queue, st->d_out_tok, CL_TRUE, 0, (size_t)n_steps * sizeof(int32_t), out_toks, 0, NULL, NULL);
    return 0;
}

/* Shale-bespoke FFN enqueue: fused W1 + gate-driven W3 ReLU^2 zero-skipping */
void gpu_enqueue_ffn_shale_relu2(SilGpuState* st, const GpuLayer* G) {
    gpu_enqueue_ffn_gate_up(st, &G->w1, &G->w3, st->d_xb, st->d_hb);
}

/* External-model compatibility FFN enqueue: dense W1 + W3 + SiLU SwiGLU */
void gpu_enqueue_ffn_compat_silu(SilGpuState* st, const GpuLayer* G) {
    const SilConfig* c = &st->m->cfg;
    gpu_enqueue_gemv(st, &G->w1, st->d_xb, st->d_hb, 0);
    gpu_enqueue_gemv(st, &G->w3, st->d_xb, st->d_hb2, 0);
    int use_silu = 1;
    g_ocl.clSetKernelArg(st->k_swiglu, 0, sizeof(cl_mem), &st->d_hb);
    g_ocl.clSetKernelArg(st->k_swiglu, 1, sizeof(cl_mem), &st->d_hb2);
    g_ocl.clSetKernelArg(st->k_swiglu, 2, sizeof(int), &c->d_ff);
    g_ocl.clSetKernelArg(st->k_swiglu, 3, sizeof(int), &use_silu);
    size_t l_sg = (st->backend == SIL_BACKEND_HD4000) ? 128 : 256;
    size_t g_sg = ((size_t)(c->d_ff + l_sg - 1) / l_sg) * l_sg;
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_swiglu, 1, NULL, &g_sg, &l_sg, 0, NULL, NULL);
}

int32_t gpu_forward_token(SilGpuState* st, int32_t token, int32_t pos, float* out_logits) {
    const SilConfig* c = &st->m->cfg;
    if (token < 0 || token >= c->vocab_size) token = 0;

    if (st->backend == SIL_BACKEND_GT740M_MEGA || st->backend == SIL_BACKEND_HD4000_MEGA) {
        int32_t out_tok = 0;
        gpu_forward_tokens_mega(st, token, pos, 1, &out_tok);
        if (out_logits) {
            g_ocl.clEnqueueReadBuffer(st->queue, st->d_logits, CL_TRUE, 0, (size_t)c->vocab_size * sizeof(float), out_logits, 0, NULL, NULL);
        }
        return out_tok;
    }

    int32_t d = c->d_model;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int32_t half_hd = c->head_dim / 2;
    size_t lws_norm = (st->backend == SIL_BACKEND_HD4000) ? 128 : 256;
    size_t lws_attn = (st->backend == SIL_BACKEND_HD4000) ? 64 : 32;

    /* 1. Embedding lookup */
    g_ocl.clSetKernelArg(st->k_embed, 0, sizeof(cl_mem), &st->d_token_emb);
    g_ocl.clSetKernelArg(st->k_embed, 1, sizeof(cl_mem), &st->d_x);
    g_ocl.clSetKernelArg(st->k_embed, 2, sizeof(int), &token);
    g_ocl.clSetKernelArg(st->k_embed, 3, sizeof(int), &d);
    size_t g_emb = ((size_t)(d + 127) / 128) * 128;
    size_t l_emb = 128;
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_embed, 1, NULL, &g_emb, &l_emb, 0, NULL, NULL);

    for (int l = 0; l < c->n_layers; l++) {
        const GpuLayer* G = &st->d_layers[l];
        int layer_kv_off = l * c->max_seq_len * kv_dim;

        /* RMSNorm att */
        g_ocl.clSetKernelArg(st->k_rmsnorm, 0, sizeof(cl_mem), &st->d_x);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 1, sizeof(cl_mem), &G->rms_att);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 2, sizeof(cl_mem), &st->d_xb);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 3, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 4, sizeof(float), &c->rms_eps);
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm, 1, NULL, &lws_norm, &lws_norm, 0, NULL, NULL);

        /* Q, K, V */
        gpu_enqueue_gemv(st, &G->wq, st->d_xb, st->d_q, 0);
        gpu_enqueue_gemv(st, &G->wk, st->d_xb, st->d_k, 0);
        gpu_enqueue_gemv(st, &G->wv, st->d_xb, st->d_v, 0);

        /* RoPE + KV write */
        int a = 0;
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_q);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_k);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_v);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_k_cache);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_v_cache);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_rope_cos);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_rope_sin);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(int), &pos);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(int), &c->n_heads);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(int), &c->n_kv_heads);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(int), &c->head_dim);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(int), &layer_kv_off);
        size_t l_rk = 64;
        size_t g_rk = ((size_t)(c->n_heads * half_hd + 63) / 64) * 64;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rope_kv, 1, NULL, &g_rk, &l_rk, 0, NULL, NULL);

        if (c->arch_flags & (SIL_FLAG_QKNORM | SIL_FLAG_VRES)) {
            int af = (int)c->arch_flags;
            int qa = 0;
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(cl_mem), &st->d_q);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(cl_mem), &st->d_k);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(cl_mem), &st->d_k_cache);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(cl_mem), &st->d_v_cache);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(cl_mem), &st->d_v);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &pos);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &c->n_heads);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &c->n_kv_heads);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &c->head_dim);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &layer_kv_off);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &l);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &af);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(float), &c->rms_eps);
            size_t l_qv = (st->backend == SIL_BACKEND_HD4000) ? 64 : 32;
            size_t g_qv = (size_t)c->n_heads * l_qv;
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_qknorm_vres, 1, NULL, &g_qv, &l_qv, 0, NULL, NULL);
        }

        /* GQA Attention */
        a = 0;
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(cl_mem), &st->d_q);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(cl_mem), &st->d_k_cache);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(cl_mem), &st->d_v_cache);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(cl_mem), &st->d_xb2);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &pos);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &c->n_heads);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &c->n_kv_heads);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &c->head_dim);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &layer_kv_off);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(cl_mem), &st->d_att);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &c->max_seq_len);
        size_t g_att = (size_t)c->n_heads * lws_attn;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_attn, 1, NULL, &g_att, &lws_attn, 0, NULL, NULL);

        /* SubLN att + O-proj + residual */
        if (c->use_subln) {
            int qd = c->n_heads * c->head_dim;
            g_ocl.clSetKernelArg(st->k_rmsnorm, 0, sizeof(cl_mem), &st->d_xb2);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 1, sizeof(cl_mem), &G->rms_sub_att);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 2, sizeof(cl_mem), &st->d_xb2);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 3, sizeof(int), &qd);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 4, sizeof(float), &c->rms_eps);
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm, 1, NULL, &lws_norm, &lws_norm, 0, NULL, NULL);
        }
        gpu_enqueue_gemv(st, &G->wo, st->d_xb2, st->d_x, 1);

        /* RMSNorm FFN */
        g_ocl.clSetKernelArg(st->k_rmsnorm, 0, sizeof(cl_mem), &st->d_x);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 1, sizeof(cl_mem), &G->rms_ffn);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 2, sizeof(cl_mem), &st->d_xb);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 3, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 4, sizeof(float), &c->rms_eps);
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm, 1, NULL, &lws_norm, &lws_norm, 0, NULL, NULL);

        /* Shale bespoke sparse ReLU^2-GLU vs external-model SiLU SwiGLU + SubLN ffn + W2 residual */
        if (c->arch_flags & SIL_FLAG_SILU) {
            gpu_enqueue_ffn_compat_silu(st, G);
        } else {
            gpu_enqueue_ffn_shale_relu2(st, G);
        }
        if (c->use_subln) {
            g_ocl.clSetKernelArg(st->k_rmsnorm, 0, sizeof(cl_mem), &st->d_hb);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 1, sizeof(cl_mem), &G->rms_sub_ffn);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 2, sizeof(cl_mem), &st->d_hb);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 3, sizeof(int), &c->d_ff);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 4, sizeof(float), &c->rms_eps);
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm, 1, NULL, &lws_norm, &lws_norm, 0, NULL, NULL);
        }
        gpu_enqueue_gemv(st, &G->w2, st->d_hb, st->d_x, 1);
    }

    /* Final RMSNorm + LM Head + Argmax */
    g_ocl.clSetKernelArg(st->k_rmsnorm, 0, sizeof(cl_mem), &st->d_x);
    g_ocl.clSetKernelArg(st->k_rmsnorm, 1, sizeof(cl_mem), &st->d_rms_final);
    g_ocl.clSetKernelArg(st->k_rmsnorm, 2, sizeof(cl_mem), &st->d_xb);
    g_ocl.clSetKernelArg(st->k_rmsnorm, 3, sizeof(int), &d);
    g_ocl.clSetKernelArg(st->k_rmsnorm, 4, sizeof(float), &c->rms_eps);
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm, 1, NULL, &lws_norm, &lws_norm, 0, NULL, NULL);

    gpu_enqueue_gemv(st, &st->d_lm_head, st->d_xb, st->d_logits, 0);

    if (c->arch_flags & SIL_FLAG_SOFTCAP) {
        float sc_val = SIL_SOFTCAP_VAL;
        g_ocl.clSetKernelArg(st->k_softcap, 0, sizeof(cl_mem), &st->d_logits);
        g_ocl.clSetKernelArg(st->k_softcap, 1, sizeof(int), &c->vocab_size);
        g_ocl.clSetKernelArg(st->k_softcap, 2, sizeof(float), &sc_val);
        size_t l_sc = 256, g_sc = ((size_t)(c->vocab_size + 255) / 256) * 256;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_softcap, 1, NULL, &g_sc, &l_sc, 0, NULL, NULL);
    }

    g_ocl.clSetKernelArg(st->k_argmax, 0, sizeof(cl_mem), &st->d_logits);
    g_ocl.clSetKernelArg(st->k_argmax, 1, sizeof(cl_mem), &st->d_out_tok);
    g_ocl.clSetKernelArg(st->k_argmax, 2, sizeof(int), &c->vocab_size);
    size_t g_am = (st->backend == SIL_BACKEND_HD4000) ? 128 : 512;
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_argmax, 1, NULL, &g_am, &g_am, 0, NULL, NULL);

    int32_t out_tok = 0;
    if (st->backend == SIL_BACKEND_HD4000) {
        cl_int err = 0;
        int32_t* ptok = (int32_t*)g_ocl.clEnqueueMapBuffer(st->queue, st->d_out_tok, CL_TRUE, CL_MAP_READ, 0, sizeof(int32_t), 0, NULL, NULL, &err);
        out_tok = *ptok;
        g_ocl.clEnqueueUnmapMemObject(st->queue, st->d_out_tok, ptok, 0, NULL, NULL);
        if (out_logits) {
            float* plog = (float*)g_ocl.clEnqueueMapBuffer(st->queue, st->d_logits, CL_TRUE, CL_MAP_READ, 0, (size_t)c->vocab_size * sizeof(float), 0, NULL, NULL, &err);
            memcpy(out_logits, plog, (size_t)c->vocab_size * sizeof(float));
            g_ocl.clEnqueueUnmapMemObject(st->queue, st->d_logits, plog, 0, NULL, NULL);
        }
    } else {
        g_ocl.clEnqueueReadBuffer(st->queue, st->d_out_tok, CL_TRUE, 0, sizeof(int32_t), &out_tok, 0, NULL, NULL);
        if (out_logits) {
            g_ocl.clEnqueueReadBuffer(st->queue, st->d_logits, CL_TRUE, 0, (size_t)c->vocab_size * sizeof(float), out_logits, 0, NULL, NULL);
        }
    }
    return out_tok;
}


const char* gpu_device_name(const SilGpuState* st) {
    return st ? st->dev_name : "none";
}

#else
SilGpuState* gpu_state_create_kv(const SilModel* m, SilGpuBackend backend, SilKvType kv_type, const char* kernel_dir) {
    (void)m; (void)backend; (void)kv_type; (void)kernel_dir;
    return NULL;
}
SilGpuState* gpu_state_create(const SilModel* m, SilGpuBackend backend, const char* kernel_dir) {
    (void)m; (void)backend; (void)kernel_dir;
    return NULL;
}
void gpu_state_free(SilGpuState* st) { (void)st; }
void gpu_state_reset_kv(SilGpuState* st) { (void)st; }
void gpu_warmup(SilGpuState* st) { (void)st; }
int32_t gpu_forward_token(SilGpuState* st, int32_t token, int32_t pos, float* out_logits) {
    (void)st; (void)token; (void)pos; (void)out_logits;
    return -1;
}
int gpu_forward_tokens_mega(SilGpuState* st, int32_t start_tok, int32_t start_pos, int n_steps, int32_t* out_toks) {
    (void)st; (void)start_tok; (void)start_pos; (void)n_steps; (void)out_toks;
    return -1;
}
int gpu_prefill_tokens(SilGpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    (void)st; (void)tokens; (void)n_tokens; (void)start_pos;
    return -1;
}
int gpu_forward_batch_submit(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, float* out_logits_batch) {
    (void)st; (void)tokens; (void)K; (void)start_pos; (void)out_logits_batch;
    return -1;
}
int gpu_forward_batch_tokens_submit(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, int32_t* out_toks_batch) {
    (void)st; (void)tokens; (void)K; (void)start_pos; (void)out_toks_batch;
    return -1;
}
int gpu_forward_batch_wait(SilGpuState* st) { (void)st; return -1; }
int gpu_forward_batch(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, float* out_logits_batch) {
    (void)st; (void)tokens; (void)K; (void)start_pos; (void)out_logits_batch;
    return -1;
}
const char* gpu_device_name(const SilGpuState* st) { (void)st; return "disabled"; }
#endif
