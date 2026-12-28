#include "backends/opencl/gpu_engine_internal.h"

#if SIL_HAVE_OPENCL

static void enqueue_gemm_batch(SilGpuState* st, const GpuMat* gm, cl_mem X, cl_mem Y, int K, int sx, int sy, int add_res) {
    int quant = st->m->cfg.quant_type;
    cl_kernel k = st->k_gemm_batch;
    int a = 0;
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &gm->qs);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &gm->scales);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &X);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &Y);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &gm->rows);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &gm->cols);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, a++, sizeof(int), &gm->pcols);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &K);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &sx);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &sy);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &add_res);

    size_t lws = 256;
    size_t rows_per_wg = (quant == SIL_QUANT_T158) ? 64 : (quant == SIL_QUANT_Q4_0 ? 32 : 8);
    size_t gws = ((size_t)(gm->rows + rows_per_wg - 1) / rows_per_wg) * lws;
    g_ocl.clEnqueueNDRangeKernel(st->queue, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static int gpu_forward_batch_core(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, int skip_lm_head) {
    if (!st || st->backend != SIL_BACKEND_GT740M || K < 1 || K > GPU_MAX_BATCH) return -1;
    const SilConfig* c = &st->m->cfg;
    int32_t d = c->d_model;
    int32_t q_dim = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;

    g_ocl.clEnqueueWriteBuffer(st->queue, st->d_batch_toks, CL_FALSE, 0, (size_t)K * sizeof(int32_t), tokens, 0, NULL, NULL);
    g_ocl.clSetKernelArg(st->k_embed_batch, 0, sizeof(cl_mem), &st->d_token_emb);
    g_ocl.clSetKernelArg(st->k_embed_batch, 1, sizeof(cl_mem), &st->d_x);
    g_ocl.clSetKernelArg(st->k_embed_batch, 2, sizeof(cl_mem), &st->d_batch_toks);
    g_ocl.clSetKernelArg(st->k_embed_batch, 3, sizeof(int), &d);
    g_ocl.clSetKernelArg(st->k_embed_batch, 4, sizeof(int), &K);
    size_t l_eb = 128, g_eb = ((size_t)(K * d + 127) / 128) * 128;
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_embed_batch, 1, NULL, &g_eb, &l_eb, 0, NULL, NULL);

    size_t l_norm = 256, g_norm = (size_t)K * 256;
    for (int l = 0; l < c->n_layers; l++) {
        const GpuLayer* G = &st->d_layers[l];
        int layer_kv_off = l * c->max_seq_len * kv_dim;

        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 0, sizeof(cl_mem), &st->d_x);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 1, sizeof(cl_mem), &G->rms_att);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 2, sizeof(cl_mem), &st->d_xb);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 3, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 4, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 5, sizeof(float), &c->rms_eps);
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm_batch, 1, NULL, &g_norm, &l_norm, 0, NULL, NULL);

        enqueue_gemm_batch(st, &G->wq, st->d_xb, st->d_q, K, d, q_dim, 0);
        enqueue_gemm_batch(st, &G->wk, st->d_xb, st->d_k, K, d, kv_dim, 0);
        enqueue_gemm_batch(st, &G->wv, st->d_xb, st->d_v, K, d, kv_dim, 0);

        int a = 0;
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_q);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_k);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_v);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_k_cache);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_v_cache);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_rope_cos);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_rope_sin);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &start_pos);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &K);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &c->n_heads);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &c->n_kv_heads);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &c->head_dim);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &layer_kv_off);
        size_t l_rk = 128, g_rk = (size_t)K * 128;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rope_kv_batch, 1, NULL, &g_rk, &l_rk, 0, NULL, NULL);

        if (c->arch_flags & (SIL_FLAG_QKNORM | SIL_FLAG_VRES)) {
            int af = (int)c->arch_flags;
            int qa = 0;
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(cl_mem), &st->d_q);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(cl_mem), &st->d_k);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(cl_mem), &st->d_k_cache);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(cl_mem), &st->d_v_cache);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(cl_mem), &st->d_v);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &start_pos);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &K);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &c->n_heads);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &c->n_kv_heads);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &c->head_dim);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &layer_kv_off);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &l);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &af);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(float), &c->rms_eps);
            size_t l_qb = 32, g_qb = (size_t)K * c->n_heads * 32;
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_qknorm_vres_batch, 1, NULL, &g_qb, &l_qb, 0, NULL, NULL);
        }

        a = 0;
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(cl_mem), &st->d_q);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(cl_mem), &st->d_k_cache);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(cl_mem), &st->d_v_cache);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(cl_mem), &st->d_xb2);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &start_pos);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &K);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &c->n_heads);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &c->n_kv_heads);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &c->head_dim);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &layer_kv_off);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(cl_mem), &st->d_att);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &c->max_seq_len);
        size_t l_ab = 32, g_ab = (size_t)K * c->n_heads * 32;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_attn_batch, 1, NULL, &g_ab, &l_ab, 0, NULL, NULL);

        if (c->use_subln) {
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 0, sizeof(cl_mem), &st->d_xb2);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 1, sizeof(cl_mem), &G->rms_sub_att);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 2, sizeof(cl_mem), &st->d_xb2);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 3, sizeof(int), &q_dim);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 4, sizeof(int), &q_dim);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 5, sizeof(float), &c->rms_eps);
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm_batch, 1, NULL, &g_norm, &l_norm, 0, NULL, NULL);
        }
        enqueue_gemm_batch(st, &G->wo, st->d_xb2, st->d_x, K, q_dim, d, 1);

        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 0, sizeof(cl_mem), &st->d_x);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 1, sizeof(cl_mem), &G->rms_ffn);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 2, sizeof(cl_mem), &st->d_xb);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 3, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 4, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 5, sizeof(float), &c->rms_eps);
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm_batch, 1, NULL, &g_norm, &l_norm, 0, NULL, NULL);

        enqueue_gemm_batch(st, &G->w1, st->d_xb, st->d_hb,  K, d, c->d_ff, 0);
        enqueue_gemm_batch(st, &G->w3, st->d_xb, st->d_hb2, K, d, c->d_ff, 0);

        int use_silu = (c->arch_flags & SIL_FLAG_SILU) ? 1 : 0;
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 0, sizeof(cl_mem), &st->d_hb);
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 1, sizeof(cl_mem), &st->d_hb2);
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 2, sizeof(int), &c->d_ff);
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 3, sizeof(int), &c->d_ff);
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 4, sizeof(int), &K);
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 5, sizeof(int), &use_silu);
        size_t l_sb = 256, g_sb = ((size_t)(c->d_ff + 255) / 256) * 256;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_swiglu_batch, 1, NULL, &g_sb, &l_sb, 0, NULL, NULL);

        if (c->use_subln) {
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 0, sizeof(cl_mem), &st->d_hb);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 1, sizeof(cl_mem), &G->rms_sub_ffn);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 2, sizeof(cl_mem), &st->d_hb);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 3, sizeof(int), &c->d_ff);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 4, sizeof(int), &c->d_ff);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 5, sizeof(float), &c->rms_eps);
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm_batch, 1, NULL, &g_norm, &l_norm, 0, NULL, NULL);
        }
        enqueue_gemm_batch(st, &G->w2, st->d_hb, st->d_x, K, c->d_ff, d, 1);
    }
    if (skip_lm_head) return 0;

    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 0, sizeof(cl_mem), &st->d_x);
    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 1, sizeof(cl_mem), &st->d_rms_final);
    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 2, sizeof(cl_mem), &st->d_xb);
    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 3, sizeof(int), &d);
    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 4, sizeof(int), &d);
    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 5, sizeof(float), &c->rms_eps);
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm_batch, 1, NULL, &g_norm, &l_norm, 0, NULL, NULL);

    enqueue_gemm_batch(st, &st->d_lm_head, st->d_xb, st->d_logits, K, d, c->vocab_size, 0);
    if (c->arch_flags & SIL_FLAG_SOFTCAP) {
        int total_l = K * c->vocab_size;
        float sc_val = SIL_SOFTCAP_VAL;
        g_ocl.clSetKernelArg(st->k_softcap, 0, sizeof(cl_mem), &st->d_logits);
        g_ocl.clSetKernelArg(st->k_softcap, 1, sizeof(int), &total_l);
        g_ocl.clSetKernelArg(st->k_softcap, 2, sizeof(float), &sc_val);
        size_t l_sc = 256, g_sc = ((size_t)(total_l + 255) / 256) * 256;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_softcap, 1, NULL, &g_sc, &l_sc, 0, NULL, NULL);
    }
    return 0;
}

int gpu_forward_batch_submit(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, float* out_logits_batch) {
    int rc = gpu_forward_batch_core(st, tokens, K, start_pos, 0);
    if (rc != 0) return rc;
    g_ocl.clEnqueueReadBuffer(st->queue, st->d_logits, CL_FALSE, 0,
        (size_t)K * st->m->cfg.vocab_size * sizeof(float), out_logits_batch, 0, NULL, NULL);
    g_ocl.clFlush(st->queue);
    return 0;
}

int gpu_forward_batch_tokens_submit(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, int32_t* out_toks_batch) {
    int rc = gpu_forward_batch_core(st, tokens, K, start_pos, 0);
    if (rc != 0) return rc;
    const SilConfig* c = &st->m->cfg;
    g_ocl.clSetKernelArg(st->k_argmax_batch, 0, sizeof(cl_mem), &st->d_logits);
    g_ocl.clSetKernelArg(st->k_argmax_batch, 1, sizeof(cl_mem), &st->d_out_tok);
    g_ocl.clSetKernelArg(st->k_argmax_batch, 2, sizeof(int), &K);
    g_ocl.clSetKernelArg(st->k_argmax_batch, 3, sizeof(int), &c->vocab_size);
    size_t l_ab = 256, g_ab = (size_t)K * 256u;
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_argmax_batch, 1, NULL, &g_ab, &l_ab, 0, NULL, NULL);
    g_ocl.clEnqueueReadBuffer(st->queue, st->d_out_tok, CL_FALSE, 0,
        (size_t)K * sizeof(int32_t), out_toks_batch, 0, NULL, NULL);
    g_ocl.clFlush(st->queue);
    return 0;
}

int gpu_forward_batch_wait(SilGpuState* st) {
    if (!st) return -1;
    g_ocl.clFinish(st->queue);
    return 0;
}

int gpu_forward_batch(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, float* out_logits_batch) {
    int rc = gpu_forward_batch_submit(st, tokens, K, start_pos, out_logits_batch);
    if (rc != 0) return rc;
    return gpu_forward_batch_wait(st);
}

int gpu_prefill_tokens(SilGpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!st || !tokens || n_tokens <= 0) return 0;
    const SilConfig* c = &st->m->cfg;
    if (start_pos < 0 || start_pos + n_tokens > c->max_seq_len) return -1;

    if (st->backend == SIL_BACKEND_GT740M_MEGA || st->backend == SIL_BACKEND_HD4000_MEGA) {
        int max_chunk = (st->backend == SIL_BACKEND_HD4000_MEGA) ? 16 : 64;
        int off = 0;
        while (off < n_tokens) {
            int rem = n_tokens - off;
            int chunk = (rem > max_chunk) ? max_chunk : rem;
            g_ocl.clEnqueueWriteBuffer(st->queue, st->d_out_tok, CL_TRUE, 0,
                                       (size_t)chunk * sizeof(int32_t), tokens + off, 0, NULL, NULL);
            gpu_enqueue_mega_tokens(st, tokens[off], start_pos + off, -chunk);
            g_ocl.clFinish(st->queue);
            off += chunk;
        }
        return 0;
    }

    if (st->backend == SIL_BACKEND_GT740M) {
        int off = 0;
        while (off < n_tokens) {
            int rem = n_tokens - off;
            int K = (rem > GPU_MAX_BATCH) ? GPU_MAX_BATCH : rem;
            if (gpu_forward_batch_core(st, tokens + off, K, start_pos + off, 1) != 0) return -1;
            off += K;
        }
        g_ocl.clFinish(st->queue);
        return 0;
    }

    for (int i = 0; i < n_tokens; i++) {
        gpu_forward_token(st, tokens[i], start_pos + i, NULL);
    }
    return 0;
}


#endif /* SIL_HAVE_OPENCL */
