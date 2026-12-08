#include "train.h"
#include "ocl_dyn.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double t_now(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

typedef struct {
    cl_mem w, q, dw, m, v;
    int rows, cols;
    size_t elems;
} TrainParam;

typedef struct {
    TrainParam rms_att, rms_ffn;
    TrainParam wq, wk, wv, wo, w1, w3, w2;
    /* Forward saved activations */
    cl_mem x_mid, xb_att, xb_ffn, inv_att, inv_ffn;
    cl_mem q, k, v, att_out, p_probs, h1, h3, h_silu;
} TrainLayer;

typedef struct {
    cl_platform_id plat;
    cl_device_id   dev;
    cl_context     ctx;
    cl_command_queue queue;
    cl_program     prog;

    cl_kernel k_sgemm_nn, k_sgemm_nt, k_sgemm_tn;
    cl_kernel k_ste_t158;
    cl_kernel k_emb_fwd, k_emb_bwd;
    cl_kernel k_rms_fwd, k_rms_bwd_dx, k_rms_bwd_dw;
    cl_kernel k_rope;
    cl_kernel k_attn_fwd, k_attn_bwd_dq, k_attn_bwd_dkv;
    cl_kernel k_swiglu_fwd, k_swiglu_bwd;
    cl_kernel k_ce_fwd_bwd;
    cl_kernel k_grad_norm, k_grad_scale, k_adamw, k_zero;
} TrainOcl;

static cl_mem buf_create_f32(cl_context ctx, size_t elems, const float* init_data) {
    cl_int err = 0;
    size_t bytes = elems * sizeof(float);
    if (bytes == 0) bytes = 64;
    cl_mem_flags fl = CL_MEM_READ_WRITE | (init_data ? CL_MEM_COPY_HOST_PTR : 0);
    cl_mem b = g_ocl.clCreateBuffer(ctx, fl, bytes, (void*)init_data, &err);
    if (err != CL_SUCCESS) fprintf(stderr, "[TRAIN] clCreateBuffer(%zu) err=%d\n", bytes, err);
    return b;
}

static void init_param(TrainOcl* ocl, TrainParam* p, int rows, int cols, const float* init_w, int needs_q) {
    p->rows = rows;
    p->cols = cols;
    p->elems = (size_t)rows * (size_t)cols;
    float* zeros = (float*)calloc(p->elems, sizeof(float));
    p->w  = buf_create_f32(ocl->ctx, p->elems, init_w ? init_w : zeros);
    p->dw = buf_create_f32(ocl->ctx, p->elems, zeros);
    p->m  = buf_create_f32(ocl->ctx, p->elems, zeros);
    p->v  = buf_create_f32(ocl->ctx, p->elems, zeros);
    p->q  = needs_q ? buf_create_f32(ocl->ctx, p->elems, init_w ? init_w : zeros) : NULL;
    free(zeros);
}

static void free_param(TrainParam* p) {
    if (p->w)  g_ocl.clReleaseMemObject(p->w);
    if (p->q)  g_ocl.clReleaseMemObject(p->q);
    if (p->dw) g_ocl.clReleaseMemObject(p->dw);
    if (p->m)  g_ocl.clReleaseMemObject(p->m);
    if (p->v)  g_ocl.clReleaseMemObject(p->v);
}

static void run_sgemm(TrainOcl* ocl, cl_kernel k, cl_mem A, cl_mem B, cl_mem C, int M, int N, int K, float beta) {
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &A);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &B);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &C);
    g_ocl.clSetKernelArg(k, 3, sizeof(int), &M);
    g_ocl.clSetKernelArg(k, 4, sizeof(int), &N);
    g_ocl.clSetKernelArg(k, 5, sizeof(int), &K);
    g_ocl.clSetKernelArg(k, 6, sizeof(float), &beta);
    size_t lws[2] = { 16, 16 };
    size_t gws[2] = { ((size_t)(N + 63) / 64) * 16, ((size_t)(M + 127) / 128) * 16 };
    g_ocl.clEnqueueNDRangeKernel(ocl->queue, k, 2, NULL, gws, lws, 0, NULL, NULL);
}

static int init_train_ocl(TrainOcl* ocl, const char* kernel_dir) {
    memset(ocl, 0, sizeof(*ocl));
    char dname[256] = {0};
    if (ocl_find_device(SIL_DEV_NVIDIA_GPU, &ocl->plat, &ocl->dev, dname, sizeof(dname)) != 0) {
        fprintf(stderr, "[TRAIN] NVIDIA GT 740M not found!\n");
        return -1;
    }
    cl_int err = 0;
    ocl->ctx = g_ocl.clCreateContext(NULL, 1, &ocl->dev, NULL, NULL, &err);
    ocl->queue = g_ocl.clCreateCommandQueue(ocl->ctx, ocl->dev, 0, &err);
    char kpath[512];
    snprintf(kpath, sizeof(kpath), "%s/gk208_train.cl", kernel_dir);
    ocl->prog = ocl_build_program_from_file(ocl->ctx, ocl->dev, kpath,
        "-cl-fast-relaxed-math -cl-mad-enable -cl-no-signed-zeros -cl-nv-opt-level=3", NULL);
    if (!ocl->prog) return -1;

    ocl->k_sgemm_nn     = g_ocl.clCreateKernel(ocl->prog, "sgemm_nn", &err);
    ocl->k_sgemm_nt     = g_ocl.clCreateKernel(ocl->prog, "sgemm_nt", &err);
    ocl->k_sgemm_tn     = g_ocl.clCreateKernel(ocl->prog, "sgemm_tn", &err);
    ocl->k_ste_t158     = g_ocl.clCreateKernel(ocl->prog, "quantize_ste_t158", &err);
    ocl->k_emb_fwd      = g_ocl.clCreateKernel(ocl->prog, "embed_fwd", &err);
    ocl->k_emb_bwd      = g_ocl.clCreateKernel(ocl->prog, "embed_bwd", &err);
    ocl->k_rms_fwd      = g_ocl.clCreateKernel(ocl->prog, "rmsnorm_fwd", &err);
    ocl->k_rms_bwd_dx   = g_ocl.clCreateKernel(ocl->prog, "rmsnorm_bwd_dx", &err);
    ocl->k_rms_bwd_dw   = g_ocl.clCreateKernel(ocl->prog, "rmsnorm_bwd_dw", &err);
    ocl->k_rope         = g_ocl.clCreateKernel(ocl->prog, "rope_fwd_bwd", &err);
    ocl->k_attn_fwd     = g_ocl.clCreateKernel(ocl->prog, "attn_fwd", &err);
    ocl->k_attn_bwd_dq  = g_ocl.clCreateKernel(ocl->prog, "attn_bwd_dq", &err);
    ocl->k_attn_bwd_dkv = g_ocl.clCreateKernel(ocl->prog, "attn_bwd_dkv", &err);
    ocl->k_swiglu_fwd   = g_ocl.clCreateKernel(ocl->prog, "swiglu_fwd", &err);
    ocl->k_swiglu_bwd   = g_ocl.clCreateKernel(ocl->prog, "swiglu_bwd", &err);
    ocl->k_ce_fwd_bwd   = g_ocl.clCreateKernel(ocl->prog, "cross_entropy_fwd_bwd", &err);
    ocl->k_grad_norm    = g_ocl.clCreateKernel(ocl->prog, "grad_sq_norm", &err);
    ocl->k_grad_scale   = g_ocl.clCreateKernel(ocl->prog, "compute_grad_scale", &err);
    ocl->k_adamw        = g_ocl.clCreateKernel(ocl->prog, "adamw_step", &err);
    ocl->k_zero         = g_ocl.clCreateKernel(ocl->prog, "zero_buf", &err);
    return 0;
}

static void free_train_ocl(TrainOcl* ocl) {
    if (ocl->k_sgemm_nn) g_ocl.clReleaseKernel(ocl->k_sgemm_nn);
    if (ocl->k_sgemm_nt) g_ocl.clReleaseKernel(ocl->k_sgemm_nt);
    if (ocl->k_sgemm_tn) g_ocl.clReleaseKernel(ocl->k_sgemm_tn);
    if (ocl->k_ste_t158) g_ocl.clReleaseKernel(ocl->k_ste_t158);
    if (ocl->k_emb_fwd) g_ocl.clReleaseKernel(ocl->k_emb_fwd);
    if (ocl->k_emb_bwd) g_ocl.clReleaseKernel(ocl->k_emb_bwd);
    if (ocl->k_rms_fwd) g_ocl.clReleaseKernel(ocl->k_rms_fwd);
    if (ocl->k_rms_bwd_dx) g_ocl.clReleaseKernel(ocl->k_rms_bwd_dx);
    if (ocl->k_rms_bwd_dw) g_ocl.clReleaseKernel(ocl->k_rms_bwd_dw);
    if (ocl->k_rope) g_ocl.clReleaseKernel(ocl->k_rope);
    if (ocl->k_attn_fwd) g_ocl.clReleaseKernel(ocl->k_attn_fwd);
    if (ocl->k_attn_bwd_dq) g_ocl.clReleaseKernel(ocl->k_attn_bwd_dq);
    if (ocl->k_attn_bwd_dkv) g_ocl.clReleaseKernel(ocl->k_attn_bwd_dkv);
    if (ocl->k_swiglu_fwd) g_ocl.clReleaseKernel(ocl->k_swiglu_fwd);
    if (ocl->k_swiglu_bwd) g_ocl.clReleaseKernel(ocl->k_swiglu_bwd);
    if (ocl->k_ce_fwd_bwd) g_ocl.clReleaseKernel(ocl->k_ce_fwd_bwd);
    if (ocl->k_grad_norm) g_ocl.clReleaseKernel(ocl->k_grad_norm);
    if (ocl->k_grad_scale) g_ocl.clReleaseKernel(ocl->k_grad_scale);
    if (ocl->k_adamw) g_ocl.clReleaseKernel(ocl->k_adamw);
    if (ocl->k_zero) g_ocl.clReleaseKernel(ocl->k_zero);
    if (ocl->prog) g_ocl.clReleaseProgram(ocl->prog);
    if (ocl->queue) g_ocl.clReleaseCommandQueue(ocl->queue);
    if (ocl->ctx) g_ocl.clReleaseContext(ocl->ctx);
}

int train_sanity_check(const char* kernel_dir) {
    TrainOcl ocl;
    if (init_train_ocl(&ocl, kernel_dir) != 0) return -1;

    /* 1. SGEMM accuracy & GFLOP/s benchmark (512x512x512) */
    int M = 512, N = 512, K = 512;
    float* hA = (float*)malloc((size_t)M * K * sizeof(float));
    float* hB = (float*)malloc((size_t)K * N * sizeof(float));
    float* hC = (float*)malloc((size_t)M * N * sizeof(float));
    for (int i = 0; i < M * K; i++) hA[i] = ((i % 17) - 8) * 0.05f;
    for (int i = 0; i < K * N; i++) hB[i] = ((i % 13) - 6) * 0.05f;

    cl_mem dA = buf_create_f32(ocl.ctx, (size_t)M * K, hA);
    cl_mem dB = buf_create_f32(ocl.ctx, (size_t)K * N, hB);
    cl_mem dC = buf_create_f32(ocl.ctx, (size_t)M * N, NULL);

    run_sgemm(&ocl, ocl.k_sgemm_nn, dA, dB, dC, M, N, K, 0.0f);
    g_ocl.clFinish(ocl.queue);
    g_ocl.clEnqueueReadBuffer(ocl.queue, dC, CL_TRUE, 0, (size_t)M * N * sizeof(float), hC, 0, NULL, NULL);

    float max_err = 0.0f;
    for (int r = 0; r < 16; r++) {
        for (int c = 0; c < 16; c++) {
            float ref = 0.0f;
            for (int k = 0; k < K; k++) ref += hA[r * K + k] * hB[k * N + c];
            float err = fabsf(hC[r * N + c] - ref);
            if (err > max_err) max_err = err;
        }
    }

    double t0 = t_now();
    int reps = 20;
    for (int r = 0; r < reps; r++) run_sgemm(&ocl, ocl.k_sgemm_nn, dA, dB, dC, M, N, K, 0.0f);
    g_ocl.clFinish(ocl.queue);
    double dt = t_now() - t0;
    double gflops = (2.0 * M * N * K * reps) / (dt * 1e9);
    printf("[TRAIN-CHECK] Kepler 128x64 SGEMM (512^3): %.1f GFLOP/s | max_err=%.6f\n", gflops, max_err);

    g_ocl.clReleaseMemObject(dA);
    g_ocl.clReleaseMemObject(dB);
    g_ocl.clReleaseMemObject(dC);
    free(hA); free(hB); free(hC);
    free_train_ocl(&ocl);

    if (max_err > 1e-3f) {
        fprintf(stderr, "[TRAIN-CHECK] SGEMM accuracy failed!\n");
        return -1;
    }

    /* 2. 1-batch overfit check on tiny transformer */
    SilConfig cfg = {0};
    cfg.vocab_size = 64;
    cfg.d_model = 80;
    cfg.n_layers = 2;
    cfg.n_heads = 5;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 16;
    cfg.d_ff = 160;
    cfg.max_seq_len = 32;
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps = 1e-5f;
    cfg.quant_type = SIL_QUANT_FP32;
    cfg.tied_embeddings = 1;

    int32_t toy_toks[128];
    for (int i = 0; i < 128; i++) toy_toks[i] = (i * 7 + 3) % 64;

    SilTrainOpts opts = {0};
    opts.batch_size = 2;
    opts.seq_len = 16;
    opts.steps = 80;
    opts.lr = 5e-3f;
    opts.min_lr = 1e-3f;
    opts.weight_decay = 0.0f;
    opts.grad_clip = 1.0f;
    opts.qat_t158 = 0;
    opts.seed = 42;

    SilModel* toy = train_model_gt740m(&cfg, toy_toks, 128, &opts, kernel_dir);
    if (!toy) return -1;
    sil_model_free(toy);
    return 0;
}

static void ste_quant(TrainOcl* ocl, const TrainParam* p) {
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 0, sizeof(cl_mem), &p->w);
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 1, sizeof(cl_mem), &p->q);
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 2, sizeof(int), &p->rows);
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 3, sizeof(int), &p->cols);
    size_t lws = 128, gws = (size_t)p->rows * 128;
    g_ocl.clEnqueueNDRangeKernel(ocl->queue, ocl->k_ste_t158, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enqueue_sq_norm(TrainOcl* ocl, const TrainParam* p, cl_mem d_partial, int out_idx) {
    int n = (int)p->elems;
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 0, sizeof(cl_mem), &p->dw);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 1, sizeof(cl_mem), &d_partial);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 2, sizeof(int), &out_idx);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 3, sizeof(int), &n);
    size_t lws = 256, gws = 256;
    g_ocl.clEnqueueNDRangeKernel(ocl->queue, ocl->k_grad_norm, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void apply_adamw(TrainOcl* ocl, TrainParam* p, float lr, float wd, float bc1_inv, float bc2_inv, cl_mem d_scale_norm) {
    int n = (int)p->elems;
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    g_ocl.clSetKernelArg(ocl->k_adamw, 0, sizeof(cl_mem), &p->w);
    g_ocl.clSetKernelArg(ocl->k_adamw, 1, sizeof(cl_mem), &p->dw);
    g_ocl.clSetKernelArg(ocl->k_adamw, 2, sizeof(cl_mem), &p->m);
    g_ocl.clSetKernelArg(ocl->k_adamw, 3, sizeof(cl_mem), &p->v);
    g_ocl.clSetKernelArg(ocl->k_adamw, 4, sizeof(int), &n);
    g_ocl.clSetKernelArg(ocl->k_adamw, 5, sizeof(float), &lr);
    g_ocl.clSetKernelArg(ocl->k_adamw, 6, sizeof(float), &b1);
    g_ocl.clSetKernelArg(ocl->k_adamw, 7, sizeof(float), &b2);
    g_ocl.clSetKernelArg(ocl->k_adamw, 8, sizeof(float), &eps);
    g_ocl.clSetKernelArg(ocl->k_adamw, 9, sizeof(float), &wd);
    g_ocl.clSetKernelArg(ocl->k_adamw, 10, sizeof(float), &bc1_inv);
    g_ocl.clSetKernelArg(ocl->k_adamw, 11, sizeof(float), &bc2_inv);
    g_ocl.clSetKernelArg(ocl->k_adamw, 12, sizeof(cl_mem), &d_scale_norm);
    size_t lws = 256, gws = ((size_t)(n + 255) / 256) * 256;
    g_ocl.clEnqueueNDRangeKernel(ocl->queue, ocl->k_adamw, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

SilModel* train_model_gt740m(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                             const SilTrainOpts* opts, const char* kernel_dir) {
    TrainOcl ocl;
    if (init_train_ocl(&ocl, kernel_dir) != 0) return NULL;

    SilConfig fcfg = *cfg;
    fcfg.quant_type = SIL_QUANT_FP32;
    SilModel* m = sil_model_create_synthetic(&fcfg, opts->seed);

    int B = opts->batch_size;
    int S = opts->seq_len;
    int N_tok = B * S;
    int d = fcfg.d_model;
    int q_dim = fcfg.n_heads * fcfg.head_dim;
    int kv_dim = fcfg.n_kv_heads * fcfg.head_dim;
    int d_ff = fcfg.d_ff;
    int V = fcfg.vocab_size;
    int L = fcfg.n_layers;
    int qat = opts->qat_t158;

    TrainParam p_emb, p_rms_final;
    init_param(&ocl, &p_emb, V, d, m->token_emb, qat);
    init_param(&ocl, &p_rms_final, 1, d, m->rms_final, 0);

    TrainLayer* tlayers = (TrainLayer*)calloc((size_t)L, sizeof(TrainLayer));
    cl_mem* d_x_act = (cl_mem*)calloc((size_t)(L + 1), sizeof(cl_mem));
    for (int l = 0; l <= L; l++) d_x_act[l] = buf_create_f32(ocl.ctx, (size_t)N_tok * d, NULL);

    for (int l = 0; l < L; l++) {
        TrainLayer* TL = &tlayers[l];
        const SilLayer* SL = &m->layers[l];
        init_param(&ocl, &TL->rms_att, 1, d, SL->rms_att, 0);
        init_param(&ocl, &TL->rms_ffn, 1, d, SL->rms_ffn, 0);
        init_param(&ocl, &TL->wq, q_dim, d, SL->wq.f32, qat);
        init_param(&ocl, &TL->wk, kv_dim, d, SL->wk.f32, qat);
        init_param(&ocl, &TL->wv, kv_dim, d, SL->wv.f32, qat);
        init_param(&ocl, &TL->wo, d, q_dim, SL->wo.f32, qat);
        init_param(&ocl, &TL->w1, d_ff, d, SL->w1.f32, qat);
        init_param(&ocl, &TL->w3, d_ff, d, SL->w3.f32, qat);
        init_param(&ocl, &TL->w2, d, d_ff, SL->w2.f32, qat);

        TL->x_mid   = buf_create_f32(ocl.ctx, (size_t)N_tok * d, NULL);
        TL->xb_att  = buf_create_f32(ocl.ctx, (size_t)N_tok * d, NULL);
        TL->xb_ffn  = buf_create_f32(ocl.ctx, (size_t)N_tok * d, NULL);
        TL->inv_att = buf_create_f32(ocl.ctx, (size_t)N_tok, NULL);
        TL->inv_ffn = buf_create_f32(ocl.ctx, (size_t)N_tok, NULL);
        TL->q       = buf_create_f32(ocl.ctx, (size_t)N_tok * q_dim, NULL);
        TL->k       = buf_create_f32(ocl.ctx, (size_t)N_tok * kv_dim, NULL);
        TL->v       = buf_create_f32(ocl.ctx, (size_t)N_tok * kv_dim, NULL);
        TL->att_out = buf_create_f32(ocl.ctx, (size_t)N_tok * q_dim, NULL);
        TL->p_probs = buf_create_f32(ocl.ctx, (size_t)B * fcfg.n_heads * S * S, NULL);
        TL->h1      = buf_create_f32(ocl.ctx, (size_t)N_tok * d_ff, NULL);
        TL->h3      = buf_create_f32(ocl.ctx, (size_t)N_tok * d_ff, NULL);
        TL->h_silu  = buf_create_f32(ocl.ctx, (size_t)N_tok * d_ff, NULL);
    }

    cl_mem d_xb_final  = buf_create_f32(ocl.ctx, (size_t)N_tok * d, NULL);
    cl_mem d_inv_final = buf_create_f32(ocl.ctx, (size_t)N_tok, NULL);
    cl_mem d_logits    = buf_create_f32(ocl.ctx, (size_t)N_tok * V, NULL);
    cl_mem d_losses    = buf_create_f32(ocl.ctx, (size_t)N_tok, NULL);

    /* Backward scratch */
    cl_mem d_x_cur   = buf_create_f32(ocl.ctx, (size_t)N_tok * d, NULL);
    cl_mem d_xb      = buf_create_f32(ocl.ctx, (size_t)N_tok * d, NULL);
    cl_mem d_q       = buf_create_f32(ocl.ctx, (size_t)N_tok * q_dim, NULL);
    cl_mem d_k       = buf_create_f32(ocl.ctx, (size_t)N_tok * kv_dim, NULL);
    cl_mem d_v       = buf_create_f32(ocl.ctx, (size_t)N_tok * kv_dim, NULL);
    cl_mem d_att_out = buf_create_f32(ocl.ctx, (size_t)N_tok * q_dim, NULL);
    cl_mem d_s_buf   = buf_create_f32(ocl.ctx, (size_t)B * fcfg.n_heads * S * S, NULL);
    cl_mem d_h1      = buf_create_f32(ocl.ctx, (size_t)N_tok * d_ff, NULL);
    cl_mem d_h3      = buf_create_f32(ocl.ctx, (size_t)N_tok * d_ff, NULL);
    cl_mem d_h_silu  = buf_create_f32(ocl.ctx, (size_t)N_tok * d_ff, NULL);

    cl_int err = 0;
    cl_mem d_in_toks  = g_ocl.clCreateBuffer(ocl.ctx, CL_MEM_READ_ONLY, (size_t)N_tok * sizeof(int32_t), NULL, &err);
    cl_mem d_tgt_toks = g_ocl.clCreateBuffer(ocl.ctx, CL_MEM_READ_ONLY, (size_t)N_tok * sizeof(int32_t), NULL, &err);
    cl_mem d_partial  = buf_create_f32(ocl.ctx, (size_t)(2 + 9 * L + 8), NULL);
    cl_mem d_scale_norm = buf_create_f32(ocl.ctx, 2, NULL);

    int32_t half_hd = fcfg.head_dim / 2;
    float* rcos = (float*)malloc((size_t)S * half_hd * sizeof(float));
    float* rsin = (float*)malloc((size_t)S * half_hd * sizeof(float));
    for (int s = 0; s < S; s++) {
        for (int i = 0; i < half_hd; i++) {
            float freq = 1.0f / powf(fcfg.rope_theta, (float)(2 * i) / (float)fcfg.head_dim);
            rcos[s * half_hd + i] = cosf((float)s * freq);
            rsin[s * half_hd + i] = sinf((float)s * freq);
        }
    }
    cl_mem d_rcos = buf_create_f32(ocl.ctx, (size_t)S * half_hd, rcos);
    cl_mem d_rsin = buf_create_f32(ocl.ctx, (size_t)S * half_hd, rsin);
    free(rcos); free(rsin);

    int32_t* h_in  = (int32_t*)malloc((size_t)N_tok * sizeof(int32_t));
    int32_t* h_tgt = (int32_t*)malloc((size_t)N_tok * sizeof(int32_t));
    float* h_losses = (float*)malloc((size_t)N_tok * sizeof(float));

    uint32_t rng = opts->seed ? opts->seed : 12345u;
    size_t max_start = (n_tokens > (size_t)(S + 1)) ? (n_tokens - (size_t)S - 1) : 1;

    double t_start = t_now();
    float last_loss = 0.0f;

    for (int step = 1; step <= opts->steps; step++) {
        /* Sample batch */
        for (int b = 0; b < B; b++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            size_t st_idx = (max_start > 1) ? (rng % max_start) : 0;
            for (int s = 0; s < S; s++) {
                size_t p = (st_idx + (size_t)s) % (n_tokens - 1);
                h_in[b * S + s]  = tokens[p];
                h_tgt[b * S + s] = tokens[p + 1];
            }
        }
        g_ocl.clEnqueueWriteBuffer(ocl.queue, d_in_toks,  CL_FALSE, 0, (size_t)N_tok * sizeof(int32_t), h_in,  0, NULL, NULL);
        g_ocl.clEnqueueWriteBuffer(ocl.queue, d_tgt_toks, CL_FALSE, 0, (size_t)N_tok * sizeof(int32_t), h_tgt, 0, NULL, NULL);

        if (qat) {
            ste_quant(&ocl, &p_emb);
            for (int l = 0; l < L; l++) {
                ste_quant(&ocl, &tlayers[l].wq); ste_quant(&ocl, &tlayers[l].wk);
                ste_quant(&ocl, &tlayers[l].wv); ste_quant(&ocl, &tlayers[l].wo);
                ste_quant(&ocl, &tlayers[l].w1); ste_quant(&ocl, &tlayers[l].w3);
                ste_quant(&ocl, &tlayers[l].w2);
            }
        }

        /* Embed fwd */
        g_ocl.clSetKernelArg(ocl.k_emb_fwd, 0, sizeof(cl_mem), &p_emb.w);
        g_ocl.clSetKernelArg(ocl.k_emb_fwd, 1, sizeof(cl_mem), &d_in_toks);
        g_ocl.clSetKernelArg(ocl.k_emb_fwd, 2, sizeof(cl_mem), &d_x_act[0]);
        g_ocl.clSetKernelArg(ocl.k_emb_fwd, 3, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_emb_fwd, 4, sizeof(int), &d);
        size_t l_ef = 256, g_ef = ((size_t)(N_tok * d + 255) / 256) * 256;
        g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_emb_fwd, 1, NULL, &g_ef, &l_ef, 0, NULL, NULL);

        for (int l = 0; l < L; l++) {
            TrainLayer* TL = &tlayers[l];
            cl_mem wq = qat ? TL->wq.q : TL->wq.w;
            cl_mem wk = qat ? TL->wk.q : TL->wk.w;
            cl_mem wv = qat ? TL->wv.q : TL->wv.w;
            cl_mem wo = qat ? TL->wo.q : TL->wo.w;
            cl_mem w1 = qat ? TL->w1.q : TL->w1.w;
            cl_mem w3 = qat ? TL->w3.q : TL->w3.w;
            cl_mem w2 = qat ? TL->w2.q : TL->w2.w;

            /* RMSNorm att */
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 0, sizeof(cl_mem), &d_x_act[l]);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 1, sizeof(cl_mem), &TL->rms_att.w);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 2, sizeof(cl_mem), &TL->xb_att);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 3, sizeof(cl_mem), &TL->inv_att);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 5, sizeof(int), &d);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 6, sizeof(float), &fcfg.rms_eps);
            size_t l_rf = 128, g_rf = (size_t)N_tok * 128;
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_fwd, 1, NULL, &g_rf, &l_rf, 0, NULL, NULL);

            run_sgemm(&ocl, ocl.k_sgemm_nt, TL->xb_att, wq, TL->q, N_tok, q_dim,  d, 0.0f);
            run_sgemm(&ocl, ocl.k_sgemm_nt, TL->xb_att, wk, TL->k, N_tok, kv_dim, d, 0.0f);
            run_sgemm(&ocl, ocl.k_sgemm_nt, TL->xb_att, wv, TL->v, N_tok, kv_dim, d, 0.0f);

            int is_bwd = 0;
            g_ocl.clSetKernelArg(ocl.k_rope, 0, sizeof(cl_mem), &TL->q);
            g_ocl.clSetKernelArg(ocl.k_rope, 1, sizeof(cl_mem), &d_rcos);
            g_ocl.clSetKernelArg(ocl.k_rope, 2, sizeof(cl_mem), &d_rsin);
            g_ocl.clSetKernelArg(ocl.k_rope, 3, sizeof(int), &B);
            g_ocl.clSetKernelArg(ocl.k_rope, 4, sizeof(int), &S);
            g_ocl.clSetKernelArg(ocl.k_rope, 5, sizeof(int), &fcfg.n_heads);
            g_ocl.clSetKernelArg(ocl.k_rope, 6, sizeof(int), &fcfg.head_dim);
            g_ocl.clSetKernelArg(ocl.k_rope, 7, sizeof(int), &is_bwd);
            size_t l_rp = 128, g_rpq = ((size_t)(N_tok * q_dim / 2 + 127) / 128) * 128;
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rope, 1, NULL, &g_rpq, &l_rp, 0, NULL, NULL);

            g_ocl.clSetKernelArg(ocl.k_rope, 0, sizeof(cl_mem), &TL->k);
            g_ocl.clSetKernelArg(ocl.k_rope, 5, sizeof(int), &fcfg.n_kv_heads);
            size_t g_rpk = ((size_t)(N_tok * kv_dim / 2 + 127) / 128) * 128;
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rope, 1, NULL, &g_rpk, &l_rp, 0, NULL, NULL);

            int a = 0;
            g_ocl.clSetKernelArg(ocl.k_attn_fwd, a++, sizeof(cl_mem), &TL->q);
            g_ocl.clSetKernelArg(ocl.k_attn_fwd, a++, sizeof(cl_mem), &TL->k);
            g_ocl.clSetKernelArg(ocl.k_attn_fwd, a++, sizeof(cl_mem), &TL->v);
            g_ocl.clSetKernelArg(ocl.k_attn_fwd, a++, sizeof(cl_mem), &TL->att_out);
            g_ocl.clSetKernelArg(ocl.k_attn_fwd, a++, sizeof(cl_mem), &TL->p_probs);
            g_ocl.clSetKernelArg(ocl.k_attn_fwd, a++, sizeof(int), &B);
            g_ocl.clSetKernelArg(ocl.k_attn_fwd, a++, sizeof(int), &S);
            g_ocl.clSetKernelArg(ocl.k_attn_fwd, a++, sizeof(int), &fcfg.n_heads);
            g_ocl.clSetKernelArg(ocl.k_attn_fwd, a++, sizeof(int), &fcfg.n_kv_heads);
            g_ocl.clSetKernelArg(ocl.k_attn_fwd, a++, sizeof(int), &fcfg.head_dim);
            size_t l_af = 32, g_af = (size_t)B * fcfg.n_heads * S * 32;
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_attn_fwd, 1, NULL, &g_af, &l_af, 0, NULL, NULL);

            g_ocl.clEnqueueCopyBuffer(ocl.queue, d_x_act[l], TL->x_mid, 0, 0, (size_t)N_tok * d * sizeof(float), 0, NULL, NULL);
            run_sgemm(&ocl, ocl.k_sgemm_nt, TL->att_out, wo, TL->x_mid, N_tok, d, q_dim, 1.0f);

            /* RMSNorm FFN */
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 0, sizeof(cl_mem), &TL->x_mid);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 1, sizeof(cl_mem), &TL->rms_ffn.w);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 2, sizeof(cl_mem), &TL->xb_ffn);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 3, sizeof(cl_mem), &TL->inv_ffn);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 5, sizeof(int), &d);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 6, sizeof(float), &fcfg.rms_eps);
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_fwd, 1, NULL, &g_rf, &l_rf, 0, NULL, NULL);

            run_sgemm(&ocl, ocl.k_sgemm_nt, TL->xb_ffn, w1, TL->h1, N_tok, d_ff, d, 0.0f);
            run_sgemm(&ocl, ocl.k_sgemm_nt, TL->xb_ffn, w3, TL->h3, N_tok, d_ff, d, 0.0f);

            int total_ff = N_tok * d_ff;
            g_ocl.clSetKernelArg(ocl.k_swiglu_fwd, 0, sizeof(cl_mem), &TL->h1);
            g_ocl.clSetKernelArg(ocl.k_swiglu_fwd, 1, sizeof(cl_mem), &TL->h3);
            g_ocl.clSetKernelArg(ocl.k_swiglu_fwd, 2, sizeof(cl_mem), &TL->h_silu);
            g_ocl.clSetKernelArg(ocl.k_swiglu_fwd, 3, sizeof(int), &total_ff);
            size_t l_sf = 256, g_sf = ((size_t)(total_ff + 255) / 256) * 256;
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_swiglu_fwd, 1, NULL, &g_sf, &l_sf, 0, NULL, NULL);

            g_ocl.clEnqueueCopyBuffer(ocl.queue, TL->x_mid, d_x_act[l + 1], 0, 0, (size_t)N_tok * d * sizeof(float), 0, NULL, NULL);
            run_sgemm(&ocl, ocl.k_sgemm_nt, TL->h_silu, w2, d_x_act[l + 1], N_tok, d, d_ff, 1.0f);
        }

        /* Final RMSNorm + LM Head + Cross Entropy */
        g_ocl.clSetKernelArg(ocl.k_rms_fwd, 0, sizeof(cl_mem), &d_x_act[L]);
        g_ocl.clSetKernelArg(ocl.k_rms_fwd, 1, sizeof(cl_mem), &p_rms_final.w);
        g_ocl.clSetKernelArg(ocl.k_rms_fwd, 2, sizeof(cl_mem), &d_xb_final);
        g_ocl.clSetKernelArg(ocl.k_rms_fwd, 3, sizeof(cl_mem), &d_inv_final);
        g_ocl.clSetKernelArg(ocl.k_rms_fwd, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_rms_fwd, 5, sizeof(int), &d);
        g_ocl.clSetKernelArg(ocl.k_rms_fwd, 6, sizeof(float), &fcfg.rms_eps);
        size_t l_rf = 128, g_rf = (size_t)N_tok * 128;
        g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_fwd, 1, NULL, &g_rf, &l_rf, 0, NULL, NULL);

        cl_mem w_lm = qat ? p_emb.q : p_emb.w;
        run_sgemm(&ocl, ocl.k_sgemm_nt, d_xb_final, w_lm, d_logits, N_tok, V, d, 0.0f);

        float inv_N = 1.0f / (float)N_tok;
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 0, sizeof(cl_mem), &d_logits);
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 1, sizeof(cl_mem), &d_tgt_toks);
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 2, sizeof(cl_mem), &d_losses);
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 3, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 4, sizeof(int), &V);
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 5, sizeof(float), &inv_N);
        size_t l_ce = 256, g_ce = (size_t)N_tok * 256;
        g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_ce_fwd_bwd, 1, NULL, &g_ce, &l_ce, 0, NULL, NULL);

        /* Backward: LM Head -> Final RMSNorm -> Layers -> Embed */
        run_sgemm(&ocl, ocl.k_sgemm_nn, d_logits, w_lm, d_xb, N_tok, d, V, 0.0f);
        run_sgemm(&ocl, ocl.k_sgemm_tn, d_logits, d_xb_final, p_emb.dw, V, d, N_tok, 1.0f);

        int zero_n = N_tok * d;
        g_ocl.clSetKernelArg(ocl.k_zero, 0, sizeof(cl_mem), &d_x_cur);
        g_ocl.clSetKernelArg(ocl.k_zero, 1, sizeof(int), &zero_n);
        size_t lz = 256, gz = ((size_t)(zero_n + 255) / 256) * 256;
        g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_zero, 1, NULL, &gz, &lz, 0, NULL, NULL);

        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 0, sizeof(cl_mem), &d_xb);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 1, sizeof(cl_mem), &d_x_act[L]);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 2, sizeof(cl_mem), &p_rms_final.w);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 3, sizeof(cl_mem), &d_inv_final);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 4, sizeof(cl_mem), &d_x_cur);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 5, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 6, sizeof(int), &d);
        g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_bwd_dx, 1, NULL, &g_rf, &l_rf, 0, NULL, NULL);

        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 0, sizeof(cl_mem), &d_xb);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 1, sizeof(cl_mem), &d_x_act[L]);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 2, sizeof(cl_mem), &d_inv_final);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 3, sizeof(cl_mem), &p_rms_final.dw);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 5, sizeof(int), &d);
        size_t l_dw = 128, g_dw = ((size_t)(d + 127) / 128) * 128;
        g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_bwd_dw, 1, NULL, &g_dw, &l_dw, 0, NULL, NULL);

        for (int l = L - 1; l >= 0; l--) {
            TrainLayer* TL = &tlayers[l];
            cl_mem wq = qat ? TL->wq.q : TL->wq.w;
            cl_mem wk = qat ? TL->wk.q : TL->wk.w;
            cl_mem wv = qat ? TL->wv.q : TL->wv.w;
            cl_mem wo = qat ? TL->wo.q : TL->wo.w;
            cl_mem w1 = qat ? TL->w1.q : TL->w1.w;
            cl_mem w3 = qat ? TL->w3.q : TL->w3.w;
            cl_mem w2 = qat ? TL->w2.q : TL->w2.w;

            /* FFN bwd */
            run_sgemm(&ocl, ocl.k_sgemm_nn, d_x_cur, w2, d_h_silu, N_tok, d_ff, d, 0.0f);
            run_sgemm(&ocl, ocl.k_sgemm_tn, d_x_cur, TL->h_silu, TL->w2.dw, d, d_ff, N_tok, 1.0f);

            int total_ff = N_tok * d_ff;
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 0, sizeof(cl_mem), &TL->h1);
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 1, sizeof(cl_mem), &TL->h3);
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 2, sizeof(cl_mem), &d_h_silu);
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 3, sizeof(cl_mem), &d_h1);
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 4, sizeof(cl_mem), &d_h3);
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 5, sizeof(int), &total_ff);
            size_t l_sf = 256, g_sf = ((size_t)(total_ff + 255) / 256) * 256;
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_swiglu_bwd, 1, NULL, &g_sf, &l_sf, 0, NULL, NULL);

            run_sgemm(&ocl, ocl.k_sgemm_nn, d_h1, w1, d_xb, N_tok, d, d_ff, 0.0f);
            run_sgemm(&ocl, ocl.k_sgemm_nn, d_h3, w3, d_xb, N_tok, d, d_ff, 1.0f);
            run_sgemm(&ocl, ocl.k_sgemm_tn, d_h1, TL->xb_ffn, TL->w1.dw, d_ff, d, N_tok, 1.0f);
            run_sgemm(&ocl, ocl.k_sgemm_tn, d_h3, TL->xb_ffn, TL->w3.dw, d_ff, d, N_tok, 1.0f);

            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 0, sizeof(cl_mem), &d_xb);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 1, sizeof(cl_mem), &TL->x_mid);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_ffn.w);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 3, sizeof(cl_mem), &TL->inv_ffn);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 4, sizeof(cl_mem), &d_x_cur);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 5, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 6, sizeof(int), &d);
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_bwd_dx, 1, NULL, &g_rf, &l_rf, 0, NULL, NULL);

            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 0, sizeof(cl_mem), &d_xb);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 1, sizeof(cl_mem), &TL->x_mid);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 2, sizeof(cl_mem), &TL->inv_ffn);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_ffn.dw);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 5, sizeof(int), &d);
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_bwd_dw, 1, NULL, &g_dw, &l_dw, 0, NULL, NULL);

            /* Attention bwd */
            run_sgemm(&ocl, ocl.k_sgemm_nn, d_x_cur, wo, d_att_out, N_tok, q_dim, d, 0.0f);
            run_sgemm(&ocl, ocl.k_sgemm_tn, d_x_cur, TL->att_out, TL->wo.dw, d, q_dim, N_tok, 1.0f);

            int a = 0;
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(cl_mem), &d_att_out);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(cl_mem), &TL->k);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(cl_mem), &TL->v);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(cl_mem), &TL->p_probs);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(cl_mem), &d_s_buf);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(cl_mem), &d_q);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(int), &B);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(int), &S);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(int), &fcfg.n_heads);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(int), &fcfg.n_kv_heads);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dq, a++, sizeof(int), &fcfg.head_dim);
            size_t l_af = 32, g_af = (size_t)B * fcfg.n_heads * S * 32;
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_attn_bwd_dq, 1, NULL, &g_af, &l_af, 0, NULL, NULL);

            a = 0;
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(cl_mem), &d_att_out);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(cl_mem), &TL->q);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(cl_mem), &TL->p_probs);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(cl_mem), &d_s_buf);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(cl_mem), &d_k);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(cl_mem), &d_v);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(int), &B);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(int), &S);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(int), &fcfg.n_heads);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(int), &fcfg.n_kv_heads);
            g_ocl.clSetKernelArg(ocl.k_attn_bwd_dkv, a++, sizeof(int), &fcfg.head_dim);
            size_t g_dkv = (size_t)B * fcfg.n_kv_heads * S * 32;
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_attn_bwd_dkv, 1, NULL, &g_dkv, &l_af, 0, NULL, NULL);

            int is_bwd = 1;
            g_ocl.clSetKernelArg(ocl.k_rope, 0, sizeof(cl_mem), &d_q);
            g_ocl.clSetKernelArg(ocl.k_rope, 1, sizeof(cl_mem), &d_rcos);
            g_ocl.clSetKernelArg(ocl.k_rope, 2, sizeof(cl_mem), &d_rsin);
            g_ocl.clSetKernelArg(ocl.k_rope, 3, sizeof(int), &B);
            g_ocl.clSetKernelArg(ocl.k_rope, 4, sizeof(int), &S);
            g_ocl.clSetKernelArg(ocl.k_rope, 5, sizeof(int), &fcfg.n_heads);
            g_ocl.clSetKernelArg(ocl.k_rope, 6, sizeof(int), &fcfg.head_dim);
            g_ocl.clSetKernelArg(ocl.k_rope, 7, sizeof(int), &is_bwd);
            size_t l_rp = 128, g_rpq = ((size_t)(N_tok * q_dim / 2 + 127) / 128) * 128;
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rope, 1, NULL, &g_rpq, &l_rp, 0, NULL, NULL);

            g_ocl.clSetKernelArg(ocl.k_rope, 0, sizeof(cl_mem), &d_k);
            g_ocl.clSetKernelArg(ocl.k_rope, 5, sizeof(int), &fcfg.n_kv_heads);
            size_t g_rpk = ((size_t)(N_tok * kv_dim / 2 + 127) / 128) * 128;
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rope, 1, NULL, &g_rpk, &l_rp, 0, NULL, NULL);

            run_sgemm(&ocl, ocl.k_sgemm_nn, d_q, wq, d_xb, N_tok, d, q_dim,  0.0f);
            run_sgemm(&ocl, ocl.k_sgemm_nn, d_k, wk, d_xb, N_tok, d, kv_dim, 1.0f);
            run_sgemm(&ocl, ocl.k_sgemm_nn, d_v, wv, d_xb, N_tok, d, kv_dim, 1.0f);
            run_sgemm(&ocl, ocl.k_sgemm_tn, d_q, TL->xb_att, TL->wq.dw, q_dim,  d, N_tok, 1.0f);
            run_sgemm(&ocl, ocl.k_sgemm_tn, d_k, TL->xb_att, TL->wk.dw, kv_dim, d, N_tok, 1.0f);
            run_sgemm(&ocl, ocl.k_sgemm_tn, d_v, TL->xb_att, TL->wv.dw, kv_dim, d, N_tok, 1.0f);

            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 0, sizeof(cl_mem), &d_xb);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 1, sizeof(cl_mem), &d_x_act[l]);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_att.w);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 3, sizeof(cl_mem), &TL->inv_att);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 4, sizeof(cl_mem), &d_x_cur);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 5, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 6, sizeof(int), &d);
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_bwd_dx, 1, NULL, &g_rf, &l_rf, 0, NULL, NULL);

            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 0, sizeof(cl_mem), &d_xb);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 1, sizeof(cl_mem), &d_x_act[l]);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 2, sizeof(cl_mem), &TL->inv_att);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_att.dw);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 5, sizeof(int), &d);
            g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_bwd_dw, 1, NULL, &g_dw, &l_dw, 0, NULL, NULL);
        }

        /* Embed bwd */
        g_ocl.clSetKernelArg(ocl.k_emb_bwd, 0, sizeof(cl_mem), &p_emb.dw);
        g_ocl.clSetKernelArg(ocl.k_emb_bwd, 1, sizeof(cl_mem), &d_in_toks);
        g_ocl.clSetKernelArg(ocl.k_emb_bwd, 2, sizeof(cl_mem), &d_x_cur);
        g_ocl.clSetKernelArg(ocl.k_emb_bwd, 3, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_emb_bwd, 4, sizeof(int), &d);
        size_t l_eb = 128, g_eb = ((size_t)(d + 127) / 128) * 128;
        g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_emb_bwd, 1, NULL, &g_eb, &l_eb, 0, NULL, NULL);

        /* Zero-sync GPU global gradient norm clip */
        int pidx = 0;
        enqueue_sq_norm(&ocl, &p_emb, d_partial, pidx++);
        enqueue_sq_norm(&ocl, &p_rms_final, d_partial, pidx++);
        for (int l = 0; l < L; l++) {
            enqueue_sq_norm(&ocl, &tlayers[l].rms_att, d_partial, pidx++);
            enqueue_sq_norm(&ocl, &tlayers[l].rms_ffn, d_partial, pidx++);
            enqueue_sq_norm(&ocl, &tlayers[l].wq, d_partial, pidx++);
            enqueue_sq_norm(&ocl, &tlayers[l].wk, d_partial, pidx++);
            enqueue_sq_norm(&ocl, &tlayers[l].wv, d_partial, pidx++);
            enqueue_sq_norm(&ocl, &tlayers[l].wo, d_partial, pidx++);
            enqueue_sq_norm(&ocl, &tlayers[l].w1, d_partial, pidx++);
            enqueue_sq_norm(&ocl, &tlayers[l].w3, d_partial, pidx++);
            enqueue_sq_norm(&ocl, &tlayers[l].w2, d_partial, pidx++);
        }
        g_ocl.clSetKernelArg(ocl.k_grad_scale, 0, sizeof(cl_mem), &d_partial);
        g_ocl.clSetKernelArg(ocl.k_grad_scale, 1, sizeof(int), &pidx);
        g_ocl.clSetKernelArg(ocl.k_grad_scale, 2, sizeof(float), &opts->grad_clip);
        g_ocl.clSetKernelArg(ocl.k_grad_scale, 3, sizeof(cl_mem), &d_scale_norm);
        size_t l_gs = 128;
        g_ocl.clEnqueueNDRangeKernel(ocl.queue, ocl.k_grad_scale, 1, NULL, &l_gs, &l_gs, 0, NULL, NULL);

        /* Cosine LR schedule with 10-step linear warmup */
        float prog = (float)step / (float)opts->steps;
        float lr = opts->min_lr + 0.5f * (opts->lr - opts->min_lr) * (1.0f + cosf(3.14159265f * prog));
        if (step <= 10) lr = opts->lr * ((float)step / 10.0f);
        float bc1_inv = 1.0f / (1.0f - powf(0.9f, (float)step));
        float bc2_inv = 1.0f / (1.0f - powf(0.999f, (float)step));

        apply_adamw(&ocl, &p_emb, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm);
        apply_adamw(&ocl, &p_rms_final, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm);
        for (int l = 0; l < L; l++) {
            apply_adamw(&ocl, &tlayers[l].rms_att, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm);
            apply_adamw(&ocl, &tlayers[l].rms_ffn, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm);
            apply_adamw(&ocl, &tlayers[l].wq, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm);
            apply_adamw(&ocl, &tlayers[l].wk, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm);
            apply_adamw(&ocl, &tlayers[l].wv, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm);
            apply_adamw(&ocl, &tlayers[l].wo, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm);
            apply_adamw(&ocl, &tlayers[l].w1, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm);
            apply_adamw(&ocl, &tlayers[l].w3, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm);
            apply_adamw(&ocl, &tlayers[l].w2, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm);
        }

        if (step == 1 || step % 20 == 0 || step == opts->steps) {
            float sn[2] = { 1.0f, 0.0f };
            g_ocl.clEnqueueReadBuffer(ocl.queue, d_scale_norm, CL_FALSE, 0, 2 * sizeof(float), sn, 0, NULL, NULL);
            g_ocl.clEnqueueReadBuffer(ocl.queue, d_losses, CL_TRUE, 0, (size_t)N_tok * sizeof(float), h_losses, 0, NULL, NULL);
            double sum_l = 0.0;
            for (int i = 0; i < N_tok; i++) sum_l += h_losses[i];
            last_loss = (float)(sum_l / (double)N_tok);
            double elapsed = t_now() - t_start;
            double tok_s = ((double)step * N_tok) / (elapsed > 0.001 ? elapsed : 0.001);
            printf("[TRAIN%s] step %4d/%d | loss=%.4f | gnorm=%.3f | lr=%.2e | %.0f tok/s | %.1fs\n",
                   qat ? "-QAT" : "", step, opts->steps, last_loss, sn[1], lr, tok_s, elapsed);
            fflush(stdout);
            if (isnan(last_loss) || isinf(last_loss)) {
                fprintf(stderr, "[TRAIN] Divergence detected!\n");
                break;
            }
        }
    }

    /* Read trained weights back to SilModel */
    g_ocl.clEnqueueReadBuffer(ocl.queue, p_emb.w, CL_TRUE, 0, p_emb.elems * sizeof(float), m->token_emb, 0, NULL, NULL);
    memcpy(m->lm_head.f32, m->token_emb, p_emb.elems * sizeof(float));
    g_ocl.clEnqueueReadBuffer(ocl.queue, p_rms_final.w, CL_TRUE, 0, p_rms_final.elems * sizeof(float), m->rms_final, 0, NULL, NULL);
    for (int l = 0; l < L; l++) {
        TrainLayer* TL = &tlayers[l];
        SilLayer* SL = &m->layers[l];
        g_ocl.clEnqueueReadBuffer(ocl.queue, TL->rms_att.w, CL_TRUE, 0, TL->rms_att.elems * sizeof(float), SL->rms_att, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl.queue, TL->rms_ffn.w, CL_TRUE, 0, TL->rms_ffn.elems * sizeof(float), SL->rms_ffn, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl.queue, TL->wq.w, CL_TRUE, 0, TL->wq.elems * sizeof(float), SL->wq.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl.queue, TL->wk.w, CL_TRUE, 0, TL->wk.elems * sizeof(float), SL->wk.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl.queue, TL->wv.w, CL_TRUE, 0, TL->wv.elems * sizeof(float), SL->wv.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl.queue, TL->wo.w, CL_TRUE, 0, TL->wo.elems * sizeof(float), SL->wo.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl.queue, TL->w1.w, CL_TRUE, 0, TL->w1.elems * sizeof(float), SL->w1.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl.queue, TL->w3.w, CL_TRUE, 0, TL->w3.elems * sizeof(float), SL->w3.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl.queue, TL->w2.w, CL_TRUE, 0, TL->w2.elems * sizeof(float), SL->w2.f32, 0, NULL, NULL);
    }

    /* Cleanup */
    free(h_in); free(h_tgt); free(h_losses);
    g_ocl.clReleaseMemObject(d_rcos); g_ocl.clReleaseMemObject(d_rsin);
    g_ocl.clReleaseMemObject(d_in_toks); g_ocl.clReleaseMemObject(d_tgt_toks);
    g_ocl.clReleaseMemObject(d_partial);
    g_ocl.clReleaseMemObject(d_scale_norm);
    g_ocl.clReleaseMemObject(d_xb_final); g_ocl.clReleaseMemObject(d_inv_final);
    g_ocl.clReleaseMemObject(d_logits); g_ocl.clReleaseMemObject(d_losses);
    g_ocl.clReleaseMemObject(d_x_cur); g_ocl.clReleaseMemObject(d_xb);
    g_ocl.clReleaseMemObject(d_q); g_ocl.clReleaseMemObject(d_k); g_ocl.clReleaseMemObject(d_v);
    g_ocl.clReleaseMemObject(d_att_out); g_ocl.clReleaseMemObject(d_s_buf);
    g_ocl.clReleaseMemObject(d_h1); g_ocl.clReleaseMemObject(d_h3); g_ocl.clReleaseMemObject(d_h_silu);
    for (int l = 0; l <= L; l++) g_ocl.clReleaseMemObject(d_x_act[l]);
    free(d_x_act);
    for (int l = 0; l < L; l++) {
        TrainLayer* TL = &tlayers[l];
        free_param(&TL->rms_att); free_param(&TL->rms_ffn);
        free_param(&TL->wq); free_param(&TL->wk); free_param(&TL->wv); free_param(&TL->wo);
        free_param(&TL->w1); free_param(&TL->w3); free_param(&TL->w2);
        g_ocl.clReleaseMemObject(TL->x_mid); g_ocl.clReleaseMemObject(TL->xb_att);
        g_ocl.clReleaseMemObject(TL->xb_ffn); g_ocl.clReleaseMemObject(TL->inv_att);
        g_ocl.clReleaseMemObject(TL->inv_ffn); g_ocl.clReleaseMemObject(TL->q);
        g_ocl.clReleaseMemObject(TL->k); g_ocl.clReleaseMemObject(TL->v);
        g_ocl.clReleaseMemObject(TL->att_out); g_ocl.clReleaseMemObject(TL->p_probs);
        g_ocl.clReleaseMemObject(TL->h1); g_ocl.clReleaseMemObject(TL->h3); g_ocl.clReleaseMemObject(TL->h_silu);
    }
    free(tlayers);
    free_param(&p_emb);
    free_param(&p_rms_final);
    free_train_ocl(&ocl);

    if (isnan(last_loss) || isinf(last_loss)) {
        sil_model_free(m);
        return NULL;
    }
    return m;
}
