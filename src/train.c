#include "train.h"
#include "eval.h"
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
    cl_kernel k_sgemm128_nn, k_sgemm128_nt, k_sgemm128_tn;
    cl_kernel k_ste_t158;
    cl_kernel k_emb_fwd, k_emb_bwd;
    cl_kernel k_rms_fwd, k_rms_bwd_dx, k_rms_bwd_dw;
    cl_kernel k_rope;
    cl_kernel k_attn_fwd, k_attn_bwd_dq, k_attn_bwd_dkv;
    cl_kernel k_swiglu_fwd, k_swiglu_bwd;
    cl_kernel k_ce_fwd_bwd;
    cl_kernel k_grad_norm, k_grad_scale, k_adamw, k_adamw_f4, k_zero;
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

#define MAX_PROF_EVS 2048

typedef struct {
    int      active;
    int      count;
    cl_event evs[MAX_PROF_EVS];
    int      bkt[MAX_PROF_EVS];
} SilProfCtx;

enum {
    PROF_SGEMM_NT = 0,
    PROF_SGEMM_NN = 1,
    PROF_SGEMM_TN = 2,
    PROF_ATTN     = 3,
    PROF_ELEM     = 4,
    PROF_CE       = 5,
    PROF_QAT      = 6,
    PROF_OPT      = 7,
    PROF_BUCKETS  = 8
};

static cl_int enqueue_k(TrainOcl* ocl, cl_kernel k, cl_uint dim, const size_t* gws, const size_t* lws,
                        SilProfCtx* prof, int bkt) {
    cl_event* evp = NULL;
    if (prof && prof->active && prof->count < MAX_PROF_EVS) {
        prof->bkt[prof->count] = bkt;
        evp = &prof->evs[prof->count++];
    }
    return g_ocl.clEnqueueNDRangeKernel(ocl->queue, k, dim, NULL, gws, lws, 0, NULL, evp);
}

static void prof_finish_and_print(TrainOcl* ocl, SilProfCtx* prof, int step, int B, int S, int d, int L) {
    if (!prof || !prof->active) return;
    g_ocl.clFinish(ocl->queue);

    double bkt_ms[PROF_BUCKETS] = {0};
    int bkt_cnt[PROF_BUCKETS] = {0};
    double total_ms = 0.0;
    for (int i = 0; i < prof->count; i++) {
        cl_ulong ts = 0, te = 0;
        if (g_ocl.clGetEventProfilingInfo(prof->evs[i], CL_PROFILING_COMMAND_START, sizeof(ts), &ts, NULL) == CL_SUCCESS &&
            g_ocl.clGetEventProfilingInfo(prof->evs[i], CL_PROFILING_COMMAND_END, sizeof(te), &te, NULL) == CL_SUCCESS &&
            te >= ts) {
            double ms = (double)(te - ts) * 1e-6;
            int b = prof->bkt[i];
            bkt_ms[b] += ms;
            bkt_cnt[b]++;
            total_ms += ms;
        }
        g_ocl.clReleaseEvent(prof->evs[i]);
    }
    prof->active = 0;
    prof->count = 0;

    static const char* names[PROF_BUCKETS] = {
        "SGEMM_NT (fwd)",
        "SGEMM_NN (bwd_dx)",
        "SGEMM_TN (bwd_dw)",
        "Attention (fwd+bwd)",
        "Norm+RoPE+GLU+Emb",
        "CrossEntropy",
        "QAT_STE_Quant",
        "GradNorm+AdamW"
    };
    double sgemm_ms = bkt_ms[0] + bkt_ms[1] + bkt_ms[2];
    printf("[PROFILE] Step %d GPU Kernel Breakdown (B=%d, S=%d, d=%d, L=%d | kernel_sum=%.2f ms, %.1f%% SGEMM):\n",
           step, B, S, d, L, total_ms, total_ms > 0.0 ? (100.0 * sgemm_ms / total_ms) : 0.0);
    for (int b = 0; b < PROF_BUCKETS; b++) {
        if (bkt_cnt[b] == 0) continue;
        printf("  %-20s | %4d calls | %8.2f ms | %5.1f%%\n",
               names[b], bkt_cnt[b], bkt_ms[b], total_ms > 0.0 ? (100.0 * bkt_ms[b] / total_ms) : 0.0);
    }
    fflush(stdout);
}

enum {
    SGEMM_NN = 0,
    SGEMM_NT = 1,
    SGEMM_TN = 2
};

static void run_sgemm(TrainOcl* ocl, int op, cl_mem A, cl_mem B, cl_mem C,
                      int M, int N, int K, float beta, SilProfCtx* prof, int bkt) {
    int use128 = (M >= 128 && N >= 128);
    cl_kernel k = use128
        ? ((op == SGEMM_NN) ? ocl->k_sgemm128_nn : ((op == SGEMM_NT) ? ocl->k_sgemm128_nt : ocl->k_sgemm128_tn))
        : ((op == SGEMM_NN) ? ocl->k_sgemm_nn    : ((op == SGEMM_NT) ? ocl->k_sgemm_nt    : ocl->k_sgemm_tn));
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &A);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &B);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &C);
    g_ocl.clSetKernelArg(k, 3, sizeof(int), &M);
    g_ocl.clSetKernelArg(k, 4, sizeof(int), &N);
    g_ocl.clSetKernelArg(k, 5, sizeof(int), &K);
    g_ocl.clSetKernelArg(k, 6, sizeof(float), &beta);
    size_t lws[2] = { 16, 16 };
    size_t gws[2] = {
        use128 ? (((size_t)(N + 127) / 128) * 16) : (((size_t)(N + 63) / 64) * 16),
        ((size_t)(M + 127) / 128) * 16
    };
    enqueue_k(ocl, k, 2, gws, lws, prof, bkt);
}

static int init_train_ocl(TrainOcl* ocl, const char* kernel_dir, int enable_profiling, int verbose_build) {
    memset(ocl, 0, sizeof(*ocl));
    char dname[256] = {0};
    if (ocl_find_device(SIL_DEV_NVIDIA_GPU, &ocl->plat, &ocl->dev, dname, sizeof(dname)) != 0) {
        fprintf(stderr, "[TRAIN] NVIDIA GT 740M not found!\n");
        return -1;
    }
    cl_int err = 0;
    ocl->ctx = g_ocl.clCreateContext(NULL, 1, &ocl->dev, NULL, NULL, &err);
    ocl->queue = g_ocl.clCreateCommandQueue(ocl->ctx, ocl->dev, enable_profiling ? CL_QUEUE_PROFILING_ENABLE : 0, &err);
    char kpath[512];
    snprintf(kpath, sizeof(kpath), "%s/gk208_train.cl", kernel_dir);
    const char* bopts = verbose_build
        ? "-cl-fast-relaxed-math -cl-mad-enable -cl-no-signed-zeros -cl-nv-opt-level=3 -cl-nv-verbose"
        : "-cl-fast-relaxed-math -cl-mad-enable -cl-no-signed-zeros -cl-nv-opt-level=3";
    ocl->prog = ocl_build_program_from_file(ocl->ctx, ocl->dev, kpath, bopts, NULL);
    if (!ocl->prog) return -1;

    if (verbose_build) {
        size_t lsz = 0;
        g_ocl.clGetProgramBuildInfo(ocl->prog, ocl->dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &lsz);
        if (lsz > 1) {
            char* log = (char*)calloc(1, lsz + 1);
            g_ocl.clGetProgramBuildInfo(ocl->prog, ocl->dev, CL_PROGRAM_BUILD_LOG, lsz, log, NULL);
            printf("[PTXAS] Register / Spill Info:\n");
            char* p = log;
            while (p && *p) {
                char* nl = strchr(p, '\n');
                if (nl) *nl = '\0';
                if (strstr(p, "Function") || strstr(p, "registers") || strstr(p, "spill") || strstr(p, "smem") || strstr(p, "gmem")) {
                    printf("  %s\n", p);
                }
                p = nl ? (nl + 1) : NULL;
            }
            free(log);
        }
    }

    ocl->k_sgemm_nn     = g_ocl.clCreateKernel(ocl->prog, "sgemm_nn", &err);
    ocl->k_sgemm_nt     = g_ocl.clCreateKernel(ocl->prog, "sgemm_nt", &err);
    ocl->k_sgemm_tn     = g_ocl.clCreateKernel(ocl->prog, "sgemm_tn", &err);
    ocl->k_sgemm128_nn  = g_ocl.clCreateKernel(ocl->prog, "sgemm128_nn", &err);
    ocl->k_sgemm128_nt  = g_ocl.clCreateKernel(ocl->prog, "sgemm128_nt", &err);
    ocl->k_sgemm128_tn  = g_ocl.clCreateKernel(ocl->prog, "sgemm128_tn", &err);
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
    ocl->k_adamw_f4     = g_ocl.clCreateKernel(ocl->prog, "adamw_step_f4", &err);
    ocl->k_zero         = g_ocl.clCreateKernel(ocl->prog, "zero_buf", &err);
    return 0;
}

static void free_train_ocl(TrainOcl* ocl) {
    if (ocl->k_sgemm_nn) g_ocl.clReleaseKernel(ocl->k_sgemm_nn);
    if (ocl->k_sgemm_nt) g_ocl.clReleaseKernel(ocl->k_sgemm_nt);
    if (ocl->k_sgemm_tn) g_ocl.clReleaseKernel(ocl->k_sgemm_tn);
    if (ocl->k_sgemm128_nn) g_ocl.clReleaseKernel(ocl->k_sgemm128_nn);
    if (ocl->k_sgemm128_nt) g_ocl.clReleaseKernel(ocl->k_sgemm128_nt);
    if (ocl->k_sgemm128_tn) g_ocl.clReleaseKernel(ocl->k_sgemm128_tn);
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
    if (ocl->k_adamw_f4) g_ocl.clReleaseKernel(ocl->k_adamw_f4);
    if (ocl->k_zero) g_ocl.clReleaseKernel(ocl->k_zero);
    if (ocl->prog) g_ocl.clReleaseProgram(ocl->prog);
    if (ocl->queue) g_ocl.clReleaseCommandQueue(ocl->queue);
    if (ocl->ctx) g_ocl.clReleaseContext(ocl->ctx);
}

static int bench_sgemm_shape(TrainOcl* ocl, int op, const char* name, int M, int N, int K, int reps) {
    float* hA = (float*)malloc((size_t)M * K * sizeof(float));
    float* hB = (float*)malloc((size_t)K * N * sizeof(float));
    float* hC = (float*)malloc((size_t)M * N * sizeof(float));
    for (int i = 0; i < M * K; i++) hA[i] = ((i % 17) - 8) * 0.04f;
    for (int i = 0; i < K * N; i++) hB[i] = ((i % 13) - 6) * 0.04f;

    cl_mem dA = buf_create_f32(ocl->ctx, (size_t)M * K, hA);
    cl_mem dB = buf_create_f32(ocl->ctx, (size_t)K * N, hB);
    cl_mem dC = buf_create_f32(ocl->ctx, (size_t)M * N, NULL);

    run_sgemm(ocl, op, dA, dB, dC, M, N, K, 0.0f, NULL, 0);
    g_ocl.clFinish(ocl->queue);
    g_ocl.clEnqueueReadBuffer(ocl->queue, dC, CL_TRUE, 0, (size_t)M * N * sizeof(float), hC, 0, NULL, NULL);

    float max_err = 0.0f;
    int cr = (M < 16) ? M : 16, cc = (N < 16) ? N : 16;
    for (int r = 0; r < cr; r++) {
        for (int c = 0; c < cc; c++) {
            float ref = 0.0f;
            for (int k = 0; k < K; k++) {
                float a = (op == SGEMM_TN) ? hA[k * M + r] : hA[r * K + k];
                float b = (op == SGEMM_NT) ? hB[c * K + k] : hB[k * N + c];
                ref += a * b;
            }
            float err = fabsf(hC[r * N + c] - ref);
            if (err > max_err) max_err = err;
        }
    }

    double t0 = t_now();
    for (int r = 0; r < reps; r++) run_sgemm(ocl, op, dA, dB, dC, M, N, K, 0.0f, NULL, 0);
    g_ocl.clFinish(ocl->queue);
    double dt = t_now() - t0;
    double gflops = (2.0 * M * N * K * reps) / (dt * 1e9);
    printf("[TRAIN-CHECK] %-24s (%4dx%4dx%4d): %6.1f GFLOP/s | max_err=%.6f\n", name, M, N, K, gflops, max_err);

    g_ocl.clReleaseMemObject(dA);
    g_ocl.clReleaseMemObject(dB);
    g_ocl.clReleaseMemObject(dC);
    free(hA); free(hB); free(hC);
    return (max_err <= 1e-3f) ? 0 : -1;
}

int train_sanity_check(const char* kernel_dir) {
    TrainOcl ocl;
    if (init_train_ocl(&ocl, kernel_dir, 0, 1) != 0) return -1;

    int fail = 0;
    fail |= bench_sgemm_shape(&ocl, SGEMM_NN, "sgemm128_nn (512^3)",     512, 512, 512, 20);
    fail |= bench_sgemm_shape(&ocl, SGEMM_NT, "sgemm128_nt (13M FFN)",  1024, 960, 320, 20);
    fail |= bench_sgemm_shape(&ocl, SGEMM_TN, "sgemm128_tn (13M dW)",    960, 320,1024, 20);
    free_train_ocl(&ocl);

    if (fail) {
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

static void ste_quant(TrainOcl* ocl, const TrainParam* p, SilProfCtx* prof) {
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 0, sizeof(cl_mem), &p->w);
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 1, sizeof(cl_mem), &p->q);
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 2, sizeof(int), &p->rows);
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 3, sizeof(int), &p->cols);
    size_t lws = 128, gws = (size_t)p->rows * 128;
    enqueue_k(ocl, ocl->k_ste_t158, 1, &gws, &lws, prof, PROF_QAT);
}

static int enqueue_sq_norm(TrainOcl* ocl, const TrainParam* p, cl_mem d_partial, int out_idx, SilProfCtx* prof) {
    int n = (int)p->elems;
    int ng = (n >= 65536) ? 8 : ((n >= 16384) ? 4 : 1);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 0, sizeof(cl_mem), &p->dw);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 1, sizeof(cl_mem), &d_partial);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 2, sizeof(int), &out_idx);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 3, sizeof(int), &n);
    size_t lws = 256, gws = (size_t)ng * 256u;
    enqueue_k(ocl, ocl->k_grad_norm, 1, &gws, &lws, prof, PROF_OPT);
    return ng;
}

static void apply_adamw(TrainOcl* ocl, TrainParam* p, float lr, float wd, float bc1_inv, float bc2_inv,
                        cl_mem d_scale_norm, SilProfCtx* prof) {
    int n = (int)p->elems;
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    int use_f4 = ((n & 3) == 0);
    cl_kernel k = use_f4 ? ocl->k_adamw_f4 : ocl->k_adamw;
    int cnt = use_f4 ? (n >> 2) : n;
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &p->w);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &p->dw);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &p->m);
    g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &p->v);
    g_ocl.clSetKernelArg(k, 4, sizeof(int), &cnt);
    g_ocl.clSetKernelArg(k, 5, sizeof(float), &lr);
    g_ocl.clSetKernelArg(k, 6, sizeof(float), &b1);
    g_ocl.clSetKernelArg(k, 7, sizeof(float), &b2);
    g_ocl.clSetKernelArg(k, 8, sizeof(float), &eps);
    g_ocl.clSetKernelArg(k, 9, sizeof(float), &wd);
    g_ocl.clSetKernelArg(k, 10, sizeof(float), &bc1_inv);
    g_ocl.clSetKernelArg(k, 11, sizeof(float), &bc2_inv);
    g_ocl.clSetKernelArg(k, 12, sizeof(cl_mem), &d_scale_norm);
    size_t lws = 256, gws = ((size_t)(cnt + 255) / 256) * 256;
    enqueue_k(ocl, k, 1, &gws, &lws, prof, PROF_OPT);
}

/* Binary Checkpoint I/O (atomic replace via .tmp + MoveFileExA) */
#define SIL_CKPT_MAGIC   0x4B434C53u /* "SLCK" */
#define SIL_CKPT_VERSION 1u

typedef struct {
    uint32_t  magic;
    uint32_t  version;
    SilConfig cfg;
    int32_t   step;
    int32_t   total_steps;
    int32_t   qat_t158;
    int32_t   lr_sched;
    uint32_t  rng_state;
    double    best_val_loss;
    double    total_elapsed_sec;
} SilCkptHeader;

static void read_weights_to_model(TrainOcl* ocl, TrainParam* p_emb, TrainParam* p_rms_final,
                                  TrainLayer* tlayers, SilModel* m) {
    int L = m->cfg.n_layers;
    g_ocl.clEnqueueReadBuffer(ocl->queue, p_emb->w, CL_TRUE, 0, p_emb->elems * sizeof(float), m->token_emb, 0, NULL, NULL);
    memcpy(m->lm_head.f32, m->token_emb, p_emb->elems * sizeof(float));
    g_ocl.clEnqueueReadBuffer(ocl->queue, p_rms_final->w, CL_TRUE, 0, p_rms_final->elems * sizeof(float), m->rms_final, 0, NULL, NULL);
    for (int l = 0; l < L; l++) {
        TrainLayer* TL = &tlayers[l];
        SilLayer* SL = &m->layers[l];
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->rms_att.w, CL_TRUE, 0, TL->rms_att.elems * sizeof(float), SL->rms_att, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->rms_ffn.w, CL_TRUE, 0, TL->rms_ffn.elems * sizeof(float), SL->rms_ffn, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->wq.w, CL_TRUE, 0, TL->wq.elems * sizeof(float), SL->wq.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->wk.w, CL_TRUE, 0, TL->wk.elems * sizeof(float), SL->wk.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->wv.w, CL_TRUE, 0, TL->wv.elems * sizeof(float), SL->wv.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->wo.w, CL_TRUE, 0, TL->wo.elems * sizeof(float), SL->wo.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->w1.w, CL_TRUE, 0, TL->w1.elems * sizeof(float), SL->w1.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->w3.w, CL_TRUE, 0, TL->w3.elems * sizeof(float), SL->w3.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->w2.w, CL_TRUE, 0, TL->w2.elems * sizeof(float), SL->w2.f32, 0, NULL, NULL);
    }
}

static int ckpt_write_param(FILE* f, TrainOcl* ocl, const TrainParam* p, float* tmp_buf) {
    size_t bytes = p->elems * sizeof(float);
    cl_mem bufs[3] = { p->w, p->m, p->v };
    for (int i = 0; i < 3; i++) {
        g_ocl.clEnqueueReadBuffer(ocl->queue, bufs[i], CL_TRUE, 0, bytes, tmp_buf, 0, NULL, NULL);
        if (fwrite(tmp_buf, sizeof(float), p->elems, f) != p->elems) return -1;
    }
    return 0;
}

static int ckpt_read_param(FILE* f, TrainOcl* ocl, TrainParam* p, float* tmp_buf) {
    size_t bytes = p->elems * sizeof(float);
    cl_mem bufs[3] = { p->w, p->m, p->v };
    for (int i = 0; i < 3; i++) {
        if (fread(tmp_buf, sizeof(float), p->elems, f) != p->elems) return -1;
        g_ocl.clEnqueueWriteBuffer(ocl->queue, bufs[i], CL_TRUE, 0, bytes, tmp_buf, 0, NULL, NULL);
    }
    return 0;
}

static int save_checkpoint(const char* prefix, TrainOcl* ocl, const SilConfig* cfg,
                           int step, int total_steps, int qat, int lr_sched, uint32_t rng,
                           double best_val_loss, double elapsed_sec,
                           TrainParam* p_emb, TrainParam* p_rms_final, TrainLayer* tlayers,
                           float* stage, int quiet) {
    if (!prefix) return 0;
    char tmp_path[512], dst_path[512];
    snprintf(tmp_path, sizeof(tmp_path), "%s.silckpt.tmp", prefix);
    snprintf(dst_path, sizeof(dst_path), "%s.silckpt", prefix);

    g_ocl.clFinish(ocl->queue);
    FILE* f = fopen(tmp_path, "wb");
    if (!f) { fprintf(stderr, "[CKPT] Cannot open %s for writing\n", tmp_path); return -1; }

    SilCkptHeader hdr = {0};
    hdr.magic = SIL_CKPT_MAGIC;
    hdr.version = SIL_CKPT_VERSION;
    hdr.cfg = *cfg;
    hdr.step = step;
    hdr.total_steps = total_steps;
    hdr.qat_t158 = qat;
    hdr.lr_sched = lr_sched;
    hdr.rng_state = rng;
    hdr.best_val_loss = best_val_loss;
    hdr.total_elapsed_sec = elapsed_sec;

    int err = (fwrite(&hdr, sizeof(hdr), 1, f) != 1);
    if (!err) err |= ckpt_write_param(f, ocl, p_emb, stage);
    if (!err) err |= ckpt_write_param(f, ocl, p_rms_final, stage);
    for (int l = 0; l < cfg->n_layers && !err; l++) {
        err |= ckpt_write_param(f, ocl, &tlayers[l].rms_att, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].rms_ffn, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].wq, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].wk, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].wv, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].wo, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].w1, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].w3, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].w2, stage);
    }
    fflush(f);
    fclose(f);
    if (err || !MoveFileExA(tmp_path, dst_path, MOVEFILE_REPLACE_EXISTING)) {
        fprintf(stderr, "[CKPT] Failed to commit checkpoint %s\n", dst_path);
        return -1;
    }
    if (!quiet) {
        printf("[CKPT] Saved step %d/%d -> %s (%.1fs elapsed)\n", step, total_steps, dst_path, elapsed_sec);
        fflush(stdout);
    }
    return 0;
}

static int load_checkpoint(const char* path, TrainOcl* ocl, const SilConfig* cfg,
                           int* out_step, uint32_t* out_rng, double* out_best_val, double* out_elapsed,
                           TrainParam* p_emb, TrainParam* p_rms_final, TrainLayer* tlayers, float* stage) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[CKPT] Cannot open checkpoint %s\n", path); return -1; }
    SilCkptHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != SIL_CKPT_MAGIC || hdr.version != SIL_CKPT_VERSION) {
        fprintf(stderr, "[CKPT] Invalid checkpoint header in %s\n", path);
        fclose(f);
        return -1;
    }
    if (hdr.cfg.vocab_size != cfg->vocab_size || hdr.cfg.d_model != cfg->d_model ||
        hdr.cfg.n_layers != cfg->n_layers || hdr.cfg.n_heads != cfg->n_heads ||
        hdr.cfg.n_kv_heads != cfg->n_kv_heads || hdr.cfg.head_dim != cfg->head_dim ||
        hdr.cfg.d_ff != cfg->d_ff) {
        fprintf(stderr, "[CKPT] Config mismatch in %s!\n", path);
        fclose(f);
        return -1;
    }
    int err = 0;
    err |= ckpt_read_param(f, ocl, p_emb, stage);
    err |= ckpt_read_param(f, ocl, p_rms_final, stage);
    for (int l = 0; l < cfg->n_layers && !err; l++) {
        err |= ckpt_read_param(f, ocl, &tlayers[l].rms_att, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].rms_ffn, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].wq, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].wk, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].wv, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].wo, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].w1, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].w3, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].w2, stage);
    }
    fclose(f);
    if (err) {
        fprintf(stderr, "[CKPT] Truncated checkpoint data in %s\n", path);
        return -1;
    }
    g_ocl.clFinish(ocl->queue);
    *out_step = hdr.step;
    *out_rng = hdr.rng_state;
    *out_best_val = hdr.best_val_loss;
    *out_elapsed = hdr.total_elapsed_sec;
    printf("[CKPT] Resumed from %s at step %d (best_val=%.4f, prior=%.1fs)\n",
           path, hdr.step, hdr.best_val_loss, hdr.total_elapsed_sec);
    fflush(stdout);
    return 0;
}

static void append_eval_csv(const char* prefix, int step, float train_loss, const SilEvalResult* er, float lr, double elapsed) {
    if (!prefix) return;
    char csv_path[512];
    snprintf(csv_path, sizeof(csv_path), "%s_metrics.csv", prefix);
    int need_header = 0;
    FILE* test = fopen(csv_path, "rb");
    if (!test) need_header = 1;
    else fclose(test);

    FILE* f = fopen(csv_path, "ab");
    if (!f) return;
    if (need_header) {
        fprintf(f, "step,train_loss,val_loss,ppl,top1_pct,top5_pct,blimp_ok,cloze_ok,lr,elapsed_sec\n");
    }
    fprintf(f, "%d,%.6f,%.6f,%.4f,%.2f,%.2f,%d,%d,%.6e,%.2f\n",
            step, train_loss, er->val_loss, er->ppl, er->top1_pct, er->top5_pct,
            er->blimp_ok, er->cloze_ok, lr, elapsed);
    fclose(f);
}

SilModel* train_model_gt740m(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                             const SilTrainOpts* opts, const char* kernel_dir) {
    TrainOcl ocl;
    if (init_train_ocl(&ocl, kernel_dir, opts->profile_gpu, 0) != 0) return NULL;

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
            free_train_ocl(&ocl);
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
    cl_mem d_partial  = buf_create_f32(ocl.ctx, (size_t)(2 + 9 * L + 8) * 8u, NULL);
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

    size_t max_elems = p_emb.elems;
    if ((size_t)d_ff * d > max_elems) max_elems = (size_t)d_ff * d;
    if ((size_t)q_dim * d > max_elems) max_elems = (size_t)q_dim * d;
    float* ckpt_stage = (float*)malloc(max_elems * sizeof(float));

    uint32_t rng = opts->seed ? opts->seed : 12345u;
    int start_step = 0;
    double best_val_loss = 1e30;
    double prior_elapsed = 0.0;
    int no_improve = 0;

    if (opts->resume_path) {
        if (load_checkpoint(opts->resume_path, &ocl, &fcfg, &start_step, &rng, &best_val_loss, &prior_elapsed,
                            &p_emb, &p_rms_final, tlayers, ckpt_stage) != 0) {
            free(ckpt_stage); free(h_in); free(h_tgt); free(h_losses);
            sil_model_free(m);
            free_train_ocl(&ocl);
            return NULL;
        }
    }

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

    for (int step = start_step + 1; step <= opts->steps; step++) {
        prof.active = (opts->profile_gpu && step == prof_target_step) ? 1 : 0;
        prof.count = 0;
        SilProfCtx* pp = prof.active ? &prof : NULL;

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
            ste_quant(&ocl, &p_emb, pp);
            for (int l = 0; l < L; l++) {
                ste_quant(&ocl, &tlayers[l].wq, pp); ste_quant(&ocl, &tlayers[l].wk, pp);
                ste_quant(&ocl, &tlayers[l].wv, pp); ste_quant(&ocl, &tlayers[l].wo, pp);
                ste_quant(&ocl, &tlayers[l].w1, pp); ste_quant(&ocl, &tlayers[l].w3, pp);
                ste_quant(&ocl, &tlayers[l].w2, pp);
            }
        }

        /* Embed fwd */
        g_ocl.clSetKernelArg(ocl.k_emb_fwd, 0, sizeof(cl_mem), &p_emb.w);
        g_ocl.clSetKernelArg(ocl.k_emb_fwd, 1, sizeof(cl_mem), &d_in_toks);
        g_ocl.clSetKernelArg(ocl.k_emb_fwd, 2, sizeof(cl_mem), &d_x_act[0]);
        g_ocl.clSetKernelArg(ocl.k_emb_fwd, 3, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_emb_fwd, 4, sizeof(int), &d);
        size_t l_ef = 256, g_ef = ((size_t)(N_tok * d + 255) / 256) * 256;
        enqueue_k(&ocl, ocl.k_emb_fwd, 1, &g_ef, &l_ef, pp, PROF_ELEM);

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
            enqueue_k(&ocl, ocl.k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);

            run_sgemm(&ocl, SGEMM_NT, TL->xb_att, wq, TL->q, N_tok, q_dim,  d, 0.0f, pp, PROF_SGEMM_NT);
            run_sgemm(&ocl, SGEMM_NT, TL->xb_att, wk, TL->k, N_tok, kv_dim, d, 0.0f, pp, PROF_SGEMM_NT);
            run_sgemm(&ocl, SGEMM_NT, TL->xb_att, wv, TL->v, N_tok, kv_dim, d, 0.0f, pp, PROF_SGEMM_NT);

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
            enqueue_k(&ocl, ocl.k_rope, 1, &g_rpq, &l_rp, pp, PROF_ELEM);

            g_ocl.clSetKernelArg(ocl.k_rope, 0, sizeof(cl_mem), &TL->k);
            g_ocl.clSetKernelArg(ocl.k_rope, 5, sizeof(int), &fcfg.n_kv_heads);
            size_t g_rpk = ((size_t)(N_tok * kv_dim / 2 + 127) / 128) * 128;
            enqueue_k(&ocl, ocl.k_rope, 1, &g_rpk, &l_rp, pp, PROF_ELEM);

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
            size_t l_af = 128, g_af = (size_t)B * fcfg.n_heads * (((size_t)S + 3u) / 4u) * 128u;
            enqueue_k(&ocl, ocl.k_attn_fwd, 1, &g_af, &l_af, pp, PROF_ATTN);

            g_ocl.clEnqueueCopyBuffer(ocl.queue, d_x_act[l], TL->x_mid, 0, 0, (size_t)N_tok * d * sizeof(float), 0, NULL, NULL);
            run_sgemm(&ocl, SGEMM_NT, TL->att_out, wo, TL->x_mid, N_tok, d, q_dim, 1.0f, pp, PROF_SGEMM_NT);

            /* RMSNorm FFN */
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 0, sizeof(cl_mem), &TL->x_mid);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 1, sizeof(cl_mem), &TL->rms_ffn.w);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 2, sizeof(cl_mem), &TL->xb_ffn);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 3, sizeof(cl_mem), &TL->inv_ffn);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 5, sizeof(int), &d);
            g_ocl.clSetKernelArg(ocl.k_rms_fwd, 6, sizeof(float), &fcfg.rms_eps);
            enqueue_k(&ocl, ocl.k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);

            run_sgemm(&ocl, SGEMM_NT, TL->xb_ffn, w1, TL->h1, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NT);
            run_sgemm(&ocl, SGEMM_NT, TL->xb_ffn, w3, TL->h3, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NT);

            int total_ff = N_tok * d_ff;
            g_ocl.clSetKernelArg(ocl.k_swiglu_fwd, 0, sizeof(cl_mem), &TL->h1);
            g_ocl.clSetKernelArg(ocl.k_swiglu_fwd, 1, sizeof(cl_mem), &TL->h3);
            g_ocl.clSetKernelArg(ocl.k_swiglu_fwd, 2, sizeof(cl_mem), &TL->h_silu);
            g_ocl.clSetKernelArg(ocl.k_swiglu_fwd, 3, sizeof(int), &total_ff);
            size_t l_sf = 256, g_sf = ((size_t)(total_ff + 255) / 256) * 256;
            enqueue_k(&ocl, ocl.k_swiglu_fwd, 1, &g_sf, &l_sf, pp, PROF_ELEM);

            g_ocl.clEnqueueCopyBuffer(ocl.queue, TL->x_mid, d_x_act[l + 1], 0, 0, (size_t)N_tok * d * sizeof(float), 0, NULL, NULL);
            run_sgemm(&ocl, SGEMM_NT, TL->h_silu, w2, d_x_act[l + 1], N_tok, d, d_ff, 1.0f, pp, PROF_SGEMM_NT);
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
        enqueue_k(&ocl, ocl.k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);

        cl_mem w_lm = qat ? p_emb.q : p_emb.w;
        run_sgemm(&ocl, SGEMM_NT, d_xb_final, w_lm, d_logits, N_tok, V, d, 0.0f, pp, PROF_SGEMM_NT);

        float inv_N = 1.0f / (float)N_tok;
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 0, sizeof(cl_mem), &d_logits);
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 1, sizeof(cl_mem), &d_tgt_toks);
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 2, sizeof(cl_mem), &d_losses);
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 3, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 4, sizeof(int), &V);
        g_ocl.clSetKernelArg(ocl.k_ce_fwd_bwd, 5, sizeof(float), &inv_N);
        size_t l_ce = 256, g_ce = (size_t)N_tok * 256;
        enqueue_k(&ocl, ocl.k_ce_fwd_bwd, 1, &g_ce, &l_ce, pp, PROF_CE);

        /* Backward: LM Head -> Final RMSNorm -> Layers -> Embed */
        run_sgemm(&ocl, SGEMM_NN, d_logits, w_lm, d_xb, N_tok, d, V, 0.0f, pp, PROF_SGEMM_NN);
        run_sgemm(&ocl, SGEMM_TN, d_logits, d_xb_final, p_emb.dw, V, d, N_tok, 1.0f, pp, PROF_SGEMM_TN);

        int zero_n = N_tok * d;
        g_ocl.clSetKernelArg(ocl.k_zero, 0, sizeof(cl_mem), &d_x_cur);
        g_ocl.clSetKernelArg(ocl.k_zero, 1, sizeof(int), &zero_n);
        size_t lz = 256, gz = ((size_t)(zero_n + 255) / 256) * 256;
        enqueue_k(&ocl, ocl.k_zero, 1, &gz, &lz, pp, PROF_ELEM);

        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 0, sizeof(cl_mem), &d_xb);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 1, sizeof(cl_mem), &d_x_act[L]);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 2, sizeof(cl_mem), &p_rms_final.w);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 3, sizeof(cl_mem), &d_inv_final);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 4, sizeof(cl_mem), &d_x_cur);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 5, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 6, sizeof(int), &d);
        enqueue_k(&ocl, ocl.k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 0, sizeof(cl_mem), &d_xb);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 1, sizeof(cl_mem), &d_x_act[L]);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 2, sizeof(cl_mem), &d_inv_final);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 3, sizeof(cl_mem), &p_rms_final.dw);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 5, sizeof(int), &d);
        size_t l_dw[2] = { 32, 8 };
        size_t g_dw[2] = { ((size_t)(d + 31) / 32) * 32, 8 };
        enqueue_k(&ocl, ocl.k_rms_bwd_dw, 2, g_dw, l_dw, pp, PROF_ELEM);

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
            run_sgemm(&ocl, SGEMM_NN, d_x_cur, w2, d_h_silu, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NN);
            run_sgemm(&ocl, SGEMM_TN, d_x_cur, TL->h_silu, TL->w2.dw, d, d_ff, N_tok, 1.0f, pp, PROF_SGEMM_TN);

            int total_ff = N_tok * d_ff;
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 0, sizeof(cl_mem), &TL->h1);
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 1, sizeof(cl_mem), &TL->h3);
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 2, sizeof(cl_mem), &d_h_silu);
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 3, sizeof(cl_mem), &d_h1);
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 4, sizeof(cl_mem), &d_h3);
            g_ocl.clSetKernelArg(ocl.k_swiglu_bwd, 5, sizeof(int), &total_ff);
            size_t l_sf = 256, g_sf = ((size_t)(total_ff + 255) / 256) * 256;
            enqueue_k(&ocl, ocl.k_swiglu_bwd, 1, &g_sf, &l_sf, pp, PROF_ELEM);

            run_sgemm(&ocl, SGEMM_NN, d_h1, w1, d_xb, N_tok, d, d_ff, 0.0f, pp, PROF_SGEMM_NN);
            run_sgemm(&ocl, SGEMM_NN, d_h3, w3, d_xb, N_tok, d, d_ff, 1.0f, pp, PROF_SGEMM_NN);
            run_sgemm(&ocl, SGEMM_TN, d_h1, TL->xb_ffn, TL->w1.dw, d_ff, d, N_tok, 1.0f, pp, PROF_SGEMM_TN);
            run_sgemm(&ocl, SGEMM_TN, d_h3, TL->xb_ffn, TL->w3.dw, d_ff, d, N_tok, 1.0f, pp, PROF_SGEMM_TN);

            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 0, sizeof(cl_mem), &d_xb);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 1, sizeof(cl_mem), &TL->x_mid);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_ffn.w);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 3, sizeof(cl_mem), &TL->inv_ffn);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 4, sizeof(cl_mem), &d_x_cur);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 5, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 6, sizeof(int), &d);
            enqueue_k(&ocl, ocl.k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 0, sizeof(cl_mem), &d_xb);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 1, sizeof(cl_mem), &TL->x_mid);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 2, sizeof(cl_mem), &TL->inv_ffn);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_ffn.dw);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 5, sizeof(int), &d);
            enqueue_k(&ocl, ocl.k_rms_bwd_dw, 2, g_dw, l_dw, pp, PROF_ELEM);

            /* Attention bwd */
            run_sgemm(&ocl, SGEMM_NN, d_x_cur, wo, d_att_out, N_tok, q_dim, d, 0.0f, pp, PROF_SGEMM_NN);
            run_sgemm(&ocl, SGEMM_TN, d_x_cur, TL->att_out, TL->wo.dw, d, q_dim, N_tok, 1.0f, pp, PROF_SGEMM_TN);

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
            size_t l_af = 128, g_af = (size_t)B * fcfg.n_heads * (((size_t)S + 3u) / 4u) * 128u;
            enqueue_k(&ocl, ocl.k_attn_bwd_dq, 1, &g_af, &l_af, pp, PROF_ATTN);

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
            size_t g_dkv = (((size_t)B * fcfg.n_kv_heads * S + 3u) / 4u) * 128u;
            enqueue_k(&ocl, ocl.k_attn_bwd_dkv, 1, &g_dkv, &l_af, pp, PROF_ATTN);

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
            enqueue_k(&ocl, ocl.k_rope, 1, &g_rpq, &l_rp, pp, PROF_ELEM);

            g_ocl.clSetKernelArg(ocl.k_rope, 0, sizeof(cl_mem), &d_k);
            g_ocl.clSetKernelArg(ocl.k_rope, 5, sizeof(int), &fcfg.n_kv_heads);
            size_t g_rpk = ((size_t)(N_tok * kv_dim / 2 + 127) / 128) * 128;
            enqueue_k(&ocl, ocl.k_rope, 1, &g_rpk, &l_rp, pp, PROF_ELEM);

            run_sgemm(&ocl, SGEMM_NN, d_q, wq, d_xb, N_tok, d, q_dim,  0.0f, pp, PROF_SGEMM_NN);
            run_sgemm(&ocl, SGEMM_NN, d_k, wk, d_xb, N_tok, d, kv_dim, 1.0f, pp, PROF_SGEMM_NN);
            run_sgemm(&ocl, SGEMM_NN, d_v, wv, d_xb, N_tok, d, kv_dim, 1.0f, pp, PROF_SGEMM_NN);
            run_sgemm(&ocl, SGEMM_TN, d_q, TL->xb_att, TL->wq.dw, q_dim,  d, N_tok, 1.0f, pp, PROF_SGEMM_TN);
            run_sgemm(&ocl, SGEMM_TN, d_k, TL->xb_att, TL->wk.dw, kv_dim, d, N_tok, 1.0f, pp, PROF_SGEMM_TN);
            run_sgemm(&ocl, SGEMM_TN, d_v, TL->xb_att, TL->wv.dw, kv_dim, d, N_tok, 1.0f, pp, PROF_SGEMM_TN);

            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 0, sizeof(cl_mem), &d_xb);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 1, sizeof(cl_mem), &d_x_act[l]);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_att.w);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 3, sizeof(cl_mem), &TL->inv_att);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 4, sizeof(cl_mem), &d_x_cur);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 5, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dx, 6, sizeof(int), &d);
            enqueue_k(&ocl, ocl.k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 0, sizeof(cl_mem), &d_xb);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 1, sizeof(cl_mem), &d_x_act[l]);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 2, sizeof(cl_mem), &TL->inv_att);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_att.dw);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl.k_rms_bwd_dw, 5, sizeof(int), &d);
            enqueue_k(&ocl, ocl.k_rms_bwd_dw, 2, g_dw, l_dw, pp, PROF_ELEM);
        }

        /* Embed bwd */
        g_ocl.clSetKernelArg(ocl.k_emb_bwd, 0, sizeof(cl_mem), &p_emb.dw);
        g_ocl.clSetKernelArg(ocl.k_emb_bwd, 1, sizeof(cl_mem), &d_in_toks);
        g_ocl.clSetKernelArg(ocl.k_emb_bwd, 2, sizeof(cl_mem), &d_x_cur);
        g_ocl.clSetKernelArg(ocl.k_emb_bwd, 3, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl.k_emb_bwd, 4, sizeof(int), &d);
        size_t l_eb = 128, g_eb = ((size_t)(d + 127) / 128) * 128;
        enqueue_k(&ocl, ocl.k_emb_bwd, 1, &g_eb, &l_eb, pp, PROF_ELEM);

        /* Zero-sync GPU global gradient norm clip */
        int pidx = 0;
        pidx += enqueue_sq_norm(&ocl, &p_emb, d_partial, pidx, pp);
        pidx += enqueue_sq_norm(&ocl, &p_rms_final, d_partial, pidx, pp);
        for (int l = 0; l < L; l++) {
            pidx += enqueue_sq_norm(&ocl, &tlayers[l].rms_att, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &tlayers[l].rms_ffn, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &tlayers[l].wq, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &tlayers[l].wk, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &tlayers[l].wv, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &tlayers[l].wo, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &tlayers[l].w1, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &tlayers[l].w3, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &tlayers[l].w2, d_partial, pidx, pp);
        }
        g_ocl.clSetKernelArg(ocl.k_grad_scale, 0, sizeof(cl_mem), &d_partial);
        g_ocl.clSetKernelArg(ocl.k_grad_scale, 1, sizeof(int), &pidx);
        g_ocl.clSetKernelArg(ocl.k_grad_scale, 2, sizeof(float), &opts->grad_clip);
        g_ocl.clSetKernelArg(ocl.k_grad_scale, 3, sizeof(cl_mem), &d_scale_norm);
        size_t l_gs = 128;
        enqueue_k(&ocl, ocl.k_grad_scale, 1, &l_gs, &l_gs, pp, PROF_OPT);

        /* LR schedule: WSD (1) or Cosine (0) */
        float lr = opts->lr;
        if (opts->lr_sched == 1) {
            int warmup = (opts->steps >= 200) ? 20 : 10;
            int decay_start = (int)((double)opts->steps * 0.80);
            if (decay_start <= warmup) decay_start = warmup + 1;
            if (step <= warmup) {
                lr = opts->lr * ((float)step / (float)warmup);
            } else if (step <= decay_start) {
                lr = opts->lr;
            } else {
                float dprog = (float)(step - decay_start) / (float)(opts->steps - decay_start);
                if (dprog > 1.0f) dprog = 1.0f;
                lr = opts->min_lr + 0.5f * (opts->lr - opts->min_lr) * (1.0f + cosf(3.14159265f * dprog));
            }
        } else {
            float prog = (float)step / (float)opts->steps;
            lr = opts->min_lr + 0.5f * (opts->lr - opts->min_lr) * (1.0f + cosf(3.14159265f * prog));
            if (step <= 10) lr = opts->lr * ((float)step / 10.0f);
        }
        float bc1_inv = 1.0f / (1.0f - powf(0.9f, (float)step));
        float bc2_inv = 1.0f / (1.0f - powf(0.999f, (float)step));

        apply_adamw(&ocl, &p_emb, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
        apply_adamw(&ocl, &p_rms_final, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
        for (int l = 0; l < L; l++) {
            apply_adamw(&ocl, &tlayers[l].rms_att, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
            apply_adamw(&ocl, &tlayers[l].rms_ffn, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
            apply_adamw(&ocl, &tlayers[l].wq, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            apply_adamw(&ocl, &tlayers[l].wk, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            apply_adamw(&ocl, &tlayers[l].wv, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            apply_adamw(&ocl, &tlayers[l].wo, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            apply_adamw(&ocl, &tlayers[l].w1, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            apply_adamw(&ocl, &tlayers[l].w3, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            apply_adamw(&ocl, &tlayers[l].w2, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
        }

        if (prof.active) {
            double p0 = t_now();
            prof_finish_and_print(&ocl, &prof, step, B, S, d, L);
            overhead_sec += (t_now() - p0);
        }

        int log_due  = (step == start_step + 1 || step % 20 == 0 || step == opts->steps);
        int eval_due = (opts->eval_every > 0 && opts->bpe && opts->corpus_path &&
                        (step % opts->eval_every == 0 || step == opts->steps));
        int ckpt_due = (opts->out_prefix && ((opts->ckpt_every > 0 && step % opts->ckpt_every == 0) || step == opts->steps));

        if (log_due || eval_due) {
            float sn[2] = { 1.0f, 0.0f };
            g_ocl.clEnqueueReadBuffer(ocl.queue, d_scale_norm, CL_FALSE, 0, 2 * sizeof(float), sn, 0, NULL, NULL);
            g_ocl.clEnqueueReadBuffer(ocl.queue, d_losses, CL_TRUE, 0, (size_t)N_tok * sizeof(float), h_losses, 0, NULL, NULL);
            double sum_l = 0.0;
            for (int i = 0; i < N_tok; i++) sum_l += h_losses[i];
            last_loss = (float)(sum_l / (double)N_tok);

            if (log_due) {
                double train_elapsed = (t_now() - t_start) - overhead_sec;
                if (train_elapsed < 0.001) train_elapsed = 0.001;
                double total_elapsed = prior_elapsed + train_elapsed;
                double tok_s = ((double)(step - start_step) * N_tok) / train_elapsed;
                printf("[TRAIN%s] step %4d/%d | loss=%.4f | gnorm=%.3f | lr=%.2e | %.0f tok/s | %.1fs\n",
                       qat ? "-QAT" : "", step, opts->steps, last_loss, sn[1], lr, tok_s, total_elapsed);
                fflush(stdout);
            }
            if (isnan(last_loss) || isinf(last_loss)) {
                fprintf(stderr, "[TRAIN] Divergence detected!\n");
                break;
            }
        }

        if (eval_due) {
            double ov0 = t_now();
            g_ocl.clFinish(ocl.queue);
            read_weights_to_model(&ocl, &p_emb, &p_rms_final, tlayers, m);
            SilModel* eval_m = qat ? sil_model_quantize(m, SIL_QUANT_T158) : m;
            SilEvalResult er;
            if (eval_model_cpu(eval_m, opts->bpe, opts->corpus_path, &er) == 0) {
                int improved = (er.val_loss < best_val_loss);
                if (improved) {
                    best_val_loss = er.val_loss;
                    no_improve = 0;
                } else {
                    no_improve++;
                }
                double train_elapsed = prior_elapsed + ((t_now() - t_start) - overhead_sec);
                printf("[EVAL-MID] step %4d/%d | ValLoss=%.4f | PPL=%6.2f | Top1=%5.1f%% | Top5=%5.1f%% | BLiMP=%2d/24 | Cloze=%2d/24 | best=%.4f\n",
                       step, opts->steps, er.val_loss, er.ppl, er.top1_pct, er.top5_pct,
                       er.blimp_ok, er.cloze_ok, best_val_loss);
                fflush(stdout);
                append_eval_csv(opts->out_prefix, step, last_loss, &er, lr, train_elapsed);

                if (improved && opts->out_prefix) {
                    char p_fp32[512], p_t158[512];
                    snprintf(p_fp32, sizeof(p_fp32), "%s_best_fp32.sil", opts->out_prefix);
                    snprintf(p_t158, sizeof(p_t158), "%s_best_t158.sil", opts->out_prefix);
                    sil_model_save(m, p_fp32);
                    SilModel* best_t = qat ? eval_m : sil_model_quantize(m, SIL_QUANT_T158);
                    sil_model_save(best_t, p_t158);
                    if (!qat) sil_model_free(best_t);
                    printf("[CKPT] New best model saved -> %s (ValLoss=%.4f)\n", p_t158, best_val_loss);
                    fflush(stdout);
                } else if (no_improve >= 3) {
                    printf("[EVAL-ADVISORY] ValLoss has not improved for %d consecutive evals (diminishing returns / overfitting signal).\n", no_improve);
                    fflush(stdout);
                }
            }
            if (eval_m != m) sil_model_free(eval_m);
            overhead_sec += (t_now() - ov0);
        }

        if (ckpt_due) {
            double ov0 = t_now();
            double total_elapsed = prior_elapsed + ((t_now() - t_start) - overhead_sec);
            save_checkpoint(opts->out_prefix, &ocl, &fcfg, step, opts->steps, qat, opts->lr_sched, rng,
                            best_val_loss, total_elapsed, &p_emb, &p_rms_final, tlayers, ckpt_stage, 0);
            overhead_sec += (t_now() - ov0);
        }
    }

    /* Read final trained weights back to SilModel */
    read_weights_to_model(&ocl, &p_emb, &p_rms_final, tlayers, m);

    /* Cleanup */
    free(ckpt_stage); free(h_in); free(h_tgt); free(h_losses);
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
