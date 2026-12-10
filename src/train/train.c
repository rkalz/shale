#include "train/train.h"
#include "eval/eval.h"
#include "core/platform.h"
#if SIL_HAVE_OPENCL
#include "backends/opencl/ocl_dyn.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double t_now(void) { return sil_now_sec(); }

typedef struct {
    cl_mem w, q, dw, m, v;
    int rows, cols;
    size_t elems;
} TrainParam;

typedef struct {
    TrainParam rms_att, rms_ffn;
    TrainParam rms_sub_att, rms_sub_ffn;
    TrainParam wq, wk, wv, wo, w1, w3, w2;
    /* Forward saved activations */
    cl_mem x_mid, xb_att, xb_ffn, inv_att, inv_ffn, inv_q, inv_k;
    cl_mem att_sub, inv_sub_att, ffn_sub, inv_sub_ffn;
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
    cl_kernel k_attn_fwd, k_attn_fwd_s256, k_attn_bwd_dq, k_attn_bwd_dq_s256, k_attn_bwd_dkv;
    cl_kernel k_swiglu_fwd, k_swiglu_fwd_f4, k_swiglu_bwd, k_swiglu_bwd_f4;
    cl_kernel k_ce_fwd_bwd;
    cl_kernel k_qknorm_fwd, k_qknorm_bwd, k_vres_fwd, k_vres_bwd, k_vec_add;
    cl_kernel k_pack_f16, k_unpack_f16, k_vec_add_f16, k_scale_rows_by_seq;
    cl_kernel k_grad_norm, k_grad_scale, k_adamw, k_adamw_f4, k_zero;
    cl_kernel k_muon_prep, k_muon_frob_inv, k_muon_scale, k_muon_axpby, k_muon_apply;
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

#define MAX_PROF_EVS 16384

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
    PROF_ATTN_FWD = 3,
    PROF_ATTN_DQ  = 4,
    PROF_ATTN_DKV = 5,
    PROF_ELEM     = 6,
    PROF_CE       = 7,
    PROF_QAT      = 8,
    PROF_OPT      = 9,
    PROF_BUCKETS  = 10
};

static cl_int enqueue_k(TrainOcl* ocl, cl_kernel k, cl_uint dim, const size_t* gws, const size_t* lws,
                        SilProfCtx* prof, int bkt) {
    cl_event* evp = NULL;
    if (prof && prof->active && prof->count < MAX_PROF_EVS) {
        prof->bkt[prof->count] = bkt;
        evp = &prof->evs[prof->count++];
    }
    cl_int err_k = g_ocl.clEnqueueNDRangeKernel(ocl->queue, k, dim, NULL, gws, lws, 0, NULL, evp);
    if (err_k != CL_SUCCESS) {
        static int warned = 0;
        if (warned < 10) {
            fprintf(stderr, "[OCL] clEnqueueNDRangeKernel err=%d (dim=%u gws=%zu,%zu lws=%zu,%zu)\n",
                    err_k, dim, gws[0], dim > 1 ? gws[1] : 0, lws[0], dim > 1 ? lws[1] : 0);
            warned++;
        }
    }
    return err_k;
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
        "Attn_Fwd",
        "Attn_Bwd_dQ",
        "Attn_Bwd_dKV",
        "Norm+RoPE+GLU+Emb",
        "CrossEntropy",
        "QAT_STE_Quant",
        "GradNorm+AdamW"
    };
    double sgemm_ms = bkt_ms[0] + bkt_ms[1] + bkt_ms[2];
    double attn_ms  = bkt_ms[3] + bkt_ms[4] + bkt_ms[5];
    printf("[PROFILE] Step %d GPU Kernel Breakdown (B=%d, S=%d, d=%d, L=%d | kernel_sum=%.2f ms, %.1f%% SGEMM, %.1f%% Attn):\n",
           step, B, S, d, L, total_ms,
           total_ms > 0.0 ? (100.0 * sgemm_ms / total_ms) : 0.0,
           total_ms > 0.0 ? (100.0 * attn_ms  / total_ms) : 0.0);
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

static void run_sgemm(TrainOcl* ocl, int op, cl_mem A, cl_mem B, cl_mem D, cl_mem C,
                      int M, int N, int K, float beta, SilProfCtx* prof, int bkt) {
    int use128 = (M >= 128 && N >= 128);
    cl_kernel k = use128
        ? ((op == SGEMM_NN) ? ocl->k_sgemm128_nn : ((op == SGEMM_NT) ? ocl->k_sgemm128_nt : ocl->k_sgemm128_tn))
        : ((op == SGEMM_NN) ? ocl->k_sgemm_nn    : ((op == SGEMM_NT) ? ocl->k_sgemm_nt    : ocl->k_sgemm_tn));
    g_ocl.clSetKernelArg(k, 0, sizeof(cl_mem), &A);
    g_ocl.clSetKernelArg(k, 1, sizeof(cl_mem), &B);
    g_ocl.clSetKernelArg(k, 2, sizeof(cl_mem), &D);
    g_ocl.clSetKernelArg(k, 3, sizeof(cl_mem), &C);
    g_ocl.clSetKernelArg(k, 4, sizeof(int), &M);
    g_ocl.clSetKernelArg(k, 5, sizeof(int), &N);
    g_ocl.clSetKernelArg(k, 6, sizeof(int), &K);
    g_ocl.clSetKernelArg(k, 7, sizeof(float), &beta);
    size_t lws[2] = { 16, 16 };
    size_t gws[2] = {
        use128 ? (((size_t)(N + 127) / 128) * 16) : (((size_t)(N + 63) / 64) * 16),
        ((size_t)(M + 127) / 128) * 16
    };
    enqueue_k(ocl, k, 2, gws, lws, prof, bkt);
}

static int init_train_ocl_dev(TrainOcl* ocl, SilOclTarget target, const char* kernel_dir,
                              int enable_profiling, int verbose_build) {
    memset(ocl, 0, sizeof(*ocl));
    char dname[256] = {0};
    if (ocl_find_device(target, &ocl->plat, &ocl->dev, dname, sizeof(dname)) != 0) {
        fprintf(stderr, "[TRAIN] %s not found!\n",
                target == SIL_DEV_INTEL_GPU ? "Intel HD 4000" : "NVIDIA GT 740M");
        return -1;
    }
    cl_int err = 0;
    ocl->ctx = g_ocl.clCreateContext(NULL, 1, &ocl->dev, NULL, NULL, &err);
    ocl->queue = g_ocl.clCreateCommandQueue(ocl->ctx, ocl->dev, enable_profiling ? CL_QUEUE_PROFILING_ENABLE : 0, &err);
    char kpath[512];
    snprintf(kpath, sizeof(kpath), "%s/gk208_train.cl", kernel_dir);
    const char* bopts = (target == SIL_DEV_INTEL_GPU)
        ? "-cl-fast-relaxed-math -cl-mad-enable -cl-no-signed-zeros -DSIL_PORTABLE_CL"
        : (verbose_build
            ? "-cl-fast-relaxed-math -cl-mad-enable -cl-no-signed-zeros -cl-nv-opt-level=3 -cl-nv-verbose"
            : "-cl-fast-relaxed-math -cl-mad-enable -cl-no-signed-zeros -cl-nv-opt-level=3");
    ocl->prog = ocl_build_program_from_file(ocl->ctx, ocl->dev, kpath, bopts, NULL);
    if (!ocl->prog) return -1;

    if (verbose_build && target == SIL_DEV_NVIDIA_GPU) {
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
                if (!strstr(p, "is deprecated since PTX ISA")) {
                    printf("  %s\n", p);
                }
                p = nl ? (nl + 1) : NULL;
            }
            fflush(stdout);
            free(log);
        }
    }

    ocl->k_sgemm_nn     = g_ocl.clCreateKernel(ocl->prog, "sgemm_nn", &err);
    ocl->k_sgemm_nt     = g_ocl.clCreateKernel(ocl->prog, "sgemm_nt", &err);
    ocl->k_sgemm_tn     = g_ocl.clCreateKernel(ocl->prog, "sgemm_tn", &err);
    ocl->k_sgemm128_nn  = g_ocl.clCreateKernel(ocl->prog, "sgemm128_nn", &err);
    ocl->k_sgemm128_nt  = g_ocl.clCreateKernel(ocl->prog, "sgemm128_nt", &err);
    ocl->k_sgemm128_tn  = g_ocl.clCreateKernel(ocl->prog, "sgemm128_tn", &err);
    ocl->k_emb_fwd      = g_ocl.clCreateKernel(ocl->prog, "embed_fwd", &err);
    ocl->k_emb_bwd      = g_ocl.clCreateKernel(ocl->prog, "embed_bwd", &err);
    ocl->k_rms_fwd      = g_ocl.clCreateKernel(ocl->prog, "rmsnorm_fwd", &err);
    ocl->k_rms_bwd_dx   = g_ocl.clCreateKernel(ocl->prog, "rmsnorm_bwd_dx", &err);
    ocl->k_rms_bwd_dw   = g_ocl.clCreateKernel(ocl->prog, "rmsnorm_bwd_dw", &err);
    ocl->k_rope         = g_ocl.clCreateKernel(ocl->prog, "rope_fwd_bwd", &err);
    ocl->k_attn_fwd       = g_ocl.clCreateKernel(ocl->prog, "attn_fwd", &err);
    ocl->k_attn_fwd_s256  = g_ocl.clCreateKernel(ocl->prog, "attn_fwd_s256", &err);
    ocl->k_attn_bwd_dq    = g_ocl.clCreateKernel(ocl->prog, "attn_bwd_dq", &err);
    ocl->k_attn_bwd_dq_s256 = g_ocl.clCreateKernel(ocl->prog, "attn_bwd_dq_s256", &err);
    ocl->k_attn_bwd_dkv   = g_ocl.clCreateKernel(ocl->prog, "attn_bwd_dkv", &err);
    ocl->k_swiglu_fwd    = g_ocl.clCreateKernel(ocl->prog, "swiglu_fwd", &err);
    ocl->k_swiglu_fwd_f4 = g_ocl.clCreateKernel(ocl->prog, "swiglu_fwd_f4", &err);
    ocl->k_swiglu_bwd    = g_ocl.clCreateKernel(ocl->prog, "swiglu_bwd", &err);
    ocl->k_swiglu_bwd_f4 = g_ocl.clCreateKernel(ocl->prog, "swiglu_bwd_f4", &err);
    ocl->k_ce_fwd_bwd   = g_ocl.clCreateKernel(ocl->prog, "cross_entropy_fwd_bwd", &err);
    ocl->k_vec_add      = g_ocl.clCreateKernel(ocl->prog, "vec_add", &err);
    ocl->k_pack_f16     = g_ocl.clCreateKernel(ocl->prog, "pack_f32_to_f16", &err);
    ocl->k_unpack_f16   = g_ocl.clCreateKernel(ocl->prog, "unpack_f16_to_f32", &err);
    ocl->k_vec_add_f16  = g_ocl.clCreateKernel(ocl->prog, "vec_add_f16", &err);
    ocl->k_scale_rows_by_seq = g_ocl.clCreateKernel(ocl->prog, "scale_rows_by_seq", &err);
    ocl->k_zero         = g_ocl.clCreateKernel(ocl->prog, "zero_buf", &err);
    if (target == SIL_DEV_NVIDIA_GPU) {
        ocl->k_ste_t158     = g_ocl.clCreateKernel(ocl->prog, "quantize_ste_t158", &err);
        ocl->k_qknorm_fwd   = g_ocl.clCreateKernel(ocl->prog, "qknorm_fwd", &err);
        ocl->k_qknorm_bwd   = g_ocl.clCreateKernel(ocl->prog, "qknorm_bwd", &err);
        ocl->k_vres_fwd     = g_ocl.clCreateKernel(ocl->prog, "vres_mix_fwd", &err);
        ocl->k_vres_bwd     = g_ocl.clCreateKernel(ocl->prog, "vres_mix_bwd", &err);
        ocl->k_grad_norm    = g_ocl.clCreateKernel(ocl->prog, "grad_sq_norm", &err);
        ocl->k_grad_scale   = g_ocl.clCreateKernel(ocl->prog, "compute_grad_scale", &err);
        ocl->k_adamw        = g_ocl.clCreateKernel(ocl->prog, "adamw_step", &err);
        ocl->k_adamw_f4     = g_ocl.clCreateKernel(ocl->prog, "adamw_step_f4", &err);
        ocl->k_muon_prep     = g_ocl.clCreateKernel(ocl->prog, "muon_nesterov_prep", &err);
        ocl->k_muon_frob_inv = g_ocl.clCreateKernel(ocl->prog, "muon_frob_inv", &err);
        ocl->k_muon_scale    = g_ocl.clCreateKernel(ocl->prog, "muon_scale_buf", &err);
        ocl->k_muon_axpby    = g_ocl.clCreateKernel(ocl->prog, "muon_axpby", &err);
        ocl->k_muon_apply    = g_ocl.clCreateKernel(ocl->prog, "muon_apply_update", &err);
    }
    if (err != CL_SUCCESS) fprintf(stderr, "[TRAIN] clCreateKernel err=%d\n", err);
    if (verbose_build) {
        const char* wg_tag = (target == SIL_DEV_INTEL_GPU) ? "HD4000-WG" : "TRAIN-WG";
        cl_kernel ks[9] = { ocl->k_sgemm_nn, ocl->k_sgemm_nt, ocl->k_sgemm_tn,
                           ocl->k_sgemm128_nn, ocl->k_sgemm128_nt, ocl->k_sgemm128_tn,
                           ocl->k_attn_fwd, ocl->k_attn_bwd_dq, ocl->k_attn_bwd_dkv };
        const char* kn[9] = { "sgemm_nn", "sgemm_nt", "sgemm_tn", "sgemm128_nn", "sgemm128_nt", "sgemm128_tn",
                              "attn_fwd", "attn_bwd_dq", "attn_bwd_dkv" };
        for (int i = 0; i < 9; i++) {
            size_t max_wg = 0;
            cl_ulong priv_b = 0, loc_b = 0;
            g_ocl.clGetKernelWorkGroupInfo(ks[i], ocl->dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(size_t), &max_wg, NULL);
            g_ocl.clGetKernelWorkGroupInfo(ks[i], ocl->dev, 0x11B4 /* CL_KERNEL_PRIVATE_MEM_SIZE */, sizeof(cl_ulong), &priv_b, NULL);
            g_ocl.clGetKernelWorkGroupInfo(ks[i], ocl->dev, 0x11B2 /* CL_KERNEL_LOCAL_MEM_SIZE */, sizeof(cl_ulong), &loc_b, NULL);
            printf("[%s] %-12s max_lws=%zu priv_spill=%llu B local=%llu B\n",
                   wg_tag, kn[i], max_wg, (unsigned long long)priv_b, (unsigned long long)loc_b);
        }
        fflush(stdout);
    }
    return 0;
}

static int init_train_ocl(TrainOcl* ocl, const char* kernel_dir, int enable_profiling, int verbose_build) {
    return init_train_ocl_dev(ocl, SIL_DEV_NVIDIA_GPU, kernel_dir, enable_profiling, verbose_build);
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
    if (ocl->k_attn_fwd_s256) g_ocl.clReleaseKernel(ocl->k_attn_fwd_s256);
    if (ocl->k_attn_bwd_dq) g_ocl.clReleaseKernel(ocl->k_attn_bwd_dq);
    if (ocl->k_attn_bwd_dq_s256) g_ocl.clReleaseKernel(ocl->k_attn_bwd_dq_s256);
    if (ocl->k_attn_bwd_dkv) g_ocl.clReleaseKernel(ocl->k_attn_bwd_dkv);
    if (ocl->k_swiglu_fwd) g_ocl.clReleaseKernel(ocl->k_swiglu_fwd);
    if (ocl->k_swiglu_fwd_f4) g_ocl.clReleaseKernel(ocl->k_swiglu_fwd_f4);
    if (ocl->k_swiglu_bwd) g_ocl.clReleaseKernel(ocl->k_swiglu_bwd);
    if (ocl->k_swiglu_bwd_f4) g_ocl.clReleaseKernel(ocl->k_swiglu_bwd_f4);
    if (ocl->k_ce_fwd_bwd) g_ocl.clReleaseKernel(ocl->k_ce_fwd_bwd);
    if (ocl->k_qknorm_fwd) g_ocl.clReleaseKernel(ocl->k_qknorm_fwd);
    if (ocl->k_qknorm_bwd) g_ocl.clReleaseKernel(ocl->k_qknorm_bwd);
    if (ocl->k_vres_fwd) g_ocl.clReleaseKernel(ocl->k_vres_fwd);
    if (ocl->k_vres_bwd) g_ocl.clReleaseKernel(ocl->k_vres_bwd);
    if (ocl->k_vec_add) g_ocl.clReleaseKernel(ocl->k_vec_add);
    if (ocl->k_pack_f16) g_ocl.clReleaseKernel(ocl->k_pack_f16);
    if (ocl->k_unpack_f16) g_ocl.clReleaseKernel(ocl->k_unpack_f16);
    if (ocl->k_vec_add_f16) g_ocl.clReleaseKernel(ocl->k_vec_add_f16);
    if (ocl->k_scale_rows_by_seq) g_ocl.clReleaseKernel(ocl->k_scale_rows_by_seq);
    if (ocl->k_grad_norm) g_ocl.clReleaseKernel(ocl->k_grad_norm);
    if (ocl->k_grad_scale) g_ocl.clReleaseKernel(ocl->k_grad_scale);
    if (ocl->k_adamw) g_ocl.clReleaseKernel(ocl->k_adamw);
    if (ocl->k_adamw_f4) g_ocl.clReleaseKernel(ocl->k_adamw_f4);
    if (ocl->k_zero) g_ocl.clReleaseKernel(ocl->k_zero);
    if (ocl->k_muon_prep) g_ocl.clReleaseKernel(ocl->k_muon_prep);
    if (ocl->k_muon_frob_inv) g_ocl.clReleaseKernel(ocl->k_muon_frob_inv);
    if (ocl->k_muon_scale) g_ocl.clReleaseKernel(ocl->k_muon_scale);
    if (ocl->k_muon_axpby) g_ocl.clReleaseKernel(ocl->k_muon_axpby);
    if (ocl->k_muon_apply) g_ocl.clReleaseKernel(ocl->k_muon_apply);
    if (ocl->prog) g_ocl.clReleaseProgram(ocl->prog);
    if (ocl->queue) g_ocl.clReleaseCommandQueue(ocl->queue);
    if (ocl->ctx) g_ocl.clReleaseContext(ocl->ctx);
}

static int bench_sgemm_shape(TrainOcl* ocl, const char* tag, int op, const char* name, int M, int N, int K, int reps, float test_beta) {
    float* hA = (float*)malloc((size_t)M * K * sizeof(float));
    float* hB = (float*)malloc((size_t)K * N * sizeof(float));
    float* hD = (float*)malloc((size_t)M * N * sizeof(float));
    float* hC = (float*)malloc((size_t)M * N * sizeof(float));
    for (int i = 0; i < M * K; i++) hA[i] = ((i % 17) - 8) * 0.04f;
    for (int i = 0; i < K * N; i++) hB[i] = ((i % 13) - 6) * 0.04f;
    for (int i = 0; i < M * N; i++) hD[i] = ((i % 11) - 5) * 0.1f;

    cl_mem dA = buf_create_f32(ocl->ctx, (size_t)M * K, hA);
    cl_mem dB = buf_create_f32(ocl->ctx, (size_t)K * N, hB);
    cl_mem dD = buf_create_f32(ocl->ctx, (size_t)M * N, hD);
    cl_mem dC = buf_create_f32(ocl->ctx, (size_t)M * N, NULL);

    run_sgemm(ocl, op, dA, dB, dD, dC, M, N, K, test_beta, NULL, 0);
    cl_int f1 = g_ocl.clFinish(ocl->queue);
    cl_int r1 = g_ocl.clEnqueueReadBuffer(ocl->queue, dC, CL_TRUE, 0, (size_t)M * N * sizeof(float), hC, 0, NULL, NULL);
    if (f1 != CL_SUCCESS || r1 != CL_SUCCESS) {
        fprintf(stderr, "[TRAIN-CHECK] %s finish/read err: f=%d r=%d\n", name, f1, r1);
    }

    float max_err = 0.0f;
    for (int r = 0; r < M; r++) {
        if (r >= 8 && r < M - 8) continue;
        for (int c = 0; c < N; c++) {
            if (c >= 8 && c < N - 8) continue;
            float ref = (test_beta != 0.0f) ? (test_beta * hD[r * N + c]) : 0.0f;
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
    for (int r = 0; r < reps; r++) run_sgemm(ocl, op, dA, dB, dD, dC, M, N, K, test_beta, NULL, 0);
    g_ocl.clFinish(ocl->queue);
    double dt = t_now() - t0;
    double gflops = (2.0 * M * N * K * reps) / (dt * 1e9);
    printf("[%s] %-24s (%4dx%4dx%4d, b=%.1f): %6.1f GFLOP/s | max_err=%.6f\n",
           tag, name, M, N, K, test_beta, gflops, max_err);

    g_ocl.clReleaseMemObject(dA);
    g_ocl.clReleaseMemObject(dB);
    g_ocl.clReleaseMemObject(dD);
    g_ocl.clReleaseMemObject(dC);
    free(hA); free(hB); free(hD); free(hC);
    return (max_err <= 1e-4f) ? 0 : -1;
}

static int verify_attn_case(TrainOcl* ocl, const char* tag, int B, int S, int n_heads, int n_kv_heads, int head_dim) {
    const int kv_mul = n_heads / n_kv_heads;
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const size_t q_elems = (size_t)B * S * q_dim;
    const size_t kv_elems = (size_t)B * S * kv_dim;
    const size_t p_elems = (size_t)B * n_heads * S * S;

    float* hQ  = (float*)malloc(q_elems * sizeof(float));
    float* hK  = (float*)malloc(kv_elems * sizeof(float));
    float* hV  = (float*)malloc(kv_elems * sizeof(float));
    float* hdO = (float*)malloc(q_elems * sizeof(float));
    float* hO  = (float*)malloc(q_elems * sizeof(float));
    float* hdQ = (float*)malloc(q_elems * sizeof(float));
    float* hdK = (float*)malloc(kv_elems * sizeof(float));
    float* hdV = (float*)malloc(kv_elems * sizeof(float));
    float* rO  = (float*)calloc(q_elems, sizeof(float));
    float* rdQ = (float*)calloc(q_elems, sizeof(float));
    float* rdK = (float*)calloc(kv_elems, sizeof(float));
    float* rdV = (float*)calloc(kv_elems, sizeof(float));
    float* poison = (float*)malloc(p_elems * sizeof(float));
    int32_t* h_doc = (int32_t*)malloc((size_t)B * S * sizeof(int32_t));
    float* probs = (float*)calloc((size_t)S, sizeof(float));
    float* dps   = (float*)calloc((size_t)S, sizeof(float));

    for (size_t i = 0; i < q_elems; i++)  { hQ[i] = ((int)(i % 23) - 11) * 0.05f; hdO[i] = ((int)((i * 3) % 19) - 9) * 0.04f; }
    for (size_t i = 0; i < kv_elems; i++) { hK[i] = ((int)(i % 17) - 8) * 0.05f;  hV[i]  = ((int)((i * 5) % 21) - 10) * 0.04f; }
    for (size_t i = 0; i < p_elems; i++)  poison[i] = 999.0f;

    for (int b = 0; b < B; b++) {
        for (int s = 0; s < S; s++) {
            if (b == 0) h_doc[b * S + s] = (s < S / 4) ? 0 : ((s < (2 * S) / 3) ? 1 : 2);
            else        h_doc[b * S + s] = (s < S / 2) ? 0 : 1;
        }
    }

    cl_mem dQ  = buf_create_f32(ocl->ctx, q_elems, hQ);
    cl_mem dK  = buf_create_f32(ocl->ctx, kv_elems, hK);
    cl_mem dV  = buf_create_f32(ocl->ctx, kv_elems, hV);
    cl_mem ddO = buf_create_f32(ocl->ctx, q_elems, hdO);
    cl_mem dO  = buf_create_f32(ocl->ctx, q_elems, NULL);
    cl_mem dP  = buf_create_f32(ocl->ctx, p_elems, poison);
    cl_mem ddS = buf_create_f32(ocl->ctx, p_elems, poison);
    cl_mem ddQ = buf_create_f32(ocl->ctx, q_elems, NULL);
    cl_mem ddK = buf_create_f32(ocl->ctx, kv_elems, NULL);
    cl_mem ddV = buf_create_f32(ocl->ctx, kv_elems, NULL);
    cl_mem d_doc = g_ocl.clCreateBuffer(ocl->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)B * S * sizeof(int32_t), h_doc, NULL);

    cl_kernel k_af = (head_dim <= 32 && S <= 128) ? ocl->k_attn_fwd : ocl->k_attn_fwd_s256;
    cl_kernel k_dq = (head_dim <= 32 && S <= 128) ? ocl->k_attn_bwd_dq : ocl->k_attn_bwd_dq_s256;

    int a = 0;
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &dQ);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &dK);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &dV);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &dO);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &dP);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(cl_mem), &d_doc);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(int), &B);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(int), &S);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(int), &n_heads);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(int), &n_kv_heads);
    g_ocl.clSetKernelArg(k_af, a++, sizeof(int), &head_dim);
    size_t l256 = 256, g_q = (size_t)B * n_heads * (((size_t)S + 15u) / 16u) * 256u;
    g_ocl.clEnqueueNDRangeKernel(ocl->queue, k_af, 1, NULL, &g_q, &l256, 0, NULL, NULL);

    a = 0;
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &ddO);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &dK);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &dV);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &dP);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &ddS);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &ddQ);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(cl_mem), &d_doc);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(int), &B);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(int), &S);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(int), &n_heads);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(int), &n_kv_heads);
    g_ocl.clSetKernelArg(k_dq, a++, sizeof(int), &head_dim);
    g_ocl.clEnqueueNDRangeKernel(ocl->queue, k_dq, 1, NULL, &g_q, &l256, 0, NULL, NULL);

    a = 0;
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &ddO);
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &dQ);
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &dP);
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &ddS);
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &ddK);
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(cl_mem), &ddV);
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(int), &B);
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(int), &S);
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(int), &n_heads);
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(int), &n_kv_heads);
    g_ocl.clSetKernelArg(ocl->k_attn_bwd_dkv, a++, sizeof(int), &head_dim);
    size_t l128 = 128, g_kv = (size_t)B * n_kv_heads * (((size_t)S + 15u) / 16u) * 128u;
    g_ocl.clEnqueueNDRangeKernel(ocl->queue, ocl->k_attn_bwd_dkv, 1, NULL, &g_kv, &l128, 0, NULL, NULL);

    g_ocl.clFinish(ocl->queue);
    g_ocl.clEnqueueReadBuffer(ocl->queue, dO,  CL_TRUE, 0, q_elems  * sizeof(float), hO,  0, NULL, NULL);
    g_ocl.clEnqueueReadBuffer(ocl->queue, ddQ, CL_TRUE, 0, q_elems  * sizeof(float), hdQ, 0, NULL, NULL);
    g_ocl.clEnqueueReadBuffer(ocl->queue, ddK, CL_TRUE, 0, kv_elems * sizeof(float), hdK, 0, NULL, NULL);
    g_ocl.clEnqueueReadBuffer(ocl->queue, ddV, CL_TRUE, 0, kv_elems * sizeof(float), hdV, 0, NULL, NULL);

    /* CPU exact reference (causal + doc_ids masking) */
    float inv_sqrt = 1.0f / sqrtf((float)head_dim);
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < n_heads; h++) {
            int kvh = h / kv_mul;
            for (int q = 0; q < S; q++) {
                int my_doc = h_doc[b * S + q];
                const float* qh = hQ + (b * S + q) * q_dim + h * head_dim;
                const float* doh = hdO + (b * S + q) * q_dim + h * head_dim;
                float mx = -1e30f;
                for (int t = 0; t <= q; t++) {
                    if (h_doc[b * S + t] != my_doc) { probs[t] = -1e30f; continue; }
                    const float* kh = hK + (b * S + t) * kv_dim + kvh * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; d++) dot += qh[d] * kh[d];
                    probs[t] = dot * inv_sqrt;
                    if (probs[t] > mx) mx = probs[t];
                }
                float se = 0.0f;
                for (int t = 0; t <= q; t++) {
                    probs[t] = (h_doc[b * S + t] == my_doc) ? expf(probs[t] - mx) : 0.0f;
                    se += probs[t];
                }
                for (int t = 0; t <= q; t++) probs[t] /= se;
                float* oh = rO + (b * S + q) * q_dim + h * head_dim;
                float D = 0.0f;
                for (int t = 0; t <= q; t++) {
                    if (h_doc[b * S + t] != my_doc) { dps[t] = 0.0f; continue; }
                    const float* vh = hV + (b * S + t) * kv_dim + kvh * head_dim;
                    float dp = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        oh[d] += probs[t] * vh[d];
                        dp += doh[d] * vh[d];
                    }
                    dps[t] = dp;
                    D += probs[t] * dp;
                }
                float* dqh = rdQ + (b * S + q) * q_dim + h * head_dim;
                for (int t = 0; t <= q; t++) {
                    if (h_doc[b * S + t] != my_doc) continue;
                    float ds = probs[t] * (dps[t] - D) * inv_sqrt;
                    const float* kh = hK + (b * S + t) * kv_dim + kvh * head_dim;
                    float* dkh = rdK + (b * S + t) * kv_dim + kvh * head_dim;
                    float* dvh = rdV + (b * S + t) * kv_dim + kvh * head_dim;
                    for (int d = 0; d < head_dim; d++) {
                        dqh[d] += ds * kh[d];
                        dkh[d] += ds * qh[d];
                        dvh[d] += probs[t] * doh[d];
                    }
                }
            }
        }
    }

    float eO = 0, edQ = 0, edK = 0, edV = 0;
    for (size_t i = 0; i < q_elems; i++)  {
        float a0 = fabsf(hO[i] - rO[i]);   if (a0 > eO) eO = a0;
        float a1 = fabsf(hdQ[i] - rdQ[i]); if (a1 > edQ) edQ = a1;
    }
    for (size_t i = 0; i < kv_elems; i++) {
        float a2 = fabsf(hdK[i] - rdK[i]); if (a2 > edK) edK = a2;
        float a3 = fabsf(hdV[i] - rdV[i]); if (a3 > edV) edV = a3;
    }
    printf("[%s] Attention+DocMask (B=%d,S=%d,H=%d/%d,D=%d): max_err O=%.6f dQ=%.6f dK=%.6f dV=%.6f\n",
           tag, B, S, n_heads, n_kv_heads, head_dim, eO, edQ, edK, edV);

    g_ocl.clReleaseMemObject(d_doc);
    g_ocl.clReleaseMemObject(dQ); g_ocl.clReleaseMemObject(dK); g_ocl.clReleaseMemObject(dV);
    g_ocl.clReleaseMemObject(ddO); g_ocl.clReleaseMemObject(dO); g_ocl.clReleaseMemObject(dP);
    g_ocl.clReleaseMemObject(ddS); g_ocl.clReleaseMemObject(ddQ); g_ocl.clReleaseMemObject(ddK); g_ocl.clReleaseMemObject(ddV);
    free(hQ); free(hK); free(hV); free(hdO); free(hO); free(hdQ); free(hdK); free(hdV);
    free(rO); free(rdQ); free(rdK); free(rdV); free(poison); free(h_doc); free(probs); free(dps);
    return (eO <= 1e-4f && edQ <= 1e-4f && edK <= 1e-4f && edV <= 1e-4f) ? 0 : -1;
}

static int verify_attn_kernels(TrainOcl* ocl, const char* tag) {
    if (verify_attn_case(ocl, tag, 2, 48, 6, 2, 32) != 0) return -1;
    if (verify_attn_case(ocl, tag, 1, 160, 4, 2, 32) != 0) return -1;
    return 0;
}

static void enqueue_muon_axpby(TrainOcl* ocl, cl_mem dst, cl_mem a, cl_mem b,
                               float alpha, float beta, int n, SilProfCtx* prof) {
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 0, sizeof(cl_mem), &dst);
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 1, sizeof(cl_mem), &a);
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 2, sizeof(cl_mem), &b);
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 3, sizeof(float), &alpha);
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 4, sizeof(float), &beta);
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 5, sizeof(int), &n);
    size_t lws = 256, gws = ((size_t)(n + 255) / 256) * 256;
    enqueue_k(ocl, ocl->k_muon_axpby, 1, &gws, &lws, prof, PROF_OPT);
}

static void run_muon_ns5(TrainOcl* ocl, cl_mem d_X, int M, int N,
                         cl_mem d_partial, cl_mem d_inv, cl_mem d_X2,
                         cl_mem d_A, cl_mem d_A2, cl_mem d_B, SilProfCtx* prof) {
    int n = M * N;
    int ng = (n >= 65536) ? 8 : ((n >= 16384) ? 4 : 1);
    int out_idx = 0;
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 0, sizeof(cl_mem), &d_X);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 1, sizeof(cl_mem), &d_partial);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 2, sizeof(int), &out_idx);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 3, sizeof(int), &n);
    size_t l_gn = 256, g_gn = (size_t)ng * 256u;
    enqueue_k(ocl, ocl->k_grad_norm, 1, &g_gn, &l_gn, prof, PROF_OPT);

    g_ocl.clSetKernelArg(ocl->k_muon_frob_inv, 0, sizeof(cl_mem), &d_partial);
    g_ocl.clSetKernelArg(ocl->k_muon_frob_inv, 1, sizeof(int), &ng);
    g_ocl.clSetKernelArg(ocl->k_muon_frob_inv, 2, sizeof(cl_mem), &d_inv);
    size_t l_fi = 128;
    enqueue_k(ocl, ocl->k_muon_frob_inv, 1, &l_fi, &l_fi, prof, PROF_OPT);

    g_ocl.clSetKernelArg(ocl->k_muon_scale, 0, sizeof(cl_mem), &d_X);
    g_ocl.clSetKernelArg(ocl->k_muon_scale, 1, sizeof(int), &n);
    g_ocl.clSetKernelArg(ocl->k_muon_scale, 2, sizeof(cl_mem), &d_inv);
    size_t l_256 = 256, g_n = ((size_t)(n + 255) / 256) * 256;
    enqueue_k(ocl, ocl->k_muon_scale, 1, &g_n, &l_256, prof, PROF_OPT);

    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    for (int it = 0; it < 5; it++) {
        if (M <= N) {
            int g2 = M * M;
            run_sgemm(ocl, SGEMM_NT, d_X, d_X, d_A,  d_A,  M, M, N, 0.0f, prof, PROF_OPT);
            run_sgemm(ocl, SGEMM_NN, d_A, d_A, d_A2, d_A2, M, M, M, 0.0f, prof, PROF_OPT);
            enqueue_muon_axpby(ocl, d_B, d_A, d_A2, ns_b, ns_c, g2, prof);
            run_sgemm(ocl, SGEMM_NN, d_B, d_X, d_X2, d_X2, M, N, M, 0.0f, prof, PROF_OPT);
            enqueue_muon_axpby(ocl, d_X, d_X, d_X2, ns_a, 1.0f, n, prof);
        } else {
            int g2 = N * N;
            run_sgemm(ocl, SGEMM_TN, d_X, d_X, d_A,  d_A,  N, N, M, 0.0f, prof, PROF_OPT);
            run_sgemm(ocl, SGEMM_NN, d_A, d_A, d_A2, d_A2, N, N, N, 0.0f, prof, PROF_OPT);
            enqueue_muon_axpby(ocl, d_B, d_A, d_A2, ns_b, ns_c, g2, prof);
            run_sgemm(ocl, SGEMM_NN, d_X, d_B, d_X2, d_X2, M, N, N, 0.0f, prof, PROF_OPT);
            enqueue_muon_axpby(ocl, d_X, d_X, d_X2, ns_a, 1.0f, n, prof);
        }
    }
}

static float verify_one_muon_shape(TrainOcl* ocl, int M, int N) {
    int n = M * N;
    int gdim = (M <= N) ? M : N;
    float* hX = (float*)malloc((size_t)n * sizeof(float));
    float* hOut = (float*)malloc((size_t)n * sizeof(float));
    double* rX = (double*)malloc((size_t)n * sizeof(double));
    double* rX2 = (double*)malloc((size_t)n * sizeof(double));
    double* rA = (double*)malloc((size_t)gdim * gdim * sizeof(double));
    double* rB = (double*)malloc((size_t)gdim * gdim * sizeof(double));

    double ss = 0.0;
    for (int i = 0; i < n; i++) {
        float v = ((i * 13 + 7) % 29 - 14) * 0.05f;
        hX[i] = v;
        rX[i] = (double)v;
        ss += (double)v * (double)v;
    }
    double inv_n = 1.0 / (sqrt(ss) + 1e-7);
    for (int i = 0; i < n; i++) rX[i] *= inv_n;

    cl_mem d_X   = buf_create_f32(ocl->ctx, (size_t)n, hX);
    cl_mem d_X2  = buf_create_f32(ocl->ctx, (size_t)n, NULL);
    cl_mem d_A   = buf_create_f32(ocl->ctx, (size_t)gdim * gdim, NULL);
    cl_mem d_A2  = buf_create_f32(ocl->ctx, (size_t)gdim * gdim, NULL);
    cl_mem d_B   = buf_create_f32(ocl->ctx, (size_t)gdim * gdim, NULL);
    cl_mem d_par = buf_create_f32(ocl->ctx, 16, NULL);
    cl_mem d_inv = buf_create_f32(ocl->ctx, 1, NULL);

    run_muon_ns5(ocl, d_X, M, N, d_par, d_inv, d_X2, d_A, d_A2, d_B, NULL);
    g_ocl.clFinish(ocl->queue);
    g_ocl.clEnqueueReadBuffer(ocl->queue, d_X, CL_TRUE, 0, (size_t)n * sizeof(float), hOut, 0, NULL, NULL);

    const double a = 3.4445, b = -4.7750, c = 2.0315;
    for (int it = 0; it < 5; it++) {
        if (M <= N) {
            for (int r = 0; r < M; r++) {
                for (int co = 0; co < M; co++) {
                    double s = 0.0;
                    for (int k = 0; k < N; k++) s += rX[r * N + k] * rX[co * N + k];
                    rA[r * M + co] = s;
                }
            }
            for (int r = 0; r < M; r++) {
                for (int co = 0; co < M; co++) {
                    double s = 0.0;
                    for (int k = 0; k < M; k++) s += rA[r * M + k] * rA[k * M + co];
                    rB[r * M + co] = b * rA[r * M + co] + c * s;
                }
            }
            for (int r = 0; r < M; r++) {
                for (int co = 0; co < N; co++) {
                    double s = 0.0;
                    for (int k = 0; k < M; k++) s += rB[r * M + k] * rX[k * N + co];
                    rX2[r * N + co] = a * rX[r * N + co] + s;
                }
            }
        } else {
            for (int r = 0; r < N; r++) {
                for (int co = 0; co < N; co++) {
                    double s = 0.0;
                    for (int k = 0; k < M; k++) s += rX[k * N + r] * rX[k * N + co];
                    rA[r * N + co] = s;
                }
            }
            for (int r = 0; r < N; r++) {
                for (int co = 0; co < N; co++) {
                    double s = 0.0;
                    for (int k = 0; k < N; k++) s += rA[r * N + k] * rA[k * N + co];
                    rB[r * N + co] = b * rA[r * N + co] + c * s;
                }
            }
            for (int r = 0; r < M; r++) {
                for (int co = 0; co < N; co++) {
                    double s = 0.0;
                    for (int k = 0; k < N; k++) s += rX[r * N + k] * rB[k * N + co];
                    rX2[r * N + co] = a * rX[r * N + co] + s;
                }
            }
        }
        memcpy(rX, rX2, (size_t)n * sizeof(double));
    }

    float max_err = 0.0f;
    for (int i = 0; i < n; i++) {
        float e = fabsf(hOut[i] - (float)rX[i]);
        if (e > max_err) max_err = e;
    }

    g_ocl.clReleaseMemObject(d_X); g_ocl.clReleaseMemObject(d_X2);
    g_ocl.clReleaseMemObject(d_A); g_ocl.clReleaseMemObject(d_A2); g_ocl.clReleaseMemObject(d_B);
    g_ocl.clReleaseMemObject(d_par); g_ocl.clReleaseMemObject(d_inv);
    free(hX); free(hOut); free(rX); free(rX2); free(rA); free(rB);
    return max_err;
}

static int verify_muon_ns5(TrainOcl* ocl) {
    float ew = verify_one_muon_shape(ocl, 64, 160);
    float et = verify_one_muon_shape(ocl, 160, 64);
    printf("[TRAIN-CHECK] Muon NS5 (64x160 wide, 160x64 tall): max_err_wide=%.6f max_err_tall=%.6f\n", ew, et);
    return (ew <= 1e-4f && et <= 1e-4f) ? 0 : -1;
}

static int verify_arch_ops(TrainOcl* ocl) {
    /* 1. Verify QK-Norm fwd+bwd against CPU double reference */
    const int N_tok = 8, H = 5, D = 32;
    const float eps = 1e-5f;
    int qn = N_tok * H * D;
    float* hX = (float*)malloc((size_t)qn * sizeof(float));
    float* hdY = (float*)malloc((size_t)qn * sizeof(float));
    float* hY = (float*)malloc((size_t)qn * sizeof(float));
    float* hdX = (float*)malloc((size_t)qn * sizeof(float));
    for (int i = 0; i < qn; i++) {
        hX[i]  = ((i * 11 + 3) % 23 - 11) * 0.1f;
        hdY[i] = ((i * 7 + 5) % 19 - 9) * 0.1f;
    }
    cl_mem dX = buf_create_f32(ocl->ctx, (size_t)qn, hX);
    cl_mem dInv = buf_create_f32(ocl->ctx, (size_t)N_tok * H, NULL);
    cl_mem dDX = buf_create_f32(ocl->ctx, (size_t)qn, hdY);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 0, sizeof(cl_mem), &dX);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 1, sizeof(cl_mem), &dInv);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 2, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 3, sizeof(int), &H);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 4, sizeof(int), &D);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 5, sizeof(float), &eps);
    size_t l32 = 32, gqk = (size_t)N_tok * H * 32u;
    enqueue_k(ocl, ocl->k_qknorm_fwd, 1, &gqk, &l32, NULL, 0);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 0, sizeof(cl_mem), &dDX);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 1, sizeof(cl_mem), &dX);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 2, sizeof(cl_mem), &dInv);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 3, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 4, sizeof(int), &H);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 5, sizeof(int), &D);
    enqueue_k(ocl, ocl->k_qknorm_bwd, 1, &gqk, &l32, NULL, 0);
    g_ocl.clFinish(ocl->queue);
    g_ocl.clEnqueueReadBuffer(ocl->queue, dX,  CL_TRUE, 0, (size_t)qn * sizeof(float), hY,  0, NULL, NULL);
    g_ocl.clEnqueueReadBuffer(ocl->queue, dDX, CL_TRUE, 0, (size_t)qn * sizeof(float), hdX, 0, NULL, NULL);

    float eqk = 0.0f;
    for (int wg = 0; wg < N_tok * H; wg++) {
        double ss = 0.0;
        for (int i = 0; i < D; i++) ss += (double)hX[wg * D + i] * (double)hX[wg * D + i];
        double inv = 1.0 / sqrt(ss / D + eps);
        double dot = 0.0;
        for (int i = 0; i < D; i++) {
            double r_y = (double)hX[wg * D + i] * inv;
            float e0 = fabsf(hY[wg * D + i] - (float)r_y);
            if (e0 > eqk) eqk = e0;
            dot += (double)hdY[wg * D + i] * r_y;
        }
        double c = dot / D;
        for (int i = 0; i < D; i++) {
            double r_y = (double)hX[wg * D + i] * inv;
            double r_dx = inv * ((double)hdY[wg * D + i] - r_y * c);
            float e1 = fabsf(hdX[wg * D + i] - (float)r_dx);
            if (e1 > eqk) eqk = e1;
        }
    }
    g_ocl.clReleaseMemObject(dX); g_ocl.clReleaseMemObject(dInv); g_ocl.clReleaseMemObject(dDX);
    free(hX); free(hdY); free(hY); free(hdX);

    /* 2. Verify Value-Residual fwd+bwd */
    const int VRN = 256;
    float hv0[256], hvl[256], hdv[256], hdv0[256];
    for (int i = 0; i < VRN; i++) {
        hv0[i] = (i - 100) * 0.03f; hvl[i] = (i - 50) * 0.02f;
        hdv[i] = (i % 13 - 6) * 0.05f; hdv0[i] = 0.1f;
    }
    cl_mem dv0 = buf_create_f32(ocl->ctx, VRN, hv0), dvl = buf_create_f32(ocl->ctx, VRN, hvl);
    cl_mem ddv = buf_create_f32(ocl->ctx, VRN, hdv), ddv0 = buf_create_f32(ocl->ctx, VRN, hdv0);
    g_ocl.clSetKernelArg(ocl->k_vres_fwd, 0, sizeof(cl_mem), &dvl);
    g_ocl.clSetKernelArg(ocl->k_vres_fwd, 1, sizeof(cl_mem), &dv0);
    g_ocl.clSetKernelArg(ocl->k_vres_fwd, 2, sizeof(int), &VRN);
    size_t l256 = 256, g256 = 256;
    enqueue_k(ocl, ocl->k_vres_fwd, 1, &g256, &l256, NULL, 0);
    g_ocl.clSetKernelArg(ocl->k_vres_bwd, 0, sizeof(cl_mem), &ddv);
    g_ocl.clSetKernelArg(ocl->k_vres_bwd, 1, sizeof(cl_mem), &ddv0);
    g_ocl.clSetKernelArg(ocl->k_vres_bwd, 2, sizeof(int), &VRN);
    enqueue_k(ocl, ocl->k_vres_bwd, 1, &g256, &l256, NULL, 0);
    float out_vl[256], out_dv[256], out_dv0[256];
    g_ocl.clFinish(ocl->queue);
    g_ocl.clEnqueueReadBuffer(ocl->queue, dvl,  CL_TRUE, 0, sizeof(out_vl),  out_vl,  0, NULL, NULL);
    g_ocl.clEnqueueReadBuffer(ocl->queue, ddv,  CL_TRUE, 0, sizeof(out_dv),  out_dv,  0, NULL, NULL);
    g_ocl.clEnqueueReadBuffer(ocl->queue, ddv0, CL_TRUE, 0, sizeof(out_dv0), out_dv0, 0, NULL, NULL);
    float evr = 0.0f;
    for (int i = 0; i < VRN; i++) {
        float e0 = fabsf(out_vl[i]  - 0.5f * (hvl[i] + hv0[i])); if (e0 > evr) evr = e0;
        float e1 = fabsf(out_dv[i]  - 0.5f * hdv[i]);            if (e1 > evr) evr = e1;
        float e2 = fabsf(out_dv0[i] - (hdv0[i] + 0.5f * hdv[i]));if (e2 > evr) evr = e2;
    }
    g_ocl.clReleaseMemObject(dv0); g_ocl.clReleaseMemObject(dvl);
    g_ocl.clReleaseMemObject(ddv); g_ocl.clReleaseMemObject(ddv0);

    /* 3. Verify Softcap CrossEntropy fwd+bwd (softcap=30.0f) */
    const int CV = 64, CN = 8;
    float hLog[8 * 64], outGrad[8 * 64], outLoss[8];
    int32_t hTgt[8] = { 3, 17, 63, 0, 29, 44, 12, 51 };
    for (int i = 0; i < CN * CV; i++) hLog[i] = ((i * 19 + 7) % 31 - 15) * 2.5f;
    cl_mem dLog = buf_create_f32(ocl->ctx, CN * CV, hLog);
    cl_mem dTgt = g_ocl.clCreateBuffer(ocl->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, CN * sizeof(int32_t), hTgt, NULL);
    cl_mem dLos = buf_create_f32(ocl->ctx, CN, NULL);
    float invN = 1.0f / (float)CN, scap = SIL_SOFTCAP_VAL;
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 0, sizeof(cl_mem), &dLog);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 1, sizeof(cl_mem), &dTgt);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 2, sizeof(cl_mem), &dLos);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 3, sizeof(int), &CN);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 4, sizeof(int), &CV);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 5, sizeof(float), &invN);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 6, sizeof(float), &scap);
    size_t gce = (size_t)CN * 256u;
    enqueue_k(ocl, ocl->k_ce_fwd_bwd, 1, &gce, &l256, NULL, 0);
    g_ocl.clFinish(ocl->queue);
    g_ocl.clEnqueueReadBuffer(ocl->queue, dLog, CL_TRUE, 0, sizeof(outGrad), outGrad, 0, NULL, NULL);
    g_ocl.clEnqueueReadBuffer(ocl->queue, dLos, CL_TRUE, 0, sizeof(outLoss), outLoss, 0, NULL, NULL);
    float esc = 0.0f;
    for (int t = 0; t < CN; t++) {
        double mx = -1e30;
        for (int i = 0; i < CV; i++) {
            double sc = 30.0 * tanh((double)hLog[t * CV + i] / 30.0);
            if (sc > mx) mx = sc;
        }
        double se = 0.0;
        for (int i = 0; i < CV; i++) se += exp(30.0 * tanh((double)hLog[t * CV + i] / 30.0) - mx);
        double sc_tgt = 30.0 * tanh((double)hLog[t * CV + hTgt[t]] / 30.0);
        double r_loss = (mx - sc_tgt) + log(se);
        float el = fabsf(outLoss[t] - (float)r_loss);
        if (el > esc) esc = el;
        for (int i = 0; i < CV; i++) {
            double th = tanh((double)hLog[t * CV + i] / 30.0);
            double p = exp(30.0 * th - mx) / se;
            if (i == hTgt[t]) p -= 1.0;
            double g = p * (1.0 / CN) * (1.0 - th * th);
            float eg = fabsf(outGrad[t * CV + i] - (float)g);
            if (eg > esc) esc = eg;
        }
    }
    g_ocl.clReleaseMemObject(dLog); g_ocl.clReleaseMemObject(dTgt); g_ocl.clReleaseMemObject(dLos);
    printf("[TRAIN-CHECK] Arch Ops (QKNorm, VRes, Softcap): max_err qk=%.6f vres=%.6f softcap=%.6f\n", eqk, evr, esc);
    return (eqk <= 1e-4f && evr <= 1e-4f && esc <= 1e-4f) ? 0 : -1;
}

int train_sanity_check(const char* kernel_dir) {
    TrainOcl ocl;
    if (init_train_ocl(&ocl, kernel_dir, 0, 1) != 0) return -1;

    int fail = 0;
    fail |= bench_sgemm_shape(&ocl, "TRAIN-CHECK", SGEMM_NN, "sgemm128_nn (512^3)",     512, 512, 512, 20, 0.0f);
    fail |= bench_sgemm_shape(&ocl, "TRAIN-CHECK", SGEMM_NT, "sgemm128_nt (13M FFN)",  1024, 960, 320, 20, 0.0f);
    fail |= bench_sgemm_shape(&ocl, "TRAIN-CHECK", SGEMM_NT, "sgemm128_nt (D+res b=1)",1024, 320, 960, 20, 1.0f);
    fail |= bench_sgemm_shape(&ocl, "TRAIN-CHECK", SGEMM_TN, "sgemm128_tn (13M dW)",    960, 320,1024, 20, 0.0f);
    fail |= bench_sgemm_shape(&ocl, "TRAIN-CHECK", SGEMM_NT, "sgemm_nt (13M GQA KV)",  1024,  64, 320, 20, 0.0f);
    fail |= verify_attn_kernels(&ocl, "TRAIN-CHECK");
    fail |= verify_muon_ns5(&ocl);
    fail |= verify_arch_ops(&ocl);
    free_train_ocl(&ocl);

    if (fail) {
        fprintf(stderr, "[TRAIN-CHECK] SGEMM/Attention accuracy failed!\n");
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

int train_sanity_check_hd4000(const char* kernel_dir) {
    TrainOcl ocl;
    if (init_train_ocl_dev(&ocl, SIL_DEV_INTEL_GPU, kernel_dir, 0, 1) != 0) return -1;

    int fail = 0;
    fail |= bench_sgemm_shape(&ocl, "HD4000-CHECK", SGEMM_NN, "sgemm128_nn (512^3)",     512, 512, 512, 10, 0.0f);
    fail |= bench_sgemm_shape(&ocl, "HD4000-CHECK", SGEMM_NT, "sgemm128_nt (13M FFN)",  1024, 960, 320, 10, 0.0f);
    fail |= bench_sgemm_shape(&ocl, "HD4000-CHECK", SGEMM_NT, "sgemm128_nt (D+res b=1)",1024, 320, 960, 10, 1.0f);
    fail |= bench_sgemm_shape(&ocl, "HD4000-CHECK", SGEMM_TN, "sgemm128_tn (13M dW)",    960, 320,1024, 10, 0.0f);
    fail |= bench_sgemm_shape(&ocl, "HD4000-CHECK", SGEMM_NT, "sgemm_nt (13M GQA KV)",  1024,  64, 320, 10, 0.0f);
    fail |= verify_attn_kernels(&ocl, "HD4000-CHECK");
    free_train_ocl(&ocl);

    if (fail) {
        fprintf(stderr, "[HD4000-CHECK] Portable OpenCL 1.2 kernel check FAILED!\n");
        return -1;
    }
    printf("[HD4000-CHECK] ALL CHECKS PASSED\n");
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

static void apply_muon(TrainOcl* ocl, TrainParam* p, float lr, float wd,
                       cl_mem d_scale_norm, cl_mem d_partial, cl_mem d_inv,
                       cl_mem d_X, cl_mem d_X2, cl_mem d_A, cl_mem d_A2, cl_mem d_B,
                       SilProfCtx* prof) {
    int n = (int)p->elems;
    float mu = 0.95f;
    g_ocl.clSetKernelArg(ocl->k_muon_prep, 0, sizeof(cl_mem), &p->dw);
    g_ocl.clSetKernelArg(ocl->k_muon_prep, 1, sizeof(cl_mem), &p->m);
    g_ocl.clSetKernelArg(ocl->k_muon_prep, 2, sizeof(cl_mem), &d_X);
    g_ocl.clSetKernelArg(ocl->k_muon_prep, 3, sizeof(int), &n);
    g_ocl.clSetKernelArg(ocl->k_muon_prep, 4, sizeof(float), &mu);
    g_ocl.clSetKernelArg(ocl->k_muon_prep, 5, sizeof(cl_mem), &d_scale_norm);
    size_t lws = 256, gws = ((size_t)(n + 255) / 256) * 256;
    enqueue_k(ocl, ocl->k_muon_prep, 1, &gws, &lws, prof, PROF_OPT);

    run_muon_ns5(ocl, d_X, p->rows, p->cols, d_partial, d_inv, d_X2, d_A, d_A2, d_B, prof);

    int max_dim = (p->rows > p->cols) ? p->rows : p->cols;
    float rms_scale = 0.2f * sqrtf((float)max_dim);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 0, sizeof(cl_mem), &p->w);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 1, sizeof(cl_mem), &d_X);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 2, sizeof(int), &n);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 3, sizeof(float), &lr);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 4, sizeof(float), &wd);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 5, sizeof(float), &rms_scale);
    enqueue_k(ocl, ocl->k_muon_apply, 1, &gws, &lws, prof, PROF_OPT);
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
        if (m->cfg.use_subln) {
            g_ocl.clEnqueueReadBuffer(ocl->queue, TL->rms_sub_att.w, CL_TRUE, 0, TL->rms_sub_att.elems * sizeof(float), SL->rms_sub_att, 0, NULL, NULL);
            g_ocl.clEnqueueReadBuffer(ocl->queue, TL->rms_sub_ffn.w, CL_TRUE, 0, TL->rms_sub_ffn.elems * sizeof(float), SL->rms_sub_ffn, 0, NULL, NULL);
        }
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
        if (cfg->use_subln) {
            err |= ckpt_write_param(f, ocl, &tlayers[l].rms_sub_att, stage);
            err |= ckpt_write_param(f, ocl, &tlayers[l].rms_sub_ffn, stage);
        }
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
    if (err || sil_atomic_replace_file(tmp_path, dst_path) != 0) {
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
        hdr.cfg.d_ff != cfg->d_ff || hdr.cfg.use_subln != cfg->use_subln ||
        hdr.cfg.arch_flags != cfg->arch_flags) {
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
        if (cfg->use_subln) {
            err |= ckpt_read_param(f, ocl, &tlayers[l].rms_sub_att, stage);
            err |= ckpt_read_param(f, ocl, &tlayers[l].rms_sub_ffn, stage);
        }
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

typedef struct {
    TrainOcl*        ocl;
    const SilConfig* cfg;
    int              B, S, N_tok, qat, subln, use_qknorm, use_vres, grad_ckpt;
    float            softcap;
    TrainParam       p_emb;
    TrainParam       p_rms_final;
    TrainLayer*      tlayers;
    cl_mem*          d_x_act;
    cl_mem           d_xb_final, d_inv_final, d_logits, d_losses;
    cl_mem           d_x_cur, d_xb, d_q, d_k, d_v, d_att_out, d_s_buf;
    cl_mem           d_h1, d_h3, d_h_silu, d_att_sub, d_ffn_sub, d_dv0_acc;
    cl_mem           d_in_toks, d_tgt_toks, d_doc_ids, d_rcos, d_rsin, d_seq_scales;
    float*           h_losses;
    float*           h_seq_scales;
} TrainDevCtx;

static void init_worker_param(TrainOcl* ocl, TrainParam* p, int rows, int cols, const float* init_w, int needs_q) {
    p->rows = rows;
    p->cols = cols;
    p->elems = (size_t)rows * (size_t)cols;
    float* zeros = (float*)calloc(p->elems, sizeof(float));
    p->w  = buf_create_f32(ocl->ctx, p->elems, init_w ? init_w : zeros);
    p->dw = buf_create_f32(ocl->ctx, p->elems, zeros);
    p->m  = NULL;
    p->v  = NULL;
    p->q  = needs_q ? buf_create_f32(ocl->ctx, p->elems, init_w ? init_w : zeros) : NULL;
    free(zeros);
}

static void enqueue_zero(TrainOcl* ocl, cl_mem buf, int n, SilProfCtx* pp) {
    g_ocl.clSetKernelArg(ocl->k_zero, 0, sizeof(cl_mem), &buf);
    g_ocl.clSetKernelArg(ocl->k_zero, 1, sizeof(int), &n);
    size_t lws = 256, gws = ((size_t)(n + 255) / 256) * 256;
    enqueue_k(ocl, ocl->k_zero, 1, &gws, &lws, pp, PROF_ELEM);
}

static void init_dev_ctx(TrainDevCtx* ctx, TrainOcl* ocl, const SilConfig* cfg, const SilModel* m,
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
        init_worker_param(ocl, &ctx->p_emb, V, d, m->token_emb, qat);
        init_worker_param(ocl, &ctx->p_rms_final, 1, d, m->rms_final, 0);
    } else {
        init_param(ocl, &ctx->p_emb, V, d, m->token_emb, qat);
        init_param(ocl, &ctx->p_rms_final, 1, d, m->rms_final, 0);
    }

    ctx->tlayers = (TrainLayer*)calloc((size_t)L, sizeof(TrainLayer));
    ctx->d_x_act = (cl_mem*)calloc((size_t)(L + 1), sizeof(cl_mem));
    for (int l = 0; l <= L; l++) ctx->d_x_act[l] = buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);

    for (int l = 0; l < L; l++) {
        TrainLayer* TL = &ctx->tlayers[l];
        const SilLayer* SL = &m->layers[l];
        int need_acts = (!grad_ckpt || l == 0);
        if (is_worker) {
            init_worker_param(ocl, &TL->rms_att, 1, d, SL->rms_att, 0);
            init_worker_param(ocl, &TL->rms_ffn, 1, d, SL->rms_ffn, 0);
            init_worker_param(ocl, &TL->wq, q_dim, d, SL->wq.f32, 0);
            init_worker_param(ocl, &TL->wk, kv_dim, d, SL->wk.f32, 0);
            init_worker_param(ocl, &TL->wv, kv_dim, d, SL->wv.f32, 0);
            init_worker_param(ocl, &TL->wo, d, q_dim, SL->wo.f32, 0);
            init_worker_param(ocl, &TL->w1, d_ff, d, SL->w1.f32, 0);
            init_worker_param(ocl, &TL->w3, d_ff, d, SL->w3.f32, 0);
            init_worker_param(ocl, &TL->w2, d, d_ff, SL->w2.f32, 0);
        } else {
            init_param(ocl, &TL->rms_att, 1, d, SL->rms_att, 0);
            init_param(ocl, &TL->rms_ffn, 1, d, SL->rms_ffn, 0);
            if (ctx->subln) {
                init_param(ocl, &TL->rms_sub_att, 1, q_dim, SL->rms_sub_att, 0);
                init_param(ocl, &TL->rms_sub_ffn, 1, d_ff,  SL->rms_sub_ffn, 0);
                if (need_acts) {
                    TL->att_sub     = buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL);
                    TL->inv_sub_att = buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
                    TL->ffn_sub     = buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
                    TL->inv_sub_ffn = buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
                }
            }
            init_param(ocl, &TL->wq, q_dim, d, SL->wq.f32, qat);
            init_param(ocl, &TL->wk, kv_dim, d, SL->wk.f32, qat);
            init_param(ocl, &TL->wv, kv_dim, d, SL->wv.f32, qat);
            init_param(ocl, &TL->wo, d, q_dim, SL->wo.f32, qat);
            init_param(ocl, &TL->w1, d_ff, d, SL->w1.f32, qat);
            init_param(ocl, &TL->w3, d_ff, d, SL->w3.f32, qat);
            init_param(ocl, &TL->w2, d, d_ff, SL->w2.f32, qat);
        }
        if (need_acts) {
            TL->x_mid   = buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
            TL->xb_att  = buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
            TL->xb_ffn  = buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
            TL->inv_att = buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
            TL->inv_ffn = buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
            if (ctx->use_qknorm) {
                TL->inv_q = buf_create_f32(ocl->ctx, (size_t)N_tok * cfg->n_heads, NULL);
                TL->inv_k = buf_create_f32(ocl->ctx, (size_t)N_tok * cfg->n_kv_heads, NULL);
            }
            TL->q       = buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL);
            TL->k       = buf_create_f32(ocl->ctx, (size_t)N_tok * kv_dim, NULL);
            TL->v       = buf_create_f32(ocl->ctx, (size_t)N_tok * kv_dim, NULL);
            TL->att_out = buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL);
            TL->p_probs = buf_create_f32(ocl->ctx, (size_t)B * cfg->n_heads * S * S, NULL);
            TL->h1      = buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
            TL->h3      = buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
            TL->h_silu  = buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
        }
    }

    ctx->d_xb_final  = buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
    ctx->d_inv_final = buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
    ctx->d_logits    = buf_create_f32(ocl->ctx, (size_t)N_tok * V, NULL);
    ctx->d_losses    = buf_create_f32(ocl->ctx, (size_t)N_tok, NULL);
    ctx->d_x_cur     = buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
    ctx->d_xb        = buf_create_f32(ocl->ctx, (size_t)N_tok * d, NULL);
    ctx->d_q         = buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL);
    ctx->d_k         = buf_create_f32(ocl->ctx, (size_t)N_tok * kv_dim, NULL);
    ctx->d_v         = buf_create_f32(ocl->ctx, (size_t)N_tok * kv_dim, NULL);
    ctx->d_att_out   = buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL);
    ctx->d_s_buf     = buf_create_f32(ocl->ctx, (size_t)B * cfg->n_heads * S * S, NULL);
    ctx->d_h1        = buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
    ctx->d_h3        = buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
    ctx->d_h_silu    = buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff, NULL);
    ctx->d_att_sub   = ctx->subln    ? buf_create_f32(ocl->ctx, (size_t)N_tok * q_dim, NULL) : NULL;
    ctx->d_ffn_sub   = ctx->subln    ? buf_create_f32(ocl->ctx, (size_t)N_tok * d_ff,  NULL) : NULL;
    ctx->d_dv0_acc   = ctx->use_vres ? buf_create_f32(ocl->ctx, (size_t)N_tok * kv_dim, NULL) : NULL;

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
    ctx->d_rcos = buf_create_f32(ocl->ctx, (size_t)S * half_hd, rcos);
    ctx->d_rsin = buf_create_f32(ocl->ctx, (size_t)S * half_hd, rsin);
    free(rcos); free(rsin);
}

static void free_dev_ctx(TrainDevCtx* ctx) {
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
        free_param(&TL->rms_att); free_param(&TL->rms_ffn);
        if (TL->rms_sub_att.w) free_param(&TL->rms_sub_att);
        if (TL->rms_sub_ffn.w) free_param(&TL->rms_sub_ffn);
        if (TL->att_sub) {
            g_ocl.clReleaseMemObject(TL->att_sub); g_ocl.clReleaseMemObject(TL->inv_sub_att);
            g_ocl.clReleaseMemObject(TL->ffn_sub); g_ocl.clReleaseMemObject(TL->inv_sub_ffn);
        }
        free_param(&TL->wq); free_param(&TL->wk); free_param(&TL->wv); free_param(&TL->wo);
        free_param(&TL->w1); free_param(&TL->w3); free_param(&TL->w2);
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
    free_param(&ctx->p_emb);
    free_param(&ctx->p_rms_final);
}

static void run_layer_fwd(TrainDevCtx* dev, int l, int act_l, int step_qat, int is_worker, SilProfCtx* pp) {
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
    enqueue_k(ocl, ocl->k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);

    run_sgemm(ocl, SGEMM_NT, AT->xb_att, wq, AT->q, AT->q, N_tok, q_dim,  d, 0.0f, pp, PROF_SGEMM_NT);
    run_sgemm(ocl, SGEMM_NT, AT->xb_att, wk, AT->k, AT->k, N_tok, kv_dim, d, 0.0f, pp, PROF_SGEMM_NT);
    run_sgemm(ocl, SGEMM_NT, AT->xb_att, wv, AT->v, AT->v, N_tok, kv_dim, d, 0.0f, pp, PROF_SGEMM_NT);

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
    enqueue_k(ocl, ocl->k_rope, 1, &g_rpq, &l_rp, pp, PROF_ELEM);

    g_ocl.clSetKernelArg(ocl->k_rope, 0, sizeof(cl_mem), &AT->k);
    g_ocl.clSetKernelArg(ocl->k_rope, 5, sizeof(int), &fcfg->n_kv_heads);
    size_t g_rpk = ((size_t)(N_tok * kv_dim / 2 + 127) / 128) * 128;
    enqueue_k(ocl, ocl->k_rope, 1, &g_rpk, &l_rp, pp, PROF_ELEM);

    if (use_qknorm) {
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 0, sizeof(cl_mem), &AT->q);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 1, sizeof(cl_mem), &AT->inv_q);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 2, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 3, sizeof(int), &fcfg->n_heads);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 4, sizeof(int), &fcfg->head_dim);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 5, sizeof(float), &fcfg->rms_eps);
        size_t l32 = 32, g_qk = (size_t)N_tok * fcfg->n_heads * 32u;
        enqueue_k(ocl, ocl->k_qknorm_fwd, 1, &g_qk, &l32, pp, PROF_ELEM);

        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 0, sizeof(cl_mem), &AT->k);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 1, sizeof(cl_mem), &AT->inv_k);
        g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 3, sizeof(int), &fcfg->n_kv_heads);
        size_t g_kk = (size_t)N_tok * fcfg->n_kv_heads * 32u;
        enqueue_k(ocl, ocl->k_qknorm_fwd, 1, &g_kk, &l32, pp, PROF_ELEM);
    }
    if (use_vres && l > 0) {
        int vrn = N_tok * kv_dim;
        g_ocl.clSetKernelArg(ocl->k_vres_fwd, 0, sizeof(cl_mem), &AT->v);
        g_ocl.clSetKernelArg(ocl->k_vres_fwd, 1, sizeof(cl_mem), &dev->tlayers[0].v);
        g_ocl.clSetKernelArg(ocl->k_vres_fwd, 2, sizeof(int), &vrn);
        size_t l256 = 256, g256 = ((size_t)(vrn + 255) / 256) * 256;
        enqueue_k(ocl, ocl->k_vres_fwd, 1, &g256, &l256, pp, PROF_ELEM);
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
    enqueue_k(ocl, k_af, 1, &g_af, &l_af, pp, PROF_ATTN_FWD);

    if (subln) {
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 0, sizeof(cl_mem), &AT->att_out);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 1, sizeof(cl_mem), &TL->rms_sub_att.w);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 2, sizeof(cl_mem), &AT->att_sub);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 3, sizeof(cl_mem), &AT->inv_sub_att);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 5, sizeof(int), &q_dim);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 6, sizeof(float), &fcfg->rms_eps);
        enqueue_k(ocl, ocl->k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);
    }
    run_sgemm(ocl, SGEMM_NT, subln ? AT->att_sub : AT->att_out, wo, dev->d_x_act[l], AT->x_mid, N_tok, d, q_dim, 1.0f, pp, PROF_SGEMM_NT);

    /* RMSNorm FFN */
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 0, sizeof(cl_mem), &AT->x_mid);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 1, sizeof(cl_mem), &TL->rms_ffn.w);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 2, sizeof(cl_mem), &AT->xb_ffn);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 3, sizeof(cl_mem), &AT->inv_ffn);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 4, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 5, sizeof(int), &d);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 6, sizeof(float), &fcfg->rms_eps);
    enqueue_k(ocl, ocl->k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);

    run_sgemm(ocl, SGEMM_NT, AT->xb_ffn, w1, AT->h1, AT->h1, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NT);
    run_sgemm(ocl, SGEMM_NT, AT->xb_ffn, w3, AT->h3, AT->h3, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NT);

    int total_ff = N_tok * d_ff;
    if ((total_ff & 3) == 0) {
        int n4 = total_ff >> 2;
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd_f4, 0, sizeof(cl_mem), &AT->h1);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd_f4, 1, sizeof(cl_mem), &AT->h3);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd_f4, 2, sizeof(cl_mem), &AT->h_silu);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd_f4, 3, sizeof(int), &n4);
        size_t l_sf = 256, g_sf = ((size_t)(n4 + 255) / 256) * 256;
        enqueue_k(ocl, ocl->k_swiglu_fwd_f4, 1, &g_sf, &l_sf, pp, PROF_ELEM);
    } else {
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd, 0, sizeof(cl_mem), &AT->h1);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd, 1, sizeof(cl_mem), &AT->h3);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd, 2, sizeof(cl_mem), &AT->h_silu);
        g_ocl.clSetKernelArg(ocl->k_swiglu_fwd, 3, sizeof(int), &total_ff);
        size_t l_sf = 256, g_sf = ((size_t)(total_ff + 255) / 256) * 256;
        enqueue_k(ocl, ocl->k_swiglu_fwd, 1, &g_sf, &l_sf, pp, PROF_ELEM);
    }

    if (subln) {
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 0, sizeof(cl_mem), &AT->h_silu);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 1, sizeof(cl_mem), &TL->rms_sub_ffn.w);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 2, sizeof(cl_mem), &AT->ffn_sub);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 3, sizeof(cl_mem), &AT->inv_sub_ffn);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 5, sizeof(int), &d_ff);
        g_ocl.clSetKernelArg(ocl->k_rms_fwd, 6, sizeof(float), &fcfg->rms_eps);
        enqueue_k(ocl, ocl->k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);
    }
    run_sgemm(ocl, SGEMM_NT, subln ? AT->ffn_sub : AT->h_silu, w2, AT->x_mid, dev->d_x_act[l + 1], N_tok, d, d_ff, 1.0f, pp, PROF_SGEMM_NT);
}

static void run_fwd_bwd_microbatch(TrainDevCtx* dev,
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
        enqueue_zero(ocl, dev->p_rms_final.dw, (int)dev->p_rms_final.elems, pp);
        for (int l = 0; l < L; l++) {
            enqueue_zero(ocl, dev->tlayers[l].rms_att.dw, (int)dev->tlayers[l].rms_att.elems, pp);
            enqueue_zero(ocl, dev->tlayers[l].rms_ffn.dw, (int)dev->tlayers[l].rms_ffn.elems, pp);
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
    enqueue_k(ocl, ocl->k_emb_fwd, 1, &g_ef, &l_ef, pp, PROF_ELEM);

    size_t l_rf = 128, g_rf = (size_t)N_tok * 128;
    for (int l = 0; l < L; l++) {
        run_layer_fwd(dev, l, dev->grad_ckpt ? 0 : l, step_qat, is_worker, pp);
    }

    /* Final RMSNorm + LM Head + Cross Entropy */
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 0, sizeof(cl_mem), &dev->d_x_act[L]);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 1, sizeof(cl_mem), &dev->p_rms_final.w);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 2, sizeof(cl_mem), &dev->d_xb_final);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 3, sizeof(cl_mem), &dev->d_inv_final);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 4, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 5, sizeof(int), &d);
    g_ocl.clSetKernelArg(ocl->k_rms_fwd, 6, sizeof(float), &fcfg->rms_eps);
    enqueue_k(ocl, ocl->k_rms_fwd, 1, &g_rf, &l_rf, pp, PROF_ELEM);

    cl_mem w_lm = step_qat ? dev->p_emb.q : dev->p_emb.w;
    run_sgemm(ocl, SGEMM_NT, dev->d_xb_final, w_lm, dev->d_logits, dev->d_logits, N_tok, V, d, 0.0f, pp, PROF_SGEMM_NT);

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
    enqueue_k(ocl, ocl->k_ce_fwd_bwd, 1, &g_ce, &l_ce, pp, PROF_CE);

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
        enqueue_k(ocl, ocl->k_scale_rows_by_seq, 1, &g_sr, &l_sr, pp, PROF_CE);
    }

    /* Backward: LM Head -> Final RMSNorm -> Layers -> Embed */
    run_sgemm(ocl, SGEMM_NN, dev->d_logits, w_lm, dev->d_xb, dev->d_xb, N_tok, d, V, 0.0f, pp, PROF_SGEMM_NN);
    run_sgemm(ocl, SGEMM_TN, dev->d_logits, dev->d_xb_final, dev->p_emb.dw, dev->p_emb.dw, V, d, N_tok, dw_beta, pp, PROF_SGEMM_TN);

    enqueue_zero(ocl, dev->d_x_cur, N_tok * d, pp);

    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 0, sizeof(cl_mem), &dev->d_xb);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 1, sizeof(cl_mem), &dev->d_x_act[L]);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 2, sizeof(cl_mem), &dev->p_rms_final.w);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 3, sizeof(cl_mem), &dev->d_inv_final);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 4, sizeof(cl_mem), &dev->d_x_cur);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 5, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 6, sizeof(int), &d);
    enqueue_k(ocl, ocl->k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 0, sizeof(cl_mem), &dev->d_xb);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 1, sizeof(cl_mem), &dev->d_x_act[L]);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 2, sizeof(cl_mem), &dev->d_inv_final);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 3, sizeof(cl_mem), &dev->p_rms_final.dw);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 4, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 5, sizeof(int), &d);
    size_t l_dw[2] = { 32, 8 };
    size_t g_dw[2] = { ((size_t)(d + 31) / 32) * 32, 8 };
    enqueue_k(ocl, ocl->k_rms_bwd_dw, 2, g_dw, l_dw, pp, PROF_ELEM);

    if (use_vres) enqueue_zero(ocl, dev->d_dv0_acc, N_tok * kv_dim, pp);

    for (int l = L - 1; l >= 0; l--) {
        int act_l = dev->grad_ckpt ? 0 : l;
        if (dev->grad_ckpt) run_layer_fwd(dev, l, 0, step_qat, is_worker, pp);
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
            run_sgemm(ocl, SGEMM_NN, dev->d_x_cur, w2, dev->d_ffn_sub, dev->d_ffn_sub, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NN);
            run_sgemm(ocl, SGEMM_TN, dev->d_x_cur, AT->ffn_sub, TL->w2.dw, TL->w2.dw, d, d_ff, N_tok, dw_beta, pp, PROF_SGEMM_TN);
            enqueue_zero(ocl, dev->d_h_silu, N_tok * d_ff, pp);

            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 0, sizeof(cl_mem), &dev->d_ffn_sub);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 1, sizeof(cl_mem), &AT->h_silu);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_sub_ffn.w);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 3, sizeof(cl_mem), &AT->inv_sub_ffn);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 4, sizeof(cl_mem), &dev->d_h_silu);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 5, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 6, sizeof(int), &d_ff);
            enqueue_k(ocl, ocl->k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 0, sizeof(cl_mem), &dev->d_ffn_sub);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 1, sizeof(cl_mem), &AT->h_silu);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 2, sizeof(cl_mem), &AT->inv_sub_ffn);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_sub_ffn.dw);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 5, sizeof(int), &d_ff);
            size_t g_dw_ff[2] = { ((size_t)(d_ff + 31) / 32) * 32, 8 };
            enqueue_k(ocl, ocl->k_rms_bwd_dw, 2, g_dw_ff, l_dw, pp, PROF_ELEM);
        } else {
            run_sgemm(ocl, SGEMM_NN, dev->d_x_cur, w2, dev->d_h_silu, dev->d_h_silu, N_tok, d_ff, d, 0.0f, pp, PROF_SGEMM_NN);
            run_sgemm(ocl, SGEMM_TN, dev->d_x_cur, AT->h_silu, TL->w2.dw, TL->w2.dw, d, d_ff, N_tok, dw_beta, pp, PROF_SGEMM_TN);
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
            enqueue_k(ocl, ocl->k_swiglu_bwd_f4, 1, &g_sf, &l_sf, pp, PROF_ELEM);
        } else {
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 0, sizeof(cl_mem), &AT->h1);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 1, sizeof(cl_mem), &AT->h3);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 2, sizeof(cl_mem), &dev->d_h_silu);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 3, sizeof(cl_mem), &dev->d_h1);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 4, sizeof(cl_mem), &dev->d_h3);
            g_ocl.clSetKernelArg(ocl->k_swiglu_bwd, 5, sizeof(int), &total_ff);
            size_t l_sf = 256, g_sf = ((size_t)(total_ff + 255) / 256) * 256;
            enqueue_k(ocl, ocl->k_swiglu_bwd, 1, &g_sf, &l_sf, pp, PROF_ELEM);
        }

        run_sgemm(ocl, SGEMM_NN, dev->d_h1, w1, dev->d_xb, dev->d_xb, N_tok, d, d_ff, 0.0f, pp, PROF_SGEMM_NN);
        run_sgemm(ocl, SGEMM_NN, dev->d_h3, w3, dev->d_xb, dev->d_xb, N_tok, d, d_ff, 1.0f, pp, PROF_SGEMM_NN);
        run_sgemm(ocl, SGEMM_TN, dev->d_h1, AT->xb_ffn, TL->w1.dw, TL->w1.dw, d_ff, d, N_tok, dw_beta, pp, PROF_SGEMM_TN);
        run_sgemm(ocl, SGEMM_TN, dev->d_h3, AT->xb_ffn, TL->w3.dw, TL->w3.dw, d_ff, d, N_tok, dw_beta, pp, PROF_SGEMM_TN);

        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 0, sizeof(cl_mem), &dev->d_xb);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 1, sizeof(cl_mem), &AT->x_mid);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_ffn.w);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 3, sizeof(cl_mem), &AT->inv_ffn);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 4, sizeof(cl_mem), &dev->d_x_cur);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 5, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 6, sizeof(int), &d);
        enqueue_k(ocl, ocl->k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 0, sizeof(cl_mem), &dev->d_xb);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 1, sizeof(cl_mem), &AT->x_mid);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 2, sizeof(cl_mem), &AT->inv_ffn);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_ffn.dw);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 5, sizeof(int), &d);
        enqueue_k(ocl, ocl->k_rms_bwd_dw, 2, g_dw, l_dw, pp, PROF_ELEM);

        /* Attention bwd */
        if (subln) {
            run_sgemm(ocl, SGEMM_NN, dev->d_x_cur, wo, dev->d_att_sub, dev->d_att_sub, N_tok, q_dim, d, 0.0f, pp, PROF_SGEMM_NN);
            run_sgemm(ocl, SGEMM_TN, dev->d_x_cur, AT->att_sub, TL->wo.dw, TL->wo.dw, d, q_dim, N_tok, dw_beta, pp, PROF_SGEMM_TN);
            enqueue_zero(ocl, dev->d_att_out, N_tok * q_dim, pp);

            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 0, sizeof(cl_mem), &dev->d_att_sub);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 1, sizeof(cl_mem), &AT->att_out);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_sub_att.w);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 3, sizeof(cl_mem), &AT->inv_sub_att);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 4, sizeof(cl_mem), &dev->d_att_out);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 5, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 6, sizeof(int), &q_dim);
            enqueue_k(ocl, ocl->k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 0, sizeof(cl_mem), &dev->d_att_sub);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 1, sizeof(cl_mem), &AT->att_out);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 2, sizeof(cl_mem), &AT->inv_sub_att);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_sub_att.dw);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 4, sizeof(int), &N_tok);
            g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 5, sizeof(int), &q_dim);
            size_t g_dw_q[2] = { ((size_t)(q_dim + 31) / 32) * 32, 8 };
            enqueue_k(ocl, ocl->k_rms_bwd_dw, 2, g_dw_q, l_dw, pp, PROF_ELEM);
        } else {
            run_sgemm(ocl, SGEMM_NN, dev->d_x_cur, wo, dev->d_att_out, dev->d_att_out, N_tok, q_dim, d, 0.0f, pp, PROF_SGEMM_NN);
            run_sgemm(ocl, SGEMM_TN, dev->d_x_cur, AT->att_out, TL->wo.dw, TL->wo.dw, d, q_dim, N_tok, dw_beta, pp, PROF_SGEMM_TN);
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
        enqueue_k(ocl, k_dq, 1, &g_af, &l_af, pp, PROF_ATTN_DQ);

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
        enqueue_k(ocl, ocl->k_attn_bwd_dkv, 1, &g_dkv, &l_dkv, pp, PROF_ATTN_DKV);

        if (use_vres) {
            int vrn = N_tok * kv_dim;
            size_t l256 = 256, g256 = ((size_t)(vrn + 255) / 256) * 256;
            if (l > 0) {
                g_ocl.clSetKernelArg(ocl->k_vres_bwd, 0, sizeof(cl_mem), &dev->d_v);
                g_ocl.clSetKernelArg(ocl->k_vres_bwd, 1, sizeof(cl_mem), &dev->d_dv0_acc);
                g_ocl.clSetKernelArg(ocl->k_vres_bwd, 2, sizeof(int), &vrn);
                enqueue_k(ocl, ocl->k_vres_bwd, 1, &g256, &l256, pp, PROF_ELEM);
            } else {
                g_ocl.clSetKernelArg(ocl->k_vec_add, 0, sizeof(cl_mem), &dev->d_v);
                g_ocl.clSetKernelArg(ocl->k_vec_add, 1, sizeof(cl_mem), &dev->d_dv0_acc);
                g_ocl.clSetKernelArg(ocl->k_vec_add, 2, sizeof(int), &vrn);
                enqueue_k(ocl, ocl->k_vec_add, 1, &g256, &l256, pp, PROF_ELEM);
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
            enqueue_k(ocl, ocl->k_qknorm_bwd, 1, &g_qk, &l32, pp, PROF_ELEM);

            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 0, sizeof(cl_mem), &dev->d_k);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 1, sizeof(cl_mem), &AT->k);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 2, sizeof(cl_mem), &AT->inv_k);
            g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 4, sizeof(int), &fcfg->n_kv_heads);
            size_t g_kk = (size_t)N_tok * fcfg->n_kv_heads * 32u;
            enqueue_k(ocl, ocl->k_qknorm_bwd, 1, &g_kk, &l32, pp, PROF_ELEM);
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
        enqueue_k(ocl, ocl->k_rope, 1, &g_rpq, &l_rp, pp, PROF_ELEM);

        g_ocl.clSetKernelArg(ocl->k_rope, 0, sizeof(cl_mem), &dev->d_k);
        g_ocl.clSetKernelArg(ocl->k_rope, 5, sizeof(int), &fcfg->n_kv_heads);
        size_t g_rpk = ((size_t)(N_tok * kv_dim / 2 + 127) / 128) * 128;
        enqueue_k(ocl, ocl->k_rope, 1, &g_rpk, &l_rp, pp, PROF_ELEM);

        run_sgemm(ocl, SGEMM_NN, dev->d_q, wq, dev->d_xb, dev->d_xb, N_tok, d, q_dim,  0.0f, pp, PROF_SGEMM_NN);
        run_sgemm(ocl, SGEMM_NN, dev->d_k, wk, dev->d_xb, dev->d_xb, N_tok, d, kv_dim, 1.0f, pp, PROF_SGEMM_NN);
        run_sgemm(ocl, SGEMM_NN, dev->d_v, wv, dev->d_xb, dev->d_xb, N_tok, d, kv_dim, 1.0f, pp, PROF_SGEMM_NN);
        run_sgemm(ocl, SGEMM_TN, dev->d_q, AT->xb_att, TL->wq.dw, TL->wq.dw, q_dim,  d, N_tok, dw_beta, pp, PROF_SGEMM_TN);
        run_sgemm(ocl, SGEMM_TN, dev->d_k, AT->xb_att, TL->wk.dw, TL->wk.dw, kv_dim, d, N_tok, dw_beta, pp, PROF_SGEMM_TN);
        run_sgemm(ocl, SGEMM_TN, dev->d_v, AT->xb_att, TL->wv.dw, TL->wv.dw, kv_dim, d, N_tok, dw_beta, pp, PROF_SGEMM_TN);

        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 0, sizeof(cl_mem), &dev->d_xb);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 1, sizeof(cl_mem), &dev->d_x_act[l]);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 2, sizeof(cl_mem), &TL->rms_att.w);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 3, sizeof(cl_mem), &AT->inv_att);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 4, sizeof(cl_mem), &dev->d_x_cur);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 5, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dx, 6, sizeof(int), &d);
        enqueue_k(ocl, ocl->k_rms_bwd_dx, 1, &g_rf, &l_rf, pp, PROF_ELEM);

        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 0, sizeof(cl_mem), &dev->d_xb);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 1, sizeof(cl_mem), &dev->d_x_act[l]);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 2, sizeof(cl_mem), &AT->inv_att);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 3, sizeof(cl_mem), &TL->rms_att.dw);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 4, sizeof(int), &N_tok);
        g_ocl.clSetKernelArg(ocl->k_rms_bwd_dw, 5, sizeof(int), &d);
        enqueue_k(ocl, ocl->k_rms_bwd_dw, 2, g_dw, l_dw, pp, PROF_ELEM);
    }

    /* Embed bwd */
    g_ocl.clSetKernelArg(ocl->k_emb_bwd, 0, sizeof(cl_mem), &dev->p_emb.dw);
    g_ocl.clSetKernelArg(ocl->k_emb_bwd, 1, sizeof(cl_mem), &dev->d_in_toks);
    g_ocl.clSetKernelArg(ocl->k_emb_bwd, 2, sizeof(cl_mem), &dev->d_x_cur);
    g_ocl.clSetKernelArg(ocl->k_emb_bwd, 3, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_emb_bwd, 4, sizeof(int), &d);
    size_t l_eb = 128, g_eb = ((size_t)(d + 127) / 128) * 128;
    enqueue_k(ocl, ocl->k_emb_bwd, 1, &g_eb, &l_eb, pp, PROF_ELEM);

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

typedef struct {
    TrainParam* nv;
    TrainParam* hd;
    size_t      off;
    size_t      elems;
    int         is_emb;
    int         is_norm;
} DualParamSlot;

typedef struct {
    TrainDevCtx*   hd;
    const int32_t* h_in_all;
    const int32_t* h_tgt_all;
    const int32_t* h_doc_all;
    const int*     active_tgts_all;
    int            ga_start;
    int            ga_count;
    int            grad_accum;
    int            step_qat;
    int            read_loss;
    float          orpo_lambda;
    double         loss_accum;
    double         elapsed_ms;
    cl_int         err;
} Hd4kWorkerArgs;

static SilThreadRet SIL_THREAD_CALL hd4k_worker_fn(void* arg) {
    Hd4kWorkerArgs* w = (Hd4kWorkerArgs*)arg;
    double t0 = t_now();
    double la = 0.0;
    size_t N_tok = (size_t)w->hd->N_tok;
    for (int i = 0; i < w->ga_count; i++) {
        int ga = w->ga_start + i;
        float dw_beta = (i == 0) ? 0.0f : 1.0f;
        double ml = 0.0;
        run_fwd_bwd_microbatch(w->hd,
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
    init_dev_ctx(&nv, &ocl, &fcfg, m, B, S, qat, 0, grad_ckpt);

    cl_mem d_partial  = buf_create_f32(ocl.ctx, (size_t)(2 + 11 * L + 8) * 8u, NULL);
    cl_mem d_scale_norm = buf_create_f32(ocl.ctx, 2, NULL);

    cl_mem d_mu_X = NULL, d_mu_X2 = NULL, d_mu_A = NULL, d_mu_A2 = NULL, d_mu_B = NULL, d_mu_inv = NULL;
    if (opts->use_muon) {
        size_t mu_elem = (size_t)d * (size_t)d;
        if ((size_t)d * (size_t)d_ff  > mu_elem) mu_elem = (size_t)d * (size_t)d_ff;
        if ((size_t)d * (size_t)q_dim > mu_elem) mu_elem = (size_t)d * (size_t)q_dim;
        int gmax = (d > q_dim) ? d : q_dim;
        size_t mu_gram = (size_t)gmax * (size_t)gmax;
        d_mu_X   = buf_create_f32(ocl.ctx, mu_elem, NULL);
        d_mu_X2  = buf_create_f32(ocl.ctx, mu_elem, NULL);
        d_mu_A   = buf_create_f32(ocl.ctx, mu_gram, NULL);
        d_mu_A2  = buf_create_f32(ocl.ctx, mu_gram, NULL);
        d_mu_B   = buf_create_f32(ocl.ctx, mu_gram, NULL);
        d_mu_inv = buf_create_f32(ocl.ctx, 1, NULL);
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
        if (load_checkpoint(opts->resume_path, &ocl, &fcfg, &start_step, &rng, &best_val_loss, &prior_elapsed,
                            &nv.p_emb, &nv.p_rms_final, nv.tlayers, ckpt_stage) != 0) {
            free(ckpt_stage); free(h_in_all); free(h_tgt_all); free(h_doc_all); free(active_tgts_all);
            free_dev_ctx(&nv);
            sil_model_free(m);
            free_train_ocl(&ocl);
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
        } else if (init_train_ocl_dev(&ocl_i, SIL_DEV_INTEL_GPU, kernel_dir, 0, 0) == 0) {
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
            init_dev_ctx(&hd, &ocl_i, &fcfg, m, B, S, qat, 1, grad_ckpt);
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
                d_dw_rx = buf_create_f32(ocl.ctx, max_elems, NULL);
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
            ste_quant(&ocl, &nv.p_emb, pp);
            for (int l = 0; l < L; l++) {
                ste_quant(&ocl, &nv.tlayers[l].wq, pp); ste_quant(&ocl, &nv.tlayers[l].wk, pp);
                ste_quant(&ocl, &nv.tlayers[l].wv, pp); ste_quant(&ocl, &nv.tlayers[l].wo, pp);
                ste_quant(&ocl, &nv.tlayers[l].w1, pp); ste_quant(&ocl, &nv.tlayers[l].w3, pp);
                ste_quant(&ocl, &nv.tlayers[l].w2, pp);
            }
        }

        for (int ga = 0; ga < grad_accum; ga++) {
            int32_t* h_in  = h_in_all  + (size_t)ga * N_tok;
            int32_t* h_tgt = h_tgt_all + (size_t)ga * N_tok;
            int32_t* h_doc = h_doc_all + (size_t)ga * N_tok;
            int active_tgts = 0;
            if (opts->orpo_mode && opts->orpo_w_in && opts->orpo_l_in && opts->orpo_n_pairs > 0) {
                for (int b = 0; b < B; b += 2) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    size_t ex = rng % opts->orpo_n_pairs;
                    const int32_t* wi = opts->orpo_w_in  + ex * (size_t)S;
                    const int32_t* wt = opts->orpo_w_tgt + ex * (size_t)S;
                    const int32_t* li = opts->orpo_l_in  + ex * (size_t)S;
                    const int32_t* lt = opts->orpo_l_tgt + ex * (size_t)S;
                    for (int s = 0; s < S; s++) {
                        h_in[b * S + s]        = wi[s];
                        h_tgt[b * S + s]       = wt[s];
                        h_doc[b * S + s]       = 0;
                        h_in[(b + 1) * S + s]  = li[s];
                        h_tgt[(b + 1) * S + s] = lt[s];
                        h_doc[(b + 1) * S + s] = 0;
                        if (wt[s] >= 0) active_tgts++;
                        if (lt[s] >= 0) active_tgts++;
                    }
                }
            } else if (opts->sft_mode && opts->sft_in && opts->sft_tgt && opts->sft_n_seqs > 0) {
                for (int b = 0; b < B; b++) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    size_t ex = rng % opts->sft_n_seqs;
                    const int32_t* si = opts->sft_in  + ex * (size_t)S;
                    const int32_t* st = opts->sft_tgt + ex * (size_t)S;
                    for (int s = 0; s < S; s++) {
                        int32_t t = st[s];
                        h_in[b * S + s]  = si[s];
                        h_tgt[b * S + s] = t;
                        h_doc[b * S + s] = 0;
                        if (t >= 0) active_tgts++;
                    }
                }
            } else {
                for (int b = 0; b < B; b++) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    size_t st_idx = (max_start > 1) ? (rng % max_start) : 0;
                    int32_t did = 0;
                    for (int s = 0; s < S; s++) {
                        size_t p = (st_idx + (size_t)s) % (n_tokens - 1);
                        int32_t tok = tokens[p];
                        int32_t tgt = tokens[p + 1];
                        h_in[b * S + s]  = tok;
                        h_doc[b * S + s] = did;
                        if (opts->eot_id >= 0 && tok == opts->eot_id) {
                            h_tgt[b * S + s] = -1;
                            did++;
                        } else {
                            h_tgt[b * S + s] = tgt;
                            active_tgts++;
                        }
                    }
                }
            }
            if (active_tgts < 1) active_tgts = 1;
            active_tgts_all[ga] = active_tgts;
        }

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
                    enqueue_k(&ocl, ocl.k_pack_f16, 1, &g256, &l256, pp, PROF_ELEM);
                    g_ocl.clEnqueueReadBuffer(ocl.queue, d_pack16_nv, CL_FALSE, 0, slots[s].elems * sizeof(uint16_t), h_pack16 + slots[s].off, 0, NULL, NULL);
                }
                if (step_qat) {
                    int ne = (int)nv.p_emb.elems;
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 0, sizeof(cl_mem), &nv.p_emb.q);
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 1, sizeof(cl_mem), &d_pack16_nv);
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 2, sizeof(int), &ne);
                    g_ocl.clSetKernelArg(ocl.k_pack_f16, 3, sizeof(float), &wscale);
                    size_t l256 = 256, g256 = ((size_t)(ne + 255) / 256) * 256;
                    enqueue_k(&ocl, ocl.k_pack_f16, 1, &g256, &l256, pp, PROF_ELEM);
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
                    enqueue_k(&ocl_i, ocl_i.k_unpack_f16, 1, &g256, &l256, NULL, PROF_ELEM);
                }
                if (step_qat) {
                    int ne = (int)nv.p_emb.elems;
                    g_ocl.clEnqueueWriteBuffer(ocl_i.queue, d_pack16_hd, CL_FALSE, 0, nv.p_emb.elems * sizeof(uint16_t), h_pack16 + emb_q_pack_off, 0, NULL, NULL);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 0, sizeof(cl_mem), &d_pack16_hd);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 1, sizeof(cl_mem), &hd.p_emb.q);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 2, sizeof(int), &ne);
                    g_ocl.clSetKernelArg(ocl_i.k_unpack_f16, 3, sizeof(float), &wscale);
                    size_t l256 = 256, g256 = ((size_t)(ne + 255) / 256) * 256;
                    enqueue_k(&ocl_i, ocl_i.k_unpack_f16, 1, &g256, &l256, NULL, PROF_ELEM);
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
            SilThread th = sil_thread_create(hd4k_worker_fn, &wargs);

            double tnv0 = t_now();
            for (int ga = 0; ga < ga_nv; ga++) {
                float dw_beta = (ga == 0) ? 0.0f : 1.0f;
                double ml = 0.0;
                run_fwd_bwd_microbatch(&nv,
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
                    enqueue_k(&ocl_i, ocl_i.k_pack_f16, 1, &g256, &l256, NULL, PROF_ELEM);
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
                    enqueue_k(&ocl, ocl.k_vec_add_f16, 1, &g256, &l256, pp, PROF_ELEM);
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
                    enqueue_k(&ocl, ocl.k_vec_add, 1, &g256, &l256, pp, PROF_ELEM);
                }
                if (log_due) g_ocl.clFinish(ocl.queue);
            }
            d_gsync_ms = (t_now() - tg0) * 1000.0;
        } else {
            for (int ga = 0; ga < grad_accum; ga++) {
                float dw_beta = (ga == 0) ? 0.0f : 1.0f;
                double ml = 0.0;
                run_fwd_bwd_microbatch(&nv,
                                       h_in_all  + (size_t)ga * N_tok,
                                       h_tgt_all + (size_t)ga * N_tok,
                                       h_doc_all + (size_t)ga * N_tok,
                                       active_tgts_all[ga], grad_accum, step_qat, dw_beta, orpo_lam, 0, read_loss, &ml, pp);
                loss_accum += ml;
            }
        }

        /* Zero-sync GPU global gradient norm clip */
        int pidx = 0;
        pidx += enqueue_sq_norm(&ocl, &nv.p_emb, d_partial, pidx, pp);
        pidx += enqueue_sq_norm(&ocl, &nv.p_rms_final, d_partial, pidx, pp);
        for (int l = 0; l < L; l++) {
            pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].rms_att, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].rms_ffn, d_partial, pidx, pp);
            if (subln) {
                pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].rms_sub_att, d_partial, pidx, pp);
                pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].rms_sub_ffn, d_partial, pidx, pp);
            }
            pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].wq, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].wk, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].wv, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].wo, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].w1, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].w3, d_partial, pidx, pp);
            pidx += enqueue_sq_norm(&ocl, &nv.tlayers[l].w2, d_partial, pidx, pp);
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

        apply_adamw(&ocl, &nv.p_emb, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
        apply_adamw(&ocl, &nv.p_rms_final, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
        for (int l = 0; l < L; l++) {
            apply_adamw(&ocl, &nv.tlayers[l].rms_att, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
            apply_adamw(&ocl, &nv.tlayers[l].rms_ffn, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
            if (subln) {
                apply_adamw(&ocl, &nv.tlayers[l].rms_sub_att, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
                apply_adamw(&ocl, &nv.tlayers[l].rms_sub_ffn, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
            }
            if (opts->use_muon) {
                apply_muon(&ocl, &nv.tlayers[l].wq, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
                apply_muon(&ocl, &nv.tlayers[l].wk, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
                apply_muon(&ocl, &nv.tlayers[l].wv, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
                apply_muon(&ocl, &nv.tlayers[l].wo, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
                apply_muon(&ocl, &nv.tlayers[l].w1, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
                apply_muon(&ocl, &nv.tlayers[l].w3, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
                apply_muon(&ocl, &nv.tlayers[l].w2, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
            } else {
                apply_adamw(&ocl, &nv.tlayers[l].wq, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
                apply_adamw(&ocl, &nv.tlayers[l].wk, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
                apply_adamw(&ocl, &nv.tlayers[l].wv, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
                apply_adamw(&ocl, &nv.tlayers[l].wo, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
                apply_adamw(&ocl, &nv.tlayers[l].w1, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
                apply_adamw(&ocl, &nv.tlayers[l].w3, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
                apply_adamw(&ocl, &nv.tlayers[l].w2, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            }
        }

        if (prof.active) {
            g_ocl.clFinish(ocl.queue);
            double p0 = t_now();
            prof_finish_and_print(&ocl, &prof, step, B, S, d, L);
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
            double cur_nv_mb = d_nv_ms / (double)ga_nv;
            double cur_hd_mb = d_hd_ms / (double)ga_i;
            if (cur_nv_mb >= 10.0 && cur_hd_mb >= 10.0) {
                if (ema_nv_mb <= 0.0) {
                    ema_nv_mb = cur_nv_mb;
                    ema_hd_mb = cur_hd_mb;
                } else {
                    ema_nv_mb = 0.75 * ema_nv_mb + 0.25 * cur_nv_mb;
                    ema_hd_mb = 0.75 * ema_hd_mb + 0.25 * cur_hd_mb;
                }
                if (bal_cooldown > 0) bal_cooldown--;
                if (bal_cooldown == 0 && (step - start_step) >= 5) {
                    double cur_mk = (ga_nv * ema_nv_mb > ga_i * ema_hd_mb)
                                  ? (ga_nv * ema_nv_mb) : (ga_i * ema_hd_mb);
                    int best_i = ga_i;
                    double best_mk = cur_mk;
                    for (int ci = 1; ci < grad_accum; ci++) {
                        double p_nv = (double)(grad_accum - ci) * ema_nv_mb;
                        double p_hd = (double)ci * ema_hd_mb;
                        double mk = (p_nv > p_hd) ? p_nv : p_hd;
                        if (mk < best_mk) {
                            best_mk = mk;
                            best_i = ci;
                        }
                    }
                    if (best_i != ga_i && best_mk < cur_mk * 0.94) {
                        int next_i = ga_i + ((best_i > ga_i) ? 1 : -1);
                        int next_nv = grad_accum - next_i;
                        double next_mk = (next_nv * ema_nv_mb > next_i * ema_hd_mb)
                                       ? (next_nv * ema_nv_mb) : (next_i * ema_hd_mb);
                        printf("[DUAL-GPU] Rebalance after step %d: %d+%d -> %d+%d (nv=%.0fms/mb, hd4k=%.0fms/mb, pred %.0fms -> %.0fms)\n",
                               step, ga_nv, ga_i, next_nv, next_i, ema_nv_mb, ema_hd_mb, cur_mk, next_mk);
                        fflush(stdout);
                        ga_i = next_i;
                        ga_nv = next_nv;
                        bal_cooldown = 10;
                    }
                }
            }
        }

        if (eval_due) {
            double ov0 = t_now();
            g_ocl.clFinish(ocl.queue);
            read_weights_to_model(&ocl, &nv.p_emb, &nv.p_rms_final, nv.tlayers, m);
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
                printf("[EVAL-MID] step %4d/%d | ValLoss=%.4f | PPL=%6.2f | BPB=%5.3f | Top1=%5.1f%% | Top5=%5.1f%% | BLiMP=%2d/24 | Cloze=%2d/24 | Gen64=%2d/64 | best=%.4f\n",
                       step, opts->steps, er.val_loss, er.ppl, er.bpb, er.top1_pct, er.top5_pct,
                       er.blimp_ok, er.cloze_ok, er.gen64_ok, best_val_loss);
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
                            best_val_loss, total_elapsed, &nv.p_emb, &nv.p_rms_final, nv.tlayers, ckpt_stage, 0);
            overhead_sec += (t_now() - ov0);
        }
    }

    /* Read final trained weights back to SilModel */
    read_weights_to_model(&ocl, &nv.p_emb, &nv.p_rms_final, nv.tlayers, m);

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
        free_dev_ctx(&hd);
        free_train_ocl(&ocl_i);
    }
    free_dev_ctx(&nv);
    free_train_ocl(&ocl);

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
