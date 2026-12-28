#include "train/train_internal.h"

#if SIL_HAVE_OPENCL

cl_mem train_buf_create_f32(cl_context ctx, size_t elems, const float* init_data) {
    cl_int err = 0;
    size_t bytes = elems * sizeof(float);
    if (bytes == 0) bytes = 64;
    cl_mem_flags fl = CL_MEM_READ_WRITE | (init_data ? CL_MEM_COPY_HOST_PTR : 0);
    cl_mem b = g_ocl.clCreateBuffer(ctx, fl, bytes, (void*)init_data, &err);
    if (err != CL_SUCCESS) fprintf(stderr, "[TRAIN] clCreateBuffer(%zu) err=%d\n", bytes, err);
    return b;
}

void train_init_param(TrainOcl* ocl, TrainParam* p, int rows, int cols, const float* init_w, int needs_q) {
    p->rows = rows;
    p->cols = cols;
    p->elems = (size_t)rows * (size_t)cols;
    float* zeros = (float*)calloc(p->elems, sizeof(float));
    p->w  = train_buf_create_f32(ocl->ctx, p->elems, init_w ? init_w : zeros);
    p->dw = train_buf_create_f32(ocl->ctx, p->elems, zeros);
    p->m  = train_buf_create_f32(ocl->ctx, p->elems, zeros);
    p->v  = train_buf_create_f32(ocl->ctx, p->elems, zeros);
    p->q  = needs_q ? train_buf_create_f32(ocl->ctx, p->elems, init_w ? init_w : zeros) : NULL;
    free(zeros);
}

void train_free_param(TrainParam* p) {
    if (p->w)  g_ocl.clReleaseMemObject(p->w);
    if (p->q)  g_ocl.clReleaseMemObject(p->q);
    if (p->dw) g_ocl.clReleaseMemObject(p->dw);
    if (p->m)  g_ocl.clReleaseMemObject(p->m);
    if (p->v)  g_ocl.clReleaseMemObject(p->v);
}


cl_int train_enqueue_k(TrainOcl* ocl, cl_kernel k, cl_uint dim, const size_t* gws, const size_t* lws,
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

void train_prof_finish_and_print(TrainOcl* ocl, SilProfCtx* prof, int step, int B, int S, int d, int L) {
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

void train_run_sgemm(TrainOcl* ocl, int op, cl_mem A, cl_mem B, cl_mem D, cl_mem C,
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
    train_enqueue_k(ocl, k, 2, gws, lws, prof, bkt);
}

int train_init_ocl_dev(TrainOcl* ocl, SilOclTarget target, const char* kernel_dir,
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

int train_init_ocl(TrainOcl* ocl, const char* kernel_dir, int enable_profiling, int verbose_build) {
    return train_init_ocl_dev(ocl, SIL_DEV_NVIDIA_GPU, kernel_dir, enable_profiling, verbose_build);
}

void train_free_ocl(TrainOcl* ocl) {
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


#endif /* SIL_HAVE_OPENCL */
