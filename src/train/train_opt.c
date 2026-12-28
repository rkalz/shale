#include "train/train_internal.h"

#if SIL_HAVE_OPENCL

void train_enqueue_muon_axpby(TrainOcl* ocl, cl_mem dst, cl_mem a, cl_mem b,
                               float alpha, float beta, int n, SilProfCtx* prof) {
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 0, sizeof(cl_mem), &dst);
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 1, sizeof(cl_mem), &a);
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 2, sizeof(cl_mem), &b);
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 3, sizeof(float), &alpha);
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 4, sizeof(float), &beta);
    g_ocl.clSetKernelArg(ocl->k_muon_axpby, 5, sizeof(int), &n);
    size_t lws = 256, gws = ((size_t)(n + 255) / 256) * 256;
    train_enqueue_k(ocl, ocl->k_muon_axpby, 1, &gws, &lws, prof, PROF_OPT);
}

void train_run_muon_ns5(TrainOcl* ocl, cl_mem d_X, int M, int N,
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
    train_enqueue_k(ocl, ocl->k_grad_norm, 1, &g_gn, &l_gn, prof, PROF_OPT);

    g_ocl.clSetKernelArg(ocl->k_muon_frob_inv, 0, sizeof(cl_mem), &d_partial);
    g_ocl.clSetKernelArg(ocl->k_muon_frob_inv, 1, sizeof(int), &ng);
    g_ocl.clSetKernelArg(ocl->k_muon_frob_inv, 2, sizeof(cl_mem), &d_inv);
    size_t l_fi = 128;
    train_enqueue_k(ocl, ocl->k_muon_frob_inv, 1, &l_fi, &l_fi, prof, PROF_OPT);

    g_ocl.clSetKernelArg(ocl->k_muon_scale, 0, sizeof(cl_mem), &d_X);
    g_ocl.clSetKernelArg(ocl->k_muon_scale, 1, sizeof(int), &n);
    g_ocl.clSetKernelArg(ocl->k_muon_scale, 2, sizeof(cl_mem), &d_inv);
    size_t l_256 = 256, g_n = ((size_t)(n + 255) / 256) * 256;
    train_enqueue_k(ocl, ocl->k_muon_scale, 1, &g_n, &l_256, prof, PROF_OPT);

    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    for (int it = 0; it < 5; it++) {
        if (M <= N) {
            int g2 = M * M;
            train_run_sgemm(ocl, SGEMM_NT, d_X, d_X, d_A,  d_A,  M, M, N, 0.0f, prof, PROF_OPT);
            train_run_sgemm(ocl, SGEMM_NN, d_A, d_A, d_A2, d_A2, M, M, M, 0.0f, prof, PROF_OPT);
            train_enqueue_muon_axpby(ocl, d_B, d_A, d_A2, ns_b, ns_c, g2, prof);
            train_run_sgemm(ocl, SGEMM_NN, d_B, d_X, d_X2, d_X2, M, N, M, 0.0f, prof, PROF_OPT);
            train_enqueue_muon_axpby(ocl, d_X, d_X, d_X2, ns_a, 1.0f, n, prof);
        } else {
            int g2 = N * N;
            train_run_sgemm(ocl, SGEMM_TN, d_X, d_X, d_A,  d_A,  N, N, M, 0.0f, prof, PROF_OPT);
            train_run_sgemm(ocl, SGEMM_NN, d_A, d_A, d_A2, d_A2, N, N, N, 0.0f, prof, PROF_OPT);
            train_enqueue_muon_axpby(ocl, d_B, d_A, d_A2, ns_b, ns_c, g2, prof);
            train_run_sgemm(ocl, SGEMM_NN, d_X, d_B, d_X2, d_X2, M, N, N, 0.0f, prof, PROF_OPT);
            train_enqueue_muon_axpby(ocl, d_X, d_X, d_X2, ns_a, 1.0f, n, prof);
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

    cl_mem d_X   = train_buf_create_f32(ocl->ctx, (size_t)n, hX);
    cl_mem d_X2  = train_buf_create_f32(ocl->ctx, (size_t)n, NULL);
    cl_mem d_A   = train_buf_create_f32(ocl->ctx, (size_t)gdim * gdim, NULL);
    cl_mem d_A2  = train_buf_create_f32(ocl->ctx, (size_t)gdim * gdim, NULL);
    cl_mem d_B   = train_buf_create_f32(ocl->ctx, (size_t)gdim * gdim, NULL);
    cl_mem d_par = train_buf_create_f32(ocl->ctx, 16, NULL);
    cl_mem d_inv = train_buf_create_f32(ocl->ctx, 1, NULL);

    train_run_muon_ns5(ocl, d_X, M, N, d_par, d_inv, d_X2, d_A, d_A2, d_B, NULL);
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

int train_verify_muon_ns5(TrainOcl* ocl) {
    float ew = verify_one_muon_shape(ocl, 64, 160);
    float et = verify_one_muon_shape(ocl, 160, 64);
    printf("[TRAIN-CHECK] Muon NS5 (64x160 wide, 160x64 tall): max_err_wide=%.6f max_err_tall=%.6f\n", ew, et);
    return (ew <= 1e-4f && et <= 1e-4f) ? 0 : -1;
}


int train_sanity_check(const char* kernel_dir) {
    TrainOcl ocl;
    if (train_init_ocl(&ocl, kernel_dir, 0, 1) != 0) return -1;

    int fail = 0;
    fail |= train_bench_sgemm_shape(&ocl, "TRAIN-CHECK", SGEMM_NN, "sgemm128_nn (512^3)",     512, 512, 512, 20, 0.0f);
    fail |= train_bench_sgemm_shape(&ocl, "TRAIN-CHECK", SGEMM_NT, "sgemm128_nt (13M FFN)",  1024, 960, 320, 20, 0.0f);
    fail |= train_bench_sgemm_shape(&ocl, "TRAIN-CHECK", SGEMM_NT, "sgemm128_nt (D+res b=1)",1024, 320, 960, 20, 1.0f);
    fail |= train_bench_sgemm_shape(&ocl, "TRAIN-CHECK", SGEMM_TN, "sgemm128_tn (13M dW)",    960, 320,1024, 20, 0.0f);
    fail |= train_bench_sgemm_shape(&ocl, "TRAIN-CHECK", SGEMM_NT, "sgemm_nt (13M GQA KV)",  1024,  64, 320, 20, 0.0f);
    fail |= train_verify_attn_kernels(&ocl, "TRAIN-CHECK");
    fail |= train_verify_muon_ns5(&ocl);
    fail |= train_verify_arch_ops(&ocl);
    train_free_ocl(&ocl);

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
    if (train_init_ocl_dev(&ocl, SIL_DEV_INTEL_GPU, kernel_dir, 0, 1) != 0) return -1;

    int fail = 0;
    fail |= train_bench_sgemm_shape(&ocl, "HD4000-CHECK", SGEMM_NN, "sgemm128_nn (512^3)",     512, 512, 512, 10, 0.0f);
    fail |= train_bench_sgemm_shape(&ocl, "HD4000-CHECK", SGEMM_NT, "sgemm128_nt (13M FFN)",  1024, 960, 320, 10, 0.0f);
    fail |= train_bench_sgemm_shape(&ocl, "HD4000-CHECK", SGEMM_NT, "sgemm128_nt (D+res b=1)",1024, 320, 960, 10, 1.0f);
    fail |= train_bench_sgemm_shape(&ocl, "HD4000-CHECK", SGEMM_TN, "sgemm128_tn (13M dW)",    960, 320,1024, 10, 0.0f);
    fail |= train_bench_sgemm_shape(&ocl, "HD4000-CHECK", SGEMM_NT, "sgemm_nt (13M GQA KV)",  1024,  64, 320, 10, 0.0f);
    fail |= train_verify_attn_kernels(&ocl, "HD4000-CHECK");
    train_free_ocl(&ocl);

    if (fail) {
        fprintf(stderr, "[HD4000-CHECK] Portable OpenCL 1.2 kernel check FAILED!\n");
        return -1;
    }
    printf("[HD4000-CHECK] ALL CHECKS PASSED\n");
    return 0;
}

void train_ste_quant(TrainOcl* ocl, const TrainParam* p, SilProfCtx* prof) {
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 0, sizeof(cl_mem), &p->w);
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 1, sizeof(cl_mem), &p->q);
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 2, sizeof(int), &p->rows);
    g_ocl.clSetKernelArg(ocl->k_ste_t158, 3, sizeof(int), &p->cols);
    size_t lws = 128, gws = (size_t)p->rows * 128;
    train_enqueue_k(ocl, ocl->k_ste_t158, 1, &gws, &lws, prof, PROF_QAT);
}

int train_enqueue_sq_norm(TrainOcl* ocl, const TrainParam* p, cl_mem d_partial, int out_idx, SilProfCtx* prof) {
    int n = (int)p->elems;
    int ng = (n >= 65536) ? 8 : ((n >= 16384) ? 4 : 1);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 0, sizeof(cl_mem), &p->dw);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 1, sizeof(cl_mem), &d_partial);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 2, sizeof(int), &out_idx);
    g_ocl.clSetKernelArg(ocl->k_grad_norm, 3, sizeof(int), &n);
    size_t lws = 256, gws = (size_t)ng * 256u;
    train_enqueue_k(ocl, ocl->k_grad_norm, 1, &gws, &lws, prof, PROF_OPT);
    return ng;
}

void train_apply_adamw(TrainOcl* ocl, TrainParam* p, float lr, float wd, float bc1_inv, float bc2_inv,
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
    train_enqueue_k(ocl, k, 1, &gws, &lws, prof, PROF_OPT);
}

void train_apply_muon(TrainOcl* ocl, TrainParam* p, float lr, float wd,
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
    train_enqueue_k(ocl, ocl->k_muon_prep, 1, &gws, &lws, prof, PROF_OPT);

    train_run_muon_ns5(ocl, d_X, p->rows, p->cols, d_partial, d_inv, d_X2, d_A, d_A2, d_B, prof);

    int max_dim = (p->rows > p->cols) ? p->rows : p->cols;
    float rms_scale = 0.2f * sqrtf((float)max_dim);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 0, sizeof(cl_mem), &p->w);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 1, sizeof(cl_mem), &d_X);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 2, sizeof(int), &n);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 3, sizeof(float), &lr);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 4, sizeof(float), &wd);
    g_ocl.clSetKernelArg(ocl->k_muon_apply, 5, sizeof(float), &rms_scale);
    train_enqueue_k(ocl, ocl->k_muon_apply, 1, &gws, &lws, prof, PROF_OPT);
}

/* Binary Checkpoint I/O (atomic replace via .tmp + MoveFileExA) */

float train_clip_and_update(TrainOcl* ocl, TrainDevCtx* nv, const SilTrainOpts* opts,
                            int L, int subln, int step, cl_mem d_partial, cl_mem d_scale_norm,
                            cl_mem d_mu_inv, cl_mem d_mu_X, cl_mem d_mu_X2,
                            cl_mem d_mu_A, cl_mem d_mu_A2, cl_mem d_mu_B, SilProfCtx* pp) {
    /* Zero-sync GPU global gradient norm clip */
    int pidx = 0;
    pidx += train_enqueue_sq_norm(ocl, &nv->p_emb, d_partial, pidx, pp);
    pidx += train_enqueue_sq_norm(ocl, &nv->p_rms_final, d_partial, pidx, pp);
    for (int l = 0; l < L; l++) {
        pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].rms_att, d_partial, pidx, pp);
        pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].rms_ffn, d_partial, pidx, pp);
        if (subln) {
            pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].rms_sub_att, d_partial, pidx, pp);
            pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].rms_sub_ffn, d_partial, pidx, pp);
        }
        pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].wq, d_partial, pidx, pp);
        pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].wk, d_partial, pidx, pp);
        pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].wv, d_partial, pidx, pp);
        pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].wo, d_partial, pidx, pp);
        pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].w1, d_partial, pidx, pp);
        pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].w3, d_partial, pidx, pp);
        pidx += train_enqueue_sq_norm(ocl, &nv->tlayers[l].w2, d_partial, pidx, pp);
    }
    g_ocl.clSetKernelArg(ocl->k_grad_scale, 0, sizeof(cl_mem), &d_partial);
    g_ocl.clSetKernelArg(ocl->k_grad_scale, 1, sizeof(int), &pidx);
    g_ocl.clSetKernelArg(ocl->k_grad_scale, 2, sizeof(float), &opts->grad_clip);
    g_ocl.clSetKernelArg(ocl->k_grad_scale, 3, sizeof(cl_mem), &d_scale_norm);
    size_t l_gs = 128;
    train_enqueue_k(ocl, ocl->k_grad_scale, 1, &l_gs, &l_gs, pp, PROF_OPT);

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

    train_apply_adamw(ocl, &nv->p_emb, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
    train_apply_adamw(ocl, &nv->p_rms_final, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
    for (int l = 0; l < L; l++) {
        train_apply_adamw(ocl, &nv->tlayers[l].rms_att, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
        train_apply_adamw(ocl, &nv->tlayers[l].rms_ffn, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
        if (subln) {
            train_apply_adamw(ocl, &nv->tlayers[l].rms_sub_att, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
            train_apply_adamw(ocl, &nv->tlayers[l].rms_sub_ffn, lr, 0.0f, bc1_inv, bc2_inv, d_scale_norm, pp);
        }
        if (opts->use_muon) {
            train_apply_muon(ocl, &nv->tlayers[l].wq, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
            train_apply_muon(ocl, &nv->tlayers[l].wk, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
            train_apply_muon(ocl, &nv->tlayers[l].wv, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
            train_apply_muon(ocl, &nv->tlayers[l].wo, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
            train_apply_muon(ocl, &nv->tlayers[l].w1, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
            train_apply_muon(ocl, &nv->tlayers[l].w3, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
            train_apply_muon(ocl, &nv->tlayers[l].w2, lr, opts->weight_decay, d_scale_norm, d_partial, d_mu_inv, d_mu_X, d_mu_X2, d_mu_A, d_mu_A2, d_mu_B, pp);
        } else {
            train_apply_adamw(ocl, &nv->tlayers[l].wq, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            train_apply_adamw(ocl, &nv->tlayers[l].wk, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            train_apply_adamw(ocl, &nv->tlayers[l].wv, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            train_apply_adamw(ocl, &nv->tlayers[l].wo, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            train_apply_adamw(ocl, &nv->tlayers[l].w1, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            train_apply_adamw(ocl, &nv->tlayers[l].w3, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
            train_apply_adamw(ocl, &nv->tlayers[l].w2, lr, opts->weight_decay, bc1_inv, bc2_inv, d_scale_norm, pp);
        }
    }

    return lr;
}

#endif /* SIL_HAVE_OPENCL */
