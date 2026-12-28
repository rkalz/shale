#include "train/train_internal.h"

#if SIL_HAVE_OPENCL

int train_bench_sgemm_shape(TrainOcl* ocl, const char* tag, int op, const char* name, int M, int N, int K, int reps, float test_beta) {
    float* hA = (float*)malloc((size_t)M * K * sizeof(float));
    float* hB = (float*)malloc((size_t)K * N * sizeof(float));
    float* hD = (float*)malloc((size_t)M * N * sizeof(float));
    float* hC = (float*)malloc((size_t)M * N * sizeof(float));
    for (int i = 0; i < M * K; i++) hA[i] = ((i % 17) - 8) * 0.04f;
    for (int i = 0; i < K * N; i++) hB[i] = ((i % 13) - 6) * 0.04f;
    for (int i = 0; i < M * N; i++) hD[i] = ((i % 11) - 5) * 0.1f;

    cl_mem dA = train_buf_create_f32(ocl->ctx, (size_t)M * K, hA);
    cl_mem dB = train_buf_create_f32(ocl->ctx, (size_t)K * N, hB);
    cl_mem dD = train_buf_create_f32(ocl->ctx, (size_t)M * N, hD);
    cl_mem dC = train_buf_create_f32(ocl->ctx, (size_t)M * N, NULL);

    train_run_sgemm(ocl, op, dA, dB, dD, dC, M, N, K, test_beta, NULL, 0);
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
    for (int r = 0; r < reps; r++) train_run_sgemm(ocl, op, dA, dB, dD, dC, M, N, K, test_beta, NULL, 0);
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

    cl_mem dQ  = train_buf_create_f32(ocl->ctx, q_elems, hQ);
    cl_mem dK  = train_buf_create_f32(ocl->ctx, kv_elems, hK);
    cl_mem dV  = train_buf_create_f32(ocl->ctx, kv_elems, hV);
    cl_mem ddO = train_buf_create_f32(ocl->ctx, q_elems, hdO);
    cl_mem dO  = train_buf_create_f32(ocl->ctx, q_elems, NULL);
    cl_mem dP  = train_buf_create_f32(ocl->ctx, p_elems, poison);
    cl_mem ddS = train_buf_create_f32(ocl->ctx, p_elems, poison);
    cl_mem ddQ = train_buf_create_f32(ocl->ctx, q_elems, NULL);
    cl_mem ddK = train_buf_create_f32(ocl->ctx, kv_elems, NULL);
    cl_mem ddV = train_buf_create_f32(ocl->ctx, kv_elems, NULL);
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

int train_verify_attn_kernels(TrainOcl* ocl, const char* tag) {
    if (verify_attn_case(ocl, tag, 2, 48, 6, 2, 32) != 0) return -1;
    if (verify_attn_case(ocl, tag, 1, 160, 4, 2, 32) != 0) return -1;
    return 0;
}


int train_verify_arch_ops(TrainOcl* ocl) {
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
    cl_mem dX = train_buf_create_f32(ocl->ctx, (size_t)qn, hX);
    cl_mem dInv = train_buf_create_f32(ocl->ctx, (size_t)N_tok * H, NULL);
    cl_mem dDX = train_buf_create_f32(ocl->ctx, (size_t)qn, hdY);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 0, sizeof(cl_mem), &dX);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 1, sizeof(cl_mem), &dInv);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 2, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 3, sizeof(int), &H);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 4, sizeof(int), &D);
    g_ocl.clSetKernelArg(ocl->k_qknorm_fwd, 5, sizeof(float), &eps);
    size_t l32 = 32, gqk = (size_t)N_tok * H * 32u;
    train_enqueue_k(ocl, ocl->k_qknorm_fwd, 1, &gqk, &l32, NULL, 0);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 0, sizeof(cl_mem), &dDX);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 1, sizeof(cl_mem), &dX);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 2, sizeof(cl_mem), &dInv);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 3, sizeof(int), &N_tok);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 4, sizeof(int), &H);
    g_ocl.clSetKernelArg(ocl->k_qknorm_bwd, 5, sizeof(int), &D);
    train_enqueue_k(ocl, ocl->k_qknorm_bwd, 1, &gqk, &l32, NULL, 0);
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
    cl_mem dv0 = train_buf_create_f32(ocl->ctx, VRN, hv0), dvl = train_buf_create_f32(ocl->ctx, VRN, hvl);
    cl_mem ddv = train_buf_create_f32(ocl->ctx, VRN, hdv), ddv0 = train_buf_create_f32(ocl->ctx, VRN, hdv0);
    g_ocl.clSetKernelArg(ocl->k_vres_fwd, 0, sizeof(cl_mem), &dvl);
    g_ocl.clSetKernelArg(ocl->k_vres_fwd, 1, sizeof(cl_mem), &dv0);
    g_ocl.clSetKernelArg(ocl->k_vres_fwd, 2, sizeof(int), &VRN);
    size_t l256 = 256, g256 = 256;
    train_enqueue_k(ocl, ocl->k_vres_fwd, 1, &g256, &l256, NULL, 0);
    g_ocl.clSetKernelArg(ocl->k_vres_bwd, 0, sizeof(cl_mem), &ddv);
    g_ocl.clSetKernelArg(ocl->k_vres_bwd, 1, sizeof(cl_mem), &ddv0);
    g_ocl.clSetKernelArg(ocl->k_vres_bwd, 2, sizeof(int), &VRN);
    train_enqueue_k(ocl, ocl->k_vres_bwd, 1, &g256, &l256, NULL, 0);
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
    cl_mem dLog = train_buf_create_f32(ocl->ctx, CN * CV, hLog);
    cl_mem dTgt = g_ocl.clCreateBuffer(ocl->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, CN * sizeof(int32_t), hTgt, NULL);
    cl_mem dLos = train_buf_create_f32(ocl->ctx, CN, NULL);
    float invN = 1.0f / (float)CN, scap = SIL_SOFTCAP_VAL;
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 0, sizeof(cl_mem), &dLog);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 1, sizeof(cl_mem), &dTgt);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 2, sizeof(cl_mem), &dLos);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 3, sizeof(int), &CN);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 4, sizeof(int), &CV);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 5, sizeof(float), &invN);
    g_ocl.clSetKernelArg(ocl->k_ce_fwd_bwd, 6, sizeof(float), &scap);
    size_t gce = (size_t)CN * 256u;
    train_enqueue_k(ocl, ocl->k_ce_fwd_bwd, 1, &gce, &l256, NULL, 0);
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


#endif /* SIL_HAVE_OPENCL */
