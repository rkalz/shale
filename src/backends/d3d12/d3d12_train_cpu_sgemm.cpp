#include "backends/d3d12/d3d12_train_internal.hpp"
#if SIL_HAVE_X86_AVX1
#include <immintrin.h>
#endif

#if SIL_HAVE_X86_AVX1
static inline float hsum256_ps_sgemm(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

static inline void store_acc8(float* dst, __m256 acc, float alpha, float beta) {
    __m256 v = _mm256_mul_ps(acc, _mm256_set1_ps(alpha));
    if (beta == 1.0f) {
        v = _mm256_add_ps(_mm256_loadu_ps(dst), v);
    } else if (beta != 0.0f) {
        v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(dst), _mm256_set1_ps(beta)), v);
    }
    _mm256_storeu_ps(dst, v);
}
#endif

void d3d12_cpu_sgemm_worker(void* vctx, int tid, int nthreads) {
    CpuSgemmTask* p = (CpuSgemmTask*)vctx;
    int M = p->M, N = p->N, K = p->K;
    float alpha = p->alpha, beta = p->beta;
    int m0 = (M * tid) / nthreads;
    int m1 = (M * (tid + 1)) / nthreads;

    if (!p->ta && p->tb) {
        /* NT: L2-blocked (NB=48) + 3x3 register-blocked AVX1 */
        const int NB = 48;
        for (int nb = 0; nb < N; nb += NB) {
            int n_end = (nb + NB < N) ? (nb + NB) : N;
            int m = m0;
#if SIL_HAVE_X86_AVX1
            for (; m + 3 <= m1; m += 3) {
                const float* a0 = p->A + (size_t)m * K;
                const float* a1 = a0 + K;
                const float* a2 = a1 + K;
                float* c0 = p->C + (size_t)m * N;
                float* c1 = c0 + N;
                float* c2 = c1 + N;
                int n = nb;
                for (; n + 3 <= n_end; n += 3) {
                    const float* b0 = p->B + (size_t)n * K;
                    const float* b1 = b0 + K;
                    const float* b2 = b1 + K;
                    __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps(), s02 = _mm256_setzero_ps();
                    __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps(), s12 = _mm256_setzero_ps();
                    __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps(), s22 = _mm256_setzero_ps();
                    int k = 0;
                    for (; k + 8 <= K; k += 8) {
                        __m256 vb0 = _mm256_loadu_ps(b0 + k);
                        __m256 vb1 = _mm256_loadu_ps(b1 + k);
                        __m256 vb2 = _mm256_loadu_ps(b2 + k);
                        __m256 va0 = _mm256_loadu_ps(a0 + k);
                        s00 = _mm256_add_ps(s00, _mm256_mul_ps(va0, vb0));
                        s01 = _mm256_add_ps(s01, _mm256_mul_ps(va0, vb1));
                        s02 = _mm256_add_ps(s02, _mm256_mul_ps(va0, vb2));
                        __m256 va1 = _mm256_loadu_ps(a1 + k);
                        s10 = _mm256_add_ps(s10, _mm256_mul_ps(va1, vb0));
                        s11 = _mm256_add_ps(s11, _mm256_mul_ps(va1, vb1));
                        s12 = _mm256_add_ps(s12, _mm256_mul_ps(va1, vb2));
                        __m256 va2 = _mm256_loadu_ps(a2 + k);
                        s20 = _mm256_add_ps(s20, _mm256_mul_ps(va2, vb0));
                        s21 = _mm256_add_ps(s21, _mm256_mul_ps(va2, vb1));
                        s22 = _mm256_add_ps(s22, _mm256_mul_ps(va2, vb2));
                    }
                    float r00 = hsum256_ps_sgemm(s00), r01 = hsum256_ps_sgemm(s01), r02 = hsum256_ps_sgemm(s02);
                    float r10 = hsum256_ps_sgemm(s10), r11 = hsum256_ps_sgemm(s11), r12 = hsum256_ps_sgemm(s12);
                    float r20 = hsum256_ps_sgemm(s20), r21 = hsum256_ps_sgemm(s21), r22 = hsum256_ps_sgemm(s22);
                    for (; k < K; k++) {
                        float bv0 = b0[k], bv1 = b1[k], bv2 = b2[k];
                        r00 += a0[k] * bv0; r01 += a0[k] * bv1; r02 += a0[k] * bv2;
                        r10 += a1[k] * bv0; r11 += a1[k] * bv1; r12 += a1[k] * bv2;
                        r20 += a2[k] * bv0; r21 += a2[k] * bv1; r22 += a2[k] * bv2;
                    }
                    if (beta != 0.0f) {
                        c0[n] = beta * c0[n] + alpha * r00; c0[n+1] = beta * c0[n+1] + alpha * r01; c0[n+2] = beta * c0[n+2] + alpha * r02;
                        c1[n] = beta * c1[n] + alpha * r10; c1[n+1] = beta * c1[n+1] + alpha * r11; c1[n+2] = beta * c1[n+2] + alpha * r12;
                        c2[n] = beta * c2[n] + alpha * r20; c2[n+1] = beta * c2[n+1] + alpha * r21; c2[n+2] = beta * c2[n+2] + alpha * r22;
                    } else {
                        c0[n] = alpha * r00; c0[n+1] = alpha * r01; c0[n+2] = alpha * r02;
                        c1[n] = alpha * r10; c1[n+1] = alpha * r11; c1[n+2] = alpha * r12;
                        c2[n] = alpha * r20; c2[n+1] = alpha * r21; c2[n+2] = alpha * r22;
                    }
                }
                for (; n < n_end; n++) {
                    const float* b0 = p->B + (size_t)n * K;
                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps();
                    int k = 0;
                    for (; k + 8 <= K; k += 8) {
                        __m256 vb = _mm256_loadu_ps(b0 + k);
                        s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a0 + k), vb));
                        s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a1 + k), vb));
                        s2 = _mm256_add_ps(s2, _mm256_mul_ps(_mm256_loadu_ps(a2 + k), vb));
                    }
                    float r0 = hsum256_ps_sgemm(s0), r1 = hsum256_ps_sgemm(s1), r2 = hsum256_ps_sgemm(s2);
                    for (; k < K; k++) {
                        float bv = b0[k];
                        r0 += a0[k] * bv; r1 += a1[k] * bv; r2 += a2[k] * bv;
                    }
                    if (beta != 0.0f) {
                        c0[n] = beta * c0[n] + alpha * r0; c1[n] = beta * c1[n] + alpha * r1; c2[n] = beta * c2[n] + alpha * r2;
                    } else {
                        c0[n] = alpha * r0; c1[n] = alpha * r1; c2[n] = alpha * r2;
                    }
                }
            }
#endif
            for (; m < m1; m++) {
                const float* arow = p->A + (size_t)m * K;
                float* crow = p->C + (size_t)m * N;
                for (int n = nb; n < n_end; n++) {
                    const float* brow = p->B + (size_t)n * K;
                    float sum = 0.0f;
                    int k = 0;
#if SIL_HAVE_X86_AVX1
                    __m256 vsum = _mm256_setzero_ps();
                    for (; k + 8 <= K; k += 8) {
                        vsum = _mm256_add_ps(vsum, _mm256_mul_ps(_mm256_loadu_ps(arow + k), _mm256_loadu_ps(brow + k)));
                    }
                    sum = hsum256_ps_sgemm(vsum);
#endif
                    for (; k < K; k++) sum += arow[k] * brow[k];
                    crow[n] = (beta != 0.0f) ? (beta * crow[n] + alpha * sum) : (alpha * sum);
                }
            }
        }
    } else if (!p->ta && !p->tb) {
        /* NN: n-outer (16-col) + K-blocked (KB=256) */
        const int KB = 256;
        for (int kb = 0; kb < K; kb += KB) {
            int kend = (kb + KB < K) ? (kb + KB) : K;
            float beta_eff = (kb == 0) ? beta : 1.0f;
            int n = 0;
#if SIL_HAVE_X86_AVX1
            for (; n + 16 <= N; n += 16) {
                int m = m0;
                for (; m + 4 <= m1; m += 4) {
                    const float* a0 = p->A + (size_t)m * K;
                    const float* a1 = a0 + K;
                    const float* a2 = a1 + K;
                    const float* a3 = a2 + K;
                    float* c0 = p->C + (size_t)m * N + n;
                    float* c1 = c0 + N;
                    float* c2 = c1 + N;
                    float* c3 = c2 + N;
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                    for (int k = kb; k < kend; k++) {
                        const float* brow = p->B + (size_t)k * N + n;
                        __m256 vb0 = _mm256_loadu_ps(brow);
                        __m256 vb1 = _mm256_loadu_ps(brow + 8);
                        __m256 va0 = _mm256_set1_ps(a0[k]);
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(va0, vb0));
                        c01 = _mm256_add_ps(c01, _mm256_mul_ps(va0, vb1));
                        __m256 va1 = _mm256_set1_ps(a1[k]);
                        c10 = _mm256_add_ps(c10, _mm256_mul_ps(va1, vb0));
                        c11 = _mm256_add_ps(c11, _mm256_mul_ps(va1, vb1));
                        __m256 va2 = _mm256_set1_ps(a2[k]);
                        c20 = _mm256_add_ps(c20, _mm256_mul_ps(va2, vb0));
                        c21 = _mm256_add_ps(c21, _mm256_mul_ps(va2, vb1));
                        __m256 va3 = _mm256_set1_ps(a3[k]);
                        c30 = _mm256_add_ps(c30, _mm256_mul_ps(va3, vb0));
                        c31 = _mm256_add_ps(c31, _mm256_mul_ps(va3, vb1));
                    }
                    store_acc8(c0, c00, alpha, beta_eff); store_acc8(c0 + 8, c01, alpha, beta_eff);
                    store_acc8(c1, c10, alpha, beta_eff); store_acc8(c1 + 8, c11, alpha, beta_eff);
                    store_acc8(c2, c20, alpha, beta_eff); store_acc8(c2 + 8, c21, alpha, beta_eff);
                    store_acc8(c3, c30, alpha, beta_eff); store_acc8(c3 + 8, c31, alpha, beta_eff);
                }
                for (; m < m1; m++) {
                    const float* arow = p->A + (size_t)m * K;
                    float* crow = p->C + (size_t)m * N + n;
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    for (int k = kb; k < kend; k++) {
                        __m256 va = _mm256_set1_ps(arow[k]);
                        const float* brow = p->B + (size_t)k * N + n;
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(va, _mm256_loadu_ps(brow)));
                        c01 = _mm256_add_ps(c01, _mm256_mul_ps(va, _mm256_loadu_ps(brow + 8)));
                    }
                    store_acc8(crow, c00, alpha, beta_eff);
                    store_acc8(crow + 8, c01, alpha, beta_eff);
                }
            }
            for (; n + 8 <= N; n += 8) {
                for (int m = m0; m < m1; m++) {
                    const float* arow = p->A + (size_t)m * K;
                    float* crow = p->C + (size_t)m * N + n;
                    __m256 c00 = _mm256_setzero_ps();
                    for (int k = kb; k < kend; k++) {
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(_mm256_set1_ps(arow[k]), _mm256_loadu_ps(p->B + (size_t)k * N + n)));
                    }
                    store_acc8(crow, c00, alpha, beta_eff);
                }
            }
#endif
            for (; n < N; n++) {
                for (int m = m0; m < m1; m++) {
                    const float* arow = p->A + (size_t)m * K;
                    float* crow = p->C + (size_t)m * N + n;
                    float s = 0.0f;
                    for (int k = kb; k < kend; k++) s += arow[k] * p->B[(size_t)k * N + n];
                    *crow = (beta_eff != 0.0f) ? (beta_eff * (*crow) + alpha * s) : (alpha * s);
                }
            }
        }
    } else {
        /* TN: K-blocked (KB=256) A-panel pack + 4x16 register-blocked AVX1 */
        const int KB = 256;
        int m = m0;
#if SIL_HAVE_X86_AVX1
        for (; m + 4 <= m1; m += 4) {
            float* c0 = p->C + (size_t)m * N;
            float* c1 = c0 + N;
            float* c2 = c1 + N;
            float* c3 = c2 + N;
            for (int kb = 0; kb < K; kb += KB) {
                int klen = (kb + KB <= K) ? KB : (K - kb);
                float apack[256 * 4];
                for (int kk = 0; kk < klen; kk++) {
                    const float* ar = p->A + (size_t)(kb + kk) * M + m;
                    apack[kk * 4 + 0] = ar[0]; apack[kk * 4 + 1] = ar[1];
                    apack[kk * 4 + 2] = ar[2]; apack[kk * 4 + 3] = ar[3];
                }
                float beta_eff = (kb == 0) ? beta : 1.0f;
                int n = 0;
                for (; n + 16 <= N; n += 16) {
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                    for (int kk = 0; kk < klen; kk++) {
                        const float* brow = p->B + (size_t)(kb + kk) * N + n;
                        __m256 vb0 = _mm256_loadu_ps(brow);
                        __m256 vb1 = _mm256_loadu_ps(brow + 8);
                        const float* ap = apack + kk * 4;
                        __m256 va0 = _mm256_set1_ps(ap[0]);
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(va0, vb0));
                        c01 = _mm256_add_ps(c01, _mm256_mul_ps(va0, vb1));
                        __m256 va1 = _mm256_set1_ps(ap[1]);
                        c10 = _mm256_add_ps(c10, _mm256_mul_ps(va1, vb0));
                        c11 = _mm256_add_ps(c11, _mm256_mul_ps(va1, vb1));
                        __m256 va2 = _mm256_set1_ps(ap[2]);
                        c20 = _mm256_add_ps(c20, _mm256_mul_ps(va2, vb0));
                        c21 = _mm256_add_ps(c21, _mm256_mul_ps(va2, vb1));
                        __m256 va3 = _mm256_set1_ps(ap[3]);
                        c30 = _mm256_add_ps(c30, _mm256_mul_ps(va3, vb0));
                        c31 = _mm256_add_ps(c31, _mm256_mul_ps(va3, vb1));
                    }
                    store_acc8(c0 + n, c00, alpha, beta_eff); store_acc8(c0 + n + 8, c01, alpha, beta_eff);
                    store_acc8(c1 + n, c10, alpha, beta_eff); store_acc8(c1 + n + 8, c11, alpha, beta_eff);
                    store_acc8(c2 + n, c20, alpha, beta_eff); store_acc8(c2 + n + 8, c21, alpha, beta_eff);
                    store_acc8(c3 + n, c30, alpha, beta_eff); store_acc8(c3 + n + 8, c31, alpha, beta_eff);
                }
                for (; n + 8 <= N; n += 8) {
                    __m256 c00 = _mm256_setzero_ps(), c10 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c30 = _mm256_setzero_ps();
                    for (int kk = 0; kk < klen; kk++) {
                        __m256 vb0 = _mm256_loadu_ps(p->B + (size_t)(kb + kk) * N + n);
                        const float* ap = apack + kk * 4;
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(_mm256_set1_ps(ap[0]), vb0));
                        c10 = _mm256_add_ps(c10, _mm256_mul_ps(_mm256_set1_ps(ap[1]), vb0));
                        c20 = _mm256_add_ps(c20, _mm256_mul_ps(_mm256_set1_ps(ap[2]), vb0));
                        c30 = _mm256_add_ps(c30, _mm256_mul_ps(_mm256_set1_ps(ap[3]), vb0));
                    }
                    store_acc8(c0 + n, c00, alpha, beta_eff); store_acc8(c1 + n, c10, alpha, beta_eff);
                    store_acc8(c2 + n, c20, alpha, beta_eff); store_acc8(c3 + n, c30, alpha, beta_eff);
                }
                for (; n < N; n++) {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    for (int kk = 0; kk < klen; kk++) {
                        float bv = p->B[(size_t)(kb + kk) * N + n];
                        const float* ap = apack + kk * 4;
                        s0 += ap[0] * bv; s1 += ap[1] * bv; s2 += ap[2] * bv; s3 += ap[3] * bv;
                    }
                    c0[n] = (beta_eff != 0.0f) ? (beta_eff * c0[n] + alpha * s0) : (alpha * s0);
                    c1[n] = (beta_eff != 0.0f) ? (beta_eff * c1[n] + alpha * s1) : (alpha * s1);
                    c2[n] = (beta_eff != 0.0f) ? (beta_eff * c2[n] + alpha * s2) : (alpha * s2);
                    c3[n] = (beta_eff != 0.0f) ? (beta_eff * c3[n] + alpha * s3) : (alpha * s3);
                }
            }
        }
#endif
        for (; m < m1; m++) {
            float* crow = p->C + (size_t)m * N;
            for (int kb = 0; kb < K; kb += KB) {
                int klen = (kb + KB <= K) ? KB : (K - kb);
                float apack[256];
                for (int kk = 0; kk < klen; kk++) apack[kk] = p->A[(size_t)(kb + kk) * M + m];
                float beta_eff = (kb == 0) ? beta : 1.0f;
                int n = 0;
#if SIL_HAVE_X86_AVX1
                for (; n + 16 <= N; n += 16) {
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    for (int kk = 0; kk < klen; kk++) {
                        __m256 va = _mm256_set1_ps(apack[kk]);
                        const float* brow = p->B + (size_t)(kb + kk) * N + n;
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(va, _mm256_loadu_ps(brow)));
                        c01 = _mm256_add_ps(c01, _mm256_mul_ps(va, _mm256_loadu_ps(brow + 8)));
                    }
                    store_acc8(crow + n, c00, alpha, beta_eff);
                    store_acc8(crow + n + 8, c01, alpha, beta_eff);
                }
                for (; n + 8 <= N; n += 8) {
                    __m256 c00 = _mm256_setzero_ps();
                    for (int kk = 0; kk < klen; kk++) {
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(_mm256_set1_ps(apack[kk]), _mm256_loadu_ps(p->B + (size_t)(kb + kk) * N + n)));
                    }
                    store_acc8(crow + n, c00, alpha, beta_eff);
                }
#endif
                for (; n < N; n++) {
                    float s = 0.0f;
                    for (int kk = 0; kk < klen; kk++) s += apack[kk] * p->B[(size_t)(kb + kk) * N + n];
                    crow[n] = (beta_eff != 0.0f) ? (beta_eff * crow[n] + alpha * s) : (alpha * s);
                }
            }
        }
    }
}

void d3d12_cpu_sgemm(CpuTrainCtx* ct, int ta, int tb, int M, int N, int K,
                     const float* A, const float* B, float* C, float alpha, float beta) {
    double t0 = sil_now_sec();
    CpuSgemmTask t = { ta, tb, M, N, K, A, B, C, alpha, beta };
    d3d12_cpu_train_par(ct, d3d12_cpu_sgemm_worker, &t);
    ct->t_sgemm_ms += (sil_now_sec() - t0) * 1000.0;
}
