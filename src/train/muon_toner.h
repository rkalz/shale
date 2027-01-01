#ifndef SIL_MUON_TONER_H
#define SIL_MUON_TONER_H

/* Toner / MuonT: Improving Muon and AdamW with Input Geometry (arXiv:2612.47176)
 * Mohamadi, Wen, Wang, Li (TTIC / Stanford / UCSD, Dec 2026)
 *
 * Pure ISO C99 math prototype (C & C++ compatible, zero GPU/OS dependencies).
 * Preconditions Muon updates with running layer-input second moment S_in = E[x x^T]:
 *   U_pre = U * (S_in + eps*I)^(-alpha_in)
 *   O     = PolarExpress(U_pre, 5)
 *   Delta = O * (S_in + eps*I)^(-alpha_out)
 *   W    <- W - lr * wd * (W * (S_in + eps*I)^(+alpha_out)) - lr * ms * Delta
 * Decoupling alpha_in > alpha_out (official MuonT default: 1/2 and 1/8) reorients the update
 * stronger than it rescales output directions, matching mohamad-amin/Toner.
 */

#include "train/muon_asm.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline void sil_toner_update_cov(float* S_in, const float* X, uint32_t B, uint32_t N,
                                        float beta_s, int step) {
    if (!S_in || !X || B == 0u || N == 0u) return;
    float inv_b = 1.0f / (float)B;
    float use_b = (step <= 1) ? 0.0f : beta_s;
    float one_m = 1.0f - use_b;
    for (uint32_t r = 0u; r < N; r++) {
        for (uint32_t c = r; c < N; c++) {
            double acc = 0.0;
            for (uint32_t b = 0u; b < B; b++) {
                acc += (double)X[b * N + r] * (double)X[b * N + c];
            }
            float cur = (float)(acc * (double)inv_b);
            float v = use_b * S_in[r * N + c] + one_m * cur;
            S_in[r * N + c] = v;
            S_in[c * N + r] = v;
        }
    }
}

/* Classic cyclic Jacobi eigendecomposition for symmetric N x N matrix (row-major). */
static inline int sil_toner_sym_eigen(const float* S, float* eigvals, float* eigvecs,
                                      uint32_t N, uint32_t max_sweeps) {
    double* A = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
    double* V = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
    if (!A || !V) {
        free(A);
        free(V);
        return -1;
    }
    for (uint32_t r = 0u; r < N; r++) {
        for (uint32_t c = 0u; c < N; c++) {
            A[r * N + c] = 0.5 * ((double)S[r * N + c] + (double)S[c * N + r]);
            V[r * N + c] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (uint32_t sw = 0u; sw < max_sweeps; sw++) {
        double max_off = 0.0;
        for (uint32_t p = 0u; p < N; p++) {
            for (uint32_t q = p + 1u; q < N; q++) {
                double apq = A[p * N + q];
                double mag = fabs(apq);
                if (mag > max_off) max_off = mag;
                if (mag < 1e-13) continue;
                double app = A[p * N + p];
                double aqq = A[q * N + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double cs = 1.0 / sqrt(1.0 + t * t);
                double sn = t * cs;
                A[p * N + p] = app - t * apq;
                A[q * N + q] = aqq + t * apq;
                A[p * N + q] = 0.0;
                A[q * N + p] = 0.0;
                for (uint32_t k = 0u; k < N; k++) {
                    if (k == p || k == q) continue;
                    double akp = A[k * N + p];
                    double akq = A[k * N + q];
                    A[k * N + p] = cs * akp - sn * akq;
                    A[p * N + k] = A[k * N + p];
                    A[k * N + q] = sn * akp + cs * akq;
                    A[q * N + k] = A[k * N + q];
                }
                for (uint32_t k = 0u; k < N; k++) {
                    double vkp = V[k * N + p];
                    double vkq = V[k * N + q];
                    V[k * N + p] = cs * vkp - sn * vkq;
                    V[k * N + q] = sn * vkp + cs * vkq;
                }
            }
        }
        if (max_off < 1e-11) break;
    }
    for (uint32_t i = 0u; i < N; i++) {
        eigvals[i] = (float)A[i * N + i];
    }
    for (uint32_t i = 0u; i < N * N; i++) {
        eigvecs[i] = (float)V[i];
    }
    free(A);
    free(V);
    return 0;
}

static inline int sil_toner_mat_pow(const float* S, float* out, uint32_t N, float power, float eps) {
    if (fabsf(power) < 1e-9f) {
        for (uint32_t r = 0u; r < N; r++) {
            for (uint32_t c = 0u; c < N; c++) out[r * N + c] = (r == c) ? 1.0f : 0.0f;
        }
        return 0;
    }
    float* ev = (float*)malloc((size_t)N * sizeof(float));
    float* V  = (float*)malloc((size_t)N * (size_t)N * sizeof(float));
    float* pe = (float*)malloc((size_t)N * sizeof(float));
    if (!ev || !V || !pe) {
        free(ev); free(V); free(pe);
        return -1;
    }
    if (sil_toner_sym_eigen(S, ev, V, N, 64u) != 0) {
        free(ev); free(V); free(pe);
        return -1;
    }
    for (uint32_t k = 0u; k < N; k++) {
        double d = (double)ev[k] + (double)eps;
        if (d < (double)eps) d = (double)eps;
        pe[k] = (float)pow(d, (double)power);
    }
    for (uint32_t r = 0u; r < N; r++) {
        for (uint32_t c = r; c < N; c++) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < N; k++) {
                acc += (double)V[r * N + k] * (double)pe[k] * (double)V[c * N + k];
            }
            out[r * N + c] = (float)acc;
            out[c * N + r] = (float)acc;
        }
    }
    free(ev);
    free(V);
    free(pe);
    return 0;
}

static inline void sil_muon_toner_update_cpu(float* W, float* M_buf, const float* G, const float* S_in,
                                             uint32_t M, uint32_t N, float lr, float wd,
                                             float beta1, float alpha_in, float alpha_out, float eps) {
    uint32_t n = M * N;
    uint32_t n2 = N * N;
    float* U     = (float*)malloc((size_t)n * sizeof(float));
    float* Upre  = (float*)malloc((size_t)n * sizeof(float));
    float* Delta = (float*)malloc((size_t)n * sizeof(float));
    float* Pin   = (float*)malloc((size_t)n2 * sizeof(float));
    float* Pout  = (float*)malloc((size_t)n2 * sizeof(float));
    float* Swd   = (float*)malloc((size_t)n2 * sizeof(float));
    float* Wwd   = (float*)malloc((size_t)n * sizeof(float));
    if (!U || !Upre || !Delta || !Pin || !Pout || !Swd || !Wwd) {
        free(U); free(Upre); free(Delta); free(Pin); free(Pout); free(Swd); free(Wwd);
        return;
    }

    for (uint32_t i = 0u; i < n; i++) {
        float g = G[i];
        float m = beta1 * M_buf[i] + g;
        M_buf[i] = m;
        U[i] = g + beta1 * m;
    }

    if (S_in && (fabsf(alpha_in) > 1e-7f || fabsf(alpha_out) > 1e-7f)) {
        float* Shat = (float*)malloc((size_t)n2 * sizeof(float));
        if (!Shat) {
            free(U); free(Upre); free(Delta); free(Pin); free(Pout); free(Swd); free(Wwd);
            return;
        }
        double tr = 0.0;
        for (uint32_t i = 0u; i < N; i++) tr += (double)S_in[i * N + i];
        float mean_ev = (float)(tr / (double)N);
        float inv_ev = (mean_ev > 1e-12f) ? (1.0f / mean_ev) : 1.0f;
        for (uint32_t i = 0u; i < n2; i++) Shat[i] = S_in[i] * inv_ev;
        sil_toner_mat_pow(Shat, Pin,  N, -alpha_in,  eps);
        sil_toner_mat_pow(Shat, Pout, N, -alpha_out, eps);
        sil_toner_mat_pow(Shat, Swd,  N,  alpha_out, eps);
        free(Shat);
        sil_muon_asm_matmul(U, 0u, Pin, 0u, Upre, M, N, N);
    } else {
        memcpy(Upre, U, (size_t)n * sizeof(float));
        for (uint32_t r = 0u; r < N; r++) {
            for (uint32_t c = 0u; c < N; c++) {
                float id = (r == c) ? 1.0f : 0.0f;
                Pout[r * N + c] = id;
                Swd[r * N + c]  = id;
            }
        }
    }

    sil_muon_asm_polar_express_cpu(Upre, M, N, 5u);

    uint32_t max_dim = (M > N) ? M : N;
    uint32_t min_dim = (M < N) ? M : N;
    float base_ms = sqrtf((float)max_dim / (float)min_dim);
    if (fabsf(alpha_out) > 1e-7f && S_in) {
        sil_muon_asm_matmul(Upre, 0u, Pout, 0u, Delta, M, N, N);
        sil_muon_asm_matmul(W, 0u, Swd, 0u, Wwd, M, N, N);
    } else {
        memcpy(Delta, Upre, (size_t)n * sizeof(float));
        memcpy(Wwd, W, (size_t)n * sizeof(float));
    }

    float step_sc = lr * base_ms;
    float wd_sc = lr * wd;
    for (uint32_t i = 0u; i < n; i++) {
        W[i] -= wd_sc * Wwd[i] + step_sc * Delta[i];
    }

    free(U); free(Upre); free(Delta); free(Pin); free(Pout); free(Swd); free(Wwd);
}

static inline uint32_t sil_toner_lcg(uint32_t* s) {
    *s = (*s) * 1664525u + 1013904223u;
    return (*s);
}

static inline float sil_toner_rand_sym(uint32_t* s) {
    return ((float)(sil_toner_lcg(s) & 0xFFFFu) / 32767.5f) - 1.0f;
}

static inline float sil_toner_run_reg(const float* W_star, const float* Q_basis, const float* eig_sqrt,
                                      uint32_t M, uint32_t N, float alpha_in, float alpha_out,
                                      int steps, float lr, float* out_werr) {
    uint32_t B = 32u, n = M * N, n2 = N * N;
    float* W = (float*)calloc((size_t)n, sizeof(float));
    float* Mb = (float*)calloc((size_t)n, sizeof(float));
    float* S = (float*)calloc((size_t)n2, sizeof(float));
    float* X = (float*)malloc((size_t)B * (size_t)N * sizeof(float));
    float* E = (float*)malloc((size_t)B * (size_t)M * sizeof(float));
    float* G = (float*)malloc((size_t)n * sizeof(float));
    float* Z = (float*)malloc((size_t)N * sizeof(float));
    float loss = 0.0f;
    uint32_t rng = 0x51A170E1u;
    for (int st = 1; st <= steps; st++) {
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t k = 0u; k < N; k++) Z[k] = sil_toner_rand_sym(&rng) * 1.7320508f * eig_sqrt[k];
            for (uint32_t c = 0u; c < N; c++) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < N; k++) acc += (double)Q_basis[c * N + k] * (double)Z[k];
                X[b * N + c] = (float)acc;
            }
        }
        sil_toner_update_cov(S, X, B, N, 0.90f, st);
        double lsum = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t r = 0u; r < M; r++) {
                double acc = 0.0;
                for (uint32_t c = 0u; c < N; c++) acc += (double)(W[r * N + c] - W_star[r * N + c]) * (double)X[b * N + c];
                E[b * M + r] = (float)acc;
                lsum += acc * acc;
            }
        }
        loss = (float)(lsum / (double)(B * M));
        float inv_b = 1.0f / (float)B;
        for (uint32_t r = 0u; r < M; r++) {
            for (uint32_t c = 0u; c < N; c++) {
                double acc = 0.0;
                for (uint32_t b = 0u; b < B; b++) acc += (double)E[b * M + r] * (double)X[b * N + c];
                G[r * N + c] = (float)(acc * (double)inv_b);
            }
        }
        float lr_t = lr * 0.5f * (1.0f + cosf(3.14159265f * (float)(st - 1) / (float)steps));
        sil_muon_toner_update_cpu(W, Mb, G, S, M, N, lr_t, 0.0f, 0.85f, alpha_in, alpha_out, 1e-3f);
    }
    double pop = 0.0, werr = 0.0;
    for (uint32_t r = 0u; r < M; r++) {
        for (uint32_t c = 0u; c < N; c++) {
            double df = (double)(W[r * N + c] - W_star[r * N + c]);
            werr += df * df;
        }
        for (uint32_t k = 0u; k < N; k++) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < N; c++) acc += (double)(W[r * N + c] - W_star[r * N + c]) * (double)Q_basis[c * N + k];
            double wv = acc * (double)eig_sqrt[k];
            pop += wv * wv;
        }
    }
    if (out_werr) *out_werr = (float)(werr / (double)n);
    loss = (float)(pop / (double)M);
    free(W); free(Mb); free(S); free(X); free(E); free(G); free(Z);
    return loss;
}

static inline int sil_muon_toner_run_ablation_test(int verbose) {
    const uint32_t N = 16u, M = 16u;
    uint32_t rng = 0xC0FFEE17u;
    int fail = 0;

    /* Build random orthonormal basis Q via Gram-Schmidt */
    float Q[256], S_aniso[256], Pneg[256], Ppos[256], Prod[256], eig_sq[16];
    for (uint32_t i = 0u; i < N * N; i++) Q[i] = sil_toner_rand_sym(&rng);
    for (uint32_t k = 0u; k < N; k++) {
        for (uint32_t j = 0u; j < k; j++) {
            double dot = 0.0;
            for (uint32_t r = 0u; r < N; r++) dot += (double)Q[r * N + k] * (double)Q[r * N + j];
            for (uint32_t r = 0u; r < N; r++) Q[r * N + k] -= (float)(dot * (double)Q[r * N + j]);
        }
        double nrm = 0.0;
        for (uint32_t r = 0u; r < N; r++) nrm += (double)Q[r * N + k] * (double)Q[r * N + k];
        float inv = 1.0f / (float)sqrt(nrm + 1e-12);
        for (uint32_t r = 0u; r < N; r++) Q[r * N + k] *= inv;
        /* Realistic Transformer outlier-channel anisotropy: 2 outliers (25.0) + 14 bulk (0.05), cond=500:1 */
        eig_sq[k] = (k < 2u) ? 5.0f : 0.2236068f;
    }
    for (uint32_t r = 0u; r < N; r++) {
        for (uint32_t c = 0u; c < N; c++) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < N; k++) {
                double ev = (double)eig_sq[k] * (double)eig_sq[k];
                acc += (double)Q[r * N + k] * ev * (double)Q[c * N + k];
            }
            S_aniso[r * N + c] = (float)acc;
        }
    }

    /* 1. Matrix fractional-power inverse check */
    sil_toner_mat_pow(S_aniso, Pneg, N, -0.5f, 1e-4f);
    sil_toner_mat_pow(S_aniso, Ppos, N,  0.5f, 1e-4f);
    sil_muon_asm_matmul(Pneg, 0u, Ppos, 0u, Prod, N, N, N);
    float max_inv_err = 0.0f;
    for (uint32_t r = 0u; r < N; r++) {
        for (uint32_t c = 0u; c < N; c++) {
            float e = fabsf(Prod[r * N + c] - ((r == c) ? 1.0f : 0.0f));
            if (e > max_inv_err) max_inv_err = e;
        }
    }
    int ok1 = (max_inv_err < 1e-4f);
    if (!ok1) fail = 1;
    if (verbose) printf("  [%s] mat_pow S^-0.5 * S^+0.5 == I        | max_err=%.2e\n", ok1 ? "PASS" : "FAIL", max_inv_err);

    /* 2. Isotropic parity check (S = I => MuonT == Base Muon) */
    float I16[256], W0[256], W1[256], M0[256], M1[256], G0[256];
    for (uint32_t r = 0u; r < N; r++) for (uint32_t c = 0u; c < N; c++) I16[r * N + c] = (r == c) ? 1.0f : 0.0f;
    for (uint32_t i = 0u; i < N * N; i++) {
        W0[i] = W1[i] = sil_toner_rand_sym(&rng) * 0.5f;
        M0[i] = M1[i] = 0.0f;
        G0[i] = sil_toner_rand_sym(&rng);
    }
    sil_muon_toner_update_cpu(W0, M0, G0, I16, M, N, 0.02f, 0.01f, 0.85f, 0.0f, 0.0f, 0.0f);
    sil_muon_toner_update_cpu(W1, M1, G0, I16, M, N, 0.02f, 0.01f, 0.85f, 0.50f, 0.25f, 0.0f);
    float max_iso_err = 0.0f;
    for (uint32_t i = 0u; i < N * N; i++) {
        float e = fabsf(W0[i] - W1[i]);
        if (e > max_iso_err) max_iso_err = e;
    }
    int ok2 = (max_iso_err < 1e-5f);
    if (!ok2) fail = 1;
    if (verbose) printf("  [%s] isotropic parity (S=I -> Muon)      | max_err=%.2e\n", ok2 ? "PASS" : "FAIL", max_iso_err);

    /* 3. Compute-matched anisotropic regression ablation (50 steps, 500:1 outlier anisotropy, cosine LR) */
    float W_star[256], w_base = 0.0f, w_coup = 0.0f, w_deco = 0.0f;
    for (uint32_t i = 0u; i < N * N; i++) W_star[i] = sil_toner_rand_sym(&rng) * 0.25f;
    float l_base = sil_toner_run_reg(W_star, Q, eig_sq, M, N, 0.00f, 0.000f, 50, 0.10f, &w_base);
    float l_coup = sil_toner_run_reg(W_star, Q, eig_sq, M, N, 0.25f, 0.250f, 50, 0.10f, &w_coup);
    float l_deco = sil_toner_run_reg(W_star, Q, eig_sq, M, N, 0.50f, 0.125f, 50, 0.10f, &w_deco);
    int ok3 = (l_deco < l_base * 0.85f && w_deco < w_base * 0.85f);
    if (!ok3) fail = 1;
    if (verbose) {
        printf("  [%s] outlier 50-step pop-MSE (1/2,1/8)  | base=%.2e coupled=%.2e decoupled=%.2e (%.2fx) | werr=%.2e/%.2e/%.2e\n",
               ok3 ? "PASS" : "FAIL", l_base, l_coup, l_deco, l_base / (l_deco + 1e-12f), w_base, w_coup, w_deco);
        printf("[SELF-TEST-TONER] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    }
    return fail;
}

#ifdef __cplusplus
}
#endif

#endif /* SIL_MUON_TONER_H */
