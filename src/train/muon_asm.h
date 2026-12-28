#ifndef SIL_MUON_ASM_H
#define SIL_MUON_ASM_H

/* Angle-Scheduled Muon (ASM, arXiv:2612.34357, Huang et al., ICLR 2027)
 *
 * Pure ISO C99 math helper (C & C++ compatible, zero GPU/OS dependencies).
 * Replaces implicit decay in Muon/NorMuon caused by growing weight norms ||W||_F:
 *   ms_eff = asm_scale * (||W||_F / ||O||_F)
 * so the update Frobenius norm tracks a prescribed fraction of ||W||_F:
 *   ||lr * ms_eff * O||_F / ||W||_F = lr * asm_scale.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline float sil_muon_asm_scale_factor(float w_norm, float o_norm,
                                              float asm_scale, float fallback_ms) {
    if (asm_scale > 0.0f && w_norm > 1e-8f && o_norm > 1e-8f) {
        return asm_scale * (w_norm / o_norm);
    }
    return fallback_ms;
}

static inline float sil_muon_asm_frob_norm(const float* a, uint32_t n) {
    double ss = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double v = (double)a[i];
        ss += v * v;
    }
    return (float)sqrt(ss);
}

static inline void sil_muon_asm_matmul(const float* A, uint32_t trans_a,
                                       const float* B, uint32_t trans_b,
                                       float* C, uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t r = 0u; r < M; r++) {
        for (uint32_t c = 0u; c < N; c++) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                double av = trans_a ? (double)A[k * M + r] : (double)A[r * K + k];
                double bv = trans_b ? (double)B[c * K + k] : (double)B[k * N + c];
                acc += av * bv;
            }
            C[r * N + c] = (float)acc;
        }
    }
}

static inline void sil_muon_asm_polar_express_cpu(float* X, uint32_t M, uint32_t N, uint32_t iters) {
    static const float pe_c[5][3] = {
        { 8.2872120f / 1.01f, -23.5958865f / 1.030301f, 17.3003873f / 1.05101005f },
        { 4.1070591f / 1.01f,  -2.9478499f / 1.030301f,  0.5448431f / 1.05101005f },
        { 3.9486909f / 1.01f,  -2.9089021f / 1.030301f,  0.5518191f / 1.05101005f },
        { 3.3184197f / 1.01f,  -2.4884880f / 1.030301f,  0.5100489f / 1.05101005f },
        { 2.3006520f,          -1.6689040f,              0.4188073f }
    };
    uint32_t n = M * N;
    uint32_t gdim = (M <= N) ? M : N;
    uint32_t g2 = gdim * gdim;
    if (iters < 1u) iters = 1u;
    if (iters > 5u) iters = 5u;

    float fn = sil_muon_asm_frob_norm(X, n);
    float inv = 1.0f / (1.02f * fn + 1e-7f);
    for (uint32_t i = 0u; i < n; i++) X[i] *= inv;

    float* A = (float*)malloc((size_t)g2 * sizeof(float));
    float* A2 = (float*)malloc((size_t)g2 * sizeof(float));
    float* B = (float*)malloc((size_t)g2 * sizeof(float));
    float* X2 = (float*)malloc((size_t)n * sizeof(float));
    if (!A || !A2 || !B || !X2) {
        free(A); free(A2); free(B); free(X2);
        return;
    }

    for (uint32_t k = 0u; k < iters; k++) {
        float ca = pe_c[k][0], cb = pe_c[k][1], cc = pe_c[k][2];
        if (M <= N) {
            sil_muon_asm_matmul(X, 0u, X, 1u, A, M, M, N);
            sil_muon_asm_matmul(A, 0u, A, 0u, A2, M, M, M);
            for (uint32_t i = 0u; i < g2; i++) B[i] = cb * A[i] + cc * A2[i];
            sil_muon_asm_matmul(B, 0u, X, 0u, X2, M, N, M);
        } else {
            sil_muon_asm_matmul(X, 1u, X, 0u, A, N, N, M);
            sil_muon_asm_matmul(A, 0u, A, 0u, A2, N, N, N);
            for (uint32_t i = 0u; i < g2; i++) B[i] = cb * A[i] + cc * A2[i];
            sil_muon_asm_matmul(X, 0u, B, 0u, X2, M, N, N);
        }
        for (uint32_t i = 0u; i < n; i++) X[i] = ca * X[i] + X2[i];
    }

    free(A); free(A2); free(B); free(X2);
}

static inline void sil_muon_asm_update_cpu(float* W, float* M_buf, float* V_row,
                                           const float* G, uint32_t M, uint32_t N,
                                           float lr, float wd, float beta1, float beta2,
                                           float bc2, int use_nm, float asm_scale) {
    uint32_t n = M * N;
    uint32_t max_dim = (M > N) ? M : N;
    float* O = (float*)malloc((size_t)n * sizeof(float));
    if (!O) return;

    for (uint32_t i = 0u; i < n; i++) {
        float g = G[i];
        float m = beta1 * M_buf[i] + g;
        M_buf[i] = m;
        O[i] = g + beta1 * m;
    }

    sil_muon_asm_polar_express_cpu(O, M, N, 5u);

    float w_norm = sil_muon_asm_frob_norm(W, n);
    float o_norm = sil_muon_asm_frob_norm(O, n);
    float ms = 0.2f * sqrtf((float)max_dim);
    float ms_eff = sil_muon_asm_scale_factor(w_norm, o_norm, asm_scale, ms);
    float bc2_eff = (bc2 > 1e-6f) ? bc2 : 1.0f;
    float rms_ref = 1.0f / sqrtf((float)max_dim);
    float decay = 1.0f - lr * wd;

    for (uint32_t r = 0u; r < M; r++) {
        uint32_t base = r * N;
        float scale_r = ms_eff;
        if (use_nm && V_row) {
            double ss = 0.0;
            for (uint32_t c = 0u; c < N; c++) {
                double ov = (double)O[base + c];
                ss += ov * ov;
            }
            float row_ms = (float)(ss / (double)N);
            float vr = beta2 * V_row[r] + (1.0f - beta2) * row_ms;
            V_row[r] = vr;
            float vr_hat = vr / bc2_eff;
            float ratio = rms_ref / (sqrtf(vr_hat > 0.0f ? vr_hat : 0.0f) + 1e-6f);
            if (ratio < 0.25f) ratio = 0.25f;
            if (ratio > 2.0f) ratio = 2.0f;
            scale_r = ms_eff * ratio;
        }
        for (uint32_t c = 0u; c < N; c++) {
            float w = W[base + c];
            float u = O[base + c] * scale_r;
            W[base + c] = w * decay - lr * u;
        }
    }

    free(O);
}

static inline uint32_t sil_muon_asm_rng_next(uint32_t* st) {
    uint32_t x = *st;
    if (x == 0u) x = 0x9E3779B9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static inline float sil_muon_asm_rng_signed(uint32_t* st, float amp) {
    float u = ((float)(sil_muon_asm_rng_next(st) & 0xFFFFFFu) / (float)0x800000u) - 1.0f;
    return u * amp;
}

static inline int sil_muon_asm_all_finite(const float* a, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static inline float sil_muon_asm_mse(const float* W, const float* W_star, uint32_t n) {
    double ss = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double d = (double)W[i] - (double)W_star[i];
        ss += d * d;
    }
    return (float)(0.5 * ss / (double)n);
}

static inline int sil_muon_asm_run_ablation_test(int verbose) {
    int fails = 0;

    /* 1. Exact angular-step invariance across 1x, 4x, 16x weight norm scales */
    {
        const uint32_t M = 8u, N = 16u, n = M * N;
        const float scales[3] = { 1.0f, 4.0f, 16.0f };
        const float lr = 0.002f, asm_sc = 10.0f;
        const float target_theta = lr * asm_sc;
        float W0[128], G[128], W_asm[128], W_muon[128], M_buf[128];
        uint32_t rng = 261234u;
        for (uint32_t i = 0u; i < n; i++) {
            W0[i] = sil_muon_asm_rng_signed(&rng, 0.25f);
            G[i] = sil_muon_asm_rng_signed(&rng, 0.5f);
        }
        float ratios_asm[3] = {0}, ratios_muon[3] = {0};
        int inv_ok = 1;
        for (int s = 0; s < 3; s++) {
            for (uint32_t i = 0u; i < n; i++) {
                W_asm[i] = W0[i] * scales[s];
                W_muon[i] = W0[i] * scales[s];
                M_buf[i] = 0.0f;
            }
            float wn = sil_muon_asm_frob_norm(W_asm, n);
            sil_muon_asm_update_cpu(W_asm, M_buf, NULL, G, M, N, lr, 0.0f, 0.95f, 0.95f, 1.0f, 0, asm_sc);
            float d_asm[128];
            for (uint32_t i = 0u; i < n; i++) d_asm[i] = W_asm[i] - W0[i] * scales[s];
            ratios_asm[s] = sil_muon_asm_frob_norm(d_asm, n) / wn;

            for (uint32_t i = 0u; i < n; i++) M_buf[i] = 0.0f;
            sil_muon_asm_update_cpu(W_muon, M_buf, NULL, G, M, N, lr, 0.0f, 0.95f, 0.95f, 1.0f, 0, 0.0f);
            float d_m[128];
            for (uint32_t i = 0u; i < n; i++) d_m[i] = W_muon[i] - W0[i] * scales[s];
            ratios_muon[s] = sil_muon_asm_frob_norm(d_m, n) / wn;

            if (fabsf(ratios_asm[s] - target_theta) > 1e-4f) inv_ok = 0;
        }
        if (!(ratios_muon[0] > 3.0f * ratios_muon[1] && ratios_muon[1] > 3.0f * ratios_muon[2])) {
            inv_ok = 0;
        }
        if (verbose) {
            printf("  [%s] Angular invariance | target=%.5f | ASM=[%.5f, %.5f, %.5f] | Muon=[%.5f, %.5f, %.5f]\n",
                   inv_ok ? "PASS" : "FAIL", target_theta,
                   ratios_asm[0], ratios_asm[1], ratios_asm[2],
                   ratios_muon[0], ratios_muon[1], ratios_muon[2]);
        }
        if (!inv_ok) fails++;
    }

    /* 2. Degenerate zero-gradient and zero-weight safety */
    {
        const uint32_t M = 8u, N = 16u, n = M * N;
        float W[128], Mb[128], V[8], G[128];
        for (uint32_t i = 0u; i < n; i++) { W[i] = 0.0f; Mb[i] = 0.0f; G[i] = 0.0f; }
        for (uint32_t r = 0u; r < M; r++) V[r] = 0.0f;
        sil_muon_asm_update_cpu(W, Mb, V, G, M, N, 0.002f, 0.01f, 0.95f, 0.95f, 0.05f, 1, 10.0f);
        int z_ok = sil_muon_asm_all_finite(W, n) && sil_muon_asm_all_finite(Mb, n) && sil_muon_asm_all_finite(V, M);
        for (uint32_t i = 0u; i < n; i++) G[i] = (i % 3u == 0u) ? 0.1f : -0.1f;
        sil_muon_asm_update_cpu(W, Mb, V, G, M, N, 0.002f, 0.01f, 0.95f, 0.95f, 0.0975f, 1, 10.0f);
        z_ok = z_ok && sil_muon_asm_all_finite(W, n) && sil_muon_asm_all_finite(V, M);
        if (verbose) {
            printf("  [%s] Zero-weight / zero-grad finite guard\n", z_ok ? "PASS" : "FAIL");
        }
        if (!z_ok) fails++;
    }

    /* 3. Growing-norm convergence ablation (6x target norm expansion) */
    {
        const uint32_t M = 8u, N = 8u, n = M * N;
        const float lr = 0.01f;
        const int iters = 160;
        float W0[64], W_star[64], W_m[64], W_a[64], Mb_m[64], Mb_a[64], G[64];
        uint32_t rng = 771122u;
        for (uint32_t i = 0u; i < n; i++) {
            W0[i] = sil_muon_asm_rng_signed(&rng, 0.2f);
            W_star[i] = W0[i] * 6.0f + sil_muon_asm_rng_signed(&rng, 0.4f);
            W_m[i] = W0[i];
            W_a[i] = W0[i];
            Mb_m[i] = 0.0f;
            Mb_a[i] = 0.0f;
        }
        float w0_rms = sil_muon_asm_frob_norm(W0, n) / sqrtf((float)n);
        float asm_sc = 0.2f / (w0_rms > 1e-6f ? w0_rms : 1.0f);
        for (int it = 0; it < iters; it++) {
            for (uint32_t i = 0u; i < n; i++) G[i] = W_m[i] - W_star[i];
            sil_muon_asm_update_cpu(W_m, Mb_m, NULL, G, M, N, lr, 0.0f, 0.90f, 0.95f, 1.0f, 0, 0.0f);
            for (uint32_t i = 0u; i < n; i++) G[i] = W_a[i] - W_star[i];
            sil_muon_asm_update_cpu(W_a, Mb_a, NULL, G, M, N, lr, 0.0f, 0.90f, 0.95f, 1.0f, 0, asm_sc);
        }
        float mse_m = sil_muon_asm_mse(W_m, W_star, n);
        float mse_a = sil_muon_asm_mse(W_a, W_star, n);
        int conv_ok = isfinite(mse_m) && isfinite(mse_a) && (mse_a * 2.0f < mse_m);
        if (verbose) {
            printf("  [%s] Growing-norm MSE (%d iters) | Muon=%.6f | ASM=%.6f (%.2fx lower)\n",
                   conv_ok ? "PASS" : "FAIL", iters, mse_m, mse_a, mse_a > 1e-12f ? (mse_m / mse_a) : 0.0f);
        }
        if (!conv_ok) fails++;
    }

    /* 4. NorMuon + ASM stability check */
    {
        const uint32_t M = 8u, N = 16u, n = M * N;
        float W[128], W_star[128], Mb[128], V[8], G[128];
        uint32_t rng = 314159u;
        for (uint32_t i = 0u; i < n; i++) {
            W[i] = sil_muon_asm_rng_signed(&rng, 0.25f);
            W_star[i] = sil_muon_asm_rng_signed(&rng, 0.8f);
            Mb[i] = 0.0f;
        }
        for (uint32_t r = 0u; r < M; r++) V[r] = 0.0f;
        float loss0 = sil_muon_asm_mse(W, W_star, n);
        for (int it = 1; it <= 40; it++) {
            for (uint32_t i = 0u; i < n; i++) G[i] = W[i] - W_star[i];
            float bc2 = 1.0f - powf(0.95f, (float)it);
            sil_muon_asm_update_cpu(W, Mb, V, G, M, N, 0.005f, 0.01f, 0.90f, 0.95f, bc2, 1, 10.0f);
        }
        float loss1 = sil_muon_asm_mse(W, W_star, n);
        int nm_ok = sil_muon_asm_all_finite(W, n) && sil_muon_asm_all_finite(V, M) && (loss1 < loss0 * 0.25f);
        if (verbose) {
            printf("  [%s] NorMuon+ASM stability (40 iters) | loss %.6f -> %.6f\n",
                   nm_ok ? "PASS" : "FAIL", loss0, loss1);
        }
        if (!nm_ok) fails++;
    }

    return fails;
}

#ifdef __cplusplus
}
#endif

#endif
