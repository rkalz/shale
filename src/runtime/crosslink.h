#ifndef SIL_CROSSLINK_H
#define SIL_CROSSLINK_H

/* Skydive Duo CrossLink (arXiv:2612.27098)
 *
 * Pure ISO C99 header-only prototype (C & C++ compatible, zero external deps).
 * Bridges an auxiliary modality encoder's hidden states onto a 100% frozen
 * T158 MoE text backbone via layer-wise low-rank additive gated adapters:
 *   h_text += alpha * (B @ silu(A @ rmsnorm(h_aux)))
 * Zero-init on B (or active=0) guarantees bit-exact 0.0 text-path drift. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int    d_model;
    int    d_aux;
    int    rank;
    float  alpha;
    float* rms_w;  /* [d_aux] */
    float* A;      /* [rank * d_aux] */
    float* B;      /* [d_model * rank] */
} SilCrossLinkLayer;

typedef struct {
    int                n_layers;
    int                active;
    SilCrossLinkLayer* layers;
} SilCrossLinkBridge;

static inline uint64_t sil_crosslink_layer_params(int d_model, int d_aux, int rank) {
    if (d_model <= 0 || d_aux <= 0 || rank <= 0) return 0ULL;
    return (uint64_t)d_aux + (uint64_t)rank * (uint64_t)d_aux + (uint64_t)d_model * (uint64_t)rank;
}

static inline uint64_t sil_crosslink_param_count(int n_layers, int d_model, int d_aux, int rank) {
    return (uint64_t)(n_layers > 0 ? n_layers : 0) * sil_crosslink_layer_params(d_model, d_aux, rank);
}

static inline float sil_crosslink_silu(float x) {
    if (x < -20.0f) return 0.0f;
    if (x > 20.0f) return x;
    return x / (1.0f + expf(-x));
}

static inline int sil_crosslink_init_layer(SilCrossLinkLayer* cl, int d_model, int d_aux, int rank,
                                           float alpha, uint32_t seed) {
    if (!cl || d_model <= 0 || d_aux <= 0 || rank <= 0) return -1;
    memset(cl, 0, sizeof(*cl));
    cl->d_model = d_model;
    cl->d_aux = d_aux;
    cl->rank = rank;
    cl->alpha = alpha;
    cl->rms_w = (float*)malloc((size_t)d_aux * sizeof(float));
    cl->A = (float*)calloc((size_t)rank * (size_t)d_aux, sizeof(float));
    cl->B = (float*)calloc((size_t)d_model * (size_t)rank, sizeof(float));
    if (!cl->rms_w || !cl->A || !cl->B) {
        free(cl->rms_w); free(cl->A); free(cl->B);
        memset(cl, 0, sizeof(*cl));
        return -1;
    }
    for (int i = 0; i < d_aux; i++) cl->rms_w[i] = 1.0f;
    uint32_t st = seed ? seed : 261227098u;
    float sc = 1.0f / sqrtf((float)d_aux);
    for (int i = 0; i < rank * d_aux; i++) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        float u = (float)(st & 0xFFFFu) / 32767.5f - 1.0f;
        cl->A[i] = u * sc;
    }
    /* B intentionally zero-initialized for exact zero text-path drift at init */
    return 0;
}

static inline void sil_crosslink_free_layer(SilCrossLinkLayer* cl) {
    if (!cl) return;
    free(cl->rms_w); free(cl->A); free(cl->B);
    memset(cl, 0, sizeof(*cl));
}

/* Additive low-rank bridge: h_text += alpha * (B @ silu(A @ rmsnorm(h_aux))).
 * Guaranteed no-op when h_aux == NULL or alpha == 0 or B is all zeros. */
static inline void sil_crosslink_apply_layer(const SilCrossLinkLayer* cl, const float* h_aux,
                                             float* h_text_io) {
    if (!cl || !h_aux || !h_text_io || cl->alpha == 0.0f) return;
    int dm = cl->d_model, da = cl->d_aux, r = cl->rank;
    float norm_buf[512];
    float lat_buf[128];
    float* xn = (da <= 512) ? norm_buf : (float*)malloc((size_t)da * sizeof(float));
    float* z  = (r <= 128) ? lat_buf  : (float*)malloc((size_t)r * sizeof(float));
    if (!xn || !z) {
        if (xn != norm_buf) free(xn);
        if (z != lat_buf) free(z);
        return;
    }
    double ss = 0.0;
    for (int j = 0; j < da; j++) ss += (double)h_aux[j] * (double)h_aux[j];
    float inv = 1.0f / sqrtf((float)(ss / (double)da) + 1e-5f);
    for (int j = 0; j < da; j++) xn[j] = h_aux[j] * inv * cl->rms_w[j];
    for (int k = 0; k < r; k++) {
        const float* ar = cl->A + (size_t)k * (size_t)da;
        double acc = 0.0;
        for (int j = 0; j < da; j++) acc += (double)ar[j] * (double)xn[j];
        z[k] = sil_crosslink_silu((float)acc);
    }
    float alpha = cl->alpha;
    for (int i = 0; i < dm; i++) {
        const float* br = cl->B + (size_t)i * (size_t)r;
        double acc = 0.0;
        for (int k = 0; k < r; k++) acc += (double)br[k] * (double)z[k];
        h_text_io[i] += alpha * (float)acc;
    }
    if (xn != norm_buf) free(xn);
    if (z != lat_buf) free(z);
}

static inline void sil_crosslink_apply(const SilCrossLinkBridge* br, int layer_idx,
                                       const float* h_aux, float* h_text_io) {
    if (!br || !br->active || !h_aux || layer_idx < 0 || layer_idx >= br->n_layers) return;
    sil_crosslink_apply_layer(&br->layers[layer_idx], h_aux, h_text_io);
}

static inline int sil_crosslink_run_ablation_test(int verbose) {
    enum { D = 16, R = 4, L = 2, N = 64, EPOCHS = 60 };
    int fail = 0;

    /* 1. Parameter budget check vs Shale 1.5B MoE backbone (1.5B params, L=24, d=1024, r=16) */
    uint64_t p_15b = sil_crosslink_param_count(24, 1024, 1024, 16);
    double pct_15b = 100.0 * (double)p_15b / 1.5e9;
    int budget_ok = (pct_15b > 0.0 && pct_15b < 1.0);
    if (!budget_ok) fail = 1;
    if (verbose) {
        printf("  [%s] 1.5B CrossLink param overhead    | %llu params (%.3f%% of 1.5B, <1%%)\n",
               budget_ok ? "PASS" : "FAIL", (unsigned long long)p_15b, pct_15b);
    }

    /* 2. Zero-init & inactive text-only drift check */
    SilCrossLinkLayer cl[L];
    if (sil_crosslink_init_layer(&cl[0], D, D, R, 1.0f, 11u) != 0 ||
        sil_crosslink_init_layer(&cl[1], D, D, R, 1.0f, 22u) != 0) {
        return 1;
    }
    SilCrossLinkBridge br = { L, 1, cl };
    float base_h[D], test_h[D], aux_h[D];
    for (int i = 0; i < D; i++) {
        base_h[i] = 0.1f * (float)(i - 7);
        test_h[i] = base_h[i];
        aux_h[i] = (i & 1) ? 1.5f : -1.2f;
    }
    sil_crosslink_apply(&br, 0, aux_h, test_h);
    sil_crosslink_apply(&br, 1, aux_h, test_h);
    float max_drift_init = 0.0f;
    for (int i = 0; i < D; i++) {
        float d = fabsf(test_h[i] - base_h[i]);
        if (d > max_drift_init) max_drift_init = d;
    }
    int init_ok = (max_drift_init == 0.0f);
    if (!init_ok) fail = 1;
    if (verbose) {
        printf("  [%s] zero-init B text-path drift     | max_err=%.8f\n",
               init_ok ? "PASS" : "FAIL", max_drift_init);
    }

    /* 3. Frozen-backbone training test: train only B while backbone & text-only path stay frozen */
    float xs[N][D], x_aux[N][D], target_w[D];
    int ys[N];
    uint32_t rng = 424242u;
    for (int i = 0; i < D; i++) target_w[i] = (i < 4) ? 1.0f : ((i < 8) ? -1.0f : 0.0f);
    for (int n = 0; n < N; n++) {
        int cls = n & 1;
        ys[n] = cls;
        for (int i = 0; i < D; i++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            float nz = ((float)(rng & 0xFFFFu) / 32767.5f - 1.0f) * 0.15f;
            xs[n][i] = nz;
            x_aux[n][i] = (cls ? 0.8f : -0.8f) * target_w[i] + nz;
        }
    }
    float lr = 0.08f;
    for (int ep = 0; ep < EPOCHS; ep++) {
        for (int n = 0; n < N; n++) {
            float xn[D], z[R], h[D];
            double ss = 0.0;
            for (int j = 0; j < D; j++) ss += (double)x_aux[n][j] * (double)x_aux[n][j];
            float inv = 1.0f / sqrtf((float)(ss / (double)D) + 1e-5f);
            for (int j = 0; j < D; j++) xn[j] = x_aux[n][j] * inv;
            for (int k = 0; k < R; k++) {
                double acc = 0.0;
                for (int j = 0; j < D; j++) acc += (double)cl[0].A[k * D + j] * (double)xn[j];
                z[k] = sil_crosslink_silu((float)acc);
            }
            memcpy(h, xs[n], sizeof(h));
            sil_crosslink_apply_layer(&cl[0], x_aux[n], h);
            float logit = 0.0f;
            for (int i = 0; i < D; i++) logit += target_w[i] * h[i];
            float p = (logit < -20.0f) ? 0.0f : ((logit > 20.0f) ? 1.0f : 1.0f / (1.0f + expf(-logit)));
            float err = p - (float)ys[n];
            for (int i = 0; i < D; i++) {
                float gi = err * target_w[i];
                for (int k = 0; k < R; k++) cl[0].B[i * R + k] -= lr * gi * z[k];
            }
        }
    }
    int correct = 0;
    for (int n = 0; n < N; n++) {
        float h[D];
        memcpy(h, xs[n], sizeof(h));
        sil_crosslink_apply_layer(&cl[0], x_aux[n], h);
        float logit = 0.0f;
        for (int i = 0; i < D; i++) logit += target_w[i] * h[i];
        int pred = (logit >= 0.0f) ? 1 : 0;
        if (pred == ys[n]) correct++;
    }
    /* Verify inactive bridge STILL has bit-exact 0.0 text-only drift after training B */
    br.active = 0;
    memcpy(test_h, base_h, sizeof(base_h));
    sil_crosslink_apply(&br, 0, aux_h, test_h);
    float max_drift_off = 0.0f;
    for (int i = 0; i < D; i++) {
        float d = fabsf(test_h[i] - base_h[i]);
        if (d > max_drift_off) max_drift_off = d;
    }
    int train_ok = (correct >= (N * 95) / 100) && (max_drift_off == 0.0f);
    if (!train_ok) fail = 1;
    if (verbose) {
        printf("  [%s] frozen-backbone aux bridge acc   | %d/%d (%.1f%%) | inactive_drift=%.8f\n",
               train_ok ? "PASS" : "FAIL", correct, N, 100.0 * (double)correct / (double)N, max_drift_off);
    }
    sil_crosslink_free_layer(&cl[0]);
    sil_crosslink_free_layer(&cl[1]);
    return fail;
}

#ifdef __cplusplus
}
#endif

#endif /* SIL_CROSSLINK_H */
