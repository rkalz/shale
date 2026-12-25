#ifndef SIL_LAYER_MOE_H
#define SIL_LAYER_MOE_H

#include <math.h>
#include <stdint.h>

#ifndef SIL_MOE_MAX_TOPK
#define SIL_MOE_MAX_TOPK 4
#endif

/* Optional read-only diagnostics / knockout observer for --inspect-moe (zero overhead when NULL). */
typedef struct {
    int32_t layer;
    int32_t n_experts;
    int32_t top_k;
    int32_t token_id;
    int32_t pos;
    float   router_entropy;                /* normalized sigmoid distribution entropy -sum p_e log(p_e) */
    int32_t top_idx[SIL_MOE_MAX_TOPK];
    float   top_w[SIL_MOE_MAX_TOPK];
    float   out_l2[SIL_MOE_MAX_TOPK];      /* ||Expert_e(x)||_2 unweighted; RAMP = top_w[j] * out_l2[j] */
    float   active_frac[SIL_MOE_MAX_TOPK]; /* ReLU^2 active neuron density in [0, 1] */
    float   top2_cos;                      /* PEEP cosine(Expert_{e0}(x), Expert_{e1}(x)) when top_k >= 2 */
} SilMoeRouteInfo;

typedef void (*SilMoeObserveFn)(const SilMoeRouteInfo* info, void* user);

typedef struct {
    int32_t         ko_layer;   /* -1 = disabled; >= 0 skips adding ko_expert in ko_layer */
    int32_t         ko_expert;  /* -1 = disabled */
    SilMoeObserveFn on_route;   /* NULL = fast knockout-only mode */
    void*           user;
} SilMoeObserver;

static inline float sil_layer_moe_router_entropy(const float* x, const float* router_w,
                                                 int32_t d, int32_t n_experts) {
    float s[32];
    if (n_experts <= 0) return 0.0f;
    if (n_experts > 32) n_experts = 32;
    float sum_s = 0.0f;
    for (int32_t e = 0; e < n_experts; e++) {
        const float* wr = router_w + (size_t)e * (size_t)d;
        float dot = 0.0f;
        for (int32_t c = 0; c < d; c++) dot += wr[c] * x[c];
        float se = 1.0f / (1.0f + expf(-dot));
        s[e] = se;
        sum_s += se;
    }
    float inv = 1.0f / (sum_s + 1e-12f);
    float ent = 0.0f;
    for (int32_t e = 0; e < n_experts; e++) {
        float p = s[e] * inv;
        ent -= p * logf(p + 1e-12f);
    }
    return ent;
}

/* Pure ISO C99 Fine-Grained Sparse MoE Router (DeepSeek-V3 style).
 * - Sigmoid affinity: s[e] = 1 / (1 + exp(-dot(x, router_w[e])))
 * - Top-k selection using biased score: s[e] + router_bias[e] (tie-break: smaller e)
 * - Unbiased weight normalization: w[j] = s[idx[j]] / (sum_s + 1e-6f)
 * Supports n_experts <= 32, top_k <= 4. */
static inline void sil_layer_moe_route(const float* x, const float* router_w, const float* router_bias,
                                       int32_t d, int32_t n_experts, int32_t top_k,
                                       int32_t* out_idx, float* out_w) {
    float s[32];
    float biased[32];
    if (n_experts > 32) n_experts = 32;
    if (top_k > 4) top_k = 4;
    if (top_k > n_experts) top_k = n_experts;

    for (int32_t e = 0; e < n_experts; e++) {
        const float* wr = router_w + (size_t)e * (size_t)d;
        float dot = 0.0f;
        for (int32_t c = 0; c < d; c++) dot += wr[c] * x[c];
        float se = 1.0f / (1.0f + expf(-dot));
        s[e] = se;
        biased[e] = se + (router_bias ? router_bias[e] : 0.0f);
    }

    float sum_s = 0.0f;
    for (int32_t j = 0; j < top_k; j++) {
        int32_t best_e = -1;
        float best_v = -1e30f;
        for (int32_t e = 0; e < n_experts; e++) {
            int used = 0;
            for (int32_t p = 0; p < j; p++) {
                if (out_idx[p] == e) { used = 1; break; }
            }
            if (used) continue;
            if (biased[e] > best_v) {
                best_v = biased[e];
                best_e = e;
            }
        }
        if (best_e < 0) best_e = 0;
        out_idx[j] = best_e;
        out_w[j] = s[best_e];
        sum_s += s[best_e];
    }

    float inv = 1.0f / (sum_s + 1e-6f);
    for (int32_t j = 0; j < top_k; j++) out_w[j] *= inv;
}

#endif
