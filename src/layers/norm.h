#ifndef SIL_LAYER_NORM_H
#define SIL_LAYER_NORM_H

/* Shared portable ISO C99 layer primitives; backends with superior native intrinsics
 * (AVX1/F16C/SSSE3, Kepler PTX, HD 4000 SLM) always defer to their hardware-native path. */

#include "core/silicon_format.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Scalar RMSNorm (portable ISO C99 reference & non-SIMD paths) */
static inline void sil_layer_rmsnorm_scalar(float* o, const float* x, const float* w,
                                            int32_t n, float eps) {
    float ss = 0.0f;
    for (int32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int32_t i = 0; i < n; i++) o[i] = x[i] * inv * w[i];
}

/* Residual stream vector accumulate: x += delta */
static inline void sil_layer_residual_add(float* x, const float* delta, int32_t n) {
    for (int32_t i = 0; i < n; i++) x[i] += delta[i];
}

/* Optional logit soft-capping + optional copy + greedy argmax token selection */
static inline int32_t sil_layer_softcap_and_argmax(float* logits, int32_t vocab_size,
                                                   uint32_t arch_flags, float* out_logits) {
    if (arch_flags & SIL_FLAG_SOFTCAP) {
        for (int32_t i = 0; i < vocab_size; i++) {
            logits[i] = SIL_SOFTCAP_VAL * tanhf(logits[i] / SIL_SOFTCAP_VAL);
        }
    }
    if (out_logits) {
        memcpy(out_logits, logits, (size_t)vocab_size * sizeof(float));
    }
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < vocab_size; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

#endif
