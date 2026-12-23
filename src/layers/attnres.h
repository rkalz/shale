#ifndef SIL_LAYERS_ATTNRES_H
#define SIL_LAYERS_ATTNRES_H

#include "core/silicon_format.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Block Attention Residuals (arXiv:2603.15031) — single-token depth attention:
 *   z_k     = w_q^T * (s_k / sqrt(mean(s_k^2) + eps))
 *   alpha   = softmax(z)
 *   out     = sum_k alpha_k * s_k
 */
static inline void sil_layer_attnres_forward(float* out, float* const* srcs, int32_t n_src,
                                             const float* w_q, int32_t d, float eps) {
    if (n_src <= 1) {
        if (n_src == 1 && out != srcs[0]) {
            memcpy(out, srcs[0], (size_t)d * sizeof(float));
        }
        return;
    }
    float z[SIL_ATTNRES_MAX_SRC];
    float alpha[SIL_ATTNRES_MAX_SRC];
    float max_z = -1e30f;
    for (int32_t k = 0; k < n_src; k++) {
        const float* s = srcs[k];
        float ss = 0.0f;
        float dw = 0.0f;
        for (int32_t i = 0; i < d; i++) {
            float v = s[i];
            ss += v * v;
            dw += w_q[i] * v;
        }
        float inv = 1.0f / sqrtf(ss / (float)d + eps);
        z[k] = dw * inv;
        if (z[k] > max_z) max_z = z[k];
    }
    float sum_e = 0.0f;
    for (int32_t k = 0; k < n_src; k++) {
        alpha[k] = expf(z[k] - max_z);
        sum_e += alpha[k];
    }
    float inv_se = 1.0f / sum_e;
    for (int32_t k = 0; k < n_src; k++) alpha[k] *= inv_se;

    for (int32_t i = 0; i < d; i++) {
        float acc = 0.0f;
        for (int32_t k = 0; k < n_src; k++) {
            acc += alpha[k] * srcs[k][i];
        }
        out[i] = acc;
    }
}

#endif
