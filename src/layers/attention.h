#ifndef SIL_LAYER_ATTENTION_H
#define SIL_LAYER_ATTENTION_H

#include <math.h>
#include <stdint.h>

/* Causal attention softmax normalization in-place over scores[0..len-1] */
static inline void sil_layer_softmax_inplace(float* scores, int32_t len, float max_s) {
    float sum_e = 0.0f;
    for (int32_t t = 0; t < len; t++) {
        float e = expf(scores[t] - max_s);
        scores[t] = e;
        sum_e += e;
    }
    float inv_se = 1.0f / sum_e;
    for (int32_t t = 0; t < len; t++) {
        scores[t] *= inv_se;
    }
}

#endif
