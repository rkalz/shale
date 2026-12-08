#ifndef SIL_LAYER_ROPE_H
#define SIL_LAYER_ROPE_H

#include <math.h>
#include <stdint.h>
#include <string.h>

/* Precompute split-half RoPE cos/sin lookup tables [max_seq_len * (head_dim/2)] */
static inline void sil_layer_rope_build_tables(float* rope_cos, float* rope_sin,
                                               int32_t max_seq_len, int32_t head_dim,
                                               float rope_theta) {
    int32_t half_hd = head_dim / 2;
    for (int32_t p = 0; p < max_seq_len; p++) {
        for (int32_t i = 0; i < half_hd; i++) {
            float freq = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
            float ang = (float)p * freq;
            rope_cos[(size_t)p * half_hd + i] = cosf(ang);
            rope_sin[(size_t)p * half_hd + i] = sinf(ang);
        }
    }
}

/* Split-half rotary position embedding across n_heads */
static inline void sil_layer_rope_apply(float* vec, int32_t n_heads, int32_t head_dim,
                                        const float* rcos, const float* rsin) {
    int32_t half_hd = head_dim / 2;
    for (int32_t h = 0; h < n_heads; h++) {
        float* vh = vec + (size_t)h * head_dim;
        for (int32_t i = 0; i < half_hd; i++) {
            float v0 = vh[i];
            float v1 = vh[i + half_hd];
            vh[i]           = v0 * rcos[i] - v1 * rsin[i];
            vh[i + half_hd] = v0 * rsin[i] + v1 * rcos[i];
        }
    }
}

/* Parameter-free per-head RMSNorm (QKNorm) */
static inline void sil_layer_qknorm_apply(float* vec, int32_t n_heads, int32_t head_dim,
                                          float rms_eps) {
    for (int32_t h = 0; h < n_heads; h++) {
        float* vh = vec + (size_t)h * head_dim;
        float ss = 0.0f;
        for (int32_t i = 0; i < head_dim; i++) ss += vh[i] * vh[i];
        float inv = 1.0f / sqrtf(ss / (float)head_dim + rms_eps);
        for (int32_t i = 0; i < head_dim; i++) vh[i] *= inv;
    }
}

/* Value-Residual skip connection (V_l = 0.5*(V_l + V_0) for l >= 1) */
static inline void sil_layer_vres_apply(float* v, float* v0_cur,
                                        int32_t kv_dim, int32_t layer_idx) {
    if (layer_idx == 0) {
        memcpy(v0_cur, v, (size_t)kv_dim * sizeof(float));
    } else {
        for (int32_t i = 0; i < kv_dim; i++) {
            v[i] = 0.5f * (v[i] + v0_cur[i]);
        }
    }
}

#endif
