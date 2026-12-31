#ifndef SIL_LAYER_KV_CACHE_H
#define SIL_LAYER_KV_CACHE_H

#include <math.h>
#include <stdint.h>

/* Optional read-only post-RoPE/QKNorm/VRes attention observer (NULL = zero overhead). */
typedef struct {
    void (*on_qkv)(int32_t layer, int32_t pos,
                   const float* q, const float* k, const float* v,
                   int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
                   void* user);
    void* user;
} SilAttnObserver;

/* Symmetric per-head INT8 KV cache quantization */
static inline void sil_layer_kv_quant_i8(const float* src, int32_t n_kv, int32_t hd,
                                         int8_t* dst, float* scales) {
    for (int32_t h = 0; h < n_kv; h++) {
        const float* x = src + (size_t)h * hd;
        float mx = 0.0f;
        for (int32_t i = 0; i < hd; i++) {
            float a = fabsf(x[i]);
            if (a > mx) mx = a;
        }
        float s = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
        float inv_s = 1.0f / s;
        scales[h] = s;
        int8_t* qd = dst + (size_t)h * hd;
        for (int32_t i = 0; i < hd; i++) {
            float val = x[i] * inv_s;
            int32_t qv = (int32_t)(val >= 0.0f ? (val + 0.5f) : (val - 0.5f));
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            qd[i] = (int8_t)qv;
        }
    }
}

#endif
