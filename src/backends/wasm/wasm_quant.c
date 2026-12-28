/* Shale WASM vector norms, T158 LUT construction, and Q4_0 activation quantization. */
#include "wasm_internal.h"

void wasm_rmsnorm(float* o, const float* x, const float* w, int32_t n, float eps) {
#ifdef __wasm_simd128__
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    int32_t i = 0;
    for (; i + 7 < n; i += 8) {
        v128_t v0 = wasm_v128_load(x + i);
        v128_t v1 = wasm_v128_load(x + i + 4);
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(v0, v0));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(v1, v1));
    }
    float ss = wasm_hsum_f32x4(wasm_f32x4_add(acc0, acc1));
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / SQRTF(ss / (float)n + eps);
    v128_t vinv = wasm_f32x4_splat(inv);
    i = 0;
    for (; i + 3 < n; i += 4) {
        v128_t vx = wasm_v128_load(x + i);
        v128_t vw = wasm_v128_load(w + i);
        wasm_v128_store(o + i, wasm_f32x4_mul(wasm_f32x4_mul(vx, vinv), vw));
    }
    for (; i < n; i++) o[i] = x[i] * inv * w[i];
#else
    float ss = 0.0f;
    for (int32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / SQRTF(ss / (float)n + eps);
    for (int32_t i = 0; i < n; i++) o[i] = x[i] * inv * w[i];
#endif
}

void wasm_vec_add_inplace(float* dst, const float* src, int32_t n) {
#ifdef __wasm_simd128__
    int32_t i = 0;
    for (; i + 3 < n; i += 4) {
        wasm_v128_store(dst + i, wasm_f32x4_add(wasm_v128_load(dst + i), wasm_v128_load(src + i)));
    }
    for (; i < n; i++) dst[i] += src[i];
#else
    for (int32_t i = 0; i < n; i++) dst[i] += src[i];
#endif
}

/* Zero-multiply T158 FP32 LUT builder (used by scalar build and unpacked fallback) */
void wasm_build_lut(const float* x, int32_t cols, float* lut) {
    int32_t ng = ((cols + 79) / 80) * 16;
    for (int32_t g = 0; g < ng; g++) {
        int32_t c = g * 5;
        float x0 = (c + 0 < cols) ? x[c + 0] : 0.0f;
        float x1 = (c + 1 < cols) ? x[c + 1] : 0.0f;
        float x2 = (c + 2 < cols) ? x[c + 2] : 0.0f;
        float x3 = (c + 3 < cols) ? x[c + 3] : 0.0f;
        float x4 = (c + 4 < cols) ? x[c + 4] : 0.0f;
        float a0[3] = { -x0, 0.0f, x0 };
        float a1[3] = { -x1, 0.0f, x1 };
        float a2[3] = { -x2, 0.0f, x2 };
        float a3[3] = { -x3, 0.0f, x3 };
        float a4[3] = { -x4, 0.0f, x4 };
        float t3[28];
        for (int i2 = 0; i2 < 3; i2++) {
            for (int i1 = 0; i1 < 3; i1++) {
                float s12 = a1[i1] + a2[i2];
                int idx = i2 * 9 + i1 * 3;
                t3[idx + 0] = s12 + a0[0];
                t3[idx + 1] = s12;
                t3[idx + 2] = s12 + a0[2];
            }
        }
        t3[27] = 0.0f;
        float* dst = lut + ((size_t)g << 8);
        for (int i4 = 0; i4 < 3; i4++) {
            for (int i3 = 0; i3 < 3; i3++) {
                float bias = a3[i3] + a4[i4];
                float* d = dst + i4 * 81 + i3 * 27;
#ifdef __wasm_simd128__
                v128_t vb = wasm_f32x4_splat(bias);
                for (int k = 0; k < 24; k += 4) {
                    wasm_v128_store(d + k, wasm_f32x4_add(wasm_v128_load(t3 + k), vb));
                }
                d[24] = t3[24] + bias;
                d[25] = t3[25] + bias;
                d[26] = t3[26] + bias;
#else
                for (int k = 0; k < 27; k++) d[k] = t3[k] + bias;
#endif
            }
        }
        for (int idx = 243; idx < 256; idx++) dst[idx] = 0.0f;
    }
}

#ifdef __wasm_simd128__
static inline int16_t round_i16_clamped(float v, int32_t lim) {
    int32_t iv = (v >= 0.0f) ? (int32_t)(v + 0.5f) : (int32_t)(v - 0.5f);
    if (iv > lim) iv = lim;
    else if (iv < -lim) iv = -lim;
    return (int16_t)iv;
}

/* Build per-20-col INT16 Dual-Byte swizzle LUT (`lo`/`hi` 16B planes for 10 pairs = 320B/blk). */
void wasm_build_t158_i16_lut(const float* x, int32_t cols, uint8_t* lut_out, float* act_scales) {
    int32_t pcols = ((cols + 79) / 80) * 80;
    int32_t n_blocks = pcols / 20;
    for (int32_t blk = 0; blk < n_blocks; blk++) {
        int32_t bstart = blk * 20;
        float max_pair = 0.0f;
        for (int32_t p = 0; p < 10; p++) {
            int32_t c0 = bstart + 2 * p;
            float x0 = (c0 + 0 < cols) ? FABSF(x[c0 + 0]) : 0.0f;
            float x1 = (c0 + 1 < cols) ? FABSF(x[c0 + 1]) : 0.0f;
            float s = x0 + x1;
            if (s > max_pair) max_pair = s;
        }
        uint8_t* blk_dst = lut_out + (size_t)blk * 320u;
        if (max_pair < 1e-12f) {
            act_scales[blk] = 0.0f;
            continue;
        }
        float inv_s = 32767.0f / max_pair;
        act_scales[blk] = max_pair / 32767.0f;
        for (int32_t p = 0; p < 10; p++) {
            int32_t c0 = bstart + 2 * p;
            float qa = ((c0 + 0 < cols) ? x[c0 + 0] : 0.0f) * inv_s;
            float qb = ((c0 + 1 < cols) ? x[c0 + 1] : 0.0f) * inv_s;
            uint8_t* d_lo = blk_dst + (size_t)p * 32u;
            uint8_t* d_hi = d_lo + 16u;
            int16_t vals[9];
            vals[0] = round_i16_clamped(-qa - qb, 32767);
            vals[1] = round_i16_clamped(-qb,      32767);
            vals[2] = round_i16_clamped( qa - qb, 32767);
            vals[3] = round_i16_clamped(-qa,      32767);
            vals[4] = 0;
            vals[5] = round_i16_clamped( qa,      32767);
            vals[6] = round_i16_clamped(-qa + qb, 32767);
            vals[7] = round_i16_clamped( qb,      32767);
            vals[8] = round_i16_clamped( qa + qb, 32767);
            v128_t z = wasm_i8x16_splat(0);
            wasm_v128_store(d_lo, z);
            wasm_v128_store(d_hi, z);
            for (int k = 0; k < 9; k++) {
                uint16_t u = (uint16_t)vals[k];
                d_lo[k] = (uint8_t)(u & 0xFFu);
                d_hi[k] = (uint8_t)(u >> 8);
            }
        }
    }
}

/* Quantize activation `x` into per-32-element deinterleaved 15-bit `int16_t` blocks for Q4_0 GEMV/GEMM. */
void wasm_quantize_q4_act(const float* x, int32_t cols, int32_t pcols,
                          int16_t* qxe_out, int16_t* qxo_out, float* xsc_out) {
    int32_t nb = pcols / 32;
    for (int32_t b = 0; b < nb; b++) {
        int32_t base = b * 32;
        float max_abs = 0.0f;
        if (base + 32 <= cols) {
            v128_t vm0 = wasm_f32x4_abs(wasm_v128_load(x + base + 0));
            v128_t vm1 = wasm_f32x4_abs(wasm_v128_load(x + base + 4));
            vm0 = wasm_f32x4_max(vm0, wasm_f32x4_abs(wasm_v128_load(x + base + 8)));
            vm1 = wasm_f32x4_max(vm1, wasm_f32x4_abs(wasm_v128_load(x + base + 12)));
            vm0 = wasm_f32x4_max(vm0, wasm_f32x4_abs(wasm_v128_load(x + base + 16)));
            vm1 = wasm_f32x4_max(vm1, wasm_f32x4_abs(wasm_v128_load(x + base + 20)));
            vm0 = wasm_f32x4_max(vm0, wasm_f32x4_abs(wasm_v128_load(x + base + 24)));
            vm1 = wasm_f32x4_max(vm1, wasm_f32x4_abs(wasm_v128_load(x + base + 28)));
            v128_t vm = wasm_f32x4_max(vm0, vm1);
            float a = wasm_f32x4_extract_lane(vm, 0), c = wasm_f32x4_extract_lane(vm, 1);
            float d = wasm_f32x4_extract_lane(vm, 2), e = wasm_f32x4_extract_lane(vm, 3);
            max_abs = a > c ? a : c;
            if (d > max_abs) max_abs = d;
            if (e > max_abs) max_abs = e;
        } else {
            for (int32_t i = 0; i < 32; i++) {
                float v = (base + i < cols) ? FABSF(x[base + i]) : 0.0f;
                if (v > max_abs) max_abs = v;
            }
        }
        int16_t* dst_e = qxe_out + (size_t)b * 16u;
        int16_t* dst_o = qxo_out + (size_t)b * 16u;
        if (max_abs < 1e-12f) {
            xsc_out[b] = 0.0f;
            wasm_zero(dst_e, 16u * sizeof(int16_t));
            wasm_zero(dst_o, 16u * sizeof(int16_t));
            continue;
        }
        float inv_s = 16384.0f / max_abs;
        xsc_out[b] = max_abs / 16384.0f;
        for (int32_t i = 0; i < 16; i++) {
            float xe = (base + 2 * i + 0 < cols) ? x[base + 2 * i + 0] * inv_s : 0.0f;
            float xo = (base + 2 * i + 1 < cols) ? x[base + 2 * i + 1] * inv_s : 0.0f;
            dst_e[i] = round_i16_clamped(xe, 16384);
            dst_o[i] = round_i16_clamped(xo, 16384);
        }
    }
}
#endif /* __wasm_simd128__ */
