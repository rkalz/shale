#ifndef SIL_KVBITS_CACHE_H
#define SIL_KVBITS_CACHE_H

/* KVBits: The 2KB Token — Shared Cross-Layer INT4 KV Cache (arXiv:2612.40502)
 *
 * Pure ISO C99 header-only CPU reference prototype (C & C++ compatible, zero GPU/OS deps).
 * Compresses all layers' K/V representations per token into one shared packed INT4 latent code
 * using cyclic sector sharding across depth, and attends directly inside code-space by folding
 * the linear key decoder D_k into Q and applying the value decoder D_v once to the softmax-
 * weighted latent code — never materializing full K/V tensors.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int      n_layers;
    int      max_tokens;
    int      n_tokens;
    int      code_dim;       /* even: 2 signed INT4 nibbles per byte */
    int      sector_dim;     /* even, <= code_dim: per-layer cyclic slice */
    int      sector_stride;  /* even: cyclic shift between consecutive layers */
    int      head_dim;
    size_t   bytes_per_tok;  /* code_dim / 2 */
    uint8_t* codes;          /* [max_tokens * bytes_per_tok] packed symmetric int4 [-7..+7] */
    float*   scales;         /* [max_tokens] per-token FP32 scale */
} SilKvBitsCache;

static inline uint32_t sil_kvbits_rng_next(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static inline float sil_kvbits_rng_gauss(uint32_t* s) {
    float u1 = (float)(sil_kvbits_rng_next(s) & 0xFFFFFFu) / (float)0x1000000u;
    float u2 = (float)(sil_kvbits_rng_next(s) & 0xFFFFFFu) / (float)0x1000000u;
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}

static inline int sil_kvbits_init(SilKvBitsCache* c, int n_layers, int max_tokens,
                                  int code_dim, int sector_dim, int sector_stride, int head_dim) {
    if (!c || n_layers <= 0 || max_tokens <= 0 || head_dim <= 0) return -1;
    if (code_dim <= 0 || (code_dim & 1) != 0) return -1;
    if (sector_dim <= 0 || sector_dim > code_dim || (sector_dim & 1) != 0) return -1;
    if (sector_stride < 0 || (sector_stride & 1) != 0) return -1;

    memset(c, 0, sizeof(*c));
    c->n_layers = n_layers;
    c->max_tokens = max_tokens;
    c->n_tokens = 0;
    c->code_dim = code_dim;
    c->sector_dim = sector_dim;
    c->sector_stride = sector_stride;
    c->head_dim = head_dim;
    c->bytes_per_tok = (size_t)(code_dim / 2);
    c->codes = (uint8_t*)calloc((size_t)max_tokens * c->bytes_per_tok, sizeof(uint8_t));
    c->scales = (float*)calloc((size_t)max_tokens, sizeof(float));
    if (!c->codes || !c->scales) {
        free(c->codes);
        free(c->scales);
        memset(c, 0, sizeof(*c));
        return -1;
    }
    return 0;
}

static inline void sil_kvbits_free(SilKvBitsCache* c) {
    if (!c) return;
    free(c->codes);
    free(c->scales);
    memset(c, 0, sizeof(*c));
}

static inline int sil_kvbits_sector_offset(const SilKvBitsCache* c, int layer) {
    if (!c || c->code_dim <= 0) return 0;
    int off = (layer * c->sector_stride) % c->code_dim;
    if (off < 0) off += c->code_dim;
    return off & ~1;
}

static inline uint8_t sil_kvbits_enc_nibble(int q) {
    if (q < -7) q = -7;
    if (q > 7) q = 7;
    return (uint8_t)(q & 0x0Fu);
}

static inline int sil_kvbits_dec_nibble(uint8_t n) {
    int v = (int)(n & 0x0Fu);
    return (v >= 8) ? (v - 16) : v;
}

static inline int sil_kvbits_pack_token(SilKvBitsCache* c, int tok_idx, const float* latent_code) {
    if (!c || !latent_code || tok_idx < 0 || tok_idx >= c->max_tokens) return -1;
    float mx = 0.0f;
    for (int i = 0; i < c->code_dim; i++) {
        float av = fabsf(latent_code[i]);
        if (av > mx) mx = av;
    }
    float scale = (mx > 1e-12f) ? (mx / 7.0f) : 0.0f;
    float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    c->scales[tok_idx] = scale;

    uint8_t* dst = c->codes + (size_t)tok_idx * c->bytes_per_tok;
    for (int i = 0; i < c->code_dim; i += 2) {
        int q0 = (inv_s > 0.0f) ? (int)lrintf(latent_code[i] * inv_s) : 0;
        int q1 = (inv_s > 0.0f) ? (int)lrintf(latent_code[i + 1] * inv_s) : 0;
        dst[i / 2] = (uint8_t)(sil_kvbits_enc_nibble(q0) | (sil_kvbits_enc_nibble(q1) << 4));
    }
    if (tok_idx + 1 > c->n_tokens) c->n_tokens = tok_idx + 1;
    return 0;
}

static inline void sil_kvbits_unpack_sector(const SilKvBitsCache* c, int tok_idx, int layer, float* out_sec) {
    const uint8_t* src = c->codes + (size_t)tok_idx * c->bytes_per_tok;
    float scale = c->scales[tok_idx];
    int off = sil_kvbits_sector_offset(c, layer);
    int half_cd = c->code_dim / 2;
    int boff = off / 2;
    for (int s = 0; s < c->sector_dim; s += 2) {
        int bi = (boff + s / 2) % half_cd;
        uint8_t pk = src[bi];
        out_sec[s] = (float)sil_kvbits_dec_nibble(pk) * scale;
        out_sec[s + 1] = (float)sil_kvbits_dec_nibble((uint8_t)(pk >> 4)) * scale;
    }
}

/* Direct folded code-space attention: folds D_k into Q and applies D_v once to weighted latent code. */
static inline int sil_kvbits_attend_codespace(const SilKvBitsCache* c, int layer,
                                              const float* q, const float* D_k, const float* D_v,
                                              float* out) {
    if (!c || !q || !D_k || !D_v || !out || c->n_tokens <= 0) return -1;
    int hd = c->head_dim;
    int sd = c->sector_dim;
    int T = c->n_tokens;
    float inv_sq = 1.0f / sqrtf((float)hd);

    float* q_tilde = (float*)calloc((size_t)sd, sizeof(float));
    float* z_t = (float*)malloc((size_t)sd * sizeof(float));
    float* z_bar = (float*)calloc((size_t)sd, sizeof(float));
    float* scores = (float*)malloc((size_t)T * sizeof(float));
    if (!q_tilde || !z_t || !z_bar || !scores) {
        free(q_tilde); free(z_t); free(z_bar); free(scores);
        return -1;
    }

    for (int s = 0; s < sd; s++) {
        double acc = 0.0;
        for (int j = 0; j < hd; j++) {
            acc += (double)q[j] * (double)D_k[(size_t)j * (size_t)sd + (size_t)s];
        }
        q_tilde[s] = (float)acc;
    }

    float mx = -1e30f;
    for (int t = 0; t < T; t++) {
        sil_kvbits_unpack_sector(c, t, layer, z_t);
        double dot = 0.0;
        for (int s = 0; s < sd; s++) dot += (double)q_tilde[s] * (double)z_t[s];
        float v = (float)dot * inv_sq;
        scores[t] = v;
        if (v > mx) mx = v;
    }
    double denom = 0.0;
    for (int t = 0; t < T; t++) {
        float p = expf(scores[t] - mx);
        scores[t] = p;
        denom += (double)p;
    }
    float inv_d = (denom > 0.0) ? (float)(1.0 / denom) : 0.0f;
    for (int t = 0; t < T; t++) {
        float p = scores[t] * inv_d;
        sil_kvbits_unpack_sector(c, t, layer, z_t);
        for (int s = 0; s < sd; s++) z_bar[s] += p * z_t[s];
    }
    for (int j = 0; j < hd; j++) {
        double acc = 0.0;
        for (int s = 0; s < sd; s++) {
            acc += (double)D_v[(size_t)j * (size_t)sd + (size_t)s] * (double)z_bar[s];
        }
        out[j] = (float)acc;
    }

    free(q_tilde); free(z_t); free(z_bar); free(scores);
    return 0;
}

/* Reference materialized attention: reconstructs K_t = D_k z_t and V_t = D_v z_t explicitly. */
static inline int sil_kvbits_attend_materialized(const SilKvBitsCache* c, int layer,
                                                 const float* q, const float* D_k, const float* D_v,
                                                 const float* raw_latents, float* out) {
    if (!c || !q || !D_k || !D_v || !out || c->n_tokens <= 0) return -1;
    int hd = c->head_dim;
    int sd = c->sector_dim;
    int T = c->n_tokens;
    int off = sil_kvbits_sector_offset(c, layer);
    float inv_sq = 1.0f / sqrtf((float)hd);

    float* z_t = (float*)malloc((size_t)sd * sizeof(float));
    float* k_t = (float*)malloc((size_t)hd * sizeof(float));
    float* v_t = (float*)malloc((size_t)hd * sizeof(float));
    float* scores = (float*)malloc((size_t)T * sizeof(float));
    if (!z_t || !k_t || !v_t || !scores) {
        free(z_t); free(k_t); free(v_t); free(scores);
        return -1;
    }

    float mx = -1e30f;
    for (int t = 0; t < T; t++) {
        if (raw_latents) {
            const float* src = raw_latents + (size_t)t * (size_t)c->code_dim;
            for (int s = 0; s < sd; s++) z_t[s] = src[(off + s) % c->code_dim];
        } else {
            sil_kvbits_unpack_sector(c, t, layer, z_t);
        }
        double dot = 0.0;
        for (int j = 0; j < hd; j++) {
            double kv = 0.0;
            for (int s = 0; s < sd; s++) kv += (double)D_k[(size_t)j * (size_t)sd + (size_t)s] * (double)z_t[s];
            k_t[j] = (float)kv;
            dot += (double)q[j] * (double)k_t[j];
        }
        float v = (float)dot * inv_sq;
        scores[t] = v;
        if (v > mx) mx = v;
    }
    double denom = 0.0;
    for (int t = 0; t < T; t++) {
        float p = expf(scores[t] - mx);
        scores[t] = p;
        denom += (double)p;
    }
    float inv_d = (denom > 0.0) ? (float)(1.0 / denom) : 0.0f;
    memset(out, 0, (size_t)hd * sizeof(float));
    for (int t = 0; t < T; t++) {
        float p = scores[t] * inv_d;
        if (raw_latents) {
            const float* src = raw_latents + (size_t)t * (size_t)c->code_dim;
            for (int s = 0; s < sd; s++) z_t[s] = src[(off + s) % c->code_dim];
        } else {
            sil_kvbits_unpack_sector(c, t, layer, z_t);
        }
        for (int j = 0; j < hd; j++) {
            double vv = 0.0;
            for (int s = 0; s < sd; s++) vv += (double)D_v[(size_t)j * (size_t)sd + (size_t)s] * (double)z_t[s];
            out[j] += p * (float)vv;
        }
    }

    free(z_t); free(k_t); free(v_t); free(scores);
    return 0;
}

static inline int sil_kvbits_run_ablation_test(int verbose) {
    enum { L = 24, T = 128, HD = 64, CD = 128, SD = 48, STRIDE = 16 };
    SilKvBitsCache cache;
    if (sil_kvbits_init(&cache, L, T, CD, SD, STRIDE, HD) != 0) return 1;

    uint32_t rng = 0x26124050u;
    float* lat = (float*)malloc((size_t)T * CD * sizeof(float));
    float* D_k = (float*)malloc((size_t)HD * SD * sizeof(float));
    float* D_v = (float*)malloc((size_t)HD * SD * sizeof(float));
    float* q = (float*)malloc((size_t)HD * sizeof(float));
    float o_cs[HD], o_mat[HD], o_fp32[HD];
    if (!lat || !D_k || !D_v || !q) {
        free(lat); free(D_k); free(D_v); free(q);
        sil_kvbits_free(&cache);
        return 1;
    }

    for (int t = 0; t < T; t++) {
        float* row = lat + (size_t)t * CD;
        for (int i = 0; i < CD; i++) row[i] = sil_kvbits_rng_gauss(&rng);
        sil_kvbits_pack_token(&cache, t, row);
    }
    float dec_s = 1.0f / sqrtf((float)SD);
    for (int i = 0; i < HD * SD; i++) {
        D_k[i] = sil_kvbits_rng_gauss(&rng) * dec_s;
        D_v[i] = sil_kvbits_rng_gauss(&rng) * dec_s;
    }

    float max_eq_err = 0.0f;
    double mse_sum = 0.0, dot_sum = 0.0, n1_sum = 0.0, n2_sum = 0.0;
    const int test_layers[6] = { 0, 3, 7, 12, 18, 23 };
    for (int li = 0; li < 6; li++) {
        int layer = test_layers[li];
        for (int j = 0; j < HD; j++) q[j] = sil_kvbits_rng_gauss(&rng);
        sil_kvbits_attend_codespace(&cache, layer, q, D_k, D_v, o_cs);
        sil_kvbits_attend_materialized(&cache, layer, q, D_k, D_v, NULL, o_mat);
        sil_kvbits_attend_materialized(&cache, layer, q, D_k, D_v, lat, o_fp32);
        for (int j = 0; j < HD; j++) {
            float e = fabsf(o_cs[j] - o_mat[j]);
            if (e > max_eq_err) max_eq_err = e;
            double d = (double)(o_cs[j] - o_fp32[j]);
            mse_sum += d * d;
            dot_sum += (double)o_cs[j] * (double)o_fp32[j];
            n1_sum += (double)o_cs[j] * (double)o_cs[j];
            n2_sum += (double)o_fp32[j] * (double)o_fp32[j];
        }
    }
    double attn_mse = mse_sum / (double)(6 * HD);
    double cos_sim = dot_sum / (sqrt(n1_sum * n2_sum) + 1e-12);

    double fp16_bytes_per_tok = (double)(L * 2 * HD * 2);
    double kvbits_bytes_per_tok = (double)(cache.bytes_per_tok + sizeof(float));
    double comp_ratio = fp16_bytes_per_tok / kvbits_bytes_per_tok;
    double fp16_layer_bw = (double)(2 * HD * 2);
    double kvbits_layer_bw = (double)(SD / 2);
    double bw_ratio = fp16_layer_bw / kvbits_layer_bw;

    int ok_eq = (max_eq_err < 1e-5f);
    int ok_comp = (comp_ratio >= 64.0 && bw_ratio >= 8.0);
    int ok_acc = (attn_mse < 5e-3 && cos_sim > 0.990);
    if (verbose) {
        printf("  [%s] code-space vs materialized parity  | max_err=%.8f\n", ok_eq ? "PASS" : "FAIL", max_eq_err);
        printf("  [%s] cross-layer INT4 compression/BW   | %.1fx mem (%.0fB vs %.0fB/tok) | %.1fx layer BW\n",
               ok_comp ? "PASS" : "FAIL", comp_ratio, kvbits_bytes_per_tok, fp16_bytes_per_tok, bw_ratio);
        printf("  [%s] INT4 vs FP32 latent attention     | mse=%.6f | cos=%.6f\n",
               ok_acc ? "PASS" : "FAIL", attn_mse, cos_sim);
    }

    free(lat); free(D_k); free(D_v); free(q);
    sil_kvbits_free(&cache);
    return (ok_eq && ok_comp && ok_acc) ? 0 : 1;
}

#ifdef __cplusplus
}
#endif

#endif /* SIL_KVBITS_CACHE_H */
