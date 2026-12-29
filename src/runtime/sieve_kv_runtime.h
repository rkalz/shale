#ifndef SIL_SIEVE_KV_RUNTIME_H
#define SIL_SIEVE_KV_RUNTIME_H

/* End-to-end CPU SIEVE sparse KV decode runtime (arXiv:2612.40324).
 * Pure ISO C99 header-only wrapper around runtime/sieve_attn.h so scalar/web
 * targets add zero extra .c link dependencies. */

#include "core/silicon_format.h"
#include "layers/kv_cache.h"
#include "runtime/sieve_attn.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    SIL_SIEVE_RT_MAX_Q    = 256,
    SIL_SIEVE_RT_SINK     = 4,
    SIL_SIEVE_RT_STRIDE   = 128,
    SIL_SIEVE_RT_ITERS    = 6
};

typedef struct {
    int            n_layers;
    int            n_heads;
    int            n_kv_heads;
    int            head_dim;
    int            max_seq_len;
    int            budget;
    int            recent_win;
    int            sink_toks;
    int            n_clusters;
    int            dense_layers;
    int            rebuild_stride;
    int            use_iso;
    float          imp_temp;
    float          reg;
    float*         q_ring;        /* [n_layers][max_q][head_dim] */
    int*           q_count;       /* [n_layers] */
    int*           q_head;        /* [n_layers] ring write cursor */
    int*           indexed_upto;  /* [n_layers] exclusive end of indexed range */
    SilSieveIndex* indices;       /* [n_layers * n_kv_heads] */
} SilSieveKvRt;

static inline SilSieveKvRt* sil_sieve_rt_create(const SilConfig* c, int budget, int recent_win,
                                                int n_clusters, float imp_temp,
                                                int dense_layers, int use_iso) {
    if (!c || budget <= 0) return NULL;
    if (recent_win < 1) recent_win = 16;
    if (n_clusters < 2) n_clusters = 16;
    if (dense_layers < 0) dense_layers = 0;
    SilSieveKvRt* rt = (SilSieveKvRt*)calloc(1, sizeof(SilSieveKvRt));
    if (!rt) return NULL;
    rt->n_layers = c->n_layers;
    rt->n_heads = c->n_heads;
    rt->n_kv_heads = c->n_kv_heads;
    rt->head_dim = c->head_dim;
    rt->max_seq_len = c->max_seq_len;
    rt->budget = budget;
    rt->recent_win = recent_win;
    rt->sink_toks = SIL_SIEVE_RT_SINK;
    rt->n_clusters = n_clusters;
    rt->dense_layers = dense_layers;
    rt->rebuild_stride = SIL_SIEVE_RT_STRIDE;
    rt->use_iso = use_iso ? 1 : 0;
    rt->imp_temp = imp_temp;
    rt->reg = 1e-2f;
    rt->q_ring = (float*)calloc((size_t)c->n_layers * SIL_SIEVE_RT_MAX_Q * (size_t)c->head_dim, sizeof(float));
    rt->q_count = (int*)calloc((size_t)c->n_layers, sizeof(int));
    rt->q_head = (int*)calloc((size_t)c->n_layers, sizeof(int));
    rt->indexed_upto = (int*)calloc((size_t)c->n_layers, sizeof(int));
    rt->indices = (SilSieveIndex*)calloc((size_t)c->n_layers * (size_t)c->n_kv_heads, sizeof(SilSieveIndex));
    if (!rt->q_ring || !rt->q_count || !rt->q_head || !rt->indexed_upto || !rt->indices) {
        free(rt->q_ring); free(rt->q_count); free(rt->q_head);
        free(rt->indexed_upto); free(rt->indices); free(rt);
        return NULL;
    }
    return rt;
}

static inline void sil_sieve_rt_reset(SilSieveKvRt* rt) {
    if (!rt) return;
    int total = rt->n_layers * rt->n_kv_heads;
    for (int i = 0; i < total; i++) sil_sieve_free(&rt->indices[i]);
    memset(rt->q_count, 0, (size_t)rt->n_layers * sizeof(int));
    memset(rt->q_head, 0, (size_t)rt->n_layers * sizeof(int));
    memset(rt->indexed_upto, 0, (size_t)rt->n_layers * sizeof(int));
}

static inline void sil_sieve_rt_free(SilSieveKvRt* rt) {
    if (!rt) return;
    sil_sieve_rt_reset(rt);
    free(rt->indices);
    free(rt->indexed_upto);
    free(rt->q_head);
    free(rt->q_count);
    free(rt->q_ring);
    free(rt);
}

static inline void sil_sieve_rt_record_q(SilSieveKvRt* rt, int l, const float* q_all, int n_heads, int hd) {
    if (!rt || l < rt->dense_layers || l >= rt->n_layers || !q_all) return;
    int stride = (n_heads >= 4) ? (n_heads / 2) : 1;
    size_t lbase = (size_t)l * SIL_SIEVE_RT_MAX_Q * (size_t)hd;
    for (int h = 0; h < n_heads; h += stride) {
        int slot = rt->q_head[l];
        memcpy(rt->q_ring + lbase + (size_t)slot * (size_t)hd,
               q_all + (size_t)h * (size_t)hd, (size_t)hd * sizeof(float));
        rt->q_head[l] = (slot + 1) % SIL_SIEVE_RT_MAX_Q;
        if (rt->q_count[l] < SIL_SIEVE_RT_MAX_Q) rt->q_count[l]++;
    }
}

static inline void sil_sieve_rt_load_k(SilKvType kv_type, const float* kf32, const uint16_t* kf16,
                                       const int8_t* ki8, const float* ksc,
                                       int l, int max_seq, int n_kv, int hd, int t, int kvh, float* dst) {
    int kv_dim = n_kv * hd;
    size_t toff = ((size_t)l * (size_t)max_seq + (size_t)t) * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
    if (kv_type == SIL_KV_FP16 && kf16) {
        for (int i = 0; i < hd; i++) dst[i] = sil_fp16_to_fp32(kf16[toff + (size_t)i]);
    } else if (kv_type == SIL_KV_INT8 && ki8 && ksc) {
        float sc = ksc[((size_t)l * (size_t)max_seq + (size_t)t) * (size_t)n_kv + (size_t)kvh];
        for (int i = 0; i < hd; i++) dst[i] = (float)ki8[toff + (size_t)i] * sc;
    } else if (kf32) {
        memcpy(dst, kf32 + toff, (size_t)hd * sizeof(float));
    }
}

static inline void sil_sieve_rt_ensure_index(SilSieveKvRt* rt, int l, int pos, SilKvType kv_type,
                                             const float* kf32, const uint16_t* kf16,
                                             const int8_t* ki8, const float* ksc) {
    if (!rt || l < rt->dense_layers || l >= rt->n_layers) return;
    int min_active = rt->sink_toks + rt->budget + rt->recent_win;
    if (pos < min_active) return;
    int upto = pos + 1 - rt->recent_win;
    if (rt->indexed_upto[l] > 0 && upto - rt->indexed_upto[l] < rt->rebuild_stride) return;
    int span = upto - rt->sink_toks;
    if (span < rt->n_clusters) return;

    int hd = rt->head_dim;
    int n_q = rt->q_count[l];
    float* q_mean = (float*)calloc((size_t)hd, sizeof(float));
    float* chol = NULL;
    float* kbuf = (float*)malloc((size_t)span * (size_t)hd * sizeof(float));
    if (!q_mean || !kbuf) { free(q_mean); free(kbuf); return; }

    if (!rt->use_iso && n_q >= 8) {
        chol = (float*)malloc((size_t)hd * (size_t)hd * sizeof(float));
        if (chol) {
            const float* ql = rt->q_ring + (size_t)l * SIL_SIEVE_RT_MAX_Q * (size_t)hd;
            if (sil_sieve_fit_metric(ql, n_q, hd, rt->reg, q_mean, chol) != 0) {
                free(chol);
                chol = NULL;
            }
        }
    }

    int nc = rt->n_clusters;
    if (nc > span / 2) nc = span / 2;
    if (nc < 2) nc = 2;
    for (int kvh = 0; kvh < rt->n_kv_heads; kvh++) {
        for (int i = 0; i < span; i++) {
            sil_sieve_rt_load_k(kv_type, kf32, kf16, ki8, ksc,
                                l, rt->max_seq_len, rt->n_kv_heads, hd,
                                rt->sink_toks + i, kvh, kbuf + (size_t)i * (size_t)hd);
        }
        SilSieveIndex* dst = &rt->indices[l * rt->n_kv_heads + kvh];
        sil_sieve_free(dst);
        sil_sieve_build_index(kbuf, span, hd, nc, chol ? q_mean : NULL, chol,
                              chol ? rt->imp_temp : 0.0f, SIL_SIEVE_RT_ITERS, dst);
    }
    rt->indexed_upto[l] = upto;
    free(kbuf);
    free(chol);
    free(q_mean);
}

/* Returns 0 to signal exact dense attention, or >0 count of key indices written to out_idx. */
static inline int sil_sieve_rt_select_keys(const SilSieveKvRt* rt, int l, int kvh,
                                           const float* qh, int pos,
                                           int32_t* out_idx, int max_out) {
    if (!rt || l < rt->dense_layers || l >= rt->n_layers || kvh < 0 || kvh >= rt->n_kv_heads) return 0;
    int upto = rt->indexed_upto[l];
    if (upto <= rt->sink_toks || pos < rt->sink_toks + rt->budget + rt->recent_win) return 0;
    const SilSieveIndex* idx = &rt->indices[l * rt->n_kv_heads + kvh];
    if (!idx->centroids || idx->n_clusters <= 0 || idx->n_keys <= 0) return 0;

    int tail_len = (pos + 1) - upto;
    if (tail_len < 0) tail_len = 0;
    if (rt->sink_toks + rt->budget + tail_len >= pos + 1 ||
        rt->sink_toks + rt->budget + tail_len > max_out) return 0;

    int nc = idx->n_clusters;
    int hd = rt->head_dim;
    float cscores[128];
    int order[128];
    if (nc > 128) return 0;
    for (int c = 0; c < nc; c++) {
        const float* cent = idx->centroids + (size_t)c * (size_t)hd;
        float dot = 0.0f;
        for (int i = 0; i < hd; i++) dot += qh[i] * cent[i];
        cscores[c] = dot;
        order[c] = c;
    }
    for (int i = 1; i < nc; i++) {
        int oi = order[i];
        float si = cscores[oi];
        int j = i - 1;
        while (j >= 0 && cscores[order[j]] < si) { order[j + 1] = order[j]; j--; }
        order[j + 1] = oi;
    }

    int n_out = 0;
    for (int t = 0; t < rt->sink_toks && t <= pos && n_out < max_out; t++) out_idx[n_out++] = t;
    int picked = 0;
    for (int ci = 0; ci < nc && picked < rt->budget && n_out < max_out; ci++) {
        int c = order[ci];
        int s = idx->offsets[c], e = idx->offsets[c + 1];
        for (int p = s; p < e && picked < rt->budget && n_out < max_out; p++) {
            out_idx[n_out++] = rt->sink_toks + idx->members[p];
            picked++;
        }
    }
    for (int t = upto; t <= pos && n_out < max_out; t++) out_idx[n_out++] = t;
    return n_out;
}

#ifdef __cplusplus
}
#endif

#endif /* SIL_SIEVE_KV_RUNTIME_H */
