#ifndef SIL_RAG_HYBRID_H
#define SIL_RAG_HYBRID_H

/* Header-only pure C99 primitives for SILRAG v2 Hybrid BM25F + Binary/Int8 Dense Retrieval.
 * Zero external dependencies and zero extra .c link units (keeps gen_reference / WASM / Xbox green).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SIL_RAG_VERSION_V2   2u
#define SIL_RAG_VEC_HAS_BIN  1u
#define SIL_RAG_VEC_HAS_INT8 2u

typedef struct {
    uint32_t vec_dim;         /* Embedding dimension (multiple of 64 for binary packing) */
    uint32_t vec_flags;       /* SIL_RAG_VEC_HAS_BIN | SIL_RAG_VEC_HAS_INT8 */
    uint32_t rrf_k;           /* Reciprocal Rank Fusion constant (default 60) */
    uint32_t reserved0;
    uint64_t off_bin_vecs;    /* n_docs * (vec_dim / 64) * sizeof(uint64_t) */
    uint64_t off_int8_vecs;   /* n_docs * vec_dim * sizeof(int8_t) */
    uint64_t off_int8_scales; /* n_docs * sizeof(float) */
} SilRagV2Ext; /* 40 bytes */

typedef struct {
    int32_t doc_id;
    float   score;
} SilRagRankItem;

static inline uint32_t sil_rag_popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (uint32_t)((x * 0x0101010101010101ULL) >> 56);
#endif
}

static inline int sil_rag_quantize_bin(const float* v, int dim, uint64_t* out_words) {
    if (!v || !out_words || dim <= 0 || (dim & 63) != 0) return -1;
    int n_words = dim >> 6;
    for (int w = 0; w < n_words; w++) {
        uint64_t bits = 0ULL;
        const float* base = v + (size_t)w * 64u;
        for (int b = 0; b < 64; b++) {
            if (base[b] >= 0.0f) bits |= (1ULL << b);
        }
        out_words[w] = bits;
    }
    return 0;
}

static inline int sil_rag_quantize_int8(const float* v, int dim, int8_t* out_q, float* out_scale) {
    if (!v || !out_q || !out_scale || dim <= 0) return -1;
    float amax = 0.0f;
    for (int i = 0; i < dim; i++) {
        float a = fabsf(v[i]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-12f) {
        memset(out_q, 0, (size_t)dim);
        *out_scale = 0.0f;
        return 0;
    }
    float scale = amax / 127.0f;
    float inv = 127.0f / amax;
    for (int i = 0; i < dim; i++) {
        int q = (int)lrintf(v[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out_q[i] = (int8_t)q;
    }
    *out_scale = scale;
    return 0;
}

static inline int sil_rag_rank_cmp_desc(const void* a, const void* b) {
    float sa = ((const SilRagRankItem*)a)->score;
    float sb = ((const SilRagRankItem*)b)->score;
    if (sa > sb) return -1;
    if (sa < sb) return 1;
    int32_t da = ((const SilRagRankItem*)a)->doc_id;
    int32_t db = ((const SilRagRankItem*)b)->doc_id;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

/* Brute-force 1-bit Hamming top-coarse_k scan + optional int8 dot-product rescore into out_k docs. */
static inline int sil_rag_dense_search_bin_int8(
    int32_t n_docs,
    int dim,
    const uint64_t* bin_vecs,
    const int8_t* int8_vecs,
    const float* int8_scales,
    const float* q_vec,
    int coarse_k,
    int out_k,
    int32_t* out_ids,
    float* out_scores
) {
    if (n_docs <= 0 || dim <= 0 || (dim & 63) != 0 || !q_vec || !out_ids || out_k <= 0) return 0;
    if (!bin_vecs && !int8_vecs) return 0;
    if (coarse_k < out_k) coarse_k = out_k;
    if (coarse_k > n_docs) coarse_k = n_docs;
    if (out_k > n_docs) out_k = n_docs;

    int n_words = dim >> 6;
    uint64_t* q_bin = NULL;
    int8_t* q_i8 = NULL;
    float q_scale = 0.0f;
    SilRagRankItem* cands = (SilRagRankItem*)malloc((size_t)coarse_k * sizeof(SilRagRankItem));
    if (!cands) return 0;

    if (bin_vecs) {
        q_bin = (uint64_t*)malloc((size_t)n_words * sizeof(uint64_t));
        if (!q_bin) { free(cands); return 0; }
        sil_rag_quantize_bin(q_vec, dim, q_bin);
    }
    if (int8_vecs) {
        q_i8 = (int8_t*)malloc((size_t)dim * sizeof(int8_t));
        if (!q_i8) { free(q_bin); free(cands); return 0; }
        sil_rag_quantize_int8(q_vec, dim, q_i8, &q_scale);
    }

    int n_cand = 0;
    for (int32_t d = 0; d < n_docs; d++) {
        float sc = 0.0f;
        if (q_bin) {
            const uint64_t* db = bin_vecs + (size_t)d * (size_t)n_words;
            uint32_t dist = 0u;
            for (int w = 0; w < n_words; w++) dist += sil_rag_popcnt64(q_bin[w] ^ db[w]);
            sc = (float)(dim - (int)dist);
        } else if (q_i8 && int8_scales) {
            const int8_t* dq = int8_vecs + (size_t)d * (size_t)dim;
            int32_t dot = 0;
            for (int i = 0; i < dim; i++) dot += (int32_t)q_i8[i] * (int32_t)dq[i];
            sc = (float)dot * q_scale * int8_scales[d];
        }
        if (n_cand < coarse_k) {
            cands[n_cand].doc_id = d;
            cands[n_cand].score = sc;
            n_cand++;
        } else {
            int min_i = 0;
            float min_s = cands[0].score;
            for (int i = 1; i < coarse_k; i++) {
                if (cands[i].score < min_s) { min_s = cands[i].score; min_i = i; }
            }
            if (sc > min_s) {
                cands[min_i].doc_id = d;
                cands[min_i].score = sc;
            }
        }
    }

    if (q_bin && q_i8 && int8_scales) {
        for (int i = 0; i < n_cand; i++) {
            int32_t d = cands[i].doc_id;
            const int8_t* dq = int8_vecs + (size_t)d * (size_t)dim;
            int32_t dot = 0;
            for (int k = 0; k < dim; k++) dot += (int32_t)q_i8[k] * (int32_t)dq[k];
            cands[i].score = (float)dot * q_scale * int8_scales[d];
        }
    }

    if (n_cand > 1) qsort(cands, (size_t)n_cand, sizeof(SilRagRankItem), sil_rag_rank_cmp_desc);
    int keep = (n_cand < out_k) ? n_cand : out_k;
    for (int i = 0; i < keep; i++) {
        out_ids[i] = cands[i].doc_id;
        if (out_scores) out_scores[i] = cands[i].score;
    }
    free(q_bin);
    free(q_i8);
    free(cands);
    return keep;
}

/* Reciprocal Rank Fusion: score(d) = 1/(rrf_k + r_bm25) + alpha/(rrf_k + r_dense). */
static inline int sil_rag_rrf_fuse(
    const int32_t* bm25_ids, int n_bm25,
    const int32_t* dense_ids, int n_dense,
    uint32_t rrf_k, float alpha,
    int out_k, int32_t* out_ids, float* out_scores
) {
    if (out_k <= 0 || !out_ids) return 0;
    float kf = (rrf_k > 0u) ? (float)rrf_k : 60.0f;
    int max_u = n_bm25 + n_dense;
    if (max_u <= 0) return 0;
    SilRagRankItem* fused = (SilRagRankItem*)malloc((size_t)max_u * sizeof(SilRagRankItem));
    if (!fused) return 0;
    int n_u = 0;

    for (int r = 0; r < n_bm25; r++) {
        int32_t d = bm25_ids[r];
        float add = 1.0f / (kf + (float)(r + 1));
        int found = -1;
        for (int i = 0; i < n_u; i++) {
            if (fused[i].doc_id == d) { found = i; break; }
        }
        if (found >= 0) fused[found].score += add;
        else { fused[n_u].doc_id = d; fused[n_u].score = add; n_u++; }
    }
    for (int r = 0; r < n_dense; r++) {
        int32_t d = dense_ids[r];
        float add = alpha / (kf + (float)(r + 1));
        int found = -1;
        for (int i = 0; i < n_u; i++) {
            if (fused[i].doc_id == d) { found = i; break; }
        }
        if (found >= 0) fused[found].score += add;
        else { fused[n_u].doc_id = d; fused[n_u].score = add; n_u++; }
    }
    if (n_u > 1) qsort(fused, (size_t)n_u, sizeof(SilRagRankItem), sil_rag_rank_cmp_desc);
    int keep = (n_u < out_k) ? n_u : out_k;
    for (int i = 0; i < keep; i++) {
        out_ids[i] = fused[i].doc_id;
        if (out_scores) out_scores[i] = fused[i].score;
    }
    free(fused);
    return keep;
}

#endif
