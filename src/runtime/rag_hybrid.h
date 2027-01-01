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
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
#include <immintrin.h>
#endif

#define SIL_RAG_VERSION_V2   2u
#define SIL_RAG_VEC_HAS_BIN  1u
#define SIL_RAG_VEC_HAS_INT8 2u
#define SIL_RAG_VEC_HAS_IVF  4u

typedef struct {
    uint32_t n_lists;         /* Number of binary k-means centroids (<= 256) */
    uint32_t n_words;         /* uint64_t words per binary vector (vec_dim / 64) */
    uint64_t off_centroids;   /* n_lists * n_words * sizeof(uint64_t) */
    uint64_t off_list_off;    /* (n_lists + 1) * sizeof(uint32_t) */
    uint64_t off_list_ids;    /* n_docs * sizeof(int32_t) */
    uint64_t off_list_bins;   /* n_docs * n_words * sizeof(uint64_t) */
} SilRagIvfExt; /* 40 bytes */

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

static inline int32_t sil_rag_dot_i8(const int8_t* a, const int8_t* b, int dim) {
    int i = 0;
    int32_t total = 0;
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
    __m256i acc = _mm256_setzero_si256();
    for (; i + 16 <= dim; i += 16) {
        __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(a + i)));
        __m256i vb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b + i)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s4 = _mm_add_epi32(lo, hi);
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    total = _mm_cvtsi128_si32(s4);
#endif
    for (; i < dim; i++) total += (int32_t)a[i] * (int32_t)b[i];
    return total;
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
    if (q_bin) {
        uint32_t worst_dist = 0u;
        int worst_i = 0;
        if (n_words == 4) {
            uint64_t q0 = q_bin[0], q1 = q_bin[1], q2 = q_bin[2], q3 = q_bin[3];
            for (int32_t d = 0; d < n_docs; d++) {
                const uint64_t* db = bin_vecs + (size_t)d * 4u;
                uint32_t dist = sil_rag_popcnt64(q0 ^ db[0]) + sil_rag_popcnt64(q1 ^ db[1])
                              + sil_rag_popcnt64(q2 ^ db[2]) + sil_rag_popcnt64(q3 ^ db[3]);
                if (n_cand == coarse_k && dist >= worst_dist) continue;
                float sc = (float)(dim - (int)dist);
                if (n_cand < coarse_k) {
                    cands[n_cand].doc_id = d; cands[n_cand].score = sc;
                    if (n_cand == 0 || dist > worst_dist) { worst_dist = dist; worst_i = n_cand; }
                    n_cand++;
                } else {
                    cands[worst_i].doc_id = d; cands[worst_i].score = sc;
                    worst_dist = (uint32_t)(dim - (int)cands[0].score); worst_i = 0;
                    for (int i = 1; i < coarse_k; i++) {
                        uint32_t di = (uint32_t)(dim - (int)cands[i].score);
                        if (di > worst_dist) { worst_dist = di; worst_i = i; }
                    }
                }
            }
        } else {
            for (int32_t d = 0; d < n_docs; d++) {
                const uint64_t* db = bin_vecs + (size_t)d * (size_t)n_words;
                uint32_t dist = 0u;
                for (int w = 0; w < n_words; w++) dist += sil_rag_popcnt64(q_bin[w] ^ db[w]);
                if (n_cand == coarse_k && dist >= worst_dist) continue;
                float sc = (float)(dim - (int)dist);
                if (n_cand < coarse_k) {
                    cands[n_cand].doc_id = d; cands[n_cand].score = sc;
                    if (n_cand == 0 || dist > worst_dist) { worst_dist = dist; worst_i = n_cand; }
                    n_cand++;
                } else {
                    cands[worst_i].doc_id = d; cands[worst_i].score = sc;
                    worst_dist = (uint32_t)(dim - (int)cands[0].score); worst_i = 0;
                    for (int i = 1; i < coarse_k; i++) {
                        uint32_t di = (uint32_t)(dim - (int)cands[i].score);
                        if (di > worst_dist) { worst_dist = di; worst_i = i; }
                    }
                }
            }
        }
    } else if (q_i8 && int8_scales) {
        float min_s = 0.0f;
        int min_i = 0;
        for (int32_t d = 0; d < n_docs; d++) {
            int32_t dot = sil_rag_dot_i8(q_i8, int8_vecs + (size_t)d * (size_t)dim, dim);
            float sc = (float)dot * q_scale * int8_scales[d];
            if (n_cand == coarse_k && sc <= min_s) continue;
            if (n_cand < coarse_k) {
                cands[n_cand].doc_id = d; cands[n_cand].score = sc;
                if (n_cand == 0 || sc < min_s) { min_s = sc; min_i = n_cand; }
                n_cand++;
            } else {
                cands[min_i].doc_id = d; cands[min_i].score = sc;
                min_s = cands[0].score; min_i = 0;
                for (int i = 1; i < coarse_k; i++) {
                    if (cands[i].score < min_s) { min_s = cands[i].score; min_i = i; }
                }
            }
        }
    }

    if (q_bin && q_i8 && int8_scales) {
        for (int i = 0; i < n_cand; i++) {
            int32_t d = cands[i].doc_id;
            int32_t dot = sil_rag_dot_i8(q_i8, int8_vecs + (size_t)d * (size_t)dim, dim);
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

/* Reciprocal Rank Fusion: score(d) = bm25_w/(rrf_k + r_bm25) + dense_w/(rrf_k + r_dense). */
static inline int sil_rag_rrf_fuse_w(
    const int32_t* bm25_ids, int n_bm25,
    const int32_t* dense_ids, int n_dense,
    uint32_t rrf_k, float bm25_w, float dense_w,
    int out_k, int32_t* out_ids, float* out_scores
) {
    if (out_k <= 0 || !out_ids) return 0;
    float kf = (rrf_k > 0u) ? (float)rrf_k : 60.0f;
    int max_u = ((bm25_w > 0.0f) ? n_bm25 : 0) + ((dense_w > 0.0f) ? n_dense : 0);
    if (max_u <= 0) return 0;
    SilRagRankItem* fused = (SilRagRankItem*)malloc((size_t)max_u * sizeof(SilRagRankItem));
    if (!fused) return 0;
    int n_u = 0;
    if (bm25_w > 0.0f) {
        for (int r = 0; r < n_bm25; r++) {
            int32_t d = bm25_ids[r];
            float add = bm25_w / (kf + (float)(r + 1));
            int found = -1;
            for (int i = 0; i < n_u; i++) if (fused[i].doc_id == d) { found = i; break; }
            if (found >= 0) fused[found].score += add;
            else { fused[n_u].doc_id = d; fused[n_u].score = add; n_u++; }
        }
    }
    if (dense_w > 0.0f) {
        for (int r = 0; r < n_dense; r++) {
            int32_t d = dense_ids[r];
            float add = dense_w / (kf + (float)(r + 1));
            int found = -1;
            for (int i = 0; i < n_u; i++) if (fused[i].doc_id == d) { found = i; break; }
            if (found >= 0) fused[found].score += add;
            else { fused[n_u].doc_id = d; fused[n_u].score = add; n_u++; }
        }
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

static inline int sil_rag_rrf_fuse(
    const int32_t* bm25_ids, int n_bm25,
    const int32_t* dense_ids, int n_dense,
    uint32_t rrf_k, float alpha,
    int out_k, int32_t* out_ids, float* out_scores
) {
    return sil_rag_rrf_fuse_w(bm25_ids, n_bm25, dense_ids, n_dense, rrf_k, 1.0f, alpha, out_k, out_ids, out_scores);
}

static inline float sil_rag_cos_i8(
    const int8_t* q_i8, float q_scale,
    const int8_t* doc_i8, float doc_scale, int dim
) {
    int32_t dot = sil_rag_dot_i8(q_i8, doc_i8, dim);
    return (float)dot * q_scale * doc_scale;
}

static inline float sil_rag_hamming_to_cos(uint32_t dist, int dim) {
    if (dim <= 0) return 0.0f;
    float p = (float)dist / (float)dim;
    return cosf(3.14159265f * p);
}

static inline float sil_rag_cos_bin(const uint64_t* a, const uint64_t* b, int dim) {
    int n_words = dim >> 6;
    uint32_t dist = 0u;
    for (int w = 0; w < n_words; w++) dist += sil_rag_popcnt64(a[w] ^ b[w]);
    return sil_rag_hamming_to_cos(dist, dim);
}

/* Score-aware hybrid fusion:
 *   - BM25 pool (n_bm25 > 0): bm25_w * (bm_score / bm_max) + dense_w * max(0, cos)
 *   - Global dense-only candidates: enter if n_bm25 == 0 (BM25 gated empty) or cos >= tau_rescue
 * Preserves BM25 score margins and uses exact int8 cosine separation across the BM25 pool. */
static inline int sil_rag_score_fuse(
    const int32_t* bm25_ids, const float* bm25_scores, const float* bm25_cos, int n_bm25,
    const int32_t* dense_ids, const float* dense_cos, int n_dense,
    float bm25_w, float dense_w, float tau_rescue, float rescue_w,
    float bm25_cos_floor, float dense_cos_floor,
    int out_k, int32_t* out_ids, float* out_scores
) {
    if (out_k <= 0 || !out_ids) return 0;
    int max_u = ((bm25_w > 0.0f) ? n_bm25 : 0) + ((dense_w > 0.0f) ? n_dense : 0);
    if (max_u <= 0) return 0;
    SilRagRankItem* fused = (SilRagRankItem*)malloc((size_t)max_u * sizeof(SilRagRankItem));
    if (!fused) return 0;
    int n_u = 0;
    float bm_max = (bm25_w > 0.0f && n_bm25 > 0 && bm25_scores && bm25_scores[0] > 1e-6f) ? bm25_scores[0] : 1.0f;
    if (bm25_w > 0.0f) {
        for (int i = 0; i < n_bm25; i++) {
            float raw_c = bm25_cos ? bm25_cos[i] : 0.0f;
            if (bm25_cos_floor > 0.0f && bm25_cos && raw_c < bm25_cos_floor) continue;
            float c = (raw_c > 0.0f) ? raw_c : 0.0f;
            float bm_n = bm25_scores ? (bm25_scores[i] / bm_max) : 0.0f;
            fused[n_u].doc_id = bm25_ids[i];
            fused[n_u].score = bm25_w * bm_n + dense_w * c;
            n_u++;
        }
    }
    if (dense_w > 0.0f && dense_ids) {
        int bm_empty = (bm25_w <= 0.0f || n_bm25 == 0);
        for (int j = 0; j < n_dense; j++) {
            int32_t d = dense_ids[j];
            float c = dense_cos ? dense_cos[j] : 0.0f;
            int dup = 0;
            for (int i = 0; i < n_u; i++) { if (fused[i].doc_id == d) { dup = 1; break; } }
            if (dup) continue;
            if (bm_empty) {
                if (c <= 0.0f || c < dense_cos_floor) continue;
                fused[n_u].doc_id = d;
                fused[n_u].score = c;
                n_u++;
            } else if (c >= tau_rescue && rescue_w > 0.0f) {
                fused[n_u].doc_id = d;
                fused[n_u].score = rescue_w * (c - tau_rescue);
                n_u++;
            }
        }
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

static inline int sil_rag_hybrid_fuse_vecs(
    int32_t n_docs, int dim,
    const uint64_t* bin_vecs, const int8_t* int8_vecs, const float* int8_scales,
    const float* q_vec,
    const int32_t* bm_ids, const float* bm_scores, int nb,
    float bm25_w, float alpha, float tau_rescue, float rescue_w,
    float bm25_cos_floor, float dense_cos_floor,
    uint32_t rrf_k, int use_rrf,
    int out_k, int32_t* out_ids, float* out_scores
) {
    int32_t dn_ids[64];
    float dn_cos[64];
    int nd = (alpha > 0.0f) ? sil_rag_dense_search_bin_int8(
        n_docs, dim, bin_vecs, int8_vecs, int8_scales, q_vec, 512, 64, dn_ids, dn_cos) : 0;
    if (use_rrf || (!int8_vecs && !bin_vecs))
        return sil_rag_rrf_fuse_w(bm_ids, nb, dn_ids, nd, rrf_k, bm25_w, alpha, out_k, out_ids, out_scores);
    float bm_cos[64];
    memset(bm_cos, 0, sizeof(bm_cos));
    if (int8_vecs && int8_scales) {
        if (nb > 0 && alpha > 0.0f) {
            int8_t* q_i8 = (int8_t*)malloc((size_t)dim);
            if (q_i8) {
                float q_sc = 0.0f;
                sil_rag_quantize_int8(q_vec, dim, q_i8, &q_sc);
                for (int i = 0; i < nb && i < 64; i++) {
                    int32_t d = bm_ids[i];
                    if (d >= 0 && d < n_docs)
                        bm_cos[i] = sil_rag_cos_i8(q_i8, q_sc, int8_vecs + (size_t)d * (size_t)dim, int8_scales[d], dim);
                }
                free(q_i8);
            }
        }
    } else if (bin_vecs && alpha > 0.0f) {
        int n_words = dim >> 6;
        for (int i = 0; i < nd; i++) {
            int32_t agree = (int32_t)lrintf(dn_cos[i]);
            uint32_t dist = (agree < dim) ? (uint32_t)(dim - agree) : 0u;
            dn_cos[i] = sil_rag_hamming_to_cos(dist, dim);
        }
        uint64_t* q_bin = (uint64_t*)malloc((size_t)n_words * sizeof(uint64_t));
        if (q_bin && nb > 0) {
            sil_rag_quantize_bin(q_vec, dim, q_bin);
            for (int i = 0; i < nb && i < 64; i++) {
                int32_t d = bm_ids[i];
                if (d >= 0 && d < n_docs)
                    bm_cos[i] = sil_rag_cos_bin(q_bin, bin_vecs + (size_t)d * (size_t)n_words, dim);
            }
        }
        free(q_bin);
    }
    return sil_rag_score_fuse(bm_ids, bm_scores, bm_cos, nb, dn_ids, dn_cos, nd,
                              bm25_w, alpha, tau_rescue, rescue_w,
                              bm25_cos_floor, dense_cos_floor, out_k, out_ids, out_scores);
}

#endif
