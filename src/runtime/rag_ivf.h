#ifndef SIL_RAG_IVF_H
#define SIL_RAG_IVF_H

/* Optional deterministic 256-centroid binary IVF index for SILRAG v2 (SIL_RAG_VEC_HAS_IVF).
 * Cuts streaming HDD/CD-ROM/SD bytes read per dense query by ~16x (reads 8 KB centroids
 * + n_probe contiguous posting slices instead of scanning every document vector). */

#include "runtime/rag_hybrid.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t  n_lists;
    uint32_t  n_words;
    uint64_t* centroids; /* [n_lists, n_words] */
    uint32_t* list_off;  /* [n_lists + 1] */
    int32_t*  list_ids;  /* [n_docs] */
    uint64_t* list_bins; /* [n_docs, n_words] */
} SilRagIvfIndex;

static inline void sil_rag_ivf_free(SilRagIvfIndex* ivf) {
    if (!ivf) return;
    free(ivf->centroids); free(ivf->list_off);
    free(ivf->list_ids); free(ivf->list_bins);
    memset(ivf, 0, sizeof(*ivf));
}

static inline int sil_rag_ivf_build(int32_t n_docs, int dim, const uint64_t* bin_vecs,
                                    int n_iters, SilRagIvfIndex* out) {
    memset(out, 0, sizeof(*out));
    if (n_docs <= 0 || dim <= 0 || (dim & 63) != 0 || !bin_vecs) return -1;
    uint32_t n_words = (uint32_t)(dim >> 6);
    uint32_t n_lists = (n_docs >= 64) ? (uint32_t)(n_docs / 64) : 1u;
    if (n_lists > 256u) n_lists = 256u;
    if (n_iters <= 0) n_iters = 8;

    uint64_t* cents = (uint64_t*)calloc((size_t)n_lists * n_words, sizeof(uint64_t));
    uint32_t* assign = (uint32_t*)calloc((size_t)n_docs, sizeof(uint32_t));
    uint32_t* counts = (uint32_t*)calloc((size_t)n_lists, sizeof(uint32_t));
    uint32_t* bit_cnt = (uint32_t*)calloc((size_t)n_lists * (size_t)dim, sizeof(uint32_t));
    if (!cents || !assign || !counts || !bit_cnt) {
        free(cents); free(assign); free(counts); free(bit_cnt); return -1;
    }
    /* Deterministic evenly-spaced centroid seeding */
    for (uint32_t c = 0u; c < n_lists; c++) {
        uint32_t d = (uint32_t)(((uint64_t)c * (uint64_t)n_docs) / (uint64_t)n_lists);
        memcpy(cents + (size_t)c * n_words, bin_vecs + (size_t)d * n_words, (size_t)n_words * sizeof(uint64_t));
    }
    for (int it = 0; it < n_iters; it++) {
        memset(counts, 0, (size_t)n_lists * sizeof(uint32_t));
        memset(bit_cnt, 0, (size_t)n_lists * (size_t)dim * sizeof(uint32_t));
        for (int32_t d = 0; d < n_docs; d++) {
            const uint64_t* dv = bin_vecs + (size_t)d * n_words;
            uint32_t best_c = 0u, best_dist = 0xFFFFFFFFu;
            for (uint32_t c = 0u; c < n_lists; c++) {
                const uint64_t* cv = cents + (size_t)c * n_words;
                uint32_t dist = 0u;
                for (uint32_t w = 0u; w < n_words; w++) dist += sil_rag_popcnt64(dv[w] ^ cv[w]);
                if (dist < best_dist) { best_dist = dist; best_c = c; }
            }
            assign[d] = best_c;
            counts[best_c]++;
            uint32_t* bc = bit_cnt + (size_t)best_c * (size_t)dim;
            for (uint32_t w = 0u; w < n_words; w++) {
                uint64_t x = dv[w];
                for (int b = 0; b < 64; b++) if (x & (1ULL << b)) bc[w * 64u + (uint32_t)b]++;
            }
        }
        for (uint32_t c = 0u; c < n_lists; c++) {
            if (counts[c] == 0u) continue;
            uint32_t half = counts[c] >> 1;
            const uint32_t* bc = bit_cnt + (size_t)c * (size_t)dim;
            uint64_t* cv = cents + (size_t)c * n_words;
            for (uint32_t w = 0u; w < n_words; w++) {
                uint64_t outw = 0ULL;
                for (int b = 0; b < 64; b++) {
                    uint32_t cnt = bc[w * 64u + (uint32_t)b];
                    if (cnt > half || (cnt == half && (counts[c] & 1u) == 0u && ((cv[w] >> b) & 1ULL)))
                        outw |= (1ULL << b);
                }
                cv[w] = outw;
            }
        }
    }
    uint32_t* list_off = (uint32_t*)calloc((size_t)n_lists + 1u, sizeof(uint32_t));
    int32_t* list_ids = (int32_t*)malloc((size_t)n_docs * sizeof(int32_t));
    uint64_t* list_bins = (uint64_t*)malloc((size_t)n_docs * (size_t)n_words * sizeof(uint64_t));
    uint32_t* cur = (uint32_t*)calloc((size_t)n_lists, sizeof(uint32_t));
    if (!list_off || !list_ids || !list_bins || !cur) {
        free(cents); free(assign); free(counts); free(bit_cnt);
        free(list_off); free(list_ids); free(list_bins); free(cur);
        return -1;
    }
    for (uint32_t c = 0u; c < n_lists; c++) { list_off[c + 1u] = list_off[c] + counts[c]; cur[c] = list_off[c]; }
    for (int32_t d = 0; d < n_docs; d++) {
        uint32_t pos = cur[assign[d]]++;
        list_ids[pos] = d;
        memcpy(list_bins + (size_t)pos * n_words, bin_vecs + (size_t)d * n_words, (size_t)n_words * sizeof(uint64_t));
    }
    free(assign); free(counts); free(bit_cnt); free(cur);
    out->n_lists = n_lists; out->n_words = n_words;
    out->centroids = cents; out->list_off = list_off;
    out->list_ids = list_ids; out->list_bins = list_bins;
    return 0;
}

static inline uint64_t sil_rag_ivf_align8(uint64_t x) { return (x + 7ULL) & ~7ULL; }

static inline int sil_rag_ivf_pad0(FILE* f, uint64_t n) {
    static const uint8_t z[8] = {0};
    while (n > 0ULL) {
        size_t w = (n > 8ULL) ? 8u : (size_t)n;
        if (fwrite(z, 1, w, f) != w) return -1;
        n -= (uint64_t)w;
    }
    return 0;
}

static inline void sil_rag_ivf_plan(const SilRagIvfIndex* ivf, int32_t n_docs, uint64_t start_off,
                                    SilRagIvfExt* ext, uint64_t* out_end) {
    memset(ext, 0, sizeof(*ext));
    ext->n_lists = ivf->n_lists;
    ext->n_words = ivf->n_words;
    uint64_t cur = sil_rag_ivf_align8(start_off + sizeof(*ext));
    uint64_t sz_c = (uint64_t)ivf->n_lists * ivf->n_words * sizeof(uint64_t);
    uint64_t sz_o = (uint64_t)(ivf->n_lists + 1u) * sizeof(uint32_t);
    uint64_t sz_i = (uint64_t)n_docs * sizeof(int32_t);
    uint64_t sz_b = (uint64_t)n_docs * ivf->n_words * sizeof(uint64_t);
    ext->off_centroids = cur; cur = sil_rag_ivf_align8(cur + sz_c);
    ext->off_list_off = cur;  cur = sil_rag_ivf_align8(cur + sz_o);
    ext->off_list_ids = cur;  cur = sil_rag_ivf_align8(cur + sz_i);
    ext->off_list_bins = cur; cur = sil_rag_ivf_align8(cur + sz_b);
    *out_end = cur;
}

static inline int sil_rag_ivf_write(FILE* f, const SilRagIvfIndex* ivf, int32_t n_docs,
                                    const SilRagIvfExt* ext, uint64_t* pos_io) {
    uint64_t pos = *pos_io;
    uint64_t sz_c = (uint64_t)ivf->n_lists * ivf->n_words * sizeof(uint64_t);
    uint64_t sz_o = (uint64_t)(ivf->n_lists + 1u) * sizeof(uint32_t);
    uint64_t sz_i = (uint64_t)n_docs * sizeof(int32_t);
    uint64_t sz_b = (uint64_t)n_docs * ivf->n_words * sizeof(uint64_t);
    if (fwrite(ext, 1, sizeof(*ext), f) != sizeof(*ext)) return -1;
    pos += sizeof(*ext);
    if (sil_rag_ivf_pad0(f, ext->off_centroids - pos) != 0) return -1;
    pos = ext->off_centroids;
    if (fwrite(ivf->centroids, 1, (size_t)sz_c, f) != (size_t)sz_c) return -1;
    pos += sz_c;
    if (sil_rag_ivf_pad0(f, ext->off_list_off - pos) != 0) return -1;
    pos = ext->off_list_off;
    if (fwrite(ivf->list_off, 1, (size_t)sz_o, f) != (size_t)sz_o) return -1;
    pos += sz_o;
    if (sil_rag_ivf_pad0(f, ext->off_list_ids - pos) != 0) return -1;
    pos = ext->off_list_ids;
    if (fwrite(ivf->list_ids, 1, (size_t)sz_i, f) != (size_t)sz_i) return -1;
    pos += sz_i;
    if (sil_rag_ivf_pad0(f, ext->off_list_bins - pos) != 0) return -1;
    pos = ext->off_list_bins;
    if (fwrite(ivf->list_bins, 1, (size_t)sz_b, f) != (size_t)sz_b) return -1;
    pos += sz_b;
    *pos_io = pos;
    return 0;
}

typedef struct { uint32_t list_id; uint32_t dist; } SilRagIvfProbe;
static inline int sil_rag_ivf_probe_cmp(const void* a, const void* b) {
    uint32_t da = ((const SilRagIvfProbe*)a)->dist, db = ((const SilRagIvfProbe*)b)->dist;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static inline int sil_rag_ivf_fseek64(FILE* f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (long long)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

/* Streaming IVF coarse Hamming search: reads 8 KB centroids + n_probe list slices only. */
static inline int sil_rag_ivf_stream_coarse(
    FILE* fp, uint32_t n_lists, uint32_t n_words,
    uint64_t off_cents, uint64_t off_lo, uint64_t off_li, uint64_t off_lb,
    const uint64_t* q_bin, int dim, int n_probe, int coarse_k,
    SilRagRankItem* cands, uint64_t* out_bytes_read
) {
    if (!fp || n_lists == 0u || n_words == 0u || !q_bin || coarse_k <= 0) return 0;
    if (n_probe < 1) n_probe = 1;
    if ((uint32_t)n_probe > n_lists) n_probe = (int)n_lists;
    uint64_t bytes = 0ULL;
    size_t c_sz = (size_t)n_lists * n_words * sizeof(uint64_t);
    size_t o_sz = (size_t)(n_lists + 1u) * sizeof(uint32_t);
    uint64_t* cents = (uint64_t*)malloc(c_sz);
    uint32_t* lo = (uint32_t*)malloc(o_sz);
    SilRagIvfProbe* pr = (SilRagIvfProbe*)malloc((size_t)n_lists * sizeof(SilRagIvfProbe));
    if (!cents || !lo || !pr) { free(cents); free(lo); free(pr); return 0; }
    if (sil_rag_ivf_fseek64(fp, off_cents) != 0 || fread(cents, 1, c_sz, fp) != c_sz ||
        sil_rag_ivf_fseek64(fp, off_lo) != 0 || fread(lo, 1, o_sz, fp) != o_sz) {
        free(cents); free(lo); free(pr); return 0;
    }
    bytes += (uint64_t)(c_sz + o_sz);
    for (uint32_t c = 0u; c < n_lists; c++) {
        uint32_t dist = 0u;
        const uint64_t* cv = cents + (size_t)c * n_words;
        for (uint32_t w = 0u; w < n_words; w++) dist += sil_rag_popcnt64(q_bin[w] ^ cv[w]);
        pr[c].list_id = c; pr[c].dist = dist;
    }
    if (n_lists > 1u) qsort(pr, (size_t)n_lists, sizeof(SilRagIvfProbe), sil_rag_ivf_probe_cmp);
    int n_cand = 0, worst_i = 0; uint32_t worst_dist = 0u;
    size_t row_b = (size_t)n_words * sizeof(uint64_t);
    for (int pi = 0; pi < n_probe; pi++) {
        uint32_t c = pr[pi].list_id, beg = lo[c], end = lo[c + 1u];
        if (end <= beg) continue;
        size_t cnt = (size_t)(end - beg);
        int32_t* ids = (int32_t*)malloc(cnt * sizeof(int32_t));
        uint64_t* bins = (uint64_t*)malloc(cnt * row_b);
        if (ids && bins &&
            sil_rag_ivf_fseek64(fp, off_li + (uint64_t)beg * sizeof(int32_t)) == 0 &&
            fread(ids, sizeof(int32_t), cnt, fp) == cnt &&
            sil_rag_ivf_fseek64(fp, off_lb + (uint64_t)beg * row_b) == 0 &&
            fread(bins, row_b, cnt, fp) == cnt) {
            bytes += (uint64_t)(cnt * (sizeof(int32_t) + row_b));
            for (size_t k = 0; k < cnt; k++) {
                uint32_t dist = 0u;
                const uint64_t* db = bins + k * n_words;
                for (uint32_t w = 0u; w < n_words; w++) dist += sil_rag_popcnt64(q_bin[w] ^ db[w]);
                if (n_cand == coarse_k && dist >= worst_dist) continue;
                float sc = (float)(dim - (int)dist);
                if (n_cand < coarse_k) {
                    cands[n_cand].doc_id = ids[k]; cands[n_cand].score = sc;
                    if (n_cand == 0 || dist > worst_dist) { worst_dist = dist; worst_i = n_cand; }
                    n_cand++;
                } else {
                    cands[worst_i].doc_id = ids[k]; cands[worst_i].score = sc;
                    worst_dist = (uint32_t)(dim - (int)cands[0].score); worst_i = 0;
                    for (int i = 1; i < coarse_k; i++) {
                        uint32_t di = (uint32_t)(dim - (int)cands[i].score);
                        if (di > worst_dist) { worst_dist = di; worst_i = i; }
                    }
                }
            }
        }
        free(ids); free(bins);
    }
    free(cents); free(lo); free(pr);
    if (out_bytes_read) *out_bytes_read = bytes;
    return n_cand;
}

#endif
