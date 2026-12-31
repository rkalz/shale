#ifndef SIL_RAG_DAAT_H
#define SIL_RAG_DAAT_H

/* Low-RAM Document-at-a-Time (DAAT) k-way merge for RAG_FMT_STREAM BM25F.
 * Replaces the O(n_docs) score/coverage arrays (~25 MB on 2.5M docs) with O(Q)
 * cursors (~4 KB + compressed posting slices) while producing exact bit-identical
 * BM25F scores, coverage, entity penalties, and top-128 candidate sets. */

#include "runtime/rag_internal.h"

typedef struct {
    uint8_t* buf;
    size_t   len;
    size_t   pos;
    uint32_t df;
    uint32_t idx;
    int32_t  doc_id;
    uint32_t tf;
    float    idf2;
    float    term_w;
    int      is_ent;
    int      exhausted;
} RagDaatCursor;

static inline void rag_daat_advance(RagDaatCursor* c) {
    if (c->idx >= c->df) { c->exhausted = 1; return; }
    uint32_t delta = uleb128_decode(c->buf, c->len, &c->pos);
    uint32_t tf_m1 = uleb128_decode(c->buf, c->len, &c->pos);
    c->doc_id = (c->idx == 0u) ? (int32_t)delta : (c->doc_id + (int32_t)delta);
    c->tf = tf_m1 + 1u;
    c->idx++;
}

static inline int rag_daat_load_term(const SilRagIndex* idx, const char* tok, size_t tlen,
                                     float term_w, int is_ent, RagDaatCursor* out, float* out_idf) {
    memset(out, 0, sizeof(*out));
    out->exhausted = 1;
    FILE* f = idx->fp;
    const SilRagHeader* h = &idx->shdr;
    int32_t flo = 0, fhi = (int32_t)idx->n_fences - 1, fbest = -1;
    while (flo <= fhi) {
        int32_t fmid = flo + (fhi - flo) / 2;
        int c = rag_cmp_key(idx->fence_keys[fmid], idx->fence_klens[fmid], tok, tlen);
        if (c <= 0) { fbest = fmid; flo = fmid + 1; }
        else fhi = fmid - 1;
    }
    if (fbest < 0) return 0;

    int32_t t_start = fbest * (int32_t)idx->fence_stride;
    int32_t t_end = t_start + (int32_t)idx->fence_stride;
    if (t_end > idx->n_terms) t_end = idx->n_terms;
    int32_t t_cnt = t_end - t_start;
    RagTermDisk blk[SIL_RAG_FENCE_STRIDE];
    if (t_cnt <= 0 || t_cnt > (int32_t)SIL_RAG_FENCE_STRIDE) return 0;
    if (rag_fseek64(f, h->off_terms + (uint64_t)t_start * sizeof(RagTermDisk)) != 0 ||
        fread(blk, sizeof(RagTermDisk), (size_t)t_cnt, f) != (size_t)t_cnt) return 0;

    uint32_t k0 = blk[0].key_off;
    uint32_t k_end = blk[t_cnt - 1].key_off + blk[t_cnt - 1].key_len + 1u;
    size_t k_sz = (k_end > k0) ? (size_t)(k_end - k0) : 0u;
    if (k_sz == 0u) return 0;
    char* kbuf = (char*)malloc(k_sz);
    if (!kbuf) return 0;
    if (rag_fseek64(f, h->off_key_pool + (uint64_t)k0) != 0 ||
        fread(kbuf, 1, k_sz, f) != k_sz) { free(kbuf); return 0; }

    int32_t lo = 0, hi = t_cnt - 1, hit_i = -1;
    while (lo <= hi) {
        int32_t mid = lo + (hi - lo) / 2;
        const char* key_ptr = kbuf + (blk[mid].key_off - k0);
        int c = rag_cmp_key(key_ptr, blk[mid].key_len, tok, tlen);
        if (c == 0) { hit_i = mid; break; }
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    free(kbuf);
    if (hit_i < 0) return 0;

    const RagTermDisk* rt = &blk[hit_i];
    uint64_t p_end = h->post_bytes;
    if (hit_i + 1 < t_cnt) p_end = blk[hit_i + 1].post_off;
    else if (t_start + t_cnt < idx->n_terms) {
        RagTermDisk nxt;
        if (rag_fseek64(f, h->off_terms + (uint64_t)(t_start + t_cnt) * sizeof(RagTermDisk)) == 0 &&
            fread(&nxt, sizeof(nxt), 1, f) == 1) p_end = nxt.post_off;
    }
    if (p_end <= rt->post_off || rt->df == 0u) return 0;
    size_t rsz = (size_t)(p_end - rt->post_off);
    uint8_t* rbuf = (uint8_t*)malloc(rsz);
    if (!rbuf) return 0;
    if (rag_fseek64(f, h->off_posts + rt->post_off) != 0 ||
        fread(rbuf, 1, rsz, f) != rsz) { free(rbuf); return 0; }

    out->buf = rbuf; out->len = rsz; out->pos = 0u;
    out->df = rt->df; out->idx = 0u; out->idf2 = rt->idf * rt->idf;
    out->term_w = term_w; out->is_ent = is_ent; out->exhausted = 0;
    *out_idf = rt->idf;
    rag_daat_advance(out);
    return 1;
}

static inline int rag_daat_score_stream(const SilRagIndex* idx, const RagTokList* qtoks,
                                        const RagTokList* q_ents, float idf_max,
                                        float* qidf2, float* out_tot_idf2,
                                        int* out_n_in, int* out_n_oov,
                                        RagHit* cands, int cand_cap) {
    RagDaatCursor cur[64];
    int n_cur = 0, n_ent_in = 0, n_oov = 0;
    float tot_idf2 = 0.0f;
    for (int qi = 0; qi < qtoks->n_toks && qi < 64; qi++) {
        const char* tok = qtoks->toks[qi];
        size_t tlen = qtoks->lens[qi];
        int is_ent = (rag_toklist_contains(q_ents, tok, tlen) >= 0) ? 1 : 0;
        float term_w = is_ent ? 1.5f : 1.0f;
        float idf = 0.0f;
        qidf2[qi] = 0.0f;
        if (rag_daat_load_term(idx, tok, tlen, term_w, is_ent, &cur[n_cur], &idf)) {
            qidf2[qi] = idf * idf;
            tot_idf2 += qidf2[qi];
            if (is_ent) n_ent_in++;
            n_cur++;
        } else {
            tot_idf2 += idf_max * idf_max;
            n_oov++;
        }
    }
    *out_tot_idf2 = tot_idf2;
    *out_n_in = n_cur;
    *out_n_oov = n_oov;
    if (n_cur == 0) return 0;

    const float k1 = 1.2f, b = 0.75f;
    const int apply_ent_pen = (idx->n_docs >= 64 && n_ent_in > 0) ? 1 : 0;
    int n_cand = 0;
    for (;;) {
        int32_t min_d = 0x7FFFFFFF;
        for (int i = 0; i < n_cur; i++) {
            if (!cur[i].exhausted && cur[i].doc_id < min_d) min_d = cur[i].doc_id;
        }
        if (min_d == 0x7FFFFFFF) break;
        float s = 0.0f, midf2 = 0.0f;
        int mcnt = 0, ecnt = 0;
        for (int i = 0; i < n_cur; i++) {
            if (!cur[i].exhausted && cur[i].doc_id == min_d) {
                if (min_d >= 0 && min_d < idx->n_docs) {
                    float tf = (float)cur[i].tf;
                    float norm = (float)idx->doc_dl16[min_d] / idx->avgdl;
                    if (idx->n_docs >= 64 && norm < 0.55f) norm = 0.55f;
                    s += cur[i].term_w * cur[i].idf2 * ((tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * norm)));
                    midf2 += cur[i].idf2;
                    if (mcnt < 255) mcnt++;
                    if (cur[i].is_ent && ecnt < 255) ecnt++;
                }
                rag_daat_advance(&cur[i]);
            }
        }
        if (s <= 0.0f) continue;
        if (apply_ent_pen && ecnt == 0) s *= 0.35f;
        if (n_cand < cand_cap) {
            cands[n_cand].doc_id = min_d; cands[n_cand].raw_bm25 = s; cands[n_cand].score = s;
            cands[n_cand].cov = (tot_idf2 > 0.0f) ? (midf2 / tot_idf2) : 0.0f;
            cands[n_cand].title_prec = 0.0f; cands[n_cand].matched_cnt = mcnt;
            n_cand++;
        } else {
            int min_i = 0; float min_s = cands[0].raw_bm25;
            for (int i = 1; i < cand_cap; i++) {
                if (cands[i].raw_bm25 < min_s) { min_s = cands[i].raw_bm25; min_i = i; }
            }
            if (s > min_s) {
                cands[min_i].doc_id = min_d; cands[min_i].raw_bm25 = s; cands[min_i].score = s;
                cands[min_i].cov = (tot_idf2 > 0.0f) ? (midf2 / tot_idf2) : 0.0f;
                cands[min_i].title_prec = 0.0f; cands[min_i].matched_cnt = mcnt;
            }
        }
    }
    for (int i = 0; i < n_cur; i++) free(cur[i].buf);
    return n_cand;
}

#endif
