#include "runtime/rag_internal.h"

typedef struct {
    int32_t  doc_id;
    int      rank;
    uint64_t off;
    uint32_t len;
} RagElevItem;

static int rag_elev_cmp(const void* a, const void* b) {
    uint64_t oa = ((const RagElevItem*)a)->off;
    uint64_t ob = ((const RagElevItem*)b)->off;
    return (oa < ob) ? -1 : ((oa > ob) ? 1 : 0);
}

typedef struct {
    int32_t doc_id;
    float   score;
    float   raw_bm25;
    float   cov;         /* matched_idf2 / tot_query_idf2 */
    float   title_prec;  /* fraction of title tokens matched by raw query */
    int     matched_cnt;
} RagHit;

static int rag_hit_cmp_desc(const void* a, const void* b) {
    float sa = ((const RagHit*)a)->score;
    float sb = ((const RagHit*)b)->score;
    if (sa > sb) return -1;
    if (sa < sb) return 1;
    int32_t da = ((const RagHit*)a)->doc_id;
    int32_t db = ((const RagHit*)b)->doc_id;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}


static float rag_title_boost(const RagTokList* raw_q,
                             const char* hdr_buf, size_t hdr_len,
                             const RagTokList* qtoks, const float* qidf2,
                             float tot_idf2, float doc_cov, int n_q_terms,
                             float* out_title_prec) {
    *out_title_prec = 0.0f;
    if (!hdr_buf || hdr_len == 0u) return 1.0f;

    const char* tptr = NULL;
    size_t tlen = 0u;
    int has_title = rag_extract_title_span(hdr_buf, hdr_len, &tptr, &tlen);

    int t_tot = 0;
    int t_hit = 0;
    float title_idf2 = 0.0f;
    float sec_idf2 = 0.0f;
    int digit_mismatch = 0;

    int q_has_digit = 0;
    for (int i = 0; i < raw_q->n_toks; i++) {
        if (raw_q->lens[i] == 1u && raw_q->toks[i][0] >= '0' && raw_q->toks[i][0] <= '9') {
            q_has_digit = 1;
            break;
        }
    }

    if (has_title) {
        const char* pptr = NULL;
        const char* sptr = NULL;
        size_t plen = 0u, slen = 0u;
        rag_split_title_section(tptr, tlen, &pptr, &plen, &sptr, &slen);

        RagTokList ttoks;
        ttoks.n_toks = 0;
        rag_tokenize_with_digits(pptr, plen, 0, rag_toklist_cb, &ttoks);
        t_tot = ttoks.n_toks;
        for (int i = 0; i < ttoks.n_toks; i++) {
            const char* tk = ttoks.toks[i];
            size_t tl = ttoks.lens[i];
            if (rag_toklist_contains(raw_q, tk, tl) >= 0) {
                t_hit++;
            } else if (q_has_digit && tl == 1u && tk[0] >= '0' && tk[0] <= '9') {
                digit_mismatch = 1;
            }
            int qi = rag_toklist_contains(qtoks, tk, tl);
            if (qi >= 0 && qidf2[qi] > 0.0f) {
                title_idf2 += qidf2[qi];
            }
        }
        if (slen > 0u) {
            RagTokList sectoks;
            sectoks.n_toks = 0;
            rag_tokenize(sptr, slen, rag_toklist_cb, &sectoks);
            for (int i = 0; i < sectoks.n_toks; i++) {
                int qi = rag_toklist_contains(qtoks, sectoks.toks[i], sectoks.lens[i]);
                if (qi >= 0 && qidf2[qi] > 0.0f) {
                    sec_idf2 += qidf2[qi];
                }
            }
        }
    }

    /* Inspect first 96 bytes of body after ']' (or start of doc) for subject/acronym match */
    const char* bptr = hdr_buf;
    size_t blen = hdr_len;
    if (hdr_buf[0] == '[') {
        size_t lim = (hdr_len < 180u) ? hdr_len : 180u;
        for (size_t i = 1u; i < lim; i++) {
            if (hdr_buf[i] == ']') {
                bptr = hdr_buf + i + 1u;
                blen = hdr_len - (i + 1u);
                break;
            }
        }
    }
    while (blen > 0u && (*bptr == ' ' || *bptr == '\t' || *bptr == '\n')) {
        bptr++;
        blen--;
    }
    if (blen > 96u) blen = 96u;
    float subj_idf2 = 0.0f;
    if (blen > 0u) {
        RagTokList stoks;
        stoks.n_toks = 0;
        rag_tokenize(bptr, blen, rag_toklist_cb, &stoks);
        for (int i = 0; i < stoks.n_toks; i++) {
            int qi = rag_toklist_contains(qtoks, stoks.toks[i], stoks.lens[i]);
            if (qi >= 0 && qidf2[qi] > 0.0f) {
                subj_idf2 += qidf2[qi];
            }
        }
    }

    float title_cov = (tot_idf2 > 0.0f) ? (title_idf2 / tot_idf2) : 0.0f;
    float sec_cov = (tot_idf2 > 0.0f) ? (sec_idf2 / tot_idf2) : 0.0f;
    float title_prec = (t_tot > 0) ? ((float)t_hit / (float)t_tot) : 0.0f;
    float subj_cov = (tot_idf2 > 0.0f) ? (subj_idf2 / tot_idf2) : 0.0f;
    if (title_cov > 1.0f) title_cov = 1.0f;
    if (sec_cov > 1.0f) sec_cov = 1.0f;
    if (subj_cov > 1.0f) subj_cov = 1.0f;
    *out_title_prec = title_prec;

    float prec_w = title_prec * (0.45f * title_cov + 0.55f * doc_cov);
    if (t_tot == 1 && n_q_terms >= 2 && doc_cov < 0.70f && title_cov < 0.45f) {
        prec_w *= 0.30f;
        title_cov *= 0.45f;
    }
    float title_cov_w = (0.35f + 0.65f * title_prec) * title_cov;
    float sec_boost = 0.45f * (0.25f + 0.75f * title_prec) * sec_cov;
    float mult = 1.0f + 1.6f * title_cov_w + 1.4f * prec_w * (t_hit > 0 ? 1.0f : 0.0f) + 0.5f * subj_cov + sec_boost;
    if (digit_mismatch) mult *= 0.45f;
    return mult;
}

static int rag_score_stream_term(const SilRagIndex* idx, const char* tok, size_t tlen,
                                 float term_w, float* scores, float* doc_midf2,
                                 uint8_t* doc_mcnt, uint8_t* doc_ecnt, float* out_idf) {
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
    if (hit_i + 1 < t_cnt) {
        p_end = blk[hit_i + 1].post_off;
    } else if (t_start + t_cnt < idx->n_terms) {
        RagTermDisk nxt;
        if (rag_fseek64(f, h->off_terms + (uint64_t)(t_start + t_cnt) * sizeof(RagTermDisk)) == 0 &&
            fread(&nxt, sizeof(nxt), 1, f) == 1) {
            p_end = nxt.post_off;
        }
    }
    if (p_end <= rt->post_off || rt->df == 0u) return 0;
    size_t rsz = (size_t)(p_end - rt->post_off);
    uint8_t* rbuf = (uint8_t*)malloc(rsz);
    if (!rbuf) return 0;
    if (rag_fseek64(f, h->off_posts + rt->post_off) != 0 ||
        fread(rbuf, 1, rsz, f) != rsz) { free(rbuf); return 0; }

    const float k1 = 1.2f;
    const float b  = 0.75f;
    float idf2 = rt->idf * rt->idf;
    *out_idf = rt->idf;
    size_t ppos = 0u;
    int32_t doc_id = 0;
    for (uint32_t j = 0u; j < rt->df; j++) {
        uint32_t delta = uleb128_decode(rbuf, rsz, &ppos);
        uint32_t tf_m1 = uleb128_decode(rbuf, rsz, &ppos);
        doc_id = (j == 0u) ? (int32_t)delta : (doc_id + (int32_t)delta);
        if (doc_id >= 0 && doc_id < idx->n_docs) {
            float tf = (float)(tf_m1 + 1u);
            float norm = (float)idx->doc_dl16[doc_id] / idx->avgdl;
            if (idx->n_docs >= 64 && norm < 0.55f) norm = 0.55f;
            scores[doc_id] += term_w * idf2 * ((tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * norm)));
            doc_midf2[doc_id] += idf2;
            if (doc_mcnt[doc_id] < 255u) doc_mcnt[doc_id]++;
            if (doc_ecnt && doc_ecnt[doc_id] < 255u) doc_ecnt[doc_id]++;
        }
    }
    free(rbuf);
    return 1;
}

static int rag_score_candidates(const SilRagIndex* idx, const char* query,
                                RagHit* out_hits, int max_hits, int* out_n_hits) {
    *out_n_hits = 0;
    if (!idx || !query || !out_hits || max_hits <= 0 || idx->n_docs <= 0) return 0;
    if (idx->fmt == RAG_FMT_STREAM && (!idx->fp || idx->n_fences == 0u || idx->n_terms <= 0)) {
        return 0;
    }

    size_t qlen = strlen(query);
    RagTokList qtoks;
    qtoks.n_toks = 0;
    rag_tokenize_query(query, qlen, rag_toklist_cb, &qtoks);
    if (qtoks.n_toks == 0) return 0;

    RagTokList raw_q;
    raw_q.n_toks = 0;
    rag_tokenize_with_digits(query, qlen, 1, rag_toklist_cb, &raw_q);

    RagTokList q_ents;
    q_ents.n_toks = 0;
    rag_extract_query_entities(query, qlen, &q_ents);

    float* scores = (float*)calloc((size_t)idx->n_docs, sizeof(float));
    float* doc_midf2 = (float*)calloc((size_t)idx->n_docs, sizeof(float));
    uint8_t* doc_mcnt = (uint8_t*)calloc((size_t)idx->n_docs, sizeof(uint8_t));
    uint8_t* doc_ecnt = (uint8_t*)calloc((size_t)idx->n_docs, sizeof(uint8_t));
    if (!scores || !doc_midf2 || !doc_mcnt || !doc_ecnt) {
        free(scores); free(doc_midf2); free(doc_mcnt); free(doc_ecnt);
        return 0;
    }

    const float k1 = 1.2f;
    const float b  = 0.75f;
    const float idf_max = (float)log(1.0 + ((double)idx->n_docs + 0.5) / 1.5);
    float qidf2[64];
    float tot_idf2 = 0.0f;
    int n_in_vocab = 0;
    int n_ent_in_vocab = 0;
    int n_oov = 0;

    for (int qi = 0; qi < qtoks.n_toks; qi++) {
        const char* tok = qtoks.toks[qi];
        size_t tlen = qtoks.lens[qi];
        int is_ent = (rag_toklist_contains(&q_ents, tok, tlen) >= 0) ? 1 : 0;
        float term_w = is_ent ? 1.5f : 1.0f;
        qidf2[qi] = 0.0f;
        if (idx->fmt == RAG_FMT_STREAM) {
            float idf = 0.0f;
            if (rag_score_stream_term(idx, tok, tlen, term_w, scores, doc_midf2, doc_mcnt,
                                      is_ent ? doc_ecnt : NULL, &idf)) {
                qidf2[qi] = idf * idf;
                tot_idf2 += qidf2[qi];
                n_in_vocab++;
                if (is_ent) n_ent_in_vocab++;
            } else {
                tot_idf2 += idf_max * idf_max;
                n_oov++;
            }
        } else if (idx->fmt == RAG_FMT_FLAT) {
            int32_t ti = rag_find_term_flat(idx, tok, tlen);
            if (ti < 0) {
                tot_idf2 += idf_max * idf_max;
                n_oov++;
                continue;
            }
            const RagTermDisk* rt = &idx->terms_disk[ti];
            uint64_t p_end = (ti + 1 < idx->n_terms) ? idx->terms_disk[ti + 1].post_off : idx->post_bytes;
            if (p_end <= rt->post_off || rt->df == 0u) {
                tot_idf2 += idf_max * idf_max;
                n_oov++;
                continue;
            }
            const uint8_t* rbuf = idx->post_stream + rt->post_off;
            size_t rsz = (size_t)(p_end - rt->post_off);
            float idf2 = rt->idf * rt->idf;
            qidf2[qi] = idf2;
            tot_idf2 += idf2;
            n_in_vocab++;
            if (is_ent) n_ent_in_vocab++;
            size_t ppos = 0u;
            int32_t doc_id = 0;
            for (uint32_t j = 0u; j < rt->df; j++) {
                uint32_t delta = uleb128_decode(rbuf, rsz, &ppos);
                uint32_t tf_m1 = uleb128_decode(rbuf, rsz, &ppos);
                doc_id = (j == 0u) ? (int32_t)delta : (doc_id + (int32_t)delta);
                if (doc_id >= 0 && doc_id < idx->n_docs) {
                    float tf = (float)(tf_m1 + 1u);
                    float norm = (float)idx->doc_dl16[doc_id] / idx->avgdl;
                    if (idx->n_docs >= 64 && norm < 0.55f) norm = 0.55f;
                    scores[doc_id] += term_w * idf2 * ((tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * norm)));
                    doc_midf2[doc_id] += idf2;
                    if (doc_mcnt[doc_id] < 255u) doc_mcnt[doc_id]++;
                    if (is_ent && doc_ecnt[doc_id] < 255u) doc_ecnt[doc_id]++;
                }
            }
        } else {
            uint64_t h = rag_fnv1a(tok, tlen);
            int32_t ti = rag_find_term(idx, tok, tlen, h);
            if (ti < 0) {
                tot_idf2 += idf_max * idf_max;
                n_oov++;
                continue;
            }
            const RagTerm* rt = &idx->terms[ti];
            float idf2 = rt->idf * rt->idf;
            qidf2[qi] = idf2;
            tot_idf2 += idf2;
            n_in_vocab++;
            if (is_ent) n_ent_in_vocab++;
            for (int32_t pi = rt->head_post; pi >= 0; pi = idx->posts[pi].next) {
                const RagPosting* p = &idx->posts[pi];
                float tf = (float)p->tf;
                float norm = (float)idx->doc_dl[p->doc_id] / idx->avgdl;
                if (idx->n_docs >= 64 && norm < 0.55f) norm = 0.55f;
                scores[p->doc_id] += term_w * idf2 * ((tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * norm)));
                doc_midf2[p->doc_id] += idf2;
                if (doc_mcnt[p->doc_id] < 255u) doc_mcnt[p->doc_id]++;
                if (is_ent && doc_ecnt[p->doc_id] < 255u) doc_ecnt[p->doc_id]++;
            }
        }
    }

    if (n_in_vocab == 0) {
        free(scores); free(doc_midf2); free(doc_mcnt); free(doc_ecnt);
        return 0;
    }

    if (idx->n_docs >= 64 && n_ent_in_vocab > 0) {
        for (int32_t d = 0; d < idx->n_docs; d++) {
            if (scores[d] > 0.0f && doc_ecnt[d] == 0u) scores[d] *= 0.35f;
        }
    }

    /* Select top 128 candidates by raw BM25 */
    enum { CAND_K = 128 };
    RagHit cands[CAND_K];
    int n_cand = 0;
    for (int32_t d = 0; d < idx->n_docs; d++) {
        float s = scores[d];
        if (s <= 0.0f) continue;
        if (n_cand < CAND_K) {
            cands[n_cand].doc_id = d;
            cands[n_cand].raw_bm25 = s;
            cands[n_cand].score = s;
            cands[n_cand].cov = (tot_idf2 > 0.0f) ? (doc_midf2[d] / tot_idf2) : 0.0f;
            cands[n_cand].title_prec = 0.0f;
            cands[n_cand].matched_cnt = (int)doc_mcnt[d];
            n_cand++;
        } else {
            /* Replace smallest candidate */
            int min_i = 0;
            float min_s = cands[0].raw_bm25;
            for (int i = 1; i < CAND_K; i++) {
                if (cands[i].raw_bm25 < min_s) { min_s = cands[i].raw_bm25; min_i = i; }
            }
            if (s > min_s) {
                cands[min_i].doc_id = d;
                cands[min_i].raw_bm25 = s;
                cands[min_i].score = s;
                cands[min_i].cov = (tot_idf2 > 0.0f) ? (doc_midf2[d] / tot_idf2) : 0.0f;
                cands[min_i].title_prec = 0.0f;
                cands[min_i].matched_cnt = (int)doc_mcnt[d];
            }
        }
    }
    free(scores);
    free(doc_midf2);
    free(doc_mcnt);
    free(doc_ecnt);
    if (n_cand == 0) return 0;

    /* Apply title/subject boost re-ranking on <=32 candidates */
    int n_q = n_in_vocab + n_oov;
    if (idx->fmt == RAG_FMT_STREAM) {
        FILE* f = idx->fp;
        const SilRagHeader* h = &idx->shdr;
        RagElevItem elev[CAND_K];
        for (int i = 0; i < n_cand; i++) {
            elev[i].doc_id = cands[i].doc_id;
            elev[i].rank = i;
            elev[i].off = 0ULL;
            elev[i].len = 0u;
            uint64_t off = 0ULL;
            uint32_t dl = 0u;
            if (rag_fseek64(f, h->off_doc_off + (uint64_t)cands[i].doc_id * sizeof(uint64_t)) == 0 &&
                fread(&off, sizeof(uint64_t), 1, f) == 1 &&
                rag_fseek64(f, h->off_doc_len + (uint64_t)cands[i].doc_id * sizeof(uint32_t)) == 0 &&
                fread(&dl, sizeof(uint32_t), 1, f) == 1) {
                elev[i].off = off;
                elev[i].len = dl;
            }
        }
        if (n_cand > 1) qsort(elev, (size_t)n_cand, sizeof(RagElevItem), rag_elev_cmp);
        char hbuf[241];
        for (int i = 0; i < n_cand; i++) {
            uint32_t take = (elev[i].len < 240u) ? elev[i].len : 240u;
            if (take > 0u && elev[i].off + take <= h->arena_len &&
                rag_fseek64(f, h->off_arena + elev[i].off) == 0 &&
                fread(hbuf, 1, take, f) == take) {
                hbuf[take] = '\0';
                float tp = 0.0f;
                int rk = elev[i].rank;
                float mult = rag_title_boost(&raw_q, hbuf, (size_t)take, &qtoks, qidf2, tot_idf2,
                                             cands[rk].cov, n_q, &tp);
                cands[rk].title_prec = tp;
                cands[rk].score = cands[rk].raw_bm25 * mult;
            }
        }
    } else {
        for (int i = 0; i < n_cand; i++) {
            int32_t did = cands[i].doc_id;
            const char* doc = idx->arena + idx->doc_off[did];
            size_t dlen = (size_t)idx->doc_len[did];
            size_t take = (dlen < 240u) ? dlen : 240u;
            float tp = 0.0f;
            float mult = rag_title_boost(&raw_q, doc, take, &qtoks, qidf2, tot_idf2,
                                         cands[i].cov, n_q, &tp);
            cands[i].title_prec = tp;
            cands[i].score = cands[i].raw_bm25 * mult;
        }
    }

    qsort(cands, (size_t)n_cand, sizeof(RagHit), rag_hit_cmp_desc);

    /* Apply minimum relevance cutoff only when n_docs >= 64 */
    int apply_gate = (idx->n_docs >= 64) ? 1 : 0;
    float best_score = cands[0].score;
    int kept = 0;
    for (int i = 0; i < n_cand && kept < max_hits; i++) {
        if (apply_gate) {
            const RagHit* ch = &cands[i];
            if (ch->score < 28.0f) continue;
            int cov_ok = 0;
            if (n_q == 1) {
                cov_ok = (n_oov == 0 && ch->matched_cnt >= 1);
            } else if (n_q == 2) {
                cov_ok = (ch->cov >= 0.55f || (ch->title_prec >= 0.90f && n_oov == 0));
            } else {
                cov_ok = ((ch->cov >= 0.42f && ch->matched_cnt >= 2) ||
                          (ch->title_prec >= 0.75f && ch->cov >= 0.35f && n_oov == 0 && ch->matched_cnt >= 2) ||
                          (ch->title_prec >= 0.90f && ch->cov >= 0.45f && ch->matched_cnt >= 1));
            }
            if (!cov_ok) continue;
            if (kept > 0 && ch->score < 0.32f * best_score) continue;
        }
        out_hits[kept++] = cands[i];
    }
    *out_n_hits = kept;
    return kept;
}


static int rag_contains_doc(const int32_t* ids, int n, int32_t d) {
    for (int i = 0; i < n; i++) {
        if (ids[i] == d) return 1;
    }
    return 0;
}

static uint64_t rag_fnv1a_ci(const char* s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
        h ^= (uint64_t)c;
        h *= 1099511628211ULL;
    }
    return h;
}

static size_t rag_read_doc_prefix(const SilRagIndex* idx, int32_t doc_id, char* out, size_t cap) {
    if (!out || cap <= 1u || doc_id < 0 || doc_id >= idx->n_docs) return 0u;
    size_t max_take = cap - 1u;
    if (idx->fmt == RAG_FMT_STREAM) {
        FILE* f = idx->fp;
        const SilRagHeader* h = &idx->shdr;
        uint64_t off = 0ULL;
        uint32_t dl = 0u;
        if (rag_fseek64(f, h->off_doc_off + (uint64_t)doc_id * sizeof(uint64_t)) != 0 ||
            fread(&off, sizeof(uint64_t), 1, f) != 1 ||
            rag_fseek64(f, h->off_doc_len + (uint64_t)doc_id * sizeof(uint32_t)) != 0 ||
            fread(&dl, sizeof(uint32_t), 1, f) != 1) {
            out[0] = '\0';
            return 0u;
        }
        size_t take = ((size_t)dl < max_take) ? (size_t)dl : max_take;
        if (take > 0u && off + take <= h->arena_len &&
            rag_fseek64(f, h->off_arena + off) == 0 &&
            fread(out, 1, take, f) == take) {
            out[take] = '\0';
            return take;
        }
        out[0] = '\0';
        return 0u;
    }
    const char* doc = idx->arena + idx->doc_off[doc_id];
    size_t dlen = (size_t)idx->doc_len[doc_id];
    size_t take = (dlen < max_take) ? dlen : max_take;
    if (take > 0u) memcpy(out, doc, take);
    out[take] = '\0';
    return take;
}

static void rag_doc_header_info(const SilRagIndex* idx, int32_t doc_id, const RagTokList* qtoks,
                                uint64_t* out_full_hash, uint64_t* out_prim_hash, int* out_sec_hit) {
    char hbuf[201];
    size_t hlen = rag_read_doc_prefix(idx, doc_id, hbuf, sizeof(hbuf));
    *out_full_hash = 0ULL;
    *out_prim_hash = 0ULL;
    *out_sec_hit = 0;
    if (hlen == 0u) return;

    size_t fspan = (hlen < 96u) ? hlen : 96u;
    if (hbuf[0] == '[') {
        size_t lim = (hlen < 190u) ? hlen : 190u;
        for (size_t i = 1u; i < lim; i++) {
            if (hbuf[i] == '\n') break;
            if (hbuf[i] == ']') { fspan = i + 1u; break; }
        }
    }
    *out_full_hash = rag_fnv1a_ci(hbuf, fspan);

    const char* tptr = NULL;
    size_t tlen = 0u;
    if (rag_extract_title_span(hbuf, hlen, &tptr, &tlen)) {
        const char* pptr = NULL;
        const char* sptr = NULL;
        size_t plen = 0u, slen = 0u;
        rag_split_title_section(tptr, tlen, &pptr, &plen, &sptr, &slen);
        *out_prim_hash = rag_fnv1a_ci(pptr, plen);
        if (slen > 0u && qtoks && qtoks->n_toks > 0) {
            RagTokList stoks;
            stoks.n_toks = 0;
            rag_tokenize(sptr, slen, rag_toklist_cb, &stoks);
            for (int i = 0; i < stoks.n_toks; i++) {
                if (rag_toklist_contains(qtoks, stoks.toks[i], stoks.lens[i]) >= 0) {
                    *out_sec_hit = 1;
                    break;
                }
            }
        }
    } else {
        *out_prim_hash = *out_full_hash;
    }
}

static int rag_doc_matches_any(const SilRagIndex* idx, int32_t doc_id, const RagTokList* req) {
    if (!req || req->n_toks <= 0) return 1;
    char dbuf[1025];
    size_t dlen = rag_read_doc_prefix(idx, doc_id, dbuf, sizeof(dbuf));
    if (dlen == 0u) return 0;
    RagTokList dtoks;
    dtoks.n_toks = 0;
    rag_tokenize(dbuf, dlen, rag_toklist_cb, &dtoks);
    for (int i = 0; i < req->n_toks; i++) {
        if (rag_toklist_contains(&dtoks, req->toks[i], req->lens[i]) >= 0) return 1;
    }
    return 0;
}

static void rag_select_diverse(const SilRagIndex* idx, const RagHit* pool, int np,
                               const RagTokList* qtoks, int top_k,
                               int32_t* best_ids, int* n_win_io) {
    uint64_t full_hashes[8] = {0};
    uint64_t prim_hashes[8] = {0};
    int sec_hits[8] = {0};
    int n_win = *n_win_io;
    for (int k = 0; k < n_win && k < 8; k++) {
        rag_doc_header_info(idx, best_ids[k], qtoks, &full_hashes[k], &prim_hashes[k], &sec_hits[k]);
    }
    float top_score = (np > 0) ? pool[0].score : 0.0f;

    /* Pass 1: unique full header, max 1 chunk per primary title (or 2 complementary chunks if top_k >= 3) */
    for (int i = 0; i < np && n_win < top_k; i++) {
        int32_t did = pool[i].doc_id;
        if (rag_contains_doc(best_ids, n_win, did)) continue;
        uint64_t fh = 0ULL, ph = 0ULL;
        int sh = 0;
        rag_doc_header_info(idx, did, qtoks, &fh, &ph, &sh);
        int dup_full = 0;
        int prim_cnt = 0;
        int prev_sh = 0;
        for (int k = 0; k < n_win; k++) {
            if (fh != 0ULL && full_hashes[k] == fh) { dup_full = 1; break; }
            if (ph != 0ULL && prim_hashes[k] == ph) { prim_cnt++; prev_sh |= sec_hits[k]; }
        }
        if (dup_full) continue;
        if (prim_cnt == 0 ||
            (prim_cnt == 1 && top_k >= 3 && (sh || prev_sh) && pool[i].score >= 0.75f * top_score)) {
            best_ids[n_win] = did;
            full_hashes[n_win] = fh;
            prim_hashes[n_win] = ph;
            sec_hits[n_win] = sh;
            n_win++;
        }
    }
    /* Pass 2: backfill remaining slots from gated hits if fewer than top_k distinct titles passed */
    for (int i = 0; i < np && n_win < top_k; i++) {
        if (!rag_contains_doc(best_ids, n_win, pool[i].doc_id)) {
            best_ids[n_win++] = pool[i].doc_id;
        }
    }
    *n_win_io = n_win;
}

static size_t rag_trim_doc_take(const char* doc, size_t dlen, size_t budget, int already_written) {
    if (already_written && budget < 80u) return 0u;
    if (budget == 0u || dlen == 0u) return 0u;
    size_t take = (dlen <= budget) ? dlen : budget;
    if (take < dlen) {
        size_t cut = take;
        while (cut > take / 2u && doc[cut] != ' ' && doc[cut] != '.') cut--;
        if (cut > take / 2u) take = cut;
    }
    if (doc[0] == '[') {
        size_t lim = (dlen < 180u) ? dlen : 180u;
        for (size_t i = 1u; i < lim; i++) {
            if (doc[i] == ']') {
                size_t hdr_end = i + 1u;
                if (already_written && take < hdr_end + 24u) return 0u;
                break;
            }
        }
    }
    return take;
}

static int rag_render_docs(const SilRagIndex* idx, const int32_t* best_ids, int n_win,
                           char* out_buf, size_t out_cap) {
    if (n_win <= 0) return 0;
    if (idx->fmt == RAG_FMT_STREAM) {
        FILE* f = idx->fp;
        const SilRagHeader* h = &idx->shdr;
        RagElevItem winners[8];
        for (int i = 0; i < n_win; i++) {
            winners[i].doc_id = best_ids[i];
            winners[i].rank = i;
            winners[i].off = 0ULL;
            winners[i].len = 0u;
            uint64_t off = 0ULL;
            uint32_t dl = 0u;
            if (rag_fseek64(f, h->off_doc_off + (uint64_t)best_ids[i] * sizeof(uint64_t)) != 0 ||
                fread(&off, sizeof(uint64_t), 1, f) != 1) continue;
            if (rag_fseek64(f, h->off_doc_len + (uint64_t)best_ids[i] * sizeof(uint32_t)) != 0 ||
                fread(&dl, sizeof(uint32_t), 1, f) != 1) continue;
            winners[i].off = off;
            winners[i].len = dl;
        }
        if (n_win > 1) qsort(winners, (size_t)n_win, sizeof(RagElevItem), rag_elev_cmp);

        char* docs_txt[8] = {0};
        uint32_t docs_len[8] = {0};
        for (int i = 0; i < n_win; i++) {
            uint32_t dl = winners[i].len;
            if (dl == 0u || winners[i].off + dl > h->arena_len) continue;
            char* db = (char*)malloc((size_t)dl + 1u);
            if (!db) continue;
            if (rag_fseek64(f, h->off_arena + winners[i].off) == 0 &&
                fread(db, 1, dl, f) == dl) {
                db[dl] = '\0';
                docs_txt[winners[i].rank] = db;
                docs_len[winners[i].rank] = dl;
            } else {
                free(db);
            }
        }

        int written = 0;
        size_t pos = 0u;
        for (int r = 0; r < n_win; r++) {
            if (!docs_txt[r]) continue;
            int rem_docs = 0;
            for (int rr = r; rr < n_win; rr++) {
                if (docs_txt[rr]) rem_docs++;
            }
            if (rem_docs < 1) rem_docs = 1;
            size_t sep = (written > 0) ? 1u : 0u;
            size_t avail = (out_cap > pos + 1u + sep) ? (out_cap - pos - 1u - sep) : 0u;
            size_t budget = (rem_docs > 1) ? (avail / (size_t)rem_docs) : avail;
            size_t dlen = (size_t)docs_len[r];
            size_t take = rag_trim_doc_take(docs_txt[r], dlen, budget, written);
            if (take == 0u) { free(docs_txt[r]); continue; }
            if (written > 0) out_buf[pos++] = '\n';
            memcpy(out_buf + pos, docs_txt[r], take);
            pos += take;
            out_buf[pos] = '\0';
            written++;
            free(docs_txt[r]);
        }
        return written;
    }

    int written = 0;
    size_t pos = 0u;
    for (int k = 0; k < n_win; k++) {
        int32_t bd = best_ids[k];
        const char* doc = idx->arena + idx->doc_off[bd];
        size_t dlen = (size_t)idx->doc_len[bd];
        int rem_docs = n_win - k;
        if (rem_docs < 1) rem_docs = 1;
        size_t sep = (written > 0) ? 1u : 0u;
        size_t avail = (out_cap > pos + 1u + sep) ? (out_cap - pos - 1u - sep) : 0u;
        size_t budget = (rem_docs > 1) ? (avail / (size_t)rem_docs) : avail;
        size_t take = rag_trim_doc_take(doc, dlen, budget, written);
        if (take == 0u) continue;
        if (written > 0) out_buf[pos++] = '\n';
        memcpy(out_buf + pos, doc, take);
        pos += take;
        out_buf[pos] = '\0';
        written++;
    }
    return written;
}

int sil_rag_query(const SilRagIndex* idx, const char* query, int top_k, char* out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    if (!idx || !query || idx->n_docs <= 0 || top_k <= 0) return 0;
    if (top_k > 8) top_k = 8;

    int32_t best_ids[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int n_win = 0;
    char qa[256], qb[256];
    RagTokList qtoks;
    qtoks.n_toks = 0;
    rag_tokenize_query(query, strlen(query), rag_toklist_cb, &qtoks);

    if (top_k >= 2 && rag_split_comparison(query, qa, sizeof(qa), qb, sizeof(qb))) {
        RagHit hf[32], ha[32], hb[32];
        int nf = 0, na = 0, nb = 0;
        rag_score_candidates(idx, query, hf, 32, &nf);
        rag_score_candidates(idx, qa, ha, 32, &na);
        rag_score_candidates(idx, qb, hb, 32, &nb);

        RagTokList ta, tb, diff_a, diff_b;
        ta.n_toks = 0; tb.n_toks = 0; diff_a.n_toks = 0; diff_b.n_toks = 0;
        rag_tokenize_query(qa, strlen(qa), rag_toklist_cb, &ta);
        rag_tokenize_query(qb, strlen(qb), rag_toklist_cb, &tb);
        for (int i = 0; i < ta.n_toks; i++) {
            if (rag_toklist_contains(&tb, ta.toks[i], ta.lens[i]) < 0)
                rag_toklist_cb(ta.toks[i], ta.lens[i], &diff_a);
        }
        for (int i = 0; i < tb.n_toks; i++) {
            if (rag_toklist_contains(&ta, tb.toks[i], tb.lens[i]) < 0)
                rag_toklist_cb(tb.toks[i], tb.lens[i], &diff_b);
        }

        /* Check if full[0] is a true joint comparison doc (in both qa top-3 and qb top-3) */
        if (nf > 0) {
            int in_a = 0, in_b = 0;
            for (int i = 0; i < na && i < 3; i++) if (ha[i].doc_id == hf[0].doc_id) { in_a = 1; break; }
            for (int i = 0; i < nb && i < 3; i++) if (hb[i].doc_id == hf[0].doc_id) { in_b = 1; break; }
            if (in_a && in_b) {
                best_ids[n_win++] = hf[0].doc_id;
            }
        }
        /* Guarantee head-anchored representation for Side A and Side B */
        if (n_win < top_k && na > 0) {
            int pick_a = 0;
            for (int i = 0; i < na; i++) {
                if (!rag_contains_doc(best_ids, n_win, ha[i].doc_id) &&
                    rag_doc_matches_any(idx, ha[i].doc_id, &diff_a)) {
                    pick_a = i;
                    break;
                }
            }
            if (!rag_contains_doc(best_ids, n_win, ha[pick_a].doc_id)) {
                best_ids[n_win++] = ha[pick_a].doc_id;
            }
        }
        if (n_win < top_k && nb > 0) {
            int pick_b = 0;
            for (int i = 0; i < nb; i++) {
                if (!rag_contains_doc(best_ids, n_win, hb[i].doc_id) &&
                    rag_doc_matches_any(idx, hb[i].doc_id, &diff_b)) {
                    pick_b = i;
                    break;
                }
            }
            if (!rag_contains_doc(best_ids, n_win, hb[pick_b].doc_id)) {
                best_ids[n_win++] = hb[pick_b].doc_id;
            }
        }
        /* Fill remaining slots from full, qa, qb with per-title diversity */
        RagHit pool[96];
        int np = 0;
        for (int i = 0; i < nf && np < 96; i++) pool[np++] = hf[i];
        for (int i = 0; i < na && np < 96; i++) pool[np++] = ha[i];
        for (int i = 0; i < nb && np < 96; i++) pool[np++] = hb[i];
        if (np > 1) qsort(pool, (size_t)np, sizeof(RagHit), rag_hit_cmp_desc);
        rag_select_diverse(idx, pool, np, &qtoks, top_k, best_ids, &n_win);
    } else {
        RagHit hf[128];
        int nf = 0;
        rag_score_candidates(idx, query, hf, 128, &nf);
        rag_select_diverse(idx, hf, nf, &qtoks, top_k, best_ids, &n_win);
    }

    return rag_render_docs(idx, best_ids, n_win, out_buf, out_cap);
}
