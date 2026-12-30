#include "runtime/rag_internal.h"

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

    /* Select top 128 candidates by raw BM25 (heap-allocated to keep stack frame small) */
    enum { CAND_K = 128 };
    RagHit* cands = (RagHit*)calloc((size_t)CAND_K, sizeof(RagHit));
    if (!cands) { free(scores); free(doc_midf2); free(doc_mcnt); free(doc_ecnt); return 0; }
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
    if (n_cand == 0) { free(cands); return 0; }

    /* Apply title/subject/proximity boost re-ranking on top candidates */
    int n_q = n_in_vocab + n_oov;
    if (idx->fmt == RAG_FMT_STREAM) {
        FILE* f = idx->fp;
        const SilRagHeader* h = &idx->shdr;
        RagElevItem* elev = (RagElevItem*)calloc((size_t)n_cand, sizeof(RagElevItem));
        if (elev) {
            for (int i = 0; i < n_cand; i++) {
                elev[i].doc_id = cands[i].doc_id;
                elev[i].rank = i;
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
            free(elev);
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
    free(cands);
    *out_n_hits = kept;
    return kept;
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

int sil_rag_query_ids(const SilRagIndex* idx, const char* query, int top_k, int32_t* out_ids) {
    if (!idx || !query || !out_ids || idx->n_docs <= 0 || top_k <= 0) return 0;
    if (top_k > 64) top_k = 64;
    RagHit hf[64];
    int nf = 0;
    rag_score_candidates(idx, query, hf, 64, &nf);
    int keep = (nf < top_k) ? nf : top_k;
    for (int i = 0; i < keep; i++) out_ids[i] = hf[i].doc_id;
    return keep;
}

int sil_rag_query_hybrid(const SilRagIndex* idx, const char* query,
                         const float* q_vec, int q_dim, int top_k,
                         char* out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0u) return 0;
    out_buf[0] = '\0';
    if (!idx || !query || idx->n_docs <= 0 || top_k <= 0) return 0;
    if (top_k > 8) top_k = 8;
    int has_vec = (idx->bin_vecs || idx->int8_vecs || (idx->fmt == RAG_FMT_STREAM && idx->off_bin_vecs > 0ULL));
    if (!q_vec || idx->vec_dim == 0u || (uint32_t)q_dim != idx->vec_dim || !has_vec) {
        return sil_rag_query(idx, query, top_k, out_buf, out_cap);
    }

    float alpha = 0.5f, bm25_w = 1.0f, tau = 0.55f, rescue_w = 0.6f;
    uint32_t rrf_k = idx->rrf_k;
    int use_rrf = 0;
#if !defined(SIL_XBOX_UWP) && (!defined(WINAPI_FAMILY) || WINAPI_FAMILY == WINAPI_FAMILY_DESKTOP_APP)
    const char* ea = getenv("SIL_RAG_ALPHA");
    const char* eb = getenv("SIL_RAG_BM25_WEIGHT");
    const char* ek = getenv("SIL_RAG_RRF_K");
    const char* et = getenv("SIL_RAG_TAU");
    const char* er = getenv("SIL_RAG_RESCUE_W");
    const char* ef = getenv("SIL_RAG_FUSION");
    if (ea && ea[0]) alpha = (float)atof(ea);
    if (eb && eb[0]) bm25_w = (float)atof(eb);
    if (ek && ek[0]) { int v = atoi(ek); if (v > 0) rrf_k = (uint32_t)v; }
    if (et && et[0]) tau = (float)atof(et);
    if (er && er[0]) rescue_w = (float)atof(er);
    if (ef && strcmp(ef, "rrf") == 0) use_rrf = 1;
#endif
    RagHit hb[64];
    int nb = 0;
    int32_t bm_ids[64];
    float bm_sc[64];
    if (bm25_w > 0.0f) {
        rag_score_candidates(idx, query, hb, 64, &nb);
        for (int i = 0; i < nb; i++) { bm_ids[i] = hb[i].doc_id; bm_sc[i] = hb[i].score; }
    }
    int32_t fused_ids[32];
    float fused_sc[32];
    int nf = (idx->fmt == RAG_FMT_STREAM)
        ? sil_rag_stream_hybrid_fuse(idx, q_vec, bm_ids, bm_sc, nb, bm25_w, alpha, tau, rescue_w, rrf_k, use_rrf, 32, fused_ids, fused_sc)
        : sil_rag_hybrid_fuse_vecs(idx->n_docs, (int)idx->vec_dim, idx->bin_vecs, idx->int8_vecs, idx->int8_scales,
                                   q_vec, bm_ids, bm_sc, nb, bm25_w, alpha, tau, rescue_w, rrf_k, use_rrf, 32, fused_ids, fused_sc);
    RagHit pool[32];
    memset(pool, 0, sizeof(pool));
    for (int i = 0; i < nf; i++) { pool[i].doc_id = fused_ids[i]; pool[i].score = fused_sc[i]; }
    RagTokList qtoks; qtoks.n_toks = 0;
    rag_tokenize_query(query, strlen(query), rag_toklist_cb, &qtoks);
    int32_t best_ids[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int n_win = 0;
    rag_select_diverse(idx, pool, nf, &qtoks, top_k, best_ids, &n_win);
    return rag_render_docs(idx, best_ids, n_win, out_buf, out_cap);
}
