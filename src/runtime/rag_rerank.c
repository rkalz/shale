#include "runtime/rag_internal.h"

int rag_elev_cmp(const void* a, const void* b) {
    uint64_t oa = ((const RagElevItem*)a)->off;
    uint64_t ob = ((const RagElevItem*)b)->off;
    return (oa < ob) ? -1 : ((oa > ob) ? 1 : 0);
}


int rag_hit_cmp_desc(const void* a, const void* b) {
    float sa = ((const RagHit*)a)->score;
    float sb = ((const RagHit*)b)->score;
    if (sa > sb) return -1;
    if (sa < sb) return 1;
    int32_t da = ((const RagHit*)a)->doc_id;
    int32_t db = ((const RagHit*)b)->doc_id;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}


static int rag_has_ci_sub(const char* hay, size_t hlen, const char* needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0u || hlen < nlen) return 0;
    for (size_t i = 0u; i + nlen <= hlen; i++) {
        size_t j = 0u;
        for (; j < nlen; j++) {
            unsigned char a = (unsigned char)hay[i + j];
            unsigned char b = (unsigned char)needle[j];
            if (a >= 'A' && a <= 'Z') a = (unsigned char)(a + ('a' - 'A'));
            if (b >= 'A' && b <= 'Z') b = (unsigned char)(b + ('a' - 'A'));
            if (a != b) break;
        }
        if (j == nlen) return 1;
    }
    return 0;
}

static int rag_is_disambig_header(const char* hdr_buf, size_t hdr_len) {
    static const char* const MARKS[] = {
        "(disambiguation)",
        "may refer to:",
        "usually refer to:",
        "may also refer to:",
        "can refer to:",
        "most commonly refers to:",
    };
    for (size_t i = 0u; i < sizeof(MARKS) / sizeof(MARKS[0]); i++) {
        if (rag_has_ci_sub(hdr_buf, hdr_len, MARKS[i])) return 1;
    }
    return 0;
}

int rag_is_def_query(const char* query) {
    if (!query || !query[0]) return 0;
    static const char* const MARKS[] = {
        "what does ", " mean", "meaning of", "why do people say",
        "define ", "definition of", "phrase", "idiom", "proverb", "saying"
    };
    size_t qlen = strlen(query);
    for (size_t i = 0u; i < sizeof(MARKS) / sizeof(MARKS[0]); i++) {
        if (rag_has_ci_sub(query, qlen, MARKS[i])) return 1;
    }
    return 0;
}

static int rag_is_dict_header(const char* hdr_buf, size_t hdr_len) {
    return (hdr_len >= 13u && rag_has_ci_sub(hdr_buf, 14u < hdr_len ? 14u : hdr_len, "[wiktionary |")) ||
           (hdr_len >= 13u && rag_has_ci_sub(hdr_buf, 14u < hdr_len ? 14u : hdr_len, "[dictionary |"));
}

float rag_title_boost(const RagTokList* raw_q,
                             const char* hdr_buf, size_t hdr_len,
                             const RagTokList* qtoks, const float* qidf2,
                             float tot_idf2, float doc_cov, int n_q_terms,
                             int is_def_q, float* out_title_prec) {
    *out_title_prec = 0.0f;
    if (!hdr_buf || hdr_len == 0u) return 1.0f;

    const char* tptr = NULL;
    size_t tlen = 0u;
    int has_title = rag_extract_title_span(hdr_buf, hdr_len, &tptr, &tlen);

    int t_tot = 0;
    int t_hit = 0;
    int t_bg_hit = 0;
    int b_bg_hit = 0;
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
            if (i + 1 < ttoks.n_toks) {
                for (int qj = 0; qj + 1 < qtoks->n_toks; qj++) {
                    if (rag_cmp_key(tk, tl, qtoks->toks[qj], qtoks->lens[qj]) == 0 &&
                        rag_cmp_key(ttoks.toks[i + 1], ttoks.lens[i + 1],
                                    qtoks->toks[qj + 1], qtoks->lens[qj + 1]) == 0) {
                        t_bg_hit++;
                        break;
                    }
                }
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
    if (blen > 160u) blen = 160u;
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
            if (i + 1 < stoks.n_toks) {
                for (int qj = 0; qj + 1 < qtoks->n_toks; qj++) {
                    if (rag_cmp_key(stoks.toks[i], stoks.lens[i], qtoks->toks[qj], qtoks->lens[qj]) == 0 &&
                        rag_cmp_key(stoks.toks[i + 1], stoks.lens[i + 1],
                                    qtoks->toks[qj + 1], qtoks->lens[qj + 1]) == 0) {
                        b_bg_hit++;
                        break;
                    }
                }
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
    float bg_denom = (qtoks->n_toks >= 2) ? (float)(qtoks->n_toks - 1) : 1.0f;
    float t_bg_frac = (qtoks->n_toks >= 2) ? ((float)t_bg_hit / bg_denom) : 0.0f;
    float b_bg_frac = (qtoks->n_toks >= 2) ? ((float)b_bg_hit / bg_denom) : 0.0f;
    if (t_bg_frac > 1.0f) t_bg_frac = 1.0f;
    if (b_bg_frac > 1.0f) b_bg_frac = 1.0f;
    float mult = 1.0f + 1.6f * title_cov_w + 1.4f * prec_w * (t_hit > 0 ? 1.0f : 0.0f)
                 + 0.5f * subj_cov + sec_boost
                 + 0.85f * t_bg_frac + 0.35f * b_bg_frac;
    if (digit_mismatch) mult *= 0.45f;
    if (rag_is_disambig_header(hdr_buf, hdr_len)) mult *= 0.15f;
    if (is_def_q && rag_is_dict_header(hdr_buf, hdr_len)) mult *= 1.55f;
    return mult;
}


int rag_contains_doc(const int32_t* ids, int n, int32_t d) {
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

int rag_doc_matches_any(const SilRagIndex* idx, int32_t doc_id, const RagTokList* req) {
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

void rag_select_diverse(const SilRagIndex* idx, const RagHit* pool, int np,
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

int rag_render_docs(const SilRagIndex* idx, const int32_t* best_ids, int n_win,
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

