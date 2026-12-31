#ifndef SIL_RAG_EMBED_MINE_H
#define SIL_RAG_EMBED_MINE_H

/* Pure ISO C99 + multi-threaded BM25 hard-negative triplet miner for EMBD v1/v2.
 * Zero PyTorch, zero external deps, zero hardcoded word lookup tables. */

#include "runtime/rag_embed_data.h"

static inline int sil_embd_write_slice_ex(const char* path, uint32_t version, uint32_t max_seq,
                                          uint32_t vocab_size, const uint16_t* recs,
                                          size_t rec_u16, uint32_t n_pairs) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    SilEmbDataHdr h;
    memset(&h, 0, sizeof(h));
    h.magic = SIL_EMBD_MAGIC;
    h.version = version;
    h.n_pairs = n_pairs;
    h.max_seq = max_seq;
    h.vocab_size = vocab_size;
    int err = (fwrite(&h, 1, sizeof(h), f) != sizeof(h));
    if (!err && n_pairs > 0u) {
        size_t tot = (size_t)n_pairs * rec_u16;
        err = (fwrite(recs, sizeof(uint16_t), tot, f) != tot);
    }
    if (fclose(f) != 0) err = 1;
    return err ? -1 : 0;
}

static inline int sil_embd_extract_json_str(const char* line, const char* key,
                                            char* out, size_t out_cap) {
    if (!line || !key || !out || out_cap < 2u) return 0;
    char pat[64];
    int pl = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pl <= 0) return 0;
    const char* p = strstr(line, pat);
    if (!p) return 0;
    p += pl;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return 0;
    p++;
    size_t w = 0u;
    while (*p && *p != '"' && w + 1u < out_cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[w++] = '\n';
            else if (*p == 't') out[w++] = '\t';
            else if (*p == 'r') out[w++] = '\r';
            else if (*p == 'u' && p[1] && p[2] && p[3] && p[4]) {
                unsigned cp = 0u;
                for (int k = 1; k <= 4; k++) {
                    char c = p[k];
                    cp <<= 4;
                    if (c >= '0' && c <= '9') cp |= (unsigned)(c - '0');
                    else if (c >= 'a' && c <= 'f') cp |= (unsigned)(c - 'a' + 10);
                    else if (c >= 'A' && c <= 'F') cp |= (unsigned)(c - 'A' + 10);
                }
                if (cp < 0x80u) out[w++] = (char)cp;
                else if (cp < 0x800u && w + 2u < out_cap) {
                    out[w++] = (char)(0xC0u | (cp >> 6));
                    out[w++] = (char)(0x80u | (cp & 0x3Fu));
                } else if (w + 3u < out_cap) {
                    out[w++] = (char)(0xE0u | (cp >> 12));
                    out[w++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                    out[w++] = (char)(0x80u | (cp & 0x3Fu));
                }
                p += 4;
            } else {
                out[w++] = *p;
            }
            p++;
        } else {
            out[w++] = *p++;
        }
    }
    out[w] = '\0';
    return (w > 0u) ? 1 : 0;
}

static inline int sil_emb_is_alnum(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

/* False-negative guard: reject BM25 candidate if title matches positive header
 * or if >= 35% of its leading content tokens (>= 4 chars) appear in pos_norm. */
static inline int sil_emb_is_likely_same_doc(const char* pos_norm, const char* cand_raw,
                                             const char* cand_norm) {
    size_t clen = strlen(cand_norm);
    if (clen < 40u) return 1;
    if (cand_raw && cand_raw[0] == '[') {
        size_t rlen = strlen(cand_raw);
        const char* rb = (const char*)memchr(cand_raw, ']', rlen < 240u ? rlen : 240u);
        if (rb) {
            const char* bar = (const char*)memchr(cand_raw + 1, '|', (size_t)(rb - (cand_raw + 1)));
            if (bar) {
                const char* ts = bar + 1;
                while (ts < rb && (*ts == ' ' || *ts == '\t')) ts++;
                const char* te = rb;
                while (te > ts && (te[-1] == ' ' || te[-1] == '\t')) te--;
                size_t tl = (size_t)(te - ts);
                if (tl >= 4u && tl < 160u) {
                    char tlow[164];
                    size_t tw = 0u;
                    for (size_t i = 0u; i < tl; i++) {
                        unsigned char ch = (unsigned char)ts[i];
                        if (ch >= 'A' && ch <= 'Z') ch = (unsigned char)(ch + 32u);
                        tlow[tw++] = (char)ch;
                    }
                    tlow[tw] = '\0';
                    const char* hit = strstr(pos_norm, tlow);
                    if (hit && (size_t)(hit - pos_norm) < 120u) return 1;
                }
            }
        }
    }
    int total = 0, hits = 0;
    size_t scan = (clen < 220u) ? clen : 220u;
    size_t i = 0u;
    while (i < scan && total < 24) {
        while (i < scan && !sil_emb_is_alnum((unsigned char)cand_norm[i])) i++;
        size_t st = i;
        while (i < scan && sil_emb_is_alnum((unsigned char)cand_norm[i])) i++;
        size_t wl = i - st;
        if (wl >= 4u && wl < 48u) {
            char tok[52];
            for (size_t k = 0u; k < wl; k++) {
                unsigned char ch = (unsigned char)cand_norm[st + k];
                if (ch >= 'A' && ch <= 'Z') ch = (unsigned char)(ch + 32u);
                tok[k] = (char)ch;
            }
            tok[wl] = '\0';
            total++;
            if (strstr(pos_norm, tok) != NULL) hits++;
        }
    }
    if (total >= 4 && hits * 100 >= total * 35) return 1;
    return 0;
}

typedef struct {
    char* q;
    char* p;
} SilEmbRawPair;

typedef struct {
    const SilEmbRawPair* pairs;
    const SilRagIndex*   rag;
    const SilBpe*        bpe;
    uint16_t*            out_buf;
    size_t               rec_u16;
    uint32_t             n_pairs, max_seq;
    int                  lowercase, tid, n_thr;
    uint32_t             mined_ok;
    double               t_start;
} SilEmbMineCtx;

static inline void sil_emb_mine_range(SilEmbMineCtx* c) {
    char* qn = (char*)malloc(4096u);
    char* pn = (char*)malloc(4096u);
    char* cr = (char*)malloc(4096u);
    char* cn = (char*)malloc(4096u);
    int32_t* ids = (int32_t*)malloc((size_t)(c->max_seq + 16u) * sizeof(int32_t));
    if (!qn || !pn || !cr || !cn || !ids) {
        free(qn); free(pn); free(cr); free(cn); free(ids);
        return;
    }
    uint32_t local = 0u, ok = 0u;
    for (uint32_t i = (uint32_t)c->tid; i < c->n_pairs; i += (uint32_t)c->n_thr) {
        const char* qsrc = c->pairs[i].q;
        const char* psrc = c->pairs[i].p;
        if (c->lowercase) {
            sil_emb_normalize_text(qsrc, qn, 4096u, 1);
            sil_emb_normalize_text(psrc, pn, 4096u, 1);
            qsrc = qn; psrc = pn;
        } else {
            sil_emb_normalize_text(psrc, pn, 4096u, 1);
        }
        uint16_t* dst = c->out_buf + (size_t)i * c->rec_u16;
        memset(dst, 0, c->rec_u16 * sizeof(uint16_t));
        int32_t nq = bpe_encode(c->bpe, qsrc, strlen(qsrc), ids, (int32_t)c->max_seq);
        if (nq > 0) {
            dst[0] = (uint16_t)nq;
            for (int32_t k = 0; k < nq; k++) dst[3 + k] = (uint16_t)ids[k];
        }
        int32_t np = bpe_encode(c->bpe, psrc, strlen(psrc), ids, (int32_t)c->max_seq);
        if (np > 0) {
            dst[1] = (uint16_t)np;
            for (int32_t k = 0; k < np; k++) dst[3 + c->max_seq + k] = (uint16_t)ids[k];
        }
        if (c->rag && nq > 0 && np > 0) {
            int32_t cands[8];
            int nc = sil_rag_query_ids(c->rag, qsrc, 8, cands);
            for (int j = 0; j < nc; j++) {
                if (sil_rag_get_doc_text(c->rag, cands[j], cr, 4096u) < 0) continue;
                sil_emb_normalize_text(cr, cn, 4096u, 1);
                if (sil_emb_is_likely_same_doc(pn, cr, cn)) continue;
                const char* nsrc = cn;
                if (!c->lowercase) { sil_emb_normalize_text(cr, cn, 4096u, 0); nsrc = cn; }
                int32_t nn = bpe_encode(c->bpe, nsrc, strlen(nsrc), ids, (int32_t)c->max_seq);
                if (nn > 0) {
                    dst[2] = (uint16_t)nn;
                    for (int32_t k = 0; k < nn; k++) dst[3 + 2u * c->max_seq + k] = (uint16_t)ids[k];
                    ok++;
                    break;
                }
            }
        }
        local++;
        if (c->tid == 0 && (local % 2000u) == 0u) {
            double dt = sil_now_sec() - c->t_start;
            double est = (double)local * (double)c->n_thr;
            if (est > (double)c->n_pairs) est = (double)c->n_pairs;
            double pps = (dt > 0.0) ? (est / dt) : 0.0;
            double eta = (pps > 0.0) ? (((double)c->n_pairs - est) / pps / 60.0) : 0.0;
            printf("  [MINE] ~%.0f/%u (%.1f%%) | %.0f pairs/s | neg_rate=%.1f%% | eta=%.1fm\n",
                   est, c->n_pairs, 100.0 * est / (double)c->n_pairs, pps,
                   100.0 * (double)ok / (double)local, eta);
            fflush(stdout);
        }
    }
    c->mined_ok = ok;
    free(qn); free(pn); free(cr); free(cn); free(ids);
}

#if !defined(SIL_SINGLE_THREAD)
static SilThreadRet SIL_THREAD_CALL sil_emb_mine_worker(void* arg) {
    sil_emb_mine_range((SilEmbMineCtx*)arg);
    return 0;
}
#endif

static inline int sil_emb_tokenize_pairs_jsonl(const char* in_jsonl, const char* bpe_path,
                                               const char* out_train_bin, const char* out_val_bin,
                                               uint32_t max_seq, uint32_t val_count,
                                               int lowercase, const char* mine_rag_path, int n_threads) {
    if (!in_jsonl || !bpe_path || !out_train_bin || !out_val_bin || max_seq == 0u || max_seq > 512u) return 1;
    SilBpe* bpe = bpe_load(bpe_path);
    if (!bpe) { fprintf(stderr, "[TOK-PAIRS] Failed to load BPE: %s\n", bpe_path); return 1; }
    FILE* f = fopen(in_jsonl, "rb");
    if (!f) { fprintf(stderr, "[TOK-PAIRS] Failed to open JSONL: %s\n", in_jsonl); bpe_free(bpe); return 1; }
    char* line = (char*)malloc(16384u);
    char* qstr = (char*)malloc(4096u);
    char* pstr = (char*)malloc(4096u);
    int do_mine = (mine_rag_path && mine_rag_path[0]) ? 1 : 0;
    if (!line || !qstr || !pstr) { free(line); free(qstr); free(pstr); fclose(f); bpe_free(bpe); return 1; }

    if (!do_mine) {
        size_t rec_u16 = 2u + 2u * (size_t)max_seq, cap = 65536u;
        uint32_t n_pairs = 0u, skipped = 0u;
        uint16_t* buf = (uint16_t*)malloc(cap * rec_u16 * sizeof(uint16_t));
        int32_t* qids = (int32_t*)malloc((size_t)(max_seq + 8u) * sizeof(int32_t));
        int32_t* pids = (int32_t*)malloc((size_t)(max_seq + 8u) * sizeof(int32_t));
        char* norm = (char*)malloc(4096u);
        while (buf && qids && pids && norm && fgets(line, 16384, f)) {
            if (!sil_embd_extract_json_str(line, "query", qstr, 4096u) ||
                !sil_embd_extract_json_str(line, "positive", pstr, 4096u)) { skipped++; continue; }
            const char* qs = qstr, *ps = pstr;
            if (lowercase) { sil_emb_normalize_text(qstr, norm, 4096u, 1); qs = norm; }
            int32_t nq = bpe_encode(bpe, qs, strlen(qs), qids, (int32_t)max_seq);
            if (lowercase) { sil_emb_normalize_text(pstr, norm, 4096u, 1); ps = norm; }
            int32_t np = bpe_encode(bpe, ps, strlen(ps), pids, (int32_t)max_seq);
            if (nq <= 0 || np <= 0) { skipped++; continue; }
            if ((size_t)n_pairs >= cap) {
                size_t nc = cap * 2u;
                uint16_t* nb = (uint16_t*)realloc(buf, nc * rec_u16 * sizeof(uint16_t));
                if (!nb) break;
                buf = nb; cap = nc;
            }
            uint16_t* dst = buf + (size_t)n_pairs * rec_u16;
            memset(dst, 0, rec_u16 * sizeof(uint16_t));
            dst[0] = (uint16_t)nq; dst[1] = (uint16_t)np;
            for (int32_t i = 0; i < nq; i++) dst[2 + i] = (uint16_t)qids[i];
            for (int32_t i = 0; i < np; i++) dst[2 + max_seq + i] = (uint16_t)pids[i];
            n_pairs++;
        }
        fclose(f); free(line); free(qstr); free(pstr); free(qids); free(pids); free(norm);
        uint32_t vsz = (uint32_t)bpe->vocab_size; bpe_free(bpe);
        uint32_t n_val = (val_count < n_pairs) ? val_count : (n_pairs / 10u);
        uint32_t n_trn = n_pairs - n_val;
        int rc = buf ? sil_embd_write_slice_ex(out_train_bin, SIL_EMBD_VERSION, max_seq, vsz, buf, rec_u16, n_trn) : -1;
        if (rc == 0) rc = sil_embd_write_slice_ex(out_val_bin, SIL_EMBD_VERSION, max_seq, vsz, buf + (size_t)n_trn * rec_u16, rec_u16, n_val);
        free(buf);
        printf("[TOK-PAIRS] v1 total=%u (train=%u, val=%u, skipped=%u, lower=%d) max_seq=%u vocab=%u\n",
               n_pairs, n_trn, n_val, skipped, lowercase, max_seq, vsz);
        return (rc == 0) ? 0 : 1;
    }

    SilRagIndex* rag = sil_rag_load(mine_rag_path);
    if (!rag) {
        fprintf(stderr, "[TOK-PAIRS] Failed to load mine RAG: %s\n", mine_rag_path);
        free(line); free(qstr); free(pstr); fclose(f); bpe_free(bpe); return 1;
    }
    size_t cap = 65536u;
    uint32_t n_pairs = 0u, skipped = 0u;
    SilEmbRawPair* pairs = (SilEmbRawPair*)malloc(cap * sizeof(SilEmbRawPair));
    while (pairs && fgets(line, 16384, f)) {
        if (!sil_embd_extract_json_str(line, "query", qstr, 4096u) ||
            !sil_embd_extract_json_str(line, "positive", pstr, 4096u)) { skipped++; continue; }
        if ((size_t)n_pairs >= cap) {
            size_t nc = cap * 2u;
            SilEmbRawPair* np = (SilEmbRawPair*)realloc(pairs, nc * sizeof(SilEmbRawPair));
            if (!np) break;
            pairs = np; cap = nc;
        }
        size_t ql = strlen(qstr), pl = strlen(pstr);
        pairs[n_pairs].q = (char*)malloc(ql + 1u);
        pairs[n_pairs].p = (char*)malloc(pl + 1u);
        if (!pairs[n_pairs].q || !pairs[n_pairs].p) {
            free(pairs[n_pairs].q); free(pairs[n_pairs].p); break;
        }
        memcpy(pairs[n_pairs].q, qstr, ql + 1u);
        memcpy(pairs[n_pairs].p, pstr, pl + 1u);
        n_pairs++;
    }
    fclose(f); free(line); free(qstr); free(pstr);
    size_t rec_u16 = 3u + 3u * (size_t)max_seq;
    uint16_t* buf = (uint16_t*)calloc((size_t)n_pairs * rec_u16, sizeof(uint16_t));
    if (!buf || !pairs) {
        if (pairs) { for (uint32_t i = 0u; i < n_pairs; i++) { free(pairs[i].q); free(pairs[i].p); } free(pairs); }
        free(buf); sil_rag_free(rag); bpe_free(bpe); return 1;
    }
    int nt = (n_threads > 0) ? n_threads : 1;
    if (nt > 32) nt = 32;
    double t0 = sil_now_sec();
    printf("[TOK-PAIRS] Mining BM25 hard negatives for %u pairs (rag=%s, thr=%d, lower=%d)...\n",
           n_pairs, mine_rag_path, nt, lowercase);
    fflush(stdout);
    uint32_t mined = 0u;
#if !defined(SIL_SINGLE_THREAD)
    if (nt > 1 && n_pairs >= 16u) {
        SilEmbMineCtx ctxs[32];
        SilThread ths[32];
        for (int t = 0; t < nt; t++) {
            memset(&ctxs[t], 0, sizeof(ctxs[t]));
            ctxs[t].pairs = pairs; ctxs[t].rag = rag; ctxs[t].bpe = bpe;
            ctxs[t].out_buf = buf; ctxs[t].rec_u16 = rec_u16;
            ctxs[t].n_pairs = n_pairs; ctxs[t].max_seq = max_seq;
            ctxs[t].lowercase = lowercase; ctxs[t].tid = t; ctxs[t].n_thr = nt; ctxs[t].t_start = t0;
            ths[t] = sil_thread_create(sil_emb_mine_worker, &ctxs[t]);
        }
        for (int t = 0; t < nt; t++) { sil_thread_join(ths[t]); mined += ctxs[t].mined_ok; }
    } else
#endif
    {
        SilEmbMineCtx c0 = { pairs, rag, bpe, buf, rec_u16, n_pairs, max_seq, lowercase, 0, 1, 0u, t0 };
        sil_emb_mine_range(&c0);
        mined = c0.mined_ok;
    }
    for (uint32_t i = 0u; i < n_pairs; i++) { free(pairs[i].q); free(pairs[i].p); }
    free(pairs); sil_rag_free(rag);
    uint32_t vsz = (uint32_t)bpe->vocab_size; bpe_free(bpe);
    uint32_t n_val = (val_count < n_pairs) ? val_count : (n_pairs / 10u);
    uint32_t n_trn = n_pairs - n_val;
    int rc = sil_embd_write_slice_ex(out_train_bin, SIL_EMBD_VERSION_V2, max_seq, vsz, buf, rec_u16, n_trn);
    if (rc == 0) rc = sil_embd_write_slice_ex(out_val_bin, SIL_EMBD_VERSION_V2, max_seq, vsz, buf + (size_t)n_trn * rec_u16, rec_u16, n_val);
    free(buf);
    printf("[TOK-PAIRS] v2 total=%u (train=%u, val=%u, skipped=%u, mined_negs=%u [%.1f%%], lower=%d) %.1fs\n",
           n_pairs, n_trn, n_val, skipped, mined, 100.0 * (double)mined / (double)(n_pairs ? n_pairs : 1u),
           lowercase, sil_now_sec() - t0);
    return (rc == 0) ? 0 : 1;
}

#endif
