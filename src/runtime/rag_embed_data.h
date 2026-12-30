#ifndef SIL_RAG_EMBED_DATA_H
#define SIL_RAG_EMBED_DATA_H

/* Header-only pure ISO C99 utilities for Shale-native contrastive embedder data:
 *   - EMBD v1 binary format writer/reader (zero Python BPE required)
 *   - Multi-threaded SILRAG v2 document encoder (--build-rag-v2 --threads N)
 *   - Hybrid BM25F+Dense TSV batch query (--rag-query-tsv --rag-embed ... --bpe ...) */

#include "core/bpe.h"
#include "core/platform.h"
#include "runtime/rag.h"
#include "runtime/rag_embed.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIL_EMBD_MAGIC   0x44424D45u /* "EMBD" */
#define SIL_EMBD_VERSION 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_pairs;
    uint32_t max_seq;
    uint32_t vocab_size;
    uint32_t reserved[3];
} SilEmbDataHdr; /* 32 bytes */

typedef struct {
    SilEmbDataHdr hdr;
    uint16_t*     data; /* n_pairs * (2 + 2 * max_seq) uint16_t */
    size_t        rec_u16;
} SilEmbDataSet;

static inline void sil_embd_free(SilEmbDataSet* ds) {
    if (!ds) return;
    free(ds->data);
    memset(ds, 0, sizeof(*ds));
}

static inline int sil_embd_load(const char* path, SilEmbDataSet* out) {
    memset(out, 0, sizeof(*out));
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    SilEmbDataHdr h;
    if (fread(&h, 1, sizeof(h), f) != sizeof(h) ||
        h.magic != SIL_EMBD_MAGIC || h.version != SIL_EMBD_VERSION ||
        h.max_seq == 0u || h.max_seq > 1024u) {
        fclose(f);
        return -1;
    }
    size_t rec = 2u + 2u * (size_t)h.max_seq;
    size_t tot = (size_t)h.n_pairs * rec;
    uint16_t* buf = (tot > 0u) ? (uint16_t*)malloc(tot * sizeof(uint16_t)) : NULL;
    if (tot > 0u && (!buf || fread(buf, sizeof(uint16_t), tot, f) != tot)) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    out->hdr = h;
    out->data = buf;
    out->rec_u16 = rec;
    return 0;
}

static inline int sil_embd_write_slice(const char* path, uint32_t max_seq, uint32_t vocab_size,
                                       const uint16_t* recs, uint32_t n_pairs) {
    size_t rec_u16 = 2u + 2u * (size_t)max_seq;
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    SilEmbDataHdr h;
    memset(&h, 0, sizeof(h));
    h.magic = SIL_EMBD_MAGIC;
    h.version = SIL_EMBD_VERSION;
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

static inline int sil_emb_tokenize_pairs_jsonl(const char* in_jsonl, const char* bpe_path,
                                               const char* out_train_bin, const char* out_val_bin,
                                               uint32_t max_seq, uint32_t val_count) {
    if (!in_jsonl || !bpe_path || !out_train_bin || !out_val_bin || max_seq == 0u || max_seq > 512u) {
        return 1;
    }
    SilBpe* bpe = bpe_load(bpe_path);
    if (!bpe) { fprintf(stderr, "[TOK-PAIRS] Failed to load BPE: %s\n", bpe_path); return 1; }
    FILE* f = fopen(in_jsonl, "rb");
    if (!f) { fprintf(stderr, "[TOK-PAIRS] Failed to open JSONL: %s\n", in_jsonl); bpe_free(bpe); return 1; }

    size_t rec_u16 = 2u + 2u * (size_t)max_seq;
    size_t cap_pairs = 65536u;
    uint32_t n_pairs = 0u, skipped = 0u;
    uint16_t* buf = (uint16_t*)malloc(cap_pairs * rec_u16 * sizeof(uint16_t));
    char* line = (char*)malloc(16384u);
    char* qstr = (char*)malloc(4096u);
    char* pstr = (char*)malloc(4096u);
    int32_t* qids = (int32_t*)malloc((size_t)(max_seq + 8u) * sizeof(int32_t));
    int32_t* pids = (int32_t*)malloc((size_t)(max_seq + 8u) * sizeof(int32_t));
    if (!buf || !line || !qstr || !pstr || !qids || !pids) {
        free(buf); free(line); free(qstr); free(pstr); free(qids); free(pids);
        fclose(f); bpe_free(bpe); return 1;
    }
    while (fgets(line, 16384, f)) {
        if (!sil_embd_extract_json_str(line, "query", qstr, 4096u) ||
            !sil_embd_extract_json_str(line, "positive", pstr, 4096u)) {
            skipped++; continue;
        }
        int32_t nq = bpe_encode(bpe, qstr, strlen(qstr), qids, (int32_t)max_seq);
        int32_t np = bpe_encode(bpe, pstr, strlen(pstr), pids, (int32_t)max_seq);
        if (nq <= 0 || np <= 0) { skipped++; continue; }
        if ((size_t)n_pairs >= cap_pairs) {
            size_t nc = cap_pairs * 2u;
            uint16_t* nb = (uint16_t*)realloc(buf, nc * rec_u16 * sizeof(uint16_t));
            if (!nb) {
                free(buf); free(line); free(qstr); free(pstr); free(qids); free(pids);
                fclose(f); bpe_free(bpe); return 1;
            }
            buf = nb; cap_pairs = nc;
        }
        uint16_t* dst = buf + (size_t)n_pairs * rec_u16;
        memset(dst, 0, rec_u16 * sizeof(uint16_t));
        dst[0] = (uint16_t)nq;
        dst[1] = (uint16_t)np;
        for (int32_t i = 0; i < nq; i++) dst[2 + i] = (uint16_t)qids[i];
        for (int32_t i = 0; i < np; i++) dst[2 + max_seq + i] = (uint16_t)pids[i];
        n_pairs++;
    }
    fclose(f);
    free(line); free(qstr); free(pstr); free(qids); free(pids);
    uint32_t vsz = (uint32_t)bpe->vocab_size;
    bpe_free(bpe);

    uint32_t n_val = (val_count < n_pairs) ? val_count : (n_pairs / 10u);
    uint32_t n_trn = n_pairs - n_val;
    int rc = sil_embd_write_slice(out_train_bin, max_seq, vsz, buf, n_trn);
    if (rc == 0) rc = sil_embd_write_slice(out_val_bin, max_seq, vsz, buf + (size_t)n_trn * rec_u16, n_val);
    free(buf);
    if (rc != 0) { fprintf(stderr, "[TOK-PAIRS] Write failed.\n"); return 1; }
    printf("[TOK-PAIRS] total=%u (train=%u, val=%u, skipped=%u) max_seq=%u vocab=%u\n",
           n_pairs, n_trn, n_val, skipped, max_seq, vsz);
    return 0;
}

typedef struct {
    const SilRagIndex* idx;
    const SilEmbModel* emb;
    const SilBpe*      bpe;
    float*             vecs;
    int32_t            n_docs;
    int32_t            dim;
    int32_t            tid;
    int32_t            n_thr;
} SilEmbEncodeCtx;

static inline void sil_emb_encode_range(SilEmbEncodeCtx* c) {
    char* dbuf = (char*)malloc(4096u);
    if (!dbuf) return;
    for (int32_t d = c->tid; d < c->n_docs; d += c->n_thr) {
        if (sil_rag_get_doc_text(c->idx, d, dbuf, 4096u) >= 0) {
            sil_emb_encode_text(c->emb, c->bpe, dbuf, c->vecs + (size_t)d * (size_t)c->dim);
        }
    }
    free(dbuf);
}

#if !defined(SIL_SINGLE_THREAD)
static SilThreadRet SIL_THREAD_CALL sil_emb_encode_worker(void* arg) {
    sil_emb_encode_range((SilEmbEncodeCtx*)arg);
    return 0;
}
#endif

static inline int sil_rag_build_v2_mt(const char* src_spec, const char* emb_path,
                                      const char* bpe_path, const char* out_path, int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    double t0 = sil_now_sec();
    SilRagIndex* idx = sil_rag_load(src_spec);
    if (!idx) { fprintf(stderr, "[RAG-V2] Failed to load source pack(s): %s\n", src_spec); return 1; }
    SilEmbModel* emb = sil_emb_load(emb_path);
    if (!emb) { fprintf(stderr, "[RAG-V2] Failed to load embedder: %s\n", emb_path); sil_rag_free(idx); return 1; }
    SilBpe* bpe = bpe_load(bpe_path);
    if (!bpe) { fprintf(stderr, "[RAG-V2] Failed to load BPE: %s\n", bpe_path); sil_emb_free(emb); sil_rag_free(idx); return 1; }
    int32_t n_docs = sil_rag_doc_count(idx);
    int32_t dim = emb->hdr.d_model;
    float* vecs = (float*)calloc((size_t)n_docs * (size_t)dim, sizeof(float));
    if (!vecs) { bpe_free(bpe); sil_emb_free(emb); sil_rag_free(idx); return 1; }
    double t1 = sil_now_sec();
#if !defined(SIL_SINGLE_THREAD)
    if (n_threads > 1 && n_docs >= 16) {
        SilEmbEncodeCtx ctxs[64];
        SilThread ths[64];
        for (int t = 0; t < n_threads; t++) {
            ctxs[t].idx = idx; ctxs[t].emb = emb; ctxs[t].bpe = bpe;
            ctxs[t].vecs = vecs; ctxs[t].n_docs = n_docs; ctxs[t].dim = dim;
            ctxs[t].tid = t; ctxs[t].n_thr = n_threads;
            ths[t] = sil_thread_create(sil_emb_encode_worker, &ctxs[t]);
        }
        for (int t = 0; t < n_threads; t++) sil_thread_join(ths[t]);
    } else
#endif
    {
        SilEmbEncodeCtx c0 = { idx, emb, bpe, vecs, n_docs, dim, 0, 1 };
        sil_emb_encode_range(&c0);
    }
    double t2 = sil_now_sec();
    int rc = sil_rag_save_v2(idx, out_path, vecs, dim, 1, 60u);
    free(vecs); bpe_free(bpe); sil_emb_free(emb); sil_rag_free(idx);
    if (rc != 0) { fprintf(stderr, "[RAG-V2] Failed to save %s\n", out_path); return 1; }
    printf("[RAG-V2] Built %s | docs=%d dim=%d thr=%d | load=%.2fs enc=%.2fs save=%.2fs\n",
           out_path, n_docs, dim, n_threads, t1 - t0, t2 - t1, sil_now_sec() - t2);
    return 0;
}

static inline int sil_rag_query_tsv_hybrid(const char* index_path, const char* in_tsv,
                                           const char* out_tsv, int top_k,
                                           const char* emb_path, const char* bpe_path) {
    if (!emb_path || !emb_path[0]) return sil_rag_query_tsv(index_path, in_tsv, out_tsv, top_k);
    SilRagIndex* idx = sil_rag_load(index_path);
    SilEmbModel* emb = sil_emb_load(emb_path);
    SilBpe* bpe = bpe_path ? bpe_load(bpe_path) : NULL;
    if (!idx || !emb || !bpe) {
        fprintf(stderr, "[RAG-HYBRID-TSV] Failed to load index, embedder, or BPE.\n");
        if (bpe) bpe_free(bpe);
        if (emb) sil_emb_free(emb);
        if (idx) sil_rag_free(idx);
        return -1;
    }
    FILE* fin = fopen(in_tsv, "rb");
    FILE* fout = fopen(out_tsv, "wb");
    if (!fin || !fout) {
        if (fin) fclose(fin);
        if (fout) fclose(fout);
        bpe_free(bpe); sil_emb_free(emb); sil_rag_free(idx);
        return -1;
    }
    char line[16384], ctx[4096];
    int rows = 0;
    while (fgets(line, (int)sizeof(line), fin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        char* tab = strchr(line, '\t');
        if (!len || !tab) continue;
        *tab = '\0';
        int hits = 0;
        ctx[0] = '\0';
        if (!sil_rag_should_skip_query(tab + 1)) {
            hits = sil_rag_query_auto(idx, emb, bpe, tab + 1, top_k, ctx, sizeof(ctx));
        }
        fprintf(fout, "%s\t%d\t", line, hits);
        for (const char* p = ctx; *p; p++) {
            if (*p == '\t') fputs("\\t", fout);
            else if (*p == '\n') fputs("\\n", fout);
            else if (*p == '\r') fputs("\\r", fout);
            else if (*p == '\\') fputs("\\\\", fout);
            else fputc((unsigned char)*p, fout);
        }
        fputc('\n', fout);
        rows++;
    }
    int ferr = ferror(fout);
    fclose(fin);
    if (fclose(fout) != 0) ferr = 1;
    bpe_free(bpe); sil_emb_free(emb); sil_rag_free(idx);
    printf("[RAG-HYBRID] Queried %d rows from %s -> %s (top-k=%d)\n", rows, in_tsv, out_tsv, top_k);
    return ferr ? -1 : 0;
}

#endif
