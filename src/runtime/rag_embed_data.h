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
#include "runtime/rag_hybrid.h"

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
        if (sil_embd_extract_json_str(line, "query", qstr, 4096u) == 0 ||
            sil_embd_extract_json_str(line, "positive", pstr, 4096u) == 0) { skipped++; continue; }
        int32_t nq = bpe_encode(bpe, qstr, strlen(qstr), qids, (int32_t)max_seq);
        int32_t np = bpe_encode(bpe, pstr, strlen(pstr), pids, (int32_t)max_seq);
        if (nq <= 0 || np <= 0) { skipped++; continue; }
        if ((size_t)n_pairs >= cap_pairs) {
            size_t nc = cap_pairs * 2u;
            uint16_t* nb = (uint16_t*)realloc(buf, nc * rec_u16 * sizeof(uint16_t));
            if (!nb) { free(buf); free(line); free(qstr); free(pstr); free(qids); free(pids); fclose(f); bpe_free(bpe); return 1; }
            buf = nb; cap_pairs = nc;
        }
        uint16_t* dst = buf + (size_t)n_pairs * rec_u16;
        memset(dst, 0, rec_u16 * sizeof(uint16_t));
        dst[0] = (uint16_t)nq; dst[1] = (uint16_t)np;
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
    float *x, *nx, *q, *k, *v, *ao, *sc, *g1, *g3, *vec;
    int32_t* toks;
    char*    dbuf;
} SilEmbEncBuf;

static inline void sil_emb_enc_buf_free(SilEmbEncBuf* b) {
    free(b->x); free(b->nx); free(b->q); free(b->k); free(b->v); free(b->ao);
    free(b->sc); free(b->g1); free(b->g3); free(b->vec); free(b->toks); free(b->dbuf);
    memset(b, 0, sizeof(*b));
}

static inline int sil_emb_enc_buf_alloc(SilEmbEncBuf* b, const SilEmbHeader* h) {
    memset(b, 0, sizeof(*b));
    size_t ms = (size_t)h->max_seq, d = (size_t)h->d_model, ff = (size_t)h->d_ff;
    b->x = (float*)malloc(ms * d * sizeof(float)); b->nx = (float*)malloc(d * sizeof(float));
    b->q = (float*)malloc(ms * d * sizeof(float)); b->k = (float*)malloc(ms * d * sizeof(float));
    b->v = (float*)malloc(ms * d * sizeof(float)); b->ao = (float*)malloc(ms * d * sizeof(float));
    b->sc = (float*)malloc(ms * sizeof(float)); b->g1 = (float*)malloc(ff * sizeof(float));
    b->g3 = (float*)malloc(ff * sizeof(float)); b->vec = (float*)malloc(d * sizeof(float));
    b->toks = (int32_t*)malloc((ms + 16u) * sizeof(int32_t)); b->dbuf = (char*)malloc(4096u);
    if (!b->x || !b->nx || !b->q || !b->k || !b->v || !b->ao || !b->sc ||
        !b->g1 || !b->g3 || !b->vec || !b->toks || !b->dbuf) { sil_emb_enc_buf_free(b); return -1; }
    return 0;
}

static inline int sil_emb_encode_tokens_buf(const SilEmbModel* m, const int32_t* toks,
                                            int n_tok, float* out_vec, SilEmbEncBuf* sb) {
    const SilEmbHeader* h = &m->hdr;
    int d = h->d_model, ff = h->d_ff, nh = h->n_heads, hd = h->head_dim, V = h->vocab_size;
    int T = (n_tok > h->max_seq) ? h->max_seq : n_tok;
    if (T <= 0) return -1;
    float* x = sb->x; float* nx = sb->nx; float* q = sb->q; float* k = sb->k;
    float* v = sb->v; float* ao = sb->ao; float* sc = sb->sc; float* g1 = sb->g1; float* g3 = sb->g3;
    for (int t = 0; t < T; t++) {
        int32_t tid = (toks[t] >= 0 && toks[t] < V) ? toks[t] : 0;
        memcpy(x + (size_t)t * (size_t)d, m->tok_emb + (size_t)tid * (size_t)d, (size_t)d * sizeof(float));
    }
    float inv_sqrt = 1.0f / sqrtf((float)hd);
    for (int l = 0; l < h->n_layers; l++) {
        const float* ln1 = m->ln1 + (size_t)l * (size_t)d, *ln2 = m->ln2 + (size_t)l * (size_t)d;
        const float* wq = m->wq + (size_t)l * (size_t)d * (size_t)d, *wk = m->wk + (size_t)l * (size_t)d * (size_t)d;
        const float* wv = m->wv + (size_t)l * (size_t)d * (size_t)d, *wo = m->wo + (size_t)l * (size_t)d * (size_t)d;
        const float* w1 = m->w1 + (size_t)l * (size_t)ff * (size_t)d, *w3 = m->w3 + (size_t)l * (size_t)ff * (size_t)d;
        const float* w2 = m->w2 + (size_t)l * (size_t)d * (size_t)ff;
        for (int t = 0; t < T; t++) {
            sil_emb_rmsnorm(x + (size_t)t * (size_t)d, ln1, d, h->rms_eps, nx);
            float* qt = q + (size_t)t * (size_t)d, *kt = k + (size_t)t * (size_t)d, *vt = v + (size_t)t * (size_t)d;
            sil_emb_matvec(wq, nx, d, d, qt); sil_emb_matvec(wk, nx, d, d, kt); sil_emb_matvec(wv, nx, d, d, vt);
            if (m->rope_cos && m->rope_sin) {
                sil_emb_rope_tab(qt, nh, hd, t, m->rope_cos, m->rope_sin);
                sil_emb_rope_tab(kt, nh, hd, t, m->rope_cos, m->rope_sin);
            } else {
                sil_emb_rope(qt, nh, hd, t, h->rope_theta); sil_emb_rope(kt, nh, hd, t, h->rope_theta);
            }
            if (h->flags & 1u) for (int hi = 0; hi < nh; hi++) {
                sil_emb_rmsnorm(qt + (size_t)hi * (size_t)hd, NULL, hd, h->rms_eps, qt + (size_t)hi * (size_t)hd);
                sil_emb_rmsnorm(kt + (size_t)hi * (size_t)hd, NULL, hd, h->rms_eps, kt + (size_t)hi * (size_t)hd);
            }
        }
        for (int t = 0; t < T; t++) {
            float* at = ao + (size_t)t * (size_t)d;
            for (int hi = 0; hi < nh; hi++) {
                const float* qh = q + (size_t)t * (size_t)d + (size_t)hi * (size_t)hd;
                float mx = -1e30f;
                for (int j = 0; j < T; j++) {
                    const float* kh = k + (size_t)j * (size_t)d + (size_t)hi * (size_t)hd;
                    float dot = 0.0f;
                    int i = 0;
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
                    __m256 vd = _mm256_setzero_ps();
                    for (; i + 8 <= hd; i += 8) vd = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), _mm256_loadu_ps(kh + i), vd);
                    dot = sil_emb_hsum256(vd);
#endif
                    for (; i < hd; i++) dot += qh[i] * kh[i];
                    sc[j] = dot * inv_sqrt;
                    if (sc[j] > mx) mx = sc[j];
                }
                float se = 0.0f;
                for (int j = 0; j < T; j++) { sc[j] = expf(sc[j] - mx); se += sc[j]; }
                float inv_se = (se > 0.0f) ? (1.0f / se) : 0.0f;
                float* ah = at + (size_t)hi * (size_t)hd;
                for (int i = 0; i < hd; i++) ah[i] = 0.0f;
                for (int j = 0; j < T; j++) {
                    float w = sc[j] * inv_se;
                    const float* vh = v + (size_t)j * (size_t)d + (size_t)hi * (size_t)hd;
                    int i = 0;
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
                    __m256 vw = _mm256_set1_ps(w);
                    for (; i + 8 <= hd; i += 8) _mm256_storeu_ps(ah + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh + i), _mm256_loadu_ps(ah + i)));
#endif
                    for (; i < hd; i++) ah[i] += w * vh[i];
                }
            }
            sil_emb_matvec(wo, at, d, d, nx);
            float* xt = x + (size_t)t * (size_t)d;
            for (int i = 0; i < d; i++) xt[i] += nx[i];
            sil_emb_rmsnorm(xt, ln2, d, h->rms_eps, nx);
            sil_emb_matvec(w1, nx, ff, d, g1); sil_emb_matvec(w3, nx, ff, d, g3);
            for (int i = 0; i < ff; i++) g1[i] = (g1[i] / (1.0f + expf(-g1[i]))) * g3[i];
            sil_emb_matvec(w2, g1, d, ff, nx);
            for (int i = 0; i < d; i++) xt[i] += nx[i];
        }
    }
    for (int i = 0; i < d; i++) out_vec[i] = 0.0f;
    for (int t = 0; t < T; t++) {
        sil_emb_rmsnorm(x + (size_t)t * (size_t)d, m->ln_f, d, h->rms_eps, nx);
        for (int i = 0; i < d; i++) out_vec[i] += nx[i];
    }
    float ss = 0.0f;
    for (int i = 0; i < d; i++) { out_vec[i] /= (float)T; ss += out_vec[i] * out_vec[i]; }
    float inv_n = (ss > 1e-12f) ? (1.0f / sqrtf(ss)) : 0.0f;
    for (int i = 0; i < d; i++) out_vec[i] *= inv_n;
    return 0;
}

typedef struct {
    const SilRagIndex* idx;
    const SilEmbModel* emb;
    const SilBpe*      bpe;
    float*             vecs;        /* optional (text source fallback) */
    uint64_t*          bin_vecs;    /* direct quantized output */
    int8_t*            int8_vecs;   /* direct quantized output */
    float*             int8_scales; /* direct quantized output */
    int32_t            n_docs, dim, tid, n_thr;
    double             t_start;
} SilEmbEncodeCtx;

static inline void sil_emb_encode_range(SilEmbEncodeCtx* c) {
    SilEmbEncBuf sb;
    if (sil_emb_enc_buf_alloc(&sb, &c->emb->hdr) != 0) return;
    int cap = c->emb->hdr.max_seq, n_words = c->dim >> 6, local_done = 0;
    for (int32_t d = c->tid; d < c->n_docs; d += c->n_thr) {
        if (sil_rag_get_doc_text(c->idx, d, sb.dbuf, 4096u) >= 0) {
            int n = bpe_encode(c->bpe, sb.dbuf, strlen(sb.dbuf), sb.toks, cap);
            if (n <= 0) { sb.toks[0] = 0; n = 1; }
            float* dst = c->vecs ? (c->vecs + (size_t)d * (size_t)c->dim) : sb.vec;
            if (sil_emb_encode_tokens_buf(c->emb, sb.toks, n, dst, &sb) == 0 && c->bin_vecs) {
                sil_rag_quantize_bin(dst, c->dim, c->bin_vecs + (size_t)d * (size_t)n_words);
                if (c->int8_vecs && c->int8_scales)
                    sil_rag_quantize_int8(dst, c->dim, c->int8_vecs + (size_t)d * (size_t)c->dim, &c->int8_scales[d]);
            }
        }
        local_done++;
        if (c->tid == 0 && (local_done % 25000) == 0) {
            double dt = sil_now_sec() - c->t_start;
            double est_tot = (double)local_done * (double)c->n_thr;
            if (est_tot > (double)c->n_docs) est_tot = (double)c->n_docs;
            double dps = (dt > 0.0) ? (est_tot / dt) : 0.0;
            double eta_m = (dps > 0.0) ? (((double)c->n_docs - est_tot) / dps / 60.0) : 0.0;
            printf("  [RAG-V2-ENC] ~%.0f/%d (%.1f%%) | %.0f docs/s | elapsed=%.1fs | eta=%.1fm\n",
                   est_tot, c->n_docs, 100.0 * est_tot / (double)c->n_docs, dps, dt, eta_m);
            fflush(stdout);
        }
    }
    sil_emb_enc_buf_free(&sb);
}

#if !defined(SIL_SINGLE_THREAD)
static SilThreadRet SIL_THREAD_CALL sil_emb_encode_worker(void* arg) {
    sil_emb_encode_range((SilEmbEncodeCtx*)arg);
    return 0;
}
#endif

static inline int sil_rag_is_binary_silrag(const char* path) {
    if (!path || strchr(path, ',') != NULL) return 0;
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    uint32_t m = 0u;
    size_t nr = fread(&m, 1, sizeof(m), f);
    fclose(f);
    return (nr == sizeof(m) && m == 0x47524C53u) ? 1 : 0;
}

static inline int sil_rag_build_v2_mt(const char* src_spec, const char* emb_path,
                                      const char* bpe_path, const char* out_path, int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    double t0 = sil_now_sec();
    int is_bin = sil_rag_is_binary_silrag(src_spec);
    SilRagIndex* idx = sil_rag_load(src_spec);
    if (!idx) { fprintf(stderr, "[RAG-V2] Failed to load source pack(s): %s\n", src_spec); return 1; }
    SilEmbModel* emb = sil_emb_load(emb_path);
    if (!emb) { fprintf(stderr, "[RAG-V2] Failed to load embedder: %s\n", emb_path); sil_rag_free(idx); return 1; }
    SilBpe* bpe = bpe_load(bpe_path);
    if (!bpe) { fprintf(stderr, "[RAG-V2] Failed to load BPE: %s\n", bpe_path); sil_emb_free(emb); sil_rag_free(idx); return 1; }
    int32_t n_docs = sil_rag_doc_count(idx);
    int32_t dim = emb->hdr.d_model;
    float* vecs = is_bin ? NULL : (float*)calloc((size_t)n_docs * (size_t)dim, sizeof(float));
    uint64_t* bin_vecs = is_bin ? (uint64_t*)calloc((size_t)n_docs * (size_t)(dim >> 6), sizeof(uint64_t)) : NULL;
    int8_t* int8_vecs = is_bin ? (int8_t*)calloc((size_t)n_docs * (size_t)dim, sizeof(int8_t)) : NULL;
    float* int8_scales = is_bin ? (float*)calloc((size_t)n_docs, sizeof(float)) : NULL;
    if ((is_bin && (!bin_vecs || !int8_vecs || !int8_scales)) || (!is_bin && !vecs)) {
        free(vecs); free(bin_vecs); free(int8_vecs); free(int8_scales);
        bpe_free(bpe); sil_emb_free(emb); sil_rag_free(idx); return 1;
    }
    double t1 = sil_now_sec();
    printf("[RAG-V2] Encoding %d docs (dim=%d, thr=%d, mode=%s)...\n",
           n_docs, dim, n_threads, is_bin ? "stream-v1->v2" : "mem-save-v2");
    fflush(stdout);
#if !defined(SIL_SINGLE_THREAD)
    if (n_threads > 1 && n_docs >= 16) {
        SilEmbEncodeCtx ctxs[64];
        SilThread ths[64];
        for (int t = 0; t < n_threads; t++) {
            ctxs[t].idx = idx; ctxs[t].emb = emb; ctxs[t].bpe = bpe;
            ctxs[t].vecs = vecs; ctxs[t].bin_vecs = bin_vecs;
            ctxs[t].int8_vecs = int8_vecs; ctxs[t].int8_scales = int8_scales;
            ctxs[t].n_docs = n_docs; ctxs[t].dim = dim;
            ctxs[t].tid = t; ctxs[t].n_thr = n_threads; ctxs[t].t_start = t1;
            ths[t] = sil_thread_create(sil_emb_encode_worker, &ctxs[t]);
        }
        for (int t = 0; t < n_threads; t++) sil_thread_join(ths[t]);
    } else
#endif
    {
        SilEmbEncodeCtx c0 = { idx, emb, bpe, vecs, bin_vecs, int8_vecs, int8_scales, n_docs, dim, 0, 1, t1 };
        sil_emb_encode_range(&c0);
    }
    double t2 = sil_now_sec();
    int rc = 0;
    if (is_bin) {
        sil_rag_free(idx); idx = NULL;
        rc = sil_rag_upgrade_v1_to_v2(src_spec, out_path, bin_vecs, int8_vecs, int8_scales, dim, 60u);
    } else {
        rc = sil_rag_save_v2(idx, out_path, vecs, dim, 1, 60u);
        sil_rag_free(idx); idx = NULL;
    }
    free(vecs); free(bin_vecs); free(int8_vecs); free(int8_scales);
    bpe_free(bpe); sil_emb_free(emb);
    if (rc != 0) { fprintf(stderr, "[RAG-V2] Failed to save %s (rc=%d)\n", out_path, rc); return 1; }
    double enc_s = t2 - t1;
    printf("[RAG-V2] Built %s | docs=%d dim=%d thr=%d | load=%.2fs enc=%.2fs (%.0f docs/s) save=%.2fs\n",
           out_path, n_docs, dim, n_threads, t1 - t0, enc_s, (enc_s > 0.0) ? ((double)n_docs / enc_s) : 0.0, sil_now_sec() - t2);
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
