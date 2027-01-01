#ifndef SIL_RAG_EMBED_DATA_H
#define SIL_RAG_EMBED_DATA_H

/* Header-only pure ISO C99 utilities for Shale-native contrastive embedder data:
 *   - EMBD v1 (pairs) & EMBD v2 (triplets with optional BM25 hard negative) loader
 *   - Multi-threaded SILRAG v2 document encoder (--build-rag-v2 --threads N)
 *   - Hybrid BM25F+Dense TSV batch query (--rag-query-tsv --rag-embed ... --bpe ...) */

#include "core/bpe.h"
#include "core/platform.h"
#include "runtime/rag_internal.h"
#include "runtime/rag_embed.h"
#include "runtime/rag_embed_q8.h"
#include "runtime/rag_gate.h"
#include "runtime/rag_hybrid.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIL_EMBD_MAGIC      0x44424D45u /* "EMBD" */
#define SIL_EMBD_VERSION    1u
#define SIL_EMBD_VERSION_V2 2u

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
    uint16_t*     data;    /* v1: n*(2+2*S) [nq,np,q,p]; v2: n*(3+3*S) [nq,np,nn,q,p,n] */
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
    if (fread(&h, 1, sizeof(h), f) != sizeof(h) || h.magic != SIL_EMBD_MAGIC ||
        (h.version != SIL_EMBD_VERSION && h.version != SIL_EMBD_VERSION_V2) ||
        h.max_seq == 0u || h.max_seq > 1024u) {
        fclose(f);
        return -1;
    }
    size_t rec = (h.version == SIL_EMBD_VERSION_V2)
        ? (3u + 3u * (size_t)h.max_seq)
        : (2u + 2u * (size_t)h.max_seq);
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

typedef struct {
    float *x, *nx, *q, *k, *v, *ao, *sc, *g1, *g3, *vec;
    int32_t* toks;
    char *dbuf, *nbuf;
} SilEmbEncBuf;

static inline void sil_emb_enc_buf_free(SilEmbEncBuf* b) {
    free(b->x); free(b->nx); free(b->q); free(b->k); free(b->v); free(b->ao);
    free(b->sc); free(b->g1); free(b->g3); free(b->vec); free(b->toks);
    free(b->dbuf); free(b->nbuf);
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
    b->toks = (int32_t*)malloc((ms + 16u) * sizeof(int32_t));
    b->dbuf = (char*)malloc(4096u); b->nbuf = (char*)malloc(4096u);
    if (!b->x || !b->nx || !b->q || !b->k || !b->v || !b->ao || !b->sc ||
        !b->g1 || !b->g3 || !b->vec || !b->toks || !b->dbuf || !b->nbuf) {
        sil_emb_enc_buf_free(b);
        return -1;
    }
    return 0;
}

static inline int sil_emb_encode_tokens_buf(const SilEmbModel* m, const int32_t* toks,
                                            int n_tok, float* out_vec, SilEmbEncBuf* sb) {
    const SilEmbHeader* h = &m->hdr;
    int d = h->d_model, ff = h->d_ff, nh = h->n_heads, hd = h->head_dim, V = h->vocab_size;
    int T = (n_tok > h->max_seq) ? h->max_seq : n_tok;
    if (T <= 0) return -1;
    float *x = sb->x, *nx = sb->nx, *q = sb->q, *k = sb->k, *v = sb->v;
    float *ao = sb->ao, *sc = sb->sc, *g1 = sb->g1, *g3 = sb->g3;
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
            float *qt = q + (size_t)t * (size_t)d, *kt = k + (size_t)t * (size_t)d, *vt = v + (size_t)t * (size_t)d;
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
    float*             vecs;
    uint64_t*          bin_vecs;
    int8_t*            int8_vecs;
    float*             int8_scales;
    int32_t            n_docs, dim, store_int8, tid, n_thr;
    double             t_start;
} SilEmbEncodeCtx;

static inline void sil_emb_encode_range(SilEmbEncodeCtx* c) {
    SilEmbEncBuf sb;
    if (sil_emb_enc_buf_alloc(&sb, &c->emb->hdr) != 0) return;
    int cap = c->emb->hdr.max_seq, n_words = c->dim >> 6, local_done = 0;
    int full_dim = c->emb->hdr.d_model;
    int do_low = (c->emb->hdr.flags & SIL_EMB_FLAG_LOWERCASE) ? 1 : 0;
    for (int32_t d = c->tid; d < c->n_docs; d += c->n_thr) {
        if (sil_rag_get_doc_text(c->idx, d, sb.dbuf, 4096u) >= 0) {
            const char* src = sb.dbuf;
            if (do_low) { sil_emb_normalize_text(sb.dbuf, sb.nbuf, 4096u, 1); src = sb.nbuf; }
            int n = bpe_encode(c->bpe, src, strlen(src), sb.toks, cap);
            if (n <= 0) { sb.toks[0] = 0; n = 1; }
            float* dst = c->vecs ? (c->vecs + (size_t)d * (size_t)c->dim) : sb.vec;
            float* enc_dst = (c->dim < full_dim) ? sb.vec : dst;
            if (sil_emb_encode_tokens_buf(c->emb, sb.toks, n, enc_dst, &sb) == 0) {
                if (c->dim < full_dim) {
                    float ns = 0.0f;
                    for (int i = 0; i < c->dim; i++) ns += sb.vec[i] * sb.vec[i];
                    float inv = (ns > 1e-12f) ? (1.0f / sqrtf(ns)) : 0.0f;
                    for (int i = 0; i < c->dim; i++) dst[i] = sb.vec[i] * inv;
                }
                if (c->bin_vecs) {
                    sil_rag_quantize_bin(dst, c->dim, c->bin_vecs + (size_t)d * (size_t)n_words);
                    if (c->store_int8 && c->int8_vecs && c->int8_scales)
                        sil_rag_quantize_int8(dst, c->dim, c->int8_vecs + (size_t)d * (size_t)c->dim, &c->int8_scales[d]);
                }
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

static inline int sil_rag_build_v2_mt_ex(const char* src_spec, const char* emb_path,
                                         const char* bpe_path, const char* out_path,
                                         int n_threads, int out_dim, int store_int8, int build_ivf) {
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
    int32_t dim = (out_dim > 0 && out_dim <= emb->hdr.d_model && (out_dim & 63) == 0) ? out_dim : emb->hdr.d_model;
    float* vecs = is_bin ? NULL : (float*)calloc((size_t)n_docs * (size_t)dim, sizeof(float));
    uint64_t* bin_vecs = is_bin ? (uint64_t*)calloc((size_t)n_docs * (size_t)(dim >> 6), sizeof(uint64_t)) : NULL;
    int8_t* int8_vecs = (is_bin && store_int8) ? (int8_t*)calloc((size_t)n_docs * (size_t)dim, sizeof(int8_t)) : NULL;
    float* int8_scales = (is_bin && store_int8) ? (float*)calloc((size_t)n_docs, sizeof(float)) : NULL;
    if ((is_bin && (!bin_vecs || (store_int8 && (!int8_vecs || !int8_scales)))) || (!is_bin && !vecs)) {
        free(vecs); free(bin_vecs); free(int8_vecs); free(int8_scales);
        bpe_free(bpe); sil_emb_free(emb); sil_rag_free(idx); return 1;
    }
    double t1 = sil_now_sec();
    printf("[RAG-V2] Encoding %d docs (dim=%d, int8=%d, thr=%d, lower=%d, mode=%s)...\n",
           n_docs, dim, store_int8 ? 1 : 0, n_threads, (emb->hdr.flags & SIL_EMB_FLAG_LOWERCASE) ? 1 : 0,
           is_bin ? "stream-v1->v2" : "mem-save-v2");
    fflush(stdout);
#if !defined(SIL_SINGLE_THREAD)
    if (n_threads > 1 && n_docs >= 16) {
        SilEmbEncodeCtx ctxs[64];
        SilThread ths[64];
        for (int t = 0; t < n_threads; t++) {
            ctxs[t].idx = idx; ctxs[t].emb = emb; ctxs[t].bpe = bpe;
            ctxs[t].vecs = vecs; ctxs[t].bin_vecs = bin_vecs;
            ctxs[t].int8_vecs = int8_vecs; ctxs[t].int8_scales = int8_scales;
            ctxs[t].n_docs = n_docs; ctxs[t].dim = dim; ctxs[t].store_int8 = store_int8 ? 1 : 0;
            ctxs[t].tid = t; ctxs[t].n_thr = n_threads; ctxs[t].t_start = t1;
            ths[t] = sil_thread_create(sil_emb_encode_worker, &ctxs[t]);
        }
        for (int t = 0; t < n_threads; t++) sil_thread_join(ths[t]);
    } else
#endif
    {
        SilEmbEncodeCtx c0 = { idx, emb, bpe, vecs, bin_vecs, int8_vecs, int8_scales, n_docs, dim, store_int8 ? 1 : 0, 0, 1, t1 };
        sil_emb_encode_range(&c0);
    }
    double t2 = sil_now_sec();
    int rc = 0;
    if (is_bin) {
        sil_rag_free(idx); idx = NULL;
        rc = sil_rag_upgrade_v1_to_v2_ivf(src_spec, out_path, bin_vecs, int8_vecs, int8_scales, dim, 60u, build_ivf);
    } else {
        rc = rag_write_v1_or_v2_ex(idx, out_path, vecs, dim, store_int8 ? 1 : 0, 60u, build_ivf);
        sil_rag_free(idx); idx = NULL;
    }
    free(vecs); free(bin_vecs); free(int8_vecs); free(int8_scales);
    bpe_free(bpe); sil_emb_free(emb);
    if (rc != 0) { fprintf(stderr, "[RAG-V2] Failed to save %s (rc=%d)\n", out_path, rc); return 1; }
    double enc_s = t2 - t1;
    printf("[RAG-V2] Built %s | docs=%d dim=%d int8=%d ivf=%d thr=%d | load=%.2fs enc=%.2fs (%.0f docs/s) save=%.2fs\n",
           out_path, n_docs, dim, store_int8 ? 1 : 0, build_ivf ? 1 : 0, n_threads, t1 - t0, enc_s, (enc_s > 0.0) ? ((double)n_docs / enc_s) : 0.0, sil_now_sec() - t2);
    return 0;
}

static inline int sil_rag_build_v2_mt(const char* src_spec, const char* emb_path,
                                      const char* bpe_path, const char* out_path, int n_threads) {
    return sil_rag_build_v2_mt_ex(src_spec, emb_path, bpe_path, out_path, n_threads, 0, 1, 0);
}

static inline int sil_rag_query_tsv_hybrid(const char* index_path, const char* in_tsv,
                                           const char* out_tsv, int top_k,
                                           const char* emb_path, const char* bpe_path) {
    if (!emb_path || !emb_path[0]) return sil_rag_query_tsv(index_path, in_tsv, out_tsv, top_k);
    SilRagIndex* idx = sil_rag_load(index_path);
    SilEmbModel* emb = sil_emb_load(emb_path);
    SilEmbQ8Stream* emb_q8 = emb ? NULL : sil_emb_q8_open_stream(emb_path);
    SilBpe* bpe = bpe_path ? bpe_load(bpe_path) : NULL;
    SilRagGate* gate = (emb || emb_q8) ? sil_rag_gate_load_for_embedder(NULL, emb_path) : NULL;
    if (!idx || (!emb && !emb_q8) || !bpe) {
        fprintf(stderr, "[RAG-HYBRID-TSV] Failed to load index, embedder, or BPE.\n");
        if (gate) sil_rag_gate_free(gate);
        if (bpe) bpe_free(bpe);
        if (emb) sil_emb_free(emb);
        if (emb_q8) sil_emb_q8_free(emb_q8);
        if (idx) sil_rag_free(idx);
        return -1;
    }
    FILE* fin = fopen(in_tsv, "rb");
    FILE* fout = fopen(out_tsv, "wb");
    if (!fin || !fout) {
        if (fin) fclose(fin);
        if (fout) fclose(fout);
        if (gate) sil_rag_gate_free(gate);
        bpe_free(bpe); sil_emb_free(emb); sil_emb_q8_free(emb_q8); sil_rag_free(idx);
        return -1;
    }
    char line[16384], ctx[4096];
    float qv[2048], gp[2];
    int rows = 0;
    while (fgets(line, (int)sizeof(line), fin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        char* tab = strchr(line, '\t');
        if (!len || !tab) continue;
        *tab = '\0';
        int hits = 0;
        ctx[0] = '\0';
        const char* q = tab + 1;
        if (gate && emb && emb->hdr.d_model > 0 && emb->hdr.d_model <= 2048 &&
            sil_emb_encode_text(emb, bpe, q, qv) == 0) {
            sil_rag_gate_predict(gate, qv, emb->hdr.d_model, q, gp);
            if (gp[0] >= gate->hdr.thresh[0])
                hits = sil_rag_query_hybrid(idx, q, qv, emb->hdr.d_model, top_k, ctx, sizeof(ctx));
        } else if (gate && emb_q8 && emb_q8->hdr.d_model > 0 && emb_q8->hdr.d_model <= 2048 &&
                   sil_emb_q8_encode_text(emb_q8, bpe, q, qv) == 0) {
            sil_rag_gate_predict(gate, qv, emb_q8->hdr.d_model, q, gp);
            if (gp[0] >= gate->hdr.thresh[0])
                hits = sil_rag_query_hybrid(idx, q, qv, emb_q8->hdr.d_model, top_k, ctx, sizeof(ctx));
        } else if (!sil_rag_should_skip_query(q)) {
            if (emb) hits = sil_rag_query_auto(idx, emb, bpe, q, top_k, ctx, sizeof(ctx));
            else if (emb_q8 && emb_q8->hdr.d_model > 0 && emb_q8->hdr.d_model <= 2048 &&
                     sil_emb_q8_encode_text(emb_q8, bpe, q, qv) == 0)
                hits = sil_rag_query_hybrid(idx, q, qv, emb_q8->hdr.d_model, top_k, ctx, sizeof(ctx));
            else hits = sil_rag_query(idx, q, top_k, ctx, sizeof(ctx));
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
    if (gate) sil_rag_gate_free(gate);
    bpe_free(bpe); sil_emb_free(emb); sil_emb_q8_free(emb_q8); sil_rag_free(idx);
    printf("[RAG-HYBRID] Queried %d rows from %s -> %s (top-k=%d)\n", rows, in_tsv, out_tsv, top_k);
    return ferr ? -1 : 0;
}

static inline int sil_emb_run_self_test(void) {
    printf("[SELF-TEST-RAG-EMBED] Running bidirectional .silemb v1 encoder checks...\n");
    int fail = 0;
    const char* pe = "shale_emb_test.silemb";
    const char* pr = "shale_emb_rag_v2.silrag";
    SilEmbModel* m = sil_emb_create_synthetic(2, 64, 4, 128, 256, 32, 42u);
    SilEmbModel* m2 = NULL;
    if (!m || sil_emb_save(m, pe) != 0 || (m2 = sil_emb_load(pe)) == NULL) {
        printf("  [FAIL] save/load .silemb\n");
        sil_emb_free(m); sil_emb_free(m2); remove(pe);
        return 1;
    }
    int32_t ta[4] = { 5, 11, 23, 41 }, tb[4] = { 5, 11, 23, 99 };
    float va[64], va2[64], vb[64];
    sil_emb_encode_tokens(m, ta, 4, va);
    sil_emb_encode_tokens(m2, ta, 4, va2);
    sil_emb_encode_tokens(m2, tb, 4, vb);
    float rt_err = 0.0f, norm_sq = 0.0f, bi_diff = 0.0f;
    for (int i = 0; i < 64; i++) {
        float e = fabsf(va[i] - va2[i]);
        if (e > rt_err) rt_err = e;
        norm_sq += va[i] * va[i];
        bi_diff += fabsf(va[i] - vb[i]);
    }
    int ok_rt = (rt_err == 0.0f), ok_nrm = (fabsf(sqrtf(norm_sq) - 1.0f) < 1e-5f), ok_bi = (bi_diff > 1e-3f);
    printf("  [%s] .silemb save/load bit-exact | max_err=%.2e\n", ok_rt ? "PASS" : "FAIL", rt_err);
    printf("  [%s] unit L2 norm | norm=%.6f\n", ok_nrm ? "PASS" : "FAIL", sqrtf(norm_sq));
    printf("  [%s] bidirectional attention sensitive to suffix | l1_diff=%.4f\n", ok_bi ? "PASS" : "FAIL", bi_diff);
    if (!ok_rt || !ok_nrm || !ok_bi) fail = 1;

    const char* corp =
        "[Wiki | Target Alpha] Apollo seventeen landed in December nineteen seventy two.\n\n"
        "[Wiki | Noise Beta] Bicycles use gears, chains, and brake calipers.\n\n"
        "[Wiki | Noise Gamma] Oranges grow on evergreen citrus trees.\n\n"
        "[Wiki | Noise Delta] Quarks interact via the strong nuclear force.\n";
    SilRagIndex* mem = sil_rag_load_buffer(corp, strlen(corp));
    float dvecs[4 * 64];
    for (int d = 0; d < 4; d++) {
        int32_t dt[4] = { 10 + d * 7, 20 + d * 5, 30 + d * 3, 40 + d };
        sil_emb_encode_tokens(m2, dt, 4, dvecs + d * 64);
    }
    int ok_hy = 0;
    if (mem && sil_rag_save_v2(mem, pr, dvecs, 64, 1, 60u) == 0) {
        SilRagIndex* r2 = sil_rag_load(pr);
        int32_t qt[4] = { 10, 20, 30, 40 };
        float qv[64]; char buf[512];
        sil_emb_encode_tokens(m2, qt, 4, qv);
        int hits = r2 ? sil_rag_query_hybrid(r2, "unrelated lunar phrase", qv, 64, 1, buf, sizeof(buf)) : 0;
        float qv96[96];
        memcpy(qv96, qv, 64u * sizeof(float));
        for (int i = 64; i < 96; i++) qv96[i] = 0.25f * (float)((i & 1) ? 1 : -1);
        char buf96[512];
        int hits96 = r2 ? sil_rag_query_hybrid(r2, "unrelated lunar phrase", qv96, 96, 1, buf96, sizeof(buf96)) : 0;
        ok_hy = (hits >= 1 && strstr(buf, "Target Alpha") != NULL &&
                 hits96 >= 1 && strstr(buf96, "Target Alpha") != NULL);
        sil_rag_free(r2);
    }
    sil_rag_free(mem);
    printf("  [%s] end-to-end .silemb -> SILRAG v2 hybrid rank #1\n", ok_hy ? "PASS" : "FAIL");
    if (!ok_hy) fail = 1;
    if (sil_rag_gate_self_test() != 0) fail = 1;
    sil_emb_free(m); sil_emb_free(m2);
    remove(pe); remove(pr);
    printf("[SELF-TEST-RAG-EMBED] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    return fail;
}

#endif
