#ifndef SIL_RAG_EMBED_Q8_H
#define SIL_RAG_EMBED_Q8_H

/* Low-RAM streaming int8-quantized .silemb reader/writer (SIL_EMB_FLAG_INT8, v1).
 * Keeps ONLY quantized transformer layers in RAM (~3.5 MB for 4L/d=256) and seeks
 * tok_emb rows on demand from FILE* (~5 KB per query). Pure ISO C99 + optional AVX2. */

#include "runtime/rag_embed.h"
#include "runtime/rag_hybrid.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int8_t* q;     /* [rows, cols] */
    float*  sc;    /* [rows] */
    int     rows, cols;
} SilEmbQ8Mat;

typedef struct {
    SilEmbHeader hdr;
    FILE*        fp;
    uint64_t     off_tok_q;
    uint64_t     off_tok_sc;
    float*       ln1;   /* [L, d] */
    SilEmbQ8Mat* wq;
    SilEmbQ8Mat* wk;
    SilEmbQ8Mat* wv;
    SilEmbQ8Mat* wo;
    float*       ln2;   /* [L, d] */
    SilEmbQ8Mat* w1;
    SilEmbQ8Mat* w3;
    SilEmbQ8Mat* w2;
    float*       ln_f;  /* [d] */
    float*       rope_cos;
    float*       rope_sin;
    size_t       resident_bytes;
} SilEmbQ8Stream;

static inline int sil_emb_q8_fseek(FILE* f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (long long)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

static inline void sil_emb_q8_mat_free(SilEmbQ8Mat* mt) {
    if (!mt) return;
    free(mt->q); free(mt->sc);
    mt->q = NULL; mt->sc = NULL;
}

static inline void sil_emb_q8_free(SilEmbQ8Stream* s) {
    if (!s) return;
    if (s->fp) fclose(s->fp);
    int L = s->hdr.n_layers;
    for (int l = 0; l < L; l++) {
        if (s->wq) sil_emb_q8_mat_free(&s->wq[l]);
        if (s->wk) sil_emb_q8_mat_free(&s->wk[l]);
        if (s->wv) sil_emb_q8_mat_free(&s->wv[l]);
        if (s->wo) sil_emb_q8_mat_free(&s->wo[l]);
        if (s->w1) sil_emb_q8_mat_free(&s->w1[l]);
        if (s->w3) sil_emb_q8_mat_free(&s->w3[l]);
        if (s->w2) sil_emb_q8_mat_free(&s->w2[l]);
    }
    free(s->wq); free(s->wk); free(s->wv); free(s->wo);
    free(s->w1); free(s->w3); free(s->w2);
    free(s->ln1); free(s->ln2); free(s->ln_f);
    free(s->rope_cos); free(s->rope_sin);
    free(s);
}

static inline int sil_emb_q8_write_mat(FILE* f, const float* w, int rows, int cols,
                                       int8_t* qbuf, float* scbuf) {
    for (int r = 0; r < rows; r++) {
        sil_rag_quantize_int8(w + (size_t)r * (size_t)cols, cols,
                              qbuf + (size_t)r * (size_t)cols, &scbuf[r]);
    }
    size_t nq = (size_t)rows * (size_t)cols;
    if (fwrite(qbuf, 1, nq, f) != nq) return -1;
    if (fwrite(scbuf, sizeof(float), (size_t)rows, f) != (size_t)rows) return -1;
    return 0;
}

static inline int sil_emb_quantize_save_q8(const SilEmbModel* m, const char* out_path) {
    if (!m || !out_path || !out_path[0]) return -1;
    const SilEmbHeader* h = &m->hdr;
    int L = h->n_layers, d = h->d_model, ff = h->d_ff, V = h->vocab_size;
    size_t max_rows = (size_t)V;
    if ((size_t)d > max_rows) max_rows = (size_t)d;
    if ((size_t)ff > max_rows) max_rows = (size_t)ff;
    size_t max_q = (size_t)V * (size_t)d;
    if ((size_t)d * (size_t)d > max_q) max_q = (size_t)d * (size_t)d;
    if ((size_t)ff * (size_t)d > max_q) max_q = (size_t)ff * (size_t)d;
    int8_t* qbuf = (int8_t*)malloc(max_q);
    float* scbuf = (float*)malloc(max_rows * sizeof(float));
    char tmp[1024];
    int tl = snprintf(tmp, sizeof(tmp), "%s.tmp", out_path);
    if (!qbuf || !scbuf || tl <= 0 || tl >= (int)sizeof(tmp)) {
        free(qbuf); free(scbuf); return -1;
    }
    FILE* f = fopen(tmp, "wb");
    if (!f) { free(qbuf); free(scbuf); return -1; }
    SilEmbHeader oh = *h;
    oh.flags |= SIL_EMB_FLAG_INT8;
    int err = (fwrite(&oh, 1, sizeof(oh), f) != sizeof(oh));
    if (!err) err |= (sil_emb_q8_write_mat(f, m->tok_emb, V, d, qbuf, scbuf) != 0);
    for (int l = 0; !err && l < L; l++) {
        size_t dd = (size_t)d * (size_t)d, fd = (size_t)ff * (size_t)d;
        err |= (fwrite(m->ln1 + (size_t)l * (size_t)d, sizeof(float), (size_t)d, f) != (size_t)d);
        err |= (sil_emb_q8_write_mat(f, m->wq + (size_t)l * dd, d, d, qbuf, scbuf) != 0);
        err |= (sil_emb_q8_write_mat(f, m->wk + (size_t)l * dd, d, d, qbuf, scbuf) != 0);
        err |= (sil_emb_q8_write_mat(f, m->wv + (size_t)l * dd, d, d, qbuf, scbuf) != 0);
        err |= (sil_emb_q8_write_mat(f, m->wo + (size_t)l * dd, d, d, qbuf, scbuf) != 0);
        err |= (fwrite(m->ln2 + (size_t)l * (size_t)d, sizeof(float), (size_t)d, f) != (size_t)d);
        err |= (sil_emb_q8_write_mat(f, m->w1 + (size_t)l * fd, ff, d, qbuf, scbuf) != 0);
        err |= (sil_emb_q8_write_mat(f, m->w3 + (size_t)l * fd, ff, d, qbuf, scbuf) != 0);
        err |= (sil_emb_q8_write_mat(f, m->w2 + (size_t)l * fd, d, ff, qbuf, scbuf) != 0);
    }
    if (!err) err |= (fwrite(m->ln_f, sizeof(float), (size_t)d, f) != (size_t)d);
    if (fflush(f) != 0) err = 1;
    if (fclose(f) != 0) err = 1;
    free(qbuf); free(scbuf);
    if (err) { remove(tmp); return -1; }
    remove(out_path);
    if (rename(tmp, out_path) != 0) { remove(tmp); return -1; }
    return 0;
}

static inline int sil_emb_q8_read_mat(FILE* f, SilEmbQ8Mat* mt, int rows, int cols, size_t* res) {
    size_t nq = (size_t)rows * (size_t)cols;
    mt->rows = rows; mt->cols = cols;
    mt->q = (int8_t*)malloc(nq);
    mt->sc = (float*)malloc((size_t)rows * sizeof(float));
    if (!mt->q || !mt->sc) return -1;
    if (fread(mt->q, 1, nq, f) != nq ||
        fread(mt->sc, sizeof(float), (size_t)rows, f) != (size_t)rows) return -1;
    *res += nq + (size_t)rows * sizeof(float);
    return 0;
}

static inline SilEmbQ8Stream* sil_emb_q8_open_stream(const char* path) {
    if (!path || !path[0]) return NULL;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    SilEmbHeader h;
    if (fread(&h, 1, sizeof(h), f) != sizeof(h) ||
        h.magic != SIL_EMB_MAGIC || h.version != SIL_EMB_VERSION ||
        !(h.flags & SIL_EMB_FLAG_INT8) || h.n_layers <= 0 || h.d_model <= 0 ||
        h.n_heads <= 0 || h.head_dim <= 0 || h.n_heads * h.head_dim != h.d_model ||
        h.d_ff <= 0 || h.vocab_size <= 0 || h.max_seq <= 0) {
        fclose(f); return NULL;
    }
    SilEmbQ8Stream* s = (SilEmbQ8Stream*)calloc(1, sizeof(SilEmbQ8Stream));
    if (!s) { fclose(f); return NULL; }
    s->hdr = h;
    s->fp = f;
    int L = h.n_layers, d = h.d_model, ff = h.d_ff, V = h.vocab_size;
    s->off_tok_q = (uint64_t)sizeof(SilEmbHeader);
    s->off_tok_sc = s->off_tok_q + (uint64_t)V * (uint64_t)d;
    uint64_t off_layers = s->off_tok_sc + (uint64_t)V * sizeof(float);
    s->wq = (SilEmbQ8Mat*)calloc((size_t)L, sizeof(SilEmbQ8Mat));
    s->wk = (SilEmbQ8Mat*)calloc((size_t)L, sizeof(SilEmbQ8Mat));
    s->wv = (SilEmbQ8Mat*)calloc((size_t)L, sizeof(SilEmbQ8Mat));
    s->wo = (SilEmbQ8Mat*)calloc((size_t)L, sizeof(SilEmbQ8Mat));
    s->w1 = (SilEmbQ8Mat*)calloc((size_t)L, sizeof(SilEmbQ8Mat));
    s->w3 = (SilEmbQ8Mat*)calloc((size_t)L, sizeof(SilEmbQ8Mat));
    s->w2 = (SilEmbQ8Mat*)calloc((size_t)L, sizeof(SilEmbQ8Mat));
    s->ln1 = (float*)malloc((size_t)L * (size_t)d * sizeof(float));
    s->ln2 = (float*)malloc((size_t)L * (size_t)d * sizeof(float));
    s->ln_f = (float*)malloc((size_t)d * sizeof(float));
    if (!s->wq || !s->wk || !s->wv || !s->wo || !s->w1 || !s->w3 || !s->w2 ||
        !s->ln1 || !s->ln2 || !s->ln_f || sil_emb_q8_fseek(f, off_layers) != 0) {
        sil_emb_q8_free(s); return NULL;
    }
    size_t res = ((size_t)L * 2u + 1u) * (size_t)d * sizeof(float);
    int err = 0;
    for (int l = 0; !err && l < L; l++) {
        err |= (fread(s->ln1 + (size_t)l * (size_t)d, sizeof(float), (size_t)d, f) != (size_t)d);
        err |= (sil_emb_q8_read_mat(f, &s->wq[l], d, d, &res) != 0);
        err |= (sil_emb_q8_read_mat(f, &s->wk[l], d, d, &res) != 0);
        err |= (sil_emb_q8_read_mat(f, &s->wv[l], d, d, &res) != 0);
        err |= (sil_emb_q8_read_mat(f, &s->wo[l], d, d, &res) != 0);
        err |= (fread(s->ln2 + (size_t)l * (size_t)d, sizeof(float), (size_t)d, f) != (size_t)d);
        err |= (sil_emb_q8_read_mat(f, &s->w1[l], ff, d, &res) != 0);
        err |= (sil_emb_q8_read_mat(f, &s->w3[l], ff, d, &res) != 0);
        err |= (sil_emb_q8_read_mat(f, &s->w2[l], d, ff, &res) != 0);
    }
    if (!err) err |= (fread(s->ln_f, sizeof(float), (size_t)d, f) != (size_t)d);
    if (err) { sil_emb_q8_free(s); return NULL; }
    int half = h.head_dim >> 1;
    size_t rn = (size_t)h.max_seq * (size_t)half;
    s->rope_cos = (float*)malloc(rn * sizeof(float));
    s->rope_sin = (float*)malloc(rn * sizeof(float));
    if (!s->rope_cos || !s->rope_sin) { sil_emb_q8_free(s); return NULL; }
    float theta = (h.rope_theta > 0.0f) ? h.rope_theta : 10000.0f;
    for (int i = 0; i < half; i++) {
        float freq = powf(theta, -2.0f * (float)i / (float)h.head_dim);
        for (int p = 0; p < h.max_seq; p++) {
            float ang = (float)p * freq;
            s->rope_cos[(size_t)p * (size_t)half + (size_t)i] = cosf(ang);
            s->rope_sin[(size_t)p * (size_t)half + (size_t)i] = sinf(ang);
        }
    }
    res += rn * 2u * sizeof(float);
    s->resident_bytes = res;
    return s;
}

static inline void sil_emb_q8_matvec(const SilEmbQ8Mat* mt, const float* x,
                                     int8_t* xq_scratch, float* y) {
    float x_sc = 0.0f;
    sil_rag_quantize_int8(x, mt->cols, xq_scratch, &x_sc);
    for (int r = 0; r < mt->rows; r++) {
        int32_t dot = sil_rag_dot_i8(mt->q + (size_t)r * (size_t)mt->cols, xq_scratch, mt->cols);
        y[r] = (float)dot * mt->sc[r] * x_sc;
    }
}

static inline int sil_emb_q8_encode_tokens(const SilEmbQ8Stream* s, const int32_t* toks,
                                           int n_tok, float* out_vec) {
    if (!s || !s->fp || !toks || n_tok <= 0 || !out_vec) return -1;
    const SilEmbHeader* h = &s->hdr;
    int d = h->d_model, ff = h->d_ff, nh = h->n_heads, hd = h->head_dim, V = h->vocab_size;
    int T = (n_tok > h->max_seq) ? h->max_seq : n_tok;
    int max_c = (ff > d) ? ff : d;
    float* x = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* nx = (float*)calloc((size_t)d, sizeof(float));
    float* q = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* k = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* v = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* ao = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* sc = (float*)calloc((size_t)T, sizeof(float));
    float* g1 = (float*)calloc((size_t)ff, sizeof(float));
    float* g3 = (float*)calloc((size_t)ff, sizeof(float));
    int8_t* xq = (int8_t*)malloc((size_t)max_c);
    if (!x || !nx || !q || !k || !v || !ao || !sc || !g1 || !g3 || !xq) {
        free(x); free(nx); free(q); free(k); free(v); free(ao); free(sc); free(g1); free(g3); free(xq);
        return -1;
    }
    /* Stream-seek only the T token embedding rows (~5 KB/query). */
    for (int t = 0; t < T; t++) {
        int32_t tid = (toks[t] >= 0 && toks[t] < V) ? toks[t] : 0;
        float row_sc = 0.0f;
        if (sil_emb_q8_fseek(s->fp, s->off_tok_q + (uint64_t)tid * (uint64_t)d) != 0 ||
            fread(xq, 1, (size_t)d, s->fp) != (size_t)d ||
            sil_emb_q8_fseek(s->fp, s->off_tok_sc + (uint64_t)tid * sizeof(float)) != 0 ||
            fread(&row_sc, sizeof(float), 1, s->fp) != 1) {
            free(x); free(nx); free(q); free(k); free(v); free(ao); free(sc); free(g1); free(g3); free(xq);
            return -1;
        }
        float* xt = x + (size_t)t * (size_t)d;
        for (int i = 0; i < d; i++) xt[i] = (float)xq[i] * row_sc;
    }
    float inv_sqrt = 1.0f / sqrtf((float)hd);
    for (int l = 0; l < h->n_layers; l++) {
        const float* ln1 = s->ln1 + (size_t)l * (size_t)d;
        const float* ln2 = s->ln2 + (size_t)l * (size_t)d;
        for (int t = 0; t < T; t++) {
            sil_emb_rmsnorm(x + (size_t)t * (size_t)d, ln1, d, h->rms_eps, nx);
            float* qt = q + (size_t)t * (size_t)d;
            float* kt = k + (size_t)t * (size_t)d;
            float* vt = v + (size_t)t * (size_t)d;
            sil_emb_q8_matvec(&s->wq[l], nx, xq, qt);
            sil_emb_q8_matvec(&s->wk[l], nx, xq, kt);
            sil_emb_q8_matvec(&s->wv[l], nx, xq, vt);
            sil_emb_rope_tab(qt, nh, hd, t, s->rope_cos, s->rope_sin);
            sil_emb_rope_tab(kt, nh, hd, t, s->rope_cos, s->rope_sin);
            if (h->flags & SIL_EMB_FLAG_QKNORM) {
                for (int hi = 0; hi < nh; hi++) {
                    sil_emb_rmsnorm(qt + (size_t)hi * (size_t)hd, NULL, hd, h->rms_eps, qt + (size_t)hi * (size_t)hd);
                    sil_emb_rmsnorm(kt + (size_t)hi * (size_t)hd, NULL, hd, h->rms_eps, kt + (size_t)hi * (size_t)hd);
                }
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
                    for (int i = 0; i < hd; i++) dot += qh[i] * kh[i];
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
                    for (int i = 0; i < hd; i++) ah[i] += w * vh[i];
                }
            }
            sil_emb_q8_matvec(&s->wo[l], at, xq, nx);
            float* xt = x + (size_t)t * (size_t)d;
            for (int i = 0; i < d; i++) xt[i] += nx[i];
            sil_emb_rmsnorm(xt, ln2, d, h->rms_eps, nx);
            sil_emb_q8_matvec(&s->w1[l], nx, xq, g1);
            sil_emb_q8_matvec(&s->w3[l], nx, xq, g3);
            for (int i = 0; i < ff; i++) g1[i] = (g1[i] / (1.0f + expf(-g1[i]))) * g3[i];
            sil_emb_q8_matvec(&s->w2[l], g1, xq, nx);
            for (int i = 0; i < d; i++) xt[i] += nx[i];
        }
    }
    for (int i = 0; i < d; i++) out_vec[i] = 0.0f;
    for (int t = 0; t < T; t++) {
        sil_emb_rmsnorm(x + (size_t)t * (size_t)d, s->ln_f, d, h->rms_eps, nx);
        for (int i = 0; i < d; i++) out_vec[i] += nx[i];
    }
    float ss = 0.0f;
    for (int i = 0; i < d; i++) { out_vec[i] /= (float)T; ss += out_vec[i] * out_vec[i]; }
    float inv_n = (ss > 1e-12f) ? (1.0f / sqrtf(ss)) : 0.0f;
    for (int i = 0; i < d; i++) out_vec[i] *= inv_n;
    free(x); free(nx); free(q); free(k); free(v); free(ao); free(sc); free(g1); free(g3); free(xq);
    return 0;
}

static inline int sil_emb_q8_encode_text(const SilEmbQ8Stream* s, const SilBpe* bpe,
                                         const char* text, float* out_vec) {
    if (!s || !bpe || !text || !out_vec) return -1;
    int cap = s->hdr.max_seq;
    int32_t* toks = (int32_t*)malloc((size_t)(cap + 16) * sizeof(int32_t));
    if (!toks) return -1;
    const char* src = text;
    char* nbuf = NULL;
    if (s->hdr.flags & SIL_EMB_FLAG_LOWERCASE) {
        nbuf = (char*)malloc(4096u);
        if (nbuf) { sil_emb_normalize_text(text, nbuf, 4096u, 1); src = nbuf; }
    }
    int n = bpe_encode(bpe, src, strlen(src), toks, cap);
    free(nbuf);
    if (n <= 0) { toks[0] = 0; n = 1; }
    int rc = sil_emb_q8_encode_tokens(s, toks, n, out_vec);
    free(toks);
    return rc;
}

#endif
