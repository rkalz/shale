#ifndef SIL_TRAIN_RAG_GATE_H
#define SIL_TRAIN_RAG_GATE_H

/* Pure ISO C99 trainer for Shale's 2-head .silgate RAG retrieval router MLP.
 * Encodes training TSV utterances with our native .silemb encoder across CPU threads,
 * trains a d_in -> d_hid -> 2 SiLU MLP with AdamW + inverted dropout + masked BCE,
 * calibrates recall-weighted thresholds on the held-out validation split, and saves
 * the portable .silgate binary atomically. */

#include "runtime/rag_embed_data.h"
#include "runtime/rag_gate.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int8_t y0;
    int8_t y1;
    char*  text;
} SilGateRow;

typedef struct {
    const SilGateRow*  rows;
    const SilEmbModel* emb;
    const SilBpe*      bpe;
    float*             X;
    int                n_rows;
    int                emb_dim;
    int                d_in;
    int                tid;
    int                n_thr;
} SilGateEncCtx;

static inline void sil_gate_encode_range(SilGateEncCtx* c) {
    SilEmbEncBuf sb;
    if (sil_emb_enc_buf_alloc(&sb, &c->emb->hdr) != 0) return;
    int cap = c->emb->hdr.max_seq;
    int do_low = (c->emb->hdr.flags & SIL_EMB_FLAG_LOWERCASE) ? 1 : 0;
    for (int i = c->tid; i < c->n_rows; i += c->n_thr) {
        const char* txt = c->rows[i].text;
        const char* src = txt;
        if (do_low) {
            sil_emb_normalize_text(txt, sb.nbuf, 4096u, 1);
            src = sb.nbuf;
        }
        int n = bpe_encode(c->bpe, src, strlen(src), sb.toks, cap);
        if (n <= 0) { sb.toks[0] = 0; n = 1; }
        float* row_x = c->X + (size_t)i * (size_t)c->d_in;
        if (sil_emb_encode_tokens_buf(c->emb, sb.toks, n, row_x, &sb) != 0) {
            memset(row_x, 0, (size_t)c->emb_dim * sizeof(float));
        }
        float ex[SIL_GATE_EXTRA_DIM];
        sil_rag_gate_extract_extra(txt, ex);
        memcpy(row_x + c->emb_dim, ex, SIL_GATE_EXTRA_DIM * sizeof(float));
    }
    sil_emb_enc_buf_free(&sb);
}

#if !defined(SIL_SINGLE_THREAD)
static SilThreadRet SIL_THREAD_CALL sil_gate_encode_worker(void* arg) {
    sil_gate_encode_range((SilGateEncCtx*)arg);
    return 0;
}
#endif

static inline uint32_t sil_gate_rng(uint32_t* st) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *st = x ? x : 1u;
    return *st;
}

static inline float sil_gate_rng_unif(uint32_t* st) {
    return (float)(sil_gate_rng(st) & 0xFFFFFFu) / (float)0x1000000u;
}

static inline char* sil_gate_strdup(const char* s, size_t len) {
    char* p = (char*)malloc(len + 1u);
    if (!p) return NULL;
    memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

static inline int sil_gate_load_tsv(const char* path, SilGateRow** out_rows, int* out_n) {
    *out_rows = NULL; *out_n = 0;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    SilGateRow* rows = NULL;
    int n = 0, cap = 0;
    char line[8192];
    while (fgets(line, (int)sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) line[--len] = '\0';
        if (len == 0u) continue;
        char* t1 = strchr(line, '\t');
        if (!t1) continue;
        char* t2 = strchr(t1 + 1, '\t');
        if (!t2) continue;
        *t1 = '\0'; *t2 = '\0';
        int y0 = atoi(line);
        int y1 = atoi(t1 + 1);
        const char* txt = t2 + 1;
        size_t tl = strlen(txt);
        if (tl == 0u || (y0 != -1 && y0 != 0 && y0 != 1) || (y1 != -1 && y1 != 0 && y1 != 1)) continue;
        if (n == cap) {
            int ncap = cap ? cap * 2 : 1024;
            SilGateRow* nr = (SilGateRow*)realloc(rows, (size_t)ncap * sizeof(SilGateRow));
            if (!nr) { fclose(f); free(rows); return -1; }
            rows = nr; cap = ncap;
        }
        rows[n].y0 = (int8_t)y0;
        rows[n].y1 = (int8_t)y1;
        rows[n].text = sil_gate_strdup(txt, tl);
        if (!rows[n].text) { fclose(f); for (int i = 0; i < n; i++) free(rows[i].text); free(rows); return -1; }
        n++;
    }
    fclose(f);
    *out_rows = rows; *out_n = n;
    return 0;
}

static inline void sil_gate_forward_sample(const float* x, int d_in, int d_hid,
                                           const float* w1, const float* b1,
                                           const float* w2, const float* b2,
                                           float* h_pre, float* h_act, float out_p[2]) {
    if (d_hid > 0) {
        for (int j = 0; j < d_hid; j++) {
            const float* wr = w1 + (size_t)j * (size_t)d_in;
            float z = b1[j];
            for (int i = 0; i < d_in; i++) z += wr[i] * x[i];
            h_pre[j] = z;
            h_act[j] = sil_rag_gate_silu(z);
        }
        for (int k = 0; k < 2; k++) {
            const float* wr = w2 + (size_t)k * (size_t)d_hid;
            float z = b2[k];
            for (int j = 0; j < d_hid; j++) z += wr[j] * h_act[j];
            out_p[k] = sil_rag_gate_sigmoid(z);
        }
    } else {
        for (int k = 0; k < 2; k++) {
            const float* wr = w2 + (size_t)k * (size_t)d_in;
            float z = b2[k];
            for (int i = 0; i < d_in; i++) z += wr[i] * x[i];
            out_p[k] = sil_rag_gate_sigmoid(z);
        }
    }
}

static inline void sil_gate_adamw(float* p, float* g, float* m, float* v, size_t n,
                                  float lr, float wd, float b1, float b2, float bc1, float bc2) {
    float ib1 = 1.0f - b1, ib2 = 1.0f - b2;
    for (size_t i = 0u; i < n; i++) {
        float gi = g[i];
        m[i] = b1 * m[i] + ib1 * gi;
        v[i] = b2 * v[i] + ib2 * gi * gi;
        float mh = m[i] / bc1;
        float vh = v[i] / bc2;
        if (wd > 0.0f) p[i] *= (1.0f - lr * wd);
        p[i] -= lr * mh / (sqrtf(vh) + 1e-8f);
        g[i] = 0.0f;
    }
}

static inline float sil_gate_eval_val(const float* X, const SilGateRow* rows,
                                      const int* idx, int n, int d_in, int d_hid,
                                      const float* w1, const float* b1,
                                      const float* w2, const float* b2,
                                      float* val_p0, float* val_p1) {
    float h_pre[SIL_GATE_MAX_HID], h_act[SIL_GATE_MAX_HID];
    double loss = 0.0;
    int cnt = 0;
    for (int ii = 0; ii < n; ii++) {
        int r = idx[ii];
        float p[2];
        sil_gate_forward_sample(X + (size_t)r * (size_t)d_in, d_in, d_hid, w1, b1, w2, b2, h_pre, h_act, p);
        if (val_p0) val_p0[ii] = p[0];
        if (val_p1) val_p1[ii] = p[1];
        int ys[2] = { rows[r].y0, rows[r].y1 };
        for (int k = 0; k < 2; k++) {
            if (ys[k] < 0) continue;
            float pk = p[k];
            if (pk < 1e-6f) pk = 1e-6f;
            if (pk > 1.0f - 1e-6f) pk = 1.0f - 1e-6f;
            loss += (ys[k] == 1) ? -log((double)pk) : -log((double)(1.0f - pk));
            cnt++;
        }
    }
    return (cnt > 0) ? (float)(loss / (double)cnt) : 0.0f;
}

static inline float sil_gate_calibrate_head(const SilGateRow* rows, const int* idx, int n,
                                            const float* probs, int head, float beta,
                                            float* out_acc, float* out_prec, float* out_rec, float* out_f1) {
    float best_t = 0.50f, best_fb = -1.0f, b2 = beta * beta;
    float ba = 0.0f, bp = 0.0f, br = 0.0f, bf1 = 0.0f;
    for (int ti = 20; ti <= 80; ti += 2) {
        float t = 0.01f * (float)ti;
        int tp = 0, fp = 0, tn = 0, fn = 0;
        for (int ii = 0; ii < n; ii++) {
            int y = (head == 0) ? rows[idx[ii]].y0 : rows[idx[ii]].y1;
            if (y < 0) continue;
            int pred = (probs[ii] >= t) ? 1 : 0;
            if (pred && y) tp++;
            else if (pred && !y) fp++;
            else if (!pred && y) fn++;
            else tn++;
        }
        int tot = tp + fp + tn + fn;
        if (tot == 0) continue;
        float prec = (tp + fp > 0) ? ((float)tp / (float)(tp + fp)) : 0.0f;
        float rec  = (tp + fn > 0) ? ((float)tp / (float)(tp + fn)) : 0.0f;
        float f1   = (prec + rec > 0.0f) ? (2.0f * prec * rec / (prec + rec)) : 0.0f;
        float fb   = (b2 * prec + rec > 0.0f) ? ((1.0f + b2) * prec * rec / (b2 * prec + rec)) : 0.0f;
        if (fb > best_fb) {
            best_fb = fb; best_t = t;
            ba = (float)(tp + tn) / (float)tot;
            bp = prec; br = rec; bf1 = f1;
        }
    }
    *out_acc = ba; *out_prec = bp; *out_rec = br; *out_f1 = bf1;
    return best_t;
}

static inline int sil_rag_gate_train_cli(int argc, char** argv) {
    const char* tsv_path = argv[2];
    const char* emb_path = argv[3];
    const char* bpe_path = argv[4];
    const char* out_path = argv[5];
    int d_hid = 32, epochs = 60, threads = 12, batch = 64;
    float lr = 0.004f, wd = 0.002f, dropout = 0.15f, val_frac = 0.15f;
    uint32_t seed = 42u;
    for (int i = 6; i < argc; i++) {
        if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) d_hid = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--wd") == 0 && i + 1 < argc) wd = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--dropout") == 0 && i + 1 < argc) dropout = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--val-frac") == 0 && i + 1 < argc) val_frac = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
    }
    if (d_hid < 0) d_hid = 0;
    if (d_hid > (int)SIL_GATE_MAX_HID) d_hid = (int)SIL_GATE_MAX_HID;
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    if (val_frac < 0.05f) val_frac = 0.05f;
    if (val_frac > 0.40f) val_frac = 0.40f;
    if (dropout < 0.0f) dropout = 0.0f;
    if (dropout > 0.6f) dropout = 0.6f;

    SilGateRow* rows = NULL;
    int n_rows = 0;
    if (sil_gate_load_tsv(tsv_path, &rows, &n_rows) != 0 || n_rows < 20) {
        fprintf(stderr, "[RAG-GATE] Failed to load TSV or too few rows: %s\n", tsv_path);
        return 1;
    }
    SilEmbModel* emb = sil_emb_load(emb_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!emb || !bpe) {
        fprintf(stderr, "[RAG-GATE] Failed to load embedder or BPE.\n");
        if (bpe) bpe_free(bpe);
        if (emb) sil_emb_free(emb);
        for (int i = 0; i < n_rows; i++) free(rows[i].text);
        free(rows);
        return 1;
    }
    int emb_dim = emb->hdr.d_model;
    int d_in = emb_dim + (int)SIL_GATE_EXTRA_DIM;
    if (d_in > (int)SIL_GATE_MAX_IN) {
        fprintf(stderr, "[RAG-GATE] d_in=%d exceeds SIL_GATE_MAX_IN.\n", d_in);
        bpe_free(bpe); sil_emb_free(emb);
        for (int i = 0; i < n_rows; i++) free(rows[i].text);
        free(rows);
        return 1;
    }
    float* X = (float*)calloc((size_t)n_rows * (size_t)d_in, sizeof(float));
    if (!X) { bpe_free(bpe); sil_emb_free(emb); return 1; }

    double t0 = sil_now_sec();
    printf("[RAG-GATE] Encoding %d rows (emb_dim=%d, d_in=%d, thr=%d, lower=%d)...\n",
           n_rows, emb_dim, d_in, threads, (emb->hdr.flags & SIL_EMB_FLAG_LOWERCASE) ? 1 : 0);
    fflush(stdout);
#if !defined(SIL_SINGLE_THREAD)
    if (threads > 1 && n_rows >= 32) {
        SilGateEncCtx ctxs[64];
        SilThread ths[64];
        for (int t = 0; t < threads; t++) {
            ctxs[t].rows = rows; ctxs[t].emb = emb; ctxs[t].bpe = bpe;
            ctxs[t].X = X; ctxs[t].n_rows = n_rows; ctxs[t].emb_dim = emb_dim;
            ctxs[t].d_in = d_in; ctxs[t].tid = t; ctxs[t].n_thr = threads;
            ths[t] = sil_thread_create(sil_gate_encode_worker, &ctxs[t]);
        }
        for (int t = 0; t < threads; t++) sil_thread_join(ths[t]);
    } else
#endif
    {
        SilGateEncCtx c0 = { rows, emb, bpe, X, n_rows, emb_dim, d_in, 0, 1 };
        sil_gate_encode_range(&c0);
    }
    bpe_free(bpe); sil_emb_free(emb);
    printf("[RAG-GATE] Encoded %d rows in %.2fs\n", n_rows, sil_now_sec() - t0);

    int* perm = (int*)malloc((size_t)n_rows * sizeof(int));
    for (int i = 0; i < n_rows; i++) perm[i] = i;
    uint32_t rng = seed ? seed : 42u;
    for (int i = n_rows - 1; i > 0; i--) {
        int j = (int)(sil_gate_rng(&rng) % (uint32_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    int n_val = (int)((float)n_rows * val_frac);
    if (n_val < 10) n_val = 10;
    int n_tr = n_rows - n_val;
    int* tr_idx = perm;
    int* va_idx = perm + n_tr;

    float pos_w[2] = { 1.0f, 1.0f };
    for (int k = 0; k < 2; k++) {
        int pos = 0, neg = 0;
        for (int ii = 0; ii < n_tr; ii++) {
            int y = (k == 0) ? rows[tr_idx[ii]].y0 : rows[tr_idx[ii]].y1;
            if (y == 1) pos++;
            else if (y == 0) neg++;
        }
        float w = (pos > 0 && neg > 0) ? ((float)neg / (float)pos) : 1.0f;
        if (w < 0.5f) w = 0.5f;
        if (w > 4.0f) w = 4.0f;
        pos_w[k] = w;
    }

    size_t d_last = (d_hid > 0) ? (size_t)d_hid : (size_t)d_in;
    size_t n_w1 = (size_t)d_hid * (size_t)d_in, n_b1 = (size_t)d_hid;
    size_t n_w2 = 2u * d_last, n_b2 = 2u;
    float *w1 = (float*)calloc(n_w1 ? n_w1 : 1u, sizeof(float)), *gw1 = (float*)calloc(n_w1 ? n_w1 : 1u, sizeof(float));
    float *mw1 = (float*)calloc(n_w1 ? n_w1 : 1u, sizeof(float)), *vw1 = (float*)calloc(n_w1 ? n_w1 : 1u, sizeof(float));
    float *bw1 = (float*)calloc(n_w1 ? n_w1 : 1u, sizeof(float));
    float *b1 = (float*)calloc(n_b1 ? n_b1 : 1u, sizeof(float)), *gb1 = (float*)calloc(n_b1 ? n_b1 : 1u, sizeof(float));
    float *mb1 = (float*)calloc(n_b1 ? n_b1 : 1u, sizeof(float)), *vb1 = (float*)calloc(n_b1 ? n_b1 : 1u, sizeof(float));
    float *bb1 = (float*)calloc(n_b1 ? n_b1 : 1u, sizeof(float));
    float *w2 = (float*)calloc(n_w2, sizeof(float)), *gw2 = (float*)calloc(n_w2, sizeof(float));
    float *mw2 = (float*)calloc(n_w2, sizeof(float)), *vw2 = (float*)calloc(n_w2, sizeof(float));
    float *bw2 = (float*)calloc(n_w2, sizeof(float));
    float *b2 = (float*)calloc(n_b2, sizeof(float)), *gb2 = (float*)calloc(n_b2, sizeof(float));
    float *mb2 = (float*)calloc(n_b2, sizeof(float)), *vb2 = (float*)calloc(n_b2, sizeof(float));
    float *bb2 = (float*)calloc(n_b2, sizeof(float));
    float *vp0 = (float*)malloc((size_t)n_val * sizeof(float));
    float *vp1 = (float*)malloc((size_t)n_val * sizeof(float));

    float s1 = sqrtf(2.0f / (float)d_in), s2 = sqrtf(1.0f / (float)d_last);
    for (size_t i = 0u; i < n_w1; i++) w1[i] = (sil_gate_rng_unif(&rng) * 2.0f - 1.0f) * s1;
    for (size_t i = 0u; i < n_w2; i++) w2[i] = (sil_gate_rng_unif(&rng) * 2.0f - 1.0f) * s2;

    float best_vl = 1e30f;
    int best_ep = 0, step = 0;
    float inv_keep = (dropout > 0.0f) ? (1.0f / (1.0f - dropout)) : 1.0f;
    float h_pre[SIL_GATE_MAX_HID], h_act[SIL_GATE_MAX_HID], h_drop[SIL_GATE_MAX_HID], dh[SIL_GATE_MAX_HID];
    int total_steps = ((n_tr + batch - 1) / batch) * epochs;
    if (total_steps < 1) total_steps = 1;

    for (int ep = 1; ep <= epochs; ep++) {
        for (int i = n_tr - 1; i > 0; i--) {
            int j = (int)(sil_gate_rng(&rng) % (uint32_t)(i + 1));
            int tmp = tr_idx[i]; tr_idx[i] = tr_idx[j]; tr_idx[j] = tmp;
        }
        for (int b0 = 0; b0 < n_tr; b0 += batch) {
            int b1_end = (b0 + batch < n_tr) ? (b0 + batch) : n_tr;
            float inv_b = 1.0f / (float)(b1_end - b0);
            for (int ii = b0; ii < b1_end; ii++) {
                int r = tr_idx[ii];
                const float* xr = X + (size_t)r * (size_t)d_in;
                float p[2];
                sil_gate_forward_sample(xr, d_in, d_hid, w1, b1, w2, b2, h_pre, h_act, p);
                if (d_hid > 0) {
                    for (int j = 0; j < d_hid; j++) {
                        float keep = (dropout <= 0.0f || sil_gate_rng_unif(&rng) >= dropout) ? inv_keep : 0.0f;
                        h_drop[j] = keep;
                        h_act[j] *= keep;
                    }
                    for (int k = 0; k < 2; k++) {
                        float z = b2[k];
                        const float* wr = w2 + (size_t)k * (size_t)d_hid;
                        for (int j = 0; j < d_hid; j++) z += wr[j] * h_act[j];
                        p[k] = sil_rag_gate_sigmoid(z);
                    }
                }
                int ys[2] = { rows[r].y0, rows[r].y1 };
                float dz[2] = { 0.0f, 0.0f };
                for (int k = 0; k < 2; k++) {
                    if (ys[k] < 0) continue;
                    float wt = (ys[k] == 1) ? pos_w[k] : 1.0f;
                    dz[k] = (p[k] - (float)ys[k]) * wt * inv_b;
                }
                if (d_hid > 0) {
                    for (int j = 0; j < d_hid; j++) dh[j] = 0.0f;
                    for (int k = 0; k < 2; k++) {
                        if (dz[k] == 0.0f) continue;
                        gb2[k] += dz[k];
                        float* gr = gw2 + (size_t)k * (size_t)d_hid;
                        const float* wr = w2 + (size_t)k * (size_t)d_hid;
                        for (int j = 0; j < d_hid; j++) { gr[j] += dz[k] * h_act[j]; dh[j] += dz[k] * wr[j]; }
                    }
                    for (int j = 0; j < d_hid; j++) {
                        if (h_drop[j] == 0.0f) continue;
                        float sig = sil_rag_gate_sigmoid(h_pre[j]);
                        float dsilu = sig * (1.0f + h_pre[j] * (1.0f - sig));
                        float gpre = dh[j] * h_drop[j] * dsilu;
                        gb1[j] += gpre;
                        float* gr = gw1 + (size_t)j * (size_t)d_in;
                        for (int i = 0; i < d_in; i++) gr[i] += gpre * xr[i];
                    }
                } else {
                    for (int k = 0; k < 2; k++) {
                        if (dz[k] == 0.0f) continue;
                        gb2[k] += dz[k];
                        float* gr = gw2 + (size_t)k * (size_t)d_in;
                        for (int i = 0; i < d_in; i++) gr[i] += dz[k] * xr[i];
                    }
                }
            }
            step++;
            float cos_f = 0.5f * (1.0f + cosf(3.14159265f * (float)step / (float)total_steps));
            float cur_lr = lr * (0.05f + 0.95f * cos_f);
            float bc1 = 1.0f - powf(0.9f, (float)step), bc2 = 1.0f - powf(0.999f, (float)step);
            if (d_hid > 0) {
                sil_gate_adamw(w1, gw1, mw1, vw1, n_w1, cur_lr, wd, 0.9f, 0.999f, bc1, bc2);
                sil_gate_adamw(b1, gb1, mb1, vb1, n_b1, cur_lr, 0.0f, 0.9f, 0.999f, bc1, bc2);
            }
            sil_gate_adamw(w2, gw2, mw2, vw2, n_w2, cur_lr, wd, 0.9f, 0.999f, bc1, bc2);
            sil_gate_adamw(b2, gb2, mb2, vb2, n_b2, cur_lr, 0.0f, 0.9f, 0.999f, bc1, bc2);
        }
        float vl = sil_gate_eval_val(X, rows, va_idx, n_val, d_in, d_hid, w1, b1, w2, b2, NULL, NULL);
        if (vl < best_vl) {
            best_vl = vl; best_ep = ep;
            if (d_hid > 0) { memcpy(bw1, w1, n_w1 * sizeof(float)); memcpy(bb1, b1, n_b1 * sizeof(float)); }
            memcpy(bw2, w2, n_w2 * sizeof(float)); memcpy(bb2, b2, n_b2 * sizeof(float));
        }
        if (ep == 1 || (ep % 10) == 0 || ep == epochs) {
            printf("  [RAG-GATE] ep=%02d/%02d | val_bce=%.4f | best=%.4f (ep=%d)\n", ep, epochs, vl, best_vl, best_ep);
        }
    }

    (void)sil_gate_eval_val(X, rows, va_idx, n_val, d_in, d_hid, bw1, bb1, bw2, bb2, vp0, vp1);
    float acc0 = 0, pre0 = 0, rec0 = 0, f10 = 0, acc1 = 0, pre1 = 0, rec1 = 0, f11 = 0;
    float th0 = sil_gate_calibrate_head(rows, va_idx, n_val, vp0, 0, 1.2f, &acc0, &pre0, &rec0, &f10);
    float th1 = sil_gate_calibrate_head(rows, va_idx, n_val, vp1, 1, 1.0f, &acc1, &pre1, &rec1, &f11);
    printf("[RAG-GATE] VAL HEAD0 (needs_rag):     thresh=%.2f | acc=%.3f prec=%.3f rec=%.3f f1=%.3f false_skip=%.3f\n",
           th0, acc0, pre0, rec0, f10, 1.0f - rec0);
    printf("[RAG-GATE] VAL HEAD1 (needs_context): thresh=%.2f | acc=%.3f prec=%.3f rec=%.3f f1=%.3f\n",
           th1, acc1, pre1, rec1, f11);

    SilRagGate* g = (SilRagGate*)calloc(1, sizeof(SilRagGate));
    g->hdr.magic = SIL_GATE_MAGIC; g->hdr.version = SIL_GATE_VERSION;
    g->hdr.emb_dim = (uint32_t)emb_dim; g->hdr.n_extra = SIL_GATE_EXTRA_DIM;
    g->hdr.d_in = (uint32_t)d_in; g->hdr.d_hid = (uint32_t)d_hid; g->hdr.n_heads = 2u;
    g->hdr.thresh[0] = th0; g->hdr.thresh[1] = th1;
    g->w1 = (d_hid > 0) ? bw1 : NULL; g->b1 = (d_hid > 0) ? bb1 : NULL;
    g->w2 = bw2; g->b2 = bb2;
    int rc = sil_rag_gate_save(g, out_path);
    printf("[RAG-GATE] %s %s (train=%d, val=%d, d_in=%d, d_hid=%d, pos_w=(%.2f,%.2f))\n",
           rc == 0 ? "Saved" : "FAILED saving", out_path, n_tr, n_val, d_in, d_hid, pos_w[0], pos_w[1]);
    g->w1 = NULL; g->b1 = NULL; g->w2 = NULL; g->b2 = NULL;
    sil_rag_gate_free(g);
    free(w1); free(gw1); free(mw1); free(vw1); free(bw1);
    free(b1); free(gb1); free(mb1); free(vb1); free(bb1);
    free(w2); free(gw2); free(mw2); free(vw2); free(bw2);
    free(b2); free(gb2); free(mb2); free(vb2); free(bb2);
    free(vp0); free(vp1); free(perm); free(X);
    for (int i = 0; i < n_rows; i++) free(rows[i].text);
    free(rows);
    return rc == 0 ? 0 : 1;
}

#endif
