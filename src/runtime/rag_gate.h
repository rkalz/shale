#ifndef SIL_RAG_GATE_H
#define SIL_RAG_GATE_H

/* Header-only pure ISO C99 inference & serialization for Shale's learned
 * 2-head RAG retrieval router (.silgate v1) over .silemb embeddings.
 *
 * Head 0: P(needs_rag)     - factual/knowledge/idiom query vs. banter/identity/creative/memory
 * Head 1: P(needs_context) - elliptical/anaphoric follow-up vs. standalone query
 *
 * Zero hardcoded phrase lists; zero external dependencies; zero extra link units. */

#include "core/platform.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIL_GATE_MAGIC     0x474C4953u /* "SILG" */
#define SIL_GATE_VERSION   1u
#define SIL_GATE_EXTRA_DIM 2u
#define SIL_GATE_MAX_IN    2048u
#define SIL_GATE_MAX_HID   256u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t emb_dim;
    uint32_t n_extra;
    uint32_t d_in;
    uint32_t d_hid;
    uint32_t n_heads;
    uint32_t flags;
    float    thresh[2];
    uint32_t reserved[6];
} SilRagGateHeader; /* 64 bytes */

typedef struct {
    SilRagGateHeader hdr;
    float*           w1; /* [d_hid, d_in] (NULL if d_hid == 0) */
    float*           b1; /* [d_hid]       (NULL if d_hid == 0) */
    float*           w2; /* [n_heads, (d_hid > 0 ? d_hid : d_in)] */
    float*           b2; /* [n_heads] */
} SilRagGate;

static inline void sil_rag_gate_free(SilRagGate* g) {
    if (!g) return;
    free(g->w1);
    free(g->b1);
    free(g->w2);
    free(g->b2);
    free(g);
}

static inline float sil_rag_gate_sigmoid(float z) {
    if (z >= 0.0f) {
        float ez = expf(-z);
        return 1.0f / (1.0f + ez);
    }
    float ez = expf(z);
    return ez / (1.0f + ez);
}

static inline float sil_rag_gate_silu(float z) {
    return z * sil_rag_gate_sigmoid(z);
}

static inline int sil_rag_gate_save(const SilRagGate* g, const char* path) {
    if (!g || !path || !path[0] || sizeof(SilRagGateHeader) != 64u) return -1;
    const SilRagGateHeader* h = &g->hdr;
    if (h->magic != SIL_GATE_MAGIC || h->version != SIL_GATE_VERSION ||
        h->n_heads != 2u || h->d_in != h->emb_dim + h->n_extra ||
        h->d_in == 0u || h->d_in > SIL_GATE_MAX_IN || h->d_hid > SIL_GATE_MAX_HID) {
        return -1;
    }
    size_t plen = strlen(path);
    char* tmp = (char*)malloc(plen + 8u);
    if (!tmp) return -1;
    snprintf(tmp, plen + 8u, "%s.tmp", path);
    FILE* f = fopen(tmp, "wb");
    if (!f) { free(tmp); return -1; }
    int err = (fwrite(h, 1, sizeof(*h), f) != sizeof(*h));
    if (!err && h->d_hid > 0u) {
        size_t n_w1 = (size_t)h->d_hid * (size_t)h->d_in;
        err |= (fwrite(g->w1, sizeof(float), n_w1, f) != n_w1);
        err |= (fwrite(g->b1, sizeof(float), (size_t)h->d_hid, f) != (size_t)h->d_hid);
    }
    size_t d_last = (h->d_hid > 0u) ? (size_t)h->d_hid : (size_t)h->d_in;
    size_t n_w2 = (size_t)h->n_heads * d_last;
    if (!err) err |= (fwrite(g->w2, sizeof(float), n_w2, f) != n_w2);
    if (!err) err |= (fwrite(g->b2, sizeof(float), (size_t)h->n_heads, f) != (size_t)h->n_heads);
    if (fflush(f) != 0) err = 1;
    if (fclose(f) != 0) err = 1;
    if (err || sil_atomic_replace_file(tmp, path) != 0) {
        remove(tmp);
        free(tmp);
        return -1;
    }
    free(tmp);
    return 0;
}

static inline SilRagGate* sil_rag_gate_load(const char* path) {
    if (!path || !path[0] || sizeof(SilRagGateHeader) != 64u) return NULL;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    SilRagGateHeader h;
    if (fread(&h, 1, sizeof(h), f) != sizeof(h) ||
        h.magic != SIL_GATE_MAGIC || h.version != SIL_GATE_VERSION ||
        h.n_heads != 2u || h.d_in != h.emb_dim + h.n_extra ||
        h.d_in == 0u || h.d_in > SIL_GATE_MAX_IN || h.d_hid > SIL_GATE_MAX_HID) {
        fclose(f);
        return NULL;
    }
    SilRagGate* g = (SilRagGate*)calloc(1, sizeof(SilRagGate));
    if (!g) { fclose(f); return NULL; }
    g->hdr = h;
    int err = 0;
    if (h.d_hid > 0u) {
        size_t n_w1 = (size_t)h.d_hid * (size_t)h.d_in;
        g->w1 = (float*)malloc(n_w1 * sizeof(float));
        g->b1 = (float*)malloc((size_t)h.d_hid * sizeof(float));
        if (!g->w1 || !g->b1) err = 1;
        if (!err) err |= (fread(g->w1, sizeof(float), n_w1, f) != n_w1);
        if (!err) err |= (fread(g->b1, sizeof(float), (size_t)h.d_hid, f) != (size_t)h.d_hid);
    }
    size_t d_last = (h.d_hid > 0u) ? (size_t)h.d_hid : (size_t)h.d_in;
    size_t n_w2 = (size_t)h.n_heads * d_last;
    g->w2 = (float*)malloc(n_w2 * sizeof(float));
    g->b2 = (float*)malloc((size_t)h.n_heads * sizeof(float));
    if (!g->w2 || !g->b2) err = 1;
    if (!err) err |= (fread(g->w2, sizeof(float), n_w2, f) != n_w2);
    if (!err) err |= (fread(g->b2, sizeof(float), (size_t)h.n_heads, f) != (size_t)h.n_heads);
    fclose(f);
    if (err) { sil_rag_gate_free(g); return NULL; }
    return g;
}

static inline SilRagGate* sil_rag_gate_try_path(const char* path) {
    if (!path || !path[0]) return NULL;
    FILE* probe = fopen(path, "rb");
    if (!probe) return NULL;
    fclose(probe);
    return sil_rag_gate_load(path);
}

static inline SilRagGate* sil_rag_gate_load_for_embedder(const char* explicit_path,
                                                         const char* emb_path) {
    if (explicit_path && explicit_path[0]) {
        if (strcmp(explicit_path, "none") == 0) return NULL;
        return sil_rag_gate_load(explicit_path);
    }
#if !defined(SIL_XBOX_UWP) && (!defined(WINAPI_FAMILY) || WINAPI_FAMILY == WINAPI_FAMILY_DESKTOP_APP)
    const char* env = getenv("SIL_RAG_GATE");
    if (env && env[0]) {
        if (strcmp(env, "none") == 0) return NULL;
        return sil_rag_gate_load(env);
    }
#endif
    if (!emb_path || !emb_path[0]) return NULL;
    size_t elen = strlen(emb_path);
    if (elen + 32u >= 1024u) return NULL;
    char cand[1024];
    static const char* const SUFS[] = { "_q8.silemb", ".silemb" };
    for (size_t s = 0; s < 2u; s++) {
        size_t sl = strlen(SUFS[s]);
        if (elen > sl && strcmp(emb_path + elen - sl, SUFS[s]) == 0) {
            size_t stem = elen - sl;
            memcpy(cand, emb_path, stem);
            strcpy(cand + stem, ".silgate");
            SilRagGate* g = sil_rag_gate_try_path(cand);
            if (g) return g;
        }
    }
    const char* s1 = strrchr(emb_path, '/');
    const char* s2 = strrchr(emb_path, '\\');
    const char* sep = (s1 && s2) ? ((s1 > s2) ? s1 : s2) : (s1 ? s1 : s2);
    if (sep) {
        size_t dlen = (size_t)(sep - emb_path) + 1u;
        memcpy(cand, emb_path, dlen);
        strcpy(cand + dlen, "shale_rag_gate.silgate");
        return sil_rag_gate_try_path(cand);
    }
    return sil_rag_gate_try_path("shale_rag_gate.silgate");
}

/* Pure case- and punctuation-invariant structural features (zero words/phrases):
 *   extra[0] = log1p(n_words) / 4.0
 *   extra[1] = 1.0 if any ASCII digit appears */
static inline void sil_rag_gate_extract_extra(const char* q, float extra[SIL_GATE_EXTRA_DIM]) {
    extra[0] = 0.0f;
    extra[1] = 0.0f;
    if (!q) return;
    int total_words = 0;
    int in_word = 0;
    int has_digit = 0;
    for (size_t i = 0u; q[i]; i++) {
        unsigned char c = (unsigned char)q[i];
        if (c >= '0' && c <= '9') has_digit = 1;
        int is_alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (is_alnum) {
            if (!in_word) { total_words++; in_word = 1; }
        } else {
            in_word = 0;
        }
    }
    extra[0] = log1pf((float)total_words) / 4.0f;
    extra[1] = has_digit ? 1.0f : 0.0f;
}

static inline void sil_rag_gate_predict(const SilRagGate* g, const float* emb_vec,
                                        int emb_dim, const char* q, float out_probs[2]) {
    out_probs[0] = 1.0f;
    out_probs[1] = 0.0f;
    if (!g) return;
    const SilRagGateHeader* h = &g->hdr;
    float x[SIL_GATE_MAX_IN];
    uint32_t e_n = h->emb_dim;
    for (uint32_t i = 0u; i < e_n; i++) {
        x[i] = (emb_vec && (int)i < emb_dim) ? emb_vec[i] : 0.0f;
    }
    if (h->n_extra > 0u) {
        float ex[SIL_GATE_EXTRA_DIM];
        sil_rag_gate_extract_extra(q, ex);
        for (uint32_t i = 0u; i < h->n_extra; i++) {
            x[e_n + i] = (i < SIL_GATE_EXTRA_DIM) ? ex[i] : 0.0f;
        }
    }
    uint32_t d_in = h->d_in;
    uint32_t d_hid = h->d_hid;
    if (d_hid > 0u) {
        float hid[SIL_GATE_MAX_HID];
        for (uint32_t j = 0u; j < d_hid; j++) {
            const float* wrow = g->w1 + (size_t)j * (size_t)d_in;
            float z = g->b1[j];
            for (uint32_t i = 0u; i < d_in; i++) z += wrow[i] * x[i];
            hid[j] = sil_rag_gate_silu(z);
        }
        for (uint32_t k = 0u; k < 2u; k++) {
            const float* wrow = g->w2 + (size_t)k * (size_t)d_hid;
            float z = g->b2[k];
            for (uint32_t j = 0u; j < d_hid; j++) z += wrow[j] * hid[j];
            out_probs[k] = sil_rag_gate_sigmoid(z);
        }
    } else {
        for (uint32_t k = 0u; k < 2u; k++) {
            const float* wrow = g->w2 + (size_t)k * (size_t)d_in;
            float z = g->b2[k];
            for (uint32_t i = 0u; i < d_in; i++) z += wrow[i] * x[i];
            out_probs[k] = sil_rag_gate_sigmoid(z);
        }
    }
}

static inline int sil_rag_gate_self_test(void) {
    const char* path = "shale_rag_gate_selftest.silgate";
    SilRagGate* g = (SilRagGate*)calloc(1, sizeof(SilRagGate));
    if (!g) return 1;
    g->hdr.magic = SIL_GATE_MAGIC;
    g->hdr.version = SIL_GATE_VERSION;
    g->hdr.emb_dim = 16u;
    g->hdr.n_extra = SIL_GATE_EXTRA_DIM;
    g->hdr.d_in = 16u + SIL_GATE_EXTRA_DIM;
    g->hdr.d_hid = 8u;
    g->hdr.n_heads = 2u;
    g->hdr.thresh[0] = 0.42f;
    g->hdr.thresh[1] = 0.56f;
    g->w1 = (float*)calloc(8u * (16u + SIL_GATE_EXTRA_DIM), sizeof(float));
    g->b1 = (float*)calloc(8u, sizeof(float));
    g->w2 = (float*)calloc(2u * 8u, sizeof(float));
    g->b2 = (float*)calloc(2u, sizeof(float));
    if (!g->w1 || !g->b1 || !g->w2 || !g->b2) { sil_rag_gate_free(g); return 1; }
    for (size_t i = 0u; i < 8u * (16u + SIL_GATE_EXTRA_DIM); i++) g->w1[i] = 0.05f * (float)((int)(i % 7u) - 3);
    for (size_t i = 0u; i < 8u; i++) g->b1[i] = 0.02f * (float)i;
    for (size_t i = 0u; i < 16u; i++) g->w2[i] = 0.1f * (float)((int)(i % 5u) - 2);
    g->b2[0] = 0.25f; g->b2[1] = -0.35f;
    float emb[16];
    for (int i = 0; i < 16; i++) emb[i] = 0.1f * (float)(i - 8);
    float p0[2] = {0}, p1[2] = {0};
    sil_rag_gate_predict(g, emb, 16, "When did Apollo 8 launch?", p0);
    SilRagGate* g2 = NULL;
    int ok = (sil_rag_gate_save(g, path) == 0 && (g2 = sil_rag_gate_load(path)) != NULL);
    if (ok) {
        sil_rag_gate_predict(g2, emb, 16, "When did Apollo 8 launch?", p1);
        ok = (p0[0] == p1[0] && p0[1] == p1[1] &&
              p0[0] > 0.0f && p0[0] < 1.0f && p0[1] > 0.0f && p0[1] < 1.0f &&
              g2->hdr.thresh[0] == 0.42f && g2->hdr.thresh[1] == 0.56f);
    }
    sil_rag_gate_free(g);
    sil_rag_gate_free(g2);
    remove(path);
    printf("  [%s] .silgate save/load bit-exact & forward range | p=(%.4f,%.4f)\n",
           ok ? "PASS" : "FAIL", p0[0], p0[1]);
    return ok ? 0 : 1;
}

#endif
