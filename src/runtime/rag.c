#include "runtime/rag.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t doc_id;
    int32_t next;
    uint16_t tf;
} RagPosting;

typedef struct {
    uint64_t hash;
    uint32_t key_off;
    uint16_t key_len;
    int32_t  head_post;
    int32_t  last_doc;
    uint32_t df;
    float    idf;
} RagTerm;

struct SilRagIndex {
    char*       arena;
    size_t      arena_len;
    const char** docs;
    size_t*     doc_bytes;
    int32_t*    doc_dl;
    int32_t     n_docs;
    float       avgdl;

    RagTerm*    terms;
    int32_t*    htab;
    int32_t     htab_cap;
    int32_t     n_terms;
    int32_t     terms_cap;

    char*       key_pool;
    size_t      key_pool_len;
    size_t      key_pool_cap;

    RagPosting* posts;
    int32_t     n_posts;
    int32_t     posts_cap;
};

static uint64_t rag_fnv1a(const char* s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int rag_is_stopword(const char* s, size_t len) {
    static const char* const SW[] = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "what", "which", "who", "when", "where",
        "why", "how", "can", "into", "more", "also", "been", "they", "their", "about",
        "its", "you", "your", "does", "did", "will", "would", "could", "should", "than",
        "explain", "describe", "simple", "terms", "works", "work", "give", "tips",
        "write", "short", "paragraph", "difference", "between", "important", "tell",
        "define", "list", "example", "examples", "make", "makes", "help", "helps",
        "good", "best", "way", "ways", "using", "used", "people", "things", "called",
        "sentence", "sentences", "plain", "language", "words", "three", "two", "one",
        "briefly", "summary", "summarize", "meaning", "mean", "means"
    };
    if (len < 2) return 1;
    if (len > 10) return 0;
    for (size_t i = 0; i < sizeof(SW) / sizeof(SW[0]); i++) {
        if (strlen(SW[i]) == len && memcmp(s, SW[i], len) == 0) return 1;
    }
    return 0;
}

static int rag_rehash(SilRagIndex* idx, int32_t new_cap) {
    int32_t* nh = (int32_t*)malloc((size_t)new_cap * sizeof(int32_t));
    if (!nh) return -1;
    for (int32_t i = 0; i < new_cap; i++) nh[i] = -1;
    int32_t mask = new_cap - 1;
    for (int32_t t = 0; t < idx->n_terms; t++) {
        uint32_t slot = (uint32_t)(idx->terms[t].hash & (uint64_t)mask);
        while (nh[slot] >= 0) slot = (slot + 1u) & (uint32_t)mask;
        nh[slot] = t;
    }
    free(idx->htab);
    idx->htab = nh;
    idx->htab_cap = new_cap;
    return 0;
}

static int32_t rag_find_term(const SilRagIndex* idx, const char* tok, size_t len, uint64_t h) {
    if (!idx->htab || idx->htab_cap <= 0) return -1;
    uint32_t mask = (uint32_t)(idx->htab_cap - 1);
    uint32_t slot = (uint32_t)(h & (uint64_t)mask);
    while (idx->htab[slot] >= 0) {
        int32_t ti = idx->htab[slot];
        const RagTerm* rt = &idx->terms[ti];
        if (rt->hash == h && rt->key_len == (uint16_t)len &&
            memcmp(idx->key_pool + rt->key_off, tok, len) == 0) {
            return ti;
        }
        slot = (slot + 1u) & mask;
    }
    return -1;
}

static int32_t rag_intern_term(SilRagIndex* idx, const char* tok, size_t len) {
    uint64_t h = rag_fnv1a(tok, len);
    int32_t found = rag_find_term(idx, tok, len, h);
    if (found >= 0) return found;

    if ((idx->n_terms + 1) * 10 >= idx->htab_cap * 6) {
        int32_t nc = (idx->htab_cap > 0) ? (idx->htab_cap * 2) : 1024;
        if (rag_rehash(idx, nc) != 0) return -1;
    }
    if (idx->n_terms >= idx->terms_cap) {
        int32_t nc = (idx->terms_cap > 0) ? (idx->terms_cap * 2) : 1024;
        RagTerm* nt = (RagTerm*)realloc(idx->terms, (size_t)nc * sizeof(RagTerm));
        if (!nt) return -1;
        idx->terms = nt;
        idx->terms_cap = nc;
    }
    if (idx->key_pool_len + len + 1u > idx->key_pool_cap) {
        size_t nc = (idx->key_pool_cap > 0) ? (idx->key_pool_cap * 2u) : 16384u;
        while (nc < idx->key_pool_len + len + 1u) nc *= 2u;
        char* np = (char*)realloc(idx->key_pool, nc);
        if (!np) return -1;
        idx->key_pool = np;
        idx->key_pool_cap = nc;
    }

    int32_t ti = idx->n_terms++;
    RagTerm* rt = &idx->terms[ti];
    rt->hash = h;
    rt->key_off = (uint32_t)idx->key_pool_len;
    rt->key_len = (uint16_t)len;
    rt->head_post = -1;
    rt->last_doc = -1;
    rt->df = 0;
    rt->idf = 0.0f;
    memcpy(idx->key_pool + idx->key_pool_len, tok, len);
    idx->key_pool[idx->key_pool_len + len] = '\0';
    idx->key_pool_len += len + 1u;

    uint32_t mask = (uint32_t)(idx->htab_cap - 1);
    uint32_t slot = (uint32_t)(h & (uint64_t)mask);
    while (idx->htab[slot] >= 0) slot = (slot + 1u) & mask;
    idx->htab[slot] = ti;
    return ti;
}

static int rag_add_posting(SilRagIndex* idx, int32_t ti, int32_t doc_id) {
    RagTerm* rt = &idx->terms[ti];
    if (rt->last_doc == doc_id && rt->head_post >= 0) {
        if (idx->posts[rt->head_post].tf < 65535u) idx->posts[rt->head_post].tf++;
        return 0;
    }
    if (idx->n_posts >= idx->posts_cap) {
        int32_t nc = (idx->posts_cap > 0) ? (idx->posts_cap * 2) : 4096;
        RagPosting* np = (RagPosting*)realloc(idx->posts, (size_t)nc * sizeof(RagPosting));
        if (!np) return -1;
        idx->posts = np;
        idx->posts_cap = nc;
    }
    int32_t pi = idx->n_posts++;
    idx->posts[pi].doc_id = doc_id;
    idx->posts[pi].tf = 1u;
    idx->posts[pi].next = rt->head_post;
    rt->head_post = pi;
    rt->last_doc = doc_id;
    rt->df++;
    return 0;
}

typedef void (*RagTokCb)(const char* tok, size_t len, void* user);

static void rag_tokenize(const char* text, size_t len, RagTokCb cb, void* user) {
    char tok[48];
    size_t tlen = 0;
    for (size_t i = 0; i <= len; i++) {
        unsigned char c = (i < len) ? (unsigned char)text[i] : 0u;
        int is_alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (is_alnum) {
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
            if (tlen + 1u < sizeof(tok)) tok[tlen++] = (char)c;
        } else if (tlen > 0) {
            tok[tlen] = '\0';
            if (!rag_is_stopword(tok, tlen)) cb(tok, tlen, user);
            tlen = 0;
        }
    }
}

typedef struct {
    SilRagIndex* idx;
    int32_t      doc_id;
    int32_t      dl;
} RagIndexCbCtx;

static void rag_index_tok_cb(const char* tok, size_t len, void* user) {
    RagIndexCbCtx* c = (RagIndexCbCtx*)user;
    int32_t ti = rag_intern_term(c->idx, tok, len);
    if (ti >= 0) rag_add_posting(c->idx, ti, c->doc_id);
    c->dl++;
}

SilRagIndex* sil_rag_load_buffer(const char* buf, size_t len) {
    if (!buf || len == 0) return NULL;
    SilRagIndex* idx = (SilRagIndex*)calloc(1, sizeof(SilRagIndex));
    if (!idx) return NULL;
    idx->arena = (char*)malloc(len + 2u);
    if (!idx->arena) { free(idx); return NULL; }

    size_t clen = 0;
    const char* eot = "<|endoftext|>";
    const size_t eot_len = 13u;
    for (size_t i = 0; i < len; i++) {
        if (buf[i] == '\r') continue;
        if (buf[i] == '<' && i + eot_len <= len && memcmp(buf + i, eot, eot_len) == 0) {
            /* Replace <|endoftext|> marker with \n\n document delimiter */
            if (clen + 2u > len + 1u) break;
            if (clen == 0 || idx->arena[clen - 1] != '\n') idx->arena[clen++] = '\n';
            idx->arena[clen++] = '\n';
            i += eot_len - 1u;
            continue;
        }
        idx->arena[clen++] = buf[i];
    }
    idx->arena[clen] = '\0';
    idx->arena_len = clen;
    if (rag_rehash(idx, 1024) != 0) { sil_rag_free(idx); return NULL; }

    /* Legacy fallback: if buffer has >= 256 bytes and contains zero "\n\n" breaks,
     * split passages on single '\n' (fixes legacy wiki packs written one passage per line). */
    int use_single_nl = (clen >= 256u && strstr(idx->arena, "\n\n") == NULL) ? 1 : 0;

    int32_t doc_cap = 128;
    idx->docs = (const char**)malloc((size_t)doc_cap * sizeof(const char*));
    idx->doc_bytes = (size_t*)malloc((size_t)doc_cap * sizeof(size_t));
    idx->doc_dl = (int32_t*)malloc((size_t)doc_cap * sizeof(int32_t));
    if (!idx->docs || !idx->doc_bytes || !idx->doc_dl) { sil_rag_free(idx); return NULL; }

    double total_dl = 0.0;
    char* cur = idx->arena;
    while (*cur) {
        while (*cur == '\n' || *cur == ' ' || *cur == '\t') cur++;
        if (!*cur) break;
        char* end = use_single_nl ? strchr(cur, '\n') : strstr(cur, "\n\n");
        size_t step = 0u;
        if (end) {
            *end = '\0';
            step = use_single_nl ? 1u : 2u;
        } else {
            end = cur + strlen(cur);
        }

        size_t dlen = strlen(cur);
        while (dlen > 0 && (cur[dlen - 1] == '\n' || cur[dlen - 1] == ' ' || cur[dlen - 1] == '\t')) {
            cur[--dlen] = '\0';
        }
        if (dlen >= 16u) {
            if (idx->n_docs >= doc_cap) {
                doc_cap *= 2;
                idx->docs = (const char**)realloc((void*)idx->docs, (size_t)doc_cap * sizeof(const char*));
                idx->doc_bytes = (size_t*)realloc(idx->doc_bytes, (size_t)doc_cap * sizeof(size_t));
                idx->doc_dl = (int32_t*)realloc(idx->doc_dl, (size_t)doc_cap * sizeof(int32_t));
            }
            int32_t did = idx->n_docs++;
            idx->docs[did] = cur;
            idx->doc_bytes[did] = dlen;
            RagIndexCbCtx ctx = { idx, did, 0 };
            rag_tokenize(cur, dlen, rag_index_tok_cb, &ctx);
            idx->doc_dl[did] = (ctx.dl > 0) ? ctx.dl : 1;
            total_dl += (double)idx->doc_dl[did];
        }
        cur = (step > 0u && (size_t)(end - idx->arena) + step <= clen) ? (end + step) : end;
    }

    if (idx->n_docs <= 0) { sil_rag_free(idx); return NULL; }
    idx->avgdl = (float)(total_dl / (double)idx->n_docs);
    if (idx->avgdl < 1.0f) idx->avgdl = 1.0f;
    for (int32_t t = 0; t < idx->n_terms; t++) {
        double n = (double)idx->n_docs;
        double df = (double)idx->terms[t].df;
        idx->terms[t].idf = (float)log(1.0 + (n - df + 0.5) / (df + 0.5));
    }
    return idx;
}

static int rag_append_file(const char* path, char** buf_io, size_t* len_io, size_t* cap_io, int add_sep) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    size_t start_len = *len_io;
    if (add_sep && start_len > 0) {
        if (*len_io + 3u > *cap_io) {
            size_t nc = (*cap_io > 0) ? (*cap_io * 2u) : 65536u;
            while (nc < *len_io + 3u) nc *= 2u;
            char* nb = (char*)realloc(*buf_io, nc);
            if (!nb) { fclose(f); return -1; }
            *buf_io = nb;
            *cap_io = nc;
        }
        (*buf_io)[(*len_io)++] = '\n';
        (*buf_io)[(*len_io)++] = '\n';
    }
    char chunk[65536];
    size_t nr;
    size_t file_bytes = 0;
    while ((nr = fread(chunk, 1, sizeof(chunk), f)) > 0) {
        if (*len_io + nr + 1u > *cap_io) {
            size_t nc = (*cap_io > 0) ? (*cap_io * 2u) : 131072u;
            while (nc < *len_io + nr + 1u) nc *= 2u;
            char* nb = (char*)realloc(*buf_io, nc);
            if (!nb) { fclose(f); return -1; }
            *buf_io = nb;
            *cap_io = nc;
        }
        memcpy(*buf_io + *len_io, chunk, nr);
        *len_io += nr;
        file_bytes += nr;
    }
    fclose(f);
    if (file_bytes == 0) {
        *len_io = start_len;
        return -1;
    }
    /* Normalize legacy single-\n-only packs before concatenating with \n\n-separated packs */
    if (add_sep && file_bytes >= 256u) {
        size_t seg_off = (start_len > 0) ? (start_len + 2u) : 0u;
        char* seg = *buf_io + seg_off;
        size_t seg_len = *len_io - seg_off;
        int has_dbl = 0;
        for (size_t i = 0; i + 1u < seg_len; i++) {
            if (seg[i] == '\n' && seg[i + 1u] == '\n') { has_dbl = 1; break; }
            if (seg[i] == '\n' && i + 2u < seg_len && seg[i + 1u] == '\r' && seg[i + 2u] == '\n') { has_dbl = 1; break; }
        }
        if (!has_dbl) {
            size_t nl_cnt = 0;
            for (size_t i = 0; i < seg_len; i++) if (seg[i] == '\n') nl_cnt++;
            if (nl_cnt > 0) {
                size_t new_seg_len = seg_len + nl_cnt;
                if (seg_off + new_seg_len + 1u > *cap_io) {
                    size_t nc = *cap_io;
                    while (nc < seg_off + new_seg_len + 1u) nc *= 2u;
                    char* nb = (char*)realloc(*buf_io, nc);
                    if (!nb) return -1;
                    *buf_io = nb;
                    *cap_io = nc;
                }
                char* sptr = *buf_io + seg_off;
                size_t wi = new_seg_len;
                for (size_t ri = seg_len; ri > 0; ri--) {
                    char c = sptr[ri - 1u];
                    sptr[--wi] = c;
                    if (c == '\n') sptr[--wi] = '\n';
                }
                *len_io = seg_off + new_seg_len;
            }
        }
    }
    (*buf_io)[*len_io] = '\0';
    return 0;
}

SilRagIndex* sil_rag_load(const char* path) {
    if (!path || !path[0]) return NULL;
    const char* comma = strchr(path, ',');
    if (comma == NULL) {
        char* buf = NULL;
        size_t blen = 0, bcap = 0;
        if (rag_append_file(path, &buf, &blen, &bcap, 0) != 0) {
            free(buf);
            return NULL;
        }
        SilRagIndex* idx = sil_rag_load_buffer(buf, blen);
        free(buf);
        return idx;
    }

    /* If literal filename containing a comma exists on disk, load it directly */
    FILE* probe = fopen(path, "rb");
    if (probe) {
        fclose(probe);
        char* buf = NULL;
        size_t blen = 0, bcap = 0;
        if (rag_append_file(path, &buf, &blen, &bcap, 0) != 0) {
            free(buf);
            return NULL;
        }
        SilRagIndex* idx = sil_rag_load_buffer(buf, blen);
        free(buf);
        return idx;
    }

    /* Multi-file comma-separated packs ("pack1.txt,pack2.txt,...") */
    char* buf = NULL;
    size_t blen = 0, bcap = 0;
    int n_files = 0;
    const char* p = path;
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        const char* end = strchr(p, ',');
        const char* seg_end = end ? end : (p + strlen(p));
        while (seg_end > p && (seg_end[-1] == ' ' || seg_end[-1] == '\t')) seg_end--;
        size_t plen = (size_t)(seg_end - p);
        if (plen > 0) {
            char* one = (char*)malloc(plen + 1u);
            if (!one) { free(buf); return NULL; }
            memcpy(one, p, plen);
            one[plen] = '\0';
            int rc = rag_append_file(one, &buf, &blen, &bcap, 1);
            free(one);
            if (rc != 0) { free(buf); return NULL; }
            n_files++;
        }
        if (!end) break;
        p = end + 1;
    }
    if (n_files == 0 || !buf || blen == 0) { free(buf); return NULL; }
    SilRagIndex* idx = sil_rag_load_buffer(buf, blen);
    free(buf);
    return idx;
}

void sil_rag_free(SilRagIndex* idx) {
    if (!idx) return;
    free(idx->posts);
    free(idx->key_pool);
    free(idx->htab);
    free(idx->terms);
    free((void*)idx->docs);
    free(idx->doc_bytes);
    free(idx->doc_dl);
    free(idx->arena);
    free(idx);
}

int sil_rag_doc_count(const SilRagIndex* idx) {
    return idx ? (int)idx->n_docs : 0;
}

typedef struct {
    const SilRagIndex* idx;
    int32_t term_ids[64];
    int     n_terms;
} RagQueryCbCtx;

static void rag_query_tok_cb(const char* tok, size_t len, void* user) {
    RagQueryCbCtx* qc = (RagQueryCbCtx*)user;
    if (qc->n_terms >= 64) return;
    uint64_t h = rag_fnv1a(tok, len);
    int32_t ti = rag_find_term(qc->idx, tok, len, h);
    if (ti < 0) return;
    for (int i = 0; i < qc->n_terms; i++) {
        if (qc->term_ids[i] == ti) return;
    }
    qc->term_ids[qc->n_terms++] = ti;
}

int sil_rag_query(const SilRagIndex* idx, const char* query, int top_k, char* out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    if (!idx || !query || idx->n_docs <= 0 || top_k <= 0) return 0;

    RagQueryCbCtx qc;
    qc.idx = idx;
    qc.n_terms = 0;
    rag_tokenize(query, strlen(query), rag_query_tok_cb, &qc);
    if (qc.n_terms == 0) return 0;

    float* scores = (float*)calloc((size_t)idx->n_docs, sizeof(float));
    if (!scores) return 0;

    const float k1 = 1.2f;
    const float b  = 0.75f;
    for (int qi = 0; qi < qc.n_terms; qi++) {
        const RagTerm* rt = &idx->terms[qc.term_ids[qi]];
        float idf = rt->idf;
        for (int32_t pi = rt->head_post; pi >= 0; pi = idx->posts[pi].next) {
            const RagPosting* p = &idx->posts[pi];
            float tf = (float)p->tf;
            float norm = (float)idx->doc_dl[p->doc_id] / idx->avgdl;
            float s = (idf * idf) * ((tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * norm)));
            scores[p->doc_id] += s;
        }
    }

    if (top_k > 8) top_k = 8;
    int32_t best_ids[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    float   best_sc[8]  = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    int written = 0;
    size_t pos = 0;

    for (int k = 0; k < top_k; k++) {
        int32_t bd = -1;
        float bs = 0.0f;
        for (int32_t d = 0; d < idx->n_docs; d++) {
            if (scores[d] > bs) {
                int used = 0;
                for (int prev = 0; prev < k; prev++) {
                    if (best_ids[prev] == d) { used = 1; break; }
                }
                if (!used) {
                    bs = scores[d];
                    bd = d;
                }
            }
        }
        if (bd < 0 || bs <= 0.0f) break;
        best_ids[k] = bd;
        best_sc[k] = bs;
        (void)best_sc;

        const char* doc = idx->docs[bd];
        size_t dlen = idx->doc_bytes[bd];
        if (k > 0 && pos + 2u < out_cap) out_buf[pos++] = '\n';
        size_t avail = (out_cap > pos + 1u) ? (out_cap - pos - 1u) : 0u;
        if (avail == 0u) break;
        size_t take = (dlen <= avail) ? dlen : avail;
        if (take < dlen) {
            size_t cut = take;
            while (cut > take / 2u && doc[cut] != ' ' && doc[cut] != '.') cut--;
            if (cut > take / 2u) take = cut;
        }
        memcpy(out_buf + pos, doc, take);
        pos += take;
        out_buf[pos] = '\0';
        written++;
    }

    free(scores);
    return written;
}
