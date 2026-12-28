#include "runtime/rag.h"
#include "core/platform.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIL_RAG_MAGIC        0x47524C53u /* "SLRG" */
#define SIL_RAG_VERSION_V1   1u
#define SIL_RAG_VERSION_V2   2u
#define SIL_RAG_FENCE_STRIDE 64u

/* ---------------- SILRAG v1 legacy on-disk structs (read-only compat) ---------------- */

typedef struct {
    int32_t  doc_id;
    int32_t  next;
    uint16_t tf;
    uint16_t pad;
} RagPosting; /* 12 bytes */

typedef struct {
    uint64_t hash;
    uint32_t key_off;
    uint16_t key_len;
    uint16_t pad;
    int32_t  head_post;
    int32_t  last_doc;
    uint32_t df;
    float    idf;
} RagTerm; /* 32 bytes */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t reserved0;
    int32_t  htab_cap;
    int32_t  n_docs;
    int32_t  n_terms;
    int32_t  n_posts;
    float    avgdl;
    uint64_t arena_len;
    uint64_t key_pool_len;
    uint64_t off_doc_off;
    uint64_t off_doc_len;
    uint64_t off_doc_dl;
    uint64_t off_terms;
    uint64_t off_htab;
    uint64_t off_key_pool;
    uint64_t off_posts;
    uint64_t off_arena;
    uint64_t total_bytes;
    uint64_t reserved1;
} SilRagHeader; /* 128 bytes */

/* ---------------- SILRAG v2 contiguous delta-varint structs ---------------- */

typedef struct {
    uint32_t key_off;
    uint16_t key_len;
    uint16_t pad;
    uint32_t df;
    float    idf;
    uint64_t post_off;
} RagTermV2; /* 24 bytes */

typedef struct {
    uint32_t key_off;
    uint16_t key_len;
    uint16_t pad;
} RagFenceV2; /* 8 bytes */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t fence_stride;
    uint32_t n_fences;
    int32_t  n_docs;
    int32_t  n_terms;
    float    avgdl;
    uint32_t reserved0;
    uint64_t post_bytes;
    uint64_t arena_len;
    uint64_t key_pool_len;
    uint64_t off_doc_off;
    uint64_t off_doc_len;
    uint64_t off_doc_dl;
    uint64_t off_terms;
    uint64_t off_fences;
    uint64_t off_key_pool;
    uint64_t off_posts;
    uint64_t off_arena;
    uint64_t total_bytes;
} SilRagHeaderV2; /* 128 bytes */

typedef enum {
    RAG_FMT_MEM = 0,     /* In-memory builder (v1 hash/posting lists) */
    RAG_FMT_V1_FLAT = 1, /* Loaded v1 mmap/slab */
    RAG_FMT_V2_FLAT = 2, /* Loaded v2 mmap/slab (sorted terms + delta-varint stream) */
    RAG_FMT_V2_STREAM = 3 /* Low-RAM no-mmap FILE* streaming v2 */
} RagFormat;

struct SilRagIndex {
    RagFormat   fmt;

    char*       arena;
    size_t      arena_len;
    uint64_t*   doc_off;
    uint32_t*   doc_len;
    int32_t*    doc_dl;    /* MEM / V1 */
    uint16_t*   doc_dl16;  /* V2_FLAT / V2_STREAM */
    int32_t     n_docs;
    float       avgdl;

    /* MEM / V1 */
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

    /* V2_FLAT */
    RagTermV2*  terms_v2;
    RagFenceV2* fences_v2;
    uint32_t    n_fences;
    uint32_t    fence_stride;
    uint8_t*    post_stream;
    uint64_t    post_bytes;

    /* V2_STREAM */
    FILE*       fp;
    SilRagHeaderV2 shdr;
    char**      fence_keys; /* compact RAM copy of every fence_stride-th term string */
    uint16_t*   fence_klens;

    int         is_mmap;
    SilMmapFile mf;
    uint8_t*    slab;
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

static int rag_cmp_key(const char* a, size_t alen, const char* b, size_t blen) {
    size_t ml = (alen < blen) ? alen : blen;
    if (ml > 0) {
        int c = memcmp(a, b, ml);
        if (c != 0) return c;
    }
    if (alen < blen) return -1;
    if (alen > blen) return 1;
    return 0;
}

static size_t uleb128_encode(uint32_t v, uint8_t* out) {
    size_t n = 0;
    do {
        uint8_t byte = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v != 0u) byte |= 0x80u;
        out[n++] = byte;
    } while (v != 0u);
    return n;
}

static uint32_t uleb128_decode(const uint8_t* buf, size_t buf_len, size_t* pos_io) {
    uint32_t val = 0u;
    unsigned shift = 0u;
    size_t pos = *pos_io;
    while (pos < buf_len && shift < 35u) {
        uint8_t byte = buf[pos++];
        val |= ((uint32_t)(byte & 0x7Fu)) << shift;
        if ((byte & 0x80u) == 0u) break;
        shift += 7u;
    }
    *pos_io = pos;
    return val;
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

static int32_t rag_find_term_v2_flat(const SilRagIndex* idx, const char* tok, size_t len) {
    int32_t lo = 0, hi = idx->n_terms - 1;
    while (lo <= hi) {
        int32_t mid = lo + (hi - lo) / 2;
        const RagTermV2* rt = &idx->terms_v2[mid];
        int c = rag_cmp_key(idx->key_pool + rt->key_off, rt->key_len, tok, len);
        if (c == 0) return mid;
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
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
    rt->pad = 0u;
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
    idx->posts[pi].pad = 0u;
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
    idx->fmt = RAG_FMT_MEM;
    idx->arena = (char*)malloc(len + 2u);
    if (!idx->arena) { free(idx); return NULL; }

    size_t clen = 0;
    const char* eot = "<|endoftext|>";
    const size_t eot_len = 13u;
    for (size_t i = 0; i < len; i++) {
        if (buf[i] == '\r' || buf[i] == '\0') continue;
        if (buf[i] == '<' && i + eot_len <= len && memcmp(buf + i, eot, eot_len) == 0) {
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

    int use_single_nl = (clen >= 256u && strstr(idx->arena, "\n\n") == NULL) ? 1 : 0;

    int32_t doc_cap = 128;
    idx->doc_off = (uint64_t*)malloc((size_t)doc_cap * sizeof(uint64_t));
    idx->doc_len = (uint32_t*)malloc((size_t)doc_cap * sizeof(uint32_t));
    idx->doc_dl = (int32_t*)malloc((size_t)doc_cap * sizeof(int32_t));
    if (!idx->doc_off || !idx->doc_len || !idx->doc_dl) { sil_rag_free(idx); return NULL; }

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
        if (dlen >= 16u && dlen <= 0xFFFFFFFFu) {
            if (idx->n_docs >= doc_cap) {
                doc_cap *= 2;
                idx->doc_off = (uint64_t*)realloc(idx->doc_off, (size_t)doc_cap * sizeof(uint64_t));
                idx->doc_len = (uint32_t*)realloc(idx->doc_len, (size_t)doc_cap * sizeof(uint32_t));
                idx->doc_dl = (int32_t*)realloc(idx->doc_dl, (size_t)doc_cap * sizeof(int32_t));
                if (!idx->doc_off || !idx->doc_len || !idx->doc_dl) { sil_rag_free(idx); return NULL; }
            }
            int32_t did = idx->n_docs++;
            idx->doc_off[did] = (uint64_t)(cur - idx->arena);
            idx->doc_len[did] = (uint32_t)dlen;
            RagIndexCbCtx ctx = { idx, did, 0 };
            rag_tokenize(cur, dlen, rag_index_tok_cb, &ctx);
            int32_t dl = (ctx.dl > 0) ? ctx.dl : 1;
            if (dl > 65535) dl = 65535;
            idx->doc_dl[did] = dl;
            total_dl += (double)dl;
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

static uint64_t rag_align8(uint64_t x) {
    return (x + 7ULL) & ~7ULL;
}

static int rag_write_zeros(FILE* f, uint64_t n) {
    static const uint8_t z[8] = {0};
    while (n > 0ULL) {
        size_t w = (n > 8ULL) ? 8u : (size_t)n;
        if (fwrite(z, 1, w, f) != w) return -1;
        n -= (uint64_t)w;
    }
    return 0;
}

static int rag_check_section(uint64_t off, uint64_t size, uint64_t expected_off, uint64_t total) {
    if ((off & 7ULL) != 0ULL) return 0;
    if (off != expected_off) return 0;
    if (size > total || off > total - size) return 0;
    return 1;
}

static SilRagIndex* rag_bind_v1(const uint8_t* base, uint64_t fsz, int is_mmap,
                                const SilMmapFile* mf, uint8_t* slab) {
    SilRagHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.total_bytes != fsz) return NULL;
    if (hdr.n_docs <= 0 || hdr.n_terms < 0 || hdr.n_posts < 0) return NULL;
    if (hdr.htab_cap <= 0 || (hdr.htab_cap & (hdr.htab_cap - 1)) != 0) return NULL;
    if (hdr.arena_len == 0ULL) return NULL;

    uint64_t sz_doc_off  = (uint64_t)hdr.n_docs * sizeof(uint64_t);
    uint64_t sz_doc_len  = (uint64_t)hdr.n_docs * sizeof(uint32_t);
    uint64_t sz_doc_dl   = (uint64_t)hdr.n_docs * sizeof(int32_t);
    uint64_t sz_terms    = (uint64_t)hdr.n_terms * sizeof(RagTerm);
    uint64_t sz_htab     = (uint64_t)hdr.htab_cap * sizeof(int32_t);
    uint64_t sz_key_pool = hdr.key_pool_len;
    uint64_t sz_posts    = (uint64_t)hdr.n_posts * sizeof(RagPosting);
    uint64_t sz_arena    = hdr.arena_len;

    uint64_t cur = rag_align8((uint64_t)sizeof(SilRagHeader));
    if (!rag_check_section(hdr.off_doc_off, sz_doc_off, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_doc_off);
    if (!rag_check_section(hdr.off_doc_len, sz_doc_len, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_doc_len);
    if (!rag_check_section(hdr.off_doc_dl, sz_doc_dl, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_doc_dl);
    if (!rag_check_section(hdr.off_terms, sz_terms, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_terms);
    if (!rag_check_section(hdr.off_htab, sz_htab, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_htab);
    if (!rag_check_section(hdr.off_key_pool, sz_key_pool, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_key_pool);
    if (!rag_check_section(hdr.off_posts, sz_posts, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_posts);
    if (!rag_check_section(hdr.off_arena, sz_arena, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_arena);
    if (cur != fsz) return NULL;

    SilRagIndex* idx = (SilRagIndex*)calloc(1, sizeof(SilRagIndex));
    if (!idx) return NULL;
    idx->fmt          = RAG_FMT_V1_FLAT;
    idx->doc_off      = (uint64_t*)(uintptr_t)(base + hdr.off_doc_off);
    idx->doc_len      = (uint32_t*)(uintptr_t)(base + hdr.off_doc_len);
    idx->doc_dl       = (int32_t*)(uintptr_t)(base + hdr.off_doc_dl);
    idx->terms        = (RagTerm*)(uintptr_t)(base + hdr.off_terms);
    idx->htab         = (int32_t*)(uintptr_t)(base + hdr.off_htab);
    idx->key_pool     = (char*)(uintptr_t)(base + hdr.off_key_pool);
    idx->posts        = (RagPosting*)(uintptr_t)(base + hdr.off_posts);
    idx->arena        = (char*)(uintptr_t)(base + hdr.off_arena);
    idx->arena_len    = (size_t)hdr.arena_len;
    idx->key_pool_len = (size_t)hdr.key_pool_len;
    idx->n_docs       = hdr.n_docs;
    idx->n_terms      = hdr.n_terms;
    idx->n_posts      = hdr.n_posts;
    idx->htab_cap     = hdr.htab_cap;
    idx->avgdl        = hdr.avgdl;
    idx->is_mmap      = is_mmap;
    if (is_mmap && mf) idx->mf = *mf;
    idx->slab         = slab;
    return idx;
}

static SilRagIndex* rag_bind_v2(const uint8_t* base, uint64_t fsz, int is_mmap,
                                const SilMmapFile* mf, uint8_t* slab) {
    SilRagHeaderV2 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.total_bytes != fsz) return NULL;
    if (hdr.n_docs <= 0 || hdr.n_terms < 0) return NULL;
    if (hdr.fence_stride == 0u || hdr.arena_len == 0ULL) return NULL;
    uint32_t exp_fences = (hdr.n_terms > 0) ? (((uint32_t)hdr.n_terms + hdr.fence_stride - 1u) / hdr.fence_stride) : 0u;
    if (hdr.n_fences != exp_fences) return NULL;

    uint64_t sz_doc_off  = (uint64_t)hdr.n_docs * sizeof(uint64_t);
    uint64_t sz_doc_len  = (uint64_t)hdr.n_docs * sizeof(uint32_t);
    uint64_t sz_doc_dl   = (uint64_t)hdr.n_docs * sizeof(uint16_t);
    uint64_t sz_terms    = (uint64_t)hdr.n_terms * sizeof(RagTermV2);
    uint64_t sz_fences   = (uint64_t)hdr.n_fences * sizeof(RagFenceV2);
    uint64_t sz_key_pool = hdr.key_pool_len;
    uint64_t sz_posts    = hdr.post_bytes;
    uint64_t sz_arena    = hdr.arena_len;

    uint64_t cur = rag_align8((uint64_t)sizeof(SilRagHeaderV2));
    if (!rag_check_section(hdr.off_doc_off, sz_doc_off, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_doc_off);
    if (!rag_check_section(hdr.off_doc_len, sz_doc_len, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_doc_len);
    if (!rag_check_section(hdr.off_doc_dl, sz_doc_dl, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_doc_dl);
    if (!rag_check_section(hdr.off_terms, sz_terms, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_terms);
    if (!rag_check_section(hdr.off_fences, sz_fences, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_fences);
    if (!rag_check_section(hdr.off_key_pool, sz_key_pool, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_key_pool);
    if (!rag_check_section(hdr.off_posts, sz_posts, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_posts);
    if (!rag_check_section(hdr.off_arena, sz_arena, cur, fsz)) return NULL;
    cur = rag_align8(cur + sz_arena);
    if (cur != fsz) return NULL;

    SilRagIndex* idx = (SilRagIndex*)calloc(1, sizeof(SilRagIndex));
    if (!idx) return NULL;
    idx->fmt          = RAG_FMT_V2_FLAT;
    idx->doc_off      = (uint64_t*)(uintptr_t)(base + hdr.off_doc_off);
    idx->doc_len      = (uint32_t*)(uintptr_t)(base + hdr.off_doc_len);
    idx->doc_dl16     = (uint16_t*)(uintptr_t)(base + hdr.off_doc_dl);
    idx->terms_v2     = (RagTermV2*)(uintptr_t)(base + hdr.off_terms);
    idx->fences_v2    = (RagFenceV2*)(uintptr_t)(base + hdr.off_fences);
    idx->key_pool     = (char*)(uintptr_t)(base + hdr.off_key_pool);
    idx->post_stream  = (uint8_t*)(uintptr_t)(base + hdr.off_posts);
    idx->arena        = (char*)(uintptr_t)(base + hdr.off_arena);
    idx->arena_len    = (size_t)hdr.arena_len;
    idx->key_pool_len = (size_t)hdr.key_pool_len;
    idx->post_bytes   = hdr.post_bytes;
    idx->n_docs       = hdr.n_docs;
    idx->n_terms      = hdr.n_terms;
    idx->n_fences     = hdr.n_fences;
    idx->fence_stride = hdr.fence_stride;
    idx->avgdl        = hdr.avgdl;
    idx->is_mmap      = is_mmap;
    if (is_mmap && mf) idx->mf = *mf;
    idx->slab         = slab;
    return idx;
}

static SilRagIndex* rag_bind_buffer(const uint8_t* base, uint64_t fsz, int is_mmap,
                                    const SilMmapFile* mf, uint8_t* slab) {
    if (!base || fsz < 128u) return NULL;
    uint32_t magic = 0u, ver = 0u;
    memcpy(&magic, base, sizeof(magic));
    memcpy(&ver, base + 4, sizeof(ver));
    if (magic != SIL_RAG_MAGIC) return NULL;
    if (ver == SIL_RAG_VERSION_V1) return rag_bind_v1(base, fsz, is_mmap, mf, slab);
    if (ver == SIL_RAG_VERSION_V2) return rag_bind_v2(base, fsz, is_mmap, mf, slab);
    return NULL;
}

/* Helper sorting terms lexicographically for SILRAG v2 save */
static const SilRagIndex* g_sort_rag_idx = NULL;
static int rag_term_sort_cmp(const void* a, const void* b) {
    int32_t ta = *(const int32_t*)a;
    int32_t tb = *(const int32_t*)b;
    const RagTerm* ra = &g_sort_rag_idx->terms[ta];
    const RagTerm* rb = &g_sort_rag_idx->terms[tb];
    return rag_cmp_key(g_sort_rag_idx->key_pool + ra->key_off, ra->key_len,
                       g_sort_rag_idx->key_pool + rb->key_off, rb->key_len);
}

typedef struct {
    int32_t  doc_id;
    uint16_t tf;
} RagPostPair;

static int rag_post_pair_cmp(const void* a, const void* b) {
    int32_t da = ((const RagPostPair*)a)->doc_id;
    int32_t db = ((const RagPostPair*)b)->doc_id;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

int sil_rag_save(const SilRagIndex* idx, const char* path) {
    if (!idx || !path || !path[0] || idx->n_docs <= 0) return -1;
    if (idx->fmt != RAG_FMT_MEM && idx->fmt != RAG_FMT_V1_FLAT) return -1;
    if (sizeof(SilRagHeaderV2) != 128u || sizeof(RagTermV2) != 24u || sizeof(RagFenceV2) != 8u) return -1;

    int32_t n_terms = idx->n_terms;
    uint32_t stride = SIL_RAG_FENCE_STRIDE;
    uint32_t n_fences = (n_terms > 0) ? (((uint32_t)n_terms + stride - 1u) / stride) : 0u;

    uint16_t* dl16 = (uint16_t*)malloc((size_t)idx->n_docs * sizeof(uint16_t));
    int32_t* order = (n_terms > 0) ? (int32_t*)malloc((size_t)n_terms * sizeof(int32_t)) : NULL;
    RagTermV2* tv2 = (n_terms > 0) ? (RagTermV2*)calloc((size_t)n_terms, sizeof(RagTermV2)) : NULL;
    RagFenceV2* fv2 = (n_fences > 0) ? (RagFenceV2*)calloc((size_t)n_fences, sizeof(RagFenceV2)) : NULL;
    if (!dl16 || (n_terms > 0 && (!order || !tv2 || !fv2))) {
        free(dl16); free(order); free(tv2); free(fv2);
        return -1;
    }

    for (int32_t d = 0; d < idx->n_docs; d++) {
        int32_t v = idx->doc_dl[d];
        if (v < 1) v = 1;
        if (v > 65535) v = 65535;
        dl16[d] = (uint16_t)v;
    }
    for (int32_t i = 0; i < n_terms; i++) order[i] = i;
    if (n_terms > 1) {
        g_sort_rag_idx = idx;
        qsort(order, (size_t)n_terms, sizeof(int32_t), rag_term_sort_cmp);
        g_sort_rag_idx = NULL;
    }

    /* Reorder key pool contiguously with sorted terms so 64-term blocks read in 1 seek! */
    char* kp_sorted = (idx->key_pool_len > 0) ? (char*)malloc(idx->key_pool_len + 1u) : NULL;
    size_t kp_pos = 0;
    size_t post_cap = (size_t)idx->n_posts * 3u + 1024u;
    if (post_cap < 1024u) post_cap = 1024u;
    uint8_t* pbuf = (uint8_t*)malloc(post_cap);
    size_t p_pos = 0;
    RagPostPair* scratch = NULL;
    size_t scratch_cap = 0;
    if ((idx->key_pool_len > 0 && !kp_sorted) || !pbuf) {
        free(dl16); free(order); free(tv2); free(fv2); free(kp_sorted); free(pbuf);
        return -1;
    }

    for (int32_t si = 0; si < n_terms; si++) {
        const RagTerm* src = &idx->terms[order[si]];
        uint32_t k_off = (uint32_t)kp_pos;
        if (src->key_len > 0) {
            memcpy(kp_sorted + kp_pos, idx->key_pool + src->key_off, src->key_len);
            kp_pos += src->key_len;
        }
        kp_sorted[kp_pos++] = '\0';

        if ((uint32_t)si % stride == 0u) {
            uint32_t fi = (uint32_t)si / stride;
            fv2[fi].key_off = k_off;
            fv2[fi].key_len = src->key_len;
            fv2[fi].pad = 0u;
        }

        uint32_t cnt = 0u;
        for (int32_t pi = src->head_post; pi >= 0; pi = idx->posts[pi].next) cnt++;
        if (cnt > scratch_cap) {
            size_t nc = (scratch_cap > 0) ? scratch_cap : 64u;
            while (nc < cnt) nc *= 2u;
            RagPostPair* ns = (RagPostPair*)realloc(scratch, nc * sizeof(RagPostPair));
            if (!ns) {
                free(scratch); free(dl16); free(order); free(tv2); free(fv2); free(kp_sorted); free(pbuf);
                return -1;
            }
            scratch = ns;
            scratch_cap = nc;
        }
        uint32_t wi = 0u;
        for (int32_t pi = src->head_post; pi >= 0; pi = idx->posts[pi].next) {
            scratch[wi].doc_id = idx->posts[pi].doc_id;
            scratch[wi].tf = (idx->posts[pi].tf > 0u) ? idx->posts[pi].tf : 1u;
            wi++;
        }
        /* Check if strictly descending (common v1 prepend order) -> simple reverse; else qsort */
        int is_desc = 1;
        for (uint32_t j = 1u; j < wi; j++) {
            if (scratch[j].doc_id >= scratch[j - 1u].doc_id) { is_desc = 0; break; }
        }
        if (is_desc && wi > 1u) {
            for (uint32_t j = 0u; j < wi / 2u; j++) {
                RagPostPair tmp = scratch[j];
                scratch[j] = scratch[wi - 1u - j];
                scratch[wi - 1u - j] = tmp;
            }
        } else if (!is_desc) {
            qsort(scratch, wi, sizeof(RagPostPair), rag_post_pair_cmp);
        }

        tv2[si].key_off = k_off;
        tv2[si].key_len = src->key_len;
        tv2[si].pad = 0u;
        tv2[si].df = wi;
        tv2[si].idf = src->idf;
        tv2[si].post_off = (uint64_t)p_pos;

        if (p_pos + (size_t)wi * 10u + 16u > post_cap) {
            size_t nc = post_cap * 2u;
            while (nc < p_pos + (size_t)wi * 10u + 16u) nc *= 2u;
            uint8_t* np = (uint8_t*)realloc(pbuf, nc);
            if (!np) {
                free(scratch); free(dl16); free(order); free(tv2); free(fv2); free(kp_sorted); free(pbuf);
                return -1;
            }
            pbuf = np;
            post_cap = nc;
        }
        int32_t prev = 0;
        for (uint32_t j = 0u; j < wi; j++) {
            uint32_t delta = (j == 0u) ? (uint32_t)scratch[j].doc_id : (uint32_t)(scratch[j].doc_id - prev);
            prev = scratch[j].doc_id;
            p_pos += uleb128_encode(delta, pbuf + p_pos);
            p_pos += uleb128_encode((uint32_t)(scratch[j].tf - 1u), pbuf + p_pos);
        }
    }
    free(scratch);
    free(order);

    SilRagHeaderV2 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic        = SIL_RAG_MAGIC;
    hdr.version      = SIL_RAG_VERSION_V2;
    hdr.fence_stride = stride;
    hdr.n_fences     = n_fences;
    hdr.n_docs       = idx->n_docs;
    hdr.n_terms      = n_terms;
    hdr.avgdl        = idx->avgdl;
    hdr.post_bytes   = (uint64_t)p_pos;
    hdr.arena_len    = (uint64_t)idx->arena_len;
    hdr.key_pool_len = (uint64_t)kp_pos;

    uint64_t sz_doc_off  = (uint64_t)idx->n_docs * sizeof(uint64_t);
    uint64_t sz_doc_len  = (uint64_t)idx->n_docs * sizeof(uint32_t);
    uint64_t sz_doc_dl   = (uint64_t)idx->n_docs * sizeof(uint16_t);
    uint64_t sz_terms    = (uint64_t)n_terms * sizeof(RagTermV2);
    uint64_t sz_fences   = (uint64_t)n_fences * sizeof(RagFenceV2);
    uint64_t sz_key_pool = (uint64_t)kp_pos;
    uint64_t sz_posts    = (uint64_t)p_pos;
    uint64_t sz_arena    = (uint64_t)idx->arena_len;

    uint64_t cur = rag_align8((uint64_t)sizeof(hdr));
    hdr.off_doc_off  = cur; cur = rag_align8(cur + sz_doc_off);
    hdr.off_doc_len  = cur; cur = rag_align8(cur + sz_doc_len);
    hdr.off_doc_dl   = cur; cur = rag_align8(cur + sz_doc_dl);
    hdr.off_terms    = cur; cur = rag_align8(cur + sz_terms);
    hdr.off_fences   = cur; cur = rag_align8(cur + sz_fences);
    hdr.off_key_pool = cur; cur = rag_align8(cur + sz_key_pool);
    hdr.off_posts    = cur; cur = rag_align8(cur + sz_posts);
    hdr.off_arena    = cur; cur = rag_align8(cur + sz_arena);
    hdr.total_bytes  = cur;

    size_t plen = strlen(path);
    char* tmp_path = (char*)malloc(plen + 8u);
    if (!tmp_path) {
        free(dl16); free(tv2); free(fv2); free(kp_sorted); free(pbuf);
        return -1;
    }
    snprintf(tmp_path, plen + 8u, "%s.tmp", path);

    FILE* f = fopen(tmp_path, "wb");
    if (!f) {
        free(tmp_path); free(dl16); free(tv2); free(fv2); free(kp_sorted); free(pbuf);
        return -1;
    }

    int err = 0;
    uint64_t pos = 0ULL;
    if (fwrite(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) err = 1;
    pos += (uint64_t)sizeof(hdr);

    if (!err && rag_write_zeros(f, hdr.off_doc_off - pos) != 0) err = 1;
    pos = hdr.off_doc_off;
    if (!err && sz_doc_off > 0 && fwrite(idx->doc_off, 1, (size_t)sz_doc_off, f) != (size_t)sz_doc_off) err = 1;
    pos += sz_doc_off;

    if (!err && rag_write_zeros(f, hdr.off_doc_len - pos) != 0) err = 1;
    pos = hdr.off_doc_len;
    if (!err && sz_doc_len > 0 && fwrite(idx->doc_len, 1, (size_t)sz_doc_len, f) != (size_t)sz_doc_len) err = 1;
    pos += sz_doc_len;

    if (!err && rag_write_zeros(f, hdr.off_doc_dl - pos) != 0) err = 1;
    pos = hdr.off_doc_dl;
    if (!err && sz_doc_dl > 0 && fwrite(dl16, 1, (size_t)sz_doc_dl, f) != (size_t)sz_doc_dl) err = 1;
    pos += sz_doc_dl;

    if (!err && rag_write_zeros(f, hdr.off_terms - pos) != 0) err = 1;
    pos = hdr.off_terms;
    if (!err && sz_terms > 0 && fwrite(tv2, 1, (size_t)sz_terms, f) != (size_t)sz_terms) err = 1;
    pos += sz_terms;

    if (!err && rag_write_zeros(f, hdr.off_fences - pos) != 0) err = 1;
    pos = hdr.off_fences;
    if (!err && sz_fences > 0 && fwrite(fv2, 1, (size_t)sz_fences, f) != (size_t)sz_fences) err = 1;
    pos += sz_fences;

    if (!err && rag_write_zeros(f, hdr.off_key_pool - pos) != 0) err = 1;
    pos = hdr.off_key_pool;
    if (!err && sz_key_pool > 0 && fwrite(kp_sorted, 1, (size_t)sz_key_pool, f) != (size_t)sz_key_pool) err = 1;
    pos += sz_key_pool;

    if (!err && rag_write_zeros(f, hdr.off_posts - pos) != 0) err = 1;
    pos = hdr.off_posts;
    if (!err && sz_posts > 0 && fwrite(pbuf, 1, (size_t)sz_posts, f) != (size_t)sz_posts) err = 1;
    pos += sz_posts;

    if (!err && rag_write_zeros(f, hdr.off_arena - pos) != 0) err = 1;
    pos = hdr.off_arena;
    if (!err && sz_arena > 0 && fwrite(idx->arena, 1, (size_t)sz_arena, f) != (size_t)sz_arena) err = 1;
    pos += sz_arena;

    if (!err && rag_write_zeros(f, hdr.total_bytes - pos) != 0) err = 1;
    if (fflush(f) != 0) err = 1;
    if (fclose(f) != 0) err = 1;

    free(dl16); free(tv2); free(fv2); free(kp_sorted); free(pbuf);
    if (err || sil_atomic_replace_file(tmp_path, path) != 0) {
        remove(tmp_path);
        free(tmp_path);
        return -1;
    }
    free(tmp_path);
    return 0;
}

static int rag_fseek64(FILE* f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (long long)off, SEEK_SET);
#elif !defined(__STRICT_ANSI__) || defined(_POSIX_C_SOURCE) || defined(_GNU_SOURCE)
    return fseeko(f, (off_t)off, SEEK_SET);
#else
    return fseek(f, (long)off, SEEK_SET);
#endif
}

SilRagIndex* sil_rag_open_stream(const char* path) {
    if (!path || !path[0]) return NULL;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    SilRagHeaderV2 hdr;
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr) ||
        hdr.magic != SIL_RAG_MAGIC || hdr.version != SIL_RAG_VERSION_V2 ||
        hdr.n_docs <= 0 || hdr.fence_stride == 0u) {
        fclose(f);
        return NULL;
    }
    SilRagIndex* idx = (SilRagIndex*)calloc(1, sizeof(SilRagIndex));
    if (!idx) { fclose(f); return NULL; }
    idx->fmt = RAG_FMT_V2_STREAM;
    idx->fp = f;
    idx->shdr = hdr;
    idx->n_docs = hdr.n_docs;
    idx->n_terms = hdr.n_terms;
    idx->n_fences = hdr.n_fences;
    idx->fence_stride = hdr.fence_stride;
    idx->avgdl = hdr.avgdl;
    idx->post_bytes = hdr.post_bytes;
    idx->arena_len = (size_t)hdr.arena_len;
    idx->key_pool_len = (size_t)hdr.key_pool_len;

    idx->doc_dl16 = (uint16_t*)malloc((size_t)hdr.n_docs * sizeof(uint16_t));
    idx->fences_v2 = (hdr.n_fences > 0) ? (RagFenceV2*)malloc((size_t)hdr.n_fences * sizeof(RagFenceV2)) : NULL;
    idx->fence_keys = (hdr.n_fences > 0) ? (char**)calloc((size_t)hdr.n_fences, sizeof(char*)) : NULL;
    idx->fence_klens = (hdr.n_fences > 0) ? (uint16_t*)calloc((size_t)hdr.n_fences, sizeof(uint16_t)) : NULL;
    if (!idx->doc_dl16 || (hdr.n_fences > 0 && (!idx->fences_v2 || !idx->fence_keys || !idx->fence_klens))) {
        sil_rag_free(idx);
        return NULL;
    }
    if (rag_fseek64(f, hdr.off_doc_dl) != 0 ||
        fread(idx->doc_dl16, sizeof(uint16_t), (size_t)hdr.n_docs, f) != (size_t)hdr.n_docs) {
        sil_rag_free(idx);
        return NULL;
    }
    if (hdr.n_fences > 0) {
        if (rag_fseek64(f, hdr.off_fences) != 0 ||
            fread(idx->fences_v2, sizeof(RagFenceV2), (size_t)hdr.n_fences, f) != (size_t)hdr.n_fences) {
            sil_rag_free(idx);
            return NULL;
        }
        for (uint32_t fi = 0u; fi < hdr.n_fences; fi++) {
            uint16_t kl = idx->fences_v2[fi].key_len;
            idx->fence_klens[fi] = kl;
            idx->fence_keys[fi] = (char*)malloc((size_t)kl + 1u);
            if (!idx->fence_keys[fi]) { sil_rag_free(idx); return NULL; }
            if (kl > 0u) {
                if (rag_fseek64(f, hdr.off_key_pool + (uint64_t)idx->fences_v2[fi].key_off) != 0 ||
                    fread(idx->fence_keys[fi], 1, kl, f) != kl) {
                    sil_rag_free(idx);
                    return NULL;
                }
            }
            idx->fence_keys[fi][kl] = '\0';
        }
    }
    return idx;
}

SilRagIndex* sil_rag_load_mmap(const char* path) {
    if (!path || !path[0]) return NULL;
    SilMmapFile mf;
    if (sil_mmap_open(path, &mf) == 0) {
        SilRagIndex* idx = rag_bind_buffer(mf.data, mf.size, 1, &mf, NULL);
        if (!idx) {
            sil_mmap_close(&mf);
            return NULL;
        }
        return idx;
    }
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz < 128) { fclose(f); return NULL; }
    uint8_t* slab = (uint8_t*)malloc((size_t)fsz);
    if (!slab) { fclose(f); return NULL; }
    if (fread(slab, 1, (size_t)fsz, f) != (size_t)fsz) {
        free(slab);
        fclose(f);
        return NULL;
    }
    fclose(f);
    SilRagIndex* idx = rag_bind_buffer(slab, (uint64_t)fsz, 0, NULL, slab);
    if (!idx) { free(slab); return NULL; }
    return idx;
}

static int rag_file_has_magic(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    uint32_t m = 0u;
    size_t nr = fread(&m, 1, sizeof(m), f);
    fclose(f);
    return (nr == sizeof(m) && m == SIL_RAG_MAGIC) ? 1 : 0;
}

SilRagIndex* sil_rag_load(const char* path) {
    if (!path || !path[0]) return NULL;
    const char* comma = strchr(path, ',');
    if (comma == NULL) {
        if (rag_file_has_magic(path)) return sil_rag_load_mmap(path);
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

    FILE* probe = fopen(path, "rb");
    if (probe) {
        fclose(probe);
        if (rag_file_has_magic(path)) return sil_rag_load_mmap(path);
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
    if (idx->fmt == RAG_FMT_V2_STREAM) {
        if (idx->fp) fclose(idx->fp);
        if (idx->fence_keys) {
            for (uint32_t i = 0u; i < idx->n_fences; i++) free(idx->fence_keys[i]);
            free(idx->fence_keys);
        }
        free(idx->fence_klens);
        free(idx->fences_v2);
        free(idx->doc_dl16);
        free(idx);
        return;
    }
    if (idx->is_mmap) {
        sil_mmap_close(&idx->mf);
        free(idx);
        return;
    }
    if (idx->slab) {
        free(idx->slab);
        free(idx);
        return;
    }
    free(idx->posts);
    free(idx->key_pool);
    free(idx->htab);
    free(idx->terms);
    free(idx->doc_off);
    free(idx->doc_len);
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
    int32_t ti = -1;
    if (qc->idx->fmt == RAG_FMT_V2_FLAT) {
        ti = rag_find_term_v2_flat(qc->idx, tok, len);
    } else {
        uint64_t h = rag_fnv1a(tok, len);
        ti = rag_find_term(qc->idx, tok, len, h);
    }
    if (ti < 0) return;
    for (int i = 0; i < qc->n_terms; i++) {
        if (qc->term_ids[i] == ti) return;
    }
    qc->term_ids[qc->n_terms++] = ti;
}

typedef struct {
    char toks[64][48];
    size_t lens[64];
    int n_toks;
} RagStreamTokCtx;

static void rag_stream_tok_cb(const char* tok, size_t len, void* user) {
    RagStreamTokCtx* sc = (RagStreamTokCtx*)user;
    if (sc->n_toks >= 64 || len >= 48) return;
    for (int i = 0; i < sc->n_toks; i++) {
        if (sc->lens[i] == len && memcmp(sc->toks[i], tok, len) == 0) return;
    }
    memcpy(sc->toks[sc->n_toks], tok, len + 1u);
    sc->lens[sc->n_toks] = len;
    sc->n_toks++;
}

typedef struct {
    int32_t  doc_id;
    int      rank;
    uint64_t off;
    uint32_t len;
} RagElevItem;

static int rag_elev_cmp(const void* a, const void* b) {
    uint64_t oa = ((const RagElevItem*)a)->off;
    uint64_t ob = ((const RagElevItem*)b)->off;
    return (oa < ob) ? -1 : ((oa > ob) ? 1 : 0);
}

static int rag_query_stream(const SilRagIndex* idx, const char* query, int top_k, char* out_buf, size_t out_cap) {
    if (!idx->fp || idx->n_fences == 0u || idx->n_terms <= 0) return 0;
    RagStreamTokCtx sc;
    sc.n_toks = 0;
    rag_tokenize(query, strlen(query), rag_stream_tok_cb, &sc);
    if (sc.n_toks == 0) return 0;

    float* scores = (float*)calloc((size_t)idx->n_docs, sizeof(float));
    if (!scores) return 0;

    const float k1 = 1.2f;
    const float b  = 0.75f;
    FILE* f = idx->fp;
    const SilRagHeaderV2* h = &idx->shdr;
    int any_match = 0;

    for (int qi = 0; qi < sc.n_toks; qi++) {
        const char* tok = sc.toks[qi];
        size_t tlen = sc.lens[qi];
        /* Binary search fenceposts in RAM to find the single 64-term block */
        int32_t flo = 0, fhi = (int32_t)idx->n_fences - 1, fbest = -1;
        while (flo <= fhi) {
            int32_t fmid = flo + (fhi - flo) / 2;
            int c = rag_cmp_key(idx->fence_keys[fmid], idx->fence_klens[fmid], tok, tlen);
            if (c <= 0) { fbest = fmid; flo = fmid + 1; }
            else fhi = fmid - 1;
        }
        if (fbest < 0) continue;

        int32_t t_start = fbest * (int32_t)idx->fence_stride;
        int32_t t_end = t_start + (int32_t)idx->fence_stride;
        if (t_end > idx->n_terms) t_end = idx->n_terms;
        int32_t t_cnt = t_end - t_start;
        RagTermV2 blk[SIL_RAG_FENCE_STRIDE];
        if (t_cnt <= 0 || t_cnt > (int32_t)SIL_RAG_FENCE_STRIDE) continue;
        if (rag_fseek64(f, h->off_terms + (uint64_t)t_start * sizeof(RagTermV2)) != 0 ||
            fread(blk, sizeof(RagTermV2), (size_t)t_cnt, f) != (size_t)t_cnt) continue;

        /* Single contiguous key-pool read for this 64-term block */
        uint32_t k0 = blk[0].key_off;
        uint32_t k_end = blk[t_cnt - 1].key_off + blk[t_cnt - 1].key_len + 1u;
        size_t k_sz = (k_end > k0) ? (size_t)(k_end - k0) : 0u;
        if (k_sz == 0u) continue;
        char* kbuf = (char*)malloc(k_sz);
        if (!kbuf) continue;
        if (rag_fseek64(f, h->off_key_pool + (uint64_t)k0) != 0 ||
            fread(kbuf, 1, k_sz, f) != k_sz) { free(kbuf); continue; }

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
        if (hit_i < 0) continue;

        const RagTermV2* rt = &blk[hit_i];
        uint64_t p_end = h->post_bytes;
        if (hit_i + 1 < t_cnt) {
            p_end = blk[hit_i + 1].post_off;
        } else if (t_start + t_cnt < idx->n_terms) {
            RagTermV2 nxt;
            if (rag_fseek64(f, h->off_terms + (uint64_t)(t_start + t_cnt) * sizeof(RagTermV2)) == 0 &&
                fread(&nxt, sizeof(nxt), 1, f) == 1) {
                p_end = nxt.post_off;
            }
        }
        if (p_end <= rt->post_off || rt->df == 0u) continue;
        size_t rsz = (size_t)(p_end - rt->post_off);
        uint8_t* rbuf = (uint8_t*)malloc(rsz);
        if (!rbuf) continue;
        if (rag_fseek64(f, h->off_posts + rt->post_off) != 0 ||
            fread(rbuf, 1, rsz, f) != rsz) { free(rbuf); continue; }

        any_match = 1;
        float idf2 = rt->idf * rt->idf;
        size_t ppos = 0u;
        int32_t doc_id = 0;
        for (uint32_t j = 0u; j < rt->df; j++) {
            uint32_t delta = uleb128_decode(rbuf, rsz, &ppos);
            uint32_t tf_m1 = uleb128_decode(rbuf, rsz, &ppos);
            doc_id = (j == 0u) ? (int32_t)delta : (doc_id + (int32_t)delta);
            if (doc_id >= 0 && doc_id < idx->n_docs) {
                float tf = (float)(tf_m1 + 1u);
                float norm = (float)idx->doc_dl16[doc_id] / idx->avgdl;
                scores[doc_id] += idf2 * ((tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * norm)));
            }
        }
        free(rbuf);
    }

    if (!any_match) { free(scores); return 0; }
    if (top_k > 8) top_k = 8;
    RagElevItem winners[8];
    int n_win = 0;
    for (int k = 0; k < top_k; k++) {
        int32_t bd = -1;
        float bs = 0.0f;
        for (int32_t d = 0; d < idx->n_docs; d++) {
            if (scores[d] > bs) {
                int used = 0;
                for (int prev = 0; prev < n_win; prev++) {
                    if (winners[prev].doc_id == d) { used = 1; break; }
                }
                if (!used) { bs = scores[d]; bd = d; }
            }
        }
        if (bd < 0 || bs <= 0.0f) break;
        winners[n_win].doc_id = bd;
        winners[n_win].rank = n_win;
        winners[n_win].off = 0ULL;
        winners[n_win].len = 0u;
        n_win++;
    }
    free(scores);
    if (n_win == 0) return 0;

    /* Fetch doc_off & doc_len only for winners, then elevator-sort by arena file offset */
    for (int i = 0; i < n_win; i++) {
        uint64_t off = 0ULL;
        uint32_t dl = 0u;
        if (rag_fseek64(f, h->off_doc_off + (uint64_t)winners[i].doc_id * sizeof(uint64_t)) != 0 ||
            fread(&off, sizeof(uint64_t), 1, f) != 1) continue;
        if (rag_fseek64(f, h->off_doc_len + (uint64_t)winners[i].doc_id * sizeof(uint32_t)) != 0 ||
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
        if (written > 0 && pos + 2u < out_cap) out_buf[pos++] = '\n';
        size_t avail = (out_cap > pos + 1u) ? (out_cap - pos - 1u) : 0u;
        if (avail == 0u) { free(docs_txt[r]); continue; }
        size_t dlen = (size_t)docs_len[r];
        size_t take = (dlen <= avail) ? dlen : avail;
        if (take < dlen) {
            size_t cut = take;
            while (cut > take / 2u && docs_txt[r][cut] != ' ' && docs_txt[r][cut] != '.') cut--;
            if (cut > take / 2u) take = cut;
        }
        memcpy(out_buf + pos, docs_txt[r], take);
        pos += take;
        out_buf[pos] = '\0';
        written++;
        free(docs_txt[r]);
    }
    return written;
}

int sil_rag_query(const SilRagIndex* idx, const char* query, int top_k, char* out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    if (!idx || !query || idx->n_docs <= 0 || top_k <= 0) return 0;
    if (idx->fmt == RAG_FMT_V2_STREAM) {
        return rag_query_stream(idx, query, top_k, out_buf, out_cap);
    }

    RagQueryCbCtx qc;
    qc.idx = idx;
    qc.n_terms = 0;
    rag_tokenize(query, strlen(query), rag_query_tok_cb, &qc);
    if (qc.n_terms == 0) return 0;

    float* scores = (float*)calloc((size_t)idx->n_docs, sizeof(float));
    if (!scores) return 0;

    const float k1 = 1.2f;
    const float b  = 0.75f;
    if (idx->fmt == RAG_FMT_V2_FLAT) {
        for (int qi = 0; qi < qc.n_terms; qi++) {
            int32_t ti = qc.term_ids[qi];
            const RagTermV2* rt = &idx->terms_v2[ti];
            uint64_t p_end = (ti + 1 < idx->n_terms) ? idx->terms_v2[ti + 1].post_off : idx->post_bytes;
            if (p_end <= rt->post_off || rt->df == 0u) continue;
            const uint8_t* rbuf = idx->post_stream + rt->post_off;
            size_t rsz = (size_t)(p_end - rt->post_off);
            float idf2 = rt->idf * rt->idf;
            size_t ppos = 0u;
            int32_t doc_id = 0;
            for (uint32_t j = 0u; j < rt->df; j++) {
                uint32_t delta = uleb128_decode(rbuf, rsz, &ppos);
                uint32_t tf_m1 = uleb128_decode(rbuf, rsz, &ppos);
                doc_id = (j == 0u) ? (int32_t)delta : (doc_id + (int32_t)delta);
                if (doc_id >= 0 && doc_id < idx->n_docs) {
                    float tf = (float)(tf_m1 + 1u);
                    float norm = (float)idx->doc_dl16[doc_id] / idx->avgdl;
                    scores[doc_id] += idf2 * ((tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * norm)));
                }
            }
        }
    } else {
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
    }

    if (top_k > 8) top_k = 8;
    int32_t best_ids[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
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
                if (!used) { bs = scores[d]; bd = d; }
            }
        }
        if (bd < 0 || bs <= 0.0f) break;
        best_ids[k] = bd;

        const char* doc = idx->arena + idx->doc_off[bd];
        size_t dlen = (size_t)idx->doc_len[bd];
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
