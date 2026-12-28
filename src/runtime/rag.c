#include "runtime/rag.h"
#include "core/platform.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIL_RAG_MAGIC        0x47524C53u /* "SLRG" */
#define SIL_RAG_VERSION      1u
#define SIL_RAG_FENCE_STRIDE 64u

/* ---------------- Internal in-memory builder structs (RAG_FMT_MEM) ---------------- */

typedef struct {
    int32_t  doc_id;
    int32_t  next;
    uint16_t tf;
    uint16_t pad;
} RagPosting;

typedef struct {
    uint64_t hash;
    uint32_t key_off;
    uint16_t key_len;
    uint16_t pad;
    int32_t  head_post;
    int32_t  last_doc;
    uint32_t df;
    float    idf;
} RagTerm;

/* ---------------- SILRAG v1 contiguous delta-varint structs ---------------- */

typedef struct {
    uint32_t key_off;
    uint16_t key_len;
    uint16_t pad;
    uint32_t df;
    float    idf;
    uint64_t post_off;
} RagTermDisk; /* 24 bytes */

typedef struct {
    uint32_t key_off;
    uint16_t key_len;
    uint16_t pad;
} RagFence; /* 8 bytes */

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
} SilRagHeader; /* 128 bytes */

typedef enum {
    RAG_FMT_MEM = 0,    /* In-memory builder (hash/posting lists) */
    RAG_FMT_FLAT = 1,   /* Loaded mmap/slab (sorted terms + delta-varint stream) */
    RAG_FMT_STREAM = 2  /* Low-RAM no-mmap FILE* streaming */
} RagFormat;

struct SilRagIndex {
    RagFormat   fmt;

    char*       arena;
    size_t      arena_len;
    uint64_t*   doc_off;
    uint32_t*   doc_len;
    int32_t*    doc_dl;    /* MEM */
    uint16_t*   doc_dl16;  /* FLAT / STREAM */
    int32_t     n_docs;
    float       avgdl;

    /* MEM */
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

    /* FLAT */
    RagTermDisk* terms_disk;
    RagFence*    fences;
    uint32_t     n_fences;
    uint32_t     fence_stride;
    uint8_t*     post_stream;
    uint64_t     post_bytes;

    /* STREAM */
    FILE*        fp;
    SilRagHeader shdr;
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

static int rag_is_query_stopword(const char* s, size_t len) {
    static const char* const QSW[] = {
        "differences", "versus", "vs", "compare", "comparing", "comparison",
        "come", "came", "out", "some", "many", "much", "most", "very",
        "really", "please", "actually", "exactly", "exact", "main", "major",
        "basic", "general", "around", "during", "became", "become", "there",
        "these", "those", "them", "then", "into", "onto", "upon", "such",
        "like", "just", "know", "need", "want", "question", "answer",
        "context", "based", "according", "regarding", "following", "provide",
        "brief", "quickly"
    };
    if (rag_is_stopword(s, len)) return 1;
    if (len > 12) return 0;
    for (size_t i = 0; i < sizeof(QSW) / sizeof(QSW[0]); i++) {
        if (strlen(QSW[i]) == len && memcmp(s, QSW[i], len) == 0) return 1;
    }
    return 0;
}

static int rag_eq_ci_literal(const char* s, size_t len, const char* lit) {
    size_t l = strlen(lit);
    if (len != l) return 0;
    for (size_t i = 0; i < l; i++) {
        unsigned char a = (unsigned char)s[i];
        unsigned char b = (unsigned char)lit[i];
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a + ('a' - 'A'));
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b + ('a' - 'A'));
        if (a != b) return 0;
    }
    return 1;
}

static int rag_extract_title_span(const char* doc, size_t dlen, const char** out_ptr, size_t* out_len) {
    *out_ptr = NULL;
    *out_len = 0u;
    if (!doc || dlen <= 4u || doc[0] != '[') return 0;
    size_t lim = (dlen < 180u) ? dlen : 180u;
    size_t close_pos = 0u;
    for (size_t i = 1u; i < lim; i++) {
        if (doc[i] == '\n') return 0;
        if (doc[i] == ']') { close_pos = i; break; }
    }
    if (close_pos <= 2u) return 0;
    const char* inner = doc + 1u;
    size_t ilen = close_pos - 1u;

    size_t sep = ilen;
    for (size_t i = 0u; i < ilen; i++) {
        if (inner[i] == '|') { sep = i; break; }
    }
    if (sep == ilen) {
        for (size_t i = 0u; i < ilen; i++) {
            if (inner[i] == ':') { sep = i; break; }
        }
    }
    if (sep == ilen) return 0;

    /* Skip generic pack prefix check is implicit because we only return text AFTER '|' or ':' */
    const char* tp = inner + sep + 1u;
    size_t tl = ilen - sep - 1u;
    while (tl > 0u && (*tp == ' ' || *tp == '\t')) { tp++; tl--; }
    while (tl > 0u && (tp[tl - 1u] == ' ' || tp[tl - 1u] == '\t')) tl--;
    if (tl < 2u || tl > 100u) return 0;
    /* Reject prose headers that merely repeat the opening sentence of the passage body */
    if (tl >= 40u) {
        const char* bp = doc + close_pos + 1u;
        size_t blen = dlen - (close_pos + 1u);
        while (blen > 0u && (*bp == ' ' || *bp == '\t' || *bp == '\n' || *bp == '\r')) {
            bp++;
            blen--;
        }
        if (blen >= 32u && memcmp(tp, bp, 32u) == 0) {
            return 0;
        }
    }
    /* Guard against empty/generic title suffixes */
    if (rag_eq_ci_literal(tp, tl, "Wiki") ||
        rag_eq_ci_literal(tp, tl, "Wiki2026") ||
        rag_eq_ci_literal(tp, tl, "Retro-SDK") ||
        rag_eq_ci_literal(tp, tl, "Python Stdlib")) {
        return 0;
    }
    *out_ptr = tp;
    *out_len = tl;
    return 1;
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

static int32_t rag_find_term_flat(const SilRagIndex* idx, const char* tok, size_t len) {
    int32_t lo = 0, hi = idx->n_terms - 1;
    while (lo <= hi) {
        int32_t mid = lo + (hi - lo) / 2;
        const RagTermDisk* rt = &idx->terms_disk[mid];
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

/* Symmetric algorithmic English plural normalization (pure ISO C99, no dictionary). */
static size_t rag_singularize(char* tok, size_t len) {
    if (len < 4u) return len;
    if (len >= 5u && tok[len - 3u] == 'i' && tok[len - 2u] == 'e' && tok[len - 1u] == 's') {
        tok[len - 3u] = 'y';
        len -= 2u;
    } else if (len >= 5u && tok[len - 2u] == 'e' && tok[len - 1u] == 's' &&
               (tok[len - 3u] == 's' || tok[len - 3u] == 'x' || tok[len - 3u] == 'z' ||
                (len >= 6u && tok[len - 3u] == 'h' && (tok[len - 4u] == 'c' || tok[len - 4u] == 's')))) {
        len -= 2u;
    } else if (tok[len - 1u] == 's' &&
               tok[len - 2u] != 's' && tok[len - 2u] != 'u' && tok[len - 2u] != 'i' &&
               tok[len - 2u] != 'o' && tok[len - 2u] != 'a') {
        len -= 1u;
    }
    tok[len] = '\0';
    return len;
}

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
            tlen = rag_singularize(tok, tlen);
            if (!rag_is_stopword(tok, tlen)) cb(tok, tlen, user);
            tlen = 0;
        }
    }
}

static void rag_tokenize_query_raw(const char* text, size_t len, RagTokCb cb, void* user) {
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
            tlen = rag_singularize(tok, tlen);
            if (!rag_is_query_stopword(tok, tlen)) cb(tok, tlen, user);
            tlen = 0;
        }
    }
}

typedef struct {
    RagTokCb cb;
    void*    user;
    int      count;
} RagCountTokCtx;

static void rag_count_tok_cb(const char* tok, size_t len, void* user) {
    RagCountTokCtx* cc = (RagCountTokCtx*)user;
    cc->count++;
    cc->cb(tok, len, cc->user);
}

static void rag_tokenize_query(const char* text, size_t len, RagTokCb cb, void* user) {
    RagCountTokCtx cc = { cb, user, 0 };
    rag_tokenize_query_raw(text, len, rag_count_tok_cb, &cc);
    if (cc.count == 0) {
        rag_tokenize(text, len, cb, user);
    }
}

/* Digit-preserving tokenizer for title/version re-ranking (keeps single digits '0'-'9',
 * drops single letters and stopwords). */
static void rag_tokenize_with_digits(const char* text, size_t len, int use_query_sw, RagTokCb cb, void* user) {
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
            int is_single_digit = (tlen == 1u && tok[0] >= '0' && tok[0] <= '9');
            if (!is_single_digit) tlen = rag_singularize(tok, tlen);
            int skip = is_single_digit ? 0 : (use_query_sw ? rag_is_query_stopword(tok, tlen) : rag_is_stopword(tok, tlen));
            if (!skip) cb(tok, tlen, user);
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

static void rag_index_title_cb(const char* tok, size_t len, void* user) {
    RagIndexCbCtx* c = (RagIndexCbCtx*)user;
    int32_t ti = rag_intern_term(c->idx, tok, len);
    if (ti >= 0) {
        /* +3 TF boost for header/title tokens without inflating doc length dl */
        rag_add_posting(c->idx, ti, c->doc_id);
        rag_add_posting(c->idx, ti, c->doc_id);
        rag_add_posting(c->idx, ti, c->doc_id);
    }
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
            const char* tptr = NULL;
            size_t tlen = 0u;
            if (rag_extract_title_span(cur, dlen, &tptr, &tlen)) {
                rag_tokenize(tptr, tlen, rag_index_title_cb, &ctx);
            }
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

static SilRagIndex* rag_bind_flat(const uint8_t* base, uint64_t fsz, int is_mmap,
                                  const SilMmapFile* mf, uint8_t* slab) {
    SilRagHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.total_bytes != fsz) return NULL;
    if (hdr.n_docs <= 0 || hdr.n_terms < 0) return NULL;
    if (hdr.fence_stride == 0u || hdr.arena_len == 0ULL) return NULL;
    uint32_t exp_fences = (hdr.n_terms > 0) ? (((uint32_t)hdr.n_terms + hdr.fence_stride - 1u) / hdr.fence_stride) : 0u;
    if (hdr.n_fences != exp_fences) return NULL;

    uint64_t sz_doc_off  = (uint64_t)hdr.n_docs * sizeof(uint64_t);
    uint64_t sz_doc_len  = (uint64_t)hdr.n_docs * sizeof(uint32_t);
    uint64_t sz_doc_dl   = (uint64_t)hdr.n_docs * sizeof(uint16_t);
    uint64_t sz_terms    = (uint64_t)hdr.n_terms * sizeof(RagTermDisk);
    uint64_t sz_fences   = (uint64_t)hdr.n_fences * sizeof(RagFence);
    uint64_t sz_key_pool = hdr.key_pool_len;
    uint64_t sz_posts    = hdr.post_bytes;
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
    idx->fmt          = RAG_FMT_FLAT;
    idx->doc_off      = (uint64_t*)(uintptr_t)(base + hdr.off_doc_off);
    idx->doc_len      = (uint32_t*)(uintptr_t)(base + hdr.off_doc_len);
    idx->doc_dl16     = (uint16_t*)(uintptr_t)(base + hdr.off_doc_dl);
    idx->terms_disk   = (RagTermDisk*)(uintptr_t)(base + hdr.off_terms);
    idx->fences       = (RagFence*)(uintptr_t)(base + hdr.off_fences);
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
    if (ver == SIL_RAG_VERSION) return rag_bind_flat(base, fsz, is_mmap, mf, slab);
    return NULL;
}

/* Helper sorting terms lexicographically for SILRAG v1 save */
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
    if (idx->fmt != RAG_FMT_MEM) return -1;
    if (sizeof(SilRagHeader) != 128u || sizeof(RagTermDisk) != 24u || sizeof(RagFence) != 8u) return -1;

    int32_t n_terms = idx->n_terms;
    uint32_t stride = SIL_RAG_FENCE_STRIDE;
    uint32_t n_fences = (n_terms > 0) ? (((uint32_t)n_terms + stride - 1u) / stride) : 0u;

    uint16_t* dl16 = (uint16_t*)malloc((size_t)idx->n_docs * sizeof(uint16_t));
    int32_t* order = (n_terms > 0) ? (int32_t*)malloc((size_t)n_terms * sizeof(int32_t)) : NULL;
    RagTermDisk* tv = (n_terms > 0) ? (RagTermDisk*)calloc((size_t)n_terms, sizeof(RagTermDisk)) : NULL;
    RagFence* fv = (n_fences > 0) ? (RagFence*)calloc((size_t)n_fences, sizeof(RagFence)) : NULL;
    if (!dl16 || (n_terms > 0 && (!order || !tv || !fv))) {
        free(dl16); free(order); free(tv); free(fv);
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
        free(dl16); free(order); free(tv); free(fv); free(kp_sorted); free(pbuf);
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
            fv[fi].key_off = k_off;
            fv[fi].key_len = src->key_len;
            fv[fi].pad = 0u;
        }

        uint32_t cnt = 0u;
        for (int32_t pi = src->head_post; pi >= 0; pi = idx->posts[pi].next) cnt++;
        if (cnt > scratch_cap) {
            size_t nc = (scratch_cap > 0) ? scratch_cap : 64u;
            while (nc < cnt) nc *= 2u;
            RagPostPair* ns = (RagPostPair*)realloc(scratch, nc * sizeof(RagPostPair));
            if (!ns) {
                free(scratch); free(dl16); free(order); free(tv); free(fv); free(kp_sorted); free(pbuf);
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
        /* Check if strictly descending (common in-memory prepend order) -> simple reverse; else qsort */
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

        tv[si].key_off = k_off;
        tv[si].key_len = src->key_len;
        tv[si].pad = 0u;
        tv[si].df = wi;
        tv[si].idf = src->idf;
        tv[si].post_off = (uint64_t)p_pos;

        if (p_pos + (size_t)wi * 10u + 16u > post_cap) {
            size_t nc = post_cap * 2u;
            while (nc < p_pos + (size_t)wi * 10u + 16u) nc *= 2u;
            uint8_t* np = (uint8_t*)realloc(pbuf, nc);
            if (!np) {
                free(scratch); free(dl16); free(order); free(tv); free(fv); free(kp_sorted); free(pbuf);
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

    SilRagHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic        = SIL_RAG_MAGIC;
    hdr.version      = SIL_RAG_VERSION;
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
    uint64_t sz_terms    = (uint64_t)n_terms * sizeof(RagTermDisk);
    uint64_t sz_fences   = (uint64_t)n_fences * sizeof(RagFence);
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
        free(dl16); free(tv); free(fv); free(kp_sorted); free(pbuf);
        return -1;
    }
    snprintf(tmp_path, plen + 8u, "%s.tmp", path);

    FILE* f = fopen(tmp_path, "wb");
    if (!f) {
        free(tmp_path); free(dl16); free(tv); free(fv); free(kp_sorted); free(pbuf);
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
    if (!err && sz_terms > 0 && fwrite(tv, 1, (size_t)sz_terms, f) != (size_t)sz_terms) err = 1;
    pos += sz_terms;

    if (!err && rag_write_zeros(f, hdr.off_fences - pos) != 0) err = 1;
    pos = hdr.off_fences;
    if (!err && sz_fences > 0 && fwrite(fv, 1, (size_t)sz_fences, f) != (size_t)sz_fences) err = 1;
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

    free(dl16); free(tv); free(fv); free(kp_sorted); free(pbuf);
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
    SilRagHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr) ||
        hdr.magic != SIL_RAG_MAGIC || hdr.version != SIL_RAG_VERSION ||
        hdr.n_docs <= 0 || hdr.fence_stride == 0u) {
        fclose(f);
        return NULL;
    }
    SilRagIndex* idx = (SilRagIndex*)calloc(1, sizeof(SilRagIndex));
    if (!idx) { fclose(f); return NULL; }
    idx->fmt = RAG_FMT_STREAM;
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
    idx->fences = (hdr.n_fences > 0) ? (RagFence*)malloc((size_t)hdr.n_fences * sizeof(RagFence)) : NULL;
    idx->fence_keys = (hdr.n_fences > 0) ? (char**)calloc((size_t)hdr.n_fences, sizeof(char*)) : NULL;
    idx->fence_klens = (hdr.n_fences > 0) ? (uint16_t*)calloc((size_t)hdr.n_fences, sizeof(uint16_t)) : NULL;
    if (!idx->doc_dl16 || (hdr.n_fences > 0 && (!idx->fences || !idx->fence_keys || !idx->fence_klens))) {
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
            fread(idx->fences, sizeof(RagFence), (size_t)hdr.n_fences, f) != (size_t)hdr.n_fences) {
            sil_rag_free(idx);
            return NULL;
        }
        for (uint32_t fi = 0u; fi < hdr.n_fences; fi++) {
            uint16_t kl = idx->fences[fi].key_len;
            idx->fence_klens[fi] = kl;
            idx->fence_keys[fi] = (char*)malloc((size_t)kl + 1u);
            if (!idx->fence_keys[fi]) { sil_rag_free(idx); return NULL; }
            if (kl > 0u) {
                if (rag_fseek64(f, hdr.off_key_pool + (uint64_t)idx->fences[fi].key_off) != 0 ||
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
    if (idx->fmt == RAG_FMT_STREAM) {
        if (idx->fp) fclose(idx->fp);
        if (idx->fence_keys) {
            for (uint32_t i = 0u; i < idx->n_fences; i++) free(idx->fence_keys[i]);
            free(idx->fence_keys);
        }
        free(idx->fence_klens);
        free(idx->fences);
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
    char   toks[64][48];
    size_t lens[64];
    int    n_toks;
} RagTokList;

static void rag_toklist_cb(const char* tok, size_t len, void* user) {
    RagTokList* sc = (RagTokList*)user;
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

typedef struct {
    int32_t doc_id;
    float   score;
    float   raw_bm25;
    float   cov;         /* matched_idf2 / tot_query_idf2 */
    float   title_prec;  /* fraction of title tokens matched by raw query */
    int     matched_cnt;
} RagHit;

static int rag_hit_cmp_desc(const void* a, const void* b) {
    float sa = ((const RagHit*)a)->score;
    float sb = ((const RagHit*)b)->score;
    if (sa > sb) return -1;
    if (sa < sb) return 1;
    int32_t da = ((const RagHit*)a)->doc_id;
    int32_t db = ((const RagHit*)b)->doc_id;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static int rag_toklist_contains(const RagTokList* tl, const char* tok, size_t len) {
    for (int i = 0; i < tl->n_toks; i++) {
        if (tl->lens[i] == len && memcmp(tl->toks[i], tok, len) == 0) return i;
    }
    return -1;
}

static float rag_title_boost(const RagTokList* raw_q,
                             const char* hdr_buf, size_t hdr_len,
                             const RagTokList* qtoks, const float* qidf2,
                             float tot_idf2, float doc_cov, int n_q_terms,
                             float* out_title_prec) {
    *out_title_prec = 0.0f;
    if (!hdr_buf || hdr_len == 0u) return 1.0f;

    const char* tptr = NULL;
    size_t tlen = 0u;
    int has_title = rag_extract_title_span(hdr_buf, hdr_len, &tptr, &tlen);

    int t_tot = 0;
    int t_hit = 0;
    float title_idf2 = 0.0f;
    int digit_mismatch = 0;

    int q_has_digit = 0;
    for (int i = 0; i < raw_q->n_toks; i++) {
        if (raw_q->lens[i] == 1u && raw_q->toks[i][0] >= '0' && raw_q->toks[i][0] <= '9') {
            q_has_digit = 1;
            break;
        }
    }

    if (has_title) {
        RagTokList ttoks;
        ttoks.n_toks = 0;
        rag_tokenize_with_digits(tptr, tlen, 0, rag_toklist_cb, &ttoks);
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
    if (blen > 96u) blen = 96u;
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
        }
    }

    float title_cov = (tot_idf2 > 0.0f) ? (title_idf2 / tot_idf2) : 0.0f;
    float title_prec = (t_tot > 0) ? ((float)t_hit / (float)t_tot) : 0.0f;
    float subj_cov = (tot_idf2 > 0.0f) ? (subj_idf2 / tot_idf2) : 0.0f;
    if (title_cov > 1.0f) title_cov = 1.0f;
    if (subj_cov > 1.0f) subj_cov = 1.0f;
    *out_title_prec = title_prec;

    float prec_w = title_prec * (0.45f * title_cov + 0.55f * doc_cov);
    if (t_tot == 1 && n_q_terms >= 2 && doc_cov < 0.70f) {
        prec_w *= 0.30f;
        title_cov *= 0.45f;
    }
    float mult = 1.0f + 1.6f * title_cov + 1.4f * prec_w * (t_hit > 0 ? 1.0f : 0.0f) + 0.5f * subj_cov;
    if (digit_mismatch) mult *= 0.45f;
    return mult;
}

static int rag_score_stream_term(const SilRagIndex* idx, const char* tok, size_t tlen,
                                 float* scores, float* doc_midf2, uint8_t* doc_mcnt,
                                 float* out_idf) {
    FILE* f = idx->fp;
    const SilRagHeader* h = &idx->shdr;
    int32_t flo = 0, fhi = (int32_t)idx->n_fences - 1, fbest = -1;
    while (flo <= fhi) {
        int32_t fmid = flo + (fhi - flo) / 2;
        int c = rag_cmp_key(idx->fence_keys[fmid], idx->fence_klens[fmid], tok, tlen);
        if (c <= 0) { fbest = fmid; flo = fmid + 1; }
        else fhi = fmid - 1;
    }
    if (fbest < 0) return 0;

    int32_t t_start = fbest * (int32_t)idx->fence_stride;
    int32_t t_end = t_start + (int32_t)idx->fence_stride;
    if (t_end > idx->n_terms) t_end = idx->n_terms;
    int32_t t_cnt = t_end - t_start;
    RagTermDisk blk[SIL_RAG_FENCE_STRIDE];
    if (t_cnt <= 0 || t_cnt > (int32_t)SIL_RAG_FENCE_STRIDE) return 0;
    if (rag_fseek64(f, h->off_terms + (uint64_t)t_start * sizeof(RagTermDisk)) != 0 ||
        fread(blk, sizeof(RagTermDisk), (size_t)t_cnt, f) != (size_t)t_cnt) return 0;

    uint32_t k0 = blk[0].key_off;
    uint32_t k_end = blk[t_cnt - 1].key_off + blk[t_cnt - 1].key_len + 1u;
    size_t k_sz = (k_end > k0) ? (size_t)(k_end - k0) : 0u;
    if (k_sz == 0u) return 0;
    char* kbuf = (char*)malloc(k_sz);
    if (!kbuf) return 0;
    if (rag_fseek64(f, h->off_key_pool + (uint64_t)k0) != 0 ||
        fread(kbuf, 1, k_sz, f) != k_sz) { free(kbuf); return 0; }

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
    if (hit_i < 0) return 0;

    const RagTermDisk* rt = &blk[hit_i];
    uint64_t p_end = h->post_bytes;
    if (hit_i + 1 < t_cnt) {
        p_end = blk[hit_i + 1].post_off;
    } else if (t_start + t_cnt < idx->n_terms) {
        RagTermDisk nxt;
        if (rag_fseek64(f, h->off_terms + (uint64_t)(t_start + t_cnt) * sizeof(RagTermDisk)) == 0 &&
            fread(&nxt, sizeof(nxt), 1, f) == 1) {
            p_end = nxt.post_off;
        }
    }
    if (p_end <= rt->post_off || rt->df == 0u) return 0;
    size_t rsz = (size_t)(p_end - rt->post_off);
    uint8_t* rbuf = (uint8_t*)malloc(rsz);
    if (!rbuf) return 0;
    if (rag_fseek64(f, h->off_posts + rt->post_off) != 0 ||
        fread(rbuf, 1, rsz, f) != rsz) { free(rbuf); return 0; }

    const float k1 = 1.2f;
    const float b  = 0.75f;
    float idf2 = rt->idf * rt->idf;
    *out_idf = rt->idf;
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
            doc_midf2[doc_id] += idf2;
            if (doc_mcnt[doc_id] < 255u) doc_mcnt[doc_id]++;
        }
    }
    free(rbuf);
    return 1;
}

static int rag_score_candidates(const SilRagIndex* idx, const char* query,
                                RagHit* out_hits, int max_hits, int* out_n_hits) {
    *out_n_hits = 0;
    if (!idx || !query || !out_hits || max_hits <= 0 || idx->n_docs <= 0) return 0;
    if (idx->fmt == RAG_FMT_STREAM && (!idx->fp || idx->n_fences == 0u || idx->n_terms <= 0)) {
        return 0;
    }

    size_t qlen = strlen(query);
    RagTokList qtoks;
    qtoks.n_toks = 0;
    rag_tokenize_query(query, qlen, rag_toklist_cb, &qtoks);
    if (qtoks.n_toks == 0) return 0;

    RagTokList raw_q;
    raw_q.n_toks = 0;
    rag_tokenize_with_digits(query, qlen, 1, rag_toklist_cb, &raw_q);

    float* scores = (float*)calloc((size_t)idx->n_docs, sizeof(float));
    float* doc_midf2 = (float*)calloc((size_t)idx->n_docs, sizeof(float));
    uint8_t* doc_mcnt = (uint8_t*)calloc((size_t)idx->n_docs, sizeof(uint8_t));
    if (!scores || !doc_midf2 || !doc_mcnt) {
        free(scores); free(doc_midf2); free(doc_mcnt);
        return 0;
    }

    const float k1 = 1.2f;
    const float b  = 0.75f;
    const float idf_max = (float)log(1.0 + ((double)idx->n_docs + 0.5) / 0.5);
    float qidf2[64];
    float tot_idf2 = 0.0f;
    int n_in_vocab = 0;
    int n_oov = 0;

    for (int qi = 0; qi < qtoks.n_toks; qi++) {
        const char* tok = qtoks.toks[qi];
        size_t tlen = qtoks.lens[qi];
        qidf2[qi] = 0.0f;
        if (idx->fmt == RAG_FMT_STREAM) {
            float idf = 0.0f;
            if (rag_score_stream_term(idx, tok, tlen, scores, doc_midf2, doc_mcnt, &idf)) {
                qidf2[qi] = idf * idf;
                tot_idf2 += qidf2[qi];
                n_in_vocab++;
            } else {
                tot_idf2 += idf_max * idf_max;
                n_oov++;
            }
        } else if (idx->fmt == RAG_FMT_FLAT) {
            int32_t ti = rag_find_term_flat(idx, tok, tlen);
            if (ti < 0) {
                tot_idf2 += idf_max * idf_max;
                n_oov++;
                continue;
            }
            const RagTermDisk* rt = &idx->terms_disk[ti];
            uint64_t p_end = (ti + 1 < idx->n_terms) ? idx->terms_disk[ti + 1].post_off : idx->post_bytes;
            if (p_end <= rt->post_off || rt->df == 0u) {
                tot_idf2 += idf_max * idf_max;
                n_oov++;
                continue;
            }
            const uint8_t* rbuf = idx->post_stream + rt->post_off;
            size_t rsz = (size_t)(p_end - rt->post_off);
            float idf2 = rt->idf * rt->idf;
            qidf2[qi] = idf2;
            tot_idf2 += idf2;
            n_in_vocab++;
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
                    doc_midf2[doc_id] += idf2;
                    if (doc_mcnt[doc_id] < 255u) doc_mcnt[doc_id]++;
                }
            }
        } else {
            uint64_t h = rag_fnv1a(tok, tlen);
            int32_t ti = rag_find_term(idx, tok, tlen, h);
            if (ti < 0) {
                tot_idf2 += idf_max * idf_max;
                n_oov++;
                continue;
            }
            const RagTerm* rt = &idx->terms[ti];
            float idf2 = rt->idf * rt->idf;
            qidf2[qi] = idf2;
            tot_idf2 += idf2;
            n_in_vocab++;
            for (int32_t pi = rt->head_post; pi >= 0; pi = idx->posts[pi].next) {
                const RagPosting* p = &idx->posts[pi];
                float tf = (float)p->tf;
                float norm = (float)idx->doc_dl[p->doc_id] / idx->avgdl;
                scores[p->doc_id] += idf2 * ((tf * (k1 + 1.0f)) / (tf + k1 * (1.0f - b + b * norm)));
                doc_midf2[p->doc_id] += idf2;
                if (doc_mcnt[p->doc_id] < 255u) doc_mcnt[p->doc_id]++;
            }
        }
    }

    if (n_in_vocab == 0) {
        free(scores); free(doc_midf2); free(doc_mcnt);
        return 0;
    }

    /* Select top 32 candidates by raw BM25 */
    enum { CAND_K = 32 };
    RagHit cands[CAND_K];
    int n_cand = 0;
    for (int32_t d = 0; d < idx->n_docs; d++) {
        float s = scores[d];
        if (s <= 0.0f) continue;
        if (n_cand < CAND_K) {
            cands[n_cand].doc_id = d;
            cands[n_cand].raw_bm25 = s;
            cands[n_cand].score = s;
            cands[n_cand].cov = (tot_idf2 > 0.0f) ? (doc_midf2[d] / tot_idf2) : 0.0f;
            cands[n_cand].title_prec = 0.0f;
            cands[n_cand].matched_cnt = (int)doc_mcnt[d];
            n_cand++;
        } else {
            /* Replace smallest candidate */
            int min_i = 0;
            float min_s = cands[0].raw_bm25;
            for (int i = 1; i < CAND_K; i++) {
                if (cands[i].raw_bm25 < min_s) { min_s = cands[i].raw_bm25; min_i = i; }
            }
            if (s > min_s) {
                cands[min_i].doc_id = d;
                cands[min_i].raw_bm25 = s;
                cands[min_i].score = s;
                cands[min_i].cov = (tot_idf2 > 0.0f) ? (doc_midf2[d] / tot_idf2) : 0.0f;
                cands[min_i].title_prec = 0.0f;
                cands[min_i].matched_cnt = (int)doc_mcnt[d];
            }
        }
    }
    free(scores);
    free(doc_midf2);
    free(doc_mcnt);
    if (n_cand == 0) return 0;

    /* Apply title/subject boost re-ranking on <=32 candidates */
    int n_q = n_in_vocab + n_oov;
    if (idx->fmt == RAG_FMT_STREAM) {
        FILE* f = idx->fp;
        const SilRagHeader* h = &idx->shdr;
        RagElevItem elev[CAND_K];
        for (int i = 0; i < n_cand; i++) {
            elev[i].doc_id = cands[i].doc_id;
            elev[i].rank = i;
            elev[i].off = 0ULL;
            elev[i].len = 0u;
            uint64_t off = 0ULL;
            uint32_t dl = 0u;
            if (rag_fseek64(f, h->off_doc_off + (uint64_t)cands[i].doc_id * sizeof(uint64_t)) == 0 &&
                fread(&off, sizeof(uint64_t), 1, f) == 1 &&
                rag_fseek64(f, h->off_doc_len + (uint64_t)cands[i].doc_id * sizeof(uint32_t)) == 0 &&
                fread(&dl, sizeof(uint32_t), 1, f) == 1) {
                elev[i].off = off;
                elev[i].len = dl;
            }
        }
        if (n_cand > 1) qsort(elev, (size_t)n_cand, sizeof(RagElevItem), rag_elev_cmp);
        char hbuf[241];
        for (int i = 0; i < n_cand; i++) {
            uint32_t take = (elev[i].len < 240u) ? elev[i].len : 240u;
            if (take > 0u && elev[i].off + take <= h->arena_len &&
                rag_fseek64(f, h->off_arena + elev[i].off) == 0 &&
                fread(hbuf, 1, take, f) == take) {
                hbuf[take] = '\0';
                float tp = 0.0f;
                int rk = elev[i].rank;
                float mult = rag_title_boost(&raw_q, hbuf, (size_t)take, &qtoks, qidf2, tot_idf2,
                                             cands[rk].cov, n_q, &tp);
                cands[rk].title_prec = tp;
                cands[rk].score = cands[rk].raw_bm25 * mult;
            }
        }
    } else {
        for (int i = 0; i < n_cand; i++) {
            int32_t did = cands[i].doc_id;
            const char* doc = idx->arena + idx->doc_off[did];
            size_t dlen = (size_t)idx->doc_len[did];
            size_t take = (dlen < 240u) ? dlen : 240u;
            float tp = 0.0f;
            float mult = rag_title_boost(&raw_q, doc, take, &qtoks, qidf2, tot_idf2,
                                         cands[i].cov, n_q, &tp);
            cands[i].title_prec = tp;
            cands[i].score = cands[i].raw_bm25 * mult;
        }
    }

    qsort(cands, (size_t)n_cand, sizeof(RagHit), rag_hit_cmp_desc);

    /* Apply minimum relevance cutoff only when n_docs >= 64 */
    int apply_gate = (idx->n_docs >= 64) ? 1 : 0;
    float best_score = cands[0].score;
    int kept = 0;
    for (int i = 0; i < n_cand && kept < max_hits; i++) {
        if (apply_gate) {
            const RagHit* ch = &cands[i];
            if (ch->score < 28.0f) continue;
            int cov_ok = 0;
            if (n_q == 1) {
                cov_ok = (n_oov == 0 && ch->matched_cnt >= 1);
            } else if (n_q == 2) {
                cov_ok = (ch->cov >= 0.55f || (ch->title_prec >= 0.90f && n_oov == 0));
            } else {
                cov_ok = ((ch->cov >= 0.42f && ch->matched_cnt >= 2) ||
                          (ch->title_prec >= 0.75f && ch->cov >= 0.35f && n_oov == 0 && ch->matched_cnt >= 2));
            }
            if (!cov_ok) continue;
            if (kept > 0 && ch->score < 0.32f * best_score) continue;
        }
        out_hits[kept++] = cands[i];
    }
    *out_n_hits = kept;
    return kept;
}

static void rag_trim_span(char* s) {
    size_t len = strlen(s);
    while (len > 0u && (s[len - 1u] == ' ' || s[len - 1u] == '\t' || s[len - 1u] == '\r' ||
                        s[len - 1u] == '\n' || s[len - 1u] == '?' || s[len - 1u] == '.' ||
                        s[len - 1u] == '!' || s[len - 1u] == ',' || s[len - 1u] == ':' ||
                        s[len - 1u] == ';')) {
        s[--len] = '\0';
    }
    size_t start = 0u;
    while (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n') start++;
    if (start > 0u) memmove(s, s + start, len - start + 1u);
}

static void rag_strip_prefix(char* s, const char* const* prefs, size_t n_prefs) {
    int changed = 1;
    while (changed) {
        changed = 0;
        rag_trim_span(s);
        size_t sl = strlen(s);
        for (size_t i = 0u; i < n_prefs; i++) {
            size_t pl = strlen(prefs[i]);
            if (sl > pl && memcmp(s, prefs[i], pl) == 0) {
                memmove(s, s + pl, sl - pl + 1u);
                changed = 1;
                break;
            }
        }
    }
    rag_trim_span(s);
}

static int rag_count_words(const char* s) {
    int cnt = 0;
    int in_w = 0;
    for (size_t i = 0u; s[i]; i++) {
        int is_sp = (s[i] == ' ' || s[i] == '\t');
        if (!is_sp && !in_w) { cnt++; in_w = 1; }
        else if (is_sp) in_w = 0;
    }
    return cnt;
}

static const char* rag_word_ptr(const char* s, int word_idx) {
    int cnt = 0;
    int in_w = 0;
    for (size_t i = 0u; s[i]; i++) {
        int is_sp = (s[i] == ' ' || s[i] == '\t');
        if (!is_sp && !in_w) {
            if (cnt == word_idx) return s + i;
            cnt++;
            in_w = 1;
        } else if (is_sp) {
            in_w = 0;
        }
    }
    return NULL;
}

static int rag_split_comparison(const char* query, char* qa, size_t qa_cap, char* qb, size_t qb_cap) {
    char low[512];
    size_t qlen = strlen(query);
    if (qlen >= sizeof(low)) qlen = sizeof(low) - 1u;
    for (size_t i = 0u; i < qlen; i++) {
        unsigned char c = (unsigned char)query[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
        low[i] = (char)c;
    }
    low[qlen] = '\0';
    rag_trim_span(low);

    char left[256] = {0};
    char right[256] = {0};
    int matched = 0;

    static const char* const VS_SEPS[] = { " versus ", " vs. ", " vs " };
    for (size_t i = 0u; i < sizeof(VS_SEPS) / sizeof(VS_SEPS[0]); i++) {
        const char* p = strstr(low, VS_SEPS[i]);
        if (p) {
            size_t ll = (size_t)(p - low);
            if (ll >= sizeof(left)) ll = sizeof(left) - 1u;
            memcpy(left, low, ll);
            left[ll] = '\0';
            const char* rp = p + strlen(VS_SEPS[i]);
            snprintf(right, sizeof(right), "%s", rp);
            matched = 1;
            break;
        }
    }
    if (!matched) {
        const char* bp = strstr(low, " between ");
        if (bp) {
            const char* a0 = bp + strlen(" between ");
            const char* ap = strstr(a0, " and ");
            if (ap && ap > a0) {
                size_t ll = (size_t)(ap - a0);
                if (ll >= sizeof(left)) ll = sizeof(left) - 1u;
                memcpy(left, a0, ll);
                left[ll] = '\0';
                snprintf(right, sizeof(right), "%s", ap + strlen(" and "));
                matched = 1;
            }
        }
    }
    if (!matched) {
        const char* cp = strstr(low, "compare ");
        if (cp) {
            const char* a0 = cp + strlen("compare ");
            const char* ap = strstr(a0, " and ");
            size_t slen = 5u;
            if (!ap) { ap = strstr(a0, " with "); slen = 6u; }
            if (!ap) { ap = strstr(a0, " to "); slen = 4u; }
            if (ap && ap > a0) {
                size_t ll = (size_t)(ap - a0);
                if (ll >= sizeof(left)) ll = sizeof(left) - 1u;
                memcpy(left, a0, ll);
                left[ll] = '\0';
                snprintf(right, sizeof(right), "%s", ap + slen);
                matched = 1;
            }
        }
    }
    if (!matched) return 0;

    static const char* const PREAMBLES[] = {
        "what are the main differences between ",
        "what are the differences between ",
        "what is the difference between ",
        "differences between ",
        "difference between ",
        "what is the ",
        "what are ",
        "what is ",
        "explain the ",
        "explain ",
        "describe the ",
        "describe ",
        "compare ",
        "versus ",
        "the ",
        "a ",
        "an "
    };
    static const char* const ARTICLES[] = { "the ", "a ", "an " };
    rag_strip_prefix(left, PREAMBLES, sizeof(PREAMBLES) / sizeof(PREAMBLES[0]));
    rag_strip_prefix(right, ARTICLES, sizeof(ARTICLES) / sizeof(ARTICLES[0]));
    if (!left[0] || !right[0] || strcmp(left, right) == 0) return 0;

    /* Shared trailing context propagation (e.g., "x86" + "arm microarchitectures",
     * "type 1" + "type 2 diabetes") */
    int nw_l = rag_count_words(left);
    int nw_r = rag_count_words(right);
    if (nw_l >= 1 && nw_l <= 3 && nw_r > nw_l && nw_r <= nw_l + 3) {
        const char* tail = rag_word_ptr(right, nw_l);
        if (tail && tail[0]) {
            snprintf(qa, qa_cap, "%s %s", left, tail);
        } else {
            snprintf(qa, qa_cap, "%s", left);
        }
    } else {
        snprintf(qa, qa_cap, "%s", left);
    }
    snprintf(qb, qb_cap, "%s", right);
    rag_trim_span(qa);
    rag_trim_span(qb);
    return (qa[0] && qb[0] && strcmp(qa, qb) != 0) ? 1 : 0;
}

static int rag_contains_doc(const int32_t* ids, int n, int32_t d) {
    for (int i = 0; i < n; i++) {
        if (ids[i] == d) return 1;
    }
    return 0;
}

static int rag_render_docs(const SilRagIndex* idx, const int32_t* best_ids, int n_win,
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

    int written = 0;
    size_t pos = 0u;
    for (int k = 0; k < n_win; k++) {
        int32_t bd = best_ids[k];
        const char* doc = idx->arena + idx->doc_off[bd];
        size_t dlen = (size_t)idx->doc_len[bd];
        if (written > 0 && pos + 2u < out_cap) out_buf[pos++] = '\n';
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
    return written;
}

int sil_rag_query(const SilRagIndex* idx, const char* query, int top_k, char* out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    if (!idx || !query || idx->n_docs <= 0 || top_k <= 0) return 0;
    if (top_k > 8) top_k = 8;

    int32_t best_ids[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int n_win = 0;
    char qa[256], qb[256];

    if (top_k >= 2 && rag_split_comparison(query, qa, sizeof(qa), qb, sizeof(qb))) {
        RagHit hf[8], ha[8], hb[8];
        int nf = 0, na = 0, nb = 0;
        rag_score_candidates(idx, query, hf, 8, &nf);
        rag_score_candidates(idx, qa, ha, 8, &na);
        rag_score_candidates(idx, qb, hb, 8, &nb);

        /* Check if full[0] is a true joint comparison doc (in both qa top-3 and qb top-3) */
        if (nf > 0) {
            int in_a = 0, in_b = 0;
            for (int i = 0; i < na && i < 3; i++) if (ha[i].doc_id == hf[0].doc_id) { in_a = 1; break; }
            for (int i = 0; i < nb && i < 3; i++) if (hb[i].doc_id == hf[0].doc_id) { in_b = 1; break; }
            if (in_a && in_b) {
                best_ids[n_win++] = hf[0].doc_id;
            }
        }
        /* Guarantee representation for Side A and Side B */
        if (n_win < top_k && na > 0 && !rag_contains_doc(best_ids, n_win, ha[0].doc_id)) {
            best_ids[n_win++] = ha[0].doc_id;
        }
        if (n_win < top_k && nb > 0 && !rag_contains_doc(best_ids, n_win, hb[0].doc_id)) {
            best_ids[n_win++] = hb[0].doc_id;
        }
        /* Fill remaining slots from full, qa, qb in descending score order */
        RagHit pool[24];
        int np = 0;
        for (int i = 0; i < nf && np < 24; i++) pool[np++] = hf[i];
        for (int i = 0; i < na && np < 24; i++) pool[np++] = ha[i];
        for (int i = 0; i < nb && np < 24; i++) pool[np++] = hb[i];
        if (np > 1) qsort(pool, (size_t)np, sizeof(RagHit), rag_hit_cmp_desc);
        for (int i = 0; i < np && n_win < top_k; i++) {
            if (!rag_contains_doc(best_ids, n_win, pool[i].doc_id)) {
                best_ids[n_win++] = pool[i].doc_id;
            }
        }
    } else {
        RagHit hf[8];
        int nf = 0;
        rag_score_candidates(idx, query, hf, top_k, &nf);
        for (int i = 0; i < nf && n_win < top_k; i++) {
            best_ids[n_win++] = hf[i].doc_id;
        }
    }

    return rag_render_docs(idx, best_ids, n_win, out_buf, out_cap);
}
