#include "runtime/rag.h"
#include "core/platform.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIL_RAG_MAGIC   0x47524C53u /* "SLRG" */
#define SIL_RAG_VERSION 1u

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

struct SilRagIndex {
    char*       arena;
    size_t      arena_len;
    uint64_t*   doc_off;
    uint32_t*   doc_len;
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
    idx->arena = (char*)malloc(len + 2u);
    if (!idx->arena) { free(idx); return NULL; }

    size_t clen = 0;
    const char* eot = "<|endoftext|>";
    const size_t eot_len = 13u;
    for (size_t i = 0; i < len; i++) {
        if (buf[i] == '\r' || buf[i] == '\0') continue;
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

static SilRagIndex* rag_bind_buffer(const uint8_t* base, uint64_t fsz, int is_mmap,
                                    const SilMmapFile* mf, uint8_t* slab) {
    if (!base || fsz < sizeof(SilRagHeader)) return NULL;
    SilRagHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.magic != SIL_RAG_MAGIC || hdr.version != SIL_RAG_VERSION) return NULL;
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

int sil_rag_save(const SilRagIndex* idx, const char* path) {
    if (!idx || !path || !path[0] || idx->n_docs <= 0 || idx->htab_cap <= 0) return -1;
    if (sizeof(SilRagHeader) != 128u || sizeof(RagTerm) != 32u || sizeof(RagPosting) != 12u) return -1;

    SilRagHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic        = SIL_RAG_MAGIC;
    hdr.version      = SIL_RAG_VERSION;
    hdr.htab_cap     = idx->htab_cap;
    hdr.n_docs       = idx->n_docs;
    hdr.n_terms      = idx->n_terms;
    hdr.n_posts      = idx->n_posts;
    hdr.avgdl        = idx->avgdl;
    hdr.arena_len    = (uint64_t)idx->arena_len;
    hdr.key_pool_len = (uint64_t)idx->key_pool_len;

    uint64_t sz_doc_off  = (uint64_t)idx->n_docs * sizeof(uint64_t);
    uint64_t sz_doc_len  = (uint64_t)idx->n_docs * sizeof(uint32_t);
    uint64_t sz_doc_dl   = (uint64_t)idx->n_docs * sizeof(int32_t);
    uint64_t sz_terms    = (uint64_t)idx->n_terms * sizeof(RagTerm);
    uint64_t sz_htab     = (uint64_t)idx->htab_cap * sizeof(int32_t);
    uint64_t sz_key_pool = (uint64_t)idx->key_pool_len;
    uint64_t sz_posts    = (uint64_t)idx->n_posts * sizeof(RagPosting);
    uint64_t sz_arena    = (uint64_t)idx->arena_len;

    uint64_t cur = rag_align8((uint64_t)sizeof(hdr));
    hdr.off_doc_off  = cur; cur = rag_align8(cur + sz_doc_off);
    hdr.off_doc_len  = cur; cur = rag_align8(cur + sz_doc_len);
    hdr.off_doc_dl   = cur; cur = rag_align8(cur + sz_doc_dl);
    hdr.off_terms    = cur; cur = rag_align8(cur + sz_terms);
    hdr.off_htab     = cur; cur = rag_align8(cur + sz_htab);
    hdr.off_key_pool = cur; cur = rag_align8(cur + sz_key_pool);
    hdr.off_posts    = cur; cur = rag_align8(cur + sz_posts);
    hdr.off_arena    = cur; cur = rag_align8(cur + sz_arena);
    hdr.total_bytes  = cur;

    size_t plen = strlen(path);
    char* tmp_path = (char*)malloc(plen + 8u);
    if (!tmp_path) return -1;
    snprintf(tmp_path, plen + 8u, "%s.tmp", path);

    FILE* f = fopen(tmp_path, "wb");
    if (!f) { free(tmp_path); return -1; }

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
    if (!err && sz_doc_dl > 0 && fwrite(idx->doc_dl, 1, (size_t)sz_doc_dl, f) != (size_t)sz_doc_dl) err = 1;
    pos += sz_doc_dl;

    if (!err && rag_write_zeros(f, hdr.off_terms - pos) != 0) err = 1;
    pos = hdr.off_terms;
    if (!err && sz_terms > 0 && fwrite(idx->terms, 1, (size_t)sz_terms, f) != (size_t)sz_terms) err = 1;
    pos += sz_terms;

    if (!err && rag_write_zeros(f, hdr.off_htab - pos) != 0) err = 1;
    pos = hdr.off_htab;
    if (!err && sz_htab > 0 && fwrite(idx->htab, 1, (size_t)sz_htab, f) != (size_t)sz_htab) err = 1;
    pos += sz_htab;

    if (!err && rag_write_zeros(f, hdr.off_key_pool - pos) != 0) err = 1;
    pos = hdr.off_key_pool;
    if (!err && sz_key_pool > 0 && fwrite(idx->key_pool, 1, (size_t)sz_key_pool, f) != (size_t)sz_key_pool) err = 1;
    pos += sz_key_pool;

    if (!err && rag_write_zeros(f, hdr.off_posts - pos) != 0) err = 1;
    pos = hdr.off_posts;
    if (!err && sz_posts > 0 && fwrite(idx->posts, 1, (size_t)sz_posts, f) != (size_t)sz_posts) err = 1;
    pos += sz_posts;

    if (!err && rag_write_zeros(f, hdr.off_arena - pos) != 0) err = 1;
    pos = hdr.off_arena;
    if (!err && sz_arena > 0 && fwrite(idx->arena, 1, (size_t)sz_arena, f) != (size_t)sz_arena) err = 1;
    pos += sz_arena;

    if (!err && rag_write_zeros(f, hdr.total_bytes - pos) != 0) err = 1;
    if (fflush(f) != 0) err = 1;
    if (fclose(f) != 0) err = 1;

    if (err || sil_atomic_replace_file(tmp_path, path) != 0) {
        remove(tmp_path);
        free(tmp_path);
        return -1;
    }
    free(tmp_path);
    return 0;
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
    /* Portable fallback (non-mmap platforms) */
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz < (long)sizeof(SilRagHeader)) { fclose(f); return NULL; }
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

    /* If literal filename containing a comma exists on disk, load it directly */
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
