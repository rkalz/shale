#include "runtime/rag_internal.h"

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

int32_t rag_find_term(const SilRagIndex* idx, const char* tok, size_t len, uint64_t h) {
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

int32_t rag_find_term_flat(const SilRagIndex* idx, const char* tok, size_t len) {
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

int rag_append_file(const char* path, char** buf_io, size_t* len_io, size_t* cap_io, int add_sep) {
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

int sil_rag_get_doc_text(const SilRagIndex* idx, int32_t doc_id, char* out, size_t cap) {
    if (!idx || !out || cap <= 1u || doc_id < 0 || doc_id >= idx->n_docs || !idx->arena) return -1;
    size_t dlen = (size_t)idx->doc_len[doc_id];
    size_t take = (dlen < cap - 1u) ? dlen : (cap - 1u);
    if (take > 0u) memcpy(out, idx->arena + idx->doc_off[doc_id], take);
    out[take] = '\0';
    return (int)take;
}

