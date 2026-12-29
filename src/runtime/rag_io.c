#include "runtime/rag_internal.h"

size_t uleb128_encode(uint32_t v, uint8_t* out) {
    size_t n = 0;
    do {
        uint8_t byte = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v != 0u) byte |= 0x80u;
        out[n++] = byte;
    } while (v != 0u);
    return n;
}

uint32_t uleb128_decode(const uint8_t* buf, size_t buf_len, size_t* pos_io) {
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

int rag_fseek64(FILE* f, uint64_t off) {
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

int sil_rag_query_tsv(const char* index_path, const char* in_tsv, const char* out_tsv, int top_k) {
    if (!index_path || !in_tsv || !out_tsv || top_k < 1) return -1;
    SilRagIndex* idx = sil_rag_load(index_path);
    if (!idx) {
        fprintf(stderr, "[RAG] Failed to load index: %s\n", index_path);
        return -1;
    }
    FILE* fin = fopen(in_tsv, "rb");
    if (!fin) {
        fprintf(stderr, "[RAG] Failed to open input TSV: %s\n", in_tsv);
        sil_rag_free(idx);
        return -1;
    }
    FILE* fout = fopen(out_tsv, "wb");
    if (!fout) {
        fprintf(stderr, "[RAG] Failed to open output TSV: %s\n", out_tsv);
        fclose(fin);
        sil_rag_free(idx);
        return -1;
    }
    char line[16384];
    char ctx[4096];
    int rows = 0;
    while (fgets(line, (int)sizeof(line), fin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        char* tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        const char* id = line;
        const char* query = tab + 1;
        int hits = 0;
        ctx[0] = '\0';
        if (!sil_rag_should_skip_query(query)) {
            hits = sil_rag_query(idx, query, top_k, ctx, sizeof(ctx));
        }
        fprintf(fout, "%s\t%d\t", id, hits);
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
    sil_rag_free(idx);
    if (ferr) return -1;
    printf("[RAG] Queried %d rows from %s -> %s (top-k=%d)\n", rows, in_tsv, out_tsv, top_k);
    return 0;
}

