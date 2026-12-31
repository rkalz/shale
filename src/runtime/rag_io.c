#include "runtime/rag_internal.h"
#include "runtime/rag_ivf.h"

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

static int rag_write_sec(FILE* f, uint64_t off, const void* data, uint64_t sz, uint64_t* pos_io) {
    if (rag_write_zeros(f, off - *pos_io) != 0) return -1;
    *pos_io = off;
    if (sz > 0ULL && fwrite(data, 1, (size_t)sz, f) != (size_t)sz) return -1;
    *pos_io += sz;
    return 0;
}

static int rag_check_section(uint64_t off, uint64_t size, uint64_t expected_off, uint64_t total) {
    if ((off & 7ULL) != 0ULL) return 0;
    if (off != expected_off) return 0;
    if (size > total || off > total - size) return 0;
    return 1;
}

static SilRagIndex* rag_bind_flat(const uint8_t* base, uint64_t fsz, int is_mmap,
                                  const SilMmapFile* mf, uint8_t* slab, uint32_t ver) {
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

    SilRagV2Ext ext;
    memset(&ext, 0, sizeof(ext));
    if (ver == SIL_RAG_VERSION_V2) {
        if (!rag_check_section(cur, sizeof(ext), cur, fsz)) return NULL;
        memcpy(&ext, base + cur, sizeof(ext));
        cur = rag_align8(cur + sizeof(ext));
        if (ext.vec_dim == 0u || (ext.vec_dim & 63u) != 0u) return NULL;
        if (ext.vec_flags & SIL_RAG_VEC_HAS_BIN) {
            uint64_t sz_b = (uint64_t)hdr.n_docs * (uint64_t)(ext.vec_dim >> 6) * sizeof(uint64_t);
            if (!rag_check_section(ext.off_bin_vecs, sz_b, cur, fsz)) return NULL;
            cur = rag_align8(cur + sz_b);
        }
        if (ext.vec_flags & SIL_RAG_VEC_HAS_INT8) {
            uint64_t sz_q = (uint64_t)hdr.n_docs * (uint64_t)ext.vec_dim * sizeof(int8_t);
            uint64_t sz_s = (uint64_t)hdr.n_docs * sizeof(float);
            if (!rag_check_section(ext.off_int8_vecs, sz_q, cur, fsz)) return NULL;
            cur = rag_align8(cur + sz_q);
            if (!rag_check_section(ext.off_int8_scales, sz_s, cur, fsz)) return NULL;
            cur = rag_align8(cur + sz_s);
        }
        if (ext.vec_flags & SIL_RAG_VEC_HAS_IVF) {
            SilRagIvfExt ivf;
            if (!rag_check_section(cur, sizeof(ivf), cur, fsz)) return NULL;
            memcpy(&ivf, base + cur, sizeof(ivf));
            cur = rag_align8(cur + sizeof(ivf));
            if (ivf.n_lists == 0u || ivf.n_words != (ext.vec_dim >> 6)) return NULL;
            uint64_t sz_c = (uint64_t)ivf.n_lists * ivf.n_words * sizeof(uint64_t);
            uint64_t sz_o = (uint64_t)(ivf.n_lists + 1u) * sizeof(uint32_t);
            uint64_t sz_i = (uint64_t)hdr.n_docs * sizeof(int32_t);
            uint64_t sz_b = (uint64_t)hdr.n_docs * ivf.n_words * sizeof(uint64_t);
            if (!rag_check_section(ivf.off_centroids, sz_c, cur, fsz)) return NULL;
            cur = rag_align8(cur + sz_c);
            if (!rag_check_section(ivf.off_list_off, sz_o, cur, fsz)) return NULL;
            cur = rag_align8(cur + sz_o);
            if (!rag_check_section(ivf.off_list_ids, sz_i, cur, fsz)) return NULL;
            cur = rag_align8(cur + sz_i);
            if (!rag_check_section(ivf.off_list_bins, sz_b, cur, fsz)) return NULL;
            cur = rag_align8(cur + sz_b);
        }
    }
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
    if (ver == SIL_RAG_VERSION_V2) {
        idx->vec_dim   = ext.vec_dim;
        idx->vec_flags = ext.vec_flags;
        idx->rrf_k     = (ext.rrf_k > 0u) ? ext.rrf_k : 60u;
        if (ext.vec_flags & SIL_RAG_VEC_HAS_BIN)
            idx->bin_vecs = (const uint64_t*)(const void*)(base + ext.off_bin_vecs);
        if (ext.vec_flags & SIL_RAG_VEC_HAS_INT8) {
            idx->int8_vecs   = (const int8_t*)(const void*)(base + ext.off_int8_vecs);
            idx->int8_scales = (const float*)(const void*)(base + ext.off_int8_scales);
        }
    }
    idx->is_mmap      = is_mmap;
    if (is_mmap && mf) idx->mf = *mf;
    idx->slab         = slab;
    return idx;
}

SilRagIndex* rag_bind_buffer(const uint8_t* base, uint64_t fsz, int is_mmap,
                                    const SilMmapFile* mf, uint8_t* slab) {
    if (!base || fsz < 128u) return NULL;
    uint32_t magic = 0u, ver = 0u;
    memcpy(&magic, base, sizeof(magic));
    memcpy(&ver, base + 4, sizeof(ver));
    if (magic != SIL_RAG_MAGIC) return NULL;
    if (ver == SIL_RAG_VERSION || ver == SIL_RAG_VERSION_V2)
        return rag_bind_flat(base, fsz, is_mmap, mf, slab, ver);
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

int rag_write_v1_or_v2_ex(const SilRagIndex* idx, const char* path,
                          const float* doc_vecs, int dim, int store_int8, uint32_t rrf_k, int build_ivf) {
    if (!idx || !path || !path[0] || idx->n_docs <= 0) return -1;
    if (idx->fmt != RAG_FMT_MEM) return -1;
    if (sizeof(SilRagHeader) != 128u || sizeof(RagTermDisk) != 24u || sizeof(RagFence) != 8u) return -1;
    int is_v2 = (doc_vecs != NULL && dim > 0 && (dim & 63) == 0);
    if (doc_vecs != NULL && !is_v2) return -1;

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
    hdr.version      = is_v2 ? SIL_RAG_VERSION_V2 : SIL_RAG_VERSION;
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
    SilRagV2Ext ext;
    memset(&ext, 0, sizeof(ext));
    uint64_t off_ext = 0ULL, sz_b = 0ULL, sz_q = 0ULL, sz_s = 0ULL;
    SilRagIvfExt ivf_ext;
    memset(&ivf_ext, 0, sizeof(ivf_ext));
    SilRagIvfIndex ivf_idx;
    memset(&ivf_idx, 0, sizeof(ivf_idx));
    uint64_t* bbuf_pre = NULL;
    int do_ivf = (is_v2 && build_ivf && idx->n_docs >= 16);
    if (is_v2) {
        ext.vec_dim = (uint32_t)dim;
        ext.vec_flags = SIL_RAG_VEC_HAS_BIN | (store_int8 ? SIL_RAG_VEC_HAS_INT8 : 0u) | (do_ivf ? SIL_RAG_VEC_HAS_IVF : 0u);
        ext.rrf_k = (rrf_k > 0u) ? rrf_k : 60u;
        off_ext = cur; cur = rag_align8(cur + sizeof(ext));
        sz_b = (uint64_t)idx->n_docs * (uint64_t)(dim >> 6) * sizeof(uint64_t);
        ext.off_bin_vecs = cur; cur = rag_align8(cur + sz_b);
        if (store_int8) {
            sz_q = (uint64_t)idx->n_docs * (uint64_t)dim * sizeof(int8_t);
            sz_s = (uint64_t)idx->n_docs * sizeof(float);
            ext.off_int8_vecs = cur; cur = rag_align8(cur + sz_q);
            ext.off_int8_scales = cur; cur = rag_align8(cur + sz_s);
        }
        if (do_ivf) {
            bbuf_pre = (uint64_t*)malloc((size_t)sz_b);
            if (!bbuf_pre) { free(dl16); free(tv); free(fv); free(kp_sorted); free(pbuf); return -1; }
            for (int32_t d = 0; d < idx->n_docs; d++)
                sil_rag_quantize_bin(doc_vecs + (size_t)d * (size_t)dim, dim, bbuf_pre + (size_t)d * (size_t)(dim >> 6));
            if (sil_rag_ivf_build(idx->n_docs, dim, bbuf_pre, 8, &ivf_idx) != 0) {
                free(bbuf_pre); free(dl16); free(tv); free(fv); free(kp_sorted); free(pbuf); return -1;
            }
            uint64_t ivf_end = cur;
            sil_rag_ivf_plan(&ivf_idx, idx->n_docs, cur, &ivf_ext, &ivf_end);
            cur = ivf_end;
        }
    }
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

    int err = (fwrite(&hdr, 1, sizeof(hdr), f) != sizeof(hdr));
    uint64_t pos = (uint64_t)sizeof(hdr);
    if (!err) err |= (rag_write_sec(f, hdr.off_doc_off, idx->doc_off, sz_doc_off, &pos) != 0);
    if (!err) err |= (rag_write_sec(f, hdr.off_doc_len, idx->doc_len, sz_doc_len, &pos) != 0);
    if (!err) err |= (rag_write_sec(f, hdr.off_doc_dl, dl16, sz_doc_dl, &pos) != 0);
    if (!err) err |= (rag_write_sec(f, hdr.off_terms, tv, sz_terms, &pos) != 0);
    if (!err) err |= (rag_write_sec(f, hdr.off_fences, fv, sz_fences, &pos) != 0);
    if (!err) err |= (rag_write_sec(f, hdr.off_key_pool, kp_sorted, sz_key_pool, &pos) != 0);
    if (!err) err |= (rag_write_sec(f, hdr.off_posts, pbuf, sz_posts, &pos) != 0);
    if (!err) err |= (rag_write_sec(f, hdr.off_arena, idx->arena, sz_arena, &pos) != 0);

    if (!err && is_v2) {
        uint64_t* bbuf = bbuf_pre ? bbuf_pre : (uint64_t*)malloc((size_t)sz_b);
        int8_t* qbuf = store_int8 ? (int8_t*)malloc((size_t)sz_q) : NULL;
        float* sbuf = store_int8 ? (float*)malloc((size_t)sz_s) : NULL;
        if (!bbuf || (store_int8 && (!qbuf || !sbuf))) err = 1;
        for (int32_t d = 0; !err && d < idx->n_docs; d++) {
            const float* v = doc_vecs + (size_t)d * (size_t)dim;
            if (!bbuf_pre) sil_rag_quantize_bin(v, dim, bbuf + (size_t)d * (size_t)(dim >> 6));
            if (store_int8) sil_rag_quantize_int8(v, dim, qbuf + (size_t)d * (size_t)dim, &sbuf[d]);
        }
        if (!err) err |= (rag_write_sec(f, off_ext, &ext, sizeof(ext), &pos) != 0);
        if (!err) err |= (rag_write_sec(f, ext.off_bin_vecs, bbuf, sz_b, &pos) != 0);
        if (!err && store_int8) {
            err |= (rag_write_sec(f, ext.off_int8_vecs, qbuf, sz_q, &pos) != 0);
            err |= (rag_write_sec(f, ext.off_int8_scales, sbuf, sz_s, &pos) != 0);
        }
        if (!err && do_ivf) {
            uint64_t ivf_start = rag_align8(pos);
            if (rag_write_zeros(f, ivf_start - pos) != 0) err = 1;
            pos = ivf_start;
            if (sil_rag_ivf_write(f, &ivf_idx, idx->n_docs, &ivf_ext, &pos) != 0) err = 1;
        }
        if (!bbuf_pre) free(bbuf);
        free(qbuf); free(sbuf);
    }
    free(bbuf_pre);
    sil_rag_ivf_free(&ivf_idx);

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

int rag_write_v1_or_v2(const SilRagIndex* idx, const char* path,
                       const float* doc_vecs, int dim, int store_int8, uint32_t rrf_k) {
    return rag_write_v1_or_v2_ex(idx, path, doc_vecs, dim, store_int8, rrf_k, 0);
}

int sil_rag_save(const SilRagIndex* idx, const char* path) {
    return rag_write_v1_or_v2_ex(idx, path, NULL, 0, 0, 60u, 0);
}

int sil_rag_save_v2(const SilRagIndex* idx, const char* path,
                    const float* doc_vecs, int dim, int store_int8, uint32_t rrf_k) {
    return rag_write_v1_or_v2_ex(idx, path, doc_vecs, dim, store_int8, rrf_k, 0);
}

