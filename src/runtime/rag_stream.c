#include "runtime/rag_internal.h"

int rag_fseek64(FILE* f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (long long)off, SEEK_SET);
#elif !defined(__STRICT_ANSI__) || defined(_POSIX_C_SOURCE) || defined(_GNU_SOURCE)
    return fseeko(f, (off_t)off, SEEK_SET);
#else
    return fseek(f, (long)off, SEEK_SET);
#endif
}

static int64_t rag_file_size64(FILE* f) {
#if defined(_WIN32)
    if (_fseeki64(f, 0LL, SEEK_END) != 0) return -1;
    int64_t sz = (int64_t)_ftelli64(f);
    _fseeki64(f, 0LL, SEEK_SET);
    return sz;
#elif !defined(__STRICT_ANSI__) || defined(_POSIX_C_SOURCE) || defined(_GNU_SOURCE)
    if (fseeko(f, 0, SEEK_END) != 0) return -1;
    int64_t sz = (int64_t)ftello(f);
    fseeko(f, 0, SEEK_SET);
    return sz;
#else
    if (fseek(f, 0, SEEK_END) != 0) return -1;
    int64_t sz = (int64_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    return sz;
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
    int64_t fsz = rag_file_size64(f);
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

