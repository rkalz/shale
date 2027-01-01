#include "runtime/rag_internal.h"
#include "runtime/rag_ivf.h"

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
        hdr.magic != SIL_RAG_MAGIC || (hdr.version != SIL_RAG_VERSION && hdr.version != SIL_RAG_VERSION_V2) ||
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
    if (hdr.version == SIL_RAG_VERSION_V2) {
        uint64_t v1_end = ((hdr.off_arena + hdr.arena_len) + 7ULL) & ~7ULL;
        SilRagV2Ext ext;
        if (rag_fseek64(f, v1_end) == 0 && fread(&ext, 1, sizeof(ext), f) == sizeof(ext) &&
            ext.vec_dim > 0u && (ext.vec_dim & 63u) == 0u && ext.off_bin_vecs > 0ULL) {
            idx->vec_dim = ext.vec_dim;
            idx->vec_flags = ext.vec_flags;
            idx->rrf_k = (ext.rrf_k > 0u) ? ext.rrf_k : 60u;
            idx->off_bin_vecs = ext.off_bin_vecs;
            idx->off_int8_vecs = ext.off_int8_vecs;
            idx->off_int8_scales = ext.off_int8_scales;
            if (ext.vec_flags & SIL_RAG_VEC_HAS_IVF) {
                uint64_t ivf_off = (ext.vec_flags & SIL_RAG_VEC_HAS_INT8)
                    ? ((ext.off_int8_scales + (uint64_t)hdr.n_docs * sizeof(float) + 7ULL) & ~7ULL)
                    : ((ext.off_bin_vecs + (uint64_t)hdr.n_docs * (uint64_t)(ext.vec_dim >> 6) * sizeof(uint64_t) + 7ULL) & ~7ULL);
                SilRagIvfExt ivf;
                if (rag_fseek64(f, ivf_off) == 0 && fread(&ivf, 1, sizeof(ivf), f) == sizeof(ivf) &&
                    ivf.n_lists > 0u && ivf.n_words == (ext.vec_dim >> 6)) {
                    idx->ivf_n_lists = ivf.n_lists; idx->ivf_n_words = ivf.n_words;
                    idx->off_ivf_centroids = ivf.off_centroids; idx->off_ivf_list_off = ivf.off_list_off;
                    idx->off_ivf_list_ids = ivf.off_list_ids; idx->off_ivf_list_bins = ivf.off_list_bins;
                }
            }
        }
    }
    return idx;
}

static int rag_stream_linear_coarse(FILE* fp, uint64_t off_bin, int32_t n_docs, int dim,
                                    int n_words, const uint64_t* q_bin, uint64_t* cbuf,
                                    size_t chunk_docs, int coarse_k, SilRagRankItem* cands) {
    if (rag_fseek64(fp, off_bin) != 0) return 0;
    size_t row_b = (size_t)n_words * sizeof(uint64_t);
    int n_cand = 0, worst_i = 0; uint32_t worst_dist = 0u;
    for (int32_t base = 0; base < n_docs; base += (int32_t)chunk_docs) {
        size_t want = (size_t)(n_docs - base); if (want > chunk_docs) want = chunk_docs;
        if (fread(cbuf, row_b, want, fp) != want) break;
        for (size_t k = 0; k < want; k++) {
            uint32_t dist = 0u;
            const uint64_t* db = cbuf + k * (size_t)n_words;
            for (int w = 0; w < n_words; w++) dist += sil_rag_popcnt64(q_bin[w] ^ db[w]);
            if (n_cand == coarse_k && dist >= worst_dist) continue;
            float sc = (float)(dim - (int)dist);
            if (n_cand < coarse_k) {
                cands[n_cand].doc_id = base + (int32_t)k; cands[n_cand].score = sc;
                if (n_cand == 0 || dist > worst_dist) { worst_dist = dist; worst_i = n_cand; }
                n_cand++;
            } else {
                cands[worst_i].doc_id = base + (int32_t)k; cands[worst_i].score = sc;
                worst_dist = (uint32_t)(dim - (int)cands[0].score); worst_i = 0;
                for (int i = 1; i < coarse_k; i++) {
                    uint32_t di = (uint32_t)(dim - (int)cands[i].score);
                    if (di > worst_dist) { worst_dist = di; worst_i = i; }
                }
            }
        }
    }
    return n_cand;
}

static int rag_stream_read_cos_i8(const SilRagIndex* idx, int32_t doc_id, int dim,
                                  const int8_t* q_i8, float q_sc, int8_t* d_i8, float* out_cos) {
    float d_sc = 0.0f;
    if (doc_id < 0 || doc_id >= idx->n_docs ||
        rag_fseek64(idx->fp, idx->off_int8_vecs + (uint64_t)doc_id * (uint64_t)dim) != 0 ||
        fread(d_i8, 1, (size_t)dim, idx->fp) != (size_t)dim ||
        rag_fseek64(idx->fp, idx->off_int8_scales + (uint64_t)doc_id * sizeof(float)) != 0 ||
        fread(&d_sc, sizeof(float), 1, idx->fp) != 1) return 0;
    *out_cos = sil_rag_cos_i8(q_i8, q_sc, d_i8, d_sc, dim);
    return 1;
}

static int rag_stream_read_cos_bin(const SilRagIndex* idx, int32_t doc_id, int dim,
                                   const uint64_t* q_bin, uint64_t* tmp, float* out_cos) {
    size_t row_b = (size_t)(dim >> 6) * sizeof(uint64_t);
    if (doc_id < 0 || doc_id >= idx->n_docs ||
        rag_fseek64(idx->fp, idx->off_bin_vecs + (uint64_t)doc_id * row_b) != 0 ||
        fread(tmp, 1, row_b, idx->fp) != row_b) return 0;
    *out_cos = sil_rag_cos_bin(q_bin, tmp, dim);
    return 1;
}

/* Low-RAM streaming hybrid search: 256 KB chunked Hamming scan or IVF + on-demand int8/bin row seeks. */
int sil_rag_stream_hybrid_fuse(const SilRagIndex* idx, const float* q_vec,
                               const int32_t* bm_ids, const float* bm_sc, int nb,
                               float bm25_w, float alpha, float tau_rescue, float rescue_w,
                               float bm25_cos_floor, float dense_cos_floor,
                               uint32_t rrf_k, int use_rrf,
                               int out_k, int32_t* out_ids, float* out_scores) {
    if (!idx || !idx->fp || !q_vec || idx->vec_dim == 0u || idx->off_bin_vecs == 0ULL) return 0;
    const int dim = (int)idx->vec_dim, n_words = dim >> 6;
    const int has_i8 = ((idx->vec_flags & SIL_RAG_VEC_HAS_INT8) && idx->off_int8_vecs > 0ULL && idx->off_int8_scales > 0ULL);
    const int coarse_k = (idx->n_docs < 512) ? idx->n_docs : 512;
    const int nd_max = (idx->n_docs < 64) ? idx->n_docs : 64;
    const size_t row_b = (size_t)n_words * sizeof(uint64_t);
    int32_t dn_ids[64]; float dn_cos[64]; int nd = 0;
    uint64_t* q_bin = (uint64_t*)malloc(row_b);
    if (q_bin) sil_rag_quantize_bin(q_vec, dim, q_bin);

    if (alpha > 0.0f && q_bin) {
        const size_t chunk_docs = (262144u / row_b > 0u) ? (262144u / row_b) : 1u;
        uint64_t* cbuf = (uint64_t*)malloc(chunk_docs * row_b);
        SilRagRankItem* cands = (SilRagRankItem*)malloc((size_t)coarse_k * sizeof(SilRagRankItem));
        if (cbuf && cands) {
            int n_cand = 0;
            if (idx->ivf_n_lists > 0u && idx->off_ivf_centroids > 0ULL) {
                int n_probe = 16;
#if !defined(SIL_XBOX_UWP) && (!defined(WINAPI_FAMILY) || WINAPI_FAMILY == WINAPI_FAMILY_DESKTOP_APP)
                const char* ep = getenv("SIL_RAG_IVF_PROBE");
                if (ep && ep[0]) { int v = atoi(ep); if (v > 0) n_probe = v; }
#endif
                n_cand = sil_rag_ivf_stream_coarse(idx->fp, idx->ivf_n_lists, idx->ivf_n_words,
                    idx->off_ivf_centroids, idx->off_ivf_list_off, idx->off_ivf_list_ids,
                    idx->off_ivf_list_bins, q_bin, dim, n_probe, coarse_k, cands, NULL);
            } else {
                n_cand = rag_stream_linear_coarse(idx->fp, idx->off_bin_vecs, idx->n_docs, dim,
                                                  n_words, q_bin, cbuf, chunk_docs, coarse_k, cands);
            }
            if (has_i8 && n_cand > 0) {
                int8_t* q_i8 = (int8_t*)malloc((size_t)dim), *d_i8 = (int8_t*)malloc((size_t)dim);
                if (q_i8 && d_i8) {
                    float q_sc = 0.0f; sil_rag_quantize_int8(q_vec, dim, q_i8, &q_sc);
                    for (int i = 0; i < n_cand; i++) {
                        float cs = 0.0f;
                        cands[i].score = rag_stream_read_cos_i8(idx, cands[i].doc_id, dim, q_i8, q_sc, d_i8, &cs) ? cs : 0.0f;
                    }
                }
                free(q_i8); free(d_i8);
            }
            if (n_cand > 1) qsort(cands, (size_t)n_cand, sizeof(SilRagRankItem), sil_rag_rank_cmp_desc);
            nd = (n_cand < nd_max) ? n_cand : nd_max;
            for (int i = 0; i < nd; i++) {
                dn_ids[i] = cands[i].doc_id;
                dn_cos[i] = has_i8 ? cands[i].score : sil_rag_hamming_to_cos((uint32_t)(dim - (int)lrintf(cands[i].score)), dim);
            }
        }
        free(cbuf); free(cands);
    }
    if (use_rrf) { free(q_bin); return sil_rag_rrf_fuse_w(bm_ids, nb, dn_ids, nd, rrf_k, bm25_w, alpha, out_k, out_ids, out_scores); }
    float bm_cos[64]; memset(bm_cos, 0, sizeof(bm_cos));
    if (nb > 0 && alpha > 0.0f) {
        if (has_i8) {
            int8_t* q_i8 = (int8_t*)malloc((size_t)dim), *d_i8 = (int8_t*)malloc((size_t)dim);
            if (q_i8 && d_i8) {
                float q_sc = 0.0f; sil_rag_quantize_int8(q_vec, dim, q_i8, &q_sc);
                for (int i = 0; i < nb && i < 64; i++) (void)rag_stream_read_cos_i8(idx, bm_ids[i], dim, q_i8, q_sc, d_i8, &bm_cos[i]);
            }
            free(q_i8); free(d_i8);
        } else if (q_bin) {
            uint64_t* t_bin = (uint64_t*)malloc(row_b);
            if (t_bin) for (int i = 0; i < nb && i < 64; i++) (void)rag_stream_read_cos_bin(idx, bm_ids[i], dim, q_bin, t_bin, &bm_cos[i]);
            free(t_bin);
        }
    }
    free(q_bin);
    return sil_rag_score_fuse(bm_ids, bm_sc, bm_cos, nb, dn_ids, dn_cos, nd,
                              bm25_w, alpha, tau_rescue, rescue_w, bm25_cos_floor, dense_cos_floor, out_k, out_ids, out_scores);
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
    uint32_t m = 0u; size_t nr = fread(&m, 1, sizeof(m), f); fclose(f);
    return (nr == sizeof(m) && m == SIL_RAG_MAGIC) ? 1 : 0;
}
SilRagIndex* sil_rag_load(const char* path) {
    if (!path || !path[0]) return NULL;
    const char* comma = strchr(path, ',');
    if (comma == NULL) {
        if (rag_file_has_magic(path)) return sil_rag_load_mmap(path);
        char* buf = NULL; size_t blen = 0, bcap = 0;
        if (rag_append_file(path, &buf, &blen, &bcap, 0) != 0) { free(buf); return NULL; }
        SilRagIndex* idx = sil_rag_load_buffer(buf, blen); free(buf); return idx;
    }
    FILE* probe = fopen(path, "rb");
    if (probe) {
        fclose(probe);
        if (rag_file_has_magic(path)) return sil_rag_load_mmap(path);
        char* buf = NULL; size_t blen = 0, bcap = 0;
        if (rag_append_file(path, &buf, &blen, &bcap, 0) != 0) { free(buf); return NULL; }
        SilRagIndex* idx = sil_rag_load_buffer(buf, blen); free(buf); return idx;
    }
    char* buf = NULL; size_t blen = 0, bcap = 0; int n_files = 0;
    const char* p = path;
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        const char* end = strchr(p, ','), *seg_end = end ? end : (p + strlen(p));
        while (seg_end > p && (seg_end[-1] == ' ' || seg_end[-1] == '\t')) seg_end--;
        size_t plen = (size_t)(seg_end - p);
        if (plen > 0) {
            char* one = (char*)malloc(plen + 1u);
            if (!one) { free(buf); return NULL; }
            memcpy(one, p, plen); one[plen] = '\0';
            int rc = rag_append_file(one, &buf, &blen, &bcap, 1); free(one);
            if (rc != 0) { free(buf); return NULL; }
            n_files++;
        }
        if (!end) break;
        p = end + 1;
    }
    if (n_files == 0 || !buf || blen == 0) { free(buf); return NULL; }
    SilRagIndex* idx = sil_rag_load_buffer(buf, blen); free(buf); return idx;
}

int sil_rag_query_tsv(const char* index_path, const char* in_tsv, const char* out_tsv, int top_k) {
    if (!index_path || !in_tsv || !out_tsv || top_k < 1) return -1;
    SilRagIndex* idx = sil_rag_load(index_path);
    if (!idx) { fprintf(stderr, "[RAG] Failed to load index: %s\n", index_path); return -1; }
    FILE* fin = fopen(in_tsv, "rb");
    if (!fin) { fprintf(stderr, "[RAG] Failed to open input TSV: %s\n", in_tsv); sil_rag_free(idx); return -1; }
    FILE* fout = fopen(out_tsv, "wb");
    if (!fout) { fprintf(stderr, "[RAG] Failed to open output TSV: %s\n", out_tsv); fclose(fin); sil_rag_free(idx); return -1; }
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
    int ferr = ferror(fout); fclose(fin);
    if (fclose(fout) != 0) ferr = 1;
    sil_rag_free(idx); if (ferr) return -1;
    printf("[RAG] Queried %d rows from %s -> %s (top-k=%d)\n", rows, in_tsv, out_tsv, top_k);
    return 0;
}

static int rag_pad_zeros(FILE* f, uint64_t n) {
    static const uint8_t z[8] = {0};
    while (n > 0ULL) {
        size_t w = (n > 8ULL) ? 8u : (size_t)n;
        if (fwrite(z, 1, w, f) != w) return -1;
        n -= (uint64_t)w;
    }
    return 0;
}

int sil_rag_upgrade_v1_to_v2_ivf(const char* src_path, const char* dst_path,
                                 const uint64_t* bin_vecs, const int8_t* int8_vecs,
                                 const float* int8_scales, int dim, uint32_t rrf_k, int build_ivf) {
    if (!src_path || !src_path[0] || !dst_path || !dst_path[0] ||
        !bin_vecs || dim <= 0 || (dim & 63) != 0) return -1;
    FILE* fin = fopen(src_path, "rb");
    if (!fin) return -1;
    int64_t src_sz = rag_file_size64(fin);
    if (src_sz < (int64_t)sizeof(SilRagHeader)) { fclose(fin); return -2; }
    SilRagHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), fin) != sizeof(hdr) || hdr.magic != SIL_RAG_MAGIC) {
        fclose(fin);
        return -2;
    }
    if ((hdr.version != SIL_RAG_VERSION && hdr.version != SIL_RAG_VERSION_V2) ||
        hdr.n_docs <= 0 || hdr.arena_len == 0ULL) {
        fclose(fin);
        return -1;
    }
    uint64_t v1_end = ((hdr.off_arena + hdr.arena_len) + 7ULL) & ~7ULL;
    if (v1_end < sizeof(hdr) || v1_end > (uint64_t)src_sz) { fclose(fin); return -1; }

    int has_i8 = (int8_vecs != NULL && int8_scales != NULL) ? 1 : 0;
    int do_ivf = (build_ivf && hdr.n_docs >= 16) ? 1 : 0;
    SilRagV2Ext ext;
    memset(&ext, 0, sizeof(ext));
    ext.vec_dim = (uint32_t)dim;
    ext.vec_flags = SIL_RAG_VEC_HAS_BIN | (has_i8 ? SIL_RAG_VEC_HAS_INT8 : 0u) | (do_ivf ? SIL_RAG_VEC_HAS_IVF : 0u);
    ext.rrf_k = (rrf_k > 0u) ? rrf_k : 60u;
    uint64_t off_ext = v1_end;
    uint64_t cur = (off_ext + (uint64_t)sizeof(ext) + 7ULL) & ~7ULL;
    uint64_t sz_b = (uint64_t)hdr.n_docs * (uint64_t)(dim >> 6) * sizeof(uint64_t);
    uint64_t sz_q = has_i8 ? ((uint64_t)hdr.n_docs * (uint64_t)dim * sizeof(int8_t)) : 0ULL;
    uint64_t sz_s = has_i8 ? ((uint64_t)hdr.n_docs * sizeof(float)) : 0ULL;
    ext.off_bin_vecs = cur; cur = (cur + sz_b + 7ULL) & ~7ULL;
    if (has_i8) {
        ext.off_int8_vecs = cur; cur = (cur + sz_q + 7ULL) & ~7ULL;
        ext.off_int8_scales = cur; cur = (cur + sz_s + 7ULL) & ~7ULL;
    }
    SilRagIvfIndex ivf_idx; memset(&ivf_idx, 0, sizeof(ivf_idx));
    SilRagIvfExt ivf_ext; memset(&ivf_ext, 0, sizeof(ivf_ext));
    if (do_ivf) {
        if (sil_rag_ivf_build(hdr.n_docs, dim, bin_vecs, 8, &ivf_idx) != 0) { fclose(fin); return -1; }
        uint64_t ivf_end = cur;
        sil_rag_ivf_plan(&ivf_idx, hdr.n_docs, cur, &ivf_ext, &ivf_end);
        cur = ivf_end;
    }
    hdr.version = SIL_RAG_VERSION_V2;
    hdr.total_bytes = cur;

    size_t plen = strlen(dst_path);
    char* tmp = (char*)malloc(plen + 8u);
    uint8_t* cbuf = (uint8_t*)malloc(4u * 1024u * 1024u);
    if (!tmp || !cbuf) { free(tmp); free(cbuf); fclose(fin); return -1; }
    snprintf(tmp, plen + 8u, "%s.tmp", dst_path);
    FILE* fout = fopen(tmp, "wb");
    if (!fout) { free(tmp); free(cbuf); fclose(fin); return -1; }

    int err = (fwrite(&hdr, 1, sizeof(hdr), fout) != sizeof(hdr));
    uint64_t rem = v1_end - (uint64_t)sizeof(hdr);
    uint64_t copy_rem = (hdr.off_arena + hdr.arena_len) - (uint64_t)sizeof(hdr);
    if (!err && copy_rem > rem) copy_rem = rem;
    uint64_t pos = (uint64_t)sizeof(hdr);
    while (!err && copy_rem > 0ULL) {
        size_t chunk = (copy_rem > 4194304ULL) ? 4194304u : (size_t)copy_rem;
        if (fread(cbuf, 1, chunk, fin) != chunk || fwrite(cbuf, 1, chunk, fout) != chunk) {
            err = 1; break;
        }
        copy_rem -= (uint64_t)chunk;
        pos += (uint64_t)chunk;
    }
    fclose(fin);
    free(cbuf);

    if (!err && rag_pad_zeros(fout, off_ext - pos) != 0) err = 1;
    pos = off_ext;
    if (!err && fwrite(&ext, 1, sizeof(ext), fout) != sizeof(ext)) err = 1;
    pos += (uint64_t)sizeof(ext);
    if (!err && rag_pad_zeros(fout, ext.off_bin_vecs - pos) != 0) err = 1;
    pos = ext.off_bin_vecs;
    if (!err && sz_b > 0ULL && fwrite(bin_vecs, 1, (size_t)sz_b, fout) != (size_t)sz_b) err = 1;
    pos += sz_b;
    if (has_i8) {
        if (!err && rag_pad_zeros(fout, ext.off_int8_vecs - pos) != 0) err = 1;
        pos = ext.off_int8_vecs;
        if (!err && sz_q > 0ULL && fwrite(int8_vecs, 1, (size_t)sz_q, fout) != (size_t)sz_q) err = 1;
        pos += sz_q;
        if (!err && rag_pad_zeros(fout, ext.off_int8_scales - pos) != 0) err = 1;
        pos = ext.off_int8_scales;
        if (!err && sz_s > 0ULL && fwrite(int8_scales, 1, (size_t)sz_s, fout) != (size_t)sz_s) err = 1;
        pos += sz_s;
    }
    if (!err && do_ivf) {
        uint64_t ivf_start = (pos + 7ULL) & ~7ULL;
        if (rag_pad_zeros(fout, ivf_start - pos) != 0) err = 1;
        pos = ivf_start;
        if (sil_rag_ivf_write(fout, &ivf_idx, hdr.n_docs, &ivf_ext, &pos) != 0) err = 1;
    }
    sil_rag_ivf_free(&ivf_idx);
    if (!err && rag_pad_zeros(fout, hdr.total_bytes - pos) != 0) err = 1;
    if (fflush(fout) != 0) err = 1;
    if (fclose(fout) != 0) err = 1;
    if (err || sil_atomic_replace_file(tmp, dst_path) != 0) {
        remove(tmp); free(tmp); return -1;
    }
    free(tmp);
    return 0;
}

int sil_rag_upgrade_v1_to_v2(const char* src_path, const char* dst_path,
                             const uint64_t* bin_vecs, const int8_t* int8_vecs,
                             const float* int8_scales, int dim, uint32_t rrf_k) {
    return sil_rag_upgrade_v1_to_v2_ivf(src_path, dst_path, bin_vecs, int8_vecs, int8_scales, dim, rrf_k, 0);
}

