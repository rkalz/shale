#ifndef SIL_RAG_INTERNAL_H
#define SIL_RAG_INTERNAL_H

#include "runtime/rag.h"
#include "runtime/rag_hybrid.h"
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
    RagFormat    fmt;

    char*        arena;
    size_t       arena_len;
    uint64_t*    doc_off;
    uint32_t*    doc_len;
    int32_t*     doc_dl;    /* MEM */
    uint16_t*    doc_dl16;  /* FLAT / STREAM */
    int32_t      n_docs;
    float        avgdl;

    /* MEM */
    RagTerm*     terms;
    int32_t*     htab;
    int32_t      htab_cap;
    int32_t      n_terms;
    int32_t      terms_cap;

    char*        key_pool;
    size_t       key_pool_len;
    size_t       key_pool_cap;

    RagPosting*  posts;
    int32_t      n_posts;
    int32_t      posts_cap;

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
    char**       fence_keys;
    uint16_t*    fence_klens;

    /* Optional SILRAG v2 dense vector sections (zero-copy mmap/slab or stream offsets) */
    uint32_t        vec_dim;
    uint32_t        vec_flags;
    uint32_t        rrf_k;
    uint64_t        off_bin_vecs;
    uint64_t        off_int8_vecs;
    uint64_t        off_int8_scales;
    uint32_t        ivf_n_lists;
    uint32_t        ivf_n_words;
    uint64_t        off_ivf_centroids;
    uint64_t        off_ivf_list_off;
    uint64_t        off_ivf_list_ids;
    uint64_t        off_ivf_list_bins;
    const uint64_t* bin_vecs;
    const int8_t*   int8_vecs;
    const float*    int8_scales;

    int          is_mmap;
    SilMmapFile  mf;
    uint8_t*     slab;
};

typedef void (*RagTokCb)(const char* tok, size_t len, void* user);

typedef struct {
    char   toks[64][48];
    size_t lens[64];
    int    n_toks;
} RagTokList;

typedef struct {
    int32_t  doc_id;
    int      rank;
    uint64_t off;
    uint32_t len;
} RagElevItem;

typedef struct {
    int32_t doc_id;
    float   score;
    float   raw_bm25;
    float   cov;         /* matched_idf2 / tot_query_idf2 */
    float   title_prec;  /* fraction of title tokens matched by raw query */
    int     matched_cnt;
} RagHit;

/* rag_tokenize.c */
uint64_t rag_fnv1a(const char* s, size_t len);
int      rag_cmp_key(const char* a, size_t alen, const char* b, size_t blen);
void     rag_tokenize(const char* text, size_t len, RagTokCb cb, void* user);
void     rag_tokenize_query(const char* text, size_t len, RagTokCb cb, void* user);
void     rag_extract_query_entities(const char* query, size_t len, RagTokList* out);
void     rag_tokenize_with_digits(const char* text, size_t len, int use_query_sw, RagTokCb cb, void* user);
void     rag_toklist_cb(const char* tok, size_t len, void* user);
int      rag_toklist_contains(const RagTokList* tl, const char* tok, size_t len);

/* rag_parse.c */
int      rag_extract_title_span(const char* doc, size_t dlen, const char** out_ptr, size_t* out_len);
void     rag_split_title_section(const char* tptr, size_t tlen,
                                 const char** prim_ptr, size_t* prim_len,
                                 const char** sec_ptr, size_t* sec_len);
int      rag_split_comparison(const char* query, char* qa, size_t qa_cap, char* qb, size_t qb_cap);

/* rag_index.c */
int32_t  rag_find_term(const SilRagIndex* idx, const char* tok, size_t len, uint64_t h);
int32_t  rag_find_term_flat(const SilRagIndex* idx, const char* tok, size_t len);
int      rag_append_file(const char* path, char** buf_io, size_t* len_io, size_t* cap_io, int add_sep);

#ifdef __cplusplus
extern "C" {
#endif
/* rag_io.c */
size_t       uleb128_encode(uint32_t v, uint8_t* out);
uint32_t     uleb128_decode(const uint8_t* buf, size_t buf_len, size_t* pos_io);
SilRagIndex* rag_bind_buffer(const uint8_t* base, uint64_t fsz, int is_mmap,
                             const SilMmapFile* mf, uint8_t* slab);
int          rag_write_v1_or_v2(const SilRagIndex* idx, const char* path,
                                const float* doc_vecs, int dim, int store_int8, uint32_t rrf_k);
int          rag_write_v1_or_v2_ex(const SilRagIndex* idx, const char* path,
                                   const float* doc_vecs, int dim, int store_int8, uint32_t rrf_k, int build_ivf);
int          sil_rag_upgrade_v1_to_v2_ivf(const char* src_path, const char* dst_path,
                                          const uint64_t* bin_vecs, const int8_t* int8_vecs,
                                          const float* int8_scales, int dim, uint32_t rrf_k, int build_ivf);
#ifdef __cplusplus
}
#endif

/* rag_stream.c */
int      rag_fseek64(FILE* f, uint64_t off);
int      sil_rag_stream_hybrid_fuse(const SilRagIndex* idx, const float* q_vec,
                                    const int32_t* bm_ids, const float* bm_sc, int nb,
                                    float bm25_w, float alpha, float tau_rescue, float rescue_w,
                                    float bm25_cos_floor, float dense_cos_floor,
                                    uint32_t rrf_k, int use_rrf,
                                    int out_k, int32_t* out_ids, float* out_scores);

/* rag_rerank.c */
int      rag_elev_cmp(const void* a, const void* b);
int      rag_hit_cmp_desc(const void* a, const void* b);
int      rag_is_def_query(const char* query);
float    rag_title_boost(const RagTokList* raw_q,
                         const char* hdr_buf, size_t hdr_len,
                         const RagTokList* qtoks, const float* qidf2,
                         float tot_idf2, float doc_cov, int n_q_terms,
                         int is_def_q, float* out_title_prec);
int      rag_contains_doc(const int32_t* ids, int n, int32_t d);
int      rag_doc_matches_any(const SilRagIndex* idx, int32_t doc_id, const RagTokList* req);
void     rag_select_diverse(const SilRagIndex* idx, const RagHit* pool, int np,
                            const RagTokList* qtoks, int top_k,
                            int32_t* best_ids, int* n_win_io);
int      rag_render_docs(const SilRagIndex* idx, const int32_t* best_ids, int n_win,
                         char* out_buf, size_t out_cap);

#endif
