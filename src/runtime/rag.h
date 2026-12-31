#ifndef SIL_RAG_H
#define SIL_RAG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SilRagIndex SilRagIndex;

/* Loads \n\n-separated passages (auto-falls back to single-\n if no \n\n exists in legacy packs)
 * from one file or comma-separated multi-file list ("a.txt,b.txt,...") and builds an in-memory
 * global BM25 inverted index. For a single file, auto-detects .silrag binary magic ("SLRG") and
 * loads zero-copy via sil_mmap_open(). */
SilRagIndex* sil_rag_load(const char* path);

/* Loads a prebuilt SILRAG v1 binary BM25 index zero-copy via sil_mmap_open() (with portable fopen
 * fallback if mmap is unavailable). */
SilRagIndex* sil_rag_load_mmap(const char* path);

/* Opens a prebuilt SILRAG v1 index in low-RAM streaming mode (no mmap; keeps only fenceposts,
 * quantized doc_dl, and FILE* handle in RAM, using sequential posting reads + elevator-sorted
 * top-k passage reads). Ideal for spinning metal and no-MMAP retro hardware. */
SilRagIndex* sil_rag_open_stream(const char* path);

/* Serializes a BM25 index to a portable SILRAG v1 binary file atomically (.tmp + replace).
 * Returns 0 on success, -1 on error. */
int sil_rag_save(const SilRagIndex* idx, const char* path);

/* Builds an in-memory BM25 inverted index from a UTF-8 buffer of \n\n-separated (or <|endoftext|>-
 * separated, or legacy single-\n) passages. */
SilRagIndex* sil_rag_load_buffer(const char* buf, size_t len);

/* Frees all memory associated with a BM25 index. */
void sil_rag_free(SilRagIndex* idx);

/* Retrieves top_k matching passages for query and writes them cleanly into out_buf (<= out_cap).
 * Returns the number of passages written (0 if no query terms matched). */
int sil_rag_query(const SilRagIndex* idx, const char* query, int top_k, char* out_buf, size_t out_cap);

/* Retrieves up to top_k raw BM25F doc_ids into out_ids without text rendering (thread-safe). */
int sil_rag_query_ids(const SilRagIndex* idx, const char* query, int top_k, int32_t* out_ids);

/* Hybrid BM25F + Binary/Int8 Dense Retrieval using Reciprocal Rank Fusion (SILRAG v2).
 * Falls back cleanly to sil_rag_query() when q_vec is NULL or the index is v1 (no dense vectors). */
int sil_rag_query_hybrid(const SilRagIndex* idx, const char* query,
                         const float* q_vec, int q_dim, int top_k,
                         char* out_buf, size_t out_cap);

/* Saves an in-memory index with attached float document embeddings as SILRAG v2
 * (quantized 1-bit binary Hamming vectors + optional symmetric int8 rescore vectors). */
int sil_rag_save_v2(const SilRagIndex* idx, const char* path,
                    const float* doc_vecs, int dim, int store_int8, uint32_t rrf_k);

/* Streams an existing SILRAG v1/v2 binary to SILRAG v2 atomically with pre-quantized dense blocks.
 * Returns 0 on success, -2 if src_path is not a SILRAG binary, -1 on I/O or validation error. */
int sil_rag_upgrade_v1_to_v2(const char* src_path, const char* dst_path,
                             const uint64_t* bin_vecs, const int8_t* int8_vecs,
                             const float* int8_scales, int dim, uint32_t rrf_k);

/* Returns 1 if the query is a greeting, self-reference, or pure creative request that should skip RAG. */
int sil_rag_should_skip_query(const char* query);

/* Batch-queries an index from in_tsv ("id\tquery") and writes "id\thits\tescaped_ctx" lines to out_tsv.
 * Returns 0 on success, -1 on error. */
int sil_rag_query_tsv(const char* index_path, const char* in_tsv, const char* out_tsv, int top_k);

/* Returns the number of indexed passages. */
int sil_rag_doc_count(const SilRagIndex* idx);

/* Copies up to cap-1 bytes of doc_id's UTF-8 text (in-memory/flat modes) into out. */
int sil_rag_get_doc_text(const SilRagIndex* idx, int32_t doc_id, char* out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif
