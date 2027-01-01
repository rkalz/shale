#ifndef SIL_SERVER_H
#define SIL_SERVER_H

#include "core/silicon_format.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char* model_path;
    const char* bpe_path;
    const char* model_id;      /* optional override; default basename of model_path */
    const char* host;          /* default "127.0.0.1" */
    int         port;          /* default 8080 */
    const char* backend;       /* default "avx2_vnni" */
    int         threads;       /* default 8 */
    SilKvType   kv_type;       /* default SIL_KV_FP16 */
    int         ctx_override;  /* 0 = model default; valid [64, 8192] */
    int         fast_int8;     /* default 0 */
    const char* rag_path;      /* optional .silrag / .txt kept resident in memory */
    const char* rag_embed_path;/* optional .silemb v1 encoder for hybrid BM25F+Dense */
    const char* rag_gate_path; /* optional .silgate router ("none" disables auto-load) */
    int         rag_k;         /* default 1 */
} SilServeConfig;

/* Runs a persistent OpenAI-compatible HTTP/1.1 inference server (/health, /v1/models,
 * /v1/completions, /v1/chat/completions) with automatic LCP KV prefix caching,
 * parallel n<=8 sampling (GPU burst batching when supported), and SSE streaming. */
int sil_serve_run(const SilServeConfig* cfg);

#ifdef __cplusplus
}
#endif

#endif
