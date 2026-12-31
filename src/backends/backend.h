#ifndef SIL_BACKEND_H
#define SIL_BACKEND_H

#include "core/silicon_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Pluggable backend ops vtable so portable ISO C99 and platform-specific
 * SIMD/GPU/accelerator backends (AVX1/SSSE3, Kepler PTX, Intel SLM, NEON,
 * AltiVec, 3D-API pixel shaders, Metal/ANE, NPUs) deploy side-by-side cleanly. */
typedef struct {
    const char* name;
    const char* desc;
    int         is_native_intrinsic;
    void*     (*create)(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir);
    void      (*free)(void* ctx);
    void      (*reset_kv)(void* ctx);
    int32_t   (*forward_token)(void* ctx, int32_t token, int32_t pos, float* out_logits);
    int       (*prefill_tokens)(void* ctx, const int32_t* tokens, int n_tokens, int32_t start_pos);
    int       (*forward_burst)(void* ctx, int32_t first_token, int32_t start_pos, int n_steps, int32_t* out_toks);
    int       (*forward_burst_sample)(void* ctx, int32_t first_token, int32_t start_pos, int n_steps,
                                      float temp, float min_p, uint32_t rng_seed, int32_t* out_toks);
    int       (*forward_burst_batch)(void* ctx, const int32_t* first_tokens, int32_t start_pos,
                                     int batch_b, int n_steps, int copy_prefix_kv,
                                     float temp, float min_p, uint32_t rng_seed, int32_t* out_toks);
    int       (*save_kv)(const void* ctx, const char* path, int32_t n_tokens, uint64_t prefix_hash);
    int       (*load_kv)(void* ctx, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash);
    double    (*get_ffn_sparsity)(const void* ctx);
    int       (*set_sieve_kv)(void* ctx, int budget, int recent_win, int n_clusters,
                              float imp_temp, int dense_layers, int use_iso);
    int       (*score_tokens)(void* ctx, const int32_t* in_toks, const int32_t* tgt_toks,
                              int n_steps, int32_t start_pos, float* out_lp, float* out_h);
} SilBackendOps;

typedef struct SilEngine SilEngine;

SilEngine*  sil_engine_create(const SilModel* m, const char* backend_name, int num_threads, int fast_int8, const char* kernel_dir);
SilEngine*  sil_engine_create_ex(const SilModel* m, const char* backend_name, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir);
void        sil_engine_free(SilEngine* e);
void        sil_engine_reset_kv(SilEngine* e);
int32_t     sil_engine_forward_token(SilEngine* e, int32_t token, int32_t pos, float* out_logits);
int         sil_engine_prefill(SilEngine* e, const int32_t* tokens, int n_tokens, int32_t start_pos);
int         sil_engine_can_burst(const SilEngine* e);
int         sil_engine_forward_burst(SilEngine* e, int32_t first_token, int32_t start_pos, int n_steps, int32_t* out_toks);
int         sil_engine_can_burst_sample(const SilEngine* e);
int         sil_engine_forward_burst_sample(SilEngine* e, int32_t first_token, int32_t start_pos, int n_steps,
                                            float temp, float min_p, uint32_t rng_seed, int32_t* out_toks);
int         sil_engine_can_burst_batch(const SilEngine* e);
int         sil_engine_forward_burst_batch(SilEngine* e, const int32_t* first_tokens, int32_t start_pos,
                                           int batch_b, int n_steps, int copy_prefix_kv,
                                           float temp, float min_p, uint32_t rng_seed, int32_t* out_toks);
int         sil_engine_can_kv_snapshot(const SilEngine* e);
int         sil_engine_save_kv(const SilEngine* e, const char* path, int32_t n_tokens, uint64_t prefix_hash);
int         sil_engine_load_kv(SilEngine* e, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash);
int         sil_engine_set_sieve_kv(SilEngine* e, int budget, int recent_win, int n_clusters,
                                    float imp_temp, int dense_layers, int use_iso);
int         sil_engine_score_tokens(SilEngine* e, const int32_t* in_toks, const int32_t* tgt_toks,
                                    int n_steps, int32_t start_pos, float* out_lp, float* out_h);
const char* sil_engine_name(const SilEngine* e);
double      sil_engine_ffn_sparsity(const SilEngine* e);

void        sil_backend_list_print(void);

#ifdef __cplusplus
}
#endif

#endif
