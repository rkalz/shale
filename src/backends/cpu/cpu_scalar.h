#ifndef CPU_SCALAR_H
#define CPU_SCALAR_H

#include "core/silicon_format.h"
#include "layers/kv_cache.h"
#include "layers/moe.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SilScalarState SilScalarState;

SilScalarState* cpu_scalar_create(const SilModel* m, int num_threads, int fast_int8);
SilScalarState* cpu_scalar_create_kv(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type);
void            cpu_scalar_free(SilScalarState* st);
void            cpu_scalar_reset_kv(SilScalarState* st);
int             cpu_scalar_save_kv(const SilScalarState* st, const char* path, int32_t n_tokens, uint64_t prefix_hash);
int             cpu_scalar_load_kv(SilScalarState* st, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash);
void            cpu_scalar_set_moe_observer(SilScalarState* st, const SilMoeObserver* obs);
void            cpu_scalar_set_attn_observer(SilScalarState* st, const SilAttnObserver* obs);
int             cpu_scalar_set_sieve_kv(SilScalarState* st, int budget, int recent_win, int n_clusters,
                                        float imp_temp, int dense_layers, int use_iso);
int32_t         cpu_scalar_forward_token(SilScalarState* st, int32_t token, int32_t pos, float* out_logits);
int             cpu_scalar_prefill_tokens(SilScalarState* st, const int32_t* tokens, int n_tokens, int32_t start_pos);
void            cpu_scalar_build_t158_lut(const float* x, int32_t cols, float* lut_out);
void            cpu_scalar_gemv(SilScalarState* st, const SilMatrix* w, const float* x, float* y);
double          cpu_scalar_get_ffn_sparsity(const SilScalarState* st);

#ifdef __cplusplus
}
#endif

#endif
