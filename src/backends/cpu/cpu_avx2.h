#ifndef SIL_CPU_AVX2_H
#define SIL_CPU_AVX2_H

#include "core/silicon_format.h"
#include "layers/kv_cache.h"
#include "layers/moe.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SilAvx2State SilAvx2State;

/* Raptor Lake (i7-13700K: 8P+8E, AVX2 + FMA3 + F16C + AVX-VNNI) CPU inference backend.
 * Shared 100% identically between native Windows and WSL2.
 * fast_vnni == 0 -> exact FP32/FMA3/F16C path ("avx2")
 * fast_vnni == 1 -> fast 256-bit vpshufb INT8 + AVX-VNNI vpdpbusd path ("avx2_vnni") */
SilAvx2State* avx2_state_create(const SilModel* m, int num_threads);
SilAvx2State* avx2_state_create_opts(const SilModel* m, int num_threads, int fast_vnni, SilKvType kv_type);
void          avx2_state_free(SilAvx2State* st);
void          avx2_state_reset_kv(SilAvx2State* st);
int           avx2_state_save_kv(const SilAvx2State* st, const char* path, int32_t n_tokens, uint64_t prefix_hash);
int           avx2_state_load_kv(SilAvx2State* st, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash);
void          avx2_set_moe_observer(SilAvx2State* st, const SilMoeObserver* obs);
void          avx2_set_attn_observer(SilAvx2State* st, const SilAttnObserver* obs);
int           avx2_set_sieve_kv(SilAvx2State* st, int budget, int recent_win, int n_clusters,
                                float imp_temp, int dense_layers, int use_iso);

int32_t       avx2_forward_token(SilAvx2State* st, int32_t token, int32_t pos, float* out_logits);
int           avx2_prefill_tokens(SilAvx2State* st, const int32_t* tokens, int n_tokens, int32_t start_pos);
double        avx2_get_ffn_sparsity(const SilAvx2State* st);

#ifdef __cplusplus
}
#endif

#endif
