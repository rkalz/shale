#ifndef CPU_AVX1_H
#define CPU_AVX1_H

#include "core/silicon_format.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SilCpuState SilCpuState;

/* Creates CPU inference state and initializes pinned worker thread pool (default 2 physical cores). */
SilCpuState* cpu_state_create(const SilModel* m, int num_threads);
SilCpuState* cpu_state_create_ex(const SilModel* m, int num_threads, int fast_int8);
SilCpuState* cpu_state_create_opts(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type);
void         cpu_state_free(SilCpuState* st);
void         cpu_state_reset_kv(SilCpuState* st);
int          cpu_state_save_kv(const SilCpuState* st, const char* path, int32_t n_tokens, uint64_t prefix_hash);
int          cpu_state_load_kv(SilCpuState* st, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash);

/* Single-token forward pass. Writes logits [vocab_size] if out_logits != NULL, returns argmax token if out_logits == NULL or always updates state->logits. */
int32_t cpu_forward_token(SilCpuState* st, int32_t token, int32_t pos, float* out_logits);
int     cpu_prefill_tokens(SilCpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos);

/* Exposed LUT builder & GEMV for benchmarking / diagnostics */
void   cpu_build_t158_lut(const float* x, int32_t cols, float* lut_out);
void   cpu_gemv(SilCpuState* st, const SilMatrix* w, const float* x, float* y);
double cpu_get_ffn_sparsity(const SilCpuState* st);

#ifdef __cplusplus
}
#endif

#endif
