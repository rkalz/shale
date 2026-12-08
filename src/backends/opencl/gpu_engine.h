#ifndef GPU_ENGINE_H
#define GPU_ENGINE_H

#include "core/silicon_format.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SIL_BACKEND_GT740M      = 0,
    SIL_BACKEND_GT740M_MEGA = 1,
    SIL_BACKEND_HD4000      = 2,
    SIL_BACKEND_HD4000_MEGA = 3
} SilGpuBackend;

typedef struct SilGpuState SilGpuState;

SilGpuState* gpu_state_create(const SilModel* m, SilGpuBackend backend, const char* kernel_dir);
SilGpuState* gpu_state_create_kv(const SilModel* m, SilGpuBackend backend, SilKvType kv_type, const char* kernel_dir);
void         gpu_state_free(SilGpuState* st);
void         gpu_state_reset_kv(SilGpuState* st);
void         gpu_warmup(SilGpuState* st);

/* Single-token inference. If out_logits != NULL, copies [vocab_size] logits back to host. */
int32_t gpu_forward_token(SilGpuState* st, int32_t token, int32_t pos, float* out_logits);

/* Persistent multi-step greedy decode inside GT 740M / HD 4000 Megakernel (n_steps <= 256). */
int     gpu_forward_tokens_mega(SilGpuState* st, int32_t start_tok, int32_t start_pos, int n_steps, int32_t* out_toks);

/* Batched / megakernel prompt prefill (skips final RMSNorm, LM head, and argmax for all tokens). */
int     gpu_prefill_tokens(SilGpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos);

/* Batched K-token forward pass (1 <= K <= 8) on GT 740M for speculative verification / prefill.
 * out_logits_batch must hold [K * vocab_size] floats. */
int     gpu_forward_batch_submit(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, float* out_logits_batch);
int     gpu_forward_batch_tokens_submit(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, int32_t* out_toks_batch);
int     gpu_forward_batch_wait(SilGpuState* st);
int     gpu_forward_batch(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, float* out_logits_batch);

const char* gpu_device_name(const SilGpuState* st);

#ifdef __cplusplus
}
#endif

#endif
