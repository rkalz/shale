#ifndef SIL_D3D12_ENGINE_H
#define SIL_D3D12_ENGINE_H

#include "core/silicon_format.h"
#include "train/train.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SilD3d12State SilD3d12State;

SilD3d12State* d3d12_state_create_kv(const SilModel* m, SilKvType kv_type, const char* kernel_dir);
void           d3d12_state_free(SilD3d12State* g);
void           d3d12_state_reset_kv(SilD3d12State* g);
int            d3d12_forward_token(SilD3d12State* g, int32_t token, int32_t pos, float* out_logits);
int32_t        d3d12_forward_token_hybrid(SilD3d12State* g, int32_t token, int32_t pos, int cpu_threads, float* out_logits);
void           d3d12_profile_decode(SilD3d12State* g, int32_t token, int32_t pos);
int            d3d12_decode_burst(SilD3d12State* g, int32_t start_tok, int32_t start_pos, int n_steps, int32_t* out_toks);
int            d3d12_prefill_tokens(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos);
int            d3d12_forward_batch_tokens_submit(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos);
int            d3d12_forward_batch_tokens_wait(SilD3d12State* g, int n_tokens, float* out_logits);
int            d3d12_forward_batch_tokens(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos, float* out_logits);
int            d3d12_forward_batch_tokens_argmax_submit(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos);
int            d3d12_forward_batch_tokens_argmax_wait(SilD3d12State* g, int n_tokens, int32_t* out_toks);
int            d3d12_forward_batch_tokens_argmax(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos, int32_t* out_toks);
const char*    d3d12_device_name(const SilD3d12State* g);

/* GPU active QPC telemetry for Task Manager utilization graph */
void           sil_d3d12_read_gpu_qpc(int64_t* out_qpc, int64_t* out_freq);
void           sil_d3d12_record_gpu_qpc(int64_t dt_qpc);
void           sil_d3d12_gpu_begin(void);
void           sil_d3d12_gpu_end(void);

/* Default & override kernel directory resolution (for UWP / hot-reload HLSL) */
void           sil_d3d12_set_default_kernel_dir(const char* dir);
void           sil_d3d12_set_override_kernel_dir(const char* dir);
const char*    sil_d3d12_resolve_kernel_dir(const char* kernel_dir);
char*          sil_d3d12_read_hlsl(const char* kernel_dir, const char* filename, size_t* out_sz);

/* Dynamic DLL loaders (avoids hard PE imports on d3d12.dll / D3DCOMPILER_47.dll in App Mode) */
void*          sil_d3d12_get_create_device_fn(void);
void*          sil_d3d12_get_serialize_root_sig_fn(void);
void*          sil_d3d12_get_compile_fn(void);
int            sil_d3d12_compile_batch(const char* src, size_t src_len, const char* file_tag,
                                       const char* const* entries, int n_entries,
                                       const uint8_t** out_ptrs, size_t* out_sizes);

/* D3D12 GCN 1.1 Training */
typedef void (*SilD3d12TrainProgressFn)(int step, int total_steps, float loss, double tok_s, void* user);

int            d3d12_train_sanity_check(const char* kernel_dir);
void           sil_d3d12_read_hybrid_stats(int* out_ga_gpu, int* out_ga_cpu, double* out_gpu_ms, double* out_cpu_ms);
void           sil_d3d12_read_val_stats(float* out_val_loss, float* out_val_ppl, float* out_best_val);
SilModel*      d3d12_train_model(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                                 const SilTrainOpts* opts, const char* kernel_dir,
                                 volatile int* cancel_flag,
                                 SilD3d12TrainProgressFn progress_cb, void* progress_user);

#ifdef __cplusplus
}
#endif

#endif
