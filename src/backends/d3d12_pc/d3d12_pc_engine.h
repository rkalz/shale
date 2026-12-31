#ifndef SIL_D3D12_PC_ENGINE_H
#define SIL_D3D12_PC_ENGINE_H

#include "core/silicon_format.h"
#include "train/train.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SIL_D3D12_PC_AUTO  = 0,
    SIL_D3D12_PC_RDNA3 = 1, /* AMD Radeon RX 7900 XTX (0x1002) */
    SIL_D3D12_PC_XE    = 2  /* Intel UHD Graphics 770 (0x8086) */
} SilD3d12PcTarget;

typedef struct SilD3d12PcState SilD3d12PcState;

/* Shared Direct3D 12 SM 6.6 DXIL Inference Engine (Windows + WSL2) */
SilD3d12PcState* d3d12_pc_state_create_kv(const SilModel* m, SilD3d12PcTarget target,
                                          SilKvType kv_type, int burst_mode, const char* kernel_dir);
void             d3d12_pc_state_free(SilD3d12PcState* g);
void             d3d12_pc_state_reset_kv(SilD3d12PcState* g);
int32_t          d3d12_pc_forward_token(SilD3d12PcState* g, int32_t token, int32_t pos, float* out_logits);
int              d3d12_pc_prefill_tokens(SilD3d12PcState* g, const int32_t* tokens, int n_tokens, int32_t start_pos);
int              d3d12_pc_forward_burst(SilD3d12PcState* g, int32_t first_token, int32_t start_pos,
                                        int n_steps, int32_t* out_toks);
int              d3d12_pc_forward_burst_sample(SilD3d12PcState* g, int32_t first_token, int32_t start_pos,
                                               int n_steps, float temp, float min_p, uint32_t rng_seed,
                                               int32_t* out_toks);
int              d3d12_pc_forward_burst_batch(SilD3d12PcState* g, const int32_t* first_tokens,
                                              int32_t start_pos, int batch_b, int n_steps,
                                              int copy_prefix_kv, float temp, float min_p,
                                              uint32_t rng_seed, int32_t* out_toks);
int              d3d12_pc_score_tokens(SilD3d12PcState* g, const int32_t* in_toks,
                                       const int32_t* tgt_toks, int n_steps, int32_t start_pos,
                                       float* out_lp, float* out_h);
int              d3d12_pc_set_sieve_active_pos(SilD3d12PcState* g, const uint32_t* active_pos,
                                               int n_kv, int active_stride, int n_active);
const char*      d3d12_pc_device_name(const SilD3d12PcState* g);
int              d3d12_pc_is_available(SilD3d12PcTarget target);

/* Shared Direct3D 12 SM 6.6 DXIL GPU Trainer (RDNA 3 RX 7900 XTX) */
int       d3d12_pc_train_sanity_check(const char* kernel_dir);
SilModel* d3d12_pc_train_model(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                               const SilTrainOpts* opts, const char* kernel_dir);

#ifdef __cplusplus
}
#endif

#endif
