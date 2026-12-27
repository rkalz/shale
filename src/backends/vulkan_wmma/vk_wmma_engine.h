#ifndef SIL_VK_WMMA_ENGINE_H
#define SIL_VK_WMMA_ENGINE_H

#include "core/silicon_format.h"
#include "train/train.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Windows-only dynamically loaded Vulkan 1.3/1.4 VK_KHR_cooperative_matrix (RDNA 3 WMMA 16x16x16)
 * accelerator targeting AMD Radeon RX 7900 XTX hardware Tensor Cores.
 * Zero hard PE import on vulkan-1.dll. */
int vk_wmma_is_available(void);
int vk_wmma_sanity_check(const char* spv_dir);
int vk_wmma_gemm_fp16(const uint16_t* a_f16, const uint16_t* b_f16, float* c_f32,
                      uint32_t M, uint32_t N, uint32_t K, int mode_nt, const char* spv_dir);

/* Pure native Vulkan 1.3 WMMA mixed-precision trainer (FP32 master weights/grads/AdamW,
 * FP16 WMMA Tensor-Core GEMMs, zero-barrier Wave32 FlashAttention, Polar Express NorMuon,
 * RelaxQAT continuous annealing, QKNorm/VRes/Softcap). */
int vk_wmma_train_sanity_check(const char* spv_dir);
SilModel* vk_wmma_train_model(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                              const SilTrainOpts* opts, const char* spv_dir);

/* Surgical offline MoE expert re-seeding directly on a VKCK .silckpt file (resets weights,
 * router bias, NorMuon momentum m/v_row, and AdamW w_gate row state cleanly). */
int vk_wmma_reseed_moe_ckpt(const char* in_ckpt, const char* out_ckpt,
                            const int32_t* layers_arr, const int32_t* experts_arr,
                            int n_targets, int mode_clone, float noise_scale,
                            uint32_t seed, const char* out_fp32_sil);

#ifdef __cplusplus
}
#endif

#endif
