#ifndef SIL_VK_WMMA_ENGINE_H
#define SIL_VK_WMMA_ENGINE_H

#include "core/silicon_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Windows-only dynamically loaded Vulkan 1.4 VK_KHR_cooperative_matrix (RDNA 3 WMMA 16x16x16)
 * accelerator targeting AMD Radeon RX 7900 XTX hardware Tensor Cores.
 * Zero hard PE import on vulkan-1.dll. */
int vk_wmma_is_available(void);
int vk_wmma_sanity_check(const char* spv_dir);
int vk_wmma_gemm_fp16(const uint16_t* a_f16, const uint16_t* b_f16, float* c_f32,
                      uint32_t M, uint32_t N, uint32_t K, int mode_nt, const char* spv_dir);

#ifdef __cplusplus
}
#endif

#endif
