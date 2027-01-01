#ifndef SIL_VK_EMB_TRAIN_H
#define SIL_VK_EMB_TRAIN_H

/* Pure native Vulkan 1.3 WMMA mixed-precision trainer for Shale's bidirectional
 * contrastive embedder (.silemb v1). ZERO PyTorch, ZERO external ML deps, ZERO hard
 * PE import on vulkan-1.dll. Target: 6L / d=384 / B=256 on RX 7900 XTX (Wave 17+). */

#include "train/train_embedder.h"

#ifdef __cplusplus
extern "C" {
#endif

int vk_emb_train_run(const char* train_bin, const char* val_bin, const char* out_path,
                     const SilEmbTrainCfg* cfg, const char* spv_dir);
int vk_emb_train_self_test(const char* spv_dir);
#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
int vk_emb_build_rag_v2(const char* src_spec, const char* emb_path, const char* bpe_path,
                        const char* out_path, int n_threads, int out_dim, int store_int8,
                        int build_ivf, const char* spv_dir);
#else
static inline int vk_emb_build_rag_v2(const char* src_spec, const char* emb_path,
                                      const char* bpe_path, const char* out_path,
                                      int n_threads, int out_dim, int store_int8,
                                      int build_ivf, const char* spv_dir) {
    (void)src_spec; (void)emb_path; (void)bpe_path; (void)out_path;
    (void)n_threads; (void)out_dim; (void)store_int8; (void)build_ivf; (void)spv_dir;
    fprintf(stderr, "[VK-EMB] --gpu requires a Windows Vulkan WMMA build.\n");
    return 1;
}
#endif

#ifdef __cplusplus
}
#endif

#endif
