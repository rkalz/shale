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

#ifdef __cplusplus
}
#endif

#endif
