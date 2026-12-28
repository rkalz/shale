#ifndef SIL_FORMAT_INTERNAL_H
#define SIL_FORMAT_INTERNAL_H

#include "core/silicon_format.h"
#include "core/platform.h"
#if SIL_HAVE_JAGUAR
#include "backends/cpu/cpu_jaguar.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline size_t sil_align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static inline int32_t sil_lm_head_quant(const SilConfig* cfg) {
    if (cfg->arch_flags & SIL_FLAG_FP16_HEAD) return SIL_QUANT_FP16;
    if (cfg->arch_flags & SIL_FLAG_FP32_HEAD) return SIL_QUANT_FP32;
    return cfg->quant_type;
}

int sil_matrix_is_valid(const SilMatrix* m);
size_t sil_matrix_est_bytes(int32_t rows, int32_t cols, int32_t quant_type);
size_t sil_model_est_bytes_moe(const SilConfig* cfg, const SilMoeConfig* moe);

#endif
