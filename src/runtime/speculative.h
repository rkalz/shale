#ifndef SPECULATIVE_H
#define SPECULATIVE_H

#include "core/silicon_format.h"
#include "backends/cpu/cpu_avx1.h"
#include "backends/opencl/gpu_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SPEC_DRAFT_CPU_AVX1 = 0,
    SPEC_DRAFT_HD4000   = 1,
    SPEC_DRAFT_3WAY     = 2
} SpecDraftDevice;

typedef struct {
    const SilModel* target_model;
    const SilModel* draft_model;
    SilGpuState*    target_gpu;    /* GT 740M Fused */
    SilCpuState*    draft_cpu;     /* SPEC_DRAFT_CPU_AVX1 or SPEC_DRAFT_3WAY (INT8) */
    SilGpuState*    draft_gpu;     /* SPEC_DRAFT_HD4000 or SPEC_DRAFT_3WAY */
    SpecDraftDevice draft_dev;
    int             draft_k;       /* default 4 */
    float*          logits_buf;    /* [GPU_MAX_BATCH * vocab_size] */
    /* Stats from last run */
    int             total_drafted;
    int             total_accepted;
    int             total_generated;
    int             ssd_attempts;
    int             ssd_hits;
    int             ssd_alt_hits;
    double          elapsed_sec;
} SpecEngine;

SpecEngine* spec_engine_create(const SilModel* target, const SilModel* draft,
                               SpecDraftDevice draft_dev, int draft_k, const char* kernel_dir);
void        spec_engine_free(SpecEngine* se);

/* Runs greedy speculative generation (100% identical to target model greedy output).
 * out_tokens receives generated tokens (excluding prompt). Returns count generated. */
int spec_generate(SpecEngine* se, const int32_t* prompt_toks, int prompt_len,
                  int max_new_tokens, int32_t* out_tokens);

#ifdef __cplusplus
}
#endif

#endif
