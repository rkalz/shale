#ifndef SPECULATIVE_H
#define SPECULATIVE_H

#include "core/silicon_format.h"
#include "backends/cpu/cpu_avx1.h"
#include "backends/opencl/gpu_engine.h"
#if SIL_HAVE_D3D12
#include "backends/d3d12/d3d12_engine.h"
#endif
#if SIL_HAVE_JAGUAR
#include "backends/cpu/cpu_jaguar.h"
#endif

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

#if SIL_HAVE_D3D12
typedef enum {
    SPEC_XBOX_DRAFT_JAGUAR = 0,
    SPEC_XBOX_DRAFT_D3D12  = 1
} SpecXboxDraftDevice;

typedef struct {
    const SilModel*     target_model;
    const SilModel*     draft_model;
    SilD3d12State*      target_d3d12;
#if SIL_HAVE_JAGUAR
    SilJaguarState*     draft_jaguar;
#else
    void*               draft_jaguar;
#endif
    SilD3d12State*      draft_d3d12;
    SpecXboxDraftDevice draft_dev;
    int                 draft_k;       /* 1..7 (verify batch k+1 <= 8) */
    float*              logits_buf;    /* [8 * target_vocab_size] */
    int                 total_drafted;
    int                 total_accepted;
    int                 total_generated;
    int                 ssd_attempts;
    int                 ssd_hits;
    double              elapsed_sec;
} D3d12SpecEngine;

D3d12SpecEngine* d3d12_spec_create(const SilModel* target, const SilModel* draft,
                                   SpecXboxDraftDevice draft_dev, int draft_k,
                                   int cpu_threads, const char* kernel_dir);
void             d3d12_spec_free(D3d12SpecEngine* se);
int              d3d12_spec_generate(D3d12SpecEngine* se, const int32_t* prompt_toks,
                                     int prompt_len, int max_new_tokens, int32_t* out_tokens);
#endif

#ifdef __cplusplus
}
#endif

#endif
