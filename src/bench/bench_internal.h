#ifndef SIL_BENCH_INTERNAL_H
#define SIL_BENCH_INTERNAL_H

#include "bench/bench.h"
#include "core/silicon_format.h"
#include "core/platform.h"
#include "core/bpe.h"
#include "backends/backend.h"
#include "backends/cpu/cpu_scalar.h"
#include "backends/cpu/cpu_avx1.h"
#include "backends/cpu/cpu_avx2.h"
#include "backends/cpu/cpu_jaguar.h"
#include "backends/opencl/gpu_engine.h"
#include "backends/d3d12/d3d12_engine.h"
#include "backends/d3d12_pc/d3d12_pc_engine.h"
#include "backends/vulkan_wmma/vk_wmma_engine.h"
#include "runtime/speculative.h"
#include "runtime/rag.h"
#include "runtime/grammar.h"
#include "eval/eval.h"
#include "train/crema.h"
#include "train/muon_asm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline double wall_sec(void) {
    return sil_now_sec();
}

int bench_verify_legacy_gpu(SilModel* m, const char* draft_path, int n_test,
                            const int32_t* prompt, const int32_t* ref_toks,
                            const float* ref_logits, float* test_logits,
                            int32_t* test_toks);

#if SIL_HAVE_D3D12
void bench_d3d12_and_hybrid(const SilModel* m, int n_toks, double active_gb);
#endif
void bench_one_model(const SilModel* m, const char* label, int n_tokens);

void st_run_scalar(const SilModel* m, SilKvType kv, const int32_t* toks, int n_toks,
                   float* out_logits, int32_t* out_next);
#if SIL_HAVE_X86_AVX1
void st_run_avx(const SilModel* m, int fast_int8, SilKvType kv, const int32_t* toks, int n_toks,
                float* out_logits, int32_t* out_next);
#endif
void st_check_logits(const char* label, const float* ref, const float* test, int V,
                     const int32_t* ref_next, const int32_t* test_next, int n_toks,
                     float tol, int require_exact, int* failures);

void st_test_bpe_rag(int* failures);
void st_test_gpu_backends(const SilModel* fp32, const SilModel* q4, const SilModel* t158,
                          int* failures);
void st_test_moe_and_features(int* failures);

#endif
