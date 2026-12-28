#ifndef SIL_EVAL_INTERNAL_H
#define SIL_EVAL_INTERNAL_H

#include "eval/eval.h"
#include "core/platform.h"
#include "runtime/rag.h"
#include "backends/backend.h"
#include "backends/opencl/gpu_engine.h"
#include "backends/cpu/cpu_avx1.h"
#include "backends/cpu/cpu_scalar.h"
#include "backends/cpu/cpu_avx2.h"
#include "layers/moe.h"
#if SIL_HAVE_D3D12
#include "backends/d3d12/d3d12_engine.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char* good; const char* bad; } GrammarPair;
typedef struct { const char* ctx; const char* good; const char* bad; } ClozeItem;

/* eval_common.c */
float   eval_compute_logprob_and_ranks(const float* logits, int32_t V, int32_t tgt, int* out_top1, int* out_top5);
float   eval_compute_logprob_and_conf(const float* logits, int32_t V, int32_t tgt, int* out_top1, float* out_pmax);
int32_t eval_bos_id(const SilBpe* bpe);
double  eval_score_seq_gpu(SilGpuState* gpu, const SilBpe* bpe, const char* text, float* logits, int32_t V);
double  eval_score_seq_cpu(SilCpuState* cpu, const SilBpe* bpe, const char* text, float* logits, int32_t V);
#if SIL_HAVE_D3D12
double  eval_score_seq_d3d12(SilD3d12State* dg, const SilBpe* bpe, const char* text, float* logits, int32_t V);
#endif
int     eval_read_line_dyn(FILE* f, char** buf, size_t* cap, size_t* out_len);
size_t  eval_unescape_tsv(const char* src, size_t slen, char* dst, size_t dst_cap);
void    eval_write_escaped_tsv(FILE* f, const char* s, size_t len);
int32_t eval_sample_logits(float* logits, int32_t V, float temp, float top_p, float min_p,
                           float rep_pen, const int32_t* history, int hist_len, uint32_t* rng);
char*   eval_format_chat_prompt(const SilBpe* bpe, const char* prompt);

#endif /* SIL_EVAL_INTERNAL_H */
