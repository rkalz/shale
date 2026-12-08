#ifndef TRAIN_H
#define TRAIN_H

#include "silicon_format.h"
#include "bpe.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t batch_size;     /* e.g. 8 */
    int32_t seq_len;        /* e.g. 128 */
    int32_t steps;          /* training steps */
    float   lr;             /* peak learning rate, e.g. 1e-3f */
    float   min_lr;         /* cosine decay floor, e.g. 1e-4f */
    float   weight_decay;   /* e.g. 0.01f */
    float   grad_clip;      /* e.g. 1.0f */
    int     qat_t158;       /* 1 = BitNet b1.58 STE QAT */
    uint32_t seed;
} SilTrainOpts;

/* Benchmarks Kepler 64x64 SGEMM and runs a 1-batch overfit gradient check. Returns 0 on pass. */
int train_sanity_check(const char* kernel_dir);

/* Trains a SiliconModel on encoded corpus tokens on GT 740M and returns the trained FP32 model. */
SilModel* train_model_gt740m(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                             const SilTrainOpts* opts, const char* kernel_dir);

#ifdef __cplusplus
}
#endif

#endif
