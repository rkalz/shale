#ifndef EVAL_H
#define EVAL_H

#include "silicon_format.h"
#include "bpe.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Runs small-LLM quality benchmarks (Held-out Val Loss/PPL/Top-1/Top-5,
 * 24-pair BLiMP Grammar, and 24-item StoryCloze Commonsense) on GT 740M. */
int eval_run_suite(const char* model_path, const char* bpe_path, const char* corpus_path);

#ifdef __cplusplus
}
#endif

#endif
