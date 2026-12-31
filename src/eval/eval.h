#ifndef EVAL_H
#define EVAL_H

#include "core/silicon_format.h"
#include "core/bpe.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double val_loss;
    double ppl;
    double bpb;
    double top1_pct;
    double top5_pct;
    int    blimp_ok;
    int    blimp_total;
    int    cloze_ok;
    int    cloze_total;
    int    gen64_ok;
    int    gen64_total;
} SilEvalResult;

/* Runs small-LLM quality benchmarks (Held-out Val Loss/PPL/BPB/Top-1/Top-5,
 * 24-pair BLiMP Grammar, 24-item StoryCloze, and 64-item GenBench) on GT 740M. */
int eval_run_suite(const char* model_path, const char* bpe_path, const char* corpus_path);
int eval_run_suite_cpu(const char* model_path, const char* bpe_path, const char* corpus_path, int fast_int8);
#if SIL_HAVE_D3D12
int eval_model_d3d12_ex(const SilModel* m, const SilBpe* bpe, const char* corpus_path, const char* kernel_dir, SilEvalResult* out);
int eval_run_suite_d3d12(const char* model_path, const char* bpe_path, const char* corpus_path, const char* kernel_dir);
#endif

/* In-memory CPU AVX1 version for intermediate validation during GPU training (zero VRAM impact). */
int eval_model_cpu(const SilModel* m, const SilBpe* bpe, const char* corpus_path, SilEvalResult* out);
int eval_model_cpu_ex(const SilModel* m, const SilBpe* bpe, const char* corpus_path, int fast_int8, SilEvalResult* out);

/* Post-hoc anti-overfitting, calibration (ECE), RealUse (32) and generation health audit. */
int eval_run_useful(const char* model_path, const char* bpe_path,
                    const char* in_valid_path, const char* ood_valid_path, int chat_fmt);
int eval_run_useful_ex(const char* model_path, const char* bpe_path,
                       const char* in_valid_path, const char* ood_valid_path, int chat_fmt,
                       const char* rag_path);

/* Model-load-once TSV batch scorers for generalist evals & RLVR/GRPO rollouts (portable ISO C99). */
int eval_score_mc_tsv_ex(const char* model_path, const char* bpe_path,
                         const char* in_tsv_path, const char* out_tsv_path,
                         const char* backend_name, int num_threads,
                         int max_items, int ctx_override, SilKvType kv_type);
int eval_score_mc_tsv(const char* model_path, const char* bpe_path,
                      const char* in_tsv_path, const char* out_tsv_path,
                      const char* backend_name, int num_threads,
                      int max_items, int ctx_override);
int eval_gen_batch_tsv(const char* model_path, const char* bpe_path,
                       const char* in_tsv_path, const char* out_tsv_path,
                       const char* backend_name, int num_threads,
                       int max_new, int n_samples, float temp, float top_p,
                       float min_p, float rep_pen, uint32_t seed,
                       int chat_fmt, int ctx_override,
                       const char* const* stops, int n_stops);
int eval_gen_batch_server(const char* model_path, const char* bpe_path,
                          const char* backend_name, int num_threads,
                          int max_new, int n_samples, float temp, float top_p,
                          float min_p, float rep_pen, uint32_t seed,
                          int chat_fmt, int ctx_override,
                          const char* const* stops, int n_stops);

/* WSM / WSD-SWA FP64-accumulated weighted average of FP32 .sil checkpoints. */
int eval_avg_sil(const char* out_model_path, const char* const* in_paths,
                 const double* weights, int n_models);

/* TIES-Merging of task-vector deltas relative to an FP32 anchor .sil checkpoint. */
int eval_ties_merge_sil(const char* out_model_path, const char* anchor_path,
                        const char* const* branch_paths, const double* weights,
                        int n_branches, float density, float scale);

/* Fine-Grained Sparse MoE inspector (RAMP, HOPE co-activation, PEEP cosine, MAESTRO Markov,
 * top activating tokens, per-domain loss/BPB, and optional single-expert knockout dLoss). */
int eval_inspect_moe(const char* model_path, const char* bpe_path,
                     const char* probes_tsv_path, const char* out_json_path,
                     const char* backend_name, int num_threads,
                     int max_toks_per_cat, int do_knockout, int ko_toks_per_cat);

/* Safe FP32 MoE expert clone-and-split (symmetric perturbation breaks symmetry; never merges). */
int eval_clone_split_moe(const char* in_model_path, const char* out_model_path,
                         int32_t layer, int32_t src_expert, int32_t dst_expert,
                         float noise_scale, uint32_t seed);

/* End-to-end CPU perplexity + repeat-key NIAH check: dense vs isotropic vs SIEVE sparse KV. */
int eval_sieve_ppl(const char* model_path, const char* bpe_path, const char* corpus_path,
                   const char* backend_name, int num_threads, int ctx_override,
                   int prefill_tokens, int eval_tokens, int budget, int recent_win,
                   int n_clusters, float imp_temp, int dense_layers, int n_windows);
int eval_bench_sieve(const char* model_path, const char* bpe_path, const char* corpus_path,
                     const char* backend_name, int num_threads,
                     int seq_tokens, int n_clusters, int budget, int recent_win,
                     float imp_temp, float reg,
                     const int* req_layers, int n_req_layers);

/* Real-weight CPU cross-layer INT4 KVBits compression & code-space attention benchmark. */
int eval_bench_kvbits(const char* model_path, const char* bpe_path, const char* corpus_path,
                      const char* backend_name, int num_threads,
                      int total_tokens, int fit_tokens, int ctx_tokens,
                      int code_dim, int n_sectors, int span, float ridge, int pre_rope);

/* FS-OPSD (arXiv:2612.42611) entropy-gated per-token advantage scorer for GRPO TSVs. */
int eval_score_fs_opsd_tsv(const char* model_path, const char* bpe_path,
                           const char* in_tsv_path, const char* out_tsv_path,
                           const char* backend_name, int num_threads,
                           int ctx_override, SilKvType kv_type,
                           float tau, float sharp, float clip,
                           float blend, float unpriv_scale);

#ifdef __cplusplus
}
#endif

#endif
