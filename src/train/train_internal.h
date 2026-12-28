#ifndef SIL_TRAIN_INTERNAL_H
#define SIL_TRAIN_INTERNAL_H

#include "train/train.h"
#include "eval/eval.h"
#include "core/platform.h"
#if SIL_HAVE_OPENCL
#include "backends/opencl/ocl_dyn.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline double t_now(void) { return sil_now_sec(); }

typedef struct {
    cl_mem w, q, dw, m, v;
    int rows, cols;
    size_t elems;
} TrainParam;

typedef struct {
    TrainParam rms_att, rms_ffn;
    TrainParam rms_sub_att, rms_sub_ffn;
    TrainParam wq, wk, wv, wo, w1, w3, w2;
    /* Forward saved activations */
    cl_mem x_mid, xb_att, xb_ffn, inv_att, inv_ffn, inv_q, inv_k;
    cl_mem att_sub, inv_sub_att, ffn_sub, inv_sub_ffn;
    cl_mem q, k, v, att_out, p_probs, h1, h3, h_silu;
} TrainLayer;

typedef struct {
    cl_platform_id plat;
    cl_device_id   dev;
    cl_context     ctx;
    cl_command_queue queue;
    cl_program     prog;

    cl_kernel k_sgemm_nn, k_sgemm_nt, k_sgemm_tn;
    cl_kernel k_sgemm128_nn, k_sgemm128_nt, k_sgemm128_tn;
    cl_kernel k_ste_t158;
    cl_kernel k_emb_fwd, k_emb_bwd;
    cl_kernel k_rms_fwd, k_rms_bwd_dx, k_rms_bwd_dw;
    cl_kernel k_rope;
    cl_kernel k_attn_fwd, k_attn_fwd_s256, k_attn_bwd_dq, k_attn_bwd_dq_s256, k_attn_bwd_dkv;
    cl_kernel k_swiglu_fwd, k_swiglu_fwd_f4, k_swiglu_bwd, k_swiglu_bwd_f4;
    cl_kernel k_ce_fwd_bwd;
    cl_kernel k_qknorm_fwd, k_qknorm_bwd, k_vres_fwd, k_vres_bwd, k_vec_add;
    cl_kernel k_pack_f16, k_unpack_f16, k_vec_add_f16, k_scale_rows_by_seq;
    cl_kernel k_grad_norm, k_grad_scale, k_adamw, k_adamw_f4, k_zero;
    cl_kernel k_muon_prep, k_muon_frob_inv, k_muon_scale, k_muon_axpby, k_muon_apply;
} TrainOcl;

#define MAX_PROF_EVS 16384

typedef struct {
    int      active;
    int      count;
    cl_event evs[MAX_PROF_EVS];
    int      bkt[MAX_PROF_EVS];
} SilProfCtx;

enum {
    PROF_SGEMM_NT = 0,
    PROF_SGEMM_NN = 1,
    PROF_SGEMM_TN = 2,
    PROF_ATTN_FWD = 3,
    PROF_ATTN_DQ  = 4,
    PROF_ATTN_DKV = 5,
    PROF_ELEM     = 6,
    PROF_CE       = 7,
    PROF_QAT      = 8,
    PROF_OPT      = 9,
    PROF_BUCKETS  = 10
};

enum {
    SGEMM_NN = 0,
    SGEMM_NT = 1,
    SGEMM_TN = 2
};

#define SIL_CKPT_MAGIC   0x4B434C53u /* "SLCK" */
#define SIL_CKPT_VERSION 1u

typedef struct {
    uint32_t  magic;
    uint32_t  version;
    SilConfig cfg;
    int32_t   step;
    int32_t   total_steps;
    int32_t   qat_t158;
    int32_t   lr_sched;
    uint32_t  rng_state;
    double    best_val_loss;
    double    total_elapsed_sec;
} SilCkptHeader;

typedef struct {
    TrainOcl*        ocl;
    const SilConfig* cfg;
    int              B, S, N_tok, qat, subln, use_qknorm, use_vres, grad_ckpt;
    float            softcap;
    TrainParam       p_emb;
    TrainParam       p_rms_final;
    TrainLayer*      tlayers;
    cl_mem*          d_x_act;
    cl_mem           d_xb_final, d_inv_final, d_logits, d_losses;
    cl_mem           d_x_cur, d_xb, d_q, d_k, d_v, d_att_out, d_s_buf;
    cl_mem           d_h1, d_h3, d_h_silu, d_att_sub, d_ffn_sub, d_dv0_acc;
    cl_mem           d_in_toks, d_tgt_toks, d_doc_ids, d_rcos, d_rsin, d_seq_scales;
    float*           h_losses;
    float*           h_seq_scales;
} TrainDevCtx;

typedef struct {
    TrainParam* nv;
    TrainParam* hd;
    size_t      off;
    size_t      elems;
    int         is_emb;
    int         is_norm;
} DualParamSlot;

typedef struct {
    TrainDevCtx*   hd;
    const int32_t* h_in_all;
    const int32_t* h_tgt_all;
    const int32_t* h_doc_all;
    const int*     active_tgts_all;
    int            ga_start;
    int            ga_count;
    int            grad_accum;
    int            step_qat;
    int            read_loss;
    float          orpo_lambda;
    double         loss_accum;
    double         elapsed_ms;
    cl_int         err;
} Hd4kWorkerArgs;

cl_mem train_buf_create_f32(cl_context ctx, size_t elems, const float* init_data);
void train_init_param(TrainOcl* ocl, TrainParam* p, int rows, int cols, const float* init_w, int needs_q);
void train_free_param(TrainParam* p);
cl_int train_enqueue_k(TrainOcl* ocl, cl_kernel k, cl_uint dim, const size_t* gws, const size_t* lws, SilProfCtx* prof, int bkt);
void train_prof_finish_and_print(TrainOcl* ocl, SilProfCtx* prof, int step, int B, int S, int d, int L);
void train_run_sgemm(TrainOcl* ocl, int op, cl_mem A, cl_mem B, cl_mem D, cl_mem C, int M, int N, int K, float beta, SilProfCtx* prof, int bkt);
int train_init_ocl_dev(TrainOcl* ocl, SilOclTarget target, const char* kernel_dir, int enable_profiling, int verbose_build);
int train_init_ocl(TrainOcl* ocl, const char* kernel_dir, int enable_profiling, int verbose_build);
void train_free_ocl(TrainOcl* ocl);
int train_bench_sgemm_shape(TrainOcl* ocl, const char* tag, int op, const char* name, int M, int N, int K, int reps, float test_beta);
int train_verify_attn_kernels(TrainOcl* ocl, const char* tag);
int train_verify_arch_ops(TrainOcl* ocl);
void train_enqueue_muon_axpby(TrainOcl* ocl, cl_mem dst, cl_mem a, cl_mem b, float alpha, float beta, int n, SilProfCtx* prof);
void train_run_muon_ns5(TrainOcl* ocl, cl_mem d_X, int M, int N, cl_mem d_partial, cl_mem d_inv, cl_mem d_X2, cl_mem d_A, cl_mem d_A2, cl_mem d_B, SilProfCtx* prof);
int train_verify_muon_ns5(TrainOcl* ocl);
void train_ste_quant(TrainOcl* ocl, const TrainParam* p, SilProfCtx* prof);
int train_enqueue_sq_norm(TrainOcl* ocl, const TrainParam* p, cl_mem d_partial, int out_idx, SilProfCtx* prof);
void train_apply_adamw(TrainOcl* ocl, TrainParam* p, float lr, float wd, float bc1_inv, float bc2_inv, cl_mem d_scale_norm, SilProfCtx* prof);
void train_apply_muon(TrainOcl* ocl, TrainParam* p, float lr, float wd, cl_mem d_scale_norm, cl_mem d_partial, cl_mem d_inv, cl_mem d_X, cl_mem d_X2, cl_mem d_A, cl_mem d_A2, cl_mem d_B, SilProfCtx* prof);
void train_read_weights_to_model(TrainOcl* ocl, TrainParam* p_emb, TrainParam* p_rms_final, TrainLayer* tlayers, SilModel* m);
int train_save_checkpoint(const char* prefix, TrainOcl* ocl, const SilConfig* cfg, int step, int total_steps, int qat, int lr_sched, uint32_t rng, double best_val_loss, double elapsed_sec, TrainParam* p_emb, TrainParam* p_rms_final, TrainLayer* tlayers, float* stage, int quiet);
int train_load_checkpoint(const char* path, TrainOcl* ocl, const SilConfig* cfg, int* out_step, uint32_t* out_rng, double* out_best_val, double* out_elapsed, TrainParam* p_emb, TrainParam* p_rms_final, TrainLayer* tlayers, float* stage);
void train_append_eval_csv(const char* prefix, int step, float train_loss, const SilEvalResult* er, float lr, double elapsed);
void train_init_worker_param(TrainOcl* ocl, TrainParam* p, int rows, int cols, const float* init_w, int needs_q);
void train_enqueue_zero(TrainOcl* ocl, cl_mem buf, int n, SilProfCtx* pp);
void train_init_dev_ctx(TrainDevCtx* ctx, TrainOcl* ocl, const SilConfig* cfg, const SilModel* m, int B, int S, int qat, int is_worker, int grad_ckpt);
void train_free_dev_ctx(TrainDevCtx* ctx);
void train_run_layer_fwd(TrainDevCtx* dev, int l, int act_l, int step_qat, int is_worker, SilProfCtx* pp);
void train_run_fwd_bwd_microbatch(TrainDevCtx* dev, const int32_t* h_in, const int32_t* h_tgt, const int32_t* h_doc, int active_tgts, int grad_accum, int step_qat, float dw_beta, float orpo_lambda, int is_worker, int read_loss, double* out_loss, SilProfCtx* pp);
SilThreadRet SIL_THREAD_CALL train_hd4k_worker_fn(void* arg);
void train_sample_microbatches(const SilTrainOpts* opts, const int32_t* tokens, size_t n_tokens,
                               size_t max_start, int B, int S, int grad_accum, size_t N_tok,
                               uint32_t* rng_io, int32_t* h_in_all, int32_t* h_tgt_all,
                               int32_t* h_doc_all, int* active_tgts_all);
float train_clip_and_update(TrainOcl* ocl, TrainDevCtx* nv, const SilTrainOpts* opts,
                            int L, int subln, int step, cl_mem d_partial, cl_mem d_scale_norm,
                            cl_mem d_mu_inv, cl_mem d_mu_X, cl_mem d_mu_X2,
                            cl_mem d_mu_A, cl_mem d_mu_A2, cl_mem d_mu_B, SilProfCtx* pp);
void train_rebalance_dual_gpu(int step, int start_step, int grad_accum,
                              int* ga_nv, int* ga_i, double d_nv_ms, double d_hd_ms,
                              double* ema_nv_mb, double* ema_hd_mb, int* bal_cooldown);
void train_run_eval_and_ckpt(TrainOcl* ocl, TrainDevCtx* nv, const SilConfig* fcfg,
                             const SilTrainOpts* opts, SilModel* m, int step, int qat,
                             int eval_due, int ckpt_due, float last_loss, float lr,
                             uint32_t rng, double* best_val_loss, int* no_improve,
                             double prior_elapsed, double t_start, double* overhead_sec,
                             float* ckpt_stage);

#endif /* SIL_HAVE_OPENCL */
#endif
