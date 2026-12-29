#ifndef TRAIN_H
#define TRAIN_H

#include "core/silicon_format.h"
#include "core/bpe.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t batch_size;     /* e.g. 8 */
    int32_t seq_len;        /* e.g. 128 */
    int32_t steps;          /* training steps */
    float   lr;             /* peak learning rate, e.g. 1e-3f */
    float   min_lr;         /* decay floor, e.g. 1e-4f */
    float   weight_decay;   /* e.g. 0.01f */
    float   grad_clip;      /* e.g. 1.0f */
    int     qat_t158;       /* 1 = BitNet b1.58 STE QAT */
    int     qat_after;      /* skip STE QAT for step <= qat_after (0 = always QAT) */
    int     qat_warmup;     /* RelaxQAT continuous annealing steps 0->1 after qat_after (0 = instant STE) */
    int     grad_accum;     /* micro-batches per optimizer step (default 1) */
    int     dual_gpu;       /* 1 = split grad_accum microbatches across GT 740M + Intel HD 4000 */
    int     hd4000_ga;      /* microbatches assigned to HD 4000 when dual_gpu=1 (0 = auto) */
    int     dual_fp16;      /* 1 = compress dual-GPU weight/grad host sync via FP16 */
    int     grad_ckpt;      /* 1 = layer activation checkpointing (recompute in backward) */
    int     use_muon;       /* 0 = AdamW, 1 = Hybrid Muon (NS5) + AdamW, 2 = NorMuon */
    float   muon_asm_scale; /* >0 enables Angle-Scheduled Muon (arXiv:2612.34357); 0 = off */
    int     lr_sched;       /* 0 = cosine, 1 = wsd, 2 = decay (linear cooldown), 3 = constant (plateau) */
    int     ckpt_every;     /* save .silckpt every N steps (0 = final only if out_prefix != NULL) */
    int     eval_every;     /* run intermediate CPU eval every N steps (0 = off) */
    int     profile_gpu;    /* 1 = OpenCL event profile on 1 warm step */
    int32_t eot_id;         /* <0 disables; >=0 resets causal attn across eot boundaries */
    uint32_t seed;
    const char*   out_prefix;
    const char*   resume_path;
    const char*   init_path;
    const char*   corpus_path;
    const SilBpe* bpe;
    int           sft_mode;
    const int32_t* sft_in;
    const int32_t* sft_tgt;
    size_t        sft_n_seqs;
    int           orpo_mode;
    float         orpo_lambda;
    const int32_t* orpo_w_in;
    const int32_t* orpo_w_tgt;
    const int32_t* orpo_l_in;
    const int32_t* orpo_l_tgt;
    size_t        orpo_n_pairs;
    /* Wave 11: zero-copy >2B-token mmap stream & token windows */
    const uint16_t* tokens_u16;
    uint64_t        n_tokens_u16;
    uint64_t        data_offset;
    uint64_t        data_len;
    /* Wave 11: Rho-1 selective excess-loss token masking */
    float           rho_keep;
    float           rho_drop_top;
    int             rho_after;
    const uint8_t*  rho_ref_u8;
    uint64_t        rho_ref_n;
    float           rho_ref_scale;
    /* Wave 11: Curriculum Multi-Token Prediction (t+2 MTP head) */
    int             mtp_enable;
    float           mtp_weight;
    int             mtp_warmup;
    /* Wave 12: Fine-Grained Sparse MoE */
    int32_t         moe_n_experts;
    int32_t         moe_top_k;
    int32_t         moe_d_ff_expert;
    int32_t         moe_d_ff_shared;
    int32_t         moe_first_layer;
    float           moe_bias_lr;
    int             moe_freeze_router; /* 1 = freeze MoE router weights & bias during post-training */
    float           moe_cap_factor;
    int32_t         moe_pe_steps;
    /* RLVR / GRPO advantage-weighted policy optimization */
    int             grpo_mode;
    float           grpo_adv_clip;
    int             grpo_norm_len;
    const int32_t*  grpo_in;
    const int32_t*  grpo_tgt;
    const float*    grpo_adv;
    const float*    grpo_tok_adv;
    size_t          grpo_n_seqs;
    /* CREMA: Score-Centred REINFORCE with KL-to-EMA (arXiv:2612.40955, opt-in) */
    float           crema_kl_beta;
    int             crema_score_center;
    float           crema_kl_clip;
    const char*     crema_ref_path;
    /* Wave 13: rolling FP32 snapshots for WSM + Selective Activation Checkpointing */
    int             ckpt_keep;
    int             sac_full_layers;
} SilTrainOpts;

/* Benchmarks Kepler 64x64 SGEMM and runs a 1-batch overfit gradient check. Returns 0 on pass. */
int train_sanity_check(const char* kernel_dir);
int train_sanity_check_hd4000(const char* kernel_dir);

/* Trains a SiliconModel on encoded corpus tokens on GT 740M and returns the trained FP32 model. */
SilModel* train_model_gt740m(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                             const SilTrainOpts* opts, const char* kernel_dir);

#ifdef __cplusplus
}
#endif

#endif
