#ifndef SILICON_FORMAT_H
#define SILICON_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SIL_MAGIC   0x314C4953u /* "SIL1" */
#define SIL_VERSION 1u

typedef enum {
    SIL_QUANT_FP32 = 0,
    SIL_QUANT_Q4_0 = 1,
    SIL_QUANT_T158 = 2,
    SIL_QUANT_FP16 = 3
} SilQuantType;

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t  vocab_size;
    int32_t  d_model;
    int32_t  n_layers;
    int32_t  n_heads;
    int32_t  n_kv_heads;
    int32_t  head_dim;
    int32_t  d_ff;
    int32_t  max_seq_len;
    float    rope_theta;
    float    rms_eps;
    int32_t  quant_type;
    int32_t  tied_embeddings;
    int32_t  use_subln;
    uint32_t arch_flags;  /* bitmask: SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_SILU | SIL_FLAG_ATTNRES */
} SilConfig;

#define SIL_FLAG_QKNORM  (1u << 0) /* Parameter-free per-head RMSNorm on Q, K after RoPE */
#define SIL_FLAG_VRES    (1u << 1) /* Value-Residual skip: V_l = 0.5*(V_l + V_0) for l >= 1 */
#define SIL_FLAG_SOFTCAP (1u << 2) /* Logit soft-capping: 30.0f * tanh(logits / 30.0f) */
#define SIL_FLAG_SILU    (1u << 3) /* Standard SwiGLU: silu(gate)*up instead of ReLU^2(gate)*up */
#define SIL_FLAG_ATTNRES   (1u << 4) /* Block Attention Residuals (arXiv:2603.15031) */
#define SIL_FLAG_FP32_HEAD (1u << 5) /* Keep lm_head in FP32 (omitted on disk when tied_embeddings != 0) */
#define SIL_FLAG_FP16_HEAD (1u << 6) /* Keep lm_head in FP16 (tied token_emb stored as FP16 on disk) */
#define SIL_FLAG_MOE       (1u << 7) /* Fine-Grained Sparse MoE (SilMoeConfig follows SilConfig on disk) */
#define SIL_ATTNRES_MAX_SRC 8
#define SIL_MOE_MAX_EXPERTS 32
#define SIL_MOE_MAX_TOPK    4
#define SIL_SOFTCAP_VAL  30.0f

typedef struct {
    int32_t n_experts;       /* e.g. 16 routed experts */
    int32_t top_k;           /* e.g. 2 active routed experts per token */
    int32_t d_ff_expert;     /* per-expert FFN width, e.g. 1024 or 1152 */
    int32_t d_ff_shared;     /* shared expert FFN width, e.g. 1024 (0 = none) */
    int32_t first_moe_layer; /* e.g. 1 (layers 0..first_moe_layer-1 dense d_ff) */
    int32_t reserved[3];     /* 0 */
} SilMoeConfig;

static inline int32_t sil_attnres_block_size(int32_t n_layers) {
    return (n_layers <= 6) ? 1 : ((n_layers + 5) / 6);
}

/* 16-byte aligned Split-SoA quantized matrix */
typedef struct {
    int32_t  rows;
    int32_t  cols;
    int32_t  padded_cols; /* multiple of 32 (Q4_0) or 80 (T158) */
    int32_t  quant_type;
    size_t   q_bytes;     /* padded to multiple of 128 bytes */
    size_t   s_count;     /* number of uint16_t scales, padded to multiple of 64 (128 bytes) */
    float*    f32;        /* valid when quant_type == SIL_QUANT_FP32 */
    uint16_t* f16;        /* valid when quant_type == SIL_QUANT_FP16 */
    uint8_t*  qs;         /* valid when quant_type != SIL_QUANT_FP32 */
    uint16_t* scales;     /* FP16 scales */
} SilMatrix;

typedef struct {
    float*    rms_att;     /* [d_model] */
    float*    rms_ffn;     /* [d_model] */
    float*    rms_sub_att;   /* [n_heads * head_dim] when use_subln != 0 */
    float*    rms_sub_ffn;   /* [d_ff] when use_subln != 0 */
    float*    attnres_att;   /* [d_model] when arch_flags & SIL_FLAG_ATTNRES */
    float*    attnres_ffn;   /* [d_model] when arch_flags & SIL_FLAG_ATTNRES */
    SilMatrix wq;         /* [n_heads * head_dim, d_model] */
    SilMatrix wk;         /* [n_kv_heads * head_dim, d_model] */
    SilMatrix wv;         /* [n_kv_heads * head_dim, d_model] */
    SilMatrix wo;         /* [d_model, n_heads * head_dim] */
    SilMatrix w1;         /* [d_ff, d_model] (dense or shared expert SwiGLU/ReLU2 gate) */
    SilMatrix w3;         /* [d_ff, d_model] (dense or shared expert up) */
    SilMatrix w2;         /* [d_model, d_ff] (dense or shared expert down) */
    /* Fine-Grained Sparse MoE fields (active when is_moe != 0) */
    int32_t    is_moe;
    float*     router_w;    /* [n_experts, d_model] FP32 */
    float*     router_bias; /* [n_experts] FP32 (aux-loss-free balancing bias) */
    SilMatrix* exp_w1;      /* [n_experts] each [d_ff_expert, d_model] */
    SilMatrix* exp_w3;      /* [n_experts] each [d_ff_expert, d_model] */
    SilMatrix* exp_w2;      /* [n_experts] each [d_model, d_ff_expert] */
} SilLayer;

typedef struct {
    SilConfig    cfg;
    SilMoeConfig moe;
    float*       token_emb;     /* [vocab_size, d_model] FP32 for embedding lookup */
    float*       rms_final;     /* [d_model] */
    float*       attnres_final; /* [d_model] when arch_flags & SIL_FLAG_ATTNRES */
    SilMatrix    lm_head;       /* [vocab_size, d_model] (in cfg.quant_type) */
    SilLayer*    layers;        /* [n_layers] */
} SilModel;

/* Aligned allocation helpers (64-byte cache-line aligned) */
void* sil_alloc_aligned(size_t bytes);
void  sil_free_aligned(void* ptr);

/* IEEE-754 FP16 <-> FP32 bit-exact software helpers */
uint16_t sil_fp32_to_fp16(float f);
float    sil_fp16_to_fp32(uint16_t h);

/* Matrix allocation & quantization */
void sil_matrix_alloc(SilMatrix* m, int32_t rows, int32_t cols, int32_t quant_type);
void sil_matrix_free(SilMatrix* m);
void sil_quantize_matrix(const float* src_f32, int32_t rows, int32_t cols, int32_t quant_type, SilMatrix* dst);

/* Model lifecycle */
SilModel* sil_model_create(const SilConfig* cfg);
SilModel* sil_model_create_moe(const SilConfig* cfg, const SilMoeConfig* moe);
void      sil_model_free(SilModel* m);
SilModel* sil_model_quantize(const SilModel* fp32_model, int32_t target_quant);
/* head_mode: 0=target_quant, 1=SIL_FLAG_FP32_HEAD, 2=SIL_FLAG_FP16_HEAD */
SilModel* sil_model_quantize_opts(const SilModel* fp32_model, int32_t target_quant, int head_mode);
SilModel* sil_model_create_synthetic(const SilConfig* cfg, uint32_t seed);
SilModel* sil_model_create_synthetic_moe(const SilConfig* cfg, const SilMoeConfig* moe, uint32_t seed);
SilModel* sil_model_create_synthetic_direct(const SilConfig* cfg, uint32_t seed);

/* Disk I/O */
int       sil_model_save(const SilModel* m, const char* path);
SilModel* sil_model_load(const char* path);

/* Stats */
typedef enum {
    SIL_KV_FP32 = 0,
    SIL_KV_FP16 = 1,
    SIL_KV_INT8 = 2
} SilKvType;

size_t      sil_model_active_bytes(const SilModel* m);
size_t      sil_kv_cache_bytes(const SilConfig* c, SilKvType kv_type);
const char* sil_quant_name(int32_t q);
const char* sil_kv_name(SilKvType kv_type);

/* Prompt-prefix KV snapshot (.silkv v1) for skipping repeated prefill on static prefixes. */
#define SIL_KV_MAGIC   0x564B4C53u /* "SLKV" */
#define SIL_KV_VERSION 1u

uint64_t sil_hash_tokens_fnv1a(const int32_t* tokens, int32_t n_tokens);
int      sil_kv_snapshot_write(const char* path, const SilConfig* cfg, SilKvType kv_type,
                               int32_t n_tokens, uint64_t prefix_hash,
                               const void* k_buf, const void* v_buf,
                               const float* k_scales, const float* v_scales);
int      sil_kv_snapshot_read(const char* path, const SilConfig* cfg, SilKvType kv_type,
                              int32_t* out_n_tokens, uint64_t* out_prefix_hash,
                              void* k_buf, void* v_buf,
                              float* k_scales, float* v_scales);

#ifdef __cplusplus
}
#endif

#endif
