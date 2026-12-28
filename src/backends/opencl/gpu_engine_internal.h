#ifndef SIL_GPU_ENGINE_INTERNAL_H
#define SIL_GPU_ENGINE_INTERNAL_H

#include "backends/opencl/gpu_engine.h"
#include "core/platform.h"
#if SIL_HAVE_OPENCL
#include "backends/opencl/ocl_dyn.h"
#include "layers/rope.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GPU_MAX_BATCH 8

typedef struct {
    cl_mem qs;
    cl_mem scales;
    int32_t rows, cols, pcols;
} GpuMat;

typedef struct {
    cl_mem rms_att, rms_ffn;
    cl_mem rms_sub_att, rms_sub_ffn;
    GpuMat wq, wk, wv, wo, w1, w3, w2;
} GpuLayer;

struct SilGpuState {
    const SilModel* m;
    SilGpuBackend backend;
    SilKvType kv_type;
    char dev_name[256];

    cl_platform_id   plat;
    cl_device_id     dev;
    cl_context       ctx;
    cl_command_queue queue;
    cl_program       prog;

    /* Per-tensor buffers for Fused / HD4000 backends */
    cl_mem d_token_emb;
    cl_mem d_rms_final;
    GpuMat d_lm_head;
    GpuLayer* d_layers;

    /* Packed mega buffers (GT740M_MEGA) */
    cl_mem d_all_norms;
    cl_mem d_all_qs;
    cl_mem d_all_scales;
    cl_mem d_layer_meta;
    cl_mem d_bar_cnt;
    cl_mem d_bar_gen;
    int    mega_lm_qoff;
    int    mega_lm_soff;
    int    mega_rms_final_off;
    size_t mega_lws;

    /* Shared activation & KV buffers (sized for GPU_MAX_BATCH) */
    cl_mem d_rope_cos, d_rope_sin;
    cl_mem d_x, d_xb, d_xb2, d_hb, d_hb2, d_q, d_k, d_v;
    cl_mem d_att, d_k_cache, d_v_cache, d_logits, d_out_tok, d_batch_toks;

    /* Zero-copy pinned host pointers for HD4000 readback */
    void*  zero_logits_ptr;
    void*  zero_tok_ptr;

    /* Kernels */
    cl_kernel k_embed, k_rmsnorm, k_gemv, k_ffn_gate_up, k_rope_kv, k_qknorm_vres, k_attn, k_swiglu, k_softcap, k_argmax;
    cl_kernel k_embed_batch, k_rmsnorm_batch, k_gemm_batch, k_rope_kv_batch, k_qknorm_vres_batch, k_attn_batch, k_swiglu_batch, k_argmax_batch;
    cl_kernel k_mega;
};

static inline size_t align128(size_t v) { return (v + 127u) & ~127u; }

void gpu_enqueue_gemv(SilGpuState* st, const GpuMat* gm, cl_mem x, cl_mem y, int add_res);
void gpu_enqueue_ffn_gate_up(SilGpuState* st, const GpuMat* w1, const GpuMat* w3, cl_mem x, cl_mem y);
void gpu_enqueue_mega_tokens(SilGpuState* st, int32_t start_tok, int32_t start_pos, int n_steps_arg);
void gpu_enqueue_ffn_shale_relu2(SilGpuState* st, const GpuLayer* G);
void gpu_enqueue_ffn_compat_silu(SilGpuState* st, const GpuLayer* G);

#endif /* SIL_HAVE_OPENCL */
#endif
