#ifndef SIL_D3D12_PC_INTERNAL_H
#define SIL_D3D12_PC_INTERNAL_H

#include "backends/d3d12_pc/d3d12_pc_engine.h"
#include "backends/d3d12_pc/d3d12_pc_hal.h"
#include "layers/rope.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t as_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint32_t target_to_vendor(SilD3d12PcTarget t) {
    if (t == SIL_D3D12_PC_RDNA3) return 0x1002u;
    if (t == SIL_D3D12_PC_XE)    return 0x8086u;
    return 0u;
}

struct GpuBufPc {
    ID3D12Resource* res = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    uint64_t bytes = 0;
    void release() { if (res) { res->Release(); res = nullptr; } va = 0; bytes = 0; }
};

struct GpuMatPc {
    int32_t  rows = 0, cols = 0, padded_cols = 0, quant_type = 0;
    GpuBufPc w_or_q;
    GpuBufPc scales;
    void release() { w_or_q.release(); scales.release(); }
};

struct GpuLayerPc {
    GpuBufPc rms_att, rms_ffn, rms_sub_att, rms_sub_ffn;
    GpuBufPc ar_att, ar_ffn;
    GpuMatPc wqkv, wo, w1, w3, w2;
    int32_t  is_moe = 0;
    GpuBufPc router_w, router_bias;
    GpuMatPc exp_w1, exp_w3, exp_w2;
    uint32_t exp13_q_stride = 0, exp13_s_stride = 0;
    uint32_t exp2_q_stride = 0, exp2_s_stride = 0;
    void release() {
        rms_att.release(); rms_ffn.release(); rms_sub_att.release(); rms_sub_ffn.release();
        ar_att.release(); ar_ffn.release();
        wqkv.release(); wo.release();
        w1.release(); w3.release(); w2.release();
        router_w.release(); router_bias.release();
        exp_w1.release(); exp_w3.release(); exp_w2.release();
    }
};

struct SilD3d12PcState {
    SilD3d12Api api;
    SilD3d12PcAdapterInfo info;
    ID3D12CommandQueue*        queue = nullptr;
    ID3D12CommandAllocator*    alloc = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12RootSignature*       rs = nullptr;
    SilD3d12Fence              fence;

    /* PSOs */
    ID3D12PipelineState* pso_embed = nullptr;
    ID3D12PipelineState* pso_rmsnorm = nullptr;
    ID3D12PipelineState* pso_attnres = nullptr;
    ID3D12PipelineState* pso_gemv_fp32 = nullptr;
    ID3D12PipelineState* pso_gemv_fp16 = nullptr;
    ID3D12PipelineState* pso_gemv_q4 = nullptr;
    ID3D12PipelineState* pso_gemv_t158 = nullptr;
    ID3D12PipelineState* pso_gemv_glu_q4 = nullptr;
    ID3D12PipelineState* pso_gemv_glu_t158 = nullptr;
    ID3D12PipelineState* pso_gemm_fp32 = nullptr;
    ID3D12PipelineState* pso_gemm_fp16 = nullptr;
    ID3D12PipelineState* pso_gemm_q4 = nullptr;
    ID3D12PipelineState* pso_gemm_t158 = nullptr;
    ID3D12PipelineState* pso_ffn_act = nullptr;
    ID3D12PipelineState* pso_vec_add = nullptr;
    ID3D12PipelineState* pso_rope_kv = nullptr;
    ID3D12PipelineState* pso_kv_pack = nullptr;
    ID3D12PipelineState* pso_gqa_attn = nullptr;
    ID3D12PipelineState* pso_gqa_attn_sieve = nullptr;
    ID3D12PipelineState* pso_softcap = nullptr;
    ID3D12PipelineState* pso_argmax = nullptr;
    ID3D12PipelineState* pso_score_lp_ent = nullptr;
    ID3D12PipelineState* pso_moe_route = nullptr;
    ID3D12PipelineState* pso_embed_batch = nullptr;
    ID3D12PipelineState* pso_rope_kv_batch = nullptr;
    ID3D12PipelineState* pso_gqa_attn_batch = nullptr;
    ID3D12PipelineState* pso_moe_route_batch = nullptr;
    ID3D12PipelineState* pso_gemm_t158_moe = nullptr;
    ID3D12PipelineState* pso_gemm_fp32_moe = nullptr;
    ID3D12PipelineState* pso_moe_accum_batch = nullptr;
    ID3D12PipelineState* pso_argmax_batch = nullptr;

    SilConfig cfg = {};
    SilMoeConfig moe = {};
    SilKvType kv_type = SIL_KV_FP32;
    int       burst_mode = 0;
    uint32_t  kv_scale_off_bytes = 0;
    char      dev_name[256] = {};

    /* Model tensors on GPU */
    GpuBufPc    token_emb, rms_final, ar_final, rope_cos, rope_sin;
    GpuMatPc    lm_head;
    GpuLayerPc* layers = nullptr;

    /* Scratch & KV */
    GpuBufPc    x, xb, xb2, hb, hb2, qkv, q_rot, k_tmp, v_tmp, v0_cur, ar_pool, ar_p, logits, out_tok, moe_route_buf;
    GpuBufPc    px, pxb, pxb2, phb, phb2, pqkv, pv0, par_pool, par_p;
    GpuBufPc*   k_caches = nullptr;
    GpuBufPc*   v_caches = nullptr;
    GpuBufPc    sieve_active_pos;
    uint32_t    sieve_active_stride = 0;
    int         sieve_n_active = 0;

    /* Lazy batched decode (B <= 8) buffers */
    int             batch_max_b = 0;
    int             batch_max_gen = 0;
    GpuBufPc        pq_rot, b_logits, b_out_tok, b_moe_route_buf, b_moe_hb, b_moe_hb2, b_moe_out, b_sh_out;
    GpuBufPc*       b_k_caches = nullptr;
    GpuBufPc*       b_v_caches = nullptr;
    ID3D12Resource* b_rb_tok = nullptr;

    /* Chunked staging & readback */
    ID3D12Resource* up_stage = nullptr;
    uint64_t        up_cap = 0;
    void*           up_ptr = nullptr;
    ID3D12Resource* rb_tok = nullptr;
    ID3D12Resource* rb_logits = nullptr;

    bool init_buf(GpuBufPc* b, uint64_t bytes);
    bool upload_bytes(GpuBufPc* dst, const void* src, uint64_t bytes);
    bool upload_mat(GpuMatPc* dst, const SilMatrix* m);
    bool upload_mat_array(GpuMatPc* dst, uint32_t* out_q_stride, uint32_t* out_s_stride,
                          const SilMatrix* arr, int32_t n_exp);
    bool upload_mat_concat3(GpuMatPc* dst, const SilMatrix* a, const SilMatrix* b, const SilMatrix* c);
    void set_consts(const uint32_t c[16]);
    void set_srv(uint32_t slot, D3D12_GPU_VIRTUAL_ADDRESS va);
    void set_uav(uint32_t slot, D3D12_GPU_VIRTUAL_ADDRESS va);
    void dispatch_rmsnorm(const GpuBufPc* in_x, const GpuBufPc* w, GpuBufPc* out,
                          uint32_t n, uint32_t B);
    void dispatch_gemv_ex(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
                          uint32_t out_off, uint32_t accum,
                          uint32_t route_slot, uint32_t q_stride, uint32_t s_stride,
                          uint32_t apply_route_w, const GpuBufPc* route_buf);
    void dispatch_gemv(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
                       uint32_t out_off, uint32_t accum);
    void dispatch_gemv_glu_ex(const GpuMatPc* w1, const GpuMatPc* w3, const GpuBufPc* in_x,
                              GpuBufPc* out_hb, GpuBufPc* tmp_hb2, uint32_t is_silu,
                              uint32_t route_slot, uint32_t q_stride, uint32_t s_stride,
                              const GpuBufPc* route_buf);
    void dispatch_gemv_glu(const GpuMatPc* w1, const GpuMatPc* w3, const GpuBufPc* in_x,
                           GpuBufPc* out_hb, GpuBufPc* tmp_hb2, uint32_t is_silu);
    void dispatch_gemm(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
                       uint32_t B, uint32_t out_stride, uint32_t in_stride);
    void dispatch_moe_gemm_batch(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
                                 uint32_t B, uint32_t K, uint32_t n_exp,
                                 uint32_t out_str, uint32_t in_str,
                                 uint32_t q_stride, uint32_t s_stride,
                                 uint32_t in_from_slot, uint32_t apply_rw,
                                 const GpuBufPc* route_buf);
    void release_batch_buffers();
    bool ensure_batch_buffers(int need_b, int need_gen);
    bool can_batch_moe_prefill() const;
    bool ensure_moe_batch_scratch(int need_b);
    void record_forward_step_batch(const int32_t* first_tokens, uint32_t B, int32_t pos,
                                   int read_tok_from_gpu, uint32_t step_idx,
                                   float temp, float min_p, uint32_t rng_seed);
    void dispatch_attnres(const GpuBufPc* w_q, uint32_t n_comp, uint32_t has_p,
                          uint32_t dst_off, uint32_t mode, GpuBufPc* out_buf,
                          uint32_t B = 1u, const GpuBufPc* src_pool = nullptr, const GpuBufPc* src_p = nullptr);
    void record_forward_step(int32_t token, int32_t pos, int read_tok_from_gpu, uint32_t out_slot, int skip_lm,
                             float temp = 0.0f, float min_p = 0.0f, uint32_t rng_seed = 0u);
    ~SilD3d12PcState();
};

#endif
