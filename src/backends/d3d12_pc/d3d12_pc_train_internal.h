#ifndef SIL_D3D12_PC_TRAIN_INTERNAL_H
#define SIL_D3D12_PC_TRAIN_INTERNAL_H

#include "backends/d3d12_pc/d3d12_pc_engine.h"
#include "backends/d3d12_pc/d3d12_pc_hal.h"
#include "core/platform.h"
#include "layers/rope.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t as_u32_tr(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint32_t xorshift32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline float rand_normalish(uint32_t* s, float scale) {
    float r = ((float)(xorshift32(s) & 0xFFFFu) / 32767.5f) - 1.0f;
    return r * scale;
}

struct TrBuf {
    ID3D12Resource* res = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    uint64_t bytes = 0;
    void release() { if (res) { res->Release(); res = nullptr; } va = 0; bytes = 0; }
};

struct TrCtx {
    SilD3d12Api api;
    SilD3d12PcAdapterInfo info;
    ID3D12CommandQueue*        queue = nullptr;
    ID3D12CommandAllocator*    alloc = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12RootSignature*       rs = nullptr;
    SilD3d12Fence              fence;

    ID3D12PipelineState* pso_sgemm = nullptr;
    ID3D12PipelineState* pso_zero = nullptr;
    ID3D12PipelineState* pso_add = nullptr;
    ID3D12PipelineState* pso_ste = nullptr;
    ID3D12PipelineState* pso_emb_f = nullptr;
    ID3D12PipelineState* pso_emb_b = nullptr;
    ID3D12PipelineState* pso_rms_f = nullptr;
    ID3D12PipelineState* pso_rms_dx = nullptr;
    ID3D12PipelineState* pso_rms_dw = nullptr;
    ID3D12PipelineState* pso_rope = nullptr;
    ID3D12PipelineState* pso_attn_f = nullptr;
    ID3D12PipelineState* pso_attn_dq = nullptr;
    ID3D12PipelineState* pso_attn_dkv = nullptr;
    ID3D12PipelineState* pso_glu_f = nullptr;
    ID3D12PipelineState* pso_glu_b = nullptr;
    ID3D12PipelineState* pso_ce = nullptr;
    ID3D12PipelineState* pso_adamw = nullptr;
    ID3D12PipelineState* pso_gnorm = nullptr;

    ID3D12Resource* stage_up = nullptr;
    uint64_t        stage_up_cap = 0;
    void*           stage_up_ptr = nullptr;
    ID3D12Resource* stage_rb = nullptr;
    uint64_t        stage_rb_cap = 0;

    bool init(uint32_t want_vendor, const char* kernel_dir);
    bool alloc_buf(TrBuf* b, uint64_t bytes);
    bool ensure_up(uint64_t bytes);
    bool ensure_rb(uint64_t bytes);
    void upload(TrBuf* dst, const void* src, uint64_t bytes);
    void download(const TrBuf* src, void* dst, uint64_t bytes);
    void begin();
    void end_and_wait();
    void pc(const uint32_t c[16]);
    void srv(uint32_t s, D3D12_GPU_VIRTUAL_ADDRESS va);
    void uav(uint32_t s, D3D12_GPU_VIRTUAL_ADDRESS va);
    void bar();
    void bar_transition(ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after);
    void zero(TrBuf* b, uint32_t floats);
    void sgemm(const TrBuf* A, const TrBuf* B, TrBuf* C, uint32_t M, uint32_t N, uint32_t K, uint32_t mode, uint32_t accum);
    void add_into(TrBuf* dst_io, const TrBuf* src, uint32_t n);
    void ste(const TrBuf* w, TrBuf* wq, uint32_t rows, uint32_t cols);
    void rms_fwd(const TrBuf* X, const TrBuf* W, TrBuf* Y, TrBuf* inv_r, uint32_t BS, uint32_t n, float eps);
    void rms_bwd(const TrBuf* dY, const TrBuf* X, const TrBuf* W, const TrBuf* inv_r,
                 TrBuf* dX, TrBuf* dW, uint32_t BS, uint32_t n, uint32_t accum_dx);
    void rope(TrBuf* QK, const TrBuf* rcos, const TrBuf* rsin, uint32_t BS, uint32_t S, uint32_t nh, uint32_t hd, uint32_t is_bwd);
    void adamw(TrBuf* W, TrBuf* M, TrBuf* V, const TrBuf* G, uint32_t n,
               float lr, float wd, float bc1, float bc2, float gs);
    void gnorm(const TrBuf* G, TrBuf* out_sq, uint32_t n);
    ~TrCtx();
};

struct ParamTensor {
    uint32_t rows = 0, cols = 0, n = 0;
    int      quant = 0; /* 1 = apply STE QAT when qat_active */
    TrBuf    w, wq, g, m, v;
    const TrBuf* fwd_w(int qat) const { return (quant && qat) ? &wq : &w; }
    void init(TrCtx& ctx, uint32_t r, uint32_t c, int q, const float* data);
    void release() { w.release(); wq.release(); g.release(); m.release(); v.release(); }
};

struct TrLayer {
    ParamTensor rms_att, rms_ffn;
    ParamTensor wq, wk, wv, wo, w1, w3, w2;
    TrBuf x_in, xn_att, inv_att, q, k, v, ao, attn_out, lse, dvec, x_mid, xn_ffn, inv_ffn, g_out, u_out, ffn_act;
    void release() {
        rms_att.release(); rms_ffn.release();
        wq.release(); wk.release(); wv.release(); wo.release();
        w1.release(); w3.release(); w2.release();
        x_in.release(); xn_att.release(); inv_att.release(); q.release(); k.release(); v.release();
        ao.release(); attn_out.release(); lse.release(); dvec.release(); x_mid.release();
        xn_ffn.release(); inv_ffn.release(); g_out.release(); u_out.release(); ffn_act.release();
    }
};


SilModel* export_d3d12_fp32_model(TrCtx& ctx, const SilConfig* cfg, int tied,
                                  ParamTensor& p_emb, ParamTensor& p_rms_f,
                                  ParamTensor& p_lm, TrLayer* layers);
int32_t* load_eval_tail_tokens(const SilBpe* bpe, const char* path, size_t min_toks, size_t* out_n);
void d3d12_tr_record_fwd(TrCtx& ctx, const SilConfig* cfg, TrLayer* layers,
                         ParamTensor& p_emb, ParamTensor& p_rms_f, ParamTensor* lm_ptr,
                         TrBuf& ids_in, TrBuf& rope_cos, TrBuf& rope_sin,
                         TrBuf& x_f, TrBuf& d_tmp, TrBuf& inv_f, TrBuf& logits,
                         uint32_t B, uint32_t S, uint32_t BS, uint32_t L,
                         uint32_t d, uint32_t V, uint32_t nh, uint32_t n_kv, uint32_t hd,
                         uint32_t qdim, uint32_t kvdim, uint32_t dff, int qat);

#endif
