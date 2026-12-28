#ifndef SHALE_D3D12_INTERNAL_HPP
#define SHALE_D3D12_INTERNAL_HPP

#include "backends/d3d12/d3d12_engine.h"
#include "core/platform.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <d3dcompiler.h>
#include <stddef.h>
#include <stdint.h>

template <typename T>
static inline void SafeRel(T*& p) {
    if (p) { p->Release(); p = nullptr; }
}

typedef HRESULT (WINAPI *PFN_ShaleD3D12CreateDevice)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
typedef HRESULT (WINAPI *PFN_ShaleD3D12SerializeRootSig)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
typedef HRESULT (WINAPI *PFN_ShaleD3DCompile)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);

struct GpuBuf {
    ID3D12Resource* res = nullptr;
    uint64_t        size = 0;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
};

struct RootConsts {
    uint32_t p0, p1, p2, p3, p4, p5;
    float    f0, f1;
};

struct GpuMatrix {
    int32_t quant_type = 0;
    int32_t rows = 0;
    int32_t padded_cols = 0;
    GpuBuf  qs;     /* FP32 data, Q4_0 qs, or T158 qs */
    GpuBuf  scales; /* FP16 scales */
};

struct GpuLayer {
    GpuBuf    rms_att;
    GpuBuf    rms_ffn;
    GpuMatrix wq, wk, wv, wqkv, wo, w1, w3, w2;
    int       has_wqkv = 0;
};

struct SilD3d12State {
    const SilModel* m = nullptr;
    SilKvType       kv_type = SIL_KV_FP32;
    uint32_t        kv_i8_scale_off = 0;
    char            dev_name[128] = {0};

    ID3D12Device*              dev = nullptr;
    ID3D12CommandQueue*        queue = nullptr;
    ID3D12CommandAllocator*    alloc = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    ID3D12RootSignature*       rs = nullptr;
    ID3D12Fence*               fence = nullptr;
    UINT64                     fence_val = 0;
    HANDLE                     fence_ev = nullptr;

    ID3D12PipelineState* pso_embed = nullptr;
    ID3D12PipelineState* pso_rmsnorm = nullptr;
    ID3D12PipelineState* pso_gemv_fp32 = nullptr;
    ID3D12PipelineState* pso_gemv_q4 = nullptr;
    ID3D12PipelineState* pso_gemv_q4_w64 = nullptr;
    ID3D12PipelineState* pso_gemv_q4_glu = nullptr;
    ID3D12PipelineState* pso_gemv_q4_glu_w64 = nullptr;
    ID3D12PipelineState* pso_gemv_t158 = nullptr;
    ID3D12PipelineState* pso_gemv_t158_2r = nullptr;
    ID3D12PipelineState* pso_gemv_t158_direct = nullptr;
    ID3D12PipelineState* pso_gemv_t158_glu = nullptr;
    ID3D12PipelineState* pso_gemm_fp32 = nullptr;
    ID3D12PipelineState* pso_gemm_q4 = nullptr;
    ID3D12PipelineState* pso_gemm_q4_glu = nullptr;
    ID3D12PipelineState* pso_gemm_t158 = nullptr;
    ID3D12PipelineState* pso_gemm_t158_glu = nullptr;
    ID3D12PipelineState* pso_rope_kv = nullptr;
    ID3D12PipelineState* pso_rope_kv_i8 = nullptr;
    ID3D12PipelineState* pso_gqa_attn = nullptr;
    ID3D12PipelineState* pso_gqa_splitk = nullptr;
    ID3D12PipelineState* pso_gqa_reduce = nullptr;
    ID3D12PipelineState* pso_ffn_act = nullptr;
    ID3D12PipelineState* pso_softcap = nullptr;
    ID3D12PipelineState* pso_argmax = nullptr;

    GpuBuf     token_emb;
    int        token_emb_fp16 = 0;
    int        token_emb_cpu_fallback = 0;
    ID3D12Resource* emb_row_up = nullptr;
    void*           emb_row_up_ptr = nullptr;
    uint64_t        emb_row_up_cap = 0;
    GpuBuf     rms_final;
    GpuBuf     rope_cos;
    GpuBuf     rope_sin;
    GpuMatrix  lm_head;
    GpuLayer*  layers = nullptr;

    /* Scratch & KV */
    GpuBuf     x, xb, xb2, hb, hb2, q, k, v, qkv, logits, out_tok;
    GpuBuf     px, pxb, pxb2, phb, phb2, pq, pk, pv, pqkv, plogits;
    GpuBuf     splitk_out, splitk_ml;
    int        prefill_inited = 0;
    int        spec_inited = 0;
    int        splitk_inited = 0;
    uint32_t   px_stride = 0, pq_stride = 0, pk_stride = 0, pqkv_stride = 0, phb_stride = 0, plogits_stride = 0;
    GpuBuf*    k_caches = nullptr;
    GpuBuf*    v_caches = nullptr;

    ID3D12Resource* rb_tok = nullptr;
    ID3D12Resource* rb_logits = nullptr;
    ID3D12Resource* rb_burst = nullptr;
    ID3D12Resource* rb_xb = nullptr;
    ID3D12Resource* rb_batch_logits = nullptr;
    ID3D12Resource* up_stage = nullptr;
    uint64_t        up_stage_cap = 0;
    void*           up_stage_ptr = nullptr;
};

struct D3d12DecodeProf {
    ID3D12QueryHeap* heap;
    int              next_slot;
    int              span_cat[512];
    int              span_s0[512];
    int              span_s1[512];
    int              n_spans;
};

/* Context, memory, shader cache & upload helpers (d3d12_ctx.cpp) */
bool d3d12_create_default_buf(ID3D12Device* dev, uint64_t bytes, D3D12_RESOURCE_FLAGS flags, GpuBuf* out);
bool d3d12_create_upload_buf(ID3D12Device* dev, uint64_t bytes, ID3D12Resource** out_res, void** out_ptr);
bool d3d12_create_readback_buf(ID3D12Device* dev, uint64_t bytes, ID3D12Resource** out_res);
bool d3d12_create_pso_from_bytecode(ID3D12Device* dev, ID3D12RootSignature* rs,
                                    const uint8_t* bc, size_t sz, ID3D12PipelineState** out_pso);
void d3d12_free_upload_stage(SilD3d12State* g);
bool d3d12_upload_to_buf_region(SilD3d12State* g, GpuBuf* dst, uint64_t dst_off, const void* data, size_t bytes);
bool d3d12_upload_to_buf(SilD3d12State* g, const void* data, size_t bytes, GpuBuf* dst,
                         D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE);
bool d3d12_upload_to_buf_fp16(SilD3d12State* g, const float* src, size_t n_elems, GpuBuf* dst);

/* Dispatch & scratch helpers (d3d12_ops.cpp) */
void d3d12_uav_barrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* res);
void d3d12_uav_barrier_batch(ID3D12GraphicsCommandList* cl, ID3D12Resource* const* res, UINT count);
void d3d12_dispatch_gemv_ex(SilD3d12State* g, const GpuMatrix* w, const GpuBuf* x, GpuBuf* y, int add_res, int do_barrier);
void d3d12_dispatch_gemv(SilD3d12State* g, const GpuMatrix* w, const GpuBuf* x, GpuBuf* y, int add_res);
void d3d12_dispatch_gemm_prefill(SilD3d12State* g, const GpuMatrix* w, const GpuBuf* x, GpuBuf* y,
                                 int add_res, uint32_t batch, uint32_t x_stride_f32, uint32_t y_stride_f32, int do_barrier);
void d3d12_dispatch_gemm_prefill_glu(SilD3d12State* g, const GpuMatrix* w1, const GpuMatrix* w3, const GpuBuf* x, GpuBuf* y,
                                     int use_silu, uint32_t batch, uint32_t x_stride_f32, uint32_t y_stride_f32);
bool d3d12_ensure_prefill_scratch(SilD3d12State* g);
bool d3d12_ensure_batch_logits_scratch(SilD3d12State* g);
bool d3d12_ensure_splitk_scratch(SilD3d12State* g);
void d3d12_dispatch_gqa_attn(SilD3d12State* g, D3D12_GPU_VIRTUAL_ADDRESS q_va, int32_t l,
                             D3D12_GPU_VIRTUAL_ADDRESS dst_va, ID3D12Resource* dst_res,
                             int32_t pos, int do_barrier);

#endif /* SHALE_D3D12_INTERNAL_HPP */
