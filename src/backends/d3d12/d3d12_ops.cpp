#include "backends/d3d12/d3d12_internal.hpp"

#include <math.h>

void d3d12_uav_barrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* res) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cl->ResourceBarrier(1, &b);
}

void d3d12_uav_barrier_batch(ID3D12GraphicsCommandList* cl, ID3D12Resource* const* res, UINT count) {
    D3D12_RESOURCE_BARRIER b[4] = {};
    for (UINT i = 0; i < count && i < 4; i++) {
        b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b[i].UAV.pResource = res[i];
    }
    if (count > 0) cl->ResourceBarrier(count > 4 ? 4 : count, b);
}

void d3d12_dispatch_gemv_ex(SilD3d12State* g, const GpuMatrix* w, const GpuBuf* x, GpuBuf* y, int add_res, int do_barrier) {
    RootConsts rc = {};
    rc.p0 = (uint32_t)w->rows;
    rc.p1 = (uint32_t)w->padded_cols;
    rc.p2 = add_res ? 1u : 0u;

    if (w->quant_type == SIL_QUANT_FP32) {
        g->list->SetPipelineState(g->pso_gemv_fp32);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch((UINT)w->rows, 1, 1);
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        int is_pow2_k = (w->padded_cols >= 1024 && w->padded_cols <= 2048 && (w->padded_cols & (w->padded_cols - 1)) == 0);
        int use_w64 = (w->rows <= 4096 && is_pow2_k && g->pso_gemv_q4_w64);
        g->list->SetPipelineState(use_w64 ? g->pso_gemv_q4_w64 : g->pso_gemv_q4);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, w->scales.va);
        g->list->SetComputeRootShaderResourceView(3, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch(use_w64 ? (UINT)((w->rows + 3) / 4) : (UINT)((w->rows + 31) / 32), 1, 1);
    } else {
        int use_2r = (w->rows >= 2048 && g->pso_gemv_t158_2r);
        g->list->SetPipelineState(use_2r ? g->pso_gemv_t158_2r : g->pso_gemv_t158);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, w->scales.va);
        g->list->SetComputeRootShaderResourceView(3, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch(use_2r ? (UINT)((w->rows + 127) / 128) : (UINT)((w->rows + 63) / 64), 1, 1);
    }
    if (do_barrier) d3d12_uav_barrier(g->list, y->res);
}

void d3d12_dispatch_gemv(SilD3d12State* g, const GpuMatrix* w, const GpuBuf* x, GpuBuf* y, int add_res) {
    d3d12_dispatch_gemv_ex(g, w, x, y, add_res, 1);
}

void d3d12_dispatch_gemm_prefill(SilD3d12State* g, const GpuMatrix* w, const GpuBuf* x, GpuBuf* y,
                                 int add_res, uint32_t batch, uint32_t x_stride_f32, uint32_t y_stride_f32, int do_barrier) {
    RootConsts rc = {};
    rc.p0 = (uint32_t)w->rows;
    rc.p1 = (uint32_t)w->padded_cols;
    rc.p2 = add_res ? 1u : 0u;
    rc.p3 = batch;
    rc.p4 = x_stride_f32;
    rc.p5 = y_stride_f32;

    if (w->quant_type == SIL_QUANT_FP32) {
        g->list->SetPipelineState(g->pso_gemm_fp32);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch((UINT)w->rows, 1, 1);
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        g->list->SetPipelineState(g->pso_gemm_q4);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, w->scales.va);
        g->list->SetComputeRootShaderResourceView(3, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch((UINT)((w->rows + 63) / 64), 1, 1);
    } else {
        g->list->SetPipelineState(g->pso_gemm_t158);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, w->scales.va);
        g->list->SetComputeRootShaderResourceView(3, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch((UINT)((w->rows + 63) / 64), 1, 1);
    }
    if (do_barrier) d3d12_uav_barrier(g->list, y->res);
}

void d3d12_dispatch_gemm_prefill_glu(SilD3d12State* g, const GpuMatrix* w1, const GpuMatrix* w3, const GpuBuf* x, GpuBuf* y,
                                     int use_silu, uint32_t batch, uint32_t x_stride_f32, uint32_t y_stride_f32) {
    RootConsts rc = {};
    rc.p0 = (uint32_t)w1->rows;
    rc.p1 = (uint32_t)w1->padded_cols;
    rc.p2 = use_silu ? 1u : 0u;
    rc.p3 = batch;
    rc.p4 = x_stride_f32;
    rc.p5 = y_stride_f32;
    g->list->SetPipelineState((w1->quant_type == SIL_QUANT_Q4_0) ? g->pso_gemm_q4_glu : g->pso_gemm_t158_glu);
    g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    g->list->SetComputeRootShaderResourceView(1, w1->qs.va);
    g->list->SetComputeRootShaderResourceView(2, w1->scales.va);
    g->list->SetComputeRootShaderResourceView(3, w3->qs.va);
    g->list->SetComputeRootShaderResourceView(4, w3->scales.va);
    g->list->SetComputeRootShaderResourceView(5, x->va);
    g->list->SetComputeRootUnorderedAccessView(6, y->va);
    g->list->Dispatch((UINT)((w1->rows + 63) / 64), 1, 1);
    d3d12_uav_barrier(g->list, y->res);
}

bool d3d12_ensure_prefill_scratch(SilD3d12State* g) {
    if (g->prefill_inited) return true;
    const SilConfig* c = &g->m->cfg;
    uint32_t q_dim  = (uint32_t)(c->n_heads * c->head_dim);
    uint32_t kv_dim = (uint32_t)(c->n_kv_heads * c->head_dim);
    auto pad_prefill_stride = [](uint32_t dim) -> uint32_t {
        uint32_t p80 = ((dim + 79u) / 80u) * 80u;
        return (p80 + 63u) & ~63u;
    };
    g->px_stride   = pad_prefill_stride((uint32_t)c->d_model);
    g->pq_stride   = pad_prefill_stride(q_dim);
    g->pk_stride   = pad_prefill_stride(kv_dim);
    g->pqkv_stride = pad_prefill_stride(q_dim + 2u * kv_dim);
    g->phb_stride  = pad_prefill_stride((uint32_t)c->d_ff);
    bool ok = d3d12_create_default_buf(g->dev, (uint64_t)16u * g->px_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->px)
           && d3d12_create_default_buf(g->dev, (uint64_t)16u * g->px_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pxb)
           && d3d12_create_default_buf(g->dev, (uint64_t)16u * g->pq_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pxb2)
           && d3d12_create_default_buf(g->dev, (uint64_t)16u * g->phb_stride * 4ull,  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->phb)
           && d3d12_create_default_buf(g->dev, (uint64_t)16u * g->phb_stride * 4ull,  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->phb2)
           && d3d12_create_default_buf(g->dev, (uint64_t)16u * g->pq_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pq)
           && d3d12_create_default_buf(g->dev, (uint64_t)16u * g->pk_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pk)
           && d3d12_create_default_buf(g->dev, (uint64_t)16u * g->pk_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pv)
           && d3d12_create_default_buf(g->dev, (uint64_t)16u * g->pqkv_stride * 4ull, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pqkv);
    if (ok) g->prefill_inited = 1;
    return ok;
}

bool d3d12_ensure_batch_logits_scratch(SilD3d12State* g) {
    if (!d3d12_ensure_prefill_scratch(g)) return false;
    if (g->spec_inited) return true;
    uint32_t V = (uint32_t)g->m->cfg.vocab_size;
    g->plogits_stride = (V + 63u) & ~63u;
    bool ok = d3d12_create_default_buf(g->dev, (uint64_t)8u * g->plogits_stride * 4ull,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->plogits)
           && d3d12_create_readback_buf(g->dev, (uint64_t)8u * g->plogits_stride * 4ull, &g->rb_batch_logits);
    if (ok) g->spec_inited = 1;
    return ok;
}

bool d3d12_ensure_splitk_scratch(SilD3d12State* g) {
    if (g->splitk_inited) return true;
    const SilConfig* c = &g->m->cfg;
    uint64_t out_b = 16ull * (uint64_t)c->n_heads * (uint64_t)c->head_dim * 4ull;
    uint64_t ml_b  = 16ull * (uint64_t)c->n_heads * 2ull * 4ull;
    bool ok = d3d12_create_default_buf(g->dev, out_b, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->splitk_out)
           && d3d12_create_default_buf(g->dev, ml_b,  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->splitk_ml);
    if (ok) g->splitk_inited = 1;
    return ok;
}

void d3d12_dispatch_gqa_attn(SilD3d12State* g, D3D12_GPU_VIRTUAL_ADDRESS q_va, int32_t l,
                             D3D12_GPU_VIRTUAL_ADDRESS dst_va, ID3D12Resource* dst_res,
                             int32_t pos, int do_barrier) {
    const SilConfig* c = &g->m->cfg;
    uint32_t num_splits = (pos >= 512) ? 8u : ((pos >= 128) ? 4u : ((pos >= 64) ? 2u : 1u));
    RootConsts rc = {};
    rc.p1 = (uint32_t)c->n_heads;
    rc.p2 = (uint32_t)c->n_kv_heads;
    rc.p3 = (uint32_t)c->head_dim;
    rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
    rc.p5 = g->kv_i8_scale_off;
    rc.f0 = 1.0f / sqrtf((float)c->head_dim);

    if (num_splits > 1u && g->pso_gqa_splitk && g->pso_gqa_reduce && d3d12_ensure_splitk_scratch(g)) {
        rc.p0 = ((uint32_t)pos & 0xFFFFFFu) | (num_splits << 24u);
        g->list->SetPipelineState(g->pso_gqa_splitk);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, q_va);
        g->list->SetComputeRootShaderResourceView(2, g->k_caches[l].va);
        g->list->SetComputeRootShaderResourceView(3, g->v_caches[l].va);
        g->list->SetComputeRootUnorderedAccessView(6, g->splitk_out.va);
        g->list->SetComputeRootUnorderedAccessView(7, g->splitk_ml.va);
        g->list->Dispatch((UINT)c->n_heads, (UINT)num_splits, 1);
        ID3D12Resource* sk_res[2] = { g->splitk_out.res, g->splitk_ml.res };
        d3d12_uav_barrier_batch(g->list, sk_res, 2);

        RootConsts rrc = {};
        rrc.p0 = num_splits;
        rrc.p1 = (uint32_t)c->n_heads;
        rrc.p2 = (uint32_t)c->head_dim;
        g->list->SetPipelineState(g->pso_gqa_reduce);
        g->list->SetComputeRoot32BitConstants(0, 8, &rrc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->splitk_out.va);
        g->list->SetComputeRootShaderResourceView(2, g->splitk_ml.va);
        g->list->SetComputeRootUnorderedAccessView(6, dst_va);
        g->list->Dispatch((UINT)c->n_heads, 1, 1);
    } else {
        rc.p0 = (uint32_t)pos;
        g->list->SetPipelineState(g->pso_gqa_attn);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, q_va);
        g->list->SetComputeRootShaderResourceView(2, g->k_caches[l].va);
        g->list->SetComputeRootShaderResourceView(3, g->v_caches[l].va);
        g->list->SetComputeRootUnorderedAccessView(6, dst_va);
        g->list->Dispatch((UINT)c->n_heads, 1, 1);
    }
    if (do_barrier) d3d12_uav_barrier(g->list, dst_res);
}
