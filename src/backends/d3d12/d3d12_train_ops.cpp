#include "backends/d3d12/d3d12_train_internal.hpp"

#include <math.h>
#include <stdio.h>

void d3d12_train_free_ctx(D3d12TrainCtx* c) {
    if (!c) return;
    SafeRelT(c->pso_sgemm_nn); SafeRelT(c->pso_sgemm_nt); SafeRelT(c->pso_sgemm_tn);
    SafeRelT(c->pso_sgemm_nn_128); SafeRelT(c->pso_sgemm_nt_128); SafeRelT(c->pso_sgemm_tn_128);
    SafeRelT(c->pso_sgemm_nn_128x64); SafeRelT(c->pso_sgemm_nt_128x64); SafeRelT(c->pso_sgemm_tn_128x64);
    SafeRelT(c->pso_ste_t158); SafeRelT(c->pso_emb_fwd); SafeRelT(c->pso_emb_bwd);
    SafeRelT(c->pso_rms_fwd); SafeRelT(c->pso_rms_dx); SafeRelT(c->pso_rms_dw);
    SafeRelT(c->pso_rope); SafeRelT(c->pso_attn_fwd); SafeRelT(c->pso_attn_dq); SafeRelT(c->pso_attn_dkv);
    SafeRelT(c->pso_attn_fwd_64); SafeRelT(c->pso_attn_dq_64); SafeRelT(c->pso_attn_dkv_64);
    SafeRelT(c->pso_attn_fwd_tile64); SafeRelT(c->pso_attn_dq_tile64); SafeRelT(c->pso_attn_dkv_tile64);
    SafeRelT(c->pso_attn_fwd_tile32); SafeRelT(c->pso_attn_dq_tile32); SafeRelT(c->pso_attn_dkv_tile32);
    SafeRelT(c->pso_glu_fwd); SafeRelT(c->pso_glu_bwd); SafeRelT(c->pso_vec_add);
    SafeRelT(c->pso_zero); SafeRelT(c->pso_ce); SafeRelT(c->pso_adamw);
    SafeRelT(c->pso_muon_prep); SafeRelT(c->pso_muon_frob_part); SafeRelT(c->pso_muon_frob_inv);
    SafeRelT(c->pso_muon_scale); SafeRelT(c->pso_muon_axpby); SafeRelT(c->pso_muon_apply);
    SafeRelT(c->ts_rb); SafeRelT(c->ts_heap);
    if (c->fence_ev) CloseHandle(c->fence_ev);
    SafeRelT(c->fence); SafeRelT(c->rs); SafeRelT(c->list); SafeRelT(c->alloc);
    SafeRelT(c->queue); SafeRelT(c->dev);
    free(c);
}

void d3d12_train_dispatch_sgemm_ex(D3d12TrainCtx* c, int trans_a, int trans_b,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   const TrainBuf* A, const TrainBuf* B, TrainBuf* C,
                                   float alpha, float beta, bool barrier, const TrainBuf* D_res) {
    TrainRC rc = {};
    rc.p0 = M; rc.p1 = N; rc.p2 = K;
    rc.p4 = D_res ? 1u : 0u;
    rc.f0 = alpha; rc.f1 = beta;
    uint32_t tiles128 = ((M + 127u) / 128u) * ((N + 127u) / 128u);
    uint32_t tiles128x64 = ((M + 127u) / 128u) * ((N + 63u) / 64u);
    bool can128 = (K >= 64u && (M & 3u) == 0u && (N & 3u) == 0u && (K & 7u) == 0u &&
                   c->pso_sgemm_nn_128 && c->pso_sgemm_nt_128 && c->pso_sgemm_tn_128);
    bool can128x64 = ((M & 3u) == 0u && (N & 3u) == 0u && K >= 16u && (K & 15u) == 0u &&
                      c->pso_sgemm_nn_128x64 && c->pso_sgemm_nt_128x64 && c->pso_sgemm_tn_128x64);
    int use128x64 = 0, use128 = 0;
    if (!trans_a && trans_b) {
        if (can128x64 && N <= 512u && K >= 512u && tiles128x64 >= 12u) use128x64 = 1;
    } else if (trans_a && !trans_b) {
        if (can128 && tiles128 >= 32u && (M & 127u) == 0u && (N & 127u) == 0u) use128 = 1;
    } else {
        if (can128 && tiles128 >= 24u && (M & 127u) == 0u && (N & 127u) == 0u) use128 = 1;
    }
    ID3D12PipelineState* pso = use128x64 ? c->pso_sgemm_nn_128x64 : (use128 ? c->pso_sgemm_nn_128 : c->pso_sgemm_nn);
    if (trans_a && !trans_b) pso = use128x64 ? c->pso_sgemm_tn_128x64 : (use128 ? c->pso_sgemm_tn_128 : c->pso_sgemm_tn);
    else if (!trans_a && trans_b) pso = use128x64 ? c->pso_sgemm_nt_128x64 : (use128 ? c->pso_sgemm_nt_128 : c->pso_sgemm_nt);
    c->list->SetPipelineState(pso);
    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    c->list->SetComputeRootShaderResourceView(1, A->va);
    c->list->SetComputeRootShaderResourceView(2, B->va);
    if (D_res) c->list->SetComputeRootShaderResourceView(3, D_res->va);
    c->list->SetComputeRootUnorderedAccessView(5, C->va);
    if (use128x64)   c->list->Dispatch((N + 63u) / 64u, (M + 127u) / 128u, 1u);
    else if (use128) c->list->Dispatch((N + 127u) / 128u, (M + 127u) / 128u, 1u);
    else             c->list->Dispatch((N + 63u) / 64u, (M + 63u) / 64u, 1u);
    if (barrier) d3d12_train_uav_barrier(c, C->res);
}

void d3d12_train_dispatch_sgemm(D3d12TrainCtx* c, int trans_a, int trans_b,
                                uint32_t M, uint32_t N, uint32_t K,
                                const TrainBuf* A, const TrainBuf* B, TrainBuf* C,
                                float alpha, float beta) {
    d3d12_train_dispatch_sgemm_ex(c, trans_a, trans_b, M, N, K, A, B, C, alpha, beta, true);
}

void d3d12_train_alloc_param(D3d12TrainCtx* c, GpuParam* p, size_t elems, const float* init_data, int alloc_q) {
    p->elems = elems;
    size_t bytes = elems * sizeof(float);
    d3d12_train_alloc_buf(c, bytes, &p->w);
    d3d12_train_alloc_buf(c, bytes, &p->dw);
    d3d12_train_alloc_buf(c, bytes, &p->m);
    d3d12_train_alloc_buf(c, bytes, &p->v);
    if (alloc_q) d3d12_train_alloc_buf(c, bytes, &p->wq);
    if (init_data) d3d12_train_upload_bytes(c, init_data, bytes, &p->w);
}

void d3d12_train_free_param(GpuParam* p) {
    d3d12_train_free_buf(&p->w);
    d3d12_train_free_buf(&p->dw);
    d3d12_train_free_buf(&p->m);
    d3d12_train_free_buf(&p->v);
    if (p->wq.res) d3d12_train_free_buf(&p->wq);
}

void d3d12_train_dispatch_zero_ex(D3d12TrainCtx* c, TrainBuf* b, size_t elems, bool barrier) {
    TrainRC rc = {};
    rc.p0 = (uint32_t)elems;
    c->list->SetPipelineState(c->pso_zero);
    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    c->list->SetComputeRootUnorderedAccessView(5, b->va);
    c->list->Dispatch((uint32_t)((elems + 255) / 256), 1, 1);
    if (barrier) d3d12_train_uav_barrier(c, b->res);
}

void d3d12_train_dispatch_zero(D3d12TrainCtx* c, TrainBuf* b, size_t elems) {
    d3d12_train_dispatch_zero_ex(c, b, elems, true);
}

void d3d12_train_dispatch_adamw(D3d12TrainCtx* c, GpuParam* p, const TrainBuf* adam_params) {
    TrainRC rc = {};
    rc.p0 = (uint32_t)p->elems;
    c->list->SetPipelineState(c->pso_adamw);
    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    c->list->SetComputeRootShaderResourceView(1, adam_params->va);
    c->list->SetComputeRootUnorderedAccessView(5, p->w.va);
    c->list->SetComputeRootUnorderedAccessView(6, p->dw.va);
    c->list->SetComputeRootUnorderedAccessView(7, p->m.va);
    c->list->SetComputeRootUnorderedAccessView(8, p->v.va);
    c->list->Dispatch((uint32_t)((p->elems + 1023) / 1024), 1, 1);
}

void d3d12_train_dispatch_muon_ns5(D3d12TrainCtx* c, GpuParam* p, uint32_t M, uint32_t N, float lr, float wd,
                                   TrainBuf* mu_X, TrainBuf* mu_X2, TrainBuf* mu_A, TrainBuf* mu_A2, TrainBuf* mu_B,
                                   TrainBuf* mu_partial, TrainBuf* mu_inv) {
    uint32_t elems = M * N;
    uint32_t gdim = (M <= N) ? M : N;
    {
        TrainRC rc = {}; rc.p0 = elems; rc.f0 = 0.95f;
        c->list->SetPipelineState(c->pso_muon_prep);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, p->dw.va);
        c->list->SetComputeRootUnorderedAccessView(5, p->m.va);
        c->list->SetComputeRootUnorderedAccessView(6, mu_X->va);
        c->list->Dispatch((elems + 63u) / 64u, 1, 1);
        ID3D12Resource* pr[2] = { p->m.res, mu_X->res };
        d3d12_train_uav_barrier_batch(c, pr, 2);
    }
    {
        uint32_t ng = (elems >= 65536u) ? 8u : ((elems >= 16384u) ? 4u : 1u);
        TrainRC rc = {}; rc.p0 = elems; rc.p1 = ng;
        c->list->SetPipelineState(c->pso_muon_frob_part);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, mu_X->va);
        c->list->SetComputeRootUnorderedAccessView(5, mu_partial->va);
        c->list->Dispatch(ng, 1, 1);
        d3d12_train_uav_barrier(c, mu_partial->res);

        rc.p0 = ng;
        c->list->SetPipelineState(c->pso_muon_frob_inv);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, mu_partial->va);
        c->list->SetComputeRootUnorderedAccessView(5, mu_inv->va);
        c->list->Dispatch(1, 1, 1);
        d3d12_train_uav_barrier(c, mu_inv->res);

        rc.p0 = elems;
        c->list->SetPipelineState(c->pso_muon_scale);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, mu_inv->va);
        c->list->SetComputeRootUnorderedAccessView(5, mu_X->va);
        c->list->Dispatch((elems + 63u) / 64u, 1, 1);
        d3d12_train_uav_barrier(c, mu_X->res);
    }
    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    for (int it = 0; it < 5; it++) {
        if (M <= N) {
            d3d12_train_dispatch_sgemm(c, 0, 1, M, M, N, mu_X, mu_X, mu_A, 1.0f, 0.0f);
            d3d12_train_dispatch_sgemm(c, 0, 0, M, M, M, mu_A, mu_A, mu_A2, 1.0f, 0.0f);
        } else {
            d3d12_train_dispatch_sgemm(c, 1, 0, N, N, M, mu_X, mu_X, mu_A, 1.0f, 0.0f);
            d3d12_train_dispatch_sgemm(c, 0, 0, N, N, N, mu_A, mu_A, mu_A2, 1.0f, 0.0f);
        }
        {
            TrainRC rc = {}; rc.p0 = gdim * gdim; rc.p1 = 0u; rc.f0 = ns_b; rc.f1 = ns_c;
            c->list->SetPipelineState(c->pso_muon_axpby);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, mu_A->va);
            c->list->SetComputeRootShaderResourceView(2, mu_A2->va);
            c->list->SetComputeRootUnorderedAccessView(5, mu_B->va);
            c->list->Dispatch((rc.p0 + 63u) / 64u, 1, 1);
            d3d12_train_uav_barrier(c, mu_B->res);
        }
        if (M <= N) d3d12_train_dispatch_sgemm(c, 0, 0, M, N, M, mu_B, mu_X, mu_X2, 1.0f, 0.0f);
        else        d3d12_train_dispatch_sgemm(c, 0, 0, M, N, N, mu_X, mu_B, mu_X2, 1.0f, 0.0f);
        {
            TrainRC rc = {}; rc.p0 = elems; rc.p1 = 1u; rc.f0 = ns_a; rc.f1 = 1.0f;
            c->list->SetPipelineState(c->pso_muon_axpby);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(2, mu_X2->va);
            c->list->SetComputeRootUnorderedAccessView(5, mu_X->va);
            c->list->Dispatch((elems + 63u) / 64u, 1, 1);
            d3d12_train_uav_barrier(c, mu_X->res);
        }
    }
    uint32_t max_dim = (M > N) ? M : N;
    float rms_scale = 0.2f * sqrtf((float)max_dim);
    TrainRC rc = {}; rc.p0 = elems; rc.f0 = lr * rms_scale; rc.f1 = 1.0f - lr * wd;
    c->list->SetPipelineState(c->pso_muon_apply);
    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    c->list->SetComputeRootShaderResourceView(1, mu_X->va);
    c->list->SetComputeRootUnorderedAccessView(5, p->w.va);
    c->list->Dispatch((elems + 63u) / 64u, 1, 1);
    d3d12_train_uav_barrier(c, p->w.res);
}

int d3d12_train_write_ckpt_param(void* fp, D3d12TrainCtx* c, const GpuParam* p, float* tmp) {
    FILE* f = (FILE*)fp;
    uint64_t bytes = (uint64_t)p->elems * sizeof(float);
    const TrainBuf* bufs[3] = { &p->w, &p->m, &p->v };
    for (int i = 0; i < 3; i++) {
        if (!d3d12_train_readback_bytes(c, bufs[i], bytes, tmp)) return -1;
        if (fwrite(tmp, sizeof(float), p->elems, f) != p->elems) return -1;
    }
    return 0;
}

int d3d12_train_read_ckpt_param(void* fp, D3d12TrainCtx* c, GpuParam* p, float* tmp) {
    FILE* f = (FILE*)fp;
    uint64_t bytes = (uint64_t)p->elems * sizeof(float);
    TrainBuf* bufs[3] = { &p->w, &p->m, &p->v };
    for (int i = 0; i < 3; i++) {
        if (fread(tmp, sizeof(float), p->elems, f) != p->elems) return -1;
        if (!d3d12_train_upload_bytes(c, tmp, bytes, bufs[i])) return -1;
    }
    return 0;
}
