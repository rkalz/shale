#include "backends/d3d12_pc/d3d12_pc_train_internal.h"

bool TrCtx::init(uint32_t want_vendor, const char* kernel_dir) {
    if (!sil_d3d12_pc_open_adapter(api, want_vendor, &info)) return false;
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(info.dev->CreateCommandQueue(&qd, SIL_PPV(ID3D12CommandQueue, &queue))) ||
        FAILED(info.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, SIL_PPV(ID3D12CommandAllocator, &alloc))) ||
        FAILED(info.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, SIL_PPV(ID3D12GraphicsCommandList, &cl))) ||
        !fence.init(info.dev)) return false;
    cl->Close();
    rs = sil_d3d12_pc_create_root_sig(api, info.dev);
    if (!rs) return false;

    char dxil_dir[512];
    sil_d3d12_pc_resolve_dxil_dir(kernel_dir, dxil_dir, sizeof(dxil_dir));
    const char* var = info.is_wave32 ? "w32" : "wave";
    auto load = [&](const char* e) { return sil_d3d12_pc_load_pso(info.dev, rs, dxil_dir, e, var, 0); };

    pso_sgemm    = load("sgemm_128_rdna3");
    pso_zero     = load("zero_buf_rdna3");
    pso_add      = load("vec_add_tr_rdna3");
    pso_ste      = load("ste_t158_quant_rdna3");
    pso_emb_f    = load("embed_fwd_rdna3");
    pso_emb_b    = load("embed_bwd_rdna3");
    pso_rms_f    = load("rmsnorm_fwd_tr_rdna3");
    pso_rms_dx   = load("rmsnorm_bwd_dx_rdna3");
    pso_rms_dw   = load("rmsnorm_bwd_dw_rdna3");
    pso_rope     = load("rope_tr_rdna3");
    pso_attn_f   = load("attn_fwd_tr_rdna3");
    pso_attn_dq  = load("attn_bwd_dq_rdna3");
    pso_attn_dkv = load("attn_bwd_dkv_rdna3");
    pso_glu_f    = load("relu2_glu_fwd_rdna3");
    pso_glu_b    = load("relu2_glu_bwd_rdna3");
    pso_ce       = load("cross_entropy_rdna3");
    pso_adamw    = load("adamw_step_rdna3");
    pso_gnorm    = load("grad_norm_sq_rdna3");

    return pso_sgemm && pso_zero && pso_add && pso_ste && pso_emb_f && pso_emb_b &&
           pso_rms_f && pso_rms_dx && pso_rms_dw && pso_rope && pso_attn_f &&
           pso_attn_dq && pso_attn_dkv && pso_glu_f && pso_glu_b && pso_ce &&
           pso_adamw && pso_gnorm;
}

bool TrCtx::alloc_buf(TrBuf* b, uint64_t bytes) {
    b->bytes = (bytes < 256) ? 256 : ((bytes + 255ULL) & ~255ULL);
    b->res = sil_d3d12_pc_create_buf(info.dev, b->bytes, D3D12_HEAP_TYPE_DEFAULT,
                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                     D3D12_RESOURCE_STATE_COMMON);
    if (!b->res) return false;
    b->va = b->res->GetGPUVirtualAddress();
    return true;
}

bool TrCtx::ensure_up(uint64_t bytes) {
    if (bytes <= stage_up_cap) return true;
    if (stage_up) { stage_up->Unmap(0, nullptr); stage_up->Release(); stage_up = nullptr; stage_up_ptr = nullptr; }
    stage_up_cap = (bytes + 255ULL) & ~255ULL;
    stage_up = sil_d3d12_pc_create_buf(info.dev, stage_up_cap, D3D12_HEAP_TYPE_UPLOAD,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!stage_up) return false;
    D3D12_RANGE rr = {0, 0};
    return SUCCEEDED(stage_up->Map(0, &rr, &stage_up_ptr));
}

bool TrCtx::ensure_rb(uint64_t bytes) {
    if (bytes <= stage_rb_cap) return true;
    if (stage_rb) { stage_rb->Release(); stage_rb = nullptr; }
    stage_rb_cap = (bytes + 255ULL) & ~255ULL;
    stage_rb = sil_d3d12_pc_create_buf(info.dev, stage_rb_cap, D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    return stage_rb != nullptr;
}

void TrCtx::upload(TrBuf* dst, const void* src, uint64_t bytes) {
    ensure_up(bytes);
    memcpy(stage_up_ptr, src, (size_t)bytes);
    alloc->Reset();
    cl->Reset(alloc, nullptr);
    cl->CopyBufferRegion(dst->res, 0, stage_up, 0, bytes);
    cl->Close();
    ID3D12CommandList* l[1] = { cl };
    queue->ExecuteCommandLists(1, l);
    fence.wait(queue);
}

void TrCtx::download(const TrBuf* src, void* dst, uint64_t bytes) {
    ensure_rb(bytes);
    alloc->Reset();
    cl->Reset(alloc, nullptr);
    cl->CopyBufferRegion(stage_rb, 0, src->res, 0, bytes);
    cl->Close();
    ID3D12CommandList* l[1] = { cl };
    queue->ExecuteCommandLists(1, l);
    fence.wait(queue);
    void* p = nullptr;
    D3D12_RANGE rr = {0, (SIZE_T)bytes};
    if (SUCCEEDED(stage_rb->Map(0, &rr, &p))) {
        memcpy(dst, p, (size_t)bytes);
        D3D12_RANGE wr = {0, 0};
        stage_rb->Unmap(0, &wr);
    }
}

void TrCtx::begin() { alloc->Reset(); cl->Reset(alloc, nullptr); cl->SetComputeRootSignature(rs); }
void TrCtx::end_and_wait() {
    cl->Close();
    ID3D12CommandList* l[1] = { cl };
    queue->ExecuteCommandLists(1, l);
    fence.wait(queue);
}
void TrCtx::pc(const uint32_t c[16]) { cl->SetComputeRoot32BitConstants(0, 16, c, 0); }
void TrCtx::srv(uint32_t s, D3D12_GPU_VIRTUAL_ADDRESS va) { cl->SetComputeRootShaderResourceView(1u + s, va); }
void TrCtx::uav(uint32_t s, D3D12_GPU_VIRTUAL_ADDRESS va) { cl->SetComputeRootUnorderedAccessView(9u + s, va); }
void TrCtx::bar() { sil_d3d12_pc_uav_barrier(cl); }

void TrCtx::bar_transition(ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    cl->ResourceBarrier(1, &b);
}
void TrCtx::zero(TrBuf* b, uint32_t floats) {
    cl->SetPipelineState(pso_zero);
    uint32_t c[16] = { floats }; pc(c);
    uav(0, b->va);
    cl->Dispatch((floats + 255u) / 256u, 1, 1);
    bar();
}
void TrCtx::sgemm(const TrBuf* A, const TrBuf* B, TrBuf* C, uint32_t M, uint32_t N, uint32_t K, uint32_t mode, uint32_t accum) {
    cl->SetPipelineState(pso_sgemm);
    uint32_t c[16] = { M, N, K, mode, accum }; pc(c);
    srv(0, A->va); srv(1, B->va); uav(0, C->va);
    cl->Dispatch((N + 127u) / 128u, (M + 127u) / 128u, 1);
    bar();
}
void TrCtx::add_into(TrBuf* dst_io, const TrBuf* src, uint32_t n) {
    cl->SetPipelineState(pso_add);
    uint32_t c[16] = { n }; pc(c);
    srv(0, src->va); uav(0, dst_io->va);
    cl->Dispatch((n + 255u) / 256u, 1, 1);
    bar();
}
void TrCtx::ste(const TrBuf* w, TrBuf* wq, uint32_t rows, uint32_t cols) {
    cl->SetPipelineState(pso_ste);
    uint32_t c[16] = { rows, cols }; pc(c);
    srv(0, w->va); uav(0, wq->va);
    cl->Dispatch(rows, 1, 1);
    bar();
}
void TrCtx::rms_fwd(const TrBuf* X, const TrBuf* W, TrBuf* Y, TrBuf* inv_r, uint32_t BS, uint32_t n, float eps) {
    cl->SetPipelineState(pso_rms_f);
    uint32_t c[16] = { BS, n, as_u32_tr(eps) }; pc(c);
    srv(0, X->va); srv(1, W->va); uav(0, Y->va); uav(1, inv_r->va);
    cl->Dispatch(BS, 1, 1);
    bar();
}
void TrCtx::rms_bwd(const TrBuf* dY, const TrBuf* X, const TrBuf* W, const TrBuf* inv_r,
             TrBuf* dX, TrBuf* dW, uint32_t BS, uint32_t n, uint32_t accum_dx) {
    cl->SetPipelineState(pso_rms_dx);
    uint32_t c[16] = { BS, n, accum_dx }; pc(c);
    srv(0, dY->va); srv(1, X->va); srv(2, W->va); srv(3, inv_r->va); uav(0, dX->va);
    cl->Dispatch(BS, 1, 1);
    bar();
    cl->SetPipelineState(pso_rms_dw);
    uint32_t c2[16] = { BS, n }; pc(c2);
    srv(0, dY->va); srv(1, X->va); srv(2, inv_r->va); uav(0, dW->va);
    cl->Dispatch(n, 1, 1);
    bar();
}
void TrCtx::rope(TrBuf* QK, const TrBuf* rcos, const TrBuf* rsin, uint32_t BS, uint32_t S, uint32_t nh, uint32_t hd, uint32_t is_bwd) {
    cl->SetPipelineState(pso_rope);
    uint32_t c[16] = { BS, S, nh, hd, is_bwd }; pc(c);
    srv(0, rcos->va); srv(1, rsin->va); uav(0, QK->va);
    cl->Dispatch(nh, BS, 1);
    bar();
}
void TrCtx::adamw(TrBuf* W, TrBuf* M, TrBuf* V, const TrBuf* G, uint32_t n,
           float lr, float wd, float bc1, float bc2, float gs) {
    cl->SetPipelineState(pso_adamw);
    uint32_t c[16] = { n, as_u32_tr(lr), as_u32_tr(0.9f), as_u32_tr(0.95f),
                       as_u32_tr(1e-8f), as_u32_tr(wd), as_u32_tr(bc1), as_u32_tr(bc2), as_u32_tr(gs) };
    pc(c);
    srv(0, G->va); uav(0, W->va); uav(1, M->va); uav(2, V->va);
    cl->Dispatch((n + 255u) / 256u, 1, 1);
    bar();
}
void TrCtx::gnorm(const TrBuf* G, TrBuf* out_sq, uint32_t n) {
    cl->SetPipelineState(pso_gnorm);
    uint32_t c[16] = { n }; pc(c);
    srv(0, G->va); uav(0, out_sq->va);
    cl->Dispatch((n + 255u) / 256u, 1, 1);
    bar();
}

TrCtx::~TrCtx() {
    if (stage_up) { stage_up->Unmap(0, nullptr); stage_up->Release(); }
    if (stage_rb) stage_rb->Release();
    ID3D12PipelineState** ps[] = {
        &pso_sgemm, &pso_zero, &pso_add, &pso_ste, &pso_emb_f, &pso_emb_b,
        &pso_rms_f, &pso_rms_dx, &pso_rms_dw, &pso_rope, &pso_attn_f,
        &pso_attn_dq, &pso_attn_dkv, &pso_glu_f, &pso_glu_b, &pso_ce, &pso_adamw, &pso_gnorm
    };
    for (auto p : ps) if (*p) { (*p)->Release(); *p = nullptr; }
    fence.release();
    if (rs) rs->Release();
    if (cl) cl->Release();
    if (alloc) alloc->Release();
    if (queue) queue->Release();
    if (info.dev) info.dev->Release();
}

void ParamTensor::init(TrCtx& ctx, uint32_t r, uint32_t c, int q, const float* data) {
    rows = r; cols = c; n = r * c; quant = q;
    ctx.alloc_buf(&w, (uint64_t)n * 4ULL);
    ctx.alloc_buf(&g, (uint64_t)n * 4ULL);
    ctx.alloc_buf(&m, (uint64_t)n * 4ULL);
    ctx.alloc_buf(&v, (uint64_t)n * 4ULL);
    if (quant) ctx.alloc_buf(&wq, (uint64_t)n * 4ULL);
    if (data) ctx.upload(&w, data, (uint64_t)n * 4ULL);
    ctx.begin();
    ctx.zero(&m, n); ctx.zero(&v, n); ctx.zero(&g, n);
    ctx.end_and_wait();
}

SilModel* export_d3d12_fp32_model(TrCtx& ctx, const SilConfig* cfg, int tied,
                                          ParamTensor& p_emb, ParamTensor& p_rms_f,
                                          ParamTensor& p_lm, TrLayer* layers) {
    SilConfig out_cfg = *cfg;
    out_cfg.quant_type = SIL_QUANT_FP32;
    SilModel* out = sil_model_create(&out_cfg);
    if (!out) return nullptr;
    ctx.download(&p_emb.w, out->token_emb, (uint64_t)p_emb.n * 4);
    ctx.download(&p_rms_f.w, out->rms_final, (uint64_t)p_rms_f.n * 4);
    if (tied) {
        memcpy(out->lm_head.f32, out->token_emb, (size_t)p_emb.n * sizeof(float));
    } else {
        ctx.download(&p_lm.w, out->lm_head.f32, (uint64_t)p_lm.n * 4);
    }
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        TrLayer& ly = layers[l];
        SilLayer* ol = &out->layers[l];
        ctx.download(&ly.rms_att.w, ol->rms_att, (uint64_t)ly.rms_att.n * 4);
        ctx.download(&ly.rms_ffn.w, ol->rms_ffn, (uint64_t)ly.rms_ffn.n * 4);
        ctx.download(&ly.wq.w, ol->wq.f32, (uint64_t)ly.wq.n * 4);
        ctx.download(&ly.wk.w, ol->wk.f32, (uint64_t)ly.wk.n * 4);
        ctx.download(&ly.wv.w, ol->wv.f32, (uint64_t)ly.wv.n * 4);
        ctx.download(&ly.wo.w, ol->wo.f32, (uint64_t)ly.wo.n * 4);
        ctx.download(&ly.w1.w, ol->w1.f32, (uint64_t)ly.w1.n * 4);
        ctx.download(&ly.w3.w, ol->w3.f32, (uint64_t)ly.w3.n * 4);
        ctx.download(&ly.w2.w, ol->w2.f32, (uint64_t)ly.w2.n * 4);
    }
    return out;
}
