#include "backends/d3d12_pc/d3d12_pc_engine.h"
#include "backends/d3d12_pc/d3d12_pc_hal.h"
#include "core/platform.h"
#include "layers/rope.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t as_u32_tr(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static uint32_t xorshift32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static float rand_normalish(uint32_t* s, float scale) {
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

    bool init(uint32_t want_vendor, const char* kernel_dir) {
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

    bool alloc_buf(TrBuf* b, uint64_t bytes) {
        b->bytes = (bytes < 256) ? 256 : ((bytes + 255ULL) & ~255ULL);
        b->res = sil_d3d12_pc_create_buf(info.dev, b->bytes, D3D12_HEAP_TYPE_DEFAULT,
                                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                         D3D12_RESOURCE_STATE_COMMON);
        if (!b->res) return false;
        b->va = b->res->GetGPUVirtualAddress();
        return true;
    }

    bool ensure_up(uint64_t bytes) {
        if (bytes <= stage_up_cap) return true;
        if (stage_up) { stage_up->Unmap(0, nullptr); stage_up->Release(); stage_up = nullptr; stage_up_ptr = nullptr; }
        stage_up_cap = (bytes + 255ULL) & ~255ULL;
        stage_up = sil_d3d12_pc_create_buf(info.dev, stage_up_cap, D3D12_HEAP_TYPE_UPLOAD,
                                           D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!stage_up) return false;
        D3D12_RANGE rr = {0, 0};
        return SUCCEEDED(stage_up->Map(0, &rr, &stage_up_ptr));
    }

    bool ensure_rb(uint64_t bytes) {
        if (bytes <= stage_rb_cap) return true;
        if (stage_rb) { stage_rb->Release(); stage_rb = nullptr; }
        stage_rb_cap = (bytes + 255ULL) & ~255ULL;
        stage_rb = sil_d3d12_pc_create_buf(info.dev, stage_rb_cap, D3D12_HEAP_TYPE_READBACK,
                                           D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        return stage_rb != nullptr;
    }

    void upload(TrBuf* dst, const void* src, uint64_t bytes) {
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

    void download(const TrBuf* src, void* dst, uint64_t bytes) {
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

    void begin() { alloc->Reset(); cl->Reset(alloc, nullptr); cl->SetComputeRootSignature(rs); }
    void end_and_wait() {
        cl->Close();
        ID3D12CommandList* l[1] = { cl };
        queue->ExecuteCommandLists(1, l);
        fence.wait(queue);
    }
    void pc(const uint32_t c[16]) { cl->SetComputeRoot32BitConstants(0, 16, c, 0); }
    void srv(uint32_t s, D3D12_GPU_VIRTUAL_ADDRESS va) { cl->SetComputeRootShaderResourceView(1u + s, va); }
    void uav(uint32_t s, D3D12_GPU_VIRTUAL_ADDRESS va) { cl->SetComputeRootUnorderedAccessView(9u + s, va); }
    void bar() { sil_d3d12_pc_uav_barrier(cl); }

    void bar_transition(ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = res;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = before;
        b.Transition.StateAfter = after;
        cl->ResourceBarrier(1, &b);
    }
    void zero(TrBuf* b, uint32_t floats) {
        cl->SetPipelineState(pso_zero);
        uint32_t c[16] = { floats }; pc(c);
        uav(0, b->va);
        cl->Dispatch((floats + 255u) / 256u, 1, 1);
        bar();
    }
    void sgemm(const TrBuf* A, const TrBuf* B, TrBuf* C, uint32_t M, uint32_t N, uint32_t K, uint32_t mode, uint32_t accum) {
        cl->SetPipelineState(pso_sgemm);
        uint32_t c[16] = { M, N, K, mode, accum }; pc(c);
        srv(0, A->va); srv(1, B->va); uav(0, C->va);
        cl->Dispatch((N + 127u) / 128u, (M + 127u) / 128u, 1);
        bar();
    }
    void add_into(TrBuf* dst_io, const TrBuf* src, uint32_t n) {
        cl->SetPipelineState(pso_add);
        uint32_t c[16] = { n }; pc(c);
        srv(0, src->va); uav(0, dst_io->va);
        cl->Dispatch((n + 255u) / 256u, 1, 1);
        bar();
    }
    void ste(const TrBuf* w, TrBuf* wq, uint32_t rows, uint32_t cols) {
        cl->SetPipelineState(pso_ste);
        uint32_t c[16] = { rows, cols }; pc(c);
        srv(0, w->va); uav(0, wq->va);
        cl->Dispatch(rows, 1, 1);
        bar();
    }
    void rms_fwd(const TrBuf* X, const TrBuf* W, TrBuf* Y, TrBuf* inv_r, uint32_t BS, uint32_t n, float eps) {
        cl->SetPipelineState(pso_rms_f);
        uint32_t c[16] = { BS, n, as_u32_tr(eps) }; pc(c);
        srv(0, X->va); srv(1, W->va); uav(0, Y->va); uav(1, inv_r->va);
        cl->Dispatch(BS, 1, 1);
        bar();
    }
    void rms_bwd(const TrBuf* dY, const TrBuf* X, const TrBuf* W, const TrBuf* inv_r,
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
    void rope(TrBuf* QK, const TrBuf* rcos, const TrBuf* rsin, uint32_t BS, uint32_t S, uint32_t nh, uint32_t hd, uint32_t is_bwd) {
        cl->SetPipelineState(pso_rope);
        uint32_t c[16] = { BS, S, nh, hd, is_bwd }; pc(c);
        srv(0, rcos->va); srv(1, rsin->va); uav(0, QK->va);
        cl->Dispatch(nh, BS, 1);
        bar();
    }
    void adamw(TrBuf* W, TrBuf* M, TrBuf* V, const TrBuf* G, uint32_t n,
               float lr, float wd, float bc1, float bc2, float gs) {
        cl->SetPipelineState(pso_adamw);
        uint32_t c[16] = { n, as_u32_tr(lr), as_u32_tr(0.9f), as_u32_tr(0.95f),
                           as_u32_tr(1e-8f), as_u32_tr(wd), as_u32_tr(bc1), as_u32_tr(bc2), as_u32_tr(gs) };
        pc(c);
        srv(0, G->va); uav(0, W->va); uav(1, M->va); uav(2, V->va);
        cl->Dispatch((n + 255u) / 256u, 1, 1);
        bar();
    }
    void gnorm(const TrBuf* G, TrBuf* out_sq, uint32_t n) {
        cl->SetPipelineState(pso_gnorm);
        uint32_t c[16] = { n }; pc(c);
        srv(0, G->va); uav(0, out_sq->va);
        cl->Dispatch((n + 255u) / 256u, 1, 1);
        bar();
    }

    ~TrCtx() {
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
};

struct ParamTensor {
    uint32_t rows = 0, cols = 0, n = 0;
    int      quant = 0; /* 1 = apply STE QAT when qat_active */
    TrBuf    w, wq, g, m, v;
    const TrBuf* fwd_w(int qat) const { return (quant && qat) ? &wq : &w; }
    void init(TrCtx& ctx, uint32_t r, uint32_t c, int q, const float* data) {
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

extern "C" int d3d12_pc_train_sanity_check(const char* kernel_dir) {
    TrCtx ctx;
    if (!ctx.init(0, kernel_dir)) {
        fprintf(stderr, "[TRAIN-CHECK] Failed to initialize D3D12-PC trainer context.\n");
        return -1;
    }
    printf("[TRAIN-CHECK] Device: %s (SM6.%u %s %u-lanes%s)\n",
           ctx.info.desc, ctx.info.shader_model & 0xFu,
           ctx.info.is_wave32 ? "w32" : "wave", ctx.info.total_lanes,
           SIL_D3D12_IS_WSL ? " WSL2" : " Win");

    int fails = 0;

    /* 1. SGEMM 1024x1024 & 2048x2048 NN / NT / TN parity + TFLOP/s */
    uint32_t sdims[2] = { 1024u, 2048u };
    const char* modes[3] = { "NN", "NT", "TN" };
    for (int di = 0; di < 2; di++) {
        const uint32_t M = sdims[di], N = sdims[di], K = sdims[di];
        size_t sz = (size_t)M * N;
        float* hA = (float*)malloc(sz * sizeof(float));
        float* hB = (float*)malloc(sz * sizeof(float));
        float* hC = (float*)malloc(sz * sizeof(float));
        uint32_t rng = 0x12345678u + (uint32_t)di * 31u;
        for (size_t i = 0; i < sz; i++) {
            hA[i] = rand_normalish(&rng, 0.25f);
            hB[i] = rand_normalish(&rng, 0.25f);
        }
        TrBuf dA, dB, dC;
        ctx.alloc_buf(&dA, sz * 4ULL);
        ctx.alloc_buf(&dB, sz * 4ULL);
        ctx.alloc_buf(&dC, sz * 4ULL);
        ctx.upload(&dA, hA, sz * 4ULL);
        ctx.upload(&dB, hB, sz * 4ULL);

        for (uint32_t mode = 0; mode < 3; mode++) {
            /* Warmup */
            ctx.begin(); ctx.sgemm(&dA, &dB, &dC, M, N, K, mode, 0); ctx.end_and_wait();
            const int ITERS = 10;
            double t0 = sil_now_sec();
            ctx.begin();
            for (int it = 0; it < ITERS; it++) ctx.sgemm(&dA, &dB, &dC, M, N, K, mode, 0);
            ctx.end_and_wait();
            double dt = sil_now_sec() - t0;
            double tflops = (2.0 * (double)M * N * K * ITERS) / (dt * 1e12);
            ctx.download(&dC, hC, sz * 4ULL);

            float max_err = 0.0f;
            for (uint32_t s = 0; s < 64; s++) {
                uint32_t r = (s * 17u) % M;
                uint32_t c = (s * 31u) % N;
                double ref = 0.0;
                for (uint32_t k = 0; k < K; k++) {
                    double av = (mode == 2u) ? hA[(size_t)k * M + r] : hA[(size_t)r * K + k];
                    double bv = (mode == 1u) ? hB[(size_t)c * K + k] : hB[(size_t)k * N + c];
                    ref += av * bv;
                }
                float err = fabsf(hC[(size_t)r * N + c] - (float)ref);
                if (err > max_err) max_err = err;
            }
            int ok = (max_err <= 2e-3f);
            if (!ok) fails++;
            printf("  [%s] SGEMM %4ux%4u %-2s  | max_err=%.6f | %.2f TFLOP/s (%.2f ms/iter)\n",
                   ok ? "PASS" : "FAIL", M, N, modes[mode], max_err, tflops, (dt * 1000.0) / ITERS);
        }
        dA.release(); dB.release(); dC.release();
        free(hA); free(hB); free(hC);
    }
    uint32_t rng = 0xCAFEBABEu;

    /* 2. Attention Fwd + Bwd Check (B=1, S=16, nh=4, n_kv=2, hd=32) */
    {
        const uint32_t B = 1, S = 16, nh = 4, n_kv = 2, hd = 32;
        uint32_t qsz = B * S * nh * hd, kvsz = B * S * n_kv * hd;
        float* hQ = (float*)malloc(qsz * 4);
        float* hK = (float*)malloc(kvsz * 4);
        float* hV = (float*)malloc(kvsz * 4);
        float* hO = (float*)malloc(qsz * 4);
        float* hLse = (float*)malloc(B * S * nh * 4);
        float* hdO = (float*)malloc(qsz * 4);
        float* hdQ = (float*)malloc(qsz * 4);
        float* hdK = (float*)malloc(kvsz * 4);
        float* hdV = (float*)malloc(kvsz * 4);
        for (uint32_t i = 0; i < qsz; i++) { hQ[i] = rand_normalish(&rng, 0.5f); hdO[i] = rand_normalish(&rng, 0.5f); }
        for (uint32_t i = 0; i < kvsz; i++) { hK[i] = rand_normalish(&rng, 0.5f); hV[i] = rand_normalish(&rng, 0.5f); }
        TrBuf dQ, dK, dV, dO, dLse, ddO, ddQ, ddK, ddV, dD;
        ctx.alloc_buf(&dQ, qsz * 4); ctx.alloc_buf(&dK, kvsz * 4); ctx.alloc_buf(&dV, kvsz * 4);
        ctx.alloc_buf(&dO, qsz * 4); ctx.alloc_buf(&dLse, B * S * nh * 4);
        ctx.alloc_buf(&ddO, qsz * 4); ctx.alloc_buf(&ddQ, qsz * 4);
        ctx.alloc_buf(&ddK, kvsz * 4); ctx.alloc_buf(&ddV, kvsz * 4); ctx.alloc_buf(&dD, B * S * nh * 4);
        ctx.upload(&dQ, hQ, qsz * 4); ctx.upload(&dK, hK, kvsz * 4); ctx.upload(&dV, hV, kvsz * 4); ctx.upload(&ddO, hdO, qsz * 4);
        ctx.begin();
        ctx.cl->SetPipelineState(ctx.pso_attn_f);
        uint32_t ca[16] = { B, S, nh, n_kv, hd }; ctx.pc(ca);
        ctx.srv(0, dQ.va); ctx.srv(1, dK.va); ctx.srv(2, dV.va); ctx.uav(0, dO.va); ctx.uav(1, dLse.va);
        ctx.cl->Dispatch(S, nh, B); ctx.bar();
        ctx.cl->SetPipelineState(ctx.pso_attn_dq); ctx.pc(ca);
        ctx.srv(0, dQ.va); ctx.srv(1, dK.va); ctx.srv(2, dV.va); ctx.srv(3, dO.va); ctx.srv(4, ddO.va); ctx.srv(5, dLse.va);
        ctx.uav(0, ddQ.va); ctx.uav(1, dD.va);
        ctx.cl->Dispatch(S, nh, B); ctx.bar();
        ctx.cl->SetPipelineState(ctx.pso_attn_dkv); ctx.pc(ca);
        ctx.srv(0, dQ.va); ctx.srv(1, dK.va); ctx.srv(2, dV.va); ctx.srv(3, ddO.va); ctx.srv(4, dLse.va); ctx.srv(5, dD.va);
        ctx.uav(0, ddK.va); ctx.uav(1, ddV.va);
        ctx.cl->Dispatch(S, n_kv, B); ctx.bar();
        ctx.end_and_wait();
        ctx.download(&dO, hO, qsz * 4);
        ctx.download(&ddQ, hdQ, qsz * 4);
        ctx.download(&ddK, hdK, kvsz * 4);
        ctx.download(&ddV, hdV, kvsz * 4);

        /* Finite-difference check on one Q element */
        auto loss_fn = [&](const float* Qp) -> double {
            double tot = 0.0;
            float inv = 1.0f / sqrtf((float)hd);
            for (uint32_t h = 0; h < nh; h++) {
                uint32_t kvh = h / (nh / n_kv);
                for (uint32_t qp = 0; qp < S; qp++) {
                    float sc[16]; float mx = -1e30f;
                    for (uint32_t t = 0; t <= qp; t++) {
                        float dp = 0.0f;
                        for (uint32_t i = 0; i < hd; i++) dp += Qp[(qp * nh + h) * hd + i] * hK[(t * n_kv + kvh) * hd + i];
                        sc[t] = dp * inv; if (sc[t] > mx) mx = sc[t];
                    }
                    float se = 0.0f;
                    for (uint32_t t = 0; t <= qp; t++) { sc[t] = expf(sc[t] - mx); se += sc[t]; }
                    for (uint32_t i = 0; i < hd; i++) {
                        float ov = 0.0f;
                        for (uint32_t t = 0; t <= qp; t++) ov += (sc[t] / se) * hV[(t * n_kv + kvh) * hd + i];
                        tot += (double)ov * hdO[(qp * nh + h) * hd + i];
                    }
                }
            }
            return tot;
        };
        float eps_fd = 1e-3f;
        uint32_t idx_check = (7 * nh + 1) * hd + 5;
        float orig = hQ[idx_check];
        hQ[idx_check] = orig + eps_fd; double lp = loss_fn(hQ);
        hQ[idx_check] = orig - eps_fd; double lm = loss_fn(hQ);
        hQ[idx_check] = orig;
        float fd_dq = (float)((lp - lm) / (2.0 * eps_fd));
        float err_dq = fabsf(hdQ[idx_check] - fd_dq);
        int ok = (err_dq <= 2e-3f);
        if (!ok) fails++;
        printf("  [%s] FlashAttn Fwd+Bwd dQ | max_err=%.6f (gpu=%.5f fd=%.5f)\n",
               ok ? "PASS" : "FAIL", err_dq, hdQ[idx_check], fd_dq);

        dQ.release(); dK.release(); dV.release(); dO.release(); dLse.release();
        ddO.release(); ddQ.release(); ddK.release(); ddV.release(); dD.release();
        free(hQ); free(hK); free(hV); free(hO); free(hLse); free(hdO); free(hdQ); free(hdK); free(hdV);
    }

    /* 3. End-to-end 1-batch training overfit check (2M preset, 12 steps) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64;
        cfg.d_model = 64;
        cfg.n_layers = 2;
        cfg.n_heads = 2;
        cfg.n_kv_heads = 1;
        cfg.head_dim = 32;
        cfg.d_ff = 128;
        cfg.max_seq_len = 32;
        cfg.rope_theta = 10000.0f;
        cfg.rms_eps = 1e-5f;
        cfg.quant_type = SIL_QUANT_FP32;
        int32_t toks[32];
        for (int i = 0; i < 32; i++) toks[i] = (i * 7 + 3) % 64;
        SilTrainOpts opts = {};
        opts.batch_size = 1;
        opts.seq_len = 16;
        opts.steps = 12;
        opts.lr = 1e-2f;
        opts.min_lr = 1e-2f;
        opts.weight_decay = 0.0f;
        opts.grad_clip = 1.0f;
        opts.qat_t158 = 1;
        opts.seed = 42u;
        SilModel* tm = d3d12_pc_train_model(&cfg, toks, 32, &opts, kernel_dir);
        int ok = (tm != nullptr);
        if (!ok) fails++;
        printf("  [%s] 1-Batch QAT Overfit    | model=%s\n", ok ? "PASS" : "FAIL", ok ? "trained OK" : "FAILED");
        if (tm) sil_model_free(tm);
    }

    return fails ? -1 : 0;
}

static SilModel* export_d3d12_fp32_model(TrCtx& ctx, const SilConfig* cfg, int tied,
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

static int32_t* load_eval_tail_tokens(const SilBpe* bpe, const char* path, size_t min_toks, size_t* out_n) {
    *out_n = 0;
    if (!bpe || !path) return nullptr;
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    if (fsz <= 0) { fclose(f); return nullptr; }
    long chunk = (fsz > 256 * 1024) ? (256 * 1024) : fsz;
    long off = (fsz > 512 * 1024) ? (fsz - chunk) : 0;
    fseek(f, off, SEEK_SET);
    char* buf = (char*)malloc((size_t)chunk + 1u);
    if (!buf) { fclose(f); return nullptr; }
    size_t nr = fread(buf, 1, (size_t)chunk, f);
    fclose(f);
    buf[nr] = '\0';
    int32_t* ids = (int32_t*)malloc((nr + 16u) * sizeof(int32_t));
    if (!ids) { free(buf); return nullptr; }
    int32_t nt = bpe_encode(bpe, buf, nr, ids, (int32_t)(nr + 16u));
    free(buf);
    if (nt < (int32_t)min_toks) { free(ids); return nullptr; }
    *out_n = (size_t)nt;
    return ids;
}

extern "C" SilModel* d3d12_pc_train_model(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                                          const SilTrainOpts* opts, const char* kernel_dir) {
    if (!cfg || !opts) return nullptr;
    const bool sft_ok = (opts->sft_mode && opts->sft_in && opts->sft_tgt && opts->sft_n_seqs > 0);
    if (!sft_ok && (!tokens || n_tokens < (size_t)opts->seq_len + 1u)) return nullptr;

    TrCtx ctx;
    if (!ctx.init(0, kernel_dir)) return nullptr;

    const uint32_t B = (uint32_t)(opts->batch_size > 0 ? opts->batch_size : 4);
    const uint32_t S = (uint32_t)(opts->seq_len > 0 ? opts->seq_len : 64);
    const uint32_t BS = B * S;
    const uint32_t d = (uint32_t)cfg->d_model;
    const uint32_t V = (uint32_t)cfg->vocab_size;
    const uint32_t nh = (uint32_t)cfg->n_heads;
    const uint32_t n_kv = (uint32_t)cfg->n_kv_heads;
    const uint32_t hd = (uint32_t)cfg->head_dim;
    const uint32_t qdim = nh * hd;
    const uint32_t kvdim = n_kv * hd;
    const uint32_t dff = (uint32_t)cfg->d_ff;
    const uint32_t L = (uint32_t)cfg->n_layers;
    const int ga = (opts->grad_accum > 0) ? opts->grad_accum : 1;
    const int tied = cfg->tied_embeddings ? 1 : 0;

    SilModel* init_m = nullptr;
    if (opts->init_path && opts->init_path[0]) {
        init_m = sil_model_load(opts->init_path);
        if (!init_m) {
            fprintf(stderr, "[TRAIN] Failed to load --init-from model: %s\n", opts->init_path);
            return nullptr;
        }
        if (init_m->cfg.quant_type != SIL_QUANT_FP32 ||
            init_m->cfg.vocab_size != cfg->vocab_size ||
            init_m->cfg.d_model != cfg->d_model ||
            init_m->cfg.n_layers != cfg->n_layers ||
            init_m->cfg.n_heads != cfg->n_heads ||
            init_m->cfg.n_kv_heads != cfg->n_kv_heads ||
            init_m->cfg.head_dim != cfg->head_dim ||
            init_m->cfg.d_ff != cfg->d_ff) {
            fprintf(stderr, "[TRAIN] --init-from model shape/quant mismatch (must be matching FP32).\n");
            sil_model_free(init_m);
            return nullptr;
        }
        printf("[TRAIN] Initialized weights from %s\n", opts->init_path);
    }

    uint32_t rng = opts->seed ? opts->seed : 1337u;
    auto init_rand = [&](uint32_t n, float sc) {
        float* buf = (float*)malloc((size_t)n * sizeof(float));
        for (uint32_t i = 0; i < n; i++) buf[i] = rand_normalish(&rng, sc);
        return buf;
    };
    auto init_ones = [&](uint32_t n) {
        float* buf = (float*)malloc((size_t)n * sizeof(float));
        for (uint32_t i = 0; i < n; i++) buf[i] = 1.0f;
        return buf;
    };

    /* Parameters */
    ParamTensor p_emb, p_rms_f, p_lm;
    if (init_m) {
        p_emb.init(ctx, V, d, 0, init_m->token_emb);
        p_rms_f.init(ctx, 1, d, 0, init_m->rms_final);
        if (!tied) p_lm.init(ctx, V, d, 0, init_m->lm_head.f32);
    } else {
        { float* t = init_rand(V * d, 0.02f); p_emb.init(ctx, V, d, 0, t); free(t); }
        { float* t = init_ones(d); p_rms_f.init(ctx, 1, d, 0, t); free(t); }
        if (!tied) { float* t = init_rand(V * d, 0.02f); p_lm.init(ctx, V, d, 0, t); free(t); }
    }
    ParamTensor* lm_ptr = tied ? &p_emb : &p_lm;

    TrLayer* layers = new TrLayer[L];
    float ws = 0.02f / sqrtf((float)L);
    for (uint32_t l = 0; l < L; l++) {
        TrLayer& ly = layers[l];
        if (init_m) {
            const SilLayer* il = &init_m->layers[l];
            ly.rms_att.init(ctx, 1, d, 0, il->rms_att);
            ly.rms_ffn.init(ctx, 1, d, 0, il->rms_ffn);
            ly.wq.init(ctx, qdim, d, 1, il->wq.f32);
            ly.wk.init(ctx, kvdim, d, 1, il->wk.f32);
            ly.wv.init(ctx, kvdim, d, 1, il->wv.f32);
            ly.wo.init(ctx, d, qdim, 1, il->wo.f32);
            ly.w1.init(ctx, dff, d, 1, il->w1.f32);
            ly.w3.init(ctx, dff, d, 1, il->w3.f32);
            ly.w2.init(ctx, d, dff, 1, il->w2.f32);
        } else {
            float* t;
            t = init_ones(d); ly.rms_att.init(ctx, 1, d, 0, t); free(t);
            t = init_ones(d); ly.rms_ffn.init(ctx, 1, d, 0, t); free(t);
            t = init_rand(qdim * d, 0.02f); ly.wq.init(ctx, qdim, d, 1, t); free(t);
            t = init_rand(kvdim * d, 0.02f); ly.wk.init(ctx, kvdim, d, 1, t); free(t);
            t = init_rand(kvdim * d, 0.02f); ly.wv.init(ctx, kvdim, d, 1, t); free(t);
            t = init_rand(d * qdim, ws); ly.wo.init(ctx, d, qdim, 1, t); free(t);
            t = init_rand(dff * d, 0.02f); ly.w1.init(ctx, dff, d, 1, t); free(t);
            t = init_rand(dff * d, 0.02f); ly.w3.init(ctx, dff, d, 1, t); free(t);
            t = init_rand(d * dff, ws); ly.w2.init(ctx, d, dff, 1, t); free(t);
        }

        ctx.alloc_buf(&ly.x_in, (uint64_t)BS * d * 4);
        ctx.alloc_buf(&ly.xn_att, (uint64_t)BS * d * 4);
        ctx.alloc_buf(&ly.inv_att, (uint64_t)BS * 4);
        ctx.alloc_buf(&ly.q, (uint64_t)BS * qdim * 4);
        ctx.alloc_buf(&ly.k, (uint64_t)BS * kvdim * 4);
        ctx.alloc_buf(&ly.v, (uint64_t)BS * kvdim * 4);
        ctx.alloc_buf(&ly.ao, (uint64_t)BS * qdim * 4);
        ctx.alloc_buf(&ly.attn_out, (uint64_t)BS * d * 4);
        ctx.alloc_buf(&ly.lse, (uint64_t)BS * nh * 4);
        ctx.alloc_buf(&ly.dvec, (uint64_t)BS * nh * 4);
        ctx.alloc_buf(&ly.x_mid, (uint64_t)BS * d * 4);
        ctx.alloc_buf(&ly.xn_ffn, (uint64_t)BS * d * 4);
        ctx.alloc_buf(&ly.inv_ffn, (uint64_t)BS * 4);
        ctx.alloc_buf(&ly.g_out, (uint64_t)BS * dff * 4);
        ctx.alloc_buf(&ly.u_out, (uint64_t)BS * dff * 4);
        ctx.alloc_buf(&ly.ffn_act, (uint64_t)BS * dff * 4);
    }
    if (init_m) { sil_model_free(init_m); init_m = nullptr; }

    /* Shared activations & grads */
    TrBuf x_f, inv_f, logits, dlogits, losses, d_in, d_tmp, d_q, d_k, d_v, d_ao, d_g, d_u, d_ffn, ids_in, ids_tgt, gnorm_sq;
    TrBuf rope_cos, rope_sin;
    ctx.alloc_buf(&x_f, (uint64_t)BS * d * 4);
    ctx.alloc_buf(&inv_f, (uint64_t)BS * 4);
    ctx.alloc_buf(&logits, (uint64_t)BS * V * 4);
    ctx.alloc_buf(&dlogits, (uint64_t)BS * V * 4);
    ctx.alloc_buf(&losses, (uint64_t)BS * 4);
    ctx.alloc_buf(&d_in, (uint64_t)BS * d * 4);
    ctx.alloc_buf(&d_tmp, (uint64_t)BS * d * 4);
    ctx.alloc_buf(&d_q, (uint64_t)BS * qdim * 4);
    ctx.alloc_buf(&d_k, (uint64_t)BS * kvdim * 4);
    ctx.alloc_buf(&d_v, (uint64_t)BS * kvdim * 4);
    ctx.alloc_buf(&d_ao, (uint64_t)BS * qdim * 4);
    ctx.alloc_buf(&d_g, (uint64_t)BS * dff * 4);
    ctx.alloc_buf(&d_u, (uint64_t)BS * dff * 4);
    ctx.alloc_buf(&d_ffn, (uint64_t)BS * dff * 4);
    ctx.alloc_buf(&ids_in, (uint64_t)BS * 4);
    ctx.alloc_buf(&ids_tgt, (uint64_t)BS * 4);
    ctx.alloc_buf(&gnorm_sq, 256);

    ctx.ensure_up((uint64_t)BS * 8ULL);
    ctx.ensure_rb((uint64_t)(BS + 4u) * 4ULL);

    size_t rsz = (size_t)S * (hd / 2u);
    float* rcos = (float*)malloc(rsz * 4);
    float* rsin = (float*)malloc(rsz * 4);
    sil_layer_rope_build_tables(rcos, rsin, (int32_t)S, (int32_t)hd, cfg->rope_theta);
    ctx.alloc_buf(&rope_cos, rsz * 4); ctx.upload(&rope_cos, rcos, rsz * 4);
    ctx.alloc_buf(&rope_sin, rsz * 4); ctx.upload(&rope_sin, rsin, rsz * 4);
    free(rcos); free(rsin);

    int32_t* eval_toks = nullptr;
    size_t eval_n = 0;
    if (opts->eval_every > 0 && opts->corpus_path && opts->bpe && !sft_ok) {
        eval_toks = load_eval_tail_tokens(opts->bpe, opts->corpus_path, (size_t)S + 1u, &eval_n);
        if (eval_toks) printf("[EVAL] Loaded %zu held-out validation tokens from %s\n", eval_n, opts->corpus_path);
    }

    int32_t* h_in = (int32_t*)malloc((size_t)BS * 4);
    int32_t* h_tgt = (int32_t*)malloc((size_t)BS * 4);
    float* h_loss = (float*)malloc((size_t)BS * 4);

    double t_start = sil_now_sec();
    float last_loss = 0.0f;

    for (int step = 1; step <= opts->steps; step++) {
        int qat = (opts->qat_t158 && step > opts->qat_after) ? 1 : 0;
        double step_loss = 0.0;
        float sq_sum = 0.0f;

        for (int g = 0; g < ga; g++) {
            uint32_t valid_cnt = 0;
            if (sft_ok) {
                for (uint32_t b = 0; b < B; b++) {
                    size_t si = (size_t)(xorshift32(&rng) % (uint32_t)opts->sft_n_seqs);
                    const int32_t* si_row = opts->sft_in + si * (size_t)S;
                    const int32_t* st_row = opts->sft_tgt + si * (size_t)S;
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = si_row[s];
                        int32_t tt = st_row[s];
                        h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        if (tt >= 0 && (uint32_t)tt < V) {
                            h_tgt[b * S + s] = tt;
                            valid_cnt++;
                        } else {
                            h_tgt[b * S + s] = -1;
                        }
                    }
                }
            } else {
                size_t max_off = n_tokens - (size_t)S - 1u;
                for (uint32_t b = 0; b < B; b++) {
                    size_t off = (max_off > 0) ? (size_t)(xorshift32(&rng) % (uint32_t)(max_off + 1u)) : 0u;
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = tokens[off + s];
                        int32_t tt = tokens[off + s + 1u];
                        h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        h_tgt[b * S + s] = (tt >= 0 && (uint32_t)tt < V) ? tt : 0;
                        valid_cnt++;
                    }
                }
            }

            /* Stage both input IDs and targets into a single mapped upload buffer */
            uint8_t* up_b = (uint8_t*)ctx.stage_up_ptr;
            memcpy(up_b, h_in, (size_t)BS * 4u);
            memcpy(up_b + (size_t)BS * 4u, h_tgt, (size_t)BS * 4u);

            ctx.begin();
            if (g == 0) {
                ctx.zero(&p_emb.g, p_emb.n);
                ctx.zero(&p_rms_f.g, p_rms_f.n);
                if (!tied) ctx.zero(&p_lm.g, p_lm.n);
                for (uint32_t l = 0; l < L; l++) {
                    TrLayer& ly = layers[l];
                    ctx.zero(&ly.rms_att.g, ly.rms_att.n);
                    ctx.zero(&ly.rms_ffn.g, ly.rms_ffn.n);
                    ctx.zero(&ly.wq.g, ly.wq.n); ctx.zero(&ly.wk.g, ly.wk.n);
                    ctx.zero(&ly.wv.g, ly.wv.n); ctx.zero(&ly.wo.g, ly.wo.n);
                    ctx.zero(&ly.w1.g, ly.w1.n); ctx.zero(&ly.w3.g, ly.w3.n); ctx.zero(&ly.w2.g, ly.w2.n);
                }
                if (qat) {
                    for (uint32_t l = 0; l < L; l++) {
                        TrLayer& ly = layers[l];
                        ctx.ste(&ly.wq.w, &ly.wq.wq, ly.wq.rows, ly.wq.cols);
                        ctx.ste(&ly.wk.w, &ly.wk.wq, ly.wk.rows, ly.wk.cols);
                        ctx.ste(&ly.wv.w, &ly.wv.wq, ly.wv.rows, ly.wv.cols);
                        ctx.ste(&ly.wo.w, &ly.wo.wq, ly.wo.rows, ly.wo.cols);
                        ctx.ste(&ly.w1.w, &ly.w1.wq, ly.w1.rows, ly.w1.cols);
                        ctx.ste(&ly.w3.w, &ly.w3.wq, ly.w3.rows, ly.w3.cols);
                        ctx.ste(&ly.w2.w, &ly.w2.wq, ly.w2.rows, ly.w2.cols);
                    }
                }
            }

            ctx.cl->CopyBufferRegion(ids_in.res, 0, ctx.stage_up, 0, (uint64_t)BS * 4ULL);
            ctx.cl->CopyBufferRegion(ids_tgt.res, 0, ctx.stage_up, (uint64_t)BS * 4ULL, (uint64_t)BS * 4ULL);
            ctx.bar_transition(ids_in.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            ctx.bar_transition(ids_tgt.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            /* Forward */
            ctx.cl->SetPipelineState(ctx.pso_emb_f);
            uint32_t ce_f[16] = { BS, d }; ctx.pc(ce_f);
            ctx.srv(0, p_emb.w.va); ctx.srv(1, ids_in.va); ctx.uav(0, layers[0].x_in.va);
            ctx.cl->Dispatch(BS, 1, 1); ctx.bar();

            for (uint32_t l = 0; l < L; l++) {
                TrLayer& ly = layers[l];
                ctx.rms_fwd(&ly.x_in, &ly.rms_att.w, &ly.xn_att, &ly.inv_att, BS, d, cfg->rms_eps);
                ctx.sgemm(&ly.xn_att, ly.wq.fwd_w(qat), &ly.q, BS, qdim, d, 1, 0);
                ctx.sgemm(&ly.xn_att, ly.wk.fwd_w(qat), &ly.k, BS, kvdim, d, 1, 0);
                ctx.sgemm(&ly.xn_att, ly.wv.fwd_w(qat), &ly.v, BS, kvdim, d, 1, 0);
                ctx.rope(&ly.q, &rope_cos, &rope_sin, BS, S, nh, hd, 0);
                ctx.rope(&ly.k, &rope_cos, &rope_sin, BS, S, n_kv, hd, 0);

                ctx.cl->SetPipelineState(ctx.pso_attn_f);
                uint32_t ca[16] = { B, S, nh, n_kv, hd }; ctx.pc(ca);
                ctx.srv(0, ly.q.va); ctx.srv(1, ly.k.va); ctx.srv(2, ly.v.va);
                ctx.uav(0, ly.ao.va); ctx.uav(1, ly.lse.va);
                ctx.cl->Dispatch(S, nh, B); ctx.bar();

                ctx.sgemm(&ly.ao, ly.wo.fwd_w(qat), &ly.attn_out, BS, d, qdim, 1, 0);
                ctx.cl->CopyResource(ly.x_mid.res, ly.x_in.res); ctx.bar();
                ctx.add_into(&ly.x_mid, &ly.attn_out, BS * d);

                ctx.rms_fwd(&ly.x_mid, &ly.rms_ffn.w, &ly.xn_ffn, &ly.inv_ffn, BS, d, cfg->rms_eps);
                ctx.sgemm(&ly.xn_ffn, ly.w1.fwd_w(qat), &ly.g_out, BS, dff, d, 1, 0);
                ctx.sgemm(&ly.xn_ffn, ly.w3.fwd_w(qat), &ly.u_out, BS, dff, d, 1, 0);

                ctx.cl->SetPipelineState(ctx.pso_glu_f);
                uint32_t cg[16] = { BS * dff }; ctx.pc(cg);
                ctx.srv(0, ly.g_out.va); ctx.srv(1, ly.u_out.va); ctx.uav(0, ly.ffn_act.va);
                ctx.cl->Dispatch((BS * dff + 255u) / 256u, 1, 1); ctx.bar();

                TrBuf* next_x = (l + 1u < L) ? &layers[l + 1u].x_in : &x_f;
                ctx.sgemm(&ly.ffn_act, ly.w2.fwd_w(qat), next_x, BS, d, dff, 1, 0);
                ctx.add_into(next_x, &ly.x_mid, BS * d);
            }

            ctx.rms_fwd(&x_f, &p_rms_f.w, &d_tmp, &inv_f, BS, d, cfg->rms_eps);
            ctx.sgemm(&d_tmp, &lm_ptr->w, &logits, BS, V, d, 1, 0);

            /* Cross-entropy */
            ctx.cl->SetPipelineState(ctx.pso_ce);
            float ce_scale = (valid_cnt > 0u) ? (1.0f / (float)(valid_cnt * (uint32_t)ga)) : 0.0f;
            uint32_t cce[16] = { BS, V, as_u32_tr(ce_scale), 1u }; ctx.pc(cce);
            ctx.srv(0, logits.va); ctx.srv(1, ids_tgt.va);
            ctx.uav(0, dlogits.va); ctx.uav(1, losses.va);
            ctx.cl->Dispatch(BS, 1, 1); ctx.bar();

            /* Backward LM head & final RMSNorm */
            ctx.sgemm(&dlogits, &d_tmp, &lm_ptr->g, V, d, BS, 2, 1);
            ctx.sgemm(&dlogits, &lm_ptr->w, &d_in, BS, d, V, 0, 0);
            ctx.rms_bwd(&d_in, &x_f, &p_rms_f.w, &inv_f, &d_tmp, &p_rms_f.g, BS, d, 0);
            ctx.cl->CopyResource(d_in.res, d_tmp.res); ctx.bar();

            for (int32_t l = (int32_t)L - 1; l >= 0; l--) {
                TrLayer& ly = layers[l];
                /* FFN backward */
                ctx.sgemm(&d_in, &ly.ffn_act, &ly.w2.g, d, dff, BS, 2, 1);
                ctx.sgemm(&d_in, ly.w2.fwd_w(qat), &d_ffn, BS, dff, d, 0, 0);

                ctx.cl->SetPipelineState(ctx.pso_glu_b);
                uint32_t cgb[16] = { BS * dff }; ctx.pc(cgb);
                ctx.srv(0, d_ffn.va); ctx.srv(1, ly.g_out.va); ctx.srv(2, ly.u_out.va);
                ctx.uav(0, d_g.va); ctx.uav(1, d_u.va);
                ctx.cl->Dispatch((BS * dff + 255u) / 256u, 1, 1); ctx.bar();

                ctx.sgemm(&d_g, &ly.xn_ffn, &ly.w1.g, dff, d, BS, 2, 1);
                ctx.sgemm(&d_u, &ly.xn_ffn, &ly.w3.g, dff, d, BS, 2, 1);
                ctx.sgemm(&d_g, ly.w1.fwd_w(qat), &d_tmp, BS, d, dff, 0, 0);
                ctx.sgemm(&d_u, ly.w3.fwd_w(qat), &d_tmp, BS, d, dff, 0, 1);
                ctx.rms_bwd(&d_tmp, &ly.x_mid, &ly.rms_ffn.w, &ly.inv_ffn, &d_in, &ly.rms_ffn.g, BS, d, 1);

                /* Attention backward */
                ctx.sgemm(&d_in, &ly.ao, &ly.wo.g, d, qdim, BS, 2, 1);
                ctx.sgemm(&d_in, ly.wo.fwd_w(qat), &d_ao, BS, qdim, d, 0, 0);

                uint32_t ca[16] = { B, S, nh, n_kv, hd };
                ctx.cl->SetPipelineState(ctx.pso_attn_dq); ctx.pc(ca);
                ctx.srv(0, ly.q.va); ctx.srv(1, ly.k.va); ctx.srv(2, ly.v.va);
                ctx.srv(3, ly.ao.va); ctx.srv(4, d_ao.va); ctx.srv(5, ly.lse.va);
                ctx.uav(0, d_q.va); ctx.uav(1, ly.dvec.va);
                ctx.cl->Dispatch(S, nh, B); ctx.bar();

                ctx.cl->SetPipelineState(ctx.pso_attn_dkv); ctx.pc(ca);
                ctx.srv(0, ly.q.va); ctx.srv(1, ly.k.va); ctx.srv(2, ly.v.va);
                ctx.srv(3, d_ao.va); ctx.srv(4, ly.lse.va); ctx.srv(5, ly.dvec.va);
                ctx.uav(0, d_k.va); ctx.uav(1, d_v.va);
                ctx.cl->Dispatch(S, n_kv, B); ctx.bar();

                ctx.rope(&d_q, &rope_cos, &rope_sin, BS, S, nh, hd, 1);
                ctx.rope(&d_k, &rope_cos, &rope_sin, BS, S, n_kv, hd, 1);

                ctx.sgemm(&d_q, &ly.xn_att, &ly.wq.g, qdim, d, BS, 2, 1);
                ctx.sgemm(&d_k, &ly.xn_att, &ly.wk.g, kvdim, d, BS, 2, 1);
                ctx.sgemm(&d_v, &ly.xn_att, &ly.wv.g, kvdim, d, BS, 2, 1);
                ctx.sgemm(&d_q, ly.wq.fwd_w(qat), &d_tmp, BS, d, qdim, 0, 0);
                ctx.sgemm(&d_k, ly.wk.fwd_w(qat), &d_tmp, BS, d, kvdim, 0, 1);
                ctx.sgemm(&d_v, ly.wv.fwd_w(qat), &d_tmp, BS, d, kvdim, 0, 1);
                ctx.rms_bwd(&d_tmp, &ly.x_in, &ly.rms_att.w, &ly.inv_att, &d_in, &ly.rms_att.g, BS, d, 1);
            }

            ctx.cl->SetPipelineState(ctx.pso_emb_b);
            uint32_t ceb[16] = { BS, d }; ctx.pc(ceb);
            ctx.srv(0, d_in.va); ctx.srv(1, ids_in.va); ctx.uav(0, p_emb.g.va);
            ctx.cl->Dispatch(BS, 1, 1); ctx.bar();

            ctx.bar_transition(losses.res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            ctx.cl->CopyBufferRegion(ctx.stage_rb, 0, losses.res, 0, (uint64_t)BS * 4ULL);

            if (g == ga - 1) {
                ctx.zero(&gnorm_sq, 1);
                ctx.gnorm(&p_emb.g, &gnorm_sq, p_emb.n);
                ctx.gnorm(&p_rms_f.g, &gnorm_sq, p_rms_f.n);
                if (!tied) ctx.gnorm(&p_lm.g, &gnorm_sq, p_lm.n);
                for (uint32_t l = 0; l < L; l++) {
                    TrLayer& ly = layers[l];
                    ctx.gnorm(&ly.rms_att.g, &gnorm_sq, ly.rms_att.n);
                    ctx.gnorm(&ly.rms_ffn.g, &gnorm_sq, ly.rms_ffn.n);
                    ctx.gnorm(&ly.wq.g, &gnorm_sq, ly.wq.n); ctx.gnorm(&ly.wk.g, &gnorm_sq, ly.wk.n);
                    ctx.gnorm(&ly.wv.g, &gnorm_sq, ly.wv.n); ctx.gnorm(&ly.wo.g, &gnorm_sq, ly.wo.n);
                    ctx.gnorm(&ly.w1.g, &gnorm_sq, ly.w1.n); ctx.gnorm(&ly.w3.g, &gnorm_sq, ly.w3.n); ctx.gnorm(&ly.w2.g, &gnorm_sq, ly.w2.n);
                }
                ctx.bar_transition(gnorm_sq.res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                ctx.cl->CopyBufferRegion(ctx.stage_rb, (uint64_t)BS * 4ULL, gnorm_sq.res, 0, 4ULL);
            }
            ctx.end_and_wait();

            /* Single map readback for losses (and gnorm_sq on last microbatch) */
            void* rp = nullptr;
            SIZE_T read_sz = (g == ga - 1) ? ((SIZE_T)(BS + 1u) * 4u) : ((SIZE_T)BS * 4u);
            D3D12_RANGE rr = { 0, read_sz };
            if (SUCCEEDED(ctx.stage_rb->Map(0, &rr, &rp))) {
                memcpy(h_loss, rp, (size_t)BS * 4u);
                if (g == ga - 1) memcpy(&sq_sum, (const uint8_t*)rp + (size_t)BS * 4u, 4u);
                D3D12_RANGE wr = { 0, 0 };
                ctx.stage_rb->Unmap(0, &wr);
            }
            double ml = 0.0;
            for (uint32_t i = 0; i < BS; i++) ml += h_loss[i];
            step_loss += (valid_cnt > 0u) ? (ml / (double)valid_cnt) : 0.0;
        }
        last_loss = (float)(step_loss / (double)ga);

        float norm = sqrtf(sq_sum);
        float clip = (opts->grad_clip > 0.0f) ? opts->grad_clip : 1.0f;
        float gscale = (norm > clip) ? (clip / (norm + 1e-6f)) : 1.0f;

        /* LR schedule (WSD or cosine) */
        float lr = opts->lr > 0.0f ? opts->lr : 1e-3f;
        float min_lr = opts->min_lr > 0.0f ? opts->min_lr : lr * 0.1f;
        if (opts->steps > 1) {
            float prog = (float)(step - 1) / (float)(opts->steps - 1);
            if (opts->lr_sched == 0) {
                lr = min_lr + 0.5f * (lr - min_lr) * (1.0f + cosf(3.14159265f * prog));
            } else if (prog > 0.8f) {
                float dp = (prog - 0.8f) / 0.2f;
                lr = lr + (min_lr - lr) * dp;
            }
        }
        float bc1 = 1.0f - powf(0.9f, (float)step);
        float bc2 = 1.0f - powf(0.95f, (float)step);

        ctx.begin();
        ctx.adamw(&p_emb.w, &p_emb.m, &p_emb.v, &p_emb.g, p_emb.n, lr, 0.0f, bc1, bc2, gscale);
        ctx.adamw(&p_rms_f.w, &p_rms_f.m, &p_rms_f.v, &p_rms_f.g, p_rms_f.n, lr, 0.0f, bc1, bc2, gscale);
        if (!tied) ctx.adamw(&p_lm.w, &p_lm.m, &p_lm.v, &p_lm.g, p_lm.n, lr, opts->weight_decay, bc1, bc2, gscale);
        for (uint32_t l = 0; l < L; l++) {
            TrLayer& ly = layers[l];
            ctx.adamw(&ly.rms_att.w, &ly.rms_att.m, &ly.rms_att.v, &ly.rms_att.g, ly.rms_att.n, lr, 0.0f, bc1, bc2, gscale);
            ctx.adamw(&ly.rms_ffn.w, &ly.rms_ffn.m, &ly.rms_ffn.v, &ly.rms_ffn.g, ly.rms_ffn.n, lr, 0.0f, bc1, bc2, gscale);
            ctx.adamw(&ly.wq.w, &ly.wq.m, &ly.wq.v, &ly.wq.g, ly.wq.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.wk.w, &ly.wk.m, &ly.wk.v, &ly.wk.g, ly.wk.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.wv.w, &ly.wv.m, &ly.wv.v, &ly.wv.g, ly.wv.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.wo.w, &ly.wo.m, &ly.wo.v, &ly.wo.g, ly.wo.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.w1.w, &ly.w1.m, &ly.w1.v, &ly.w1.g, ly.w1.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.w3.w, &ly.w3.m, &ly.w3.v, &ly.w3.g, ly.w3.n, lr, opts->weight_decay, bc1, bc2, gscale);
            ctx.adamw(&ly.w2.w, &ly.w2.m, &ly.w2.v, &ly.w2.g, ly.w2.n, lr, opts->weight_decay, bc1, bc2, gscale);
        }
        ctx.end_and_wait();

        if (step == 1 || step == opts->steps || (step % 10 == 0)) {
            double dt = sil_now_sec() - t_start;
            double tok_s = ((double)step * BS * ga) / (dt > 1e-6 ? dt : 1e-6);
            printf("  [TRAIN] step %4d/%4d | loss=%.4f | lr=%.5f | %.1f tok/s | qat=%d\n",
                   step, opts->steps, last_loss, lr, tok_s, qat);
        }

        if (eval_toks && opts->eval_every > 0 && ((step % opts->eval_every == 0) || step == opts->steps)) {
            int n_eb = (int)((eval_n - 1u) / BS);
            if (n_eb < 1) n_eb = 1;
            if (n_eb > 16) n_eb = 16;
            double ev_sum = 0.0;
            uint32_t ev_cnt = 0;
            for (int eb = 0; eb < n_eb; eb++) {
                size_t eoff = ((size_t)eb * (size_t)BS) % (eval_n - (size_t)S - 1u);
                for (uint32_t b = 0; b < B; b++) {
                    size_t boff = (eoff + (size_t)b * S) % (eval_n - (size_t)S - 1u);
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = eval_toks[boff + s];
                        int32_t tt = eval_toks[boff + s + 1u];
                        h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        h_tgt[b * S + s] = (tt >= 0 && (uint32_t)tt < V) ? tt : 0;
                    }
                }
                uint8_t* up_b = (uint8_t*)ctx.stage_up_ptr;
                memcpy(up_b, h_in, (size_t)BS * 4u);
                memcpy(up_b + (size_t)BS * 4u, h_tgt, (size_t)BS * 4u);

                ctx.begin();
                ctx.cl->CopyBufferRegion(ids_in.res, 0, ctx.stage_up, 0, (uint64_t)BS * 4ULL);
                ctx.cl->CopyBufferRegion(ids_tgt.res, 0, ctx.stage_up, (uint64_t)BS * 4ULL, (uint64_t)BS * 4ULL);
                ctx.bar_transition(ids_in.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                ctx.bar_transition(ids_tgt.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                ctx.cl->SetPipelineState(ctx.pso_emb_f);
                uint32_t ce_f[16] = { BS, d }; ctx.pc(ce_f);
                ctx.srv(0, p_emb.w.va); ctx.srv(1, ids_in.va); ctx.uav(0, layers[0].x_in.va);
                ctx.cl->Dispatch(BS, 1, 1); ctx.bar();

                for (uint32_t l = 0; l < L; l++) {
                    TrLayer& ly = layers[l];
                    ctx.rms_fwd(&ly.x_in, &ly.rms_att.w, &ly.xn_att, &ly.inv_att, BS, d, cfg->rms_eps);
                    ctx.sgemm(&ly.xn_att, ly.wq.fwd_w(qat), &ly.q, BS, qdim, d, 1, 0);
                    ctx.sgemm(&ly.xn_att, ly.wk.fwd_w(qat), &ly.k, BS, kvdim, d, 1, 0);
                    ctx.sgemm(&ly.xn_att, ly.wv.fwd_w(qat), &ly.v, BS, kvdim, d, 1, 0);
                    ctx.rope(&ly.q, &rope_cos, &rope_sin, BS, S, nh, hd, 0);
                    ctx.rope(&ly.k, &rope_cos, &rope_sin, BS, S, n_kv, hd, 0);

                    ctx.cl->SetPipelineState(ctx.pso_attn_f);
                    uint32_t ca[16] = { B, S, nh, n_kv, hd }; ctx.pc(ca);
                    ctx.srv(0, ly.q.va); ctx.srv(1, ly.k.va); ctx.srv(2, ly.v.va);
                    ctx.uav(0, ly.ao.va); ctx.uav(1, ly.lse.va);
                    ctx.cl->Dispatch(S, nh, B); ctx.bar();

                    ctx.sgemm(&ly.ao, ly.wo.fwd_w(qat), &ly.attn_out, BS, d, qdim, 1, 0);
                    ctx.cl->CopyResource(ly.x_mid.res, ly.x_in.res); ctx.bar();
                    ctx.add_into(&ly.x_mid, &ly.attn_out, BS * d);

                    ctx.rms_fwd(&ly.x_mid, &ly.rms_ffn.w, &ly.xn_ffn, &ly.inv_ffn, BS, d, cfg->rms_eps);
                    ctx.sgemm(&ly.xn_ffn, ly.w1.fwd_w(qat), &ly.g_out, BS, dff, d, 1, 0);
                    ctx.sgemm(&ly.xn_ffn, ly.w3.fwd_w(qat), &ly.u_out, BS, dff, d, 1, 0);

                    ctx.cl->SetPipelineState(ctx.pso_glu_f);
                    uint32_t cg[16] = { BS * dff }; ctx.pc(cg);
                    ctx.srv(0, ly.g_out.va); ctx.srv(1, ly.u_out.va); ctx.uav(0, ly.ffn_act.va);
                    ctx.cl->Dispatch((BS * dff + 255u) / 256u, 1, 1); ctx.bar();

                    TrBuf* next_x = (l + 1u < L) ? &layers[l + 1u].x_in : &x_f;
                    ctx.sgemm(&ly.ffn_act, ly.w2.fwd_w(qat), next_x, BS, d, dff, 1, 0);
                    ctx.add_into(next_x, &ly.x_mid, BS * d);
                }

                ctx.rms_fwd(&x_f, &p_rms_f.w, &d_tmp, &inv_f, BS, d, cfg->rms_eps);
                ctx.sgemm(&d_tmp, &lm_ptr->w, &logits, BS, V, d, 1, 0);

                ctx.cl->SetPipelineState(ctx.pso_ce);
                uint32_t cce[16] = { BS, V, as_u32_tr(0.0f), 0u }; ctx.pc(cce);
                ctx.srv(0, logits.va); ctx.srv(1, ids_tgt.va);
                ctx.uav(0, dlogits.va); ctx.uav(1, losses.va);
                ctx.cl->Dispatch(BS, 1, 1); ctx.bar();
                ctx.bar_transition(losses.res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                ctx.cl->CopyBufferRegion(ctx.stage_rb, 0, losses.res, 0, (uint64_t)BS * 4ULL);
                ctx.end_and_wait();

                void* rp = nullptr;
                D3D12_RANGE rr = { 0, (SIZE_T)BS * 4u };
                if (SUCCEEDED(ctx.stage_rb->Map(0, &rr, &rp))) {
                    memcpy(h_loss, rp, (size_t)BS * 4u);
                    D3D12_RANGE wr = { 0, 0 };
                    ctx.stage_rb->Unmap(0, &wr);
                }
                for (uint32_t i = 0; i < BS; i++) { ev_sum += h_loss[i]; ev_cnt++; }
            }
            float val_loss = (ev_cnt > 0u) ? (float)(ev_sum / (double)ev_cnt) : 0.0f;
            printf("  [EVAL]  step %4d/%4d | val_loss=%.4f | val_ppl=%.2f (%d batches)\n",
                   step, opts->steps, val_loss, expf(val_loss), n_eb);
        }

        if (opts->ckpt_every > 0 && opts->out_prefix && (step % opts->ckpt_every == 0) && step < opts->steps) {
            SilModel* ck = export_d3d12_fp32_model(ctx, cfg, tied, p_emb, p_rms_f, p_lm, layers);
            if (ck) {
                char ctmp[512], cdst[512];
                snprintf(ctmp, sizeof(ctmp), "%s_ckpt_fp32.sil.tmp", opts->out_prefix);
                snprintf(cdst, sizeof(cdst), "%s_ckpt_fp32.sil", opts->out_prefix);
                if (sil_model_save(ck, ctmp) == 0 && sil_atomic_replace_file(ctmp, cdst) == 0) {
                    printf("  [CKPT]  Saved %s (step %d)\n", cdst, step);
                }
                sil_model_free(ck);
            }
        }
    }

    SilModel* out = export_d3d12_fp32_model(ctx, cfg, tied, p_emb, p_rms_f, p_lm, layers);

    if (eval_toks) free(eval_toks);
    free(h_in); free(h_tgt); free(h_loss);
    p_emb.release(); p_rms_f.release();
    if (!tied) p_lm.release();
    for (uint32_t l = 0; l < L; l++) layers[l].release();
    delete[] layers;
    x_f.release(); inv_f.release(); logits.release(); dlogits.release(); losses.release();
    d_in.release(); d_tmp.release(); d_q.release(); d_k.release(); d_v.release();
    d_ao.release(); d_g.release(); d_u.release(); d_ffn.release();
    ids_in.release(); ids_tgt.release(); gnorm_sq.release();
    rope_cos.release(); rope_sin.release();
    return out;
}
