#include "backends/d3d12/d3d12_internal.hpp"
#if SIL_HAVE_JAGUAR
#include "backends/cpu/cpu_jaguar.h"
#endif
#if SIL_HAVE_X86_AVX1
#include <immintrin.h>
#endif
#if defined(SIL_XBOX_UWP)
#include "ui/xbox_uwp/xbox_runner.h"
#endif

#include <stdlib.h>
#include <string.h>

typedef struct {
    const SilMatrix* lm;
    const float*     xb;
    int32_t          r0;
    int32_t          r1;
    float*           out_logits;
    int              tid;
    int              nthreads;
    int32_t          best_idx;
    float            best_val;
} HybLmTask;

static inline float hyb_fp16_to_f32(uint16_t h) {
#if SIL_HAVE_X86_AVX1
    return _cvtsh_ss(h);
#else
    return sil_fp16_to_fp32(h);
#endif
}

static SilThreadRet SIL_THREAD_CALL hyb_lm_worker(void* arg) {
    HybLmTask* t = (HybLmTask*)arg;
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_BEGIN();
#endif
    const SilMatrix* lm = t->lm;
    const float* xb = t->xb;
    int32_t total = t->r1 - t->r0;
    int32_t s = t->r0 + (int32_t)(((int64_t)total * t->tid) / t->nthreads);
    int32_t e = t->r0 + (int32_t)(((int64_t)total * (t->tid + 1)) / t->nthreads);
    int32_t best_i = s;
    float best_v = -1e30f;

    if (lm->quant_type == SIL_QUANT_FP32) {
        int32_t cols = lm->padded_cols;
        for (int32_t r = s; r < e; r++) {
            const float* w = lm->f32 + (size_t)r * (size_t)cols;
            float acc = 0.0f;
            for (int32_t c = 0; c < lm->cols; c++) acc += w[c] * xb[c];
            if (t->out_logits) t->out_logits[r] = acc;
            if (acc > best_v) { best_v = acc; best_i = r; }
        }
    } else if (lm->quant_type == SIL_QUANT_Q4_0) {
        int32_t nb = lm->padded_cols / 32;
        int32_t rb = lm->padded_cols / 2;
        for (int32_t r = s; r < e; r++) {
            const uint8_t* qs = lm->qs + (size_t)r * (size_t)rb;
            const uint16_t* sc = lm->scales + (size_t)r * (size_t)nb;
            float acc = 0.0f;
            for (int32_t b = 0; b < nb; b++) {
                float dsum = 0.0f;
                const uint8_t* bq = qs + b * 16;
                const float* bx = xb + b * 32;
                for (int32_t j = 0; j < 16; j++) {
                    uint8_t bv = bq[j];
                    dsum += (float)((int)(bv & 0xFu) - 8) * bx[j * 2]
                          + (float)((int)(bv >> 4u) - 8) * bx[j * 2 + 1];
                }
                acc += dsum * hyb_fp16_to_f32(sc[b]);
            }
            if (t->out_logits) t->out_logits[r] = acc;
            if (acc > best_v) { best_v = acc; best_i = r; }
        }
    } else {
        int32_t ng = lm->padded_cols / 5;
        for (int32_t r = s; r < e; r++) {
            const uint8_t* qs = lm->qs + (size_t)r * (size_t)ng;
            float acc = 0.0f;
            for (int32_t g = 0; g < ng; g++) {
                uint32_t b = qs[g];
                int32_t t0 = (int32_t)(b % 3u) - 1; b /= 3u;
                int32_t t1 = (int32_t)(b % 3u) - 1; b /= 3u;
                int32_t t2 = (int32_t)(b % 3u) - 1; b /= 3u;
                int32_t t3 = (int32_t)(b % 3u) - 1; b /= 3u;
                int32_t t4 = (int32_t)(b % 3u) - 1;
                const float* bx = xb + g * 5;
                acc += (float)t0 * bx[0] + (float)t1 * bx[1] + (float)t2 * bx[2] + (float)t3 * bx[3] + (float)t4 * bx[4];
            }
            acc *= hyb_fp16_to_f32(lm->scales[r]);
            if (t->out_logits) t->out_logits[r] = acc;
            if (acc > best_v) { best_v = acc; best_i = r; }
        }
    }
    t->best_idx = best_i;
    t->best_val = best_v;
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_END(t->tid);
#endif
    return (SilThreadRet)0;
}

int32_t d3d12_forward_token_hybrid(SilD3d12State* g, int32_t token, int32_t pos, int cpu_threads, float* out_logits) {
    if (!g || !g->m || !g->rb_xb) return d3d12_forward_token(g, token, pos, out_logits);
    const SilConfig* c = &g->m->cfg;
    int32_t split = ((c->vocab_size * 94) / 100) & ~63;
    if (c->vocab_size < 4096 || (c->arch_flags & SIL_FLAG_SOFTCAP) || split <= 0 || split >= c->vocab_size) {
        return d3d12_forward_token(g, token, pos, out_logits);
    }
    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;

    /* GPU runs embed + layers + final RMSNorm -> copies xb -> rb_xb */
    g->alloc->Reset();
    g->list->Reset(g->alloc, nullptr);
    g->list->SetComputeRootSignature(g->rs);
    {
        RootConsts rc = {};
        D3D12_GPU_VIRTUAL_ADDRESS emb_va = g->token_emb.va;
        if (g->token_emb_cpu_fallback && g->emb_row_up_ptr) {
            int32_t tk = (token >= 0 && token < c->vocab_size) ? token : 0;
            memcpy(g->emb_row_up_ptr, g->m->token_emb + (size_t)tk * (size_t)c->d_model, (size_t)c->d_model * sizeof(float));
            emb_va = g->emb_row_up->GetGPUVirtualAddress();
            rc.p0 = 0u; rc.p4 = 0u;
        } else {
            rc.p0 = (uint32_t)token; rc.p4 = (uint32_t)g->token_emb_fp16;
        }
        rc.p1 = (uint32_t)c->d_model; rc.p2 = 0u; rc.p3 = (uint32_t)c->vocab_size;
        g->list->SetPipelineState(g->pso_embed);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, emb_va);
        g->list->SetComputeRootUnorderedAccessView(6, g->x.va);
        g->list->Dispatch((UINT)((c->d_model + 63) / 64), 1, 1);
        d3d12_uav_barrier(g->list, g->x.res);
    }
    int use_silu = (c->arch_flags & SIL_FLAG_SILU) ? 1 : 0;
    int32_t q_dim = c->n_heads * c->head_dim;
    for (int32_t l = 0; l < c->n_layers; l++) {
        GpuLayer* gl = &g->layers[l];
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->d_model; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_att.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        d3d12_uav_barrier(g->list, g->xb.res);
        int32_t kv_dim = c->n_kv_heads * c->head_dim;
        D3D12_GPU_VIRTUAL_ADDRESS q_va = g->q.va;
        D3D12_GPU_VIRTUAL_ADDRESS k_va = g->k.va;
        D3D12_GPU_VIRTUAL_ADDRESS v_va = g->v.va;
        ID3D12Resource* q_res = g->q.res;
        if (gl->has_wqkv) {
            d3d12_dispatch_gemv_ex(g, &gl->wqkv, &g->xb, &g->qkv, 0, 1);
            q_va = g->qkv.va;
            k_va = q_va + (UINT64)q_dim * 4ull;
            v_va = k_va + (UINT64)kv_dim * 4ull;
            q_res = g->qkv.res;
        } else {
            d3d12_dispatch_gemv_ex(g, &gl->wq, &g->xb, &g->q, 0, 0);
            d3d12_dispatch_gemv_ex(g, &gl->wk, &g->xb, &g->k, 0, 0);
            d3d12_dispatch_gemv_ex(g, &gl->wv, &g->xb, &g->v, 0, 0);
            ID3D12Resource* qkv_res[3] = { g->q.res, g->k.res, g->v.res };
            d3d12_uav_barrier_batch(g->list, qkv_res, 3);
        }
        memset(&rc, 0, sizeof(rc));
        rc.p0 = (uint32_t)pos; rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
        rc.p3 = (uint32_t)c->head_dim;
        rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
        rc.p5 = g->kv_i8_scale_off;
        g->list->SetPipelineState((g->kv_type == SIL_KV_INT8) ? g->pso_rope_kv_i8 : g->pso_rope_kv);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->rope_cos.va);
        g->list->SetComputeRootShaderResourceView(2, g->rope_sin.va);
        g->list->SetComputeRootShaderResourceView(3, k_va);
        g->list->SetComputeRootShaderResourceView(4, v_va);
        g->list->SetComputeRootUnorderedAccessView(6, q_va);
        g->list->SetComputeRootUnorderedAccessView(7, g->k_caches[l].va);
        g->list->SetComputeRootUnorderedAccessView(8, g->v_caches[l].va);
        g->list->Dispatch((g->kv_type == SIL_KV_INT8) ? (UINT)c->n_heads : (UINT)((q_dim + 63) / 64), 1, 1);
        ID3D12Resource* rope_res[3] = { q_res, g->k_caches[l].res, g->v_caches[l].res };
        d3d12_uav_barrier_batch(g->list, rope_res, 3);
        d3d12_dispatch_gqa_attn(g, q_va, l, g->xb2.va, g->xb2.res, pos, 1);
        d3d12_dispatch_gemv(g, &gl->wo, &g->xb2, &g->x, 1);
        memset(&rc, 0, sizeof(rc));
        rc.p0 = (uint32_t)c->d_model; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_ffn.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        d3d12_uav_barrier(g->list, g->xb.res);
        if (gl->w1.quant_type == gl->w3.quant_type &&
            (gl->w1.quant_type == SIL_QUANT_T158 || gl->w1.quant_type == SIL_QUANT_Q4_0)) {
            int q4_w64 = (gl->w1.quant_type == SIL_QUANT_Q4_0 && g->pso_gemv_q4_glu_w64 &&
                          (gl->w1.padded_cols <= 576 || ((gl->w1.padded_cols >= 1024 && gl->w1.padded_cols <= 2048) &&
                           (gl->w1.padded_cols & (gl->w1.padded_cols - 1)) == 0))) ? 1 : 0;
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)gl->w1.rows; rc.p1 = (uint32_t)gl->w1.padded_cols; rc.p2 = (uint32_t)use_silu;
            g->list->SetPipelineState((gl->w1.quant_type == SIL_QUANT_Q4_0)
                                      ? (q4_w64 ? g->pso_gemv_q4_glu_w64 : g->pso_gemv_q4_glu)
                                      : g->pso_gemv_t158_glu);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, gl->w1.qs.va);
            g->list->SetComputeRootShaderResourceView(2, gl->w1.scales.va);
            g->list->SetComputeRootShaderResourceView(3, gl->w3.qs.va);
            g->list->SetComputeRootShaderResourceView(4, gl->w3.scales.va);
            g->list->SetComputeRootShaderResourceView(5, g->xb.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->hb.va);
            g->list->Dispatch((gl->w1.quant_type == SIL_QUANT_Q4_0)
                              ? (q4_w64 ? (UINT)((gl->w1.rows + 3) / 4) : (UINT)((gl->w1.rows + 15) / 16))
                              : (UINT)((gl->w1.rows + 63) / 64), 1, 1);
            d3d12_uav_barrier(g->list, g->hb.res);
        } else {
            d3d12_dispatch_gemv_ex(g, &gl->w1, &g->xb, &g->hb, 0, 0);
            d3d12_dispatch_gemv_ex(g, &gl->w3, &g->xb, &g->hb2, 0, 0);
            ID3D12Resource* ffn_res[2] = { g->hb.res, g->hb2.res };
            d3d12_uav_barrier_batch(g->list, ffn_res, 2);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)c->d_ff; rc.p1 = (uint32_t)use_silu;
            g->list->SetPipelineState(g->pso_ffn_act);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, g->hb2.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->hb.va);
            g->list->Dispatch((UINT)((c->d_ff + 63) / 64), 1, 1);
            d3d12_uav_barrier(g->list, g->hb.res);
        }
        d3d12_dispatch_gemv(g, &gl->w2, &g->hb, &g->x, 1);
    }
    {
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->d_model; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, g->rms_final.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        d3d12_uav_barrier(g->list, g->xb.res);
    }
    g->list->CopyBufferRegion(g->rb_xb, 0, g->xb.res, 0, (UINT64)c->d_model * 4ull);
    g->list->Close();
    sil_d3d12_gpu_begin();
    ID3D12CommandList* lists1[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists1);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);
    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 5000);
    }
    sil_d3d12_gpu_end();

    size_t xb_pad = (size_t)((g->m->lm_head.padded_cols > c->d_model) ? g->m->lm_head.padded_cols : c->d_model);
    float* xb_host = (float*)calloc(xb_pad, sizeof(float));
    void* xbp = nullptr;
    if (xb_host && SUCCEEDED(g->rb_xb->Map(0, nullptr, &xbp)) && xbp) {
        memcpy(xb_host, xbp, (size_t)c->d_model * sizeof(float));
        D3D12_RANGE empty = { 0, 0 };
        g->rb_xb->Unmap(0, &empty);
    } else {
        free(xb_host);
        return d3d12_forward_token(g, token, pos, out_logits);
    }

    /* Launch GPU lm_head[0..split-1] asynchronously while Jaguar computes [split..V-1] */
    g->alloc->Reset();
    g->list->Reset(g->alloc, nullptr);
    g->list->SetComputeRootSignature(g->rs);
    {
        GpuMatrix lm_gpu = g->lm_head;
        lm_gpu.rows = split;
        d3d12_dispatch_gemv(g, &lm_gpu, &g->xb, &g->logits, 0);
        RootConsts rc = {};
        rc.p0 = (uint32_t)split;
        g->list->SetPipelineState(g->pso_argmax);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->logits.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->out_tok.va);
        g->list->Dispatch(1, 1, 1);
        d3d12_uav_barrier(g->list, g->out_tok.res);
        g->list->CopyBufferRegion(g->rb_tok, 0, g->out_tok.res, 0, 8);
        if (out_logits) g->list->CopyBufferRegion(g->rb_logits, 0, g->logits.res, 0, (UINT64)split * 4ull);
    }
    g->list->Close();
    sil_d3d12_gpu_begin();
    ID3D12CommandList* lists2[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists2);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);

    int nth = (cpu_threads >= 1 && cpu_threads <= 6) ? cpu_threads : 4;
    HybLmTask tasks[6] = {};
    SilThread ths[6] = {};
    for (int t = 0; t < nth; t++) {
        tasks[t].lm = &g->m->lm_head;
        tasks[t].xb = xb_host;
        tasks[t].r0 = split;
        tasks[t].r1 = c->vocab_size;
        tasks[t].out_logits = out_logits;
        tasks[t].tid = t;
        tasks[t].nthreads = nth;
        if (t > 0) ths[t] = sil_thread_create(hyb_lm_worker, &tasks[t]);
    }
    hyb_lm_worker(&tasks[0]);
    for (int t = 1; t < nth; t++) sil_thread_join(ths[t]);
    free(xb_host);

    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 5000);
    }
    sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
    xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(g->m));
#endif

    int32_t gpu_tok = 0;
    float gpu_val = -1e30f;
    void* tp = nullptr;
    if (SUCCEEDED(g->rb_tok->Map(0, nullptr, &tp)) && tp) {
        gpu_tok = ((const int32_t*)tp)[0];
        gpu_val = ((const float*)tp)[1];
        D3D12_RANGE empty = { 0, 0 };
        g->rb_tok->Unmap(0, &empty);
    }
    if (out_logits) {
        void* lp = nullptr;
        if (SUCCEEDED(g->rb_logits->Map(0, nullptr, &lp)) && lp) {
            memcpy(out_logits, lp, (size_t)split * sizeof(float));
            D3D12_RANGE empty = { 0, 0 };
            g->rb_logits->Unmap(0, &empty);
        }
    }

    int32_t best_tok = gpu_tok;
    float best_val = gpu_val;
    for (int t = 0; t < nth; t++) {
        if (tasks[t].best_val > best_val) {
            best_val = tasks[t].best_val;
            best_tok = tasks[t].best_idx;
        }
    }
    return best_tok;
}
