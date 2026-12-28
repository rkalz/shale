#include "backends/d3d12/d3d12_internal.hpp"
#if defined(SIL_XBOX_UWP)
#include "ui/xbox_uwp/xbox_runner.h"
#endif

#include <math.h>
#include <string.h>

static int RecordBatchForward(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!g || !g->m || !tokens || n_tokens <= 0 || n_tokens > 8) return -1;
    if (g->lm_head.quant_type == SIL_QUANT_FP32 && g->lm_head.rows > 65535) return -1;
    if (!d3d12_ensure_batch_logits_scratch(g)) return -1;

    const SilConfig* c = &g->m->cfg;
    int32_t q_dim = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int use_silu = (c->arch_flags & SIL_FLAG_SILU) ? 1 : 0;
    UINT64 xs_b = (UINT64)g->px_stride * 4ull;
    UINT64 qs_b = (UINT64)g->pq_stride * 4ull;
    UINT64 ks_b = (UINT64)g->pk_stride * 4ull;
    UINT64 pqkv_b = (UINT64)g->pqkv_stride * 4ull;
    UINT64 ls_b = (UINT64)g->plogits_stride * 4ull;

    g->alloc->Reset();
    g->list->Reset(g->alloc, nullptr);
    g->list->SetComputeRootSignature(g->rs);

    g->list->SetPipelineState(g->pso_embed);
    {
        D3D12_GPU_VIRTUAL_ADDRESS emb_va = g->token_emb.va;
        if (g->token_emb_cpu_fallback && g->emb_row_up_ptr) {
            float* ep = (float*)g->emb_row_up_ptr;
            for (int t = 0; t < n_tokens; t++) {
                int32_t tok = tokens[t];
                if (tok < 0 || tok >= c->vocab_size) tok = 0;
                memcpy(ep + (size_t)t * (size_t)c->d_model, g->m->token_emb + (size_t)tok * (size_t)c->d_model, (size_t)c->d_model * sizeof(float));
            }
            emb_va = g->emb_row_up->GetGPUVirtualAddress();
        }
        for (int t = 0; t < n_tokens; t++) {
            int32_t tok = tokens[t];
            if (tok < 0 || tok >= c->vocab_size) tok = 0;
            RootConsts rc = {};
            rc.p0 = g->token_emb_cpu_fallback ? (uint32_t)t : (uint32_t)tok;
            rc.p1 = (uint32_t)c->d_model; rc.p2 = 0u; rc.p3 = (uint32_t)c->vocab_size;
            rc.p4 = g->token_emb_cpu_fallback ? 0u : (uint32_t)g->token_emb_fp16;
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, emb_va);
            g->list->SetComputeRootUnorderedAccessView(6, g->px.va + (UINT64)t * xs_b);
            g->list->Dispatch((UINT)((c->d_model + 63) / 64), 1, 1);
        }
    }
    d3d12_uav_barrier(g->list, g->px.res);

    for (int32_t l = 0; l < c->n_layers; l++) {
        GpuLayer* gl = &g->layers[l];
        RootConsts rc = {};

        rc.p0 = (uint32_t)c->d_model; rc.p1 = g->px_stride; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->px.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_att.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->pxb.va);
        g->list->Dispatch((UINT)n_tokens, 1, 1);
        d3d12_uav_barrier(g->list, g->pxb.res);

        if (gl->has_wqkv) {
            d3d12_dispatch_gemm_prefill(g, &gl->wqkv, &g->pxb, &g->pqkv, 0, (uint32_t)n_tokens, g->px_stride, g->pqkv_stride, 1);
        } else {
            d3d12_dispatch_gemm_prefill(g, &gl->wq, &g->pxb, &g->pq, 0, (uint32_t)n_tokens, g->px_stride, g->pq_stride, 0);
            d3d12_dispatch_gemm_prefill(g, &gl->wk, &g->pxb, &g->pk, 0, (uint32_t)n_tokens, g->px_stride, g->pk_stride, 0);
            d3d12_dispatch_gemm_prefill(g, &gl->wv, &g->pxb, &g->pv, 0, (uint32_t)n_tokens, g->px_stride, g->pk_stride, 0);
            ID3D12Resource* qkv_res[3] = { g->pq.res, g->pk.res, g->pv.res };
            d3d12_uav_barrier_batch(g->list, qkv_res, 3);
        }

        g->list->SetPipelineState((g->kv_type == SIL_KV_INT8) ? g->pso_rope_kv_i8 : g->pso_rope_kv);
        if (start_pos >= 0 && start_pos + n_tokens <= c->max_seq_len) {
            uint32_t q_str = gl->has_wqkv ? g->pqkv_stride : g->pq_stride;
            uint32_t kv_str = gl->has_wqkv ? g->pqkv_stride : g->pk_stride;
            D3D12_GPU_VIRTUAL_ADDRESS q_base_va = gl->has_wqkv ? g->pqkv.va : g->pq.va;
            D3D12_GPU_VIRTUAL_ADDRESS k_base_va = gl->has_wqkv ? (g->pqkv.va + (UINT64)q_dim * 4ull) : g->pk.va;
            D3D12_GPU_VIRTUAL_ADDRESS v_base_va = gl->has_wqkv ? (k_base_va + (UINT64)kv_dim * 4ull) : g->pv.va;
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)start_pos; rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
            rc.p3 = (uint32_t)c->head_dim;
            rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
            rc.p5 = g->kv_i8_scale_off;
            memcpy(&rc.f0, &q_str, 4);
            memcpy(&rc.f1, &kv_str, 4);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, g->rope_cos.va);
            g->list->SetComputeRootShaderResourceView(2, g->rope_sin.va);
            g->list->SetComputeRootShaderResourceView(3, k_base_va);
            g->list->SetComputeRootShaderResourceView(4, v_base_va);
            g->list->SetComputeRootUnorderedAccessView(6, q_base_va);
            g->list->SetComputeRootUnorderedAccessView(7, g->k_caches[l].va);
            g->list->SetComputeRootUnorderedAccessView(8, g->v_caches[l].va);
            g->list->Dispatch((g->kv_type == SIL_KV_INT8) ? (UINT)c->n_heads : (UINT)((q_dim + 63) / 64), (UINT)n_tokens, 1);
        } else {
            for (int t = 0; t < n_tokens; t++) {
                int32_t pos = start_pos + t;
                if (pos < 0) pos = 0;
                if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;
                UINT64 q_va = gl->has_wqkv ? (g->pqkv.va + (UINT64)t * pqkv_b) : (g->pq.va + (UINT64)t * qs_b);
                UINT64 k_va = gl->has_wqkv ? (q_va + (UINT64)q_dim * 4ull) : (g->pk.va + (UINT64)t * ks_b);
                UINT64 v_va = gl->has_wqkv ? (k_va + (UINT64)kv_dim * 4ull) : (g->pv.va + (UINT64)t * ks_b);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)pos; rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
                rc.p3 = (uint32_t)c->head_dim;
                rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
                rc.p5 = g->kv_i8_scale_off;
                g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                g->list->SetComputeRootShaderResourceView(1, g->rope_cos.va);
                g->list->SetComputeRootShaderResourceView(2, g->rope_sin.va);
                g->list->SetComputeRootShaderResourceView(3, k_va);
                g->list->SetComputeRootShaderResourceView(4, v_va);
                g->list->SetComputeRootUnorderedAccessView(6, q_va);
                g->list->SetComputeRootUnorderedAccessView(7, g->k_caches[l].va);
                g->list->SetComputeRootUnorderedAccessView(8, g->v_caches[l].va);
                g->list->Dispatch((g->kv_type == SIL_KV_INT8) ? (UINT)c->n_heads : (UINT)((q_dim + 63) / 64), 1, 1);
            }
        }
        {
            ID3D12Resource* rope_res[3] = { gl->has_wqkv ? g->pqkv.res : g->pq.res, g->k_caches[l].res, g->v_caches[l].res };
            d3d12_uav_barrier_batch(g->list, rope_res, 3);
        }

        if (start_pos >= 0 && start_pos + n_tokens <= 512 && start_pos + n_tokens <= c->max_seq_len) {
            uint32_t q_str = gl->has_wqkv ? g->pqkv_stride : g->pq_stride;
            uint32_t packed = (g->pq_stride << 16u) | (q_str & 0xFFFFu);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)start_pos; rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
            rc.p3 = (uint32_t)c->head_dim;
            rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
            rc.p5 = g->kv_i8_scale_off;
            rc.f0 = 1.0f / sqrtf((float)c->head_dim);
            memcpy(&rc.f1, &packed, 4);
            g->list->SetPipelineState(g->pso_gqa_attn);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, gl->has_wqkv ? g->pqkv.va : g->pq.va);
            g->list->SetComputeRootShaderResourceView(2, g->k_caches[l].va);
            g->list->SetComputeRootShaderResourceView(3, g->v_caches[l].va);
            g->list->SetComputeRootUnorderedAccessView(6, g->pxb2.va);
            g->list->Dispatch((UINT)c->n_heads, (UINT)n_tokens, 1);
        } else {
            for (int t = 0; t < n_tokens; t++) {
                int32_t pos = start_pos + t;
                if (pos < 0) pos = 0;
                if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;
                UINT64 q_va = gl->has_wqkv ? (g->pqkv.va + (UINT64)t * pqkv_b) : (g->pq.va + (UINT64)t * qs_b);
                d3d12_dispatch_gqa_attn(g, q_va, l, g->pxb2.va + (UINT64)t * qs_b, g->pxb2.res, pos, 0);
            }
        }
        d3d12_uav_barrier(g->list, g->pxb2.res);

        d3d12_dispatch_gemm_prefill(g, &gl->wo, &g->pxb2, &g->px, 1, (uint32_t)n_tokens, g->pq_stride, g->px_stride, 1);

        memset(&rc, 0, sizeof(rc));
        rc.p0 = (uint32_t)c->d_model; rc.p1 = g->px_stride; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->px.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_ffn.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->pxb.va);
        g->list->Dispatch((UINT)n_tokens, 1, 1);
        d3d12_uav_barrier(g->list, g->pxb.res);

        if (gl->w1.quant_type == gl->w3.quant_type &&
            ((gl->w1.quant_type == SIL_QUANT_Q4_0 && g->pso_gemm_q4_glu) ||
             (gl->w1.quant_type == SIL_QUANT_T158 && g->pso_gemm_t158_glu))) {
            d3d12_dispatch_gemm_prefill_glu(g, &gl->w1, &gl->w3, &g->pxb, &g->phb, use_silu, (uint32_t)n_tokens, g->px_stride, g->phb_stride);
        } else {
            d3d12_dispatch_gemm_prefill(g, &gl->w1, &g->pxb, &g->phb,  0, (uint32_t)n_tokens, g->px_stride, g->phb_stride, 0);
            d3d12_dispatch_gemm_prefill(g, &gl->w3, &g->pxb, &g->phb2, 0, (uint32_t)n_tokens, g->px_stride, g->phb_stride, 0);
            {
                ID3D12Resource* ffn_res[2] = { g->phb.res, g->phb2.res };
                d3d12_uav_barrier_batch(g->list, ffn_res, 2);
            }

            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)c->d_ff; rc.p1 = (uint32_t)use_silu; rc.p2 = g->phb_stride;
            g->list->SetPipelineState(g->pso_ffn_act);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, g->phb2.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->phb.va);
            g->list->Dispatch((UINT)((c->d_ff + 63) / 64), (UINT)n_tokens, 1);
            d3d12_uav_barrier(g->list, g->phb.res);
        }

        d3d12_dispatch_gemm_prefill(g, &gl->w2, &g->phb, &g->px, 1, (uint32_t)n_tokens, g->phb_stride, g->px_stride, 1);
    }

    /* Final RMSNorm across n_tokens */
    {
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->d_model; rc.p1 = g->px_stride; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->px.va);
        g->list->SetComputeRootShaderResourceView(2, g->rms_final.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->pxb.va);
        g->list->Dispatch((UINT)n_tokens, 1, 1);
        d3d12_uav_barrier(g->list, g->pxb.res);
    }

    /* Batched lm_head -> plogits */
    d3d12_dispatch_gemm_prefill(g, &g->lm_head, &g->pxb, &g->plogits, 0, (uint32_t)n_tokens, g->px_stride, g->plogits_stride, 1);

    if (c->arch_flags & SIL_FLAG_SOFTCAP) {
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->vocab_size;
        rc.f0 = 30.0f;
        g->list->SetPipelineState(g->pso_softcap);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        for (int t = 0; t < n_tokens; t++) {
            g->list->SetComputeRootUnorderedAccessView(6, g->plogits.va + (UINT64)t * ls_b);
            g->list->Dispatch((UINT)((c->vocab_size + 63) / 64), 1, 1);
        }
        d3d12_uav_barrier(g->list, g->plogits.res);
    }
    return 0;
}

int d3d12_forward_batch_tokens_submit(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (RecordBatchForward(g, tokens, n_tokens, start_pos) != 0) return -1;
    UINT64 ls_b = (UINT64)g->plogits_stride * 4ull;
    g->list->CopyBufferRegion(g->rb_batch_logits, 0, g->plogits.res, 0, (UINT64)n_tokens * ls_b);
    g->list->Close();

    sil_d3d12_gpu_begin();
    ID3D12CommandList* lists[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);
    return 0;
}

int d3d12_forward_batch_tokens_argmax_submit(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (RecordBatchForward(g, tokens, n_tokens, start_pos) != 0) return -1;
    RootConsts rc = {};
    rc.p0 = (uint32_t)g->m->cfg.vocab_size;
    rc.p1 = g->plogits_stride;
    g->list->SetPipelineState(g->pso_argmax);
    g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    g->list->SetComputeRootShaderResourceView(1, g->plogits.va);
    g->list->SetComputeRootUnorderedAccessView(6, g->out_tok.va);
    g->list->Dispatch((UINT)n_tokens, 1, 1);
    d3d12_uav_barrier(g->list, g->out_tok.res);
    g->list->CopyBufferRegion(g->rb_burst, 0, g->out_tok.res, 0, (UINT64)n_tokens * 4ull);
    g->list->Close();

    sil_d3d12_gpu_begin();
    ID3D12CommandList* lists[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);
    return 0;
}

int d3d12_forward_batch_tokens_argmax_wait(SilD3d12State* g, int n_tokens, int32_t* out_toks) {
    if (!g || !g->m || n_tokens <= 0 || n_tokens > 8) return -1;
    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 10000);
    }
    sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
    xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(g->m));
#endif
    if (out_toks && g->rb_burst) {
        void* p = nullptr;
        if (SUCCEEDED(g->rb_burst->Map(0, nullptr, &p)) && p) {
            memcpy(out_toks, p, (size_t)n_tokens * sizeof(int32_t));
            D3D12_RANGE empty = { 0, 0 };
            g->rb_burst->Unmap(0, &empty);
        }
    }
    return 0;
}

int d3d12_forward_batch_tokens_argmax(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos, int32_t* out_toks) {
    if (!g || !g->m || !tokens || n_tokens <= 0) return (n_tokens == 0) ? 0 : -1;
    int done = 0;
    while (done < n_tokens) {
        int max_chunk = 8;
        int chunk = n_tokens - done;
        if (chunk > max_chunk) chunk = max_chunk;
        if (d3d12_forward_batch_tokens_argmax_submit(g, tokens + done, chunk, start_pos + done) != 0) {
            for (int t = 0; t < chunk; t++) {
                int32_t tok = d3d12_forward_token(g, tokens[done + t], start_pos + done + t, nullptr);
                if (out_toks) out_toks[done + t] = tok;
            }
        } else {
            d3d12_forward_batch_tokens_argmax_wait(g, chunk, out_toks ? (out_toks + done) : nullptr);
        }
        done += chunk;
    }
    return 0;
}

int d3d12_forward_batch_tokens_wait(SilD3d12State* g, int n_tokens, float* out_logits) {
    if (!g || !g->m || n_tokens <= 0 || n_tokens > 8) return -1;
    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 10000);
    }
    sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
    xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(g->m));
#endif
    if (out_logits && g->rb_batch_logits) {
        void* lp = nullptr;
        if (SUCCEEDED(g->rb_batch_logits->Map(0, nullptr, &lp)) && lp) {
            const float* src = (const float*)lp;
            int32_t V = g->m->cfg.vocab_size;
            for (int t = 0; t < n_tokens; t++) {
                memcpy(out_logits + (size_t)t * (size_t)V,
                       src + (size_t)t * (size_t)g->plogits_stride,
                       (size_t)V * sizeof(float));
            }
            D3D12_RANGE empty = { 0, 0 };
            g->rb_batch_logits->Unmap(0, &empty);
        }
    }
    return 0;
}

int d3d12_forward_batch_tokens(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos, float* out_logits) {
    if (!g || !g->m || !tokens || n_tokens <= 0) return (n_tokens == 0) ? 0 : -1;
    int32_t V = g->m->cfg.vocab_size;
    int done = 0;
    while (done < n_tokens) {
        int max_chunk = 8;
        int chunk = n_tokens - done;
        if (chunk > max_chunk) chunk = max_chunk;
        if (d3d12_forward_batch_tokens_submit(g, tokens + done, chunk, start_pos + done) != 0) {
            for (int t = 0; t < chunk; t++) {
                d3d12_forward_token(g, tokens[done + t], start_pos + done + t,
                                    out_logits ? (out_logits + (size_t)(done + t) * (size_t)V) : nullptr);
            }
        } else {
            d3d12_forward_batch_tokens_wait(g, chunk, out_logits ? (out_logits + (size_t)done * (size_t)V) : nullptr);
        }
        done += chunk;
    }
    return 0;
}
