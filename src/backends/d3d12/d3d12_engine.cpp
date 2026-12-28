#include "backends/d3d12/d3d12_internal.hpp"
#if defined(SIL_XBOX_UWP)
#include "ui/xbox_uwp/xbox_runner.h"
#endif

#include <stdio.h>
#include <string.h>

static int DecProfBegin(ID3D12GraphicsCommandList* list, D3d12DecodeProf* p, int cat) {
    if (!p || !p->heap || p->next_slot + 2 > 1024 || p->n_spans >= 512) return -1;
    int id = p->n_spans++;
    int s0 = p->next_slot++;
    p->span_cat[id] = cat;
    p->span_s0[id] = s0;
    p->span_s1[id] = -1;
    list->EndQuery(p->heap, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)s0);
    return id;
}

static void DecProfEnd(ID3D12GraphicsCommandList* list, D3d12DecodeProf* p, int id) {
    if (!p || id < 0 || id >= p->n_spans) return;
    int s1 = p->next_slot++;
    p->span_s1[id] = s1;
    list->EndQuery(p->heap, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)s1);
}

static void RecordForwardPass(SilD3d12State* g, int32_t token, int use_indirect_tok, int32_t pos, D3d12DecodeProf* prof = nullptr) {
    const SilConfig* c = &g->m->cfg;
    int32_t q_dim = c->n_heads * c->head_dim;
    int use_silu = (c->arch_flags & SIL_FLAG_SILU) ? 1 : 0;

    /* 1. Embed lookup -> x */
    {
        int pe = DecProfBegin(g->list, prof, 0);
        RootConsts rc = {};
        D3D12_GPU_VIRTUAL_ADDRESS emb_va = g->token_emb.va;
        if (g->token_emb_cpu_fallback && g->emb_row_up_ptr) {
            int32_t tk = (token >= 0 && token < c->vocab_size) ? token : 0;
            memcpy(g->emb_row_up_ptr, g->m->token_emb + (size_t)tk * (size_t)c->d_model, (size_t)c->d_model * sizeof(float));
            emb_va = g->emb_row_up->GetGPUVirtualAddress();
            rc.p0 = 0u;
            rc.p2 = 0u;
            rc.p4 = 0u;
        } else {
            rc.p0 = (uint32_t)token;
            rc.p2 = use_indirect_tok ? 1u : 0u;
            rc.p4 = (uint32_t)g->token_emb_fp16;
        }
        rc.p1 = (uint32_t)c->d_model;
        rc.p3 = (uint32_t)c->vocab_size;
        g->list->SetPipelineState(g->pso_embed);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, emb_va);
        if (use_indirect_tok && !g->token_emb_cpu_fallback) {
            g->list->SetComputeRootShaderResourceView(2, g->out_tok.va);
        }
        g->list->SetComputeRootUnorderedAccessView(6, g->x.va);
        g->list->Dispatch((UINT)((c->d_model + 63) / 64), 1, 1);
        d3d12_uav_barrier(g->list, g->x.res);
        DecProfEnd(g->list, prof, pe);
    }

    for (int32_t l = 0; l < c->n_layers; l++) {
        GpuLayer* gl = &g->layers[l];
        RootConsts rc = {};

        /* RMSNorm att: x -> xb */
        int pr0 = DecProfBegin(g->list, prof, 1);
        rc.p0 = (uint32_t)c->d_model;
        rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_att.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        d3d12_uav_barrier(g->list, g->xb.res);
        DecProfEnd(g->list, prof, pr0);

        int32_t kv_dim = c->n_kv_heads * c->head_dim;
        D3D12_GPU_VIRTUAL_ADDRESS q_va = g->q.va;
        D3D12_GPU_VIRTUAL_ADDRESS k_va = g->k.va;
        D3D12_GPU_VIRTUAL_ADDRESS v_va = g->v.va;
        ID3D12Resource* q_res = g->q.res;
        int pq = DecProfBegin(g->list, prof, 2);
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
        DecProfEnd(g->list, prof, pq);

        /* RoPE + KV write */
        int prp = DecProfBegin(g->list, prof, 3);
        memset(&rc, 0, sizeof(rc));
        rc.p0 = (uint32_t)pos;
        rc.p1 = (uint32_t)c->n_heads;
        rc.p2 = (uint32_t)c->n_kv_heads;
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
        {
            ID3D12Resource* rope_res[3] = { q_res, g->k_caches[l].res, g->v_caches[l].res };
            d3d12_uav_barrier_batch(g->list, rope_res, 3);
        }
        DecProfEnd(g->list, prof, prp);

        /* Causal GQA Attention -> xb2 */
        int pa = DecProfBegin(g->list, prof, 4);
        d3d12_dispatch_gqa_attn(g, q_va, l, g->xb2.va, g->xb2.res, pos, 1);
        DecProfEnd(g->list, prof, pa);

        /* Wo + residual -> x */
        int pwo = DecProfBegin(g->list, prof, 5);
        d3d12_dispatch_gemv(g, &gl->wo, &g->xb2, &g->x, 1);
        DecProfEnd(g->list, prof, pwo);

        /* RMSNorm ffn: x -> xb */
        int pr1 = DecProfBegin(g->list, prof, 1);
        memset(&rc, 0, sizeof(rc));
        rc.p0 = (uint32_t)c->d_model;
        rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_ffn.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        d3d12_uav_barrier(g->list, g->xb.res);
        DecProfEnd(g->list, prof, pr1);

        /* Fused W1+W3+Act -> hb (for Q4_0 & T158), else fallback to separate dispatches */
        int pff = DecProfBegin(g->list, prof, 6);
        if (gl->w1.quant_type == gl->w3.quant_type &&
            (gl->w1.quant_type == SIL_QUANT_T158 || gl->w1.quant_type == SIL_QUANT_Q4_0)) {
            int q4_w64 = (gl->w1.quant_type == SIL_QUANT_Q4_0 && g->pso_gemv_q4_glu_w64 &&
                          (gl->w1.padded_cols <= 576 || ((gl->w1.padded_cols >= 1024 && gl->w1.padded_cols <= 2048) &&
                           (gl->w1.padded_cols & (gl->w1.padded_cols - 1)) == 0))) ? 1 : 0;
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)gl->w1.rows;
            rc.p1 = (uint32_t)gl->w1.padded_cols;
            rc.p2 = (uint32_t)use_silu;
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
            {
                ID3D12Resource* ffn_res[2] = { g->hb.res, g->hb2.res };
                d3d12_uav_barrier_batch(g->list, ffn_res, 2);
            }

            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)c->d_ff;
            rc.p1 = (uint32_t)use_silu;
            g->list->SetPipelineState(g->pso_ffn_act);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, g->hb2.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->hb.va);
            g->list->Dispatch((UINT)((c->d_ff + 63) / 64), 1, 1);
            d3d12_uav_barrier(g->list, g->hb.res);
        }
        DecProfEnd(g->list, prof, pff);

        int pw2 = DecProfBegin(g->list, prof, 7);
        d3d12_dispatch_gemv(g, &gl->w2, &g->hb, &g->x, 1);
        DecProfEnd(g->list, prof, pw2);
    }

    /* Final RMSNorm -> xb */
    {
        int prf = DecProfBegin(g->list, prof, 1);
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->d_model;
        rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, g->rms_final.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        d3d12_uav_barrier(g->list, g->xb.res);
        DecProfEnd(g->list, prof, prf);
    }

    /* lm_head -> logits */
    {
        int plm = DecProfBegin(g->list, prof, 8);
        d3d12_dispatch_gemv(g, &g->lm_head, &g->xb, &g->logits, 0);
        DecProfEnd(g->list, prof, plm);
    }

    if (c->arch_flags & SIL_FLAG_SOFTCAP) {
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->vocab_size;
        rc.f0 = 30.0f;
        g->list->SetPipelineState(g->pso_softcap);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootUnorderedAccessView(6, g->logits.va);
        g->list->Dispatch((UINT)((c->vocab_size + 63) / 64), 1, 1);
        d3d12_uav_barrier(g->list, g->logits.res);
    }

    /* Argmax -> out_tok */
    {
        int pam = DecProfBegin(g->list, prof, 9);
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->vocab_size;
        g->list->SetPipelineState(g->pso_argmax);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->logits.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->out_tok.va);
        g->list->Dispatch(1, 1, 1);
        d3d12_uav_barrier(g->list, g->out_tok.res);
        DecProfEnd(g->list, prof, pam);
    }
}

void d3d12_profile_decode(SilD3d12State* g, int32_t token, int32_t pos) {
    if (!g || !g->m) return;
    const SilConfig* c = &g->m->cfg;
    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;

    UINT64 freq = 0;
    if (FAILED(g->queue->GetTimestampFrequency(&freq)) || freq == 0) return;

    D3D12_QUERY_HEAP_DESC qhd = {};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = 1024;
    ID3D12QueryHeap* heap = nullptr;
    ID3D12Resource* rb = nullptr;
    if (FAILED(g->dev->CreateQueryHeap(&qhd, __uuidof(ID3D12QueryHeap), (void**)&heap)) ||
        !d3d12_create_readback_buf(g->dev, 1024ull * sizeof(UINT64), &rb)) {
        SafeRel(heap); SafeRel(rb);
        return;
    }

    d3d12_forward_token(g, token, pos, nullptr);

    D3d12DecodeProf prof = {};
    prof.heap = heap;

    g->alloc->Reset();
    g->list->Reset(g->alloc, nullptr);
    g->list->SetComputeRootSignature(g->rs);
    RecordForwardPass(g, token, 0, pos, &prof);
    if (prof.next_slot > 0) {
        g->list->ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, (UINT)prof.next_slot, rb, 0);
    }
    g->list->Close();

    ID3D12CommandList* lists[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);
    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 5000);
    }

    void* p = nullptr;
    if (prof.next_slot > 0 && SUCCEEDED(rb->Map(0, nullptr, &p)) && p) {
        const UINT64* ts = (const UINT64*)p;
        double cat_ms[10] = {};
        for (int i = 0; i < prof.n_spans; i++) {
            int s0 = prof.span_s0[i], s1 = prof.span_s1[i];
            if (s0 >= 0 && s1 > s0 && ts[s1] >= ts[s0]) {
                cat_ms[prof.span_cat[i]] += ((double)(ts[s1] - ts[s0]) / (double)freq) * 1000.0;
            }
        }
        D3D12_RANGE empty = { 0, 0 };
        rb->Unmap(0, &empty);
        double tot = 0.0;
        for (int i = 0; i < 10; i++) tot += cat_ms[i];
        printf("[D3D12-DECODE-PROF] pos=%d GPU=%.2fms | Emb=%.2f | RMS=%.2f | Wqkv=%.2f | RoPE=%.2f | Attn=%.2f | Wo=%.2f | FFN=%.2f | W2=%.2f | LMH=%.2f | Arg=%.2f\n",
               pos, tot, cat_ms[0], cat_ms[1], cat_ms[2], cat_ms[3], cat_ms[4],
               cat_ms[5], cat_ms[6], cat_ms[7], cat_ms[8], cat_ms[9]);
        fflush(stdout);
    }
    SafeRel(rb);
    SafeRel(heap);
}

int32_t d3d12_forward_token(SilD3d12State* g, int32_t token, int32_t pos, float* out_logits) {
    if (!g || !g->m) return 0;
    const SilConfig* c = &g->m->cfg;
    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;

    g->alloc->Reset();
    g->list->Reset(g->alloc, nullptr);
    g->list->SetComputeRootSignature(g->rs);

    RecordForwardPass(g, token, 0, pos);

    g->list->CopyBufferRegion(g->rb_tok, 0, g->out_tok.res, 0, 4);
    if (out_logits) {
        g->list->CopyBufferRegion(g->rb_logits, 0, g->logits.res, 0, (UINT64)c->vocab_size * 4ull);
    }
    g->list->Close();

    sil_d3d12_gpu_begin();
    ID3D12CommandList* lists[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);
    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 5000);
    }
    sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
    xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(g->m));
#endif

    int32_t next_tok = 0;
    void* p = nullptr;
    if (SUCCEEDED(g->rb_tok->Map(0, nullptr, &p)) && p) {
        next_tok = *(const int32_t*)p;
        D3D12_RANGE empty = { 0, 0 };
        g->rb_tok->Unmap(0, &empty);
    }
    if (out_logits) {
        void* lp = nullptr;
        if (SUCCEEDED(g->rb_logits->Map(0, nullptr, &lp)) && lp) {
            memcpy(out_logits, lp, (size_t)c->vocab_size * sizeof(float));
            D3D12_RANGE empty = { 0, 0 };
            g->rb_logits->Unmap(0, &empty);
        }
    }
    return next_tok;
}

int d3d12_decode_burst(SilD3d12State* g, int32_t start_tok, int32_t start_pos, int n_steps, int32_t* out_toks) {
    if (!g || !g->m || n_steps <= 0 || !out_toks) return 0;
    const SilConfig* c = &g->m->cfg;
    if (start_tok < 0 || start_tok >= c->vocab_size) start_tok = 0;

    if (g->token_emb_cpu_fallback) {
        int32_t cur = start_tok;
        for (int s = 0; s < n_steps; s++) {
            int32_t pos = (start_pos + s) % (c->max_seq_len > 1 ? (c->max_seq_len - 1) : 1);
            cur = d3d12_forward_token(g, cur, pos, nullptr);
            if (cur < 0) return s;
            out_toks[s] = cur;
        }
        return n_steps;
    }

    uint64_t act_bytes = (uint64_t)sil_model_active_bytes(g->m);
    int max_chunk = (act_bytes <= 120ull * 1024 * 1024) ? 16 :
                    (act_bytes <= 260ull * 1024 * 1024) ? 8 :
                    (act_bytes <= 550ull * 1024 * 1024) ? 4 :
                    (act_bytes <= 950ull * 1024 * 1024) ? 2 : 1;

    int done = 0;
    int32_t cur_tok = start_tok;
    while (done < n_steps) {
        int chunk = n_steps - done;
        if (chunk > max_chunk) chunk = max_chunk;

        g->alloc->Reset();
        g->list->Reset(g->alloc, nullptr);
        g->list->SetComputeRootSignature(g->rs);

        for (int s = 0; s < chunk; s++) {
            int32_t pos = (start_pos + done + s) % (c->max_seq_len > 1 ? (c->max_seq_len - 1) : 1);
            RecordForwardPass(g, (s == 0) ? cur_tok : 0, (s > 0) ? 1 : 0, pos);
            g->list->CopyBufferRegion(g->rb_burst, (UINT64)s * 4ull, g->out_tok.res, 0, 4);
        }
        g->list->Close();

        sil_d3d12_gpu_begin();
        ID3D12CommandList* lists[] = { g->list };
        g->queue->ExecuteCommandLists(1, lists);
        g->fence_val++;
        g->queue->Signal(g->fence, g->fence_val);
        if (g->fence->GetCompletedValue() < g->fence_val) {
            g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
            WaitForSingleObject(g->fence_ev, 10000);
        }
        sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
        xbox_telemetry_add_mem_bytes((uint64_t)chunk * (uint64_t)sil_model_active_bytes(g->m));
#endif

        void* p = nullptr;
        if (SUCCEEDED(g->rb_burst->Map(0, nullptr, &p)) && p) {
            const int32_t* rtoks = (const int32_t*)p;
            for (int s = 0; s < chunk; s++) {
                out_toks[done + s] = rtoks[s];
            }
            D3D12_RANGE empty = { 0, 0 };
            g->rb_burst->Unmap(0, &empty);
        }
        cur_tok = out_toks[done + chunk - 1];
        done += chunk;
    }
    return done;
}

const char* d3d12_device_name(const SilD3d12State* g) {
    return g ? g->dev_name : "D3D12";
}
