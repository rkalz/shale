#include "backends/d3d12_pc/d3d12_pc_internal.h"

extern "C" int32_t d3d12_pc_forward_token(SilD3d12PcState* g, int32_t token, int32_t pos, float* out_logits) {
    if (!g) return -1;
    if (token < 0 || token >= g->cfg.vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= g->cfg.max_seq_len) pos = g->cfg.max_seq_len - 1;

    g->alloc->Reset();
    g->cl->Reset(g->alloc, nullptr);
    g->record_forward_step(token, pos, 0, 0, 0);
    g->cl->CopyBufferRegion(g->rb_tok, 0, g->out_tok.res, 0, 4);
    if (out_logits) {
        g->cl->CopyBufferRegion(g->rb_logits, 0, g->logits.res, 0, (uint64_t)g->cfg.vocab_size * 4ULL);
    }
    g->cl->Close();
    ID3D12CommandList* lists[1] = { g->cl };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence.wait(g->queue);

    int32_t tok = 0;
    void* p = nullptr;
    D3D12_RANGE rr = {0, 4};
    if (SUCCEEDED(g->rb_tok->Map(0, &rr, &p))) {
        tok = *(const int32_t*)p;
        D3D12_RANGE wr = {0, 0};
        g->rb_tok->Unmap(0, &wr);
    }
    if (out_logits) {
        D3D12_RANGE lr = {0, (SIZE_T)g->cfg.vocab_size * 4u};
        if (SUCCEEDED(g->rb_logits->Map(0, &lr, &p))) {
            memcpy(out_logits, p, (size_t)g->cfg.vocab_size * sizeof(float));
            D3D12_RANGE wr = {0, 0};
            g->rb_logits->Unmap(0, &wr);
        }
    }
    return tok;
}

extern "C" int d3d12_pc_forward_burst_sample(SilD3d12PcState* g, int32_t first_token, int32_t start_pos,
                                             int n_steps, float temp, float min_p, uint32_t rng_seed,
                                             int32_t* out_toks) {
    if (!g || n_steps <= 0) return -1;
    if (n_steps > 256) n_steps = 256;
    if (start_pos < 0 || start_pos + n_steps > g->cfg.max_seq_len) return -1;

    g->alloc->Reset();
    g->cl->Reset(g->alloc, nullptr);
    for (int i = 0; i < n_steps; i++) {
        uint32_t step_seed = (temp > 0.0f) ? (rng_seed ^ ((uint32_t)i * 0x9e3779b9u)) : 0u;
        g->record_forward_step(first_token, start_pos + i, (i > 0) ? 1 : 0, (uint32_t)i, 0,
                               temp, min_p, step_seed);
    }
    g->cl->CopyBufferRegion(g->rb_tok, 0, g->out_tok.res, 0, (uint64_t)n_steps * 4ULL);
    g->cl->Close();
    ID3D12CommandList* lists[1] = { g->cl };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence.wait(g->queue);

    void* p = nullptr;
    D3D12_RANGE rr = {0, (SIZE_T)n_steps * 4u};
    if (SUCCEEDED(g->rb_tok->Map(0, &rr, &p))) {
        memcpy(out_toks, p, (size_t)n_steps * sizeof(int32_t));
        D3D12_RANGE wr = {0, 0};
        g->rb_tok->Unmap(0, &wr);
    }
    return 0;
}

extern "C" int d3d12_pc_forward_burst(SilD3d12PcState* g, int32_t first_token, int32_t start_pos,
                                      int n_steps, int32_t* out_toks) {
    return d3d12_pc_forward_burst_sample(g, first_token, start_pos, n_steps, 0.0f, 0.0f, 0u, out_toks);
}

extern "C" int d3d12_pc_forward_burst_batch(SilD3d12PcState* g, const int32_t* first_tokens,
                                            int32_t start_pos, int batch_b, int n_steps,
                                            int copy_prefix_kv, float temp, float min_p,
                                            uint32_t rng_seed, int32_t* out_toks) {
    if (!g || !first_tokens || !out_toks || batch_b < 1 || batch_b > 8 || n_steps < 1) return -1;
    if (start_pos < 0 || start_pos + n_steps > g->cfg.max_seq_len) return -1;
    if (g->cfg.head_dim > 256) return -1;
    if (g->cfg.arch_flags & SIL_FLAG_MOE) {
        if (g->moe.n_experts > 32 || g->moe.top_k > 4 || g->moe.top_k < 1) return -1;
        for (int32_t l = 0; l < g->cfg.n_layers; l++) {
            const GpuLayerPc* L = &g->layers[l];
            if (!L->is_moe) continue;
            int q1 = L->exp_w1.quant_type, q3 = L->exp_w3.quant_type, q2 = L->exp_w2.quant_type;
            if ((q1 != SIL_QUANT_T158 && q1 != SIL_QUANT_FP32) ||
                (q3 != SIL_QUANT_T158 && q3 != SIL_QUANT_FP32) ||
                (q2 != SIL_QUANT_T158 && q2 != SIL_QUANT_FP32)) {
                return -1;
            }
        }
    }
    if (!g->ensure_batch_buffers(batch_b, n_steps)) return -1;

    uint32_t kv_dim = (uint32_t)(g->cfg.n_kv_heads * g->cfg.head_dim);
    uint64_t kv_stride = g->k_caches[0].bytes;

    g->alloc->Reset();
    g->cl->Reset(g->alloc, nullptr);
    g->cl->SetComputeRootSignature(g->rs);

    if (copy_prefix_kv && start_pos > 0) {
        uint64_t pfx_bytes = 0, sc_bytes = 0;
        if (g->kv_type == SIL_KV_FP32)      pfx_bytes = (uint64_t)start_pos * kv_dim * 4ULL;
        else if (g->kv_type == SIL_KV_FP16) pfx_bytes = (uint64_t)start_pos * kv_dim * 2ULL;
        else {
            pfx_bytes = (uint64_t)start_pos * kv_dim;
            sc_bytes = (uint64_t)start_pos * (uint64_t)g->cfg.n_kv_heads * 4ULL;
        }
        for (int32_t l = 0; l < g->cfg.n_layers; l++) {
            for (int b = 0; b < batch_b; b++) {
                uint64_t dst_off = (uint64_t)b * kv_stride;
                g->cl->CopyBufferRegion(g->b_k_caches[l].res, dst_off, g->k_caches[l].res, 0, pfx_bytes);
                g->cl->CopyBufferRegion(g->b_v_caches[l].res, dst_off, g->v_caches[l].res, 0, pfx_bytes);
                if (sc_bytes > 0) {
                    uint64_t soff = (uint64_t)g->kv_scale_off_bytes;
                    g->cl->CopyBufferRegion(g->b_k_caches[l].res, dst_off + soff, g->k_caches[l].res, soff, sc_bytes);
                    g->cl->CopyBufferRegion(g->b_v_caches[l].res, dst_off + soff, g->v_caches[l].res, soff, sc_bytes);
                }
            }
        }
        sil_d3d12_pc_uav_barrier(g->cl);
    }

    for (int i = 0; i < n_steps; i++) {
        uint32_t step_seed = (temp > 0.0f) ? (rng_seed ^ ((uint32_t)i * 0x9e3779b9u)) : 0u;
        g->record_forward_step_batch(first_tokens, (uint32_t)batch_b, start_pos + i, (i > 0) ? 1 : 0,
                                     (uint32_t)i, temp, min_p, step_seed);
    }
    uint64_t out_bytes = (uint64_t)batch_b * (uint64_t)n_steps * 4ULL;
    g->cl->CopyBufferRegion(g->b_rb_tok, 0, g->b_out_tok.res, 0, out_bytes);
    g->cl->Close();
    ID3D12CommandList* lists[1] = { g->cl };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence.wait(g->queue);

    void* p = nullptr;
    D3D12_RANGE rr = {0, (SIZE_T)out_bytes};
    if (SUCCEEDED(g->b_rb_tok->Map(0, &rr, &p))) {
        memcpy(out_toks, p, (size_t)out_bytes);
        D3D12_RANGE wr = {0, 0};
        g->b_rb_tok->Unmap(0, &wr);
    } else {
        return -1;
    }
    return 0;
}

extern "C" int d3d12_pc_prefill_tokens(SilD3d12PcState* g, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!g || !tokens || n_tokens <= 0) return 0;
    if (start_pos < 0 || start_pos + n_tokens > g->cfg.max_seq_len) return -1;

    uint32_t d = (uint32_t)g->cfg.d_model;
    uint32_t q_dim = (uint32_t)(g->cfg.n_heads * g->cfg.head_dim);
    uint32_t kv_dim = (uint32_t)(g->cfg.n_kv_heads * g->cfg.head_dim);
    uint32_t d_ff = (uint32_t)g->cfg.d_ff;
    uint32_t kv_t = (uint32_t)g->kv_type;

    bool use_ar = (g->cfg.arch_flags & SIL_FLAG_ATTNRES) != 0;
    bool use_moe = (g->cfg.arch_flags & SIL_FLAG_MOE) != 0;
    const uint32_t B = use_moe ? 8u : 16u;
    bool can_batch = !use_moe || (g->can_batch_moe_prefill() && g->ensure_moe_batch_scratch(8));
    int32_t ar_s_blk = sil_attnres_block_size(g->cfg.n_layers);

    for (int base = 0; base < n_tokens; ) {
        int chunk_end = (base + 64 < n_tokens) ? (base + 64) : n_tokens;
        g->alloc->Reset();
        g->cl->Reset(g->alloc, nullptr);
        g->cl->SetComputeRootSignature(g->rs);

        int i = base;
        while (can_batch && i + (int)B <= chunk_end) {
        uint32_t ar_n_comp = 1u, ar_has_p = 0u;
        for (uint32_t k = 0; k < B; k++) {
            g->cl->SetPipelineState(g->pso_embed);
            uint32_t pe[16] = { d, (uint32_t)tokens[i + (int)k], (uint32_t)g->cfg.vocab_size, 0u };
            g->set_consts(pe);
            g->set_srv(0, g->token_emb.va);
            g->set_srv(1, g->out_tok.va);
            g->set_uav(0, g->x.va);
            g->cl->Dispatch(1, 1, 1);
            sil_d3d12_pc_uav_barrier(g->cl);
            g->cl->CopyBufferRegion(g->px.res, (uint64_t)k * d * 4ULL, g->x.res, 0, d * 4ULL);
            sil_d3d12_pc_uav_barrier(g->cl);
        }
        if (use_ar) {
            g->dispatch_attnres(nullptr, 0u, 0u, 0u, 1u, &g->par_pool, B, &g->px, &g->par_p);
        }

        for (int32_t l = 0; l < g->cfg.n_layers; l++) {
            const GpuLayerPc* L = &g->layers[l];
            uint32_t qkv_dim = q_dim + 2u * kv_dim;
            if (use_ar) {
                g->dispatch_attnres(&L->ar_att, ar_n_comp, ar_has_p, 0u, 0u, &g->px, B, &g->par_pool, &g->par_p);
            }
            g->dispatch_rmsnorm(&g->px, &L->rms_att, &g->pxb, d, B);
            g->dispatch_gemm(&L->wqkv, &g->pxb, &g->pqkv, B, qkv_dim, d);

            for (uint32_t k = 0; k < B; k++) {
                int32_t p = start_pos + i + (int32_t)k;
                g->cl->CopyBufferRegion(g->qkv.res, 0, g->pqkv.res, (uint64_t)k * qkv_dim * 4ULL, (uint64_t)qkv_dim * 4ULL);
                sil_d3d12_pc_uav_barrier(g->cl);

                g->cl->SetPipelineState(g->pso_rope_kv);
                uint32_t pr[16] = {
                    (uint32_t)g->cfg.n_heads, (uint32_t)g->cfg.n_kv_heads, (uint32_t)g->cfg.head_dim,
                    (uint32_t)p, (uint32_t)g->cfg.max_seq_len, g->cfg.arch_flags,
                    (uint32_t)l, kv_t, as_u32(g->cfg.rms_eps), g->kv_scale_off_bytes,
                    q_dim, q_dim + kv_dim, k * kv_dim
                };
                g->set_consts(pr);
                g->set_srv(0, g->qkv.va);
                g->set_srv(1, g->qkv.va);
                g->set_srv(2, g->qkv.va);
                g->set_srv(3, g->rope_cos.va);
                g->set_srv(4, g->rope_sin.va);
                g->set_uav(0, g->q_rot.va);
                g->set_uav(1, (kv_t == 0u) ? g->k_caches[l].va : g->k_tmp.va);
                g->set_uav(2, (kv_t == 0u) ? g->v_caches[l].va : g->v_tmp.va);
                g->set_uav(3, g->pv0.va);
                g->cl->Dispatch((uint32_t)(g->cfg.n_heads + g->cfg.n_kv_heads), 1, 1);
                sil_d3d12_pc_uav_barrier(g->cl);

                if (kv_t != 0u) {
                    g->cl->SetPipelineState(g->pso_kv_pack);
                    uint32_t pk_c[16] = { (uint32_t)g->cfg.n_kv_heads, (uint32_t)g->cfg.head_dim, (uint32_t)p, kv_t, g->kv_scale_off_bytes };
                    g->set_consts(pk_c);
                    g->set_srv(0, g->k_tmp.va);
                    g->set_srv(1, g->v_tmp.va);
                    g->set_uav(0, g->k_caches[l].va);
                    g->set_uav(1, g->v_caches[l].va);
                    g->cl->Dispatch((uint32_t)g->cfg.n_kv_heads, 1, 1);
                    sil_d3d12_pc_uav_barrier(g->cl);
                }

                g->cl->SetPipelineState(g->pso_gqa_attn);
                uint32_t pa[16] = { (uint32_t)g->cfg.n_heads, (uint32_t)g->cfg.n_kv_heads, (uint32_t)g->cfg.head_dim, (uint32_t)p, kv_t, g->kv_scale_off_bytes };
                g->set_consts(pa);
                g->set_srv(0, g->q_rot.va);
                g->set_srv(1, g->k_caches[l].va);
                g->set_srv(2, g->v_caches[l].va);
                g->set_uav(0, g->xb2.va);
                g->cl->Dispatch((uint32_t)g->cfg.n_heads, 1, 1);
                sil_d3d12_pc_uav_barrier(g->cl);

                if (g->cfg.use_subln) g->dispatch_rmsnorm(&g->xb2, &L->rms_sub_att, &g->xb2, q_dim, 1);
                g->cl->CopyBufferRegion(g->pxb2.res, (uint64_t)k * q_dim * 4ULL, g->xb2.res, 0, q_dim * 4ULL);
                sil_d3d12_pc_uav_barrier(g->cl);
            }

            g->dispatch_gemm(&L->wo, &g->pxb2, &g->pxb, B, d, q_dim);
            uint32_t pva[16] = { B * d };
            if (use_ar) {
                if (!ar_has_p) {
                    g->cl->CopyBufferRegion(g->par_p.res, 0, g->pxb.res, 0, (uint64_t)B * d * 4ULL);
                } else {
                    g->cl->SetPipelineState(g->pso_vec_add);
                    g->set_consts(pva);
                    g->set_srv(0, g->pxb.va);
                    g->set_uav(0, g->par_p.va);
                    g->cl->Dispatch((B * d + 255u) / 256u, 1, 1);
                }
                sil_d3d12_pc_uav_barrier(g->cl);
                ar_has_p = 1u;
                g->dispatch_attnres(&L->ar_ffn, ar_n_comp, ar_has_p, 0u, 0u, &g->px, B, &g->par_pool, &g->par_p);
            } else {
                g->cl->SetPipelineState(g->pso_vec_add);
                g->set_consts(pva);
                g->set_srv(0, g->pxb.va);
                g->set_uav(0, g->px.va);
                g->cl->Dispatch((B * d + 255u) / 256u, 1, 1);
                sil_d3d12_pc_uav_barrier(g->cl);
            }

            g->dispatch_rmsnorm(&g->px, &L->rms_ffn, &g->pxb, d, B);
            GpuBufPc* ffn_dst = use_ar ? &g->par_p : &g->px;
            uint32_t is_silu = (g->cfg.arch_flags & SIL_FLAG_SILU) ? 1u : 0u;
            if (!L->is_moe) {
                g->dispatch_gemm(&L->w1, &g->pxb, &g->phb, B, d_ff, d);
                g->dispatch_gemm(&L->w3, &g->pxb, &g->phb2, B, d_ff, d);
                g->cl->SetPipelineState(g->pso_ffn_act);
                uint32_t pf[16] = { d_ff, is_silu, B };
                g->set_consts(pf);
                g->set_srv(0, g->phb.va);
                g->set_srv(1, g->phb2.va);
                g->set_uav(0, g->phb.va);
                g->cl->Dispatch((B * d_ff + 255u) / 256u, 1, 1);
                sil_d3d12_pc_uav_barrier(g->cl);
                if (g->cfg.use_subln) g->dispatch_rmsnorm(&g->phb, &L->rms_sub_ffn, &g->phb, d_ff, B);
                g->dispatch_gemm(&L->w2, &g->phb, &g->pxb, B, d, d_ff);
                g->cl->SetPipelineState(g->pso_vec_add);
                g->set_consts(pva);
                g->set_srv(0, g->pxb.va);
                g->set_uav(0, ffn_dst->va);
                g->cl->Dispatch((B * d + 255u) / 256u, 1, 1);
                sil_d3d12_pc_uav_barrier(g->cl);
            } else {
                if (g->moe.d_ff_shared > 0) {
                    uint32_t d_sh = (uint32_t)g->moe.d_ff_shared;
                    g->dispatch_gemm(&L->w1, &g->pxb, &g->phb, B, d_sh, d);
                    g->dispatch_gemm(&L->w3, &g->pxb, &g->phb2, B, d_sh, d);
                    g->cl->SetPipelineState(g->pso_ffn_act);
                    uint32_t pf[16] = { d_sh, is_silu, B };
                    g->set_consts(pf);
                    g->set_srv(0, g->phb.va);
                    g->set_srv(1, g->phb2.va);
                    g->set_uav(0, g->phb.va);
                    g->cl->Dispatch((B * d_sh + 255u) / 256u, 1, 1);
                    sil_d3d12_pc_uav_barrier(g->cl);
                    g->dispatch_gemm(&L->w2, &g->phb, &g->b_sh_out, B, d, d_sh);
                    g->cl->SetPipelineState(g->pso_vec_add);
                    g->set_consts(pva);
                    g->set_srv(0, g->b_sh_out.va);
                    g->set_uav(0, ffn_dst->va);
                    g->cl->Dispatch((B * d + 255u) / 256u, 1, 1);
                    sil_d3d12_pc_uav_barrier(g->cl);
                }
                uint32_t K = (uint32_t)g->moe.top_k, ne = (uint32_t)g->moe.n_experts, d_ex = (uint32_t)g->moe.d_ff_expert;
                g->cl->SetPipelineState(g->pso_moe_route_batch);
                uint32_t pm[16] = { d, ne, K, B };
                g->set_consts(pm);
                g->set_srv(0, g->pxb.va);
                g->set_srv(1, L->router_w.va);
                g->set_srv(2, L->router_bias.va);
                g->set_uav(0, g->b_moe_route_buf.va);
                g->cl->Dispatch(B, 1, 1);
                sil_d3d12_pc_uav_barrier(g->cl);
                g->dispatch_moe_gemm_batch(&L->exp_w1, &g->pxb, &g->b_moe_hb, B, K, ne, d_ex, d,
                                           L->exp13_q_stride, L->exp13_s_stride, 0u, 0u, &g->b_moe_route_buf);
                g->dispatch_moe_gemm_batch(&L->exp_w3, &g->pxb, &g->b_moe_hb2, B, K, ne, d_ex, d,
                                           L->exp13_q_stride, L->exp13_s_stride, 0u, 0u, &g->b_moe_route_buf);
                g->cl->SetPipelineState(g->pso_ffn_act);
                uint32_t pfm[16] = { d_ex, is_silu, B * K };
                g->set_consts(pfm);
                g->set_srv(0, g->b_moe_hb.va);
                g->set_srv(1, g->b_moe_hb2.va);
                g->set_uav(0, g->b_moe_hb.va);
                g->cl->Dispatch((B * K * d_ex + 255u) / 256u, 1, 1);
                sil_d3d12_pc_uav_barrier(g->cl);
                g->dispatch_moe_gemm_batch(&L->exp_w2, &g->b_moe_hb, &g->b_moe_out, B, K, ne, d, d_ex,
                                           L->exp2_q_stride, L->exp2_s_stride, 1u, 1u, &g->b_moe_route_buf);
                g->cl->SetPipelineState(g->pso_moe_accum_batch);
                uint32_t pac[16] = { d, B, K };
                g->set_consts(pac);
                g->set_srv(0, g->b_moe_out.va);
                g->set_uav(0, ffn_dst->va);
                g->cl->Dispatch((B * d + 255u) / 256u, 1, 1);
                sil_d3d12_pc_uav_barrier(g->cl);
            }
            if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == g->cfg.n_layers - 1))) {
                g->dispatch_attnres(nullptr, 0u, 0u, ar_n_comp * B * d, 2u, &g->par_pool, B, &g->par_pool, &g->par_p);
                ar_n_comp++;
                ar_has_p = 0u;
            }
        }
        i += (int)B;
    }

        for (; i < chunk_end; i++) {
            g->record_forward_step(tokens[i], start_pos + i, 0, 0, 1);
        }

        g->cl->Close();
        ID3D12CommandList* lists[1] = { g->cl };
        g->queue->ExecuteCommandLists(1, lists);
        g->fence.wait(g->queue);
        base = chunk_end;
    }
    return 0;
}

extern "C" int d3d12_pc_score_tokens(SilD3d12PcState* g, const int32_t* in_toks,
                                     const int32_t* tgt_toks, int n_steps, int32_t start_pos,
                                     float* out_lp, float* out_h) {
    if (!g || !g->pso_score_lp_ent || !in_toks || !tgt_toks || !out_lp || n_steps <= 0) return -1;
    if (start_pos < 0 || start_pos + n_steps > g->cfg.max_seq_len) return -1;
    for (int off = 0; off < n_steps; ) {
        int chunk = n_steps - off;
        if (chunk > 128) chunk = 128;
        g->alloc->Reset();
        g->cl->Reset(g->alloc, nullptr);
        g->cl->SetComputeRootSignature(g->rs);
        for (int i = 0; i < chunk; i++) {
            g->record_forward_step(in_toks[off + i], start_pos + off + i, 0, 0, 2);
            g->cl->SetPipelineState(g->pso_score_lp_ent);
            uint32_t ps[16] = {
                (uint32_t)g->cfg.vocab_size, (uint32_t)tgt_toks[off + i],
                (uint32_t)i, out_h ? 1u : 0u
            };
            g->set_consts(ps);
            g->set_srv(0, g->logits.va);
            g->set_uav(0, g->out_tok.va);
            g->cl->Dispatch(1, 1, 1);
            sil_d3d12_pc_uav_barrier(g->cl);
        }
        uint64_t rb_bytes = (uint64_t)chunk * 8ULL;
        g->cl->CopyBufferRegion(g->rb_tok, 0, g->out_tok.res, 0, rb_bytes);
        g->cl->Close();
        ID3D12CommandList* lists[1] = { g->cl };
        g->queue->ExecuteCommandLists(1, lists);
        g->fence.wait(g->queue);

        void* p = nullptr;
        D3D12_RANGE rr = {0, (SIZE_T)rb_bytes};
        if (FAILED(g->rb_tok->Map(0, &rr, &p))) return -1;
        const float* fp = (const float*)p;
        for (int i = 0; i < chunk; i++) {
            out_lp[off + i] = fp[i * 2];
            if (out_h) out_h[off + i] = fp[i * 2 + 1];
        }
        D3D12_RANGE wr = {0, 0};
        g->rb_tok->Unmap(0, &wr);
        off += chunk;
    }
    return 0;
}
