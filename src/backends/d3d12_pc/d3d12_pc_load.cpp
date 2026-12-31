#include "backends/d3d12_pc/d3d12_pc_internal.h"

extern "C" int d3d12_pc_is_available(SilD3d12PcTarget target) {
    SilD3d12Api api;
    SilD3d12PcAdapterInfo info;
    if (!sil_d3d12_pc_open_adapter(api, target_to_vendor(target), &info)) return 0;
    info.dev->Release();
    return 1;
}

extern "C" SilD3d12PcState* d3d12_pc_state_create_kv(const SilModel* m, SilD3d12PcTarget target,
                                                     SilKvType kv_type, int burst_mode, const char* kernel_dir) {
    if (!m) return nullptr;
    SilD3d12PcState* g = new SilD3d12PcState();
    g->cfg = m->cfg;
    g->moe = m->moe;
    g->kv_type = kv_type;
    g->burst_mode = burst_mode;

    if (!sil_d3d12_pc_open_adapter(g->api, target_to_vendor(target), &g->info)) {
        delete g;
        return nullptr;
    }

    const char* variant = g->info.is_wave32 ? "w32" : "wave";
    snprintf(g->dev_name, sizeof(g->dev_name), "%s (D3D12 SM6.%u %s %u-lanes%s)",
             g->info.desc, g->info.shader_model & 0xFu, variant, g->info.total_lanes,
             SIL_D3D12_IS_WSL ? " WSL2" : " Win");

    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(g->info.dev->CreateCommandQueue(&qd, SIL_PPV(ID3D12CommandQueue, &g->queue))) ||
        FAILED(g->info.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, SIL_PPV(ID3D12CommandAllocator, &g->alloc))) ||
        FAILED(g->info.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g->alloc, nullptr, SIL_PPV(ID3D12GraphicsCommandList, &g->cl))) ||
        !g->fence.init(g->info.dev)) {
        delete g;
        return nullptr;
    }
    g->cl->Close();
    g->rs = sil_d3d12_pc_create_root_sig(g->api, g->info.dev);
    if (!g->rs) { delete g; return nullptr; }

    char dxil_dir[512];
    sil_d3d12_pc_resolve_dxil_dir(kernel_dir, dxil_dir, sizeof(dxil_dir));

    auto load = [&](const char* entry) -> ID3D12PipelineState* {
        return sil_d3d12_pc_load_pso(g->info.dev, g->rs, dxil_dir, entry, variant, 0);
    };
    g->pso_embed         = load("embed_lookup_rdna3");
    g->pso_rmsnorm       = load("rmsnorm_rdna3");
    g->pso_attnres       = load("attnres_rdna3");
    g->pso_gemv_fp32     = load("gemv_fp32_rdna3");
    g->pso_gemv_fp16     = load("gemv_fp16_rdna3");
    g->pso_gemv_q4       = load("gemv_q4_0_rdna3");
    g->pso_gemv_t158     = load("gemv_t158_rdna3");
    g->pso_gemv_glu_q4   = load("gemv_glu_q4_0_rdna3");
    g->pso_gemv_glu_t158 = load("gemv_glu_t158_rdna3");
    g->pso_gemm_fp32       = load("gemm_fp32_rdna3");
    g->pso_gemm_fp16       = load("gemm_fp16_rdna3");
    g->pso_gemm_q4         = load("gemm_q4_0_rdna3");
    g->pso_gemm_t158       = load("gemm_t158_rdna3");
    g->pso_ffn_act         = load("ffn_act_rdna3");
    g->pso_vec_add         = load("vec_add_rdna3");
    g->pso_rope_kv         = load("rope_qk_kv_rdna3");
    g->pso_kv_pack         = load("kv_pack_rdna3");
    g->pso_gqa_attn        = load("gqa_attn_rdna3");
    g->pso_gqa_attn_sieve  = load("gqa_attn_sieve_rdna3"); /* optional */
    g->pso_softcap         = load("softcap_rdna3");
    g->pso_argmax          = load("argmax_rdna3");
    g->pso_score_lp_ent    = load("score_tok_lp_ent_rdna3"); /* optional */
    g->pso_moe_route       = load("moe_route_rdna3");
    g->pso_embed_batch     = load("embed_lookup_batch_rdna3");
    g->pso_rope_kv_batch   = load("rope_qk_kv_batch_rdna3");
    g->pso_gqa_attn_batch  = load("gqa_attn_batch_rdna3");
    g->pso_moe_route_batch = load("moe_route_batch_rdna3");
    g->pso_gemm_t158_moe   = load("gemm_t158_moe_rdna3");
    g->pso_gemm_fp32_moe   = load("gemm_fp32_moe_rdna3");
    g->pso_moe_accum_batch = load("moe_accum_batch_rdna3");
    g->pso_argmax_batch    = load("argmax_batch_rdna3");

    if (!g->pso_embed || !g->pso_rmsnorm || !g->pso_attnres || !g->pso_gemv_fp32 || !g->pso_gemv_fp16 || !g->pso_gemv_q4 ||
        !g->pso_gemv_t158 || !g->pso_gemv_glu_q4 || !g->pso_gemv_glu_t158 ||
        !g->pso_gemm_fp32 || !g->pso_gemm_fp16 || !g->pso_gemm_q4 || !g->pso_gemm_t158 ||
        !g->pso_ffn_act || !g->pso_vec_add || !g->pso_rope_kv || !g->pso_kv_pack ||
        !g->pso_gqa_attn || !g->pso_softcap || !g->pso_argmax || !g->pso_moe_route ||
        !g->pso_embed_batch || !g->pso_rope_kv_batch || !g->pso_gqa_attn_batch || !g->pso_moe_route_batch ||
        !g->pso_gemm_t158_moe || !g->pso_gemm_fp32_moe || !g->pso_moe_accum_batch || !g->pso_argmax_batch) {
        delete g;
        return nullptr;
    }

    const SilConfig* c = &m->cfg;
    uint32_t d = (uint32_t)c->d_model;
    uint32_t q_dim = (uint32_t)(c->n_heads * c->head_dim);
    uint32_t kv_dim = (uint32_t)(c->n_kv_heads * c->head_dim);
    uint32_t half_hd = (uint32_t)(c->head_dim / 2);

    if (!g->upload_bytes(&g->token_emb, m->token_emb, (uint64_t)c->vocab_size * d * 4ULL) ||
        !g->upload_bytes(&g->rms_final, m->rms_final, (uint64_t)d * 4ULL) ||
        !g->upload_mat(&g->lm_head, &m->lm_head)) {
        delete g;
        return nullptr;
    }
    if (c->arch_flags & SIL_FLAG_ATTNRES) {
        if (!g->upload_bytes(&g->ar_final, m->attnres_final, (uint64_t)d * 4ULL)) {
            delete g;
            return nullptr;
        }
    }

    size_t rsz = (size_t)c->max_seq_len * half_hd;
    float* rcos = (float*)malloc(rsz * sizeof(float));
    float* rsin = (float*)malloc(rsz * sizeof(float));
    sil_layer_rope_build_tables(rcos, rsin, c->max_seq_len, c->head_dim, c->rope_theta);
    bool rok = g->upload_bytes(&g->rope_cos, rcos, rsz * 4ULL) && g->upload_bytes(&g->rope_sin, rsin, rsz * 4ULL);
    free(rcos); free(rsin);
    if (!rok) { delete g; return nullptr; }

    g->layers = new GpuLayerPc[c->n_layers];
    for (int32_t l = 0; l < c->n_layers; l++) {
        const SilLayer* L = &m->layers[l];
        GpuLayerPc* G = &g->layers[l];
        if (!g->upload_bytes(&G->rms_att, L->rms_att, d * 4ULL) ||
            !g->upload_bytes(&G->rms_ffn, L->rms_ffn, d * 4ULL) ||
            !g->upload_mat_concat3(&G->wqkv, &L->wq, &L->wk, &L->wv) || !g->upload_mat(&G->wo, &L->wo)) {
            delete g;
            return nullptr;
        }
        G->is_moe = L->is_moe;
        if (!L->is_moe) {
            if (!g->upload_mat(&G->w1, &L->w1) || !g->upload_mat(&G->w3, &L->w3) ||
                !g->upload_mat(&G->w2, &L->w2)) {
                delete g;
                return nullptr;
            }
        } else {
            int32_t ne = m->moe.n_experts;
            if (m->moe.d_ff_shared > 0) {
                if (!g->upload_mat(&G->w1, &L->w1) || !g->upload_mat(&G->w3, &L->w3) ||
                    !g->upload_mat(&G->w2, &L->w2)) {
                    delete g;
                    return nullptr;
                }
            }
            if (!g->upload_bytes(&G->router_w, L->router_w, (uint64_t)ne * d * 4ULL) ||
                !g->upload_bytes(&G->router_bias, L->router_bias, (uint64_t)ne * 4ULL) ||
                !g->upload_mat_array(&G->exp_w1, &G->exp13_q_stride, &G->exp13_s_stride, L->exp_w1, ne) ||
                !g->upload_mat_array(&G->exp_w3, &G->exp13_q_stride, &G->exp13_s_stride, L->exp_w3, ne) ||
                !g->upload_mat_array(&G->exp_w2, &G->exp2_q_stride, &G->exp2_s_stride, L->exp_w2, ne)) {
                delete g;
                return nullptr;
            }
        }
        if (c->use_subln) {
            if (!g->upload_bytes(&G->rms_sub_att, L->rms_sub_att, q_dim * 4ULL) ||
                (!L->is_moe && !g->upload_bytes(&G->rms_sub_ffn, L->rms_sub_ffn, (uint64_t)c->d_ff * 4ULL))) {
                delete g;
                return nullptr;
            }
        }
        if (c->arch_flags & SIL_FLAG_ATTNRES) {
            if (!g->upload_bytes(&G->ar_att, L->attnres_att, d * 4ULL) ||
                !g->upload_bytes(&G->ar_ffn, L->attnres_ffn, d * 4ULL)) {
                delete g;
                return nullptr;
            }
        }
    }

    const uint64_t PB = 16ULL;
    uint32_t max_ff = (uint32_t)c->d_ff;
    if (c->arch_flags & SIL_FLAG_MOE) {
        if ((uint32_t)m->moe.d_ff_shared > max_ff) max_ff = (uint32_t)m->moe.d_ff_shared;
        if ((uint32_t)m->moe.d_ff_expert > max_ff) max_ff = (uint32_t)m->moe.d_ff_expert;
    }
    g->init_buf(&g->x, d * 4ULL);
    g->init_buf(&g->xb, (d > max_ff ? d : max_ff) * 4ULL);
    g->init_buf(&g->xb2, (q_dim > d ? q_dim : d) * 4ULL);
    g->init_buf(&g->hb, (uint64_t)max_ff * 4ULL);
    g->init_buf(&g->hb2, (uint64_t)max_ff * 4ULL);
    g->init_buf(&g->moe_route_buf, 256ULL);
    uint32_t qkv_dim = q_dim + 2u * kv_dim;
    g->init_buf(&g->qkv, (uint64_t)qkv_dim * 4ULL);
    g->init_buf(&g->q_rot, q_dim * 4ULL);
    g->init_buf(&g->k_tmp, kv_dim * 4ULL);
    g->init_buf(&g->v_tmp, kv_dim * 4ULL);
    g->init_buf(&g->v0_cur, kv_dim * 4ULL);
    if (c->arch_flags & SIL_FLAG_ATTNRES) {
        g->init_buf(&g->ar_pool, (uint64_t)SIL_ATTNRES_MAX_SRC * d * 4ULL);
        g->init_buf(&g->ar_p, d * 4ULL);
    }
    g->init_buf(&g->logits, (uint64_t)c->vocab_size * 4ULL);
    g->init_buf(&g->out_tok, 256ULL * 4ULL);

    g->init_buf(&g->px, PB * d * 4ULL);
    g->init_buf(&g->pxb, PB * d * 4ULL);
    g->init_buf(&g->pxb2, PB * q_dim * 4ULL);
    g->init_buf(&g->phb, PB * (uint64_t)max_ff * 4ULL);
    g->init_buf(&g->phb2, PB * (uint64_t)max_ff * 4ULL);
    g->init_buf(&g->pqkv, PB * (uint64_t)qkv_dim * 4ULL);
    g->init_buf(&g->pv0, PB * (uint64_t)kv_dim * 4ULL);
    if (c->arch_flags & SIL_FLAG_ATTNRES) {
        g->init_buf(&g->par_pool, (uint64_t)SIL_ATTNRES_MAX_SRC * PB * d * 4ULL);
        g->init_buf(&g->par_p, PB * d * 4ULL);
    }

    uint64_t kv_elems = (uint64_t)c->max_seq_len * kv_dim;
    uint64_t kv_bytes = kv_elems * 4ULL;
    if (kv_type == SIL_KV_FP16) {
        kv_bytes = kv_elems * 2ULL;
    } else if (kv_type == SIL_KV_INT8) {
        uint64_t soff = (kv_elems + 255ULL) & ~255ULL;
        g->kv_scale_off_bytes = (uint32_t)soff;
        kv_bytes = soff + (uint64_t)c->max_seq_len * (uint64_t)c->n_kv_heads * 4ULL;
    }
    g->k_caches = new GpuBufPc[c->n_layers];
    g->v_caches = new GpuBufPc[c->n_layers];
    for (int32_t l = 0; l < c->n_layers; l++) {
        g->init_buf(&g->k_caches[l], kv_bytes);
        g->init_buf(&g->v_caches[l], kv_bytes);
    }

    g->rb_tok = sil_d3d12_pc_create_buf(g->info.dev, 256ULL * 4ULL, D3D12_HEAP_TYPE_READBACK,
                                        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    g->rb_logits = sil_d3d12_pc_create_buf(g->info.dev, (uint64_t)c->vocab_size * 4ULL,
                                           D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                           D3D12_RESOURCE_STATE_COPY_DEST);
    return g;
}

extern "C" void d3d12_pc_state_free(SilD3d12PcState* g) {
    delete g;
}

extern "C" void d3d12_pc_state_reset_kv(SilD3d12PcState* g) {
    if (g) g->sieve_n_active = 0;
}

extern "C" const char* d3d12_pc_device_name(const SilD3d12PcState* g) {
    return g ? g->dev_name : "none";
}

