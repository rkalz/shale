#include "backends/d3d12_pc/d3d12_pc_internal.h"

void SilD3d12PcState::release_batch_buffers() {
    if (b_rb_tok) { b_rb_tok->Release(); b_rb_tok = nullptr; }
    pq_rot.release(); b_logits.release(); b_out_tok.release();
    b_moe_route_buf.release(); b_moe_hb.release(); b_moe_hb2.release();
    b_moe_out.release(); b_sh_out.release();
    if (b_k_caches) {
        for (int32_t l = 0; l < cfg.n_layers; l++) b_k_caches[l].release();
        delete[] b_k_caches;
        b_k_caches = nullptr;
    }
    if (b_v_caches) {
        for (int32_t l = 0; l < cfg.n_layers; l++) b_v_caches[l].release();
        delete[] b_v_caches;
        b_v_caches = nullptr;
    }
    batch_max_b = 0;
    batch_max_gen = 0;
}

bool SilD3d12PcState::ensure_batch_buffers(int need_b, int need_gen) {
    const int max_b = 8;
    int target_gen = (cfg.max_seq_len < 1024) ? cfg.max_seq_len : 1024;
    if (target_gen < need_gen) target_gen = need_gen;
    if (target_gen < 32) target_gen = 32;
    if (need_b > max_b) return false;
    if (batch_max_b >= max_b && batch_max_gen >= need_gen) return true;
    if (b_k_caches && batch_max_b >= max_b && batch_max_gen < need_gen) {
        /* Only grow token output/readback buffers */
        if (b_rb_tok) { b_rb_tok->Release(); b_rb_tok = nullptr; }
        b_out_tok.release();
        uint64_t obytes = (uint64_t)max_b * (uint64_t)target_gen * 4ULL;
        if (!init_buf(&b_out_tok, obytes)) return false;
        b_rb_tok = sil_d3d12_pc_create_buf(info.dev, b_out_tok.bytes, D3D12_HEAP_TYPE_READBACK,
                                           D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!b_rb_tok) return false;
        batch_max_gen = target_gen;
        return true;
    }
    release_batch_buffers();
    uint32_t d = (uint32_t)cfg.d_model;
    uint32_t q_dim = (uint32_t)(cfg.n_heads * cfg.head_dim);
    uint64_t kv_stride = k_caches ? k_caches[0].bytes : 0ULL;
    if (kv_stride == 0ULL || kv_stride * (uint64_t)max_b > 0xFFFFFFFFULL) return false;
    if (!init_buf(&pq_rot, (uint64_t)max_b * q_dim * 4ULL) ||
        !init_buf(&b_logits, (uint64_t)max_b * (uint64_t)cfg.vocab_size * 4ULL) ||
        !init_buf(&b_out_tok, (uint64_t)max_b * (uint64_t)target_gen * 4ULL)) {
        release_batch_buffers();
        return false;
    }
    b_rb_tok = sil_d3d12_pc_create_buf(info.dev, b_out_tok.bytes, D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!b_rb_tok) {
        release_batch_buffers();
        return false;
    }
    if (cfg.arch_flags & SIL_FLAG_MOE) {
        uint64_t K = (uint64_t)(moe.top_k > 0 ? moe.top_k : 1);
        uint64_t d_ex = (uint64_t)(moe.d_ff_expert > 0 ? moe.d_ff_expert : 1);
        if (!init_buf(&b_moe_route_buf, (uint64_t)max_b * 32ULL) ||
            !init_buf(&b_moe_hb, (uint64_t)max_b * K * d_ex * 4ULL) ||
            !init_buf(&b_moe_hb2, (uint64_t)max_b * K * d_ex * 4ULL) ||
            !init_buf(&b_moe_out, (uint64_t)max_b * K * d * 4ULL) ||
            !init_buf(&b_sh_out, (uint64_t)max_b * d * 4ULL)) {
            release_batch_buffers();
            return false;
        }
    }
    b_k_caches = new GpuBufPc[cfg.n_layers];
    b_v_caches = new GpuBufPc[cfg.n_layers];
    for (int32_t l = 0; l < cfg.n_layers; l++) {
        if (!init_buf(&b_k_caches[l], kv_stride * (uint64_t)max_b) ||
            !init_buf(&b_v_caches[l], kv_stride * (uint64_t)max_b)) {
            release_batch_buffers();
            return false;
        }
    }
    batch_max_b = max_b;
    batch_max_gen = target_gen;
    return true;
}

void SilD3d12PcState::record_forward_step_batch(const int32_t* first_tokens, uint32_t B, int32_t pos,
                               int read_tok_from_gpu, uint32_t step_idx,
                               float temp, float min_p, uint32_t rng_seed) {
    uint32_t d = (uint32_t)cfg.d_model;
    uint32_t q_dim = (uint32_t)(cfg.n_heads * cfg.head_dim);
    uint32_t kv_dim = (uint32_t)(cfg.n_kv_heads * cfg.head_dim);
    uint32_t qkv_dim = q_dim + 2u * kv_dim;
    uint32_t d_ff = (uint32_t)cfg.d_ff;
    uint32_t kv_t = (uint32_t)kv_type;
    uint32_t kv_stride = (uint32_t)k_caches[0].bytes;
    bool use_ar = (cfg.arch_flags & SIL_FLAG_ATTNRES) != 0;
    uint32_t ar_n_comp = 1u, ar_has_p = 0u;
    int32_t ar_s_blk = sil_attnres_block_size(cfg.n_layers);
    uint32_t is_silu = (cfg.arch_flags & SIL_FLAG_SILU) ? 1u : 0u;
    uint32_t pva[16] = { B * d };

    cl->SetComputeRootSignature(rs);

    /* 1. Batched Embedding */
    cl->SetPipelineState(pso_embed_batch);
    uint32_t prev_slot_base = read_tok_from_gpu ? ((step_idx - 1u) * B) : 0u;
    uint32_t pe[16] = { d, B, (uint32_t)cfg.vocab_size, (uint32_t)read_tok_from_gpu, prev_slot_base, 0u };
    if (!read_tok_from_gpu && first_tokens) {
        for (uint32_t bi = 0u; bi < B && bi < 8u; bi++) {
            int32_t tok = first_tokens[bi];
            if (tok < 0 || tok >= cfg.vocab_size) tok = 0;
            pe[6u + bi] = (uint32_t)tok;
        }
    }
    set_consts(pe);
    set_srv(0, token_emb.va);
    set_srv(1, b_out_tok.va);
    set_uav(0, px.va);
    cl->Dispatch(B, 1, 1);
    sil_d3d12_pc_uav_barrier(cl);

    if (use_ar) dispatch_attnres(nullptr, 0u, 0u, 0u, 1u, &par_pool, B, &px, &par_p);

    for (int32_t l = 0; l < cfg.n_layers; l++) {
        const GpuLayerPc* L = &layers[l];
        if (use_ar) dispatch_attnres(&L->ar_att, ar_n_comp, ar_has_p, 0u, 0u, &px, B, &par_pool, &par_p);
        dispatch_rmsnorm(&px, &L->rms_att, &pxb, d, B);
        dispatch_gemm(&L->wqkv, &pxb, &pqkv, B, qkv_dim, d);

        /* 2. Batched RoPE + QKNorm + VRes + KV Store (FP32/FP16/INT8) */
        cl->SetPipelineState(pso_rope_kv_batch);
        uint32_t pr[16] = {
            (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads, (uint32_t)cfg.head_dim,
            (uint32_t)pos, B, cfg.arch_flags, (uint32_t)l, kv_t, as_u32(cfg.rms_eps),
            kv_scale_off_bytes, q_dim, q_dim + kv_dim, kv_stride, qkv_dim
        };
        set_consts(pr);
        set_srv(0, pqkv.va);
        set_srv(3, rope_cos.va);
        set_srv(4, rope_sin.va);
        set_uav(0, pq_rot.va);
        set_uav(1, b_k_caches[l].va);
        set_uav(2, b_v_caches[l].va);
        set_uav(3, pv0.va);
        cl->Dispatch((uint32_t)(cfg.n_heads + cfg.n_kv_heads), B, 1);
        sil_d3d12_pc_uav_barrier(cl);

        /* 3. Batched Online FlashDecoding GQA Attention */
        cl->SetPipelineState(pso_gqa_attn_batch);
        uint32_t pa[16] = {
            (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads, (uint32_t)cfg.head_dim,
            (uint32_t)pos, kv_t, kv_scale_off_bytes, kv_stride, B
        };
        set_consts(pa);
        set_srv(0, pq_rot.va);
        set_srv(1, b_k_caches[l].va);
        set_srv(2, b_v_caches[l].va);
        set_uav(0, pxb2.va);
        cl->Dispatch((uint32_t)cfg.n_heads, B, 1);
        sil_d3d12_pc_uav_barrier(cl);

        if (cfg.use_subln) dispatch_rmsnorm(&pxb2, &L->rms_sub_att, &pxb2, q_dim, B);
        dispatch_gemm(&L->wo, &pxb2, &pxb, B, d, q_dim);
        if (use_ar) {
            if (!ar_has_p) {
                cl->CopyBufferRegion(par_p.res, 0, pxb.res, 0, (uint64_t)B * d * 4ULL);
            } else {
                cl->SetPipelineState(pso_vec_add);
                set_consts(pva);
                set_srv(0, pxb.va);
                set_uav(0, par_p.va);
                cl->Dispatch((B * d + 255u) / 256u, 1, 1);
            }
            sil_d3d12_pc_uav_barrier(cl);
            ar_has_p = 1u;
            dispatch_attnres(&L->ar_ffn, ar_n_comp, ar_has_p, 0u, 0u, &px, B, &par_pool, &par_p);
        } else {
            cl->SetPipelineState(pso_vec_add);
            set_consts(pva);
            set_srv(0, pxb.va);
            set_uav(0, px.va);
            cl->Dispatch((B * d + 255u) / 256u, 1, 1);
            sil_d3d12_pc_uav_barrier(cl);
        }

        /* 4. Batched FFN (Dense or Expert-Coalesced MoE) */
        dispatch_rmsnorm(&px, &L->rms_ffn, &pxb, d, B);
        GpuBufPc* ffn_dst = use_ar ? &par_p : &px;
        if (!L->is_moe) {
            dispatch_gemm(&L->w1, &pxb, &phb, B, d_ff, d);
            dispatch_gemm(&L->w3, &pxb, &phb2, B, d_ff, d);
            cl->SetPipelineState(pso_ffn_act);
            uint32_t pf[16] = { d_ff, is_silu, B };
            set_consts(pf);
            set_srv(0, phb.va);
            set_srv(1, phb2.va);
            set_uav(0, phb.va);
            cl->Dispatch((B * d_ff + 255u) / 256u, 1, 1);
            sil_d3d12_pc_uav_barrier(cl);
            if (cfg.use_subln) dispatch_rmsnorm(&phb, &L->rms_sub_ffn, &phb, d_ff, B);
            dispatch_gemm(&L->w2, &phb, &pxb, B, d, d_ff);
            cl->SetPipelineState(pso_vec_add);
            set_consts(pva);
            set_srv(0, pxb.va);
            set_uav(0, ffn_dst->va);
            cl->Dispatch((B * d + 255u) / 256u, 1, 1);
            sil_d3d12_pc_uav_barrier(cl);
        } else {
            if (moe.d_ff_shared > 0) {
                uint32_t d_sh = (uint32_t)moe.d_ff_shared;
                dispatch_gemm(&L->w1, &pxb, &phb, B, d_sh, d);
                dispatch_gemm(&L->w3, &pxb, &phb2, B, d_sh, d);
                cl->SetPipelineState(pso_ffn_act);
                uint32_t pf[16] = { d_sh, is_silu, B };
                set_consts(pf);
                set_srv(0, phb.va);
                set_srv(1, phb2.va);
                set_uav(0, phb.va);
                cl->Dispatch((B * d_sh + 255u) / 256u, 1, 1);
                sil_d3d12_pc_uav_barrier(cl);
                dispatch_gemm(&L->w2, &phb, &b_sh_out, B, d, d_sh);
                cl->SetPipelineState(pso_vec_add);
                set_consts(pva);
                set_srv(0, b_sh_out.va);
                set_uav(0, ffn_dst->va);
                cl->Dispatch((B * d + 255u) / 256u, 1, 1);
                sil_d3d12_pc_uav_barrier(cl);
            }

            uint32_t K = (uint32_t)moe.top_k;
            uint32_t ne = (uint32_t)moe.n_experts;
            uint32_t d_ex = (uint32_t)moe.d_ff_expert;

            cl->SetPipelineState(pso_moe_route_batch);
            uint32_t pm[16] = { d, ne, K, B };
            set_consts(pm);
            set_srv(0, pxb.va);
            set_srv(1, L->router_w.va);
            set_srv(2, L->router_bias.va);
            set_uav(0, b_moe_route_buf.va);
            cl->Dispatch(B, 1, 1);
            sil_d3d12_pc_uav_barrier(cl);

            dispatch_moe_gemm_batch(&L->exp_w1, &pxb, &b_moe_hb, B, K, ne, d_ex, d,
                                    L->exp13_q_stride, L->exp13_s_stride, 0u, 0u, &b_moe_route_buf);
            dispatch_moe_gemm_batch(&L->exp_w3, &pxb, &b_moe_hb2, B, K, ne, d_ex, d,
                                    L->exp13_q_stride, L->exp13_s_stride, 0u, 0u, &b_moe_route_buf);
            cl->SetPipelineState(pso_ffn_act);
            uint32_t pfm[16] = { d_ex, is_silu, B * K };
            set_consts(pfm);
            set_srv(0, b_moe_hb.va);
            set_srv(1, b_moe_hb2.va);
            set_uav(0, b_moe_hb.va);
            cl->Dispatch((B * K * d_ex + 255u) / 256u, 1, 1);
            sil_d3d12_pc_uav_barrier(cl);
            dispatch_moe_gemm_batch(&L->exp_w2, &b_moe_hb, &b_moe_out, B, K, ne, d, d_ex,
                                    L->exp2_q_stride, L->exp2_s_stride, 1u, 1u, &b_moe_route_buf);
            cl->SetPipelineState(pso_moe_accum_batch);
            uint32_t pac[16] = { d, B, K };
            set_consts(pac);
            set_srv(0, b_moe_out.va);
            set_uav(0, ffn_dst->va);
            cl->Dispatch((B * d + 255u) / 256u, 1, 1);
            sil_d3d12_pc_uav_barrier(cl);
        }

        if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == cfg.n_layers - 1))) {
            dispatch_attnres(nullptr, 0u, 0u, ar_n_comp * B * d, 2u, &par_pool, B, &par_pool, &par_p);
            ar_n_comp++;
            ar_has_p = 0u;
        }
    }

    if (use_ar) dispatch_attnres(&ar_final, ar_n_comp, 0u, 0u, 0u, &px, B, &par_pool, &par_p);
    dispatch_rmsnorm(&px, &rms_final, &pxb, d, B);
    dispatch_gemm(&lm_head, &pxb, &b_logits, B, (uint32_t)cfg.vocab_size, d);

    if (cfg.arch_flags & SIL_FLAG_SOFTCAP) {
        cl->SetPipelineState(pso_softcap);
        uint32_t ps[16] = { (uint32_t)cfg.vocab_size, B };
        set_consts(ps);
        set_uav(0, b_logits.va);
        cl->Dispatch(((uint32_t)cfg.vocab_size * B + 255u) / 256u, 1, 1);
        sil_d3d12_pc_uav_barrier(cl);
    }

    cl->SetPipelineState(pso_argmax_batch);
    uint32_t pam[16] = {
        (uint32_t)cfg.vocab_size,
        step_idx * B,
        (temp > 0.0f) ? as_u32(temp) : 0u,
        (min_p > 0.0f) ? as_u32(min_p) : 0u,
        rng_seed,
        B
    };
    set_consts(pam);
    set_srv(0, b_logits.va);
    set_uav(0, b_out_tok.va);
    cl->Dispatch(B, 1, 1);
    sil_d3d12_pc_uav_barrier(cl);
}


void SilD3d12PcState::record_forward_step(int32_t token, int32_t pos, int read_tok_from_gpu, uint32_t out_slot, int skip_lm,
                         float temp, float min_p, uint32_t rng_seed) {
    uint32_t d = (uint32_t)cfg.d_model;
    uint32_t q_dim = (uint32_t)(cfg.n_heads * cfg.head_dim);
    uint32_t d_ff = (uint32_t)cfg.d_ff;
    uint32_t kv_t = (uint32_t)kv_type;
    bool use_ar = (cfg.arch_flags & SIL_FLAG_ATTNRES) != 0;
    uint32_t ar_n_comp = 1u, ar_has_p = 0u;
    int32_t ar_s_blk = sil_attnres_block_size(cfg.n_layers);

    cl->SetComputeRootSignature(rs);

    /* 1. Embed */
    cl->SetPipelineState(pso_embed);
    uint32_t tok_arg = read_tok_from_gpu ? (out_slot - 1u) : (uint32_t)token;
    uint32_t pe[16] = { d, tok_arg, (uint32_t)cfg.vocab_size, (uint32_t)read_tok_from_gpu };
    set_consts(pe);
    set_srv(0, token_emb.va);
    set_srv(1, out_tok.va);
    set_uav(0, x.va);
    cl->Dispatch(1, 1, 1);
    sil_d3d12_pc_uav_barrier(cl);

    if (use_ar) dispatch_attnres(nullptr, 0u, 0u, 0u, 1u, &ar_pool);

    for (int32_t l = 0; l < cfg.n_layers; l++) {
        const GpuLayerPc* L = &layers[l];
        uint32_t kv_dim = (uint32_t)(cfg.n_kv_heads * cfg.head_dim);
        if (use_ar) dispatch_attnres(&L->ar_att, ar_n_comp, ar_has_p, 0u, 0u, &x);
        dispatch_rmsnorm(&x, &L->rms_att, &xb, d, 1);
        dispatch_gemv(&L->wqkv, &xb, &qkv, 0, 0);

        /* RoPE + QKNorm + VRes + KV Store (reading Q, K, V from contiguous qkv buffer) */
        cl->SetPipelineState(pso_rope_kv);
        uint32_t pr[16] = {
            (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads, (uint32_t)cfg.head_dim,
            (uint32_t)pos, (uint32_t)cfg.max_seq_len, cfg.arch_flags,
            (uint32_t)l, kv_t, as_u32(cfg.rms_eps), kv_scale_off_bytes,
            q_dim, q_dim + kv_dim
        };
        set_consts(pr);
        set_srv(0, qkv.va);
        set_srv(1, qkv.va);
        set_srv(2, qkv.va);
        set_srv(3, rope_cos.va);
        set_srv(4, rope_sin.va);
        set_uav(0, q_rot.va);
        set_uav(1, (kv_t == 0u) ? k_caches[l].va : k_tmp.va);
        set_uav(2, (kv_t == 0u) ? v_caches[l].va : v_tmp.va);
        set_uav(3, v0_cur.va);
        cl->Dispatch((uint32_t)(cfg.n_heads + cfg.n_kv_heads), 1, 1);
        sil_d3d12_pc_uav_barrier(cl);

        if (kv_t != 0u) {
            cl->SetPipelineState(pso_kv_pack);
            uint32_t pk_c[16] = {
                (uint32_t)cfg.n_kv_heads, (uint32_t)cfg.head_dim,
                (uint32_t)pos, kv_t, kv_scale_off_bytes
            };
            set_consts(pk_c);
            set_srv(0, k_tmp.va);
            set_srv(1, v_tmp.va);
            set_uav(0, k_caches[l].va);
            set_uav(1, v_caches[l].va);
            cl->Dispatch((uint32_t)cfg.n_kv_heads, 1, 1);
            sil_d3d12_pc_uav_barrier(cl);
        }

        /* Online FlashDecoding GQA Attention (optional SIEVE sparse-KV gather) */
        if (pso_gqa_attn_sieve && sieve_active_pos.res && sieve_n_active > 0 && sieve_n_active < pos + 1) {
            cl->SetPipelineState(pso_gqa_attn_sieve);
            uint32_t pa[16] = {
                (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads, (uint32_t)cfg.head_dim,
                (uint32_t)sieve_n_active, kv_t, sieve_active_stride,
                as_u32(1.0f / sqrtf((float)cfg.head_dim)), kv_scale_off_bytes
            };
            set_consts(pa);
            set_srv(0, q_rot.va);
            set_srv(1, k_caches[l].va);
            set_srv(2, v_caches[l].va);
            set_srv(3, sieve_active_pos.va);
            set_uav(0, xb2.va);
        } else {
            cl->SetPipelineState(pso_gqa_attn);
            uint32_t pa[16] = {
                (uint32_t)cfg.n_heads, (uint32_t)cfg.n_kv_heads, (uint32_t)cfg.head_dim,
                (uint32_t)pos, kv_t, kv_scale_off_bytes
            };
            set_consts(pa);
            set_srv(0, q_rot.va);
            set_srv(1, k_caches[l].va);
            set_srv(2, v_caches[l].va);
            set_uav(0, xb2.va);
        }
        cl->Dispatch((uint32_t)cfg.n_heads, 1, 1);
        sil_d3d12_pc_uav_barrier(cl);

        if (cfg.use_subln) dispatch_rmsnorm(&xb2, &L->rms_sub_att, &xb2, q_dim, 1);
        if (use_ar) {
            dispatch_gemv(&L->wo, &xb2, &ar_p, 0, ar_has_p);
            ar_has_p = 1u;
            dispatch_attnres(&L->ar_ffn, ar_n_comp, ar_has_p, 0u, 0u, &x);
        } else {
            dispatch_gemv(&L->wo, &xb2, &x, 0, 1);
        }

        /* Fused FFN GLU (dense or Fine-Grained Sparse MoE) */
        dispatch_rmsnorm(&x, &L->rms_ffn, &xb, d, 1);
        uint32_t is_silu = (cfg.arch_flags & SIL_FLAG_SILU) ? 1u : 0u;
        GpuBufPc* ffn_dst = use_ar ? &ar_p : &x;
        if (!L->is_moe) {
            dispatch_gemv_glu(&L->w1, &L->w3, &xb, &hb, &hb2, is_silu);
            if (cfg.use_subln) dispatch_rmsnorm(&hb, &L->rms_sub_ffn, &hb, d_ff, 1);
            dispatch_gemv(&L->w2, &hb, ffn_dst, 0, 1);
        } else {
            if (moe.d_ff_shared > 0) {
                dispatch_gemv_glu(&L->w1, &L->w3, &xb, &hb, &hb2, is_silu);
                dispatch_gemv(&L->w2, &hb, ffn_dst, 0, 1);
            }
            cl->SetPipelineState(pso_moe_route);
            uint32_t pm[16] = { d, (uint32_t)moe.n_experts, (uint32_t)moe.top_k };
            set_consts(pm);
            set_srv(0, xb.va);
            set_srv(1, L->router_w.va);
            set_srv(2, L->router_bias.va);
            set_uav(0, moe_route_buf.va);
            cl->Dispatch(1, 1, 1);
            sil_d3d12_pc_uav_barrier(cl);

            for (int32_t j = 0; j < moe.top_k; j++) {
                uint32_t slot = (uint32_t)(j + 1);
                dispatch_gemv_glu_ex(&L->exp_w1, &L->exp_w3, &xb, &hb, &hb2, is_silu,
                                     slot, L->exp13_q_stride, L->exp13_s_stride, &moe_route_buf);
                dispatch_gemv_ex(&L->exp_w2, &hb, ffn_dst, 0, 1,
                                 slot, L->exp2_q_stride, L->exp2_s_stride, 1u, &moe_route_buf);
            }
        }
        if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == cfg.n_layers - 1))) {
            dispatch_attnres(nullptr, 0u, 0u, ar_n_comp * d, 2u, &ar_pool);
            ar_n_comp++;
            ar_has_p = 0u;
        }
    }

    if (skip_lm == 1) return;

    if (use_ar) dispatch_attnres(&ar_final, ar_n_comp, 0u, 0u, 0u, &x);
    dispatch_rmsnorm(&x, &rms_final, &xb, d, 1);
    dispatch_gemv(&lm_head, &xb, &logits, 0, 0);

    if (cfg.arch_flags & SIL_FLAG_SOFTCAP) {
        cl->SetPipelineState(pso_softcap);
        uint32_t ps[16] = { (uint32_t)cfg.vocab_size };
        set_consts(ps);
        set_uav(0, logits.va);
        cl->Dispatch(((uint32_t)cfg.vocab_size + 255u) / 256u, 1, 1);
        sil_d3d12_pc_uav_barrier(cl);
    }

    if (skip_lm == 0) {
        cl->SetPipelineState(pso_argmax);
        uint32_t pam[16] = {
            (uint32_t)cfg.vocab_size, out_slot,
            (temp > 0.0f) ? as_u32(temp) : 0u,
            (min_p > 0.0f) ? as_u32(min_p) : 0u,
            rng_seed
        };
        set_consts(pam);
        set_srv(0, logits.va);
        set_uav(0, out_tok.va);
        cl->Dispatch(1, 1, 1);
        sil_d3d12_pc_uav_barrier(cl);
    }
}

