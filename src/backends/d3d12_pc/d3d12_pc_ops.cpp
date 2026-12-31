#include "backends/d3d12_pc/d3d12_pc_internal.h"

bool SilD3d12PcState::init_buf(GpuBufPc* b, uint64_t bytes) {
    b->bytes = (bytes < 256) ? 256 : ((bytes + 255ULL) & ~255ULL);
    b->res = sil_d3d12_pc_create_buf(info.dev, b->bytes, D3D12_HEAP_TYPE_DEFAULT,
                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                     D3D12_RESOURCE_STATE_COMMON);
    if (!b->res) return false;
    b->va = b->res->GetGPUVirtualAddress();
    return true;
}

bool SilD3d12PcState::upload_bytes(GpuBufPc* dst, const void* src, uint64_t bytes) {
    if (!init_buf(dst, bytes)) return false;
    if (!src || bytes == 0) return true;
    const uint64_t CHUNK = 64ULL * 1024ULL * 1024ULL;
    uint64_t need = (bytes < CHUNK) ? bytes : CHUNK;
    if (need > up_cap) {
        if (up_stage) { up_stage->Unmap(0, nullptr); up_stage->Release(); up_stage = nullptr; up_ptr = nullptr; }
        up_cap = (need + 255ULL) & ~255ULL;
        up_stage = sil_d3d12_pc_create_buf(info.dev, up_cap, D3D12_HEAP_TYPE_UPLOAD,
                                           D3D12_RESOURCE_FLAG_NONE,
                                           D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!up_stage) return false;
        D3D12_RANGE rr = {0, 0};
        if (FAILED(up_stage->Map(0, &rr, &up_ptr))) return false;
    }
    const uint8_t* sp = (const uint8_t*)src;
    uint64_t off = 0;
    while (off < bytes) {
        uint64_t n = bytes - off;
        if (n > up_cap) n = up_cap;
        memcpy(up_ptr, sp + off, (size_t)n);
        alloc->Reset();
        cl->Reset(alloc, nullptr);
        cl->CopyBufferRegion(dst->res, off, up_stage, 0, n);
        cl->Close();
        ID3D12CommandList* lists[1] = { cl };
        queue->ExecuteCommandLists(1, lists);
        fence.wait(queue);
        off += n;
    }
    return true;
}

bool SilD3d12PcState::upload_mat(GpuMatPc* dst, const SilMatrix* m) {
    dst->rows = m->rows;
    dst->cols = m->cols;
    dst->padded_cols = m->padded_cols;
    dst->quant_type = m->quant_type;
    if (m->quant_type == SIL_QUANT_FP32) {
        return upload_bytes(&dst->w_or_q, m->f32, (uint64_t)m->rows * (uint64_t)m->cols * 4ULL);
    }
    if (m->quant_type == SIL_QUANT_FP16) {
        return upload_bytes(&dst->w_or_q, m->f16, (uint64_t)m->rows * (uint64_t)m->cols * 2ULL);
    }
    if (!upload_bytes(&dst->w_or_q, m->qs, (uint64_t)m->q_bytes)) return false;
    return upload_bytes(&dst->scales, m->scales, (uint64_t)m->s_count * sizeof(uint16_t));
}

bool SilD3d12PcState::upload_mat_array(GpuMatPc* dst, uint32_t* out_q_stride, uint32_t* out_s_stride,
                      const SilMatrix* arr, int32_t n_exp) {
    const SilMatrix* m0 = &arr[0];
    dst->rows = m0->rows;
    dst->cols = m0->cols;
    dst->padded_cols = m0->padded_cols;
    dst->quant_type = m0->quant_type;
    if (m0->quant_type == SIL_QUANT_FP32) {
        uint64_t qs = (uint64_t)m0->rows * (uint64_t)m0->cols * 4ULL;
        *out_q_stride = (uint32_t)qs;
        *out_s_stride = 0u;
        uint8_t* tmp = (uint8_t*)malloc((size_t)(qs * (uint64_t)n_exp));
        if (!tmp) return false;
        for (int32_t e = 0; e < n_exp; e++) memcpy(tmp + (size_t)e * (size_t)qs, arr[e].f32, (size_t)qs);
        bool ok = upload_bytes(&dst->w_or_q, tmp, qs * (uint64_t)n_exp);
        free(tmp);
        return ok;
    }
    uint64_t row_qb = (m0->quant_type == SIL_QUANT_Q4_0)
        ? (uint64_t)(m0->padded_cols / 2)
        : (uint64_t)(m0->padded_cols / 5);
    uint64_t qs = (uint64_t)m0->rows * row_qb;
    uint64_t row_sc = (m0->quant_type == SIL_QUANT_Q4_0)
        ? (uint64_t)(m0->padded_cols / 32)
        : 1ULL;
    uint64_t ss = (uint64_t)m0->rows * row_sc;
    *out_q_stride = (uint32_t)qs;
    *out_s_stride = (uint32_t)ss;

    uint8_t* qtmp = (uint8_t*)malloc((size_t)(qs * (uint64_t)n_exp));
    if (!qtmp) return false;
    for (int32_t e = 0; e < n_exp; e++) memcpy(qtmp + (size_t)e * (size_t)qs, arr[e].qs, (size_t)qs);
    bool ok = upload_bytes(&dst->w_or_q, qtmp, qs * (uint64_t)n_exp);
    free(qtmp);
    if (!ok) return false;

    uint64_t sbytes = ss * sizeof(uint16_t);
    uint8_t* stmp = (uint8_t*)malloc((size_t)(sbytes * (uint64_t)n_exp));
    if (!stmp) return false;
    for (int32_t e = 0; e < n_exp; e++) memcpy(stmp + (size_t)e * (size_t)sbytes, arr[e].scales, (size_t)sbytes);
    ok = upload_bytes(&dst->scales, stmp, sbytes * (uint64_t)n_exp);
    free(stmp);
    return ok;
}

bool SilD3d12PcState::upload_mat_concat3(GpuMatPc* dst, const SilMatrix* a, const SilMatrix* b, const SilMatrix* c) {
    dst->rows = a->rows + b->rows + c->rows;
    dst->cols = a->cols;
    dst->padded_cols = a->padded_cols;
    dst->quant_type = a->quant_type;
    if (a->quant_type == SIL_QUANT_FP32) {
        uint64_t ba = (uint64_t)a->rows * (uint64_t)a->cols * 4ULL;
        uint64_t bb = (uint64_t)b->rows * (uint64_t)b->cols * 4ULL;
        uint64_t bc = (uint64_t)c->rows * (uint64_t)c->cols * 4ULL;
        uint8_t* tmp = (uint8_t*)malloc((size_t)(ba + bb + bc));
        if (!tmp) return false;
        memcpy(tmp, a->f32, (size_t)ba);
        memcpy(tmp + ba, b->f32, (size_t)bb);
        memcpy(tmp + ba + bb, c->f32, (size_t)bc);
        bool ok = upload_bytes(&dst->w_or_q, tmp, ba + bb + bc);
        free(tmp);
        return ok;
    }
    uint64_t row_qb = (a->quant_type == SIL_QUANT_Q4_0)
        ? (uint64_t)(a->padded_cols / 2)
        : (uint64_t)(a->padded_cols / 5);
    uint64_t qa = (uint64_t)a->rows * row_qb;
    uint64_t qb = (uint64_t)b->rows * row_qb;
    uint64_t qc = (uint64_t)c->rows * row_qb;
    uint8_t* qtmp = (uint8_t*)malloc((size_t)(qa + qb + qc));
    if (!qtmp) return false;
    memcpy(qtmp, a->qs, (size_t)qa);
    memcpy(qtmp + qa, b->qs, (size_t)qb);
    memcpy(qtmp + qa + qb, c->qs, (size_t)qc);
    bool ok = upload_bytes(&dst->w_or_q, qtmp, qa + qb + qc);
    free(qtmp);
    if (!ok) return false;

    uint64_t row_sc = (a->quant_type == SIL_QUANT_Q4_0)
        ? (uint64_t)(a->padded_cols / 32)
        : 1ULL;
    uint64_t sa = (uint64_t)a->rows * row_sc * sizeof(uint16_t);
    uint64_t sb = (uint64_t)b->rows * row_sc * sizeof(uint16_t);
    uint64_t sc = (uint64_t)c->rows * row_sc * sizeof(uint16_t);
    uint8_t* stmp = (uint8_t*)malloc((size_t)(sa + sb + sc));
    if (!stmp) return false;
    memcpy(stmp, a->scales, (size_t)sa);
    memcpy(stmp + sa, b->scales, (size_t)sb);
    memcpy(stmp + sa + sb, c->scales, (size_t)sc);
    ok = upload_bytes(&dst->scales, stmp, sa + sb + sc);
    free(stmp);
    return ok;
}

void SilD3d12PcState::set_consts(const uint32_t c[16]) {
    cl->SetComputeRoot32BitConstants(0, 16, c, 0);
}
void SilD3d12PcState::set_srv(uint32_t slot, D3D12_GPU_VIRTUAL_ADDRESS va) {
    cl->SetComputeRootShaderResourceView(1u + slot, va);
}
void SilD3d12PcState::set_uav(uint32_t slot, D3D12_GPU_VIRTUAL_ADDRESS va) {
    cl->SetComputeRootUnorderedAccessView(9u + slot, va);
}

void SilD3d12PcState::dispatch_rmsnorm(const GpuBufPc* in_x, const GpuBufPc* w, GpuBufPc* out,
                      uint32_t n, uint32_t B) {
    cl->SetPipelineState(pso_rmsnorm);
    uint32_t pc[16] = { n, as_u32(cfg.rms_eps), B, 0u };
    set_consts(pc);
    set_srv(0, in_x->va);
    set_srv(1, w->va);
    set_uav(0, out->va);
    cl->Dispatch(B, 1, 1);
    sil_d3d12_pc_uav_barrier(cl);
}

void SilD3d12PcState::dispatch_gemv_ex(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
                      uint32_t out_off, uint32_t accum,
                      uint32_t route_slot, uint32_t q_stride, uint32_t s_stride,
                      uint32_t apply_route_w, const GpuBufPc* route_buf) {
    uint32_t pc[16] = {
        (uint32_t)w->rows, (uint32_t)w->cols, (uint32_t)w->padded_cols, out_off, accum,
        route_slot, q_stride, s_stride, apply_route_w
    };
    set_consts(pc);
    if (w->quant_type == SIL_QUANT_FP32) {
        cl->SetPipelineState(pso_gemv_fp32);
        set_srv(0, w->w_or_q.va);
        set_srv(1, in_x->va);
    } else if (w->quant_type == SIL_QUANT_FP16) {
        cl->SetPipelineState(pso_gemv_fp16);
        set_srv(0, w->w_or_q.va);
        set_srv(1, in_x->va);
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        cl->SetPipelineState(pso_gemv_q4);
        set_srv(0, w->w_or_q.va);
        set_srv(1, w->scales.va);
        set_srv(2, in_x->va);
    } else {
        cl->SetPipelineState(pso_gemv_t158);
        set_srv(0, w->w_or_q.va);
        set_srv(1, w->scales.va);
        set_srv(2, in_x->va);
    }
    set_srv(5, route_buf ? route_buf->va : in_x->va);
    set_uav(0, out_y->va);
    uint32_t wg;
    if (w->quant_type == SIL_QUANT_T158) {
        wg = ((uint32_t)w->rows + 15u) >> 4;
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        wg = info.is_wave32 ? (((uint32_t)w->rows + 3u) >> 2) : (((uint32_t)w->rows + 15u) >> 4);
    } else {
        wg = info.is_wave32 ? (((uint32_t)w->rows + 3u) >> 2) : (uint32_t)w->rows;
    }
    cl->Dispatch(wg, 1, 1);
    sil_d3d12_pc_uav_barrier(cl);
}

void SilD3d12PcState::dispatch_gemv(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
                   uint32_t out_off, uint32_t accum) {
    dispatch_gemv_ex(w, in_x, out_y, out_off, accum, 0u, 0u, 0u, 0u, nullptr);
}

void SilD3d12PcState::dispatch_gemv_glu_ex(const GpuMatPc* w1, const GpuMatPc* w3, const GpuBufPc* in_x,
                          GpuBufPc* out_hb, GpuBufPc* tmp_hb2, uint32_t is_silu,
                          uint32_t route_slot, uint32_t q_stride, uint32_t s_stride,
                          const GpuBufPc* route_buf) {
    if ((w1->quant_type == SIL_QUANT_T158 || w1->quant_type == SIL_QUANT_Q4_0) &&
        w1->quant_type == w3->quant_type && w1->rows == w3->rows && w1->padded_cols == w3->padded_cols) {
        uint32_t pc[16] = {
            (uint32_t)w1->rows, (uint32_t)w1->cols, (uint32_t)w1->padded_cols, is_silu,
            route_slot, q_stride, s_stride
        };
        set_consts(pc);
        cl->SetPipelineState((w1->quant_type == SIL_QUANT_T158) ? pso_gemv_glu_t158 : pso_gemv_glu_q4);
        set_srv(0, w1->w_or_q.va);
        set_srv(1, w1->scales.va);
        set_srv(2, in_x->va);
        set_srv(3, w3->w_or_q.va);
        set_srv(4, w3->scales.va);
        set_srv(5, route_buf ? route_buf->va : in_x->va);
        set_uav(0, out_hb->va);
        uint32_t wg = (w1->quant_type == SIL_QUANT_T158 || !info.is_wave32)
            ? (((uint32_t)w1->rows + 15u) >> 4)
            : (((uint32_t)w1->rows + 3u) >> 2);
        cl->Dispatch(wg, 1, 1);
        sil_d3d12_pc_uav_barrier(cl);
        return;
    }
    dispatch_gemv_ex(w1, in_x, out_hb, 0, 0, route_slot, q_stride, s_stride, 0u, route_buf);
    dispatch_gemv_ex(w3, in_x, tmp_hb2, 0, 0, route_slot, q_stride, s_stride, 0u, route_buf);
    cl->SetPipelineState(pso_ffn_act);
    uint32_t pf[16] = { (uint32_t)w1->rows, is_silu, 1u };
    set_consts(pf);
    set_srv(0, out_hb->va);
    set_srv(1, tmp_hb2->va);
    set_uav(0, out_hb->va);
    cl->Dispatch(((uint32_t)w1->rows + 255u) / 256u, 1, 1);
    sil_d3d12_pc_uav_barrier(cl);
}

void SilD3d12PcState::dispatch_gemv_glu(const GpuMatPc* w1, const GpuMatPc* w3, const GpuBufPc* in_x,
                       GpuBufPc* out_hb, GpuBufPc* tmp_hb2, uint32_t is_silu) {
    dispatch_gemv_glu_ex(w1, w3, in_x, out_hb, tmp_hb2, is_silu, 0u, 0u, 0u, nullptr);
}

void SilD3d12PcState::dispatch_gemm(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
                   uint32_t B, uint32_t out_stride, uint32_t in_stride) {
    uint32_t pc[16] = { (uint32_t)w->rows, (uint32_t)w->cols, (uint32_t)w->padded_cols, B, out_stride, in_stride };
    set_consts(pc);
    if (w->quant_type == SIL_QUANT_FP32) {
        cl->SetPipelineState(pso_gemm_fp32);
        set_srv(0, w->w_or_q.va);
        set_srv(1, in_x->va);
    } else if (w->quant_type == SIL_QUANT_FP16) {
        cl->SetPipelineState(pso_gemm_fp16);
        set_srv(0, w->w_or_q.va);
        set_srv(1, in_x->va);
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        cl->SetPipelineState(pso_gemm_q4);
        set_srv(0, w->w_or_q.va);
        set_srv(1, w->scales.va);
        set_srv(2, in_x->va);
    } else {
        cl->SetPipelineState(pso_gemm_t158);
        set_srv(0, w->w_or_q.va);
        set_srv(1, w->scales.va);
        set_srv(2, in_x->va);
    }
    set_uav(0, out_y->va);
    cl->Dispatch((uint32_t)w->rows, 1, 1);
    sil_d3d12_pc_uav_barrier(cl);
}

void SilD3d12PcState::dispatch_moe_gemm_batch(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
                             uint32_t B, uint32_t K, uint32_t n_exp,
                             uint32_t out_str, uint32_t in_str,
                             uint32_t q_stride, uint32_t s_stride,
                             uint32_t in_from_slot, uint32_t apply_rw,
                             const GpuBufPc* route_buf) {
    uint32_t pc[16] = {
        (uint32_t)w->rows, (uint32_t)w->cols, (uint32_t)w->padded_cols, B, K,
        out_str, in_str, q_stride, s_stride, in_from_slot, apply_rw
    };
    set_consts(pc);
    if (w->quant_type == SIL_QUANT_FP32) {
        cl->SetPipelineState(pso_gemm_fp32_moe);
        set_srv(0, w->w_or_q.va);
        set_srv(1, in_x->va);
        set_srv(2, in_x->va);
    } else {
        cl->SetPipelineState(pso_gemm_t158_moe);
        set_srv(0, w->w_or_q.va);
        set_srv(1, w->scales.va);
        set_srv(2, in_x->va);
    }
    set_srv(5, route_buf->va);
    set_uav(0, out_y->va);
    cl->Dispatch((uint32_t)w->rows, n_exp, 1);
    sil_d3d12_pc_uav_barrier(cl);
}


void SilD3d12PcState::dispatch_attnres(const GpuBufPc* w_q, uint32_t n_comp, uint32_t has_p,
                      uint32_t dst_off, uint32_t mode, GpuBufPc* out_buf,
                      uint32_t B, const GpuBufPc* src_pool, const GpuBufPc* src_p) {
    cl->SetPipelineState(pso_attnres);
    uint32_t pc[16] = { (uint32_t)cfg.d_model, n_comp, has_p, as_u32(cfg.rms_eps), dst_off, mode, B };
    set_consts(pc);
    const GpuBufPc* s0 = src_pool ? src_pool : ((mode == 1u) ? &x : &ar_pool);
    const GpuBufPc* s1 = src_p ? src_p : &ar_p;
    set_srv(0, s0->va);
    set_srv(1, s1->va);
    set_srv(2, w_q ? w_q->va : s1->va);
    set_uav(0, out_buf->va);
    cl->Dispatch(B, 1, 1);
    sil_d3d12_pc_uav_barrier(cl);
}


SilD3d12PcState::~SilD3d12PcState() {
    if (up_stage) { up_stage->Unmap(0, nullptr); up_stage->Release(); }
    if (rb_tok) rb_tok->Release();
    if (rb_logits) rb_logits->Release();
    token_emb.release(); rms_final.release(); ar_final.release(); rope_cos.release(); rope_sin.release();
    lm_head.release();
    if (layers) {
        for (int32_t l = 0; l < cfg.n_layers; l++) layers[l].release();
        delete[] layers;
    }
    if (k_caches) {
        for (int32_t l = 0; l < cfg.n_layers; l++) k_caches[l].release();
        delete[] k_caches;
    }
    if (v_caches) {
        for (int32_t l = 0; l < cfg.n_layers; l++) v_caches[l].release();
        delete[] v_caches;
    }
    x.release(); xb.release(); xb2.release(); hb.release(); hb2.release();
    qkv.release(); q_rot.release(); k_tmp.release(); v_tmp.release();
    v0_cur.release(); ar_pool.release(); ar_p.release(); logits.release(); out_tok.release(); moe_route_buf.release();
    sieve_active_pos.release();
    px.release(); pxb.release(); pxb2.release(); phb.release(); phb2.release();
    pqkv.release(); pv0.release(); par_pool.release(); par_p.release();
    release_batch_buffers();
    ID3D12PipelineState** psos[] = {
        &pso_embed, &pso_rmsnorm, &pso_attnres, &pso_gemv_fp32, &pso_gemv_fp16, &pso_gemv_q4, &pso_gemv_t158,
        &pso_gemv_glu_q4, &pso_gemv_glu_t158,
        &pso_gemm_fp32, &pso_gemm_fp16, &pso_gemm_q4, &pso_gemm_t158, &pso_ffn_act, &pso_vec_add,
        &pso_rope_kv, &pso_kv_pack, &pso_gqa_attn, &pso_gqa_attn_sieve, &pso_softcap, &pso_argmax, &pso_score_lp_ent, &pso_moe_route,
        &pso_embed_batch, &pso_rope_kv_batch, &pso_gqa_attn_batch, &pso_moe_route_batch,
        &pso_gemm_t158_moe, &pso_gemm_fp32_moe, &pso_moe_accum_batch, &pso_argmax_batch
    };
    for (auto pp : psos) if (*pp) { (*pp)->Release(); *pp = nullptr; }
    fence.release();
    if (rs) rs->Release();
    if (cl) cl->Release();
    if (alloc) alloc->Release();
    if (queue) queue->Release();
    if (info.dev) info.dev->Release();
}

bool SilD3d12PcState::can_batch_moe_prefill() const {
    if (!(cfg.arch_flags & SIL_FLAG_MOE)) return false;
    if (moe.n_experts <= 0 || moe.n_experts > 32 || moe.top_k < 1 || moe.top_k > 4) return false;
    for (int32_t l = 0; l < cfg.n_layers; l++) {
        const GpuLayerPc* L = &layers[l];
        if (!L->is_moe) continue;
        int q1 = L->exp_w1.quant_type, q3 = L->exp_w3.quant_type, q2 = L->exp_w2.quant_type;
        if ((q1 != SIL_QUANT_T158 && q1 != SIL_QUANT_FP32) ||
            (q3 != SIL_QUANT_T158 && q3 != SIL_QUANT_FP32) ||
            (q2 != SIL_QUANT_T158 && q2 != SIL_QUANT_FP32)) {
            return false;
        }
    }
    return true;
}

bool SilD3d12PcState::ensure_moe_batch_scratch(int need_b) {
    if (need_b <= 0) return false;
    if (b_moe_route_buf.res && b_moe_hb.res && b_moe_hb2.res && b_moe_out.res && b_sh_out.res &&
        b_moe_route_buf.bytes >= (uint64_t)need_b * 32ULL) {
        return true;
    }
    int max_b = (need_b > 8) ? need_b : 8;
    uint64_t d = (uint64_t)cfg.d_model;
    uint64_t K = (uint64_t)(moe.top_k > 0 ? moe.top_k : 1);
    uint64_t d_ex = (uint64_t)(moe.d_ff_expert > 0 ? moe.d_ff_expert : 1);
    b_moe_route_buf.release(); b_moe_hb.release(); b_moe_hb2.release();
    b_moe_out.release(); b_sh_out.release();
    if (!init_buf(&b_moe_route_buf, (uint64_t)max_b * 32ULL) ||
        !init_buf(&b_moe_hb, (uint64_t)max_b * K * d_ex * 4ULL) ||
        !init_buf(&b_moe_hb2, (uint64_t)max_b * K * d_ex * 4ULL) ||
        !init_buf(&b_moe_out, (uint64_t)max_b * K * d * 4ULL) ||
        !init_buf(&b_sh_out, (uint64_t)max_b * d * 4ULL)) {
        b_moe_route_buf.release(); b_moe_hb.release(); b_moe_hb2.release();
        b_moe_out.release(); b_sh_out.release();
        return false;
    }
    return true;
}

extern "C" int d3d12_pc_set_sieve_active_pos(SilD3d12PcState* g, const uint32_t* active_pos,
                                             int n_kv, int active_stride, int n_active) {
    if (!g) return -1;
    if (!active_pos || n_active <= 0 || n_kv <= 0 || active_stride <= 0) {
        g->sieve_n_active = 0;
        return 0;
    }
    if (!g->pso_gqa_attn_sieve) return -1;
    uint64_t bytes = (uint64_t)n_kv * (uint64_t)active_stride * 4ULL;
    if (!g->sieve_active_pos.res || g->sieve_active_pos.bytes < bytes) {
        g->sieve_active_pos.release();
        if (!g->init_buf(&g->sieve_active_pos, bytes)) { g->sieve_n_active = 0; return -1; }
    }
    if (!g->upload_bytes(&g->sieve_active_pos, active_pos, bytes)) { g->sieve_n_active = 0; return -1; }
    g->sieve_active_stride = (uint32_t)active_stride;
    g->sieve_n_active = n_active;
    return 0;
}
