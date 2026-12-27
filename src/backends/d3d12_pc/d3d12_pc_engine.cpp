#include "backends/d3d12_pc/d3d12_pc_engine.h"
#include "backends/d3d12_pc/d3d12_pc_hal.h"
#include "layers/rope.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t as_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static uint32_t target_to_vendor(SilD3d12PcTarget t) {
    if (t == SIL_D3D12_PC_RDNA3) return 0x1002u;
    if (t == SIL_D3D12_PC_XE)    return 0x8086u;
    return 0u;
}

struct GpuBufPc {
    ID3D12Resource* res = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    uint64_t bytes = 0;
    void release() { if (res) { res->Release(); res = nullptr; } va = 0; bytes = 0; }
};

struct GpuMatPc {
    int32_t  rows = 0, cols = 0, padded_cols = 0, quant_type = 0;
    GpuBufPc w_or_q;
    GpuBufPc scales;
    void release() { w_or_q.release(); scales.release(); }
};

struct GpuLayerPc {
    GpuBufPc rms_att, rms_ffn, rms_sub_att, rms_sub_ffn;
    GpuBufPc ar_att, ar_ffn;
    GpuMatPc wqkv, wo, w1, w3, w2;
    int32_t  is_moe = 0;
    GpuBufPc router_w, router_bias;
    GpuMatPc exp_w1, exp_w3, exp_w2;
    uint32_t exp13_q_stride = 0, exp13_s_stride = 0;
    uint32_t exp2_q_stride = 0, exp2_s_stride = 0;
    void release() {
        rms_att.release(); rms_ffn.release(); rms_sub_att.release(); rms_sub_ffn.release();
        ar_att.release(); ar_ffn.release();
        wqkv.release(); wo.release();
        w1.release(); w3.release(); w2.release();
        router_w.release(); router_bias.release();
        exp_w1.release(); exp_w3.release(); exp_w2.release();
    }
};

struct SilD3d12PcState {
    SilD3d12Api api;
    SilD3d12PcAdapterInfo info;
    ID3D12CommandQueue*        queue = nullptr;
    ID3D12CommandAllocator*    alloc = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12RootSignature*       rs = nullptr;
    SilD3d12Fence              fence;

    /* PSOs */
    ID3D12PipelineState* pso_embed = nullptr;
    ID3D12PipelineState* pso_rmsnorm = nullptr;
    ID3D12PipelineState* pso_attnres = nullptr;
    ID3D12PipelineState* pso_gemv_fp32 = nullptr;
    ID3D12PipelineState* pso_gemv_fp16 = nullptr;
    ID3D12PipelineState* pso_gemv_q4 = nullptr;
    ID3D12PipelineState* pso_gemv_t158 = nullptr;
    ID3D12PipelineState* pso_gemv_glu_q4 = nullptr;
    ID3D12PipelineState* pso_gemv_glu_t158 = nullptr;
    ID3D12PipelineState* pso_gemm_fp32 = nullptr;
    ID3D12PipelineState* pso_gemm_fp16 = nullptr;
    ID3D12PipelineState* pso_gemm_q4 = nullptr;
    ID3D12PipelineState* pso_gemm_t158 = nullptr;
    ID3D12PipelineState* pso_ffn_act = nullptr;
    ID3D12PipelineState* pso_vec_add = nullptr;
    ID3D12PipelineState* pso_rope_kv = nullptr;
    ID3D12PipelineState* pso_kv_pack = nullptr;
    ID3D12PipelineState* pso_gqa_attn = nullptr;
    ID3D12PipelineState* pso_softcap = nullptr;
    ID3D12PipelineState* pso_argmax = nullptr;
    ID3D12PipelineState* pso_moe_route = nullptr;
    ID3D12PipelineState* pso_embed_batch = nullptr;
    ID3D12PipelineState* pso_rope_kv_batch = nullptr;
    ID3D12PipelineState* pso_gqa_attn_batch = nullptr;
    ID3D12PipelineState* pso_moe_route_batch = nullptr;
    ID3D12PipelineState* pso_gemm_t158_moe = nullptr;
    ID3D12PipelineState* pso_gemm_fp32_moe = nullptr;
    ID3D12PipelineState* pso_moe_accum_batch = nullptr;
    ID3D12PipelineState* pso_argmax_batch = nullptr;

    SilConfig cfg = {};
    SilMoeConfig moe = {};
    SilKvType kv_type = SIL_KV_FP32;
    int       burst_mode = 0;
    uint32_t  kv_scale_off_bytes = 0;
    char      dev_name[256] = {};

    /* Model tensors on GPU */
    GpuBufPc    token_emb, rms_final, ar_final, rope_cos, rope_sin;
    GpuMatPc    lm_head;
    GpuLayerPc* layers = nullptr;

    /* Scratch & KV */
    GpuBufPc    x, xb, xb2, hb, hb2, qkv, q_rot, k_tmp, v_tmp, v0_cur, ar_pool, ar_p, logits, out_tok, moe_route_buf;
    GpuBufPc    px, pxb, pxb2, phb, phb2, pqkv, pv0, par_pool, par_p;
    GpuBufPc*   k_caches = nullptr;
    GpuBufPc*   v_caches = nullptr;

    /* Lazy batched decode (B <= 8) buffers */
    int             batch_max_b = 0;
    int             batch_max_gen = 0;
    GpuBufPc        pq_rot, b_logits, b_out_tok, b_moe_route_buf, b_moe_hb, b_moe_hb2, b_moe_out, b_sh_out;
    GpuBufPc*       b_k_caches = nullptr;
    GpuBufPc*       b_v_caches = nullptr;
    ID3D12Resource* b_rb_tok = nullptr;

    /* Chunked staging & readback */
    ID3D12Resource* up_stage = nullptr;
    uint64_t        up_cap = 0;
    void*           up_ptr = nullptr;
    ID3D12Resource* rb_tok = nullptr;
    ID3D12Resource* rb_logits = nullptr;

    bool init_buf(GpuBufPc* b, uint64_t bytes) {
        b->bytes = (bytes < 256) ? 256 : ((bytes + 255ULL) & ~255ULL);
        b->res = sil_d3d12_pc_create_buf(info.dev, b->bytes, D3D12_HEAP_TYPE_DEFAULT,
                                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                         D3D12_RESOURCE_STATE_COMMON);
        if (!b->res) return false;
        b->va = b->res->GetGPUVirtualAddress();
        return true;
    }

    bool upload_bytes(GpuBufPc* dst, const void* src, uint64_t bytes) {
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

    bool upload_mat(GpuMatPc* dst, const SilMatrix* m) {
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

    bool upload_mat_array(GpuMatPc* dst, uint32_t* out_q_stride, uint32_t* out_s_stride,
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

    bool upload_mat_concat3(GpuMatPc* dst, const SilMatrix* a, const SilMatrix* b, const SilMatrix* c) {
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

    void set_consts(const uint32_t c[16]) {
        cl->SetComputeRoot32BitConstants(0, 16, c, 0);
    }
    void set_srv(uint32_t slot, D3D12_GPU_VIRTUAL_ADDRESS va) {
        cl->SetComputeRootShaderResourceView(1u + slot, va);
    }
    void set_uav(uint32_t slot, D3D12_GPU_VIRTUAL_ADDRESS va) {
        cl->SetComputeRootUnorderedAccessView(9u + slot, va);
    }

    void dispatch_rmsnorm(const GpuBufPc* in_x, const GpuBufPc* w, GpuBufPc* out,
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

    void dispatch_gemv_ex(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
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

    void dispatch_gemv(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
                       uint32_t out_off, uint32_t accum) {
        dispatch_gemv_ex(w, in_x, out_y, out_off, accum, 0u, 0u, 0u, 0u, nullptr);
    }

    void dispatch_gemv_glu_ex(const GpuMatPc* w1, const GpuMatPc* w3, const GpuBufPc* in_x,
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

    void dispatch_gemv_glu(const GpuMatPc* w1, const GpuMatPc* w3, const GpuBufPc* in_x,
                           GpuBufPc* out_hb, GpuBufPc* tmp_hb2, uint32_t is_silu) {
        dispatch_gemv_glu_ex(w1, w3, in_x, out_hb, tmp_hb2, is_silu, 0u, 0u, 0u, nullptr);
    }

    void dispatch_gemm(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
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

    void dispatch_moe_gemm_batch(const GpuMatPc* w, const GpuBufPc* in_x, GpuBufPc* out_y,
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

    void release_batch_buffers() {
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

    bool ensure_batch_buffers(int need_b, int need_gen) {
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

    void record_forward_step_batch(const int32_t* first_tokens, uint32_t B, int32_t pos,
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

    void dispatch_attnres(const GpuBufPc* w_q, uint32_t n_comp, uint32_t has_p,
                          uint32_t dst_off, uint32_t mode, GpuBufPc* out_buf,
                          uint32_t B = 1u, const GpuBufPc* src_pool = nullptr, const GpuBufPc* src_p = nullptr) {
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

    void record_forward_step(int32_t token, int32_t pos, int read_tok_from_gpu, uint32_t out_slot, int skip_lm,
                             float temp = 0.0f, float min_p = 0.0f, uint32_t rng_seed = 0u) {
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

            /* Online FlashDecoding GQA Attention */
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

        if (skip_lm) return;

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

        cl->SetPipelineState(pso_argmax);
        uint32_t pam[16] = {
            (uint32_t)cfg.vocab_size,
            out_slot,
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

    ~SilD3d12PcState() {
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
        px.release(); pxb.release(); pxb2.release(); phb.release(); phb2.release();
        pqkv.release(); pv0.release(); par_pool.release(); par_p.release();
        release_batch_buffers();
        ID3D12PipelineState** psos[] = {
            &pso_embed, &pso_rmsnorm, &pso_attnres, &pso_gemv_fp32, &pso_gemv_fp16, &pso_gemv_q4, &pso_gemv_t158,
            &pso_gemv_glu_q4, &pso_gemv_glu_t158,
            &pso_gemm_fp32, &pso_gemm_fp16, &pso_gemm_q4, &pso_gemm_t158, &pso_ffn_act, &pso_vec_add,
            &pso_rope_kv, &pso_kv_pack, &pso_gqa_attn, &pso_softcap, &pso_argmax, &pso_moe_route,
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
};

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
    g->pso_softcap         = load("softcap_rdna3");
    g->pso_argmax          = load("argmax_rdna3");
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
    (void)g; /* Causal attention only reads positions [0..pos] which are overwritten */
}

extern "C" const char* d3d12_pc_device_name(const SilD3d12PcState* g) {
    return g ? g->dev_name : "none";
}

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

    g->alloc->Reset();
    g->cl->Reset(g->alloc, nullptr);
    g->cl->SetComputeRootSignature(g->rs);

    int i = 0;
    bool use_ar = (g->cfg.arch_flags & SIL_FLAG_ATTNRES) != 0;
    bool use_moe = (g->cfg.arch_flags & SIL_FLAG_MOE) != 0;
    int32_t ar_s_blk = sil_attnres_block_size(g->cfg.n_layers);
    while (!use_moe && i + 16 <= n_tokens) {
        const uint32_t B = 16u;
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
            g->dispatch_gemm(&L->w1, &g->pxb, &g->phb, B, d_ff, d);
            g->dispatch_gemm(&L->w3, &g->pxb, &g->phb2, B, d_ff, d);

            g->cl->SetPipelineState(g->pso_ffn_act);
            uint32_t pf[16] = { d_ff, (g->cfg.arch_flags & SIL_FLAG_SILU) ? 1u : 0u, B };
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
            g->set_uav(0, use_ar ? g->par_p.va : g->px.va);
            g->cl->Dispatch((B * d + 255u) / 256u, 1, 1);
            sil_d3d12_pc_uav_barrier(g->cl);
            if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == g->cfg.n_layers - 1))) {
                g->dispatch_attnres(nullptr, 0u, 0u, ar_n_comp * B * d, 2u, &g->par_pool, B, &g->par_pool, &g->par_p);
                ar_n_comp++;
                ar_has_p = 0u;
            }
        }
        i += 16;
    }

    for (; i < n_tokens; i++) {
        g->record_forward_step(tokens[i], start_pos + i, 0, 0, 1);
    }

    g->cl->Close();
    ID3D12CommandList* lists[1] = { g->cl };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence.wait(g->queue);
    return 0;
}
