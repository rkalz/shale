#include "backends/d3d12/d3d12_internal.hpp"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool UploadMatrix(SilD3d12State* g, const SilMatrix* wm, GpuMatrix* dst) {
    dst->quant_type = wm->quant_type;
    dst->rows = wm->rows;
    dst->padded_cols = wm->padded_cols;
    if (wm->quant_type == SIL_QUANT_FP32) {
        return d3d12_upload_to_buf(g, wm->f32, (size_t)wm->rows * (size_t)wm->padded_cols * sizeof(float), &dst->qs);
    } else if (wm->quant_type == SIL_QUANT_Q4_0) {
        size_t qbytes = (size_t)wm->rows * (size_t)(wm->padded_cols / 2);
        size_t sbytes = (size_t)wm->rows * (size_t)(wm->padded_cols / 32) * sizeof(uint16_t);
        return d3d12_upload_to_buf(g, wm->qs, qbytes, &dst->qs) && d3d12_upload_to_buf(g, wm->scales, sbytes, &dst->scales);
    } else {
        size_t qbytes = (size_t)wm->rows * (size_t)(wm->padded_cols / 5);
        size_t sbytes = (size_t)wm->rows * sizeof(uint16_t);
        return d3d12_upload_to_buf(g, wm->qs, qbytes, &dst->qs) && d3d12_upload_to_buf(g, wm->scales, sbytes, &dst->scales);
    }
}

static bool UploadWqkvMatrix(SilD3d12State* g, const SilMatrix* wq, const SilMatrix* wk, const SilMatrix* wv, GpuMatrix* dst) {
    dst->quant_type = wq->quant_type;
    dst->rows = wq->rows + wk->rows + wv->rows;
    dst->padded_cols = wq->padded_cols;
    if (wq->quant_type == SIL_QUANT_FP32) {
        size_t bq = (size_t)wq->rows * (size_t)wq->padded_cols * sizeof(float);
        size_t bk = (size_t)wk->rows * (size_t)wk->padded_cols * sizeof(float);
        size_t bv = (size_t)wv->rows * (size_t)wv->padded_cols * sizeof(float);
        if (!d3d12_create_default_buf(g->dev, (uint64_t)(bq + bk + bv), D3D12_RESOURCE_FLAG_NONE, &dst->qs)) return false;
        return d3d12_upload_to_buf_region(g, &dst->qs, 0, wq->f32, bq)
            && d3d12_upload_to_buf_region(g, &dst->qs, bq, wk->f32, bk)
            && d3d12_upload_to_buf_region(g, &dst->qs, bq + bk, wv->f32, bv);
    } else {
        size_t row_qb = (wq->quant_type == SIL_QUANT_Q4_0) ? (size_t)(wq->padded_cols / 2) : (size_t)(wq->padded_cols / 5);
        size_t row_sb = (wq->quant_type == SIL_QUANT_Q4_0) ? (size_t)(wq->padded_cols / 32) * sizeof(uint16_t) : sizeof(uint16_t);
        size_t q_off1 = (size_t)wq->rows * row_qb;
        size_t q_off2 = q_off1 + (size_t)wk->rows * row_qb;
        size_t q_tot  = q_off2 + (size_t)wv->rows * row_qb;
        if (!d3d12_create_default_buf(g->dev, (uint64_t)q_tot, D3D12_RESOURCE_FLAG_NONE, &dst->qs)) return false;
        if (!d3d12_upload_to_buf_region(g, &dst->qs, 0, wq->qs, q_off1)
         || !d3d12_upload_to_buf_region(g, &dst->qs, q_off1, wk->qs, (size_t)wk->rows * row_qb)
         || !d3d12_upload_to_buf_region(g, &dst->qs, q_off2, wv->qs, (size_t)wv->rows * row_qb)) return false;

        size_t s_off1 = (size_t)wq->rows * row_sb;
        size_t s_off2 = s_off1 + (size_t)wk->rows * row_sb;
        size_t s_tot  = s_off2 + (size_t)wv->rows * row_sb;
        if (!d3d12_create_default_buf(g->dev, (uint64_t)s_tot, D3D12_RESOURCE_FLAG_NONE, &dst->scales)) return false;
        return d3d12_upload_to_buf_region(g, &dst->scales, 0, wq->scales, s_off1)
            && d3d12_upload_to_buf_region(g, &dst->scales, s_off1, wk->scales, (size_t)wk->rows * row_sb)
            && d3d12_upload_to_buf_region(g, &dst->scales, s_off2, wv->scales, (size_t)wv->rows * row_sb);
    }
}

SilD3d12State* d3d12_state_create_kv(const SilModel* m, SilKvType kv_type, const char* kernel_dir) {
    if (!m) return nullptr;
    if (kv_type == SIL_KV_INT8 && (m->cfg.head_dim & 3) != 0) kv_type = SIL_KV_FP16;

    IDXGIFactory4* fac = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&fac))) return nullptr;

    IDXGIAdapter1* best_ad = nullptr;
    char dev_name[128] = "D3D12 Hardware";
    for (UINT i = 0; ; i++) {
        IDXGIAdapter1* ad = nullptr;
        if (fac->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc;
        ad->GetDesc1(&desc);
        if (!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            best_ad = ad;
            WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, dev_name, sizeof(dev_name), nullptr, nullptr);
            break;
        }
        ad->Release();
    }
    fac->Release();
    if (!best_ad) return nullptr;

    auto fn_create = (PFN_ShaleD3D12CreateDevice)sil_d3d12_get_create_device_fn();
    ID3D12Device* dev = nullptr;
    HRESULT hr = fn_create ? fn_create(best_ad, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), (void**)&dev) : E_FAIL;
    best_ad->Release();
    if (FAILED(hr) || !dev) return nullptr;

    SilD3d12State* g = (SilD3d12State*)calloc(1, sizeof(SilD3d12State));
    g->m = m;
    g->kv_type = kv_type;
    g->dev = dev;
    snprintf(g->dev_name, sizeof(g->dev_name), "%s", dev_name);

    D3D12_COMMAND_LIST_TYPE qtype = D3D12_COMMAND_LIST_TYPE_DIRECT;
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = qtype;
    if (FAILED(dev->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), (void**)&g->queue)) ||
        FAILED(dev->CreateCommandAllocator(qtype, __uuidof(ID3D12CommandAllocator), (void**)&g->alloc)) ||
        FAILED(dev->CreateCommandList(0, qtype, g->alloc, nullptr, __uuidof(ID3D12GraphicsCommandList), (void**)&g->list))) {
        SafeRel(g->list); SafeRel(g->alloc); SafeRel(g->queue);
        qtype = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        qd.Type = qtype;
        if (FAILED(dev->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), (void**)&g->queue)) ||
            FAILED(dev->CreateCommandAllocator(qtype, __uuidof(ID3D12CommandAllocator), (void**)&g->alloc)) ||
            FAILED(dev->CreateCommandList(0, qtype, g->alloc, nullptr, __uuidof(ID3D12GraphicsCommandList), (void**)&g->list))) {
            d3d12_state_free(g);
            return nullptr;
        }
    }
    if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), (void**)&g->fence)) ||
        FAILED(dev->GetDeviceRemovedReason())) {
        d3d12_state_free(g);
        return nullptr;
    }
    g->list->Close();
    g->fence_ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);

    /* Root Signature: [0]=8x 32-bit constants (b0), [1..5]=SRV (t0..t4), [6..8]=UAV (u0..u2) */
    D3D12_ROOT_PARAMETER params[9] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = 8;
    for (int i = 0; i < 5; i++) {
        params[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1 + i].Descriptor.ShaderRegister = (UINT)i;
    }
    for (int i = 0; i < 3; i++) {
        params[6 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[6 + i].Descriptor.ShaderRegister = (UINT)i;
    }
    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters = 9;
    rsd.pParameters = params;
    ID3DBlob* rs_blob = nullptr;
    ID3DBlob* rs_err = nullptr;
    auto fn_ser = (PFN_ShaleD3D12SerializeRootSig)sil_d3d12_get_serialize_root_sig_fn();
    if (!fn_ser ||
        FAILED(fn_ser(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs_blob, &rs_err)) ||
        FAILED(dev->CreateRootSignature(0, rs_blob->GetBufferPointer(), rs_blob->GetBufferSize(),
                                        __uuidof(ID3D12RootSignature), (void**)&g->rs))) {
        if (rs_err) rs_err->Release();
        SafeRel(rs_blob);
        d3d12_state_free(g);
        return nullptr;
    }
    SafeRel(rs_err);
    SafeRel(rs_blob);

    size_t src_len = 0;
    char* src = sil_d3d12_read_hlsl(kernel_dir, "gcn1_infer.hlsl", &src_len);
    if (!src) {
        fprintf(stderr, "[D3D12] Cannot read gcn1_infer.hlsl\n");
        d3d12_state_free(g);
        return nullptr;
    }

    static const char* const k_infer_entries[24] = {
        "embed_lookup", "rmsnorm_gcn", "gemv_fp32_gcn", "gemv_q4_0_gcn", "gemv_q4_0_w64_gcn",
        "gemv_q4_0_glu_gcn", "gemv_q4_0_glu_w64_gcn", "gemv_t158_gcn", "gemv_t158_2r_gcn", "gemv_t158_direct_gcn", "gemv_t158_glu_gcn",
        "gemm_fp32_gcn", "gemm_q4_0_gcn", "gemm_q4_0_glu_gcn", "gemm_t158_gcn", "gemm_t158_glu_gcn",
        "rope_kv_write_gcn", "rope_kv_write_i8_gcn", "gqa_attn_gcn", "gqa_attn_splitk_gcn", "gqa_attn_reduce_gcn",
        "ffn_act_gcn", "softcap_logits_gcn", "argmax_gcn"
    };
    const uint8_t* bc_ptrs[24] = {};
    size_t         bc_sizes[24] = {};
    bool ok = sil_d3d12_compile_batch(src, src_len, "gcn1_infer.hlsl", k_infer_entries, 24, bc_ptrs, bc_sizes) != 0;
    free(src);
    if (ok) {
        ID3D12PipelineState** psos[24] = {
            &g->pso_embed, &g->pso_rmsnorm, &g->pso_gemv_fp32, &g->pso_gemv_q4, &g->pso_gemv_q4_w64,
            &g->pso_gemv_q4_glu, &g->pso_gemv_q4_glu_w64, &g->pso_gemv_t158, &g->pso_gemv_t158_2r, &g->pso_gemv_t158_direct, &g->pso_gemv_t158_glu,
            &g->pso_gemm_fp32, &g->pso_gemm_q4, &g->pso_gemm_q4_glu, &g->pso_gemm_t158, &g->pso_gemm_t158_glu,
            &g->pso_rope_kv, &g->pso_rope_kv_i8, &g->pso_gqa_attn, &g->pso_gqa_splitk, &g->pso_gqa_reduce,
            &g->pso_ffn_act, &g->pso_softcap, &g->pso_argmax
        };
        for (int i = 0; i < 24; i++) {
            if (!d3d12_create_pso_from_bytecode(dev, g->rs, bc_ptrs[i], bc_sizes[i], psos[i])) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        d3d12_state_free(g);
        return nullptr;
    }

    const SilConfig* c = &m->cfg;
    int32_t q_dim  = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;

    /* RoPE cos/sin tables */
    int32_t half_hd = c->head_dim / 2;
    float* rcos = (float*)malloc((size_t)c->max_seq_len * half_hd * sizeof(float));
    float* rsin = (float*)malloc((size_t)c->max_seq_len * half_hd * sizeof(float));
    if (!rcos || !rsin) {
        free(rcos); free(rsin);
        d3d12_state_free(g);
        return nullptr;
    }
    for (int32_t p = 0; p < c->max_seq_len; p++) {
        for (int32_t d = 0; d < half_hd; d++) {
            float freq = 1.0f / powf(c->rope_theta, (float)(2 * d) / (float)c->head_dim);
            float ang = (float)p * freq;
            rcos[p * half_hd + d] = cosf(ang);
            rsin[p * half_hd + d] = sinf(ang);
        }
    }

    bool uok = true;
    uok = uok && d3d12_upload_to_buf(g, m->rms_final, (size_t)c->d_model * sizeof(float), &g->rms_final);
    uok = uok && d3d12_upload_to_buf(g, rcos, (size_t)c->max_seq_len * half_hd * sizeof(float), &g->rope_cos);
    uok = uok && d3d12_upload_to_buf(g, rsin, (size_t)c->max_seq_len * half_hd * sizeof(float), &g->rope_sin);
    free(rcos);
    free(rsin);
    uok = uok && UploadMatrix(g, &m->lm_head, &g->lm_head);

    g->layers = (GpuLayer*)calloc((size_t)c->n_layers, sizeof(GpuLayer));
    if (!g->layers) uok = false;
    for (int32_t l = 0; l < c->n_layers && uok; l++) {
        const SilLayer* L = &m->layers[l];
        GpuLayer* gl = &g->layers[l];
        uok = uok && d3d12_upload_to_buf(g, L->rms_att, (size_t)c->d_model * sizeof(float), &gl->rms_att);
        uok = uok && d3d12_upload_to_buf(g, L->rms_ffn, (size_t)c->d_model * sizeof(float), &gl->rms_ffn);
        if (L->wq.quant_type == L->wk.quant_type && L->wq.quant_type == L->wv.quant_type &&
            L->wq.padded_cols == L->wk.padded_cols && L->wq.padded_cols == L->wv.padded_cols &&
            (q_dim % 4) == 0 && (kv_dim % 4) == 0 &&
            L->wq.rows == q_dim && L->wk.rows == kv_dim && L->wv.rows == kv_dim) {
            gl->has_wqkv = 1;
            uok = uok && UploadWqkvMatrix(g, &L->wq, &L->wk, &L->wv, &gl->wqkv);
        } else {
            gl->has_wqkv = 0;
            uok = uok && UploadMatrix(g, &L->wq, &gl->wq);
            uok = uok && UploadMatrix(g, &L->wk, &gl->wk);
            uok = uok && UploadMatrix(g, &L->wv, &gl->wv);
        }
        uok = uok && UploadMatrix(g, &L->wo, &gl->wo);
        uok = uok && UploadMatrix(g, &L->w1, &gl->w1);
        uok = uok && UploadMatrix(g, &L->w3, &gl->w3);
        uok = uok && UploadMatrix(g, &L->w2, &gl->w2);
    }
    if (uok) {
        bool emb_ok = false;
        if (kv_type != SIL_KV_FP32) {
            emb_ok = d3d12_upload_to_buf_fp16(g, m->token_emb, (size_t)c->vocab_size * c->d_model, &g->token_emb);
            if (emb_ok) g->token_emb_fp16 = 1;
        } else {
            emb_ok = d3d12_upload_to_buf(g, m->token_emb, (size_t)c->vocab_size * c->d_model * sizeof(float), &g->token_emb);
            if (emb_ok) g->token_emb_fp16 = 0;
        }
        if (!emb_ok) {
            SafeRel(g->token_emb.res);
            g->token_emb = {};
            g->token_emb_fp16 = 0;
            g->token_emb_cpu_fallback = 1;
            uint64_t row_bytes = ((uint64_t)16u * (uint64_t)c->d_model * sizeof(float) + 255ull) & ~255ull;
            if (d3d12_create_upload_buf(dev, row_bytes, &g->emb_row_up, &g->emb_row_up_ptr)) {
                g->emb_row_up_cap = row_bytes;
            } else {
                uok = false;
            }
        }
    }
    d3d12_free_upload_stage(g);

    uok = uok && d3d12_create_default_buf(dev, ((uint64_t)c->d_model + 80ull) * 4u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->x);
    uok = uok && d3d12_create_default_buf(dev, ((uint64_t)c->d_model + 80ull) * 4u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->xb);
    uok = uok && d3d12_create_default_buf(dev, ((uint64_t)q_dim + 80ull) * 4u,     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->xb2);
    uok = uok && d3d12_create_default_buf(dev, ((uint64_t)c->d_ff + 80ull) * 4u,    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->hb);
    uok = uok && d3d12_create_default_buf(dev, ((uint64_t)c->d_ff + 80ull) * 4u,    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->hb2);
    uok = uok && d3d12_create_default_buf(dev, (uint64_t)q_dim * 4u,      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->q);
    uok = uok && d3d12_create_default_buf(dev, (uint64_t)kv_dim * 4u,     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->k);
    uok = uok && d3d12_create_default_buf(dev, (uint64_t)kv_dim * 4u,     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->v);
    uok = uok && d3d12_create_default_buf(dev, (uint64_t)(q_dim + 2 * kv_dim) * 4u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->qkv);
    uok = uok && d3d12_create_default_buf(dev, (uint64_t)c->vocab_size * 4u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->logits);
    uok = uok && d3d12_create_default_buf(dev, 64u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->out_tok);

    size_t kv_bytes = 0;
    if (kv_type == SIL_KV_INT8) {
        size_t data_bytes = ((size_t)c->max_seq_len * (size_t)kv_dim + 255u) & ~255u;
        size_t scale_bytes = (size_t)c->max_seq_len * (size_t)c->n_kv_heads * sizeof(float);
        g->kv_i8_scale_off = (uint32_t)data_bytes;
        kv_bytes = data_bytes + scale_bytes;
    } else {
        kv_bytes = (size_t)c->max_seq_len * (size_t)kv_dim * ((kv_type == SIL_KV_FP16) ? sizeof(uint16_t) : sizeof(float));
    }
    g->k_caches = (GpuBuf*)calloc((size_t)c->n_layers, sizeof(GpuBuf));
    g->v_caches = (GpuBuf*)calloc((size_t)c->n_layers, sizeof(GpuBuf));
    if (!g->k_caches || !g->v_caches) uok = false;
    for (int32_t l = 0; l < c->n_layers && uok; l++) {
        uok = uok && d3d12_create_default_buf(dev, (uint64_t)kv_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->k_caches[l]);
        uok = uok && d3d12_create_default_buf(dev, (uint64_t)kv_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->v_caches[l]);
    }

    uok = uok && d3d12_create_readback_buf(dev, 64u, &g->rb_tok);
    uok = uok && d3d12_create_readback_buf(dev, (uint64_t)c->vocab_size * 4u, &g->rb_logits);
    uok = uok && d3d12_create_readback_buf(dev, 256u * 4u, &g->rb_burst);
    uok = uok && d3d12_create_readback_buf(dev, (uint64_t)c->d_model * 4u, &g->rb_xb);
    if (!uok) {
        d3d12_state_free(g);
        return nullptr;
    }
    return g;
}

void d3d12_state_free(SilD3d12State* g) {
    if (!g) return;
    d3d12_free_upload_stage(g);
    SafeRel(g->rb_tok);
    SafeRel(g->rb_logits);
    SafeRel(g->rb_burst);
    SafeRel(g->rb_xb);
    SafeRel(g->rb_batch_logits);
    if (g->k_caches && g->m) {
        for (int32_t l = 0; l < g->m->cfg.n_layers; l++) {
            SafeRel(g->k_caches[l].res);
            SafeRel(g->v_caches[l].res);
        }
    }
    free(g->k_caches);
    free(g->v_caches);

    SafeRel(g->x.res); SafeRel(g->xb.res); SafeRel(g->xb2.res);
    SafeRel(g->hb.res); SafeRel(g->hb2.res);
    SafeRel(g->q.res); SafeRel(g->k.res); SafeRel(g->v.res); SafeRel(g->qkv.res);
    SafeRel(g->logits.res); SafeRel(g->out_tok.res);
    SafeRel(g->px.res); SafeRel(g->pxb.res); SafeRel(g->pxb2.res);
    SafeRel(g->phb.res); SafeRel(g->phb2.res);
    SafeRel(g->pq.res); SafeRel(g->pk.res); SafeRel(g->pv.res); SafeRel(g->pqkv.res);
    SafeRel(g->plogits.res); SafeRel(g->splitk_out.res); SafeRel(g->splitk_ml.res);

    if (g->layers && g->m) {
        for (int32_t l = 0; l < g->m->cfg.n_layers; l++) {
            GpuLayer* gl = &g->layers[l];
            SafeRel(gl->rms_att.res); SafeRel(gl->rms_ffn.res);
            SafeRel(gl->wq.qs.res); SafeRel(gl->wq.scales.res);
            SafeRel(gl->wk.qs.res); SafeRel(gl->wk.scales.res);
            SafeRel(gl->wv.qs.res); SafeRel(gl->wv.scales.res);
            SafeRel(gl->wqkv.qs.res); SafeRel(gl->wqkv.scales.res);
            SafeRel(gl->wo.qs.res); SafeRel(gl->wo.scales.res);
            SafeRel(gl->w1.qs.res); SafeRel(gl->w1.scales.res);
            SafeRel(gl->w3.qs.res); SafeRel(gl->w3.scales.res);
            SafeRel(gl->w2.qs.res); SafeRel(gl->w2.scales.res);
        }
    }
    free(g->layers);

    if (g->emb_row_up) {
        if (g->emb_row_up_ptr) g->emb_row_up->Unmap(0, nullptr);
        g->emb_row_up->Release();
        g->emb_row_up = nullptr;
        g->emb_row_up_ptr = nullptr;
        g->emb_row_up_cap = 0;
    }
    SafeRel(g->token_emb.res); SafeRel(g->rms_final.res);
    SafeRel(g->rope_cos.res); SafeRel(g->rope_sin.res);
    SafeRel(g->lm_head.qs.res); SafeRel(g->lm_head.scales.res);

    SafeRel(g->pso_embed); SafeRel(g->pso_rmsnorm);
    SafeRel(g->pso_gemv_fp32); SafeRel(g->pso_gemv_q4); SafeRel(g->pso_gemv_q4_w64); SafeRel(g->pso_gemv_q4_glu); SafeRel(g->pso_gemv_q4_glu_w64);
    SafeRel(g->pso_gemv_t158); SafeRel(g->pso_gemv_t158_2r); SafeRel(g->pso_gemv_t158_direct); SafeRel(g->pso_gemv_t158_glu);
    SafeRel(g->pso_gemm_fp32); SafeRel(g->pso_gemm_q4); SafeRel(g->pso_gemm_q4_glu); SafeRel(g->pso_gemm_t158); SafeRel(g->pso_gemm_t158_glu);
    SafeRel(g->pso_rope_kv); SafeRel(g->pso_rope_kv_i8); SafeRel(g->pso_gqa_attn);
    SafeRel(g->pso_gqa_splitk); SafeRel(g->pso_gqa_reduce); SafeRel(g->pso_ffn_act);
    SafeRel(g->pso_softcap); SafeRel(g->pso_argmax);

    if (g->fence_ev) CloseHandle(g->fence_ev);
    SafeRel(g->fence);
    SafeRel(g->rs);
    SafeRel(g->list);
    SafeRel(g->alloc);
    SafeRel(g->queue);
    SafeRel(g->dev);
    free(g);
}

void d3d12_state_reset_kv(SilD3d12State* g) {
    (void)g; /* pos=0 overwrites KV sequentially */
}
