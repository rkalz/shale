#include "backends/d3d12/d3d12_train_internal.hpp"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int d3d12_train_check_attn(D3d12TrainCtx* c, float* out_err_att64) {
    /* Verify 64-lane wavefront attn_fwd_64_gcn (B=1, S=16, H=2, KV=1, hd=64) */
    float max_err_att64 = 0.0f;
    {
        const uint32_t BS = 16, HH = 2, HKV = 1, HD = 64;
        size_t qsz = (size_t)BS * HH * HD, kvsz = (size_t)BS * HKV * HD, psz = (size_t)BS * HH * BS;
        float* hQ = (float*)malloc(qsz * 4u); float* hK = (float*)malloc(kvsz * 4u);
        float* hV = (float*)malloc(kvsz * 4u); float* hO = (float*)malloc(qsz * 4u);
        for (size_t i = 0; i < qsz; i++)  hQ[i] = ((float)((i * 19) % 15) - 7.0f) * 0.1f;
        for (size_t i = 0; i < kvsz; i++) { hK[i] = ((float)((i * 23) % 17) - 8.0f) * 0.1f; hV[i] = ((float)((i * 31) % 13) - 6.0f) * 0.1f; }
        TrainBuf dQ, dK, dV, dO, dP;
        d3d12_train_alloc_buf(c, qsz * 4u, &dQ); d3d12_train_alloc_buf(c, kvsz * 4u, &dK); d3d12_train_alloc_buf(c, kvsz * 4u, &dV);
        d3d12_train_alloc_buf(c, qsz * 4u, &dO); d3d12_train_alloc_buf(c, psz * 4u, &dP);
        d3d12_train_upload_bytes(c, hQ, qsz * 4u, &dQ); d3d12_train_upload_bytes(c, hK, kvsz * 4u, &dK); d3d12_train_upload_bytes(c, hV, kvsz * 4u, &dV);
        TrainRC arc = {};
        arc.p0 = 1; arc.p1 = BS; arc.p2 = HH; arc.p3 = HKV; arc.p4 = HD; arc.f0 = 1.0f / sqrtf((float)HD);
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        c->list->SetPipelineState(c->pso_attn_fwd_64);
        c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
        c->list->SetComputeRootShaderResourceView(1, dQ.va);
        c->list->SetComputeRootShaderResourceView(2, dK.va);
        c->list->SetComputeRootShaderResourceView(3, dV.va);
        c->list->SetComputeRootUnorderedAccessView(5, dO.va);
        c->list->SetComputeRootUnorderedAccessView(6, dP.va);
        c->list->Dispatch(BS * HH, 1, 1);
        d3d12_train_sync_submit(c);
        d3d12_train_readback_bytes(c, &dO, qsz * 4u, hO);
        for (uint32_t s = 0; s < BS; s++) for (uint32_t h = 0; h < HH; h++) {
            float scores[16], mx = -1e30f;
            for (uint32_t j = 0; j <= s; j++) {
                float dt = 0.0f;
                for (uint32_t d = 0; d < HD; d++) dt += hQ[(s * HH + h) * HD + d] * hK[j * HD + d];
                scores[j] = dt * arc.f0;
                if (scores[j] > mx) mx = scores[j];
            }
            float lsum = 0.0f;
            for (uint32_t j = 0; j <= s; j++) { scores[j] = expf(scores[j] - mx); lsum += scores[j]; }
            for (uint32_t d = 0; d < HD; d++) {
                float ref = 0.0f;
                for (uint32_t j = 0; j <= s; j++) ref += (scores[j] / lsum) * hV[j * HD + d];
                float err = fabsf(hO[(s * HH + h) * HD + d] - ref);
                if (err > max_err_att64) max_err_att64 = err;
            }
        }
        d3d12_train_free_buf(&dQ); d3d12_train_free_buf(&dK); d3d12_train_free_buf(&dV); d3d12_train_free_buf(&dO); d3d12_train_free_buf(&dP);
        free(hQ); free(hK); free(hV); free(hO);
    }
    printf("  [%s] GCN 1.1 AttnFwd hd=64 64L| max_err=%.6f\n",
           (!c->device_removed && max_err_att64 < 1e-4f) ? "PASS" : "FAIL", max_err_att64);
    if (out_err_att64) *out_err_att64 = max_err_att64;

    /* Verify Tiled FlashAttention-2 LDS at S=128, H=8, KV=4, hd=64 */
    float max_err_fa_fwd = 0.0f, max_err_fa_dq = 0.0f, max_err_fa_dkv = 0.0f;
    if (c->pso_attn_fwd_tile64 && c->pso_attn_dq_tile64 && c->pso_attn_dkv_tile64) {
        const uint32_t BS = 128, HH = 8, HKV = 4, HD = 64;
        size_t qsz = (size_t)BS * HH * HD, kvsz = (size_t)BS * HKV * HD, lsz = (size_t)BS * HH;
        float* hQ = (float*)malloc(qsz * 4u); float* hK = (float*)malloc(kvsz * 4u);
        float* hV = (float*)malloc(kvsz * 4u); float* hDO = (float*)malloc(qsz * 4u);
        float* hO = (float*)malloc(qsz * 4u); float* hDQ = (float*)malloc(qsz * 4u);
        float* hDK = (float*)malloc(kvsz * 4u); float* hDV = (float*)malloc(kvsz * 4u);
        for (size_t i = 0; i < qsz; i++) { hQ[i] = ((float)((i * 19) % 15) - 7.0f) * 0.1f; hDO[i] = ((float)((i * 29) % 13) - 6.0f) * 0.1f; }
        for (size_t i = 0; i < kvsz; i++) { hK[i] = ((float)((i * 23) % 17) - 8.0f) * 0.1f; hV[i] = ((float)((i * 31) % 13) - 6.0f) * 0.1f; }
        TrainBuf dQ, dK, dV, dO, dDO, dLse, dD, dDQ, dDK, dDV;
        d3d12_train_alloc_buf(c, qsz * 4u, &dQ); d3d12_train_alloc_buf(c, kvsz * 4u, &dK); d3d12_train_alloc_buf(c, kvsz * 4u, &dV);
        d3d12_train_alloc_buf(c, qsz * 4u, &dO); d3d12_train_alloc_buf(c, qsz * 4u, &dDO); d3d12_train_alloc_buf(c, lsz * 4u, &dLse);
        d3d12_train_alloc_buf(c, lsz * 4u, &dD); d3d12_train_alloc_buf(c, qsz * 4u, &dDQ); d3d12_train_alloc_buf(c, kvsz * 4u, &dDK); d3d12_train_alloc_buf(c, kvsz * 4u, &dDV);
        d3d12_train_upload_bytes(c, hQ, qsz * 4u, &dQ); d3d12_train_upload_bytes(c, hK, kvsz * 4u, &dK);
        d3d12_train_upload_bytes(c, hV, kvsz * 4u, &dV); d3d12_train_upload_bytes(c, hDO, qsz * 4u, &dDO);
        TrainRC arc = {};
        arc.p0 = 1; arc.p1 = BS; arc.p2 = HH; arc.p3 = HKV; arc.p4 = HD; arc.f0 = 1.0f / sqrtf((float)HD);
        uint32_t n_blk = (BS + 7u) / 8u;
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        c->list->SetPipelineState(c->pso_attn_fwd_tile64);
        c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
        c->list->SetComputeRootShaderResourceView(1, dQ.va);
        c->list->SetComputeRootShaderResourceView(2, dK.va);
        c->list->SetComputeRootShaderResourceView(3, dV.va);
        c->list->SetComputeRootUnorderedAccessView(5, dO.va);
        c->list->SetComputeRootUnorderedAccessView(6, dLse.va);
        c->list->Dispatch(HH * n_blk, 1, 1);
        d3d12_train_uav_barrier(c, dO.res); d3d12_train_uav_barrier(c, dLse.res);
        c->list->SetPipelineState(c->pso_attn_dq_tile64);
        c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
        c->list->SetComputeRootShaderResourceView(1, dDO.va);
        c->list->SetComputeRootShaderResourceView(2, dQ.va);
        c->list->SetComputeRootShaderResourceView(3, dK.va);
        c->list->SetComputeRootShaderResourceView(4, dV.va);
        c->list->SetComputeRootUnorderedAccessView(5, dLse.va);
        c->list->SetComputeRootUnorderedAccessView(6, dDQ.va);
        c->list->SetComputeRootUnorderedAccessView(7, dD.va);
        c->list->SetComputeRootUnorderedAccessView(8, dO.va);
        c->list->Dispatch(HH * n_blk, 1, 1);
        d3d12_train_uav_barrier(c, dD.res);
        c->list->SetPipelineState(c->pso_attn_dkv_tile64);
        c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
        c->list->SetComputeRootShaderResourceView(1, dDO.va);
        c->list->SetComputeRootShaderResourceView(2, dQ.va);
        c->list->SetComputeRootShaderResourceView(3, dD.va);
        c->list->SetComputeRootShaderResourceView(4, dV.va);
        c->list->SetComputeRootUnorderedAccessView(5, dLse.va);
        c->list->SetComputeRootUnorderedAccessView(6, dDK.va);
        c->list->SetComputeRootUnorderedAccessView(7, dDV.va);
        c->list->SetComputeRootUnorderedAccessView(8, dK.va);
        c->list->Dispatch(HKV * n_blk, 1, 1);
        d3d12_train_sync_submit(c);
        d3d12_train_readback_bytes(c, &dO, qsz * 4u, hO);
        d3d12_train_readback_bytes(c, &dDQ, qsz * 4u, hDQ);
        d3d12_train_readback_bytes(c, &dDK, kvsz * 4u, hDK);
        d3d12_train_readback_bytes(c, &dDV, kvsz * 4u, hDV);
        float* refDK = (float*)calloc(kvsz, 4u);
        float* refDV = (float*)calloc(kvsz, 4u);
        uint32_t kv_mul = HH / HKV;
        for (uint32_t s = 0; s < BS; s++) for (uint32_t h = 0; h < HH; h++) {
            uint32_t kvh = h / kv_mul;
            float scores[128], probs[128], mx = -1e30f;
            for (uint32_t j = 0; j <= s; j++) {
                float dt = 0.0f;
                for (uint32_t d = 0; d < HD; d++) dt += hQ[(s * HH + h) * HD + d] * hK[(j * HKV + kvh) * HD + d];
                scores[j] = dt * arc.f0;
                if (scores[j] > mx) mx = scores[j];
            }
            float lsum = 0.0f;
            for (uint32_t j = 0; j <= s; j++) { probs[j] = expf(scores[j] - mx); lsum += probs[j]; }
            for (uint32_t j = 0; j <= s; j++) probs[j] /= lsum;
            float D_i = 0.0f;
            for (uint32_t d = 0; d < HD; d++) {
                float refO = 0.0f;
                for (uint32_t j = 0; j <= s; j++) refO += probs[j] * hV[(j * HKV + kvh) * HD + d];
                float errO = fabsf(hO[(s * HH + h) * HD + d] - refO);
                if (errO > max_err_fa_fwd) max_err_fa_fwd = errO;
                D_i += hDO[(s * HH + h) * HD + d] * refO;
            }
            float dp[128];
            for (uint32_t j = 0; j <= s; j++) {
                float dpv = 0.0f;
                for (uint32_t d = 0; d < HD; d++) dpv += hDO[(s * HH + h) * HD + d] * hV[(j * HKV + kvh) * HD + d];
                dp[j] = dpv;
            }
            for (uint32_t d = 0; d < HD; d++) {
                float rdq = 0.0f;
                for (uint32_t j = 0; j <= s; j++) {
                    float ds = probs[j] * (dp[j] - D_i) * arc.f0;
                    rdq += ds * hK[(j * HKV + kvh) * HD + d];
                    refDK[(j * HKV + kvh) * HD + d] += ds * hQ[(s * HH + h) * HD + d];
                    refDV[(j * HKV + kvh) * HD + d] += probs[j] * hDO[(s * HH + h) * HD + d];
                }
                float errDQ = fabsf(hDQ[(s * HH + h) * HD + d] - rdq);
                if (errDQ > max_err_fa_dq) max_err_fa_dq = errDQ;
            }
        }
        for (size_t i = 0; i < kvsz; i++) {
            float ek = fabsf(hDK[i] - refDK[i]); if (ek > max_err_fa_dkv) max_err_fa_dkv = ek;
            float ev = fabsf(hDV[i] - refDV[i]); if (ev > max_err_fa_dkv) max_err_fa_dkv = ev;
        }
        free(refDK); free(refDV);
        d3d12_train_free_buf(&dQ); d3d12_train_free_buf(&dK); d3d12_train_free_buf(&dV); d3d12_train_free_buf(&dO); d3d12_train_free_buf(&dDO);
        d3d12_train_free_buf(&dLse); d3d12_train_free_buf(&dD); d3d12_train_free_buf(&dDQ); d3d12_train_free_buf(&dDK); d3d12_train_free_buf(&dDV);
        free(hQ); free(hK); free(hV); free(hDO); free(hO); free(hDQ); free(hDK); free(hDV);
    }
    printf("  [%s] GCN 1.1 FlashAttn LDS S=128| fwd=%.6f dq=%.6f dkv=%.6f\n",
           (!c->device_removed && max_err_fa_fwd < 1e-4f && max_err_fa_dq < 1e-4f && max_err_fa_dkv < 1e-4f) ? "PASS" : "FAIL",
           max_err_fa_fwd, max_err_fa_dq, max_err_fa_dkv);

    /* Benchmark FlashAttention-2 LDS vs Standard at S=256 (hd=64 and hd=32) */
    auto bench_fa_vs_std = [&](const char* label, uint32_t BB, uint32_t BS, uint32_t HH, uint32_t HKV, uint32_t HD,
                               ID3D12PipelineState* p_fa_f, ID3D12PipelineState* p_fa_q, ID3D12PipelineState* p_fa_kv,
                               ID3D12PipelineState* p_st_f, ID3D12PipelineState* p_st_q, ID3D12PipelineState* p_st_kv,
                               uint32_t st_threads_per_row) {
        size_t qsz = (size_t)BB * BS * HH * HD, kvsz = (size_t)BB * BS * HKV * HD;
        size_t lsz = (size_t)BB * BS * HH, psz = (size_t)BB * BS * HH * BS;
        float* hQ = (float*)malloc(qsz * 4u); float* hK = (float*)malloc(kvsz * 4u);
        float* hV = (float*)malloc(kvsz * 4u); float* hDO = (float*)malloc(qsz * 4u);
        float* hO_fa = (float*)malloc(qsz * 4u); float* hDQ_fa = (float*)malloc(qsz * 4u);
        float* hDK_fa = (float*)malloc(kvsz * 4u); float* hDV_fa = (float*)malloc(kvsz * 4u);
        float* hO_st = (float*)malloc(qsz * 4u); float* hDQ_st = (float*)malloc(qsz * 4u);
        float* hDK_st = (float*)malloc(kvsz * 4u); float* hDV_st = (float*)malloc(kvsz * 4u);
        for (size_t i = 0; i < qsz; i++) { hQ[i] = ((float)((i * 19) % 15) - 7.0f) * 0.08f; hDO[i] = ((float)((i * 29) % 13) - 6.0f) * 0.08f; }
        for (size_t i = 0; i < kvsz; i++) { hK[i] = ((float)((i * 23) % 17) - 8.0f) * 0.08f; hV[i] = ((float)((i * 31) % 13) - 6.0f) * 0.08f; }
        TrainBuf dQ, dK, dV, dO, dDO, dLse, dD, dDQ, dDK, dDV, dP;
        d3d12_train_alloc_buf(c, qsz * 4u, &dQ); d3d12_train_alloc_buf(c, kvsz * 4u, &dK); d3d12_train_alloc_buf(c, kvsz * 4u, &dV);
        d3d12_train_alloc_buf(c, qsz * 4u, &dO); d3d12_train_alloc_buf(c, qsz * 4u, &dDO); d3d12_train_alloc_buf(c, lsz * 4u, &dLse);
        d3d12_train_alloc_buf(c, lsz * 4u, &dD); d3d12_train_alloc_buf(c, qsz * 4u, &dDQ); d3d12_train_alloc_buf(c, kvsz * 4u, &dDK); d3d12_train_alloc_buf(c, kvsz * 4u, &dDV);
        d3d12_train_alloc_buf(c, psz * 4u, &dP);
        d3d12_train_upload_bytes(c, hQ, qsz * 4u, &dQ); d3d12_train_upload_bytes(c, hK, kvsz * 4u, &dK);
        d3d12_train_upload_bytes(c, hV, kvsz * 4u, &dV); d3d12_train_upload_bytes(c, hDO, qsz * 4u, &dDO);
        TrainRC arc = {};
        arc.p0 = BB; arc.p1 = BS; arc.p2 = HH; arc.p3 = HKV; arc.p4 = HD; arc.f0 = 1.0f / sqrtf((float)HD);
        uint32_t n_blk = (BS + 7u) / 8u;
        auto run_fa = [&]() {
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            c->list->SetPipelineState(p_fa_f);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dQ.va); c->list->SetComputeRootShaderResourceView(2, dK.va);
            c->list->SetComputeRootShaderResourceView(3, dV.va); c->list->SetComputeRootUnorderedAccessView(5, dO.va);
            c->list->SetComputeRootUnorderedAccessView(6, dLse.va);
            c->list->Dispatch(BB * HH * n_blk, 1, 1);
            d3d12_train_uav_barrier(c, dO.res); d3d12_train_uav_barrier(c, dLse.res);
            c->list->SetPipelineState(p_fa_q);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dK.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dLse.va); c->list->SetComputeRootUnorderedAccessView(6, dDQ.va);
            c->list->SetComputeRootUnorderedAccessView(7, dD.va); c->list->SetComputeRootUnorderedAccessView(8, dO.va);
            c->list->Dispatch(BB * HH * n_blk, 1, 1);
            d3d12_train_uav_barrier(c, dD.res);
            c->list->SetPipelineState(p_fa_kv);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dD.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dLse.va); c->list->SetComputeRootUnorderedAccessView(6, dDK.va);
            c->list->SetComputeRootUnorderedAccessView(7, dDV.va); c->list->SetComputeRootUnorderedAccessView(8, dK.va);
            c->list->Dispatch(BB * HKV * n_blk, 1, 1);
            d3d12_train_sync_submit(c);
        };
        auto run_st = [&]() {
            uint32_t gq = (st_threads_per_row == 1u) ? (BB * BS * HH) : ((BB * BS * HH + 63u) / 64u);
            uint32_t gk = (st_threads_per_row == 1u) ? (BB * BS * HKV) : ((BB * BS * HKV + 63u) / 64u);
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            c->list->SetPipelineState(p_st_f);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dQ.va); c->list->SetComputeRootShaderResourceView(2, dK.va);
            c->list->SetComputeRootShaderResourceView(3, dV.va); c->list->SetComputeRootUnorderedAccessView(5, dO.va);
            c->list->SetComputeRootUnorderedAccessView(6, dP.va);
            c->list->Dispatch(gq, 1, 1);
            d3d12_train_uav_barrier(c, dP.res);
            c->list->SetPipelineState(p_st_q);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dK.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dP.va); c->list->SetComputeRootUnorderedAccessView(6, dDQ.va);
            c->list->SetComputeRootUnorderedAccessView(7, dD.va);
            c->list->Dispatch(gq, 1, 1);
            d3d12_train_uav_barrier(c, dD.res);
            c->list->SetPipelineState(p_st_kv);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dD.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dP.va); c->list->SetComputeRootUnorderedAccessView(6, dDK.va);
            c->list->SetComputeRootUnorderedAccessView(7, dDV.va);
            c->list->Dispatch(gk, 1, 1);
            d3d12_train_sync_submit(c);
        };
        run_fa();
        d3d12_train_readback_bytes(c, &dO, qsz * 4u, hO_fa); d3d12_train_readback_bytes(c, &dDQ, qsz * 4u, hDQ_fa);
        d3d12_train_readback_bytes(c, &dDK, kvsz * 4u, hDK_fa); d3d12_train_readback_bytes(c, &dDV, kvsz * 4u, hDV_fa);
        double tfa0 = sil_now_sec();
        for (int it = 0; it < 5; it++) run_fa();
        double dt_fa = (sil_now_sec() - tfa0) / 5.0;

        run_st();
        d3d12_train_readback_bytes(c, &dO, qsz * 4u, hO_st); d3d12_train_readback_bytes(c, &dDQ, qsz * 4u, hDQ_st);
        d3d12_train_readback_bytes(c, &dDK, kvsz * 4u, hDK_st); d3d12_train_readback_bytes(c, &dDV, kvsz * 4u, hDV_st);
        double tst0 = sil_now_sec();
        for (int it = 0; it < 5; it++) run_st();
        double dt_st = (sil_now_sec() - tst0) / 5.0;

        float eo = 0.0f, edq = 0.0f, edkv = 0.0f;
        for (size_t i = 0; i < qsz; i++) {
            float a = fabsf(hO_fa[i] - hO_st[i]); if (a > eo) eo = a;
            float b = fabsf(hDQ_fa[i] - hDQ_st[i]); if (b > edq) edq = b;
        }
        for (size_t i = 0; i < kvsz; i++) {
            float a = fabsf(hDK_fa[i] - hDK_st[i]); if (a > edkv) edkv = a;
            float b = fabsf(hDV_fa[i] - hDV_st[i]); if (b > edkv) edkv = b;
        }
        printf("  [%s] %s| %.2f ms vs %.2f ms (%.2fx) | probs %.2f->%.2f MB | err=(%.6f,%.6f,%.6f)\n",
               (!c->device_removed && eo < 1e-4f && edq < 1e-4f && edkv < 1e-4f) ? "PASS" : "FAIL",
               label, dt_fa * 1000.0, dt_st * 1000.0, (dt_fa > 0.0) ? (dt_st / dt_fa) : 0.0,
               (double)psz * 4.0 / (1024.0 * 1024.0), (double)lsz * 4.0 / (1024.0 * 1024.0), eo, edq, edkv);
        d3d12_train_free_buf(&dQ); d3d12_train_free_buf(&dK); d3d12_train_free_buf(&dV); d3d12_train_free_buf(&dO); d3d12_train_free_buf(&dDO);
        d3d12_train_free_buf(&dLse); d3d12_train_free_buf(&dD); d3d12_train_free_buf(&dDQ); d3d12_train_free_buf(&dDK); d3d12_train_free_buf(&dDV); d3d12_train_free_buf(&dP);
        free(hQ); free(hK); free(hV); free(hDO);
        free(hO_fa); free(hDQ_fa); free(hDK_fa); free(hDV_fa);
        free(hO_st); free(hDQ_st); free(hDK_st); free(hDV_st);
    };

    if (c->pso_attn_fwd_tile64 && c->pso_attn_dq_tile64 && c->pso_attn_dkv_tile64 &&
        c->pso_attn_fwd_64 && c->pso_attn_dq_64 && c->pso_attn_dkv_64) {
        bench_fa_vs_std("GCN 1.1 FlashAttn LDS S=256", 4, 256, 8, 4, 64,
                        c->pso_attn_fwd_tile64, c->pso_attn_dq_tile64, c->pso_attn_dkv_tile64,
                        c->pso_attn_fwd_64, c->pso_attn_dq_64, c->pso_attn_dkv_64, 1u);
    }
    if (c->pso_attn_fwd_tile32 && c->pso_attn_dq_tile32 && c->pso_attn_dkv_tile32 &&
        c->pso_attn_fwd && c->pso_attn_dq && c->pso_attn_dkv) {
        bench_fa_vs_std("GCN 1.1 FlashAttn LDS hd32 S=256", 2, 256, 14, 2, 32,
                        c->pso_attn_fwd_tile32, c->pso_attn_dq_tile32, c->pso_attn_dkv_tile32,
                        c->pso_attn_fwd, c->pso_attn_dq, c->pso_attn_dkv, 64u);
    }
    return 0;
}
