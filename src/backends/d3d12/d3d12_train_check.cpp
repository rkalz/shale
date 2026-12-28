#include "backends/d3d12/d3d12_train_internal.hpp"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int check_sgemm_and_muon(D3d12TrainCtx* c,
                                float* out_err, float* out_err_nt, float* out_err_tn,
                                float* out_err_tn_b1, float* out_err_128x64, float* out_orth_err) {
    const uint32_t M = 512, N = 512, K = 512;
    size_t bytes = (size_t)M * N * sizeof(float);
    float* hA = (float*)malloc(bytes);
    float* hB = (float*)malloc(bytes);
    float* hC = (float*)malloc(bytes);
    for (uint32_t i = 0; i < M * K; i++) hA[i] = ((float)((i * 37) % 19) - 9.0f) * 0.05f;
    for (uint32_t i = 0; i < K * N; i++) hB[i] = ((float)((i * 53) % 17) - 8.0f) * 0.05f;

    TrainBuf dA, dB, dC;
    d3d12_train_alloc_buf(c, bytes, &dA);
    d3d12_train_alloc_buf(c, bytes, &dB);
    d3d12_train_alloc_buf(c, bytes, &dC);
    d3d12_train_upload_bytes(c, hA, bytes, &dA);
    d3d12_train_upload_bytes(c, hB, bytes, &dB);

    c->alloc->Reset();
    c->list->Reset(c->alloc, nullptr);
    c->list->SetComputeRootSignature(c->rs);
    d3d12_train_dispatch_sgemm(c, 0, 0, M, N, K, &dA, &dB, &dC, 1.0f, 0.0f);
    d3d12_train_sync_submit(c);

    double t0 = sil_now_sec();
    for (int it = 0; it < 10; it++) {
        c->alloc->Reset();
        c->list->Reset(c->alloc, nullptr);
        c->list->SetComputeRootSignature(c->rs);
        d3d12_train_dispatch_sgemm(c, 0, 0, M, N, K, &dA, &dB, &dC, 1.0f, 0.0f);
        d3d12_train_sync_submit(c);
    }
    double dt = (sil_now_sec() - t0) / 10.0;
    double gflops = (2.0 * (double)M * (double)N * (double)K) / (dt * 1e9);

    d3d12_train_readback_bytes(c, &dC, bytes, hC);
    float max_err = 0.0f;
    for (uint32_t r = 0; r < 16; r++) {
        for (uint32_t col = 0; col < 16; col++) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; k++) ref += hA[r * K + k] * hB[k * N + col];
            float err = fabsf(hC[r * N + col] - ref);
            if (err > max_err) max_err = err;
        }
    }
    printf("  [%s] GCN 1.1 SGEMM 512x512 | %.2f GFLOP/s (%.2f ms) | max_err=%.6f\n",
           (!c->device_removed && max_err < 1e-3f) ? "PASS" : "FAIL", gflops, dt * 1000.0, max_err);
    d3d12_train_free_buf(&dA); d3d12_train_free_buf(&dB); d3d12_train_free_buf(&dC);
    free(hA); free(hB); free(hC);

    /* Verify NT and TN 128x128 SGEMM paths */
    const uint32_t MV = 1024, NV = 512, KV = 512;
    size_t bytes_a = (size_t)MV * KV * sizeof(float), bytes_b = (size_t)KV * NV * sizeof(float), bytes_c = (size_t)MV * NV * sizeof(float);
    float* hAV = (float*)malloc(bytes_a); float* hBV = (float*)malloc(bytes_b); float* hCV = (float*)malloc(bytes_c);
    for (uint32_t i = 0; i < MV * KV; i++) hAV[i] = ((float)((i * 37) % 19) - 9.0f) * 0.05f;
    for (uint32_t i = 0; i < KV * NV; i++) hBV[i] = ((float)((i * 53) % 17) - 8.0f) * 0.05f;
    TrainBuf dAV, dBV, dCV;
    d3d12_train_alloc_buf(c, bytes_a, &dAV); d3d12_train_alloc_buf(c, bytes_b, &dBV); d3d12_train_alloc_buf(c, bytes_c, &dCV);
    d3d12_train_upload_bytes(c, hAV, bytes_a, &dAV); d3d12_train_upload_bytes(c, hBV, bytes_b, &dBV);
    float max_err_nt = 0.0f, max_err_tn = 0.0f;
    c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
    d3d12_train_dispatch_sgemm(c, 0, 1, MV, NV, KV, &dAV, &dBV, &dCV, 1.0f, 0.0f); d3d12_train_sync_submit(c);
    d3d12_train_readback_bytes(c, &dCV, bytes_c, hCV);
    for (uint32_t r = 0; r < 16; r++) for (uint32_t col = 0; col < 16; col++) {
        float ref = 0.0f; for (uint32_t k = 0; k < KV; k++) ref += hAV[r * KV + k] * hBV[col * KV + k];
        float err = fabsf(hCV[r * NV + col] - ref); if (err > max_err_nt) max_err_nt = err;
    }
    c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
    d3d12_train_dispatch_sgemm(c, 1, 0, MV, NV, KV, &dAV, &dBV, &dCV, 1.0f, 0.0f); d3d12_train_sync_submit(c);
    d3d12_train_readback_bytes(c, &dCV, bytes_c, hCV);
    for (uint32_t r = 0; r < 16; r++) for (uint32_t col = 0; col < 16; col++) {
        float ref = 0.0f; for (uint32_t k = 0; k < KV; k++) ref += hAV[k * MV + r] * hBV[k * NV + col];
        float err = fabsf(hCV[r * NV + col] - ref); if (err > max_err_tn) max_err_tn = err;
    }
    printf("  [%s] GCN 1.1 SGEMM NT/TN 1024x512 | max_err_nt=%.6f max_err_tn=%.6f\n",
           (!c->device_removed && max_err_nt < 1e-3f && max_err_tn < 1e-3f) ? "PASS" : "FAIL", max_err_nt, max_err_tn);
    d3d12_train_free_buf(&dAV); d3d12_train_free_buf(&dBV); d3d12_train_free_buf(&dCV);
    free(hAV); free(hBV); free(hCV);

    /* Verify NT 512x448x448 with fused D_res */
    float max_err_dres = 0.0f;
    {
        const uint32_t MD = 512, ND = 448, KD = 448;
        size_t bA = (size_t)MD * KD * 4u, bB = (size_t)ND * KD * 4u, bCD = (size_t)MD * ND * 4u;
        float* hAD = (float*)malloc(bA); float* hBD = (float*)malloc(bB);
        float* hDD = (float*)malloc(bCD); float* hCD = (float*)malloc(bCD);
        for (uint32_t i = 0; i < MD * KD; i++) hAD[i] = ((float)((i * 31) % 17) - 8.0f) * 0.05f;
        for (uint32_t i = 0; i < ND * KD; i++) hBD[i] = ((float)((i * 47) % 19) - 9.0f) * 0.05f;
        for (uint32_t i = 0; i < MD * ND; i++) hDD[i] = ((float)((i * 13) % 23) - 11.0f) * 0.1f;
        TrainBuf dAD, dBD, dDD, dCD;
        d3d12_train_alloc_buf(c, bA, &dAD); d3d12_train_alloc_buf(c, bB, &dBD); d3d12_train_alloc_buf(c, bCD, &dDD); d3d12_train_alloc_buf(c, bCD, &dCD);
        d3d12_train_upload_bytes(c, hAD, bA, &dAD); d3d12_train_upload_bytes(c, hBD, bB, &dBD); d3d12_train_upload_bytes(c, hDD, bCD, &dDD);
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        d3d12_train_dispatch_sgemm_ex(c, 0, 1, MD, ND, KD, &dAD, &dBD, &dCD, 1.0f, 1.0f, true, &dDD);
        d3d12_train_sync_submit(c);
        d3d12_train_readback_bytes(c, &dCD, bCD, hCD);
        for (uint32_t r = 0; r < 16; r++) for (uint32_t col = 0; col < 16; col++) {
            float ref = hDD[r * ND + col];
            for (uint32_t k = 0; k < KD; k++) ref += hAD[r * KD + k] * hBD[col * KD + k];
            float err = fabsf(hCD[r * ND + col] - ref);
            if (err > max_err_dres) max_err_dres = err;
        }
        d3d12_train_free_buf(&dAD); d3d12_train_free_buf(&dBD); d3d12_train_free_buf(&dDD); d3d12_train_free_buf(&dCD);
        free(hAD); free(hBD); free(hDD); free(hCD);
    }
    printf("  [%s] GCN 1.1 SGEMM NT+D_res 512x448| max_err=%.6f\n",
           (!c->device_removed && max_err_dres < 1e-3f) ? "PASS" : "FAIL", max_err_dres);

    /* Verify TN 4096x160x512 with beta=1.0f */
    float max_err_tn_b1 = 0.0f;
    {
        const uint32_t MT = 4096, NT = 160, KT = 512;
        float* hAT = (float*)malloc((size_t)KT * MT * sizeof(float));
        float* hBT = (float*)malloc((size_t)KT * NT * sizeof(float));
        float* hCT = (float*)malloc((size_t)MT * NT * sizeof(float));
        for (size_t i = 0; i < (size_t)KT * MT; i++) hAT[i] = ((float)((i * 29) % 13) - 6.0f) * 0.03f;
        for (size_t i = 0; i < (size_t)KT * NT; i++) hBT[i] = ((float)((i * 41) % 11) - 5.0f) * 0.03f;
        for (size_t i = 0; i < (size_t)MT * NT; i++) hCT[i] = 0.25f;
        TrainBuf dAT, dBT, dCT;
        d3d12_train_alloc_buf(c, (size_t)KT * MT * 4u, &dAT);
        d3d12_train_alloc_buf(c, (size_t)KT * NT * 4u, &dBT);
        d3d12_train_alloc_buf(c, (size_t)MT * NT * 4u, &dCT);
        d3d12_train_upload_bytes(c, hAT, (size_t)KT * MT * 4u, &dAT);
        d3d12_train_upload_bytes(c, hBT, (size_t)KT * NT * 4u, &dBT);
        d3d12_train_upload_bytes(c, hCT, (size_t)MT * NT * 4u, &dCT);
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        d3d12_train_dispatch_sgemm(c, 1, 0, MT, NT, KT, &dAT, &dBT, &dCT, 1.0f, 1.0f); d3d12_train_sync_submit(c);
        d3d12_train_readback_bytes(c, &dCT, (size_t)MT * NT * 4u, hCT);
        uint32_t chk_cols[4] = { 0, 127, 128, 159 };
        for (uint32_t r = 0; r < 4; r++) for (int ci = 0; ci < 4; ci++) {
            uint32_t col = chk_cols[ci];
            float ref = 0.25f;
            for (uint32_t k = 0; k < KT; k++) ref += hAT[(size_t)k * MT + r] * hBT[(size_t)k * NT + col];
            float err = fabsf(hCT[(size_t)r * NT + col] - ref);
            if (err > max_err_tn_b1) max_err_tn_b1 = err;
        }
        d3d12_train_free_buf(&dAT); d3d12_train_free_buf(&dBT); d3d12_train_free_buf(&dCT);
        free(hAT); free(hBT); free(hCT);
    }
    printf("  [%s] GCN 1.1 SGEMM TN 4096x160 b1| max_err=%.6f\n",
           (!c->device_removed && max_err_tn_b1 < 1e-3f) ? "PASS" : "FAIL", max_err_tn_b1);

    *out_err = max_err;
    *out_err_nt = max_err_nt;
    *out_err_tn = max_err_tn;
    *out_err_tn_b1 = max_err_tn_b1;
    *out_err_128x64 = 0.0f;
    *out_orth_err = 0.0f;
    return 0;
}

static void check_muon_and_tiles(D3d12TrainCtx* c, float* out_orth_err, float* out_err_128x64) {
    /* Benchmark 1024x1024 SGEMM */
    const uint32_t M2 = 1024;
    size_t bytes2 = (size_t)M2 * M2 * sizeof(float);
    TrainBuf dA2, dB2, dC2;
    d3d12_train_alloc_buf(c, bytes2, &dA2); d3d12_train_alloc_buf(c, bytes2, &dB2); d3d12_train_alloc_buf(c, bytes2, &dC2);
    c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
    d3d12_train_dispatch_sgemm(c, 0, 0, M2, M2, M2, &dA2, &dB2, &dC2, 1.0f, 0.0f); d3d12_train_sync_submit(c);
    double t2 = sil_now_sec();
    for (int it = 0; it < 5; it++) {
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        d3d12_train_dispatch_sgemm(c, 0, 0, M2, M2, M2, &dA2, &dB2, &dC2, 1.0f, 0.0f); d3d12_train_sync_submit(c);
    }
    double dt2 = (sil_now_sec() - t2) / 5.0;
    double gflops2 = (2.0 * (double)M2 * (double)M2 * (double)M2) / (dt2 * 1e9);
    printf("  [%s] GCN 1.1 SGEMM 1024x1024| %.2f GFLOP/s (%.2f ms)\n",
           !c->device_removed ? "PASS" : "FAIL", gflops2, dt2 * 1000.0);
    for (int mode = 0; mode < 2; mode++) {
        int ta = (mode == 1), tb = (mode == 0);
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        d3d12_train_dispatch_sgemm(c, ta, tb, M2, M2, M2, &dA2, &dB2, &dC2, 1.0f, 0.0f); d3d12_train_sync_submit(c);
        double tm = sil_now_sec();
        for (int it = 0; it < 5; it++) {
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            d3d12_train_dispatch_sgemm(c, ta, tb, M2, M2, M2, &dA2, &dB2, &dC2, 1.0f, 0.0f); d3d12_train_sync_submit(c);
        }
        double dtm = (sil_now_sec() - tm) / 5.0;
        double gf = (2.0 * (double)M2 * (double)M2 * (double)M2) / (dtm * 1e9);
        printf("  [%s] GCN 1.1 SGEMM %s 1024x1024| %.2f GFLOP/s (%.2f ms)\n",
               !c->device_removed ? "PASS" : "FAIL", (mode == 0) ? "NT" : "TN", gf, dtm * 1000.0);
    }
    d3d12_train_free_buf(&dA2); d3d12_train_free_buf(&dB2); d3d12_train_free_buf(&dC2);
    printf("  [INFO] Hybrid CPU+GPU UMA L0 Trainer | Ready (Jaguar 5T + GCN 1.1 Split)\n");

    /* Verify Muon NS5 against FP64 reference */
    float max_orth_err = 0.0f;
    {
        const uint32_t ms[2] = { 64u, 128u }, ns[2] = { 64u, 64u };
        TrainBuf dW, dG, dM, dX, dX2, dA, dA2, dB, dPar, dInv;
        d3d12_train_alloc_buf(c, 128u * 64u * 4u, &dW); d3d12_train_alloc_buf(c, 128u * 64u * 4u, &dG);
        d3d12_train_alloc_buf(c, 128u * 64u * 4u, &dM); d3d12_train_alloc_buf(c, 128u * 64u * 4u, &dX);
        d3d12_train_alloc_buf(c, 128u * 64u * 4u, &dX2); d3d12_train_alloc_buf(c, 64u * 64u * 4u, &dA);
        d3d12_train_alloc_buf(c, 64u * 64u * 4u, &dA2); d3d12_train_alloc_buf(c, 64u * 64u * 4u, &dB);
        d3d12_train_alloc_buf(c, 64u, &dPar); d3d12_train_alloc_buf(c, 64u, &dInv);
        uint32_t mrng = 0x12345678u;
        for (int si = 0; si < 2; si++) {
            uint32_t mm = ms[si], nn = ns[si], elems = mm * nn, gdim = (mm <= nn) ? mm : nn;
            float* hG = (float*)malloc(elems * 4u);
            float* hX = (float*)malloc(elems * 4u);
            double* rX = (double*)malloc(elems * sizeof(double));
            double* rX2 = (double*)malloc(elems * sizeof(double));
            double* rA = (double*)malloc((size_t)gdim * gdim * sizeof(double));
            double* rA2 = (double*)malloc((size_t)gdim * gdim * sizeof(double));
            double* rB = (double*)malloc((size_t)gdim * gdim * sizeof(double));
            double ss = 0.0;
            for (uint32_t i = 0; i < elems; i++) {
                mrng ^= mrng << 13; mrng ^= mrng >> 17; mrng ^= mrng << 5;
                hG[i] = ((float)(mrng & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
                rX[i] = (double)hG[i];
                ss += rX[i] * rX[i];
            }
            double inv_r = 1.0 / (sqrt(ss) + 1e-7);
            for (uint32_t i = 0; i < elems; i++) rX[i] *= inv_r;
            d3d12_train_upload_bytes(c, hG, elems * 4u, &dG);
            float* hZ = (float*)calloc(elems, 4u);
            d3d12_train_upload_bytes(c, hZ, elems * 4u, &dM);
            free(hZ);
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            {
                TrainRC rc = {}; rc.p0 = elems; rc.f0 = 0.0f;
                c->list->SetPipelineState(c->pso_muon_prep);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, dG.va);
                c->list->SetComputeRootUnorderedAccessView(5, dM.va);
                c->list->SetComputeRootUnorderedAccessView(6, dX.va);
                c->list->Dispatch((elems + 63u) / 64u, 1, 1);
                d3d12_train_uav_barrier(c, dX.res);
            }
            {
                uint32_t ng = (elems >= 65536u) ? 8u : ((elems >= 16384u) ? 4u : 1u);
                TrainRC rc = {}; rc.p0 = elems; rc.p1 = ng;
                c->list->SetPipelineState(c->pso_muon_frob_part);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, dX.va);
                c->list->SetComputeRootUnorderedAccessView(5, dPar.va);
                c->list->Dispatch(ng, 1, 1);
                d3d12_train_uav_barrier(c, dPar.res);
                rc.p0 = ng;
                c->list->SetPipelineState(c->pso_muon_frob_inv);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, dPar.va);
                c->list->SetComputeRootUnorderedAccessView(5, dInv.va);
                c->list->Dispatch(1, 1, 1);
                d3d12_train_uav_barrier(c, dInv.res);
                rc.p0 = elems;
                c->list->SetPipelineState(c->pso_muon_scale);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, dInv.va);
                c->list->SetComputeRootUnorderedAccessView(5, dX.va);
                c->list->Dispatch((elems + 63u) / 64u, 1, 1);
                d3d12_train_uav_barrier(c, dX.res);
            }
            const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
            for (int it = 0; it < 5; it++) {
                if (mm <= nn) {
                    d3d12_train_dispatch_sgemm(c, 0, 1, mm, mm, nn, &dX, &dX, &dA, 1.0f, 0.0f);
                    d3d12_train_dispatch_sgemm(c, 0, 0, mm, mm, mm, &dA, &dA, &dA2, 1.0f, 0.0f);
                } else {
                    d3d12_train_dispatch_sgemm(c, 1, 0, nn, nn, mm, &dX, &dX, &dA, 1.0f, 0.0f);
                    d3d12_train_dispatch_sgemm(c, 0, 0, nn, nn, nn, &dA, &dA, &dA2, 1.0f, 0.0f);
                }
                {
                    TrainRC rc = {}; rc.p0 = gdim * gdim; rc.p1 = 0u; rc.f0 = ns_b; rc.f1 = ns_c;
                    c->list->SetPipelineState(c->pso_muon_axpby);
                    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                    c->list->SetComputeRootShaderResourceView(1, dA.va);
                    c->list->SetComputeRootShaderResourceView(2, dA2.va);
                    c->list->SetComputeRootUnorderedAccessView(5, dB.va);
                    c->list->Dispatch((rc.p0 + 63u) / 64u, 1, 1);
                    d3d12_train_uav_barrier(c, dB.res);
                }
                if (mm <= nn) d3d12_train_dispatch_sgemm(c, 0, 0, mm, nn, mm, &dB, &dX, &dX2, 1.0f, 0.0f);
                else          d3d12_train_dispatch_sgemm(c, 0, 0, mm, nn, nn, &dX, &dB, &dX2, 1.0f, 0.0f);
                {
                    TrainRC rc = {}; rc.p0 = elems; rc.p1 = 1u; rc.f0 = ns_a; rc.f1 = 1.0f;
                    c->list->SetPipelineState(c->pso_muon_axpby);
                    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                    c->list->SetComputeRootShaderResourceView(2, dX2.va);
                    c->list->SetComputeRootUnorderedAccessView(5, dX.va);
                    c->list->Dispatch((elems + 63u) / 64u, 1, 1);
                    d3d12_train_uav_barrier(c, dX.res);
                }
                for (uint32_t i = 0; i < gdim; i++) for (uint32_t j = 0; j < gdim; j++) {
                    double s = 0.0;
                    if (mm <= nn) for (uint32_t k = 0; k < nn; k++) s += rX[i * nn + k] * rX[j * nn + k];
                    else          for (uint32_t k = 0; k < mm; k++) s += rX[k * nn + i] * rX[k * nn + j];
                    rA[i * gdim + j] = s;
                }
                for (uint32_t i = 0; i < gdim; i++) for (uint32_t j = 0; j < gdim; j++) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < gdim; k++) s += rA[i * gdim + k] * rA[k * gdim + j];
                    rA2[i * gdim + j] = s;
                    rB[i * gdim + j] = (double)ns_b * rA[i * gdim + j] + (double)ns_c * s;
                }
                if (mm <= nn) {
                    for (uint32_t i = 0; i < mm; i++) for (uint32_t j = 0; j < nn; j++) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < mm; k++) s += rB[i * mm + k] * rX[k * nn + j];
                        rX2[i * nn + j] = s;
                    }
                } else {
                    for (uint32_t i = 0; i < mm; i++) for (uint32_t j = 0; j < nn; j++) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < nn; k++) s += rX[i * nn + k] * rB[k * nn + j];
                        rX2[i * nn + j] = s;
                    }
                }
                for (uint32_t i = 0; i < elems; i++) rX[i] = (double)ns_a * rX[i] + rX2[i];
            }
            d3d12_train_sync_submit(c);
            d3d12_train_readback_bytes(c, &dX, elems * 4u, hX);
            for (uint32_t i = 0; i < elems; i++) {
                float e = fabsf(hX[i] - (float)rX[i]);
                if (e > max_orth_err) max_orth_err = e;
            }
            free(hG); free(hX); free(rX); free(rX2); free(rA); free(rA2); free(rB);
        }
        d3d12_train_free_buf(&dW); d3d12_train_free_buf(&dG); d3d12_train_free_buf(&dM); d3d12_train_free_buf(&dX); d3d12_train_free_buf(&dX2);
        d3d12_train_free_buf(&dA); d3d12_train_free_buf(&dA2); d3d12_train_free_buf(&dB); d3d12_train_free_buf(&dPar); d3d12_train_free_buf(&dInv);
    }
    printf("  [%s] GCN 1.1 Muon NS5 vs FP64| max_err=%.6f (<1e-3) | ts_freq=%llu Hz\n",
           (!c->device_removed && max_orth_err < 1e-3f && c->ts_freq > 0) ? "PASS" : "FAIL",
           max_orth_err, (unsigned long long)c->ts_freq);
    *out_orth_err = max_orth_err;

    /* Verify 128x64 NN, NT+D_res, TN and run A/B tile benchmarks */
    float max_err_128x64 = 0.0f;
    if (c->pso_sgemm_nn_128x64 && c->pso_sgemm_nt_128x64 && c->pso_sgemm_tn_128x64) {
        const uint32_t M64 = 512, N64 = 448, K64 = 448;
        size_t bA = (size_t)M64 * K64 * 4u, bB = (size_t)K64 * N64 * 4u, bCD = (size_t)M64 * N64 * 4u;
        float* hA64 = (float*)malloc(bA); float* hB64 = (float*)malloc(bB);
        float* hD64 = (float*)malloc(bCD); float* hC64 = (float*)malloc(bCD);
        for (uint32_t i = 0; i < M64 * K64; i++) hA64[i] = ((float)((i * 31) % 17) - 8.0f) * 0.04f;
        for (uint32_t i = 0; i < K64 * N64; i++) hB64[i] = ((float)((i * 43) % 19) - 9.0f) * 0.04f;
        for (uint32_t i = 0; i < M64 * N64; i++) hD64[i] = ((float)((i * 17) % 23) - 11.0f) * 0.08f;
        TrainBuf dA64, dB64, dD64, dC64;
        d3d12_train_alloc_buf(c, bA, &dA64); d3d12_train_alloc_buf(c, bB, &dB64);
        d3d12_train_alloc_buf(c, bCD, &dD64); d3d12_train_alloc_buf(c, bCD, &dC64);
        d3d12_train_upload_bytes(c, hA64, bA, &dA64); d3d12_train_upload_bytes(c, hB64, bB, &dB64); d3d12_train_upload_bytes(c, hD64, bCD, &dD64);

        const uint32_t chk_r[4] = { 0u, 1u, 447u, 511u };
        const uint32_t chk_c[4] = { 0u, 1u, 127u, 447u };
        TrainRC rc = {}; rc.p0 = M64; rc.p1 = N64; rc.p2 = K64; rc.f0 = 1.0f;

        rc.p4 = 0u; rc.f1 = 0.0f;
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        c->list->SetPipelineState(c->pso_sgemm_nn_128x64);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, dA64.va);
        c->list->SetComputeRootShaderResourceView(2, dB64.va);
        c->list->SetComputeRootUnorderedAccessView(5, dC64.va);
        c->list->Dispatch((N64 + 63u) / 64u, (M64 + 127u) / 128u, 1u);
        d3d12_train_sync_submit(c);
        d3d12_train_readback_bytes(c, &dC64, bCD, hC64);
        for (int ri = 0; ri < 4; ri++) for (int ci = 0; ci < 4; ci++) {
            uint32_t r = chk_r[ri], col = chk_c[ci];
            float ref = 0.0f;
            for (uint32_t k = 0; k < K64; k++) ref += hA64[r * K64 + k] * hB64[k * N64 + col];
            float e = fabsf(hC64[r * N64 + col] - ref);
            if (e > max_err_128x64) max_err_128x64 = e;
        }

        rc.p4 = 1u; rc.f1 = 1.0f;
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        c->list->SetPipelineState(c->pso_sgemm_nt_128x64);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, dA64.va);
        c->list->SetComputeRootShaderResourceView(2, dB64.va);
        c->list->SetComputeRootShaderResourceView(3, dD64.va);
        c->list->SetComputeRootUnorderedAccessView(5, dC64.va);
        c->list->Dispatch((N64 + 63u) / 64u, (M64 + 127u) / 128u, 1u);
        d3d12_train_sync_submit(c);
        d3d12_train_readback_bytes(c, &dC64, bCD, hC64);
        for (int ri = 0; ri < 4; ri++) for (int ci = 0; ci < 4; ci++) {
            uint32_t r = chk_r[ri], col = chk_c[ci];
            float ref = hD64[r * N64 + col];
            for (uint32_t k = 0; k < K64; k++) ref += hA64[r * K64 + k] * hB64[col * K64 + k];
            float e = fabsf(hC64[r * N64 + col] - ref);
            if (e > max_err_128x64) max_err_128x64 = e;
        }

        rc.p4 = 0u; rc.f1 = 0.0f;
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        c->list->SetPipelineState(c->pso_sgemm_tn_128x64);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, dA64.va);
        c->list->SetComputeRootShaderResourceView(2, dB64.va);
        c->list->SetComputeRootUnorderedAccessView(5, dC64.va);
        c->list->Dispatch((N64 + 63u) / 64u, (M64 + 127u) / 128u, 1u);
        d3d12_train_sync_submit(c);
        d3d12_train_readback_bytes(c, &dC64, bCD, hC64);
        for (int ri = 0; ri < 4; ri++) for (int ci = 0; ci < 4; ci++) {
            uint32_t r = chk_r[ri], col = chk_c[ci];
            float ref = 0.0f;
            for (uint32_t k = 0; k < K64; k++) ref += hA64[k * M64 + r] * hB64[k * N64 + col];
            float e = fabsf(hC64[r * N64 + col] - ref);
            if (e > max_err_128x64) max_err_128x64 = e;
        }
        printf("  [%s] GCN 1.1 SGEMM 128x64 NN/NT+Dres/TN| max_err=%.6f\n",
               (!c->device_removed && max_err_128x64 < 1e-3f) ? "PASS" : "FAIL", max_err_128x64);
        d3d12_train_free_buf(&dA64); d3d12_train_free_buf(&dB64); d3d12_train_free_buf(&dD64); d3d12_train_free_buf(&dC64);
        free(hA64); free(hB64); free(hD64); free(hC64);

        struct AbShape { const char* tag; int ta, tb; uint32_t m, n, k; };
        const AbShape ab_shapes[6] = {
            { "NT 512x448x1152",   0, 1,  512u,  448u, 1152u },
            { "NT 512x1152x448",   0, 1,  512u, 1152u,  448u },
            { "NN 512x448x1152",   0, 0,  512u,  448u, 1152u },
            { "TN 1152x448x512",   1, 0, 1152u,  448u,  512u },
            { "NT 1024x1024x1024", 0, 1, 1024u, 1024u, 1024u },
            { "TN 448x448x512",    1, 0,  448u,  448u,  512u },
        };
        TrainBuf abA, abB, abC;
        d3d12_train_alloc_buf(c, 1024u * 1024u * 4u, &abA);
        d3d12_train_alloc_buf(c, 1024u * 1024u * 4u, &abB);
        d3d12_train_alloc_buf(c, 1024u * 1024u * 4u, &abC);
        for (int si = 0; si < 6; si++) {
            const AbShape& s = ab_shapes[si];
            double gf[3] = {}, ms[3] = {};
            ID3D12PipelineState* psos3[3] = {
                s.ta ? c->pso_sgemm_tn_128    : (s.tb ? c->pso_sgemm_nt_128    : c->pso_sgemm_nn_128),
                s.ta ? c->pso_sgemm_tn_128x64 : (s.tb ? c->pso_sgemm_nt_128x64 : c->pso_sgemm_nn_128x64),
                s.ta ? c->pso_sgemm_tn        : (s.tb ? c->pso_sgemm_nt        : c->pso_sgemm_nn),
            };
            const uint32_t gx[3] = { (s.n + 127u) / 128u, (s.n + 63u) / 64u, (s.n + 63u) / 64u };
            const uint32_t gy[3] = { (s.m + 127u) / 128u, (s.m + 127u) / 128u, (s.m + 63u) / 64u };
            TrainRC abrc = {}; abrc.p0 = s.m; abrc.p1 = s.n; abrc.p2 = s.k; abrc.f0 = 1.0f; abrc.f1 = 0.0f;
            for (int k = 0; k < 3; k++) {
                c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
                c->list->SetPipelineState(psos3[k]);
                c->list->SetComputeRoot32BitConstants(0, 8, &abrc, 0);
                c->list->SetComputeRootShaderResourceView(1, abA.va);
                c->list->SetComputeRootShaderResourceView(2, abB.va);
                c->list->SetComputeRootUnorderedAccessView(5, abC.va);
                c->list->Dispatch(gx[k], gy[k], 1u);
                d3d12_train_sync_submit(c);
                double ta0 = sil_now_sec();
                for (int it = 0; it < 5; it++) {
                    c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
                    c->list->SetPipelineState(psos3[k]);
                    c->list->SetComputeRoot32BitConstants(0, 8, &abrc, 0);
                    c->list->SetComputeRootShaderResourceView(1, abA.va);
                    c->list->SetComputeRootShaderResourceView(2, abB.va);
                    c->list->SetComputeRootUnorderedAccessView(5, abC.va);
                    c->list->Dispatch(gx[k], gy[k], 1u);
                    d3d12_train_sync_submit(c);
                }
                double dt_ab = (sil_now_sec() - ta0) / 5.0;
                ms[k] = dt_ab * 1000.0;
                gf[k] = (2.0 * (double)s.m * (double)s.n * (double)s.k) / (dt_ab * 1e9);
            }
            printf("  [INFO] SGEMM A/B %-17s | 128x128: %6.2f GF (%.2fms) | 128x64: %6.2f GF (%.2fms) | 64x64: %6.2f GF (%.2fms)\n",
                   s.tag, gf[0], ms[0], gf[1], ms[1], gf[2], ms[2]);
        }
        d3d12_train_free_buf(&abA); d3d12_train_free_buf(&abB); d3d12_train_free_buf(&abC);
    }
    *out_err_128x64 = max_err_128x64;
}

int d3d12_train_sanity_check(const char* kernel_dir) {
    D3d12TrainCtx* c = d3d12_train_create_ctx(kernel_dir);
    if (!c) {
        printf("[TRAIN-CHECK] D3D12 hardware device not available (App Mode?).\n");
        return 1;
    }
    printf("[TRAIN-CHECK] D3D12 Device: %s\n", c->dev_name);

    float max_err = 0.0f, max_err_nt = 0.0f, max_err_tn = 0.0f, max_err_tn_b1 = 0.0f;
    float max_err_128x64 = 0.0f, max_orth_err = 0.0f, max_err_att64 = 0.0f;

    check_sgemm_and_muon(c, &max_err, &max_err_nt, &max_err_tn, &max_err_tn_b1, &max_err_128x64, &max_orth_err);
    d3d12_train_check_attn(c, &max_err_att64);
    check_muon_and_tiles(c, &max_orth_err, &max_err_128x64);

    bool dev_ok = !c->device_removed;
    d3d12_train_free_ctx(c);
    return (dev_ok && max_err < 1e-3f && max_err_nt < 1e-3f && max_err_tn < 1e-3f && max_err_tn_b1 < 1e-3f && max_err_128x64 < 1e-3f && max_err_att64 < 1e-4f && max_orth_err < 1e-3f) ? 0 : 1;
}
