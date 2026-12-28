#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

extern "C" int vk_wmma_train_sanity_check(const char* spv_dir) {
    VkTrCtx ctx;
    if (!ctx.init(spv_dir)) {
        fprintf(stderr, "[VK-TRAIN-CHECK] Failed to initialize Vulkan WMMA trainer.\n");
        return -1;
    }
    int fails = 0;
    uint32_t rng = 0xCAFEBABEu;

    /* 0. WMMA 64x64 TN accum=1 check (768x768x4096) */
    {
        const uint32_t M = 768, N = 768, K = 4096;
        float* hA = (float*)malloc((size_t)K * M * 4);
        float* hB = (float*)malloc((size_t)K * N * 4);
        float* hC0 = (float*)malloc((size_t)M * N * 4);
        float* hC = (float*)malloc((size_t)M * N * 4);
        for (uint32_t i = 0; i < K * M; i++) hA[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < K * N; i++) hB[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < M * N; i++) hC0[i] = vk_rand_u(&rng, 0.5f);
        ctx.ensure_f16(&ctx.f16_A, (VkDeviceSize)K * M * 2ULL);
        ctx.ensure_f16(&ctx.f16_B, (VkDeviceSize)K * N * 2ULL);
        VkTBuf dA, dB, dC;
        ctx.alloc_buf(&dA, (VkDeviceSize)K * M * 4ULL);
        ctx.alloc_buf(&dB, (VkDeviceSize)K * N * 4ULL);
        ctx.alloc_buf(&dC, (VkDeviceSize)M * N * 4ULL);
        ctx.upload(&dA, hA, (VkDeviceSize)K * M * 4ULL);
        ctx.upload(&dB, hB, (VkDeviceSize)K * N * 4ULL);
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.cast_f16(&dA, &ctx.f16_A, K, M, K, M, false);
        ctx.cast_f16(&dB, &ctx.f16_B, K, N, K, N, false);
        ctx.bar();
        ctx.dispatch_wmma(2u, &ctx.f16_A, &ctx.f16_B, &dC, M, N, K, 1u, true, true);
        ctx.end_and_wait();
        /* Quick timing loop (20 iters) */
        double t0 = sil_now_sec();
        ctx.begin();
        for (int it = 0; it < 20; it++) {
            ctx.dispatch_wmma(2u, &ctx.f16_A, &ctx.f16_B, &dC, M, N, K, 0u, false, true);
        }
        ctx.bar();
        ctx.end_and_wait();
        double dt = sil_now_sec() - t0;
        double tflops = (20.0 * 2.0 * (double)M * (double)N * (double)K) / (dt * 1e12);
        /* Re-run accum=1 once for numerical verification */
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.dispatch_wmma(2u, &ctx.f16_A, &ctx.f16_B, &dC, M, N, K, 1u, true, true);
        ctx.end_and_wait();
        ctx.download(&dC, hC, (VkDeviceSize)M * N * 4ULL);
        float max_e = 0.0f;
        for (uint32_t s = 0; s < 64u; s++) {
            uint32_t r = (s * 73u + 11u) % M;
            uint32_t c = (s * 137u + 29u) % N;
            double acc = (double)hC0[r * N + c];
            for (uint32_t k = 0; k < K; k++) acc += (double)hA[k * M + r] * (double)hB[k * N + c];
            float e = fabsf(hC[r * N + c] - (float)acc);
            if (e > max_e) max_e = e;
        }
        int ok = (max_e < 0.05f && isfinite(max_e));
        if (!ok) fails++;
        printf("  [%s] VK WMMA 64x64 TN accum=1 768x768x4096 | %.2f TFLOP/s | max_err=%.5f\n",
               ok ? "PASS" : "FAIL", tflops, max_e);
        ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC);
        free(hA); free(hB); free(hC0); free(hC);
    }

    /* 1. Hardware WMMA FlashAttention-2 finite-difference check (dQ, dK, dV on hd=32/64/128) */
    for (int ci = 0; ci < 3; ci++) {
        const uint32_t B = 1, S = (ci == 0) ? 16u : 64u, nh = 4, n_kv = 2;
        const uint32_t hd = (ci == 0) ? 32u : ((ci == 1) ? 64u : 128u);
        uint32_t qsz = B * S * nh * hd, kvsz = B * S * n_kv * hd;
        float* hQ = (float*)malloc(qsz * 4); float* hK = (float*)malloc(kvsz * 4);
        float* hV = (float*)malloc(kvsz * 4); float* hdO = (float*)malloc(qsz * 4);
        float* hdQ = (float*)malloc(qsz * 4); float* hdK = (float*)malloc(kvsz * 4); float* hdV = (float*)malloc(kvsz * 4);
        for (uint32_t i = 0; i < qsz; i++) { hQ[i] = vk_rand_u(&rng, 0.5f); hdO[i] = vk_rand_u(&rng, 0.5f); }
        for (uint32_t i = 0; i < kvsz; i++) { hK[i] = vk_rand_u(&rng, 0.5f); hV[i] = vk_rand_u(&rng, 0.5f); }
        VkTBuf dQ, dK, dV, dO, dLse, ddO, ddQ, ddK, ddV, dD;
        ctx.alloc_buf(&dQ, qsz * 4); ctx.alloc_buf(&dK, kvsz * 4); ctx.alloc_buf(&dV, kvsz * 4);
        ctx.alloc_buf(&dO, qsz * 4); ctx.alloc_buf(&dLse, B * S * nh * 4);
        ctx.alloc_buf(&ddO, qsz * 4); ctx.alloc_buf(&ddQ, qsz * 4);
        ctx.alloc_buf(&ddK, kvsz * 4); ctx.alloc_buf(&ddV, kvsz * 4); ctx.alloc_buf(&dD, B * S * nh * 4);
        ctx.upload(&dQ, hQ, qsz * 4); ctx.upload(&dK, hK, kvsz * 4);
        ctx.upload(&dV, hV, kvsz * 4); ctx.upload(&ddO, hdO, qsz * 4);
        ctx.begin();
        ctx.attn_fwd(&dQ, &dK, &dV, &dO, &dLse, B, S, nh, n_kv, hd);
        ctx.attn_pre_d(&dO, &ddO, &dD, B * S * nh, hd);
        ctx.attn_bwd_dq(&dQ, &dK, &dV, &dO, &ddO, &dLse, &ddQ, &dD, B, S, nh, n_kv, hd, false);
        ctx.attn_bwd_dkv(&dQ, &dK, &dV, &ddO, &dLse, &dD, &ddK, &ddV, B, S, nh, n_kv, hd, false);
        ctx.bar();
        ctx.end_and_wait();
        ctx.download(&ddQ, hdQ, qsz * 4);
        ctx.download(&ddK, hdK, kvsz * 4);
        ctx.download(&ddV, hdV, kvsz * 4);

        auto loss_fn = [&](const float* Qp, const float* Kp, const float* Vp) -> double {
            double tot = 0.0; float inv = 1.0f / sqrtf((float)hd);
            for (uint32_t h = 0; h < nh; h++) {
                uint32_t kvh = h / (nh / n_kv);
                for (uint32_t qp = 0; qp < S; qp++) {
                    float sc[64]; float mx = -1e30f;
                    for (uint32_t t = 0; t <= qp; t++) {
                        float dp = 0.0f;
                        for (uint32_t i = 0; i < hd; i++) dp += Qp[(qp * nh + h) * hd + i] * Kp[(t * n_kv + kvh) * hd + i];
                        sc[t] = dp * inv; if (sc[t] > mx) mx = sc[t];
                    }
                    float se = 0.0f;
                    for (uint32_t t = 0; t <= qp; t++) { sc[t] = expf(sc[t] - mx); se += sc[t]; }
                    for (uint32_t i = 0; i < hd; i++) {
                        float ov = 0.0f;
                        for (uint32_t t = 0; t <= qp; t++) ov += (sc[t] / se) * Vp[(t * n_kv + kvh) * hd + i];
                        tot += (double)ov * hdO[(qp * nh + h) * hd + i];
                    }
                }
            }
            return tot;
        };
        float eps = 1e-3f;
        uint32_t iq = ((ci == 0 ? 7u : 39u) * nh + 1u) * hd + 5u;
        uint32_t ik = ((ci == 0 ? 4u : 21u) * n_kv + 0u) * hd + 9u;
        float oq = hQ[iq]; hQ[iq] = oq + eps; double lp = loss_fn(hQ, hK, hV); hQ[iq] = oq - eps; double lm = loss_fn(hQ, hK, hV); hQ[iq] = oq;
        float fdq = (float)((lp - lm) / (2.0 * eps)), eq = fabsf(hdQ[iq] - fdq);
        float ok_v = hK[ik]; hK[ik] = ok_v + eps; lp = loss_fn(hQ, hK, hV); hK[ik] = ok_v - eps; lm = loss_fn(hQ, hK, hV); hK[ik] = ok_v;
        float fdk = (float)((lp - lm) / (2.0 * eps)), ek = fabsf(hdK[ik] - fdk);
        float ov = hV[ik]; hV[ik] = ov + eps; lp = loss_fn(hQ, hK, hV); hV[ik] = ov - eps; lm = loss_fn(hQ, hK, hV); hV[ik] = ov;
        float fdv = (float)((lp - lm) / (2.0 * eps)), ev = fabsf(hdV[ik] - fdv);
        int ok = (eq <= 5e-3f && ek <= 5e-3f && ev <= 5e-3f);
        if (!ok) fails++;
        printf("  [%s] VK WMMA FlashAttn S=%2u hd=%2u | dQ_e=%.5f dK_e=%.5f dV_e=%.5f\n",
               ok ? "PASS" : "FAIL", S, hd, eq, ek, ev);
        ctx.free_buf(&dQ); ctx.free_buf(&dK); ctx.free_buf(&dV); ctx.free_buf(&dO); ctx.free_buf(&dLse);
        ctx.free_buf(&ddO); ctx.free_buf(&ddQ); ctx.free_buf(&ddK); ctx.free_buf(&ddV); ctx.free_buf(&dD);
        free(hQ); free(hK); free(hV); free(hdO); free(hdQ); free(hdK); free(hdV);
    }

    /* 2. Polar Express 5-step WMMA orthogonalization check (64x128) */
    {
        const uint32_t M = 64, N = 128;
        ctx.ensure_f16(&ctx.f16_A, (VkDeviceSize)M * N * 2ULL);
        ctx.ensure_f16(&ctx.f16_B, (VkDeviceSize)M * M * 2ULL);
        ctx.ensure_f16(&ctx.f16_C, (VkDeviceSize)M * M * 2ULL);
        ctx.ensure_f16(&ctx.f16_D, (VkDeviceSize)M * N * 2ULL);
        float* hX = (float*)malloc((size_t)M * N * 4);
        float* hO = (float*)malloc((size_t)M * N * 4);
        for (uint32_t i = 0; i < M * N; i++) hX[i] = vk_rand_u(&rng, 1.0f);
        VkTBuf dX, dX2, dA, dA2, dB, dPart, dF;
        ctx.alloc_buf(&dX, M * N * 4); ctx.alloc_buf(&dX2, M * N * 4);
        ctx.alloc_buf(&dA, M * M * 4); ctx.alloc_buf(&dA2, M * M * 4);
        ctx.alloc_buf(&dB, M * M * 4); ctx.alloc_buf(&dPart, 256 * 4); ctx.alloc_buf(&dF, 256);
        ctx.upload(&dX, hX, M * N * 4);
        ctx.begin();
        ctx.polar_express_wmma(&dX, M, N, &dX2, &dA, &dA2, &dB, &dPart, &dF);
        ctx.end_and_wait();
        ctx.download(&dX, hO, M * N * 4);
        double err_sq = 0.0;
        for (uint32_t i = 0; i < M; i++) {
            for (uint32_t j = 0; j < M; j++) {
                double s = 0.0;
                for (uint32_t k = 0; k < N; k++) s += (double)hO[i * N + k] * hO[j * N + k];
                double d = s - (i == j ? 1.0 : 0.0);
                err_sq += d * d;
            }
        }
        float ortho_err = (float)sqrt(err_sq / (double)M);
        int ok = (ortho_err < 0.25f && isfinite(ortho_err));
        if (!ok) fails++;
        printf("  [%s] VK PolarExpress WMMA 64x128 | ||OO^T-I||_F/sqrt(M)=%.4f\n", ok ? "PASS" : "FAIL", ortho_err);
        ctx.free_buf(&dX); ctx.free_buf(&dX2); ctx.free_buf(&dA); ctx.free_buf(&dA2); ctx.free_buf(&dB); ctx.free_buf(&dPart); ctx.free_buf(&dF);
        free(hX); free(hO);
    }

    /* 0b. WMMA 128x128 Split-K=4 TN accum=1 check (768x768x4096) */
    {
        const uint32_t M = 768, N = 768, K = 4096, SK = 4;
        float* hA = (float*)malloc((size_t)K * M * 4);
        float* hB = (float*)malloc((size_t)K * N * 4);
        float* hC0 = (float*)malloc((size_t)M * N * 4);
        float* hC = (float*)malloc((size_t)M * N * 4);
        for (uint32_t i = 0; i < K * M; i++) hA[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < K * N; i++) hB[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < M * N; i++) hC0[i] = vk_rand_u(&rng, 0.5f);
        ctx.ensure_f16(&ctx.f16_A, (VkDeviceSize)K * M * 2ULL);
        ctx.ensure_f16(&ctx.f16_B, (VkDeviceSize)K * N * 2ULL);
        VkTBuf dA, dB, dC, dSK;
        ctx.alloc_buf(&dA, (VkDeviceSize)K * M * 4ULL);
        ctx.alloc_buf(&dB, (VkDeviceSize)K * N * 4ULL);
        ctx.alloc_buf(&dC, (VkDeviceSize)M * N * 4ULL);
        ctx.alloc_buf(&dSK, (VkDeviceSize)SK * M * N * 4ULL);
        ctx.upload(&dA, hA, (VkDeviceSize)K * M * 4ULL);
        ctx.upload(&dB, hB, (VkDeviceSize)K * N * 4ULL);
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.cast_f16(&dA, &ctx.f16_A, K, M, K, M, false);
        ctx.cast_f16(&dB, &ctx.f16_B, K, N, K, N, false);
        ctx.bar();
        ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true);
        ctx.splitk_accum(&dSK, &dC, M * N, SK, 1u, true);
        ctx.end_and_wait();
        double t0 = sil_now_sec();
        ctx.begin();
        for (int it = 0; it < 20; it++) {
            ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true);
            ctx.splitk_accum(&dSK, &dC, M * N, SK, 0u, true);
        }
        ctx.end_and_wait();
        double dt = sil_now_sec() - t0;
        double tflops = (20.0 * 2.0 * (double)M * (double)N * (double)K) / (dt * 1e12);
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true);
        ctx.splitk_accum(&dSK, &dC, M * N, SK, 1u, true);
        ctx.end_and_wait();
        ctx.download(&dC, hC, (VkDeviceSize)M * N * 4ULL);
        float max_e = 0.0f;
        for (uint32_t s = 0; s < 64u; s++) {
            uint32_t r = (s * 73u + 11u) % M;
            uint32_t c = (s * 137u + 29u) % N;
            double acc = (double)hC0[r * N + c];
            for (uint32_t k = 0; k < K; k++) acc += (double)hA[k * M + r] * (double)hB[k * N + c];
            float e = fabsf(hC[r * N + c] - (float)acc);
            if (e > max_e) max_e = e;
        }
        int ok = (max_e < 0.05f && isfinite(max_e));
        if (!ok) fails++;
        printf("  [%s] VK WMMA 128x128 Split-K=4 TN accum=1 768x768x4096 | %.2f TFLOP/s | max_err=%.5f\n",
               ok ? "PASS" : "FAIL", tflops, max_e);
        ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC); ctx.free_buf(&dSK);
        free(hA); free(hB); free(hC0); free(hC);
    }

    /* 0c. Wave 9: WMMA 64x64 Split-K=4 TN accum=1 check (768x768x8192 & 256x768x8192) */
    for (int sc = 0; sc < 2; sc++) {
        const uint32_t M = (sc == 0) ? 768u : 256u, N = 768u, K = 8192u, SK = 4u;
        float* hA = (float*)malloc((size_t)K * M * 4);
        float* hB = (float*)malloc((size_t)K * N * 4);
        float* hC0 = (float*)malloc((size_t)M * N * 4);
        float* hC = (float*)malloc((size_t)M * N * 4);
        for (uint32_t i = 0; i < K * M; i++) hA[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < K * N; i++) hB[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < M * N; i++) hC0[i] = vk_rand_u(&rng, 0.5f);
        ctx.ensure_f16(&ctx.f16_A, (VkDeviceSize)K * M * 2ULL);
        ctx.ensure_f16(&ctx.f16_B, (VkDeviceSize)K * N * 2ULL);
        VkTBuf dA, dB, dC, dSK;
        ctx.alloc_buf(&dA, (VkDeviceSize)K * M * 4ULL);
        ctx.alloc_buf(&dB, (VkDeviceSize)K * N * 4ULL);
        ctx.alloc_buf(&dC, (VkDeviceSize)M * N * 4ULL);
        ctx.alloc_buf(&dSK, (VkDeviceSize)SK * M * N * 4ULL);
        ctx.upload(&dA, hA, (VkDeviceSize)K * M * 4ULL);
        ctx.upload(&dB, hB, (VkDeviceSize)K * N * 4ULL);
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.cast_f16(&dA, &ctx.f16_A, K, M, K, M, false);
        ctx.cast_f16(&dB, &ctx.f16_B, K, N, K, N, false);
        ctx.bar();
        ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true, true);
        ctx.splitk_accum(&dSK, &dC, M * N, SK, 1u, true);
        ctx.end_and_wait();
        double t0 = sil_now_sec();
        ctx.begin();
        for (int it = 0; it < 20; it++) {
            ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true, true);
            ctx.splitk_accum(&dSK, &dC, M * N, SK, 0u, true);
        }
        ctx.end_and_wait();
        double dt = sil_now_sec() - t0;
        double tflops = (20.0 * 2.0 * (double)M * (double)N * (double)K) / (dt * 1e12);
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true, true);
        ctx.splitk_accum(&dSK, &dC, M * N, SK, 1u, true);
        ctx.end_and_wait();
        ctx.download(&dC, hC, (VkDeviceSize)M * N * 4ULL);
        float max_e = 0.0f;
        for (uint32_t s = 0; s < 64u; s++) {
            uint32_t r = (s * 73u + 11u) % M;
            uint32_t c = (s * 137u + 29u) % N;
            double acc = (double)hC0[r * N + c];
            for (uint32_t k = 0; k < K; k++) acc += (double)hA[k * M + r] * (double)hB[k * N + c];
            float e = fabsf(hC[r * N + c] - (float)acc);
            if (e > max_e) max_e = e;
        }
        int ok = (max_e < 0.08f && isfinite(max_e));
        if (!ok) fails++;
        printf("  [%s] VK WMMA 64x64 Split-K=4 TN accum=1 %ux%ux%u | %.2f TFLOP/s | max_err=%.5f\n",
               ok ? "PASS" : "FAIL", M, N, K, tflops, max_e);
        ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC); ctx.free_buf(&dSK);
        free(hA); free(hB); free(hC0); free(hC);
    }

    /* 2b. Block AttnRes Fwd+Bwd finite-difference check (BS=8, d=64, n_comp=3, has_p=1) */
    {
        const uint32_t BS = 8, d = 64, nc = 3, hp = 1;
        const float eps_r = 1e-5f;
        uint32_t psz = nc * BS * d, bsz = BS * d;
        float* hS = (float*)malloc(psz * 4); float* hP = (float*)malloc(bsz * 4);
        float* hW = (float*)malloc(d * 4); float* hdY = (float*)malloc(bsz * 4);
        float* hdS = (float*)malloc(psz * 4); float* hdP = (float*)malloc(bsz * 4); float* hdW = (float*)malloc(d * 4);
        for (uint32_t i = 0; i < psz; i++) hS[i] = vk_rand_u(&rng, 0.8f);
        for (uint32_t i = 0; i < bsz; i++) { hP[i] = vk_rand_u(&rng, 0.8f); hdY[i] = vk_rand_u(&rng, 0.5f); }
        for (uint32_t i = 0; i < d; i++) hW[i] = vk_rand_u(&rng, 0.4f);
        VkTBuf dS, dP, dW, dY, ddY, dMeta, ddS, ddP, ddW, dDz;
        ctx.alloc_buf(&dS, psz * 4); ctx.alloc_buf(&dP, bsz * 4); ctx.alloc_buf(&dW, d * 4);
        ctx.alloc_buf(&dY, bsz * 4); ctx.alloc_buf(&ddY, bsz * 4);
        ctx.alloc_buf(&dMeta, BS * 24 * 4); ctx.alloc_buf(&ddS, psz * 4);
        ctx.alloc_buf(&ddP, bsz * 4); ctx.alloc_buf(&ddW, d * 4); ctx.alloc_buf(&dDz, BS * 8 * 4);
        ctx.upload(&dS, hS, psz * 4); ctx.upload(&dP, hP, bsz * 4);
        ctx.upload(&dW, hW, d * 4); ctx.upload(&ddY, hdY, bsz * 4);
        ctx.begin();
        ctx.zero(&ddS, psz, false); ctx.zero(&ddP, bsz, false); ctx.zero(&ddW, d, false);
        ctx.bar();
        ctx.ar_fwd(&dS, &dP, &dW, &dY, &dMeta, BS, d, nc, hp, eps_r);
        ctx.ar_bwd_dx(&dS, &dP, &dW, &ddY, &dMeta, &ddS, &ddP, &dDz, BS, d, nc, hp);
        ctx.ar_bwd_dw(&dS, &dP, &dMeta, &dDz, &ddW, BS, d, nc, hp);
        ctx.end_and_wait();
        ctx.download(&ddS, hdS, psz * 4); ctx.download(&ddP, hdP, bsz * 4); ctx.download(&ddW, hdW, d * 4);

        auto ar_loss = [&](const float* Sp, const float* Pp, const float* Wp) -> double {
            double tot = 0.0;
            for (uint32_t r = 0; r < BS; r++) {
                double z[4], mx = -1e30;
                for (uint32_t k = 0; k < 4; k++) {
                    const float* sv = (k < nc) ? (Sp + (k * BS + r) * d) : (Pp + r * d);
                    double ss = 0.0, dw = 0.0;
                    for (uint32_t i = 0; i < d; i++) { ss += (double)sv[i] * sv[i]; dw += (double)Wp[i] * sv[i]; }
                    z[k] = dw / sqrt(ss / (double)d + (double)eps_r);
                    if (z[k] > mx) mx = z[k];
                }
                double a[4], se = 0.0;
                for (uint32_t k = 0; k < 4; k++) { a[k] = exp(z[k] - mx); se += a[k]; }
                for (uint32_t k = 0; k < 4; k++) a[k] /= se;
                for (uint32_t i = 0; i < d; i++) {
                    double yv = 0.0;
                    for (uint32_t k = 0; k < 4; k++) {
                        const float* sv = (k < nc) ? (Sp + (k * BS + r) * d) : (Pp + r * d);
                        yv += a[k] * sv[i];
                    }
                    tot += yv * hdY[r * d + i];
                }
            }
            return tot;
        };
        float eps_fd = 1e-3f;
        uint32_t is = (1u * BS + 3u) * d + 17u, ip = 5u * d + 9u, iw = 23u;
        float os = hS[is]; hS[is] = os + eps_fd; double lp = ar_loss(hS, hP, hW); hS[is] = os - eps_fd; double lm = ar_loss(hS, hP, hW); hS[is] = os;
        float es = fabsf(hdS[is] - (float)((lp - lm) / (2.0 * eps_fd)));
        float op = hP[ip]; hP[ip] = op + eps_fd; lp = ar_loss(hS, hP, hW); hP[ip] = op - eps_fd; lm = ar_loss(hS, hP, hW); hP[ip] = op;
        float ep = fabsf(hdP[ip] - (float)((lp - lm) / (2.0 * eps_fd)));
        float ow = hW[iw]; hW[iw] = ow + eps_fd; lp = ar_loss(hS, hP, hW); hW[iw] = ow - eps_fd; lm = ar_loss(hS, hP, hW); hW[iw] = ow;
        float ew = fabsf(hdW[iw] - (float)((lp - lm) / (2.0 * eps_fd)));
        int ok = (es < 1e-3f && ep < 1e-3f && ew < 1e-3f);
        if (!ok) fails++;
        printf("  [%s] VK Block AttnRes Fwd+Bwd FD | dS_e=%.5f dP_e=%.5f dW_e=%.5f\n", ok ? "PASS" : "FAIL", es, ep, ew);

        /* Fused ar_fwd + RMSNorm + FP16 parity check */
        float* hRW = (float*)malloc(d * 4);
        float* hYf = (float*)malloc(bsz * 4);
        float* hInv = (float*)malloc(BS * 4);
        uint16_t* hYf16 = (uint16_t*)malloc(bsz * 2);
        for (uint32_t i = 0; i < d; i++) hRW[i] = 0.7f + 0.6f * ((float)i / (float)d);
        VkTBuf dRW, dInv, dYf16;
        ctx.alloc_buf(&dRW, d * 4); ctx.alloc_buf(&dInv, BS * 4); ctx.alloc_buf(&dYf16, bsz * 2);
        ctx.upload(&dRW, hRW, d * 4);
        ctx.begin();
        ctx.ar_fwd(&dS, &dP, &dW, &dY, &dMeta, BS, d, nc, hp, eps_r, true, &dRW, &dInv, &dYf16);
        ctx.end_and_wait();
        ctx.download(&dY, hYf, bsz * 4);
        ctx.download(&dInv, hInv, BS * 4);
        ctx.download(&dYf16, hYf16, bsz * 2);
        float max_ye = 0.0f, max_ie = 0.0f, max_h16e = 0.0f;
        for (uint32_t r = 0; r < BS; r++) {
            double z[4], mx = -1e30;
            for (uint32_t k = 0; k < 4; k++) {
                const float* sv = (k < nc) ? (hS + (k * BS + r) * d) : (hP + r * d);
                double ss = 0.0, dw = 0.0;
                for (uint32_t i = 0; i < d; i++) { ss += (double)sv[i] * sv[i]; dw += (double)hW[i] * sv[i]; }
                z[k] = dw / sqrt(ss / (double)d + (double)eps_r);
                if (z[k] > mx) mx = z[k];
            }
            double a[4], se = 0.0;
            for (uint32_t k = 0; k < 4; k++) { a[k] = exp(z[k] - mx); se += a[k]; }
            for (uint32_t k = 0; k < 4; k++) a[k] /= se;
            double ssy = 0.0;
            float yr[64];
            for (uint32_t i = 0; i < d; i++) {
                double yv = 0.0;
                for (uint32_t k = 0; k < 4; k++) {
                    const float* sv = (k < nc) ? (hS + (k * BS + r) * d) : (hP + r * d);
                    yv += a[k] * sv[i];
                }
                yr[i] = (float)yv;
                ssy += yv * yv;
                float ye = fabsf(hYf[r * d + i] - yr[i]);
                if (ye > max_ye) max_ye = ye;
            }
            float inv_ref = (float)(1.0 / sqrt(ssy / (double)d + (double)eps_r));
            float ie = fabsf(hInv[r] - inv_ref);
            if (ie > max_ie) max_ie = ie;
            for (uint32_t i = 0; i < d; i++) {
                float ref_h = yr[i] * inv_ref * hRW[i];
                float he = fabsf(vk_f16_to_f32(hYf16[r * d + i]) - ref_h);
                if (he > max_h16e) max_h16e = he;
            }
        }
        int ok_f = (max_ye < 2e-3f && max_ie < 2e-3f && max_h16e < 2e-3f);
        if (!ok_f) fails++;
        printf("  [%s] VK Block AttnRes Fused+RMS+FP16 | y_e=%.5f inv_e=%.5f f16_e=%.5f\n",
               ok_f ? "PASS" : "FAIL", max_ye, max_ie, max_h16e);
        ctx.free_buf(&dRW); ctx.free_buf(&dInv); ctx.free_buf(&dYf16);
        free(hRW); free(hYf); free(hInv); free(hYf16);
        ctx.free_buf(&dS); ctx.free_buf(&dP); ctx.free_buf(&dW); ctx.free_buf(&dY); ctx.free_buf(&ddY);
        ctx.free_buf(&dMeta); ctx.free_buf(&ddS); ctx.free_buf(&ddP); ctx.free_buf(&ddW); ctx.free_buf(&dDz);
        free(hS); free(hP); free(hW); free(hdY); free(hdS); free(hdP); free(hdW);
    }

    vk_test_ce_rho_overfit(ctx, spv_dir, rng, fails);
    vk_test_moe_and_w13(ctx, spv_dir, rng, fails);
    return fails ? -1 : 0;
}

#endif
