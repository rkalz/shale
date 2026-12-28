#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

void vk_test_ce_rho_overfit(VkTrCtx& ctx, const char* spv_dir, uint32_t& rng, int& fails) {
    /* 2c. Wave 8: Single-pass online softmax OP_CE (V=4096 & V=8192, softcap=1, masked target) */
    for (int ci = 0; ci < 2; ci++) {
        const uint32_t BS = 4, V = (ci == 0) ? 4093u : 8189u, V_pad = (ci == 0) ? 4096u : 8192u;
        const float ce_sc = 1.0f / 3.0f;
        float* hL = (float*)malloc((size_t)BS * V_pad * 4);
        int32_t hT[4] = { 17, -1, (int32_t)(V - 2u), 2048 };
        float hLoss[4] = {};
        uint16_t* hG16 = (uint16_t*)malloc((size_t)BS * V_pad * 2);
        for (uint32_t i = 0; i < BS * V_pad; i++) hL[i] = vk_rand_u(&rng, 4.0f);
        VkTBuf dL, dT, dG16, dLoss;
        ctx.alloc_buf(&dL, (VkDeviceSize)BS * V_pad * 4);
        ctx.alloc_buf(&dT, (VkDeviceSize)BS * 4);
        ctx.alloc_buf(&dG16, (VkDeviceSize)BS * V_pad * 2);
        ctx.alloc_buf(&dLoss, (VkDeviceSize)BS * 4);
        ctx.upload(&dL, hL, (VkDeviceSize)BS * V_pad * 4);
        ctx.upload(&dT, hT, (VkDeviceSize)BS * 4);
        ctx.begin();
        uint32_t p[16] = { BS, V, V_pad, vk_as_u32(ce_sc), 1u, 1u };
        const VkTBuf* b[8] = { &dL, &dT, &dG16, &dLoss };
        ctx.dispatch_op(ctx.p_ce, p, b, BS);
        ctx.end_and_wait();
        ctx.download(&dLoss, hLoss, (VkDeviceSize)BS * 4);
        ctx.download(&dG16, hG16, (VkDeviceSize)BS * V_pad * 2);
        float max_le = 0.0f, max_ge = 0.0f;
        for (uint32_t r = 0; r < BS; r++) {
            if (hT[r] < 0) {
                float le = fabsf(hLoss[r]); if (le > max_le) max_le = le;
                for (uint32_t c = 0; c < V_pad; c++) { float ge = fabsf(vk_f16_to_f32(hG16[r * V_pad + c])); if (ge > max_ge) max_ge = ge; }
                continue;
            }
            double mx = -1e30;
            for (uint32_t c = 0; c < V; c++) { double z = 30.0 * tanh((double)hL[r * V_pad + c] / 30.0); if (z > mx) mx = z; }
            double se = 0.0;
            for (uint32_t c = 0; c < V; c++) { double z = 30.0 * tanh((double)hL[r * V_pad + c] / 30.0); se += exp(z - mx); }
            double zt = 30.0 * tanh((double)hL[r * V_pad + (uint32_t)hT[r]] / 30.0);
            float lref = (float)(-(zt - mx - log(se)));
            float le = fabsf(hLoss[r] - lref); if (le > max_le) max_le = le;
            for (uint32_t c = 0; c < V_pad; c++) {
                float gref = 0.0f;
                if (c < V) {
                    double tsc = tanh((double)hL[r * V_pad + c] / 30.0);
                    double z = 30.0 * tsc;
                    double pv = exp(z - mx) / se;
                    if ((int32_t)c == hT[r]) pv -= 1.0;
                    gref = (float)(pv * (1.0 - tsc * tsc) * ce_sc);
                }
                float ge = fabsf(vk_f16_to_f32(hG16[r * V_pad + c]) - gref);
                if (ge > max_ge) max_ge = ge;
            }
        }
        int ok = (max_le < 1e-4f && max_ge < 2e-3f);
        if (!ok) fails++;
        printf("  [%s] VK 1-Pass Online OP_CE V=%u (pad=%u, cap, mask) | loss_e=%.6f dg16_e=%.5f\n",
               ok ? "PASS" : "FAIL", V, V_pad, max_le, max_ge);
        ctx.free_buf(&dL); ctx.free_buf(&dT); ctx.free_buf(&dG16); ctx.free_buf(&dLoss);
        free(hL); free(hG16);
    }

    /* 2d. Wave 8: Chunked CSR OP_EMBED_BWD parity check (zero-atomic + hot token > 64) */
    {
        const uint32_t BS = 160, V = 16, d = 64, MAX_C = 64u;
        uint32_t hIds[160], hCnt[16] = {}, hWpos[16] = {}, hUniq[160], hToks[224], hOff[225], hPos[160];
        for (uint32_t i = 0; i < BS; i++) hIds[i] = (i < 96u) ? 3u : ((i * 5u + 1u) % V);
        uint32_t nu = 0u;
        for (uint32_t i = 0; i < BS; i++) { if (hCnt[hIds[i]] == 0u) hUniq[nu++] = hIds[i]; hCnt[hIds[i]]++; }
        uint32_t run = 0u, nc = 0u;
        for (uint32_t u = 0; u < nu; u++) {
            uint32_t tk = hUniq[u], cnt = hCnt[tk];
            hWpos[tk] = run;
            if (cnt <= MAX_C) { hToks[nc] = tk; hOff[nc] = run; nc++; }
            else { for (uint32_t off = 0; off < cnt; off += MAX_C) { hToks[nc] = tk | 0x80000000u; hOff[nc] = run + off; nc++; } }
            run += cnt;
        }
        hOff[nc] = run;
        for (uint32_t i = 0; i < BS; i++) hPos[hWpos[hIds[i]]++] = i;
        float* hdX = (float*)malloc(BS * d * 4);
        float* hEmbG0 = (float*)malloc(V * d * 4);
        float* hEmbG = (float*)malloc(V * d * 4);
        for (uint32_t i = 0; i < BS * d; i++) hdX[i] = vk_rand_u(&rng, 1.0f);
        for (uint32_t i = 0; i < V * d; i++) hEmbG0[i] = vk_rand_u(&rng, 0.25f);
        VkTBuf ddX, dPos, dEmbG, dToks, dOff;
        ctx.alloc_buf(&ddX, BS * d * 4); ctx.alloc_buf(&dPos, BS * 4); ctx.alloc_buf(&dEmbG, V * d * 4);
        ctx.alloc_buf(&dToks, nc * 4); ctx.alloc_buf(&dOff, (nc + 1u) * 4);
        ctx.upload(&ddX, hdX, BS * d * 4); ctx.upload(&dPos, hPos, BS * 4);
        ctx.upload(&dEmbG, hEmbG0, V * d * 4); ctx.upload(&dToks, hToks, nc * 4); ctx.upload(&dOff, hOff, (nc + 1u) * 4);
        ctx.begin();
        uint32_t p[16] = { nc, d, 1u };
        const VkTBuf* b[8] = { &ddX, &dPos, &dEmbG, &dToks, &dOff };
        ctx.dispatch_op(ctx.p_emb_b, p, b, nc);
        ctx.end_and_wait();
        ctx.download(&dEmbG, hEmbG, V * d * 4);
        double* ref = (double*)calloc((size_t)V * d, sizeof(double));
        for (uint32_t i = 0; i < V * d; i++) ref[i] = (double)hEmbG0[i];
        for (uint32_t i = 0; i < BS; i++) for (uint32_t c = 0; c < d; c++) ref[hIds[i] * d + c] += (double)hdX[i * d + c];
        float max_e = 0.0f;
        for (uint32_t i = 0; i < V * d; i++) { float e = fabsf(hEmbG[i] - (float)ref[i]); if (e > max_e) max_e = e; }
        int ok = (max_e < 1e-5f);
        if (!ok) fails++;
        printf("  [%s] VK Chunked CSR OP_EMBED_BWD (BS=%u uniq=%u chunks=%u) | max_err=%.6f\n", ok ? "PASS" : "FAIL", BS, nu, nc, max_e);
        free(ref); free(hdX); free(hEmbG0); free(hEmbG);
        ctx.free_buf(&ddX); ctx.free_buf(&dPos); ctx.free_buf(&dEmbG); ctx.free_buf(&dToks); ctx.free_buf(&dOff);
    }

    /* 3. End-to-end 1-batch QAT overfit (AdamW + NorMuon + Block AttnRes) */
    for (int t = 0; t < 3; t++) {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = (t == 2) ? 4 : 2; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 32;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        if (t == 1) cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP;
        if (t == 2) cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        int32_t toks[32];
        for (int i = 0; i < 32; i++) toks[i] = (i * 7 + 3) % 64;
        SilTrainOpts opts = {};
        opts.batch_size = 1; opts.seq_len = 16; opts.steps = 12;
        opts.lr = 1e-2f; opts.min_lr = 1e-2f; opts.weight_decay = 0.0f;
        opts.grad_clip = 1.0f; opts.qat_t158 = 1; opts.qat_warmup = (t >= 1) ? 4 : 0;
        opts.use_muon = (t >= 1) ? 2 : 0; opts.seed = 42u;
        SilModel* tm = vk_wmma_train_model(&cfg, toks, 32, &opts, spv_dir);
        int ok = (tm != nullptr);
        if (!ok) fails++;
        printf("  [%s] VK WMMA 1-Batch Overfit (%s)\n", ok ? "PASS" : "FAIL",
               (t == 0) ? "AdamW+QAT" : ((t == 1) ? "NorMuon+RelaxQAT+QKNorm/VRes/Softcap"
                                                  : "NorMuon+RelaxQAT+QKNorm/VRes/Softcap/AttnRes"));
        if (tm) sil_model_free(tm);
    }

    /* 4. 12-step 1-batch ORPO overfit check (B=2, S=16, AttnRes+QKNorm+VRes+Softcap) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 2; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 32;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        int32_t wi[16], wt[16], li[16], lt[16];
        for (int i = 0; i < 16; i++) {
            wi[i] = (i < 4) ? (i + 1) : (10 + i);
            li[i] = (i < 4) ? (i + 1) : (30 + i);
            wt[i] = (i >= 3 && i < 15) ? wi[i + 1] : -1;
            lt[i] = (i >= 3 && i < 15) ? li[i + 1] : -1;
        }
        SilTrainOpts opts = {};
        opts.batch_size = 2; opts.seq_len = 16; opts.steps = 12;
        opts.lr = 1e-2f; opts.min_lr = 1e-2f; opts.grad_clip = 1.0f;
        opts.qat_t158 = 1; opts.seed = 42u;
        opts.orpo_mode = 1; opts.orpo_lambda = 0.2f; opts.orpo_n_pairs = 1;
        opts.orpo_w_in = wi; opts.orpo_w_tgt = wt;
        opts.orpo_l_in = li; opts.orpo_l_tgt = lt;
        SilModel* tm = vk_wmma_train_model(&cfg, nullptr, 0, &opts, spv_dir);
        int ok = (tm != nullptr);
        if (!ok) fails++;
        printf("  [%s] VK WMMA 1-Batch ORPO Overfit (AttnRes+QAT)\n", ok ? "PASS" : "FAIL");
        if (tm) sil_model_free(tm);
    }

    /* 4b. 10-step 1-batch GRPO advantage-weighted RLVR check (B=2, S=16, +1.0 vs -1.0 advantage) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 2; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 32;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        int32_t gin[32], gtgt[32];
        float gadv[2] = { 1.0f, -1.0f };
        for (int i = 0; i < 16; i++) {
            gin[i]      = (i < 4) ? (i + 1) : (10 + i);
            gin[16 + i] = (i < 4) ? (i + 1) : (30 + i);
            gtgt[i]      = (i >= 3 && i < 15) ? gin[i + 1] : -1;
            gtgt[16 + i] = (i >= 3 && i < 15) ? gin[16 + i + 1] : -1;
        }
        SilTrainOpts opts = {};
        opts.batch_size = 2; opts.seq_len = 16; opts.steps = 10;
        opts.lr = 1e-2f; opts.min_lr = 1e-2f; opts.grad_clip = 1.0f;
        opts.qat_t158 = 1; opts.seed = 42u;
        opts.grpo_mode = 1; opts.grpo_adv_clip = 2.0f; opts.grpo_n_seqs = 2;
        opts.grpo_in = gin; opts.grpo_tgt = gtgt; opts.grpo_adv = gadv;
        SilModel* tm = vk_wmma_train_model(&cfg, nullptr, 0, &opts, spv_dir);
        int ok = (tm != nullptr);
        if (!ok) fails++;
        printf("  [%s] VK WMMA 1-Batch GRPO RLVR Check (AttnRes+QAT)\n", ok ? "PASS" : "FAIL");
        if (tm) sil_model_free(tm);
    }

    /* 2e. Wave 11: OP_CE at V=32768 (V_pad=32768, softcap=1, masked target) */
    {
        const uint32_t BS = 4, V = 32768u, V_pad = 32768u;
        const float ce_sc = 1.0f;
        float* hL = (float*)malloc((size_t)BS * V_pad * 4);
        int32_t hT[4] = { 123, -1, 32766, 16384 };
        float hLoss[4] = {};
        uint16_t* hG16 = (uint16_t*)malloc((size_t)BS * V_pad * 2);
        for (uint32_t i = 0; i < BS * V_pad; i++) hL[i] = vk_rand_u(&rng, 4.0f);
        VkTBuf dL, dT, dG16, dLoss;
        ctx.alloc_buf(&dL, (VkDeviceSize)BS * V_pad * 4);
        ctx.alloc_buf(&dT, (VkDeviceSize)BS * 4);
        ctx.alloc_buf(&dG16, (VkDeviceSize)BS * V_pad * 2);
        ctx.alloc_buf(&dLoss, (VkDeviceSize)BS * 4);
        ctx.upload(&dL, hL, (VkDeviceSize)BS * V_pad * 4);
        ctx.upload(&dT, hT, (VkDeviceSize)BS * 4);
        ctx.begin();
        uint32_t p[16] = { BS, V, V_pad, vk_as_u32(ce_sc), 1u, 1u };
        const VkTBuf* b[8] = { &dL, &dT, &dG16, &dLoss };
        ctx.dispatch_op(ctx.p_ce, p, b, BS);
        ctx.end_and_wait();
        ctx.download(&dLoss, hLoss, (VkDeviceSize)BS * 4);
        ctx.download(&dG16, hG16, (VkDeviceSize)BS * V_pad * 2);
        float max_le = 0.0f, max_ge = 0.0f;
        for (uint32_t r = 0; r < BS; r++) {
            if (hT[r] < 0) {
                float le = fabsf(hLoss[r]); if (le > max_le) max_le = le;
                for (uint32_t c = 0; c < V_pad; c += 257u) { float ge = fabsf(vk_f16_to_f32(hG16[r * V_pad + c])); if (ge > max_ge) max_ge = ge; }
                continue;
            }
            double mx = -1e30;
            for (uint32_t c = 0; c < V; c++) { double z = 30.0 * tanh((double)hL[r * V_pad + c] / 30.0); if (z > mx) mx = z; }
            double se = 0.0;
            for (uint32_t c = 0; c < V; c++) { double z = 30.0 * tanh((double)hL[r * V_pad + c] / 30.0); se += exp(z - mx); }
            double zt = 30.0 * tanh((double)hL[r * V_pad + (uint32_t)hT[r]] / 30.0);
            float lref = (float)(-(zt - mx - log(se)));
            float le = fabsf(hLoss[r] - lref); if (le > max_le) max_le = le;
            uint32_t checks[4] = { 0u, (uint32_t)hT[r], 1024u, V - 1u };
            for (int ci = 0; ci < 4; ci++) {
                uint32_t c = checks[ci];
                double tsc = tanh((double)hL[r * V_pad + c] / 30.0);
                double z = 30.0 * tsc;
                double pv = exp(z - mx) / se;
                if ((int32_t)c == hT[r]) pv -= 1.0;
                float gref = (float)(pv * (1.0 - tsc * tsc) * ce_sc);
                float ge = fabsf(vk_f16_to_f32(hG16[r * V_pad + c]) - gref);
                if (ge > max_ge) max_ge = ge;
            }
        }
        int ok = (max_le < 1e-4f && max_ge < 2e-3f);
        if (!ok) fails++;
        printf("  [%s] VK 1-Pass Online OP_CE V=32768 (cap, mask) | loss_e=%.6f dg16_e=%.5f\n",
               ok ? "PASS" : "FAIL", max_le, max_ge);
        ctx.free_buf(&dL); ctx.free_buf(&dT); ctx.free_buf(&dG16); ctx.free_buf(&dLoss);
        free(hL); free(hG16);
    }

    /* 2f. Wave 11: OP_RHO_MASK + OP_SCALE_ROWS_F16 (per_tok=1) unit test (has_ref=0 & has_ref=1) */
    for (int has_ref = 0; has_ref < 2; has_ref++) {
        const uint32_t BS = 100, S = 25, V_pad = 32;
        float hL[100], hRef[100], hMask[100], hStats[4] = {};
        int32_t hT[100];
        uint16_t hG16[100 * 32], hG16_out[100 * 32];
        for (uint32_t i = 0; i < BS; i++) {
            hT[i] = (i % 10u == 0u) ? -1 : (int32_t)(i + 1u); /* 90 valid */
            hL[i] = 0.5f + 0.05f * (float)i;
            hRef[i] = has_ref ? (0.4f + 0.08f * (float)(BS - 1u - i)) : 0.0f;
            if (has_ref && i == 15u) { hL[i] = 4.0f; hRef[i] = 0.2f; } /* high excess loss */
            for (uint32_t c = 0; c < V_pad; c++) hG16[i * V_pad + c] = 0x3C00u; /* 1.0 in FP16 */
        }
        VkTBuf dL, dRef, dT, dMask, dStats, dG16;
        ctx.alloc_buf(&dL, BS * 4); ctx.alloc_buf(&dRef, BS * 4); ctx.alloc_buf(&dT, BS * 4);
        ctx.alloc_buf(&dMask, BS * 4); ctx.alloc_buf(&dStats, 256); ctx.alloc_buf(&dG16, BS * V_pad * 2);
        ctx.upload(&dL, hL, BS * 4); ctx.upload(&dRef, hRef, BS * 4); ctx.upload(&dT, hT, BS * 4);
        ctx.upload(&dG16, hG16, BS * V_pad * 2);
        ctx.begin();
        uint32_t p_rm[16] = { BS, vk_as_u32(0.60f), vk_as_u32(has_ref ? 0.0f : 0.02f), (uint32_t)has_ref };
        const VkTBuf* b_rm[8] = { &dL, &dRef, &dT, &dMask, &dStats };
        ctx.dispatch_op(ctx.p_rho_mask, p_rm, b_rm, 1u, 1u, 1u, true);
        uint32_t p_sc[16] = { BS, S, V_pad, 1u };
        const VkTBuf* b_sc[8] = { &dG16, &dMask };
        ctx.dispatch_op(ctx.p_scale_rows_f16, p_sc, b_sc, ((BS * (V_pad >> 1)) + 255u) / 256u, 1u, 1u, true);
        ctx.end_and_wait();
        ctx.download(&dMask, hMask, BS * 4);
        ctx.download(&dStats, hStats, 16);
        ctx.download(&dG16, hG16_out, BS * V_pad * 2);
        int kept = 0, bad = 0;
        for (uint32_t i = 0; i < BS; i++) {
            if (hT[i] < 0 && hMask[i] != 0.0f) bad++;
            if (hMask[i] > 0.5f) kept++;
            uint16_t expect = (hMask[i] > 0.5f) ? 0x3C00u : 0x0000u;
            if (hG16_out[i * V_pad] != expect || hG16_out[i * V_pad + V_pad - 1u] != expect) bad++;
        }
        if (has_ref && hMask[15] < 0.5f) bad++;
        if (fabsf(hStats[0] - (float)kept) > 0.5f) bad++;
        if (kept < 45 || kept > 65) bad++;
        int ok = (bad == 0);
        if (!ok) fails++;
        printf("  [%s] VK OP_RHO_MASK + SCALE_ROWS(per_tok) ref=%d | kept=%d/90 (stats=%.0f) bad=%d\n",
               ok ? "PASS" : "FAIL", has_ref, kept, hStats[0], bad);
        ctx.free_buf(&dL); ctx.free_buf(&dRef); ctx.free_buf(&dT);
        ctx.free_buf(&dMask); ctx.free_buf(&dStats); ctx.free_buf(&dG16);
    }

    /* 5. Wave 11: --grad-ckpt exact parity test (B=2, S=32, L=4, AttnRes+QKNorm+VRes+Softcap+NorMuon+RelaxQAT) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 4; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 64;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        int32_t toks[128];
        for (int i = 0; i < 128; i++) toks[i] = (i * 11 + 5) % 64;
        SilTrainOpts o0 = {};
        o0.batch_size = 2; o0.seq_len = 32; o0.steps = 6;
        o0.lr = 1e-2f; o0.min_lr = 1e-2f; o0.weight_decay = 0.01f;
        o0.grad_clip = 1.0f; o0.qat_t158 = 1; o0.qat_warmup = 3;
        o0.use_muon = 2; o0.seed = 777u; o0.grad_ckpt = 0;
        SilTrainOpts o1 = o0;
        o1.grad_ckpt = 1;
        SilModel* m0 = vk_wmma_train_model(&cfg, toks, 128, &o0, spv_dir);
        SilModel* m1 = vk_wmma_train_model(&cfg, toks, 128, &o1, spv_dir);
        float max_diff = 0.0f;
        int ok = (m0 != nullptr && m1 != nullptr);
        if (ok) {
            auto chk = [&](const float* a, const float* b, uint32_t n) {
                for (uint32_t i = 0; i < n; i++) {
                    float d = fabsf(a[i] - b[i]);
                    if (!isfinite(d) || d > max_diff) max_diff = isfinite(d) ? d : 999.0f;
                }
            };
            uint32_t d = (uint32_t)cfg.d_model, V = (uint32_t)cfg.vocab_size;
            uint32_t qd = (uint32_t)(cfg.n_heads * cfg.head_dim), kvd = (uint32_t)(cfg.n_kv_heads * cfg.head_dim), dff = (uint32_t)cfg.d_ff;
            chk(m0->token_emb, m1->token_emb, V * d);
            chk(m0->rms_final, m1->rms_final, d);
            chk(m0->attnres_final, m1->attnres_final, d);
            for (int l = 0; l < cfg.n_layers; l++) {
                chk(m0->layers[l].rms_att, m1->layers[l].rms_att, d);
                chk(m0->layers[l].rms_ffn, m1->layers[l].rms_ffn, d);
                chk(m0->layers[l].attnres_att, m1->layers[l].attnres_att, d);
                chk(m0->layers[l].attnres_ffn, m1->layers[l].attnres_ffn, d);
                chk(m0->layers[l].wq.f32, m1->layers[l].wq.f32, qd * d);
                chk(m0->layers[l].wk.f32, m1->layers[l].wk.f32, kvd * d);
                chk(m0->layers[l].wv.f32, m1->layers[l].wv.f32, kvd * d);
                chk(m0->layers[l].wo.f32, m1->layers[l].wo.f32, d * qd);
                chk(m0->layers[l].w1.f32, m1->layers[l].w1.f32, dff * d);
                chk(m0->layers[l].w3.f32, m1->layers[l].w3.f32, dff * d);
                chk(m0->layers[l].w2.f32, m1->layers[l].w2.f32, d * dff);
            }
            if (max_diff >= 1e-4f) ok = 0;
        }
        if (!ok) fails++;
        printf("  [%s] VK --grad-ckpt Exact Parity (6 steps, AttnRes+VRes+QKNorm+NorMuon) | max_diff=%.7f\n",
               ok ? "PASS" : "FAIL", max_diff);
        if (m0) sil_model_free(m0);
        if (m1) sil_model_free(m1);
    }

    /* 6. Wave 11: Combined Overfit (grad_ckpt + Rho-1 + t+2 MTP + AttnRes + NorMuon + RelaxQAT) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 4; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 64;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        int32_t toks[128];
        for (int i = 0; i < 128; i++) toks[i] = (i * 7 + 3) % 64;
        SilTrainOpts opts = {};
        opts.batch_size = 2; opts.seq_len = 32; opts.steps = 16;
        opts.lr = 1e-2f; opts.min_lr = 1e-2f; opts.weight_decay = 0.0f;
        opts.grad_clip = 1.0f; opts.qat_t158 = 1; opts.qat_warmup = 4;
        opts.use_muon = 2; opts.seed = 42u;
        opts.grad_ckpt = 1; opts.rho_keep = 0.70f; opts.mtp_enable = 1; opts.mtp_weight = 0.3f;
        SilModel* tm = vk_wmma_train_model(&cfg, toks, 128, &opts, spv_dir);
        int ok = (tm != nullptr);
        if (ok) {
            for (int i = 0; i < cfg.vocab_size * cfg.d_model; i++) {
                if (!isfinite(tm->token_emb[i])) { ok = 0; break; }
            }
        }
        if (!ok) fails++;
        printf("  [%s] VK Wave 11 Combined Overfit (grad_ckpt+Rho-1+MTP+AttnRes+NorMuon)\n", ok ? "PASS" : "FAIL");
        if (tm) sil_model_free(tm);
    }

}

#endif
