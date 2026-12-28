#include "bench/bench_internal.h"

void st_test_gpu_backends(const SilModel* fp32, const SilModel* q4, const SilModel* t158,
                          int* failures_out) {
    int failures = *failures_out;
    (void)fp32; (void)q4; (void)t158;
#if SIL_HAVE_D3D12
    {
        SilConfig c128 = {0};
        c128.vocab_size = 256; c128.d_model = 256; c128.n_layers = 2;
        c128.n_heads = 2; c128.n_kv_heads = 2; c128.head_dim = 128;
        c128.d_ff = 512; c128.max_seq_len = 140;
        c128.rope_theta = 10000.0f; c128.rms_eps = 1e-5f;
        c128.quant_type = SIL_QUANT_Q4_0; c128.tied_embeddings = 1;
        SilModel* m128 = sil_model_create_synthetic_direct(&c128, 4242u);
        if (m128) {
            SilKvType kts[2] = { SIL_KV_FP16, SIL_KV_INT8 };
            float tols[2] = { 0.05f, 0.25f };
            int32_t toks128[129];
            for (int i = 0; i < 129; i++) toks128[i] = (i % 64) + 1;
            float* l_ref = (float*)malloc((size_t)c128.vocab_size * sizeof(float));
            float* l_gpu = (float*)malloc((size_t)c128.vocab_size * sizeof(float));
            for (int ki = 0; ki < 2 && l_ref && l_gpu; ki++) {
                SilD3d12State* dg = d3d12_state_create_kv(m128, kts[ki], "kernels");
                if (!dg) continue;
                SilScalarState* sc = cpu_scalar_create_kv(m128, 1, 0, kts[ki]);
                if (!sc) { d3d12_state_free(dg); continue; }
                int32_t r7 = 0, g7 = 0, r128 = 0, g128 = 0;
                for (int p = 0; p < 8; p++) {
                    r7 = cpu_scalar_forward_token(sc, toks128[p], p, (p == 7) ? l_ref : NULL);
                    g7 = d3d12_forward_token(dg, toks128[p], p, (p == 7) ? l_gpu : NULL);
                }
                float err7 = 0.0f;
                for (int v = 0; v < c128.vocab_size; v++) {
                    float d = fabsf(l_gpu[v] - l_ref[v]);
                    if (d > err7) err7 = d;
                }
                for (int p = 8; p < 129; p++) {
                    r128 = cpu_scalar_forward_token(sc, toks128[p], p, (p == 128) ? l_ref : NULL);
                }
                d3d12_state_reset_kv(dg);
                d3d12_prefill_tokens(dg, toks128, 128, 0);
                g128 = d3d12_forward_token(dg, toks128[128], 128, l_gpu);
                float err128 = 0.0f;
                for (int v = 0; v < c128.vocab_size; v++) {
                    float d = fabsf(l_gpu[v] - l_ref[v]);
                    if (d > err128) err128 = d;
                }
                int ok = (r7 == g7 && r128 == g128 && err7 <= tols[ki] && err128 <= tols[ki]);
                printf("  [%s] D3D12 hd=128 %-7s | err7=%.6f err128=%.6f | %s\n",
                       ok ? "PASS" : "FAIL", (ki == 0) ? "KV-FP16" : "KV-INT8",
                       err7, err128, (r7 == g7 && r128 == g128) ? "100% EXACT" : "MISMATCH");
                if (!ok) failures++;
                cpu_scalar_free(sc);
                d3d12_state_free(dg);
            }
            free(l_ref); free(l_gpu);
            sil_model_free(m128);
        }
    }
#endif

#if SIL_HAVE_X86_AVX2
    {
        /* Verify AVX2 exact, AVX-VNNI INT8, KV-FP16, KV-INT8, SwiGLU, flags */
        const char* names[2] = { "AVX2 FMA3/F16C T158", "AVX2 FMA3/F16C Q4_0" };
        const SilModel* mods[2] = { t158, q4 };
        for (int mi = 0; mi < 2; mi++) {
            SilScalarState* sc = cpu_scalar_create_kv(mods[mi], 1, 0, SIL_KV_FP32);
            SilAvx2State* a2 = avx2_state_create_opts(mods[mi], 8, 0, SIL_KV_FP32);
            float* lr = (float*)malloc((size_t)mods[mi]->cfg.vocab_size * sizeof(float));
            float* lt = (float*)malloc((size_t)mods[mi]->cfg.vocab_size * sizeof(float));
            int32_t tr = 0, ta = 0, ok_seq = 1;
            for (int p = 0; p < 8; p++) {
                tr = cpu_scalar_forward_token(sc, 1 + p, p, (p == 7) ? lr : NULL);
                ta = avx2_forward_token(a2, 1 + p, p, (p == 7) ? lt : NULL);
                if (tr != ta) ok_seq = 0;
            }
            float me = 0.0f;
            for (int v = 0; v < mods[mi]->cfg.vocab_size; v++) {
                float d = fabsf(lt[v] - lr[v]);
                if (d > me) me = d;
            }
            int ok = ok_seq && (me <= 1e-4f);
            printf("  [%s] %-34s | max_err=%.6f | %s\n", ok ? "PASS" : "FAIL", names[mi], me, ok_seq ? "EXACT 8/8" : "DIFF");
            if (!ok) failures++;
            free(lr); free(lt);
            cpu_scalar_free(sc);
            avx2_state_free(a2);
        }
        /* AVX-VNNI / vpshufb INT8 fast path check */
        for (int mi = 0; mi < 2; mi++) {
            const SilModel* mod = (mi == 0) ? t158 : q4;
            const char* lbl = (mi == 0) ? "AVX2 vpshufb INT8 T158" : "AVX-VNNI vpdpbusd Q4_0";
            SilScalarState* sc = cpu_scalar_create_kv(mod, 1, 0, SIL_KV_FP32);
            SilAvx2State* av = avx2_state_create_opts(mod, 8, 1, SIL_KV_FP32);
            float* lr = (float*)malloc((size_t)mod->cfg.vocab_size * sizeof(float));
            float* lt = (float*)malloc((size_t)mod->cfg.vocab_size * sizeof(float));
            int match = 0;
            for (int p = 0; p < 8; p++) {
                int32_t tr = cpu_scalar_forward_token(sc, 1 + p, p, (p == 7) ? lr : NULL);
                int32_t ta = avx2_forward_token(av, 1 + p, p, (p == 7) ? lt : NULL);
                if (tr == ta) match++;
            }
            float me = 0.0f;
            for (int v = 0; v < mod->cfg.vocab_size; v++) {
                float d = fabsf(lt[v] - lr[v]);
                if (d > me) me = d;
            }
            int ok = (me <= 0.25f && match >= 7);
            printf("  [%s] %-34s | max_err=%.6f | match=%d/8\n", ok ? "PASS" : "FAIL", lbl, me, match);
            if (!ok) failures++;
            free(lr); free(lt);
            cpu_scalar_free(sc);
            avx2_state_free(av);
        }
    }
#endif

#if SIL_HAVE_D3D12_PC
    {
        SilD3d12PcTarget targets[2] = { SIL_D3D12_PC_RDNA3, SIL_D3D12_PC_XE };
        const char* tnames[2] = { "RDNA3 RX7900XTX", "Intel UHD 770" };
        const SilModel* mods[3] = { fp32, q4, t158 };
        const char* mnames[3] = { "FP32", "Q4_0", "T158" };
        for (int ti = 0; ti < 2; ti++) {
            for (int mi = 0; mi < 3; mi++) {
                SilD3d12PcState* dg = d3d12_pc_state_create_kv(mods[mi], targets[ti], SIL_KV_FP32, 0, "kernels");
                if (!dg) {
                    printf("  [SKIP] %-16s %-4s (adapter unavailable)\n", tnames[ti], mnames[mi]);
                    continue;
                }
                SilScalarState* sc = cpu_scalar_create_kv(mods[mi], 1, 0, SIL_KV_FP32);
                float* lr = (float*)malloc((size_t)mods[mi]->cfg.vocab_size * sizeof(float));
                float* lt = (float*)malloc((size_t)mods[mi]->cfg.vocab_size * sizeof(float));
                int32_t tr = 0, tg = 0, match = 0;
                for (int p = 0; p < 8; p++) {
                    tr = cpu_scalar_forward_token(sc, 1 + p, p, (p == 7) ? lr : NULL);
                    tg = d3d12_pc_forward_token(dg, 1 + p, p, (p == 7) ? lt : NULL);
                    if (tr == tg) match++;
                }
                float me = 0.0f;
                for (int v = 0; v < mods[mi]->cfg.vocab_size; v++) {
                    float d = fabsf(lt[v] - lr[v]);
                    if (d > me) me = d;
                }
                int ok = (match == 8 && me <= 1e-4f);
                printf("  [%s] %-16s %-17s | max_err=%.6f | match=%d/8\n",
                       ok ? "PASS" : "FAIL", tnames[ti], mnames[mi], me, match);
                if (!ok) failures++;
                free(lr); free(lt);
                cpu_scalar_free(sc);
                d3d12_pc_state_free(dg);
            }
            /* Also test KV-FP16 & KV-INT8 & Burst & Prefill on T158 */
            SilD3d12PcState* d16 = d3d12_pc_state_create_kv(t158, targets[ti], SIL_KV_FP16, 0, "kernels");
            if (d16) {
                SilScalarState* sc = cpu_scalar_create_kv(t158, 1, 0, SIL_KV_FP16);
                float* lr = (float*)malloc((size_t)t158->cfg.vocab_size * sizeof(float));
                float* lt = (float*)malloc((size_t)t158->cfg.vocab_size * sizeof(float));
                int32_t toks[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
                int32_t tr = 0, tg = 0;
                for (int p = 0; p < 8; p++) {
                    tr = cpu_scalar_forward_token(sc, toks[p], p, (p == 7) ? lr : NULL);
                    tg = d3d12_pc_forward_token(d16, toks[p], p, (p == 7) ? lt : NULL);
                }
                float me = 0.0f;
                for (int v = 0; v < t158->cfg.vocab_size; v++) {
                    float d = fabsf(lt[v] - lr[v]);
                    if (d > me) me = d;
                }
                int ok = (tr == tg && me <= 5e-4f);
                printf("  [%s] %-16s %-17s | max_err=%.6f | %s\n",
                       ok ? "PASS" : "FAIL", tnames[ti], "T158 KV-FP16", me, (tr == tg) ? "EXACT" : "DIFF");
                if (!ok) failures++;
                free(lr); free(lt);
                cpu_scalar_free(sc);
                d3d12_pc_state_free(d16);
            }
            SilD3d12PcState* d8 = d3d12_pc_state_create_kv(t158, targets[ti], SIL_KV_INT8, 0, "kernels");
            if (d8) {
                SilScalarState* sc = cpu_scalar_create_kv(t158, 1, 0, SIL_KV_INT8);
                float* lr = (float*)malloc((size_t)t158->cfg.vocab_size * sizeof(float));
                float* lt = (float*)malloc((size_t)t158->cfg.vocab_size * sizeof(float));
                int32_t toks[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
                int32_t tr = 0, tg = 0;
                for (int p = 0; p < 8; p++) {
                    tr = cpu_scalar_forward_token(sc, toks[p], p, (p == 7) ? lr : NULL);
                    tg = d3d12_pc_forward_token(d8, toks[p], p, (p == 7) ? lt : NULL);
                }
                float me = 0.0f;
                for (int v = 0; v < t158->cfg.vocab_size; v++) {
                    float d = fabsf(lt[v] - lr[v]);
                    if (d > me) me = d;
                }
                int ok = (tr == tg && me <= 5e-3f);
                printf("  [%s] %-16s %-17s | max_err=%.6f | %s\n",
                       ok ? "PASS" : "FAIL", tnames[ti], "T158 KV-INT8", me, (tr == tg) ? "EXACT" : "DIFF");
                if (!ok) failures++;
                free(lr); free(lt);
                cpu_scalar_free(sc);
                d3d12_pc_state_free(d8);
            }
        }
        /* Burst + Prefill parity on RDNA3 T158 */
        SilD3d12PcState* db = d3d12_pc_state_create_kv(t158, SIL_D3D12_PC_RDNA3, SIL_KV_FP32, 1, "kernels");
        if (db) {
            int32_t btoks[8] = {0}, rtoks[8] = {0};
            SilScalarState* sc = cpu_scalar_create_kv(t158, 1, 0, SIL_KV_FP32);
            int32_t cur = 1;
            for (int p = 0; p < 8; p++) {
                rtoks[p] = cpu_scalar_forward_token(sc, cur, p, NULL);
                cur = rtoks[p];
            }
            d3d12_pc_forward_burst(db, 1, 0, 8, btoks);
            int match = 0;
            for (int p = 0; p < 8; p++) if (btoks[p] == rtoks[p]) match++;
            int ok = (match == 8);
            printf("  [%s] %-34s | match=%d/8\n", ok ? "PASS" : "FAIL", "RDNA3 Burst Decode (8 steps)", match);
            if (!ok) failures++;
            cpu_scalar_free(sc);

            /* Batched B=4 decode parity (3-tok prefill + 4 distinct first tokens x 8 greedy steps = 32/32) */
            {
                const int B = 4, NSTEPS = 8;
                int32_t pfx[3] = { 1, 2, 3 };
                int32_t ftoks[4] = { 4, 5, 6, 7 };
                int32_t ref32[NSTEPS * B];
                int32_t got32[NSTEPS * B];
                for (int b = 0; b < B; b++) {
                    SilScalarState* scb = cpu_scalar_create_kv(t158, 1, 0, SIL_KV_FP32);
                    for (int p = 0; p < 3; p++) cpu_scalar_forward_token(scb, pfx[p], p, NULL);
                    int32_t cur = ftoks[b];
                    for (int s = 0; s < NSTEPS; s++) {
                        cur = cpu_scalar_forward_token(scb, cur, 3 + s, NULL);
                        ref32[s * B + b] = cur;
                    }
                    cpu_scalar_free(scb);
                }
                d3d12_pc_prefill_tokens(db, pfx, 3, 0);
                int brc = d3d12_pc_forward_burst_batch(db, ftoks, 3, B, NSTEPS, 1, 0.0f, 0.0f, 0u, got32);
                int bm = 0;
                if (brc == 0) {
                    for (int i = 0; i < NSTEPS * B; i++) if (got32[i] == ref32[i]) bm++;
                }
                int bok = (brc == 0 && bm == NSTEPS * B);
                printf("  [%s] %-34s | match=%d/32\n", bok ? "PASS" : "FAIL", "RDNA3 Dense T158 Batch B=4", bm);
                if (!bok) failures++;
                int32_t smok[NSTEPS * B];
                int src = d3d12_pc_forward_burst_batch(db, ftoks, 3, B, NSTEPS, 1, 0.8f, 0.05f, 42u, smok);
                int sok = (src == 0);
                for (int i = 0; i < NSTEPS * B && sok; i++) {
                    if (smok[i] < 0 || smok[i] >= t158->cfg.vocab_size) sok = 0;
                }
                printf("  [%s] %-34s | rc=%d\n", sok ? "PASS" : "FAIL", "RDNA3 Dense Batch B=4 Sample Smoke", src);
                if (!sok) failures++;
            }
            d3d12_pc_state_free(db);
        }
    }
#endif
    *failures_out = failures;
}
