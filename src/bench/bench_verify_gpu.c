#include "bench/bench_internal.h"

int bench_verify_legacy_gpu(SilModel* m, const char* draft_path, int n_test,
                            const int32_t* prompt, const int32_t* ref_toks,
                            const float* ref_logits, float* test_logits,
                            int32_t* test_toks) {
    int failures = 0;
    int32_t cur = 0;
    (void)cur;
#if !SIL_HAVE_D3D12 && !SIL_HAVE_OPENCL
    (void)m; (void)n_test; (void)prompt; (void)ref_toks; (void)ref_logits; (void)test_logits; (void)test_toks;
#endif
#if SIL_HAVE_D3D12
    {
        SilKvType dkv[3] = { SIL_KV_FP32, SIL_KV_FP16, SIL_KV_INT8 };
        const char* dnames[3] = { "GCN 1.1 D3D12 (KV-FP32)", "GCN 1.1 D3D12 (KV-FP16)", "GCN 1.1 D3D12 (KV-INT8)" };
        float dtols[3] = { 5e-3f, 0.05f, 0.60f };
        for (int di = 0; di < 3; di++) {
            SilD3d12State* dg = d3d12_state_create_kv(m, dkv[di], "kernels");
            if (!dg) {
                printf("  [SKIP] %s (D3D12 hardware unavailable)\n", dnames[di]);
                continue;
            }
            cur = prompt[0];
            for (int i = 0; i < n_test; i++) {
                int32_t next = d3d12_forward_token(dg, cur, i, (i == n_test - 1) ? test_logits : NULL);
                test_toks[i] = next;
                cur = (i + 1 < 4) ? prompt[i + 1] : next;
            }
            float max_diff = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > max_diff) max_diff = d;
            }
            int tok_match = 1;
            for (int i = 0; i < n_test; i++) if (test_toks[i] != ref_toks[i]) tok_match = 0;
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s (%s)\n",
                   (tok_match && max_diff <= dtols[di]) ? "PASS" : "WARN",
                   dnames[di], max_diff, tok_match ? "100% EXACT" : "MISMATCH", d3d12_device_name(dg));
            if (!tok_match || max_diff > dtols[di] * 2.0f) failures++;
            if (di == 1 && m->cfg.vocab_size >= 4096) {
                cur = prompt[0];
                for (int i = 0; i < n_test; i++) {
                    int32_t next = d3d12_forward_token_hybrid(dg, cur, i, 4, (i == n_test - 1) ? test_logits : NULL);
                    test_toks[i] = next;
                    cur = (i + 1 < 4) ? prompt[i + 1] : next;
                }
                float hdiff = 0.0f;
                for (int v = 0; v < m->cfg.vocab_size; v++) {
                    float d = fabsf(test_logits[v] - ref_logits[v]);
                    if (d > hdiff) hdiff = d;
                }
                int hmatch = 1;
                for (int i = 0; i < n_test; i++) if (test_toks[i] != ref_toks[i]) hmatch = 0;
                printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
                       (hmatch && hdiff <= dtols[di]) ? "PASS" : "WARN",
                       "Hybrid CPU+GPU (LM-Head Split)", hdiff, hmatch ? "100% EXACT" : "MISMATCH");
                if (!hmatch || hdiff > dtols[di] * 2.0f) failures++;
            }
            if (di == 1) {
                int32_t pre_seq[16];
                for (int i = 0; i < 4; i++) pre_seq[i] = prompt[i];
                for (int i = 4; i < n_test; i++) pre_seq[i] = ref_toks[i - 1];
                float* b_logits = (float*)malloc((size_t)4 * (size_t)m->cfg.vocab_size * sizeof(float));
                if (b_logits) {
                    d3d12_state_reset_kv(dg);
                    d3d12_prefill_tokens(dg, pre_seq, n_test - 4, 0);
                    d3d12_forward_batch_tokens(dg, pre_seq + (n_test - 4), 4, n_test - 4, b_logits);
                    int b_arg_ok = 0;
                    for (int k = 0; k < 4; k++) {
                        const float* row = b_logits + (size_t)k * (size_t)m->cfg.vocab_size;
                        int32_t best = 0;
                        float bv = row[0];
                        for (int v = 1; v < m->cfg.vocab_size; v++) {
                            if (row[v] > bv) { bv = row[v]; best = v; }
                        }
                        if (best == ref_toks[(n_test - 4) + k]) b_arg_ok++;
                    }
                    const float* last_row = b_logits + (size_t)3 * (size_t)m->cfg.vocab_size;
                    float bdiff = 0.0f;
                    for (int v = 0; v < m->cfg.vocab_size; v++) {
                        float d = fabsf(last_row[v] - ref_logits[v]);
                        if (d > bdiff) bdiff = d;
                    }
                    int bok = (b_arg_ok == 4 && bdiff <= dtols[di]);
                    printf("  [%s] %-26s | max_logit_err=%.6f | argmax=%d/4 (%s)\n",
                           bok ? "PASS" : "FAIL",
                           "GCN 1.1 D3D12 Batch Verify (4-tok)", bdiff, b_arg_ok,
                           (b_arg_ok == 4) ? "100% EXACT" : "MISMATCH");
                    if (!bok) failures++;
                    free(b_logits);
                }
            }
            if (di >= 1 && m->cfg.max_seq_len >= 132) {
                int32_t sk_toks[129];
                for (int i = 0; i < 129; i++) sk_toks[i] = (i % 64) + 1;
#if SIL_HAVE_JAGUAR && !defined(SIL_SINGLE_THREAD)
                SilJaguarState* sk_cpu = jaguar_state_create_opts(m, 4, 0, dkv[di]);
#else
                SilScalarState* sk_cpu = cpu_scalar_create_kv(m, 1, 0, dkv[di]);
#endif
                float* sk_ref = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
                float* sk_gpu = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
                if (sk_cpu && sk_ref && sk_gpu) {
                    int32_t r_tok = 0, g_tok = 0;
#if SIL_HAVE_JAGUAR && !defined(SIL_SINGLE_THREAD)
                    for (int i = 0; i < 128; i++) jaguar_forward_token(sk_cpu, sk_toks[i], i, NULL);
                    r_tok = jaguar_forward_token(sk_cpu, sk_toks[128], 128, sk_ref);
#else
                    for (int i = 0; i < 128; i++) cpu_scalar_forward_token(sk_cpu, sk_toks[i], i, NULL);
                    r_tok = cpu_scalar_forward_token(sk_cpu, sk_toks[128], 128, sk_ref);
#endif
                    d3d12_state_reset_kv(dg);
                    d3d12_prefill_tokens(dg, sk_toks, 128, 0);
                    g_tok = d3d12_forward_token(dg, sk_toks[128], 128, sk_gpu);
                    float sk_diff = 0.0f;
                    for (int v = 0; v < m->cfg.vocab_size; v++) {
                        float d = fabsf(sk_gpu[v] - sk_ref[v]);
                        if (d > sk_diff) sk_diff = d;
                    }
                    int sk_ok = (r_tok == g_tok && sk_diff <= dtols[di]);
                    printf("  [%s] %-26s | max_logit_err=%.6f | greedy=%s (%d vs %d)\n",
                           sk_ok ? "PASS" : "FAIL",
                           (di == 1) ? "GCN 1.1 Split-K FP16 (pos=128)" : "GCN 1.1 Split-K INT8 (pos=128)",
                           sk_diff, (r_tok == g_tok) ? "100% EXACT" : "MISMATCH", g_tok, r_tok);
                    if (!sk_ok) failures++;
                }
                free(sk_ref); free(sk_gpu);
#if SIL_HAVE_JAGUAR && !defined(SIL_SINGLE_THREAD)
                if (sk_cpu) jaguar_state_free(sk_cpu);
#else
                if (sk_cpu) cpu_scalar_free(sk_cpu);
#endif
            }
            if (m->cfg.max_seq_len >= 540) {
        int32_t st = 1;
        d3d12_forward_token(dg, 1, 512, NULL);
        double st0 = wall_sec();
        for (int i = 0; i < 16; i++) st = d3d12_forward_token(dg, st, 512 + i, NULL);
        double stps_f16 = 16.0 / (wall_sec() - st0);
        double stps_i8 = 0.0;
        SilD3d12State* dg8 = d3d12_state_create_kv(m, SIL_KV_INT8, "kernels");
        if (dg8) {
            d3d12_forward_token(dg8, 1, 512, NULL);
            double si0 = wall_sec();
            for (int i = 0; i < 16; i++) st = d3d12_forward_token(dg8, st, 512 + i, NULL);
            stps_i8 = 16.0 / (wall_sec() - si0);
            d3d12_state_free(dg8);
        }
        printf("  %-32s | FP16=%6.2f tok/s | INT8=%6.2f tok/s\n",
               "GCN 1.1 Split-K ctx=512", stps_f16, stps_i8);
    }
    d3d12_state_free(dg);
        }
    }
#endif

#if SIL_HAVE_OPENCL
    const char* bnames[4] = { "GT 740M Fused", "GT 740M 2-SMX Megakernel", "Intel HD 4000 SLM", "Intel HD 4000 1-WG Mega" };
    SilGpuBackend btypes[4] = { SIL_BACKEND_GT740M, SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000, SIL_BACKEND_HD4000_MEGA };

    for (int b = 0; b < 4; b++) {
        SilGpuState* gpu = gpu_state_create(m, btypes[b], "kernels");
        if (!gpu) {
            printf("  [FAIL] %s init failed!\n", bnames[b]);
            failures++;
            continue;
        }
        cur = prompt[0];
        for (int i = 0; i < n_test; i++) {
            int32_t next = gpu_forward_token(gpu, cur, i, (i == n_test - 1) ? test_logits : NULL);
            test_toks[i] = next;
            cur = (i + 1 < 4) ? prompt[i + 1] : next;
        }
        float max_diff = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > max_diff) max_diff = d;
        }
        int tok_match = 1;
        for (int i = 0; i < n_test; i++) if (test_toks[i] != ref_toks[i]) tok_match = 0;
        printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s (%s)\n",
               (tok_match && max_diff < 5e-3f) ? "PASS" : "WARN",
               bnames[b], max_diff, tok_match ? "100% EXACT" : "MISMATCH", gpu_device_name(gpu));
        if (!tok_match || max_diff > 1e-2f) failures++;
        if (btypes[b] == SIL_BACKEND_GT740M_MEGA || btypes[b] == SIL_BACKEND_HD4000_MEGA) {
            int32_t burst_toks[16] = {0};
            gpu_state_reset_kv(gpu);
            for (int i = 0; i < 3; i++) gpu_forward_token(gpu, prompt[i], i, NULL);
            gpu_forward_tokens_mega(gpu, prompt[3], 3, n_test - 3, burst_toks);
            int bmatch = 1;
            for (int i = 0; i < n_test - 3; i++) {
                if (burst_toks[i] != ref_toks[3 + i]) bmatch = 0;
            }
            const char* blabel = (btypes[b] == SIL_BACKEND_HD4000_MEGA) ? "Intel HD 4000 Mega Burst" : "GT 740M Megakernel Burst";
            printf("  [%s] %-26s | steps=%d | greedy_match=%s\n",
                   bmatch ? "PASS" : "FAIL", blabel, n_test - 3, bmatch ? "100% EXACT" : "MISMATCH");
            if (!bmatch) failures++;
        }
        gpu_state_free(gpu);
    }

    /* GPU Packed FP16 & HD 4000 INT8 KV Cache parity */
    {
        SilGpuBackend kv_btypes[3] = { SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000_MEGA, SIL_BACKEND_HD4000_MEGA };
        SilKvType     kv_qtypes[3] = { SIL_KV_FP16,             SIL_KV_FP16,             SIL_KV_INT8 };
        const char*   kv_names[3]  = { "GT 740M 2-SMX KV-FP16", "Intel HD 4000 1-WG KV-FP16", "Intel HD 4000 1-WG KV-INT8" };
        float         kv_tols[3]   = { 0.05f,                   0.05f,                   0.60f };
        for (int kb = 0; kb < 3; kb++) {
            SilGpuState* gk = gpu_state_create_kv(m, kv_btypes[kb], kv_qtypes[kb], "kernels");
            if (!gk) {
                printf("  [FAIL] %s init failed!\n", kv_names[kb]);
                failures++;
                continue;
            }
            cur = prompt[0];
            for (int i = 0; i < n_test; i++) {
                int32_t next = gpu_forward_token(gk, cur, i, (i == n_test - 1) ? test_logits : NULL);
                test_toks[i] = next;
                cur = (i + 1 < 4) ? prompt[i + 1] : next;
            }
            float md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > md) md = d;
            }
            int matched = 0;
            for (int i = 0; i < n_test; i++) if (test_toks[i] == ref_toks[i]) matched++;
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%d/%d (%s)\n",
                   (matched == n_test && md <= kv_tols[kb]) ? "PASS" : "WARN",
                   kv_names[kb], md, matched, n_test,
                   (matched == n_test) ? "100% EXACT" : "MISMATCH");
            if (matched != n_test || md > kv_tols[kb]) failures++;
            gpu_state_free(gk);
        }
    }

    /* Batched & Megakernel Prompt Prefill Parity (11-tok prefill + 1-tok decode == step-by-step ref) */
    {
        int32_t pre_seq[16];
        for (int i = 0; i < 4; i++) pre_seq[i] = prompt[i];
        for (int i = 4; i < n_test; i++) pre_seq[i] = ref_toks[i - 1];

        SilCpuState* cp = cpu_state_create(m, 2);
        cpu_prefill_tokens(cp, pre_seq, n_test - 1, 0);
        int32_t c_last = cpu_forward_token(cp, pre_seq[n_test - 1], n_test - 1, test_logits);
        cpu_state_free(cp);
        float c_md = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > c_md) c_md = d;
        }
        int c_ok = (c_last == ref_toks[n_test - 1] && c_md <= 1e-4f);
        printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
               c_ok ? "PASS" : "FAIL", "CPU AVX1 Prefill (11+1)", c_md, c_ok ? "100% EXACT" : "MISMATCH");
        if (!c_ok) failures++;

        if (m->cfg.quant_type == SIL_QUANT_T158) {
            SilCpuState* cp8 = cpu_state_create_opts(m, 2, 1, SIL_KV_FP32);
            cpu_prefill_tokens(cp8, pre_seq, n_test - 1, 0);
            int32_t c8_last = cpu_forward_token(cp8, pre_seq[n_test - 1], n_test - 1, test_logits);
            cpu_state_free(cp8);
            float c8_md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > c8_md) c8_md = d;
            }
            int c8_ok = (c8_last == ref_toks[n_test - 1] && c8_md <= 0.5f);
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
                   c8_ok ? "PASS" : "FAIL", "CPU INT8 Prefill (11+1)", c8_md,
                   (c8_last == ref_toks[n_test - 1]) ? "100% EXACT" : "MISMATCH");
            if (!c8_ok) failures++;
        }

        SilGpuBackend pf_btypes[3] = { SIL_BACKEND_GT740M, SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000_MEGA };
        const char* pf_names[3]   = { "GT 740M Vec-LUT Prefill", "GT 740M Mega Prefill", "HD 4000 1-WG Prefill" };
        for (int pb = 0; pb < 3; pb++) {
            SilGpuState* gp = gpu_state_create_kv(m, pf_btypes[pb], SIL_KV_FP32, "kernels");
            if (!gp) {
                printf("  [FAIL] %s init failed!\n", pf_names[pb]);
                failures++;
                continue;
            }
            gpu_prefill_tokens(gp, pre_seq, n_test - 1, 0);
            int32_t g_last = gpu_forward_token(gp, pre_seq[n_test - 1], n_test - 1, test_logits);
            gpu_state_free(gp);
            float g_md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > g_md) g_md = d;
            }
            int g_ok = (g_last == ref_toks[n_test - 1] && g_md <= 5e-3f);
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
                   g_ok ? "PASS" : "FAIL", pf_names[pb], g_md, g_ok ? "100% EXACT" : "MISMATCH");
            if (!g_ok) failures++;
        }
    }

    if (draft_path) {
        SilModel* dm = sil_model_load(draft_path);
        if (dm) {
            SpecEngine* se = spec_engine_create(m, dm, SPEC_DRAFT_CPU_AVX1, 4, "kernels");
            if (se) {
                int32_t spec_out[16];
                int n_gen = spec_generate(se, prompt, 4, n_test - 3, spec_out);
                int match = (n_gen == n_test - 3);
                for (int i = 0; i < n_gen && i < n_test - 3; i++) {
                    if (spec_out[i] != ref_toks[3 + i]) match = 0;
                }
                printf("  [%s] Speculative CPU+GT740M    | gen=%d | accepted=%d/%d | ssd=%d/%d | greedy_match=%s\n",
                       match ? "PASS" : "FAIL", n_gen, se->total_accepted, se->total_drafted,
                       se->ssd_hits, se->ssd_attempts, match ? "100% EXACT" : "MISMATCH");
                if (!match) failures++;
                spec_engine_free(se);
            }
            SpecEngine* se3 = spec_engine_create(m, dm, SPEC_DRAFT_3WAY, 4, "kernels");
            if (se3) {
                int32_t spec_out[16];
                int n_gen = spec_generate(se3, prompt, 4, n_test - 3, spec_out);
                int match = (n_gen == n_test - 3);
                for (int i = 0; i < n_gen && i < n_test - 3; i++) {
                    if (spec_out[i] != ref_toks[3 + i]) match = 0;
                }
                printf("  [%s] Speculative 3-Way Whole   | gen=%d | accepted=%d/%d | ssd=%d/%d alt=%d | greedy_match=%s\n",
                       match ? "PASS" : "FAIL", n_gen, se3->total_accepted, se3->total_drafted,
                       se3->ssd_hits, se3->ssd_attempts, se3->ssd_alt_hits, match ? "100% EXACT" : "MISMATCH");
                if (!match) failures++;
                spec_engine_free(se3);
            }
            sil_model_free(dm);
        }
    }
#else
    (void)draft_path;
#endif
    return failures;
}
