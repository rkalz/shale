#include "core/silicon_format.h"
#include "core/platform.h"
#include "core/bpe.h"
#include "backends/cpu/cpu_scalar.h"
#include "backends/cpu/cpu_avx1.h"
#include "backends/opencl/gpu_engine.h"
#include "backends/backend.h"
#include "runtime/speculative.h"
#include "train/train.h"
#include "eval/eval.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double wall_sec(void) {
    return sil_now_sec();
}

typedef struct {
    int32_t id;
    float   p;
} SampleCand;

static int cmp_cand_desc(const void* a, const void* b) {
    float pa = ((const SampleCand*)a)->p;
    float pb = ((const SampleCand*)b)->p;
    return (pb > pa) - (pb < pa);
}

static int32_t sample_logits(float* logits, int32_t V, float temp, float top_p, float rep_pen,
                             const int32_t* history, int hist_len, uint32_t* rng) {
    if (rep_pen > 1.0001f && history && hist_len > 0) {
        int start = (hist_len > 64) ? (hist_len - 64) : 0;
        for (int i = start; i < hist_len; i++) {
            int32_t t = history[i];
            if (t < 0 || t >= V) continue;
            int dup = 0;
            for (int j = start; j < i; j++) {
                if (history[j] == t) { dup = 1; break; }
            }
            if (!dup) {
                logits[t] = (logits[t] > 0.0f) ? (logits[t] / rep_pen) : (logits[t] * rep_pen);
            }
        }
    }
    if (temp <= 1e-5f) {
        int32_t bi = 0; float bv = logits[0];
        for (int32_t i = 1; i < V; i++) if (logits[i] > bv) { bv = logits[i]; bi = i; }
        return bi;
    }
    float mx = logits[0];
    for (int32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0.0;
    float* probs = (float*)malloc((size_t)V * sizeof(float));
    float max_p = 0.0f;
    for (int32_t i = 0; i < V; i++) {
        float p = expf((logits[i] - mx) / temp);
        probs[i] = p;
        sum += p;
        if (p > max_p) max_p = p;
    }
    float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
    float p_thresh = (max_p * inv_sum) * 1e-4f;
    SampleCand* cands = (SampleCand*)malloc((size_t)V * sizeof(SampleCand));
    int nc = 0;
    for (int32_t i = 0; i < V; i++) {
        float pn = probs[i] * inv_sum;
        if (pn >= p_thresh || i == 0) {
            cands[nc].id = i;
            cands[nc].p  = pn;
            nc++;
        }
    }
    qsort(cands, (size_t)nc, sizeof(SampleCand), cmp_cand_desc);

    float limit = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    double kept_sum = 0.0;
    int kept = 0;
    for (int i = 0; i < nc; i++) {
        kept_sum += cands[i].p;
        kept++;
        if (kept >= 1 && (float)kept_sum >= limit) break;
    }

    *rng ^= *rng << 13; *rng ^= *rng >> 17; *rng ^= *rng << 5;
    double r = ((double)(*rng & 0xFFFFFFu) / (double)0x1000000u) * kept_sum;
    double cdf = 0.0;
    int32_t sel = cands[kept - 1].id;
    for (int i = 0; i < kept; i++) {
        cdf += cands[i].p;
        if (cdf >= r) { sel = cands[i].id; break; }
    }
    free(cands);
    free(probs);
    return sel;
}

static SilKvType parse_kv_type(const char* s) {
    if (s && strcmp(s, "fp16") == 0) return SIL_KV_FP16;
    if (s && strcmp(s, "int8") == 0) return SIL_KV_INT8;
    return SIL_KV_FP32;
}

static int cmd_verify(const char* model_path, const char* draft_path) {
    SilModel* m = sil_model_load(model_path);
    if (!m) { fprintf(stderr, "[VERIFY] Failed to load %s\n", model_path); return 1; }
    printf("[VERIFY] Model: %s (%s, d=%d, L=%d, quant=%s)\n",
           model_path, sil_quant_name(m->cfg.quant_type), m->cfg.d_model, m->cfg.n_layers, sil_quant_name(m->cfg.quant_type));

    const int N_TEST = 12;
    int32_t prompt[4] = { 1, 32, 65, 97 };
    for (int i = 0; i < 4; i++) prompt[i] %= m->cfg.vocab_size;

    float* ref_logits = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
    float* test_logits = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
    int32_t ref_toks[16], test_toks[16];
    (void)test_toks;

    /* 1. CPU AVX1 reference */
    SilCpuState* cpu = cpu_state_create(m, 4);
    int32_t cur = prompt[0];
    for (int i = 0; i < N_TEST; i++) {
        int32_t next = cpu_forward_token(cpu, cur, i, (i == N_TEST - 1) ? ref_logits : NULL);
        ref_toks[i] = next;
        cur = (i + 1 < 4) ? prompt[i + 1] : next;
    }
    cpu_state_free(cpu);
    printf("  [%s] %-28s tokens[0..3]: %d %d %d %d\n",
           "PASS", SIL_HAVE_X86_AVX1 ? "CPU AVX1 (2T Physical-Pinned)" : "Portable C99 Scalar",
           ref_toks[0], ref_toks[1], ref_toks[2], ref_toks[3]);

    int failures = 0;
#if SIL_HAVE_X86_AVX1
    {
        SilScalarState* sc = cpu_scalar_create(m, 1, 0);
        cur = prompt[0];
        for (int i = 0; i < N_TEST; i++) {
            int32_t next = cpu_scalar_forward_token(sc, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
            test_toks[i] = next;
            cur = (i + 1 < 4) ? prompt[i + 1] : next;
        }
        cpu_scalar_free(sc);
        float max_diff_sc = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > max_diff_sc) max_diff_sc = d;
        }
        int smatch = 1;
        for (int i = 0; i < N_TEST; i++) if (test_toks[i] != ref_toks[i]) smatch = 0;
        printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
               (smatch && max_diff_sc < 5e-3f) ? "PASS" : "WARN",
               "Portable C99 Scalar", max_diff_sc, smatch ? "100% EXACT" : "MISMATCH");
        if (!smatch || max_diff_sc > 1e-2f) failures++;
    }

    if (m->cfg.quant_type == SIL_QUANT_T158) {
        SilCpuState* cpu8 = cpu_state_create_ex(m, 2, 1);
        cur = prompt[0];
        for (int i = 0; i < N_TEST; i++) {
            int32_t next = cpu_forward_token(cpu8, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
            test_toks[i] = next;
            cur = (i + 1 < 4) ? prompt[i + 1] : next;
        }
        cpu_state_free(cpu8);
        float max_diff8 = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > max_diff8) max_diff8 = d;
        }
        int matched = 0;
        for (int i = 0; i < N_TEST; i++) if (test_toks[i] == ref_toks[i]) matched++;
        printf("  [%s] CPU SSSE3 pshufb INT8     | max_logit_err=%.6f | greedy_match=%d/%d (%s)\n",
               (max_diff8 <= 0.5f) ? "PASS" : "WARN",
               max_diff8, matched, N_TEST,
               (matched == N_TEST) ? "100% EXACT" : "--fast-int8");
        if (max_diff8 > 0.5f) failures++;
    }

    {
        SilKvType kv_tests[2] = { SIL_KV_FP16, SIL_KV_INT8 };
        const char* kv_labels[2] = { "CPU AVX1 KV-FP16 (F16C)", "CPU AVX1 KV-INT8" };
        float kv_tol[2] = { 0.05f, 0.25f };
        for (int kti = 0; kti < 2; kti++) {
            SilCpuState* ck = cpu_state_create_opts(m, 2, 0, kv_tests[kti]);
            cur = prompt[0];
            for (int i = 0; i < N_TEST; i++) {
                int32_t next = cpu_forward_token(ck, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
                test_toks[i] = next;
                cur = (i + 1 < 4) ? prompt[i + 1] : next;
            }
            cpu_state_free(ck);
            float md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > md) md = d;
            }
            int kmatch = 0;
            for (int i = 0; i < N_TEST; i++) if (test_toks[i] == ref_toks[i]) kmatch++;
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%d/%d (%s)\n",
                   (md <= kv_tol[kti]) ? "PASS" : "WARN",
                   kv_labels[kti], md, kmatch, N_TEST,
                   (kmatch == N_TEST) ? "100% EXACT" : sil_kv_name(kv_tests[kti]));
            if (md > kv_tol[kti]) failures++;
        }
    }
#else
    {
        SilScalarState* sk = cpu_scalar_create_kv(m, 1, 0, SIL_KV_FP16);
        cur = prompt[0];
        for (int i = 0; i < N_TEST; i++) {
            int32_t next = cpu_scalar_forward_token(sk, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
            test_toks[i] = next;
            cur = (i + 1 < 4) ? prompt[i + 1] : next;
        }
        cpu_scalar_free(sk);
        float md = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > md) md = d;
        }
        int kmatch = 0;
        for (int i = 0; i < N_TEST; i++) if (test_toks[i] == ref_toks[i]) kmatch++;
        printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%d/%d (%s)\n",
               (md <= 0.05f) ? "PASS" : "WARN",
               "Portable Scalar KV-FP16", md, kmatch, N_TEST,
               (kmatch == N_TEST) ? "100% EXACT" : "fp16");
        if (md > 0.05f) failures++;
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
        for (int i = 0; i < N_TEST; i++) {
            int32_t next = gpu_forward_token(gpu, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
            test_toks[i] = next;
            cur = (i + 1 < 4) ? prompt[i + 1] : next;
        }
        float max_diff = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > max_diff) max_diff = d;
        }
        int tok_match = 1;
        for (int i = 0; i < N_TEST; i++) if (test_toks[i] != ref_toks[i]) tok_match = 0;
        printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s (%s)\n",
               (tok_match && max_diff < 5e-3f) ? "PASS" : "WARN",
               bnames[b], max_diff, tok_match ? "100% EXACT" : "MISMATCH", gpu_device_name(gpu));
        if (!tok_match || max_diff > 1e-2f) failures++;
        if (btypes[b] == SIL_BACKEND_GT740M_MEGA || btypes[b] == SIL_BACKEND_HD4000_MEGA) {
            int32_t burst_toks[16] = {0};
            gpu_state_reset_kv(gpu);
            for (int i = 0; i < 3; i++) gpu_forward_token(gpu, prompt[i], i, NULL);
            gpu_forward_tokens_mega(gpu, prompt[3], 3, N_TEST - 3, burst_toks);
            int bmatch = 1;
            for (int i = 0; i < N_TEST - 3; i++) {
                if (burst_toks[i] != ref_toks[3 + i]) bmatch = 0;
            }
            const char* blabel = (btypes[b] == SIL_BACKEND_HD4000_MEGA) ? "Intel HD 4000 Mega Burst" : "GT 740M Megakernel Burst";
            printf("  [%s] %-26s | steps=%d | greedy_match=%s\n",
                   bmatch ? "PASS" : "FAIL", blabel, N_TEST - 3, bmatch ? "100% EXACT" : "MISMATCH");
            if (!bmatch) failures++;
        }
        gpu_state_free(gpu);
    }

    /* GPU Packed FP16 & HD 4000 INT8 KV Cache parity */
    {
        SilGpuBackend kv_btypes[3] = { SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000_MEGA, SIL_BACKEND_HD4000_MEGA };
        SilKvType     kv_qtypes[3] = { SIL_KV_FP16,             SIL_KV_FP16,             SIL_KV_INT8 };
        const char*   kv_names[3]  = { "GT 740M 2-SMX KV-FP16", "Intel HD 4000 1-WG KV-FP16", "Intel HD 4000 1-WG KV-INT8" };
        float         kv_tols[3]   = { 0.05f,                   0.05f,                   0.25f };
        for (int kb = 0; kb < 3; kb++) {
            SilGpuState* gk = gpu_state_create_kv(m, kv_btypes[kb], kv_qtypes[kb], "kernels");
            if (!gk) {
                printf("  [FAIL] %s init failed!\n", kv_names[kb]);
                failures++;
                continue;
            }
            cur = prompt[0];
            for (int i = 0; i < N_TEST; i++) {
                int32_t next = gpu_forward_token(gk, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
                test_toks[i] = next;
                cur = (i + 1 < 4) ? prompt[i + 1] : next;
            }
            float md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > md) md = d;
            }
            int matched = 0;
            for (int i = 0; i < N_TEST; i++) if (test_toks[i] == ref_toks[i]) matched++;
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%d/%d (%s)\n",
                   (matched == N_TEST && md <= kv_tols[kb]) ? "PASS" : "WARN",
                   kv_names[kb], md, matched, N_TEST,
                   (matched == N_TEST) ? "100% EXACT" : "MISMATCH");
            if (matched != N_TEST || md > kv_tols[kb]) failures++;
            gpu_state_free(gk);
        }
    }

    /* Batched & Megakernel Prompt Prefill Parity (11-tok prefill + 1-tok decode == step-by-step ref) */
    {
        int32_t pre_seq[16];
        for (int i = 0; i < 4; i++) pre_seq[i] = prompt[i];
        for (int i = 4; i < N_TEST; i++) pre_seq[i] = ref_toks[i - 1];

        SilCpuState* cp = cpu_state_create(m, 2);
        cpu_prefill_tokens(cp, pre_seq, N_TEST - 1, 0);
        int32_t c_last = cpu_forward_token(cp, pre_seq[N_TEST - 1], N_TEST - 1, test_logits);
        cpu_state_free(cp);
        float c_md = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > c_md) c_md = d;
        }
        int c_ok = (c_last == ref_toks[N_TEST - 1] && c_md <= 1e-4f);
        printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
               c_ok ? "PASS" : "FAIL", "CPU AVX1 Prefill (11+1)", c_md, c_ok ? "100% EXACT" : "MISMATCH");
        if (!c_ok) failures++;

        if (m->cfg.quant_type == SIL_QUANT_T158) {
            SilCpuState* cp8 = cpu_state_create_opts(m, 2, 1, SIL_KV_FP32);
            cpu_prefill_tokens(cp8, pre_seq, N_TEST - 1, 0);
            int32_t c8_last = cpu_forward_token(cp8, pre_seq[N_TEST - 1], N_TEST - 1, test_logits);
            cpu_state_free(cp8);
            float c8_md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > c8_md) c8_md = d;
            }
            int c8_ok = (c8_last == ref_toks[N_TEST - 1] && c8_md <= 0.5f);
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
                   c8_ok ? "PASS" : "FAIL", "CPU INT8 Prefill (11+1)", c8_md,
                   (c8_last == ref_toks[N_TEST - 1]) ? "100% EXACT" : "MISMATCH");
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
            gpu_prefill_tokens(gp, pre_seq, N_TEST - 1, 0);
            int32_t g_last = gpu_forward_token(gp, pre_seq[N_TEST - 1], N_TEST - 1, test_logits);
            gpu_state_free(gp);
            float g_md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > g_md) g_md = d;
            }
            int g_ok = (g_last == ref_toks[N_TEST - 1] && g_md <= 5e-3f);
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
                int n_gen = spec_generate(se, prompt, 4, N_TEST - 3, spec_out);
                int match = (n_gen == N_TEST - 3);
                for (int i = 0; i < n_gen && i < N_TEST - 3; i++) {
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
                int n_gen = spec_generate(se3, prompt, 4, N_TEST - 3, spec_out);
                int match = (n_gen == N_TEST - 3);
                for (int i = 0; i < n_gen && i < N_TEST - 3; i++) {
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

    free(ref_logits);
    free(test_logits);
    sil_model_free(m);
    return failures ? 1 : 0;
}

static void bench_one_model(const SilModel* m, const char* label, int n_tokens) {
    double active_mb = (double)sil_model_active_bytes(m) / (1024.0 * 1024.0);
    double active_gb = (double)sil_model_active_bytes(m) / 1e9;
    printf("\n--- %s [%s] (active=%.2f MB/tok) ---\n", label, sil_quant_name(m->cfg.quant_type), active_mb);

    /* CPU 1T, 2T-Physical, 4T-HT */
    int tmodes[3] = { 1, 2, 4 };
    const char* tlabels[3] = { "CPU AVX1 (1T)", "CPU AVX1 (2T Physical-Pinned)", "CPU AVX1 (4T HT)" };
    for (int ti = 0; ti < 3; ti++) {
        SilCpuState* cpu = cpu_state_create(m, tmodes[ti]);
        for (int w = 0; w < 3; w++) cpu_forward_token(cpu, w + 1, w, NULL);
        double t0 = wall_sec();
        int32_t tok = 1;
        for (int i = 0; i < n_tokens; i++) tok = cpu_forward_token(cpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
        double dt = wall_sec() - t0;
        double tps = (double)n_tokens / dt;
        double gbps = tps * active_gb;
        double sp = cpu_get_ffn_sparsity(cpu);
        if (ti == 0) {
            printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
                   tlabels[ti], tps, 1000.0 / tps, gbps, sp);
        } else {
            printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n", tlabels[ti], tps, 1000.0 / tps, gbps);
        }
        cpu_state_free(cpu);
    }

#if SIL_HAVE_X86_AVX1
    if (m->cfg.quant_type == SIL_QUANT_T158) {
        const char* ilabels[3] = { "CPU SSSE3 INT8 (1T)", "CPU SSSE3 INT8 (2T Physical-Pin)", "CPU SSSE3 INT8 (4T HT)" };
        for (int ti = 0; ti < 3; ti++) {
            SilCpuState* cpu8 = cpu_state_create_ex(m, tmodes[ti], 1);
            for (int w = 0; w < 3; w++) cpu_forward_token(cpu8, w + 1, w, NULL);
            double t0 = wall_sec();
            int32_t tok = 1;
            for (int i = 0; i < n_tokens; i++) tok = cpu_forward_token(cpu8, tok, i % (m->cfg.max_seq_len - 1), NULL);
            double dt = wall_sec() - t0;
            double tps = (double)n_tokens / dt;
            double gbps = tps * active_gb;
            double sp = cpu_get_ffn_sparsity(cpu8);
            if (ti == 0) {
                printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
                       ilabels[ti], tps, 1000.0 / tps, gbps, sp);
            } else {
                printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n", ilabels[ti], tps, 1000.0 / tps, gbps);
            }
            cpu_state_free(cpu8);
        }
    }
#endif

#if SIL_HAVE_OPENCL
    /* GPU Backends */
    SilGpuBackend btypes[4] = { SIL_BACKEND_HD4000, SIL_BACKEND_HD4000_MEGA, SIL_BACKEND_GT740M, SIL_BACKEND_GT740M_MEGA };
    const char* blabels[4]  = { "Intel HD 4000 (SLM Zero-Copy)", "Intel HD 4000 (1-WG Megakernel)", "GT 740M (Fused sm_35 PTX)", "GT 740M (2-SMX Megakernel)" };
    for (int b = 0; b < 4; b++) {
        SilGpuState* gpu = gpu_state_create(m, btypes[b], "kernels");
        if (!gpu) { printf("  %-32s | FAILED\n", blabels[b]); continue; }
        gpu_warmup(gpu);
        int is_hd = (btypes[b] == SIL_BACKEND_HD4000 || btypes[b] == SIL_BACKEND_HD4000_MEGA);
        double bw_cap = is_hd ? 12.59 : 12.83;
        double t0 = wall_sec();
        int32_t tok = 1;
        for (int i = 0; i < n_tokens; i++) tok = gpu_forward_token(gpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
        double dt = wall_sec() - t0;
        double tps = (double)n_tokens / dt;
        double gbps = tps * active_gb;
        double pct = gbps / bw_cap * 100.0;
        printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% HW BW)\n",
               blabels[b], tps, 1000.0 / tps, gbps, pct);
        if ((btypes[b] == SIL_BACKEND_GT740M_MEGA || btypes[b] == SIL_BACKEND_HD4000_MEGA) &&
            n_tokens <= 256 && n_tokens < m->cfg.max_seq_len) {
            int32_t burst_toks[256];
            gpu_state_reset_kv(gpu);
            double tb0 = wall_sec();
            gpu_forward_tokens_mega(gpu, 1, 0, n_tokens, burst_toks);
            double dtb = wall_sec() - tb0;
            double tps_b = (double)n_tokens / dtb;
            double gbps_b = tps_b * active_gb;
            double pct_b = gbps_b / bw_cap * 100.0;
            const char* mblabel = is_hd ? "Intel HD 4000 (1-WG Mega Burst)" : "GT 740M (2-SMX Mega Burst)";
            printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% HW BW)\n",
                   mblabel, tps_b, 1000.0 / tps_b, gbps_b, pct_b);
        }
        gpu_state_free(gpu);
    }

    if (m->cfg.n_layers == 10 && m->cfg.d_model == 320 && m->cfg.quant_type == SIL_QUANT_T158) {
        SilModel m512 = *m;
        m512.cfg.max_seq_len = 512;
        int32_t pre128[128];
        for (int i = 0; i < 128; i++) pre128[i] = (i * 17 + 3) % m512.cfg.vocab_size;

        printf("\n  [Prefill 128-tok Prompt & Long-Context ctx=512/1024 Summary (13M T158)]\n");
#if SIL_HAVE_X86_AVX1
        {
            int p_threads[2] = { 2, 4 };
            const char* p_labels[2] = { "CPU SSSE3 INT8 Prefill (2T)", "CPU SSSE3 INT8 Prefill (4T)" };
            for (int ti = 0; ti < 2; ti++) {
                SilCpuState* cp = cpu_state_create_opts(&m512, p_threads[ti], 1, SIL_KV_FP32);
                if (cp) {
                    cpu_prefill_tokens(cp, pre128, 32, 0);
                    double tp0 = wall_sec();
                    for (int r = 0; r < 3; r++) {
                        cpu_state_reset_kv(cp);
                        cpu_prefill_tokens(cp, pre128, 128, 0);
                    }
                    double dtp = (wall_sec() - tp0) / 3.0;
                    printf("  %-32s | %7.2f tok/s | %6.2f ms (128-tok prefill)\n",
                           p_labels[ti], 128.0 / dtp, dtp * 1000.0);
                    cpu_state_free(cp);
                }
            }
        }
#endif
        {
            SilGpuBackend pb[3] = { SIL_BACKEND_GT740M, SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000_MEGA };
            const char* pl[3] = { "GT 740M Vec-LUT Prefill (K=8)", "GT 740M 2-SMX Mega Prefill", "Intel HD 4000 1-WG Prefill" };
            for (int pi = 0; pi < 3; pi++) {
                SilGpuState* gp = gpu_state_create_kv(&m512, pb[pi], SIL_KV_FP32, "kernels");
                if (!gp) continue;
                gpu_prefill_tokens(gp, pre128, 32, 0);
                double tp0 = wall_sec();
                for (int r = 0; r < 3; r++) {
                    gpu_prefill_tokens(gp, pre128, 128, 0);
                }
                double dtp = (wall_sec() - tp0) / 3.0;
                printf("  %-32s | %7.2f tok/s | %6.2f ms (128-tok prefill)\n",
                       pl[pi], 128.0 / dtp, dtp * 1000.0);
                gpu_state_free(gp);
            }
        }
        {
            int32_t* pre384 = (int32_t*)malloc(384u * sizeof(int32_t));
            int32_t btoks[64];
            for (int i = 0; i < 384; i++) pre384[i] = (i * 19 + 5) % m512.cfg.vocab_size;
            {
                double tps_740[2] = { 0.0, 0.0 };
                SilKvType kvt740[2] = { SIL_KV_FP32, SIL_KV_FP16 };
                for (int kv = 0; kv < 2; kv++) {
                    SilGpuState* gk = gpu_state_create_kv(&m512, SIL_BACKEND_GT740M_MEGA, kvt740[kv], "kernels");
                    if (!gk) continue;
                    gpu_prefill_tokens(gk, pre384, 384, 0);
                    gpu_forward_tokens_mega(gk, 1, 384, 64, btoks);
                    double tk0 = wall_sec();
                    for (int r = 0; r < 2; r++) gpu_forward_tokens_mega(gk, 1, 384, 64, btoks);
                    tps_740[kv] = 64.0 / ((wall_sec() - tk0) / 2.0);
                    gpu_state_free(gk);
                }
                printf("  %-32s | FP32=%7.2f (%.2f MB) | FP16=%7.2f tok/s (%.2f MB)\n",
                       "GT 740M Burst ctx=512", tps_740[0],
                       (double)sil_kv_cache_bytes(&m512.cfg, SIL_KV_FP32) / (1024.0 * 1024.0),
                       tps_740[1],
                       (double)sil_kv_cache_bytes(&m512.cfg, SIL_KV_FP16) / (1024.0 * 1024.0));
            }
            {
                double tps_hd[3] = { 0.0, 0.0, 0.0 };
                SilKvType kvthd[3] = { SIL_KV_FP32, SIL_KV_FP16, SIL_KV_INT8 };
                for (int kv = 0; kv < 3; kv++) {
                    SilGpuState* gk = gpu_state_create_kv(&m512, SIL_BACKEND_HD4000_MEGA, kvthd[kv], "kernels");
                    if (!gk) continue;
                    gpu_prefill_tokens(gk, pre384, 384, 0);
                    gpu_forward_tokens_mega(gk, 1, 384, 16, btoks);
                    double tk0 = wall_sec();
                    for (int r = 0; r < 2; r++) gpu_forward_tokens_mega(gk, 1, 384, 16, btoks);
                    tps_hd[kv] = 16.0 / ((wall_sec() - tk0) / 2.0);
                    gpu_state_free(gk);
                }
                printf("  %-32s | FP32=%7.2f (%.2f MB) | FP16=%7.2f (%.2f MB) | INT8=%7.2f tok/s (%.2f MB)\n",
                       "Intel HD 4000 Burst ctx=512", tps_hd[0],
                       (double)sil_kv_cache_bytes(&m512.cfg, SIL_KV_FP32) / (1024.0 * 1024.0),
                       tps_hd[1],
                       (double)sil_kv_cache_bytes(&m512.cfg, SIL_KV_FP16) / (1024.0 * 1024.0),
                       tps_hd[2],
                       (double)sil_kv_cache_bytes(&m512.cfg, SIL_KV_INT8) / (1024.0 * 1024.0));
            }
            free(pre384);

            SilModel m1024 = *m;
            m1024.cfg.max_seq_len = 1024;
            int32_t* pre896 = (int32_t*)malloc(896u * sizeof(int32_t));
            for (int i = 0; i < 896; i++) pre896[i] = (i * 23 + 7) % m1024.cfg.vocab_size;
            {
                double tps_740[2] = { 0.0, 0.0 };
                SilKvType kvt740[2] = { SIL_KV_FP32, SIL_KV_FP16 };
                for (int kv = 0; kv < 2; kv++) {
                    SilGpuState* gk = gpu_state_create_kv(&m1024, SIL_BACKEND_GT740M_MEGA, kvt740[kv], "kernels");
                    if (!gk) continue;
                    gpu_prefill_tokens(gk, pre896, 896, 0);
                    gpu_forward_tokens_mega(gk, 1, 896, 64, btoks);
                    double tk0 = wall_sec();
                    for (int r = 0; r < 2; r++) gpu_forward_tokens_mega(gk, 1, 896, 64, btoks);
                    tps_740[kv] = 64.0 / ((wall_sec() - tk0) / 2.0);
                    gpu_state_free(gk);
                }
                printf("  %-32s | FP32=%7.2f (%.2f MB) | FP16=%7.2f tok/s (%.2f MB)\n",
                       "GT 740M Burst ctx=1024", tps_740[0],
                       (double)sil_kv_cache_bytes(&m1024.cfg, SIL_KV_FP32) / (1024.0 * 1024.0),
                       tps_740[1],
                       (double)sil_kv_cache_bytes(&m1024.cfg, SIL_KV_FP16) / (1024.0 * 1024.0));
            }
            {
                double tps_hd[2] = { 0.0, 0.0 };
                SilKvType kvthd[2] = { SIL_KV_FP32, SIL_KV_INT8 };
                for (int kv = 0; kv < 2; kv++) {
                    SilGpuState* gk = gpu_state_create_kv(&m1024, SIL_BACKEND_HD4000_MEGA, kvthd[kv], "kernels");
                    if (!gk) continue;
                    gpu_prefill_tokens(gk, pre896, 896, 0);
                    gpu_forward_tokens_mega(gk, 1, 896, 16, btoks);
                    double tk0 = wall_sec();
                    for (int r = 0; r < 2; r++) gpu_forward_tokens_mega(gk, 1, 896, 16, btoks);
                    tps_hd[kv] = 16.0 / ((wall_sec() - tk0) / 2.0);
                    gpu_state_free(gk);
                }
                printf("  %-32s | FP32=%7.2f (%.2f MB) | INT8=%7.2f tok/s (%.2f MB)\n",
                       "Intel HD 4000 Burst ctx=1024", tps_hd[0],
                       (double)sil_kv_cache_bytes(&m1024.cfg, SIL_KV_FP32) / (1024.0 * 1024.0),
                       tps_hd[1],
                       (double)sil_kv_cache_bytes(&m1024.cfg, SIL_KV_INT8) / (1024.0 * 1024.0));
            }
            free(pre896);
            fflush(stdout);
        }
    }
    fflush(stdout);
#endif
}

static int cmd_bench(const char* model_path, const char* draft_path) {
    SilModel* base = sil_model_load(model_path);
    if (!base) { fprintf(stderr, "[BENCH] Cannot load %s\n", model_path); return 1; }

    printf("===========================================================================\n");
    printf(" Shale Hardware Benchmark Suite (GT 740M=12.83 GB/s, HD4000=12.59 GB/s)\n");
    printf("===========================================================================\n");

    if (base->cfg.quant_type == SIL_QUANT_FP32) {
        SilModel* q4   = sil_model_quantize(base, SIL_QUANT_Q4_0);
        SilModel* t158 = sil_model_quantize(base, SIL_QUANT_T158);
        bench_one_model(base, "Target Model", 40);
        bench_one_model(q4,   "Target Model", 60);
        bench_one_model(t158, "Target Model", 60);

        if (draft_path) {
            SilModel* draft = sil_model_load(draft_path);
            if (draft) {
                const char* sname[3] = {
                    "Speculative (CPU AVX1 Draft + GT740M)",
                    "Speculative (HD 4000 Draft + GT740M)",
                    "Speculative (3-Way CPU+HD4000+740M)"
                };
                SpecDraftDevice sdev[3] = { SPEC_DRAFT_CPU_AVX1, SPEC_DRAFT_HD4000, SPEC_DRAFT_3WAY };
                int32_t prompt[4] = { 1, 10, 20, 30 };
                int32_t out_toks[128];
                printf("\n--- Heterogeneous Speculative Decoding (Target=%s, Draft=%s) ---\n",
                       sil_quant_name(t158->cfg.quant_type), sil_quant_name(draft->cfg.quant_type));
                for (int i = 0; i < 3; i++) {
                    SpecEngine* se = spec_engine_create(t158, draft, sdev[i], 4, "kernels");
                    if (!se) continue;
                    gpu_warmup(se->target_gpu);
                    if (se->draft_gpu) gpu_warmup(se->draft_gpu);
                    spec_generate(se, prompt, 4, 80, out_toks);
                    double tps = (double)se->total_generated / se->elapsed_sec;
                    double acc = se->total_drafted > 0 ? (100.0 * se->total_accepted / se->total_drafted) : 0.0;
                    if (se->ssd_attempts > 0) {
                        printf("  %-38s | %7.2f tok/s | accept=%4.1f%% (%d/%d) | ssd=%d/%d alt=%d\n",
                               sname[i], tps, acc, se->total_accepted, se->total_drafted,
                               se->ssd_hits, se->ssd_attempts, se->ssd_alt_hits);
                    } else {
                        printf("  %-38s | %7.2f tok/s | accept=%4.1f%% (%d/%d)\n",
                               sname[i], tps, acc, se->total_accepted, se->total_drafted);
                    }
                    spec_engine_free(se);
                }
                sil_model_free(draft);
            }
        }
        sil_model_free(q4);
        sil_model_free(t158);
    } else {
        bench_one_model(base, "Target Model", 60);
        if (draft_path) {
            SilModel* draft = sil_model_load(draft_path);
            if (draft) {
                const char* sname[3] = {
                    "Speculative (CPU AVX1 Draft + GT740M)",
                    "Speculative (HD 4000 Draft + GT740M)",
                    "Speculative (3-Way CPU+HD4000+740M)"
                };
                SpecDraftDevice sdev[3] = { SPEC_DRAFT_CPU_AVX1, SPEC_DRAFT_HD4000, SPEC_DRAFT_3WAY };
                int32_t prompt[4] = { 1, 10, 20, 30 };
                int32_t out_toks[128];
                printf("\n--- Heterogeneous Speculative Decoding ---\n");
                for (int i = 0; i < 3; i++) {
                    SpecEngine* se = spec_engine_create(base, draft, sdev[i], 4, "kernels");
                    if (!se) continue;
                    gpu_warmup(se->target_gpu);
                    if (se->draft_gpu) gpu_warmup(se->draft_gpu);
                    spec_generate(se, prompt, 4, 80, out_toks);
                    double tps = (double)se->total_generated / se->elapsed_sec;
                    double acc = se->total_drafted > 0 ? (100.0 * se->total_accepted / se->total_drafted) : 0.0;
                    if (se->ssd_attempts > 0) {
                        printf("  %-38s | %7.2f tok/s | accept=%4.1f%% (%d/%d) | ssd=%d/%d alt=%d\n",
                               sname[i], tps, acc, se->total_accepted, se->total_drafted,
                               se->ssd_hits, se->ssd_attempts, se->ssd_alt_hits);
                    } else {
                        printf("  %-38s | %7.2f tok/s | accept=%4.1f%% (%d/%d)\n",
                               sname[i], tps, acc, se->total_accepted, se->total_drafted);
                    }
                    spec_engine_free(se);
                }
                sil_model_free(draft);
            }
        }
    }
    sil_model_free(base);

    /* 110M Parameter Stress Benchmark (Synthetic) */
    SilConfig cfg110 = {0};
    cfg110.vocab_size = 4096;
    cfg110.d_model = 720;
    cfg110.n_layers = 12;
    cfg110.n_heads = 15;
    cfg110.n_kv_heads = 3;
    cfg110.head_dim = 48;
    cfg110.d_ff = 2000;
    cfg110.max_seq_len = 128;
    cfg110.rope_theta = 10000.0f;
    cfg110.rms_eps = 1e-5f;
    cfg110.tied_embeddings = 1;

    cfg110.quant_type = SIL_QUANT_T158;
    SilModel* m110_t = sil_model_create_synthetic(&cfg110, 777);
    bench_one_model(m110_t, "Stress-110M (109.9M params)", 20);
    sil_model_free(m110_t);

    cfg110.quant_type = SIL_QUANT_Q4_0;
    SilModel* m110_q = sil_model_create_synthetic(&cfg110, 777);
    bench_one_model(m110_q, "Stress-110M (109.9M params)", 20);
    sil_model_free(m110_q);

    return 0;
}

static int cmd_bench_power(const char* model_path, double dur_sec) {
    SilModel* m = sil_model_load(model_path);
    if (!m) { fprintf(stderr, "[POWER] Cannot load %s\n", model_path); return 1; }
    if (dur_sec < 0.5) dur_sec = 0.5;
    if (dur_sec > 30.0) dur_sec = 30.0;

    SilPowerInfo p0;
    sil_query_power_info(&p0);
    printf("==================================================================================\n");
    printf(" Shale Efficiency, Power & KV-Cache Benchmark (duration=%.1fs/backend)\n", dur_sec);
    printf("==================================================================================\n");
    printf("Host Power State : %s",
           (p0.ac_online == 1) ? "AC Online" : ((p0.ac_online == 0) ? "Battery" : "Unknown"));
    if (p0.battery_pct >= 0) printf(" (%d%% charge", p0.battery_pct);
    if (p0.remaining_mwh > 0) printf(", %u mWh remaining", p0.remaining_mwh);
    if (p0.battery_pct >= 0) printf(")");
    if (p0.discharging && p0.discharge_mw > 0) printf(" | Live Draw: %.2f W", (double)p0.discharge_mw / 1000.0);
    printf("\n");

    SilConfig c_kv = m->cfg;
    printf("KV Cache Footprint (%s, L=%d, kv_heads=%d, head_dim=%d):\n",
           sil_quant_name(m->cfg.quant_type), c_kv.n_layers, c_kv.n_kv_heads, c_kv.head_dim);
    int ctxs[3] = { 256, 512, 1024 };
    for (int ci = 0; ci < 3; ci++) {
        c_kv.max_seq_len = ctxs[ci];
        double mb_f32 = (double)sil_kv_cache_bytes(&c_kv, SIL_KV_FP32) / (1024.0 * 1024.0);
        double mb_f16 = (double)sil_kv_cache_bytes(&c_kv, SIL_KV_FP16) / (1024.0 * 1024.0);
        double mb_i8  = (double)sil_kv_cache_bytes(&c_kv, SIL_KV_INT8) / (1024.0 * 1024.0);
        printf("  ctx=%-4d | FP32=%5.2f MB | FP16=%5.2f MB (%.1fx) | INT8=%5.2f MB (%.1fx)\n",
               ctxs[ci], mb_f32, mb_f16, mb_f32 / mb_f16, mb_i8, mb_f32 / mb_i8);
    }

    printf("\n  %-30s | %9s | %7s | %8s | %9s | %s\n",
           "Backend", "tok/s", "ms/tok", "CPU_util", "tok/CPU-s", "dGPU / Live Power");
    printf("  -------------------------------+-----------+---------+----------+-----------+------------------\n");

    /* CPU matrix runs (sequential) */
    const char* clabels[8] = {
        "CPU AVX1 (1T)", "CPU AVX1 (2T)", "CPU AVX1 (4T)",
        "CPU SSSE3 INT8 (1T)", "CPU SSSE3 INT8 (2T)", "CPU SSSE3 INT8 (4T)",
        "CPU INT8 (2T, KV-FP16 ctx512)", "CPU INT8 (2T, KV-INT8 ctx512)"
    };
    int cthreads[8]    = { 1, 2, 4, 1, 2, 4, 2, 2 };
    int cfint8[8]      = { 0, 0, 0, 1, 1, 1, 1, 1 };
    SilKvType ckv[8]   = { SIL_KV_FP32, SIL_KV_FP32, SIL_KV_FP32, SIL_KV_FP32, SIL_KV_FP32, SIL_KV_FP32, SIL_KV_FP16, SIL_KV_INT8 };
    int32_t orig_seq   = m->cfg.max_seq_len;

    for (int ci = 0; ci < 8; ci++) {
        if (cfint8[ci] && m->cfg.quant_type != SIL_QUANT_T158) continue;
        ((SilModel*)m)->cfg.max_seq_len = (ci >= 6) ? 512 : orig_seq;
        SilCpuState* cpu = cpu_state_create_opts(m, cthreads[ci], cfint8[ci], ckv[ci]);
        if (!cpu) continue;
        for (int w = 0; w < 4; w++) cpu_forward_token(cpu, w + 1, w, NULL);
        SilPowerInfo ps, pe;
        sil_query_power_info(&ps);
        double cpu0 = sil_process_cpu_sec();
        double w0 = wall_sec();
        double w_end = w0 + dur_sec;
        int n = 0;
        int32_t tok = 1;
        while (wall_sec() < w_end || n < 20) {
            tok = cpu_forward_token(cpu, tok, n % (m->cfg.max_seq_len - 1), NULL);
            n++;
        }
        double w1 = wall_sec();
        double cpu1 = sil_process_cpu_sec();
        sil_query_power_info(&pe);
        double dw = w1 - w0;
        double dcpu = cpu1 - cpu0;
        double tps = (double)n / dw;
        double util = (dw > 1e-6) ? (100.0 * dcpu / dw) : 0.0;
        double t_per_cpusec = (dcpu > 1e-6) ? ((double)n / dcpu) : tps;
        if (pe.discharging && pe.discharge_mw > 0) {
            double watts = (double)pe.discharge_mw / 1000.0;
            printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | NO  | %.2fW (%.1f tok/W)\n",
                   clabels[ci], tps, 1000.0 / tps, util, t_per_cpusec, watts, tps / watts);
        } else {
            printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | NO  | AC (low-power CPU)\n",
                   clabels[ci], tps, 1000.0 / tps, util, t_per_cpusec);
        }
        cpu_state_free(cpu);
    }
    ((SilModel*)m)->cfg.max_seq_len = orig_seq;

#if SIL_HAVE_OPENCL
    SilGpuBackend gtypes[2] = { SIL_BACKEND_HD4000_MEGA, SIL_BACKEND_GT740M_MEGA };
    const char* glabels[2]  = { "Intel HD 4000 (1-WG Mega)", "GT 740M (2-SMX Mega)" };
    const char* gblabels[2] = { "Intel HD 4000 (1-WG Burst)", "GT 740M (2-SMX Burst)" };
    int g_dgpus[2] = { 0, 1 };
    for (int gi = 0; gi < 2; gi++) {
        SilGpuState* gpu = gpu_state_create(m, gtypes[gi], "kernels");
        if (!gpu) continue;
        gpu_warmup(gpu);
        SilPowerInfo ps, pe;
        sil_query_power_info(&ps);
        double cpu0 = sil_process_cpu_sec();
        double w0 = wall_sec();
        double w_end = w0 + dur_sec;
        int n = 0;
        int32_t tok = 1;
        while (wall_sec() < w_end || n < 20) {
            tok = gpu_forward_token(gpu, tok, n % (m->cfg.max_seq_len - 1), NULL);
            n++;
        }
        double w1 = wall_sec();
        double cpu1 = sil_process_cpu_sec();
        sil_query_power_info(&pe);
        double dw = w1 - w0, dcpu = cpu1 - cpu0;
        double tps = (double)n / dw, util = 100.0 * dcpu / dw;
        double t_per_cpusec = (dcpu > 1e-6) ? ((double)n / dcpu) : tps;
        if (pe.discharging && pe.discharge_mw > 0) {
            double watts = (double)pe.discharge_mw / 1000.0;
            printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | %-3s | %.2fW (%.1f tok/W)\n",
                   glabels[gi], tps, 1000.0 / tps, util, t_per_cpusec, g_dgpus[gi] ? "YES" : "NO", watts, tps / watts);
        } else {
            printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | %-3s | AC (%s)\n",
                   glabels[gi], tps, 1000.0 / tps, util, t_per_cpusec,
                   g_dgpus[gi] ? "YES" : "NO", g_dgpus[gi] ? "dGPU active" : "iGPU only");
        }

        int burst_step = (m->cfg.max_seq_len > 64) ? 64 : (m->cfg.max_seq_len - 1);
        if (burst_step >= 16) {
            int32_t btoks[256];
            gpu_state_reset_kv(gpu);
            cpu0 = sil_process_cpu_sec();
            w0 = wall_sec();
            w_end = w0 + dur_sec;
            n = 0;
            while (wall_sec() < w_end || n < burst_step) {
                gpu_state_reset_kv(gpu);
                gpu_forward_tokens_mega(gpu, 1, 0, burst_step, btoks);
                n += burst_step;
            }
            w1 = wall_sec();
            cpu1 = sil_process_cpu_sec();
            sil_query_power_info(&pe);
            dw = w1 - w0; dcpu = cpu1 - cpu0;
            tps = (double)n / dw; util = 100.0 * dcpu / dw;
            t_per_cpusec = (dcpu > 1e-6) ? ((double)n / dcpu) : tps;
            if (pe.discharging && pe.discharge_mw > 0) {
                double watts = (double)pe.discharge_mw / 1000.0;
                printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | %-3s | %.2fW (%.1f tok/W)\n",
                       gblabels[gi], tps, 1000.0 / tps, util, t_per_cpusec, g_dgpus[gi] ? "YES" : "NO", watts, tps / watts);
            } else {
                printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | %-3s | AC (%s)\n",
                       gblabels[gi], tps, 1000.0 / tps, util, t_per_cpusec,
                       g_dgpus[gi] ? "YES" : "NO", g_dgpus[gi] ? "dGPU active" : "iGPU only");
            }
        }
        gpu_state_free(gpu);
    }
#endif

    sil_model_free(m);
    return 0;
}

typedef struct {
    const char* name;
    int32_t     d_model;
    int32_t     n_layers;
    int32_t     n_heads;
    int32_t     n_kv_heads;
    int32_t     head_dim;
    int32_t     d_ff;
    int32_t     vocab_size;
    int         n_toks;
    int         gpu_burst;
    int         hd4k_burst;
} BenchShapeSpec;

static double shape_total_params_m(const SilConfig* c) {
    double d = (double)c->d_model;
    double q = (double)(c->n_heads * c->head_dim);
    double kv = (double)(c->n_kv_heads * c->head_dim);
    double ff = (double)c->d_ff;
    double per_layer = 2.0 * d + 2.0 * d * q + 2.0 * d * kv + 3.0 * d * ff;
    return ((double)c->vocab_size * d + (double)c->n_layers * per_layer + d) / 1e6;
}

static double shape_total_mem_mb(const SilModel* m) {
    size_t emb_bytes = (size_t)m->cfg.vocab_size * (size_t)m->cfg.d_model * sizeof(float);
    size_t act_bytes = sil_model_active_bytes(m);
    size_t kv_bytes  = sil_kv_cache_bytes(&m->cfg, SIL_KV_FP32);
    return (double)(emb_bytes + act_bytes + kv_bytes) / (1024.0 * 1024.0);
}

static void shape_bench_cpu(const SilModel* m, int fast_int8, int threads, int n_toks, const char* label) {
    double active_gb = (double)sil_model_active_bytes(m) / 1e9;
    SilCpuState* cpu = cpu_state_create_ex(m, threads, fast_int8);
    if (!cpu) { printf("  %-32s | OOM\n", label); fflush(stdout); return; }
    for (int w = 0; w < 2; w++) cpu_forward_token(cpu, w + 1, w, NULL);
    double t0 = wall_sec();
    int32_t tok = 1;
    for (int i = 0; i < n_toks; i++) tok = cpu_forward_token(cpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
    double dt = wall_sec() - t0;
    double tps = (double)n_toks / dt;
    if (threads == 1) {
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
               label, tps, 1000.0 / tps, tps * active_gb, cpu_get_ffn_sparsity(cpu));
    } else {
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s\n",
               label, tps, 1000.0 / tps, tps * active_gb);
    }
    fflush(stdout);
    cpu_state_free(cpu);
}

#if SIL_HAVE_OPENCL
static void shape_bench_gpu(const SilModel* m, SilGpuBackend backend, const char* label,
                            int n_toks, int burst_steps, const char* burst_label) {
    double active_gb = (double)sil_model_active_bytes(m) / 1e9;
    SilGpuState* gpu = gpu_state_create(m, backend, "kernels");
    if (!gpu) { printf("  %-32s | SKIP (VRAM / driver limit)\n", label); fflush(stdout); return; }
    for (int w = 0; w < 2; w++) gpu_forward_token(gpu, w + 1, w, NULL);
    gpu_state_reset_kv(gpu);

    int is_hd = (backend == SIL_BACKEND_HD4000 || backend == SIL_BACKEND_HD4000_MEGA);
    double bw_cap = is_hd ? 12.59 : 12.83;
    double t0 = wall_sec();
    int32_t tok = 1;
    for (int i = 0; i < n_toks; i++) tok = gpu_forward_token(gpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
    double dt = wall_sec() - t0;
    double tps = (double)n_toks / dt;
    double gbps = tps * active_gb;
    printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% HW BW)\n",
           label, tps, 1000.0 / tps, gbps, gbps / bw_cap * 100.0);
    fflush(stdout);

    if ((backend == SIL_BACKEND_GT740M_MEGA || backend == SIL_BACKEND_HD4000_MEGA) &&
        burst_steps > 0 && burst_steps < m->cfg.max_seq_len && burst_steps <= 256 && burst_label) {
        int32_t btoks[256];
        gpu_state_reset_kv(gpu);
        double tb0 = wall_sec();
        gpu_forward_tokens_mega(gpu, 1, 0, burst_steps, btoks);
        double dtb = wall_sec() - tb0;
        double tps_b = (double)burst_steps / dtb;
        double gbps_b = tps_b * active_gb;
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% HW BW)\n",
               burst_label, tps_b, 1000.0 / tps_b, gbps_b, gbps_b / bw_cap * 100.0);
        fflush(stdout);
    }
    gpu_state_free(gpu);
}
#endif

static int cmd_bench_shapes(void) {
    static const BenchShapeSpec shapes[4] = {
        { "SmolLM2-135M",  576,  30,  9, 3, 64, 1536,  49152, 20, 16, 6 },
        { "SmolLM2-360M",  960,  32, 15, 5, 64, 2560,  49152, 12, 10, 0 },
        { "Qwen2.5-0.5B",  896,  24, 14, 2, 64, 4864, 151936, 10,  8, 0 },
        { "TinyLlama-1.1B",2048, 22, 32, 4, 64, 5632,  32000,  6,  4, 0 }
    };

    printf("==================================================================================\n");
    printf(" Shale Industry Small-LLM Shape Benchmark Suite (Synthetic T158 & Q4_0 Weights)\n");
    printf(" Hardware: Core i5-3337U | GT 740M 2GB (12.83 GB/s) | Intel HD 4000 (12.59 GB/s)\n");
    printf(" Note: Synthetic weights measure memory/compute speed & parity (not quality).\n");
    printf("==================================================================================\n");

    int failures = 0;
    for (int si = 0; si < 4; si++) {
        const BenchShapeSpec* sp = &shapes[si];
        int quants[2] = { SIL_QUANT_T158, SIL_QUANT_Q4_0 };
        for (int qi = 0; qi < 2; qi++) {
            SilConfig cfg = {0};
            cfg.vocab_size      = sp->vocab_size;
            cfg.d_model         = sp->d_model;
            cfg.n_layers        = sp->n_layers;
            cfg.n_heads         = sp->n_heads;
            cfg.n_kv_heads      = sp->n_kv_heads;
            cfg.head_dim        = sp->head_dim;
            cfg.d_ff            = sp->d_ff;
            cfg.max_seq_len     = 128;
            cfg.rope_theta      = 10000.0f;
            cfg.rms_eps         = 1e-5f;
            cfg.quant_type      = quants[qi];
            cfg.tied_embeddings = 1;

            SilModel* m = sil_model_create_synthetic_direct(&cfg, 2027u + (uint32_t)si);
            if (!m) {
                printf("\n--- %s [%s]: host OOM ---\n", sp->name, sil_quant_name(cfg.quant_type));
                failures++;
                continue;
            }
            double active_mb = (double)sil_model_active_bytes(m) / (1024.0 * 1024.0);
            double mem_mb    = shape_total_mem_mb(m);
            double params_m  = shape_total_params_m(&cfg);
            int32_t q_dim    = cfg.n_heads * cfg.head_dim;
            int32_t kv_dim   = cfg.n_kv_heads * cfg.head_dim;
            int     hd4k_ok  = (cfg.d_model <= 1024 && q_dim <= 1024 && cfg.d_ff <= 2048 && kv_dim <= 256);
            (void)hd4k_ok;

            printf("\n--- %s (%.1fM params | d=%d L=%d H=%d/%d hd=%d ff=%d V=%d) [%s] ---\n",
                   sp->name, params_m, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads,
                   cfg.head_dim, cfg.d_ff, cfg.vocab_size, sil_quant_name(cfg.quant_type));
            printf("  Footprint: active=%.2f MB/tok | total_mem=%.2f MB (emb=%.2f MB + weights + KV ctx=128)\n",
                   active_mb, mem_mb, (double)cfg.vocab_size * cfg.d_model * sizeof(float) / (1024.0 * 1024.0));
            fflush(stdout);

            /* Parity verification on SmolLM2-135M T158 across CPU & both GPUs */
            if (si == 0 && cfg.quant_type == SIL_QUANT_T158) {
                float* ref_l  = (float*)malloc((size_t)cfg.vocab_size * sizeof(float));
                float* test_l = (float*)malloc((size_t)cfg.vocab_size * sizeof(float));
                int32_t ref_t = 0;
                SilCpuState* cref = cpu_state_create_ex(m, 2, 0);
                for (int p = 0; p < 4; p++) ref_t = cpu_forward_token(cref, 10 + p, p, (p == 3) ? ref_l : NULL);
                cpu_state_free(cref);
                (void)ref_t;

#if SIL_HAVE_X86_AVX1
                SilCpuState* c8 = cpu_state_create_ex(m, 2, 1);
                int32_t t8 = 0;
                for (int p = 0; p < 4; p++) t8 = cpu_forward_token(c8, 10 + p, p, (p == 3) ? test_l : NULL);
                cpu_state_free(c8);
                float md8 = 0.0f;
                for (int32_t v = 0; v < cfg.vocab_size; v++) {
                    float d = fabsf(test_l[v] - ref_l[v]);
                    if (d > md8) md8 = d;
                }
                int ok8 = (md8 <= 0.50f && t8 == ref_t);
                printf("  [VERIFY %s] CPU SSSE3 INT8       | max_logit_err=%.6f | greedy=%s\n",
                       ok8 ? "PASS" : "FAIL", md8, (t8 == ref_t) ? "EXACT" : "DIFF");
                if (!ok8) failures++;
#endif
#if SIL_HAVE_OPENCL
                SilGpuBackend vb[2] = { SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000_MEGA };
                const char* vn[2]   = { "GT 740M 2-SMX Mega", "Intel HD 4000 1-WG Mega" };
                for (int vi = 0; vi < 2; vi++) {
                    SilGpuState* gv = gpu_state_create(m, vb[vi], "kernels");
                    if (!gv) continue;
                    int32_t gt = 0;
                    for (int p = 0; p < 4; p++) gt = gpu_forward_token(gv, 10 + p, p, (p == 3) ? test_l : NULL);
                    gpu_state_free(gv);
                    float mdg = 0.0f;
                    for (int32_t v = 0; v < cfg.vocab_size; v++) {
                        float d = fabsf(test_l[v] - ref_l[v]);
                        if (d > mdg) mdg = d;
                    }
                    int okg = (mdg <= 1e-3f && gt == ref_t);
                    printf("  [VERIFY %s] %-18s | max_logit_err=%.6f | greedy=%s\n",
                           okg ? "PASS" : "FAIL", vn[vi], mdg, (gt == ref_t) ? "EXACT" : "MISMATCH");
                    if (!okg) failures++;
                }
#endif
                free(ref_l);
                free(test_l);
                fflush(stdout);
            }

            shape_bench_cpu(m, 0, 2, sp->n_toks, "CPU AVX1 (2T Physical-Pinned)");
            shape_bench_cpu(m, 0, 4, sp->n_toks, "CPU AVX1 (4T HT)");
#if SIL_HAVE_X86_AVX1
            if (cfg.quant_type == SIL_QUANT_T158) {
                shape_bench_cpu(m, 1, 1, sp->n_toks, "CPU SSSE3 INT8 (1T)");
                shape_bench_cpu(m, 1, 2, sp->n_toks, "CPU SSSE3 INT8 (2T Physical-Pin)");
                shape_bench_cpu(m, 1, 4, sp->n_toks, "CPU SSSE3 INT8 (4T HT)");
            }
#endif
#if SIL_HAVE_OPENCL
            if (cfg.quant_type == SIL_QUANT_T158) {
                shape_bench_gpu(m, SIL_BACKEND_HD4000, "Intel HD 4000 (SLM Zero-Copy)", sp->n_toks, 0, NULL);
                if (hd4k_ok) {
                    shape_bench_gpu(m, SIL_BACKEND_HD4000_MEGA, "Intel HD 4000 (1-WG Megakernel)",
                                    sp->n_toks, sp->hd4k_burst, "Intel HD 4000 (1-WG Mega Burst)");
                }
                shape_bench_gpu(m, SIL_BACKEND_GT740M, "GT 740M (Fused sm_35 PTX)", sp->n_toks, 0, NULL);
                shape_bench_gpu(m, SIL_BACKEND_GT740M_MEGA, "GT 740M (2-SMX Megakernel)",
                                sp->n_toks, sp->gpu_burst, "GT 740M (2-SMX Mega Burst)");
            } else {
                if (hd4k_ok) {
                    shape_bench_gpu(m, SIL_BACKEND_HD4000, "Intel HD 4000 (SLM Zero-Copy)", sp->n_toks, 0, NULL);
                    shape_bench_gpu(m, SIL_BACKEND_HD4000_MEGA, "Intel HD 4000 (1-WG Megakernel)",
                                    sp->n_toks, sp->hd4k_burst, "Intel HD 4000 (1-WG Mega Burst)");
                }
                shape_bench_gpu(m, SIL_BACKEND_GT740M, "GT 740M (Fused sm_35 PTX)", sp->n_toks, 0, NULL);
                if (cfg.d_ff <= 2048) {
                    shape_bench_gpu(m, SIL_BACKEND_GT740M_MEGA, "GT 740M (2-SMX Megakernel)",
                                    sp->n_toks, sp->gpu_burst, "GT 740M (2-SMX Mega Burst)");
                }
            }
#endif
            sil_model_free(m);
        }
    }
    return failures ? 1 : 0;
}

static void st_run_scalar(const SilModel* m, SilKvType kv, const int32_t* toks, int n_toks,
                          float* out_logits, int32_t* out_next) {
    SilScalarState* sc = cpu_scalar_create_kv(m, 1, 0, kv);
    int32_t cur = toks[0];
    for (int i = 0; i < n_toks; i++) {
        int32_t next = cpu_scalar_forward_token(sc, cur, i, (i == n_toks - 1) ? out_logits : NULL);
        out_next[i] = next;
        cur = (i + 1 < n_toks) ? toks[i + 1] : next;
    }
    cpu_scalar_free(sc);
}

#if SIL_HAVE_X86_AVX1
static void st_run_avx(const SilModel* m, int fast_int8, SilKvType kv, const int32_t* toks, int n_toks,
                       float* out_logits, int32_t* out_next) {
    SilCpuState* cpu = cpu_state_create_opts(m, 2, fast_int8, kv);
    int32_t cur = toks[0];
    for (int i = 0; i < n_toks; i++) {
        int32_t next = cpu_forward_token(cpu, cur, i, (i == n_toks - 1) ? out_logits : NULL);
        out_next[i] = next;
        cur = (i + 1 < n_toks) ? toks[i + 1] : next;
    }
    cpu_state_free(cpu);
}
#endif

static void st_check_logits(const char* label, const float* ref, const float* test, int V,
                            const int32_t* ref_next, const int32_t* test_next, int n_toks,
                            float tol, int require_exact, int* failures) {
    float md = 0.0f;
    int non_finite = 0;
    for (int v = 0; v < V; v++) {
        if (!isfinite(test[v]) || !isfinite(ref[v])) { non_finite = 1; break; }
        float d = fabsf(test[v] - ref[v]);
        if (d > md) md = d;
    }
    int matched = 0;
    for (int i = 0; i < n_toks; i++) {
        if (test_next[i] == ref_next[i]) matched++;
    }
    int ok = !non_finite && (md <= tol) && (!require_exact || matched == n_toks);
    printf("  [%s] %-34s | max_err=%.6f | match=%d/%d\n",
           ok ? "PASS" : "FAIL", label, md, matched, n_toks);
    if (!ok) (*failures)++;
}

static int cmd_self_test(void) {
    printf("[SELF-TEST] Running self-contained Shale verification suite...\n");
    int failures = 0;

    SilConfig cfg = {0};
    cfg.vocab_size = 256;
    cfg.d_model = 160;
    cfg.n_layers = 2;
    cfg.n_heads = 5;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 32;
    cfg.d_ff = 320;
    cfg.max_seq_len = 64;
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps = 1e-5f;
    cfg.quant_type = SIL_QUANT_FP32;
    cfg.tied_embeddings = 1;

    SilModel* fp32 = sil_model_create_synthetic(&cfg, 12345u);
    SilModel* q4   = fp32 ? sil_model_quantize(fp32, SIL_QUANT_Q4_0) : NULL;
    SilModel* t158 = fp32 ? sil_model_quantize(fp32, SIL_QUANT_T158) : NULL;

    SilConfig cfg_flags = cfg;
    cfg_flags.use_subln = 1;
    cfg_flags.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP;
    SilModel* fp32_flags = sil_model_create_synthetic(&cfg_flags, 54321u);
    SilModel* t158_flags = fp32_flags ? sil_model_quantize(fp32_flags, SIL_QUANT_T158) : NULL;

    if (!fp32 || !q4 || !t158 || !fp32_flags || !t158_flags) {
        fprintf(stderr, "  [FAIL] Synthetic model allocation failed\n");
        sil_model_free(t158_flags);
        sil_model_free(fp32_flags);
        sil_model_free(t158);
        sil_model_free(q4);
        sil_model_free(fp32);
        return 1;
    }

    const int32_t seq8[8] = { 1, 17, 42, 99, 130, 200, 12, 77 };
    const int V = cfg.vocab_size;
    float* ref_logits  = (float*)malloc((size_t)V * sizeof(float));
    float* test_logits = (float*)malloc((size_t)V * sizeof(float));
    int32_t ref_next[8], test_next[8];

    /* 1. .sil save/load round-trip check */
    const char* tmp_sil = "shale_selftest_tmp.sil";
    if (sil_model_save(t158, tmp_sil) != 0) {
        printf("  [FAIL] .sil save failed\n");
        failures++;
    } else {
        SilModel* reloaded = sil_model_load(tmp_sil);
        remove(tmp_sil);
        if (!reloaded) {
            printf("  [FAIL] .sil load failed\n");
            failures++;
        } else {
            st_run_scalar(t158, SIL_KV_FP32, seq8, 6, ref_logits, ref_next);
            st_run_scalar(reloaded, SIL_KV_FP32, seq8, 6, test_logits, test_next);
            st_check_logits("SIL save/load round-trip", ref_logits, test_logits, V,
                            ref_next, test_next, 6, 1e-6f, 1, &failures);
            sil_model_free(reloaded);
        }
    }

    /* 2. Portable C99 Scalar KV quantization parity + byte sizing */
    size_t kv32 = sil_kv_cache_bytes(&cfg, SIL_KV_FP32);
    size_t kv16 = sil_kv_cache_bytes(&cfg, SIL_KV_FP16);
    size_t kv8  = sil_kv_cache_bytes(&cfg, SIL_KV_INT8);
    int kv_sz_ok = (kv16 * 2u == kv32) && (kv8 < kv16);
    printf("  [%s] %-34s | fp32=%zu fp16=%zu int8=%zu bytes\n",
           kv_sz_ok ? "PASS" : "FAIL", "KV Cache size calculation", kv32, kv16, kv8);
    if (!kv_sz_ok) failures++;

    st_run_scalar(t158, SIL_KV_FP32, seq8, 8, ref_logits, ref_next);
    st_run_scalar(t158, SIL_KV_FP16, seq8, 8, test_logits, test_next);
    st_check_logits("Scalar T158 KV-FP16", ref_logits, test_logits, V, ref_next, test_next, 8, 0.05f, 1, &failures);
    st_run_scalar(t158, SIL_KV_INT8, seq8, 8, test_logits, test_next);
    st_check_logits("Scalar T158 KV-INT8", ref_logits, test_logits, V, ref_next, test_next, 8, 0.15f, 1, &failures);
    {
        SilScalarState* spf = cpu_scalar_create_kv(t158, 1, 0, SIL_KV_FP32);
        cpu_scalar_prefill_tokens(spf, seq8, 7, 0);
        int32_t s_last = cpu_scalar_forward_token(spf, seq8[7], 7, test_logits);
        cpu_scalar_free(spf);
        st_check_logits("Scalar T158 Prefill (7+1)", ref_logits, test_logits, V, &ref_next[7], &s_last, 1, 1e-5f, 1, &failures);
    }

#if SIL_HAVE_X86_AVX1
    /* 3. Native x86 AVX1/F16C/SSSE3 parity across FP32, Q4_0, T158, Arch Flags & KV */
    st_run_scalar(fp32, SIL_KV_FP32, seq8, 8, ref_logits, ref_next);
    st_run_avx(fp32, 0, SIL_KV_FP32, seq8, 8, test_logits, test_next);
    st_check_logits("CPU AVX1 FP32 vs Scalar", ref_logits, test_logits, V, ref_next, test_next, 8, 1e-4f, 1, &failures);

    st_run_scalar(q4, SIL_KV_FP32, seq8, 8, ref_logits, ref_next);
    st_run_avx(q4, 0, SIL_KV_FP32, seq8, 8, test_logits, test_next);
    st_check_logits("CPU AVX1 Q4_0 vs Scalar", ref_logits, test_logits, V, ref_next, test_next, 8, 1e-4f, 1, &failures);

    st_run_scalar(t158, SIL_KV_FP32, seq8, 8, ref_logits, ref_next);
    st_run_avx(t158, 0, SIL_KV_FP32, seq8, 8, test_logits, test_next);
    st_check_logits("CPU AVX1 T158 vs Scalar", ref_logits, test_logits, V, ref_next, test_next, 8, 1e-4f, 1, &failures);

    {
        SilCpuState* cpf = cpu_state_create_opts(t158, 2, 0, SIL_KV_FP32);
        cpu_prefill_tokens(cpf, seq8, 7, 0);
        int32_t a_last = cpu_forward_token(cpf, seq8[7], 7, test_logits);
        cpu_state_free(cpf);
        st_check_logits("CPU AVX1 Prefill (7+1)", ref_logits, test_logits, V, &ref_next[7], &a_last, 1, 1e-4f, 1, &failures);
    }

    st_run_avx(t158, 0, SIL_KV_FP16, seq8, 8, test_logits, test_next);
    st_check_logits("CPU AVX1 KV-FP16 (F16C)", ref_logits, test_logits, V, ref_next, test_next, 8, 0.05f, 1, &failures);

    st_run_avx(t158, 0, SIL_KV_INT8, seq8, 8, test_logits, test_next);
    st_check_logits("CPU AVX1 KV-INT8 (SSE4.1)", ref_logits, test_logits, V, ref_next, test_next, 8, 0.15f, 1, &failures);

    st_run_avx(t158, 1, SIL_KV_FP32, seq8, 8, test_logits, test_next);
    st_check_logits("CPU SSSE3 INT8 (--fast-int8)", ref_logits, test_logits, V, ref_next, test_next, 8, 0.50f, 0, &failures);

    {
        SilCpuState* cp8 = cpu_state_create_opts(t158, 2, 1, SIL_KV_FP32);
        cpu_prefill_tokens(cp8, seq8, 7, 0);
        int32_t i8_last = cpu_forward_token(cp8, seq8[7], 7, test_logits);
        cpu_state_free(cp8);
        st_check_logits("CPU SSSE3 INT8 Prefill (7+1)", ref_logits, test_logits, V, &ref_next[7], &i8_last, 1, 0.50f, 0, &failures);
    }

    st_run_scalar(t158_flags, SIL_KV_FP32, seq8, 6, ref_logits, ref_next);
    st_run_avx(t158_flags, 0, SIL_KV_FP32, seq8, 6, test_logits, test_next);
    st_check_logits("CPU AVX1 T158 SubLN+QKNorm+VRes+Cap", ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
#endif

    /* 4. BPE train + save/load + encode/decode round-trip */
    const char* tmp_corp = "shale_selftest_corpus.txt";
    const char* tmp_bpe  = "shale_selftest_tmp.silbpe";
    FILE* cf = fopen(tmp_corp, "wb");
    if (!cf) {
        printf("  [FAIL] Cannot create temp BPE corpus\n");
        failures++;
    } else {
        const char* sample_lines =
            "Once upon a time, a little brown dog ran across the green meadow.\n"
            "The quick brown fox jumps over the lazy dog near the quiet river.\n"
            "Shale runs fast on constrained silicon with zero external dependencies.\n";
        for (int r = 0; r < 24; r++) fwrite(sample_lines, 1, strlen(sample_lines), cf);
        fclose(cf);

        SilBpe* bpe = bpe_train(tmp_corp, 300, 8192);
        remove(tmp_corp);
        if (!bpe || bpe_save(bpe, tmp_bpe) != 0) {
            printf("  [FAIL] BPE train/save failed\n");
            failures++;
            bpe_free(bpe);
        } else {
            bpe_free(bpe);
            SilBpe* loaded_bpe = bpe_load(tmp_bpe);
            remove(tmp_bpe);
            const char* phrase = "The quick brown fox jumps over the lazy dog. Shale runs fast on 2013 silicon!";
            int32_t ids[256];
            char decoded[512];
            size_t dpos = 0;
            int bpe_ok = 0;
            if (loaded_bpe) {
                int32_t nids = bpe_encode(loaded_bpe, phrase, strlen(phrase), ids, 256);
                for (int32_t i = 0; i < nids; i++) {
                    int32_t tlen = 0;
                    const char* s = bpe_decode_token(loaded_bpe, ids[i], &tlen);
                    if (s && tlen > 0 && dpos + (size_t)tlen < sizeof(decoded)) {
                        memcpy(decoded + dpos, s, (size_t)tlen);
                        dpos += (size_t)tlen;
                    }
                }
                decoded[dpos] = '\0';
                bpe_ok = (nids > 0 && strcmp(phrase, decoded) == 0);
                printf("  [%s] %-34s | tokens=%d/%zu bytes\n",
                       bpe_ok ? "PASS" : "FAIL", "BPE train/save/load/round-trip",
                       (int)nids, strlen(phrase));
                bpe_free(loaded_bpe);
            } else {
                printf("  [FAIL] BPE reload failed\n");
            }
            if (!bpe_ok) failures++;
        }
    }

    free(ref_logits);
    free(test_logits);
    sil_model_free(t158_flags);
    sil_model_free(fp32_flags);
    sil_model_free(t158);
    sil_model_free(q4);
    sil_model_free(fp32);

    if (failures == 0) {
        printf("[SELF-TEST] ALL CHECKS PASSED\n");
        return 0;
    }
    printf("[SELF-TEST] FAILED (%d check(s))\n", failures);
    return 1;
}

static int load_sft_dataset(const SilBpe* bpe, const char* path, int32_t S,
                            int32_t** out_in, int32_t** out_tgt, size_t* out_n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[SFT] Cannot open %s\n", path); return -1; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 0) { fclose(f); return -1; }
    char* raw = (char*)malloc((size_t)fsz + 2u);
    size_t nr_read = fread(raw, 1, (size_t)fsz, f);
    fclose(f);

    /* Strip \r into clean \n text */
    char* clean = (char*)malloc(nr_read + 2u);
    size_t clen = 0;
    for (size_t i = 0; i < nr_read; i++) {
        if (raw[i] != '\r') clean[clen++] = raw[i];
    }
    clean[clen] = '\0';
    free(raw);

    size_t cap = 64, count = 0;
    int32_t* in_arr  = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* tgt_arr = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* ptoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int32_t* rtoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));

    char* cur = clean;
    while (*cur) {
        while (*cur == '\n' || *cur == ' ' || *cur == '\t') cur++;
        if (!*cur) break;
        char* end = strstr(cur, "\n\n");
        if (end) { *end = '\0'; }
        else { end = cur + strlen(cur); }

        const char* asst = NULL;
        for (const char* p = strstr(cur, "Assistant:"); p; p = strstr(p + 10, "Assistant:")) {
            asst = p;
        }
        if (asst) {
            const char* split = asst + 10; /* include "Assistant:" */
            if (*split == ' ') split++;    /* and trailing space */
            size_t plen_b = (size_t)(split - cur);
            size_t rlen_b = strlen(split);
            int32_t np = bpe_encode(bpe, cur, plen_b, ptoks, S - 2);
            int32_t nr = bpe_encode(bpe, split, rlen_b, rtoks, S);
            if (np >= 1 && nr >= 1) {
                if (np + nr > S) nr = S - np;
                if (nr >= 1) {
                    rtoks[nr++] = BPE_EOS_ID;
                    if (count >= cap) {
                        cap *= 2u;
                        in_arr  = (int32_t*)realloc(in_arr,  cap * (size_t)S * sizeof(int32_t));
                        tgt_arr = (int32_t*)realloc(tgt_arr, cap * (size_t)S * sizeof(int32_t));
                    }
                    int32_t* dst_i = in_arr  + count * (size_t)S;
                    int32_t* dst_t = tgt_arr + count * (size_t)S;
                    for (int32_t k = 0; k < S; k++) { dst_i[k] = BPE_EOS_ID; dst_t[k] = -1; }
                    for (int32_t k = 0; k < np - 1; k++) { dst_i[k] = ptoks[k]; dst_t[k] = -1; }
                    dst_i[np - 1] = ptoks[np - 1];
                    dst_t[np - 1] = rtoks[0];
                    for (int32_t j = 0; j < nr - 1 && (np + j) < S; j++) {
                        dst_i[np + j] = rtoks[j];
                        dst_t[np + j] = rtoks[j + 1];
                    }
                    count++;
                }
            }
        }
        cur = (*end == '\0' && (size_t)(end - clean) < clen) ? (end + 2) : end;
    }

    free(ptoks); free(rtoks); free(clean);
    *out_in  = in_arr;
    *out_tgt = tgt_arr;
    *out_n   = count;
    return (count > 0) ? 0 : -1;
}

static void run_generate(const SilModel* m, const SilBpe* bpe, const char* backend_str,
                         const char* draft_path, const char* prompt, int max_new,
                         float temp, float top_p, float rep_pen, int fast_int8,
                         SilKvType kv_type, uint32_t seed, int chat_fmt) {
    int32_t cap = m->cfg.max_seq_len > 512 ? m->cfg.max_seq_len : 512;
    int32_t* ptoks = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    char* fmt_buf = NULL;
    const char* use_prompt = prompt;
    if (chat_fmt) {
        size_t fl = strlen(prompt) + 32u;
        fmt_buf = (char*)malloc(fl);
        snprintf(fmt_buf, fl, "User: %s\nAssistant: ", prompt);
        use_prompt = fmt_buf;
    }
    int32_t plen = bpe_encode(bpe, use_prompt, strlen(use_prompt), ptoks, cap);
    if (plen <= 0) { ptoks[0] = 0; plen = 1; }

    printf("%s", chat_fmt ? use_prompt : prompt);
    fflush(stdout);
    free(fmt_buf);

    if (strcmp(backend_str, "spec_cpu") == 0 || strcmp(backend_str, "spec_hd4000") == 0 || strcmp(backend_str, "spec_3way") == 0) {
        if (!draft_path) { fprintf(stderr, "\n[GEN] --draft required for speculative backend!\n"); free(ptoks); return; }
        SilModel* dm = sil_model_load(draft_path);
        if (dm && m->cfg.max_seq_len > dm->cfg.max_seq_len) dm->cfg.max_seq_len = m->cfg.max_seq_len;
        SpecDraftDevice sdev = SPEC_DRAFT_CPU_AVX1;
        if (strcmp(backend_str, "spec_hd4000") == 0) sdev = SPEC_DRAFT_HD4000;
        else if (strcmp(backend_str, "spec_3way") == 0) sdev = SPEC_DRAFT_3WAY;
        SpecEngine* se = spec_engine_create(m, dm, sdev, 4, "kernels");
        if (!se) { fprintf(stderr, "\n[GEN] Speculative backend requires OpenCL.\n"); if (dm) sil_model_free(dm); free(ptoks); return; }
        int32_t* out = (int32_t*)malloc((size_t)max_new * sizeof(int32_t));
        int gen = spec_generate(se, ptoks, plen, max_new, out);
        for (int i = 0; i < gen; i++) {
            if (out[i] == BPE_EOS_ID) break;
            int32_t len = 0;
            const char* s = bpe_decode_token(bpe, out[i], &len);
            fwrite(s, 1, (size_t)len, stdout);
        }
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s, draft accept %.1f%% | ctx=%d)\n",
               gen, se->elapsed_sec, gen / se->elapsed_sec,
               se->total_drafted > 0 ? 100.0 * se->total_accepted / se->total_drafted : 0.0,
               m->cfg.max_seq_len);
        free(out);
        spec_engine_free(se);
        sil_model_free(dm);
        free(ptoks);
        return;
    }

    SilEngine* eng = sil_engine_create_ex(m, backend_str, 4, fast_int8, kv_type, "kernels");
    if (!eng) {
        fprintf(stderr, "\n[GEN] Failed to initialize backend '%s'.\n", backend_str);
        free(ptoks);
        return;
    }

    int need_logits = (temp > 1e-5f || rep_pen > 1.0001f);
    float* logits = need_logits ? (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float)) : NULL;
    int32_t* history = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    int hist_len = 0;
    for (int i = 0; i < plen && hist_len < cap; i++) history[hist_len++] = ptoks[i];
    uint32_t rng = seed ? seed : sil_seed_from_clock();
    int32_t pos = 0, tok = ptoks[0];
    int n_pre = plen - 1;
    if (n_pre > m->cfg.max_seq_len - 1) n_pre = m->cfg.max_seq_len - 1;
    if (n_pre < 0) n_pre = 0;
    double dt_pre = 0.0;
    if (n_pre > 0) {
        double tp0 = wall_sec();
        sil_engine_prefill(eng, ptoks, n_pre, 0);
        dt_pre = wall_sec() - tp0;
        pos = n_pre;
    }
    tok = ptoks[n_pre];
    double t0 = wall_sec();
    int gen = 0;
    char tail[16] = {0};
    for (int i = 0; i < max_new && pos < m->cfg.max_seq_len - 1; i++) {
        int32_t next = sil_engine_forward_token(eng, tok, pos, logits);
        if (logits) next = sample_logits(logits, m->cfg.vocab_size, temp, top_p, rep_pen, history, hist_len, &rng);
        if (hist_len < cap) history[hist_len++] = next;
        pos++;
        gen++;
        if (next == BPE_EOS_ID) break;
        int32_t len = 0;
        const char* s = bpe_decode_token(bpe, next, &len);
        if (chat_fmt && len > 0 && len < 15) {
            size_t tl = strlen(tail);
            if (tl + (size_t)len >= sizeof(tail)) {
                size_t drop = tl + (size_t)len + 1 - sizeof(tail);
                memmove(tail, tail + drop, tl - drop + 1);
                tl = strlen(tail);
            }
            memcpy(tail + tl, s, (size_t)len);
            tail[tl + (size_t)len] = '\0';
            if (strstr(tail, "\nUser:") != NULL) break;
        }
        fwrite(s, 1, (size_t)len, stdout);
        fflush(stdout);
        tok = next;
    }
    double dt = wall_sec() - t0;
    if (n_pre > 0 && dt_pre > 1e-9) {
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s | prefill=%d tok %.2f tok/s | backend=%s | kv=%s | ctx=%d)\n",
               gen, dt, gen / (dt > 1e-6 ? dt : 1e-6), n_pre, (double)n_pre / dt_pre,
               sil_engine_name(eng), sil_kv_name(kv_type), m->cfg.max_seq_len);
    } else {
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s | backend=%s | kv=%s | ctx=%d)\n",
               gen, dt, gen / (dt > 1e-6 ? dt : 1e-6), sil_engine_name(eng), sil_kv_name(kv_type), m->cfg.max_seq_len);
    }
    free(history);
    free(ptoks);
    free(logits);
    sil_engine_free(eng);
}

static void run_chat_session(const SilModel* m, const SilBpe* bpe, const char* backend_str,
                             const char* draft_path, int max_new, float temp, float top_p, float rep_pen,
                             int fast_int8, SilKvType kv_type, uint32_t seed, int chat_fmt) {
    char line[512];
    if (strcmp(backend_str, "spec_cpu") == 0 || strcmp(backend_str, "spec_hd4000") == 0 || strcmp(backend_str, "spec_3way") == 0) {
        printf("[CHAT] Note: speculative backend resets KV per turn (temp=%.2f, ctx=%d | /quit or empty line to quit):\n",
               temp, m->cfg.max_seq_len);
        for (;;) {
            printf("\nPrompt> ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            size_t l = strlen(line);
            while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
            if (l == 0 || strcmp(line, "/quit") == 0) break;
            run_generate(m, bpe, backend_str, draft_path, line, max_new, temp, top_p, rep_pen, fast_int8, kv_type, seed, chat_fmt);
        }
        return;
    }

    SilEngine* eng = sil_engine_create_ex(m, backend_str, 4, fast_int8, kv_type, "kernels");
    if (!eng) {
        fprintf(stderr, "[CHAT] Failed to initialize backend '%s'.\n", backend_str);
        return;
    }

    int32_t cap = m->cfg.max_seq_len > 512 ? m->cfg.max_seq_len : 512;
    int32_t* ptoks = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    int32_t* history = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    int need_logits = (temp > 1e-5f || rep_pen > 1.0001f);
    float* logits = need_logits ? (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float)) : NULL;
    uint32_t rng = seed ? seed : sil_seed_from_clock();
    int32_t pos = 0;
    int hist_len = 0;
    int turn = 0;
    double kv_mb = (double)sil_kv_cache_bytes(&m->cfg, kv_type) / (1024.0 * 1024.0);

    printf("Shale Persistent Multi-Turn Chat (backend=%s, kv=%s %.2f MB, ctx=%d, temp=%.2f, top-p=%.2f, rep-pen=%.2f | /reset /stats /quit):\n",
           sil_engine_name(eng), sil_kv_name(kv_type), kv_mb, m->cfg.max_seq_len, temp, top_p, rep_pen);

    for (;;) {
        printf("\nPrompt> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (l == 0 || strcmp(line, "/quit") == 0) break;

        if (strcmp(line, "/reset") == 0) {
            sil_engine_reset_kv(eng);
            pos = 0;
            hist_len = 0;
            turn = 0;
            printf("[CHAT] KV cache reset (pos=0/%d).\n", m->cfg.max_seq_len);
            continue;
        }
        if (strcmp(line, "/stats") == 0) {
            printf("[CHAT] turns=%d | pos=%d/%d | backend=%s | kv=%s (%.2f MB)\n",
                   turn, pos, m->cfg.max_seq_len, sil_engine_name(eng), sil_kv_name(kv_type), kv_mb);
            continue;
        }

        size_t fl = l + 64u;
        char* fmt_buf = (char*)malloc(fl);
        const char* fmt_str = chat_fmt ? ((pos == 0) ? "User: %s\nAssistant: " : "\nUser: %s\nAssistant: ")
                                       : ((pos == 0) ? "%s" : "\n%s");
        snprintf(fmt_buf, fl, fmt_str, line);
        int32_t plen = bpe_encode(bpe, fmt_buf, strlen(fmt_buf), ptoks, cap);
        if (plen <= 0) { ptoks[0] = 0; plen = 1; }

        if (pos + plen + 16 >= m->cfg.max_seq_len) {
            printf("[CHAT] Context window nearly full (%d/%d) -- auto-resetting KV cache.\n", pos, m->cfg.max_seq_len);
            sil_engine_reset_kv(eng);
            pos = 0;
            hist_len = 0;
            turn = 0;
            snprintf(fmt_buf, fl, chat_fmt ? "User: %s\nAssistant: " : "%s", line);
            plen = bpe_encode(bpe, fmt_buf, strlen(fmt_buf), ptoks, cap);
            if (plen <= 0) { ptoks[0] = 0; plen = 1; }
        }
        free(fmt_buf);

        for (int i = 0; i < plen && hist_len < cap; i++) history[hist_len++] = ptoks[i];
        int n_pre = plen - 1;
        if (n_pre > m->cfg.max_seq_len - 1 - pos) n_pre = m->cfg.max_seq_len - 1 - pos;
        if (n_pre < 0) n_pre = 0;
        double tp0 = wall_sec();
        if (n_pre > 0) {
            sil_engine_prefill(eng, ptoks, n_pre, pos);
            pos += n_pre;
        }
        double dt_pre = wall_sec() - tp0;

        int32_t tok = ptoks[n_pre];
        double t0 = wall_sec();
        int gen = 0;
        char tail[16] = {0};
        for (int i = 0; i < max_new && pos < m->cfg.max_seq_len - 1; i++) {
            int32_t next = sil_engine_forward_token(eng, tok, pos, logits);
            if (logits) next = sample_logits(logits, m->cfg.vocab_size, temp, top_p, rep_pen, history, hist_len, &rng);
            if (hist_len < cap) history[hist_len++] = next;
            pos++;
            gen++;
            if (next == BPE_EOS_ID) break;
            int32_t len = 0;
            const char* s = bpe_decode_token(bpe, next, &len);
            if (chat_fmt && len > 0 && len < 15) {
                size_t tl = strlen(tail);
                if (tl + (size_t)len >= sizeof(tail)) {
                    size_t drop = tl + (size_t)len + 1 - sizeof(tail);
                    memmove(tail, tail + drop, tl - drop + 1);
                    tl = strlen(tail);
                }
                memcpy(tail + tl, s, (size_t)len);
                tail[tl + (size_t)len] = '\0';
                if (strstr(tail, "\nUser:") != NULL) break;
            }
            fwrite(s, 1, (size_t)len, stdout);
            fflush(stdout);
            tok = next;
        }
        double dt = wall_sec() - t0;
        turn++;
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s | prefill=%d tok %.2f tok/s | pos=%d/%d | backend=%s | kv=%s)\n",
               gen, dt, gen / (dt > 1e-6 ? dt : 1e-6), n_pre, n_pre / (dt_pre > 1e-6 ? dt_pre : 1e-6),
               pos, m->cfg.max_seq_len, sil_engine_name(eng), sil_kv_name(kv_type));
    }

    free(logits);
    free(history);
    free(ptoks);
    sil_engine_free(eng);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Shale CLI (2013 Ivy Bridge + Kepler GK208 + HD 4000 LLM Engine):\n"
               "  --backends\n"
               "  --self-test\n"
               "  --train-bpe <corpus> <out_bpe> [vocab=4096] [max_mb=4]\n"
               "  --train-check\n"
               "  --train <corpus> <bpe> <out_prefix> [--size 2m|13m|25m] [--steps N] [--max-seq N] [--qat] [--sft]\n"
               "          [--subln] [--opt adamw|muon] [--qknorm] [--vres] [--softcap] [--seed U]\n"
               "          [--lr-sched wsd|cosine] [--lr F] [--min-lr F] [--ckpt-every N] [--eval-every N]\n"
               "          [--eval-corpus path] [--resume file.silckpt] [--init-from file_fp32.sil]\n"
               "          [--max-train-mb N] [--profile]\n"
               "  --quantize <in_fp32.sil> <out.sil> <q4|t158>\n"
               "  --verify <model.sil> [draft.sil]\n"
               "  --eval <model.sil> <bpe> <corpus> [--fast-int8]\n"
               "  --bench <target.sil> [draft.sil]\n"
               "  --bench-power <model.sil> [seconds=2]\n"
               "  --bench-shapes\n"
               "  --generate <model.sil> <bpe> [--backend scalar|cpu|cpu_int8|gt740m|mega|hd4000|hd4000_mega|spec_cpu|spec_hd4000|spec_3way]\n"
               "             [--fast-int8] [--kv fp32|fp16|int8] [--ctx N] [--chat-fmt] [--draft d.sil] [--prompt \"...\"]\n"
               "             [--tokens N] [--temp T] [--top-p P] [--rep-pen R] [--seed U]\n"
               "  --chat <model.sil> <bpe> [--backend ...] [--fast-int8] [--kv ...] [--ctx N] [--chat-fmt|--no-chat-fmt] [--draft d.sil] [--temp T] [--top-p P] [--rep-pen R] [--seed U]\n");
        return 0;
    }

    if (strcmp(argv[1], "--backends") == 0) {
        sil_backend_list_print();
        return 0;
    }

    if (strcmp(argv[1], "--self-test") == 0) {
        return cmd_self_test();
    }

    if (strcmp(argv[1], "--train-bpe") == 0 && argc >= 4) {
        int vocab = (argc >= 5) ? atoi(argv[4]) : 4096;
        size_t max_b = (size_t)((argc >= 6) ? atoi(argv[5]) : 4) * 1024u * 1024u;
        SilBpe* bpe = bpe_train(argv[2], vocab, max_b);
        if (!bpe) return 1;
        bpe_save(bpe, argv[3]);
        bpe_free(bpe);
        return 0;
    }

    if (strcmp(argv[1], "--train-check") == 0) {
        return train_sanity_check("kernels") == 0 ? 0 : 1;
    }

    if (strcmp(argv[1], "--train") == 0 && argc >= 5) {
        const char* corpus = argv[2];
        const char* bpe_path = argv[3];
        const char* prefix = argv[4];
        int model_size = 13;
        int steps = 350;
        int qat = 0;
        int sft_mode = 0;
        int use_muon = 0;
        int use_subln = 0;
        uint32_t arch_flags = 0;
        uint32_t custom_seed = 0;
        int lr_sched = 1; /* default WSD */
        int ckpt_every = 100;
        int eval_every = 100;
        int max_train_mb = 12;
        int max_seq = 256;
        int profile_gpu = 0;
        const char* resume_path = NULL;
        const char* init_path = NULL;
        const char* eval_corpus = corpus;
        float custom_lr = -1.0f;
        float custom_min_lr = -1.0f;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
                const char* sz = argv[++i];
                if (strcmp(sz, "25m") == 0) model_size = 25;
                else if (strcmp(sz, "2m") == 0) model_size = 2;
                else model_size = 13;
            }
            else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) { steps = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--qat") == 0) { qat = 1; }
            else if (strcmp(argv[i], "--sft") == 0) { sft_mode = 1; }
            else if (strcmp(argv[i], "--subln") == 0) { use_subln = 1; }
            else if (strcmp(argv[i], "--qknorm") == 0) { arch_flags |= SIL_FLAG_QKNORM; }
            else if (strcmp(argv[i], "--vres") == 0) { arch_flags |= SIL_FLAG_VRES; }
            else if (strcmp(argv[i], "--softcap") == 0) { arch_flags |= SIL_FLAG_SOFTCAP; }
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) { custom_seed = (uint32_t)strtoul(argv[++i], NULL, 10); }
            else if (strcmp(argv[i], "--opt") == 0 && i + 1 < argc) {
                use_muon = (strcmp(argv[++i], "muon") == 0) ? 1 : 0;
            }
            else if (strcmp(argv[i], "--ckpt-every") == 0 && i + 1 < argc) { ckpt_every = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--eval-every") == 0 && i + 1 < argc) { eval_every = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--eval-corpus") == 0 && i + 1 < argc) { eval_corpus = argv[++i]; }
            else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) { custom_lr = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--min-lr") == 0 && i + 1 < argc) { custom_min_lr = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--max-train-mb") == 0 && i + 1 < argc) { max_train_mb = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) {
                max_seq = atoi(argv[++i]);
                if (max_seq < 128) max_seq = 128;
                if (max_seq > 2048) max_seq = 2048;
            }
            else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) { resume_path = argv[++i]; }
            else if (strcmp(argv[i], "--init-from") == 0 && i + 1 < argc) { init_path = argv[++i]; }
            else if (strcmp(argv[i], "--profile") == 0) { profile_gpu = 1; }
            else if (strcmp(argv[i], "--lr-sched") == 0 && i + 1 < argc) {
                const char* ls = argv[++i];
                lr_sched = (strcmp(ls, "cosine") == 0) ? 0 : 1;
            }
        }
        if (max_train_mb > 15 && strcmp(eval_corpus, corpus) == 0) {
            printf("[WARN] --max-train-mb=%d overlaps held-out eval offset at 15 MB!\n", max_train_mb);
        }
        SilBpe* bpe = bpe_load(bpe_path);
        if (!bpe) { fprintf(stderr, "Cannot load BPE %s\n", bpe_path); return 1; }
        size_t n_toks = 0, sft_n = 0;
        int32_t* toks = NULL;
        int32_t* sft_in = NULL;
        int32_t* sft_tgt = NULL;
        if (sft_mode) {
            if (load_sft_dataset(bpe, corpus, 128, &sft_in, &sft_tgt, &sft_n) != 0) {
                fprintf(stderr, "[SFT] No valid User/Assistant blocks in %s\n", corpus);
                bpe_free(bpe);
                return 1;
            }
            printf("[SFT] Loaded %zu masked instruction pairs from %s (S=128)\n", sft_n, corpus);
        } else {
            toks = bpe_encode_file(bpe, corpus, (size_t)max_train_mb * 1024u * 1024u, &n_toks);
            printf("[DATA] Encoded %zu tokens from %s (%d MB cap)\n", n_toks, corpus, max_train_mb);
        }

        SilConfig cfg = {0};
        cfg.vocab_size = bpe->vocab_size;
        cfg.d_model    = (model_size == 25) ? 448  : ((model_size == 13) ? 320 : 160);
        cfg.n_layers   = (model_size == 25) ? 12   : ((model_size == 13) ? 10  : 4);
        cfg.n_heads    = (model_size == 25) ? 14   : ((model_size == 13) ? 10  : 5);
        cfg.n_kv_heads = (model_size == 2)  ? 1    : 2;
        cfg.head_dim   = 32;
        cfg.d_ff       = (model_size == 25) ? 1280 : ((model_size == 13) ? 960 : 480);
        cfg.max_seq_len = max_seq;
        cfg.rope_theta = 10000.0f;
        cfg.rms_eps    = 1e-5f;
        cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.use_subln = use_subln;
        cfg.arch_flags = arch_flags;

        float def_lr = (model_size == 25) ? 5e-4f : ((model_size == 13) ? 8e-4f : 1.5e-3f);
        uint32_t def_seed = (model_size == 25) ? 3026u : ((model_size == 13) ? 2026u : 1337u);
        SilTrainOpts opts = {0};
        opts.batch_size   = 8;
        opts.seq_len      = 128;
        opts.steps        = steps;
        opts.lr           = (custom_lr > 0.0f) ? custom_lr : def_lr;
        opts.min_lr       = (custom_min_lr > 0.0f) ? custom_min_lr : 1e-4f;
        opts.weight_decay = 0.01f;
        opts.grad_clip    = 1.0f;
        opts.qat_t158     = qat;
        opts.use_muon     = use_muon;
        opts.lr_sched     = lr_sched;
        opts.ckpt_every   = ckpt_every;
        opts.eval_every   = eval_every;
        opts.profile_gpu  = profile_gpu;
        opts.seed         = custom_seed ? custom_seed : def_seed;
        opts.out_prefix   = prefix;
        opts.resume_path  = resume_path;
        opts.init_path    = init_path;
        opts.corpus_path  = eval_corpus;
        opts.bpe          = bpe;
        opts.sft_mode     = sft_mode;
        opts.sft_in       = sft_in;
        opts.sft_tgt      = sft_tgt;
        opts.sft_n_seqs   = sft_n;

        SilModel* fp32 = train_model_gt740m(&cfg, toks, n_toks, &opts, "kernels");
        free(toks);
        free(sft_in);
        free(sft_tgt);
        bpe_free(bpe);
        if (!fp32) return 1;

        char path[512];
        snprintf(path, sizeof(path), "%s_fp32.sil", prefix); sil_model_save(fp32, path);
        SilModel* q4   = sil_model_quantize(fp32, SIL_QUANT_Q4_0);
        snprintf(path, sizeof(path), "%s_q4.sil", prefix);   sil_model_save(q4, path);
        SilModel* t158 = sil_model_quantize(fp32, SIL_QUANT_T158);
        snprintf(path, sizeof(path), "%s_t158.sil", prefix); sil_model_save(t158, path);
        printf("[EXPORT] Saved %s_{fp32,q4,t158}.sil\n", prefix);

        sil_model_free(t158);
        sil_model_free(q4);
        sil_model_free(fp32);
        return 0;
    }

    if (strcmp(argv[1], "--quantize") == 0 && argc >= 5) {
        SilModel* m = sil_model_load(argv[2]);
        if (!m) return 1;
        int q = (strcmp(argv[4], "t158") == 0) ? SIL_QUANT_T158 : SIL_QUANT_Q4_0;
        SilModel* qm = sil_model_quantize(m, q);
        sil_model_save(qm, argv[3]);
        sil_model_free(qm);
        sil_model_free(m);
        return 0;
    }

    if (strcmp(argv[1], "--verify") == 0 && argc >= 3) {
        return cmd_verify(argv[2], argc >= 4 ? argv[3] : NULL);
    }

    if (strcmp(argv[1], "--eval") == 0 && argc >= 5) {
        int fast_int8 = 0;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--fast-int8") == 0) fast_int8 = 1;
        }
        if (fast_int8) return eval_run_suite_cpu(argv[2], argv[3], argv[4], 1);
        return eval_run_suite(argv[2], argv[3], argv[4]);
    }

    if (strcmp(argv[1], "--bench") == 0 && argc >= 3) {
        return cmd_bench(argv[2], argc >= 4 ? argv[3] : NULL);
    }

    if (strcmp(argv[1], "--bench-power") == 0 && argc >= 3) {
        double sec = (argc >= 4) ? atof(argv[3]) : 2.0;
        return cmd_bench_power(argv[2], sec);
    }

    if (strcmp(argv[1], "--bench-shapes") == 0) {
        return cmd_bench_shapes();
    }

    if ((strcmp(argv[1], "--generate") == 0 || strcmp(argv[1], "--chat") == 0) && argc >= 4) {
        int is_chat = (strcmp(argv[1], "--chat") == 0);
        SilModel* m = sil_model_load(argv[2]);
        SilBpe* bpe = bpe_load(argv[3]);
        if (!m || !bpe) return 1;
        const char* backend = "mega";
        const char* draft = NULL;
        const char* prompt = "Once upon a time, there was a little ";
        int tokens = 100;
        float temp = is_chat ? 0.7f : 0.0f;
        float top_p = 0.9f;
        float rep_pen = -1.0f;
        int fast_int8 = 0;
        SilKvType kv_type = SIL_KV_FP32;
        int ctx_override = 0;
        uint32_t custom_seed = 0;
        int chat_fmt = is_chat;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
            else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft = argv[++i];
            else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
            else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--rep-pen") == 0 && i + 1 < argc) rep_pen = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--fast-int8") == 0) fast_int8 = 1;
            else if (strcmp(argv[i], "--kv") == 0 && i + 1 < argc) kv_type = parse_kv_type(argv[++i]);
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_override = atoi(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) custom_seed = (uint32_t)strtoul(argv[++i], NULL, 10);
            else if (strcmp(argv[i], "--chat-fmt") == 0) chat_fmt = 1;
            else if (strcmp(argv[i], "--no-chat-fmt") == 0) chat_fmt = 0;
        }
        if (ctx_override >= 32 && ctx_override <= 4096) m->cfg.max_seq_len = ctx_override;
        else if (is_chat && m->cfg.max_seq_len < 512) m->cfg.max_seq_len = 512;
        if (rep_pen < 0.0f) rep_pen = (temp > 1e-5f) ? 1.15f : 1.0f;
        if (!is_chat) {
            run_generate(m, bpe, backend, draft, prompt, tokens, temp, top_p, rep_pen, fast_int8, kv_type, custom_seed, chat_fmt);
        } else {
            run_chat_session(m, bpe, backend, draft, tokens, temp, top_p, rep_pen, fast_int8, kv_type, custom_seed, chat_fmt);
        }
        bpe_free(bpe);
        sil_model_free(m);
        return 0;
    }

    fprintf(stderr, "Unknown or incomplete command.\n");
    return 1;
}
