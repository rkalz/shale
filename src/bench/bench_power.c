#include "bench/bench_internal.h"

int cmd_bench(const char* model_path, const char* draft_path) {
    SilModel* base = sil_model_load(model_path);
    if (!base) { fprintf(stderr, "[BENCH] Cannot load %s\n", model_path); return 1; }

    printf("===========================================================================\n");
#if defined(SIL_XBOX_UWP)
    printf(" Shale Hardware Benchmark Suite (Xbox One S | Jaguar 6C | GCN 1.1 68.3 GB/s)\n");
#else
    printf(" Shale Hardware Benchmark Suite (GT 740M=12.83 GB/s, HD4000=12.59 GB/s)\n");
#endif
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

int cmd_bench_power(const char* model_path, double dur_sec) {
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
