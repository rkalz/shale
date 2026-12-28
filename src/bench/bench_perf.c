#include "bench/bench_internal.h"

#if SIL_HAVE_D3D12
#if SIL_HAVE_JAGUAR && !defined(SIL_SINGLE_THREAD)
typedef struct {
    SilJaguarState* cpu;
    volatile LONG   stop_flag;
    int32_t         max_pos;
    int             done;
    double          elapsed;
} HybCpuStreamTask;

static SilThreadRet SIL_THREAD_CALL hyb_cpu_stream_worker(void* arg) {
    HybCpuStreamTask* t = (HybCpuStreamTask*)arg;
    double c0 = wall_sec();
    int32_t tok = 1;
    int step = 0;
    while (!InterlockedCompareExchange(&t->stop_flag, 0, 0)) {
        tok = jaguar_forward_token(t->cpu, tok, step % t->max_pos, NULL);
        step++;
    }
    t->done = step;
    t->elapsed = wall_sec() - c0;
    return (SilThreadRet)0;
}
#endif

void bench_d3d12_and_hybrid(const SilModel* m, int n_toks, double active_gb) {
    SilD3d12State* dg = d3d12_state_create_kv(m, SIL_KV_FP16, "kernels");
    if (!dg) {
        printf("  %-32s | SKIP (OOM guard or D3D12 unavailable)\n", "GCN 1.1 D3D12 Compute (12 CU)");
        return;
    }
    for (int w = 0; w < 2; w++) d3d12_forward_token(dg, w + 1, w, NULL);
    double t0 = wall_sec();
    int32_t tok = 1;
    for (int i = 0; i < n_toks; i++) tok = d3d12_forward_token(dg, tok, i % (m->cfg.max_seq_len - 1), NULL);
    double dt = wall_sec() - t0;
    double tps = (double)n_toks / dt;
    double gbps = tps * active_gb;
    printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% DDR3 BW)\n",
           "GCN 1.1 D3D12 Compute (12 CU)", tps, 1000.0 / tps, gbps, (gbps / 68.3) * 100.0);
    {
        int32_t* btoks = (int32_t*)calloc((size_t)(n_toks > 0 ? n_toks : 1), sizeof(int32_t));
        if (btoks) {
            double bt0 = wall_sec();
            int got = d3d12_decode_burst(dg, 1, 0, n_toks, btoks);
            double bdt = wall_sec() - bt0;
            double btps = (bdt > 1e-9 && got > 0) ? ((double)got / bdt) : 0.0;
            double bgbps = btps * active_gb;
            printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% DDR3 BW)\n",
                   "GCN 1.1 D3D12 Burst (16-tok)", btps, (btps > 0.0) ? (1000.0 / btps) : 0.0, bgbps, (bgbps / 68.3) * 100.0);
            free(btoks);
        }
    }
    d3d12_profile_decode(dg, 1, 32);
    if (m->cfg.max_seq_len > 256) d3d12_profile_decode(dg, 1, 256);
#if SIL_HAVE_JAGUAR && !defined(SIL_SINGLE_THREAD)
    if (m->cfg.vocab_size >= 16384 && !(m->cfg.arch_flags & SIL_FLAG_SOFTCAP)) {
        double ht0 = wall_sec();
        int32_t htok = 1;
        for (int i = 0; i < n_toks; i++) htok = d3d12_forward_token_hybrid(dg, htok, i % (m->cfg.max_seq_len - 1), 4, NULL);
        double hdt = wall_sec() - ht0;
        double htps = (double)n_toks / hdt;
        double hgbps = htps * active_gb;
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% DDR3 BW)\n",
               "Hybrid CPU+GPU (LM-Head Split)", htps, 1000.0 / htps, hgbps, (hgbps / 68.3) * 100.0);
    }
    {
        int use_i8 = (m->cfg.quant_type == SIL_QUANT_T158) ? 1 : 0;
        SilJaguarState* jcpu = jaguar_state_create_opts(m, 4, use_i8, SIL_KV_FP16);
        if (!jcpu && use_i8) jcpu = jaguar_state_create_opts(m, 4, 0, SIL_KV_FP16);
        if (jcpu) {
            int gpu_steps = (n_toks >= 8) ? n_toks : 8;
            int32_t* btoks = (int32_t*)calloc((size_t)gpu_steps, sizeof(int32_t));
            if (btoks) {
                for (int w = 0; w < 2; w++) jaguar_forward_token(jcpu, w + 1, w, NULL);
                HybCpuStreamTask ctask = { jcpu, 0, (m->cfg.max_seq_len > 1) ? (m->cfg.max_seq_len - 1) : 1, 0, 0.0 };
                double st0 = wall_sec();
                SilThread cth = sil_thread_create(hyb_cpu_stream_worker, &ctask);
                int gdone = 0;
                while (gdone < gpu_steps || (wall_sec() - st0) < 0.25) {
                    int batch = gpu_steps;
                    int r = d3d12_decode_burst(dg, 1, 0, batch, btoks);
                    gdone += (r > 0) ? r : batch;
                    if (gdone >= 256) break;
                }
                InterlockedExchange(&ctask.stop_flag, 1);
                sil_thread_join(cth);
                double sdt = wall_sec() - st0;
                double aggr_tps = (sdt > 1e-9) ? ((double)(gdone + ctask.done) / sdt) : 0.0;
                double aggr_gbps = aggr_tps * active_gb;
                printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% DDR3 BW) [GPU=%d CPU=%d]\n",
                       "Hybrid CPU+GPU (2-Stream Aggr)", aggr_tps, (aggr_tps > 0.0) ? (1000.0 / aggr_tps) : 0.0,
                       aggr_gbps, (aggr_gbps / 68.3) * 100.0, gdone, ctask.done);
                free(btoks);
            }
            jaguar_state_free(jcpu);
        }
    }
#endif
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
#endif

void bench_one_model(const SilModel* m, const char* label, int n_tokens) {
    double active_mb = (double)sil_model_active_bytes(m) / (1024.0 * 1024.0);
    double active_gb = (double)sil_model_active_bytes(m) / 1e9;
    printf("\n--- %s [%s] (active=%.2f MB/tok) ---\n", label, sil_quant_name(m->cfg.quant_type), active_mb);

    /* CPU 1T / Cluster / Full */
#if SIL_HAVE_JAGUAR
    int tmodes[3] = { 1, 4, 6 };
    const char* tlabels[3] = { "Jaguar AVX1 (1T)", "Jaguar AVX1 (4T 1-Cluster L2)", "Jaguar AVX1 (6T 2-Cluster)" };
    for (int ti = 0; ti < 3; ti++) {
        SilJaguarState* cpu = jaguar_state_create(m, tmodes[ti]);
        if (!cpu) { printf("  %-32s | SKIP (OOM guard)\n", tlabels[ti]); continue; }
        for (int w = 0; w < 3; w++) jaguar_forward_token(cpu, w + 1, w, NULL);
        double t0 = wall_sec();
        int32_t tok = 1;
        for (int i = 0; i < n_tokens; i++) tok = jaguar_forward_token(cpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
        double dt = wall_sec() - t0;
        double tps = (double)n_tokens / dt;
        double gbps = tps * active_gb;
        double sp = jaguar_get_ffn_sparsity(cpu);
        if (ti == 0) {
            printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
                   tlabels[ti], tps, 1000.0 / tps, gbps, sp);
        } else {
            printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n", tlabels[ti], tps, 1000.0 / tps, gbps);
        }
        jaguar_state_free(cpu);
    }
    if (m->cfg.quant_type == SIL_QUANT_T158) {
        const char* ilabels[3] = { "Jaguar SSSE3 INT8 (1T)", "Jaguar SSSE3 INT8 (4T 1-Cluster)", "Jaguar SSSE3 INT8 (6T 2-Cluster)" };
        for (int ti = 0; ti < 3; ti++) {
            SilJaguarState* cpu8 = jaguar_state_create_ex(m, tmodes[ti], 1);
            if (!cpu8) { printf("  %-32s | SKIP (OOM guard)\n", ilabels[ti]); continue; }
            for (int w = 0; w < 3; w++) jaguar_forward_token(cpu8, w + 1, w, NULL);
            double t0 = wall_sec();
            int32_t tok = 1;
            for (int i = 0; i < n_tokens; i++) tok = jaguar_forward_token(cpu8, tok, i % (m->cfg.max_seq_len - 1), NULL);
            double dt = wall_sec() - t0;
            double tps = (double)n_tokens / dt;
            double gbps = tps * active_gb;
            double sp = jaguar_get_ffn_sparsity(cpu8);
            if (ti == 0) {
                printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
                       ilabels[ti], tps, 1000.0 / tps, gbps, sp);
            } else {
                printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n", ilabels[ti], tps, 1000.0 / tps, gbps);
            }
            jaguar_state_free(cpu8);
        }
    }
#else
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
#endif

#if SIL_HAVE_D3D12_PC
    {
#if SIL_HAVE_X86_AVX2
        int nt_list[2] = { 8, 16 };
        const char* nt_tags[2] = { " 8P", "16T" };
        for (int ni = 0; ni < 2; ni++) {
            SilAvx2State* a2 = avx2_state_create_opts(m, nt_list[ni], 0, SIL_KV_FP32);
            if (a2) {
                for (int w = 0; w < 3; w++) avx2_forward_token(a2, w + 1, w, NULL);
                double t0 = wall_sec();
                int32_t tk = 1;
                for (int i = 0; i < n_tokens; i++) tk = avx2_forward_token(a2, tk, i % (m->cfg.max_seq_len - 1), NULL);
                double dt = wall_sec() - t0;
                double tps = (double)n_tokens / (dt > 1e-9 ? dt : 1e-9);
                printf("  AVX2 FMA3/F16C (%s)             | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                       nt_tags[ni], tps, 1000.0 / tps, tps * active_gb);
                avx2_state_free(a2);
            }
        }
        int vt_list[3] = { 4, 8, 16 };
        const char* vt_tags[3] = { " 4P", " 8P", "16T" };
        for (int ni = 0; ni < 3; ni++) {
            SilAvx2State* av = avx2_state_create_opts(m, vt_list[ni], 1, SIL_KV_FP32);
            if (av) {
                for (int w = 0; w < 3; w++) avx2_forward_token(av, w + 1, w, NULL);
                double t0 = wall_sec();
                int32_t tk = 1;
                for (int i = 0; i < n_tokens; i++) tk = avx2_forward_token(av, tk, i % (m->cfg.max_seq_len - 1), NULL);
                double dt = wall_sec() - t0;
                double tps = (double)n_tokens / (dt > 1e-9 ? dt : 1e-9);
                printf("  AVX-VNNI / vpshufb INT8 (%s)    | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                       vt_tags[ni], tps, 1000.0 / tps, tps * active_gb);
                avx2_state_free(av);
            }
        }
#endif
        SilD3d12PcState* xe = d3d12_pc_state_create_kv(m, SIL_D3D12_PC_XE, SIL_KV_FP16, 0, "kernels");
        if (xe) {
            for (int w = 0; w < 3; w++) d3d12_pc_forward_token(xe, w + 1, w, NULL);
            double t0 = wall_sec();
            int32_t tk = 1;
            for (int i = 0; i < n_tokens; i++) tk = d3d12_pc_forward_token(xe, tk, i % (m->cfg.max_seq_len - 1), NULL);
            double dt = wall_sec() - t0;
            double tps = (double)n_tokens / (dt > 1e-9 ? dt : 1e-9);
            printf("  Intel UHD 770 (D3D12 Wave16)     | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                   tps, 1000.0 / tps, tps * active_gb);
            d3d12_pc_state_free(xe);
        }
        SilD3d12PcState* rx = d3d12_pc_state_create_kv(m, SIL_D3D12_PC_RDNA3, SIL_KV_FP16, 0, "kernels");
        if (rx) {
            for (int w = 0; w < 3; w++) d3d12_pc_forward_token(rx, w + 1, w, NULL);
            double t0 = wall_sec();
            int32_t tk = 1;
            for (int i = 0; i < n_tokens; i++) tk = d3d12_pc_forward_token(rx, tk, i % (m->cfg.max_seq_len - 1), NULL);
            double dt = wall_sec() - t0;
            double tps = (double)n_tokens / (dt > 1e-9 ? dt : 1e-9);
            double gbps = tps * active_gb;
            printf("  RX 7900 XTX (D3D12 Wave32)       | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% BW)\n",
                   tps, 1000.0 / tps, gbps, (gbps / 960.0) * 100.0);
            int bsteps = (n_tokens <= 64 && n_tokens < m->cfg.max_seq_len) ? n_tokens : 64;
            if (bsteps < m->cfg.max_seq_len) {
                int32_t btoks[64];
                d3d12_pc_forward_burst(rx, 1, 0, bsteps, btoks);
                double tb0 = wall_sec();
                d3d12_pc_forward_burst(rx, 1, 0, bsteps, btoks);
                double dtb = wall_sec() - tb0;
                double tps_b = (double)bsteps / (dtb > 1e-9 ? dtb : 1e-9);
                double gbps_b = tps_b * active_gb;
                printf("  RX 7900 XTX (D3D12 Burst)        | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% BW)\n",
                       tps_b, 1000.0 / tps_b, gbps_b, (gbps_b / 960.0) * 100.0);
            }
            d3d12_pc_state_free(rx);
        }
    }
#endif

#if SIL_HAVE_D3D12
    bench_d3d12_and_hybrid(m, n_tokens, active_gb);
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
