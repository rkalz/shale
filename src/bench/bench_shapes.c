#include "bench/bench_internal.h"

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
#if SIL_HAVE_JAGUAR
    SilJaguarState* cpu = jaguar_state_create_ex(m, threads, fast_int8);
    if (!cpu) { printf("  %-32s | OOM\n", label); fflush(stdout); return; }
    for (int w = 0; w < 2; w++) jaguar_forward_token(cpu, w + 1, w, NULL);
    double t0 = wall_sec();
    int32_t tok = 1;
    for (int i = 0; i < n_toks; i++) tok = jaguar_forward_token(cpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
    double dt = wall_sec() - t0;
    double tps = (double)n_toks / dt;
    if (threads == 1) {
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
               label, tps, 1000.0 / tps, tps * active_gb, jaguar_get_ffn_sparsity(cpu));
    } else {
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s\n",
               label, tps, 1000.0 / tps, tps * active_gb);
    }
    fflush(stdout);
    jaguar_state_free(cpu);
#else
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
#endif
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

int cmd_bench_shapes(void) {
#if defined(SIL_XBOX_UWP)
    static const BenchShapeSpec shapes[7] = {
        { "SmolLM2-135M",  576,  30,  9, 3, 64, 1536,   49152, 20, 16, 6 },
        { "SmolLM2-360M",  960,  32, 15, 5, 64, 2560,   49152, 12, 10, 0 },
        { "Qwen2.5-0.5B",  896,  24, 14, 2, 64, 4864,  151936, 10,  8, 0 },
        { "TinyLlama-1.1B",2048, 22, 32, 4, 64, 5632,   32000,  6,  4, 0 },
        { "Qwen2.5-1.5B",  1536, 28, 12, 2, 128, 8960, 151936,  6,  4, 0 },
        { "Llama-3.2-3B",  3072, 28, 24, 8, 128, 8192, 128256,  4,  4, 0 },
        { "Mistral-7B",    4096, 32, 32, 8, 128, 14336, 32000,  3,  4, 0 }
    };
    const int n_shapes = 7;
#else
    static const BenchShapeSpec shapes[4] = {
        { "SmolLM2-135M",  576,  30,  9, 3, 64, 1536,  49152, 20, 16, 6 },
        { "SmolLM2-360M",  960,  32, 15, 5, 64, 2560,  49152, 12, 10, 0 },
        { "Qwen2.5-0.5B",  896,  24, 14, 2, 64, 4864, 151936, 10,  8, 0 },
        { "TinyLlama-1.1B",2048, 22, 32, 4, 64, 5632,  32000,  6,  4, 0 }
    };
    const int n_shapes = 4;
#endif

    printf("==================================================================================\n");
    printf(" Shale Industry Small-LLM Shape Benchmark Suite (Synthetic T158 & Q4_0 Weights)\n");
#if SIL_HAVE_D3D12_PC
    printf(" Hardware: Intel i7-13700K (AVX2/AVX-VNNI) | RX 7900 XTX (960 GB/s) | UHD 770 (Xe-LP)\n");
#elif defined(SIL_XBOX_UWP)
    printf(" Hardware: Xbox One S | AMD Jaguar 6C @ 1.75GHz | GCN 1.1 12 CU (68.3 GB/s DDR3)\n");
#else
    printf(" Hardware: Core i5-3337U | GT 740M 2GB (12.83 GB/s) | Intel HD 4000 (12.59 GB/s)\n");
#endif
    printf(" Note: Synthetic weights measure memory/compute speed & parity (not quality).\n");
    printf("==================================================================================\n");

    int failures = 0;
    for (int si = 0; si < n_shapes; si++) {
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
                printf("\n--- %s [%s]: SKIP (OOM guard) ---\n", sp->name, sil_quant_name(cfg.quant_type));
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

#if SIL_HAVE_JAGUAR
            shape_bench_cpu(m, 0, 4, sp->n_toks, "Jaguar AVX1 (4T 1-Cluster L2)");
            shape_bench_cpu(m, 0, 6, sp->n_toks, "Jaguar AVX1 (6T 2-Cluster)");
            if (cfg.quant_type == SIL_QUANT_T158) {
                shape_bench_cpu(m, 1, 1, sp->n_toks, "Jaguar SSSE3 INT8 (1T)");
                shape_bench_cpu(m, 1, 4, sp->n_toks, "Jaguar SSSE3 INT8 (4T 1-Cluster)");
                shape_bench_cpu(m, 1, 6, sp->n_toks, "Jaguar SSSE3 INT8 (6T 2-Cluster)");
            }
#else
            shape_bench_cpu(m, 0, 2, sp->n_toks, "CPU AVX1 (2T Physical-Pinned)");
            shape_bench_cpu(m, 0, 4, sp->n_toks, "CPU AVX1 (4T HT)");
#if SIL_HAVE_X86_AVX1
            if (cfg.quant_type == SIL_QUANT_T158) {
                shape_bench_cpu(m, 1, 1, sp->n_toks, "CPU SSSE3 INT8 (1T)");
                shape_bench_cpu(m, 1, 2, sp->n_toks, "CPU SSSE3 INT8 (2T Physical-Pin)");
                shape_bench_cpu(m, 1, 4, sp->n_toks, "CPU SSSE3 INT8 (4T HT)");
            }
#endif
#endif
#if SIL_HAVE_D3D12_PC
            {
                double active_gb = (double)sil_model_active_bytes(m) / 1e9;
                /* CPU AVX2 & AVX-VNNI */
  #if SIL_HAVE_X86_AVX2
                {
                    int nt_list[2] = { 8, 16 };
                    const char* nt_tags[2] = { " 8P", "16T" };
                    for (int ni = 0; ni < 2; ni++) {
                        SilAvx2State* a2 = avx2_state_create_opts(m, nt_list[ni], 0, SIL_KV_FP32);
                        if (a2) {
                            for (int w = 0; w < 2; w++) avx2_forward_token(a2, w + 1, w, NULL);
                            double t0 = wall_sec();
                            int32_t tk = 1;
                            for (int j = 0; j < sp->n_toks; j++) tk = avx2_forward_token(a2, tk, j % (m->cfg.max_seq_len - 1), NULL);
                            double dt = wall_sec() - t0;
                            double tps = (double)sp->n_toks / (dt > 1e-9 ? dt : 1e-9);
                            printf("  AVX2 FMA3/F16C (%s)             | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                                   nt_tags[ni], tps, 1000.0 / tps, tps * active_gb);
                            avx2_state_free(a2);
                        }
                    }
                    int vt_list[2] = { 8, 16 };
                    const char* vt_tags[2] = { " 8P", "16T" };
                    for (int ni = 0; ni < 2; ni++) {
                        SilAvx2State* av = avx2_state_create_opts(m, vt_list[ni], 1, SIL_KV_FP32);
                        if (av) {
                            for (int w = 0; w < 2; w++) avx2_forward_token(av, w + 1, w, NULL);
                            double t0 = wall_sec();
                            int32_t tk = 1;
                            for (int j = 0; j < sp->n_toks; j++) tk = avx2_forward_token(av, tk, j % (m->cfg.max_seq_len - 1), NULL);
                            double dt = wall_sec() - t0;
                            double tps = (double)sp->n_toks / (dt > 1e-9 ? dt : 1e-9);
                            printf("  AVX-VNNI / vpshufb INT8 (%s)    | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                                   vt_tags[ni], tps, 1000.0 / tps, tps * active_gb);
                            avx2_state_free(av);
                        }
                    }
                }
  #endif
                /* Intel UHD 770 (Xe-LP D3D12) */
                {
                    SilD3d12PcState* xe = d3d12_pc_state_create_kv(m, SIL_D3D12_PC_XE, SIL_KV_FP16, 0, "kernels");
                    if (xe) {
                        for (int w = 0; w < 2; w++) d3d12_pc_forward_token(xe, w + 1, w, NULL);
                        double t0 = wall_sec();
                        int32_t tk = 1;
                        for (int j = 0; j < sp->n_toks; j++) tk = d3d12_pc_forward_token(xe, tk, j % (m->cfg.max_seq_len - 1), NULL);
                        double dt = wall_sec() - t0;
                        double tps = (double)sp->n_toks / (dt > 1e-9 ? dt : 1e-9);
                        printf("  Intel UHD 770 (D3D12 Wave16)     | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                               tps, 1000.0 / tps, tps * active_gb);
                        d3d12_pc_state_free(xe);
                    }
                }
                /* AMD RX 7900 XTX (RDNA 3 D3D12 Wave32 + Burst) */
                {
                    SilD3d12PcState* rx = d3d12_pc_state_create_kv(m, SIL_D3D12_PC_RDNA3, SIL_KV_FP16, 0, "kernels");
                    if (rx) {
                        for (int w = 0; w < 2; w++) d3d12_pc_forward_token(rx, w + 1, w, NULL);
                        double t0 = wall_sec();
                        int32_t tk = 1;
                        for (int j = 0; j < sp->n_toks; j++) tk = d3d12_pc_forward_token(rx, tk, j % (m->cfg.max_seq_len - 1), NULL);
                        double dt = wall_sec() - t0;
                        double tps = (double)sp->n_toks / (dt > 1e-9 ? dt : 1e-9);
                        double gbps = tps * active_gb;
                        printf("  RX 7900 XTX (D3D12 Wave32)       | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% BW)\n",
                               tps, 1000.0 / tps, gbps, (gbps / 960.0) * 100.0);

                        int bsteps = sp->n_toks;
                        if (bsteps > 64) bsteps = 64;
                        int32_t btoks[64];
                        d3d12_pc_forward_burst(rx, 1, 0, bsteps, btoks);
                        double tb0 = wall_sec();
                        d3d12_pc_forward_burst(rx, 1, 0, bsteps, btoks);
                        double dtb = wall_sec() - tb0;
                        double tps_b = (double)bsteps / (dtb > 1e-9 ? dtb : 1e-9);
                        double gbps_b = tps_b * active_gb;
                        printf("  RX 7900 XTX (D3D12 Burst)        | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% BW)\n",
                               tps_b, 1000.0 / tps_b, gbps_b, (gbps_b / 960.0) * 100.0);
                        d3d12_pc_state_free(rx);
                    }
                }
            }
#endif
#if SIL_HAVE_D3D12
            {
                double active_gb = (double)sil_model_active_bytes(m) / 1e9;
                bench_d3d12_and_hybrid(m, sp->n_toks, active_gb);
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

#if SIL_HAVE_D3D12
    /* Long-Context KV-INT8 Benchmark (ctx=1024 & ctx=2048 on SmolLM2-135M Q4_0) */
    {
        const int ctxs[2] = { 1024, 2048 };
        for (int ci = 0; ci < 2; ci++) {
            SilConfig lc = {0};
            lc.vocab_size = 49152; lc.d_model = 576; lc.n_layers = 30;
            lc.n_heads = 9; lc.n_kv_heads = 3; lc.head_dim = 64; lc.d_ff = 1536;
            lc.max_seq_len = ctxs[ci]; lc.rope_theta = 10000.0f; lc.rms_eps = 1e-5f;
            lc.quant_type = SIL_QUANT_Q4_0; lc.tied_embeddings = 1;
            SilModel* lm = sil_model_create_synthetic_direct(&lc, 2027u);
            if (!lm) continue;
            double kv32 = (double)sil_kv_cache_bytes(&lc, SIL_KV_FP32) / (1024.0 * 1024.0);
            double kv16 = (double)sil_kv_cache_bytes(&lc, SIL_KV_FP16) / (1024.0 * 1024.0);
            double kv8  = (double)sil_kv_cache_bytes(&lc, SIL_KV_INT8) / (1024.0 * 1024.0);
            printf("\n--- Long-Context KV-INT8: SmolLM2-135M [Q4_0, ctx=%d] (KV: FP32=%.1fMB FP16=%.1fMB INT8=%.1fMB) ---\n",
                   ctxs[ci], kv32, kv16, kv8);
            SilKvType kvt[2] = { SIL_KV_FP16, SIL_KV_INT8 };
            const char* kvn[2] = { "GCN 1.1 D3D12 (KV-FP16 @512)", "GCN 1.1 D3D12 (KV-INT8 @512)" };
            for (int ki = 0; ki < 2; ki++) {
                SilD3d12State* dg = d3d12_state_create_kv(lm, kvt[ki], "kernels");
                if (!dg) continue;
                int32_t ptoks[512];
                for (int p = 0; p < 512; p++) ptoks[p] = (p % 1000) + 1;
                d3d12_prefill_tokens(dg, ptoks, 512, 0);
                double t0 = wall_sec();
                int32_t tok = 1;
                for (int d = 0; d < 20; d++) tok = d3d12_forward_token(dg, tok, 512 + d, NULL);
                double dt = wall_sec() - t0;
                double tps = 20.0 / dt;
                printf("  %-32s | %7.2f tok/s | %7.2f ms/tok\n", kvn[ki], tps, 1000.0 / tps);
                d3d12_state_free(dg);
            }
            sil_model_free(lm);
        }
    }
#endif
    return failures ? 1 : 0;
}
