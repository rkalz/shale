#include "backends/backend.h"
#include "core/platform.h"
#include "backends/cpu/cpu_scalar.h"
#include "backends/cpu/cpu_avx1.h"
#include "backends/cpu/cpu_avx2.h"
#include "backends/cpu/cpu_jaguar.h"
#include "backends/opencl/gpu_engine.h"
#include "backends/d3d12/d3d12_engine.h"
#include "backends/d3d12_pc/d3d12_pc_engine.h"
#include "backends/vulkan_wmma/vk_wmma_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Portable ISO C99 Scalar Wrapper ---- */
static void* wrap_scalar_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)kernel_dir;
    return cpu_scalar_create_kv(m, num_threads, fast_int8, kv_type);
}
static void wrap_scalar_free(void* ctx) { cpu_scalar_free((SilScalarState*)ctx); }
static void wrap_scalar_reset(void* ctx) { cpu_scalar_reset_kv((SilScalarState*)ctx); }
static int32_t wrap_scalar_fwd(void* ctx, int32_t tok, int32_t pos, float* out) {
    return cpu_scalar_forward_token((SilScalarState*)ctx, tok, pos, out);
}
static int wrap_scalar_prefill(void* ctx, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    return cpu_scalar_prefill_tokens((SilScalarState*)ctx, tokens, n_tokens, start_pos);
}
static int wrap_scalar_save_kv(const void* ctx, const char* path, int32_t n_tokens, uint64_t prefix_hash) {
    return cpu_scalar_save_kv((const SilScalarState*)ctx, path, n_tokens, prefix_hash);
}
static int wrap_scalar_load_kv(void* ctx, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash) {
    return cpu_scalar_load_kv((SilScalarState*)ctx, path, out_n_tokens, out_prefix_hash);
}
static double wrap_scalar_sparsity(const void* ctx) {
    return cpu_scalar_get_ffn_sparsity((const SilScalarState*)ctx);
}
static int wrap_scalar_sieve(void* ctx, int budget, int recent_win, int n_clusters,
                             float imp_temp, int dense_layers, int use_iso) {
    return cpu_scalar_set_sieve_kv((SilScalarState*)ctx, budget, recent_win, n_clusters,
                                   imp_temp, dense_layers, use_iso);
}

#if SIL_HAVE_X86_AVX1
/* ---- Native x86 AVX1 + SSSE3 INT8 Wrappers ---- */
static void* wrap_cpu_avx_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)kernel_dir;
    return cpu_state_create_opts(m, num_threads, fast_int8, kv_type);
}
static void* wrap_cpu_int8_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)fast_int8; (void)kernel_dir;
    return cpu_state_create_opts(m, num_threads, 1, kv_type);
}
static void wrap_cpu_free(void* ctx) { cpu_state_free((SilCpuState*)ctx); }
static void wrap_cpu_reset(void* ctx) { cpu_state_reset_kv((SilCpuState*)ctx); }
static int32_t wrap_cpu_fwd(void* ctx, int32_t tok, int32_t pos, float* out) {
    return cpu_forward_token((SilCpuState*)ctx, tok, pos, out);
}
static int wrap_cpu_prefill(void* ctx, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    return cpu_prefill_tokens((SilCpuState*)ctx, tokens, n_tokens, start_pos);
}
static int wrap_cpu_save_kv(const void* ctx, const char* path, int32_t n_tokens, uint64_t prefix_hash) {
    return cpu_state_save_kv((const SilCpuState*)ctx, path, n_tokens, prefix_hash);
}
static int wrap_cpu_load_kv(void* ctx, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash) {
    return cpu_state_load_kv((SilCpuState*)ctx, path, out_n_tokens, out_prefix_hash);
}
static double wrap_cpu_sparsity(const void* ctx) {
    return cpu_get_ffn_sparsity((const SilCpuState*)ctx);
}
#endif

#if SIL_HAVE_OPENCL
/* ---- OpenCL + Inline PTX GPU Wrappers ---- */
static void* wrap_gt740m_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)num_threads; (void)fast_int8;
    SilGpuState* g = gpu_state_create_kv(m, SIL_BACKEND_GT740M, kv_type, kernel_dir);
    if (g) gpu_warmup(g);
    return g;
}
static void* wrap_mega_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)num_threads; (void)fast_int8;
    SilGpuState* g = gpu_state_create_kv(m, SIL_BACKEND_GT740M_MEGA, kv_type, kernel_dir);
    if (!g) g = gpu_state_create_kv(m, SIL_BACKEND_GT740M, kv_type, kernel_dir);
    if (g) gpu_warmup(g);
    return g;
}
static void* wrap_hd4000_mega_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)num_threads; (void)fast_int8;
    SilGpuState* g = gpu_state_create_kv(m, SIL_BACKEND_HD4000_MEGA, kv_type, kernel_dir);
    if (g) gpu_warmup(g);
    return g;
}
static void* wrap_hd4000_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)num_threads; (void)fast_int8;
    SilGpuState* g = gpu_state_create_kv(m, SIL_BACKEND_HD4000_MEGA, kv_type, kernel_dir);
    if (!g) g = gpu_state_create_kv(m, SIL_BACKEND_HD4000, kv_type, kernel_dir);
    if (g) gpu_warmup(g);
    return g;
}
static void wrap_gpu_free(void* ctx) { gpu_state_free((SilGpuState*)ctx); }
static void wrap_gpu_reset(void* ctx) { gpu_state_reset_kv((SilGpuState*)ctx); }
static int32_t wrap_gpu_fwd(void* ctx, int32_t tok, int32_t pos, float* out) {
    return gpu_forward_token((SilGpuState*)ctx, tok, pos, out);
}
static int wrap_gpu_prefill(void* ctx, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    return gpu_prefill_tokens((SilGpuState*)ctx, tokens, n_tokens, start_pos);
}
static double wrap_gpu_sparsity(const void* ctx) { (void)ctx; return 0.0; }
#endif

#if SIL_HAVE_JAGUAR
/* ---- Xbox One S AMD Jaguar 6C AVX1 + SSSE3 INT8 Wrappers ---- */
static void* wrap_jaguar_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)kernel_dir;
    return jaguar_state_create_opts(m, num_threads > 0 ? num_threads : 6, fast_int8, kv_type);
}
static void* wrap_jaguar_int8_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)fast_int8; (void)kernel_dir;
    return jaguar_state_create_opts(m, num_threads > 0 ? num_threads : 6, 1, kv_type);
}
static void wrap_jaguar_free(void* ctx) { jaguar_state_free((SilJaguarState*)ctx); }
static void wrap_jaguar_reset(void* ctx) { jaguar_state_reset_kv((SilJaguarState*)ctx); }
static int32_t wrap_jaguar_fwd(void* ctx, int32_t tok, int32_t pos, float* out) {
    return jaguar_forward_token((SilJaguarState*)ctx, tok, pos, out);
}
static int wrap_jaguar_prefill(void* ctx, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    return jaguar_prefill_tokens((SilJaguarState*)ctx, tokens, n_tokens, start_pos);
}
static double wrap_jaguar_sparsity(const void* ctx) {
    return jaguar_get_ffn_sparsity((const SilJaguarState*)ctx);
}
#endif

#if SIL_HAVE_D3D12
/* ---- Xbox One S AMD GCN 1.1 Direct3D 12 Compute Wrappers ---- */
static void* wrap_d3d12_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)num_threads; (void)fast_int8;
    return d3d12_state_create_kv(m, kv_type, kernel_dir);
}
static void wrap_d3d12_free(void* ctx) { d3d12_state_free((SilD3d12State*)ctx); }
static void wrap_d3d12_reset(void* ctx) { d3d12_state_reset_kv((SilD3d12State*)ctx); }
static int32_t wrap_d3d12_fwd(void* ctx, int32_t tok, int32_t pos, float* out) {
    return d3d12_forward_token((SilD3d12State*)ctx, tok, pos, out);
}
static int wrap_d3d12_prefill(void* ctx, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    return d3d12_prefill_tokens((SilD3d12State*)ctx, tokens, n_tokens, start_pos);
}
static double wrap_d3d12_sparsity(const void* ctx) { (void)ctx; return 0.0; }
#endif

#if SIL_HAVE_X86_AVX2
/* ---- Raptor Lake AVX2 + FMA3 + F16C + AVX-VNNI Wrappers ---- */
static void* wrap_avx2_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)kernel_dir;
    return avx2_state_create_opts(m, num_threads > 0 ? num_threads : 8, fast_int8, kv_type);
}
static void* wrap_avx2_vnni_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)fast_int8; (void)kernel_dir;
    return avx2_state_create_opts(m, num_threads > 0 ? num_threads : 8, 1, kv_type);
}
static void wrap_avx2_free(void* ctx) { avx2_state_free((SilAvx2State*)ctx); }
static void wrap_avx2_reset(void* ctx) { avx2_state_reset_kv((SilAvx2State*)ctx); }
static int32_t wrap_avx2_fwd(void* ctx, int32_t tok, int32_t pos, float* out) {
    return avx2_forward_token((SilAvx2State*)ctx, tok, pos, out);
}
static int wrap_avx2_prefill(void* ctx, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    return avx2_prefill_tokens((SilAvx2State*)ctx, tokens, n_tokens, start_pos);
}
static int wrap_avx2_save_kv(const void* ctx, const char* path, int32_t n_tokens, uint64_t prefix_hash) {
    return avx2_state_save_kv((const SilAvx2State*)ctx, path, n_tokens, prefix_hash);
}
static int wrap_avx2_load_kv(void* ctx, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash) {
    return avx2_state_load_kv((SilAvx2State*)ctx, path, out_n_tokens, out_prefix_hash);
}
static double wrap_avx2_sparsity(const void* ctx) {
    return avx2_get_ffn_sparsity((const SilAvx2State*)ctx);
}
static int wrap_avx2_sieve(void* ctx, int budget, int recent_win, int n_clusters,
                           float imp_temp, int dense_layers, int use_iso) {
    return avx2_set_sieve_kv((SilAvx2State*)ctx, budget, recent_win, n_clusters,
                             imp_temp, dense_layers, use_iso);
}
#endif

#if SIL_HAVE_D3D12_PC
/* ---- Desktop Direct3D 12 SM 6.6 Wrappers (RX 7900 XTX & Intel UHD 770, Win + WSL2) ---- */
static void* wrap_rdna3_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)num_threads; (void)fast_int8;
    return d3d12_pc_state_create_kv(m, SIL_D3D12_PC_RDNA3, kv_type, 0, kernel_dir);
}
static void* wrap_rdna3_burst_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)num_threads; (void)fast_int8;
    return d3d12_pc_state_create_kv(m, SIL_D3D12_PC_RDNA3, kv_type, 1, kernel_dir);
}
static void* wrap_xe_create(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    (void)num_threads; (void)fast_int8;
    return d3d12_pc_state_create_kv(m, SIL_D3D12_PC_XE, kv_type, 0, kernel_dir);
}
static void wrap_d3d12_pc_free(void* ctx) { d3d12_pc_state_free((SilD3d12PcState*)ctx); }
static void wrap_d3d12_pc_reset(void* ctx) { d3d12_pc_state_reset_kv((SilD3d12PcState*)ctx); }
static int32_t wrap_d3d12_pc_fwd(void* ctx, int32_t tok, int32_t pos, float* out) {
    return d3d12_pc_forward_token((SilD3d12PcState*)ctx, tok, pos, out);
}
static int wrap_d3d12_pc_prefill(void* ctx, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    return d3d12_pc_prefill_tokens((SilD3d12PcState*)ctx, tokens, n_tokens, start_pos);
}
static int wrap_d3d12_pc_burst(void* ctx, int32_t first_token, int32_t start_pos, int n_steps, int32_t* out_toks) {
    return d3d12_pc_forward_burst((SilD3d12PcState*)ctx, first_token, start_pos, n_steps, out_toks);
}
static int wrap_d3d12_pc_burst_sample(void* ctx, int32_t first_token, int32_t start_pos, int n_steps,
                                      float temp, float min_p, uint32_t rng_seed, int32_t* out_toks) {
    return d3d12_pc_forward_burst_sample((SilD3d12PcState*)ctx, first_token, start_pos, n_steps,
                                         temp, min_p, rng_seed, out_toks);
}
static int wrap_d3d12_pc_burst_batch(void* ctx, const int32_t* first_tokens, int32_t start_pos,
                                     int batch_b, int n_steps, int copy_prefix_kv,
                                     float temp, float min_p, uint32_t rng_seed, int32_t* out_toks) {
    return d3d12_pc_forward_burst_batch((SilD3d12PcState*)ctx, first_tokens, start_pos, batch_b,
                                        n_steps, copy_prefix_kv, temp, min_p, rng_seed, out_toks);
}
static int wrap_d3d12_pc_score_tokens(void* ctx, const int32_t* in_toks, const int32_t* tgt_toks,
                                      int n_steps, int32_t start_pos, float* out_lp, float* out_h) {
    return d3d12_pc_score_tokens((SilD3d12PcState*)ctx, in_toks, tgt_toks, n_steps, start_pos, out_lp, out_h);
}
static double wrap_d3d12_pc_sparsity(const void* ctx) { (void)ctx; return 0.0; }
#endif

static const SilBackendOps g_backends[] = {
    { "scalar", "Portable ISO C99 reference (zero SIMD/OS/GPU deps)", 0,
      wrap_scalar_create, wrap_scalar_free, wrap_scalar_reset, wrap_scalar_fwd, wrap_scalar_prefill, NULL, NULL, NULL, wrap_scalar_save_kv, wrap_scalar_load_kv, wrap_scalar_sparsity, wrap_scalar_sieve, NULL },
#if SIL_HAVE_X86_AVX2
    { "avx2", "Raptor Lake i7-13700K AVX2 + FMA3 + F16C + sparse W2^T", 1,
      wrap_avx2_create, wrap_avx2_free, wrap_avx2_reset, wrap_avx2_fwd, wrap_avx2_prefill, NULL, NULL, NULL, wrap_avx2_save_kv, wrap_avx2_load_kv, wrap_avx2_sparsity, wrap_avx2_sieve, NULL },
    { "avx2_vnni", "Raptor Lake 256-bit vpshufb INT8 + AVX-VNNI vpdpbusd", 1,
      wrap_avx2_vnni_create, wrap_avx2_free, wrap_avx2_reset, wrap_avx2_fwd, wrap_avx2_prefill, NULL, NULL, NULL, wrap_avx2_save_kv, wrap_avx2_load_kv, wrap_avx2_sparsity, wrap_avx2_sieve, NULL },
#endif
#if SIL_HAVE_D3D12_PC
    { "rdna3", "AMD Radeon RX 7900 XTX (D3D12 SM 6.6 Wave32 DXIL, Win+WSL2)", 1,
      wrap_rdna3_create, wrap_d3d12_pc_free, wrap_d3d12_pc_reset, wrap_d3d12_pc_fwd, wrap_d3d12_pc_prefill, NULL, NULL, NULL, NULL, NULL, wrap_d3d12_pc_sparsity, NULL, wrap_d3d12_pc_score_tokens },
    { "rdna3_burst", "AMD Radeon RX 7900 XTX (D3D12 SM 6.6 Wave32 Burst)", 1,
      wrap_rdna3_burst_create, wrap_d3d12_pc_free, wrap_d3d12_pc_reset, wrap_d3d12_pc_fwd, wrap_d3d12_pc_prefill, wrap_d3d12_pc_burst, wrap_d3d12_pc_burst_sample, wrap_d3d12_pc_burst_batch, NULL, NULL, wrap_d3d12_pc_sparsity, NULL, wrap_d3d12_pc_score_tokens },
    { "xe", "Intel UHD Graphics 770 (D3D12 SM 6.6 Wave16 DXIL, Win+WSL2)", 1,
      wrap_xe_create, wrap_d3d12_pc_free, wrap_d3d12_pc_reset, wrap_d3d12_pc_fwd, wrap_d3d12_pc_prefill, NULL, NULL, NULL, NULL, NULL, wrap_d3d12_pc_sparsity, NULL, wrap_d3d12_pc_score_tokens },
#endif
#if SIL_HAVE_JAGUAR
    { "jaguar", "Xbox One S AMD Jaguar 6C AVX1 + F16C + L2-Padded", 1,
      wrap_jaguar_create, wrap_jaguar_free, wrap_jaguar_reset, wrap_jaguar_fwd, wrap_jaguar_prefill, NULL, NULL, NULL, NULL, NULL, wrap_jaguar_sparsity, NULL, NULL },
    { "jaguar_int8", "Xbox One S AMD Jaguar 6C SSSE3 pshufb INT8 LUT", 1,
      wrap_jaguar_int8_create, wrap_jaguar_free, wrap_jaguar_reset, wrap_jaguar_fwd, wrap_jaguar_prefill, NULL, NULL, NULL, NULL, NULL, wrap_jaguar_sparsity, NULL, NULL },
#endif
#if SIL_HAVE_D3D12
    { "d3d12", "Xbox One S AMD GCN 1.1 Direct3D 12 Compute (12 CU)", 1,
      wrap_d3d12_create, wrap_d3d12_free, wrap_d3d12_reset, wrap_d3d12_fwd, wrap_d3d12_prefill, NULL, NULL, NULL, NULL, NULL, wrap_d3d12_sparsity, NULL, NULL },
#endif
#if SIL_HAVE_X86_AVX1
    { "cpu", "x86-64 Ivy Bridge AVX1 + F16C + sparse W2^T", 1,
      wrap_cpu_avx_create, wrap_cpu_free, wrap_cpu_reset, wrap_cpu_fwd, wrap_cpu_prefill, NULL, NULL, NULL, wrap_cpu_save_kv, wrap_cpu_load_kv, wrap_cpu_sparsity, NULL, NULL },
    { "cpu_int8", "x86-64 SSSE3 pshufb 16-way INT8 LUT", 1,
      wrap_cpu_int8_create, wrap_cpu_free, wrap_cpu_reset, wrap_cpu_fwd, wrap_cpu_prefill, NULL, NULL, NULL, wrap_cpu_save_kv, wrap_cpu_load_kv, wrap_cpu_sparsity, NULL, NULL },
#endif
#if SIL_HAVE_OPENCL
    { "mega", "NVIDIA GT 740M (Kepler sm_35 2-SMX persistent megakernel)", 1,
      wrap_mega_create, wrap_gpu_free, wrap_gpu_reset, wrap_gpu_fwd, wrap_gpu_prefill, NULL, NULL, NULL, NULL, NULL, wrap_gpu_sparsity, NULL, NULL },
    { "gt740m", "NVIDIA GT 740M (Kepler sm_35 fused PTX kernels)", 1,
      wrap_gt740m_create, wrap_gpu_free, wrap_gpu_reset, wrap_gpu_fwd, wrap_gpu_prefill, NULL, NULL, NULL, NULL, NULL, wrap_gpu_sparsity, NULL, NULL },
    { "hd4000", "Intel HD Graphics 4000 (1-WG SLM megakernel / zero-copy OpenCL)", 1,
      wrap_hd4000_create, wrap_gpu_free, wrap_gpu_reset, wrap_gpu_fwd, wrap_gpu_prefill, NULL, NULL, NULL, NULL, NULL, wrap_gpu_sparsity, NULL, NULL },
    { "hd4000_mega", "Intel HD Graphics 4000 (explicit Gen7 1-WG persistent megakernel)", 1,
      wrap_hd4000_mega_create, wrap_gpu_free, wrap_gpu_reset, wrap_gpu_fwd, wrap_gpu_prefill, NULL, NULL, NULL, NULL, NULL, wrap_gpu_sparsity, NULL, NULL },
#endif
};

struct SilEngine {
    const SilBackendOps* ops;
    void*                ctx;
};

static const SilBackendOps* find_backend(const char* name) {
    size_t n = sizeof(g_backends) / sizeof(g_backends[0]);
    if (name) {
        for (size_t i = 0; i < n; i++) {
            if (strcmp(g_backends[i].name, name) == 0) return &g_backends[i];
        }
    }
    return NULL;
}

SilEngine* sil_engine_create_ex(const SilModel* m, const char* backend_name, int num_threads, int fast_int8, SilKvType kv_type, const char* kernel_dir) {
    const SilBackendOps* ops = find_backend(backend_name);
    if (!ops) {
        if (!backend_name || strcmp(backend_name, "mega") == 0 || strcmp(backend_name, "auto") == 0) {
            ops = find_backend("rdna3");
            if (!ops) ops = find_backend("avx2");
            if (!ops) ops = find_backend("cpu");
            if (!ops) ops = find_backend("scalar");
        } else {
            fprintf(stderr, "[BACKEND] Backend '%s' not available in this build.\n", backend_name);
            return NULL;
        }
    }
    void* ctx = ops->create(m, num_threads, fast_int8, kv_type, kernel_dir);
    if (!ctx) return NULL;
    SilEngine* e = (SilEngine*)calloc(1, sizeof(SilEngine));
    if (!e) { ops->free(ctx); return NULL; }
    e->ops = ops;
    e->ctx = ctx;
    return e;
}

SilEngine* sil_engine_create(const SilModel* m, const char* backend_name, int num_threads, int fast_int8, const char* kernel_dir) {
    return sil_engine_create_ex(m, backend_name, num_threads, fast_int8, SIL_KV_FP32, kernel_dir);
}

void sil_engine_free(SilEngine* e) {
    if (!e) return;
    if (e->ctx && e->ops && e->ops->free) e->ops->free(e->ctx);
    free(e);
}

void sil_engine_reset_kv(SilEngine* e) {
    if (e && e->ops && e->ops->reset_kv) e->ops->reset_kv(e->ctx);
}

int32_t sil_engine_forward_token(SilEngine* e, int32_t token, int32_t pos, float* out_logits) {
    if (!e || !e->ops || !e->ops->forward_token) return -1;
    return e->ops->forward_token(e->ctx, token, pos, out_logits);
}

int sil_engine_prefill(SilEngine* e, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!e || !e->ops) return -1;
    if (e->ops->prefill_tokens) return e->ops->prefill_tokens(e->ctx, tokens, n_tokens, start_pos);
    for (int i = 0; i < n_tokens; i++) {
        e->ops->forward_token(e->ctx, tokens[i], start_pos + i, NULL);
    }
    return 0;
}

int sil_engine_can_burst(const SilEngine* e) {
    return (e && e->ops && e->ops->forward_burst != NULL) ? 1 : 0;
}

int sil_engine_forward_burst(SilEngine* e, int32_t first_token, int32_t start_pos, int n_steps, int32_t* out_toks) {
    if (!e || !e->ops || !e->ops->forward_burst) return -1;
    return e->ops->forward_burst(e->ctx, first_token, start_pos, n_steps, out_toks);
}

int sil_engine_can_burst_sample(const SilEngine* e) {
    return (e && e->ops && e->ops->forward_burst_sample != NULL) ? 1 : 0;
}

int sil_engine_forward_burst_sample(SilEngine* e, int32_t first_token, int32_t start_pos, int n_steps,
                                    float temp, float min_p, uint32_t rng_seed, int32_t* out_toks) {
    if (!e || !e->ops || !e->ops->forward_burst_sample) return -1;
    return e->ops->forward_burst_sample(e->ctx, first_token, start_pos, n_steps, temp, min_p, rng_seed, out_toks);
}

int sil_engine_can_burst_batch(const SilEngine* e) {
    return (e && e->ops && e->ops->forward_burst_batch != NULL) ? 1 : 0;
}

int sil_engine_forward_burst_batch(SilEngine* e, const int32_t* first_tokens, int32_t start_pos,
                                   int batch_b, int n_steps, int copy_prefix_kv,
                                   float temp, float min_p, uint32_t rng_seed, int32_t* out_toks) {
    if (!e || !e->ops || !e->ops->forward_burst_batch) return -1;
    return e->ops->forward_burst_batch(e->ctx, first_tokens, start_pos, batch_b, n_steps,
                                       copy_prefix_kv, temp, min_p, rng_seed, out_toks);
}

int sil_engine_can_kv_snapshot(const SilEngine* e) {
    return (e && e->ops && e->ops->save_kv != NULL && e->ops->load_kv != NULL) ? 1 : 0;
}

int sil_engine_save_kv(const SilEngine* e, const char* path, int32_t n_tokens, uint64_t prefix_hash) {
    if (!e || !e->ops || !e->ops->save_kv) return -1;
    return e->ops->save_kv(e->ctx, path, n_tokens, prefix_hash);
}

int sil_engine_load_kv(SilEngine* e, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash) {
    if (!e || !e->ops || !e->ops->load_kv) return -1;
    return e->ops->load_kv(e->ctx, path, out_n_tokens, out_prefix_hash);
}

int sil_engine_set_sieve_kv(SilEngine* e, int budget, int recent_win, int n_clusters,
                            float imp_temp, int dense_layers, int use_iso) {
    if (!e || !e->ops || !e->ops->set_sieve_kv) return -1;
    return e->ops->set_sieve_kv(e->ctx, budget, recent_win, n_clusters,
                                imp_temp, dense_layers, use_iso);
}

int sil_engine_score_tokens(SilEngine* e, const int32_t* in_toks, const int32_t* tgt_toks,
                            int n_steps, int32_t start_pos, float* out_lp, float* out_h) {
    if (!e || !e->ops || !e->ops->score_tokens) return -1;
    return e->ops->score_tokens(e->ctx, in_toks, tgt_toks, n_steps, start_pos, out_lp, out_h);
}

const char* sil_engine_name(const SilEngine* e) {
    return (e && e->ops) ? e->ops->name : "none";
}

double sil_engine_ffn_sparsity(const SilEngine* e) {
    return (e && e->ops && e->ops->get_ffn_sparsity) ? e->ops->get_ffn_sparsity(e->ctx) : 0.0;
}

void sil_backend_list_print(void) {
    size_t n = sizeof(g_backends) / sizeof(g_backends[0]);
    printf("Compiled Shale Backends (AVX1=%d, AVX2=%d, AVXVNNI=%d, D3D12_PC=%d, VK_WMMA=%d, JAGUAR=%d, D3D12=%d, OPENCL=%d, BIG_ENDIAN=%d):\n",
           SIL_HAVE_X86_AVX1, SIL_HAVE_X86_AVX2, SIL_HAVE_X86_AVXVNNI, SIL_HAVE_D3D12_PC, SIL_HAVE_VULKAN_WMMA,
           SIL_HAVE_JAGUAR, SIL_HAVE_D3D12, SIL_HAVE_OPENCL, sil_is_big_endian());
    for (size_t i = 0; i < n; i++) {
        printf("  %-12s | %-9s | %s\n",
               g_backends[i].name,
               g_backends[i].is_native_intrinsic ? "intrinsic" : "portable",
               g_backends[i].desc);
    }
#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
    printf("  %-12s | %-9s | AMD RX 7900 XTX Vulkan 1.4 VK_KHR_cooperative_matrix WMMA (%s)\n",
           "vk_wmma", "intrinsic", vk_wmma_is_available() ? "available" : "unavailable");
#endif
}
