#ifndef SHALE_D3D12_TRAIN_INTERNAL_HPP
#define SHALE_D3D12_TRAIN_INTERNAL_HPP

#include "backends/d3d12/d3d12_engine.h"
#include "core/platform.h"
#if SIL_HAVE_JAGUAR
#include "backends/cpu/cpu_jaguar.h"
#endif

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <d3dcompiler.h>
#include <stddef.h>
#include <stdint.h>

extern "C" void sil_d3d12_read_gpu_qpc(int64_t* out_qpc, int64_t* out_freq);

template <typename T>
static inline void SafeRelT(T*& p) {
    if (p) { p->Release(); p = nullptr; }
}

typedef HRESULT (WINAPI *PFN_ShaleD3D12CreateDeviceT)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
typedef HRESULT (WINAPI *PFN_ShaleD3D12SerializeRootSigT)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
typedef HRESULT (WINAPI *PFN_ShaleD3DCompileT)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);

struct TrainBuf {
    ID3D12Resource* res = nullptr;
    uint64_t        bytes = 0;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    void*           cpu_ptr = nullptr;
};

struct TrainRC {
    uint32_t p0, p1, p2, p3, p4, p5;
    float    f0, f1;
};

struct D3d12TrainCtx {
    ID3D12Device*              dev = nullptr;
    ID3D12CommandQueue*        queue = nullptr;
    ID3D12CommandAllocator*    alloc = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    ID3D12RootSignature*       rs = nullptr;
    ID3D12Fence*               fence = nullptr;
    UINT64                     fence_val = 0;
    HANDLE                     fence_ev = nullptr;
    bool                       uma = false;
    bool                       cache_coherent_uma = false;
    char                       dev_name[128] = {0};

    ID3D12PipelineState* pso_sgemm_nn = nullptr;
    ID3D12PipelineState* pso_sgemm_nt = nullptr;
    ID3D12PipelineState* pso_sgemm_tn = nullptr;
    ID3D12PipelineState* pso_sgemm_nn_128 = nullptr;
    ID3D12PipelineState* pso_sgemm_nt_128 = nullptr;
    ID3D12PipelineState* pso_sgemm_tn_128 = nullptr;
    ID3D12PipelineState* pso_sgemm_nn_128x64 = nullptr;
    ID3D12PipelineState* pso_sgemm_nt_128x64 = nullptr;
    ID3D12PipelineState* pso_sgemm_tn_128x64 = nullptr;
    ID3D12PipelineState* pso_ste_t158 = nullptr;
    ID3D12PipelineState* pso_emb_fwd = nullptr;
    ID3D12PipelineState* pso_emb_bwd = nullptr;
    ID3D12PipelineState* pso_rms_fwd = nullptr;
    ID3D12PipelineState* pso_rms_dx = nullptr;
    ID3D12PipelineState* pso_rms_dw = nullptr;
    ID3D12PipelineState* pso_rope = nullptr;
    ID3D12PipelineState* pso_attn_fwd = nullptr;
    ID3D12PipelineState* pso_attn_dq = nullptr;
    ID3D12PipelineState* pso_attn_dkv = nullptr;
    ID3D12PipelineState* pso_attn_fwd_64 = nullptr;
    ID3D12PipelineState* pso_attn_dq_64 = nullptr;
    ID3D12PipelineState* pso_attn_dkv_64 = nullptr;
    ID3D12PipelineState* pso_attn_fwd_tile64 = nullptr;
    ID3D12PipelineState* pso_attn_dq_tile64 = nullptr;
    ID3D12PipelineState* pso_attn_dkv_tile64 = nullptr;
    ID3D12PipelineState* pso_attn_fwd_tile32 = nullptr;
    ID3D12PipelineState* pso_attn_dq_tile32 = nullptr;
    ID3D12PipelineState* pso_attn_dkv_tile32 = nullptr;
    ID3D12PipelineState* pso_glu_fwd = nullptr;
    ID3D12PipelineState* pso_glu_bwd = nullptr;
    ID3D12PipelineState* pso_vec_add = nullptr;
    ID3D12PipelineState* pso_zero = nullptr;
    ID3D12PipelineState* pso_ce = nullptr;
    ID3D12PipelineState* pso_adamw = nullptr;
    ID3D12PipelineState* pso_muon_prep = nullptr;
    ID3D12PipelineState* pso_muon_frob_part = nullptr;
    ID3D12PipelineState* pso_muon_frob_inv = nullptr;
    ID3D12PipelineState* pso_muon_scale = nullptr;
    ID3D12PipelineState* pso_muon_axpby = nullptr;
    ID3D12PipelineState* pso_muon_apply = nullptr;
    ID3D12QueryHeap*     ts_heap = nullptr;
    ID3D12Resource*      ts_rb = nullptr;
    UINT64               ts_freq = 0;
    struct ProfSpan { uint16_t s, e, cat; };
    ProfSpan             prof_spans[512] = {};
    int                  prof_n_spans = 0;
    uint32_t             prof_slot = 0;
    bool                 prof_active = false;
    double               prof_ms[7] = {};
    bool                 device_removed = false;
};

struct GpuParam {
    TrainBuf w, dw, m, v, wq;
    size_t   elems;
};

struct LParams {
    GpuParam rms_att, rms_ffn, wq, wk, wv, wo, w1, w3, w2;
};

struct LActs {
    TrainBuf x_in, x_att, inv_att, q, k, v, probs, att_out, x_mid, x_ffn, inv_ffn, h1, h3, glu;
};

#define D3D12_CKPT_MAGIC   0x4B434C53u /* "SLCK" */
#define D3D12_CKPT_VERSION 1u
struct D3d12CkptHeader {
    uint32_t  magic;
    uint32_t  version;
    SilConfig cfg;
    int32_t   step;
    int32_t   total_steps;
    int32_t   qat_t158;
    int32_t   lr_sched;
    uint32_t  rng_state;
    double    best_val_loss;
    double    total_elapsed_sec;
};

struct D3d12TrainRunState {
    D3d12TrainCtx*   c;
    const SilConfig* cfg;
    SilConfig        use_cfg;
    int B, S, N_tok, d, ff, q_dim, kv_dim, half_hd, qat;
    int use_fa_all, use_fa32;
    GpuParam*        p_emb;
    GpuParam*        p_rms_f;
    LParams*         lp;
    LActs*           la;
    TrainBuf         d_toks, d_tgts, d_rcos, d_rsin;
    TrainBuf         x_final, x_norm, inv_final, logits, losses;
    TrainBuf         dx, d_tmp, dq, dk, dv, d_attn_dot, d_h1, d_h3, d_glu;
    ID3D12Resource*  stage_up;
    ID3D12Resource*  stage_rb;
    int32_t*         h_in_all;
    int32_t*         h_tgt_all;
    float*           h_loss;
    const int32_t*   val_toks;
    size_t           n_val_toks;
};

/* Context, buffer & profiling helpers (d3d12_train_ctx.cpp) */
bool d3d12_train_alloc_buf(D3d12TrainCtx* c, uint64_t bytes, TrainBuf* out);
void d3d12_train_free_buf(TrainBuf* b);
bool d3d12_train_alloc_shared_buf(D3d12TrainCtx* c, uint64_t bytes, TrainBuf* out);
void d3d12_train_sync_submit(D3d12TrainCtx* c);
bool d3d12_train_upload_bytes(D3d12TrainCtx* c, const void* src, uint64_t bytes, TrainBuf* dst);
bool d3d12_train_readback_bytes(D3d12TrainCtx* c, const TrainBuf* src, uint64_t bytes, void* dst);
ID3D12Resource* d3d12_train_alloc_stage_buf(D3d12TrainCtx* c, uint64_t bytes, D3D12_HEAP_TYPE htype, D3D12_RESOURCE_STATES st);
void d3d12_train_upload_stage_sync(D3d12TrainCtx* c, ID3D12Resource* stage, const void* src, uint64_t bytes, const TrainBuf* dst);
void d3d12_train_readback_stage_sync(D3d12TrainCtx* c, ID3D12Resource* stage, const TrainBuf* src, uint64_t bytes, void* dst);
void d3d12_train_uav_barrier(D3d12TrainCtx* c, ID3D12Resource* r);
void d3d12_train_uav_barrier_batch(D3d12TrainCtx* c, ID3D12Resource* const* res, UINT count);
void d3d12_train_set_val_stats(float vloss, float vppl, float vbest);
void d3d12_train_set_hybrid_stats(int ga_gpu, int ga_cpu, double gpu_ms, double cpu_ms);
int  d3d12_train_prof_begin(D3d12TrainCtx* c, int cat);
void d3d12_train_prof_end(D3d12TrainCtx* c, int idx);
D3d12TrainCtx* d3d12_train_create_ctx(const char* kernel_dir);
void d3d12_train_free_ctx(D3d12TrainCtx* c);

/* Tensor & optimizer dispatch helpers (d3d12_train_ops.cpp) */
void d3d12_train_dispatch_sgemm_ex(D3d12TrainCtx* c, int trans_a, int trans_b,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   const TrainBuf* A, const TrainBuf* B, TrainBuf* C,
                                   float alpha, float beta, bool barrier, const TrainBuf* D_res = nullptr);
void d3d12_train_dispatch_sgemm(D3d12TrainCtx* c, int trans_a, int trans_b,
                                uint32_t M, uint32_t N, uint32_t K,
                                const TrainBuf* A, const TrainBuf* B, TrainBuf* C,
                                float alpha, float beta);
void d3d12_train_alloc_param(D3d12TrainCtx* c, GpuParam* p, size_t elems, const float* init_data, int alloc_q);
void d3d12_train_free_param(GpuParam* p);
void d3d12_train_dispatch_zero_ex(D3d12TrainCtx* c, TrainBuf* b, size_t elems, bool barrier);
void d3d12_train_dispatch_zero(D3d12TrainCtx* c, TrainBuf* b, size_t elems);
void d3d12_train_dispatch_adamw(D3d12TrainCtx* c, GpuParam* p, const TrainBuf* adam_params);
void d3d12_train_dispatch_muon_ns5(D3d12TrainCtx* c, GpuParam* p, uint32_t M, uint32_t N, float lr, float wd,
                                   TrainBuf* mu_X, TrainBuf* mu_X2, TrainBuf* mu_A, TrainBuf* mu_A2, TrainBuf* mu_B,
                                   TrainBuf* mu_partial, TrainBuf* mu_inv);
int  d3d12_train_write_ckpt_param(void* fp, D3d12TrainCtx* c, const GpuParam* p, float* tmp);
int  d3d12_train_read_ckpt_param(void* fp, D3d12TrainCtx* c, GpuParam* p, float* tmp);

/* Sanity checks (d3d12_train_check.cpp / d3d12_train_check_fa.cpp) */
int d3d12_train_check_attn(D3d12TrainCtx* c, float* out_err_att64);

/* Checkpoint & validation helpers (d3d12_train_ckpt.cpp) */
void d3d12_train_save_ckpt(D3d12TrainRunState* rs, const char* out_prefix, float* ckpt_tmp,
                           int cur_step, int tot_steps, int lr_sched, uint32_t rng,
                           double best_val_loss, double prior_elapsed);
int  d3d12_train_resume_ckpt(D3d12TrainRunState* rs, const char* resume_path, float* ckpt_tmp,
                             int* out_step, uint32_t* io_rng, double* out_best_val, double* out_elapsed);
void d3d12_train_eval_val(D3d12TrainRunState* rs, int cur_step, double* io_best_val_loss);

/* GPU microbatch execution (d3d12_train_exec.cpp) */
double d3d12_train_run_microbatches(D3d12TrainRunState* rs, int grad_accum, int ga_gpu,
                                    bool coalesced_bwd_opt, int dual_active);

/* Multi-core Jaguar AVX1 CPU microbatch trainer (d3d12_train_cpu*.cpp) */
#define CPU_TRAIN_MAX_THREADS 5

typedef void (*CpuTrainFn)(void* ctx, int tid, int nthreads);

struct LayerParamOffs { size_t ra, rf, wq, wk, wv, wo, w1, w3, w2; };
struct ParamOffs {
    size_t emb, rms_f, total_bytes;
    LayerParamOffs L[64];
};

struct CpuTrainLayer {
    float *rms_att_w, *rms_att_dw;
    float *rms_ffn_w, *rms_ffn_dw;
    float *wq_w, *wq_q, *wq_dw;
    float *wk_w, *wk_q, *wk_dw;
    float *wv_w, *wv_q, *wv_dw;
    float *wo_w, *wo_q, *wo_dw;
    float *w1_w, *w1_q, *w1_dw;
    float *w3_w, *w3_q, *w3_dw;
    float *w2_w, *w2_q, *w2_dw;
    float *x_in, *x_att, *inv_att, *q, *k, *v, *probs, *att_out, *x_mid, *x_ffn, *inv_ffn, *h1, *h3, *glu;
};

struct CpuTrainCtx {
    const SilConfig* cfg;
    int B, S, N_tok, qat, grad_accum;
    int n_threads;
    SilThread    coord_th;
    SilThread    workers[CPU_TRAIN_MAX_THREADS];
    HANDLE       coord_start_ev;
    HANDLE       coord_done_ev;
    HANDLE       worker_wake_ev;
    SilAtomic32  job_seq;
    SilAtomic32  shutdown;
    CpuTrainFn   cur_fn;
    void*        cur_ctx;
    uint8_t      _pad0[64];
    SilAtomic32  done_count;
    uint8_t      _pad1[64];

    ParamOffs    po;
    uint8_t*     w_base;
    uint8_t*     dw_base;
    int          dw_is_external;

    float *rcos, *rsin;
    float *emb_w, *emb_dw;
    float *rms_f_w, *rms_f_dw;
    float *dw_scratch;
    CpuTrainLayer* L;
    float *x_final, *x_norm, *inv_final, *logits, *losses;
    float *dx, *d_tmp, *dq, *dk, *dv, *d_attn_dot, *d_h1, *d_h3, *d_glu;

    const int32_t* h_in_all;
    const int32_t* h_tgt_all;
    int    ga_start;
    int    ga_count;
    int    step_qat;
    double loss_sum;
    double elapsed_ms;
    double t_sgemm_ms;
    double t_ce_ms;
    double t_attn_ms;
    double t_other_ms;
};

struct CpuSgemmTask {
    int ta, tb;
    int M, N, K;
    const float *A, *B;
    float *C;
    float alpha, beta;
};

struct CpuZeroTask { uint8_t* ptr; size_t bytes; };
struct CpuCopyTask { uint8_t* dst; const uint8_t* src; size_t bytes; };
struct CpuEmbedFwdTask { const int32_t* toks; const float* emb_w; float* dst; int N, d, V; };
struct CpuGluFwdTask { const float* h1; const float* h3; float* glu; int total; };
struct CpuGluBwdTask { const float* h1; const float* h3; const float* d_glu; float* d_h1; float* d_h3; int total; };
struct CpuCeTask { float* logits; const int32_t* tgts; float* losses; int N, V; float inv_N; };
struct CpuAttnTask {
    CpuTrainCtx* ct;
    CpuTrainLayer* ly;
    int B, S, n_heads, n_kv, hd;
    float scale;
};

void d3d12_cpu_compute_param_offs(const SilConfig* cfg, ParamOffs* po);
void d3d12_cpu_train_par(CpuTrainCtx* ct, CpuTrainFn fn, void* ctx);
CpuTrainCtx* d3d12_cpu_train_alloc(const SilConfig* cfg, int B, int S, int qat, int grad_accum,
                                   const float* rcos, const float* rsin,
                                   const ParamOffs* po, uint8_t* external_dw_base);
void d3d12_cpu_train_free(CpuTrainCtx* ct);

void d3d12_cpu_sgemm_worker(void* vctx, int tid, int nthreads);
void d3d12_cpu_sgemm(CpuTrainCtx* ct, int ta, int tb, int M, int N, int K,
                     const float* A, const float* B, float* C, float alpha, float beta);
void d3d12_cpu_quant_ste(CpuTrainCtx* ct, const float* w, float* wq, int rows, int cols);
void d3d12_cpu_zero_worker(void* vctx, int tid, int nthreads);
void d3d12_cpu_copy_worker(void* vctx, int tid, int nthreads);
void d3d12_cpu_embed_fwd_worker(void* vctx, int tid, int nthreads);
void d3d12_cpu_rmsnorm_fwd(CpuTrainCtx* ct, const float* x, const float* w, float* y, float* inv_out, int N, int d, float eps);
void d3d12_cpu_rmsnorm_bwd(CpuTrainCtx* ct, const float* dy, const float* x, const float* w, const float* inv_r,
                           float* dx, float* dw, int N, int d);
void d3d12_cpu_rope_fwd_bwd(CpuTrainCtx* ct, float* vec, const float* rcos, const float* rsin,
                            int N, int n_heads, int hd, int S, int is_bwd);
void d3d12_cpu_glu_fwd_worker(void* vctx, int tid, int nthreads);
void d3d12_cpu_glu_bwd_worker(void* vctx, int tid, int nthreads);
void d3d12_cpu_ce_worker(void* vctx, int tid, int nthreads);
void d3d12_cpu_axpy_avx1(float* dst, const float* src, float alpha, int n);
void d3d12_cpu_attn_fwd_worker(void* vctx, int tid, int nthreads);
void d3d12_cpu_attn_dq_worker(void* vctx, int tid, int nthreads);
void d3d12_cpu_attn_dkv_worker(void* vctx, int tid, int nthreads);

#endif /* SHALE_D3D12_TRAIN_INTERNAL_HPP */
