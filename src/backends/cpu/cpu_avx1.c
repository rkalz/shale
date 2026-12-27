#include "backends/cpu/cpu_avx1.h"
#include "backends/cpu/cpu_jaguar.h"
#include "core/platform.h"
#if defined(SIL_XBOX_UWP)
#include "ui/xbox_uwp/xbox_runner.h"
#endif
#include "backends/cpu/cpu_scalar.h"
#include "layers/norm.h"
#include "layers/rope.h"
#include "layers/kv_cache.h"
#include "layers/attention.h"
#include "layers/activation.h"
#include "layers/attnres.h"
#include "layers/moe.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#if SIL_HAVE_X86_AVX1
#include <immintrin.h>

#define MAX_CPU_WORKERS 8

typedef void (*CpuTaskFn)(void* ctx, int tid, int nthreads);

typedef struct {
    SilThread    thread;
    int          tid;
    SilCpuState* owner;
} CpuWorker;

typedef struct {
    uint8_t* qs;       /* [n_rb * n_quads * 16], 64-byte aligned */
    int32_t  rows;
    int32_t  n_rb;     /* (rows + 15) / 16 */
    int32_t  n_blocks; /* pcols / 80 */
    int32_t  n_quads;  /* pcols / 4 (always n_blocks * 20) */
} SilT158Int8Mat;

struct SilCpuState {
    const SilModel* m;
    int num_threads;
    int fast_int8;

    /* Spin-barrier worker pool (64-byte padded around done_count for multi-cluster L2) */
    CpuWorker    workers[MAX_CPU_WORKERS];
    SilAtomic32  job_seq;
    SilAtomic32  shutdown;
    CpuTaskFn    cur_fn;
    void*        cur_ctx;
    uint8_t      _pad_barrier_pre[64];
    SilAtomic32  done_count;
    uint8_t      _pad_barrier_post[64];

    /* Precomputed RoPE cos/sin tables [max_seq_len * (head_dim/2)] */
    float* rope_cos;
    float* rope_sin;

    /* Activation scratch buffers (64-byte aligned) */
    float* x;
    float* xb;
    float* xb2;
    float* hb;
    float* hb2;
    float* q;
    float* k;
    float* v;
    float* att;
    float* logits;
    float* t158_lut; /* [max_groups * 243] */

    /* KV cache: [n_layers * max_seq_len * kv_dim] */
    SilKvType kv_type;
    float*    k_cache;
    float*    v_cache;
    uint16_t* k_cache_f16;
    uint16_t* v_cache_f16;
    int8_t*   k_cache_i8;
    int8_t*   v_cache_i8;
    float*    k_scales;
    float*    v_scales;
    float*    v0_cur;
    float*    ar_pool;
    float*    ar_p;
    float*    moe_tmp;

    /* PowerInfer/TurboSparse dual-side sparse W2^T column-major cache (T158) */
    int8_t** w2_col_t158;
    int32_t  w2_col_stride;
    int32_t* nz_idx;
    float*   nz_val;

    /* SSSE3 pshufb 16-way INT8 LUT cache (--fast-int8, T158 only) */
    uint8_t*       t158_lut_u8;
    float*         t158_act_scales;
    SilT158Int8Mat* p_layers;
    SilT158Int8Mat  p_lm_head;

    /* PowerInfer/TurboSparse exact ReLU^2 activation sparsity telemetry */
    uint64_t ffn_zero_count;
    uint64_t ffn_total_count;
};

static SilThreadRet SIL_THREAD_CALL cpu_worker_proc(void* param) {
    CpuWorker* w = (CpuWorker*)param;
    SilCpuState* st = w->owner;
    int32_t last_seq = 0;
    for (;;) {
        int spin = 0;
        while (sil_atomic_load(&st->job_seq) == last_seq) {
            if (sil_atomic_load(&st->shutdown)) return (SilThreadRet)0;
            sil_cpu_pause();
#if defined(SIL_XBOX_UWP)
            if ((++spin & 4095) == 0) Sleep(0);
#else
            (void)spin;
#endif
        }
        if (sil_atomic_load(&st->shutdown)) return (SilThreadRet)0;
        last_seq = sil_atomic_load(&st->job_seq);
        SIL_JAGUAR_TIME_BEGIN();
        st->cur_fn(st->cur_ctx, w->tid, st->num_threads);
        SIL_JAGUAR_TIME_END(w->tid);
        sil_atomic_inc(&st->done_count);
    }
}

static void cpu_parallel_for(SilCpuState* st, CpuTaskFn fn, void* ctx) {
    if (st->num_threads <= 1) {
        SIL_JAGUAR_TIME_BEGIN();
        fn(ctx, 0, 1);
        SIL_JAGUAR_TIME_END(0);
        return;
    }
    st->cur_fn = fn;
    st->cur_ctx = ctx;
    sil_atomic_store(&st->done_count, 0);
    sil_mem_barrier();
    sil_atomic_inc(&st->job_seq);

    /* Main thread executes tid=0 */
    SIL_JAGUAR_TIME_BEGIN();
    fn(ctx, 0, st->num_threads);
    SIL_JAGUAR_TIME_END(0);

    int32_t target = (int32_t)(st->num_threads - 1);
    while (sil_atomic_load(&st->done_count) < target) {
        sil_cpu_pause();
    }
}

static void cpu_init_os_tuning(int num_threads) {
    sil_os_tune_process(num_threads);
}

static void pack_t158_int8_init(const SilMatrix* w, SilT158Int8Mat* dst) {
    int32_t pcols = ((w->cols + 79) / 80) * 80;
    if (w->padded_cols > pcols) pcols = w->padded_cols;
    dst->rows     = w->rows;
    dst->n_rb     = (w->rows + 15) / 16;
    dst->n_blocks = pcols / 80;
    dst->n_quads  = pcols / 4;
    size_t qbytes = (size_t)dst->n_rb * (size_t)dst->n_quads * 16u;
    dst->qs = (uint8_t*)sil_alloc_aligned(qbytes);
    memset(dst->qs, 0x44, qbytes); /* 0x44 = pair (4,4) -> (0,0,0,0) for padded lanes */
}

static void pack_t158_int8_range(const SilMatrix* w, SilT158Int8Mat* dst, int32_t r0, int32_t r1) {
    int32_t pcols = dst->n_quads * 4;
    int8_t* trits = (int8_t*)calloc((size_t)pcols, sizeof(int8_t));
    int32_t ng = w->padded_cols / 5;
    if (r1 > w->rows) r1 = w->rows;
    for (int32_t r = r0; r < r1; r++) {
        memset(trits, 0, (size_t)pcols);
        const uint8_t* qrow = w->qs + (size_t)r * ng;
        for (int32_t g = 0; g < ng; g++) {
            uint8_t b = qrow[g];
            for (int32_t k = 0; k < 5; k++) {
                int32_t col = g * 5 + k;
                int8_t tr = (int8_t)((b % 3u) - 1);
                b /= 3u;
                if (col < w->cols) trits[col] = tr;
            }
        }
        size_t rb_base = ((size_t)(r >> 4) * dst->n_quads) * 16u + (size_t)(r & 15);
        for (int32_t q = 0; q < dst->n_quads; q++) {
            uint8_t lo = (uint8_t)((trits[4 * q + 0] + 1) + 3 * (trits[4 * q + 1] + 1));
            uint8_t hi = (uint8_t)((trits[4 * q + 2] + 1) + 3 * (trits[4 * q + 3] + 1));
            dst->qs[rb_base + (size_t)q * 16u] = (uint8_t)(lo | (hi << 4));
        }
    }
    free(trits);
}

static void pack_t158_int8(const SilMatrix* w, SilT158Int8Mat* dst) {
    pack_t158_int8_init(w, dst);
    pack_t158_int8_range(w, dst, 0, w->rows);
}

typedef struct {
    const SilModel* m;
    SilCpuState*    st;
} CpuInitTaskCtx;

static void w2_col_unpack_worker(void* vctx, int tid, int nthreads) {
    CpuInitTaskCtx* ctx = (CpuInitTaskCtx*)vctx;
    const SilModel* m = ctx->m;
    SilCpuState* st = ctx->st;
    const SilConfig* c = &m->cfg;
    for (int32_t l = tid; l < c->n_layers; l += nthreads) {
        if (m->layers[l].is_moe) continue;
        const SilMatrix* w2 = &m->layers[l].w2;
        if (w2->rows <= 0 || w2->cols <= 0) continue;
        size_t col_bytes = (size_t)w2->cols * (size_t)st->w2_col_stride;
        int8_t* wt = (int8_t*)sil_alloc_aligned(col_bytes);
        if (!wt) continue;
        memset(wt, 0, col_bytes);
        int32_t ng = w2->padded_cols / 5;
        for (int32_t r = 0; r < c->d_model; r++) {
            const uint8_t* qrow = w2->qs + (size_t)r * ng;
            for (int32_t g = 0; g < ng; g++) {
                uint8_t b = qrow[g];
                for (int32_t k = 0; k < 5; k++) {
                    int32_t col = g * 5 + k;
                    int8_t w = (int8_t)((b % 3u) - 1);
                    b /= 3u;
                    if (col < w2->cols) wt[(size_t)col * st->w2_col_stride + r] = w;
                }
            }
        }
        st->w2_col_t158[l] = wt;
    }
}

static void pack_layers_int8_worker(void* vctx, int tid, int nthreads) {
    CpuInitTaskCtx* ctx = (CpuInitTaskCtx*)vctx;
    const SilModel* m = ctx->m;
    SilCpuState* st = ctx->st;
    int32_t total = m->cfg.n_layers * 7;
    for (int32_t idx = tid; idx < total; idx += nthreads) {
        int32_t l = idx / 7;
        int32_t k = idx % 7;
        const SilLayer* L = &m->layers[l];
        const SilMatrix* mats[7] = { &L->wq, &L->wk, &L->wv, &L->wo, &L->w1, &L->w3, &L->w2 };
        if (mats[k]->rows > 0 && mats[k]->cols > 0) {
            pack_t158_int8(mats[k], &st->p_layers[idx]);
        }
    }
}

static void pack_lm_head_int8_worker(void* vctx, int tid, int nthreads) {
    CpuInitTaskCtx* ctx = (CpuInitTaskCtx*)vctx;
    const SilMatrix* w = &ctx->m->lm_head;
    SilT158Int8Mat* dst = &ctx->st->p_lm_head;
    int32_t rb0 = (dst->n_rb * tid) / nthreads;
    int32_t rb1 = (dst->n_rb * (tid + 1)) / nthreads;
    if (rb1 > rb0) {
        pack_t158_int8_range(w, dst, rb0 * 16, rb1 * 16);
    }
}

SilCpuState* cpu_state_create_opts(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type) {
    if (num_threads < 1) num_threads = 2;
    if (num_threads > MAX_CPU_WORKERS) num_threads = MAX_CPU_WORKERS;

    SilCpuState* st = (SilCpuState*)sil_alloc_aligned(sizeof(SilCpuState));
    if (!st) return NULL;
    st->m = m;
    st->num_threads = num_threads;
    st->fast_int8 = (fast_int8 && m->cfg.quant_type == SIL_QUANT_T158) ? 1 : 0;
    st->kv_type = kv_type;
    if (st->fast_int8) {
        size_t est_repack = sil_model_active_bytes(m) * 3u;
        if (!sil_os_mem_can_alloc(est_repack, "cpu_int8_repack")) {
            sil_free_aligned(st);
            return NULL;
        }
    }
    cpu_init_os_tuning(num_threads);

    const SilConfig* c = &m->cfg;
    int32_t q_dim  = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;

    int32_t max_ff = c->d_ff;
    if (c->arch_flags & SIL_FLAG_MOE) {
        if (m->moe.d_ff_shared > max_ff) max_ff = m->moe.d_ff_shared;
        if (m->moe.d_ff_expert > max_ff) max_ff = m->moe.d_ff_expert;
    }
    st->x      = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
    st->xb     = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
    st->xb2    = (float*)sil_alloc_aligned((size_t)q_dim * sizeof(float));
    st->hb     = (float*)sil_alloc_aligned((size_t)max_ff * sizeof(float));
    st->hb2    = (float*)sil_alloc_aligned((size_t)max_ff * sizeof(float));
    if (c->arch_flags & SIL_FLAG_MOE) {
        st->moe_tmp = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
        if (!st->moe_tmp) { cpu_state_free(st); return NULL; }
    }
    st->q      = (float*)sil_alloc_aligned((size_t)q_dim * sizeof(float));
    st->k      = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
    st->v      = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
    st->v0_cur = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
    if (c->arch_flags & SIL_FLAG_ATTNRES) {
        st->ar_pool = (float*)sil_alloc_aligned((size_t)SIL_ATTNRES_MAX_SRC * (size_t)c->d_model * sizeof(float));
        st->ar_p    = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
        if (!st->ar_pool || !st->ar_p) { cpu_state_free(st); return NULL; }
    }
    st->att    = (float*)sil_alloc_aligned((size_t)c->n_heads * c->max_seq_len * sizeof(float));
    st->logits = (float*)sil_alloc_aligned((size_t)c->vocab_size * sizeof(float));

    int32_t max_in = c->d_model;
    if (q_dim > max_in) max_in = q_dim;
    if (max_ff > max_in) max_in = max_ff;
    int32_t max_pcols = ((max_in + 79) / 80) * 80;
    st->t158_lut = (float*)sil_alloc_aligned((size_t)(max_pcols / 5) * 256u * sizeof(float));

    if (!st->x || !st->xb || !st->xb2 || !st->hb || !st->hb2 || !st->q || !st->k || !st->v ||
        !st->v0_cur || !st->att || !st->logits || !st->t158_lut) {
        cpu_state_free(st);
        return NULL;
    }

    size_t kv_elems = (size_t)c->n_layers * c->max_seq_len * kv_dim;
    if (kv_type == SIL_KV_FP16) {
        st->k_cache_f16 = (uint16_t*)sil_alloc_aligned(kv_elems * sizeof(uint16_t));
        st->v_cache_f16 = (uint16_t*)sil_alloc_aligned(kv_elems * sizeof(uint16_t));
        if (!st->k_cache_f16 || !st->v_cache_f16) { cpu_state_free(st); return NULL; }
    } else if (kv_type == SIL_KV_INT8) {
        size_t s_elems = (size_t)c->n_layers * c->max_seq_len * c->n_kv_heads;
        st->k_cache_i8 = (int8_t*)sil_alloc_aligned(kv_elems * sizeof(int8_t));
        st->v_cache_i8 = (int8_t*)sil_alloc_aligned(kv_elems * sizeof(int8_t));
        st->k_scales   = (float*)sil_alloc_aligned(s_elems * sizeof(float));
        st->v_scales   = (float*)sil_alloc_aligned(s_elems * sizeof(float));
        if (!st->k_cache_i8 || !st->v_cache_i8 || !st->k_scales || !st->v_scales) { cpu_state_free(st); return NULL; }
    } else {
        st->k_cache = (float*)sil_alloc_aligned(kv_elems * sizeof(float));
        st->v_cache = (float*)sil_alloc_aligned(kv_elems * sizeof(float));
        if (!st->k_cache || !st->v_cache) { cpu_state_free(st); return NULL; }
    }

    for (int t = 1; t < num_threads; t++) {
        st->workers[t].tid = t;
        st->workers[t].owner = st;
        st->workers[t].thread = sil_thread_create(cpu_worker_proc, &st->workers[t]);
        sil_thread_pin_and_boost(st->workers[t].thread, (num_threads == 2) ? 2 : t);
    }

    CpuInitTaskCtx ictx = { m, st };
    st->nz_idx = (int32_t*)sil_alloc_aligned((size_t)max_ff * sizeof(int32_t));
    st->nz_val = (float*)sil_alloc_aligned((size_t)max_ff * sizeof(float));
    if (c->quant_type == SIL_QUANT_T158 && !(c->arch_flags & SIL_FLAG_MOE)) {
        st->w2_col_stride = (c->d_model + 7) & ~7;
        size_t w2_total = (size_t)c->n_layers * (size_t)c->d_ff * (size_t)st->w2_col_stride;
        if (sil_os_mem_can_alloc(w2_total, "cpu_w2_colmajor")) {
            st->w2_col_t158 = (int8_t**)calloc((size_t)c->n_layers, sizeof(int8_t*));
            if (st->w2_col_t158) {
                cpu_parallel_for(st, w2_col_unpack_worker, &ictx);
                int w2_ok = 1;
                for (int32_t l = 0; l < c->n_layers; l++) {
                    if (!st->w2_col_t158[l]) { w2_ok = 0; break; }
                }
                if (!w2_ok) {
                    for (int32_t j = 0; j < c->n_layers; j++) sil_free_aligned(st->w2_col_t158[j]);
                    free(st->w2_col_t158);
                    st->w2_col_t158 = NULL;
                }
            }
        }
    }

    if (st->fast_int8) {
        st->t158_lut_u8     = (uint8_t*)sil_alloc_aligned((size_t)(max_pcols / 80) * 640u);
        st->t158_act_scales = (float*)sil_alloc_aligned((size_t)(max_pcols / 80) * sizeof(float));
        st->p_layers        = (SilT158Int8Mat*)calloc((size_t)c->n_layers * 7u, sizeof(SilT158Int8Mat));
        if (!st->t158_lut_u8 || !st->t158_act_scales || !st->p_layers) { cpu_state_free(st); return NULL; }
        cpu_parallel_for(st, pack_layers_int8_worker, &ictx);
        if (m->lm_head.quant_type == SIL_QUANT_T158) {
            pack_t158_int8_init(&m->lm_head, &st->p_lm_head);
            if (!st->p_lm_head.qs) { cpu_state_free(st); return NULL; }
        }
        for (int32_t l = 0; l < c->n_layers; l++) {
            for (int32_t k = 0; k < 7; k++) {
                if (k >= 4 && m->layers[l].w1.rows == 0) continue;
                if (!st->p_layers[l * 7 + k].qs) { cpu_state_free(st); return NULL; }
            }
        }
        if (m->lm_head.quant_type == SIL_QUANT_T158) {
            cpu_parallel_for(st, pack_lm_head_int8_worker, &ictx);
        }
    }

    int32_t half_hd = c->head_dim / 2;
    st->rope_cos = (float*)sil_alloc_aligned((size_t)c->max_seq_len * half_hd * sizeof(float));
    st->rope_sin = (float*)sil_alloc_aligned((size_t)c->max_seq_len * half_hd * sizeof(float));
    if (!st->rope_cos || !st->rope_sin) { cpu_state_free(st); return NULL; }
    sil_layer_rope_build_tables(st->rope_cos, st->rope_sin, c->max_seq_len, c->head_dim, c->rope_theta);

    return st;
}

SilCpuState* cpu_state_create_ex(const SilModel* m, int num_threads, int fast_int8) {
    return cpu_state_create_opts(m, num_threads, fast_int8, SIL_KV_FP32);
}

SilCpuState* cpu_state_create(const SilModel* m, int num_threads) {
    return cpu_state_create_opts(m, num_threads, 0, SIL_KV_FP32);
}

void cpu_state_free(SilCpuState* st) {
    if (!st) return;
    sil_atomic_store(&st->shutdown, 1);
    sil_mem_barrier();
    sil_atomic_inc(&st->job_seq);
    for (int t = 1; t < st->num_threads; t++) {
        sil_thread_join(st->workers[t].thread);
    }
    sil_free_aligned(st->rope_cos);
    sil_free_aligned(st->rope_sin);
    sil_free_aligned(st->x);
    sil_free_aligned(st->xb);
    sil_free_aligned(st->xb2);
    sil_free_aligned(st->hb);
    sil_free_aligned(st->hb2);
    sil_free_aligned(st->q);
    sil_free_aligned(st->k);
    sil_free_aligned(st->v);
    sil_free_aligned(st->v0_cur);
    sil_free_aligned(st->ar_pool);
    sil_free_aligned(st->ar_p);
    sil_free_aligned(st->moe_tmp);
    sil_free_aligned(st->att);
    sil_free_aligned(st->logits);
    sil_free_aligned(st->t158_lut);
    sil_free_aligned(st->k_cache);
    sil_free_aligned(st->v_cache);
    sil_free_aligned(st->k_cache_f16);
    sil_free_aligned(st->v_cache_f16);
    sil_free_aligned(st->k_cache_i8);
    sil_free_aligned(st->v_cache_i8);
    sil_free_aligned(st->k_scales);
    sil_free_aligned(st->v_scales);
    if (st->w2_col_t158) {
        for (int32_t l = 0; l < st->m->cfg.n_layers; l++) {
            sil_free_aligned(st->w2_col_t158[l]);
        }
        free(st->w2_col_t158);
    }
    sil_free_aligned(st->nz_idx);
    sil_free_aligned(st->nz_val);
    sil_free_aligned(st->t158_lut_u8);
    sil_free_aligned(st->t158_act_scales);
    if (st->p_layers) {
        for (int32_t i = 0; i < st->m->cfg.n_layers * 7; i++) {
            sil_free_aligned(st->p_layers[i].qs);
        }
        free(st->p_layers);
    }
    sil_free_aligned(st->p_lm_head.qs);
    sil_free_aligned(st);
}

void cpu_state_reset_kv(SilCpuState* st) {
    if (!st) return;
    const SilConfig* c = &st->m->cfg;
    size_t kv_elems = (size_t)c->n_layers * c->max_seq_len * (c->n_kv_heads * c->head_dim);
    if (st->k_cache) { memset(st->k_cache, 0, kv_elems * sizeof(float)); memset(st->v_cache, 0, kv_elems * sizeof(float)); }
    if (st->k_cache_f16) { memset(st->k_cache_f16, 0, kv_elems * sizeof(uint16_t)); memset(st->v_cache_f16, 0, kv_elems * sizeof(uint16_t)); }
    if (st->k_cache_i8) {
        size_t s_elems = (size_t)c->n_layers * c->max_seq_len * c->n_kv_heads;
        memset(st->k_cache_i8, 0, kv_elems); memset(st->v_cache_i8, 0, kv_elems);
        memset(st->k_scales, 0, s_elems * sizeof(float)); memset(st->v_scales, 0, s_elems * sizeof(float));
    }
    st->ffn_zero_count = 0;
    st->ffn_total_count = 0;
}

int cpu_state_save_kv(const SilCpuState* st, const char* path, int32_t n_tokens, uint64_t prefix_hash) {
    if (!st) return -1;
    const void* kb = (st->kv_type == SIL_KV_FP16) ? (const void*)st->k_cache_f16
                   : (st->kv_type == SIL_KV_INT8) ? (const void*)st->k_cache_i8 : (const void*)st->k_cache;
    const void* vb = (st->kv_type == SIL_KV_FP16) ? (const void*)st->v_cache_f16
                   : (st->kv_type == SIL_KV_INT8) ? (const void*)st->v_cache_i8 : (const void*)st->v_cache;
    return sil_kv_snapshot_write(path, &st->m->cfg, st->kv_type, n_tokens, prefix_hash,
                                 kb, vb, st->k_scales, st->v_scales);
}

int cpu_state_load_kv(SilCpuState* st, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash) {
    if (!st) return -1;
    cpu_state_reset_kv(st);
    void* kb = (st->kv_type == SIL_KV_FP16) ? (void*)st->k_cache_f16
             : (st->kv_type == SIL_KV_INT8) ? (void*)st->k_cache_i8 : (void*)st->k_cache;
    void* vb = (st->kv_type == SIL_KV_FP16) ? (void*)st->v_cache_f16
             : (st->kv_type == SIL_KV_INT8) ? (void*)st->v_cache_i8 : (void*)st->v_cache;
    return sil_kv_snapshot_read(path, &st->m->cfg, st->kv_type, out_n_tokens, out_prefix_hash,
                                kb, vb, st->k_scales, st->v_scales);
}

double cpu_get_ffn_sparsity(const SilCpuState* st) {
    if (!st || st->ffn_total_count == 0) return 0.0;
    return 100.0 * (double)st->ffn_zero_count / (double)st->ffn_total_count;
}

static inline float hsum_avx(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static void rmsnorm_avx1(float* o, const float* x, const float* w, int32_t n, float eps) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        __m256 v1 = _mm256_loadu_ps(x + i + 8);
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(v0, v0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(v1, v1));
    }
    float ss = hsum_avx(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
    for (; i < n; i++) o[i] = x[i] * inv * w[i];
    _mm256_zeroupper();
}

/* Branchless Zero-Multiply T158-TMAC LUT builder: power-of-2 stride 256 floats/group */
static void build_t158_lut_range(const float* x, int32_t cols, int32_t g0, int32_t g1, float* lut_out) {
    for (int32_t g = g0; g < g1; g++) {
        int32_t base = g * 5;
        float x0 = (base + 0 < cols) ? x[base + 0] : 0.0f;
        float x1 = (base + 1 < cols) ? x[base + 1] : 0.0f;
        float x2 = (base + 2 < cols) ? x[base + 2] : 0.0f;
        float x3 = (base + 3 < cols) ? x[base + 3] : 0.0f;
        float x4 = (base + 4 < cols) ? x[base + 4] : 0.0f;

        float a0[3] = { -x0, 0.0f, x0 };
        float a1[3] = { -x1, 0.0f, x1 };
        float a2[3] = { -x2, 0.0f, x2 };
        float a3[3] = { -x3, 0.0f, x3 };
        float a4[3] = { -x4, 0.0f, x4 };

        float t3[32];
        for (int i2 = 0; i2 < 3; i2++) {
            for (int i1 = 0; i1 < 3; i1++) {
                float s12 = a1[i1] + a2[i2];
                int idx = i2 * 9 + i1 * 3;
                t3[idx + 0] = s12 + a0[0];
                t3[idx + 1] = s12;
                t3[idx + 2] = s12 + a0[2];
            }
        }
        float* dst = lut_out + ((size_t)g << 8);
        for (int i4 = 0; i4 < 3; i4++) {
            for (int i3 = 0; i3 < 3; i3++) {
                float bias = a3[i3] + a4[i4];
                float* d = dst + i4 * 81 + i3 * 27;
                __m256 vb = _mm256_set1_ps(bias);
                _mm256_storeu_ps(d + 0,  _mm256_add_ps(_mm256_loadu_ps(t3 + 0),  vb));
                _mm256_storeu_ps(d + 8,  _mm256_add_ps(_mm256_loadu_ps(t3 + 8),  vb));
                _mm256_storeu_ps(d + 16, _mm256_add_ps(_mm256_loadu_ps(t3 + 16), vb));
                d[24] = t3[24] + bias;
                d[25] = t3[25] + bias;
                d[26] = t3[26] + bias;
            }
        }
    }
    _mm256_zeroupper();
}

void cpu_build_t158_lut(const float* x, int32_t cols, float* lut_out) {
    int32_t pcols = ((cols + 79) / 80) * 80;
    build_t158_lut_range(x, cols, 0, pcols / 5, lut_out);
}

typedef struct {
    const float* x;
    int32_t cols;
    int32_t ng;
    float* lut;
} CpuLutCtx;

static void lut_build_worker(void* vctx, int tid, int nthreads) {
    CpuLutCtx* ctx = (CpuLutCtx*)vctx;
    int32_t g0 = (ctx->ng * tid) / nthreads;
    int32_t g1 = (ctx->ng * (tid + 1)) / nthreads;
    build_t158_lut_range(ctx->x, ctx->cols, g0, g1, ctx->lut);
}

static void cpu_build_t158_lut_parallel(SilCpuState* st, const float* x, int32_t cols) {
    int32_t pcols = ((cols + 79) / 80) * 80;
    int32_t ng = pcols / 5;
    if (st->num_threads <= 1 || ng < 16) {
        build_t158_lut_range(x, cols, 0, ng, st->t158_lut);
        return;
    }
    CpuLutCtx lctx = { x, cols, ng, st->t158_lut };
    cpu_parallel_for(st, lut_build_worker, &lctx);
}

typedef struct {
    const SilMatrix* w;
    const float*     x;
    const float*     lut;
    const float*     gate; /* non-NULL => y[r] = ReLU(gate[r])^2 * dot(W[r], x), skipping dead rows */
    float*           y;
} CpuGemvCtx;

static void gemv_fp32_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* x = ctx->x;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t cols = w->cols;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    for (int32_t r = r0; r < r1; r++) {
        const float* row = w->f32 + (size_t)r * cols;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int32_t c = 0;
        for (; c + 15 < cols; c += 16) {
            _mm_prefetch((const char*)(row + c + 64), _MM_HINT_T0);
            __m256 w0 = _mm256_loadu_ps(row + c);
            __m256 x0 = _mm256_loadu_ps(x + c);
            __m256 w1 = _mm256_loadu_ps(row + c + 8);
            __m256 x1 = _mm256_loadu_ps(x + c + 8);
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(w0, x0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(w1, x1));
        }
        float sum = hsum_avx(_mm256_add_ps(acc0, acc1));
        for (; c < cols; c++) sum += row[c] * x[c];
        y[r] = sum;
    }
    _mm256_zeroupper();
}

static void gemv_q4_0_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* x = ctx->x;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t cols = w->cols;
    int32_t pcols = w->padded_cols;
    int32_t nb = pcols / 32;
    int32_t row_qbytes = pcols / 2;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8  = _mm_set1_epi8(8);

    int32_t r = r0;
    /* 2-row blocked Q4_0: share x vector loads across 2 rows */
    for (; r + 1 < r1; r += 2) {
        const uint8_t* qrow0 = w->qs + (size_t)r * row_qbytes;
        const uint8_t* qrow1 = qrow0 + row_qbytes;
        const uint16_t* srow0 = w->scales + (size_t)r * nb;
        const uint16_t* srow1 = srow0 + nb;
        float tot0 = 0.0f, tot1 = 0.0f;

        for (int32_t b = 0; b < nb; b++) {
            float sc0 = _cvtsh_ss(srow0[b]);
            float sc1 = _cvtsh_ss(srow1[b]);
            const float* xb = x + b * 32;
            __m256 xv0 = _mm256_loadu_ps(xb + 0);
            __m256 xv1 = _mm256_loadu_ps(xb + 8);
            __m256 xv2 = _mm256_loadu_ps(xb + 16);
            __m256 xv3 = _mm256_loadu_ps(xb + 24);

            __m128i raw0 = _mm_loadu_si128((const __m128i*)(qrow0 + b * 16));
            __m128i lo0 = _mm_sub_epi8(_mm_and_si128(raw0, mask0f), bias8);
            __m128i hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f), bias8);
            __m128i a0_15 = _mm_unpacklo_epi8(lo0, hi0);
            __m128i a16_31 = _mm_unpackhi_epi8(lo0, hi0);

            __m128i raw1 = _mm_loadu_si128((const __m128i*)(qrow1 + b * 16));
            __m128i lo1 = _mm_sub_epi8(_mm_and_si128(raw1, mask0f), bias8);
            __m128i hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f), bias8);
            __m128i b0_15 = _mm_unpacklo_epi8(lo1, hi1);
            __m128i b16_31 = _mm_unpackhi_epi8(lo1, hi1);

            #define Q4_DOT_ROW(w015, w1631, out_sum) do { \
                __m256 fw0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w015))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 4))), 1); \
                __m256 fw1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 12))), 1); \
                __m256 fw2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w1631))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 4))), 1); \
                __m256 fw3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 12))), 1); \
                __m256 bs = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(fw0, xv0), _mm256_mul_ps(fw1, xv1)), \
                                          _mm256_add_ps(_mm256_mul_ps(fw2, xv2), _mm256_mul_ps(fw3, xv3))); \
                out_sum += hsum_avx(bs); \
            } while(0)

            float d0 = 0.0f, d1 = 0.0f;
            Q4_DOT_ROW(a0_15, a16_31, d0);
            Q4_DOT_ROW(b0_15, b16_31, d1);
            #undef Q4_DOT_ROW
            tot0 += d0 * sc0;
            tot1 += d1 * sc1;
        }
        y[r]     = tot0;
        y[r + 1] = tot1;
    }

    for (; r < r1; r++) {
        const uint8_t* qrow = w->qs + (size_t)r * row_qbytes;
        const uint16_t* srow = w->scales + (size_t)r * nb;
        float total = 0.0f;

        for (int32_t b = 0; b < nb; b++) {
            float scale = _cvtsh_ss(srow[b]);
            const uint8_t* qb = qrow + b * 16;
            const float* xb = x + b * 32;

            __m128i raw = _mm_loadu_si128((const __m128i*)qb);
            __m128i lo_b = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
            __m128i hi_b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);

            __m128i w0_15 = _mm_unpacklo_epi8(lo_b, hi_b);
            __m128i w16_31 = _mm_unpackhi_epi8(lo_b, hi_b);

            __m128 f0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(w0_15));
            __m128 f1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 4)));
            __m256 fw0 = _mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1);

            __m128 f2 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 8)));
            __m128 f3 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 12)));
            __m256 fw1 = _mm256_insertf128_ps(_mm256_castps128_ps256(f2), f3, 1);

            __m128 f4 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(w16_31));
            __m128 f5 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 4)));
            __m256 fw2 = _mm256_insertf128_ps(_mm256_castps128_ps256(f4), f5, 1);

            __m128 f6 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 8)));
            __m128 f7 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 12)));
            __m256 fw3 = _mm256_insertf128_ps(_mm256_castps128_ps256(f6), f7, 1);

            __m256 bsum = _mm256_mul_ps(fw0, _mm256_loadu_ps(xb + 0));
            bsum = _mm256_add_ps(bsum, _mm256_mul_ps(fw1, _mm256_loadu_ps(xb + 8)));
            bsum = _mm256_add_ps(bsum, _mm256_mul_ps(fw2, _mm256_loadu_ps(xb + 16)));
            bsum = _mm256_add_ps(bsum, _mm256_mul_ps(fw3, _mm256_loadu_ps(xb + 24)));

            total += hsum_avx(bsum) * scale;
        }
        (void)cols;
        y[r] = total;
    }
    _mm256_zeroupper();
}

static void gemv_t158_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* lut = ctx->lut;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t ng = w->padded_cols / 5;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    /* 32-row x 16-group (16 KB LUT slice) L1d cache-blocked T158-TMAC lookup */
    float acc[32];
    for (int32_t rb = r0; rb < r1; rb += 32) {
        int32_t rn = (rb + 32 <= r1) ? 32 : (r1 - rb);
        for (int32_t i = 0; i < rn; i++) acc[i] = 0.0f;

        for (int32_t g0 = 0; g0 < ng; g0 += 16) {
            int32_t g_end = (g0 + 16 <= ng) ? (g0 + 16) : ng;
            int32_t i = 0;
            for (; i + 3 < rn; i += 4) {
                const uint8_t* q0 = w->qs + (size_t)(rb + i + 0) * ng;
                const uint8_t* q1 = q0 + ng;
                const uint8_t* q2 = q1 + ng;
                const uint8_t* q3 = q2 + ng;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                for (int32_t g = g0; g < g_end; g += 4) {
                    const float* l0 = lut + ((size_t)(g + 0) << 8);
                    const float* l1 = lut + ((size_t)(g + 1) << 8);
                    const float* l2 = lut + ((size_t)(g + 2) << 8);
                    const float* l3 = lut + ((size_t)(g + 3) << 8);
                    a0 += l0[q0[g + 0]] + l1[q0[g + 1]]; b0 += l2[q0[g + 2]] + l3[q0[g + 3]];
                    a1 += l0[q1[g + 0]] + l1[q1[g + 1]]; b1 += l2[q1[g + 2]] + l3[q1[g + 3]];
                    a2 += l0[q2[g + 0]] + l1[q2[g + 1]]; b2 += l2[q2[g + 2]] + l3[q2[g + 3]];
                    a3 += l0[q3[g + 0]] + l1[q3[g + 1]]; b3 += l2[q3[g + 2]] + l3[q3[g + 3]];
                }
                acc[i + 0] += a0 + b0;
                acc[i + 1] += a1 + b1;
                acc[i + 2] += a2 + b2;
                acc[i + 3] += a3 + b3;
            }
            for (; i < rn; i++) {
                const uint8_t* qrow = w->qs + (size_t)(rb + i) * ng;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int32_t g = g0; g + 3 < g_end; g += 4) {
                    const float* lb = lut + ((size_t)g << 8);
                    const uint8_t* q = qrow + g;
                    s0 += lb[(0 << 8) + q[0]];
                    s1 += lb[(1 << 8) + q[1]];
                    s2 += lb[(2 << 8) + q[2]];
                    s3 += lb[(3 << 8) + q[3]];
                }
                acc[i] += (s0 + s1) + (s2 + s3);
            }
        }
        for (int32_t i = 0; i < rn; i++) {
            y[rb + i] = acc[i] * _cvtsh_ss(w->scales[rb + i]);
        }
    }
}

static void gemv_fp16_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* x = ctx->x;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t cols = w->cols;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;
    for (int32_t r = r0; r < r1; r++) {
        const uint16_t* row = w->f16 + (size_t)r * cols;
        int32_t c = 0;
        float sum = 0.0f;
#ifdef __F16C__
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; c + 15 < cols; c += 16) {
            _mm_prefetch((const char*)(row + c + 64), _MM_HINT_T0);
            __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + c)));
            __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + c + 8)));
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(w0, _mm256_loadu_ps(x + c)));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(w1, _mm256_loadu_ps(x + c + 8)));
        }
        sum = hsum_avx(_mm256_add_ps(acc0, acc1));
#endif
        for (; c < cols; c++) sum += sil_fp16_to_fp32(row[c]) * x[c];
        y[r] = sum;
    }
    _mm256_zeroupper();
}

void cpu_gemv(SilCpuState* st, const SilMatrix* w, const float* x, float* y) {
    CpuGemvCtx ctx;
    ctx.w = w;
    ctx.x = x;
    ctx.lut = st->t158_lut;
    ctx.gate = NULL;
    ctx.y = y;
    if (w->quant_type == SIL_QUANT_FP32) {
        cpu_parallel_for(st, gemv_fp32_worker, &ctx);
    } else if (w->quant_type == SIL_QUANT_FP16) {
        cpu_parallel_for(st, gemv_fp16_worker, &ctx);
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        cpu_parallel_for(st, gemv_q4_0_worker, &ctx);
    } else if (w->quant_type == SIL_QUANT_T158) {
        cpu_build_t158_lut_parallel(st, x, w->cols);
        cpu_parallel_for(st, gemv_t158_worker, &ctx);
    }
}

/* Exact ReLU^2 Gate-Driven Sparse W3*gate+GLU workers (skips dead rows where gate[r] <= 0.0f) */
static void gemv_fp32_sparse_glu_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* x = ctx->x;
    const float* gate = ctx->gate;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t cols = w->cols;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    for (int32_t r = r0; r < r1; r++) {
        float g = gate[r];
        if (g <= 0.0f) { y[r] = 0.0f; continue; }
        const float* row = w->f32 + (size_t)r * cols;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int32_t c = 0;
        for (; c + 15 < cols; c += 16) {
            _mm_prefetch((const char*)(row + c + 64), _MM_HINT_T0);
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(row + c),     _mm256_loadu_ps(x + c)));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(row + c + 8), _mm256_loadu_ps(x + c + 8)));
        }
        float sum = hsum_avx(_mm256_add_ps(acc0, acc1));
        for (; c < cols; c++) sum += row[c] * x[c];
        y[r] = (g * g) * sum;
    }
    _mm256_zeroupper();
}

static void gemv_q4_0_sparse_glu_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* x = ctx->x;
    const float* gate = ctx->gate;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t pcols = w->padded_cols;
    int32_t nb = pcols / 32;
    int32_t row_qbytes = pcols / 2;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8  = _mm_set1_epi8(8);

    int32_t act[256];
    int32_t na = 0;
    for (int32_t rr = r0; rr <= r1; rr++) {
        if (rr < r1) {
            if (gate[rr] <= 0.0f) { y[rr] = 0.0f; continue; }
            act[na++] = rr;
            if (na < 256) continue;
        }
        int32_t i = 0;
        for (; i + 1 < na; i += 2) {
            int32_t ra = act[i], rb = act[i + 1];
            const uint8_t* qrow0 = w->qs + (size_t)ra * row_qbytes;
            const uint8_t* qrow1 = w->qs + (size_t)rb * row_qbytes;
            const uint16_t* srow0 = w->scales + (size_t)ra * nb;
            const uint16_t* srow1 = w->scales + (size_t)rb * nb;
            float tot0 = 0.0f, tot1 = 0.0f;
            for (int32_t b = 0; b < nb; b++) {
                const float* xb = x + b * 32;
                __m256 xv0 = _mm256_loadu_ps(xb + 0);
                __m256 xv1 = _mm256_loadu_ps(xb + 8);
                __m256 xv2 = _mm256_loadu_ps(xb + 16);
                __m256 xv3 = _mm256_loadu_ps(xb + 24);

                __m128i raw0 = _mm_loadu_si128((const __m128i*)(qrow0 + b * 16));
                __m128i lo0 = _mm_sub_epi8(_mm_and_si128(raw0, mask0f), bias8);
                __m128i hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f), bias8);
                __m128i a0_15 = _mm_unpacklo_epi8(lo0, hi0);
                __m128i a16_31 = _mm_unpackhi_epi8(lo0, hi0);

                __m128i raw1 = _mm_loadu_si128((const __m128i*)(qrow1 + b * 16));
                __m128i lo1 = _mm_sub_epi8(_mm_and_si128(raw1, mask0f), bias8);
                __m128i hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f), bias8);
                __m128i b0_15 = _mm_unpacklo_epi8(lo1, hi1);
                __m128i b16_31 = _mm_unpackhi_epi8(lo1, hi1);

                #define Q4_DOT_SPARSE(w015, w1631, out_sum) do { \
                    __m256 fw0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w015))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 4))), 1); \
                    __m256 fw1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 12))), 1); \
                    __m256 fw2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w1631))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 4))), 1); \
                    __m256 fw3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 12))), 1); \
                    __m256 bs = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(fw0, xv0), _mm256_mul_ps(fw1, xv1)), \
                                              _mm256_add_ps(_mm256_mul_ps(fw2, xv2), _mm256_mul_ps(fw3, xv3))); \
                    out_sum += hsum_avx(bs); \
                } while(0)

                float d0 = 0.0f, d1 = 0.0f;
                Q4_DOT_SPARSE(a0_15, a16_31, d0);
                Q4_DOT_SPARSE(b0_15, b16_31, d1);
                #undef Q4_DOT_SPARSE
                tot0 += d0 * _cvtsh_ss(srow0[b]);
                tot1 += d1 * _cvtsh_ss(srow1[b]);
            }
            float ga = gate[ra], gb = gate[rb];
            y[ra] = (ga * ga) * tot0;
            y[rb] = (gb * gb) * tot1;
        }
        for (; i < na; i++) {
            int32_t ra = act[i];
            const uint8_t* qrow = w->qs + (size_t)ra * row_qbytes;
            const uint16_t* srow = w->scales + (size_t)ra * nb;
            float total = 0.0f;
            for (int32_t b = 0; b < nb; b++) {
                const float* xb = x + b * 32;
                __m128i raw = _mm_loadu_si128((const __m128i*)(qrow + b * 16));
                __m128i lo_b = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
                __m128i hi_b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);
                __m128i w0_15  = _mm_unpacklo_epi8(lo_b, hi_b);
                __m128i w16_31 = _mm_unpackhi_epi8(lo_b, hi_b);
                __m256 fw0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w0_15))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 4))), 1);
                __m256 fw1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 12))), 1);
                __m256 fw2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w16_31))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 4))), 1);
                __m256 fw3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 12))), 1);
                __m256 bsum = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(fw0, _mm256_loadu_ps(xb + 0)), _mm256_mul_ps(fw1, _mm256_loadu_ps(xb + 8))),
                                            _mm256_add_ps(_mm256_mul_ps(fw2, _mm256_loadu_ps(xb + 16)), _mm256_mul_ps(fw3, _mm256_loadu_ps(xb + 24))));
                total += hsum_avx(bsum) * _cvtsh_ss(srow[b]);
            }
            float ga = gate[ra];
            y[ra] = (ga * ga) * total;
        }
        na = 0;
    }
    _mm256_zeroupper();
}

static void gemv_t158_sparse_glu_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* lut = ctx->lut;
    const float* gate = ctx->gate;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t ng = w->padded_cols / 5;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    int32_t act[32];
    float acc[32];
    int32_t na = 0;
    for (int32_t rr = r0; rr <= r1; rr++) {
        if (rr < r1) {
            if (gate[rr] <= 0.0f) { y[rr] = 0.0f; continue; }
            act[na++] = rr;
            if (na < 32) continue;
        }
        if (na == 0) continue;
        for (int32_t i = 0; i < na; i++) acc[i] = 0.0f;

        for (int32_t g0 = 0; g0 < ng; g0 += 16) {
            int32_t g_end = (g0 + 16 <= ng) ? (g0 + 16) : ng;
            int32_t i = 0;
            for (; i + 3 < na; i += 4) {
                const uint8_t* q0 = w->qs + (size_t)act[i + 0] * ng;
                const uint8_t* q1 = w->qs + (size_t)act[i + 1] * ng;
                const uint8_t* q2 = w->qs + (size_t)act[i + 2] * ng;
                const uint8_t* q3 = w->qs + (size_t)act[i + 3] * ng;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                for (int32_t g = g0; g < g_end; g += 4) {
                    const float* l0 = lut + ((size_t)(g + 0) << 8);
                    const float* l1 = lut + ((size_t)(g + 1) << 8);
                    const float* l2 = lut + ((size_t)(g + 2) << 8);
                    const float* l3 = lut + ((size_t)(g + 3) << 8);
                    a0 += l0[q0[g + 0]] + l1[q0[g + 1]]; b0 += l2[q0[g + 2]] + l3[q0[g + 3]];
                    a1 += l0[q1[g + 0]] + l1[q1[g + 1]]; b1 += l2[q1[g + 2]] + l3[q1[g + 3]];
                    a2 += l0[q2[g + 0]] + l1[q2[g + 1]]; b2 += l2[q2[g + 2]] + l3[q2[g + 3]];
                    a3 += l0[q3[g + 0]] + l1[q3[g + 1]]; b3 += l2[q3[g + 2]] + l3[q3[g + 3]];
                }
                acc[i + 0] += a0 + b0;
                acc[i + 1] += a1 + b1;
                acc[i + 2] += a2 + b2;
                acc[i + 3] += a3 + b3;
            }
            for (; i < na; i++) {
                const uint8_t* qrow = w->qs + (size_t)act[i] * ng;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int32_t g = g0; g + 3 < g_end; g += 4) {
                    const float* lb = lut + ((size_t)g << 8);
                    const uint8_t* q = qrow + g;
                    s0 += lb[(0 << 8) + q[0]];
                    s1 += lb[(1 << 8) + q[1]];
                    s2 += lb[(2 << 8) + q[2]];
                    s3 += lb[(3 << 8) + q[3]];
                }
                acc[i] += (s0 + s1) + (s2 + s3);
            }
        }
        for (int32_t i = 0; i < na; i++) {
            int32_t ra = act[i];
            float ga = gate[ra];
            y[ra] = (ga * ga) * (acc[i] * _cvtsh_ss(w->scales[ra]));
        }
        na = 0;
    }
}

typedef struct {
    const int8_t*   w2t;
    const uint16_t* scales;
    const int32_t*  nz_idx;
    const float*    nz_val;
    float*          x_out;
    int32_t         d_model;
    int32_t         stride;
    int32_t         na;
} CpuW2SparseCtx;

static void gemv_w2_sparse_col_t158_worker(void* vctx, int tid, int nthreads) {
    CpuW2SparseCtx* ctx = (CpuW2SparseCtx*)vctx;
    int32_t d = ctx->d_model;
    int32_t nvec = (d + 7) >> 3;
    int32_t v0 = (nvec * tid) / nthreads;
    int32_t v1 = (nvec * (tid + 1)) / nthreads;
    int32_t r0 = v0 << 3;
    int32_t r1 = v1 << 3;
    if (r1 > d) r1 = d;
    if (r0 >= r1) return;

    const int8_t* w2t = ctx->w2t;
    const uint16_t* scales = ctx->scales;
    const int32_t* nz_idx = ctx->nz_idx;
    const float* nz_val = ctx->nz_val;
    float* x_out = ctx->x_out;
    int32_t stride = ctx->stride;
    int32_t na = ctx->na;

    #define SPW2_ACC(v128, va, vb) do { \
        __m256 _f0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(v128))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v128, 4))), 1); \
        __m256 _f1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v128, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v128, 12))), 1); \
        va = _mm256_add_ps(va, _mm256_mul_ps(_f0, vh)); \
        vb = _mm256_add_ps(vb, _mm256_mul_ps(_f1, vh)); \
    } while (0)

    int32_t rb = r0;
    for (; rb + 63 < r1; rb += 64) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
        for (int32_t k = 0; k < na; k++) {
            const int8_t* col = w2t + (size_t)nz_idx[k] * stride + rb;
            __m256 vh = _mm256_set1_ps(nz_val[k]);
            __m128i m0 = _mm_loadu_si128((const __m128i*)(col + 0));
            __m128i m1 = _mm_loadu_si128((const __m128i*)(col + 16));
            __m128i m2 = _mm_loadu_si128((const __m128i*)(col + 32));
            __m128i m3 = _mm_loadu_si128((const __m128i*)(col + 48));
            SPW2_ACC(m0, a0, a1);
            SPW2_ACC(m1, a2, a3);
            SPW2_ACC(m2, a4, a5);
            SPW2_ACC(m3, a6, a7);
        }
        float tmp[64];
        _mm256_storeu_ps(tmp + 0,  a0); _mm256_storeu_ps(tmp + 8,  a1);
        _mm256_storeu_ps(tmp + 16, a2); _mm256_storeu_ps(tmp + 24, a3);
        _mm256_storeu_ps(tmp + 32, a4); _mm256_storeu_ps(tmp + 40, a5);
        _mm256_storeu_ps(tmp + 48, a6); _mm256_storeu_ps(tmp + 56, a7);
        for (int32_t i = 0; i < 64; i++) {
            x_out[rb + i] += tmp[i] * _cvtsh_ss(scales[rb + i]);
        }
    }
    #undef SPW2_ACC

    for (; rb + 7 < r1; rb += 8) {
        __m256 a0 = _mm256_setzero_ps();
        for (int32_t k = 0; k < na; k++) {
            const int8_t* col = w2t + (size_t)nz_idx[k] * stride + rb;
            __m128i m0 = _mm_loadl_epi64((const __m128i*)col);
            __m256 f0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(m0))),
                                             _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(m0, 4))), 1);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(f0, _mm256_set1_ps(nz_val[k])));
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, a0);
        for (int32_t i = 0; i < 8; i++) {
            x_out[rb + i] += tmp[i] * _cvtsh_ss(scales[rb + i]);
        }
    }
    for (; rb < r1; rb++) {
        float acc = 0.0f;
        for (int32_t k = 0; k < na; k++) {
            acc += (float)w2t[(size_t)nz_idx[k] * stride + rb] * nz_val[k];
        }
        x_out[rb] += acc * _cvtsh_ss(scales[rb]);
    }
    _mm256_zeroupper();
}

/* =========================================================================
 * Wave 9: SSSE3 pshufb In-Register 16-Way INT8 LUT Path (--fast-int8)
 * ========================================================================= */

static inline uint8_t quant_u8_bias63(float v) {
    int iv = (int)(v + 63.5f);
    if (iv < 0) iv = 0;
    else if (iv > 126) iv = 126;
    return (uint8_t)iv;
}

static void build_t158_int8_lut(const float* x, int32_t cols, uint8_t* lut_u8, float* act_scales) {
    int32_t pcols = ((cols + 79) / 80) * 80;
    int32_t n_blocks = pcols / 80;
    for (int32_t blk = 0; blk < n_blocks; blk++) {
        float max_pair = 0.0f;
        int32_t bstart = blk * 80;
        for (int32_t p = 0; p < 40; p++) {
            int32_t c0 = bstart + 2 * p;
            float x0 = (c0 + 0 < cols) ? fabsf(x[c0 + 0]) : 0.0f;
            float x1 = (c0 + 1 < cols) ? fabsf(x[c0 + 1]) : 0.0f;
            float s = x0 + x1;
            if (s > max_pair) max_pair = s;
        }
        uint8_t* blk_dst = lut_u8 + (size_t)blk * 640u;
        if (max_pair < 1e-12f) {
            act_scales[blk] = 0.0f;
            memset(blk_dst, 63, 640u);
            continue;
        }
        float inv_s = 63.0f / max_pair;
        act_scales[blk] = max_pair / 63.0f;
        for (int32_t p = 0; p < 40; p++) {
            int32_t c0 = bstart + 2 * p;
            float qa = ((c0 + 0 < cols) ? x[c0 + 0] : 0.0f) * inv_s;
            float qb = ((c0 + 1 < cols) ? x[c0 + 1] : 0.0f) * inv_s;
            uint8_t* d = blk_dst + (size_t)p * 16u;
            d[0] = quant_u8_bias63(-qa - qb);
            d[1] = quant_u8_bias63(-qb);
            d[2] = quant_u8_bias63( qa - qb);
            d[3] = quant_u8_bias63(-qa);
            d[4] = 63;
            d[5] = quant_u8_bias63( qa);
            d[6] = quant_u8_bias63(-qa + qb);
            d[7] = quant_u8_bias63( qb);
            d[8] = quant_u8_bias63( qa + qb);
            d[9] = 0; d[10] = 0; d[11] = 0; d[12] = 0; d[13] = 0; d[14] = 0; d[15] = 0;
        }
    }
}

typedef struct {
    const SilT158Int8Mat* pm;
    const uint16_t*       scales;
    const uint8_t*        lut_u8;
    const float*          act_scales;
    const float*          gate;
    float*                y;
} CpuInt8GemvCtx;

static inline void eval_t158_int8_4blocks(
    const SilT158Int8Mat* pm, const uint8_t* lut_u8, const float* act_scales,
    int32_t rb_a, int32_t rb_b, int32_t rb_c, int32_t rb_d,
    __m128 out_a[4], __m128 out_b[4], __m128 out_c[4], __m128 out_d[4])
{
    const __m128i mask0f   = _mm_set1_epi8(0x0F);
    const __m128i ones     = _mm_set1_epi8(1);
    const __m128i bias2520 = _mm_set1_epi16(2520);

    float fa[16] = {0};
    float fb[16] = {0};
    float fc[16] = {0};
    float fd[16] = {0};

    int32_t n_blocks = pm->n_blocks;
    int32_t n_quads  = pm->n_quads;
    const uint8_t* base_a = pm->qs + (size_t)rb_a * n_quads * 16u;
    const uint8_t* base_b = pm->qs + (size_t)rb_b * n_quads * 16u;
    const uint8_t* base_c = pm->qs + (size_t)rb_c * n_quads * 16u;
    const uint8_t* base_d = pm->qs + (size_t)rb_d * n_quads * 16u;

    for (int32_t blk = 0; blk < n_blocks; blk++) {
        float sc = act_scales[blk];
        if (sc == 0.0f) continue;
        const uint8_t* lp  = lut_u8 + (size_t)blk * 640u;
        const uint8_t* wp0 = base_a + (size_t)blk * 20u * 16u;
        const uint8_t* wp1 = base_b + (size_t)blk * 20u * 16u;
        const uint8_t* wp2 = base_c + (size_t)blk * 20u * 16u;
        const uint8_t* wp3 = base_d + (size_t)blk * 20u * 16u;

        __m128i a0_lo = _mm_setzero_si128(), a0_hi = _mm_setzero_si128();
        __m128i a1_lo = _mm_setzero_si128(), a1_hi = _mm_setzero_si128();
        __m128i a2_lo = _mm_setzero_si128(), a2_hi = _mm_setzero_si128();
        __m128i a3_lo = _mm_setzero_si128(), a3_hi = _mm_setzero_si128();

        for (int32_t q = 0; q < 20; q += 2) {
            SIL_JAGUAR_PREFETCH_4(wp0, wp1, wp2, wp3, q);
            __m128i lut0 = _mm_load_si128((const __m128i*)(lp + (q + 0) * 32));
            __m128i lut1 = _mm_load_si128((const __m128i*)(lp + (q + 0) * 32 + 16));
            __m128i lut2 = _mm_load_si128((const __m128i*)(lp + (q + 1) * 32));
            __m128i lut3 = _mm_load_si128((const __m128i*)(lp + (q + 1) * 32 + 16));

            #define STEP_2Q_B63(wp, alo, ahi) do { \
                __m128i w0 = _mm_load_si128((const __m128i*)((wp) + (q + 0) * 16)); \
                __m128i s0 = _mm_add_epi8(_mm_shuffle_epi8(lut0, _mm_and_si128(w0, mask0f)), \
                                          _mm_shuffle_epi8(lut1, _mm_and_si128(_mm_srli_epi16(w0, 4), mask0f))); \
                __m128i w1 = _mm_load_si128((const __m128i*)((wp) + (q + 1) * 16)); \
                __m128i s1 = _mm_add_epi8(_mm_shuffle_epi8(lut2, _mm_and_si128(w1, mask0f)), \
                                          _mm_shuffle_epi8(lut3, _mm_and_si128(_mm_srli_epi16(w1, 4), mask0f))); \
                (alo) = _mm_add_epi16((alo), _mm_maddubs_epi16(_mm_unpacklo_epi8(s0, s1), ones)); \
                (ahi) = _mm_add_epi16((ahi), _mm_maddubs_epi16(_mm_unpackhi_epi8(s0, s1), ones)); \
            } while (0)
            STEP_2Q_B63(wp0, a0_lo, a0_hi);
            STEP_2Q_B63(wp1, a1_lo, a1_hi);
            STEP_2Q_B63(wp2, a2_lo, a2_hi);
            STEP_2Q_B63(wp3, a3_lo, a3_hi);
            #undef STEP_2Q_B63
        }

        __m128 vsc = _mm_set1_ps(sc);
        #define ACC4_OUT(alo, ahi, dst_arr) do { \
            __m128i _l = _mm_sub_epi16((alo), bias2520); \
            __m128i _h = _mm_sub_epi16((ahi), bias2520); \
            _mm_storeu_ps((dst_arr) + 0,  _mm_add_ps(_mm_loadu_ps((dst_arr) + 0),  _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_l)), vsc))); \
            _mm_storeu_ps((dst_arr) + 4,  _mm_add_ps(_mm_loadu_ps((dst_arr) + 4),  _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(_l, 8))), vsc))); \
            _mm_storeu_ps((dst_arr) + 8,  _mm_add_ps(_mm_loadu_ps((dst_arr) + 8),  _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_h)), vsc))); \
            _mm_storeu_ps((dst_arr) + 12, _mm_add_ps(_mm_loadu_ps((dst_arr) + 12), _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(_h, 8))), vsc))); \
        } while (0)
        ACC4_OUT(a0_lo, a0_hi, fa);
        ACC4_OUT(a1_lo, a1_hi, fb);
        ACC4_OUT(a2_lo, a2_hi, fc);
        ACC4_OUT(a3_lo, a3_hi, fd);
        #undef ACC4_OUT
    }

    for (int i = 0; i < 4; i++) {
        out_a[i] = _mm_loadu_ps(fa + i * 4);
        out_b[i] = _mm_loadu_ps(fb + i * 4);
        out_c[i] = _mm_loadu_ps(fc + i * 4);
        out_d[i] = _mm_loadu_ps(fd + i * 4);
    }
}

static inline void eval_t158_int8_2blocks(
    const SilT158Int8Mat* pm, const uint8_t* lut_u8, const float* act_scales,
    int32_t rb_a, int32_t rb_b, __m128 out_a[4], __m128 out_b[4])
{
    const __m128i mask0f   = _mm_set1_epi8(0x0F);
    const __m128i ones     = _mm_set1_epi8(1);
    const __m128i bias2520 = _mm_set1_epi16(2520);

    __m128 f0_0 = _mm_setzero_ps(), f0_1 = _mm_setzero_ps(), f0_2 = _mm_setzero_ps(), f0_3 = _mm_setzero_ps();
    __m128 f1_0 = _mm_setzero_ps(), f1_1 = _mm_setzero_ps(), f1_2 = _mm_setzero_ps(), f1_3 = _mm_setzero_ps();

    int32_t n_blocks = pm->n_blocks;
    int32_t n_quads  = pm->n_quads;
    const uint8_t* base_a = pm->qs + (size_t)rb_a * n_quads * 16u;
    const uint8_t* base_b = pm->qs + (size_t)rb_b * n_quads * 16u;

    for (int32_t blk = 0; blk < n_blocks; blk++) {
        float sc = act_scales[blk];
        if (sc == 0.0f) continue;
        const uint8_t* lp  = lut_u8 + (size_t)blk * 640u;
        const uint8_t* wp0 = base_a + (size_t)blk * 20u * 16u;
        const uint8_t* wp1 = base_b + (size_t)blk * 20u * 16u;

        __m128i a0_lo = _mm_setzero_si128(), a0_hi = _mm_setzero_si128();
        __m128i a1_lo = _mm_setzero_si128(), a1_hi = _mm_setzero_si128();

        for (int32_t q = 0; q < 20; q += 2) {
            SIL_JAGUAR_PREFETCH_2(wp0, wp1, q);
            __m128i lut0 = _mm_load_si128((const __m128i*)(lp + (q + 0) * 32));
            __m128i lut1 = _mm_load_si128((const __m128i*)(lp + (q + 0) * 32 + 16));
            __m128i lut2 = _mm_load_si128((const __m128i*)(lp + (q + 1) * 32));
            __m128i lut3 = _mm_load_si128((const __m128i*)(lp + (q + 1) * 32 + 16));

            __m128i w0 = _mm_load_si128((const __m128i*)(wp0 + (q + 0) * 16));
            __m128i s0 = _mm_add_epi8(_mm_shuffle_epi8(lut0, _mm_and_si128(w0, mask0f)),
                                      _mm_shuffle_epi8(lut1, _mm_and_si128(_mm_srli_epi16(w0, 4), mask0f)));
            __m128i w1 = _mm_load_si128((const __m128i*)(wp0 + (q + 1) * 16));
            __m128i s1 = _mm_add_epi8(_mm_shuffle_epi8(lut2, _mm_and_si128(w1, mask0f)),
                                      _mm_shuffle_epi8(lut3, _mm_and_si128(_mm_srli_epi16(w1, 4), mask0f)));
            a0_lo = _mm_add_epi16(a0_lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(s0, s1), ones));
            a0_hi = _mm_add_epi16(a0_hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(s0, s1), ones));

            __m128i u0 = _mm_load_si128((const __m128i*)(wp1 + (q + 0) * 16));
            __m128i r0 = _mm_add_epi8(_mm_shuffle_epi8(lut0, _mm_and_si128(u0, mask0f)),
                                      _mm_shuffle_epi8(lut1, _mm_and_si128(_mm_srli_epi16(u0, 4), mask0f)));
            __m128i u1 = _mm_load_si128((const __m128i*)(wp1 + (q + 1) * 16));
            __m128i r1 = _mm_add_epi8(_mm_shuffle_epi8(lut2, _mm_and_si128(u1, mask0f)),
                                      _mm_shuffle_epi8(lut3, _mm_and_si128(_mm_srli_epi16(u1, 4), mask0f)));
            a1_lo = _mm_add_epi16(a1_lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), ones));
            a1_hi = _mm_add_epi16(a1_hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r0, r1), ones));
        }

        a0_lo = _mm_sub_epi16(a0_lo, bias2520);
        a0_hi = _mm_sub_epi16(a0_hi, bias2520);
        a1_lo = _mm_sub_epi16(a1_lo, bias2520);
        a1_hi = _mm_sub_epi16(a1_hi, bias2520);

        __m128 vsc = _mm_set1_ps(sc);
        f0_0 = _mm_add_ps(f0_0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(a0_lo)), vsc));
        f0_1 = _mm_add_ps(f0_1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(a0_lo, 8))), vsc));
        f0_2 = _mm_add_ps(f0_2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(a0_hi)), vsc));
        f0_3 = _mm_add_ps(f0_3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(a0_hi, 8))), vsc));

        f1_0 = _mm_add_ps(f1_0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(a1_lo)), vsc));
        f1_1 = _mm_add_ps(f1_1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(a1_lo, 8))), vsc));
        f1_2 = _mm_add_ps(f1_2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(a1_hi)), vsc));
        f1_3 = _mm_add_ps(f1_3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(a1_hi, 8))), vsc));
    }

    out_a[0] = f0_0; out_a[1] = f0_1; out_a[2] = f0_2; out_a[3] = f0_3;
    out_b[0] = f1_0; out_b[1] = f1_1; out_b[2] = f1_2; out_b[3] = f1_3;
}

static inline void eval_t158_int8_1block(
    const SilT158Int8Mat* pm, const uint8_t* lut_u8, const float* act_scales,
    int32_t rb, __m128 out[4])
{
    const __m128i mask0f   = _mm_set1_epi8(0x0F);
    const __m128i ones     = _mm_set1_epi8(1);
    const __m128i bias2520 = _mm_set1_epi16(2520);

    __m128 f0 = _mm_setzero_ps(), f1 = _mm_setzero_ps(), f2 = _mm_setzero_ps(), f3 = _mm_setzero_ps();
    int32_t n_blocks = pm->n_blocks;
    int32_t n_quads  = pm->n_quads;
    const uint8_t* base = pm->qs + (size_t)rb * n_quads * 16u;

    for (int32_t blk = 0; blk < n_blocks; blk++) {
        float sc = act_scales[blk];
        if (sc == 0.0f) continue;
        const uint8_t* lp = lut_u8 + (size_t)blk * 640u;
        const uint8_t* wp = base + (size_t)blk * 20u * 16u;

        __m128i a_lo = _mm_setzero_si128(), a_hi = _mm_setzero_si128();
        for (int32_t q = 0; q < 20; q += 2) {
            __m128i lut0 = _mm_load_si128((const __m128i*)(lp + (q + 0) * 32));
            __m128i lut1 = _mm_load_si128((const __m128i*)(lp + (q + 0) * 32 + 16));
            __m128i lut2 = _mm_load_si128((const __m128i*)(lp + (q + 1) * 32));
            __m128i lut3 = _mm_load_si128((const __m128i*)(lp + (q + 1) * 32 + 16));
            __m128i w0 = _mm_load_si128((const __m128i*)(wp + (q + 0) * 16));
            __m128i s0 = _mm_add_epi8(_mm_shuffle_epi8(lut0, _mm_and_si128(w0, mask0f)),
                                      _mm_shuffle_epi8(lut1, _mm_and_si128(_mm_srli_epi16(w0, 4), mask0f)));
            __m128i w1 = _mm_load_si128((const __m128i*)(wp + (q + 1) * 16));
            __m128i s1 = _mm_add_epi8(_mm_shuffle_epi8(lut2, _mm_and_si128(w1, mask0f)),
                                      _mm_shuffle_epi8(lut3, _mm_and_si128(_mm_srli_epi16(w1, 4), mask0f)));
            a_lo = _mm_add_epi16(a_lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(s0, s1), ones));
            a_hi = _mm_add_epi16(a_hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(s0, s1), ones));
        }

        a_lo = _mm_sub_epi16(a_lo, bias2520);
        a_hi = _mm_sub_epi16(a_hi, bias2520);

        __m128 vsc = _mm_set1_ps(sc);
        f0 = _mm_add_ps(f0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(a_lo)), vsc));
        f1 = _mm_add_ps(f1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(a_lo, 8))), vsc));
        f2 = _mm_add_ps(f2, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(a_hi)), vsc));
        f3 = _mm_add_ps(f3, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(a_hi, 8))), vsc));
    }

    out[0] = f0; out[1] = f1; out[2] = f2; out[3] = f3;
}

static inline void store_t158_int8_block(
    const __m128 o[4], const uint16_t* scales, int32_t rbase, int32_t rows, const float* gate, float* y)
{
    if (!gate && rbase + 16 <= rows) {
        _mm_storeu_ps(y + rbase + 0,  _mm_mul_ps(o[0], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(scales + rbase + 0)))));
        _mm_storeu_ps(y + rbase + 4,  _mm_mul_ps(o[1], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(scales + rbase + 4)))));
        _mm_storeu_ps(y + rbase + 8,  _mm_mul_ps(o[2], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(scales + rbase + 8)))));
        _mm_storeu_ps(y + rbase + 12, _mm_mul_ps(o[3], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(scales + rbase + 12)))));
        return;
    }
    float tmp[16];
    _mm_storeu_ps(tmp + 0,  o[0]);
    _mm_storeu_ps(tmp + 4,  o[1]);
    _mm_storeu_ps(tmp + 8,  o[2]);
    _mm_storeu_ps(tmp + 12, o[3]);
    int32_t rn = (rbase + 16 <= rows) ? 16 : (rows - rbase);
    for (int32_t i = 0; i < rn; i++) {
        int32_t r = rbase + i;
        float val = tmp[i] * _cvtsh_ss(scales[r]);
        if (gate) {
            float g = gate[r];
            y[r] = (g > 0.0f) ? (g * g) * val : 0.0f;
        } else {
            y[r] = val;
        }
    }
}

static void gemv_t158_int8_worker(void* vctx, int tid, int nthreads) {
    CpuInt8GemvCtx* ctx = (CpuInt8GemvCtx*)vctx;
    const SilT158Int8Mat* pm = ctx->pm;
    int32_t rb0 = (pm->n_rb * tid) / nthreads;
    int32_t rb1 = (pm->n_rb * (tid + 1)) / nthreads;

    int32_t rb = rb0;
    if (pm->n_blocks >= 9) {
        for (; rb + 3 < rb1; rb += 4) {
            __m128 oa[4], ob[4], oc[4], od[4];
            eval_t158_int8_4blocks(pm, ctx->lut_u8, ctx->act_scales, rb, rb + 1, rb + 2, rb + 3, oa, ob, oc, od);
            store_t158_int8_block(oa, ctx->scales, (rb + 0) * 16, pm->rows, NULL, ctx->y);
            store_t158_int8_block(ob, ctx->scales, (rb + 1) * 16, pm->rows, NULL, ctx->y);
            store_t158_int8_block(oc, ctx->scales, (rb + 2) * 16, pm->rows, NULL, ctx->y);
            store_t158_int8_block(od, ctx->scales, (rb + 3) * 16, pm->rows, NULL, ctx->y);
        }
    }
    for (; rb + 1 < rb1; rb += 2) {
        __m128 oa[4], ob[4];
        eval_t158_int8_2blocks(pm, ctx->lut_u8, ctx->act_scales, rb, rb + 1, oa, ob);
        store_t158_int8_block(oa, ctx->scales, rb * 16, pm->rows, NULL, ctx->y);
        store_t158_int8_block(ob, ctx->scales, (rb + 1) * 16, pm->rows, NULL, ctx->y);
    }
    if (rb < rb1) {
        __m128 oa[4];
        eval_t158_int8_1block(pm, ctx->lut_u8, ctx->act_scales, rb, oa);
        store_t158_int8_block(oa, ctx->scales, rb * 16, pm->rows, NULL, ctx->y);
    }
}

static void gemv_t158_int8_sparse_glu_worker(void* vctx, int tid, int nthreads) {
    CpuInt8GemvCtx* ctx = (CpuInt8GemvCtx*)vctx;
    const SilT158Int8Mat* pm = ctx->pm;
    const float* gate = ctx->gate;
    float* y = ctx->y;
    int32_t rows = pm->rows;
    int32_t rb0 = (pm->n_rb * tid) / nthreads;
    int32_t rb1 = (pm->n_rb * (tid + 1)) / nthreads;

    int32_t act_rb[32];
    int32_t na = 0;
    for (int32_t rb = rb0; rb <= rb1; rb++) {
        if (rb < rb1) {
            int32_t rbase = rb * 16;
            int32_t rend = (rbase + 16 <= rows) ? (rbase + 16) : rows;
            int any_act = 0;
            for (int32_t r = rbase; r < rend; r++) {
                if (gate[r] > 0.0f) { any_act = 1; break; }
            }
            if (!any_act) {
                for (int32_t r = rbase; r < rend; r++) y[r] = 0.0f;
                continue;
            }
            act_rb[na++] = rb;
            if (na < 32) continue;
        }
        int32_t i = 0;
        if (pm->n_blocks >= 9) {
            for (; i + 3 < na; i += 4) {
                __m128 oa[4], ob[4], oc[4], od[4];
                eval_t158_int8_4blocks(pm, ctx->lut_u8, ctx->act_scales,
                                       act_rb[i], act_rb[i + 1], act_rb[i + 2], act_rb[i + 3], oa, ob, oc, od);
                store_t158_int8_block(oa, ctx->scales, act_rb[i + 0] * 16, rows, gate, y);
                store_t158_int8_block(ob, ctx->scales, act_rb[i + 1] * 16, rows, gate, y);
                store_t158_int8_block(oc, ctx->scales, act_rb[i + 2] * 16, rows, gate, y);
                store_t158_int8_block(od, ctx->scales, act_rb[i + 3] * 16, rows, gate, y);
            }
        }
        for (; i + 1 < na; i += 2) {
            __m128 oa[4], ob[4];
            eval_t158_int8_2blocks(pm, ctx->lut_u8, ctx->act_scales, act_rb[i], act_rb[i + 1], oa, ob);
            store_t158_int8_block(oa, ctx->scales, act_rb[i] * 16, rows, gate, y);
            store_t158_int8_block(ob, ctx->scales, act_rb[i + 1] * 16, rows, gate, y);
        }
        if (i < na) {
            __m128 oa[4];
            eval_t158_int8_1block(pm, ctx->lut_u8, ctx->act_scales, act_rb[i], oa);
            store_t158_int8_block(oa, ctx->scales, act_rb[i] * 16, rows, gate, y);
        }
        na = 0;
    }
}

typedef struct {
    const SilT158Int8Mat* pm;
    const uint16_t*       scales;
    const uint8_t*        lut_u8[4];
    const float*          act_scales[4];
    const float*          gate[4];
    float*                y[4];
} CpuInt8Batch4Ctx;

static inline void eval_t158_int8_1block_k4(
    const SilT158Int8Mat* pm, const uint8_t* const lut_u8[4], const float* const act_scales[4],
    int32_t rb, __m128 out[4][4])
{
    const __m128i mask0f   = _mm_set1_epi8(0x0F);
    const __m128i ones     = _mm_set1_epi8(1);
    const __m128i bias2520 = _mm_set1_epi16(2520);

    float fa[4][16];
    memset(fa, 0, sizeof(fa));

    int32_t n_blocks = pm->n_blocks;
    int32_t n_quads  = pm->n_quads;
    const uint8_t* base = pm->qs + (size_t)rb * n_quads * 16u;

    for (int32_t blk = 0; blk < n_blocks; blk++) {
        float sc0 = act_scales[0][blk], sc1 = act_scales[1][blk];
        float sc2 = act_scales[2][blk], sc3 = act_scales[3][blk];
        if (sc0 == 0.0f && sc1 == 0.0f && sc2 == 0.0f && sc3 == 0.0f) continue;

        const uint8_t* lp0 = lut_u8[0] + (size_t)blk * 640u;
        const uint8_t* lp1 = lut_u8[1] + (size_t)blk * 640u;
        const uint8_t* lp2 = lut_u8[2] + (size_t)blk * 640u;
        const uint8_t* lp3 = lut_u8[3] + (size_t)blk * 640u;
        const uint8_t* wp  = base + (size_t)blk * 20u * 16u;

        __m128i a0_lo = _mm_setzero_si128(), a0_hi = _mm_setzero_si128();
        __m128i a1_lo = _mm_setzero_si128(), a1_hi = _mm_setzero_si128();
        __m128i a2_lo = _mm_setzero_si128(), a2_hi = _mm_setzero_si128();
        __m128i a3_lo = _mm_setzero_si128(), a3_hi = _mm_setzero_si128();

        for (int32_t q = 0; q < 20; q += 2) {
            __m128i w0   = _mm_load_si128((const __m128i*)(wp + (q + 0) * 16));
            __m128i w0_l = _mm_and_si128(w0, mask0f);
            __m128i w0_h = _mm_and_si128(_mm_srli_epi16(w0, 4), mask0f);
            __m128i w1   = _mm_load_si128((const __m128i*)(wp + (q + 1) * 16));
            __m128i w1_l = _mm_and_si128(w1, mask0f);
            __m128i w1_h = _mm_and_si128(_mm_srli_epi16(w1, 4), mask0f);

            int32_t qoff = q * 32;
            #define K4_ACC(lp, alo, ahi) do { \
                __m128i l0 = _mm_load_si128((const __m128i*)((lp) + qoff + 0)); \
                __m128i l1 = _mm_load_si128((const __m128i*)((lp) + qoff + 16)); \
                __m128i l2 = _mm_load_si128((const __m128i*)((lp) + qoff + 32)); \
                __m128i l3 = _mm_load_si128((const __m128i*)((lp) + qoff + 48)); \
                __m128i s0 = _mm_add_epi8(_mm_shuffle_epi8(l0, w0_l), _mm_shuffle_epi8(l1, w0_h)); \
                __m128i s1 = _mm_add_epi8(_mm_shuffle_epi8(l2, w1_l), _mm_shuffle_epi8(l3, w1_h)); \
                (alo) = _mm_add_epi16((alo), _mm_maddubs_epi16(_mm_unpacklo_epi8(s0, s1), ones)); \
                (ahi) = _mm_add_epi16((ahi), _mm_maddubs_epi16(_mm_unpackhi_epi8(s0, s1), ones)); \
            } while (0)
            K4_ACC(lp0, a0_lo, a0_hi);
            K4_ACC(lp1, a1_lo, a1_hi);
            K4_ACC(lp2, a2_lo, a2_hi);
            K4_ACC(lp3, a3_lo, a3_hi);
            #undef K4_ACC
        }

        #define K4_FLUSH(alo, ahi, sc, dst) do { \
            if ((sc) != 0.0f) { \
                __m128  vsc = _mm_set1_ps(sc); \
                __m128i _l  = _mm_sub_epi16((alo), bias2520); \
                __m128i _h  = _mm_sub_epi16((ahi), bias2520); \
                _mm_storeu_ps((dst) + 0,  _mm_add_ps(_mm_loadu_ps((dst) + 0),  _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_l)), vsc))); \
                _mm_storeu_ps((dst) + 4,  _mm_add_ps(_mm_loadu_ps((dst) + 4),  _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(_l, 8))), vsc))); \
                _mm_storeu_ps((dst) + 8,  _mm_add_ps(_mm_loadu_ps((dst) + 8),  _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_h)), vsc))); \
                _mm_storeu_ps((dst) + 12, _mm_add_ps(_mm_loadu_ps((dst) + 12), _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(_h, 8))), vsc))); \
            } \
        } while (0)
        K4_FLUSH(a0_lo, a0_hi, sc0, fa[0]);
        K4_FLUSH(a1_lo, a1_hi, sc1, fa[1]);
        K4_FLUSH(a2_lo, a2_hi, sc2, fa[2]);
        K4_FLUSH(a3_lo, a3_hi, sc3, fa[3]);
        #undef K4_FLUSH
    }

    for (int t = 0; t < 4; t++) {
        for (int i = 0; i < 4; i++) out[t][i] = _mm_loadu_ps(fa[t] + i * 4);
    }
}

static void gemm_t158_int8_batch4_worker(void* vctx, int tid, int nthreads) {
    CpuInt8Batch4Ctx* ctx = (CpuInt8Batch4Ctx*)vctx;
    const SilT158Int8Mat* pm = ctx->pm;
    int32_t rb0 = (pm->n_rb * tid) / nthreads;
    int32_t rb1 = (pm->n_rb * (tid + 1)) / nthreads;
    for (int32_t rb = rb0; rb < rb1; rb++) {
        __m128 out[4][4];
        eval_t158_int8_1block_k4(pm, ctx->lut_u8, ctx->act_scales, rb, out);
        int32_t rbase = rb * 16;
        for (int t = 0; t < 4; t++) {
            store_t158_int8_block(out[t], ctx->scales, rbase, pm->rows, NULL, ctx->y[t]);
        }
    }
}

static void gemm_t158_int8_sparse_glu_batch4_worker(void* vctx, int tid, int nthreads) {
    CpuInt8Batch4Ctx* ctx = (CpuInt8Batch4Ctx*)vctx;
    const SilT158Int8Mat* pm = ctx->pm;
    int32_t rows = pm->rows;
    int32_t rb0 = (pm->n_rb * tid) / nthreads;
    int32_t rb1 = (pm->n_rb * (tid + 1)) / nthreads;
    for (int32_t rb = rb0; rb < rb1; rb++) {
        int32_t rbase = rb * 16;
        int32_t rend = (rbase + 16 <= rows) ? (rbase + 16) : rows;
        int any_act = 0;
        for (int t = 0; t < 4 && !any_act; t++) {
            for (int32_t r = rbase; r < rend; r++) {
                if (ctx->gate[t][r] > 0.0f) { any_act = 1; break; }
            }
        }
        if (!any_act) {
            for (int t = 0; t < 4; t++) {
                for (int32_t r = rbase; r < rend; r++) ctx->y[t][r] = 0.0f;
            }
            continue;
        }
        __m128 out[4][4];
        eval_t158_int8_1block_k4(pm, ctx->lut_u8, ctx->act_scales, rb, out);
        for (int t = 0; t < 4; t++) {
            store_t158_int8_block(out[t], ctx->scales, rbase, rows, ctx->gate[t], ctx->y[t]);
        }
    }
}

/* Backend-native AVX1 residual add & split-half RoPE (faster than portable scalar shared layers) */
static inline void residual_add_avx1(float* x, const float* delta, int32_t n) {
    int32_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vd = _mm256_loadu_ps(delta + i);
        _mm256_storeu_ps(x + i, _mm256_add_ps(vx, vd));
    }
    _mm256_zeroupper();
    for (; i < n; i++) x[i] += delta[i];
}

static inline void rope_apply_avx1(float* vec, int32_t n_heads, int32_t head_dim,
                                   const float* rcos, const float* rsin) {
    int32_t half_hd = head_dim / 2;
    for (int32_t h = 0; h < n_heads; h++) {
        float* vh = vec + (size_t)h * head_dim;
        int32_t i = 0;
        for (; i + 7 < half_hd; i += 8) {
            __m256 v0 = _mm256_loadu_ps(vh + i);
            __m256 v1 = _mm256_loadu_ps(vh + i + half_hd);
            __m256 vc = _mm256_loadu_ps(rcos + i);
            __m256 vs = _mm256_loadu_ps(rsin + i);
            __m256 r0 = _mm256_sub_ps(_mm256_mul_ps(v0, vc), _mm256_mul_ps(v1, vs));
            __m256 r1 = _mm256_add_ps(_mm256_mul_ps(v0, vs), _mm256_mul_ps(v1, vc));
            _mm256_storeu_ps(vh + i, r0);
            _mm256_storeu_ps(vh + i + half_hd, r1);
        }
        for (; i < half_hd; i++) {
            float v0 = vh[i];
            float v1 = vh[i + half_hd];
            vh[i]           = v0 * rcos[i] - v1 * rsin[i];
            vh[i + half_hd] = v0 * rsin[i] + v1 * rcos[i];
        }
    }
    _mm256_zeroupper();
}

/* Shared RoPE + QKNorm/VRes + KV cache store + Causal GQA Attention helper */
static void cpu_attn_kv_step(SilCpuState* st, int32_t l, int32_t pos,
                             float* q, float* k, float* v, float* xb2,
                             const float* rcos, const float* rsin, float inv_sqrt_hd) {
    const SilConfig* c = &st->m->cfg;
    int32_t kv_dim  = c->n_kv_heads * c->head_dim;
    int32_t kv_mul  = c->n_heads / c->n_kv_heads;
    int32_t hd      = c->head_dim;

    rope_apply_avx1(q, c->n_heads, hd, rcos, rsin);
    rope_apply_avx1(k, c->n_kv_heads, hd, rcos, rsin);
    if (c->arch_flags & SIL_FLAG_QKNORM) {
        sil_layer_qknorm_apply(q, c->n_heads, hd, c->rms_eps);
        sil_layer_qknorm_apply(k, c->n_kv_heads, hd, c->rms_eps);
    }
    if (c->arch_flags & SIL_FLAG_VRES) {
        sil_layer_vres_apply(v, st->v0_cur, kv_dim, l);
    }

    size_t layer_off = (size_t)l * c->max_seq_len * kv_dim;
    size_t slot_off  = layer_off + (size_t)pos * kv_dim;
    if (st->kv_type == SIL_KV_FP16) {
        uint16_t* kd = st->k_cache_f16 + slot_off;
        uint16_t* vd = st->v_cache_f16 + slot_off;
        int32_t i = 0;
        for (; i + 7 < kv_dim; i += 8) {
            _mm_storeu_si128((__m128i*)(kd + i), _mm256_cvtps_ph(_mm256_loadu_ps(k + i), _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128((__m128i*)(vd + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + i), _MM_FROUND_TO_NEAREST_INT));
        }
        for (; i < kv_dim; i++) {
            kd[i] = sil_fp32_to_fp16(k[i]);
            vd[i] = sil_fp32_to_fp16(v[i]);
        }
    } else if (st->kv_type == SIL_KV_INT8) {
        size_t s_off = ((size_t)l * c->max_seq_len + pos) * c->n_kv_heads;
        sil_layer_kv_quant_i8(k, c->n_kv_heads, hd, st->k_cache_i8 + slot_off, st->k_scales + s_off);
        sil_layer_kv_quant_i8(v, c->n_kv_heads, hd, st->v_cache_i8 + slot_off, st->v_scales + s_off);
    } else {
        memcpy(st->k_cache + slot_off, k, (size_t)kv_dim * sizeof(float));
        memcpy(st->v_cache + slot_off, v, (size_t)kv_dim * sizeof(float));
    }

    for (int32_t h = 0; h < c->n_heads; h++) {
        const float* qh = q + h * hd;
        int32_t kvh = h / kv_mul;
        float* ah = st->att + h * c->max_seq_len;
        float max_s = -1e30f;
        if (st->kv_type == SIL_KV_FP32) {
            for (int32_t t = 0; t <= pos; t++) {
                const float* kh = st->k_cache + layer_off + (size_t)t * kv_dim + kvh * hd;
                __m256 acc = _mm256_setzero_ps();
                int32_t i = 0;
                for (; i + 7 < hd; i += 8) {
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(qh + i), _mm256_loadu_ps(kh + i)));
                }
                float dot = hsum_avx(acc);
                for (; i < hd; i++) dot += qh[i] * kh[i];
                dot *= inv_sqrt_hd;
                ah[t] = dot;
                if (dot > max_s) max_s = dot;
            }
        } else if (st->kv_type == SIL_KV_FP16) {
            for (int32_t t = 0; t <= pos; t++) {
                const uint16_t* kh = st->k_cache_f16 + layer_off + (size_t)t * kv_dim + kvh * hd;
                __m256 acc = _mm256_setzero_ps();
                int32_t i = 0;
                for (; i + 7 < hd; i += 8) {
                    __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(kh + i)));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(qh + i), vk));
                }
                float dot = hsum_avx(acc);
                for (; i < hd; i++) dot += qh[i] * sil_fp16_to_fp32(kh[i]);
                dot *= inv_sqrt_hd;
                ah[t] = dot;
                if (dot > max_s) max_s = dot;
            }
        } else {
            for (int32_t t = 0; t <= pos; t++) {
                const int8_t* kh = st->k_cache_i8 + layer_off + (size_t)t * kv_dim + kvh * hd;
                float ks = st->k_scales[((size_t)l * c->max_seq_len + t) * c->n_kv_heads + kvh];
                __m128 acc4 = _mm_setzero_ps();
                int32_t i = 0;
                for (; i + 3 < hd; i += 4) {
                    int32_t packed;
                    memcpy(&packed, kh + i, sizeof(int32_t));
                    __m128 vf = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(packed)));
                    acc4 = _mm_add_ps(acc4, _mm_mul_ps(_mm_loadu_ps(qh + i), vf));
                }
                acc4 = _mm_hadd_ps(acc4, acc4);
                acc4 = _mm_hadd_ps(acc4, acc4);
                float dot = _mm_cvtss_f32(acc4);
                for (; i < hd; i++) dot += qh[i] * (float)kh[i];
                dot *= ks * inv_sqrt_hd;
                ah[t] = dot;
                if (dot > max_s) max_s = dot;
            }
        }
        sil_layer_softmax_inplace(ah, pos + 1, max_s);

        float* oh = xb2 + h * hd;
        memset(oh, 0, (size_t)hd * sizeof(float));
        if (st->kv_type == SIL_KV_FP32) {
            for (int32_t t = 0; t <= pos; t++) {
                const float* vh = st->v_cache + layer_off + (size_t)t * kv_dim + kvh * hd;
                float a = ah[t];
                __m256 va = _mm256_set1_ps(a);
                int32_t i = 0;
                for (; i + 7 < hd; i += 8) {
                    __m256 ov = _mm256_loadu_ps(oh + i);
                    ov = _mm256_add_ps(ov, _mm256_mul_ps(va, _mm256_loadu_ps(vh + i)));
                    _mm256_storeu_ps(oh + i, ov);
                }
                for (; i < hd; i++) oh[i] += a * vh[i];
            }
        } else if (st->kv_type == SIL_KV_FP16) {
            for (int32_t t = 0; t <= pos; t++) {
                const uint16_t* vh = st->v_cache_f16 + layer_off + (size_t)t * kv_dim + kvh * hd;
                float a = ah[t];
                __m256 va = _mm256_set1_ps(a);
                int32_t i = 0;
                for (; i + 7 < hd; i += 8) {
                    __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(vh + i)));
                    __m256 ov = _mm256_loadu_ps(oh + i);
                    ov = _mm256_add_ps(ov, _mm256_mul_ps(va, vv));
                    _mm256_storeu_ps(oh + i, ov);
                }
                for (; i < hd; i++) oh[i] += a * sil_fp16_to_fp32(vh[i]);
            }
        } else {
            for (int32_t t = 0; t <= pos; t++) {
                const int8_t* vh = st->v_cache_i8 + layer_off + (size_t)t * kv_dim + kvh * hd;
                float av = ah[t] * st->v_scales[((size_t)l * c->max_seq_len + t) * c->n_kv_heads + kvh];
                __m128 vav = _mm_set1_ps(av);
                int32_t i = 0;
                for (; i + 3 < hd; i += 4) {
                    int32_t packed;
                    memcpy(&packed, vh + i, sizeof(int32_t));
                    __m128 vf = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(packed)));
                    __m128 ov = _mm_loadu_ps(oh + i);
                    _mm_storeu_ps(oh + i, _mm_add_ps(ov, _mm_mul_ps(vav, vf)));
                }
                for (; i < hd; i++) oh[i] += av * (float)vh[i];
            }
        }
    }
    _mm256_zeroupper();
}

static void cpu_ffn_expert_step(SilCpuState* st, const SilMatrix* w1, const SilMatrix* w3, const SilMatrix* w2,
                                const float* x_norm, float* out_buf) {
    const SilConfig* c = &st->m->cfg;
    int32_t d = c->d_model;
    int32_t ff = w1->rows;
    if (c->arch_flags & SIL_FLAG_SILU) {
        if (w1->quant_type == SIL_QUANT_T158) {
            cpu_build_t158_lut_parallel(st, x_norm, d);
            CpuGemvCtx cw1 = { w1, x_norm, st->t158_lut, NULL, st->hb };
            CpuGemvCtx cw3 = { w3, x_norm, st->t158_lut, NULL, st->hb2 };
            cpu_parallel_for(st, gemv_t158_worker, &cw1);
            cpu_parallel_for(st, gemv_t158_worker, &cw3);
        } else {
            cpu_gemv(st, w1, x_norm, st->hb);
            cpu_gemv(st, w3, x_norm, st->hb2);
        }
        sil_layer_silu_mul_inplace(st->hb, st->hb2, ff);
    } else {
        cpu_gemv(st, w1, x_norm, st->hb);
        uint64_t zeros = 0;
        for (int32_t i = 0; i < ff; i++) if (st->hb[i] <= 0.0f) zeros++;
        st->ffn_zero_count += zeros;
        st->ffn_total_count += (uint64_t)ff;
        CpuGemvCtx cf = { w3, x_norm, st->t158_lut, st->hb, st->hb };
        if (w3->quant_type == SIL_QUANT_T158) cpu_parallel_for(st, gemv_t158_sparse_glu_worker, &cf);
        else if (w3->quant_type == SIL_QUANT_Q4_0) cpu_parallel_for(st, gemv_q4_0_sparse_glu_worker, &cf);
        else cpu_parallel_for(st, gemv_fp32_sparse_glu_worker, &cf);
    }
    cpu_gemv(st, w2, st->hb, out_buf);
}

static void cpu_ffn_moe(SilCpuState* st, const SilLayer* L, float* res_dst) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    rmsnorm_avx1(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
    if (L->w1.rows > 0) {
        cpu_ffn_expert_step(st, &L->w1, &L->w3, &L->w2, st->xb, st->moe_tmp);
        residual_add_avx1(res_dst, st->moe_tmp, d);
    }
    int32_t top_idx[SIL_MOE_MAX_TOPK];
    float top_w[SIL_MOE_MAX_TOPK];
    sil_layer_moe_route(st->xb, L->router_w, L->router_bias, d, m->moe.n_experts, m->moe.top_k, top_idx, top_w);
    for (int32_t j = 0; j < m->moe.top_k; j++) {
        int32_t e = top_idx[j];
        float w = top_w[j];
        cpu_ffn_expert_step(st, &L->exp_w1[e], &L->exp_w3[e], &L->exp_w2[e], st->xb, st->moe_tmp);
        for (int32_t i = 0; i < d; i++) res_dst[i] += w * st->moe_tmp[i];
    }
}

/* Shale-bespoke FFN: ReLU^2 gate-driven W3 zero-skipping + dual-side sparse W2^T + SubLN */
static void cpu_ffn_shale_sparse_relu2(SilCpuState* st, int32_t l, const SilLayer* L, float* res_dst) {
    if (L->is_moe) { cpu_ffn_moe(st, L, res_dst); return; }
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    rmsnorm_avx1(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
    if (st->fast_int8 && st->p_layers && L->w1.quant_type == SIL_QUANT_T158) {
        build_t158_int8_lut(st->xb, d, st->t158_lut_u8, st->t158_act_scales);
        CpuInt8GemvCtx cw1 = { &st->p_layers[l * 7 + 4], L->w1.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->hb };
        cpu_parallel_for(st, gemv_t158_int8_worker, &cw1);
    } else {
        cpu_gemv(st, &L->w1, st->xb, st->hb);
    }

    uint64_t zeros = 0;
    for (int32_t i = 0; i < c->d_ff; i++) {
        if (st->hb[i] <= 0.0f) zeros++;
    }
    st->ffn_zero_count += zeros;
    st->ffn_total_count += (uint64_t)c->d_ff;

    CpuGemvCtx cf = { &L->w3, st->xb, st->t158_lut, st->hb, st->hb };
    if (st->fast_int8 && st->p_layers && L->w3.quant_type == SIL_QUANT_T158) {
        CpuInt8GemvCtx cw3 = { &st->p_layers[l * 7 + 5], L->w3.scales, st->t158_lut_u8, st->t158_act_scales, st->hb, st->hb };
        cpu_parallel_for(st, gemv_t158_int8_sparse_glu_worker, &cw3);
    } else if (L->w3.quant_type == SIL_QUANT_T158) {
        cpu_parallel_for(st, gemv_t158_sparse_glu_worker, &cf); /* reuses W1's t158_lut! */
    } else if (L->w3.quant_type == SIL_QUANT_Q4_0) {
        cpu_parallel_for(st, gemv_q4_0_sparse_glu_worker, &cf);
    } else {
        cpu_parallel_for(st, gemv_fp32_sparse_glu_worker, &cf);
    }

    if (c->use_subln) rmsnorm_avx1(st->hb, st->hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);
    if (L->w2.quant_type == SIL_QUANT_T158 && st->w2_col_t158 && st->w2_col_t158[l]) {
        int32_t na = 0;
        for (int32_t i = 0; i < c->d_ff; i++) {
            float hv = st->hb[i];
            if (hv != 0.0f) {
                st->nz_idx[na] = i;
                st->nz_val[na] = hv;
                na++;
            }
        }
        if (na == 0) {
            return;
        }
        if (na * 5 <= c->d_ff * 2) {
            CpuW2SparseCtx w2c = { st->w2_col_t158[l], L->w2.scales, st->nz_idx, st->nz_val, res_dst, d, st->w2_col_stride, na };
            cpu_parallel_for(st, gemv_w2_sparse_col_t158_worker, &w2c);
            return;
        }
        if (st->fast_int8 && st->p_layers) {
            build_t158_int8_lut(st->hb, c->d_ff, st->t158_lut_u8, st->t158_act_scales);
            CpuInt8GemvCtx cw2 = { &st->p_layers[l * 7 + 6], L->w2.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->xb };
            cpu_parallel_for(st, gemv_t158_int8_worker, &cw2);
            residual_add_avx1(res_dst, st->xb, d);
            return;
        }
    }
    cpu_gemv(st, &L->w2, st->hb, st->xb);
    residual_add_avx1(res_dst, st->xb, d);
}

/* External-model compatibility FFN: standard dense SiLU SwiGLU + W2 residual */
static void cpu_ffn_compat_silu(SilCpuState* st, int32_t l, const SilLayer* L, float* res_dst) {
    if (L->is_moe) { cpu_ffn_moe(st, L, res_dst); return; }
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    rmsnorm_avx1(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
    if (st->fast_int8 && st->p_layers && L->w1.quant_type == SIL_QUANT_T158) {
        build_t158_int8_lut(st->xb, d, st->t158_lut_u8, st->t158_act_scales);
        CpuInt8GemvCtx cw1 = { &st->p_layers[l * 7 + 4], L->w1.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->hb };
        CpuInt8GemvCtx cw3 = { &st->p_layers[l * 7 + 5], L->w3.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->hb2 };
        cpu_parallel_for(st, gemv_t158_int8_worker, &cw1);
        cpu_parallel_for(st, gemv_t158_int8_worker, &cw3);
    } else if (L->w1.quant_type == SIL_QUANT_T158) {
        cpu_build_t158_lut_parallel(st, st->xb, d);
        CpuGemvCtx cw1 = { &L->w1, st->xb, st->t158_lut, NULL, st->hb };
        CpuGemvCtx cw3 = { &L->w3, st->xb, st->t158_lut, NULL, st->hb2 };
        cpu_parallel_for(st, gemv_t158_worker, &cw1);
        cpu_parallel_for(st, gemv_t158_worker, &cw3);
    } else {
        cpu_gemv(st, &L->w1, st->xb, st->hb);
        cpu_gemv(st, &L->w3, st->xb, st->hb2);
    }
    sil_layer_silu_mul_inplace(st->hb, st->hb2, c->d_ff);
    if (c->use_subln) rmsnorm_avx1(st->hb, st->hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);
    if (st->fast_int8 && st->p_layers && L->w2.quant_type == SIL_QUANT_T158) {
        build_t158_int8_lut(st->hb, c->d_ff, st->t158_lut_u8, st->t158_act_scales);
        CpuInt8GemvCtx cw2 = { &st->p_layers[l * 7 + 6], L->w2.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->xb };
        cpu_parallel_for(st, gemv_t158_int8_worker, &cw2);
    } else {
        cpu_gemv(st, &L->w2, st->hb, st->xb);
    }
    residual_add_avx1(res_dst, st->xb, d);
}

static int32_t cpu_forward_token_internal(SilCpuState* st, int32_t token, int32_t pos, float* out_logits, int skip_lm_head) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    int32_t hd = c->head_dim;
    int32_t half_hd = hd / 2;

    if (token < 0 || token >= c->vocab_size) token = 0;
    memcpy(st->x, m->token_emb + (size_t)token * d, (size_t)d * sizeof(float));

    const float* rcos = st->rope_cos + (size_t)pos * half_hd;
    const float* rsin = st->rope_sin + (size_t)pos * half_hd;
    float inv_sqrt_hd = 1.0f / sqrtf((float)c->head_dim);
    int use_ar = (c->arch_flags & SIL_FLAG_ATTNRES) != 0;
    int32_t ar_n_comp = 0, ar_has_p = 0, ar_s_blk = sil_attnres_block_size(c->n_layers);
    if (use_ar) {
        memcpy(st->ar_pool, st->x, (size_t)d * sizeof(float));
        ar_n_comp = 1;
        ar_has_p = 0;
    }

    for (int32_t l = 0; l < c->n_layers; l++) {
        const SilLayer* L = &m->layers[l];
        if (use_ar) {
            float* srcs[SIL_ATTNRES_MAX_SRC];
            int32_t ns = 0;
            for (int32_t k = 0; k < ar_n_comp; k++) srcs[ns++] = st->ar_pool + (size_t)k * d;
            if (ar_has_p) srcs[ns++] = st->ar_p;
            sil_layer_attnres_forward(st->x, srcs, ns, L->attnres_att, d, c->rms_eps);
        }
        rmsnorm_avx1(st->xb, st->x, L->rms_att, d, c->rms_eps);

        /* Q, K, V projections (T158 shares LUT since xb is identical!) */
        if (st->fast_int8 && st->p_layers && L->wq.quant_type == SIL_QUANT_T158) {
            build_t158_int8_lut(st->xb, d, st->t158_lut_u8, st->t158_act_scales);
            CpuInt8GemvCtx c0 = { &st->p_layers[l * 7 + 0], L->wq.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->q };
            CpuInt8GemvCtx c1 = { &st->p_layers[l * 7 + 1], L->wk.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->k };
            CpuInt8GemvCtx c2 = { &st->p_layers[l * 7 + 2], L->wv.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->v };
            cpu_parallel_for(st, gemv_t158_int8_worker, &c0);
            cpu_parallel_for(st, gemv_t158_int8_worker, &c1);
            cpu_parallel_for(st, gemv_t158_int8_worker, &c2);
        } else if (L->wq.quant_type == SIL_QUANT_T158) {
            cpu_build_t158_lut_parallel(st, st->xb, d);
            CpuGemvCtx c0 = { &L->wq, st->xb, st->t158_lut, NULL, st->q };
            CpuGemvCtx c1 = { &L->wk, st->xb, st->t158_lut, NULL, st->k };
            CpuGemvCtx c2 = { &L->wv, st->xb, st->t158_lut, NULL, st->v };
            cpu_parallel_for(st, gemv_t158_worker, &c0);
            cpu_parallel_for(st, gemv_t158_worker, &c1);
            cpu_parallel_for(st, gemv_t158_worker, &c2);
        } else {
            cpu_gemv(st, &L->wq, st->xb, st->q);
            cpu_gemv(st, &L->wk, st->xb, st->k);
            cpu_gemv(st, &L->wv, st->xb, st->v);
        }

        cpu_attn_kv_step(st, l, pos, st->q, st->k, st->v, st->xb2, rcos, rsin, inv_sqrt_hd);

        if (c->use_subln) rmsnorm_avx1(st->xb2, st->xb2, L->rms_sub_att, c->n_heads * hd, c->rms_eps);
        if (st->fast_int8 && st->p_layers && L->wo.quant_type == SIL_QUANT_T158) {
            build_t158_int8_lut(st->xb2, c->n_heads * hd, st->t158_lut_u8, st->t158_act_scales);
            CpuInt8GemvCtx co = { &st->p_layers[l * 7 + 3], L->wo.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->xb };
            cpu_parallel_for(st, gemv_t158_int8_worker, &co);
        } else {
            cpu_gemv(st, &L->wo, st->xb2, st->xb);
        }
        if (use_ar) {
            if (!ar_has_p) { memcpy(st->ar_p, st->xb, (size_t)d * sizeof(float)); ar_has_p = 1; }
            else { residual_add_avx1(st->ar_p, st->xb, d); }
            float* srcs[SIL_ATTNRES_MAX_SRC];
            int32_t ns = 0;
            for (int32_t k = 0; k < ar_n_comp; k++) srcs[ns++] = st->ar_pool + (size_t)k * d;
            srcs[ns++] = st->ar_p;
            sil_layer_attnres_forward(st->x, srcs, ns, L->attnres_ffn, d, c->rms_eps);
        } else {
            residual_add_avx1(st->x, st->xb, d);
        }

        if (c->arch_flags & SIL_FLAG_SILU) {
            cpu_ffn_compat_silu(st, l, L, use_ar ? st->ar_p : st->x);
        } else {
            cpu_ffn_shale_sparse_relu2(st, l, L, use_ar ? st->ar_p : st->x);
        }
        if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == c->n_layers - 1))) {
            memcpy(st->ar_pool + (size_t)ar_n_comp * d, st->ar_p, (size_t)d * sizeof(float));
            ar_n_comp++;
            ar_has_p = 0;
        }
    }
    if (skip_lm_head) return 0;

    if (use_ar) {
        float* srcs[SIL_ATTNRES_MAX_SRC];
        for (int32_t k = 0; k < ar_n_comp; k++) srcs[k] = st->ar_pool + (size_t)k * d;
        sil_layer_attnres_forward(st->x, srcs, ar_n_comp, m->attnres_final, d, c->rms_eps);
    }
    rmsnorm_avx1(st->xb, st->x, m->rms_final, d, c->rms_eps);
    if (st->fast_int8 && st->p_layers && m->lm_head.quant_type == SIL_QUANT_T158) {
        build_t158_int8_lut(st->xb, d, st->t158_lut_u8, st->t158_act_scales);
        CpuInt8GemvCtx clm = { &st->p_lm_head, m->lm_head.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->logits };
        cpu_parallel_for(st, gemv_t158_int8_worker, &clm);
    } else {
        cpu_gemv(st, &m->lm_head, st->xb, st->logits);
    }
    int32_t tok_out = sil_layer_softcap_and_argmax(st->logits, c->vocab_size, c->arch_flags, out_logits);
#if defined(SIL_XBOX_UWP)
    xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(m));
#endif
    return tok_out;
}

int32_t cpu_forward_token(SilCpuState* st, int32_t token, int32_t pos, float* out_logits) {
    return cpu_forward_token_internal(st, token, pos, out_logits, 0);
}

static void cpu_prefill_t158_int8_batch4(SilCpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d       = c->d_model;
    int32_t q_dim   = c->n_heads * c->head_dim;
    int32_t kv_dim  = c->n_kv_heads * c->head_dim;
    int32_t half_hd = c->head_dim / 2;
    int32_t d_ff    = c->d_ff;
    float inv_sqrt_hd = 1.0f / sqrtf((float)c->head_dim);

    int32_t max_in = d;
    if (q_dim > max_in) max_in = q_dim;
    if (d_ff > max_in) max_in = d_ff;
    int32_t max_blocks = ((max_in + 79) / 80);

    float*   x_b[4];
    float*   xb_b[4];
    float*   xb2_b[4];
    float*   hb_b[4];
    float*   q_b[4];
    float*   k_b[4];
    float*   v_b[4];
    float*   v0_b[4];
    uint8_t* lut_rw[4];
    float*   sc_rw[4];
    const uint8_t* lut_ro[4];
    const float*   sc_ro[4];

    for (int t = 0; t < 4; t++) {
        x_b[t]    = (float*)sil_alloc_aligned((size_t)d * sizeof(float));
        xb_b[t]   = (float*)sil_alloc_aligned((size_t)d * sizeof(float));
        xb2_b[t]  = (float*)sil_alloc_aligned((size_t)q_dim * sizeof(float));
        hb_b[t]   = (float*)sil_alloc_aligned((size_t)d_ff * sizeof(float));
        q_b[t]    = (float*)sil_alloc_aligned((size_t)q_dim * sizeof(float));
        k_b[t]    = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
        v_b[t]    = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
        v0_b[t]   = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
        lut_rw[t] = (uint8_t*)sil_alloc_aligned((size_t)max_blocks * 640u);
        sc_rw[t]  = (float*)sil_alloc_aligned((size_t)max_blocks * sizeof(float));
        lut_ro[t] = lut_rw[t];
        sc_ro[t]  = sc_rw[t];
    }

    int idx = 0;
    for (; idx + 3 < n_tokens; idx += 4) {
        int32_t base_pos = start_pos + idx;
        for (int t = 0; t < 4; t++) {
            int32_t tok = tokens[idx + t];
            if (tok < 0 || tok >= c->vocab_size) tok = 0;
            memcpy(x_b[t], m->token_emb + (size_t)tok * d, (size_t)d * sizeof(float));
        }

        for (int32_t l = 0; l < c->n_layers; l++) {
            const SilLayer* L = &m->layers[l];
            for (int t = 0; t < 4; t++) {
                rmsnorm_avx1(xb_b[t], x_b[t], L->rms_att, d, c->rms_eps);
                build_t158_int8_lut(xb_b[t], d, lut_rw[t], sc_rw[t]);
            }

            CpuInt8Batch4Ctx cqkv = { NULL, NULL, { lut_ro[0], lut_ro[1], lut_ro[2], lut_ro[3] },
                                     { sc_ro[0], sc_ro[1], sc_ro[2], sc_ro[3] },
                                     { NULL, NULL, NULL, NULL }, { NULL, NULL, NULL, NULL } };
            cqkv.pm = &st->p_layers[l * 7 + 0]; cqkv.scales = L->wq.scales;
            for (int t = 0; t < 4; t++) cqkv.y[t] = q_b[t];
            cpu_parallel_for(st, gemm_t158_int8_batch4_worker, &cqkv);

            cqkv.pm = &st->p_layers[l * 7 + 1]; cqkv.scales = L->wk.scales;
            for (int t = 0; t < 4; t++) cqkv.y[t] = k_b[t];
            cpu_parallel_for(st, gemm_t158_int8_batch4_worker, &cqkv);

            cqkv.pm = &st->p_layers[l * 7 + 2]; cqkv.scales = L->wv.scales;
            for (int t = 0; t < 4; t++) cqkv.y[t] = v_b[t];
            cpu_parallel_for(st, gemm_t158_int8_batch4_worker, &cqkv);

            for (int t = 0; t < 4; t++) {
                int32_t pos = base_pos + t;
                const float* rcos = st->rope_cos + (size_t)pos * half_hd;
                const float* rsin = st->rope_sin + (size_t)pos * half_hd;
                if ((c->arch_flags & SIL_FLAG_VRES) && l > 0) {
                    memcpy(st->v0_cur, v0_b[t], (size_t)kv_dim * sizeof(float));
                }
                cpu_attn_kv_step(st, l, pos, q_b[t], k_b[t], v_b[t], xb2_b[t], rcos, rsin, inv_sqrt_hd);
                if ((c->arch_flags & SIL_FLAG_VRES) && l == 0) {
                    memcpy(v0_b[t], st->v0_cur, (size_t)kv_dim * sizeof(float));
                }
                if (c->use_subln) rmsnorm_avx1(xb2_b[t], xb2_b[t], L->rms_sub_att, q_dim, c->rms_eps);
                build_t158_int8_lut(xb2_b[t], q_dim, lut_rw[t], sc_rw[t]);
            }

            CpuInt8Batch4Ctx cwo = { &st->p_layers[l * 7 + 3], L->wo.scales,
                                     { lut_ro[0], lut_ro[1], lut_ro[2], lut_ro[3] },
                                     { sc_ro[0], sc_ro[1], sc_ro[2], sc_ro[3] },
                                     { NULL, NULL, NULL, NULL },
                                     { xb_b[0], xb_b[1], xb_b[2], xb_b[3] } };
            cpu_parallel_for(st, gemm_t158_int8_batch4_worker, &cwo);

            for (int t = 0; t < 4; t++) {
                residual_add_avx1(x_b[t], xb_b[t], d);
                rmsnorm_avx1(xb_b[t], x_b[t], L->rms_ffn, d, c->rms_eps);
                build_t158_int8_lut(xb_b[t], d, lut_rw[t], sc_rw[t]);
            }

            CpuInt8Batch4Ctx cw1 = { &st->p_layers[l * 7 + 4], L->w1.scales,
                                     { lut_ro[0], lut_ro[1], lut_ro[2], lut_ro[3] },
                                     { sc_ro[0], sc_ro[1], sc_ro[2], sc_ro[3] },
                                     { NULL, NULL, NULL, NULL },
                                     { hb_b[0], hb_b[1], hb_b[2], hb_b[3] } };
            cpu_parallel_for(st, gemm_t158_int8_batch4_worker, &cw1);

            for (int t = 0; t < 4; t++) {
                uint64_t zeros = 0;
                for (int32_t i = 0; i < d_ff; i++) {
                    if (hb_b[t][i] <= 0.0f) zeros++;
                }
                st->ffn_zero_count += zeros;
                st->ffn_total_count += (uint64_t)d_ff;
            }

            CpuInt8Batch4Ctx cw3 = { &st->p_layers[l * 7 + 5], L->w3.scales,
                                     { lut_ro[0], lut_ro[1], lut_ro[2], lut_ro[3] },
                                     { sc_ro[0], sc_ro[1], sc_ro[2], sc_ro[3] },
                                     { hb_b[0], hb_b[1], hb_b[2], hb_b[3] },
                                     { hb_b[0], hb_b[1], hb_b[2], hb_b[3] } };
            cpu_parallel_for(st, gemm_t158_int8_sparse_glu_batch4_worker, &cw3);

            for (int t = 0; t < 4; t++) {
                if (c->use_subln) rmsnorm_avx1(hb_b[t], hb_b[t], L->rms_sub_ffn, d_ff, c->rms_eps);
                build_t158_int8_lut(hb_b[t], d_ff, lut_rw[t], sc_rw[t]);
            }

            CpuInt8Batch4Ctx cw2 = { &st->p_layers[l * 7 + 6], L->w2.scales,
                                     { lut_ro[0], lut_ro[1], lut_ro[2], lut_ro[3] },
                                     { sc_ro[0], sc_ro[1], sc_ro[2], sc_ro[3] },
                                     { NULL, NULL, NULL, NULL },
                                     { xb_b[0], xb_b[1], xb_b[2], xb_b[3] } };
            cpu_parallel_for(st, gemm_t158_int8_batch4_worker, &cw2);

            for (int t = 0; t < 4; t++) {
                residual_add_avx1(x_b[t], xb_b[t], d);
            }
        }
    }

    for (int t = 0; t < 4; t++) {
        sil_free_aligned(x_b[t]);
        sil_free_aligned(xb_b[t]);
        sil_free_aligned(xb2_b[t]);
        sil_free_aligned(hb_b[t]);
        sil_free_aligned(q_b[t]);
        sil_free_aligned(k_b[t]);
        sil_free_aligned(v_b[t]);
        sil_free_aligned(v0_b[t]);
        sil_free_aligned(lut_rw[t]);
        sil_free_aligned(sc_rw[t]);
    }

    for (; idx < n_tokens; idx++) {
        cpu_forward_token_internal(st, tokens[idx], start_pos + idx, NULL, 1);
    }
}

int cpu_prefill_tokens(SilCpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!st || !tokens || n_tokens <= 0) return 0;
    const SilConfig* c = &st->m->cfg;
    if (start_pos < 0 || start_pos + n_tokens > c->max_seq_len) return -1;
    if (st->fast_int8 && st->p_layers && !(c->arch_flags & (SIL_FLAG_SILU | SIL_FLAG_ATTNRES | SIL_FLAG_MOE)) && n_tokens >= 4 && c->n_layers > 0 &&
        st->m->layers[0].wq.quant_type == SIL_QUANT_T158) {
        cpu_prefill_t158_int8_batch4(st, tokens, n_tokens, start_pos);
        return 0;
    }
    for (int i = 0; i < n_tokens; i++) {
        cpu_forward_token_internal(st, tokens[i], start_pos + i, NULL, 1);
    }
    return 0;
}

#else /* !SIL_HAVE_X86_AVX1: cleanly delegate default CPU calls to portable ISO C99 backend */

SilCpuState* cpu_state_create_opts(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type) {
    return (SilCpuState*)cpu_scalar_create_kv(m, num_threads, fast_int8, kv_type);
}
SilCpuState* cpu_state_create_ex(const SilModel* m, int num_threads, int fast_int8) {
    return (SilCpuState*)cpu_scalar_create(m, num_threads, fast_int8);
}
SilCpuState* cpu_state_create(const SilModel* m, int num_threads) {
    return (SilCpuState*)cpu_scalar_create(m, num_threads, 0);
}
void   cpu_state_free(SilCpuState* st) { cpu_scalar_free((SilScalarState*)st); }
void   cpu_state_reset_kv(SilCpuState* st) { cpu_scalar_reset_kv((SilScalarState*)st); }
int    cpu_state_save_kv(const SilCpuState* st, const char* path, int32_t n_tokens, uint64_t prefix_hash) {
    return cpu_scalar_save_kv((const SilScalarState*)st, path, n_tokens, prefix_hash);
}
int    cpu_state_load_kv(SilCpuState* st, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash) {
    return cpu_scalar_load_kv((SilScalarState*)st, path, out_n_tokens, out_prefix_hash);
}
int32_t cpu_forward_token(SilCpuState* st, int32_t token, int32_t pos, float* out_logits) {
    return cpu_scalar_forward_token((SilScalarState*)st, token, pos, out_logits);
}
int cpu_prefill_tokens(SilCpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    return cpu_scalar_prefill_tokens((SilScalarState*)st, tokens, n_tokens, start_pos);
}
void   cpu_build_t158_lut(const float* x, int32_t cols, float* lut_out) {
    cpu_scalar_build_t158_lut(x, cols, lut_out);
}
void   cpu_gemv(SilCpuState* st, const SilMatrix* w, const float* x, float* y) {
    cpu_scalar_gemv((SilScalarState*)st, w, x, y);
}
double cpu_get_ffn_sparsity(const SilCpuState* st) {
    return cpu_scalar_get_ffn_sparsity((const SilScalarState*)st);
}
#endif
