#include "backends/cpu/cpu_avx1_internal.h"

#if SIL_HAVE_X86_AVX1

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

void cpu_avx1_parallel_for(SilCpuState* st, CpuTaskFn fn, void* ctx) {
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
                cpu_avx1_parallel_for(st, w2_col_unpack_worker, &ictx);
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
        cpu_avx1_parallel_for(st, pack_layers_int8_worker, &ictx);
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
            cpu_avx1_parallel_for(st, pack_lm_head_int8_worker, &ictx);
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


#endif /* SIL_HAVE_X86_AVX1 */
