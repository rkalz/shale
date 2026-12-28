/* Shale WASM SharedArrayBuffer multi-worker thread pool (-matomics). */
#include "wasm_internal.h"

#ifdef __wasm_atomics__
PoolState g_pool;
static int32_t g_pool_depth = 0;

void wasm_pool_enter(void) {
    if (g_pool.n_threads <= 1) return;
    if (g_pool_depth++ == 0) {
        __atomic_store_n(&g_pool.active, 1, __ATOMIC_RELEASE);
    }
}

void wasm_pool_leave(void) {
    if (g_pool.n_threads <= 1) return;
    if (--g_pool_depth <= 0) {
        g_pool_depth = 0;
        __atomic_store_n(&g_pool.active, 0, __ATOMIC_RELEASE);
    }
}

static void pool_exec_unit(int32_t job, int32_t u) {
    switch (job) {
        case POOL_JOB_GEMV: {
            int32_t r0 = u * POOL_UNIT_ROWS;
            wasm_eval_mat_range_prepped(g_pool.w0, g_pool.x0, g_pool.y0, r0, r0 + POOL_UNIT_ROWS);
            break;
        }
        case POOL_JOB_QKV: {
            if (u < g_pool.uq) {
                int32_t r0 = u * POOL_UNIT_ROWS;
                wasm_eval_mat_range_prepped(g_pool.w0, g_pool.x0, g_pool.y0, r0, r0 + POOL_UNIT_ROWS);
            } else if (u < g_pool.uq + g_pool.uk) {
                int32_t r0 = (u - g_pool.uq) * POOL_UNIT_ROWS;
                wasm_eval_mat_range_prepped(g_pool.w1, g_pool.x0, g_pool.y1, r0, r0 + POOL_UNIT_ROWS);
            } else {
                int32_t r0 = (u - g_pool.uq - g_pool.uk) * POOL_UNIT_ROWS;
                wasm_eval_mat_range_prepped(g_pool.w2, g_pool.x0, g_pool.y2, r0, r0 + POOL_UNIT_ROWS);
            }
            break;
        }
        case POOL_JOB_FFN_SWIGLU: {
            int32_t r0 = u * POOL_UNIT_ROWS;
            int32_t r1 = r0 + POOL_UNIT_ROWS;
            if (r1 > g_pool.w0->rows) r1 = g_pool.w0->rows;
            wasm_eval_mat_range_prepped(g_pool.w0, g_pool.x0, g_pool.y0, r0, r1);
            wasm_eval_mat_range_prepped(g_pool.w1, g_pool.x0, g_pool.y1, r0, r1);
            float* hb = g_pool.y0;
            const float* hb2 = g_pool.y1;
            for (int32_t i = r0; i < r1; i++) {
                float g = hb[i];
                hb[i] = (g / (1.0f + js_expf(-g))) * hb2[i];
            }
            break;
        }
        case POOL_JOB_W3_SPARSE_T158: {
#ifdef __wasm_simd128__
            int32_t base = u * 32;
            int32_t cnt = (base + 32 <= g_pool.na) ? 32 : (g_pool.na - base);
            if (cnt > 0) wasm_eval_t158_sparse_w3_batch(g_pool.w0, g_lut, g_pool.y0, g_nz_idx + base, cnt);
#endif
            break;
        }
        case POOL_JOB_W2_SPARSE_COL: {
#ifdef __wasm_simd128__
            int32_t r0 = u * 64;
            int32_t r1 = r0 + 64;
            if (r1 > g_cfg.d_model) r1 = g_cfg.d_model;
            wasm_gemv_w2_sparse_col_range(g_pool.layer->w2_col, g_pool.layer->w2.sc,
                                          g_nz_idx, g_nz_val, g_pool.na, r0, r1, g_w2_stride, g_pool.y0);
#endif
            break;
        }
        case POOL_JOB_GEMM_BATCH: {
#ifdef __wasm_simd128__
            int32_t r0 = u * POOL_UNIT_ROWS;
            int32_t r1 = r0 + POOL_UNIT_ROWS;
            if (r1 > g_pool.w0->rows) r1 = g_pool.w0->rows;
            wasm_gemm_batch_range_prepped(g_pool.w0, g_pool.x0, g_pool.x_stride,
                                          g_pool.y0, g_pool.y_stride, g_pool.cnt, r0, r1);
#endif
            break;
        }
        case POOL_JOB_ATTN: {
            wasm_attention_head(u, g_pool.pos, g_pool.layer_off, g_pool.x0, g_pool.y0);
            break;
        }
        default: break;
    }
}

static void pool_drain(int32_t tid) {
    int32_t job = g_pool.job_kind;
    int32_t tot = g_pool.total_units;
    uint32_t claimed = 0;
    for (;;) {
        int32_t u = __atomic_fetch_add(&g_pool.next_unit, 1, __ATOMIC_RELAXED);
        if (u >= tot) break;
        pool_exec_unit(job, u);
        claimed++;
    }
    if (claimed && tid >= 0 && tid < MAX_POOL_THREADS) {
        g_pool.worker_units[tid * 16] += claimed;
    }
}

void wasm_pool_dispatch(int32_t job_kind, int32_t total_units) {
    if (total_units <= 0) return;
    if (g_pool.n_threads <= 1 || total_units == 1) {
        g_pool.job_kind = job_kind;
        g_pool.total_units = total_units;
        for (int32_t u = 0; u < total_units; u++) pool_exec_unit(job_kind, u);
        g_pool.worker_units[0] += (uint32_t)total_units;
        return;
    }
    int was_inactive = (g_pool_depth == 0);
    if (was_inactive) wasm_pool_enter();

    int32_t need = g_pool.n_threads - 1;
    g_pool.job_kind = job_kind;
    g_pool.total_units = total_units;
    __atomic_store_n(&g_pool.next_unit, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_pool.done_workers, 0, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_pool.seq, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_pool.sleeping_workers, __ATOMIC_SEQ_CST) > 0) {
        __builtin_wasm_memory_atomic_notify(&g_pool.seq, (uint32_t)need);
    }

    pool_drain(0);

    for (;;) {
        int32_t d = __atomic_load_n(&g_pool.done_workers, __ATOMIC_ACQUIRE);
        if (d >= need) break;
        int spins = 0;
        int m_limit = g_pool.oversubscribed ? 512 : 262144;
        while (spins < m_limit) {
            d = __atomic_load_n(&g_pool.done_workers, __ATOMIC_ACQUIRE);
            if (d >= need) break;
            spins++;
        }
        if (d >= need) break;
        if (g_pool.can_master_wait) {
            __atomic_store_n(&g_pool.master_waiting, 1, __ATOMIC_SEQ_CST);
            d = __atomic_load_n(&g_pool.done_workers, __ATOMIC_SEQ_CST);
            if (d < need) {
                __builtin_wasm_memory_atomic_wait32(&g_pool.done_workers, d, 1000000LL);
            }
            __atomic_store_n(&g_pool.master_waiting, 0, __ATOMIC_SEQ_CST);
            /* Also poke any worker that might have gone to sleep right before seq incremented */
            if (__atomic_load_n(&g_pool.sleeping_workers, __ATOMIC_SEQ_CST) > 0) {
                __builtin_wasm_memory_atomic_notify(&g_pool.seq, (uint32_t)need);
            }
        }
    }

    if (was_inactive) wasm_pool_leave();
}

/* Allocate 64-KiB disjoint C stacks for helper workers 1..n_threads-1 and configure pool size. */
EXPORT int32_t shale_pool_init(int32_t n_threads, uint32_t* out_stack_tops) {
    if (n_threads <= 1) {
        g_pool.n_threads = 1;
        return 1;
    }
    if (n_threads > MAX_POOL_THREADS) n_threads = MAX_POOL_THREADS;
    for (int32_t t = 1; t < n_threads; t++) {
        uint8_t* stk = (uint8_t*)wasm_bump(65536u);
        if (!stk) return -1;
        uintptr_t top = ((uintptr_t)stk + 65536u) & ~(uintptr_t)15u;
        if (out_stack_tops) out_stack_tops[t - 1] = (uint32_t)top;
    }
    wasm_zero(&g_pool, sizeof(g_pool));
    g_pool.n_threads = n_threads;
    g_pool.can_master_wait = 1;
    g_pool_depth = 0;
    return n_threads;
}

EXPORT void shale_pool_set_master_wait(int32_t can_wait) {
    g_pool.can_master_wait = can_wait ? 1 : 0;
}

EXPORT void shale_pool_set_oversubscribed(int32_t over) {
    g_pool.oversubscribed = over ? 1 : 0;
}

EXPORT int32_t shale_pool_threads(void) {
    return g_pool.n_threads > 1 ? g_pool.n_threads : 1;
}

EXPORT uint32_t shale_pool_worker_units(int32_t tid) {
    if (tid < 0 || tid >= MAX_POOL_THREADS) return 0;
    return g_pool.worker_units[tid * 16];
}

EXPORT void shale_pool_reset_stats(void) {
    for (int32_t t = 0; t < MAX_POOL_THREADS; t++) g_pool.worker_units[t * 16] = 0;
}

EXPORT void shale_pool_shutdown(void) {
    __atomic_store_n(&g_pool.shutdown, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&g_pool.active, 0, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&g_pool.seq, 1, __ATOMIC_SEQ_CST);
    __builtin_wasm_memory_atomic_notify(&g_pool.seq, (uint32_t)MAX_POOL_THREADS);
}

EXPORT void shale_worker_loop(int32_t tid) {
    int32_t last_seq = 0;
    for (;;) {
        int32_t cur_seq = __atomic_load_n(&g_pool.seq, __ATOMIC_ACQUIRE);
        if (cur_seq == last_seq) {
            int is_over = g_pool.oversubscribed;
            int is_act = __atomic_load_n(&g_pool.active, __ATOMIC_RELAXED);
            int spin_limit = is_over ? (is_act ? 512 : 0) : (is_act ? 262144 : 131072);
            for (int s = 0; s < spin_limit; s++) {
                if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_RELAXED)) return;
                cur_seq = __atomic_load_n(&g_pool.seq, __ATOMIC_ACQUIRE);
                if (cur_seq != last_seq) break;
            }
            if (cur_seq == last_seq) {
                if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_RELAXED)) return;
                __atomic_add_fetch(&g_pool.sleeping_workers, 1, __ATOMIC_SEQ_CST);
                cur_seq = __atomic_load_n(&g_pool.seq, __ATOMIC_SEQ_CST);
                if (cur_seq == last_seq && !__atomic_load_n(&g_pool.shutdown, __ATOMIC_SEQ_CST)) {
                    __builtin_wasm_memory_atomic_wait32(&g_pool.seq, last_seq, -1);
                }
                __atomic_sub_fetch(&g_pool.sleeping_workers, 1, __ATOMIC_SEQ_CST);
                if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_SEQ_CST)) return;
                continue;
            }
        }
        if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_SEQ_CST)) return;
        last_seq = cur_seq;
        pool_drain(tid);
        int32_t d = __atomic_add_fetch(&g_pool.done_workers, 1, __ATOMIC_SEQ_CST);
        if (d >= g_pool.n_threads - 1 && __atomic_load_n(&g_pool.master_waiting, __ATOMIC_SEQ_CST)) {
            __builtin_wasm_memory_atomic_notify(&g_pool.done_workers, 1u);
        }
    }
}
#else
void wasm_pool_enter(void) {}
void wasm_pool_leave(void) {}
#endif /* __wasm_atomics__ */
