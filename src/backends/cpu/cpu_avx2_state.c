#include "backends/cpu/cpu_avx2_internal.h"

#if SIL_HAVE_X86_AVX2

SilAvx2State* avx2_state_create_opts(const SilModel* m, int num_threads, int fast_vnni, SilKvType kv_type) {
    if (!m) return NULL;
    SilAvx2State* st = (SilAvx2State*)sil_os_alloc_aligned(sizeof(SilAvx2State), 64);
    if (!st) return NULL;
    st->m = m;
    st->fast_vnni = fast_vnni ? 1 : 0;
    st->kv_type = kv_type;
    int n_avail = sil_cpu_build_pin_order(st->pin_cpus, AVX2_MAX_THREADS, &st->n_pcores);
    if (num_threads <= 0) {
        size_t act = sil_model_active_bytes(m);
        if (act < 4u * 1024u * 1024u) num_threads = 2;
        else if (act < 25u * 1024u * 1024u) num_threads = 4;
        else num_threads = (st->n_pcores > 0) ? st->n_pcores : 8;
    }
    if (num_threads > AVX2_MAX_THREADS) num_threads = AVX2_MAX_THREADS;
    if (n_avail > 0 && num_threads > n_avail) num_threads = n_avail;
#ifdef SIL_SINGLE_THREAD
    num_threads = 1;
#endif
    st->num_threads = num_threads;
#if defined(__linux__)
    st->use_work_stealing = (st->num_threads > 1) ? 1 : 0;
#else
    st->use_work_stealing = (st->num_threads > 2 * st->n_pcores) ? 1 : 0;
#endif

    const SilConfig* c = &m->cfg;
    int32_t q_dim = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int32_t d = c->d_model;

    int32_t max_ff = c->d_ff;
    if (c->arch_flags & SIL_FLAG_MOE) {
        if (m->moe.d_ff_shared > max_ff) max_ff = m->moe.d_ff_shared;
        if (m->moe.d_ff_expert > max_ff) max_ff = m->moe.d_ff_expert;
    }
    st->x      = (float*)sil_os_alloc_aligned((size_t)d * sizeof(float), 64);
    st->xb     = (float*)sil_os_alloc_aligned((size_t)d * sizeof(float), 64);
    st->xb2    = (float*)sil_os_alloc_aligned((size_t)q_dim * sizeof(float), 64);
    st->hb     = (float*)sil_os_alloc_aligned((size_t)max_ff * sizeof(float), 64);
    st->hb2    = (float*)sil_os_alloc_aligned((size_t)max_ff * sizeof(float), 64);
    if (c->arch_flags & SIL_FLAG_MOE) {
        st->moe_tmp = (float*)sil_os_alloc_aligned((size_t)d * sizeof(float), 64);
        st->moe_obs_prev = (float*)sil_os_alloc_aligned((size_t)d * sizeof(float), 64);
    }
    st->q      = (float*)sil_os_alloc_aligned((size_t)q_dim * sizeof(float), 64);
    st->k      = (float*)sil_os_alloc_aligned((size_t)kv_dim * sizeof(float), 64);
    st->v      = (float*)sil_os_alloc_aligned((size_t)kv_dim * sizeof(float), 64);
    st->v0_cur = (float*)sil_os_alloc_aligned((size_t)kv_dim * sizeof(float), 64);
    if (c->arch_flags & SIL_FLAG_ATTNRES) {
        st->ar_pool = (float*)sil_os_alloc_aligned((size_t)SIL_ATTNRES_MAX_SRC * (size_t)d * sizeof(float), 64);
        st->ar_p    = (float*)sil_os_alloc_aligned((size_t)d * sizeof(float), 64);
    }
    st->att    = (float*)sil_os_alloc_aligned((size_t)c->n_heads * (size_t)c->max_seq_len * sizeof(float), 64);
    st->logits = (float*)sil_os_alloc_aligned((size_t)c->vocab_size * sizeof(float), 64);

    st->px   = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)d * sizeof(float), 64);
    st->pxb  = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)d * sizeof(float), 64);
    st->pxb2 = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)q_dim * sizeof(float), 64);
    st->phb  = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)max_ff * sizeof(float), 64);
    st->phb2 = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)max_ff * sizeof(float), 64);
    st->pq   = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)q_dim * sizeof(float), 64);
    st->pk   = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)kv_dim * sizeof(float), 64);
    st->pv   = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)kv_dim * sizeof(float), 64);
    st->pv0  = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)kv_dim * sizeof(float), 64);
    if (c->arch_flags & SIL_FLAG_ATTNRES) {
        st->par_pool = (float*)sil_os_alloc_aligned((size_t)SIL_ATTNRES_MAX_SRC * (size_t)AVX2_PREFILL_K * (size_t)d * sizeof(float), 64);
        st->par_p    = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)d * sizeof(float), 64);
    }

    int32_t max_in = d;
    if (q_dim > max_in) max_in = q_dim;
    if (max_ff > max_in) max_in = max_ff;
    int32_t max_pcols = ((max_in + 79) / 80) * 80;
    int32_t max_ng = max_pcols / 5;
    st->t158_lut       = (float*)sil_os_alloc_aligned((size_t)max_ng * 256u * sizeof(float), 64);
    st->t158_lut_k     = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)max_ng * 256u * sizeof(float), 64);
    st->i8_lut_u8      = (uint8_t*)sil_os_alloc_aligned((size_t)(max_pcols / 2) * 16u, 64);
    st->i8_pair_scales = (float*)sil_os_alloc_aligned((size_t)(max_pcols / 4 + 16) * sizeof(float), 64);
    st->xq_i8          = (int8_t*)sil_os_alloc_aligned((size_t)max_pcols, 64);
    st->xq_scales      = (float*)sil_os_alloc_aligned((size_t)(max_pcols / 32 + 4) * sizeof(float), 64);
    st->xq_sums        = (int32_t*)sil_os_alloc_aligned((size_t)(max_pcols / 32 + 4) * sizeof(int32_t), 64);
    st->active_idx     = (int32_t*)sil_os_alloc_aligned((size_t)max_ff * sizeof(int32_t), 64);

    size_t kv_elems = (size_t)c->n_layers * (size_t)c->max_seq_len * (size_t)kv_dim;
    if (kv_type == SIL_KV_FP16) {
        st->k_cache_f16 = (uint16_t*)sil_os_alloc_aligned(kv_elems * sizeof(uint16_t), 64);
        st->v_cache_f16 = (uint16_t*)sil_os_alloc_aligned(kv_elems * sizeof(uint16_t), 64);
    } else if (kv_type == SIL_KV_INT8) {
        size_t s_elems = (size_t)c->n_layers * (size_t)c->max_seq_len * (size_t)c->n_kv_heads;
        st->k_cache_i8 = (int8_t*)sil_os_alloc_aligned(kv_elems, 64);
        st->v_cache_i8 = (int8_t*)sil_os_alloc_aligned(kv_elems, 64);
        st->k_scales   = (float*)sil_os_alloc_aligned(s_elems * sizeof(float), 64);
        st->v_scales   = (float*)sil_os_alloc_aligned(s_elems * sizeof(float), 64);
    } else {
        st->k_cache = (float*)sil_os_alloc_aligned(kv_elems * sizeof(float), 64);
        st->v_cache = (float*)sil_os_alloc_aligned(kv_elems * sizeof(float), 64);
    }

    int32_t half_hd = c->head_dim / 2;
    st->rope_cos = (float*)sil_os_alloc_aligned((size_t)c->max_seq_len * (size_t)half_hd * sizeof(float), 64);
    st->rope_sin = (float*)sil_os_alloc_aligned((size_t)c->max_seq_len * (size_t)half_hd * sizeof(float), 64);
    sil_layer_rope_build_tables(st->rope_cos, st->rope_sin, c->max_seq_len, c->head_dim, c->rope_theta);

    /* Pre-pack T158 matrices for 256-bit vpshufb INT8 + sparse W2^T */
    st->lpack = (Avx2LayerPack*)calloc((size_t)c->n_layers, sizeof(Avx2LayerPack));
    if (st->lpack && c->quant_type == SIL_QUANT_T158) {
        for (int32_t l = 0; l < c->n_layers; l++) {
            const SilLayer* L = &m->layers[l];
            Avx2LayerPack* P = &st->lpack[l];
            if (st->fast_vnni) {
                avx2_pack_t158_32(&L->wq, &P->wq);
                avx2_pack_t158_32(&L->wk, &P->wk);
                avx2_pack_t158_32(&L->wv, &P->wv);
                avx2_pack_t158_32(&L->wo, &P->wo);
                if (L->w1.rows > 0) {
                    avx2_pack_t158_32(&L->w1, &P->w1);
                    avx2_pack_t158_32(&L->w3, &P->w3);
                    avx2_pack_t158_32(&L->w2, &P->w2);
                }
                if (L->is_moe) {
                    int32_t E = m->moe.n_experts;
                    P->ew1 = (T158Packed32*)calloc((size_t)E, sizeof(T158Packed32));
                    P->ew3 = (T158Packed32*)calloc((size_t)E, sizeof(T158Packed32));
                    P->ew2 = (T158Packed32*)calloc((size_t)E, sizeof(T158Packed32));
                    if (P->ew1 && P->ew3 && P->ew2) {
                        for (int32_t e = 0; e < E; e++) {
                            avx2_pack_t158_32(&L->exp_w1[e], &P->ew1[e]);
                            avx2_pack_t158_32(&L->exp_w3[e], &P->ew3[e]);
                            avx2_pack_t158_32(&L->exp_w2[e], &P->ew2[e]);
                        }
                    }
                }
            }
            if (!L->is_moe && !(c->arch_flags & SIL_FLAG_SILU) && L->w2.rows > 0 && (size_t)d * (size_t)L->w2.cols <= (64u * 1024u * 1024u)) {
                avx2_pack_t158_sparse_col(&L->w2, &P->w2_col);
            }
        }
        if (st->fast_vnni) {
            avx2_pack_t158_32(&m->lm_head, &st->lm_head_pack);
        }
    }

    for (int i = 0; i < st->num_threads; i++) {
        st->workers[i].st = st;
        st->workers[i].tid = i;
    }
    if (st->num_threads > 1) {
#if defined(_WIN32) && !defined(SIL_XBOX_UWP)
        st->orig_main_aff = SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1ULL << st->pin_cpus[0]);
#elif defined(__linux__) && defined(_GNU_SOURCE) && !defined(SIL_SINGLE_THREAD)
        CPU_ZERO(&st->orig_main_aff);
        if (pthread_getaffinity_np(pthread_self(), sizeof(st->orig_main_aff), &st->orig_main_aff) == 0) {
            st->has_orig_aff = 1;
        }
        sil_thread_pin_current(st->pin_cpus[0]);
#endif
    }
    for (int i = 1; i < st->num_threads; i++) {
        st->workers[i].handle = sil_thread_create(avx2_worker_entry, &st->workers[i]);
        if (i < n_avail) sil_thread_pin_and_boost(st->workers[i].handle, st->pin_cpus[i]);
    }
    return st;
}

SilAvx2State* avx2_state_create(const SilModel* m, int num_threads) {
    return avx2_state_create_opts(m, num_threads, 0, SIL_KV_FP32);
}

void avx2_state_free(SilAvx2State* st) {
    if (!st) return;
    if (st->num_threads > 1) {
        st->task_kind = (int32_t)TASK_STOP;
        sil_mem_barrier();
        sil_atomic_inc(&st->task_gen);
        for (int i = 1; i < st->num_threads; i++) {
            sil_thread_join(st->workers[i].handle);
        }
#if defined(_WIN32) && !defined(SIL_XBOX_UWP)
        if (st->orig_main_aff != 0) SetThreadAffinityMask(GetCurrentThread(), st->orig_main_aff);
#elif defined(__linux__) && defined(_GNU_SOURCE) && !defined(SIL_SINGLE_THREAD)
        if (st->has_orig_aff) pthread_setaffinity_np(pthread_self(), sizeof(st->orig_main_aff), &st->orig_main_aff);
#endif
    }
    if (st->lpack) {
        for (int32_t l = 0; l < st->m->cfg.n_layers; l++) {
            avx2_free_t158_32(&st->lpack[l].wq);
            avx2_free_t158_32(&st->lpack[l].wk);
            avx2_free_t158_32(&st->lpack[l].wv);
            avx2_free_t158_32(&st->lpack[l].wo);
            avx2_free_t158_32(&st->lpack[l].w1);
            avx2_free_t158_32(&st->lpack[l].w3);
            avx2_free_t158_32(&st->lpack[l].w2);
            avx2_free_t158_sparse_col(&st->lpack[l].w2_col);
            if (st->m->layers[l].is_moe) {
                int32_t E = st->m->moe.n_experts;
                if (st->lpack[l].ew1) { for (int32_t e = 0; e < E; e++) avx2_free_t158_32(&st->lpack[l].ew1[e]); free(st->lpack[l].ew1); }
                if (st->lpack[l].ew3) { for (int32_t e = 0; e < E; e++) avx2_free_t158_32(&st->lpack[l].ew3[e]); free(st->lpack[l].ew3); }
                if (st->lpack[l].ew2) { for (int32_t e = 0; e < E; e++) avx2_free_t158_32(&st->lpack[l].ew2[e]); free(st->lpack[l].ew2); }
            }
        }
        free(st->lpack);
    }
    avx2_free_t158_32(&st->lm_head_pack);
    sil_os_free_aligned(st->rope_cos);
    sil_os_free_aligned(st->rope_sin);
    sil_os_free_aligned(st->x);
    sil_os_free_aligned(st->xb);
    sil_os_free_aligned(st->xb2);
    sil_os_free_aligned(st->hb);
    sil_os_free_aligned(st->hb2);
    sil_os_free_aligned(st->q);
    sil_os_free_aligned(st->k);
    sil_os_free_aligned(st->v);
    sil_os_free_aligned(st->v0_cur);
    sil_os_free_aligned(st->ar_pool);
    sil_os_free_aligned(st->ar_p);
    sil_os_free_aligned(st->moe_tmp);
    sil_os_free_aligned(st->moe_obs_prev);
    sil_os_free_aligned(st->att);
    sil_os_free_aligned(st->logits);
    sil_os_free_aligned(st->px);
    sil_os_free_aligned(st->pxb);
    sil_os_free_aligned(st->pxb2);
    sil_os_free_aligned(st->phb);
    sil_os_free_aligned(st->phb2);
    sil_os_free_aligned(st->pq);
    sil_os_free_aligned(st->pk);
    sil_os_free_aligned(st->pv);
    sil_os_free_aligned(st->pv0);
    sil_os_free_aligned(st->par_pool);
    sil_os_free_aligned(st->par_p);
    sil_os_free_aligned(st->t158_lut);
    sil_os_free_aligned(st->t158_lut_k);
    sil_os_free_aligned(st->i8_lut_u8);
    sil_os_free_aligned(st->i8_pair_scales);
    sil_os_free_aligned(st->xq_i8);
    sil_os_free_aligned(st->xq_scales);
    sil_os_free_aligned(st->xq_sums);
    sil_os_free_aligned(st->active_idx);
    sil_os_free_aligned(st->k_cache);
    sil_os_free_aligned(st->v_cache);
    sil_os_free_aligned(st->k_cache_f16);
    sil_os_free_aligned(st->v_cache_f16);
    sil_os_free_aligned(st->k_cache_i8);
    sil_os_free_aligned(st->v_cache_i8);
    sil_os_free_aligned(st->k_scales);
    sil_os_free_aligned(st->v_scales);
    sil_sieve_rt_free(st->sieve_kv);
    sil_os_free_aligned(st);
}

void avx2_state_reset_kv(SilAvx2State* st) {
    if (!st) return;
    const SilConfig* c = &st->m->cfg;
    size_t kv_elems = (size_t)c->n_layers * (size_t)c->max_seq_len * (size_t)(c->n_kv_heads * c->head_dim);
    if (st->k_cache) { memset(st->k_cache, 0, kv_elems * sizeof(float)); memset(st->v_cache, 0, kv_elems * sizeof(float)); }
    if (st->k_cache_f16) { memset(st->k_cache_f16, 0, kv_elems * sizeof(uint16_t)); memset(st->v_cache_f16, 0, kv_elems * sizeof(uint16_t)); }
    if (st->k_cache_i8) {
        size_t s_elems = (size_t)c->n_layers * (size_t)c->max_seq_len * (size_t)c->n_kv_heads;
        memset(st->k_cache_i8, 0, kv_elems); memset(st->v_cache_i8, 0, kv_elems);
        memset(st->k_scales, 0, s_elems * sizeof(float)); memset(st->v_scales, 0, s_elems * sizeof(float));
    }
    sil_sieve_rt_reset(st->sieve_kv);
    st->ffn_zero_count = 0;
    st->ffn_total_count = 0;
}

int avx2_state_save_kv(const SilAvx2State* st, const char* path, int32_t n_tokens, uint64_t prefix_hash) {
    if (!st) return -1;
    const void* kb = (st->kv_type == SIL_KV_FP16) ? (const void*)st->k_cache_f16
                   : (st->kv_type == SIL_KV_INT8) ? (const void*)st->k_cache_i8 : (const void*)st->k_cache;
    const void* vb = (st->kv_type == SIL_KV_FP16) ? (const void*)st->v_cache_f16
                   : (st->kv_type == SIL_KV_INT8) ? (const void*)st->v_cache_i8 : (const void*)st->v_cache;
    return sil_kv_snapshot_write(path, &st->m->cfg, st->kv_type, n_tokens, prefix_hash,
                                 kb, vb, st->k_scales, st->v_scales);
}

int avx2_state_load_kv(SilAvx2State* st, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash) {
    if (!st) return -1;
    avx2_state_reset_kv(st);
    void* kb = (st->kv_type == SIL_KV_FP16) ? (void*)st->k_cache_f16
             : (st->kv_type == SIL_KV_INT8) ? (void*)st->k_cache_i8 : (void*)st->k_cache;
    void* vb = (st->kv_type == SIL_KV_FP16) ? (void*)st->v_cache_f16
             : (st->kv_type == SIL_KV_INT8) ? (void*)st->v_cache_i8 : (void*)st->v_cache;
    return sil_kv_snapshot_read(path, &st->m->cfg, st->kv_type, out_n_tokens, out_prefix_hash,
                                kb, vb, st->k_scales, st->v_scales);
}

void avx2_set_moe_observer(SilAvx2State* st, const SilMoeObserver* obs) {
    if (st) st->moe_obs = obs;
}

void avx2_set_attn_observer(SilAvx2State* st, const SilAttnObserver* obs) {
    if (st) st->attn_obs = obs;
}

int avx2_set_sieve_kv(SilAvx2State* st, int budget, int recent_win, int n_clusters,
                      float imp_temp, int dense_layers, int use_iso) {
    if (!st) return -1;
    sil_sieve_rt_free(st->sieve_kv);
    st->sieve_kv = NULL;
    if (budget <= 0) return 0;
    st->sieve_kv = sil_sieve_rt_create(&st->m->cfg, budget, recent_win, n_clusters,
                                       imp_temp, dense_layers, use_iso);
    return st->sieve_kv ? 0 : -1;
}

double avx2_get_ffn_sparsity(const SilAvx2State* st) {
    if (!st || st->ffn_total_count == 0) return 0.0;
    return 100.0 * (double)st->ffn_zero_count / (double)st->ffn_total_count;
}

/* ---------------- Forward Pass ---------------- */


#endif /* SIL_HAVE_X86_AVX2 */
