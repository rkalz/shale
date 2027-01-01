#include "backends/cpu/cpu_avx2_internal.h"

#if SIL_HAVE_X86_AVX2

void avx2_rmsnorm(float* o, const float* x, const float* w, int32_t n, float eps) {
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(xv, xv, acc);
    }
    float ss = hsum256_ps(acc);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 inv_v = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 ov = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), inv_v), _mm256_loadu_ps(w + i));
        _mm256_storeu_ps(o + i, ov);
    }
    for (; i < n; i++) o[i] = x[i] * inv * w[i];
}

void avx2_residual_add(float* x, const float* delta, int32_t n) {
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(delta + i)));
    }
    for (; i < n; i++) x[i] += delta[i];
}

void avx2_attn_head(SilAvx2State* st, int32_t l, int32_t pos, int32_t h) {
    const SilConfig* c = &st->m->cfg;
    int32_t hd = c->head_dim;
    int32_t kv_dim = c->n_kv_heads * hd;
    int32_t kv_mul = c->n_heads / c->n_kv_heads;
    int32_t kvh = h / kv_mul;
    float inv_sqrt_hd = 1.0f / sqrtf((float)hd);
    size_t layer_off = (size_t)l * (size_t)c->max_seq_len * (size_t)kv_dim;
    const float* qh = st->q + (size_t)h * (size_t)hd;
    float* ah = st->att + (size_t)h * (size_t)c->max_seq_len;
    int32_t sel_stack[512];
    int32_t* sel_buf = (c->max_seq_len <= 512) ? sel_stack : (int32_t*)malloc((size_t)(pos + 1) * sizeof(int32_t));
    int sel_cap = (c->max_seq_len <= 512) ? 512 : (pos + 1);
    int n_sel = (st->sieve_kv && sel_buf)
        ? sil_sieve_rt_select_keys(st->sieve_kv, l, kvh, qh, pos, sel_buf, sel_cap)
        : 0;
    int n_att = (n_sel > 0) ? n_sel : (pos + 1);
    float max_s = -1e30f;

    for (int32_t ii = 0; ii < n_att; ii++) {
        int32_t t = (n_sel > 0) ? sel_buf[ii] : ii;
        size_t toff = layer_off + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
        float dot = 0.0f;
        if (st->kv_type == SIL_KV_FP16) {
            const uint16_t* kh = st->k_cache_f16 + toff;
            __m256 acc = _mm256_setzero_ps();
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(kh + i)));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), kv, acc);
            }
            dot = hsum256_ps(acc);
            for (; i < hd; i++) dot += qh[i] * f16_to_f32_fast(kh[i]);
            dot *= inv_sqrt_hd;
        } else if (st->kv_type == SIL_KV_INT8) {
            const int8_t* kh = st->k_cache_i8 + toff;
            float ks = st->k_scales[((size_t)l * (size_t)c->max_seq_len + (size_t)t) * (size_t)c->n_kv_heads + (size_t)kvh];
            __m256 acc = _mm256_setzero_ps();
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                __m256 kv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kh + i))));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), kv, acc);
            }
            dot = hsum256_ps(acc);
            for (; i < hd; i++) dot += qh[i] * (float)kh[i];
            dot *= ks * inv_sqrt_hd;
        } else {
            const float* kh = st->k_cache + toff;
            __m256 acc = _mm256_setzero_ps();
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), _mm256_loadu_ps(kh + i), acc);
            }
            dot = hsum256_ps(acc);
            for (; i < hd; i++) dot += qh[i] * kh[i];
            dot *= inv_sqrt_hd;
        }
        ah[ii] = dot;
        if (dot > max_s) max_s = dot;
    }

    float sum_e = 0.0f;
    for (int32_t ii = 0; ii < n_att; ii++) {
        float e = expf(ah[ii] - max_s);
        ah[ii] = e;
        sum_e += e;
    }
    float inv_e = 1.0f / sum_e;
    for (int32_t ii = 0; ii < n_att; ii++) ah[ii] *= inv_e;

    float* oh = st->xb2 + (size_t)h * (size_t)hd;
    memset(oh, 0, (size_t)hd * sizeof(float));
    for (int32_t ii = 0; ii < n_att; ii++) {
        int32_t t = (n_sel > 0) ? sel_buf[ii] : ii;
        float a = ah[ii];
        size_t toff = layer_off + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
        if (st->kv_type == SIL_KV_FP16) {
            const uint16_t* vh = st->v_cache_f16 + toff;
            __m256 av = _mm256_set1_ps(a);
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(vh + i)));
                _mm256_storeu_ps(oh + i, _mm256_fmadd_ps(av, vv, _mm256_loadu_ps(oh + i)));
            }
            for (; i < hd; i++) oh[i] += a * f16_to_f32_fast(vh[i]);
        } else if (st->kv_type == SIL_KV_INT8) {
            const int8_t* vh = st->v_cache_i8 + toff;
            float av_s = a * st->v_scales[((size_t)l * (size_t)c->max_seq_len + (size_t)t) * (size_t)c->n_kv_heads + (size_t)kvh];
            __m256 av = _mm256_set1_ps(av_s);
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                __m256 vv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(vh + i))));
                _mm256_storeu_ps(oh + i, _mm256_fmadd_ps(av, vv, _mm256_loadu_ps(oh + i)));
            }
            for (; i < hd; i++) oh[i] += av_s * (float)vh[i];
        } else {
            const float* vh = st->v_cache + toff;
            __m256 av = _mm256_set1_ps(a);
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                _mm256_storeu_ps(oh + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(vh + i), _mm256_loadu_ps(oh + i)));
            }
            for (; i < hd; i++) oh[i] += a * vh[i];
        }
    }
    if (sel_buf != sel_stack) free(sel_buf);
}

/* ---------------- Worker Thread Pool & Spin Barrier ---------------- */

static void run_task_slice(SilAvx2State* st, int tid) {
    int nt = st->num_threads;
    switch ((Avx2TaskKind)st->task_kind) {
        case TASK_GEMV: {
            int32_t rows = st->task_w->rows;
            if (nt <= 1) {
                avx2_dispatch_gemv_range(st, st->task_w, st->task_pw, st->task_x, st->task_y, 0, rows);
            } else if (!st->use_work_stealing) {
                int32_t chunk = (st->fast_vnni && st->task_w->quant_type == SIL_QUANT_T158)
                    ? ((((rows + nt - 1) / nt) + 31) & ~31)
                    : ((rows + nt - 1) / nt);
                int32_t r0 = tid * chunk;
                int32_t r1 = r0 + chunk;
                if (r1 > rows) r1 = rows;
                avx2_dispatch_gemv_range(st, st->task_w, st->task_pw, st->task_x, st->task_y, r0, r1);
            } else {
                int32_t blk = (st->fast_vnni && st->task_w->quant_type == SIL_QUANT_T158) ? 32 :
                              ((rows < nt * 32) ? 16 : 32);
                for (;;) {
                    int32_t r0 = sil_atomic_fetch_add(&st->task_next, blk);
                    if (r0 >= rows) break;
                    int32_t r1 = r0 + blk;
                    if (r1 > rows) r1 = rows;
                    avx2_dispatch_gemv_range(st, st->task_w, st->task_pw, st->task_x, st->task_y, r0, r1);
                }
            }
            break;
        }
        case TASK_GEMV_QKV: {
            int32_t rq = st->task_w->rows;
            int32_t rk = st->task_w2->rows;
            int32_t rv = st->task_w3->rows;
            if (nt <= 1) {
                avx2_dispatch_gemv_range(st, st->task_w,  st->task_pw,  st->task_x, st->task_y,  0, rq);
                avx2_dispatch_gemv_range(st, st->task_w2, st->task_pw2, st->task_x, st->task_y2, 0, rk);
                avx2_dispatch_gemv_range(st, st->task_w3, st->task_pw3, st->task_x, st->task_y3, 0, rv);
            } else if (!st->use_work_stealing) {
                int32_t qc = (rq + nt - 1) / nt;
                if (st->fast_vnni && st->task_w->quant_type == SIL_QUANT_T158) qc = (qc + 31) & ~31;
                int32_t qr0 = tid * qc, qr1 = qr0 + qc; if (qr1 > rq) qr1 = rq;
                avx2_dispatch_gemv_range(st, st->task_w, st->task_pw, st->task_x, st->task_y, qr0, qr1);

                int32_t kc = (rk + nt - 1) / nt;
                if (st->fast_vnni && st->task_w2->quant_type == SIL_QUANT_T158) kc = (kc + 31) & ~31;
                int32_t kr0 = tid * kc, kr1 = kr0 + kc; if (kr1 > rk) kr1 = rk;
                avx2_dispatch_gemv_range(st, st->task_w2, st->task_pw2, st->task_x, st->task_y2, kr0, kr1);

                int32_t vc = (rv + nt - 1) / nt;
                if (st->fast_vnni && st->task_w3->quant_type == SIL_QUANT_T158) vc = (vc + 31) & ~31;
                int32_t vr0 = tid * vc, vr1 = vr0 + vc; if (vr1 > rv) vr1 = rv;
                avx2_dispatch_gemv_range(st, st->task_w3, st->task_pw3, st->task_x, st->task_y3, vr0, vr1);
            } else {
                int32_t nq = (rq + 31) / 32;
                int32_t nk = (rk + 31) / 32;
                int32_t nv = (rv + 31) / 32;
                int32_t ntot = nq + nk + nv;
                for (;;) {
                    int32_t cid = sil_atomic_fetch_add(&st->task_next, 1);
                    if (cid >= ntot) break;
                    if (cid < nq) {
                        int32_t r0 = cid * 32, r1 = r0 + 32; if (r1 > rq) r1 = rq;
                        avx2_dispatch_gemv_range(st, st->task_w, st->task_pw, st->task_x, st->task_y, r0, r1);
                    } else if (cid < nq + nk) {
                        int32_t r0 = (cid - nq) * 32, r1 = r0 + 32; if (r1 > rk) r1 = rk;
                        avx2_dispatch_gemv_range(st, st->task_w2, st->task_pw2, st->task_x, st->task_y2, r0, r1);
                    } else {
                        int32_t r0 = (cid - nq - nk) * 32, r1 = r0 + 32; if (r1 > rv) r1 = rv;
                        avx2_dispatch_gemv_range(st, st->task_w3, st->task_pw3, st->task_x, st->task_y3, r0, r1);
                    }
                }
            }
            break;
        }
        case TASK_ATTN: {
            int32_t nh = st->m->cfg.n_heads;
            for (int32_t h = tid; h < nh; h += nt) {
                avx2_attn_head(st, st->task_layer, st->task_pos, h);
            }
            break;
        }
        case TASK_FFN_RELU2_W3: {
            int32_t d_ff = st->task_w->rows;
            uint64_t zeros = 0;
            const SilMatrix* w3 = st->task_w;
            const T158Packed32* pw3 = st->task_pw;
            int32_t static_chunk = (d_ff + nt - 1) / nt;
            int32_t once = 0;
            for (;;) {
                int32_t r0, r1;
                if (!st->use_work_stealing) {
                    if (once) break;
                    once = 1;
                    r0 = tid * static_chunk;
                    r1 = r0 + static_chunk;
                    if (r1 > d_ff) r1 = d_ff;
                } else {
                    r0 = sil_atomic_fetch_add(&st->task_next, 32);
                    if (r0 >= d_ff) break;
                    r1 = r0 + 32;
                    if (r1 > d_ff) r1 = d_ff;
                }
                for (int32_t r = r0; r < r1; r++) {
                    float g = st->hb[r];
                    if (g <= 0.0f) {
                        st->hb[r] = 0.0f;
                        zeros++;
                    } else {
                        float u = 0.0f;
                        if (w3->quant_type == SIL_QUANT_FP32) {
                            u = gemv_fp32_row(w3->f32 + (size_t)r * w3->cols, st->xb, w3->cols);
                        } else if (w3->quant_type == SIL_QUANT_Q4_0) {
                            u = st->fast_vnni
                                ? gemv_q4_0_row_vnni(w3, st->xq_i8, st->xq_scales, st->xq_sums, r)
                                : gemv_q4_0_row_f32(w3, st->xb, r);
                        } else if (st->fast_vnni && pw3 && pw3->data) {
                            /* Fast sparse active-row dot product using the already-built INT8 pair LUT */
                            int32_t rb = r >> 5;
                            int32_t rl = r & 31;
                            int32_t npb = pw3->n_pbytes;
                            const uint8_t* blk = pw3->data + (size_t)rb * (size_t)npb * 32u;
                            float acc = 0.0f;
                            int32_t n_grps = (npb + AVX2_VPSHUFB_GRP_PB - 1) / AVX2_VPSHUFB_GRP_PB;
                            for (int32_t gg = 0; gg < n_grps; gg++) {
                                int32_t pb0 = gg * AVX2_VPSHUFB_GRP_PB;
                                int32_t pb1 = pb0 + AVX2_VPSHUFB_GRP_PB;
                                if (pb1 > npb) pb1 = npb;
                                int32_t isum = 0;
                                for (int32_t pb = pb0; pb < pb1; pb++) {
                                    uint8_t byte = blk[(size_t)pb * 32u + (size_t)rl];
                                    isum += (int32_t)st->i8_lut_u8[((size_t)pb * 2u + 0u) * 16u + (byte & 0x0Fu)];
                                    isum += (int32_t)st->i8_lut_u8[((size_t)pb * 2u + 1u) * 16u + (byte >> 4)];
                                }
                                isum -= (pb1 - pb0) * 2 * 63;
                                acc += (float)isum * st->i8_pair_scales[gg];
                            }
                            u = acc * pw3->row_scales[(size_t)rb * 32u + (size_t)rl];
                        } else {
                            int32_t ng = w3->padded_cols / 5;
                            const uint8_t* qr = w3->qs + (size_t)r * (size_t)ng;
                            float s = 0.0f;
                            for (int32_t gg = 0; gg < ng; gg++) s += st->t158_lut[(size_t)gg * 256u + qr[gg]];
                            u = s * f16_to_f32_fast(w3->scales[r]);
                        }
                        st->hb[r] = (g * g) * u;
                    }
                }
            }
            st->worker_zeros[tid] = zeros;
            break;
        }
        case TASK_GEMM_K: {
            int32_t K = st->task_k;
            int32_t rows = st->task_w->rows;
            int32_t chunk = (rows + nt - 1) / nt;
            int32_t r0 = tid * chunk, r1 = r0 + chunk;
            if (r1 > rows) r1 = rows;
            const SilMatrix* w = st->task_w;
            for (int32_t r = r0; r < r1; r++) {
                if (w->quant_type == SIL_QUANT_FP32) {
                    const float* wr = w->f32 + (size_t)r * w->cols;
                    for (int32_t kk = 0; kk < K; kk++) {
                        st->task_y[(size_t)kk * st->task_stride_y + r] =
                            gemv_fp32_row(wr, st->task_x + (size_t)kk * st->task_stride_x, w->cols);
                    }
                } else if (w->quant_type == SIL_QUANT_Q4_0) {
                    for (int32_t kk = 0; kk < K; kk++) {
                        st->task_y[(size_t)kk * st->task_stride_y + r] =
                            gemv_q4_0_row_f32(w, st->task_x + (size_t)kk * st->task_stride_x, r);
                    }
                } else {
                    int32_t ng = w->padded_cols / 5;
                    const uint8_t* qr = w->qs + (size_t)r * (size_t)ng;
                    float sc = f16_to_f32_fast(w->scales[r]);
                    float acc[AVX2_PREFILL_K] = {0};
                    size_t lut_stride = (size_t)ng * 256u;
                    for (int32_t g = 0; g < ng; g++) {
                        uint8_t idx = qr[g];
                        size_t goff = (size_t)g * 256u + idx;
                        for (int32_t kk = 0; kk < K; kk++) {
                            acc[kk] += st->t158_lut_k[(size_t)kk * lut_stride + goff];
                        }
                    }
                    for (int32_t kk = 0; kk < K; kk++) {
                        st->task_y[(size_t)kk * st->task_stride_y + r] = acc[kk] * sc;
                    }
                }
            }
            break;
        }
        default: break;
    }
}

SilThreadRet SIL_THREAD_CALL avx2_worker_entry(void* arg) {
    Avx2Worker* wk = (Avx2Worker*)arg;
    SilAvx2State* st = wk->st;
    int32_t my_gen = 0;
    for (;;) {
        int32_t g;
        uint32_t spins = 0;
        while ((g = sil_atomic_load(&st->task_gen)) == my_gen) {
            sil_cpu_pause();
            if (++spins >= 65536u && (spins & 1023u) == 0u) sil_thread_yield();
        }
        my_gen = g;
        if (st->task_kind == TASK_STOP) break;
        run_task_slice(st, wk->tid);
        sil_atomic_inc(&st->task_done);
    }
    return 0;
}

void avx2_dispatch_parallel(SilAvx2State* st, Avx2TaskKind kind) {
    st->task_kind = (int32_t)kind;
    if (st->num_threads <= 1) {
        run_task_slice(st, 0);
        return;
    }
    sil_atomic_store(&st->task_done, 0);
    sil_atomic_store(&st->task_next, 0);
    sil_mem_barrier();
    sil_atomic_inc(&st->task_gen);
    run_task_slice(st, 0);
    int32_t need = st->num_threads - 1;
    uint32_t spins = 0;
    while (sil_atomic_load(&st->task_done) < need) {
        sil_cpu_pause();
        if (++spins >= 65536u && (spins & 1023u) == 0u) sil_thread_yield();
    }
}

void avx2_prepare_input_scratch(SilAvx2State* st, const SilMatrix* w, const float* x) {
    if (w->quant_type == SIL_QUANT_T158) {
        if (st->fast_vnni) {
            avx2_build_t158_lut_u8(x, w->cols, w->padded_cols, st->i8_lut_u8, st->i8_pair_scales);
        } else {
            avx2_build_t158_lut_f32(x, w->cols, st->t158_lut);
        }
    } else if (w->quant_type == SIL_QUANT_Q4_0 && st->fast_vnni) {
        avx2_quantize_x_i8_blocks(x, w->cols, w->padded_cols, st->xq_i8, st->xq_scales, st->xq_sums);
    }
}

void avx2_run_gemv(SilAvx2State* st, const SilMatrix* w, const T158Packed32* pw, const float* x, float* y) {
    if (w->quant_type == SIL_QUANT_T158 && !(st->fast_vnni && pw && pw->data)) {
        avx2_build_t158_lut_f32(x, w->cols, st->t158_lut);
    } else {
        avx2_prepare_input_scratch(st, w, x);
    }
    st->task_w = w;
    st->task_pw = pw;
    st->task_x = x;
    st->task_y = y;
    avx2_dispatch_parallel(st, TASK_GEMV);
}

/* ---------------- KV Store Helper ---------------- */

void avx2_kv_store(SilAvx2State* st, int32_t l, int32_t pos, const float* k, const float* v) {
    const SilConfig* c = &st->m->cfg;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    size_t slot_off = ((size_t)l * (size_t)c->max_seq_len + (size_t)pos) * (size_t)kv_dim;
    if (st->kv_type == SIL_KV_FP16) {
        uint16_t* kd = st->k_cache_f16 + slot_off;
        uint16_t* vd = st->v_cache_f16 + slot_off;
        int32_t i = 0;
        for (; i + 8 <= kv_dim; i += 8) {
            _mm_storeu_si128((__m128i*)(kd + i), _mm256_cvtps_ph(_mm256_loadu_ps(k + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm_storeu_si128((__m128i*)(vd + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        for (; i < kv_dim; i++) {
            kd[i] = f32_to_f16_fast(k[i]);
            vd[i] = f32_to_f16_fast(v[i]);
        }
    } else if (st->kv_type == SIL_KV_INT8) {
        size_t s_off = ((size_t)l * (size_t)c->max_seq_len + (size_t)pos) * (size_t)c->n_kv_heads;
        sil_layer_kv_quant_i8(k, c->n_kv_heads, c->head_dim, st->k_cache_i8 + slot_off, st->k_scales + s_off);
        sil_layer_kv_quant_i8(v, c->n_kv_heads, c->head_dim, st->v_cache_i8 + slot_off, st->v_scales + s_off);
    } else {
        memcpy(st->k_cache + slot_off, k, (size_t)kv_dim * sizeof(float));
        memcpy(st->v_cache + slot_off, v, (size_t)kv_dim * sizeof(float));
    }
}

/* ---------------- Public Lifecycle ---------------- */


#endif /* SIL_HAVE_X86_AVX2 */
