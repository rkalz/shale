/* Shale WebAssembly inference engine entrypoints (freestanding wasm32, no libc, no Emscripten).
 * Build: scripts/web/build_wasm.sh   (clang --target=wasm32 -msimd128 + wasm-ld)
 */
#include "wasm_internal.h"

static int32_t clamp_pos(int32_t pos) {
    if (pos < 0) pos = 0;
    if (pos >= g_cfg.max_seq_len) pos = g_cfg.max_seq_len - 1;
    return pos;
}

EXPORT void shale_embed(int32_t token) {
    const Cfg* c = &g_cfg;
    if (!g_has_emb || !g_tok_emb) return;
    if (token < 0 || token >= c->vocab_size) token = 0;
    wasm_copyf(g_x, g_tok_emb + (size_t)token * c->d_model, (size_t)c->d_model);
}

/* Run transformer layers [l0, l1) on the residual stream in shale_x_ptr(). */
EXPORT int32_t shale_layers(int32_t pos, int32_t l0, int32_t l1) {
    const Cfg* c = &g_cfg;
    if (l0 < g_first_layer || l1 > g_last_layer || l0 > l1) return -1;
    wasm_pool_enter();
    pos = clamp_pos(pos);
    int32_t d = c->d_model, hd = c->head_dim;
    int32_t kvdim = c->n_kv_heads * hd;
    int32_t half = hd / 2;
    const float* rc = g_rcos + (size_t)pos * half;
    const float* rs = g_rsin + (size_t)pos * half;

    for (int32_t l = l0; l < l1; l++) {
        const Layer* L = &g_layers[l];
        wasm_rmsnorm(g_xb, g_x, L->rms_att, d, c->rms_eps);
        wasm_gemv_qkv(L, g_xb, g_q, g_k, g_v);
        wasm_rope(g_q, c->n_heads, hd, rc, rs);
        wasm_rope(g_k, c->n_kv_heads, hd, rc, rs);
        if (c->arch_flags & FLAG_QKNORM) {
            wasm_qknorm(g_q, c->n_heads, hd, c->rms_eps);
            wasm_qknorm(g_k, c->n_kv_heads, hd, c->rms_eps);
        }
        if (c->arch_flags & FLAG_VRES) {
            if (l == 0) wasm_copyf(g_v0, g_v, (size_t)kvdim);
            else {
#ifdef __wasm_simd128__
                v128_t half_v = wasm_f32x4_splat(0.5f);
                int32_t i = 0;
                for (; i + 3 < kvdim; i += 4) {
                    wasm_v128_store(g_v + i, wasm_f32x4_mul(half_v, wasm_f32x4_add(wasm_v128_load(g_v + i), wasm_v128_load(g_v0 + i))));
                }
                for (; i < kvdim; i++) g_v[i] = 0.5f * (g_v[i] + g_v0[i]);
#else
                for (int32_t i = 0; i < kvdim; i++) g_v[i] = 0.5f * (g_v[i] + g_v0[i]);
#endif
            }
        }
        size_t layer_off = (size_t)(l - g_first_layer) * c->max_seq_len * kvdim;
        wasm_copyf(g_kc + layer_off + (size_t)pos * kvdim, g_k, (size_t)kvdim);
        wasm_copyf(g_vc + layer_off + (size_t)pos * kvdim, g_v, (size_t)kvdim);

        wasm_attention_eval(pos, layer_off, g_q, g_xb2);
        if (c->use_subln) wasm_rmsnorm(g_xb2, g_xb2, L->rms_sub_att, c->n_heads * hd, c->rms_eps);
        wasm_gemv(&L->wo, g_xb2, g_xb);
        wasm_vec_add_inplace(g_x, g_xb, d);
        wasm_ffn(L);
    }
    wasm_pool_leave();
    return 0;
}

/* Final RMSNorm + lm_head (+ softcap); returns greedy argmax, logits at shale_logits_ptr(). */
EXPORT int32_t shale_head(void) {
    const Cfg* c = &g_cfg;
    if (!g_has_head || !g_rms_final) return -1;
    wasm_rmsnorm(g_xb, g_x, g_rms_final, c->d_model, c->rms_eps);
    wasm_gemv(&g_head, g_xb, g_logits);
    if (c->arch_flags & FLAG_SOFTCAP) {
        for (int32_t i = 0; i < c->vocab_size; i++) g_logits[i] = 30.0f * js_tanhf(g_logits[i] / 30.0f);
    }
    return wasm_argmax_f32(g_logits, c->vocab_size);
}

EXPORT int32_t shale_head_penalized(const int32_t* recent, int32_t n_recent, float rep_pen) {
    const Cfg* c = &g_cfg;
    if (!g_has_head || !g_rms_final) return -1;
    wasm_rmsnorm(g_xb, g_x, g_rms_final, c->d_model, c->rms_eps);
    wasm_gemv(&g_head, g_xb, g_logits);
    if (c->arch_flags & FLAG_SOFTCAP) {
        for (int32_t i = 0; i < c->vocab_size; i++) g_logits[i] = 30.0f * js_tanhf(g_logits[i] / 30.0f);
    }
    if (rep_pen > 1.0f && recent && n_recent > 0) {
        for (int32_t i = 0; i < n_recent; i++) {
            int32_t id = recent[i];
            if (id >= 0 && id < c->vocab_size) {
                float lv = g_logits[id];
                g_logits[id] = (lv > 0.0f) ? (lv / rep_pen) : (lv * rep_pen);
            }
        }
    }
    return wasm_argmax_f32(g_logits, c->vocab_size);
}

EXPORT int32_t shale_forward(int32_t token, int32_t pos) {
    if (!g_has_emb || !g_has_head) return -1;
    wasm_pool_enter();
    shale_embed(token);
    int32_t rc = shale_layers(pos, g_first_layer, g_last_layer);
    int32_t out = rc ? -1 : shale_head();
    wasm_pool_leave();
    return out;
}

EXPORT int32_t shale_forward_penalized(int32_t token, int32_t pos, const int32_t* recent, int32_t n_recent, float rep_pen) {
    if (!g_has_emb || !g_has_head) return -1;
    wasm_pool_enter();
    shale_embed(token);
    int32_t rc = shale_layers(pos, g_first_layer, g_last_layer);
    int32_t out = rc ? -1 : shale_head_penalized(recent, n_recent, rep_pen);
    wasm_pool_leave();
    return out;
}

/* Multi-token greedy decode burst: executes `steps` consecutive greedy tokens inside one WASM call. */
EXPORT int32_t shale_forward_burst(int32_t first_token, int32_t start_pos, int32_t steps, int32_t* out_tokens) {
    if (!g_has_emb || !g_has_head || !out_tokens || steps <= 0) return -1;
    if (start_pos < 0 || start_pos + steps > g_cfg.max_seq_len) return -1;
    wasm_pool_enter();
    int32_t tok = first_token;
    int32_t res = steps;
    for (int32_t s = 0; s < steps; s++) {
        tok = shale_forward(tok, start_pos + s);
        if (tok < 0) { res = -1; break; }
        out_tokens[s] = tok;
    }
    wasm_pool_leave();
    return res;
}

#ifdef __wasm_simd128__
/* Run layers [l0, l1) across `cnt` (1..PREFILL_B) consecutive tokens already loaded in `g_bx[0..cnt-1]`. */
static void run_layers_chunk_simd(int32_t start_pos, int32_t cnt, int32_t l0, int32_t l1,
                                  const float* v0_batch /* optional [cnt * kvdim] when l0 > 0 && VRES */) {
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model, hd = c->head_dim, qdim = c->n_heads * hd, kvdim = c->n_kv_heads * hd, ff = c->d_ff;
    int32_t half = hd / 2;
    int32_t vres = (c->arch_flags & FLAG_VRES) ? 1 : 0;

    for (int32_t l = l0; l < l1; l++) {
        const Layer* L = &g_layers[l];
        for (int32_t t = 0; t < cnt; t++) {
            wasm_rmsnorm(g_bxb + (size_t)t * d, g_bx + (size_t)t * d, L->rms_att, d, c->rms_eps);
        }
        wasm_gemm_batch(&L->wq, g_bxb, d, g_bq, qdim, cnt);
        wasm_gemm_batch(&L->wk, g_bxb, d, g_bk, kvdim, cnt);
        wasm_gemm_batch(&L->wv, g_bxb, d, g_bv, kvdim, cnt);

        size_t layer_off = (size_t)(l - g_first_layer) * c->max_seq_len * kvdim;
        for (int32_t t = 0; t < cnt; t++) {
            int32_t pos = clamp_pos(start_pos + t);
            const float* rc = g_rcos + (size_t)pos * half;
            const float* rs = g_rsin + (size_t)pos * half;
            float* qt = g_bq + (size_t)t * qdim;
            float* kt = g_bk + (size_t)t * kvdim;
            float* vt = g_bv + (size_t)t * kvdim;
            wasm_rope(qt, c->n_heads, hd, rc, rs);
            wasm_rope(kt, c->n_kv_heads, hd, rc, rs);
            if (c->arch_flags & FLAG_QKNORM) {
                wasm_qknorm(qt, c->n_heads, hd, c->rms_eps);
                wasm_qknorm(kt, c->n_kv_heads, hd, c->rms_eps);
            }
            if (vres) {
                float* v0t = v0_batch ? (float*)(v0_batch + (size_t)t * kvdim) : g_v0;
                if (l == 0) {
                    if (v0_batch) wasm_copyf(v0t, vt, (size_t)kvdim);
                    wasm_copyf(g_v0, vt, (size_t)kvdim);
                } else {
                    const float* v0src = v0_batch ? (v0_batch + (size_t)t * kvdim) : g_v0;
                    for (int32_t i = 0; i < kvdim; i++) vt[i] = 0.5f * (vt[i] + v0src[i]);
                }
            }
            wasm_copyf(g_kc + layer_off + (size_t)pos * kvdim, kt, (size_t)kvdim);
            wasm_copyf(g_vc + layer_off + (size_t)pos * kvdim, vt, (size_t)kvdim);
            float* xb2t = g_bxb2 + (size_t)t * qdim;
            wasm_attention_eval(pos, layer_off, qt, xb2t);
            if (c->use_subln) wasm_rmsnorm(xb2t, xb2t, L->rms_sub_att, qdim, c->rms_eps);
        }

        wasm_gemm_batch(&L->wo, g_bxb2, qdim, g_bxb, d, cnt);
        for (int32_t t = 0; t < cnt; t++) {
            wasm_vec_add_inplace(g_bx + (size_t)t * d, g_bxb + (size_t)t * d, d);
            wasm_rmsnorm(g_bxb + (size_t)t * d, g_bx + (size_t)t * d, L->rms_ffn, d, c->rms_eps);
        }

        if (c->arch_flags & FLAG_SILU) {
            wasm_gemm_batch(&L->w1, g_bxb, d, g_bhb, ff, cnt);
            wasm_gemm_batch(&L->w3, g_bxb, d, g_bhb2, ff, cnt);
            for (int32_t t = 0; t < cnt; t++) {
                float* hbt = g_bhb + (size_t)t * ff;
                const float* hb2t = g_bhb2 + (size_t)t * ff;
                for (int32_t i = 0; i < ff; i++) {
                    float g = hbt[i];
                    hbt[i] = (g / (1.0f + js_expf(-g))) * hb2t[i];
                }
                if (c->use_subln) wasm_rmsnorm(hbt, hbt, L->rms_sub_ffn, ff, c->rms_eps);
            }
            wasm_gemm_batch(&L->w2, g_bhb, ff, g_bxb, d, cnt);
            for (int32_t t = 0; t < cnt; t++) {
                wasm_vec_add_inplace(g_bx + (size_t)t * d, g_bxb + (size_t)t * d, d);
            }
        } else {
            wasm_gemm_batch(&L->w1, g_bxb, d, g_bhb, ff, cnt);
            for (int32_t t = 0; t < cnt; t++) {
                const float* xbt = g_bxb + (size_t)t * d;
                float* hbt = g_bhb + (size_t)t * ff;
                uint64_t zeros = 0;
                if (L->w3.qt == QUANT_T158) {
                    zeros = wasm_eval_t158_sparse_w3_lut(&L->w3, xbt, g_lut, hbt);
                } else if (L->w3.qt == QUANT_Q4_0) {
                    wasm_quantize_q4_act(xbt, d, L->w3.pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
                    for (int32_t r = 0; r < ff; r++) {
                        float g = hbt[r];
                        if (g <= 0.0f) { hbt[r] = 0.0f; zeros++; }
                        else hbt[r] = (g * g) * wasm_gemv_q4_single_row(&L->w3, g_q4_qxe, g_q4_qxo, g_q4_xsc, r);
                    }
                } else {
                    for (int32_t r = 0; r < ff; r++) {
                        float g = hbt[r];
                        if (g <= 0.0f) { hbt[r] = 0.0f; zeros++; }
                        else hbt[r] = (g * g) * wasm_gemv_row_fallback(&L->w3, xbt, g_lut, r);
                    }
                }
                g_ffn_zero += zeros;
                g_ffn_total += (uint64_t)ff;
                if (c->use_subln) wasm_rmsnorm(hbt, hbt, L->rms_sub_ffn, ff, c->rms_eps);
                wasm_ffn_down_w2(L, hbt, g_bxb + (size_t)t * d);
                wasm_vec_add_inplace(g_bx + (size_t)t * d, g_bxb + (size_t)t * d, d);
            }
        }
    }
    wasm_copyf(g_x, g_bx + (size_t)(cnt - 1) * d, (size_t)d);
}
#endif

static int32_t shale_prefill_inner(const int32_t* tokens, int32_t n, int32_t start) {
#ifdef __wasm_simd128__
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model, kvdim = c->n_kv_heads * c->head_dim;
    float v0_batch[PREFILL_B * 2048];
    int32_t use_v0_batch = ((c->arch_flags & FLAG_VRES) && kvdim <= 2048) ? 1 : 0;
    int32_t i = 0;
    for (; i + 1 < n; ) {
        if ((c->arch_flags & FLAG_VRES) && !use_v0_batch) break;
        int32_t cnt = (n - i >= PREFILL_B) ? PREFILL_B : (n - i);
        for (int32_t t = 0; t < cnt; t++) {
            int32_t tok = tokens[i + t];
            if (tok < 0 || tok >= c->vocab_size) tok = 0;
            wasm_copyf(g_bx + (size_t)t * d, g_tok_emb + (size_t)tok * d, (size_t)d);
        }
        run_layers_chunk_simd(start + i, cnt, g_first_layer, g_last_layer, use_v0_batch ? v0_batch : 0);
        if (use_v0_batch) wasm_copyf(g_v0, v0_batch + (size_t)(cnt - 1) * kvdim, (size_t)kvdim);
        i += cnt;
    }
    for (; i < n; i++) {
        shale_embed(tokens[i]);
        if (shale_layers(start + i, g_first_layer, g_last_layer)) return -1;
    }
    return 0;
#else
    for (int32_t i = 0; i < n; i++) {
        shale_embed(tokens[i]);
        if (shale_layers(start + i, g_first_layer, g_last_layer)) return -1;
    }
    return 0;
#endif
}

EXPORT int32_t shale_prefill(const int32_t* tokens, int32_t n, int32_t start) {
    if (!g_has_emb) return -1;
    if (start < 0 || start + n > g_cfg.max_seq_len) return -1;
    wasm_pool_enter();
    int32_t rc = shale_prefill_inner(tokens, n, start);
    wasm_pool_leave();
    return rc;
}

static int32_t shale_layers_batch_inner(int32_t start_pos, int32_t count, int32_t l0, int32_t l1, const float* packed_xv0) {
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model;
    int32_t kvdim = c->n_kv_heads * c->head_dim;
    int32_t vres = (c->arch_flags & FLAG_VRES) ? 1 : 0;
    const float* src = packed_xv0;
#ifdef __wasm_simd128__
    if (!vres || kvdim <= 2048) {
        float v0_batch[PREFILL_B * 2048];
        int32_t i = 0;
        while (i < count) {
            int32_t cnt = (count - i >= PREFILL_B) ? PREFILL_B : (count - i);
            for (int32_t t = 0; t < cnt; t++) {
                wasm_copyf(g_bx + (size_t)t * d, src, (size_t)d);
                src += d;
                if (vres) {
                    wasm_copyf(v0_batch + (size_t)t * kvdim, src, (size_t)kvdim);
                    src += kvdim;
                }
            }
            run_layers_chunk_simd(start_pos + i, cnt, l0, l1, vres ? v0_batch : 0);
            if (vres) wasm_copyf(g_v0, v0_batch + (size_t)(cnt - 1) * kvdim, (size_t)kvdim);
            i += cnt;
        }
        return 0;
    }
#endif
    for (int32_t i = 0; i < count; i++) {
        wasm_copyf(g_x, src, (size_t)d);
        src += d;
        if (vres) {
            wasm_copyf(g_v0, src, (size_t)kvdim);
            src += kvdim;
        }
        if (shale_layers(start_pos + i, l0, l1)) return -1;
    }
    return 0;
}

EXPORT int32_t shale_layers_batch(int32_t start_pos, int32_t count, int32_t l0, int32_t l1, const float* packed_xv0) {
    const Cfg* c = &g_cfg;
    if (count < 0 || start_pos < 0 || start_pos + count > c->max_seq_len) return -1;
    if (l0 < g_first_layer || l1 > g_last_layer || l0 > l1) return -1;
    wasm_pool_enter();
    int32_t rc = shale_layers_batch_inner(start_pos, count, l0, l1, packed_xv0);
    wasm_pool_leave();
    return rc;
}

/* Decode profiler using Shale's 10-bucket keys:
 *   0=Emb, 1=RMS, 2=Wqkv, 3=RoPE, 4=Attn, 5=Wo, 6=FFN, 7=W2, 8=LMH, 9=Arg */
EXPORT int32_t shale_profile_step(int32_t token, int32_t pos, int32_t l0, int32_t l1,
                                  int32_t do_emb, int32_t do_head, int32_t reps,
                                  double* out_cats, double* out_layers) {
    const Cfg* c = &g_cfg;
    if (l0 < g_first_layer || l1 > g_last_layer || l0 > l1) return -1;
    if ((do_emb && !g_has_emb) || (do_head && !g_has_head)) return -1;
    if (reps < 1) reps = 1;
    double inv_reps = 1.0 / (double)reps;
    for (int i = 0; i < 10; i++) out_cats[i] = 0.0;

    int32_t d = c->d_model, hd = c->head_dim;
    int32_t qdim = c->n_heads * hd, kvdim = c->n_kv_heads * hd;
    int32_t half = hd / 2;
    pos = clamp_pos(pos);
    const float* rc = g_rcos + (size_t)pos * half;
    const float* rs = g_rsin + (size_t)pos * half;

    float* x_save = (float*)wasm_bump((size_t)d * 4u);
    float* q_save = (float*)wasm_bump((size_t)qdim * 4u);
    float* k_save = (float*)wasm_bump((size_t)kvdim * 4u);
    float* v_save = (float*)wasm_bump((size_t)kvdim * 4u);
    int32_t sub_max = qdim > c->d_ff ? qdim : c->d_ff;
    float* sub_save = c->use_subln ? (float*)wasm_bump((size_t)sub_max * 4u) : 0;
    float* logits_save = (do_head && (c->arch_flags & FLAG_SOFTCAP) && reps > 1)
        ? (float*)wasm_bump((size_t)c->vocab_size * 4u) : 0;
    if (!x_save || !q_save || !k_save || !v_save || (c->use_subln && !sub_save)) return -1;
    wasm_pool_enter();

    double t0, dt;
    if (do_emb) {
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) shale_embed(token);
        out_cats[0] += (js_now_ms() - t0) * inv_reps;
    }

    for (int32_t l = l0; l < l1; l++) {
        double layer_ms = 0.0;
        const Layer* L = &g_layers[l];
        wasm_copyf(x_save, g_x, (size_t)d);

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) wasm_rmsnorm(g_xb, x_save, L->rms_att, d, c->rms_eps);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[1] += dt; layer_ms += dt;

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) wasm_gemv_qkv(L, g_xb, g_q, g_k, g_v);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[2] += dt; layer_ms += dt;
        wasm_copyf(q_save, g_q, (size_t)qdim);
        wasm_copyf(k_save, g_k, (size_t)kvdim);
        wasm_copyf(v_save, g_v, (size_t)kvdim);

        size_t layer_off = (size_t)(l - g_first_layer) * c->max_seq_len * kvdim;
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) {
            if (rep > 0) {
                wasm_copyf(g_q, q_save, (size_t)qdim);
                wasm_copyf(g_k, k_save, (size_t)kvdim);
                wasm_copyf(g_v, v_save, (size_t)kvdim);
            }
            wasm_rope(g_q, c->n_heads, hd, rc, rs);
            wasm_rope(g_k, c->n_kv_heads, hd, rc, rs);
            if (c->arch_flags & FLAG_QKNORM) {
                wasm_qknorm(g_q, c->n_heads, hd, c->rms_eps);
                wasm_qknorm(g_k, c->n_kv_heads, hd, c->rms_eps);
            }
            if (c->arch_flags & FLAG_VRES) {
                if (l == 0) wasm_copyf(g_v0, g_v, (size_t)kvdim);
                else for (int32_t i = 0; i < kvdim; i++) g_v[i] = 0.5f * (g_v[i] + g_v0[i]);
            }
            wasm_copyf(g_kc + layer_off + (size_t)pos * kvdim, g_k, (size_t)kvdim);
            wasm_copyf(g_vc + layer_off + (size_t)pos * kvdim, g_v, (size_t)kvdim);
        }
        dt = (js_now_ms() - t0) * inv_reps; out_cats[3] += dt; layer_ms += dt;

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) wasm_attention_eval(pos, layer_off, g_q, g_xb2);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[4] += dt; layer_ms += dt;

        if (c->use_subln) {
            wasm_copyf(sub_save, g_xb2, (size_t)qdim);
            t0 = js_now_ms();
            for (int32_t rep = 0; rep < reps; rep++) wasm_rmsnorm(g_xb2, sub_save, L->rms_sub_att, qdim, c->rms_eps);
            dt = (js_now_ms() - t0) * inv_reps; out_cats[1] += dt; layer_ms += dt;
        }
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) {
            wasm_gemv(&L->wo, g_xb2, g_xb);
            wasm_copyf(g_x, x_save, (size_t)d);
            wasm_vec_add_inplace(g_x, g_xb, d);
        }
        dt = (js_now_ms() - t0) * inv_reps; out_cats[5] += dt; layer_ms += dt;
        wasm_copyf(x_save, g_x, (size_t)d);

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) wasm_rmsnorm(g_xb, x_save, L->rms_ffn, d, c->rms_eps);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[1] += dt; layer_ms += dt;

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) wasm_ffn_up_glu(L, g_xb, g_hb, g_hb2, rep == 0);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[6] += dt; layer_ms += dt;

        if (c->use_subln) {
            wasm_copyf(sub_save, g_hb, (size_t)c->d_ff);
            t0 = js_now_ms();
            for (int32_t rep = 0; rep < reps; rep++) wasm_rmsnorm(g_hb, sub_save, L->rms_sub_ffn, c->d_ff, c->rms_eps);
            dt = (js_now_ms() - t0) * inv_reps; out_cats[1] += dt; layer_ms += dt;
        }
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) {
            wasm_ffn_down_w2(L, g_hb, g_xb);
            wasm_copyf(g_x, x_save, (size_t)d);
            wasm_vec_add_inplace(g_x, g_xb, d);
        }
        dt = (js_now_ms() - t0) * inv_reps; out_cats[7] += dt; layer_ms += dt;
        if (out_layers) out_layers[l - l0] = layer_ms;
    }

    if (do_head) {
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) wasm_rmsnorm(g_xb, g_x, g_rms_final, c->d_model, c->rms_eps);
        out_cats[1] += (js_now_ms() - t0) * inv_reps;

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) wasm_gemv(&g_head, g_xb, g_logits);
        out_cats[8] += (js_now_ms() - t0) * inv_reps;

        if (logits_save) wasm_copyf(logits_save, g_logits, (size_t)c->vocab_size);
        int32_t best = 0;
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) {
            if (c->arch_flags & FLAG_SOFTCAP) {
                const float* src_l = logits_save ? logits_save : g_logits;
                for (int32_t i = 0; i < c->vocab_size; i++) g_logits[i] = 30.0f * js_tanhf(src_l[i] / 30.0f);
            }
            best = wasm_argmax_f32(g_logits, c->vocab_size);
        }
        out_cats[9] += (js_now_ms() - t0) * inv_reps;
        wasm_pool_leave();
        return best;
    }
    wasm_pool_leave();
    return 0;
}
