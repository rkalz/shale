#ifndef SIL_SIEVE_GPU_PLAN_H
#define SIL_SIEVE_GPU_PLAN_H

/* SIEVE 4K-16K GPU sparse-KV decode planning helpers (arXiv:2612.40324).
 * Header-only ISO C99: builds the sorted uint32_t active_pos[] gather index list
 * ready for a small GPU upload buffer, plus a reference gather-attention verifier. */

#include "runtime/sieve_kv_runtime.h"

static inline int sil_sieve_u32_cmp(const void* a, const void* b) {
    uint32_t x = *(const uint32_t*)a;
    uint32_t y = *(const uint32_t*)b;
    return (x < y) ? -1 : ((x > y) ? 1 : 0);
}

/* Produces sorted uint32_t active token positions matching sil_sieve_rt_select_keys().
 * Returns number of positions written (<= max_out). */
static inline int sil_sieve_build_active_indices(
    const SilSieveKvRt* rt, int l, int kvh,
    const float* q, int pos,
    uint32_t* out_idx, int max_out
) {
    if (!rt || !out_idx || max_out <= 0 || pos < 0) return 0;
    int32_t* tmp = (int32_t*)malloc((size_t)max_out * sizeof(int32_t));
    if (!tmp) return 0;
    int n_sel = sil_sieve_rt_select_keys(rt, l, kvh, q, pos, tmp, max_out);
    int n = 0;
    if (n_sel <= 0) {
        n = (pos + 1 < max_out) ? (pos + 1) : max_out;
        for (int i = 0; i < n; i++) out_idx[i] = (uint32_t)i;
    } else {
        for (int i = 0; i < n_sel && n < max_out; i++) {
            if (tmp[i] >= 0 && tmp[i] <= pos) out_idx[n++] = (uint32_t)tmp[i];
        }
        if (n > 1) {
            qsort(out_idx, (size_t)n, sizeof(uint32_t), sil_sieve_u32_cmp);
            int u = 1;
            for (int i = 1; i < n; i++) {
                if (out_idx[i] != out_idx[u - 1]) out_idx[u++] = out_idx[i];
            }
            n = u;
        }
    }
    free(tmp);
    return n;
}

/* Reference gather-attention over active_pos[] supporting FP32/FP16/INT8 KV caches. */
static inline void sil_sieve_indexed_attn_ref(
    SilKvType kv_type,
    const float* kf32, const float* vf32,
    const uint16_t* kf16, const uint16_t* vf16,
    const int8_t* ki8, const float* ksc,
    const int8_t* vi8, const float* vsc,
    int l, int max_seq, int n_kv, int hd, int kvh,
    const float* q, const uint32_t* active_pos, int n_active,
    float* out
) {
    if (!q || !active_pos || n_active <= 0 || !out) return;
    float* sc = (float*)malloc((size_t)n_active * sizeof(float));
    float* kv = (float*)malloc((size_t)hd * sizeof(float));
    if (!sc || !kv) { free(sc); free(kv); return; }
    float scale = 1.0f / sqrtf((float)hd);
    float mx = -1e30f;
    for (int i = 0; i < n_active; i++) {
        sil_sieve_rt_load_k(kv_type, kf32, kf16, ki8, ksc, l, max_seq, n_kv, hd, (int)active_pos[i], kvh, kv);
        float dot = 0.0f;
        for (int d = 0; d < hd; d++) dot += q[d] * kv[d];
        sc[i] = dot * scale;
        if (sc[i] > mx) mx = sc[i];
    }
    float se = 0.0f;
    for (int i = 0; i < n_active; i++) { sc[i] = expf(sc[i] - mx); se += sc[i]; }
    float inv = (se > 0.0f) ? (1.0f / se) : 0.0f;
    for (int d = 0; d < hd; d++) out[d] = 0.0f;
    int kv_dim = n_kv * hd;
    for (int i = 0; i < n_active; i++) {
        float w = sc[i] * inv;
        int t = (int)active_pos[i];
        size_t toff = ((size_t)l * (size_t)max_seq + (size_t)t) * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
        if (kv_type == SIL_KV_FP16 && vf16) {
            for (int d = 0; d < hd; d++) out[d] += w * sil_fp16_to_fp32(vf16[toff + (size_t)d]);
        } else if (kv_type == SIL_KV_INT8 && vi8 && vsc) {
            float s = vsc[((size_t)l * (size_t)max_seq + (size_t)t) * (size_t)n_kv + (size_t)kvh];
            for (int d = 0; d < hd; d++) out[d] += w * ((float)vi8[toff + (size_t)d] * s);
        } else if (vf32) {
            for (int d = 0; d < hd; d++) out[d] += w * vf32[toff + (size_t)d];
        }
    }
    free(sc);
    free(kv);
}

static inline int sil_sieve_gpu_plan_self_test(void) {
    SilConfig c;
    memset(&c, 0, sizeof(c));
    c.n_layers = 2; c.n_heads = 2; c.n_kv_heads = 1; c.head_dim = 16; c.max_seq_len = 128;
    const int seq = 80, hd = 16;
    size_t kv_tot = (size_t)2 * 128 * hd;
    SilSieveKvRt* rt = sil_sieve_rt_create(&c, 16, 8, 8, 0.50f, 1, 0);
    float* kf = (float*)calloc(kv_tot, sizeof(float));
    float* vf = (float*)calloc(kv_tot, sizeof(float));
    uint16_t* kh = (uint16_t*)calloc(kv_tot, sizeof(uint16_t));
    uint16_t* vh = (uint16_t*)calloc(kv_tot, sizeof(uint16_t));
    int8_t* ki = (int8_t*)calloc(kv_tot, sizeof(int8_t));
    int8_t* vi = (int8_t*)calloc(kv_tot, sizeof(int8_t));
    float* ks = (float*)calloc((size_t)2 * 128, sizeof(float));
    float* vs = (float*)calloc((size_t)2 * 128, sizeof(float));
    float q[16], o_rt[16], o_gp[16];
    int32_t raw_idx[128];
    uint32_t gpu_idx[128], raw_u32[128];
    if (!rt || !kf || !vf || !kh || !vh || !ki || !vi || !ks || !vs) {
        sil_sieve_rt_free(rt);
        free(kf); free(vf); free(kh); free(vh); free(ki); free(vi); free(ks); free(vs);
        return 1;
    }
    for (int t = 0; t < seq; t++) {
        size_t base = ((size_t)1 * 128 + (size_t)t) * hd;
        float kmx = 0.0f, vmx = 0.0f;
        for (int d = 0; d < hd; d++) {
            float kv_v = sinf((float)(t * 13 + d * 7) * 0.17f);
            float vv_v = cosf((float)(t * 5 + d * 11) * 0.19f);
            kf[base + d] = kv_v; vf[base + d] = vv_v;
            kh[base + d] = sil_fp32_to_fp16(kv_v); vh[base + d] = sil_fp32_to_fp16(vv_v);
            if (fabsf(kv_v) > kmx) kmx = fabsf(kv_v);
            if (fabsf(vv_v) > vmx) vmx = fabsf(vv_v);
        }
        float ksc = (kmx > 1e-12f) ? (kmx / 127.0f) : 1.0f;
        float vsc = (vmx > 1e-12f) ? (vmx / 127.0f) : 1.0f;
        ks[(size_t)1 * 128 + (size_t)t] = ksc; vs[(size_t)1 * 128 + (size_t)t] = vsc;
        for (int d = 0; d < hd; d++) {
            ki[base + d] = (int8_t)lrintf(kf[base + d] / ksc);
            vi[base + d] = (int8_t)lrintf(vf[base + d] / vsc);
        }
        for (int d = 0; d < hd; d++) q[d] = sinf((float)(t * 3 + d * 17) * 0.13f);
        sil_sieve_rt_record_q(rt, 1, q, 2, hd);
    }
    for (int d = 0; d < hd; d++) q[d] = cosf((float)(d * 9 + 1) * 0.23f);

    int fail = 0;
    const SilKvType modes[3] = { SIL_KV_FP32, SIL_KV_FP16, SIL_KV_INT8 };
    const char* names[3] = { "FP32", "FP16", "INT8" };
    for (int m = 0; m < 3; m++) {
        memset(rt->indexed_upto, 0, (size_t)rt->n_layers * sizeof(int));
        sil_sieve_rt_ensure_index(rt, 1, seq - 1, modes[m], kf, kh, ki, ks);
        int n_raw = sil_sieve_rt_select_keys(rt, 1, 0, q, seq - 1, raw_idx, 128);
        int n_act = sil_sieve_build_active_indices(rt, 1, 0, q, seq - 1, gpu_idx, 128);
        int sorted_ok = (n_raw > 0 && n_act == n_raw);
        for (int i = 0; i < n_raw; i++) raw_u32[i] = (uint32_t)raw_idx[i];
        for (int i = 1; i < n_act; i++) if (gpu_idx[i] <= gpu_idx[i - 1]) sorted_ok = 0;
        sil_sieve_indexed_attn_ref(modes[m], kf, vf, kh, vh, ki, ks, vi, vs,
                                   1, 128, 1, hd, 0, q, raw_u32, n_raw, o_rt);
        sil_sieve_indexed_attn_ref(modes[m], kf, vf, kh, vh, ki, ks, vi, vs,
                                   1, 128, 1, hd, 0, q, gpu_idx, n_act, o_gp);
        float max_e = 0.0f;
        for (int d = 0; d < hd; d++) {
            float e = fabsf(o_gp[d] - o_rt[d]);
            if (e > max_e) max_e = e;
        }
        int ok = (sorted_ok && max_e < 1e-5f);
        printf("  [%s] SIEVE GPU active_pos gather parity (%s) | n_active=%d max_err=%.2e\n",
               ok ? "PASS" : "FAIL", names[m], n_act, max_e);
        if (!ok) fail = 1;
    }
    sil_sieve_rt_free(rt);
    free(kf); free(vf); free(kh); free(vh); free(ki); free(vi); free(ks); free(vs);
    return fail;
}

#endif
