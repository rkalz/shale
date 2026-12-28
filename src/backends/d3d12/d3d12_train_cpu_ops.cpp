#include "backends/d3d12/d3d12_train_internal.hpp"
#if SIL_HAVE_X86_AVX1
#include <immintrin.h>
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if SIL_HAVE_X86_AVX1
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

static inline __m256 fast_exp256_avx1(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-88.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
    __m256 z = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(z, _mm256_set1_ps(0.693145751953125f)));
    r = _mm256_sub_ps(r, _mm256_mul_ps(z, _mm256_set1_ps(1.4286068203094172e-6f)));
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(5.0000001201e-1f));
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 poly = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(r, _mm256_mul_ps(p, r2)));
    __m256i ki = _mm256_cvttps_epi32(z);
    __m128i k_lo = _mm256_castsi256_si128(ki);
    __m128i k_hi = _mm256_extractf128_si256(ki, 1);
    __m128i bias = _mm_set1_epi32(127);
    k_lo = _mm_slli_epi32(_mm_add_epi32(k_lo, bias), 23);
    k_hi = _mm_slli_epi32(_mm_add_epi32(k_hi, bias), 23);
    __m256i pow2 = _mm256_insertf128_si256(_mm256_castsi128_si256(k_lo), k_hi, 1);
    return _mm256_mul_ps(poly, _mm256_castsi256_ps(pow2));
}
#endif

static inline float dot_avx1(const float* a, const float* b, int n) {
    float sum = 0.0f;
    int i = 0;
#if SIL_HAVE_X86_AVX1
    __m256 v = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    sum = hsum256_ps(v);
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

void d3d12_cpu_axpy_avx1(float* dst, const float* src, float alpha, int n) {
    int i = 0;
#if SIL_HAVE_X86_AVX1
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_mul_ps(va, _mm256_loadu_ps(src + i))));
    }
#endif
    for (; i < n; i++) dst[i] += alpha * src[i];
}

struct CpuSteTask { const float* w; float* wq; int rows, cols; };
static void cpu_ste_worker(void* vctx, int tid, int nthreads) {
    CpuSteTask* p = (CpuSteTask*)vctx;
    for (int r = tid; r < p->rows; r += nthreads) {
        const float* src = p->w + (size_t)r * p->cols;
        float* dst = p->wq + (size_t)r * p->cols;
        float sa = 0.0f;
        for (int c = 0; c < p->cols; c++) sa += fabsf(src[c]);
        float ma = sa / (float)p->cols;
        float inv = (ma > 1e-8f) ? (1.0f / ma) : 0.0f;
        for (int c = 0; c < p->cols; c++) {
            float v = roundf(src[c] * inv);
            if (v < -1.0f) v = -1.0f;
            if (v > 1.0f) v = 1.0f;
            dst[c] = v * ma;
        }
    }
}

void d3d12_cpu_quant_ste(CpuTrainCtx* ct, const float* w, float* wq, int rows, int cols) {
    CpuSteTask t = { w, wq, rows, cols };
    d3d12_cpu_train_par(ct, cpu_ste_worker, &t);
}

void d3d12_cpu_zero_worker(void* vctx, int tid, int nthreads) {
    CpuZeroTask* p = (CpuZeroTask*)vctx;
    size_t b0 = (p->bytes * (size_t)tid) / (size_t)nthreads;
    size_t b1 = (p->bytes * (size_t)(tid + 1)) / (size_t)nthreads;
    if (b1 > b0) memset(p->ptr + b0, 0, b1 - b0);
}

void d3d12_cpu_copy_worker(void* vctx, int tid, int nthreads) {
    CpuCopyTask* p = (CpuCopyTask*)vctx;
    size_t b0 = (p->bytes * (size_t)tid) / (size_t)nthreads;
    size_t b1 = (p->bytes * (size_t)(tid + 1)) / (size_t)nthreads;
    if (b1 > b0) memcpy(p->dst + b0, p->src + b0, b1 - b0);
}

void d3d12_cpu_embed_fwd_worker(void* vctx, int tid, int nthreads) {
    CpuEmbedFwdTask* p = (CpuEmbedFwdTask*)vctx;
    for (int t = tid; t < p->N; t += nthreads) {
        int tok = p->toks[t];
        float* drow = p->dst + (size_t)t * p->d;
        if (tok >= 0 && tok < p->V) memcpy(drow, p->emb_w + (size_t)tok * p->d, (size_t)p->d * sizeof(float));
        else memset(drow, 0, (size_t)p->d * sizeof(float));
    }
}

struct CpuRmsFwdTask { const float* x; const float* w; float* y; float* inv_out; int N, d; float eps; };
static void cpu_rmsnorm_fwd_worker(void* vctx, int tid, int nthreads) {
    CpuRmsFwdTask* p = (CpuRmsFwdTask*)vctx;
    int d = p->d;
    for (int t = tid; t < p->N; t += nthreads) {
        const float* xr = p->x + (size_t)t * d;
        float* yr = p->y + (size_t)t * d;
        float ss = 0.0f;
        int i = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vss = _mm256_setzero_ps();
        for (; i + 8 <= d; i += 8) {
            __m256 vx = _mm256_loadu_ps(xr + i);
            vss = _mm256_add_ps(vss, _mm256_mul_ps(vx, vx));
        }
        ss = hsum256_ps(vss);
#endif
        for (; i < d; i++) ss += xr[i] * xr[i];
        float inv = 1.0f / sqrtf(ss / (float)d + p->eps);
        p->inv_out[t] = inv;
        i = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vinv = _mm256_set1_ps(inv);
        for (; i + 8 <= d; i += 8) {
            __m256 vx = _mm256_loadu_ps(xr + i);
            __m256 vw = _mm256_loadu_ps(p->w + i);
            _mm256_storeu_ps(yr + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
#endif
        for (; i < d; i++) yr[i] = xr[i] * inv * p->w[i];
    }
}

void d3d12_cpu_rmsnorm_fwd(CpuTrainCtx* ct, const float* x, const float* w, float* y, float* inv_out, int N, int d, float eps) {
    CpuRmsFwdTask t = { x, w, y, inv_out, N, d, eps };
    d3d12_cpu_train_par(ct, cpu_rmsnorm_fwd_worker, &t);
}

struct CpuRmsBwdTask { const float* dy; const float* x; const float* w; const float* inv_r; float* dx; float* dw_scratch; int N, d; };
static void cpu_rmsnorm_bwd_worker(void* vctx, int tid, int nthreads) {
    CpuRmsBwdTask* p = (CpuRmsBwdTask*)vctx;
    int d = p->d;
    float* dw_loc = p->dw_scratch + (size_t)tid * d;
    memset(dw_loc, 0, (size_t)d * sizeof(float));
    int t0 = (p->N * tid) / nthreads;
    int t1 = (p->N * (tid + 1)) / nthreads;
    for (int t = t0; t < t1; t++) {
        const float* dyr = p->dy + (size_t)t * d;
        const float* xr = p->x + (size_t)t * d;
        float* dxr = p->dx + (size_t)t * d;
        float inv = p->inv_r[t];
        float dot = 0.0f;
        int i = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vdot = _mm256_setzero_ps();
        for (; i + 8 <= d; i += 8) {
            __m256 vdy = _mm256_loadu_ps(dyr + i);
            __m256 vw = _mm256_loadu_ps(p->w + i);
            __m256 vx = _mm256_loadu_ps(xr + i);
            vdot = _mm256_add_ps(vdot, _mm256_mul_ps(_mm256_mul_ps(vdy, vw), vx));
        }
        dot = hsum256_ps(vdot);
#endif
        for (; i < d; i++) dot += dyr[i] * p->w[i] * xr[i];
        float coeff = (dot * inv * inv) / (float)d;
        i = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vinv = _mm256_set1_ps(inv);
        __m256 vcoeff = _mm256_set1_ps(coeff);
        for (; i + 8 <= d; i += 8) {
            __m256 vdy = _mm256_loadu_ps(dyr + i);
            __m256 vw = _mm256_loadu_ps(p->w + i);
            __m256 vx = _mm256_loadu_ps(xr + i);
            __m256 vdx = _mm256_loadu_ps(dxr + i);
            __m256 term = _mm256_sub_ps(_mm256_mul_ps(vdy, vw), _mm256_mul_ps(vx, vcoeff));
            _mm256_storeu_ps(dxr + i, _mm256_add_ps(vdx, _mm256_mul_ps(vinv, term)));
            __m256 vdw = _mm256_loadu_ps(dw_loc + i);
            _mm256_storeu_ps(dw_loc + i, _mm256_add_ps(vdw, _mm256_mul_ps(_mm256_mul_ps(vdy, vx), vinv)));
        }
#endif
        for (; i < d; i++) {
            dxr[i] += inv * (dyr[i] * p->w[i] - xr[i] * coeff);
            dw_loc[i] += dyr[i] * xr[i] * inv;
        }
    }
}

void d3d12_cpu_rmsnorm_bwd(CpuTrainCtx* ct, const float* dy, const float* x, const float* w, const float* inv_r,
                           float* dx, float* dw, int N, int d) {
    CpuRmsBwdTask t = { dy, x, w, inv_r, dx, ct->dw_scratch, N, d };
    d3d12_cpu_train_par(ct, cpu_rmsnorm_bwd_worker, &t);
    for (int tid = 0; tid < ct->n_threads; tid++) {
        const float* src = ct->dw_scratch + (size_t)tid * d;
        for (int i = 0; i < d; i++) dw[i] += src[i];
    }
}

struct CpuRopeTask { float* vec; const float* rcos; const float* rsin; int N, n_heads, hd, S, is_bwd; };
static void cpu_rope_worker(void* vctx, int tid, int nthreads) {
    CpuRopeTask* p = (CpuRopeTask*)vctx;
    int half = p->hd / 2;
    for (int t = tid; t < p->N; t += nthreads) {
        int s = t % p->S;
        const float* c = p->rcos + (size_t)s * half;
        const float* sn = p->rsin + (size_t)s * half;
        for (int h = 0; h < p->n_heads; h++) {
            float* v = p->vec + ((size_t)t * p->n_heads + h) * p->hd;
            for (int j = 0; j < half; j++) {
                float x0 = v[j], x1 = v[j + half];
                float cv = c[j], sv = p->is_bwd ? -sn[j] : sn[j];
                v[j]        = x0 * cv - x1 * sv;
                v[j + half] = x0 * sv + x1 * cv;
            }
        }
    }
}

void d3d12_cpu_rope_fwd_bwd(CpuTrainCtx* ct, float* vec, const float* rcos, const float* rsin,
                            int N, int n_heads, int hd, int S, int is_bwd) {
    CpuRopeTask t = { vec, rcos, rsin, N, n_heads, hd, S, is_bwd };
    d3d12_cpu_train_par(ct, cpu_rope_worker, &t);
}

void d3d12_cpu_glu_fwd_worker(void* vctx, int tid, int nthreads) {
    CpuGluFwdTask* p = (CpuGluFwdTask*)vctx;
    int i0 = (p->total * tid) / nthreads;
    int i1 = (p->total * (tid + 1)) / nthreads;
    int i = i0;
#if SIL_HAVE_X86_AVX1
    __m256 vzero = _mm256_setzero_ps();
    for (; i + 8 <= i1; i += 8) {
        __m256 vh1 = _mm256_max_ps(vzero, _mm256_loadu_ps(p->h1 + i));
        __m256 vh3 = _mm256_loadu_ps(p->h3 + i);
        _mm256_storeu_ps(p->glu + i, _mm256_mul_ps(_mm256_mul_ps(vh1, vh1), vh3));
    }
#endif
    for (; i < i1; i++) {
        float h1v = p->h1[i];
        float a = (h1v > 0.0f) ? (h1v * h1v) : 0.0f;
        p->glu[i] = a * p->h3[i];
    }
}

void d3d12_cpu_glu_bwd_worker(void* vctx, int tid, int nthreads) {
    CpuGluBwdTask* p = (CpuGluBwdTask*)vctx;
    int i0 = (p->total * tid) / nthreads;
    int i1 = (p->total * (tid + 1)) / nthreads;
    int i = i0;
#if SIL_HAVE_X86_AVX1
    __m256 vzero = _mm256_setzero_ps();
    __m256 vtwo = _mm256_set1_ps(2.0f);
    for (; i + 8 <= i1; i += 8) {
        __m256 vh1 = _mm256_max_ps(vzero, _mm256_loadu_ps(p->h1 + i));
        __m256 vh3 = _mm256_loadu_ps(p->h3 + i);
        __m256 vdg = _mm256_loadu_ps(p->d_glu + i);
        __m256 va = _mm256_mul_ps(vh1, vh1);
        __m256 vda = _mm256_mul_ps(vtwo, vh1);
        _mm256_storeu_ps(p->d_h1 + i, _mm256_mul_ps(_mm256_mul_ps(vdg, vh3), vda));
        _mm256_storeu_ps(p->d_h3 + i, _mm256_mul_ps(vdg, va));
    }
#endif
    for (; i < i1; i++) {
        float h1v = p->h1[i], h3v = p->h3[i], dg = p->d_glu[i];
        float a = (h1v > 0.0f) ? (h1v * h1v) : 0.0f;
        float da = (h1v > 0.0f) ? (2.0f * h1v) : 0.0f;
        p->d_h1[i] = dg * h3v * da;
        p->d_h3[i] = dg * a;
    }
}

void d3d12_cpu_ce_worker(void* vctx, int tid, int nthreads) {
    CpuCeTask* p = (CpuCeTask*)vctx;
    int V = p->V;
    float inv_N = p->inv_N;
    for (int t = tid; t < p->N; t += nthreads) {
        int tgt = p->tgts[t];
        float* row = p->logits + (size_t)t * V;
        if (tgt < 0 || tgt >= V) {
            memset(row, 0, (size_t)V * sizeof(float));
            p->losses[t] = 0.0f;
            continue;
        }
        float orig_tgt = row[tgt];
        float mx = -1e30f;
        int v = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vmx = _mm256_set1_ps(-1e30f);
        for (; v + 8 <= V; v += 8) vmx = _mm256_max_ps(vmx, _mm256_loadu_ps(row + v));
        float m8[8];
        _mm256_storeu_ps(m8, vmx);
        for (int j = 0; j < 8; j++) if (m8[j] > mx) mx = m8[j];
#endif
        for (; v < V; v++) if (row[v] > mx) mx = row[v];

        float sum = 0.0f;
        v = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vsum = _mm256_setzero_ps();
        __m256 vmx_b = _mm256_set1_ps(mx);
        for (; v + 8 <= V; v += 8) {
            __m256 ve = fast_exp256_avx1(_mm256_sub_ps(_mm256_loadu_ps(row + v), vmx_b));
            _mm256_storeu_ps(row + v, ve);
            vsum = _mm256_add_ps(vsum, ve);
        }
        sum = hsum256_ps(vsum);
#endif
        for (; v < V; v++) {
            float e = expf(row[v] - mx);
            row[v] = e;
            sum += e;
        }
        float lsum = (sum > 1e-12f) ? sum : 1e-12f;
        float scale = inv_N / lsum;
        p->losses[t] = -(orig_tgt - mx - logf(lsum));
        v = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vsc = _mm256_set1_ps(scale);
        for (; v + 8 <= V; v += 8) {
            _mm256_storeu_ps(row + v, _mm256_mul_ps(_mm256_loadu_ps(row + v), vsc));
        }
#endif
        for (; v < V; v++) row[v] *= scale;
        row[tgt] -= inv_N;
    }
}

void d3d12_cpu_attn_fwd_worker(void* vctx, int tid, int nthreads) {
    CpuAttnTask* p = (CpuAttnTask*)vctx;
    CpuTrainLayer* ly = p->ly;
    int B = p->B, S = p->S, nh = p->n_heads, nkv = p->n_kv, hd = p->hd;
    int qd = nh * hd, kvd = nkv * hd, kv_mul = nh / nkv;
    int total = B * S * nh;
    for (int idx = tid; idx < total; idx += nthreads) {
        int h = idx % nh;
        int t = idx / nh;
        int b = t / S;
        int s = t % S;
        int kvh = h / kv_mul;
        const float* q = ly->q + (size_t)t * qd + h * hd;
        float* pr = ly->probs + ((size_t)t * nh + h) * S;
        float mx = -1e30f;
        for (int s2 = 0; s2 <= s; s2++) {
            const float* k = ly->k + (size_t)(b * S + s2) * kvd + kvh * hd;
            float sc = dot_avx1(q, k, hd) * p->scale;
            pr[s2] = sc;
            if (sc > mx) mx = sc;
        }
        float sum = 0.0f;
        for (int s2 = 0; s2 <= s; s2++) {
            float e = expf(pr[s2] - mx);
            pr[s2] = e;
            sum += e;
        }
        float inv = 1.0f / (sum > 1e-12f ? sum : 1e-12f);
        for (int s2 = 0; s2 <= s; s2++) pr[s2] *= inv;
        for (int s2 = s + 1; s2 < S; s2++) pr[s2] = 0.0f;

        float* out = ly->att_out + (size_t)t * qd + h * hd;
        memset(out, 0, (size_t)hd * sizeof(float));
        for (int s2 = 0; s2 <= s; s2++) {
            d3d12_cpu_axpy_avx1(out, ly->v + (size_t)(b * S + s2) * kvd + kvh * hd, pr[s2], hd);
        }
    }
}

void d3d12_cpu_attn_dq_worker(void* vctx, int tid, int nthreads) {
    CpuAttnTask* p = (CpuAttnTask*)vctx;
    CpuTrainCtx* ct = p->ct;
    CpuTrainLayer* ly = p->ly;
    int B = p->B, S = p->S, nh = p->n_heads, nkv = p->n_kv, hd = p->hd;
    int qd = nh * hd, kvd = nkv * hd, kv_mul = nh / nkv;
    int total = B * S * nh;
    float dp_stack[512];
    float* dp_buf = (S <= 512) ? dp_stack : (float*)malloc((size_t)S * sizeof(float));
    for (int idx = tid; idx < total; idx += nthreads) {
        int h = idx % nh;
        int t = idx / nh;
        int b = t / S;
        int s = t % S;
        int kvh = h / kv_mul;
        const float* da = ct->d_h1 + (size_t)t * qd + h * hd;
        float* pr = ly->probs + ((size_t)t * nh + h) * S;
        float ddot = 0.0f;
        for (int s2 = 0; s2 <= s; s2++) {
            const float* v = ly->v + (size_t)(b * S + s2) * kvd + kvh * hd;
            float dp = dot_avx1(da, v, hd);
            dp_buf[s2] = dp;
            ddot += pr[s2] * dp;
        }
        ct->d_attn_dot[(size_t)t * nh + h] = ddot;
        float* dq = ct->dq + (size_t)t * qd + h * hd;
        memset(dq, 0, (size_t)hd * sizeof(float));
        for (int s2 = 0; s2 <= s; s2++) {
            const float* k = ly->k + (size_t)(b * S + s2) * kvd + kvh * hd;
            float ds = pr[s2] * (dp_buf[s2] - ddot) * p->scale;
            d3d12_cpu_axpy_avx1(dq, k, ds, hd);
        }
    }
    if (dp_buf != dp_stack) free(dp_buf);
}

void d3d12_cpu_attn_dkv_worker(void* vctx, int tid, int nthreads) {
    CpuAttnTask* p = (CpuAttnTask*)vctx;
    CpuTrainCtx* ct = p->ct;
    CpuTrainLayer* ly = p->ly;
    int B = p->B, S = p->S, nh = p->n_heads, nkv = p->n_kv, hd = p->hd;
    int qd = nh * hd, kvd = nkv * hd, kv_mul = nh / nkv;
    int total = B * S * nkv;
    for (int idx = tid; idx < total; idx += nthreads) {
        int kvh = idx % nkv;
        int t = idx / nkv;
        int b = t / S;
        int s2 = t % S;
        float* dk = ct->dk + (size_t)t * kvd + kvh * hd;
        float* dv = ct->dv + (size_t)t * kvd + kvh * hd;
        memset(dk, 0, (size_t)hd * sizeof(float));
        memset(dv, 0, (size_t)hd * sizeof(float));
        const float* v = ly->v + (size_t)t * kvd + kvh * hd;
        for (int s = s2; s < S; s++) {
            int tq = b * S + s;
            for (int m = 0; m < kv_mul; m++) {
                int h = kvh * kv_mul + m;
                float pr = ly->probs[((size_t)tq * nh + h) * S + s2];
                const float* da = ct->d_h1 + (size_t)tq * qd + h * hd;
                const float* q = ly->q + (size_t)tq * qd + h * hd;
                float dp = dot_avx1(da, v, hd);
                float ds = pr * (dp - ct->d_attn_dot[(size_t)tq * nh + h]) * p->scale;
                d3d12_cpu_axpy_avx1(dv, da, pr, hd);
                d3d12_cpu_axpy_avx1(dk, q, ds, hd);
            }
        }
    }
}
