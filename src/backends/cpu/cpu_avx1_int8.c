#include "backends/cpu/cpu_avx1_internal.h"

#if SIL_HAVE_X86_AVX1

void cpu_avx1_build_t158_int8_lut(const float* x, int32_t cols, uint8_t* lut_u8, float* act_scales) {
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

void cpu_avx1_gemv_t158_int8_worker(void* vctx, int tid, int nthreads) {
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

void cpu_avx1_gemv_t158_int8_sparse_glu_worker(void* vctx, int tid, int nthreads) {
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

void cpu_avx1_gemm_t158_int8_batch4_worker(void* vctx, int tid, int nthreads) {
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

void cpu_avx1_gemm_t158_int8_sparse_glu_batch4_worker(void* vctx, int tid, int nthreads) {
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

#endif /* SIL_HAVE_X86_AVX1 */
