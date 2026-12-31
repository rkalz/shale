#ifndef SIL_CPU_SCALAR_INTERNAL_H
#define SIL_CPU_SCALAR_INTERNAL_H

#include "backends/cpu/cpu_scalar.h"
#include "layers/norm.h"
#include "layers/rope.h"
#include "layers/kv_cache.h"
#include "layers/attention.h"
#include "layers/activation.h"
#include "layers/attnres.h"
#include "layers/moe.h"
#include "runtime/sieve_kv_runtime.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct SilScalarState {
    const SilModel* m;
    float* rope_cos;
    float* rope_sin;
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
    float* t158_lut;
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
    float*    moe_obs_prev;
    const SilMoeObserver*  moe_obs;
    const SilAttnObserver* attn_obs;
    SilSieveKvRt*          sieve_kv;
    uint64_t ffn_zero_count;
    uint64_t ffn_total_count;
};

void scalar_gemv_row(const SilMatrix* w, const float* x, const float* lut, int32_t r, float* out_val);
void scalar_ffn_shale_sparse_relu2(SilScalarState* st, const SilLayer* L, float* res_dst,
                                   int32_t layer_idx, int32_t token_id, int32_t pos);
void scalar_ffn_compat_silu(SilScalarState* st, const SilLayer* L, float* res_dst,
                            int32_t layer_idx, int32_t token_id, int32_t pos);

#endif /* SIL_CPU_SCALAR_INTERNAL_H */
