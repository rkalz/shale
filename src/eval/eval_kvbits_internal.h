#ifndef SIL_EVAL_KVBITS_INTERNAL_H
#define SIL_EVAL_KVBITS_INTERNAL_H

#include "eval/eval_internal.h"
#include "runtime/kvbits_cache.h"

typedef struct {
    int32_t n_layers;
    int32_t t_total;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t hd;
    float*  k_all;   /* [L][t_total][kv_dim] */
    float*  v_all;   /* [L][t_total][kv_dim] */
    float*  q_all;   /* [L][t_total][q_dim] */
} KvBitsCapture;

int    kvb_fit_sector_basis(const float* X, int N, int D, int rank, uint32_t seed, float* U_out);
void   kvb_cholesky(const double* G, int n, double* L);
void   kvb_chol_solve(const double* L, int n, const double* rhs, double* sol, double* tmp);
void   kvb_build_sector_rows(const KvBitsCapture* cap, int l0, int l1,
                             int t_start, int n_tok, float* X_out);
void   kvb_apply_rope_pos(float* vec, int n_heads, int hd, int pos, float theta, int inverse);
double kvb_cos(const float* a, const float* b, int n);
char*  kvb_read_prefix(const char* path, size_t max_bytes, size_t* out_len);

#endif /* SIL_EVAL_KVBITS_INTERNAL_H */
