#ifndef SIL_EVAL_MOE_INTERNAL_H
#define SIL_EVAL_MOE_INTERNAL_H

#include "eval/eval_internal.h"

#define MOE_INS_MAX_CATS   32
#define MOE_INS_TOP_TOKS   6
#define MOE_INS_MAX_DOCS   256

typedef struct {
    int32_t tok_id;
    float   score;
} MoeTopTok;

typedef struct {
    char     name[64];
    int32_t* toks;
    int32_t  n_toks;
    int32_t  cap_toks;
    int32_t* doc_off;
    int32_t* doc_len;
    int32_t  n_docs;
    int32_t  cap_docs;
    double   nll_sum;
    uint64_t eval_toks;
    uint64_t eval_bytes;
} MoeInsCat;

typedef struct {
    int32_t n_layers;
    int32_t n_experts;
    int32_t top_k;
    int32_t n_cats;
    int32_t cur_cat;
    int32_t prev_moe_layer;
    int32_t prev_top1;
    uint64_t* freq;         /* [L][E][C] */
    double*   ramp_sum;     /* [L][E][C] */
    double*   act_sum;      /* [L][E] */
    uint64_t* act_cnt;      /* [L][E] */
    double*   ent_sum;      /* [L] */
    uint64_t* route_toks;   /* [L] */
    uint64_t* coact;        /* [L][E][E] */
    double*   peep_cos_sum; /* [L][E][E] */
    uint64_t* markov;       /* [L][E_prev][E_cur] */
    MoeTopTok* top_toks;    /* [L][E][MOE_INS_TOP_TOKS] */
} MoeInsStats;

void eval_moe_write_json(const char* out_json_path, const char* model_path,
                         const SilModel* m, const SilBpe* bpe,
                         const MoeInsCat* cats, int32_t n_cats,
                         const MoeInsStats* stats,
                         const double* ko_dloss_all, const double* ko_dloss_cat,
                         int do_knockout, double elapsed_s);

#endif /* SIL_EVAL_MOE_INTERNAL_H */
