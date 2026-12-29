#include "runtime/speculative.h"
#include "core/platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if SIL_HAVE_D3D12

D3d12SpecEngine* d3d12_spec_create(const SilModel* target, const SilModel* draft,
                                   SpecXboxDraftDevice draft_dev, int draft_k,
                                   int cpu_threads, const char* kernel_dir) {
    if (!target || !draft) return NULL;
    if (draft_k < 1) draft_k = 1;
    if (draft_k > 7) draft_k = 7;

    D3d12SpecEngine* se = (D3d12SpecEngine*)calloc(1, sizeof(D3d12SpecEngine));
    if (!se) return NULL;
    se->target_model = target;
    se->draft_model  = draft;
    se->draft_dev    = draft_dev;
    se->draft_k      = draft_k;

    const char* kdir = kernel_dir ? kernel_dir : "kernels";
    se->target_d3d12 = d3d12_state_create_kv(target, SIL_KV_FP16, kdir);
    if (!se->target_d3d12) {
        free(se);
        return NULL;
    }

    if (draft_dev == SPEC_XBOX_DRAFT_D3D12) {
        se->draft_d3d12 = d3d12_state_create_kv(draft, SIL_KV_FP16, kdir);
        if (!se->draft_d3d12) {
            d3d12_state_free(se->target_d3d12);
            free(se);
            return NULL;
        }
    } else {
#if SIL_HAVE_JAGUAR
        int nt = (cpu_threads > 0) ? cpu_threads : 4;
        se->draft_jaguar = jaguar_state_create_opts(draft, nt, 1, SIL_KV_FP16);
        if (!se->draft_jaguar) {
            d3d12_state_free(se->target_d3d12);
            free(se);
            return NULL;
        }
#else
        (void)cpu_threads;
        d3d12_state_free(se->target_d3d12);
        free(se);
        return NULL;
#endif
    }

    se->logits_buf = (float*)malloc((size_t)8 * (size_t)target->cfg.vocab_size * sizeof(float));
    if (!se->logits_buf) {
        d3d12_spec_free(se);
        return NULL;
    }
    return se;
}

void d3d12_spec_free(D3d12SpecEngine* se) {
    if (!se) return;
    if (se->target_d3d12) d3d12_state_free(se->target_d3d12);
    if (se->draft_d3d12)  d3d12_state_free(se->draft_d3d12);
#if SIL_HAVE_JAGUAR
    if (se->draft_jaguar) jaguar_state_free(se->draft_jaguar);
#endif
    free(se->logits_buf);
    free(se);
}

static int32_t d3d12_spec_draft_step(D3d12SpecEngine* se, int32_t tok, int32_t pos) {
    if (se->draft_dev == SPEC_XBOX_DRAFT_D3D12 && se->draft_d3d12) {
        return d3d12_forward_token(se->draft_d3d12, tok, pos, NULL);
    }
#if SIL_HAVE_JAGUAR
    if (se->draft_jaguar) {
        return jaguar_forward_token(se->draft_jaguar, tok, pos, NULL);
    }
#endif
    return 0;
}

int d3d12_spec_generate(D3d12SpecEngine* se, const int32_t* prompt_toks,
                        int prompt_len, int max_new_tokens, int32_t* out_tokens) {
    if (!se || !prompt_toks || prompt_len <= 0 || max_new_tokens <= 0 || !out_tokens) return 0;

    d3d12_state_reset_kv(se->target_d3d12);
    if (se->draft_d3d12) d3d12_state_reset_kv(se->draft_d3d12);
#if SIL_HAVE_JAGUAR
    if (se->draft_jaguar) jaguar_state_reset_kv(se->draft_jaguar);
#endif

    se->total_drafted   = 0;
    se->total_accepted  = 0;
    se->total_generated = 0;
    se->ssd_attempts    = 0;
    se->ssd_hits        = 0;

    double t0 = sil_now_sec();

    /* Prefill prompt[0..prompt_len-2] on both target and draft */
    if (prompt_len > 1) {
        d3d12_prefill_tokens(se->target_d3d12, prompt_toks, prompt_len - 1, 0);
        if (se->draft_d3d12) {
            d3d12_prefill_tokens(se->draft_d3d12, prompt_toks, prompt_len - 1, 0);
        }
#if SIL_HAVE_JAGUAR
        if (se->draft_jaguar) {
            jaguar_prefill_tokens(se->draft_jaguar, prompt_toks, prompt_len - 1, 0);
        }
#endif
    }

    int32_t last_tok = prompt_toks[prompt_len - 1];
    int32_t pos = prompt_len - 1;
    int32_t max_seq = se->target_model->cfg.max_seq_len;
    if (se->draft_model->cfg.max_seq_len < max_seq) max_seq = se->draft_model->cfg.max_seq_len;
    int gen = 0;
    int have_ssd = 0, ssd_k = 0;
    int32_t ssd_pred_bonus = 0;
    int32_t ssd_draft[8] = {0};

    while (gen < max_new_tokens && pos < max_seq - 1) {
        int rem = max_new_tokens - gen;
        int avail_seq = (max_seq - 1) - pos;
        int k = se->draft_k;
        if (k > 7) k = 7;
        if (k > rem - 1) k = rem - 1;
        if (k > avail_seq) k = avail_seq;

        if (k <= 0) {
            int32_t t_tok = d3d12_forward_token(se->target_d3d12, last_tok, pos, NULL);
            out_tokens[gen++] = t_tok;
            last_tok = t_tok;
            pos++;
            break;
        }

        int32_t draft_toks[8];
        if (have_ssd && ssd_k >= k) {
            for (int i = 0; i < k; i++) draft_toks[i] = ssd_draft[i];
        } else {
            int32_t d_in = last_tok;
            for (int i = 0; i < k; i++) {
                draft_toks[i] = d3d12_spec_draft_step(se, d_in, pos + i);
                d_in = draft_toks[i];
            }
        }
        have_ssd = 0;
        se->total_drafted += k;

        int32_t v_in[8];
        v_in[0] = last_tok;
        for (int i = 0; i < k; i++) v_in[i + 1] = draft_toks[i];

        int32_t target_toks[8] = {0};
        int async_ok = (d3d12_forward_batch_tokens_argmax_submit(se->target_d3d12, v_in, k + 1, pos) == 0);

        int ssd_ran = 0, next_k = 0;
        if (async_ok && se->draft_dev == SPEC_XBOX_DRAFT_JAGUAR &&
            (gen + k + 1) < max_new_tokens && (pos + k + 1) < max_seq - 1) {
            int nrem = max_new_tokens - (gen + k + 1);
            int navail = (max_seq - 1) - (pos + k + 1);
            next_k = se->draft_k;
            if (next_k > 7) next_k = 7;
            if (next_k > nrem - 1) next_k = nrem - 1;
            if (next_k > navail) next_k = navail;
            ssd_ran = 1;
            se->ssd_attempts++;
            ssd_pred_bonus = d3d12_spec_draft_step(se, draft_toks[k - 1], pos + k);
            int32_t s_in = ssd_pred_bonus;
            for (int i = 0; i < next_k; i++) {
                ssd_draft[i] = d3d12_spec_draft_step(se, s_in, pos + k + 1 + i);
                s_in = ssd_draft[i];
            }
        }

        if (async_ok) {
            d3d12_forward_batch_tokens_argmax_wait(se->target_d3d12, k + 1, target_toks);
        } else {
            d3d12_forward_batch_tokens_argmax(se->target_d3d12, v_in, k + 1, pos, target_toks);
        }

        int all_accepted = 1;
        int32_t next_tok = 0;
        int advance = 0;
        for (int i = 0; i < k; i++) {
            int32_t t_tok = target_toks[i];
            if (t_tok == draft_toks[i]) {
                out_tokens[gen++] = t_tok;
                se->total_accepted++;
                advance++;
                if (gen >= max_new_tokens) {
                    all_accepted = 0;
                    next_tok = t_tok;
                    break;
                }
            } else {
                out_tokens[gen++] = t_tok;
                all_accepted = 0;
                next_tok = t_tok;
                advance++;
                break;
            }
        }

        if (all_accepted && gen < max_new_tokens && (pos + k) < max_seq - 1) {
            int32_t bonus = target_toks[k];
            out_tokens[gen++] = bonus;
            if (ssd_ran && bonus == ssd_pred_bonus) {
                se->ssd_hits++;
                have_ssd = (next_k > 0) ? 1 : 0;
                ssd_k = next_k;
            } else if (!ssd_ran) {
                (void)d3d12_spec_draft_step(se, draft_toks[k - 1], pos + k);
            }
            last_tok = bonus;
            pos += k + 1;
        } else {
            last_tok = next_tok;
            pos += advance;
        }
    }

    se->elapsed_sec = sil_now_sec() - t0;
    se->total_generated = gen;
    return gen;
}
#else
typedef int sil_spec_d3d12_unused_tu;
#endif
