#include "speculative.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_sec(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static int32_t argmax_f32(const float* x, int32_t n) {
    int32_t bi = 0;
    float bv = x[0];
    for (int32_t i = 1; i < n; i++) {
        if (x[i] > bv) { bv = x[i]; bi = i; }
    }
    return bi;
}

static int32_t draft_step(SpecEngine* se, int32_t tok, int32_t pos) {
    if (se->draft_dev == SPEC_DRAFT_CPU_AVX1) {
        return cpu_forward_token(se->draft_cpu, tok, pos, NULL);
    } else {
        return gpu_forward_token(se->draft_gpu, tok, pos, NULL);
    }
}

SpecEngine* spec_engine_create(const SilModel* target, const SilModel* draft,
                               SpecDraftDevice draft_dev, int draft_k, const char* kernel_dir) {
    if (draft_k < 1) draft_k = 1;
    if (draft_k > 7) draft_k = 7; /* batch = draft_k + 1 <= 8 */
    SpecEngine* se = (SpecEngine*)calloc(1, sizeof(SpecEngine));
    se->target_model = target;
    se->draft_model  = draft;
    se->draft_dev    = draft_dev;
    se->draft_k      = draft_k;

    se->target_gpu = gpu_state_create(target, SIL_BACKEND_GT740M, kernel_dir);
    if (!se->target_gpu) { spec_engine_free(se); return NULL; }
    if (draft_dev == SPEC_DRAFT_CPU_AVX1) {
        se->draft_cpu = cpu_state_create(draft, 2);
        if (!se->draft_cpu) { spec_engine_free(se); return NULL; }
    } else {
        se->draft_gpu = gpu_state_create(draft, SIL_BACKEND_HD4000, kernel_dir);
        if (!se->draft_gpu) { spec_engine_free(se); return NULL; }
    }
    se->logits_buf = (float*)sil_alloc_aligned((size_t)8 * target->cfg.vocab_size * sizeof(float));
    return se;
}

void spec_engine_free(SpecEngine* se) {
    if (!se) return;
    if (se->target_gpu) gpu_state_free(se->target_gpu);
    if (se->draft_cpu)  cpu_state_free(se->draft_cpu);
    if (se->draft_gpu)  gpu_state_free(se->draft_gpu);
    sil_free_aligned(se->logits_buf);
    free(se);
}

int spec_generate(SpecEngine* se, const int32_t* prompt_toks, int prompt_len,
                  int max_new_tokens, int32_t* out_tokens) {
    const SilConfig* tc = &se->target_model->cfg;
    gpu_state_reset_kv(se->target_gpu);
    if (se->draft_cpu) cpu_state_reset_kv(se->draft_cpu);
    if (se->draft_gpu) gpu_state_reset_kv(se->draft_gpu);

    se->total_drafted = 0;
    se->total_accepted = 0;
    se->total_generated = 0;
    se->ssd_attempts = 0;
    se->ssd_hits = 0;

    int32_t max_seq = tc->max_seq_len;
    if (se->draft_model->cfg.max_seq_len < max_seq) max_seq = se->draft_model->cfg.max_seq_len;

    double t0 = now_sec();
    /* Prefill prompt tokens [0 .. prompt_len - 2] */
    for (int i = 0; i < prompt_len - 1 && i < max_seq - 1; i++) {
        draft_step(se, prompt_toks[i], i);
    }
    for (int i = 0; i < prompt_len - 1 && i < max_seq - 1; i += 8) {
        int chunk = (prompt_len - 1 - i);
        if (chunk > 8) chunk = 8;
        gpu_forward_batch(se->target_gpu, prompt_toks + i, chunk, i, se->logits_buf);
    }

    int32_t pos = prompt_len - 1;
    int32_t cur_tok = prompt_toks[pos];
    int gen = 0;
    int have_ssd = 0;
    int32_t ssd_draft[8];

    while (gen < max_new_tokens && pos < max_seq - 1) {
        int rem_seq = max_seq - 1 - pos;
        int rem_gen = max_new_tokens - gen;
        int k = se->draft_k;
        if (k > rem_seq) k = rem_seq;
        if (k > rem_gen - 1) k = rem_gen - 1;
        if (k < 1) {
            /* Single final step */
            int32_t next_tok = gpu_forward_token(se->target_gpu, cur_tok, pos, NULL);
            out_tokens[gen++] = next_tok;
            cur_tok = next_tok;
            pos++;
            break;
        }

        int32_t verify_in[8];
        int32_t draft_toks[8];
        verify_in[0] = cur_tok;
        if (have_ssd) {
            for (int j = 0; j < k; j++) {
                draft_toks[j] = ssd_draft[j];
                verify_in[j + 1] = ssd_draft[j];
            }
            have_ssd = 0;
        } else {
            int32_t d_in = cur_tok;
            for (int j = 0; j < k; j++) {
                int32_t pred = draft_step(se, d_in, pos + j);
                draft_toks[j] = pred;
                verify_in[j + 1] = pred;
                d_in = pred;
            }
        }
        se->total_drafted += k;

        /* Submit batched verification asynchronously, then overlap next draft on CPU (SSD / Saguaro) */
        gpu_forward_batch_submit(se->target_gpu, verify_in, k + 1, pos, se->logits_buf);

        int can_ssd = (se->draft_dev == SPEC_DRAFT_CPU_AVX1 && k == se->draft_k &&
                       (pos + 2 * k + 1) < max_seq && (gen + k + 1) < max_new_tokens);
        int32_t pred_bonus = 0;
        if (can_ssd) {
            se->ssd_attempts++;
            pred_bonus = draft_step(se, draft_toks[k - 1], pos + k);
            int32_t d_next = pred_bonus;
            for (int j = 0; j < k; j++) {
                int32_t p = draft_step(se, d_next, pos + k + 1 + j);
                ssd_draft[j] = p;
                d_next = p;
            }
        }

        gpu_forward_batch_wait(se->target_gpu);

        int all_accepted = 1;
        for (int j = 0; j < k; j++) {
            int32_t target_tok = argmax_f32(se->logits_buf + (size_t)j * tc->vocab_size, tc->vocab_size);
            if (target_tok == draft_toks[j]) {
                out_tokens[gen++] = target_tok;
                se->total_accepted++;
                pos++;
                if (gen >= max_new_tokens) { all_accepted = 0; break; }
            } else {
                out_tokens[gen++] = target_tok;
                cur_tok = target_tok;
                pos++;
                all_accepted = 0;
                break;
            }
        }
        if (all_accepted && gen < max_new_tokens && pos < max_seq - 1) {
            /* Bonus token from position pos! */
            int32_t bonus = argmax_f32(se->logits_buf + (size_t)k * tc->vocab_size, tc->vocab_size);
            out_tokens[gen++] = bonus;
            if (can_ssd) {
                /* Draft KV at `pos` already holds draft_toks[k - 1] from overlapped SSD lookahead */
                if (bonus == pred_bonus) {
                    have_ssd = 1;
                    se->ssd_hits++;
                }
            } else {
                /* Sync draft KV at `pos` with draft_toks[k-1] before advancing */
                draft_step(se, draft_toks[k - 1], pos);
            }
            cur_tok = bonus;
            pos++;
        }
    }

    se->elapsed_sec = now_sec() - t0;
    se->total_generated = gen;
    return gen;
}
