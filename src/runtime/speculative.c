#include "runtime/speculative.h"
#include "core/platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_sec(void) { return sil_now_sec(); }

static int32_t second_best_token(const float* logits, int32_t V, int32_t best_tok) {
    int32_t alt = (best_tok == 0 && V > 1) ? 1 : 0;
    float best_v = -1e30f;
    for (int32_t i = 0; i < V; i++) {
        if (i == best_tok) continue;
        if (logits[i] > best_v) {
            best_v = logits[i];
            alt = i;
        }
    }
    return alt;
}

static int32_t draft_step(SpecEngine* se, int32_t tok, int32_t pos) {
#if SIL_HAVE_OPENCL
    if (se->draft_dev == SPEC_DRAFT_HD4000) {
        return gpu_forward_token(se->draft_gpu, tok, pos, NULL);
    } else {
        return cpu_forward_token(se->draft_cpu, tok, pos, NULL);
    }
#else
    (void)se; (void)tok; (void)pos;
    return -1;
#endif
}

SpecEngine* spec_engine_create(const SilModel* target, const SilModel* draft,
                               SpecDraftDevice draft_dev, int draft_k, const char* kernel_dir) {
#if !SIL_HAVE_OPENCL
    (void)target; (void)draft; (void)draft_dev; (void)draft_k; (void)kernel_dir;
    return NULL;
#else
    if (draft_k < 1) draft_k = 1;
    if (draft_k > 7) draft_k = 7; /* batch = draft_k + 1 <= 8 */
    SpecEngine* se = (SpecEngine*)calloc(1, sizeof(SpecEngine));
    se->target_model = target;
    se->draft_model  = draft;
    se->draft_dev    = draft_dev;
    se->draft_k      = draft_k;

    se->target_gpu = gpu_state_create(target, SIL_BACKEND_GT740M, kernel_dir);
    if (!se->target_gpu) { spec_engine_free(se); return NULL; }
    if (draft_dev == SPEC_DRAFT_CPU_AVX1 || draft_dev == SPEC_DRAFT_3WAY) {
        se->draft_cpu = cpu_state_create_ex(draft, (draft_dev == SPEC_DRAFT_3WAY) ? 2 : 4, 1);
        if (!se->draft_cpu) { spec_engine_free(se); return NULL; }
    }
    if (draft_dev == SPEC_DRAFT_HD4000 || draft_dev == SPEC_DRAFT_3WAY) {
        se->draft_gpu = gpu_state_create(draft, SIL_BACKEND_HD4000_MEGA, kernel_dir);
        if (!se->draft_gpu) se->draft_gpu = gpu_state_create(draft, SIL_BACKEND_HD4000, kernel_dir);
        if (!se->draft_gpu) { spec_engine_free(se); return NULL; }
    }
    size_t lcnt = (size_t)target->cfg.vocab_size;
    if ((size_t)draft->cfg.vocab_size > lcnt) lcnt = (size_t)draft->cfg.vocab_size;
    se->logits_buf = (float*)sil_alloc_aligned((size_t)8 * lcnt * sizeof(float));
    return se;
#endif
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
    se->ssd_alt_hits = 0;

    int32_t max_seq = tc->max_seq_len;
    if (se->draft_model->cfg.max_seq_len < max_seq) max_seq = se->draft_model->cfg.max_seq_len;
    if (max_seq > 2048) max_seq = 2048;

    int32_t tok_hist[2048];
    for (int i = 0; i < prompt_len && i < 2048; i++) tok_hist[i] = prompt_toks[i];
    int32_t cpu_synced_len = 0;
    int32_t gpu_synced_len = 0;

    double t0 = now_sec();
    /* Prefill prompt tokens [0 .. prompt_len - 2] */
    for (int i = 0; i < prompt_len - 1 && i < max_seq - 1; i++) {
        if (se->draft_cpu) {
            cpu_forward_token(se->draft_cpu, prompt_toks[i], i, NULL);
            cpu_synced_len = i + 1;
        }
        if (se->draft_gpu) {
            gpu_forward_token(se->draft_gpu, prompt_toks[i], i, NULL);
            gpu_synced_len = i + 1;
        }
    }
    int32_t dummy_toks[8];
    for (int i = 0; i < prompt_len - 1 && i < max_seq - 1; i += 8) {
        int chunk = (prompt_len - 1 - i);
        if (chunk > 8) chunk = 8;
        gpu_forward_batch_tokens_submit(se->target_gpu, prompt_toks + i, chunk, i, dummy_toks);
        gpu_forward_batch_wait(se->target_gpu);
    }

    int32_t pos = prompt_len - 1;
    int32_t cur_tok = prompt_toks[pos];
    int gen = 0;
    int have_ssd = 0;
    int have_alt_ssd = 0;
    int32_t ssd_draft[8];
    int32_t ssd_alt0 = -1;
    int32_t alt_ssd_tok = 0;
    (void)second_best_token;

    while (gen < max_new_tokens && pos < max_seq - 1) {
        tok_hist[pos] = cur_tok;
        int rem_seq = max_seq - 1 - pos;
        int rem_gen = max_new_tokens - gen;
        int k = se->draft_k;
        if (have_alt_ssd) k = 1;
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
        int32_t alt0 = -1;
        verify_in[0] = cur_tok;
        if (have_ssd) {
            for (int j = 0; j < k; j++) {
                draft_toks[j] = ssd_draft[j];
                verify_in[j + 1] = ssd_draft[j];
            }
            alt0 = ssd_alt0;
            have_ssd = 0;
        } else if (have_alt_ssd) {
            draft_toks[0] = alt_ssd_tok;
            verify_in[1] = alt_ssd_tok;
            have_alt_ssd = 0;
        } else {
            if (se->draft_cpu) {
                while (cpu_synced_len < pos) {
                    cpu_forward_token(se->draft_cpu, tok_hist[cpu_synced_len], cpu_synced_len, NULL);
                    cpu_synced_len++;
                }
            }
            int32_t d_in = cur_tok;
            for (int j = 0; j < k; j++) {
                int need_alt = (se->draft_dev == SPEC_DRAFT_3WAY && j == 0);
                int32_t pred = need_alt
                    ? cpu_forward_token(se->draft_cpu, d_in, pos + j, se->logits_buf)
                    : draft_step(se, d_in, pos + j);
                if (need_alt) alt0 = second_best_token(se->logits_buf, se->draft_model->cfg.vocab_size, pred);
                draft_toks[j] = pred;
                verify_in[j + 1] = pred;
                d_in = pred;
            }
            if (se->draft_cpu) cpu_synced_len = pos + k;
        }
        se->total_drafted += k;

        /* Submit batched verification asynchronously, then overlap remaining devices */
        int32_t target_toks[8];
        gpu_forward_batch_tokens_submit(se->target_gpu, verify_in, k + 1, pos, target_toks);

        int can_ssd = (se->draft_cpu != NULL && !have_alt_ssd && k == se->draft_k &&
                       (pos + 2 * k + 1) < max_seq && (gen + k + 1) < max_new_tokens);
        int32_t pred_bonus = 0;
        int32_t next_ssd_alt0 = -1;
        if (can_ssd) {
            while (cpu_synced_len < pos + k) {
                int32_t tok_at = (cpu_synced_len < pos) ? tok_hist[cpu_synced_len]
                               : ((cpu_synced_len == pos) ? cur_tok : draft_toks[cpu_synced_len - pos - 1]);
                cpu_forward_token(se->draft_cpu, tok_at, cpu_synced_len, NULL);
                cpu_synced_len++;
            }
            se->ssd_attempts++;
            pred_bonus = cpu_forward_token(se->draft_cpu, draft_toks[k - 1], pos + k, NULL);
            int32_t d_next = pred_bonus;
            for (int j = 0; j < k; j++) {
                int need_alt = (se->draft_dev == SPEC_DRAFT_3WAY && j == 0);
                int32_t p = cpu_forward_token(se->draft_cpu, d_next, pos + k + 1 + j, need_alt ? se->logits_buf : NULL);
                if (need_alt) next_ssd_alt0 = second_best_token(se->logits_buf, se->draft_model->cfg.vocab_size, p);
                ssd_draft[j] = p;
                d_next = p;
            }
            cpu_synced_len = pos + 2 * k + 1;
        } else if (se->draft_dev == SPEC_DRAFT_3WAY && se->draft_cpu) {
            /* Catch up CPU KV behind current round in parallel with GT 740M */
            while (cpu_synced_len < pos) {
                cpu_forward_token(se->draft_cpu, tok_hist[cpu_synced_len], cpu_synced_len, NULL);
                cpu_synced_len++;
            }
        }

        /* 3rd Silicon Device (Intel HD 4000): incremental sync + fallback branch lookahead for alt0 */
        int ran_hd_alt = 0;
        int32_t hd_alt_pred = -1;
        if (se->draft_dev == SPEC_DRAFT_3WAY && se->draft_gpu && pos + 2 < max_seq) {
            if (gpu_synced_len < pos) {
                /* Catch up at most 2 committed tokens per verify window to avoid stalling GT 740M */
                int steps = pos - gpu_synced_len;
                if (steps > 2) steps = 2;
                for (int s = 0; s < steps; s++) {
                    gpu_forward_token(se->draft_gpu, tok_hist[gpu_synced_len], gpu_synced_len, NULL);
                    gpu_synced_len++;
                }
            }
            if (gpu_synced_len == pos && alt0 >= 0) {
                gpu_forward_token(se->draft_gpu, cur_tok, pos, NULL);
                gpu_synced_len = pos + 1;
                hd_alt_pred = gpu_forward_token(se->draft_gpu, alt0, pos + 1, NULL);
                ran_hd_alt = 1;
            }
        }

        gpu_forward_batch_wait(se->target_gpu);

        int all_accepted = 1;
        int32_t reject_j = -1;
        for (int j = 0; j < k; j++) {
            int32_t target_tok = target_toks[j];
            if (target_tok == draft_toks[j]) {
                out_tokens[gen++] = target_tok;
                se->total_accepted++;
                pos++;
                tok_hist[pos] = target_tok;
                if (gen >= max_new_tokens) { all_accepted = 0; break; }
            } else {
                out_tokens[gen++] = target_tok;
                cur_tok = target_tok;
                pos++;
                tok_hist[pos] = target_tok;
                all_accepted = 0;
                reject_j = j;
                if (cpu_synced_len > pos) cpu_synced_len = pos;
                break;
            }
        }
        if (all_accepted && gen < max_new_tokens && pos < max_seq - 1) {
            /* Bonus token from position pos! */
            int32_t bonus = target_toks[k];
            out_tokens[gen++] = bonus;
            if (can_ssd && bonus == pred_bonus) {
                have_ssd = 1;
                ssd_alt0 = next_ssd_alt0;
                se->ssd_hits++;
            } else {
                if (cpu_synced_len > pos + 1) cpu_synced_len = pos + 1;
                if (!can_ssd && se->draft_dev == SPEC_DRAFT_HD4000) {
                    draft_step(se, draft_toks[k - 1], pos);
                }
            }
            cur_tok = bonus;
            pos++;
            tok_hist[pos] = bonus;
        } else if (!all_accepted && ran_hd_alt && reject_j == 0 && cur_tok == alt0 &&
                   hd_alt_pred >= 0 && gen < max_new_tokens && pos < max_seq - 1) {
            have_alt_ssd = 1;
            alt_ssd_tok = hd_alt_pred;
            gpu_synced_len = pos + 1; /* HD 4000 KV already holds alt0 at (pos - 1) and pred step ready! */
            se->ssd_alt_hits++;
        }
    }

    se->elapsed_sec = now_sec() - t0;
    se->total_generated = gen;
    return gen;
}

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

    double t0 = now_sec();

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

    se->elapsed_sec = now_sec() - t0;
    se->total_generated = gen;
    return gen;
}
#endif
