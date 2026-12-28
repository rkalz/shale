#include "ui/xbox_uwp/xbox_runner_internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

void xbox_runner_select_model(int idx) {
    EnterCriticalSection(&g_xbox_run_cs);
    if (g_xbox_state.n_models > 0) {
        if (idx < 0) idx = g_xbox_state.n_models - 1;
        if (idx >= g_xbox_state.n_models) idx = 0;
        g_xbox_state.sel_model = idx;
        xbox_runner_auto_match_bpe_locked();
    }
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_select_bpe(int idx) {
    EnterCriticalSection(&g_xbox_run_cs);
    if (g_xbox_state.n_bpes > 0) {
        if (idx < 0) idx = g_xbox_state.n_bpes - 1;
        if (idx >= g_xbox_state.n_bpes) idx = 0;
        g_xbox_state.sel_bpe = idx;
    }
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_select_train_bpe(int idx) {
    EnterCriticalSection(&g_xbox_run_cs);
    if (g_xbox_state.n_bpes > 0) {
        if (idx < 0) idx = g_xbox_state.n_bpes - 1;
        if (idx >= g_xbox_state.n_bpes) idx = 0;
        g_xbox_state.sel_train_bpe = idx;
    }
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_select_corpus(int idx) {
    EnterCriticalSection(&g_xbox_run_cs);
    if (g_xbox_state.n_corpora > 0) {
        if (idx < 0) idx = g_xbox_state.n_corpora - 1;
        if (idx >= g_xbox_state.n_corpora) idx = 0;
        g_xbox_state.sel_corpus = idx;
    }
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_cycle_backend(int delta) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.backend_idx = (g_xbox_state.backend_idx + delta + 4) % 4;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_set_backend_by_name(const char* name) {
    if (!name) return;
    EnterCriticalSection(&g_xbox_run_cs);
    for (int i = 0; i < 4; i++) {
        if (strcmp(g_xbox_backend_names[i], name) == 0) g_xbox_state.backend_idx = i;
    }
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_cycle_train_size(void) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_size = (g_xbox_state.train_size == 2) ? 13 : ((g_xbox_state.train_size == 13) ? 25 : 2);
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_set_train_batch(int batch) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_batch = (batch >= 1 && batch <= 16) ? batch : 4;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_set_train_seq_len(int seq_len) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_seq_len = (seq_len >= 64 && seq_len <= 256) ? seq_len : 128;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_cycle_train_steps(int delta) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_steps += delta;
    if (g_xbox_state.train_steps < 20) g_xbox_state.train_steps = 20;
    if (g_xbox_state.train_steps > 2000) g_xbox_state.train_steps = 2000;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_toggle_train_qat(void) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_qat = !g_xbox_state.train_qat;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_toggle_train_dual(void) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_dual = !g_xbox_state.train_dual;
    if (g_xbox_state.train_dual && g_xbox_state.train_grad_accum < 12) {
        g_xbox_state.train_grad_accum = 12;
    }
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_toggle_train_opt(void) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_opt = !g_xbox_state.train_opt;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_toggle_train_resume(void) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_resume = !g_xbox_state.train_resume;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_set_train_adv(int opt, int resume, int profile, int ckpt_every, int eval_every) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_opt = opt ? 1 : 0;
    g_xbox_state.train_resume = resume ? 1 : 0;
    g_xbox_state.train_profile = profile ? 1 : 0;
    g_xbox_state.train_ckpt_every = (ckpt_every >= 0) ? ckpt_every : 50;
    g_xbox_state.train_eval_every = (eval_every >= 0) ? eval_every : 25;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_cycle_train_ga(int delta) {
    static const int k_gas[5] = { 1, 4, 6, 8, 12 };
    EnterCriticalSection(&g_xbox_run_cs);
    int idx = 0;
    for (int i = 0; i < 5; i++) {
        if (k_gas[i] == g_xbox_state.train_grad_accum) { idx = i; break; }
    }
    idx = (idx + delta + 5) % 5;
    g_xbox_state.train_grad_accum = k_gas[idx];
    if (g_xbox_state.train_grad_accum < 2) g_xbox_state.train_dual = 0;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_cycle_max_tokens(int delta) {
    static const int k_toks[4] = { 64, 100, 160, 256 };
    EnterCriticalSection(&g_xbox_run_cs);
    int idx = 1;
    for (int i = 0; i < 4; i++) {
        if (k_toks[i] == g_xbox_state.max_new_tokens) { idx = i; break; }
    }
    idx = (idx + delta + 4) % 4;
    g_xbox_state.max_new_tokens = k_toks[idx];
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_cycle_chat_temp(int delta) {
    static const float k_temps[4] = { 0.0f, 0.4f, 0.7f, 1.0f };
    EnterCriticalSection(&g_xbox_run_cs);
    int idx = 0;
    for (int i = 0; i < 4; i++) {
        if (fabsf(k_temps[i] - g_xbox_state.chat_temp) < 0.05f) { idx = i; break; }
    }
    idx = (idx + delta + 4) % 4;
    g_xbox_state.chat_temp = k_temps[idx];
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_set_chat_temp(float temp) {
    EnterCriticalSection(&g_xbox_run_cs);
    if (temp < 0.0f) temp = 0.0f;
    if (temp > 2.0f) temp = 2.0f;
    g_xbox_state.chat_temp = temp;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_adjust_threads(int delta) {
    EnterCriticalSection(&g_xbox_run_cs);
    int nt = g_xbox_state.num_threads + delta;
    if (nt < 1) nt = 1;
    if (nt > 6) nt = 6;
    g_xbox_state.num_threads = nt;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_set_threads(int n) {
    EnterCriticalSection(&g_xbox_run_cs);
    if (n < 1) n = 1;
    if (n > 6) n = 6;
    g_xbox_state.num_threads = n;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_set_max_tokens(int n) {
    EnterCriticalSection(&g_xbox_run_cs);
    if (n < 8) n = 8;
    if (n > 1024) n = 1024;
    g_xbox_state.max_new_tokens = n;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_set_prompt(const char* text) {
    if (!text) return;
    EnterCriticalSection(&g_xbox_run_cs);
    snprintf(g_xbox_state.prompt, sizeof(g_xbox_state.prompt), "%s", text);
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_prompt_append_char(char ch) {
    if (ch < 32 || ch > 126) return;
    EnterCriticalSection(&g_xbox_run_cs);
    size_t l = strlen(g_xbox_state.prompt);
    if (l + 1 < XBOX_MAX_PROMPT) {
        g_xbox_state.prompt[l] = ch;
        g_xbox_state.prompt[l + 1] = '\0';
    }
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_prompt_backspace(void) {
    EnterCriticalSection(&g_xbox_run_cs);
    size_t l = strlen(g_xbox_state.prompt);
    if (l > 0) g_xbox_state.prompt[l - 1] = '\0';
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_prompt_clear(void) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.prompt[0] = '\0';
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_clear_transcript(void) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.transcript[0] = '\0';
    LeaveCriticalSection(&g_xbox_run_cs);
}

int xbox_runner_start_job(XboxJobType job, const char* custom_model, const char* custom_bpe,
                          const char* custom_corpus, const char* custom_prompt,
                          const char* custom_backend, int custom_threads, int custom_tokens) {
    if (!g_xbox_run_inited) return -1;
    EnterCriticalSection(&g_xbox_run_cs);
    if (g_xbox_state.busy) {
        LeaveCriticalSection(&g_xbox_run_cs);
        return -1;
    }

    XboxPendingJob pj;
    memset(&pj, 0, sizeof(pj));
    pj.job = job;

    if (custom_model && custom_model[0]) {
        xbox_runner_resolve_path(&g_xbox_state, custom_model, pj.model_path, sizeof(pj.model_path));
    } else if (g_xbox_state.sel_model >= 0 && g_xbox_state.sel_model < g_xbox_state.n_models) {
        snprintf(pj.model_path, sizeof(pj.model_path), "%s", g_xbox_state.models[g_xbox_state.sel_model].full_path);
    }

    if (custom_bpe && custom_bpe[0]) {
        xbox_runner_resolve_path(&g_xbox_state, custom_bpe, pj.bpe_path, sizeof(pj.bpe_path));
    } else if (job == XBOX_JOB_TRAIN && g_xbox_state.sel_train_bpe >= 0 && g_xbox_state.sel_train_bpe < g_xbox_state.n_bpes) {
        snprintf(pj.bpe_path, sizeof(pj.bpe_path), "%s", g_xbox_state.bpes[g_xbox_state.sel_train_bpe].full_path);
    } else if (g_xbox_state.sel_bpe >= 0 && g_xbox_state.sel_bpe < g_xbox_state.n_bpes) {
        snprintf(pj.bpe_path, sizeof(pj.bpe_path), "%s", g_xbox_state.bpes[g_xbox_state.sel_bpe].full_path);
    }

    if (custom_corpus && custom_corpus[0]) {
        xbox_runner_resolve_path(&g_xbox_state, custom_corpus, pj.corpus_path, sizeof(pj.corpus_path));
    } else if (g_xbox_state.sel_corpus >= 0 && g_xbox_state.sel_corpus < g_xbox_state.n_corpora) {
        snprintf(pj.corpus_path, sizeof(pj.corpus_path), "%s", g_xbox_state.corpora[g_xbox_state.sel_corpus].full_path);
    }

    if (custom_prompt && custom_prompt[0]) {
        snprintf(pj.prompt, sizeof(pj.prompt), "%s", custom_prompt);
        snprintf(g_xbox_state.prompt, sizeof(g_xbox_state.prompt), "%s", custom_prompt);
    } else {
        snprintf(pj.prompt, sizeof(pj.prompt), "%s", g_xbox_state.prompt);
    }

    if (custom_backend && custom_backend[0]) {
        snprintf(pj.backend, sizeof(pj.backend), "%s", custom_backend);
    } else {
        snprintf(pj.backend, sizeof(pj.backend), "%s", g_xbox_backend_names[g_xbox_state.backend_idx % 4]);
    }

    pj.threads = (custom_threads >= 1 && custom_threads <= 6) ? custom_threads : g_xbox_state.num_threads;
    pj.max_tokens = (custom_tokens >= 8 && custom_tokens <= 1024) ? custom_tokens : g_xbox_state.max_new_tokens;
    pj.chat_temp = g_xbox_state.chat_temp;
    pj.train_size = g_xbox_state.train_size;
    pj.train_batch = g_xbox_state.train_batch;
    pj.train_seq_len = g_xbox_state.train_seq_len;
    pj.train_steps = g_xbox_state.train_steps;
    pj.train_qat = g_xbox_state.train_qat;
    pj.train_grad_accum = g_xbox_state.train_grad_accum;
    pj.train_dual = g_xbox_state.train_dual;
    pj.train_cpu_ga = g_xbox_state.train_cpu_ga;
    pj.train_opt = g_xbox_state.train_opt;
    pj.train_resume = g_xbox_state.train_resume;
    pj.train_profile = g_xbox_state.train_profile;
    pj.train_ckpt_every = g_xbox_state.train_ckpt_every;
    pj.train_eval_every = g_xbox_state.train_eval_every;

    g_xbox_pending = pj;
    g_xbox_state.busy = 1;
    g_xbox_state.active_job = job;
    g_xbox_state.last_tok_s = 0.0;
    g_xbox_state.last_prefill_tok_s = 0.0;
    g_xbox_state.last_sparsity = 0.0;
    g_xbox_state.gen_tokens = 0;
    g_xbox_state.train_cur_step = 0;
    g_xbox_state.train_loss = 0.0f;
    g_xbox_state.train_loss_count = 0;
    g_xbox_state.train_split_gpu = 0;
    g_xbox_state.train_split_cpu = 0;
    g_xbox_state.train_gpu_ms = 0.0;
    g_xbox_state.train_cpu_ms = 0.0;
    LeaveCriticalSection(&g_xbox_run_cs);

    {
        int ttab = (job == XBOX_JOB_GENERATE) ? 2 : ((job == XBOX_JOB_TRAIN || job == XBOX_JOB_TRAIN_CHECK) ? 3 : 0);
        char ttl[48];
        snprintf(ttl, sizeof(ttl), "%s Started", xbox_job_name(job));
        xbox_runner_push_toast(ttab, 0, ttl, "Running in background...");
    }

    SetEvent(g_xbox_job_event);
    return 0;
}

int xbox_runner_start_train_ex(const char* custom_corpus, const char* custom_bpe, int size_m, int steps, int qat,
                               int grad_accum, int dual_gpu, int cpu_ga) {
    if (!g_xbox_run_inited) return -1;
    EnterCriticalSection(&g_xbox_run_cs);
    if (size_m == 2 || size_m == 13 || size_m == 25) g_xbox_state.train_size = size_m;
    if (steps >= 10 && steps <= 5000) g_xbox_state.train_steps = steps;
    if (qat == 0 || qat == 1) g_xbox_state.train_qat = qat;
    g_xbox_state.train_grad_accum = (grad_accum >= 1 && grad_accum <= 32) ? grad_accum : 1;
    g_xbox_state.train_dual = dual_gpu ? 1 : 0;
    g_xbox_state.train_cpu_ga = (cpu_ga >= 0 && cpu_ga < 32) ? cpu_ga : 0;
    LeaveCriticalSection(&g_xbox_run_cs);
    return xbox_runner_start_job(XBOX_JOB_TRAIN, NULL, custom_bpe, custom_corpus, NULL, NULL, 0, 0);
}

int xbox_runner_start_train(const char* custom_corpus, const char* custom_bpe, int size_m, int steps, int qat) {
    return xbox_runner_start_train_ex(custom_corpus, custom_bpe, size_m, steps, qat, 1, 0, 0);
}

int xbox_runner_start_spec(const char* model, const char* draft, const char* bpe,
                           const char* draft_dev, int k, int tokens,
                           const char* prompt, int verify) {
    if (!g_xbox_run_inited) return -1;
    EnterCriticalSection(&g_xbox_run_cs);
    if (g_xbox_state.busy) {
        LeaveCriticalSection(&g_xbox_run_cs);
        return -1;
    }
    XboxPendingJob pj;
    memset(&pj, 0, sizeof(pj));
    pj.job = XBOX_JOB_SPEC;
    if (model && model[0]) xbox_runner_resolve_path(&g_xbox_state, model, pj.model_path, sizeof(pj.model_path));
    else if (g_xbox_state.sel_model >= 0 && g_xbox_state.sel_model < g_xbox_state.n_models)
        snprintf(pj.model_path, sizeof(pj.model_path), "%s", g_xbox_state.models[g_xbox_state.sel_model].full_path);
    if (draft && draft[0]) xbox_runner_resolve_path(&g_xbox_state, draft, pj.draft_path, sizeof(pj.draft_path));
    if (bpe && bpe[0]) xbox_runner_resolve_path(&g_xbox_state, bpe, pj.bpe_path, sizeof(pj.bpe_path));
    else if (g_xbox_state.sel_bpe >= 0 && g_xbox_state.sel_bpe < g_xbox_state.n_bpes)
        snprintf(pj.bpe_path, sizeof(pj.bpe_path), "%s", g_xbox_state.bpes[g_xbox_state.sel_bpe].full_path);
    snprintf(pj.prompt, sizeof(pj.prompt), "%s", (prompt && prompt[0]) ? prompt : "The history of science shows that ");
    snprintf(pj.backend, sizeof(pj.backend), "%s", (draft_dev && draft_dev[0]) ? draft_dev : "jaguar");
    pj.threads = g_xbox_state.num_threads;
    pj.max_tokens = (tokens >= 8 && tokens <= 512) ? tokens : 64;
    pj.spec_k = (k >= 1 && k <= 7) ? k : 4;
    pj.spec_verify = verify ? 1 : 0;

    g_xbox_pending = pj;
    g_xbox_state.busy = 1;
    g_xbox_state.cancel_requested = 0;
    g_xbox_state.active_job = XBOX_JOB_SPEC;
    snprintf(g_xbox_state.status_text, sizeof(g_xbox_state.status_text), "Running SPEC...");
    LeaveCriticalSection(&g_xbox_run_cs);
    SetEvent(g_xbox_job_event);
    return 0;
}

void xbox_runner_request_stop(void) {
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.cancel_requested = 1;
    LeaveCriticalSection(&g_xbox_run_cs);
}
