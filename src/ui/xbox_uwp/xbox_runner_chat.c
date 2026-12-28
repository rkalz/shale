#include "ui/xbox_uwp/xbox_runner_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char           model_path[512];
    char           bpe_path[512];
    char           backend[32];
    int            threads;
    SilModel*      m;
    SilBpe*        bpe;
    SilEngine*     eng;
#if SIL_HAVE_D3D12
    SilD3d12State* dg;
#endif
} XboxChatCache;

static XboxChatCache g_chat_cache;

void xbox_runner_chat_cache_clear(void) {
#if SIL_HAVE_D3D12
    if (g_chat_cache.dg) { d3d12_state_free(g_chat_cache.dg); g_chat_cache.dg = NULL; }
#endif
    if (g_chat_cache.eng) { sil_engine_free(g_chat_cache.eng); g_chat_cache.eng = NULL; }
    if (g_chat_cache.bpe) { bpe_free(g_chat_cache.bpe); g_chat_cache.bpe = NULL; }
    if (g_chat_cache.m) { sil_model_free(g_chat_cache.m); g_chat_cache.m = NULL; }
    memset(&g_chat_cache, 0, sizeof(g_chat_cache));
}

static int32_t sample_rep_pen_argmax(float* logits, int32_t vocab_size,
                                     const int32_t* recent, int n_recent, float rep_pen) {
    if (rep_pen > 1.0f && recent && n_recent > 0) {
        for (int i = 0; i < n_recent; i++) {
            int32_t r = recent[i];
            if (r >= 0 && r < vocab_size) {
                logits[r] = (logits[r] > 0.0f) ? (logits[r] / rep_pen) : (logits[r] * rep_pen);
            }
        }
    }
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t v = 1; v < vocab_size; v++) {
        if (logits[v] > best_v) {
            best_v = logits[v];
            best = v;
        }
    }
    return best;
}

static int32_t sample_rep_pen_temp(float* logits, int32_t vocab_size, const int32_t* recent,
                                   int n_recent, float rep_pen, float temp, uint32_t* rng) {
    if (temp <= 0.01f) {
        return sample_rep_pen_argmax(logits, vocab_size, recent, n_recent, rep_pen);
    }
    if (rep_pen > 1.0f && n_recent > 0) {
        for (int i = 0; i < n_recent; i++) {
            int32_t r = recent[i];
            if (r >= 0 && r < vocab_size) {
                logits[r] = (logits[r] > 0.0f) ? (logits[r] / rep_pen) : (logits[r] * rep_pen);
            }
        }
    }
    float mx = logits[0];
    for (int32_t v = 1; v < vocab_size; v++) {
        if (logits[v] > mx) mx = logits[v];
    }
    float inv_t = 1.0f / temp;
    double sum = 0.0;
    for (int32_t v = 0; v < vocab_size; v++) {
        float p = expf((logits[v] - mx) * inv_t);
        logits[v] = p;
        sum += (double)p;
    }
    uint32_t x = *rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *rng = x;
    double u = ((double)(x & 0xFFFFFFu) / (double)0x1000000u) * sum;
    double acc = 0.0;
    for (int32_t v = 0; v < vocab_size; v++) {
        acc += (double)logits[v];
        if (acc >= u) return v;
    }
    return vocab_size - 1;
}

static void push_recent_tok(int32_t recent[64], int* n_recent, int* rhead, int32_t id) {
    if (*n_recent < 64) {
        recent[(*n_recent)++] = id;
    } else {
        recent[*rhead] = id;
        *rhead = (*rhead + 1) & 63;
    }
}

int xbox_runner_run_chat(const XboxPendingJob* pj) {
    if (!pj->model_path[0] || !pj->bpe_path[0]) {
        xbox_log_printf("[XBOX] Generate requires both a .sil model and .silbpe tokenizer.\n");
        return 1;
    }

    double t_load0 = sil_now_sec();
    int use_d3d12 = (strcmp(pj->backend, "d3d12") == 0) ? 1 : 0;
    int cache_hit = (g_chat_cache.m && g_chat_cache.bpe &&
                     strcmp(g_chat_cache.model_path, pj->model_path) == 0 &&
                     strcmp(g_chat_cache.bpe_path, pj->bpe_path) == 0 &&
                     strcmp(g_chat_cache.backend, pj->backend) == 0 &&
                     (use_d3d12 ? (g_chat_cache.dg != NULL) : (g_chat_cache.eng != NULL && g_chat_cache.threads == pj->threads)));

    if (!cache_hit) {
        xbox_runner_chat_cache_clear();
        const char* base_m = strrchr(pj->model_path, '\\');
        base_m = base_m ? (base_m + 1) : pj->model_path;
        int io_slot = xbox_runner_io_begin("LOAD", base_m, "LocalState", 0);
        SilModel* m = sil_model_load(pj->model_path);
        SilBpe* bpe = bpe_load(pj->bpe_path);
        if (!m || !bpe) {
            xbox_runner_io_end(io_slot, 0, 0);
            xbox_log_printf("[XBOX] Failed to load model (%s) or bpe (%s).\n", pj->model_path, pj->bpe_path);
            if (m) sil_model_free(m);
            if (bpe) bpe_free(bpe);
            return 1;
        }
        if (bpe->vocab_size != m->cfg.vocab_size) {
            xbox_runner_io_end(io_slot, 0, 0);
            char msg[192];
            snprintf(msg, sizeof(msg), "[ERROR] Tokenizer vocab mismatch: bpe=%d vs model=%d",
                     bpe->vocab_size, m->cfg.vocab_size);
            xbox_log_printf("%s\n", msg);
            xbox_runner_append_transcript("\n", 1);
            xbox_runner_append_transcript(msg, strlen(msg));
            xbox_runner_append_transcript("\n", 1);
            bpe_free(bpe);
            sil_model_free(m);
            return 1;
        }

        char kdir[520] = "kernels";
        EnterCriticalSection(&g_xbox_run_cs);
        if (g_xbox_state.hw.install_dir[0]) snprintf(kdir, sizeof(kdir), "%s\\kernels", g_xbox_state.hw.install_dir);
        LeaveCriticalSection(&g_xbox_run_cs);

        const char* cpu_backend = pj->backend;
#if SIL_HAVE_D3D12
        if (use_d3d12) {
            SilD3d12State* dg = d3d12_state_create_kv(m, SIL_KV_FP16, kdir);
            if (dg) {
                g_chat_cache.dg = dg;
            } else {
                xbox_log_printf("[XBOX] d3d12 unavailable; falling back to jaguar_int8.\n");
                cpu_backend = "jaguar_int8";
                use_d3d12 = 0;
            }
        }
#else
        use_d3d12 = 0;
#endif
        if (!use_d3d12) {
            int fast_int8 = (strcmp(cpu_backend, "jaguar_int8") == 0) ? 1 : 0;
            SilEngine* eng = sil_engine_create_ex(m, cpu_backend, pj->threads, fast_int8, SIL_KV_FP16, kdir);
            if (!eng) {
                xbox_runner_io_end(io_slot, 0, 0);
                xbox_log_printf("[XBOX] Failed to create engine '%s'.\n", cpu_backend);
                bpe_free(bpe);
                sil_model_free(m);
                return 1;
            }
            g_chat_cache.eng = eng;
        }

        xbox_runner_io_end(io_slot, (uint64_t)sil_model_active_bytes(m), 1);
        g_chat_cache.m = m;
        g_chat_cache.bpe = bpe;
        g_chat_cache.threads = pj->threads;
        snprintf(g_chat_cache.model_path, sizeof(g_chat_cache.model_path), "%s", pj->model_path);
        snprintf(g_chat_cache.bpe_path, sizeof(g_chat_cache.bpe_path), "%s", pj->bpe_path);
        snprintf(g_chat_cache.backend, sizeof(g_chat_cache.backend), "%s", pj->backend);
    } else {
#if SIL_HAVE_D3D12
        if (g_chat_cache.dg) d3d12_state_reset_kv(g_chat_cache.dg);
#endif
        if (g_chat_cache.eng) sil_engine_reset_kv(g_chat_cache.eng);
    }
    double load_sec = sil_now_sec() - t_load0;

    SilModel* m = g_chat_cache.m;
    SilBpe* bpe = g_chat_cache.bpe;
    int32_t cap = m->cfg.max_seq_len > 512 ? m->cfg.max_seq_len : 512;
    int32_t* ptoks = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    float* logits = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
    int use_bos = (bpe->add_bos && bpe->bos_id >= 0 && cap > 1) ? 1 : 0;
    int32_t off = use_bos ? 1 : 0;
    int32_t n_enc = bpe_encode(bpe, pj->prompt, strlen(pj->prompt), ptoks + off, cap - off);
    int32_t plen = 0;
    if (n_enc <= 0) {
        ptoks[0] = use_bos ? bpe->bos_id : ((bpe->eos_id >= 0) ? bpe->eos_id : 0);
        plen = 1;
    } else if (use_bos) {
        if (ptoks[1] == bpe->bos_id) {
            memmove(ptoks, ptoks + 1, (size_t)n_enc * sizeof(int32_t));
            plen = n_enc;
        } else {
            ptoks[0] = bpe->bos_id;
            plen = n_enc + 1;
        }
    } else {
        plen = n_enc;
    }

    xbox_runner_append_transcript("\n> ", 3);
    xbox_runner_append_transcript(pj->prompt, strlen(pj->prompt));
    xbox_runner_append_transcript("\n", 1);

    int32_t recent[64];
    int n_recent = 0;
    int rhead = 0;
    for (int32_t pi = 0; pi < plen; pi++) push_recent_tok(recent, &n_recent, &rhead, ptoks[pi]);

    int32_t pos = 0;
    int n_pre = plen - 1;
    if (n_pre > m->cfg.max_seq_len - 1) n_pre = m->cfg.max_seq_len - 1;
    if (n_pre < 0) n_pre = 0;

    double dt_pre = 0.0;
    if (n_pre > 0) {
        double tp0 = sil_now_sec();
#if SIL_HAVE_D3D12
        if (g_chat_cache.dg) d3d12_prefill_tokens(g_chat_cache.dg, ptoks, n_pre, 0);
        else
#endif
        sil_engine_prefill(g_chat_cache.eng, ptoks, n_pre, 0);
        dt_pre = sil_now_sec() - tp0;
        pos = n_pre;
    }

    int32_t tok = ptoks[n_pre];
    int gen = 0;
    uint32_t rng = sil_seed_from_clock();
    double t0 = sil_now_sec();
    for (int i = 0; i < pj->max_tokens && pos < m->cfg.max_seq_len - 1; i++) {
        EnterCriticalSection(&g_xbox_run_cs);
        int cancel = g_xbox_state.cancel_requested;
        LeaveCriticalSection(&g_xbox_run_cs);
        if (cancel || InterlockedCompareExchange(&g_xbox_shutdown, 0, 0)) break;

#if SIL_HAVE_D3D12
        if (g_chat_cache.dg) {
            d3d12_forward_token(g_chat_cache.dg, tok, pos, logits);
        } else
#endif
        {
            sil_engine_forward_token(g_chat_cache.eng, tok, pos, logits);
        }
        int32_t next = sample_rep_pen_temp(logits, m->cfg.vocab_size, recent, n_recent, 1.15f, pj->chat_temp, &rng);
        push_recent_tok(recent, &n_recent, &rhead, next);
        pos++;
        gen++;
        if (bpe_is_stop(bpe, next)) break;

        int32_t len = 0;
        const char* s = bpe_decode_token(bpe, next, &len);
        if (s && len > 0) xbox_runner_append_transcript(s, (size_t)len);

        double dt = sil_now_sec() - t0;
        double tps = (dt > 1e-6) ? ((double)gen / dt) : 0.0;
        EnterCriticalSection(&g_xbox_run_cs);
        g_xbox_state.last_tok_s = tps;
        g_xbox_state.gen_tokens = gen;
        if (dt_pre > 1e-9 && n_pre > 0) g_xbox_state.last_prefill_tok_s = (double)n_pre / dt_pre;
        snprintf(g_xbox_state.status_text, sizeof(g_xbox_state.status_text),
                 "Generating (%s): %d tok | %.1f tok/s",
                 g_chat_cache.dg ? "d3d12" : sil_engine_name(g_chat_cache.eng), gen, tps);
        LeaveCriticalSection(&g_xbox_run_cs);
        tok = next;
    }

    double dt = sil_now_sec() - t0;
    double tps = (dt > 1e-6) ? ((double)gen / dt) : 0.0;
    double pre_tps = (dt_pre > 1e-9 && n_pre > 0) ? ((double)n_pre / dt_pre) : 0.0;
    double sp = g_chat_cache.eng ? sil_engine_ffn_sparsity(g_chat_cache.eng) : 0.0;
    xbox_log_printf("[GEN] %d tokens in %.3fs (%.2f tok/s | prefill=%.1f tok/s (%d tok) | load=%.3fs | backend=%s | temp=%.1f | sparsity=%.1f%%)\n",
                    gen, dt, tps, pre_tps, n_pre, load_sec,
                    g_chat_cache.dg ? "d3d12" : sil_engine_name(g_chat_cache.eng),
                    pj->chat_temp, sp * 100.0);
    xbox_runner_append_transcript("\n", 1);

    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.last_tok_s = tps;
    if (pre_tps > 0.0) g_xbox_state.last_prefill_tok_s = pre_tps;
    g_xbox_state.last_sparsity = sp;
    g_xbox_state.gen_tokens = gen;
    LeaveCriticalSection(&g_xbox_run_cs);

    free(logits);
    free(ptoks);
    return 0;
}
