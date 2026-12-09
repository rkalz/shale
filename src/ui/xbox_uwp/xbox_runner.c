#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_log.h"
#include "core/silicon_format.h"
#include "core/platform.h"
#include "core/bpe.h"
#include "backends/backend.h"
#include "backends/d3d12/d3d12_engine.h"
#include "bench/bench.h"
#include "eval/eval.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* g_backend_names[4] = { "d3d12", "jaguar_int8", "jaguar", "scalar" };

typedef struct {
    XboxJobType job;
    char        model_path[512];
    char        bpe_path[512];
    char        corpus_path[512];
    char        prompt[XBOX_MAX_PROMPT];
    char        backend[32];
    int         threads;
    int         max_tokens;
    int         train_size;
    int         train_steps;
    int         train_qat;
    int         train_grad_accum;
    int         train_dual;
    int         train_cpu_ga;
} PendingJob;

static CRITICAL_SECTION   g_run_cs;
static int                g_run_inited = 0;
static XboxRunnerSnapshot g_state;
static HANDLE             g_worker_thread = NULL;
static HANDLE             g_job_event = NULL;
static volatile LONG      g_shutdown = 0;
static PendingJob         g_pending;

const char* xbox_job_name(XboxJobType job) {
    switch (job) {
        case XBOX_JOB_NONE:         return "IDLE";
        case XBOX_JOB_SELF_TEST:    return "SELF-TEST";
        case XBOX_JOB_BACKENDS:     return "BACKENDS";
        case XBOX_JOB_BENCH_SHAPES: return "BENCH-SHAPES";
        case XBOX_JOB_BENCH:        return "BENCH";
        case XBOX_JOB_VERIFY:       return "VERIFY";
        case XBOX_JOB_EVAL:         return "EVAL";
        case XBOX_JOB_GENERATE:     return "GENERATE";
        case XBOX_JOB_TRAIN_CHECK:  return "TRAIN-CHECK";
        case XBOX_JOB_TRAIN:        return "TRAIN-GPU";
        default:                    return "UNKNOWN";
    }
}

static int ends_with_ci(const char* s, const char* ext) {
    size_t sl = strlen(s), el = strlen(ext);
    if (sl < el) return 0;
    return _stricmp(s + (sl - el), ext) == 0;
}

static void probe_sil_header(XboxFileEntry* ent) {
    FILE* f = fopen(ent->full_path, "rb");
    if (!f) return;
    SilConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    if (fread(&cfg, sizeof(SilConfig), 1, f) == 1 &&
        cfg.magic == SIL_MAGIC && cfg.version == SIL_VERSION) {
        ent->d_model = cfg.d_model;
        ent->n_layers = cfg.n_layers;
        ent->vocab_size = cfg.vocab_size;
        snprintf(ent->quant_name, sizeof(ent->quant_name), "%s", sil_quant_name(cfg.quant_type));
    }
    fclose(f);
}

static void probe_bpe_header(XboxFileEntry* ent) {
    FILE* f = fopen(ent->full_path, "rb");
    if (!f) return;
    uint32_t magic = 0;
    if (fread(&magic, sizeof(uint32_t), 1, f) == 1) {
        if (magic == BPE_MAGIC) {
            int32_t vs = 0;
            if (fread(&vs, sizeof(int32_t), 1, f) == 1 && vs > 0) ent->vocab_size = vs;
        } else if (magic == BPE2_MAGIC) {
            int32_t hdr[2] = {0, 0};
            if (fread(hdr, sizeof(int32_t), 2, f) == 2 && hdr[1] > 0) ent->vocab_size = hdr[1];
        }
    }
    fclose(f);
}

static void auto_match_bpe_locked(void) {
    if (g_state.sel_model < 0 || g_state.sel_model >= g_state.n_models) return;
    int32_t mv = g_state.models[g_state.sel_model].vocab_size;
    if (mv <= 0 || g_state.n_bpes <= 0) return;
    if (g_state.sel_bpe >= 0 && g_state.sel_bpe < g_state.n_bpes &&
        g_state.bpes[g_state.sel_bpe].vocab_size == mv) {
        return;
    }
    for (int i = 0; i < g_state.n_bpes; i++) {
        if (g_state.bpes[i].vocab_size == mv) {
            g_state.sel_bpe = i;
            return;
        }
    }
}

static void scan_dir_into(const char* dir_path, XboxRunnerSnapshot* st) {
    if (!dir_path || !dir_path[0]) return;
    char pattern[520];
    snprintf(pattern, sizeof(pattern), "%s\\*", dir_path);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileExA(pattern, FindExInfoBasic, &fd, FindExSearchNameMatch, NULL, 0);
    if (h == INVALID_HANDLE_VALUE) return;

    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        XboxFileEntry ent;
        memset(&ent, 0, sizeof(ent));
        snprintf(ent.name, sizeof(ent.name), "%s", fd.cFileName);
        snprintf(ent.full_path, sizeof(ent.full_path), "%s\\%s", dir_path, fd.cFileName);
        ent.size_bytes = ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;

        if (ends_with_ci(fd.cFileName, ".sil")) {
            ent.kind = 1;
            probe_sil_header(&ent);
            if (st->n_models < XBOX_MAX_FILES) st->models[st->n_models++] = ent;
        } else if (ends_with_ci(fd.cFileName, ".silbpe")) {
            ent.kind = 2;
            probe_bpe_header(&ent);
            if (st->n_bpes < XBOX_MAX_FILES) st->bpes[st->n_bpes++] = ent;
        } else if (ends_with_ci(fd.cFileName, ".txt")) {
            ent.kind = 3;
            if (st->n_corpora < XBOX_MAX_FILES) st->corpora[st->n_corpora++] = ent;
        } else if (ends_with_ci(fd.cFileName, ".silckpt")) {
            ent.kind = 4;
        }

        if (st->n_all_files < XBOX_MAX_FILES) {
            st->all_files[st->n_all_files++] = ent;
        }
    } while (FindNextFileA(h, &fd));

    FindClose(h);
}

void xbox_runner_rescan_files(void) {
    if (!g_run_inited) return;
    EnterCriticalSection(&g_run_cs);
    g_state.n_models = 0;
    g_state.n_bpes = 0;
    g_state.n_corpora = 0;
    g_state.n_all_files = 0;

    scan_dir_into(g_state.hw.local_dir, &g_state);
    if (g_state.hw.install_dir[0]) {
        char inst_models[520];
        snprintf(inst_models, sizeof(inst_models), "%s\\models", g_state.hw.install_dir);
        scan_dir_into(inst_models, &g_state);
    }

    if (g_state.sel_model >= g_state.n_models) g_state.sel_model = g_state.n_models > 0 ? 0 : -1;
    if (g_state.sel_model < 0 && g_state.n_models > 0) g_state.sel_model = 0;
    if (g_state.sel_bpe >= g_state.n_bpes) g_state.sel_bpe = g_state.n_bpes > 0 ? 0 : -1;
    if (g_state.sel_bpe < 0 && g_state.n_bpes > 0) g_state.sel_bpe = 0;
    if (g_state.sel_corpus >= g_state.n_corpora) g_state.sel_corpus = g_state.n_corpora > 0 ? 0 : -1;
    if (g_state.sel_corpus < 0 && g_state.n_corpora > 0) g_state.sel_corpus = 0;
    auto_match_bpe_locked();
    LeaveCriticalSection(&g_run_cs);
}

static void append_transcript(const char* text, size_t len) {
    if (!text || len == 0) return;
    EnterCriticalSection(&g_run_cs);
    size_t cur = strlen(g_state.transcript);
    if (cur + len >= XBOX_MAX_TRANSCRIPT - 1) {
        size_t keep = (XBOX_MAX_TRANSCRIPT / 2);
        if (cur > keep) {
            memmove(g_state.transcript, g_state.transcript + (cur - keep), keep);
            cur = keep;
            g_state.transcript[cur] = '\0';
        } else {
            cur = 0;
            g_state.transcript[0] = '\0';
        }
    }
    size_t copy_n = len;
    if (cur + copy_n >= XBOX_MAX_TRANSCRIPT) copy_n = XBOX_MAX_TRANSCRIPT - 1 - cur;
    memcpy(g_state.transcript + cur, text, copy_n);
    g_state.transcript[cur + copy_n] = '\0';
    LeaveCriticalSection(&g_run_cs);
}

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
} ChatCache;

static ChatCache g_chat_cache;

static void chat_cache_clear(void) {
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

static void push_recent_tok(int32_t recent[64], int* n_recent, int* rhead, int32_t id) {
    if (*n_recent < 64) {
        recent[(*n_recent)++] = id;
    } else {
        recent[*rhead] = id;
        *rhead = (*rhead + 1) & 63;
    }
}

static int run_interactive_generate(const PendingJob* pj) {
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
        chat_cache_clear();
        SilModel* m = sil_model_load(pj->model_path);
        SilBpe* bpe = bpe_load(pj->bpe_path);
        if (!m || !bpe) {
            xbox_log_printf("[XBOX] Failed to load model (%s) or bpe (%s).\n", pj->model_path, pj->bpe_path);
            if (m) sil_model_free(m);
            if (bpe) bpe_free(bpe);
            return 1;
        }
        if (bpe->vocab_size != m->cfg.vocab_size) {
            char msg[192];
            snprintf(msg, sizeof(msg), "[ERROR] Tokenizer vocab mismatch: bpe=%d vs model=%d",
                     bpe->vocab_size, m->cfg.vocab_size);
            xbox_log_printf("%s\n", msg);
            append_transcript("\n", 1);
            append_transcript(msg, strlen(msg));
            append_transcript("\n", 1);
            bpe_free(bpe);
            sil_model_free(m);
            return 1;
        }

        char kdir[520] = "kernels";
        EnterCriticalSection(&g_run_cs);
        if (g_state.hw.install_dir[0]) snprintf(kdir, sizeof(kdir), "%s\\kernels", g_state.hw.install_dir);
        LeaveCriticalSection(&g_run_cs);

#if SIL_HAVE_D3D12
        if (use_d3d12) {
            SilD3d12State* dg = d3d12_state_create_kv(m, SIL_KV_FP16, kdir);
            if (dg) {
                g_chat_cache.dg = dg;
            } else {
                xbox_log_printf("[XBOX] d3d12 unavailable; falling back to jaguar_int8.\n");
                use_d3d12 = 0;
            }
        }
#else
        use_d3d12 = 0;
#endif
        if (!use_d3d12) {
            int fast_int8 = (strcmp(pj->backend, "jaguar_int8") == 0) ? 1 : 0;
            SilEngine* eng = sil_engine_create_ex(m, pj->backend, pj->threads, fast_int8, SIL_KV_FP16, kdir);
            if (!eng) {
                xbox_log_printf("[XBOX] Failed to create engine '%s'.\n", pj->backend);
                bpe_free(bpe);
                sil_model_free(m);
                return 1;
            }
            g_chat_cache.eng = eng;
        }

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

    append_transcript("\n> ", 3);
    append_transcript(pj->prompt, strlen(pj->prompt));
    append_transcript("\n", 1);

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
    double t0 = sil_now_sec();
    for (int i = 0; i < pj->max_tokens && pos < m->cfg.max_seq_len - 1; i++) {
        EnterCriticalSection(&g_run_cs);
        int cancel = g_state.cancel_requested;
        LeaveCriticalSection(&g_run_cs);
        if (cancel || InterlockedCompareExchange(&g_shutdown, 0, 0)) break;

#if SIL_HAVE_D3D12
        if (g_chat_cache.dg) {
            d3d12_forward_token(g_chat_cache.dg, tok, pos, logits);
        } else
#endif
        {
            sil_engine_forward_token(g_chat_cache.eng, tok, pos, logits);
        }
        int32_t next = sample_rep_pen_argmax(logits, m->cfg.vocab_size, recent, n_recent, 1.15f);
        push_recent_tok(recent, &n_recent, &rhead, next);
        pos++;
        gen++;
        if (bpe_is_stop(bpe, next)) break;

        int32_t len = 0;
        const char* s = bpe_decode_token(bpe, next, &len);
        if (s && len > 0) append_transcript(s, (size_t)len);

        double dt = sil_now_sec() - t0;
        double tps = (dt > 1e-6) ? ((double)gen / dt) : 0.0;
        EnterCriticalSection(&g_run_cs);
        g_state.last_tok_s = tps;
        g_state.gen_tokens = gen;
        if (dt_pre > 1e-9 && n_pre > 0) g_state.last_prefill_tok_s = (double)n_pre / dt_pre;
        snprintf(g_state.status_text, sizeof(g_state.status_text),
                 "Generating (%s): %d tok | %.1f tok/s",
                 g_chat_cache.dg ? "d3d12" : sil_engine_name(g_chat_cache.eng), gen, tps);
        LeaveCriticalSection(&g_run_cs);
        tok = next;
    }

    double dt = sil_now_sec() - t0;
    double tps = (dt > 1e-6) ? ((double)gen / dt) : 0.0;
    double sp = g_chat_cache.eng ? sil_engine_ffn_sparsity(g_chat_cache.eng) : 0.0;
    xbox_log_printf("[GEN] %d tokens in %.3fs (%.2f tok/s | load=%.3fs | backend=%s | threads=%d | sparsity=%.1f%%)\n",
                    gen, dt, tps, load_sec,
                    g_chat_cache.dg ? "d3d12" : sil_engine_name(g_chat_cache.eng),
                    pj->threads, sp * 100.0);
    append_transcript("\n", 1);

    EnterCriticalSection(&g_run_cs);
    g_state.last_tok_s = tps;
    g_state.last_sparsity = sp;
    g_state.gen_tokens = gen;
    LeaveCriticalSection(&g_run_cs);

    free(logits);
    free(ptoks);
    return 0;
}

static void on_train_progress(int step, int total_steps, float loss, double tok_s, void* user) {
    (void)user;
    EnterCriticalSection(&g_run_cs);
    g_state.train_cur_step = step;
    g_state.train_loss = loss;
    g_state.last_tok_s = tok_s;
    if (g_state.train_loss_count < XBOX_PERF_SAMPLES) {
        g_state.train_loss_hist[g_state.train_loss_count++] = loss;
    } else {
        memmove(g_state.train_loss_hist, g_state.train_loss_hist + 1, (XBOX_PERF_SAMPLES - 1) * sizeof(float));
        g_state.train_loss_hist[XBOX_PERF_SAMPLES - 1] = loss;
    }
    snprintf(g_state.status_text, sizeof(g_state.status_text),
             "GCN 1.1 Train %d/%d | loss=%.4f | %.1f tok/s", step, total_steps, loss, tok_s);
    LeaveCriticalSection(&g_run_cs);
}

static int run_gpu_train(const PendingJob* pj, const char* kdir) {
    if (!pj->corpus_path[0] || !pj->bpe_path[0]) {
        xbox_log_printf("[TRAIN] Requires a .txt corpus and .silbpe tokenizer in LocalFolder.\n");
        return 1;
    }
    SilBpe* bpe = bpe_load(pj->bpe_path);
    if (!bpe) {
        xbox_log_printf("[TRAIN] Failed to load BPE %s\n", pj->bpe_path);
        return 1;
    }
    size_t n_toks = 0;
    int32_t* toks = bpe_encode_file(bpe, pj->corpus_path, 4u * 1024u * 1024u, &n_toks);
    if (!toks || n_toks < 256) {
        xbox_log_printf("[TRAIN] Corpus too small (%zu tokens).\n", n_toks);
        free(toks);
        bpe_free(bpe);
        return 1;
    }

    SilConfig cfg = {0};
    cfg.vocab_size = bpe->vocab_size;
    cfg.d_model    = (pj->train_size == 13) ? 320 : 160;
    cfg.n_layers   = (pj->train_size == 13) ? 10  : 4;
    cfg.n_heads    = (pj->train_size == 13) ? 10  : 5;
    cfg.n_kv_heads = (pj->train_size == 13) ? 2   : 1;
    cfg.head_dim   = 32;
    cfg.d_ff       = (pj->train_size == 13) ? 960 : 480;
    cfg.max_seq_len = 256;
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps    = 1e-5f;
    cfg.quant_type = SIL_QUANT_FP32;
    cfg.tied_embeddings = 1;

    SilTrainOpts opts = {0};
    opts.batch_size = 4;
    opts.seq_len = 128;
    opts.steps = pj->train_steps > 0 ? pj->train_steps : 200;
    opts.lr = (pj->train_size == 13) ? 8e-4f : 1.5e-3f;
    opts.min_lr = 1e-4f;
    opts.weight_decay = 0.01f;
    opts.grad_clip = 1.0f;
    opts.qat_t158 = pj->train_qat;
    opts.grad_accum = (pj->train_grad_accum > 1) ? pj->train_grad_accum : 1;
    opts.dual_gpu = pj->train_dual ? 1 : 0;
    opts.hd4000_ga = pj->train_cpu_ga;
    opts.eot_id = -1;
    opts.seed = 2026u;

    EnterCriticalSection(&g_run_cs);
    g_state.train_cur_step = 0;
    g_state.train_loss_count = 0;
    LeaveCriticalSection(&g_run_cs);

    SilModel* fp32 = d3d12_train_model(&cfg, toks, n_toks, &opts, kdir,
                                       &g_state.cancel_requested, on_train_progress, NULL);
    free(toks);
    bpe_free(bpe);
    if (!fp32) {
        xbox_log_printf("[TRAIN] D3D12 training failed (ensure Game Mode / D3D12 HW is active).\n");
        return 1;
    }

    char out_path[512];
    EnterCriticalSection(&g_run_cs);
    char ldir[512];
    snprintf(ldir, sizeof(ldir), "%s", g_state.hw.local_dir);
    LeaveCriticalSection(&g_run_cs);

    snprintf(out_path, sizeof(out_path), "%s\\shale_xbox_%dm_fp32.sil", ldir, pj->train_size);
    sil_model_save(fp32, out_path);
    SilModel* q4 = sil_model_quantize(fp32, SIL_QUANT_Q4_0);
    snprintf(out_path, sizeof(out_path), "%s\\shale_xbox_%dm_q4.sil", ldir, pj->train_size);
    sil_model_save(q4, out_path);
    SilModel* t158 = sil_model_quantize(fp32, SIL_QUANT_T158);
    snprintf(out_path, sizeof(out_path), "%s\\shale_xbox_%dm_t158.sil", ldir, pj->train_size);
    sil_model_save(t158, out_path);
    xbox_log_printf("[TRAIN] Saved shale_xbox_%dm_{fp32,q4,t158}.sil to LocalFolder!\n", pj->train_size);
    sil_model_free(t158);
    sil_model_free(q4);
    sil_model_free(fp32);
    xbox_runner_rescan_files();
    return 0;
}

static DWORD WINAPI worker_proc(LPVOID param) {
    (void)param;
    while (!InterlockedCompareExchange(&g_shutdown, 0, 0)) {
        WaitForSingleObject(g_job_event, INFINITE);
        if (InterlockedCompareExchange(&g_shutdown, 0, 0)) break;

        PendingJob pj;
        char kdir[520] = "kernels";
        EnterCriticalSection(&g_run_cs);
        pj = g_pending;
        if (g_state.hw.install_dir[0]) snprintf(kdir, sizeof(kdir), "%s\\kernels", g_state.hw.install_dir);
        g_state.busy = 1;
        g_state.cancel_requested = 0;
        g_state.active_job = pj.job;
        snprintf(g_state.status_text, sizeof(g_state.status_text), "Running %s...", xbox_job_name(pj.job));
        LeaveCriticalSection(&g_run_cs);

        int rc = 0;
        if (pj.job != XBOX_JOB_GENERATE) chat_cache_clear();
        xbox_log_printf("\n=== [XBOX RUN] %s ===\n", xbox_job_name(pj.job));
        switch (pj.job) {
            case XBOX_JOB_SELF_TEST:
                rc = cmd_self_test();
                break;
            case XBOX_JOB_BACKENDS:
                sil_backend_list_print();
                rc = 0;
                break;
            case XBOX_JOB_BENCH_SHAPES:
                rc = cmd_bench_shapes();
                break;
            case XBOX_JOB_BENCH:
                if (!pj.model_path[0]) {
                    xbox_log_printf("[BENCH] No .sil model selected. Upload a model to LocalFolder first.\n");
                    rc = 1;
                } else {
                    rc = cmd_bench(pj.model_path, NULL);
                }
                break;
            case XBOX_JOB_VERIFY:
                if (!pj.model_path[0]) {
                    xbox_log_printf("[VERIFY] No .sil model selected. Upload a model to LocalFolder first.\n");
                    rc = 1;
                } else {
                    rc = cmd_verify(pj.model_path, NULL);
                }
                break;
            case XBOX_JOB_EVAL:
                if (!pj.model_path[0] || !pj.bpe_path[0] || !pj.corpus_path[0]) {
                    xbox_log_printf("[EVAL] Requires model (.sil), tokenizer (.silbpe), and corpus (.txt).\n");
                    rc = 1;
                } else {
                    int fast_int8 = (strcmp(pj.backend, "jaguar_int8") == 0) ? 1 : 0;
                    rc = eval_run_suite_cpu(pj.model_path, pj.bpe_path, pj.corpus_path, fast_int8);
                }
                break;
            case XBOX_JOB_GENERATE:
                rc = run_interactive_generate(&pj);
                break;
            case XBOX_JOB_TRAIN_CHECK:
                rc = d3d12_train_sanity_check(kdir);
                break;
            case XBOX_JOB_TRAIN:
                rc = run_gpu_train(&pj, kdir);
                break;
            default:
                break;
        }

        EnterCriticalSection(&g_run_cs);
        g_state.busy = 0;
        g_state.active_job = XBOX_JOB_NONE;
        g_state.last_rc = rc;
        snprintf(g_state.status_text, sizeof(g_state.status_text), "%s %s (rc=%d)",
                 xbox_job_name(pj.job), (rc == 0) ? "finished" : "failed", rc);
        LeaveCriticalSection(&g_run_cs);
    }
    return 0;
}

void xbox_runner_init(const char* local_dir, const char* install_dir) {
    if (g_run_inited) return;
    InitializeCriticalSection(&g_run_cs);
    memset(&g_state, 0, sizeof(g_state));
    g_state.sel_model = -1;
    g_state.sel_bpe = -1;
    g_state.sel_corpus = -1;
    g_state.backend_idx = 0; /* d3d12 */
    g_state.num_threads = 6; /* Xbox One S: 6 Jaguar cores in Game Mode */
    g_state.max_new_tokens = 100;
    g_state.train_size = 2;
    g_state.train_steps = 200;
    g_state.train_qat = 1;
    g_state.train_grad_accum = 1;
    g_state.train_dual = 0;
    g_state.train_cpu_ga = 0;
    snprintf(g_state.prompt, sizeof(g_state.prompt), "Once upon a time, there was a little ");
    snprintf(g_state.status_text, sizeof(g_state.status_text), "Ready (Xbox One S Jaguar 6C + GCN 1.1 D3D12)");
    if (local_dir) {
        snprintf(g_state.hw.local_dir, sizeof(g_state.hw.local_dir), "%s", local_dir);
        if (local_dir[0]) SetCurrentDirectoryA(local_dir);
#if SIL_HAVE_D3D12
        if (local_dir[0]) sil_d3d12_set_override_kernel_dir(local_dir);
#endif
    }
    if (install_dir) {
        snprintf(g_state.hw.install_dir, sizeof(g_state.hw.install_dir), "%s", install_dir);
#if SIL_HAVE_D3D12
        if (install_dir[0]) {
            char kdir[520];
            snprintf(kdir, sizeof(kdir), "%s\\kernels", install_dir);
            sil_d3d12_set_default_kernel_dir(kdir);
        }
#endif
    }

    g_run_inited = 1;
    g_shutdown = 0;
    g_job_event = CreateEventA(NULL, FALSE, FALSE, NULL);
    g_worker_thread = CreateThread(NULL, 0, worker_proc, NULL, 0, NULL);
    if (g_worker_thread) SetThreadPriority(g_worker_thread, THREAD_PRIORITY_BELOW_NORMAL);
    xbox_runner_rescan_files();
}

void xbox_runner_shutdown(void) {
    if (!g_run_inited) return;
    InterlockedExchange(&g_shutdown, 1);
    EnterCriticalSection(&g_run_cs);
    g_state.cancel_requested = 1;
    LeaveCriticalSection(&g_run_cs);
    if (g_job_event) SetEvent(g_job_event);
    if (g_worker_thread) {
        WaitForSingleObject(g_worker_thread, 3000);
        CloseHandle(g_worker_thread);
        g_worker_thread = NULL;
    }
    if (g_job_event) { CloseHandle(g_job_event); g_job_event = NULL; }
    chat_cache_clear();
    DeleteCriticalSection(&g_run_cs);
    g_run_inited = 0;
}

void xbox_runner_set_hw_info(const char* gpu_name, uint32_t vram_mb, uint32_t shared_mb, int d3d12_hw_ok, int cpu_cores) {
    EnterCriticalSection(&g_run_cs);
    if (gpu_name) snprintf(g_state.hw.gpu_name, sizeof(g_state.hw.gpu_name), "%s", gpu_name);
    g_state.hw.gpu_vram_mb = vram_mb;
    g_state.hw.gpu_shared_mb = shared_mb;
    g_state.hw.d3d12_hw_ok = d3d12_hw_ok;
    g_state.hw.cpu_cores = cpu_cores;
    if (cpu_cores > 0 && cpu_cores <= 6 && g_state.num_threads > cpu_cores) {
        g_state.num_threads = cpu_cores;
    }
    if (!d3d12_hw_ok && g_state.backend_idx == 0) {
        g_state.backend_idx = 1; /* fallback to jaguar_int8 if App Mode */
    }
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_set_lan_info(const char* lan_ip, int http_port) {
    EnterCriticalSection(&g_run_cs);
    if (lan_ip) snprintf(g_state.hw.lan_ip, sizeof(g_state.hw.lan_ip), "%s", lan_ip);
    g_state.hw.http_port = http_port;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_push_telemetry(float cpu_total, const float core_pct[6], float mem_used_mb, uint32_t mem_limit_mb,
                                float gpu_vram_mb, uint32_t gpu_budget_mb, float gpu_compute_pct) {
    if (!g_run_inited) return;
    EnterCriticalSection(&g_run_cs);
    XboxPerfHistory* ph = &g_state.perf;
    int idx = ph->hist_head;
    ph->cpu_total_pct[idx] = cpu_total;
    for (int i = 0; i < 6; i++) ph->cpu_core_pct[i][idx] = core_pct ? core_pct[i] : 0.0f;
    ph->mem_used_mb[idx] = mem_used_mb;
    ph->mem_limit_mb = mem_limit_mb;
    ph->gpu_vram_mb[idx] = gpu_vram_mb;
    ph->gpu_budget_mb = gpu_budget_mb;
    ph->gpu_compute_pct[idx] = gpu_compute_pct;
    ph->tok_s_hist[idx] = g_state.busy ? (float)g_state.last_tok_s : 0.0f;
    ph->hist_head = (idx + 1) % XBOX_PERF_SAMPLES;
    if (ph->hist_count < XBOX_PERF_SAMPLES) ph->hist_count++;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_get_snapshot(XboxRunnerSnapshot* out) {
    if (!out) return;
    EnterCriticalSection(&g_run_cs);
    *out = g_state;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_select_model(int idx) {
    EnterCriticalSection(&g_run_cs);
    if (g_state.n_models > 0) {
        if (idx < 0) idx = g_state.n_models - 1;
        if (idx >= g_state.n_models) idx = 0;
        g_state.sel_model = idx;
        auto_match_bpe_locked();
    }
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_select_bpe(int idx) {
    EnterCriticalSection(&g_run_cs);
    if (g_state.n_bpes > 0) {
        if (idx < 0) idx = g_state.n_bpes - 1;
        if (idx >= g_state.n_bpes) idx = 0;
        g_state.sel_bpe = idx;
    }
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_select_corpus(int idx) {
    EnterCriticalSection(&g_run_cs);
    if (g_state.n_corpora > 0) {
        if (idx < 0) idx = g_state.n_corpora - 1;
        if (idx >= g_state.n_corpora) idx = 0;
        g_state.sel_corpus = idx;
    }
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_cycle_backend(int delta) {
    EnterCriticalSection(&g_run_cs);
    g_state.backend_idx = (g_state.backend_idx + delta + 4) % 4;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_set_backend_by_name(const char* name) {
    if (!name) return;
    EnterCriticalSection(&g_run_cs);
    for (int i = 0; i < 4; i++) {
        if (strcmp(g_backend_names[i], name) == 0) g_state.backend_idx = i;
    }
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_cycle_train_size(void) {
    EnterCriticalSection(&g_run_cs);
    g_state.train_size = (g_state.train_size == 2) ? 13 : 2;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_cycle_train_steps(int delta) {
    EnterCriticalSection(&g_run_cs);
    g_state.train_steps += delta;
    if (g_state.train_steps < 20) g_state.train_steps = 20;
    if (g_state.train_steps > 2000) g_state.train_steps = 2000;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_toggle_train_qat(void) {
    EnterCriticalSection(&g_run_cs);
    g_state.train_qat = !g_state.train_qat;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_toggle_train_dual(void) {
    EnterCriticalSection(&g_run_cs);
    g_state.train_dual = !g_state.train_dual;
    g_state.train_grad_accum = g_state.train_dual ? 6 : 1;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_adjust_threads(int delta) {
    EnterCriticalSection(&g_run_cs);
    int nt = g_state.num_threads + delta;
    if (nt < 1) nt = 1;
    if (nt > 6) nt = 6;
    g_state.num_threads = nt;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_set_threads(int n) {
    EnterCriticalSection(&g_run_cs);
    if (n < 1) n = 1;
    if (n > 6) n = 6;
    g_state.num_threads = n;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_set_max_tokens(int n) {
    EnterCriticalSection(&g_run_cs);
    if (n < 8) n = 8;
    if (n > 1024) n = 1024;
    g_state.max_new_tokens = n;
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_set_prompt(const char* text) {
    if (!text) return;
    EnterCriticalSection(&g_run_cs);
    snprintf(g_state.prompt, sizeof(g_state.prompt), "%s", text);
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_prompt_append_char(char ch) {
    if (ch < 32 || ch > 126) return;
    EnterCriticalSection(&g_run_cs);
    size_t l = strlen(g_state.prompt);
    if (l + 1 < XBOX_MAX_PROMPT) {
        g_state.prompt[l] = ch;
        g_state.prompt[l + 1] = '\0';
    }
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_prompt_backspace(void) {
    EnterCriticalSection(&g_run_cs);
    size_t l = strlen(g_state.prompt);
    if (l > 0) g_state.prompt[l - 1] = '\0';
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_prompt_clear(void) {
    EnterCriticalSection(&g_run_cs);
    g_state.prompt[0] = '\0';
    LeaveCriticalSection(&g_run_cs);
}

void xbox_runner_clear_transcript(void) {
    EnterCriticalSection(&g_run_cs);
    g_state.transcript[0] = '\0';
    LeaveCriticalSection(&g_run_cs);
}

static void resolve_local_or_path(const XboxRunnerSnapshot* st, const char* arg, char* out, size_t out_sz) {
    if (!arg || !arg[0]) { out[0] = '\0'; return; }
    if (strchr(arg, '\\') || strchr(arg, '/') || strchr(arg, ':')) {
        snprintf(out, out_sz, "%s", arg);
    } else {
        snprintf(out, out_sz, "%s\\%s", st->hw.local_dir, arg);
    }
}

int xbox_runner_start_job(XboxJobType job, const char* custom_model, const char* custom_bpe,
                          const char* custom_corpus, const char* custom_prompt,
                          const char* custom_backend, int custom_threads, int custom_tokens) {
    if (!g_run_inited) return -1;
    EnterCriticalSection(&g_run_cs);
    if (g_state.busy) {
        LeaveCriticalSection(&g_run_cs);
        return -1;
    }

    PendingJob pj;
    memset(&pj, 0, sizeof(pj));
    pj.job = job;

    if (custom_model && custom_model[0]) {
        resolve_local_or_path(&g_state, custom_model, pj.model_path, sizeof(pj.model_path));
    } else if (g_state.sel_model >= 0 && g_state.sel_model < g_state.n_models) {
        snprintf(pj.model_path, sizeof(pj.model_path), "%s", g_state.models[g_state.sel_model].full_path);
    }

    if (custom_bpe && custom_bpe[0]) {
        resolve_local_or_path(&g_state, custom_bpe, pj.bpe_path, sizeof(pj.bpe_path));
    } else if (g_state.sel_bpe >= 0 && g_state.sel_bpe < g_state.n_bpes) {
        snprintf(pj.bpe_path, sizeof(pj.bpe_path), "%s", g_state.bpes[g_state.sel_bpe].full_path);
    }

    if (custom_corpus && custom_corpus[0]) {
        resolve_local_or_path(&g_state, custom_corpus, pj.corpus_path, sizeof(pj.corpus_path));
    } else if (g_state.sel_corpus >= 0 && g_state.sel_corpus < g_state.n_corpora) {
        snprintf(pj.corpus_path, sizeof(pj.corpus_path), "%s", g_state.corpora[g_state.sel_corpus].full_path);
    }

    if (custom_prompt && custom_prompt[0]) {
        snprintf(pj.prompt, sizeof(pj.prompt), "%s", custom_prompt);
        snprintf(g_state.prompt, sizeof(g_state.prompt), "%s", custom_prompt);
    } else {
        snprintf(pj.prompt, sizeof(pj.prompt), "%s", g_state.prompt);
    }

    if (custom_backend && custom_backend[0]) {
        snprintf(pj.backend, sizeof(pj.backend), "%s", custom_backend);
    } else {
        snprintf(pj.backend, sizeof(pj.backend), "%s", g_backend_names[g_state.backend_idx % 4]);
    }

    pj.threads = (custom_threads >= 1 && custom_threads <= 6) ? custom_threads : g_state.num_threads;
    pj.max_tokens = (custom_tokens >= 8 && custom_tokens <= 1024) ? custom_tokens : g_state.max_new_tokens;
    pj.train_size = g_state.train_size;
    pj.train_steps = g_state.train_steps;
    pj.train_qat = g_state.train_qat;
    pj.train_grad_accum = g_state.train_grad_accum;
    pj.train_dual = g_state.train_dual;
    pj.train_cpu_ga = g_state.train_cpu_ga;

    g_pending = pj;
    g_state.busy = 1;
    g_state.active_job = job;
    g_state.last_tok_s = 0.0;
    g_state.last_prefill_tok_s = 0.0;
    g_state.last_sparsity = 0.0;
    g_state.gen_tokens = 0;
    g_state.train_cur_step = 0;
    g_state.train_loss = 0.0f;
    g_state.train_loss_count = 0;
    LeaveCriticalSection(&g_run_cs);

    SetEvent(g_job_event);
    return 0;
}

int xbox_runner_start_train_ex(const char* custom_corpus, const char* custom_bpe, int size_m, int steps, int qat,
                               int grad_accum, int dual_gpu, int cpu_ga) {
    if (!g_run_inited) return -1;
    EnterCriticalSection(&g_run_cs);
    if (size_m == 2 || size_m == 13) g_state.train_size = size_m;
    if (steps >= 10 && steps <= 5000) g_state.train_steps = steps;
    if (qat == 0 || qat == 1) g_state.train_qat = qat;
    g_state.train_grad_accum = (grad_accum >= 1 && grad_accum <= 32) ? grad_accum : 1;
    g_state.train_dual = dual_gpu ? 1 : 0;
    g_state.train_cpu_ga = (cpu_ga >= 0 && cpu_ga < 32) ? cpu_ga : 0;
    LeaveCriticalSection(&g_run_cs);
    return xbox_runner_start_job(XBOX_JOB_TRAIN, NULL, custom_bpe, custom_corpus, NULL, NULL, 0, 0);
}

int xbox_runner_start_train(const char* custom_corpus, const char* custom_bpe, int size_m, int steps, int qat) {
    return xbox_runner_start_train_ex(custom_corpus, custom_bpe, size_m, steps, qat, 1, 0, 0);
}

void xbox_runner_request_stop(void) {
    EnterCriticalSection(&g_run_cs);
    g_state.cancel_requested = 1;
    LeaveCriticalSection(&g_run_cs);
}
