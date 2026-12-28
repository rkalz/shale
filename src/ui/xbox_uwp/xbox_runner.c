#include "ui/xbox_uwp/xbox_runner_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char*        g_xbox_backend_names[4] = { "d3d12", "jaguar_int8", "jaguar", "scalar" };
CRITICAL_SECTION   g_xbox_run_cs;
int                g_xbox_run_inited = 0;
XboxRunnerSnapshot g_xbox_state;
static HANDLE      g_worker_thread = NULL;
HANDLE             g_xbox_job_event = NULL;
volatile LONG      g_xbox_shutdown = 0;
static volatile LONG64 g_mem_bytes_acc = 0;
static volatile LONG64 g_net_bytes_acc = 0;
static double      g_last_tel_sec = 0.0;
XboxPendingJob     g_xbox_pending;

const char* xbox_job_name(XboxJobType job) {
    switch (job) {
        case XBOX_JOB_NONE:         return "IDLE";
        case XBOX_JOB_SELF_TEST:    return "SELF-TEST";
        case XBOX_JOB_BACKENDS:     return "BACKENDS";
        case XBOX_JOB_BENCH_SHAPES: return "BENCH-SHAPES";
        case XBOX_JOB_BENCH:        return "BENCH";
        case XBOX_JOB_VERIFY:       return "VERIFY";
        case XBOX_JOB_EVAL:         return "EVAL";
        case XBOX_JOB_EVAL_USEFUL:  return "EVAL-USEFUL";
        case XBOX_JOB_GENERATE:     return "GENERATE";
        case XBOX_JOB_SPEC:         return "SPEC";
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

void xbox_runner_probe_sil_header(XboxFileEntry* ent) {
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

void xbox_runner_probe_bpe_header(XboxFileEntry* ent) {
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

void xbox_runner_auto_match_bpe_locked(void) {
    if (g_xbox_state.sel_model < 0 || g_xbox_state.sel_model >= g_xbox_state.n_models) return;
    int32_t mv = g_xbox_state.models[g_xbox_state.sel_model].vocab_size;
    if (mv <= 0 || g_xbox_state.n_bpes <= 0) return;
    if (g_xbox_state.sel_bpe >= 0 && g_xbox_state.sel_bpe < g_xbox_state.n_bpes &&
        g_xbox_state.bpes[g_xbox_state.sel_bpe].vocab_size == mv) {
        return;
    }
    for (int i = 0; i < g_xbox_state.n_bpes; i++) {
        if (g_xbox_state.bpes[i].vocab_size == mv) {
            g_xbox_state.sel_bpe = i;
            return;
        }
    }
}

static void auto_match_train_bpe_locked(void) {
    if (g_xbox_state.n_bpes <= 0) {
        g_xbox_state.sel_train_bpe = -1;
        return;
    }
    if (g_xbox_state.sel_train_bpe >= 0 && g_xbox_state.sel_train_bpe < g_xbox_state.n_bpes &&
        g_xbox_state.bpes[g_xbox_state.sel_train_bpe].vocab_size > 0 &&
        g_xbox_state.bpes[g_xbox_state.sel_train_bpe].vocab_size <= 8192) {
        return;
    }
    int best = -1;
    int32_t best_v = 0;
    for (int i = 0; i < g_xbox_state.n_bpes; i++) {
        int32_t v = g_xbox_state.bpes[i].vocab_size;
        if (v == 4096) {
            g_xbox_state.sel_train_bpe = i;
            return;
        }
        if (v > 0 && v <= 8192 && (best < 0 || v < best_v)) {
            best = i;
            best_v = v;
        }
    }
    g_xbox_state.sel_train_bpe = (best >= 0) ? best : 0;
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
        if (fd.cFileName[0] == '.') continue;
        XboxFileEntry ent;
        memset(&ent, 0, sizeof(ent));
        snprintf(ent.name, sizeof(ent.name), "%s", fd.cFileName);
        snprintf(ent.full_path, sizeof(ent.full_path), "%s\\%s", dir_path, fd.cFileName);
        ent.size_bytes = ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;

        if (ends_with_ci(fd.cFileName, ".sil")) {
            ent.kind = 1;
            xbox_runner_probe_sil_header(&ent);
            if (st->n_models < XBOX_MAX_FILES) st->models[st->n_models++] = ent;
        } else if (ends_with_ci(fd.cFileName, ".silbpe")) {
            ent.kind = 2;
            xbox_runner_probe_bpe_header(&ent);
            if (st->n_bpes < XBOX_MAX_FILES) st->bpes[st->n_bpes++] = ent;
        } else if (ends_with_ci(fd.cFileName, ".txt")) {
            ent.kind = 3;
            if (st->n_corpora < XBOX_MAX_FILES) st->corpora[st->n_corpora++] = ent;
        } else if (ends_with_ci(fd.cFileName, ".silckpt")) {
            ent.kind = 4;
        }

        if (st->n_all_files < XBOX_MAX_FILES) st->all_files[st->n_all_files++] = ent;
    } while (FindNextFileA(h, &fd));

    FindClose(h);
}

void xbox_runner_rescan_files(void) {
    if (!g_xbox_run_inited) return;
    char local_dir[512] = {0}, install_dir[512] = {0};
    EnterCriticalSection(&g_xbox_run_cs);
    snprintf(local_dir, sizeof(local_dir), "%s", g_xbox_state.hw.local_dir);
    snprintf(install_dir, sizeof(install_dir), "%s", g_xbox_state.hw.install_dir);
    LeaveCriticalSection(&g_xbox_run_cs);

    XboxRunnerSnapshot* tmp = (XboxRunnerSnapshot*)calloc(1, sizeof(XboxRunnerSnapshot));
    if (!tmp) return;

    scan_dir_into(local_dir, tmp);
    if (install_dir[0]) {
        char inst_models[520];
        snprintf(inst_models, sizeof(inst_models), "%s\\models", install_dir);
        scan_dir_into(inst_models, tmp);
    }

    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.n_models = tmp->n_models;
    if (tmp->n_models > 0) memcpy(g_xbox_state.models, tmp->models, (size_t)tmp->n_models * sizeof(XboxFileEntry));
    g_xbox_state.n_bpes = tmp->n_bpes;
    if (tmp->n_bpes > 0) memcpy(g_xbox_state.bpes, tmp->bpes, (size_t)tmp->n_bpes * sizeof(XboxFileEntry));
    g_xbox_state.n_corpora = tmp->n_corpora;
    if (tmp->n_corpora > 0) memcpy(g_xbox_state.corpora, tmp->corpora, (size_t)tmp->n_corpora * sizeof(XboxFileEntry));
    g_xbox_state.n_all_files = tmp->n_all_files;
    if (tmp->n_all_files > 0) memcpy(g_xbox_state.all_files, tmp->all_files, (size_t)tmp->n_all_files * sizeof(XboxFileEntry));

    if (g_xbox_state.sel_model >= g_xbox_state.n_models) g_xbox_state.sel_model = g_xbox_state.n_models > 0 ? 0 : -1;
    if (g_xbox_state.sel_model < 0 && g_xbox_state.n_models > 0) g_xbox_state.sel_model = 0;
    if (g_xbox_state.sel_bpe >= g_xbox_state.n_bpes) g_xbox_state.sel_bpe = g_xbox_state.n_bpes > 0 ? 0 : -1;
    if (g_xbox_state.sel_bpe < 0 && g_xbox_state.n_bpes > 0) g_xbox_state.sel_bpe = 0;
    if (g_xbox_state.sel_corpus >= g_xbox_state.n_corpora) g_xbox_state.sel_corpus = g_xbox_state.n_corpora > 0 ? 0 : -1;
    if (g_xbox_state.sel_corpus < 0 && g_xbox_state.n_corpora > 0) g_xbox_state.sel_corpus = 0;
    xbox_runner_auto_match_bpe_locked();
    auto_match_train_bpe_locked();
    LeaveCriticalSection(&g_xbox_run_cs);
    free(tmp);
}

void xbox_runner_append_transcript(const char* text, size_t len) {
    if (!text || len == 0) return;
    EnterCriticalSection(&g_xbox_run_cs);
    size_t cur = strlen(g_xbox_state.transcript);
    if (cur + len >= XBOX_MAX_TRANSCRIPT - 1) {
        size_t keep = (XBOX_MAX_TRANSCRIPT / 2);
        if (cur > keep) {
            memmove(g_xbox_state.transcript, g_xbox_state.transcript + (cur - keep), keep);
            cur = keep;
            g_xbox_state.transcript[cur] = '\0';
        } else {
            cur = 0;
            g_xbox_state.transcript[0] = '\0';
        }
    }
    size_t copy_n = len;
    if (cur + copy_n >= XBOX_MAX_TRANSCRIPT) copy_n = XBOX_MAX_TRANSCRIPT - 1 - cur;
    memcpy(g_xbox_state.transcript + cur, text, copy_n);
    g_xbox_state.transcript[cur + copy_n] = '\0';
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_resolve_path(const XboxRunnerSnapshot* st, const char* arg, char* out, size_t out_sz) {
    if (!arg || !arg[0]) { out[0] = '\0'; return; }
    if (strchr(arg, '\\') || strchr(arg, '/') || strchr(arg, ':')) {
        snprintf(out, out_sz, "%s", arg);
    } else {
        snprintf(out, out_sz, "%s\\%s", st->hw.local_dir, arg);
    }
}

void xbox_runner_init(const char* local_dir, const char* install_dir) {
    if (g_xbox_run_inited) return;
    InitializeCriticalSection(&g_xbox_run_cs);
    memset(&g_xbox_state, 0, sizeof(g_xbox_state));
    g_xbox_state.sel_model = -1;
    g_xbox_state.sel_bpe = -1;
    g_xbox_state.sel_train_bpe = -1;
    g_xbox_state.sel_corpus = -1;
    g_xbox_state.backend_idx = 0;
    g_xbox_state.num_threads = 6;
    g_xbox_state.max_new_tokens = 100;
    g_xbox_state.train_size = 2;
    g_xbox_state.train_batch = 4;
    g_xbox_state.train_seq_len = 128;
    g_xbox_state.train_steps = 200;
    g_xbox_state.train_qat = 1;
    g_xbox_state.train_grad_accum = 1;
    g_xbox_state.train_ckpt_every = 50;
    g_xbox_state.train_eval_every = 25;
    snprintf(g_xbox_state.prompt, sizeof(g_xbox_state.prompt), "Once upon a time, there was a little ");
    snprintf(g_xbox_state.status_text, sizeof(g_xbox_state.status_text), "Ready (Xbox One S Jaguar 6C + GCN 1.1 D3D12)");
    if (local_dir) {
        snprintf(g_xbox_state.hw.local_dir, sizeof(g_xbox_state.hw.local_dir), "%s", local_dir);
        if (local_dir[0]) SetCurrentDirectoryA(local_dir);
#if SIL_HAVE_D3D12
        if (local_dir[0]) sil_d3d12_set_override_kernel_dir(local_dir);
#endif
    }
    if (install_dir) {
        snprintf(g_xbox_state.hw.install_dir, sizeof(g_xbox_state.hw.install_dir), "%s", install_dir);
#if SIL_HAVE_D3D12
        if (install_dir[0]) {
            char kdir[520];
            snprintf(kdir, sizeof(kdir), "%s\\kernels", install_dir);
            sil_d3d12_set_default_kernel_dir(kdir);
        }
#endif
    }
    g_xbox_run_inited = 1;
    g_xbox_shutdown = 0;
    g_xbox_job_event = CreateEventA(NULL, FALSE, FALSE, NULL);
    g_worker_thread = CreateThread(NULL, 0, xbox_runner_worker_proc, NULL, 0, NULL);
    if (g_worker_thread) {
        extern void sil_xbox_pin_compute_thread(void* hthread, int worker_idx);
        sil_xbox_pin_compute_thread((void*)g_worker_thread, -1);
    }
    xbox_runner_rescan_files();
}

void xbox_runner_shutdown(void) {
    if (!g_xbox_run_inited) return;
    InterlockedExchange(&g_xbox_shutdown, 1);
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.cancel_requested = 1;
    LeaveCriticalSection(&g_xbox_run_cs);
    if (g_xbox_job_event) SetEvent(g_xbox_job_event);
    if (g_worker_thread) {
        WaitForSingleObject(g_worker_thread, 3000);
        CloseHandle(g_worker_thread);
        g_worker_thread = NULL;
    }
    if (g_xbox_job_event) { CloseHandle(g_xbox_job_event); g_xbox_job_event = NULL; }
    xbox_runner_chat_cache_clear();
    DeleteCriticalSection(&g_xbox_run_cs);
    g_xbox_run_inited = 0;
}

void xbox_runner_set_hw_info(const char* gpu_name, uint32_t vram_mb, uint32_t shared_mb, int d3d12_hw_ok, int cpu_cores) {
    EnterCriticalSection(&g_xbox_run_cs);
    if (gpu_name) snprintf(g_xbox_state.hw.gpu_name, sizeof(g_xbox_state.hw.gpu_name), "%s", gpu_name);
    g_xbox_state.hw.gpu_vram_mb = vram_mb;
    g_xbox_state.hw.gpu_shared_mb = shared_mb;
    g_xbox_state.hw.d3d12_hw_ok = d3d12_hw_ok;
    g_xbox_state.hw.cpu_cores = cpu_cores;
    if (cpu_cores > 0 && cpu_cores <= 6 && g_xbox_state.num_threads > cpu_cores) {
        g_xbox_state.num_threads = cpu_cores;
    }
    if (!d3d12_hw_ok && g_xbox_state.backend_idx == 0) g_xbox_state.backend_idx = 1;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_set_lan_info(const char* lan_ip, int http_port) {
    EnterCriticalSection(&g_xbox_run_cs);
    if (lan_ip) snprintf(g_xbox_state.hw.lan_ip, sizeof(g_xbox_state.hw.lan_ip), "%s", lan_ip);
    g_xbox_state.hw.http_port = http_port;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_telemetry_add_mem_bytes(uint64_t bytes) {
    if (bytes > 0) InterlockedAdd64(&g_mem_bytes_acc, (LONG64)bytes);
}

void xbox_telemetry_add_net_bytes(uint64_t bytes) {
    if (bytes > 0) InterlockedAdd64(&g_net_bytes_acc, (LONG64)bytes);
}

void xbox_runner_push_telemetry(float cpu_total, const float core_pct[6], float mem_used_mb, uint32_t mem_limit_mb,
                                float gpu_vram_mb, uint32_t gpu_budget_mb, float gpu_compute_pct) {
    if (!g_xbox_run_inited) return;
    double now = sil_now_sec();
    double dt = (g_last_tel_sec > 0.0) ? (now - g_last_tel_sec) : 0.25;
    if (dt < 0.05) dt = 0.05;
    g_last_tel_sec = now;

    LONG64 dmem = InterlockedExchange64(&g_mem_bytes_acc, 0);
    LONG64 dnet = InterlockedExchange64(&g_net_bytes_acc, 0);
    float gbps = (dmem > 0) ? (float)((double)dmem / 1e9 / dt) : 0.0f;
    float nmbs = (dnet > 0) ? (float)((double)dnet / (1024.0 * 1024.0) / dt) : 0.0f;

    EnterCriticalSection(&g_xbox_run_cs);
    XboxPerfHistory* ph = &g_xbox_state.perf;
    int idx = ph->hist_head;
    ph->cpu_total_pct[idx] = cpu_total;
    for (int i = 0; i < 6; i++) ph->cpu_core_pct[i][idx] = core_pct ? core_pct[i] : 0.0f;
    ph->mem_used_mb[idx] = mem_used_mb;
    ph->mem_limit_mb = mem_limit_mb;
    ph->gpu_vram_mb[idx] = gpu_vram_mb;
    ph->gpu_budget_mb = gpu_budget_mb;
    ph->gpu_compute_pct[idx] = gpu_compute_pct;
    ph->tok_s_hist[idx] = g_xbox_state.busy ? (float)g_xbox_state.last_tok_s : 0.0f;
    ph->mem_bw_gbps[idx] = gbps;
    if (gbps > ph->mem_bw_peak_gbps) ph->mem_bw_peak_gbps = gbps;
    ph->net_mb_s[idx] = nmbs;
    if (nmbs > ph->net_peak_mb_s) ph->net_peak_mb_s = nmbs;
    if (dnet > 0) ph->net_total_mb += (double)dnet / (1024.0 * 1024.0);
    ph->hist_head = (idx + 1) % XBOX_PERF_SAMPLES;
    if (ph->hist_count < XBOX_PERF_SAMPLES) ph->hist_count++;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_get_snapshot(XboxRunnerSnapshot* out) {
    if (!out) return;
    EnterCriticalSection(&g_xbox_run_cs);
    *out = g_xbox_state;
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_push_toast(int target_tab, int level, const char* title, const char* detail) {
    if (!g_xbox_run_inited) return;
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.toast_seq++;
    uint32_t idx = (g_xbox_state.toast_seq - 1u) & 3u;
    g_xbox_state.toasts[idx].seq = g_xbox_state.toast_seq;
    g_xbox_state.toasts[idx].target_tab = target_tab;
    g_xbox_state.toasts[idx].level = level;
    snprintf(g_xbox_state.toasts[idx].title, sizeof(g_xbox_state.toasts[idx].title), "%s", title ? title : "");
    snprintf(g_xbox_state.toasts[idx].detail, sizeof(g_xbox_state.toasts[idx].detail), "%s", detail ? detail : "");
    LeaveCriticalSection(&g_xbox_run_cs);
}

static int count_active_io_locked(void) {
    int c = 0;
    for (int i = 0; i < XBOX_MAX_IO_SLOTS; i++) {
        if (g_xbox_state.io_active[i].active) c++;
    }
    return c;
}

int xbox_runner_io_begin(const char* op, const char* name, const char* source, uint64_t total_bytes) {
    if (!g_xbox_run_inited) return -1;
    int slot = -1;
    EnterCriticalSection(&g_xbox_run_cs);
    for (int i = 0; i < XBOX_MAX_IO_SLOTS; i++) {
        if (!g_xbox_state.io_active[i].active) { slot = i; break; }
    }
    if (slot >= 0) {
        memset(&g_xbox_state.io_active[slot], 0, sizeof(g_xbox_state.io_active[slot]));
        g_xbox_state.io_active[slot].active = 1;
        g_xbox_state.io_active[slot].bytes_total = total_bytes;
        snprintf(g_xbox_state.io_active[slot].op, sizeof(g_xbox_state.io_active[slot].op), "%s", op ? op : "IO");
        snprintf(g_xbox_state.io_active[slot].name, sizeof(g_xbox_state.io_active[slot].name), "%s", name ? name : "");
        snprintf(g_xbox_state.io_active[slot].source, sizeof(g_xbox_state.io_active[slot].source), "%s", source ? source : "");
        g_xbox_state.io_active_count = count_active_io_locked();
    }
    LeaveCriticalSection(&g_xbox_run_cs);
    char ttl[48], dtl[128];
    snprintf(ttl, sizeof(ttl), "File %s Started", op ? op : "I/O");
    snprintf(dtl, sizeof(dtl), "%.48s (%.1f MB)", name ? name : "", (double)total_bytes / (1024.0 * 1024.0));
    xbox_runner_push_toast(5, 0, ttl, dtl);
    return slot;
}

void xbox_runner_io_progress(int slot, uint64_t bytes_done, double mb_s) {
    if (!g_xbox_run_inited || slot < 0 || slot >= XBOX_MAX_IO_SLOTS) return;
    EnterCriticalSection(&g_xbox_run_cs);
    if (g_xbox_state.io_active[slot].active) {
        g_xbox_state.io_active[slot].bytes_done = bytes_done;
        g_xbox_state.io_active[slot].mb_s = mb_s;
    }
    LeaveCriticalSection(&g_xbox_run_cs);
}

void xbox_runner_io_end(int slot, uint64_t bytes_done, int ok) {
    if (!g_xbox_run_inited || slot < 0 || slot >= XBOX_MAX_IO_SLOTS) return;
    char op[16] = "IO", name[128] = "";
    double mbs = 0.0;
    int had = 0;
    EnterCriticalSection(&g_xbox_run_cs);
    if (g_xbox_state.io_active[slot].active) {
        had = 1;
        XboxIoEntry fin = g_xbox_state.io_active[slot];
        fin.active = 0;
        fin.bytes_done = bytes_done;
        if (fin.bytes_total == 0) fin.bytes_total = bytes_done;
        fin.status = ok ? 1 : -1;
        snprintf(op, sizeof(op), "%s", fin.op);
        snprintf(name, sizeof(name), "%s", fin.name);
        mbs = fin.mb_s;
        if (g_xbox_state.io_hist_count > 0) {
            int mv = (g_xbox_state.io_hist_count < 8) ? g_xbox_state.io_hist_count : 7;
            memmove(&g_xbox_state.io_hist[1], &g_xbox_state.io_hist[0], (size_t)mv * sizeof(XboxIoEntry));
        }
        g_xbox_state.io_hist[0] = fin;
        if (g_xbox_state.io_hist_count < 8) g_xbox_state.io_hist_count++;
        memset(&g_xbox_state.io_active[slot], 0, sizeof(g_xbox_state.io_active[slot]));
        g_xbox_state.io_active_count = count_active_io_locked();
    }
    LeaveCriticalSection(&g_xbox_run_cs);
    if (had) {
        char ttl[48], dtl[128];
        snprintf(ttl, sizeof(ttl), "File %s %s", op, ok ? "Complete" : "Failed");
        snprintf(dtl, sizeof(dtl), "%.40s (%.1f MB @ %.1f MB/s)", name, (double)bytes_done / (1024.0 * 1024.0), mbs);
        xbox_runner_push_toast(5, ok ? 1 : 2, ttl, dtl);
    }
}
