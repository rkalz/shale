#ifndef SHALE_XBOX_RUNNER_INTERNAL_H
#define SHALE_XBOX_RUNNER_INTERNAL_H

#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_log.h"
#include "core/silicon_format.h"
#include "core/platform.h"
#include "core/bpe.h"
#include "backends/backend.h"
#include "backends/d3d12/d3d12_engine.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

typedef struct {
    XboxJobType job;
    char        model_path[512];
    char        bpe_path[512];
    char        corpus_path[512];
    char        prompt[XBOX_MAX_PROMPT];
    char        backend[32];
    int         threads;
    int         max_tokens;
    float       chat_temp;
    int         train_size;
    int         train_batch;
    int         train_seq_len;
    int         train_steps;
    int         train_qat;
    int         train_grad_accum;
    int         train_dual;
    int         train_cpu_ga;
    int         train_opt;
    int         train_resume;
    int         train_profile;
    int         train_ckpt_every;
    int         train_eval_every;
    char        draft_path[512];
    int         spec_k;
    int         spec_verify;
} XboxPendingJob;

extern const char*        g_xbox_backend_names[4];
extern CRITICAL_SECTION   g_xbox_run_cs;
extern int                g_xbox_run_inited;
extern XboxRunnerSnapshot g_xbox_state;
extern HANDLE             g_xbox_job_event;
extern volatile LONG      g_xbox_shutdown;
extern XboxPendingJob     g_xbox_pending;

void xbox_runner_probe_sil_header(XboxFileEntry* ent);
void xbox_runner_probe_bpe_header(XboxFileEntry* ent);
void xbox_runner_auto_match_bpe_locked(void);
void xbox_runner_append_transcript(const char* text, size_t len);
void xbox_runner_resolve_path(const XboxRunnerSnapshot* st, const char* arg, char* out, size_t out_sz);

void xbox_runner_chat_cache_clear(void);
int  xbox_runner_run_chat(const XboxPendingJob* pj);
DWORD WINAPI xbox_runner_worker_proc(LPVOID param);

#endif
