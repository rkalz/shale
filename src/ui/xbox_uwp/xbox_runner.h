#ifndef SHALE_XBOX_RUNNER_H
#define SHALE_XBOX_RUNNER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XBOX_MAX_FILES      64
#define XBOX_MAX_IO_SLOTS   4
#define XBOX_MAX_PROMPT     1024
#define XBOX_MAX_TRANSCRIPT 16384
#define XBOX_PERF_SAMPLES   60

typedef enum {
    XBOX_JOB_NONE = 0,
    XBOX_JOB_SELF_TEST,
    XBOX_JOB_BACKENDS,
    XBOX_JOB_BENCH_SHAPES,
    XBOX_JOB_BENCH,
    XBOX_JOB_VERIFY,
    XBOX_JOB_EVAL,
    XBOX_JOB_EVAL_USEFUL,
    XBOX_JOB_GENERATE,
    XBOX_JOB_SPEC,
    XBOX_JOB_TRAIN_CHECK,
    XBOX_JOB_TRAIN
} XboxJobType;

typedef struct {
    char     gpu_name[128];
    uint32_t gpu_vram_mb;
    uint32_t gpu_shared_mb;
    int      d3d12_hw_ok;
    int      cpu_cores;
    char     lan_ip[64];
    int      http_port;
    char     local_dir[512];
    char     install_dir[512];
} XboxHardwareInfo;

typedef struct {
    char     name[128];
    char     full_path[512];
    uint64_t size_bytes;
    int      kind; /* 0=other, 1=.sil, 2=.silbpe, 3=.txt, 4=.silckpt */
    int32_t  d_model;
    int32_t  n_layers;
    int32_t  vocab_size;
    char     quant_name[16];
} XboxFileEntry;

typedef struct {
    int      active;
    char     op[16];     /* "FETCH", "UPLOAD", "LOAD", "SAVE" */
    char     name[128];
    char     source[96];
    uint64_t bytes_done;
    uint64_t bytes_total;
    double   mb_s;
    int      status;     /* 0=running, 1=ok, -1=err */
} XboxIoEntry;

typedef struct {
    uint32_t seq;
    int      target_tab; /* tab that owns this event (toast suppressed if already on it) */
    int      level;      /* 0=info/start, 1=success, 2=error */
    char     title[48];
    char     detail[128];
} XboxToast;

typedef struct {
    float    cpu_total_pct[XBOX_PERF_SAMPLES];
    float    cpu_core_pct[6][XBOX_PERF_SAMPLES];
    float    mem_used_mb[XBOX_PERF_SAMPLES];
    uint32_t mem_limit_mb;
    float    gpu_vram_mb[XBOX_PERF_SAMPLES];
    uint32_t gpu_budget_mb;
    float    gpu_compute_pct[XBOX_PERF_SAMPLES];
    float    tok_s_hist[XBOX_PERF_SAMPLES];
    float    mem_bw_gbps[XBOX_PERF_SAMPLES];
    float    mem_bw_peak_gbps;
    float    net_mb_s[XBOX_PERF_SAMPLES];
    float    net_peak_mb_s;
    double   net_total_mb;
    int      hist_head;
    int      hist_count;
} XboxPerfHistory;

typedef struct {
    XboxHardwareInfo hw;
    XboxJobType      active_job;
    int              busy;
    int              cancel_requested;
    int              last_rc;
    char             status_text[256];
    double           last_tok_s;
    double           last_prefill_tok_s;
    double           last_sparsity;
    int              gen_tokens;
    XboxPerfHistory  perf;

    XboxFileEntry    models[XBOX_MAX_FILES];
    int              n_models;
    XboxFileEntry    bpes[XBOX_MAX_FILES];
    int              n_bpes;
    XboxFileEntry    corpora[XBOX_MAX_FILES];
    int              n_corpora;
    XboxFileEntry    all_files[XBOX_MAX_FILES];
    int              n_all_files;

    int              sel_model;
    int              sel_bpe;
    int              sel_train_bpe;
    int              sel_corpus;
    int              backend_idx; /* 0=d3d12, 1=jaguar_int8, 2=jaguar, 3=scalar */
    int              num_threads; /* 1..6 */
    int              max_new_tokens;
    float            chat_temp;   /* 0.0=greedy, 0.4, 0.7, 1.0 */

    /* On-console GCN 1.1 GPU training state */
    int              train_size;  /* 2, 13, or 25 */
    int              train_batch; /* e.g. 4 or 8 */
    int              train_seq_len; /* e.g. 128 or 256 */
    int              train_steps; /* e.g. 200 */
    int              train_qat;   /* 1=T158 QAT, 0=FP32 */
    int              train_grad_accum;
    int              train_dual;
    int              train_cpu_ga;
    int              train_opt;   /* 0=AdamW, 1=Muon NS5 */
    int              train_resume;
    int              train_profile;
    int              train_ckpt_every;
    int              train_eval_every;
    int              train_cur_step;
    float            train_loss;
    float            train_val_loss;
    float            train_val_ppl;
    float            train_best_val;
    int              train_split_gpu;
    int              train_split_cpu;
    double           train_gpu_ms;
    double           train_cpu_ms;
    float            train_loss_hist[XBOX_PERF_SAMPLES];
    int              train_loss_count;

    char             prompt[XBOX_MAX_PROMPT];
    char             transcript[XBOX_MAX_TRANSCRIPT];

    XboxIoEntry      io_active[XBOX_MAX_IO_SLOTS];
    int              io_active_count;
    XboxIoEntry      io_hist[8];
    int              io_hist_count;
    XboxToast        toasts[4];
    uint32_t         toast_seq;
} XboxRunnerSnapshot;

void xbox_runner_init(const char* local_dir, const char* install_dir);
void xbox_runner_shutdown(void);
void xbox_runner_set_hw_info(const char* gpu_name, uint32_t vram_mb, uint32_t shared_mb, int d3d12_hw_ok, int cpu_cores);
void xbox_runner_set_lan_info(const char* lan_ip, int http_port);
void xbox_runner_push_telemetry(float cpu_total, const float core_pct[6], float mem_used_mb, uint32_t mem_limit_mb,
                                float gpu_vram_mb, uint32_t gpu_budget_mb, float gpu_compute_pct);
void xbox_telemetry_add_mem_bytes(uint64_t bytes);
void xbox_telemetry_add_net_bytes(uint64_t bytes);
void xbox_runner_rescan_files(void);

void xbox_runner_get_snapshot(XboxRunnerSnapshot* out);

void xbox_runner_select_model(int idx);
void xbox_runner_select_bpe(int idx);
void xbox_runner_select_train_bpe(int idx);
void xbox_runner_select_corpus(int idx);
void xbox_runner_cycle_backend(int delta);
void xbox_runner_set_backend_by_name(const char* name);
void xbox_runner_adjust_threads(int delta);
void xbox_runner_set_threads(int n);
void xbox_runner_set_max_tokens(int n);
void xbox_runner_cycle_max_tokens(int delta);
void xbox_runner_cycle_chat_temp(int delta);
void xbox_runner_set_chat_temp(float temp);
void xbox_runner_cycle_train_size(void);
void xbox_runner_set_train_batch(int batch);
void xbox_runner_set_train_seq_len(int seq_len);
void xbox_runner_cycle_train_steps(int delta);
void xbox_runner_cycle_train_ga(int delta);
void xbox_runner_toggle_train_qat(void);
void xbox_runner_toggle_train_dual(void);
void xbox_runner_toggle_train_opt(void);
void xbox_runner_toggle_train_resume(void);
void xbox_runner_set_train_adv(int opt, int resume, int profile, int ckpt_every, int eval_every);

void xbox_runner_set_prompt(const char* text);
void xbox_runner_prompt_append_char(char ch);
void xbox_runner_prompt_backspace(void);
void xbox_runner_prompt_clear(void);
void xbox_runner_clear_transcript(void);

int  xbox_runner_start_job(XboxJobType job, const char* custom_model, const char* custom_bpe,
                           const char* custom_corpus, const char* custom_prompt,
                           const char* custom_backend, int custom_threads, int custom_tokens);
int  xbox_runner_start_spec(const char* model, const char* draft, const char* bpe,
                            const char* draft_dev, int k, int tokens,
                            const char* prompt, int verify);
int  xbox_runner_start_train(const char* custom_corpus, const char* custom_bpe, int size_m, int steps, int qat);
int  xbox_runner_start_train_ex(const char* custom_corpus, const char* custom_bpe, int size_m, int steps, int qat,
                                int grad_accum, int dual_gpu, int cpu_ga);
void xbox_runner_request_stop(void);
const char* xbox_job_name(XboxJobType job);

void xbox_runner_push_toast(int target_tab, int level, const char* title, const char* detail);
int  xbox_runner_io_begin(const char* op, const char* name, const char* source, uint64_t total_bytes);
void xbox_runner_io_progress(int slot, uint64_t bytes_done, double mb_s);
void xbox_runner_io_end(int slot, uint64_t bytes_done, int ok);

#ifdef __cplusplus
}
#endif

#endif
