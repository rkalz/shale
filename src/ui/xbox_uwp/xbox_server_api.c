#include "ui/xbox_uwp/xbox_server_internal.h"
#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_log.h"
#include "ui/xbox_uwp/xbox_ui.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void xbox_srv_handle_perf(SOCKET cs) {
    XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
    char* resp = (char*)malloc(32768);
    if (!snap || !resp) {
        free(snap); free(resp);
        xbox_srv_send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
        return;
    }
    xbox_runner_get_snapshot(snap);
    const XboxPerfHistory* ph = &snap->perf;
    int cnt = ph->hist_count;
    if (cnt > XBOX_PERF_SAMPLES) cnt = XBOX_PERF_SAMPLES;
    int start = (ph->hist_head - cnt + XBOX_PERF_SAMPLES) % XBOX_PERF_SAMPLES;
    char est[512], egpu[128], eion[128] = {0};
    xbox_srv_json_escape(snap->status_text, est, sizeof(est));
    xbox_srv_json_escape(snap->hw.gpu_name, egpu, sizeof(egpu));
    const char* first_op = "";
    int act_cnt = 0;
    for (int i = 0; i < XBOX_MAX_IO_SLOTS; i++) {
        if (snap->io_active[i].active) {
            if (act_cnt == 0) {
                xbox_srv_json_escape(snap->io_active[i].name, eion, sizeof(eion));
                first_op = snap->io_active[i].op;
            }
            act_cnt++;
        }
    }
    extern volatile LONG g_xbox_ui_frame;
    long ui_fr = InterlockedCompareExchange(&g_xbox_ui_frame, 0, 0);
    size_t pos = 0, cap = 32768;
    pos += (size_t)snprintf(resp + pos, cap - pos,
        "{\"busy\":%s,\"job\":\"%s\",\"status\":\"%s\",\"gpu_name\":\"%s\","
        "\"cpu_cores_n\":%d,\"threads\":%d,\"ui_frame\":%ld,"
        "\"tok_s_cur\":%.3f,\"prefill_tok_s\":%.3f,"
        "\"mem_limit_mb\":%u,\"gpu_budget_mb\":%u,\"mem_bw_peak\":%.2f,"
        "\"net_peak\":%.2f,\"net_total_mb\":%.2f,"
        "\"train_step\":%d,\"train_steps\":%d,\"train_loss_cur\":%.4f,"
        "\"train_val_loss\":%.4f,\"train_val_ppl\":%.2f,\"train_opt\":%d,"
        "\"train_split_gpu\":%d,\"train_split_cpu\":%d,"
        "\"io_active_count\":%d,\"io_op\":\"%s\",\"io_name\":\"%s\",",
        snap->busy ? "true" : "false", xbox_job_name(snap->active_job), est, egpu,
        snap->hw.cpu_cores, snap->num_threads, ui_fr,
        snap->last_tok_s, snap->last_prefill_tok_s,
        ph->mem_limit_mb, ph->gpu_budget_mb, ph->mem_bw_peak_gbps,
        ph->net_peak_mb_s, ph->net_total_mb,
        snap->train_cur_step, snap->train_steps, snap->train_loss,
        snap->train_val_loss, snap->train_val_ppl, snap->train_opt,
        snap->train_split_gpu, snap->train_split_cpu,
        act_cnt, first_op, eion);
    pos = xbox_srv_append_json_float_arr(resp, pos, cap, "cpu_total", ph->cpu_total_pct, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
    pos += (size_t)snprintf(resp + pos, cap - pos, "\"cpu_cores\":[");
    for (int c = 0; c < 6; c++) {
        pos += (size_t)snprintf(resp + pos, cap - pos, "%s[", c ? "," : "");
        for (int i = 0; i < cnt && pos + 32 < cap; i++) {
            int idx = (start + i) % XBOX_PERF_SAMPLES;
            pos += (size_t)snprintf(resp + pos, cap - pos, "%s%.1f", i ? "," : "", ph->cpu_core_pct[c][idx]);
        }
        pos += (size_t)snprintf(resp + pos, cap - pos, "]");
    }
    pos += (size_t)snprintf(resp + pos, cap - pos, "],");
    pos = xbox_srv_append_json_float_arr(resp, pos, cap, "gpu_pct", ph->gpu_compute_pct, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
    pos = xbox_srv_append_json_float_arr(resp, pos, cap, "mem_mb", ph->mem_used_mb, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
    pos = xbox_srv_append_json_float_arr(resp, pos, cap, "mem_bw", ph->mem_bw_gbps, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
    pos = xbox_srv_append_json_float_arr(resp, pos, cap, "vram_mb", ph->gpu_vram_mb, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
    pos = xbox_srv_append_json_float_arr(resp, pos, cap, "net_mbs", ph->net_mb_s, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
    pos = xbox_srv_append_json_float_arr(resp, pos, cap, "tok_s", ph->tok_s_hist, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
    pos += (size_t)snprintf(resp + pos, cap - pos, "\"train_loss\":[");
    for (int i = 0; i < snap->train_loss_count && pos + 32 < cap; i++) {
        pos += (size_t)snprintf(resp + pos, cap - pos, "%s%.4f", i ? "," : "", snap->train_loss_hist[i]);
    }
    pos += (size_t)snprintf(resp + pos, cap - pos, "]}");
    xbox_srv_send_http(cs, 200, "application/json", resp, pos);
    free(resp);
    free(snap);
}

void xbox_srv_handle_status(SOCKET cs) {
    XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
    if (!snap) {
        xbox_srv_send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
        return;
    }
    xbox_runner_get_snapshot(snap);
    char est[512], egpu[256], etr[2048];
    xbox_srv_json_escape(snap->status_text, est, sizeof(est));
    xbox_srv_json_escape(snap->hw.gpu_name, egpu, sizeof(egpu));
    size_t tlen = strlen(snap->transcript);
    const char* ttail = (tlen > 900) ? (snap->transcript + tlen - 900) : snap->transcript;
    while (*ttail && (((unsigned char)*ttail & 0xC0u) == 0x80u)) ttail++;
    xbox_srv_json_escape(ttail, etr, sizeof(etr));
    char* resp = (char*)malloc(4096);
    int lidx = (snap->perf.hist_head + XBOX_PERF_SAMPLES - 1) % XBOX_PERF_SAMPLES;
    float cpu_pct = (snap->perf.hist_count > 0) ? snap->perf.cpu_total_pct[lidx] : 0.0f;
    float gpu_pct = (snap->perf.hist_count > 0) ? snap->perf.gpu_compute_pct[lidx] : 0.0f;
    float mem_mb  = (snap->perf.hist_count > 0) ? snap->perf.mem_used_mb[lidx] : 0.0f;
    float vram_mb = (snap->perf.hist_count > 0) ? snap->perf.gpu_vram_mb[lidx] : 0.0f;
    float mbw_gbps = (snap->perf.hist_count > 0) ? snap->perf.mem_bw_gbps[lidx] : 0.0f;
    float net_mbs  = (snap->perf.hist_count > 0) ? snap->perf.net_mb_s[lidx] : 0.0f;
    char eion[256] = {0};
    const char* first_op = "";
    uint64_t first_done = 0, first_tot = 0;
    int act_cnt = 0;
    double agg_mb_s = 0.0;
    for (int i = 0; i < XBOX_MAX_IO_SLOTS; i++) {
        if (snap->io_active[i].active) {
            if (act_cnt == 0) {
                xbox_srv_json_escape(snap->io_active[i].name, eion, sizeof(eion));
                first_op = snap->io_active[i].op;
                first_done = snap->io_active[i].bytes_done;
                first_tot = snap->io_active[i].bytes_total;
            }
            agg_mb_s += snap->io_active[i].mb_s;
            act_cnt++;
        }
    }
    extern volatile LONG g_xbox_ui_frame;
    extern volatile LONG g_xbox_pad_count;
    extern volatile LONG g_xbox_pad_events;
    extern volatile LONG g_xbox_win_active;
    extern volatile LONG g_xbox_win_visible;
    extern volatile LONG g_xbox_last_pres_hr;
    long ui_fr = InterlockedCompareExchange(&g_xbox_ui_frame, 0, 0);
    long pad_cnt = InterlockedCompareExchange(&g_xbox_pad_count, 0, 0);
    long pad_ev = InterlockedCompareExchange(&g_xbox_pad_events, 0, 0);
    long win_act = InterlockedCompareExchange(&g_xbox_win_active, 0, 0);
    long win_vis = InterlockedCompareExchange(&g_xbox_win_visible, 0, 0);
    long pres_hr = InterlockedCompareExchange(&g_xbox_last_pres_hr, 0, 0);
    int rn = snprintf(resp, 4096,
                      "{\"busy\":%s,\"job\":\"%s\",\"status\":\"%s\",\"rc\":%d,\"ui_frame\":%ld,"
                      "\"pad_count\":%ld,\"pad_events\":%ld,\"win_active\":%ld,\"win_visible\":%ld,\"pres_hr\":%ld,"
                      "\"tok_s\":%.3f,\"prefill_tok_s\":%.3f,\"sparsity\":%.4f,\"gen_tokens\":%d,"
                      "\"cpu_pct\":%.1f,\"gpu_pct\":%.1f,\"mem_used_mb\":%.1f,\"mem_limit_mb\":%u,\"gpu_vram_mb\":%.1f,\"mem_bw_gbps\":%.2f,\"net_mb_s\":%.2f,"
                      "\"train_step\":%d,\"train_loss\":%.4f,\"train_val_loss\":%.4f,\"train_val_ppl\":%.2f,\"train_opt\":\"%s\",\"train_split_gpu\":%d,\"train_split_cpu\":%d,"
                      "\"io_active\":%s,\"io_active_count\":%d,\"io_mb_s\":%.1f,\"io_op\":\"%s\",\"io_name\":\"%s\",\"io_bytes\":%llu,\"io_total\":%llu,"
                      "\"d3d12_hw\":%s,\"gpu\":\"%s\",\"cpu_cores\":%d,\"threads\":%d,"
                      "\"models\":%d,\"bpes\":%d,\"corpora\":%d,\"transcript\":\"%s\"}",
                      snap->busy ? "true" : "false", xbox_job_name(snap->active_job), est, snap->last_rc, ui_fr,
                      pad_cnt, pad_ev, win_act, win_vis, pres_hr,
                      snap->last_tok_s, snap->last_prefill_tok_s, snap->last_sparsity, snap->gen_tokens,
                      cpu_pct, gpu_pct, mem_mb, snap->perf.mem_limit_mb, vram_mb, mbw_gbps, net_mbs,
                      snap->train_cur_step, snap->train_loss, snap->train_val_loss, snap->train_val_ppl,
                      snap->train_opt ? "muon" : "adamw", snap->train_split_gpu, snap->train_split_cpu,
                      (act_cnt > 0) ? "true" : "false", act_cnt, agg_mb_s, first_op, eion,
                      (unsigned long long)first_done, (unsigned long long)first_tot,
                      snap->hw.d3d12_hw_ok ? "true" : "false", egpu, snap->hw.cpu_cores, snap->num_threads,
                      snap->n_models, snap->n_bpes, snap->n_corpora, etr);
    xbox_srv_send_http(cs, 200, "application/json", resp, (size_t)rn);
    free(resp);
    free(snap);
}

void xbox_srv_handle_logs(SOCKET cs, const char* query) {
    char* lbuf = (char*)malloc(65536);
    char since_str[32] = {0};
    uint64_t next_seq = 0;
    size_t ln = 0;
    if (xbox_srv_query_param(query, "since", since_str, sizeof(since_str)) && since_str[0]) {
        uint64_t since = (uint64_t)_strtoui64(since_str, NULL, 10);
        ln = xbox_log_copy_since(since, lbuf, 65536, &next_seq);
    } else {
        int tot = 0;
        ln = xbox_log_copy_lines(lbuf, 65536, 200, &tot);
        next_seq = xbox_log_get_seq();
    }
    char ehdr[64];
    snprintf(ehdr, sizeof(ehdr), "X-Log-Next: %llu\r\n", (unsigned long long)next_seq);
    xbox_srv_send_http_ex(cs, 200, "text/plain", ehdr, lbuf, ln);
    free(lbuf);
}

void xbox_srv_handle_models(SOCKET cs) {
    XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
    if (!snap) {
        xbox_srv_send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
        return;
    }
    xbox_runner_get_snapshot(snap);
    char* resp = (char*)malloc(16384);
    size_t pos = 0;
    pos += (size_t)snprintf(resp + pos, 16384 - pos, "{\"models\":[");
    for (int i = 0; i < snap->n_models && pos + 256 < 16384; i++) {
        char en[256];
        xbox_srv_json_escape(snap->models[i].name, en, sizeof(en));
        pos += (size_t)snprintf(resp + pos, 16384 - pos,
                                "%s{\"name\":\"%s\",\"d_model\":%d,\"n_layers\":%d,\"vocab_size\":%d,\"quant\":\"%s\",\"bytes\":%llu}",
                                i ? "," : "", en, snap->models[i].d_model, snap->models[i].n_layers,
                                snap->models[i].vocab_size, snap->models[i].quant_name,
                                (unsigned long long)snap->models[i].size_bytes);
    }
    pos += (size_t)snprintf(resp + pos, 16384 - pos, "],\"bpes\":[");
    for (int i = 0; i < snap->n_bpes && pos + 256 < 16384; i++) {
        char en[256];
        xbox_srv_json_escape(snap->bpes[i].name, en, sizeof(en));
        pos += (size_t)snprintf(resp + pos, 16384 - pos, "%s\"%s\"", i ? "," : "", en);
    }
    pos += (size_t)snprintf(resp + pos, 16384 - pos, "],\"corpora\":[");
    for (int i = 0; i < snap->n_corpora && pos + 256 < 16384; i++) {
        char en[256];
        xbox_srv_json_escape(snap->corpora[i].name, en, sizeof(en));
        pos += (size_t)snprintf(resp + pos, 16384 - pos, "%s\"%s\"", i ? "," : "", en);
    }
    pos += (size_t)snprintf(resp + pos, 16384 - pos, "]}");
    xbox_srv_send_http(cs, 200, "application/json", resp, pos);
    free(resp);
    free(snap);
}

void xbox_srv_handle_run(SOCKET cs, const char* query, const char* body) {
    char cmd[64] = {0}, model[256] = {0}, bpe[256] = {0}, corpus[256] = {0}, prompt[XBOX_MAX_PROMPT] = {0}, backend[32] = {0};
    int threads = 0, tokens = 0;
    if (body && body[0]) {
        xbox_srv_json_str_field(body, "cmd", cmd, sizeof(cmd));
        xbox_srv_json_str_field(body, "model", model, sizeof(model));
        xbox_srv_json_str_field(body, "bpe", bpe, sizeof(bpe));
        xbox_srv_json_str_field(body, "corpus", corpus, sizeof(corpus));
        xbox_srv_json_str_field(body, "prompt", prompt, sizeof(prompt));
        xbox_srv_json_str_field(body, "backend", backend, sizeof(backend));
        threads = xbox_srv_json_int_field(body, "threads", 0);
        tokens = xbox_srv_json_int_field(body, "tokens", 0);
        char temp_str[32] = {0};
        xbox_srv_json_str_field(body, "temp", temp_str, sizeof(temp_str));
        if (temp_str[0]) {
            xbox_runner_set_chat_temp((float)atof(temp_str));
        }
    }
    if (!cmd[0]) xbox_srv_query_param(query, "cmd", cmd, sizeof(cmd));

    if (strcmp(cmd, "stop") == 0) {
        xbox_runner_request_stop();
        xbox_srv_send_http(cs, 200, "application/json", "{\"ok\":true}", 11);
    } else if (strcmp(cmd, "spec") == 0) {
        char draft[256] = {0}, draft_dev[32] = {0};
        int k = body ? xbox_srv_json_int_field(body, "k", 4) : 4;
        int verify = body ? xbox_srv_json_int_field(body, "verify", 1) : 1;
        if (body) {
            xbox_srv_json_str_field(body, "draft", draft, sizeof(draft));
            xbox_srv_json_str_field(body, "draft_dev", draft_dev, sizeof(draft_dev));
        }
        if (!draft_dev[0] && backend[0]) snprintf(draft_dev, sizeof(draft_dev), "%s", backend);
        if (xbox_runner_start_spec(model, draft, bpe, draft_dev, k, tokens, prompt, verify) == 0) {
            xbox_srv_send_http(cs, 200, "application/json", "{\"ok\":true}", 11);
        } else {
            xbox_srv_send_http(cs, 409, "application/json", "{\"error\":\"runner busy\"}", 23);
        }
    } else if (strcmp(cmd, "train") == 0) {
        int tsz = body ? xbox_srv_json_int_field(body, "size", 2) : 2;
        int tsteps = body ? xbox_srv_json_int_field(body, "steps", 200) : 200;
        int tqat = body ? xbox_srv_json_int_field(body, "qat", 1) : 1;
        int tga = body ? xbox_srv_json_int_field(body, "grad_accum", 1) : 1;
        int tdual = body ? xbox_srv_json_int_field(body, "dual", 0) : 0;
        int tcpuga = body ? xbox_srv_json_int_field(body, "cpu_ga", 0) : 0;
        int tbatch = body ? xbox_srv_json_int_field(body, "batch", 4) : 4;
        int tseq = body ? xbox_srv_json_int_field(body, "seq_len", 128) : 128;
        int tresume = body ? xbox_srv_json_int_field(body, "resume", 0) : 0;
        int tprof = body ? xbox_srv_json_int_field(body, "profile", 0) : 0;
        int tckpt = body ? xbox_srv_json_int_field(body, "ckpt_every", 50) : 50;
        int teval = body ? xbox_srv_json_int_field(body, "eval_every", 25) : 25;
        char opt_s[32] = {0};
        if (body) xbox_srv_json_str_field(body, "opt", opt_s, sizeof(opt_s));
        int topt = (strcmp(opt_s, "muon") == 0) ? 1 : 0;
        xbox_runner_set_train_batch(tbatch);
        xbox_runner_set_train_seq_len(tseq);
        xbox_runner_set_train_adv(topt, tresume, tprof, tckpt, teval);
        if (xbox_runner_start_train_ex(corpus, bpe, tsz, tsteps, tqat, tga, tdual, tcpuga) == 0) {
            xbox_srv_send_http(cs, 200, "application/json", "{\"ok\":true}", 11);
        } else {
            xbox_srv_send_http(cs, 409, "application/json", "{\"error\":\"runner busy\"}", 23);
        }
    } else {
        XboxJobType jt = XBOX_JOB_NONE;
        if (strcmp(cmd, "self-test") == 0) jt = XBOX_JOB_SELF_TEST;
        else if (strcmp(cmd, "backends") == 0) jt = XBOX_JOB_BACKENDS;
        else if (strcmp(cmd, "bench-shapes") == 0) jt = XBOX_JOB_BENCH_SHAPES;
        else if (strcmp(cmd, "bench") == 0) jt = XBOX_JOB_BENCH;
        else if (strcmp(cmd, "verify") == 0) jt = XBOX_JOB_VERIFY;
        else if (strcmp(cmd, "eval") == 0) jt = XBOX_JOB_EVAL;
        else if (strcmp(cmd, "eval-useful") == 0) jt = XBOX_JOB_EVAL_USEFUL;
        else if (strcmp(cmd, "generate") == 0) jt = XBOX_JOB_GENERATE;
        else if (strcmp(cmd, "train-check") == 0) jt = XBOX_JOB_TRAIN_CHECK;

        if (jt == XBOX_JOB_NONE) {
            xbox_srv_send_http(cs, 400, "application/json", "{\"error\":\"unknown cmd\"}", 23);
        } else if (xbox_runner_start_job(jt, model, bpe, corpus, prompt, backend, threads, tokens) == 0) {
            xbox_srv_send_http(cs, 200, "application/json", "{\"ok\":true}", 11);
        } else {
            xbox_srv_send_http(cs, 409, "application/json", "{\"error\":\"runner busy\"}", 23);
        }
    }
}

void xbox_srv_handle_view(SOCKET cs, const char* query, const char* body) {
    char vname[64] = {0};
    if (body && body[0]) xbox_srv_json_str_field(body, "view", vname, sizeof(vname));
    if (!vname[0]) xbox_srv_query_param(query, "name", vname, sizeof(vname));
    if (!vname[0]) xbox_srv_query_param(query, "view", vname, sizeof(vname));
    if (xbox_ui_set_view(vname) == 0) {
        char resp[128];
        int rn = snprintf(resp, sizeof(resp), "{\"ok\":true,\"view\":\"%s\"}", vname);
        xbox_srv_send_http(cs, 200, "application/json", resp, (size_t)rn);
    } else {
        xbox_srv_send_http(cs, 400, "application/json", "{\"error\":\"unknown view\"}", 24);
    }
}
