#include "ui/xbox_uwp/xbox_runner_internal.h"
#include "bench/bench.h"
#include "eval/eval.h"
#include "runtime/speculative.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void on_train_progress(int step, int total_steps, float loss, double tok_s, void* user) {
    (void)user;
    int sg = 0, sc = 0;
    double gms = 0.0, cms = 0.0;
    float vloss = 0.0f, vppl = 0.0f, vbest = 0.0f;
#if SIL_HAVE_D3D12
    sil_d3d12_read_hybrid_stats(&sg, &sc, &gms, &cms);
    sil_d3d12_read_val_stats(&vloss, &vppl, &vbest);
#endif
    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_cur_step = step;
    g_xbox_state.train_loss = loss;
    if (vloss > 0.0f) {
        g_xbox_state.train_val_loss = vloss;
        g_xbox_state.train_val_ppl = vppl;
        g_xbox_state.train_best_val = vbest;
    }
    g_xbox_state.last_tok_s = tok_s;
    g_xbox_state.train_split_gpu = sg;
    g_xbox_state.train_split_cpu = sc;
    g_xbox_state.train_gpu_ms = gms;
    g_xbox_state.train_cpu_ms = cms;
    if (g_xbox_state.train_loss_count < XBOX_PERF_SAMPLES) {
        g_xbox_state.train_loss_hist[g_xbox_state.train_loss_count++] = loss;
    } else {
        memmove(g_xbox_state.train_loss_hist, g_xbox_state.train_loss_hist + 1, (XBOX_PERF_SAMPLES - 1) * sizeof(float));
        g_xbox_state.train_loss_hist[XBOX_PERF_SAMPLES - 1] = loss;
    }
    snprintf(g_xbox_state.status_text, sizeof(g_xbox_state.status_text),
             "GCN 1.1 Train %d/%d | loss=%.4f | %.1f tok/s", step, total_steps, loss, tok_s);
    LeaveCriticalSection(&g_xbox_run_cs);
}

static int run_gpu_train(const XboxPendingJob* pj, const char* kdir) {
    if (!pj->corpus_path[0] || !pj->bpe_path[0]) {
        xbox_log_printf("[TRAIN] Requires a .txt corpus and .silbpe tokenizer in LocalFolder.\n");
        return 1;
    }
    SilBpe* bpe = bpe_load(pj->bpe_path);
    if (!bpe) {
        xbox_log_printf("[TRAIN] Failed to load BPE %s\n", pj->bpe_path);
        return 1;
    }
    if (bpe->vocab_size <= 0 || bpe->vocab_size > 8192) {
        const char* bname = strrchr(pj->bpe_path, '\\');
        bname = bname ? (bname + 1) : pj->bpe_path;
        xbox_log_printf("[TRAIN] Tokenizer vocab mismatch: %s has vocab=%d (Shale-%dM requires <=8192, e.g. 4096).\n",
                        bname, bpe->vocab_size, pj->train_size);
        char dtl[128];
        snprintf(dtl, sizeof(dtl), "%.36s vocab=%d (need <=8192)", bname, bpe->vocab_size);
        xbox_runner_push_toast(3, 2, "Train Tokenizer Mismatch", dtl);
        bpe_free(bpe);
        return 1;
    }
    xbox_log_printf("[TRAIN] Shale-%dM using tokenizer vocab=%d\n", pj->train_size, bpe->vocab_size);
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
    if (pj->train_size == 25) {
        cfg.d_model = 448; cfg.n_layers = 12; cfg.n_heads = 14; cfg.n_kv_heads = 2; cfg.d_ff = 1280;
    } else if (pj->train_size == 13) {
        cfg.d_model = 320; cfg.n_layers = 10; cfg.n_heads = 10; cfg.n_kv_heads = 2; cfg.d_ff = 960;
    } else {
        cfg.d_model = 160; cfg.n_layers = 4; cfg.n_heads = 5; cfg.n_kv_heads = 1; cfg.d_ff = 480;
    }
    cfg.head_dim = 32;
    cfg.max_seq_len = 256;
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps = 1e-5f;
    cfg.quant_type = SIL_QUANT_FP32;
    cfg.tied_embeddings = 1;

    char ckpt_prefix[512] = {0}, resume_buf[540] = {0};
    EnterCriticalSection(&g_xbox_run_cs);
    snprintf(ckpt_prefix, sizeof(ckpt_prefix), "%s\\shale_xbox_%dm", g_xbox_state.hw.local_dir, pj->train_size);
    LeaveCriticalSection(&g_xbox_run_cs);
    if (pj->train_resume) {
        snprintf(resume_buf, sizeof(resume_buf), "%s.silckpt", ckpt_prefix);
        FILE* tf = fopen(resume_buf, "rb");
        if (tf) fclose(tf);
        else resume_buf[0] = '\0';
    }

    SilTrainOpts opts = {0};
    opts.batch_size = (pj->train_batch >= 1 && pj->train_batch <= 16) ? pj->train_batch : 4;
    opts.seq_len = (pj->train_seq_len >= 64 && pj->train_seq_len <= 256) ? pj->train_seq_len : 128;
    if (cfg.max_seq_len < opts.seq_len) cfg.max_seq_len = opts.seq_len;
    opts.steps = pj->train_steps > 0 ? pj->train_steps : 200;
    opts.lr = (pj->train_size == 25) ? 6e-4f : ((pj->train_size == 13) ? 8e-4f : 1.5e-3f);
    opts.min_lr = 1e-4f;
    opts.weight_decay = 0.01f;
    opts.grad_clip = 1.0f;
    opts.qat_t158 = pj->train_qat;
    opts.grad_accum = (pj->train_grad_accum > 1) ? pj->train_grad_accum : 1;
    opts.dual_gpu = pj->train_dual ? 1 : 0;
    opts.hd4000_ga = pj->train_cpu_ga;
    opts.use_muon = pj->train_opt ? 1 : 0;
    opts.profile_gpu = pj->train_profile ? 1 : 0;
    opts.ckpt_every = pj->train_ckpt_every;
    opts.eval_every = pj->train_eval_every;
    opts.out_prefix = ckpt_prefix;
    opts.resume_path = resume_buf[0] ? resume_buf : NULL;
    opts.eot_id = -1;
    opts.seed = 2026u;

    EnterCriticalSection(&g_xbox_run_cs);
    g_xbox_state.train_cur_step = 0;
    g_xbox_state.train_loss_count = 0;
    g_xbox_state.train_val_loss = 0.0f;
    g_xbox_state.train_val_ppl = 0.0f;
    g_xbox_state.train_best_val = 0.0f;
    LeaveCriticalSection(&g_xbox_run_cs);

    SilModel* fp32 = d3d12_train_model(&cfg, toks, n_toks, &opts, kdir,
                                       &g_xbox_state.cancel_requested, on_train_progress, NULL);
#if SIL_HAVE_D3D12
    {
        float vl = 0.0f, vp = 0.0f, vb = 0.0f;
        sil_d3d12_read_val_stats(&vl, &vp, &vb);
        if (vl > 0.0f) {
            EnterCriticalSection(&g_xbox_run_cs);
            g_xbox_state.train_val_loss = vl;
            g_xbox_state.train_val_ppl = vp;
            g_xbox_state.train_best_val = vb;
            LeaveCriticalSection(&g_xbox_run_cs);
        }
    }
#endif
    free(toks);
    bpe_free(bpe);
    if (!fp32) {
        xbox_log_printf("[TRAIN] D3D12 training failed (ensure Game Mode / D3D12 HW is active).\n");
        return 1;
    }

    char out_path[512], ldir[512], ckpt_name[64];
    EnterCriticalSection(&g_xbox_run_cs);
    snprintf(ldir, sizeof(ldir), "%s", g_xbox_state.hw.local_dir);
    LeaveCriticalSection(&g_xbox_run_cs);

    snprintf(ckpt_name, sizeof(ckpt_name), "shale_xbox_%dm_*.sil", pj->train_size);
    int io_slot = xbox_runner_io_begin("SAVE", ckpt_name, "GCN 1.1 Train", 0);
    snprintf(out_path, sizeof(out_path), "%s\\shale_xbox_%dm_fp32.sil", ldir, pj->train_size);
    sil_model_save(fp32, out_path);
    SilModel* q4 = sil_model_quantize(fp32, SIL_QUANT_Q4_0);
    snprintf(out_path, sizeof(out_path), "%s\\shale_xbox_%dm_q4.sil", ldir, pj->train_size);
    sil_model_save(q4, out_path);
    SilModel* t158 = sil_model_quantize(fp32, SIL_QUANT_T158);
    snprintf(out_path, sizeof(out_path), "%s\\shale_xbox_%dm_t158.sil", ldir, pj->train_size);
    sil_model_save(t158, out_path);
    xbox_runner_io_end(io_slot, (uint64_t)sil_model_active_bytes(fp32), 1);
    xbox_log_printf("[TRAIN] Saved shale_xbox_%dm_{fp32,q4,t158}.sil to LocalFolder!\n", pj->train_size);
    sil_model_free(t158);
    sil_model_free(q4);
    sil_model_free(fp32);
    xbox_runner_rescan_files();
    return 0;
}

static int run_spec_job(const XboxPendingJob* pj, const char* kdir) {
    int rc = 1;
    SilModel* target = sil_model_load(pj->model_path);
    SilModel* draft  = sil_model_load(pj->draft_path);
    SilBpe*   bpe    = bpe_load(pj->bpe_path);
    if (!target || !draft || !bpe) {
        xbox_log_printf("[SPEC] Failed to load target/draft/bpe.\n");
    } else if (target->cfg.vocab_size != draft->cfg.vocab_size ||
               (bpe->vocab_size > 0 && bpe->vocab_size != target->cfg.vocab_size)) {
        xbox_log_printf("[SPEC] Vocab mismatch: target=%d draft=%d bpe=%d\n",
                        target->cfg.vocab_size, draft->cfg.vocab_size, bpe->vocab_size);
    } else {
        SpecXboxDraftDevice ddev = (strcmp(pj->backend, "d3d12") == 0)
                                   ? SPEC_XBOX_DRAFT_D3D12 : SPEC_XBOX_DRAFT_JAGUAR;
        int k = (pj->spec_k >= 1 && pj->spec_k <= 7) ? pj->spec_k : 4;
        int max_new = (pj->max_tokens >= 8 && pj->max_tokens <= 512) ? pj->max_tokens : 64;
        int32_t ptoks[512];
        ptoks[0] = (bpe->mode == BPE_MODE_SHALE) ? BPE_EOS_ID
                   : ((bpe->bos_id >= 0) ? bpe->bos_id : ((bpe->eos_id >= 0) ? bpe->eos_id : 0));
        int32_t np = bpe_encode(bpe, pj->prompt, strlen(pj->prompt), ptoks + 1, 500);
        int plen = 1 + np;
        D3d12SpecEngine* se = d3d12_spec_create(target, draft, ddev, k, pj->threads, kdir);
        int32_t* spec_out = (int32_t*)calloc((size_t)max_new, sizeof(int32_t));
        if (se && spec_out) {
            int n_gen = d3d12_spec_generate(se, ptoks, plen, max_new, spec_out);
            double spec_ts = (se->elapsed_sec > 1e-6) ? ((double)n_gen / se->elapsed_sec) : 0.0;
            double acc_pct = se->total_drafted ? (100.0 * se->total_accepted / (double)se->total_drafted) : 0.0;
            double tgt_ts = 0.0, speedup = 0.0;
            int match = -1, matched = 0;
            EnterCriticalSection(&g_xbox_run_cs);
            g_xbox_state.last_tok_s = spec_ts;
            LeaveCriticalSection(&g_xbox_run_cs);
            if (pj->spec_verify && n_gen > 0) {
                SilD3d12State* tg = se->target_d3d12;
                d3d12_state_reset_kv(tg);
                double t0 = sil_now_sec();
                if (plen > 1) d3d12_prefill_tokens(tg, ptoks, plen - 1, 0);
                int32_t cur = ptoks[plen - 1];
                match = 1;
                for (int i = 0; i < n_gen; i++) {
                    int32_t nxt = d3d12_forward_token(tg, cur, (plen - 1) + i, NULL);
                    if (nxt == spec_out[i]) matched++;
                    else match = 0;
                    cur = nxt;
                }
                double tel = sil_now_sec() - t0;
                tgt_ts = (tel > 1e-6) ? ((double)n_gen / tel) : 0.0;
                speedup = (tgt_ts > 1e-6) ? (spec_ts / tgt_ts) : 0.0;
            }
            xbox_log_printf("[SPEC] draft=%s (%s) k=%d | gen=%d | accepted=%d/%d (%.1f%%) | ssd=%d/%d | spec=%.2f tok/s | target=%.2f tok/s (%.2fx) | greedy=%d/%d (%s)\n",
                            pj->draft_path, (ddev == SPEC_XBOX_DRAFT_D3D12) ? "GCN-D3D12" : "Jaguar-INT8",
                            k, n_gen, se->total_accepted, se->total_drafted, acc_pct,
                            se->ssd_hits, se->ssd_attempts,
                            spec_ts, tgt_ts, speedup,
                            (match >= 0) ? matched : n_gen, n_gen,
                            (match < 0) ? "UNCHECKED" : (match ? "100% EXACT" : "MISMATCH"));
            if (match != 0) rc = 0;
        }
        free(spec_out);
        d3d12_spec_free(se);
    }
    if (bpe) bpe_free(bpe);
    if (draft) sil_model_free(draft);
    if (target) sil_model_free(target);
    return rc;
}

DWORD WINAPI xbox_runner_worker_proc(LPVOID param) {
    (void)param;
    while (!InterlockedCompareExchange(&g_xbox_shutdown, 0, 0)) {
        WaitForSingleObject(g_xbox_job_event, INFINITE);
        if (InterlockedCompareExchange(&g_xbox_shutdown, 0, 0)) break;

        XboxPendingJob pj;
        char kdir[520] = "kernels";
        EnterCriticalSection(&g_xbox_run_cs);
        pj = g_xbox_pending;
        if (g_xbox_state.hw.install_dir[0]) snprintf(kdir, sizeof(kdir), "%s\\kernels", g_xbox_state.hw.install_dir);
        g_xbox_state.busy = 1;
        g_xbox_state.cancel_requested = 0;
        g_xbox_state.active_job = pj.job;
        snprintf(g_xbox_state.status_text, sizeof(g_xbox_state.status_text), "Running %s...", xbox_job_name(pj.job));
        LeaveCriticalSection(&g_xbox_run_cs);

        int rc = 0;
        if (pj.job != XBOX_JOB_GENERATE) xbox_runner_chat_cache_clear();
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
                    XboxFileEntry me = {0}, be = {0};
                    snprintf(me.full_path, sizeof(me.full_path), "%s", pj.model_path);
                    snprintf(be.full_path, sizeof(be.full_path), "%s", pj.bpe_path);
                    xbox_runner_probe_sil_header(&me);
                    xbox_runner_probe_bpe_header(&be);
                    if (me.vocab_size > 0 && be.vocab_size > 0 && me.vocab_size != be.vocab_size) {
                        char dtl[128];
                        snprintf(dtl, sizeof(dtl), "bpe=%d vs model=%d", be.vocab_size, me.vocab_size);
                        xbox_log_printf("[EVAL] Tokenizer vocab mismatch: %s\n", dtl);
                        xbox_runner_push_toast(3, 2, "Eval Tokenizer Mismatch", dtl);
                        rc = 1;
                    } else if (pj.backend[0] == '\0' || strcmp(pj.backend, "d3d12") == 0) {
                        rc = eval_run_suite_d3d12(pj.model_path, pj.bpe_path, pj.corpus_path, kdir);
                    } else {
                        int fast_int8 = (strcmp(pj.backend, "jaguar_int8") == 0) ? 1 : 0;
                        rc = eval_run_suite_cpu(pj.model_path, pj.bpe_path, pj.corpus_path, fast_int8);
                    }
                }
                break;
            case XBOX_JOB_EVAL_USEFUL:
                if (!pj.model_path[0] || !pj.bpe_path[0]) {
                    xbox_log_printf("[USEFUL] Requires model (.sil) and tokenizer (.silbpe).\n");
                    rc = 1;
                } else {
                    XboxFileEntry me = {0}, be = {0};
                    snprintf(me.full_path, sizeof(me.full_path), "%s", pj.model_path);
                    snprintf(be.full_path, sizeof(be.full_path), "%s", pj.bpe_path);
                    xbox_runner_probe_sil_header(&me);
                    xbox_runner_probe_bpe_header(&be);
                    if (me.vocab_size > 0 && be.vocab_size > 0 && me.vocab_size != be.vocab_size) {
                        char dtl[128];
                        snprintf(dtl, sizeof(dtl), "bpe=%d vs model=%d", be.vocab_size, me.vocab_size);
                        xbox_log_printf("[USEFUL] Tokenizer vocab mismatch: %s\n", dtl);
                        rc = 1;
                    } else {
                        char in_path[512] = {0}, ood_path[512] = {0};
                        if (pj.corpus_path[0]) snprintf(in_path, sizeof(in_path), "%s", pj.corpus_path);
                        else xbox_runner_resolve_path(&g_xbox_state, "organic_valid.txt", in_path, sizeof(in_path));
                        xbox_runner_resolve_path(&g_xbox_state, "wikitext103_test.txt", ood_path, sizeof(ood_path));
                        FILE* tf = fopen(ood_path, "rb");
                        if (tf) fclose(tf);
                        else xbox_runner_resolve_path(&g_xbox_state, "wikitext103_valid.txt", ood_path, sizeof(ood_path));
                        int chat_fmt = (strstr(pj.model_path, "sft") != NULL || strstr(pj.model_path, "SFT") != NULL) ? 1 : 0;
                        rc = eval_run_useful(pj.model_path, pj.bpe_path, in_path, ood_path, chat_fmt);
                    }
                }
                break;
            case XBOX_JOB_GENERATE:
                rc = xbox_runner_run_chat(&pj);
                break;
            case XBOX_JOB_SPEC:
                rc = run_spec_job(&pj, kdir);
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

        EnterCriticalSection(&g_xbox_run_cs);
        g_xbox_state.busy = 0;
        g_xbox_state.active_job = XBOX_JOB_NONE;
        g_xbox_state.last_rc = rc;
        snprintf(g_xbox_state.status_text, sizeof(g_xbox_state.status_text), "%s %s (rc=%d)",
                 xbox_job_name(pj.job), (rc == 0) ? "finished" : "failed", rc);
        LeaveCriticalSection(&g_xbox_run_cs);
        {
            int ttab = (pj.job == XBOX_JOB_GENERATE) ? 2 : ((pj.job == XBOX_JOB_TRAIN || pj.job == XBOX_JOB_TRAIN_CHECK) ? 3 : 0);
            char ttl[48], dtl[128];
            snprintf(ttl, sizeof(ttl), "%s %s", xbox_job_name(pj.job), (rc == 0) ? "Finished" : "Failed");
            if (pj.job == XBOX_JOB_TRAIN) {
                snprintf(dtl, sizeof(dtl), "rc=%d | %.1f tok/s | loss=%.4f", rc, g_xbox_state.last_tok_s, g_xbox_state.train_loss);
            } else if (g_xbox_state.last_tok_s > 0.0) {
                snprintf(dtl, sizeof(dtl), "rc=%d | %.2f tok/s", rc, g_xbox_state.last_tok_s);
            } else {
                snprintf(dtl, sizeof(dtl), "Completed with rc=%d", rc);
            }
            xbox_runner_push_toast(ttab, (rc == 0) ? 1 : 2, ttl, dtl);
        }
    }
    return 0;
}
