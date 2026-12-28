#include "ui/xbox_uwp/xbox_ui_internal.h"

#include <stdio.h>
#include <string.h>

void xbox_ui_render_performance_tab(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap) {
    const XboxPerfHistory* ph = &snap->perf;
    float cur_cpu = xbox_ui_latest_sample(ph->cpu_total_pct, ph->hist_head, ph->hist_count);
    float cur_mem = xbox_ui_latest_sample(ph->mem_used_mb, ph->hist_head, ph->hist_count);
    float cur_bw  = xbox_ui_latest_sample(ph->mem_bw_gbps, ph->hist_head, ph->hist_count);
    float cur_gpu = xbox_ui_latest_sample(ph->gpu_compute_pct, ph->hist_head, ph->hist_count);
    float cur_vram = xbox_ui_latest_sample(ph->gpu_vram_mb, ph->hist_head, ph->hist_count);
    float cur_net = xbox_ui_latest_sample(ph->net_mb_s, ph->hist_head, ph->hist_count);
    float cur_tps = xbox_ui_latest_sample(ph->tok_s_hist, ph->hist_head, ph->hist_count);
    float mem_lim = (ph->mem_limit_mb > 0) ? (float)ph->mem_limit_mb : 5120.0f;

    if (g_xbox_ui_perf_sel >= 5) g_xbox_ui_perf_sel = 4;
    const char* rnames[5] = { "CPU (Jaguar 6C)", "Memory (DDR3)", "GPU 0 (GCN 1.1)", "Network (LAN)", "Shale Engine" };
    uint32_t rcols[5]  = { TM_CPU_LINE, TM_MEM_LINE, TM_GPU_LINE, TM_NET_LINE, TM_SHALE_LINE };
    uint32_t rfills[5] = { TM_CPU_FILL, TM_MEM_FILL, TM_GPU_FILL, TM_NET_FILL, TM_SHALE_FILL };
    const float* rarrs[5] = { ph->cpu_total_pct, ph->mem_used_mb, ph->gpu_compute_pct, ph->net_mb_s, ph->tok_s_hist };
    float rmaxs[5] = { 100.0f, mem_lim, 100.0f, 10.0f, 100.0f };
    for (int i = 0; i < ph->hist_count; i++) {
        float nv = ph->net_mb_s[i];
        float tv = ph->tok_s_hist[i];
        if (nv > rmaxs[3]) rmaxs[3] = nv * 1.2f;
        if (tv > rmaxs[4]) rmaxs[4] = tv * 1.2f;
    }

    char rsubs[5][64];
    snprintf(rsubs[0], 64, "%.1f%% | 1.75 GHz", cur_cpu);
    snprintf(rsubs[1], 64, "%.0f MB | %.1f GB/s", cur_mem, cur_bw);
    snprintf(rsubs[2], 64, "%.1f%% | %.0f MB", cur_gpu, cur_vram);
    snprintf(rsubs[3], 64, "%.2f MB/s | %d act", cur_net, snap->io_active_count);
    snprintf(rsubs[4], 64, "%.1f tok/s", cur_tps);

    for (int i = 0; i < 5; i++) {
        int cy = 128 + i * 102;
        int sel = (g_xbox_ui_perf_sel == i);
        xbox_ui_fill_rect(fb, w, h, 64, cy, 300, 96, sel ? COL_PANEL_ALT : COL_PANEL);
        xbox_ui_draw_border(fb, w, h, 64, cy, 300, 96, sel ? rcols[i] : COL_BORDER);
        xbox_ui_draw_tm_graph(fb, w, h, 70, cy + 16, 86, 64, rarrs[i], ph->hist_head, ph->hist_count,
                              rmaxs[i], rcols[i], rfills[i], "", "");
        xbox_ui_draw_text(fb, w, h, 166, cy + 20, rnames[i], sel ? COL_TEXT : COL_MUTED);
        xbox_ui_draw_text(fb, w, h, 166, cy + 48, rsubs[i], rcols[i]);
    }

    int dx = 380, dy = 128, dw = 836, dh = 506;
    xbox_ui_fill_rect(fb, w, h, dx, dy, dw, dh, COL_PANEL_ALT);
    xbox_ui_draw_border(fb, w, h, dx, dy, dw, dh, COL_BORDER);

    char info[256];
    if (g_xbox_ui_perf_sel == 0) {
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 14, "CPU: AMD Jaguar x86-64 (Xbox One S, 2x 4-Core Clusters)", TM_CPU_LINE);
        int cw = 260, ch = 128;
        for (int c = 0; c < 6; c++) {
            int col = c % 3, row = c / 3;
            int gx = dx + 16 + col * (cw + 12);
            int gy = dy + 44 + row * (ch + 16);
            char ct[32], cs[24];
            snprintf(ct, sizeof(ct), "Core %d (L2:%d)", c, (c < 4) ? 0 : 1);
            float cv = xbox_ui_latest_sample(ph->cpu_core_pct[c], ph->hist_head, ph->hist_count);
            snprintf(cs, sizeof(cs), "%.0f%%", cv);
            xbox_ui_draw_tm_graph(fb, w, h, gx, gy, cw, ch, ph->cpu_core_pct[c], ph->hist_head, ph->hist_count,
                                  100.0f, TM_CPU_LINE, TM_CPU_FILL, ct, cs);
        }
        snprintf(info, sizeof(info), "Utilization: %.1f%% | Threads: %d/6 | ISA: AVX1 + F16C + SSSE3 + BMI1 | L1d: 32KB | L2: 2x2MB",
                 cur_cpu, snap->num_threads);
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 350, info, COL_TEXT);
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 378, "Cluster 0 (Cores 0-3): Exclusive UWP Game Cores (Shared 2MB L2)", COL_MUTED);
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 400, "Cluster 1 (Cores 4-5): Shared Game Cores (64B L2-padded barrier active)", COL_MUTED);
    } else if (g_xbox_ui_perf_sel == 1) {
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 14, "Memory & Bus: Unified DDR3-2133 (5120 MB Game Mode | 68.3 GB/s Peak)", TM_MEM_LINE);
        char msub[48], bsub[48];
        snprintf(msub, sizeof(msub), "%.0f / %.0f MB", cur_mem, mem_lim);
        snprintf(bsub, sizeof(bsub), "%.2f / 68.3 GB/s", cur_bw);
        xbox_ui_draw_tm_graph(fb, w, h, dx + 16, dy + 48, dw - 32, 165, ph->mem_used_mb, ph->hist_head, ph->hist_count,
                              mem_lim, TM_MEM_LINE, TM_MEM_FILL, "AppMemoryUsage (Windows.System.MemoryManager)", msub);
        xbox_ui_draw_tm_graph(fb, w, h, dx + 16, dy + 226, dw - 32, 165, ph->mem_bw_gbps, ph->hist_head, ph->hist_count,
                              68.3f, TM_BW_LINE, TM_BW_FILL, "DDR3-2133 Bus Bandwidth (68.3 GB/s Peak)", bsub);
        snprintf(info, sizeof(info), "In Use: %.1f / %u MB (%s) | Bus: %.2f GB/s (%.1f%%)",
                 cur_mem, ph->mem_limit_mb, (ph->mem_limit_mb >= 3000u) ? "Game Mode 5GB" : "App Mode",
                 cur_bw, (cur_bw / 68.3f) * 100.0f);
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 410, info, COL_TEXT);
        snprintf(info, sizeof(info), "Session Peak BW: %.2f GB/s (%.1f%% of 68.3 GB/s DDR3-2133)",
                 ph->mem_bw_peak_gbps, (ph->mem_bw_peak_gbps / 68.3f) * 100.0f);
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 436, info, COL_MUTED);
    } else if (g_xbox_ui_perf_sel == 2) {
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 14, "GPU 0: AMD GCN 1.1 Durango (12 CUs / 768 Shaders @ 914 MHz)", TM_GPU_LINE);
        char gsub[32], vsub[32];
        snprintf(gsub, sizeof(gsub), "%.1f%%", cur_gpu);
        snprintf(vsub, sizeof(vsub), "%.0f / %u MB", cur_vram, ph->gpu_budget_mb);
        xbox_ui_draw_tm_graph(fb, w, h, dx + 16, dy + 48, dw - 32, 165, ph->gpu_compute_pct, ph->hist_head, ph->hist_count,
                              100.0f, TM_GPU_LINE, TM_GPU_FILL, "D3D12 Compute Queue Utilization", gsub);
        xbox_ui_draw_tm_graph(fb, w, h, dx + 16, dy + 226, dw - 32, 165, ph->gpu_vram_mb, ph->hist_head, ph->hist_count,
                              (float)(ph->gpu_budget_mb > 0 ? ph->gpu_budget_mb : 4096u),
                              TM_GPU_LINE, TM_GPU_FILL, "DXGI Video Memory Usage", vsub);
        snprintf(info, sizeof(info), "Adapter: %s | D3D12 HW: %s | Compute: SM 5.1 Wave64",
                 snap->hw.gpu_name, snap->hw.d3d12_hw_ok ? "ACTIVE" : "OFF (App Mode)");
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 410, info, COL_TEXT);
    } else if (g_xbox_ui_perf_sel == 3) {
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 14, "Network: LAN HTTP Control & Parallel Transfer Throughput", TM_NET_LINE);
        char nsub[48];
        snprintf(nsub, sizeof(nsub), "%.2f MB/s", cur_net);
        xbox_ui_draw_tm_graph(fb, w, h, dx + 16, dy + 48, dw - 32, 300, ph->net_mb_s, ph->hist_head, ph->hist_count,
                              rmaxs[3], TM_NET_LINE, TM_NET_FILL, "LAN Receive Throughput (/upload & /fetch MB/s)", nsub);
        snprintf(info, sizeof(info), "Current: %.2f MB/s | Peak: %.2f MB/s | Active Transfers: %d/4 | Total Rx: %.1f MB",
                 cur_net, ph->net_peak_mb_s, snap->io_active_count, ph->net_total_mb);
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 372, info, COL_TEXT);
        snprintf(info, sizeof(info), "LAN Endpoint: http://%s:%d/ (Multithreaded max=16)",
                 snap->hw.lan_ip[0] ? snap->hw.lan_ip : "0.0.0.0",
                 snap->hw.http_port > 0 ? snap->hw.http_port : 8080);
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 398, info, COL_CYAN);
    } else {
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 14, "Shale Runtime Throughput & Sparsity", TM_SHALE_LINE);
        char ssub[32];
        snprintf(ssub, sizeof(ssub), "%.2f tok/s", cur_tps);
        xbox_ui_draw_tm_graph(fb, w, h, dx + 16, dy + 48, dw - 32, 300, ph->tok_s_hist, ph->hist_head, ph->hist_count,
                              rmaxs[4], TM_SHALE_LINE, TM_SHALE_FILL, "Tokens / Second", ssub);
        snprintf(info, sizeof(info), "Job: %s | Last Speed: %.2f tok/s | FFN Sparsity: %.1f%% | Gen Tokens: %d",
                 xbox_job_name(snap->active_job), snap->last_tok_s, snap->last_sparsity * 100.0, snap->gen_tokens);
        xbox_ui_draw_text(fb, w, h, dx + 16, dy + 372, info, COL_TEXT);
        if (snap->train_split_cpu > 0) {
            snprintf(info, sizeof(info), "Hybrid Split: %dG+%dC | GPU: %.0f ms | CPU: %.0f ms",
                     snap->train_split_gpu, snap->train_split_cpu, snap->train_gpu_ms, snap->train_cpu_ms);
            xbox_ui_draw_text(fb, w, h, dx + 16, dy + 398, info, COL_CYAN);
        }
    }
}

void xbox_ui_render_chat_tab(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap) {
    const char* bnames[4] = { "d3d12 (GCN 1.1 GPU)", "jaguar_int8 (SSSE3 6C)", "jaguar (AVX1 FP32 6C)", "scalar (ISO C99)" };
    xbox_ui_fill_rect(fb, w, h, 64, 128, 420, 506, COL_PANEL_ALT);
    xbox_ui_draw_border(fb, w, h, 64, 128, 420, 506, COL_BORDER);
    xbox_ui_draw_text(fb, w, h, 80, 142, "MODEL & ENGINE CONFIG", COL_CYAN);

    char row_txt[128];
    xbox_ui_fill_rect(fb, w, h, 76, 174, 396, 54, (g_xbox_ui_chat_focus == 0) ? COL_SEL_BG : COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 76, 174, 396, 54, (g_xbox_ui_chat_focus == 0) ? COL_ACCENT_HI : COL_BORDER);
    if (snap->sel_model >= 0 && snap->sel_model < snap->n_models) {
        const XboxFileEntry* me = &snap->models[snap->sel_model];
        snprintf(row_txt, sizeof(row_txt), "Model [%d/%d]: %.30s", snap->sel_model + 1, snap->n_models, me->name);
        xbox_ui_draw_text(fb, w, h, 84, 182, row_txt, COL_TEXT);
        snprintf(row_txt, sizeof(row_txt), "d=%d L=%d %s (%.1f MB)",
                 me->d_model, me->n_layers, me->quant_name, (double)me->size_bytes / (1024.0 * 1024.0));
        xbox_ui_draw_text(fb, w, h, 84, 204, row_txt, COL_MUTED);
    } else {
        xbox_ui_draw_text(fb, w, h, 84, 192, "Model: (none in LocalFolder)", COL_AMBER);
    }

    int bpe_mismatch = (snap->sel_model >= 0 && snap->sel_model < snap->n_models &&
                        snap->sel_bpe >= 0 && snap->sel_bpe < snap->n_bpes &&
                        snap->models[snap->sel_model].vocab_size > 0 &&
                        snap->bpes[snap->sel_bpe].vocab_size > 0 &&
                        snap->models[snap->sel_model].vocab_size != snap->bpes[snap->sel_bpe].vocab_size);
    xbox_ui_fill_rect(fb, w, h, 76, 238, 396, 40, (g_xbox_ui_chat_focus == 1) ? COL_SEL_BG : COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 76, 238, 396, 40, bpe_mismatch ? COL_RED : ((g_xbox_ui_chat_focus == 1) ? COL_ACCENT_HI : COL_BORDER));
    if (snap->sel_bpe >= 0 && snap->sel_bpe < snap->n_bpes) {
        const XboxFileEntry* be = &snap->bpes[snap->sel_bpe];
        if (bpe_mismatch) {
            snprintf(row_txt, sizeof(row_txt), "BPE(V=%d!=%d): %.20s",
                     be->vocab_size, snap->models[snap->sel_model].vocab_size, be->name);
            xbox_ui_draw_text(fb, w, h, 84, 250, row_txt, COL_RED);
        } else {
            snprintf(row_txt, sizeof(row_txt), "BPE(V=%d): %.28s", be->vocab_size, be->name);
            xbox_ui_draw_text(fb, w, h, 84, 250, row_txt, COL_TEXT);
        }
    } else {
        xbox_ui_draw_text(fb, w, h, 84, 250, "Tokenizer: (none .silbpe)", COL_AMBER);
    }

    xbox_ui_fill_rect(fb, w, h, 76, 282, 396, 34, (g_xbox_ui_chat_focus == 2) ? COL_SEL_BG : COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 76, 282, 396, 34, (g_xbox_ui_chat_focus == 2) ? COL_ACCENT_HI : COL_BORDER);
    snprintf(row_txt, sizeof(row_txt), "Backend: < %s >", bnames[snap->backend_idx % 4]);
    xbox_ui_draw_text(fb, w, h, 84, 291, row_txt, COL_TEXT);

    xbox_ui_fill_rect(fb, w, h, 76, 320, 396, 34, (g_xbox_ui_chat_focus == 3) ? COL_SEL_BG : COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 76, 320, 396, 34, (g_xbox_ui_chat_focus == 3) ? COL_ACCENT_HI : COL_BORDER);
    snprintf(row_txt, sizeof(row_txt), "Jaguar Threads: < %d / 6 >", snap->num_threads);
    xbox_ui_draw_text(fb, w, h, 84, 329, row_txt, COL_TEXT);

    xbox_ui_fill_rect(fb, w, h, 76, 358, 396, 34, (g_xbox_ui_chat_focus == 4) ? COL_SEL_BG : COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 76, 358, 396, 34, (g_xbox_ui_chat_focus == 4) ? COL_ACCENT_HI : COL_BORDER);
    snprintf(row_txt, sizeof(row_txt), "Max Tokens: < %d >", snap->max_new_tokens);
    xbox_ui_draw_text(fb, w, h, 84, 367, row_txt, COL_TEXT);

    xbox_ui_fill_rect(fb, w, h, 76, 396, 396, 34, (g_xbox_ui_chat_focus == 5) ? COL_SEL_BG : COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 76, 396, 396, 34, (g_xbox_ui_chat_focus == 5) ? COL_ACCENT_HI : COL_BORDER);
    snprintf(row_txt, sizeof(row_txt), (snap->chat_temp <= 0.01f) ? "Temp: < 0.0 (Greedy) >" : "Temp: < %.1f >", snap->chat_temp);
    xbox_ui_draw_text(fb, w, h, 84, 405, row_txt, COL_TEXT);

    xbox_ui_fill_rect(fb, w, h, 76, 434, 396, 34, (g_xbox_ui_chat_focus == 6) ? COL_ACCENT : COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 76, 434, 396, 34, (g_xbox_ui_chat_focus == 6) ? COL_TEXT : COL_BORDER);
    xbox_ui_draw_text(fb, w, h, 84, 443, snap->busy ? "Generating... (B to Stop)" : "Run Generation (A / Start)", COL_TEXT);

    xbox_ui_fill_rect(fb, w, h, 76, 472, 396, 38, (g_xbox_ui_chat_focus == 7) ? COL_SEL_BG : COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 76, 472, 396, 38, (g_xbox_ui_chat_focus == 7) ? COL_ACCENT_HI : COL_BORDER);
    snprintf(row_txt, sizeof(row_txt), "Preset [%d/4]: %.32s", g_xbox_ui_preset_idx + 1, g_xbox_ui_presets[g_xbox_ui_preset_idx]);
    xbox_ui_draw_text(fb, w, h, 84, 483, row_txt, COL_MUTED);

    snprintf(row_txt, sizeof(row_txt), "Prefill: %.1f | Decode: %.1f tok/s",
             snap->last_prefill_tok_s, snap->last_tok_s);
    xbox_ui_draw_text(fb, w, h, 80, 522, row_txt, COL_ACCENT_HI);
    snprintf(row_txt, sizeof(row_txt), "Sparsity: %.1f%% | Gen: %d tok",
             snap->last_sparsity * 100.0, snap->gen_tokens);
    xbox_ui_draw_text(fb, w, h, 80, 544, row_txt, COL_TEXT);
    xbox_ui_draw_text(fb, w, h, 80, 570, "Press X for Controller Keyboard", COL_CYAN);
    xbox_ui_draw_text(fb, w, h, 80, 592, "Or type directly on USB Keyboard", COL_MUTED);

    xbox_ui_fill_rect(fb, w, h, 500, 128, 716, 86, COL_PANEL_ALT);
    xbox_ui_draw_border(fb, w, h, 500, 128, 716, 86, COL_BORDER);
    xbox_ui_draw_text(fb, w, h, 514, 136, "PROMPT:", COL_CYAN);
    xbox_ui_draw_text_wrapped(fb, w, h, 514, 156, 86, 3, snap->prompt, COL_TEXT);

    xbox_ui_fill_rect(fb, w, h, 500, 224, 716, 410, COL_PANEL_ALT);
    xbox_ui_draw_border(fb, w, h, 500, 224, 716, 410, COL_BORDER);
    xbox_ui_draw_text(fb, w, h, 514, 232, "STREAMING OUTPUT (Y: Clear):", COL_CYAN);
    xbox_ui_draw_text_wrapped(fb, w, h, 514, 254, 86, 20,
                              snap->transcript[0] ? snap->transcript : "(Output will stream here token-by-token...)",
                              snap->transcript[0] ? COL_TEXT : COL_MUTED);

    if (g_xbox_ui_osk_open) xbox_ui_render_osk_overlay(fb, w, h, snap);
}

void xbox_ui_render_train_tab(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap) {
    xbox_ui_draw_text(fb, w, h, 72, 132, "ON-CONSOLE GCN 1.1 DIRECT3D 12 TRAINING", COL_CYAN);
    char tline[128];

    const char* c_name = (snap->sel_corpus >= 0 && snap->sel_corpus < snap->n_corpora) ? snap->corpora[snap->sel_corpus].name : "(none .txt)";
    int has_tb = (snap->sel_train_bpe >= 0 && snap->sel_train_bpe < snap->n_bpes);
    const char* b_name = has_tb ? snap->bpes[snap->sel_train_bpe].name : "(none .silbpe)";
    int32_t tb_vocab = has_tb ? snap->bpes[snap->sel_train_bpe].vocab_size : 0;
    int tok_ok = (has_tb && tb_vocab > 0 && tb_vocab <= 8192);
    char labels[10][96];
    snprintf(labels[0], 96, "Corpus    : < %.34s >", c_name);
    snprintf(labels[1], 96, "Tokenizer : < %.25s (%d) >", b_name, tb_vocab);
    snprintf(labels[2], 96, "Model Size: < Shale-%dM >", snap->train_size);
    snprintf(labels[3], 96, "Steps     : < %d >", snap->train_steps);
    snprintf(labels[4], 96, "Quantize  : < %s >", snap->train_qat ? "BitNet T158 STE QAT" : "FP32");
    snprintf(labels[5], 96, "Grad Accum: < %d microbatches >", snap->train_grad_accum);
    snprintf(labels[6], 96, "Hybrid    : < %s >", snap->train_dual ? "GPU + Jaguar 5T (Auto)" : "GPU Only");
    snprintf(labels[7], 96, "Run GCN 1.1 Train-Check (SGEMM GFLOP/s)");
    snprintf(labels[8], 96, "Start On-Console GPU Training");
    snprintf(labels[9], 96, "Eval Selected Model (--eval)");

    for (int i = 0; i < 10; i++) {
        int ty = 158 + i * 38;
        int sel = (g_xbox_ui_train_focus == i);
        int tok_warn = (i == 1 && has_tb && !tok_ok);
        uint32_t bcol = tok_warn ? COL_RED : (sel ? COL_ACCENT_HI : COL_BORDER);
        uint32_t tcol = tok_warn ? COL_RED : (sel ? COL_TEXT : COL_MUTED);
        xbox_ui_fill_rect(fb, w, h, 72, ty, 460, 32, (i >= 7 && sel) ? COL_ACCENT : (sel ? COL_SEL_BG : COL_PANEL_ALT));
        xbox_ui_draw_border(fb, w, h, 72, ty, 460, 32, bcol);
        xbox_ui_draw_text(fb, w, h, 84, ty + 8, labels[i], tcol);
    }

    float max_l = 10.0f;
    for (int i = 0; i < snap->train_loss_count; i++) {
        if (snap->train_loss_hist[i] > max_l) max_l = snap->train_loss_hist[i] * 1.1f;
    }
    if (snap->train_val_loss > 0.0f) {
        snprintf(tline, sizeof(tline), "step %d/%d | loss %.4f | val %.4f (PPL %.1f) | %.0f tok/s",
                 snap->train_cur_step, snap->train_steps, snap->train_loss,
                 snap->train_val_loss, snap->train_val_ppl, snap->last_tok_s);
    } else {
        snprintf(tline, sizeof(tline), "step %d/%d | loss %.4f | %.0f tok/s",
                 snap->train_cur_step, snap->train_steps, snap->train_loss, snap->last_tok_s);
    }
    int lhead = (snap->train_loss_count < XBOX_PERF_SAMPLES) ? snap->train_loss_count : 0;
    xbox_ui_draw_tm_graph(fb, w, h, 560, 166, 640, 310, snap->train_loss_hist, lhead, snap->train_loss_count,
                          max_l, TM_SHALE_LINE, TM_SHALE_FILL, "Training Cross-Entropy Loss (GCN 1.1 D3D12)", tline);
    if (snap->train_split_cpu > 0) {
        snprintf(tline, sizeof(tline), "Hybrid Split: %dG+%dC | GPU: %.0f ms | CPU: %.0f ms",
                 snap->train_split_gpu, snap->train_split_cpu, snap->train_gpu_ms, snap->train_cpu_ms);
        xbox_ui_draw_text(fb, w, h, 560, 494, tline, COL_CYAN);
    }
    if (has_tb && !tok_ok) {
        snprintf(tline, sizeof(tline), "WARNING: Tokenizer vocab=%d mismatches Shale-%dM (need <=8192, e.g. 4096)!",
                 tb_vocab, snap->train_size);
        xbox_ui_draw_text(fb, w, h, 560, 518, tline, COL_RED);
    } else {
        snprintf(tline, sizeof(tline), "Tokenizer OK (vocab=%d) -> shale_xbox_%dm_{fp32,q4,t158}.sil",
                 tb_vocab, snap->train_size);
        xbox_ui_draw_text(fb, w, h, 560, 518, tline, COL_MUTED);
    }
}

void xbox_ui_render_logs_tab(uint32_t* fb, int w, int h) {
    xbox_ui_draw_text(fb, w, h, 64, 128, "LIVE SHALE CONSOLE (stdout / stderr)", COL_CYAN);
    static char log_buf[32768];
    int total_lines = 0;
    size_t llen = xbox_log_copy_lines(log_buf, sizeof(log_buf), 26 + g_xbox_ui_log_scroll, &total_lines);
    if (g_xbox_ui_log_scroll > 0 && llen > 0) {
        int trimmed = 0;
        size_t end = llen;
        while (end > 0 && trimmed < g_xbox_ui_log_scroll) {
            end--;
            if (log_buf[end] == '\n') trimmed++;
        }
        if (end > 0) log_buf[end] = '\0';
        else g_xbox_ui_log_scroll = 0;
    }
    xbox_ui_draw_text_wrapped(fb, w, h, 64, 154, 142, 26, log_buf, COL_TEXT);
}

void xbox_ui_render_io_tab(uint32_t* fb, int w, int h, int frame_idx, const XboxRunnerSnapshot* snap) {
    int n_act = 0, first_slot = -1;
    double agg_mb_s = 0.0;
    for (int s = 0; s < XBOX_MAX_IO_SLOTS; s++) {
        if (snap->io_active[s].active) {
            if (first_slot < 0) first_slot = s;
            agg_mb_s += snap->io_active[s].mb_s;
            n_act++;
        }
    }
    char iohdr[128];
    if (n_act > 0) {
        snprintf(iohdr, sizeof(iohdr), "ACTIVE FILE I/O (%d active | %.1f MB/s)", n_act, agg_mb_s);
    } else {
        snprintf(iohdr, sizeof(iohdr), "ACTIVE FILE I/O & TRANSFERS");
    }
    xbox_ui_draw_text(fb, w, h, 72, 128, iohdr, COL_CYAN);
    xbox_ui_fill_rect(fb, w, h, 72, 152, 1136, 136, COL_PANEL_ALT);
    xbox_ui_draw_border(fb, w, h, 72, 152, 1136, 136, (n_act > 0) ? COL_ACCENT_HI : COL_BORDER);
    if (n_act == 1 && first_slot >= 0) {
        const XboxIoEntry* ioe = &snap->io_active[first_slot];
        char ioline[256];
        double done_mb = (double)ioe->bytes_done / (1024.0 * 1024.0);
        double tot_mb  = (double)ioe->bytes_total / (1024.0 * 1024.0);
        snprintf(ioline, sizeof(ioline), "[%s] %.48s  |  From: %.32s", ioe->op, ioe->name, ioe->source);
        xbox_ui_draw_text(fb, w, h, 90, 170, ioline, COL_TEXT);
        if (ioe->bytes_total > 0) {
            double pct = (double)ioe->bytes_done / (double)ioe->bytes_total;
            if (pct > 1.0) pct = 1.0;
            snprintf(ioline, sizeof(ioline), "%.1f / %.1f MB (%.0f%%)  |  %.1f MB/s",
                     done_mb, tot_mb, pct * 100.0, ioe->mb_s);
            xbox_ui_draw_text(fb, w, h, 90, 196, ioline, COL_ACCENT_HI);
            xbox_ui_fill_rect(fb, w, h, 90, 230, 1098, 22, COL_CHART_BG);
            xbox_ui_draw_border(fb, w, h, 90, 230, 1098, 22, COL_BORDER);
            xbox_ui_fill_rect(fb, w, h, 92, 232, (int)(1094.0 * pct), 18, COL_ACCENT_HI);
        } else {
            snprintf(ioline, sizeof(ioline), "%.1f MB transferred  |  %.1f MB/s", done_mb, ioe->mb_s);
            xbox_ui_draw_text(fb, w, h, 90, 196, ioline, COL_AMBER);
            xbox_ui_fill_rect(fb, w, h, 90, 230, 1098, 22, COL_CHART_BG);
            xbox_ui_draw_border(fb, w, h, 90, 230, 1098, 22, COL_BORDER);
            int px = 92 + ((frame_idx * 12) % 900);
            xbox_ui_fill_rect(fb, w, h, px, 232, 194, 18, COL_CYAN);
        }
    } else if (n_act > 1) {
        int row = 0;
        for (int s = 0; s < XBOX_MAX_IO_SLOTS && row < 4; s++) {
            const XboxIoEntry* ioe = &snap->io_active[s];
            if (!ioe->active) continue;
            int ry = 160 + row * 31;
            double done_mb = (double)ioe->bytes_done / (1024.0 * 1024.0);
            double tot_mb  = (double)ioe->bytes_total / (1024.0 * 1024.0);
            char ioline[160];
            if (ioe->bytes_total > 0) {
                snprintf(ioline, sizeof(ioline), "[%-6.6s] %-24.24s %6.1f/%-6.1fMB %5.1fMB/s",
                         ioe->op, ioe->name, done_mb, tot_mb, ioe->mb_s);
            } else {
                snprintf(ioline, sizeof(ioline), "[%-6.6s] %-24.24s %6.1fMB        %5.1fMB/s",
                         ioe->op, ioe->name, done_mb, ioe->mb_s);
            }
            xbox_ui_draw_text(fb, w, h, 90, ry + 4, ioline, COL_TEXT);
            xbox_ui_fill_rect(fb, w, h, 760, ry + 5, 428, 16, COL_CHART_BG);
            xbox_ui_draw_border(fb, w, h, 760, ry + 5, 428, 16, COL_BORDER);
            if (ioe->bytes_total > 0) {
                double pct = (double)ioe->bytes_done / (double)ioe->bytes_total;
                if (pct > 1.0) pct = 1.0;
                xbox_ui_fill_rect(fb, w, h, 762, ry + 7, (int)(424.0 * pct), 12, COL_ACCENT_HI);
            } else {
                int px = 762 + (((frame_idx * 10) + s * 60) % 330);
                xbox_ui_fill_rect(fb, w, h, px, ry + 7, 94, 12, COL_CYAN);
            }
            row++;
        }
    } else {
        xbox_ui_draw_text(fb, w, h, 90, 184, "Idle - no active network fetch, upload, or model I/O.", COL_MUTED);
        xbox_ui_draw_text(fb, w, h, 90, 214, "Parallel /upload & /fetch transfers (up to 4 concurrent bars), model loads, and saves appear here.", COL_MUTED);
    }

    xbox_ui_fill_rect(fb, w, h, 72, 300, 558, 332, COL_PANEL_ALT);
    xbox_ui_draw_border(fb, w, h, 72, 300, 558, 332, COL_BORDER);
    xbox_ui_draw_text(fb, w, h, 88, 314, "RECENT TRANSFERS", COL_CYAN);
    if (snap->io_hist_count == 0) {
        xbox_ui_draw_text(fb, w, h, 88, 344, "(No completed transfers yet)", COL_MUTED);
    } else {
        for (int i = 0; i < snap->io_hist_count && i < 8; i++) {
            const XboxIoEntry* he = &snap->io_hist[i];
            char hline[128];
            snprintf(hline, sizeof(hline), "%-6s %-22.22s %6.1fMB %5.1fMB/s %s",
                     he->op, he->name, (double)he->bytes_done / (1024.0 * 1024.0),
                     he->mb_s, (he->status > 0) ? "OK" : "ERR");
            xbox_ui_draw_text(fb, w, h, 88, 344 + i * 28, hline, (he->status > 0) ? COL_TEXT : COL_RED);
        }
    }

    xbox_ui_fill_rect(fb, w, h, 650, 300, 558, 332, COL_PANEL_ALT);
    xbox_ui_draw_border(fb, w, h, 650, 300, 558, 332, COL_BORDER);
    uint64_t tot_bytes = 0;
    for (int i = 0; i < snap->n_all_files; i++) tot_bytes += snap->all_files[i].size_bytes;
    char slhdr[128];
    snprintf(slhdr, sizeof(slhdr), "LOCALSTATE (%d files, %.1f MB) [A:Rescan]",
             snap->n_all_files, (double)tot_bytes / (1024.0 * 1024.0));
    xbox_ui_draw_text(fb, w, h, 666, 314, slhdr, COL_CYAN);
    for (int i = 0; i < 10 && (g_xbox_ui_io_scroll + i) < snap->n_all_files; i++) {
        const XboxFileEntry* fe = &snap->all_files[g_xbox_ui_io_scroll + i];
        char fline[128];
        snprintf(fline, sizeof(fline), "%-34.34s %8.1f MB", fe->name, (double)fe->size_bytes / (1024.0 * 1024.0));
        xbox_ui_draw_text(fb, w, h, 666, 344 + i * 26, fline, (fe->kind == 1) ? COL_TEXT : COL_MUTED);
    }
}
