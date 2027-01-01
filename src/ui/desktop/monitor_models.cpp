#include "monitor_internal.hpp"

std::string detect_lan_ip() {
    SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET) return "127.0.0.1";
    sockaddr_in dst = {};
    dst.sin_family = AF_INET;
    dst.sin_port = htons(80);
    inet_pton(AF_INET, "192.0.2.1", &dst.sin_addr);
    char buf[64] = "127.0.0.1";
    if (connect(s, (sockaddr*)&dst, sizeof(dst)) == 0) {
        sockaddr_in name = {};
        int nl = sizeof(name);
        if (getsockname(s, (sockaddr*)&name, &nl) == 0) {
            inet_ntop(AF_INET, &name.sin_addr, buf, sizeof(buf));
        }
    }
    closesocket(s);
    return buf;
}

std::string read_cpu_brand() {
    unsigned int regs[4] = {};
    char brand[64] = {};
    __cpuid(0x80000000, regs[0], regs[1], regs[2], regs[3]);
    if (regs[0] >= 0x80000004) {
        for (int i = 0; i < 3; i++) {
            __cpuid(0x80000002 + i, regs[0], regs[1], regs[2], regs[3]);
            memcpy(brand + i * 16, regs, 16);
        }
    }
    std::string s = brand;
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s.empty() ? "x86-64 CPU" : s;
}

void detect_pe_cores(std::vector<uint8_t>& is_p_core, int& p_cores, int& e_cores, int& n_threads) {
    SYSTEM_INFO si = {};
    GetSystemInfo(&si);
    n_threads = (int)si.dwNumberOfProcessors;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 256) n_threads = 256;
    is_p_core.assign((size_t)n_threads, 1);
    p_cores = 0;
    e_cores = 0;

    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) { p_cores = n_threads; return; }
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
        p_cores = n_threads;
        return;
    }

    uint8_t max_eff = 0, min_eff = 255;
    size_t off = 0;
    while (off < len) {
        auto* info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (info->Relationship == RelationProcessorCore) {
            uint8_t ec = info->Processor.EfficiencyClass;
            if (ec > max_eff) max_eff = ec;
            if (ec < min_eff) min_eff = ec;
        }
        off += info->Size;
    }
    bool hetero = (max_eff > min_eff);
    off = 0;
    while (off < len) {
        auto* info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (info->Relationship == RelationProcessorCore) {
            bool isp = !hetero || (info->Processor.EfficiencyClass == max_eff);
            if (isp) p_cores++; else e_cores++;
            for (WORD g = 0; g < info->Processor.GroupCount; g++) {
                KAFFINITY mask = info->Processor.GroupMask[g].Mask;
                int base = g * 64;
                for (int b = 0; b < 64; b++) {
                    if ((mask & (KAFFINITY(1) << b)) && (base + b) < n_threads) {
                        is_p_core[(size_t)(base + b)] = isp ? 1 : 0;
                    }
                }
            }
        }
        off += info->Size;
    }
}


std::vector<ModelFile> scan_models_dir(const std::string& dir) {
    std::vector<ModelFile> out;
    if (dir.empty()) return out;
    std::wstring pat = utf8_to_utf16(dir);
    if (!pat.empty() && pat.back() != L'\\' && pat.back() != L'/') pat.push_back(L'\\');
    pat += L"*";
    WIN32_FIND_DATAW fd = {};
    HANDLE h = FindFirstFileW(pat.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        std::string name = utf16_to_utf8(fd.cFileName);
        if (name.find(".sil") == std::string::npos) continue;
        ULARGE_INTEGER sz;
        sz.HighPart = fd.nFileSizeHigh;
        sz.LowPart = fd.nFileSizeLow;
        ULARGE_INTEGER ft;
        ft.LowPart = fd.ftLastWriteTime.dwLowDateTime;
        ft.HighPart = fd.ftLastWriteTime.dwHighDateTime;
        uint64_t mtime_unix = (ft.QuadPart > 116444736000000000ULL)
            ? ((ft.QuadPart - 116444736000000000ULL) / 10000000ULL)
            : 0ULL;
        SYSTEMTIME st = {}, lt = {};
        FileTimeToSystemTime(&fd.ftLastWriteTime, &st);
        SystemTimeToTzSpecificLocalTime(nullptr, &st, &lt);
        char tbuf[32];
        snprintf(tbuf, sizeof(tbuf), "%04d-%02d-%02d %02d:%02d",
                 lt.wYear, lt.wMonth, lt.wDay, lt.wHour, lt.wMinute);
        out.push_back({ name, (double)sz.QuadPart / (1024.0 * 1024.0), tbuf, mtime_unix });
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    auto parse_wave_num = [](const std::string& name) -> int {
        size_t p = name.find("_w");
        while (p != std::string::npos) {
            if (p + 2 < name.size() && name[p + 2] >= '0' && name[p + 2] <= '9') {
                int v = 0;
                size_t j = p + 2;
                while (j < name.size() && name[j] >= '0' && name[j] <= '9') { v = v * 10 + (name[j] - '0'); j++; }
                if (j == name.size() || name[j] == '_' || name[j] == '.') return v;
            }
            p = name.find("_w", p + 2);
        }
        return -1;
    };
    auto model_tier_rank = [](const std::string& name) -> int {
        if (name.find("_merged_t158.sil") != std::string::npos) return 4;
        if (name.find("_hybrid_t158.sil") != std::string::npos) return 3;
        if (name.find("_branch_chat_t158.sil") != std::string::npos) return 2;
        if (name.find("_t158.sil") != std::string::npos) return 1;
        return 0;
    };
    std::sort(out.begin(), out.end(), [&](const ModelFile& a, const ModelFile& b) {
        int wa = parse_wave_num(a.name), wb = parse_wave_num(b.name);
        if (wa != wb) return wa > wb;
        int ta = model_tier_rank(a.name), tb = model_tier_rank(b.name);
        if (ta != tb) return ta > tb;
        if (a.mtime_unix != b.mtime_unix) return a.mtime_unix > b.mtime_unix;
        return a.name < b.name;
    });
    return out;
}


std::string build_telemetry_json(
    const std::string& cpu_brand, int p_cores, int e_cores, int n_threads,
    double cpu_total, double cpu_kern, double p_avg, double e_avg,
    const std::vector<double>& thr_pct, const std::vector<uint8_t>& is_p_core,
    double ram_total_gb, double ram_used_gb, double ram_avail_gb,
    const std::vector<GpuTelemetry>& gpus, const DiskTelemetry disks[2],
    const TrainerState& cached_tr, const std::vector<ModelFile>& cached_models,
    const std::vector<std::string>& cached_bpes, bool cached_rag_ok,
    const std::vector<std::string>& cached_rag_packs, uint64_t ts_ms, double uptime_s) {
    std::string j;
    j.reserve(32768);
    char b[4096];
    snprintf(b, sizeof(b),
             "{\"ts\":%.0f,\"uptime_s\":%.0f,\"lan_url\":\"http://%s:%d\",",
             (double)ts_ms, uptime_s, g_lan_ip.c_str(), g_cfg.port);
    j += b;
    snprintf(b, sizeof(b),
                 "\"cpu\":{\"brand\":\"%s\",\"p_cores\":%d,\"e_cores\":%d,\"threads\":%d,"
                 "\"total\":%.2f,\"kernel\":%.2f,\"p_avg\":%.2f,\"e_avg\":%.2f,\"per_thread\":[",
                 json_esc(cpu_brand).c_str(), p_cores, e_cores, n_threads,
                 cpu_total, cpu_kern, p_avg, e_avg);
        j += b;
        for (int i = 0; i < n_threads; i++) {
            snprintf(b, sizeof(b), "%s%.1f", i ? "," : "", thr_pct[(size_t)i]);
            j += b;
        }
        j += "],\"is_p\":[";
        for (int i = 0; i < n_threads; i++) {
            snprintf(b, sizeof(b), "%s%d", i ? "," : "", (int)is_p_core[(size_t)i]);
            j += b;
        }
        j += "]},";

        snprintf(b, sizeof(b),
                 "\"ram\":{\"total_gb\":%.2f,\"used_gb\":%.2f,\"avail_gb\":%.2f,\"pct\":%.1f},",
                 ram_total_gb, ram_used_gb, ram_avail_gb,
                 ram_total_gb > 0.0 ? (100.0 * ram_used_gb / ram_total_gb) : 0.0);
        j += b;

        j += "\"gpus\":[";
        for (size_t i = 0; i < gpus.size(); i++) {
            const auto& g = gpus[i];
            snprintf(b, sizeof(b),
                     "%s{\"name\":\"%s\",\"vendor_id\":%u,\"is_amd\":%s,\"has_adl\":%s,"
                     "\"vram_total_mb\":%.1f,\"vram_used_mb\":%.1f,\"vram_budget_mb\":%.1f,"
                     "\"shared_total_mb\":%.1f,\"shared_used_mb\":%.1f,"
                     "\"util_gfx\":%.1f,\"util_compute\":%.1f,\"util_3d\":%.1f,\"util_copy\":%.1f,\"util_mem\":%.1f,"
                     "\"clk_gfx_mhz\":%.0f,\"clk_mem_mhz\":%.0f,"
                     "\"temp_edge_c\":%.0f,\"temp_hotspot_c\":%.0f,\"temp_mem_c\":%.0f,"
                     "\"power_w\":%.0f,\"voltage_mv\":%.0f,\"fan_rpm\":%.0f,\"fan_pct\":%.0f}",
                     i ? "," : "", json_esc(g.name).c_str(), g.vendor_id,
                     g.is_amd ? "true" : "false", g.has_adl ? "true" : "false",
                     g.vram_total_mb, g.vram_used_mb, g.vram_budget_mb,
                     g.shared_total_mb, g.shared_used_mb,
                     g.util_gfx, g.util_compute, g.util_3d, g.util_copy, g.util_mem,
                     g.clk_gfx_mhz, g.clk_mem_mhz,
                     g.temp_edge_c, g.temp_hotspot_c, g.temp_mem_c,
                     g.power_w, g.voltage_mv, g.fan_rpm, g.fan_pct);
            j += b;
        }
        j += "],";

        j += "\"disks\":[";
        for (int i = 0; i < 2; i++) {
            const auto& d = disks[i];
            snprintf(b, sizeof(b),
                     "%s{\"label\":\"%s\",\"total_gb\":%.1f,\"used_gb\":%.1f,\"free_gb\":%.1f,"
                     "\"read_mbs\":%.2f,\"write_mbs\":%.2f}",
                     i ? "," : "", d.label.c_str(), d.total_gb, d.used_gb, d.free_gb,
                     d.read_mbs, d.write_mbs);
            j += b;
        }
        j += "],";

        snprintf(b, sizeof(b),
                 "\"trainer\":{\"log_exists\":%s,\"running\":%s,\"finished\":%s,\"pid\":%u,"
                 "\"proc_ram_mb\":%.1f,\"proc_cpu_pct\":%.1f,"
                 "\"run_name\":\"%s\",\"banner\":\"%s\",\"opt\":\"%s\",\"flags\":\"%s\","
                 "\"moe_info\":\"%s\",\"moe_load\":\"%s\","
                 "\"data_info\":\"%s\",\"eval_info\":\"%s\",\"last_ckpt\":\"%s\",\"last_export\":\"%s\","
                 "\"step\":%d,\"total_steps\":%d,\"train_loss\":%.4f,\"best_train_loss\":%.4f,\"mtp_loss\":%.4f,"
                 "\"val_loss\":%.4f,\"best_val_loss\":%.4f,\"val_ppl\":%.2f,"
                 "\"lr\":%.6f,\"tok_s\":%.1f,\"qat_a\":%.3f,"
                 "\"elapsed_s\":%.0f,\"eta_s\":%.0f,\"cached_tokens\":%llu,\"tok_per_step\":%llu,",
                 cached_tr.log_exists ? "true" : "false",
                 cached_tr.running ? "true" : "false",
                 cached_tr.finished ? "true" : "false",
                 cached_tr.pid,
                 cached_tr.proc_ram_mb, cached_tr.proc_cpu_pct,
                 json_esc(cached_tr.run_name).c_str(),
                 json_esc(cached_tr.banner).c_str(),
                 json_esc(cached_tr.opt_name).c_str(),
                 json_esc(cached_tr.arch_flags).c_str(),
                 json_esc(cached_tr.moe_info).c_str(),
                 json_esc(cached_tr.moe_load).c_str(),
                 json_esc(cached_tr.data_info).c_str(),
                 json_esc(cached_tr.eval_info).c_str(),
                 json_esc(cached_tr.last_ckpt).c_str(),
                 json_esc(cached_tr.last_export).c_str(),
                 cached_tr.step, cached_tr.total_steps,
                 cached_tr.train_loss, cached_tr.best_train_loss, cached_tr.mtp_loss,
                 cached_tr.val_loss, cached_tr.best_val_loss, cached_tr.val_ppl,
                 cached_tr.lr, cached_tr.tok_s, cached_tr.qat_a,
                 cached_tr.elapsed_sec, cached_tr.eta_sec,
                 (unsigned long long)cached_tr.cached_tokens,
                 (unsigned long long)g_cfg.tok_per_step);
        j += b;

        j += "\"loss_hist\":[";
        for (size_t i = 0; i < cached_tr.loss_hist.size(); i++) {
            const auto& pt = cached_tr.loss_hist[i];
            snprintf(b, sizeof(b), "%s[%d,%.4f,%.6f,%.1f,%.2f,%.4f]",
                     i ? "," : "", pt.step, pt.loss, pt.lr, pt.tps, pt.qat_a, pt.mtp_loss);
            j += b;
        }
        j += "],\"eval_hist\":[";
        for (size_t i = 0; i < cached_tr.eval_hist.size(); i++) {
            const auto& pt = cached_tr.eval_hist[i];
            snprintf(b, sizeof(b), "%s[%d,%.4f,%.2f]", i ? "," : "", pt.step, pt.val_loss, pt.val_ppl);
            j += b;
        }
        j += "],\"log_tail\":[";
        for (size_t i = 0; i < cached_tr.log_tail.size(); i++) {
            if (i) j += ",";
            j += "\"";
            j += json_esc(cached_tr.log_tail[i]);
            j += "\"";
        }
        j += "]},\"models\":[";
        for (size_t i = 0; i < cached_models.size(); i++) {
            const auto& m = cached_models[i];
            snprintf(b, sizeof(b), "%s{\"name\":\"%s\",\"size_mb\":%.2f,\"modified\":\"%s\",\"mtime\":%llu}",
                     i ? "," : "", json_esc(m.name).c_str(), m.size_mb, m.modified.c_str(),
                     (unsigned long long)m.mtime_unix);
            j += b;
        }
        j += "],\"bpes\":[";
        for (size_t i = 0; i < cached_bpes.size(); i++) {
            snprintf(b, sizeof(b), "%s\"%s\"", i ? "," : "", json_esc(cached_bpes[i]).c_str());
            j += b;
        }
        snprintf(b, sizeof(b), "],\"rag_available\":%s,\"rag_packs\":[", cached_rag_ok ? "true" : "false");
        j += b;
        for (size_t i = 0; i < cached_rag_packs.size(); i++) {
            snprintf(b, sizeof(b), "%s\"%s\"", i ? "," : "", json_esc(cached_rag_packs[i]).c_str());
            j += b;
        }
        j += "]}";
    return j;
}
