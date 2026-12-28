#include "monitor_internal.hpp"

bool is_safe_filename(const std::string& s, const char* suffix) {
    size_t slen = strlen(suffix);
    if (s.size() <= slen || s.size() > 160) return false;
    if (s.compare(s.size() - slen, slen, suffix) != 0) return false;
    if (s.find("..") != std::string::npos) return false;
    for (unsigned char c : s) {
        if (!(isalnum(c) || c == '.' || c == '_' || c == '-')) return false;
    }
    return true;
}

static std::string win_quote_arg(const std::string& a) {
    std::string out;
    out.push_back('"');
    for (size_t i = 0; i < a.size(); i++) {
        size_t bs = 0;
        while (i < a.size() && a[i] == '\\') { bs++; i++; }
        if (i == a.size()) {
            out.append(bs * 2, '\\');
            break;
        } else if (a[i] == '"') {
            out.append(bs * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(bs, '\\');
            out.push_back(a[i]);
        }
    }
    out.push_back('"');
    return out;
}

static bool json_get_raw(const std::string& j, const char* key, size_t& out_pos) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = j.find(pat);
    while (p != std::string::npos) {
        size_t c = p + pat.size();
        while (c < j.size() && (j[c] == ' ' || j[c] == '\t' || j[c] == '\r' || j[c] == '\n')) c++;
        if (c < j.size() && j[c] == ':') {
            c++;
            while (c < j.size() && (j[c] == ' ' || j[c] == '\t' || j[c] == '\r' || j[c] == '\n')) c++;
            out_pos = c;
            return true;
        }
        p = j.find(pat, p + 1);
    }
    return false;
}

static std::string json_get_str(const std::string& j, const char* key, const std::string& def = "") {
    size_t p = 0;
    if (!json_get_raw(j, key, p) || p >= j.size() || j[p] != '"') return def;
    p++;
    std::string out;
    while (p < j.size() && j[p] != '"') {
        if (j[p] == '\\' && p + 1 < j.size()) {
            char n = j[++p];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else if (n == '"' || n == '\\' || n == '/') out.push_back(n);
            else if (n == 'u' && p + 4 < j.size()) {
                unsigned cp = 0;
                if (sscanf(j.c_str() + p + 1, "%4x", &cp) == 1 && cp < 128) out.push_back((char)cp);
                p += 4;
            }
        } else {
            out.push_back(j[p]);
        }
        p++;
    }
    return out;
}

static double json_get_num(const std::string& j, const char* key, double def) {
    size_t p = 0;
    if (!json_get_raw(j, key, p) || p >= j.size()) return def;
    char* endp = nullptr;
    double v = strtod(j.c_str() + p, &endp);
    return (endp != j.c_str() + p) ? v : def;
}

static bool json_get_bool(const std::string& j, const char* key, bool def) {
    size_t p = 0;
    if (!json_get_raw(j, key, p) || p >= j.size()) return def;
    if (j.compare(p, 4, "true") == 0) return true;
    if (j.compare(p, 5, "false") == 0) return false;
    return def;
}

std::string run_chat_generate(const std::string& req_body) {
    std::string model = json_get_str(req_body, "model");
    std::string bpe = json_get_str(req_body, "bpe");
    std::string backend = json_get_str(req_body, "backend", "rdna3");
    std::string kv = json_get_str(req_body, "kv", "fp32");
    std::string prompt = json_get_str(req_body, "prompt");
    int tokens = (int)std::max(8.0, std::min(1024.0, json_get_num(req_body, "tokens", 160.0)));
    double temp = std::max(0.0, std::min(2.0, json_get_num(req_body, "temp", 0.7)));
    double top_p = std::max(0.1, std::min(1.0, json_get_num(req_body, "top_p", 0.9)));
    double min_p = std::max(0.0, std::min(0.5, json_get_num(req_body, "min_p", 0.08)));
    int no_rep = (int)std::max(0.0, std::min(8.0, json_get_num(req_body, "no_repeat_ngram", 4.0)));
    int rag_k = (int)std::max(1.0, std::min(8.0, json_get_num(req_body, "rag_k", 1.0)));
    std::string rag_pack = json_get_str(req_body, "rag_pack", "");
    bool use_rag = json_get_bool(req_body, "use_rag", false);
    bool chat_fmt = json_get_bool(req_body, "chat_fmt", true);

    if (!is_safe_filename(model, ".sil")) return "{\"ok\":false,\"error\":\"Invalid model filename\"}";
    if (!is_safe_filename(bpe, ".silbpe")) return "{\"ok\":false,\"error\":\"Invalid BPE filename\"}";
    if (prompt.empty()) return "{\"ok\":false,\"error\":\"Empty prompt\"}";
    if (prompt.size() > 4096) prompt.resize(4096);

    const char* allowed_be[] = { "rdna3", "rdna3_burst", "avx2_vnni", "avx2", "xe", "cpu" };
    bool be_ok = false;
    for (const char* ab : allowed_be) if (backend == ab) be_ok = true;
    if (!be_ok) backend = "rdna3";
    if (kv != "fp32" && kv != "fp16" && kv != "int8") kv = "fp32";

    std::string exe = g_cfg.shale_exe;
    if (exe.empty()) {
        char self[MAX_PATH] = {};
        GetModuleFileNameA(nullptr, self, MAX_PATH);
        std::string sp = self;
        size_t sl = sp.find_last_of("\\/");
        exe = (sl != std::string::npos ? sp.substr(0, sl + 1) : "") + "shale.exe";
    }
    std::string mpath = g_cfg.models_dir + "\\" + model;
    std::string bpath = g_cfg.data_dir + "\\" + bpe;
    std::string rpath;
    if (rag_pack == "all_v7") {
        std::vector<std::string> packs;
        bool has_w26 = (GetFileAttributesA((g_cfg.data_dir + "\\rag_wiki_2026.txt").c_str()) != INVALID_FILE_ATTRIBUTES);
        FILETIME newest_txt = {0, 0};
        bool have_txt = false;
        WIN32_FIND_DATAA rfd;
        HANDLE rh = FindFirstFileA((g_cfg.data_dir + "\\rag_*.txt").c_str(), &rfd);
        if (rh != INVALID_HANDLE_VALUE) {
            do {
                if (!(rfd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                    std::string fn = rfd.cFileName;
                    if (has_w26 && fn == "rag_wiki.txt") continue;
                    if (fn == "rag_shale_codebase.txt") continue;
                    if (is_safe_filename(fn, ".txt") && fn.compare(0, 4, "rag_") == 0) {
                        packs.push_back(fn);
                        if (!have_txt || CompareFileTime(&rfd.ftLastWriteTime, &newest_txt) > 0) {
                            newest_txt = rfd.ftLastWriteTime;
                            have_txt = true;
                        }
                    }
                }
            } while (FindNextFileA(rh, &rfd));
            FindClose(rh);
        }
        std::string silrag = g_cfg.data_dir + "\\rag_all_v7.silrag";
        WIN32_FILE_ATTRIBUTE_DATA sfad;
        if (have_txt && GetFileAttributesExA(silrag.c_str(), GetFileExInfoStandard, &sfad) &&
            CompareFileTime(&sfad.ftLastWriteTime, &newest_txt) >= 0) {
            rpath = silrag;
        } else {
            std::sort(packs.begin(), packs.end(), [](const std::string& a, const std::string& b) {
                if (a == "rag_wiki_2026.txt") return true;
                if (b == "rag_wiki_2026.txt") return false;
                return a < b;
            });
            for (const auto& pn : packs) {
                if (!rpath.empty()) rpath += ",";
                rpath += g_cfg.data_dir + "\\" + pn;
            }
            if (rpath.empty()) rpath = g_cfg.data_dir + "\\rag_wiki.txt";
        }
    } else if (!rag_pack.empty() && is_safe_filename(rag_pack, ".txt") && rag_pack.compare(0, 4, "rag_") == 0) {
        rpath = g_cfg.data_dir + "\\" + rag_pack;
    } else {
        std::string w26 = g_cfg.data_dir + "\\rag_wiki_2026.txt";
        rpath = (GetFileAttributesA(w26.c_str()) != INVALID_FILE_ATTRIBUTES) ? w26 : (g_cfg.data_dir + "\\rag_wiki.txt");
    }
    if (GetFileAttributesA(exe.c_str()) == INVALID_FILE_ATTRIBUTES)
        return "{\"ok\":false,\"error\":\"shale.exe not found\"}";

    std::string cmd = win_quote_arg(exe) + " --generate " + win_quote_arg(mpath) + " " + win_quote_arg(bpath) +
                      " --backend " + backend + " --kv " + kv +
                      (chat_fmt ? " --chat-fmt" : " --no-chat-fmt");
    char num[128];
    snprintf(num, sizeof(num), " --tokens %d --temp %.3f --top-p %.3f --min-p %.3f --no-repeat-ngram %d",
             tokens, temp, top_p, min_p, no_rep);
    cmd += num;
    bool rag_ok = !rpath.empty() && (rpath.find(',') != std::string::npos || GetFileAttributesA(rpath.c_str()) != INVALID_FILE_ATTRIBUTES);
    if (use_rag && rag_ok) {
        snprintf(num, sizeof(num), " --rag-k %d", rag_k);
        cmd += " --rag " + win_quote_arg(rpath) + num;
    }
    cmd += " --prompt " + win_quote_arg(prompt);

    /* Ensure Working Directory is repo root so kernels/ dxil path resolves cleanly */
    std::string cwd;
    {
        size_t sl = exe.find_last_of("\\/");
        if (sl != std::string::npos) {
            std::string bin_dir = exe.substr(0, sl);
            size_t s2 = bin_dir.find_last_of("\\/");
            if (s2 != std::string::npos) {
                std::string build_dir = bin_dir.substr(0, s2);
                size_t s3 = build_dir.find_last_of("\\/");
                if (s3 != std::string::npos) cwd = build_dir.substr(0, s3);
            }
        }
    }

    EnterCriticalSection(&g_chat_cs);
    ULONGLONG t0 = GetTickCount64();

    SECURITY_ATTRIBUTES sa = {};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE h_rd = nullptr, h_wr = nullptr;
    if (!CreatePipe(&h_rd, &h_wr, &sa, 0)) {
        LeaveCriticalSection(&g_chat_cs);
        return "{\"ok\":false,\"error\":\"CreatePipe failed\"}";
    }
    SetHandleInformation(h_rd, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdOutput = h_wr;
    si.hStdError = h_wr;
    si.hStdInput = nullptr;
    PROCESS_INFORMATION pi = {};
    std::vector<char> cmd_mut(cmd.begin(), cmd.end());
    cmd_mut.push_back('\0');
    BOOL ok = CreateProcessA(nullptr, cmd_mut.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                             nullptr, cwd.empty() ? nullptr : cwd.c_str(), &si, &pi);
    CloseHandle(h_wr);
    if (!ok) {
        CloseHandle(h_rd);
        LeaveCriticalSection(&g_chat_cs);
        return "{\"ok\":false,\"error\":\"CreateProcess failed\"}";
    }

    std::string raw;
    char buf[4096];
    DWORD nr = 0;
    while (ReadFile(h_rd, buf, sizeof(buf), &nr, nullptr) && nr > 0) {
        if (raw.size() < 262144) {
            size_t avail = 262144 - raw.size();
            raw.append(buf, std::min<size_t>(nr, avail));
        }
    }
    WaitForSingleObject(pi.hProcess, 30000);
    CloseHandle(h_rd);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    ULONGLONG elapsed_ms = GetTickCount64() - t0;
    LeaveCriticalSection(&g_chat_cs);

    std::string stats;
    size_t st_pos = raw.rfind("[STATS]");
    if (st_pos != std::string::npos) {
        size_t st_end = raw.find('\n', st_pos);
        stats = raw.substr(st_pos, st_end == std::string::npos ? std::string::npos : (st_end - st_pos));
        while (!stats.empty() && (stats.back() == '\r' || stats.back() == '\n' || stats.back() == ' ')) stats.pop_back();
    }
    std::string reply;
    size_t end_r = (st_pos != std::string::npos) ? st_pos : raw.size();
    size_t as_pos = raw.find("\nAssistant:");
    if (as_pos != std::string::npos && as_pos < end_r) {
        as_pos += 1;
    } else {
        as_pos = raw.find("Assistant:");
        if (as_pos >= end_r) as_pos = std::string::npos;
    }
    if (as_pos != std::string::npos) {
        size_t s0 = as_pos + 10;
        if (s0 < end_r && raw[s0] == ' ') s0++;
        reply = raw.substr(s0, end_r - s0);
    } else {
        reply = raw.substr(0, end_r);
    }
    while (!reply.empty() && (reply.back() == '\r' || reply.back() == '\n' || reply.back() == ' ')) reply.pop_back();
    while (!reply.empty() && (reply.front() == '\r' || reply.front() == '\n')) reply.erase(reply.begin());

    char hdr[128];
    snprintf(hdr, sizeof(hdr), "{\"ok\":true,\"elapsed_ms\":%llu,\"reply\":\"", (unsigned long long)elapsed_ms);
    std::string out = hdr;
    out += json_esc(reply);
    out += "\",\"stats\":\"";
    out += json_esc(stats);
    out += "\"}";
    return out;
}
