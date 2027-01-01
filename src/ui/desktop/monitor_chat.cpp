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

static std::string normalize_lf(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') continue;
        out.push_back(s[i]);
    }
    return out;
}

static bool json_read_string_at(const std::string& j, size_t& pos, std::string& out) {
    if (pos >= j.size() || j[pos] != '"') return false;
    pos++;
    out.clear();
    while (pos < j.size() && j[pos] != '"') {
        if (j[pos] == '\\' && pos + 1 < j.size()) {
            char n = j[++pos];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else if (n == '"' || n == '\\' || n == '/') out.push_back(n);
            else if (n == 'u' && pos + 4 < j.size()) {
                unsigned cp = 0;
                if (sscanf(j.c_str() + pos + 1, "%4x", &cp) == 1 && cp < 128) out.push_back((char)cp);
                pos += 4;
            }
        } else {
            out.push_back(j[pos]);
        }
        pos++;
    }
    if (pos >= j.size() || j[pos] != '"') return false;
    pos++;
    return true;
}

static void json_skip_ws(const std::string& j, size_t& p) {
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\r' || j[p] == '\n')) p++;
}

static std::string json_get_str(const std::string& j, const char* key, const std::string& def = "") {
    size_t p = 0;
    std::string out;
    if (!json_get_raw(j, key, p) || !json_read_string_at(j, p, out)) return def;
    return out;
}

static std::vector<std::pair<std::string, std::string>> json_get_history(const std::string& j) {
    std::vector<std::pair<std::string, std::string>> turns;
    size_t p = 0;
    if (!json_get_raw(j, "history", p) || p >= j.size() || j[p] != '[') return turns;
    p++;
    while (p < j.size()) {
        json_skip_ws(j, p);
        if (p >= j.size() || j[p] == ']') break;
        if (j[p] == ',') { p++; continue; }
        if (j[p] != '{') break;
        p++;
        std::string role, content;
        while (p < j.size()) {
            json_skip_ws(j, p);
            if (p >= j.size() || j[p] == '}') { if (p < j.size()) p++; break; }
            if (j[p] == ',') { p++; continue; }
            std::string k;
            if (!json_read_string_at(j, p, k)) break;
            json_skip_ws(j, p);
            if (p >= j.size() || j[p] != ':') break;
            p++;
            json_skip_ws(j, p);
            if (p < j.size() && j[p] == '"') {
                std::string v;
                if (!json_read_string_at(j, p, v)) break;
                if (k == "role") role = v;
                else if (k == "content") content = normalize_lf(v);
            } else {
                while (p < j.size() && j[p] != ',' && j[p] != '}') p++;
            }
        }
        if ((role == "user" || role == "assistant") && !content.empty()) {
            turns.emplace_back(std::move(role), std::move(content));
        }
    }
    return turns;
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

static std::string build_rag_query(const std::string& prompt,
                                   const std::vector<std::pair<std::string, std::string>>& history) {
    if (history.empty()) return prompt;
    size_t words = 0;
    bool in_w = false;
    for (char c : prompt) {
        bool sp = (c == ' ' || c == '\t' || c == '\r' || c == '\n');
        if (!sp && !in_w) { words++; in_w = true; }
        else if (sp) { in_w = false; }
    }
    if (words <= 3 || prompt.size() < 24) {
        for (size_t i = history.size(); i > 0; i--) {
            if (history[i - 1].first == "user" && !history[i - 1].second.empty()) {
                std::string q = history[i - 1].second + " " + prompt;
                if (q.size() > 512) q.resize(512);
                return q;
            }
        }
    }
    return prompt;
}

std::string run_chat_generate(const std::string& req_body) {
    std::string model = json_get_str(req_body, "model");
    std::string bpe = json_get_str(req_body, "bpe");
    std::string backend = json_get_str(req_body, "backend", "rdna3");
    std::string kv = json_get_str(req_body, "kv", "fp32");
    std::string prompt = normalize_lf(json_get_str(req_body, "prompt"));
    auto history = json_get_history(req_body);
    int tokens = (int)std::max(8.0, std::min(1024.0, json_get_num(req_body, "tokens", 160.0)));
    double temp = std::max(0.0, std::min(2.0, json_get_num(req_body, "temp", 0.7)));
    double top_p = std::max(0.1, std::min(1.0, json_get_num(req_body, "top_p", 0.9)));
    double min_p = std::max(0.0, std::min(0.5, json_get_num(req_body, "min_p", 0.08)));
    int no_rep = (int)std::max(0.0, std::min(8.0, json_get_num(req_body, "no_repeat_ngram", 4.0)));
    int rag_k = (int)std::max(1.0, std::min(8.0, json_get_num(req_body, "rag_k", 3.0)));
    std::string rag_pack = json_get_str(req_body, "rag_pack", "");
    bool use_rag = json_get_bool(req_body, "use_rag", false);
    bool chat_fmt = json_get_bool(req_body, "chat_fmt", true);
    bool inject_date = json_get_bool(req_body, "inject_date", false);
    std::string sys_prompt;
    if (inject_date) {
        SYSTEMTIME lt = {};
        GetLocalTime(&lt);
        char dbuf[64];
        snprintf(dbuf, sizeof(dbuf), "Current date: %04u-%02u-%02u",
                 (unsigned)lt.wYear, (unsigned)lt.wMonth, (unsigned)lt.wDay);
        sys_prompt = dbuf;
    }

    if (!is_safe_filename(model, ".sil")) return "{\"ok\":false,\"error\":\"Invalid model filename\"}";
    if (!is_safe_filename(bpe, ".silbpe")) return "{\"ok\":false,\"error\":\"Invalid BPE filename\"}";
    if (prompt.empty()) return "{\"ok\":false,\"error\":\"Empty prompt\"}";
    if (prompt.size() > 4096) prompt.resize(4096);

    std::string eff_prompt;
    if (history.empty()) {
        eff_prompt = prompt;
    } else {
        const size_t max_combined = 7000;
        size_t start_idx = history.size();
        size_t used = prompt.size();
        for (size_t i = history.size(); i > 0; i--) {
            size_t add = history[i - 1].second.size() + 14;
            if (used + add > max_combined) break;
            used += add;
            start_idx = i - 1;
        }
        while (start_idx < history.size() && history[start_idx].first != "user") start_idx++;
        if (start_idx >= history.size()) {
            eff_prompt = prompt;
        } else if (chat_fmt) {
            eff_prompt = history[start_idx].second;
            for (size_t i = start_idx + 1; i < history.size(); i++) {
                eff_prompt += (history[i].first == "assistant") ? "\nAssistant: " : "\nUser: ";
                eff_prompt += history[i].second;
            }
            eff_prompt += "\nUser: ";
            eff_prompt += prompt;
        } else {
            for (size_t i = start_idx; i < history.size(); i++) {
                if (!eff_prompt.empty()) eff_prompt.push_back('\n');
                eff_prompt += history[i].second;
            }
            eff_prompt.push_back('\n');
            eff_prompt += prompt;
        }
    }
    if (!sys_prompt.empty() && eff_prompt.rfind(sys_prompt, 0) != 0) {
        eff_prompt = sys_prompt + "\n" + eff_prompt;
    }
    if (eff_prompt.size() > 8192) eff_prompt.resize(8192);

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
    std::string epath;
    if (rag_pack == "all_v7" || rag_pack == "hybrid_v2") {
        std::string hv2 = g_cfg.data_dir + "\\rag_open_v7_hybrid_v2.silrag";
        std::string emb2 = g_cfg.data_dir + "\\embedder\\shale_emb_v2_6l384.silemb";
        bool has_hv2 = (GetFileAttributesA(hv2.c_str()) != INVALID_FILE_ATTRIBUTES);
        bool has_emb2 = (GetFileAttributesA(emb2.c_str()) != INVALID_FILE_ATTRIBUTES);
        if (has_hv2 && has_emb2) {
            rpath = hv2;
            epath = emb2;
        }
    }
    if (rpath.empty() && rag_pack == "all_v7") {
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
        if (!epath.empty()) cmd += " --rag-embed " + win_quote_arg(epath);
        if (!history.empty()) cmd += " --rag-query " + win_quote_arg(build_rag_query(prompt, history));
    }
    cmd += " --prompt " + win_quote_arg(eff_prompt);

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

    std::string resident_json;
    if (try_chat_via_resident_server(exe, cwd, mpath, bpath, backend, kv,
                                     prompt, eff_prompt, history,
                                     tokens, temp, top_p, min_p, no_rep,
                                     use_rag && rag_ok, rpath, rag_k, chat_fmt,
                                     resident_json, epath, sys_prompt)) {
        return resident_json;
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

    std::string raw_norm = normalize_lf(raw);
    std::string stats;
    size_t st_pos = raw_norm.rfind("[STATS]");
    if (st_pos != std::string::npos) {
        size_t st_end = raw_norm.find('\n', st_pos);
        stats = raw_norm.substr(st_pos, st_end == std::string::npos ? std::string::npos : (st_end - st_pos));
        while (!stats.empty() && (stats.back() == '\r' || stats.back() == '\n' || stats.back() == ' ')) stats.pop_back();
    }
    std::string reply;
    size_t end_r = (st_pos != std::string::npos) ? st_pos : raw_norm.size();
    size_t match_end = std::string::npos;
    size_t p_pos = raw_norm.find(eff_prompt);
    if (p_pos != std::string::npos && p_pos + eff_prompt.size() <= end_r) {
        match_end = p_pos + eff_prompt.size();
    } else if (use_rag) {
        std::string q_tail = "\nQuestion: " + prompt;
        size_t q_pos = raw_norm.rfind(q_tail, end_r);
        if (q_pos != std::string::npos && q_pos + q_tail.size() <= end_r) {
            match_end = q_pos + q_tail.size();
        }
    }
    if (match_end != std::string::npos) {
        size_t s0 = match_end;
        if (chat_fmt) {
            const char* suffixes[] = {
                "\nAssistant:",
                "<|im_end|>\n<|im_start|>assistant\n",
                "</s>\n<|assistant|>\n"
            };
            for (const char* sfx : suffixes) {
                size_t slen = strlen(sfx);
                if (s0 + slen <= end_r && raw_norm.compare(s0, slen, sfx) == 0) {
                    s0 += slen;
                    if (sfx[0] == '\n' && s0 < end_r && raw_norm[s0] == ' ') s0++;
                    break;
                }
            }
        }
        reply = raw_norm.substr(s0, end_r - s0);
    } else {
        size_t as_pos = raw_norm.rfind("\nAssistant:", end_r);
        if (as_pos != std::string::npos && as_pos < end_r) {
            size_t s0 = as_pos + 11;
            if (s0 < end_r && raw_norm[s0] == ' ') s0++;
            reply = raw_norm.substr(s0, end_r - s0);
        } else {
            reply = raw_norm.substr(0, end_r);
        }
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
