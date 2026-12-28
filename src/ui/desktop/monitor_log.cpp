#include "monitor_internal.hpp"

std::string utf16_to_utf8(const std::wstring& ws) {
    if (ws.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), (int)ws.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), (int)ws.size(), &out[0], n, nullptr, nullptr);
    return out;
}

std::wstring utf8_to_utf16(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &out[0], n);
    return out;
}

std::string json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 32 && c < 127) out.push_back((char)c);
        else if (c >= 128) out.push_back((char)c);
    }
    return out;
}


std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t nl = text.find('\n', start);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(start, nl - start);
        while (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) lines.push_back(std::move(line));
        start = nl + 1;
    }
    return lines;
}

std::string read_text_shared(const std::string& path) {
    std::wstring wp = utf8_to_utf16(path);
    HANDLE h = CreateFileW(wp.c_str(), GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};
    LARGE_INTEGER li = {};
    if (!GetFileSizeEx(h, &li) || li.QuadPart <= 0) { CloseHandle(h); return {}; }
    const uint64_t max_read = 8ULL * 1024ULL * 1024ULL;
    uint64_t fsz = (uint64_t)li.QuadPart;
    uint64_t offset = 0;
    if (fsz > max_read) {
        offset = (fsz - max_read) & ~1ULL;
        LARGE_INTEGER so = {}; so.QuadPart = (LONGLONG)offset;
        SetFilePointerEx(h, so, nullptr, FILE_BEGIN);
    }
    size_t to_read = (size_t)(fsz - offset);
    std::vector<uint8_t> raw(to_read);
    DWORD nr = 0;
    if (!ReadFile(h, raw.data(), (DWORD)to_read, &nr, nullptr) || nr == 0) {
        CloseHandle(h);
        return {};
    }
    CloseHandle(h);
    raw.resize(nr);

    /* Transparently handle UTF-16 LE written by Windows PowerShell 5.1 Tee-Object */
    bool is_utf16le = false;
    size_t start_off = 0;
    if (raw.size() >= 2 && raw[0] == 0xFF && raw[1] == 0xFE) {
        is_utf16le = true;
        start_off = 2;
    } else if (raw.size() >= 8) {
        size_t nul_odd = 0;
        size_t check = std::min<size_t>(raw.size(), 128);
        for (size_t i = 1; i < check; i += 2) {
            if (raw[i] == 0) nul_odd++;
        }
        if (nul_odd > check / 4) is_utf16le = true;
    }
    if (is_utf16le) {
        size_t nchars = (raw.size() - start_off) / 2;
        std::wstring ws(nchars, L'\0');
        memcpy(&ws[0], raw.data() + start_off, nchars * 2);
        return utf16_to_utf8(ws);
    }
    return std::string((const char*)raw.data(), raw.size());
}

TrainerState parse_training_log(const std::string& path) {
    TrainerState st;
    {
        size_t sl = path.find_last_of("\\/");
        std::string base = (sl == std::string::npos) ? path : path.substr(sl + 1);
        size_t dot = base.rfind(".log");
        if (dot != std::string::npos && dot + 4 == base.size()) base.resize(dot);
        st.run_name = base;
    }
    std::string text = read_text_shared(path);
    if (text.empty()) return st;
    st.log_exists = true;

    auto lines = split_lines(text);
    const size_t max_tail = 160;
    if (lines.size() > max_tail) {
        st.log_tail.assign(lines.end() - (ptrdiff_t)max_tail, lines.end());
    } else {
        st.log_tail = lines;
    }

    std::vector<LossPt> all_pts;
    for (const auto& ln : lines) {
        if (ln.find("[VK-TRAIN] ") != std::string::npos && ln.find("opt=") != std::string::npos) {
            st.banner = ln;
            size_t op = ln.find("opt=");
            if (op != std::string::npos) {
                size_t end = ln.find(" |", op);
                st.opt_name = ln.substr(op + 4, (end == std::string::npos) ? std::string::npos : (end - op - 4));
            }
            size_t fp = ln.find("flags=");
            if (fp != std::string::npos) st.arch_flags = ln.substr(fp + 6);
            all_pts.clear();
            st.eval_hist.clear();
            st.finished = false;
            st.best_train_loss = 0.0;
            st.best_val_loss = 0.0;
            st.val_loss = 0.0;
            st.val_ppl = 0.0;
            st.mtp_loss = 0.0;
            st.moe_info.clear();
            st.moe_load.clear();
            continue;
        }
        if (ln.find("[VK-TRAIN] MoE:") != std::string::npos) {
            st.moe_info = ln.substr(ln.find("[VK-TRAIN] ") + 11);
            continue;
        }
        if (ln.find("[DATA] Loaded ") != std::string::npos || ln.find("[DATA] Mapped ") != std::string::npos) {
            st.data_info = ln;
            unsigned long long ntok = 0;
            size_t lp = ln.find("[DATA] Loaded ");
            if (lp != std::string::npos && sscanf(ln.c_str() + lp, "[DATA] Loaded %llu", &ntok) == 1) {
                st.cached_tokens = ntok;
            } else {
                size_t mp = ln.find("[DATA] Mapped ");
                if (mp != std::string::npos && sscanf(ln.c_str() + mp, "[DATA] Mapped %llu", &ntok) == 1) {
                    st.cached_tokens = ntok;
                }
            }
            continue;
        }
        if (ln.find("[EVAL] Loaded ") != std::string::npos) {
            st.eval_info = ln;
            continue;
        }
        size_t pos = ln.find("[VK-TRAIN] step");
        if (pos != std::string::npos) {
            auto trim_seg = [](std::string s) {
                size_t a = s.find_first_not_of(" \t");
                if (a == std::string::npos) return std::string();
                size_t b = s.find_last_not_of(" \t");
                return s.substr(a, b - a + 1);
            };
            std::string body = ln.substr(pos);
            int s = 0, tot = 0;
            double loss = 0.0, mtp = 0.0, lr = 0.0, tps = 0.0, qa = 0.0;
            std::string mload;
            bool got_loss = false, got_tps = false, got_lr = false, got_qa = false, got_mtp = false;

            size_t seg_start = 0;
            size_t seg_idx = 0;
            while (seg_start <= body.size()) {
                size_t bar = body.find('|', seg_start);
                std::string seg = trim_seg(body.substr(seg_start, (bar == std::string::npos) ? std::string::npos : (bar - seg_start)));
                if (seg_idx == 0) {
                    sscanf(seg.c_str(), "[VK-TRAIN] step %d/%d", &s, &tot);
                } else if (seg.compare(0, 5, "loss=") == 0) {
                    if (sscanf(seg.c_str() + 5, "%lf", &loss) == 1) got_loss = true;
                } else if (seg.compare(0, 4, "mtp=") == 0) {
                    if (sscanf(seg.c_str() + 4, "%lf", &mtp) == 1) got_mtp = true;
                } else if (seg.compare(0, 9, "moe_load=") == 0) {
                    mload = seg.substr(9);
                } else if (seg.compare(0, 3, "lr=") == 0) {
                    if (sscanf(seg.c_str() + 3, "%lf", &lr) == 1) got_lr = true;
                } else if (seg.find("tok/s") != std::string::npos) {
                    if (sscanf(seg.c_str(), "%lf tok/s", &tps) == 1) got_tps = true;
                } else if (seg.compare(0, 6, "qat_a=") == 0) {
                    if (sscanf(seg.c_str() + 6, "%lf", &qa) == 1) got_qa = true;
                }
                if (bar == std::string::npos) break;
                seg_start = bar + 1;
                seg_idx++;
            }
            if (s > 0 && tot > 0 && got_loss && got_tps) {
                st.step = s;
                st.total_steps = tot;
                st.train_loss = loss;
                if (st.best_train_loss == 0.0 || loss < st.best_train_loss) st.best_train_loss = loss;
                if (got_mtp) st.mtp_loss = mtp;
                if (!mload.empty()) st.moe_load = mload;
                if (got_lr) st.lr = lr;
                st.tok_s = tps;
                if (got_qa) st.qat_a = qa;
                all_pts.push_back({ s, loss, st.lr, tps, st.qat_a, got_mtp ? mtp : 0.0 });
            }
            continue;
        }
        pos = ln.find("[EVAL]");
        if (pos != std::string::npos && ln.find("val_loss=") != std::string::npos) {
            int s = 0, tot = 0, nb = 0;
            double vl = 0.0, vp = 0.0;
            int got = sscanf(ln.c_str() + pos,
                             "[EVAL]     step %d/%d | val_loss=%lf | val_ppl=%lf (%d batches)",
                             &s, &tot, &vl, &vp, &nb);
            if (got >= 4) {
                st.val_loss = vl;
                st.val_ppl = vp;
                if (st.best_val_loss == 0.0 || vl < st.best_val_loss) st.best_val_loss = vl;
                st.eval_hist.push_back({ s, vl, vp, nb });
            }
            continue;
        }
        if (ln.find("[CKPT]") != std::string::npos) {
            st.last_ckpt = ln;
            continue;
        }
        if (ln.find("[EXPORT]") != std::string::npos) {
            st.last_export = ln;
            st.finished = true;
            continue;
        }
    }

    if (all_pts.size() <= 300) {
        st.loss_hist = std::move(all_pts);
    } else {
        size_t n = all_pts.size();
        for (size_t i = 0; i < 299; i++) {
            st.loss_hist.push_back(all_pts[(i * (n - 1)) / 299]);
        }
        st.loss_hist.push_back(all_pts.back());
    }

    if (st.total_steps > 0 && st.tok_s > 1.0 && g_cfg.tok_per_step > 0) {
        double done_toks = (double)st.step * (double)g_cfg.tok_per_step;
        double rem_toks = (double)(st.total_steps > st.step ? (st.total_steps - st.step) : 0) * (double)g_cfg.tok_per_step;
        st.elapsed_sec = done_toks / st.tok_s;
        st.eta_sec = rem_toks / st.tok_s;
    }
    return st;
}
