#include "eval/eval_moe_internal.h"

static void moe_json_esc_fputs(FILE* f, const char* s, size_t len) {
    fputc('"', f);
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"')       fputs("\\\"", f);
        else if (c == '\\') fputs("\\\\", f);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c >= 32 && c < 127) fputc((int)c, f);
        else if (c >= 128)  fputc((int)c, f);
    }
    fputc('"', f);
}

void eval_moe_write_json(const char* out_json_path, const char* model_path,
                         const SilModel* m, const SilBpe* bpe,
                         const MoeInsCat* cats, int32_t n_cats,
                         const MoeInsStats* stats,
                         const double* ko_dloss_all, const double* ko_dloss_cat,
                         int do_knockout, double elapsed_s) {
    if (!out_json_path) return;
    int32_t L = m->cfg.n_layers;
    int32_t E = m->moe.n_experts;
    FILE* fo = fopen(out_json_path, "wb");
    if (!fo) {
        fprintf(stderr, "[INSPECT-MOE] Cannot write JSON report: %s\n", out_json_path);
        return;
    }
    double ideal_pct = 100.0 / (double)E;
    if (fo) {
        fputs("{\"available\":true,\"model\":", fo);
        moe_json_esc_fputs(fo, model_path, strlen(model_path));
        fprintf(fo, ",\"n_layers\":%d,\"n_experts\":%d,\"top_k\":%d,\"first_moe_layer\":%d,"
                    "\"ideal_load_pct\":%.3f,\"has_knockout\":%s,\"elapsed_s\":%.2f,\"categories\":[",
                L, E, m->moe.top_k, m->moe.first_moe_layer, ideal_pct,
                do_knockout ? "true" : "false", elapsed_s);
        for (int32_t c = 0; c < n_cats; c++) {
            double loss = cats[c].eval_toks ? (cats[c].nll_sum / (double)cats[c].eval_toks) : 0.0;
            double ppl = cats[c].eval_toks ? exp(loss) : 0.0;
            double bpb = (cats[c].eval_bytes > 0) ? (cats[c].nll_sum / ((double)cats[c].eval_bytes * 0.6931471805599453)) : 0.0;
            if (c) fputc(',', fo);
            fputs("{\"name\":", fo);
            moe_json_esc_fputs(fo, cats[c].name, strlen(cats[c].name));
            fprintf(fo, ",\"tokens\":%llu,\"loss\":%.4f,\"ppl\":%.2f,\"bpb\":%.4f}",
                    (unsigned long long)cats[c].eval_toks, loss, ppl, bpb);
        }
        fputs("],\"layers\":[", fo);
        int wrote_l = 0;
        for (int32_t l = 0; l < L; l++) {
            if (!m->layers[l].is_moe) continue;
            if (wrote_l++) fputc(',', fo);
            double ent = stats->route_toks[l] ? (stats->ent_sum[l] / (double)stats->route_toks[l]) : 0.0;
            double denom = (double)(stats->route_toks[l] > 0 ? stats->route_toks[l] : 1u) * (double)m->moe.top_k;
            fprintf(fo, "{\"layer\":%d,\"entropy\":%.4f,\"tokens\":%llu,\"experts\":[",
                    l, ent, (unsigned long long)stats->route_toks[l]);
            for (int32_t e = 0; e < E; e++) {
                uint64_t ef = 0;
                double eramp = 0.0;
                int32_t top_c = 0;
                double top_cr = -1.0;
                for (int32_t c = 0; c < n_cats; c++) {
                    ef += stats->freq[((size_t)l * E + e) * n_cats + c];
                    double r = stats->ramp_sum[((size_t)l * E + e) * n_cats + c];
                    eramp += r;
                    if (r > top_cr) { top_cr = r; top_c = c; }
                }
                double load_pct = 100.0 * (double)ef / denom;
                double avg_ramp = ef ? (eramp / (double)ef) : 0.0;
                double act_pct = stats->act_cnt[(size_t)l * E + e]
                    ? (100.0 * stats->act_sum[(size_t)l * E + e] / (double)stats->act_cnt[(size_t)l * E + e]) : 0.0;
                double ko = (do_knockout && ko_dloss_all) ? ko_dloss_all[(size_t)l * E + e] : 0.0;
                double top_share = (eramp > 1e-12) ? (top_cr / eramp) : 0.0;
                const char* role = "generalist";
                if (load_pct < ideal_pct * 0.25 || (do_knockout && ko < 0.002 && load_pct < ideal_pct * 1.1)) role = "weak";
                else if (do_knockout && ko > 0.08 && top_share < 0.25) role = "bottleneck";
                else if (top_share >= 0.18) role = "specialist";

                if (e) fputc(',', fo);
                fprintf(fo, "{\"e\":%d,\"pct\":%.2f,\"ramp\":%.4f,\"act_pct\":%.1f,\"ko_dloss\":%.5f,"
                            "\"role\":\"%s\",\"top_cat\":%d,\"top_share\":%.3f,\"by_cat_pct\":[",
                        e, load_pct, avg_ramp, act_pct, ko, role, top_c, top_share);
                for (int32_t c = 0; c < n_cats; c++) {
                    uint64_t cf = stats->freq[((size_t)l * E + e) * n_cats + c];
                    double c_tot = 0.0;
                    for (int32_t ee = 0; ee < E; ee++) c_tot += (double)stats->freq[((size_t)l * E + ee) * n_cats + c];
                    fprintf(fo, "%s%.2f", c ? "," : "", c_tot > 0.0 ? (100.0 * (double)cf / c_tot) : 0.0);
                }
                fputs("],\"by_cat_ramp\":[", fo);
                for (int32_t c = 0; c < n_cats; c++) {
                    uint64_t cf = stats->freq[((size_t)l * E + e) * n_cats + c];
                    double cr = stats->ramp_sum[((size_t)l * E + e) * n_cats + c];
                    fprintf(fo, "%s%.4f", c ? "," : "", cf ? (cr / (double)cf) : 0.0);
                }
                fputs("],\"by_cat_ko\":[", fo);
                for (int32_t c = 0; c < n_cats; c++) {
                    double ck = (do_knockout && ko_dloss_cat) ? ko_dloss_cat[((size_t)l * E + e) * n_cats + c] : 0.0;
                    fprintf(fo, "%s%.5f", c ? "," : "", ck);
                }
                fputs("],\"top_tokens\":[", fo);
                const MoeTopTok* tt = stats->top_toks + ((size_t)l * E + e) * MOE_INS_TOP_TOKS;
                int wt = 0;
                for (int k = 0; k < MOE_INS_TOP_TOKS; k++) {
                    if (tt[k].tok_id < 0) continue;
                    int32_t plen = 0;
                    const char* ps = bpe_decode_token(bpe, tt[k].tok_id, &plen);
                    if (!ps || plen <= 0) continue;
                    if (wt++) fputc(',', fo);
                    moe_json_esc_fputs(fo, ps, (size_t)plen);
                }
                fputs("]}", fo);
            }
            /* HOPE/PEEP top co-activated pairs (>50% overlap or top 3) */
            fputs("],\"redundant_pairs\":[", fo);
            int wp = 0;
            for (int32_t a = 0; a < E; a++) {
                uint64_t ca = stats->act_cnt[(size_t)l * E + a];
                for (int32_t b = a + 1; b < E; b++) {
                    uint64_t cb = stats->act_cnt[(size_t)l * E + b];
                    uint64_t mn = (ca < cb) ? ca : cb;
                    if (mn == 0) continue;
                    uint64_t co = stats->coact[(size_t)l * E * E + (size_t)a * E + b];
                    double ov = (double)co / (double)mn;
                    if (ov >= 0.60) {
                        double cos_m = co ? (stats->peep_cos_sum[(size_t)l * E * E + (size_t)a * E + b] / (double)co) : 0.0;
                        if (wp++) fputc(',', fo);
                        fprintf(fo, "{\"a\":%d,\"b\":%d,\"overlap\":%.3f,\"cos\":%.3f}", a, b, ov, cos_m);
                    }
                }
            }
            fputs("]}", fo);
        }
        fputs("],\"recommendations\":[", fo);
        fprintf(fo, "\"Use RAMP (w*||E||) and Knockout dLoss together to separate bias-pushed filler from true specialists.\"]}\n");
        fclose(fo);
    }
}
