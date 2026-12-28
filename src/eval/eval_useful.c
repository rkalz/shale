#include "eval/eval_internal.h"

/* ---------- Frozen Post-Hoc Anti-Overfit & General Usefulness Suite (--eval-useful) ---------- */

static const ClozeItem REALUSE_RC[16] = {
    { "Mara packed twelve copper coins into a cedar chest before boarding the dawn ferry to Oakhaven. Her brother stayed behind to mend the orchard gate.\nQuestion: What did Mara pack into the chest?\nAnswer:", " twelve copper coins.", " broken orchard timber." },
    { "The observatory dome stayed shut all Tuesday because freezing sleet coated the bronze gears on the roof. By noon on Wednesday, mechanics cleared the ice and resumed tracking comets.\nQuestion: Why was the dome closed on Tuesday?\nAnswer:", " Freezing sleet coated the gears.", " A solar eclipse damaged the mirrors." },
    { "Kenji planted three rows of winter radishes near the stone well where the soil stayed damp. The sunny southern strip was reserved for tall yellow sunflowers.\nQuestion: Where did Kenji plant the winter radishes?\nAnswer:", " near the stone well.", " along the dry rooftop ledge." },
    { "During the autumn census, the harbor clerk counted forty-six timber barges and nine steel tugboats moored along the eastern pier.\nQuestion: How many steel tugboats were counted?\nAnswer:", " nine steel tugboats.", " forty-six tugboats." },
    { "Although the violin case looked worn on the outside, its velvet lining remained dry and kept the instrument safe from the cellar humidity.\nQuestion: What protected the violin inside the case?\nAnswer:", " its dry velvet lining.", " a heavy iron padlock." },
    { "The baker lowered the oven temperature by twenty degrees after the first tray of oat loaves browned too quickly near the back wall.\nQuestion: Why did the baker lower the oven temperature?\nAnswer:", " because the first tray browned too quickly.", " because the flour sack was empty." },
    { "Three messengers rode from Riverford carrying sealed maps wrapped in oiled linen so the ink would not blur in the rain.\nQuestion: Why were the maps wrapped in oiled linen?\nAnswer:", " to stop the ink from blurring in the rain.", " to hide silver coins inside the saddlebags." },
    { "Nadia chose the shorter gravel trail through the pine grove instead of the paved road because heavy wagons blocked the bridge.\nQuestion: Why did Nadia avoid the paved road?\nAnswer:", " Heavy wagons blocked the bridge.", " Snow buried the gravel trail." },
    { "After the library clocktower chimed five, the archivist locked the upper reading room and carried two ledger books down to the vault.\nQuestion: When did the archivist lock the upper room?\nAnswer:", " after five o'clock.", " just before sunrise." },
    { "The pottery kiln takes six hours to cool completely, so the apprentice always waits until morning before unloading the glazed bowls.\nQuestion: Why does the apprentice wait until morning?\nAnswer:", " The kiln needs six hours to cool.", " The bowls must be painted again." },
    { "Every Friday the coastal train delivers fresh salt and lamp oil to the lighthouse keeper, while mail arrives separately on Tuesday mornings.\nQuestion: Which day does mail arrive at the lighthouse?\nAnswer:", " Tuesday mornings.", " Every Friday afternoon." },
    { "Because the mountain stream runs faster after April thaws, villagers only lower their wooden fish traps during late summer.\nQuestion: When do villagers set their fish traps?\nAnswer:", " during late summer.", " right after April thaws." },
    { "Owen lent his brass compass to Priya for her surveying class, keeping only a folded pocket chart for the afternoon walk.\nQuestion: Who borrowed the brass compass?\nAnswer:", " Priya borrowed it for class.", " Riverford sailors kept it onboard." },
    { "The botanist labeled each glass jar with the altitude and soil moisture rather than the collector's name so comparisons stayed unbiased.\nQuestion: What information was written on each jar label?\nAnswer:", " altitude and soil moisture.", " the collector's full address." },
    { "Since the main well tasted faintly of iron, the inns along Market Street brewed their morning tea using rainwater from slate cisterns.\nQuestion: What water did the inns use for tea?\nAnswer:", " rainwater from slate cisterns.", " boiled brine from the harbor." },
    { "Two stone arches collapsed in the old aqueduct, cutting off flow to the lower gardens until masons rebuilt the piers in October.\nQuestion: When were the aqueduct piers rebuilt?\nAnswer:", " in October.", " early in January." }
};

static const ClozeItem REALUSE_HELP[16] = {
    { "User: Give me two practical ways to store fresh herbs longer in a kitchen.\nAssistant:", " Wrap them loosely in a damp towel or stand the stems upright in a glass of water.", " Purchase larger granite countertops and repaint the dining room ceiling blue." },
    { "User: Explain in one sentence why wearing seatbelts reduces injury.\nAssistant:", " Seatbelts spread crash forces across strong bones and keep passengers inside the vehicle.", " Bicycles were first built with wooden frames before rubber tires existed." },
    { "User: How do I check whether an oven is hotter than the dial shows?\nAssistant:", " Place an oven thermometer on the center rack and compare its reading after preheating.", " Measure the kitchen window frames and write down the outside humidity." },
    { "User: What should I check first if a laptop feels unusually slow?\nAssistant:", " Open the task monitor to see which programs are using the most memory or processor time.", " Unplug the desk lamp in the hallway and count the ceiling tiles." },
    { "User: Why is drinking water helpful when someone has a dry cough from dry indoor air?\nAssistant:", " Sipping warm or cool water keeps the throat moist and helps clear mild irritation.", " Reading a thick history encyclopedia cures dry wooden floors automatically." },
    { "User: Give a quick tip for proofreading an important message before sending it.\nAssistant:", " Read it aloud slowly once to catch missing words, unclear sentences, and wrong names.", " Delete all punctuation marks and turn off your screen for two hours." },
    { "User: What makes a summary good compared to copying an entire article?\nAssistant:", " A good summary states only the main point and key supporting facts in clear, brief words.", " Copying every paragraph backwards doubles the word count without adding meaning." },
    { "User: How can I organize receipts for monthly household budgeting?\nAssistant:", " Sort them weekly into folders for groceries, utilities, and transport, then total each category.", " Mix all paper scraps into a dark attic box and burn the calendar." },
    { "User: Why should you let a cast iron skillet cool partly before rinsing it with cold water?\nAssistant:", " Rapid temperature shock can warp or crack hot metal, so letting it cool protects the pan.", " Boiling milk inside plastic bowls turns copper wires into silver coins." },
    { "User: State one difference between weather and climate in plain language.\nAssistant:", " Weather describes short-term daily conditions, while climate is the long-term average pattern over decades.", " Clocks measure weight in kilograms whereas compasses count calendar days." },
    { "User: What is a polite way to decline an invitation when you already have plans?\nAssistant:", " Thank the host for thinking of you, state clearly that you are booked, and offer another time.", " Shout through the doorway and refuse to answer any letters for six months." },
    { "User: Why do cyclists check tire pressure before a long ride?\nAssistant:", " Proper pressure lowers rolling effort, prevents pinch flats, and improves cornering grip.", " Wearing wool mittens in July makes mountain rivers flow uphill faster." },
    { "User: How do you test whether baking powder is still active?\nAssistant:", " Stir a half spoonful into warm water; if it fizzes briskly right away, it is still fresh.", " Weigh the glass jar in total darkness while humming a slow tune." },
    { "User: Give one reason to back up important files on an external drive.\nAssistant:", " If a computer crashes or loses power, an external copy lets you recover your work safely.", " Turning down the screen brightness erases every photograph inside the camera." },
    { "User: How can a reader tell whether a claim in an article is backed by evidence?\nAssistant:", " Look for cited measurements, named primary sources, and clear explanations rather than vague assertions.", " Choose whichever headline uses the largest bold ink and the fewest numbers." },
    { "User: Suggest a clear three-step plan for learning an unfamiliar topic.\nAssistant:", " Start with a concise overview, practice small examples actively, then test yourself without notes.", " Memorize random dictionary pages upside down while ignoring every exercise." }
};

static const char* USEFUL_BASE_PROMPTS[12] = {
    "In 1928, scientists discovered an unexpected property of mold cultures that ",
    "The difference between liquid water and frozen ice is mainly that ",
    "Early sailors crossed open oceans by watching the stars and measuring ",
    "Once the autumn rains began in the mountain valley, the villagers decided to ",
    "To build a sturdy wooden bridge across a narrow stream, carpenters first ",
    "A healthy forest ecosystem depends on deep soil, clean water, and ",
    "Sunlight reaches the Earth after traveling through empty space for ",
    "Why does bread rise when baked in a hot oven? Because yeast produces ",
    "During the nineteenth century, railways changed small farming towns by ",
    "Question: What happens when warm moist air rises high into the cold atmosphere?\nAnswer:",
    "Clean drinking water became reliable in growing cities once engineers learned to ",
    "Question: Why are honeybees important to fruit orchards?\nAnswer:"
};

static const char* USEFUL_CHAT_PROMPTS[6] = {
    "User: Why is the sky blue during a clear afternoon?\nAssistant:",
    "User: Give three short tips for saving electricity at home.\nAssistant:",
    "User: What is the difference between a planet and a star?\nAssistant:",
    "User: Write two sentences describing an autumn morning in a quiet town.\nAssistant:",
    "User: How do roots help a tree survive strong winds?\nAssistant:",
    "User: Explain in simple words how a magnifying glass starts a shadow or focuses light.\nAssistant:"
};

static int eval_split_bpb_ece(SilGpuState* gpu, void* dg_ptr, SilCpuState* cpu, const SilBpe* bpe, const char* path,
                              int max_ctx, float* logits, int32_t V,
                              double* out_bpb, double* out_ppl, double* out_ece) {
    *out_bpb = 0.0; *out_ppl = 0.0; *out_ece = 0.0;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    long seek_off = (fsz > 16L * 1024L * 1024L) ? (15L * 1024L * 1024L) : (fsz / 2L);
    fseek(f, seek_off, SEEK_SET);
    size_t chunk_bytes = 64u * 1024u;
    char* buf = (char*)malloc(chunk_bytes + 1);
    size_t nr = fread(buf, 1, chunk_bytes, f);
    buf[nr] = '\0';
    fclose(f);

    int32_t* enc = (int32_t*)malloc((nr + 16) * sizeof(int32_t));
    int32_t n_enc = bpe_encode(bpe, buf, nr, enc, (int32_t)(nr + 16));
    free(buf);

    int win_len = (max_ctx >= 256) ? 256 : 128;
    int max_eval = 2048;
    if (n_enc < max_eval) max_eval = n_enc;
    if (max_eval < win_len && max_eval >= 16) win_len = max_eval;

    double sum_nll = 0.0;
    size_t val_bytes = 0;
    int val_toks = 0;
    double bin_conf[10] = {0}, bin_acc[10] = {0};
    int bin_cnt[10] = {0};

    for (int start = 0; start + win_len <= max_eval; start += win_len) {
        if (gpu) {
            gpu_state_reset_kv(gpu);
            for (int off = 0; off < win_len - 1; off += 8) {
                int K = (win_len - 1) - off;
                if (K > 8) K = 8;
                gpu_forward_batch(gpu, enc + start + off, K, off, logits);
                for (int j = 0; j < K; j++) {
                    int t1 = 0; float pmax = 0.0f;
                    int32_t tgt = enc[start + off + j + 1];
                    float lp = eval_compute_logprob_and_conf(logits + (size_t)j * V, V, tgt, &t1, &pmax);
                    int32_t tlen = 0;
                    bpe_decode_token(bpe, tgt, &tlen);
                    if (tlen > 0) val_bytes += (size_t)tlen;
                    sum_nll -= (double)lp;
                    int bi = (int)(pmax * 10.0f);
                    if (bi < 0) bi = 0;
                    if (bi > 9) bi = 9;
                    bin_conf[bi] += (double)pmax;
                    bin_acc[bi]  += (double)t1;
                    bin_cnt[bi]++;
                    val_toks++;
                }
            }
        } else if (dg_ptr) {
#if SIL_HAVE_D3D12
            SilD3d12State* dg = (SilD3d12State*)dg_ptr;
            d3d12_state_reset_kv(dg);
            for (int off = 0; off < win_len - 1; off += 8) {
                int K = (win_len - 1) - off;
                if (K > 8) K = 8;
                d3d12_forward_batch_tokens(dg, enc + start + off, K, off, logits);
                for (int j = 0; j < K; j++) {
                    int t1 = 0; float pmax = 0.0f;
                    int32_t tgt = enc[start + off + j + 1];
                    float lp = eval_compute_logprob_and_conf(logits + (size_t)j * V, V, tgt, &t1, &pmax);
                    int32_t tlen = 0;
                    bpe_decode_token(bpe, tgt, &tlen);
                    if (tlen > 0) val_bytes += (size_t)tlen;
                    sum_nll -= (double)lp;
                    int bi = (int)(pmax * 10.0f);
                    if (bi < 0) bi = 0;
                    if (bi > 9) bi = 9;
                    bin_conf[bi] += (double)pmax;
                    bin_acc[bi]  += (double)t1;
                    bin_cnt[bi]++;
                    val_toks++;
                }
            }
#else
            (void)dg_ptr;
#endif
        } else {
            cpu_state_reset_kv(cpu);
            for (int t = 0; t < win_len - 1; t++) {
                cpu_forward_token(cpu, enc[start + t], t, logits);
                int t1 = 0; float pmax = 0.0f;
                int32_t tgt = enc[start + t + 1];
                float lp = eval_compute_logprob_and_conf(logits, V, tgt, &t1, &pmax);
                int32_t tlen = 0;
                bpe_decode_token(bpe, tgt, &tlen);
                if (tlen > 0) val_bytes += (size_t)tlen;
                sum_nll -= (double)lp;
                int bi = (int)(pmax * 10.0f);
                if (bi < 0) bi = 0;
                if (bi > 9) bi = 9;
                bin_conf[bi] += (double)pmax;
                bin_acc[bi]  += (double)t1;
                bin_cnt[bi]++;
                val_toks++;
            }
        }
    }
    free(enc);
    if (val_toks > 0) {
        double vl = sum_nll / (double)val_toks;
        *out_ppl = exp(vl);
        if (val_bytes > 0) *out_bpb = sum_nll / ((double)val_bytes * log(2.0));
        double ece = 0.0;
        for (int b = 0; b < 10; b++) {
            if (bin_cnt[b] > 0) {
                double acc  = bin_acc[b] / (double)bin_cnt[b];
                double conf = bin_conf[b] / (double)bin_cnt[b];
                ece += ((double)bin_cnt[b] / (double)val_toks) * fabs(acc - conf);
            }
        }
        *out_ece = ece;
    }
    return 0;
}

static double score_completion_bpb(SilGpuState* gpu, void* dg_ptr, SilCpuState* cpu, const SilBpe* bpe,
                                   const char* ctx, const char* ans,
                                   float* logits, int32_t V, int max_seq) {
    char full[1408];
    snprintf(full, sizeof(full), "%s%s", ctx, ans);
    int32_t ctx_t[464], full_t[496];
    int32_t n_ctx  = bpe_encode(bpe, ctx,  strlen(ctx),  ctx_t,  460);
    int32_t n_full = bpe_encode(bpe, full, strlen(full), full_t, 492);
    int32_t pref = 0;
    while (pref < n_ctx && pref < n_full && ctx_t[pref] == full_t[pref]) pref++;
    if (n_full <= pref) return 1e9;
    int32_t lim = max_seq - 1;
    if (lim > 492) lim = 492;
    if (n_full > lim) n_full = lim;
    if (n_full <= pref) return 1e9;

    int32_t seq[500];
    seq[0] = eval_bos_id(bpe);
    for (int32_t i = 0; i < n_full; i++) seq[1 + i] = full_t[i];

    if (gpu) {
        gpu_state_reset_kv(gpu);
    } else if (dg_ptr) {
#if SIL_HAVE_D3D12
        d3d12_state_reset_kv((SilD3d12State*)dg_ptr);
#endif
    } else {
        cpu_state_reset_kv(cpu);
    }
    double sum_nll = 0.0;
    for (int32_t t = 0; t < n_full; t++) {
        if (gpu) {
            gpu_forward_token(gpu, seq[t], t, logits);
        } else if (dg_ptr) {
#if SIL_HAVE_D3D12
            d3d12_forward_token((SilD3d12State*)dg_ptr, seq[t], t, logits);
#endif
        } else {
            cpu_forward_token(cpu, seq[t], t, logits);
        }
        if (t >= pref) {
            sum_nll -= (double)eval_compute_logprob_and_ranks(logits, V, seq[t + 1], NULL, NULL);
        }
    }
    size_t ans_bytes = strlen(ans);
    if (ans_bytes < 1) ans_bytes = 1;
    return sum_nll / ((double)ans_bytes * log(2.0));
}

static int useful_is_stop_tok(const SilBpe* bpe, int32_t tok) {
    if (bpe->mode == BPE_MODE_SHALE && tok == BPE_EOS_ID) return 1;
    if (bpe->eos_id >= 0 && tok == bpe->eos_id) return 1;
    if (bpe->eot_id >= 0 && tok == bpe->eot_id) return 1;
    return 0;
}

static uint64_t pack_ngram4(int32_t a, int32_t b, int32_t c, int32_t d) {
    return ((uint64_t)(a & 0xFFFF) << 48) | ((uint64_t)(b & 0xFFFF) << 32) |
           ((uint64_t)(c & 0xFFFF) << 16) |  (uint64_t)(d & 0xFFFF);
}

static int count_unique_u64(const uint64_t* arr, int n) {
    int uniq = 0;
    for (int i = 0; i < n; i++) {
        int dup = 0;
        for (int j = 0; j < i; j++) {
            if (arr[j] == arr[i]) { dup = 1; break; }
        }
        if (!dup) uniq++;
    }
    return uniq;
}

static void extract_chat_question(const char* src, char* dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return;
    dst[0] = '\0';
    if (!src) return;
    const char* s = src;
    if (strncmp(s, "User: ", 6) == 0) s += 6;
    const char* end = strstr(s, "\nAssistant:");
    size_t len = end ? (size_t)(end - s) : strlen(s);
    if (len >= dst_cap) len = dst_cap - 1u;
    memcpy(dst, s, len);
    dst[len] = '\0';
}

int eval_run_useful_ex(const char* model_path, const char* bpe_path,
                       const char* in_valid_path, const char* ood_valid_path, int chat_fmt,
                       const char* rag_path) {
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[USEFUL] Failed to load model or BPE!\n");
        if (m) sil_model_free(m);
        if (bpe) bpe_free(bpe);
        return 1;
    }
    SilRagIndex* rag = rag_path ? sil_rag_load(rag_path) : NULL;
    if (rag_path && !rag) {
        fprintf(stderr, "[USEFUL] Failed to load RAG corpus %s\n", rag_path);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    SilGpuState* gpu = gpu_state_create(m, SIL_BACKEND_GT740M, "kernels");
    void* dg_ptr = NULL;
    SilCpuState* cpu = NULL;
    if (gpu) {
        gpu_warmup(gpu);
    } else {
#if SIL_HAVE_D3D12
        dg_ptr = (void*)d3d12_state_create_kv(m, SIL_KV_FP16, "kernels");
#endif
        if (!dg_ptr) {
            cpu = cpu_state_create_ex(m, 4, 0);
            if (!cpu) { if (rag) sil_rag_free(rag); bpe_free(bpe); sil_model_free(m); return 1; }
        }
    }

    int32_t V = m->cfg.vocab_size;
    int max_seq = m->cfg.max_seq_len;
    float* logits = (float*)malloc((size_t)8 * V * sizeof(float));

    double in_bpb = 0.0, in_ppl = 0.0, in_ece = 0.0;
    double ood_bpb = 0.0, ood_ppl = 0.0, ood_ece = 0.0;
    eval_split_bpb_ece(gpu, dg_ptr, cpu, bpe, in_valid_path,  max_seq, logits, V, &in_bpb,  &in_ppl,  &in_ece);
    eval_split_bpb_ece(gpu, dg_ptr, cpu, bpe, ood_valid_path, max_seq, logits, V, &ood_bpb, &ood_ppl, &ood_ece);

    int rc_ok = 0, help_ok = 0;
    for (int i = 0; i < 16; i++) {
        double bg = score_completion_bpb(gpu, dg_ptr, cpu, bpe, REALUSE_RC[i].ctx, REALUSE_RC[i].good, logits, V, max_seq);
        double bb = score_completion_bpb(gpu, dg_ptr, cpu, bpe, REALUSE_RC[i].ctx, REALUSE_RC[i].bad,  logits, V, max_seq);
        if (bg < bb) rc_ok++;
    }
    for (int i = 0; i < 16; i++) {
        const char* use_ctx = REALUSE_HELP[i].ctx;
        char rag_ctx[1024];
        if (rag) {
            char qbuf[384], rdoc[384];
            extract_chat_question(REALUSE_HELP[i].ctx, qbuf, sizeof(qbuf));
            if (sil_rag_query(rag, qbuf, 1, rdoc, sizeof(rdoc)) > 0) {
                snprintf(rag_ctx, sizeof(rag_ctx), "User: Context: %s\nQuestion: %s\nAssistant: ", rdoc, qbuf);
                use_ctx = rag_ctx;
            }
        }
        double bg = score_completion_bpb(gpu, dg_ptr, cpu, bpe, use_ctx, REALUSE_HELP[i].good, logits, V, max_seq);
        double bb = score_completion_bpb(gpu, dg_ptr, cpu, bpe, use_ctx, REALUSE_HELP[i].bad,  logits, V, max_seq);
        if (bg < bb) help_ok++;
    }
    int real_ok = rc_ok + help_ok;

    /* 12 unseen open-ended prompts x 64 greedy tokens -> Distinct-2/3, Rep-4, Wiki Noise */
    uint64_t* all_bg = (uint64_t*)malloc(12u * 64u * sizeof(uint64_t));
    uint64_t* all_tg = (uint64_t*)malloc(12u * 64u * sizeof(uint64_t));
    int n_bg = 0, n_tg = 0, total_fg = 0, rep_fg = 0, noise_cnt = 0;
    char samples[4][192];
    for (int s = 0; s < 4; s++) samples[s][0] = '\0';

    for (int pi = 0; pi < 12; pi++) {
        const char* pstr = (chat_fmt && pi >= 6) ? USEFUL_CHAT_PROMPTS[pi - 6] : USEFUL_BASE_PROMPTS[pi];
        char rag_prompt[1024];
        if (rag && chat_fmt && pi >= 6) {
            char qbuf[384], rdoc[384];
            extract_chat_question(pstr, qbuf, sizeof(qbuf));
            if (sil_rag_query(rag, qbuf, 1, rdoc, sizeof(rdoc)) > 0) {
                snprintf(rag_prompt, sizeof(rag_prompt), "User: Context: %s\nQuestion: %s\nAssistant: ", rdoc, qbuf);
                pstr = rag_prompt;
            }
        }
        int32_t ptoks[448];
        int32_t n_pt = bpe_encode(bpe, pstr, strlen(pstr), ptoks, 440);
        if (gpu) {
            gpu_state_reset_kv(gpu);
        } else if (dg_ptr) {
#if SIL_HAVE_D3D12
            d3d12_state_reset_kv((SilD3d12State*)dg_ptr);
#endif
        } else {
            cpu_state_reset_kv(cpu);
        }
        int32_t tok = eval_bos_id(bpe);
        int pos = 0;
        for (int i = 0; i < n_pt && pos + 1 < max_seq; i++) {
            if (gpu) {
                gpu_forward_token(gpu, tok, pos, logits);
            } else if (dg_ptr) {
#if SIL_HAVE_D3D12
                d3d12_forward_token((SilD3d12State*)dg_ptr, tok, pos, logits);
#endif
            } else {
                cpu_forward_token(cpu, tok, pos, logits);
            }
            tok = ptoks[i];
            pos++;
        }

        int32_t gen_t[64];
        int n_gen = 0;
        char txt[1024];
        size_t txt_len = 0;
        txt[0] = '\0';

        for (int g = 0; g < 64 && pos + 1 < max_seq; g++) {
            int32_t best = 0;
            if (gpu) {
                gpu_forward_token(gpu, tok, pos, logits);
                float best_v = logits[0];
                for (int32_t v = 1; v < V; v++) {
                    if (logits[v] > best_v) { best_v = logits[v]; best = v; }
                }
            } else if (dg_ptr) {
#if SIL_HAVE_D3D12
                best = d3d12_forward_token((SilD3d12State*)dg_ptr, tok, pos, NULL);
#endif
            } else {
                cpu_forward_token(cpu, tok, pos, logits);
                float best_v = logits[0];
                for (int32_t v = 1; v < V; v++) {
                    if (logits[v] > best_v) { best_v = logits[v]; best = v; }
                }
            }
            pos++;
            if (useful_is_stop_tok(bpe, best)) break;
            gen_t[n_gen++] = best;
            int32_t piece_len = 0;
            const char* piece = bpe_decode_token(bpe, best, &piece_len);
            if (piece && piece_len > 0 && txt_len + (size_t)piece_len + 1u < sizeof(txt)) {
                memcpy(txt + txt_len, piece, (size_t)piece_len);
                txt_len += (size_t)piece_len;
                txt[txt_len] = '\0';
            }
            if (chat_fmt && strstr(txt, "\nUser:") != NULL) break;
            tok = best;
        }

        for (int g = 0; g + 1 < n_gen; g++) all_bg[n_bg++] = pack_ngram4(0, 0, gen_t[g], gen_t[g + 1]);
        for (int g = 0; g + 2 < n_gen; g++) all_tg[n_tg++] = pack_ngram4(0, gen_t[g], gen_t[g + 1], gen_t[g + 2]);
        if (n_gen >= 4) {
            uint64_t fg[64];
            int k = n_gen - 3;
            for (int g = 0; g < k; g++) fg[g] = pack_ngram4(gen_t[g], gen_t[g + 1], gen_t[g + 2], gen_t[g + 3]);
            int u = count_unique_u64(fg, k);
            total_fg += k;
            rep_fg += (k - u);
        }
        if (strstr(txt, "= =") || strstr(txt, "commune in") || strstr(txt, "municipality in")) {
            noise_cnt++;
        }
        if (pi % 3 == 0) {
            int slot = pi / 3;
            size_t j = 0;
            for (size_t i = 0; i < txt_len && j < 159u; i++) {
                char c = txt[i];
                samples[slot][j++] = (c == '\n' || c == '\r') ? ' ' : c;
            }
            samples[slot][j] = '\0';
        }
    }

    int u2 = count_unique_u64(all_bg, n_bg);
    int u3 = count_unique_u64(all_tg, n_tg);
    double d2_pct = (n_bg > 0) ? (100.0 * (double)u2 / (double)n_bg) : 0.0;
    double d3_pct = (n_tg > 0) ? (100.0 * (double)u3 / (double)n_tg) : 0.0;
    double r4_pct = (total_fg > 0) ? (100.0 * (double)rep_fg / (double)total_fg) : 0.0;

    printf("[%s] %-30s | InBPB=%.3f OodBPB=%.3f Gap=%+.3f ECE=%.4f | RC=%2d/16 Help=%2d/16 RealUse=%2d/32 (%4.1f%%) | D2=%4.1f%% D3=%4.1f%% Rep4=%4.1f%% Noise=%d/12\n",
           rag ? "USEFUL+RAG" : "USEFUL",
           model_path, in_bpb, ood_bpb, ood_bpb - in_bpb, in_ece,
           rc_ok, help_ok, real_ok, 100.0 * (double)real_ok / 32.0,
           d2_pct, d3_pct, r4_pct, noise_cnt);
    for (int s = 0; s < 4; s++) {
        printf("  [SAMPLE p%d] %s\n", s * 3, samples[s]);
    }
    fflush(stdout);

    free(all_bg); free(all_tg); free(logits);
    if (rag) sil_rag_free(rag);
    if (gpu) gpu_state_free(gpu);
#if SIL_HAVE_D3D12
    if (dg_ptr) d3d12_state_free((SilD3d12State*)dg_ptr);
#endif
    if (cpu) cpu_state_free(cpu);
    bpe_free(bpe);
    sil_model_free(m);
    return 0;
}

int eval_run_useful(const char* model_path, const char* bpe_path,
                    const char* in_valid_path, const char* ood_valid_path, int chat_fmt) {
    return eval_run_useful_ex(model_path, bpe_path, in_valid_path, ood_valid_path, chat_fmt, NULL);
}

/* ---- Portable ISO C99 TSV helpers for --score-mc and --gen-batch ---- */
