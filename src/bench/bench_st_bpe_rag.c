#include "bench/bench_internal.h"

void st_test_bpe_rag(int* failures_out) {
    int failures = *failures_out;
    /* 4. BPE train + save/load + encode/decode round-trip */
    const char* tmp_corp = "shale_selftest_corpus.txt";
    const char* tmp_bpe  = "shale_selftest_tmp.silbpe";
    FILE* cf = fopen(tmp_corp, "wb");
    if (!cf) {
        printf("  [FAIL] Cannot create temp BPE corpus\n");
        failures++;
    } else {
        const char* sample_lines =
            "Once upon a time, a little brown dog ran across the green meadow.\n"
            "The quick brown fox jumps over the lazy dog near the quiet river.\n"
            "Shale runs fast on constrained silicon with zero external dependencies.\n";
        for (int r = 0; r < 24; r++) fwrite(sample_lines, 1, strlen(sample_lines), cf);
        fclose(cf);

        SilBpe* bpe = bpe_train(tmp_corp, 300, 8192);
        remove(tmp_corp);
        if (!bpe || bpe_save(bpe, tmp_bpe) != 0) {
            printf("  [FAIL] BPE train/save failed\n");
            failures++;
            bpe_free(bpe);
        } else {
            bpe_free(bpe);
            SilBpe* loaded_bpe = bpe_load(tmp_bpe);
            remove(tmp_bpe);
            const char* phrase = "The quick brown fox jumps over the lazy dog. Shale runs fast on 2013 silicon!";
            int32_t ids[256];
            char decoded[512];
            size_t dpos = 0;
            int bpe_ok = 0;
            if (loaded_bpe) {
                int32_t nids = bpe_encode(loaded_bpe, phrase, strlen(phrase), ids, 256);
                for (int32_t i = 0; i < nids; i++) {
                    int32_t tlen = 0;
                    const char* s = bpe_decode_token(loaded_bpe, ids[i], &tlen);
                    if (s && tlen > 0 && dpos + (size_t)tlen < sizeof(decoded)) {
                        memcpy(decoded + dpos, s, (size_t)tlen);
                        dpos += (size_t)tlen;
                    }
                }
                decoded[dpos] = '\0';
                bpe_ok = (nids > 0 && strcmp(phrase, decoded) == 0);
                printf("  [%s] %-34s | tokens=%d/%zu bytes\n",
                       bpe_ok ? "PASS" : "FAIL", "BPE train/save/load/round-trip",
                       (int)nids, strlen(phrase));
                bpe_free(loaded_bpe);
            } else {
                printf("  [FAIL] BPE reload failed\n");
            }
            if (!bpe_ok) failures++;
        }
    }

    /* 5. BPE2 GPT-2 & SentencePiece save/load/encode/decode round-trip */
    {
        char* gtoks[7] = { "<|endoftext|>", "<|im_end|>", "\xC4\xA0", "h", "i", "\xC4\xA0h", "\xC4\xA0hi" };
        uint8_t gtypes[7] = { 3, 3, 1, 1, 1, 1, 1 };
        uint32_t gml[2] = { 2, 5 };
        uint32_t gmr[2] = { 3, 4 };
        SilBpe* gb = bpe_create_v2(BPE_MODE_GPT2, 7, 2, -1, 1, 0, 0, BPE_CHAT_CHATML, gtoks, gtypes, NULL, gml, gmr);
        int gok = 0;
        const char* tmp_bpe2 = "shale_selftest_tmp2.silbpe";
        if (gb && bpe_save(gb, tmp_bpe2) == 0) {
            bpe_free(gb);
            gb = bpe_load(tmp_bpe2);
            remove(tmp_bpe2);
            if (gb) {
                int32_t ids[16];
                const char* gp = "<|endoftext|> hi<|im_end|>";
                int32_t nids = bpe_encode(gb, gp, strlen(gp), ids, 16);
                char dec[64] = {0};
                size_t dp = 0;
                for (int32_t i = 0; i < nids; i++) {
                    int32_t tl = 0;
                    const char* ts = bpe_decode_token(gb, ids[i], &tl);
                    if (tl > 0 && dp + (size_t)tl < sizeof(dec)) { memcpy(dec + dp, ts, (size_t)tl); dp += (size_t)tl; }
                }
                dec[dp] = '\0';
                gok = (nids == 3 && ids[0] == 0 && ids[1] == 6 && ids[2] == 1 && strcmp(dec, gp) == 0 && bpe_is_stop(gb, 1) && bpe_is_stop(gb, 0));
            }
        }
        bpe_free(gb);
        printf("  [%s] %-34s\n", gok ? "PASS" : "FAIL", "BPE2 GPT-2 save/load/round-trip");
        if (!gok) failures++;

        char* stoks[6] = { "<unk>", "<s>", "</s>", "\xE2\x96\x81", "h", "\xE2\x96\x81h" };
        uint8_t stypes[6] = { 2, 3, 3, 1, 1, 1 };
        float sscores[6] = { 0.0f, 0.0f, 0.0f, -5.0f, -4.0f, -1.0f };
        SilBpe* sb = bpe_create_v2(BPE_MODE_SPM, 6, 0, 1, 2, -1, 1, BPE_CHAT_ZEPHYR, stoks, stypes, sscores, NULL, NULL);
        int sok = 0;
        if (sb) {
            int32_t ids[16];
            int32_t nids = bpe_encode(sb, "h", 1, ids, 16);
            int32_t tl = 0;
            const char* ts = (nids == 1) ? bpe_decode_token(sb, ids[0], &tl) : "";
            sok = (nids == 1 && ids[0] == 5 && tl == 2 && memcmp(ts, " h", 2) == 0 && bpe_is_stop(sb, 2));
            bpe_free(sb);
        }
        printf("  [%s] %-34s\n", sok ? "PASS" : "FAIL", "BPE2 SentencePiece encode/decode");
        if (!sok) failures++;
    }

    /* 6. Zero-dependency BM25 RAG retrieval + .silrag mmap round-trip check */
    {
        const char* rag_docs =
            "Jupiter is the largest planet in our solar system and has a Great Red Spot.\n\n"
            "Photosynthesis is the biological process by which green plants convert sunlight into glucose.\n\n"
            "An electric current in metallic wires is measured in units called amperes.\n\n";
        const char* q = "how do green plants make food with sunlight photosynthesis";
        SilRagIndex* idx = sil_rag_load_buffer(rag_docs, strlen(rag_docs));
        char hit[256] = {0};
        char hit_mmap[256] = {0};
        char hit_stream[256] = {0};
        int n_hits = idx ? sil_rag_query(idx, q, 1, hit, sizeof(hit)) : 0;
        const char* tmp_rag = "shale_selftest_rag.silrag";
        int save_ok = idx ? (sil_rag_save(idx, tmp_rag) == 0) : 0;
        SilRagIndex* idx2 = save_ok ? sil_rag_load(tmp_rag) : NULL;
        SilRagIndex* idx3 = save_ok ? sil_rag_open_stream(tmp_rag) : NULL;
        int n_hits2 = idx2 ? sil_rag_query(idx2, q, 1, hit_mmap, sizeof(hit_mmap)) : 0;
        int n_hits3 = idx3 ? sil_rag_query(idx3, q, 1, hit_stream, sizeof(hit_stream)) : 0;
        int rag_ok = (idx && idx2 && idx3 &&
                      sil_rag_doc_count(idx) == 3 &&
                      sil_rag_doc_count(idx2) == 3 &&
                      sil_rag_doc_count(idx3) == 3 &&
                      n_hits == 1 && n_hits2 == 1 && n_hits3 == 1 &&
                      strstr(hit, "Photosynthesis") != NULL &&
                      strcmp(hit, hit_mmap) == 0 &&
                      strcmp(hit, hit_stream) == 0);
        printf("  [%s] %-34s | docs=%d hits=%d mmap_parity=%d stream_parity=%d\n",
               rag_ok ? "PASS" : "FAIL", "BM25 RAG & .silrag mmap/stream",
               idx ? sil_rag_doc_count(idx) : 0, n_hits,
               (n_hits == n_hits2 && strcmp(hit, hit_mmap) == 0) ? 1 : 0,
               (n_hits == n_hits3 && strcmp(hit, hit_stream) == 0) ? 1 : 0);
        if (!rag_ok) failures++;
        sil_rag_free(idx3);
        sil_rag_free(idx2);
        sil_rag_free(idx);
        remove(tmp_rag);
    }

    /* 6b. RAG title-boost, digit-version preference, X-vs-Y split, and unanswerable cutoff (70 docs) */
    {
        size_t cap = 32768u, len = 0u;
        char* buf = (char*)malloc(cap);
        int ok6b = 0;
        if (buf) {
            buf[0] = '\0';
            static const char* const KEY_DOCS[] = {
                "[Wiki | Mercury (element)] Mercury is a chemical element with atomic number 80 and symbol Hg that is liquid at standard room temperature.\n\n",
                "[Notes | Mercury is a chemical element with atomic number 80 and symbol Hg in glass] Mercury is a chemical element with atomic number 80 and symbol Hg in glass thermometer tubes.\n\n",
                "[Wiki | Thermometer] Early liquid thermometers used mercury element chemical atomic number mercury liquid temperature inside narrow glass capillary tubes.\n\n",
                "[Wiki | Apollo 11] Apollo 11 was the American spaceflight mission that first landed humans on the Moon in July 1969.\n\n",
                "[Wiki | Apollo 12] Apollo 12 was the sixth crewed mission in the Apollo program and the second to land on the Moon in November 1969.\n\n",
                "[Wiki | RISC] RISC is a reduced instruction set computer processor architecture favoring simple fixed-length instructions.\n\n",
                "[Wiki | CISC] CISC is a complex instruction set computer processor architecture supporting rich multi-cycle instructions.\n\n"
            };
            for (size_t i = 0; i < sizeof(KEY_DOCS) / sizeof(KEY_DOCS[0]); i++) {
                size_t dl = strlen(KEY_DOCS[i]);
                if (len + dl + 1u < cap) { memcpy(buf + len, KEY_DOCS[i], dl); len += dl; buf[len] = '\0'; }
            }
            for (int i = 0; i < 64; i++) {
                char filler[160];
                int fl = snprintf(filler, sizeof(filler),
                    "[Almanac | Topic %d] General filler record number %d covering mundane archival cataloging entry %d.\n\n",
                    i, i, 1000 + i);
                if (fl > 0 && len + (size_t)fl + 1u < cap) {
                    memcpy(buf + len, filler, (size_t)fl);
                    len += (size_t)fl;
                    buf[len] = '\0';
                }
            }
            SilRagIndex* idx = sil_rag_load_buffer(buf, len);
            const char* tmp_rag2 = "shale_selftest_rag2.silrag";
            int save_ok = idx ? (sil_rag_save(idx, tmp_rag2) == 0) : 0;
            SilRagIndex* immap = save_ok ? sil_rag_load(tmp_rag2) : NULL;
            SilRagIndex* istream = save_ok ? sil_rag_open_stream(tmp_rag2) : NULL;

            char m1[512]={0}, s1[512]={0}, m2[512]={0}, s2[512]={0}, m3[1024]={0}, s3[1024]={0}, m4[512]={0}, s4[512]={0};
            char r1[512]={0}, r2[512]={0}, r3[1024]={0}, r4[512]={0};
            const char* q1 = "What is the chemical element mercury?";
            const char* q2 = "When did Apollo 11 land on the Moon?";
            const char* q3 = "What are the differences between RISC and CISC architectures?";
            const char* q4 = "What is the capital of Flurbistan?";

            int hr1 = idx ? sil_rag_query(idx, q1, 1, r1, sizeof(r1)) : 0;
            int hm1 = immap ? sil_rag_query(immap, q1, 1, m1, sizeof(m1)) : 0;
            int hs1 = istream ? sil_rag_query(istream, q1, 1, s1, sizeof(s1)) : 0;

            int hr2 = idx ? sil_rag_query(idx, q2, 1, r2, sizeof(r2)) : 0;
            int hm2 = immap ? sil_rag_query(immap, q2, 1, m2, sizeof(m2)) : 0;
            int hs2 = istream ? sil_rag_query(istream, q2, 1, s2, sizeof(s2)) : 0;

            int hr3 = idx ? sil_rag_query(idx, q3, 2, r3, sizeof(r3)) : 0;
            int hm3 = immap ? sil_rag_query(immap, q3, 2, m3, sizeof(m3)) : 0;
            int hs3 = istream ? sil_rag_query(istream, q3, 2, s3, sizeof(s3)) : 0;

            int hr4 = idx ? sil_rag_query(idx, q4, 3, r4, sizeof(r4)) : 0;
            int hm4 = immap ? sil_rag_query(immap, q4, 3, m4, sizeof(m4)) : 0;
            int hs4 = istream ? sil_rag_query(istream, q4, 3, s4, sizeof(s4)) : 0;

            int q1_ok = (hr1 == 1 && hm1 == 1 && hs1 == 1 && strstr(m1, "[Wiki | Mercury (element)]") != NULL &&
                         strcmp(r1, m1) == 0 && strcmp(m1, s1) == 0);
            int q2_ok = (hr2 == 1 && hm2 == 1 && hs2 == 1 && strstr(m2, "[Wiki | Apollo 11]") != NULL &&
                         strcmp(r2, m2) == 0 && strcmp(m2, s2) == 0);
            int q3_ok = (hr3 == 2 && hm3 == 2 && hs3 == 2 &&
                         strstr(m3, "[Wiki | RISC]") != NULL && strstr(m3, "[Wiki | CISC]") != NULL &&
                         strcmp(r3, m3) == 0 && strcmp(m3, s3) == 0);
            int q4_ok = (hr4 == 0 && hm4 == 0 && hs4 == 0 && strcmp(r4, m4) == 0 && strcmp(m4, s4) == 0);

            ok6b = (idx && immap && istream && sil_rag_doc_count(idx) == 71 && q1_ok && q2_ok && q3_ok && q4_ok);
            printf("  [%s] %-34s | docs=%d title=%d num=%d xvy=%d cutoff0=%d\n",
                   ok6b ? "PASS" : "FAIL", "RAG title/XvsY/cutoff parity",
                   idx ? sil_rag_doc_count(idx) : 0, q1_ok, q2_ok, q3_ok, q4_ok);
            if (!ok6b) {
                printf("      diag: q1=%d:%s | q2=%d:%s | q3=%d:%s | q4=%d:%s\n",
                       hm1, m1, hm2, m2, hm3, m3, hm4, m4);
                failures++;
            }
            sil_rag_free(istream);
            sil_rag_free(immap);
            sil_rag_free(idx);
            remove(tmp_rag2);
            free(buf);
        } else {
            printf("  [FAIL] RAG title/XvsY/cutoff alloc failed\n");
            failures++;
        }
    }

    /* 6c. Stemming, primary-vs-section boost, case-preserving X-vs-Y anchoring, and 2-pass diversity */
    {
        size_t cap = 32768u, len = 0u;
        char* buf = (char*)malloc(cap);
        int ok6c = 0;
        if (buf) {
            buf[0] = '\0';
            static const char* const DOCS_6C[] = {
                "[Wiki | PlayStation 2] The PlayStation 2 (PS2) was released in March 2000 as Sony's second home video game console.\n\n",
                "[Wiki | Australia] Australia is a country and continent whose capital city is Canberra.\n\n",
                "[Wiki | Severe storms in Australia \xE2\x80\x94 Australian Capital Territory] Severe storms in Australia affected the Australian Capital Territory region with hail and wind.\n\n",
                "[Wiki | x86] The x86 family describes complex instruction set microarchitectures originating from Intel processors.\n\n",
                "[Wiki | ARM architecture] ARM architecture describes reduced instruction set CPU microarchitectures designed for high power efficiency.\n\n",
                "[Wiki | Microarchitecture] Microarchitecture is the physical organization of a processor microarchitecture pipeline and caches.\n\n",
                "[RFC 9293 | TCP] Transmission Control Protocol TCP provides reliable ordered byte-stream delivery across IP networks.\n\n",
                "[RFC 9293 | TCP] Transmission Control Protocol TCP uses three-way handshakes and congestion control windows over IP.\n\n",
                "[Wiki | TCP] TCP is a core transport protocol enabling reliable host-to-host communication across the Internet.\n\n",
                "[Handheld | Nintendo 3DS] The Nintendo 3DS handheld console supports stereoscopic graphics and ARM11 processing.\n\n"
            };
            for (size_t i = 0; i < sizeof(DOCS_6C) / sizeof(DOCS_6C[0]); i++) {
                size_t dl = strlen(DOCS_6C[i]);
                if (len + dl + 1u < cap) { memcpy(buf + len, DOCS_6C[i], dl); len += dl; buf[len] = '\0'; }
            }
            for (int i = 0; i < 64; i++) {
                char filler[160];
                int fl = snprintf(filler, sizeof(filler),
                    "[Almanac | Entry %d] Filler archival record number %d with unrelated cataloging metadata %d.\n\n",
                    i, i, 2000 + i);
                if (fl > 0 && len + (size_t)fl + 1u < cap) {
                    memcpy(buf + len, filler, (size_t)fl);
                    len += (size_t)fl;
                    buf[len] = '\0';
                }
            }
            SilRagIndex* idx = sil_rag_load_buffer(buf, len);
            const char* tmp_rag3 = "shale_selftest_rag3.silrag";
            int save_ok = idx ? (sil_rag_save(idx, tmp_rag3) == 0) : 0;
            SilRagIndex* immap = save_ok ? sil_rag_load(tmp_rag3) : NULL;
            SilRagIndex* istream = save_ok ? sil_rag_open_stream(tmp_rag3) : NULL;

            char r1[512]={0}, m1[512]={0}, s1[512]={0};
            char r2[512]={0}, m2[512]={0}, s2[512]={0};
            char r3[1024]={0}, m3[1024]={0}, s3[1024]={0};
            char r4[1024]={0}, m4[1024]={0}, s4[1024]={0};
            char r5[512]={0}, m5[512]={0}, s5[512]={0};

            int h1 = idx ? sil_rag_query(idx, "PS2 release date USA", 1, r1, sizeof(r1)) : 0;
            int hm1 = immap ? sil_rag_query(immap, "PS2 release date USA", 1, m1, sizeof(m1)) : 0;
            int hs1 = istream ? sil_rag_query(istream, "PS2 release date USA", 1, s1, sizeof(s1)) : 0;

            int h2 = idx ? sil_rag_query(idx, "capital of Australia", 1, r2, sizeof(r2)) : 0;
            int hm2 = immap ? sil_rag_query(immap, "capital of Australia", 1, m2, sizeof(m2)) : 0;
            int hs2 = istream ? sil_rag_query(istream, "capital of Australia", 1, s2, sizeof(s2)) : 0;

            int h3 = idx ? sil_rag_query(idx, "x86 vs ARM microarchitectures", 2, r3, sizeof(r3)) : 0;
            int hm3 = immap ? sil_rag_query(immap, "x86 vs ARM microarchitectures", 2, m3, sizeof(m3)) : 0;
            int hs3 = istream ? sil_rag_query(istream, "x86 vs ARM microarchitectures", 2, s3, sizeof(s3)) : 0;

            int h4 = idx ? sil_rag_query(idx, "TCP", 2, r4, sizeof(r4)) : 0;
            int hm4 = immap ? sil_rag_query(immap, "TCP", 2, m4, sizeof(m4)) : 0;
            int hs4 = istream ? sil_rag_query(istream, "TCP", 2, s4, sizeof(s4)) : 0;

            int h5 = idx ? sil_rag_query(idx, "3DS console", 1, r5, sizeof(r5)) : 0;
            int hm5 = immap ? sil_rag_query(immap, "3DS console", 1, m5, sizeof(m5)) : 0;
            int hs5 = istream ? sil_rag_query(istream, "3DS console", 1, s5, sizeof(s5)) : 0;

            int stem_ok = (h1 == 1 && hm1 == 1 && hs1 == 1 && strstr(m1, "[Wiki | PlayStation 2]") != NULL &&
                           strcmp(r1, m1) == 0 && strcmp(m1, s1) == 0 &&
                           h5 == 1 && hm5 == 1 && hs5 == 1 && strstr(m5, "[Handheld | Nintendo 3DS]") != NULL &&
                           strcmp(r5, m5) == 0 && strcmp(m5, s5) == 0);
            int sec_ok = (h2 == 1 && hm2 == 1 && hs2 == 1 && strstr(m2, "[Wiki | Australia]") != NULL &&
                          strcmp(r2, m2) == 0 && strcmp(m2, s2) == 0);
            int cmp_ok = (h3 == 2 && hm3 == 2 && hs3 == 2 &&
                          strstr(m3, "[Wiki | x86]") != NULL && strstr(m3, "[Wiki | ARM architecture]") != NULL &&
                          strcmp(r3, m3) == 0 && strcmp(m3, s3) == 0);
            int div_ok = (h4 == 2 && hm4 == 2 && hs4 == 2 &&
                          strstr(m4, "[RFC 9293 | TCP]") != NULL && strstr(m4, "[Wiki | TCP]") != NULL &&
                          strcmp(r4, m4) == 0 && strcmp(m4, s4) == 0);

            ok6c = (idx && immap && istream && stem_ok && sec_ok && cmp_ok && div_ok);
            printf("  [%s] %-34s | stem=%d sec=%d xvy=%d div=%d\n",
                   ok6c ? "PASS" : "FAIL", "RAG stem/sec/head/diversity parity",
                   stem_ok, sec_ok, cmp_ok, div_ok);
            if (!ok6c) {
                printf("      diag: q1=%d:%s | q2=%d:%s | q3=%d:%s | q4=%d:%s | q5=%d:%s\n",
                       hm1, m1, hm2, m2, hm3, m3, hm4, m4, hm5, m5);
                failures++;
            }
            sil_rag_free(istream);
            sil_rag_free(immap);
            sil_rag_free(idx);
            remove(tmp_rag3);
            free(buf);
        } else {
            printf("  [FAIL] RAG stem/sec/head/diversity alloc failed\n");
            failures++;
        }
    }
    *failures_out = failures;
}

static int kv_snap_check_pair(const SilModel* m, const char* save_be, const char* load_be,
                              SilKvType kv_type, const char* label) {
    const int32_t pre_toks[12] = { 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45 };
    const int32_t cont_toks[4] = { 7, 11, 15, 19 };
    const char* snap_path = "shale_selftest_kv.silkv";
    int32_t V = m->cfg.vocab_size;
    float* ref_l = (float*)malloc((size_t)V * sizeof(float));
    float* got_l = (float*)malloc((size_t)V * sizeof(float));
    if (!ref_l || !got_l) { free(ref_l); free(got_l); return 1; }

    SilEngine* es = sil_engine_create_ex(m, save_be, 2, 0, kv_type, "kernels");
    SilEngine* el = (strcmp(save_be, load_be) == 0) ? es : sil_engine_create_ex(m, load_be, 2, 0, kv_type, "kernels");
    if (!es || !el || !sil_engine_can_kv_snapshot(es) || !sil_engine_can_kv_snapshot(el)) {
        printf("  [FAIL] %-36s | create/snapshot unsupported\n", label);
        if (el && el != es) sil_engine_free(el);
        if (es) sil_engine_free(es);
        free(ref_l); free(got_l);
        return 1;
    }

    uint64_t ph = sil_hash_tokens_fnv1a(pre_toks, 12);
    sil_engine_reset_kv(es);
    sil_engine_prefill(es, pre_toks, 12, 0);
    int wrc = sil_engine_save_kv(es, snap_path, 12, ph);

    int32_t ref_tok[4] = {0}, got_tok[4] = {0};
    for (int i = 0; i < 4; i++) {
        ref_tok[i] = sil_engine_forward_token(es, cont_toks[i], 12 + i, (i == 3) ? ref_l : NULL);
    }

    int32_t loaded_n = 0;
    uint64_t loaded_ph = 0;
    int rrc = sil_engine_load_kv(el, snap_path, &loaded_n, &loaded_ph);
    float max_err = 0.0f;
    int match = 0;
    if (wrc == 0 && rrc == 0 && loaded_n == 12 && loaded_ph == ph) {
        for (int i = 0; i < 4; i++) {
            got_tok[i] = sil_engine_forward_token(el, cont_toks[i], 12 + i, (i == 3) ? got_l : NULL);
            if (got_tok[i] == ref_tok[i]) match++;
        }
        for (int v = 0; v < V; v++) {
            float e = fabsf(ref_l[v] - got_l[v]);
            if (e > max_err) max_err = e;
        }
    }
    remove(snap_path);

    int ok = (wrc == 0 && rrc == 0 && loaded_n == 12 && loaded_ph == ph && match == 4 && max_err < 1e-5f);
    printf("  [%s] %-36s | max_err=%.6f | match=%d/4\n", ok ? "PASS" : "FAIL", label, max_err, match);
    if (el != es) sil_engine_free(el);
    sil_engine_free(es);
    free(ref_l); free(got_l);
    return ok ? 0 : 1;
}

int cmd_self_test_kv(void) {
    SilConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.magic = SIL_MAGIC;
    cfg.version = SIL_VERSION;
    cfg.vocab_size = 64;
    cfg.d_model = 64;
    cfg.d_ff = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 16;
    cfg.max_seq_len = 64;
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps = 1e-5f;
    cfg.tied_embeddings = 1;
    cfg.use_subln = 1;
    cfg.quant_type = SIL_QUANT_FP32;

    SilModel* fp32 = sil_model_create_synthetic(&cfg, 202614u);
    SilModel* t158 = fp32 ? sil_model_quantize(fp32, SIL_QUANT_T158) : NULL;
    if (!fp32 || !t158) {
        if (t158) sil_model_free(t158);
        if (fp32) sil_model_free(fp32);
        return 1;
    }

    int failures = 0;
    printf("[SELF-TEST-KV] Testing .silkv v1 prompt-prefix snapshots (CPU-only)...\n");
    failures += kv_snap_check_pair(t158, "scalar", "scalar", SIL_KV_FP32, "silkv scalar FP32");
    failures += kv_snap_check_pair(t158, "scalar", "scalar", SIL_KV_FP16, "silkv scalar FP16");
    failures += kv_snap_check_pair(t158, "scalar", "scalar", SIL_KV_INT8, "silkv scalar INT8");
#if SIL_HAVE_X86_AVX2
    failures += kv_snap_check_pair(t158, "scalar", "avx2", SIL_KV_FP32, "silkv scalar->avx2 FP32");
#endif
    sil_model_free(t158);
    sil_model_free(fp32);
    if (failures == 0) printf("[SELF-TEST-KV] ALL CHECKS PASSED\n");
    return failures;
}
