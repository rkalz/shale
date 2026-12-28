#include "eval/eval_internal.h"

static const GrammarPair BLIMP_PAIRS[24] = {
    { "The little dog runs fast.", "The little dog run fast." },
    { "The two cats are sleeping.", "The two cats is sleeping." },
    { "She has a red ball.", "She have a red ball." },
    { "They were very happy today.", "They was very happy today." },
    { "He ate an apple for lunch.", "He ate a apple for lunch." },
    { "Tom saw a big dog outside.", "Tom saw an big dog outside." },
    { "The boy likes to play games.", "The boy like to play games." },
    { "My friends want to go home.", "My friends wants to go home." },
    { "Lily did not find her toy.", "Lily did not found her toy." },
    { "The bird can fly high.", "The bird can flies high." },
    { "We are going to the park.", "We is going to the park." },
    { "There were three little ducks.", "There was three little ducks." },
    { "He gave the book to her.", "He gave the book to she." },
    { "She looked at herself in the mirror.", "She looked at himself in the mirror." },
    { "The children were laughing loudly.", "The childs were laughing loudly." },
    { "Two mice ran across the floor.", "Two mouses ran across the floor." },
    { "Mom made some warm soup.", "Mom maked some warm soup." },
    { "The sun was shining brightly.", "The sun were shining brightly." },
    { "Does he want some water?", "Do he want some water?" },
    { "Jack and Ben play together.", "Jack and Ben plays together." },
    { "The girl was wearing a hat.", "The girl were wearing a hat." },
    { "Nobody knows where it went.", "Nobody know where it went." },
    { "I have two small rabbits.", "I has two small rabbits." },
    { "She went to bed early.", "She goed to bed early." }
};

static const ClozeItem CLOZE_ITEMS[24] = {
    { "Lily was hungry, so she ate an ", "apple.", "chair." },
    { "It started to rain, so Tom opened his ", "umbrella.", "banana." },
    { "The baby was tired, so she went to ", "sleep.", "swim." },
    { "The dog was thirsty and drank some ", "water.", "rocks." },
    { "Sam looked up at the night sky and saw the ", "moon.", "table." },
    { "In winter, the ground was covered with white ", "snow.", "fire." },
    { "Mom baked a sweet birthday ", "cake.", "shoe." },
    { "The fish swam happily in the blue ", "water.", "tree." },
    { "Tom put on his warm coat because it was ", "cold.", "loud." },
    { "The bird built a small nest in the ", "tree.", "soup." },
    { "Mia was very sad, so she started to ", "cry.", "fly." },
    { "Ben opened the door and walked ", "inside.", "yellow." },
    { "The cat chased the little gray ", "mouse.", "cloud." },
    { "She used a crayon to draw a ", "picture.", "window." },
    { "Dad drove the red car down the ", "road.", "ocean." },
    { "The boy kicked the round soccer ", "ball.", "book." },
    { "Emma smiled because she was very ", "happy.", "empty." },
    { "He brushed his teeth before going to ", "bed.", "rain." },
    { "The cow gave fresh white ", "milk.", "sand." },
    { "Max put his feet into his new ", "shoes.", "clouds." },
    { "The bright yellow sun was high in the ", "sky.", "cup." },
    { "Lucy turned on the lamp because the room was ", "dark.", "soft." },
    { "Tim threw the stick and his dog ran to ", "fetch it.", "read it." },
    { "She washed her dirty hands with ", "soap.", "grass." }
};

static const GrammarPair GEN_SYNTAX_PAIRS[32] = {
    { "The keys to the cabinet are on the table.", "The keys to the cabinet is on the table." },
    { "Neither the manager nor the employees were notified.", "Neither the manager nor the employees was notified." },
    { "Each of the students has submitted an essay.", "Each of the students have submitted an essay." },
    { "The box of antique coins belongs in the museum.", "The box of antique coins belong in the museum." },
    { "Several members of the committee disagree with the proposal.", "Several members of the committee disagrees with the proposal." },
    { "The bridge was built by engineers in the nineteenth century.", "The bridge was build by engineers in the nineteenth century." },
    { "Had she known the truth, she would have spoken earlier.", "Had she knew the truth, she would have spoken earlier." },
    { "By the time the train arrived, we had already eaten.", "By the time the train arrived, we had already ate." },
    { "The letter was written in careful cursive ink.", "The letter was wrote in careful cursive ink." },
    { "The mountain road is steeper than the coastal highway.", "The mountain road is more steep than the coastal highway." },
    { "This translation is much clearer than the previous edition.", "This translation is much more clearer than the previous edition." },
    { "The astronomer blamed herself for missing the eclipse.", "The astronomer blamed himself for missing the eclipse." },
    { "The sailors prepared themselves for the approaching storm.", "The sailors prepared theirselves for the approaching storm." },
    { "Hardly anyone noticed the quiet change in policy.", "Hardly no one noticed the quiet change in policy." },
    { "Nobody had any doubt about the final measurement.", "Nobody had no doubt about the final measurement." },
    { "What did the archaeologist discover beneath the temple?", "What did the archaeologist discovered beneath the temple?" },
    { "Where have the migratory birds flown for the winter?", "Where has the migratory birds flown for the winter?" },
    { "The violinist must practice every morning before the concert.", "The violinist must practices every morning before the concert." },
    { "If the experiment were repeated, the results would match.", "If the experiment was repeat, the results would match." },
    { "Few historians doubt that trade shaped ancient cities.", "Few historians doubts that trade shaped ancient cities." },
    { "The list of ingredients appears on the back label.", "The list of ingredients appear on the back label." },
    { "Both the captain and the navigator know the route.", "Both the captain and the navigator knows the route." },
    { "A flock of wild geese flies south every autumn.", "A flock of wild geese fly south every autumn." },
    { "The witness swore that she had seen nothing unusual.", "The witness swore that she had saw nothing unusual." },
    { "Whom did the committee appoint as the new director?", "Whom did the committee appointed as the new director?" },
    { "There are fewer mistakes in the revised manuscript.", "There are less mistakes in the revised manuscript." },
    { "She insisted that the report be delivered before noon.", "She insisted that the report is deliver before noon." },
    { "Scarcely had the curtain fallen when applause erupted.", "Scarcely had the curtain fell when applause erupted." },
    { "The paintings hung in the gallery were restored last year.", "The paintings hanged in the gallery were restored last year." },
    { "Neither of the solutions solves the underlying problem.", "Neither of the solutions solve the underlying problem." },
    { "They ought to check the instruments before departure.", "They ought checking the instruments before departure." },
    { "Having finished the chapter, he closed the notebook.", "Having finish the chapter, he closed the notebook." }
};

static const ClozeItem GEN_FACT_ITEMS[32] = {
    { "The capital city of France is ", "Paris.", "Tokyo." },
    { "Water freezes at zero degrees ", "Celsius.", "kilograms." },
    { "Earth orbits once a year around the ", "Sun.", "Moon." },
    { "Humans breathe in oxygen and exhale carbon ", "dioxide.", "granite." },
    { "The Pacific is the Earth's largest ", "ocean.", "desert." },
    { "Green plants use sunlight to make food through ", "photosynthesis.", "evaporation." },
    { "A compass needle points toward magnetic ", "north.", "purple." },
    { "The heart pumps blood throughout the human ", "body.", "forest." },
    { "Sound travels through air in the form of ", "waves.", "bricks." },
    { "William Shakespeare wrote famous plays in ", "English.", "chemistry." },
    { "Diamonds and graphite are both forms of the element ", "carbon.", "sodium." },
    { "Gravity keeps the planets in orbit inside the solar ", "system.", "library." },
    { "The Nile is a major river flowing north through ", "Egypt.", "Antarctica." },
    { "In a right triangle, the longest side is called the ", "hypotenuse.", "thermometer." },
    { "Honeybees gather sweet nectar from blooming ", "flowers.", "glaciers." },
    { "The steam engine helped launch the Industrial ", "Revolution.", "Archipelago." },
    { "Mercury is the planet closest to the ", "Sun.", "continent." },
    { "Butterflies begin their lives as caterpillars before forming a ", "chrysalis.", "telescope." },
    { "The Sahara is a vast desert located in northern ", "Africa.", "Alaska." },
    { "Electric current is measured in units called ", "amperes.", "centuries." },
    { "Vaccines help train the body's immune ", "system.", "calendar." },
    { "Volcanoes erupt when molten rock called magma rises from ", "underground.", "spacecraft." },
    { "Every complete sentence needs a subject and a ", "verb.", "hammer." },
    { "Jupiter is the largest planet in our solar ", "system.", "kitchen." },
    { "Books in public libraries are organized by author and ", "subject.", "weather." },
    { "Saltwater has a higher density than fresh ", "water.", "copper." },
    { "Microscopes allow scientists to observe tiny living ", "cells.", "mountains." },
    { "The equator divides our planet into northern and southern ", "hemispheres.", "alphabets." },
    { "Iron rusts when it reacts with oxygen and ", "moisture.", "silence." },
    { "Isaac Newton formulated the laws of motion and ", "gravity.", "poetry." },
    { "A leap year occurs when February has twenty-nine ", "days.", "ounces." },
    { "Telescopes use lenses or mirrors to gather distant ", "light.", "sand." }
};

static int eval_pairs_suite(SilGpuState* gpu, SilCpuState* cpu, const SilBpe* bpe,
                            const GrammarPair* gp, int n_gp,
                            const ClozeItem* ci, int n_ci,
                            float* logits, int32_t V) {
    int ok = 0;
    for (int i = 0; i < n_gp; i++) {
        double lg = gpu ? eval_score_seq_gpu(gpu, bpe, gp[i].good, logits, V)
                        : eval_score_seq_cpu(cpu, bpe, gp[i].good, logits, V);
        double lb = gpu ? eval_score_seq_gpu(gpu, bpe, gp[i].bad, logits, V)
                        : eval_score_seq_cpu(cpu, bpe, gp[i].bad, logits, V);
        if (lg > lb) ok++;
    }
    char buf_g[384], buf_b[384];
    for (int i = 0; i < n_ci; i++) {
        snprintf(buf_g, sizeof(buf_g), "%s%s", ci[i].ctx, ci[i].good);
        snprintf(buf_b, sizeof(buf_b), "%s%s", ci[i].ctx, ci[i].bad);
        double lg = gpu ? eval_score_seq_gpu(gpu, bpe, buf_g, logits, V)
                        : eval_score_seq_cpu(cpu, bpe, buf_g, logits, V);
        double lb = gpu ? eval_score_seq_gpu(gpu, bpe, buf_b, logits, V)
                        : eval_score_seq_cpu(cpu, bpe, buf_b, logits, V);
        if (lg > lb) ok++;
    }
    return ok;
}

int eval_run_suite(const char* model_path, const char* bpe_path, const char* corpus_path) {
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[EVAL] Failed to load model or BPE!\n");
        return 1;
    }

    SilGpuState* gpu = gpu_state_create(m, SIL_BACKEND_GT740M, "kernels");
    if (!gpu) {
        sil_model_free(m);
        bpe_free(bpe);
        return eval_run_suite_cpu(model_path, bpe_path, corpus_path, 0);
    }
    gpu_warmup(gpu);

    int32_t V = m->cfg.vocab_size;
    float* logits = (float*)malloc((size_t)8 * V * sizeof(float));

    /* 1. Held-out validation perplexity from unseen tail of corpus (offset 15 MB) */
    FILE* f = fopen(corpus_path, "rb");
    double val_loss = 0.0, ppl = 0.0, bpb = 0.0;
    int val_toks = 0, top1_hits = 0, top5_hits = 0;
    size_t val_bytes = 0;
    if (f) {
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

        int win_len = 128;
        int max_eval = 2048;
        if (n_enc < max_eval) max_eval = n_enc;

        double sum_nll = 0.0;
        for (int start = 0; start + win_len <= max_eval; start += win_len) {
            gpu_state_reset_kv(gpu);
            for (int off = 0; off < win_len - 1; off += 8) {
                int K = (win_len - 1) - off;
                if (K > 8) K = 8;
                gpu_forward_batch(gpu, enc + start + off, K, off, logits);
                for (int j = 0; j < K; j++) {
                    int t1 = 0, t5 = 0;
                    int32_t tgt = enc[start + off + j + 1];
                    float lp = eval_compute_logprob_and_ranks(logits + (size_t)j * V, V, tgt, &t1, &t5);
                    int32_t tlen = 0;
                    bpe_decode_token(bpe, tgt, &tlen);
                    if (tlen > 0) val_bytes += (size_t)tlen;
                    sum_nll -= (double)lp;
                    top1_hits += t1;
                    top5_hits += t5;
                    val_toks++;
                }
            }
        }
        free(enc);
        if (val_toks > 0) {
            val_loss = sum_nll / (double)val_toks;
            ppl = exp(val_loss);
            if (val_bytes > 0) bpb = sum_nll / ((double)val_bytes * log(2.0));
        }
    }

    /* 2. BLiMP Grammar Minimal Pairs */
    int blimp_ok = eval_pairs_suite(gpu, NULL, bpe, BLIMP_PAIRS, 24, NULL, 0, logits, V);

    /* 3. StoryCloze Commonsense Completion */
    int cloze_ok = eval_pairs_suite(gpu, NULL, bpe, NULL, 0, CLOZE_ITEMS, 24, logits, V);

    /* 4. GenBench (64) General-English Syntax + Factual Completion */
    int gen64_ok = eval_pairs_suite(gpu, NULL, bpe, GEN_SYNTAX_PAIRS, 32, GEN_FACT_ITEMS, 32, logits, V);

    printf("[EVAL] %-32s | ValLoss=%.4f | PPL=%7.2f | BPB=%5.3f | Top1=%5.1f%% | Top5=%5.1f%% | BLiMP=%2d/24 (%4.1f%%) | Cloze=%2d/24 (%4.1f%%) | Gen64=%2d/64 (%4.1f%%)\n",
           model_path, val_loss, ppl, bpb,
           val_toks ? (100.0 * top1_hits / val_toks) : 0.0,
           val_toks ? (100.0 * top5_hits / val_toks) : 0.0,
           blimp_ok, 100.0 * blimp_ok / 24.0,
           cloze_ok, 100.0 * cloze_ok / 24.0,
           gen64_ok, 100.0 * gen64_ok / 64.0);

    free(logits);
    gpu_state_free(gpu);
    bpe_free(bpe);
    sil_model_free(m);
    return 0;
}

int eval_model_cpu_ex(const SilModel* m, const SilBpe* bpe, const char* corpus_path, int fast_int8, SilEvalResult* out) {
    if (!m || !bpe || !corpus_path || !out) return 1;
    memset(out, 0, sizeof(*out));
    out->blimp_total = 24;
    out->cloze_total = 24;
    out->gen64_total = 64;

    SilCpuState* cpu = cpu_state_create_ex(m, 4, fast_int8);
    if (!cpu) return 1;

    int32_t V = m->cfg.vocab_size;
    float* logits = (float*)malloc((size_t)V * sizeof(float));

    /* 1. Held-out validation perplexity from unseen tail of corpus (offset 15 MB) */
    FILE* f = fopen(corpus_path, "rb");
    double val_loss = 0.0, ppl = 0.0, bpb = 0.0;
    int val_toks = 0, top1_hits = 0, top5_hits = 0;
    size_t val_bytes = 0;
    if (f) {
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

        int win_len = 128;
        int max_eval = 2048;
        if (n_enc < max_eval) max_eval = n_enc;

        double sum_nll = 0.0;
        for (int start = 0; start + win_len <= max_eval; start += win_len) {
            cpu_state_reset_kv(cpu);
            for (int t = 0; t < win_len - 1; t++) {
                cpu_forward_token(cpu, enc[start + t], t, logits);
                int t1 = 0, t5 = 0;
                int32_t tgt = enc[start + t + 1];
                float lp = eval_compute_logprob_and_ranks(logits, V, tgt, &t1, &t5);
                int32_t tlen = 0;
                bpe_decode_token(bpe, tgt, &tlen);
                if (tlen > 0) val_bytes += (size_t)tlen;
                sum_nll -= (double)lp;
                top1_hits += t1;
                top5_hits += t5;
                val_toks++;
            }
        }
        free(enc);
        if (val_toks > 0) {
            val_loss = sum_nll / (double)val_toks;
            ppl = exp(val_loss);
            if (val_bytes > 0) bpb = sum_nll / ((double)val_bytes * log(2.0));
        }
    }

    /* 2. BLiMP Grammar Minimal Pairs */
    int blimp_ok = eval_pairs_suite(NULL, cpu, bpe, BLIMP_PAIRS, 24, NULL, 0, logits, V);

    /* 3. StoryCloze Commonsense Completion */
    int cloze_ok = eval_pairs_suite(NULL, cpu, bpe, NULL, 0, CLOZE_ITEMS, 24, logits, V);

    /* 4. GenBench (64) General-English Syntax + Factual Completion */
    int gen64_ok = eval_pairs_suite(NULL, cpu, bpe, GEN_SYNTAX_PAIRS, 32, GEN_FACT_ITEMS, 32, logits, V);

    out->val_loss = val_loss;
    out->ppl      = ppl;
    out->bpb      = bpb;
    out->top1_pct = val_toks ? (100.0 * top1_hits / val_toks) : 0.0;
    out->top5_pct = val_toks ? (100.0 * top5_hits / val_toks) : 0.0;
    out->blimp_ok = blimp_ok;
    out->cloze_ok = cloze_ok;
    out->gen64_ok = gen64_ok;

    free(logits);
    cpu_state_free(cpu);
    return 0;
}

int eval_model_cpu(const SilModel* m, const SilBpe* bpe, const char* corpus_path, SilEvalResult* out) {
    return eval_model_cpu_ex(m, bpe, corpus_path, 0, out);
}

int eval_run_suite_cpu(const char* model_path, const char* bpe_path, const char* corpus_path, int fast_int8) {
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[EVAL] Failed to load model or BPE!\n");
        if (m) sil_model_free(m);
        if (bpe) bpe_free(bpe);
        return 1;
    }
    SilEvalResult res;
    int rc = eval_model_cpu_ex(m, bpe, corpus_path, fast_int8, &res);
    if (rc == 0) {
        printf("[EVAL] %-32s (%s) | ValLoss=%.4f | PPL=%7.2f | BPB=%5.3f | Top1=%5.1f%% | Top5=%5.1f%% | BLiMP=%2d/24 (%4.1f%%) | Cloze=%2d/24 (%4.1f%%) | Gen64=%2d/64 (%4.1f%%)\n",
               model_path, fast_int8 ? "CPU-INT8" : (SIL_HAVE_X86_AVX1 ? "CPU-AVX1" : "CPU-SCALAR"),
               res.val_loss, res.ppl, res.bpb, res.top1_pct, res.top5_pct,
               res.blimp_ok, 100.0 * res.blimp_ok / 24.0,
               res.cloze_ok, 100.0 * res.cloze_ok / 24.0,
               res.gen64_ok, 100.0 * res.gen64_ok / 64.0);
    }
    bpe_free(bpe);
    sil_model_free(m);
    return rc;
}

#if SIL_HAVE_D3D12

#if SIL_HAVE_D3D12
static int eval_pairs_suite_d3d12(SilD3d12State* dg, const SilBpe* bpe,
                                  const GrammarPair* gp, int n_gp,
                                  const ClozeItem* ci, int n_ci,
                                  float* logits, int32_t V) {
    int ok = 0;
    for (int i = 0; i < n_gp; i++) {
        double lg = eval_score_seq_d3d12(dg, bpe, gp[i].good, logits, V);
        double lb = eval_score_seq_d3d12(dg, bpe, gp[i].bad, logits, V);
        if (lg > lb) ok++;
    }
    char buf_g[384], buf_b[384];
    for (int i = 0; i < n_ci; i++) {
        snprintf(buf_g, sizeof(buf_g), "%s%s", ci[i].ctx, ci[i].good);
        snprintf(buf_b, sizeof(buf_b), "%s%s", ci[i].ctx, ci[i].bad);
        double lg = eval_score_seq_d3d12(dg, bpe, buf_g, logits, V);
        double lb = eval_score_seq_d3d12(dg, bpe, buf_b, logits, V);
        if (lg > lb) ok++;
    }
    return ok;
}

int eval_model_d3d12_ex(const SilModel* m, const SilBpe* bpe, const char* corpus_path, const char* kernel_dir, SilEvalResult* out) {
    if (!m || !bpe || !corpus_path || !out) return 1;
    memset(out, 0, sizeof(*out));
    out->blimp_total = 24;
    out->cloze_total = 24;
    out->gen64_total = 64;

    SilD3d12State* dg = d3d12_state_create_kv(m, SIL_KV_FP16, kernel_dir ? kernel_dir : "kernels");
    if (!dg) return 1;

    int32_t V = m->cfg.vocab_size;
    float* logits = (float*)malloc((size_t)8 * (size_t)V * sizeof(float));
    if (!logits) {
        d3d12_state_free(dg);
        return 1;
    }

    FILE* f = fopen(corpus_path, "rb");
    double val_loss = 0.0, ppl = 0.0, bpb = 0.0;
    int val_toks = 0, top1_hits = 0, top5_hits = 0;
    size_t val_bytes = 0;
    if (f) {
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

        int win_len = 128;
        int max_eval = 2048;
        if (n_enc < max_eval) max_eval = n_enc;

        double sum_nll = 0.0;
        for (int start = 0; start + win_len <= max_eval; start += win_len) {
            d3d12_state_reset_kv(dg);
            for (int off = 0; off < win_len - 1; off += 8) {
                int K = (win_len - 1) - off;
                if (K > 8) K = 8;
                d3d12_forward_batch_tokens(dg, enc + start + off, K, off, logits);
                for (int j = 0; j < K; j++) {
                    int t1 = 0, t5 = 0;
                    int32_t tgt = enc[start + off + j + 1];
                    float lp = eval_compute_logprob_and_ranks(logits + (size_t)j * (size_t)V, V, tgt, &t1, &t5);
                    int32_t tlen = 0;
                    bpe_decode_token(bpe, tgt, &tlen);
                    if (tlen > 0) val_bytes += (size_t)tlen;
                    sum_nll -= (double)lp;
                    top1_hits += t1;
                    top5_hits += t5;
                    val_toks++;
                }
            }
        }
        free(enc);
        if (val_toks > 0) {
            val_loss = sum_nll / (double)val_toks;
            ppl = exp(val_loss);
            if (val_bytes > 0) bpb = sum_nll / ((double)val_bytes * log(2.0));
        }
    }

    int blimp_ok = eval_pairs_suite_d3d12(dg, bpe, BLIMP_PAIRS, 24, NULL, 0, logits, V);
    int cloze_ok = eval_pairs_suite_d3d12(dg, bpe, NULL, 0, CLOZE_ITEMS, 24, logits, V);
    int gen64_ok = eval_pairs_suite_d3d12(dg, bpe, GEN_SYNTAX_PAIRS, 32, GEN_FACT_ITEMS, 32, logits, V);

    out->val_loss = val_loss;
    out->ppl      = ppl;
    out->bpb      = bpb;
    out->top1_pct = val_toks ? (100.0 * top1_hits / val_toks) : 0.0;
    out->top5_pct = val_toks ? (100.0 * top5_hits / val_toks) : 0.0;
    out->blimp_ok = blimp_ok;
    out->cloze_ok = cloze_ok;
    out->gen64_ok = gen64_ok;

    free(logits);
    d3d12_state_free(dg);
    return 0;
}

int eval_run_suite_d3d12(const char* model_path, const char* bpe_path, const char* corpus_path, const char* kernel_dir) {
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[EVAL] Failed to load model or BPE!\n");
        if (m) sil_model_free(m);
        if (bpe) bpe_free(bpe);
        return 1;
    }
    SilEvalResult res;
    int rc = eval_model_d3d12_ex(m, bpe, corpus_path, kernel_dir, &res);
    if (rc == 0) {
        printf("[EVAL] %-32s (D3D12-GCN) | ValLoss=%.4f | PPL=%7.2f | BPB=%5.3f | Top1=%5.1f%% | Top5=%5.1f%% | BLiMP=%2d/24 (%4.1f%%) | Cloze=%2d/24 (%4.1f%%) | Gen64=%2d/64 (%4.1f%%)\n",
               model_path,
               res.val_loss, res.ppl, res.bpb, res.top1_pct, res.top5_pct,
               res.blimp_ok, 100.0 * res.blimp_ok / 24.0,
               res.cloze_ok, 100.0 * res.cloze_ok / 24.0,
               res.gen64_ok, 100.0 * res.gen64_ok / 64.0);
    }
    bpe_free(bpe);
    sil_model_free(m);
    return rc;
}
#endif
#endif
