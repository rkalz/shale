#include "eval/eval.h"
#include "core/platform.h"
#include "runtime/rag.h"
#include "backends/backend.h"
#include "backends/opencl/gpu_engine.h"
#include "backends/cpu/cpu_avx1.h"
#include "backends/cpu/cpu_scalar.h"
#include "backends/cpu/cpu_avx2.h"
#include "layers/moe.h"
#if SIL_HAVE_D3D12
#include "backends/d3d12/d3d12_engine.h"
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float compute_logprob_and_ranks(const float* logits, int32_t V, int32_t tgt, int* out_top1, int* out_top5) {
    float mx = logits[0];
    for (int32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    double sum_e = 0.0;
    for (int32_t i = 0; i < V; i++) sum_e += exp((double)(logits[i] - mx));
    float lse = mx + (float)log(sum_e);
    float tv = logits[tgt];
    int greater = 0;
    for (int32_t i = 0; i < V; i++) {
        if (logits[i] > tv) greater++;
    }
    if (out_top1) *out_top1 = (greater == 0) ? 1 : 0;
    if (out_top5) *out_top5 = (greater < 5)  ? 1 : 0;
    return tv - lse;
}

static float compute_logprob_and_conf(const float* logits, int32_t V, int32_t tgt, int* out_top1, float* out_pmax) {
    float mx = logits[0];
    for (int32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    double sum_e = 0.0;
    for (int32_t i = 0; i < V; i++) sum_e += exp((double)(logits[i] - mx));
    float lse = mx + (float)log(sum_e);
    if (out_pmax) *out_pmax = expf(mx - lse);
    if (out_top1) {
        float tv = logits[tgt];
        int top1 = 1;
        for (int32_t i = 0; i < V; i++) {
            if (logits[i] > tv) { top1 = 0; break; }
        }
        *out_top1 = top1;
    }
    return logits[tgt] - lse;
}

static int32_t eval_bos_id(const SilBpe* bpe) {
    if (!bpe || bpe->mode == BPE_MODE_SHALE) return BPE_EOS_ID;
    return (bpe->bos_id >= 0) ? bpe->bos_id : ((bpe->eos_id >= 0) ? bpe->eos_id : 0);
}

static double score_sequence_logprob(SilGpuState* gpu, const SilBpe* bpe, const char* text, float* logits, int32_t V) {
    int32_t toks[256];
    toks[0] = eval_bos_id(bpe);
    int32_t n = bpe_encode(bpe, text, strlen(text), toks + 1, 250);
    int32_t total = 1 + n;
    if (total < 2) return 0.0;

    gpu_state_reset_kv(gpu);
    double lp = 0.0;
    for (int32_t t = 0; t < total - 1; t++) {
        gpu_forward_token(gpu, toks[t], t, logits);
        lp += compute_logprob_and_ranks(logits, V, toks[t + 1], NULL, NULL);
    }
    return lp;
}

static double score_sequence_logprob_cpu(SilCpuState* cpu, const SilBpe* bpe, const char* text, float* logits, int32_t V) {
    int32_t toks[256];
    toks[0] = eval_bos_id(bpe);
    int32_t n = bpe_encode(bpe, text, strlen(text), toks + 1, 250);
    int32_t total = 1 + n;
    if (total < 2) return 0.0;

    cpu_state_reset_kv(cpu);
    double lp = 0.0;
    for (int32_t t = 0; t < total - 1; t++) {
        cpu_forward_token(cpu, toks[t], t, logits);
        lp += compute_logprob_and_ranks(logits, V, toks[t + 1], NULL, NULL);
    }
    return lp;
}

typedef struct { const char* good; const char* bad; } GrammarPair;
typedef struct { const char* ctx; const char* good; const char* bad; } ClozeItem;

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
        double lg = gpu ? score_sequence_logprob(gpu, bpe, gp[i].good, logits, V)
                        : score_sequence_logprob_cpu(cpu, bpe, gp[i].good, logits, V);
        double lb = gpu ? score_sequence_logprob(gpu, bpe, gp[i].bad, logits, V)
                        : score_sequence_logprob_cpu(cpu, bpe, gp[i].bad, logits, V);
        if (lg > lb) ok++;
    }
    char buf_g[384], buf_b[384];
    for (int i = 0; i < n_ci; i++) {
        snprintf(buf_g, sizeof(buf_g), "%s%s", ci[i].ctx, ci[i].good);
        snprintf(buf_b, sizeof(buf_b), "%s%s", ci[i].ctx, ci[i].bad);
        double lg = gpu ? score_sequence_logprob(gpu, bpe, buf_g, logits, V)
                        : score_sequence_logprob_cpu(cpu, bpe, buf_g, logits, V);
        double lb = gpu ? score_sequence_logprob(gpu, bpe, buf_b, logits, V)
                        : score_sequence_logprob_cpu(cpu, bpe, buf_b, logits, V);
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
                    float lp = compute_logprob_and_ranks(logits + (size_t)j * V, V, tgt, &t1, &t5);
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
                float lp = compute_logprob_and_ranks(logits, V, tgt, &t1, &t5);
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
static double score_sequence_logprob_d3d12(SilD3d12State* dg, const SilBpe* bpe, const char* text, float* logits, int32_t V) {
    int32_t toks[256];
    toks[0] = eval_bos_id(bpe);
    int32_t n = bpe_encode(bpe, text, strlen(text), toks + 1, 250);
    int32_t total = 1 + n;
    if (total < 2) return 0.0;

    d3d12_state_reset_kv(dg);
    double lp = 0.0;
    int32_t off = 0;
    while (off < total - 1) {
        int32_t k = (total - 1) - off;
        if (k > 8) k = 8;
        d3d12_forward_batch_tokens(dg, toks + off, k, off, logits);
        for (int32_t j = 0; j < k; j++) {
            lp += compute_logprob_and_ranks(logits + (size_t)j * (size_t)V, V, toks[off + j + 1], NULL, NULL);
        }
        off += k;
    }
    return lp;
}

static int eval_pairs_suite_d3d12(SilD3d12State* dg, const SilBpe* bpe,
                                  const GrammarPair* gp, int n_gp,
                                  const ClozeItem* ci, int n_ci,
                                  float* logits, int32_t V) {
    int ok = 0;
    for (int i = 0; i < n_gp; i++) {
        double lg = score_sequence_logprob_d3d12(dg, bpe, gp[i].good, logits, V);
        double lb = score_sequence_logprob_d3d12(dg, bpe, gp[i].bad, logits, V);
        if (lg > lb) ok++;
    }
    char buf_g[384], buf_b[384];
    for (int i = 0; i < n_ci; i++) {
        snprintf(buf_g, sizeof(buf_g), "%s%s", ci[i].ctx, ci[i].good);
        snprintf(buf_b, sizeof(buf_b), "%s%s", ci[i].ctx, ci[i].bad);
        double lg = score_sequence_logprob_d3d12(dg, bpe, buf_g, logits, V);
        double lb = score_sequence_logprob_d3d12(dg, bpe, buf_b, logits, V);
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
                    float lp = compute_logprob_and_ranks(logits + (size_t)j * (size_t)V, V, tgt, &t1, &t5);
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
                    float lp = compute_logprob_and_conf(logits + (size_t)j * V, V, tgt, &t1, &pmax);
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
                    float lp = compute_logprob_and_conf(logits + (size_t)j * V, V, tgt, &t1, &pmax);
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
                float lp = compute_logprob_and_conf(logits, V, tgt, &t1, &pmax);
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
            sum_nll -= (double)compute_logprob_and_ranks(logits, V, seq[t + 1], NULL, NULL);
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

static int eval_read_line_dyn(FILE* f, char** buf, size_t* cap, size_t* out_len) {
    if (!*buf || *cap == 0) {
        *cap = 4096u;
        *buf = (char*)malloc(*cap);
        if (!*buf) return -1;
    }
    size_t len = 0;
    int ch = 0;
    while ((ch = fgetc(f)) != EOF) {
        if (ch == '\n') break;
        if (ch == '\r') continue;
        if (len + 2u >= *cap) {
            size_t ncap = (*cap) * 2u;
            char* nb = (char*)realloc(*buf, ncap);
            if (!nb) return -1;
            *buf = nb;
            *cap = ncap;
        }
        (*buf)[len++] = (char)ch;
    }
    if (ch == EOF && len == 0) return 0;
    (*buf)[len] = '\0';
    if (out_len) *out_len = len;
    return 1;
}

static size_t eval_unescape_tsv(const char* src, size_t slen, char* dst, size_t dst_cap) {
    size_t j = 0;
    for (size_t i = 0; i < slen && j + 1u < dst_cap; i++) {
        if (src[i] == '\\' && i + 1u < slen) {
            char nxt = src[i + 1u];
            if (nxt == 'n')      { dst[j++] = '\n'; i++; }
            else if (nxt == 't') { dst[j++] = '\t'; i++; }
            else if (nxt == 'r') { dst[j++] = '\r'; i++; }
            else if (nxt == '\\'){ dst[j++] = '\\'; i++; }
            else                 { dst[j++] = src[i]; }
        } else {
            dst[j++] = src[i];
        }
    }
    if (dst_cap > 0) dst[j] = '\0';
    return j;
}

static void eval_write_escaped_tsv(FILE* f, const char* s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\\')      fputs("\\\\", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else                fputc((int)c, f);
    }
}

typedef struct {
    int32_t id;
    float   p;
} EvalSampleCand;

static int eval_cmp_cand_desc(const void* a, const void* b) {
    float pa = ((const EvalSampleCand*)a)->p;
    float pb = ((const EvalSampleCand*)b)->p;
    return (pb > pa) - (pb < pa);
}

static int32_t eval_sample_logits(float* logits, int32_t V, float temp, float top_p, float min_p,
                                  float rep_pen, const int32_t* history, int hist_len, uint32_t* rng) {
    if (rep_pen > 1.0001f && history && hist_len > 0) {
        int start = (hist_len > 64) ? (hist_len - 64) : 0;
        for (int i = start; i < hist_len; i++) {
            int32_t t = history[i];
            if (t < 0 || t >= V) continue;
            int dup = 0;
            for (int j = start; j < i; j++) {
                if (history[j] == t) { dup = 1; break; }
            }
            if (!dup) {
                logits[t] = (logits[t] > 0.0f) ? (logits[t] / rep_pen) : (logits[t] * rep_pen);
            }
        }
    }
    if (temp <= 1e-5f) {
        int32_t bi = 0;
        float bv = logits[0];
        for (int32_t i = 1; i < V; i++) {
            if (logits[i] > bv) { bv = logits[i]; bi = i; }
        }
        return bi;
    }
    float mx = logits[0];
    for (int32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    float* probs = (float*)malloc((size_t)V * sizeof(float));
    EvalSampleCand* cands = (EvalSampleCand*)malloc((size_t)V * sizeof(EvalSampleCand));
    if (!probs || !cands) {
        free(probs);
        free(cands);
        int32_t bi = 0;
        float bv = logits[0];
        for (int32_t i = 1; i < V; i++) if (logits[i] > bv) { bv = logits[i]; bi = i; }
        return bi;
    }
    double sum = 0.0;
    float max_p = 0.0f;
    for (int32_t i = 0; i < V; i++) {
        float p = expf((logits[i] - mx) / temp);
        probs[i] = p;
        sum += (double)p;
        if (p > max_p) max_p = p;
    }
    float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
    float eff_min_p = (min_p > 0.0f) ? ((min_p > 0.99f) ? 0.99f : min_p) : 1e-4f;
    float p_thresh = (max_p * inv_sum) * eff_min_p;
    int nc = 0;
    for (int32_t i = 0; i < V; i++) {
        float pn = probs[i] * inv_sum;
        if (pn >= p_thresh || i == 0) {
            cands[nc].id = i;
            cands[nc].p = pn;
            nc++;
        }
    }
    qsort(cands, (size_t)nc, sizeof(EvalSampleCand), eval_cmp_cand_desc);
    float limit = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    double kept_sum = 0.0;
    int kept = 0;
    for (int i = 0; i < nc; i++) {
        kept_sum += (double)cands[i].p;
        kept++;
        if (kept >= 1 && (float)kept_sum >= limit) break;
    }
    *rng ^= *rng << 13;
    *rng ^= *rng >> 17;
    *rng ^= *rng << 5;
    double r = ((double)(*rng & 0xFFFFFFu) / (double)0x1000000u) * kept_sum;
    double cdf = 0.0;
    int32_t sel = cands[kept - 1].id;
    for (int i = 0; i < kept; i++) {
        cdf += (double)cands[i].p;
        if (cdf >= r) { sel = cands[i].id; break; }
    }
    free(cands);
    free(probs);
    return sel;
}

static char* eval_format_chat_prompt(const SilBpe* bpe, const char* prompt) {
    size_t fl = strlen(prompt) + 160u;
    char* buf = (char*)malloc(fl);
    if (!buf) return NULL;
    int32_t cs = bpe ? bpe->chat_style : BPE_CHAT_SHALE;
    if (cs == BPE_CHAT_CHATML) {
        snprintf(buf, fl,
                 "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n"
                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
    } else if (cs == BPE_CHAT_ZEPHYR) {
        snprintf(buf, fl,
                 "<|system|>\nYou are a helpful assistant.</s>\n"
                 "<|user|>\n%s</s>\n<|assistant|>\n", prompt);
    } else {
        snprintf(buf, fl, "User: %s\nAssistant: ", prompt);
    }
    return buf;
}

int eval_score_mc_tsv(const char* model_path, const char* bpe_path,
                      const char* in_tsv_path, const char* out_tsv_path,
                      const char* backend_name, int num_threads,
                      int max_items, int ctx_override) {
    double t0 = sil_now_sec();
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[SCORE-MC] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (ctx_override >= 64 && ctx_override <= 8192) {
        m->cfg.max_seq_len = ctx_override;
    }
    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
    int nt = (num_threads > 0) ? num_threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, 0, SIL_KV_FP32, "kernels");
    if (!eng) {
        fprintf(stderr, "[SCORE-MC] Failed to create backend '%s'\n", be);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }
    FILE* fin = fopen(in_tsv_path, "rb");
    FILE* fout = fopen(out_tsv_path, "wb");
    if (!fin || !fout) {
        fprintf(stderr, "[SCORE-MC] Cannot open input/output TSV: %s -> %s\n", in_tsv_path, out_tsv_path);
        if (fin) fclose(fin);
        if (fout) fclose(fout);
        sil_engine_free(eng);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    int32_t V = m->cfg.vocab_size;
    int32_t max_seq = m->cfg.max_seq_len;
    int32_t tok_cap = max_seq + 512;
    int32_t bos = eval_bos_id(bpe);
    float* logits = (float*)malloc((size_t)V * sizeof(float));
    float* shared_logits = (float*)malloc((size_t)V * sizeof(float));
    int32_t* ptoks = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    int32_t* c_ftoks[8];
    for (int c = 0; c < 8; c++) c_ftoks[c] = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    char* line = NULL;
    size_t line_cap = 0, line_len = 0;
    size_t txt_cap = 65536u;
    char* prompt_buf = (char*)malloc(txt_cap);
    char* choice_buf = (char*)malloc(txt_cap);
    char* full_buf = (char*)malloc(txt_cap * 2u);

    int total = 0, ok_raw = 0, ok_norm = 0;
    for (;;) {
        if (max_items > 0 && total >= max_items) break;
        int rc = eval_read_line_dyn(fin, &line, &line_cap, &line_len);
        if (rc <= 0) break;
        if (line_len == 0) continue;

        /* Split up to 11 tab fields: id, gold_idx, prompt, choice0..choice7 */
        char* fields[11];
        size_t flens[11];
        int nflds = 0;
        char* p = line;
        while (nflds < 11) {
            char* tab = strchr(p, '\t');
            fields[nflds] = p;
            if (!tab) {
                flens[nflds] = strlen(p);
                nflds++;
                break;
            }
            flens[nflds] = (size_t)(tab - p);
            *tab = '\0';
            nflds++;
            p = tab + 1;
        }
        if (nflds < 5) continue;
        int gold_idx = atoi(fields[1]);
        int n_choices = nflds - 3;
        if (n_choices > 8) n_choices = 8;

        size_t plen_raw = eval_unescape_tsv(fields[2], flens[2], prompt_buf, txt_cap);
        ptoks[0] = bos;
        int32_t np = 1 + bpe_encode(bpe, prompt_buf, plen_raw, ptoks + 1, tok_cap - 1);

        int32_t c_nf[8] = {0}, c_lcp[8] = {0};
        size_t c_clen[8] = {0};
        int any_overflow = 0;
        int32_t shared_pref = -1;
        for (int c = 0; c < n_choices; c++) {
            size_t clen_raw = eval_unescape_tsv(fields[3 + c], flens[3 + c], choice_buf, txt_cap);
            c_clen[c] = clen_raw;
            size_t full_len = plen_raw + clen_raw;
            if (full_len + 1u >= txt_cap * 2u) full_len = txt_cap * 2u - 2u;
            size_t copy_p = (plen_raw < full_len) ? plen_raw : full_len;
            size_t copy_c = full_len - copy_p;
            memcpy(full_buf, prompt_buf, copy_p);
            memcpy(full_buf + copy_p, choice_buf, copy_c);
            full_buf[full_len] = '\0';

            c_ftoks[c][0] = bos;
            int32_t nf = 1 + bpe_encode(bpe, full_buf, full_len, c_ftoks[c] + 1, tok_cap - 1);
            int32_t lcp = 0;
            int32_t min_n = (np < nf) ? np : nf;
            while (lcp < min_n && ptoks[lcp] == c_ftoks[c][lcp]) lcp++;
            if (lcp < 1) lcp = 1;
            if (lcp >= nf) lcp = (nf > 1) ? (nf - 1) : 1;

            if (nf > max_seq) {
                any_overflow = 1;
                int32_t drop = nf - max_seq;
                memmove(c_ftoks[c], c_ftoks[c] + drop, (size_t)max_seq * sizeof(int32_t));
                nf = max_seq;
                lcp = (lcp > drop) ? (lcp - drop) : 1;
                if (lcp >= nf) lcp = (nf > 1) ? (nf - 1) : 1;
            }
            c_nf[c] = nf;
            c_lcp[c] = lcp;
            int32_t sp = lcp - 1;
            if (shared_pref < 0 || sp < shared_pref) shared_pref = sp;
        }

        /* Shared-prompt KV prefix rewind + cached last-token logits (prefills prompt once/item!) */
        int use_shared = (!any_overflow && shared_pref >= 0 && shared_logits != NULL);
        if (use_shared) {
            sil_engine_reset_kv(eng);
            if (shared_pref > 0) {
                sil_engine_prefill(eng, ptoks, shared_pref, 0);
            }
            sil_engine_forward_token(eng, ptoks[shared_pref], shared_pref, shared_logits);
        }

        double raw_sc[8];
        double norm_sc[8];
        int pred_raw = 0, pred_norm = 0;
        for (int c = 0; c < n_choices; c++) {
            int32_t nf = c_nf[c];
            int32_t lcp = c_lcp[c];
            const int32_t* ftoks = c_ftoks[c];
            size_t clen_raw = c_clen[c];
            double sum_lp = 0.0;
            if (nf >= 2) {
                if (use_shared) {
                    int32_t start_pos = shared_pref;
                    if (lcp - 1 == shared_pref) {
                        sum_lp += (double)compute_logprob_and_ranks(shared_logits, V, ftoks[shared_pref + 1], NULL, NULL);
                        start_pos = shared_pref + 1;
                    }
                    for (int32_t pos = start_pos; pos < nf - 1; pos++) {
                        sil_engine_forward_token(eng, ftoks[pos], pos, logits);
                        if (pos >= lcp - 1) {
                            sum_lp += (double)compute_logprob_and_ranks(logits, V, ftoks[pos + 1], NULL, NULL);
                        }
                    }
                } else {
                    sil_engine_reset_kv(eng);
                    if (lcp > 1) sil_engine_prefill(eng, ftoks, lcp - 1, 0);
                    for (int32_t pos = lcp - 1; pos < nf - 1; pos++) {
                        sil_engine_forward_token(eng, ftoks[pos], pos, logits);
                        sum_lp += (double)compute_logprob_and_ranks(logits, V, ftoks[pos + 1], NULL, NULL);
                    }
                }
            }
            raw_sc[c] = sum_lp;
            norm_sc[c] = sum_lp / (double)((clen_raw > 0u) ? clen_raw : 1u);
            if (raw_sc[c] > raw_sc[pred_raw]) pred_raw = c;
            if (norm_sc[c] > norm_sc[pred_norm]) pred_norm = c;
        }

        if (pred_raw == gold_idx) ok_raw++;
        if (pred_norm == gold_idx) ok_norm++;
        total++;

        fprintf(fout, "%s\t%d\t%d\t%d\t", fields[0], gold_idx, pred_raw, pred_norm);
        for (int c = 0; c < n_choices; c++) {
            fprintf(fout, "%s%.6f", c ? "," : "", raw_sc[c]);
        }
        fputc('\t', fout);
        for (int c = 0; c < n_choices; c++) {
            fprintf(fout, "%s%.6f", c ? "," : "", norm_sc[c]);
        }
        fputc('\n', fout);
        fflush(fout);
    }

    double dt = sil_now_sec() - t0;
    printf("[SCORE-MC] N=%d | acc_raw=%.2f%% (%d/%d) | acc_norm=%.2f%% (%d/%d) | backend=%s | threads=%d | elapsed=%.2fs\n",
           total,
           total > 0 ? (100.0 * (double)ok_raw / (double)total) : 0.0, ok_raw, total,
           total > 0 ? (100.0 * (double)ok_norm / (double)total) : 0.0, ok_norm, total,
           sil_engine_name(eng), nt, dt);
    fflush(stdout);

    free(full_buf); free(choice_buf); free(prompt_buf); free(line);
    for (int c = 0; c < 8; c++) free(c_ftoks[c]);
    free(ptoks); free(shared_logits); free(logits);
    fclose(fout); fclose(fin);
    sil_engine_free(eng);
    bpe_free(bpe);
    sil_model_free(m);
    return 0;
}

static int eval_gen_batch_run_file(const SilModel* m, const SilBpe* bpe, SilEngine* eng,
                                   const char* in_tsv_path, const char* out_tsv_path,
                                   int max_new, int n_samples, float temp, float top_p,
                                   float min_p, float rep_pen, uint32_t seed,
                                   int chat_fmt, const char* const* stops, int n_stops,
                                   int* out_n_prompts, unsigned long long* out_gen_toks) {
    FILE* fin = fopen(in_tsv_path, "rb");
    FILE* fout = fopen(out_tsv_path, "wb");
    if (!fin || !fout) {
        fprintf(stderr, "[GEN-BATCH] Cannot open input/output TSV: %s -> %s\n", in_tsv_path, out_tsv_path);
        if (fin) fclose(fin);
        if (fout) fclose(fout);
        return 1;
    }

    int32_t V = m->cfg.vocab_size;
    int32_t max_seq = m->cfg.max_seq_len;
    int32_t tok_cap = max_seq + 512;
    int32_t bos = eval_bos_id(bpe);
    int use_gpu_burst_sample = (sil_engine_can_burst_sample(eng) &&
                                fabsf(rep_pen - 1.0f) < 1e-6f &&
                                (temp <= 1e-5f || min_p > 0.0f || top_p >= 0.999f));
    int use_gpu_burst_batch = (use_gpu_burst_sample && sil_engine_can_burst_batch(eng));
    int need_logits = (!use_gpu_burst_sample && (temp > 1e-5f || rep_pen > 1.0001f));
    float* logits = need_logits ? (float*)malloc((size_t)V * sizeof(float)) : NULL;
    float* first_logits = (logits && n_samples > 1) ? (float*)malloc((size_t)V * sizeof(float)) : NULL;
    int32_t* ptoks = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    int32_t* history = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    char* line = NULL;
    size_t line_cap = 0, line_len = 0;
    size_t txt_cap = 65536u;
    size_t out_cap = 32768u;
    char* prompt_buf = (char*)malloc(txt_cap);
    char* out_buf = (char*)malloc(out_cap);
    char* b_out_bufs[8] = {0};
    if (use_gpu_burst_batch && n_samples > 1) {
        int alloc_ok = 1;
        for (int s = 0; s < 8; s++) {
            b_out_bufs[s] = (char*)malloc(out_cap);
            if (!b_out_bufs[s]) alloc_ok = 0;
        }
        if (!alloc_ok) {
            for (int s = 0; s < 8; s++) { free(b_out_bufs[s]); b_out_bufs[s] = NULL; }
            use_gpu_burst_batch = 0;
        }
    }

    int n_prompts = 0;
    unsigned long long total_gen_toks = 0ULL;
    const char* chat_stops[4] = {
        (bpe->chat_style == BPE_CHAT_ZEPHYR) ? "\n<|user|>" : "\nUser:",
        "<|endoftext|>",
        "<|im_end|>",
        "\n<|im_start|>"
    };

    for (;;) {
        int rc = eval_read_line_dyn(fin, &line, &line_cap, &line_len);
        if (rc <= 0) break;
        if (line_len == 0) continue;
        char* tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        const char* item_id = line;
        const char* p_esc = tab + 1;
        size_t esc_len = strlen(p_esc);
        if (esc_len + 1u > txt_cap) {
            size_t new_cap = esc_len + 1024u;
            char* nb = (char*)realloc(prompt_buf, new_cap);
            if (!nb) {
                fprintf(stderr, "[GEN-BATCH] OOM growing prompt_buf to %zu\n", new_cap);
                break;
            }
            prompt_buf = nb;
            txt_cap = new_cap;
        }
        size_t plen_raw = eval_unescape_tsv(p_esc, esc_len, prompt_buf, txt_cap);

        char* fmt = chat_fmt ? eval_format_chat_prompt(bpe, prompt_buf) : NULL;
        const char* use_p = fmt ? fmt : prompt_buf;
        size_t use_len = fmt ? strlen(fmt) : plen_raw;

        int use_bos = (bpe->add_bos && bpe->bos_id >= 0);
        int32_t off = use_bos ? 1 : 0;
        if (use_bos) ptoks[0] = bos;
        int32_t n_enc = bpe_encode(bpe, use_p, use_len, ptoks + off, tok_cap - off);
        int32_t plen = off + n_enc;
        if (plen < 1) { ptoks[0] = bos; plen = 1; }
        if (plen >= max_seq - 16) {
            int32_t keep = (max_seq > 32) ? (max_seq - 16) : 16;
            if (keep > plen) keep = plen;
            memmove(ptoks, ptoks + (plen - keep), (size_t)keep * sizeof(int32_t));
            plen = keep;
        }
        if (fmt) free(fmt);

        /* Shared-prefix KV prefill + cached first-token logits (prefills prompt once for all n_samples!) */
        int32_t n_pre = plen - 1;
        sil_engine_reset_kv(eng);
        if (n_pre > 0) sil_engine_prefill(eng, ptoks, n_pre, 0);
        int use_first_cache = (first_logits != NULL && n_samples > 1);
        if (use_first_cache) {
            sil_engine_forward_token(eng, ptoks[n_pre], n_pre, first_logits);
        }

        int k_done = 0;
        if (n_samples > 1 && use_gpu_burst_batch) {
            for (int k0 = 0; k0 < n_samples; ) {
                int B = n_samples - k0;
                if (B > 8) B = 8;
                int32_t b_tok[8];
                size_t b_out_len[8];
                int b_gen[8];
                int b_stopped[8];
                for (int s = 0; s < B; s++) {
                    b_tok[s] = ptoks[n_pre];
                    b_out_len[s] = 0;
                    b_out_bufs[s][0] = '\0';
                    b_gen[s] = 0;
                    b_stopped[s] = 0;
                }
                uint32_t grp_rng = seed
                    ? (seed ^ ((uint32_t)(n_prompts * 2654435761u) + (uint32_t)(k0 * 40503u)))
                    : (1337u ^ ((uint32_t)(n_prompts * 2654435761u) + (uint32_t)(k0 * 40503u)));
                if (grp_rng == 0u) grp_rng = 1u;
                int32_t pos = n_pre;
                int batch_ok = 1;
                for (int step = 0; step < max_new && pos < max_seq - 1; ) {
                    int any_active = 0;
                    for (int s = 0; s < B; s++) if (!b_stopped[s]) { any_active = 1; break; }
                    if (!any_active) break;
                    int chunk = max_new - step;
                    if (chunk > 32) chunk = 32;
                    if (pos + chunk > max_seq - 1) chunk = max_seq - 1 - pos;
                    if (chunk <= 0) break;
                    grp_rng ^= grp_rng << 13; grp_rng ^= grp_rng >> 17; grp_rng ^= grp_rng << 5;
                    int32_t btoks[32 * 8];
                    int brc = sil_engine_forward_burst_batch(eng, b_tok, pos, B, chunk,
                                                             (step == 0) ? 1 : 0,
                                                             temp, min_p, grp_rng, btoks);
                    if (brc != 0) {
                        use_gpu_burst_batch = 0;
                        batch_ok = 0;
                        break;
                    }
                    for (int bi = 0; bi < chunk; bi++) {
                        for (int s = 0; s < B; s++) {
                            if (b_stopped[s]) continue;
                            int32_t next = btoks[bi * B + s];
                            b_gen[s]++;
                            if (bpe_is_stop(bpe, next)) { b_stopped[s] = 1; continue; }
                            int32_t piece_len = 0;
                            const char* piece = bpe_decode_token(bpe, next, &piece_len);
                            if (piece && piece_len > 0) {
                                size_t avail = out_cap - 1u - b_out_len[s];
                                size_t cp = ((size_t)piece_len < avail) ? (size_t)piece_len : avail;
                                if (cp > 0) {
                                    memcpy(b_out_bufs[s] + b_out_len[s], piece, cp);
                                    b_out_len[s] += cp;
                                    b_out_bufs[s][b_out_len[s]] = '\0';
                                }
                                const char* hit = NULL;
                                if (chat_fmt) {
                                    for (int st = 0; st < 4; st++) {
                                        const char* h = strstr(b_out_bufs[s], chat_stops[st]);
                                        if (h && (!hit || h < hit)) hit = h;
                                    }
                                }
                                if (stops && n_stops > 0) {
                                    for (int st = 0; st < n_stops; st++) {
                                        if (!stops[st] || !stops[st][0]) continue;
                                        const char* h = strstr(b_out_bufs[s], stops[st]);
                                        if (h && (!hit || h < hit)) hit = h;
                                    }
                                }
                                if (hit) {
                                    b_out_len[s] = (size_t)(hit - b_out_bufs[s]);
                                    b_out_bufs[s][b_out_len[s]] = '\0';
                                    b_stopped[s] = 1;
                                    continue;
                                }
                            }
                            b_tok[s] = next;
                        }
                    }
                    pos += chunk;
                    step += chunk;
                }
                if (!batch_ok) break;
                for (int s = 0; s < B; s++) {
                    total_gen_toks += (unsigned long long)b_gen[s];
                    fprintf(fout, "%s\t%d\t%d\t", item_id, k0 + s, b_gen[s]);
                    eval_write_escaped_tsv(fout, b_out_bufs[s], b_out_len[s]);
                    fputc('\n', fout);
                }
                fflush(fout);
                k0 += B;
                k_done = k0;
            }
        }

        for (int k = k_done; k < n_samples; k++) {
            uint32_t rng = seed ? (seed ^ ((uint32_t)(n_prompts * 2654435761u) + (uint32_t)(k * 40503u)))
                                : (1337u ^ ((uint32_t)(n_prompts * 2654435761u) + (uint32_t)(k * 40503u)));
            if (rng == 0u) rng = 1u;

            if (n_samples > 1 && !use_first_cache && !use_gpu_burst_sample) {
                /* Greedy multi-sample fallback (uncommon): keep KV consistent */
                sil_engine_reset_kv(eng);
                if (n_pre > 0) sil_engine_prefill(eng, ptoks, n_pre, 0);
            }
            int hist_len = 0;
            for (int32_t i = 0; i < plen && hist_len < tok_cap; i++) history[hist_len++] = ptoks[i];
            int32_t pos = n_pre;
            int32_t tok = ptoks[n_pre];

            size_t out_len = 0;
            out_buf[0] = '\0';
            int gen = 0;
            int can_burst = (!logits && (use_gpu_burst_sample || sil_engine_can_burst(eng)));
            for (int step = 0; step < max_new && pos < max_seq - 1; ) {
                int stopped = 0;
                if (can_burst) {
                    int chunk = max_new - step;
                    if (chunk > 32) chunk = 32;
                    if (pos + chunk > max_seq - 1) chunk = max_seq - 1 - pos;
                    int32_t btoks[32];
                    int brc = -1;
                    if (chunk > 0) {
                        if (use_gpu_burst_sample) {
                            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                            brc = sil_engine_forward_burst_sample(eng, tok, pos, chunk, temp, min_p, rng, btoks);
                        } else {
                            brc = sil_engine_forward_burst(eng, tok, pos, chunk, btoks);
                        }
                    }
                    if (brc == 0) {
                        for (int bi = 0; bi < chunk; bi++) {
                            int32_t next = btoks[bi];
                            if (hist_len < tok_cap) history[hist_len++] = next;
                            pos++; step++; gen++;
                            if (bpe_is_stop(bpe, next)) { stopped = 1; break; }
                            int32_t piece_len = 0;
                            const char* piece = bpe_decode_token(bpe, next, &piece_len);
                            if (piece && piece_len > 0) {
                                size_t avail = out_cap - 1u - out_len;
                                size_t cp = ((size_t)piece_len < avail) ? (size_t)piece_len : avail;
                                if (cp > 0) {
                                    memcpy(out_buf + out_len, piece, cp);
                                    out_len += cp;
                                    out_buf[out_len] = '\0';
                                }
                                const char* hit = NULL;
                                if (chat_fmt) {
                                    for (int s = 0; s < 4; s++) {
                                        const char* h = strstr(out_buf, chat_stops[s]);
                                        if (h && (!hit || h < hit)) hit = h;
                                    }
                                }
                                if (stops && n_stops > 0) {
                                    for (int s = 0; s < n_stops; s++) {
                                        if (!stops[s] || !stops[s][0]) continue;
                                        const char* h = strstr(out_buf, stops[s]);
                                        if (h && (!hit || h < hit)) hit = h;
                                    }
                                }
                                if (hit) {
                                    out_len = (size_t)(hit - out_buf);
                                    out_buf[out_len] = '\0';
                                    stopped = 1;
                                    break;
                                }
                            }
                            tok = next;
                        }
                        if (stopped) break;
                        continue;
                    }
                    can_burst = 0;
                }
                int32_t next;
                if (step == 0 && use_first_cache) {
                    memcpy(logits, first_logits, (size_t)V * sizeof(float));
                    next = eval_sample_logits(logits, V, temp, top_p, min_p, rep_pen, history, hist_len, &rng);
                } else {
                    next = sil_engine_forward_token(eng, tok, pos, logits);
                    if (logits) {
                        next = eval_sample_logits(logits, V, temp, top_p, min_p, rep_pen, history, hist_len, &rng);
                    }
                }
                if (hist_len < tok_cap) history[hist_len++] = next;
                pos++; step++; gen++;
                if (bpe_is_stop(bpe, next)) break;
                int32_t piece_len = 0;
                const char* piece = bpe_decode_token(bpe, next, &piece_len);
                if (piece && piece_len > 0) {
                    size_t avail = out_cap - 1u - out_len;
                    size_t cp = ((size_t)piece_len < avail) ? (size_t)piece_len : avail;
                    if (cp > 0) {
                        memcpy(out_buf + out_len, piece, cp);
                        out_len += cp;
                        out_buf[out_len] = '\0';
                    }
                    const char* hit = NULL;
                    if (chat_fmt) {
                        for (int s = 0; s < 4; s++) {
                            const char* h = strstr(out_buf, chat_stops[s]);
                            if (h && (!hit || h < hit)) hit = h;
                        }
                    }
                    if (stops && n_stops > 0) {
                        for (int s = 0; s < n_stops; s++) {
                            if (!stops[s] || !stops[s][0]) continue;
                            const char* h = strstr(out_buf, stops[s]);
                            if (h && (!hit || h < hit)) hit = h;
                        }
                    }
                    if (hit) {
                        out_len = (size_t)(hit - out_buf);
                        out_buf[out_len] = '\0';
                        break;
                    }
                }
                tok = next;
            }
            total_gen_toks += (unsigned long long)gen;
            fprintf(fout, "%s\t%d\t%d\t", item_id, k, gen);
            eval_write_escaped_tsv(fout, out_buf, out_len);
            fputc('\n', fout);
            fflush(fout);
        }
        n_prompts++;
    }

    for (int s = 0; s < 8; s++) free(b_out_bufs[s]);
    free(out_buf); free(prompt_buf); free(line);
    free(history); free(ptoks); free(first_logits); free(logits);
    fclose(fout); fclose(fin);
    if (out_n_prompts) *out_n_prompts = n_prompts;
    if (out_gen_toks) *out_gen_toks = total_gen_toks;
    return 0;
}

int eval_gen_batch_tsv(const char* model_path, const char* bpe_path,
                       const char* in_tsv_path, const char* out_tsv_path,
                       const char* backend_name, int num_threads,
                       int max_new, int n_samples, float temp, float top_p,
                       float min_p, float rep_pen, uint32_t seed,
                       int chat_fmt, int ctx_override,
                       const char* const* stops, int n_stops) {
    double t0 = sil_now_sec();
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[GEN-BATCH] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (ctx_override >= 64 && ctx_override <= 8192) {
        m->cfg.max_seq_len = ctx_override;
    }
    if (max_new < 1) max_new = 128;
    if (n_samples < 1) n_samples = 1;
    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
    int nt = (num_threads > 0) ? num_threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, 0, SIL_KV_FP32, "kernels");
    if (!eng) {
        fprintf(stderr, "[GEN-BATCH] Failed to create backend '%s'\n", be);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    int n_prompts = 0;
    unsigned long long total_gen_toks = 0ULL;
    int rc = eval_gen_batch_run_file(m, bpe, eng, in_tsv_path, out_tsv_path,
                                     max_new, n_samples, temp, top_p, min_p, rep_pen,
                                     seed, chat_fmt, stops, n_stops,
                                     &n_prompts, &total_gen_toks);
    double dt = sil_now_sec() - t0;
    if (rc == 0) {
        printf("[GEN-BATCH] prompts=%d | samples=%d | gen_toks=%llu | %.2f tok/s | backend=%s | threads=%d | elapsed=%.2fs\n",
               n_prompts, n_samples, total_gen_toks,
               (double)total_gen_toks / (dt > 1e-6 ? dt : 1e-6),
               sil_engine_name(eng), nt, dt);
        fflush(stdout);
    }

    sil_engine_free(eng);
    bpe_free(bpe);
    sil_model_free(m);
    return rc;
}

int eval_gen_batch_server(const char* model_path, const char* bpe_path,
                          const char* backend_name, int num_threads,
                          int max_new, int n_samples, float temp, float top_p,
                          float min_p, float rep_pen, uint32_t seed,
                          int chat_fmt, int ctx_override,
                          const char* const* stops, int n_stops) {
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[GEN-SERVER] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (ctx_override >= 64 && ctx_override <= 8192) {
        m->cfg.max_seq_len = ctx_override;
    }
    if (max_new < 1) max_new = 128;
    if (n_samples < 1) n_samples = 1;
    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
    int nt = (num_threads > 0) ? num_threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, 0, SIL_KV_FP32, "kernels");
    if (!eng) {
        fprintf(stderr, "[GEN-SERVER] Failed to create backend '%s'\n", be);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    printf("READY\n");
    fflush(stdout);

    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (strcmp(line, "QUIT") == 0) break;

        char* tab1 = strchr(line, '\t');
        if (!tab1) {
            printf("ERR\n");
            fflush(stdout);
            continue;
        }
        *tab1 = '\0';
        const char* in_tsv = line;
        char* out_tsv = tab1 + 1;
        uint32_t req_seed = seed;
        char* tab2 = strchr(out_tsv, '\t');
        if (tab2) {
            *tab2 = '\0';
            req_seed = (uint32_t)strtoul(tab2 + 1, NULL, 10);
        }

        int n_prompts = 0;
        unsigned long long total_gen_toks = 0ULL;
        int rc = eval_gen_batch_run_file(m, bpe, eng, in_tsv, out_tsv,
                                         max_new, n_samples, temp, top_p, min_p, rep_pen,
                                         req_seed, chat_fmt, stops, n_stops,
                                         &n_prompts, &total_gen_toks);
        if (rc == 0) {
            printf("OK %d %llu\n", n_prompts, total_gen_toks);
        } else {
            printf("ERR\n");
        }
        fflush(stdout);
    }

    sil_engine_free(eng);
    bpe_free(bpe);
    sil_model_free(m);
    return 0;
}

/* ---- Fine-Grained Sparse MoE Inspector (--inspect-moe) & Clone-and-Split ---- */

#define MOE_INS_MAX_CATS   32
#define MOE_INS_TOP_TOKS   6
#define MOE_INS_MAX_DOCS   256

typedef struct {
    int32_t tok_id;
    float   score;
} MoeTopTok;

typedef struct {
    char     name[64];
    int32_t* toks;
    int32_t  n_toks;
    int32_t  cap_toks;
    int32_t* doc_off;
    int32_t* doc_len;
    int32_t  n_docs;
    int32_t  cap_docs;
    double   nll_sum;
    uint64_t eval_toks;
    uint64_t eval_bytes;
} MoeInsCat;

typedef struct {
    int32_t n_layers;
    int32_t n_experts;
    int32_t top_k;
    int32_t n_cats;
    int32_t cur_cat;
    int32_t prev_moe_layer;
    int32_t prev_top1;
    uint64_t* freq;         /* [L][E][C] */
    double*   ramp_sum;     /* [L][E][C] */
    double*   act_sum;      /* [L][E] */
    uint64_t* act_cnt;      /* [L][E] */
    double*   ent_sum;      /* [L] */
    uint64_t* route_toks;   /* [L] */
    uint64_t* coact;        /* [L][E][E] */
    double*   peep_cos_sum; /* [L][E][E] */
    uint64_t* markov;       /* [L][E_prev][E_cur] */
    MoeTopTok* top_toks;    /* [L][E][MOE_INS_TOP_TOKS] */
} MoeInsStats;

static void moe_ins_on_route(const SilMoeRouteInfo* info, void* user) {
    MoeInsStats* s = (MoeInsStats*)user;
    if (!s || !info) return;
    int32_t l = info->layer;
    int32_t E = s->n_experts;
    int32_t C = s->n_cats;
    int32_t c = s->cur_cat;
    if (l < 0 || l >= s->n_layers || c < 0 || c >= C) return;

    s->ent_sum[l] += (double)info->router_entropy;
    s->route_toks[l]++;

    int32_t tk = info->top_k;
    if (tk > SIL_MOE_MAX_TOPK) tk = SIL_MOE_MAX_TOPK;
    for (int32_t j = 0; j < tk; j++) {
        int32_t e = info->top_idx[j];
        if (e < 0 || e >= E) continue;
        float w = info->top_w[j];
        float ramp = w * info->out_l2[j];
        s->freq[((size_t)l * E + e) * C + c]++;
        s->ramp_sum[((size_t)l * E + e) * C + c] += (double)ramp;
        s->act_sum[(size_t)l * E + e] += (double)info->active_frac[j];
        s->act_cnt[(size_t)l * E + e]++;

        MoeTopTok* tt = s->top_toks + ((size_t)l * E + e) * MOE_INS_TOP_TOKS;
        int dup = -1;
        int min_i = 0;
        for (int k = 0; k < MOE_INS_TOP_TOKS; k++) {
            if (tt[k].tok_id == info->token_id) { dup = k; break; }
            if (tt[k].score < tt[min_i].score) min_i = k;
        }
        if (dup >= 0) {
            if (ramp > tt[dup].score) tt[dup].score = ramp;
        } else if (ramp > tt[min_i].score) {
            tt[min_i].tok_id = info->token_id;
            tt[min_i].score = ramp;
        }
    }
    if (tk >= 2) {
        int32_t e0 = info->top_idx[0];
        int32_t e1 = info->top_idx[1];
        if (e0 >= 0 && e0 < E && e1 >= 0 && e1 < E) {
            size_t base = (size_t)l * E * E;
            s->coact[base + (size_t)e0 * E + e1]++;
            s->coact[base + (size_t)e1 * E + e0]++;
            s->peep_cos_sum[base + (size_t)e0 * E + e1] += (double)info->top2_cos;
            s->peep_cos_sum[base + (size_t)e1 * E + e0] += (double)info->top2_cos;
        }
    }
    if (tk >= 1) {
        int32_t top1 = info->top_idx[0];
        if (s->prev_moe_layer >= 0 && s->prev_top1 >= 0 && s->prev_top1 < E && top1 >= 0 && top1 < E && l > s->prev_moe_layer) {
            s->markov[((size_t)l * E + s->prev_top1) * E + top1]++;
        }
        s->prev_moe_layer = l;
        s->prev_top1 = top1;
    }
}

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

static void moe_run_reset(int use_avx2, void* eng) {
#if SIL_HAVE_X86_AVX2
    if (use_avx2) { avx2_state_reset_kv((SilAvx2State*)eng); return; }
#else
    (void)use_avx2;
#endif
    cpu_scalar_reset_kv((SilScalarState*)eng);
}

static void moe_run_set_obs(int use_avx2, void* eng, const SilMoeObserver* obs) {
#if SIL_HAVE_X86_AVX2
    if (use_avx2) { avx2_set_moe_observer((SilAvx2State*)eng, obs); return; }
#else
    (void)use_avx2;
#endif
    cpu_scalar_set_moe_observer((SilScalarState*)eng, obs);
}

static int32_t moe_run_fwd(int use_avx2, void* eng, int32_t tok, int32_t pos, float* out_logits) {
#if SIL_HAVE_X86_AVX2
    if (use_avx2) return avx2_forward_token((SilAvx2State*)eng, tok, pos, out_logits);
#else
    (void)use_avx2;
#endif
    return cpu_scalar_forward_token((SilScalarState*)eng, tok, pos, out_logits);
}

int eval_inspect_moe(const char* model_path, const char* bpe_path,
                     const char* probes_tsv_path, const char* out_json_path,
                     const char* backend_name, int num_threads,
                     int max_toks_per_cat, int do_knockout, int ko_toks_per_cat) {
    double t0 = sil_now_sec();
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[INSPECT-MOE] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (!(m->cfg.arch_flags & SIL_FLAG_MOE) || m->moe.n_experts <= 0) {
        fprintf(stderr, "[INSPECT-MOE] Model is not a Sparse MoE model (SIL_FLAG_MOE not set).\n");
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }
    FILE* fin = fopen(probes_tsv_path, "rb");
    if (!fin) {
        fprintf(stderr, "[INSPECT-MOE] Cannot open probes TSV: %s\n", probes_tsv_path);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    if (max_toks_per_cat <= 0) max_toks_per_cat = 1024;
    if (ko_toks_per_cat <= 0) ko_toks_per_cat = 64;
    int32_t win_max = (m->cfg.max_seq_len < 256) ? m->cfg.max_seq_len : 256;
    int32_t V = m->cfg.vocab_size;
    int32_t L = m->cfg.n_layers;
    int32_t E = m->moe.n_experts;
    int32_t bos = eval_bos_id(bpe);

    MoeInsCat* cats = (MoeInsCat*)calloc(MOE_INS_MAX_CATS, sizeof(MoeInsCat));
    int32_t n_cats = 0;
    char* line = NULL;
    size_t line_cap = 0, line_len = 0;
    size_t txt_cap = 65536u;
    char* txt_buf = (char*)malloc(txt_cap);
    int32_t* tok_tmp = (int32_t*)malloc((size_t)(win_max + 32) * sizeof(int32_t));

    while (eval_read_line_dyn(fin, &line, &line_cap, &line_len) > 0) {
        if (line_len == 0) continue;
        char* tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        const char* cname = line;
        const char* tesc = tab + 1;
        size_t tesc_len = strlen(tesc);
        if (tesc_len + 2u > txt_cap) {
            size_t nc = tesc_len + 64u;
            char* nb = (char*)realloc(txt_buf, nc);
            if (!nb) break;
            txt_buf = nb;
            txt_cap = nc;
        }
        size_t tlen = eval_unescape_tsv(tesc, tesc_len, txt_buf, txt_cap);
        if (tlen < 4) continue;

        int32_t ci = -1;
        for (int32_t i = 0; i < n_cats; i++) {
            if (strcmp(cats[i].name, cname) == 0) { ci = i; break; }
        }
        if (ci < 0) {
            if (n_cats >= MOE_INS_MAX_CATS) continue;
            ci = n_cats++;
            snprintf(cats[ci].name, sizeof(cats[ci].name), "%s", cname);
        }
        MoeInsCat* ct = &cats[ci];
        if (ct->n_toks >= max_toks_per_cat || ct->n_docs >= MOE_INS_MAX_DOCS) continue;

        int32_t rem = max_toks_per_cat - ct->n_toks;
        int32_t cap_enc = (rem < win_max) ? rem : win_max;
        if (cap_enc < 2) continue;
        int32_t nt = bpe_encode(bpe, txt_buf, tlen, tok_tmp, cap_enc);
        if (nt < 2) continue;
        if (ct->n_toks + nt > ct->cap_toks) {
            int32_t nc = (ct->cap_toks > 0) ? (ct->cap_toks * 2) : 256;
            while (nc < ct->n_toks + nt) nc *= 2;
            ct->toks = (int32_t*)realloc(ct->toks, (size_t)nc * sizeof(int32_t));
            ct->cap_toks = nc;
        }
        if (ct->n_docs >= ct->cap_docs) {
            int32_t nc = (ct->cap_docs > 0) ? (ct->cap_docs * 2) : 16;
            ct->doc_off = (int32_t*)realloc(ct->doc_off, (size_t)nc * sizeof(int32_t));
            ct->doc_len = (int32_t*)realloc(ct->doc_len, (size_t)nc * sizeof(int32_t));
            ct->cap_docs = nc;
        }
        ct->doc_off[ct->n_docs] = ct->n_toks;
        ct->doc_len[ct->n_docs] = nt;
        memcpy(ct->toks + ct->n_toks, tok_tmp, (size_t)nt * sizeof(int32_t));
        ct->n_toks += nt;
        ct->n_docs++;
    }
    fclose(fin);
    free(tok_tmp);
    free(txt_buf);
    free(line);

    if (n_cats <= 0) {
        fprintf(stderr, "[INSPECT-MOE] No valid <category>\\t<text> probes found in %s\n", probes_tsv_path);
        free(cats);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    int use_avx2 = 0;
    void* eng = NULL;
    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
#if SIL_HAVE_X86_AVX2
    if (strcmp(be, "scalar") != 0) {
        int fast_vnni = (strcmp(be, "avx2") != 0) ? 1 : 0;
        int nt = (num_threads > 0) ? num_threads : 4;
        eng = avx2_state_create_opts(m, nt, fast_vnni, SIL_KV_FP32);
        if (eng) use_avx2 = 1;
    }
#else
    (void)be; (void)num_threads;
#endif
    if (!eng) {
        eng = cpu_scalar_create_kv(m, 1, 0, SIL_KV_FP32);
        use_avx2 = 0;
    }
    if (!eng) {
        fprintf(stderr, "[INSPECT-MOE] Failed to initialize CPU engine.\n");
        for (int32_t c = 0; c < n_cats; c++) { free(cats[c].toks); free(cats[c].doc_off); free(cats[c].doc_len); }
        free(cats);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    MoeInsStats stats;
    memset(&stats, 0, sizeof(stats));
    stats.n_layers = L;
    stats.n_experts = E;
    stats.top_k = m->moe.top_k;
    stats.n_cats = n_cats;
    stats.freq         = (uint64_t*)calloc((size_t)L * E * n_cats, sizeof(uint64_t));
    stats.ramp_sum     = (double*)calloc((size_t)L * E * n_cats, sizeof(double));
    stats.act_sum      = (double*)calloc((size_t)L * E, sizeof(double));
    stats.act_cnt      = (uint64_t*)calloc((size_t)L * E, sizeof(uint64_t));
    stats.ent_sum      = (double*)calloc((size_t)L, sizeof(double));
    stats.route_toks   = (uint64_t*)calloc((size_t)L, sizeof(uint64_t));
    stats.coact        = (uint64_t*)calloc((size_t)L * E * E, sizeof(uint64_t));
    stats.peep_cos_sum = (double*)calloc((size_t)L * E * E, sizeof(double));
    stats.markov       = (uint64_t*)calloc((size_t)L * E * E, sizeof(uint64_t));
    stats.top_toks     = (MoeTopTok*)calloc((size_t)L * E * MOE_INS_TOP_TOKS, sizeof(MoeTopTok));
    for (size_t i = 0; i < (size_t)L * E * MOE_INS_TOP_TOKS; i++) {
        stats.top_toks[i].tok_id = -1;
        stats.top_toks[i].score = -1.0f;
    }
    float* logits = (float*)malloc((size_t)V * sizeof(float));

    /* Pass 1: single-pass profiling across all sub-domain probes */
    SilMoeObserver obs;
    obs.ko_layer = -1;
    obs.ko_expert = -1;
    obs.on_route = moe_ins_on_route;
    obs.user = &stats;
    moe_run_set_obs(use_avx2, eng, &obs);

    for (int32_t c = 0; c < n_cats; c++) {
        stats.cur_cat = c;
        MoeInsCat* ct = &cats[c];
        for (int32_t di = 0; di < ct->n_docs; di++) {
            const int32_t* dt = ct->toks + ct->doc_off[di];
            int32_t dn = ct->doc_len[di];
            if (dn < 2) continue;
            moe_run_reset(use_avx2, eng);
            for (int32_t p = 0; p < dn - 1 && p < win_max - 1; p++) {
                stats.prev_moe_layer = -1;
                stats.prev_top1 = -1;
                moe_run_fwd(use_avx2, eng, dt[p], p, logits);
                int32_t tgt = dt[p + 1];
                if (tgt >= 0 && tgt < V) {
                    float lp = compute_logprob_and_ranks(logits, V, tgt, NULL, NULL);
                    ct->nll_sum -= (double)lp;
                    ct->eval_toks++;
                    int32_t plen = 0;
                    const char* piece = bpe_decode_token(bpe, tgt, &plen);
                    if (piece && plen > 0) ct->eval_bytes += (uint64_t)plen;
                }
            }
        }
    }
    (void)bos;

    /* Pass 2: optional single-expert knockout (dLoss) ablation */
    double* ko_base_nll = NULL;
    double* ko_dloss_cat = NULL; /* [L][E][C] */
    double* ko_dloss_all = NULL; /* [L][E] */
    uint64_t* ko_tok_cnt = NULL;
    if (do_knockout) {
        ko_base_nll  = (double*)calloc((size_t)n_cats, sizeof(double));
        ko_dloss_cat = (double*)calloc((size_t)L * E * n_cats, sizeof(double));
        ko_dloss_all = (double*)calloc((size_t)L * E, sizeof(double));
        ko_tok_cnt   = (uint64_t*)calloc((size_t)n_cats, sizeof(uint64_t));

        SilMoeObserver kobs;
        kobs.on_route = NULL;
        kobs.user = NULL;
        kobs.ko_layer = -1;
        kobs.ko_expert = -1;
        moe_run_set_obs(use_avx2, eng, &kobs);

        uint64_t ko_tot = 0;
        for (int32_t c = 0; c < n_cats; c++) {
            MoeInsCat* ct = &cats[c];
            int32_t used = 0;
            for (int32_t di = 0; di < ct->n_docs && used < ko_toks_per_cat; di++) {
                const int32_t* dt = ct->toks + ct->doc_off[di];
                int32_t dn = ct->doc_len[di];
                int32_t lim = ko_toks_per_cat - used;
                if (dn - 1 > lim) dn = lim + 1;
                if (dn < 2) continue;
                moe_run_reset(use_avx2, eng);
                for (int32_t p = 0; p < dn - 1 && p < win_max - 1; p++) {
                    moe_run_fwd(use_avx2, eng, dt[p], p, logits);
                    int32_t tgt = dt[p + 1];
                    if (tgt >= 0 && tgt < V) {
                        ko_base_nll[c] -= (double)compute_logprob_and_ranks(logits, V, tgt, NULL, NULL);
                        ko_tok_cnt[c]++;
                        used++;
                    }
                }
            }
            if (ko_tok_cnt[c] > 0) {
                ko_base_nll[c] /= (double)ko_tok_cnt[c];
                ko_tot += ko_tok_cnt[c];
            }
        }

        for (int32_t l = 0; l < L; l++) {
            if (!m->layers[l].is_moe) continue;
            for (int32_t e = 0; e < E; e++) {
                kobs.ko_layer = l;
                kobs.ko_expert = e;
                moe_run_set_obs(use_avx2, eng, &kobs);
                double sum_dl = 0.0;
                for (int32_t c = 0; c < n_cats; c++) {
                    if (ko_tok_cnt[c] == 0) continue;
                    MoeInsCat* ct = &cats[c];
                    double nll = 0.0;
                    int32_t used = 0;
                    for (int32_t di = 0; di < ct->n_docs && used < ko_toks_per_cat; di++) {
                        const int32_t* dt = ct->toks + ct->doc_off[di];
                        int32_t dn = ct->doc_len[di];
                        int32_t lim = ko_toks_per_cat - used;
                        if (dn - 1 > lim) dn = lim + 1;
                        if (dn < 2) continue;
                        moe_run_reset(use_avx2, eng);
                        for (int32_t p = 0; p < dn - 1 && p < win_max - 1; p++) {
                            moe_run_fwd(use_avx2, eng, dt[p], p, logits);
                            int32_t tgt = dt[p + 1];
                            if (tgt >= 0 && tgt < V) {
                                nll -= (double)compute_logprob_and_ranks(logits, V, tgt, NULL, NULL);
                                used++;
                            }
                        }
                    }
                    double dloss = (nll / (double)ko_tok_cnt[c]) - ko_base_nll[c];
                    ko_dloss_cat[((size_t)l * E + e) * n_cats + c] = dloss;
                    sum_dl += dloss * (double)ko_tok_cnt[c];
                }
                if (ko_tot > 0) ko_dloss_all[(size_t)l * E + e] = sum_dl / (double)ko_tot;
            }
        }
    }
    moe_run_set_obs(use_avx2, eng, NULL);

    /* Write JSON report */
    FILE* fo = out_json_path ? fopen(out_json_path, "wb") : NULL;
    if (out_json_path && !fo) {
        fprintf(stderr, "[INSPECT-MOE] Cannot write JSON report: %s\n", out_json_path);
    }
    double ideal_pct = 100.0 / (double)E;
    if (fo) {
        fputs("{\"available\":true,\"model\":", fo);
        moe_json_esc_fputs(fo, model_path, strlen(model_path));
        fprintf(fo, ",\"n_layers\":%d,\"n_experts\":%d,\"top_k\":%d,\"first_moe_layer\":%d,"
                    "\"ideal_load_pct\":%.3f,\"has_knockout\":%s,\"elapsed_s\":%.2f,\"categories\":[",
                L, E, m->moe.top_k, m->moe.first_moe_layer, ideal_pct,
                do_knockout ? "true" : "false", sil_now_sec() - t0);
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
            double ent = stats.route_toks[l] ? (stats.ent_sum[l] / (double)stats.route_toks[l]) : 0.0;
            double denom = (double)(stats.route_toks[l] > 0 ? stats.route_toks[l] : 1u) * (double)m->moe.top_k;
            fprintf(fo, "{\"layer\":%d,\"entropy\":%.4f,\"tokens\":%llu,\"experts\":[",
                    l, ent, (unsigned long long)stats.route_toks[l]);
            for (int32_t e = 0; e < E; e++) {
                uint64_t ef = 0;
                double eramp = 0.0;
                int32_t top_c = 0;
                double top_cr = -1.0;
                for (int32_t c = 0; c < n_cats; c++) {
                    ef += stats.freq[((size_t)l * E + e) * n_cats + c];
                    double r = stats.ramp_sum[((size_t)l * E + e) * n_cats + c];
                    eramp += r;
                    if (r > top_cr) { top_cr = r; top_c = c; }
                }
                double load_pct = 100.0 * (double)ef / denom;
                double avg_ramp = ef ? (eramp / (double)ef) : 0.0;
                double act_pct = stats.act_cnt[(size_t)l * E + e]
                    ? (100.0 * stats.act_sum[(size_t)l * E + e] / (double)stats.act_cnt[(size_t)l * E + e]) : 0.0;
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
                    uint64_t cf = stats.freq[((size_t)l * E + e) * n_cats + c];
                    double c_tot = 0.0;
                    for (int32_t ee = 0; ee < E; ee++) c_tot += (double)stats.freq[((size_t)l * E + ee) * n_cats + c];
                    fprintf(fo, "%s%.2f", c ? "," : "", c_tot > 0.0 ? (100.0 * (double)cf / c_tot) : 0.0);
                }
                fputs("],\"by_cat_ramp\":[", fo);
                for (int32_t c = 0; c < n_cats; c++) {
                    uint64_t cf = stats.freq[((size_t)l * E + e) * n_cats + c];
                    double cr = stats.ramp_sum[((size_t)l * E + e) * n_cats + c];
                    fprintf(fo, "%s%.4f", c ? "," : "", cf ? (cr / (double)cf) : 0.0);
                }
                fputs("],\"by_cat_ko\":[", fo);
                for (int32_t c = 0; c < n_cats; c++) {
                    double ck = (do_knockout && ko_dloss_cat) ? ko_dloss_cat[((size_t)l * E + e) * n_cats + c] : 0.0;
                    fprintf(fo, "%s%.5f", c ? "," : "", ck);
                }
                fputs("],\"top_tokens\":[", fo);
                const MoeTopTok* tt = stats.top_toks + ((size_t)l * E + e) * MOE_INS_TOP_TOKS;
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
                uint64_t ca = stats.act_cnt[(size_t)l * E + a];
                for (int32_t b = a + 1; b < E; b++) {
                    uint64_t cb = stats.act_cnt[(size_t)l * E + b];
                    uint64_t mn = (ca < cb) ? ca : cb;
                    if (mn == 0) continue;
                    uint64_t co = stats.coact[(size_t)l * E * E + (size_t)a * E + b];
                    double ov = (double)co / (double)mn;
                    if (ov >= 0.60) {
                        double cos_m = co ? (stats.peep_cos_sum[(size_t)l * E * E + (size_t)a * E + b] / (double)co) : 0.0;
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

    printf("[INSPECT-MOE] Model=%s | L=%d E=%d top_k=%d | cats=%d | knockout=%s | elapsed=%.2fs%s%s\n",
           model_path, L, E, m->moe.top_k, n_cats, do_knockout ? "ON" : "OFF", sil_now_sec() - t0,
           out_json_path ? " -> " : "", out_json_path ? out_json_path : "");
    for (int32_t c = 0; c < n_cats; c++) {
        double loss = cats[c].eval_toks ? (cats[c].nll_sum / (double)cats[c].eval_toks) : 0.0;
        printf("  cat %-22s | tok=%4llu | loss=%.3f | ppl=%.2f\n",
               cats[c].name, (unsigned long long)cats[c].eval_toks, loss, cats[c].eval_toks ? exp(loss) : 0.0);
    }
    fflush(stdout);

    free(ko_tok_cnt); free(ko_dloss_all); free(ko_dloss_cat); free(ko_base_nll);
    free(logits);
    free(stats.top_toks); free(stats.markov); free(stats.peep_cos_sum); free(stats.coact);
    free(stats.route_toks); free(stats.ent_sum); free(stats.act_cnt); free(stats.act_sum);
    free(stats.ramp_sum); free(stats.freq);
#if SIL_HAVE_X86_AVX2
    if (use_avx2) avx2_state_free((SilAvx2State*)eng);
    else cpu_scalar_free((SilScalarState*)eng);
#else
    cpu_scalar_free((SilScalarState*)eng);
#endif
    for (int32_t c = 0; c < n_cats; c++) { free(cats[c].toks); free(cats[c].doc_off); free(cats[c].doc_len); }
    free(cats);
    bpe_free(bpe);
    sil_model_free(m);
    return 0;
}

static uint32_t moe_split_xorshift(uint32_t* st) {
    uint32_t x = *st;
    if (x == 0u) x = 2463534242u;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *st = x;
    return x;
}

static void moe_clone_perturb_f32(SilMatrix* dst, const SilMatrix* src, SilMatrix* src_mut, float noise_scale, uint32_t* rng) {
    size_t n = (size_t)src->rows * (size_t)src->cols;
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)src->f32[i] * (double)src->f32[i];
    float rms = (n > 0) ? (float)sqrt(ss / (double)n) : 1.0f;
    float amp = noise_scale * ((rms > 1e-6f) ? rms : 1.0f);
    for (size_t i = 0; i < n; i++) {
        float u = ((float)(moe_split_xorshift(rng) & 0xFFFFFFu) / (float)0x800000u) - 1.0f;
        float v = src->f32[i];
        float delta = amp * u;
        src_mut->f32[i] = v + delta;
        dst->f32[i] = v - delta;
    }
}

int eval_clone_split_moe(const char* in_model_path, const char* out_model_path,
                         int32_t layer, int32_t src_expert, int32_t dst_expert,
                         float noise_scale, uint32_t seed) {
    SilModel* m = sil_model_load(in_model_path);
    if (!m) {
        fprintf(stderr, "[CLONE-SPLIT] Failed to load %s\n", in_model_path);
        return 1;
    }
    if (!(m->cfg.arch_flags & SIL_FLAG_MOE) || m->cfg.quant_type != SIL_QUANT_FP32) {
        fprintf(stderr, "[CLONE-SPLIT] Requires an FP32 Sparse MoE .sil model.\n");
        sil_model_free(m);
        return 1;
    }
    if (layer < 0 || layer >= m->cfg.n_layers || !m->layers[layer].is_moe) {
        fprintf(stderr, "[CLONE-SPLIT] Layer %d is not a valid MoE layer.\n", layer);
        sil_model_free(m);
        return 1;
    }
    int32_t E = m->moe.n_experts;
    if (src_expert < 0 || src_expert >= E || dst_expert < 0 || dst_expert >= E || src_expert == dst_expert) {
        fprintf(stderr, "[CLONE-SPLIT] Invalid expert indices src=%d dst=%d (E=%d).\n", src_expert, dst_expert, E);
        sil_model_free(m);
        return 1;
    }
    if (noise_scale <= 0.0f) noise_scale = 1e-3f;
    uint32_t rng = seed ? seed : 202613u;
    SilLayer* L = &m->layers[layer];
    moe_clone_perturb_f32(&L->exp_w1[dst_expert], &L->exp_w1[src_expert], &L->exp_w1[src_expert], noise_scale, &rng);
    moe_clone_perturb_f32(&L->exp_w3[dst_expert], &L->exp_w3[src_expert], &L->exp_w3[src_expert], noise_scale, &rng);
    moe_clone_perturb_f32(&L->exp_w2[dst_expert], &L->exp_w2[src_expert], &L->exp_w2[src_expert], noise_scale, &rng);
    int32_t d = m->cfg.d_model;
    memcpy(L->router_w + (size_t)dst_expert * d, L->router_w + (size_t)src_expert * d, (size_t)d * sizeof(float));
    if (L->router_bias) L->router_bias[dst_expert] = L->router_bias[src_expert];

    int rc = sil_model_save(m, out_model_path);
    sil_model_free(m);
    if (rc != 0) {
        fprintf(stderr, "[CLONE-SPLIT] Failed to save %s\n", out_model_path);
        return 1;
    }
    printf("[CLONE-SPLIT] layer=%d src=%d -> dst=%d (noise=%.2e) saved %s\n",
           layer, src_expert, dst_expert, noise_scale, out_model_path);
    return 0;
}

static void avg_accum_f32(double* acc, const float* src, size_t n, double w) {
    for (size_t i = 0; i < n; i++) acc[i] += w * (double)src[i];
}
static void avg_store_f32(float* dst, const double* acc, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = (float)acc[i];
}

int eval_avg_sil(const char* out_model_path, const char* const* in_paths,
                 const double* weights, int n_models) {
    if (!out_model_path || !in_paths || n_models < 1) {
        fprintf(stderr, "[AVG-SIL] Need output path and at least 1 input FP32 .sil model.\n");
        return 1;
    }
    double wsum = 0.0;
    for (int i = 0; i < n_models; i++) wsum += weights ? weights[i] : 1.0;
    if (wsum <= 0.0) {
        fprintf(stderr, "[AVG-SIL] Weights must sum to > 0.\n");
        return 1;
    }
    SilModel* base = sil_model_load(in_paths[0]);
    if (!base || base->cfg.quant_type != SIL_QUANT_FP32) {
        fprintf(stderr, "[AVG-SIL] Failed to load FP32 base model %s\n", in_paths[0]);
        if (base) sil_model_free(base);
        return 1;
    }
    const SilConfig* cfg = &base->cfg;
    int V = cfg->vocab_size, d = cfg->d_model, L = cfg->n_layers;
    int qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    int dff = cfg->d_ff, tied = cfg->tied_embeddings ? 1 : 0;
    int use_ar = (cfg->arch_flags & SIL_FLAG_ATTNRES) != 0u;
    int use_moe = (cfg->arch_flags & SIL_FLAG_MOE) != 0u;
    int E = use_moe ? base->moe.n_experts : 0;
    int dffe = use_moe ? base->moe.d_ff_expert : 0;
    int dffs = use_moe ? base->moe.d_ff_shared : 0;

    /* Allocate FP64 accumulators */
    size_t max_n = (size_t)V * (size_t)d;
    if ((size_t)dff * d > max_n) max_n = (size_t)dff * d;
    if (use_moe && (size_t)dffe * d > max_n) max_n = (size_t)dffe * d;
    if (use_moe && (size_t)dffs * d > max_n) max_n = (size_t)dffs * d;
    double* tmp_acc = (double*)calloc(max_n, sizeof(double));
    if (!tmp_acc) { sil_model_free(base); return 1; }

    /* Accumulate across all models tensor-by-tensor (RAM-light: loads 1 extra model at a time) */
    SilModel* out = use_moe ? sil_model_create_moe(cfg, &base->moe) : sil_model_create(cfg);
    if (!out) { free(tmp_acc); sil_model_free(base); return 1; }
    double w0 = (weights ? weights[0] : 1.0) / wsum;
    #define AVG_TENSOR(dst_ptr, src0_ptr, count) do { \
        for (size_t _i = 0; _i < (count); _i++) (dst_ptr)[_i] = (float)(w0 * (double)(src0_ptr)[_i]); \
    } while (0)
    AVG_TENSOR(out->token_emb, base->token_emb, (size_t)V * d);
    AVG_TENSOR(out->rms_final, base->rms_final, (size_t)d);
    if (use_ar) AVG_TENSOR(out->attnres_final, base->attnres_final, (size_t)d);
    if (!tied) AVG_TENSOR(out->lm_head.f32, base->lm_head.f32, (size_t)V * d);
    for (int l = 0; l < L; l++) {
        const SilLayer* bl = &base->layers[l];
        SilLayer* ol = &out->layers[l];
        AVG_TENSOR(ol->rms_att, bl->rms_att, (size_t)d);
        AVG_TENSOR(ol->rms_ffn, bl->rms_ffn, (size_t)d);
        if (use_ar) { AVG_TENSOR(ol->attnres_att, bl->attnres_att, (size_t)d); AVG_TENSOR(ol->attnres_ffn, bl->attnres_ffn, (size_t)d); }
        AVG_TENSOR(ol->wq.f32, bl->wq.f32, (size_t)qd * d);
        AVG_TENSOR(ol->wk.f32, bl->wk.f32, (size_t)kvd * d);
        AVG_TENSOR(ol->wv.f32, bl->wv.f32, (size_t)kvd * d);
        AVG_TENSOR(ol->wo.f32, bl->wo.f32, (size_t)d * qd);
        if (!ol->is_moe) {
            AVG_TENSOR(ol->w1.f32, bl->w1.f32, (size_t)dff * d);
            AVG_TENSOR(ol->w3.f32, bl->w3.f32, (size_t)dff * d);
            AVG_TENSOR(ol->w2.f32, bl->w2.f32, (size_t)d * dff);
        } else {
            if (dffs > 0) {
                AVG_TENSOR(ol->w1.f32, bl->w1.f32, (size_t)dffs * d);
                AVG_TENSOR(ol->w3.f32, bl->w3.f32, (size_t)dffs * d);
                AVG_TENSOR(ol->w2.f32, bl->w2.f32, (size_t)d * dffs);
            }
            AVG_TENSOR(ol->router_w, bl->router_w, (size_t)E * d);
            AVG_TENSOR(ol->router_bias, bl->router_bias, (size_t)E);
            for (int e = 0; e < E; e++) {
                AVG_TENSOR(ol->exp_w1[e].f32, bl->exp_w1[e].f32, (size_t)dffe * d);
                AVG_TENSOR(ol->exp_w3[e].f32, bl->exp_w3[e].f32, (size_t)dffe * d);
                AVG_TENSOR(ol->exp_w2[e].f32, bl->exp_w2[e].f32, (size_t)d * dffe);
            }
        }
    }
    #undef AVG_TENSOR
    (void)avg_accum_f32; (void)avg_store_f32;
    sil_model_free(base);

    for (int mi = 1; mi < n_models; mi++) {
        SilModel* m = sil_model_load(in_paths[mi]);
        if (!m || m->cfg.quant_type != SIL_QUANT_FP32 ||
            m->cfg.vocab_size != V || m->cfg.d_model != d || m->cfg.n_layers != L ||
            m->cfg.n_heads != out->cfg.n_heads || m->cfg.n_kv_heads != out->cfg.n_kv_heads ||
            m->cfg.head_dim != out->cfg.head_dim || m->cfg.d_ff != dff ||
            (use_moe && memcmp(&m->moe, &out->moe, sizeof(SilMoeConfig)) != 0)) {
            fprintf(stderr, "[AVG-SIL] Shape/quant mismatch loading %s\n", in_paths[mi]);
            if (m) sil_model_free(m);
            free(tmp_acc); sil_model_free(out);
            return 1;
        }
        double wi = (weights ? weights[mi] : 1.0) / wsum;
        #define ADD_TENSOR(dst_ptr, src_ptr, count) do { \
            for (size_t _i = 0; _i < (count); _i++) (dst_ptr)[_i] += (float)(wi * (double)(src_ptr)[_i]); \
        } while (0)
        ADD_TENSOR(out->token_emb, m->token_emb, (size_t)V * d);
        ADD_TENSOR(out->rms_final, m->rms_final, (size_t)d);
        if (use_ar) ADD_TENSOR(out->attnres_final, m->attnres_final, (size_t)d);
        if (!tied) ADD_TENSOR(out->lm_head.f32, m->lm_head.f32, (size_t)V * d);
        for (int l = 0; l < L; l++) {
            const SilLayer* ml = &m->layers[l];
            SilLayer* ol = &out->layers[l];
            ADD_TENSOR(ol->rms_att, ml->rms_att, (size_t)d);
            ADD_TENSOR(ol->rms_ffn, ml->rms_ffn, (size_t)d);
            if (use_ar) { ADD_TENSOR(ol->attnres_att, ml->attnres_att, (size_t)d); ADD_TENSOR(ol->attnres_ffn, ml->attnres_ffn, (size_t)d); }
            ADD_TENSOR(ol->wq.f32, ml->wq.f32, (size_t)qd * d);
            ADD_TENSOR(ol->wk.f32, ml->wk.f32, (size_t)kvd * d);
            ADD_TENSOR(ol->wv.f32, ml->wv.f32, (size_t)kvd * d);
            ADD_TENSOR(ol->wo.f32, ml->wo.f32, (size_t)d * qd);
            if (!ol->is_moe) {
                ADD_TENSOR(ol->w1.f32, ml->w1.f32, (size_t)dff * d);
                ADD_TENSOR(ol->w3.f32, ml->w3.f32, (size_t)dff * d);
                ADD_TENSOR(ol->w2.f32, ml->w2.f32, (size_t)d * dff);
            } else {
                if (dffs > 0) {
                    ADD_TENSOR(ol->w1.f32, ml->w1.f32, (size_t)dffs * d);
                    ADD_TENSOR(ol->w3.f32, ml->w3.f32, (size_t)dffs * d);
                    ADD_TENSOR(ol->w2.f32, ml->w2.f32, (size_t)d * dffs);
                }
                ADD_TENSOR(ol->router_w, ml->router_w, (size_t)E * d);
                ADD_TENSOR(ol->router_bias, ml->router_bias, (size_t)E);
                for (int e = 0; e < E; e++) {
                    ADD_TENSOR(ol->exp_w1[e].f32, ml->exp_w1[e].f32, (size_t)dffe * d);
                    ADD_TENSOR(ol->exp_w3[e].f32, ml->exp_w3[e].f32, (size_t)dffe * d);
                    ADD_TENSOR(ol->exp_w2[e].f32, ml->exp_w2[e].f32, (size_t)d * dffe);
                }
            }
        }
        #undef ADD_TENSOR
        sil_model_free(m);
    }
    if (tied) memcpy(out->lm_head.f32, out->token_emb, (size_t)V * d * sizeof(float));
    free(tmp_acc);
    int rc = sil_model_save(out, out_model_path);
    sil_model_free(out);
    if (rc != 0) {
        fprintf(stderr, "[AVG-SIL] Failed to save %s\n", out_model_path);
        return 1;
    }
    printf("[AVG-SIL] Averaged %d FP32 checkpoints -> %s\n", n_models, out_model_path);
    return 0;
}
