#include "cli/cli_internal.h"

int cli_cmd_train(int argc, char** argv) {
        const char* corpus = argv[2];
        const char* bpe_path = argv[3];
        const char* prefix = argv[4];
        int model_size = 13;
        int steps = 350;
        int batch_size = 8;
        int seq_len = 128;
        int grad_accum = 1;
        int dual_gpu = 0;
        int hd4000_ga = 0;
        int dual_fp16 = 0;
        int grad_ckpt = 0;
        int qat = 0;
        int qat_after = 0;
        int qat_warmup = 0;
        const char* train_backend = "auto";
        int sft_mode = 0;
        int orpo_mode = 0;
        float orpo_lambda = 0.1f;
        int grpo_mode = 0;
        float grpo_clip = 2.0f;
        int grpo_norm_len = 0;
        float crema_kl_beta = 0.0f;
        float crema_kl_clip = 10.0f;
        int crema_no_center = 0;
        const char* crema_ref_path = NULL;
        int use_muon = 0;
        float muon_asm_scale = 0.0f;
        int use_subln = 0;
        uint32_t arch_flags = 0;
        uint32_t custom_seed = 0;
        int lr_sched = 1; /* default WSD */
        int ckpt_every = 100;
        int ckpt_keep = 0;
        int eval_every = 100;
        int max_train_mb = 12;
        int max_seq = 256;
        int sac_full_layers = 0;
        float custom_rope_theta = 10000.0f;
        int profile_gpu = 0;
        const char* resume_path = NULL;
        const char* init_path = NULL;
        const char* eval_corpus = corpus;
        const char* tok_cache = NULL;
        const char* rho_ref_path = NULL;
        uint64_t data_offset = 0ULL;
        uint64_t data_len = 0ULL;
        float rho_keep = 0.0f;
        float rho_drop_top = -1.0f;
        int rho_after = 0;
        int mtp_enable = 0;
        float mtp_weight = 0.3f;
        int mtp_warmup = 0;
        int32_t moe_experts = 0;
        int32_t moe_top_k = 2;
        int32_t moe_dff = 0;
        int32_t moe_shared_dff = -1;
        int32_t moe_first_layer = 1;
        float moe_bias_lr = 1e-3f;
        int moe_freeze_router = 0;
        float moe_cap_factor = 0.0f;
        int32_t moe_pe_steps = 0;
        float custom_lr = -1.0f;
        float custom_min_lr = -1.0f;
        float custom_wd = -1.0f;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
                const char* sz = argv[++i];
                if (strcmp(sz, "moe1.5b") == 0) model_size = 1500;
                else if (strcmp(sz, "moe1.3b") == 0) model_size = 1300;
                else if (strcmp(sz, "300m") == 0) model_size = 300;
                else if (strcmp(sz, "125m") == 0) model_size = 125;
                else if (strcmp(sz, "85m") == 0) model_size = 85;
                else if (strcmp(sz, "50m") == 0) model_size = 50;
                else if (strcmp(sz, "25m") == 0) model_size = 25;
                else if (strcmp(sz, "2m") == 0) model_size = 2;
                else model_size = 13;
            }
            else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) { steps = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
                batch_size = atoi(argv[++i]);
                if (batch_size < 1) batch_size = 1;
            }
            else if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) {
                seq_len = atoi(argv[++i]);
                if (seq_len < 16) seq_len = 16;
                if (seq_len > 16384) seq_len = 16384;
            }
            else if (strcmp(argv[i], "--grad-accum") == 0 && i + 1 < argc) {
                grad_accum = atoi(argv[++i]);
                if (grad_accum < 1) grad_accum = 1;
            }
            else if (strcmp(argv[i], "--dual-gpu") == 0) { dual_gpu = 1; }
            else if (strcmp(argv[i], "--hd4000-ga") == 0 && i + 1 < argc) {
                hd4000_ga = atoi(argv[++i]);
                dual_gpu = 1;
            }
            else if (strcmp(argv[i], "--dual-fp16") == 0) { dual_fp16 = 1; dual_gpu = 1; }
            else if (strcmp(argv[i], "--grad-ckpt") == 0) { grad_ckpt = 1; }
            else if (strcmp(argv[i], "--qat") == 0) { qat = 1; }
            else if (strcmp(argv[i], "--qat-after") == 0 && i + 1 < argc) { qat_after = atoi(argv[++i]); qat = 1; }
            else if (strcmp(argv[i], "--qat-warmup") == 0 && i + 1 < argc) { qat_warmup = atoi(argv[++i]); qat = 1; }
            else if (strcmp(argv[i], "--train-backend") == 0 && i + 1 < argc) { train_backend = argv[++i]; }
            else if (strcmp(argv[i], "--sft") == 0) { sft_mode = 1; }
            else if (strcmp(argv[i], "--orpo") == 0) { orpo_mode = 1; }
            else if (strcmp(argv[i], "--orpo-lambda") == 0 && i + 1 < argc) { orpo_mode = 1; orpo_lambda = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--grpo") == 0) { grpo_mode = 1; }
            else if (strcmp(argv[i], "--grpo-clip") == 0 && i + 1 < argc) { grpo_mode = 1; grpo_clip = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--grpo-norm-len") == 0 && i + 1 < argc) { grpo_mode = 1; grpo_norm_len = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--crema-beta") == 0 && i + 1 < argc) { grpo_mode = 1; crema_kl_beta = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--crema-ref") == 0 && i + 1 < argc) { crema_ref_path = argv[++i]; }
            else if (strcmp(argv[i], "--crema-kl-clip") == 0 && i + 1 < argc) { crema_kl_clip = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--crema-no-center") == 0) { crema_no_center = 1; }
            else if (strcmp(argv[i], "--sac-full") == 0 && i + 1 < argc) { sac_full_layers = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--rope-theta") == 0 && i + 1 < argc) { custom_rope_theta = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--subln") == 0) { use_subln = 1; }
            else if (strcmp(argv[i], "--qknorm") == 0) { arch_flags |= SIL_FLAG_QKNORM; }
            else if (strcmp(argv[i], "--vres") == 0) { arch_flags |= SIL_FLAG_VRES; }
            else if (strcmp(argv[i], "--softcap") == 0) { arch_flags |= SIL_FLAG_SOFTCAP; }
            else if (strcmp(argv[i], "--attnres") == 0) { arch_flags |= SIL_FLAG_ATTNRES; }
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) { custom_seed = (uint32_t)strtoul(argv[++i], NULL, 10); }
            else if (strcmp(argv[i], "--opt") == 0 && i + 1 < argc) {
                const char* opt_s = argv[++i];
                if (strcmp(opt_s, "normuon") == 0) use_muon = 2;
                else if (strcmp(opt_s, "muon") == 0) use_muon = 1;
                else use_muon = 0;
            }
            else if (strcmp(argv[i], "--muon-asm") == 0) { if (muon_asm_scale <= 0.0f) muon_asm_scale = 10.0f; }
            else if (strcmp(argv[i], "--muon-asm-scale") == 0 && i + 1 < argc) { muon_asm_scale = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--ckpt-every") == 0 && i + 1 < argc) { ckpt_every = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--ckpt-keep") == 0 && i + 1 < argc) { ckpt_keep = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--eval-every") == 0 && i + 1 < argc) { eval_every = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--eval-corpus") == 0 && i + 1 < argc) { eval_corpus = argv[++i]; }
            else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) { custom_lr = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--min-lr") == 0 && i + 1 < argc) { custom_min_lr = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--wd") == 0 && i + 1 < argc) { custom_wd = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--max-train-mb") == 0 && i + 1 < argc) { max_train_mb = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) {
                max_seq = atoi(argv[++i]);
                if (max_seq < 128) max_seq = 128;
                if (max_seq > 16384) max_seq = 16384;
            }
            else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) { resume_path = argv[++i]; }
            else if (strcmp(argv[i], "--init-from") == 0 && i + 1 < argc) { init_path = argv[++i]; }
            else if (strcmp(argv[i], "--tok-cache") == 0 && i + 1 < argc) { tok_cache = argv[++i]; }
            else if (strcmp(argv[i], "--data-offset") == 0 && i + 1 < argc) { data_offset = (uint64_t)strtoull(argv[++i], NULL, 10); }
            else if (strcmp(argv[i], "--data-len") == 0 && i + 1 < argc) { data_len = (uint64_t)strtoull(argv[++i], NULL, 10); }
            else if (strcmp(argv[i], "--rho-keep") == 0 && i + 1 < argc) { rho_keep = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--rho-drop-top") == 0 && i + 1 < argc) { rho_drop_top = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--rho-after") == 0 && i + 1 < argc) { rho_after = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--rho-ref-loss") == 0 && i + 1 < argc) { rho_ref_path = argv[++i]; }
            else if (strcmp(argv[i], "--mtp") == 0) { mtp_enable = 1; }
            else if (strcmp(argv[i], "--mtp-weight") == 0 && i + 1 < argc) { mtp_enable = 1; mtp_weight = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--mtp-warmup") == 0 && i + 1 < argc) { mtp_enable = 1; mtp_warmup = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-experts") == 0 && i + 1 < argc) { moe_experts = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-top-k") == 0 && i + 1 < argc) { moe_top_k = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-dff") == 0 && i + 1 < argc) { moe_dff = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-shared-dff") == 0 && i + 1 < argc) { moe_shared_dff = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-first-layer") == 0 && i + 1 < argc) { moe_first_layer = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-bias-lr") == 0 && i + 1 < argc) { moe_bias_lr = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--freeze-router") == 0) { moe_freeze_router = 1; moe_bias_lr = 0.0f; }
            else if (strcmp(argv[i], "--moe-cap-factor") == 0 && i + 1 < argc) { moe_cap_factor = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--moe-pe-steps") == 0 && i + 1 < argc) { moe_pe_steps = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--profile") == 0) { profile_gpu = 1; }
            else if (strcmp(argv[i], "--lr-sched") == 0 && i + 1 < argc) {
                const char* ls = argv[++i];
                if (strcmp(ls, "cosine") == 0) lr_sched = 0;
                else if (strcmp(ls, "decay") == 0) lr_sched = 2;
                else if (strcmp(ls, "constant") == 0) lr_sched = 3;
                else if (strcmp(ls, "sqrt_decay") == 0) lr_sched = 4;
                else lr_sched = 1;
            }
        }
        if (max_seq < seq_len) max_seq = seq_len;
        if (!tok_cache && max_train_mb > 15 && strcmp(eval_corpus, corpus) == 0) {
            printf("[WARN] --max-train-mb=%d overlaps held-out eval offset at 15 MB!\n", max_train_mb);
        }
        SilBpe* bpe = bpe_load(bpe_path);
        if (!bpe) { fprintf(stderr, "Cannot load BPE %s\n", bpe_path); return 1; }
        size_t n_toks = 0, sft_n = 0, orpo_n = 0, grpo_n = 0;
        int32_t* toks = NULL;
        SilTokMap tok_map;
        memset(&tok_map, 0, sizeof(tok_map));
        SilMmapFile rho_mf;
        memset(&rho_mf, 0, sizeof(rho_mf));
        const uint8_t* rho_ref_u8 = NULL;
        uint64_t rho_ref_n = 0ULL;
        float rho_ref_scale = 0.05f;
        int32_t* sft_in = NULL;
        int32_t* sft_tgt = NULL;
        int32_t* orpo_w_in = NULL;
        int32_t* orpo_w_tgt = NULL;
        int32_t* orpo_l_in = NULL;
        int32_t* orpo_l_tgt = NULL;
        int32_t* grpo_in = NULL;
        int32_t* grpo_tgt = NULL;
        float*   grpo_adv = NULL;
        float*   grpo_tok_adv = NULL;
        if (grpo_mode) {
            if (load_grpo_dataset(bpe, corpus, seq_len, &grpo_in, &grpo_tgt, &grpo_adv, &grpo_tok_adv, &grpo_n) != 0) {
                fprintf(stderr, "[GRPO] No valid adv\\tprompt\\tresponse rows in %s\n", corpus);
                bpe_free(bpe);
                return 1;
            }
            printf("[GRPO] Loaded %zu packed GRPO rows from %s (S=%d, clip=%.2f)\n", grpo_n, corpus, seq_len, grpo_clip);
        } else if (orpo_mode) {
            if (load_orpo_dataset(bpe, corpus, seq_len, &orpo_w_in, &orpo_w_tgt, &orpo_l_in, &orpo_l_tgt, &orpo_n) != 0) {
                fprintf(stderr, "[ORPO] No valid User/Chosen/Rejected pairs in %s\n", corpus);
                bpe_free(bpe);
                return 1;
            }
            printf("[ORPO] Loaded %zu preference pairs from %s (S=%d, lambda=%.3f)\n", orpo_n, corpus, seq_len, orpo_lambda);
        } else if (sft_mode) {
            if (load_sft_dataset(bpe, corpus, seq_len, &sft_in, &sft_tgt, &sft_n) != 0) {
                fprintf(stderr, "[SFT] No valid User/Assistant blocks in %s\n", corpus);
                bpe_free(bpe);
                return 1;
            }
            printf("[SFT] Loaded %zu masked instruction pairs from %s (S=%d)\n", sft_n, corpus, seq_len);
        } else {
            double td0 = wall_sec();
            if (tok_cache) {
                if (load_tok_cache_mmap(tok_cache, bpe->vocab_size, &tok_map) == 0) {
                    if (tok_map.u16) {
                        printf("[DATA] Mapped %llu tokens (u16 zero-copy) from %s in %.4fs\n",
                               (unsigned long long)tok_map.n_tok, tok_cache, wall_sec() - td0);
                    } else {
                        toks = tok_map.owned ? tok_map.owned : (int32_t*)tok_map.i32;
                        n_toks = (size_t)tok_map.n_tok;
                        printf("[DATA] Loaded %llu cached tokens (%s) from %s in %.4fs\n",
                               (unsigned long long)tok_map.n_tok, tok_map.is_mmap ? "i32 mmap" : "i32 ram",
                               tok_cache, wall_sec() - td0);
                    }
                }
            }
            if (!toks && !tok_map.u16) {
                size_t cap_b = (max_train_mb > 0) ? ((size_t)max_train_mb * 1024u * 1024u) : 0u;
                toks = bpe_encode_file(bpe, corpus, cap_b, &n_toks);
                printf("[DATA] Encoded %zu tokens from %s (%d MB cap) in %.2fs\n", n_toks, corpus, max_train_mb, wall_sec() - td0);
                if (tok_cache && toks && n_toks > 0) {
                    if (save_tok_cache(tok_cache, bpe->vocab_size, toks, n_toks) == 0) {
                        printf("[DATA] Wrote binary token cache -> %s\n", tok_cache);
                    }
                }
            }
            if (rho_ref_path) {
                if (load_loss_cache_mmap(rho_ref_path, bpe->vocab_size, &rho_mf, &rho_ref_u8, &rho_ref_n, &rho_ref_scale) == 0) {
                    printf("[RHO] Mapped %llu reference loss bytes from %s (scale=%.4f)\n",
                           (unsigned long long)rho_ref_n, rho_ref_path, rho_ref_scale);
                } else {
                    fprintf(stderr, "[RHO] Warning: failed to mmap reference loss file %s (falling back to online excess-loss)\n",
                            rho_ref_path);
                }
            }
        }

        SilConfig cfg = {0};
        if (model_size == 1300 || model_size == 1500) {
            if (moe_experts <= 0) moe_experts = 16;
            if (moe_dff <= 0) moe_dff = (model_size == 1500) ? 1152 : 1024;
            if (moe_shared_dff < 0) moe_shared_dff = 1024;
        }
        if (moe_experts > 0) arch_flags |= SIL_FLAG_MOE;
        int base_sz = (model_size == 1300 || model_size == 1500) ? 300 : model_size;
        cfg.vocab_size = bpe->vocab_size;
        cfg.d_model    = (base_sz == 300) ? 1024 : ((base_sz == 125) ? 768  : ((base_sz == 85) ? 704  : ((base_sz == 50) ? 576  : ((base_sz == 25) ? 448  : ((base_sz == 13) ? 320 : 160)))));
        cfg.n_layers   = (base_sz == 300) ? 24   : ((base_sz == 125) ? 18   : ((base_sz == 85) ? 16   : ((base_sz == 50) ? 14   : ((base_sz == 25) ? 12   : ((base_sz == 13) ? 10  : 4)))));
        cfg.n_heads    = (base_sz == 300) ? 16   : ((base_sz == 125) ? 12   : ((base_sz == 85) ? 22   : ((base_sz == 50) ? 18   : ((base_sz == 25) ? 14   : ((base_sz == 13) ? 10  : 5)))));
        cfg.n_kv_heads = (base_sz == 300) ? 4    : ((base_sz == 125) ? 4    : ((base_sz == 2)  ? 1    : 2));
        cfg.head_dim   = (base_sz == 300) ? 64   : ((base_sz == 125) ? 64   : 32);
        cfg.d_ff       = (base_sz == 300) ? 3072 : ((base_sz == 125) ? 2048 : ((base_sz == 85) ? 1920 : ((base_sz == 50) ? 1664 : ((base_sz == 25) ? 1280 : ((base_sz == 13) ? 960 : 480)))));
        cfg.max_seq_len = max_seq;
        cfg.rope_theta = (custom_rope_theta > 0.0f) ? custom_rope_theta : 10000.0f;
        cfg.rms_eps    = 1e-5f;
        cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.use_subln = use_subln;
        cfg.arch_flags = arch_flags;

        float def_lr = (base_sz == 300) ? 2.5e-4f : ((base_sz == 125) ? 3e-4f : ((base_sz == 85) ? 3e-4f : ((base_sz == 50) ? 4e-4f : ((base_sz == 25) ? 5e-4f : ((base_sz == 13) ? 8e-4f : 1.5e-3f)))));
        uint32_t def_seed = (model_size == 1500) ? 150026u : ((model_size == 1300) ? 130026u : ((base_sz == 300) ? 30026u : ((base_sz == 125) ? 12526u : ((base_sz == 85) ? 8526u : ((base_sz == 50) ? 5026u : ((base_sz == 25) ? 3026u : ((base_sz == 13) ? 2026u : 1337u)))))));
        SilTrainOpts opts = {0};
        opts.batch_size   = batch_size;
        opts.seq_len      = seq_len;
        opts.steps        = steps;
        opts.lr           = (custom_lr > 0.0f) ? custom_lr : def_lr;
        opts.min_lr       = (custom_min_lr > 0.0f) ? custom_min_lr : (opts.lr * 0.1f);
        opts.weight_decay = (custom_wd >= 0.0f) ? custom_wd : 0.01f;
        opts.grad_clip    = 1.0f;
        opts.qat_t158     = qat;
        opts.qat_after    = qat_after;
        opts.qat_warmup   = qat_warmup;
        opts.grad_accum   = grad_accum;
        opts.dual_gpu     = dual_gpu;
        opts.hd4000_ga    = hd4000_ga;
        opts.dual_fp16    = dual_fp16;
        opts.grad_ckpt    = grad_ckpt;
        opts.use_muon     = use_muon;
        opts.muon_asm_scale = muon_asm_scale;
        opts.lr_sched     = lr_sched;
        opts.ckpt_every   = ckpt_every;
        opts.eval_every   = eval_every;
        opts.profile_gpu  = profile_gpu;
        opts.eot_id       = (sft_mode || orpo_mode || grpo_mode) ? BPE_EOS_ID : ((bpe->mode == BPE_MODE_SHALE) ? BPE_EOS_ID : ((bpe->eot_id >= 0) ? bpe->eot_id : bpe->eos_id));
        opts.seed         = custom_seed ? custom_seed : def_seed;
        opts.out_prefix   = prefix;
        opts.resume_path  = resume_path;
        opts.init_path    = init_path;
        opts.corpus_path  = eval_corpus;
        opts.bpe          = bpe;
        opts.sft_mode     = sft_mode;
        opts.sft_in       = sft_in;
        opts.sft_tgt      = sft_tgt;
        opts.sft_n_seqs   = sft_n;
        opts.orpo_mode    = orpo_mode;
        opts.orpo_lambda  = orpo_lambda;
        opts.orpo_w_in    = orpo_w_in;
        opts.orpo_w_tgt   = orpo_w_tgt;
        opts.orpo_l_in    = orpo_l_in;
        opts.orpo_l_tgt    = orpo_l_tgt;
        opts.orpo_n_pairs  = orpo_n;
        opts.grpo_mode     = grpo_mode;
        opts.grpo_adv_clip = grpo_clip;
        opts.grpo_norm_len = grpo_norm_len;
        opts.grpo_in       = grpo_in;
        opts.grpo_tgt      = grpo_tgt;
        opts.grpo_adv      = grpo_adv;
        opts.grpo_tok_adv  = grpo_tok_adv;
        opts.grpo_n_seqs   = grpo_n;
        opts.crema_kl_beta      = crema_kl_beta;
        opts.crema_score_center = crema_no_center ? 0 : 1;
        opts.crema_kl_clip      = (crema_kl_clip > 0.0f) ? crema_kl_clip : 10.0f;
        opts.crema_ref_path     = crema_ref_path;
        opts.ckpt_keep     = ckpt_keep;
        opts.sac_full_layers = sac_full_layers;
        opts.tokens_u16    = tok_map.u16;
        opts.n_tokens_u16  = tok_map.u16 ? tok_map.n_tok : 0ULL;
        opts.data_offset   = data_offset;
        opts.data_len      = data_len;
        opts.rho_keep      = rho_keep;
        opts.rho_drop_top  = rho_drop_top;
        opts.rho_after     = rho_after;
        opts.rho_ref_u8    = rho_ref_u8;
        opts.rho_ref_n     = rho_ref_n;
        opts.rho_ref_scale = rho_ref_scale;
        opts.mtp_enable    = mtp_enable;
        opts.mtp_weight    = mtp_weight;
        opts.mtp_warmup    = mtp_warmup;
        opts.moe_n_experts   = moe_experts;
        opts.moe_top_k       = moe_top_k;
        opts.moe_d_ff_expert = (moe_dff > 0) ? moe_dff : cfg.d_ff;
        opts.moe_d_ff_shared = (moe_shared_dff >= 0) ? moe_shared_dff : 0;
        opts.moe_first_layer = moe_first_layer;
        opts.moe_bias_lr     = moe_bias_lr;
        opts.moe_freeze_router = moe_freeze_router;
        opts.moe_cap_factor  = moe_cap_factor;
        opts.moe_pe_steps    = moe_pe_steps;

#if SIL_HAVE_D3D12_PC
        SilModel* fp32 = NULL;
        int used_vk_wmma = 0;
  #if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
        if (strcmp(train_backend, "d3d12") != 0 && vk_wmma_is_available()) {
            fp32 = vk_wmma_train_model(&cfg, toks, n_toks, &opts, "build/spv");
            if (fp32) used_vk_wmma = 1;
            else if (strcmp(train_backend, "auto") == 0) {
                printf("[TRAIN] Falling back to D3D12-PC trainer.\n");
            }
        }
  #else
        (void)train_backend;
  #endif
        if (!fp32 && strcmp(train_backend, "vk_wmma") != 0) {
            if (tok_map.u16 && !toks) {
                fprintf(stderr, "[TRAIN] Zero-copy u16 mmap >2B tokens requires --train-backend vk_wmma.\n");
            } else {
                fp32 = d3d12_pc_train_model(&cfg, toks, n_toks, &opts, "kernels");
            }
        }
#else
        (void)train_backend;
        int used_vk_wmma = 0;
        SilModel* fp32 = NULL;
        if (tok_map.u16 && !toks) {
            fprintf(stderr, "[TRAIN] Zero-copy u16 mmap tokens require the Vulkan WMMA trainer.\n");
        } else {
            fp32 = train_model_gt740m(&cfg, toks, n_toks, &opts, "kernels");
        }
#endif
        if (tok_map.is_mmap || tok_map.owned) sil_tok_map_close(&tok_map);
        else free(toks);
        if (rho_ref_u8) sil_mmap_close(&rho_mf);
        free(sft_in);
        free(sft_tgt);
        free(orpo_w_in);
        free(orpo_w_tgt);
        free(orpo_l_in);
        free(orpo_l_tgt);
        free(grpo_in);
        free(grpo_tgt);
        free(grpo_adv);
        free(grpo_tok_adv);
        bpe_free(bpe);
        if (!fp32) return 1;

        char path[512];
        int head_mode = 0;
        if (used_vk_wmma && qat) head_mode = 2; /* tied FP16 lm_head matches vk_wmma training */
        else if (fp32->cfg.arch_flags & SIL_FLAG_FP16_HEAD) head_mode = 2;
        else if (fp32->cfg.arch_flags & SIL_FLAG_FP32_HEAD) head_mode = 1;
        snprintf(path, sizeof(path), "%s_fp32.sil", prefix); sil_model_save(fp32, path);
        SilModel* q4   = sil_model_quantize_opts(fp32, SIL_QUANT_Q4_0, head_mode);
        snprintf(path, sizeof(path), "%s_q4.sil", prefix);   sil_model_save(q4, path);
        SilModel* t158 = sil_model_quantize_opts(fp32, SIL_QUANT_T158, head_mode);
        snprintf(path, sizeof(path), "%s_t158.sil", prefix); sil_model_save(t158, path);
        printf("[EXPORT] Saved %s_{fp32,q4,t158}.sil%s\n", prefix,
               (head_mode == 2) ? " (fp16 lm_head)" : ((head_mode == 1) ? " (fp32 lm_head)" : ""));

        sil_model_free(t158);
        sil_model_free(q4);
        sil_model_free(fp32);
        return 0;
    }

