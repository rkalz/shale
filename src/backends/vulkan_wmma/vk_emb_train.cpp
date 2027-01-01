#include "backends/vulkan_wmma/vk_emb_ctx.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

static void pack_seq_row(uint32_t* ids, uint32_t* lens, int slot, int S,
                         const uint16_t* src, int n_raw, int V) {
    int n = (n_raw > S) ? S : (n_raw > 0 ? n_raw : 1);
    lens[slot] = (uint32_t)n;
    uint32_t* dst = ids + (size_t)slot * (size_t)S;
    for (int t = 0; t < S; t++) {
        uint32_t tid = (t < n) ? (uint32_t)src[t] : 0u;
        dst[t] = (tid < (uint32_t)V) ? tid : 0u;
    }
}

extern "C" int vk_emb_train_self_test(const char* spv_dir) {
    printf("[VK-EMB-TEST] Verifying GPU bidirectional embedder fwd+bwd parity vs CPU...\n");
    SilEmbModel* m = sil_emb_create_synthetic(2, 16, 2, 32, 64, 16, 42u);
    SilEmbModel* g_cpu = m ? sil_emb_clone_zero(m) : nullptr;
    if (!m || !g_cpu) { sil_emb_free(m); sil_emb_free(g_cpu); return 1; }
    VkEmbCtx ctx;
    if (!ctx.init_device(spv_dir) || !ctx.alloc_model(m->hdr, 4) || !ctx.sync_model_to_gpu(m)) {
        printf("  [FAIL] VkEmbCtx init/alloc failed\n");
        sil_emb_free(m); sil_emb_free(g_cpu); return 1;
    }
    uint32_t ids[64] = {}, lens[4] = { 6, 9, 5, 11 };
    float dv[64] = {};
    for (int s = 0; s < 4; s++) {
        for (uint32_t t = 0; t < lens[s]; t++) ids[s * 16 + t] = (uint32_t)((s * 13 + t * 7 + 3) % 64);
        for (int k = 0; k < 16; k++) dv[s * 16 + k] = sinf((float)(s * 19 + k * 5 + 1) * 0.23f) * 0.2f;
    }
    ctx.upload_u32(ctx.a_tok_ids, ids, 64);
    ctx.upload_u32(ctx.a_seq_lens, lens, 4);
    ctx.fwd_packed(4);
    float gpu_vec[64] = {};
    ctx.download_f32(ctx.a_vec, gpu_vec, 64);

    float max_fwd = 0.0f;
    for (int s = 0; s < 4; s++) {
        int32_t itoks[16];
        for (uint32_t t = 0; t < lens[s]; t++) itoks[t] = (int32_t)ids[s * 16 + t];
        SilEmbCache cc;
        sil_emb_fwd_cache(m, itoks, (int)lens[s], &cc);
        for (int k = 0; k < 16; k++) {
            float e = fabsf(gpu_vec[s * 16 + k] - cc.vec[k]);
            if (e > max_fwd) max_fwd = e;
        }
        sil_emb_bwd_cache(m, &cc, dv + s * 16, g_cpu);
        sil_emb_cache_free(&cc);
    }
    ctx.upload_f32(ctx.a_dvec, dv, 64);
    ctx.bwd_packed(4);
    float gpu_gn = sqrtf(ctx.grad_norm_sq());
    float cpu_gn = 0.0f;
    {
        int32_t all_t[64];
        for (int i = 0; i < 64; i++) all_t[i] = i;
        cpu_gn = sqrtf(sil_emb_grad_norm_sq_sparse(g_cpu, all_t, 64));
    }
    float gn_rel = (cpu_gn > 1e-6f) ? fabsf(gpu_gn - cpu_gn) / cpu_gn : fabsf(gpu_gn - cpu_gn);
    int ok = (max_fwd < 2e-3f && gn_rel < 2e-2f);
    {
        VkEmbCtx ic;
        float iv[64] = {}, ierr = 0.0f;
        if (!ic.init_device(spv_dir) || !ic.alloc_model(m->hdr, 4, true) || !ic.sync_model_to_gpu(m, true)) {
            ok = 0;
        } else {
            ic.upload_u32(ic.a_tok_ids, ids, 64);
            ic.upload_u32(ic.a_seq_lens, lens, 4);
            ic.fwd_packed(4);
            ic.download_f32(ic.a_vec, iv, 64);
            for (int i = 0; i < 64; i++) { float e = fabsf(iv[i] - gpu_vec[i]); if (e > ierr) ierr = e; }
            if (ic.alloc_failed || ierr > 1e-5f) ok = 0;
        }
        printf("  [%s] fwd_max_err=%.2e | infer_only_diff=%.2e | grad_norm gpu=%.4f cpu=%.4f (rel=%.2e)\n",
               ok ? "PASS" : "FAIL", max_fwd, ierr, gpu_gn, cpu_gn, gn_rel);
    }
    sil_emb_free(m); sil_emb_free(g_cpu);
    return ok ? 0 : 1;
}

extern "C" int vk_emb_train_run(const char* train_bin, const char* val_bin, const char* out_path,
                                const SilEmbTrainCfg* cfg, const char* spv_dir) {
    SilEmbDataSet tr, va;
    if (sil_embd_load(train_bin, &tr) != 0 || tr.hdr.n_pairs == 0u) {
        fprintf(stderr, "[VK-EMB] Failed to load train bin: %s\n", train_bin); return 1;
    }
    int has_val = (val_bin && val_bin[0] && sil_embd_load(val_bin, &va) == 0 && va.hdr.n_pairs > 0u);
    int is_v2 = (tr.hdr.version == SIL_EMBD_VERSION_V2) ? 1 : 0;
    int vsz = (int)tr.hdr.vocab_size;
    int S = (cfg->max_seq > 0 && cfg->max_seq <= (int)tr.hdr.max_seq) ? cfg->max_seq : (int)tr.hdr.max_seq;
    int B = (cfg->batch > 0 && (uint32_t)cfg->batch <= tr.hdr.n_pairs) ? cfg->batch : 64;
    int max_sc = is_v2 ? (3 * B) : (2 * B);

    SilEmbModel* m = (cfg->resume_path && cfg->resume_path[0])
        ? sil_emb_load(cfg->resume_path)
        : sil_emb_create_synthetic(cfg->n_layers, cfg->d_model, cfg->n_heads, cfg->d_ff, vsz, S, cfg->seed);
    if (!m || m->hdr.vocab_size != vsz || m->hdr.max_seq < S) {
        fprintf(stderr, "[VK-EMB] Invalid model init/resume\n");
        sil_emb_free(m); sil_embd_free(&tr); if (has_val) sil_embd_free(&va); return 1;
    }
    if (cfg->lowercase) m->hdr.flags |= SIL_EMB_FLAG_LOWERCASE;
    int dm = m->hdr.d_model;

    VkEmbCtx ctx;
    if (!ctx.init_device(spv_dir) || !ctx.alloc_model(m->hdr, max_sc) || !ctx.sync_model_to_gpu(m)) {
        fprintf(stderr, "[VK-EMB] Failed to initialize Vulkan WMMA embedder context\n");
        sil_emb_free(m); sil_embd_free(&tr); if (has_val) sil_embd_free(&va); return 1;
    }
    printf("[VK-EMB] Pure Vulkan 1.3 WMMA | fmt=v%u lower=%d | L=%d d=%d h=%d ff=%d V=%d S=%d | B=%d max_seq_cnt=%d | VRAM=%.1f MB\n",
           tr.hdr.version, (m->hdr.flags & SIL_EMB_FLAG_LOWERCASE) ? 1 : 0, m->hdr.n_layers, dm, m->hdr.n_heads,
           m->hdr.d_ff, vsz, S, B, max_sc, (double)ctx.alloc_bytes / (1024.0 * 1024.0));
    fflush(stdout);

    uint32_t* perm = (uint32_t*)malloc((size_t)tr.hdr.n_pairs * sizeof(uint32_t));
    uint32_t* ids = (uint32_t*)calloc((size_t)max_sc * (size_t)S, sizeof(uint32_t));
    uint32_t* lens = (uint32_t*)calloc((size_t)max_sc, sizeof(uint32_t));
    float* vecs = (float*)calloc((size_t)max_sc * (size_t)dm, sizeof(float));
    float* dvecs = (float*)calloc((size_t)max_sc * (size_t)dm, sizeof(float));
    float* dQ = (float*)calloc((size_t)B * (size_t)dm, sizeof(float));
    float* dP = (float*)calloc((size_t)B * (size_t)dm, sizeof(float));
    float* dN = is_v2 ? (float*)calloc((size_t)B * (size_t)dm, sizeof(float)) : nullptr;
    SilEmbCache* qcs = (SilEmbCache*)calloc((size_t)B, sizeof(SilEmbCache));
    SilEmbCache* pcs = (SilEmbCache*)calloc((size_t)B, sizeof(SilEmbCache));
    SilEmbCache* ncs = is_v2 ? (SilEmbCache*)calloc((size_t)B, sizeof(SilEmbCache)) : nullptr;
    uint8_t* has_n = is_v2 ? (uint8_t*)calloc((size_t)B, 1u) : nullptr;
    int* nslot = (int*)malloc((size_t)B * sizeof(int));
    if (!perm || !ids || !lens || !vecs || !dvecs || !dQ || !dP || !qcs || !pcs || !nslot || (is_v2 && (!dN || !ncs || !has_n))) {
        free(perm); free(ids); free(lens); free(vecs); free(dvecs); free(dQ); free(dP); free(dN);
        free(qcs); free(pcs); free(ncs); free(has_n); free(nslot);
        sil_emb_free(m); sil_embd_free(&tr); if (has_val) sil_embd_free(&va); return 1;
    }

    uint32_t rng = cfg->seed ? cfg->seed : 2026u, cursor = 0u;
    for (uint32_t i = 0; i < tr.hdr.n_pairs; i++) perm[i] = i;
    sil_emb_shuffle_u32(perm, tr.hdr.n_pairs, &rng);
    int epoch = 1, warmup = (cfg->n_iters / 20 > 0) ? (cfg->n_iters / 20) : 1;
    if (warmup > 200) warmup = 200;
    float best_score = -1.0f, min_lr = cfg->lr * 0.05f;
    size_t sm = (size_t)tr.hdr.max_seq, off = is_v2 ? 3u : 2u;
    double t0 = sil_now_sec();

    for (int it = 1; it <= cfg->n_iters; it++) {
        float lr_now = (it <= warmup) ? (cfg->lr * (float)it / (float)warmup)
            : (min_lr + 0.5f * (cfg->lr - min_lr) * (1.0f + cosf(3.14159265f * (float)(it - warmup) / (float)(cfg->n_iters - warmup + 1))));
        if (cursor + (uint32_t)B > tr.hdr.n_pairs) { sil_emb_shuffle_u32(perm, tr.hdr.n_pairs, &rng); cursor = 0u; epoch++; }
        int wi = 2 * B;
        for (int i = 0; i < B; i++) {
            const uint16_t* r = tr.data + (size_t)perm[cursor++] * tr.rec_u16;
            pack_seq_row(ids, lens, i, S, r + off, r[0], vsz);
            pack_seq_row(ids, lens, B + i, S, r + off + sm, r[1], vsz);
            if (is_v2 && r[2] > 0u) {
                nslot[i] = wi; has_n[i] = 1u;
                pack_seq_row(ids, lens, wi++, S, r + off + 2u * sm, r[2], vsz);
            } else {
                nslot[i] = -1; if (has_n) has_n[i] = 0u;
            }
        }
        ctx.upload_u32(ctx.a_tok_ids, ids, (size_t)wi * (size_t)S);
        ctx.upload_u32(ctx.a_seq_lens, lens, (size_t)wi);
        ctx.fwd_packed(wi);
        ctx.download_f32(ctx.a_vec, vecs, (size_t)wi * (size_t)dm);
        for (int i = 0; i < B; i++) {
            qcs[i].vec = vecs + (size_t)i * (size_t)dm;
            pcs[i].vec = vecs + (size_t)(B + i) * (size_t)dm;
            if (is_v2 && nslot[i] >= 0) ncs[i].vec = vecs + (size_t)nslot[i] * (size_t)dm;
        }
        float loss = sil_emb_triplet_loss_and_grads(qcs, pcs, ncs, has_n, B, dm, cfg->temp, cfg->mat_w, cfg->bin_w, dQ, dP, dN);
        memset(dvecs, 0, (size_t)wi * (size_t)dm * sizeof(float));
        for (int i = 0; i < B; i++) {
            memcpy(dvecs + (size_t)i * (size_t)dm, dQ + (size_t)i * (size_t)dm, (size_t)dm * sizeof(float));
            memcpy(dvecs + (size_t)(B + i) * (size_t)dm, dP + (size_t)i * (size_t)dm, (size_t)dm * sizeof(float));
            if (is_v2 && nslot[i] >= 0)
                memcpy(dvecs + (size_t)nslot[i] * (size_t)dm, dN + (size_t)i * (size_t)dm, (size_t)dm * sizeof(float));
        }
        ctx.upload_f32(ctx.a_dvec, dvecs, (size_t)wi * (size_t)dm);
        ctx.bwd_packed(wi);
        ctx.adamw_step(it, lr_now, cfg->wd, 1.0f);
        if (ctx.alloc_failed) {
            fprintf(stderr, "[VK-EMB] Aborting due to GPU fault at iter %d\n", it);
            free(perm); free(ids); free(lens); free(vecs); free(dvecs); free(dQ); free(dP); free(dN);
            free(qcs); free(pcs); free(ncs); free(has_n); free(nslot);
            sil_emb_free(m); sil_embd_free(&tr); if (has_val) sil_embd_free(&va);
            return 1;
        }
        if (it == 1 || it == cfg->n_iters || (cfg->eval_every > 0 && (it % cfg->eval_every) == 0)) {
            ctx.sync_model_from_gpu(m);
            float mrr = 0.0f, r1 = 0.0f, hn_acc = -1.0f;
            if (has_val) sil_emb_eval_mrr_mt(m, &va, 500, cfg->n_threads > 0 ? cfg->n_threads : 8, &mrr, &r1, &hn_acc);
            float score = (hn_acc >= 0.0f) ? (0.5f * mrr + 0.5f * hn_acc) : mrr;
            double dt = sil_now_sec() - t0;
            printf("  [VK-EMB-IT] %5d/%d ep=%d | loss=%.4f | lr=%.2e | val_mrr10=%.4f r@1=%.3f hn_acc=%.3f | %.2f it/s | %.1fs\n",
                   it, cfg->n_iters, epoch, loss, lr_now, mrr, r1, hn_acc, (dt > 0.0) ? ((double)it / dt) : 0.0, dt);
            fflush(stdout);
            if (!has_val || score >= best_score) { best_score = score; sil_emb_save_atomic(m, out_path); }
        }
    }
    free(perm); free(ids); free(lens); free(vecs); free(dvecs); free(dQ); free(dP); free(dN);
    free(qcs); free(pcs); free(ncs); free(has_n); free(nslot);
    sil_emb_free(m); sil_embd_free(&tr); if (has_val) sil_embd_free(&va);
    return 0;
}

extern "C" int vk_emb_build_rag_v2(const char* src_spec, const char* emb_path, const char* bpe_path,
                                   const char* out_path, int n_threads, int out_dim, int store_int8,
                                   int build_ivf, const char* spv_dir) {
    (void)n_threads;
    double t0 = sil_now_sec();
    int is_bin = sil_rag_is_binary_silrag(src_spec);
    SilRagIndex* idx = sil_rag_load(src_spec);
    if (!idx) { fprintf(stderr, "[RAG-V2-GPU] Failed to load source pack(s): %s\n", src_spec); return 1; }
    SilEmbModel* emb = sil_emb_load(emb_path);
    if (!emb) { fprintf(stderr, "[RAG-V2-GPU] Failed to load embedder: %s\n", emb_path); sil_rag_free(idx); return 1; }
    SilBpe* bpe = bpe_load(bpe_path);
    if (!bpe) { fprintf(stderr, "[RAG-V2-GPU] Failed to load BPE: %s\n", bpe_path); sil_emb_free(emb); sil_rag_free(idx); return 1; }

    int32_t n_docs = sil_rag_doc_count(idx);
    int full_dim = emb->hdr.d_model, S = emb->hdr.max_seq, V = emb->hdr.vocab_size;
    int do_low = (emb->hdr.flags & SIL_EMB_FLAG_LOWERCASE) ? 1 : 0;
    int32_t dim = (out_dim > 0 && out_dim <= full_dim && (out_dim & 63) == 0) ? out_dim : full_dim;
    int n_words = dim >> 6;

    float* vecs = is_bin ? nullptr : (float*)calloc((size_t)n_docs * (size_t)dim, sizeof(float));
    uint64_t* bin_vecs = is_bin ? (uint64_t*)calloc((size_t)n_docs * (size_t)n_words, sizeof(uint64_t)) : nullptr;
    int8_t* int8_vecs = (is_bin && store_int8) ? (int8_t*)calloc((size_t)n_docs * (size_t)dim, sizeof(int8_t)) : nullptr;
    float* int8_scales = (is_bin && store_int8) ? (float*)calloc((size_t)n_docs, sizeof(float)) : nullptr;
    if ((is_bin && (!bin_vecs || (store_int8 && (!int8_vecs || !int8_scales)))) || (!is_bin && !vecs)) {
        fprintf(stderr, "[RAG-V2-GPU] Output allocation failed for %d docs\n", n_docs);
        free(vecs); free(bin_vecs); free(int8_vecs); free(int8_scales);
        bpe_free(bpe); sil_emb_free(emb); sil_rag_free(idx);
        return 1;
    }

    int batch = (S <= 128) ? 512 : 256;
    if (batch > n_docs) batch = n_docs;
    if (batch < 1) batch = 1;
    VkEmbCtx ctx;
    if (!ctx.init_device(spv_dir) || !ctx.alloc_model(emb->hdr, batch, true) || !ctx.sync_model_to_gpu(emb, true)) {
        fprintf(stderr, "[RAG-V2-GPU] Failed to init Vulkan WMMA infer-only context\n");
        free(vecs); free(bin_vecs); free(int8_vecs); free(int8_scales);
        bpe_free(bpe); sil_emb_free(emb); sil_rag_free(idx);
        return 1;
    }

    double t1 = sil_now_sec();
    printf("[RAG-V2-GPU] Encoding %d docs (dim=%d, int8=%d, batch=%d, lower=%d, VRAM=%.1f MB, mode=%s)...\n",
           n_docs, dim, store_int8 ? 1 : 0, batch, do_low, (double)ctx.alloc_bytes / (1024.0 * 1024.0),
           is_bin ? "stream-v1->v2" : "mem-save-v2");
    fflush(stdout);

    uint32_t* ids = (uint32_t*)calloc((size_t)batch * (size_t)S, sizeof(uint32_t));
    uint32_t* lens = (uint32_t*)calloc((size_t)batch, sizeof(uint32_t));
    float* out_vecs = (float*)calloc((size_t)batch * (size_t)full_dim, sizeof(float));
    int32_t* toks = (int32_t*)malloc((size_t)(S + 16) * sizeof(int32_t));
    char* dbuf = (char*)malloc(4096u);
    char* nbuf = (char*)malloc(4096u);
    float* trunc_vec = (float*)malloc((size_t)dim * sizeof(float));
    int gpu_err = (!ids || !lens || !out_vecs || !toks || !dbuf || !nbuf || !trunc_vec) ? 1 : 0;

    int32_t next_log = 100000;
    for (int32_t base = 0; !gpu_err && base < n_docs; base += batch) {
        int n_cur = (base + batch <= n_docs) ? batch : (n_docs - base);
        for (int i = 0; i < n_cur; i++) {
            int n = 1;
            toks[0] = 0;
            if (sil_rag_get_doc_text(idx, base + i, dbuf, 4096u) >= 0) {
                const char* src = dbuf;
                if (do_low) { sil_emb_normalize_text(dbuf, nbuf, 4096u, 1); src = nbuf; }
                n = bpe_encode(bpe, src, strlen(src), toks, S);
                if (n <= 0) { toks[0] = 0; n = 1; }
                if (n > S) n = S;
            }
            lens[i] = (uint32_t)n;
            uint32_t* row = ids + (size_t)i * (size_t)S;
            for (int t = 0; t < S; t++) {
                int32_t tid = (t < n) ? toks[t] : 0;
                row[t] = (tid >= 0 && tid < V) ? (uint32_t)tid : 0u;
            }
        }
        ctx.upload_u32(ctx.a_tok_ids, ids, (size_t)n_cur * (size_t)S);
        ctx.upload_u32(ctx.a_seq_lens, lens, (size_t)n_cur);
        ctx.fwd_packed(n_cur);
        if (ctx.alloc_failed) {
            fprintf(stderr, "[RAG-V2-GPU] FATAL: Vulkan forward failed at doc %d\n", base);
            gpu_err = 1;
            break;
        }
        ctx.download_f32(ctx.a_vec, out_vecs, (size_t)n_cur * (size_t)full_dim);
        for (int i = 0; i < n_cur; i++) {
            const float* src_v = out_vecs + (size_t)i * (size_t)full_dim;
            const float* use_v = src_v;
            if (dim < full_dim) {
                float ns = 0.0f;
                for (int k = 0; k < dim; k++) ns += src_v[k] * src_v[k];
                float inv = (ns > 1e-12f) ? (1.0f / sqrtf(ns)) : 0.0f;
                for (int k = 0; k < dim; k++) trunc_vec[k] = src_v[k] * inv;
                use_v = trunc_vec;
            }
            int32_t d_idx = base + i;
            if (is_bin) {
                sil_rag_quantize_bin(use_v, dim, bin_vecs + (size_t)d_idx * (size_t)n_words);
                if (store_int8) sil_rag_quantize_int8(use_v, dim, int8_vecs + (size_t)d_idx * (size_t)dim, &int8_scales[d_idx]);
            } else {
                memcpy(vecs + (size_t)d_idx * (size_t)dim, use_v, (size_t)dim * sizeof(float));
            }
        }
        int32_t done = base + n_cur;
        if (done >= next_log || done == n_docs) {
            double dt = sil_now_sec() - t1;
            double dps = (dt > 0.0) ? ((double)done / dt) : 0.0;
            double eta_m = (dps > 0.0) ? (((double)n_docs - (double)done) / dps / 60.0) : 0.0;
            printf("  [RAG-V2-GPU] %d/%d (%.1f%%) | %.0f docs/s | elapsed=%.1fs | eta=%.1fm\n",
                   done, n_docs, 100.0 * (double)done / (double)n_docs, dps, dt, eta_m);
            fflush(stdout);
            while (next_log <= done) next_log += 100000;
        }
    }

    free(ids); free(lens); free(out_vecs); free(toks); free(dbuf); free(nbuf); free(trunc_vec);
    ctx.free_model();
    double t2 = sil_now_sec();
    int rc = gpu_err ? 1 : 0;
    if (!gpu_err) {
        if (is_bin) {
            sil_rag_free(idx); idx = nullptr;
            rc = sil_rag_upgrade_v1_to_v2_ivf(src_spec, out_path, bin_vecs, int8_vecs, int8_scales, dim, 60u, build_ivf);
        } else {
            rc = rag_write_v1_or_v2_ex(idx, out_path, vecs, dim, store_int8 ? 1 : 0, 60u, build_ivf);
            sil_rag_free(idx); idx = nullptr;
        }
    } else {
        sil_rag_free(idx); idx = nullptr;
    }
    free(vecs); free(bin_vecs); free(int8_vecs); free(int8_scales);
    bpe_free(bpe); sil_emb_free(emb);
    if (rc != 0) { fprintf(stderr, "[RAG-V2-GPU] Failed to build/save %s (rc=%d)\n", out_path, rc); return 1; }
    double enc_s = t2 - t1;
    printf("[RAG-V2-GPU] Built %s | docs=%d dim=%d int8=%d ivf=%d batch=%d | load=%.2fs enc=%.2fs (%.0f docs/s) save=%.2fs\n",
           out_path, n_docs, dim, store_int8 ? 1 : 0, build_ivf ? 1 : 0, batch,
           t1 - t0, enc_s, (enc_s > 0.0) ? ((double)n_docs / enc_s) : 0.0, sil_now_sec() - t2);
    return 0;
}

#endif /* SIL_HAVE_VULKAN_WMMA && defined(_WIN32) */
