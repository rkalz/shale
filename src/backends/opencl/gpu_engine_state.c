#include "backends/opencl/gpu_engine_internal.h"

#if SIL_HAVE_OPENCL

static cl_mem make_ro_buf(cl_context ctx, const void* host, size_t bytes, int use_host_ptr) {
    cl_int err = 0;
    if (bytes == 0) bytes = 64;
    cl_mem_flags flags = CL_MEM_READ_ONLY | (use_host_ptr ? CL_MEM_USE_HOST_PTR : CL_MEM_COPY_HOST_PTR);
    cl_mem b = g_ocl.clCreateBuffer(ctx, flags, bytes, (void*)host, &err);
    if (err != CL_SUCCESS) fprintf(stderr, "[GPU] clCreateBuffer(RO, %zu) failed: %d\n", bytes, err);
    return b;
}

static cl_mem make_rw_buf(cl_context ctx, size_t bytes, int zero_copy) {
    cl_int err = 0;
    if (bytes == 0) bytes = 64;
    cl_mem_flags flags = CL_MEM_READ_WRITE | (zero_copy ? CL_MEM_ALLOC_HOST_PTR : 0);
    cl_mem b = g_ocl.clCreateBuffer(ctx, flags, bytes, NULL, &err);
    if (err != CL_SUCCESS) fprintf(stderr, "[GPU] clCreateBuffer(RW, %zu) failed: %d\n", bytes, err);
    return b;
}

static cl_mem make_rw_zero_buf(cl_context ctx, size_t bytes, int zero_copy) {
    cl_int err = 0;
    if (bytes == 0) bytes = 64;
    void* z = calloc(1, bytes);
    cl_mem_flags flags = CL_MEM_READ_WRITE | (zero_copy ? CL_MEM_ALLOC_HOST_PTR : 0) | CL_MEM_COPY_HOST_PTR;
    cl_mem b = g_ocl.clCreateBuffer(ctx, flags, bytes, z, &err);
    free(z);
    if (err != CL_SUCCESS) fprintf(stderr, "[GPU] clCreateBuffer(RWZ, %zu) failed: %d\n", bytes, err);
    return b;
}

static size_t pad160_f32(int32_t dim) {
    return (size_t)(((dim + 159) / 160) * 160) * sizeof(float);
}

static void upload_mat(cl_context ctx, const SilMatrix* src, GpuMat* dst, int use_host_ptr) {
    dst->rows  = src->rows;
    dst->cols  = src->cols;
    dst->pcols = src->padded_cols;
    if (src->quant_type == SIL_QUANT_FP32) {
        dst->qs = make_ro_buf(ctx, src->f32, src->q_bytes, use_host_ptr);
        dst->scales = NULL;
    } else {
        dst->qs = make_ro_buf(ctx, src->qs, src->q_bytes, use_host_ptr);
        dst->scales = make_ro_buf(ctx, src->scales, src->s_count * sizeof(uint16_t), use_host_ptr);
    }
}

static void free_mat(GpuMat* gm) {
    if (gm->qs) g_ocl.clReleaseMemObject(gm->qs);
    if (gm->scales) g_ocl.clReleaseMemObject(gm->scales);
}


SilGpuState* gpu_state_create_kv(const SilModel* m, SilGpuBackend backend, SilKvType kv_type, const char* kernel_dir) {
    const SilConfig* cfg0 = &m->cfg;
    int32_t qd0  = cfg0->n_heads * cfg0->head_dim;
    int32_t kvd0 = cfg0->n_kv_heads * cfg0->head_dim;
    if (backend == SIL_BACKEND_GT740M_MEGA && cfg0->quant_type == SIL_QUANT_Q4_0) {
        int32_t p_d  = (cfg0->d_model + 31) & ~31;
        int32_t p_q  = (qd0 + 31) & ~31;
        int32_t p_ff = (cfg0->d_ff + 31) & ~31;
        if (p_d > 2560 || p_q > 2560 || p_ff > 2560) return NULL;
    }
    if (backend == SIL_BACKEND_HD4000_MEGA) {
        if (cfg0->d_model > 1024 || qd0 > 1024 || cfg0->d_ff > 2048 || kvd0 > 256) return NULL;
    }

    int is_intel = (backend == SIL_BACKEND_HD4000 || backend == SIL_BACKEND_HD4000_MEGA);
    int is_mega  = (backend == SIL_BACKEND_GT740M_MEGA || backend == SIL_BACKEND_HD4000_MEGA);
    SilKvType eff_kv = (kv_type == SIL_KV_INT8 && backend != SIL_BACKEND_HD4000_MEGA) ? SIL_KV_FP16 : kv_type;
    if (kv_type == SIL_KV_INT8 && eff_kv == SIL_KV_FP16) {
        fprintf(stderr, "[GPU] Note: GPU backends map INT8 KV request to packed FP16 KV cache (2.0x RAM savings).\n");
    }
    SilOclTarget target = is_intel ? SIL_DEV_INTEL_GPU : SIL_DEV_NVIDIA_GPU;
    SilGpuState* st = (SilGpuState*)calloc(1, sizeof(SilGpuState));
    st->m = m;
    st->backend = backend;
    st->kv_type = eff_kv;

    if (ocl_find_device(target, &st->plat, &st->dev, st->dev_name, sizeof(st->dev_name)) != 0) {
        fprintf(stderr, "[GPU] Failed to find target OpenCL device (backend=%d)\n", backend);
        free(st);
        return NULL;
    }

    cl_int err = 0;
    st->ctx = g_ocl.clCreateContext(NULL, 1, &st->dev, NULL, NULL, &err);
    if (!st->ctx || err != CL_SUCCESS) { free(st); return NULL; }
    st->queue = g_ocl.clCreateCommandQueue(st->ctx, st->dev, 0, &err);
    if (!st->queue || err != CL_SUCCESS) { gpu_state_free(st); return NULL; }

    char kpath[512];
    const char* kv_def = (eff_kv == SIL_KV_FP16) ? " -DSIL_GPU_KV_FP16"
                       : ((eff_kv == SIL_KV_INT8) ? " -DSIL_GPU_KV_INT8" : "");
    char bopts[256];
    if (is_intel) {
        snprintf(kpath, sizeof(kpath), "%s/hd4000_infer.cl", kernel_dir);
        snprintf(bopts, sizeof(bopts), "-cl-fast-relaxed-math -cl-mad-enable%s", kv_def);
        st->prog = ocl_build_program_from_file(st->ctx, st->dev, kpath, bopts, NULL);
    } else {
        snprintf(kpath, sizeof(kpath), "%s/gk208_infer.cl", kernel_dir);
        snprintf(bopts, sizeof(bopts),
                 "-cl-fast-relaxed-math -cl-mad-enable -cl-no-signed-zeros -cl-nv-opt-level=3 -cl-nv-maxrregcount=48%s",
                 kv_def);
        const char* ptx_cache = (eff_kv == SIL_KV_FP16) ? "build/gk208_infer_kv16.ptx" : "build/gk208_infer.ptx";
        st->prog = ocl_build_program_from_file(st->ctx, st->dev, kpath, bopts, ptx_cache);
    }
    if (!st->prog) { gpu_state_free(st); return NULL; }

    const SilConfig* c = &m->cfg;
    int zc = is_intel ? 1 : 0;
    int32_t q_dim   = c->n_heads * c->head_dim;
    int32_t kv_dim  = c->n_kv_heads * c->head_dim;
    int32_t half_hd = c->head_dim / 2;

    /* Precompute RoPE tables */
    float* rcos = (float*)malloc((size_t)c->max_seq_len * half_hd * sizeof(float));
    float* rsin = (float*)malloc((size_t)c->max_seq_len * half_hd * sizeof(float));
    sil_layer_rope_build_tables(rcos, rsin, c->max_seq_len, c->head_dim, c->rope_theta);
    st->d_rope_cos = make_ro_buf(st->ctx, rcos, (size_t)c->max_seq_len * half_hd * sizeof(float), 0);
    st->d_rope_sin = make_ro_buf(st->ctx, rsin, (size_t)c->max_seq_len * half_hd * sizeof(float), 0);
    free(rcos);
    free(rsin);

    st->d_token_emb = make_ro_buf(st->ctx, m->token_emb, (size_t)c->vocab_size * c->d_model * sizeof(float), zc);

    int batch_cap = (backend == SIL_BACKEND_GT740M) ? GPU_MAX_BATCH : 1;
    size_t kv_elem_bytes = (eff_kv == SIL_KV_FP16) ? sizeof(uint16_t)
                         : ((eff_kv == SIL_KV_INT8) ? sizeof(int8_t) : sizeof(float));
    size_t kv_buf_bytes = (eff_kv == SIL_KV_INT8)
        ? (align128((size_t)c->n_layers * c->max_seq_len * kv_dim * sizeof(int8_t))
           + (size_t)c->n_layers * c->max_seq_len * c->n_kv_heads * sizeof(float))
        : ((size_t)c->n_layers * c->max_seq_len * kv_dim * kv_elem_bytes);
    st->d_x       = make_rw_zero_buf(st->ctx, (size_t)batch_cap * pad160_f32(c->d_model), zc);
    st->d_xb      = make_rw_zero_buf(st->ctx, (size_t)batch_cap * pad160_f32(c->d_model), zc);
    st->d_xb2     = make_rw_zero_buf(st->ctx, (size_t)batch_cap * pad160_f32(q_dim), zc);
    st->d_hb      = make_rw_zero_buf(st->ctx, (size_t)batch_cap * pad160_f32(c->d_ff), zc);
    st->d_hb2     = make_rw_zero_buf(st->ctx, (size_t)batch_cap * pad160_f32(c->d_ff), zc);
    st->d_q       = make_rw_buf(st->ctx, (size_t)batch_cap * q_dim * sizeof(float), zc);
    st->d_k       = make_rw_buf(st->ctx, (size_t)batch_cap * kv_dim * sizeof(float), zc);
    st->d_v       = make_rw_buf(st->ctx, (size_t)batch_cap * kv_dim * sizeof(float), zc);
    st->d_att     = make_rw_buf(st->ctx, (size_t)batch_cap * c->n_heads * c->max_seq_len * sizeof(float), zc);
    st->d_k_cache = make_rw_buf(st->ctx, kv_buf_bytes, zc);
    st->d_v_cache = make_rw_buf(st->ctx, kv_buf_bytes, zc);
    st->d_logits  = make_rw_buf(st->ctx, (size_t)batch_cap * c->vocab_size * sizeof(float), zc);
    st->d_out_tok = make_rw_buf(st->ctx, 256u * sizeof(int32_t), zc);
    st->d_batch_toks = make_rw_buf(st->ctx, sizeof(int32_t) * GPU_MAX_BATCH, 0);
    if (!st->d_token_emb || !st->d_x || !st->d_k_cache || !st->d_v_cache || !st->d_logits || !st->d_out_tok) {
        gpu_state_free(st);
        return NULL;
    }

    if (is_mega) {
        /* Pack all weights into contiguous 128-byte aligned buffers for single-launch megakernel */
        size_t total_norms = (size_t)(2 * c->n_layers + 1) * c->d_model
                           + (c->use_subln ? (size_t)c->n_layers * (size_t)(q_dim + c->d_ff) : 0u);
        size_t total_qs = 0, total_scales = 0;
        for (int l = 0; l < c->n_layers; l++) {
            const SilLayer* L = &m->layers[l];
            const SilMatrix* mats[7] = { &L->wq, &L->wk, &L->wv, &L->wo, &L->w1, &L->w3, &L->w2 };
            for (int k = 0; k < 7; k++) {
                total_qs += align128(mats[k]->q_bytes);
                total_scales += align128(mats[k]->s_count * sizeof(uint16_t)) / sizeof(uint16_t);
            }
        }
        total_qs += align128(m->lm_head.q_bytes);
        total_scales += align128(m->lm_head.s_count * sizeof(uint16_t)) / sizeof(uint16_t);
        if (total_scales == 0) total_scales = 64;

        float* h_norms = (float*)calloc(total_norms, sizeof(float));
        uint8_t* h_qs  = (uint8_t*)calloc(total_qs, 1);
        uint16_t* h_sc = (uint16_t*)calloc(total_scales, sizeof(uint16_t));
        int32_t* h_meta = (int32_t*)calloc((size_t)c->n_layers * 18, sizeof(int32_t));

        size_t noff = 0, qoff = 0, soff = 0;
        for (int l = 0; l < c->n_layers; l++) {
            const SilLayer* L = &m->layers[l];
            int32_t* M = h_meta + l * 18;
            memcpy(h_norms + noff, L->rms_att, (size_t)c->d_model * sizeof(float));
            M[0] = (int32_t)noff; noff += c->d_model;
            memcpy(h_norms + noff, L->rms_ffn, (size_t)c->d_model * sizeof(float));
            M[1] = (int32_t)noff; noff += c->d_model;
            if (c->use_subln) {
                memcpy(h_norms + noff, L->rms_sub_att, (size_t)q_dim * sizeof(float));
                M[16] = (int32_t)noff; noff += q_dim;
                memcpy(h_norms + noff, L->rms_sub_ffn, (size_t)c->d_ff * sizeof(float));
                M[17] = (int32_t)noff; noff += c->d_ff;
            } else {
                M[16] = -1;
                M[17] = -1;
            }

            const SilMatrix* mats[7] = { &L->wq, &L->wk, &L->wv, &L->wo, &L->w1, &L->w3, &L->w2 };
            for (int k = 0; k < 7; k++) {
                M[2 + k] = (int32_t)qoff;
                M[9 + k] = (int32_t)soff;
                const void* src_q = (c->quant_type == SIL_QUANT_FP32) ? (const void*)mats[k]->f32 : (const void*)mats[k]->qs;
                memcpy(h_qs + qoff, src_q, mats[k]->q_bytes);
                qoff += align128(mats[k]->q_bytes);
                if (c->quant_type != SIL_QUANT_FP32) {
                    memcpy(h_sc + soff, mats[k]->scales, mats[k]->s_count * sizeof(uint16_t));
                    soff += align128(mats[k]->s_count * sizeof(uint16_t)) / sizeof(uint16_t);
                }
            }
        }
        memcpy(h_norms + noff, m->rms_final, (size_t)c->d_model * sizeof(float));
        st->mega_rms_final_off = (int)noff;
        st->mega_lm_qoff = (int)qoff;
        st->mega_lm_soff = (int)soff;
        const void* lm_src = (c->quant_type == SIL_QUANT_FP32) ? (const void*)m->lm_head.f32 : (const void*)m->lm_head.qs;
        memcpy(h_qs + qoff, lm_src, m->lm_head.q_bytes);
        if (c->quant_type != SIL_QUANT_FP32) {
            memcpy(h_sc + soff, m->lm_head.scales, m->lm_head.s_count * sizeof(uint16_t));
        }

        st->d_all_norms  = make_ro_buf(st->ctx, h_norms, total_norms * sizeof(float), 0);
        st->d_all_qs     = make_ro_buf(st->ctx, h_qs, total_qs, 0);
        st->d_all_scales = make_ro_buf(st->ctx, h_sc, total_scales * sizeof(uint16_t), 0);
        st->d_layer_meta = make_ro_buf(st->ctx, h_meta, (size_t)c->n_layers * 18 * sizeof(int32_t), 0);
        int zero = 0;
        st->d_bar_cnt = g_ocl.clCreateBuffer(st->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(int), &zero, &err);
        st->d_bar_gen = g_ocl.clCreateBuffer(st->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(int), &zero, &err);

        free(h_norms); free(h_qs); free(h_sc); free(h_meta);
        if (!st->d_all_norms || !st->d_all_qs || !st->d_all_scales || !st->d_layer_meta) {
            gpu_state_free(st);
            return NULL;
        }

        const char* qname = (c->quant_type == SIL_QUANT_T158) ? "t158" :
                            (c->quant_type == SIL_QUANT_Q4_0) ? "q4" : "fp32";
        char mname[64];
        snprintf(mname, sizeof(mname), "%s_megakernel_%s", is_intel ? "hd4000" : "gk208", qname);
        st->k_mega = g_ocl.clCreateKernel(st->prog, mname, &err);
        if (err != CL_SUCCESS || !st->k_mega) {
            fprintf(stderr, "[GPU] Failed to create %s: %d\n", mname, err);
            gpu_state_free(st);
            return NULL;
        }
        if (is_intel) {
            size_t max_wg = 0;
            if (g_ocl.clGetKernelWorkGroupInfo(st->k_mega, st->dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(size_t), &max_wg, NULL) == CL_SUCCESS) {
                st->mega_lws = (max_wg >= 512) ? 512 : ((max_wg >= 256) ? 256 : 128);
            } else {
                st->mega_lws = 256;
            }
        } else {
            st->mega_lws = 1024;
        }
    } else {
        st->d_rms_final = make_ro_buf(st->ctx, m->rms_final, (size_t)c->d_model * sizeof(float), zc);
        upload_mat(st->ctx, &m->lm_head, &st->d_lm_head, zc);
        st->d_layers = (GpuLayer*)calloc((size_t)c->n_layers, sizeof(GpuLayer));
        for (int l = 0; l < c->n_layers; l++) {
            const SilLayer* L = &m->layers[l];
            GpuLayer* G = &st->d_layers[l];
            G->rms_att = make_ro_buf(st->ctx, L->rms_att, (size_t)c->d_model * sizeof(float), zc);
            G->rms_ffn = make_ro_buf(st->ctx, L->rms_ffn, (size_t)c->d_model * sizeof(float), zc);
            if (c->use_subln) {
                G->rms_sub_att = make_ro_buf(st->ctx, L->rms_sub_att, (size_t)q_dim * sizeof(float), zc);
                G->rms_sub_ffn = make_ro_buf(st->ctx, L->rms_sub_ffn, (size_t)c->d_ff * sizeof(float), zc);
            }
            upload_mat(st->ctx, &L->wq, &G->wq, zc);
            upload_mat(st->ctx, &L->wk, &G->wk, zc);
            upload_mat(st->ctx, &L->wv, &G->wv, zc);
            upload_mat(st->ctx, &L->wo, &G->wo, zc);
            upload_mat(st->ctx, &L->w1, &G->w1, zc);
            upload_mat(st->ctx, &L->w3, &G->w3, zc);
            upload_mat(st->ctx, &L->w2, &G->w2, zc);
        }

        const char* suf = (backend == SIL_BACKEND_HD4000) ? "hd4000" : "sm35";
        const char* qname = (c->quant_type == SIL_QUANT_T158) ? "t158" :
                            (c->quant_type == SIL_QUANT_Q4_0) ? "q4_0" : "fp32";
        char kname[64];
        st->k_embed = g_ocl.clCreateKernel(st->prog, "embed_lookup", &err);
        snprintf(kname, sizeof(kname), "rmsnorm_%s", suf);   st->k_rmsnorm = g_ocl.clCreateKernel(st->prog, kname, &err);
        snprintf(kname, sizeof(kname), "gemv_%s_%s", qname, suf); st->k_gemv = g_ocl.clCreateKernel(st->prog, kname, &err);
        snprintf(kname, sizeof(kname), "ffn_gate_up_%s_%s", qname, suf); st->k_ffn_gate_up = g_ocl.clCreateKernel(st->prog, kname, &err);
        snprintf(kname, sizeof(kname), "rope_kv_write_%s", suf); st->k_rope_kv = g_ocl.clCreateKernel(st->prog, kname, &err);
        snprintf(kname, sizeof(kname), "qknorm_vres_%s", suf);   st->k_qknorm_vres = g_ocl.clCreateKernel(st->prog, kname, &err);
        snprintf(kname, sizeof(kname), "gqa_attn_%s", suf);      st->k_attn = g_ocl.clCreateKernel(st->prog, kname, &err);
        snprintf(kname, sizeof(kname), "swiglu_%s", suf);        st->k_swiglu = g_ocl.clCreateKernel(st->prog, kname, &err);
        snprintf(kname, sizeof(kname), "softcap_logits_%s", suf);st->k_softcap = g_ocl.clCreateKernel(st->prog, kname, &err);
        snprintf(kname, sizeof(kname), "argmax_%s", suf);        st->k_argmax = g_ocl.clCreateKernel(st->prog, kname, &err);

        if (backend == SIL_BACKEND_GT740M) {
            st->k_embed_batch   = g_ocl.clCreateKernel(st->prog, "embed_batch_sm35", &err);
            st->k_rmsnorm_batch = g_ocl.clCreateKernel(st->prog, "rmsnorm_batch_sm35", &err);
            snprintf(kname, sizeof(kname), "gemm_batch_%s_sm35", qname);
            st->k_gemm_batch    = g_ocl.clCreateKernel(st->prog, kname, &err);
            st->k_rope_kv_batch     = g_ocl.clCreateKernel(st->prog, "rope_kv_batch_sm35", &err);
            st->k_qknorm_vres_batch = g_ocl.clCreateKernel(st->prog, "qknorm_vres_batch_sm35", &err);
            st->k_attn_batch        = g_ocl.clCreateKernel(st->prog, "gqa_attn_batch_sm35", &err);
            st->k_swiglu_batch      = g_ocl.clCreateKernel(st->prog, "swiglu_batch_sm35", &err);
            st->k_argmax_batch      = g_ocl.clCreateKernel(st->prog, "argmax_batch_sm35", &err);
        }
    }

    return st;
}

SilGpuState* gpu_state_create(const SilModel* m, SilGpuBackend backend, const char* kernel_dir) {
    return gpu_state_create_kv(m, backend, SIL_KV_FP32, kernel_dir);
}

void gpu_state_free(SilGpuState* st) {
    if (!st) return;
    if (st->k_embed) g_ocl.clReleaseKernel(st->k_embed);
    if (st->k_rmsnorm) g_ocl.clReleaseKernel(st->k_rmsnorm);
    if (st->k_gemv) g_ocl.clReleaseKernel(st->k_gemv);
    if (st->k_ffn_gate_up) g_ocl.clReleaseKernel(st->k_ffn_gate_up);
    if (st->k_rope_kv) g_ocl.clReleaseKernel(st->k_rope_kv);
    if (st->k_qknorm_vres) g_ocl.clReleaseKernel(st->k_qknorm_vres);
    if (st->k_attn) g_ocl.clReleaseKernel(st->k_attn);
    if (st->k_swiglu) g_ocl.clReleaseKernel(st->k_swiglu);
    if (st->k_softcap) g_ocl.clReleaseKernel(st->k_softcap);
    if (st->k_argmax) g_ocl.clReleaseKernel(st->k_argmax);
    if (st->k_embed_batch) g_ocl.clReleaseKernel(st->k_embed_batch);
    if (st->k_rmsnorm_batch) g_ocl.clReleaseKernel(st->k_rmsnorm_batch);
    if (st->k_gemm_batch) g_ocl.clReleaseKernel(st->k_gemm_batch);
    if (st->k_rope_kv_batch) g_ocl.clReleaseKernel(st->k_rope_kv_batch);
    if (st->k_qknorm_vres_batch) g_ocl.clReleaseKernel(st->k_qknorm_vres_batch);
    if (st->k_attn_batch) g_ocl.clReleaseKernel(st->k_attn_batch);
    if (st->k_swiglu_batch) g_ocl.clReleaseKernel(st->k_swiglu_batch);
    if (st->k_argmax_batch) g_ocl.clReleaseKernel(st->k_argmax_batch);
    if (st->k_mega) g_ocl.clReleaseKernel(st->k_mega);

    if (st->d_layers) {
        for (int l = 0; l < st->m->cfg.n_layers; l++) {
            GpuLayer* G = &st->d_layers[l];
            if (G->rms_att) g_ocl.clReleaseMemObject(G->rms_att);
            if (G->rms_ffn) g_ocl.clReleaseMemObject(G->rms_ffn);
            if (G->rms_sub_att) g_ocl.clReleaseMemObject(G->rms_sub_att);
            if (G->rms_sub_ffn) g_ocl.clReleaseMemObject(G->rms_sub_ffn);
            free_mat(&G->wq); free_mat(&G->wk); free_mat(&G->wv); free_mat(&G->wo);
            free_mat(&G->w1); free_mat(&G->w3); free_mat(&G->w2);
        }
        free(st->d_layers);
    }
    free_mat(&st->d_lm_head);
    if (st->d_rms_final) g_ocl.clReleaseMemObject(st->d_rms_final);
    if (st->d_all_norms) g_ocl.clReleaseMemObject(st->d_all_norms);
    if (st->d_all_qs) g_ocl.clReleaseMemObject(st->d_all_qs);
    if (st->d_all_scales) g_ocl.clReleaseMemObject(st->d_all_scales);
    if (st->d_layer_meta) g_ocl.clReleaseMemObject(st->d_layer_meta);
    if (st->d_bar_cnt) g_ocl.clReleaseMemObject(st->d_bar_cnt);
    if (st->d_bar_gen) g_ocl.clReleaseMemObject(st->d_bar_gen);

    if (st->d_token_emb) g_ocl.clReleaseMemObject(st->d_token_emb);
    if (st->d_rope_cos) g_ocl.clReleaseMemObject(st->d_rope_cos);
    if (st->d_rope_sin) g_ocl.clReleaseMemObject(st->d_rope_sin);
    if (st->d_x) g_ocl.clReleaseMemObject(st->d_x);
    if (st->d_xb) g_ocl.clReleaseMemObject(st->d_xb);
    if (st->d_xb2) g_ocl.clReleaseMemObject(st->d_xb2);
    if (st->d_hb) g_ocl.clReleaseMemObject(st->d_hb);
    if (st->d_hb2) g_ocl.clReleaseMemObject(st->d_hb2);
    if (st->d_q) g_ocl.clReleaseMemObject(st->d_q);
    if (st->d_k) g_ocl.clReleaseMemObject(st->d_k);
    if (st->d_v) g_ocl.clReleaseMemObject(st->d_v);
    if (st->d_att) g_ocl.clReleaseMemObject(st->d_att);
    if (st->d_k_cache) g_ocl.clReleaseMemObject(st->d_k_cache);
    if (st->d_v_cache) g_ocl.clReleaseMemObject(st->d_v_cache);
    if (st->d_logits) g_ocl.clReleaseMemObject(st->d_logits);
    if (st->d_out_tok) g_ocl.clReleaseMemObject(st->d_out_tok);
    if (st->d_batch_toks) g_ocl.clReleaseMemObject(st->d_batch_toks);

    if (st->prog) g_ocl.clReleaseProgram(st->prog);
    if (st->queue) g_ocl.clReleaseCommandQueue(st->queue);
    if (st->ctx) g_ocl.clReleaseContext(st->ctx);
    free(st);
}

void gpu_state_reset_kv(SilGpuState* st) {
    if (!st) return;
    if (st->backend == SIL_BACKEND_GT740M_MEGA) {
        int zero = 0;
        g_ocl.clEnqueueWriteBuffer(st->queue, st->d_bar_cnt, CL_FALSE, 0, sizeof(int), &zero, 0, NULL, NULL);
        g_ocl.clFinish(st->queue);
    }
}

void gpu_warmup(SilGpuState* st) {
    if (!st) return;
    float dummy[4];
    for (int i = 0; i < 6; i++) {
        gpu_forward_token(st, 0, 0, NULL);
    }
    (void)dummy;
    gpu_state_reset_kv(st);
}


#endif /* SIL_HAVE_OPENCL */
