#include "backends/opencl/gpu_engine.h"
#include "core/platform.h"
#if SIL_HAVE_OPENCL
#include "backends/opencl/ocl_dyn.h"
#include "layers/rope.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GPU_MAX_BATCH 8

typedef struct {
    cl_mem qs;
    cl_mem scales;
    int32_t rows, cols, pcols;
} GpuMat;

typedef struct {
    cl_mem rms_att, rms_ffn;
    cl_mem rms_sub_att, rms_sub_ffn;
    GpuMat wq, wk, wv, wo, w1, w3, w2;
} GpuLayer;

struct SilGpuState {
    const SilModel* m;
    SilGpuBackend backend;
    SilKvType kv_type;
    char dev_name[256];

    cl_platform_id   plat;
    cl_device_id     dev;
    cl_context       ctx;
    cl_command_queue queue;
    cl_program       prog;

    /* Per-tensor buffers for Fused / HD4000 backends */
    cl_mem d_token_emb;
    cl_mem d_rms_final;
    GpuMat d_lm_head;
    GpuLayer* d_layers;

    /* Packed mega buffers (GT740M_MEGA) */
    cl_mem d_all_norms;
    cl_mem d_all_qs;
    cl_mem d_all_scales;
    cl_mem d_layer_meta;
    cl_mem d_bar_cnt;
    cl_mem d_bar_gen;
    int    mega_lm_qoff;
    int    mega_lm_soff;
    int    mega_rms_final_off;
    size_t mega_lws;

    /* Shared activation & KV buffers (sized for GPU_MAX_BATCH) */
    cl_mem d_rope_cos, d_rope_sin;
    cl_mem d_x, d_xb, d_xb2, d_hb, d_hb2, d_q, d_k, d_v;
    cl_mem d_att, d_k_cache, d_v_cache, d_logits, d_out_tok, d_batch_toks;

    /* Zero-copy pinned host pointers for HD4000 readback */
    void*  zero_logits_ptr;
    void*  zero_tok_ptr;

    /* Kernels */
    cl_kernel k_embed, k_rmsnorm, k_gemv, k_ffn_gate_up, k_rope_kv, k_qknorm_vres, k_attn, k_swiglu, k_softcap, k_argmax;
    cl_kernel k_embed_batch, k_rmsnorm_batch, k_gemm_batch, k_rope_kv_batch, k_qknorm_vres_batch, k_attn_batch, k_swiglu_batch, k_argmax_batch;
    cl_kernel k_mega;
};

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

static size_t align128(size_t v) { return (v + 127u) & ~127u; }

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

static void enqueue_gemv(SilGpuState* st, const GpuMat* gm, cl_mem x, cl_mem y, int add_res) {
    int quant = st->m->cfg.quant_type;
    cl_kernel k = st->k_gemv;
    int arg = 0;
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &gm->qs);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &gm->scales);
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &x);
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &y);
    g_ocl.clSetKernelArg(k, arg++, sizeof(int), &gm->rows);
    g_ocl.clSetKernelArg(k, arg++, sizeof(int), &gm->cols);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, arg++, sizeof(int), &gm->pcols);
    g_ocl.clSetKernelArg(k, arg++, sizeof(int), &add_res);

    size_t lws = (st->backend == SIL_BACKEND_HD4000) ? 128 : 256;
    size_t rows_per_wg;
    if (st->backend == SIL_BACKEND_HD4000) {
        rows_per_wg = (quant == SIL_QUANT_T158) ? 32 : ((quant == SIL_QUANT_Q4_0) ? 16 : 8);
    } else {
        rows_per_wg = (quant == SIL_QUANT_T158) ? 64 : (quant == SIL_QUANT_Q4_0 ? 32 : 8);
    }
    size_t gws = ((size_t)(gm->rows + rows_per_wg - 1) / rows_per_wg) * lws;
    g_ocl.clEnqueueNDRangeKernel(st->queue, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void enqueue_ffn_gate_up(SilGpuState* st, const GpuMat* w1, const GpuMat* w3, cl_mem x, cl_mem y) {
    int quant = st->m->cfg.quant_type;
    cl_kernel k = st->k_ffn_gate_up;
    int arg = 0;
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &w1->qs);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &w1->scales);
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &w3->qs);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &w3->scales);
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &x);
    g_ocl.clSetKernelArg(k, arg++, sizeof(cl_mem), &y);
    g_ocl.clSetKernelArg(k, arg++, sizeof(int), &w1->rows);
    g_ocl.clSetKernelArg(k, arg++, sizeof(int), &w1->cols);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, arg++, sizeof(int), &w1->pcols);

    size_t lws = (st->backend == SIL_BACKEND_HD4000) ? 128 : 256;
    size_t rows_per_wg;
    if (st->backend == SIL_BACKEND_HD4000) {
        rows_per_wg = (quant == SIL_QUANT_T158) ? 32 : ((quant == SIL_QUANT_Q4_0) ? 16 : 8);
    } else {
        rows_per_wg = (quant == SIL_QUANT_T158) ? 64 : (quant == SIL_QUANT_Q4_0 ? 32 : 8);
    }
    size_t gws = ((size_t)(w1->rows + rows_per_wg - 1) / rows_per_wg) * lws;
    g_ocl.clEnqueueNDRangeKernel(st->queue, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static void gpu_enqueue_mega_steps(SilGpuState* st, int32_t start_tok, int32_t start_pos, int n_steps_arg) {
    const SilConfig* c = &st->m->cfg;
    cl_kernel k = st->k_mega;
    int a = 0;
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_token_emb);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_all_norms);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_all_qs);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_all_scales);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_layer_meta);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_rope_cos);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_rope_sin);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_x);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_xb);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_xb2);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_hb);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_hb2);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_q);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_k);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_v);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_att);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_k_cache);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_v_cache);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_logits);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_bar_cnt);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_bar_gen);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &st->d_out_tok);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &start_tok);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &start_pos);
    int af = (int)c->arch_flags;
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &af);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->vocab_size);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->d_model);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->n_layers);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->n_heads);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->n_kv_heads);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->head_dim);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->d_ff);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &c->max_seq_len);
    g_ocl.clSetKernelArg(k, a++, sizeof(float), &c->rms_eps);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &st->mega_lm_qoff);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &st->mega_lm_soff);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &st->mega_rms_final_off);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &n_steps_arg);

    size_t lws = st->mega_lws ? st->mega_lws : 256;
    size_t gws = (st->backend == SIL_BACKEND_GT740M_MEGA) ? 2048 : lws;
    g_ocl.clEnqueueNDRangeKernel(st->queue, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

int gpu_forward_tokens_mega(SilGpuState* st, int32_t start_tok, int32_t start_pos, int n_steps, int32_t* out_toks) {
    if (!st || (st->backend != SIL_BACKEND_GT740M_MEGA && st->backend != SIL_BACKEND_HD4000_MEGA) || !out_toks) return -1;
    const SilConfig* c = &st->m->cfg;
    if (n_steps < 1 || n_steps > 256 || start_pos < 0 || start_pos + n_steps > c->max_seq_len) return -1;
    if (start_tok < 0 || start_tok >= c->vocab_size) start_tok = 0;

    gpu_enqueue_mega_steps(st, start_tok, start_pos, n_steps);
    g_ocl.clEnqueueReadBuffer(st->queue, st->d_out_tok, CL_TRUE, 0, (size_t)n_steps * sizeof(int32_t), out_toks, 0, NULL, NULL);
    return 0;
}

/* Shale-bespoke FFN enqueue: fused W1 + gate-driven W3 ReLU^2 zero-skipping */
static void gpu_enqueue_ffn_shale_relu2(SilGpuState* st, const GpuLayer* G) {
    enqueue_ffn_gate_up(st, &G->w1, &G->w3, st->d_xb, st->d_hb);
}

/* External-model compatibility FFN enqueue: dense W1 + W3 + SiLU SwiGLU */
static void gpu_enqueue_ffn_compat_silu(SilGpuState* st, const GpuLayer* G) {
    const SilConfig* c = &st->m->cfg;
    enqueue_gemv(st, &G->w1, st->d_xb, st->d_hb, 0);
    enqueue_gemv(st, &G->w3, st->d_xb, st->d_hb2, 0);
    int use_silu = 1;
    g_ocl.clSetKernelArg(st->k_swiglu, 0, sizeof(cl_mem), &st->d_hb);
    g_ocl.clSetKernelArg(st->k_swiglu, 1, sizeof(cl_mem), &st->d_hb2);
    g_ocl.clSetKernelArg(st->k_swiglu, 2, sizeof(int), &c->d_ff);
    g_ocl.clSetKernelArg(st->k_swiglu, 3, sizeof(int), &use_silu);
    size_t l_sg = (st->backend == SIL_BACKEND_HD4000) ? 128 : 256;
    size_t g_sg = ((size_t)(c->d_ff + l_sg - 1) / l_sg) * l_sg;
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_swiglu, 1, NULL, &g_sg, &l_sg, 0, NULL, NULL);
}

int32_t gpu_forward_token(SilGpuState* st, int32_t token, int32_t pos, float* out_logits) {
    const SilConfig* c = &st->m->cfg;
    if (token < 0 || token >= c->vocab_size) token = 0;

    if (st->backend == SIL_BACKEND_GT740M_MEGA || st->backend == SIL_BACKEND_HD4000_MEGA) {
        int32_t out_tok = 0;
        gpu_forward_tokens_mega(st, token, pos, 1, &out_tok);
        if (out_logits) {
            g_ocl.clEnqueueReadBuffer(st->queue, st->d_logits, CL_TRUE, 0, (size_t)c->vocab_size * sizeof(float), out_logits, 0, NULL, NULL);
        }
        return out_tok;
    }

    int32_t d = c->d_model;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int32_t half_hd = c->head_dim / 2;
    size_t lws_norm = (st->backend == SIL_BACKEND_HD4000) ? 128 : 256;
    size_t lws_attn = (st->backend == SIL_BACKEND_HD4000) ? 64 : 32;

    /* 1. Embedding lookup */
    g_ocl.clSetKernelArg(st->k_embed, 0, sizeof(cl_mem), &st->d_token_emb);
    g_ocl.clSetKernelArg(st->k_embed, 1, sizeof(cl_mem), &st->d_x);
    g_ocl.clSetKernelArg(st->k_embed, 2, sizeof(int), &token);
    g_ocl.clSetKernelArg(st->k_embed, 3, sizeof(int), &d);
    size_t g_emb = ((size_t)(d + 127) / 128) * 128;
    size_t l_emb = 128;
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_embed, 1, NULL, &g_emb, &l_emb, 0, NULL, NULL);

    for (int l = 0; l < c->n_layers; l++) {
        const GpuLayer* G = &st->d_layers[l];
        int layer_kv_off = l * c->max_seq_len * kv_dim;

        /* RMSNorm att */
        g_ocl.clSetKernelArg(st->k_rmsnorm, 0, sizeof(cl_mem), &st->d_x);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 1, sizeof(cl_mem), &G->rms_att);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 2, sizeof(cl_mem), &st->d_xb);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 3, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 4, sizeof(float), &c->rms_eps);
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm, 1, NULL, &lws_norm, &lws_norm, 0, NULL, NULL);

        /* Q, K, V */
        enqueue_gemv(st, &G->wq, st->d_xb, st->d_q, 0);
        enqueue_gemv(st, &G->wk, st->d_xb, st->d_k, 0);
        enqueue_gemv(st, &G->wv, st->d_xb, st->d_v, 0);

        /* RoPE + KV write */
        int a = 0;
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_q);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_k);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_v);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_k_cache);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_v_cache);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_rope_cos);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(cl_mem), &st->d_rope_sin);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(int), &pos);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(int), &c->n_heads);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(int), &c->n_kv_heads);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(int), &c->head_dim);
        g_ocl.clSetKernelArg(st->k_rope_kv, a++, sizeof(int), &layer_kv_off);
        size_t l_rk = 64;
        size_t g_rk = ((size_t)(c->n_heads * half_hd + 63) / 64) * 64;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rope_kv, 1, NULL, &g_rk, &l_rk, 0, NULL, NULL);

        if (c->arch_flags & (SIL_FLAG_QKNORM | SIL_FLAG_VRES)) {
            int af = (int)c->arch_flags;
            int qa = 0;
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(cl_mem), &st->d_q);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(cl_mem), &st->d_k);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(cl_mem), &st->d_k_cache);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(cl_mem), &st->d_v_cache);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(cl_mem), &st->d_v);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &pos);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &c->n_heads);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &c->n_kv_heads);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &c->head_dim);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &layer_kv_off);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &l);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(int), &af);
            g_ocl.clSetKernelArg(st->k_qknorm_vres, qa++, sizeof(float), &c->rms_eps);
            size_t l_qv = (st->backend == SIL_BACKEND_HD4000) ? 64 : 32;
            size_t g_qv = (size_t)c->n_heads * l_qv;
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_qknorm_vres, 1, NULL, &g_qv, &l_qv, 0, NULL, NULL);
        }

        /* GQA Attention */
        a = 0;
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(cl_mem), &st->d_q);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(cl_mem), &st->d_k_cache);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(cl_mem), &st->d_v_cache);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(cl_mem), &st->d_xb2);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &pos);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &c->n_heads);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &c->n_kv_heads);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &c->head_dim);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &layer_kv_off);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(cl_mem), &st->d_att);
        g_ocl.clSetKernelArg(st->k_attn, a++, sizeof(int), &c->max_seq_len);
        size_t g_att = (size_t)c->n_heads * lws_attn;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_attn, 1, NULL, &g_att, &lws_attn, 0, NULL, NULL);

        /* SubLN att + O-proj + residual */
        if (c->use_subln) {
            int qd = c->n_heads * c->head_dim;
            g_ocl.clSetKernelArg(st->k_rmsnorm, 0, sizeof(cl_mem), &st->d_xb2);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 1, sizeof(cl_mem), &G->rms_sub_att);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 2, sizeof(cl_mem), &st->d_xb2);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 3, sizeof(int), &qd);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 4, sizeof(float), &c->rms_eps);
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm, 1, NULL, &lws_norm, &lws_norm, 0, NULL, NULL);
        }
        enqueue_gemv(st, &G->wo, st->d_xb2, st->d_x, 1);

        /* RMSNorm FFN */
        g_ocl.clSetKernelArg(st->k_rmsnorm, 0, sizeof(cl_mem), &st->d_x);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 1, sizeof(cl_mem), &G->rms_ffn);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 2, sizeof(cl_mem), &st->d_xb);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 3, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm, 4, sizeof(float), &c->rms_eps);
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm, 1, NULL, &lws_norm, &lws_norm, 0, NULL, NULL);

        /* Shale bespoke sparse ReLU^2-GLU vs external-model SiLU SwiGLU + SubLN ffn + W2 residual */
        if (c->arch_flags & SIL_FLAG_SILU) {
            gpu_enqueue_ffn_compat_silu(st, G);
        } else {
            gpu_enqueue_ffn_shale_relu2(st, G);
        }
        if (c->use_subln) {
            g_ocl.clSetKernelArg(st->k_rmsnorm, 0, sizeof(cl_mem), &st->d_hb);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 1, sizeof(cl_mem), &G->rms_sub_ffn);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 2, sizeof(cl_mem), &st->d_hb);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 3, sizeof(int), &c->d_ff);
            g_ocl.clSetKernelArg(st->k_rmsnorm, 4, sizeof(float), &c->rms_eps);
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm, 1, NULL, &lws_norm, &lws_norm, 0, NULL, NULL);
        }
        enqueue_gemv(st, &G->w2, st->d_hb, st->d_x, 1);
    }

    /* Final RMSNorm + LM Head + Argmax */
    g_ocl.clSetKernelArg(st->k_rmsnorm, 0, sizeof(cl_mem), &st->d_x);
    g_ocl.clSetKernelArg(st->k_rmsnorm, 1, sizeof(cl_mem), &st->d_rms_final);
    g_ocl.clSetKernelArg(st->k_rmsnorm, 2, sizeof(cl_mem), &st->d_xb);
    g_ocl.clSetKernelArg(st->k_rmsnorm, 3, sizeof(int), &d);
    g_ocl.clSetKernelArg(st->k_rmsnorm, 4, sizeof(float), &c->rms_eps);
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm, 1, NULL, &lws_norm, &lws_norm, 0, NULL, NULL);

    enqueue_gemv(st, &st->d_lm_head, st->d_xb, st->d_logits, 0);

    if (c->arch_flags & SIL_FLAG_SOFTCAP) {
        float sc_val = SIL_SOFTCAP_VAL;
        g_ocl.clSetKernelArg(st->k_softcap, 0, sizeof(cl_mem), &st->d_logits);
        g_ocl.clSetKernelArg(st->k_softcap, 1, sizeof(int), &c->vocab_size);
        g_ocl.clSetKernelArg(st->k_softcap, 2, sizeof(float), &sc_val);
        size_t l_sc = 256, g_sc = ((size_t)(c->vocab_size + 255) / 256) * 256;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_softcap, 1, NULL, &g_sc, &l_sc, 0, NULL, NULL);
    }

    g_ocl.clSetKernelArg(st->k_argmax, 0, sizeof(cl_mem), &st->d_logits);
    g_ocl.clSetKernelArg(st->k_argmax, 1, sizeof(cl_mem), &st->d_out_tok);
    g_ocl.clSetKernelArg(st->k_argmax, 2, sizeof(int), &c->vocab_size);
    size_t g_am = (st->backend == SIL_BACKEND_HD4000) ? 128 : 512;
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_argmax, 1, NULL, &g_am, &g_am, 0, NULL, NULL);

    int32_t out_tok = 0;
    if (st->backend == SIL_BACKEND_HD4000) {
        cl_int err = 0;
        int32_t* ptok = (int32_t*)g_ocl.clEnqueueMapBuffer(st->queue, st->d_out_tok, CL_TRUE, CL_MAP_READ, 0, sizeof(int32_t), 0, NULL, NULL, &err);
        out_tok = *ptok;
        g_ocl.clEnqueueUnmapMemObject(st->queue, st->d_out_tok, ptok, 0, NULL, NULL);
        if (out_logits) {
            float* plog = (float*)g_ocl.clEnqueueMapBuffer(st->queue, st->d_logits, CL_TRUE, CL_MAP_READ, 0, (size_t)c->vocab_size * sizeof(float), 0, NULL, NULL, &err);
            memcpy(out_logits, plog, (size_t)c->vocab_size * sizeof(float));
            g_ocl.clEnqueueUnmapMemObject(st->queue, st->d_logits, plog, 0, NULL, NULL);
        }
    } else {
        g_ocl.clEnqueueReadBuffer(st->queue, st->d_out_tok, CL_TRUE, 0, sizeof(int32_t), &out_tok, 0, NULL, NULL);
        if (out_logits) {
            g_ocl.clEnqueueReadBuffer(st->queue, st->d_logits, CL_TRUE, 0, (size_t)c->vocab_size * sizeof(float), out_logits, 0, NULL, NULL);
        }
    }
    return out_tok;
}

static void enqueue_gemm_batch(SilGpuState* st, const GpuMat* gm, cl_mem X, cl_mem Y, int K, int sx, int sy, int add_res) {
    int quant = st->m->cfg.quant_type;
    cl_kernel k = st->k_gemm_batch;
    int a = 0;
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &gm->qs);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &gm->scales);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &X);
    g_ocl.clSetKernelArg(k, a++, sizeof(cl_mem), &Y);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &gm->rows);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &gm->cols);
    if (quant != SIL_QUANT_FP32) g_ocl.clSetKernelArg(k, a++, sizeof(int), &gm->pcols);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &K);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &sx);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &sy);
    g_ocl.clSetKernelArg(k, a++, sizeof(int), &add_res);

    size_t lws = 256;
    size_t rows_per_wg = (quant == SIL_QUANT_T158) ? 64 : (quant == SIL_QUANT_Q4_0 ? 32 : 8);
    size_t gws = ((size_t)(gm->rows + rows_per_wg - 1) / rows_per_wg) * lws;
    g_ocl.clEnqueueNDRangeKernel(st->queue, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
}

static int gpu_forward_batch_core(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, int skip_lm_head) {
    if (!st || st->backend != SIL_BACKEND_GT740M || K < 1 || K > GPU_MAX_BATCH) return -1;
    const SilConfig* c = &st->m->cfg;
    int32_t d = c->d_model;
    int32_t q_dim = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;

    g_ocl.clEnqueueWriteBuffer(st->queue, st->d_batch_toks, CL_FALSE, 0, (size_t)K * sizeof(int32_t), tokens, 0, NULL, NULL);
    g_ocl.clSetKernelArg(st->k_embed_batch, 0, sizeof(cl_mem), &st->d_token_emb);
    g_ocl.clSetKernelArg(st->k_embed_batch, 1, sizeof(cl_mem), &st->d_x);
    g_ocl.clSetKernelArg(st->k_embed_batch, 2, sizeof(cl_mem), &st->d_batch_toks);
    g_ocl.clSetKernelArg(st->k_embed_batch, 3, sizeof(int), &d);
    g_ocl.clSetKernelArg(st->k_embed_batch, 4, sizeof(int), &K);
    size_t l_eb = 128, g_eb = ((size_t)(K * d + 127) / 128) * 128;
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_embed_batch, 1, NULL, &g_eb, &l_eb, 0, NULL, NULL);

    size_t l_norm = 256, g_norm = (size_t)K * 256;
    for (int l = 0; l < c->n_layers; l++) {
        const GpuLayer* G = &st->d_layers[l];
        int layer_kv_off = l * c->max_seq_len * kv_dim;

        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 0, sizeof(cl_mem), &st->d_x);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 1, sizeof(cl_mem), &G->rms_att);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 2, sizeof(cl_mem), &st->d_xb);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 3, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 4, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 5, sizeof(float), &c->rms_eps);
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm_batch, 1, NULL, &g_norm, &l_norm, 0, NULL, NULL);

        enqueue_gemm_batch(st, &G->wq, st->d_xb, st->d_q, K, d, q_dim, 0);
        enqueue_gemm_batch(st, &G->wk, st->d_xb, st->d_k, K, d, kv_dim, 0);
        enqueue_gemm_batch(st, &G->wv, st->d_xb, st->d_v, K, d, kv_dim, 0);

        int a = 0;
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_q);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_k);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_v);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_k_cache);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_v_cache);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_rope_cos);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(cl_mem), &st->d_rope_sin);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &start_pos);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &K);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &c->n_heads);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &c->n_kv_heads);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &c->head_dim);
        g_ocl.clSetKernelArg(st->k_rope_kv_batch, a++, sizeof(int), &layer_kv_off);
        size_t l_rk = 128, g_rk = (size_t)K * 128;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rope_kv_batch, 1, NULL, &g_rk, &l_rk, 0, NULL, NULL);

        if (c->arch_flags & (SIL_FLAG_QKNORM | SIL_FLAG_VRES)) {
            int af = (int)c->arch_flags;
            int qa = 0;
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(cl_mem), &st->d_q);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(cl_mem), &st->d_k);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(cl_mem), &st->d_k_cache);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(cl_mem), &st->d_v_cache);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(cl_mem), &st->d_v);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &start_pos);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &K);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &c->n_heads);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &c->n_kv_heads);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &c->head_dim);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &layer_kv_off);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &l);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(int), &af);
            g_ocl.clSetKernelArg(st->k_qknorm_vres_batch, qa++, sizeof(float), &c->rms_eps);
            size_t l_qb = 32, g_qb = (size_t)K * c->n_heads * 32;
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_qknorm_vres_batch, 1, NULL, &g_qb, &l_qb, 0, NULL, NULL);
        }

        a = 0;
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(cl_mem), &st->d_q);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(cl_mem), &st->d_k_cache);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(cl_mem), &st->d_v_cache);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(cl_mem), &st->d_xb2);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &start_pos);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &K);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &c->n_heads);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &c->n_kv_heads);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &c->head_dim);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &layer_kv_off);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(cl_mem), &st->d_att);
        g_ocl.clSetKernelArg(st->k_attn_batch, a++, sizeof(int), &c->max_seq_len);
        size_t l_ab = 32, g_ab = (size_t)K * c->n_heads * 32;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_attn_batch, 1, NULL, &g_ab, &l_ab, 0, NULL, NULL);

        if (c->use_subln) {
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 0, sizeof(cl_mem), &st->d_xb2);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 1, sizeof(cl_mem), &G->rms_sub_att);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 2, sizeof(cl_mem), &st->d_xb2);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 3, sizeof(int), &q_dim);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 4, sizeof(int), &q_dim);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 5, sizeof(float), &c->rms_eps);
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm_batch, 1, NULL, &g_norm, &l_norm, 0, NULL, NULL);
        }
        enqueue_gemm_batch(st, &G->wo, st->d_xb2, st->d_x, K, q_dim, d, 1);

        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 0, sizeof(cl_mem), &st->d_x);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 1, sizeof(cl_mem), &G->rms_ffn);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 2, sizeof(cl_mem), &st->d_xb);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 3, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 4, sizeof(int), &d);
        g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 5, sizeof(float), &c->rms_eps);
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm_batch, 1, NULL, &g_norm, &l_norm, 0, NULL, NULL);

        enqueue_gemm_batch(st, &G->w1, st->d_xb, st->d_hb,  K, d, c->d_ff, 0);
        enqueue_gemm_batch(st, &G->w3, st->d_xb, st->d_hb2, K, d, c->d_ff, 0);

        int use_silu = (c->arch_flags & SIL_FLAG_SILU) ? 1 : 0;
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 0, sizeof(cl_mem), &st->d_hb);
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 1, sizeof(cl_mem), &st->d_hb2);
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 2, sizeof(int), &c->d_ff);
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 3, sizeof(int), &c->d_ff);
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 4, sizeof(int), &K);
        g_ocl.clSetKernelArg(st->k_swiglu_batch, 5, sizeof(int), &use_silu);
        size_t l_sb = 256, g_sb = ((size_t)(c->d_ff + 255) / 256) * 256;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_swiglu_batch, 1, NULL, &g_sb, &l_sb, 0, NULL, NULL);

        if (c->use_subln) {
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 0, sizeof(cl_mem), &st->d_hb);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 1, sizeof(cl_mem), &G->rms_sub_ffn);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 2, sizeof(cl_mem), &st->d_hb);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 3, sizeof(int), &c->d_ff);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 4, sizeof(int), &c->d_ff);
            g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 5, sizeof(float), &c->rms_eps);
            g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm_batch, 1, NULL, &g_norm, &l_norm, 0, NULL, NULL);
        }
        enqueue_gemm_batch(st, &G->w2, st->d_hb, st->d_x, K, c->d_ff, d, 1);
    }
    if (skip_lm_head) return 0;

    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 0, sizeof(cl_mem), &st->d_x);
    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 1, sizeof(cl_mem), &st->d_rms_final);
    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 2, sizeof(cl_mem), &st->d_xb);
    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 3, sizeof(int), &d);
    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 4, sizeof(int), &d);
    g_ocl.clSetKernelArg(st->k_rmsnorm_batch, 5, sizeof(float), &c->rms_eps);
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_rmsnorm_batch, 1, NULL, &g_norm, &l_norm, 0, NULL, NULL);

    enqueue_gemm_batch(st, &st->d_lm_head, st->d_xb, st->d_logits, K, d, c->vocab_size, 0);
    if (c->arch_flags & SIL_FLAG_SOFTCAP) {
        int total_l = K * c->vocab_size;
        float sc_val = SIL_SOFTCAP_VAL;
        g_ocl.clSetKernelArg(st->k_softcap, 0, sizeof(cl_mem), &st->d_logits);
        g_ocl.clSetKernelArg(st->k_softcap, 1, sizeof(int), &total_l);
        g_ocl.clSetKernelArg(st->k_softcap, 2, sizeof(float), &sc_val);
        size_t l_sc = 256, g_sc = ((size_t)(total_l + 255) / 256) * 256;
        g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_softcap, 1, NULL, &g_sc, &l_sc, 0, NULL, NULL);
    }
    return 0;
}

int gpu_forward_batch_submit(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, float* out_logits_batch) {
    int rc = gpu_forward_batch_core(st, tokens, K, start_pos, 0);
    if (rc != 0) return rc;
    g_ocl.clEnqueueReadBuffer(st->queue, st->d_logits, CL_FALSE, 0,
        (size_t)K * st->m->cfg.vocab_size * sizeof(float), out_logits_batch, 0, NULL, NULL);
    g_ocl.clFlush(st->queue);
    return 0;
}

int gpu_forward_batch_tokens_submit(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, int32_t* out_toks_batch) {
    int rc = gpu_forward_batch_core(st, tokens, K, start_pos, 0);
    if (rc != 0) return rc;
    const SilConfig* c = &st->m->cfg;
    g_ocl.clSetKernelArg(st->k_argmax_batch, 0, sizeof(cl_mem), &st->d_logits);
    g_ocl.clSetKernelArg(st->k_argmax_batch, 1, sizeof(cl_mem), &st->d_out_tok);
    g_ocl.clSetKernelArg(st->k_argmax_batch, 2, sizeof(int), &K);
    g_ocl.clSetKernelArg(st->k_argmax_batch, 3, sizeof(int), &c->vocab_size);
    size_t l_ab = 256, g_ab = (size_t)K * 256u;
    g_ocl.clEnqueueNDRangeKernel(st->queue, st->k_argmax_batch, 1, NULL, &g_ab, &l_ab, 0, NULL, NULL);
    g_ocl.clEnqueueReadBuffer(st->queue, st->d_out_tok, CL_FALSE, 0,
        (size_t)K * sizeof(int32_t), out_toks_batch, 0, NULL, NULL);
    g_ocl.clFlush(st->queue);
    return 0;
}

int gpu_forward_batch_wait(SilGpuState* st) {
    if (!st) return -1;
    g_ocl.clFinish(st->queue);
    return 0;
}

int gpu_forward_batch(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, float* out_logits_batch) {
    int rc = gpu_forward_batch_submit(st, tokens, K, start_pos, out_logits_batch);
    if (rc != 0) return rc;
    return gpu_forward_batch_wait(st);
}

int gpu_prefill_tokens(SilGpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!st || !tokens || n_tokens <= 0) return 0;
    const SilConfig* c = &st->m->cfg;
    if (start_pos < 0 || start_pos + n_tokens > c->max_seq_len) return -1;

    if (st->backend == SIL_BACKEND_GT740M_MEGA || st->backend == SIL_BACKEND_HD4000_MEGA) {
        int max_chunk = (st->backend == SIL_BACKEND_HD4000_MEGA) ? 16 : 64;
        int off = 0;
        while (off < n_tokens) {
            int rem = n_tokens - off;
            int chunk = (rem > max_chunk) ? max_chunk : rem;
            g_ocl.clEnqueueWriteBuffer(st->queue, st->d_out_tok, CL_TRUE, 0,
                                       (size_t)chunk * sizeof(int32_t), tokens + off, 0, NULL, NULL);
            gpu_enqueue_mega_steps(st, tokens[off], start_pos + off, -chunk);
            g_ocl.clFinish(st->queue);
            off += chunk;
        }
        return 0;
    }

    if (st->backend == SIL_BACKEND_GT740M) {
        int off = 0;
        while (off < n_tokens) {
            int rem = n_tokens - off;
            int K = (rem > GPU_MAX_BATCH) ? GPU_MAX_BATCH : rem;
            if (gpu_forward_batch_core(st, tokens + off, K, start_pos + off, 1) != 0) return -1;
            off += K;
        }
        g_ocl.clFinish(st->queue);
        return 0;
    }

    for (int i = 0; i < n_tokens; i++) {
        gpu_forward_token(st, tokens[i], start_pos + i, NULL);
    }
    return 0;
}

const char* gpu_device_name(const SilGpuState* st) {
    return st ? st->dev_name : "none";
}

#else
SilGpuState* gpu_state_create_kv(const SilModel* m, SilGpuBackend backend, SilKvType kv_type, const char* kernel_dir) {
    (void)m; (void)backend; (void)kv_type; (void)kernel_dir;
    return NULL;
}
SilGpuState* gpu_state_create(const SilModel* m, SilGpuBackend backend, const char* kernel_dir) {
    (void)m; (void)backend; (void)kernel_dir;
    return NULL;
}
void gpu_state_free(SilGpuState* st) { (void)st; }
void gpu_state_reset_kv(SilGpuState* st) { (void)st; }
void gpu_warmup(SilGpuState* st) { (void)st; }
int32_t gpu_forward_token(SilGpuState* st, int32_t token, int32_t pos, float* out_logits) {
    (void)st; (void)token; (void)pos; (void)out_logits;
    return -1;
}
int gpu_forward_tokens_mega(SilGpuState* st, int32_t start_tok, int32_t start_pos, int n_steps, int32_t* out_toks) {
    (void)st; (void)start_tok; (void)start_pos; (void)n_steps; (void)out_toks;
    return -1;
}
int gpu_prefill_tokens(SilGpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    (void)st; (void)tokens; (void)n_tokens; (void)start_pos;
    return -1;
}
int gpu_forward_batch_submit(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, float* out_logits_batch) {
    (void)st; (void)tokens; (void)K; (void)start_pos; (void)out_logits_batch;
    return -1;
}
int gpu_forward_batch_tokens_submit(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, int32_t* out_toks_batch) {
    (void)st; (void)tokens; (void)K; (void)start_pos; (void)out_toks_batch;
    return -1;
}
int gpu_forward_batch_wait(SilGpuState* st) { (void)st; return -1; }
int gpu_forward_batch(SilGpuState* st, const int32_t* tokens, int K, int32_t start_pos, float* out_logits_batch) {
    (void)st; (void)tokens; (void)K; (void)start_pos; (void)out_logits_batch;
    return -1;
}
const char* gpu_device_name(const SilGpuState* st) { (void)st; return "disabled"; }
#endif
