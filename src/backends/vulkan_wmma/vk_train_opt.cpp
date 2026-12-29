#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

/* 5-step Polar Express (arXiv:2505.16932) on RDNA 3 WMMA Tensor Cores (single-cast + zero-atomic 2-stage frob norm) */
void VkTrCtx::polar_express_wmma(VkTBuf* X, uint32_t M, uint32_t N,
                        VkTBuf* buf_X2, VkTBuf* buf_A, VkTBuf* buf_A2, VkTBuf* buf_B,
                        VkTBuf* buf_part, VkTBuf* buf_frob) {
    static const float pe_c[5][3] = {
        { 8.2872120f / 1.01f, -23.5958865f / 1.030301f, 17.3003873f / 1.05101005f },
        { 4.1070591f / 1.01f,  -2.9478499f / 1.030301f,  0.5448431f / 1.05101005f },
        { 3.9486909f / 1.01f,  -2.9089021f / 1.030301f,  0.5518191f / 1.05101005f },
        { 3.3184197f / 1.01f,  -2.4884880f / 1.030301f,  0.5100489f / 1.05101005f },
        { 2.3006520f,          -1.6689040f,              0.4188073f }
    };
    (void)buf_B;
    uint32_t n = M * N;
    uint32_t gx = gnorm_part(X, buf_part, n, 0u, true);
    reduce_sum(buf_part, buf_frob, gx, 0u, 0u, 0u, 1u, true);
    {
        uint32_t p[16] = { n, vk_as_u32(1.02f), 0u, 1u };
        const VkTBuf* b[8] = { buf_frob, X, &f16_A };
        dispatch_op(p_muon_scale, p, b, (n + 1023u) / 1024u);
    }
    uint32_t gdim = (M <= N) ? M : N;
    uint32_t g2 = gdim * gdim;
    for (int k = 0; k < 5; k++) {
        float a = pe_c[k][0], b = pe_c[k][1], c = pe_c[k][2];
        if (M <= N) {
            dispatch_wmma(1u, &f16_A, &f16_A, buf_A, M, M, N, 0u);     /* A = X X^T */
            cast_f16(buf_A, &f16_B, M, M, M, M, true);
            dispatch_wmma(0u, &f16_B, &f16_B, buf_A2, M, M, M, 0u);    /* A2 = A^2 */
            axpby(&dummy, buf_A, buf_A2, g2, b, c, true, &f16_B, 2u);  /* B -> f16_B only */
            dispatch_wmma(0u, &f16_B, &f16_A, buf_X2, M, N, M, 0u);    /* X2 = B X */
        } else {
            dispatch_wmma(2u, &f16_A, &f16_A, buf_A, N, N, M, 0u);     /* A = X^T X */
            cast_f16(buf_A, &f16_B, N, N, N, N, true);
            dispatch_wmma(0u, &f16_B, &f16_B, buf_A2, N, N, N, 0u);    /* A2 = A^2 */
            axpby(&dummy, buf_A, buf_A2, g2, b, c, true, &f16_B, 2u);  /* B -> f16_B only */
            dispatch_wmma(0u, &f16_A, &f16_B, buf_X2, M, N, N, 0u);    /* X2 = X B */
        }
        axpby(X, X, buf_X2, n, a, 1.0f, true, (k < 4) ? &f16_A : nullptr, (k < 4) ? 1u : 0u);
    }
}

/* 24-way lockstep batched Polar Express (arXiv:2505.16932) + Turbo-Muon AOL (arXiv:2512.04632) + NorMuon (arXiv:2510.05491) */
void VkTrCtx::polar_express_wmma_batch(VkParam* const* params, uint32_t count,
                              float lr, float wd, float beta2, uint32_t use_nm, float bc2, float gscale,
                              VkTBuf* pe_X, VkTBuf* pe_X2, VkTBuf* pe_A, VkTBuf* pe_A2,
                              VkTBuf* pe_f16_A, VkTBuf* pe_f16_B, VkTBuf* pe_part, VkTBuf* pe_frob,
                              VkTBuf* pe_aol_s, uint32_t pe_steps,
                              float asm_scale, uint32_t frob_stride) {
    if (count == 0u) return;
    static const float pe_c[5][3] = {
        { 8.2872120f / 1.01f, -23.5958865f / 1.030301f, 17.3003873f / 1.05101005f },
        { 4.1070591f / 1.01f,  -2.9478499f / 1.030301f,  0.5448431f / 1.05101005f },
        { 3.9486909f / 1.01f,  -2.9089021f / 1.030301f,  0.5518191f / 1.05101005f },
        { 3.3184197f / 1.01f,  -2.4884880f / 1.030301f,  0.5100489f / 1.05101005f },
        { 2.3006520f,          -1.6689040f,              0.4188073f }
    };
    static const float pe_c3[3][3] = {
        { 6.6855201f, -17.8112698f, 12.6195413f },
        { 2.5242203f,  -1.8346390f,  0.4240004f },
        { 1.9367379f,  -1.3231114f,  0.3872773f }
    };
    static const float pe_c4[4][3] = {
        { 8.0132362f, -22.9257570f, 16.5994148f },
        { 3.6071102f,  -2.6488091f,  0.5119943f },
        { 2.6536095f,  -1.9392248f,  0.4350409f },
        { 1.9691369f,  -1.3573440f,  0.3906718f }
    };
    uint32_t M = params[0]->rows, N = params[0]->cols, n = M * N;
    uint32_t gdim = (M <= N) ? M : N;
    uint32_t g2 = gdim * gdim;
    uint32_t max_dim = (M > N) ? M : N;
    float ms = 0.2f * sqrtf((float)max_dim);
    uint32_t gx_n = (n + 1023u) / 1024u;
    if (pe_steps < 3u || pe_steps > 5u) pe_steps = 5u;
    bool use_aol = (pe_aol_s != nullptr && pe_steps <= 4u);

    /* Stage 1: Batched Nesterov momentum prep */
    for (uint32_t s = 0; s < count; s++) {
        uint32_t p[16] = { n, vk_as_u32(0.95f), vk_as_u32(gscale) };
        const VkTBuf* b[8] = { &params[s]->g, &params[s]->m, &pe_X[s] };
        dispatch_op(p_muon_prep, p, b, gx_n, 1u, 1u, false);
    }
    bar();

    /* Stage 2: Batched zero-atomic Frobenius norm + fused scale -> FP16 */
    uint32_t gx = 1u;
    for (uint32_t s = 0; s < count; s++) {
        gx = gnorm_part(&pe_X[s], pe_part, n, s * 256u, false);
    }
    bar();
    reduce_sum(pe_part, pe_frob, gx, 0u, 256u, 0u, count, true);
    for (uint32_t s = 0; s < count; s++) {
        uint32_t p[16] = { n, vk_as_u32(1.02f), s, 1u };
        const VkTBuf* b[8] = { pe_frob, &pe_X[s], &pe_f16_A[s] };
        dispatch_op(p_muon_scale, p, b, gx_n, 1u, 1u, false);
    }
    bar();

    /* Stage 3: pe_steps lockstep Polar Express / Turbo-Muon iterations */
    for (uint32_t k = 0u; k < pe_steps; k++) {
        const float* ck = (pe_steps == 5u) ? pe_c[k] : ((pe_steps == 4u) ? pe_c4[k] : pe_c3[k]);
        float a = ck[0], b = ck[1], c = ck[2];
        if (M <= N) {
            for (uint32_t s = 0; s < count; s++) dispatch_wmma(1u, &pe_f16_A[s], &pe_f16_A[s], &pe_A[s], M, M, N, 0u, false);
            bar();
            if (use_aol && k == 0u) {
                for (uint32_t s = 0; s < count; s++) {
                    uint32_t pa[16] = { M };
                    VkTBuf sbuf = pe_aol_s->sub((VkDeviceSize)s * 1024ULL * 4ULL, (VkDeviceSize)M * 4ULL);
                    const VkTBuf* ba[8] = { &pe_A[s], &sbuf };
                    dispatch_op(p_muon_aol_rows, pa, ba, M, 1u, 1u, false);
                }
                bar();
                for (uint32_t s = 0; s < count; s++) {
                    uint32_t pa[16] = { M };
                    VkTBuf sbuf = pe_aol_s->sub((VkDeviceSize)s * 1024ULL * 4ULL, (VkDeviceSize)M * 4ULL);
                    const VkTBuf* ba[8] = { &pe_A[s], &sbuf, &pe_f16_B[s] };
                    dispatch_op(p_muon_aol_apply, pa, ba, M, 1u, 1u, false);
                    uint32_t px[16] = { M, N, 1u };
                    const VkTBuf* bx[8] = { &pe_X[s], &sbuf, &pe_f16_A[s] };
                    dispatch_op(p_muon_aol_x, px, bx, M, 1u, 1u, false);
                }
                bar();
            } else {
                for (uint32_t s = 0; s < count; s++) cast_f16(&pe_A[s], &pe_f16_B[s], M, M, M, M, false);
                bar();
            }
            for (uint32_t s = 0; s < count; s++) dispatch_wmma(0u, &pe_f16_B[s], &pe_f16_B[s], &pe_A2[s], M, M, M, 0u, false);
            bar();
            for (uint32_t s = 0; s < count; s++) axpby(&dummy, &pe_A[s], &pe_A2[s], g2, b, c, false, &pe_f16_B[s], 2u);
            bar();
            for (uint32_t s = 0; s < count; s++) dispatch_wmma(0u, &pe_f16_B[s], &pe_f16_A[s], &pe_X2[s], M, N, M, 0u, false);
            bar();
        } else {
            for (uint32_t s = 0; s < count; s++) dispatch_wmma(2u, &pe_f16_A[s], &pe_f16_A[s], &pe_A[s], N, N, M, 0u, false);
            bar();
            if (use_aol && k == 0u) {
                for (uint32_t s = 0; s < count; s++) {
                    uint32_t pa[16] = { N };
                    VkTBuf sbuf = pe_aol_s->sub((VkDeviceSize)s * 1024ULL * 4ULL, (VkDeviceSize)N * 4ULL);
                    const VkTBuf* ba[8] = { &pe_A[s], &sbuf };
                    dispatch_op(p_muon_aol_rows, pa, ba, N, 1u, 1u, false);
                }
                bar();
                for (uint32_t s = 0; s < count; s++) {
                    uint32_t pa[16] = { N };
                    VkTBuf sbuf = pe_aol_s->sub((VkDeviceSize)s * 1024ULL * 4ULL, (VkDeviceSize)N * 4ULL);
                    const VkTBuf* ba[8] = { &pe_A[s], &sbuf, &pe_f16_B[s] };
                    dispatch_op(p_muon_aol_apply, pa, ba, N, 1u, 1u, false);
                    uint32_t px[16] = { M, N, 0u };
                    const VkTBuf* bx[8] = { &pe_X[s], &sbuf, &pe_f16_A[s] };
                    dispatch_op(p_muon_aol_x, px, bx, M, 1u, 1u, false);
                }
                bar();
            } else {
                for (uint32_t s = 0; s < count; s++) cast_f16(&pe_A[s], &pe_f16_B[s], N, N, N, N, false);
                bar();
            }
            for (uint32_t s = 0; s < count; s++) dispatch_wmma(0u, &pe_f16_B[s], &pe_f16_B[s], &pe_A2[s], N, N, N, 0u, false);
            bar();
            for (uint32_t s = 0; s < count; s++) axpby(&dummy, &pe_A[s], &pe_A2[s], g2, b, c, false, &pe_f16_B[s], 2u);
            bar();
            for (uint32_t s = 0; s < count; s++) dispatch_wmma(0u, &pe_f16_A[s], &pe_f16_B[s], &pe_X2[s], M, N, N, 0u, false);
            bar();
        }
        for (uint32_t s = 0; s < count; s++) {
            axpby(&pe_X[s], &pe_X[s], &pe_X2[s], n, a, 1.0f, false, (k + 1u < pe_steps) ? &pe_f16_A[s] : nullptr, (k + 1u < pe_steps) ? 1u : 0u);
        }
        bar();
    }

    /* Stage 4: Optional ASM Frobenius norms + Batched NorMuon row-norm apply */
    bool use_asm = (asm_scale > 0.0f && frob_stride >= count);
    if (use_asm) {
        for (uint32_t s = 0; s < count; s++) gnorm_part(&params[s]->w, pe_part, n, s * 256u, false);
        bar();
        reduce_sum(pe_part, pe_frob, gx, 0u, 256u, 0u, count, true);
        for (uint32_t s = 0; s < count; s++) gnorm_part(&pe_X[s], pe_part, n, s * 256u, false);
        bar();
        reduce_sum(pe_part, pe_frob, gx, 0u, 256u, frob_stride, count, true);
    }
    for (uint32_t s = 0; s < count; s++) {
        uint32_t p[16] = { M, N, vk_as_u32(lr), vk_as_u32(wd), vk_as_u32(beta2), use_nm, vk_as_u32(ms), vk_as_u32(bc2),
                           vk_as_u32(use_asm ? asm_scale : 0.0f), s, frob_stride };
        const VkTBuf* b[8] = { &pe_X[s], &params[s]->w, &params[s]->v_row, pe_frob };
        dispatch_op(p_normuon_apply, p, b, M, 1u, 1u, false);
    }
    bar();
}

/* 3D batched Polar Express + Turbo-Muon AOL (arXiv:2512.04632) + NorMuon across E stacked experts */
void VkTrCtx::polar_express_wmma_stacked(VkParam* param, uint32_t E, uint32_t M, uint32_t N,
                                uint32_t pe_steps,
                                float lr, float wd, float beta2, uint32_t use_nm, float bc2, float gscale,
                                VkTBuf* blk_X, VkTBuf* blk_X2, VkTBuf* blk_A, VkTBuf* blk_A2,
                                VkTBuf* blk_f16_A, VkTBuf* blk_f16_B, VkTBuf* pe_part, VkTBuf* pe_frob,
                                VkTBuf* pe_aol_s, float asm_scale, uint32_t frob_stride) {
    if (E == 0u) return;
    static const float pe_c[5][3] = {
        { 8.2872120f / 1.01f, -23.5958865f / 1.030301f, 17.3003873f / 1.05101005f },
        { 4.1070591f / 1.01f,  -2.9478499f / 1.030301f,  0.5448431f / 1.05101005f },
        { 3.9486909f / 1.01f,  -2.9089021f / 1.030301f,  0.5518191f / 1.05101005f },
        { 3.3184197f / 1.01f,  -2.4884880f / 1.030301f,  0.5100489f / 1.05101005f },
        { 2.3006520f,          -1.6689040f,              0.4188073f }
    };
    static const float pe_c3[3][3] = {
        { 6.6855201f, -17.8112698f, 12.6195413f },
        { 2.5242203f,  -1.8346390f,  0.4240004f },
        { 1.9367379f,  -1.3231114f,  0.3872773f }
    };
    static const float pe_c4[4][3] = {
        { 8.0132362f, -22.9257570f, 16.5994148f },
        { 3.6071102f,  -2.6488091f,  0.5119943f },
        { 2.6536095f,  -1.9392248f,  0.4350409f },
        { 1.9691369f,  -1.3573440f,  0.3906718f }
    };
    uint32_t n = M * N;
    uint32_t En = E * n;
    uint32_t gdim = (M <= N) ? M : N;
    uint32_t g2 = gdim * gdim;
    uint32_t max_dim = (M > N) ? M : N;
    float ms = 0.2f * sqrtf((float)max_dim);
    uint32_t gx_n = (n + 1023u) / 1024u;
    uint32_t gx_En = param->m_bf16 ? (((En >> 1) + 511u) / 512u) : ((En + 1023u) / 1024u);
    if (pe_steps < 3u || pe_steps > 5u) pe_steps = 5u;
    bool use_aol = (pe_aol_s != nullptr && pe_steps <= 4u);

    /* Stage 1: Single Nesterov momentum prep across all E experts (optional BF16 packed m) */
    {
        uint32_t p[16] = { En, vk_as_u32(0.95f), vk_as_u32(gscale), (uint32_t)param->m_bf16 };
        const VkTBuf* b[8] = { &param->g, &param->m, blk_X };
        dispatch_op(p_muon_prep, p, b, gx_En, 1u, 1u, true);
    }

    /* Stage 2: Batched Frobenius norm + scale -> FP16 */
    uint32_t gx = (n + 1023u) / 1024u;
    if (gx < 1u) gx = 1u;
    if (gx > 256u) gx = 256u;
    {
        uint32_t p[16] = { n, 0u, gx };
        const VkTBuf* b[8] = { blk_X, pe_part };
        dispatch_op(p_gnorm, p, b, gx, E, 1u, true);
    }
    reduce_sum(pe_part, pe_frob, gx, 0u, 256u, 0u, E, true);
    {
        uint32_t p[16] = { n, vk_as_u32(1.02f), 0u, 1u };
        const VkTBuf* b[8] = { pe_frob, blk_X, blk_f16_A };
        dispatch_op(p_muon_scale, p, b, gx_n, E, 1u, true);
    }

    /* Stage 3: pe_steps iterations (5 = Polar Express, 3..4 = Turbo-Muon AOL + NS) via 3D batched WMMA */
    for (uint32_t k = 0u; k < pe_steps; k++) {
        const float* ck = (pe_steps == 5u) ? pe_c[k] : ((pe_steps == 4u) ? pe_c4[k] : pe_c3[k]);
        float a = ck[0], b = ck[1], c = ck[2];
        if (M <= N) {
            dispatch_wmma(1u, blk_f16_A, blk_f16_A, blk_A, M, M, N, 0u, true, false, E);
            if (use_aol && k == 0u) {
                uint32_t pa[16] = { M };
                const VkTBuf* ba[8] = { blk_A, pe_aol_s };
                dispatch_op(p_muon_aol_rows, pa, ba, M, E, 1u, true);
                const VkTBuf* bap[8] = { blk_A, pe_aol_s, blk_f16_B };
                dispatch_op(p_muon_aol_apply, pa, bap, M, E, 1u, false);
                uint32_t px[16] = { M, N, 1u };
                const VkTBuf* bx[8] = { blk_X, pe_aol_s, blk_f16_A };
                dispatch_op(p_muon_aol_x, px, bx, M, E, 1u, false);
                bar();
            } else {
                cast_f16(blk_A, blk_f16_B, E * M, M, E * M, M, true);
            }
            dispatch_wmma(0u, blk_f16_B, blk_f16_B, blk_A2, M, M, M, 0u, true, false, E);
            axpby(&dummy, blk_A, blk_A2, E * g2, b, c, true, blk_f16_B, 2u);
            dispatch_wmma(0u, blk_f16_B, blk_f16_A, blk_X2, M, N, M, 0u, true, false, E);
        } else {
            dispatch_wmma(2u, blk_f16_A, blk_f16_A, blk_A, N, N, M, 0u, true, false, E);
            if (use_aol && k == 0u) {
                uint32_t pa[16] = { N };
                const VkTBuf* ba[8] = { blk_A, pe_aol_s };
                dispatch_op(p_muon_aol_rows, pa, ba, N, E, 1u, true);
                const VkTBuf* bap[8] = { blk_A, pe_aol_s, blk_f16_B };
                dispatch_op(p_muon_aol_apply, pa, bap, N, E, 1u, false);
                uint32_t px[16] = { M, N, 0u };
                const VkTBuf* bx[8] = { blk_X, pe_aol_s, blk_f16_A };
                dispatch_op(p_muon_aol_x, px, bx, M, E, 1u, false);
                bar();
            } else {
                cast_f16(blk_A, blk_f16_B, E * N, N, E * N, N, true);
            }
            dispatch_wmma(0u, blk_f16_B, blk_f16_B, blk_A2, N, N, N, 0u, true, false, E);
            axpby(&dummy, blk_A, blk_A2, E * g2, b, c, true, blk_f16_B, 2u);
            dispatch_wmma(0u, blk_f16_A, blk_f16_B, blk_X2, M, N, N, 0u, true, false, E);
        }
        axpby(blk_X, blk_X, blk_X2, En, a, 1.0f, true, (k + 1u < pe_steps) ? blk_f16_A : nullptr, (k + 1u < pe_steps) ? 1u : 0u);
    }

    /* Stage 4: Optional ASM Frobenius norms + Batched NorMuon row-norm apply */
    bool use_asm = (asm_scale > 0.0f && frob_stride >= E);
    if (use_asm) {
        uint32_t pg[16] = { n, 0u, gx };
        const VkTBuf* bw[8] = { &param->w, pe_part };
        dispatch_op(p_gnorm, pg, bw, gx, E, 1u, true);
        reduce_sum(pe_part, pe_frob, gx, 0u, 256u, 0u, E, true);
        const VkTBuf* bo[8] = { blk_X, pe_part };
        dispatch_op(p_gnorm, pg, bo, gx, E, 1u, true);
        reduce_sum(pe_part, pe_frob, gx, 0u, 256u, frob_stride, E, true);
    }
    {
        uint32_t p[16] = { M, N, vk_as_u32(lr), vk_as_u32(wd), vk_as_u32(beta2), use_nm, vk_as_u32(ms), vk_as_u32(bc2),
                           vk_as_u32(use_asm ? asm_scale : 0.0f), 0u, frob_stride };
        const VkTBuf* b[8] = { blk_X, &param->w, &param->v_row, pe_frob };
        dispatch_op(p_normuon_apply, p, b, M, E, 1u, true);
    }
}


void vk_train_optimizer_step(VkTrainState& s, int step, float lr, float bc1, float bc2,
                             float gscale, bool update_moe_bias) {
    VkTrCtx& ctx = s.ctx;
    const SilTrainOpts* opts = s.opts;
    ctx.prof_active = (opts->profile_gpu != 0 && step == 2);
    ctx.begin();
    if (ctx.prof_active) ctx.prof_begin_cb();
    if (update_moe_bias && !s.freeze_router) {
        uint8_t* up_b = (uint8_t*)ctx.stage_up_ring_ptr[0];
        memcpy(up_b, s.h_b_gate.data(), (size_t)s.n_moe_layers * s.E * 4u);
        for (uint32_t l = 0; l < s.L; l++) {
            if (!s.layers[l].is_moe) continue;
            ctx.copy_buf(&ctx.stage_up_ring[0], &s.layers[l].b_gate, (VkDeviceSize)s.E * 4ULL,
                         (VkDeviceSize)s.moe_layer_idx[l] * s.E * 4ULL, 0);
        }
        ctx.bar_t2c();
    }
    ctx.cur_wmma_bkt = 9;
    ctx.adamw(&s.p_emb.w, &s.p_emb.m, &s.p_emb.v, &s.p_emb.g, s.p_emb.n, lr, 0.0f, bc1, bc2, gscale, false);
    ctx.adamw(&s.p_rms_f.w, &s.p_rms_f.m, &s.p_rms_f.v, &s.p_rms_f.g, s.p_rms_f.n, lr, 0.0f, bc1, bc2, gscale, false);
    if (s.use_attnres) ctx.adamw(&s.p_ar_final.w, &s.p_ar_final.m, &s.p_ar_final.v, &s.p_ar_final.g, s.p_ar_final.n, lr, 0.0f, bc1, bc2, gscale, false);
    if (!s.tied) ctx.adamw(&s.p_lm.w, &s.p_lm.m, &s.p_lm.v, &s.p_lm.g, s.p_lm.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
    if (s.use_mtp) {
        ctx.adamw(&s.p_mtp_rms_h.w, &s.p_mtp_rms_h.m, &s.p_mtp_rms_h.v, &s.p_mtp_rms_h.g, s.p_mtp_rms_h.n, lr, 0.0f, bc1, bc2, gscale, false);
        ctx.adamw(&s.p_mtp_rms_e.w, &s.p_mtp_rms_e.m, &s.p_mtp_rms_e.v, &s.p_mtp_rms_e.g, s.p_mtp_rms_e.n, lr, 0.0f, bc1, bc2, gscale, false);
        ctx.adamw(&s.p_mtp_rms_o.w, &s.p_mtp_rms_o.m, &s.p_mtp_rms_o.v, &s.p_mtp_rms_o.g, s.p_mtp_rms_o.n, lr, 0.0f, bc1, bc2, gscale, false);
        ctx.adamw(&s.p_mtp_wh.w, &s.p_mtp_wh.m, &s.p_mtp_wh.v, &s.p_mtp_wh.g, s.p_mtp_wh.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
        ctx.adamw(&s.p_mtp_we.w, &s.p_mtp_we.m, &s.p_mtp_we.v, &s.p_mtp_we.g, s.p_mtp_we.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
    }
    for (uint32_t l = 0; l < s.L; l++) {
        VkLayer& ly = s.layers[l];
        ctx.adamw(&ly.rms_att.w, &ly.rms_att.m, &ly.rms_att.v, &ly.rms_att.g, ly.rms_att.n, lr, 0.0f, bc1, bc2, gscale, false);
        ctx.adamw(&ly.rms_ffn.w, &ly.rms_ffn.m, &ly.rms_ffn.v, &ly.rms_ffn.g, ly.rms_ffn.n, lr, 0.0f, bc1, bc2, gscale, false);
        if (s.use_attnres) {
            ctx.adamw(&ly.ar_att.w, &ly.ar_att.m, &ly.ar_att.v, &ly.ar_att.g, ly.ar_att.n, lr, 0.0f, bc1, bc2, gscale, false);
            ctx.adamw(&ly.ar_ffn.w, &ly.ar_ffn.m, &ly.ar_ffn.v, &ly.ar_ffn.g, ly.ar_ffn.n, lr, 0.0f, bc1, bc2, gscale, false);
        }
        if (ly.is_moe && !s.freeze_router) {
            uint32_t pgc[16] = { s.E, s.d };
            const VkTBuf* bgc[8] = { &ly.w_gate.g };
            ctx.dispatch_op(ctx.p_moe_gate_center, pgc, bgc, (s.d + 255u) / 256u, 1u, 1u, true);
            ctx.adamw(&ly.w_gate.w, &ly.w_gate.m, &ly.w_gate.v, &ly.w_gate.g, ly.w_gate.n, lr, 0.0f, bc1, bc2, gscale, false);
        }
        if (s.muon_mode == 0) {
            ctx.adamw(&ly.wq.w, &ly.wq.m, &ly.wq.v, &ly.wq.g, ly.wq.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
            ctx.adamw(&ly.wk.w, &ly.wk.m, &ly.wk.v, &ly.wk.g, ly.wk.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
            ctx.adamw(&ly.wv.w, &ly.wv.m, &ly.wv.v, &ly.wv.g, ly.wv.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
            ctx.adamw(&ly.wo.w, &ly.wo.m, &ly.wo.v, &ly.wo.g, ly.wo.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
            if (!ly.is_moe || s.d_ff_s > 0u) {
                ctx.adamw(&ly.w1.w, &ly.w1.m, &ly.w1.v, &ly.w1.g, ly.w1.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                ctx.adamw(&ly.w3.w, &ly.w3.m, &ly.w3.v, &ly.w3.g, ly.w3.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                ctx.adamw(&ly.w2.w, &ly.w2.m, &ly.w2.v, &ly.w2.g, ly.w2.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
            }
            if (ly.is_moe) {
                ctx.adamw(&ly.ew1_all.w, &ly.ew1_all.m, &ly.ew1_all.v, &ly.ew1_all.g, ly.ew1_all.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                ctx.adamw(&ly.ew3_all.w, &ly.ew3_all.m, &ly.ew3_all.v, &ly.ew3_all.g, ly.ew3_all.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                ctx.adamw(&ly.ew2_all.w, &ly.ew2_all.m, &ly.ew2_all.v, &ly.ew2_all.g, ly.ew2_all.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
            }
        }
    }
    if (s.muon_mode != 0) {
        ctx.bar();
        auto opt_list = [&](const std::vector<VkParam*>& lst) {
            for (size_t base = 0; base < lst.size(); base += s.pe_slots) {
                uint32_t cnt = (uint32_t)((lst.size() - base < s.pe_slots) ? (lst.size() - base) : s.pe_slots);
                VkParam* batch[24];
                for (uint32_t i = 0; i < cnt; i++) batch[i] = lst[base + i];
                ctx.polar_express_wmma_batch(batch, cnt, lr, opts->weight_decay, 0.95f,
                                             (s.muon_mode == 2) ? 1u : 0u, bc2, gscale,
                                             s.pe_X, s.pe_X2, s.pe_A, s.pe_A2,
                                             s.pe_f16_A, s.pe_f16_B, &s.pe_part, &s.pe_frob,
                                             &s.pe_aol_s, 5u, s.muon_asm_scale, s.pe_frob_stride);
            }
        };
        std::vector<VkParam*> l_wq, l_wk, l_wv, l_wo, d_w1, d_w3, d_w2, s_w1, s_w3, s_w2;
        for (uint32_t l = 0; l < s.L; l++) {
            VkLayer& ly = s.layers[l];
            l_wq.push_back(&ly.wq); l_wk.push_back(&ly.wk); l_wv.push_back(&ly.wv); l_wo.push_back(&ly.wo);
            if (!ly.is_moe) { d_w1.push_back(&ly.w1); d_w3.push_back(&ly.w3); d_w2.push_back(&ly.w2); }
            else if (s.d_ff_s > 0u) { s_w1.push_back(&ly.w1); s_w3.push_back(&ly.w3); s_w2.push_back(&ly.w2); }
        }
        opt_list(l_wq); opt_list(l_wk); opt_list(l_wv); opt_list(l_wo);
        opt_list(d_w1); opt_list(d_w3); opt_list(d_w2);
        opt_list(s_w1); opt_list(s_w3); opt_list(s_w2);
        if (s.use_moe && s.n_moe_layers > 0u) {
            uint32_t nm_flag = (s.muon_mode == 2) ? 1u : 0u;
            for (uint32_t l = 0; l < s.L; l++) {
                if (!s.layers[l].is_moe) continue;
                VkLayer& ly = s.layers[l];
                ctx.polar_express_wmma_stacked(&ly.ew1_all, s.E, s.d_ff_e, s.d, s.moe_pe_steps, lr, opts->weight_decay, 0.95f,
                                               nm_flag, bc2, gscale, &s.pe_blk_X, &s.pe_blk_X2, &s.pe_blk_A, &s.pe_blk_A2,
                                               &s.pe_blk_f16_A, &s.pe_blk_f16_B, &s.pe_part, &s.pe_frob, &s.pe_aol_s,
                                               s.muon_asm_scale, s.pe_frob_stride);
                ctx.polar_express_wmma_stacked(&ly.ew3_all, s.E, s.d_ff_e, s.d, s.moe_pe_steps, lr, opts->weight_decay, 0.95f,
                                               nm_flag, bc2, gscale, &s.pe_blk_X, &s.pe_blk_X2, &s.pe_blk_A, &s.pe_blk_A2,
                                               &s.pe_blk_f16_A, &s.pe_blk_f16_B, &s.pe_part, &s.pe_frob, &s.pe_aol_s,
                                               s.muon_asm_scale, s.pe_frob_stride);
                ctx.polar_express_wmma_stacked(&ly.ew2_all, s.E, s.d, s.d_ff_e, s.moe_pe_steps, lr, opts->weight_decay, 0.95f,
                                               nm_flag, bc2, gscale, &s.pe_blk_X, &s.pe_blk_X2, &s.pe_blk_A, &s.pe_blk_A2,
                                               &s.pe_blk_f16_A, &s.pe_blk_f16_B, &s.pe_part, &s.pe_frob, &s.pe_aol_s,
                                               s.muon_asm_scale, s.pe_frob_stride);
            }
        }
    } else {
        ctx.bar();
    }
    ctx.end_and_wait();
    if (ctx.prof_active) {
        ctx.prof_harvest();
        ctx.prof_active = false;
        static const char* names[10] = { "zero_ste", "cast_act", "wmma_fwd", "wmma_bwd_dw", "wmma_bwd_dx", "attn_fwd", "attn_bwd", "rms", "misc_ops", "opt" };
        double tot = 0.0;
        for (int i = 0; i < 10; i++) tot += ctx.prof_ms[i];
        double est_step = ctx.prof_ms[9] + (double)s.ga * (tot - ctx.prof_ms[9]);
        printf("  [VK-PROFILE step 2 | mb+opt=%.2f ms | est_step=%.2f ms (%.1f tok/s theoretical)]\n",
               tot, est_step, (double)(s.BS * s.ga) / (est_step * 1e-3 + 1e-9));
        for (int i = 0; i < 10; i++) printf("    %-12s : %7.2f ms (%5.1f%%)\n", names[i], ctx.prof_ms[i], tot > 0 ? 100.0 * ctx.prof_ms[i] / tot : 0.0);
    }
}

float vk_train_compute_lr(const VkTrainState& s, int step) {
    const SilTrainOpts* opts = s.opts;
    float lr = opts->lr > 0.0f ? opts->lr : 1e-3f;
    float min_lr = opts->min_lr > 0.0f ? opts->min_lr : lr * 0.1f;
    if (opts->lr_sched == 2 || opts->lr_sched == 4) {
        int stage_len = opts->steps - s.start_step;
        float prog = (stage_len > 1) ? ((float)(step - s.start_step - 1) / (float)(stage_len - 1)) : 1.0f;
        if (prog < 0.0f) prog = 0.0f;
        if (prog > 1.0f) prog = 1.0f;
        if (opts->lr_sched == 4) lr = min_lr + (lr - min_lr) * (1.0f - sqrtf(prog));
        else                     lr = lr + (min_lr - lr) * prog;
    } else if (opts->lr_sched == 3) {
        if (s.start_step == 0 && opts->steps > 1) {
            int warmup_s = (opts->steps >= 100) ? (opts->steps / 25) : 0;
            if (warmup_s > 200) warmup_s = 200;
            if (warmup_s > 0 && step <= warmup_s) lr = lr * ((float)step / (float)warmup_s);
        }
    } else if (opts->steps > 1) {
        int warmup_s = (opts->steps >= 100) ? (opts->steps / 25) : 0;
        if (warmup_s > 200) warmup_s = 200;
        if (warmup_s > 0 && step <= warmup_s) {
            lr = lr * ((float)step / (float)warmup_s);
        } else {
            float denom = (float)(opts->steps - 1 - warmup_s);
            float prog = (denom > 0.0f) ? ((float)(step - 1 - warmup_s) / denom) : 1.0f;
            if (prog < 0.0f) prog = 0.0f;
            if (prog > 1.0f) prog = 1.0f;
            if (opts->lr_sched == 0) lr = min_lr + 0.5f * (lr - min_lr) * (1.0f + cosf(3.14159265f * prog));
            else if (prog > 0.8f) lr = lr + (min_lr - lr) * ((prog - 0.8f) / 0.2f);
        }
    }
    return lr;
}

#endif
