#if FA_MODE == 1
    /* ======================== BWD dQ: b0=Q, b1=K, b2=V, b3=O(unused), b4=dO, b5=LSE, b6=dQ, b7=D ======================== */
    uint b = gl_WorkGroupID.z;
    uint h = gl_WorkGroupID.y;
    uint q_blk = (gl_NumWorkGroups.x - 1u) - gl_WorkGroupID.x; /* LPT causal scheduling */
    uint q_base = q_blk * uint(FA_BR);
    uint q_max = min(q_base + uint(FA_BR - 1), S - 1u);
    uint kvh = h / (nh / n_kv);
    uint qpos = q_base + sg * 16u + r_sg;
    float g_sc = uintBitsToFloat(pc.p5);
    float inv_g_sc = 1.0 / g_sc;

    /* Cache precomputed D_vec and LSE */
    if (half_id == 0u) {
        float dv = (qpos < S) ? LD_F(b7, (b * S + qpos) * nh + h) : 0.0;
        sD[sg * 16u + r_sg] = dv * g_sc;
        float lse = (qpos < S) ? LD_F(b5, (b * S + qpos) * nh + h) : 0.0;
        sLSE[sg * 16u + r_sg] = lse * float(LOG2E);
    }

    /* Load Q -> qf[ND], dO * g_sc -> dof[ND] in two 32-row halves */
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qf[ND], dof[ND];
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> dqa[ND];
    for (uint d = 0u; d < uint(ND); d++) {
        dqa[d] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    }
    load_tile_f16(tid, b, h, q_base, S, qdim, 0u, 1.0,  0u);
    load_tile_f16(tid, b, h, q_base, S, qdim, 1u, g_sc, 4u);
    barrier();
    if (sg < 2u) {
        for (uint d = 0u; d < uint(ND); d++) {
            coopMatLoad(qf[d],  sA, (sg * 16u) * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(dof[d], sB, (sg * 16u) * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
        }
    }
    barrier();
#if FA_NSG == 4
    load_tile_f16(tid, b, h, q_base + 32u, S, qdim, 0u, 1.0,  0u);
    load_tile_f16(tid, b, h, q_base + 32u, S, qdim, 1u, g_sc, 4u);
    barrier();
    if (sg >= 2u) {
        for (uint d = 0u; d < uint(ND); d++) {
            coopMatLoad(qf[d],  sA, ((sg - 2u) * 16u) * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(dof[d], sB, ((sg - 2u) * 16u) * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
        }
    }
    barrier();
#endif

    float lse_l2 = sLSE[sg * 16u + r_sg];
    float D_sc   = sD[sg * 16u + r_sg];
    uint use_doc = pc.p6;
    uint qdoc = (use_doc != 0u && qpos < S) ? b8.u[b * S + qpos] : 0u;
    uint qdoc_min = (use_doc != 0u && q_base < S) ? b8.u[b * S + q_base] : 0u;

    for (uint t0 = 0u; t0 <= q_max; t0 += 32u) {
        uint kdoc_lo = 0u, kdoc_hi = 0u;
        if (use_doc != 0u) {
            kdoc_lo = b8.u[b * S + t0];
            kdoc_hi = b8.u[b * S + min(t0 + 31u, S - 1u)];
            if (kdoc_hi < qdoc_min) continue;
        }
        load_tile_f16(tid, b, kvh, t0, S, kvdim, 0u, 1.0, 1u); /* sA = K */
        load_tile_f16(tid, b, kvh, t0, S, kvdim, 1u, 1.0, 2u); /* sB = V */
        barrier();

        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s0 =
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s1 =
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> dp0 =
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> dp1 =
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        for (uint d = 0u; d < uint(ND); d++) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> k0, k1, v0, v1;
            coopMatLoad(k0, sA,  0u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(k1, sA, 16u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(v0, sB,  0u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(v1, sB, 16u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutColumnMajor);
            s0  = coopMatMulAdd(qf[d],  k0, s0);
            s1  = coopMatMulAdd(qf[d],  k1, s1);
            dp0 = coopMatMulAdd(dof[d], v0, dp0);
            dp1 = coopMatMulAdd(dof[d], v1, dp1);
        }
        coopMatStore(s0,  sS,  sS_off,       32u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatStore(s1,  sS,  sS_off + 16u, 32u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatStore(dp0, sDP, sS_off,       32u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatStore(dp1, sDP, sS_off + 16u, 32u, gl_CooperativeMatrixLayoutRowMajor);
        sg_sync();

        bool doc_same = (use_doc == 0u) || (kdoc_lo == qdoc && kdoc_hi == qdoc);
        bool full_tile = (qpos < S && (t0 + 31u) <= qpos && doc_same);
        if (full_tile) {
            for (uint j = 0u; j < 16u; j++) {
                uint idx_s = sS_off + r_sg * 32u + c0 + j;
                float p_val = exp2(sS[idx_s] * inv_sqrt_hd_l2 - lse_l2);
                float ds = p_val * (sDP[idx_s] - D_sc) * inv_sqrt_hd;
                sP[sP_off + r_sg * uint(BC_P) + c0 + j] = float16_t(ds);
            }
        } else {
            for (uint j = 0u; j < 16u; j++) {
                uint kpos = t0 + c0 + j;
                bool ok = (qpos < S && kpos <= qpos && kpos < S &&
                           (use_doc == 0u || b8.u[b * S + kpos] == qdoc));
                float ds = 0.0;
                if (ok) {
                    uint idx_s = sS_off + r_sg * 32u + c0 + j;
                    float p_val = exp2(sS[idx_s] * inv_sqrt_hd_l2 - lse_l2);
                    ds = p_val * (sDP[idx_s] - D_sc) * inv_sqrt_hd;
                }
                sP[sP_off + r_sg * uint(BC_P) + c0 + j] = float16_t(ds);
            }
        }
        sg_sync();

        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> ds0, ds1;
        coopMatLoad(ds0, sP, sP_off,       uint(BC_P), gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(ds1, sP, sP_off + 16u, uint(BC_P), gl_CooperativeMatrixLayoutRowMajor);
        for (uint d = 0u; d < uint(ND); d++) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> k0, k1;
            coopMatLoad(k0, sA,  0u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(k1, sA, 16u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
            dqa[d] = coopMatMulAdd(ds0, k0, dqa[d]);
            dqa[d] = coopMatMulAdd(ds1, k1, dqa[d]);
        }
        barrier();
    }

    for (uint d = 0u; d < uint(ND); d++) {
        coopMatStore(dqa[d], sS, sS_off, 16u, gl_CooperativeMatrixLayoutRowMajor);
        sg_sync();
        if (qpos < S) {
            uint qrow = (b * S + qpos) * qdim + h * uint(FA_HD) + d * 16u;
            for (uint j = 0u; j < 8u; j++) {
                uint cc = half_id * 8u + j;
                ST_F(b6, qrow + cc, sS[sS_off + r_sg * 16u + cc] * inv_g_sc);
            }
        }
        sg_sync();
    }

#else
    /* ======================== BWD dKV: b0=Q, b1=K, b2=V, b3=dO, b4=LSE, b5=D, b6=dK, b7=dV ======================== */
    uint b = gl_WorkGroupID.z;
    uint kvh = gl_WorkGroupID.y;
    uint k_base = gl_WorkGroupID.x * uint(FA_BR);
    uint kpos = k_base + sg * 16u + r_sg;
    uint kv_mul = nh / n_kv;
    float g_sc = uintBitsToFloat(pc.p5);
    float inv_g_sc = 1.0 / g_sc;

    /* Load K -> kf[ND], V -> vf[ND] in two 32-row halves */
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> kf[ND], vf[ND];
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> dka[ND], dva[ND];
    for (uint d = 0u; d < uint(ND); d++) {
        dka[d] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        dva[d] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    }
    load_tile_f16(tid, b, kvh, k_base, S, kvdim, 0u, 1.0, 1u);
    load_tile_f16(tid, b, kvh, k_base, S, kvdim, 1u, 1.0, 2u);
    barrier();
    if (sg < 2u) {
        for (uint d = 0u; d < uint(ND); d++) {
            coopMatLoad(kf[d], sA, (sg * 16u) * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(vf[d], sB, (sg * 16u) * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
        }
    }
    barrier();
#if FA_NSG == 4
    load_tile_f16(tid, b, kvh, k_base + 32u, S, kvdim, 0u, 1.0, 1u);
    load_tile_f16(tid, b, kvh, k_base + 32u, S, kvdim, 1u, 1.0, 2u);
    barrier();
    if (sg >= 2u) {
        for (uint d = 0u; d < uint(ND); d++) {
            coopMatLoad(kf[d], sA, ((sg - 2u) * 16u) * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(vf[d], sB, ((sg - 2u) * 16u) * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
        }
    }
    barrier();
#endif

    uint use_doc = pc.p6;
    uint kdoc = (use_doc != 0u && kpos < S) ? b8.u[b * S + kpos] : 0u;
    uint kdoc_max = (use_doc != 0u && k_base < S) ? b8.u[b * S + min(k_base + uint(FA_BR - 1), S - 1u)] : 0u;

    for (uint g = 0u; g < kv_mul; g++) {
        uint h = kvh * kv_mul + g;
        for (uint q0 = k_base; q0 < S; q0 += 32u) {
            if (use_doc != 0u && b8.u[b * S + q0] > kdoc_max) break;
            load_tile_f16(tid, b, h, q0, S, qdim, 0u, 1.0,  0u); /* sA = Q */
            load_tile_f16(tid, b, h, q0, S, qdim, 1u, g_sc, 3u); /* sB = dO * g_sc */
            if (tid < 32u) {
                uint qp = q0 + tid;
                sLSE[tid] = (qp < S) ? (LD_F(b4, (b * S + qp) * nh + h) * float(LOG2E)) : 0.0;
                sD[tid]   = (qp < S) ? (LD_F(b5, (b * S + qp) * nh + h) * g_sc) : 0.0;
                sQDoc[tid] = (use_doc != 0u && qp < S) ? b8.u[b * S + qp] : 0u;
            }
            barrier();

            /* S^T = K * Q^T, dP^T = V * (dO*g_sc)^T */
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s0 =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s1 =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> dp0 =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> dp1 =
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
            for (uint d = 0u; d < uint(ND); d++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> q0f, q1f, do0, do1;
                coopMatLoad(q0f, sA,  0u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutColumnMajor);
                coopMatLoad(q1f, sA, 16u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutColumnMajor);
                coopMatLoad(do0, sB,  0u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutColumnMajor);
                coopMatLoad(do1, sB, 16u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutColumnMajor);
                s0  = coopMatMulAdd(kf[d], q0f, s0);
                s1  = coopMatMulAdd(kf[d], q1f, s1);
                dp0 = coopMatMulAdd(vf[d], do0, dp0);
                dp1 = coopMatMulAdd(vf[d], do1, dp1);
            }
            coopMatStore(s0,  sS,  sS_off,       32u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatStore(s1,  sS,  sS_off + 16u, 32u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatStore(dp0, sDP, sS_off,       32u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatStore(dp1, sDP, sS_off + 16u, 32u, gl_CooperativeMatrixLayoutRowMajor);
            sg_sync();

            /* Zero-sdS path: hold dS in registers and reuse sP (fits bwd_dkv hd=64 in 29.75 KB LDS!) */
            float16_t ds_r[16];
            bool doc_same = (use_doc == 0u) || (sQDoc[0] == kdoc && sQDoc[31] == kdoc);
            bool full_tile = (kpos < S && (q0 + 31u) < S && kpos <= q0 && doc_same);
            if (full_tile) {
                for (uint j = 0u; j < 16u; j++) {
                    uint qq = c0 + j;
                    uint idx_s = sS_off + r_sg * 32u + qq;
                    float pv = exp2(sS[idx_s] * inv_sqrt_hd_l2 - sLSE[qq]);
                    float ds = pv * (sDP[idx_s] - sD[qq]) * inv_sqrt_hd;
                    sP[sP_off + r_sg * uint(BC_P) + qq] = float16_t(pv);
                    ds_r[j] = float16_t(ds);
                }
            } else {
                for (uint j = 0u; j < 16u; j++) {
                    uint qq = c0 + j;
                    uint qp = q0 + qq;
                    bool ok = (kpos < S && qp < S && kpos <= qp &&
                               (use_doc == 0u || sQDoc[qq] == kdoc));
                    float pv = 0.0, ds = 0.0;
                    if (ok) {
                        uint idx_s = sS_off + r_sg * 32u + qq;
                        pv = exp2(sS[idx_s] * inv_sqrt_hd_l2 - sLSE[qq]);
                        ds = pv * (sDP[idx_s] - sD[qq]) * inv_sqrt_hd;
                    }
                    sP[sP_off + r_sg * uint(BC_P) + qq] = float16_t(pv);
                    ds_r[j] = float16_t(ds);
                }
            }
            sg_sync();

            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> p0, p1;
            coopMatLoad(p0, sP, sP_off,       uint(BC_P), gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(p1, sP, sP_off + 16u, uint(BC_P), gl_CooperativeMatrixLayoutRowMajor);
            for (uint d = 0u; d < uint(ND); d++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> do0, do1;
                coopMatLoad(do0, sB,  0u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(do1, sB, 16u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
                dva[d] = coopMatMulAdd(p0, do0, dva[d]);
                dva[d] = coopMatMulAdd(p1, do1, dva[d]);
            }
            sg_sync();

            for (uint j = 0u; j < 16u; j++) {
                sP[sP_off + r_sg * uint(BC_P) + c0 + j] = ds_r[j];
            }
            sg_sync();

            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> ds0, ds1;
            coopMatLoad(ds0, sP, sP_off,       uint(BC_P), gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(ds1, sP, sP_off + 16u, uint(BC_P), gl_CooperativeMatrixLayoutRowMajor);
            for (uint d = 0u; d < uint(ND); d++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> q0f, q1f;
                coopMatLoad(q0f, sA,  0u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(q1f, sA, 16u * uint(HD_P) + d * 16u, uint(HD_P), gl_CooperativeMatrixLayoutRowMajor);
                dka[d] = coopMatMulAdd(ds0, q0f, dka[d]);
                dka[d] = coopMatMulAdd(ds1, q1f, dka[d]);
            }
            barrier();
        }
    }

    for (uint d = 0u; d < uint(ND); d++) {
        coopMatStore(dka[d], sS,  sS_off, 16u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatStore(dva[d], sDP, sS_off, 16u, gl_CooperativeMatrixLayoutRowMajor);
        sg_sync();
        if (kpos < S) {
            uint krow = (b * S + kpos) * kvdim + kvh * uint(FA_HD) + d * 16u;
            for (uint j = 0u; j < 8u; j++) {
                uint cc = half_id * 8u + j;
                ST_F(b6, krow + cc, sS[sS_off + r_sg * 16u + cc]  * inv_g_sc);
                ST_F(b7, krow + cc, sDP[sS_off + r_sg * 16u + cc] * inv_g_sc);
            }
        }
        sg_sync();
    }
#endif
