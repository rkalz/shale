/*
 * gk208_train.cl — Kepler GK208 (GT 740M, sm_35) On-Silicon Transformer Trainer
 * Features:
 *   - 64x64 Shared-Memory, 4x4 Register-Tiled SGEMM (NN, NT, TN) with bank-conflict-free padding
 *   - Forward & Backward kernels for Embedding, RMSNorm, RoPE, Causal GQA Attention, SwiGLU, Cross-Entropy
 *   - AdamW optimizer with weight decay & gradient norm scaling
 *   - BitNet b1.58 Straight-Through Estimator (STE) Ternary QAT quantizer kernel
 */

inline float ptx_fma(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

inline float ldg_f1(const __global float* p) {
    float v;
    asm("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

inline float4 ldg_f4(const __global float4* p) {
    float4 v;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

inline float warp_reduce_sum(float v) {
    float t;
    asm volatile("shfl.down.b32 %0, %1, 16, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 8, 31;"  : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 4, 31;"  : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 2, 31;"  : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.down.b32 %0, %1, 1, 31;"  : "=f"(t) : "f"(v)); v += t;
    return v;
}

inline float warp_reduce_max(float v) {
    float t;
    asm volatile("shfl.down.b32 %0, %1, 16, 31;" : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.down.b32 %0, %1, 8, 31;"  : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.down.b32 %0, %1, 4, 31;"  : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.down.b32 %0, %1, 2, 31;"  : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.down.b32 %0, %1, 1, 31;"  : "=f"(t) : "f"(v)); v = fmax(v, t);
    return v;
}

inline float halfwarp_reduce_sum(float v) {
    float t;
    asm volatile("shfl.bfly.b32 %0, %1, 8, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.bfly.b32 %0, %1, 4, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.bfly.b32 %0, %1, 2, 31;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.bfly.b32 %0, %1, 1, 31;" : "=f"(t) : "f"(v)); v += t;
    return v;
}

inline float halfwarp_reduce_max(float v) {
    float t;
    asm volatile("shfl.bfly.b32 %0, %1, 8, 31;" : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.bfly.b32 %0, %1, 4, 31;" : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.bfly.b32 %0, %1, 2, 31;" : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.bfly.b32 %0, %1, 1, 31;" : "=f"(t) : "f"(v)); v = fmax(v, t);
    return v;
}

/* ======================== KEPLER 128x64 REGISTER-TILED SGEMM ======================== */
/* C[M, N] = beta * C[M, N] + A_op * B_op, 16x16 threads/WG, each thread computes 8x4 output tile (32 FMAs/k).
 * Local sizes MUST be (16, 16), global sizes (((N+63)/64)*16, ((M+127)/128)*16).
 */
#define BK 16

__kernel void sgemm_nn(__global const float* A, __global const float* B, __global float* C,
                       int M, int N, int K, float beta) {
    __local float As[BK][129];
    __local float Bs[BK][65];
    int tx = get_local_id(0);
    int ty = get_local_id(1);
    int bx = get_group_id(0) * 64;
    int by = get_group_id(1) * 128;
    int tid = ty * 16 + tx; /* 0..255 */

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        if ((K & 3) == 0) {
            #pragma unroll
            for (int s = 0; s < 2; s++) {
                int idx4 = tid + s * 256;
                int r = idx4 >> 2;
                int c4 = (idx4 & 3) << 2;
                int gr = by + r, gc = k0 + c4;
                if (gr < M && (gc + 3) < K) {
                    float4 v = ldg_f4((const __global float4*)(A + (size_t)gr * K + gc));
                    As[c4 + 0][r] = v.x; As[c4 + 1][r] = v.y; As[c4 + 2][r] = v.z; As[c4 + 3][r] = v.w;
                } else {
                    #pragma unroll
                    for (int t = 0; t < 4; t++)
                        As[c4 + t][r] = (gr < M && (gc + t) < K) ? ldg_f1(A + (size_t)gr * K + gc + t) : 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 8; s++) {
                int idx = tid + s * 256;
                int r = idx >> 4;
                int c = idx & 15;
                int gr = by + r, gc = k0 + c;
                As[c][r] = (gr < M && gc < K) ? ldg_f1(A + (size_t)gr * K + gc) : 0.0f;
            }
        }
        if ((N & 3) == 0) {
            int br = tid >> 4;
            int bc4 = (tid & 15) << 2;
            int gbr = k0 + br, gbc = bx + bc4;
            if (gbr < K && (gbc + 3) < N) {
                float4 v = ldg_f4((const __global float4*)(B + (size_t)gbr * N + gbc));
                Bs[br][bc4 + 0] = v.x; Bs[br][bc4 + 1] = v.y; Bs[br][bc4 + 2] = v.z; Bs[br][bc4 + 3] = v.w;
            } else {
                #pragma unroll
                for (int t = 0; t < 4; t++)
                    Bs[br][bc4 + t] = (gbr < K && (gbc + t) < N) ? ldg_f1(B + (size_t)gbr * N + gbc + t) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                int idx = tid + s * 256;
                int br = idx >> 6;
                int bc = idx & 63;
                int gbr = k0 + br, gbc = bx + bc;
                Bs[br][bc] = (gbr < K && gbc < N) ? ldg_f1(B + (size_t)gbr * N + gbc) : 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float b0 = Bs[k][tx + 0], b1 = Bs[k][tx + 16], b2 = Bs[k][tx + 32], b3 = Bs[k][tx + 48];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float a = As[k][ty + i * 16];
                acc[i][0] = ptx_fma(a, b0, acc[i][0]);
                acc[i][1] = ptx_fma(a, b1, acc[i][1]);
                acc[i][2] = ptx_fma(a, b2, acc[i][2]);
                acc[i][3] = ptx_fma(a, b3, acc[i][3]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < 8; i++) {
        int r = by + ty + i * 16;
        if (r >= M) continue;
        for (int j = 0; j < 4; j++) {
            int c = bx + tx + j * 16;
            if (c < N) {
                size_t off = (size_t)r * N + c;
                C[off] = (beta == 0.0f) ? acc[i][j] : ptx_fma(beta, C[off], acc[i][j]);
            }
        }
    }
}

/* C[M, N] = beta * C[M, N] + A[M, K] * B^T[N, K] */
__kernel void sgemm_nt(__global const float* A, __global const float* B, __global float* C,
                       int M, int N, int K, float beta) {
    __local float As[BK][129];
    __local float Bs[BK][65];
    int tx = get_local_id(0);
    int ty = get_local_id(1);
    int bx = get_group_id(0) * 64;
    int by = get_group_id(1) * 128;
    int tid = ty * 16 + tx;

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        if ((K & 3) == 0) {
            #pragma unroll
            for (int s = 0; s < 2; s++) {
                int idx4 = tid + s * 256;
                int r = idx4 >> 2;
                int c4 = (idx4 & 3) << 2;
                int gr = by + r, gc = k0 + c4;
                if (gr < M && (gc + 3) < K) {
                    float4 v = ldg_f4((const __global float4*)(A + (size_t)gr * K + gc));
                    As[c4 + 0][r] = v.x; As[c4 + 1][r] = v.y; As[c4 + 2][r] = v.z; As[c4 + 3][r] = v.w;
                } else {
                    #pragma unroll
                    for (int t = 0; t < 4; t++)
                        As[c4 + t][r] = (gr < M && (gc + t) < K) ? ldg_f1(A + (size_t)gr * K + gc + t) : 0.0f;
                }
            }
            int br = tid >> 2;
            int bc4 = (tid & 3) << 2;
            int bn = bx + br, bk = k0 + bc4;
            if (bn < N && (bk + 3) < K) {
                float4 v = ldg_f4((const __global float4*)(B + (size_t)bn * K + bk));
                Bs[bc4 + 0][br] = v.x; Bs[bc4 + 1][br] = v.y; Bs[bc4 + 2][br] = v.z; Bs[bc4 + 3][br] = v.w;
            } else {
                #pragma unroll
                for (int t = 0; t < 4; t++)
                    Bs[bc4 + t][br] = (bn < N && (bk + t) < K) ? ldg_f1(B + (size_t)bn * K + bk + t) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 8; s++) {
                int idx = tid + s * 256;
                int r = idx >> 4;
                int c = idx & 15;
                int gr = by + r, gc = k0 + c;
                As[c][r] = (gr < M && gc < K) ? ldg_f1(A + (size_t)gr * K + gc) : 0.0f;
            }
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                int idx = tid + s * 256;
                int r = idx >> 4;
                int c = idx & 15;
                int bn = bx + r, bk = k0 + c;
                Bs[c][r] = (bn < N && bk < K) ? ldg_f1(B + (size_t)bn * K + bk) : 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float b0 = Bs[k][tx + 0], b1 = Bs[k][tx + 16], b2 = Bs[k][tx + 32], b3 = Bs[k][tx + 48];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float a = As[k][ty + i * 16];
                acc[i][0] = ptx_fma(a, b0, acc[i][0]);
                acc[i][1] = ptx_fma(a, b1, acc[i][1]);
                acc[i][2] = ptx_fma(a, b2, acc[i][2]);
                acc[i][3] = ptx_fma(a, b3, acc[i][3]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < 8; i++) {
        int r = by + ty + i * 16;
        if (r >= M) continue;
        for (int j = 0; j < 4; j++) {
            int c = bx + tx + j * 16;
            if (c < N) {
                size_t off = (size_t)r * N + c;
                C[off] = (beta == 0.0f) ? acc[i][j] : ptx_fma(beta, C[off], acc[i][j]);
            }
        }
    }
}

/* C[M, N] = beta * C[M, N] + A^T[K, M] * B[K, N] */
__kernel void sgemm_tn(__global const float* A, __global const float* B, __global float* C,
                       int M, int N, int K, float beta) {
    __local float As[BK][129];
    __local float Bs[BK][65];
    int tx = get_local_id(0);
    int ty = get_local_id(1);
    int bx = get_group_id(0) * 64;
    int by = get_group_id(1) * 128;
    int tid = ty * 16 + tx;

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        if ((M & 3) == 0) {
            #pragma unroll
            for (int s = 0; s < 2; s++) {
                int idx4 = tid + s * 256;
                int kr = idx4 >> 5;
                int kc4 = (idx4 & 31) << 2;
                int gkr = k0 + kr, gmc = by + kc4;
                if (gkr < K && (gmc + 3) < M) {
                    float4 v = ldg_f4((const __global float4*)(A + (size_t)gkr * M + gmc));
                    As[kr][kc4 + 0] = v.x; As[kr][kc4 + 1] = v.y; As[kr][kc4 + 2] = v.z; As[kr][kc4 + 3] = v.w;
                } else {
                    #pragma unroll
                    for (int t = 0; t < 4; t++)
                        As[kr][kc4 + t] = (gkr < K && (gmc + t) < M) ? ldg_f1(A + (size_t)gkr * M + gmc + t) : 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 8; s++) {
                int idx = tid + s * 256;
                int kr = idx >> 7;
                int kc = idx & 127;
                int gkr = k0 + kr;
                As[kr][kc] = (gkr < K && (by + kc) < M) ? ldg_f1(A + (size_t)gkr * M + (by + kc)) : 0.0f;
            }
        }
        if ((N & 3) == 0) {
            int kr = tid >> 4;
            int kc4 = (tid & 15) << 2;
            int gkr = k0 + kr, gnc = bx + kc4;
            if (gkr < K && (gnc + 3) < N) {
                float4 v = ldg_f4((const __global float4*)(B + (size_t)gkr * N + gnc));
                Bs[kr][kc4 + 0] = v.x; Bs[kr][kc4 + 1] = v.y; Bs[kr][kc4 + 2] = v.z; Bs[kr][kc4 + 3] = v.w;
            } else {
                #pragma unroll
                for (int t = 0; t < 4; t++)
                    Bs[kr][kc4 + t] = (gkr < K && (gnc + t) < N) ? ldg_f1(B + (size_t)gkr * N + gnc + t) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                int idx = tid + s * 256;
                int kr = idx >> 6;
                int kc = idx & 63;
                int gkr = k0 + kr;
                Bs[kr][kc] = (gkr < K && (bx + kc) < N) ? ldg_f1(B + (size_t)gkr * N + (bx + kc)) : 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float b0 = Bs[k][tx + 0], b1 = Bs[k][tx + 16], b2 = Bs[k][tx + 32], b3 = Bs[k][tx + 48];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float a = As[k][ty + i * 16];
                acc[i][0] = ptx_fma(a, b0, acc[i][0]);
                acc[i][1] = ptx_fma(a, b1, acc[i][1]);
                acc[i][2] = ptx_fma(a, b2, acc[i][2]);
                acc[i][3] = ptx_fma(a, b3, acc[i][3]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < 8; i++) {
        int r = by + ty + i * 16;
        if (r >= M) continue;
        for (int j = 0; j < 4; j++) {
            int c = bx + tx + j * 16;
            if (c < N) {
                size_t off = (size_t)r * N + c;
                C[off] = (beta == 0.0f) ? acc[i][j] : ptx_fma(beta, C[off], acc[i][j]);
            }
        }
    }
}

/* ======================== KEPLER 128x128 DOUBLE-BUFFERED 8x8 SGEMM (BK=8) ======================== */
inline float4 load_a_tile_nn(__global const float* A, int M, int K, int by, int k0, int tid) {
    int ar = tid >> 1, ac = (tid & 1) << 2;
    int gr = by + ar, gc = k0 + ac;
    if ((K & 3) == 0 && gr < M && (gc + 3) < K) {
        return ldg_f4((const __global float4*)(A + (size_t)gr * K + gc));
    }
    return (float4)(
        (gr < M && gc + 0 < K) ? ldg_f1(A + (size_t)gr * K + gc + 0) : 0.0f,
        (gr < M && gc + 1 < K) ? ldg_f1(A + (size_t)gr * K + gc + 1) : 0.0f,
        (gr < M && gc + 2 < K) ? ldg_f1(A + (size_t)gr * K + gc + 2) : 0.0f,
        (gr < M && gc + 3 < K) ? ldg_f1(A + (size_t)gr * K + gc + 3) : 0.0f);
}

inline float4 load_row_tile_k(__global const float* T, int rows, int cols, int rbase, int k0, int tid) {
    int rr = tid >> 5, rc = (tid & 31) << 2;
    int gr = k0 + rr, gc = rbase + rc;
    if ((cols & 3) == 0 && gr < rows && (gc + 3) < cols) {
        return ldg_f4((const __global float4*)(T + (size_t)gr * cols + gc));
    }
    return (float4)(
        (gr < rows && gc + 0 < cols) ? ldg_f1(T + (size_t)gr * cols + gc + 0) : 0.0f,
        (gr < rows && gc + 1 < cols) ? ldg_f1(T + (size_t)gr * cols + gc + 1) : 0.0f,
        (gr < rows && gc + 2 < cols) ? ldg_f1(T + (size_t)gr * cols + gc + 2) : 0.0f,
        (gr < rows && gc + 3 < cols) ? ldg_f1(T + (size_t)gr * cols + gc + 3) : 0.0f);
}

__kernel void sgemm128_nn(__global const float* A, __global const float* B, __global float* C,
                          int M, int N, int K, float beta) {
    __local float As[2][8][129];
    __local float Bs[2][8][129];
    int tx = get_local_id(0), ty = get_local_id(1);
    int bx = get_group_id(0) * 128, by = get_group_id(1) * 128;
    int tid = ty * 16 + tx;
    int ar = tid >> 1, ac = (tid & 1) << 2;
    int br = tid >> 5, bc = (tid & 31) << 2;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

    if (K > 0) {
        float4 a0 = load_a_tile_nn(A, M, K, by, 0, tid);
        float4 b0 = load_row_tile_k(B, K, N, bx, 0, tid);
        As[0][ac + 0][ar] = a0.x; As[0][ac + 1][ar] = a0.y; As[0][ac + 2][ar] = a0.z; As[0][ac + 3][ar] = a0.w;
        Bs[0][br][bc + 0] = b0.x; Bs[0][br][bc + 1] = b0.y; Bs[0][br][bc + 2] = b0.z; Bs[0][br][bc + 3] = b0.w;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += 8) {
        int nk = k0 + 8;
        float4 na = (float4)(0.0f), nb = (float4)(0.0f);
        if (nk < K) {
            na = load_a_tile_nn(A, M, K, by, nk, tid);
            nb = load_row_tile_k(B, K, N, bx, nk, tid);
        }

        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float av[8], bv[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) av[i] = As[cur][k][ty + i * 16];
            #pragma unroll
            for (int j = 0; j < 8; j++) bv[j] = Bs[cur][k][tx + j * 16];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = ptx_fma(av[i], bv[j], acc[i][j]);
            }
        }

        if (nk < K) {
            int nxt = cur ^ 1;
            As[nxt][ac + 0][ar] = na.x; As[nxt][ac + 1][ar] = na.y; As[nxt][ac + 2][ar] = na.z; As[nxt][ac + 3][ar] = na.w;
            Bs[nxt][br][bc + 0] = nb.x; Bs[nxt][br][bc + 1] = nb.y; Bs[nxt][br][bc + 2] = nb.z; Bs[nxt][br][bc + 3] = nb.w;
            barrier(CLK_LOCAL_MEM_FENCE);
            cur = nxt;
        }
    }

    for (int i = 0; i < 8; i++) {
        int r = by + ty + i * 16;
        if (r >= M) continue;
        for (int j = 0; j < 8; j++) {
            int c = bx + tx + j * 16;
            if (c < N) {
                size_t off = (size_t)r * N + c;
                C[off] = (beta == 0.0f) ? acc[i][j] : ptx_fma(beta, C[off], acc[i][j]);
            }
        }
    }
}

__kernel void sgemm128_nt(__global const float* A, __global const float* B, __global float* C,
                          int M, int N, int K, float beta) {
    __local float As[2][8][129];
    __local float Bs[2][8][129];
    int tx = get_local_id(0), ty = get_local_id(1);
    int bx = get_group_id(0) * 128, by = get_group_id(1) * 128;
    int tid = ty * 16 + tx;
    int ar = tid >> 1, ac = (tid & 1) << 2;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

    if (K > 0) {
        float4 a0 = load_a_tile_nn(A, M, K, by, 0, tid);
        float4 b0 = load_a_tile_nn(B, N, K, bx, 0, tid);
        As[0][ac + 0][ar] = a0.x; As[0][ac + 1][ar] = a0.y; As[0][ac + 2][ar] = a0.z; As[0][ac + 3][ar] = a0.w;
        Bs[0][ac + 0][ar] = b0.x; Bs[0][ac + 1][ar] = b0.y; Bs[0][ac + 2][ar] = b0.z; Bs[0][ac + 3][ar] = b0.w;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += 8) {
        int nk = k0 + 8;
        float4 na = (float4)(0.0f), nb = (float4)(0.0f);
        if (nk < K) {
            na = load_a_tile_nn(A, M, K, by, nk, tid);
            nb = load_a_tile_nn(B, N, K, bx, nk, tid);
        }

        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float av[8], bv[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) av[i] = As[cur][k][ty + i * 16];
            #pragma unroll
            for (int j = 0; j < 8; j++) bv[j] = Bs[cur][k][tx + j * 16];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = ptx_fma(av[i], bv[j], acc[i][j]);
            }
        }

        if (nk < K) {
            int nxt = cur ^ 1;
            As[nxt][ac + 0][ar] = na.x; As[nxt][ac + 1][ar] = na.y; As[nxt][ac + 2][ar] = na.z; As[nxt][ac + 3][ar] = na.w;
            Bs[nxt][ac + 0][ar] = nb.x; Bs[nxt][ac + 1][ar] = nb.y; Bs[nxt][ac + 2][ar] = nb.z; Bs[nxt][ac + 3][ar] = nb.w;
            barrier(CLK_LOCAL_MEM_FENCE);
            cur = nxt;
        }
    }

    for (int i = 0; i < 8; i++) {
        int r = by + ty + i * 16;
        if (r >= M) continue;
        for (int j = 0; j < 8; j++) {
            int c = bx + tx + j * 16;
            if (c < N) {
                size_t off = (size_t)r * N + c;
                C[off] = (beta == 0.0f) ? acc[i][j] : ptx_fma(beta, C[off], acc[i][j]);
            }
        }
    }
}

__kernel void sgemm128_tn(__global const float* A, __global const float* B, __global float* C,
                          int M, int N, int K, float beta) {
    __local float As[2][8][129];
    __local float Bs[2][8][129];
    int tx = get_local_id(0), ty = get_local_id(1);
    int bx = get_group_id(0) * 128, by = get_group_id(1) * 128;
    int tid = ty * 16 + tx;
    int kr = tid >> 5, kc = (tid & 31) << 2;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

    if (K > 0) {
        float4 a0 = load_row_tile_k(A, K, M, by, 0, tid);
        float4 b0 = load_row_tile_k(B, K, N, bx, 0, tid);
        As[0][kr][kc + 0] = a0.x; As[0][kr][kc + 1] = a0.y; As[0][kr][kc + 2] = a0.z; As[0][kr][kc + 3] = a0.w;
        Bs[0][kr][kc + 0] = b0.x; Bs[0][kr][kc + 1] = b0.y; Bs[0][kr][kc + 2] = b0.z; Bs[0][kr][kc + 3] = b0.w;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += 8) {
        int nk = k0 + 8;
        float4 na = (float4)(0.0f), nb = (float4)(0.0f);
        if (nk < K) {
            na = load_row_tile_k(A, K, M, by, nk, tid);
            nb = load_row_tile_k(B, K, N, bx, nk, tid);
        }

        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float av[8], bv[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) av[i] = As[cur][k][ty + i * 16];
            #pragma unroll
            for (int j = 0; j < 8; j++) bv[j] = Bs[cur][k][tx + j * 16];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = ptx_fma(av[i], bv[j], acc[i][j]);
            }
        }

        if (nk < K) {
            int nxt = cur ^ 1;
            As[nxt][kr][kc + 0] = na.x; As[nxt][kr][kc + 1] = na.y; As[nxt][kr][kc + 2] = na.z; As[nxt][kr][kc + 3] = na.w;
            Bs[nxt][kr][kc + 0] = nb.x; Bs[nxt][kr][kc + 1] = nb.y; Bs[nxt][kr][kc + 2] = nb.z; Bs[nxt][kr][kc + 3] = nb.w;
            barrier(CLK_LOCAL_MEM_FENCE);
            cur = nxt;
        }
    }

    for (int i = 0; i < 8; i++) {
        int r = by + ty + i * 16;
        if (r >= M) continue;
        for (int j = 0; j < 8; j++) {
            int c = bx + tx + j * 16;
            if (c < N) {
                size_t off = (size_t)r * N + c;
                C[off] = (beta == 0.0f) ? acc[i][j] : ptx_fma(beta, C[off], acc[i][j]);
            }
        }
    }
}

/* ======================== BITNET b1.58 STE QAT KERNEL ======================== */
/* Row-wise AbsMean ternary quantization into shadow FP32 weights for QAT forward/backward */
__kernel void quantize_ste_t158(__global const float* W_master, __global float* W_q, int rows, int cols) {
    int row = get_group_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float smem[16];
    if (row >= rows) return;

    const __global float* wr = W_master + (size_t)row * cols;
    __global float* qr = W_q + (size_t)row * cols;

    float s_abs = 0.0f;
    for (int c = lid; c < cols; c += lsz) s_abs += fabs(wr[c]);
    s_abs = warp_reduce_sum(s_abs);
    if (lane == 0) smem[wid] = s_abs;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = fmax(v / (float)cols, 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float gamma = smem[0];
    float inv_g = 1.0f / gamma;
    for (int c = lid; c < cols; c += lsz) {
        float scaled = wr[c] * inv_g;
        float q = (scaled > 0.5f) ? gamma : ((scaled < -0.5f) ? -gamma : 0.0f);
        qr[c] = q;
    }
}

/* ======================== TRANSFORMER FWD / BWD KERNELS ======================== */

__kernel void embed_fwd(__global const float* emb, __global const int* toks, __global float* out, int N_tok, int d) {
    int tid = get_global_id(0);
    int total = N_tok * d;
    if (tid < total) {
        int t = tid / d;
        int c = tid - t * d;
        out[tid] = emb[(size_t)toks[t] * d + c];
    }
}

__kernel void embed_bwd(__global float* d_emb, __global const int* toks, __global const float* d_out, int N_tok, int d) {
    /* Atomic-free across different d columns! Each thread handles 1 column c across all N_tok */
    int c = get_global_id(0);
    if (c >= d) return;
    for (int t = 0; t < N_tok; t++) {
        int tok = toks[t];
        d_emb[(size_t)tok * d + c] += d_out[(size_t)t * d + c];
    }
}

__kernel void rmsnorm_fwd(__global const float* X, __global const float* W, __global float* O, __global float* inv_rms_out,
                          int N_tok, int d, float eps) {
    int t = get_group_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float smem[16];
    if (t >= N_tok) return;

    const __global float* xt = X + (size_t)t * d;
    __global float* ot = O + (size_t)t * d;
    float ss = 0.0f;
    for (int i = lid; i < d; i += lsz) { float v = xt[i]; ss = ptx_fma(v, v, ss); }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            float inv = rsqrt(v / (float)d + eps);
            smem[0] = inv;
            inv_rms_out[t] = inv;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = smem[0];
    for (int i = lid; i < d; i += lsz) ot[i] = xt[i] * inv * W[i];
}

/* dX += inv * (W * dY - X * inv^2 * mean(W * dY * X)) ; dW += sum_t (X * inv * dY) */
__kernel void rmsnorm_bwd_dx(__global const float* dY, __global const float* X, __global const float* W,
                             __global const float* inv_rms, __global float* dX, int N_tok, int d) {
    int t = get_group_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float smem[16];
    if (t >= N_tok) return;

    const __global float* dy = dY + (size_t)t * d;
    const __global float* x  = X  + (size_t)t * d;
    __global float* dx       = dX + (size_t)t * d;
    float inv = inv_rms[t];

    float dot = 0.0f;
    for (int i = lid; i < d; i += lsz) {
        dot = ptx_fma(W[i] * dy[i], x[i], dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[wid] = dot;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = (v * inv * inv) / (float)d;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float c = smem[0];
    for (int i = lid; i < d; i += lsz) {
        dx[i] += inv * (W[i] * dy[i] - x[i] * c);
    }
}

__kernel void rmsnorm_bwd_dw(__global const float* dY, __global const float* X,
                             __global const float* inv_rms, __global float* dW, int N_tok, int d) {
    __local float smem[8][33];
    int tx = get_local_id(0);
    int ty = get_local_id(1);
    int i = get_group_id(0) * 32 + tx;
    float acc = 0.0f;
    if (i < d) {
        for (int t = ty; t < N_tok; t += 8) {
            acc = ptx_fma(ldg_f1(X + (size_t)t * d + i) * ldg_f1(inv_rms + t), ldg_f1(dY + (size_t)t * d + i), acc);
        }
    }
    smem[ty][tx] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ty < 4) smem[ty][tx] += smem[ty + 4][tx];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ty < 2) smem[ty][tx] += smem[ty + 2][tx];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ty == 0 && i < d) {
        dW[i] += smem[0][tx] + smem[1][tx];
    }
}

__kernel void rope_fwd_bwd(__global float* X, __global const float* rope_cos, __global const float* rope_sin,
                           int B, int S, int n_heads, int head_dim, int is_bwd) {
    int tid = get_global_id(0);
    int half_hd = head_dim >> 1;
    int total = B * S * n_heads * half_hd;
    if (tid >= total) return;

    int i = tid % half_hd;
    int tmp = tid / half_hd;
    int h = tmp % n_heads;
    tmp /= n_heads;
    int s = tmp % S;
    int b = tmp / S;

    float c = rope_cos[s * half_hd + i];
    float sn = rope_sin[s * half_hd + i];
    if (is_bwd) sn = -sn;

    size_t base = ((size_t)(b * S + s) * n_heads + h) * head_dim + i;
    float x0 = X[base];
    float x1 = X[base + half_hd];
    X[base]           = x0 * c - x1 * sn;
    X[base + half_hd] = x0 * sn + x1 * c;
}

/* Wave-5 Zero-Shuffle 16-Query Tiled Causal GQA Attention Forward (lws=256) */
__kernel void attn_fwd(__global const float* Q, __global const float* K, __global const float* V,
                       __global float* O, __global float* P_probs,
                       int B, int S, int n_heads, int n_kv_heads, int head_dim) {
    __local float sQ[16][33];
    __local float sKV[32][33];
    __local float s_p[16][257];
    int lid = get_local_id(0);

    if (head_dim <= 32 && S <= 256) {
        int wg = get_group_id(0);
        int n_qblocks = (S + 15) >> 4;
        int q_block = wg % n_qblocks;
        int tmp = wg / n_qblocks;
        int h = tmp % n_heads;
        int b = tmp / n_heads;
        int q_base = q_block << 4;
        int q_end = q_base + 16;
        if (q_end > S) q_end = S;

        int kv_mul = n_heads / n_kv_heads;
        int kvh = h / kv_mul;
        int q_dim = n_heads * head_dim;
        int kv_dim = n_kv_heads * head_dim;
        float inv_sqrt = rsqrt((float)head_dim);

        int ty = lid >> 4; /* 0..15 query row */
        int tx = lid & 15; /* 0..15 half-tile col */
        int q_pos = q_base + ty;

        const __global float* qbase = Q + (size_t)(b * S) * q_dim + h * head_dim;
        const __global float* kbase = K + (size_t)(b * S) * kv_dim + kvh * head_dim;
        const __global float* vbase = V + (size_t)(b * S) * kv_dim + kvh * head_dim;

        /* Cooperatively load sQ[16][32] (2 floats/thread) */
        int lc = lid & 31;
        int lr0 = lid >> 5;
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            int r = lr0 + (k << 3);
            int qp = q_base + r;
            sQ[r][lc] = (qp < S && lc < head_dim) ? ldg_f1(qbase + (size_t)qp * q_dim + lc) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        /* Phase 1: S = Q @ K^T (ZERO warp shuffles) */
        for (int t0 = 0; t0 < q_end; t0 += 32) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int dt = lr0 + (k << 3);
                int t = t0 + dt;
                sKV[lc][dt] = (t < q_end && lc < head_dim) ? ldg_f1(kbase + (size_t)t * kv_dim + lc) : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll 8
            for (int d = 0; d < head_dim; d++) {
                float qv = sQ[ty][d];
                s0 = ptx_fma(qv, sKV[d][tx], s0);
                s1 = ptx_fma(qv, sKV[d][tx + 16], s1);
            }
            s_p[ty][t0 + tx]      = s0 * inv_sqrt;
            s_p[ty][t0 + tx + 16] = s1 * inv_sqrt;
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        /* Phase 2: Half-warp Softmax (16 lanes/row) + coalesced P_probs write */
        if (q_pos < S) {
            float max_s = -1e30f;
            for (int t = tx; t <= q_pos; t += 16) max_s = fmax(max_s, s_p[ty][t]);
            max_s = halfwarp_reduce_max(max_s);

            float sum_e = 0.0f;
            for (int t = tx; t <= q_pos; t += 16) {
                float e = exp(s_p[ty][t] - max_s);
                s_p[ty][t] = e;
                sum_e += e;
            }
            sum_e = halfwarp_reduce_sum(sum_e);
            float inv_se = 1.0f / sum_e;

            __global float* ph = P_probs + ((size_t)(b * n_heads + h) * S + q_pos) * S;
            for (int t = tx; t <= q_pos; t += 16) {
                float p = s_p[ty][t] * inv_se;
                s_p[ty][t] = p;
                ph[t] = p;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        /* Phase 3: O = P @ V (ZERO warp shuffles) */
        float o0 = 0.0f, o1 = 0.0f;
        for (int t0 = 0; t0 < q_end; t0 += 32) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int dt = lr0 + (k << 3);
                int t = t0 + dt;
                sKV[dt][lc] = (t < q_end && lc < head_dim) ? ldg_f1(vbase + (size_t)t * kv_dim + lc) : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (q_pos < S) {
                int dt_lim = q_pos - t0 + 1;
                if (dt_lim > 32) dt_lim = 32;
                for (int dt = 0; dt < dt_lim; dt++) {
                    float pv = s_p[ty][t0 + dt];
                    o0 = ptx_fma(pv, sKV[dt][tx], o0);
                    o1 = ptx_fma(pv, sKV[dt][tx + 16], o1);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (q_pos < S) {
            __global float* oh = O + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
            if (tx < head_dim)      oh[tx]      = o0;
            if (tx + 16 < head_dim) oh[tx + 16] = o1;
        }
        return;
    }

    int wid = lid >> 5;
    int lane = lid & 31;
    int n_qblocks = (S + 15) >> 4;
    int wgid = get_group_id(0);
    int q_block = wgid % n_qblocks;
    int tmp = wgid / n_qblocks;
    int h = tmp % n_heads;
    int b = tmp / n_heads;
    if (b >= B) return;

    int kv_mul = n_heads / n_kv_heads;
    int kvh = h / kv_mul;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    float inv_sqrt = rsqrt((float)head_dim);

    for (int qi = 0; qi < 2; qi++) {
        int q_pos = (q_block << 4) + (wid << 1) + qi;
        if (q_pos >= S) continue;

        const __global float* qh = Q + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
        __global float* ph = P_probs + ((size_t)(b * n_heads + h) * S + q_pos) * S;

        float q0 = (lane < head_dim) ? ldg_f1(qh + lane) : 0.0f;
        float q1 = (lane + 32 < head_dim) ? ldg_f1(qh + lane + 32) : 0.0f;

        float max_s = -1e30f;
        for (int t = 0; t <= q_pos; t++) {
            const __global float* kh = K + (size_t)(b * S + t) * kv_dim + kvh * head_dim;
            float dot = 0.0f;
            if (lane < head_dim)      dot = ptx_fma(q0, ldg_f1(kh + lane), dot);
            if (lane + 32 < head_dim) dot = ptx_fma(q1, ldg_f1(kh + lane + 32), dot);
            dot = warp_reduce_sum(dot) * inv_sqrt;
            float bcast;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast) : "f"(dot));
            dot = bcast;
            if (lane == 0) ph[t] = dot;
            if (dot > max_s) max_s = dot;
        }
        mem_fence(CLK_GLOBAL_MEM_FENCE);

        float sum_e = 0.0f;
        for (int t = lane; t <= q_pos; t += 32) {
            float e = exp(ph[t] - max_s);
            ph[t] = e;
            sum_e += e;
        }
        sum_e = warp_reduce_sum(sum_e);
        float bcast_se;
        asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast_se) : "f"(sum_e));
        float inv_se = 1.0f / bcast_se;
        for (int t = lane; t <= q_pos; t += 32) ph[t] *= inv_se;
        mem_fence(CLK_GLOBAL_MEM_FENCE);

        float o0 = 0.0f, o1 = 0.0f;
        for (int t = 0; t <= q_pos; t++) {
            float p = ph[t];
            const __global float* vh = V + (size_t)(b * S + t) * kv_dim + kvh * head_dim;
            if (lane < head_dim)      o0 = ptx_fma(p, ldg_f1(vh + lane), o0);
            if (lane + 32 < head_dim) o1 = ptx_fma(p, ldg_f1(vh + lane + 32), o1);
        }
        __global float* oh = O + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
        if (lane < head_dim)      oh[lane]      = o0;
        if (lane + 32 < head_dim) oh[lane + 32] = o1;
    }
}

/* Wave-5 Zero-Shuffle 16-Query Tiled Attention Backward dQ (lws=256) */
__kernel void attn_bwd_dq(__global const float* dO, __global const float* K, __global const float* V,
                          __global const float* P_probs, __global float* dS_buf, __global float* dQ,
                          int B, int S, int n_heads, int n_kv_heads, int head_dim) {
    __local float sdO[16][33];
    __local float sKV[32][33];
    __local float s_ds[16][257];
    int lid = get_local_id(0);

    if (head_dim <= 32 && S <= 256) {
        int wg = get_group_id(0);
        int n_qblocks = (S + 15) >> 4;
        int q_block = wg % n_qblocks;
        int tmp = wg / n_qblocks;
        int h = tmp % n_heads;
        int b = tmp / n_heads;
        int q_base = q_block << 4;
        int q_end = q_base + 16;
        if (q_end > S) q_end = S;

        int kv_mul = n_heads / n_kv_heads;
        int kvh = h / kv_mul;
        int q_dim = n_heads * head_dim;
        int kv_dim = n_kv_heads * head_dim;
        float inv_sqrt = rsqrt((float)head_dim);

        int ty = lid >> 4;
        int tx = lid & 15;
        int q_pos = q_base + ty;

        const __global float* dobase = dO + (size_t)(b * S) * q_dim + h * head_dim;
        const __global float* ph     = P_probs + ((size_t)(b * n_heads + h) * S + ((q_pos < S) ? q_pos : q_base)) * S;
        __global float* dsh          = dS_buf  + ((size_t)(b * n_heads + h) * S + ((q_pos < S) ? q_pos : q_base)) * S;
        const __global float* kbase  = K + (size_t)(b * S) * kv_dim + kvh * head_dim;
        const __global float* vbase  = V + (size_t)(b * S) * kv_dim + kvh * head_dim;

        int lc = lid & 31;
        int lr0 = lid >> 5;
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            int r = lr0 + (k << 3);
            int qp = q_base + r;
            sdO[r][lc] = (qp < S && lc < head_dim) ? ldg_f1(dobase + (size_t)qp * q_dim + lc) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        /* Phase 1: dP = dO @ V^T + half-warp sum for D */
        float D_part = 0.0f;
        for (int t0 = 0; t0 < q_end; t0 += 32) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int dt = lr0 + (k << 3);
                int t = t0 + dt;
                sKV[lc][dt] = (t < q_end && lc < head_dim) ? ldg_f1(vbase + (size_t)t * kv_dim + lc) : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            float dp0 = 0.0f, dp1 = 0.0f;
            #pragma unroll 8
            for (int d = 0; d < head_dim; d++) {
                float dov = sdO[ty][d];
                dp0 = ptx_fma(dov, sKV[d][tx], dp0);
                dp1 = ptx_fma(dov, sKV[d][tx + 16], dp1);
            }
            s_ds[ty][t0 + tx]      = dp0;
            s_ds[ty][t0 + tx + 16] = dp1;
            if (q_pos < S) {
                if (t0 + tx <= q_pos)      D_part = ptx_fma(ldg_f1(ph + t0 + tx), dp0, D_part);
                if (t0 + tx + 16 <= q_pos) D_part = ptx_fma(ldg_f1(ph + t0 + tx + 16), dp1, D_part);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float D = halfwarp_reduce_sum(D_part);

        /* Phase 2: dS = P * (dP - D) * inv_sqrt */
        if (q_pos < S) {
            for (int t = tx; t <= q_pos; t += 16) {
                float ds = ldg_f1(ph + t) * (s_ds[ty][t] - D) * inv_sqrt;
                s_ds[ty][t] = ds;
                dsh[t] = ds;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        /* Phase 3: dQ = dS @ K */
        float dq0 = 0.0f, dq1 = 0.0f;
        for (int t0 = 0; t0 < q_end; t0 += 32) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int dt = lr0 + (k << 3);
                int t = t0 + dt;
                sKV[dt][lc] = (t < q_end && lc < head_dim) ? ldg_f1(kbase + (size_t)t * kv_dim + lc) : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (q_pos < S) {
                int dt_lim = q_pos - t0 + 1;
                if (dt_lim > 32) dt_lim = 32;
                for (int dt = 0; dt < dt_lim; dt++) {
                    float dsv = s_ds[ty][t0 + dt];
                    dq0 = ptx_fma(dsv, sKV[dt][tx], dq0);
                    dq1 = ptx_fma(dsv, sKV[dt][tx + 16], dq1);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (q_pos < S) {
            __global float* dqh = dQ + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
            if (tx < head_dim)      dqh[tx]      = dq0;
            if (tx + 16 < head_dim) dqh[tx + 16] = dq1;
        }
        return;
    }

    int wid = lid >> 5;
    int lane = lid & 31;
    int n_qblocks = (S + 15) >> 4;
    int wgid = get_group_id(0);
    int q_block = wgid % n_qblocks;
    int tmp = wgid / n_qblocks;
    int h = tmp % n_heads;
    int b = tmp / n_heads;
    if (b >= B) return;

    int kv_mul = n_heads / n_kv_heads;
    int kvh = h / kv_mul;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    float inv_sqrt = rsqrt((float)head_dim);

    for (int qi = 0; qi < 2; qi++) {
        int q_pos = (q_block << 4) + (wid << 1) + qi;
        if (q_pos >= S) continue;

        const __global float* doh = dO + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
        const __global float* ph = P_probs + ((size_t)(b * n_heads + h) * S + q_pos) * S;
        __global float* dsh = dS_buf + ((size_t)(b * n_heads + h) * S + q_pos) * S;

        float do0 = (lane < head_dim) ? ldg_f1(doh + lane) : 0.0f;
        float do1 = (lane + 32 < head_dim) ? ldg_f1(doh + lane + 32) : 0.0f;

        float D = 0.0f;
        for (int t = 0; t <= q_pos; t++) {
            const __global float* vh = V + (size_t)(b * S + t) * kv_dim + kvh * head_dim;
            float dp = 0.0f;
            if (lane < head_dim)      dp = ptx_fma(do0, ldg_f1(vh + lane), dp);
            if (lane + 32 < head_dim) dp = ptx_fma(do1, ldg_f1(vh + lane + 32), dp);
            dp = warp_reduce_sum(dp);
            float bcast_dp;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast_dp) : "f"(dp));
            float p = ldg_f1(ph + t);
            if (lane == 0) {
                dsh[t] = bcast_dp;
                D = ptx_fma(p, bcast_dp, D);
            }
        }
        float bcast_D;
        asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast_D) : "f"(D));
        D = bcast_D;
        mem_fence(CLK_GLOBAL_MEM_FENCE);

        float dq0 = 0.0f, dq1 = 0.0f;
        for (int t = 0; t <= q_pos; t++) {
            float ds = ldg_f1(ph + t) * (dsh[t] - D) * inv_sqrt;
            if (lane == 0) dsh[t] = ds;
            const __global float* kh = K + (size_t)(b * S + t) * kv_dim + kvh * head_dim;
            if (lane < head_dim)      dq0 = ptx_fma(ds, ldg_f1(kh + lane), dq0);
            if (lane + 32 < head_dim) dq1 = ptx_fma(ds, ldg_f1(kh + lane + 32), dq1);
        }
        __global float* dqh = dQ + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
        if (lane < head_dim)      dqh[lane]      = dq0;
        if (lane + 32 < head_dim) dqh[lane + 32] = dq1;
    }
}

/* Wave-5 Coalesced 16-Column Tiled Attention Backward dK/dV (lws=128) */
__kernel void attn_bwd_dkv(__global const float* dO, __global const float* Q,
                           __global const float* P_probs, __global const float* dS_buf,
                           __global float* dK, __global float* dV,
                           int B, int S, int n_heads, int n_kv_heads, int head_dim) {
    __local float sQ[16][33];
    __local float sdO[16][33];
    __local float sP[16][17];
    __local float sdS[16][17];
    int lid = get_local_id(0);
    int wid = lid >> 5;
    int lane = lid & 31;

    if (head_dim <= 32 && S <= 256) {
        int wg = get_group_id(0);
        int n_tblocks = (S + 15) >> 4;
        int t_block = wg % n_tblocks;
        int tmp = wg / n_tblocks;
        int kvh = tmp % n_kv_heads;
        int b = tmp / n_kv_heads;
        int t_base = t_block << 4;

        int kv_mul = n_heads / n_kv_heads;
        int q_dim = n_heads * head_dim;
        int kv_dim = n_kv_heads * head_dim;
        int tc = wid << 2; /* warp owns 4 contiguous t columns: tc + 0..3 */

        float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dk3 = 0.0f;
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;

        for (int g = 0; g < kv_mul; g++) {
            int h = kvh * kv_mul + g;
            const __global float* qbase  = Q       + (size_t)(b * S) * q_dim + h * head_dim;
            const __global float* dobase = dO      + (size_t)(b * S) * q_dim + h * head_dim;
            const __global float* pbase  = P_probs + (size_t)(b * n_heads + h) * S * S;
            const __global float* dsbase = dS_buf  + (size_t)(b * n_heads + h) * S * S;

            for (int q0 = t_base; q0 < S; q0 += 16) {
                /* Cooperatively load sQ[16][32] & sdO[16][32] */
                for (int dq = wid; dq < 16; dq += 4) {
                    int qp = q0 + dq;
                    int ok = (qp < S && lane < head_dim);
                    sQ[dq][lane]  = ok ? ldg_f1(qbase  + (size_t)qp * q_dim + lane) : 0.0f;
                    sdO[dq][lane] = ok ? ldg_f1(dobase + (size_t)qp * q_dim + lane) : 0.0f;
                }
                /* Cooperatively load sP[16][16] & sdS[16][16] with 100% coalesced row reads + causal mask */
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    int idx = lid + (k << 7);
                    int dq = idx >> 4;
                    int dt = idx & 15;
                    int qp = q0 + dq;
                    int tp = t_base + dt;
                    int valid = (qp < S && tp <= qp && tp < S);
                    size_t poff = (size_t)qp * S + tp;
                    sP[dq][dt]  = valid ? ldg_f1(pbase  + poff) : 0.0f;
                    sdS[dq][dt] = valid ? ldg_f1(dsbase + poff) : 0.0f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                #pragma unroll 4
                for (int dq = 0; dq < 16; dq++) {
                    float qv  = sQ[dq][lane];
                    float dov = sdO[dq][lane];
                    dk0 = ptx_fma(sdS[dq][tc + 0], qv, dk0); dv0 = ptx_fma(sP[dq][tc + 0], dov, dv0);
                    dk1 = ptx_fma(sdS[dq][tc + 1], qv, dk1); dv1 = ptx_fma(sP[dq][tc + 1], dov, dv1);
                    dk2 = ptx_fma(sdS[dq][tc + 2], qv, dk2); dv2 = ptx_fma(sP[dq][tc + 2], dov, dv2);
                    dk3 = ptx_fma(sdS[dq][tc + 3], qv, dk3); dv3 = ptx_fma(sP[dq][tc + 3], dov, dv3);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }

        if (lane < head_dim) {
            float dks[4] = { dk0, dk1, dk2, dk3 };
            float dvs[4] = { dv0, dv1, dv2, dv3 };
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int t = t_base + tc + k;
                if (t < S) {
                    size_t off = (size_t)(b * S + t) * kv_dim + kvh * head_dim + lane;
                    dK[off] = dks[k];
                    dV[off] = dvs[k];
                }
            }
        }
        return;
    }

    int n_tblocks = (S + 15) >> 4;
    int wg = get_group_id(0);
    int t_block = wg % n_tblocks;
    int tmp = wg / n_tblocks;
    int kvh = tmp % n_kv_heads;
    int b = tmp / n_kv_heads;
    if (b >= B) return;

    int kv_mul = n_heads / n_kv_heads;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;

    for (int ti = 0; ti < 4; ti++) {
        int t = (t_block << 4) + (wid << 2) + ti;
        if (t >= S) continue;

        float dk0 = 0.0f, dk1 = 0.0f;
        float dv0 = 0.0f, dv1 = 0.0f;
        for (int g = 0; g < kv_mul; g++) {
            int h = kvh * kv_mul + g;
            for (int q_pos = t; q_pos < S; q_pos++) {
                float p  = ldg_f1(P_probs + ((size_t)(b * n_heads + h) * S + q_pos) * S + t);
                float ds = ldg_f1(dS_buf  + ((size_t)(b * n_heads + h) * S + q_pos) * S + t);
                const __global float* qh  = Q  + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
                const __global float* doh = dO + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
                if (lane < head_dim) {
                    dk0 = ptx_fma(ds, ldg_f1(qh + lane), dk0);
                    dv0 = ptx_fma(p, ldg_f1(doh + lane), dv0);
                }
                if (lane + 32 < head_dim) {
                    dk1 = ptx_fma(ds, ldg_f1(qh + lane + 32), dk1);
                    dv1 = ptx_fma(p, ldg_f1(doh + lane + 32), dv1);
                }
            }
        }
        __global float* dkh = dK + (size_t)(b * S + t) * kv_dim + kvh * head_dim;
        __global float* dvh = dV + (size_t)(b * S + t) * kv_dim + kvh * head_dim;
        if (lane < head_dim)      { dkh[lane] = dk0; dvh[lane] = dv0; }
        if (lane + 32 < head_dim) { dkh[lane + 32] = dk1; dvh[lane + 32] = dv1; }
    }
}

__kernel void swiglu_fwd(__global const float* h1, __global const float* h3, __global float* out, int total) {
    int i = get_global_id(0);
    if (i < total) {
        float g = h1[i];
        float r = fmax(g, 0.0f);
        out[i] = (r * r) * h3[i];
    }
}

__kernel void swiglu_fwd_f4(__global const float4* h1, __global const float4* h3, __global float4* out, int n4) {
    int i = get_global_id(0);
    if (i < n4) {
        float4 g = h1[i];
        float4 r = fmax(g, (float4)(0.0f));
        out[i] = (r * r) * h3[i];
    }
}

__kernel void swiglu_bwd(__global const float* h1, __global const float* h3, __global const float* d_out,
                         __global float* d_h1, __global float* d_h3, int total) {
    int i = get_global_id(0);
    if (i < total) {
        float g = h1[i];
        float r = fmax(g, 0.0f);
        float dout = d_out[i];
        d_h1[i] = dout * h3[i] * (2.0f * r);
        d_h3[i] = dout * (r * r);
    }
}

__kernel void swiglu_bwd_f4(__global const float4* h1, __global const float4* h3, __global const float4* d_out,
                            __global float4* d_h1, __global float4* d_h3, int n4) {
    int i = get_global_id(0);
    if (i < n4) {
        float4 g = h1[i];
        float4 r = fmax(g, (float4)(0.0f));
        float4 dout = d_out[i];
        d_h1[i] = dout * h3[i] * (2.0f * r);
        d_h3[i] = dout * (r * r);
    }
}

__kernel void vec_add(__global float* a, __global const float* b, int n) {
    int i = get_global_id(0);
    if (i < n) a[i] += b[i];
}

__kernel void cross_entropy_fwd_bwd(__global float* logits, __global const int* targets,
                                    __global float* losses, int N_tok, int V, float inv_N, float softcap) {
    /* 1 workgroup (256 threads) per token */
    int t = get_group_id(0);
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float smem[16];
    if (t >= N_tok) return;

    __global float* row = logits + (size_t)t * V;
    int tgt = targets[t];
    if (tgt < 0 || tgt >= V) {
        if (lid == 0) losses[t] = 0.0f;
        for (int i = lid; i < V; i += lsz) row[i] = 0.0f;
        return;
    }

    if (softcap > 0.0f) {
        float inv_cap = 1.0f / softcap;
        float mx = -1e30f;
        for (int i = lid; i < V; i += lsz) {
            float sc = softcap * tanh(row[i] * inv_cap);
            mx = fmax(mx, sc);
        }
        mx = warp_reduce_max(mx);
        if (lane == 0) smem[wid] = mx;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (wid == 0) {
            float v = (lane < (lsz >> 5)) ? smem[lane] : -1e30f;
            v = warp_reduce_max(v);
            if (lane == 0) smem[0] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        mx = smem[0];

        float se = 0.0f;
        for (int i = lid; i < V; i += lsz) {
            float sc = softcap * tanh(row[i] * inv_cap);
            se += exp(sc - mx);
        }
        se = warp_reduce_sum(se);
        if (lane == 0) smem[wid] = se;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (wid == 0) {
            float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) smem[0] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_se = 1.0f / smem[0];
        if (lid == 0) {
            float sc_tgt = softcap * tanh(row[tgt] * inv_cap);
            losses[t] = (mx - sc_tgt) + log(fmax(smem[0], 1e-12f));
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        for (int i = lid; i < V; i += lsz) {
            float th = tanh(row[i] * inv_cap);
            float p = exp(softcap * th - mx) * inv_se;
            if (i == tgt) p -= 1.0f;
            row[i] = p * inv_N * (1.0f - th * th);
        }
        return;
    }

    float mx = -1e30f;
    for (int i = lid; i < V; i += lsz) mx = fmax(mx, row[i]);
    mx = warp_reduce_max(mx);
    if (lane == 0) smem[wid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : -1e30f;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    mx = smem[0];

    float se = 0.0f;
    for (int i = lid; i < V; i += lsz) {
        float e = exp(row[i] - mx);
        row[i] = e;
        se += e;
    }
    se = warp_reduce_sum(se);
    if (lane == 0) smem[wid] = se;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    se = smem[0];
    float inv_se = 1.0f / se;

    if (lid == 0) {
        float ptgt = fmax(row[tgt] * inv_se, 1e-12f);
        losses[t] = -log(ptgt);
    }
    for (int i = lid; i < V; i += lsz) {
        float p = row[i] * inv_se;
        if (i == tgt) p -= 1.0f;
        row[i] = p * inv_N;
    }
}

__kernel void grad_sq_norm(__global const float* g, __global float* partial, int out_idx, int n) {
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int gid = get_group_id(0);
    int ngrps = get_num_groups(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float smem[16];

    float acc = 0.0f;
    if ((n & 3) == 0) {
        int n4 = n >> 2;
        const __global float4* g4 = (const __global float4*)g;
        for (int i = gid * lsz + lid; i < n4; i += ngrps * lsz) {
            float4 v = g4[i];
            acc = ptx_fma(v.x, v.x, acc);
            acc = ptx_fma(v.y, v.y, acc);
            acc = ptx_fma(v.z, v.z, acc);
            acc = ptx_fma(v.w, v.w, acc);
        }
    } else {
        for (int i = gid * lsz + lid; i < n; i += ngrps * lsz) {
            float v = g[i];
            acc = ptx_fma(v, v, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) smem[wid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) partial[out_idx + gid] = v;
    }
}

__kernel void compute_grad_scale(__global const float* partial, int count, float grad_clip, __global float* out_scale_norm) {
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float smem[16];

    float acc = 0.0f;
    for (int i = lid; i < count; i += lsz) acc += partial[i];
    acc = warp_reduce_sum(acc);
    if (lane == 0) smem[wid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            float gnorm = sqrt(v);
            float gscale = (gnorm > grad_clip && gnorm > 0.0f) ? (grad_clip / gnorm) : 1.0f;
            out_scale_norm[0] = gscale;
            out_scale_norm[1] = gnorm;
        }
    }
}

__kernel void adamw_step(__global float* W, __global float* dW, __global float* M, __global float* V,
                       int n, float lr, float beta1, float beta2, float eps, float wd,
                       float bc1_inv, float bc2_inv, __global const float* d_scale_norm) {
    int i = get_global_id(0);
    if (i >= n) return;
    float grad_scale = d_scale_norm[0];
    float w = W[i];
    float g = dW[i] * grad_scale;
    float m = beta1 * M[i] + (1.0f - beta1) * g;
    float v = beta2 * V[i] + (1.0f - beta2) * g * g;
    M[i] = m;
    V[i] = v;
    float mh = m * bc1_inv;
    float vh = v * bc2_inv;
    W[i] = w * (1.0f - lr * wd) - lr * mh / (sqrt(vh) + eps);
    dW[i] = 0.0f;
}

__kernel void adamw_step_f4(__global float4* W, __global float4* dW, __global float4* M, __global float4* V,
                          int n4, float lr, float beta1, float beta2, float eps, float wd,
                          float bc1_inv, float bc2_inv, __global const float* d_scale_norm) {
    int i = get_global_id(0);
    if (i >= n4) return;
    float grad_scale = d_scale_norm[0];
    float decay = 1.0f - lr * wd;
    float4 w = W[i];
    float4 g = dW[i] * grad_scale;
    float4 m = beta1 * M[i] + (1.0f - beta1) * g;
    float4 v = beta2 * V[i] + (1.0f - beta2) * (g * g);
    M[i] = m;
    V[i] = v;
    float4 mh = m * bc1_inv;
    float4 vh = v * bc2_inv;
    w.x = w.x * decay - lr * mh.x / (sqrt(vh.x) + eps);
    w.y = w.y * decay - lr * mh.y / (sqrt(vh.y) + eps);
    w.z = w.z * decay - lr * mh.z / (sqrt(vh.z) + eps);
    w.w = w.w * decay - lr * mh.w / (sqrt(vh.w) + eps);
    W[i] = w;
    dW[i] = (float4)(0.0f);
}

__kernel void zero_buf(__global float* buf, int n) {
    int i = get_global_id(0);
    if (i < n) buf[i] = 0.0f;
}

/* =========================================================================
 * Wave 10: Hybrid Muon (NS5 Orthogonalized Momentum) Optimizer Kernels
 * ========================================================================= */

__kernel void muon_nesterov_prep(__global float* dW, __global float* M, __global float* X,
                                 int n, float mu, __global const float* d_scale_norm) {
    int i = get_global_id(0);
    if (i >= n) return;
    float g = dW[i] * d_scale_norm[0];
    float m_new = mu * M[i] + g;
    M[i] = m_new;
    X[i] = g + mu * m_new;
    dW[i] = 0.0f;
}

__kernel void muon_frob_inv(__global const float* partial, int count, __global float* out_inv) {
    int lid = get_local_id(0);
    int lsz = get_local_size(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float smem[16];

    float acc = 0.0f;
    for (int i = lid; i < count; i += lsz) acc += partial[i];
    acc = warp_reduce_sum(acc);
    if (lane == 0) smem[wid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) out_inv[0] = 1.0f / (sqrt(v) + 1e-7f);
    }
}

__kernel void muon_scale_buf(__global float* X, int n, __global const float* d_inv) {
    int i = get_global_id(0);
    if (i < n) X[i] *= d_inv[0];
}

__kernel void muon_axpby(__global float* dst, __global const float* a, __global const float* b,
                         float alpha, float beta, int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = alpha * a[i] + beta * b[i];
}

__kernel void muon_apply_update(__global float* W, __global const float* X,
                                int n, float lr, float wd, float rms_scale) {
    int i = get_global_id(0);
    if (i < n) W[i] = W[i] * (1.0f - lr * wd) - (lr * rms_scale) * X[i];
}

/* =========================================================================
 * Wave 13: modded-nanogpt Kernels (Parameter-Free QK-Norm & Value-Residual)
 * ========================================================================= */

__kernel void qknorm_fwd(__global float* X, __global float* inv_rms,
                         int N_tok, int n_heads, int head_dim, float eps) {
    int wg = get_group_id(0);
    int lane = get_local_id(0);
    if (wg >= N_tok * n_heads) return;
    __global float* x = X + (size_t)wg * head_dim;
    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = x[i];
        ss = ptx_fma(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    float bcast;
    asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast) : "f"(ss));
    float inv = rsqrt(bcast / (float)head_dim + eps);
    if (lane == 0) inv_rms[wg] = inv;
    for (int i = lane; i < head_dim; i += 32) {
        x[i] *= inv;
    }
}

__kernel void qknorm_bwd(__global float* dX, __global const float* Y, __global const float* inv_rms,
                         int N_tok, int n_heads, int head_dim) {
    int wg = get_group_id(0);
    int lane = get_local_id(0);
    if (wg >= N_tok * n_heads) return;
    __global float* dx = dX + (size_t)wg * head_dim;
    const __global float* y = Y + (size_t)wg * head_dim;
    float inv = inv_rms[wg];
    float dot = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        dot = ptx_fma(dx[i], y[i], dot);
    }
    dot = warp_reduce_sum(dot);
    float bcast;
    asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast) : "f"(dot));
    float c = bcast / (float)head_dim;
    for (int i = lane; i < head_dim; i += 32) {
        dx[i] = inv * (dx[i] - y[i] * c);
    }
}

__kernel void vres_mix_fwd(__global float* v_l, __global const float* v_0, int n) {
    int i = get_global_id(0);
    if (i < n) v_l[i] = 0.5f * (v_l[i] + v_0[i]);
}

__kernel void vres_mix_bwd(__global float* dv_l, __global float* dv0_acc, int n) {
    int i = get_global_id(0);
    if (i < n) {
        float g = 0.5f * dv_l[i];
        dv_l[i] = g;
        dv0_acc[i] += g;
    }
}
