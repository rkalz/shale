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
            float b0 = Bs[k][tx * 4 + 0], b1 = Bs[k][tx * 4 + 1], b2 = Bs[k][tx * 4 + 2], b3 = Bs[k][tx * 4 + 3];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float a = As[k][ty * 8 + i];
                acc[i][0] = ptx_fma(a, b0, acc[i][0]);
                acc[i][1] = ptx_fma(a, b1, acc[i][1]);
                acc[i][2] = ptx_fma(a, b2, acc[i][2]);
                acc[i][3] = ptx_fma(a, b3, acc[i][3]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < 8; i++) {
        int r = by + ty * 8 + i;
        if (r >= M) continue;
        for (int j = 0; j < 4; j++) {
            int c = bx + tx * 4 + j;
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
            float b0 = Bs[k][tx * 4 + 0], b1 = Bs[k][tx * 4 + 1], b2 = Bs[k][tx * 4 + 2], b3 = Bs[k][tx * 4 + 3];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float a = As[k][ty * 8 + i];
                acc[i][0] = ptx_fma(a, b0, acc[i][0]);
                acc[i][1] = ptx_fma(a, b1, acc[i][1]);
                acc[i][2] = ptx_fma(a, b2, acc[i][2]);
                acc[i][3] = ptx_fma(a, b3, acc[i][3]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < 8; i++) {
        int r = by + ty * 8 + i;
        if (r >= M) continue;
        for (int j = 0; j < 4; j++) {
            int c = bx + tx * 4 + j;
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
            float b0 = Bs[k][tx * 4 + 0], b1 = Bs[k][tx * 4 + 1], b2 = Bs[k][tx * 4 + 2], b3 = Bs[k][tx * 4 + 3];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float a = As[k][ty * 8 + i];
                acc[i][0] = ptx_fma(a, b0, acc[i][0]);
                acc[i][1] = ptx_fma(a, b1, acc[i][1]);
                acc[i][2] = ptx_fma(a, b2, acc[i][2]);
                acc[i][3] = ptx_fma(a, b3, acc[i][3]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < 8; i++) {
        int r = by + ty * 8 + i;
        if (r >= M) continue;
        for (int j = 0; j < 4; j++) {
            int c = bx + tx * 4 + j;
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
    int i = get_global_id(0);
    if (i >= d) return;
    float acc = 0.0f;
    for (int t = 0; t < N_tok; t++) {
        acc = ptx_fma(X[(size_t)t * d + i] * inv_rms[t], dY[(size_t)t * d + i], acc);
    }
    dW[i] += acc;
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

/* 4-Warp SLM Causal GQA Attention Forward (lws=128 = 100% SMX occupancy) */
__kernel void attn_fwd(__global const float* Q, __global const float* K, __global const float* V,
                       __global float* O, __global float* P_probs,
                       int B, int S, int n_heads, int n_kv_heads, int head_dim) {
    __local float s_p[4][256];
    int lid = get_local_id(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    int wg = get_group_id(0) * 4 + wid;
    if (wg >= B * n_heads * S) return;

    int q_pos = wg % S;
    int tmp = wg / S;
    int h = tmp % n_heads;
    int b = tmp / n_heads;

    int kv_mul = n_heads / n_kv_heads;
    int kvh = h / kv_mul;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    float inv_sqrt = rsqrt((float)head_dim);

    const __global float* qh = Q + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
    __global float* ph = P_probs + ((size_t)(b * n_heads + h) * S + q_pos) * S;

    float q0 = (lane < head_dim) ? ldg_f1(qh + lane) : 0.0f;
    float q1 = (lane + 32 < head_dim) ? ldg_f1(qh + lane + 32) : 0.0f;

    float max_s = -1e30f;
    if (S <= 256) {
        for (int t = 0; t <= q_pos; t++) {
            const __global float* kh = K + (size_t)(b * S + t) * kv_dim + kvh * head_dim;
            float dot = 0.0f;
            if (lane < head_dim)      dot = ptx_fma(q0, ldg_f1(kh + lane), dot);
            if (lane + 32 < head_dim) dot = ptx_fma(q1, ldg_f1(kh + lane + 32), dot);
            dot = warp_reduce_sum(dot) * inv_sqrt;
            float bcast;
            asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast) : "f"(dot));
            dot = bcast;
            if (lane == 0) s_p[wid][t] = dot;
            if (dot > max_s) max_s = dot;
        }
        mem_fence(CLK_LOCAL_MEM_FENCE);

        float sum_e = 0.0f;
        for (int t = lane; t <= q_pos; t += 32) {
            float e = exp(s_p[wid][t] - max_s);
            s_p[wid][t] = e;
            sum_e += e;
        }
        sum_e = warp_reduce_sum(sum_e);
        float bcast_se;
        asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast_se) : "f"(sum_e));
        float inv_se = 1.0f / bcast_se;
        for (int t = lane; t <= q_pos; t += 32) {
            float p = s_p[wid][t] * inv_se;
            s_p[wid][t] = p;
            ph[t] = p;
        }
        mem_fence(CLK_LOCAL_MEM_FENCE);

        float o0 = 0.0f, o1 = 0.0f;
        for (int t = 0; t <= q_pos; t++) {
            float p = s_p[wid][t];
            const __global float* vh = V + (size_t)(b * S + t) * kv_dim + kvh * head_dim;
            if (lane < head_dim)      o0 = ptx_fma(p, ldg_f1(vh + lane), o0);
            if (lane + 32 < head_dim) o1 = ptx_fma(p, ldg_f1(vh + lane + 32), o1);
        }
        __global float* oh = O + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
        if (lane < head_dim)      oh[lane]      = o0;
        if (lane + 32 < head_dim) oh[lane + 32] = o1;
    } else {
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

/* 4-Warp SLM Attention Backward dQ (lws=128) */
__kernel void attn_bwd_dq(__global const float* dO, __global const float* K, __global const float* V,
                          __global const float* P_probs, __global float* dS_buf, __global float* dQ,
                          int B, int S, int n_heads, int n_kv_heads, int head_dim) {
    __local float s_dp[4][256];
    int lid = get_local_id(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    int wg = get_group_id(0) * 4 + wid;
    if (wg >= B * n_heads * S) return;

    int q_pos = wg % S;
    int tmp = wg / S;
    int h = tmp % n_heads;
    int b = tmp / n_heads;

    int kv_mul = n_heads / n_kv_heads;
    int kvh = h / kv_mul;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    float inv_sqrt = rsqrt((float)head_dim);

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
            s_dp[wid][t] = bcast_dp;
            D = ptx_fma(p, bcast_dp, D);
        }
    }
    float bcast_D;
    asm volatile("shfl.idx.b32 %0, %1, 0, 31;" : "=f"(bcast_D) : "f"(D));
    D = bcast_D;
    mem_fence(CLK_LOCAL_MEM_FENCE);

    float dq0 = 0.0f, dq1 = 0.0f;
    for (int t = 0; t <= q_pos; t++) {
        float ds = ldg_f1(ph + t) * (s_dp[wid][t] - D) * inv_sqrt;
        if (lane == 0) dsh[t] = ds;
        const __global float* kh = K + (size_t)(b * S + t) * kv_dim + kvh * head_dim;
        if (lane < head_dim)      dq0 = ptx_fma(ds, ldg_f1(kh + lane), dq0);
        if (lane + 32 < head_dim) dq1 = ptx_fma(ds, ldg_f1(kh + lane + 32), dq1);
    }
    __global float* dqh = dQ + (size_t)(b * S + q_pos) * q_dim + h * head_dim;
    if (lane < head_dim)      dqh[lane]      = dq0;
    if (lane + 32 < head_dim) dqh[lane + 32] = dq1;
}

/* 4-Warp Attention Backward dK/dV (lws=128) */
__kernel void attn_bwd_dkv(__global const float* dO, __global const float* Q,
                           __global const float* P_probs, __global const float* dS_buf,
                           __global float* dK, __global float* dV,
                           int B, int S, int n_heads, int n_kv_heads, int head_dim) {
    int lid = get_local_id(0);
    int wid = lid >> 5;
    int lane = lid & 31;
    int wg = get_group_id(0) * 4 + wid;
    if (wg >= B * n_kv_heads * S) return;

    int t = wg % S;
    int tmp = wg / S;
    int kvh = tmp % n_kv_heads;
    int b = tmp / n_kv_heads;

    int kv_mul = n_heads / n_kv_heads;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;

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

__kernel void swiglu_fwd(__global const float* h1, __global const float* h3, __global float* out, int total) {
    int i = get_global_id(0);
    if (i < total) {
        float g = h1[i];
        float r = fmax(g, 0.0f);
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

__kernel void vec_add(__global float* a, __global const float* b, int n) {
    int i = get_global_id(0);
    if (i < n) a[i] += b[i];
}

__kernel void cross_entropy_fwd_bwd(__global float* logits, __global const int* targets,
                                    __global float* losses, int N_tok, int V, float inv_N) {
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
    int wid = lid >> 5;
    int lane = lid & 31;
    __local float smem[16];

    float acc = 0.0f;
    for (int i = lid; i < n; i += lsz) {
        float v = g[i];
        acc = ptx_fma(v, v, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) smem[wid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wid == 0) {
        float v = (lane < (lsz >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) partial[out_idx] = v;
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

__kernel void zero_buf(__global float* buf, int n) {
    int i = get_global_id(0);
    if (i < n) buf[i] = 0.0f;
}
