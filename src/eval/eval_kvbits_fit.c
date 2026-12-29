#include "eval/eval_kvbits_internal.h"

/* Modified Gram-Schmidt orthonormalization of M columns of length rows (row-major [rows x cols]). */
static void kvb_mgs_orthonormalize(float* Q, int rows, int cols, uint32_t* rng) {
    for (int c = 0; c < cols; c++) {
        for (int p = 0; p < c; p++) {
            double dot = 0.0;
            for (int r = 0; r < rows; r++) {
                dot += (double)Q[(size_t)r * (size_t)cols + (size_t)p] *
                       (double)Q[(size_t)r * (size_t)cols + (size_t)c];
            }
            for (int r = 0; r < rows; r++) {
                Q[(size_t)r * (size_t)cols + (size_t)c] -=
                    (float)(dot * (double)Q[(size_t)r * (size_t)cols + (size_t)p]);
            }
        }
        double n2 = 0.0;
        for (int r = 0; r < rows; r++) {
            double v = (double)Q[(size_t)r * (size_t)cols + (size_t)c];
            n2 += v * v;
        }
        if (n2 < 1e-18) {
            for (int r = 0; r < rows; r++) {
                Q[(size_t)r * (size_t)cols + (size_t)c] = sil_kvbits_rng_gauss(rng);
            }
            for (int p = 0; p < c; p++) {
                double dot = 0.0;
                for (int r = 0; r < rows; r++) {
                    dot += (double)Q[(size_t)r * (size_t)cols + (size_t)p] *
                           (double)Q[(size_t)r * (size_t)cols + (size_t)c];
                }
                for (int r = 0; r < rows; r++) {
                    Q[(size_t)r * (size_t)cols + (size_t)c] -=
                        (float)(dot * (double)Q[(size_t)r * (size_t)cols + (size_t)p]);
                }
            }
            n2 = 0.0;
            for (int r = 0; r < rows; r++) {
                double v = (double)Q[(size_t)r * (size_t)cols + (size_t)c];
                n2 += v * v;
            }
        }
        float inv = (n2 > 1e-24) ? (float)(1.0 / sqrt(n2)) : 0.0f;
        for (int r = 0; r < rows; r++) Q[(size_t)r * (size_t)cols + (size_t)c] *= inv;
    }
}

/* Randomized subspace iteration for top-rank right singular vectors U [D x rank] of X [N x D]. */
int kvb_fit_sector_basis(const float* X, int N, int D, int rank, uint32_t seed, float* U_out) {
    if (rank > D) rank = D;
    float* B = (float*)calloc((size_t)N * (size_t)rank, sizeof(float));
    if (!B) return -1;
    uint32_t rng = seed;
    for (size_t i = 0; i < (size_t)D * (size_t)rank; i++) {
        U_out[i] = sil_kvbits_rng_gauss(&rng);
    }
    kvb_mgs_orthonormalize(U_out, D, rank, &rng);

    for (int it = 0; it < 2; it++) {
        /* B = X * U  ([N x D] * [D x rank]) */
        memset(B, 0, (size_t)N * (size_t)rank * sizeof(float));
        for (int n = 0; n < N; n++) {
            const float* xn = X + (size_t)n * (size_t)D;
            float* bn = B + (size_t)n * (size_t)rank;
            for (int r = 0; r < rank; r++) {
                double acc = 0.0;
                for (int d = 0; d < D; d++) {
                    acc += (double)xn[d] * (double)U_out[(size_t)d * (size_t)rank + (size_t)r];
                }
                bn[r] = (float)acc;
            }
        }
        kvb_mgs_orthonormalize(B, N, rank, &rng);
        /* U = X^T * B  ([D x N] * [N x rank]) */
        memset(U_out, 0, (size_t)D * (size_t)rank * sizeof(float));
        for (int n = 0; n < N; n++) {
            const float* xn = X + (size_t)n * (size_t)D;
            const float* bn = B + (size_t)n * (size_t)rank;
            for (int d = 0; d < D; d++) {
                float xv = xn[d];
                float* ud = U_out + (size_t)d * (size_t)rank;
                for (int r = 0; r < rank; r++) ud[r] += xv * bn[r];
            }
        }
        kvb_mgs_orthonormalize(U_out, D, rank, &rng);
    }
    free(B);
    return 0;
}

/* Cholesky factor G = L * L^T in-place into lower triangle of L [n x n] (double). */
void kvb_cholesky(const double* G, int n, double* L) {
    memset(L, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int r = 0; r < n; r++) {
        for (int c = 0; c <= r; c++) {
            double sum = G[(size_t)r * (size_t)n + (size_t)c];
            for (int k = 0; k < c; k++) {
                sum -= L[(size_t)r * (size_t)n + (size_t)k] * L[(size_t)c * (size_t)n + (size_t)k];
            }
            if (r == c) {
                if (sum < 1e-10) sum = 1e-10;
                L[(size_t)r * (size_t)n + (size_t)c] = sqrt(sum);
            } else {
                L[(size_t)r * (size_t)n + (size_t)c] = sum / L[(size_t)c * (size_t)n + (size_t)c];
            }
        }
    }
}

void kvb_chol_solve(const double* L, int n, const double* rhs, double* sol, double* tmp) {
    for (int i = 0; i < n; i++) {
        double s = rhs[i];
        for (int k = 0; k < i; k++) s -= L[(size_t)i * (size_t)n + (size_t)k] * tmp[k];
        tmp[i] = s / L[(size_t)i * (size_t)n + (size_t)i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = tmp[i];
        for (int k = i + 1; k < n; k++) s -= L[(size_t)k * (size_t)n + (size_t)i] * sol[k];
        sol[i] = s / L[(size_t)i * (size_t)n + (size_t)i];
    }
}

void kvb_build_sector_rows(const KvBitsCapture* cap, int l0, int l1,
                                  int t_start, int n_tok, float* X_out) {
    int kv_dim = cap->n_kv_heads * cap->hd;
    int D = (l1 - l0) * 2 * kv_dim;
    for (int t = 0; t < n_tok; t++) {
        float* row = X_out + (size_t)t * (size_t)D;
        int off = 0;
        for (int l = l0; l < l1; l++) {
            size_t src = ((size_t)l * (size_t)cap->t_total + (size_t)(t_start + t)) * (size_t)kv_dim;
            memcpy(row + off, cap->k_all + src, (size_t)kv_dim * sizeof(float));
            off += kv_dim;
            memcpy(row + off, cap->v_all + src, (size_t)kv_dim * sizeof(float));
            off += kv_dim;
        }
    }
}

void kvb_apply_rope_pos(float* vec, int n_heads, int hd, int pos, float theta, int inverse) {
    int half = hd / 2;
    float sgn = inverse ? -1.0f : 1.0f;
    for (int i = 0; i < half; i++) {
        float freq = 1.0f / powf(theta, (float)(2 * i) / (float)hd);
        float ang = (float)pos * freq;
        float c = cosf(ang);
        float s = sgn * sinf(ang);
        for (int h = 0; h < n_heads; h++) {
            float* vh = vec + (size_t)h * (size_t)hd;
            float v0 = vh[i];
            float v1 = vh[i + half];
            vh[i]        = v0 * c - v1 * s;
            vh[i + half] = v0 * s + v1 * c;
        }
    }
}

double kvb_cos(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return dot / (sqrt(na * nb) + 1e-12);
}

char* kvb_read_prefix(const char* path, size_t max_bytes, size_t* out_len) {
    *out_len = 0;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    char* buf = (char*)malloc(max_bytes + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t nr = fread(buf, 1, max_bytes, f);
    fclose(f);
    buf[nr] = '\0';
    *out_len = nr;
    return buf;
}
