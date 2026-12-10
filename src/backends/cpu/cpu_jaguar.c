#include "backends/cpu/cpu_jaguar.h"
#include "core/platform.h"

#if SIL_HAVE_JAGUAR

#if defined(_WIN32)
static volatile LONG64 g_jaguar_core_qpc[8];

void sil_jaguar_record_core_qpc(int tid, int64_t dt_qpc) {
    if (tid >= 0 && tid < 8 && dt_qpc > 0) {
        InterlockedAdd64(&g_jaguar_core_qpc[tid], dt_qpc);
    }
}

void sil_jaguar_read_core_qpc(int64_t out_qpc[8], int64_t* out_freq) {
    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);
    if (out_freq) *out_freq = (int64_t)freq.QuadPart;
    for (int i = 0; i < 8; i++) {
        out_qpc[i] = (int64_t)InterlockedCompareExchange64(&g_jaguar_core_qpc[i], 0, 0);
    }
}
#else
void sil_jaguar_record_core_qpc(int tid, int64_t dt_qpc) { (void)tid; (void)dt_qpc; }
void sil_jaguar_read_core_qpc(int64_t out_qpc[8], int64_t* out_freq) {
    if (out_freq) *out_freq = 1000000;
    for (int i = 0; i < 8; i++) out_qpc[i] = 0;
}
#endif

SilJaguarState* jaguar_state_create_opts(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type) {
    if (num_threads <= 0) num_threads = 6; /* Xbox One S Game Mode: 4 exclusive + 2 shared Jaguar cores */
    return cpu_state_create_opts(m, num_threads, fast_int8, kv_type);
}

SilJaguarState* jaguar_state_create_ex(const SilModel* m, int num_threads, int fast_int8) {
    return jaguar_state_create_opts(m, num_threads, fast_int8, SIL_KV_FP32);
}

SilJaguarState* jaguar_state_create(const SilModel* m, int num_threads) {
    return jaguar_state_create_opts(m, num_threads, 0, SIL_KV_FP32);
}

void jaguar_state_free(SilJaguarState* st) { cpu_state_free(st); }
void jaguar_state_reset_kv(SilJaguarState* st) { cpu_state_reset_kv(st); }

int32_t jaguar_forward_token(SilJaguarState* st, int32_t token, int32_t pos, float* out_logits) {
    return cpu_forward_token(st, token, pos, out_logits);
}

int jaguar_prefill_tokens(SilJaguarState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    return cpu_prefill_tokens(st, tokens, n_tokens, start_pos);
}

double jaguar_get_ffn_sparsity(const SilJaguarState* st) {
    return cpu_get_ffn_sparsity(st);
}

#endif
