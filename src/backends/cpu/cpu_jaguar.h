#ifndef CPU_JAGUAR_H
#define CPU_JAGUAR_H

#include "backends/cpu/cpu_avx1.h"
#include "core/platform.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef SilCpuState SilJaguarState;

/* Dedicated Xbox One S AMD Jaguar (btver2: 2x4-core clusters, 2MB L2/cluster, AVX1+F16C+SSSE3+BMI1)
 * thin wrapper reusing cpu_avx1 kernels without duplicating SIMD math. */
SilJaguarState* jaguar_state_create(const SilModel* m, int num_threads);
SilJaguarState* jaguar_state_create_ex(const SilModel* m, int num_threads, int fast_int8);
SilJaguarState* jaguar_state_create_opts(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type);
void            jaguar_state_free(SilJaguarState* st);
void            jaguar_state_reset_kv(SilJaguarState* st);

int32_t         jaguar_forward_token(SilJaguarState* st, int32_t token, int32_t pos, float* out_logits);
int             jaguar_prefill_tokens(SilJaguarState* st, const int32_t* tokens, int n_tokens, int32_t start_pos);
double          jaguar_get_ffn_sparsity(const SilJaguarState* st);

/* Per-core QueryPerformanceCounter busy ticks for Windows 11 Task Manager utilization graph */
void            sil_jaguar_record_core_qpc(int tid, int64_t dt_qpc);
void            sil_jaguar_read_core_qpc(int64_t out_qpc[8], int64_t* out_freq);

#ifdef __cplusplus
}
#endif

/* Zero-overhead Jaguar-specific hooks inside shared AVX1/SSSE3 hot loops */
#if SIL_HAVE_JAGUAR
  #define SIL_JAGUAR_PREFETCH_4(wp0, wp1, wp2, wp3, q) do { \
      if ((q) + 4 < 20) { \
          _mm_prefetch((const char*)((wp0) + ((q) + 4) * 16), _MM_HINT_T0); \
          _mm_prefetch((const char*)((wp1) + ((q) + 4) * 16), _MM_HINT_T0); \
          _mm_prefetch((const char*)((wp2) + ((q) + 4) * 16), _MM_HINT_T0); \
          _mm_prefetch((const char*)((wp3) + ((q) + 4) * 16), _MM_HINT_T0); \
      } \
  } while (0)
  #define SIL_JAGUAR_PREFETCH_2(wp0, wp1, q) do { \
      if ((q) + 4 < 20) { \
          _mm_prefetch((const char*)((wp0) + ((q) + 4) * 16), _MM_HINT_T0); \
          _mm_prefetch((const char*)((wp1) + ((q) + 4) * 16), _MM_HINT_T0); \
      } \
  } while (0)
  #if defined(_WIN32)
    #define SIL_JAGUAR_TIME_BEGIN() LARGE_INTEGER _jq0, _jq1; QueryPerformanceCounter(&_jq0)
    #define SIL_JAGUAR_TIME_END(tid) do { \
        QueryPerformanceCounter(&_jq1); \
        sil_jaguar_record_core_qpc((tid), (int64_t)(_jq1.QuadPart - _jq0.QuadPart)); \
    } while (0)
  #else
    #define SIL_JAGUAR_TIME_BEGIN() ((void)0)
    #define SIL_JAGUAR_TIME_END(tid) ((void)(tid))
  #endif
#else
  #define SIL_JAGUAR_PREFETCH_4(wp0, wp1, wp2, wp3, q) ((void)0)
  #define SIL_JAGUAR_PREFETCH_2(wp0, wp1, q) ((void)0)
  #define SIL_JAGUAR_TIME_BEGIN() ((void)0)
  #define SIL_JAGUAR_TIME_END(tid) ((void)(tid))
#endif

#endif
