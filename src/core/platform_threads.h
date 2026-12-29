#ifndef SIL_PLATFORM_THREADS_H
#define SIL_PLATFORM_THREADS_H

/* -------------------------------------------------------------------------
 * Portable CPU Pause, Atomics, Worker Threads, Core Topology & OS Tuning
 * Included by core/platform.h; do not include directly without platform.h.
 * ------------------------------------------------------------------------- */
static inline void sil_cpu_pause(void) {
#if !defined(SIL_NO_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
  #if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("pause" ::: "memory");
  #elif defined(_MSC_VER)
    YieldProcessor();
  #endif
#elif defined(__aarch64__) || defined(__arm__)
  #if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("yield" ::: "memory");
  #endif
#endif
}

static inline void sil_thread_yield(void) {
#if defined(_WIN32) && !defined(SIL_XBOX_UWP) && !defined(SIL_SINGLE_THREAD)
    SwitchToThread();
#elif !defined(_WIN32) && !defined(SIL_SINGLE_THREAD) && (defined(__linux__) || defined(__APPLE__) || defined(__unix__))
    sched_yield();
#else
    sil_cpu_pause();
#endif
}

#if defined(_WIN32) && !defined(SIL_SINGLE_THREAD)
typedef HANDLE        SilThread;
typedef DWORD         SilThreadRet;
typedef LONG volatile SilAtomic32;
#define SIL_THREAD_CALL WINAPI

static inline int32_t sil_atomic_load(SilAtomic32* p) {
    return (int32_t)InterlockedCompareExchange((LONG volatile*)p, 0, 0);
}
static inline void sil_atomic_store(SilAtomic32* p, int32_t v) {
    InterlockedExchange((LONG volatile*)p, (LONG)v);
}
static inline int32_t sil_atomic_inc(SilAtomic32* p) {
    return (int32_t)InterlockedIncrement((LONG volatile*)p);
}
static inline int32_t sil_atomic_fetch_add(SilAtomic32* p, int32_t delta) {
    return (int32_t)InterlockedExchangeAdd((LONG volatile*)p, (LONG)delta);
}
static inline void sil_mem_barrier(void) { MemoryBarrier(); }

typedef SilThreadRet (SIL_THREAD_CALL *SilThreadFn)(void* arg);

static inline SilThread sil_thread_create(SilThreadFn fn, void* arg) {
    return CreateThread(NULL, 0, fn, arg, 0, NULL);
}
static inline void sil_thread_join(SilThread t) {
    if (t) {
        WaitForSingleObject(t, INFINITE);
        CloseHandle(t);
    }
}
#if defined(SIL_XBOX_UWP)
#ifdef __cplusplus
extern "C" {
#endif
void sil_xbox_pin_compute_thread(void* hthread, int worker_idx);
void sil_xbox_pin_server_thread(void);
#ifdef __cplusplus
}
#endif
#endif

static inline void sil_thread_pin_and_boost(SilThread t, int core_id) {
    if (t) {
#if !defined(SIL_XBOX_UWP)
        if (core_id >= 0 && core_id < 64) {
            SetThreadAffinityMask(t, (DWORD_PTR)1ULL << core_id);
        }
        SetThreadPriority(t, THREAD_PRIORITY_HIGHEST);
#else
        /* Reserve Core 0 exclusively for the UI presenter; compute workers share Cores 1..N-1 */
        sil_xbox_pin_compute_thread((void*)t, core_id);
#endif
    }
}
static inline void sil_thread_pin_current(int core_id) {
#if !defined(SIL_XBOX_UWP)
    if (core_id >= 0 && core_id < 64) {
        SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1ULL << core_id);
    }
#else
    (void)core_id;
#endif
}
static inline void sil_os_tune_process(int num_threads) {
#if defined(SIL_XBOX_UWP)
    (void)num_threads;
#else
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    {
        HMODULE winmm = LoadLibraryA("winmm.dll");
        if (winmm) {
            typedef unsigned int (WINAPI *pfn_timeBeginPeriod)(unsigned int);
            pfn_timeBeginPeriod fn = (pfn_timeBeginPeriod)(void*)GetProcAddress(winmm, "timeBeginPeriod");
            if (fn) fn(1);
        }
    }
    if (num_threads == 2 || num_threads == 1) {
        SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1ULL << 0);
    }
#endif
}

#elif !defined(_WIN32) && !defined(SIL_SINGLE_THREAD)
typedef pthread_t         SilThread;
typedef void*             SilThreadRet;
typedef volatile int32_t  SilAtomic32;
#define SIL_THREAD_CALL

static inline int32_t sil_atomic_load(SilAtomic32* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
static inline void    sil_atomic_store(SilAtomic32* p, int32_t v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
static inline int32_t sil_atomic_inc(SilAtomic32* p) { return __atomic_add_fetch(p, 1, __ATOMIC_SEQ_CST); }
static inline int32_t sil_atomic_fetch_add(SilAtomic32* p, int32_t delta) { return __atomic_fetch_add(p, delta, __ATOMIC_SEQ_CST); }
static inline void    sil_mem_barrier(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }

typedef SilThreadRet (*SilThreadFn)(void* arg);

static inline SilThread sil_thread_create(SilThreadFn fn, void* arg) {
    SilThread t;
    memset(&t, 0, sizeof(t));
    pthread_create(&t, NULL, fn, arg);
    return t;
}
static inline void sil_thread_join(SilThread t) { pthread_join(t, NULL); }
static inline void sil_thread_pin_and_boost(SilThread t, int core_id) {
#if defined(__linux__) && defined(_GNU_SOURCE)
    if (core_id >= 0 && core_id < CPU_SETSIZE) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(core_id, &cs);
        pthread_setaffinity_np(t, sizeof(cs), &cs);
    }
#else
    (void)t; (void)core_id;
#endif
}
static inline void sil_thread_pin_current(int core_id) {
#if defined(__linux__) && defined(_GNU_SOURCE)
    if (core_id >= 0 && core_id < CPU_SETSIZE) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(core_id, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
#else
    (void)core_id;
#endif
}
static inline void sil_os_tune_process(int num_threads) { (void)num_threads; }

#else
typedef int              SilThread;
typedef int              SilThreadRet;
typedef volatile int32_t SilAtomic32;
#define SIL_THREAD_CALL

static inline int32_t sil_atomic_load(SilAtomic32* p) { return *p; }
static inline void    sil_atomic_store(SilAtomic32* p, int32_t v) { *p = v; }
static inline int32_t sil_atomic_inc(SilAtomic32* p) { return ++(*p); }
static inline int32_t sil_atomic_fetch_add(SilAtomic32* p, int32_t delta) { int32_t old = *p; *p += delta; return old; }
static inline void    sil_mem_barrier(void) {}
typedef SilThreadRet (*SilThreadFn)(void* arg);
static inline SilThread sil_thread_create(SilThreadFn fn, void* arg) { (void)fn; (void)arg; return 0; }
static inline void sil_thread_join(SilThread t) { (void)t; }
static inline void sil_thread_pin_and_boost(SilThread t, int core_id) { (void)t; (void)core_id; }
static inline void sil_thread_pin_current(int core_id) { (void)core_id; }
static inline void sil_os_tune_process(int num_threads) { (void)num_threads; }
#endif

/* Heterogeneous P/E-core & SMT-aware logical CPU pinning order builder.
 * Emits: (1) primary logical CPU per P-core, (2) primary logical CPU per E-core,
 *        (3) P-core SMT siblings, (4) any remaining SMT siblings.
 * Sets *out_pcores to the number of fast physical P-cores discovered. */
static inline int sil_cpu_build_pin_order(int* out_cpus, int max_cpus, int* out_pcores) {
    int n = 0;
    int pcores = 0;
    if (!out_cpus || max_cpus <= 0) {
        if (out_pcores) *out_pcores = 0;
        return 0;
    }
#if defined(_WIN32) && !defined(SIL_XBOX_UWP)
    {
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
        if (len > 0) {
            uint8_t* buf = (uint8_t*)malloc(len);
            if (buf && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
                int core_eff[64];
                int core_prim[64];
                int core_sibs[64][8];
                int core_nsib[64];
                int ncores = 0;
                int max_eff = -1;
                DWORD off = 0;
                while (off < len && ncores < 64) {
                    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info =
                        (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
                    if (info->Size == 0) break;
                    if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
                        uint64_t mask = (uint64_t)info->Processor.GroupMask[0].Mask;
                        int eff = (int)info->Processor.EfficiencyClass;
                        int prim = -1, ns = 0;
                        for (int b = 0; b < 64; b++) {
                            if ((mask >> b) & 1ULL) {
                                if (prim < 0) prim = b;
                                else if (ns < 8) core_sibs[ncores][ns++] = b;
                            }
                        }
                        if (prim >= 0) {
                            core_eff[ncores] = eff;
                            core_prim[ncores] = prim;
                            core_nsib[ncores] = ns;
                            if (eff > max_eff) max_eff = eff;
                            ncores++;
                        }
                    }
                    off += info->Size;
                }
                for (int i = 0; i < ncores && n < max_cpus; i++) {
                    if (core_eff[i] == max_eff) { out_cpus[n++] = core_prim[i]; pcores++; }
                }
                for (int i = 0; i < ncores && n < max_cpus; i++) {
                    if (core_eff[i] == max_eff) {
                        for (int s = 0; s < core_nsib[i] && n < max_cpus; s++) out_cpus[n++] = core_sibs[i][s];
                    }
                }
                for (int i = 0; i < ncores && n < max_cpus; i++) {
                    if (core_eff[i] < max_eff) { out_cpus[n++] = core_prim[i]; }
                }
                for (int i = 0; i < ncores && n < max_cpus; i++) {
                    if (core_eff[i] < max_eff) {
                        for (int s = 0; s < core_nsib[i] && n < max_cpus; s++) out_cpus[n++] = core_sibs[i][s];
                    }
                }
            }
            free(buf);
        }
    }
#elif defined(__linux__)
    {
        int seen[64];
        memset(seen, 0, sizeof(seen));
        int prims[64], nprim = 0;
        int sibs[64], nsib = 0;
        for (int cpu = 0; cpu < 64; cpu++) {
            char path[128];
            char line[64];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
            FILE* f = fopen(path, "r");
            if (!f) continue;
            if (fgets(line, sizeof(line), f)) {
                int first = -1;
                if (sscanf(line, "%d", &first) == 1 && first >= 0 && first < 64) {
                    if (!seen[cpu]) {
                        seen[cpu] = 1;
                        if (cpu == first) {
                            if (nprim < 64) prims[nprim++] = cpu;
                        } else {
                            if (nsib < 64) sibs[nsib++] = cpu;
                        }
                    }
                }
            }
            fclose(f);
        }
        for (int i = 0; i < nprim && n < max_cpus; i++) out_cpus[n++] = prims[i];
        for (int i = 0; i < nsib && n < max_cpus; i++) out_cpus[n++] = sibs[i];
        pcores = (nprim > 0) ? ((nprim > 8) ? 8 : nprim) : 0;
        {
            FILE* fc = fopen("/sys/devices/cpu_core/cpus", "r");
            if (fc) {
                char buf[64];
                if (fgets(buf, sizeof(buf), fc)) {
                    int a = 0, b = 0;
                    if (sscanf(buf, "%d-%d", &a, &b) == 2 && b >= a) pcores = (b - a + 1);
                }
                fclose(fc);
            }
        }
    }
#endif
    if (n == 0) {
        for (int i = 0; i < max_cpus; i++) out_cpus[i] = i;
        n = max_cpus;
        pcores = (max_cpus < 4) ? max_cpus : 4;
    }
    if (out_pcores) *out_pcores = pcores;
    return n;
}

#endif /* SIL_PLATFORM_THREADS_H */
