#ifndef SIL_BENCH_H
#define SIL_BENCH_H

#ifdef __cplusplus
extern "C" {
#endif

/* Hardware verification, benchmark suites, and self-contained runtime self-tests. */
int cmd_verify(const char* model_path, const char* draft_path);
int cmd_bench(const char* model_path, const char* draft_path);
int cmd_bench_power(const char* model_path, double dur_sec);
int cmd_bench_shapes(void);
int cmd_self_test(void);
int cmd_self_test_kv(void);

#ifdef __cplusplus
}
#endif

#endif
