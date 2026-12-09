#ifndef SHALE_XBOX_LOG_H
#define SHALE_XBOX_LOG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XBOX_LOG_MAX_LINES 512
#define XBOX_LOG_LINE_LEN  256

void     xbox_log_init(void);
void     xbox_log_set_file(const char* path);
void     xbox_log_redirect_stdio(const char* dir_path);
void     xbox_log_shutdown(void);
void     xbox_log_printf(const char* fmt, ...);
void     xbox_log_append_text(const char* text, size_t len);
size_t   xbox_log_copy_lines(char* out_buf, size_t out_buf_size, int max_lines, int* out_total_lines);
size_t   xbox_log_copy_since(uint64_t since_seq, char* out_buf, size_t out_buf_size, uint64_t* out_next_seq);
uint64_t xbox_log_get_seq(void);

#ifdef __cplusplus
}
#endif

#endif
