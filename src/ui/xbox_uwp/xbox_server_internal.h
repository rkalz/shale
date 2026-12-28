#ifndef SHALE_XBOX_SERVER_INTERNAL_H
#define SHALE_XBOX_SERVER_INTERNAL_H

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

extern const char* const g_xbox_index_parts[];
extern const size_t      g_xbox_index_parts_count;

void xbox_srv_lock_replace(void);
void xbox_srv_unlock_replace(void);
void sil_xbox_pin_server_thread(void);

void xbox_srv_detect_lan_ip(char* out, size_t out_sz);
void xbox_srv_send_all(SOCKET s, const char* data, size_t len);
const char* xbox_srv_http_status_text(int code);
void xbox_srv_send_http_ex(SOCKET s, int code, const char* ctype,
                           const char* extra_hdr, const char* body, size_t body_len);
void xbox_srv_send_http(SOCKET s, int code, const char* ctype,
                        const char* body, size_t body_len);
void xbox_srv_send_http_parts(SOCKET s, int code, const char* ctype,
                              const char* const* parts, size_t count);

void xbox_srv_json_escape(const char* src, char* dst, size_t dst_sz);
void xbox_srv_url_decode(const char* src, char* dst, size_t dst_sz);
int  xbox_srv_query_param(const char* query, const char* key, char* out, size_t out_sz);
void xbox_srv_sanitize_basename(const char* in, char* out, size_t out_sz);
void xbox_srv_json_str_field(const char* json, const char* key, char* out, size_t out_sz);
int  xbox_srv_json_int_field(const char* json, const char* key, int def_val);
size_t xbox_srv_append_json_float_arr(char* dst, size_t pos, size_t cap, const char* key,
                                      const float* arr, int n, int start, int mod, const char* fmt);

/* Transfer endpoints (xbox_server_xfer.c) */
void xbox_srv_handle_upload(SOCKET cs, const char* query, const char* hdr,
                            int hdr_end, int total, long long content_len);
void xbox_srv_handle_lan_catalog(SOCKET cs, const char* query);
void xbox_srv_handle_download(SOCKET cs, const char* query);
void xbox_srv_handle_cso(SOCKET cs, const char* query);
void xbox_srv_handle_fetch(SOCKET cs, const char* body);

/* Telemetry and job endpoints (xbox_server_api.c) */
void xbox_srv_handle_perf(SOCKET cs);
void xbox_srv_handle_status(SOCKET cs);
void xbox_srv_handle_logs(SOCKET cs, const char* query);
void xbox_srv_handle_models(SOCKET cs);
void xbox_srv_handle_run(SOCKET cs, const char* query, const char* body);
void xbox_srv_handle_view(SOCKET cs, const char* query, const char* body);

#ifdef __cplusplus
}
#endif

#endif /* SHALE_XBOX_SERVER_INTERNAL_H */
