#ifndef OCL_DYN_H
#define OCL_DYN_H

#include "core/platform.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_platform_info;
typedef cl_bitfield cl_device_info;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_bitfield cl_map_flags;
typedef cl_uint  cl_bool;
typedef cl_uint  cl_program_build_info;
typedef cl_uint  cl_program_info;
typedef cl_uint  cl_kernel_work_group_info;
typedef cl_uint  cl_profiling_info;

typedef struct _cl_platform_id*   cl_platform_id;
typedef struct _cl_device_id*     cl_device_id;
typedef struct _cl_context*       cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem*           cl_mem;
typedef struct _cl_program*       cl_program;
typedef struct _cl_kernel*        cl_kernel;
typedef struct _cl_event*         cl_event;

#define CL_SUCCESS 0
#define CL_FALSE   0
#define CL_TRUE    1

#define CL_DEVICE_TYPE_CPU (1 << 1)
#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_DEVICE_TYPE_ALL 0xFFFFFFFF

#define CL_PLATFORM_NAME   0x0902
#define CL_PLATFORM_VENDOR 0x0903

#define CL_DEVICE_TYPE                    0x1000
#define CL_DEVICE_MAX_COMPUTE_UNITS       0x1002
#define CL_DEVICE_MAX_WORK_GROUP_SIZE     0x1004
#define CL_DEVICE_MAX_CLOCK_FREQUENCY     0x100C
#define CL_DEVICE_GLOBAL_MEM_SIZE         0x101F
#define CL_DEVICE_LOCAL_MEM_SIZE          0x1023
#define CL_DEVICE_NAME                    0x102B
#define CL_DEVICE_VENDOR                  0x102C
#define CL_DEVICE_VERSION                 0x102F

#define CL_QUEUE_PROFILING_ENABLE (1 << 1)

#define CL_MEM_READ_WRITE     (1 << 0)
#define CL_MEM_WRITE_ONLY     (1 << 1)
#define CL_MEM_READ_ONLY      (1 << 2)
#define CL_MEM_USE_HOST_PTR   (1 << 3)
#define CL_MEM_ALLOC_HOST_PTR (1 << 4)
#define CL_MEM_COPY_HOST_PTR  (1 << 5)

#define CL_MAP_READ  (1 << 0)
#define CL_MAP_WRITE (1 << 1)

#define CL_PROGRAM_NUM_DEVICES  0x1162
#define CL_PROGRAM_DEVICES      0x1163
#define CL_PROGRAM_BINARY_SIZES 0x1165
#define CL_PROGRAM_BINARIES     0x1166

#define CL_PROGRAM_BUILD_STATUS 0x1181
#define CL_PROGRAM_BUILD_LOG    0x1183

#define CL_KERNEL_WORK_GROUP_SIZE 0x11B0
#define CL_KERNEL_LOCAL_MEM_SIZE  0x11B2

#define CL_PROFILING_COMMAND_START 0x1282
#define CL_PROFILING_COMMAND_END   0x1283

#ifdef _WIN32
  #define CL_CALL __stdcall
#else
  #define CL_CALL
#endif

typedef cl_int (CL_CALL *pfn_clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (CL_CALL *pfn_clGetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void*, size_t*);
typedef cl_int (CL_CALL *pfn_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
typedef cl_int (CL_CALL *pfn_clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*);
typedef cl_context (CL_CALL *pfn_clCreateContext)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
typedef cl_int (CL_CALL *pfn_clReleaseContext)(cl_context);
typedef cl_command_queue (CL_CALL *pfn_clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
typedef cl_int (CL_CALL *pfn_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int (CL_CALL *pfn_clFlush)(cl_command_queue);
typedef cl_int (CL_CALL *pfn_clFinish)(cl_command_queue);
typedef cl_mem (CL_CALL *pfn_clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
typedef cl_int (CL_CALL *pfn_clReleaseMemObject)(cl_mem);
typedef cl_int (CL_CALL *pfn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (CL_CALL *pfn_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (CL_CALL *pfn_clEnqueueCopyBuffer)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event*, cl_event*);
typedef void* (CL_CALL *pfn_clEnqueueMapBuffer)(cl_command_queue, cl_mem, cl_bool, cl_map_flags, size_t, size_t, cl_uint, const cl_event*, cl_event*, cl_int*);
typedef cl_int (CL_CALL *pfn_clEnqueueUnmapMemObject)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*);
typedef cl_program (CL_CALL *pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
typedef cl_int (CL_CALL *pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
typedef cl_int (CL_CALL *pfn_clReleaseProgram)(cl_program);
typedef cl_int (CL_CALL *pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*);
typedef cl_int (CL_CALL *pfn_clGetProgramInfo)(cl_program, cl_program_info, size_t, void*, size_t*);
typedef cl_kernel (CL_CALL *pfn_clCreateKernel)(cl_program, const char*, cl_int*);
typedef cl_int (CL_CALL *pfn_clReleaseKernel)(cl_kernel);
typedef cl_int (CL_CALL *pfn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
typedef cl_int (CL_CALL *pfn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (CL_CALL *pfn_clGetKernelWorkGroupInfo)(cl_kernel, cl_device_id, cl_kernel_work_group_info, size_t, void*, size_t*);
typedef cl_int (CL_CALL *pfn_clWaitForEvents)(cl_uint, const cl_event*);
typedef cl_int (CL_CALL *pfn_clReleaseEvent)(cl_event);
typedef cl_int (CL_CALL *pfn_clGetEventProfilingInfo)(cl_event, cl_profiling_info, size_t, void*, size_t*);

typedef struct {
    SilDynLib dll;
    int initialized;
    pfn_clGetPlatformIDs          clGetPlatformIDs;
    pfn_clGetPlatformInfo         clGetPlatformInfo;
    pfn_clGetDeviceIDs            clGetDeviceIDs;
    pfn_clGetDeviceInfo           clGetDeviceInfo;
    pfn_clCreateContext           clCreateContext;
    pfn_clReleaseContext          clReleaseContext;
    pfn_clCreateCommandQueue      clCreateCommandQueue;
    pfn_clReleaseCommandQueue     clReleaseCommandQueue;
    pfn_clFlush                   clFlush;
    pfn_clFinish                  clFinish;
    pfn_clCreateBuffer            clCreateBuffer;
    pfn_clReleaseMemObject        clReleaseMemObject;
    pfn_clEnqueueReadBuffer       clEnqueueReadBuffer;
    pfn_clEnqueueWriteBuffer      clEnqueueWriteBuffer;
    pfn_clEnqueueCopyBuffer       clEnqueueCopyBuffer;
    pfn_clEnqueueMapBuffer        clEnqueueMapBuffer;
    pfn_clEnqueueUnmapMemObject   clEnqueueUnmapMemObject;
    pfn_clCreateProgramWithSource clCreateProgramWithSource;
    pfn_clBuildProgram            clBuildProgram;
    pfn_clReleaseProgram          clReleaseProgram;
    pfn_clGetProgramBuildInfo     clGetProgramBuildInfo;
    pfn_clGetProgramInfo          clGetProgramInfo;
    pfn_clCreateKernel            clCreateKernel;
    pfn_clReleaseKernel           clReleaseKernel;
    pfn_clSetKernelArg            clSetKernelArg;
    pfn_clEnqueueNDRangeKernel    clEnqueueNDRangeKernel;
    pfn_clGetKernelWorkGroupInfo  clGetKernelWorkGroupInfo;
    pfn_clWaitForEvents           clWaitForEvents;
    pfn_clReleaseEvent            clReleaseEvent;
    pfn_clGetEventProfilingInfo   clGetEventProfilingInfo;
} OclApi;

static OclApi g_ocl;

static inline int ocl_load_api(void) {
    if (g_ocl.initialized) return 0;
#ifdef _WIN32
    static const char* const libs[] = { "OpenCL.dll", NULL };
#else
    static const char* const libs[] = {
        "libOpenCL.so.1", "libOpenCL.so",
        "/System/Library/Frameworks/OpenCL.framework/OpenCL", NULL
    };
#endif
    g_ocl.dll = sil_dlopen_first(libs);
    if (!g_ocl.dll) {
        fprintf(stderr, "[OCL] Failed to load OpenCL shared library\n");
        return -1;
    }
    #define LOAD_SYM(name) do { \
        g_ocl.name = (pfn_##name)sil_dlsym(g_ocl.dll, #name); \
        if (!g_ocl.name) { fprintf(stderr, "[OCL] Missing symbol: %s\n", #name); return -1; } \
    } while(0)

    LOAD_SYM(clGetPlatformIDs);
    LOAD_SYM(clGetPlatformInfo);
    LOAD_SYM(clGetDeviceIDs);
    LOAD_SYM(clGetDeviceInfo);
    LOAD_SYM(clCreateContext);
    LOAD_SYM(clReleaseContext);
    LOAD_SYM(clCreateCommandQueue);
    LOAD_SYM(clReleaseCommandQueue);
    LOAD_SYM(clFlush);
    LOAD_SYM(clFinish);
    LOAD_SYM(clCreateBuffer);
    LOAD_SYM(clReleaseMemObject);
    LOAD_SYM(clEnqueueReadBuffer);
    LOAD_SYM(clEnqueueWriteBuffer);
    LOAD_SYM(clEnqueueCopyBuffer);
    LOAD_SYM(clEnqueueMapBuffer);
    LOAD_SYM(clEnqueueUnmapMemObject);
    LOAD_SYM(clCreateProgramWithSource);
    LOAD_SYM(clBuildProgram);
    LOAD_SYM(clReleaseProgram);
    LOAD_SYM(clGetProgramBuildInfo);
    LOAD_SYM(clGetProgramInfo);
    LOAD_SYM(clCreateKernel);
    LOAD_SYM(clReleaseKernel);
    LOAD_SYM(clSetKernelArg);
    LOAD_SYM(clEnqueueNDRangeKernel);
    LOAD_SYM(clGetKernelWorkGroupInfo);
    LOAD_SYM(clWaitForEvents);
    LOAD_SYM(clReleaseEvent);
    LOAD_SYM(clGetEventProfilingInfo);
    #undef LOAD_SYM
    g_ocl.initialized = 1;
    return 0;
}

typedef enum {
    SIL_DEV_NVIDIA_GPU = 0,
    SIL_DEV_INTEL_GPU  = 1,
    SIL_DEV_INTEL_CPU  = 2
} SilOclTarget;

static inline int ocl_find_device(SilOclTarget target, cl_platform_id* out_plat, cl_device_id* out_dev, char* out_name, size_t name_sz) {
    if (ocl_load_api() != 0) return -1;
    cl_uint np = 0;
    if (g_ocl.clGetPlatformIDs(0, NULL, &np) != CL_SUCCESS || np == 0) return -1;
    cl_platform_id* plats = (cl_platform_id*)malloc(sizeof(cl_platform_id) * np);
    g_ocl.clGetPlatformIDs(np, plats, &np);

    int found = -1;
    for (cl_uint p = 0; p < np && found != 0; p++) {
        cl_uint nd = 0;
        if (g_ocl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 0, NULL, &nd) != CL_SUCCESS || nd == 0) continue;
        cl_device_id* devs = (cl_device_id*)malloc(sizeof(cl_device_id) * nd);
        g_ocl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, nd, devs, &nd);
        for (cl_uint d = 0; d < nd; d++) {
            char vendor[256] = {0}, name[256] = {0};
            cl_device_type dtype = 0;
            g_ocl.clGetDeviceInfo(devs[d], CL_DEVICE_VENDOR, sizeof(vendor), vendor, NULL);
            g_ocl.clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(name), name, NULL);
            g_ocl.clGetDeviceInfo(devs[d], CL_DEVICE_TYPE, sizeof(dtype), &dtype, NULL);
            int match = 0;
            if (target == SIL_DEV_NVIDIA_GPU && strstr(vendor, "NVIDIA") && (dtype & CL_DEVICE_TYPE_GPU)) match = 1;
            if (target == SIL_DEV_INTEL_GPU  && strstr(vendor, "Intel")  && (dtype & CL_DEVICE_TYPE_GPU)) match = 1;
            if (target == SIL_DEV_INTEL_CPU  && strstr(vendor, "Intel")  && (dtype & CL_DEVICE_TYPE_CPU)) match = 1;
            if (match) {
                *out_plat = plats[p];
                *out_dev  = devs[d];
                if (out_name && name_sz > 0) {
                    const char* s = name;
                    while (*s == ' ') s++;
                    snprintf(out_name, name_sz, "%s", s);
                }
                found = 0;
                break;
            }
        }
        free(devs);
    }
    free(plats);
    return found;
}

static inline char* ocl_read_text_file(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    char* buf = (char*)malloc((size_t)sz + 1);
    size_t nr = fread(buf, 1, (size_t)sz, f);
    buf[nr] = '\0';
    fclose(f);
    if (out_len) *out_len = nr;
    return buf;
}

static inline cl_program ocl_build_program_from_file(cl_context ctx, cl_device_id dev, const char* path, const char* opts, const char* dump_bin_path) {
    size_t len = 0;
    char* src = ocl_read_text_file(path, &len);
    if (!src) {
        fprintf(stderr, "[OCL] Cannot read kernel file: %s\n", path);
        return NULL;
    }
    cl_int err = 0;
    const char* srcs[1] = { src };
    size_t lens[1] = { len };
    cl_program prog = g_ocl.clCreateProgramWithSource(ctx, 1, srcs, lens, &err);
    free(src);
    if (err != CL_SUCCESS || !prog) {
        fprintf(stderr, "[OCL] clCreateProgramWithSource failed (%d) for %s\n", err, path);
        return NULL;
    }
    err = g_ocl.clBuildProgram(prog, 1, &dev, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        g_ocl.clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_sz);
        char* log = (char*)calloc(1, log_sz + 1);
        g_ocl.clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log, NULL);
        fprintf(stderr, "[OCL] Build failed (%d) for %s:\n%s\n", err, path, log);
        free(log);
        g_ocl.clReleaseProgram(prog);
        return NULL;
    }
    if (dump_bin_path) {
        size_t bin_sz = 0;
        if (g_ocl.clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof(size_t), &bin_sz, NULL) == CL_SUCCESS && bin_sz > 0) {
            unsigned char* bin = (unsigned char*)malloc(bin_sz + 1);
            unsigned char* ptrs[1] = { bin };
            if (g_ocl.clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof(ptrs), ptrs, NULL) == CL_SUCCESS) {
                FILE* bf = fopen(dump_bin_path, "wb");
                if (bf) {
                    fwrite(bin, 1, bin_sz, bf);
                    fclose(bf);
                }
            }
            free(bin);
        }
    }
    return prog;
}

#ifdef __cplusplus
}
#endif

#endif
