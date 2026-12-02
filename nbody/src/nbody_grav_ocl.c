#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include "nbody_grav_ocl.h"

#if !defined(_WIN32)
#error "nbody_grav_ocl.c requires Windows (OpenCL.dll dynamic loading)."
#endif

#include <windows.h>
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Minimal Self-Contained OpenCL 1.2 / 2.0 ABI Declarations (Zero CL/cl.h)
 * ============================================================================ */

#define CL_API_CALL __stdcall
#define CL_CALLBACK __stdcall

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_uint  cl_bool;
typedef cl_ulong cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_uint  cl_platform_info;
typedef cl_uint  cl_device_info;
typedef cl_bitfield cl_device_fp_config;
typedef intptr_t cl_context_properties;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_ulong cl_queue_properties;
typedef cl_bitfield cl_mem_flags;
typedef cl_uint  cl_program_info;
typedef cl_uint  cl_program_build_info;

typedef struct _cl_platform_id*   cl_platform_id;
typedef struct _cl_device_id*     cl_device_id;
typedef struct _cl_context*       cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem*           cl_mem;
typedef struct _cl_program*       cl_program;
typedef struct _cl_kernel*        cl_kernel;
typedef struct _cl_event*         cl_event;

/* Error Codes */
#define CL_SUCCESS                         0
#define CL_DEVICE_NOT_FOUND               -1
#define CL_DEVICE_NOT_AVAILABLE           -2
#define CL_COMPILER_NOT_AVAILABLE         -3
#define CL_MEM_OBJECT_ALLOCATION_FAILURE  -4
#define CL_OUT_OF_RESOURCES               -5
#define CL_OUT_OF_HOST_MEMORY             -6
#define CL_BUILD_PROGRAM_FAILURE          -11
#define CL_INVALID_VALUE                  -30
#define CL_INVALID_DEVICE_TYPE            -31
#define CL_INVALID_PLATFORM               -32
#define CL_INVALID_DEVICE                 -33
#define CL_INVALID_CONTEXT                -34
#define CL_INVALID_QUEUE_PROPERTIES       -35
#define CL_INVALID_COMMAND_QUEUE          -36
#define CL_INVALID_HOST_PTR               -37
#define CL_INVALID_MEM_OBJECT             -38
#define CL_INVALID_BINARY                 -42
#define CL_INVALID_BUILD_OPTIONS          -43
#define CL_INVALID_PROGRAM                -44
#define CL_INVALID_PROGRAM_EXECUTABLE     -45
#define CL_INVALID_KERNEL_NAME            -46
#define CL_INVALID_KERNEL_DEFINITION      -47
#define CL_INVALID_KERNEL                 -48
#define CL_INVALID_ARG_INDEX              -49
#define CL_INVALID_ARG_VALUE              -50
#define CL_INVALID_ARG_SIZE               -51
#define CL_INVALID_KERNEL_ARGS            -52
#define CL_INVALID_WORK_DIMENSION         -53
#define CL_INVALID_WORK_GROUP_SIZE        -54
#define CL_INVALID_WORK_ITEM_SIZE         -55
#define CL_INVALID_GLOBAL_OFFSET          -56
#define CL_INVALID_OPERATION              -59
#define CL_INVALID_BUFFER_SIZE            -61
#define CL_INVALID_GLOBAL_WORK_SIZE       -63

/* Booleans */
#define CL_FALSE 0u
#define CL_TRUE  1u

/* Platform Info */
#define CL_PLATFORM_NAME    0x0902u
#define CL_PLATFORM_VENDOR  0x0903u

/* Device Types */
#define CL_DEVICE_TYPE_GPU ((cl_device_type)(1ULL << 2))

/* Device Info */
#define CL_DEVICE_VENDOR_ID           0x1001u
#define CL_DEVICE_MAX_COMPUTE_UNITS   0x1002u
#define CL_DEVICE_MAX_WORK_GROUP_SIZE 0x1004u
#define CL_DEVICE_GLOBAL_MEM_SIZE     0x101Fu
#define CL_DEVICE_NAME                0x102Bu
#define CL_DEVICE_VENDOR              0x102Cu
#define CL_DRIVER_VERSION             0x102Du
#define CL_DEVICE_VERSION             0x102Fu
#define CL_DEVICE_EXTENSIONS          0x1030u
#define CL_DEVICE_DOUBLE_FP_CONFIG    0x1032u

/* Device FP Config Bits */
#define CL_FP_INF_NAN          ((cl_device_fp_config)(1ULL << 1))
#define CL_FP_ROUND_TO_NEAREST ((cl_device_fp_config)(1ULL << 2))

/* Context Properties */
#define CL_CONTEXT_PLATFORM 0x1084

/* Memory Flags */
#define CL_MEM_READ_WRITE ((cl_mem_flags)(1ULL << 0))
#define CL_MEM_WRITE_ONLY ((cl_mem_flags)(1ULL << 1))
#define CL_MEM_READ_ONLY  ((cl_mem_flags)(1ULL << 2))

/* Program Info */
#define CL_PROGRAM_NUM_DEVICES  0x1162u
#define CL_PROGRAM_DEVICES      0x1163u
#define CL_PROGRAM_BINARY_SIZES 0x1165u
#define CL_PROGRAM_BINARIES     0x1166u

/* Program Build Info */
#define CL_PROGRAM_BUILD_LOG 0x1183u

/* OpenCL Function Pointer Typedefs */
typedef cl_int (CL_API_CALL *PFN_clGetPlatformIDs)(
    cl_uint num_entries, cl_platform_id* platforms, cl_uint* num_platforms);

typedef cl_int (CL_API_CALL *PFN_clGetPlatformInfo)(
    cl_platform_id platform, cl_platform_info param_name,
    size_t param_value_size, void* param_value, size_t* param_value_size_ret);

typedef cl_int (CL_API_CALL *PFN_clGetDeviceIDs)(
    cl_platform_id platform, cl_device_type device_type,
    cl_uint num_entries, cl_device_id* devices, cl_uint* num_devices);

typedef cl_int (CL_API_CALL *PFN_clGetDeviceInfo)(
    cl_device_id device, cl_device_info param_name,
    size_t param_value_size, void* param_value, size_t* param_value_size_ret);

typedef cl_context (CL_API_CALL *PFN_clCreateContext)(
    const cl_context_properties* properties, cl_uint num_devices,
    const cl_device_id* devices,
    void (CL_CALLBACK *pfn_notify)(const char*, const void*, size_t, void*),
    void* user_data, cl_int* errcode_ret);

typedef cl_int (CL_API_CALL *PFN_clReleaseContext)(cl_context context);

typedef cl_command_queue (CL_API_CALL *PFN_clCreateCommandQueue)(
    cl_context context, cl_device_id device,
    cl_command_queue_properties properties, cl_int* errcode_ret);

typedef cl_command_queue (CL_API_CALL *PFN_clCreateCommandQueueWithProperties)(
    cl_context context, cl_device_id device,
    const cl_queue_properties* properties, cl_int* errcode_ret);

typedef cl_int (CL_API_CALL *PFN_clReleaseCommandQueue)(
    cl_command_queue command_queue);

typedef cl_mem (CL_API_CALL *PFN_clCreateBuffer)(
    cl_context context, cl_mem_flags flags, size_t size,
    void* host_ptr, cl_int* errcode_ret);

typedef cl_int (CL_API_CALL *PFN_clReleaseMemObject)(cl_mem memobj);

typedef cl_program (CL_API_CALL *PFN_clCreateProgramWithSource)(
    cl_context context, cl_uint count, const char** strings,
    const size_t* lengths, cl_int* errcode_ret);

typedef cl_int (CL_API_CALL *PFN_clBuildProgram)(
    cl_program program, cl_uint num_devices, const cl_device_id* device_list,
    const char* options,
    void (CL_CALLBACK *pfn_notify)(cl_program, void*), void* user_data);

typedef cl_int (CL_API_CALL *PFN_clGetProgramInfo)(
    cl_program program, cl_program_info param_name,
    size_t param_value_size, void* param_value, size_t* param_value_size_ret);

typedef cl_int (CL_API_CALL *PFN_clGetProgramBuildInfo)(
    cl_program program, cl_device_id device, cl_program_build_info param_name,
    size_t param_value_size, void* param_value, size_t* param_value_size_ret);

typedef cl_int (CL_API_CALL *PFN_clReleaseProgram)(cl_program program);

typedef cl_kernel (CL_API_CALL *PFN_clCreateKernel)(
    cl_program program, const char* kernel_name, cl_int* errcode_ret);

typedef cl_int (CL_API_CALL *PFN_clSetKernelArg)(
    cl_kernel kernel, cl_uint arg_index, size_t arg_size, const void* arg_value);

typedef cl_int (CL_API_CALL *PFN_clReleaseKernel)(cl_kernel kernel);

typedef cl_int (CL_API_CALL *PFN_clEnqueueWriteBuffer)(
    cl_command_queue command_queue, cl_mem buffer, cl_bool blocking_write,
    size_t offset, size_t size, const void* ptr,
    cl_uint num_events_in_wait_list, const cl_event* event_wait_list,
    cl_event* event);

typedef cl_int (CL_API_CALL *PFN_clEnqueueNDRangeKernel)(
    cl_command_queue command_queue, cl_kernel kernel, cl_uint work_dim,
    const size_t* global_work_offset, const size_t* global_work_size,
    const size_t* local_work_size,
    cl_uint num_events_in_wait_list, const cl_event* event_wait_list,
    cl_event* event);

typedef cl_int (CL_API_CALL *PFN_clEnqueueReadBuffer)(
    cl_command_queue command_queue, cl_mem buffer, cl_bool blocking_read,
    size_t offset, size_t size, void* ptr,
    cl_uint num_events_in_wait_list, const cl_event* event_wait_list,
    cl_event* event);

typedef cl_int (CL_API_CALL *PFN_clFlush)(cl_command_queue command_queue);

typedef cl_int (CL_API_CALL *PFN_clFinish)(cl_command_queue command_queue);

/* ============================================================================
 * Backend Constants & Internal State
 * ============================================================================ */

#define NB_OCL_KERNEL_NAME     "nbGravity_flat"
#define NB_OCL_BUILD_OPTIONS   "-cl-std=CL2.0"
#define NB_OCL_LOCAL_SIZE      ((size_t)64u)
#define NB_OCL_MIN_BUF_BYTES   ((size_t)64u)
#define NB_OCL_AMD_VENDOR_ID   0x1002u

typedef struct OclApi {
    HMODULE                                dll;
    PFN_clGetPlatformIDs                   clGetPlatformIDs;
    PFN_clGetPlatformInfo                  clGetPlatformInfo;
    PFN_clGetDeviceIDs                     clGetDeviceIDs;
    PFN_clGetDeviceInfo                    clGetDeviceInfo;
    PFN_clCreateContext                    clCreateContext;
    PFN_clReleaseContext                   clReleaseContext;
    PFN_clCreateCommandQueue               clCreateCommandQueue;
    PFN_clCreateCommandQueueWithProperties clCreateCommandQueueWithProperties;
    PFN_clReleaseCommandQueue              clReleaseCommandQueue;
    PFN_clCreateBuffer                     clCreateBuffer;
    PFN_clReleaseMemObject                 clReleaseMemObject;
    PFN_clCreateProgramWithSource          clCreateProgramWithSource;
    PFN_clBuildProgram                     clBuildProgram;
    PFN_clGetProgramInfo                   clGetProgramInfo;
    PFN_clGetProgramBuildInfo              clGetProgramBuildInfo;
    PFN_clReleaseProgram                   clReleaseProgram;
    PFN_clCreateKernel                     clCreateKernel;
    PFN_clSetKernelArg                     clSetKernelArg;
    PFN_clReleaseKernel                    clReleaseKernel;
    PFN_clEnqueueWriteBuffer               clEnqueueWriteBuffer;
    PFN_clEnqueueNDRangeKernel             clEnqueueNDRangeKernel;
    PFN_clEnqueueReadBuffer                clEnqueueReadBuffer;
    PFN_clFlush                            clFlush;
    PFN_clFinish                           clFinish;
} OclApi;

typedef struct OclState {
    OclApi           api;
    int              ready;
    cl_platform_id   platform;
    cl_device_id     device;
    cl_context       context;
    cl_command_queue queue;
    cl_program       program;
    cl_kernel        kernel;

    /* Persistent device buffers (lazily allocated and grown on demand) */
    cl_mem           bufNodes;
    size_t           capNodesBytes;
    cl_mem           bufQuads;
    size_t           capQuadsBytes;
    cl_mem           bufDfsOrder;
    size_t           capDfsOrderBytes;
    cl_mem           bufBodyPos4;
    size_t           capBodyPos4Bytes;
    cl_mem           bufBodyType;
    size_t           capBodyTypeBytes;
    cl_mem           bufOutAcc4;
    size_t           capOutAcc4Bytes;
} OclState;

static OclState g_ocl;

typedef struct OclGpuCandidate {
    cl_platform_id platform;
    cl_device_id   device;
    cl_uint        vendorId;
    cl_uint        computeUnits;
    cl_ulong       globalMemBytes;
    size_t         maxWorkGroupSize;
    int            isAmd;
    int            fp64Ok;
    char           name[256];
    char           vendor[128];
    char           driverVersion[128];
} OclGpuCandidate;

/* ============================================================================
 * Diagnostics & Helper Utilities
 * ============================================================================ */

static const char* oclErrStr(cl_int err)
{
    switch (err) {
        case CL_SUCCESS:                        return "CL_SUCCESS";
        case CL_DEVICE_NOT_FOUND:               return "CL_DEVICE_NOT_FOUND";
        case CL_DEVICE_NOT_AVAILABLE:           return "CL_DEVICE_NOT_AVAILABLE";
        case CL_COMPILER_NOT_AVAILABLE:         return "CL_COMPILER_NOT_AVAILABLE";
        case CL_MEM_OBJECT_ALLOCATION_FAILURE:  return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
        case CL_OUT_OF_RESOURCES:               return "CL_OUT_OF_RESOURCES";
        case CL_OUT_OF_HOST_MEMORY:             return "CL_OUT_OF_HOST_MEMORY";
        case CL_BUILD_PROGRAM_FAILURE:          return "CL_BUILD_PROGRAM_FAILURE";
        case CL_INVALID_VALUE:                  return "CL_INVALID_VALUE";
        case CL_INVALID_DEVICE_TYPE:            return "CL_INVALID_DEVICE_TYPE";
        case CL_INVALID_PLATFORM:               return "CL_INVALID_PLATFORM";
        case CL_INVALID_DEVICE:                 return "CL_INVALID_DEVICE";
        case CL_INVALID_CONTEXT:                return "CL_INVALID_CONTEXT";
        case CL_INVALID_QUEUE_PROPERTIES:       return "CL_INVALID_QUEUE_PROPERTIES";
        case CL_INVALID_COMMAND_QUEUE:          return "CL_INVALID_COMMAND_QUEUE";
        case CL_INVALID_HOST_PTR:               return "CL_INVALID_HOST_PTR";
        case CL_INVALID_MEM_OBJECT:             return "CL_INVALID_MEM_OBJECT";
        case CL_INVALID_BINARY:                 return "CL_INVALID_BINARY";
        case CL_INVALID_BUILD_OPTIONS:          return "CL_INVALID_BUILD_OPTIONS";
        case CL_INVALID_PROGRAM:                return "CL_INVALID_PROGRAM";
        case CL_INVALID_PROGRAM_EXECUTABLE:     return "CL_INVALID_PROGRAM_EXECUTABLE";
        case CL_INVALID_KERNEL_NAME:            return "CL_INVALID_KERNEL_NAME";
        case CL_INVALID_KERNEL_DEFINITION:      return "CL_INVALID_KERNEL_DEFINITION";
        case CL_INVALID_KERNEL:                 return "CL_INVALID_KERNEL";
        case CL_INVALID_ARG_INDEX:              return "CL_INVALID_ARG_INDEX";
        case CL_INVALID_ARG_VALUE:              return "CL_INVALID_ARG_VALUE";
        case CL_INVALID_ARG_SIZE:               return "CL_INVALID_ARG_SIZE";
        case CL_INVALID_KERNEL_ARGS:            return "CL_INVALID_KERNEL_ARGS";
        case CL_INVALID_WORK_DIMENSION:         return "CL_INVALID_WORK_DIMENSION";
        case CL_INVALID_WORK_GROUP_SIZE:        return "CL_INVALID_WORK_GROUP_SIZE";
        case CL_INVALID_WORK_ITEM_SIZE:         return "CL_INVALID_WORK_ITEM_SIZE";
        case CL_INVALID_GLOBAL_OFFSET:          return "CL_INVALID_GLOBAL_OFFSET";
        case CL_INVALID_OPERATION:              return "CL_INVALID_OPERATION";
        case CL_INVALID_BUFFER_SIZE:            return "CL_INVALID_BUFFER_SIZE";
        case CL_INVALID_GLOBAL_WORK_SIZE:       return "CL_INVALID_GLOBAL_WORK_SIZE";
        default:                                return "CL_UNKNOWN_ERROR";
    }
}

static void CL_CALLBACK oclContextNotify(
    const char* errinfo,
    const void* privateInfo,
    size_t      cb,
    void*       userData)
{
    (void)privateInfo;
    (void)cb;
    (void)userData;
    if (errinfo) {
        fprintf(stderr, "[nbody_ocl] OpenCL context error: %s\n", errinfo);
    }
}

/*
 * Load symbol via memcpy to avoid GCC -Wcast-function-type under -Wall -Wextra.
 */
static int loadOclSymbol(
    HMODULE     dll,
    const char* name,
    void*       outFnPtr,
    size_t      outFnPtrSize,
    int         required)
{
    FARPROC sym = GetProcAddress(dll, name);
    if (!sym) {
        if (required) {
            fprintf(stderr, "[nbody_ocl] Missing required OpenCL symbol: %s\n", name);
            return -1;
        }
        memset(outFnPtr, 0, outFnPtrSize);
        return 0;
    }
    if (outFnPtrSize != sizeof(sym)) {
        fprintf(stderr, "[nbody_ocl] Internal symbol size mismatch for: %s\n", name);
        return -1;
    }
    memcpy(outFnPtr, &sym, sizeof(sym));
    return 0;
}

#define LOAD_REQ_SYM(apiPtr, symName) \
    do { \
        if (loadOclSymbol((apiPtr)->dll, #symName, &(apiPtr)->symName, sizeof((apiPtr)->symName), 1) != 0) { \
            return -1; \
        } \
    } while (0)

#define LOAD_OPT_SYM(apiPtr, symName) \
    do { \
        if (loadOclSymbol((apiPtr)->dll, #symName, &(apiPtr)->symName, sizeof((apiPtr)->symName), 0) != 0) { \
            return -1; \
        } \
    } while (0)

static int loadOpenClDll(OclApi* api)
{
    api->dll = LoadLibraryA("OpenCL.dll");
    if (!api->dll) {
        fprintf(stderr, "[nbody_ocl] Could not load OpenCL.dll (Win32 error %lu); falling back to CPU.\n",
                (unsigned long)GetLastError());
        return -1;
    }

    LOAD_REQ_SYM(api, clGetPlatformIDs);
    LOAD_REQ_SYM(api, clGetPlatformInfo);
    LOAD_REQ_SYM(api, clGetDeviceIDs);
    LOAD_REQ_SYM(api, clGetDeviceInfo);
    LOAD_REQ_SYM(api, clCreateContext);
    LOAD_REQ_SYM(api, clReleaseContext);
    LOAD_REQ_SYM(api, clCreateCommandQueue);
    LOAD_OPT_SYM(api, clCreateCommandQueueWithProperties);
    LOAD_REQ_SYM(api, clReleaseCommandQueue);
    LOAD_REQ_SYM(api, clCreateBuffer);
    LOAD_REQ_SYM(api, clReleaseMemObject);
    LOAD_REQ_SYM(api, clCreateProgramWithSource);
    LOAD_REQ_SYM(api, clBuildProgram);
    LOAD_REQ_SYM(api, clGetProgramInfo);
    LOAD_REQ_SYM(api, clGetProgramBuildInfo);
    LOAD_REQ_SYM(api, clReleaseProgram);
    LOAD_REQ_SYM(api, clCreateKernel);
    LOAD_REQ_SYM(api, clSetKernelArg);
    LOAD_REQ_SYM(api, clReleaseKernel);
    LOAD_REQ_SYM(api, clEnqueueWriteBuffer);
    LOAD_REQ_SYM(api, clEnqueueNDRangeKernel);
    LOAD_REQ_SYM(api, clEnqueueReadBuffer);
    LOAD_REQ_SYM(api, clFlush);
    LOAD_REQ_SYM(api, clFinish);

    return 0;
}

#undef LOAD_REQ_SYM
#undef LOAD_OPT_SYM

static void queryDeviceString(
    const OclApi*  api,
    cl_device_id   dev,
    cl_device_info param,
    char*          buf,
    size_t         bufSize)
{
    size_t needed = 0;
    if (bufSize == 0) {
        return;
    }
    buf[0] = '\0';
    if (api->clGetDeviceInfo(dev, param, 0, NULL, &needed) != CL_SUCCESS || needed == 0) {
        return;
    }
    if (needed <= bufSize) {
        if (api->clGetDeviceInfo(dev, param, bufSize, buf, NULL) == CL_SUCCESS) {
            buf[bufSize - 1] = '\0';
        }
        return;
    }
    char* tmp = (char*)malloc(needed);
    if (!tmp) {
        return;
    }
    if (api->clGetDeviceInfo(dev, param, needed, tmp, NULL) == CL_SUCCESS) {
        memcpy(buf, tmp, bufSize - 1);
        buf[bufSize - 1] = '\0';
    }
    free(tmp);
}

static char* queryDeviceStringAlloc(
    const OclApi*  api,
    cl_device_id   dev,
    cl_device_info param)
{
    size_t needed = 0;
    if (api->clGetDeviceInfo(dev, param, 0, NULL, &needed) != CL_SUCCESS || needed == 0) {
        return NULL;
    }
    char* str = (char*)malloc(needed + 1u);
    if (!str) {
        return NULL;
    }
    if (api->clGetDeviceInfo(dev, param, needed, str, NULL) != CL_SUCCESS) {
        free(str);
        return NULL;
    }
    str[needed] = '\0';
    return str;
}

static int containsAsciiCaseInsensitive(const char* haystack, const char* needle)
{
    size_t nLen = strlen(needle);
    if (nLen == 0) {
        return 1;
    }
    for (const char* p = haystack; *p != '\0'; ++p) {
        size_t i = 0;
        while (i < nLen && p[i] != '\0' &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nLen) {
            return 1;
        }
    }
    return 0;
}

static int hasExtensionToken(const char* extList, const char* token)
{
    size_t tLen = strlen(token);
    const char* p = extList;
    if (!extList || tLen == 0) {
        return 0;
    }
    while (*p != '\0') {
        while (*p != '\0' && isspace((unsigned char)*p)) {
            ++p;
        }
        const char* start = p;
        while (*p != '\0' && !isspace((unsigned char)*p)) {
            ++p;
        }
        if ((size_t)(p - start) == tLen && memcmp(start, token, tLen) == 0) {
            return 1;
        }
    }
    return 0;
}

static int checkDeviceFp64(const OclApi* api, cl_device_id dev)
{
    const cl_device_fp_config reqMask = CL_FP_ROUND_TO_NEAREST | CL_FP_INF_NAN;
    cl_device_fp_config fp64Cfg = 0;
    cl_int err = api->clGetDeviceInfo(
        dev, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp64Cfg), &fp64Cfg, NULL);
    if (err != CL_SUCCESS || (fp64Cfg & reqMask) != reqMask) {
        return 0;
    }

    char* exts = queryDeviceStringAlloc(api, dev, CL_DEVICE_EXTENSIONS);
    if (!exts) {
        return 0;
    }
    int hasExt = hasExtensionToken(exts, "cl_khr_fp64");
    free(exts);
    return hasExt;
}

static int parseNonNegInt(const char* s, int* outVal)
{
    if (!s || s[0] == '\0') {
        return -1;
    }
    char* end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < 0 || v > INT_MAX) {
        return -1;
    }
    *outVal = (int)v;
    return 0;
}

static int selectGpuDevice(const OclApi* api, OclGpuCandidate* outChosen)
{
    cl_uint nPlatforms = 0;
    cl_int err = api->clGetPlatformIDs(0, NULL, &nPlatforms);
    if (err != CL_SUCCESS || nPlatforms == 0) {
        fprintf(stderr, "[nbody_ocl] No OpenCL platforms found (%s, %d).\n",
                oclErrStr(err), (int)err);
        return -1;
    }

    cl_platform_id* platforms = (cl_platform_id*)calloc(nPlatforms, sizeof(*platforms));
    if (!platforms) {
        fprintf(stderr, "[nbody_ocl] Out of host memory enumerating platforms.\n");
        return -1;
    }
    err = api->clGetPlatformIDs(nPlatforms, platforms, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clGetPlatformIDs failed (%s, %d).\n",
                oclErrStr(err), (int)err);
        free(platforms);
        return -1;
    }

    OclGpuCandidate* gpus = NULL;
    size_t nGpus = 0;
    size_t capGpus = 0;

    for (cl_uint p = 0; p < nPlatforms; ++p) {
        cl_uint nDevs = 0;
        err = api->clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, 0, NULL, &nDevs);
        if (err == CL_DEVICE_NOT_FOUND || nDevs == 0) {
            continue;
        }
        if (err != CL_SUCCESS) {
            continue;
        }

        cl_device_id* devs = (cl_device_id*)calloc(nDevs, sizeof(*devs));
        if (!devs) {
            free(gpus);
            free(platforms);
            return -1;
        }
        err = api->clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, nDevs, devs, NULL);
        if (err != CL_SUCCESS) {
            free(devs);
            continue;
        }

        for (cl_uint d = 0; d < nDevs; ++d) {
            if (nGpus == capGpus) {
                size_t newCap = (capGpus == 0) ? 4u : capGpus * 2u;
                OclGpuCandidate* grown = (OclGpuCandidate*)realloc(
                    gpus, newCap * sizeof(*grown));
                if (!grown) {
                    free(devs);
                    free(gpus);
                    free(platforms);
                    return -1;
                }
                gpus = grown;
                capGpus = newCap;
            }

            OclGpuCandidate* c = &gpus[nGpus++];
            memset(c, 0, sizeof(*c));
            c->platform = platforms[p];
            c->device = devs[d];

            (void)api->clGetDeviceInfo(devs[d], CL_DEVICE_VENDOR_ID,
                                       sizeof(c->vendorId), &c->vendorId, NULL);
            (void)api->clGetDeviceInfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS,
                                       sizeof(c->computeUnits), &c->computeUnits, NULL);
            (void)api->clGetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE,
                                       sizeof(c->globalMemBytes), &c->globalMemBytes, NULL);
            (void)api->clGetDeviceInfo(devs[d], CL_DEVICE_MAX_WORK_GROUP_SIZE,
                                       sizeof(c->maxWorkGroupSize), &c->maxWorkGroupSize, NULL);

            queryDeviceString(api, devs[d], CL_DEVICE_NAME, c->name, sizeof(c->name));
            queryDeviceString(api, devs[d], CL_DEVICE_VENDOR, c->vendor, sizeof(c->vendor));
            queryDeviceString(api, devs[d], CL_DRIVER_VERSION,
                              c->driverVersion, sizeof(c->driverVersion));

            c->isAmd = (c->vendorId == NB_OCL_AMD_VENDOR_ID) ||
                       containsAsciiCaseInsensitive(c->vendor, "AMD") ||
                       containsAsciiCaseInsensitive(c->vendor, "Advanced Micro Devices");
            c->fp64Ok = checkDeviceFp64(api, devs[d]);
        }

        free(devs);
    }

    free(platforms);

    if (nGpus == 0) {
        fprintf(stderr, "[nbody_ocl] No OpenCL GPU devices found.\n");
        free(gpus);
        return -1;
    }

    int chosenIdx = -1;
    const char* envDev = getenv("NBODY_OCL_DEVICE");
    if (envDev && envDev[0] != '\0') {
        int reqIdx = -1;
        if (parseNonNegInt(envDev, &reqIdx) != 0 || (size_t)reqIdx >= nGpus) {
            fprintf(stderr,
                    "[nbody_ocl] Invalid NBODY_OCL_DEVICE=\"%s\" (available GPU count: %" PRIu64 ").\n",
                    envDev, (uint64_t)nGpus);
            free(gpus);
            return -1;
        }
        if (!gpus[reqIdx].fp64Ok) {
            fprintf(stderr,
                    "[nbody_ocl] GPU #%d (%s) lacks required IEEE-754 FP64 support "
                    "(cl_khr_fp64 + ROUND_TO_NEAREST + INF_NAN).\n",
                    reqIdx, gpus[reqIdx].name);
            free(gpus);
            return -1;
        }
        chosenIdx = reqIdx;
    } else {
        /* Prefer FP64-capable AMD GPU with highest CU count (e.g., RX 7900 XTX > RX 9060 XT). */
        for (size_t i = 0; i < nGpus; ++i) {
            if (!gpus[i].fp64Ok || !gpus[i].isAmd) {
                continue;
            }
            if (chosenIdx < 0 ||
                gpus[i].computeUnits > gpus[chosenIdx].computeUnits ||
                (gpus[i].computeUnits == gpus[chosenIdx].computeUnits &&
                 gpus[i].globalMemBytes > gpus[chosenIdx].globalMemBytes)) {
                chosenIdx = (int)i;
            }
        }
        /* Fallback to any FP64-capable GPU if no AMD FP64 GPU is present. */
        if (chosenIdx < 0) {
            for (size_t i = 0; i < nGpus; ++i) {
                if (!gpus[i].fp64Ok) {
                    continue;
                }
                if (chosenIdx < 0 ||
                    gpus[i].computeUnits > gpus[chosenIdx].computeUnits ||
                    (gpus[i].computeUnits == gpus[chosenIdx].computeUnits &&
                     gpus[i].globalMemBytes > gpus[chosenIdx].globalMemBytes)) {
                    chosenIdx = (int)i;
                }
            }
        }
    }

    if (chosenIdx < 0) {
        fprintf(stderr,
                "[nbody_ocl] No OpenCL GPU with IEEE-754 FP64 support "
                "(cl_khr_fp64 + ROUND_TO_NEAREST + INF_NAN) found.\n");
        free(gpus);
        return -1;
    }

    *outChosen = gpus[chosenIdx];
    free(gpus);
    return 0;
}

static void printBuildLogIfNeeded(
    const OclApi* api,
    cl_program    program,
    cl_device_id  device,
    cl_int        buildErr)
{
    size_t logSize = 0;
    if (api->clGetProgramBuildInfo(
            program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &logSize) != CL_SUCCESS) {
        if (buildErr != CL_SUCCESS) {
            fprintf(stderr, "[nbody_ocl] clBuildProgram failed (%s, %d); build log unavailable.\n",
                    oclErrStr(buildErr), (int)buildErr);
        }
        return;
    }

    if (logSize <= 1u) {
        if (buildErr != CL_SUCCESS) {
            fprintf(stderr, "[nbody_ocl] clBuildProgram failed (%s, %d) with empty build log.\n",
                    oclErrStr(buildErr), (int)buildErr);
        }
        return;
    }

    char* logBuf = (char*)malloc(logSize + 1u);
    if (!logBuf) {
        return;
    }
    if (api->clGetProgramBuildInfo(
            program, device, CL_PROGRAM_BUILD_LOG, logSize, logBuf, NULL) == CL_SUCCESS) {
        logBuf[logSize] = '\0';
        int hasContent = 0;
        for (size_t i = 0; i < logSize && logBuf[i] != '\0'; ++i) {
            if (!isspace((unsigned char)logBuf[i])) {
                hasContent = 1;
                break;
            }
        }
        if (buildErr != CL_SUCCESS || hasContent) {
            fprintf(stderr,
                    "[nbody_ocl] OpenCL build %s (%s, %d):\n%s\n",
                    (buildErr == CL_SUCCESS) ? "warnings/log" : "FAILED",
                    oclErrStr(buildErr),
                    (int)buildErr,
                    logBuf);
        }
    }
    free(logBuf);
}

static void dumpProgramBinaryIfRequested(
    const OclApi* api,
    cl_program    program,
    cl_device_id  device)
{
    const char* dumpPath = getenv("NBODY_OCL_DUMP_BIN");
    if (!dumpPath || dumpPath[0] == '\0') {
        return;
    }

    cl_uint numDevs = 0;
    cl_int err = api->clGetProgramInfo(
        program, CL_PROGRAM_NUM_DEVICES, sizeof(numDevs), &numDevs, NULL);
    if (err != CL_SUCCESS || numDevs == 0) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: failed to query program device count (%s, %d).\n",
                oclErrStr(err), (int)err);
        return;
    }

    cl_device_id* progDevs = (cl_device_id*)calloc(numDevs, sizeof(*progDevs));
    size_t* binSizes = (size_t*)calloc(numDevs, sizeof(*binSizes));
    unsigned char** binPtrs = (unsigned char**)calloc(numDevs, sizeof(*binPtrs));
    if (!progDevs || !binSizes || !binPtrs) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: out of host memory.\n");
        free(progDevs);
        free(binSizes);
        free(binPtrs);
        return;
    }

    err = api->clGetProgramInfo(
        program, CL_PROGRAM_DEVICES, numDevs * sizeof(*progDevs), progDevs, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: clGetProgramInfo(DEVICES) failed (%s, %d).\n",
                oclErrStr(err), (int)err);
        goto cleanup;
    }

    cl_uint targetIdx = 0;
    for (cl_uint i = 0; i < numDevs; ++i) {
        if (progDevs[i] == device) {
            targetIdx = i;
            break;
        }
    }

    err = api->clGetProgramInfo(
        program, CL_PROGRAM_BINARY_SIZES, numDevs * sizeof(*binSizes), binSizes, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: clGetProgramInfo(BINARY_SIZES) failed (%s, %d).\n",
                oclErrStr(err), (int)err);
        goto cleanup;
    }

    if (binSizes[targetIdx] == 0) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: driver returned 0-byte program binary.\n");
        goto cleanup;
    }

    for (cl_uint i = 0; i < numDevs; ++i) {
        if (binSizes[i] > 0) {
            binPtrs[i] = (unsigned char*)malloc(binSizes[i]);
            if (!binPtrs[i]) {
                fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: failed to allocate %" PRIu64 " bytes.\n",
                        (uint64_t)binSizes[i]);
                goto cleanup;
            }
        }
    }

    err = api->clGetProgramInfo(
        program, CL_PROGRAM_BINARIES, numDevs * sizeof(*binPtrs), binPtrs, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: clGetProgramInfo(BINARIES) failed (%s, %d).\n",
                oclErrStr(err), (int)err);
        goto cleanup;
    }

    FILE* fp = fopen(dumpPath, "wb");
    if (!fp) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: cannot open \"%s\" for writing.\n", dumpPath);
        goto cleanup;
    }

    size_t written = fwrite(binPtrs[targetIdx], 1u, binSizes[targetIdx], fp);
    int closeRc = fclose(fp);
    if (written != binSizes[targetIdx] || closeRc != 0) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: short write to \"%s\" (%" PRIu64 "/%" PRIu64 " bytes).\n",
                dumpPath, (uint64_t)written, (uint64_t)binSizes[targetIdx]);
    } else {
        fprintf(stderr, "[nbody_ocl] Dumped compiled GPU binary (%" PRIu64 " bytes) to \"%s\".\n",
                (uint64_t)binSizes[targetIdx], dumpPath);
    }

cleanup:
    for (cl_uint i = 0; i < numDevs; ++i) {
        free(binPtrs[i]);
    }
    free(binPtrs);
    free(binSizes);
    free(progDevs);
}

static int ensureBufferCapacity(
    cl_mem*      buf,
    size_t*      capBytes,
    size_t       neededBytes,
    cl_mem_flags flags,
    int          withGrowthHeadroom)
{
    size_t minNeeded = (neededBytes > NB_OCL_MIN_BUF_BYTES) ? neededBytes : NB_OCL_MIN_BUF_BYTES;
    if (*buf != NULL && *capBytes >= minNeeded) {
        return 0;
    }

    size_t allocBytes = minNeeded;
    if (withGrowthHeadroom && *capBytes > 0) {
        /* 25% headroom rounded to 4 KiB avoids per-step reallocs as BH tree size fluctuates. */
        size_t extra = minNeeded / 4u;
        if (allocBytes <= SIZE_MAX - extra) {
            allocBytes += extra;
        }
        if (allocBytes <= SIZE_MAX - 4095u) {
            allocBytes = (allocBytes + 4095u) & ~(size_t)4095u;
        }
    }

    if (*buf != NULL) {
        (void)g_ocl.api.clReleaseMemObject(*buf);
        *buf = NULL;
        *capBytes = 0;
    }

    cl_int err = CL_SUCCESS;
    cl_mem nextBuf = g_ocl.api.clCreateBuffer(g_ocl.context, flags, allocBytes, NULL, &err);
    if (!nextBuf || err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clCreateBuffer(%" PRIu64 " bytes) failed (%s, %d).\n",
                (uint64_t)allocBytes, oclErrStr(err), (int)err);
        return -1;
    }

    *buf = nextBuf;
    *capBytes = allocBytes;
    return 0;
}

static int checkedMulSize(size_t a, size_t b, size_t* out)
{
    if (a != 0 && b > SIZE_MAX / a) {
        return -1;
    }
    *out = a * b;
    return 0;
}

/* ============================================================================
 * Public API Implementation
 * ============================================================================ */

int nbOclInit(const char* kernelSource)
{
    if (!kernelSource || kernelSource[0] == '\0') {
        fprintf(stderr, "[nbody_ocl] nbOclInit: NULL or empty kernelSource.\n");
        return -1;
    }

    /* Ensure clean state if re-initialized. */
    if (g_ocl.ready || g_ocl.api.dll != NULL) {
        nbOclShutdown();
    }

    /*
     * FUTURE HOOK (BOINC multi-process GPU slot pooling):
     * Acquire a named Windows semaphore slot per physical GPU here (e.g.,
     * CreateSemaphoreA("Global\\MilkyWayNBody_GPU_Slot_<idx>", ...)) before
     * allocating context/queue resources, and release it in nbOclShutdown().
     */

    if (loadOpenClDll(&g_ocl.api) != 0) {
        nbOclShutdown();
        return -1;
    }

    OclGpuCandidate chosen;
    memset(&chosen, 0, sizeof(chosen));
    if (selectGpuDevice(&g_ocl.api, &chosen) != 0) {
        nbOclShutdown();
        return -1;
    }

    if (chosen.maxWorkGroupSize < NB_OCL_LOCAL_SIZE) {
        fprintf(stderr,
                "[nbody_ocl] Selected GPU (%s) max work-group size (%" PRIu64 ") is below required %" PRIu64 ".\n",
                chosen.name, (uint64_t)chosen.maxWorkGroupSize, (uint64_t)NB_OCL_LOCAL_SIZE);
        nbOclShutdown();
        return -1;
    }

    g_ocl.platform = chosen.platform;
    g_ocl.device = chosen.device;

    cl_context_properties ctxProps[3];
    ctxProps[0] = (cl_context_properties)CL_CONTEXT_PLATFORM;
    ctxProps[1] = (cl_context_properties)g_ocl.platform;
    ctxProps[2] = 0;

    cl_int err = CL_SUCCESS;
    g_ocl.context = g_ocl.api.clCreateContext(
        ctxProps, 1u, &g_ocl.device, oclContextNotify, NULL, &err);
    if (!g_ocl.context || err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clCreateContext failed (%s, %d).\n",
                oclErrStr(err), (int)err);
        nbOclShutdown();
        return -1;
    }

    /* Prefer OpenCL 2.0 clCreateCommandQueueWithProperties; fall back to 1.2 if needed. */
    if (g_ocl.api.clCreateCommandQueueWithProperties) {
        g_ocl.queue = g_ocl.api.clCreateCommandQueueWithProperties(
            g_ocl.context, g_ocl.device, NULL, &err);
    } else {
        err = CL_INVALID_OPERATION;
    }
    if (!g_ocl.queue || err != CL_SUCCESS) {
        err = CL_SUCCESS;
        g_ocl.queue = g_ocl.api.clCreateCommandQueue(
            g_ocl.context, g_ocl.device, 0, &err);
        if (!g_ocl.queue || err != CL_SUCCESS) {
            fprintf(stderr, "[nbody_ocl] Command queue creation failed (%s, %d).\n",
                    oclErrStr(err), (int)err);
            nbOclShutdown();
            return -1;
        }
    }

    const char* srcPtrs[1] = { kernelSource };
    const size_t srcLens[1] = { strlen(kernelSource) };
    g_ocl.program = g_ocl.api.clCreateProgramWithSource(
        g_ocl.context, 1u, srcPtrs, srcLens, &err);
    if (!g_ocl.program || err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clCreateProgramWithSource failed (%s, %d).\n",
                oclErrStr(err), (int)err);
        nbOclShutdown();
        return -1;
    }

    /*
     * Strict IEEE-754 build flags: -cl-std=CL2.0 ONLY.
     * No -cl-mad-enable, -cl-unsafe-math-optimizations, or -cl-fast-relaxed-math.
     */
    err = g_ocl.api.clBuildProgram(
        g_ocl.program, 1u, &g_ocl.device, NB_OCL_BUILD_OPTIONS, NULL, NULL);
    printBuildLogIfNeeded(&g_ocl.api, g_ocl.program, g_ocl.device, err);
    if (err != CL_SUCCESS) {
        nbOclShutdown();
        return -1;
    }

    dumpProgramBinaryIfRequested(&g_ocl.api, g_ocl.program, g_ocl.device);

    g_ocl.kernel = g_ocl.api.clCreateKernel(g_ocl.program, NB_OCL_KERNEL_NAME, &err);
    if (!g_ocl.kernel || err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clCreateKernel(\"%s\") failed (%s, %d).\n",
                NB_OCL_KERNEL_NAME, oclErrStr(err), (int)err);
        nbOclShutdown();
        return -1;
    }

    g_ocl.ready = 1;

    fprintf(stderr, "[nbody_ocl] Initialized GPU: %s | CUs: %u | Driver: %s\n",
            chosen.name, (unsigned)chosen.computeUnits, chosen.driverVersion);

    return 0;
}

int nbOclIsReady(void)
{
    return g_ocl.ready;
}

int nbOclSubmitGravity(
    const void*   flatNodes,
    size_t        nNodes,
    size_t        nodeBytes,
    const void*   flatQuads,
    size_t        nQuads,
    size_t        quadBytes,
    const int*    dfsBodyOrder,
    const double* bodyPos4,
    const int*    bodyType,
    int           nBodies,
    double        eps2_0,
    double        eps2_1,
    double        eps2_2,
    int           useQuad)
{
    if (!g_ocl.ready) {
        fprintf(stderr, "[nbody_ocl] nbOclSubmitGravity called before successful nbOclInit.\n");
        return -1;
    }
    if (nBodies == 0) {
        return 0;
    }
    if (nBodies < 0 || !flatNodes || nNodes == 0 || nodeBytes == 0 ||
        !dfsBodyOrder || !bodyPos4 || !bodyType) {
        fprintf(stderr, "[nbody_ocl] nbOclSubmitGravity: invalid arguments.\n");
        return -1;
    }
    if (useQuad && (nQuads > 0) && (!flatQuads || quadBytes == 0)) {
        fprintf(stderr, "[nbody_ocl] nbOclSubmitGravity: useQuad set with NULL flatQuads or quadBytes == 0.\n");
        return -1;
    }
    if (nNodes > (size_t)INT_MAX || nQuads > (size_t)INT_MAX) {
        fprintf(stderr, "[nbody_ocl] nbOclSubmitGravity: node or quad count exceeds cl_int range.\n");
        return -1;
    }

    size_t nodesBytesTotal = 0;
    size_t quadsBytesTotal = 0;
    size_t dfsBytesTotal = 0;
    size_t pos4BytesTotal = 0;
    size_t typeBytesTotal = 0;
    size_t acc4BytesTotal = 0;

    if (checkedMulSize(nNodes, nodeBytes, &nodesBytesTotal) != 0 ||
        checkedMulSize(nQuads, quadBytes, &quadsBytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, sizeof(int), &dfsBytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, 4u * sizeof(double), &pos4BytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, sizeof(int), &typeBytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, 4u * sizeof(double), &acc4BytesTotal) != 0) {
        fprintf(stderr, "[nbody_ocl] nbOclSubmitGravity: buffer byte size overflow.\n");
        return -1;
    }

    /* Lazily allocate or grow persistent GPU buffers. */
    if (ensureBufferCapacity(&g_ocl.bufNodes, &g_ocl.capNodesBytes,
                             nodesBytesTotal, CL_MEM_READ_ONLY, 1) != 0 ||
        ensureBufferCapacity(&g_ocl.bufQuads, &g_ocl.capQuadsBytes,
                             (useQuad && nQuads > 0) ? quadsBytesTotal : NB_OCL_MIN_BUF_BYTES,
                             CL_MEM_READ_ONLY, 1) != 0 ||
        ensureBufferCapacity(&g_ocl.bufDfsOrder, &g_ocl.capDfsOrderBytes,
                             dfsBytesTotal, CL_MEM_READ_ONLY, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufBodyPos4, &g_ocl.capBodyPos4Bytes,
                             pos4BytesTotal, CL_MEM_READ_ONLY, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufBodyType, &g_ocl.capBodyTypeBytes,
                             typeBytesTotal, CL_MEM_READ_ONLY, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufOutAcc4, &g_ocl.capOutAcc4Bytes,
                             acc4BytesTotal, CL_MEM_WRITE_ONLY, 0) != 0) {
        return -1;
    }

    /* Enqueue non-blocking H2D transfers on the in-order queue; caller keeps host buffers live until Collect. */
    int writesEnqueued = 0;
    cl_int err = g_ocl.api.clEnqueueWriteBuffer(
        g_ocl.queue, g_ocl.bufNodes, CL_FALSE, 0, nodesBytesTotal, flatNodes, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] Write bufNodes failed (%s, %d).\n", oclErrStr(err), (int)err);
        goto fail;
    }
    writesEnqueued = 1;

    if (useQuad && nQuads > 0 && quadsBytesTotal > 0) {
        err = g_ocl.api.clEnqueueWriteBuffer(
            g_ocl.queue, g_ocl.bufQuads, CL_FALSE, 0, quadsBytesTotal, flatQuads, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr, "[nbody_ocl] Write bufQuads failed (%s, %d).\n", oclErrStr(err), (int)err);
            goto fail;
        }
    }

    err = g_ocl.api.clEnqueueWriteBuffer(
        g_ocl.queue, g_ocl.bufDfsOrder, CL_FALSE, 0, dfsBytesTotal, dfsBodyOrder, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] Write bufDfsOrder failed (%s, %d).\n", oclErrStr(err), (int)err);
        goto fail;
    }

    err = g_ocl.api.clEnqueueWriteBuffer(
        g_ocl.queue, g_ocl.bufBodyPos4, CL_FALSE, 0, pos4BytesTotal, bodyPos4, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] Write bufBodyPos4 failed (%s, %d).\n", oclErrStr(err), (int)err);
        goto fail;
    }

    err = g_ocl.api.clEnqueueWriteBuffer(
        g_ocl.queue, g_ocl.bufBodyType, CL_FALSE, 0, typeBytesTotal, bodyType, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] Write bufBodyType failed (%s, %d).\n", oclErrStr(err), (int)err);
        goto fail;
    }

    /* Bind kernel arguments matching nbGravity_flat ABI. */
    const cl_int kNodes = (cl_int)nNodes;
    const cl_int kQuads = (useQuad && nQuads > 0) ? (cl_int)nQuads : 0;
    const cl_int kBodies = (cl_int)nBodies;
    const cl_int kUseQuad = useQuad ? 1 : 0;

    cl_uint arg = 0;
    if ((err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_mem), &g_ocl.bufNodes))    != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_int), &kNodes))            != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_mem), &g_ocl.bufQuads))    != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_int), &kQuads))            != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_mem), &g_ocl.bufDfsOrder)) != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_mem), &g_ocl.bufBodyPos4)) != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_mem), &g_ocl.bufBodyType)) != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_int), &kBodies))           != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(double), &eps2_0))            != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(double), &eps2_1))            != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(double), &eps2_2))            != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_int), &kUseQuad))          != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_mem), &g_ocl.bufOutAcc4))  != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clSetKernelArg(index %u) failed (%s, %d).\n",
                (unsigned)(arg - 1u), oclErrStr(err), (int)err);
        goto fail;
    }

    /* Launch 1D NDRange rounded up to local work size 64 (2 AMD RDNA wave32s). */
    const size_t localSize = NB_OCL_LOCAL_SIZE;
    const size_t globalSize = (((size_t)nBodies + localSize - 1u) / localSize) * localSize;

    err = g_ocl.api.clEnqueueNDRangeKernel(
        g_ocl.queue, g_ocl.kernel, 1u, NULL, &globalSize, &localSize, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clEnqueueNDRangeKernel(global=%" PRIu64 ", local=%" PRIu64 ") failed (%s, %d).\n",
                (uint64_t)globalSize, (uint64_t)localSize, oclErrStr(err), (int)err);
        goto fail;
    }

    /* Flush queue immediately so the GPU starts executing while CPU computes external acceleration. */
    err = g_ocl.api.clFlush(g_ocl.queue);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clFlush failed (%s, %d).\n", oclErrStr(err), (int)err);
        goto fail;
    }

    return 0;

fail:
    /* Drain pending non-blocking H2D transfers before host pointers leave scope. */
    if (writesEnqueued && g_ocl.queue && g_ocl.api.clFinish) {
        (void)g_ocl.api.clFinish(g_ocl.queue);
    }
    return -1;
}

int nbOclCollectGravity(
    int     nBodies,
    double* outAcc4)
{
    if (!g_ocl.ready) {
        fprintf(stderr, "[nbody_ocl] nbOclCollectGravity called before successful nbOclInit.\n");
        return -1;
    }
    if (nBodies == 0) {
        return 0;
    }
    if (nBodies < 0 || !outAcc4) {
        fprintf(stderr, "[nbody_ocl] nbOclCollectGravity: invalid arguments.\n");
        return -1;
    }

    size_t acc4BytesTotal = 0;
    if (checkedMulSize((size_t)nBodies, 4u * sizeof(double), &acc4BytesTotal) != 0) {
        fprintf(stderr, "[nbody_ocl] nbOclCollectGravity: buffer byte size overflow.\n");
        return -1;
    }

    /* Blocking D2H readback synchronizes the in-order queue and completes all transfers. */
    cl_int err = g_ocl.api.clEnqueueReadBuffer(
        g_ocl.queue, g_ocl.bufOutAcc4, CL_TRUE, 0, acc4BytesTotal, outAcc4, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clEnqueueReadBuffer(outAcc4) failed (%s, %d).\n",
                oclErrStr(err), (int)err);
        if (g_ocl.queue && g_ocl.api.clFinish) {
            (void)g_ocl.api.clFinish(g_ocl.queue);
        }
        return -1;
    }

    return 0;
}

int nbOclRunGravity(
    const void*   flatNodes,
    size_t        nNodes,
    size_t        nodeBytes,
    const void*   flatQuads,
    size_t        nQuads,
    size_t        quadBytes,
    const int*    dfsBodyOrder,
    const double* bodyPos4,
    const int*    bodyType,
    int           nBodies,
    double        eps2_0,
    double        eps2_1,
    double        eps2_2,
    int           useQuad,
    double*       outAcc4)
{
    if (nbOclSubmitGravity(
            flatNodes, nNodes, nodeBytes,
            flatQuads, nQuads, quadBytes,
            dfsBodyOrder, bodyPos4, bodyType, nBodies,
            eps2_0, eps2_1, eps2_2, useQuad) != 0) {
        return -1;
    }
    return nbOclCollectGravity(nBodies, outAcc4);
}

void nbOclShutdown(void)
{
    if (g_ocl.queue && g_ocl.api.clFinish) {
        (void)g_ocl.api.clFinish(g_ocl.queue);
    }

    if (g_ocl.api.clReleaseMemObject) {
        if (g_ocl.bufOutAcc4)  { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufOutAcc4); }
        if (g_ocl.bufBodyType) { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufBodyType); }
        if (g_ocl.bufBodyPos4) { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufBodyPos4); }
        if (g_ocl.bufDfsOrder) { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufDfsOrder); }
        if (g_ocl.bufQuads)    { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufQuads); }
        if (g_ocl.bufNodes)    { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufNodes); }
    }

    if (g_ocl.kernel && g_ocl.api.clReleaseKernel) {
        (void)g_ocl.api.clReleaseKernel(g_ocl.kernel);
    }
    if (g_ocl.program && g_ocl.api.clReleaseProgram) {
        (void)g_ocl.api.clReleaseProgram(g_ocl.program);
    }
    if (g_ocl.queue && g_ocl.api.clReleaseCommandQueue) {
        (void)g_ocl.api.clReleaseCommandQueue(g_ocl.queue);
    }
    if (g_ocl.context && g_ocl.api.clReleaseContext) {
        (void)g_ocl.api.clReleaseContext(g_ocl.context);
    }
    if (g_ocl.api.dll) {
        (void)FreeLibrary(g_ocl.api.dll);
    }

    memset(&g_ocl, 0, sizeof(g_ocl));
}

double nbOclNowMs(void)
{
    static int g_freqInit = 0;
    static double g_invFreqMs = 0.0;
    LARGE_INTEGER counter;
    if (!g_freqInit) {
        LARGE_INTEGER freq;
        if (QueryPerformanceFrequency(&freq) && freq.QuadPart > 0) {
            g_invFreqMs = 1000.0 / (double)freq.QuadPart;
        }
        g_freqInit = 1;
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * g_invFreqMs;
}

static const NbGpuBackend g_nbOclBackend = {
    "opencl",
    nbOclInit,
    nbOclIsReady,
    nbOclRunGravity,
    nbOclShutdown
};

const NbGpuBackend* nbOclGetBackend(void)
{
    return &g_nbOclBackend;
}
