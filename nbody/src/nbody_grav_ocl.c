#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0601
#endif

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(_WIN32_WINNT) || (_WIN32_WINNT < 0x0601)
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif

#include "nbody_grav_ocl.h"

#ifdef NBODY_CPU_ONLY
#include <stdio.h>
#if defined(_WIN32)
#include <windows.h>
#else
#include <time.h>
#endif

int nbOclInit(const char* kernelSource) { (void)kernelSource; return -1; }
int nbOclIsReady(void) { return 0; }
void nbOclPreinitAsyncStart(const char* kernelSource) { (void)kernelSource; }
int nbOclEnsureStepReady(const char* kernelSource, unsigned int step) { (void)kernelSource; (void)step; return 0; }
int nbOclSubmitGravity(const void* a, size_t b, size_t c, const void* d, size_t e, size_t f,
                       const int* g, const double* h, const int* i, int j,
                       const double* k, int l, double m, int n)
{ (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j;(void)k;(void)l;(void)m;(void)n; return -1; }
int nbOclCollectGravity(int nBodies, double* outAcc4) { (void)nBodies; (void)outAcc4; return -1; }
int nbOclRunGravity(const void* a, size_t b, size_t c, const void* d, size_t e, size_t f,
                    const int* g, const double* h, const int* i, int j,
                    const double* k, int l, double m, int n, double* o)
{ (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j;(void)k;(void)l;(void)m;(void)n;(void)o; return -1; }
void nbOclShutdown(void) {}
void nbOclSuspendRelease(void) {}
int  nbOclProbe(const char* kernelSource)
{
    (void)kernelSource;
    printf("[nbody_probe] Pure CPU SIMD build (GPU offload disabled).\n");
    printf("[nbody_probe] Summary: PASS=0 GPU(s)\n");
    return 0;
}
void nbOclUnpinHostPtr(const void* ptr) { (void)ptr; }
int  nbOclPhase2Init(const char* s) { (void)s; return -1; }
int  nbOclPhase2IsReady(void) { return 0; }
int  nbOclPhase2UploadState(const double* a, const double* b, const double* c0, const int* c, int d,
                            const double* e, int f, const NbGpuPotParams* g, double h)
{ (void)a;(void)b;(void)c0;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return -1; }
int  nbOclPhase2DownloadState(int a, double* b, double* c, double* d, double* e, int* f, int* g, int* h)
{ (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return -1; }
int  nbOclPhase2LeapfrogPosVel(int a, double b, double c, double d, double e)
{ (void)a;(void)b;(void)c;(void)d;(void)e; return -1; }
int  nbOclPhase2LeapfrogVel(int a, double b, double c, double d, double e)
{ (void)a;(void)b;(void)c;(void)d;(void)e; return -1; }
int  nbOclPhase2GravStep(int a, int b, double c, int d, int e, double f, double g,
                         double h, double i, double j,
                         int doLf, double dt, double ax1, double ay1, double az1,
                         int* k, int* l, int* m)
{ (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j;(void)doLf;(void)dt;(void)ax1;(void)ay1;(void)az1;(void)k;(void)l;(void)m; return -1; }
int  nbOclCheckPendingRelease(unsigned int step) { (void)step; return 0; }
int  nbOclStageCPending(void) { return 0; }
int  nbOclStageCStepsPassed(void) { return 0; }
int  nbOclStageCFaultStep2Enabled(void) { return 0; }
void nbOclStageCResetSteps(void) {}
int  nbOclStageCRecordStepPass(unsigned int simStep, int nBodies, int isPhase2)
{ (void)simStep; (void)nBodies; (void)isPhase2; return 0; }
void nbOclStageCFailClose(const char* reason) { (void)reason; }
double nbOclNowMs(void)
{
#if defined(_WIN32)
    static double invFreq = 0.0;
    LARGE_INTEGER cnt;
    if (invFreq == 0.0) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); invFreq = (f.QuadPart > 0) ? (1000.0 / (double)f.QuadPart) : 0.0; }
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * invFreq;
#else
    struct timespec ts;
    return (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) ? ((double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6) : 0.0;
#endif
}
static const NbGpuBackend g_nbCpuOnlyBackend = { "cpu", nbOclInit, nbOclIsReady, nbOclRunGravity, nbOclShutdown };
const NbGpuBackend* nbOclGetBackend(void) { return &g_nbCpuOnlyBackend; }
#else
#include "nbody_grav_cuda_ptx.h"
#include "nbody_phase2_kernel_src.h"

#if !defined(_WIN32) && !defined(__linux__)
#error "nbody_grav_ocl.c requires Windows (OpenCL.dll) or Linux (libOpenCL.so.1)."
#endif

#if defined(_WIN32)
#include <io.h>
#include <windows.h>
#define CL_API_CALL __stdcall
#define CL_CALLBACK __stdcall
#define CU_API_CALL __stdcall
#define NB_OCL_PATH_MAX MAX_PATH
typedef HMODULE NbDynLibHandle;
typedef HANDLE  NbSlotLockHandle;
#define NB_SLOT_LOCK_INVALID NULL
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define CL_API_CALL
#define CL_CALLBACK
#define CU_API_CALL
#define NB_OCL_PATH_MAX 4096
typedef void* NbDynLibHandle;
typedef int   NbSlotLockHandle;
#define NB_SLOT_LOCK_INVALID (-1)
#endif

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nbody_config.h"
#if ENABLE_CRLIBM
#include <crlibm.h>
#endif

/* ============================================================================
 * Minimal Self-Contained OpenCL 1.2 / 2.0 ABI Declarations (Zero CL/cl.h)
 * ============================================================================ */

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
typedef cl_uint  cl_event_info;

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
#define CL_PLATFORM_VERSION 0x0901u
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
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035u
#define CL_DEVICE_OPENCL_C_VERSION    0x103Du

/* Device FP Config Bits */
#define CL_FP_DENORM           ((cl_device_fp_config)(1ULL << 0))
#define CL_FP_INF_NAN          ((cl_device_fp_config)(1ULL << 1))
#define CL_FP_ROUND_TO_NEAREST ((cl_device_fp_config)(1ULL << 2))
#define CL_FP_SOFT_FLOAT       ((cl_device_fp_config)(1ULL << 6))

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

typedef cl_program (CL_API_CALL *PFN_clCreateProgramWithBinary)(
    cl_context context, cl_uint num_devices, const cl_device_id* device_list,
    const size_t* lengths, const unsigned char** binaries,
    cl_int* binary_status, cl_int* errcode_ret);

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

typedef cl_int (CL_API_CALL *PFN_clGetEventInfo)(
    cl_event event, cl_event_info param_name, size_t param_value_size,
    void* param_value, size_t* param_value_size_ret);

typedef cl_int (CL_API_CALL *PFN_clReleaseEvent)(cl_event event);

#define CL_EVENT_COMMAND_EXECUTION_STATUS 0x11D3u
#define CL_COMPLETE                       0
#define NB_OCL_NVIDIA_VENDOR_ID           0x10DEu
#define CL_DEVICE_WAVEFRONT_WIDTH_AMD     0x4043u
#define CL_DEVICE_PCI_BUS_ID_NV           0x4008u
#define CL_DEVICE_PCI_SLOT_ID_NV          0x4009u
#define CL_DEVICE_PCI_DOMAIN_ID_NV        0x400Au

/* ============================================================================
 * Backend Constants & Internal State
 * ============================================================================ */

#define NB_OCL_KERNEL_NAME         "nbGravity_flat"
#define NB_OCL_STAGE_A_KERNEL_NAME "nbStageACanary"
#define NB_OCL_BUILD_OPTIONS_STD   "-cl-std=CL1.2"
#define NB_OCL_R5_ABI_VER          "r5-cl12-v1"
#define NB_OCL_LOCAL_SIZE          ((size_t)64u)
#define NB_OCL_MIN_BUF_BYTES       ((size_t)64u)
#define NB_OCL_AMD_VENDOR_ID       0x1002u

#define NB_OCL_FAULT_NONE              0
#define NB_OCL_FAULT_MAD               1
#define NB_OCL_FAULT_STAGE_A_BIT       2
#define NB_OCL_FAULT_STAGE_B_BIT       3
#define NB_OCL_FAULT_STAGE_C_STEP2_BIT 4
#define NB_OCL_FAULT_P2_SYNC_FAIL      5
#define NB_OCL_FAULT_P2_LATE_STATUS1   6
#define NB_OCL_FAULT_P2_LATE_STATUS2   7

typedef struct OclApi {
    NbDynLibHandle                         dll;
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
    PFN_clCreateProgramWithBinary          clCreateProgramWithBinary;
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
    PFN_clGetEventInfo                     clGetEventInfo;
    PFN_clReleaseEvent                     clReleaseEvent;
} OclApi;

typedef struct OclState {
    OclApi           api;
    int              ready;
    cl_platform_id   platform;
    cl_device_id     device;
    cl_uint          vendorId;
    cl_context       context;
    cl_command_queue queue;
    cl_program       program;
    cl_kernel        kernel;
    size_t           localSize;
    int              ilistCap;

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
    size_t           bodyTypeUploadedBytes;
    cl_mem           bufEps2;
    size_t           capEps2Bytes;
    size_t           eps2UploadedBytes;
    cl_mem           bufOutAcc4;
    size_t           capOutAcc4Bytes;

    /* Async gravity completion event & portable EMA high-res wait state */
    cl_event         pendingGravEvent;
    int              emaSleepEnabled;
    int              waitEmaInit;
    double           waitEmaMs;
    double           waitMadMs;
#if defined(_WIN32)
    HANDLE           hiResTimer;
    int              hiResTimerTried;
#endif

    /* r5 Full GPU-Resident Phase 2 OpenCL state */
    int              isAmd;
    char             devName[256];
    char             devVendor[128];
    char             driverVersion[128];
    int              p2Ready;
    cl_kernel        kLeapfrogPosVel;
    cl_kernel        kLeapfrogVel;
    cl_kernel        kExtAndLmcAdd;
    cl_kernel        kTreeBBoxInit;
    cl_kernel        kTreeLevelCount;
    cl_kernel        kTreeLevelCreateCells;
    cl_kernel        kTreeLevelCompact;
    cl_kernel        kTreeTailFinish;
    cl_kernel        kTreeBottomUpCofMQuad;
    cl_kernel        kTreeBottomUpCofMQuadRange;
    cl_kernel        kTreeTopDownFlatten;
    cl_kernel        kTreeTopDownFlattenRange;
    int              p2PrevMaxDepth;
    cl_mem           bufBodyVel4;
    size_t           capBodyVel4Bytes;
    cl_mem           bufPotParams;
    cl_mem           bufTreeCells;
    size_t           capTreeCells;
    cl_mem           bufTreeState;
    cl_mem           bufCellOctCount;
    cl_mem           bufCellOctLeaf;
    cl_mem           bufCellOctChild;
    cl_mem           bufActBodiesA;
    cl_mem           bufActBodiesB;
    cl_mem           bufActCellA;
    cl_mem           bufActCellB;
    cl_mem           bufBodyOct;
    size_t           capActBodies;

    /* Stage C (Cache: MISS 2-step live verification & deferred cache commit) */
    int              stageCPending;
    int              stageCStepsPassed;
    int              pendingCacheValid;
    int              faultMode;
    char             pendingCachePath[NB_OCL_PATH_MAX];
} OclState;

static OclState g_ocl;

/* ============================================================================
 * Minimal Self-Contained CUDA Driver API ABI (Zero CUDA SDK; Win nvcuda.dll / Linux libcuda.so.1)
 * Explicit _v2 symbols avoid CUDA 13 cuCtxCreate_v4 ABI breaks across drivers.
 * ============================================================================ */

typedef int      CUresult;
typedef int      CUdevice;
typedef uint64_t CUdeviceptr;
typedef struct CUctx_st*    CUcontext;
typedef struct CUmod_st*    CUmodule;
typedef struct CUfunc_st*   CUfunction;
typedef struct CUstream_st* CUstream;

#define CUDA_SUCCESS                               0
#define CUDA_ERROR_UNSUPPORTED_PTX_VERSION         222
#define CU_CTX_SCHED_AUTO                          0x00u
#define CU_CTX_SCHED_SPIN                          0x01u
#define CU_CTX_SCHED_YIELD                         0x02u
#define CU_CTX_SCHED_BLOCKING_SYNC                 0x04u
#define CU_STREAM_NON_BLOCKING                     0x01u
#define CU_DEVICE_ATTR_MAX_THREADS_PER_BLOCK       1
#define CU_DEVICE_ATTR_MULTIPROCESSOR_COUNT        16
#define CU_DEVICE_ATTR_INTEGRATED                  18
#define CU_DEVICE_ATTR_PCI_BUS_ID                  33
#define CU_DEVICE_ATTR_PCI_DEVICE_ID               34
#define CU_DEVICE_ATTR_PCI_DOMAIN_ID               50
#define CU_DEVICE_ATTR_COMPUTE_CAPABILITY_MAJOR    75
#define CU_DEVICE_ATTR_COMPUTE_CAPABILITY_MINOR    76
#define CU_FUNC_ATTR_SHARED_BYTES                  1
#define CU_FUNC_ATTR_NUM_REGS                      4
#define CU_FUNC_ATTR_CARVEOUT                      9
#define NB_CUDA_MAX_PINS                           6

typedef CUresult (CU_API_CALL *PFN_cuInit)(unsigned int Flags);
typedef CUresult (CU_API_CALL *PFN_cuDriverGetVersion)(int* driverVersion);
typedef CUresult (CU_API_CALL *PFN_cuDeviceGetCount)(int* count);
typedef CUresult (CU_API_CALL *PFN_cuDeviceGet)(CUdevice* device, int ordinal);
typedef CUresult (CU_API_CALL *PFN_cuDeviceGetName)(char* name, int len, CUdevice dev);
typedef CUresult (CU_API_CALL *PFN_cuDeviceGetAttribute)(int* pi, int attrib, CUdevice dev);
typedef CUresult (CU_API_CALL *PFN_cuDeviceTotalMem_v2)(size_t* bytes, CUdevice dev);
typedef CUresult (CU_API_CALL *PFN_cuCtxCreate_v2)(CUcontext* pctx, unsigned int flags, CUdevice dev);
typedef CUresult (CU_API_CALL *PFN_cuCtxDestroy_v2)(CUcontext ctx);
typedef CUresult (CU_API_CALL *PFN_cuCtxSetCurrent)(CUcontext ctx);
typedef CUresult (CU_API_CALL *PFN_cuStreamCreate)(CUstream* phStream, unsigned int Flags);
typedef CUresult (CU_API_CALL *PFN_cuStreamDestroy_v2)(CUstream hStream);
typedef CUresult (CU_API_CALL *PFN_cuStreamSynchronize)(CUstream hStream);
typedef CUresult (CU_API_CALL *PFN_cuStreamQuery)(CUstream hStream);
typedef CUresult (CU_API_CALL *PFN_cuModuleLoadData)(CUmodule* module, const void* image);
typedef CUresult (CU_API_CALL *PFN_cuModuleUnload)(CUmodule hmod);
typedef CUresult (CU_API_CALL *PFN_cuModuleGetFunction)(CUfunction* hfunc, CUmodule hmod, const char* name);
typedef CUresult (CU_API_CALL *PFN_cuMemAlloc_v2)(CUdeviceptr* dptr, size_t bytesize);
typedef CUresult (CU_API_CALL *PFN_cuMemFree_v2)(CUdeviceptr dptr);
typedef CUresult (CU_API_CALL *PFN_cuMemcpyHtoDAsync_v2)(CUdeviceptr dst, const void* src, size_t bytes, CUstream hStream);
typedef CUresult (CU_API_CALL *PFN_cuMemcpyDtoHAsync_v2)(void* dst, CUdeviceptr src, size_t bytes, CUstream hStream);
typedef CUresult (CU_API_CALL *PFN_cuLaunchKernel)(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, CUstream hStream, void** kernelParams, void** extra);
typedef CUresult (CU_API_CALL *PFN_cuGetErrorName)(CUresult error, const char** pStr);
typedef CUresult (CU_API_CALL *PFN_cuFuncGetAttribute)(int* pi, int attrib, CUfunction hfunc);
typedef CUresult (CU_API_CALL *PFN_cuFuncSetAttribute)(CUfunction hfunc, int attrib, int value);
typedef CUresult (CU_API_CALL *PFN_cuMemHostRegister_v2)(void* p, size_t bytesize, unsigned int Flags);
typedef CUresult (CU_API_CALL *PFN_cuMemHostUnregister)(void* p);

typedef struct CudaPinEntry {
    void*  ptr;
    size_t bytes;
    int    failed;
} CudaPinEntry;

typedef struct CudaState {
    NbDynLibHandle           dll;
    int                      ready;
    PFN_cuInit               cuInit;
    PFN_cuDriverGetVersion   cuDriverGetVersion;
    PFN_cuDeviceGetCount     cuDeviceGetCount;
    PFN_cuDeviceGet          cuDeviceGet;
    PFN_cuDeviceGetName      cuDeviceGetName;
    PFN_cuDeviceGetAttribute cuDeviceGetAttribute;
    PFN_cuDeviceTotalMem_v2  cuDeviceTotalMem_v2;
    PFN_cuCtxCreate_v2       cuCtxCreate_v2;
    PFN_cuCtxDestroy_v2      cuCtxDestroy_v2;
    PFN_cuCtxSetCurrent      cuCtxSetCurrent;
    PFN_cuStreamCreate       cuStreamCreate;
    PFN_cuStreamDestroy_v2   cuStreamDestroy_v2;
    PFN_cuStreamSynchronize  cuStreamSynchronize;
    PFN_cuStreamQuery        cuStreamQuery;
    PFN_cuModuleLoadData     cuModuleLoadData;
    PFN_cuModuleUnload       cuModuleUnload;
    PFN_cuModuleGetFunction  cuModuleGetFunction;
    PFN_cuMemAlloc_v2        cuMemAlloc_v2;
    PFN_cuMemFree_v2         cuMemFree_v2;
    PFN_cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync_v2;
    PFN_cuMemcpyDtoHAsync_v2 cuMemcpyDtoHAsync_v2;
    PFN_cuLaunchKernel       cuLaunchKernel;
    PFN_cuGetErrorName       cuGetErrorName;
    PFN_cuFuncGetAttribute   cuFuncGetAttribute;
    PFN_cuFuncSetAttribute   cuFuncSetAttribute;
    PFN_cuMemHostRegister_v2 cuMemHostRegister_v2;
    PFN_cuMemHostUnregister  cuMemHostUnregister;

    CUdevice     device;
    CUcontext    ctx;
    CUstream     stream;
    CUmodule     mod;
    CUfunction   func;
    unsigned     blockSize;
    int          pinEnabled;
    CudaPinEntry pins[NB_CUDA_MAX_PINS];

    CUdeviceptr  bufNodes;
    size_t       capNodesBytes;
    CUdeviceptr  bufQuads;
    size_t       capQuadsBytes;
    CUdeviceptr  bufDfsOrder;
    size_t       capDfsOrderBytes;
    CUdeviceptr  bufBodyPos4;
    size_t       capBodyPos4Bytes;
    CUdeviceptr  bufBodyType;
    size_t       capBodyTypeBytes;
    size_t       bodyTypeUploadedBytes;
    CUdeviceptr  bufEps2;
    size_t       capEps2Bytes;
    size_t       eps2UploadedBytes;
    CUdeviceptr  bufOutAcc4;
    size_t       capOutAcc4Bytes;

    /* r5 Full GPU-Resident Phase 2 CUDA state */
    int          p2Ready;
    int          p2Active;
    int          p2PrevMaxDepth;
    CUfunction   kLeapfrogPosVel;
    CUfunction   kLeapfrogVel;
    CUfunction   kExtAndLmcAdd;
    CUfunction   kTreeBBoxInit;
    CUfunction   kTreeLevelCount;
    CUfunction   kTreeLevelCreateCells;
    CUfunction   kTreeLevelCompact;
    CUfunction   kTreeTailFinish;
    CUfunction   kTreeBottomUpCofMQuad;
    CUfunction   kTreeBottomUpCofMQuadRange;
    CUfunction   kTreeTopDownFlatten;
    CUfunction   kTreeTopDownFlattenRange;
    CUdeviceptr  bufBodyVel4;
    size_t       capBodyVel4Bytes;
    CUdeviceptr  bufPotParams;
    CUdeviceptr  bufTreeState;
    CUdeviceptr  bufTreeCells;
    CUdeviceptr  bufCellOctCount;
    CUdeviceptr  bufCellOctLeaf;
    CUdeviceptr  bufCellOctChild;
    size_t       capTreeCells;
    CUdeviceptr  bufActBodiesA;
    CUdeviceptr  bufActBodiesB;
    CUdeviceptr  bufActCellA;
    CUdeviceptr  bufActCellB;
    CUdeviceptr  bufBodyOct;
    size_t       capActBodies;
    void*        pinnedTreeStateHost;
    int          pinnedTreeStateReg;
} CudaState;

static CudaState g_cuda;

#define NB_GPU_BACKEND_OCL   0
#define NB_GPU_BACKEND_CUDA  1

#define NB_GPU_PREF_AUTO     0
#define NB_GPU_PREF_OPENCL   1
#define NB_GPU_PREF_CUDA     2

typedef struct OclGpuCandidate {
    int            backend;          /* NB_GPU_BACKEND_OCL or NB_GPU_BACKEND_CUDA */
    int            cudaDevOrd;       /* >= 0 if CUDA device */
    int            ccMajor;
    int            ccMinor;
    int            hasOclFallback;   /* 1 if platform/device also hold matching OpenCL GPU */
    int            hasPciId;
    unsigned int   pciDomain;
    unsigned int   pciBus;
    unsigned int   pciDevice;
    cl_platform_id platform;
    cl_device_id   device;
    cl_uint        vendorId;
    cl_uint        computeUnits;
    cl_ulong       globalMemBytes;
    size_t         maxWorkGroupSize;
    int                 isAmd;
    int                 isDiscrete;
    int                 fp64Ok;
    cl_device_fp_config doubleFpConfig;
    cl_device_fp_config oclDoubleFpConfig;
    char                name[256];
    char                vendor[128];
    char                driverVersion[128];
    char                oclDriverVersion[128];
    char                platformName[128];
    char                platformVersion[128];
    char                oclPlatformName[128];
    char                oclPlatformVersion[128];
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
    NbDynLibHandle dll,
    const char*    name,
    void*          outFnPtr,
    size_t         outFnPtrSize,
    int            required)
{
#if defined(_WIN32)
    FARPROC sym = GetProcAddress(dll, name);
#else
    void* sym = dlsym(dll, name);
#endif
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

static int loadOpenClDll(OclApi* api, int verboseErrors)
{
#if defined(_WIN32)
    api->dll = LoadLibraryA("OpenCL.dll");
    if (!api->dll) {
        if (verboseErrors) {
            fprintf(stderr, "[nbody_ocl] Could not load OpenCL.dll (Win32 error %lu); falling back to CPU.\n",
                    (unsigned long)GetLastError());
        }
        return -1;
    }
#else
    api->dll = dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!api->dll) {
        api->dll = dlopen("libOpenCL.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!api->dll) {
        if (verboseErrors) {
            const char* dlErr = dlerror();
            fprintf(stderr, "[nbody_ocl] Could not load libOpenCL.so.1 (%s); falling back to CPU.\n",
                    dlErr ? dlErr : "unknown error");
        }
        return -1;
    }
#endif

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
    LOAD_REQ_SYM(api, clCreateProgramWithBinary);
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
    LOAD_OPT_SYM(api, clGetEventInfo);
    LOAD_OPT_SYM(api, clReleaseEvent);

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

static void queryPlatformString(
    const OclApi*    api,
    cl_platform_id   plat,
    cl_platform_info param,
    char*            buf,
    size_t           bufSize)
{
    size_t needed = 0;
    if (bufSize == 0) {
        return;
    }
    buf[0] = '\0';
    if (api->clGetPlatformInfo(plat, param, 0, NULL, &needed) != CL_SUCCESS || needed == 0) {
        return;
    }
    if (needed <= bufSize) {
        if (api->clGetPlatformInfo(plat, param, bufSize, buf, NULL) == CL_SUCCESS) {
            buf[bufSize - 1] = '\0';
        }
        return;
    }
    char* tmp = (char*)malloc(needed);
    if (!tmp) {
        return;
    }
    if (api->clGetPlatformInfo(plat, param, needed, tmp, NULL) == CL_SUCCESS) {
        memcpy(buf, tmp, bufSize - 1);
        buf[bufSize - 1] = '\0';
    }
    free(tmp);
}

static int parseOpenClVersionCode(const char* verStr)
{
    if (!verStr || verStr[0] == '\0') {
        return -1;
    }
    const char* p = verStr;
    while (*p != '\0' && !isdigit((unsigned char)*p)) {
        ++p;
    }
    if (*p == '\0') {
        return -1;
    }
    char* endMaj = NULL;
    long maj = strtol(p, &endMaj, 10);
    if (endMaj == p || *endMaj != '.' || maj < 0 || maj > 99) {
        return -1;
    }
    char* endMin = NULL;
    long min = strtol(endMaj + 1, &endMin, 10);
    if (endMin == endMaj + 1 || min < 0 || min > 99) {
        return -1;
    }
    return (int)(maj * 100L + min);
}

static int checkDeviceFp64(
    const OclApi*        api,
    cl_device_id         dev,
    cl_device_fp_config* outCfg,
    const char**         outFailReason)
{
    const cl_device_fp_config reqMask = CL_FP_DENORM | CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST;
    if (outCfg) {
        *outCfg = 0;
    }
    if (outFailReason) {
        *outFailReason = NULL;
    }

    char* exts = queryDeviceStringAlloc(api, dev, CL_DEVICE_EXTENSIONS);
    if (!exts) {
        if (outFailReason) *outFailReason = "CL_DEVICE_EXTENSIONS unavailable";
        return 0;
    }
    const int hasExt = hasExtensionToken(exts, "cl_khr_fp64");
    free(exts);
    if (!hasExt) {
        if (outFailReason) *outFailReason = "missing cl_khr_fp64";
        return 0;
    }

    cl_device_fp_config fp64Cfg = 0;
    cl_int err = api->clGetDeviceInfo(
        dev, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp64Cfg), &fp64Cfg, NULL);
    if (err != CL_SUCCESS || fp64Cfg == 0) {
        if (outFailReason) *outFailReason = "CL_DEVICE_DOUBLE_FP_CONFIG unavailable/zero";
        return 0;
    }
    if ((fp64Cfg & CL_FP_SOFT_FLOAT) != 0) {
        if (outFailReason) *outFailReason = "software-emulated FP64 (CL_FP_SOFT_FLOAT)";
        return 0;
    }
    if ((fp64Cfg & reqMask) != reqMask) {
        if (outFailReason) *outFailReason = "incomplete IEEE-754 FP64 config (requires DENORM|INF_NAN|ROUND_TO_NEAREST)";
        return 0;
    }

    if (outCfg) {
        *outCfg = fp64Cfg;
    }
    return 1;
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

#define NB_OCL_IGPU_POLICY_OFF   0
#define NB_OCL_IGPU_POLICY_ON    1
#define NB_OCL_IGPU_POLICY_AUTO  2
#define NB_OCL_MIN_AUTO_IGPU_CUS 4u

static int equalsAsciiCaseInsensitive(const char* a, const char* b)
{
    if (!a || !b) {
        return 0;
    }
    while (*a != '\0' && *b != '\0') {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return 0;
        }
        ++a;
        ++b;
    }
    return (*a == '\0' && *b == '\0');
}

static int parseAllowIgpuValue(const char* val, int* outPolicy)
{
    if (!val || val[0] == '\0' || !outPolicy) {
        return -1;
    }
    if (equalsAsciiCaseInsensitive(val, "auto")) {
        *outPolicy = NB_OCL_IGPU_POLICY_AUTO;
        return 0;
    }
    if (strcmp(val, "0") == 0 ||
        equalsAsciiCaseInsensitive(val, "off") ||
        equalsAsciiCaseInsensitive(val, "false") ||
        equalsAsciiCaseInsensitive(val, "no")) {
        *outPolicy = NB_OCL_IGPU_POLICY_OFF;
        return 0;
    }
    if (strcmp(val, "1") == 0 ||
        equalsAsciiCaseInsensitive(val, "on") ||
        equalsAsciiCaseInsensitive(val, "true") ||
        equalsAsciiCaseInsensitive(val, "yes")) {
        *outPolicy = NB_OCL_IGPU_POLICY_ON;
        return 0;
    }
    return -1;
}

static int isOclVerboseLogEnabled(void)
{
    const char* s = getenv("NBODY_OCL_STATS");
    const char* v = getenv("NBODY_OCL_VERIFY");
    const char* p = getenv("NBODY_OCL_PROFILE");
    return (s && s[0] != '\0' && strcmp(s, "0") != 0) ||
           (v && v[0] != '\0' && strcmp(v, "0") != 0) ||
           (p && p[0] != '\0' && strcmp(p, "0") != 0);
}

static int compareGpuCandidatesDesc(const OclGpuCandidate* a, const OclGpuCandidate* b)
{
    if (a->fp64Ok != b->fp64Ok) {
        return b->fp64Ok - a->fp64Ok;
    }
    if (a->isDiscrete != b->isDiscrete) {
        return b->isDiscrete - a->isDiscrete;
    }
    if (a->computeUnits != b->computeUnits) {
        return (b->computeUnits > a->computeUnits) ? 1 : -1;
    }
    if (a->isAmd != b->isAmd) {
        return b->isAmd - a->isAmd;
    }
    if (a->globalMemBytes != b->globalMemBytes) {
        return (b->globalMemBytes > a->globalMemBytes) ? 1 : -1;
    }
    return 0;
}

static int getGpuBackendPreference(void)
{
    const char* env = getenv("NBODY_GPU_BACKEND");
    if (env && env[0] != '\0') {
        if (equalsAsciiCaseInsensitive(env, "opencl") ||
            equalsAsciiCaseInsensitive(env, "ocl")) {
            return NB_GPU_PREF_OPENCL;
        }
        if (equalsAsciiCaseInsensitive(env, "cuda")) {
            return NB_GPU_PREF_CUDA;
        }
    }
    return NB_GPU_PREF_AUTO;
}

static const char* cudaErrName(CUresult r)
{
    const char* name = NULL;
    if (g_cuda.cuGetErrorName && g_cuda.cuGetErrorName(r, &name) == CUDA_SUCCESS && name) {
        return name;
    }
    return "CUDA_ERROR";
}

static int resolveWritableCacheDir(char* cacheDir, size_t cacheDirCap);

static void cudaEnsureCachePath(void)
{
    const char* cur = getenv("CUDA_CACHE_PATH");
    if (cur && cur[0] != '\0') {
        return;
    }
    char baseDir[NB_OCL_PATH_MAX];
    if (resolveWritableCacheDir(baseDir, sizeof(baseDir)) != 0) {
        return;
    }
    char nvDir[NB_OCL_PATH_MAX];
#if defined(_WIN32)
    int n = snprintf(nvDir, sizeof(nvDir), "%s\\nv_compute_cache", baseDir);
    if (n <= 0 || (size_t)n >= sizeof(nvDir)) {
        return;
    }
    if (!CreateDirectoryA(nvDir, NULL)) {
        DWORD e = GetLastError();
        if (e != ERROR_ALREADY_EXISTS) {
            return;
        }
    }
    (void)_putenv_s("CUDA_CACHE_PATH", nvDir);
#else
    int n = snprintf(nvDir, sizeof(nvDir), "%s/nv_compute_cache", baseDir);
    if (n <= 0 || (size_t)n >= sizeof(nvDir)) {
        return;
    }
    if (mkdir(nvDir, 0755) != 0 && errno != EEXIST) {
        return;
    }
    (void)setenv("CUDA_CACHE_PATH", nvDir, 0);
#endif
}

static void cudaReleaseRuntimeOnly(void)
{
    if (g_cuda.dll || g_cuda.ready) {
        if (g_cuda.stream && g_cuda.cuStreamSynchronize) {
            (void)g_cuda.cuStreamSynchronize(g_cuda.stream);
        }
        if (g_cuda.cuMemHostUnregister) {
            for (int pi = 0; pi < NB_CUDA_MAX_PINS; ++pi) {
                if (g_cuda.pins[pi].ptr) {
                    (void)g_cuda.cuMemHostUnregister(g_cuda.pins[pi].ptr);
                    g_cuda.pins[pi].ptr = NULL;
                    g_cuda.pins[pi].bytes = 0;
                }
            }
            if (g_cuda.pinnedTreeStateHost && g_cuda.pinnedTreeStateReg) {
                (void)g_cuda.cuMemHostUnregister(g_cuda.pinnedTreeStateHost);
                g_cuda.pinnedTreeStateReg = 0;
            }
        }
        if (g_cuda.pinnedTreeStateHost) {
#if defined(_WIN32)
            (void)VirtualFree(g_cuda.pinnedTreeStateHost, 0, MEM_RELEASE);
#else
            free(g_cuda.pinnedTreeStateHost);
#endif
            g_cuda.pinnedTreeStateHost = NULL;
        }
        if (g_cuda.cuMemFree_v2) {
            if (g_cuda.bufBodyOct)      { (void)g_cuda.cuMemFree_v2(g_cuda.bufBodyOct); }
            if (g_cuda.bufActCellB)     { (void)g_cuda.cuMemFree_v2(g_cuda.bufActCellB); }
            if (g_cuda.bufActCellA)     { (void)g_cuda.cuMemFree_v2(g_cuda.bufActCellA); }
            if (g_cuda.bufActBodiesB)   { (void)g_cuda.cuMemFree_v2(g_cuda.bufActBodiesB); }
            if (g_cuda.bufActBodiesA)   { (void)g_cuda.cuMemFree_v2(g_cuda.bufActBodiesA); }
            if (g_cuda.bufCellOctChild) { (void)g_cuda.cuMemFree_v2(g_cuda.bufCellOctChild); }
            if (g_cuda.bufCellOctLeaf)  { (void)g_cuda.cuMemFree_v2(g_cuda.bufCellOctLeaf); }
            if (g_cuda.bufCellOctCount) { (void)g_cuda.cuMemFree_v2(g_cuda.bufCellOctCount); }
            if (g_cuda.bufTreeCells)    { (void)g_cuda.cuMemFree_v2(g_cuda.bufTreeCells); }
            if (g_cuda.bufTreeState)    { (void)g_cuda.cuMemFree_v2(g_cuda.bufTreeState); }
            if (g_cuda.bufPotParams)    { (void)g_cuda.cuMemFree_v2(g_cuda.bufPotParams); }
            if (g_cuda.bufBodyVel4)     { (void)g_cuda.cuMemFree_v2(g_cuda.bufBodyVel4); }
            if (g_cuda.bufOutAcc4)      { (void)g_cuda.cuMemFree_v2(g_cuda.bufOutAcc4); }
            if (g_cuda.bufEps2)     { (void)g_cuda.cuMemFree_v2(g_cuda.bufEps2); }
            if (g_cuda.bufBodyType) { (void)g_cuda.cuMemFree_v2(g_cuda.bufBodyType); }
            if (g_cuda.bufBodyPos4) { (void)g_cuda.cuMemFree_v2(g_cuda.bufBodyPos4); }
            if (g_cuda.bufDfsOrder) { (void)g_cuda.cuMemFree_v2(g_cuda.bufDfsOrder); }
            if (g_cuda.bufQuads)    { (void)g_cuda.cuMemFree_v2(g_cuda.bufQuads); }
            if (g_cuda.bufNodes)    { (void)g_cuda.cuMemFree_v2(g_cuda.bufNodes); }
        }
        if (g_cuda.mod && g_cuda.cuModuleUnload) {
            (void)g_cuda.cuModuleUnload(g_cuda.mod);
        }
        if (g_cuda.stream && g_cuda.cuStreamDestroy_v2) {
            (void)g_cuda.cuStreamDestroy_v2(g_cuda.stream);
        }
        if (g_cuda.ctx && g_cuda.cuCtxDestroy_v2) {
            (void)g_cuda.cuCtxDestroy_v2(g_cuda.ctx);
        }
        if (g_cuda.dll) {
#if defined(_WIN32)
            (void)FreeLibrary(g_cuda.dll);
#else
            (void)dlclose(g_cuda.dll);
#endif
        }
        memset(&g_cuda, 0, sizeof(g_cuda));
    }
}

static int loadCudaDll(CudaState* cs, int verboseErrors)
{
    if (cs->dll) {
        return 0;
    }
#if defined(_WIN32)
    cs->dll = LoadLibraryA("nvcuda.dll");
    if (!cs->dll) {
        if (verboseErrors) {
            fprintf(stderr, "[nbody_cuda] Could not load nvcuda.dll (Win32 error %lu).\n",
                    (unsigned long)GetLastError());
        }
        return -1;
    }
#else
    cs->dll = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!cs->dll) {
        cs->dll = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!cs->dll) {
        if (verboseErrors) {
            const char* dlErr = dlerror();
            fprintf(stderr, "[nbody_cuda] Could not load libcuda.so.1 (%s).\n",
                    dlErr ? dlErr : "unknown error");
        }
        return -1;
    }
#endif

#define LOAD_CU_REQ(s) \
    do { \
        if (loadOclSymbol(cs->dll, #s, &cs->s, sizeof(cs->s), verboseErrors ? 1 : 0) != 0 || !cs->s) { \
            cudaReleaseRuntimeOnly(); \
            return -1; \
        } \
    } while (0)
#define LOAD_CU_OPT(s) \
    do { (void)loadOclSymbol(cs->dll, #s, &cs->s, sizeof(cs->s), 0); } while (0)

    LOAD_CU_REQ(cuInit);
    LOAD_CU_REQ(cuDeviceGetCount);
    LOAD_CU_REQ(cuDeviceGet);
    LOAD_CU_REQ(cuDeviceGetName);
    LOAD_CU_REQ(cuDeviceGetAttribute);
    LOAD_CU_REQ(cuDeviceTotalMem_v2);
    LOAD_CU_REQ(cuCtxCreate_v2);
    LOAD_CU_REQ(cuCtxDestroy_v2);
    LOAD_CU_OPT(cuCtxSetCurrent);
    LOAD_CU_REQ(cuStreamCreate);
    LOAD_CU_REQ(cuStreamDestroy_v2);
    LOAD_CU_REQ(cuStreamSynchronize);
    LOAD_CU_REQ(cuModuleLoadData);
    LOAD_CU_REQ(cuModuleUnload);
    LOAD_CU_REQ(cuModuleGetFunction);
    LOAD_CU_REQ(cuMemAlloc_v2);
    LOAD_CU_REQ(cuMemFree_v2);
    LOAD_CU_REQ(cuMemcpyHtoDAsync_v2);
    LOAD_CU_REQ(cuMemcpyDtoHAsync_v2);
    LOAD_CU_REQ(cuLaunchKernel);
    LOAD_CU_OPT(cuGetErrorName);
    LOAD_CU_OPT(cuDriverGetVersion);
    LOAD_CU_OPT(cuStreamQuery);
    LOAD_CU_OPT(cuFuncGetAttribute);
    LOAD_CU_OPT(cuFuncSetAttribute);
    LOAD_CU_OPT(cuMemHostRegister_v2);
    LOAD_CU_OPT(cuMemHostUnregister);
#undef LOAD_CU_REQ
#undef LOAD_CU_OPT
    return 0;
}

/*
 * Unified Multi-Vendor GPU Discovery (CUDA Driver API + OpenCL) with PCI Bus/Device ID Deduplication.
 * If explicitDevIdx >= 0: selects the explicitDevIdx-th policy-filtered sorted FP64 GPU
 *   (for slot pool: 0 = highest-ranked eligible GPU, 1 = second).
 * If explicitDevIdx < 0: checks NBODY_OCL_DEVICE (raw index, bypassing iGPU policy),
 *   else picks the highest-ranked policy-eligible FP64 GPU.
 */
typedef struct OclProbeSkipEntry {
    int     backend;
    cl_uint computeUnits;
    int     ccMajor;
    int     ccMinor;
    char    name[256];
    char    driverVersion[128];
    char    reason[256];
} OclProbeSkipEntry;

static int appendProbeSkipEntry(
    OclProbeSkipEntry** list,
    size_t*             count,
    size_t*             cap,
    int                 backend,
    const char*         name,
    const char*         driverVersion,
    cl_uint             computeUnits,
    int                 ccMajor,
    int                 ccMinor,
    const char*         reason)
{
    if (!list || !count || !cap) {
        return 0;
    }
    if (*count == *cap) {
        size_t newCap = (*cap == 0) ? 4u : (*cap * 2u);
        OclProbeSkipEntry* grown = (OclProbeSkipEntry*)realloc(*list, newCap * sizeof(*grown));
        if (!grown) {
            return -1;
        }
        *list = grown;
        *cap = newCap;
    }
    OclProbeSkipEntry* e = &(*list)[(*count)++];
    memset(e, 0, sizeof(*e));
    e->backend = backend;
    e->computeUnits = computeUnits;
    e->ccMajor = ccMajor;
    e->ccMinor = ccMinor;
    snprintf(e->name, sizeof(e->name), "%s", (name && name[0] != '\0') ? name : "<unknown>");
    snprintf(e->driverVersion, sizeof(e->driverVersion), "%s",
             (driverVersion && driverVersion[0] != '\0') ? driverVersion : "unknown");
    snprintf(e->reason, sizeof(e->reason), "%s",
             (reason && reason[0] != '\0') ? reason : "ineligible");
    return 0;
}

static int checkOclPlatformBlocklist(
    const char* platName,
    const char* platVer,
    int         allowRusticl,
    char*       outReason,
    size_t      outReasonCap)
{
    if (containsAsciiCaseInsensitive(platName, "clover") ||
        containsAsciiCaseInsensitive(platVer, "clover")) {
        snprintf(outReason, outReasonCap, "Mesa Clover blocklisted");
        return 1;
    }
    if (!allowRusticl && containsAsciiCaseInsensitive(platName, "rusticl")) {
        snprintf(outReason, outReasonCap,
                 "Mesa rusticl blocklisted (set NBODY_OCL_ALLOW_RUSTICL=1 to override)");
        return 1;
    }
    if (containsAsciiCaseInsensitive(platName, "openclon12") ||
        containsAsciiCaseInsensitive(platName, "d3d12") ||
        containsAsciiCaseInsensitive(platVer, "openclon12") ||
        containsAsciiCaseInsensitive(platVer, "d3d12")) {
        snprintf(outReason, outReasonCap, "OpenCLOn12/D3D12 blocklisted");
        return 1;
    }
    if (containsAsciiCaseInsensitive(platVer, "beignet") ||
        containsAsciiCaseInsensitive(platName, "beignet") ||
        containsAsciiCaseInsensitive(platName, "intel gen ocl")) {
        snprintf(outReason, outReasonCap, "Intel Beignet blocklisted");
        return 1;
    }
    if (containsAsciiCaseInsensitive(platName, "apple")) {
        snprintf(outReason, outReasonCap, "Apple OpenCL blocklisted");
        return 1;
    }
    return 0;
}

static int checkOclDeviceEligibility(
    const OclApi*    api,
    cl_device_id     dev,
    const char*      platName,
    OclGpuCandidate* cand,
    int              minDevVer,
    int              allowLegacy12,
    int              allowNonLc,
    char*            outReason,
    size_t           outReasonCap)
{
    char devVerStr[128];
    char devCVerStr[128];
    queryDeviceString(api, dev, CL_DEVICE_VERSION, devVerStr, sizeof(devVerStr));
    queryDeviceString(api, dev, CL_DEVICE_OPENCL_C_VERSION, devCVerStr, sizeof(devCVerStr));

    if (containsAsciiCaseInsensitive(devVerStr, "d3d12") ||
        containsAsciiCaseInsensitive(devVerStr, "openclon12")) {
        snprintf(outReason, outReasonCap, "OpenCLOn12/D3D12 device version");
        return -1;
    }

    const int devCVer = parseOpenClVersionCode(devCVerStr);
    if (devCVer < 102) {
        snprintf(outReason, outReasonCap, "CL_DEVICE_OPENCL_C_VERSION \"%s\" < 1.2", devCVerStr);
        return -1;
    }

    const int devVer = parseOpenClVersionCode(devVerStr);
    if (devVer < minDevVer) {
        snprintf(outReason, outReasonCap, "CL_DEVICE_VERSION \"%s\" < %s%s",
                 devVerStr, allowLegacy12 ? "1.2" : "2.0",
                 allowLegacy12 ? "" : " (set NBODY_OCL_ALLOW_LEGACY_12=1 to opt in)");
        return -1;
    }

    const int isAmdPlatform = containsAsciiCaseInsensitive(platName, "AMD");
    if (isAmdPlatform && !allowNonLc) {
        const int hasLc = containsAsciiCaseInsensitive(cand->driverVersion, ",lc)") ||
                          containsAsciiCaseInsensitive(cand->driverVersion, ", lc)");
        const int isLegacyAmd = containsAsciiCaseInsensitive(cand->driverVersion, "hsail") ||
                                containsAsciiCaseInsensitive(cand->driverVersion, "(cal)") ||
                                containsAsciiCaseInsensitive(cand->driverVersion, ",cal)") ||
                                containsAsciiCaseInsensitive(cand->driverVersion, "(vm)") ||
                                containsAsciiCaseInsensitive(cand->driverVersion, ",vm)");
        if (isLegacyAmd || !hasLc) {
            snprintf(outReason, outReasonCap,
                     "AMD non-LC backend (HSAIL/CAL/VM or missing ',LC)'; set NBODY_OCL_ALLOW_NON_LC=1 or NBODY_OCL_ALLOW_LEGACY_12=1 to opt in)");
            return -1;
        }
    }

    const char* fp64FailReason = NULL;
    cand->fp64Ok = checkDeviceFp64(api, dev, &cand->doubleFpConfig, &fp64FailReason);
    if (!cand->fp64Ok) {
        snprintf(outReason, outReasonCap, "%s",
                 fp64FailReason ? fp64FailReason : "FP64 unsupported");
        return -1;
    }

    if (cand->maxWorkGroupSize < NB_OCL_LOCAL_SIZE) {
        snprintf(outReason, outReasonCap, "max work-group size %" PRIu64 " < %" PRIu64,
                 (uint64_t)cand->maxWorkGroupSize, (uint64_t)NB_OCL_LOCAL_SIZE);
        return -1;
    }

    return 0;
}

static int findMatchingCudaCandidate(
    const OclGpuCandidate* gpus,
    size_t                 nGpus,
    const OclGpuCandidate* cand)
{
    for (size_t k = 0; k < nGpus; ++k) {
        if (gpus[k].backend != NB_GPU_BACKEND_CUDA) {
            continue;
        }
        /* Ignore zeroed PCI BDF (0000:00:00.0) reported by WSL2/virtualized drivers. */
        if (gpus[k].hasPciId && cand->hasPciId &&
            (gpus[k].pciDomain | gpus[k].pciBus | gpus[k].pciDevice) != 0u &&
            (cand->pciDomain | cand->pciBus | cand->pciDevice) != 0u) {
            if (gpus[k].pciDomain == cand->pciDomain &&
                gpus[k].pciBus == cand->pciBus &&
                gpus[k].pciDevice == cand->pciDevice) {
                return (int)k;
            }
        } else if (!gpus[k].hasOclFallback &&
                   strcmp(gpus[k].name, cand->name) == 0 &&
                   gpus[k].globalMemBytes == cand->globalMemBytes) {
            return (int)k;
        }
    }
    return -1;
}

static int enumerateGpuDevices(
    const OclApi*       api,
    int                 allowIgpuPolicy,
    int                 backendPref,
    int                 cudaAvail,
    int                 oclAvail,
    int                 verboseSkipLogs,
    OclGpuCandidate**   outEligible,
    size_t*             outNEligible,
    OclGpuCandidate**   outAllRaw,
    size_t*             outNAllRaw,
    OclProbeSkipEntry** outSkipped,
    size_t*             outNSkipped)
{
    OclGpuCandidate* gpus = NULL;
    size_t nGpus = 0;
    size_t capGpus = 0;
    OclProbeSkipEntry* skipped = NULL;
    size_t nSkipped = 0;
    size_t capSkipped = 0;

    *outEligible = NULL;
    *outNEligible = 0;
    if (outAllRaw) { *outAllRaw = NULL; }
    if (outNAllRaw) { *outNAllRaw = 0; }
    if (outSkipped) { *outSkipped = NULL; }
    if (outNSkipped) { *outNSkipped = 0; }

    /* Phase 1: Enumerate NVIDIA GPUs via dynamic CUDA Driver API (nvcuda.dll / libcuda.so.1) */
    if (cudaAvail && backendPref != NB_GPU_PREF_OPENCL) {
        int nCuda = 0;
        if (g_cuda.cuDeviceGetCount(&nCuda) == CUDA_SUCCESS && nCuda > 0) {
            int drvVer = 0;
            if (g_cuda.cuDriverGetVersion) {
                (void)g_cuda.cuDriverGetVersion(&drvVer);
            }
            for (int d = 0; d < nCuda; ++d) {
                CUdevice dev = 0;
                if (g_cuda.cuDeviceGet(&dev, d) != CUDA_SUCCESS) {
                    continue;
                }
                int ccMaj = 0, ccMin = 0, smCount = 0, integrated = 0, maxThreads = 1024;
                (void)g_cuda.cuDeviceGetAttribute(&ccMaj, CU_DEVICE_ATTR_COMPUTE_CAPABILITY_MAJOR, dev);
                (void)g_cuda.cuDeviceGetAttribute(&ccMin, CU_DEVICE_ATTR_COMPUTE_CAPABILITY_MINOR, dev);
                (void)g_cuda.cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTR_MULTIPROCESSOR_COUNT, dev);
                (void)g_cuda.cuDeviceGetAttribute(&integrated, CU_DEVICE_ATTR_INTEGRATED, dev);
                (void)g_cuda.cuDeviceGetAttribute(&maxThreads, CU_DEVICE_ATTR_MAX_THREADS_PER_BLOCK, dev);

                char devName[256];
                char drvBuf[128];
                memset(devName, 0, sizeof(devName));
                (void)g_cuda.cuDeviceGetName(devName, (int)sizeof(devName) - 1, dev);
                if (drvVer > 0) {
                    snprintf(drvBuf, sizeof(drvBuf), "CUDA %d.%d", drvVer / 1000, (drvVer % 1000) / 10);
                } else {
                    snprintf(drvBuf, sizeof(drvBuf), "CUDA");
                }

                /* Embedded PTX targets sm_61 (Pascal+) and sm_75 (Turing+). Pre-Pascal (CC < 6.0) skips straight to OpenCL. */
                if (ccMaj < 6) {
                    if (outSkipped && (backendPref == NB_GPU_PREF_CUDA || !oclAvail)) {
                        char reason[192];
                        snprintf(reason, sizeof(reason),
                                 "CC %d.%d < 6.0 (pre-Pascal skips sm_61 PTX; no OpenCL fallback)", ccMaj, ccMin);
                        (void)appendProbeSkipEntry(&skipped, &nSkipped, &capSkipped, NB_GPU_BACKEND_CUDA,
                                                   devName, drvBuf,
                                                   (smCount > 0) ? (cl_uint)smCount : 0u, ccMaj, ccMin, reason);
                    }
                    continue;
                }

                if (nGpus == capGpus) {
                    size_t newCap = (capGpus == 0) ? 4u : capGpus * 2u;
                    OclGpuCandidate* grown = (OclGpuCandidate*)realloc(gpus, newCap * sizeof(*grown));
                    if (!grown) {
                        free(gpus);
                        free(skipped);
                        return -1;
                    }
                    gpus = grown;
                    capGpus = newCap;
                }

                OclGpuCandidate* c = &gpus[nGpus++];
                memset(c, 0, sizeof(*c));
                c->backend = NB_GPU_BACKEND_CUDA;
                c->cudaDevOrd = d;
                c->ccMajor = ccMaj;
                c->ccMinor = ccMin;
                c->vendorId = NB_OCL_NVIDIA_VENDOR_ID;
                c->computeUnits = (smCount > 0) ? (cl_uint)smCount : 1u;
                c->maxWorkGroupSize = (maxThreads > 0) ? (size_t)maxThreads : 1024u;
                c->isAmd = 0;
                c->isDiscrete = (integrated == 0) ? 1 : 0;
                c->fp64Ok = 1;

                size_t totalMem = 0;
                if (g_cuda.cuDeviceTotalMem_v2(&totalMem, dev) == CUDA_SUCCESS) {
                    c->globalMemBytes = (cl_ulong)totalMem;
                }
                snprintf(c->name, sizeof(c->name), "%s", devName);
                snprintf(c->vendor, sizeof(c->vendor), "NVIDIA Corporation");
                snprintf(c->driverVersion, sizeof(c->driverVersion), "%s", drvBuf);

                int pciBus = -1, pciDev = -1, pciDom = 0;
                if (g_cuda.cuDeviceGetAttribute(&pciBus, CU_DEVICE_ATTR_PCI_BUS_ID, dev) == CUDA_SUCCESS &&
                    g_cuda.cuDeviceGetAttribute(&pciDev, CU_DEVICE_ATTR_PCI_DEVICE_ID, dev) == CUDA_SUCCESS &&
                    pciBus >= 0 && pciDev >= 0) {
                    (void)g_cuda.cuDeviceGetAttribute(&pciDom, CU_DEVICE_ATTR_PCI_DOMAIN_ID, dev);
                    unsigned int uDom = (pciDom >= 0) ? (unsigned int)pciDom : 0u;
                    unsigned int uBus = (unsigned int)pciBus;
                    unsigned int uDev = (unsigned int)pciDev;
                    /* Ignore zeroed PCI BDF (0000:00:00.0) under WSL2/virtualized GPUs. */
                    if ((uDom | uBus | uDev) != 0u) {
                        c->hasPciId = 1;
                        c->pciDomain = uDom;
                        c->pciBus = uBus;
                        c->pciDevice = uDev;
                    }
                }
            }
        }
    }

    /* Phase 2: Enumerate OpenCL GPUs (AMD/Intel, plus NVIDIA fallback/dedup) */
    if (oclAvail && backendPref != NB_GPU_PREF_CUDA) {
        cl_uint nPlatforms = 0;
        cl_int err = api->clGetPlatformIDs(0, NULL, &nPlatforms);
        if (err == CL_SUCCESS && nPlatforms > 0) {
            cl_platform_id* platforms = (cl_platform_id*)calloc(nPlatforms, sizeof(*platforms));
            if (!platforms) {
                free(gpus);
                free(skipped);
                return -1;
            }
            if (api->clGetPlatformIDs(nPlatforms, platforms, NULL) == CL_SUCCESS) {
                const char* envRusticl = getenv("NBODY_OCL_ALLOW_RUSTICL");
                const int allowRusticl = (envRusticl && envRusticl[0] != '\0' && strcmp(envRusticl, "0") != 0);
                const char* envLegacy12 = getenv("NBODY_OCL_ALLOW_LEGACY_12");
                const int allowLegacy12 = (envLegacy12 && envLegacy12[0] != '\0' && strcmp(envLegacy12, "0") != 0);
                const char* envNonLc = getenv("NBODY_OCL_ALLOW_NON_LC");
                const int allowNonLc = allowLegacy12 || (envNonLc && envNonLc[0] != '\0' && strcmp(envNonLc, "0") != 0);
                const int minDevVer = allowLegacy12 ? 102 : 200;

                for (cl_uint p = 0; p < nPlatforms; ++p) {
                    char platName[128];
                    char platVer[128];
                    char blockReason[192];
                    queryPlatformString(api, platforms[p], CL_PLATFORM_NAME, platName, sizeof(platName));
                    queryPlatformString(api, platforms[p], CL_PLATFORM_VERSION, platVer, sizeof(platVer));

                    if (checkOclPlatformBlocklist(platName, platVer, allowRusticl,
                                                  blockReason, sizeof(blockReason))) {
                        if (verboseSkipLogs) {
                            fprintf(stderr,
                                    "[nbody_ocl] Skipping OpenCL platform \"%s\" (%s): %s.\n",
                                    platName, platVer, blockReason);
                        }
                        if (outSkipped) {
                            cl_uint nBlkDevs = 0;
                            if (api->clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, 0, NULL, &nBlkDevs) == CL_SUCCESS &&
                                nBlkDevs > 0) {
                                cl_device_id* blkDevs = (cl_device_id*)calloc(nBlkDevs, sizeof(*blkDevs));
                                if (blkDevs && api->clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU,
                                                                   nBlkDevs, blkDevs, NULL) == CL_SUCCESS) {
                                    for (cl_uint bd = 0; bd < nBlkDevs; ++bd) {
                                        char bName[256], bDrv[128];
                                        cl_uint bCus = 0;
                                        queryDeviceString(api, blkDevs[bd], CL_DEVICE_NAME, bName, sizeof(bName));
                                        queryDeviceString(api, blkDevs[bd], CL_DRIVER_VERSION, bDrv, sizeof(bDrv));
                                        (void)api->clGetDeviceInfo(blkDevs[bd], CL_DEVICE_MAX_COMPUTE_UNITS,
                                                                   sizeof(bCus), &bCus, NULL);
                                        (void)appendProbeSkipEntry(&skipped, &nSkipped, &capSkipped,
                                                                   NB_GPU_BACKEND_OCL, bName, bDrv, bCus, 0, 0, blockReason);
                                    }
                                }
                                free(blkDevs);
                            }
                        }
                        continue;
                    }

                    cl_uint nDevs = 0;
                    err = api->clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, 0, NULL, &nDevs);
                    if (err != CL_SUCCESS || nDevs == 0) {
                        continue;
                    }

                    cl_device_id* devs = (cl_device_id*)calloc(nDevs, sizeof(*devs));
                    if (!devs) {
                        free(gpus);
                        free(skipped);
                        free(platforms);
                        return -1;
                    }
                    if (api->clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, nDevs, devs, NULL) != CL_SUCCESS) {
                        free(devs);
                        continue;
                    }

                    for (cl_uint d = 0; d < nDevs; ++d) {
                        OclGpuCandidate cand;
                        memset(&cand, 0, sizeof(cand));
                        cand.backend = NB_GPU_BACKEND_OCL;
                        cand.cudaDevOrd = -1;
                        cand.platform = platforms[p];
                        cand.device = devs[d];
                        snprintf(cand.platformName, sizeof(cand.platformName), "%s", platName);
                        snprintf(cand.platformVersion, sizeof(cand.platformVersion), "%s", platVer);

                        (void)api->clGetDeviceInfo(devs[d], CL_DEVICE_VENDOR_ID,
                                                   sizeof(cand.vendorId), &cand.vendorId, NULL);
                        (void)api->clGetDeviceInfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS,
                                                   sizeof(cand.computeUnits), &cand.computeUnits, NULL);
                        (void)api->clGetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE,
                                                   sizeof(cand.globalMemBytes), &cand.globalMemBytes, NULL);
                        (void)api->clGetDeviceInfo(devs[d], CL_DEVICE_MAX_WORK_GROUP_SIZE,
                                                   sizeof(cand.maxWorkGroupSize), &cand.maxWorkGroupSize, NULL);

                        queryDeviceString(api, devs[d], CL_DEVICE_NAME, cand.name, sizeof(cand.name));
                        queryDeviceString(api, devs[d], CL_DEVICE_VENDOR, cand.vendor, sizeof(cand.vendor));
                        queryDeviceString(api, devs[d], CL_DRIVER_VERSION,
                                          cand.driverVersion, sizeof(cand.driverVersion));

                        cand.isAmd = (cand.vendorId == NB_OCL_AMD_VENDOR_ID) ||
                                     containsAsciiCaseInsensitive(cand.vendor, "AMD") ||
                                     containsAsciiCaseInsensitive(cand.vendor, "Advanced Micro Devices");

                        cl_bool unifiedMem = CL_FALSE;
                        if (api->clGetDeviceInfo(devs[d], CL_DEVICE_HOST_UNIFIED_MEMORY,
                                                 sizeof(unifiedMem), &unifiedMem, NULL) == CL_SUCCESS &&
                            unifiedMem == CL_TRUE) {
                            cand.isDiscrete = 0;
                        } else {
                            cand.isDiscrete = 1;
                        }

                        if (cand.vendorId == NB_OCL_NVIDIA_VENDOR_ID) {
                            cl_uint nvBus = 0, nvSlot = 0, nvDom = 0;
                            if (api->clGetDeviceInfo(devs[d], CL_DEVICE_PCI_BUS_ID_NV,
                                                     sizeof(nvBus), &nvBus, NULL) == CL_SUCCESS &&
                                api->clGetDeviceInfo(devs[d], CL_DEVICE_PCI_SLOT_ID_NV,
                                                     sizeof(nvSlot), &nvSlot, NULL) == CL_SUCCESS) {
                                (void)api->clGetDeviceInfo(devs[d], CL_DEVICE_PCI_DOMAIN_ID_NV,
                                                           sizeof(nvDom), &nvDom, NULL);
                                /* Ignore zeroed PCI BDF (0000:00:00.0) under WSL2/virtualized GPUs. */
                                if (((unsigned int)nvDom | (unsigned int)nvBus | (unsigned int)nvSlot) != 0u) {
                                    cand.hasPciId = 1;
                                    cand.pciDomain = (unsigned int)nvDom;
                                    cand.pciBus = (unsigned int)nvBus;
                                    cand.pciDevice = (unsigned int)nvSlot;
                                }
                            }
                        }

                        char skipReason[256];
                        if (checkOclDeviceEligibility(api, devs[d], platName, &cand,
                                                      minDevVer, allowLegacy12, allowNonLc,
                                                      skipReason, sizeof(skipReason)) != 0) {
                            const int dupCuda = (cand.vendorId == NB_OCL_NVIDIA_VENDOR_ID)
                                                    ? findMatchingCudaCandidate(gpus, nGpus, &cand)
                                                    : -1;
                            if (verboseSkipLogs) {
                                fprintf(stderr, "[nbody_ocl] Skipping OpenCL GPU \"%s\" (%s): %s.\n",
                                        cand.name, cand.driverVersion, skipReason);
                            }
                            if (outSkipped && dupCuda < 0) {
                                (void)appendProbeSkipEntry(&skipped, &nSkipped, &capSkipped,
                                                           NB_GPU_BACKEND_OCL, cand.name, cand.driverVersion,
                                                           cand.computeUnits, 0, 0, skipReason);
                            }
                            continue;
                        }

                        /* Deduplicate NVIDIA GPUs already discovered via CUDA using PCI BDF (or name+VRAM). */
                        if (cand.vendorId == NB_OCL_NVIDIA_VENDOR_ID) {
                            const int matchedCuda = findMatchingCudaCandidate(gpus, nGpus, &cand);
                            if (matchedCuda >= 0) {
                                if (cand.fp64Ok) {
                                    gpus[matchedCuda].platform = cand.platform;
                                    gpus[matchedCuda].device = cand.device;
                                    gpus[matchedCuda].hasOclFallback = 1;
                                    gpus[matchedCuda].oclDoubleFpConfig = cand.doubleFpConfig;
                                    snprintf(gpus[matchedCuda].oclDriverVersion,
                                             sizeof(gpus[matchedCuda].oclDriverVersion),
                                             "%s", cand.driverVersion);
                                    snprintf(gpus[matchedCuda].oclPlatformName,
                                             sizeof(gpus[matchedCuda].oclPlatformName),
                                             "%s", cand.platformName);
                                    snprintf(gpus[matchedCuda].oclPlatformVersion,
                                             sizeof(gpus[matchedCuda].oclPlatformVersion),
                                             "%s", cand.platformVersion);
                                }
                                continue;
                            }
                        }

                        if (nGpus == capGpus) {
                            size_t newCap = (capGpus == 0) ? 4u : capGpus * 2u;
                            OclGpuCandidate* grown = (OclGpuCandidate*)realloc(
                                gpus, newCap * sizeof(*grown));
                            if (!grown) {
                                free(devs);
                                free(gpus);
                                free(skipped);
                                free(platforms);
                                return -1;
                            }
                            gpus = grown;
                            capGpus = newCap;
                        }
                        gpus[nGpus++] = cand;
                    }

                    free(devs);
                }
            }
            free(platforms);
        }
    }

    if (outAllRaw && outNAllRaw && nGpus > 0) {
        OclGpuCandidate* rawCopy = (OclGpuCandidate*)malloc(nGpus * sizeof(*rawCopy));
        if (!rawCopy) {
            free(gpus);
            free(skipped);
            return -1;
        }
        memcpy(rawCopy, gpus, nGpus * sizeof(*rawCopy));
        *outAllRaw = rawCopy;
        *outNAllRaw = nGpus;
    }

    /*
     * Vendor-agnostic integrated GPU policy (CL_DEVICE_HOST_UNIFIED_MEMORY + CL_DEVICE_MAX_COMPUTE_UNITS):
     *   allow_igpu=0    : exclude all integrated GPUs.
     *   allow_igpu=auto : exclude integrated GPUs if any discrete FP64 GPU exists;
     *                     otherwise keep integrated FP64 GPUs with >= 4 CUs.
     *   allow_igpu=1    : keep all FP64 integrated GPUs ranked after discrete GPUs.
     */
    int hasDiscreteFp64 = 0;
    for (size_t i = 0; i < nGpus; ++i) {
        if (gpus[i].fp64Ok && gpus[i].isDiscrete) {
            hasDiscreteFp64 = 1;
            break;
        }
    }

    static int s_loggedIgpuSkip = 0;
    const int logSkip = verboseSkipLogs && isOclVerboseLogEnabled() && !s_loggedIgpuSkip;
    int didLogSkip = 0;

    size_t nEligible = 0;
    for (size_t i = 0; i < nGpus; ++i) {
        if (!gpus[i].fp64Ok) {
            continue;
        }
        const int isIntegrated = (gpus[i].isDiscrete == 0);
        if (isIntegrated) {
            const char* igpuReason = NULL;
            char igpuBuf[128];
            if (allowIgpuPolicy == NB_OCL_IGPU_POLICY_OFF) {
                igpuReason = "allow_igpu=0";
            } else if (allowIgpuPolicy == NB_OCL_IGPU_POLICY_AUTO) {
                if (hasDiscreteFp64) {
                    igpuReason = "discrete FP64 GPU present (allow_igpu=auto)";
                } else if (gpus[i].computeUnits < NB_OCL_MIN_AUTO_IGPU_CUS) {
                    snprintf(igpuBuf, sizeof(igpuBuf), "below min_igpu_cus=%u (allow_igpu=auto)",
                             (unsigned)NB_OCL_MIN_AUTO_IGPU_CUS);
                    igpuReason = igpuBuf;
                }
            }
            if (igpuReason) {
                if (logSkip) {
                    fprintf(stderr,
                            "[nbody_ocl] Skipping integrated FP64 GPU \"%s\" (%u CUs): %s.\n",
                            gpus[i].name, (unsigned)gpus[i].computeUnits, igpuReason);
                    didLogSkip = 1;
                }
                if (outSkipped) {
                    (void)appendProbeSkipEntry(&skipped, &nSkipped, &capSkipped,
                                               gpus[i].backend, gpus[i].name, gpus[i].driverVersion,
                                               gpus[i].computeUnits, gpus[i].ccMajor, gpus[i].ccMinor, igpuReason);
                }
                continue;
            }
        }
        gpus[nEligible++] = gpus[i];
    }
    if (didLogSkip) {
        s_loggedIgpuSkip = 1;
    }

    /* Sort eligible FP64 GPUs: discrete first, then highest CUs, then AMD tie-break, then VRAM. */
    for (size_t i = 0; i < nEligible; ++i) {
        for (size_t j = i + 1; j < nEligible; ++j) {
            if (compareGpuCandidatesDesc(&gpus[j], &gpus[i]) < 0) {
                OclGpuCandidate tmp = gpus[i];
                gpus[i] = gpus[j];
                gpus[j] = tmp;
            }
        }
    }

    if (nEligible > 0) {
        *outEligible = gpus;
        *outNEligible = nEligible;
    } else {
        free(gpus);
    }
    if (outSkipped && outNSkipped) {
        *outSkipped = skipped;
        *outNSkipped = nSkipped;
    } else {
        free(skipped);
    }
    return 0;
}

static int selectGpuDeviceEx(
    const OclApi*    api,
    int              explicitDevIdx,
    int              allowIgpuPolicy,
    int              backendPref,
    int              cudaAvail,
    int              oclAvail,
    OclGpuCandidate* outChosen)
{
    OclGpuCandidate* eligible = NULL;
    size_t nEligible = 0;
    OclGpuCandidate* raw = NULL;
    size_t nRaw = 0;

    if (enumerateGpuDevices(api, allowIgpuPolicy, backendPref, cudaAvail, oclAvail, 1,
                            &eligible, &nEligible, &raw, &nRaw, NULL, NULL) != 0) {
        return -1;
    }

    if (nRaw == 0) {
        fprintf(stderr, "[nbody_ocl] No eligible CUDA or OpenCL GPU devices found.\n");
        free(eligible);
        free(raw);
        return -1;
    }

    /* Manual NBODY_OCL_DEVICE=<idx> override bypasses iGPU policy so testers can force any FP64 GPU. */
    if (explicitDevIdx < 0) {
        const char* envDev = getenv("NBODY_OCL_DEVICE");
        if (envDev && envDev[0] != '\0') {
            int reqIdx = -1;
            if (parseNonNegInt(envDev, &reqIdx) != 0 || (size_t)reqIdx >= nRaw) {
                fprintf(stderr,
                        "[nbody_ocl] Invalid NBODY_OCL_DEVICE=\"%s\" (available GPU count: %" PRIu64 ").\n",
                        envDev, (uint64_t)nRaw);
                free(eligible);
                free(raw);
                return -1;
            }
            if (!raw[reqIdx].fp64Ok) {
                fprintf(stderr,
                        "[nbody_ocl] GPU #%d (%s) lacks required IEEE-754 FP64 support "
                        "(cl_khr_fp64 + ROUND_TO_NEAREST + INF_NAN).\n",
                        reqIdx, raw[reqIdx].name);
                free(eligible);
                free(raw);
                return -1;
            }
            *outChosen = raw[reqIdx];
            free(eligible);
            free(raw);
            return 0;
        }
    }

    free(raw);

    if (nEligible == 0) {
        if (explicitDevIdx < 0) {
            fprintf(stderr,
                    "[nbody_ocl] No eligible OpenCL GPU with IEEE-754 FP64 support "
                    "(cl_khr_fp64 + ROUND_TO_NEAREST + INF_NAN) found.\n");
        }
        free(eligible);
        return -1;
    }

    if (explicitDevIdx >= 0) {
        if ((size_t)explicitDevIdx < nEligible) {
            *outChosen = eligible[explicitDevIdx];
            free(eligible);
            return 0;
        }
        free(eligible);
        return -1;
    }

    *outChosen = eligible[0];
    free(eligible);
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

static uint64_t fnv1a64UpdateBytes(uint64_t h, const void* data, size_t len)
{
    if (!data || len == 0) return h;
    const unsigned char* p = (const unsigned char*)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a64Update(uint64_t h, const char* s)
{
    if (!s) return h;
    for (const unsigned char* p = (const unsigned char*)s; *p != '\0'; ++p) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a64UpdateField(uint64_t h, const char* s)
{
    const unsigned char sep = 0x1Fu;
    h = fnv1a64Update(h, s ? s : "");
    return fnv1a64UpdateBytes(h, &sep, 1u);
}

static uint64_t fnv1a64(const char* s)
{
    return fnv1a64Update(14695981039346656037ULL, s);
}

/*
 * Query loaded OpenCL ICD shared-library file size & modification timestamp
 * strictly via KERNEL32 on Win32 and dladdr+stat (libc) on Linux (0 new imports).
 */
static void queryLoadedOclIcdStamp(const OclApi* api, uint64_t* outSize, uint64_t* outMtime)
{
    *outSize  = 0ULL;
    *outMtime = 0ULL;
    if (!api) {
        return;
    }
#if defined(_WIN32)
    HMODULE hMod = NULL;
    if (api->clGetPlatformIDs) {
        uintptr_t fnAddr = 0;
        memcpy(&fnAddr, &api->clGetPlatformIDs, sizeof(fnAddr));
        if (!GetModuleHandleExA(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                (LPCSTR)fnAddr,
                &hMod)) {
            hMod = NULL;
        }
    }
    if (!hMod) {
        hMod = api->dll;
    }
    if (!hMod) {
        return;
    }
    char modPath[NB_OCL_PATH_MAX];
    DWORD len = GetModuleFileNameA(hMod, modPath, (DWORD)sizeof(modPath));
    if (len == 0 || len >= (DWORD)sizeof(modPath)) {
        return;
    }
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (GetFileAttributesExA(modPath, GetFileExInfoStandard, &fad)) {
        *outSize  = (((uint64_t)fad.nFileSizeHigh) << 32) | (uint64_t)fad.nFileSizeLow;
        *outMtime = (((uint64_t)fad.ftLastWriteTime.dwHighDateTime) << 32) |
                    (uint64_t)fad.ftLastWriteTime.dwLowDateTime;
    }
#else
    if (!api->clGetPlatformIDs) {
        return;
    }
    uintptr_t fnAddr = 0;
    memcpy(&fnAddr, &api->clGetPlatformIDs, sizeof(fnAddr));
    Dl_info dli;
    memset(&dli, 0, sizeof(dli));
    if (dladdr((const void*)fnAddr, &dli) != 0 && dli.dli_fname && dli.dli_fname[0] != '\0') {
        struct stat st;
        if (stat(dli.dli_fname, &st) == 0) {
            *outSize  = (uint64_t)st.st_size;
            *outMtime = (((uint64_t)st.st_mtime) << 32) ^ (uint64_t)st.st_mtim.tv_nsec;
        }
    }
#endif
}

static void sanitizeForFilename(const char* src, char* dst, size_t dstCap)
{
    size_t j = 0;
    if (dstCap == 0) {
        return;
    }
    for (size_t i = 0; src && src[i] != '\0' && j + 1u < dstCap; ++i) {
        unsigned char ch = (unsigned char)src[i];
        if (isalnum(ch) || ch == '-' || ch == '_' || ch == '.') {
            dst[j++] = (char)ch;
        } else {
            dst[j++] = '_';
        }
    }
    dst[j] = '\0';
}

static int resolveWritableCacheDir(char* cacheDir, size_t cacheDirCap)
{
    const char* envDir = getenv("NBODY_OCL_CACHE_DIR");
    if (envDir && envDir[0] != '\0') {
        int n = snprintf(cacheDir, cacheDirCap, "%s", envDir);
        if (n <= 0 || (size_t)n >= cacheDirCap) {
            return -1;
        }
    } else {
#if defined(_WIN32)
        const char* base = getenv("LOCALAPPDATA");
        if (!base || base[0] == '\0') {
            base = getenv("TEMP");
        }
        if (!base || base[0] == '\0') {
            return -1;
        }
        int n = snprintf(cacheDir, cacheDirCap, "%s\\milkyway_nbody_ocl_cache", base);
        if (n <= 0 || (size_t)n >= cacheDirCap) {
            return -1;
        }
#else
        const char* xdg = getenv("XDG_CACHE_HOME");
        const char* home = getenv("HOME");
        int n = 0;
        if (xdg && xdg[0] != '\0') {
            (void)mkdir(xdg, 0755);
            n = snprintf(cacheDir, cacheDirCap, "%s/milkyway_nbody_ocl_cache", xdg);
        } else if (home && home[0] != '\0') {
            char parentDir[NB_OCL_PATH_MAX];
            int pn = snprintf(parentDir, sizeof(parentDir), "%s/.cache", home);
            if (pn > 0 && (size_t)pn < sizeof(parentDir)) {
                (void)mkdir(parentDir, 0755);
            }
            n = snprintf(cacheDir, cacheDirCap, "%s/.cache/milkyway_nbody_ocl_cache", home);
        } else {
            n = snprintf(cacheDir, cacheDirCap, "/tmp/milkyway_nbody_ocl_cache_u%u", (unsigned)getuid());
        }
        if (n <= 0 || (size_t)n >= cacheDirCap) {
            return -1;
        }
#endif
    }

    /* Strip trailing slashes */
    size_t dlen = strlen(cacheDir);
    while (dlen > 1u && (cacheDir[dlen - 1u] == '\\' || cacheDir[dlen - 1u] == '/')) {
        cacheDir[--dlen] = '\0';
    }

#if defined(_WIN32)
    if (!CreateDirectoryA(cacheDir, NULL)) {
        DWORD e = GetLastError();
        if (e != ERROR_ALREADY_EXISTS) {
            return -1;
        }
    }
#else
    if (mkdir(cacheDir, 0755) != 0 && errno != EEXIST) {
        /* Fallback to per-UID /tmp dir if $HOME/.cache is read-only (e.g., sandboxed systemd BOINC service) */
        int fn = snprintf(cacheDir, cacheDirCap, "/tmp/milkyway_nbody_ocl_cache_u%u", (unsigned)getuid());
        if (fn <= 0 || (size_t)fn >= cacheDirCap) {
            return -1;
        }
        if (mkdir(cacheDir, 0700) != 0 && errno != EEXIST) {
            return -1;
        }
    }
#endif
    return 0;
}

static int buildCacheFilePath(
    const OclApi*          api,
    const OclGpuCandidate* chosen,
    const char*            kernelSource,
    const char*            buildOpts,
    size_t                 wgSize,
    int                    ilistCap,
    char*                  outPath,
    size_t                 outPathCap)
{
    char cacheDir[NB_OCL_PATH_MAX];
    if (resolveWritableCacheDir(cacheDir, sizeof(cacheDir)) != 0) {
        return -1;
    }

    char devSan[49];
    char drvSan[33];
    sanitizeForFilename(chosen->name, devSan, sizeof(devSan));
    sanitizeForFilename(chosen->driverVersion, drvSan, sizeof(drvSan));

    uint64_t icdSize = 0ULL, icdMtime = 0ULL;
    queryLoadedOclIcdStamp(api, &icdSize, &icdMtime);

    /*
     * Hardened FNV-1a cache key (Spec Sec. 4.4):
     * (kernel_src_hash, build_opts, r5_abi_ver, CL_PLATFORM_NAME, CL_PLATFORM_VERSION,
     *  CL_DEVICE_NAME, CL_DRIVER_VERSION, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(void*),
     *  loaded_icd_size_mtime)
     */
    uint64_t srcHash = fnv1a64(kernelSource);
    srcHash = fnv1a64Update(srcHash, "\n/*P2*/\n");
    srcHash = fnv1a64Update(srcHash, g_nbOclPhase2KernelSrc);

    uint64_t hash = 14695981039346656037ULL;
    const uint64_t ptrWidth = (uint64_t)sizeof(void*);
    const uint64_t fp64Cfg  = (uint64_t)chosen->doubleFpConfig;
    hash = fnv1a64UpdateBytes(hash, &srcHash,  sizeof(srcHash));
    hash = fnv1a64UpdateField(hash, buildOpts ? buildOpts : "");
    hash = fnv1a64UpdateField(hash, NB_OCL_R5_ABI_VER);
    hash = fnv1a64UpdateField(hash, chosen->platformName);
    hash = fnv1a64UpdateField(hash, chosen->platformVersion);
    hash = fnv1a64UpdateField(hash, chosen->name);
    hash = fnv1a64UpdateField(hash, chosen->driverVersion);
    hash = fnv1a64UpdateBytes(hash, &fp64Cfg,  sizeof(fp64Cfg));
    hash = fnv1a64UpdateBytes(hash, &ptrWidth, sizeof(ptrWidth));
    hash = fnv1a64UpdateBytes(hash, &icdSize,  sizeof(icdSize));
    hash = fnv1a64UpdateBytes(hash, &icdMtime, sizeof(icdMtime));

#if defined(_WIN32)
    int n = snprintf(outPath, outPathCap, "%s\\nbGravity_v197_%s_%s_wg%u_il%d_%016" PRIx64 ".hsaco",
                     cacheDir, devSan, drvSan, (unsigned)wgSize, ilistCap, hash);
#else
    int n = snprintf(outPath, outPathCap, "%s/nbGravity_v197_%s_%s_wg%u_il%d_%016" PRIx64 ".hsaco",
                     cacheDir, devSan, drvSan, (unsigned)wgSize, ilistCap, hash);
#endif
    return (n > 0 && (size_t)n + 16u < outPathCap) ? 0 : -1;
}

static int extractProgramBinary(
    const OclApi*   api,
    cl_program      program,
    cl_device_id    device,
    unsigned char** outBytes,
    size_t*         outSize)
{
    *outBytes = NULL;
    *outSize = 0;

    cl_uint numDevs = 0;
    cl_int err = api->clGetProgramInfo(
        program, CL_PROGRAM_NUM_DEVICES, sizeof(numDevs), &numDevs, NULL);
    if (err != CL_SUCCESS || numDevs == 0) {
        return -1;
    }

    cl_device_id* progDevs = (cl_device_id*)calloc(numDevs, sizeof(*progDevs));
    size_t* binSizes = (size_t*)calloc(numDevs, sizeof(*binSizes));
    unsigned char** binPtrs = (unsigned char**)calloc(numDevs, sizeof(*binPtrs));
    int rc = -1;
    if (!progDevs || !binSizes || !binPtrs) {
        goto cleanup;
    }

    if (api->clGetProgramInfo(
            program, CL_PROGRAM_DEVICES, numDevs * sizeof(*progDevs), progDevs, NULL) != CL_SUCCESS) {
        goto cleanup;
    }

    cl_uint targetIdx = 0;
    for (cl_uint i = 0; i < numDevs; ++i) {
        if (progDevs[i] == device) {
            targetIdx = i;
            break;
        }
    }

    if (api->clGetProgramInfo(
            program, CL_PROGRAM_BINARY_SIZES, numDevs * sizeof(*binSizes), binSizes, NULL) != CL_SUCCESS ||
        binSizes[targetIdx] == 0) {
        goto cleanup;
    }

    for (cl_uint i = 0; i < numDevs; ++i) {
        if (binSizes[i] > 0) {
            binPtrs[i] = (unsigned char*)malloc(binSizes[i]);
            if (!binPtrs[i]) {
                goto cleanup;
            }
        }
    }

    if (api->clGetProgramInfo(
            program, CL_PROGRAM_BINARIES, numDevs * sizeof(*binPtrs), binPtrs, NULL) != CL_SUCCESS) {
        goto cleanup;
    }

    *outBytes = binPtrs[targetIdx];
    *outSize = binSizes[targetIdx];
    binPtrs[targetIdx] = NULL;
    rc = 0;

cleanup:
    if (binPtrs) {
        for (cl_uint i = 0; i < numDevs; ++i) {
            free(binPtrs[i]);
        }
    }
    free(binPtrs);
    free(binSizes);
    free(progDevs);
    return rc;
}

#if defined(_WIN32)
static int nbPathToWide(const char* src, wchar_t* dst, int dstCap)
{
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, src, -1, dst, dstCap);
    if (n > 0) {
        return 0;
    }
    n = MultiByteToWideChar(CP_ACP, 0, src, -1, dst, dstCap);
    return (n > 0) ? 0 : -1;
}
#endif

static int saveBinaryAtomic(const char* path, const unsigned char* bytes, size_t size)
{
    char tmpPath[NB_OCL_PATH_MAX + 32];
#if defined(_WIN32)
    unsigned long pid = (unsigned long)GetCurrentProcessId();
#else
    unsigned long pid = (unsigned long)getpid();
#endif
    int n = snprintf(tmpPath, sizeof(tmpPath), "%s.tmp.%lu", path, pid);
    if (n <= 0 || (size_t)n >= sizeof(tmpPath)) {
        return -1;
    }

    FILE* fp = fopen(tmpPath, "wb");
    if (!fp) {
        return -1;
    }
    size_t written = fwrite(bytes, 1u, size, fp);
    int flushRc = fflush(fp);
    int syncRc = 0;
    if (written == size && flushRc == 0) {
#if defined(_WIN32)
        int fd = _fileno(fp);
        if (fd < 0 || _commit(fd) != 0) {
            syncRc = -1;
        }
#else
        int fd = fileno(fp);
        if (fd < 0 || fsync(fd) != 0) {
            syncRc = -1;
        }
#endif
    }
    int closeRc = fclose(fp);
    if (written != size || flushRc != 0 || syncRc != 0 || closeRc != 0) {
#if defined(_WIN32)
        (void)DeleteFileA(tmpPath);
#else
        (void)unlink(tmpPath);
#endif
        return -1;
    }
#if defined(_WIN32)
    wchar_t wTmp[NB_OCL_PATH_MAX + 32];
    wchar_t wDst[NB_OCL_PATH_MAX];
    int moved = 0;
    if (nbPathToWide(tmpPath, wTmp, (int)(sizeof(wTmp) / sizeof(wTmp[0]))) == 0 &&
        nbPathToWide(path, wDst, (int)(sizeof(wDst) / sizeof(wDst[0]))) == 0) {
        for (int attempt = 0; attempt < 20; ++attempt) {
            if (MoveFileExW(wTmp, wDst, MOVEFILE_REPLACE_EXISTING)) {
                moved = 1;
                break;
            }
            DWORD e = GetLastError();
            if (e != ERROR_ACCESS_DENIED && e != ERROR_SHARING_VIOLATION) {
                break;
            }
            Sleep(10);
        }
        if (!moved) {
            (void)DeleteFileW(wTmp);
        }
    } else {
        (void)DeleteFileA(tmpPath);
    }
    return moved ? 0 : -1;
#else
    if (rename(tmpPath, path) != 0) {
        (void)unlink(tmpPath);
        return -1;
    }
    return 0;
#endif
}

static void removeCacheFileQuiet(const char* path)
{
    if (!path || path[0] == '\0') {
        return;
    }
#if defined(_WIN32)
    wchar_t wPath[NB_OCL_PATH_MAX];
    if (nbPathToWide(path, wPath, (int)(sizeof(wPath) / sizeof(wPath[0]))) == 0) {
        (void)DeleteFileW(wPath);
    } else {
        (void)DeleteFileA(path);
    }
#else
    (void)unlink(path);
#endif
}

static int getOclTestFaultMode(void)
{
    const char* env = getenv("NBODY_OCL_TEST_FAULT");
    if (!env || env[0] == '\0') {
        return NB_OCL_FAULT_NONE;
    }
    if (equalsAsciiCaseInsensitive(env, "mad")) {
        return NB_OCL_FAULT_MAD;
    }
    if (equalsAsciiCaseInsensitive(env, "stage_a_bit")) {
        return NB_OCL_FAULT_STAGE_A_BIT;
    }
    if (equalsAsciiCaseInsensitive(env, "stage_b_bit")) {
        return NB_OCL_FAULT_STAGE_B_BIT;
    }
    if (equalsAsciiCaseInsensitive(env, "stage_c_step2_bit")) {
        return NB_OCL_FAULT_STAGE_C_STEP2_BIT;
    }
    if (equalsAsciiCaseInsensitive(env, "p2_sync_fail")) {
        return NB_OCL_FAULT_P2_SYNC_FAIL;
    }
    if (equalsAsciiCaseInsensitive(env, "p2_late_status1")) {
        return NB_OCL_FAULT_P2_LATE_STATUS1;
    }
    if (equalsAsciiCaseInsensitive(env, "p2_late_status2")) {
        return NB_OCL_FAULT_P2_LATE_STATUS2;
    }
    return NB_OCL_FAULT_NONE;
}

/*
 * Stage A: 16-WI IEEE-754 & Double-Double Arithmetic Canary (Spec Sec. 4.1).
 * Runs inside the exact same cl_program on every Cache: MISS (before cache write)
 * and once on every Cache: HIT startup. Any build/dispatch error or 1-bit mismatch
 * returns -1 so the caller fails closed cleanly to Pure CPU SIMD.
 */
static int runOclStageACanary(
    const OclApi*    api,
    cl_context       context,
    cl_command_queue queue,
    cl_program       program,
    int              faultFlags,
    const char*      cacheLabel)
{
    static const uint64_t kInBits[18] = {
        0x3ff0000000000001ULL, /* [0]  #1 a = 1 + 2^-52 */
        0x3ff0000000000001ULL, /* [1]  #1 b = 1 + 2^-52 */
        0x3ff0000000000002ULL, /* [2]  #1 c = 1 + 2^-51 */
        0x3ff921fb54442d18ULL, /* [3]  #2/#3/#4 pi/2 */
        0x41a0000002000000ULL, /* [4]  #2 Veltkamp scale 134217729.0 */
        0x3ff6a09e667f3bcdULL, /* [5]  #3 y = sqrt(2) */
        0x3e4e5eb8a5cd53edULL, /* [6]  #4 y = fl64(sqrt(2) * 1e-8) */
        0x3ff3c0ca428c59fcULL, /* [7]  #5 cr_pow3 boundary */
        0x40026bb1bbb55519ULL, /* [8]  #6 cr_pow1p5 boundary */
        0x3ff5de9178852c74ULL, /* [9]  #7a cr_log Stage-1 (k=47) */
        0x3ff5e01234567892ULL, /* [10] #7a cr_log Stage-1 (k=47) */
        0x3feffffffffffffeULL, /* [11] #7b cr_log Stage-2 centered Ziv (1 - 2^-52) */
        0x62f5e1234577f99cULL, /* [12] #7b cr_log Stage-2 non-zero slot (e=560, k=47) */
        0x0008000000000000ULL, /* [13] #8 subnormal a = 2^-1023 */
        0x0008000000000000ULL, /* [14] #8 subnormal b = 2^-1023 */
        0x3ff3c0ca428c5a01ULL, /* [15] #9a div a */
        0x4005bf0a8b145769ULL, /* [16] #9a div b */
        0x3ff0000000000001ULL  /* [17] #9b sqrt x */
    };

    static const uint64_t kExpectedBits[16] = {
        0x0000000000000000ULL, /* lane 0:  #1 non-FMA (+0.0) */
        0x3ff921fb58000000ULL, /* lane 1:  #2 Veltkamp hi */
        0xbe4dde9740000000ULL, /* lane 2:  #2 Veltkamp lo */
        0x4001c5831add62e4ULL, /* lane 3:  #3 Dekker TwoProd p */
        0x3ca3de903fc94870ULL, /* lane 4:  #3 Dekker TwoProd e */
        0x3ff921fb5810042dULL, /* lane 5:  #4 Knuth TwoSum s */
        0xbc91956098000000ULL, /* lane 6:  #4 Knuth TwoSum e */
        0x3ffe1b58af0ea35aULL, /* lane 7:  #5 cr_pow3 */
        0x400bf3b8f0823239ULL, /* lane 8:  #6 cr_pow1p5 */
        0x3fd4000007534610ULL, /* lane 9:  #7a cr_log Stage-1 (a) */
        0x3fd40465c9419901ULL, /* lane 10: #7a cr_log Stage-1 (b) */
        0xbcb0000000000001ULL, /* lane 11: #7b cr_log Stage-2 centered */
        0x4078479b2809174bULL, /* lane 12: #7b cr_log Stage-2 k=47 tie */
        0x0010000000000000ULL, /* lane 13: #8 subnormal/FTZ */
        0x3fdd11280bed2e84ULL, /* lane 14: #9a IEEE div */
        0x3ff0000000000000ULL  /* lane 15: #9b IEEE sqrt */
    };

    static const char* const kLaneNames[16] = {
        "non_fma", "veltkamp_hi", "veltkamp_lo", "twoprod_p",
        "twoprod_e", "twosum_s", "twosum_e", "cr_pow3",
        "cr_pow1p5", "cr_log_s1_a", "cr_log_s1_b", "cr_log_s2_center",
        "cr_log_s2_k47", "subnormal_ftz", "ieee_div", "ieee_sqrt"
    };

    double inVals[18];
    memcpy(inVals, kInBits, sizeof(inVals));
    uint64_t outBits[16];
    memset(outBits, 0, sizeof(outBits));
    int statusHost[4] = { 0, 0, 0, 0 };

    cl_int err = CL_SUCCESS;
    cl_kernel kCanary = NULL;
    cl_mem bufIn = NULL;
    cl_mem bufOut = NULL;
    cl_mem bufStatus = NULL;
    int rc = -1;

    kCanary = api->clCreateKernel(program, NB_OCL_STAGE_A_KERNEL_NAME, &err);
    if (!kCanary || err != CL_SUCCESS) {
        fprintf(stderr,
                "[nbody_ocl] Stage A canary FAILED (%s): clCreateKernel(\"%s\") error (%s, %d); failing closed to CPU.\n",
                cacheLabel, NB_OCL_STAGE_A_KERNEL_NAME, oclErrStr(err), (int)err);
        goto cleanup;
    }

    bufIn = api->clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(inVals), NULL, &err);
    if (!bufIn || err != CL_SUCCESS) goto alloc_fail;
    bufOut = api->clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(outBits), NULL, &err);
    if (!bufOut || err != CL_SUCCESS) goto alloc_fail;
    bufStatus = api->clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(statusHost), NULL, &err);
    if (!bufStatus || err != CL_SUCCESS) goto alloc_fail;

    err = api->clEnqueueWriteBuffer(queue, bufIn, CL_FALSE, 0, sizeof(inVals), inVals, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto exec_fail;
    err = api->clEnqueueWriteBuffer(queue, bufStatus, CL_FALSE, 0, sizeof(statusHost), statusHost, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto exec_fail;

    cl_int faultArg = (cl_int)faultFlags;
    err  = api->clSetKernelArg(kCanary, 0, sizeof(cl_mem), &bufIn);
    err |= api->clSetKernelArg(kCanary, 1, sizeof(cl_mem), &bufOut);
    err |= api->clSetKernelArg(kCanary, 2, sizeof(cl_mem), &bufStatus);
    err |= api->clSetKernelArg(kCanary, 3, sizeof(cl_int), &faultArg);
    if (err != CL_SUCCESS) goto exec_fail;

    {
        const size_t gSz = 16u;
        const size_t lSz = 16u;
        err = api->clEnqueueNDRangeKernel(queue, kCanary, 1u, NULL, &gSz, &lSz, 0, NULL, NULL);
        if (err != CL_SUCCESS) goto exec_fail;
    }

    err = api->clEnqueueReadBuffer(queue, bufOut, CL_FALSE, 0, sizeof(outBits), outBits, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto exec_fail;
    err = api->clEnqueueReadBuffer(queue, bufStatus, CL_TRUE, 0, sizeof(statusHost), statusHost, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto exec_fail;

    for (int i = 0; i < 16; ++i) {
        if (outBits[i] != kExpectedBits[i]) {
            fprintf(stderr,
                    "[nbody_ocl] Stage A canary FAILED (%s): lane %d (%s) expected=0x%016" PRIx64 " got=0x%016" PRIx64 "; failing closed to CPU.\n",
                    cacheLabel, i, kLaneNames[i], kExpectedBits[i], outBits[i]);
            goto cleanup;
        }
    }
    if (statusHost[1] != 0) {
        fprintf(stderr,
                "[nbody_ocl] Stage A canary FAILED (%s): unexpected crlibm fallback flag (status[1]=%d); failing closed to CPU.\n",
                cacheLabel, statusHost[1]);
        goto cleanup;
    }
    if (statusHost[3] == 0) {
        fprintf(stderr,
                "[nbody_ocl] Stage A canary FAILED (%s): Stage-2 Ziv guard did not trigger on 0x3feffffffffffffe (status[3]=0); failing closed to CPU.\n",
                cacheLabel);
        goto cleanup;
    }

    rc = 0;
    goto cleanup;

alloc_fail:
    fprintf(stderr,
            "[nbody_ocl] Stage A canary FAILED (%s): clCreateBuffer error (%s, %d); failing closed to CPU.\n",
            cacheLabel, oclErrStr(err), (int)err);
    goto cleanup;

exec_fail:
    fprintf(stderr,
            "[nbody_ocl] Stage A canary FAILED (%s): dispatch/readback error (%s, %d); failing closed to CPU.\n",
            cacheLabel, oclErrStr(err), (int)err);
    if (queue && api->clFinish) {
        (void)api->clFinish(queue);
    }

cleanup:
    if (bufStatus) (void)api->clReleaseMemObject(bufStatus);
    if (bufOut)    (void)api->clReleaseMemObject(bufOut);
    if (bufIn)     (void)api->clReleaseMemObject(bufIn);
    if (kCanary)   (void)api->clReleaseKernel(kCanary);
    return rc;
}

/* ============================================================================
 * Stage B: Synthetic 64-Body Skewed Deep-Tree Canary (Spec Sec. 4.2)
 * Runs on Cache: MISS right after Stage A, exercising all 13 Phase 2 kernels:
 *   - 10 BBoxReduce rsize doublings (1.0 -> 1024.0)
 *   - Multi-level tree build (d=0..13) + nbTreeTailFinish (d=14..32 > 17)
 *   - BottomUpRange/FlattenRange AND per-level BottomUp/Flatten
 *   - nbGravity_flat for BOTH useQuad=1 (TreeCode) and useQuad=0 (SW93)
 *   - nbExtAndLmcAdd (MN disks, NFW cr_log, LogHalo, Plummer cr_pow3, Hernquist, LMC)
 *   - nbLeapfrogPosVel and nbLeapfrogVel
 * Requires 0/64 exact memcmp diffs vs CPU on FlatNode[], FlatQuad[], dfsBodyOrder[],
 * acc4, vel4, pos4, and rsize. Zero leaked OpenCL buffers on any path.
 * ============================================================================ */

#define NB_GPU_MAX_LEVELS 64

typedef struct GpuTreeStateHost {
    double rsize;
    int    nTotalCells;
    int    nActiveRoot;
    int    maxDepth;
    int    pad0;
    int    status[4];
    int    levelStart[NB_GPU_MAX_LEVELS];
    int    levelCount[NB_GPU_MAX_LEVELS];
    int    nActive[NB_GPU_MAX_LEVELS];
} GpuTreeStateHost;

typedef struct StageBFlatNodeHost {
    double  x;
    double  y;
    double  z;
    double  mass;
    double  rcrit2;
    int32_t nextIdx;
    int32_t quadIdx;
    int32_t bodyIdx;
    int32_t eps2Idx;
    int32_t pad0;
    int32_t pad1;
} StageBFlatNodeHost;

typedef struct StageBFlatQuadHost {
    double xx;
    double xy;
    double xz;
    double yy;
    double yz;
    double zz;
} StageBFlatQuadHost;

typedef char p2_host_pot_chk[(sizeof(NbGpuPotParams) == 192) ? 1 : -1];
typedef char p2_host_state_chk[(sizeof(GpuTreeStateHost) == 808) ? 1 : -1];
typedef char p2_host_flatnode_chk[(sizeof(StageBFlatNodeHost) == 64) ? 1 : -1];
typedef char p2_host_flatquad_chk[(sizeof(StageBFlatQuadHost) == 48) ? 1 : -1];

#define NB_STAGE_B_NBODIES    64
#define NB_STAGE_B_CAP_CELLS  256
#define NB_STAGE_B_MAX_NODES  (NB_STAGE_B_CAP_CELLS + NB_STAGE_B_NBODIES)

static double stageBCrLog(double x)
{
#if ENABLE_CRLIBM
    return log_rn(x);
#else
    return log(x);
#endif
}

static double stageBCrPow(double x, double y)
{
#if ENABLE_CRLIBM
    return pow_rn(x, y);
#else
    return pow(x, y);
#endif
}

static double stageBCrCos(double x)
{
#if ENABLE_CRLIBM
    return cos_rn(x);
#else
    return cos(x);
#endif
}

static double stageBCrSin(double x)
{
#if ENABLE_CRLIBM
    return sin_rn(x);
#else
    return sin(x);
#endif
}

static uint64_t stageBDoubleBits(double v)
{
    uint64_t bits = 0ULL;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static void stageBInitConstellation(
    double* bodyPos4,
    double* bodyVel4,
    int*    bodyEps2Idx)
{
    /* Cluster 1: 24 geometric-cascade bodies at (2^-i, 2^-(i+1), 2^-(i+2)) -> maxDepth=32 (>17, <63) */
    double s = 1.0;
    for (int i = 0; i < 24; ++i) {
        bodyPos4[4 * i + 0] = s;
        bodyPos4[4 * i + 1] = 0.5 * s;
        bodyPos4[4 * i + 2] = 0.25 * s;
        bodyPos4[4 * i + 3] = 0.25 + 0.05 * (double)i;
        bodyVel4[4 * i + 0] = 0.1 * (double)(i - 12);
        bodyVel4[4 * i + 1] = -0.05 * (double)(i + 1);
        bodyVel4[4 * i + 2] = 0.025 * (double)((i & 7) - 3);
        bodyVel4[4 * i + 3] = 0.0;
        bodyEps2Idx[i] = i % 3;
        s *= 0.5;
    }

    /* Cluster 2: 32 dense-spiral bodies around (-12.5, 8.25, -4.75) populating all 6 quad components */
    for (int j = 0; j < 32; ++j) {
        const int i = 24 + j;
        const double rad = 0.15 + 0.08 * (double)j;
        const double ang = 0.7 * (double)j;
        const double c = stageBCrCos(ang);
        const double sn = stageBCrSin(ang);
        bodyPos4[4 * i + 0] = -12.5 + rad * c;
        bodyPos4[4 * i + 1] =  8.25 + rad * sn;
        bodyPos4[4 * i + 2] = -4.75 + 0.12 * (double)((j % 7) - 3);
        bodyPos4[4 * i + 3] = 0.5;
        bodyVel4[4 * i + 0] = -0.2 * sn;
        bodyVel4[4 * i + 1] =  0.2 * c;
        bodyVel4[4 * i + 2] =  0.04 * (double)((j % 5) - 2);
        bodyVel4[4 * i + 3] =  0.0;
        bodyEps2Idx[i] = (j + 1) % 3;
    }

    /* Cluster 3: 8 distant halo outliers (xyzmax=410.0 -> 10 BBoxReduce doublings: 1.0 -> 1024.0) */
    static const double kOutliers[8][3] = {
        {  350.0, -290.0,  410.0 },
        { -380.0,  210.0, -150.0 },
        {  240.0,  310.0, -275.0 },
        { -295.0, -330.0,  260.0 },
        {  185.0, -175.0, -320.0 },
        { -210.0,  280.0,  305.0 },
        {  315.0,  190.0,  220.0 },
        { -340.0, -265.0, -355.0 }
    };
    for (int m = 0; m < 8; ++m) {
        const int i = 56 + m;
        bodyPos4[4 * i + 0] = kOutliers[m][0];
        bodyPos4[4 * i + 1] = kOutliers[m][1];
        bodyPos4[4 * i + 2] = kOutliers[m][2];
        bodyPos4[4 * i + 3] = 1.25 + 0.125 * (double)m;
        bodyVel4[4 * i + 0] = -0.01 * kOutliers[m][0];
        bodyVel4[4 * i + 1] =  0.01 * kOutliers[m][1];
        bodyVel4[4 * i + 2] = -0.005 * kOutliers[m][2];
        bodyVel4[4 * i + 3] =  0.0;
        bodyEps2Idx[i] = m % 3;
    }
}

typedef struct StageBCpuTreeCtx {
    const double*       bodyPos4;
    const int*          bodyEps2Idx;
    StageBFlatNodeHost* nodes;
    StageBFlatQuadHost* quads;
    int*                dfsOrder;
    double              rootRsize;
    double              theta;
    int                 criterion;
    int                 useQuad;
    int                 nNodes;
    int                 nQuads;
    int                 nDfs;
    int                 maxDepth;
    int                 error;
} StageBCpuTreeCtx;

static double stageBCpuBmax2Inc(double cmPos, double pPos, double psize)
{
    const double dmin = cmPos - (pPos - (0.5 * psize));
    const double m = fmax(dmin, psize - dmin);
    return m * m;
}

static void stageBBuildCellCpu(
    StageBCpuTreeCtx*   ctx,
    const int*          idxList,
    int                 nIdx,
    double              cx,
    double              cy,
    double              cz,
    double              qsize,
    int                 depth,
    double*             outCmx,
    double*             outCmy,
    double*             outCmz,
    double*             outMass,
    StageBFlatQuadHost* outQuad)
{
    if (ctx->error || depth >= NB_GPU_MAX_LEVELS - 1 ||
        ctx->nNodes >= NB_STAGE_B_MAX_NODES ||
        (ctx->useQuad && ctx->nQuads >= NB_STAGE_B_CAP_CELLS)) {
        ctx->error = 1;
        return;
    }
    if (depth > ctx->maxDepth) {
        ctx->maxDepth = depth;
    }

    const int myNode = ctx->nNodes++;
    const int myQuad = ctx->useQuad ? (ctx->nQuads++) : -1;

    int octLists[8][NB_STAGE_B_NBODIES];
    int octCnt[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int i = 0; i < nIdx; ++i) {
        const int b = idxList[i];
        const double px = ctx->bodyPos4[4 * b + 0];
        const double py = ctx->bodyPos4[4 * b + 1];
        const double pz = ctx->bodyPos4[4 * b + 2];
        const int oct = (((cx <= px) ? 4 : 0) |
                         ((cy <= py) ? 2 : 0) |
                         ((cz <= pz) ? 1 : 0));
        octLists[oct][octCnt[oct]++] = b;
    }

    int    chKind[8]; /* 0=empty, 1=cell, 2=body */
    double chCmx[8], chCmy[8], chCmz[8], chMass[8];
    StageBFlatQuadHost chQuad[8];

    double totalMass = 0.0;
    double cmx = 0.0, cmy = 0.0, cmz = 0.0;

    for (int oct = 0; oct < 8; ++oct) {
        const int cnt = octCnt[oct];
        if (cnt == 0) {
            chKind[oct] = 0;
        } else if (cnt == 1) {
            const int b = octLists[oct][0];
            if (ctx->nNodes >= NB_STAGE_B_MAX_NODES || ctx->nDfs >= NB_STAGE_B_NBODIES) {
                ctx->error = 1;
                return;
            }
            const double bx = ctx->bodyPos4[4 * b + 0];
            const double by = ctx->bodyPos4[4 * b + 1];
            const double bz = ctx->bodyPos4[4 * b + 2];
            const double bm = ctx->bodyPos4[4 * b + 3];
            const int bNode = ctx->nNodes++;
            StageBFlatNodeHost bfn;
            bfn.x       = bx;
            bfn.y       = by;
            bfn.z       = bz;
            bfn.mass    = bm;
            bfn.rcrit2  = -1.0;
            bfn.nextIdx = bNode + 1;
            bfn.quadIdx = -1;
            bfn.bodyIdx = b;
            bfn.eps2Idx = ctx->bodyEps2Idx[b];
            bfn.pad0    = 0;
            bfn.pad1    = 0;
            ctx->nodes[bNode] = bfn;
            ctx->dfsOrder[ctx->nDfs++] = b;

            chKind[oct] = 2;
            chCmx[oct]  = bx;
            chCmy[oct]  = by;
            chCmz[oct]  = bz;
            chMass[oct] = bm;
            memset(&chQuad[oct], 0, sizeof(chQuad[oct]));

            totalMass = totalMass + bm;
            cmx = cmx + (bx * bm);
            cmy = cmy + (by * bm);
            cmz = cmz + (bz * bm);
        } else {
            const double subCx = cx + (0.25 * ((oct & 4) ? qsize : -qsize));
            const double subCy = cy + (0.25 * ((oct & 2) ? qsize : -qsize));
            const double subCz = cz + (0.25 * ((oct & 1) ? qsize : -qsize));
            const double subSz = 0.5 * qsize;
            chKind[oct] = 1;
            memset(&chQuad[oct], 0, sizeof(chQuad[oct]));
            stageBBuildCellCpu(ctx, octLists[oct], cnt, subCx, subCy, subCz, subSz, depth + 1,
                               &chCmx[oct], &chCmy[oct], &chCmz[oct], &chMass[oct], &chQuad[oct]);
            if (ctx->error) return;

            totalMass = totalMass + chMass[oct];
            cmx = cmx + (chCmx[oct] * chMass[oct]);
            cmy = cmy + (chCmy[oct] * chMass[oct]);
            cmz = cmz + (chCmz[oct] * chMass[oct]);
        }
    }

    if (totalMass > 0.0) {
        cmx = cmx / totalMass;
        cmy = cmy / totalMass;
        cmz = cmz / totalMass;
    } else {
        cmx = cx;
        cmy = cy;
        cmz = cz;
    }

    double rcrit2;
    if (ctx->theta <= 0.0) {
        const double rc = 2.0 * ctx->rootRsize;
        rcrit2 = rc * rc;
    } else if (ctx->criterion == 0) {
        const double dx = cmx - cx;
        const double dy = cmy - cy;
        const double dz = cmz - cz;
        const double rc = (qsize / ctx->theta) + sqrt(((dx * dx) + (dy * dy)) + (dz * dz));
        rcrit2 = rc * rc;
    } else if (ctx->criterion == 1) {
        double bmax2 = stageBCpuBmax2Inc(cmx, cx, qsize);
        bmax2 = bmax2 + stageBCpuBmax2Inc(cmy, cy, qsize);
        bmax2 = bmax2 + stageBCpuBmax2Inc(cmz, cz, qsize);
        rcrit2 = bmax2 / (ctx->theta * ctx->theta);
    } else {
        const double rc = qsize / ctx->theta;
        rcrit2 = rc * rc;
    }

    StageBFlatNodeHost fn;
    fn.x       = cmx;
    fn.y       = cmy;
    fn.z       = cmz;
    fn.mass    = totalMass;
    fn.rcrit2  = rcrit2;
    fn.nextIdx = ctx->nNodes;
    fn.quadIdx = myQuad;
    fn.bodyIdx = -1;
    fn.eps2Idx = -1;
    fn.pad0    = 0;
    fn.pad1    = 0;
    ctx->nodes[myNode] = fn;

    StageBFlatQuadHost q;
    memset(&q, 0, sizeof(q));
    if (ctx->useQuad) {
        double qxx = 0.0, qxy = 0.0, qxz = 0.0;
        double qyy = 0.0, qyz = 0.0, qzz = 0.0;
        for (int oct = 0; oct < 8; ++oct) {
            if (chKind[oct] == 0) continue;
            const double drx  = chCmx[oct] - cmx;
            const double dry  = chCmy[oct] - cmy;
            const double drz  = chCmz[oct] - cmz;
            const double drsq = ((drx * drx) + (dry * dry)) + (drz * drz);
            const double m    = chMass[oct];
            if (chKind[oct] == 1) {
                qxx = qxx + ((m * ((3.0 * (drx * drx)) - drsq)) + chQuad[oct].xx);
                qxy = qxy + ((m * (3.0 * (drx * dry)))          + chQuad[oct].xy);
                qxz = qxz + ((m * (3.0 * (drx * drz)))          + chQuad[oct].xz);
                qyy = qyy + ((m * ((3.0 * (dry * dry)) - drsq)) + chQuad[oct].yy);
                qyz = qyz + ((m * (3.0 * (dry * drz)))          + chQuad[oct].yz);
                qzz = qzz + ((m * ((3.0 * (drz * drz)) - drsq)) + chQuad[oct].zz);
            } else {
                qxx = qxx + (m * ((3.0 * (drx * drx)) - drsq));
                qxy = qxy + (m * (3.0 * (drx * dry)));
                qxz = qxz + (m * (3.0 * (drx * drz)));
                qyy = qyy + (m * ((3.0 * (dry * dry)) - drsq));
                qyz = qyz + (m * (3.0 * (dry * drz)));
                qzz = qzz + (m * ((3.0 * (drz * drz)) - drsq));
            }
        }
        q.xx = qxx; q.xy = qxy; q.xz = qxz;
        q.yy = qyy; q.yz = qyz; q.zz = qzz;
        ctx->quads[myQuad] = q;
    }

    *outCmx  = cmx;
    *outCmy  = cmy;
    *outCmz  = cmz;
    *outMass = totalMass;
    *outQuad = q;
}

static void stageBRunCpuRefPass(
    const double*       initPos4,
    const double*       initVel4,
    const int*          bodyEps2Idx,
    const double*       eps2Matrix,
    int                 eps2Size,
    double              eps2Min,
    const NbGpuPotParams* pot,
    int                 useQuad,
    int                 criterion,
    double              theta,
    double              lmcX, double lmcY, double lmcZ,
    int                 doFusedVel,
    int                 doPostLeapfrogPosVel,
    int                 doPostLeapfrogVel,
    double              dt,
    double              acc_i_x, double acc_i_y, double acc_i_z,
    double              acc_i1_x, double acc_i1_y, double acc_i1_z,
    StageBFlatNodeHost* outNodes,
    int*                outNNodes,
    StageBFlatQuadHost* outQuads,
    int*                outNQuads,
    int*                outDfsOrder,
    double*             outRsize,
    int*                outMaxDepth,
    double*             outPos4,
    double*             outVel4,
    double*             outAcc4)
{
    memcpy(outPos4, initPos4, NB_STAGE_B_NBODIES * 4u * sizeof(double));
    memcpy(outVel4, initVel4, NB_STAGE_B_NBODIES * 4u * sizeof(double));

    double localMax = 0.0;
    for (int i = 0; i < NB_STAGE_B_NBODIES; ++i) {
        const double ax = fabs(outPos4[4 * i + 0] - 0.0);
        const double ay = fabs(outPos4[4 * i + 1] - 0.0);
        const double az = fabs(outPos4[4 * i + 2] - 0.0);
        if (ax > localMax) localMax = ax;
        if (ay > localMax) localMax = ay;
        if (az > localMax) localMax = az;
    }
    double rsize = 1.0;
    const double limit = 2.0 * localMax;
    while (rsize < limit) {
        rsize = rsize * 2.0;
    }

    int allIdx[NB_STAGE_B_NBODIES];
    for (int i = 0; i < NB_STAGE_B_NBODIES; ++i) {
        allIdx[i] = i;
    }

    StageBCpuTreeCtx tctx;
    memset(&tctx, 0, sizeof(tctx));
    tctx.bodyPos4    = outPos4;
    tctx.bodyEps2Idx = bodyEps2Idx;
    tctx.nodes       = outNodes;
    tctx.quads       = outQuads;
    tctx.dfsOrder    = outDfsOrder;
    tctx.rootRsize   = rsize;
    tctx.theta       = theta;
    tctx.criterion   = criterion;
    tctx.useQuad     = useQuad;

    double rCmx = 0.0, rCmy = 0.0, rCmz = 0.0, rMass = 0.0;
    StageBFlatQuadHost rQuad;
    stageBBuildCellCpu(&tctx, allIdx, NB_STAGE_B_NBODIES, 0.0, 0.0, 0.0, rsize, 0,
                       &rCmx, &rCmy, &rCmz, &rMass, &rQuad);
    *outNNodes   = tctx.nNodes;
    *outNQuads   = tctx.nQuads;
    *outRsize    = rsize;
    *outMaxDepth = tctx.maxDepth;

    /* 1. Exact scalar Barnes-Hut gravity matching nbGravity_flat */
    for (int gid = 0; gid < NB_STAGE_B_NBODIES; ++gid) {
        const int selfIdx = outDfsOrder[gid];
        const double px = outPos4[4 * selfIdx + 0];
        const double py = outPos4[4 * selfIdx + 1];
        const double pz = outPos4[4 * selfIdx + 2];
        const int pEps2Idx = bodyEps2Idx[selfIdx];
        double ax = 0.0, ay = 0.0, az = 0.0;
        int skipSelf = 0;
        int idx = 0;
        while (idx < tctx.nNodes) {
            const StageBFlatNodeHost* q = &outNodes[idx];
            const double dx = q->x - px;
            const double dy = q->y - py;
            const double dz = q->z - pz;
            double drSq = ((dx * dx) + (dy * dy)) + (dz * dz);
            if (drSq >= q->rcrit2) {
                if (q->bodyIdx != selfIdx) {
                    const int qEps2 = q->eps2Idx;
                    if (qEps2 < 0) {
                        drSq = drSq + eps2Min;
                    } else {
                        drSq = drSq + eps2Matrix[qEps2 * eps2Size + pEps2Idx];
                    }
                    const double drab = sqrt(drSq);
                    const double phii = q->mass / drab;
                    const double mor3 = phii / drSq;
                    ax = ax + (mor3 * dx);
                    ay = ay + (mor3 * dy);
                    az = az + (mor3 * dz);
                    if (useQuad && q->quadIdx >= 0 && q->quadIdx < tctx.nQuads) {
                        const StageBFlatQuadHost* fq = &outQuads[q->quadIdx];
                        const double qdrx  = ((fq->xx * dx) + (fq->xy * dy)) + (fq->xz * dz);
                        const double qdry  = ((fq->xy * dx) + (fq->yy * dy)) + (fq->yz * dz);
                        const double qdrz  = ((fq->xz * dx) + (fq->yz * dy)) + (fq->zz * dz);
                        const double drQdr = ((qdrx * dx) + (qdry * dy)) + (qdrz * dz);
                        const double dr5inv = 1.0 / ((drSq * drSq) * drab);
                        const double phiQ   = (2.5 * (dr5inv * drQdr)) / drSq;
                        ax = ax + (phiQ * dx);
                        ay = ay + (phiQ * dy);
                        az = az + (phiQ * dz);
                        ax = ax - (dr5inv * qdrx);
                        ay = ay - (dr5inv * qdry);
                        az = az - (dr5inv * qdrz);
                    }
                } else {
                    skipSelf = 1;
                }
                idx = q->nextIdx;
            } else {
                idx = idx + 1;
            }
        }
        outAcc4[4 * selfIdx + 0] = ax;
        outAcc4[4 * selfIdx + 1] = ay;
        outAcc4[4 * selfIdx + 2] = az;
        outAcc4[4 * selfIdx + 3] = skipSelf ? 1.0 : 0.0;
    }

    /* 2. External potential + LMC + optional fused LeapfrogVel using crlibm */
    for (int i = 0; i < NB_STAGE_B_NBODIES; ++i) {
        double ax = outAcc4[4 * i + 0];
        double ay = outAcc4[4 * i + 1];
        double az = outAcc4[4 * i + 2];
        const double aw = outAcc4[4 * i + 3];
        if (pot->hasExt) {
            const double px = outPos4[4 * i + 0];
            const double py = outPos4[4 * i + 1];
            const double pz = outPos4[4 * i + 2];
            const double px2 = px * px, py2 = py * py, pz2 = pz * pz;
            const double posAbs = sqrt((px2 + py2) + pz2);
            const double r = (posAbs <= 0.00390625) ? 0.00390625 : posAbs;
            double ex = 0.0, ey = 0.0, ez = 0.0;

            if (pot->disk1Type == 1) {
                const double zp  = sqrt(pz2 + pot->disk1_b2);
                const double azp = pot->disk1_a + zp;
                const double rp  = (px2 + py2) + (azp * azp);
                const double rth = stageBCrPow(rp, 1.5);
                ex = (pot->disk1_negM * px) / rth;
                ey = (pot->disk1_negM * py) / rth;
                ez = ((pot->disk1_negM * pz) * azp) / (zp * rth);
            }
            if (pot->disk2Type == 1) {
                const double zp  = sqrt(pz2 + pot->disk2_b2);
                const double azp = pot->disk2_a + zp;
                const double rp  = (px2 + py2) + (azp * azp);
                const double rth = stageBCrPow(rp, 1.5);
                ex = ex + ((pot->disk2_negM * px) / rth);
                ey = ey + ((pot->disk2_negM * py) / rth);
                ez = ez + (((pot->disk2_negM * pz) * azp) / (zp * rth));
            }
            if (pot->haloType == 1) {
                const double zq    = pz / pot->halo_p1;
                const double denom = ((pot->halo_p0 + px2) + py2) + (zq * zq);
                const double k     = pot->halo_p3 / denom;
                ex = ex + (k * px);
                ey = ey + (k * py);
                ez = ez + ((k * pz) / pot->halo_p2);
            } else if (pot->haloType == 2) {
                const double ha   = pot->halo_p0;
                const double ar   = ha + r;
                const double lval = stageBCrLog(ar / ha);
                const double c    = (pot->halo_p1 / (r * r)) * ((lval / r) - (1.0 / ar));
                ex = ex + (c * px);
                ey = ey + (c * py);
                ez = ez + (c * pz);
            }
            if (pot->sphType == 1) {
                const double tmp = pot->sph_scale + r;
                const double s   = pot->sph_negM / (r * (tmp * tmp));
                ex = ex + (s * px);
                ey = ey + (s * py);
                ez = ez + (s * pz);
            } else if (pot->sphType == 2) {
                const double tmp = sqrt(pot->sph_scale2 + (r * r));
                const double s   = pot->sph_negM / stageBCrPow(tmp, 3.0);
                ex = ex + (s * px);
                ey = ey + (s * py);
                ez = ez + (s * pz);
            }
            if (pot->lmcType == 1 || pot->lmcType == 2) {
                const double vx   = lmcX - px;
                const double vy   = lmcY - py;
                const double vz   = lmcZ - pz;
                const double dist = sqrt(((vx * vx) + (vy * vy)) + (vz * vz));
                double ls;
                if (pot->lmcType == 1) {
                    const double tmp = sqrt(pot->lmc_scale2Sq + (dist * dist));
                    ls = pot->lmc_mass / stageBCrPow(tmp, 3.0);
                } else {
                    const double sd  = pot->lmc_scale + dist;
                    const double tmp = sd * sd;
                    ls = pot->lmc_mass / (tmp * dist);
                }
                ex = ex + (vx * ls);
                ey = ey + (vy * ls);
                ez = ez + (vz * ls);
            }
            ax = ax + ex;
            ay = ay + ey;
            az = az + ez;
            outAcc4[4 * i + 0] = ax;
            outAcc4[4 * i + 1] = ay;
            outAcc4[4 * i + 2] = az;
            outAcc4[4 * i + 3] = aw;
        }
        if (doFusedVel) {
            const double dtHalf = 0.5 * dt;
            outVel4[4 * i + 0] = outVel4[4 * i + 0] + ((ax + acc_i1_x) * dtHalf);
            outVel4[4 * i + 1] = outVel4[4 * i + 1] + ((ay + acc_i1_y) * dtHalf);
            outVel4[4 * i + 2] = outVel4[4 * i + 2] + ((az + acc_i1_z) * dtHalf);
            outVel4[4 * i + 3] = 0.0;
        }
    }

    if (doPostLeapfrogPosVel) {
        const double dtHalf = 0.5 * dt;
        for (int i = 0; i < NB_STAGE_B_NBODIES; ++i) {
            const double vx = outVel4[4 * i + 0] + ((outAcc4[4 * i + 0] + acc_i_x) * dtHalf);
            const double vy = outVel4[4 * i + 1] + ((outAcc4[4 * i + 1] + acc_i_y) * dtHalf);
            const double vz = outVel4[4 * i + 2] + ((outAcc4[4 * i + 2] + acc_i_z) * dtHalf);
            outVel4[4 * i + 0] = vx;
            outVel4[4 * i + 1] = vy;
            outVel4[4 * i + 2] = vz;
            outVel4[4 * i + 3] = 0.0;
            outPos4[4 * i + 0] = outPos4[4 * i + 0] + (vx * dt);
            outPos4[4 * i + 1] = outPos4[4 * i + 1] + (vy * dt);
            outPos4[4 * i + 2] = outPos4[4 * i + 2] + (vz * dt);
        }
    }
    if (doPostLeapfrogVel) {
        const double dtHalf = 0.5 * dt;
        for (int i = 0; i < NB_STAGE_B_NBODIES; ++i) {
            outVel4[4 * i + 0] = outVel4[4 * i + 0] + ((outAcc4[4 * i + 0] + acc_i1_x) * dtHalf);
            outVel4[4 * i + 1] = outVel4[4 * i + 1] + ((outAcc4[4 * i + 1] + acc_i1_y) * dtHalf);
            outVel4[4 * i + 2] = outVel4[4 * i + 2] + ((outAcc4[4 * i + 2] + acc_i1_z) * dtHalf);
            outVel4[4 * i + 3] = 0.0;
        }
    }
}

static int runOclStageBSkewedTree(
    const OclApi*    api,
    cl_context       context,
    cl_command_queue queue,
    cl_program       program,
    size_t           gravLocalSize,
    int              injectBitFault,
    int*             outMaxDepth)
{
    static const double kEps2Matrix[9] = {
        0.010, 0.015, 0.025,
        0.015, 0.040, 0.035,
        0.025, 0.035, 0.090
    };
    const int    eps2Size = 3;
    const double eps2Min  = 0.010;
    const double dt       = 0.0025;
    const double accIx = 0.012,  accIy = -0.008, accIz = 0.005;
    const double accI1x = -0.007, accI1y = 0.011, accI1z = -0.004;
    const double realEps  = DBL_EPSILON;
    const size_t wg64     = 64u;
    const size_t wg256    = 256u;
    const size_t gravWg   = gravLocalSize ? gravLocalSize : NB_OCL_LOCAL_SIZE;
    const size_t gravGlob = (((size_t)NB_STAGE_B_NBODIES + gravWg - 1u) / gravWg) * gravWg;

    double initPos4[NB_STAGE_B_NBODIES * 4];
    double initVel4[NB_STAGE_B_NBODIES * 4];
    int    bodyEps2Idx[NB_STAGE_B_NBODIES];
    stageBInitConstellation(initPos4, initVel4, bodyEps2Idx);

    StageBFlatNodeHost cpuNodes[NB_STAGE_B_MAX_NODES];
    StageBFlatQuadHost cpuQuads[NB_STAGE_B_CAP_CELLS];
    StageBFlatNodeHost gpuNodes[NB_STAGE_B_MAX_NODES];
    StageBFlatQuadHost gpuQuads[NB_STAGE_B_CAP_CELLS];
    int    cpuDfs[NB_STAGE_B_NBODIES];
    int    gpuDfs[NB_STAGE_B_NBODIES];
    double cpuPos4[NB_STAGE_B_NBODIES * 4], gpuPos4[NB_STAGE_B_NBODIES * 4];
    double cpuVel4[NB_STAGE_B_NBODIES * 4], gpuVel4[NB_STAGE_B_NBODIES * 4];
    double cpuAcc4[NB_STAGE_B_NBODIES * 4], gpuAcc4[NB_STAGE_B_NBODIES * 4];

    cl_kernel kGrav = NULL, kLfPosVel = NULL, kLfVel = NULL, kExt = NULL;
    cl_kernel kBBox = NULL, kCnt = NULL, kCreate = NULL, kCmp = NULL, kTail = NULL;
    cl_kernel kBu = NULL, kBuR = NULL, kFl = NULL, kFlR = NULL;

    cl_mem bPos = NULL, bVel = NULL, bAcc = NULL, bType = NULL, bEps2 = NULL, bPot = NULL;
    cl_mem bNodes = NULL, bQuads = NULL, bDfs = NULL, bCells = NULL, bState = NULL;
    cl_mem bOctCnt = NULL, bOctLeaf = NULL, bOctChild = NULL;
    cl_mem bActBA = NULL, bActBB = NULL, bActCA = NULL, bActCB = NULL, bBodyOct = NULL;

    cl_int err = CL_SUCCESS;
    int rc = -1;

    kGrav     = api->clCreateKernel(program, NB_OCL_KERNEL_NAME, &err);            if (!kGrav || err != CL_SUCCESS) goto k_fail;
    kLfPosVel = api->clCreateKernel(program, "nbLeapfrogPosVel", &err);            if (!kLfPosVel || err != CL_SUCCESS) goto k_fail;
    kLfVel    = api->clCreateKernel(program, "nbLeapfrogVel", &err);               if (!kLfVel || err != CL_SUCCESS) goto k_fail;
    kExt      = api->clCreateKernel(program, "nbExtAndLmcAdd", &err);              if (!kExt || err != CL_SUCCESS) goto k_fail;
    kBBox     = api->clCreateKernel(program, "nbTreeBBoxInit", &err);              if (!kBBox || err != CL_SUCCESS) goto k_fail;
    kCnt      = api->clCreateKernel(program, "nbTreeLevelCount", &err);            if (!kCnt || err != CL_SUCCESS) goto k_fail;
    kCreate   = api->clCreateKernel(program, "nbTreeLevelCreateCells", &err);      if (!kCreate || err != CL_SUCCESS) goto k_fail;
    kCmp      = api->clCreateKernel(program, "nbTreeLevelCompact", &err);          if (!kCmp || err != CL_SUCCESS) goto k_fail;
    kTail     = api->clCreateKernel(program, "nbTreeTailFinish", &err);            if (!kTail || err != CL_SUCCESS) goto k_fail;
    kBu       = api->clCreateKernel(program, "nbTreeBottomUpCofMQuad", &err);      if (!kBu || err != CL_SUCCESS) goto k_fail;
    kBuR      = api->clCreateKernel(program, "nbTreeBottomUpCofMQuadRange", &err); if (!kBuR || err != CL_SUCCESS) goto k_fail;
    kFl       = api->clCreateKernel(program, "nbTreeTopDownFlatten", &err);        if (!kFl || err != CL_SUCCESS) goto k_fail;
    kFlR      = api->clCreateKernel(program, "nbTreeTopDownFlattenRange", &err);   if (!kFlR || err != CL_SUCCESS) goto k_fail;

    bPos      = api->clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(initPos4), NULL, &err);                         if (!bPos || err != CL_SUCCESS) goto b_fail;
    bVel      = api->clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(initVel4), NULL, &err);                         if (!bVel || err != CL_SUCCESS) goto b_fail;
    bAcc      = api->clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(gpuAcc4), NULL, &err);                          if (!bAcc || err != CL_SUCCESS) goto b_fail;
    bType     = api->clCreateBuffer(context, CL_MEM_READ_ONLY,  sizeof(bodyEps2Idx), NULL, &err);                      if (!bType || err != CL_SUCCESS) goto b_fail;
    bEps2     = api->clCreateBuffer(context, CL_MEM_READ_ONLY,  sizeof(kEps2Matrix), NULL, &err);                      if (!bEps2 || err != CL_SUCCESS) goto b_fail;
    bPot      = api->clCreateBuffer(context, CL_MEM_READ_ONLY,  sizeof(NbGpuPotParams), NULL, &err);                   if (!bPot || err != CL_SUCCESS) goto b_fail;
    bNodes    = api->clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(gpuNodes), NULL, &err);                         if (!bNodes || err != CL_SUCCESS) goto b_fail;
    bQuads    = api->clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(gpuQuads), NULL, &err);                         if (!bQuads || err != CL_SUCCESS) goto b_fail;
    bDfs      = api->clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(gpuDfs), NULL, &err);                           if (!bDfs || err != CL_SUCCESS) goto b_fail;
    bCells    = api->clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)NB_STAGE_B_CAP_CELLS * 176u, NULL, &err);      if (!bCells || err != CL_SUCCESS) goto b_fail;
    bState    = api->clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(GpuTreeStateHost), NULL, &err);                 if (!bState || err != CL_SUCCESS) goto b_fail;
    bOctCnt   = api->clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)NB_STAGE_B_CAP_CELLS * 8u * sizeof(int), NULL, &err); if (!bOctCnt || err != CL_SUCCESS) goto b_fail;
    bOctLeaf  = api->clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)NB_STAGE_B_CAP_CELLS * 8u * sizeof(int), NULL, &err); if (!bOctLeaf || err != CL_SUCCESS) goto b_fail;
    bOctChild = api->clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)NB_STAGE_B_CAP_CELLS * 8u * sizeof(int), NULL, &err); if (!bOctChild || err != CL_SUCCESS) goto b_fail;
    bActBA    = api->clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)NB_STAGE_B_NBODIES * sizeof(int), NULL, &err); if (!bActBA || err != CL_SUCCESS) goto b_fail;
    bActBB    = api->clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)NB_STAGE_B_NBODIES * sizeof(int), NULL, &err); if (!bActBB || err != CL_SUCCESS) goto b_fail;
    bActCA    = api->clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)NB_STAGE_B_NBODIES * sizeof(int), NULL, &err); if (!bActCA || err != CL_SUCCESS) goto b_fail;
    bActCB    = api->clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)NB_STAGE_B_NBODIES * sizeof(int), NULL, &err); if (!bActCB || err != CL_SUCCESS) goto b_fail;
    bBodyOct  = api->clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)NB_STAGE_B_NBODIES * sizeof(unsigned char), NULL, &err); if (!bBodyOct || err != CL_SUCCESS) goto b_fail;

    err = api->clEnqueueWriteBuffer(queue, bType, CL_FALSE, 0, sizeof(bodyEps2Idx), bodyEps2Idx, 0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;
    err = api->clEnqueueWriteBuffer(queue, bEps2, CL_FALSE, 0, sizeof(kEps2Matrix), kEps2Matrix, 0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;

    for (int pass = 0; pass < 2; ++pass) {
        const int    useQuad   = (pass == 0) ? 1 : 0;
        const int    criterion = (pass == 0) ? 0 : 1; /* 0=TreeCode, 1=SW93 */
        const double theta     = (pass == 0) ? 1.0 : 0.8;
        const double lmcX      = (pass == 0) ?  15.5  : -18.0;
        const double lmcY      = (pass == 0) ? -22.25 :  14.5;
        const double lmcZ      = (pass == 0) ?   9.75 : -11.25;
        const int    doFusedV  = (pass == 0) ? 1 : 0;
        const int    doPostPV  = (pass == 0) ? 1 : 0;
        const int    doPostV   = (pass == 0) ? 0 : 1;

        NbGpuPotParams pot;
        memset(&pot, 0, sizeof(pot));
        pot.hasExt = 1;
        if (pass == 0) {
            /* Pass 1: Disk1 MN + Disk2 MN + NFW Halo (cr_log) + Plummer Sph (cr_pow3) + Plummer LMC (cr_pow3) */
            pot.disk1Type = 1; pot.disk1_a = 6.5; pot.disk1_b2 = 0.0676; pot.disk1_negM = -445865.888;
            pot.disk2Type = 1; pot.disk2_a = 3.2; pot.disk2_b2 = 0.0900; pot.disk2_negM = -112500.0;
            pot.haloType  = 2; pot.halo_p0 = 15.0; pot.halo_p1 = -850000.0;
            pot.sphType   = 2; pot.sph_scale = 0.7; pot.sph_scale2 = 0.49; pot.sph_negM = -152954.402;
            pot.lmcType   = 1; pot.lmc_mass = 65000.0; pot.lmc_scale = 8.5; pot.lmc_scale2Sq = 72.25;
        } else {
            /* Pass 2: Disk1 MN + Logarithmic Halo + Hernquist Sph + Hernquist LMC */
            pot.disk1Type = 1; pot.disk1_a = 6.5; pot.disk1_b2 = 0.0676; pot.disk1_negM = -445865.888;
            pot.haloType  = 1; pot.halo_p0 = 144.0; pot.halo_p1 = 0.9; pot.halo_p2 = 0.81; pot.halo_p3 = -10800.0;
            pot.sphType   = 1; pot.sph_scale = 0.7; pot.sph_negM = -152954.402;
            pot.lmcType   = 2; pot.lmc_mass = 50000.0; pot.lmc_scale = 10.0; pot.lmc_scale2Sq = 100.0;
        }

        int    cpuNNodes = 0, cpuNQuads = 0, cpuMaxDepth = 0;
        double cpuRsize = 0.0;
        stageBRunCpuRefPass(initPos4, initVel4, bodyEps2Idx, kEps2Matrix, eps2Size, eps2Min,
                            &pot, useQuad, criterion, theta, lmcX, lmcY, lmcZ,
                            doFusedV, doPostPV, doPostV, dt,
                            accIx, accIy, accIz, accI1x, accI1y, accI1z,
                            cpuNodes, &cpuNNodes, cpuQuads, &cpuNQuads, cpuDfs,
                            &cpuRsize, &cpuMaxDepth, cpuPos4, cpuVel4, cpuAcc4);

        GpuTreeStateHost stInit;
        memset(&stInit, 0, sizeof(stInit));
        stInit.rsize = 1.0;

        err = api->clEnqueueWriteBuffer(queue, bPos,   CL_FALSE, 0, sizeof(initPos4), initPos4, 0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;
        err = api->clEnqueueWriteBuffer(queue, bVel,   CL_FALSE, 0, sizeof(initVel4), initVel4, 0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;
        err = api->clEnqueueWriteBuffer(queue, bPot,   CL_FALSE, 0, sizeof(pot),      &pot,     0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;
        err = api->clEnqueueWriteBuffer(queue, bState, CL_FALSE, 0, sizeof(stInit),   &stInit,  0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;

        /* 1. BBoxReduce + root init */
        cl_int nArg = NB_STAGE_B_NBODIES;
        err  = api->clSetKernelArg(kBBox, 0, sizeof(cl_mem), &bPos);
        err |= api->clSetKernelArg(kBBox, 1, sizeof(cl_mem), &bCells);
        err |= api->clSetKernelArg(kBBox, 2, sizeof(cl_mem), &bOctCnt);
        err |= api->clSetKernelArg(kBBox, 3, sizeof(cl_mem), &bActBA);
        err |= api->clSetKernelArg(kBBox, 4, sizeof(cl_mem), &bActCA);
        err |= api->clSetKernelArg(kBBox, 5, sizeof(cl_mem), &bState);
        err |= api->clSetKernelArg(kBBox, 6, sizeof(cl_int), &nArg);
        if (err != CL_SUCCESS) goto exec_fail;
        err = api->clEnqueueNDRangeKernel(queue, kBBox, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
        if (err != CL_SUCCESS) goto exec_fail;

        /* 2. Multi-kernel top-down d=0..13 + single-WG nbTreeTailFinish d=14..maxDepth (>17) */
        const int dSplit = 14;
        const cl_int capCellsArg = NB_STAGE_B_CAP_CELLS;
        for (int d = 0; d < dSplit; ++d) {
            cl_mem actBIn  = (d & 1) ? bActBB : bActBA;
            cl_mem actCIn  = (d & 1) ? bActCB : bActCA;
            cl_mem actBOut = (d & 1) ? bActBA : bActBB;
            cl_mem actCOut = (d & 1) ? bActCA : bActCB;
            cl_int lvlArg  = (cl_int)d;

            err  = api->clSetKernelArg(kCnt, 0, sizeof(cl_mem), &bPos);
            err |= api->clSetKernelArg(kCnt, 1, sizeof(cl_mem), &bCells);
            err |= api->clSetKernelArg(kCnt, 2, sizeof(cl_mem), &actBIn);
            err |= api->clSetKernelArg(kCnt, 3, sizeof(cl_mem), &actCIn);
            err |= api->clSetKernelArg(kCnt, 4, sizeof(cl_mem), &bBodyOct);
            err |= api->clSetKernelArg(kCnt, 5, sizeof(cl_mem), &bOctCnt);
            err |= api->clSetKernelArg(kCnt, 6, sizeof(cl_mem), &bOctLeaf);
            err |= api->clSetKernelArg(kCnt, 7, sizeof(cl_mem), &bState);
            err |= api->clSetKernelArg(kCnt, 8, sizeof(cl_int), &lvlArg);
            if (err != CL_SUCCESS) goto exec_fail;
            err = api->clEnqueueNDRangeKernel(queue, kCnt, 1u, NULL, &wg64, &wg64, 0, NULL, NULL);
            if (err != CL_SUCCESS) goto exec_fail;

            err  = api->clSetKernelArg(kCreate, 0, sizeof(cl_mem), &bCells);
            err |= api->clSetKernelArg(kCreate, 1, sizeof(cl_mem), &bOctCnt);
            err |= api->clSetKernelArg(kCreate, 2, sizeof(cl_mem), &bOctLeaf);
            err |= api->clSetKernelArg(kCreate, 3, sizeof(cl_mem), &bOctChild);
            err |= api->clSetKernelArg(kCreate, 4, sizeof(cl_mem), &bState);
            err |= api->clSetKernelArg(kCreate, 5, sizeof(cl_int), &lvlArg);
            err |= api->clSetKernelArg(kCreate, 6, sizeof(cl_int), &capCellsArg);
            err |= api->clSetKernelArg(kCreate, 7, sizeof(double), &realEps);
            if (err != CL_SUCCESS) goto exec_fail;
            err = api->clEnqueueNDRangeKernel(queue, kCreate, 1u, NULL, &wg64, &wg64, 0, NULL, NULL);
            if (err != CL_SUCCESS) goto exec_fail;

            err  = api->clSetKernelArg(kCmp, 0, sizeof(cl_mem), &actBIn);
            err |= api->clSetKernelArg(kCmp, 1, sizeof(cl_mem), &actCIn);
            err |= api->clSetKernelArg(kCmp, 2, sizeof(cl_mem), &bBodyOct);
            err |= api->clSetKernelArg(kCmp, 3, sizeof(cl_mem), &bOctChild);
            err |= api->clSetKernelArg(kCmp, 4, sizeof(cl_mem), &actBOut);
            err |= api->clSetKernelArg(kCmp, 5, sizeof(cl_mem), &actCOut);
            err |= api->clSetKernelArg(kCmp, 6, sizeof(cl_mem), &bState);
            err |= api->clSetKernelArg(kCmp, 7, sizeof(cl_int), &lvlArg);
            if (err != CL_SUCCESS) goto exec_fail;
            err = api->clEnqueueNDRangeKernel(queue, kCmp, 1u, NULL, &wg64, &wg64, 0, NULL, NULL);
            if (err != CL_SUCCESS) goto exec_fail;
        }

        {
            cl_int startArg = (cl_int)dSplit;
            err  = api->clSetKernelArg(kTail,  0, sizeof(cl_mem), &bPos);
            err |= api->clSetKernelArg(kTail,  1, sizeof(cl_mem), &bCells);
            err |= api->clSetKernelArg(kTail,  2, sizeof(cl_mem), &bActBA);
            err |= api->clSetKernelArg(kTail,  3, sizeof(cl_mem), &bActCA);
            err |= api->clSetKernelArg(kTail,  4, sizeof(cl_mem), &bActBB);
            err |= api->clSetKernelArg(kTail,  5, sizeof(cl_mem), &bActCB);
            err |= api->clSetKernelArg(kTail,  6, sizeof(cl_mem), &bBodyOct);
            err |= api->clSetKernelArg(kTail,  7, sizeof(cl_mem), &bOctCnt);
            err |= api->clSetKernelArg(kTail,  8, sizeof(cl_mem), &bOctLeaf);
            err |= api->clSetKernelArg(kTail,  9, sizeof(cl_mem), &bOctChild);
            err |= api->clSetKernelArg(kTail, 10, sizeof(cl_mem), &bState);
            err |= api->clSetKernelArg(kTail, 11, sizeof(cl_int), &startArg);
            err |= api->clSetKernelArg(kTail, 12, sizeof(cl_int), &capCellsArg);
            err |= api->clSetKernelArg(kTail, 13, sizeof(double), &realEps);
            if (err != CL_SUCCESS) goto exec_fail;
            err = api->clEnqueueNDRangeKernel(queue, kTail, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
            if (err != CL_SUCCESS) goto exec_fail;
        }

        GpuTreeStateHost st;
        memset(&st, 0, sizeof(st));
        err = api->clEnqueueReadBuffer(queue, bState, CL_TRUE, 0, sizeof(st), &st, 0, NULL, NULL);
        if (err != CL_SUCCESS) goto exec_fail;

        if (st.status[2] != 0 || st.status[3] != 0 ||
            stageBDoubleBits(st.rsize) != stageBDoubleBits(cpuRsize) ||
            st.maxDepth != cpuMaxDepth || st.maxDepth <= 17 ||
            st.maxDepth >= NB_GPU_MAX_LEVELS - 1) {
            fprintf(stderr,
                    "[nbody_ocl] Stage B canary FAILED (useQuad=%d): tree state mismatch (rsize=%.1f/%.1f depth=%d/%d status=[%d,%d,%d,%d]); failing closed to CPU.\n",
                    useQuad, st.rsize, cpuRsize, st.maxDepth, cpuMaxDepth,
                    st.status[0], st.status[1], st.status[2], st.status[3]);
            goto cleanup;
        }

        const int nNodes = st.nTotalCells + st.nActiveRoot;
        const int nQuads = useQuad ? st.nTotalCells : 0;
        if (nNodes != cpuNNodes || nQuads != cpuNQuads ||
            nNodes > NB_STAGE_B_MAX_NODES || nQuads > NB_STAGE_B_CAP_CELLS) {
            fprintf(stderr,
                    "[nbody_ocl] Stage B canary FAILED (useQuad=%d): node/quad count mismatch (nodes=%d/%d quads=%d/%d); failing closed to CPU.\n",
                    useQuad, nNodes, cpuNNodes, nQuads, cpuNQuads);
            goto cleanup;
        }
        if (pass == 0 && outMaxDepth) {
            *outMaxDepth = st.maxDepth;
        }

        /* 3. Bottom-up CofM + Quad: Pass 0 uses Range kernels; Pass 1 also exercises per-level kernel */
        cl_int critArg = (cl_int)criterion;
        cl_int quadArg = (cl_int)useQuad;
        if (pass == 0) {
            const int ranges[2][2] = { { st.maxDepth, 3 }, { 2, 0 } };
            for (int r = 0; r < 2; ++r) {
                cl_int dHi = (cl_int)ranges[r][0], dLo = (cl_int)ranges[r][1];
                err  = api->clSetKernelArg(kBuR, 0, sizeof(cl_mem), &bPos);
                err |= api->clSetKernelArg(kBuR, 1, sizeof(cl_mem), &bCells);
                err |= api->clSetKernelArg(kBuR, 2, sizeof(cl_mem), &bState);
                err |= api->clSetKernelArg(kBuR, 3, sizeof(cl_int), &dHi);
                err |= api->clSetKernelArg(kBuR, 4, sizeof(cl_int), &dLo);
                err |= api->clSetKernelArg(kBuR, 5, sizeof(cl_int), &critArg);
                err |= api->clSetKernelArg(kBuR, 6, sizeof(double), &theta);
                err |= api->clSetKernelArg(kBuR, 7, sizeof(cl_int), &quadArg);
                if (err != CL_SUCCESS) goto exec_fail;
                err = api->clEnqueueNDRangeKernel(queue, kBuR, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
                if (err != CL_SUCCESS) goto exec_fail;
            }
        } else {
            {
                cl_int dHi = (cl_int)st.maxDepth, dLo = 11;
                err  = api->clSetKernelArg(kBuR, 0, sizeof(cl_mem), &bPos);
                err |= api->clSetKernelArg(kBuR, 1, sizeof(cl_mem), &bCells);
                err |= api->clSetKernelArg(kBuR, 2, sizeof(cl_mem), &bState);
                err |= api->clSetKernelArg(kBuR, 3, sizeof(cl_int), &dHi);
                err |= api->clSetKernelArg(kBuR, 4, sizeof(cl_int), &dLo);
                err |= api->clSetKernelArg(kBuR, 5, sizeof(cl_int), &critArg);
                err |= api->clSetKernelArg(kBuR, 6, sizeof(double), &theta);
                err |= api->clSetKernelArg(kBuR, 7, sizeof(cl_int), &quadArg);
                if (err != CL_SUCCESS) goto exec_fail;
                err = api->clEnqueueNDRangeKernel(queue, kBuR, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
                if (err != CL_SUCCESS) goto exec_fail;
            }
            for (int d = 10; d >= 3; --d) {
                if (st.levelCount[d] <= 0) continue;
                cl_int lvlArg = (cl_int)d;
                err  = api->clSetKernelArg(kBu, 0, sizeof(cl_mem), &bPos);
                err |= api->clSetKernelArg(kBu, 1, sizeof(cl_mem), &bCells);
                err |= api->clSetKernelArg(kBu, 2, sizeof(cl_mem), &bState);
                err |= api->clSetKernelArg(kBu, 3, sizeof(cl_int), &lvlArg);
                err |= api->clSetKernelArg(kBu, 4, sizeof(cl_int), &critArg);
                err |= api->clSetKernelArg(kBu, 5, sizeof(double), &theta);
                err |= api->clSetKernelArg(kBu, 6, sizeof(cl_int), &quadArg);
                if (err != CL_SUCCESS) goto exec_fail;
                err = api->clEnqueueNDRangeKernel(queue, kBu, 1u, NULL, &wg64, &wg64, 0, NULL, NULL);
                if (err != CL_SUCCESS) goto exec_fail;
            }
            {
                cl_int dHi = 2, dLo = 0;
                err  = api->clSetKernelArg(kBuR, 0, sizeof(cl_mem), &bPos);
                err |= api->clSetKernelArg(kBuR, 1, sizeof(cl_mem), &bCells);
                err |= api->clSetKernelArg(kBuR, 2, sizeof(cl_mem), &bState);
                err |= api->clSetKernelArg(kBuR, 3, sizeof(cl_int), &dHi);
                err |= api->clSetKernelArg(kBuR, 4, sizeof(cl_int), &dLo);
                err |= api->clSetKernelArg(kBuR, 5, sizeof(cl_int), &critArg);
                err |= api->clSetKernelArg(kBuR, 6, sizeof(double), &theta);
                err |= api->clSetKernelArg(kBuR, 7, sizeof(cl_int), &quadArg);
                if (err != CL_SUCCESS) goto exec_fail;
                err = api->clEnqueueNDRangeKernel(queue, kBuR, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
                if (err != CL_SUCCESS) goto exec_fail;
            }
        }

        /* 4. Top-down DFS Flatten: Pass 0 uses Range kernels; Pass 1 also exercises per-level kernel */
        if (pass == 0) {
            const int ranges[2][2] = { { 0, 2 }, { 3, st.maxDepth } };
            for (int r = 0; r < 2; ++r) {
                cl_int dLo = (cl_int)ranges[r][0], dHi = (cl_int)ranges[r][1];
                err  = api->clSetKernelArg(kFlR, 0, sizeof(cl_mem), &bPos);
                err |= api->clSetKernelArg(kFlR, 1, sizeof(cl_mem), &bType);
                err |= api->clSetKernelArg(kFlR, 2, sizeof(cl_mem), &bCells);
                err |= api->clSetKernelArg(kFlR, 3, sizeof(cl_mem), &bNodes);
                err |= api->clSetKernelArg(kFlR, 4, sizeof(cl_mem), &bQuads);
                err |= api->clSetKernelArg(kFlR, 5, sizeof(cl_mem), &bDfs);
                err |= api->clSetKernelArg(kFlR, 6, sizeof(cl_mem), &bState);
                err |= api->clSetKernelArg(kFlR, 7, sizeof(cl_int), &dLo);
                err |= api->clSetKernelArg(kFlR, 8, sizeof(cl_int), &dHi);
                err |= api->clSetKernelArg(kFlR, 9, sizeof(cl_int), &quadArg);
                if (err != CL_SUCCESS) goto exec_fail;
                err = api->clEnqueueNDRangeKernel(queue, kFlR, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
                if (err != CL_SUCCESS) goto exec_fail;
            }
        } else {
            {
                cl_int dLo = 0, dHi = 2;
                err  = api->clSetKernelArg(kFlR, 0, sizeof(cl_mem), &bPos);
                err |= api->clSetKernelArg(kFlR, 1, sizeof(cl_mem), &bType);
                err |= api->clSetKernelArg(kFlR, 2, sizeof(cl_mem), &bCells);
                err |= api->clSetKernelArg(kFlR, 3, sizeof(cl_mem), &bNodes);
                err |= api->clSetKernelArg(kFlR, 4, sizeof(cl_mem), &bQuads);
                err |= api->clSetKernelArg(kFlR, 5, sizeof(cl_mem), &bDfs);
                err |= api->clSetKernelArg(kFlR, 6, sizeof(cl_mem), &bState);
                err |= api->clSetKernelArg(kFlR, 7, sizeof(cl_int), &dLo);
                err |= api->clSetKernelArg(kFlR, 8, sizeof(cl_int), &dHi);
                err |= api->clSetKernelArg(kFlR, 9, sizeof(cl_int), &quadArg);
                if (err != CL_SUCCESS) goto exec_fail;
                err = api->clEnqueueNDRangeKernel(queue, kFlR, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
                if (err != CL_SUCCESS) goto exec_fail;
            }
            for (int d = 3; d <= 10; ++d) {
                if (st.levelCount[d] <= 0) continue;
                cl_int lvlArg = (cl_int)d;
                err  = api->clSetKernelArg(kFl, 0, sizeof(cl_mem), &bPos);
                err |= api->clSetKernelArg(kFl, 1, sizeof(cl_mem), &bType);
                err |= api->clSetKernelArg(kFl, 2, sizeof(cl_mem), &bCells);
                err |= api->clSetKernelArg(kFl, 3, sizeof(cl_mem), &bNodes);
                err |= api->clSetKernelArg(kFl, 4, sizeof(cl_mem), &bQuads);
                err |= api->clSetKernelArg(kFl, 5, sizeof(cl_mem), &bDfs);
                err |= api->clSetKernelArg(kFl, 6, sizeof(cl_mem), &bState);
                err |= api->clSetKernelArg(kFl, 7, sizeof(cl_int), &lvlArg);
                err |= api->clSetKernelArg(kFl, 8, sizeof(cl_int), &quadArg);
                if (err != CL_SUCCESS) goto exec_fail;
                err = api->clEnqueueNDRangeKernel(queue, kFl, 1u, NULL, &wg64, &wg64, 0, NULL, NULL);
                if (err != CL_SUCCESS) goto exec_fail;
            }
            {
                cl_int dLo = 11, dHi = (cl_int)st.maxDepth;
                err  = api->clSetKernelArg(kFlR, 0, sizeof(cl_mem), &bPos);
                err |= api->clSetKernelArg(kFlR, 1, sizeof(cl_mem), &bType);
                err |= api->clSetKernelArg(kFlR, 2, sizeof(cl_mem), &bCells);
                err |= api->clSetKernelArg(kFlR, 3, sizeof(cl_mem), &bNodes);
                err |= api->clSetKernelArg(kFlR, 4, sizeof(cl_mem), &bQuads);
                err |= api->clSetKernelArg(kFlR, 5, sizeof(cl_mem), &bDfs);
                err |= api->clSetKernelArg(kFlR, 6, sizeof(cl_mem), &bState);
                err |= api->clSetKernelArg(kFlR, 7, sizeof(cl_int), &dLo);
                err |= api->clSetKernelArg(kFlR, 8, sizeof(cl_int), &dHi);
                err |= api->clSetKernelArg(kFlR, 9, sizeof(cl_int), &quadArg);
                if (err != CL_SUCCESS) goto exec_fail;
                err = api->clEnqueueNDRangeKernel(queue, kFlR, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
                if (err != CL_SUCCESS) goto exec_fail;
            }
        }

        /* 5. nbGravity_flat */
        {
            cl_int nNodesArg = (cl_int)nNodes, nQuadsArg = (cl_int)nQuads;
            cl_int eps2SzArg = (cl_int)eps2Size;
            err  = api->clSetKernelArg(kGrav,  0, sizeof(cl_mem), &bNodes);
            err |= api->clSetKernelArg(kGrav,  1, sizeof(cl_int), &nNodesArg);
            err |= api->clSetKernelArg(kGrav,  2, sizeof(cl_mem), &bQuads);
            err |= api->clSetKernelArg(kGrav,  3, sizeof(cl_int), &nQuadsArg);
            err |= api->clSetKernelArg(kGrav,  4, sizeof(cl_mem), &bDfs);
            err |= api->clSetKernelArg(kGrav,  5, sizeof(cl_mem), &bPos);
            err |= api->clSetKernelArg(kGrav,  6, sizeof(cl_mem), &bType);
            err |= api->clSetKernelArg(kGrav,  7, sizeof(cl_int), &nArg);
            err |= api->clSetKernelArg(kGrav,  8, sizeof(cl_mem), &bEps2);
            err |= api->clSetKernelArg(kGrav,  9, sizeof(cl_int), &eps2SzArg);
            err |= api->clSetKernelArg(kGrav, 10, sizeof(double), &eps2Min);
            err |= api->clSetKernelArg(kGrav, 11, sizeof(cl_int), &quadArg);
            err |= api->clSetKernelArg(kGrav, 12, sizeof(cl_mem), &bAcc);
            if (err != CL_SUCCESS) goto exec_fail;
            err = api->clEnqueueNDRangeKernel(queue, kGrav, 1u, NULL, &gravGlob, &gravWg, 0, NULL, NULL);
            if (err != CL_SUCCESS) goto exec_fail;
        }

        /* 6. nbExtAndLmcAdd */
        {
            cl_int doLfArg = (cl_int)doFusedV;
            err  = api->clSetKernelArg(kExt,  0, sizeof(cl_mem), &bPos);
            err |= api->clSetKernelArg(kExt,  1, sizeof(cl_mem), &bVel);
            err |= api->clSetKernelArg(kExt,  2, sizeof(cl_mem), &bAcc);
            err |= api->clSetKernelArg(kExt,  3, sizeof(cl_mem), &bPot);
            err |= api->clSetKernelArg(kExt,  4, sizeof(cl_mem), &bState);
            err |= api->clSetKernelArg(kExt,  5, sizeof(cl_int), &nArg);
            err |= api->clSetKernelArg(kExt,  6, sizeof(double), &lmcX);
            err |= api->clSetKernelArg(kExt,  7, sizeof(double), &lmcY);
            err |= api->clSetKernelArg(kExt,  8, sizeof(double), &lmcZ);
            err |= api->clSetKernelArg(kExt,  9, sizeof(cl_int), &doLfArg);
            err |= api->clSetKernelArg(kExt, 10, sizeof(double), &dt);
            err |= api->clSetKernelArg(kExt, 11, sizeof(double), &accI1x);
            err |= api->clSetKernelArg(kExt, 12, sizeof(double), &accI1y);
            err |= api->clSetKernelArg(kExt, 13, sizeof(double), &accI1z);
            if (err != CL_SUCCESS) goto exec_fail;
            err = api->clEnqueueNDRangeKernel(queue, kExt, 1u, NULL, &wg64, &wg64, 0, NULL, NULL);
            if (err != CL_SUCCESS) goto exec_fail;
        }

        /* 7. nbLeapfrogPosVel (Pass 0) / nbLeapfrogVel (Pass 1) */
        if (doPostPV) {
            err  = api->clSetKernelArg(kLfPosVel, 0, sizeof(cl_mem), &bPos);
            err |= api->clSetKernelArg(kLfPosVel, 1, sizeof(cl_mem), &bVel);
            err |= api->clSetKernelArg(kLfPosVel, 2, sizeof(cl_mem), &bAcc);
            err |= api->clSetKernelArg(kLfPosVel, 3, sizeof(cl_int), &nArg);
            err |= api->clSetKernelArg(kLfPosVel, 4, sizeof(double), &dt);
            err |= api->clSetKernelArg(kLfPosVel, 5, sizeof(double), &accIx);
            err |= api->clSetKernelArg(kLfPosVel, 6, sizeof(double), &accIy);
            err |= api->clSetKernelArg(kLfPosVel, 7, sizeof(double), &accIz);
            if (err != CL_SUCCESS) goto exec_fail;
            err = api->clEnqueueNDRangeKernel(queue, kLfPosVel, 1u, NULL, &wg64, &wg64, 0, NULL, NULL);
            if (err != CL_SUCCESS) goto exec_fail;
        }
        if (doPostV) {
            err  = api->clSetKernelArg(kLfVel, 0, sizeof(cl_mem), &bVel);
            err |= api->clSetKernelArg(kLfVel, 1, sizeof(cl_mem), &bAcc);
            err |= api->clSetKernelArg(kLfVel, 2, sizeof(cl_int), &nArg);
            err |= api->clSetKernelArg(kLfVel, 3, sizeof(double), &dt);
            err |= api->clSetKernelArg(kLfVel, 4, sizeof(double), &accI1x);
            err |= api->clSetKernelArg(kLfVel, 5, sizeof(double), &accI1y);
            err |= api->clSetKernelArg(kLfVel, 6, sizeof(double), &accI1z);
            if (err != CL_SUCCESS) goto exec_fail;
            err = api->clEnqueueNDRangeKernel(queue, kLfVel, 1u, NULL, &wg64, &wg64, 0, NULL, NULL);
            if (err != CL_SUCCESS) goto exec_fail;
        }

        /* Read back all outputs and verify 0/64 exact bit-for-bit memcmp */
        err = api->clEnqueueReadBuffer(queue, bNodes, CL_FALSE, 0, (size_t)nNodes * sizeof(StageBFlatNodeHost), gpuNodes, 0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;
        if (useQuad && nQuads > 0) {
            err = api->clEnqueueReadBuffer(queue, bQuads, CL_FALSE, 0, (size_t)nQuads * sizeof(StageBFlatQuadHost), gpuQuads, 0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;
        }
        err = api->clEnqueueReadBuffer(queue, bDfs,   CL_FALSE, 0, sizeof(gpuDfs),  gpuDfs,  0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;
        err = api->clEnqueueReadBuffer(queue, bAcc,   CL_FALSE, 0, sizeof(gpuAcc4), gpuAcc4, 0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;
        err = api->clEnqueueReadBuffer(queue, bVel,   CL_FALSE, 0, sizeof(gpuVel4), gpuVel4, 0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;
        err = api->clEnqueueReadBuffer(queue, bPos,   CL_FALSE, 0, sizeof(gpuPos4), gpuPos4, 0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;
        err = api->clEnqueueReadBuffer(queue, bState, CL_TRUE,  0, sizeof(st),      &st,     0, NULL, NULL); if (err != CL_SUCCESS) goto exec_fail;

        if (pass == 0 && injectBitFault) {
            uint64_t bits = stageBDoubleBits(gpuAcc4[0]);
            bits ^= 1ULL;
            memcpy(&gpuAcc4[0], &bits, sizeof(bits));
        }

        if (st.status[0] != 0 || st.status[1] != 0 || st.status[2] != 0 || st.status[3] != 0) {
            fprintf(stderr,
                    "[nbody_ocl] Stage B canary FAILED (useQuad=%d): unexpected status=[%d,%d,%d,%d]; failing closed to CPU.\n",
                    useQuad, st.status[0], st.status[1], st.status[2], st.status[3]);
            goto cleanup;
        }
        if (memcmp(gpuNodes, cpuNodes, (size_t)nNodes * sizeof(StageBFlatNodeHost)) != 0) {
            fprintf(stderr, "[nbody_ocl] Stage B canary FAILED (useQuad=%d): FlatNode[] mismatch; failing closed to CPU.\n", useQuad);
            goto cleanup;
        }
        if (useQuad && nQuads > 0 &&
            memcmp(gpuQuads, cpuQuads, (size_t)nQuads * sizeof(StageBFlatQuadHost)) != 0) {
            fprintf(stderr, "[nbody_ocl] Stage B canary FAILED (useQuad=%d): FlatQuad[] mismatch; failing closed to CPU.\n", useQuad);
            goto cleanup;
        }
        if (memcmp(gpuDfs, cpuDfs, sizeof(gpuDfs)) != 0) {
            fprintf(stderr, "[nbody_ocl] Stage B canary FAILED (useQuad=%d): dfsBodyOrder[] mismatch; failing closed to CPU.\n", useQuad);
            goto cleanup;
        }
        for (int i = 0; i < NB_STAGE_B_NBODIES; ++i) {
            if (memcmp(&gpuAcc4[4 * i], &cpuAcc4[4 * i], 4u * sizeof(double)) != 0) {
                fprintf(stderr,
                        "[nbody_ocl] Stage B canary FAILED (useQuad=%d): acc4 mismatch at body %d (cpu.x=0x%016" PRIx64 " gpu.x=0x%016" PRIx64 "); failing closed to CPU.\n",
                        useQuad, i, stageBDoubleBits(cpuAcc4[4 * i]), stageBDoubleBits(gpuAcc4[4 * i]));
                goto cleanup;
            }
            if (memcmp(&gpuVel4[4 * i], &cpuVel4[4 * i], 4u * sizeof(double)) != 0) {
                fprintf(stderr,
                        "[nbody_ocl] Stage B canary FAILED (useQuad=%d): vel4 mismatch at body %d (cpu.x=0x%016" PRIx64 " gpu.x=0x%016" PRIx64 "); failing closed to CPU.\n",
                        useQuad, i, stageBDoubleBits(cpuVel4[4 * i]), stageBDoubleBits(gpuVel4[4 * i]));
                goto cleanup;
            }
            if (memcmp(&gpuPos4[4 * i], &cpuPos4[4 * i], 4u * sizeof(double)) != 0) {
                fprintf(stderr,
                        "[nbody_ocl] Stage B canary FAILED (useQuad=%d): pos4 mismatch at body %d (cpu.x=0x%016" PRIx64 " gpu.x=0x%016" PRIx64 "); failing closed to CPU.\n",
                        useQuad, i, stageBDoubleBits(cpuPos4[4 * i]), stageBDoubleBits(gpuPos4[4 * i]));
                goto cleanup;
            }
        }
    }

    rc = 0;
    goto cleanup;

k_fail:
    fprintf(stderr, "[nbody_ocl] Stage B canary FAILED: clCreateKernel error (%s, %d); failing closed to CPU.\n",
            oclErrStr(err), (int)err);
    goto cleanup;

b_fail:
    fprintf(stderr, "[nbody_ocl] Stage B canary FAILED: clCreateBuffer error (%s, %d); failing closed to CPU.\n",
            oclErrStr(err), (int)err);
    goto cleanup;

exec_fail:
    fprintf(stderr, "[nbody_ocl] Stage B canary FAILED: dispatch/readback error (%s, %d); failing closed to CPU.\n",
            oclErrStr(err), (int)err);
    if (queue && api->clFinish) {
        (void)api->clFinish(queue);
    }

cleanup:
    if (bBodyOct)  (void)api->clReleaseMemObject(bBodyOct);
    if (bActCB)    (void)api->clReleaseMemObject(bActCB);
    if (bActCA)    (void)api->clReleaseMemObject(bActCA);
    if (bActBB)    (void)api->clReleaseMemObject(bActBB);
    if (bActBA)    (void)api->clReleaseMemObject(bActBA);
    if (bOctChild) (void)api->clReleaseMemObject(bOctChild);
    if (bOctLeaf)  (void)api->clReleaseMemObject(bOctLeaf);
    if (bOctCnt)   (void)api->clReleaseMemObject(bOctCnt);
    if (bState)    (void)api->clReleaseMemObject(bState);
    if (bCells)    (void)api->clReleaseMemObject(bCells);
    if (bDfs)      (void)api->clReleaseMemObject(bDfs);
    if (bQuads)    (void)api->clReleaseMemObject(bQuads);
    if (bNodes)    (void)api->clReleaseMemObject(bNodes);
    if (bPot)      (void)api->clReleaseMemObject(bPot);
    if (bEps2)     (void)api->clReleaseMemObject(bEps2);
    if (bType)     (void)api->clReleaseMemObject(bType);
    if (bAcc)      (void)api->clReleaseMemObject(bAcc);
    if (bVel)      (void)api->clReleaseMemObject(bVel);
    if (bPos)      (void)api->clReleaseMemObject(bPos);
    if (kFlR)      (void)api->clReleaseKernel(kFlR);
    if (kFl)       (void)api->clReleaseKernel(kFl);
    if (kBuR)      (void)api->clReleaseKernel(kBuR);
    if (kBu)       (void)api->clReleaseKernel(kBu);
    if (kTail)     (void)api->clReleaseKernel(kTail);
    if (kCmp)      (void)api->clReleaseKernel(kCmp);
    if (kCreate)   (void)api->clReleaseKernel(kCreate);
    if (kCnt)      (void)api->clReleaseKernel(kCnt);
    if (kBBox)     (void)api->clReleaseKernel(kBBox);
    if (kExt)      (void)api->clReleaseKernel(kExt);
    if (kLfVel)    (void)api->clReleaseKernel(kLfVel);
    if (kLfPosVel) (void)api->clReleaseKernel(kLfPosVel);
    if (kGrav)     (void)api->clReleaseKernel(kGrav);
    return rc;
}

static cl_program tryLoadCachedProgram(
    const OclApi* api,
    cl_context    context,
    cl_device_id  device,
    const char*   cachePath)
{
    FILE* fp = fopen(cachePath, "rb");
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long fsz = ftell(fp);
    if (fsz <= 0 || fsz > (64L * 1024L * 1024L)) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);

    size_t binSize = (size_t)fsz;
    unsigned char* binBuf = (unsigned char*)malloc(binSize);
    if (!binBuf) {
        fclose(fp);
        return NULL;
    }
    size_t nread = fread(binBuf, 1u, binSize, fp);
    fclose(fp);
    if (nread != binSize) {
        free(binBuf);
        return NULL;
    }

    const unsigned char* binPtrs[1] = { binBuf };
    size_t binLens[1] = { binSize };
    cl_int binStatus = CL_SUCCESS;
    cl_int err = CL_SUCCESS;
    cl_program prog = api->clCreateProgramWithBinary(
        context, 1u, &device, binLens, binPtrs, &binStatus, &err);
    free(binBuf);
    if (!prog || err != CL_SUCCESS || binStatus != CL_SUCCESS) {
        if (prog) {
            (void)api->clReleaseProgram(prog);
        }
        return NULL;
    }

    err = api->clBuildProgram(prog, 1u, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        (void)api->clReleaseProgram(prog);
        return NULL;
    }

    return prog;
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
    if (dumpPath[0] == '1' && dumpPath[1] == '\0') {
        dumpPath = "nbGravity_flat.bin";
    }

    unsigned char* binBytes = NULL;
    size_t binSize = 0;
    if (extractProgramBinary(api, program, device, &binBytes, &binSize) != 0) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: failed to extract program binary.\n");
        return;
    }

    FILE* fp = fopen(dumpPath, "wb");
    if (!fp) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: cannot open \"%s\" for writing.\n", dumpPath);
        free(binBytes);
        return;
    }

    size_t written = fwrite(binBytes, 1u, binSize, fp);
    int closeRc = fclose(fp);
    free(binBytes);
    if (written != binSize || closeRc != 0) {
        fprintf(stderr, "[nbody_ocl] NBODY_OCL_DUMP_BIN: short write to \"%s\" (%" PRIu64 "/%" PRIu64 " bytes).\n",
                dumpPath, (uint64_t)written, (uint64_t)binSize);
    } else {
        fprintf(stderr, "[nbody_ocl] Dumped compiled GPU binary (%" PRIu64 " bytes) to \"%s\".\n",
                (uint64_t)binSize, dumpPath);
    }
}

/* ============================================================================
 * Hybrid CPU Topology, gpu_slots.cfg & Leak-Proof Named Mutex Slot Pool
 * ============================================================================ */

#define NB_OCL_MAX_MANAGED_GPUS  2
#define NB_OCL_POLL_INTERVAL     64u
#define NB_OCL_PROMOTE_INTERVAL  16u

typedef struct OclSlotConfig {
    int  gpuSlots[NB_OCL_MAX_MANAGED_GPUS];
    int  feederPCores;
    int  cpuECores;
    int  allowIgpu;
    char sourcePath[NB_OCL_PATH_MAX];
} OclSlotConfig;

typedef struct OclCpuTopology {
    int       detected;
    int       isHybrid;
    int       nPhysPCores;
    int       pcorePrimary[64];
    int       pcoreSibling[64];
#if defined(_WIN32)
    DWORD_PTR ecoreMask;
#else
    int       hasECores;
    cpu_set_t ecoreMask;
#endif
} OclCpuTopology;

typedef struct OclSlotState {
    int              manualMode;
    int              firstCallDone;
    unsigned int     stepCalls;
    int              heldDev;        /* -1 if none, else 0 or 1 */
    int              heldSlot;       /* 0..gpuSlots[heldDev]-1 */
    int              globalSlotIdx;  /* 0..5 across gpu0 + gpu1 */
    NbSlotLockHandle slotMutex;
    OclSlotConfig    cachedCfg;

    /* Saved original scheduling state */
    int              origSaved;
#if defined(_WIN32)
    DWORD            origProcPrio;
    int              origThreadPrio;
    DWORD_PTR        origThreadAffinity;
#else
    int              origNice;
    cpu_set_t        origThreadAffinity;
    int              origAffinityValid;
#endif
    int              pinMode;        /* 0 = none/restored, 1 = feeder P-core, 2 = E-core quarantine */
    int              pinnedCpu;
    int              noGpuOnHost;    /* 1 if no configured FP64 GPU is available: keep full P+E scheduling */
    int              devUnavailable[NB_OCL_MAX_MANAGED_GPUS];
    int              pollSnapValid;  /* 1 if pollSnapCfg holds the snapshot for pollSnapCallIdx */
    unsigned int     pollSnapCallIdx;
    OclSlotConfig    pollSnapCfg;
} OclSlotState;

static OclCpuTopology g_cpuTopo;
#if defined(_WIN32)
static OclSlotState   g_slot = { 0, 0, 0, -1, -1, -1, NB_SLOT_LOCK_INVALID, {{2, 0}, 1, 1, NB_OCL_IGPU_POLICY_AUTO, ""}, 0, NORMAL_PRIORITY_CLASS, THREAD_PRIORITY_NORMAL, 0, 0, -1, 0, {0, 0}, 0, 0u, {{0, 0}, 0, 0, 0, ""} };
#else
static OclSlotState   g_slot = { 0, 0, 0, -1, -1, -1, NB_SLOT_LOCK_INVALID, {{2, 0}, 1, 1, NB_OCL_IGPU_POLICY_AUTO, ""}, 0, 0, {{0}}, 0, 0, -1, 0, {0, 0}, 0, 0u, {{0, 0}, 0, 0, 0, ""} };
#endif

static int hasAnyAvailableConfiguredGpu(const OclSlotConfig* cfg)
{
    for (int dev = 0; dev < NB_OCL_MAX_MANAGED_GPUS; ++dev) {
        if (cfg->gpuSlots[dev] > 0 && !g_slot.devUnavailable[dev]) {
            return 1;
        }
    }
    return 0;
}

static int hasPCoreSmt(void)
{
    for (int i = 0; i < g_cpuTopo.nPhysPCores; ++i) {
        if (g_cpuTopo.pcoreSibling[i] >= 0) {
            return 1;
        }
    }
    return 0;
}

static int effectiveFeederPCores(int feederPCores)
{
    if (feederPCores >= 2 && !hasPCoreSmt()) {
        return 1;
    }
    return feederPCores;
}

#if defined(_WIN32)
static int lowestBitIndex(DWORD_PTR mask)
{
    int idx = 0;
    if (mask == 0) {
        return -1;
    }
    while ((mask & (DWORD_PTR)1u) == 0u) {
        mask >>= 1u;
        ++idx;
    }
    return idx;
}

static int popcountMask(DWORD_PTR mask)
{
    int c = 0;
    while (mask != 0u) {
        mask &= (mask - (DWORD_PTR)1u);
        ++c;
    }
    return c;
}

static void detectCpuTopologyOnce(void)
{
    if (g_cpuTopo.detected) {
        return;
    }
    g_cpuTopo.detected = 1;

    DWORD len = 0;
    (void)GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    if (len == 0) {
        return;
    }
    BYTE* buf = (BYTE*)malloc(len);
    if (!buf) {
        return;
    }
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        free(buf);
        return;
    }

    BYTE minEff = 255u;
    BYTE maxEff = 0u;
    int anySmt = 0;
    int anySingle = 0;

    DWORD off = 0;
    while (off < len) {
        const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* info =
            (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(buf + off);
        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount >= 1) {
            BYTE eff = info->Processor.EfficiencyClass;
            if (eff < minEff) { minEff = eff; }
            if (eff > maxEff) { maxEff = eff; }
            int threads = popcountMask((DWORD_PTR)info->Processor.GroupMask[0].Mask);
            if (threads > 1) { anySmt = 1; }
            if (threads == 1) { anySingle = 1; }
        }
        if (info->Size == 0) {
            break;
        }
        off += info->Size;
    }

    const int useEffClass = (maxEff > minEff);
    g_cpuTopo.isHybrid = useEffClass || (anySmt && anySingle);

    off = 0;
    while (off < len) {
        const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* info =
            (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(buf + off);
        if (info->Relationship == RelationProcessorCore &&
            info->Processor.GroupCount >= 1 &&
            info->Processor.GroupMask[0].Group == 0) {
            DWORD_PTR mask = (DWORD_PTR)info->Processor.GroupMask[0].Mask;
            int isPCore = 1;
            if (useEffClass) {
                isPCore = (info->Processor.EfficiencyClass == maxEff);
            } else if (g_cpuTopo.isHybrid) {
                isPCore = (popcountMask(mask) > 1);
            }

            if (isPCore) {
                int prim = lowestBitIndex(mask);
                if (prim >= 0 && g_cpuTopo.nPhysPCores < 64) {
                    DWORD_PTR rem = mask & ~(((DWORD_PTR)1u) << (unsigned)prim);
                    int sib = (rem != 0u) ? lowestBitIndex(rem) : -1;
                    g_cpuTopo.pcorePrimary[g_cpuTopo.nPhysPCores] = prim;
                    g_cpuTopo.pcoreSibling[g_cpuTopo.nPhysPCores] = sib;
                    g_cpuTopo.nPhysPCores++;
                }
            } else {
                g_cpuTopo.ecoreMask |= mask;
            }
        }
        if (info->Size == 0) {
            break;
        }
        off += info->Size;
    }

    /* Sort primary P-core logical indices ascending (e.g., 0, 2, 4, 6, 8, 10) */
    for (int i = 0; i < g_cpuTopo.nPhysPCores; ++i) {
        for (int j = i + 1; j < g_cpuTopo.nPhysPCores; ++j) {
            if (g_cpuTopo.pcorePrimary[j] < g_cpuTopo.pcorePrimary[i]) {
                int tmp = g_cpuTopo.pcorePrimary[i];
                g_cpuTopo.pcorePrimary[i] = g_cpuTopo.pcorePrimary[j];
                g_cpuTopo.pcorePrimary[j] = tmp;
                tmp = g_cpuTopo.pcoreSibling[i];
                g_cpuTopo.pcoreSibling[i] = g_cpuTopo.pcoreSibling[j];
                g_cpuTopo.pcoreSibling[j] = tmp;
            }
        }
    }

    free(buf);
}

static void saveOriginalSchedulingOnce(void)
{
    if (g_slot.origSaved) {
        return;
    }
    g_slot.origProcPrio = GetPriorityClass(GetCurrentProcess());
    if (g_slot.origProcPrio == 0) {
        g_slot.origProcPrio = NORMAL_PRIORITY_CLASS;
    }
    g_slot.origThreadPrio = GetThreadPriority(GetCurrentThread());
    DWORD_PTR procMask = 0, sysMask = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &procMask, &sysMask)) {
        g_slot.origThreadAffinity = procMask;
    }
    g_slot.origSaved = 1;
}

typedef struct NbProcessPowerThrottlingState {
    ULONG Version;
    ULONG ControlMask;
    ULONG StateMask;
} NbProcessPowerThrottlingState;

typedef BOOL (WINAPI *PFN_SetProcessInformation)(
    HANDLE ProcessHandle,
    int    ProcessInformationClass,
    LPVOID ProcessInformation,
    DWORD  ProcessInformationSize);

static void disableEcoQoS(void)
{
    HMODULE hK32 = GetModuleHandleA("kernel32.dll");
    if (!hK32) {
        return;
    }
    FARPROC sym = GetProcAddress(hK32, "SetProcessInformation");
    if (!sym) {
        return;
    }
    PFN_SetProcessInformation fnSetProcInfo = NULL;
    memcpy(&fnSetProcInfo, &sym, sizeof(fnSetProcInfo));

    NbProcessPowerThrottlingState st;
    st.Version = 1u;
    st.ControlMask = 0x1u; /* PROCESS_POWER_THROTTLING_EXECUTION_SPEED */
    st.StateMask = 0u;     /* Disable EcoQoS */
    (void)fnSetProcInfo(GetCurrentProcess(), 4 /* ProcessPowerThrottling */, &st, (DWORD)sizeof(st));
}

static void restoreScheduling(void)
{
    if (!g_slot.origSaved || g_slot.pinMode == 0) {
        return;
    }
    (void)SetPriorityClass(GetCurrentProcess(), g_slot.origProcPrio);
    (void)SetThreadPriority(GetCurrentThread(), g_slot.origThreadPrio);
    if (g_slot.origThreadAffinity != 0) {
        (void)SetThreadAffinityMask(GetCurrentThread(), g_slot.origThreadAffinity);
    }
    g_slot.pinMode = 0;
    g_slot.pinnedCpu = -1;
}

static void applyFeederScheduling(int globalSlotIdx, int feederPCores)
{
    detectCpuTopologyOnce();
    saveOriginalSchedulingOnce();
    disableEcoQoS();

    (void)SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);

    g_slot.pinnedCpu = -1;
    const int effFeeder = effectiveFeederPCores(feederPCores);
    if (effFeeder && g_cpuTopo.nPhysPCores > 0) {
        int cpu;
        if (effFeeder >= 2) {
            int pIdx = (globalSlotIdx / 2) % g_cpuTopo.nPhysPCores;
            int lane = globalSlotIdx & 1;
            if (lane == 1) {
                cpu = (g_cpuTopo.pcoreSibling[pIdx] >= 0)
                          ? g_cpuTopo.pcoreSibling[pIdx]
                          : g_cpuTopo.pcorePrimary[globalSlotIdx % g_cpuTopo.nPhysPCores];
            } else {
                cpu = g_cpuTopo.pcorePrimary[pIdx];
            }
        } else {
            cpu = g_cpuTopo.pcorePrimary[globalSlotIdx % g_cpuTopo.nPhysPCores];
        }
        if (cpu >= 0 && cpu < (int)(sizeof(DWORD_PTR) * 8u)) {
            DWORD_PTR mask = ((DWORD_PTR)1u) << (unsigned)cpu;
            DWORD_PTR prev = SetThreadAffinityMask(GetCurrentThread(), mask);
            if (prev != 0) {
                if (g_slot.origThreadAffinity == 0) {
                    g_slot.origThreadAffinity = prev;
                }
                g_slot.pinnedCpu = cpu;
            }
        }
    } else if (g_slot.origThreadAffinity != 0) {
        (void)SetThreadAffinityMask(GetCurrentThread(), g_slot.origThreadAffinity);
    }
    g_slot.pinMode = 1;
}

static void applyECoreQuarantine(const OclSlotConfig* cfg)
{
    detectCpuTopologyOnce();
    saveOriginalSchedulingOnce();

    if (hasAnyAvailableConfiguredGpu(cfg) && cfg->cpuECores && g_cpuTopo.ecoreMask != 0) {
        DWORD_PTR overflowMask = g_cpuTopo.ecoreMask;
        /* In SMT feeder mode (feeder_pcores=2 on SMT-capable CPUs), release unused P-core primary threads
         * to CPU overflow tasks alongside E-cores (avoids SMT thrash on freed P-cores). */
        if (effectiveFeederPCores(cfg->feederPCores) >= 2 && g_cpuTopo.nPhysPCores > 0) {
            int totalGpuSlots = 0;
            for (int d = 0; d < NB_OCL_MAX_MANAGED_GPUS; ++d) {
                if (cfg->gpuSlots[d] > 0 && !g_slot.devUnavailable[d]) {
                    totalGpuSlots += cfg->gpuSlots[d];
                }
            }
            int usedPCores = (totalGpuSlots + 1) / 2;
            for (int p = usedPCores; p < g_cpuTopo.nPhysPCores; ++p) {
                int prim = g_cpuTopo.pcorePrimary[p];
                if (prim >= 0 && prim < (int)(sizeof(DWORD_PTR) * 8u)) {
                    overflowMask |= (((DWORD_PTR)1u) << (unsigned)prim);
                }
            }
        }
        DWORD_PTR targetMask = (g_slot.origThreadAffinity != 0)
                                   ? (overflowMask & g_slot.origThreadAffinity)
                                   : overflowMask;
        if (targetMask == 0) {
            restoreScheduling();
            return;
        }
        if (g_slot.pinMode != 2) {
            (void)SetPriorityClass(GetCurrentProcess(), g_slot.origProcPrio);
            (void)SetThreadPriority(GetCurrentThread(), g_slot.origThreadPrio);
            DWORD_PTR prev = SetThreadAffinityMask(GetCurrentThread(), targetMask);
            if (prev != 0 && g_slot.origThreadAffinity == 0) {
                g_slot.origThreadAffinity = prev;
            }
            g_slot.pinMode = 2;
            g_slot.pinnedCpu = -1;
        }
    } else {
        restoreScheduling();
    }
}
#else /* __linux__ */
static int parseLinuxCpuListFile(const char* path, cpu_set_t* outSet, int* outCount)
{
    CPU_ZERO(outSet);
    *outCount = 0;

    FILE* fp = fopen(path, "r");
    if (!fp) {
        return -1;
    }
    char buf[512];
    if (!fgets(buf, (int)sizeof(buf), fp)) {
        fclose(fp);
        return -1;
    }
    fclose(fp);

    const char* p = buf;
    while (*p != '\0') {
        while (*p != '\0' && (isspace((unsigned char)*p) || *p == ',')) {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        char* end1 = NULL;
        long a = strtol(p, &end1, 10);
        if (end1 == p || a < 0) {
            break;
        }
        long b = a;
        if (*end1 == '-') {
            char* end2 = NULL;
            b = strtol(end1 + 1, &end2, 10);
            if (end2 == end1 + 1 || b < a) {
                break;
            }
            p = end2;
        } else {
            p = end1;
        }
        for (long c = a; c <= b && c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET((int)c, outSet)) {
                CPU_SET((int)c, outSet);
                (*outCount)++;
            }
        }
    }
    return (*outCount > 0) ? 0 : -1;
}

static int getPrimarySiblingCpu(int cpu)
{
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    cpu_set_t sibs;
    int nSibs = 0;
    if (parseLinuxCpuListFile(path, &sibs, &nSibs) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &sibs)) {
                return c;
            }
        }
    }
    return cpu;
}

static int getSecondarySiblingCpu(int prim)
{
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", prim);
    cpu_set_t sibs;
    int nSibs = 0;
    if (parseLinuxCpuListFile(path, &sibs, &nSibs) == 0 && nSibs > 1) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (c != prim && CPU_ISSET(c, &sibs)) {
                return c;
            }
        }
    }
    return -1;
}

static void addUniquePCorePrimary(int prim)
{
    if (prim < 0 || g_cpuTopo.nPhysPCores >= 64) {
        return;
    }
    for (int i = 0; i < g_cpuTopo.nPhysPCores; ++i) {
        if (g_cpuTopo.pcorePrimary[i] == prim) {
            return;
        }
    }
    int idx = g_cpuTopo.nPhysPCores++;
    g_cpuTopo.pcorePrimary[idx] = prim;
    g_cpuTopo.pcoreSibling[idx] = getSecondarySiblingCpu(prim);
}

static void detectCpuTopologyOnce(void)
{
    if (g_cpuTopo.detected) {
        return;
    }
    g_cpuTopo.detected = 1;
    CPU_ZERO(&g_cpuTopo.ecoreMask);
    g_cpuTopo.hasECores = 0;
    for (int i = 0; i < 64; ++i) {
        g_cpuTopo.pcorePrimary[i] = -1;
        g_cpuTopo.pcoreSibling[i] = -1;
    }

    cpu_set_t pcoreSet;
    int nPCoreCpus = 0;
    cpu_set_t ecoreSet;
    int nECoreCpus = 0;

    const int haveHybridP = (parseLinuxCpuListFile("/sys/devices/cpu_core/cpus", &pcoreSet, &nPCoreCpus) == 0);
    const int haveHybridE = (parseLinuxCpuListFile("/sys/devices/cpu_atom/cpus", &ecoreSet, &nECoreCpus) == 0);

    if (haveHybridP && haveHybridE) {
        g_cpuTopo.isHybrid = 1;
        g_cpuTopo.ecoreMask = ecoreSet;
        g_cpuTopo.hasECores = 1;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &pcoreSet)) {
                addUniquePCorePrimary(getPrimarySiblingCpu(c));
            }
        }
    } else {
        long nOnline = sysconf(_SC_NPROCESSORS_ONLN);
        if (nOnline < 1) {
            nOnline = 1;
        }
        if (nOnline > CPU_SETSIZE) {
            nOnline = CPU_SETSIZE;
        }
        for (int c = 0; c < (int)nOnline; ++c) {
            addUniquePCorePrimary(getPrimarySiblingCpu(c));
        }
    }

    for (int i = 0; i < g_cpuTopo.nPhysPCores; ++i) {
        for (int j = i + 1; j < g_cpuTopo.nPhysPCores; ++j) {
            if (g_cpuTopo.pcorePrimary[j] < g_cpuTopo.pcorePrimary[i]) {
                int tmp = g_cpuTopo.pcorePrimary[i];
                g_cpuTopo.pcorePrimary[i] = g_cpuTopo.pcorePrimary[j];
                g_cpuTopo.pcorePrimary[j] = tmp;
                tmp = g_cpuTopo.pcoreSibling[i];
                g_cpuTopo.pcoreSibling[i] = g_cpuTopo.pcoreSibling[j];
                g_cpuTopo.pcoreSibling[j] = tmp;
            }
        }
    }
}

static void saveOriginalSchedulingOnce(void)
{
    if (g_slot.origSaved) {
        return;
    }
    errno = 0;
    int niceVal = getpriority(PRIO_PROCESS, 0);
    g_slot.origNice = (errno == 0) ? niceVal : 0;
    CPU_ZERO(&g_slot.origThreadAffinity);
    g_slot.origAffinityValid = (sched_getaffinity(0, sizeof(g_slot.origThreadAffinity), &g_slot.origThreadAffinity) == 0);
    g_slot.origSaved = 1;
}

static void restoreScheduling(void)
{
    if (!g_slot.origSaved || g_slot.pinMode == 0) {
        return;
    }
    (void)setpriority(PRIO_PROCESS, 0, g_slot.origNice);
    if (g_slot.origAffinityValid) {
        (void)sched_setaffinity(0, sizeof(g_slot.origThreadAffinity), &g_slot.origThreadAffinity);
    }
    g_slot.pinMode = 0;
    g_slot.pinnedCpu = -1;
}

static void applyFeederScheduling(int globalSlotIdx, int feederPCores)
{
    detectCpuTopologyOnce();
    saveOriginalSchedulingOnce();

    /* Best-effort priority boost (silently ignored if unprivileged) */
    (void)setpriority(PRIO_PROCESS, 0, -5);

    g_slot.pinnedCpu = -1;
    const int effFeeder = effectiveFeederPCores(feederPCores);
    if (effFeeder && g_cpuTopo.nPhysPCores > 0) {
        int cpu;
        if (effFeeder >= 2) {
            int pIdx = (globalSlotIdx / 2) % g_cpuTopo.nPhysPCores;
            int lane = globalSlotIdx & 1;
            if (lane == 1) {
                cpu = (g_cpuTopo.pcoreSibling[pIdx] >= 0)
                          ? g_cpuTopo.pcoreSibling[pIdx]
                          : g_cpuTopo.pcorePrimary[globalSlotIdx % g_cpuTopo.nPhysPCores];
            } else {
                cpu = g_cpuTopo.pcorePrimary[pIdx];
            }
        } else {
            cpu = g_cpuTopo.pcorePrimary[globalSlotIdx % g_cpuTopo.nPhysPCores];
        }
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            if (sched_setaffinity(0, sizeof(set), &set) == 0) {
                g_slot.pinnedCpu = cpu;
            }
        }
    } else if (g_slot.origAffinityValid) {
        (void)sched_setaffinity(0, sizeof(g_slot.origThreadAffinity), &g_slot.origThreadAffinity);
    }
    g_slot.pinMode = 1;
}

static void applyECoreQuarantine(const OclSlotConfig* cfg)
{
    detectCpuTopologyOnce();
    saveOriginalSchedulingOnce();

    if (hasAnyAvailableConfiguredGpu(cfg) && cfg->cpuECores && g_cpuTopo.hasECores) {
        cpu_set_t overflowSet = g_cpuTopo.ecoreMask;
        /* In SMT feeder mode (feeder_pcores=2 on SMT-capable CPUs), release unused P-core primary threads
         * to CPU overflow tasks alongside E-cores (matches Windows behavior). */
        if (effectiveFeederPCores(cfg->feederPCores) >= 2 && g_cpuTopo.nPhysPCores > 0) {
            int totalGpuSlots = 0;
            for (int d = 0; d < NB_OCL_MAX_MANAGED_GPUS; ++d) {
                if (cfg->gpuSlots[d] > 0 && !g_slot.devUnavailable[d]) {
                    totalGpuSlots += cfg->gpuSlots[d];
                }
            }
            int usedPCores = (totalGpuSlots + 1) / 2;
            for (int p = usedPCores; p < g_cpuTopo.nPhysPCores; ++p) {
                int prim = g_cpuTopo.pcorePrimary[p];
                if (prim >= 0 && prim < CPU_SETSIZE) {
                    CPU_SET(prim, &overflowSet);
                }
            }
        }
        cpu_set_t targetSet = overflowSet;
        if (g_slot.origAffinityValid) {
            CPU_AND(&targetSet, &overflowSet, &g_slot.origThreadAffinity);
            if (CPU_COUNT(&targetSet) == 0) {
                restoreScheduling();
                return;
            }
        }
        if (g_slot.pinMode != 2) {
            (void)setpriority(PRIO_PROCESS, 0, g_slot.origNice);
            (void)sched_setaffinity(0, sizeof(targetSet), &targetSet);
            g_slot.pinMode = 2;
            g_slot.pinnedCpu = -1;
        }
    } else {
        restoreScheduling();
    }
}
#endif /* _WIN32 / __linux__ */

static char* trimAscii(char* s)
{
    while (*s != '\0' && isspace((unsigned char)*s)) {
        ++s;
    }
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1u])) {
        s[--len] = '\0';
    }
    return s;
}

static void loadSlotConfig(OclSlotConfig* cfg)
{
    cfg->gpuSlots[0] = 2;
    cfg->gpuSlots[1] = 0;
    cfg->feederPCores = 1;
    cfg->cpuECores = 1;
    cfg->allowIgpu = NB_OCL_IGPU_POLICY_AUTO;
    cfg->sourcePath[0] = '\0';

    const char* envCfg = getenv("NBODY_OCL_CONFIG");
    const char* candidates[3];
    int nCand = 0;
    if (envCfg && envCfg[0] != '\0') {
        candidates[nCand++] = envCfg;
    }
    candidates[nCand++] = "./gpu_slots.cfg";
    candidates[nCand++] = "../../projects/milkyway.cs.rpi.edu_milkyway/gpu_slots.cfg";

    FILE* fp = NULL;
    for (int i = 0; i < nCand; ++i) {
        fp = fopen(candidates[i], "r");
        if (fp) {
            snprintf(cfg->sourcePath, sizeof(cfg->sourcePath), "%s", candidates[i]);
            break;
        }
    }
    if (fp) {
        char line[256];
        while (fgets(line, (int)sizeof(line), fp) != NULL) {
            char* p = trimAscii(line);
            if (*p == '\0' || *p == '#' || *p == ';') {
                continue;
            }
            char* eq = strchr(p, '=');
            if (!eq) {
                continue;
            }
            *eq = '\0';
            char* key = trimAscii(p);
            char* val = trimAscii(eq + 1);
            if (strcmp(key, "allow_igpu") == 0) {
                int pol = NB_OCL_IGPU_POLICY_AUTO;
                if (parseAllowIgpuValue(val, &pol) == 0) {
                    cfg->allowIgpu = pol;
                }
                continue;
            }
            int iv = 0;
            if (parseNonNegInt(val, &iv) != 0) {
                continue;
            }
            if (strcmp(key, "gpu0") == 0) {
                cfg->gpuSlots[0] = (iv > 32) ? 32 : iv;
            } else if (strcmp(key, "gpu1") == 0) {
                cfg->gpuSlots[1] = (iv > 32) ? 32 : iv;
            } else if (strcmp(key, "feeder_pcores") == 0) {
                cfg->feederPCores = (iv >= 2) ? 2 : ((iv != 0) ? 1 : 0);
            } else if (strcmp(key, "cpu_ecores") == 0) {
                cfg->cpuECores = (iv != 0) ? 1 : 0;
            }
        }
        fclose(fp);
    }

    const char* envAllowIgpu = getenv("NBODY_OCL_ALLOW_IGPU");
    if (envAllowIgpu && envAllowIgpu[0] != '\0') {
        int pol = NB_OCL_IGPU_POLICY_AUTO;
        if (parseAllowIgpuValue(envAllowIgpu, &pol) == 0) {
            cfg->allowIgpu = pol;
        }
    }
}

static int getEffectiveAllowIgpuPolicy(void)
{
    const char* envAllowIgpu = getenv("NBODY_OCL_ALLOW_IGPU");
    if (envAllowIgpu && envAllowIgpu[0] != '\0') {
        int pol = NB_OCL_IGPU_POLICY_AUTO;
        if (parseAllowIgpuValue(envAllowIgpu, &pol) == 0) {
            return pol;
        }
    }
    return g_slot.cachedCfg.allowIgpu;
}

static void releaseHeldSlotMutex(void)
{
    if (g_slot.slotMutex != NB_SLOT_LOCK_INVALID) {
#if defined(_WIN32)
        (void)ReleaseMutex(g_slot.slotMutex);
        (void)CloseHandle(g_slot.slotMutex);
#else
        (void)flock(g_slot.slotMutex, LOCK_UN);
        (void)close(g_slot.slotMutex);
#endif
        g_slot.slotMutex = NB_SLOT_LOCK_INVALID;
    }
    g_slot.heldDev = -1;
    g_slot.heldSlot = -1;
    g_slot.globalSlotIdx = -1;
}

static int tryClaimGpuSlot(const OclSlotConfig* cfg)
{
#if defined(_WIN32)
    const char* prefix = getenv("NBODY_OCL_MUTEX_PREFIX");
    if (!prefix || prefix[0] == '\0') {
        prefix = "Local\\MilkyWayNBody";
    }
    int baseGlobal = 0;
    for (int dev = 0; dev < NB_OCL_MAX_MANAGED_GPUS; ++dev) {
        if (g_slot.devUnavailable[dev]) {
            baseGlobal += cfg->gpuSlots[dev];
            continue;
        }
        for (int s = 0; s < cfg->gpuSlots[dev]; ++s) {
            char name[160];
            snprintf(name, sizeof(name), "%s_GPU%d_Slot%d", prefix, dev, s);
            HANDLE h = CreateMutexA(NULL, FALSE, name);
            if (!h) {
                continue;
            }
            DWORD wr = WaitForSingleObject(h, 0);
            if (wr == WAIT_OBJECT_0 || wr == WAIT_ABANDONED) {
                g_slot.slotMutex = h;
                g_slot.heldDev = dev;
                g_slot.heldSlot = s;
                g_slot.globalSlotIdx = baseGlobal + s;
                return 0;
            }
            (void)CloseHandle(h);
        }
        baseGlobal += cfg->gpuSlots[dev];
    }
    return -1;
#else
    const char* rawPrefix = getenv("NBODY_OCL_MUTEX_PREFIX");
    char prefix[96];
    if (rawPrefix && rawPrefix[0] != '\0') {
        sanitizeForFilename(rawPrefix, prefix, sizeof(prefix));
    } else {
        snprintf(prefix, sizeof(prefix), "MilkyWayNBody");
    }
    int baseGlobal = 0;
    for (int dev = 0; dev < NB_OCL_MAX_MANAGED_GPUS; ++dev) {
        if (g_slot.devUnavailable[dev]) {
            baseGlobal += cfg->gpuSlots[dev];
            continue;
        }
        for (int s = 0; s < cfg->gpuSlots[dev]; ++s) {
            char lockPath[256];
            snprintf(lockPath, sizeof(lockPath), "/tmp/%s_u%u_GPU%d_Slot%d.lock",
                     prefix, (unsigned)getuid(), dev, s);
            int fd = open(lockPath, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
            if (fd < 0) {
                continue;
            }
            if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
                g_slot.slotMutex = fd;
                g_slot.heldDev = dev;
                g_slot.heldSlot = s;
                g_slot.globalSlotIdx = baseGlobal + s;
                return 0;
            }
            (void)close(fd);
        }
        baseGlobal += cfg->gpuSlots[dev];
    }
    return -1;
#endif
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

static void oclReleaseRuntimeOnly(void)
{
    cudaReleaseRuntimeOnly();

    if (g_ocl.pendingGravEvent && g_ocl.api.clReleaseEvent) {
        (void)g_ocl.api.clReleaseEvent(g_ocl.pendingGravEvent);
        g_ocl.pendingGravEvent = NULL;
    }
#if defined(_WIN32)
    if (g_ocl.hiResTimer) {
        (void)CloseHandle(g_ocl.hiResTimer);
        g_ocl.hiResTimer = NULL;
    }
#endif

    if (g_ocl.queue && g_ocl.api.clFinish) {
        (void)g_ocl.api.clFinish(g_ocl.queue);
    }

    if (g_ocl.api.clReleaseMemObject) {
        if (g_ocl.bufBodyOct)      { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufBodyOct); }
        if (g_ocl.bufActCellB)     { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufActCellB); }
        if (g_ocl.bufActCellA)     { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufActCellA); }
        if (g_ocl.bufActBodiesB)   { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufActBodiesB); }
        if (g_ocl.bufActBodiesA)   { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufActBodiesA); }
        if (g_ocl.bufCellOctChild) { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufCellOctChild); }
        if (g_ocl.bufCellOctLeaf)  { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufCellOctLeaf); }
        if (g_ocl.bufCellOctCount) { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufCellOctCount); }
        if (g_ocl.bufTreeState)    { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufTreeState); }
        if (g_ocl.bufTreeCells)    { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufTreeCells); }
        if (g_ocl.bufPotParams)    { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufPotParams); }
        if (g_ocl.bufBodyVel4)     { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufBodyVel4); }
        if (g_ocl.bufOutAcc4)      { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufOutAcc4); }
        if (g_ocl.bufEps2)         { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufEps2); }
        if (g_ocl.bufBodyType)     { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufBodyType); }
        if (g_ocl.bufBodyPos4)     { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufBodyPos4); }
        if (g_ocl.bufDfsOrder)     { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufDfsOrder); }
        if (g_ocl.bufQuads)        { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufQuads); }
        if (g_ocl.bufNodes)        { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufNodes); }
    }

    if (g_ocl.api.clReleaseKernel) {
        if (g_ocl.kTreeTopDownFlattenRange)   { (void)g_ocl.api.clReleaseKernel(g_ocl.kTreeTopDownFlattenRange); }
        if (g_ocl.kTreeTopDownFlatten)        { (void)g_ocl.api.clReleaseKernel(g_ocl.kTreeTopDownFlatten); }
        if (g_ocl.kTreeBottomUpCofMQuadRange) { (void)g_ocl.api.clReleaseKernel(g_ocl.kTreeBottomUpCofMQuadRange); }
        if (g_ocl.kTreeBottomUpCofMQuad)      { (void)g_ocl.api.clReleaseKernel(g_ocl.kTreeBottomUpCofMQuad); }
        if (g_ocl.kTreeTailFinish)            { (void)g_ocl.api.clReleaseKernel(g_ocl.kTreeTailFinish); }
        if (g_ocl.kTreeLevelCompact)          { (void)g_ocl.api.clReleaseKernel(g_ocl.kTreeLevelCompact); }
        if (g_ocl.kTreeLevelCreateCells) { (void)g_ocl.api.clReleaseKernel(g_ocl.kTreeLevelCreateCells); }
        if (g_ocl.kTreeLevelCount)       { (void)g_ocl.api.clReleaseKernel(g_ocl.kTreeLevelCount); }
        if (g_ocl.kTreeBBoxInit)         { (void)g_ocl.api.clReleaseKernel(g_ocl.kTreeBBoxInit); }
        if (g_ocl.kExtAndLmcAdd)         { (void)g_ocl.api.clReleaseKernel(g_ocl.kExtAndLmcAdd); }
        if (g_ocl.kLeapfrogVel)          { (void)g_ocl.api.clReleaseKernel(g_ocl.kLeapfrogVel); }
        if (g_ocl.kLeapfrogPosVel)       { (void)g_ocl.api.clReleaseKernel(g_ocl.kLeapfrogPosVel); }
        if (g_ocl.kernel)                { (void)g_ocl.api.clReleaseKernel(g_ocl.kernel); }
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
#if defined(_WIN32)
        (void)FreeLibrary(g_ocl.api.dll);
#else
        (void)dlclose(g_ocl.api.dll);
#endif
    }

    memset(&g_ocl, 0, sizeof(g_ocl));
}

static int cudaEnsureBuffer(CUdeviceptr* buf, size_t* capBytes, size_t neededBytes, int headroom)
{
    size_t minNeeded = (neededBytes > NB_OCL_MIN_BUF_BYTES) ? neededBytes : NB_OCL_MIN_BUF_BYTES;
    if (*buf != 0 && *capBytes >= minNeeded) {
        return 0;
    }
    size_t allocBytes = minNeeded;
    if (headroom && *capBytes > 0) {
        size_t extra = minNeeded / 4u;
        if (allocBytes <= SIZE_MAX - extra) {
            allocBytes += extra;
        }
        if (allocBytes <= SIZE_MAX - 4095u) {
            allocBytes = (allocBytes + 4095u) & ~(size_t)4095u;
        }
    }
    if (*buf != 0) {
        (void)g_cuda.cuMemFree_v2(*buf);
        *buf = 0;
        *capBytes = 0;
    }
    CUdeviceptr nextBuf = 0;
    CUresult cr = g_cuda.cuMemAlloc_v2(&nextBuf, allocBytes);
    if (cr != CUDA_SUCCESS || nextBuf == 0) {
        fprintf(stderr, "[nbody_cuda] cuMemAlloc_v2(%" PRIu64 " bytes) failed (%s, %d).\n",
                (uint64_t)allocBytes, cudaErrName(cr), (int)cr);
        return -1;
    }
    *buf = nextBuf;
    *capBytes = allocBytes;
    return 0;
}

static void cudaUnpinAllR4Buffers(void)
{
    if (!g_cuda.cuMemHostUnregister) {
        return;
    }
    int anyPinned = 0;
    for (int pi = 0; pi < NB_CUDA_MAX_PINS; ++pi) {
        if (g_cuda.pins[pi].ptr) {
            anyPinned = 1;
            break;
        }
    }
    if (!anyPinned) {
        return;
    }
    if (g_cuda.stream && g_cuda.cuStreamSynchronize) {
        (void)g_cuda.cuStreamSynchronize(g_cuda.stream);
    }
    for (int pi = 0; pi < NB_CUDA_MAX_PINS; ++pi) {
        if (g_cuda.pins[pi].ptr) {
            (void)g_cuda.cuMemHostUnregister(g_cuda.pins[pi].ptr);
            g_cuda.pins[pi].ptr = NULL;
            g_cuda.pins[pi].bytes = 0;
        }
    }
}

static void cudaEnsurePinned(int slot, const void* ptr, size_t bytes)
{
    /* Never pin legacy r4 multi-MB host staging buffers when GPU Phase 2 is active. */
    if (g_cuda.p2Active || !g_cuda.pinEnabled || !ptr || bytes == 0 || slot < 0 || slot >= NB_CUDA_MAX_PINS) {
        return;
    }
    CudaPinEntry* e = &g_cuda.pins[slot];
    if (e->failed) {
        return;
    }
    if (e->ptr == (void*)ptr && bytes <= e->bytes) {
        return;
    }
    if (e->ptr) {
        (void)g_cuda.cuMemHostUnregister(e->ptr);
        e->ptr = NULL;
        e->bytes = 0;
    }
    /* Flags = 0u (never WRITECOMBINED: host reads flatNodes/flatQuads during unwind & outAcc4 in Leapfrog). */
    CUresult cr = g_cuda.cuMemHostRegister_v2((void*)ptr, bytes, 0u);
    if (cr == CUDA_SUCCESS) {
        e->ptr = (void*)ptr;
        e->bytes = bytes;
    } else {
        /* Graceful fallback to unpinned DMA on WDDM working-set OOM or unsupported memory. */
        e->failed = 1;
    }
}

static int selectEmbeddedCudaPtx(int ccMajor, int ccMinor, const char** outPtx, const char** outLabel)
{
    if (ccMajor < 6) {
        return -1;
    }
    /* Dispatch embedded CUDA 11.5 (.version 7.5) zero-FMA PTX: sm_61 for CC < 7.5, sm_75 for CC >= 7.5. */
    if (ccMajor < 7 || (ccMajor == 7 && ccMinor < 5)) {
        *outPtx = g_nbCudaPtxSm61;
        *outLabel = "embedded:sm_61";
    } else {
        *outPtx = g_nbCudaPtxSm75;
        *outLabel = "embedded:sm_75";
    }
    return 0;
}

static int cudaInitChosen(const OclGpuCandidate* chosen)
{
    if (chosen->ccMajor < 6) {
        fprintf(stderr, "[nbody_cuda] Skipping CC %d.%d (< 6.0); requires Pascal+ sm_61 PTX.\n",
                chosen->ccMajor, chosen->ccMinor);
        return -1;
    }
    CUresult cr = g_cuda.cuDeviceGet(&g_cuda.device, chosen->cudaDevOrd);
    if (cr != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] cuDeviceGet(%d) failed (%s, %d).\n",
                chosen->cudaDevOrd, cudaErrName(cr), (int)cr);
        return -1;
    }

    unsigned int schedFlag = CU_CTX_SCHED_BLOCKING_SYNC;
    const char* syncName = "BLOCKING_SYNC";
    const char* envSync = getenv("NBODY_CUDA_SYNC");
    if (envSync && envSync[0] != '\0') {
        if (equalsAsciiCaseInsensitive(envSync, "spin")) {
            schedFlag = CU_CTX_SCHED_SPIN;
            syncName = "SPIN";
        } else if (equalsAsciiCaseInsensitive(envSync, "yield")) {
            schedFlag = CU_CTX_SCHED_YIELD;
            syncName = "YIELD";
        } else if (equalsAsciiCaseInsensitive(envSync, "auto")) {
            schedFlag = CU_CTX_SCHED_AUTO;
            syncName = "AUTO";
        }
    }

    cr = g_cuda.cuCtxCreate_v2(&g_cuda.ctx, schedFlag, g_cuda.device);
    if (cr != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] cuCtxCreate_v2 failed (%s, %d).\n", cudaErrName(cr), (int)cr);
        return -1;
    }
    cr = g_cuda.cuStreamCreate(&g_cuda.stream, CU_STREAM_NON_BLOCKING);
    if (cr != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] cuStreamCreate failed (%s, %d).\n", cudaErrName(cr), (int)cr);
        return -1;
    }

    /* Fault-injection test hook: simulate PTX-version mismatch to verify automatic OpenCL fallback. */
    const char* envForceFail = getenv("NBODY_CUDA_FORCE_FAIL_PTX");
    if (envForceFail && envForceFail[0] != '\0' && strcmp(envForceFail, "0") != 0) {
        fprintf(stderr, "[nbody_cuda] Simulated PTX load failure (NBODY_CUDA_FORCE_FAIL_PTX=1).\n");
        return -1;
    }

    const char* ptxSrc = NULL;
    char* ptxAlloc = NULL;
    const char* ptxLabel = NULL;
    unsigned blk = NB_CUDA_EMBEDDED_WG_SIZE;

    const char* envPtx = getenv("NBODY_CUDA_PTX");
    if (envPtx && envPtx[0] != '\0') {
        FILE* fp = fopen(envPtx, "rb");
        if (!fp) {
            fprintf(stderr, "[nbody_cuda] Cannot open NBODY_CUDA_PTX='%s': %s\n", envPtx, strerror(errno));
            return -1;
        }
        if (fseek(fp, 0, SEEK_END) != 0) {
            fclose(fp);
            return -1;
        }
        long fsz = ftell(fp);
        if (fsz <= 0 || fsz > 16 * 1024 * 1024) {
            fclose(fp);
            fprintf(stderr, "[nbody_cuda] Invalid PTX file size (%ld bytes).\n", fsz);
            return -1;
        }
        rewind(fp);
        ptxAlloc = (char*)malloc((size_t)fsz + 1u);
        if (!ptxAlloc) {
            fclose(fp);
            return -1;
        }
        size_t nread = fread(ptxAlloc, 1u, (size_t)fsz, fp);
        fclose(fp);
        if (nread != (size_t)fsz) {
            free(ptxAlloc);
            return -1;
        }
        ptxAlloc[fsz] = '\0';
        ptxSrc = ptxAlloc;
        ptxLabel = envPtx;

        const char* envWg = getenv("NBODY_OCL_WG_SIZE");
        if (envWg && envWg[0] != '\0') {
            long v = strtol(envWg, NULL, 10);
            if (v == 32 || v == 64 || v == 128) {
                blk = (unsigned)v;
            }
        }
    } else {
        if (selectEmbeddedCudaPtx(chosen->ccMajor, chosen->ccMinor, &ptxSrc, &ptxLabel) != 0) {
            return -1;
        }
    }

    cr = g_cuda.cuModuleLoadData(&g_cuda.mod, ptxSrc);
    if (ptxAlloc) {
        free(ptxAlloc);
        ptxAlloc = NULL;
    }
    if (cr != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] cuModuleLoadData(%s) failed (%s, %d).\n",
                ptxLabel, cudaErrName(cr), (int)cr);
        return -1;
    }
    cr = g_cuda.cuModuleGetFunction(&g_cuda.func, g_cuda.mod, NB_OCL_KERNEL_NAME);
    if (cr != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] cuModuleGetFunction(\"%s\") failed (%s, %d).\n",
                NB_OCL_KERNEL_NAME, cudaErrName(cr), (int)cr);
        return -1;
    }

    g_cuda.blockSize = blk;
    g_cuda.pinEnabled = (g_cuda.cuMemHostRegister_v2 && g_cuda.cuMemHostUnregister) ? 1 : 0;
    {
        const char* envPin = getenv("NBODY_CUDA_PIN");
        if (envPin && (strcmp(envPin, "0") == 0 || equalsAsciiCaseInsensitive(envPin, "off"))) {
            g_cuda.pinEnabled = 0;
        }
    }

    int carveoutPct = -1;
    {
        const char* envCarve = getenv("NBODY_CUDA_CARVEOUT");
        if (envCarve && envCarve[0] != '\0' && g_cuda.cuFuncSetAttribute) {
            int pct = (int)strtol(envCarve, NULL, 10);
            if (pct >= 0 && pct <= 100) {
                if (g_cuda.cuFuncSetAttribute(g_cuda.func, CU_FUNC_ATTR_CARVEOUT, pct) == CUDA_SUCCESS) {
                    carveoutPct = pct;
                }
            }
        }
    }
    int numRegs = -1, smemBytes = -1;
    if (g_cuda.cuFuncGetAttribute) {
        (void)g_cuda.cuFuncGetAttribute(&numRegs, CU_FUNC_ATTR_NUM_REGS, g_cuda.func);
        (void)g_cuda.cuFuncGetAttribute(&smemBytes, CU_FUNC_ATTR_SHARED_BYTES, g_cuda.func);
    }

    g_cuda.ready = 1;
    g_ocl.ready = 1;

    const char* libName =
#if defined(_WIN32)
        "nvcuda.dll";
#else
        "libcuda.so.1";
#endif
    if (g_slot.heldDev >= 0) {
        if (g_slot.pinnedCpu >= 0) {
            fprintf(stderr,
                    "[nbody_cuda] Initialized GPU (%s): %s | SMs: %u | CC %d.%d | %s | PTX: %s | WG=%u regs=%d smem=%dB pin=%d sync=%s | Slot: GPU%d#%d (P-core CPU %d)\n",
                    libName, chosen->name, (unsigned)chosen->computeUnits, chosen->ccMajor, chosen->ccMinor,
                    chosen->driverVersion, ptxLabel, g_cuda.blockSize, numRegs, smemBytes,
                    g_cuda.pinEnabled, syncName, g_slot.heldDev, g_slot.heldSlot, g_slot.pinnedCpu);
        } else {
            fprintf(stderr,
                    "[nbody_cuda] Initialized GPU (%s): %s | SMs: %u | CC %d.%d | %s | PTX: %s | WG=%u regs=%d smem=%dB pin=%d sync=%s | Slot: GPU%d#%d\n",
                    libName, chosen->name, (unsigned)chosen->computeUnits, chosen->ccMajor, chosen->ccMinor,
                    chosen->driverVersion, ptxLabel, g_cuda.blockSize, numRegs, smemBytes,
                    g_cuda.pinEnabled, syncName, g_slot.heldDev, g_slot.heldSlot);
        }
    } else {
        fprintf(stderr,
                "[nbody_cuda] Initialized GPU (%s): %s | SMs: %u | CC %d.%d | %s | PTX: %s | WG=%u regs=%d smem=%dB carveout=%d%% pin=%d sync=%s\n",
                libName, chosen->name, (unsigned)chosen->computeUnits, chosen->ccMajor, chosen->ccMinor,
                chosen->driverVersion, ptxLabel, g_cuda.blockSize, numRegs, smemBytes,
                carveoutPct, g_cuda.pinEnabled, syncName);
    }
    return 0;
}

static int cudaSubmitGravity(
    const void*   flatNodes,
    size_t        nNodes,
    size_t        nodeBytes,
    const void*   flatQuads,
    size_t        nQuads,
    size_t        quadBytes,
    const int*    dfsBodyOrder,
    const double* bodyPos4,
    const int*    bodyEps2Idx,
    int           nBodies,
    const double* eps2Matrix,
    int           eps2Size,
    double        eps2Min,
    int           useQuad)
{
    size_t nodesBytesTotal = 0, quadsBytesTotal = 0, dfsBytesTotal = 0;
    size_t pos4BytesTotal = 0, typeBytesTotal = 0, eps2Count = 0;
    size_t eps2BytesTotal = 0, acc4BytesTotal = 0;

    if (checkedMulSize(nNodes, nodeBytes, &nodesBytesTotal) != 0 ||
        checkedMulSize(nQuads, quadBytes, &quadsBytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, sizeof(int), &dfsBytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, 4u * sizeof(double), &pos4BytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, sizeof(int), &typeBytesTotal) != 0 ||
        checkedMulSize((size_t)eps2Size, (size_t)eps2Size, &eps2Count) != 0 ||
        checkedMulSize(eps2Count, sizeof(double), &eps2BytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, 4u * sizeof(double), &acc4BytesTotal) != 0) {
        return -1;
    }

    const size_t prevCapType = g_cuda.capBodyTypeBytes;
    const size_t prevCapEps2 = g_cuda.capEps2Bytes;
    if (cudaEnsureBuffer(&g_cuda.bufNodes, &g_cuda.capNodesBytes, nodesBytesTotal, 1) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufQuads, &g_cuda.capQuadsBytes,
                         (useQuad && nQuads > 0) ? quadsBytesTotal : NB_OCL_MIN_BUF_BYTES, 1) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufDfsOrder, &g_cuda.capDfsOrderBytes, dfsBytesTotal, 0) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufBodyPos4, &g_cuda.capBodyPos4Bytes, pos4BytesTotal, 0) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufBodyType, &g_cuda.capBodyTypeBytes, typeBytesTotal, 0) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufEps2, &g_cuda.capEps2Bytes, eps2BytesTotal, 0) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufOutAcc4, &g_cuda.capOutAcc4Bytes, acc4BytesTotal, 0) != 0) {
        return -1;
    }
    if (g_cuda.capBodyTypeBytes != prevCapType) g_cuda.bodyTypeUploadedBytes = 0;
    if (g_cuda.capEps2Bytes != prevCapEps2) g_cuda.eps2UploadedBytes = 0;

    /* Lazily pin caller's persistent OS-page-aligned host buffers for true async PCIe DMA. */
    cudaEnsurePinned(0, flatNodes, nodesBytesTotal);
    if (useQuad && nQuads > 0 && quadsBytesTotal > 0) {
        cudaEnsurePinned(1, flatQuads, quadsBytesTotal);
    }
    cudaEnsurePinned(2, dfsBodyOrder, dfsBytesTotal);
    cudaEnsurePinned(3, bodyPos4, pos4BytesTotal);

    CUresult cr;
    if ((cr = g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufNodes, flatNodes, nodesBytesTotal, g_cuda.stream)) != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] H2D bufNodes failed (%s, %d).\n", cudaErrName(cr), (int)cr);
        return -1;
    }
    if (useQuad && nQuads > 0 && quadsBytesTotal > 0) {
        if ((cr = g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufQuads, flatQuads, quadsBytesTotal, g_cuda.stream)) != CUDA_SUCCESS) {
            fprintf(stderr, "[nbody_cuda] H2D bufQuads failed (%s, %d).\n", cudaErrName(cr), (int)cr);
            return -1;
        }
    }
    if ((cr = g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufDfsOrder, dfsBodyOrder, dfsBytesTotal, g_cuda.stream)) != CUDA_SUCCESS ||
        (cr = g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufBodyPos4, bodyPos4, pos4BytesTotal, g_cuda.stream)) != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] H2D dfs/pos4 failed (%s, %d).\n", cudaErrName(cr), (int)cr);
        return -1;
    }
    if (g_cuda.bodyTypeUploadedBytes != typeBytesTotal) {
        if ((cr = g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufBodyType, bodyEps2Idx, typeBytesTotal, g_cuda.stream)) != CUDA_SUCCESS) {
            return -1;
        }
        g_cuda.bodyTypeUploadedBytes = typeBytesTotal;
    }
    if (g_cuda.eps2UploadedBytes != eps2BytesTotal) {
        if ((cr = g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufEps2, eps2Matrix, eps2BytesTotal, g_cuda.stream)) != CUDA_SUCCESS) {
            return -1;
        }
        g_cuda.eps2UploadedBytes = eps2BytesTotal;
    }

    int kNodes = (int)nNodes;
    int kQuads = (useQuad && nQuads > 0) ? (int)nQuads : 0;
    int kBodies = nBodies;
    int kEps2Size = eps2Size;
    double kEps2Min = eps2Min;
    int kUseQuad = useQuad ? 1 : 0;

    void* params[13] = {
        &g_cuda.bufNodes,
        &kNodes,
        &g_cuda.bufQuads,
        &kQuads,
        &g_cuda.bufDfsOrder,
        &g_cuda.bufBodyPos4,
        &g_cuda.bufBodyType,
        &kBodies,
        &g_cuda.bufEps2,
        &kEps2Size,
        &kEps2Min,
        &kUseQuad,
        &g_cuda.bufOutAcc4
    };

    unsigned blk = g_cuda.blockSize ? g_cuda.blockSize : NB_CUDA_EMBEDDED_WG_SIZE;
    unsigned grid = ((unsigned)nBodies + blk - 1u) / blk;
    cr = g_cuda.cuLaunchKernel(g_cuda.func, grid, 1u, 1u, blk, 1u, 1u, 0u, g_cuda.stream, params, NULL);
    if (cr != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] cuLaunchKernel failed (%s, %d).\n", cudaErrName(cr), (int)cr);
        return -1;
    }

#if defined(_WIN32)
    /* Guardrail #1: Force WDDM user-mode command-buffer flush so GPU overlaps with CPU ext_accel. */
    if (g_cuda.cuStreamQuery) {
        (void)g_cuda.cuStreamQuery(g_cuda.stream);
    }
#endif
    return 0;
}

static int cudaCollectGravity(int nBodies, double* outAcc4)
{
    size_t acc4BytesTotal = 0;
    if (checkedMulSize((size_t)nBodies, 4u * sizeof(double), &acc4BytesTotal) != 0) {
        return -1;
    }
    cudaEnsurePinned(4, outAcc4, acc4BytesTotal);
    CUresult cr = g_cuda.cuMemcpyDtoHAsync_v2(outAcc4, g_cuda.bufOutAcc4, acc4BytesTotal, g_cuda.stream);
    if (cr != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] D2H outAcc4 failed (%s, %d).\n", cudaErrName(cr), (int)cr);
        return -1;
    }
    cr = g_cuda.cuStreamSynchronize(g_cuda.stream);
    if (cr != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] cuStreamSynchronize failed (%s, %d).\n", cudaErrName(cr), (int)cr);
        return -1;
    }
    return 0;
}

static void selectOclTuningAndBuildOpts(
    const OclApi*          api,
    const OclGpuCandidate* chosen,
    int                    faultMode,
    size_t*                outWgSize,
    int*                   outIlistCap,
    char*                  outBuildOpts,
    size_t                 outBuildOptsCap)
{
    size_t chosenWgSize = NB_OCL_LOCAL_SIZE;
    int    chosenIlist  = 32;
    cl_uint amdWaveWidth = 0;
    if (chosen->isAmd) {
        if (api->clGetDeviceInfo(chosen->device, CL_DEVICE_WAVEFRONT_WIDTH_AMD,
                                 sizeof(amdWaveWidth), &amdWaveWidth, NULL) != CL_SUCCESS) {
            amdWaveWidth = 0;
        }
        /* Hard rule: NEVER use WG=32 on AMD Wave64 (Vega/CDNA/APU). On low/mid-WGP Wave32 (<=20 WGPs, e.g. 9060 XT/6400), WG=32 improves utilization. */
        if (amdWaveWidth == 32u && chosen->computeUnits <= 20u) {
            chosenWgSize = 32u;
            chosenIlist  = 32;
        } else {
            chosenWgSize = 64u;
            chosenIlist  = 32;
        }
    } else if (chosen->vendorId == NB_OCL_NVIDIA_VENDOR_ID) {
        /* NVIDIA OpenCL 1.2 has a 48 KB static SMEM cap: WG=32, ILIST=16 (2 KB/WG) avoids occupancy cliff & 108-188 SM tail waves. */
        chosenWgSize = 32u;
        chosenIlist  = 16;
    }

    {
        const char* envWg = getenv("NBODY_OCL_WG_SIZE");
        if (envWg && envWg[0] != '\0') {
            int v = atoi(envWg);
            if (v == 32 || v == 64) {
                chosenWgSize = (size_t)v;
            }
        }
        const char* envIl = getenv("NBODY_OCL_ILIST_CAP");
        if (envIl && envIl[0] != '\0') {
            int v = atoi(envIl);
            if (v == 16 || v == 32) {
                chosenIlist = v;
            }
        }
    }
    if (chosen->maxWorkGroupSize > 0 && chosen->maxWorkGroupSize < chosenWgSize) {
        chosenWgSize = 32u;
    }

    *outWgSize = chosenWgSize;
    *outIlistCap = chosenIlist;

    /*
     * Strict universal OpenCL 1.2 IEEE-754 build flags across AMD, Intel, and NVIDIA fallback.
     * No -cl-mad-enable, -cl-unsafe-math-optimizations, or -cl-fast-relaxed-math
     * (except under explicit env-gated fault injector NBODY_OCL_TEST_FAULT=mad).
     */
    snprintf(outBuildOpts, outBuildOptsCap, "%s -DNB_OCL_WG_SIZE=%u -DNB_OCL_ILIST_CAP=%d%s",
             NB_OCL_BUILD_OPTIONS_STD,
             (unsigned)chosenWgSize, chosenIlist,
             (faultMode == NB_OCL_FAULT_MAD) ? " -cl-mad-enable -DNB_OCL_TEST_FAULT_MAD" : "");
}

static int nbOclInitOnDevice(const char* kernelSource, int explicitDevIdx)
{
    if (!kernelSource || kernelSource[0] == '\0') {
        fprintf(stderr, "[nbody_ocl] nbOclInit: NULL or empty kernelSource.\n");
        return -1;
    }

    if (g_ocl.ready || g_ocl.api.dll != NULL || g_cuda.ready || g_cuda.dll != NULL) {
        oclReleaseRuntimeOnly();
    }

    const int backendPref = getGpuBackendPreference();
    int cudaAvail = 0;
    int oclAvail = 0;

    if (backendPref != NB_GPU_PREF_OPENCL) {
        cudaEnsureCachePath();
        if (loadCudaDll(&g_cuda, backendPref == NB_GPU_PREF_CUDA) == 0) {
            if (g_cuda.cuInit(0) == CUDA_SUCCESS) {
                cudaAvail = 1;
            } else {
                cudaReleaseRuntimeOnly();
            }
        }
    }

    if (backendPref != NB_GPU_PREF_CUDA) {
        if (loadOpenClDll(&g_ocl.api, !cudaAvail) == 0) {
            oclAvail = 1;
        }
    }

    if (!cudaAvail && !oclAvail) {
        oclReleaseRuntimeOnly();
        return -1;
    }

    OclGpuCandidate chosen;
    memset(&chosen, 0, sizeof(chosen));
    if (selectGpuDeviceEx(&g_ocl.api, explicitDevIdx, getEffectiveAllowIgpuPolicy(),
                          backendPref, cudaAvail, oclAvail, &chosen) != 0) {
        oclReleaseRuntimeOnly();
        return -1;
    }

    /* If selected device is an NVIDIA GPU via dynamic CUDA Driver API, initialize CUDA first. */
    if (chosen.backend == NB_GPU_BACKEND_CUDA) {
        if (cudaInitChosen(&chosen) == 0) {
            /* Release OpenCL DLL handle since this process runs on CUDA; keep g_cuda active. */
            if (g_ocl.api.dll) {
#if defined(_WIN32)
                (void)FreeLibrary(g_ocl.api.dll);
#else
                (void)dlclose(g_ocl.api.dll);
#endif
                memset(&g_ocl.api, 0, sizeof(g_ocl.api));
            }
            return 0;
        }
        /* CUDA init failed (e.g. pre-R495 driver PTX version mismatch): tear down CUDA & try OpenCL fallback. */
        cudaReleaseRuntimeOnly();
        if (chosen.hasOclFallback && oclAvail && backendPref != NB_GPU_PREF_CUDA) {
            fprintf(stderr,
                    "[nbody_cuda] CUDA init failed on %s; falling back to OpenCL on the same GPU.\n",
                    chosen.name);
            chosen.backend = NB_GPU_BACKEND_OCL;
            chosen.doubleFpConfig = chosen.oclDoubleFpConfig;
            if (chosen.oclDriverVersion[0] != '\0') {
                snprintf(chosen.driverVersion, sizeof(chosen.driverVersion),
                         "%s", chosen.oclDriverVersion);
            }
            if (chosen.oclPlatformName[0] != '\0') {
                snprintf(chosen.platformName, sizeof(chosen.platformName),
                         "%s", chosen.oclPlatformName);
            }
            if (chosen.oclPlatformVersion[0] != '\0') {
                snprintf(chosen.platformVersion, sizeof(chosen.platformVersion),
                         "%s", chosen.oclPlatformVersion);
            }
        } else {
            oclReleaseRuntimeOnly();
            return -1;
        }
    } else {
        /* Selected GPU is OpenCL (AMD/Intel or NBODY_GPU_BACKEND=opencl): release unused CUDA handle. */
        cudaReleaseRuntimeOnly();
    }

    if (chosen.maxWorkGroupSize < NB_OCL_LOCAL_SIZE) {
        fprintf(stderr,
                "[nbody_ocl] Selected GPU (%s) max work-group size (%" PRIu64 ") is below required %" PRIu64 ".\n",
                chosen.name, (uint64_t)chosen.maxWorkGroupSize, (uint64_t)NB_OCL_LOCAL_SIZE);
        oclReleaseRuntimeOnly();
        return -1;
    }

    g_ocl.platform = chosen.platform;
    g_ocl.device = chosen.device;
    g_ocl.vendorId = chosen.vendorId;
    g_ocl.isAmd = chosen.isAmd;
    snprintf(g_ocl.devName, sizeof(g_ocl.devName), "%s", chosen.name);
    snprintf(g_ocl.devVendor, sizeof(g_ocl.devVendor), "%s", chosen.vendor);
    snprintf(g_ocl.driverVersion, sizeof(g_ocl.driverVersion), "%s", chosen.driverVersion);

    /* Portable EMA high-res sleep policy: auto enables on non-AMD (NVIDIA/Intel busy-spin). */
    {
        const char* envSleep = getenv("NBODY_OCL_SLEEP");
        if (envSleep && envSleep[0] != '\0') {
            if (strcmp(envSleep, "0") == 0 || strcmp(envSleep, "off") == 0 || strcmp(envSleep, "false") == 0) {
                g_ocl.emaSleepEnabled = 0;
            } else if (strcmp(envSleep, "1") == 0 || strcmp(envSleep, "on") == 0 || strcmp(envSleep, "true") == 0) {
                g_ocl.emaSleepEnabled = 1;
            } else {
                g_ocl.emaSleepEnabled = (chosen.vendorId != NB_OCL_AMD_VENDOR_ID) ? 1 : 0;
            }
        } else {
            g_ocl.emaSleepEnabled = (chosen.vendorId != NB_OCL_AMD_VENDOR_ID) ? 1 : 0;
        }
    }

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
#if !defined(_WIN32)
        if (chosen.vendorId == NB_OCL_NVIDIA_VENDOR_ID) {
            const char* mpsDir = getenv("CUDA_MPS_PIPE_DIRECTORY");
            if ((mpsDir && mpsDir[0] != '\0') || access("/tmp/nvidia-mps", F_OK) == 0) {
                fprintf(stderr,
                        "[nbody_ocl] Note: NVIDIA MPS daemon detected (%s). NVIDIA OpenCL cannot "
                        "create contexts while MPS is active; falling back to CPU.\n",
                        (mpsDir && mpsDir[0] != '\0') ? mpsDir : "/tmp/nvidia-mps");
            }
        }
#endif
        oclReleaseRuntimeOnly();
        return -1;
    }

    /* Single in-order OpenCL 1.2 command queue (supported universally on OpenCL 1.1-3.0). */
    err = CL_SUCCESS;
    g_ocl.queue = g_ocl.api.clCreateCommandQueue(
        g_ocl.context, g_ocl.device, 0, &err);
    if (!g_ocl.queue || err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clCreateCommandQueue failed (%s, %d).\n",
                oclErrStr(err), (int)err);
        oclReleaseRuntimeOnly();
        return -1;
    }

    /* Select vendor/architecture-tuned (WG_SIZE, ILIST_CAP) and strict universal OpenCL 1.2 build flags. */
    const int faultMode = getOclTestFaultMode();
    const int stageAFaultFlags = (faultMode == NB_OCL_FAULT_STAGE_A_BIT) ? 1 : 0;
    size_t chosenWgSize = NB_OCL_LOCAL_SIZE;
    int    chosenIlist  = 32;
    char buildOpts[192];
    selectOclTuningAndBuildOpts(&g_ocl.api, &chosen, faultMode,
                                &chosenWgSize, &chosenIlist,
                                buildOpts, sizeof(buildOpts));
    g_ocl.localSize = chosenWgSize;
    g_ocl.ilistCap  = chosenIlist;

    /* Try hardened on-disk binary cache first (NULL build options on HIT); run Stage A on HIT & MISS. */
    char cachePath[NB_OCL_PATH_MAX];
    const int haveCachePath = (buildCacheFilePath(&g_ocl.api, &chosen, kernelSource, buildOpts,
                                                  chosenWgSize, chosenIlist,
                                                  cachePath, sizeof(cachePath)) == 0);
    int cacheHit = 0;
    int stageBMaxDepth = 0;
    const int skipCacheLoad = (faultMode == NB_OCL_FAULT_MAD ||
                               faultMode == NB_OCL_FAULT_STAGE_B_BIT ||
                               faultMode == NB_OCL_FAULT_STAGE_C_STEP2_BIT);

    if (haveCachePath && !skipCacheLoad) {
        g_ocl.program = tryLoadCachedProgram(&g_ocl.api, g_ocl.context, g_ocl.device, cachePath);
        if (g_ocl.program != NULL) {
            cacheHit = 1;
            if (runOclStageACanary(&g_ocl.api, g_ocl.context, g_ocl.queue, g_ocl.program,
                                   stageAFaultFlags, "Cache: HIT") != 0) {
                if (faultMode == NB_OCL_FAULT_NONE) {
                    removeCacheFileQuiet(cachePath);
                }
                oclReleaseRuntimeOnly();
                return -1;
            }
            g_ocl.stageCPending = 0;
            g_ocl.stageCStepsPassed = 0;
            g_ocl.pendingCacheValid = 0;
            g_ocl.faultMode = faultMode;
            g_ocl.pendingCachePath[0] = '\0';
        }
    }

    if (!cacheHit) {
        const char* srcPtrs[2] = { kernelSource, g_nbOclPhase2KernelSrc };
        const size_t srcLens[2] = { strlen(kernelSource), strlen(g_nbOclPhase2KernelSrc) };
        g_ocl.program = g_ocl.api.clCreateProgramWithSource(
            g_ocl.context, 2u, srcPtrs, srcLens, &err);
        if (!g_ocl.program || err != CL_SUCCESS) {
            fprintf(stderr, "[nbody_ocl] clCreateProgramWithSource failed (%s, %d).\n",
                    oclErrStr(err), (int)err);
            oclReleaseRuntimeOnly();
            return -1;
        }

        err = g_ocl.api.clBuildProgram(
            g_ocl.program, 1u, &g_ocl.device, buildOpts, NULL, NULL);
        printBuildLogIfNeeded(&g_ocl.api, g_ocl.program, g_ocl.device, err);
        if (err != CL_SUCCESS) {
            oclReleaseRuntimeOnly();
            return -1;
        }

        if (runOclStageACanary(&g_ocl.api, g_ocl.context, g_ocl.queue, g_ocl.program,
                               stageAFaultFlags, "Cache: MISS") != 0) {
            oclReleaseRuntimeOnly();
            return -1;
        }

        if (runOclStageBSkewedTree(&g_ocl.api, g_ocl.context, g_ocl.queue, g_ocl.program,
                                   g_ocl.localSize,
                                   (faultMode == NB_OCL_FAULT_STAGE_B_BIT) ? 1 : 0,
                                   &stageBMaxDepth) != 0) {
            oclReleaseRuntimeOnly();
            return -1;
        }

        /* Defer atomic cache commit until Stage C passes 2 live steps with 0/N diffs. */
        g_ocl.stageCPending = 1;
        g_ocl.stageCStepsPassed = 0;
        g_ocl.faultMode = faultMode;
        g_ocl.pendingCacheValid = (haveCachePath && faultMode == NB_OCL_FAULT_NONE) ? 1 : 0;
        if (g_ocl.pendingCacheValid) {
            snprintf(g_ocl.pendingCachePath, sizeof(g_ocl.pendingCachePath), "%s", cachePath);
        } else {
            g_ocl.pendingCachePath[0] = '\0';
        }
    }

    dumpProgramBinaryIfRequested(&g_ocl.api, g_ocl.program, g_ocl.device);

    g_ocl.kernel = g_ocl.api.clCreateKernel(g_ocl.program, NB_OCL_KERNEL_NAME, &err);
    if (!g_ocl.kernel || err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clCreateKernel(\"%s\") failed (%s, %d).\n",
                NB_OCL_KERNEL_NAME, oclErrStr(err), (int)err);
        oclReleaseRuntimeOnly();
        return -1;
    }

    g_ocl.ready = 1;

    char gateSummary[64];
    if (cacheHit) {
        snprintf(gateSummary, sizeof(gateSummary), "StageA: PASS");
    } else {
        snprintf(gateSummary, sizeof(gateSummary), "StageA+B: PASS(d=%d) | StageC: PENDING", stageBMaxDepth);
    }

    if (g_slot.heldDev >= 0) {
        if (g_slot.pinnedCpu >= 0) {
            fprintf(stderr,
                    "[nbody_ocl] Initialized GPU: %s | CUs: %u | Driver: %s | CL1.2 | %s | Slot: GPU%d#%d (P-core CPU %d) | Cache: %s\n",
                    chosen.name, (unsigned)chosen.computeUnits, chosen.driverVersion,
                    gateSummary, g_slot.heldDev, g_slot.heldSlot, g_slot.pinnedCpu,
                    cacheHit ? "HIT" : "MISS");
        } else {
            fprintf(stderr,
                    "[nbody_ocl] Initialized GPU: %s | CUs: %u | Driver: %s | CL1.2 | %s | Slot: GPU%d#%d | Cache: %s\n",
                    chosen.name, (unsigned)chosen.computeUnits, chosen.driverVersion,
                    gateSummary, g_slot.heldDev, g_slot.heldSlot,
                    cacheHit ? "HIT" : "MISS");
        }
    } else {
        fprintf(stderr, "[nbody_ocl] Initialized GPU: %s | CUs: %u | Driver: %s | CL1.2 | %s | Cache: %s\n",
                chosen.name, (unsigned)chosen.computeUnits, chosen.driverVersion,
                gateSummary, cacheHit ? "HIT" : "MISS");
    }

    return 0;
}

int nbOclInit(const char* kernelSource)
{
    return nbOclInitOnDevice(kernelSource, -1);
}

/* ============================================================================
 * Delayed Background-Thread GPU Pre-Init (Overlapped with Last 20% of Phase 1)
 * ============================================================================ */

typedef struct OclPreinitState {
    int         started;
    int         joined;
    int         claimedDev;
    int         initRc;
    const char* kernelSource;
#if defined(_WIN32)
    HANDLE      thread;
#else
    pthread_t   thread;
    int         hasThread;
#endif
} OclPreinitState;

static OclPreinitState g_preinit;

int nbOclIsReady(void)
{
    if (g_preinit.started && !g_preinit.joined) {
        return 0;
    }
    return g_ocl.ready;
}

static void runPreinitWorkerBody(void)
{
    g_preinit.initRc = nbOclInitOnDevice(g_preinit.kernelSource, g_preinit.claimedDev);
    if (g_preinit.initRc == 0) {
        (void)nbOclPhase2Init(NULL);
        if (g_cuda.ready) {
            /* Unbind CUDA context from worker thread so main thread can bind it cleanly. */
            if (g_cuda.cuCtxSetCurrent) {
                (void)g_cuda.cuCtxSetCurrent(NULL);
            }
        }
    }
}

#if defined(_WIN32)
static DWORD WINAPI oclPreinitThreadProc(LPVOID param)
{
    (void)param;
    runPreinitWorkerBody();
    return 0;
}
#else
static void* oclPreinitThreadProc(void* param)
{
    (void)param;
    runPreinitWorkerBody();
    return NULL;
}
#endif

static void nbOclPreinitAsyncJoin(void)
{
    if (!g_preinit.started || g_preinit.joined) {
        return;
    }
#if defined(_WIN32)
    if (g_preinit.thread != NULL) {
        (void)WaitForSingleObject(g_preinit.thread, INFINITE);
        (void)CloseHandle(g_preinit.thread);
        g_preinit.thread = NULL;
    }
#else
    if (g_preinit.hasThread) {
        (void)pthread_join(g_preinit.thread, NULL);
        g_preinit.hasThread = 0;
    }
#endif
    g_preinit.joined = 1;

    if (g_preinit.initRc == 0) {
        if (g_cuda.ready && g_cuda.ctx && g_cuda.cuCtxSetCurrent) {
            (void)g_cuda.cuCtxSetCurrent(g_cuda.ctx);
        }
        if (!g_slot.manualMode) {
            applyFeederScheduling(g_slot.globalSlotIdx, g_slot.cachedCfg.feederPCores);
            if (g_slot.pinnedCpu >= 0) {
                fprintf(stderr, "[nbody_ocl] Feeder GPU%d#%d pinned compute thread to P-core CPU %d\n",
                        g_slot.heldDev, g_slot.heldSlot, g_slot.pinnedCpu);
            }
        }
    } else if (!g_slot.manualMode) {
        const int claimedDev = g_preinit.claimedDev;
        releaseHeldSlotMutex();
        if (claimedDev >= 0 && claimedDev < NB_OCL_MAX_MANAGED_GPUS) {
            g_slot.devUnavailable[claimedDev] = 1;
        }
        if (claimedDev == 0 || !hasAnyAvailableConfiguredGpu(&g_slot.cachedCfg)) {
            g_slot.noGpuOnHost = 1;
            restoreScheduling();
        } else {
            applyECoreQuarantine(&g_slot.cachedCfg);
        }
    }
}

static int g_oclAtexitRegistered = 0;

static void registerOclShutdownOnce(void)
{
    if (!g_oclAtexitRegistered) {
        g_oclAtexitRegistered = 1;
        atexit(nbOclShutdown);
    }
}

void nbOclPreinitAsyncStart(const char* kernelSource)
{
    if (!kernelSource || kernelSource[0] == '\0' || g_slot.firstCallDone || g_preinit.started) {
        return;
    }
    const char* envPre = getenv("NBODY_OCL_PREINIT");
    if (envPre && (strcmp(envPre, "0") == 0 || equalsAsciiCaseInsensitive(envPre, "off"))) {
        return;
    }

    g_slot.firstCallDone = 1;
    g_slot.stepCalls = 1u;

    const char* envDev = getenv("NBODY_OCL_DEVICE");
    if (envDev && envDev[0] != '\0') {
        g_slot.manualMode = 1;
        if (strcmp(envDev, "-1") == 0) {
            return;
        }
        registerOclShutdownOnce();
        g_preinit.claimedDev = -1;
    } else {
        g_slot.manualMode = 0;
        registerOclShutdownOnce();
        loadSlotConfig(&g_slot.cachedCfg);
        /* Claim named GPU slot mutex on the MAIN thread (Win32 mutex ownership is thread-bound). */
        if (tryClaimGpuSlot(&g_slot.cachedCfg) != 0) {
            applyECoreQuarantine(&g_slot.cachedCfg);
            return;
        }
        g_preinit.claimedDev = g_slot.heldDev;
    }

    g_preinit.kernelSource = kernelSource;
    g_preinit.initRc = -1;
    g_preinit.started = 1;
    g_preinit.joined = 0;

#if defined(_WIN32)
    g_preinit.thread = CreateThread(NULL, 0, oclPreinitThreadProc, NULL, 0, NULL);
    if (g_preinit.thread == NULL) {
        runPreinitWorkerBody();
        nbOclPreinitAsyncJoin();
    }
#else
    if (pthread_create(&g_preinit.thread, NULL, oclPreinitThreadProc, NULL) == 0) {
        g_preinit.hasThread = 1;
    } else {
        runPreinitWorkerBody();
        nbOclPreinitAsyncJoin();
    }
#endif
}

int nbOclEnsureStepReady(const char* kernelSource, unsigned int step)
{
    nbOclPreinitAsyncJoin();
    if (!g_slot.firstCallDone) {
        g_slot.firstCallDone = 1;
        g_slot.stepCalls = 1u;
        g_slot.pollSnapValid = 0;

        const char* envDev = getenv("NBODY_OCL_DEVICE");
        if (envDev && envDev[0] != '\0') {
            g_slot.manualMode = 1;
            if (strcmp(envDev, "-1") == 0) {
                return 0;
            }
            if (nbOclInitOnDevice(kernelSource, -1) == 0) {
                registerOclShutdownOnce();
                return 1;
            }
            return 0;
        }

        g_slot.manualMode = 0;
        registerOclShutdownOnce();

        loadSlotConfig(&g_slot.cachedCfg);
        if (tryClaimGpuSlot(&g_slot.cachedCfg) == 0) {
            const int claimedDev = g_slot.heldDev;
            /* Keep process affinity unrestricted during OpenCL init, then pin compute thread. */
            if (nbOclInitOnDevice(kernelSource, claimedDev) == 0) {
                applyFeederScheduling(g_slot.globalSlotIdx, g_slot.cachedCfg.feederPCores);
                if (g_slot.pinnedCpu >= 0) {
                    fprintf(stderr, "[nbody_ocl] Feeder GPU%d#%d pinned compute thread to P-core CPU %d\n",
                            g_slot.heldDev, g_slot.heldSlot, g_slot.pinnedCpu);
                }
                return 1;
            }
            releaseHeldSlotMutex();
            if (claimedDev >= 0 && claimedDev < NB_OCL_MAX_MANAGED_GPUS) {
                g_slot.devUnavailable[claimedDev] = 1;
            }
            if (claimedDev == 0 || !hasAnyAvailableConfiguredGpu(&g_slot.cachedCfg)) {
                /* No eligible FP64 GPU on host: keep full P+E OS scheduling (no E-core quarantine). */
                g_slot.noGpuOnHost = 1;
                restoreScheduling();
                return 0;
            }
        }

        applyECoreQuarantine(&g_slot.cachedCfg);
        return 0;
    }

    if (g_slot.manualMode) {
        return g_ocl.ready;
    }

    if (g_slot.noGpuOnHost) {
        return 0;
    }

    const unsigned int callIdx = g_slot.stepCalls++;
    if ((callIdx & (NB_OCL_PROMOTE_INTERVAL - 1u)) != 0u) {
        return g_ocl.ready;
    }

    const int isConfigPoll = ((callIdx & (NB_OCL_POLL_INTERVAL - 1u)) == 0u);
    if (isConfigPoll) {
        if (g_slot.pollSnapValid && g_slot.pollSnapCallIdx == callIdx) {
            g_slot.cachedCfg = g_slot.pollSnapCfg;
            g_slot.pollSnapValid = 0;
        } else {
            loadSlotConfig(&g_slot.cachedCfg);
            g_slot.pollSnapValid = 0;
        }
    }

    if (g_slot.heldDev >= 0) {
        if (!isConfigPoll) {
            return g_ocl.ready;
        }
        int limit = (g_slot.heldDev < NB_OCL_MAX_MANAGED_GPUS) ? g_slot.cachedCfg.gpuSlots[g_slot.heldDev] : 0;
        if (g_slot.heldSlot >= limit) {
            fprintf(stderr,
                    "[nbody_ocl] Live config release at step %u: GPU%d#%d >= limit %d; releasing GPU and falling back to CPU.\n",
                    step, g_slot.heldDev, g_slot.heldSlot, limit);
            oclReleaseRuntimeOnly();
            releaseHeldSlotMutex();
            restoreScheduling();
            applyECoreQuarantine(&g_slot.cachedCfg);
            return 0;
        }
        /* Re-apply feeder scheduling in case feeder_pcores changed */
        applyFeederScheduling(g_slot.globalSlotIdx, g_slot.cachedCfg.feederPCores);
        return g_ocl.ready;
    }

    /* Currently on CPU overflow: check every 16 steps against cached config (reloaded every 64 steps). */
    if (hasAnyAvailableConfiguredGpu(&g_slot.cachedCfg) &&
        tryClaimGpuSlot(&g_slot.cachedCfg) == 0) {
        const int claimedDev = g_slot.heldDev;
        restoreScheduling();
        if (nbOclInitOnDevice(kernelSource, claimedDev) == 0) {
            applyFeederScheduling(g_slot.globalSlotIdx, g_slot.cachedCfg.feederPCores);
            if (g_slot.pinnedCpu >= 0) {
                fprintf(stderr,
                        "[nbody_ocl] Promoted overflow task to GPU%d#%d (P-core CPU %d) at step %u.\n",
                        g_slot.heldDev, g_slot.heldSlot, g_slot.pinnedCpu, step);
            } else {
                fprintf(stderr,
                        "[nbody_ocl] Promoted overflow task to GPU%d#%d at step %u.\n",
                        g_slot.heldDev, g_slot.heldSlot, step);
            }
            return 1;
        }
        releaseHeldSlotMutex();
        if (claimedDev >= 0 && claimedDev < NB_OCL_MAX_MANAGED_GPUS) {
            g_slot.devUnavailable[claimedDev] = 1;
        }
        if (claimedDev == 0 || !hasAnyAvailableConfiguredGpu(&g_slot.cachedCfg)) {
            g_slot.noGpuOnHost = 1;
            restoreScheduling();
            return 0;
        }
        applyECoreQuarantine(&g_slot.cachedCfg);
        return 0;
    }

    if (isConfigPoll) {
        applyECoreQuarantine(&g_slot.cachedCfg);
    }
    return 0;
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
    const int*    bodyEps2Idx,
    int           nBodies,
    const double* eps2Matrix,
    int           eps2Size,
    double        eps2Min,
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
        !dfsBodyOrder || !bodyPos4 || !bodyEps2Idx || !eps2Matrix || eps2Size <= 0) {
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

    if (g_cuda.ready) {
        return cudaSubmitGravity(flatNodes, nNodes, nodeBytes,
                                 flatQuads, nQuads, quadBytes,
                                 dfsBodyOrder, bodyPos4, bodyEps2Idx,
                                 nBodies, eps2Matrix, eps2Size, eps2Min, useQuad);
    }

    size_t nodesBytesTotal = 0;
    size_t quadsBytesTotal = 0;
    size_t dfsBytesTotal = 0;
    size_t pos4BytesTotal = 0;
    size_t typeBytesTotal = 0;
    size_t eps2Count = 0;
    size_t eps2BytesTotal = 0;
    size_t acc4BytesTotal = 0;

    if (checkedMulSize(nNodes, nodeBytes, &nodesBytesTotal) != 0 ||
        checkedMulSize(nQuads, quadBytes, &quadsBytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, sizeof(int), &dfsBytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, 4u * sizeof(double), &pos4BytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, sizeof(int), &typeBytesTotal) != 0 ||
        checkedMulSize((size_t)eps2Size, (size_t)eps2Size, &eps2Count) != 0 ||
        checkedMulSize(eps2Count, sizeof(double), &eps2BytesTotal) != 0 ||
        checkedMulSize((size_t)nBodies, 4u * sizeof(double), &acc4BytesTotal) != 0) {
        fprintf(stderr, "[nbody_ocl] nbOclSubmitGravity: buffer byte size overflow.\n");
        return -1;
    }

    /* Lazily allocate or grow persistent GPU buffers. */
    const size_t prevCapBodyType = g_ocl.capBodyTypeBytes;
    const size_t prevCapEps2     = g_ocl.capEps2Bytes;
    if (ensureBufferCapacity(&g_ocl.bufNodes, &g_ocl.capNodesBytes,
                             nodesBytesTotal, CL_MEM_READ_WRITE, 1) != 0 ||
        ensureBufferCapacity(&g_ocl.bufQuads, &g_ocl.capQuadsBytes,
                             (useQuad && nQuads > 0) ? quadsBytesTotal : NB_OCL_MIN_BUF_BYTES,
                             CL_MEM_READ_WRITE, 1) != 0 ||
        ensureBufferCapacity(&g_ocl.bufDfsOrder, &g_ocl.capDfsOrderBytes,
                             dfsBytesTotal, CL_MEM_READ_WRITE, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufBodyPos4, &g_ocl.capBodyPos4Bytes,
                             pos4BytesTotal, CL_MEM_READ_WRITE, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufBodyType, &g_ocl.capBodyTypeBytes,
                             typeBytesTotal, CL_MEM_READ_ONLY, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufEps2, &g_ocl.capEps2Bytes,
                             eps2BytesTotal, CL_MEM_READ_ONLY, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufOutAcc4, &g_ocl.capOutAcc4Bytes,
                             acc4BytesTotal, CL_MEM_READ_WRITE, 0) != 0) {
        return -1;
    }
    if (g_ocl.capBodyTypeBytes != prevCapBodyType) {
        g_ocl.bodyTypeUploadedBytes = 0;
    }
    if (g_ocl.capEps2Bytes != prevCapEps2) {
        g_ocl.eps2UploadedBytes = 0;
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

    if (g_ocl.bodyTypeUploadedBytes != typeBytesTotal) {
        err = g_ocl.api.clEnqueueWriteBuffer(
            g_ocl.queue, g_ocl.bufBodyType, CL_FALSE, 0, typeBytesTotal, bodyEps2Idx, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr, "[nbody_ocl] Write bufBodyType failed (%s, %d).\n", oclErrStr(err), (int)err);
            goto fail;
        }
        g_ocl.bodyTypeUploadedBytes = typeBytesTotal;
    }

    if (g_ocl.eps2UploadedBytes != eps2BytesTotal) {
        err = g_ocl.api.clEnqueueWriteBuffer(
            g_ocl.queue, g_ocl.bufEps2, CL_FALSE, 0, eps2BytesTotal, eps2Matrix, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            fprintf(stderr, "[nbody_ocl] Write bufEps2 failed (%s, %d).\n", oclErrStr(err), (int)err);
            goto fail;
        }
        g_ocl.eps2UploadedBytes = eps2BytesTotal;
    }

    /* Bind kernel arguments matching v1.97 nbGravity_flat ABI. */
    const cl_int kNodes = (cl_int)nNodes;
    const cl_int kQuads = (useQuad && nQuads > 0) ? (cl_int)nQuads : 0;
    const cl_int kBodies = (cl_int)nBodies;
    const cl_int kEps2Size = (cl_int)eps2Size;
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
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_mem), &g_ocl.bufEps2))     != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_int), &kEps2Size))         != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(double), &eps2Min))           != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_int), &kUseQuad))          != CL_SUCCESS ||
        (err = g_ocl.api.clSetKernelArg(g_ocl.kernel, arg++, sizeof(cl_mem), &g_ocl.bufOutAcc4))  != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clSetKernelArg(index %u) failed (%s, %d).\n",
                (unsigned)(arg - 1u), oclErrStr(err), (int)err);
        goto fail;
    }

    /* Launch 1D NDRange rounded up to vendor-selected local work size (32 or 64). */
    const size_t localSize = g_ocl.localSize ? g_ocl.localSize : NB_OCL_LOCAL_SIZE;
    const size_t globalSize = (((size_t)nBodies + localSize - 1u) / localSize) * localSize;

    if (g_ocl.pendingGravEvent && g_ocl.api.clReleaseEvent) {
        (void)g_ocl.api.clReleaseEvent(g_ocl.pendingGravEvent);
        g_ocl.pendingGravEvent = NULL;
    }

    cl_event* evPtr = (g_ocl.emaSleepEnabled && g_ocl.api.clGetEventInfo && g_ocl.api.clReleaseEvent)
        ? &g_ocl.pendingGravEvent
        : NULL;

    err = g_ocl.api.clEnqueueNDRangeKernel(
        g_ocl.queue, g_ocl.kernel, 1u, NULL, &globalSize, &localSize, 0, NULL, evPtr);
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

static void oclSleepHighResMs(double ms)
{
    if (ms <= 0.0) {
        return;
    }
#if defined(_WIN32)
    typedef HANDLE (WINAPI *PFN_CreateWaitableTimerExW)(
        LPSECURITY_ATTRIBUTES, LPCWSTR, DWORD, DWORD);
    if (!g_ocl.hiResTimerTried) {
        g_ocl.hiResTimerTried = 1;
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        if (k32) {
            PFN_CreateWaitableTimerExW fn =
                (PFN_CreateWaitableTimerExW)(void*)GetProcAddress(k32, "CreateWaitableTimerExW");
            if (fn) {
                /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION = 0x00000002 (Win10 1803+) */
                g_ocl.hiResTimer = fn(NULL, NULL, 0x00000002u, TIMER_ALL_ACCESS);
            }
        }
    }
    if (g_ocl.hiResTimer) {
        LARGE_INTEGER due;
        due.QuadPart = -(LONGLONG)(ms * 10000.0); /* 100-ns intervals, relative */
        if (SetWaitableTimer(g_ocl.hiResTimer, &due, 0, NULL, NULL, FALSE)) {
            (void)WaitForSingleObject(g_ocl.hiResTimer, INFINITE);
            return;
        }
    }
    if (ms >= 1.5) {
        Sleep((DWORD)(ms - 0.5));
    }
#else
    struct timespec ts;
    int64_t ns = (int64_t)(ms * 1000000.0);
    ts.tv_sec  = (time_t)(ns / 1000000000LL);
    ts.tv_nsec = (long)(ns % 1000000000LL);
    (void)clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, NULL);
#endif
}

static void oclEmaWaitForPendingEvent(void)
{
    if (!g_ocl.pendingGravEvent) {
        return;
    }
    cl_int status = -1;
    if (g_ocl.api.clGetEventInfo(g_ocl.pendingGravEvent, CL_EVENT_COMMAND_EXECUTION_STATUS,
                                 sizeof(status), &status, NULL) != CL_SUCCESS ||
        status <= CL_COMPLETE) {
        (void)g_ocl.api.clReleaseEvent(g_ocl.pendingGravEvent);
        g_ocl.pendingGravEvent = NULL;
        return;
    }

    const double t0 = nbOclNowMs();
    if (g_ocl.waitEmaInit) {
        const double sleepMs = g_ocl.waitEmaMs - 1.5 * g_ocl.waitMadMs - 0.5;
        if (sleepMs >= 0.6) {
            oclSleepHighResMs(sleepMs);
        }
    }

    /* Non-blocking tail poll with polite CPU pause until kernel completes */
    for (;;) {
        status = -1;
        if (g_ocl.api.clGetEventInfo(g_ocl.pendingGravEvent, CL_EVENT_COMMAND_EXECUTION_STATUS,
                                     sizeof(status), &status, NULL) != CL_SUCCESS ||
            status <= CL_COMPLETE) {
            break;
        }
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(_WIN32)
        YieldProcessor();
#else
        sched_yield();
#endif
    }

    const double actualWait = nbOclNowMs() - t0;
    if (!g_ocl.waitEmaInit) {
        g_ocl.waitEmaMs = actualWait;
        g_ocl.waitMadMs = actualWait * 0.15;
        g_ocl.waitEmaInit = 1;
    } else {
        double diff = actualWait - g_ocl.waitEmaMs;
        if (diff < 0.0) diff = -diff;
        g_ocl.waitEmaMs = 0.8 * g_ocl.waitEmaMs + 0.2 * actualWait;
        g_ocl.waitMadMs = 0.8 * g_ocl.waitMadMs + 0.2 * diff;
    }

    (void)g_ocl.api.clReleaseEvent(g_ocl.pendingGravEvent);
    g_ocl.pendingGravEvent = NULL;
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

    if (g_cuda.ready) {
        return cudaCollectGravity(nBodies, outAcc4);
    }

    size_t acc4BytesTotal = 0;
    if (checkedMulSize((size_t)nBodies, 4u * sizeof(double), &acc4BytesTotal) != 0) {
        fprintf(stderr, "[nbody_ocl] nbOclCollectGravity: buffer byte size overflow.\n");
        return -1;
    }

    /* On busy-spinning OpenCL drivers (NVIDIA/Intel, or NBODY_OCL_SLEEP=1), sleep before D2H readback. */
    if (g_ocl.pendingGravEvent) {
        oclEmaWaitForPendingEvent();
    }

    /* Blocking D2H readback synchronizes the in-order queue and completes all transfers. */
    cl_int err = g_ocl.api.clEnqueueReadBuffer(
        g_ocl.queue, g_ocl.bufOutAcc4, CL_TRUE, 0, acc4BytesTotal, outAcc4, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[nbody_ocl] clEnqueueReadBuffer(outAcc4) failed (%s, %d).\n",
                oclErrStr(err), (int)err);
        if (g_ocl.pendingGravEvent && g_ocl.api.clReleaseEvent) {
        (void)g_ocl.api.clReleaseEvent(g_ocl.pendingGravEvent);
        g_ocl.pendingGravEvent = NULL;
    }
#if defined(_WIN32)
    if (g_ocl.hiResTimer) {
        (void)CloseHandle(g_ocl.hiResTimer);
        g_ocl.hiResTimer = NULL;
    }
#endif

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
    const int*    bodyEps2Idx,
    int           nBodies,
    const double* eps2Matrix,
    int           eps2Size,
    double        eps2Min,
    int           useQuad,
    double*       outAcc4)
{
    if (nbOclSubmitGravity(
            flatNodes, nNodes, nodeBytes,
            flatQuads, nQuads, quadBytes,
            dfsBodyOrder, bodyPos4, bodyEps2Idx, nBodies,
            eps2Matrix, eps2Size, eps2Min, useQuad) != 0) {
        return -1;
    }
    return nbOclCollectGravity(nBodies, outAcc4);
}

/* ============================================================================
 * r5 Full GPU-Resident Phase 2 OpenCL Implementation (0.0 drift, 0 FP64 FMA)
 * ============================================================================ */

static size_t roundUpWg(size_t n, size_t wg)
{
    if (n == 0) return wg;
    return ((n + wg - 1u) / wg) * wg;
}

static int ensureP2TreeCellBuffers(size_t neededCells)
{
    if (g_ocl.bufTreeCells && g_ocl.capTreeCells >= neededCells) {
        return 0;
    }
    size_t newCap = neededCells;
    if (g_ocl.capTreeCells > 0 && newCap < g_ocl.capTreeCells * 2u) {
        newCap = g_ocl.capTreeCells * 2u;
    }

    if (g_ocl.bufTreeCells)    { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufTreeCells);    g_ocl.bufTreeCells = NULL; }
    if (g_ocl.bufCellOctCount) { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufCellOctCount); g_ocl.bufCellOctCount = NULL; }
    if (g_ocl.bufCellOctLeaf)  { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufCellOctLeaf);  g_ocl.bufCellOctLeaf = NULL; }
    if (g_ocl.bufCellOctChild) { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufCellOctChild); g_ocl.bufCellOctChild = NULL; }
    g_ocl.capTreeCells = 0;

    cl_int err = CL_SUCCESS;
    g_ocl.bufTreeCells    = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_WRITE, newCap * 176u, NULL, &err);
    if (!g_ocl.bufTreeCells || err != CL_SUCCESS) return -1;
    g_ocl.bufCellOctCount = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_WRITE, newCap * 8u * sizeof(int), NULL, &err);
    if (!g_ocl.bufCellOctCount || err != CL_SUCCESS) return -1;
    g_ocl.bufCellOctLeaf  = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_WRITE, newCap * 8u * sizeof(int), NULL, &err);
    if (!g_ocl.bufCellOctLeaf || err != CL_SUCCESS) return -1;
    g_ocl.bufCellOctChild = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_WRITE, newCap * 8u * sizeof(int), NULL, &err);
    if (!g_ocl.bufCellOctChild || err != CL_SUCCESS) return -1;

    g_ocl.capTreeCells = newCap;
    return 0;
}

static int ensureP2BodyScratchBuffers(size_t nBodies)
{
    if (g_ocl.bufActBodiesA && g_ocl.capActBodies >= nBodies) {
        return 0;
    }
    if (g_ocl.bufActBodiesA) { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufActBodiesA); g_ocl.bufActBodiesA = NULL; }
    if (g_ocl.bufActBodiesB) { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufActBodiesB); g_ocl.bufActBodiesB = NULL; }
    if (g_ocl.bufActCellA)   { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufActCellA);   g_ocl.bufActCellA = NULL; }
    if (g_ocl.bufActCellB)   { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufActCellB);   g_ocl.bufActCellB = NULL; }
    if (g_ocl.bufBodyOct)    { (void)g_ocl.api.clReleaseMemObject(g_ocl.bufBodyOct);    g_ocl.bufBodyOct = NULL; }
    g_ocl.capActBodies = 0;

    cl_int err = CL_SUCCESS;
    const size_t minN = (nBodies > 64u) ? nBodies : 64u;
    g_ocl.bufActBodiesA = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_WRITE, minN * sizeof(int), NULL, &err);
    if (!g_ocl.bufActBodiesA || err != CL_SUCCESS) return -1;
    g_ocl.bufActBodiesB = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_WRITE, minN * sizeof(int), NULL, &err);
    if (!g_ocl.bufActBodiesB || err != CL_SUCCESS) return -1;
    g_ocl.bufActCellA   = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_WRITE, minN * sizeof(int), NULL, &err);
    if (!g_ocl.bufActCellA || err != CL_SUCCESS) return -1;
    g_ocl.bufActCellB   = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_WRITE, minN * sizeof(int), NULL, &err);
    if (!g_ocl.bufActCellB || err != CL_SUCCESS) return -1;
    g_ocl.bufBodyOct    = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_WRITE, minN * sizeof(unsigned char), NULL, &err);
    if (!g_ocl.bufBodyOct || err != CL_SUCCESS) return -1;

    g_ocl.capActBodies = minN;
    return 0;
}

static int cudaEnsureP2TreeCellBuffers(size_t neededCells)
{
    if (g_cuda.bufTreeCells && g_cuda.capTreeCells >= neededCells) {
        return 0;
    }
    size_t newCap = neededCells;
    if (g_cuda.capTreeCells > 0 && newCap < g_cuda.capTreeCells * 2u) {
        newCap = g_cuda.capTreeCells * 2u;
    }

    if (g_cuda.bufTreeCells)    { (void)g_cuda.cuMemFree_v2(g_cuda.bufTreeCells);    g_cuda.bufTreeCells = 0; }
    if (g_cuda.bufCellOctCount) { (void)g_cuda.cuMemFree_v2(g_cuda.bufCellOctCount); g_cuda.bufCellOctCount = 0; }
    if (g_cuda.bufCellOctLeaf)  { (void)g_cuda.cuMemFree_v2(g_cuda.bufCellOctLeaf);  g_cuda.bufCellOctLeaf = 0; }
    if (g_cuda.bufCellOctChild) { (void)g_cuda.cuMemFree_v2(g_cuda.bufCellOctChild); g_cuda.bufCellOctChild = 0; }
    g_cuda.capTreeCells = 0;

    if (g_cuda.cuMemAlloc_v2(&g_cuda.bufTreeCells,    newCap * 176u) != CUDA_SUCCESS ||
        g_cuda.cuMemAlloc_v2(&g_cuda.bufCellOctCount, newCap * 8u * sizeof(int)) != CUDA_SUCCESS ||
        g_cuda.cuMemAlloc_v2(&g_cuda.bufCellOctLeaf,  newCap * 8u * sizeof(int)) != CUDA_SUCCESS ||
        g_cuda.cuMemAlloc_v2(&g_cuda.bufCellOctChild, newCap * 8u * sizeof(int)) != CUDA_SUCCESS) {
        return -1;
    }
    g_cuda.capTreeCells = newCap;
    return 0;
}

static int cudaEnsureP2BodyScratchBuffers(size_t nBodies)
{
    if (g_cuda.bufActBodiesA && g_cuda.capActBodies >= nBodies) {
        return 0;
    }
    if (g_cuda.bufActBodiesA) { (void)g_cuda.cuMemFree_v2(g_cuda.bufActBodiesA); g_cuda.bufActBodiesA = 0; }
    if (g_cuda.bufActBodiesB) { (void)g_cuda.cuMemFree_v2(g_cuda.bufActBodiesB); g_cuda.bufActBodiesB = 0; }
    if (g_cuda.bufActCellA)   { (void)g_cuda.cuMemFree_v2(g_cuda.bufActCellA);   g_cuda.bufActCellA = 0; }
    if (g_cuda.bufActCellB)   { (void)g_cuda.cuMemFree_v2(g_cuda.bufActCellB);   g_cuda.bufActCellB = 0; }
    if (g_cuda.bufBodyOct)    { (void)g_cuda.cuMemFree_v2(g_cuda.bufBodyOct);    g_cuda.bufBodyOct = 0; }
    g_cuda.capActBodies = 0;

    const size_t minN = (nBodies > 64u) ? nBodies : 64u;
    if (g_cuda.cuMemAlloc_v2(&g_cuda.bufActBodiesA, minN * sizeof(int)) != CUDA_SUCCESS ||
        g_cuda.cuMemAlloc_v2(&g_cuda.bufActBodiesB, minN * sizeof(int)) != CUDA_SUCCESS ||
        g_cuda.cuMemAlloc_v2(&g_cuda.bufActCellA,   minN * sizeof(int)) != CUDA_SUCCESS ||
        g_cuda.cuMemAlloc_v2(&g_cuda.bufActCellB,   minN * sizeof(int)) != CUDA_SUCCESS ||
        g_cuda.cuMemAlloc_v2(&g_cuda.bufBodyOct,    minN * sizeof(unsigned char)) != CUDA_SUCCESS) {
        return -1;
    }
    g_cuda.capActBodies = minN;
    return 0;
}

static int cudaPhase2Init(void)
{
    if (!g_cuda.ready || !g_cuda.mod) {
        return -1;
    }
    if (g_cuda.p2Ready) {
        return 0;
    }

    CUresult cr;
    if ((cr = g_cuda.cuModuleGetFunction(&g_cuda.kLeapfrogPosVel,            g_cuda.mod, "nbLeapfrogPosVel")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kLeapfrogVel,               g_cuda.mod, "nbLeapfrogVel")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kExtAndLmcAdd,              g_cuda.mod, "nbExtAndLmcAdd")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kTreeBBoxInit,              g_cuda.mod, "nbTreeBBoxInit")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kTreeLevelCount,            g_cuda.mod, "nbTreeLevelCount")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kTreeLevelCreateCells,      g_cuda.mod, "nbTreeLevelCreateCells")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kTreeLevelCompact,          g_cuda.mod, "nbTreeLevelCompact")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kTreeTailFinish,            g_cuda.mod, "nbTreeTailFinish")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kTreeBottomUpCofMQuad,      g_cuda.mod, "nbTreeBottomUpCofMQuad")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kTreeBottomUpCofMQuadRange, g_cuda.mod, "nbTreeBottomUpCofMQuadRange")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kTreeTopDownFlatten,        g_cuda.mod, "nbTreeTopDownFlatten")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&g_cuda.kTreeTopDownFlattenRange,   g_cuda.mod, "nbTreeTopDownFlattenRange")) != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] Phase 2 cuModuleGetFunction failed (%s, %d).\n", cudaErrName(cr), (int)cr);
        return -1;
    }

    if ((cr = g_cuda.cuMemAlloc_v2(&g_cuda.bufPotParams, sizeof(NbGpuPotParams))) != CUDA_SUCCESS ||
        (cr = g_cuda.cuMemAlloc_v2(&g_cuda.bufTreeState, sizeof(GpuTreeStateHost))) != CUDA_SUCCESS) {
        fprintf(stderr, "[nbody_cuda] Phase 2 small buffer alloc failed (%s, %d).\n", cudaErrName(cr), (int)cr);
        return -1;
    }

    /* Dedicated page-aligned host buffer for 808-byte GpuTreeState DMA readback (zero page-sharing hazard). */
    if (!g_cuda.pinnedTreeStateHost) {
#if defined(_WIN32)
        g_cuda.pinnedTreeStateHost = VirtualAlloc(NULL, 4096u, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
        void* p = NULL;
        if (posix_memalign(&p, 4096u, 4096u) == 0) {
            g_cuda.pinnedTreeStateHost = p;
        }
#endif
        if (g_cuda.pinnedTreeStateHost && g_cuda.pinEnabled && g_cuda.cuMemHostRegister_v2) {
            if (g_cuda.cuMemHostRegister_v2(g_cuda.pinnedTreeStateHost, 4096u, 0u) == CUDA_SUCCESS) {
                g_cuda.pinnedTreeStateReg = 1;
            }
        }
    }

    g_cuda.p2Ready = 1;
    return 0;
}

static int cudaPhase2UploadState(
    const double*         bodyPos4,
    const double*         bodyVel4,
    const double*         outAcc4,
    const int*            bodyEps2Idx,
    int                   nBodies,
    const double*         eps2Matrix,
    int                   eps2Size,
    const NbGpuPotParams* potParams,
    double                initialRsize)
{
    const size_t pos4Bytes = (size_t)nBodies * 4u * sizeof(double);
    const size_t typeBytes = (size_t)nBodies * sizeof(int);
    const size_t dfsBytes  = (size_t)nBodies * sizeof(int);
    const size_t eps2Bytes = (size_t)eps2Size * (size_t)eps2Size * sizeof(double);
    const size_t initCells = (size_t)nBodies * 2u + 4096u;
    const size_t initNodes = ((size_t)nBodies + initCells) * 64u;
    const size_t initQuads = initCells * 48u;

    if (cudaEnsureBuffer(&g_cuda.bufBodyPos4, &g_cuda.capBodyPos4Bytes, pos4Bytes, 0) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufBodyVel4, &g_cuda.capBodyVel4Bytes, pos4Bytes, 0) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufOutAcc4,  &g_cuda.capOutAcc4Bytes,  pos4Bytes, 0) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufBodyType, &g_cuda.capBodyTypeBytes, typeBytes, 0) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufDfsOrder, &g_cuda.capDfsOrderBytes, dfsBytes,  0) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufEps2,     &g_cuda.capEps2Bytes,     eps2Bytes, 0) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufNodes,    &g_cuda.capNodesBytes,    initNodes, 1) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufQuads,    &g_cuda.capQuadsBytes,    initQuads, 1) != 0 ||
        cudaEnsureP2TreeCellBuffers(initCells) != 0 ||
        cudaEnsureP2BodyScratchBuffers((size_t)nBodies) != 0) {
        return -1;
    }

    GpuTreeStateHost st;
    memset(&st, 0, sizeof(st));
    st.rsize = initialRsize;

    if (g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufBodyPos4, bodyPos4, pos4Bytes, g_cuda.stream) != CUDA_SUCCESS ||
        g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufBodyVel4, bodyVel4, pos4Bytes, g_cuda.stream) != CUDA_SUCCESS) {
        return -1;
    }
    if (outAcc4) {
        if (g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufOutAcc4, outAcc4, pos4Bytes, g_cuda.stream) != CUDA_SUCCESS) {
            return -1;
        }
    }
    if (g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufBodyType,  bodyEps2Idx, typeBytes, g_cuda.stream) != CUDA_SUCCESS ||
        g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufEps2,      eps2Matrix,  eps2Bytes, g_cuda.stream) != CUDA_SUCCESS ||
        g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufPotParams, potParams,   sizeof(NbGpuPotParams), g_cuda.stream) != CUDA_SUCCESS ||
        g_cuda.cuMemcpyHtoDAsync_v2(g_cuda.bufTreeState, &st,         sizeof(GpuTreeStateHost), g_cuda.stream) != CUDA_SUCCESS ||
        g_cuda.cuStreamSynchronize(g_cuda.stream) != CUDA_SUCCESS) {
        return -1;
    }

    /* Ensure no legacy r4 multi-MB host staging buffers remain pinned once GPU Phase 2 is active. */
    cudaUnpinAllR4Buffers();
    g_cuda.p2Active = 1;

    g_cuda.bodyTypeUploadedBytes = typeBytes;
    g_cuda.eps2UploadedBytes     = eps2Bytes;
    g_cuda.p2PrevMaxDepth        = 0;
    return 0;
}

static int cudaPhase2DownloadState(
    int     nBodies,
    double* bodyPos4,
    double* bodyVel4,
    double* outAcc4,
    double* outRsize,
    int*    outIncest,
    int*    outCrlibmFallback,
    int*    outStructErr)
{
    const size_t pos4Bytes = (size_t)nBodies * 4u * sizeof(double);
    GpuTreeStateHost stLocal;
    GpuTreeStateHost* stPtr = g_cuda.pinnedTreeStateHost
        ? (GpuTreeStateHost*)g_cuda.pinnedTreeStateHost
        : &stLocal;

    if (bodyPos4 && g_cuda.cuMemcpyDtoHAsync_v2(bodyPos4, g_cuda.bufBodyPos4, pos4Bytes, g_cuda.stream) != CUDA_SUCCESS) return -1;
    if (bodyVel4 && g_cuda.cuMemcpyDtoHAsync_v2(bodyVel4, g_cuda.bufBodyVel4, pos4Bytes, g_cuda.stream) != CUDA_SUCCESS) return -1;
    if (outAcc4  && g_cuda.cuMemcpyDtoHAsync_v2(outAcc4,  g_cuda.bufOutAcc4,  pos4Bytes, g_cuda.stream) != CUDA_SUCCESS) return -1;
    if (g_cuda.cuMemcpyDtoHAsync_v2(stPtr, g_cuda.bufTreeState, sizeof(GpuTreeStateHost), g_cuda.stream) != CUDA_SUCCESS) return -1;
    if (g_cuda.cuStreamSynchronize(g_cuda.stream) != CUDA_SUCCESS) return -1;

    if (outRsize)          *outRsize          = stPtr->rsize;
    if (outIncest)         *outIncest         = stPtr->status[0];
    if (outCrlibmFallback) *outCrlibmFallback = stPtr->status[1];
    if (outStructErr)      *outStructErr      = stPtr->status[2];
    return 0;
}

static int cudaPhase2LeapfrogPosVel(
    int nBodies, double dt, double acc_i_x, double acc_i_y, double acc_i_z)
{
    void* params[8] = {
        &g_cuda.bufBodyPos4, &g_cuda.bufBodyVel4, &g_cuda.bufOutAcc4,
        &nBodies, &dt, &acc_i_x, &acc_i_y, &acc_i_z
    };
    unsigned grid = ((unsigned)nBodies + 63u) / 64u;
    return (g_cuda.cuLaunchKernel(g_cuda.kLeapfrogPosVel, grid, 1u, 1u, 64u, 1u, 1u, 0u,
                                  g_cuda.stream, params, NULL) == CUDA_SUCCESS) ? 0 : -1;
}

static int cudaPhase2LeapfrogVel(
    int nBodies, double dt, double acc_i1_x, double acc_i1_y, double acc_i1_z)
{
    void* params[7] = {
        &g_cuda.bufBodyVel4, &g_cuda.bufOutAcc4,
        &nBodies, &dt, &acc_i1_x, &acc_i1_y, &acc_i1_z
    };
    unsigned grid = ((unsigned)nBodies + 63u) / 64u;
    return (g_cuda.cuLaunchKernel(g_cuda.kLeapfrogVel, grid, 1u, 1u, 64u, 1u, 1u, 0u,
                                  g_cuda.stream, params, NULL) == CUDA_SUCCESS) ? 0 : -1;
}

static int cudaEnqueueTreeLevelRange(int nBodies, int dStart, int dEnd, double realEpsilon)
{
    int capCellsArg = (int)g_cuda.capTreeCells;
    const unsigned bodyGrid = ((unsigned)nBodies + 63u) / 64u;

    for (int d = dStart; d < dEnd && d < NB_GPU_MAX_LEVELS - 1; ++d) {
        CUdeviceptr actBIn  = (d & 1) ? g_cuda.bufActBodiesB : g_cuda.bufActBodiesA;
        CUdeviceptr actCIn  = (d & 1) ? g_cuda.bufActCellB   : g_cuda.bufActCellA;
        CUdeviceptr actBOut = (d & 1) ? g_cuda.bufActBodiesA : g_cuda.bufActBodiesB;
        CUdeviceptr actCOut = (d & 1) ? g_cuda.bufActCellA   : g_cuda.bufActCellB;
        int lvlArg = d;

        void* pCount[9] = {
            &g_cuda.bufBodyPos4, &g_cuda.bufTreeCells, &actBIn, &actCIn,
            &g_cuda.bufBodyOct, &g_cuda.bufCellOctCount, &g_cuda.bufCellOctLeaf,
            &g_cuda.bufTreeState, &lvlArg
        };
        if (g_cuda.cuLaunchKernel(g_cuda.kTreeLevelCount, bodyGrid, 1u, 1u, 64u, 1u, 1u, 0u,
                                  g_cuda.stream, pCount, NULL) != CUDA_SUCCESS) return -1;

        unsigned maxCellsAtLevel;
        if (d == 0)      maxCellsAtLevel = 1u;
        else if (d == 1) maxCellsAtLevel = 8u;
        else if (d == 2) maxCellsAtLevel = 64u;
        else if (d == 3) maxCellsAtLevel = 512u;
        else             maxCellsAtLevel = (unsigned)(nBodies / 2 + 64);
        unsigned cellGrid = (maxCellsAtLevel + 63u) / 64u;

        void* pCreate[8] = {
            &g_cuda.bufTreeCells, &g_cuda.bufCellOctCount, &g_cuda.bufCellOctLeaf,
            &g_cuda.bufCellOctChild, &g_cuda.bufTreeState, &lvlArg, &capCellsArg, &realEpsilon
        };
        if (g_cuda.cuLaunchKernel(g_cuda.kTreeLevelCreateCells, cellGrid, 1u, 1u, 64u, 1u, 1u, 0u,
                                  g_cuda.stream, pCreate, NULL) != CUDA_SUCCESS) return -1;

        void* pComp[8] = {
            &actBIn, &actCIn, &g_cuda.bufBodyOct, &g_cuda.bufCellOctChild,
            &actBOut, &actCOut, &g_cuda.bufTreeState, &lvlArg
        };
        if (g_cuda.cuLaunchKernel(g_cuda.kTreeLevelCompact, bodyGrid, 1u, 1u, 64u, 1u, 1u, 0u,
                                  g_cuda.stream, pComp, NULL) != CUDA_SUCCESS) return -1;
    }
    return 0;
}

static int cudaPhase2GravStep(
    int    nBodies,
    int    eps2Size,
    double eps2Min,
    int    useQuad,
    int    criterion,
    double theta,
    double realEpsilon,
    double lmcX, double lmcY, double lmcZ,
    int    doLeapfrogVel,
    double dt,
    double acc_i1_x, double acc_i1_y, double acc_i1_z,
    int*   outIncest,
    int*   outCrlibmFallback,
    int*   outStructErr)
{
    GpuTreeStateHost stLocal;
    GpuTreeStateHost* stPtr = g_cuda.pinnedTreeStateHost
        ? (GpuTreeStateHost*)g_cuda.pinnedTreeStateHost
        : &stLocal;

    for (int attempt = 0; attempt < 2; ++attempt) {
        /* Phase A: BBoxInit + adaptive top-down + 1-WG TailFinish (batched with 0 WDDM flushes) */
        void* pBBox[7] = {
            &g_cuda.bufBodyPos4, &g_cuda.bufTreeCells, &g_cuda.bufCellOctCount,
            &g_cuda.bufActBodiesA, &g_cuda.bufActCellA, &g_cuda.bufTreeState, &nBodies
        };
        if (g_cuda.cuLaunchKernel(g_cuda.kTreeBBoxInit, 1u, 1u, 1u, 256u, 1u, 1u, 0u,
                                  g_cuda.stream, pBBox, NULL) != CUDA_SUCCESS) return -1;

        int dSplit = (g_cuda.p2PrevMaxDepth > 0) ? g_cuda.p2PrevMaxDepth : 14;
        if (dSplit < 6) dSplit = 6;
        if (dSplit > 16) dSplit = 16;
        if (cudaEnqueueTreeLevelRange(nBodies, 0, dSplit, realEpsilon) != 0) return -1;

        int startArg = dSplit;
        int capArg   = (int)g_cuda.capTreeCells;
        void* pTail[14] = {
            &g_cuda.bufBodyPos4, &g_cuda.bufTreeCells,
            &g_cuda.bufActBodiesA, &g_cuda.bufActCellA,
            &g_cuda.bufActBodiesB, &g_cuda.bufActCellB,
            &g_cuda.bufBodyOct, &g_cuda.bufCellOctCount,
            &g_cuda.bufCellOctLeaf, &g_cuda.bufCellOctChild,
            &g_cuda.bufTreeState, &startArg, &capArg, &realEpsilon
        };
        if (g_cuda.cuLaunchKernel(g_cuda.kTreeTailFinish, 1u, 1u, 1u, 256u, 1u, 1u, 0u,
                                  g_cuda.stream, pTail, NULL) != CUDA_SUCCESS) return -1;

        /* Single 808-byte pinned DMA readback + synchronize */
        if (g_cuda.cuMemcpyDtoHAsync_v2(stPtr, g_cuda.bufTreeState, sizeof(GpuTreeStateHost), g_cuda.stream) != CUDA_SUCCESS ||
            g_cuda.cuStreamSynchronize(g_cuda.stream) != CUDA_SUCCESS) {
            return -1;
        }

        if (stPtr->status[3] != 0 && attempt == 0) {
            if (cudaEnsureP2TreeCellBuffers(g_cuda.capTreeCells * 2u) != 0) return -1;
            continue;
        }
        break;
    }

    if (outIncest)         *outIncest         = stPtr->status[0];
    if (outCrlibmFallback) *outCrlibmFallback = stPtr->status[1];
    if (outStructErr)      *outStructErr      = stPtr->status[2];

    if (stPtr->status[2] != 0 || stPtr->status[3] != 0) {
        return 3;
    }
    if (stPtr->status[1] != 0) {
        return -1; /* crlibm fallback or tree depth cap: sync cleanly to CPU nbGravMap */
    }

    const int maxDepth    = stPtr->maxDepth;
    const int nTotalCells = stPtr->nTotalCells;
    const int nNodes      = nTotalCells + stPtr->nActiveRoot;
    const int nQuads      = useQuad ? nTotalCells : 0;
    const size_t nodesBytes = (size_t)nNodes * 64u;
    const size_t quadsBytes = (useQuad && nQuads > 0) ? ((size_t)nQuads * 48u) : NB_OCL_MIN_BUF_BYTES;

    g_cuda.p2PrevMaxDepth = maxDepth;

    if (cudaEnsureBuffer(&g_cuda.bufNodes, &g_cuda.capNodesBytes, nodesBytes, 1) != 0 ||
        cudaEnsureBuffer(&g_cuda.bufQuads, &g_cuda.capQuadsBytes, quadsBytes, 1) != 0) {
        return -1;
    }

    int dTail = maxDepth + 1;
    while (dTail > 3 && stPtr->levelCount[dTail - 1] <= 64) {
        --dTail;
    }

    int critArg = criterion;
    int quadArg = useQuad ? 1 : 0;

    /* Phase B1: Bottom-up CofM + Quad */
    if (maxDepth <= 2) {
        int dHi = maxDepth, dLo = 0;
        void* p[8] = { &g_cuda.bufBodyPos4, &g_cuda.bufTreeCells, &g_cuda.bufTreeState, &dHi, &dLo, &critArg, &theta, &quadArg };
        if (g_cuda.cuLaunchKernel(g_cuda.kTreeBottomUpCofMQuadRange, 1u, 1u, 1u, 256u, 1u, 1u, 0u, g_cuda.stream, p, NULL) != CUDA_SUCCESS) return -1;
    } else {
        if (dTail <= maxDepth) {
            int dHi = maxDepth, dLo = dTail;
            void* p[8] = { &g_cuda.bufBodyPos4, &g_cuda.bufTreeCells, &g_cuda.bufTreeState, &dHi, &dLo, &critArg, &theta, &quadArg };
            if (g_cuda.cuLaunchKernel(g_cuda.kTreeBottomUpCofMQuadRange, 1u, 1u, 1u, 256u, 1u, 1u, 0u, g_cuda.stream, p, NULL) != CUDA_SUCCESS) return -1;
        }
        for (int d = dTail - 1; d >= 3; --d) {
            int cnt = stPtr->levelCount[d];
            if (cnt <= 0) continue;
            int lvl = d;
            unsigned grid = ((unsigned)cnt + 63u) / 64u;
            void* p[7] = { &g_cuda.bufBodyPos4, &g_cuda.bufTreeCells, &g_cuda.bufTreeState, &lvl, &critArg, &theta, &quadArg };
            if (g_cuda.cuLaunchKernel(g_cuda.kTreeBottomUpCofMQuad, grid, 1u, 1u, 64u, 1u, 1u, 0u, g_cuda.stream, p, NULL) != CUDA_SUCCESS) return -1;
        }
        {
            int dHi = 2, dLo = 0;
            void* p[8] = { &g_cuda.bufBodyPos4, &g_cuda.bufTreeCells, &g_cuda.bufTreeState, &dHi, &dLo, &critArg, &theta, &quadArg };
            if (g_cuda.cuLaunchKernel(g_cuda.kTreeBottomUpCofMQuadRange, 1u, 1u, 1u, 256u, 1u, 1u, 0u, g_cuda.stream, p, NULL) != CUDA_SUCCESS) return -1;
        }
    }

    /* Phase B2: Top-down DFS Flatten */
    if (maxDepth <= 2) {
        int dLo = 0, dHi = maxDepth;
        void* p[10] = { &g_cuda.bufBodyPos4, &g_cuda.bufBodyType, &g_cuda.bufTreeCells, &g_cuda.bufNodes, &g_cuda.bufQuads, &g_cuda.bufDfsOrder, &g_cuda.bufTreeState, &dLo, &dHi, &quadArg };
        if (g_cuda.cuLaunchKernel(g_cuda.kTreeTopDownFlattenRange, 1u, 1u, 1u, 256u, 1u, 1u, 0u, g_cuda.stream, p, NULL) != CUDA_SUCCESS) return -1;
    } else {
        {
            int dLo = 0, dHi = 2;
            void* p[10] = { &g_cuda.bufBodyPos4, &g_cuda.bufBodyType, &g_cuda.bufTreeCells, &g_cuda.bufNodes, &g_cuda.bufQuads, &g_cuda.bufDfsOrder, &g_cuda.bufTreeState, &dLo, &dHi, &quadArg };
            if (g_cuda.cuLaunchKernel(g_cuda.kTreeTopDownFlattenRange, 1u, 1u, 1u, 256u, 1u, 1u, 0u, g_cuda.stream, p, NULL) != CUDA_SUCCESS) return -1;
        }
        for (int d = 3; d < dTail; ++d) {
            int cnt = stPtr->levelCount[d];
            if (cnt <= 0) continue;
            int lvl = d;
            unsigned grid = ((unsigned)cnt + 63u) / 64u;
            void* p[9] = { &g_cuda.bufBodyPos4, &g_cuda.bufBodyType, &g_cuda.bufTreeCells, &g_cuda.bufNodes, &g_cuda.bufQuads, &g_cuda.bufDfsOrder, &g_cuda.bufTreeState, &lvl, &quadArg };
            if (g_cuda.cuLaunchKernel(g_cuda.kTreeTopDownFlatten, grid, 1u, 1u, 64u, 1u, 1u, 0u, g_cuda.stream, p, NULL) != CUDA_SUCCESS) return -1;
        }
        if (dTail <= maxDepth) {
            int dLo = dTail, dHi = maxDepth;
            void* p[10] = { &g_cuda.bufBodyPos4, &g_cuda.bufBodyType, &g_cuda.bufTreeCells, &g_cuda.bufNodes, &g_cuda.bufQuads, &g_cuda.bufDfsOrder, &g_cuda.bufTreeState, &dLo, &dHi, &quadArg };
            if (g_cuda.cuLaunchKernel(g_cuda.kTreeTopDownFlattenRange, 1u, 1u, 1u, 256u, 1u, 1u, 0u, g_cuda.stream, p, NULL) != CUDA_SUCCESS) return -1;
        }
    }

    /* Phase B3: nbGravity_flat */
    {
        int kNodes = nNodes, kQuads = nQuads, kBodies = nBodies, kEps2Sz = eps2Size;
        double kEps2Min = eps2Min;
        void* p[13] = {
            &g_cuda.bufNodes, &kNodes, &g_cuda.bufQuads, &kQuads,
            &g_cuda.bufDfsOrder, &g_cuda.bufBodyPos4, &g_cuda.bufBodyType,
            &kBodies, &g_cuda.bufEps2, &kEps2Sz, &kEps2Min, &quadArg, &g_cuda.bufOutAcc4
        };
        unsigned blk = g_cuda.blockSize ? g_cuda.blockSize : NB_CUDA_EMBEDDED_WG_SIZE;
        unsigned grid = ((unsigned)nBodies + blk - 1u) / blk;
        if (g_cuda.cuLaunchKernel(g_cuda.func, grid, 1u, 1u, blk, 1u, 1u, 0u, g_cuda.stream, p, NULL) != CUDA_SUCCESS) return -1;
    }

    /* Phase B4: Fused nbExtAndLmcAdd + LeapfrogVel */
    {
        int kBodies = nBodies;
        int doLfArg = doLeapfrogVel ? 1 : 0;
        void* p[14] = {
            &g_cuda.bufBodyPos4, &g_cuda.bufBodyVel4, &g_cuda.bufOutAcc4,
            &g_cuda.bufPotParams, &g_cuda.bufTreeState, &kBodies,
            &lmcX, &lmcY, &lmcZ, &doLfArg, &dt, &acc_i1_x, &acc_i1_y, &acc_i1_z
        };
        unsigned grid = ((unsigned)nBodies + 63u) / 64u;
        if (g_cuda.cuLaunchKernel(g_cuda.kExtAndLmcAdd, grid, 1u, 1u, 64u, 1u, 1u, 0u, g_cuda.stream, p, NULL) != CUDA_SUCCESS) return -1;
    }

#if defined(_WIN32)
    /* Single WDDM command-buffer flush at the end of Phase B so GPU executes immediately. */
    if (g_cuda.cuStreamQuery) {
        (void)g_cuda.cuStreamQuery(g_cuda.stream);
    }
#endif
    return 0;
}

int nbOclPhase2Init(const char* phase2KernelSrc)
{
    (void)phase2KernelSrc;
    if (!g_ocl.ready) {
        return -1;
    }
    if (g_cuda.ready) {
        return cudaPhase2Init();
    }
    if (!g_ocl.program) {
        return -1;
    }
    if (g_ocl.p2Ready) {
        return 0;
    }

    cl_int err = CL_SUCCESS;
    g_ocl.kLeapfrogPosVel       = g_ocl.api.clCreateKernel(g_ocl.program, "nbLeapfrogPosVel", &err);
    if (!g_ocl.kLeapfrogPosVel || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kLeapfrogVel          = g_ocl.api.clCreateKernel(g_ocl.program, "nbLeapfrogVel", &err);
    if (!g_ocl.kLeapfrogVel || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kExtAndLmcAdd         = g_ocl.api.clCreateKernel(g_ocl.program, "nbExtAndLmcAdd", &err);
    if (!g_ocl.kExtAndLmcAdd || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kTreeBBoxInit         = g_ocl.api.clCreateKernel(g_ocl.program, "nbTreeBBoxInit", &err);
    if (!g_ocl.kTreeBBoxInit || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kTreeLevelCount       = g_ocl.api.clCreateKernel(g_ocl.program, "nbTreeLevelCount", &err);
    if (!g_ocl.kTreeLevelCount || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kTreeLevelCreateCells = g_ocl.api.clCreateKernel(g_ocl.program, "nbTreeLevelCreateCells", &err);
    if (!g_ocl.kTreeLevelCreateCells || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kTreeLevelCompact     = g_ocl.api.clCreateKernel(g_ocl.program, "nbTreeLevelCompact", &err);
    if (!g_ocl.kTreeLevelCompact || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kTreeTailFinish       = g_ocl.api.clCreateKernel(g_ocl.program, "nbTreeTailFinish", &err);
    if (!g_ocl.kTreeTailFinish || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kTreeBottomUpCofMQuad = g_ocl.api.clCreateKernel(g_ocl.program, "nbTreeBottomUpCofMQuad", &err);
    if (!g_ocl.kTreeBottomUpCofMQuad || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kTreeBottomUpCofMQuadRange = g_ocl.api.clCreateKernel(g_ocl.program, "nbTreeBottomUpCofMQuadRange", &err);
    if (!g_ocl.kTreeBottomUpCofMQuadRange || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kTreeTopDownFlatten   = g_ocl.api.clCreateKernel(g_ocl.program, "nbTreeTopDownFlatten", &err);
    if (!g_ocl.kTreeTopDownFlatten || err != CL_SUCCESS) goto p2_fail;
    g_ocl.kTreeTopDownFlattenRange = g_ocl.api.clCreateKernel(g_ocl.program, "nbTreeTopDownFlattenRange", &err);
    if (!g_ocl.kTreeTopDownFlattenRange || err != CL_SUCCESS) goto p2_fail;

    g_ocl.bufPotParams = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_ONLY, sizeof(NbGpuPotParams), NULL, &err);
    if (!g_ocl.bufPotParams || err != CL_SUCCESS) goto p2_fail;
    g_ocl.bufTreeState = g_ocl.api.clCreateBuffer(g_ocl.context, CL_MEM_READ_WRITE, sizeof(GpuTreeStateHost), NULL, &err);
    if (!g_ocl.bufTreeState || err != CL_SUCCESS) goto p2_fail;

    g_ocl.p2Ready = 1;
    return 0;

p2_fail:
    fprintf(stderr, "[nbody_ocl] Phase 2 kernel/buffer init failed (%s, %d).\n", oclErrStr(err), (int)err);
    return -1;
}

int nbOclPhase2IsReady(void)
{
    if (!g_ocl.ready) return 0;
    return g_cuda.ready ? g_cuda.p2Ready : g_ocl.p2Ready;
}

int nbOclPhase2UploadState(
    const double*         bodyPos4,
    const double*         bodyVel4,
    const double*         outAcc4,
    const int*            bodyEps2Idx,
    int                   nBodies,
    const double*         eps2Matrix,
    int                   eps2Size,
    const NbGpuPotParams* potParams,
    double                initialRsize)
{
    if (!nbOclPhase2IsReady() || nBodies <= 0 || !bodyPos4 || !bodyVel4 || !bodyEps2Idx || !eps2Matrix || !potParams) {
        return -1;
    }
    if (g_cuda.ready) {
        return cudaPhase2UploadState(bodyPos4, bodyVel4, outAcc4, bodyEps2Idx, nBodies,
                                     eps2Matrix, eps2Size, potParams, initialRsize);
    }

    const size_t pos4Bytes = (size_t)nBodies * 4u * sizeof(double);
    const size_t typeBytes = (size_t)nBodies * sizeof(int);
    const size_t dfsBytes  = (size_t)nBodies * sizeof(int);
    const size_t eps2Bytes = (size_t)eps2Size * (size_t)eps2Size * sizeof(double);
    const size_t initCells = (size_t)nBodies * 2u + 4096u;
    const size_t initNodes = ((size_t)nBodies + initCells) * 64u;
    const size_t initQuads = initCells * 48u;

    if (ensureBufferCapacity(&g_ocl.bufBodyPos4, &g_ocl.capBodyPos4Bytes, pos4Bytes, CL_MEM_READ_WRITE, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufBodyVel4, &g_ocl.capBodyVel4Bytes, pos4Bytes, CL_MEM_READ_WRITE, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufOutAcc4,  &g_ocl.capOutAcc4Bytes,  pos4Bytes, CL_MEM_READ_WRITE, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufBodyType, &g_ocl.capBodyTypeBytes, typeBytes, CL_MEM_READ_ONLY,  0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufDfsOrder, &g_ocl.capDfsOrderBytes, dfsBytes,  CL_MEM_READ_WRITE, 0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufEps2,     &g_ocl.capEps2Bytes,     eps2Bytes, CL_MEM_READ_ONLY,  0) != 0 ||
        ensureBufferCapacity(&g_ocl.bufNodes,    &g_ocl.capNodesBytes,    initNodes, CL_MEM_READ_WRITE, 1) != 0 ||
        ensureBufferCapacity(&g_ocl.bufQuads,    &g_ocl.capQuadsBytes,    initQuads, CL_MEM_READ_WRITE, 1) != 0 ||
        ensureP2TreeCellBuffers(initCells) != 0 ||
        ensureP2BodyScratchBuffers((size_t)nBodies) != 0) {
        return -1;
    }

    GpuTreeStateHost st;
    memset(&st, 0, sizeof(st));
    st.rsize = initialRsize;

    cl_int err;
    int queuedAsync = 0;
    err = g_ocl.api.clEnqueueWriteBuffer(g_ocl.queue, g_ocl.bufBodyPos4, CL_FALSE, 0, pos4Bytes, bodyPos4, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto upload_fail;
    queuedAsync = 1;
    err = g_ocl.api.clEnqueueWriteBuffer(g_ocl.queue, g_ocl.bufBodyVel4, CL_FALSE, 0, pos4Bytes, bodyVel4, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto upload_fail;
    if (outAcc4) {
        err = g_ocl.api.clEnqueueWriteBuffer(g_ocl.queue, g_ocl.bufOutAcc4, CL_FALSE, 0, pos4Bytes, outAcc4, 0, NULL, NULL);
        if (err != CL_SUCCESS) goto upload_fail;
    }
    err = g_ocl.api.clEnqueueWriteBuffer(g_ocl.queue, g_ocl.bufBodyType, CL_FALSE, 0, typeBytes, bodyEps2Idx, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto upload_fail;
    err = g_ocl.api.clEnqueueWriteBuffer(g_ocl.queue, g_ocl.bufEps2,     CL_FALSE, 0, eps2Bytes, eps2Matrix, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto upload_fail;
    err = g_ocl.api.clEnqueueWriteBuffer(g_ocl.queue, g_ocl.bufPotParams, CL_FALSE, 0, sizeof(NbGpuPotParams), potParams, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto upload_fail;
    err = g_ocl.api.clEnqueueWriteBuffer(g_ocl.queue, g_ocl.bufTreeState, CL_TRUE,  0, sizeof(GpuTreeStateHost), &st, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto upload_fail;

    g_ocl.bodyTypeUploadedBytes = typeBytes;
    g_ocl.eps2UploadedBytes     = eps2Bytes;
    g_ocl.p2PrevMaxDepth        = 0;
    return 0;

upload_fail:
    if (queuedAsync && g_ocl.queue && g_ocl.api.clFinish) {
        (void)g_ocl.api.clFinish(g_ocl.queue);
    }
    return -1;
}

int nbOclPhase2DownloadState(
    int     nBodies,
    double* bodyPos4,
    double* bodyVel4,
    double* outAcc4,
    double* outRsize,
    int*    outIncest,
    int*    outCrlibmFallback,
    int*    outStructErr)
{
    if (!nbOclPhase2IsReady() || nBodies <= 0) {
        return -1;
    }
    const int dlFault = nbOclStageCPending() ? NB_OCL_FAULT_NONE : getOclTestFaultMode();
    if (dlFault == NB_OCL_FAULT_P2_SYNC_FAIL) {
        fprintf(stderr, "[nbody_ocl] Test fault injection (p2_sync_fail): simulating Phase 2 host download failure.\n");
        return -1;
    }
    if (g_cuda.ready) {
        int crc = cudaPhase2DownloadState(nBodies, bodyPos4, bodyVel4, outAcc4,
                                          outRsize, outIncest, outCrlibmFallback, outStructErr);
        if (crc != 0) {
            return crc;
        }
        if (dlFault == NB_OCL_FAULT_P2_LATE_STATUS1 && outCrlibmFallback) {
            fprintf(stderr, "[nbody_ocl] Test fault injection (p2_late_status1): injecting late status[1]=1.\n");
            *outCrlibmFallback |= 1;
        } else if (dlFault == NB_OCL_FAULT_P2_LATE_STATUS2 && outStructErr) {
            fprintf(stderr, "[nbody_ocl] Test fault injection (p2_late_status2): injecting late status[2]=1.\n");
            *outStructErr |= 1;
        }
        return 0;
    }
    const size_t pos4Bytes = (size_t)nBodies * 4u * sizeof(double);
    GpuTreeStateHost st;
    memset(&st, 0, sizeof(st));

    cl_int err;
    int queuedAsync = 0;
    if (bodyPos4) {
        err = g_ocl.api.clEnqueueReadBuffer(g_ocl.queue, g_ocl.bufBodyPos4, CL_FALSE, 0, pos4Bytes, bodyPos4, 0, NULL, NULL);
        if (err != CL_SUCCESS) goto download_fail;
        queuedAsync = 1;
    }
    if (bodyVel4) {
        err = g_ocl.api.clEnqueueReadBuffer(g_ocl.queue, g_ocl.bufBodyVel4, CL_FALSE, 0, pos4Bytes, bodyVel4, 0, NULL, NULL);
        if (err != CL_SUCCESS) goto download_fail;
        queuedAsync = 1;
    }
    if (outAcc4) {
        err = g_ocl.api.clEnqueueReadBuffer(g_ocl.queue, g_ocl.bufOutAcc4, CL_FALSE, 0, pos4Bytes, outAcc4, 0, NULL, NULL);
        if (err != CL_SUCCESS) goto download_fail;
        queuedAsync = 1;
    }
    err = g_ocl.api.clEnqueueReadBuffer(g_ocl.queue, g_ocl.bufTreeState, CL_TRUE, 0, sizeof(GpuTreeStateHost), &st, 0, NULL, NULL);
    if (err != CL_SUCCESS) goto download_fail;

    if (outRsize)          *outRsize          = st.rsize;
    if (outIncest)         *outIncest         = st.status[0];
    if (outCrlibmFallback) *outCrlibmFallback = st.status[1];
    if (outStructErr)      *outStructErr      = st.status[2];

    if (dlFault == NB_OCL_FAULT_P2_LATE_STATUS1 && outCrlibmFallback) {
        fprintf(stderr, "[nbody_ocl] Test fault injection (p2_late_status1): injecting late status[1]=1.\n");
        *outCrlibmFallback |= 1;
    } else if (dlFault == NB_OCL_FAULT_P2_LATE_STATUS2 && outStructErr) {
        fprintf(stderr, "[nbody_ocl] Test fault injection (p2_late_status2): injecting late status[2]=1.\n");
        *outStructErr |= 1;
    }
    return 0;

download_fail:
    if (queuedAsync && g_ocl.queue && g_ocl.api.clFinish) {
        (void)g_ocl.api.clFinish(g_ocl.queue);
    }
    return -1;
}

int nbOclPhase2LeapfrogPosVel(
    int    nBodies,
    double dt,
    double acc_i_x, double acc_i_y, double acc_i_z)
{
    if (!nbOclPhase2IsReady() || nBodies <= 0) return -1;
    if (g_cuda.ready) {
        return cudaPhase2LeapfrogPosVel(nBodies, dt, acc_i_x, acc_i_y, acc_i_z);
    }
    cl_kernel k = g_ocl.kLeapfrogPosVel;
    cl_int nArg = (cl_int)nBodies;
    cl_int err = CL_SUCCESS;
    err |= g_ocl.api.clSetKernelArg(k, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
    err |= g_ocl.api.clSetKernelArg(k, 1, sizeof(cl_mem), &g_ocl.bufBodyVel4);
    err |= g_ocl.api.clSetKernelArg(k, 2, sizeof(cl_mem), &g_ocl.bufOutAcc4);
    err |= g_ocl.api.clSetKernelArg(k, 3, sizeof(cl_int), &nArg);
    err |= g_ocl.api.clSetKernelArg(k, 4, sizeof(double), &dt);
    err |= g_ocl.api.clSetKernelArg(k, 5, sizeof(double), &acc_i_x);
    err |= g_ocl.api.clSetKernelArg(k, 6, sizeof(double), &acc_i_y);
    err |= g_ocl.api.clSetKernelArg(k, 7, sizeof(double), &acc_i_z);
    if (err != CL_SUCCESS) return -1;

    size_t localSz  = 64u;
    size_t globalSz = roundUpWg((size_t)nBodies, localSz);
    err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, k, 1u, NULL, &globalSz, &localSz, 0, NULL, NULL);
    return (err == CL_SUCCESS) ? 0 : -1;
}

int nbOclPhase2LeapfrogVel(
    int    nBodies,
    double dt,
    double acc_i1_x, double acc_i1_y, double acc_i1_z)
{
    if (!nbOclPhase2IsReady() || nBodies <= 0) return -1;
    if (g_cuda.ready) {
        return cudaPhase2LeapfrogVel(nBodies, dt, acc_i1_x, acc_i1_y, acc_i1_z);
    }
    cl_kernel k = g_ocl.kLeapfrogVel;
    cl_int nArg = (cl_int)nBodies;
    cl_int err = CL_SUCCESS;
    err |= g_ocl.api.clSetKernelArg(k, 0, sizeof(cl_mem), &g_ocl.bufBodyVel4);
    err |= g_ocl.api.clSetKernelArg(k, 1, sizeof(cl_mem), &g_ocl.bufOutAcc4);
    err |= g_ocl.api.clSetKernelArg(k, 2, sizeof(cl_int), &nArg);
    err |= g_ocl.api.clSetKernelArg(k, 3, sizeof(double), &dt);
    err |= g_ocl.api.clSetKernelArg(k, 4, sizeof(double), &acc_i1_x);
    err |= g_ocl.api.clSetKernelArg(k, 5, sizeof(double), &acc_i1_y);
    err |= g_ocl.api.clSetKernelArg(k, 6, sizeof(double), &acc_i1_z);
    if (err != CL_SUCCESS) return -1;

    size_t localSz  = 64u;
    size_t globalSz = roundUpWg((size_t)nBodies, localSz);
    err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, k, 1u, NULL, &globalSz, &localSz, 0, NULL, NULL);
    return (err == CL_SUCCESS) ? 0 : -1;
}

static int enqueueTreeLevelRange(int nBodies, int dStart, int dEnd, double realEpsilon)
{
    const cl_int capCellsArg = (cl_int)g_ocl.capTreeCells;
    const size_t wg = 64u;
    const size_t bodyGlobal = roundUpWg((size_t)nBodies, wg);

    for (int d = dStart; d < dEnd && d < NB_GPU_MAX_LEVELS - 1; ++d) {
        cl_mem actBIn  = (d & 1) ? g_ocl.bufActBodiesB : g_ocl.bufActBodiesA;
        cl_mem actCIn  = (d & 1) ? g_ocl.bufActCellB   : g_ocl.bufActCellA;
        cl_mem actBOut = (d & 1) ? g_ocl.bufActBodiesA : g_ocl.bufActBodiesB;
        cl_mem actCOut = (d & 1) ? g_ocl.bufActCellA   : g_ocl.bufActCellB;
        cl_int lvlArg  = (cl_int)d;
        cl_int err     = CL_SUCCESS;

        /* 1. Count bodies into (cell, oct) */
        cl_kernel kc = g_ocl.kTreeLevelCount;
        err |= g_ocl.api.clSetKernelArg(kc, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
        err |= g_ocl.api.clSetKernelArg(kc, 1, sizeof(cl_mem), &g_ocl.bufTreeCells);
        err |= g_ocl.api.clSetKernelArg(kc, 2, sizeof(cl_mem), &actBIn);
        err |= g_ocl.api.clSetKernelArg(kc, 3, sizeof(cl_mem), &actCIn);
        err |= g_ocl.api.clSetKernelArg(kc, 4, sizeof(cl_mem), &g_ocl.bufBodyOct);
        err |= g_ocl.api.clSetKernelArg(kc, 5, sizeof(cl_mem), &g_ocl.bufCellOctCount);
        err |= g_ocl.api.clSetKernelArg(kc, 6, sizeof(cl_mem), &g_ocl.bufCellOctLeaf);
        err |= g_ocl.api.clSetKernelArg(kc, 7, sizeof(cl_mem), &g_ocl.bufTreeState);
        err |= g_ocl.api.clSetKernelArg(kc, 8, sizeof(cl_int), &lvlArg);
        if (err != CL_SUCCESS) return -1;
        err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kc, 1u, NULL, &bodyGlobal, &wg, 0, NULL, NULL);
        if (err != CL_SUCCESS) return -1;

        /* 2. Create child cells for octants with count >= 2 */
        cl_kernel kr = g_ocl.kTreeLevelCreateCells;
        err  = CL_SUCCESS;
        err |= g_ocl.api.clSetKernelArg(kr, 0, sizeof(cl_mem), &g_ocl.bufTreeCells);
        err |= g_ocl.api.clSetKernelArg(kr, 1, sizeof(cl_mem), &g_ocl.bufCellOctCount);
        err |= g_ocl.api.clSetKernelArg(kr, 2, sizeof(cl_mem), &g_ocl.bufCellOctLeaf);
        err |= g_ocl.api.clSetKernelArg(kr, 3, sizeof(cl_mem), &g_ocl.bufCellOctChild);
        err |= g_ocl.api.clSetKernelArg(kr, 4, sizeof(cl_mem), &g_ocl.bufTreeState);
        err |= g_ocl.api.clSetKernelArg(kr, 5, sizeof(cl_int), &lvlArg);
        err |= g_ocl.api.clSetKernelArg(kr, 6, sizeof(cl_int), &capCellsArg);
        err |= g_ocl.api.clSetKernelArg(kr, 7, sizeof(double), &realEpsilon);
        if (err != CL_SUCCESS) return -1;

        size_t maxCellsAtLevel;
        if (d == 0)      maxCellsAtLevel = 1u;
        else if (d == 1) maxCellsAtLevel = 8u;
        else if (d == 2) maxCellsAtLevel = 64u;
        else if (d == 3) maxCellsAtLevel = 512u;
        else             maxCellsAtLevel = (size_t)(nBodies / 2 + 64);
        size_t cellGlobal = roundUpWg(maxCellsAtLevel, wg);
        err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kr, 1u, NULL, &cellGlobal, &wg, 0, NULL, NULL);
        if (err != CL_SUCCESS) return -1;

        /* 3. Compact active bodies into next level */
        cl_kernel kp = g_ocl.kTreeLevelCompact;
        err  = CL_SUCCESS;
        err |= g_ocl.api.clSetKernelArg(kp, 0, sizeof(cl_mem), &actBIn);
        err |= g_ocl.api.clSetKernelArg(kp, 1, sizeof(cl_mem), &actCIn);
        err |= g_ocl.api.clSetKernelArg(kp, 2, sizeof(cl_mem), &g_ocl.bufBodyOct);
        err |= g_ocl.api.clSetKernelArg(kp, 3, sizeof(cl_mem), &g_ocl.bufCellOctChild);
        err |= g_ocl.api.clSetKernelArg(kp, 4, sizeof(cl_mem), &actBOut);
        err |= g_ocl.api.clSetKernelArg(kp, 5, sizeof(cl_mem), &actCOut);
        err |= g_ocl.api.clSetKernelArg(kp, 6, sizeof(cl_mem), &g_ocl.bufTreeState);
        err |= g_ocl.api.clSetKernelArg(kp, 7, sizeof(cl_int), &lvlArg);
        if (err != CL_SUCCESS) return -1;
        err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kp, 1u, NULL, &bodyGlobal, &wg, 0, NULL, NULL);
        if (err != CL_SUCCESS) return -1;
    }
    return 0;
}

int nbOclPhase2GravStep(
    int    nBodies,
    int    eps2Size,
    double eps2Min,
    int    useQuad,
    int    criterion,
    double theta,
    double realEpsilon,
    double lmcX, double lmcY, double lmcZ,
    int    doLeapfrogVel,
    double dt,
    double acc_i1_x, double acc_i1_y, double acc_i1_z,
    int*   outIncest,
    int*   outCrlibmFallback,
    int*   outStructErr)
{
    if (!nbOclPhase2IsReady() || nBodies <= 0) return -1;
    if (g_cuda.ready) {
        return cudaPhase2GravStep(nBodies, eps2Size, eps2Min, useQuad, criterion, theta,
                                  realEpsilon, lmcX, lmcY, lmcZ, doLeapfrogVel, dt,
                                  acc_i1_x, acc_i1_y, acc_i1_z,
                                  outIncest, outCrlibmFallback, outStructErr);
    }

    const size_t wg = 64u;
    const size_t wg256 = 256u;
    GpuTreeStateHost st;

    for (int attempt = 0; attempt < 2; ++attempt) {
        /* 1. Bounding box & root init (1 workgroup, 256 threads) */
        cl_kernel kb = g_ocl.kTreeBBoxInit;
        cl_int nArg = (cl_int)nBodies;
        cl_int err = CL_SUCCESS;
        err |= g_ocl.api.clSetKernelArg(kb, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
        err |= g_ocl.api.clSetKernelArg(kb, 1, sizeof(cl_mem), &g_ocl.bufTreeCells);
        err |= g_ocl.api.clSetKernelArg(kb, 2, sizeof(cl_mem), &g_ocl.bufCellOctCount);
        err |= g_ocl.api.clSetKernelArg(kb, 3, sizeof(cl_mem), &g_ocl.bufActBodiesA);
        err |= g_ocl.api.clSetKernelArg(kb, 4, sizeof(cl_mem), &g_ocl.bufActCellA);
        err |= g_ocl.api.clSetKernelArg(kb, 5, sizeof(cl_mem), &g_ocl.bufTreeState);
        err |= g_ocl.api.clSetKernelArg(kb, 6, sizeof(cl_int), &nArg);
        if (err != CL_SUCCESS) return -1;
        err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kb, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
        if (err != CL_SUCCESS) return -1;

        /* 2. Full-grid top-down partitioning up to adaptive dSplit (prevMaxDepth, clamped [6..16]), then 1-WG deep-tail finisher */
        int dSplit = (g_ocl.p2PrevMaxDepth > 0) ? g_ocl.p2PrevMaxDepth : 14;
        if (dSplit < 6) dSplit = 6;
        if (dSplit > 16) dSplit = 16;
        if (enqueueTreeLevelRange(nBodies, 0, dSplit, realEpsilon) != 0) return -1;

        {
            cl_kernel kt = g_ocl.kTreeTailFinish;
            cl_int startArg = (cl_int)dSplit;
            cl_int capArg   = (cl_int)g_ocl.capTreeCells;
            err  = CL_SUCCESS;
            err |= g_ocl.api.clSetKernelArg(kt,  0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
            err |= g_ocl.api.clSetKernelArg(kt,  1, sizeof(cl_mem), &g_ocl.bufTreeCells);
            err |= g_ocl.api.clSetKernelArg(kt,  2, sizeof(cl_mem), &g_ocl.bufActBodiesA);
            err |= g_ocl.api.clSetKernelArg(kt,  3, sizeof(cl_mem), &g_ocl.bufActCellA);
            err |= g_ocl.api.clSetKernelArg(kt,  4, sizeof(cl_mem), &g_ocl.bufActBodiesB);
            err |= g_ocl.api.clSetKernelArg(kt,  5, sizeof(cl_mem), &g_ocl.bufActCellB);
            err |= g_ocl.api.clSetKernelArg(kt,  6, sizeof(cl_mem), &g_ocl.bufBodyOct);
            err |= g_ocl.api.clSetKernelArg(kt,  7, sizeof(cl_mem), &g_ocl.bufCellOctCount);
            err |= g_ocl.api.clSetKernelArg(kt,  8, sizeof(cl_mem), &g_ocl.bufCellOctLeaf);
            err |= g_ocl.api.clSetKernelArg(kt,  9, sizeof(cl_mem), &g_ocl.bufCellOctChild);
            err |= g_ocl.api.clSetKernelArg(kt, 10, sizeof(cl_mem), &g_ocl.bufTreeState);
            err |= g_ocl.api.clSetKernelArg(kt, 11, sizeof(cl_int), &startArg);
            err |= g_ocl.api.clSetKernelArg(kt, 12, sizeof(cl_int), &capArg);
            err |= g_ocl.api.clSetKernelArg(kt, 13, sizeof(double), &realEpsilon);
            if (err != CL_SUCCESS) return -1;
            err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kt, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
            if (err != CL_SUCCESS) return -1;
        }

        /* Single tiny 808-byte readback to check completion, exact level counts, and sticky flags */
        err = g_ocl.api.clEnqueueReadBuffer(g_ocl.queue, g_ocl.bufTreeState, CL_TRUE, 0, sizeof(st), &st, 0, NULL, NULL);
        if (err != CL_SUCCESS) return -1;

        if (st.status[3] != 0 && attempt == 0) {
            /* Cell buffer overflow: double capacity and retry cleanly */
            if (ensureP2TreeCellBuffers(g_ocl.capTreeCells * 2u) != 0) return -1;
            continue;
        }
        break;
    }

    if (outIncest)         *outIncest         = st.status[0];
    if (outCrlibmFallback) *outCrlibmFallback = st.status[1];
    if (outStructErr)      *outStructErr      = st.status[2];

    if (st.status[2] != 0 || st.status[3] != 0) {
        return 3; /* structure error or overflow */
    }
    if (st.status[1] != 0) {
        return -1; /* crlibm fallback or tree depth cap: sync cleanly to CPU nbGravMap */
    }

    g_ocl.p2PrevMaxDepth = st.maxDepth;

    const int nTotalCells = st.nTotalCells;
    const int nNodes      = nTotalCells + st.nActiveRoot;
    const int nQuads      = useQuad ? nTotalCells : 0;
    const size_t nodesBytes = (size_t)nNodes * 64u;
    const size_t quadsBytes = (useQuad && nQuads > 0) ? ((size_t)nQuads * 48u) : NB_OCL_MIN_BUF_BYTES;

    if (ensureBufferCapacity(&g_ocl.bufNodes, &g_ocl.capNodesBytes, nodesBytes, CL_MEM_READ_WRITE, 1) != 0 ||
        ensureBufferCapacity(&g_ocl.bufQuads, &g_ocl.capQuadsBytes, quadsBytes, CL_MEM_READ_WRITE, 1) != 0) {
        return -1;
    }

    /* Identify deep tail (levelCount[d] <= 64 for d >= dTail) for 1-WG fused passes (zero parallelism loss) */
    int dTail = st.maxDepth + 1;
    while (dTail > 3 && st.levelCount[dTail - 1] <= 64) {
        --dTail;
    }

    /* 3. Bottom-up exact 0..7 CofM + Quad + subtree sizes (fused shallow d=0..2 & deep tail) */
    cl_int critArg = (cl_int)criterion;
    cl_int quadArg = useQuad ? 1 : 0;
    if (st.maxDepth <= 2) {
        cl_kernel kbr = g_ocl.kTreeBottomUpCofMQuadRange;
        cl_int dHi = (cl_int)st.maxDepth, dLo = 0;
        cl_int err = CL_SUCCESS;
        err |= g_ocl.api.clSetKernelArg(kbr, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
        err |= g_ocl.api.clSetKernelArg(kbr, 1, sizeof(cl_mem), &g_ocl.bufTreeCells);
        err |= g_ocl.api.clSetKernelArg(kbr, 2, sizeof(cl_mem), &g_ocl.bufTreeState);
        err |= g_ocl.api.clSetKernelArg(kbr, 3, sizeof(cl_int), &dHi);
        err |= g_ocl.api.clSetKernelArg(kbr, 4, sizeof(cl_int), &dLo);
        err |= g_ocl.api.clSetKernelArg(kbr, 5, sizeof(cl_int), &critArg);
        err |= g_ocl.api.clSetKernelArg(kbr, 6, sizeof(double), &theta);
        err |= g_ocl.api.clSetKernelArg(kbr, 7, sizeof(cl_int), &quadArg);
        if (err != CL_SUCCESS) return -1;
        err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kbr, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
        if (err != CL_SUCCESS) return -1;
    } else {
        if (dTail <= st.maxDepth) {
            cl_kernel kbr = g_ocl.kTreeBottomUpCofMQuadRange;
            cl_int dHi = (cl_int)st.maxDepth, dLo = (cl_int)dTail;
            cl_int err = CL_SUCCESS;
            err |= g_ocl.api.clSetKernelArg(kbr, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
            err |= g_ocl.api.clSetKernelArg(kbr, 1, sizeof(cl_mem), &g_ocl.bufTreeCells);
            err |= g_ocl.api.clSetKernelArg(kbr, 2, sizeof(cl_mem), &g_ocl.bufTreeState);
            err |= g_ocl.api.clSetKernelArg(kbr, 3, sizeof(cl_int), &dHi);
            err |= g_ocl.api.clSetKernelArg(kbr, 4, sizeof(cl_int), &dLo);
            err |= g_ocl.api.clSetKernelArg(kbr, 5, sizeof(cl_int), &critArg);
            err |= g_ocl.api.clSetKernelArg(kbr, 6, sizeof(double), &theta);
            err |= g_ocl.api.clSetKernelArg(kbr, 7, sizeof(cl_int), &quadArg);
            if (err != CL_SUCCESS) return -1;
            err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kbr, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
            if (err != CL_SUCCESS) return -1;
        }
        for (int d = dTail - 1; d >= 3; --d) {
            if (st.levelCount[d] <= 0) continue;
            cl_kernel kbu = g_ocl.kTreeBottomUpCofMQuad;
            cl_int lvlArg = (cl_int)d;
            cl_int err = CL_SUCCESS;
            err |= g_ocl.api.clSetKernelArg(kbu, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
            err |= g_ocl.api.clSetKernelArg(kbu, 1, sizeof(cl_mem), &g_ocl.bufTreeCells);
            err |= g_ocl.api.clSetKernelArg(kbu, 2, sizeof(cl_mem), &g_ocl.bufTreeState);
            err |= g_ocl.api.clSetKernelArg(kbu, 3, sizeof(cl_int), &lvlArg);
            err |= g_ocl.api.clSetKernelArg(kbu, 4, sizeof(cl_int), &critArg);
            err |= g_ocl.api.clSetKernelArg(kbu, 5, sizeof(double), &theta);
            err |= g_ocl.api.clSetKernelArg(kbu, 6, sizeof(cl_int), &quadArg);
            if (err != CL_SUCCESS) return -1;
            size_t gSz = roundUpWg((size_t)st.levelCount[d], wg);
            err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kbu, 1u, NULL, &gSz, &wg, 0, NULL, NULL);
            if (err != CL_SUCCESS) return -1;
        }
        {
            cl_kernel kbr = g_ocl.kTreeBottomUpCofMQuadRange;
            cl_int dHi = 2, dLo = 0;
            cl_int err = CL_SUCCESS;
            err |= g_ocl.api.clSetKernelArg(kbr, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
            err |= g_ocl.api.clSetKernelArg(kbr, 1, sizeof(cl_mem), &g_ocl.bufTreeCells);
            err |= g_ocl.api.clSetKernelArg(kbr, 2, sizeof(cl_mem), &g_ocl.bufTreeState);
            err |= g_ocl.api.clSetKernelArg(kbr, 3, sizeof(cl_int), &dHi);
            err |= g_ocl.api.clSetKernelArg(kbr, 4, sizeof(cl_int), &dLo);
            err |= g_ocl.api.clSetKernelArg(kbr, 5, sizeof(cl_int), &critArg);
            err |= g_ocl.api.clSetKernelArg(kbr, 6, sizeof(double), &theta);
            err |= g_ocl.api.clSetKernelArg(kbr, 7, sizeof(cl_int), &quadArg);
            if (err != CL_SUCCESS) return -1;
            err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kbr, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
            if (err != CL_SUCCESS) return -1;
        }
    }

    /* 4. Top-down DFS flattening into FlatNode[], FlatQuad[], dfsBodyOrder[] (fused shallow & deep tail) */
    if (st.maxDepth <= 2) {
        cl_kernel kfr = g_ocl.kTreeTopDownFlattenRange;
        cl_int dLo = 0, dHi = (cl_int)st.maxDepth;
        cl_int err = CL_SUCCESS;
        err |= g_ocl.api.clSetKernelArg(kfr, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
        err |= g_ocl.api.clSetKernelArg(kfr, 1, sizeof(cl_mem), &g_ocl.bufBodyType);
        err |= g_ocl.api.clSetKernelArg(kfr, 2, sizeof(cl_mem), &g_ocl.bufTreeCells);
        err |= g_ocl.api.clSetKernelArg(kfr, 3, sizeof(cl_mem), &g_ocl.bufNodes);
        err |= g_ocl.api.clSetKernelArg(kfr, 4, sizeof(cl_mem), &g_ocl.bufQuads);
        err |= g_ocl.api.clSetKernelArg(kfr, 5, sizeof(cl_mem), &g_ocl.bufDfsOrder);
        err |= g_ocl.api.clSetKernelArg(kfr, 6, sizeof(cl_mem), &g_ocl.bufTreeState);
        err |= g_ocl.api.clSetKernelArg(kfr, 7, sizeof(cl_int), &dLo);
        err |= g_ocl.api.clSetKernelArg(kfr, 8, sizeof(cl_int), &dHi);
        err |= g_ocl.api.clSetKernelArg(kfr, 9, sizeof(cl_int), &quadArg);
        if (err != CL_SUCCESS) return -1;
        err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kfr, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
        if (err != CL_SUCCESS) return -1;
    } else {
        {
            cl_kernel kfr = g_ocl.kTreeTopDownFlattenRange;
            cl_int dLo = 0, dHi = 2;
            cl_int err = CL_SUCCESS;
            err |= g_ocl.api.clSetKernelArg(kfr, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
            err |= g_ocl.api.clSetKernelArg(kfr, 1, sizeof(cl_mem), &g_ocl.bufBodyType);
            err |= g_ocl.api.clSetKernelArg(kfr, 2, sizeof(cl_mem), &g_ocl.bufTreeCells);
            err |= g_ocl.api.clSetKernelArg(kfr, 3, sizeof(cl_mem), &g_ocl.bufNodes);
            err |= g_ocl.api.clSetKernelArg(kfr, 4, sizeof(cl_mem), &g_ocl.bufQuads);
            err |= g_ocl.api.clSetKernelArg(kfr, 5, sizeof(cl_mem), &g_ocl.bufDfsOrder);
            err |= g_ocl.api.clSetKernelArg(kfr, 6, sizeof(cl_mem), &g_ocl.bufTreeState);
            err |= g_ocl.api.clSetKernelArg(kfr, 7, sizeof(cl_int), &dLo);
            err |= g_ocl.api.clSetKernelArg(kfr, 8, sizeof(cl_int), &dHi);
            err |= g_ocl.api.clSetKernelArg(kfr, 9, sizeof(cl_int), &quadArg);
            if (err != CL_SUCCESS) return -1;
            err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kfr, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
            if (err != CL_SUCCESS) return -1;
        }
        for (int d = 3; d < dTail; ++d) {
            if (st.levelCount[d] <= 0) continue;
            cl_kernel kfl = g_ocl.kTreeTopDownFlatten;
            cl_int lvlArg = (cl_int)d;
            cl_int err = CL_SUCCESS;
            err |= g_ocl.api.clSetKernelArg(kfl, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
            err |= g_ocl.api.clSetKernelArg(kfl, 1, sizeof(cl_mem), &g_ocl.bufBodyType);
            err |= g_ocl.api.clSetKernelArg(kfl, 2, sizeof(cl_mem), &g_ocl.bufTreeCells);
            err |= g_ocl.api.clSetKernelArg(kfl, 3, sizeof(cl_mem), &g_ocl.bufNodes);
            err |= g_ocl.api.clSetKernelArg(kfl, 4, sizeof(cl_mem), &g_ocl.bufQuads);
            err |= g_ocl.api.clSetKernelArg(kfl, 5, sizeof(cl_mem), &g_ocl.bufDfsOrder);
            err |= g_ocl.api.clSetKernelArg(kfl, 6, sizeof(cl_mem), &g_ocl.bufTreeState);
            err |= g_ocl.api.clSetKernelArg(kfl, 7, sizeof(cl_int), &lvlArg);
            err |= g_ocl.api.clSetKernelArg(kfl, 8, sizeof(cl_int), &quadArg);
            if (err != CL_SUCCESS) return -1;
            size_t gSz = roundUpWg((size_t)st.levelCount[d], wg);
            err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kfl, 1u, NULL, &gSz, &wg, 0, NULL, NULL);
            if (err != CL_SUCCESS) return -1;
        }
        if (dTail <= st.maxDepth) {
            cl_kernel kfr = g_ocl.kTreeTopDownFlattenRange;
            cl_int dLo = (cl_int)dTail, dHi = (cl_int)st.maxDepth;
            cl_int err = CL_SUCCESS;
            err |= g_ocl.api.clSetKernelArg(kfr, 0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
            err |= g_ocl.api.clSetKernelArg(kfr, 1, sizeof(cl_mem), &g_ocl.bufBodyType);
            err |= g_ocl.api.clSetKernelArg(kfr, 2, sizeof(cl_mem), &g_ocl.bufTreeCells);
            err |= g_ocl.api.clSetKernelArg(kfr, 3, sizeof(cl_mem), &g_ocl.bufNodes);
            err |= g_ocl.api.clSetKernelArg(kfr, 4, sizeof(cl_mem), &g_ocl.bufQuads);
            err |= g_ocl.api.clSetKernelArg(kfr, 5, sizeof(cl_mem), &g_ocl.bufDfsOrder);
            err |= g_ocl.api.clSetKernelArg(kfr, 6, sizeof(cl_mem), &g_ocl.bufTreeState);
            err |= g_ocl.api.clSetKernelArg(kfr, 7, sizeof(cl_int), &dLo);
            err |= g_ocl.api.clSetKernelArg(kfr, 8, sizeof(cl_int), &dHi);
            err |= g_ocl.api.clSetKernelArg(kfr, 9, sizeof(cl_int), &quadArg);
            if (err != CL_SUCCESS) return -1;
            err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, kfr, 1u, NULL, &wg256, &wg256, 0, NULL, NULL);
            if (err != CL_SUCCESS) return -1;
        }
    }

    /* 5. Untouched nbGravity_flat kernel directly on GPU-resident tree & bodies (0 syncs) */
    {
        cl_int nNodesArg = (cl_int)nNodes;
        cl_int nQuadsArg = (cl_int)nQuads;
        cl_int nBodiesArg = (cl_int)nBodies;
        cl_int eps2SzArg = (cl_int)eps2Size;
        cl_int err = CL_SUCCESS;
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel,  0, sizeof(cl_mem), &g_ocl.bufNodes);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel,  1, sizeof(cl_int), &nNodesArg);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel,  2, sizeof(cl_mem), &g_ocl.bufQuads);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel,  3, sizeof(cl_int), &nQuadsArg);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel,  4, sizeof(cl_mem), &g_ocl.bufDfsOrder);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel,  5, sizeof(cl_mem), &g_ocl.bufBodyPos4);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel,  6, sizeof(cl_mem), &g_ocl.bufBodyType);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel,  7, sizeof(cl_int), &nBodiesArg);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel,  8, sizeof(cl_mem), &g_ocl.bufEps2);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel,  9, sizeof(cl_int), &eps2SzArg);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel, 10, sizeof(double), &eps2Min);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel, 11, sizeof(cl_int), &quadArg);
        err |= g_ocl.api.clSetKernelArg(g_ocl.kernel, 12, sizeof(cl_mem), &g_ocl.bufOutAcc4);
        if (err != CL_SUCCESS) return -1;

        size_t localSz  = g_ocl.localSize;
        size_t globalSz = roundUpWg((size_t)nBodies, localSz);
        err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, g_ocl.kernel, 1u, NULL, &globalSz, &localSz, 0, NULL, NULL);
        if (err != CL_SUCCESS) return -1;
    }

    /* 6. Fused External galactic potential + LMC + skipSelf incest check + LeapfrogVel (0 syncs) */
    {
        cl_kernel ke = g_ocl.kExtAndLmcAdd;
        cl_int nBodiesArg = (cl_int)nBodies;
        cl_int doLfArg    = doLeapfrogVel ? 1 : 0;
        cl_int err = CL_SUCCESS;
        err |= g_ocl.api.clSetKernelArg(ke,  0, sizeof(cl_mem), &g_ocl.bufBodyPos4);
        err |= g_ocl.api.clSetKernelArg(ke,  1, sizeof(cl_mem), &g_ocl.bufBodyVel4);
        err |= g_ocl.api.clSetKernelArg(ke,  2, sizeof(cl_mem), &g_ocl.bufOutAcc4);
        err |= g_ocl.api.clSetKernelArg(ke,  3, sizeof(cl_mem), &g_ocl.bufPotParams);
        err |= g_ocl.api.clSetKernelArg(ke,  4, sizeof(cl_mem), &g_ocl.bufTreeState);
        err |= g_ocl.api.clSetKernelArg(ke,  5, sizeof(cl_int), &nBodiesArg);
        err |= g_ocl.api.clSetKernelArg(ke,  6, sizeof(double), &lmcX);
        err |= g_ocl.api.clSetKernelArg(ke,  7, sizeof(double), &lmcY);
        err |= g_ocl.api.clSetKernelArg(ke,  8, sizeof(double), &lmcZ);
        err |= g_ocl.api.clSetKernelArg(ke,  9, sizeof(cl_int), &doLfArg);
        err |= g_ocl.api.clSetKernelArg(ke, 10, sizeof(double), &dt);
        err |= g_ocl.api.clSetKernelArg(ke, 11, sizeof(double), &acc_i1_x);
        err |= g_ocl.api.clSetKernelArg(ke, 12, sizeof(double), &acc_i1_y);
        err |= g_ocl.api.clSetKernelArg(ke, 13, sizeof(double), &acc_i1_z);
        if (err != CL_SUCCESS) return -1;

        size_t globalSz = roundUpWg((size_t)nBodies, wg);
        err = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, ke, 1u, NULL, &globalSz, &wg, 0, NULL, NULL);
        if (err != CL_SUCCESS) return -1;
    }

    (void)g_ocl.api.clFlush(g_ocl.queue);
    return 0;
}

int nbOclCheckPendingRelease(unsigned int step)
{
    (void)step;
    if (g_slot.manualMode || g_slot.noGpuOnHost || g_slot.heldDev < 0) {
        return 0;
    }
    /* Capture a single gpu_slots.cfg snapshot per 64-step poll decision so
     * nbOclEnsureStepReady consumes the exact same config and cannot race-release
     * an active Phase 2 GPU before nbGpuPhase2SyncToHost succeeds. */
    const unsigned int nextIdx = g_slot.stepCalls;
    if ((nextIdx & (NB_OCL_POLL_INTERVAL - 1u)) != 0u) {
        return 0;
    }
    if (!g_slot.pollSnapValid || g_slot.pollSnapCallIdx != nextIdx) {
        loadSlotConfig(&g_slot.pollSnapCfg);
        g_slot.pollSnapCallIdx = nextIdx;
        g_slot.pollSnapValid = 1;
    }
    int limit = (g_slot.heldDev < NB_OCL_MAX_MANAGED_GPUS) ? g_slot.pollSnapCfg.gpuSlots[g_slot.heldDev] : 0;
    return (g_slot.heldSlot >= limit) ? 1 : 0;
}

int nbOclStageCPending(void)
{
    if (g_cuda.ready || !g_ocl.ready) {
        return 0;
    }
    return g_ocl.stageCPending ? 1 : 0;
}

int nbOclStageCStepsPassed(void)
{
    return g_ocl.stageCStepsPassed;
}

int nbOclStageCFaultStep2Enabled(void)
{
    return (g_ocl.faultMode == NB_OCL_FAULT_STAGE_C_STEP2_BIT) ? 1 : 0;
}

void nbOclStageCResetSteps(void)
{
    if (g_ocl.stageCPending) {
        g_ocl.stageCStepsPassed = 0;
    }
}

int nbOclStageCRecordStepPass(unsigned int simStep, int nBodies, int isPhase2)
{
    if (g_cuda.ready || !g_ocl.ready || !g_ocl.stageCPending) {
        return 0;
    }
    g_ocl.stageCStepsPassed++;
    if (g_ocl.stageCStepsPassed < 2) {
        return 0;
    }

    g_ocl.stageCPending = 0;
    const char* commitStatus = "SKIPPED";
    if (!isPhase2) {
        commitStatus = "SKIPPED (r4-only)";
    } else if (g_ocl.pendingCacheValid && g_ocl.pendingCachePath[0] != '\0' &&
               g_ocl.program && g_ocl.device) {
        unsigned char* binBytes = NULL;
        size_t binSize = 0;
        if (extractProgramBinary(&g_ocl.api, g_ocl.program, g_ocl.device, &binBytes, &binSize) == 0) {
            int saveRc = saveBinaryAtomic(g_ocl.pendingCachePath, binBytes, binSize);
            free(binBytes);
            commitStatus = (saveRc == 0) ? "OK" : "FAILED";
        } else {
            commitStatus = "FAILED";
        }
    }
    g_ocl.pendingCacheValid = 0;
    fprintf(stderr,
            "[nbody_ocl] Stage C PASS (2/2 live %s steps, 0/%d diffs at step %u); cache commit=%s.\n",
            isPhase2 ? "Phase2" : "r4", nBodies, simStep, commitStatus);
    return 1;
}

void nbOclStageCFailClose(const char* reason)
{
    if (reason && reason[0] != '\0') {
        fprintf(stderr,
                "[nbody_ocl] Stage C FAILED (%s); suppressing cache commit and falling back to Pure CPU SIMD.\n",
                reason);
    }
    g_ocl.pendingCacheValid = 0;
    g_ocl.stageCPending = 0;
    g_ocl.stageCStepsPassed = 0;
    g_ocl.pendingCachePath[0] = '\0';
    g_slot.pollSnapValid = 0;

    const int heldDev = g_slot.heldDev;
    const int manualMode = g_slot.manualMode;
    oclReleaseRuntimeOnly();

    if (!manualMode) {
        releaseHeldSlotMutex();
        if (heldDev >= 0 && heldDev < NB_OCL_MAX_MANAGED_GPUS) {
            g_slot.devUnavailable[heldDev] = 1;
        }
        if (heldDev == 0 || !hasAnyAvailableConfiguredGpu(&g_slot.cachedCfg)) {
            g_slot.noGpuOnHost = 1;
            restoreScheduling();
        } else {
            applyECoreQuarantine(&g_slot.cachedCfg);
        }
    }
}

void nbOclShutdown(void)
{
    nbOclPreinitAsyncJoin();
    g_slot.pollSnapValid = 0;
    oclReleaseRuntimeOnly();
    releaseHeldSlotMutex();
    restoreScheduling();
}

void nbOclSuspendRelease(void)
{
    nbOclPreinitAsyncJoin();
    g_slot.pollSnapValid = 0;
    if (g_ocl.ready || g_ocl.api.dll != NULL || g_cuda.ready || g_cuda.dll != NULL) {
        oclReleaseRuntimeOnly();
    }
    releaseHeldSlotMutex();
    restoreScheduling();
    if (!g_slot.noGpuOnHost) {
        g_slot.firstCallDone = 0;
        g_slot.stepCalls = 0;
        g_preinit.started = 0;
        g_preinit.joined = 0;
    }
}

static int probeSingleOclCandidate(
    const OclApi*          api,
    const OclGpuCandidate* cand,
    const char*            kernelSource,
    int                    faultMode,
    char*                  failReason,
    size_t                 failReasonCap)
{
    cl_context       ctx = NULL;
    cl_command_queue queue = NULL;
    cl_program       prog = NULL;
    cl_kernel        kGrav = NULL;
    int              rc = -1;

    cl_context_properties ctxProps[3];
    ctxProps[0] = (cl_context_properties)CL_CONTEXT_PLATFORM;
    ctxProps[1] = (cl_context_properties)cand->platform;
    ctxProps[2] = 0;

    cl_int err = CL_SUCCESS;
    ctx = api->clCreateContext(ctxProps, 1u, &cand->device, oclContextNotify, NULL, &err);
    if (!ctx || err != CL_SUCCESS) {
        snprintf(failReason, failReasonCap, "clCreateContext failed (%s, %d)", oclErrStr(err), (int)err);
        goto done;
    }

    queue = api->clCreateCommandQueue(ctx, cand->device, 0, &err);
    if (!queue || err != CL_SUCCESS) {
        snprintf(failReason, failReasonCap, "clCreateCommandQueue failed (%s, %d)", oclErrStr(err), (int)err);
        goto done;
    }

    size_t wgSize = NB_OCL_LOCAL_SIZE;
    int    ilistCap = 32;
    char   buildOpts[192];
    selectOclTuningAndBuildOpts(api, cand, faultMode, &wgSize, &ilistCap, buildOpts, sizeof(buildOpts));

    const char* srcPtrs[2] = { kernelSource, g_nbOclPhase2KernelSrc };
    const size_t srcLens[2] = { strlen(kernelSource), strlen(g_nbOclPhase2KernelSrc) };
    prog = api->clCreateProgramWithSource(ctx, 2u, srcPtrs, srcLens, &err);
    if (!prog || err != CL_SUCCESS) {
        snprintf(failReason, failReasonCap, "clCreateProgramWithSource failed (%s, %d)", oclErrStr(err), (int)err);
        goto done;
    }

    err = api->clBuildProgram(prog, 1u, &cand->device, buildOpts, NULL, NULL);
    if (err != CL_SUCCESS) {
        snprintf(failReason, failReasonCap, "clBuildProgram failed (%s, %d)", oclErrStr(err), (int)err);
        goto done;
    }

    const int stageAFaultFlags = (faultMode == NB_OCL_FAULT_STAGE_A_BIT) ? 1 : 0;
    if (runOclStageACanary(api, ctx, queue, prog, stageAFaultFlags, "probe") != 0) {
        snprintf(failReason, failReasonCap, "Stage A arithmetic canary failed");
        goto done;
    }

    kGrav = api->clCreateKernel(prog, NB_OCL_KERNEL_NAME, &err);
    if (!kGrav || err != CL_SUCCESS) {
        snprintf(failReason, failReasonCap, "clCreateKernel(%s) failed (%s, %d)",
                 NB_OCL_KERNEL_NAME, oclErrStr(err), (int)err);
        goto done;
    }

    rc = 0;

done:
    if (kGrav) (void)api->clReleaseKernel(kGrav);
    if (prog)  (void)api->clReleaseProgram(prog);
    if (queue) (void)api->clReleaseCommandQueue(queue);
    if (ctx)   (void)api->clReleaseContext(ctx);
    return rc;
}

static int probeSingleCudaCandidate(
    const OclGpuCandidate* cand,
    const char**           outPtxLabel,
    char*                  failReason,
    size_t                 failReasonCap)
{
    const char* ptxSrc = NULL;
    const char* ptxLabel = NULL;
    if (selectEmbeddedCudaPtx(cand->ccMajor, cand->ccMinor, &ptxSrc, &ptxLabel) != 0) {
        snprintf(failReason, failReasonCap, "CC %d.%d < 6.0 (requires Pascal+ sm_61)", cand->ccMajor, cand->ccMinor);
        return -1;
    }
    if (outPtxLabel) {
        *outPtxLabel = ptxLabel;
    }

    const char* envForceFail = getenv("NBODY_CUDA_FORCE_FAIL_PTX");
    if (envForceFail && envForceFail[0] != '\0' && strcmp(envForceFail, "0") != 0) {
        snprintf(failReason, failReasonCap, "simulated PTX failure (NBODY_CUDA_FORCE_FAIL_PTX=1)");
        return -1;
    }

    CUdevice   dev = 0;
    CUcontext  ctx = NULL;
    CUmodule   mod = NULL;
    CUfunction fn  = NULL;
    int        rc  = -1;

    CUresult cr = g_cuda.cuDeviceGet(&dev, cand->cudaDevOrd);
    if (cr != CUDA_SUCCESS) {
        snprintf(failReason, failReasonCap, "cuDeviceGet failed (%s, %d)", cudaErrName(cr), (int)cr);
        goto done;
    }
    cr = g_cuda.cuCtxCreate_v2(&ctx, CU_CTX_SCHED_BLOCKING_SYNC, dev);
    if (cr != CUDA_SUCCESS) {
        snprintf(failReason, failReasonCap, "cuCtxCreate_v2 failed (%s, %d)", cudaErrName(cr), (int)cr);
        goto done;
    }
    cr = g_cuda.cuModuleLoadData(&mod, ptxSrc);
    if (cr != CUDA_SUCCESS) {
        snprintf(failReason, failReasonCap, "cuModuleLoadData(%s) failed (%s, %d)", ptxLabel, cudaErrName(cr), (int)cr);
        goto done;
    }
    if ((cr = g_cuda.cuModuleGetFunction(&fn, mod, NB_OCL_KERNEL_NAME)) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&fn, mod, "nbLeapfrogPosVel")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&fn, mod, "nbExtAndLmcAdd")) != CUDA_SUCCESS ||
        (cr = g_cuda.cuModuleGetFunction(&fn, mod, "nbTreeTailFinish")) != CUDA_SUCCESS) {
        snprintf(failReason, failReasonCap, "cuModuleGetFunction failed (%s, %d)", cudaErrName(cr), (int)cr);
        goto done;
    }

    rc = 0;

done:
    if (mod && g_cuda.cuModuleUnload) {
        (void)g_cuda.cuModuleUnload(mod);
    }
    if (ctx && g_cuda.cuCtxDestroy_v2) {
        (void)g_cuda.cuCtxDestroy_v2(ctx);
    }
    return rc;
}

int nbOclProbe(const char* kernelSource)
{
    if (!kernelSource || kernelSource[0] == '\0') {
        printf("[nbody_probe] Internal error: empty OpenCL kernel source.\n");
        printf("[nbody_probe] Summary: PASS=0 GPU(s)\n");
        return 0;
    }

    /* Read-only config lookup (for allow_igpu policy); never creates cache dirs or lockfiles. */
    OclSlotConfig cfg;
    loadSlotConfig(&cfg);
    const int allowIgpuPolicy = cfg.allowIgpu;
    const int backendPref = getGpuBackendPreference();
    const int faultMode = getOclTestFaultMode();

    int cudaAvail = 0;
    int oclAvail = 0;
    OclApi probeApi;
    memset(&probeApi, 0, sizeof(probeApi));

    if (backendPref != NB_GPU_PREF_OPENCL) {
        if (loadCudaDll(&g_cuda, 0) == 0) {
            if (g_cuda.cuInit(0) == CUDA_SUCCESS) {
                cudaAvail = 1;
            } else {
                cudaReleaseRuntimeOnly();
            }
        }
    }
    if (backendPref != NB_GPU_PREF_CUDA) {
        if (loadOpenClDll(&probeApi, 0) == 0) {
            oclAvail = 1;
        }
    }

    if (!cudaAvail && !oclAvail) {
        printf("[nbody_probe] No CUDA or OpenCL runtime library detected (CPU-only fallback).\n");
        printf("[nbody_probe] Summary: PASS=0 GPU(s)\n");
        return 0;
    }

    OclGpuCandidate*   eligible = NULL;
    size_t             nEligible = 0;
    OclProbeSkipEntry* skipped = NULL;
    size_t             nSkipped = 0;

    if (enumerateGpuDevices(&probeApi, allowIgpuPolicy, backendPref, cudaAvail, oclAvail, 0,
                            &eligible, &nEligible, NULL, NULL, &skipped, &nSkipped) != 0) {
        printf("[nbody_probe] Device enumeration failed.\n");
        printf("[nbody_probe] Summary: PASS=0 GPU(s)\n");
        cudaReleaseRuntimeOnly();
        if (probeApi.dll) {
#if defined(_WIN32)
            (void)FreeLibrary(probeApi.dll);
#else
            (void)dlclose(probeApi.dll);
#endif
        }
        return 0;
    }

    int passCount = 0;
    for (size_t i = 0; i < nEligible; ++i) {
        OclGpuCandidate c = eligible[i];
        char failReason[192];
        failReason[0] = '\0';

        if (c.backend == NB_GPU_BACKEND_CUDA) {
            const char* ptxLabel = "embedded";
            if (probeSingleCudaCandidate(&c, &ptxLabel, failReason, sizeof(failReason)) == 0) {
                printf("[nbody_probe] gpu%u | CUDA | %s (%u SMs, CC %d.%d, Driver: %s, PTX: %s) | [PASS]\n",
                       (unsigned)i, c.name, (unsigned)c.computeUnits,
                       c.ccMajor, c.ccMinor, c.driverVersion, ptxLabel);
                passCount++;
            } else if (c.hasOclFallback && oclAvail && backendPref != NB_GPU_PREF_CUDA) {
                char oclReason[192];
                oclReason[0] = '\0';
                c.backend = NB_GPU_BACKEND_OCL;
                c.doubleFpConfig = c.oclDoubleFpConfig;
                if (c.oclDriverVersion[0] != '\0') {
                    snprintf(c.driverVersion, sizeof(c.driverVersion), "%s", c.oclDriverVersion);
                }
                if (probeSingleOclCandidate(&probeApi, &c, kernelSource, faultMode,
                                            oclReason, sizeof(oclReason)) == 0) {
                    printf("[nbody_probe] gpu%u | OpenCL | %s (%u CUs, Driver: %s, CL1.2 StageA; CUDA fallback: %s) | [PASS]\n",
                           (unsigned)i, c.name, (unsigned)c.computeUnits, c.driverVersion, failReason);
                    passCount++;
                } else {
                    printf("[nbody_probe] gpu%u | OpenCL | %s (%u CUs, Driver: %s) | [SKIP -> CPU: CUDA failed (%s); OpenCL failed (%s)]\n",
                           (unsigned)i, c.name, (unsigned)c.computeUnits, c.driverVersion, failReason, oclReason);
                }
            } else {
                printf("[nbody_probe] gpu%u | CUDA | %s (%u SMs, CC %d.%d, Driver: %s) | [SKIP -> CPU: %s]\n",
                       (unsigned)i, c.name, (unsigned)c.computeUnits,
                       c.ccMajor, c.ccMinor, c.driverVersion, failReason);
            }
        } else {
            if (probeSingleOclCandidate(&probeApi, &c, kernelSource, faultMode,
                                        failReason, sizeof(failReason)) == 0) {
                printf("[nbody_probe] gpu%u | OpenCL | %s (%u CUs, Driver: %s, CL1.2 StageA) | [PASS]\n",
                       (unsigned)i, c.name, (unsigned)c.computeUnits, c.driverVersion);
                passCount++;
            } else {
                printf("[nbody_probe] gpu%u | OpenCL | %s (%u CUs, Driver: %s) | [SKIP -> CPU: %s]\n",
                       (unsigned)i, c.name, (unsigned)c.computeUnits, c.driverVersion, failReason);
            }
        }
    }

    for (size_t j = 0; j < nSkipped; ++j) {
        const OclProbeSkipEntry* s = &skipped[j];
        if (s->backend == NB_GPU_BACKEND_CUDA) {
            printf("[nbody_probe] gpu- | CUDA | %s (%u SMs, CC %d.%d, Driver: %s) | [SKIP -> CPU: %s]\n",
                   s->name, (unsigned)s->computeUnits, s->ccMajor, s->ccMinor, s->driverVersion, s->reason);
        } else {
            printf("[nbody_probe] gpu- | OpenCL | %s (%u CUs, Driver: %s) | [SKIP -> CPU: %s]\n",
                   s->name, (unsigned)s->computeUnits, s->driverVersion, s->reason);
        }
    }

    if (nEligible == 0 && nSkipped == 0) {
        printf("[nbody_probe] No CUDA or OpenCL GPU devices detected.\n");
    }
    printf("[nbody_probe] Summary: PASS=%d GPU(s)\n", passCount);

    free(eligible);
    free(skipped);
    cudaReleaseRuntimeOnly();
    if (probeApi.dll) {
#if defined(_WIN32)
        (void)FreeLibrary(probeApi.dll);
#else
        (void)dlclose(probeApi.dll);
#endif
    }
    return 0;
}

void nbOclUnpinHostPtr(const void* ptr)
{
    if (!ptr || !g_cuda.ready || !g_cuda.cuMemHostUnregister) {
        return;
    }
    for (int pi = 0; pi < NB_CUDA_MAX_PINS; ++pi) {
        if (g_cuda.pins[pi].ptr == (void*)ptr) {
            if (g_cuda.stream && g_cuda.cuStreamSynchronize) {
                (void)g_cuda.cuStreamSynchronize(g_cuda.stream);
            }
            (void)g_cuda.cuMemHostUnregister(g_cuda.pins[pi].ptr);
            g_cuda.pins[pi].ptr = NULL;
            g_cuda.pins[pi].bytes = 0;
        }
    }
}

double nbOclNowMs(void)
{
#if defined(_WIN32)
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
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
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
#endif /* NBODY_CPU_ONLY */
