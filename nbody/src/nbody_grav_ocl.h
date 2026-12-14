#ifndef NBODY_GRAV_OCL_H
#define NBODY_GRAV_OCL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Thin GPU gravity backend interface.
 *
 * Indexing & Memory Layout Contract (shared with OpenCL kernel `nbGravity_flat`
 * and any future HIP `amdhip64_7.dll` backend):
 *   - `bodyPos4`:     4 * nBodies doubles in canonical `bodytab` index order:
 *                     body `b` occupies [4*b + 0..3] = (x, y, z, pad).
 *   - `bodyType`:     nBodies ints in canonical `bodytab` index order:
 *                     body `b` softening selector (0, 1, or 2).
 *   - `dfsBodyOrder`: nBodies ints mapping 1D GPU work-item `gid` -> canonical
 *                     body index `b = dfsBodyOrder[gid]` so adjacent RDNA
 *                     wave32 lanes traverse spatially coherent tree branches.
 *   - `outAcc4`:      4 * nBodies doubles written in canonical `bodytab` index
 *                     order: body `b` receives [4*b + 0..3] = (ax, ay, az, 0).
 *
 * Kernel Argument ABI (`nbGravity_flat`):
 *   arg  0: __global const uchar*   flatNodes     (nNodes * nodeBytes)
 *   arg  1: int                     nNodes
 *   arg  2: __global const uchar*   flatQuads     (nQuads * quadBytes; valid dummy buf if !useQuad)
 *   arg  3: int                     nQuads
 *   arg  4: __global const int*     dfsBodyOrder  (nBodies ints)
 *   arg  5: __global const double4* bodyPos4      (nBodies double4s, canonical order)
 *   arg  6: __global const int*     bodyType      (nBodies ints, canonical order)
 *   arg  7: int                     nBodies
 *   arg  8: double                  eps2_0
 *   arg  9: double                  eps2_1
 *   arg 10: double                  eps2_2
 *   arg 11: int                     useQuad       (0 = monopole, non-zero = quadrupole)
 *   arg 12: __global double4*       outAcc4       (nBodies double4s, canonical order)
 *
 * Environment Variables:
 *   NBODY_OCL_DEVICE    Optional non-negative integer index into enumerated
 *                       OpenCL GPU devices. Unset -> highest-CU FP64 AMD GPU.
 *   NBODY_OCL_DUMP_BIN  Optional file path to dump compiled GPU ELF/HSACO
 *                       binary for ISA FMA auditing (`llvm-objdump -d`).
 */

typedef struct NbGpuBackend {
    const char* name;
    int  (*init)(const char* kernelSource);
    int  (*isReady)(void);
    int  (*runGravity)(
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
        double*       outAcc4);
    void (*shutdown)(void);
} NbGpuBackend;

int  nbOclInit(const char* kernelSource);
int  nbOclIsReady(void);
int  nbOclEnsureStepReady(const char* kernelSource, unsigned int step);
int  nbOclSubmitGravity(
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
    int           useQuad);
int  nbOclCollectGravity(
    int           nBodies,
    double*       outAcc4);
int  nbOclRunGravity(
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
    double*       outAcc4);
void nbOclShutdown(void);
void nbOclUnpinHostPtr(const void* ptr);
double nbOclNowMs(void);

/* Returns static vtable binding for backend-agnostic callers. */
const NbGpuBackend* nbOclGetBackend(void);

#ifdef __cplusplus
}
#endif

#endif /* NBODY_GRAV_OCL_H */
