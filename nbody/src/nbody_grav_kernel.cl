#if !defined(__OPENCL_C_VERSION__) || (__OPENCL_C_VERSION__ < 120)
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif
#ifndef NB_OCL_TEST_FAULT_MAD
#pragma OPENCL FP_CONTRACT OFF
#else
#pragma OPENCL FP_CONTRACT ON
#endif

/*
 * Exact 64-byte mirror of v1.97 host FlatNode (MinGW x86_64 GCC 16 ABI).
 * Offsets: x=0, y=8, z=16, mass=24, rcrit2=32,
 *          nextIdx=40, quadIdx=44, bodyIdx=48, eps2Idx=52, pad0=56, pad1=60.
 */
#ifndef NB_OCL_FLAT_TYPES_DEFINED
#define NB_OCL_FLAT_TYPES_DEFINED
typedef struct
{
    double x;
    double y;
    double z;
    double mass;
    double rcrit2;
    int    nextIdx;
    int    quadIdx;
    int    bodyIdx;
    int    eps2Idx;
    int    pad0;
    int    pad1;
} OclFlatNode;

/*
 * Exact 48-byte mirror of host FlatQuad (MinGW x86_64 GCC 16 ABI).
 * Offsets: xx=0, xy=8, xz=16, yy=24, yz=32, zz=40.
 */
typedef struct
{
    double xx;
    double xy;
    double xz;
    double yy;
    double yz;
    double zz;
} OclFlatQuad;

typedef char ocl_flat_node_size_check[(sizeof(OclFlatNode) == 64) ? 1 : -1];
typedef char ocl_flat_quad_size_check[(sizeof(OclFlatQuad) == 48) ? 1 : -1];
#endif /* NB_OCL_FLAT_TYPES_DEFINED */

/*
 * Strict IEEE-754 FP64, zero-FMA Barnes-Hut gravity kernel matching scalar
 * v1.97 nbGravity() in nbody_grav.c bit-for-bit (generalized eps2 matrix).
 *
 * Work-group size 64 = 2 AMD RDNA 3/4 wave32s.
 * Lane .w of outAcc4[selfIdx] encodes skipSelf (1.0 if self encountered,
 * 0.0 if tree incest occurred).
 */
#ifndef NB_OCL_WG_SIZE
#define NB_OCL_WG_SIZE   64
#endif
#ifndef NB_OCL_ILIST_CAP
#define NB_OCL_ILIST_CAP 32
#endif

__kernel __attribute__((reqd_work_group_size(NB_OCL_WG_SIZE, 1, 1)))
void nbGravity_flat(
    __global const OclFlatNode* restrict flatNodes,
    const int                            nNodes,
    __global const OclFlatQuad* restrict flatQuads,
    const int                            nQuads,
    __global const int*         restrict dfsBodyOrder,
    __global const double4*     restrict bodyPos4,
    __global const int*         restrict bodyEps2Idx,
    const int                            nBodies,
    __global const double*      restrict eps2Matrix,
    const int                            eps2Size,
    const double                         eps2Min,
    const int                            useQuad,
    __global double4*           restrict outAcc4)
{
    __local int ilist[NB_OCL_WG_SIZE * NB_OCL_ILIST_CAP];
    const int lid = (int)get_local_id(0);
    const int gid = (int)get_global_id(0);
    if (gid >= nBodies) {
        return;
    }

    /* Spatial DFS ordering keeps adjacent wave32 lanes on coherent tree paths. */
    const int selfIdx = dfsBodyOrder[gid];

    /* Hoist target body state into private registers before tree walk. */
    const double4 pPos = bodyPos4[selfIdx];
    const double px = pPos.x;
    const double py = pPos.y;
    const double pz = pPos.z;
    const int pEps2Idx = bodyEps2Idx[selfIdx];
    const int doQuad = (useQuad != 0);

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;
    int skipSelf = 0;

    int idx = 0;
    while (idx < nNodes) {
        /* Phase 1: decoupled lightweight tree walk fills per-lane LDS interaction list. */
        int nList = 0;
        while (idx < nNodes && nList < NB_OCL_ILIST_CAP) {
            __global const OclFlatNode* q = &flatNodes[idx];

            const double dx = q->x - px;
            const double dy = q->y - py;
            const double dz = q->z - pz;
            const double drSq = ((dx * dx) + (dy * dy)) + (dz * dz);

            if (drSq >= q->rcrit2) {
                if (q->bodyIdx != selfIdx) {
                    ilist[lid + nList * NB_OCL_WG_SIZE] = idx;
                    nList = nList + 1;
                } else {
                    skipSelf = 1;
                }
                idx = q->nextIdx;
            } else {
                idx = idx + 1;
            }
        }

        /* Phase 2: lockstep FP64 evaluation in exact original DFS order (0.0 drift). */
        for (int k = 0; k < nList; ++k) {
            __global const OclFlatNode* q = &flatNodes[ilist[lid + k * NB_OCL_WG_SIZE]];

            const double dx = q->x - px;
            const double dy = q->y - py;
            const double dz = q->z - pz;
            double drSq = ((dx * dx) + (dy * dy)) + (dz * dz);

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

            const int qIdx = q->quadIdx;
            if (doQuad && qIdx >= 0 && qIdx < nQuads) {
                __global const OclFlatQuad* fq = &flatQuads[qIdx];
                const double qxx = fq->xx;
                const double qxy = fq->xy;
                const double qxz = fq->xz;
                const double qyy = fq->yy;
                const double qyz = fq->yz;
                const double qzz = fq->zz;

                const double qdrx = ((qxx * dx) + (qxy * dy)) + (qxz * dz);
                const double qdry = ((qxy * dx) + (qyy * dy)) + (qyz * dz);
                const double qdrz = ((qxz * dx) + (qyz * dy)) + (qzz * dz);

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
        }
    }

    outAcc4[selfIdx] = (double4)(ax, ay, az, skipSelf ? 1.0 : 0.0);
}
