/*
 * Strict IEEE-754 FP64, zero-FMA Barnes-Hut gravity kernel (CUDA PTX mirror of nbody_grav_kernel.cl).
 * For v1.97 (generalized eps2Matrix + eps2Size + eps2Min).
 *
 * Compile with CUDA 11.5+ nvcc (zero-FMA, exact div/sqrt):
 *   nvcc -ptx -arch=compute_61 --fmad=false --prec-div=true --prec-sqrt=true -O3 \
 *        -DNB_CUDA_WG_SIZE=64 -DNB_CUDA_ILIST_CAP=16 nbody_grav_kernel.cu -o nbGravity_flat_sm61.ptx
 *   nvcc -ptx -arch=compute_75 --fmad=false --prec-div=true --prec-sqrt=true -O3 \
 *        -DNB_CUDA_WG_SIZE=64 -DNB_CUDA_ILIST_CAP=16 nbody_grav_kernel.cu -o nbGravity_flat_sm75.ptx
 */
#include <stdint.h>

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
} CudaFlatNode;

typedef struct
{
    double xx;
    double xy;
    double xz;
    double yy;
    double yz;
    double zz;
} CudaFlatQuad;

static_assert(sizeof(CudaFlatNode) == 64, "CudaFlatNode must be 64 bytes");
static_assert(sizeof(CudaFlatQuad) == 48, "CudaFlatQuad must be 48 bytes");

#ifndef NB_CUDA_WG_SIZE
#define NB_CUDA_WG_SIZE   64
#endif
#ifndef NB_CUDA_ILIST_CAP
#define NB_CUDA_ILIST_CAP 16
#endif

extern "C" __global__ __launch_bounds__(NB_CUDA_WG_SIZE)
void nbGravity_flat(
    const CudaFlatNode* __restrict__ flatNodes,
    const int                        nNodes,
    const CudaFlatQuad* __restrict__ flatQuads,
    const int                        nQuads,
    const int*          __restrict__ dfsBodyOrder,
    const double4*      __restrict__ bodyPos4,
    const int*          __restrict__ bodyEps2Idx,
    const int                        nBodies,
    const double*       __restrict__ eps2Matrix,
    const int                        eps2Size,
    const double                     eps2Min,
    const int                        useQuad,
    double4*            __restrict__ outAcc4)
{
    __shared__ int ilist[NB_CUDA_WG_SIZE * NB_CUDA_ILIST_CAP];
    const int lid = (int)threadIdx.x;
    const int gid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (gid >= nBodies) {
        return;
    }

    const int selfIdx = dfsBodyOrder[gid];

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
        int nList = 0;
        while (idx < nNodes && nList < NB_CUDA_ILIST_CAP) {
            const CudaFlatNode* q = &flatNodes[idx];

            const double dx = q->x - px;
            const double dy = q->y - py;
            const double dz = q->z - pz;
            const double drSq = ((dx * dx) + (dy * dy)) + (dz * dz);

            if (drSq >= q->rcrit2) {
                if (q->bodyIdx != selfIdx) {
                    ilist[lid + nList * NB_CUDA_WG_SIZE] = idx;
                    nList = nList + 1;
                } else {
                    skipSelf = 1;
                }
                idx = q->nextIdx;
            } else {
                idx = idx + 1;
            }
        }

        for (int k = 0; k < nList; ++k) {
            const CudaFlatNode* q = &flatNodes[ilist[lid + k * NB_CUDA_WG_SIZE]];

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
                const CudaFlatQuad* fq = &flatQuads[qIdx];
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

    outAcc4[selfIdx] = make_double4(ax, ay, az, skipSelf ? 1.0 : 0.0);
}
