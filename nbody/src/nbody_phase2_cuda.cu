/*
 * MilkyWay@home N-Body r5 Combined Gravity + Full GPU-Resident Phase 2 CUDA Kernels
 *
 * Compiled with CUDA 11.5 nvcc into dual zero-FMA .version 7.5 PTX (sm_61 + sm_75):
 *   nvcc -ptx -arch=compute_61|compute_75 --fmad=false --prec-div=true --prec-sqrt=true -O3 \
 *        -DNB_CUDA_WG_SIZE=64 -DNB_CUDA_ILIST_CAP=16 [-DNB_CUDA_V196]
 *
 * Strictly IEEE-754 FP64, 0 fma.rn.f64, 0 mad.f64, 0 rcp.approx.f64, 0.0 drift vs Stock CPU.
 * All shared structs use strictly scalar fields (no double4 members, avoiding CUDA 16B vs OpenCL 32B alignment mismatch).
 */

#include <stddef.h>
#include <stdint.h>

#ifndef NB_CUDA_WG_SIZE
#define NB_CUDA_WG_SIZE   64
#endif
#ifndef NB_CUDA_ILIST_CAP
#define NB_CUDA_ILIST_CAP 16
#endif

#define NB_GPU_MAX_LEVELS 64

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
    int    eps2Idx; /* v1.96: body type (0 for internal cell); v1.97: eps2 index (-1 for internal cell) */
    int    pad0;
    int    pad1;
} OclFlatNode;

typedef struct
{
    double xx;
    double xy;
    double xz;
    double yy;
    double yz;
    double zz;
} OclFlatQuad;

typedef struct
{
    double disk1_a;
    double disk1_b2;
    double disk1_negM;
    double disk2_a;
    double disk2_b2;
    double disk2_negM;
    double halo_p0;
    double halo_p1;
    double halo_p2;
    double halo_p3;
    double halo_p4;
    double halo_p5;
    double halo_p6;
    double halo_p7;
    double sph_scale;
    double sph_scale2;
    double sph_negM;
    double lmc_mass;
    double lmc_scale;
    double lmc_scale2Sq;
    int    hasExt;
    int    disk1Type;
    int    disk2Type;
    int    haloType;
    int    sphType;
    int    lmcType;
    int    pad0;
    int    pad1;
} NbGpuPotParams;

typedef struct
{
    double cx;
    double cy;
    double cz;
    double qsize;
    double cmx;
    double cmy;
    double cmz;
    double mass;
    double rcrit2;
    double qxx;
    double qxy;
    double qxz;
    double qyy;
    double qyz;
    double qzz;
    int    subp[8];
    int    subtreeNodes;
    int    subtreeQuads;
    int    subtreeBodies;
    int    flatNodeStart;
    int    flatQuadStart;
    int    dfsBodyStart;
} GpuTreeCell;

typedef struct
{
    double rsize;
    int    nTotalCells;
    int    nActiveRoot;
    int    maxDepth;
    int    pad0;
    int    status[4]; /* [0]=incest, [1]=crlibmFallback, [2]=structErr, [3]=cellOverflow */
    int    levelStart[NB_GPU_MAX_LEVELS];
    int    levelCount[NB_GPU_MAX_LEVELS];
    int    nActive[NB_GPU_MAX_LEVELS];
} GpuTreeState;

static_assert(sizeof(OclFlatNode) == 64, "OclFlatNode size mismatch");
static_assert(offsetof(OclFlatNode, eps2Idx) == 52, "OclFlatNode eps2Idx offset mismatch");
static_assert(sizeof(OclFlatQuad) == 48, "OclFlatQuad size mismatch");
static_assert(sizeof(NbGpuPotParams) == 192, "NbGpuPotParams size mismatch");
static_assert(offsetof(NbGpuPotParams, hasExt) == 160, "NbGpuPotParams hasExt offset mismatch");
static_assert(sizeof(GpuTreeCell) == 176, "GpuTreeCell size mismatch");
static_assert(offsetof(GpuTreeCell, subp) == 120, "GpuTreeCell subp offset mismatch");
static_assert(sizeof(GpuTreeState) == 808, "GpuTreeState size mismatch");
static_assert(offsetof(GpuTreeState, status) == 24, "GpuTreeState status offset mismatch");
static_assert(offsetof(GpuTreeState, levelStart) == 40, "GpuTreeState levelStart offset mismatch");

/* ============================================================================
 * 1. Barnes-Hut Gravity Kernel (nbGravity_flat)
 * ============================================================================ */

extern "C" __global__ __launch_bounds__(NB_CUDA_WG_SIZE)
void nbGravity_flat(
    const OclFlatNode* __restrict__ flatNodes,
    const int                       nNodes,
    const OclFlatQuad* __restrict__ flatQuads,
    const int                       nQuads,
    const int*         __restrict__ dfsBodyOrder,
    const double4*     __restrict__ bodyPos4,
    const int*         __restrict__ bodyEps2Idx,
    const int                       nBodies,
#ifdef NB_CUDA_V196
    const double                    eps2_0,
    const double                    eps2_1,
    const double                    eps2_2,
#else
    const double*      __restrict__ eps2Matrix,
    const int                       eps2Size,
    const double                    eps2Min,
#endif
    const int                       useQuad,
    double4*           __restrict__ outAcc4)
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
            const OclFlatNode* q = &flatNodes[idx];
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
            const OclFlatNode* q = &flatNodes[ilist[lid + k * NB_CUDA_WG_SIZE]];
            const double dx = q->x - px;
            const double dy = q->y - py;
            const double dz = q->z - pz;
            double drSq = ((dx * dx) + (dy * dy)) + (dz * dz);

#ifdef NB_CUDA_V196
            /* Exact Stock CPU / OpenCL v1.96 softening dispatch:
             * CELL=0, BARYON=+1, DARK_MATTER=-1 -> eps2_val = qType + pType:
             *   +2 (Baryon-Baryon) -> eps2_0
             *   -2 (DM-DM)         -> eps2_2
             *   otherwise (0, ±1)  -> eps2_1
             */
            const int eps2_val = q->eps2Idx + pEps2Idx;
            double eps2 = eps2_1;
            if (eps2_val == -2) {
                eps2 = eps2_2;
            } else if (eps2_val == 2) {
                eps2 = eps2_0;
            }
            drSq = drSq + eps2;
#else
            const int qEps2 = q->eps2Idx;
            if (qEps2 < 0) {
                drSq = drSq + eps2Min;
            } else {
                drSq = drSq + eps2Matrix[qEps2 * eps2Size + pEps2Idx];
            }
#endif

            const double drab = sqrt(drSq);
            const double phii = q->mass / drab;
            const double mor3 = phii / drSq;

            ax = ax + (mor3 * dx);
            ay = ay + (mor3 * dy);
            az = az + (mor3 * dz);

            const int qIdx = q->quadIdx;
            if (doQuad && qIdx >= 0 && qIdx < nQuads) {
                const OclFlatQuad* fq = &flatQuads[qIdx];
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

    outAcc4[selfIdx] = make_double4(ax, ay, az, (double)skipSelf);
}

/* ============================================================================
 * 2. Zero-FMA Correctly-Rounded FP64 Math Helpers (matching crlibm bit-for-bit)
 * ============================================================================ */

__constant__ double kGpuCrLn2Hi = 0x1.62e42fefa3800p-1;
__constant__ double kGpuCrLn2Lo = 0x1.ef35793c76730p-45;

__constant__ double kGpuCrLogR[129] = {
    0x1.0000000000000p+0, 0x1.fc00000000000p-1, 0x1.f800000000000p-1, 0x1.f400000000000p-1,
    0x1.f000000000000p-1, 0x1.ed00000000000p-1, 0x1.e900000000000p-1, 0x1.e500000000000p-1,
    0x1.e200000000000p-1, 0x1.de00000000000p-1, 0x1.db00000000000p-1, 0x1.d700000000000p-1,
    0x1.d400000000000p-1, 0x1.d100000000000p-1, 0x1.ce00000000000p-1, 0x1.ca00000000000p-1,
    0x1.c700000000000p-1, 0x1.c400000000000p-1, 0x1.c100000000000p-1, 0x1.be00000000000p-1,
    0x1.bb00000000000p-1, 0x1.b800000000000p-1, 0x1.b500000000000p-1, 0x1.b200000000000p-1,
    0x1.af00000000000p-1, 0x1.ac00000000000p-1, 0x1.aa00000000000p-1, 0x1.a700000000000p-1,
    0x1.a400000000000p-1, 0x1.a100000000000p-1, 0x1.9f00000000000p-1, 0x1.9c00000000000p-1,
    0x1.9a00000000000p-1, 0x1.9700000000000p-1, 0x1.9500000000000p-1, 0x1.9200000000000p-1,
    0x1.9000000000000p-1, 0x1.8d00000000000p-1, 0x1.8b00000000000p-1, 0x1.8800000000000p-1,
    0x1.8600000000000p-1, 0x1.8400000000000p-1, 0x1.8200000000000p-1, 0x1.7f00000000000p-1,
    0x1.7d00000000000p-1, 0x1.7b00000000000p-1, 0x1.7900000000000p-1, 0x1.7600000000000p-1,
    0x1.7400000000000p-1, 0x1.7200000000000p-1, 0x1.7000000000000p-1, 0x1.6e00000000000p-1,
    0x1.6c00000000000p-1, 0x1.6a00000000000p-1, 0x1.6800000000000p-1, 0x1.6600000000000p-1,
    0x1.6400000000000p-1, 0x1.6200000000000p-1, 0x1.6000000000000p-1, 0x1.5e00000000000p-1,
    0x1.5d00000000000p-1, 0x1.5b00000000000p-1, 0x1.5900000000000p-1, 0x1.5700000000000p-1,
    0x1.5500000000000p-1, 0x1.5400000000000p-1, 0x1.5200000000000p-1, 0x1.5000000000000p-1,
    0x1.4e00000000000p-1, 0x1.4d00000000000p-1, 0x1.4b00000000000p-1, 0x1.4900000000000p-1,
    0x1.4800000000000p-1, 0x1.4600000000000p-1, 0x1.4400000000000p-1, 0x1.4300000000000p-1,
    0x1.4100000000000p-1, 0x1.4000000000000p-1, 0x1.3e00000000000p-1, 0x1.3d00000000000p-1,
    0x1.3b00000000000p-1, 0x1.3a00000000000p-1, 0x1.3800000000000p-1, 0x1.3700000000000p-1,
    0x1.3500000000000p-1, 0x1.3400000000000p-1, 0x1.3200000000000p-1, 0x1.3100000000000p-1,
    0x1.2f00000000000p-1, 0x1.2e00000000000p-1, 0x1.2d00000000000p-1, 0x1.2b00000000000p-1,
    0x1.2a00000000000p-1, 0x1.2900000000000p-1, 0x1.2700000000000p-1, 0x1.2600000000000p-1,
    0x1.2500000000000p-1, 0x1.2300000000000p-1, 0x1.2200000000000p-1, 0x1.2100000000000p-1,
    0x1.1f00000000000p-1, 0x1.1e00000000000p-1, 0x1.1d00000000000p-1, 0x1.1c00000000000p-1,
    0x1.1a00000000000p-1, 0x1.1900000000000p-1, 0x1.1800000000000p-1, 0x1.1700000000000p-1,
    0x1.1600000000000p-1, 0x1.1500000000000p-1, 0x1.1300000000000p-1, 0x1.1200000000000p-1,
    0x1.1100000000000p-1, 0x1.1000000000000p-1, 0x1.0f00000000000p-1, 0x1.0e00000000000p-1,
    0x1.0d00000000000p-1, 0x1.0b00000000000p-1, 0x1.0a00000000000p-1, 0x1.0900000000000p-1,
    0x1.0800000000000p-1, 0x1.0700000000000p-1, 0x1.0600000000000p-1, 0x1.0500000000000p-1,
    0x1.0400000000000p-1, 0x1.0300000000000p-1, 0x1.0200000000000p-1, 0x1.0100000000000p-1,
    0x1.0000000000000p-1
};

__constant__ double kGpuCrLogHi[129] = {
    0x0.0p+0, 0x1.010157588de71p-7, 0x1.0205658935847p-6, 0x1.8492528c8cabfp-6,
    0x1.0415d89e74444p-5, 0x1.35c8bfaa1306bp-5, 0x1.788595a3577bap-5, 0x1.bbcebfc68f420p-5,
    0x1.eea31c006b87cp-5, 0x1.1973bd1465567p-4, 0x1.333d7f8183f4bp-4, 0x1.55e10050e0384p-4,
    0x1.700d30aeac0e1p-4, 0x1.8a6477a91dc29p-4, 0x1.a4e7640b1bc38p-4, 0x1.c885801bc4b23p-4,
    0x1.e3707ee30487bp-4, 0x1.fe89139dbd566p-4, 0x1.0ce7ecdccc28dp-3, 0x1.1aa2b7e23f72ap-3,
    0x1.28753bc11aba5p-3, 0x1.365fcb0159016p-3, 0x1.4462b9dc9b3dcp-3, 0x1.527e5e4a1b58dp-3,
    0x1.60b3100b09476p-3, 0x1.6f0128b756abcp-3, 0x1.7898d85444c73p-3, 0x1.871213750e994p-3,
    0x1.95a5adcf7017fp-3, 0x1.a454082e6ab05p-3, 0x1.ae2ca6f672bd4p-3, 0x1.bd087383bd8adp-3,
    0x1.c6ffbc6f00f71p-3, 0x1.d60a17f903515p-3, 0x1.e020cc6235ab5p-3, 0x1.ef5ade4dcffe6p-3,
    0x1.f991c6cb3b379p-3, 0x1.047e60cde83b8p-2, 0x1.09aa572e6c6d4p-2, 0x1.1178e8227e47cp-2,
    0x1.16b5ccbacfb73p-2, 0x1.1bf99635a6b95p-2, 0x1.214456d0eb8d4p-2, 0x1.2941afb186b7cp-2,
    0x1.2e9e2bce12286p-2, 0x1.3401e12aecba1p-2, 0x1.396ce359bbf54p-2, 0x1.419b423d5e8c7p-2,
    0x1.4718dc271c41bp-2, 0x1.4c9e09e172c3cp-2, 0x1.522ae0738a3d8p-2, 0x1.57bf753c8d1fbp-2,
    0x1.5d5bddf595f30p-2, 0x1.630030b3aac49p-2, 0x1.68ac83e9c6a14p-2, 0x1.6e60ee6af1972p-2,
    0x1.741d876c67bb1p-2, 0x1.79e26687cfb3ep-2, 0x1.7fafa3bd8151cp-2, 0x1.85855776dcbfbp-2,
    0x1.8873658327ccfp-2, 0x1.8e55f9b349b83p-2, 0x1.9441434a03259p-2, 0x1.9a355c33bd6bap-2,
    0x1.a0325ed14fda4p-2, 0x1.a33440224fa79p-2, 0x1.a93ed3c8ad9e3p-2, 0x1.af5295248cdd0p-2,
    0x1.b56fa04462909p-2, 0x1.b881aa659bc93p-2, 0x1.beacd9e271ad1p-2, 0x1.c4e19b84723c2p-2,
    0x1.c7ff9c74554c9p-2, 0x1.ce42f18064743p-2, 0x1.d490246defa6bp-2, 0x1.d7ba7ad9e7da0p-2,
    0x1.de16b56ef90f0p-2, 0x1.e148a1a2726cep-2, 0x1.e7b42c3ddad73p-2, 0x1.eaedd2eac990cp-2,
    0x1.f168f7fb05c52p-2, 0x1.f4aa7ee03192dp-2, 0x1.fb358af7a4884p-2, 0x1.fe7f18eb03d3ep-2,
    0x1.028d2d6a963f4p-1, 0x1.04360be7603adp-1, 0x1.078bf0533c568p-1, 0x1.0938fae5d8e9bp-1,
    0x1.0c974c89431cep-1, 0x1.0e4898611cce1p-1, 0x1.0ffb54213a476p-1, 0x1.1365252bf0865p-1,
    0x1.151c3f6f29612p-1, 0x1.16d4d38c119fap-1, 0x1.1a4a738b7a33cp-1, 0x1.1c07849ae6007p-1,
    0x1.1dc619de06944p-1, 0x1.2147dba47a394p-1, 0x1.230b0d8bebc98p-1, 0x1.24cfce6f80d9ap-1,
    0x1.285e0842ca384p-1, 0x1.2a2786d0ec107p-1, 0x1.2bf29f9841c3bp-1, 0x1.2dbf557b0df43p-1,
    0x1.315da4434068bp-1, 0x1.332f4314ad796p-1, 0x1.35028ad9d8c86p-1, 0x1.36d77e9d34fd7p-1,
    0x1.38ae2171976e7p-1, 0x1.3a86767257111p-1, 0x1.3e3c43918f76cp-1, 0x1.4019c2125ca93p-1,
    0x1.41f8ff8471d61p-1, 0x1.43d9ff2f923c5p-1, 0x1.45bcc464c893ap-1, 0x1.47a1527e8a2d3p-1,
    0x1.4987ace0dabb0p-1, 0x1.4d59d43fdaba2p-1, 0x1.4f45a835a4e19p-1, 0x1.513356667fc57p-1,
    0x1.5322e26867857p-1, 0x1.55144fdbcbd62p-1, 0x1.5707a26bb8c66p-1, 0x1.58fcddce004c4p-1,
    0x1.5af405c3649e0p-1, 0x1.5ced1e17c35c5p-1, 0x1.5ee82aa241920p-1, 0x1.60e52f45788e3p-1,
    0x1.62e42fefa39efp-1
};

__constant__ double kGpuCrLogLo[129] = {
    0x0.0p+0, 0x1.46662d417ced0p-62, 0x1.27c8e8416e71fp-60, -0x1.d192d0619fa67p-60,
    0x1.c05cf1d753622p-59, -0x1.50830a65543a4p-63, 0x1.e5ef898b67923p-59, 0x1.e5cf3a0f56f72p-60,
    -0x1.3e4fc93b7b66cp-59, -0x1.7558367a6acf6p-59, 0x1.a92afc8ef70b1p-58, -0x1.45f9d61c68c1bp-58,
    -0x1.72566212cdd05p-61, -0x1.fa83214904842p-59, -0x1.5b5ca203e4259p-58, 0x1.a38cb559a6706p-58,
    0x1.09ccecd579d99p-58, -0x1.ac9f4215f9393p-58, -0x1.692a0055dc959p-57, -0x1.c6ef1d9b2ef7ep-59,
    -0x1.6394d9fa33311p-57, 0x1.7d411a5b944adp-58, -0x1.629c46c186385p-58, -0x1.71a9682395bfdp-61,
    -0x1.5b2623e05016bp-58, -0x1.8de59c21e166cp-57, 0x1.ef8f6ebcfb201p-58, 0x1.d685f35eea2a0p-57,
    0x1.142c507fb7a3dp-58, 0x1.df207dc5c34c6p-58, 0x1.ab5ca9eaa088ap-57, 0x1.dd355f6a516d7p-60,
    -0x1.8e58b2c57a4a5p-57, -0x1.c0df841a71b7ap-57, 0x1.fea48dd7b81d1p-58, -0x1.08ab2ddc708a0p-58,
    0x1.f665066f980a2p-57, -0x1.0779634061cbcp-56, 0x1.43c2e68684d53p-57, -0x1.0e63a5f01c691p-57,
    0x1.66fbd28b40935p-56, -0x1.12aeb84249223p-57, 0x1.f7ae91aeba60ap-57, -0x1.856e61c515740p-57,
    0x1.8251a3b83d97ap-62, -0x1.cd55b8a4746c0p-58, -0x1.ce2b31b31e8b0p-58, 0x1.0dbb243827392p-57,
    0x1.8fb4c14c56eefp-60, -0x1.123615b147a5dp-58, -0x1.8f7e9b38a6979p-57, -0x1.0908d15f88b63p-57,
    -0x1.6541148cbb8a2p-56, 0x1.dc18ce51fff99p-57, 0x1.a64eadd740178p-58, 0x1.657c222d868cdp-58,
    0x1.84a4ee3059583p-56, -0x1.c168817443f22p-56, -0x1.219024acd3b77p-58, -0x1.486666443b153p-56,
    -0x1.c43eff892d8d0p-58, 0x1.e2763763baffcp-56, 0x1.c0e4afffa1b77p-56, -0x1.959578e82a9d9p-57,
    0x1.efa7950fb57e7p-56, -0x1.ba8062860ae23p-57, 0x1.bcafa9de97203p-56, 0x1.9d56c45dd3e86p-56,
    0x1.494b610665378p-56, 0x1.29d3a2d1b2176p-56, 0x1.376dc3cda889fp-56, -0x1.6e6b67ccb006ap-56,
    0x1.223eadb651b4ap-57, 0x1.0798270b29f39p-56, 0x1.d7f4d3b3d406bp-56, -0x1.15dc45192db3fp-56,
    0x1.19fcdfc8ea4f4p-56, -0x1.ac81cc8a4dfb8p-56, 0x1.57d646a17bc6ap-56, 0x1.9d6bc9a591edep-57,
    0x1.2fd60fce475cfp-59, -0x1.0d487f5aba5e5p-57, 0x1.7e8f05924d259p-57, 0x1.5c6299030cfddp-58,
    0x1.ff6181e8400ccp-55, -0x1.17f9e54e78104p-57, 0x1.2241edf5fd1f7p-57, -0x1.1f5e313ed5944p-60,
    -0x1.fac191a23c9cdp-56, 0x1.3300f002e836ep-55, -0x1.08822a328336cp-56, -0x1.e96778ad07bbbp-56,
    0x1.342eb628dba17p-56, 0x1.d7508e57620b2p-55, 0x1.58930213c987dp-55, 0x1.59bddae1ccce2p-56,
    0x1.b50bb38388177p-57, -0x1.5433d723a4c74p-55, -0x1.fcc8dbccc25cbp-57, 0x1.a5268d21148c6p-55,
    -0x1.d93cc9506f200p-55, -0x1.6a0c343be95dcp-56, 0x1.470c3a76fd89cp-57, -0x1.b941ee770436bp-56,
    0x1.6c3a5f12642c9p-57, -0x1.6c3d4e8a817bap-55, -0x1.f01ab6065515cp-56, -0x1.030a8308afc73p-55,
    0x1.21512aa596ea3p-55, 0x1.700f448ce4d66p-56, 0x1.59673d064b8bap-55, 0x1.86cf0f38b461ap-57,
    0x1.eeba65347de21p-58, -0x1.84f481051f71ap-56, 0x1.45b00234d80aap-57, 0x1.2541aca7d5844p-55,
    0x1.f68ae35979f60p-55, -0x1.34d6c7eb974a5p-57, 0x1.d749362382a77p-56, 0x1.ca64cc3d52c87p-56,
    0x1.988ba4aea614dp-56, 0x1.d66a6522e0f04p-55, 0x1.80bff3303dd48p-55, -0x1.c801a2d42e96cp-55,
    -0x1.6714fbcd8135bp-55, 0x1.6812a0aac67dep-55, 0x1.1c066d235ee63p-56, 0x1.d4bcd02c7194cp-55,
    0x1.abc9e3b39803fp-56
};

__device__ __forceinline__ unsigned long long nb_as_u64(double x)
{
    return (unsigned long long)__double_as_longlong(x);
}

__device__ __forceinline__ double nb_as_f64(unsigned long long u)
{
    return __longlong_as_double((long long)u);
}

__device__ __forceinline__ void nb_gpu_two_sqr(double x, double* p_out, double* e_out)
{
    const double p  = x * x;
    const double xh = nb_as_f64(nb_as_u64(x) & 0xFFFFFFFFF8000000ULL);
    const double xl = x - xh;
    const double e  = (((xh * xh) - p) + ((xh + xh) * xl)) + (xl * xl);
    *p_out = p;
    *e_out = e;
}

__device__ __forceinline__ void nb_gpu_two_prod(double x, double y, double* p_out, double* e_out)
{
    const double p  = x * y;
    const double xh = nb_as_f64(nb_as_u64(x) & 0xFFFFFFFFF8000000ULL);
    const double xl = x - xh;
    const double yh = nb_as_f64(nb_as_u64(y) & 0xFFFFFFFFF8000000ULL);
    const double yl = y - yh;
    const double e  = ((((xh * yh) - p) + (xh * yl)) + (xl * yh)) + (xl * yl);
    *p_out = p;
    *e_out = e;
}

__device__ __forceinline__ void nb_gpu_two_sum(double a, double b, double* s_out, double* e_out)
{
    const double s = a + b;
    const double v = s - a;
    const double e = (a - (s - v)) + (b - v);
    *s_out = s;
    *e_out = e;
}

__device__ __forceinline__ void nb_gpu_fast_two_sum(double a, double b, double* s_out, double* e_out)
{
    const double s = a + b;
    const double e = b - (s - a);
    *s_out = s;
    *e_out = e;
}

struct NbGpuU192 {
    unsigned long long w0;
    unsigned long long w1;
    unsigned long long w2;
};

__device__ __forceinline__ NbGpuU192 nb_gpu_cube53_u192(unsigned long long m)
{
    const unsigned long long p0 = m * m;
    const unsigned long long p1 = __umul64hi(m, m);

    const unsigned long long q0 = p0 * m;
    const unsigned long long q1 = __umul64hi(p0, m);

    const unsigned long long r0 = p1 * m;
    const unsigned long long r1 = __umul64hi(p1, m);

    NbGpuU192 out;
    out.w0 = q0;
    out.w1 = q1 + r0;
    out.w2 = r1 + ((out.w1 < q1) ? 1ULL : 0ULL);
    return out;
}

__device__ __forceinline__ int nb_gpu_cmp_u192_vs_k2_shl(
    NbGpuU192 m3, int expX3, unsigned long long k, int p, int* validOut)
{
    const int delta = (2 * p) - expX3;
    if (delta < 40 || delta > 60) {
        *validOut = 0;
        return 0;
    }

    const unsigned long long k2_0 = k * k;
    const unsigned long long k2_1 = __umul64hi(k, k);

    const unsigned long long s0 = k2_0 << delta;
    const unsigned long long s1 = (k2_1 << delta) | (k2_0 >> (64 - delta));
    const unsigned long long s2 = k2_1 >> (64 - delta);

    *validOut = 1;
    if (m3.w2 != s2) return (m3.w2 > s2) ? 1 : -1;
    if (m3.w1 != s1) return (m3.w1 > s1) ? 1 : -1;
    if (m3.w0 != s0) return (m3.w0 > s0) ? 1 : -1;
    return 0;
}

__device__ __forceinline__ double nb_gpu_cr_pow3_stage2(
    double x, double candHi, int* status)
{
    if (!(x >= 1.0e-90 && x <= 1.0e+90)) {
        atomicOr(&status[1], 1);
        return candHi;
    }
    const unsigned long long bx = nb_as_u64(x);
    if ((bx >> 63) != 0ULL) {
        atomicOr(&status[1], 1);
        return candHi;
    }
    const int e = (int)((bx >> 52) & 0x7FFULL) - 1023;
    if (e < -300 || e > 300) {
        atomicOr(&status[1], 1);
        return candHi;
    }

    const unsigned long long m  = (1ULL << 52) | (bx & 0x000FFFFFFFFFFFFFULL);
    const NbGpuU192          m3 = nb_gpu_cube53_u192(m);

    const int b = (m3.w2 >= (1ULL << 30)) ? 158 : ((m3.w2 >= (1ULL << 29)) ? 157 : 156);
    const int k = (b - 52) - 64; /* in {40, 41, 42} */

    unsigned long long       q       = (m3.w2 << (64 - k)) | (m3.w1 >> k);
    const unsigned long long guard   = (m3.w1 >> (k - 1)) & 1ULL;
    const unsigned long long lowMask = (1ULL << (k - 1)) - 1ULL;
    const int                sticky  = ((m3.w1 & lowMask) != 0ULL) || (m3.w0 != 0ULL);

    if (guard && (sticky || ((q & 1ULL) != 0ULL))) {
        q += 1ULL;
    }

    int eOut = (3 * e) + (b - 156);
    if (q == (1ULL << 53)) {
        q >>= 1;
        eOut += 1;
    }

    const unsigned long long outBits = ((unsigned long long)(eOut + 1023) << 52) | (q & 0x000FFFFFFFFFFFFFULL);
    return nb_as_f64(outBits);
}

__device__ __forceinline__ double nb_gpu_cr_pow1p5_stage2(
    double x, double candHi, int* status)
{
    if (!(x >= 1.0e-180 && x <= 1.0e+180)) {
        atomicOr(&status[1], 1);
        return candHi;
    }
    const unsigned long long bx = nb_as_u64(x);
    if ((bx >> 63) != 0ULL) {
        atomicOr(&status[1], 1);
        return candHi;
    }
    const int e = (int)((bx >> 52) & 0x7FFULL) - 1023;
    if (e < -600 || e > 600) {
        atomicOr(&status[1], 1);
        return candHi;
    }

    unsigned long long by = nb_as_u64(candHi);
    if ((by >> 63) != 0ULL) {
        atomicOr(&status[1], 1);
        return candHi;
    }

    const unsigned long long m     = (1ULL << 52) | (bx & 0x000FFFFFFFFFFFFFULL);
    const NbGpuU192          m3    = nb_gpu_cube53_u192(m);
    const int                expX3 = (3 * e) - 156;

    for (int iter = 0; iter < 3; ++iter) {
        if ((by >> 63) != 0ULL) {
            break;
        }
        const int ey = (int)((by >> 52) & 0x7FFULL);
        if (ey < 100 || ey > 1946) {
            break;
        }

        const int                f      = ey - 1023;
        const unsigned long long n      = (1ULL << 52) | (by & 0x000FFFFFFFFFFFFFULL);
        const int                isEven = ((n & 1ULL) == 0ULL);

        unsigned long long kL;
        int                pL;
        if (n == (1ULL << 52)) {
            kL = (1ULL << 54) - 1ULL;
            pL = f - 54;
        } else {
            kL = (n << 1) - 1ULL;
            pL = f - 53;
        }
        const unsigned long long kU = (n << 1) + 1ULL;
        const int                pU = f - 53;

        int       validL = 0;
        int       validU = 0;
        const int cmpL   = nb_gpu_cmp_u192_vs_k2_shl(m3, expX3, kL, pL, &validL);
        const int cmpU   = nb_gpu_cmp_u192_vs_k2_shl(m3, expX3, kU, pU, &validU);
        if (!validL || !validU) {
            break;
        }
        if (cmpL < 0 && cmpU > 0) {
            break;
        }

        if (cmpL > 0 && cmpU < 0) {
            return nb_as_f64(by);
        }
        if (cmpL == 0) {
            return nb_as_f64(isEven ? by : (by - 1ULL));
        }
        if (cmpU == 0) {
            return nb_as_f64(isEven ? by : (by + 1ULL));
        }
        if (cmpL < 0) {
            by -= 1ULL;
        } else {
            by += 1ULL;
        }
    }

    atomicOr(&status[1], 1);
    return candHi;
}

__device__ __forceinline__ double nb_gpu_cr_pow3(double x, int* status)
{
    double p2h, p2l, p3h, e, hi, r;
    nb_gpu_two_sqr(x, &p2h, &p2l);
    nb_gpu_two_prod(p2h, x, &p3h, &e);
    const double lo = e + (p2l * x);
    nb_gpu_fast_two_sum(p3h, lo, &hi, &r);

    const double eps = fabs(hi) * 0x1.0p-90;
    const double up  = hi + (r + eps);
    const double dn  = hi + (r - eps);
    const double ax  = fabs(x);
    if (ax >= 1.0e-90 && ax <= 1.0e+90 && up == dn) {
        return hi;
    }
    return nb_gpu_cr_pow3_stage2(x, hi, status);
}

__device__ __forceinline__ double nb_gpu_cr_pow1p5(double x, int* status)
{
    const double s = sqrt(x);
    double s2h, s2l, ph, e, hi, r;
    nb_gpu_two_sqr(s, &s2h, &s2l);
    const double rem = (x - s2h) - s2l;
    const double sl  = rem / (s + s);
    nb_gpu_two_prod(x, s, &ph, &e);
    const double lo = e + (x * sl);
    nb_gpu_fast_two_sum(ph, lo, &hi, &r);

    const double eps = fabs(hi) * 0x1.0p-90;
    const double up  = hi + (r + eps);
    const double dn  = hi + (r - eps);
    if (x >= 1.0e-180 && x <= 1.0e+180 && up == dn) {
        return hi;
    }
    return nb_gpu_cr_pow1p5_stage2(x, hi, status);
}

__device__ __forceinline__ void nb_gpu_dd_add(double ah, double al, double bh, double bl,
                                              double* oh, double* ol)
{
    double sh, sl, th, tl, vh, vl;
    nb_gpu_two_sum(ah, bh, &sh, &sl);
    nb_gpu_two_sum(al, bl, &th, &tl);
    nb_gpu_fast_two_sum(sh, sl + th, &vh, &vl);
    nb_gpu_fast_two_sum(vh, tl + vl, oh, ol);
}

__device__ __forceinline__ void nb_gpu_dd_mul(double ah, double al, double bh, double bl,
                                              double* oh, double* ol)
{
    double ph, pl;
    nb_gpu_two_prod(ah, bh, &ph, &pl);
    nb_gpu_fast_two_sum(ph, pl + ((ah * bl) + (al * bh)), oh, ol);
}

__constant__ double kGpuCrLogS2Hi[14] = {
     0x1.0000000000000p+0, -0x1.0000000000000p-1,  0x1.5555555555555p-2,
    -0x1.0000000000000p-2,  0x1.999999999999ap-3, -0x1.5555555555555p-3,
     0x1.2492492492492p-3, -0x1.0000000000000p-3,  0x1.c71c71c71c71cp-4,
    -0x1.999999999999ap-4,  0x1.745d1745d1746p-4, -0x1.5555555555555p-4,
     0x1.3b13b13b13b14p-4, -0x1.2492492492492p-4
};
__constant__ double kGpuCrLogS2Lo[14] = {
     0x0.0p+0,              0x0.0p+0,              0x1.5555555555555p-56,
     0x0.0p+0,             -0x1.999999999999ap-57,-0x1.5555555555555p-57,
     0x1.2492492492492p-57, 0x0.0p+0,              0x1.c71c71c71c71cp-58,
     0x1.999999999999ap-58,-0x1.745d1745d1746p-59,-0x1.5555555555555p-58,
    -0x1.3b13b13b13b14p-58,-0x1.2492492492492p-58
};

__device__ __noinline__ double nb_gpu_cr_log_stage2(double x, double de, double lh, double ll,
                                                    double uh, double ul, int* status)
{
    if (!(x >= 0x1.0p-900 && x <= 0x1.0p+900)) {
        atomicOr(&status[1], 1);
        return 0.0;
    }
    double sh = kGpuCrLogS2Hi[13], sl = kGpuCrLogS2Lo[13];
    for (int i = 12; i >= 0; --i) {
        double ph, pl;
        nb_gpu_dd_mul(uh, ul, sh, sl, &ph, &pl);
        nb_gpu_dd_add(kGpuCrLogS2Hi[i], kGpuCrLogS2Lo[i], ph, pl, &sh, &sl);
    }
    double ph, pl;
    nb_gpu_dd_mul(uh, ul, sh, sl, &ph, &pl);
    double eh, el, th, tl, hi2, r2;
    nb_gpu_dd_mul(de, 0.0, 0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56, &eh, &el);
    nb_gpu_dd_add(eh, el, lh, ll, &th, &tl);
    nb_gpu_dd_add(th, tl, ph, pl, &hi2, &r2);

    const double eps2 = (fabs(hi2) * 0x1.0p-96) + 0x1.0p-115;
    const double up2  = hi2 + (r2 + eps2);
    const double dn2  = hi2 + (r2 - eps2);
    if (!(up2 == dn2)) {
        atomicOr(&status[1], 1);
    }
    return hi2;
}

__device__ __forceinline__ double nb_gpu_cr_log(double x, int* status)
{
    const unsigned long long b = nb_as_u64(x);
    int e = (int)((b >> 52) & 0x7FFULL) - 1023;
    const unsigned long long mb = b & 0x000FFFFFFFFFFFFFULL;
    const double m = nb_as_f64(mb | 0x3FF0000000000000ULL);
    int k = (int)((mb + (1ULL << 44)) >> 45);

    const double rk  = kGpuCrLogR[k];
    /* Fold k == 128 (rk = 0.5) into e + 1, k = 0 so x near 1-eps avoids ln(2) hi/lo cancellation. */
    if (k == 128) {
        e = e + 1;
        k = 0;
    }
    const double de  = (double)e;
    const double lh  = kGpuCrLogHi[k];
    const double ll  = kGpuCrLogLo[k];

    const double mh = nb_as_f64(nb_as_u64(m) & 0xFFFFFFFFF8000000ULL);
    const double ml = m - mh;
    const double t1 = (rk * mh) - 1.0;
    const double t2 = rk * ml;
    double uh, ul;
    nb_gpu_two_sum(t1, t2, &uh, &ul);

    double u2h, u2l;
    nb_gpu_two_sqr(uh, &u2h, &u2l);
    const double q2h = -0.5 * u2h;
    const double q2l = (-0.5 * u2l) - (uh * ul);

    double u3h, u3e;
    nb_gpu_two_prod(u2h, uh, &u3h, &u3e);
    const double u3l = u3e + ((u2l * uh) + ((2.0 * (uh * ul)) * uh));
    const double c3h = 0x1.5555555555555p-2;
    const double c3l = 0x1.5555555555555p-56;
    double q3h, q3e;
    nb_gpu_two_prod(u3h, c3h, &q3h, &q3e);
    const double q3l = q3e + ((u3h * c3l) + (u3l * c3h));

    const double u  = uh + ul;
    const double u2 = u * u;
    const double u4 = u2 * u2;
    double p = 1.0 / 11.0;
    p = (-0.1)       + (u * p);
    p = (1.0 / 9.0)  + (u * p);
    p = (-0.125)     + (u * p);
    p = (1.0 / 7.0)  + (u * p);
    p = (-1.0 / 6.0) + (u * p);
    p = (0.2)        + (u * p);
    p = (-0.25)      + (u * p);
    p = u4 * p;

    double s1, e1, s2, e2, s3, e3, s4, e4, hi, r;
    nb_gpu_two_sum(de * kGpuCrLn2Hi, lh, &s1, &e1);
    nb_gpu_two_sum(s1, uh, &s2, &e2);
    nb_gpu_two_sum(s2, q2h, &s3, &e3);
    nb_gpu_two_sum(s3, q3h, &s4, &e4);
    const double lo = ((((de * kGpuCrLn2Lo) + ll) + (((e1 + e2) + e3) + e4)) +
                       ((ul + q2l) + (q3l + p)));
    nb_gpu_fast_two_sum(s4, lo, &hi, &r);

    const double eps = (fabs(hi) * 0x1.0p-80) + 0x1.0p-110;
    const double up  = hi + (r + eps);
    const double dn  = hi + (r - eps);
    if (!(x >= 0x1.0p-900 && x <= 0x1.0p+900 && up == dn)) {
        return nb_gpu_cr_log_stage2(x, de, lh, ll, uh, ul, status);
    }
    return hi;
}

/* ============================================================================
 * 3. Leapfrog & Fused External + LMC + LeapfrogVel Kernels
 * ============================================================================ */

extern "C" __global__
void nbLeapfrogPosVel(
    double4*       __restrict__ bodyPos4,
    double4*       __restrict__ bodyVel4,
    const double4* __restrict__ outAcc4,
    const int                   nBodies,
    const double                dt,
    const double                acc_i_x,
    const double                acc_i_y,
    const double                acc_i_z)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nBodies) {
        return;
    }

    const double dtHalf = 0.5 * dt;
    const double4 acc = outAcc4[i];
    const double4 vel = bodyVel4[i];
    const double4 pos = bodyPos4[i];

    const double vx = vel.x + ((acc.x + acc_i_x) * dtHalf);
    const double vy = vel.y + ((acc.y + acc_i_y) * dtHalf);
    const double vz = vel.z + ((acc.z + acc_i_z) * dtHalf);

    bodyVel4[i] = make_double4(vx, vy, vz, 0.0);
    bodyPos4[i] = make_double4(pos.x + (vx * dt),
                               pos.y + (vy * dt),
                               pos.z + (vz * dt),
                               pos.w);
}

extern "C" __global__
void nbLeapfrogVel(
    double4*       __restrict__ bodyVel4,
    const double4* __restrict__ outAcc4,
    const int                   nBodies,
    const double                dt,
    const double                acc_i1_x,
    const double                acc_i1_y,
    const double                acc_i1_z)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nBodies) {
        return;
    }

    const double dtHalf = 0.5 * dt;
    const double4 acc = outAcc4[i];
    const double4 vel = bodyVel4[i];

    bodyVel4[i] = make_double4(vel.x + ((acc.x + acc_i1_x) * dtHalf),
                               vel.y + ((acc.y + acc_i1_y) * dtHalf),
                               vel.z + ((acc.z + acc_i1_z) * dtHalf),
                               0.0);
}

extern "C" __global__
void nbExtAndLmcAdd(
    const double4*        __restrict__ bodyPos4,
    double4*              __restrict__ bodyVel4,
    double4*              __restrict__ outAcc4,
    const NbGpuPotParams* __restrict__ pot,
    GpuTreeState*         __restrict__ state,
    const int                          nBodies,
    const double                       lmcX,
    const double                       lmcY,
    const double                       lmcZ,
    const int                          doLeapfrogVel,
    const double                       dt,
    const double                       acc_i1_x,
    const double                       acc_i1_y,
    const double                       acc_i1_z)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nBodies) {
        return;
    }

    const double4 a = outAcc4[i];
    if (a.w == 0.0) {
        atomicOr(&state->status[0], 1);
    }

    double ax = a.x;
    double ay = a.y;
    double az = a.z;

    if (pot->hasExt) {
        const double4 p = bodyPos4[i];
        const double px = p.x;
        const double py = p.y;
        const double pz = p.z;
        const double px2 = px * px;
        const double py2 = py * py;
        const double pz2 = pz * pz;
        const double posAbs = sqrt((px2 + py2) + pz2);
        const double r = (posAbs <= 0.00390625) ? 0.00390625 : posAbs;

        double ex = 0.0;
        double ey = 0.0;
        double ez = 0.0;

        if (pot->disk1Type == 1) {
            const double zp  = sqrt(pz2 + pot->disk1_b2);
            const double azp = pot->disk1_a + zp;
            const double rp  = (px2 + py2) + (azp * azp);
            const double rth = nb_gpu_cr_pow1p5(rp, state->status);
            ex = (pot->disk1_negM * px) / rth;
            ey = (pot->disk1_negM * py) / rth;
            ez = ((pot->disk1_negM * pz) * azp) / (zp * rth);
        }

        if (pot->disk2Type == 1) {
            const double zp  = sqrt(pz2 + pot->disk2_b2);
            const double azp = pot->disk2_a + zp;
            const double rp  = (px2 + py2) + (azp * azp);
            const double rth = nb_gpu_cr_pow1p5(rp, state->status);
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
            const double lval = nb_gpu_cr_log(ar / ha, state->status);
            const double c    = (pot->halo_p1 / (r * r)) * ((lval / r) - (1.0 / ar));
            ex = ex + (c * px);
            ey = ey + (c * py);
            ez = ez + (c * pz);
        } else if (pot->haloType == 3) {
            const double qzs  = pot->halo_p0;
            const double rh2  = pot->halo_p1;
            const double mv   = pot->halo_p2;
            const double c1   = pot->halo_p3;
            const double c2   = pot->halo_p4;
            const double c3   = pot->halo_p5;
            const double arst = (((rh2 + (c1 * px2)) + ((c3 * px) * py)) + (c2 * py2));
            const double arst2 = (pz2 / qzs) + arst;
            ex = ex + ((mv * ((pot->halo_p6 * px) + (c3 * py))) / arst2);
            ey = ey + ((mv * ((pot->halo_p7 * py) + (c3 * px))) / arst2);
            ez = ez + (((2.0 * mv) * pz) / ((qzs * arst) + pz2));
        }

        if (pot->sphType == 1) {
            const double tmp = pot->sph_scale + r;
            const double s   = pot->sph_negM / (r * (tmp * tmp));
            ex = ex + (s * px);
            ey = ey + (s * py);
            ez = ez + (s * pz);
        } else if (pot->sphType == 2) {
            const double tmp = sqrt(pot->sph_scale2 + (r * r));
            const double s   = pot->sph_negM / nb_gpu_cr_pow3(tmp, state->status);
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
                ls = pot->lmc_mass / nb_gpu_cr_pow3(tmp, state->status);
            } else {
                const double sd  = pot->lmc_scale + dist;
                const double tmp = sd * sd;
                ls = pot->lmc_mass / (tmp * dist);
            }
            ex = ex + (vx * ls);
            ey = ey + (vy * ls);
            ez = ez + (vz * ls);
        }

        ax = a.x + ex;
        ay = a.y + ey;
        az = a.z + ez;
        outAcc4[i] = make_double4(ax, ay, az, a.w);
    }

    if (doLeapfrogVel) {
        const double dtHalf = 0.5 * dt;
        const double4 vel = bodyVel4[i];
        bodyVel4[i] = make_double4(vel.x + ((ax + acc_i1_x) * dtHalf),
                                   vel.y + ((ay + acc_i1_y) * dtHalf),
                                   vel.z + ((az + acc_i1_z) * dtHalf),
                                   0.0);
    }
}

/* ============================================================================
 * 4. Exact-Midpoint GPU Octree Builder (0.0 Drift, atomicAdd — NEVER atomicInc)
 * ============================================================================ */

extern "C" __global__ __launch_bounds__(256)
void nbTreeBBoxInit(
    const double4* __restrict__ bodyPos4,
    GpuTreeCell*   __restrict__ cells,
    int*           __restrict__ cellOctCount,
    int*           __restrict__ activeBodiesA,
    int*           __restrict__ activeCellA,
    GpuTreeState*  __restrict__ state,
    const int                   nBodies)
{
    __shared__ double lmax[256];
    __shared__ int    lbad[256];
    const int lid = (int)threadIdx.x;

    double localMax = 0.0;
    int    localBad = 0;
    for (int i = lid; i < nBodies; i += 256) {
        const double4 p = bodyPos4[i];
        if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) {
            localBad = 1;
        }
        localMax = fmax(localMax, fabs(p.x - 0.0));
        localMax = fmax(localMax, fabs(p.y - 0.0));
        localMax = fmax(localMax, fabs(p.z - 0.0));
    }
    lmax[lid] = localMax;
    lbad[lid] = localBad;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            lmax[lid] = fmax(lmax[lid], lmax[lid + s]);
            lbad[lid] |= lbad[lid + s];
        }
        __syncthreads();
    }

    if (lid == 0) {
        double rs = state->rsize;
        const double limit = 2.0 * lmax[0];
        int bboxIters = 0;
        if (lbad[0] == 0 && isfinite(limit) && (rs > 0.0)) {
            while (rs < limit && bboxIters < 64) {
                rs = rs * 2.0;
                ++bboxIters;
            }
        }
        state->rsize = rs;
        state->nTotalCells = 1;
        state->nActiveRoot = 0;
        state->maxDepth = 0;
        /* status[0] (incest), status[1] (crlibmFallback), and status[2] (structErr) are sticky until host clears them */
        if (lbad[0] != 0 || !isfinite(limit) || !(rs > 0.0) || rs < limit) {
            state->status[2] |= 1;
        }
        state->status[3] = 0;
        for (int d = 0; d < NB_GPU_MAX_LEVELS; ++d) {
            state->levelStart[d] = 0;
            state->levelCount[d] = 0;
            state->nActive[d]    = 0;
        }
        state->levelStart[0] = 0;
        state->levelCount[0] = 1;
        state->levelStart[1] = 1;

        cells[0].cx    = 0.0;
        cells[0].cy    = 0.0;
        cells[0].cz    = 0.0;
        cells[0].qsize = rs;
        for (int k = 0; k < 8; ++k) {
            cells[0].subp[k] = 0;
            cellOctCount[k]  = 0;
        }
    }
    __syncthreads();

    for (int i = lid; i < nBodies; i += 256) {
        if (bodyPos4[i].w != 0.0) {
            const int dst = atomicAdd(&state->nActiveRoot, 1);
            activeBodiesA[dst] = i;
            activeCellA[dst]   = 0;
        }
    }
    __syncthreads();

    if (lid == 0) {
        state->nActive[0] = state->nActiveRoot;
    }
}

extern "C" __global__
void nbTreeLevelCount(
    const double4*      __restrict__ bodyPos4,
    const GpuTreeCell*  __restrict__ cells,
    const int*          __restrict__ activeBodiesIn,
    const int*          __restrict__ activeCellIn,
    unsigned char*      __restrict__ bodyOct,
    int*                __restrict__ cellOctCount,
    int*                __restrict__ cellOctLeaf,
    const GpuTreeState* __restrict__ state,
    const int                        level)
{
    const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= state->nActive[level]) {
        return;
    }

    const int bIdx = activeBodiesIn[tid];
    const int cIdx = activeCellIn[tid];
    const double4 p = bodyPos4[bIdx];
    const GpuTreeCell c = cells[cIdx];

    const int oct = (((c.cx <= p.x) ? 4 : 0) |
                     ((c.cy <= p.y) ? 2 : 0) |
                     ((c.cz <= p.z) ? 1 : 0));

    bodyOct[tid] = (unsigned char)oct;
    const int slot = (cIdx << 3) + oct;
    atomicAdd(&cellOctCount[slot], 1);
    cellOctLeaf[slot] = bIdx;
}

extern "C" __global__
void nbTreeLevelCreateCells(
    GpuTreeCell*  __restrict__ cells,
    int*          __restrict__ cellOctCount,
    const int*    __restrict__ cellOctLeaf,
    int*          __restrict__ cellOctChild,
    GpuTreeState* __restrict__ state,
    const int                  level,
    const int                  capCells,
    const double               realEpsilon)
{
    const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (state->status[3] != 0) {
        return;
    }
    const int lCnt = state->levelCount[level];
    if (tid >= lCnt) {
        return;
    }

    const int cIdx = state->levelStart[level] + tid;
    const double cx    = cells[cIdx].cx;
    const double cy    = cells[cIdx].cy;
    const double cz    = cells[cIdx].cz;
    const double qsize = cells[cIdx].qsize;
    const int base = cIdx << 3;

    for (int oct = 0; oct < 8; ++oct) {
        const int cnt = cellOctCount[base + oct];
        cellOctCount[base + oct] = 0;

        if (cnt == 0) {
            cells[cIdx].subp[oct] = 0;
            cellOctChild[base + oct] = 0;
        } else if (cnt == 1) {
            cells[cIdx].subp[oct] = -(cellOctLeaf[base + oct] + 1);
            cellOctChild[base + oct] = 0;
        } else {
            if (qsize <= realEpsilon) {
                atomicOr(&state->status[2], 1);
                cells[cIdx].subp[oct] = 0;
                cellOctChild[base + oct] = 0;
                continue;
            }
            const int newCell = atomicAdd(&state->nTotalCells, 1);
            if (newCell >= capCells) {
                atomicOr(&state->status[3], 1);
                cells[cIdx].subp[oct] = 0;
                cellOctChild[base + oct] = 0;
                continue;
            }
            cells[cIdx].subp[oct] = newCell;
            cellOctChild[base + oct] = newCell;

            cells[newCell].cx    = cx + (0.25 * ((oct & 4) ? qsize : -qsize));
            cells[newCell].cy    = cy + (0.25 * ((oct & 2) ? qsize : -qsize));
            cells[newCell].cz    = cz + (0.25 * ((oct & 1) ? qsize : -qsize));
            cells[newCell].qsize = 0.5 * qsize;

            const int nBase = newCell << 3;
            for (int k = 0; k < 8; ++k) {
                cellOctCount[nBase + k] = 0;
            }
        }
    }
}

extern "C" __global__
void nbTreeLevelCompact(
    const int*           __restrict__ activeBodiesIn,
    const int*           __restrict__ activeCellIn,
    const unsigned char* __restrict__ bodyOct,
    const int*           __restrict__ cellOctChild,
    int*                 __restrict__ activeBodiesOut,
    int*                 __restrict__ activeCellOut,
    GpuTreeState*        __restrict__ state,
    const int                         level)
{
    const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (state->status[3] != 0) {
        return;
    }
    if (tid == 0 && (level + 1) < NB_GPU_MAX_LEVELS) {
        const int nextCnt = state->nTotalCells - state->levelStart[level + 1];
        state->levelCount[level + 1] = nextCnt;
        if ((level + 2) < NB_GPU_MAX_LEVELS) {
            state->levelStart[level + 2] = state->nTotalCells;
        }
        if (nextCnt > 0) {
            state->maxDepth = level + 1;
        }
    }

    const int nAct = state->nActive[level];
    if (tid >= nAct) {
        return;
    }

    const int cIdx  = activeCellIn[tid];
    const int oct   = (int)bodyOct[tid];
    const int child = cellOctChild[(cIdx << 3) + oct];
    if (child > 0 && (level + 1) < NB_GPU_MAX_LEVELS) {
        const int dst = atomicAdd(&state->nActive[level + 1], 1);
        activeBodiesOut[dst] = activeBodiesIn[tid];
        activeCellOut[dst]   = child;
    }
}

extern "C" __global__ __launch_bounds__(256)
void nbTreeTailFinish(
    const double4* __restrict__ bodyPos4,
    GpuTreeCell*   __restrict__ cells,
    int*           __restrict__ activeBodiesA,
    int*           __restrict__ activeCellA,
    int*           __restrict__ activeBodiesB,
    int*           __restrict__ activeCellB,
    unsigned char* __restrict__ bodyOct,
    int*           __restrict__ cellOctCount,
    int*           __restrict__ cellOctLeaf,
    int*           __restrict__ cellOctChild,
    GpuTreeState*  __restrict__ state,
    const int                   startLevel,
    const int                   capCells,
    const double                realEpsilon)
{
    const int lid = (int)threadIdx.x;

    for (int level = startLevel; level < NB_GPU_MAX_LEVELS - 1; ++level) {
        if (state->status[3] != 0) {
            return;
        }
        const int nAct = state->nActive[level];
        if (nAct <= 0) {
            return;
        }

        int* actBIn  = (level & 1) ? activeBodiesB : activeBodiesA;
        int* actCIn  = (level & 1) ? activeCellB   : activeCellA;
        int* actBOut = (level & 1) ? activeBodiesA : activeBodiesB;
        int* actCOut = (level & 1) ? activeCellA   : activeCellB;

        for (int tid = lid; tid < nAct; tid += 256) {
            const int bIdx = actBIn[tid];
            const int cIdx = actCIn[tid];
            const double4 p = bodyPos4[bIdx];
            const GpuTreeCell c = cells[cIdx];
            const int oct = (((c.cx <= p.x) ? 4 : 0) |
                             ((c.cy <= p.y) ? 2 : 0) |
                             ((c.cz <= p.z) ? 1 : 0));
            bodyOct[tid] = (unsigned char)oct;
            const int slot = (cIdx << 3) + oct;
            atomicAdd(&cellOctCount[slot], 1);
            cellOctLeaf[slot] = bIdx;
        }
        __syncthreads();

        const int lStart = state->levelStart[level];
        const int lCnt   = state->levelCount[level];
        for (int tid = lid; tid < lCnt; tid += 256) {
            const int cIdx = lStart + tid;
            const double cx    = cells[cIdx].cx;
            const double cy    = cells[cIdx].cy;
            const double cz    = cells[cIdx].cz;
            const double qsize = cells[cIdx].qsize;
            const int base = cIdx << 3;

            for (int oct = 0; oct < 8; ++oct) {
                const int cnt = cellOctCount[base + oct];
                cellOctCount[base + oct] = 0;
                if (cnt == 0) {
                    cells[cIdx].subp[oct] = 0;
                    cellOctChild[base + oct] = 0;
                } else if (cnt == 1) {
                    cells[cIdx].subp[oct] = -(cellOctLeaf[base + oct] + 1);
                    cellOctChild[base + oct] = 0;
                } else {
                    if (qsize <= realEpsilon) {
                        atomicOr(&state->status[2], 1);
                        cells[cIdx].subp[oct] = 0;
                        cellOctChild[base + oct] = 0;
                        continue;
                    }
                    if ((level + 1) >= (NB_GPU_MAX_LEVELS - 1)) {
                        atomicOr(&state->status[1], 1);
                        cells[cIdx].subp[oct] = 0;
                        cellOctChild[base + oct] = 0;
                        continue;
                    }
                    const int newCell = atomicAdd(&state->nTotalCells, 1);
                    if (newCell >= capCells) {
                        atomicOr(&state->status[3], 1);
                        cells[cIdx].subp[oct] = 0;
                        cellOctChild[base + oct] = 0;
                        continue;
                    }
                    cells[cIdx].subp[oct] = newCell;
                    cellOctChild[base + oct] = newCell;

                    cells[newCell].cx    = cx + (0.25 * ((oct & 4) ? qsize : -qsize));
                    cells[newCell].cy    = cy + (0.25 * ((oct & 2) ? qsize : -qsize));
                    cells[newCell].cz    = cz + (0.25 * ((oct & 1) ? qsize : -qsize));
                    cells[newCell].qsize = 0.5 * qsize;

                    const int nBase = newCell << 3;
                    for (int k = 0; k < 8; ++k) {
                        cellOctCount[nBase + k] = 0;
                    }
                }
            }
        }
        __syncthreads();

        if (state->status[3] != 0) {
            return;
        }
        if (lid == 0) {
            const int nextCnt = state->nTotalCells - state->levelStart[level + 1];
            state->levelCount[level + 1] = nextCnt;
            if ((level + 2) < NB_GPU_MAX_LEVELS) {
                state->levelStart[level + 2] = state->nTotalCells;
            }
            if (nextCnt > 0) {
                state->maxDepth = level + 1;
            }
        }
        __syncthreads();

        for (int tid = lid; tid < nAct; tid += 256) {
            const int cIdx  = actCIn[tid];
            const int oct   = (int)bodyOct[tid];
            const int child = cellOctChild[(cIdx << 3) + oct];
            if (child > 0) {
                const int dst = atomicAdd(&state->nActive[level + 1], 1);
                actBOut[dst] = actBIn[tid];
                actCOut[dst] = child;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ double nb_gpu_bmax2_inc(double cmPos, double pPos, double psize)
{
    const double dmin = cmPos - (pPos - (0.5 * psize));
    const double m = fmax(dmin, psize - dmin);
    return m * m;
}

__device__ __forceinline__ void nb_gpu_bottomup_cell(
    const double4* __restrict__ bodyPos4,
    GpuTreeCell*   __restrict__ cells,
    GpuTreeState*  __restrict__ state,
    const int                   cIdx,
    const int                   criterion,
    const double                theta,
    const int                   useQuad)
{
    const double cx    = cells[cIdx].cx;
    const double cy    = cells[cIdx].cy;
    const double cz    = cells[cIdx].cz;
    const double psize = cells[cIdx].qsize;

    double totalMass = 0.0;
    double cmx = 0.0, cmy = 0.0, cmz = 0.0;
    int subNodes  = 1;
    int subQuads  = useQuad ? 1 : 0;
    int subBodies = 0;

    int hasAny = 0;
    for (int oct = 0; oct < 8; ++oct) {
        const int ch = cells[cIdx].subp[oct];
        if (ch > 0) {
            hasAny = 1;
            const double cm = cells[ch].mass;
            totalMass = totalMass + cm;
            cmx = cmx + (cells[ch].cmx * cm);
            cmy = cmy + (cells[ch].cmy * cm);
            cmz = cmz + (cells[ch].cmz * cm);
            subNodes  += cells[ch].subtreeNodes;
            subQuads  += cells[ch].subtreeQuads;
            subBodies += cells[ch].subtreeBodies;
        } else if (ch < 0) {
            hasAny = 1;
            const int bIdx = -(ch + 1);
            const double4 bp = bodyPos4[bIdx];
            const double bm = bp.w;
            totalMass = totalMass + bm;
            cmx = cmx + (bp.x * bm);
            cmy = cmy + (bp.y * bm);
            cmz = cmz + (bp.z * bm);
            subNodes  += 1;
            subBodies += 1;
        }
    }

    if (!hasAny) {
        cells[cIdx].cmx           = cx;
        cells[cIdx].cmy           = cy;
        cells[cIdx].cmz           = cz;
        cells[cIdx].mass          = 0.0;
        cells[cIdx].rcrit2        = -1.0;
        cells[cIdx].qxx           = 0.0;
        cells[cIdx].qxy           = 0.0;
        cells[cIdx].qxz           = 0.0;
        cells[cIdx].qyy           = 0.0;
        cells[cIdx].qyz           = 0.0;
        cells[cIdx].qzz           = 0.0;
        cells[cIdx].subtreeNodes  = 1;
        cells[cIdx].subtreeQuads  = useQuad ? 1 : 0;
        cells[cIdx].subtreeBodies = 0;
        return;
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

    const double halfPsize = 0.5 * psize;
    if (cmx < (cx - halfPsize) || cmx > (cx + halfPsize) ||
        cmy < (cy - halfPsize) || cmy > (cy + halfPsize) ||
        cmz < (cz - halfPsize) || cmz > (cz + halfPsize)) {
        atomicOr(&state->status[2], 1);
    }

    double rcrit2;
    if (theta == 0.0) {
        const double rc = 2.0 * state->rsize;
        rcrit2 = rc * rc;
    } else if (criterion == 0) {
        const double dx = cmx - cx;
        const double dy = cmy - cy;
        const double dz = cmz - cz;
        const double rc = (psize / theta) + sqrt(((dx * dx) + (dy * dy)) + (dz * dz));
        rcrit2 = rc * rc;
    } else if (criterion == 1) {
        double bmax2 = nb_gpu_bmax2_inc(cmx, cx, psize);
        bmax2 = bmax2 + nb_gpu_bmax2_inc(cmy, cy, psize);
        bmax2 = bmax2 + nb_gpu_bmax2_inc(cmz, cz, psize);
        rcrit2 = bmax2 / (theta * theta);
    } else {
        const double rc = psize / theta;
        rcrit2 = rc * rc;
    }

    cells[cIdx].cmx           = cmx;
    cells[cIdx].cmy           = cmy;
    cells[cIdx].cmz           = cmz;
    cells[cIdx].mass          = totalMass;
    cells[cIdx].rcrit2        = rcrit2;
    cells[cIdx].subtreeNodes  = subNodes;
    cells[cIdx].subtreeQuads  = subQuads;
    cells[cIdx].subtreeBodies = subBodies;

    if (useQuad) {
        double qxx = 0.0, qxy = 0.0, qxz = 0.0;
        double qyy = 0.0, qyz = 0.0, qzz = 0.0;
        for (int oct = 0; oct < 8; ++oct) {
            const int ch = cells[cIdx].subp[oct];
            if (ch > 0) {
                const double drx  = cells[ch].cmx - cmx;
                const double dry  = cells[ch].cmy - cmy;
                const double drz  = cells[ch].cmz - cmz;
                const double drsq = ((drx * drx) + (dry * dry)) + (drz * drz);
                const double m    = cells[ch].mass;

                qxx = qxx + ((m * ((3.0 * (drx * drx)) - drsq)) + cells[ch].qxx);
                qxy = qxy + ((m * (3.0 * (drx * dry)))          + cells[ch].qxy);
                qxz = qxz + ((m * (3.0 * (drx * drz)))          + cells[ch].qxz);
                qyy = qyy + ((m * ((3.0 * (dry * dry)) - drsq)) + cells[ch].qyy);
                qyz = qyz + ((m * (3.0 * (dry * drz)))          + cells[ch].qyz);
                qzz = qzz + ((m * ((3.0 * (drz * drz)) - drsq)) + cells[ch].qzz);
            } else if (ch < 0) {
                const int bIdx = -(ch + 1);
                const double4 bp = bodyPos4[bIdx];
                const double drx  = bp.x - cmx;
                const double dry  = bp.y - cmy;
                const double drz  = bp.z - cmz;
                const double drsq = ((drx * drx) + (dry * dry)) + (drz * drz);
                const double m    = bp.w;

                qxx = qxx + (m * ((3.0 * (drx * drx)) - drsq));
                qxy = qxy + (m * (3.0 * (drx * dry)));
                qxz = qxz + (m * (3.0 * (drx * drz)));
                qyy = qyy + (m * ((3.0 * (dry * dry)) - drsq));
                qyz = qyz + (m * (3.0 * (dry * drz)));
                qzz = qzz + (m * ((3.0 * (drz * drz)) - drsq));
            }
        }
        cells[cIdx].qxx = qxx;
        cells[cIdx].qxy = qxy;
        cells[cIdx].qxz = qxz;
        cells[cIdx].qyy = qyy;
        cells[cIdx].qyz = qyz;
        cells[cIdx].qzz = qzz;
    }
}

extern "C" __global__
void nbTreeBottomUpCofMQuad(
    const double4* __restrict__ bodyPos4,
    GpuTreeCell*   __restrict__ cells,
    GpuTreeState*  __restrict__ state,
    const int                   level,
    const int                   criterion,
    const double                theta,
    const int                   useQuad)
{
    const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (state->status[3] != 0) {
        return;
    }
    const int lCnt = state->levelCount[level];
    if (tid >= lCnt) {
        return;
    }
    nb_gpu_bottomup_cell(bodyPos4, cells, state, state->levelStart[level] + tid, criterion, theta, useQuad);
}

extern "C" __global__ __launch_bounds__(256)
void nbTreeBottomUpCofMQuadRange(
    const double4* __restrict__ bodyPos4,
    GpuTreeCell*   __restrict__ cells,
    GpuTreeState*  __restrict__ state,
    const int                   dHigh,
    const int                   dLow,
    const int                   criterion,
    const double                theta,
    const int                   useQuad)
{
    if (state->status[3] != 0) {
        return;
    }
    const int lid = (int)threadIdx.x;
    for (int d = dHigh; d >= dLow; --d) {
        const int lStart = state->levelStart[d];
        const int lCnt   = state->levelCount[d];
        for (int tid = lid; tid < lCnt; tid += 256) {
            nb_gpu_bottomup_cell(bodyPos4, cells, state, lStart + tid, criterion, theta, useQuad);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void nb_gpu_flatten_cell(
    const double4* __restrict__ bodyPos4,
    const int*     __restrict__ bodyEps2Idx,
    GpuTreeCell*   __restrict__ cells,
    OclFlatNode*   __restrict__ flatNodes,
    OclFlatQuad*   __restrict__ flatQuads,
    int*           __restrict__ dfsBodyOrder,
    const int                   cIdx,
    const int                   level,
    const int                   useQuad)
{
    int myNode, myQuad, myBody;
    if (level == 0) {
        myNode = 0;
        myQuad = 0;
        myBody = 0;
        cells[cIdx].flatNodeStart = 0;
        cells[cIdx].flatQuadStart = 0;
        cells[cIdx].dfsBodyStart  = 0;
    } else {
        myNode = cells[cIdx].flatNodeStart;
        myQuad = cells[cIdx].flatQuadStart;
        myBody = cells[cIdx].dfsBodyStart;
    }

    OclFlatNode fn;
    fn.x       = cells[cIdx].cmx;
    fn.y       = cells[cIdx].cmy;
    fn.z       = cells[cIdx].cmz;
    fn.mass    = cells[cIdx].mass;
    fn.rcrit2  = cells[cIdx].rcrit2;
    fn.nextIdx = myNode + cells[cIdx].subtreeNodes;
    fn.quadIdx = useQuad ? myQuad : -1;
    fn.bodyIdx = -1;
#ifdef NB_CUDA_V196
    fn.eps2Idx = 0;  /* v1.96: internal cell type == 0 */
#else
    fn.eps2Idx = -1; /* v1.97: internal cell eps2Idx < 0 */
#endif
    fn.pad0    = 0;
    fn.pad1    = 0;
    flatNodes[myNode] = fn;

    if (useQuad) {
        OclFlatQuad fq;
        fq.xx = cells[cIdx].qxx;
        fq.xy = cells[cIdx].qxy;
        fq.xz = cells[cIdx].qxz;
        fq.yy = cells[cIdx].qyy;
        fq.yz = cells[cIdx].qyz;
        fq.zz = cells[cIdx].qzz;
        flatQuads[myQuad] = fq;
    }

    int nOff = myNode + 1;
    int qOff = myQuad + (useQuad ? 1 : 0);
    int bOff = myBody;

    for (int oct = 0; oct < 8; ++oct) {
        const int ch = cells[cIdx].subp[oct];
        if (ch > 0) {
            cells[ch].flatNodeStart = nOff;
            cells[ch].flatQuadStart = qOff;
            cells[ch].dfsBodyStart  = bOff;
            nOff += cells[ch].subtreeNodes;
            qOff += cells[ch].subtreeQuads;
            bOff += cells[ch].subtreeBodies;
        } else if (ch < 0) {
            const int bIdx = -(ch + 1);
            const double4 bp = bodyPos4[bIdx];
            OclFlatNode bfn;
            bfn.x       = bp.x;
            bfn.y       = bp.y;
            bfn.z       = bp.z;
            bfn.mass    = bp.w;
            bfn.rcrit2  = -1.0;
            bfn.nextIdx = nOff + 1;
            bfn.quadIdx = -1;
            bfn.bodyIdx = bIdx;
            bfn.eps2Idx = bodyEps2Idx[bIdx];
            bfn.pad0    = 0;
            bfn.pad1    = 0;
            flatNodes[nOff] = bfn;
            dfsBodyOrder[bOff] = bIdx;
            nOff += 1;
            bOff += 1;
        }
    }
}

extern "C" __global__
void nbTreeTopDownFlatten(
    const double4*      __restrict__ bodyPos4,
    const int*          __restrict__ bodyEps2Idx,
    GpuTreeCell*        __restrict__ cells,
    OclFlatNode*        __restrict__ flatNodes,
    OclFlatQuad*        __restrict__ flatQuads,
    int*                __restrict__ dfsBodyOrder,
    const GpuTreeState* __restrict__ state,
    const int                        level,
    const int                        useQuad)
{
    const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (state->status[3] != 0) {
        return;
    }
    const int lCnt = state->levelCount[level];
    if (tid >= lCnt) {
        return;
    }
    nb_gpu_flatten_cell(bodyPos4, bodyEps2Idx, cells, flatNodes, flatQuads, dfsBodyOrder,
                        state->levelStart[level] + tid, level, useQuad);
}

extern "C" __global__ __launch_bounds__(256)
void nbTreeTopDownFlattenRange(
    const double4*      __restrict__ bodyPos4,
    const int*          __restrict__ bodyEps2Idx,
    GpuTreeCell*        __restrict__ cells,
    OclFlatNode*        __restrict__ flatNodes,
    OclFlatQuad*        __restrict__ flatQuads,
    int*                __restrict__ dfsBodyOrder,
    const GpuTreeState* __restrict__ state,
    const int                        dLow,
    const int                        dHigh,
    const int                        useQuad)
{
    if (state->status[3] != 0) {
        return;
    }
    const int lid = (int)threadIdx.x;
    for (int d = dLow; d <= dHigh; ++d) {
        const int lStart = state->levelStart[d];
        const int lCnt   = state->levelCount[d];
        for (int tid = lid; tid < lCnt; tid += 256) {
            nb_gpu_flatten_cell(bodyPos4, bodyEps2Idx, cells, flatNodes, flatQuads, dfsBodyOrder,
                                lStart + tid, d, useQuad);
        }
        __syncthreads();
    }
}
