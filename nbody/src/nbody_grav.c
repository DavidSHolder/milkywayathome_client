/*
 *  Copyright (c) 1993, 2001 Joshua E. Barnes, Honolulu, HI.
 *  Copyright (c) 2010-2011 Rensselaer Polytechnic Institute
 *  Copyright (c) 2010-2011 Matthew Arsenault
 *
 *  This file is part of Milkway@Home.
 *
 *  Milkway@Home is free software: you may copy, redistribute and/or modify it
 *  under the terms of the GNU General Public License as published by the
 *  Free Software Foundation, either version 3 of the License, or (at your
 *  option) any later version.
 *
 *  This file is distributed in the hope that it will be useful, but
 *  WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 *  General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "nbody_priv.h"
#include "nbody_util.h"
#include "nbody_grav.h"
#include "milkyway_util.h"

#ifdef _OPENMP
  #include <omp.h>
#endif /* _OPENMP */

#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <inttypes.h>
#include <string.h>
#if defined(__linux__)
  #include <sys/mman.h>
#endif
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
  #include "nbody_grav_ocl.h"
  #include "nbody_grav_kernel_src.h" /* CMake-generated header defining g_nbOclKernelSrc */
#endif
#ifdef _MSC_VER
  #include <malloc.h>
#endif

#if DOUBLEPREC && (defined(__AVX2__) || (defined(__GNUC__) && defined(__x86_64__)))
  #define NB_HAVE_AVX2_KERNEL 1
  #if defined(__GNUC__) && !defined(__AVX2__)
    #define NB_AVX2_FUNC static __attribute__((noinline, target("avx2,no-fma")))
  #else
    #define NB_AVX2_FUNC static inline
  #endif
  #if defined(__GNUC__) && defined(__x86_64__)
    #define NB_HAVE_AVX512_KERNEL 1
    #define NB_AVX512_FUNC static __attribute__((noinline, target("avx512f,no-fma")))
  #else
    #define NB_HAVE_AVX512_KERNEL 0
  #endif
  #include <immintrin.h>
  static inline double nb_sqrt_ieee(double x)
  {
      return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)));
  }
  #ifdef _MSC_VER
    #include <intrin.h>
    #define NB_ALIGN16 __declspec(align(16))
    #define NB_ALIGN32 __declspec(align(32))
    #define NB_ALIGN64 __declspec(align(64))
    static inline void nb_cpuid(int regs[4], int leaf, int subleaf)
    {
        __cpuidex(regs, leaf, subleaf);
    }
    static inline uint64_t nb_xgetbv(unsigned int xcr)
    {
        return _xgetbv(xcr);
    }
  #else
    #include <cpuid.h>
    #define NB_ALIGN16 __attribute__((aligned(16)))
    #define NB_ALIGN32 __attribute__((aligned(32)))
    #define NB_ALIGN64 __attribute__((aligned(64)))
    static inline void nb_cpuid(int regs[4], int leaf, int subleaf)
    {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        __cpuid_count((unsigned int) leaf, (unsigned int) subleaf, eax, ebx, ecx, edx);
        regs[0] = (int) eax;
        regs[1] = (int) ebx;
        regs[2] = (int) ecx;
        regs[3] = (int) edx;
    }
    static inline uint64_t nb_xgetbv(unsigned int xcr)
    {
        unsigned int eax = 0, edx = 0;
        __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(xcr));
        return ((uint64_t) edx << 32) | (uint64_t) eax;
    }
  #endif

  typedef enum
  {
      NB_SIMD_SCALAR = 0,
      NB_SIMD_SSE2   = 1,
      NB_SIMD_AVX2   = 2,
      NB_SIMD_AVX512 = 3
  } NbCpuSimdMode;

  typedef struct
  {
      int           initialized;
      int           hasAvx2;
      int           hasAvx512;
      int           isHybrid;
      int           isSkylakeX;        /* Family 6, Model 0x55 (SKX/CLX): avoid brief AVX-512 setup downclock */
      int           ecoreSimdOverride; /* -1 = auto, or NbCpuSimdMode */
      NbCpuSimdMode activeMode;
  } NbCpuSimdCaps;

  static NbCpuSimdCaps g_cpuSimdCaps = { 0, 0, 0, 0, 0, -1, NB_SIMD_SCALAR };

  static const char* nbCpuSimdModeName(NbCpuSimdMode m)
  {
      switch (m)
      {
          case NB_SIMD_AVX512: return "avx512";
          case NB_SIMD_AVX2:   return "avx2";
          case NB_SIMD_SSE2:   return "sse2";
          case NB_SIMD_SCALAR:
          default:             return "scalar";
      }
  }

  static const NbCpuSimdCaps* nbGetCpuSimdCaps(void)
  {
      if (mw_unlikely(!g_cpuSimdCaps.initialized))
      {
          int regs[4] = { 0, 0, 0, 0 };
          nb_cpuid(regs, 0, 0);
          const int maxLeaf = regs[0];

          int osXsave = 0;
          if (maxLeaf >= 1)
          {
              nb_cpuid(regs, 1, 0);
              /* CPUID.01H:ECX[bit 27] = OSXSAVE */
              osXsave = ((regs[2] & (1 << 27)) != 0);
              /* Check Intel Family 6, Model 0x55 (Skylake-X / Cascade Lake) */
              unsigned int eax1   = (unsigned int) regs[0];
              unsigned int fam    = (eax1 >> 8) & 0xFu;
              unsigned int extFam = (eax1 >> 20) & 0xFFu;
              unsigned int mod    = (eax1 >> 4) & 0xFu;
              unsigned int extMod = (eax1 >> 16) & 0xFu;
              unsigned int dispFam = (fam == 0xFu) ? (fam + extFam) : fam;
              unsigned int dispMod = (fam == 0x6u || fam == 0xFu) ? ((extMod << 4) | mod) : mod;
              g_cpuSimdCaps.isSkylakeX = (dispFam == 0x6u && dispMod == 0x55u) ? 1 : 0;
          }

          uint64_t xcr0 = 0;
          if (osXsave)
          {
              xcr0 = nb_xgetbv(0u);
          }
          /* XCR0[1:2] = XMM + YMM state; XCR0[5:7] = opmask + ZMM_Hi256 + Hi16_ZMM */
          const int osAvxOk    = ((xcr0 & 0x6ULL) == 0x6ULL);
          const int osAvx512Ok = ((xcr0 & 0xE6ULL) == 0xE6ULL);

          if (maxLeaf >= 7)
          {
              nb_cpuid(regs, 7, 0);
              /* EBX[bit 5] = AVX2, EBX[bit 16] = AVX512F, EDX[bit 15] = Hybrid */
              g_cpuSimdCaps.hasAvx2   = osAvxOk && ((regs[1] & (1 << 5)) != 0);
              g_cpuSimdCaps.hasAvx512 = NB_HAVE_AVX512_KERNEL && osAvx512Ok && ((regs[1] & (1 << 16)) != 0);
              g_cpuSimdCaps.isHybrid  = (maxLeaf >= 0x1A) && ((regs[3] & (1 << 15)) != 0);
          }

          if (g_cpuSimdCaps.hasAvx512)
              g_cpuSimdCaps.activeMode = NB_SIMD_AVX512;
          else if (g_cpuSimdCaps.hasAvx2)
              g_cpuSimdCaps.activeMode = NB_SIMD_AVX2;
          else
              g_cpuSimdCaps.activeMode = NB_SIMD_SSE2;

          const char* envSimd = getenv("NBODY_CPU_SIMD");
          if (envSimd && envSimd[0] != '\0')
          {
              if (strcmp(envSimd, "scalar") == 0)
                  g_cpuSimdCaps.activeMode = NB_SIMD_SCALAR;
              else if (strcmp(envSimd, "sse2") == 0)
                  g_cpuSimdCaps.activeMode = NB_SIMD_SSE2;
              else if (strcmp(envSimd, "avx2") == 0 && g_cpuSimdCaps.hasAvx2)
                  g_cpuSimdCaps.activeMode = NB_SIMD_AVX2;
              else if (strcmp(envSimd, "avx512") == 0 && g_cpuSimdCaps.hasAvx512)
                  g_cpuSimdCaps.activeMode = NB_SIMD_AVX512;
          }

          g_cpuSimdCaps.ecoreSimdOverride = -1;
          const char* envEcore = getenv("NBODY_ECORE_SIMD");
          if (envEcore && envEcore[0] != '\0')
          {
              if (strcmp(envEcore, "scalar") == 0)
                  g_cpuSimdCaps.ecoreSimdOverride = (int) NB_SIMD_SCALAR;
              else if (strcmp(envEcore, "sse2") == 0)
                  g_cpuSimdCaps.ecoreSimdOverride = (int) NB_SIMD_SSE2;
              else if (strcmp(envEcore, "avx2") == 0 && g_cpuSimdCaps.hasAvx2)
                  g_cpuSimdCaps.ecoreSimdOverride = (int) NB_SIMD_AVX2;
          }

          fprintf(stderr,
                  "[nbody_simd] Detected: AVX512=%d AVX2=%d Hybrid=%d | Active CPU path: %s\n",
                  g_cpuSimdCaps.hasAvx512,
                  g_cpuSimdCaps.hasAvx2,
                  g_cpuSimdCaps.isHybrid,
                  nbCpuSimdModeName(g_cpuSimdCaps.activeMode));

          g_cpuSimdCaps.initialized = 1;
      }
      return &g_cpuSimdCaps;
  }

  static inline NbCpuSimdMode nbResolveChunkSimdMode(NbCpuSimdMode baseMode)
  {
      const NbCpuSimdCaps* caps = nbGetCpuSimdCaps();
      if (!caps->isHybrid || baseMode == NB_SIMD_SCALAR)
          return baseMode;

      {
          int regs[4] = { 0, 0, 0, 0 };
          nb_cpuid(regs, 0x1A, 0);
          /* EAX[31:24]: 0x20 = Intel Atom (E-core), 0x40 = Intel Core (P-core) */
          const unsigned int coreType = ((unsigned int) regs[0] >> 24) & 0xFFu;
          if (coreType != 0x20u)
              return baseMode;

          if (caps->ecoreSimdOverride >= 0)
          {
              NbCpuSimdMode ov = (NbCpuSimdMode) caps->ecoreSimdOverride;
              return (ov < baseMode) ? ov : baseMode;
          }

          /*
           * EAX[23:0] = Native Model ID:
           *   0x01 = Gracemont (12th-14th Gen), 0x02 = Crestmont -> scalar
           *   >= 0x03 = Skymont (Arrow/Lunar Lake, 4x128b FP + halved div/sqrt) -> SSE2
           */
          const unsigned int nativeModel = ((unsigned int) regs[0]) & 0xFFFFFFu;
          if (nativeModel >= 0x03u && baseMode >= NB_SIMD_SSE2)
              return NB_SIMD_SSE2;
          return NB_SIMD_SCALAR;
      }
  }
#elif DOUBLEPREC && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
  #include <emmintrin.h>
  static inline double nb_sqrt_ieee(double x)
  {
      return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)));
  }
#else
  static inline real nb_sqrt_ieee(real x)
  {
      return mw_sqrt(x);
  }
#endif

#ifndef NB_HAVE_AVX2_KERNEL
  #define NB_HAVE_AVX2_KERNEL 0
#endif
#ifndef NB_HAVE_AVX512_KERNEL
  #define NB_HAVE_AVX512_KERNEL 0
#endif

int nbCpuUseAvx2(void)
{
#if NB_HAVE_AVX2_KERNEL
    const NbCpuSimdCaps* caps = nbGetCpuSimdCaps();
    return (caps->hasAvx2 && caps->activeMode >= NB_SIMD_AVX2);
#else
    return 0;
#endif
}

int nbCpuUseAvx512ForSetup(void)
{
#if NB_HAVE_AVX512_KERNEL
    const NbCpuSimdCaps* caps = nbGetCpuSimdCaps();
    if (!caps->hasAvx512 || caps->activeMode < NB_SIMD_AVX512)
        return 0;
    const char* envOv = getenv("NBODY_SETUP_AVX512");
    if (envOv && envOv[0] != '\0')
        return (strcmp(envOv, "0") != 0);
    return caps->isSkylakeX ? 0 : 1;
#else
    return 0;
#endif
}

/*
 * Compact 64-byte (1 cache line) DFS-flattened octree node for v1.97.
 * For bodies, rcrit2 is set to -1.0 so (drSq >= node->rcrit2) is always true,
 * and eps2Idx >= 0 holds body->eps2Index. For internal cells, eps2Idx = -1.
 */
typedef struct
{
    real x;
    real y;
    real z;
    real mass;
    real rcrit2;      /* -1.0 for leaf bodies; Rcrit2(cell) for internal cells */
    int32_t nextIdx;  /* index of Next(q) in flat array (nNodes if NULL) */
    int32_t quadIdx;  /* index into FlatQuad array if cell has quad, else -1 */
    int32_t bodyIdx;  /* index in st->bodytab for leaf bodies, else -1 */
    int32_t eps2Idx;  /* -1 for internal cells; body->eps2Index (>= 0) for bodies */
    int32_t pad0;
    int32_t pad1;
} FlatNode;

/* Compact 48-byte symmetric quadrupole tensor (touched only for accepted cells) */
typedef struct
{
    real xx, xy, xz;
    real yy, yz, zz;
} FlatQuad;

#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
_Static_assert(sizeof(real) == sizeof(double), "OpenCL kernel requires FP64 real == double");
_Static_assert(sizeof(int) == sizeof(int32_t), "OpenCL int32_t <-> int ABI mismatch");

_Static_assert(sizeof(FlatNode) == 64,                 "FlatNode must be 64 bytes");
_Static_assert(offsetof(FlatNode, x)       == 0,       "FlatNode.x offset mismatch");
_Static_assert(offsetof(FlatNode, y)       == 8,       "FlatNode.y offset mismatch");
_Static_assert(offsetof(FlatNode, z)       == 16,      "FlatNode.z offset mismatch");
_Static_assert(offsetof(FlatNode, mass)    == 24,      "FlatNode.mass offset mismatch");
_Static_assert(offsetof(FlatNode, rcrit2)  == 32,      "FlatNode.rcrit2 offset mismatch");
_Static_assert(offsetof(FlatNode, nextIdx) == 40,      "FlatNode.nextIdx offset mismatch");
_Static_assert(offsetof(FlatNode, quadIdx) == 44,      "FlatNode.quadIdx offset mismatch");
_Static_assert(offsetof(FlatNode, bodyIdx) == 48,      "FlatNode.bodyIdx offset mismatch");
_Static_assert(offsetof(FlatNode, eps2Idx) == 52,      "FlatNode.eps2Idx offset mismatch");
_Static_assert(offsetof(FlatNode, pad0)    == 56,      "FlatNode.pad0 offset mismatch");
_Static_assert(offsetof(FlatNode, pad1)    == 60,      "FlatNode.pad1 offset mismatch");

_Static_assert(sizeof(FlatQuad) == 48,                 "FlatQuad must be 48 bytes");
_Static_assert(offsetof(FlatQuad, xx)      == 0,       "FlatQuad.xx offset mismatch");
_Static_assert(offsetof(FlatQuad, xy)      == 8,       "FlatQuad.xy offset mismatch");
_Static_assert(offsetof(FlatQuad, xz)      == 16,      "FlatQuad.xz offset mismatch");
_Static_assert(offsetof(FlatQuad, yy)      == 24,      "FlatQuad.yy offset mismatch");
_Static_assert(offsetof(FlatQuad, yz)      == 32,      "FlatQuad.yz offset mismatch");
_Static_assert(offsetof(FlatQuad, zz)      == 40,      "FlatQuad.zz offset mismatch");
#endif

typedef struct
{
    FlatNode* nodes;
    FlatQuad* quads;
    int32_t*    dfsBodyOrder;
    const Body* lastBodytab;
    int32_t     nNodes;
    int32_t     capNodes;
    int32_t     nQuads;
    int32_t     capQuads;
    int32_t     nDfsBodies;
    int32_t     capDfsBodies;
} FlatTreeBuf;

static FlatTreeBuf g_flatTree = { NULL, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0 };

static void* nbAllocAligned64(size_t bytes)
{
#ifdef _MSC_VER
    return _aligned_malloc(bytes, 64);
#elif defined(__MINGW32__) || defined(__MINGW64__)
    return __mingw_aligned_malloc(bytes, 64);
#else
    void* ptr = NULL;
  #if defined(__linux__)
    const size_t align = (bytes >= (2u << 20)) ? (2u << 20) : 64u;
    if (posix_memalign(&ptr, align, bytes) != 0)
        return NULL;
    #ifdef MADV_HUGEPAGE
    if (bytes >= (2u << 20))
        (void) madvise(ptr, bytes, MADV_HUGEPAGE);
    #endif
  #else
    if (posix_memalign(&ptr, 64, bytes) != 0)
        return NULL;
  #endif
    return ptr;
#endif
}

static void nbFreeAligned64(void* ptr)
{
    if (!ptr)
        return;
#ifdef _MSC_VER
    _aligned_free(ptr);
#elif defined(__MINGW32__) || defined(__MINGW64__)
    __mingw_aligned_free(ptr);
#else
    free(ptr);
#endif
}

void nbResetFlatTree(void)
{
    nbFreeAligned64(g_flatTree.nodes);
    nbFreeAligned64(g_flatTree.quads);
    nbFreeAligned64(g_flatTree.dfsBodyOrder);
    g_flatTree.nodes = NULL;
    g_flatTree.quads = NULL;
    g_flatTree.dfsBodyOrder = NULL;
    g_flatTree.lastBodytab = NULL;
    g_flatTree.nNodes = 0;
    g_flatTree.nQuads = 0;
    g_flatTree.nDfsBodies = 0;
    g_flatTree.capNodes = 0;
    g_flatTree.capQuads = 0;
    g_flatTree.capDfsBodies = 0;
}

static void nbEnsureFlatTreeCapacity(int32_t needNodes, int32_t needQuads, int32_t needBodies,
                                     int32_t preserveNodes, int32_t preserveQuads, int32_t preserveBodies)
{
    if (needNodes > g_flatTree.capNodes)
    {
        int32_t newCap = g_flatTree.capNodes ? g_flatTree.capNodes : 65536;
        FlatNode* newNodes;
        while (newCap < needNodes)
            newCap *= 2;
        newNodes = (FlatNode*) nbAllocAligned64((size_t) newCap * sizeof(FlatNode));
        if (!newNodes)
            mw_fail("Failed to allocate FlatNode buffer (%d nodes)\n", newCap);
        if (preserveNodes > 0 && g_flatTree.nodes)
            memcpy(newNodes, g_flatTree.nodes, (size_t) preserveNodes * sizeof(FlatNode));
        nbFreeAligned64(g_flatTree.nodes);
        g_flatTree.nodes = newNodes;
        g_flatTree.capNodes = newCap;
    }

    if (needQuads > g_flatTree.capQuads)
    {
        int32_t newCap = g_flatTree.capQuads ? g_flatTree.capQuads : 32768;
        FlatQuad* newQuads;
        while (newCap < needQuads)
            newCap *= 2;
        newQuads = (FlatQuad*) nbAllocAligned64((size_t) newCap * sizeof(FlatQuad));
        if (!newQuads)
            mw_fail("Failed to allocate FlatQuad buffer (%d quads)\n", newCap);
        if (preserveQuads > 0 && g_flatTree.quads)
            memcpy(newQuads, g_flatTree.quads, (size_t) preserveQuads * sizeof(FlatQuad));
        nbFreeAligned64(g_flatTree.quads);
        g_flatTree.quads = newQuads;
        g_flatTree.capQuads = newCap;
    }

    if (needBodies > g_flatTree.capDfsBodies)
    {
        int32_t newCap = g_flatTree.capDfsBodies ? g_flatTree.capDfsBodies : 65536;
        int32_t* newBodies;
        while (newCap < needBodies)
            newCap *= 2;
        newBodies = (int32_t*) nbAllocAligned64((size_t) newCap * sizeof(int32_t));
        if (!newBodies)
            mw_fail("Failed to allocate dfsBodyOrder buffer (%d bodies)\n", newCap);
        if (preserveBodies > 0 && g_flatTree.dfsBodyOrder)
            memcpy(newBodies, g_flatTree.dfsBodyOrder, (size_t) preserveBodies * sizeof(int32_t));
        nbFreeAligned64(g_flatTree.dfsBodyOrder);
        g_flatTree.dfsBodyOrder = newBodies;
        g_flatTree.capDfsBodies = newCap;
    }
}

typedef struct
{
    FlatNode* RESTRICT nodes;
    FlatQuad* RESTRICT quads;
    int32_t*  RESTRICT dfsBodyOrder;
    const Body* RESTRICT bodyBase;
    int32_t nNodes;
    int32_t nQuads;
    int32_t nDfsBodies;
    int32_t nbody;
    mwbool useQuad;
} FlattenCtx;

static int32_t nbFlattenCellCompact(int32_t pIdx,
                                    const NBCompactCell* RESTRICT cells,
                                    const real* RESTRICT rcrit2,
                                    FlattenCtx* fc)
{
    const mwbool useQuad = fc->useQuad;

    if (mw_unlikely(fc->nNodes >= g_flatTree.capNodes || (useQuad && fc->nQuads >= g_flatTree.capQuads)))
    {
        nbEnsureFlatTreeCapacity(fc->nNodes + 4096,
                                 useQuad ? (fc->nQuads + 4096) : 0,
                                 fc->nbody,
                                 fc->nNodes, fc->nQuads, fc->nDfsBodies);
        fc->nodes = g_flatTree.nodes;
        fc->quads = g_flatTree.quads;
        fc->dfsBodyOrder = g_flatTree.dfsBodyOrder;
    }

    const NBCompactCell* p = &cells[pIdx];
    const int32_t myIdx = fc->nNodes++;
    const int32_t myQuadIdx = useQuad ? fc->nQuads++ : -1;
    const real px = p->x;
    const real py = p->y;
    const real pz = p->z;
    FlatNode* fn = &fc->nodes[myIdx];

    fn->x = px;
    fn->y = py;
    fn->z = pz;
    fn->mass = p->mass;
    fn->bodyIdx = -1;
    fn->eps2Idx = -1;
    fn->quadIdx = myQuadIdx;
    fn->pad0 = 0;
    fn->pad1 = 0;

    int32_t desc[NSUB];
    unsigned int ndesc = 0;
    for (unsigned int i = 0; i < NSUB; ++i)
    {
        const int32_t child = p->subp[i];
        if (child != 0)
        {
            desc[ndesc++] = child;
        }
    }

    if (mw_unlikely(ndesc == 0))
    {
        fn->rcrit2 = (real) -1.0;
        fn->nextIdx = fc->nNodes;
        if (useQuad)
        {
            FlatQuad* fq = &fc->quads[myQuadIdx];
            fq->xx = 0.0; fq->xy = 0.0; fq->xz = 0.0;
            fq->yy = 0.0; fq->yz = 0.0; fq->zz = 0.0;
        }
        return myQuadIdx;
    }

    fn->rcrit2 = rcrit2[pIdx];
    fn->nextIdx = -1;

    FlatQuad pQuad = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };

    for (unsigned int i = 0; i < ndesc; ++i)
    {
        const int32_t child = desc[i];
        if (child > 0)
        {
            const int32_t childQuadIdx = nbFlattenCellCompact(child, cells, rcrit2, fc);
            if (useQuad)
            {
                const NBCompactCell* q = &cells[child];
                const real drx = q->x - px;
                const real dry = q->y - py;
                const real drz = q->z - pz;
                const real drsq = drx * drx + dry * dry + drz * drz;
                const real m = q->mass;
                const FlatQuad* cq = &fc->quads[childQuadIdx];

                real qxx = m * (3.0 * (drx * drx) - drsq) + cq->xx;
                real qxy = m * (3.0 * (drx * dry))        + cq->xy;
                real qxz = m * (3.0 * (drx * drz))        + cq->xz;
                real qyy = m * (3.0 * (dry * dry) - drsq) + cq->yy;
                real qyz = m * (3.0 * (dry * drz))        + cq->yz;
                real qzz = m * (3.0 * (drz * drz) - drsq) + cq->zz;

                pQuad.xx += qxx;
                pQuad.xy += qxy;
                pQuad.xz += qxz;
                pQuad.yy += qyy;
                pQuad.yz += qyz;
                pQuad.zz += qzz;
            }
        }
        else
        {
            if (mw_unlikely(fc->nNodes >= g_flatTree.capNodes))
            {
                nbEnsureFlatTreeCapacity(fc->nNodes + 4096,
                                         useQuad ? (fc->nQuads + 4096) : 0,
                                         fc->nbody,
                                         fc->nNodes, fc->nQuads, fc->nDfsBodies);
                fc->nodes = g_flatTree.nodes;
                fc->quads = g_flatTree.quads;
                fc->dfsBodyOrder = g_flatTree.dfsBodyOrder;
            }

            const int32_t bIdx = -(child + 1);
            const Body* bp = &fc->bodyBase[bIdx];
            const int32_t bNodeIdx = fc->nNodes++;
            FlatNode* bfn = &fc->nodes[bNodeIdx];
            const mwvector qPos = Pos(bp);
            const real m = Mass(bp);

            bfn->x = X(qPos);
            bfn->y = Y(qPos);
            bfn->z = Z(qPos);
            bfn->mass = m;
            bfn->rcrit2 = -1.0;
            bfn->nextIdx = bNodeIdx + 1;
            bfn->quadIdx = -1;
            bfn->bodyIdx = bIdx;
            bfn->eps2Idx = (int32_t) bp->eps2Index;
            bfn->pad0 = 0;
            bfn->pad1 = 0;
            if (mw_likely(fc->nDfsBodies < g_flatTree.capDfsBodies))
            {
                fc->dfsBodyOrder[fc->nDfsBodies++] = bIdx;
            }

            if (useQuad)
            {
                const real drx = X(qPos) - px;
                const real dry = Y(qPos) - py;
                const real drz = Z(qPos) - pz;
                const real drsq = drx * drx + dry * dry + drz * drz;

                pQuad.xx += m * (3.0 * (drx * drx) - drsq);
                pQuad.xy += m * (3.0 * (drx * dry));
                pQuad.xz += m * (3.0 * (drx * drz));
                pQuad.yy += m * (3.0 * (dry * dry) - drsq);
                pQuad.yz += m * (3.0 * (dry * drz));
                pQuad.zz += m * (3.0 * (drz * drz) - drsq);
            }
        }
    }

    fc->nodes[myIdx].nextIdx = fc->nNodes;
    if (useQuad)
    {
        fc->quads[myQuadIdx] = pQuad;
    }
    return myQuadIdx;
}

static void nbBuildFlatTreeAndQuadCompact(const NBodyCtx* ctx, const NBodyState* st)
{
    const real* rcrit2 = NULL;
    int32_t nCells = 0;
    const NBCompactCell* cells = nbGetCompactCells(&rcrit2, &nCells);
    const mwbool useQuad = ctx->useQuad;

    if (!cells || nCells < 1)
    {
        g_flatTree.nNodes = 0;
        g_flatTree.nQuads = 0;
        g_flatTree.nDfsBodies = 0;
        return;
    }

    {
        const int32_t estNodes = (int32_t) st->nbody + nCells + 64;
        nbEnsureFlatTreeCapacity(estNodes, useQuad ? (nCells + 64) : 0, (int32_t) st->nbody, 0, 0, 0);
    }

    FlattenCtx fc;
    fc.nodes = g_flatTree.nodes;
    fc.quads = g_flatTree.quads;
    fc.dfsBodyOrder = g_flatTree.dfsBodyOrder;
    fc.bodyBase = st->bodytab;
    fc.nNodes = 0;
    fc.nQuads = 0;
    fc.nDfsBodies = 0;
    fc.nbody = (int32_t) st->nbody;
    fc.useQuad = useQuad;

    nbFlattenCellCompact(1, cells, rcrit2, &fc);

    g_flatTree.nNodes = fc.nNodes;
    g_flatTree.nQuads = fc.nQuads;
    g_flatTree.nDfsBodies = fc.nDfsBodies;
}

/*
 * nbodyGravity: Walk the flattened DFS tree to do force calculations.
 * Preserves exact v1.97 generalized eps2 softening matrix and DFS order.
 */
static inline mwvector nbGravity(const NBodyCtx* ctx, NBodyState* st, const Body* p)
{
    mwbool skipSelf = FALSE;

    const real px = X(Pos(p));
    const real py = Y(Pos(p));
    const real pz = Z(Pos(p));

    real ax = 0.0;
    real ay = 0.0;
    real az = 0.0;

    const real* RESTRICT eps2_array = ctx->eps2;
    const int eps2_size = (int) ctx->eps2_size;
    const real eps2_min = ctx->eps2_min;
    const int p_index = p->eps2Index;
    const mwbool useQuad = ctx->useQuad;
    const int32_t selfIdx = (int32_t) (p - st->bodytab);

    const FlatNode* RESTRICT nodes = g_flatTree.nodes;
    const FlatQuad* RESTRICT quads = g_flatTree.quads;
    const int32_t nNodes = g_flatTree.nNodes;
    int32_t idx = 0;

    while (idx < nNodes)
    {
        const FlatNode* q = &nodes[idx];
        const real dx = q->x - px;
        const real dy = q->y - py;
        const real dz = q->z - pz;
        real drSq = (dx * dx + dy * dy) + dz * dz;

        if (drSq >= q->rcrit2) /* body (rcrit2 = -1.0) or far-enough cell */
        {
            if (mw_likely(q->bodyIdx != selfIdx)) /* self-interaction? */
            {
                real drab, phii, mor3;

                /* Compute gravity */
                if (q->eps2Idx < 0)
                {
                    drSq += eps2_min;
                }
                else
                {
                    drSq += eps2_array[q->eps2Idx * eps2_size + p_index];
                }
                drab = nb_sqrt_ieee(drSq);
                phii = q->mass / drab;
                mor3 = phii / drSq;

                ax += mor3 * dx;
                ay += mor3 * dy;
                az += mor3 * dz;

                if (useQuad && q->quadIdx >= 0) /* if cell, add quad term */
                {
                    const FlatQuad* fq = &quads[q->quadIdx];
                    real dr5inv, drQdr, phiQ;
                    const real qxx = fq->xx;
                    const real qxy = fq->xy;
                    const real qxz = fq->xz;
                    const real qyy = fq->yy;
                    const real qyz = fq->yz;
                    const real qzz = fq->zz;

                    /* form Q * dr */
                    const real qdrx = qxx * dx + qxy * dy + qxz * dz;
                    const real qdry = qxy * dx + qyy * dy + qyz * dz;
                    const real qdrz = qxz * dx + qyz * dy + qzz * dz;

                    /* form dr * Q * dr */
                    drQdr = qdrx * dx + qdry * dy + qdrz * dz;

                    dr5inv = 1.0 / (sqr(drSq) * drab); /* form dr^-5 */

                    /* get quad. part of phi */
                    phiQ = 2.5 * (dr5inv * drQdr) / drSq;

                    ax += phiQ * dx;
                    ay += phiQ * dy;
                    az += phiQ * dz;

                    /* acceleration */
                    ax -= dr5inv * qdrx;
                    ay -= dr5inv * qdry;
                    az -= dr5inv * qdrz;
                }
            }
            else
            {
                skipSelf = TRUE; /* Encountered self */
            }

            idx = q->nextIdx; /* Follow next link */
        }
        else
        {
            ++idx; /* Follow to first child (More(q)) */
        }
    }

    if (!skipSelf)
    {
        /* If a body does not encounter itself in its traversal of the
         * tree, it is "tree incest" */

        nbReportTreeIncest(ctx, st);
    }

    {
        mwvector acc0 = ZERO_VECTOR;
        X(acc0) = ax;
        Y(acc0) = ay;
        Z(acc0) = az;
        return acc0;
    }
}

#if NB_HAVE_AVX2_KERNEL
static const NB_ALIGN16 uint64_t g_sse2MaskTable[4][2] = {
    { 0ULL,  0ULL  },
    { ~0ULL, 0ULL  },
    { 0ULL,  ~0ULL },
    { ~0ULL, ~0ULL }
};

static inline __m128d nb_sse2_select(__m128d a, __m128d b, __m128d mask)
{
    return _mm_or_pd(_mm_and_pd(mask, b), _mm_andnot_pd(mask, a));
}

/*
 * Gather-free 2-bodies-vs-1-node baseline SSE2 packet walk over the flattened DFS tree
 * for v1.97 (generalized eps2 softening matrix + eps2_min for cells).
 * Targets pre-AVX2 x86-64 CPUs. Strictly non-FMA and bit-identical to scalar nbGravity.
 */
#if defined(__GNUC__)
static __attribute__((noinline)) void nbGravity2(const NBodyCtx* ctx,
#else
static void nbGravity2(const NBodyCtx* ctx,
#endif
                       NBodyState* st,
                       const Body* p0,
                       const Body* p1,
                       int32_t i0,
                       int32_t i1,
                       mwvector outAcc[2])
{
    const __m128d vpx = _mm_set_pd(X(Pos(p1)), X(Pos(p0)));
    const __m128d vpy = _mm_set_pd(Y(Pos(p1)), Y(Pos(p0)));
    const __m128d vpz = _mm_set_pd(Z(Pos(p1)), Z(Pos(p0)));

    __m128d vax = _mm_setzero_pd();
    __m128d vay = _mm_setzero_pd();
    __m128d vaz = _mm_setzero_pd();

    const real* RESTRICT eps2_array = ctx->eps2;
    const int eps2_size = (int) ctx->eps2_size;
    const __m128d vepsCell = _mm_set1_pd(ctx->eps2_min);
    const int pi0 = p0->eps2Index;
    const int pi1 = p1->eps2Index;
    const int sameEpsIdx = (pi0 == pi1);

    const __m128d vone = _mm_set1_pd(1.0);
    const __m128d v2p5 = _mm_set1_pd(2.5);
    const mwbool useQuad = ctx->useQuad;

    const FlatNode* RESTRICT nodes = g_flatTree.nodes;
    const FlatQuad* RESTRICT quads = g_flatTree.quads;
    const int32_t nNodes = g_flatTree.nNodes;

    int32_t stackSkip[128];
    int stackMask[128];
    int top = 0;

    int32_t idx = 0;
    int activeMask = 0x3;
    int skipSelfMask = 0;

    while (idx < nNodes)
    {
        while (top > 0 && idx >= stackSkip[top - 1])
        {
            activeMask = stackMask[--top];
        }

        const FlatNode* q = &nodes[idx];
        const __m128d vdx = _mm_sub_pd(_mm_set1_pd(q->x), vpx);
        const __m128d vdy = _mm_sub_pd(_mm_set1_pd(q->y), vpy);
        const __m128d vdz = _mm_sub_pd(_mm_set1_pd(q->z), vpz);
        const __m128d vdrSq = _mm_add_pd(
            _mm_add_pd(_mm_mul_pd(vdx, vdx), _mm_mul_pd(vdy, vdy)),
            _mm_mul_pd(vdz, vdz));

        if (q->eps2Idx >= 0) /* leaf body */
        {
            const int32_t bIdx = q->bodyIdx;
            int selfMask = 0;
            if (mw_unlikely(bIdx == i0)) selfMask |= 1;
            if (mw_unlikely(bIdx == i1)) selfMask |= 2;

            skipSelfMask |= (activeMask & selfMask);
            const int evalMask = activeMask & ~selfMask;
            if (mw_likely(evalMask != 0))
            {
                const __m128d vmask = _mm_load_pd((const double*) g_sse2MaskTable[evalMask]);
                const real* qrow = &eps2_array[q->eps2Idx * eps2_size];
                const __m128d veps = sameEpsIdx
                    ? _mm_set1_pd(qrow[pi0])
                    : _mm_set_pd(qrow[pi1], qrow[pi0]);
                const __m128d vdrSqSoft = nb_sse2_select(vone, _mm_add_pd(vdrSq, veps), vmask);
                const __m128d vdrab = _mm_sqrt_pd(vdrSqSoft);
                const __m128d vphii = _mm_div_pd(_mm_set1_pd(q->mass), vdrab);
                const __m128d vmor3 = _mm_div_pd(vphii, vdrSqSoft);

                vax = nb_sse2_select(vax, _mm_add_pd(vax, _mm_mul_pd(vmor3, vdx)), vmask);
                vay = nb_sse2_select(vay, _mm_add_pd(vay, _mm_mul_pd(vmor3, vdy)), vmask);
                vaz = nb_sse2_select(vaz, _mm_add_pd(vaz, _mm_mul_pd(vmor3, vdz)), vmask);
            }

            ++idx;
        }
        else /* internal cell */
        {
            const __m128d vrcrit2 = _mm_set1_pd(q->rcrit2);
            const int geMask = _mm_movemask_pd(_mm_cmpge_pd(vdrSq, vrcrit2));
            const int acceptMask = activeMask & geMask;
            const int descendMask = activeMask & ~geMask;

            if (acceptMask != 0)
            {
                const __m128d vmask = _mm_load_pd((const double*) g_sse2MaskTable[acceptMask]);
                const __m128d vdrSqSoft = nb_sse2_select(vone, _mm_add_pd(vdrSq, vepsCell), vmask);
                const __m128d vdrab = _mm_sqrt_pd(vdrSqSoft);
                const __m128d vphii = _mm_div_pd(_mm_set1_pd(q->mass), vdrab);
                const __m128d vmor3 = _mm_div_pd(vphii, vdrSqSoft);

                __m128d nax = _mm_add_pd(vax, _mm_mul_pd(vmor3, vdx));
                __m128d nay = _mm_add_pd(vay, _mm_mul_pd(vmor3, vdy));
                __m128d naz = _mm_add_pd(vaz, _mm_mul_pd(vmor3, vdz));

                if (useQuad && q->quadIdx >= 0)
                {
                    const FlatQuad* fq = &quads[q->quadIdx];
                    const __m128d vqxx = _mm_set1_pd(fq->xx);
                    const __m128d vqxy = _mm_set1_pd(fq->xy);
                    const __m128d vqxz = _mm_set1_pd(fq->xz);
                    const __m128d vqyy = _mm_set1_pd(fq->yy);
                    const __m128d vqyz = _mm_set1_pd(fq->yz);
                    const __m128d vqzz = _mm_set1_pd(fq->zz);

                    const __m128d vqdrx = _mm_add_pd(
                        _mm_add_pd(_mm_mul_pd(vqxx, vdx), _mm_mul_pd(vqxy, vdy)),
                        _mm_mul_pd(vqxz, vdz));
                    const __m128d vqdry = _mm_add_pd(
                        _mm_add_pd(_mm_mul_pd(vqxy, vdx), _mm_mul_pd(vqyy, vdy)),
                        _mm_mul_pd(vqyz, vdz));
                    const __m128d vqdrz = _mm_add_pd(
                        _mm_add_pd(_mm_mul_pd(vqxz, vdx), _mm_mul_pd(vqyz, vdy)),
                        _mm_mul_pd(vqzz, vdz));

                    const __m128d vdrQdr = _mm_add_pd(
                        _mm_add_pd(_mm_mul_pd(vqdrx, vdx), _mm_mul_pd(vqdry, vdy)),
                        _mm_mul_pd(vqdrz, vdz));

                    const __m128d vdr5 = _mm_mul_pd(_mm_mul_pd(vdrSqSoft, vdrSqSoft), vdrab);
                    const __m128d vdr5inv = _mm_div_pd(vone, vdr5);
                    const __m128d vphiQ = _mm_div_pd(
                        _mm_mul_pd(v2p5, _mm_mul_pd(vdr5inv, vdrQdr)),
                        vdrSqSoft);

                    nax = _mm_add_pd(nax, _mm_mul_pd(vphiQ, vdx));
                    nay = _mm_add_pd(nay, _mm_mul_pd(vphiQ, vdy));
                    naz = _mm_add_pd(naz, _mm_mul_pd(vphiQ, vdz));

                    nax = _mm_sub_pd(nax, _mm_mul_pd(vdr5inv, vqdrx));
                    nay = _mm_sub_pd(nay, _mm_mul_pd(vdr5inv, vqdry));
                    naz = _mm_sub_pd(naz, _mm_mul_pd(vdr5inv, vqdrz));
                }

                vax = nb_sse2_select(vax, nax, vmask);
                vay = nb_sse2_select(vay, nay, vmask);
                vaz = nb_sse2_select(vaz, naz, vmask);
            }

            if (descendMask == 0)
            {
                idx = q->nextIdx;
            }
            else if (acceptMask == 0)
            {
                ++idx;
            }
            else
            {
                stackSkip[top] = q->nextIdx;
                stackMask[top] = activeMask;
                ++top;
                activeMask = descendMask;
                ++idx;
            }
        }
    }

    if (mw_unlikely(skipSelfMask != 0x3))
    {
        for (int k = 0; k < 2; ++k)
        {
            if (!(skipSelfMask & (1 << k)))
                nbReportTreeIncest(ctx, st);
        }
    }

    {
        NB_ALIGN16 double axOut[2], ayOut[2], azOut[2];
        _mm_store_pd(axOut, vax);
        _mm_store_pd(ayOut, vay);
        _mm_store_pd(azOut, vaz);
        for (int k = 0; k < 2; ++k)
        {
            outAcc[k].x = axOut[k];
            outAcc[k].y = ayOut[k];
            outAcc[k].z = azOut[k];
            outAcc[k].w = 0.0;
        }
    }
}

static const NB_ALIGN32 uint64_t g_avx2MaskTable[16][4] = {
    { 0ULL,                0ULL,                0ULL,                0ULL                },
    { ~0ULL,               0ULL,                0ULL,                0ULL                },
    { 0ULL,                ~0ULL,               0ULL,                0ULL                },
    { ~0ULL,               ~0ULL,               0ULL,                0ULL                },
    { 0ULL,                0ULL,                ~0ULL,               0ULL                },
    { ~0ULL,               0ULL,                ~0ULL,               0ULL                },
    { 0ULL,                ~0ULL,               ~0ULL,               0ULL                },
    { ~0ULL,               ~0ULL,               ~0ULL,               0ULL                },
    { 0ULL,                0ULL,                0ULL,                ~0ULL               },
    { ~0ULL,               0ULL,                0ULL,                ~0ULL               },
    { 0ULL,                ~0ULL,               0ULL,                ~0ULL               },
    { ~0ULL,               ~0ULL,               0ULL,                ~0ULL               },
    { 0ULL,                0ULL,                ~0ULL,               ~0ULL               },
    { ~0ULL,               0ULL,                ~0ULL,               ~0ULL               },
    { 0ULL,                ~0ULL,               ~0ULL,               ~0ULL               },
    { ~0ULL,               ~0ULL,               ~0ULL,               ~0ULL               }
};

/*
 * Gather-free 4-bodies-vs-1-node AVX2 packet walk over the flattened DFS tree
 * for v1.97 (generalized eps2 softening matrix + eps2_min for cells).
 * Uses only portable non-FMA AVX2 intrinsics and exact original scalar operation
 * & division grouping so every lane is bit-identical to scalar nbGravity.
 */
NB_AVX2_FUNC void nbGravity4(const NBodyCtx* ctx,
                              NBodyState* st,
                              const Body* p0,
                              const Body* p1,
                              const Body* p2,
                              const Body* p3,
                              int32_t i0,
                              int32_t i1,
                              int32_t i2,
                              int32_t i3,
                              mwvector outAcc[4])
{
    const __m256d vpx = _mm256_set_pd(X(Pos(p3)), X(Pos(p2)), X(Pos(p1)), X(Pos(p0)));
    const __m256d vpy = _mm256_set_pd(Y(Pos(p3)), Y(Pos(p2)), Y(Pos(p1)), Y(Pos(p0)));
    const __m256d vpz = _mm256_set_pd(Z(Pos(p3)), Z(Pos(p2)), Z(Pos(p1)), Z(Pos(p0)));

    __m256d vax = _mm256_setzero_pd();
    __m256d vay = _mm256_setzero_pd();
    __m256d vaz = _mm256_setzero_pd();

    const real* RESTRICT eps2_array = ctx->eps2;
    const int eps2_size = (int) ctx->eps2_size;
    const __m256d vepsCell = _mm256_set1_pd(ctx->eps2_min);
    const int pi0 = p0->eps2Index;
    const int pi1 = p1->eps2Index;
    const int pi2 = p2->eps2Index;
    const int pi3 = p3->eps2Index;
    const int sameEpsIdx = (pi0 == pi1 && pi0 == pi2 && pi0 == pi3);

    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d v2p5 = _mm256_set1_pd(2.5);
    const mwbool useQuad = ctx->useQuad;

    const FlatNode* RESTRICT nodes = g_flatTree.nodes;
    const FlatQuad* RESTRICT quads = g_flatTree.quads;
    const int32_t nNodes = g_flatTree.nNodes;

    int32_t stackSkip[128];
    int stackMask[128];
    int top = 0;

    int32_t idx = 0;
    int activeMask = 0xF;
    int skipSelfMask = 0;

    while (idx < nNodes)
    {
        while (top > 0 && idx >= stackSkip[top - 1])
        {
            activeMask = stackMask[--top];
        }

        const FlatNode* q = &nodes[idx];
        const __m256d vdx = _mm256_sub_pd(_mm256_broadcast_sd(&q->x), vpx);
        const __m256d vdy = _mm256_sub_pd(_mm256_broadcast_sd(&q->y), vpy);
        const __m256d vdz = _mm256_sub_pd(_mm256_broadcast_sd(&q->z), vpz);
        const __m256d vdrSq = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vdx, vdx), _mm256_mul_pd(vdy, vdy)),
            _mm256_mul_pd(vdz, vdz));

        if (q->eps2Idx >= 0) /* leaf body */
        {
            const int32_t bIdx = q->bodyIdx;
            int selfMask = 0;
            if (mw_unlikely(bIdx == i0)) selfMask |= 1;
            if (mw_unlikely(bIdx == i1)) selfMask |= 2;
            if (mw_unlikely(bIdx == i2)) selfMask |= 4;
            if (mw_unlikely(bIdx == i3)) selfMask |= 8;

            skipSelfMask |= (activeMask & selfMask);
            const int evalMask = activeMask & ~selfMask;
            if (mw_likely(evalMask != 0))
            {
                const __m256d vmask = _mm256_load_pd((const double*) g_avx2MaskTable[evalMask]);
                const real* qrow = &eps2_array[q->eps2Idx * eps2_size];
                const __m256d veps = sameEpsIdx
                    ? _mm256_broadcast_sd(&qrow[pi0])
                    : _mm256_set_pd(qrow[pi3], qrow[pi2], qrow[pi1], qrow[pi0]);
                const __m256d vdrSqSoft = _mm256_blendv_pd(vone, _mm256_add_pd(vdrSq, veps), vmask);
                const __m256d vdrab = _mm256_sqrt_pd(vdrSqSoft);
                const __m256d vphii = _mm256_div_pd(_mm256_broadcast_sd(&q->mass), vdrab);
                const __m256d vmor3 = _mm256_div_pd(vphii, vdrSqSoft);

                vax = _mm256_blendv_pd(vax, _mm256_add_pd(vax, _mm256_mul_pd(vmor3, vdx)), vmask);
                vay = _mm256_blendv_pd(vay, _mm256_add_pd(vay, _mm256_mul_pd(vmor3, vdy)), vmask);
                vaz = _mm256_blendv_pd(vaz, _mm256_add_pd(vaz, _mm256_mul_pd(vmor3, vdz)), vmask);
            }

            ++idx;
        }
        else /* internal cell */
        {
            const __m256d vrcrit2 = _mm256_broadcast_sd(&q->rcrit2);
            const int geMask = _mm256_movemask_pd(_mm256_cmp_pd(vdrSq, vrcrit2, _CMP_GE_OQ));
            const int acceptMask = activeMask & geMask;
            const int descendMask = activeMask & ~geMask;

            if (acceptMask != 0)
            {
                const __m256d vmask = _mm256_load_pd((const double*) g_avx2MaskTable[acceptMask]);
                const __m256d vdrSqSoft = _mm256_blendv_pd(vone, _mm256_add_pd(vdrSq, vepsCell), vmask);
                const __m256d vdrab = _mm256_sqrt_pd(vdrSqSoft);
                const __m256d vphii = _mm256_div_pd(_mm256_broadcast_sd(&q->mass), vdrab);
                const __m256d vmor3 = _mm256_div_pd(vphii, vdrSqSoft);

                __m256d nax = _mm256_add_pd(vax, _mm256_mul_pd(vmor3, vdx));
                __m256d nay = _mm256_add_pd(vay, _mm256_mul_pd(vmor3, vdy));
                __m256d naz = _mm256_add_pd(vaz, _mm256_mul_pd(vmor3, vdz));

                if (useQuad && q->quadIdx >= 0)
                {
                    const FlatQuad* fq = &quads[q->quadIdx];
                    const __m256d vqxx = _mm256_broadcast_sd(&fq->xx);
                    const __m256d vqxy = _mm256_broadcast_sd(&fq->xy);
                    const __m256d vqxz = _mm256_broadcast_sd(&fq->xz);
                    const __m256d vqyy = _mm256_broadcast_sd(&fq->yy);
                    const __m256d vqyz = _mm256_broadcast_sd(&fq->yz);
                    const __m256d vqzz = _mm256_broadcast_sd(&fq->zz);

                    const __m256d vqdrx = _mm256_add_pd(
                        _mm256_add_pd(_mm256_mul_pd(vqxx, vdx), _mm256_mul_pd(vqxy, vdy)),
                        _mm256_mul_pd(vqxz, vdz));
                    const __m256d vqdry = _mm256_add_pd(
                        _mm256_add_pd(_mm256_mul_pd(vqxy, vdx), _mm256_mul_pd(vqyy, vdy)),
                        _mm256_mul_pd(vqyz, vdz));
                    const __m256d vqdrz = _mm256_add_pd(
                        _mm256_add_pd(_mm256_mul_pd(vqxz, vdx), _mm256_mul_pd(vqyz, vdy)),
                        _mm256_mul_pd(vqzz, vdz));

                    const __m256d vdrQdr = _mm256_add_pd(
                        _mm256_add_pd(_mm256_mul_pd(vqdrx, vdx), _mm256_mul_pd(vqdry, vdy)),
                        _mm256_mul_pd(vqdrz, vdz));

                    const __m256d vdr5 = _mm256_mul_pd(_mm256_mul_pd(vdrSqSoft, vdrSqSoft), vdrab);
                    const __m256d vdr5inv = _mm256_div_pd(vone, vdr5);
                    const __m256d vphiQ = _mm256_div_pd(
                        _mm256_mul_pd(v2p5, _mm256_mul_pd(vdr5inv, vdrQdr)),
                        vdrSqSoft);

                    nax = _mm256_add_pd(nax, _mm256_mul_pd(vphiQ, vdx));
                    nay = _mm256_add_pd(nay, _mm256_mul_pd(vphiQ, vdy));
                    naz = _mm256_add_pd(naz, _mm256_mul_pd(vphiQ, vdz));

                    nax = _mm256_sub_pd(nax, _mm256_mul_pd(vdr5inv, vqdrx));
                    nay = _mm256_sub_pd(nay, _mm256_mul_pd(vdr5inv, vqdry));
                    naz = _mm256_sub_pd(naz, _mm256_mul_pd(vdr5inv, vqdrz));
                }

                vax = _mm256_blendv_pd(vax, nax, vmask);
                vay = _mm256_blendv_pd(vay, nay, vmask);
                vaz = _mm256_blendv_pd(vaz, naz, vmask);
            }

            if (descendMask == 0)
            {
                idx = q->nextIdx;
            }
            else if (acceptMask == 0)
            {
                ++idx;
            }
            else
            {
                stackSkip[top] = q->nextIdx;
                stackMask[top] = activeMask;
                ++top;
                activeMask = descendMask;
                ++idx;
            }
        }
    }

    if (mw_unlikely(skipSelfMask != 0xF))
    {
        for (int k = 0; k < 4; ++k)
        {
            if (!(skipSelfMask & (1 << k)))
                nbReportTreeIncest(ctx, st);
        }
    }

    {
        NB_ALIGN32 double axOut[4], ayOut[4], azOut[4];
        _mm256_store_pd(axOut, vax);
        _mm256_store_pd(ayOut, vay);
        _mm256_store_pd(azOut, vaz);
        for (int k = 0; k < 4; ++k)
        {
            outAcc[k].x = axOut[k];
            outAcc[k].y = ayOut[k];
            outAcc[k].z = azOut[k];
            outAcc[k].w = 0.0;
        }
    }
}

#if NB_HAVE_AVX512_KERNEL
/*
 * Gather-free 8-bodies-vs-1-node AVX-512F packet walk over the flattened DFS tree
 * for v1.97 (generalized eps2 softening matrix + eps2_min for cells).
 * Compiled strictly with target("avx512f,no-fma") so zero FMA instructions are emitted
 * and ZMM registers remain completely isolated from non-AVX-512 code paths.
 */
NB_AVX512_FUNC void nbGravity8(const NBodyCtx* ctx,
                               NBodyState* st,
                               const Body* const p[8],
                               const int32_t bIdxIn[8],
                               mwvector outAcc[8])
{
    const __m512d vpx = _mm512_set_pd(
        X(Pos(p[7])), X(Pos(p[6])), X(Pos(p[5])), X(Pos(p[4])),
        X(Pos(p[3])), X(Pos(p[2])), X(Pos(p[1])), X(Pos(p[0])));
    const __m512d vpy = _mm512_set_pd(
        Y(Pos(p[7])), Y(Pos(p[6])), Y(Pos(p[5])), Y(Pos(p[4])),
        Y(Pos(p[3])), Y(Pos(p[2])), Y(Pos(p[1])), Y(Pos(p[0])));
    const __m512d vpz = _mm512_set_pd(
        Z(Pos(p[7])), Z(Pos(p[6])), Z(Pos(p[5])), Z(Pos(p[4])),
        Z(Pos(p[3])), Z(Pos(p[2])), Z(Pos(p[1])), Z(Pos(p[0])));

    __m512d vax = _mm512_setzero_pd();
    __m512d vay = _mm512_setzero_pd();
    __m512d vaz = _mm512_setzero_pd();

    const real* RESTRICT eps2_array = ctx->eps2;
    const int eps2_size = (int) ctx->eps2_size;
    const __m512d vepsCell = _mm512_set1_pd(ctx->eps2_min);
    const int pi0 = p[0]->eps2Index;
    const int pi1 = p[1]->eps2Index;
    const int pi2 = p[2]->eps2Index;
    const int pi3 = p[3]->eps2Index;
    const int pi4 = p[4]->eps2Index;
    const int pi5 = p[5]->eps2Index;
    const int pi6 = p[6]->eps2Index;
    const int pi7 = p[7]->eps2Index;
    const int sameEpsIdx = (pi0 == pi1 && pi0 == pi2 && pi0 == pi3 &&
                            pi0 == pi4 && pi0 == pi5 && pi0 == pi6 && pi0 == pi7);

    const __m512d vone = _mm512_set1_pd(1.0);
    const __m512d v2p5 = _mm512_set1_pd(2.5);
    const mwbool useQuad = ctx->useQuad;

    const FlatNode* RESTRICT nodes = g_flatTree.nodes;
    const FlatQuad* RESTRICT quads = g_flatTree.quads;
    const int32_t nNodes = g_flatTree.nNodes;

    int32_t stackSkip[128];
    unsigned int stackMask[128];
    int top = 0;

    int32_t idx = 0;
    unsigned int activeMask = 0xFFu;
    unsigned int skipSelfMask = 0u;

    while (idx < nNodes)
    {
        while (top > 0 && idx >= stackSkip[top - 1])
        {
            activeMask = stackMask[--top];
        }

        const FlatNode* q = &nodes[idx];
        const __m512d vdx = _mm512_sub_pd(_mm512_set1_pd(q->x), vpx);
        const __m512d vdy = _mm512_sub_pd(_mm512_set1_pd(q->y), vpy);
        const __m512d vdz = _mm512_sub_pd(_mm512_set1_pd(q->z), vpz);
        const __m512d vdrSq = _mm512_add_pd(
            _mm512_add_pd(_mm512_mul_pd(vdx, vdx), _mm512_mul_pd(vdy, vdy)),
            _mm512_mul_pd(vdz, vdz));

        if (q->eps2Idx >= 0) /* leaf body */
        {
            const int32_t bIdx = q->bodyIdx;
            unsigned int selfMask = 0u;
            if (mw_unlikely(bIdx == bIdxIn[0])) selfMask |= (1u << 0);
            if (mw_unlikely(bIdx == bIdxIn[1])) selfMask |= (1u << 1);
            if (mw_unlikely(bIdx == bIdxIn[2])) selfMask |= (1u << 2);
            if (mw_unlikely(bIdx == bIdxIn[3])) selfMask |= (1u << 3);
            if (mw_unlikely(bIdx == bIdxIn[4])) selfMask |= (1u << 4);
            if (mw_unlikely(bIdx == bIdxIn[5])) selfMask |= (1u << 5);
            if (mw_unlikely(bIdx == bIdxIn[6])) selfMask |= (1u << 6);
            if (mw_unlikely(bIdx == bIdxIn[7])) selfMask |= (1u << 7);

            skipSelfMask |= (activeMask & selfMask);
            const unsigned int evalMask = activeMask & ~selfMask;
            if (mw_likely(evalMask != 0u))
            {
                const __mmask8 kmask = (__mmask8) evalMask;
                const real* qrow = &eps2_array[q->eps2Idx * eps2_size];
                const __m512d veps = sameEpsIdx
                    ? _mm512_set1_pd(qrow[pi0])
                    : _mm512_set_pd(qrow[pi7], qrow[pi6], qrow[pi5], qrow[pi4],
                                    qrow[pi3], qrow[pi2], qrow[pi1], qrow[pi0]);
                const __m512d vdrSqSoft = _mm512_mask_blend_pd(kmask, vone, _mm512_add_pd(vdrSq, veps));
                const __m512d vdrab = _mm512_sqrt_pd(vdrSqSoft);
                const __m512d vphii = _mm512_div_pd(_mm512_set1_pd(q->mass), vdrab);
                const __m512d vmor3 = _mm512_div_pd(vphii, vdrSqSoft);

                vax = _mm512_mask_blend_pd(kmask, vax, _mm512_add_pd(vax, _mm512_mul_pd(vmor3, vdx)));
                vay = _mm512_mask_blend_pd(kmask, vay, _mm512_add_pd(vay, _mm512_mul_pd(vmor3, vdy)));
                vaz = _mm512_mask_blend_pd(kmask, vaz, _mm512_add_pd(vaz, _mm512_mul_pd(vmor3, vdz)));
            }

            ++idx;
        }
        else /* internal cell */
        {
            const __m512d vrcrit2 = _mm512_set1_pd(q->rcrit2);
            const unsigned int geMask = (unsigned int) _mm512_cmp_pd_mask(vdrSq, vrcrit2, _CMP_GE_OQ);
            const unsigned int acceptMask = activeMask & geMask;
            const unsigned int descendMask = activeMask & ~geMask;

            if (acceptMask != 0u)
            {
                const __mmask8 kmask = (__mmask8) acceptMask;
                const __m512d vdrSqSoft = _mm512_mask_blend_pd(kmask, vone, _mm512_add_pd(vdrSq, vepsCell));
                const __m512d vdrab = _mm512_sqrt_pd(vdrSqSoft);
                const __m512d vphii = _mm512_div_pd(_mm512_set1_pd(q->mass), vdrab);
                const __m512d vmor3 = _mm512_div_pd(vphii, vdrSqSoft);

                __m512d nax = _mm512_add_pd(vax, _mm512_mul_pd(vmor3, vdx));
                __m512d nay = _mm512_add_pd(vay, _mm512_mul_pd(vmor3, vdy));
                __m512d naz = _mm512_add_pd(vaz, _mm512_mul_pd(vmor3, vdz));

                if (useQuad && q->quadIdx >= 0)
                {
                    const FlatQuad* fq = &quads[q->quadIdx];
                    const __m512d vqxx = _mm512_set1_pd(fq->xx);
                    const __m512d vqxy = _mm512_set1_pd(fq->xy);
                    const __m512d vqxz = _mm512_set1_pd(fq->xz);
                    const __m512d vqyy = _mm512_set1_pd(fq->yy);
                    const __m512d vqyz = _mm512_set1_pd(fq->yz);
                    const __m512d vqzz = _mm512_set1_pd(fq->zz);

                    const __m512d vqdrx = _mm512_add_pd(
                        _mm512_add_pd(_mm512_mul_pd(vqxx, vdx), _mm512_mul_pd(vqxy, vdy)),
                        _mm512_mul_pd(vqxz, vdz));
                    const __m512d vqdry = _mm512_add_pd(
                        _mm512_add_pd(_mm512_mul_pd(vqxy, vdx), _mm512_mul_pd(vqyy, vdy)),
                        _mm512_mul_pd(vqyz, vdz));
                    const __m512d vqdrz = _mm512_add_pd(
                        _mm512_add_pd(_mm512_mul_pd(vqxz, vdx), _mm512_mul_pd(vqyz, vdy)),
                        _mm512_mul_pd(vqzz, vdz));

                    const __m512d vdrQdr = _mm512_add_pd(
                        _mm512_add_pd(_mm512_mul_pd(vqdrx, vdx), _mm512_mul_pd(vqdry, vdy)),
                        _mm512_mul_pd(vqdrz, vdz));

                    const __m512d vdr5 = _mm512_mul_pd(_mm512_mul_pd(vdrSqSoft, vdrSqSoft), vdrab);
                    const __m512d vdr5inv = _mm512_div_pd(vone, vdr5);
                    const __m512d vphiQ = _mm512_div_pd(
                        _mm512_mul_pd(v2p5, _mm512_mul_pd(vdr5inv, vdrQdr)),
                        vdrSqSoft);

                    nax = _mm512_add_pd(nax, _mm512_mul_pd(vphiQ, vdx));
                    nay = _mm512_add_pd(nay, _mm512_mul_pd(vphiQ, vdy));
                    naz = _mm512_add_pd(naz, _mm512_mul_pd(vphiQ, vdz));

                    nax = _mm512_sub_pd(nax, _mm512_mul_pd(vdr5inv, vqdrx));
                    nay = _mm512_sub_pd(nay, _mm512_mul_pd(vdr5inv, vqdry));
                    naz = _mm512_sub_pd(naz, _mm512_mul_pd(vdr5inv, vqdrz));
                }

                vax = _mm512_mask_blend_pd(kmask, vax, nax);
                vay = _mm512_mask_blend_pd(kmask, vay, nay);
                vaz = _mm512_mask_blend_pd(kmask, vaz, naz);
            }

            if (descendMask == 0u)
            {
                idx = q->nextIdx;
            }
            else if (acceptMask == 0u)
            {
                ++idx;
            }
            else
            {
                stackSkip[top] = q->nextIdx;
                stackMask[top] = activeMask;
                ++top;
                activeMask = descendMask;
                ++idx;
            }
        }
    }

    if (mw_unlikely(skipSelfMask != 0xFFu))
    {
        for (int k = 0; k < 8; ++k)
        {
            if (!(skipSelfMask & (1u << k)))
                nbReportTreeIncest(ctx, st);
        }
    }

    {
        NB_ALIGN64 double axOut[8], ayOut[8], azOut[8];
        _mm512_store_pd(axOut, vax);
        _mm512_store_pd(ayOut, vay);
        _mm512_store_pd(azOut, vaz);
        for (int k = 0; k < 8; ++k)
        {
            outAcc[k].x = axOut[k];
            outAcc[k].y = ayOut[k];
            outAcc[k].z = azOut[k];
            outAcc[k].w = 0.0;
        }
    }
}
#endif /* NB_HAVE_AVX512_KERNEL */
#endif /* NB_HAVE_AVX2_KERNEL */

#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
typedef struct
{
    double*   bodyPos4;
    int*      bodyEps2Idx;
    double*   outAcc4;
    mwvector* extAccBuf;
    int       capBodies;
} OclHostStageBuf;

static OclHostStageBuf g_oclHostStage = { NULL, NULL, NULL, NULL, 0 };

typedef struct
{
    int    checked;
    int    enabled;
    int    gravCalls;
    double initMs;
    double treeMakeMs;
    double treeFlatMs;
    double packSubmitMs;
    double cpuExtOverlapMs;
    double oclCollectWaitMs;
    double unpackCombineMs;
    double leapfrogMs;
} OclProfileStats;

static OclProfileStats g_oclProf = { 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };

int nbOclProfileEnabled(void)
{
    if (mw_unlikely(!g_oclProf.checked))
    {
        const char* env = getenv("NBODY_OCL_PROFILE");
        const char* stats = getenv("NBODY_OCL_STATS");
        g_oclProf.enabled = (env != NULL && env[0] == '1' && env[1] == '\0') ||
                            (stats != NULL && stats[0] == '1' && stats[1] == '\0');
        g_oclProf.checked = 1;
    }
    return g_oclProf.enabled;
}

double nbOclProfileNowMs(void)
{
    return nbOclNowMs();
}

void nbOclProfileAddLeapfrogMs(double ms)
{
    g_oclProf.leapfrogMs += ms;
}

void nbOclProfileReport(void)
{
    if (!nbOclProfileEnabled() || g_oclProf.gravCalls == 0)
        return;

    const double treeTotal = g_oclProf.treeMakeMs + g_oclProf.treeFlatMs;
    const double steady    = treeTotal + g_oclProf.packSubmitMs +
                             g_oclProf.cpuExtOverlapMs + g_oclProf.oclCollectWaitMs +
                             g_oclProf.unpackCombineMs + g_oclProf.leapfrogMs;
    const double tracked   = g_oclProf.initMs + steady;

    fprintf(stderr,
            "[nbody_ocl] Profile (%d grav calls):\n"
            "  ocl_init:            %9.2f ms\n"
            "  tree_build:          %9.2f ms  (nbMakeTree=%.2f, nbBuildFlat=%.2f)\n"
            "  pack_and_submit:     %9.2f ms\n"
            "  cpu_ext_overlap:     %9.2f ms\n"
            "  ocl_collect_wait:    %9.2f ms\n"
            "  unpack_and_combine:  %9.2f ms\n"
            "  leapfrog:            %9.2f ms\n"
            "  steady_state_compute:%9.2f ms\n"
            "  tracked_sum:         %9.2f ms\n",
            g_oclProf.gravCalls,
            g_oclProf.initMs,
            treeTotal, g_oclProf.treeMakeMs, g_oclProf.treeFlatMs,
            g_oclProf.packSubmitMs,
            g_oclProf.cpuExtOverlapMs,
            g_oclProf.oclCollectWaitMs,
            g_oclProf.unpackCombineMs,
            g_oclProf.leapfrogMs,
            steady,
            tracked);
}

static int nbEnsureOclHostStage(int nbody)
{
    if (nbody <= g_oclHostStage.capBodies)
        return 0;

    int newCap = nbody + 64;
    double*   newPos4    = (double*)   nbAllocAligned64((size_t) newCap * 4u * sizeof(double));
    int*      newEps2Idx = (int*)      nbAllocAligned64((size_t) newCap * sizeof(int));
    double*   newAcc4    = (double*)   nbAllocAligned64((size_t) newCap * 4u * sizeof(double));
    mwvector* newExtAcc  = (mwvector*) nbAllocAligned64((size_t) newCap * sizeof(mwvector));
    if (!newPos4 || !newEps2Idx || !newAcc4 || !newExtAcc)
    {
        nbFreeAligned64(newPos4);
        nbFreeAligned64(newEps2Idx);
        nbFreeAligned64(newAcc4);
        nbFreeAligned64(newExtAcc);
        return -1;
    }

    nbFreeAligned64(g_oclHostStage.bodyPos4);
    nbFreeAligned64(g_oclHostStage.bodyEps2Idx);
    nbFreeAligned64(g_oclHostStage.outAcc4);
    nbFreeAligned64(g_oclHostStage.extAccBuf);

    g_oclHostStage.bodyPos4    = newPos4;
    g_oclHostStage.bodyEps2Idx = newEps2Idx;
    g_oclHostStage.outAcc4     = newAcc4;
    g_oclHostStage.extAccBuf   = newExtAcc;
    g_oclHostStage.capBodies   = newCap;
    return 0;
}

static uint64_t nbDoubleBits(double v)
{
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static int nbOclVerifyEnabled(void)
{
#ifdef NBODY_OCL_VERIFY
    return 1;
#else
    const char* env = getenv("NBODY_OCL_VERIFY");
    return (env != NULL && env[0] == '1' && env[1] == '\0');
#endif
}

#if defined(__GNUC__)
static __attribute__((noinline)) int nbTryMapForceBodyOcl(
#else
static int nbTryMapForceBodyOcl(
#endif
    const NBodyCtx* ctx,
    NBodyState*     st,
    const Body*     bodies,
    mwvector*       accels,
    const int32_t*  dfsOrder,
    real            barTime,
    int             lmcfunction,
    mwvector        LMCx,
    real            lmcmass,
    real            lmcscale,
    real            lmcscale2)
{
    const int nbody = st->nbody;
    const int doProf = nbOclProfileEnabled();
    double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;

    if (dfsOrder == NULL || g_flatTree.nNodes <= 0 || nbody <= 0 ||
        ctx->eps2 == NULL || ctx->eps2_size == 0)
        return 0;

    if (ctx->potentialType != EXTERNAL_POTENTIAL_DEFAULT &&
        ctx->potentialType != EXTERNAL_POTENTIAL_NONE &&
        ctx->potentialType != EXTERNAL_POTENTIAL_CUSTOM_LUA)
    {
        mw_fail("Bad external potential type: %d\n", ctx->potentialType);
    }

    const int wasReady = nbOclIsReady();
    if (mw_unlikely(doProf && !wasReady))
        t0 = nbOclNowMs();

    const int isReady = nbOclEnsureStepReady(g_nbOclKernelSrc, st->step);

    if (mw_unlikely(doProf && !wasReady && isReady))
        g_oclProf.initMs += (nbOclNowMs() - t0);

    if (!isReady)
        return 0;

    if (nbEnsureOclHostStage(nbody) != 0)
        return 0;

    double*   pos4      = g_oclHostStage.bodyPos4;
    int*      beps      = g_oclHostStage.bodyEps2Idx;
    double*   acc4      = g_oclHostStage.outAcc4;
    mwvector* extAccBuf = g_oclHostStage.extAccBuf;

    if (mw_unlikely(doProf))
        t0 = nbOclNowMs();

    for (int i = 0; i < nbody; ++i)
    {
        const mwvector p = Pos(&bodies[i]);
        pos4[4 * i + 0] = X(p);
        pos4[4 * i + 1] = Y(p);
        pos4[4 * i + 2] = Z(p);
        pos4[4 * i + 3] = 0.0;
        beps[i] = bodies[i].eps2Index;
    }

    if (nbOclSubmitGravity(
            g_flatTree.nodes, (size_t) g_flatTree.nNodes, sizeof(FlatNode),
            g_flatTree.quads, (size_t) g_flatTree.nQuads, sizeof(FlatQuad),
            (const int*) dfsOrder,
            pos4, beps, nbody,
            (const double*) ctx->eps2, (int) ctx->eps2_size, (double) ctx->eps2_min,
            ctx->useQuad ? 1 : 0) != 0)
    {
        return 0;
    }

    if (mw_unlikely(doProf))
    {
        t1 = nbOclNowMs();
        g_oclProf.packSubmitMs += (t1 - t0);
    }

    /* Overlap: compute exact CPU external + LMC acceleration while GPU runs nbGravity_flat */
    switch (ctx->potentialType)
    {
        case EXTERNAL_POTENTIAL_DEFAULT:
            nbExtAndLmcAccelBatch(&ctx->pot, bodies, nbody, barTime,
                                  lmcfunction, LMCx, lmcmass, lmcscale, lmcscale2,
                                  extAccBuf);
            break;

        case EXTERNAL_POTENTIAL_NONE:
            break;

        case EXTERNAL_POTENTIAL_CUSTOM_LUA:
            for (int i = 0; i < nbody; ++i)
            {
                mwvector externAcc = ZERO_VECTOR;
                const mwvector p = Pos(&bodies[i]);
                nbEvalPotentialClosure(st, p, &externAcc);
                mw_incaddv(externAcc,
                    LMCAcceleration(lmcfunction, p, LMCx, lmcmass, lmcscale, lmcscale2));
                extAccBuf[i] = externAcc;
            }
            break;

        default:
            break;
    }

    if (mw_unlikely(doProf))
    {
        t2 = nbOclNowMs();
        g_oclProf.cpuExtOverlapMs += (t2 - t1);
    }

    if (nbOclCollectGravity(nbody, acc4) != 0)
    {
        return 0;
    }

    if (mw_unlikely(doProf))
    {
        t3 = nbOclNowMs();
        g_oclProf.oclCollectWaitMs += (t3 - t2);
    }

    static int g_oclVerifiedOnce = 0;
    const int doVerify = (!g_oclVerifiedOnce && nbOclVerifyEnabled());
    const int hasExtPot = (ctx->potentialType != EXTERNAL_POTENTIAL_NONE);
    int mismatches = 0;
    int firstMismatchIdx = -1;
    mwvector firstCpu = ZERO_VECTOR;
    mwvector firstGpu = ZERO_VECTOR;

    for (int i = 0; i < nbody; ++i)
    {
        if (mw_unlikely(acc4[4 * i + 3] < 0.5))
        {
            nbReportTreeIncest(ctx, st);
        }

        mwvector gpuAcc = ZERO_VECTOR;
        gpuAcc.x = acc4[4 * i + 0];
        gpuAcc.y = acc4[4 * i + 1];
        gpuAcc.z = acc4[4 * i + 2];

        if (hasExtPot)
        {
            mw_incaddv(gpuAcc, extAccBuf[i]);
        }

        accels[i] = gpuAcc;

        if (doVerify)
        {
            mwvector cpuAcc = nbGravity(ctx, st, &bodies[i]);
            if (hasExtPot)
            {
                mw_incaddv(cpuAcc, extAccBuf[i]);
            }
            if (memcmp(&cpuAcc, &accels[i], 3u * sizeof(double)) != 0)
            {
                if (firstMismatchIdx < 0)
                {
                    firstMismatchIdx = i;
                    firstCpu = cpuAcc;
                    firstGpu = accels[i];
                }
                ++mismatches;
            }
        }
    }

    if (mw_unlikely(doProf))
    {
        g_oclProf.unpackCombineMs += (nbOclNowMs() - t3);
    }

    if (doVerify)
    {
        g_oclVerifiedOnce = 1;
        fprintf(stderr,
                "[nbody_ocl] Step %u bit-identity verify: %d / %d mismatches\n",
                st->step, mismatches, nbody);
        if (firstMismatchIdx >= 0)
        {
            g_cpuSimdCaps.ecoreSimdOverride = -1;
          const char* envEcore = getenv("NBODY_ECORE_SIMD");
          if (envEcore && envEcore[0] != '\0')
          {
              if (strcmp(envEcore, "scalar") == 0)
                  g_cpuSimdCaps.ecoreSimdOverride = (int) NB_SIMD_SCALAR;
              else if (strcmp(envEcore, "sse2") == 0)
                  g_cpuSimdCaps.ecoreSimdOverride = (int) NB_SIMD_SSE2;
              else if (strcmp(envEcore, "avx2") == 0 && g_cpuSimdCaps.hasAvx2)
                  g_cpuSimdCaps.ecoreSimdOverride = (int) NB_SIMD_AVX2;
          }

          fprintf(stderr,
                    "[nbody_ocl] First mismatch at bodyIdx=%d:\n"
                    "  CPU: x=0x%016" PRIx64 " y=0x%016" PRIx64 " z=0x%016" PRIx64 "\n"
                    "  GPU: x=0x%016" PRIx64 " y=0x%016" PRIx64 " z=0x%016" PRIx64 "\n",
                    firstMismatchIdx,
                    nbDoubleBits(firstCpu.x), nbDoubleBits(firstCpu.y), nbDoubleBits(firstCpu.z),
                    nbDoubleBits(firstGpu.x), nbDoubleBits(firstGpu.y), nbDoubleBits(firstGpu.z));
        }
    }

    return 1;
}
#endif

static void nbMapForceBody(const NBodyCtx* ctx, NBodyState* st)
{
    int i;
    const int nbody = st->nbody;  /* Prevent reload on each loop */
    mwvector LMCx = ZERO_VECTOR;
    mwvector a = ZERO_VECTOR, externAcc = ZERO_VECTOR;
    const Body* b;
    real lmcmass, lmcscale, lmcscale2;
    int lmcfunction;

    const Body* bodies = mw_assume_aligned(st->bodytab, 16);
    mwvector* accels = mw_assume_aligned(st->acctab, 16);
    real curTime = st->step * ctx->timestep;
    real timeFromStart __attribute__((unused)) = (-1)*ctx->Ntsteps*ctx->timestep + curTime;

    //use previous calibration run to shift time and calibrate the bar
    real barTime = st->step * ctx->timestep - st->previousForwardTime;

    if (ctx->LMC) {
        lmcfunction = round(ctx->LMCfunction);
        LMCx = st->LMCpos;
        lmcmass = ctx->LMCmass;
        lmcscale = ctx->LMCscale;
        lmcscale2 = ctx->LMCscale2;
    }
    else {
        SET_VECTOR(LMCx,0.0,0.0,0.0);
        lmcfunction = 1;
        lmcmass = 0.0;
        lmcscale = 1.0;
        lmcscale2 = 1.0;
    }

    const int32_t* RESTRICT dfsOrder = (g_flatTree.nDfsBodies == nbody) ? g_flatTree.dfsBodyOrder : NULL;

#if NB_HAVE_AVX2_KERNEL && !defined(_OPENMP)
    const NbCpuSimdCaps* simdCaps = nbGetCpuSimdCaps();
#endif

#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    if (nbTryMapForceBodyOcl(ctx, st, bodies, accels, dfsOrder,
                             barTime, lmcfunction, LMCx, lmcmass, lmcscale, lmcscale2))
    {
        return;
    }
#endif

#if NB_HAVE_AVX2_KERNEL && !defined(_OPENMP)
    if (dfsOrder != NULL &&
        (ctx->potentialType == EXTERNAL_POTENTIAL_DEFAULT ||
         ctx->potentialType == EXTERNAL_POTENTIAL_NONE))
    {
        const NbCpuSimdMode simdMode = simdCaps->activeMode;
        int k = 0;
        while (k < nbody)
        {
            int chunkEnd = k + 2048;
            if (chunkEnd > nbody)
                chunkEnd = nbody;

            const NbCpuSimdMode chunkMode = nbResolveChunkSimdMode(simdMode);

            if (chunkMode == NB_SIMD_SCALAR)
            {
                for (; k < chunkEnd; ++k)
                {
                    i = dfsOrder[k];
                    b = &bodies[i];
                    a = nbGravity(ctx, st, b);
                    if (ctx->potentialType == EXTERNAL_POTENTIAL_DEFAULT)
                    {
                        externAcc = mw_addv(nbExtAcceleration(&ctx->pot, Pos(b), barTime), LMCAcceleration(lmcfunction, Pos(b), LMCx, lmcmass, lmcscale, lmcscale2));
                        mw_incaddv(a, externAcc);
                    }
                    accels[i] = a;
                }
            }
            else if (chunkMode == NB_SIMD_SSE2)
            {
                for (; k + 1 < chunkEnd; k += 2)
                {
                    const int32_t i0 = dfsOrder[k];
                    const int32_t i1 = dfsOrder[k + 1];
                    const Body* b0 = &bodies[i0];
                    const Body* b1 = &bodies[i1];
                    mwvector a2[2];

                    nbGravity2(ctx, st, b0, b1, i0, i1, a2);

                    if (ctx->potentialType == EXTERNAL_POTENTIAL_DEFAULT)
                    {
                        mwvector e0 = mw_addv(nbExtAcceleration(&ctx->pot, Pos(b0), barTime), LMCAcceleration(lmcfunction, Pos(b0), LMCx, lmcmass, lmcscale, lmcscale2));
                        mwvector e1 = mw_addv(nbExtAcceleration(&ctx->pot, Pos(b1), barTime), LMCAcceleration(lmcfunction, Pos(b1), LMCx, lmcmass, lmcscale, lmcscale2));
                        mw_incaddv(a2[0], e0);
                        mw_incaddv(a2[1], e1);
                    }

                    accels[i0] = a2[0];
                    accels[i1] = a2[1];
                }
                for (; k < chunkEnd; ++k)
                {
                    i = dfsOrder[k];
                    b = &bodies[i];
                    a = nbGravity(ctx, st, b);
                    if (ctx->potentialType == EXTERNAL_POTENTIAL_DEFAULT)
                    {
                        externAcc = mw_addv(nbExtAcceleration(&ctx->pot, Pos(b), barTime), LMCAcceleration(lmcfunction, Pos(b), LMCx, lmcmass, lmcscale, lmcscale2));
                        mw_incaddv(a, externAcc);
                    }
                    accels[i] = a;
                }
            }
#if NB_HAVE_AVX512_KERNEL
            else if (chunkMode == NB_SIMD_AVX512)
            {
                for (; k + 7 < chunkEnd; k += 8)
                {
                    int32_t idx8[8];
                    const Body* b8[8];
                    mwvector a8[8];

                    for (int m = 0; m < 8; ++m)
                    {
                        idx8[m] = dfsOrder[k + m];
                        b8[m] = &bodies[idx8[m]];
                    }

                    nbGravity8(ctx, st, b8, idx8, a8);

                    if (ctx->potentialType == EXTERNAL_POTENTIAL_DEFAULT)
                    {
                        mwvector p4a[4] = { Pos(b8[0]), Pos(b8[1]), Pos(b8[2]), Pos(b8[3]) };
                        mwvector p4b[4] = { Pos(b8[4]), Pos(b8[5]), Pos(b8[6]), Pos(b8[7]) };
                        mwvector e4a[4], e4b[4];
                        nbExtAndLmcAccel4(&ctx->pot, p4a, barTime, lmcfunction, LMCx, lmcmass, lmcscale, lmcscale2, e4a);
                        nbExtAndLmcAccel4(&ctx->pot, p4b, barTime, lmcfunction, LMCx, lmcmass, lmcscale, lmcscale2, e4b);
                        for (int m = 0; m < 4; ++m)
                        {
                            mw_incaddv(a8[m], e4a[m]);
                            mw_incaddv(a8[m + 4], e4b[m]);
                        }
                    }
                    for (int m = 0; m < 8; ++m)
                    {
                        accels[idx8[m]] = a8[m];
                    }
                }
                for (; k < chunkEnd; ++k)
                {
                    i = dfsOrder[k];
                    b = &bodies[i];
                    a = nbGravity(ctx, st, b);
                    if (ctx->potentialType == EXTERNAL_POTENTIAL_DEFAULT)
                    {
                        externAcc = mw_addv(nbExtAcceleration(&ctx->pot, Pos(b), barTime), LMCAcceleration(lmcfunction, Pos(b), LMCx, lmcmass, lmcscale, lmcscale2));
                        mw_incaddv(a, externAcc);
                    }
                    accels[i] = a;
                }
            }
#endif
            else
            {
                for (; k + 3 < chunkEnd; k += 4)
                {
                    const int32_t i0 = dfsOrder[k];
                    const int32_t i1 = dfsOrder[k + 1];
                    const int32_t i2 = dfsOrder[k + 2];
                    const int32_t i3 = dfsOrder[k + 3];
                    const Body* b0 = &bodies[i0];
                    const Body* b1 = &bodies[i1];
                    const Body* b2 = &bodies[i2];
                    const Body* b3 = &bodies[i3];
                    mwvector a4[4];

                    nbGravity4(ctx, st, b0, b1, b2, b3, i0, i1, i2, i3, a4);

                    if (ctx->potentialType == EXTERNAL_POTENTIAL_DEFAULT)
                    {
                        mwvector p4[4] = { Pos(b0), Pos(b1), Pos(b2), Pos(b3) };
                        mwvector e4[4];
                        nbExtAndLmcAccel4(&ctx->pot, p4, barTime, lmcfunction, LMCx, lmcmass, lmcscale, lmcscale2, e4);
                        mw_incaddv(a4[0], e4[0]);
                        mw_incaddv(a4[1], e4[1]);
                        mw_incaddv(a4[2], e4[2]);
                        mw_incaddv(a4[3], e4[3]);
                    }
                    accels[i0] = a4[0];
                    accels[i1] = a4[1];
                    accels[i2] = a4[2];
                    accels[i3] = a4[3];
                }
                for (; k < chunkEnd; ++k)
                {
                    i = dfsOrder[k];
                    b = &bodies[i];
                    a = nbGravity(ctx, st, b);
                    if (ctx->potentialType == EXTERNAL_POTENTIAL_DEFAULT)
                    {
                        externAcc = mw_addv(nbExtAcceleration(&ctx->pot, Pos(b), barTime), LMCAcceleration(lmcfunction, Pos(b), LMCx, lmcmass, lmcscale, lmcscale2));
                        mw_incaddv(a, externAcc);
                    }
                    accels[i] = a;
                }
            }
        }
        return;
    }
#endif

  #ifdef _OPENMP
    #pragma omp parallel for private(i, b, a, externAcc) shared(bodies, accels) schedule(dynamic, 4096 / sizeof(accels[0]))
  #endif
    for (int k = 0; k < nbody; ++k)      /* get force on each body in spatial DFS order */
    {
        i = dfsOrder ? dfsOrder[k] : k;
        switch (ctx->potentialType)
        {
            case EXTERNAL_POTENTIAL_DEFAULT:
                b = &bodies[i];
                a = nbGravity(ctx, st, b);
                externAcc = mw_addv(nbExtAcceleration(&ctx->pot, Pos(b), barTime), LMCAcceleration(lmcfunction, Pos(b), LMCx, lmcmass, lmcscale, lmcscale2));
                mw_incaddv(a, externAcc);
                accels[i] = a;
                break;

            case EXTERNAL_POTENTIAL_NONE:
                accels[i] = nbGravity(ctx, st, &bodies[i]);
                break;

            case EXTERNAL_POTENTIAL_CUSTOM_LUA:
                a = nbGravity(ctx, st, &bodies[i]);
                nbEvalPotentialClosure(st, Pos(&bodies[i]), &externAcc);
                mw_incaddv(externAcc, LMCAcceleration(lmcfunction, Pos(&bodies[i]), LMCx, lmcmass, lmcscale, lmcscale2));
                mw_incaddv(a, externAcc);
                accels[i] = a;
                break;

            default:
                mw_fail("Bad external potential type: %d\n", ctx->potentialType);
        }
    }
}

static mwvector nbGravity_Exact(const NBodyCtx* ctx, NBodyState* st, const Body* p)
{
    int i;
    const int nbody = st->nbody;
    mwvector a = ZERO_VECTOR;

    const real* eps2_array = ctx->eps2;
    const int eps2_size = (int) ctx->eps2_size;

    /* p is fixed for the whole call */
    const int p_index = p->eps2Index;

    for (i = 0; i < nbody; ++i)
    {
        const Body* b = &st->bodytab[i];
        int b_index = b->eps2Index;

        real eps2_val;
        eps2_val = eps2_array[b_index * eps2_size + p_index]; /* swapping p and b yields the same value in eps2 */

        mwvector dr = mw_subv(Pos(b), Pos(p));
        real drSq = mw_sqrv(dr) + eps2_val;

        real drab = mw_sqrt(drSq);
        real phii = Mass(b) / drab;
        real mor3 = phii / drSq;

        mw_incaddv(a, mw_mulvs(dr, mor3));
    }

    return a;
}

static inline void nbMapForceBody_Exact(const NBodyCtx* ctx, NBodyState* st)
{
    int i;
    const int nbody = st->nbody;  /* Prevent reload on each loop */
    mwvector LMCx = ZERO_VECTOR;
    mwvector a = ZERO_VECTOR, externAcc = ZERO_VECTOR;
    const Body* b;
    real lmcmass, lmcscale, lmcscale2;
    int lmcfunction;

    Body* bodies = mw_assume_aligned(st->bodytab, 16);
    mwvector* accels = mw_assume_aligned(st->acctab, 16);
    real curTime = st->step * ctx->timestep;
    real timeFromStart __attribute__((unused)) = -ctx->Ntsteps*ctx->timestep + curTime;
    real barTime = st->step * ctx->timestep - st->previousForwardTime;

    if (ctx->LMC) {
        LMCx = st->LMCpos;
        lmcmass = ctx->LMCmass;
        lmcscale = ctx->LMCscale;
        lmcscale2 = ctx->LMCscale2;
        lmcfunction = round(ctx->LMCfunction);
    }
    else {
        SET_VECTOR(LMCx,0.0,0.0,0.0);
        lmcfunction = 1;
        lmcmass = 0.0;
        lmcscale = 1.0;
        lmcscale2 = 1.0;
    }

  #ifdef _OPENMP
    #pragma omp parallel for private(i, b, a, externAcc) shared(bodies, accels) schedule(dynamic, 4096 / sizeof(accels[0]))
  #endif

    for (i = 0; i < nbody; ++i)      /* get force on each body */
    {
        switch (ctx->potentialType)
        {
            case EXTERNAL_POTENTIAL_DEFAULT:
                b = &bodies[i];
                a = nbGravity_Exact(ctx, st, b);
                externAcc = mw_addv(nbExtAcceleration(&ctx->pot, Pos(b), barTime), LMCAcceleration(lmcfunction, Pos(b), LMCx, lmcmass, lmcscale, lmcscale2));
                mw_incaddv(a, externAcc);
                accels[i] = a;
                break;

            case EXTERNAL_POTENTIAL_NONE:
                accels[i] = nbGravity_Exact(ctx, st, &bodies[i]);
                break;

            case EXTERNAL_POTENTIAL_CUSTOM_LUA:
                a = nbGravity_Exact(ctx, st, &bodies[i]);
                nbEvalPotentialClosure(st, Pos(&bodies[i]), &externAcc);
                mw_incaddv(externAcc, LMCAcceleration(lmcfunction, Pos(&bodies[i]), LMCx, lmcmass, lmcscale, lmcscale2));
                mw_incaddv(a, externAcc);
                accels[i] = a;
                break;

            default:
                mw_fail("Bad external potential type: %d\n", ctx->potentialType);
        }
    }
}

static inline NBodyStatus nbIncestStatusCheck(const NBodyCtx* ctx, const NBodyState* st)
{
    if (st->treeIncest)
    {
        return ctx->allowIncest ? NBODY_TREE_INCEST_NONFATAL : NBODY_TREE_INCEST_FATAL;
    }

    return NBODY_SUCCESS;
}

NBodyStatus nbGravMap(const NBodyCtx* ctx, NBodyState* st)
{
    NBodyStatus rc;

    if (mw_likely(ctx->criterion != Exact))
    {
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
        const int doProf = nbOclProfileEnabled();
        double t0 = 0.0, t1 = 0.0;
        if (mw_unlikely(doProf))
        {
            g_oclProf.gravCalls++;
            t0 = nbOclNowMs();
        }
#endif
        if (g_flatTree.dfsBodyOrder != NULL &&
            g_flatTree.lastBodytab == st->bodytab &&
            g_flatTree.nDfsBodies == st->nbody)
        {
            rc = nbMakeCompactTreeOrdered(ctx, st, g_flatTree.dfsBodyOrder, g_flatTree.nDfsBodies);
        }
        else
        {
            rc = nbMakeCompactTreeOrdered(ctx, st, NULL, 0);
        }
        if (nbStatusIsFatal(rc))
            return rc;
        g_flatTree.lastBodytab = st->bodytab;

#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
        if (mw_unlikely(doProf))
        {
            t1 = nbOclNowMs();
            g_oclProf.treeMakeMs += (t1 - t0);
        }
#endif
        nbBuildFlatTreeAndQuadCompact(ctx, st);
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
        if (mw_unlikely(doProf))
        {
            g_oclProf.treeFlatMs += (nbOclNowMs() - t1);
        }
#endif
        nbMapForceBody(ctx, st);
    }
    else
    {
        nbMapForceBody_Exact(ctx, st);
    }

    if (st->potentialEvalError)
    {
        return NBODY_LUA_POTENTIAL_ERROR;
    }

    return nbIncestStatusCheck(ctx, st); /* Check if incest occured during step */
}
