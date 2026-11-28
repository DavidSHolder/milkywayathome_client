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
#ifdef _MSC_VER
  #include <malloc.h>
#endif

#if DOUBLEPREC && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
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

/*
 * Compact 64-byte (1 cache line) DFS-flattened octree node.
 * For bodies, rcrit2 is set to -1.0 so (drSq >= node->rcrit2) is always true,
 * collapsing the body/cell opening check into a single comparison.
 */
typedef struct
{
    real x, y, z;       /* 24 B: node position */
    real mass;          /*  8 B: node mass */
    real rcrit2;        /*  8 B: critical radius^2 for cells; -1.0 for bodies */
    int32_t nextIdx;    /*  4 B: DFS skip index (== nNodes for end) */
    int32_t quadIdx;    /*  4 B: index into flatQuads for cells; -1 for bodies */
    int32_t bodyIdx;    /*  4 B: index in st->bodytab for bodies; -1 for cells */
    int32_t type;       /*  4 B: node type (0 cell, +1 baryon, -1 DM) */
    int32_t _pad[2];    /*  8 B: pad to exact 64-byte cache line */
} FlatNode;

typedef char nb_flat_node_size_check[(sizeof(FlatNode) == 64) ? 1 : -1];

typedef struct
{
    real xx, xy, xz;
    real yy, yz, zz;
} FlatQuad;

typedef struct
{
    FlatNode* nodes;
    FlatQuad* quads;
    int32_t* dfsBodyOrder;
    int32_t nNodes;
    int32_t nQuads;
    int32_t nDfsBodies;
    int32_t capNodes;
    int32_t capQuads;
    int32_t capDfsBodies;
} FlatTreeBuf;

static FlatTreeBuf g_flatTree = { NULL, NULL, NULL, 0, 0, 0, 0, 0, 0 };

static void* nbAllocAligned64(size_t bytes)
{
#ifdef _MSC_VER
    return _aligned_malloc(bytes, 64);
#elif defined(_WIN32)
    return __mingw_aligned_malloc(bytes, 64);
#else
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0)
        return NULL;
    return ptr;
#endif
}

static void nbFreeAligned64(void* ptr)
{
    if (!ptr)
        return;
#ifdef _MSC_VER
    _aligned_free(ptr);
#elif defined(_WIN32)
    __mingw_aligned_free(ptr);
#else
    free(ptr);
#endif
}

static void nbBuildFlatTree(const NBodyCtx* ctx, const NBodyState* st)
{
    const int32_t maxNodes = (int32_t) st->nbody + (int32_t) st->tree.cellUsed + 16;
    const int32_t maxQuads = (int32_t) st->tree.cellUsed + 16;

    if (maxNodes > g_flatTree.capNodes)
    {
        int32_t newCap = maxNodes + (maxNodes >> 2) + 64;
        nbFreeAligned64(g_flatTree.nodes);
        g_flatTree.nodes = (FlatNode*) nbAllocAligned64((size_t) newCap * sizeof(FlatNode));
        g_flatTree.capNodes = newCap;
    }
    if (ctx->useQuad && maxQuads > g_flatTree.capQuads)
    {
        int32_t newCap = maxQuads + (maxQuads >> 2) + 64;
        nbFreeAligned64(g_flatTree.quads);
        g_flatTree.quads = (FlatQuad*) nbAllocAligned64((size_t) newCap * sizeof(FlatQuad));
        g_flatTree.capQuads = newCap;
    }
    if ((int32_t) st->nbody > g_flatTree.capDfsBodies)
    {
        int32_t newCap = (int32_t) st->nbody + 64;
        nbFreeAligned64(g_flatTree.dfsBodyOrder);
        g_flatTree.dfsBodyOrder = (int32_t*) nbAllocAligned64((size_t) newCap * sizeof(int32_t));
        g_flatTree.capDfsBodies = newCap;
    }

    FlatNode* nodes = g_flatTree.nodes;
    FlatQuad* quads = g_flatTree.quads;
    int32_t* dfsBodyOrder = g_flatTree.dfsBodyOrder;
    const Body* bodytab = st->bodytab;
    const mwbool useQuad = ctx->useQuad;

    int32_t openIdx[256];
    const NBodyNode* openNext[256];
    int top = 0;

    int32_t curNode = 0;
    int32_t curQuad = 0;
    int32_t curBody = 0;
    const NBodyNode* q = (const NBodyNode*) st->tree.root;

    while (q != NULL)
    {
        while (top > 0 && openNext[top - 1] == q)
        {
            nodes[openIdx[--top]].nextIdx = curNode;
        }

        FlatNode* fn = &nodes[curNode];
        fn->x = X(Pos(q));
        fn->y = Y(Pos(q));
        fn->z = Z(Pos(q));
        fn->mass = Mass(q);
        fn->type = (int32_t) q->type;

        if (q->type == 0) /* cell */
        {
            const NBodyNode* more = More(q);
            fn->bodyIdx = -1;
            if (useQuad)
            {
                FlatQuad* fq = &quads[curQuad];
                fq->xx = Quad(q).xx;
                fq->xy = Quad(q).xy;
                fq->xz = Quad(q).xz;
                fq->yy = Quad(q).yy;
                fq->yz = Quad(q).yz;
                fq->zz = Quad(q).zz;
                fn->quadIdx = curQuad++;
            }
            else
            {
                fn->quadIdx = -1;
            }

            if (more != NULL)
            {
                fn->rcrit2 = Rcrit2(q);
                openIdx[top] = curNode;
                openNext[top] = Next(q);
                ++top;
                ++curNode;
                q = more;
            }
            else
            {
                fn->rcrit2 = (real) -1.0;
                fn->nextIdx = curNode + 1;
                ++curNode;
                q = Next(q);
            }
        }
        else /* body */
        {
            const int32_t bIdx = (int32_t) ((const Body*) q - bodytab);
            fn->rcrit2 = (real) -1.0;
            fn->nextIdx = curNode + 1;
            fn->quadIdx = -1;
            fn->bodyIdx = bIdx;
            dfsBodyOrder[curBody++] = bIdx;
            ++curNode;
            q = Next(q);
        }
    }

    while (top > 0)
    {
        nodes[openIdx[--top]].nextIdx = curNode;
    }

    g_flatTree.nNodes = curNode;
    g_flatTree.nQuads = curQuad;
    g_flatTree.nDfsBodies = curBody;
}


/*
 * nbodyGravity: Walk the flattened DFS tree starting at root (idx 0) to do
 * force calculations in exact original traversal & summation order.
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

    const real eps0 = ctx->eps2[0];
    const real eps1 = ctx->eps2[1];
    const real eps2 = ctx->eps2[2];
    const int ptype = (int) p->bodynode.type;
    const int32_t selfIdx = (int32_t) (p - st->bodytab);
    const mwbool useQuad = ctx->useQuad;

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
                const int eps2_val = q->type + ptype;
                real eps2_use = eps1;
                if (eps2_val == -2) { eps2_use = eps2; } /* DM-DM softening */
                else if (eps2_val == 2) { eps2_use = eps0; } /* Baryon-Baryon softening */
                drSq += eps2_use;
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
        acc0.x = ax;
        acc0.y = ay;
        acc0.z = az;
        return acc0;
    }
}

static inline void nbMapForceBody(const NBodyCtx* ctx, NBodyState* st)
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

  #ifdef _OPENMP
    #pragma omp parallel for private(i, b, a, externAcc) shared(bodies, accels) schedule(dynamic, 4096 / sizeof(accels[0]))
  #endif
    for (int k = 0; k < nbody; ++k)      /* get force on each body (spatial DFS order when available) */
    {
        i = dfsOrder ? dfsOrder[k] : k;
        /* Repeat the base hackGrav part in each case or else GCC's
         * -funswitch-loops doesn't happen. Without that this constant
         * gets checked on every body on every step which is dumb.  */
        switch (ctx->potentialType)
        {
            case EXTERNAL_POTENTIAL_DEFAULT:
                //mw_printf("DEFAULT POTENTIAL - TREE\n");
                b = &bodies[i];
                a = nbGravity(ctx, st, b);
                externAcc = mw_addv(nbExtAcceleration(&ctx->pot, Pos(b), barTime), LMCAcceleration(lmcfunction, Pos(b), LMCx, lmcmass, lmcscale, lmcscale2));
                /** WARNING!: Adding any code to this section may cause the checkpointing to randomly bug out. I'm not
                    sure what causes this, but if you ever plan to add another gravity calculation outside of a new potential,
                    take the time to manually test the checkpointing. It drove me nuts when I was trying to add the LMC as a
                    moving potential. **/
                mw_incaddv(a, externAcc);
                //real test = X(plummerAccel(Pos(b), LMCx, lmcmass, lmcscale));
    	        //if(test > 400) {
      		//   mw_printf("Plummer Additive Acceleration (X): %f\n", test);
      		//   printf("Plummer Additive Acceleration (X): %f\n", test);
    		//}
    

                accels[i] = a;
                break;

            case EXTERNAL_POTENTIAL_NONE:
                //mw_printf("NULL POTENTIAL - TREE\n");
                accels[i] = nbGravity(ctx, st, &bodies[i]);
                break;

            case EXTERNAL_POTENTIAL_CUSTOM_LUA:
                //mw_printf("CUSTOM POTENTIAL - TREE\n");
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
    real eps2_array[3] = {0.0, 0.0, 0.0};
    eps2_array[0] = ctx->eps2[0];
    eps2_array[1] = ctx->eps2[1];
    eps2_array[2] = ctx->eps2[2];

    for (i = 0; i < nbody; ++i)
    {
        const Body* b = &st->bodytab[i];
        int eps2_index = b->bodynode.type + p->bodynode.type; /* finds the particle types of each body */
        eps2_index = (eps2_index-2)/(-2); /* changes from particle type to index (0 for LM, 1 for cross, 2 for DM) */
        mwvector dr = mw_subv(Pos(b), Pos(p));
        real drSq = mw_sqrv(dr) + eps2_array[eps2_index];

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
                //mw_printf("DEFAULT POTENTIAL - EXACT\n");
                b = &bodies[i];
                a = nbGravity_Exact(ctx, st, b);
                //mw_incaddv(a, nbExtAcceleration(&ctx->pot, Pos(b), curTime - ctx->timeBack));
                externAcc = mw_addv(nbExtAcceleration(&ctx->pot, Pos(b), barTime), LMCAcceleration(lmcfunction, Pos(b), LMCx, lmcmass, lmcscale, lmcscale2));
                mw_incaddv(a, externAcc);
                
                accels[i] = a;
                break;

            case EXTERNAL_POTENTIAL_NONE:
                //mw_printf("NULL POTENTIAL - EXACT\n");
                accels[i] = nbGravity_Exact(ctx, st, &bodies[i]);
                break;

            case EXTERNAL_POTENTIAL_CUSTOM_LUA:
                //mw_printf("CUSTOM POTENTIAL - EXACT\n");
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
        rc = nbMakeTree(ctx, st);
        if (nbStatusIsFatal(rc))
            return rc;

        nbBuildFlatTree(ctx, st);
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

