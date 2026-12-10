/* Copyright (c) 1993, 2001 Joshua E. Barnes, Honolulu, HI.
   Copyright 2010 Matthew Arsenault, Travis Desell, Boleslaw
Szymanski, Heidi Newberg, Carlos Varela, Malik Magdon-Ismail and
Rensselaer Polytechnic Institute.

This file is part of Milkway@Home.

Milkyway@Home is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

Milkyway@Home is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with Milkyway@Home.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "nbody_priv.h"
#include "nbody_tree.h"

#include <lua.h>
#include <lauxlib.h>
#include "nbody_lua_types.h"
#include "milkyway_util.h"

#if defined(__GNUC__) && !defined(__INTEL_COMPILER)
#pragma GCC diagnostic ignored "-Wfloat-equal"
#endif


/* subIndex: compute subcell index for body p in cell q. */
static inline int nbSubIndex(Body* p, NBodyCell* q)
{
    int ind = 0;

    /* accumulate subcell index */
    /* loop over dimensions */
    if (X(Pos(q)) <= X(Pos(p)))     /* if beyond midpoint */
        ind += NSUB >> (0 + 1);     /* skip over subcells */

    if (Y(Pos(q)) <= Y(Pos(p)))
        ind += NSUB >> (1 + 1);

    if (Z(Pos(q)) <= Z(Pos(p)))
        ind += NSUB >> (2 + 1);

    return ind;
}

static inline void nbIncAddNBodyQuadMatrix(NBodyQuadMatrix* RESTRICT a, NBodyQuadMatrix* RESTRICT b)
{
    a->xx += b->xx;
    a->xy += b->xy;
    a->xz += b->xz;

    a->yy += b->yy;
    a->yz += b->yz;

    a->zz += b->zz;
}

/* hackQuad: descend tree, evaluating quadrupole moments.  Note that this
 * routine is coded so that the Subp() and Quad() components of a cell can
 * share the same memory locations.
 */
static void hackQuad(NBodyCell* p)
{
    unsigned int ndesc, i;
    NBodyNode* desc[NSUB];
    NBodyNode* q;
    mwvector dr = ZERO_VECTOR;
    real drsq;
    NBodyQuadMatrix quad = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };

    ndesc = 0;                                  /* count occupied subnodes  */
    for (i = 0; i < NSUB; ++i)                  /* loop over all subnodes   */
    {
        if (Subp(p)[i] != NULL)                 /* if this one's occupied   */
        {
            desc[ndesc++] = Subp(p)[i];         /* copy it to safety        */
        }
    }

    for (i = 0; i < ndesc; ++i)                 /* loop over real subnodes  */
    {
        q = desc[i];                            /* access each one in turn  */
        if (isCell(q))                          /* if it's also a cell      */
        {
            hackQuad((NBodyCell*) q);           /* then process it first    */
        }

        dr = mw_subv(Pos(q), Pos(p));           /* find displacement vect.  */
        drsq = mw_sqrv(dr);                     /* and dot prod. (dr . dr)  */

        /* Outer product scaled by 3, then subtract drsq off the
         * diagonal to form quad moment*/
        {
            real m = Mass(q);   /* from CM of subnode */

            quad.xx = m * (3.0 * (X(dr) * X(dr)) - drsq);
            quad.xy = m * (3.0 * (X(dr) * Y(dr)));
            quad.xz = m * (3.0 * (X(dr) * Z(dr)));

            quad.yy = m * (3.0 * (Y(dr) * Y(dr)) - drsq);
            quad.yz = m * (3.0 * (Y(dr) * Z(dr)));

            quad.zz = m * (3.0 * (Z(dr) * Z(dr)) - drsq);
        }

        if (isCell(q)) /* if subnode is cell       */
        {
            nbIncAddNBodyQuadMatrix(&quad, &Quad(q));     /* then include its moment  */
        }

        nbIncAddNBodyQuadMatrix(&Quad(p), &quad); /* increment moment of cell */
    }
}


/* threadTree: do a recursive treewalk starting from node p,
 * with next stop n, installing Next and More links.
 */
static void threadTree(NBodyNode* p, NBodyNode* n)
{
    unsigned int ndesc, i;
    NBodyNode* desc[NSUB+1];

    Next(p) = n;                                /* link to next node */
    if (isCell(p))                              /* any children to thread? */
    {
        ndesc = 0;                              /* count extant children */
        for (i = 0; i < NSUB; ++i)              /* loop over subnodes */
        {
            if (Subp(p)[i] != NULL)             /* found a live one? */
            {
                desc[ndesc++] = Subp(p)[i];     /* store in table */
            }
        }
        More(p) = desc[0];                      /* link to first child */
        desc[ndesc] = n;                        /* end table with next */
        for (i = 0; i < ndesc; i++)             /* loop over children */
        {
            threadTree(desc[i], desc[i + 1]);     /* thread each w/ next */
        }
    }
}

/* expandBox: find range of coordinate values (with respect to root)
 * and expand root cell to fit. The size is doubled at each step to
 * take advantage of exact representation of powers of two.
 */
static void expandBox(NBodyTree* t, const Body* btab, int nbody)
{
    real xyzmax;
    const Body* p;
    const NBodyCell* root = t->root;

    assert(t->rsize > 0.0);

    xyzmax = 0.0;
    for (p = btab; p < btab + nbody; ++p)
    {
        xyzmax = mw_fmax(xyzmax, mw_abs(X(Pos(p)) - X(Pos(root))));
        xyzmax = mw_fmax(xyzmax, mw_abs(Y(Pos(p)) - Y(Pos(root))));
        xyzmax = mw_fmax(xyzmax, mw_abs(Z(Pos(p)) - Z(Pos(root))));
    }

    while (t->rsize < 2.0 * xyzmax)
    {
        t->rsize *= 2.0;
    }
}

/* Persistent chunked slab pool for NBodyCell allocations (keeps sizeof(NBodyTree/NBodyState) unchanged). */
#define NB_CELL_SLAB_SIZE 4096

typedef struct
{
    NBodyCell** chunks;
    size_t nChunks;
    size_t capChunks;
    size_t curChunk;
    size_t curIdx;
} CellSlabPool;

static CellSlabPool g_cellSlab = { NULL, 0, 0, 0, 0 };

static inline void nbSlabReset(void)
{
    g_cellSlab.curChunk = 0;
    g_cellSlab.curIdx = 0;
}

static NBodyCell* nbSlabAllocCell(void)
{
    if (mw_unlikely(g_cellSlab.nChunks == 0 || g_cellSlab.curIdx >= NB_CELL_SLAB_SIZE))
    {
        if (g_cellSlab.nChunks != 0 && g_cellSlab.curIdx >= NB_CELL_SLAB_SIZE)
        {
            g_cellSlab.curChunk++;
            g_cellSlab.curIdx = 0;
        }
        if (g_cellSlab.curChunk >= g_cellSlab.nChunks)
        {
            if (g_cellSlab.nChunks >= g_cellSlab.capChunks)
            {
                size_t newCap = g_cellSlab.capChunks ? (g_cellSlab.capChunks * 2) : 32;
                NBodyCell** newChunks = (NBodyCell**) mwRealloc(g_cellSlab.chunks, newCap * sizeof(NBodyCell*));
                g_cellSlab.chunks = newChunks;
                g_cellSlab.capChunks = newCap;
            }
            g_cellSlab.chunks[g_cellSlab.nChunks] = (NBodyCell*) mwMallocA(NB_CELL_SLAB_SIZE * sizeof(NBodyCell));
            g_cellSlab.nChunks++;
        }
    }
    return &g_cellSlab.chunks[g_cellSlab.curChunk][g_cellSlab.curIdx++];
}

void nbFreeCellSlabPool(void)
{
    size_t i;
    for (i = 0; i < g_cellSlab.nChunks; ++i)
    {
        mwFreeA(g_cellSlab.chunks[i]);
    }
    free(g_cellSlab.chunks);
    g_cellSlab.chunks = NULL;
    g_cellSlab.nChunks = 0;
    g_cellSlab.capChunks = 0;
    g_cellSlab.curChunk = 0;
    g_cellSlab.curIdx = 0;
    nbFreeCompactTreePool();
}

/* makecell: return pointer to free cell from contiguous slab pool. */
static NBodyCell* nbMakeCell(NBodyState* st, NBodyTree* t)
{
    (void) st;
    NBodyCell* c = nbSlabAllocCell();
    Type(c) = CELL(0);                          /* initialize cell type */
    More(c) = NULL;
    memset(&c->stuff, 0, sizeof(c->stuff));     /* empty sub cells */
    t->cellUsed++;                              /* count one more cell */
    return c;
}

/* reclaim cells in tree in O(1), prepare to build new one. */
static void nbNewTree(NBodyState* st, NBodyTree* t)
{
    nbSlabReset();
    t->cellUsed = 0;   /* init count of cells, levels */
    t->maxDepth = 0;

    t->root = nbMakeCell(st, t);      /* allocate the root cell */
    mw_zerov(Pos(t->root));           /* initialize the midpoint */
}


ALWAYS_INLINE
static inline real calcOffset(real pPos, real qPos, real qsize)
{
    /* offset from parent */
    return qPos + 0.25 * (pPos < qPos ? -qsize : qsize);
}

ALWAYS_INLINE
static inline void nbInitMidpoint(NBodyCell* c, const Body* p, const NBodyCell* q, real qsize)
{
    X(Pos(c)) = calcOffset(X(Pos(p)), X(Pos(q)), qsize);
    Y(Pos(c)) = calcOffset(Y(Pos(p)), Y(Pos(q)), qsize);
    Z(Pos(c)) = calcOffset(Z(Pos(p)), Z(Pos(q)), qsize);
}

/* loadBody: descend tree and insert body p in appropriate place. */
static void nbLoadBody(NBodyState* st, NBodyTree* t, Body* p)
{
    NBodyCell* q;
    NBodyCell* c;
    size_t qind;
    unsigned int lev;
    real qsize;

    q = t->root;                                /* start with tree t.root */
    qind = nbSubIndex(p, q);                    /* get index of subcell */
    qsize = t->rsize;                           /* keep track of cell size */
    lev = 0;                                    /* count levels descended */
    while (Subp(q)[qind] != NULL)               /* loop descending tree */
    {
        if (qsize <= REAL_EPSILON)
        {
            if (!t->structureError)
            {
                mw_printf("qsize (= %.15f) <= epsilon at level %u (initial root = %.15f)\n", qsize, lev, t->rsize);
                t->structureError = TRUE; /* FIXME: Not quite the same as the other structure error */
            }
            return;
        }

        if (isBody(Subp(q)[qind]))              /* reached a "leaf"? */
        {
            c = nbMakeCell(st, t);             /* allocate new cell */
            nbInitMidpoint(c, p, q, qsize);    /* initialize midpoint */

            Subp(c)[nbSubIndex((Body*) Subp(q)[qind], c)] = Subp(q)[qind];
            /* put body in cell */
            Subp(q)[qind] = (NBodyNode*) c;    /* link cell in tree */
        }
        q = (NBodyCell*) Subp(q)[qind];   /* advance to next level */
        qind = nbSubIndex(p, q);          /* get index to examine */
        qsize *= 0.5;                     /* shrink current cell */
        ++lev;                            /* count another level */
    }
    Subp(q)[qind] = (NBodyNode*) p;            /* found place, store p */
    t->maxDepth = MAX(t->maxDepth, lev);  /* remember maximum level */
}

ALWAYS_INLINE
static inline real bmax2Inc(real cmPos, real pPos, real psize)
{
    real dmin;
    dmin = cmPos - (pPos - 0.5 * psize);         /* dist from 1st corner */
    return sqr(mw_fmax(dmin, psize - dmin));      /* sum max distance^2 */
}

ALWAYS_INLINE
static inline real calcSW93MaxDist2(const NBodyCell* p, const mwvector cmpos, real psize)
{
    real bmax2;

    /* compute max distance^2 */
    /* loop over dimensions */
    bmax2 = bmax2Inc(X(cmpos), X(Pos(p)), psize);
    bmax2 += bmax2Inc(Y(cmpos), Y(Pos(p)), psize);
    bmax2 += bmax2Inc(Z(cmpos), Z(Pos(p)), psize);

    return bmax2;
}

/* assign critical radius for cell p, using center-of-mass position
 * cmpos and cell size psize. */
static inline real findRCrit(const NBodyCtx* ctx, const NBodyCell* p, real treeRSize, mwvector cmpos, real psize)
{
    real rc, bmax2;

    if (mw_unlikely(ctx->theta == 0.0))
    {
        /* Do an exact force calculation by always opening cells */
        rc = 2.0 * treeRSize;
        return sqr(rc);
    }

    /* return square of radius */
    switch (ctx->criterion)
    {
        case TreeCode:
            /* use size plus offset */
            rc = psize / ctx->theta + mw_distv(cmpos, Pos(p));
            return sqr(rc);

        case SW93:                           /* use S&W's criterion? */
            /* compute max distance^2 */
            bmax2 = calcSW93MaxDist2(p, cmpos, psize);
            return bmax2 / sqr(ctx->theta);      /* using max dist from cm */

        case BH86:                          /* use old BH criterion? */
            rc = psize / ctx->theta;        /* using size of cell */
            return sqr(rc);

        case InvalidCriterion:
        case Exact: /* Uses separate path */
        default:
            rc = 0.0; /* Stop clang static analysis warning */
            mw_fail("Invalid criterion: %s (%d)\n", showCriterionT(ctx->criterion), ctx->criterion);
	    return 0.0;
    }
}

static inline void nbCheckTreeDim(NBodyTree* tree, real pPos, real cmPos, real halfPsize)
{
    /* CHECKME: Precision: This gets angry as N gets big, and the divisions get small */
    if (   cmPos < pPos - halfPsize       /* if out of bounds */
        || cmPos > pPos + halfPsize)      /* in either direction */
    {
        if (!tree->structureError)
        {
            /* Only print if we don't know about the error
             * already. The error will be caught later and this
             * otherwise could print a lot of noise */
            tree->structureError = TRUE;
            mw_printf("hackCofM: tree structure error.\n"
                      "    cmPos out of bounds\n"
                      "    Pos(p)           = %.15e\n"
                      "    psize/2          = %.15e\n"
                      "    Pos(p) + psize/2 = %.15e\n"
                      "    cmpos            = %.15e\n"
                      "    Pos(p) - psize/2 = %.15e\n",
                      pPos,
                      halfPsize,
                      pPos + halfPsize,
                      cmPos,
                      pPos - halfPsize);
        }
    }
}

static inline void nbCheckTreeStructure(NBodyTree* tree, const mwvector pPos, const mwvector cmPos, const real psize)
{
    real halfPsize = 0.5 * psize;

    nbCheckTreeDim(tree, X(pPos), X(cmPos), halfPsize);
    nbCheckTreeDim(tree, Y(pPos), Y(cmPos), halfPsize);
    nbCheckTreeDim(tree, Z(pPos), Z(cmPos), halfPsize);
}


/* hackCofM: descend tree finding center-of-mass coordinates and
 * setting critical cell radii.
 */
static void hackCofM(const NBodyCtx* ctx, NBodyTree* tree, NBodyCell* p, real psize)
{
    int i;
    NBodyNode* q;
    mwvector cmpos = ZERO_VECTOR;                /* init center of mass */

    assert(psize >= REAL_EPSILON);

    Mass(p) = 0.0;                              /* init total mass... */
    for (i = 0; i < NSUB; ++i)                  /* loop over subnodes */
    {
        if ((q = Subp(p)[i]) != NULL)           /* does subnode exist? */
        {
            if (isCell(q))                     /* and is it a cell? */
            {
                hackCofM(ctx, tree, (NBodyCell*) q, 0.5 * psize); /* find subcell cm */
            }

            Mass(p) += Mass(q);                       /* sum total mass */
                                                      /* weight pos by mass */
            mw_incaddv_s(cmpos, Pos(q), Mass(q));     /* sum c-of-m position */
        }
    }

    if (Mass(p) > 0.0)                          /* usually, cell has mass   */
    {
        mw_incdivs(cmpos, Mass(p));            /* so find c-of-m position  */
    }
    else                                        /* but if no mass inside    */
    {
        mw_printf("Found massless cell\n"); /* Debugging */
        cmpos = Pos(p);                /* use geo. center for now  */
    }

    nbCheckTreeStructure(tree, Pos(p), cmpos, psize);

    Rcrit2(p) = findRCrit(ctx, p, tree->rsize, cmpos, psize);            /* set critical radius */
    Pos(p) = cmpos;             /* and center-of-mass pos */
}

/* nbMakeTreeNoThreadOrdered: build octree + CofM without threading Next/More links or
 * computing quads (consumed directly by fused nbBuildFlatTreeAndQuad).
 * When insertOrder contains a valid spatial permutation of all nbody indices (e.g.
 * previous step's DFS leaf order), inserting in spatial order produces the exact same
 * octree while improving L1/L2 locality in nbLoadBody, hackCofM, and nbBuildFlatTree.
 */
NBodyStatus nbMakeTreeNoThreadOrdered(const NBodyCtx* ctx,
                                      NBodyState* st,
                                      const int32_t* insertOrder,
                                      int32_t orderCount)
{
    Body* p;
    const Body* endp = st->bodytab + st->nbody;
    NBodyTree* t = &st->tree;

    nbNewTree(st, t);                                /* flush existing tree in O(1) */

    expandBox(t, st->bodytab, st->nbody);            /* and expand cell to fit */
    if (insertOrder != NULL && orderCount == st->nbody)
    {
        Body* btab = st->bodytab;
        for (int32_t k = 0; k < orderCount; ++k)
        {
            p = &btab[insertOrder[k]];
            if (Mass(p) != 0.0)                      /* exclude test particles */
                nbLoadBody(st, t, p);                /* and insert into tree */
        }
    }
    else
    {
        for (p = st->bodytab; p < endp; p++)         /* loop over bodies... */
        {
            if (Mass(p) != 0.0)                      /* exclude test particles */
                nbLoadBody(st, t, p);                /* and insert into tree */
        }
    }

    /* Check if tree structure error occured */
    if (st->tree.structureError)
        return NBODY_TREE_STRUCTURE_ERROR;

    hackCofM(ctx, &st->tree, t->root, t->rsize);   /* find c-of-m coordinates */

    /* Check if tree structure error occured */
    if (st->tree.structureError)
        return NBODY_TREE_STRUCTURE_ERROR;

    return NBODY_SUCCESS;
}

/* nbMakeTreeNoThread: build octree + CofM without threading Next/More links or
 * computing quads (consumed directly by fused nbBuildFlatTreeAndQuad).
 */
NBodyStatus nbMakeTreeNoThread(const NBodyCtx* ctx, NBodyState* st)
{
    return nbMakeTreeNoThreadOrdered(ctx, st, NULL, 0);
}

/* ============================================================================
 * 64-byte single-cache-line, 32-bit indexed compact octree pool (r4)
 * Index 0 = empty, >0 = child cell index (1 = root), <0 = -(bodyIdx + 1).
 * Preserves exact IEEE-754 Stock midpoint splits, CofM summation order,
 * critical radius calculation, and 0.0 likelihood drift.
 * ============================================================================ */

typedef struct
{
    NBCompactCell* cells;
    real*          rcrit2;
    int32_t        nCells;   /* highest valid index (1 = root, 0 = unused) */
    int32_t        capCells;
} CompactTreePool;

static CompactTreePool g_compactTree = { NULL, NULL, 0, 0 };

static void nbEnsureCompactCap(int32_t needed)
{
    if (mw_likely(needed <= g_compactTree.capCells))
        return;

    int32_t newCap = g_compactTree.capCells ? g_compactTree.capCells : 32768;
    while (newCap < needed)
        newCap *= 2;

    NBCompactCell* newCells = (NBCompactCell*) mwMallocA((size_t) newCap * sizeof(NBCompactCell));
    real* newRcrit2 = (real*) mwMallocA((size_t) newCap * sizeof(real));
    if (!newCells || !newRcrit2)
    {
        mw_fail("Failed to allocate compact octree pool (%d cells)\n", newCap);
    }

    if (g_compactTree.nCells > 0 && g_compactTree.cells)
    {
        memcpy(newCells, g_compactTree.cells, (size_t) (g_compactTree.nCells + 1) * sizeof(NBCompactCell));
        memcpy(newRcrit2, g_compactTree.rcrit2, (size_t) (g_compactTree.nCells + 1) * sizeof(real));
    }

    mwFreeA(g_compactTree.cells);
    mwFreeA(g_compactTree.rcrit2);
    g_compactTree.cells = newCells;
    g_compactTree.rcrit2 = newRcrit2;
    g_compactTree.capCells = newCap;
}

void nbFreeCompactTreePool(void)
{
    mwFreeA(g_compactTree.cells);
    mwFreeA(g_compactTree.rcrit2);
    g_compactTree.cells = NULL;
    g_compactTree.rcrit2 = NULL;
    g_compactTree.nCells = 0;
    g_compactTree.capCells = 0;
}

const NBCompactCell* nbGetCompactCells(const real** outRcrit2, int32_t* outNCells)
{
    if (outRcrit2)
        *outRcrit2 = g_compactTree.rcrit2;
    if (outNCells)
        *outNCells = g_compactTree.nCells;
    return g_compactTree.cells;
}

static inline int32_t nbCompactAllocCell(NBodyTree* t)
{
    const int32_t idx = ++g_compactTree.nCells;
    if (mw_unlikely(idx >= g_compactTree.capCells))
    {
        nbEnsureCompactCap(idx + 1);
    }
    NBCompactCell* c = &g_compactTree.cells[idx];
    c->mass = 0.0;
    c->subp[0] = 0; c->subp[1] = 0; c->subp[2] = 0; c->subp[3] = 0;
    c->subp[4] = 0; c->subp[5] = 0; c->subp[6] = 0; c->subp[7] = 0;
    t->cellUsed++;
    return idx;
}

/* Branchless octant index: identical predicate (q <= p) and Stock bit order
 * (x -> NSUB/2, y -> NSUB/4, z -> NSUB/8) as subIndex(); NaN compares false. */
static inline int nbCompactSubIndex(real px, real py, real pz, const NBCompactCell* q)
{
    return ((int) (q->x <= px) * (NSUB >> (0 + 1))) |
           ((int) (q->y <= py) * (NSUB >> (1 + 1))) |
           ((int) (q->z <= pz) * (NSUB >> (2 + 1)));
}

/* Fixed-depth exact-bounds ancestor hint (r4).
 * Caches ONE cell at depth NB_TREE_HINT_DEPTH together with the exact half-open
 * region [lo, hi) per axis formed by intersecting the split planes of all its
 * ancestors (bit set <=> c <= p  =>  lo = max(lo, c); bit clear => hi = min(hi, c)).
 * A body with lo <= p < hi on every axis makes the same octant choice at every
 * ancestor, so descent from root would reach exactly this cell (cells and their
 * geometric centers are never removed or moved during insertion). NaN or +inf
 * coordinates always fail the test and fall back to a full root descent.
 * Only refreshed on misses; no per-level stack writes.
 * Depth sweep (v1.97 40k, DFS insert order, avg body depth 11.6): D=5/6/7/8/9 ->
 * hit rate 96.6/95.6/93.0/-/- %; nbMakeTree best at D=7..8, D=9 regresses. */
#ifndef NB_TREE_HINT_DEPTH
#define NB_TREE_HINT_DEPTH 7
#endif

typedef struct
{
    real loX, loY, loZ;
    real hiX, hiY, hiZ;
    real size;      /* qsize of hint cell (rsize halved NB_TREE_HINT_DEPTH times) */
    int32_t idx;    /* 0 = no hint */
} NBCompactHint;

static inline void nbCompactLoadBody(NBodyTree* t, const Body* RESTRICT btab, int32_t bodyIdx,
                                     NBCompactHint* RESTRICT hint)
{
    const Body* p = &btab[bodyIdx];
    const real px = X(Pos(p));
    const real py = Y(Pos(p));
    const real pz = Z(Pos(p));

    NBCompactCell* cells = g_compactTree.cells;
    int32_t qIdx;
    real qsize;
    unsigned int lev;
    int miss;
    real loX = -INFINITY, loY = -INFINITY, loZ = -INFINITY;
    real hiX =  INFINITY, hiY =  INFINITY, hiZ =  INFINITY;

    const int inside = (px >= hint->loX) & (px < hint->hiX) &
                       (py >= hint->loY) & (py < hint->hiY) &
                       (pz >= hint->loZ) & (pz < hint->hiZ);
    if (hint->idx > 0 && inside)
    {
        qIdx = hint->idx;
        qsize = hint->size;
        lev = NB_TREE_HINT_DEPTH;
        miss = 0;
    }
    else
    {
        qIdx = 1; /* root */
        qsize = t->rsize;
        lev = 0;
        miss = 1;
    }
    int qind = nbCompactSubIndex(px, py, pz, &cells[qIdx]);

    int32_t child;
    while ((child = cells[qIdx].subp[qind]) != 0)
    {
        if (mw_unlikely(qsize <= REAL_EPSILON))
        {
            if (!t->structureError)
            {
                mw_printf("qsize (= %.15f) <= epsilon at level %u (initial root = %.15f)\n", qsize, lev, t->rsize);
                t->structureError = TRUE;
            }
            return;
        }

        if (child < 0) /* leaf body */
        {
            const int32_t existBodyIdx = -(child + 1);
            const Body* eb = &btab[existBodyIdx];
            const real qx = cells[qIdx].x;
            const real qy = cells[qIdx].y;
            const real qz = cells[qIdx].z;

            const int32_t cIdx = nbCompactAllocCell(t); /* may realloc cells */
            cells = g_compactTree.cells;
            NBCompactCell* c = &cells[cIdx];
            c->x = calcOffset(px, qx, qsize);
            c->y = calcOffset(py, qy, qsize);
            c->z = calcOffset(pz, qz, qsize);

            const int eind = nbCompactSubIndex(X(Pos(eb)), Y(Pos(eb)), Z(Pos(eb)), c);
            c->subp[eind] = child;
            cells[qIdx].subp[qind] = cIdx;
            child = cIdx;
        }

        if (miss && lev < NB_TREE_HINT_DEPTH)
        {
            const NBCompactCell* q = &cells[qIdx];
            if (qind & (NSUB >> 1)) loX = (q->x > loX) ? q->x : loX; else hiX = (q->x < hiX) ? q->x : hiX;
            if (qind & (NSUB >> 2)) loY = (q->y > loY) ? q->y : loY; else hiY = (q->y < hiY) ? q->y : hiY;
            if (qind & (NSUB >> 3)) loZ = (q->z > loZ) ? q->z : loZ; else hiZ = (q->z < hiZ) ? q->z : hiZ;
            if (lev + 1 == NB_TREE_HINT_DEPTH)
            {
                hint->loX = loX; hint->loY = loY; hint->loZ = loZ;
                hint->hiX = hiX; hint->hiY = hiY; hint->hiZ = hiZ;
                hint->size = qsize * 0.5;
                hint->idx = child;
            }
        }

        qIdx = child;
        qind = nbCompactSubIndex(px, py, pz, &cells[qIdx]);
        qsize *= 0.5;
        ++lev;
    }

    cells[qIdx].subp[qind] = -(bodyIdx + 1);
    t->maxDepth = MAX(t->maxDepth, lev);
}

static inline real findRCritCompact(const NBodyCtx* ctx, mwvector pPos, real treeRSize, mwvector cmpos, real psize)
{
    real rc, bmax2;

    if (mw_unlikely(ctx->theta == 0.0))
    {
        rc = 2.0 * treeRSize;
        return sqr(rc);
    }

    switch (ctx->criterion)
    {
        case TreeCode:
            rc = psize / ctx->theta + mw_distv(cmpos, pPos);
            return sqr(rc);

        case SW93:
            bmax2  = bmax2Inc(X(cmpos), X(pPos), psize);
            bmax2 += bmax2Inc(Y(cmpos), Y(pPos), psize);
            bmax2 += bmax2Inc(Z(cmpos), Z(pPos), psize);
            return bmax2 / sqr(ctx->theta);

        case BH86:
            rc = psize / ctx->theta;
            return sqr(rc);

        case InvalidCriterion:
        case Exact:
        default:
            rc = 0.0;
            mw_fail("Invalid criterion: %s (%d)\n", showCriterionT(ctx->criterion), ctx->criterion);
            return 0.0;
    }
}

static void hackCofMCompact(const NBodyCtx* ctx,
                            NBodyTree* tree,
                            NBCompactCell* RESTRICT cells,
                            real* RESTRICT rcrit2,
                            const Body* RESTRICT btab,
                            int32_t pIdx,
                            real psize)
{
    mwvector cmpos = ZERO_VECTOR;
    real totalMass = 0.0;

    assert(psize >= REAL_EPSILON);

    for (int i = 0; i < NSUB; ++i)
    {
        const int32_t child = cells[pIdx].subp[i];
        if (child != 0)
        {
            if (child > 0)
            {
                hackCofMCompact(ctx, tree, cells, rcrit2, btab, child, 0.5 * psize);
                const NBCompactCell* c = &cells[child];
                const real cm = c->mass;
                totalMass += cm;
                X(cmpos) += c->x * cm;
                Y(cmpos) += c->y * cm;
                Z(cmpos) += c->z * cm;
            }
            else
            {
                const Body* bp = &btab[-(child + 1)];
                const real bm = Mass(bp);
                totalMass += bm;
                mw_incaddv_s(cmpos, Pos(bp), bm);
            }
        }
    }

    NBCompactCell* p = &cells[pIdx];
    mwvector pPos;
    SET_VECTOR(pPos, p->x, p->y, p->z);
    p->mass = totalMass;

    if (totalMass > 0.0)
    {
        mw_incdivs(cmpos, totalMass);
    }
    else
    {
        mw_printf("Found massless cell\n");
        cmpos = pPos;
    }

    nbCheckTreeStructure(tree, pPos, cmpos, psize);

    rcrit2[pIdx] = findRCritCompact(ctx, pPos, tree->rsize, cmpos, psize);
    p->x = X(cmpos);
    p->y = Y(cmpos);
    p->z = Z(cmpos);
}

NBodyStatus nbMakeCompactTreeOrdered(const NBodyCtx* ctx,
                                     NBodyState* st,
                                     const int32_t* insertOrder,
                                     int32_t orderCount)
{
    NBodyTree* t = &st->tree;
    const Body* btab = st->bodytab;
    const int32_t nbody = (int32_t) st->nbody;

    nbEnsureCompactCap(nbody + 4096);
    g_compactTree.nCells = 0;
    t->cellUsed = 0;
    t->maxDepth = 0;
    t->root = NULL;

    /* Allocate root cell at index 1 with geometric center (0, 0, 0) */
    const int32_t rootIdx = nbCompactAllocCell(t);
    g_compactTree.cells[rootIdx].x = 0.0;
    g_compactTree.cells[rootIdx].y = 0.0;
    g_compactTree.cells[rootIdx].z = 0.0;

    /* expandBox relative to root (0, 0, 0) */
    {
        real xyzmax = 0.0;
        for (int32_t i = 0; i < nbody; ++i)
        {
            const Body* p = &btab[i];
            xyzmax = mw_fmax(xyzmax, mw_abs(X(Pos(p)) - 0.0));
            xyzmax = mw_fmax(xyzmax, mw_abs(Y(Pos(p)) - 0.0));
            xyzmax = mw_fmax(xyzmax, mw_abs(Z(Pos(p)) - 0.0));
        }
        while (t->rsize < 2.0 * xyzmax)
        {
            t->rsize *= 2.0;
        }
    }

    NBCompactHint hint;
    hint.loX = hint.loY = hint.loZ = INFINITY;   /* empty region until first record */
    hint.hiX = hint.hiY = hint.hiZ = -INFINITY;
    hint.size = 0.0;
    hint.idx = 0;

    if (insertOrder != NULL && orderCount == nbody)
    {
        for (int32_t k = 0; k < orderCount; ++k)
        {
            const int32_t bIdx = insertOrder[k];
            if (Mass(&btab[bIdx]) != 0.0)
                nbCompactLoadBody(t, btab, bIdx, &hint);
        }
    }
    else
    {
        for (int32_t i = 0; i < nbody; ++i)
        {
            if (Mass(&btab[i]) != 0.0)
                nbCompactLoadBody(t, btab, i, &hint);
        }
    }

    if (t->structureError)
        return NBODY_TREE_STRUCTURE_ERROR;

    hackCofMCompact(ctx, t, g_compactTree.cells, g_compactTree.rcrit2, btab, 1, t->rsize);

    if (t->structureError)
        return NBODY_TREE_STRUCTURE_ERROR;

    return NBODY_SUCCESS;
}

/* nbMakeTree: initialize tree structure for hierarchical force calculation
 * from body array btab, which contains ctx.nbody bodies.
 */
NBodyStatus nbMakeTree(const NBodyCtx* ctx, NBodyState* st)
{
    NBodyStatus rc = nbMakeTreeNoThread(ctx, st);
    if (nbStatusIsFatal(rc))
        return rc;

    threadTree((NBodyNode*) st->tree.root, NULL);  /* add Next and More links */
    if (ctx->useQuad)                              /* including quad moments? */
        hackQuad(st->tree.root);                   /* assign Quad moments */

    return NBODY_SUCCESS;
}

#if 0
/* For testing */
static int luaFindRCrit(lua_State* luaSt)
{
    const NBodyCtx* ctx;
    NBodyCell p;  /* Test cell, just need a set position */
    real rSize, pSize;
    mwvector cmPos = ZERO_VECTOR;

    ctx = checkNBodyCtx(luaSt, 1);
    Pos(&p) = *checkVector(luaSt, 2);
    rSize = luaL_checknumber(luaSt, 3);
    cmPos = *checkVector(luaSt, 4);
    pSize = luaL_checknumber(luaSt, 5);

    lua_pushnumber(luaSt, findRCrit(ctx, &p, rSize, cmPos, pSize));

    return 1;
}

void registerFindRCrit(lua_State* luaSt)
{
    lua_register(luaSt, "findRCrit", luaFindRCrit);
}
#endif

