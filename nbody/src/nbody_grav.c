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
 * nbodyGravity: Walk the tree starting at the root to do force
 * calculations.
 *
 *
 * Random notes:
 *   - Not inlined without inline from multiple calls in
 *     mapForceBody(). Measurably better with the inline, but only
 *     slightly.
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
    const int ptype = p->bodynode.type;
    const mwbool useQuad = ctx->useQuad;

    const NBodyNode* q = (const NBodyNode*) st->tree.root; /* Start at the root */

    while (q != NULL)               /* while not at end of scan */
    {
        const real dx = X(Pos(q)) - px;   /* Then compute distance */
        const real dy = Y(Pos(q)) - py;
        const real dz = Z(Pos(q)) - pz;
        real drSq = (dx * dx + dy * dy) + dz * dz;  /* and distance squared */
        const int qtype = q->type;

        if (qtype != 0 || (drSq >= Rcrit2(q)))      /* If is a body or far enough away to approximate */
        {
            if (mw_likely((const Body*) q != p))   /* self-interaction? */
            {
                real drab, phii, mor3;

                /* Compute gravity */
                const int eps2_val = qtype + ptype; /* adds body type of each particle together */
                real eps2_use = eps1;
                if (eps2_val == -2) { eps2_use = eps2; } /* DM-DM softening */
                else if (eps2_val == 2) { eps2_use = eps0; } /* Baryon-Baryon softening */
                drSq += eps2_use;   /* use defined softening */
                drab = nb_sqrt_ieee(drSq);
                phii = Mass(q) / drab;
                mor3 = phii / drSq;

                ax += mor3 * dx;
                ay += mor3 * dy;
                az += mor3 * dz;

                if (useQuad && qtype == 0)          /* if cell, add quad term */
                {
                    real dr5inv, drQdr, phiQ;
                    const real qxx = Quad(q).xx;
                    const real qxy = Quad(q).xy;
                    const real qxz = Quad(q).xz;
                    const real qyy = Quad(q).yy;
                    const real qyz = Quad(q).yz;
                    const real qzz = Quad(q).zz;

                    /* form Q * dr */
                    const real qdrx = qxx * dx + qxy * dy + qxz * dz;
                    const real qdry = qxy * dx + qyy * dy + qyz * dz;
                    const real qdrz = qxz * dx + qyz * dy + qzz * dz;

                    /* form dr * Q * dr */
                    drQdr = qdrx * dx + qdry * dy + qdrz * dz;

                    dr5inv = 1.0 / (sqr(drSq) * drab);  /* form dr^-5 */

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
                skipSelf = TRUE;   /* Encountered self */
            }

            q = Next(q);  /* Follow next link */
        }
        else
        {
             q = More(q); /* Follow to the next level if need to go deeper */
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

  #ifdef _OPENMP
    #pragma omp parallel for private(i, b, a, externAcc) shared(bodies, accels) schedule(dynamic, 4096 / sizeof(accels[0]))
  #endif
    for (i = 0; i < nbody; ++i)      /* get force on each body */
    {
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

