/*
 * Copyright (c) 2010-2011 Matthew Arsenault
 * Copyright (c) 2010-2011 Rensselaer Polytechnic Institute
 * Copyright (c) 2016-2018 Siddhartha Shelton
 * 
 * This file is part of Milkway@Home.
 *
 * Milkyway@Home is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * Milkyway@Home is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with Milkyway@Home.  If not, see <http://www.gnu.org/licenses/>.
 */
#include "nbody.h"
#include "nbody_plain.h"
#include "nbody_shmem.h"
#include "nbody_curses.h"
#include "nbody_defaults.h"
#include "nbody_util.h"
#include "nbody_checkpoint.h"
#include "nbody_mass.h"
#include "nbody_grav.h"
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
  #include "nbody_grav_ocl.h"
#endif
#include "nbody_histogram.h"
#include "nbody_likelihood.h"
#include "nbody_devoptions.h"
#include "nbody_orbit_integrator.h"
#include "nbody_potential.h"
#include "nbody_friction.h"

#if BOINC_APPLICATION && !defined(_WIN32)
  #include <time.h>
#endif

#ifdef NBODY_BLENDER_OUTPUT
  #include "blender_visualizer.h"
#endif

static void nbReportProgress(const NBodyCtx* ctx, NBodyState* st)
{
    real frac = (real) st->step / (real) ctx->nStep;

    mw_fraction_done(frac);

    if (st->reportProgress)
    {
        mw_mvprintw(0, 0,
                    "Running: %f / %f (%f%%)\n",
                    frac * ctx->timeEvolve,
                    ctx->timeEvolve,
                    100.0 * frac
            );

        mw_refresh();
    }
}

static NBodyStatus nbCheckpoint(const NBodyCtx* ctx, NBodyState* st)
{
    if (nbTimeToCheckpoint(ctx, st))
    {
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
        if (nbGpuPhase2IsActive())
        {
            NBodyStatus syncRc = nbGpuPhase2SyncToHost(ctx, st, 0, 1);
            if (nbStatusIsFatal(syncRc))
            {
                mw_end_critical_section();
                return syncRc;
            }
        }
#endif
        if (nbWriteCheckpoint(ctx, st))
        {
            mw_end_critical_section();
            return NBODY_CHECKPOINT_ERROR;
        }

        mw_checkpoint_completed();
    }

    return NBODY_SUCCESS;
}

#if BOINC_APPLICATION
static void nbSleep250Ms(void)
{
#if defined(_WIN32)
    Sleep(250);
#else
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 250000000L;
    (void) nanosleep(&ts, NULL);
#endif
}

static NBodyStatus nbCheckBoincStatus(const NBodyCtx* ctx, NBodyState* st, int allowReacquire)
{
    BOINC_STATUS bs;
    if (mw_is_standalone())
        return NBODY_SUCCESS;

    boinc_get_status(&bs);

    if (bs.quit_request || bs.abort_request || bs.no_heartbeat)
    {
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
        nbOclShutdown();
#endif
        fflush(stderr);
        fflush(stdout);
        exit(0);
    }

    if (bs.suspended)
    {
        int hadGpu = 0;
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
        if (nbGpuPhase2IsActive())
        {
            hadGpu = 1;
            NBodyStatus syncRc = nbGpuPhase2SyncToHost(ctx, st, 1, 1);
            if (nbStatusIsFatal(syncRc))
            {
                fprintf(stderr,
                        "[nbody_boinc] FATAL: GPU Phase 2 host sync failed during suspend at step %u (rc=%d); aborting without stale continuation.\n",
                        st ? st->step : 0u, (int) syncRc);
                fflush(stderr);
                nbOclShutdown();
                return syncRc;
            }
        }
        else if (nbOclIsReady())
        {
            hadGpu = 1;
        }
        nbOclSuspendRelease();
#endif
        fprintf(stderr, "[nbody_boinc] Suspended at step %u%s; waiting for resume.\n",
                st ? st->step : 0u,
                hadGpu ? " (GPU slot released)" : "");
        fflush(stderr);

        do
        {
            nbSleep250Ms();
            boinc_get_status(&bs);
            if (bs.quit_request || bs.abort_request || bs.no_heartbeat)
            {
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
                nbOclShutdown();
#endif
                fflush(stderr);
                fflush(stdout);
                exit(0);
            }
        } while (bs.suspended);

        fprintf(stderr, "[nbody_boinc] Resumed at step %u.\n", st ? st->step : 0u);
        fflush(stderr);

#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
        if (allowReacquire && hadGpu && ctx && st)
        {
            (void) nbGpuPhase2TryBegin(ctx, st);
        }
#else
        (void) allowReacquire;
        (void) ctx;
        (void) hadGpu;
#endif
    }

    return NBODY_SUCCESS;
}
#endif /* BOINC_APPLICATION */

typedef struct
{
    int                   infoLoaded; /* 0 = unloaded, 1 = ok, -1 = error/invalid */
    HistogramParams       hp;
    NBodyLikelihoodMethod method;
    int                   dataLoaded; /* 0 = unloaded, 1 = ok, -1 = error/missing */
    MainStruct*           data;
    HistogramParams       savedDataParams0;
} NBodyBestLikeCache;

static void nbBestLikeCacheFree(NBodyBestLikeCache* cache)
{
    if (cache->data != NULL)
    {
        for (int i = 0; i < 8; i++)
        {
            free(cache->data->histograms[i]);
        }
        free(cache->data);
        cache->data = NULL;
    }
    cache->dataLoaded = 0;
    cache->infoLoaded = 0;
}

static inline int get_likelihood(const NBodyCtx* ctx, NBodyState* st, const NBodyFlags* nbf, NBodyBestLikeCache* cache)
{
    MainStruct* data = NULL;
    MainStruct* histogram = NULL;
    real likelihood = NAN;
    real likelihood_EMD = NAN;
    real likelihood_Mass = NAN;
    real likelihood_Beta = NAN;
    real likelihood_Vel = NAN;
    real likelihood_BetaAvg = NAN;
    real likelihood_VelAvg = NAN;
    real likelihood_Dist = NAN;
    real likelihood_PM_dec = NAN;
    real likelihood_PM_ra = NAN;
    real likelihood_Momentum = NAN;

    real *likelihoodArray;

    NBodyLikelihoodMethod method = NBODY_INVALID_METHOD;
    HistogramParams hp;
    
    mwbool calculateLikelihood = (nbf->histogramFileName != NULL);
    
    if (calculateLikelihood || nbf->histoutFileName || nbf->printHistogram)
    {
        if (cache->infoLoaded == 0)
        {
            if (nbGetLikelihoodInfo(nbf, &cache->hp, &cache->method) || cache->method == NBODY_INVALID_METHOD)
            {
                cache->infoLoaded = -1;
            }
            else
            {
                cache->infoLoaded = 1;
            }
        }
        if (cache->infoLoaded < 0)
        {
            /* this would normally return a print statement 
             * but I do not want to overload the output since 
             * this would run every time step.
             */
            return 0;
        }
        hp = cache->hp;
        method = cache->method;
    }
    
    if (calculateLikelihood)
    {
        if (cache->dataLoaded == 0)
        {
            cache->data = nbReadHistogram(nbf->histogramFileName);
            if (!cache->data)
            {
                cache->dataLoaded = -1;
            }
            else
            {
                cache->savedDataParams0 = cache->data->histograms[0]->params;
                cache->dataLoaded = 1;
            }
        }
        if (cache->dataLoaded < 0)
        {
            /* if the input histogram does not exist, I do not want the 
             * simulation to terminate as you can still get the output file
             * from it. Therefore, this function will end here but with 0
             */
            return 0;
        }
        data = cache->data;
        data->histograms[0]->params = cache->savedDataParams0;

        histogram = nbCreateHistogram(ctx, st, &hp);
 
        if (!histogram)
        {
            /* this would normally return a print statement 
             * but I do not want to overload the output since 
             * this would run every time step.
             */
            return 0;
        }
        /* If momentum information is passed in through lua, use that instead*/
        if (histogram->histograms[0]->params.L.x > 0.00001 || histogram->histograms[0]->params.L.y > 0.00001 || histogram->histograms[0]->params.L.z > 0.00001 ||
            histogram->histograms[0]->params.L.x < -0.00001 || histogram->histograms[0]->params.L.y < -0.00001 || histogram->histograms[0]->params.L.z < -0.00001)
        {
            data->histograms[0]->params.L = histogram->histograms[0]->params.L;
            data->histograms[0]->params.LErr = histogram->histograms[0]->params.LErr;
        }
        likelihoodArray = nbSystemLikelihood(st, ctx, data, histogram, method);
        likelihood         = likelihoodArray[0];
        likelihood_EMD     = likelihoodArray[1];
        likelihood_Mass    = likelihoodArray[2];
        likelihood_Beta    = likelihoodArray[3];
        likelihood_Vel     = likelihoodArray[4];
        likelihood_BetaAvg = likelihoodArray[5];
        likelihood_VelAvg  = likelihoodArray[6];
        likelihood_Dist    = likelihoodArray[7];
        likelihood_PM_dec  = likelihoodArray[8];
        likelihood_PM_ra   = likelihoodArray[9];
        likelihood_Momentum  = likelihoodArray[10];

        /*
          Used to fix Windows platform issues.  Windows' infinity is expressed as:
          1.#INF00000, -1.#INF00000, or 0.#INF000000.  The server reads these as -1, 1, and 0
          respectively, accounting for the sign change.  Thus, I have changed overflow
          infinities (not errors) to be the worst case.  The worst case is now the actual
          worst thing that can happen.

        * It previous returned the worse case when the likelihood == 0. 
        * Changed it to be best case, 1e-9 which has been added in nbody_defaults.h
        */
        if (likelihood > DEFAULT_WORST_CASE || likelihood < (-1 * DEFAULT_WORST_CASE) || isnan(likelihood))
        {
            likelihood = DEFAULT_WORST_CASE;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
        }
        else if(likelihood == 0.0)
        {
#pragma GCC diagnostic pop
            likelihood = DEFAULT_BEST_CASE;
        }

        /* this checks to see if the likelihood is an improvement */
        if(mw_fabs(likelihood) < mw_fabs(st->bestLikelihood))
        {
            st->bestLikelihood = likelihood;

            st->bestLikelihood_EMD = likelihood_EMD;

            st->bestLikelihood_Mass = likelihood_Mass;

            if (st->useBetaDisp)
            {
                st->bestLikelihood_Beta = likelihood_Beta;
            }
            else st->bestLikelihood_Beta = 0.0;

            if (st->useVelDisp)
            {
                st->bestLikelihood_Vel = likelihood_Vel;
            }
            else st->bestLikelihood_Vel = 0.0;

            if (st->useBetaComp)
            {
                st->bestLikelihood_BetaAvg = likelihood_BetaAvg;
            }
            else st->bestLikelihood_BetaAvg = 0.0;

            if (st->useVlos)
            {
                st->bestLikelihood_VelAvg = likelihood_VelAvg;
            }
            else st->bestLikelihood_VelAvg = 0.0;

            if (st->useDist)
            {
                st->bestLikelihood_Dist = likelihood_Dist;
            }
            else st->bestLikelihood_Dist = 0.0;

            if (st->usePropMot)
            {
                st->bestLikelihood_PM_dec = likelihood_PM_dec;
                st->bestLikelihood_PM_ra  = likelihood_PM_ra;
            }
            else 
            {
                st->bestLikelihood_PM_dec = 0.0;
                st->bestLikelihood_PM_ra  = 0.0;
            }

            if (st->useMomentum)
            {
                st->bestLikelihood_Momentum = likelihood_Momentum;
            }
            else
            {
                st->bestLikelihood_Momentum = 0.0;
            }

            /* Calculating the time that the best likelihood occurred */
            st->bestLikelihood_time = ((real) st->step / (real) ctx->nStep) * ctx->timeEvolve;
            
            /* checking how many times the likelihood was improved */
            st->bestLikelihood_count++;
            
            /* if it is an improvement then write out this histogram */
            if (nbf->histoutFileName)
            {
                nbWriteHistogram(nbf->histoutFileName, ctx, st, histogram);
            }
            
            /* if we are creating an out file, store the body tab */
            if(nbf->outFileName)
            {
                memcpy(st->bestLikelihoodBodyTab, st->bodytab, st->nbody * sizeof(Body));
            }
        }
    }
    
    if (histogram != NULL)
    {
        for (int i = 0; i < 8; i++)
        {
            free(histogram->histograms[i]);
        }
        free(histogram);
    }

    return NBODY_SUCCESS;
    
}

/* Advance velocity by half a timestep */
static inline void bodyAdvanceVel(Body* p, const mwvector a, const real dtHalf)
{
    mwvector dv = ZERO_VECTOR;

    dv = mw_mulvs(a, dtHalf);   /* get velocity increment */
    mw_incaddv(Vel(p), dv);     /* advance v by 1/2 step */
}

/* Advance body position by 1 timestep */
static inline void bodyAdvancePos(Body* p, const real dt)
{
    mwvector dr = ZERO_VECTOR;
    
    dr = mw_mulvs(Vel(p), dt);  /* get position increment */
    mw_incaddv(Pos(p), dr);     /* advance r by 1 step */
}

static inline void advancePosVel(NBodyState* st, const int nbody, const real dt, const mwvector acc_i)
{
    int i;
    real dtHalf = 0.5 * dt;
    Body* bodies = mw_assume_aligned(st->bodytab, 16);
    const mwvector* accs = mw_assume_aligned(st->acctab, 16);

  #ifdef _OPENMP
    #pragma omp parallel for private(i) shared(bodies, accs) schedule(dynamic, 4096 / sizeof(accs[0]))
  #endif
    for (i = 0; i < nbody; ++i)
    {
        bodyAdvanceVel(&bodies[i], mw_addv(accs[i], acc_i), dtHalf);
        bodyAdvancePos(&bodies[i], dt);
    }

}

static inline void advancePosVel_LMC(NBodyState* st, const real dt, const mwvector acc, const mwvector acc_i)
{
    real dtHalf = 0.5 * dt;
    mwvector dr = ZERO_VECTOR;
    mwvector dv = ZERO_VECTOR;

    dr = mw_mulvs(st->LMCvel,dt);
    mw_incaddv(st->LMCpos,dr);

    mwvector acc_total = mw_addv(acc, acc_i);
    dv = mw_mulvs(acc_total, dtHalf);
    mw_incaddv(st->LMCvel,dv);
    
}

static inline void advanceVelocities(NBodyState* st, const int nbody, const real dt, const mwvector acc_i1)
{
    int i;
    real dtHalf = 0.5 * dt;
    Body* bodies = mw_assume_aligned(st->bodytab, 16);
    const mwvector* accs = mw_assume_aligned(st->acctab, 16);

  #ifdef _OPENMP
    #pragma omp parallel for private(i) schedule(dynamic, 4096 / sizeof(accs[0]))
  #endif
    for (i = 0; i < nbody; ++i)      /* loop over all bodies */
    {
        bodyAdvanceVel(&bodies[i], mw_addv(accs[i], acc_i1), dtHalf);
    }
}

static inline void advanceVelocities_LMC(NBodyState* st, const real dt, const mwvector acc, const mwvector acc_i)
{
    real dtHalf = 0.5 * dt;
    mwvector dv = ZERO_VECTOR;

    mwvector acc_total = mw_addv(acc, acc_i);
    dv = mw_mulvs(acc_total, dtHalf);
    mw_incaddv(st->LMCvel,dv);
}


/* stepSystem: advance N-body system one time-step. */
NBodyStatus nbStepSystemPlain(const NBodyCtx* ctx, NBodyState* st, const mwvector acc_i, const mwvector acc_i1)
{
    NBodyStatus rc;
    mwvector acc_LMC = ZERO_VECTOR;
    
    const real dt = ctx->timestep;
    
    real barTime = st->step * dt - st->previousForwardTime;

#if BOINC_APPLICATION
    rc = nbCheckBoincStatus(ctx, st, 1);
    if (nbStatusIsFatal(rc))
        return rc;
#endif

#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    /* Stage C (Cache: MISS): run full GPU Phase 2 step vs exact CPU reference step with clean rollback. */
    if (nbGpuPhase2IsActive() && nbGpuPhase2StageCPending())
    {
        const real savedRsize = st->tree.rsize;
        const mwbool savedIncest = st->treeIncest;
        const mwbool savedStructErr = st->tree.structureError;

        int gpuOk = (nbGpuPhase2LeapfrogPosVel(ctx, st, acc_i) == 0);
        if (ctx->LMC)
        {
            acc_LMC = mw_addv(nbExtAcceleration(&ctx->pot, st->LMCpos, barTime),
                              dynamicalFriction_LMC(&ctx->pot, st->LMCpos, st->LMCvel,
                                                    ctx->LMCmass, ctx->LMCDynaFric, barTime, ctx->coulomb_log));
            advancePosVel_LMC(st, dt, acc_LMC, acc_i);
        }

        double gpuRsize = 0.0;
        int gpuIncest = 0, gpuCrFallback = 0, gpuStructErr = 0;
        if (gpuOk)
        {
            gpuOk = (nbGpuPhase2RunStepForStageC(ctx, st, acc_i1,
                                                 &gpuRsize, &gpuIncest,
                                                 &gpuCrFallback, &gpuStructErr) == 0);
        }

        /* Run exact CPU reference step from untouched pre-step bodytab/acctab. */
        st->tree.rsize = savedRsize;
        st->treeIncest = savedIncest;
        st->tree.structureError = savedStructErr;
        advancePosVel(st, st->nbody, dt, acc_i);
        rc = nbGravMapCpuRef(ctx, st);
        advanceVelocities(st, st->nbody, dt, acc_i1);
        if (ctx->LMC)
        {
            acc_LMC = mw_addv(nbExtAcceleration(&ctx->pot, st->LMCpos, barTime),
                              dynamicalFriction_LMC(&ctx->pot, st->LMCpos, st->LMCvel,
                                                    ctx->LMCmass, ctx->LMCDynaFric, barTime, ctx->coulomb_log));
            advanceVelocities_LMC(st, dt, acc_LMC, acc_i1);
        }

        if (!gpuOk || gpuStructErr || nbStatusIsFatal(rc))
        {
            nbGpuPhase2AbortStageC(!gpuOk ? "Phase 2 Stage C GPU step/download error" :
                                   gpuStructErr ? "Phase 2 Stage C GPU structure error" :
                                   "fatal CPU reference step status");
        }
        else
        {
            (void) nbGpuPhase2FinishStageCStep(ctx, st, gpuRsize, gpuIncest, gpuCrFallback, savedIncest);
        }

        st->step++;
        #ifdef NBODY_BLENDER_OUTPUT
            blenderPrintBodies(st, ctx);
            printf("Frame: %d\n", (int)(st->step));
        #endif
        return rc;
    }
#endif

#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    const int doProf = nbOclProfileEnabled();
    double tLf = 0.0;
    if (mw_unlikely(doProf))
        tLf = nbOclProfileNowMs();
#endif

#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    if (nbGpuPhase2IsActive())
    {
        if (nbGpuPhase2LeapfrogPosVel(ctx, st, acc_i) != 0)
        {
            NBodyStatus syncRc = nbGpuPhase2SyncToHost(ctx, st, 1, 1);
            if (nbStatusIsFatal(syncRc))
                return syncRc;
            advancePosVel(st, st->nbody, dt, acc_i);
        }
    }
    else
#endif
    {
        advancePosVel(st, st->nbody, dt, acc_i);   /* acc_i and acc_i1 are accelerations due to the shifting Milky Way */
    }
    if(ctx->LMC){
	acc_LMC = mw_addv(nbExtAcceleration(&ctx->pot, st->LMCpos, barTime), dynamicalFriction_LMC(&ctx->pot, st->LMCpos, st->LMCvel, ctx->LMCmass, ctx->LMCDynaFric, barTime, ctx->coulomb_log));
        advancePosVel_LMC(st, dt, acc_LMC, acc_i);
    }
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    if (mw_unlikely(doProf))
        nbOclProfileAddLeapfrogMs(nbOclProfileNowMs() - tLf);
#endif
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    int gpuVelDone = 0;
    if (nbGpuPhase2IsActive())
    {
        rc = nbGpuPhase2GravStep(ctx, st, 1, acc_i1, &gpuVelDone);
    }
    else
#endif
    {
        rc = nbGravMap(ctx, st);
    }
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    if (mw_unlikely(doProf))
        tLf = nbOclProfileNowMs();
#endif
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    if (gpuVelDone)
    {
        /* Already fused into nbExtAndLmcAdd on GPU */
    }
    else if (nbGpuPhase2IsActive())
    {
        if (nbGpuPhase2LeapfrogVel(ctx, st, acc_i1) != 0)
        {
            NBodyStatus syncRc = nbGpuPhase2SyncToHost(ctx, st, 1, 1);
            if (nbStatusIsFatal(syncRc))
                return syncRc;
            advanceVelocities(st, st->nbody, dt, acc_i1);
        }
    }
    else
#endif
    {
        advanceVelocities(st, st->nbody, dt, acc_i1);
    }
    if(ctx->LMC){
	acc_LMC = mw_addv(nbExtAcceleration(&ctx->pot, st->LMCpos, barTime), dynamicalFriction_LMC(&ctx->pot, st->LMCpos, st->LMCvel, ctx->LMCmass, ctx->LMCDynaFric, barTime, ctx->coulomb_log));
        advanceVelocities_LMC(st, dt, acc_LMC, acc_i1);
    }
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    if (mw_unlikely(doProf))
        nbOclProfileAddLeapfrogMs(nbOclProfileNowMs() - tLf);
#endif

//    mw_printf("(%.15f) LMC position: [%.15f,%.15f,%.15f] | ",(int)(st->step)*(ctx->timestep),X(st->LMCpos[0]),Y(st->LMCpos[0]),Z(st->LMCpos[0]));
//    mw_printf("LMC velocity: [%.15f,%.15f,%.15f]\n",X(st->LMCvel[0]),Y(st->LMCvel[0]),Z(st->LMCvel[0]));

    st->step++;
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    /* If an overflow CPU task was just promoted onto GPU during nbGravMap, upgrade it into GPU Phase 2 now. */
    if (!nbStatusIsFatal(rc))
    {
        (void) nbGpuPhase2TryPromote(ctx, st);
    }
#endif
    #ifdef NBODY_BLENDER_OUTPUT
        blenderPrintBodies(st, ctx);
        printf("Frame: %d\n", (int)(st->step));
    #endif

    return rc;
}

NBodyStatus nbRunSystemPlain(const NBodyCtx* ctx, NBodyState* st, const NBodyFlags* nbf)
{
    NBodyBestLikeCache blCache;
    memset(&blCache, 0, sizeof(blCache));
   
    if (ctx->LMC){
        //These values are set in nbody_orbit_integrator.c. In the event of a checkpoint, these values are already stored, so running this code would reset them to NULL pointers.
        if (!st->shiftByLMC) {
            mwvector* shiftLMC;
            size_t sizeLMC;
            mwvector LMCx = ZERO_VECTOR;
            mwvector LMCv = ZERO_VECTOR;

            getLMCArray(&shiftLMC, &sizeLMC);
            setLMCShiftArray(st, shiftLMC, sizeLMC);
            getLMCPosVel(&LMCx, &LMCv);
            setLMCPosVel(st, LMCx, LMCv);
        }
    }

    NBodyStatus rc = NBODY_SUCCESS;
#if BOINC_APPLICATION
    rc |= nbCheckBoincStatus(ctx, st, 0);
    if (nbStatusIsFatal(rc))
        return rc;
#endif
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    if (nbGpuPhase2TryBegin(ctx, st))
    {
        mwvector zeroAcc = ZERO_VECTOR;
        rc |= nbGpuPhase2GravStep(ctx, st, 0, zeroAcc, NULL);
    }
    else
    {
        rc |= nbGravMap(ctx, st); /* Calculate accelerations for 1st step this episode */
    }
#else
    rc |= nbGravMap(ctx, st); /* Calculate accelerations for 1st step this episode */
#endif
    if (nbStatusIsFatal(rc))
        return rc;

    #ifdef NBODY_BLENDER_OUTPUT
        if(mkdir("./frames", S_IRWXU | S_IRWXG) < 0)
        {
          return NBODY_ERROR;
        }
        deleteOldFiles(st);
        mwvector startCmPos = ZERO_VECTOR;
        mwvector perpendicularCmPos = ZERO_VECTOR;
        mwvector nextCmPos = ZERO_VECTOR;
        nbFindCenterOfMass(&startCmPos, st);
        perpendicularCmPos=startCmPos;
    #endif
        
    real curStep = st->step;
    real Nstep = ctx->nStep;
    
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wfloat-equal"
    if(st->bestLikelihood == 0.0)
    {
        st->bestLikelihood = DEFAULT_WORST_CASE; //initializing it.
    }
    #pragma GCC diagnostic pop
    while (st->step < ctx->nStep)
    {
        #ifdef NBODY_BLENDER_OUTPUT
            nbFindCenterOfMass(&nextCmPos, st);
            blenderPossiblyChangePerpendicularCmPos(&nextCmPos,&perpendicularCmPos,&startCmPos);
        #endif
            
        /* if one needs to add run time options, here is the place to do it
         * this will not run on client side. and provides a good environment
         * to add options without bogging down the client side application
         */    
        #ifdef NBODY_DEV_OPTIONS
            if(ctx->MultiOutput)
            {   
                dev_write_outputs(ctx, st, nbf, ctx->OutputFreq);
            }
                
        #endif
        if(!ctx->LMC) {
            mwvector zero = ZERO_VECTOR;
            SET_VECTOR(zero,0,0,0);
            rc |= nbStepSystemPlain(ctx, st, zero, zero); 
        } else {
            rc |= nbStepSystemPlain(ctx, st, st->shiftByLMC[st->step], st->shiftByLMC[st->step+1]);
        }

        curStep = st->step;
        
        if(curStep / Nstep >= ctx->BestLikeStart && ctx->useBestLike)
        {
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
            if (nbGpuPhase2IsActive())
            {
                rc |= nbGpuPhase2SyncToHost(ctx, st, 0, 0);
                if (nbStatusIsFatal(rc))
                {
                    nbBestLikeCacheFree(&blCache);
                    return rc;
                }
            }
#endif
            get_likelihood(ctx, st, nbf, &blCache);
        }
    
        if (nbStatusIsFatal(rc))   /* advance N-body system */
        {
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
            if (nbGpuPhase2IsActive())
                (void) nbGpuPhase2SyncToHost(ctx, st, 1, 1);
#endif
            nbBestLikeCacheFree(&blCache);
            return rc;
        }

        rc |= nbCheckpoint(ctx, st);
        if (nbStatusIsFatal(rc))
        {
            nbBestLikeCacheFree(&blCache);
            return rc;
        }
        /* We report the progress at step + 1. 0 is the original
           center of mass. */
        nbReportProgress(ctx, st);
#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
        if (nbGpuPhase2IsActive())
        {
            if (nbSceneHasAttachedViewer(st))
            {
                rc |= nbGpuPhase2SyncToHost(ctx, st, 0, 0);
                if (nbStatusIsFatal(rc))
                {
                    nbBestLikeCacheFree(&blCache);
                    return rc;
                }
                nbUpdateDisplayedBodies(ctx, st);
            }
        }
        else
        {
            nbUpdateDisplayedBodies(ctx, st);
        }
#else
        nbUpdateDisplayedBodies(ctx, st);
#endif
    }

#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
    if (nbGpuPhase2IsActive())
    {
        rc |= nbGpuPhase2SyncToHost(ctx, st, 1, 1);
        if (nbStatusIsFatal(rc))
        {
            nbBestLikeCacheFree(&blCache);
            return rc;
        }
    }
#endif
    
    nbBestLikeCacheFree(&blCache);

    #ifdef NBODY_BLENDER_OUTPUT
        blenderPrintMisc(st, ctx, startCmPos, perpendicularCmPos);
    #endif


    return nbWriteFinalCheckpoint(ctx, st);
}

