/*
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

#ifndef _NBODY_GRAV_H_
#define _NBODY_GRAV_H_

#include "nbody_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* compute force on all the bodies */
NBodyStatus nbGravMap(const NBodyCtx* ctx, NBodyState* st);
int nbCpuUseAvx2(void);
int nbCpuUseAvx512ForSetup(void);
void nbResetFlatTree(void);

#if (defined(_WIN32) || defined(__linux__)) && DOUBLEPREC
int nbOclProfileEnabled(void);
double nbOclProfileNowMs(void);
void nbOclProfileAddLeapfrogMs(double ms);
void nbOclProfileReport(void);
void nbGpuPreinitAsyncStart(void);
int nbGpuProbe(void);
int nbGpuPhase2TryBegin(const NBodyCtx* ctx, NBodyState* st);
int nbGpuPhase2TryPromote(const NBodyCtx* ctx, NBodyState* st);
int nbGpuPhase2IsActive(void);
NBodyStatus nbGpuPhase2SyncToHost(const NBodyCtx* ctx, NBodyState* st, int deactivate, int syncAcc);
NBodyStatus nbGpuPhase2GravStep(const NBodyCtx* ctx, NBodyState* st,
                                int doLeapfrogVel, mwvector acc_i1, int* outVelDone);
int nbGpuPhase2LeapfrogPosVel(const NBodyCtx* ctx, NBodyState* st, mwvector acc_i);
int nbGpuPhase2LeapfrogVel(const NBodyCtx* ctx, NBodyState* st, mwvector acc_i1);
int nbGpuPhase2StageCPending(void);
NBodyStatus nbGravMapCpuRef(const NBodyCtx* ctx, NBodyState* st);
int nbGpuPhase2RunStepForStageC(const NBodyCtx* ctx, NBodyState* st, mwvector acc_i1,
                                double* outGpuRsize, int* outGpuIncest,
                                int* outGpuCrFallback, int* outGpuStructErr);
int nbGpuPhase2FinishStageCStep(const NBodyCtx* ctx, NBodyState* st,
                                double gpuRsize, int gpuIncest, int gpuCrFallback,
                                mwbool savedIncest);
void nbGpuPhase2AbortStageC(const char* reason);
#endif

#ifdef __cplusplus
}
#endif

#endif /* _NBODY_GRAV_H_ */

