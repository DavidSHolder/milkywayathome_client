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

#ifndef _NBODY_TREE_H_
#define _NBODY_TREE_H_

#include "nbody_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct
{
    real    x;
    real    y;
    real    z;
    real    mass;
    int32_t subp[NSUB]; /* 0 = empty, >0 = cell index (1 = root), <0 = -(bodyIdx + 1) */
} NBCompactCell;        /* Exact 64 bytes (1 cache line) in double precision */

NBodyStatus nbMakeTree(const NBodyCtx*, NBodyState*);         /* construct threaded tree + quads */
NBodyStatus nbMakeTreeNoThread(const NBodyCtx*, NBodyState*); /* construct octree + CofM without threading/quads */
NBodyStatus nbMakeTreeNoThreadOrdered(const NBodyCtx*, NBodyState*, const int32_t* insertOrder, int32_t orderCount);
NBodyStatus nbMakeCompactTreeOrdered(const NBodyCtx*, NBodyState*, const int32_t* insertOrder, int32_t orderCount);
const NBCompactCell* nbGetCompactCells(const real** outRcrit2, int32_t* outNCells);
void nbFreeCompactTreePool(void);                             /* release persistent compact 32-bit cell pool */
void nbFreeCellSlabPool(void);                                /* release persistent NBodyCell slab pool */

#if 0
void registerFindRCrit(lua_State* luaSt);
#endif


#ifdef __cplusplus
}
#endif

#endif /* _NBODY_TREE_H_ */

