/*
 * lp_lgpu.c — LGPU_SIM environment flag (Mesa LGPU sim plan, S1).
 */

#include "lp_lgpu.h"

#include <stdlib.h>

bool
lp_lgpu_sim_enabled(void)
{
   /* Read once and cached. The benign race on first use can only ever
    * compute the same value twice. */
   static int cached = -1;
   if (cached < 0)
      cached = getenv("LGPU_SIM") != NULL ? 1 : 0;
   return cached != 0;
}
