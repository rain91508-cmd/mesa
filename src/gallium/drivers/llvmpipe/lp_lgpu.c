/*
 * lp_lgpu.c — LGPU_SIM environment flag (Mesa LGPU sim plan, S1)
 * and the shims' shared atomic provider (bus-atomic landing).
 */

#include "lp_lgpu.h"
#include "lp_lgpu_interp.h"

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

static uint64_t
lp_lgpu_amo_apply(uint64_t o, unsigned amo_op, uint64_t r,
                  unsigned size)
{
   if (size == 4) {
      const uint32_t o32 = (uint32_t)o, r32 = (uint32_t)r;
      uint32_t n32 = o32;
      switch (amo_op) {
      case 0x00: n32 = o32 + r32; break;          /* add  */
      case 0x01: n32 = r32; break;                /* swap */
      case 0x04: n32 = o32 ^ r32; break;          /* xor  */
      case 0x08: n32 = o32 | r32; break;          /* or   */
      case 0x0C: n32 = o32 & r32; break;          /* and  */
      case 0x10: n32 = (int32_t)o32 < (int32_t)r32 ? o32 : r32; break;
      case 0x14: n32 = (int32_t)o32 > (int32_t)r32 ? o32 : r32; break;
      case 0x18: n32 = o32 < r32 ? o32 : r32; break;
      case 0x1C: n32 = o32 > r32 ? o32 : r32; break;
      default: break;  /* unreachable: the interpreter validated */
      }
      return n32;
   }
   uint64_t nv = o;
   switch (amo_op) {
   case 0x00: nv = o + r; break;
   case 0x01: nv = r; break;
   case 0x04: nv = o ^ r; break;
   case 0x08: nv = o | r; break;
   case 0x0C: nv = o & r; break;
   case 0x10: nv = (int64_t)o < (int64_t)r ? o : r; break;
   case 0x14: nv = (int64_t)o > (int64_t)r ? o : r; break;
   case 0x18: nv = o < r ? o : r; break;
   case 0x1C: nv = o > r ? o : r; break;
   default: break;  /* unreachable: the interpreter validated */
   }
   return nv;
}

/* The memory side of this layer is host memory itself: the SLM
 * aperture resolves to the workgroup's SLM buffer (the shim's
 * per-workgroup buffer — the SLM unit executing), every other
 * address is the host-memory word. Either way the RMW is one
 * host-atomic compare-exchange loop on that word, so workgroups
 * running concurrently on llvmpipe's thread pool cannot
 * interleave a load and a store the way the interpreter's old
 * load/compute/store sequence could. Returns the old value. */
uint64_t
lp_lgpu_host_atomic(void *opaque, struct lp_lgpu_warp_state *w,
                    uint64_t addr, unsigned amo_op, unsigned size,
                    uint64_t operand)
{
   (void)opaque;
   uint8_t *p;
   if (addr >= LP_LGPU_SLM_APERTURE_BASE &&
       addr < LP_LGPU_SLM_APERTURE_BASE + w->slm_size && w->slm)
      p = w->slm + (addr - LP_LGPU_SLM_APERTURE_BASE);
   else
      p = (uint8_t *)(uintptr_t)addr;

   if (size == 4) {
      uint32_t *q = (uint32_t *)(void *)p;
      uint32_t o = __atomic_load_n(q, __ATOMIC_SEQ_CST);
      for (;;) {
         uint32_t n = (uint32_t)lp_lgpu_amo_apply(o, amo_op, operand, 4);
         if (__atomic_compare_exchange_n(q, &o, n, false,
                                         __ATOMIC_SEQ_CST,
                                         __ATOMIC_SEQ_CST))
            return o;
      }
   }
   uint64_t *q = (uint64_t *)(void *)p;
   uint64_t o = __atomic_load_n(q, __ATOMIC_SEQ_CST);
   for (;;) {
      uint64_t n = lp_lgpu_amo_apply(o, amo_op, operand, 8);
      if (__atomic_compare_exchange_n(q, &o, n, false,
                                      __ATOMIC_SEQ_CST,
                                      __ATOMIC_SEQ_CST))
         return o;
   }
}
