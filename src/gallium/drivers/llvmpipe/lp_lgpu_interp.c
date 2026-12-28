/*
 * lp_lgpu_interp.c — LGPU Xlgpu warp interpreter (Mesa LGPU sim,
 * S1 + S2). See lp_lgpu_interp.h for the execution model. Encodings
 * of the Xlgpu custom instructions match isa/lgpu_isa.py in the LGPU
 * repo exactly (via the generated lgpu_enc.h). The base is RV32GC
 * with the Zfinx/Zdinx/Zhinx/Zhinxmin FP family on the x register
 * file (Landing 1 pivot) and memory goes through the section-6
 * region table; the OP-FP + fmadd set and the interp instruction
 * cover what the NIR translator's RISC-V output uses.
 */

#include "lp_lgpu_interp.h"

#if defined(__x86_64__) && defined(__SSE__)
#include <xmmintrin.h>
/* The interpreter's C float arithmetic must observe strict IEEE
 * semantics except where the FP32 OP-FP contract flushes denormals
 * explicitly in software (ftz_s below, ruling 2026-12-25), but the
 * host thread's MXCSR may carry FTZ/DAZ set by the driver's own JIT
 * setup. Every slice therefore runs with FTZ+DAZ cleared and the
 * caller's state restored on exit, so the only flushing is the
 * explicit OP-FP one. Without this, denormal operands and results
 * silently flush inside interpreter helpers (observed: SFU
 * log2/sin returning the x==0 result for all denormal inputs; the
 * SFU contract, f64/f16 arithmetic, fsgnj and fclass stay strict). */
#define LGPU_MXCSR_SAVE(var) const unsigned var = _mm_getcsr()
#define LGPU_MXCSR_STRICT() _mm_setcsr(_mm_getcsr() & ~0x8040u)
#define LGPU_MXCSR_RESTORE(var) _mm_setcsr(var)
#else
#define LGPU_MXCSR_SAVE(var) const unsigned var = 0
#define LGPU_MXCSR_STRICT() do { } while (0)
#define LGPU_MXCSR_RESTORE(var) do { } while (0)
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Xlgpu encodings come from lgpu_enc.h, generated from the LGPU
 * repo's isa/lgpu_isa.py (the single source of truth). The S1 local
 * names are kept as aliases of the generated constants. */
#include "lgpu_enc.h"
#define OP_CUSTOM0 LGPU_OP_CUSTOM0
#define OP_CUSTOM1 LGPU_OP_CUSTOM1
#define SETRECON_FUNCT7 LGPU_SETRECON_FUNCT7
#define MASKCTL_FUNCT7 LGPU_MASKCTL_FUNCT7
#define KILL_FUNCT3 LGPU_KILL_FUNCT3
#define ENDPGM_FUNCT3 LGPU_ENDPGM_FUNCT3
#define GFXIO_FUNCT7 LGPU_GFXIO_FUNCT7
#define RTWRITE_FUNCT3 LGPU_RTWRITE_FUNCT3
#define ZWRITE_FUNCT3 LGPU_ZWRITE_FUNCT3
#define FBFETCH_FUNCT3 LGPU_FBFETCH_FUNCT3
#define STWRITE_FUNCT3 LGPU_STWRITE_FUNCT3
#define SMASKWRITE_FUNCT3 LGPU_SMASKWRITE_FUNCT3
#define INTERP_FUNCT7 LGPU_INTERP_FUNCT7
#define SYNC_FUNCT7     LGPU_SYNC_FUNCT7
#define SYNCWARP_FUNCT3 LGPU_SYNCWARP_FUNCT3
#define BARWG_FUNCT3    LGPU_BARWG_FUNCT3
#define FENCE_ACQ_FUNCT7    LGPU_FENCE_ACQ_FUNCT7
#define FENCE_REL_FUNCT7    LGPU_FENCE_REL_FUNCT7
#define FENCE_ACQREL_FUNCT7 LGPU_FENCE_ACQREL_FUNCT7

#define RECON_NONE 0xFFFFFFFFu
#define SETRECON_BREAK_FUNCT7 LGPU_SETRECON_BREAK_FUNCT7
#define SETRECON_CONTINUE_FUNCT7 LGPU_SETRECON_CONTINUE_FUNCT7
#define SETRECON_BREAK_FAR_FUNCT7 LGPU_SETRECON_BREAK_FAR_FUNCT7
#define SETRECON_CONTINUE_FAR_FUNCT7 LGPU_SETRECON_CONTINUE_FAR_FUNCT7
#define SETRECON_XFAR_FUNCT7 LGPU_SETRECON_XFAR_FUNCT7
#define SETRECON_BREAK_XFAR_FUNCT7 LGPU_SETRECON_BREAK_XFAR_FUNCT7
#define SETRECON_CONTINUE_XFAR_FUNCT7 LGPU_SETRECON_CONTINUE_XFAR_FUNCT7
#define SETRECON_WIDE_HI_FUNCT7 LGPU_SETRECON_WIDE_HI_FUNCT7
#define SETRECON_WIDE_FUNCT7 LGPU_SETRECON_WIDE_FUNCT7
#define SETRECON_BREAK_WIDE_FUNCT7 LGPU_SETRECON_BREAK_WIDE_FUNCT7
#define SETRECON_CONTINUE_WIDE_FUNCT7 LGPU_SETRECON_CONTINUE_WIDE_FUNCT7
/* Hang guard, not a contract: the S5 fractal FS runs up to ~200k
 * warp steps per stamp in the worst (long-march) case, times the
 * serialization of divergent sides, so the S1-era 1M bound faults
 * legitimate stamps. The bound counts steps since the warp's last
 * bar.wg arrival, not cumulative dispatch steps: a persistent
 * global-sync kernel (the BVH PLOC build: one dispatch, ~100+
 * phases, idle workgroups spinning in fetch_task while the phase
 * owner works) legitimately executes far more than 32M cumulative
 * warp steps, most of them waiting. Barrier arrival is the
 * progress witness the guard can see; a warp stuck between
 * barriers -- including one spinning on a device-scope counter
 * whose producer never arrives -- still faults at 32M.  Recursive ray tracing at depth 13
 * (recursiveTraces_*_13, real call carriage) legitimately
 * exceeds 32M warp steps between barriers -- divergent
 * traversal serialization across 13 nested traces -- and
 * passes at 64M; the guard doubles, hang detection latency
 * with it. */
#define MAX_WARP_STEPS 64000000u
/* Slice quantum: a warp spinning on a device-scope counter (the
 * BVH build kernels' global-sync phases) must not monopolise its
 * host thread or starve sibling warps of its workgroup. Returning
 * to the scheduler at this interval lets siblings run and lets
 * the shim yield the host thread to peer workgroups. This is a
 * scheduling bound only; MAX_WARP_STEPS remains the hang guard. */
#define WARP_SLICE_STEPS 65536u


/* The mask/PC-stack frame type lives in the header: warp_state
 * embeds the saved stack for bar.wg suspension (S4). Depth equals
 * the warp width (ADR-0009): every nesting level's restore mask is
 * a proper subset of its parent's, so depth 32 is unreachable
 * overflow. */
#define MASK_STACK_MAX LP_LGPU_MASK_STACK_MAX

static int64_t
sext(uint64_t v, unsigned bits)
{
   const uint64_t sign = 1ull << (bits - 1);
   return (int64_t)((v ^ sign) - sign);
}

/* ------------------------------------------------------------------ */
/* Transposed SoA per-lane stack layout (Q13, HW shape).
 *
 * Guest-visible stack addresses are unchanged: lane l's stack is
 * the logical contiguous range [stack_gpu_base + l*stack_stride,
 * stack_gpu_base + (l+1)*stack_stride), sp starts at its top, and
 * frame offsets, spills, allocas, call frames and private-array
 * addressing all keep ordinary contiguous arithmetic. The
 * transposition lives below the guest address, in the memory
 * path, exactly as a CUDA-style local-memory window interleaves
 * in the LSU: the physical backing of one warp slice stores the
 * lanes' stacks word-interleaved, so the 4-byte word at logical
 * offset o (a multiple of 4) in lane l sits at physical offset
 * (o/4)*(lanes*4) + l*4 within the slice. Same-offset accesses
 * from every lane of the warp therefore touch one contiguous
 * lanes*4-byte row (128 B at warp width 32) and coalesce, where
 * the old contiguous-per-lane backing scattered them a stride
 * apart. Bytes inside a word keep their order; an access that
 * crosses a logical word boundary (unaligned, or an 8-byte AMO)
 * gathers/scatters byte-wise through the same mapping, so every
 * byte of the arena maps bijectively and no access form changes
 * semantics. The mapping is a pure function of the guest offset
 * within the arena: warp slice = off / (lanes*stride), lane and
 * within-lane offset from the remainder.
 *
 * Binding contract (every shim): local_stack_* covers the whole
 * stack arena (all warp slices), stack_stride is a multiple of
 * 4, local_stack_size is a whole number of warp slices, and
 * stack_gpu_base names this warp's slice inside the arena.
 * stack_lanes is the lane count of one slice: the warp width
 * (32) everywhere except the GS shim's 4-primitive packing,
 * whose arena bound is priced on 4 lanes; 0 reads as the warp
 * width. A binding outside the contract falls back to the
 * contiguous backing rather than mapping non-bijectively.
 * ------------------------------------------------------------------ */

static inline unsigned
stack_lanes_of(struct lp_lgpu_warp_state *w)
{
   return w->stack_lanes ? w->stack_lanes : LP_LGPU_WARP_WIDTH;
}

static inline bool
stack_transposed(struct lp_lgpu_warp_state *w)
{
   const unsigned lanes = stack_lanes_of(w);
   if (!w->local_stack_size || !w->stack_stride ||
       (w->stack_stride & 3u) || lanes > LP_LGPU_WARP_WIDTH)
      return false;
   /* The slice divisibility of local_stack_size and the slice
    * alignment of stack_gpu_base are the binding contract above
    * (every shim provisions whole slices); only the cheap
    * guards run per access. */
   const uint64_t slice = (uint64_t)lanes * w->stack_stride;
   const uint32_t base_off = w->stack_gpu_base - w->local_stack_addr;
   return (uint64_t)base_off + slice <= w->local_stack_size;
}

/* True when [addr, addr+size) lies wholly in the transposed
 * stack arena; *off receives the guest offset in the arena. */
static inline bool
stack_range(struct lp_lgpu_warp_state *w, uint32_t addr,
            unsigned size, uint32_t *off)
{
   if (!stack_transposed(w))
      return false;
   const uint32_t o = addr - w->local_stack_addr;
   if (o >= w->local_stack_size || size > w->local_stack_size - o)
      return false;
   *off = o;
   return true;
}

/* Physical backing offset of the arena byte at guest offset off
 * (generic form, any lane/warp; the own-lane fast paths below
 * avoid the divisions). */
static inline uint32_t
stack_host_off(struct lp_lgpu_warp_state *w, uint32_t off)
{
   const unsigned lanes = stack_lanes_of(w);
   const uint32_t slice = lanes * w->stack_stride;
   const uint32_t warp = off / slice;
   const uint32_t rem = off - warp * slice;
   const unsigned lane = rem / w->stack_stride;
   const uint32_t within = rem - lane * w->stack_stride;
   return warp * slice + (within >> 2) * (lanes * 4u) +
          lane * 4u + (within & 3u);
}

/* Gather size (1/2/4) stack bytes at addr into *out. The lane
 * argument is the executing lane when known (-1 otherwise): an
 * access inside that lane's own stack -- the translator's slot
 * traffic, the common case -- maps division-free. Returns false
 * when addr is not wholly inside the transposed arena. */
static inline bool
stack_load(struct lp_lgpu_warp_state *w, uint32_t addr,
           unsigned size, int lane, uint32_t *out)
{
   if (!stack_transposed(w))
      return false;
   const unsigned lanes = stack_lanes_of(w);
   if (lane >= 0 && (unsigned)lane < lanes) {
      const uint32_t base = w->stack_gpu_base +
                            (unsigned)lane * w->stack_stride;
      const uint32_t within = addr - base;
      if (within < w->stack_stride &&
          size <= w->stack_stride - within) {
         const uint8_t *host = w->local_stack_host +
            (w->stack_gpu_base - w->local_stack_addr) +
            (unsigned)lane * 4u;
         if (size == 4 && !(within & 3u)) {
            memcpy(out, host + (within >> 2) * (lanes * 4u), 4);
         } else {
            uint32_t v = 0;
            for (unsigned i = 0; i < size; i++) {
               const uint32_t o = within + i;
               v |= (uint32_t)host[(o >> 2) * (lanes * 4u) +
                                   (o & 3u)] << (8 * i);
            }
            *out = v;
         }
         return true;
      }
   }
   uint32_t off;
   if (!stack_range(w, addr, size, &off))
      return false;
   uint32_t v = 0;
   for (unsigned i = 0; i < size; i++)
      v |= (uint32_t)w->local_stack_host[stack_host_off(w, off + i)]
           << (8 * i);
   *out = v;
   return true;
}

/* Scatter the low size (1/2/4) bytes of v to the stack at addr;
 * the store twin of stack_load. */
static inline bool
stack_store(struct lp_lgpu_warp_state *w, uint32_t addr,
            uint32_t v, unsigned size, int lane)
{
   if (!stack_transposed(w))
      return false;
   const unsigned lanes = stack_lanes_of(w);
   if (lane >= 0 && (unsigned)lane < lanes) {
      const uint32_t base = w->stack_gpu_base +
                            (unsigned)lane * w->stack_stride;
      const uint32_t within = addr - base;
      if (within < w->stack_stride &&
          size <= w->stack_stride - within) {
         uint8_t *host = (uint8_t *)w->local_stack_host +
            (w->stack_gpu_base - w->local_stack_addr) +
            (unsigned)lane * 4u;
         if (size == 4 && !(within & 3u)) {
            memcpy(host + (within >> 2) * (lanes * 4u), &v, 4);
         } else {
            for (unsigned i = 0; i < size; i++) {
               const uint32_t o = within + i;
               host[(o >> 2) * (lanes * 4u) + (o & 3u)] =
                  (uint8_t)(v >> (8 * i));
            }
         }
         return true;
      }
   }
   uint32_t off;
   if (!stack_range(w, addr, size, &off))
      return false;
   for (unsigned i = 0; i < size; i++)
      ((uint8_t *)w->local_stack_host)[stack_host_off(w, off + i)] =
         (uint8_t)(v >> (8 * i));
   return true;
}

/* One AMO against the transposed stack arena. An 8-byte AMO's
 * two words sit a row apart in the backing, so no single host
 * pointer names it; the RMW gathers, computes and scatters
 * under a lock, which also serializes AMO-vs-AMO across warps
 * (a private stack address is legitimately reachable only by
 * its owning warp, whose lanes already serialize, but the lock
 * keeps even an escaped pointer's AMOs indivisible). Plain
 * load/store traffic is not locked, matching the pre-existing
 * model where an AMO.W CAS raced plain stores. amo_op is the
 * funct5[6:2] decode; size is 4, or 8 for amocas.d. Returns
 * false when addr is not wholly inside the arena. */
bool
lp_lgpu_stack_atomic(struct lp_lgpu_warp_state *w, uint32_t addr,
                     unsigned amo_op, unsigned size,
                     uint64_t operand, uint64_t comparand,
                     uint64_t *old_out)
{
   uint32_t off;
   if (!stack_range(w, addr, size, &off))
      return false;
   static int stack_amo_lock;
   while (__atomic_exchange_n(&stack_amo_lock, 1, __ATOMIC_ACQUIRE))
      ;
   uint64_t old = 0;
   for (unsigned i = 0; i < size; i++)
      old |= (uint64_t)w->local_stack_host[stack_host_off(w, off + i)]
             << (8 * i);
   uint64_t newv;
   if (size == 4) {
      const uint32_t o = (uint32_t)old, v = (uint32_t)operand;
      uint32_t n;
      switch (amo_op) {
      case 0x00: n = o + v; break;
      case 0x01: n = v; break;
      case 0x04: n = o ^ v; break;
      case 0x05: n = o == (uint32_t)comparand ? v : o; break;
      case 0x08: n = o | v; break;
      case 0x0C: n = o & v; break;
      case 0x10: n = (int32_t)o < (int32_t)v ? o : v; break;
      case 0x14: n = (int32_t)o > (int32_t)v ? o : v; break;
      case 0x18: n = o < v ? o : v; break;
      case 0x1C: n = o > v ? o : v; break;
      default:   n = o; break;
      }
      newv = n;
   } else {
      switch (amo_op) {
      case 0x00: newv = old + operand; break;
      case 0x01: newv = operand; break;
      case 0x04: newv = old ^ operand; break;
      case 0x05: newv = old == comparand ? operand : old; break;
      case 0x08: newv = old | operand; break;
      case 0x0C: newv = old & operand; break;
      case 0x10: newv = (int64_t)old < (int64_t)operand ? old : operand; break;
      case 0x14: newv = (int64_t)old > (int64_t)operand ? old : operand; break;
      case 0x18: newv = old < operand ? old : operand; break;
      case 0x1C: newv = old > operand ? old : operand; break;
      default:   newv = old; break;
      }
   }
   for (unsigned i = 0; i < size; i++)
      ((uint8_t *)w->local_stack_host)[stack_host_off(w, off + i)] =
         (uint8_t)(newv >> (8 * i));
   __atomic_store_n(&stack_amo_lock, 0, __ATOMIC_RELEASE);
   *old_out = old;
   return true;
}

/* GPU address -> host backing (spec section 6): the SLM aperture
 * maps to the shim's scratch buffer; any other address must fall
 * inside one registered region. Returns NULL for an unmapped
 * address (the caller records the clean fault). */
static inline const uint8_t *
translate(struct lp_lgpu_warp_state *w, uint32_t addr, unsigned size)
{
   if (w->local_stack_size) {
      const uint32_t off = addr - w->local_stack_addr;
      if (off < w->local_stack_size &&
          size <= w->local_stack_size - off) {
         if (!stack_transposed(w))
            return w->local_stack_host + off;
         /* Transposed backing (Q13): a contiguous host pointer
          * names the access only when it lies inside one logical
          * word of one lane. A word-crossing stack access has no
          * such pointer and returns NULL here; the interpreter's
          * load/store path and the atomic provider gather/scatter
          * it through the mapping instead, and mem_check
          * validates it separately. Service callers that probe
          * with lp_lgpu_host_ptr (tex descriptors, handles)
          * never name stack addresses. */
         const unsigned lanes = stack_lanes_of(w);
         const uint32_t rem = off % (lanes * w->stack_stride);
         const uint32_t within = rem % w->stack_stride;
         if ((within & 3u) + size <= 4 &&
             size <= w->stack_stride - within)
            return w->local_stack_host + stack_host_off(w, off);
         return NULL;
      }
      if (off < w->local_stack_size ||
          (addr < w->local_stack_addr &&
           size > w->local_stack_addr - addr))
         return NULL; /* partial overlap of the arena: fault,
                       * never the region table's contiguous
                       * backing, whose bytes are transposed */
   }
   if (addr >= LP_LGPU_SLM_APERTURE_BASE && w->slm) {
      const uint32_t off = addr - LP_LGPU_SLM_APERTURE_BASE;
      if (off < w->slm_size && size <= w->slm_size - off)
         return w->slm + off;
      return NULL;
   }
   {
      const int cache[4] = { w->region_cache, w->region_cache2[0],
                             w->region_cache2[1], w->region_cache2[2] };
      for (unsigned ci = 0; ci < 4; ci++) {
         if (cache[ci] < 0 || (unsigned)cache[ci] >= w->nr_regions)
            continue;
         const struct lp_lgpu_region *r = &w->regions[cache[ci]];
         const uint32_t off = addr - r->base;
         if (off < r->size && size <= r->size - off) {
            if (ci) {
               /* Promote to the head slot, shifting the rest. */
               w->region_cache2[2] = w->region_cache2[1];
               w->region_cache2[1] = w->region_cache2[0];
               w->region_cache2[0] = w->region_cache;
               w->region_cache = cache[ci];
            }
            return r->host + off;
         }
      }
   }
   /* The table is sorted by base (the registry appends in
    * bump-allocation order): binary-search for the last region
    * whose base is <= addr, then verify containment. */
   unsigned lo = 0, hi = w->nr_regions;
   while (lo < hi) {
      const unsigned mid = lo + (hi - lo) / 2;
      if (w->regions[mid].base <= addr)
         lo = mid + 1;
      else
         hi = mid;
   }
   if (lo > 0) {
      const struct lp_lgpu_region *r = &w->regions[lo - 1];
      const uint32_t off = addr - r->base;
      if (off < r->size && size <= r->size - off) {
         w->region_cache2[2] = w->region_cache2[1];
         w->region_cache2[1] = w->region_cache2[0];
         w->region_cache2[0] = w->region_cache;
         w->region_cache = (int)(lo - 1);
         return r->host + off;
      }
   }
   /* Regions may overlap (the registry assigns a fresh entry to
    * a range an older entry only partially overlaps -- the
    * shims' stack temporaries), in which case the sorted-order
    * candidate is not necessarily the containing region: fall
    * back to a full scan before faulting. */
   for (unsigned i = 0; i < w->nr_regions; i++) {
      const struct lp_lgpu_region *r = &w->regions[i];
      const uint32_t off = addr - r->base;
      if (off < r->size && size <= r->size - off) {
         w->region_cache2[2] = w->region_cache2[1];
         w->region_cache2[1] = w->region_cache2[0];
         w->region_cache2[0] = w->region_cache;
         w->region_cache = (int)i;
         return r->host + off;
      }
   }
   return NULL;
}

uint8_t *
lp_lgpu_host_ptr(struct lp_lgpu_warp_state *w, uint32_t addr,
                 uint32_t size)
{
   return (uint8_t *)translate(w, addr, size);
}

/* Validate one memory access: on failure record the clean fault
 * (faulting GPU address + access kind) and return false. */
static bool
mem_check(struct lp_lgpu_warp_state *w, uint32_t addr, unsigned size,
          unsigned access)
{
   uint32_t stack_off;
   if (stack_range(w, addr, size, &stack_off))
      return true; /* transposed stack: valid even when no
                    * contiguous host pointer names it (Q13) */
   if (translate(w, addr, size))
      return true;
   w->fault_addr = addr;
   w->fault_access = access;
   return false;
}

static inline bool
load_mem(struct lp_lgpu_warp_state *w, uint32_t addr, unsigned size,
         bool sign_extend, bool lane_dead, int lane, uint32_t *out)
{
   uint32_t stack_v;
   if (stack_load(w, addr, size, lane, &stack_v)) {
      if (sign_extend) {
         if (size == 1)
            stack_v = (uint32_t)(int32_t)(int8_t)stack_v;
         else if (size == 2)
            stack_v = (uint32_t)(int32_t)(int16_t)stack_v;
      }
      *out = stack_v;
      return true;
   }
   const uint8_t *p = translate(w, addr, size);
   if (!p) {
      if (lane_dead) {
         /* Ruling A (user, 2026-12-16; gates item 6): an inactive
          * lane's load whose address misses every registered
          * region returns 0 and the warp continues. Inactive
          * lanes -- born-dead at launch (initial_dead) or dead by
          * discard -- keep data flow, but their values are
          * discard-bound by construction: the native JIT performs
          * the same load unchecked and discards the result, and
          * on hardware an inactive lane issues nothing. The
          * forgiveness is scoped to the region check: a dead
          * lane's load to a valid address reads real memory
          * exactly as a live lane's. A live lane's miss keeps the
          * clean recorded fault below, unchanged. */
         *out = 0;
         return true;
      }
      w->fault_addr = addr;
      w->fault_access = LP_LGPU_FAULT_LOAD;
      return false;
   }
   uint32_t v = 0;
   memcpy(&v, p, size);
   if (sign_extend) {
      if (size == 1)
         v = (uint32_t)(int32_t)(int8_t)v;
      else if (size == 2)
         v = (uint32_t)(int32_t)(int16_t)v;
   }
   *out = v;
   return true;
}

static inline bool
store_mem(struct lp_lgpu_warp_state *w, uint32_t addr, uint32_t v,
          unsigned size, int lane)
{
   if (stack_store(w, addr, v, size, lane))
      return true;
   const uint8_t *p = translate(w, addr, size);
   if (!p) {
      w->fault_addr = addr;
      w->fault_access = LP_LGPU_FAULT_STORE;
      return false;
   }
   memcpy((uint8_t *)p, &v, size);
   return true;
}

/* Killed-gate exemption for a lane's own stack window: a store
 * whose target lies wholly inside the executing lane's stack
 * window is data flow, not a side effect, and lands for every
 * active lane exactly as loads execute ungated. The translator
 * demotes cross-block SSA values and phis to entry-block stack
 * slots, so gating these stores on the killed mask starves the
 * lane's own loads of their producing stores (the Mandelbulb
 * gate defect: born-dead helper lanes computed on stale stack
 * slots). The geometry comes from the warp state -- whatever
 * arena the shim provisioned -- never a hard-coded size. */
static inline bool
in_own_stack(struct lp_lgpu_warp_state *w, unsigned lane,
             uint32_t addr, unsigned size)
{
   if (!w->stack_stride)
      return false;
   const uint32_t base = w->stack_gpu_base + lane * w->stack_stride;
   const uint32_t off = addr - base;
   return off < w->stack_stride && size <= w->stack_stride - off;
}

/* FP helpers (Zfinx family): FP values are bit patterns in the x
 * registers. A float is the register itself; a double is an
 * even-odd register pair (low word in the even register); a half
 * is the low 16 bits of a register, NaN-boxed (upper bits all
 * ones) per the Zhinx spec. */
static float
f32_of(uint32_t bits)
{
   float f;
   memcpy(&f, &bits, 4);
   return f;
}

static uint32_t
bits_f32(float f)
{
   uint32_t bits;
   memcpy(&bits, &f, 4);
   return bits;
}

/* Exact IEEE half -> float conversion: every half value is exactly
 * representable as a float. NaN payloads are shifted up; canon_s at
 * the use site canonicalizes them like every other FP op here. */
static float
f32_of_f16(uint32_t v)
{
   const uint32_t h = v & 0xFFFFu;
   const uint32_t sign = (h & 0x8000u) << 16;
   const unsigned exp = (h >> 10) & 0x1Fu;
   uint32_t frac = h & 0x3FFu;
   uint32_t bits;
   if (exp == 0x1Fu) {
      bits = sign | 0x7F800000u | (frac << 13);
   } else if (exp == 0) {
      if (frac == 0) {
         bits = sign;
      } else {
         /* subnormal half: normalize into a normal float */
         unsigned e = 0;
         while (!(frac & 0x400u)) {
            frac <<= 1;
            e++;
         }
         bits = sign | ((113u - e) << 23) | ((frac & 0x3FFu) << 13);
      }
   } else {
      bits = sign | ((exp + 112u) << 23) | (frac << 13);
   }
   return f32_of(bits);
}

/* Exact float -> half conversion, round-to-nearest-even (the
 * interpreter's arithmetic mode throughout; subnormal outputs and
 * overflow-to-inf included). Returns the raw 16-bit pattern. */
static uint16_t
f16_of_f32(float f)
{
   const uint32_t x = bits_f32(f);
   const uint32_t sign = (x >> 16) & 0x8000u;
   const int exp = (int)((x >> 23) & 0xFFu) - 112; /* half-biased */
   uint32_t frac = x & 0x7FFFFFu;
   if ((x & 0x7F800000u) == 0x7F800000u)
      return (uint16_t)(sign | 0x7C00u |
                        (frac ? (0x200u | (frac >> 13)) : 0u));
   if (exp >= 31)
      return (uint16_t)(sign | 0x7C00u); /* finite overflow -> inf */
   if (exp <= 0) {
      if (exp < -10)
         return (uint16_t)sign; /* underflows to signed zero */
      /* Subnormal half: shift the significand down with rounding. */
      frac |= 0x800000u;
      const unsigned shift = 14u - (unsigned)exp;
      const uint32_t halfway = 1u << (shift - 1);
      const uint32_t rem = frac & ((1u << shift) - 1u);
      frac >>= shift;
      if (rem > halfway || (rem == halfway && (frac & 1u)))
         frac++;
      return (uint16_t)(sign | frac);
   }
   const uint32_t rem = frac & 0x1FFFu;
   frac >>= 13;
   if (rem > 0x1000u || (rem == 0x1000u && (frac & 1u))) {
      frac++;
      if (frac == 0x400u) {
         frac = 0;
         if (exp + 1 >= 31)
            return (uint16_t)(sign | 0x7C00u);
         return (uint16_t)(sign | ((uint32_t)(exp + 1) << 10));
      }
   }
   return (uint16_t)(sign | ((uint32_t)exp << 10) | frac);
}

/* Zhinx register form of a half result: low 16 bits, upper bits
 * NaN-boxed to all ones. */
static uint32_t
box_f16(float f)
{
   return 0xFFFF0000u | f16_of_f32(f);
}

static double
f64_of(uint64_t v)
{
   double d;
   memcpy(&d, &v, 8);
   return d;
}

static uint64_t
bits_f64(double d)
{
   uint64_t bits;
   memcpy(&bits, &d, 8);
   return bits;
}

/* RISC-V fmin/fmax: a NaN operand yields the other operand (both NaN
 * yields the canonical NaN); -0 orders below +0. */
static float
fmin_s(float a, float b)
{
   if (isnan(a) && isnan(b))
      return f32_of(0x7FC00000u);
   if (isnan(a))
      return b;
   if (isnan(b))
      return a;
   if (a == 0.0f && b == 0.0f)
      return signbit(a) ? a : b; /* -0 wins */
   return a < b ? a : b;
}

static float
fmax_s(float a, float b)
{
   if (isnan(a) && isnan(b))
      return f32_of(0x7FC00000u);
   if (isnan(a))
      return b;
   if (isnan(b))
      return a;
   if (a == 0.0f && b == 0.0f)
      return signbit(a) ? b : a; /* +0 wins */
   return a > b ? a : b;
}

static double
fmin_d(double a, double b)
{
   if (isnan(a) && isnan(b))
      return f64_of(0x7FF8000000000000ull);
   if (isnan(a))
      return b;
   if (isnan(b))
      return a;
   if (a == 0.0 && b == 0.0)
      return signbit(a) ? a : b;
   return a < b ? a : b;
}

static double
fmax_d(double a, double b)
{
   if (isnan(a) && isnan(b))
      return f64_of(0x7FF8000000000000ull);
   if (isnan(a))
      return b;
   if (isnan(b))
      return a;
   if (a == 0.0 && b == 0.0)
      return signbit(a) ? b : a;
   return a > b ? a : b;
}

/* RISC-V arithmetic produces the canonical NaN for NaN results;
 * x86 host ops propagate payloads instead. Canonicalize. */
static float
canon_s(float f)
{
   return isnan(f) ? f32_of(0x7FC00000u) : f;
}

static double
canon_d(double d)
{
   return isnan(d) ? f64_of(0x7FF8000000000000ull) : d;
}

/* FP32 denormal flush (ruling 2026-12-25): the OP-FP .s arithmetic
 * contract matches native lavapipe FTZ+DAZ -- denormal inputs read
 * as signed zero (DAZ) and denormal results write as signed zero
 * (FTZ), the semantics hardware GPUs implement and the reference
 * arm executes. Applied explicitly at each .s op site (fadd/fsub/
 * fmul/fdiv/fsqrt/fmadd family, fmin/fmax, feq/flt/fle, and the
 * FP32-source/result conversions fcvt.s.d, fcvt.d.s, fcvt.h.s,
 * fcvt.{w,wu}.s) rather than through host MXCSR, so the contract
 * is portable and the strict paths stay strict: SFU helpers,
 * f64/f16 arithmetic, fsgnj (a bit op; fabs of a denormal stays
 * denormal until an arithmetic op flushes it) and fclass (which
 * classifies the actual bits). lavapipe reports denorm neither
 * flush-required nor preserve-required for FP32, so this is a
 * semantics choice matching the reference, not a spec repair. */
static float
ftz_s(float f)
{
   const uint32_t b = bits_f32(f);
   return (b & 0x7F800000u) == 0 ? f32_of(b & 0x80000000u) : f;
}

/* fcvt float -> integer with RISC-V saturation. rm: 0 = round to
 * nearest even, 1 = truncate toward zero, 2 = round down, 3 = round
 * up, 4 = round to nearest with ties to max magnitude, 7 = dynamic
 * (host mode, which is nearest-even here). (S5: LLVM's llvm.round
 * lowering emits fcvt.*.s with rm = RMM, which faulted before.) */
static bool
fcvt_ok_rm(unsigned rm)
{
   return rm <= 4 || rm == 7;
}

static double
fcvt_round(double v, unsigned rm)
{
   switch (rm) {
   case 1: return trunc(v);
   case 2: return floor(v);
   case 3: return ceil(v);
   case 4: return v >= 0 ? floor(v + 0.5) : ceil(v - 0.5);
   default: return nearbyint(v);
   }
}

/* ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ */
/* SFU (S5): the ADR-0012 contract algorithms, mirroring             */
/* docs/spec/top/SFU_Algorithms.md / tools/sfu_ref.py op-for-op      */
/* (every step one f32 operation, RNE; fmaf single-rounded). One     */
/* self-contained                                                    */
/* block of float-in / float-out helpers using only fmaf, float ops  */
/* and bit tricks, so the Spike extlib can mirror them exactly.      */
/* Canonical NaN 0x7FC00000 for NaN results.                         */
/* ------------------------------------------------------------------ */

static uint32_t
sfu_bits(float f)
{
   uint32_t b;
   memcpy(&b, &f, 4);
   return b;
}

static float
sfu_float(uint32_t b)
{
   float f;
   memcpy(&f, &b, 4);
   return f;
}

#define SFU_CANON_NAN 0x7FC00000u
#define SFU_INF_BITS  0x7F800000u

/* Bit pattern of 2^k for -149 <= k <= 127 (exact). */
static uint32_t
sfu_pow2_bits(int k)
{
   if (k >= -126)
      return (uint32_t)(k + 127) << 23;
   return 1u << (k + 149);
}

/* Horner in fma form: p = c_n; p = fmaf(p, x, c_i) descending.
 * Coefficients are given lowest-degree first as f32 bit patterns. */
static float
sfu_horner(const uint32_t *coef, unsigned n, float x)
{
   float p = sfu_float(coef[n - 1]);
   for (int i = (int)n - 2; i >= 0; i--)
      p = fmaf(p, x, sfu_float(coef[i]));
   return p;
}

static const uint32_t sfu_exp2_coefs[7] = {
   0x3F800000u, 0x3F317219u, 0x3E75FDF0u, 0x3D635716u,
   0x3C1D94F2u, 0x3AAFC47Fu, 0x3922363Fu
};
static const uint32_t sfu_log2_coefs[6] = {
   0x4038AA3Bu, 0x3F76384Fu, 0x3F13BB62u, 0x3ED30CFDu,
   0x3EA3CC70u, 0x3E90D7D3u
};
static const uint32_t sfu_sin_coefs[7] = {
   0x3F800000u, 0xBE2AAAABU, 0x3C088889u, 0xB9500CFFu,
   0x3638EE84u, 0xB2D702C7u, 0x2F297305u
};
static const uint32_t sfu_cos_coefs[7] = {
   0x3F800000u, 0xBF000000u, 0x3D2AAAABU, 0xBAB60B5Du,
   0x37D00BE2u, 0xB493C636u, 0x3108CDF7u
};

/* 1/x for a finite positive f32 bit pattern (not zero). */
static uint32_t
sfu_rcp_positive(uint32_t a)
{
   uint32_t x = a;
   uint32_t out_scale = 0;
   if (a < 0x00800000u) {           /* denormal input */
      x = sfu_bits(sfu_float(x) * sfu_float(sfu_pow2_bits(64)));
      out_scale = sfu_pow2_bits(64);
   } else if (a >= 0x7E800000u) {   /* x >= 2^126: result denormal */
      x = sfu_bits(sfu_float(x) * sfu_float(sfu_pow2_bits(-64)));
      out_scale = sfu_pow2_bits(-64);
   }
   float y = sfu_float(0x7EF311C7u - x);   /* seed bit trick */
   const float nx = -sfu_float(x);
   for (int i = 0; i < 3; i++)
      y = y * fmaf(nx, y, 2.0f);
   if (out_scale)
      y = y * sfu_float(out_scale);
   return sfu_bits(y);
}

static float
lgpu_sfu_rcp(float fx)
{
   const uint32_t bits = sfu_bits(fx);
   if (((bits >> 23) & 0xFF) == 0xFF && (bits & 0x7FFFFF) != 0)
      return sfu_float(SFU_CANON_NAN);
   const uint32_t sign = bits & 0x80000000u;
   const uint32_t a = bits & 0x7FFFFFFFu;
   if (a == SFU_INF_BITS)
      return sfu_float(sign);                    /* rcp(+-inf) = +-0 */
   if (a == 0)
      return sfu_float(sign | SFU_INF_BITS);     /* rcp(+-0) = +-inf */
   return sfu_float(sign | sfu_rcp_positive(a));
}

/* 1/sqrt(x) for a finite positive f32 bit pattern (not zero). */
static uint32_t
sfu_rsqrt_positive(uint32_t a)
{
   uint32_t x = a;
   uint32_t out_scale = 0;
   if (a < 0x00800000u) {           /* denormal input */
      x = sfu_bits(sfu_float(x) * sfu_float(sfu_pow2_bits(64)));
      out_scale = sfu_pow2_bits(32);
   } else if (a >= 0x7E800000u) {   /* x >= 2^126: seed degrades */
      x = sfu_bits(sfu_float(x) * sfu_float(sfu_pow2_bits(-64)));
      out_scale = sfu_pow2_bits(-32);
   }
   float y = sfu_float(0x5F3759DFu - (x >> 1));  /* seed bit trick */
   const float h = 0.5f * sfu_float(x);          /* exact */
   const float nh = -h;
   for (int i = 0; i < 4; i++) {
      const float t = y * y;
      y = y * fmaf(nh, t, 1.5f);
   }
   if (out_scale)
      y = y * sfu_float(out_scale);
   return sfu_bits(y);
}

static float
lgpu_sfu_rsqrt(float fx)
{
   const uint32_t bits = sfu_bits(fx);
   if (((bits >> 23) & 0xFF) == 0xFF && (bits & 0x7FFFFF) != 0)
      return sfu_float(SFU_CANON_NAN);
   const uint32_t sign = bits & 0x80000000u;
   const uint32_t a = bits & 0x7FFFFFFFu;
   if (a == 0)
      return sfu_float(sign | SFU_INF_BITS);     /* rsqrt(+-0) = +-inf */
   if (sign)
      return sfu_float(SFU_CANON_NAN);           /* x < 0 (incl -inf) */
   if (a == SFU_INF_BITS)
      return sfu_float(0);                       /* rsqrt(+inf) = +0 */
   return sfu_float(sfu_rsqrt_positive(a));
}

static float
lgpu_sfu_sqrt_approx(float fx)
{
   const uint32_t bits = sfu_bits(fx);
   if (((bits >> 23) & 0xFF) == 0xFF && (bits & 0x7FFFFF) != 0)
      return sfu_float(SFU_CANON_NAN);
   const uint32_t sign = bits & 0x80000000u;
   const uint32_t a = bits & 0x7FFFFFFFu;
   if (a == 0)
      return fx;                                 /* sqrt(+-0) = +-0 */
   if (sign)
      return sfu_float(SFU_CANON_NAN);           /* x < 0 (incl -inf) */
   if (a == SFU_INF_BITS)
      return sfu_float(SFU_INF_BITS);            /* sqrt(+inf) = +inf */
   const float r = sfu_float(sfu_rsqrt_positive(a));
   float s = fx * r;
   const float e = fmaf(-s, s, fx);              /* residual */
   s = fmaf(0.5f * e, r, s);
   return s;
}

static float
lgpu_sfu_exp2(float fx)
{
   const uint32_t bits = sfu_bits(fx);
   if (((bits >> 23) & 0xFF) == 0xFF && (bits & 0x7FFFFF) != 0)
      return sfu_float(SFU_CANON_NAN);
   if (bits == SFU_INF_BITS)
      return fx;                                 /* exp2(+inf) = +inf */
   if (bits == (0x80000000u | SFU_INF_BITS))
      return sfu_float(0);                       /* exp2(-inf) = +0 */
   if (fx >= 128.0f)
      return sfu_float(SFU_INF_BITS);
   if (fx <= -150.0f)
      return sfu_float(0);
   int n = (int)nearbyintf(fx);                  /* RNE, exact here */
   const float f = fx - (float)n;                /* exact */
   float p = sfu_horner(sfu_exp2_coefs, 7, f);
   if (n == 128) {
      p = p * 2.0f;
      n = 127;
   }
   if (n >= -125)
      return p * sfu_float(sfu_pow2_bits(n));
   /* Denormal-result range: two exact scalings, one final rounding. */
   return (p * sfu_float(sfu_pow2_bits(n + 64))) *
          sfu_float(sfu_pow2_bits(-64));
}

static float
lgpu_sfu_log2(float fx)
{
   const uint32_t bits = sfu_bits(fx);
   if (((bits >> 23) & 0xFF) == 0xFF && (bits & 0x7FFFFF) != 0)
      return sfu_float(SFU_CANON_NAN);
   const uint32_t sign = bits & 0x80000000u;
   const uint32_t a = bits & 0x7FFFFFFFu;
   if (a == 0)
      return sfu_float(0x80000000u | SFU_INF_BITS);  /* log2(+-0) = -inf */
   if (sign)
      return sfu_float(SFU_CANON_NAN);           /* x < 0 (incl -inf) */
   if (a == SFU_INF_BITS)
      return sfu_float(SFU_INF_BITS);            /* log2(+inf) = +inf */
   int e_adj = 0;
   uint32_t xb = bits;
   if (a < 0x00800000u) {           /* denormal input */
      xb = sfu_bits(sfu_float(xb) * sfu_float(sfu_pow2_bits(32)));
      e_adj = -32;
   }
   const uint32_t sig = xb & 0x7FFFFFu;
   const int biased = (int)((xb >> 23) & 0xFF);
   uint32_t m;
   int e;
   if (sig >= 0x3504F4u) {          /* 1+f >= sqrt(2) */
      m = (126u << 23) | sig;       /* m = (1+f)/2 in [sqrt(2)/2, 1) */
      e = biased - 127 + 1 + e_adj;
   } else {
      m = (127u << 23) | sig;       /* m = 1+f in [1, sqrt(2)) */
      e = biased - 127 + e_adj;
   }
   const float mf = sfu_float(m);
   const float num = mf - 1.0f;                    /* exact (Sterbenz) */
   const float hi = mf + 1.0f;                     /* rounded */
   const float lo = mf - (hi - 1.0f);              /* exact residual */
   const float s0 = num / hi;
   /* One residual-corrected division step (hi + lo == m + 1 exactly). */
   const float r = fmaf(-hi, s0, num) - lo * s0;
   const float s = s0 + r / hi;
   const float t = s * s;
   const float q = sfu_horner(sfu_log2_coefs, 6, t);
   return fmaf(s, q, (float)e);
}

/* Fold |x| in (pi/2, pi] to pi - |x| (exact, Sterbenz); *swapped set. */
static float
sfu_trig_fold(uint32_t a, bool *swapped)
{
   if (a > 0x3FC90FDBU) {           /* |x| > f32(pi/2) */
      *swapped = true;
      return sfu_float(0x40490FDBU) - sfu_float(a);
   }
   *swapped = false;
   return sfu_float(a);
}

static float
lgpu_sfu_sin(float fx)
{
   const uint32_t bits = sfu_bits(fx);
   const uint32_t a = bits & 0x7FFFFFFFu;
   if (a >= SFU_INF_BITS)           /* NaN or +-inf */
      return sfu_float(SFU_CANON_NAN);
   bool swapped;
   const float y = sfu_trig_fold(a, &swapped);
   const float t = y * y;
   const float r = y * sfu_horner(sfu_sin_coefs, 7, t);
   return sfu_float((bits & 0x80000000u) | sfu_bits(r));
}

static float
lgpu_sfu_cos(float fx)
{
   const uint32_t bits = sfu_bits(fx);
   const uint32_t a = bits & 0x7FFFFFFFu;
   if (a >= SFU_INF_BITS)           /* NaN or +-inf */
      return sfu_float(SFU_CANON_NAN);
   bool swapped;
   const float y = sfu_trig_fold(a, &swapped);
   const float t = y * y;
   float r = sfu_horner(sfu_cos_coefs, 7, t);
   if (swapped)
      r = -r;                       /* cos(pi - a) = -cos(a) */
   return r;
}

/* Arrival processing (spec sections 5.1/5.2, escape points pinned
 * 2026-12-25).  A divergence frame names up to three arrival PCs:
 * the merge reconvergence point (setrecon) and the loop exit /
 * header its lanes may escape to by break / continue
 * (setrecon.break / setrecon.continue).  Lanes arriving at the
 * merge accumulate in arrived_mask; lanes arriving at an escape
 * point park there (escaped_*_mask) and, once both sides of the
 * branch are accounted for, become parked stack entries that
 * release into the active mask when the remaining lanes reach
 * that point.  This is what maximal reconvergence requires of a
 * partial loop escape -- an arm whose lanes split between
 * breaking out of the loop and falling through to the merge:
 * the fallthrough lanes reconverge with the deferred arm at the
 * merge, the broken lanes rejoin only at the loop exit, and
 * continued lanes rejoin at the header for the next iteration
 * (or, if every remaining lane breaks instead, run the next
 * iteration on their own before the exit code executes). */

static void
stack_remove(struct lp_lgpu_mask_frame *stack, int *sp, int i)
{
   memmove(&stack[i], &stack[i + 1],
           (size_t)(*sp - i - 1) * sizeof(stack[0]));
   (*sp)--;
}

static bool
stack_push_parked(struct lp_lgpu_mask_frame *stack, int *sp,
                  uint8_t parked, uint32_t release_pc,
                  uint32_t break_pc, uint32_t mask)
{
   if (!mask)
      return true;
   if (*sp >= MASK_STACK_MAX)
      return false;
   struct lp_lgpu_mask_frame *fr = &stack[(*sp)++];
   memset(fr, 0, sizeof(*fr));
   fr->recon_pc = release_pc;
   fr->break_pc = break_pc;
   fr->continue_pc = RECON_NONE;
   fr->deferred_done = true;
   fr->armed = true;
   fr->parked = parked;
   if (parked == 1)
      fr->escaped_break_mask = mask;
   else
      fr->escaped_continue_mask = mask;
   return true;
}

/* Convert a finished frame's escaped lanes to parked entries. */
static bool
frame_park_escaped(struct lp_lgpu_mask_frame *stack, int *sp,
                   const struct lp_lgpu_mask_frame *fr)
{
   return stack_push_parked(stack, sp, 1, fr->break_pc, RECON_NONE,
                            fr->escaped_break_mask) &&
          stack_push_parked(stack, sp, 2, fr->continue_pc, fr->break_pc,
                            fr->escaped_continue_mask);
}

/* Can this frame's deferred lanes still arrive at pc?  A frame
 * inside a loop names the loop exit/continue point as escape points
 * (the translator emits them for every in-loop if), so this
 * separates deferred lanes still in the loop from a deferred
 * arm outside it, which will never reach the exit. */
static bool
frame_can_reach(const struct lp_lgpu_mask_frame *fr, uint32_t pc)
{
   return fr->recon_pc == pc || fr->break_pc == pc ||
          fr->continue_pc == pc;
}

/* Process one arrival at *pc, if the stack names it.  Returns 1
 * when state changed (the caller re-checks arrival at the new
 * PC/mask), 0 when *pc is not an arrival point for the innermost
 * frame, -1 on mask-stack overflow.  Parked entries above the
 * innermost frame are scanned through: escaped lanes park above
 * the frame whose deferred side has yet to run, and the merge
 * arrival of that frame must still fire beneath them. */
static int
process_arrival(struct lp_lgpu_mask_frame *stack, int *sp,
                uint32_t *active, uint32_t exited, uint32_t *pc)
{
   for (int i = *sp - 1; i >= 0; i--) {
      struct lp_lgpu_mask_frame *fr = &stack[i];
      if (fr->parked == 1) {
         if (fr->recon_pc != *pc)
            continue;
         /* A frame below still owes its deferred side: those lanes
          * are still in the loop, so park the arriving lanes here
          * and run the deferred side before releasing anyone at
          * the exit. */
         for (int j = i - 1; j >= 0; j--)
            if (!stack[j].parked && !stack[j].deferred_done &&
                frame_can_reach(&stack[j], *pc)) {
               fr->escaped_break_mask |= *active;
               stack[j].deferred_done = true;
               *active = stack[j].deferred_mask & ~exited;
               *pc = stack[j].deferred_pc;
               return 1;
            }
         /* Remaining lanes reached the loop exit.  If continued
          * lanes are still parked for another iteration, they run
          * it first: park the arriving lanes here and resume the
          * innermost continued set at the header. */
         for (int j = *sp - 1; j >= 0; j--) {
            if (stack[j].parked != 2)
               continue;
            fr->escaped_break_mask |= *active;
            *active = stack[j].escaped_continue_mask & ~exited;
            *pc = stack[j].recon_pc;
            stack_remove(stack, sp, j);
            return 1;
         }
         uint32_t mask = *active;
         for (int j = *sp - 1; j >= 0; j--)
            if (stack[j].parked == 1 && stack[j].recon_pc == *pc) {
               mask |= stack[j].escaped_break_mask;
               stack_remove(stack, sp, j);
            }
         *active = mask & ~exited;
         return 1;
      }
      if (fr->parked == 2) {
         if (*pc == fr->recon_pc || *pc == fr->break_pc) {
            /* As at the exit: a deferred side owed below runs
             * before continued lanes join a new iteration.  Park
             * the arriving lanes at whichever point they reached. */
            for (int j = i - 1; j >= 0; j--)
               if (!stack[j].parked && !stack[j].deferred_done &&
                   (frame_can_reach(&stack[j], fr->recon_pc) ||
                    frame_can_reach(&stack[j], fr->break_pc))) {
                  if (*pc == fr->recon_pc)
                     fr->escaped_continue_mask |= *active;
                  else if (!stack_push_parked(stack, sp, 1, *pc,
                                              RECON_NONE, *active))
                     return -1;
                  stack[j].deferred_done = true;
                  *active = stack[j].deferred_mask & ~exited;
                  *pc = stack[j].deferred_pc;
                  return 1;
               }
         }
         if (*pc == fr->recon_pc) {
            /* Remaining lanes reached the header: continued lanes
             * join the next iteration. */
            uint32_t mask = *active;
            for (int j = *sp - 1; j >= 0; j--)
               if (stack[j].parked == 2 && stack[j].recon_pc == *pc) {
                  mask |= stack[j].escaped_continue_mask;
                  stack_remove(stack, sp, j);
               }
            *active = mask & ~exited;
            return 1;
         }
         if (*pc == fr->break_pc) {
            /* Every remaining lane broke out while continued lanes
             * are parked: park the arriving lanes at the exit and
             * run the continued lanes' next iteration. */
            const uint32_t mask = fr->escaped_continue_mask;
            const uint32_t header = fr->recon_pc;
            stack_remove(stack, sp, i);
            if (!stack_push_parked(stack, sp, 1, *pc, RECON_NONE,
                                   *active))
               return -1;
            *active = mask & ~exited;
            *pc = header;
            return 1;
         }
         continue;
      }
      /* Divergence frame: only the innermost one can arrive; a
       * non-matching frame stops the scan (its deferred lanes
       * must run before any outer arrival fires). */
      if (*pc == fr->recon_pc && *pc != RECON_NONE) {
         fr->arrived_mask |= *active;
         if (!fr->deferred_done) {
            fr->deferred_done = true;
            *active = fr->deferred_mask & ~exited;
            *pc = fr->deferred_pc;
            if (*active)
               return 1;
         }
         const struct lp_lgpu_mask_frame done = *fr;
         stack_remove(stack, sp, i);
         *active = done.arrived_mask & ~exited;
         *pc = done.recon_pc;
         return frame_park_escaped(stack, sp, &done) ? 1 : -1;
      }
      if (*pc == fr->break_pc || *pc == fr->continue_pc) {
         if (*pc == fr->break_pc)
            fr->escaped_break_mask |= *active;
         else
            fr->escaped_continue_mask |= *active;
         if (!fr->deferred_done) {
            fr->deferred_done = true;
            *active = fr->deferred_mask & ~exited;
            *pc = fr->deferred_pc;
            if (*active)
               return 1;
         }
         const struct lp_lgpu_mask_frame done = *fr;
         stack_remove(stack, sp, i);
         if (done.arrived_mask) {
            /* One side merged, the other escaped. */
            *active = done.arrived_mask & ~exited;
            *pc = done.recon_pc;
            return frame_park_escaped(stack, sp, &done) ? 1 : -1;
         }
         if (done.escaped_break_mask && done.escaped_continue_mask) {
            /* Both sides escaped, to different points: continued
             * lanes run the next iteration, broken lanes park. */
            *active = done.escaped_continue_mask & ~exited;
            *pc = done.continue_pc;
            return stack_push_parked(stack, sp, 1, done.break_pc,
                                     RECON_NONE,
                                     done.escaped_break_mask) ? 1 : -1;
         }
         if (done.escaped_break_mask) {
            *active = done.escaped_break_mask & ~exited;
            *pc = done.break_pc;
         } else {
            *active = done.escaped_continue_mask & ~exited;
            *pc = done.continue_pc;
         }
         return 1;
      }
      break;
   }
   return 0;
}

/* Cascade when the running side runs out of work (active mask
 * empty, end of program, endpgm): resume the next pending side
 * or parked set, or declare the warp done.  A frame awaiting its
 * deferred side outranks parked break lanes (the deferred side
 * must execute before the loop-exit code they wait at); parked
 * continue lanes outrank parked break lanes (their next
 * iteration precedes the exit). */
static void
arrive(struct lp_lgpu_mask_frame *stack, int *sp, uint32_t *active,
       uint32_t exited, uint32_t *pc, bool *done)
{
   while (*sp > 0) {
      int frame_i = -1;
      for (int i = *sp - 1; i >= 0; i--)
         if (!stack[i].parked) {
            frame_i = i;
            break;
         }
      /* An owed deferred side outranks parked escaped lanes only
       * when its lanes can still arrive where they wait (same
       * loop); a deferred arm outside that loop runs after the
       * parked lanes, whose exit code precedes its merge. */
      int parked_i = -1;
      for (int i = *sp - 1; i >= 0; i--)
         if (stack[i].parked) {
            parked_i = i;
            break;
         }
      if (frame_i >= 0 && !stack[frame_i].deferred_done &&
          (parked_i < 0 ||
           frame_can_reach(&stack[frame_i], stack[parked_i].recon_pc) ||
           frame_can_reach(&stack[frame_i], stack[parked_i].break_pc))) {
         stack[frame_i].deferred_done = true;
         *active = stack[frame_i].deferred_mask & ~exited;
         *pc = stack[frame_i].deferred_pc;
         if (*active)
            return;
         continue;
      }
      int cont_i = -1;
      for (int i = *sp - 1; i >= 0; i--)
         if (stack[i].parked == 2) {
            cont_i = i;
            break;
         }
      if (cont_i >= 0) {
         *active = stack[cont_i].escaped_continue_mask & ~exited;
         *pc = stack[cont_i].recon_pc;
         stack_remove(stack, sp, cont_i);
         if (*active)
            return;
         continue;
      }
      struct lp_lgpu_mask_frame *fr = &stack[*sp - 1];
      if (fr->parked == 1) {
         *active = fr->escaped_break_mask & ~exited;
         *pc = fr->recon_pc;
         (*sp)--;
         if (*active)
            return;
         continue;
      }
      const struct lp_lgpu_mask_frame done = *fr;
      (*sp)--;
      if (done.recon_pc == RECON_NONE) {
         /* No recon point (top-level unarmed divergence): both
          * sides ran to the end of their region, so the restored
          * lanes are finished.  Fold them into the exited set and
          * keep unwinding; the warp is done only when the stack
          * empties. */
         exited |= done.restore_mask;
         *active = 0;
         frame_park_escaped(stack, sp, &done);
         continue;
      }
      frame_park_escaped(stack, sp, &done);
      *active = done.arrived_mask & ~exited;
      *pc = done.recon_pc;
      if (*active)
         return;
   }
   *done = true;
}

/* Landing 3 window discipline (swap-on-switch): spr[][] is
 * the canonical SPR storage and x[l][8..31] is the mapped
 * triple's cache. Flush a lane's window into spr before every
 * centralized spr read path (the tex callback's source reads,
 * spr.push), reload or sync after every spr write path (the
 * tex callback's destination writes, spr.pop), and flush +
 * load across a switch. Ordinary instructions only ever
 * touch x, so between flush points the cache is the value of
 * the mapped banks and spr is the value of every other bank.
 * Flushing or loading a lane that is not executing is
 * value-preserving (its cache and its spr agree by the same
 * invariant), which is what makes the warp-wide forms safe. */
static void
spr_flush_lane(struct lp_lgpu_warp_state *w, unsigned l)
{
   const unsigned b = w->spr_base[l];
   for (unsigned i = 0; i < 24; i++)
      w->spr[l][b * 8 + i] = w->x[l][8 + i];
}

static void
spr_load_lane(struct lp_lgpu_warp_state *w, unsigned l)
{
   const unsigned b = w->spr_base[l];
   for (unsigned i = 0; i < 24; i++)
      w->x[l][8 + i] = w->spr[l][b * 8 + i];
}

/* Flush/sync cover the active lanes only (RFI cut): an inactive
 * lane's x window is untouched while it is inactive and its spr
 * banks are written only for participating lanes, so its cache
 * stays the mapped banks' value and the stale spr copy is
 * reconciled by the flush at the first tex/push/pop point after
 * it reactivates. Warp-wide forms copied 32 lanes x 24 words on
 * every tex op of a one-live-lane stamp. */
static void
spr_flush_warp(struct lp_lgpu_warp_state *w, uint32_t active)
{
   for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1)
      spr_flush_lane(w, __builtin_ctz(lane_m));
}

static void
spr_sync_bank(struct lp_lgpu_warp_state *w, unsigned bank,
              uint32_t active)
{
   if (bank >= LP_LGPU_SPR_BANKS)
      return;
   for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
      const unsigned l = __builtin_ctz(lane_m);
      const unsigned b = w->spr_base[l];
      if (bank < b || bank > b + 2)
         continue;
      for (unsigned s = 0; s < 8; s++)
         w->x[l][8 + (bank - b) * 8 + s] = w->spr[l][bank * 8 + s];
   }
}

static int
lp_lgpu_warp_run_slice_impl(struct lp_lgpu_warp_state *w,
                            const uint32_t *prog, unsigned prog_words)
{
   const uint32_t prog_bytes = prog_words * 4;
   uint32_t active, exited, dead, killed, pc, pending_recon;
   uint32_t pending_break, pending_continue;
   int64_t pending_wide_hi = 0;
   struct lp_lgpu_mask_frame stack[MASK_STACK_MAX];
   int sp;
   unsigned steps;
   unsigned slice_steps = 0;

   if (!w->exec_started) {
      /* First slice: fresh execution from the launch state. */
      active = w->initial_mask;
      exited = 0;
      dead = w->initial_dead;
      /* Born-dead lanes (the FS shim's helper lanes outside the
       * coverage mask) have no side-effect rights, exactly like
       * lanes that execute a discard: seed the killed mask with
       * them, or their side-effecting stores/AMOs would land. They
       * still evaluate data flow (loads, interp, tex) like killed
       * lanes do -- and their own-stack stores land too: the
       * killed gate applies only to stores that leave the lane
       * (see in_own_stack). */
      killed = w->initial_dead;
      pc = 0;
      pending_recon = RECON_NONE;
      pending_break = RECON_NONE;
      pending_continue = RECON_NONE;
      pending_wide_hi = 0;
      sp = 0;
      steps = 0;
      memset(w->rt_written, 0, sizeof(w->rt_written));
      w->depth_written = 0;
      w->stencil_written = 0;
      memset(w->smask_written, 0, sizeof(w->smask_written));
      w->fault_pc = 0;
      w->fault_word = 0;
      w->fault_reason = LP_LGPU_FAULT_REASON_INSTRUCTION;
      w->exec_started = true;
      w->exec_done = false;
   } else {
      /* Resume: restore the control state saved at suspension. */
      active = w->exec_active;
      exited = w->exec_exited;
      dead = w->exec_dead;
      killed = w->exec_killed;
      pc = w->exec_pc;
      pending_recon = w->exec_pending_recon;
      pending_break = w->exec_pending_break;
      pending_continue = w->exec_pending_continue;
      pending_wide_hi = w->exec_pending_wide_hi;
      sp = w->exec_sp;
      steps = w->exec_steps;
      memcpy(stack, w->exec_stack, sizeof(stack));
   }

#define SAVE_EXEC() do {       w->exec_active = active; w->exec_exited = exited;       w->exec_dead = dead; w->exec_killed = killed; w->exec_pc = pc;       w->exec_pending_recon = pending_recon;       w->exec_pending_break = pending_break;       w->exec_pending_continue = pending_continue;       w->exec_pending_wide_hi = pending_wide_hi; w->exec_sp = sp;       w->exec_steps = steps;       memcpy(w->exec_stack, stack, sizeof(stack)); } while (0)
#define RET_DONE() do { SAVE_EXEC(); w->exec_done = true;       return LP_LGPU_RUN_DONE; } while (0)
#define FAULT() do { w->fault_pc = pc; w->fault_word = insn;       SAVE_EXEC(); w->exec_done = true; return -1; } while (0)

   while (true) {
      /* Reconvergence/escape arrival: the running side reached a
       * merge, loop-exit or loop-header point named by the stack
       * (process_arrival switches sides, parks escaped lanes, or
       * releases parked lanes; re-check at the resulting PC). */
      if (sp) {
         const int arrived = process_arrival(stack, &sp, &active,
                                             exited, &pc);
         if (arrived < 0) {
            w->fault_pc = pc;
            w->fault_word = prog[pc / 4];
            w->fault_reason = LP_LGPU_FAULT_REASON_MASK_STACK;
            SAVE_EXEC();
            w->exec_done = true;
            return -1;
         }
         if (arrived)
            continue;
      }
      if (active == 0 || pc >= prog_bytes) {
         /* Warp (or current side) finished: exit remaining lanes and
          * unwind any pending frame, else the warp is done. */
         exited |= active;
         active = 0;
         if (sp == 0)
            RET_DONE();
         bool done = false;
         arrive(stack, &sp, &active, exited, &pc, &done);
         if (done)
            RET_DONE();
         continue;
      }
      if (++steps > MAX_WARP_STEPS) {
         w->fault_pc = pc;
         w->fault_word = prog[pc / 4];
         w->fault_reason = LP_LGPU_FAULT_REASON_STEP_CAP;
         SAVE_EXEC();
         w->exec_done = true;
         return -1;
      }
      if (++slice_steps >= WARP_SLICE_STEPS) {
         SAVE_EXEC();
         return LP_LGPU_RUN_YIELD;
      }

      const uint32_t insn = prog[pc / 4];
      const uint32_t opcode = insn & 0x7F;
      const unsigned rd = (insn >> 7) & 0x1F;
      const unsigned f3 = (insn >> 12) & 0x7;
      const unsigned rs1 = (insn >> 15) & 0x1F;
      const unsigned rs2 = (insn >> 20) & 0x1F;
      const unsigned f7 = (insn >> 25) & 0x7F;
      uint32_t next_pc = pc + 4;

      switch (opcode) {
      case 0x37: /* LUI */
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1)
               w->x[__builtin_ctz(lane_m)][rd] = insn & 0xFFFFF000u;
         break;
      case 0x17: /* AUIPC */
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1)
               w->x[__builtin_ctz(lane_m)][rd] = pc + (insn & 0xFFFFF000u);
         break;
      case 0x6F: { /* JAL */
         const int64_t off = sext((((insn >> 31) & 1) << 20) |
                                  (((insn >> 12) & 0xFF) << 12) |
                                  (((insn >> 20) & 1) << 11) |
                                  (((insn >> 21) & 0x3FF) << 1), 21);
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1)
               w->x[__builtin_ctz(lane_m)][rd] = pc + 4;
         next_pc = (uint32_t)(pc + off);
         /* Helper-only loop continuation ends the loop: native
          * gallivm's loop-end condition is (exec mask AND
          * coverage mask) != 0 (lp_exec_endloop), so helper
          * lanes alone never keep a loop alive -- a peeling
          * loop whose covered lanes all broke would otherwise
          * spin on helpers whose exit condition names a
          * participant value no helper holds.  Emptying the
          * active mask hands control to the arrival cascade,
          * which resumes the deferred side or restores the
          * enclosing region at its reconvergence point. */
         if (next_pc < pc && dead && !(active & ~dead))
            active = 0;
         break;
      }
      case 0x67: { /* JALR */
         if (f3 != 0)
            FAULT();
         const int64_t imm = sext(insn >> 20, 12);
         uint32_t target = 0;
         bool first = true;
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            const uint32_t t = (w->x[l][rs1] + (uint32_t)imm) & ~1u;
            if (first) {
               target = t;
               first = false;
            } else if (t != target) {
               FAULT(); /* divergent indirect jump: not in the S1 subset */
            }
         }
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1)
               w->x[__builtin_ctz(lane_m)][rd] = pc + 4;
         next_pc = target;
         break;
      }
      case 0x63: { /* conditional branches */
         uint32_t taken = 0;
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            const uint32_t a = w->x[l][rs1], b = w->x[l][rs2];
            bool cond;
            switch (f3) {
            case 0: cond = a == b; break;
            case 1: cond = a != b; break;
            case 4: cond = (int32_t)a < (int32_t)b; break;
            case 5: cond = (int32_t)a >= (int32_t)b; break;
            case 6: cond = a < b; break;
            case 7: cond = a >= b; break;
            default: FAULT();
            }
            if (cond)
               taken |= 1u << l;
         }
         const int64_t off = sext((((insn >> 31) & 1) << 12) |
                                  (((insn >> 7) & 1) << 11) |
                                  (((insn >> 25) & 0x3F) << 5) |
                                  (((insn >> 8) & 0xF) << 1), 13);
         const uint32_t fall = active & ~taken;
         /* The translator arms setrecon at the head of a region, not
          * necessarily immediately before its branch: uniform
          * branches must not consume the armed value. Only a
          * divergent branch consumes it (the push below). */
         const uint32_t armed_recon = pending_recon;
         if (taken && fall) {
            /* Divergent branch: run the taken side first, defer the
             * fall-through side on the mask stack. */
            if (sp >= MASK_STACK_MAX)
               FAULT();
            uint32_t recon = armed_recon;
            uint32_t break_pc = pending_break;
            uint32_t continue_pc = pending_continue;
            if (recon == RECON_NONE) {
               /* No setrecon names this branch's merge: the RISC-V
                * backend created or duplicated the branch after the
                * translator's structural pass (select expansions,
                * tail-duplicated loop latches, compare chains).
                * Reconverge at the nearest enclosing frame's point
                * instead: both sides lie inside that region, so both
                * reach it, and the arrival cascade at that pc
                * restores this frame before the enclosing one.  The
                * escape points inherit the same way, so a
                * compiler-created branch on the way to a break or
                * continue parks its escaped side instead of
                * stranding the deferred one. */
               for (int i = sp - 1; i >= 0; i--) {
                  if (stack[i].parked)
                     continue;
                  if (recon == RECON_NONE)
                     recon = stack[i].recon_pc;
                  if (break_pc == RECON_NONE)
                     break_pc = stack[i].break_pc;
                  if (continue_pc == RECON_NONE)
                     continue_pc = stack[i].continue_pc;
                  if (recon != RECON_NONE &&
                      break_pc != RECON_NONE &&
                      continue_pc != RECON_NONE)
                     break;
               }
            }
            memset(&stack[sp], 0, sizeof(stack[sp]));
            stack[sp].restore_mask = active;
            stack[sp].deferred_mask = fall;
            stack[sp].deferred_pc = pc + 4;
            stack[sp].recon_pc = recon;
            stack[sp].break_pc = break_pc;
            stack[sp].continue_pc = continue_pc;
            stack[sp].deferred_done = false;
            stack[sp].armed = armed_recon != RECON_NONE;
            sp++;
            pending_recon = RECON_NONE;
            pending_break = RECON_NONE;
            pending_continue = RECON_NONE;
            active = taken;
            next_pc = (uint32_t)(pc + off);
            if (next_pc < pc && dead && !(active & ~dead))
               active = 0; /* helper-only loop side: see JAL */
         } else if (taken) {
            next_pc = (uint32_t)(pc + off);
            if (next_pc < pc && dead && !(active & ~dead))
               active = 0; /* helper-only loop side: see JAL */
         }
         break;
      }
      case 0x03: { /* loads (RV32: no LD) */
         const int64_t imm = sext(insn >> 20, 12);
         unsigned size;
         bool sign;
         switch (f3) {
         case 0: size = 1; sign = true; break;
         case 1: size = 2; sign = true; break;
         case 2: size = 4; sign = true; break;
         case 4: size = 1; sign = false; break;
         case 5: size = 2; sign = false; break;
         case 6: size = 4; sign = false; break;
         default: FAULT();
         }
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            uint32_t v;
            if (!load_mem(w, w->x[l][rs1] + (uint32_t)imm, size, sign,
                          (dead >> l) & 1, (int)l, &v))
               FAULT();
            w->x[l][rd] = v;
         }
         break;
      }
      case 0x23: { /* stores (RV32: no SD) */
         const int64_t imm = sext(((insn >> 25) << 5) | ((insn >> 7) & 0x1F), 12);
         unsigned size;
         switch (f3) {
         case 0: size = 1; break;
         case 1: size = 2; break;
         case 2: size = 4; break;
         default: FAULT();
         }
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            const uint32_t addr = w->x[l][rs1] + (uint32_t)imm;
            if (!(killed & (1u << l)) || in_own_stack(w, l, addr, size))
               if (!store_mem(w, addr, w->x[l][rs2], size, (int)l))
                  FAULT();
         }
         break;
      }
      case 0x07: { /* FP loads: FLH / FLW / FLD (Zhinx family: the
                    * destination is the x register file; FLD writes
                    * an even-odd pair) */
         const int64_t imm = sext(insn >> 20, 12);
         if (f3 == 1) {
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               uint32_t v;
               if (!load_mem(w, w->x[l][rs1] + (uint32_t)imm, 2, false,
                             (dead >> l) & 1, (int)l, &v))
                  FAULT();
               w->x[l][rd] = 0xFFFF0000u | v;
            }
         } else if (f3 == 2) {
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               uint32_t v;
               if (!load_mem(w, w->x[l][rs1] + (uint32_t)imm, 4, false,
                             (dead >> l) & 1, (int)l, &v))
                  FAULT();
               w->x[l][rd] = v;
            }
         } else if (f3 == 3) {
            if (rd & 1)
               FAULT(); /* Zdinx pair base must be even */
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               uint32_t lo, hi;
               if (!load_mem(w, w->x[l][rs1] + (uint32_t)imm, 4, false,
                             (dead >> l) & 1, (int)l, &lo) ||
                   !load_mem(w, w->x[l][rs1] + (uint32_t)imm + 4, 4, false,
                             (dead >> l) & 1, (int)l, &hi))
                  FAULT();
               w->x[l][rd] = lo;
               w->x[l][rd + 1] = hi;
            }
         } else {
            FAULT();
         }
         break;
      }
      case 0x27: { /* FP stores: FSH / FSW / FSD */
         const int64_t imm = sext(((insn >> 25) << 5) | ((insn >> 7) & 0x1F), 12);
         if (f3 == 1 || f3 == 2) {
            const unsigned size = f3 == 1 ? 2 : 4;
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               const uint32_t addr = w->x[l][rs1] + (uint32_t)imm;
               if (!(killed & (1u << l)) || in_own_stack(w, l, addr, size))
                  if (!store_mem(w, addr, w->x[l][rs2], size, (int)l))
                     FAULT();
            }
         } else if (f3 == 3) {
            if (rs2 & 1)
               FAULT();
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               const uint32_t addr = w->x[l][rs1] + (uint32_t)imm;
               if (!(killed & (1u << l)) || in_own_stack(w, l, addr, 8)) {
                  if (!store_mem(w, addr, w->x[l][rs2], 4, (int)l) ||
                      !store_mem(w, addr + 4, w->x[l][rs2 + 1], 4, (int)l))
                     FAULT();
               }
            }
         } else {
            FAULT();
         }
         break;
      }
      case 0x1B: /* OP-IMM-32 does not exist on RV32 */
         FAULT();
      case 0x13: { /* OP-IMM */
         const uint32_t imm = (uint32_t)sext(insn >> 20, 12);
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            const uint32_t a = w->x[l][rs1];
            uint32_t r;
            switch (f3) {
            case 0: r = a + imm; break;
            case 2: r = (int32_t)a < (int32_t)imm; break;
            case 3: r = a < imm; break;
            case 4: r = a ^ imm; break;
            case 6: r = a | imm; break;
            case 7: r = a & imm; break;
            case 1: {
               if (f7 != 0)
                  FAULT();
               r = a << ((insn >> 20) & 0x1F);
               break;
            }
            case 5: {
               const unsigned sh = (insn >> 20) & 0x1F;
               if (f7 == 0x00)
                  r = a >> sh;
               else if (f7 == 0x20)
                  r = (uint32_t)((int32_t)a >> sh);
               else
                  FAULT();
               break;
            }
            default: FAULT();
            }
            w->x[l][rd] = r;
         }
         break;
      }
      case 0x3B: /* OP-32 does not exist on RV32 */
         FAULT();
      case 0x33: { /* OP */
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            const uint32_t a = w->x[l][rs1], b = w->x[l][rs2];
            uint32_t r;
            if (f7 == 0x01) { /* M extension */
               const int32_t sa = (int32_t)a, sb = (int32_t)b;
               switch (f3) {
               case 0: r = a * b; break;
               case 1: r = (uint32_t)(((int64_t)sa * sb) >> 32); break;
               case 2: r = (uint32_t)(((int64_t)sa * (uint64_t)b) >> 32); break;
               case 3: r = (uint32_t)(((uint64_t)a * b) >> 32); break;
               case 4:
                  r = b == 0 ? 0xFFFFFFFFu
                             : (sa == INT32_MIN && sb == -1)
                                   ? a /* overflow quotient = dividend */
                                   : (uint32_t)(sa / sb);
                  break;
               case 5: r = b == 0 ? 0xFFFFFFFFu : a / b; break;
               case 6:
                  r = b == 0 ? a
                             : (sa == INT32_MIN && sb == -1)
                                   ? 0
                                   : (uint32_t)(sa % sb);
                  break;
               case 7: r = b == 0 ? a : a % b; break;
               default: FAULT();
               }
            } else if (f7 == 0x00 || f7 == 0x20) {
               const bool sub = f7 == 0x20 && f3 == 0;
               const bool sra = f7 == 0x20 && f3 == 5;
               if (f7 == 0x20 && !sub && !sra)
                  FAULT();
               const unsigned sh = b & 0x1F;
               switch (f3) {
               case 0: r = sub ? a - b : a + b; break;
               case 1: r = a << sh; break;
               case 2: r = (int32_t)a < (int32_t)b; break;
               case 3: r = a < b; break;
               case 4: r = a ^ b; break;
               case 5: r = sra ? (uint32_t)((int32_t)a >> sh) : a >> sh; break;
               case 6: r = a | b; break;
               case 7: r = a & b; break;
               default: FAULT();
               }
            } else {
               FAULT();
            }
            w->x[l][rd] = r;
         }
         break;
      }
      case 0x2F: { /* AMO (A extension + Zacas): the interpreter
                   * issues each lane's AMO to the shim's atomic
                   * provider as ONE request; the provider performs
                   * the read-modify-write indivisibly on the memory
                   * side (scope is by address, ISA section 5.5) and
                   * returns the old value. aq/rl bits are not
                   * modeled. Lanes serialize in lane order. Killed
                   * lanes lose the side effect, like stores: they
                   * read the current value and issue no request.
                   * LR/SC are outside the ISA (ADR-0002) and fault,
                   * as does an AMO with no provider bound. Plain
                   * AMOs are word-sized on RV32; the doubleword
                   * form exists only for AMOCAS (funct5 00101),
                   * whose comparand is the rd operand's contents
                   * (the rd pair also receives the old value),
                   * whose new value is rs2, and whose register
                   * operands are even-odd pairs for the .D form. */
         const unsigned amo_op = f7 >> 2;
         const bool cas = amo_op == 0x05;
         unsigned size;
         if (f3 == 2) size = 4;
         else if (f3 == 3 && cas) size = 8;
         else FAULT();
         if (amo_op == 0x02 || amo_op == 0x03)  /* lr / sc */
            FAULT();
         switch (amo_op) {
         case 0x00: case 0x01: case 0x04: case 0x05: case 0x08:
         case 0x0C: case 0x10: case 0x14: case 0x18: case 0x1C:
            break;
         default:
            FAULT();
         }
         if (size == 8 && ((rd & 1) || (rs2 & 1)))
            FAULT(); /* Zacas .D operands are even-odd pairs */
         if (!w->atomic_op)
            FAULT();
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            const uint32_t addr = w->x[l][rs1];
            uint64_t old;
            if (killed & (1u << l)) {
               /* Emulated read side of a killed lane's AMO: the
                * access is suppressed, so the read takes the
                * ruling-A miss rule (lane_dead=true) -- an
                * out-of-range address (a helper invocation's
                * undefined operand, where the native JIT issues
                * nothing) reads as 0, the robust-atomic result,
                * instead of faulting on an access that is never
                * performed.  In range it reads the current value,
                * exactly as before. */
               uint32_t lo;
               if (!load_mem(w, addr, 4, false, true, (int)l, &lo))
                  FAULT();
               old = lo;
               if (size == 8) {
                  uint32_t hi;
                  if (!load_mem(w, addr + 4, 4, false, true, (int)l, &hi))
                     FAULT();
                  old |= (uint64_t)hi << 32;
               }
            } else if (!mem_check(w, addr, size, LP_LGPU_FAULT_AMO)) {
               FAULT();
            } else if (cas) {
               const uint64_t newv = size == 8
                     ? (w->x[l][rs2] | ((uint64_t)w->x[l][rs2 + 1] << 32))
                     : w->x[l][rs2];
               const uint64_t cmp = size == 8
                     ? (w->x[l][rd] | ((uint64_t)w->x[l][rd + 1] << 32))
                     : w->x[l][rd];
               old = w->atomic_op(w->atomic_opaque, w, addr, amo_op,
                                  size, newv, cmp);
            } else {
               old = w->atomic_op(w->atomic_opaque, w, addr, amo_op,
                                  size, w->x[l][rs2], 0);
            }
            if (size == 4) {
               w->x[l][rd] = (uint32_t)old;
            } else {
               w->x[l][rd] = (uint32_t)old;
               w->x[l][rd + 1] = (uint32_t)(old >> 32);
            }
         }
         break;
      }
      case 0x53: { /* OP-FP: Zfinx/Zdinx/Zhinx arithmetic,
                    * conversions, compares and class, all on the
                    * x register file (FP values are bit patterns;
                    * doubles in even-odd pairs — an odd pair base
                    * is a reserved encoding and faults). The fmv
                    * cross-file forms do not exist under Zfinx (a
                    * bitcast is a register move) and fault. */
         const unsigned rs2f = (insn >> 20) & 0x1F;
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            const uint32_t xa = w->x[l][rs1], xb = w->x[l][rs2];
#define LGPU_PAIR(r) (w->x[l][r] | ((uint64_t)w->x[l][(r) + 1] << 32))
/* SETPAIR must evaluate v exactly once: several call sites pass
 * an expression that reads a source pair (LGPU_PAIR(rs1/rs2)),
 * and rd normally overlaps a source pair in two-address FP code.
 * Evaluating v once per half (the original form) re-read the
 * source pair after the low-word store had overwritten its low
 * half, corrupting the high word of every such result (defect 7:
 * the fround_even magic sequence's fsub.d rd==rs2 among them). */
#define LGPU_SETPAIR(r, v) do { \
               const uint64_t setpair_v_ = (v); \
               w->x[l][r] = (uint32_t)setpair_v_; \
               w->x[l][(r) + 1] = (uint32_t)(setpair_v_ >> 32); \
            } while (0)
#define LGPU_EVEN3() do { \
               if ((rd | rs1 | rs2) & 1) FAULT(); \
            } while (0)
            switch (f7) {
            case 0x00: w->x[l][rd] = bits_f32(ftz_s(canon_s(ftz_s(f32_of(xa)) + ftz_s(f32_of(xb))))); break;
            case 0x01:
               LGPU_EVEN3();
               LGPU_SETPAIR(rd, bits_f64(canon_d(f64_of(LGPU_PAIR(rs1)) + f64_of(LGPU_PAIR(rs2)))));
               break;
            case 0x02: w->x[l][rd] = box_f16(canon_s(f32_of_f16(xa) + f32_of_f16(xb))); break;
            case 0x04: w->x[l][rd] = bits_f32(ftz_s(canon_s(ftz_s(f32_of(xa)) - ftz_s(f32_of(xb))))); break;
            case 0x05:
               LGPU_EVEN3();
               LGPU_SETPAIR(rd, bits_f64(canon_d(f64_of(LGPU_PAIR(rs1)) - f64_of(LGPU_PAIR(rs2)))));
               break;
            case 0x06: w->x[l][rd] = box_f16(canon_s(f32_of_f16(xa) - f32_of_f16(xb))); break;
            case 0x08: w->x[l][rd] = bits_f32(ftz_s(canon_s(ftz_s(f32_of(xa)) * ftz_s(f32_of(xb))))); break;
            case 0x09:
               LGPU_EVEN3();
               LGPU_SETPAIR(rd, bits_f64(canon_d(f64_of(LGPU_PAIR(rs1)) * f64_of(LGPU_PAIR(rs2)))));
               break;
            case 0x0A: w->x[l][rd] = box_f16(canon_s(f32_of_f16(xa) * f32_of_f16(xb))); break;
            case 0x0C: w->x[l][rd] = bits_f32(ftz_s(canon_s(ftz_s(f32_of(xa)) / ftz_s(f32_of(xb))))); break;
            case 0x0D:
               LGPU_EVEN3();
               LGPU_SETPAIR(rd, bits_f64(canon_d(f64_of(LGPU_PAIR(rs1)) / f64_of(LGPU_PAIR(rs2)))));
               break;
            case 0x0E: w->x[l][rd] = box_f16(canon_s(f32_of_f16(xa) / f32_of_f16(xb))); break;
            case 0x2C:
               if (rs2f != 0) FAULT();
               w->x[l][rd] = bits_f32(ftz_s(canon_s(sqrtf(ftz_s(f32_of(xa))))));
               break;
            case 0x2D:
               if (rs2f != 0 || (rs1 & 1) || (rd & 1)) FAULT();
               LGPU_SETPAIR(rd, bits_f64(canon_d(sqrt(f64_of(LGPU_PAIR(rs1))))));
               break;
            case 0x2E:
               if (rs2f != 0) FAULT();
               w->x[l][rd] = box_f16(canon_s(sqrtf(f32_of_f16(xa))));
               break;
            case 0x10: case 0x11: case 0x12: { /* fsgnj.s / .d / .h */
               uint32_t r;
               if (f7 == 0x11) {
                  LGPU_EVEN3();
                  const uint64_t av = LGPU_PAIR(rs1), bv = LGPU_PAIR(rs2);
                  uint64_t rv;
                  switch (f3) {
                  case 0: rv = (av & 0x7FFFFFFFFFFFFFFFull) | (bv & 0x8000000000000000ull); break;
                  case 1: rv = (av & 0x7FFFFFFFFFFFFFFFull) | (~bv & 0x8000000000000000ull); break;
                  case 2: rv = (av & 0x7FFFFFFFFFFFFFFFull) | ((av ^ bv) & 0x8000000000000000ull); break;
                  default: FAULT();
                  }
                  LGPU_SETPAIR(rd, rv);
                  break;
               }
               const uint32_t mask = f7 == 0x10 ? 0x7FFFFFFFu : 0x7FFFu;
               const uint32_t sign = f7 == 0x10 ? 0x80000000u : 0x8000u;
               switch (f3) {
               case 0: r = (xa & mask) | (xb & sign); break;
               case 1: r = (xa & mask) | (~xb & sign); break;
               case 2: r = (xa & mask) | ((xa ^ xb) & sign); break;
               default: FAULT();
               }
               w->x[l][rd] = f7 == 0x10 ? r : (0xFFFF0000u | r);
               break;
            }
            case 0x14:
               if (f3 == 0) w->x[l][rd] = bits_f32(ftz_s(fmin_s(ftz_s(f32_of(xa)), ftz_s(f32_of(xb)))));
               else if (f3 == 1) w->x[l][rd] = bits_f32(ftz_s(fmax_s(ftz_s(f32_of(xa)), ftz_s(f32_of(xb)))));
               else FAULT();
               break;
            case 0x15:
               LGPU_EVEN3();
               if (f3 == 0) LGPU_SETPAIR(rd, bits_f64(fmin_d(f64_of(LGPU_PAIR(rs1)), f64_of(LGPU_PAIR(rs2)))));
               else if (f3 == 1) LGPU_SETPAIR(rd, bits_f64(fmax_d(f64_of(LGPU_PAIR(rs1)), f64_of(LGPU_PAIR(rs2)))));
               else FAULT();
               break;
            case 0x16:
               if (f3 == 0) w->x[l][rd] = box_f16(fmin_s(f32_of_f16(xa), f32_of_f16(xb)));
               else if (f3 == 1) w->x[l][rd] = box_f16(fmax_s(f32_of_f16(xa), f32_of_f16(xb)));
               else FAULT();
               break;
            case 0x20: /* fcvt.s.d / fcvt.s.h */
               if (rs2f == 1) {
                  if ((rs1 & 1)) FAULT();
                  w->x[l][rd] = bits_f32(ftz_s(canon_s((float)f64_of(LGPU_PAIR(rs1)))));
               } else if (rs2f == 2)
                  w->x[l][rd] = bits_f32(canon_s(f32_of_f16(xa)));
               else
                  FAULT();
               break;
            case 0x21: /* fcvt.d.s / fcvt.d.h */
               if (rd & 1) FAULT();
               if (rs2f == 0)
                  LGPU_SETPAIR(rd, bits_f64(canon_d((double)ftz_s(f32_of(xa)))));
               else if (rs2f == 2)
                  LGPU_SETPAIR(rd, bits_f64(canon_d((double)f32_of_f16(xa))));
               else
                  FAULT();
               break;
            case 0x22: /* fcvt.h.s / fcvt.h.d */
               if (rs2f == 0)
                  w->x[l][rd] = box_f16(ftz_s(f32_of(xa)));
               else if (rs2f == 1) {
                  if (rs1 & 1) FAULT();
                  w->x[l][rd] = box_f16((float)f64_of(LGPU_PAIR(rs1)));
               } else
                  FAULT();
               break;
            case 0x50: case 0x51: case 0x52: { /* feq/flt/fle .s/.d/.h */
               bool cond;
               if (f3 > 2) FAULT();
               if (f7 == 0x50) {
                  const float a = ftz_s(f32_of(xa)), b = ftz_s(f32_of(xb));
                  cond = f3 == 2 ? a == b : f3 == 1 ? a < b : a <= b;
               } else if (f7 == 0x51) {
                  /* Compares write a SCALAR result: only the two
                   * source pairs must be even-based (LGPU_EVEN3
                   * would also demand an even rd and fault legal
                   * code -- an odd compare destination is the
                   * compiler's normal allocation). */
                  if ((rs1 | rs2) & 1) FAULT();
                  const double a = f64_of(LGPU_PAIR(rs1)), b = f64_of(LGPU_PAIR(rs2));
                  cond = f3 == 2 ? a == b : f3 == 1 ? a < b : a <= b;
               } else {
                  const float a = f32_of_f16(xa), b = f32_of_f16(xb);
                  cond = f3 == 2 ? a == b : f3 == 1 ? a < b : a <= b;
               }
               w->x[l][rd] = cond ? 1 : 0;
               break;
            }
            case 0x60: case 0x61: case 0x62: { /* fcvt.{w,wu}.{s,d,h}
                                                * (.l/.lu do not exist
                                                * on RV32 and fault) */
               if (!fcvt_ok_rm(f3)) FAULT();
               if (f7 == 0x61 && (rs1 & 1)) FAULT();
               const double v = fcvt_round(f7 == 0x60 ? (double)ftz_s(f32_of(xa))
                                           : f7 == 0x61 ? f64_of(LGPU_PAIR(rs1))
                                                        : (double)f32_of_f16(xa), f3);
               switch (rs2f) {
               case 0:
                  w->x[l][rd] = (uint32_t)
                     (isnan(v) ? 0 : v >= 2147483648.0 ? INT32_MAX
                                   : v < -2147483648.0 ? INT32_MIN
                                   : (int32_t)v);
                  break;
               case 1:
                  w->x[l][rd] =
                     isnan(v) ? 0u : v >= 4294967296.0 ? UINT32_MAX
                                    : v <= -1.0 ? 0u : (uint32_t)v;
                  break;
               default: FAULT();
               }
               break;
            }
            case 0x68: case 0x69: case 0x6A: { /* fcvt.{s,d,h}.{w,wu} */
               switch (f7) {
               case 0x68:
                  if (rs2f == 0) w->x[l][rd] = bits_f32((float)(int32_t)xa);
                  else if (rs2f == 1) w->x[l][rd] = bits_f32((float)xa);
                  else FAULT();
                  break;
               case 0x69:
                  if (rd & 1) FAULT();
                  if (rs2f == 0) LGPU_SETPAIR(rd, bits_f64((double)(int32_t)xa));
                  else if (rs2f == 1) LGPU_SETPAIR(rd, bits_f64((double)xa));
                  else FAULT();
                  break;
               default: /* 0x6A */
                  if (rs2f == 0) w->x[l][rd] = box_f16((float)(int32_t)xa);
                  else if (rs2f == 1) w->x[l][rd] = box_f16((float)xa);
                  else FAULT();
                  break;
               }
               break;
            }
            case 0x70: case 0x71: case 0x72: { /* fclass.{s,d,h}
                                                * (f3=0 was fmv.x.*,
                                                * gone under Zfinx) */
               if (rs2f != 0 || f3 != 1) FAULT();
               unsigned cls;
               if (f7 == 0x70) {
                  const float a = f32_of(xa);
                  if (isinf(a)) cls = signbit(a) ? 0x01 : 0x80;
                  else if (isnan(a)) cls = xa & 0x400000u ? 0x200 : 0x100;
                  else if (a == 0.0f) cls = signbit(a) ? 0x08 : 0x10;
                  else if (fpclassify(a) == FP_SUBNORMAL) cls = signbit(a) ? 0x04 : 0x20;
                  else cls = signbit(a) ? 0x02 : 0x40;
               } else if (f7 == 0x71) {
                  if (rs1 & 1) FAULT();
                  const uint64_t pa = LGPU_PAIR(rs1);
                  const double a = f64_of(pa);
                  if (isinf(a)) cls = signbit(a) ? 0x01 : 0x80;
                  else if (isnan(a)) cls = pa & 0x8000000000000ull ? 0x200 : 0x100;
                  else if (a == 0.0) cls = signbit(a) ? 0x08 : 0x10;
                  else if (fpclassify(a) == FP_SUBNORMAL) cls = signbit(a) ? 0x04 : 0x20;
                  else cls = signbit(a) ? 0x02 : 0x40;
               } else {
                  const float a = f32_of_f16(xa);
                  if (isinf(a)) cls = signbit(a) ? 0x01 : 0x80;
                  else if (isnan(a)) cls = xa & 0x200u ? 0x200 : 0x100;
                  else if (a == 0.0f) cls = signbit(a) ? 0x08 : 0x10;
                  else if (fpclassify(a) == FP_SUBNORMAL) cls = signbit(a) ? 0x04 : 0x20;
                  else cls = signbit(a) ? 0x02 : 0x40;
               }
               w->x[l][rd] = cls;
               break;
            }
            default:
               FAULT();
            }
#undef LGPU_PAIR
#undef LGPU_SETPAIR
#undef LGPU_EVEN3
         }
         break;
      }
      case 0x43: case 0x47: case 0x4B: case 0x4F: { /* fmadd family
                                                      * (.s/.d/.h) */
         const unsigned rs3 = (insn >> 27) & 0x1F;
         const unsigned fmt = (insn >> 25) & 0x3;
         if (fmt > 2)
            FAULT();
         if (fmt == 1 && ((rd | rs1 | rs2 | rs3) & 1))
            FAULT();
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            if (fmt == 0) {
               const float a = ftz_s(f32_of(w->x[l][rs1]));
               const float b = ftz_s(f32_of(w->x[l][rs2]));
               const float c = ftz_s(f32_of(w->x[l][rs3]));
               float r;
               switch (opcode) {
               case 0x43: r = fmaf(a, b, c); break;
               case 0x47: r = fmaf(a, b, -c); break;
               case 0x4B: r = fmaf(-a, b, c); break;
               default:   r = fmaf(-a, b, -c); break;
               }
               w->x[l][rd] = bits_f32(ftz_s(canon_s(r)));
            } else if (fmt == 1) {
               const double a = f64_of(w->x[l][rs1] | ((uint64_t)w->x[l][rs1 + 1] << 32));
               const double b = f64_of(w->x[l][rs2] | ((uint64_t)w->x[l][rs2 + 1] << 32));
               const double c = f64_of(w->x[l][rs3] | ((uint64_t)w->x[l][rs3 + 1] << 32));
               double r;
               switch (opcode) {
               case 0x43: r = fma(a, b, c); break;
               case 0x47: r = fma(a, b, -c); break;
               case 0x4B: r = fma(-a, b, c); break;
               default:   r = fma(-a, b, -c); break;
               }
               const uint64_t bits = bits_f64(canon_d(r));
               w->x[l][rd] = (uint32_t)bits;
               w->x[l][rd + 1] = (uint32_t)(bits >> 32);
            } else {
               const float a = f32_of_f16(w->x[l][rs1]);
               const float b = f32_of_f16(w->x[l][rs2]);
               const float c = f32_of_f16(w->x[l][rs3]);
               float r;
               switch (opcode) {
               case 0x43: r = fmaf(a, b, c); break;
               case 0x47: r = fmaf(a, b, -c); break;
               case 0x4B: r = fmaf(-a, b, c); break;
               default:   r = fmaf(-a, b, -c); break;
               }
               w->x[l][rd] = box_f16(canon_s(r));
            }
         }
         break;
      }
      case 0x0F: /* FENCE / FENCE.I: no-ops in the interpreter */
         break;
      case 0x73: { /* SYSTEM: CSR ops */
         if (f3 == 0)
            FAULT(); /* ecall/ebreak are not shader instructions */
         const uint32_t csr = insn >> 20;
         /* All Xlgpu CSRs are read-only in v1: any form that can write
          * (csrrw/csrrc, or csrrs with rs1 != x0) is illegal. */
         if (f3 == 1 || f3 == 3 || (f3 == 2 && rs1 != 0))
            FAULT();
         if (!w->csr_read)
            FAULT();
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            uint64_t v;
            if (csr == LGPU_CSR_SPRMAP) {
               /* Landing 3: the mapping CSR is warp state, not
                * launch state -- the csr_read callback cannot
                * see it, so it is served here. (Writing forms
                * faulted above, as for every Xlgpu CSR.) */
               v = w->spr_base[l];
            } else if (csr == LGPU_CSR_HELPER) {
               /* Helper state is warp state for the same reason:
                * the callback sees only the launch-time coverage
                * (the born-dead mask), but a lane demoted or
                * discarded earlier in this warp is a helper from
                * that point on (xlate-smalls: the
                * draw.shader_invocation.helper_invocation cases
                * read IsHelperInvocation after a demote).  `dead`
                * is exactly the born-dead mask plus every lane
                * killed so far. */
               v = (dead >> l) & 1;
            } else {
               if (!w->csr_read(w->csr_opaque, l, csr, &v))
                  FAULT();
            }
            w->x[l][rd] = v;
         }
         break;
      }
      case OP_CUSTOM0: {
         if (f7 == SETRECON_WIDE_HI_FUNCT7) {
            /* setrecon.wide.hi: arm the high imm18; the next word
             * is the wide consumer (see lgpu_enc.h). */
            pending_wide_hi = sext((((insn >> 12) & 0x1FFF)) |
                                   (((insn >> 7) & 0x1F) << 13), 18);
         } else if (f7 == SETRECON_WIDE_FUNCT7 ||
                    f7 == SETRECON_BREAK_WIDE_FUNCT7 ||
                    f7 == SETRECON_CONTINUE_WIDE_FUNCT7) {
            const int64_t off = (pending_wide_hi << 18) |
               (int64_t)((((insn >> 12) & 0x1FFF)) |
                         (((insn >> 7) & 0x1F) << 13));
            pending_wide_hi = 0;
            if (f7 == SETRECON_WIDE_FUNCT7) {
               pending_recon = (uint32_t)(pc + off);
               pending_break = RECON_NONE;
               pending_continue = RECON_NONE;
            } else if (f7 == SETRECON_BREAK_WIDE_FUNCT7)
               pending_break = (uint32_t)(pc + off);
            else
               pending_continue = (uint32_t)(pc + off);
         } else if (f7 == LGPU_SETRECON_FAR_FUNCT7 ||
             f7 == SETRECON_BREAK_FAR_FUNCT7 ||
             f7 == SETRECON_CONTINUE_FAR_FUNCT7 ||
             f7 == SETRECON_XFAR_FUNCT7 ||
             f7 == SETRECON_BREAK_XFAR_FUNCT7 ||
             f7 == SETRECON_CONTINUE_XFAR_FUNCT7) {
            /* setrecon.far (pinned, spec ADR-0014; see lgpu_enc.h):
             * 18-bit signed byte offset, imm[12:0] in bits [24:12],
             * imm[17:13] in bits [11:7].  The .break/.continue
             * companions (pinned 2026-12-25) share the layout.  The
             * .xfar trio (ADR-0014 amendment, 2026-12-27) shares it
             * too, with the field a signed word offset (byte
             * offset >> 2, range +-512 KiB). */
            const bool xfar = f7 >= SETRECON_XFAR_FUNCT7;
            const int64_t off = sext((((insn >> 12) & 0x1FFF)) |
                                     (((insn >> 7) & 0x1F) << 13), 18)
                                << (xfar ? 2 : 0);
            if (f7 == LGPU_SETRECON_FAR_FUNCT7 ||
                f7 == SETRECON_XFAR_FUNCT7) {
               pending_recon = (uint32_t)(pc + off);
               pending_break = RECON_NONE;
               pending_continue = RECON_NONE;
            } else if (f7 == SETRECON_BREAK_FAR_FUNCT7 ||
                       f7 == SETRECON_BREAK_XFAR_FUNCT7)
               pending_break = (uint32_t)(pc + off);
            else
               pending_continue = (uint32_t)(pc + off);
         } else if (f7 == SETRECON_FUNCT7 ||
                    f7 == SETRECON_BREAK_FUNCT7 ||
                    f7 == SETRECON_CONTINUE_FUNCT7) {
            /* setrecon: imm13 signed byte offset in bits [24:12].
             * The imm's low bits occupy the funct3 position, so
             * decode is by funct7 alone (the Spike extlib agrees;
             * the pin's "funct3 = 0" phrase is erratum E-S4-2).
             * A merge setrecon clears any escape points armed for
             * an earlier branch; the translator emits the escape
             * companions immediately after it. */
            const int64_t off = sext((insn >> 12) & 0x1FFF, 13);
            if (f7 == SETRECON_FUNCT7) {
               pending_recon = (uint32_t)(pc + off);
               pending_break = RECON_NONE;
               pending_continue = RECON_NONE;
            } else if (f7 == SETRECON_BREAK_FUNCT7)
               pending_break = (uint32_t)(pc + off);
            else
               pending_continue = (uint32_t)(pc + off);
         } else if (f7 == MASKCTL_FUNCT7 && f3 == KILL_FUNCT3) {
            dead |= active; /* deferred kill: side effects stop, data flows */
            killed |= active;
         } else if (f7 == MASKCTL_FUNCT7 && f3 == ENDPGM_FUNCT3) {
            exited |= active;
            active = 0;
            if (sp == 0)
               RET_DONE();
            bool done = false;
            arrive(stack, &sp, &active, exited, &next_pc, &done);
            if (done)
               RET_DONE();
            pc = next_pc;
            continue;
         } else if (f7 == SYNC_FUNCT7 && f3 == SYNCWARP_FUNCT3) {
            /* syncwarp: the warp executes in lockstep under one
             * PC, so the named participants are converged by
             * construction, and its warp-scope acqrel fence is
             * satisfied by program order. No state change. */
         } else if (f7 == SYNC_FUNCT7 && f3 == BARWG_FUNCT3) {
            /* bar.wg: suspend the warp just past the barrier. The
             * CS shim's workgroup scheduler resumes it (via
             * lp_lgpu_warp_run_slice) once every live warp of the
             * workgroup has arrived; lp_lgpu_warp_run treats a
             * barrier with no scheduler as immediately complete.
             * The .wg acqrel fence is honored by the scheduler's
             * release protocol: execution is single-threaded, so
             * every write an arrived warp made is visible to all
             * warps after release. */
            pc = next_pc;
            steps = 0;
            SAVE_EXEC();
            return LP_LGPU_RUN_BARRIER;
         } else if (f7 == LGPU_MASK_FUNCT7) {
            /* Mask group (pinned M5, E-M5-3; groupmask pinned
             * 2026-12-25): ballot/vote participants are the
             * groupmask lanes -- the innermost setrecon region's
             * exec mask minus dead/helper and exited lanes.
             * Expanding through unarmed (compiler-created) frames
             * keeps lanes deferred by a backend-expanded select
             * in the participant set, and dropping dead lanes
             * keeps fragment helpers and partial-subgroup lanes
             * out of it; both are subgroup semantics the raw
             * exec mask does not carry. Results are written to
             * the executing lanes; a deferred participant writes
             * the same value when its side runs. */
            uint32_t group = active;
            for (int i = sp - 1; i >= 0 && !stack[i].armed; i--)
               group = stack[i].restore_mask & ~exited;
            group &= ~exited;
            if (!w->group_include_dead)
               group &= ~dead;
            if (f3 == LGPU_MASK_F3_ACTIVEMASK) {
               for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1)
                     w->x[__builtin_ctz(lane_m)][rd] = active;
            } else if (f3 == LGPU_MASK_F3_GROUPMASK) {
               for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1)
                     w->x[__builtin_ctz(lane_m)][rd] = group;
            } else if (f3 == LGPU_MASK_F3_BALLOT) {
               uint32_t m = 0;
               for (unsigned l = 0; l < 32; l++)
                  if ((group & (1u << l)) && w->x[l][rs1] != 0)
                     m |= 1u << l;
               for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1)
                     w->x[__builtin_ctz(lane_m)][rd] = m;
            } else if (f3 == LGPU_MASK_F3_VOTE_ALL ||
                       f3 == LGPU_MASK_F3_VOTE_ANY ||
                       f3 == LGPU_MASK_F3_VOTE_UNI) {
               bool any_t = false, any_f = false;
               for (unsigned l = 0; l < 32; l++)
                  if (group & (1u << l)) {
                     if (w->x[l][rs1] != 0) any_t = true;
                     else any_f = true;
                  }
               const uint64_t r = (f3 == LGPU_MASK_F3_VOTE_ALL)
                     ? (uint64_t)!any_f
                     : (f3 == LGPU_MASK_F3_VOTE_ANY)
                           ? (uint64_t)any_t
                           : (uint64_t)!(any_t && any_f);
               for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1)
                     w->x[__builtin_ctz(lane_m)][rd] = r;
            } else {
               FAULT();
            }
         } else if (f7 == LGPU_SHFL_IDX_FUNCT7 ||
                    f7 == LGPU_SHFL_UPDOWN_FUNCT7 ||
                    f7 == LGPU_SHFL_BFLY_FUNCT7) {
            /* shfl group (pinned M5, E-M5-3): snapshot sources
             * before any lane writes its destination; segment
             * width is the full warp; an out-of-range up/down
             * source yields the lane's own value. */
            /* Under Zfinx both shfl classes move a 32-bit pattern
             * in the x file; the F3_F bit is decoded and ignored. */
            uint32_t snap[32];
            for (unsigned l = 0; l < 32; l++)
               snap[l] = w->x[l][rs1];
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               const uint32_t sel = w->x[l][rs2];
               unsigned src;
               if (f7 == LGPU_SHFL_IDX_FUNCT7) {
                  src = sel & 31u;
               } else if (f7 == LGPU_SHFL_BFLY_FUNCT7) {
                  src = (l ^ sel) & 31u;
               } else if (f3 & LGPU_SHFL_F3_DOWN_BIT) {
                  src = (sel > 31u - l) ? l : l + sel;
               } else {
                  src = (sel > l) ? l : l - sel;
               }
               w->x[l][rd] = snap[src];
            }
         } else if (f7 >= LGPU_SFU_RCP_FUNCT7 &&
                    f7 <= LGPU_SFU_LOG2_FUNCT7) {
            /* SFU (S5): R-type on x-registers (rd = dest, rs1 = src;
             * the value is an f32 bit pattern under Zfinx),
             * funct3 = 0, rs2 = 0. Data flow only, like interp:
             * dead (killed) lanes still evaluate. */
            if (f3 != 0 || rs2 != 0)
               FAULT();
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               const float a = f32_of(w->x[l][rs1]);
               float r;
               switch (f7) {
               case LGPU_SFU_RCP_FUNCT7:        r = lgpu_sfu_rcp(a); break;
               case LGPU_SFU_RSQRT_FUNCT7:      r = lgpu_sfu_rsqrt(a); break;
               case LGPU_SFU_SQRT_APPROX_FUNCT7: r = lgpu_sfu_sqrt_approx(a); break;
               case LGPU_SFU_SIN_FUNCT7:        r = lgpu_sfu_sin(a); break;
               case LGPU_SFU_COS_FUNCT7:        r = lgpu_sfu_cos(a); break;
               case LGPU_SFU_EXP2_FUNCT7:       r = lgpu_sfu_exp2(a); break;
               case LGPU_SFU_LOG2_FUNCT7:       r = lgpu_sfu_log2(a); break;
               default: FAULT();
               }
               w->x[l][rd] = bits_f32(r);
            }
         } else if (f7 == FENCE_ACQ_FUNCT7 || f7 == FENCE_REL_FUNCT7 ||
                    f7 == FENCE_ACQREL_FUNCT7) {
            /* fence.* (entrants L3, 2026-12-25): a real host
             * seq-cst fence. The single-threaded assumption this
             * arm used to make is false for FS stamps, which run
             * concurrently on llvmpipe threads: an atomic-access
             * guard store in one stamp must order the payload
             * store before it against a partner stamp's guard
             * load and payload load (memory_model
             * message_passing). The scope encoding (funct3) is
             * validated; every scope takes the full host fence,
             * the conservative form. */
            if (f3 > LGPU_FENCE_SCOPE_SYS)
               FAULT();
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
         } else {
            FAULT();
         }
         break;
      }
      case OP_CUSTOM1: {
         if (f7 == INTERP_FUNCT7) {
            /* interp: attr[4:0] in [19:15], attr[7:5] in [14:12],
             * mode in [24:20], destination x-register in rd (the
             * result is an f32 bit pattern under Zfinx)
             * (isa/lgpu_isa.py enc_interp). Data flow only: killed
             * (dead) lanes still evaluate, per deferred-kill rules. */
            const unsigned attr = ((insn >> 15) & 0x1F) |
                                  (((insn >> 12) & 0x7) << 5);
            const unsigned mode = (insn >> 20) & 0x1F;
            /* EXPLICIT (mode bit 4) with CENTROID is an undefined
             * combination (isa/lgpu_isa.py INTERP_MODE_EXPLICIT). */
            if (((mode & LGPU_INTERP_MODE_EXPLICIT) &&
                 (mode & LGPU_INTERP_MODE_CENTROID)) ||
                attr >= w->interp_channels || !w->interp_a0)
               FAULT();
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               float v;
               if (mode & LGPU_INTERP_MODE_FLAT) {
                  v = w->interp_a0[attr];
               } else {
                  float px = (float)w->interp_pix_x[l];
                  float py = (float)w->interp_pix_y[l];
                  /* Exactly the native sequence (lp_bld_interp.c
                   * interp_attrib_linear + perspective divide):
                   * fmaf in dadx-then-dady order, then a * (1/w)
                   * with w from the same form and an exact divide.
                   * CENTROID / AT_SAMPLE bits move the evaluation
                   * point by the launch's per-mode delta (the
                   * native path adds the mode offset to the pixel
                   * offset before the same fma); the deltas are
                   * zero unless the FS shim set them for an MS
                   * variant, so single-sample evaluation is
                   * unchanged. The plain (CENTER) path likewise
                   * adds the launch's center displacement
                   * (interp_off_cen): the setup frame is
                   * pre-shifted to pixel centers only at
                   * coverage 1 (lp_setup.c pixel_offset), so at
                   * coverage > 1 the native builder adds
                   * pix_center_offset for CENTER inputs itself
                   * (lp_bld_interp.c attribs_update_simple) and
                   * the op adds the shim-published equivalent
                   * (xlate-mseval). The perspective w below uses
                   * the same moved point, as the native path
                   * does. */
                  if (mode & LGPU_INTERP_MODE_EXPLICIT) {
                     /* The evaluation point rides the staging
                      * registers (xlate B-INTERPIDX; the ISA spec
                      * documents the carriage beside
                      * INTERP_MODE_EXPLICIT): with AT_SAMPLE, the
                      * sample index in t2 (x7) selects the
                      * launch-published sample position; alone,
                      * the f32 offset pair in t4/t5 (x29/x30)
                      * displaces the point by the launch's center
                      * displacement first and the staged offset
                      * second -- the native builder's add order
                      * (lp_bld_interp.c lp_build_interp_soa,
                      * CENTER with offsets). */
                     if (mode & LGPU_INTERP_MODE_AT_SAMPLE) {
                        const unsigned k = w->x[l][7];
                        if (k >= w->interp_samp_count)
                           FAULT();
                        px += w->interp_samp_pos[k][0];
                        py += w->interp_samp_pos[k][1];
                     } else {
                        px += w->interp_off_cen;
                        px += f32_of(w->x[l][29]);
                        py += w->interp_off_cen;
                        py += f32_of(w->x[l][30]);
                     }
                  } else if (mode & LGPU_INTERP_MODE_AT_SAMPLE) {
                     px += w->interp_samp_dx;
                     py += w->interp_samp_dy;
                  } else if (mode & LGPU_INTERP_MODE_CENTROID) {
                     px += w->interp_cent_dx[l];
                     py += w->interp_cent_dy[l];
                  } else {
                     px += w->interp_off_cen;
                     py += w->interp_off_cen;
                  }
                  v = fmaf(w->interp_dadx[attr], px, w->interp_a0[attr]);
                  v = fmaf(w->interp_dady[attr], py, v);
                  if (!(mode & LGPU_INTERP_MODE_NOPERSPECTIVE)) {
                     float wv = fmaf(w->interp_w_dadx, px, w->interp_w_a0);
                     wv = fmaf(w->interp_w_dady, py, wv);
                     v = v * (1.0f / wv);
                  }
               }
               w->x[l][rd] = bits_f32(v);
            }
            break;
         }
         if ((f7 & 0x1F) == LGPU_SPRS_FUNCT5) {
            /* spr window switch group (Landing 3): funct7 =
             * (aux<<5)|0x06; aux bit0 = wait form, aux bit1 =
             * divergent-context marker (translator
             * elimination-pass metadata, ignored here). The
             * rs1 field names the target base bank (0..29;
             * 30/31 are illegal -- the triple base..base+2
             * must fit the 32 banks). This group replaces the
             * retired Landing-2 transfer group on the same
             * tag. The wait form stalls until the target
             * triple's banks are idle: this interpreter
             * completes tex ops synchronously, so no busy bit
             * is ever set at an instruction boundary and the
             * wait is satisfied by construction (the bits are
             * cleared defensively). A wait switch to the
             * current base is a pure wait. Per active lane:
             * flush the old window, set the base, load the new
             * window; CSR lgpu.sprmap reads the base back
             * (SYSTEM arm). */
            const unsigned base = rs1;
            const unsigned aux = f7 >> 5;
            if (base > LGPU_SPR_MAP_BASE_MAX)
               FAULT();
            if (aux & LGPU_SPRS_AUX_WAIT)
               for (unsigned b = base; b < base + 3; b++)
                  w->spr_busy &= ~(1u << b);
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               spr_flush_lane(w, l);
               w->spr_base[l] = (uint8_t)base;
               spr_load_lane(w, l);
            }
            break;
         }
         if ((f7 & 0x1F) == LGPU_SPRPP_FUNCT5) {
            /* spr push/pop group (Landing 2): funct7 =
             * (aux<<5)|0x07; funct3 0 = push, 1 = pop; aux =
             * banks-1 (0 = one bank, 1 = two consecutive banks;
             * 2/3 reserved); rs1 field = first bank; rs2/rd = 0.
             * The banks move through the lane's ordinary stack
             * (x2): push decrements the pointer by 32 bytes per
             * bank and stores the banks in slot order starting
             * at the new pointer; pop is the exact inverse.
             * Lanes outside the participating set (inactive,
             * dead, exited) neither move data nor their pointer:
             * a push/pop is a memory side effect. */
            const unsigned bank = rs1;
            const unsigned nbanks = (f7 >> 5) + 1;
            if (f3 > LGPU_SPRPP_F3_POP || (f7 >> 5) > 1 ||
                rd != 0 || rs2 != 0 || bank + nbanks > 32)
               FAULT();
            /* Landing 3: push reads canonical spr and pop
             * overwrites it; reconcile the window caches on
             * both sides (flush warp-wide, reload the
             * participating lanes). */
            spr_flush_warp(w, active);
            const uint32_t part = active & ~dead & ~exited;
            for (uint32_t lane_m = part; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               if (!(part & (1u << l)))
                  continue;
               uint32_t sp = w->x[l][2];
               if (f3 == LGPU_SPRPP_F3_PUSH) {
                  sp -= 32 * nbanks;
                  uint32_t addr = sp;
                  for (unsigned b = 0; b < nbanks; b++)
                     for (unsigned s = 0; s < 8; s++, addr += 4)
                        if (!store_mem(w, addr,
                                       w->spr[l][(bank + b) * 8 + s], 4,
                                       (int)l))
                           FAULT();
                  w->x[l][2] = sp;
               } else {
                  uint32_t addr = sp;
                  for (unsigned b = 0; b < nbanks; b++)
                     for (unsigned s = 0; s < 8; s++, addr += 4) {
                        uint32_t v;
                        if (!load_mem(w, addr, 4, false, false, (int)l, &v))
                           FAULT();
                        w->spr[l][(bank + b) * 8 + s] = v;
                     }
                  w->x[l][2] = sp + 32 * nbanks;
               }
            }
            for (uint32_t lane_m = part; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               if (!(part & (1u << l)))
                  continue;
               spr_load_lane(w, l);
            }
            break;
         }
         if ((f7 & 0x1F) == LGPU_TEX_FUNCT5 ||
             (f7 & 0x1F) == LGPU_IATOM_FUNCT5 ||
             (f7 & 0x1F) == LGPU_STEX_FUNCT5 ||
             (f7 & 0x1F) == LGPU_DQUERY_FUNCT5) {
            /* tex group (S3): funct7 = (aux<<5)|0x03; iatom group
             * (2026-12-07, ruling (a')): funct7 = (aux<<5)|0x04;
             * stex group (2026-12-07): funct7 = (aux<<5)|0x05;
             * dquery group (Landing 2): funct7 = 0x08.
             * All go to the tex callback, which switches on
             * op.group. Landing 2 bank model: the rd field is
             * the destination SPR bank and the rs2 field the
             * source SPR bank for tex/stex/iatom; for dquery
             * rd/rs1/rs2 are the result/handle/lod registers,
             * except dquery.lodq (B-LODQ, funct3 3), whose rs2
             * field is the source SPR bank of staged
             * coordinates (sampler handle in x7) and whose
             * result is the (clamped, computed) lod pair at
             * rd/rd+1; dquery.size32 (funct3 4, aux =
             * dimension component) writes one full-32-bit
             * dimension at rd. Reserved dquery funct3 5..7
             * fault in the callback. */
            if (!w->tex_op)
               FAULT();
            struct lp_lgpu_tex_op op;
            op.group = f7 & 0x1F;
            op.funct3 = f3;
            op.aux = f7 >> 5;
            op.dst_bank = rd;
            op.src_bank = rs2;
            op.rs1 = rs1;
            op.rs2 = rs2;
            op.rd = rd;
            op.active = active;
            op.dead = dead;
            op.exited = exited;
            /* Landing 3: the tex callback reads source banks
             * and writes destination banks in canonical spr
             * (lp_lgpu_spr_rd / lp_lgpu_spr_wr); reconcile the
             * window caches on both sides of the call. The
             * second sync covers the two-bank destination
             * forms. dquery is excluded: it writes x registers
             * (its dst_bank field carries the result register
             * number, not a bank), and a bank sync could
             * overwrite a just-written result pair. */
            spr_flush_warp(w, active);
            if (!w->tex_op(w->tex_opaque, w, &op))
               FAULT();
            if (op.group != LGPU_DQUERY_FUNCT5) {
               spr_sync_bank(w, op.dst_bank, active);
               spr_sync_bank(w, op.dst_bank + 1, active);
            }
            break;
         }
         if (f7 == LGPU_TRACE_FUNCT7) {
            /* trace.query (pinned M5, E-M5-1): synchronous in the
             * fork — the shim's traversal service runs the query
             * and installs the hit record before returning. */
            if (f3 != LGPU_TRACE_F3_QUERY || !w->trace_op)
               FAULT();
            struct lp_lgpu_trace_op op;
            op.group_base = rd;
            op.rs1 = rs1;
            op.rs2 = rs2;
            op.active = active;
            op.dead = dead;
            op.exited = exited;
            if (!w->trace_op(w->trace_opaque, w, &op))
               FAULT();
            break;
         }
         if (f7 != GFXIO_FUNCT7)
            FAULT();
         if (f3 == RTWRITE_FUNCT3) {
            const unsigned fb = rd; /* x-register base in the rd field */
            if (fb + 3 > 31)
               FAULT();
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               if (!(active & (1u << l)) || (dead & (1u << l)))
                  continue;
               const uint32_t rt = w->x[l][rs1];
               if (rt >= LP_LGPU_MAX_OUTPUTS)
                  FAULT();
               for (unsigned c = 0; c < 4; c++) {
                  const uint32_t bits = w->x[l][fb + c];
                  memcpy(&w->rt_color[rt][l][c], &bits, 4);
               }
               w->rt_written[rt] |= 1u << l;
            }
         } else if (f3 == ZWRITE_FUNCT3) {
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               if (!(active & (1u << l)) || (dead & (1u << l)))
                  continue;
               const uint32_t bits = w->x[l][rd];
               memcpy(&w->depth_value[l], &bits, 4);
               w->depth_written |= 1u << l;
            }
         } else if (f3 == STWRITE_FUNCT3) {
            /* stwrite (xlate B-OUT tail): the shader-written
             * stencil reference, recorded per lane like zwrite's
             * depth; the FS shim's late stencil test consumes it
             * as the reference for both faces. The recorded value
             * is masked to 8 bits -- the S8 max mask the native
             * path ANDs the shader value with (lp_state_fs.c). */
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               if (!(active & (1u << l)) || (dead & (1u << l)))
                  continue;
               w->stencil_value[l] = w->x[l][rd] & 0xFFu;
               w->stencil_written |= 1u << l;
            }
         } else if (f3 == SMASKWRITE_FUNCT3) {
            /* smaskwrite (xlate B-OUT tail): one word of the
             * shader-written sample mask; rs1 names the register
             * holding the word index, the rd field the register
             * holding the word (rtwrite's field usage). Recorded
             * per lane in program order, last store wins per
             * word; the FS shim ANDs the recorded words into the
             * commit coverage. An out-of-range word index faults,
             * as an out-of-range rtwrite target does. */
            for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               if (!(active & (1u << l)) || (dead & (1u << l)))
                  continue;
               const uint32_t word = w->x[l][rs1];
               if (word >= LP_LGPU_MAX_SMASK_WORDS)
                  FAULT();
               w->smask_value[l][word] = w->x[l][rd];
               w->smask_written[l] |= 1u << word;
            }
         } else if (f3 == FBFETCH_FUNCT3) {
            /* fbfetch (gates item 5): the shim's fetch service
             * reads each lane's own texel of the named input
             * attachment and installs the four texel words at the
             * rd-field group base. Like dquery, the results are
             * plain x registers (not an SPR bank): the translator
             * reads them back immediately, and no bank sync
             * applies. No installed service (a stage without a
             * framebuffer) faults, as with trace_op. */
            const unsigned fb = rd; /* x-register base in the rd field */
            if (fb + 3 > 31 || !w->fb_fetch)
               FAULT();
            struct lp_lgpu_fb_fetch_op op;
            op.group_base = fb;
            op.rs1 = rs1;
            op.rs2 = rs2;
            op.active = active;
            op.dead = dead;
            op.exited = exited;
            if (!w->fb_fetch(w->fb_fetch_opaque, w, &op))
               FAULT();
         } else {
            FAULT();
         }
         break;
      }
      default:
         FAULT();
      }

      /* x0 is hardwired to zero. Active lanes only, and only
       * when the form names rd = x0 (RFI cut): every write path
       * in this loop writes participating lanes through the rd
       * field (the spr window is x8..x31), and the warp state
       * starts zeroed, so no other lane's x0 can be nonzero.
       * The warp-wide form wrote 32 words on every step. */
      if (rd == 0)
         for (uint32_t lane_m = active; lane_m; lane_m &= lane_m - 1)
            w->x[__builtin_ctz(lane_m)][0] = 0;
      pc = next_pc;
   }
#undef FAULT
#undef RET_DONE
#undef SAVE_EXEC
}

int
lp_lgpu_warp_run_slice(struct lp_lgpu_warp_state *w,
                       const uint32_t *prog, unsigned prog_words)
{
   LGPU_MXCSR_SAVE(saved_mxcsr);
   LGPU_MXCSR_STRICT();
   const int rc = lp_lgpu_warp_run_slice_impl(w, prog, prog_words);
   LGPU_MXCSR_RESTORE(saved_mxcsr);
   return rc;
}

int
lp_lgpu_warp_run(struct lp_lgpu_warp_state *w,
                 const uint32_t *prog, unsigned prog_words)
{
   /* Single-warp execution (VS/FS): a bar.wg has no other warp to
    * wait for, so barrier slices complete immediately. */
   int rc;
   do {
      rc = lp_lgpu_warp_run_slice(w, prog, prog_words);
   } while (rc == LP_LGPU_RUN_BARRIER || rc == LP_LGPU_RUN_YIELD);
   return rc;
}

