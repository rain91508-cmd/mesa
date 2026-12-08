/*
 * lp_lgpu_interp.c — LGPU Xlgpu warp interpreter (Mesa LGPU sim,
 * S1 + S2). See lp_lgpu_interp.h for the execution model. Encodings
 * of the Xlgpu custom instructions match isa/lgpu_isa.py in the LGPU
 * repo exactly (via the generated lgpu_enc.h). S2 adds the full F/D
 * arithmetic set (OP-FP + the fmadd family) and the interp
 * instruction, covering what the NIR translator's RISC-V output uses.
 */

#include "lp_lgpu_interp.h"

#if defined(__x86_64__) && defined(__SSE__)
#include <xmmintrin.h>
/* The interpreter's C float arithmetic must observe strict IEEE
 * semantics (the simulated RISC-V FP has no flush-to-zero), but the
 * host thread's MXCSR may carry FTZ/DAZ set by the driver's own JIT
 * setup. Every slice therefore runs with FTZ+DAZ cleared and the
 * caller's state restored on exit. Without this, denormal operands
 * and results silently flush inside interpreter helpers (observed:
 * SFU log2/sin returning the x==0 result for all denormal inputs). */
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
#define INTERP_FUNCT7 LGPU_INTERP_FUNCT7
#define SYNC_FUNCT7     LGPU_SYNC_FUNCT7
#define SYNCWARP_FUNCT3 LGPU_SYNCWARP_FUNCT3
#define BARWG_FUNCT3    LGPU_BARWG_FUNCT3
#define FENCE_ACQ_FUNCT7    LGPU_FENCE_ACQ_FUNCT7
#define FENCE_REL_FUNCT7    LGPU_FENCE_REL_FUNCT7
#define FENCE_ACQREL_FUNCT7 LGPU_FENCE_ACQREL_FUNCT7

#define RECON_NONE 0xFFFFFFFFu
/* Hang guard, not a contract: the S5 fractal FS runs up to ~200k
 * warp steps per stamp in the worst (long-march) case, times the
 * serialization of divergent sides, so the S1-era 1M bound faults
 * legitimate stamps. 32M steps is still a hard stop for a truly
 * stuck warp. */
#define MAX_WARP_STEPS 32000000u
/* The mask/PC-stack frame type lives in the header: warp_state
 * embeds the saved stack for bar.wg suspension (S4). Depth equals
 * the warp width (D-ISA-9): every nesting level's restore mask is
 * a proper subset of its parent's, so depth 32 is unreachable
 * overflow. */
#define MASK_STACK_MAX LP_LGPU_MASK_STACK_MAX

static int64_t
sext(uint64_t v, unsigned bits)
{
   const uint64_t sign = 1ull << (bits - 1);
   return (int64_t)((v ^ sign) - sign);
}

static uint8_t *
translate(struct lp_lgpu_warp_state *w, uint64_t addr)
{
   if (addr >= LP_LGPU_SLM_APERTURE_BASE &&
       addr < LP_LGPU_SLM_APERTURE_BASE + w->slm_size && w->slm)
      return w->slm + (addr - LP_LGPU_SLM_APERTURE_BASE);
   return (uint8_t *)(uintptr_t)addr;
}

static uint64_t
load_mem(struct lp_lgpu_warp_state *w, uint64_t addr, unsigned size,
         bool sign_extend)
{
   uint64_t v = 0;
   memcpy(&v, translate(w, addr), size);
   if (sign_extend) {
      if (size == 1)
         v = (uint64_t)(int64_t)(int8_t)v;
      else if (size == 2)
         v = (uint64_t)(int64_t)(int16_t)v;
      else if (size == 4)
         v = (uint64_t)(int64_t)(int32_t)v;
   }
   return v;
}

static void
store_mem(struct lp_lgpu_warp_state *w, uint64_t addr, uint64_t v,
          unsigned size)
{
   memcpy(translate(w, addr), &v, size);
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
static bool
in_own_stack(struct lp_lgpu_warp_state *w, unsigned lane,
             uint64_t addr, unsigned size)
{
   if (!w->stack_base || !w->stack_stride)
      return false;
   const uint64_t base = (uint64_t)(uintptr_t)w->stack_base +
                         (uint64_t)lane * w->stack_stride;
   const uint64_t off = addr - base;
   return off < w->stack_stride && size <= w->stack_stride - off;
}

/* FP register helpers. f[] holds FLEN=64 values; 32-bit floats are
 * NaN-boxed (upper bits all ones) per the RISC-V spec. */
static float
f32_of(uint64_t v)
{
   const uint32_t bits = (uint32_t)v;
   float f;
   memcpy(&f, &bits, 4);
   return f;
}

static uint64_t
box_f32(float f)
{
   uint32_t bits;
   memcpy(&bits, &f, 4);
   return 0xFFFFFFFF00000000ull | bits;
}

/* Exact IEEE half -> float conversion: every half value is exactly
 * representable as a float. NaN payloads are shifted up; canon_s at
 * the use site canonicalizes them like every other FP op here. */
static float
f32_of_f16(uint64_t v)
{
   const uint32_t h = (uint32_t)v & 0xFFFFu;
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
/* SFU (S5): the D-ISA-12 contract algorithms, mirroring             */
/* docs/SFU_Algorithms.md / tools/sfu_ref.py op-for-op (every step   */
/* one f32 operation, RNE; fmaf single-rounded). One self-contained  */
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

/* Arrival processing when the running side reaches a frame's
 * reconvergence point (or the warp runs out of work with a frame
 * pending): switch to the deferred side, or pop and restore. */

static void
arrive(struct lp_lgpu_mask_frame *stack, int *sp, uint32_t *active, uint32_t exited,
       uint32_t *pc, bool *done)
{
   while (*sp > 0) {
      struct lp_lgpu_mask_frame *fr = &stack[*sp - 1];
      if (!fr->deferred_done) {
         fr->deferred_done = true;
         *active = fr->deferred_mask & ~exited;
         *pc = fr->deferred_pc;
         if (*active)
            return;
         /* Deferred side is empty too: fall through to the pop. */
      }
      /* Second arrival: restore the pre-divergence mask and continue
       * at the reconvergence point. */
      *active = fr->restore_mask & ~exited;
      *pc = fr->recon_pc;
      (*sp)--;
      if (fr->recon_pc == RECON_NONE) {
         /* No recon point (top-level unarmed divergence): both sides
          * ran to the end of their region, so the restored lanes are
          * finished. Fold them into the local exited set and keep
          * unwinding; the warp is done only when the stack empties.
          * (Previously this declared the warp done on the spot,
          * discarding every frame below and its deferred lanes.) */
         exited |= fr->restore_mask;
         *active = 0;
         continue;
      }
      if (*active)
         return;
      /* Restored mask is empty (all lanes exited): keep unwinding. */
   }
   *done = true;
}

static int
lp_lgpu_warp_run_slice_impl(struct lp_lgpu_warp_state *w,
                            const uint32_t *prog, unsigned prog_words)
{
   const uint32_t prog_bytes = prog_words * 4;
   uint32_t active, exited, dead, killed, pc, pending_recon;
   struct lp_lgpu_mask_frame stack[MASK_STACK_MAX];
   int sp;
   unsigned steps;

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
      sp = 0;
      steps = 0;
      memset(w->rt_written, 0, sizeof(w->rt_written));
      w->depth_written = 0;
      w->fault_pc = 0;
      w->fault_word = 0;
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
      sp = w->exec_sp;
      steps = w->exec_steps;
      memcpy(stack, w->exec_stack, sizeof(stack));
   }

#define SAVE_EXEC() do {       w->exec_active = active; w->exec_exited = exited;       w->exec_dead = dead; w->exec_killed = killed; w->exec_pc = pc;       w->exec_pending_recon = pending_recon; w->exec_sp = sp;       w->exec_steps = steps;       memcpy(w->exec_stack, stack, sizeof(stack)); } while (0)
#define RET_DONE() do { SAVE_EXEC(); w->exec_done = true;       return LP_LGPU_RUN_DONE; } while (0)
#define FAULT() do { w->fault_pc = pc; w->fault_word = insn;       SAVE_EXEC(); w->exec_done = true; return -1; } while (0)

   while (true) {
      /* Reconvergence arrival: the running side reached the top
       * frame's reconvergence PC (either phase — arrive() switches to
       * the deferred side on the first arrival and pops on the second). */
      if (sp > 0 && stack[sp - 1].recon_pc == pc) {
         bool done = false;
         arrive(stack, &sp, &active, exited, &pc, &done);
         if (done)
            RET_DONE();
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
         SAVE_EXEC();
         w->exec_done = true;
         return -1;
      }

      const uint32_t insn = prog[pc / 4];
      w->exec_pc = pc;
      w->fault_word = insn;
      const uint32_t opcode = insn & 0x7F;
      const unsigned rd = (insn >> 7) & 0x1F;
      const unsigned f3 = (insn >> 12) & 0x7;
      const unsigned rs1 = (insn >> 15) & 0x1F;
      const unsigned rs2 = (insn >> 20) & 0x1F;
      const unsigned f7 = (insn >> 25) & 0x7F;
      uint32_t next_pc = pc + 4;

      switch (opcode) {
      case 0x37: /* LUI */
         for (unsigned l = 0; l < 32; l++)
            if (active & (1u << l))
               w->x[l][rd] = (uint64_t)(int64_t)(int32_t)(insn & 0xFFFFF000u);
         break;
      case 0x17: /* AUIPC */
         for (unsigned l = 0; l < 32; l++)
            if (active & (1u << l))
               w->x[l][rd] = pc + (uint64_t)(int64_t)(int32_t)(insn & 0xFFFFF000u);
         break;
      case 0x6F: { /* JAL */
         const int64_t off = sext((((insn >> 31) & 1) << 20) |
                                  (((insn >> 12) & 0xFF) << 12) |
                                  (((insn >> 20) & 1) << 11) |
                                  (((insn >> 21) & 0x3FF) << 1), 21);
         for (unsigned l = 0; l < 32; l++)
            if (active & (1u << l))
               w->x[l][rd] = pc + 4;
         next_pc = (uint32_t)(pc + off);
         break;
      }
      case 0x67: { /* JALR */
         if (f3 != 0)
            FAULT();
         const int64_t imm = sext(insn >> 20, 12);
         uint32_t target = 0;
         bool first = true;
         for (unsigned l = 0; l < 32; l++) {
            if (!(active & (1u << l)))
               continue;
            const uint32_t t = (uint32_t)((w->x[l][rs1] + imm) & ~1ull);
            if (first) {
               target = t;
               first = false;
            } else if (t != target) {
               FAULT(); /* divergent indirect jump: not in the S1 subset */
            }
         }
         for (unsigned l = 0; l < 32; l++)
            if (active & (1u << l))
               w->x[l][rd] = pc + 4;
         next_pc = target;
         break;
      }
      case 0x63: { /* conditional branches */
         uint32_t taken = 0;
         for (unsigned l = 0; l < 32; l++) {
            if (!(active & (1u << l)))
               continue;
            const uint64_t a = w->x[l][rs1], b = w->x[l][rs2];
            bool cond;
            switch (f3) {
            case 0: cond = a == b; break;
            case 1: cond = a != b; break;
            case 4: cond = (int64_t)a < (int64_t)b; break;
            case 5: cond = (int64_t)a >= (int64_t)b; break;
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
            if (recon == RECON_NONE) {
               /* No setrecon names this branch's merge: the RISC-V
                * backend created or duplicated the branch after the
                * translator's structural pass (select expansions,
                * tail-duplicated loop latches, compare chains).
                * Reconverge at the nearest enclosing frame's point
                * instead: both sides lie inside that region, so both
                * reach it, and the arrival cascade at that pc
                * restores this frame before the enclosing one. */
               for (int i = sp - 1; i >= 0; i--)
                  if (stack[i].recon_pc != RECON_NONE) {
                     recon = stack[i].recon_pc;
                     break;
                  }
            }
            stack[sp].restore_mask = active;
            stack[sp].deferred_mask = fall;
            stack[sp].deferred_pc = pc + 4;
            stack[sp].recon_pc = recon;
            stack[sp].deferred_done = false;
            sp++;
            pending_recon = RECON_NONE;
            active = taken;
            next_pc = (uint32_t)(pc + off);
         } else if (taken) {
            next_pc = (uint32_t)(pc + off);
         }
         break;
      }
      case 0x03: { /* loads */
         const int64_t imm = sext(insn >> 20, 12);
         unsigned size;
         bool sign;
         switch (f3) {
         case 0: size = 1; sign = true; break;
         case 1: size = 2; sign = true; break;
         case 2: size = 4; sign = true; break;
         case 3: size = 8; sign = false; break;
         case 4: size = 1; sign = false; break;
         case 5: size = 2; sign = false; break;
         case 6: size = 4; sign = false; break;
         default: FAULT();
         }
         for (unsigned l = 0; l < 32; l++)
            if (active & (1u << l))
               w->x[l][rd] = load_mem(w, w->x[l][rs1] + imm, size, sign);
         break;
      }
      case 0x23: { /* stores */
         const int64_t imm = sext(((insn >> 25) << 5) | ((insn >> 7) & 0x1F), 12);
         unsigned size;
         switch (f3) {
         case 0: size = 1; break;
         case 1: size = 2; break;
         case 2: size = 4; break;
         case 3: size = 8; break;
         default: FAULT();
         }
         for (unsigned l = 0; l < 32; l++) {
            if (!(active & (1u << l)))
               continue;
            const uint64_t addr = w->x[l][rs1] + imm;
            if (!(killed & (1u << l)) || in_own_stack(w, l, addr, size))
               store_mem(w, addr, w->x[l][rs2], size);
         }
         break;
      }
      case 0x07: { /* FP loads: FLH / FLW / FLD */
         const int64_t imm = sext(insn >> 20, 12);
         if (f3 == 1) {
            for (unsigned l = 0; l < 32; l++)
               if (active & (1u << l))
                  w->f[l][rd] = 0xFFFFFFFFFFFF0000ull |
                                load_mem(w, w->x[l][rs1] + imm, 2, false);
         } else if (f3 == 2) {
            for (unsigned l = 0; l < 32; l++)
               if (active & (1u << l))
                  w->f[l][rd] = 0xFFFFFFFF00000000ull |
                                load_mem(w, w->x[l][rs1] + imm, 4, false);
         } else if (f3 == 3) {
            for (unsigned l = 0; l < 32; l++)
               if (active & (1u << l))
                  w->f[l][rd] = load_mem(w, w->x[l][rs1] + imm, 8, false);
         } else {
            FAULT();
         }
         break;
      }
      case 0x27: { /* FP stores: FSW / FSD */
         const int64_t imm = sext(((insn >> 25) << 5) | ((insn >> 7) & 0x1F), 12);
         if (f3 == 2) {
            for (unsigned l = 0; l < 32; l++) {
               if (!(active & (1u << l)))
                  continue;
               const uint64_t addr = w->x[l][rs1] + imm;
               if (!(killed & (1u << l)) || in_own_stack(w, l, addr, 4))
                  store_mem(w, addr, (uint32_t)w->f[l][rs2], 4);
            }
         } else if (f3 == 3) {
            for (unsigned l = 0; l < 32; l++) {
               if (!(active & (1u << l)))
                  continue;
               const uint64_t addr = w->x[l][rs1] + imm;
               if (!(killed & (1u << l)) || in_own_stack(w, l, addr, 8))
                  store_mem(w, addr, w->f[l][rs2], 8);
            }
         } else {
            FAULT();
         }
         break;
      }
      case 0x13:   /* OP-IMM */
      case 0x1B: { /* OP-IMM-32 */
         const bool w32 = opcode == 0x1B;
         const int64_t imm = sext(insn >> 20, 12);
         for (unsigned l = 0; l < 32; l++) {
            if (!(active & (1u << l)))
               continue;
            const uint64_t a = w->x[l][rs1];
            uint64_t r;
            switch (f3) {
            case 0: r = w32 ? (uint64_t)(int64_t)(int32_t)(a + imm) : a + imm; break;
            case 2: r = (int64_t)a < imm; break;
            case 3: r = a < (uint64_t)imm; break;
            case 4: r = a ^ imm; break;
            case 6: r = a | imm; break;
            case 7: r = a & imm; break;
            case 1: {
               const unsigned sh = w32 ? (insn >> 20) & 0x1F : (insn >> 20) & 0x3F;
               r = w32 ? (uint64_t)(int64_t)(int32_t)((uint32_t)a << sh) : a << sh;
               break;
            }
            case 5: {
               const unsigned sh = w32 ? (insn >> 20) & 0x1F : (insn >> 20) & 0x3F;
               if ((insn >> 30) & 1)
                  r = w32 ? (uint64_t)(int64_t)((int32_t)a >> sh)
                          : (uint64_t)((int64_t)a >> sh);
               else
                  r = w32 ? (uint64_t)(int64_t)(int32_t)((uint32_t)a >> sh) : a >> sh;
               break;
            }
            default: FAULT();
            }
            w->x[l][rd] = r;
         }
         break;
      }
      case 0x33:   /* OP */
      case 0x3B: { /* OP-32 */
         const bool w32 = opcode == 0x3B;
         for (unsigned l = 0; l < 32; l++) {
            if (!(active & (1u << l)))
               continue;
            const uint64_t a = w->x[l][rs1], b = w->x[l][rs2];
            uint64_t r;
            if (f7 == 0x01) { /* M extension */
               const int64_t sa = w32 ? (int32_t)a : (int64_t)a;
               const int64_t sb = w32 ? (int32_t)b : (int64_t)b;
               const uint64_t ua = w32 ? (uint32_t)a : a;
               const uint64_t ub = w32 ? (uint32_t)b : b;
               switch (f3) {
               case 0: r = w32 ? (uint64_t)(int64_t)(int32_t)(ua * ub) : a * b; break;
               case 1: r = (uint64_t)(((__int128)sa * sb) >> 64); break;
               case 2: r = (uint64_t)(((__int128)sa * (unsigned __int128)ub) >> 64); break;
               case 3: r = (uint64_t)(((unsigned __int128)ua * ub) >> 64); break;
               case 4:
                  if (ub == 0)
                     r = ~0ull;
                  else if (!w32 && sa == INT64_MIN && sb == -1)
                     r = (uint64_t)sa; /* RISC-V: overflow quotient = dividend */
                  else
                     r = (uint64_t)(sa / sb);
                  if (w32) r = (uint64_t)(int64_t)(int32_t)r;
                  break;
               case 5: r = ub == 0 ? ~0ull : ua / ub; if (w32) r = (uint64_t)(int64_t)(int32_t)r; break;
               case 6:
                  if (ub == 0)
                     r = ua;
                  else if (!w32 && sa == INT64_MIN && sb == -1)
                     r = 0;
                  else
                     r = (uint64_t)(sa % sb);
                  if (w32) r = (uint64_t)(int64_t)(int32_t)r;
                  break;
               case 7: r = ub == 0 ? ua : ua % ub; if (w32) r = (uint64_t)(int64_t)(int32_t)r; break;
               default: FAULT();
               }
               if (w32 && f3 >= 1 && f3 <= 3)
                  FAULT(); /* no mulh forms in OP-32 */
            } else if (f7 == 0x00 || f7 == 0x20) {
               const bool sub = f7 == 0x20 && f3 == 0;
               const bool sra = f7 == 0x20 && f3 == 5;
               if (f7 == 0x20 && !sub && !sra)
                  FAULT();
               if (w32 && f3 != 0 && f3 != 1 && f3 != 5)
                  FAULT(); /* OP-32 has no slt/sltu/xor/or/and word forms */
               const unsigned sh = w32 ? (b & 0x1F) : (b & 0x3F);
               switch (f3) {
               case 0: r = sub ? a - b : a + b; break;
               case 1: r = a << sh; break;
               case 2: r = (int64_t)a < (int64_t)b; break;
               case 3: r = a < b; break;
               case 4: r = a ^ b; break;
               case 5: r = sra ? (uint64_t)((int64_t)a >> sh) : a >> sh; break;
               case 6: r = a | b; break;
               case 7: r = a & b; break;
               default: FAULT();
               }
               if (w32) {
                  if (f3 == 1)
                     r = (uint32_t)a << sh;
                  else if (f3 == 5)
                     r = sra ? (uint32_t)((int32_t)a >> sh) : (uint32_t)a >> sh;
                  r = (uint64_t)(int64_t)(int32_t)r;
               }
            } else {
               FAULT();
            }
            w->x[l][rd] = r;
         }
         break;
      }
      case 0x2F: { /* AMO (A extension): the interpreter issues
                   * each lane's AMO to the shim's atomic provider
                   * as ONE request; the provider performs the
                   * read-modify-write indivisibly on the memory
                   * side (scope is by address, ISA section 5.5)
                   * and returns the old value. aq/rl bits are not
                   * modeled. Lanes serialize in lane order. Killed
                   * lanes lose the side effect, like stores: they
                   * read the current value and issue no request.
                   * LR/SC are outside the ISA (D-ISA-2) and
                   * fault, as does an AMO with no provider bound. */
         const unsigned amo_op = f7 >> 2;
         unsigned size;
         if (f3 == 2) size = 4;
         else if (f3 == 3) size = 8;
         else FAULT();
         if (amo_op == 0x02 || amo_op == 0x03)  /* lr / sc */
            FAULT();
         switch (amo_op) {
         case 0x00: case 0x01: case 0x04: case 0x08: case 0x0C:
         case 0x10: case 0x14: case 0x18: case 0x1C:
            break;
         default:
            FAULT();
         }
         if (!w->atomic_op)
            FAULT();
         for (unsigned l = 0; l < 32; l++) {
            if (!(active & (1u << l)))
               continue;
            const uint64_t addr = w->x[l][rs1];
            const uint64_t rhs = w->x[l][rs2];
            uint64_t old;
            if (killed & (1u << l))
               old = load_mem(w, addr, size, false);
            else
               old = w->atomic_op(w->atomic_opaque, w, addr, amo_op,
                                  size, rhs);
            if (size == 4)
               w->x[l][rd] = (uint64_t)(int64_t)(int32_t)(uint32_t)old;
            else
               w->x[l][rd] = old;
         }
         break;
      }
      case 0x53: { /* OP-FP: F/D arithmetic, conversions, moves */
         /* NOTE: S1 had the fmv funct7 pair swapped (it decoded 0x70
          * as fmv.w.x); the RISC-V spec — and LLVM's output, checked
          * against llvm-mc — is 0x70 = FMV.X.W, 0x78 = FMV.W.X. S1's
          * shaders never used either form, so the swap was latent;
          * S2's translated code uses both heavily. Fixed here. */
         const unsigned rs2f = (insn >> 20) & 0x1F;
         for (unsigned l = 0; l < 32; l++) {
            if (!(active & (1u << l)))
               continue;
            const uint64_t fa = w->f[l][rs1], fb = w->f[l][rs2];
            switch (f7) {
            case 0x00: w->f[l][rd] = box_f32(canon_s(f32_of(fa) + f32_of(fb))); break;
            case 0x01: w->f[l][rd] = bits_f64(canon_d(f64_of(fa) + f64_of(fb))); break;
            case 0x04: w->f[l][rd] = box_f32(canon_s(f32_of(fa) - f32_of(fb))); break;
            case 0x05: w->f[l][rd] = bits_f64(canon_d(f64_of(fa) - f64_of(fb))); break;
            case 0x08: w->f[l][rd] = box_f32(canon_s(f32_of(fa) * f32_of(fb))); break;
            case 0x09: w->f[l][rd] = bits_f64(canon_d(f64_of(fa) * f64_of(fb))); break;
            case 0x0C: w->f[l][rd] = box_f32(canon_s(f32_of(fa) / f32_of(fb))); break;
            case 0x0D: w->f[l][rd] = bits_f64(canon_d(f64_of(fa) / f64_of(fb))); break;
            case 0x2C:
               if (rs2f != 0) FAULT();
               w->f[l][rd] = box_f32(canon_s(sqrtf(f32_of(fa))));
               break;
            case 0x2D:
               if (rs2f != 0) FAULT();
               w->f[l][rd] = bits_f64(canon_d(sqrt(f64_of(fa))));
               break;
            case 0x10: case 0x11: { /* fsgnj.s / fsgnj.d */
               const bool dbl = f7 == 0x11;
               const uint64_t mask = dbl ? 0x7FFFFFFFFFFFFFFFull
                                         : 0x7FFFFFFFull;
               const uint64_t sign = dbl ? 0x8000000000000000ull
                                         : 0x80000000ull;
               uint64_t r;
               const uint64_t av = dbl ? fa : (uint32_t)fa;
               const uint64_t bv = dbl ? fb : (uint32_t)fb;
               switch (f3) {
               case 0: r = (av & mask) | (bv & sign); break;
               case 1: r = (av & mask) | (~bv & sign); break;
               case 2: r = (av & mask) | ((av ^ bv) & sign); break;
               default: FAULT();
               }
               w->f[l][rd] = dbl ? r : (0xFFFFFFFF00000000ull | r);
               break;
            }
            case 0x14:
               if (f3 == 0) w->f[l][rd] = box_f32(fmin_s(f32_of(fa), f32_of(fb)));
               else if (f3 == 1) w->f[l][rd] = box_f32(fmax_s(f32_of(fa), f32_of(fb)));
               else FAULT();
               break;
            case 0x15:
               if (f3 == 0) w->f[l][rd] = bits_f64(fmin_d(f64_of(fa), f64_of(fb)));
               else if (f3 == 1) w->f[l][rd] = bits_f64(fmax_d(f64_of(fa), f64_of(fb)));
               else FAULT();
               break;
            case 0x20: /* fcvt.s.d / fcvt.s.h */
               if (rs2f == 1)
                  w->f[l][rd] = box_f32(canon_s((float)f64_of(fa)));
               else if (rs2f == 2)
                  w->f[l][rd] = box_f32(canon_s(f32_of_f16(fa)));
               else
                  FAULT();
               break;
            case 0x21: /* fcvt.d.s */
               if (rs2f != 0) FAULT();
               w->f[l][rd] = bits_f64(canon_d((double)f32_of(fa)));
               break;
            case 0x50: case 0x51: { /* feq/flt/fle .s (0x50) / .d (0x51) */
               bool cond;
               if (f7 == 0x50) {
                  const float a = f32_of(fa), b = f32_of(fb);
                  cond = f3 == 2 ? a == b : f3 == 1 ? a < b : a <= b;
               } else {
                  const double a = f64_of(fa), b = f64_of(fb);
                  cond = f3 == 2 ? a == b : f3 == 1 ? a < b : a <= b;
               }
               if (f3 > 2) FAULT();
               w->x[l][rd] = cond ? 1 : 0;
               break;
            }
            case 0x60: case 0x61: { /* fcvt.{w,wu,l,lu}.s / .d */
               if (!fcvt_ok_rm(f3)) FAULT();
               const double v = fcvt_round(f7 == 0x60 ? (double)f32_of(fa)
                                                      : f64_of(fa), f3);
               switch (rs2f) {
               case 0:
                  w->x[l][rd] = (uint64_t)(int64_t)
                     (isnan(v) ? 0 : v >= 2147483648.0 ? INT32_MAX
                                   : v < -2147483648.0 ? INT32_MIN
                                   : (int32_t)v);
                  break;
               case 1:
                  w->x[l][rd] = (uint64_t)(int64_t)(int32_t)
                     (isnan(v) ? 0u : v >= 4294967296.0 ? UINT32_MAX
                                    : v <= -1.0 ? 0u : (uint32_t)v);
                  break;
               case 2:
                  w->x[l][rd] = (uint64_t)
                     (isnan(v) ? 0 : v >= 9223372036854775808.0 ? INT64_MAX
                                   : v < -9223372036854775808.0 ? INT64_MIN
                                   : (int64_t)v);
                  break;
               case 3:
                  w->x[l][rd] =
                     isnan(v) ? 0 : v >= 18446744073709551616.0 ? UINT64_MAX
                                    : v <= -1.0 ? 0 : (uint64_t)v;
                  break;
               default: FAULT();
               }
               break;
            }
            case 0x68: case 0x69: { /* fcvt.s.{w,wu,l,lu} / fcvt.d.* */
               const uint64_t xv = w->x[l][rs1];
               if (f7 == 0x68) {
                  /* Convert directly (a double intermediate would
                   * double-round the 64-bit forms). */
                  float v;
                  switch (rs2f) {
                  case 0: v = (float)(int32_t)xv; break;
                  case 1: v = (float)(uint32_t)xv; break;
                  case 2: v = (float)(int64_t)xv; break;
                  case 3: v = (float)xv; break;
                  default: FAULT();
                  }
                  w->f[l][rd] = box_f32(v);
               } else {
                  double v;
                  switch (rs2f) {
                  case 0: v = (double)(int32_t)xv; break;
                  case 1: v = (double)(uint32_t)xv; break;
                  case 2: v = (double)(int64_t)xv; break;
                  case 3: v = (double)xv; break;
                  default: FAULT();
                  }
                  w->f[l][rd] = bits_f64(v);
               }
               break;
            }
            case 0x70: /* fmv.x.w (f3=0) / fclass.s (f3=1) */
               if (rs2f != 0) FAULT();
               if (f3 == 0) {
                  w->x[l][rd] = (uint64_t)(int64_t)(int32_t)(uint32_t)fa;
               } else if (f3 == 1) {
                  const float a = f32_of(fa);
                  unsigned cls;
                  if (isinf(a)) cls = signbit(a) ? 0x01 : 0x80;
                  else if (isnan(a)) cls = (uint32_t)fa & 0x400000 ? 0x200 : 0x100;
                  else if (a == 0.0f) cls = signbit(a) ? 0x08 : 0x10;
                  else if (fpclassify(a) == FP_SUBNORMAL) cls = signbit(a) ? 0x04 : 0x20;
                  else cls = signbit(a) ? 0x02 : 0x40;
                  w->x[l][rd] = cls;
               } else FAULT();
               break;
            case 0x71: /* fmv.x.d (f3=0) / fclass.d (f3=1) */
               if (rs2f != 0) FAULT();
               if (f3 == 0) {
                  w->x[l][rd] = fa;
               } else if (f3 == 1) {
                  const double a = f64_of(fa);
                  unsigned cls;
                  if (isinf(a)) cls = signbit(a) ? 0x01 : 0x80;
                  else if (isnan(a)) cls = fa & 0x8000000000000ull ? 0x200 : 0x100;
                  else if (a == 0.0) cls = signbit(a) ? 0x08 : 0x10;
                  else if (fpclassify(a) == FP_SUBNORMAL) cls = signbit(a) ? 0x04 : 0x20;
                  else cls = signbit(a) ? 0x02 : 0x40;
                  w->x[l][rd] = cls;
               } else FAULT();
               break;
            case 0x78: /* fmv.w.x */
               if (f3 != 0 || rs2f != 0) FAULT();
               w->f[l][rd] = 0xFFFFFFFF00000000ull | (uint32_t)w->x[l][rs1];
               break;
            case 0x79: /* fmv.d.x */
               if (f3 != 0 || rs2f != 0) FAULT();
               w->f[l][rd] = w->x[l][rs1];
               break;
            default:
               FAULT();
            }
         }
         break;
      }
      case 0x43: case 0x47: case 0x4B: case 0x4F: { /* fmadd family */
         const unsigned rs3 = (insn >> 27) & 0x1F;
         const unsigned fmt = (insn >> 25) & 0x3;
         if (fmt > 1)
            FAULT();
         for (unsigned l = 0; l < 32; l++) {
            if (!(active & (1u << l)))
               continue;
            if (fmt == 0) {
               const float a = f32_of(w->f[l][rs1]);
               const float b = f32_of(w->f[l][rs2]);
               const float c = f32_of(w->f[l][rs3]);
               float r;
               switch (opcode) {
               case 0x43: r = fmaf(a, b, c); break;
               case 0x47: r = fmaf(a, b, -c); break;
               case 0x4B: r = fmaf(-a, b, c); break;
               default:   r = fmaf(-a, b, -c); break;
               }
               w->f[l][rd] = box_f32(canon_s(r));
            } else {
               const double a = f64_of(w->f[l][rs1]);
               const double b = f64_of(w->f[l][rs2]);
               const double c = f64_of(w->f[l][rs3]);
               double r;
               switch (opcode) {
               case 0x43: r = fma(a, b, c); break;
               case 0x47: r = fma(a, b, -c); break;
               case 0x4B: r = fma(-a, b, c); break;
               default:   r = fma(-a, b, -c); break;
               }
               w->f[l][rd] = bits_f64(canon_d(r));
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
         for (unsigned l = 0; l < 32; l++) {
            if (!(active & (1u << l)))
               continue;
            uint64_t v;
            if (!w->csr_read(w->csr_opaque, l, csr, &v))
               FAULT();
            w->x[l][rd] = v;
         }
         break;
      }
      case OP_CUSTOM0: {
         if (f7 == LGPU_SETRECON_FAR_FUNCT7) {
            /* setrecon.far (pinned, spec D-ISA-14; see lgpu_enc.h):
             * 18-bit signed byte offset, imm[12:0] in bits [24:12],
             * imm[17:13] in bits [11:7]. */
            const int64_t off = sext((((insn >> 12) & 0x1FFF)) |
                                     (((insn >> 7) & 0x1F) << 13), 18);
            pending_recon = (uint32_t)(pc + off);
         } else if (f7 == SETRECON_FUNCT7) {
            /* setrecon: imm13 signed byte offset in bits [24:12].
             * The imm's low bits occupy the funct3 position, so
             * decode is by funct7 alone (the Spike extlib agrees;
             * the pin's "funct3 = 0" phrase is erratum E-S4-2). */
            const int64_t off = sext((insn >> 12) & 0x1FFF, 13);
            pending_recon = (uint32_t)(pc + off);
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
            SAVE_EXEC();
            return LP_LGPU_RUN_BARRIER;
         } else if (f7 == LGPU_MASK_FUNCT7) {
            /* Mask group (pinned M5, E-M5-3): participants are the
             * current exec mask; results are participant-uniform. */
            if (f3 == LGPU_MASK_F3_ACTIVEMASK) {
               for (unsigned l = 0; l < 32; l++)
                  if (active & (1u << l))
                     w->x[l][rd] = active;
            } else if (f3 == LGPU_MASK_F3_BALLOT) {
               uint32_t m = 0;
               for (unsigned l = 0; l < 32; l++)
                  if ((active & (1u << l)) && w->x[l][rs1] != 0)
                     m |= 1u << l;
               for (unsigned l = 0; l < 32; l++)
                  if (active & (1u << l))
                     w->x[l][rd] = m;
            } else if (f3 == LGPU_MASK_F3_VOTE_ALL ||
                       f3 == LGPU_MASK_F3_VOTE_ANY ||
                       f3 == LGPU_MASK_F3_VOTE_UNI) {
               bool any_t = false, any_f = false;
               for (unsigned l = 0; l < 32; l++)
                  if (active & (1u << l)) {
                     if (w->x[l][rs1] != 0) any_t = true;
                     else any_f = true;
                  }
               const uint64_t r = (f3 == LGPU_MASK_F3_VOTE_ALL)
                     ? (uint64_t)!any_f
                     : (f3 == LGPU_MASK_F3_VOTE_ANY)
                           ? (uint64_t)any_t
                           : (uint64_t)!(any_t && any_f);
               for (unsigned l = 0; l < 32; l++)
                  if (active & (1u << l))
                     w->x[l][rd] = r;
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
            const bool fclass = (f3 & LGPU_SHFL_F3_F) != 0;
            uint64_t snap[32];
            for (unsigned l = 0; l < 32; l++)
               snap[l] = fclass ? w->f[l][rs1] : w->x[l][rs1];
            for (unsigned l = 0; l < 32; l++) {
               if (!(active & (1u << l)))
                  continue;
               const uint32_t sel = (uint32_t)w->x[l][rs2];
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
               if (fclass)
                  w->f[l][rd] = box_f32(f32_of(snap[src]));
               else
                  w->x[l][rd] = snap[src];
            }
         } else if (f7 >= LGPU_SFU_RCP_FUNCT7 &&
                    f7 <= LGPU_SFU_LOG2_FUNCT7) {
            /* SFU (S5): R-type on f-registers (rd = dest, rs1 = src),
             * funct3 = 0, rs2 = 0. Data flow only, like interp:
             * dead (killed) lanes still evaluate. */
            if (f3 != 0 || rs2 != 0)
               FAULT();
            for (unsigned l = 0; l < 32; l++) {
               if (!(active & (1u << l)))
                  continue;
               const float a = f32_of(w->f[l][rs1]);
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
               w->f[l][rd] = box_f32(r);
            }
         } else if (f7 == FENCE_ACQ_FUNCT7 || f7 == FENCE_REL_FUNCT7 ||
                    f7 == FENCE_ACQREL_FUNCT7) {
            /* fence.*: single-threaded in-order execution makes
             * every prior access visible at every scope; only the
             * scope encoding (funct3) needs validation. */
            if (f3 > LGPU_FENCE_SCOPE_SYS)
               FAULT();
         } else {
            FAULT();
         }
         break;
      }
      case OP_CUSTOM1: {
         if (f7 == INTERP_FUNCT7) {
            /* interp: attr[4:0] in [19:15], attr[7:5] in [14:12],
             * mode in [24:20], destination f-register in rd
             * (isa/lgpu_isa.py enc_interp). Data flow only: killed
             * (dead) lanes still evaluate, per deferred-kill rules. */
            const unsigned attr = ((insn >> 15) & 0x1F) |
                                  (((insn >> 12) & 0x7) << 5);
            const unsigned mode = (insn >> 20) & 0x1F;
            if ((mode & 0x10) || attr >= w->interp_channels ||
                !w->interp_a0)
               FAULT();
            for (unsigned l = 0; l < 32; l++) {
               if (!(active & (1u << l)))
                  continue;
               float v;
               if (mode & LGPU_INTERP_MODE_FLAT) {
                  v = w->interp_a0[attr];
               } else {
                  const float px = (float)w->interp_pix_x[l];
                  const float py = (float)w->interp_pix_y[l];
                  /* Exactly the native sequence (lp_bld_interp.c
                   * interp_attrib_linear + perspective divide):
                   * fmaf in dadx-then-dady order, then a * (1/w)
                   * with w from the same form and an exact divide.
                   * CENTROID / AT_SAMPLE bits: at the gated
                   * single-sample configuration the native path
                   * evaluates at the pixel center too, so they do
                   * not change the evaluation point here. */
                  v = fmaf(w->interp_dadx[attr], px, w->interp_a0[attr]);
                  v = fmaf(w->interp_dady[attr], py, v);
                  if (!(mode & LGPU_INTERP_MODE_NOPERSPECTIVE)) {
                     float wv = fmaf(w->interp_w_dadx, px, w->interp_w_a0);
                     wv = fmaf(w->interp_w_dady, py, wv);
                     v = v * (1.0f / wv);
                  }
               }
               w->f[l][rd] = box_f32(v);
            }
            break;
         }
         if ((f7 & 0x1F) == LGPU_TEX_FUNCT5 ||
             (f7 & 0x1F) == LGPU_IATOM_FUNCT5 ||
             (f7 & 0x1F) == LGPU_STEX_FUNCT5) {
            /* tex group (S3): funct7 = (aux<<5)|0x03; iatom group
             * (2026-12-07, ruling (a')): funct7 = (aux<<5)|0x04;
             * stex group (2026-12-07): funct7 = (aux<<5)|0x05.
             * All go to the tex callback, which switches on
             * op.group. tex.store is dispatched like the rest; the
             * callback performs the texel write / atomic RMW (a
             * callback returning false faults the warp). */
            if (!w->tex_op)
               FAULT();
            struct lp_lgpu_tex_op op;
            op.group = f7 & 0x1F;
            op.funct3 = f3;
            op.aux = f7 >> 5;
            op.group_base = rd;
            op.rs1 = rs1;
            op.rs2 = rs2;
            op.rd = rd;
            op.active = active;
            op.dead = dead;
            op.exited = exited;
            if (!w->tex_op(w->tex_opaque, w, &op))
               FAULT();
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
            const unsigned fb = rd; /* f-register base in the rd field */
            if (fb + 3 > 31)
               FAULT();
            for (unsigned l = 0; l < 32; l++) {
               if (!(active & (1u << l)) || (dead & (1u << l)))
                  continue;
               const uint32_t rt = (uint32_t)w->x[l][rs1];
               if (rt >= LP_LGPU_MAX_OUTPUTS)
                  FAULT();
               for (unsigned c = 0; c < 4; c++) {
                  const uint32_t bits = (uint32_t)w->f[l][fb + c];
                  memcpy(&w->rt_color[rt][l][c], &bits, 4);
               }
               w->rt_written[rt] |= 1u << l;
            }
         } else if (f3 == ZWRITE_FUNCT3) {
            for (unsigned l = 0; l < 32; l++) {
               if (!(active & (1u << l)) || (dead & (1u << l)))
                  continue;
               const uint32_t bits = (uint32_t)w->f[l][rd];
               memcpy(&w->depth_value[l], &bits, 4);
               w->depth_written |= 1u << l;
            }
         } else {
            FAULT();
         }
         break;
      }
      default:
         FAULT();
      }

      /* x0 is hardwired to zero. */
      for (unsigned l = 0; l < 32; l++)
         w->x[l][0] = 0;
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
   } while (rc == LP_LGPU_RUN_BARRIER);
   return rc;
}

