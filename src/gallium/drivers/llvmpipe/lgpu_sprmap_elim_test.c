/* lgpu_sprmap_elim_test.c -- directed host tests for the
 * Landing 3 switch-elimination pass (lp_lgpu_sprmap_elim.h).
 *
 * Build & run (from this directory, needs lgpu_enc.h beside
 * lp_lgpu_sprmap_elim.h):
 *   cc -std=c11 -Wall -Wextra -I. lgpu_sprmap_elim_test.c -o /tmp/elim_test
 *   /tmp/elim_test
 *
 * Cases: redundant-switch elimination in straight-line runs;
 * preservation at disagreeing joins (and elimination at
 * agreeing ones); marked-switch poisoning; wait=1 switches
 * never eliminated (grill item 2); call transfers poison;
 * loop back-edges; CSR observability (a mini executor runs
 * the original and eliminated streams and compares every
 * lgpu.sprmap CSR read).
 */
#include <stdio.h>
#include <string.h>

#include "lgpu_enc.h"
#include "lp_lgpu_sprmap_elim.h"

static uint32_t
mapw(unsigned base, int wait, int divergent)
{
   const unsigned aux = (wait ? LGPU_SPRS_AUX_WAIT : 0) |
                        (divergent ? LGPU_SPRS_AUX_DIVERGENT : 0);
   return ((((aux << 5) | LGPU_SPRS_FUNCT5) & 0x7F) << 25) |
          ((base & 0x1F) << 15) | LGPU_OP_CUSTOM1;
}

static uint32_t
beq(int off) /* beq x0, x0, off */
{
   return (((uint32_t)(off & 0x1000) << 19) |
           ((uint32_t)(off & 0x7E0) << 20) |
           ((uint32_t)(off & 0x1E) << 7) |
           ((uint32_t)(off & 0x800) >> 4) | 0x63) ;
}

static uint32_t
jal(unsigned rd, int off) /* jal rd, off */
{
   const uint32_t u = (uint32_t)off;
   return (((u & 0x100000) << 11) | ((u & 0x7FE) << 20) |
           ((u & 0x800) << 9) | (u & 0xFF000) |
           ((rd & 0x1F) << 7) | 0x6F);
}

static uint32_t
csrr(unsigned rd) /* csrr rd, lgpu.sprmap */
{
   return ((LGPU_CSR_SPRMAP & 0xFFF) << 20) | (2u << 12) |
          ((rd & 0x1F) << 7) | 0x73;
}

static int failures;

#define CHECK(cond) do { \
      if (!(cond)) { \
         printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
         failures++; \
      } \
   } while (0)

/* Mini executor for the observability case: tracks the
 * mapping base; records every CSR read of lgpu.sprmap. */
static unsigned
exec_obs(const uint32_t *w, unsigned n, unsigned *obs, unsigned maxobs)
{
   int base = 0;
   unsigned nobs = 0;
   for (unsigned i = 0; i < n; i++) {
      const uint32_t insn = w[i];
      if (lgpu_is_sprmap(insn)) {
         base = (insn >> 15) & 0x1F;
      } else if ((insn & 0x7F) == 0x73 &&
                 ((insn >> 20) & 0xFFF) == LGPU_CSR_SPRMAP &&
                 nobs < maxobs) {
         obs[nobs++] = (unsigned)base;
      }
   }
   return nobs;
}

int
main(void)
{
   /* 1. Straight-line redundancy. */
   {
      uint32_t w[] = { mapw(3, 0, 0), mapw(3, 0, 0), mapw(5, 0, 0),
                       mapw(5, 0, 0), mapw(0, 0, 0) };
      const unsigned n = lgpu_sprmap_eliminate(w, 5);
      CHECK(n == 2);
      CHECK(w[0] == mapw(3, 0, 0));
      CHECK(w[1] == LGPU_SPRMAP_NOP);
      CHECK(w[2] == mapw(5, 0, 0));
      CHECK(w[3] == LGPU_SPRMAP_NOP);
      CHECK(w[4] == mapw(0, 0, 0)); /* state 5 -> not redundant */
   }

   /* 2. Disagreeing join preserves; agreeing join eliminates. */
   {
      /* 0: beq ->3 ; 1: map 3 ; 2: jal x0 ->4 ; 3: map 5 ; 4: map 3 */
      uint32_t w[] = { beq(12), mapw(3, 0, 0), jal(0, 8),
                       mapw(5, 0, 0), mapw(3, 0, 0) };
      const unsigned n = lgpu_sprmap_eliminate(w, 5);
      CHECK(n == 0);
      CHECK(w[4] == mapw(3, 0, 0));
   }
   {
      uint32_t w[] = { beq(12), mapw(3, 0, 0), jal(0, 8),
                       mapw(3, 0, 0), mapw(3, 0, 0) };
      const unsigned n = lgpu_sprmap_eliminate(w, 5);
      CHECK(n == 1);
      CHECK(w[4] == LGPU_SPRMAP_NOP);
   }

   /* 3. Marked (divergent) switches poison and are kept. */
   {
      uint32_t w[] = { mapw(3, 0, 0), mapw(3, 0, 1), mapw(3, 0, 0) };
      const unsigned n = lgpu_sprmap_eliminate(w, 3);
      CHECK(n == 0);
      CHECK(w[1] == mapw(3, 0, 1));
      CHECK(w[2] == mapw(3, 0, 0));
   }
   {
      /* A marked switch home also poisons the reset state. */
      uint32_t w[] = { mapw(0, 0, 1), mapw(0, 0, 0) };
      const unsigned n = lgpu_sprmap_eliminate(w, 2);
      CHECK(n == 0);
      CHECK(w[1] == mapw(0, 0, 0));
   }

   /* 4. wait=1 is never eliminated (grill item 2), and it
    * still establishes the state for later switches. */
   {
      uint32_t w[] = { mapw(3, 0, 0), mapw(3, 1, 0), mapw(3, 0, 0) };
      const unsigned n = lgpu_sprmap_eliminate(w, 3);
      CHECK(n == 1);
      CHECK(w[1] == mapw(3, 1, 0));
      CHECK(w[2] == LGPU_SPRMAP_NOP);
   }

   /* 5. A call (jal rd != x0) poisons both successors. */
   {
      /* 0: map 3 ; 1: jal ra ->3 ; 2: map 3 ; 3: map 3 */
      uint32_t w[] = { mapw(3, 0, 0), jal(1, 8), mapw(3, 0, 0),
                       mapw(3, 0, 0) };
      const unsigned n = lgpu_sprmap_eliminate(w, 4);
      CHECK(n == 0);
      CHECK(w[2] == mapw(3, 0, 0));
      CHECK(w[3] == mapw(3, 0, 0));
   }

   /* 6. Loop back-edge with a consistent state eliminates. */
   {
      /* 0: map 3 ; 1: map 3 ; 2: bne x0,x0 ->1 (off -4) */
      uint32_t w[] = { mapw(3, 0, 0), mapw(3, 0, 0),
                       (0x1u << 20) | (uint32_t)(-4 & 0x1000) << 19 |
                       (uint32_t)((-4 & 0x7E0) << 20) |
                       (uint32_t)((-4 & 0x1E) << 7) |
                       (uint32_t)((-4 & 0x800) >> 4) | (1u << 12) | 0x63 };
      const unsigned n = lgpu_sprmap_eliminate(w, 3);
      CHECK(n == 1);
      CHECK(w[1] == LGPU_SPRMAP_NOP);
   }

   /* 7. CSR observability: identical reads pass on / off. */
   {
      const uint32_t orig[] = { mapw(3, 0, 0), csrr(10), mapw(3, 0, 0),
                                csrr(11), mapw(3, 1, 0), csrr(12),
                                mapw(0, 0, 0), csrr(13) };
      uint32_t w[8];
      memcpy(w, orig, sizeof(w));
      const unsigned n = lgpu_sprmap_eliminate(w, 8);
      CHECK(n == 1);
      CHECK(w[2] == LGPU_SPRMAP_NOP);
      unsigned o1[8], o2[8];
      const unsigned c1 = exec_obs(orig, 8, o1, 8);
      const unsigned c2 = exec_obs(w, 8, o2, 8);
      CHECK(c1 == 4 && c2 == 4);
      CHECK(o1[0] == 3 && o1[1] == 3 && o1[2] == 3 && o1[3] == 0);
      CHECK(memcmp(o1, o2, c1 * sizeof(unsigned)) == 0);
   }

   /* 8. Out-of-range base: never eliminated, poisons. */
   {
      uint32_t w[] = { mapw(30, 0, 0), mapw(0, 0, 0) };
      const unsigned n = lgpu_sprmap_eliminate(w, 2);
      CHECK(n == 0);
      CHECK(w[0] == mapw(30, 0, 0));
      CHECK(w[1] == mapw(0, 0, 0));
   }

   if (failures) {
      printf("sprmap elim test: %d FAILURE(S)\n", failures);
      return 1;
   }
   printf("sprmap elim test: ALL PASS\n");
   return 0;
}
