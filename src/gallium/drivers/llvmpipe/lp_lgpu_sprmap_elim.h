/* lp_lgpu_sprmap_elim.h -- Landing 3 switch-elimination pass.
 *
 * Runs over a finished program's words (the target is built
 * without compressed instructions, so every word is exactly
 * one 4-byte instruction) and replaces provably redundant
 * spr.map switches with nop. Requires lgpu_enc.h to have been
 * included first (LGPU_OP_CUSTOM1, LGPU_SPRS_FUNCT5,
 * LGPU_SPRS_AUX_WAIT / DIVERGENT, LGPU_SPR_MAP_BASE_MAX).
 *
 * The dataflow state is the mapping base: 0..29, or unknown.
 * Entry state is base 0 (the reset mapping). A switch is
 * eliminated ONLY when it is wait=0, carries no divergent
 * marker, and its target equals the provably current state --
 * so the mapping CSR (lgpu.sprmap) reads identically with the
 * pass on or off at every point (observable-state
 * preservation). A wait=1 switch is a synchronization point
 * even when the mapping does not change and is NEVER
 * eliminated (grill item 2). A marked (divergent-context)
 * switch poisons the state to unknown: conservatively, the
 * state is unknown from the marked switch onward until an
 * unmarked switch re-establishes it (the brief's "poisons at
 * the next join", read conservatively -- sound, and loses
 * only eliminations downstream of divergent switches). Calls
 * (jal with rd != x0, jalr) make every successor's state
 * unknown: a callee may switch and return with any mapping.
 * Switches with an out-of-range base trap at run time; they
 * are never eliminated and poison the state.
 *
 * Elimination replaces the word with nop (addi x0, x0, 0);
 * code is never relocated, so every branch offset and the
 * setrecon fixup stay valid.
 *
 * Returns the number of switches eliminated.
 */
#ifndef LP_LGPU_SPRMAP_ELIM_H
#define LP_LGPU_SPRMAP_ELIM_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#define LGPU_SPRMAP_NOP 0x00000013u /* addi x0, x0, 0 */
#define LGPU_SPRMAP_UNKNOWN (-1)

static inline bool
lgpu_is_sprmap(uint32_t w)
{
   return (w & 0x7F) == LGPU_OP_CUSTOM1 &&
          ((w >> 25) & 0x1F) == LGPU_SPRS_FUNCT5;
}

static inline int
lgpu_sprmap_transfer(uint32_t w, int state, bool eliminate,
                     uint32_t *out_word)
{
   const unsigned aux = (w >> 25) >> 5;
   const unsigned base = (w >> 15) & 0x1F;
   const bool wait = (aux & LGPU_SPRS_AUX_WAIT) != 0;
   const bool divergent = (aux & LGPU_SPRS_AUX_DIVERGENT) != 0;
   *out_word = w;
   if (base > LGPU_SPR_MAP_BASE_MAX)
      return LGPU_SPRMAP_UNKNOWN; /* traps; never eliminated */
   if (eliminate && !wait && !divergent && state == (int)base) {
      *out_word = LGPU_SPRMAP_NOP;
      return state;
   }
   if (divergent)
      return LGPU_SPRMAP_UNKNOWN;
   return (int)base;
}

static inline int32_t
lgpu_b_imm(uint32_t w)
{
   int32_t imm = (int32_t)(((w >> 31) & 1) << 12 |
                           ((w >> 7) & 1) << 11 |
                           ((w >> 25) & 0x3F) << 5 |
                           ((w >> 8) & 0xF) << 1);
   return (imm << 19) >> 19;
}

static inline int32_t
lgpu_j_imm(uint32_t w)
{
   int32_t imm = (int32_t)(((w >> 31) & 1) << 20 |
                           ((w >> 12) & 0xFF) << 12 |
                           ((w >> 20) & 1) << 11 |
                           ((w >> 21) & 0x3FF) << 1);
   return (imm << 11) >> 11;
}

static inline unsigned
lgpu_sprmap_eliminate(uint32_t *words, unsigned n_words)
{
   if (!words || n_words == 0)
      return 0;

   bool *leader = calloc(n_words, sizeof(bool));
   int *block_of = malloc(n_words * sizeof(int));
   int *in_state = malloc(n_words * sizeof(int));
   bool *seen = calloc(n_words, sizeof(bool));
   unsigned *queue = malloc(n_words * sizeof(unsigned));
   bool *inqueue = calloc(n_words, sizeof(bool));
   if (!leader || !block_of || !in_state || !seen || !queue || !inqueue) {
      free(leader); free(block_of); free(in_state);
      free(seen); free(queue); free(inqueue);
      return 0;
   }
   for (unsigned i = 0; i < n_words; i++)
      block_of[i] = -1;

   /* Leaders: word 0, branch/jump targets, and the word after
    * any control transfer. */
   leader[0] = true;
   for (unsigned i = 0; i < n_words; i++) {
      const uint32_t w = words[i];
      const unsigned op = w & 0x7F;
      if (op == 0x63) { /* B-type */
         const int64_t t = (int64_t)i + lgpu_b_imm(w) / 4;
         if (t >= 0 && t < (int64_t)n_words)
            leader[t] = true;
         if (i + 1 < n_words)
            leader[i + 1] = true;
      } else if (op == 0x6F) { /* JAL */
         const int64_t t = (int64_t)i + lgpu_j_imm(w) / 4;
         if (t >= 0 && t < (int64_t)n_words)
            leader[t] = true;
         if (i + 1 < n_words)
            leader[i + 1] = true;
      } else if (op == 0x67) { /* JALR */
         if (i + 1 < n_words)
            leader[i + 1] = true;
      }
   }
   unsigned n_blocks = 0;
   for (unsigned i = 0; i < n_words; i++)
      if (leader[i])
         block_of[i] = (int)n_blocks++;

   /* Block bounds by start index, in order. */
   unsigned *bstart = malloc((n_blocks + 1) * sizeof(unsigned));
   if (!bstart) {
      free(leader); free(block_of); free(in_state);
      free(seen); free(queue); free(inqueue);
      return 0;
   }
   {
      unsigned b = 0;
      for (unsigned i = 0; i < n_words; i++)
         if (leader[i])
            bstart[b++] = i;
      bstart[n_blocks] = n_words;
   }

   /* Transfer over one block (no elimination); also reports
    * whether the block's end is a call-like transfer. */
   /* (Inlined in the worklist loop below.) */

   seen[0] = true;
   in_state[0] = 0; /* reset mapping */
   unsigned qh = 0, qt = 0;
   queue[qt] = 0;
   qt = (qt + 1) % n_words;
   inqueue[0] = true;
   while (qh != qt) {
      const unsigned b = queue[qh];
      qh = (qh + 1) % n_words;
      inqueue[b] = false;
      const unsigned lo = bstart[b], hi = bstart[b + 1];
      int s = in_state[b];
      for (unsigned i = lo; i < hi; i++)
         if (lgpu_is_sprmap(words[i])) {
            uint32_t dummy;
            s = lgpu_sprmap_transfer(words[i], s, false, &dummy);
         }
      const uint32_t last = words[hi - 1];
      const unsigned lop = last & 0x7F;
      int out = s;
      unsigned succ[2];
      int nsucc = 0;
      if (lop == 0x63) { /* B-type: fall-through + target */
         succ[nsucc++] = hi;
         const int64_t t = (int64_t)(hi - 1) + lgpu_b_imm(last) / 4;
         if (t >= 0 && t < (int64_t)n_words)
            succ[nsucc++] = (unsigned)t;
      } else if (lop == 0x6F) { /* JAL */
         const int64_t t = (int64_t)(hi - 1) + lgpu_j_imm(last) / 4;
         const unsigned rd = (last >> 7) & 0x1F;
         if (rd != 0) {
            out = LGPU_SPRMAP_UNKNOWN; /* call: callee may switch */
            succ[nsucc++] = hi;
         }
         if (t >= 0 && t < (int64_t)n_words)
            succ[nsucc++] = (unsigned)t;
      } else if (lop == 0x67) { /* JALR: return / indirect */
         out = LGPU_SPRMAP_UNKNOWN;
         succ[nsucc++] = hi;
      } else {
         succ[nsucc++] = hi;
      }
      for (int k = 0; k < nsucc; k++) {
         const unsigned si = succ[k];
         if (si >= n_words)
            continue;
         const int sb = block_of[si];
         if (sb < 0)
            continue;
         bool changed = false;
         if (!seen[sb]) {
            seen[sb] = true;
            in_state[sb] = out;
            changed = true;
         } else if (in_state[sb] != out &&
                    in_state[sb] != LGPU_SPRMAP_UNKNOWN) {
            in_state[sb] = LGPU_SPRMAP_UNKNOWN;
            changed = true;
         }
         if (changed && !inqueue[sb]) {
            queue[qt] = sb;
            qt = (qt + 1) % n_words;
            inqueue[sb] = true;
         }
      }
   }

   /* Elimination pass: one walk per reached block with its
    * proven in-state. Unreached blocks keep their switches. */
   unsigned eliminated = 0;
   for (unsigned b = 0; b < n_blocks; b++) {
      if (!seen[b])
         continue;
      const unsigned lo = bstart[b], hi = bstart[b + 1];
      int s = in_state[b];
      for (unsigned i = lo; i < hi; i++) {
         if (!lgpu_is_sprmap(words[i]))
            continue;
         uint32_t nw;
         const int ns = lgpu_sprmap_transfer(words[i], s, true, &nw);
         if (nw != words[i]) {
            words[i] = nw;
            eliminated++;
         }
         s = ns;
      }
   }

   free(leader); free(block_of); free(in_state);
   free(seen); free(queue); free(inqueue); free(bstart);
   return eliminated;
}

#endif /* LP_LGPU_SPRMAP_ELIM_H */
