/*
 * lp_lgpu_interp.c — LGPU Xlgpu warp interpreter (Mesa LGPU sim, S1).
 * See lp_lgpu_interp.h for the execution model. Encodings of the Xlgpu
 * custom instructions match isa/lgpu_isa.py in the LGPU repo exactly.
 */

#include "lp_lgpu_interp.h"

#include <string.h>

/* Xlgpu encodings (lgpu_isa.py): custom-0 = 0x0B, custom-1 = 0x2B. */
#define OP_CUSTOM0 0x0Bu
#define OP_CUSTOM1 0x2Bu
#define SETRECON_FUNCT7 0x00u
#define MASKCTL_FUNCT7 0x03u
#define KILL_FUNCT3 0u
#define ENDPGM_FUNCT3 1u
#define GFXIO_FUNCT7 0x02u
#define RTWRITE_FUNCT3 0u
#define ZWRITE_FUNCT3 1u

#define RECON_NONE 0xFFFFFFFFu
#define MAX_WARP_STEPS 1000000u
#define MASK_STACK_MAX 32

struct mask_frame {
   uint32_t restore_mask;   /**< active mask before the divergent branch */
   uint32_t deferred_mask;  /**< lanes of the not-yet-executed side */
   uint32_t deferred_pc;    /**< first PC of the deferred side */
   uint32_t recon_pc;       /**< reconvergence PC (RECON_NONE = warp end) */
   bool deferred_done;
};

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

/* Arrival processing when the running side reaches a frame's
 * reconvergence point (or the warp runs out of work with a frame
 * pending): switch to the deferred side, or pop and restore. */
static void
arrive(struct mask_frame *stack, int *sp, uint32_t *active, uint32_t exited,
       uint32_t *pc, bool *done)
{
   while (*sp > 0) {
      struct mask_frame *fr = &stack[*sp - 1];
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
         *active = 0;
         *done = true;
         return;
      }
      if (*active)
         return;
      /* Restored mask is empty (all lanes exited): keep unwinding. */
   }
   *done = true;
}

int
lp_lgpu_warp_run(struct lp_lgpu_warp_state *w,
                 const uint32_t *prog, unsigned prog_words)
{
   const uint32_t prog_bytes = prog_words * 4;
   uint32_t active = w->initial_mask;
   uint32_t exited = 0;
   uint32_t dead = 0;
   uint32_t pc = 0;
   uint32_t pending_recon = RECON_NONE;
   struct mask_frame stack[MASK_STACK_MAX];
   int sp = 0;
   unsigned steps = 0;

   memset(w->rt_written, 0, sizeof(w->rt_written));
   w->depth_written = 0;
   w->fault_pc = 0;
   w->fault_word = 0;

#define FAULT() do { w->fault_pc = pc; w->fault_word = insn; return -1; } while (0)

   while (true) {
      /* Reconvergence arrival: the running side reached the top
       * frame's reconvergence PC (either phase — arrive() switches to
       * the deferred side on the first arrival and pops on the second). */
      if (sp > 0 && stack[sp - 1].recon_pc == pc) {
         bool done = false;
         arrive(stack, &sp, &active, exited, &pc, &done);
         if (done)
            return 0;
         continue;
      }
      if (active == 0 || pc >= prog_bytes) {
         /* Warp (or current side) finished: exit remaining lanes and
          * unwind any pending frame, else the warp is done. */
         exited |= active;
         active = 0;
         if (sp == 0)
            return 0;
         bool done = false;
         arrive(stack, &sp, &active, exited, &pc, &done);
         if (done)
            return 0;
         continue;
      }
      if (++steps > MAX_WARP_STEPS) {
         w->fault_pc = pc;
         w->fault_word = prog[pc / 4];
         return -1;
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
         if (taken && fall) {
            /* Divergent branch: run the taken side first, defer the
             * fall-through side on the mask stack. */
            if (sp >= MASK_STACK_MAX)
               FAULT();
            stack[sp].restore_mask = active;
            stack[sp].deferred_mask = fall;
            stack[sp].deferred_pc = pc + 4;
            stack[sp].recon_pc = pending_recon;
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
         for (unsigned l = 0; l < 32; l++)
            if ((active & (1u << l)) && !(dead & (1u << l)))
               store_mem(w, w->x[l][rs1] + imm, w->x[l][rs2], size);
         break;
      }
      case 0x07: { /* FP loads: FLW / FLD */
         const int64_t imm = sext(insn >> 20, 12);
         if (f3 == 2) {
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
            for (unsigned l = 0; l < 32; l++)
               if ((active & (1u << l)) && !(dead & (1u << l)))
                  store_mem(w, w->x[l][rs1] + imm, (uint32_t)w->f[l][rs2], 4);
         } else if (f3 == 3) {
            for (unsigned l = 0; l < 32; l++)
               if ((active & (1u << l)) && !(dead & (1u << l)))
                  store_mem(w, w->x[l][rs1] + imm, w->f[l][rs2], 8);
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
      case 0x53: { /* FP misc: FMV.W.X / FMV.X.W */
         if (f7 == 0x70 && f3 == 0) { /* fmv.w.x */
            for (unsigned l = 0; l < 32; l++)
               if (active & (1u << l))
                  w->f[l][rd] = 0xFFFFFFFF00000000ull | (uint32_t)w->x[l][rs1];
         } else if (f7 == 0x78 && f3 == 0) { /* fmv.x.w */
            for (unsigned l = 0; l < 32; l++)
               if (active & (1u << l))
                  w->x[l][rd] = (uint64_t)(int64_t)(int32_t)(uint32_t)w->f[l][rs1];
         } else {
            FAULT();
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
         if (f7 == SETRECON_FUNCT7 && f3 == 0) {
            /* setrecon: imm13 signed byte offset in bits [24:12]. */
            const int64_t off = sext((insn >> 12) & 0x1FFF, 13);
            pending_recon = (uint32_t)(pc + off);
         } else if (f7 == MASKCTL_FUNCT7 && f3 == KILL_FUNCT3) {
            dead |= active; /* deferred kill: side effects stop, data flows */
         } else if (f7 == MASKCTL_FUNCT7 && f3 == ENDPGM_FUNCT3) {
            exited |= active;
            active = 0;
            if (sp == 0)
               return 0;
            bool done = false;
            arrive(stack, &sp, &active, exited, &next_pc, &done);
            if (done)
               return 0;
            pc = next_pc;
            continue;
         } else {
            FAULT();
         }
         break;
      }
      case OP_CUSTOM1: {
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
}
