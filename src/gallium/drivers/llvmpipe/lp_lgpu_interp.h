/*
 * lp_lgpu_interp.h — LGPU Xlgpu warp interpreter (Mesa LGPU sim, S1).
 *
 * A scalar, per-lane interpreter for the LGPU shader ISA subset:
 * RV64I base integer ops, the F/D single/double load-store + fmv forms
 * the S1 shaders use, Zicsr CSR reads against a shim-provided CSR file,
 * and the Xlgpu custom instructions setrecon / kill / endpgm / rtwrite /
 * zwrite, with encodings exactly as pinned in the LGPU repo's
 * isa/lgpu_isa.py (the single source of truth for the encodings).
 *
 * Execution model (ISA spec sections 3/5): a warp of 32 lanes with a
 * warp-uniform PC, an active mask, a hardware mask stack implementing
 * the spec's two-arrival reconvergence at setrecon points, a deferred
 * kill mask (dead lanes lose side effects but keep data flow), and an
 * exited mask (endpgm). Memory is identity-addressed host memory, with
 * the SLM aperture [0xFFFE_0000_0000, +slmsize) redirected to a
 * shim-provided scratch buffer.
 */

#ifndef LP_LGPU_INTERP_H
#define LP_LGPU_INTERP_H

#include <stdbool.h>
#include <stdint.h>

#define LP_LGPU_WARP_WIDTH 32
#define LP_LGPU_MAX_OUTPUTS 8
#define LP_LGPU_SLM_APERTURE_BASE 0xFFFE00000000ull

/* CSR read provider: the shim serves per-lane / uniform CSR values.
 * Returns false for an unimplemented CSR (the interpreter faults). */
typedef bool (*lp_lgpu_csr_read_fn)(void *opaque, unsigned lane,
                                    uint32_t csr, uint64_t *value);

struct lp_lgpu_warp_state;

/* Tex op descriptor handed to the shim's tex callback (S3). The run
 * loop fills the masks from its locals at dispatch; group_base is the
 * f-register group base (sample-class) or x-register destination
 * (tex.size/tex.levels, funct3 == LGPU_TEX_F3_SIZE). */
struct lp_lgpu_tex_op {
   unsigned funct3;
   unsigned aux;
   unsigned group_base;
   unsigned rs1;
   unsigned rs2;
   unsigned rd;
   uint32_t active;
   uint32_t dead;
   uint32_t exited;
};

typedef bool (*lp_lgpu_tex_fn)(void *opaque, struct lp_lgpu_warp_state *w,
                               const struct lp_lgpu_tex_op *op);

struct lp_lgpu_warp_state {
   /* Register files, lane-major. f[] holds raw bit patterns; 32-bit
    * float values are NaN-boxed in the low half (FLEN=64 semantics). */
   uint64_t x[LP_LGPU_WARP_WIDTH][32];
   uint64_t f[LP_LGPU_WARP_WIDTH][32];

   uint32_t initial_mask;          /**< lanes active at warp launch */
   uint32_t initial_dead;          /**< lanes born dead (helpers): they
                                    * execute data flow but have no side
                                    * effects; seeded into dead at start */

   /* Tex channel (S3): callback + resident descriptor tables the
    * callback validates handles against. */
   lp_lgpu_tex_fn tex_op;
   void *tex_opaque;
   const uint8_t *tex_img_table;
   uint32_t tex_img_table_bytes;
   const uint8_t *tex_samp_table;
   uint32_t tex_samp_table_bytes;
   lp_lgpu_csr_read_fn csr_read;
   void *csr_opaque;

   uint8_t *slm;                   /**< SLM scratch (may be NULL) */
   uint32_t slm_size;

   /* Outputs captured from rtwrite / zwrite, indexed [rt][lane]. */
   float rt_color[LP_LGPU_MAX_OUTPUTS][LP_LGPU_WARP_WIDTH][4];
   uint32_t rt_written[LP_LGPU_MAX_OUTPUTS];  /**< per-lane bitmask */
   float depth_value[LP_LGPU_WARP_WIDTH];
   uint32_t depth_written;                    /**< per-lane bitmask */

   /* Interp channel (S2): coefficient triples per flat FS input
    * channel (attr = input_slot*4 + component, position slot
    * excluded — see isa/lgpu_isa.py enc_interp), plus the
    * perspective w plane triple (position slot channel 3) and the
    * per-lane pixel coordinates the plane evaluation needs. The
    * interpreter evaluates interp with exactly llvmpipe's native
    * float sequence (lp_bld_interp.c): a = fmaf(dadx, x, a0) then
    * fmaf(dady, y, a); for perspective modes additionally
    * w = fmaf(dwdx, x, w0), fmaf(dwdy, y, w) and a *= 1.0f/w with
    * the divide exact (lp_build_rcp is an IEEE fdiv). */
   const float *interp_a0;
   const float *interp_dadx;
   const float *interp_dady;
   unsigned interp_channels;
   float interp_w_a0, interp_w_dadx, interp_w_dady;
   uint32_t interp_pix_x[LP_LGPU_WARP_WIDTH];
   uint32_t interp_pix_y[LP_LGPU_WARP_WIDTH];

   /* Fault reporting (lp_lgpu_warp_run return != 0). */
   uint32_t fault_pc;
   uint32_t fault_word;
};

/* Run a program (array of 32-bit words) to completion on the warp.
 * Returns 0 on success, -1 on fault (fault_pc/fault_word filled in). */
int lp_lgpu_warp_run(struct lp_lgpu_warp_state *w,
                     const uint32_t *prog, unsigned prog_words);

#endif

