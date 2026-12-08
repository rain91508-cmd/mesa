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
 * (tex.size/tex.levels, funct3 == LGPU_TEX_F3_SIZE). group is the
 * funct7 low-5 group tag: LGPU_TEX_FUNCT5 for the tex group,
 * LGPU_IATOM_FUNCT5 for the iatom group (image atomics; pinned
 * 2026-12-07, ruling (a')), LGPU_STEX_FUNCT5 for the stex group
 * (sparse tex/image forms; pinned 2026-12-07). */
struct lp_lgpu_tex_op {
   unsigned group;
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

/* Trace op descriptor handed to the shim's trace callback (M5).
 * group_base is the f-register group base B of the in-place query
 * group (ray in f[B..B+7], committed hit record out); rs1 holds the
 * TLAS handle, rs2 the packed query word (ray flags in bits [15:0],
 * cull mask in bits [23:16]). The fork form is synchronous: the
 * callback runs the query for every active lane and installs the
 * hit record itself, returning false to fault the warp. (The block
 * pipeline's copy of this interpreter carries the async form.) */
struct lp_lgpu_trace_op {
   unsigned group_base;
   unsigned rs1;
   unsigned rs2;
   uint32_t active;
   uint32_t dead;
   uint32_t exited;
};

typedef bool (*lp_lgpu_trace_fn)(void *opaque, struct lp_lgpu_warp_state *w,
                                 const struct lp_lgpu_trace_op *op);

/* Atomic provider (bus-atomic landing): the shim performs one
 * A-extension AMO as a single indivisible read-modify-write on
 * the memory side and returns the old value. The interpreter
 * issues one request per active lane and never splits an AMO
 * into a load and a store: device-scope atomicity belongs to
 * the memory system, and llvmpipe runs a dispatch's workgroups
 * concurrently on its thread pool, so an interpreter-side
 * load/store pair is not indivisible across workgroups. amo_op
 * carries the A-extension funct5[6:2] decode, unchanged. */
typedef uint64_t (*lp_lgpu_atomic_fn)(void *opaque,
                                      struct lp_lgpu_warp_state *w,
                                      uint64_t addr, unsigned amo_op,
                                      unsigned size, uint64_t operand);

/* One mask/PC-stack frame: a divergent branch parks one side of
 * the split here until the reconvergence point (spec sections
 * 5.1/5.2, D-ISA-9: every nesting level's restore mask is a proper
 * subset of its parent's, so depth == warp width is unreachable
 * overflow). Public because warp_state embeds the saved stack for
 * bar.wg suspension (S4). */
#define LP_LGPU_MASK_STACK_MAX 32

struct lp_lgpu_mask_frame {
   uint32_t restore_mask;   /**< active mask before the divergent branch */
   uint32_t deferred_mask;  /**< lanes of the not-yet-executed side */
   uint32_t deferred_pc;    /**< first PC of the deferred side */
   uint32_t recon_pc;       /**< reconvergence PC (RECON_NONE = warp end) */
   bool deferred_done;
};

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
   lp_lgpu_trace_fn trace_op;
   void *trace_opaque;
   const uint8_t *tex_img_table;
   uint32_t tex_img_table_bytes;
   const uint8_t *tex_samp_table;
   uint32_t tex_samp_table_bytes;
   lp_lgpu_csr_read_fn csr_read;
   void *csr_opaque;
   lp_lgpu_atomic_fn atomic_op;
   void *atomic_opaque;

   uint8_t *slm;                   /**< SLM scratch (may be NULL) */
   uint32_t slm_size;

   /* Per-lane stack window: the shim binds the base of this warp's
    * slice of its stack arena and the per-lane stride it
    * provisioned (frame-size dependent where the shim sizes stacks
    * to the program). Lane l's own stack window is
    * [stack_base + l*stack_stride, stack_base + (l+1)*stack_stride).
    * Stores into it are the lane's private data flow (the
    * translator demotes cross-block SSA values and phis to stack
    * slots), not side effects, and are exempt from the killed gate
    * in the interpreter's store cases; stores that leave the lane
    * (global/SSBO/image) and AMOs stay gated. */
   uint8_t *stack_base;
   uint32_t stack_stride;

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

   /* Resumable execution state (S4): lp_lgpu_warp_run_slice saves
    * the control state here at every suspension/return so a warp
    * stopped at bar.wg resumes exactly where it left off (the
    * register arrays above persist naturally). exec_started is
    * false until the first slice runs; zero-initialise the state. */
   uint32_t exec_pc;
   uint32_t exec_active, exec_exited, exec_dead, exec_killed;
   uint32_t exec_pending_recon;
   struct lp_lgpu_mask_frame exec_stack[LP_LGPU_MASK_STACK_MAX];
   int exec_sp;
   unsigned exec_steps;
   bool exec_started;
   bool exec_done;

   /* Fault reporting (lp_lgpu_warp_run return != 0). */
   uint32_t fault_pc;
   uint32_t fault_word;
};

/* Run codes for lp_lgpu_warp_run_slice. */
#define LP_LGPU_RUN_DONE    0   /* warp finished                    */
#define LP_LGPU_RUN_BARRIER 1   /* warp suspended at bar.wg         */

/* Run one warp until it finishes, faults, or hits bar.wg.
 * Returns LP_LGPU_RUN_DONE (0) on completion, LP_LGPU_RUN_BARRIER
 * when the warp suspended at a bar.wg with its full execution
 * state saved in the warp state (call again to resume it past the
 * barrier once the workgroup scheduler releases it), or -1 on
 * fault, with fault_pc / fault_word set. The first call starts
 * from the launch state in the fields above; later calls resume.
 * A warp is finished when exec_done is set. The caller owns the
 * state's register arrays between calls (rt_color etc. are read
 * back after the run); the interpreter never allocates. */
int lp_lgpu_warp_run_slice(struct lp_lgpu_warp_state *w,
                           const uint32_t *prog, unsigned prog_words);

/* Run one warp to completion. Returns 0 on success, -1 on fault
 * (fault_pc / fault_word in the state). A bar.wg counts as
 * immediately complete - correct for the single-warp VS/FS
 * launches that use this entry point; workgroups run through
 * lp_lgpu_warp_run_slice under the CS shim's scheduler. */
int lp_lgpu_warp_run(struct lp_lgpu_warp_state *w,
                     const uint32_t *prog, unsigned prog_words);

/* The shared host-memory atomic provider (lp_lgpu.c): every
 * shim binds it as warp_state.atomic_op. It performs the AMO
 * against this layer's memory side — the SLM buffer for an
 * SLM-aperture address, the host-memory word itself otherwise —
 * as one host-atomic read-modify-write. */
uint64_t lp_lgpu_host_atomic(void *opaque,
                             struct lp_lgpu_warp_state *w,
                             uint64_t addr, unsigned amo_op,
                             unsigned size, uint64_t operand);

#endif

