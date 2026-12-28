/*
 * lp_lgpu_interp.h — LGPU Xlgpu warp interpreter (Mesa LGPU sim, S1).
 *
 * A scalar, per-lane interpreter for the LGPU shader ISA subset:
 * RV32GC base integer ops, the Zfinx/Zdinx/Zhinx/Zhinxmin
 * floating-point forms (FP values are bit patterns in the x
 * registers: singles in one register, doubles in even-odd register
 * pairs, halves in the low half of a register, NaN-boxed), Zicsr CSR
 * reads against a shim-provided CSR file, and the Xlgpu custom
 * instructions setrecon / kill / endpgm / rtwrite / zwrite, with
 * encodings exactly as pinned in the LGPU repo's isa/lgpu_isa.py
 * (the single source of truth for the encodings).
 *
 * Execution model (ISA spec sections 3/5/6): a warp of 32 lanes with
 * a warp-uniform PC, an active mask, a hardware mask stack
 * implementing the spec's two-arrival reconvergence at setrecon
 * points, a deferred kill mask (dead lanes lose side effects but
 * keep data flow), and an exited mask (endpgm). Memory is the single
 * 32-bit GPU address space (spec section 6): the interpreter
 * translates shader addresses to host backing through the warp's
 * region table, with the SLM aperture [0xFFFE0000, +slmsize)
 * redirected to a shim-provided scratch buffer. An access outside
 * every region is a clean fault: the run fails with fault_addr /
 * fault_access recording the GPU address and the access kind.
 */

#ifndef LP_LGPU_INTERP_H
#define LP_LGPU_INTERP_H

#include <stdbool.h>
#include <stdint.h>

#define LP_LGPU_WARP_WIDTH 32
#define LP_LGPU_MAX_OUTPUTS 8
/* Sample counts (mirrors LP_MAX_SAMPLES in lp_limits.h) and the
 * sample-mask word count they bound: the launch-published interp
 * sample table and the smaskwrite capture are sized from these. */
#define LP_LGPU_MAX_SAMPLES 8
#define LP_LGPU_MAX_SMASK_WORDS ((LP_LGPU_MAX_SAMPLES + 31) / 32)
#define LP_LGPU_SLM_APERTURE_BASE 0xFFFE0000u

/* Memory fault access kinds recorded in fault_access (0 = none). */
#define LP_LGPU_FAULT_LOAD 1
#define LP_LGPU_FAULT_STORE 2
#define LP_LGPU_FAULT_AMO 3

/* One GPU-address-space region: shader addresses in [base, base+size)
 * are backed by host memory at host (spec section 6 region table).
 * The shim registers every object a launch can touch (param blocks,
 * stack arenas, buffer/image backing) into the warp state before the
 * run; an address outside all regions faults. */
struct lp_lgpu_region {
   uint32_t base;
   uint32_t size;
   const uint8_t *host;
};

/* CSR read provider: the shim serves per-lane / uniform CSR values.
 * Returns false for an unimplemented CSR (the interpreter faults). */
typedef bool (*lp_lgpu_csr_read_fn)(void *opaque, unsigned lane,
                                    uint32_t csr, uint64_t *value);

struct lp_lgpu_warp_state;

/* Tex op descriptor handed to the shim's tex callback (S3). The run
 * loop fills the masks from its locals at dispatch. group is the
 * funct7 low-5 group tag: LGPU_TEX_FUNCT5 for the tex group,
 * LGPU_IATOM_FUNCT5 for the iatom group (image atomics; pinned
 * 2026-12-07, ruling (a')), LGPU_STEX_FUNCT5 for the stex group
 * (sparse tex/image forms; pinned 2026-12-07), LGPU_DQUERY_FUNCT5
 * for the descriptor-query group (Landing 2).
 *
 * Landing 2 bank operand model
 * (docs/spec/top/LGPU_SPR_RV32_Design.md section 2.1,
 * docs/spec/top/LGPU_SPR_Slot_Table.md): for tex/stex/iatom,
 * dst_bank is the rd field (destination SPR bank), src_bank is
 * the rs2 field (source SPR bank), aux is the raw funct7 aux
 * (second-bank flags for the tex/stex forms with a free aux,
 * the component selector for gather, the form selector for
 * iatom), and rs1 is the image-handle register field. The
 * sampler handle rides the fixed staging register x7 (t2) by
 * convention. For dquery, rd is the result register, rs1 the
 * handle register and rs2 the lod register (size only);
 * dquery.lodq (B-LODQ) instead carries the source SPR bank of
 * staged coordinates in rs2 (sampler handle in x7) and writes
 * the (clamped, computed) lod pair at rd/rd+1. */
struct lp_lgpu_tex_op {
   unsigned group;
   unsigned funct3;
   unsigned aux;
   unsigned dst_bank;
   unsigned src_bank;
   unsigned rs1;
   unsigned rs2;
   unsigned rd;
   uint32_t active;
   uint32_t dead;
   uint32_t exited;
};

/* SPR geometry (lgpu_enc.h LGPU_SPR_BANKS / LGPU_SPR_BANK_SLOTS):
 * 32 banks of 8 slots, 256 strictly-32-bit registers per lane. */
#define LP_LGPU_SPR_BANKS 32
#define LP_LGPU_SPR_BANK_SLOTS 8
#define LP_LGPU_SPR_REGS (LP_LGPU_SPR_BANKS * LP_LGPU_SPR_BANK_SLOTS)

typedef bool (*lp_lgpu_tex_fn)(void *opaque, struct lp_lgpu_warp_state *w,
                               const struct lp_lgpu_tex_op *op);

/* Trace op descriptor handed to the shim's trace callback (M5).
 * group_base is the x-register group base B of the in-place query
 * group (ray in x[B..B+7], committed hit record out); rs1 holds the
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

/* Framebuffer-fetch op descriptor handed to the shim's fb fetch
 * callback (gates item 5, ruled 2026-12-14: the dedicated fetch
 * path -- the texture unit never sees the framebuffer). group_base
 * is the x-register group base in the rd field: the fetched
 * texel's four words land in x[base..base+3]. rs1 names the
 * register holding the attachment selector (the fetch-entry handle
 * the launch published for the shader's subpass slot), rs2 the
 * register holding the sample index (multisample attachments;
 * 0 otherwise). The shader supplies no coordinates: the callback
 * takes each lane's fragment position from the shim's own launch
 * state. */
struct lp_lgpu_fb_fetch_op {
   unsigned group_base;
   unsigned rs1;
   unsigned rs2;
   uint32_t active;
   uint32_t dead;
   uint32_t exited;
};

typedef bool (*lp_lgpu_fb_fetch_fn)(void *opaque,
                                    struct lp_lgpu_warp_state *w,
                                    const struct lp_lgpu_fb_fetch_op *op);


/* Atomic provider (bus-atomic landing): the shim performs one
 * A-extension AMO as a single indivisible read-modify-write on
 * the memory side and returns the old value. The interpreter
 * issues one request per active lane and never splits an AMO
 * into a load and a store: device-scope atomicity belongs to
 * the memory system, and llvmpipe runs a dispatch's workgroups
 * concurrently on its thread pool, so an interpreter-side
 * load/store pair is not indivisible across workgroups. amo_op
 * carries the A-extension funct5[6:2] decode, unchanged. For
 * AMOCAS (amo_op == 5) the operand is the new value (the rd
 * operand's contents) and comparand is the expected value (the
 * rs2 operand); both are full register pairs for the .D form
 * (low word in bits [31:0]). Plain AMOs ignore comparand. The
 * interpreter validates the address against the region table
 * before issuing; the provider translates and performs. */
typedef uint64_t (*lp_lgpu_atomic_fn)(void *opaque,
                                      struct lp_lgpu_warp_state *w,
                                      uint32_t addr, unsigned amo_op,
                                      unsigned size, uint64_t operand,
                                      uint64_t comparand);

/* One mask/PC-stack frame: a divergent branch parks one side of
 * the split here until the reconvergence point (spec sections
 * 5.1/5.2, ADR-0009: every nesting level's restore mask is a proper
 * subset of its parent's, so depth == warp width is unreachable
 * overflow). Public because warp_state embeds the saved stack for
 * bar.wg suspension (S4). */
/* Depth: nesting frames plus parked escape entries (one per
 * loop iteration whose lanes broke/continued ahead of the rest,
 * elect-peeling loops included), so the bound is a small multiple
 * of the warp width rather than the width itself. */
#define LP_LGPU_MASK_STACK_MAX 128

struct lp_lgpu_mask_frame {
   uint32_t restore_mask;   /**< active mask before the divergent branch */
   uint32_t deferred_mask;  /**< lanes of the not-yet-executed side */
   uint32_t deferred_pc;    /**< first PC of the deferred side */
   uint32_t recon_pc;       /**< merge reconvergence PC (RECON_NONE =
                             * warp end); for a parked entry, the
                             * release PC (loop exit or header) */
   uint32_t break_pc;       /**< loop-exit escape PC named by
                             * setrecon.break (RECON_NONE = none);
                             * a parked continue entry also carries
                             * its loop exit here */
   uint32_t continue_pc;    /**< loop-header escape PC named by
                             * setrecon.continue (RECON_NONE = none) */
   uint32_t arrived_mask;   /**< lanes that reached recon_pc */
   uint32_t escaped_break_mask;    /**< lanes parked at break_pc;
                                    * a parked break entry carries
                                    * its lanes here */
   uint32_t escaped_continue_mask; /**< lanes parked at continue_pc;
                                    * a parked continue entry carries
                                    * its lanes here */
   bool deferred_done;
   bool armed;              /**< branch was named by a setrecon (a
                             * genuine region split); unarmed frames
                             * are compiler-created branches, whose
                             * deferred lanes stay groupmask
                             * participants (spec section 5.1) */
   uint8_t parked;          /**< 0 = divergence frame, 1 = parked
                             * break lanes awaiting the loop exit,
                             * 2 = parked continue lanes awaiting
                             * the loop header */
};

struct lp_lgpu_warp_state {
   /* The single integer register file, lane-major (Zfinx family:
    * FP values are bit patterns here — a float in one register, a
    * double in an even-odd register pair, a half in the low 16
    * bits of a register, NaN-boxed). There is no F register file. */
   uint32_t x[LP_LGPU_WARP_WIDTH][32];

   /* SPR scratchpad register space (Landing 2): 256 strictly
    * 32-bit registers per lane, 32 banks of 8 slots, indexed
    * [lane][bank * 8 + slot]. Landing 3 access model: ordinary
    * instructions reach it through the GPR window (x8..x31
    * alias the mapped triple, below); spr push/pop and
    * texture-unit instructions address it directly; no ALU
    * operates on spr storage itself. spr_busy is the per-bank
    * outstanding-operation bitmask (design section 1.4: one
    * outstanding op per bank): a bit is set for the duration
    * of a tex/stex/iatom execution naming that destination
    * bank and cleared when it completes. This interpreter
    * executes texture ops synchronously, so no bit is ever
    * set at an instruction boundary; the sync switch form
    * therefore always finds the named banks' operations
    * complete -- the "tex result" of the design's two legal
    * outcomes for a racy plain read (section 1.3). */
   uint32_t spr[LP_LGPU_WARP_WIDTH][LP_LGPU_SPR_REGS];
   uint32_t spr_busy;

   /* Landing 3: per-lane window base bank (CSR lgpu.sprmap,
    * 0x8DA); reset 0, as the whole state is zero-initialized.
    * x[l][8..31] is the mapped triple's cache and spr[][] is
    * the canonical storage; the flush / load / sync discipline
    * at the tex, push/pop and switch points lives in
    * lp_lgpu_interp.c (spr_flush_lane and friends). */
   uint8_t spr_base[LP_LGPU_WARP_WIDTH];

   uint32_t initial_mask;          /**< lanes active at warp launch */
   uint32_t initial_dead;          /**< lanes born dead (helpers): they
                                    * execute data flow but have no side
                                    * effects; seeded into dead at start */
   bool group_include_dead;        /**< full-quads launch mode: dead
                                    * (helper) lanes are subgroup
                                    * participants (groupmask/ballot/
                                    * vote), as gallivm's
                                    * group_op_mask_vec requires */

   /* Tex channel (S3): callback + resident descriptor tables the
    * callback validates handles against. */
   lp_lgpu_tex_fn tex_op;
   void *tex_opaque;
   lp_lgpu_trace_fn trace_op;
   void *trace_opaque;
   lp_lgpu_fb_fetch_fn fb_fetch;
   void *fb_fetch_opaque;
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

   /* GPU address-space region table for this launch (spec section
    * 6): the shim registers the param block, the stack arena and
    * every buffer/image backing the launch can touch before the
    * run. Translation consults region_cache first (index of the
    * last-hit region, -1 = none). */
   const struct lp_lgpu_region *regions;
   unsigned nr_regions;
   int region_cache;
   /* Second/third/fourth last-hit regions (RFI cut): a loop body
    * alternates stack, param/descriptor and buffer regions every
    * few instructions, and a single-entry cache binary-searches
    * the launch table (thousands of entries for a dynamic
    * descriptor run) on every alternation. */
   int region_cache2[3];

   /* Per-lane stack window: the shim binds the GPU base of this
    * warp's slice of its stack arena (a registered region) and the
    * per-lane stride it provisioned (frame-size dependent where
    * the shim sizes stacks to the program). Lane l's own stack
    * window is [stack_gpu_base + l*stack_stride,
    * stack_gpu_base + (l+1)*stack_stride) -- the guest-visible,
    * logical layout, unchanged by the transposed physical backing
    * below. Stores into it are the lane's private data flow (the
    * translator demotes cross-block SSA values and phis to stack
    * slots), not side effects, and are exempt from the killed
    * gate in the interpreter's store cases; stores that leave
    * the lane (global/SSBO/image) and AMOs stay gated. */
   uint32_t stack_gpu_base;
   uint32_t stack_stride;
   /* Lanes in one stack slice for the transposed SoA backing
    * (Q13): the warp width, except the GS shim's 4-primitive
    * packing. 0 reads as the warp width. The physical layout
    * and binding contract are in lp_lgpu_interp.c. */
   uint32_t stack_lanes;
   /* Direct stack window (RFI cut; same fields the block
    * interpreter's bus seam declares): the host backing of the
    * whole stack arena (every warp slice; stack_gpu_base names
    * this warp's slice inside it), so the translator's
    * stack-slot traffic -- the majority of load/store steps in
    * a loop body -- translates by range check instead of
    * region-table search, through the transposed SoA mapping
    * (Q13). A zero size disables the window (the region table
    * still covers the arena). */
   uint32_t local_stack_addr;
   const uint8_t *local_stack_host;
   uint32_t local_stack_size;

   /* Outputs captured from rtwrite / zwrite, indexed [rt][lane]. */
   float rt_color[LP_LGPU_MAX_OUTPUTS][LP_LGPU_WARP_WIDTH][4];
   uint32_t rt_written[LP_LGPU_MAX_OUTPUTS];  /**< per-lane bitmask */
   float depth_value[LP_LGPU_WARP_WIDTH];
   uint32_t depth_written;                    /**< per-lane bitmask */

   /* Outputs captured from stwrite / smaskwrite (xlate B-OUT
    * tail), indexed [lane] / [lane][word]: the shader-written
    * stencil reference (recorded value & 0xFF) and the
    * shader-written sample-mask words. The FS shim's late
    * stencil test consumes stencil_value for lanes whose
    * stencil_written bit is set; the commit ANDs smask_value
    * words into the coverage of lanes whose smask_written
    * word bit is set. */
   uint32_t stencil_value[LP_LGPU_WARP_WIDTH];
   uint32_t stencil_written;                  /**< per-lane bitmask */
   uint32_t smask_value[LP_LGPU_WARP_WIDTH][LP_LGPU_MAX_SMASK_WORDS];
   uint32_t smask_written[LP_LGPU_WARP_WIDTH]; /**< per-lane word bitmask */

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
   /* Multisample evaluation-point deltas (gates item 6). Pinned
    * op-level convention: the interp op evaluates the coefficient
    * planes at interp_pix (the lane pixel's integer index -- the
    * pixel's origin point in the planes' window frame) plus the
    * delta selected by the op's mode bits, add-then-fma; FLAT
    * ignores position and plain (unqualified) inputs use delta 0,
    * i.e. the base point itself. The delta channels carry
    * ABSOLUTE in-pixel positions in that frame -- the quantities
    * the native builder adds to its integer pixel offset
    * (lp_bld_interp.c:449-450): interp_samp_d* is the uniform
    * AT_SAMPLE position sample_pos[k] (the launch leaves it zero
    * at coverage 1, where native applies no qualifier
    * displacement); interp_cent_d*[lane] is the per-lane CENTROID
    * position from calc_centroid_offsets (lp_bld_interp.c:
    * 205-257) over the full per-sample coverage mask -- the
    * lowest-index covered sample's position, 0.5 when every
    * sample is covered, the nonecovered position when none is.
    * Every other launch leaves them zero, which reproduces the
    * single-sample evaluation point exactly (x + 0.0f == x for
    * the non-negative integer pixel coords). */
   float interp_samp_dx, interp_samp_dy;
   float interp_cent_dx[LP_LGPU_WARP_WIDTH];
   float interp_cent_dy[LP_LGPU_WARP_WIDTH];
   /* Explicit evaluation points (xlate B-INTERPIDX): the launch's
    * sample-position table for INTERP_MODE_EXPLICIT | AT_SAMPLE --
    * the same absolute in-pixel positions interp_samp_d* carries
    * for the launch's own sample, published for every sample of
    * the launch (interp_samp_count entries; a single-sample
    * launch publishes one (0,0) entry, where native applies no
    * sample displacement) -- and the center displacement for the
    * EXPLICIT offset form (0.5 at coverage > 1, else 0: the
    * native builder's gated pix_center_offset add). A launch
    * that publishes no table leaves the count 0, and an explicit
    * sample interp faults exactly as an interp with no launch
    * state does. */
   float interp_samp_pos[LP_LGPU_MAX_SAMPLES][2];
   unsigned interp_samp_count;
   float interp_off_cen;

   /* Resumable execution state (S4): lp_lgpu_warp_run_slice saves
    * the control state here at every suspension/return so a warp
    * stopped at bar.wg resumes exactly where it left off (the
    * register arrays above persist naturally). exec_started is
    * false until the first slice runs; zero-initialise the state. */
   uint32_t exec_pc;
   uint32_t exec_active, exec_exited, exec_dead, exec_killed;
   uint32_t exec_pending_recon;
   int64_t exec_pending_wide_hi; /* setrecon.wide hi arm */
   uint32_t exec_pending_break;
   uint32_t exec_pending_continue;
   struct lp_lgpu_mask_frame exec_stack[LP_LGPU_MASK_STACK_MAX];
   int exec_sp;
   unsigned exec_steps;
   bool exec_started;
   bool exec_done;

   /* Fault reporting (lp_lgpu_warp_run return != 0). For a memory
    * fault, fault_addr / fault_access record the faulting GPU
    * address and the access kind (LP_LGPU_FAULT_*); both are 0 for
    * an instruction fault. */
   uint32_t fault_pc;
   uint32_t fault_word;
   uint32_t fault_addr;
   unsigned fault_access;
   unsigned fault_reason; /* LP_LGPU_FAULT_REASON_* */
};

/* Non-memory fault reasons recorded in fault_reason. */
#define LP_LGPU_FAULT_REASON_INSTRUCTION 0
#define LP_LGPU_FAULT_REASON_STEP_CAP    1
#define LP_LGPU_FAULT_REASON_MASK_STACK  2

/* Run codes for lp_lgpu_warp_run_slice. */
#define LP_LGPU_RUN_DONE    0   /* warp finished                    */
#define LP_LGPU_RUN_BARRIER 1   /* warp suspended at bar.wg         */
#define LP_LGPU_RUN_YIELD   3   /* slice quantum expired; resumable */

/* Run one warp until it finishes, faults, hits bar.wg, or its
 * slice quantum expires. Returns LP_LGPU_RUN_DONE (0) on
 * completion, LP_LGPU_RUN_BARRIER when the warp suspended at a
 * bar.wg, LP_LGPU_RUN_YIELD when the quantum expired (both with
 * full execution state saved; call again to resume), or -1 on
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

/* Translate a GPU address to its host backing through the warp's
 * region table (the SLM aperture resolves to the SLM buffer).
 * Returns NULL for an unmapped address. The interpreter's own
 * load/store path records the clean fault; service callers (the
 * atomic provider, the tex service's direct texel access, the FS
 * trace callback) use this for addresses the interpreter has
 * already validated or that arrive as handles. */
uint8_t *lp_lgpu_host_ptr(struct lp_lgpu_warp_state *w, uint32_t addr,
                          uint32_t size);

/* One AMO against the transposed stack arena (Q13): returns
 * true and the old value when [addr, addr+size) lies wholly in
 * the arena, false otherwise. The atomic provider tries this
 * before lp_lgpu_host_ptr, whose contiguous pointer cannot
 * name a word-crossing stack access. */
bool lp_lgpu_stack_atomic(struct lp_lgpu_warp_state *w, uint32_t addr,
                          unsigned amo_op, unsigned size,
                          uint64_t operand, uint64_t comparand,
                          uint64_t *old_out);

/* The shared host-memory atomic provider (lp_lgpu.c): every
 * shim binds it as warp_state.atomic_op. It performs the AMO
 * against this layer's memory side — the SLM buffer for an
 * SLM-aperture address, the region's host backing otherwise —
 * as one host-atomic read-modify-write. */
uint64_t lp_lgpu_host_atomic(void *opaque,
                             struct lp_lgpu_warp_state *w,
                             uint32_t addr, unsigned amo_op,
                             unsigned size, uint64_t operand,
                             uint64_t comparand);

#endif

