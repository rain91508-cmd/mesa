/*
 * lp_lgpu_nir.c — LGPU scalar NIR -> Xlgpu translator (Mesa LGPU sim
 * plan, milestone S2). See lp_lgpu_nir.h for the design. The Xlgpu
 * register-window problem (rtwrite names a base x-register whose 4
 * consecutive registers hold r,g,b,a; interp names its destination
 * register) is solved with inline asm using literal caller-saved
 * registers, verified against LLVM 20's RISC-V backend: interp
 * stages its result in t6 (x31) and moves it out; rtwrite stages
 * the color in x28-x31 (t3-t6) and the RT index in t1 (x6); all
 * staged registers are declared as asm clobbers so the
 * allocator keeps live values out of them. The encodings in the asm
 * text are computed from lgpu_enc.h constants (generated from
 * isa/lgpu_isa.py). The emitted module contains a single function
 * and no relocations against .text (verified at translation time),
 * so the .text section bytes are the final program, entry at 0.
 */

#include "lp_lgpu_nir.h"
#include "lgpu_enc.h"
#include "lp_lgpu_sprmap_elim.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pipe/p_defines.h"
#include "util/format/u_format.h"
#include "nir/nir.h"
#include "nir/nir_builder.h"
#include "compiler/glsl_types.h"
#include "compiler/shader_enums.h"
#include "util/ralloc.h"
#include "gallivm/lp_bld_jit_sample.h"
#include "gallivm/lp_bld_limits.h"

#include <llvm-c/Core.h>
#include <llvm-c/Object.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>
#include <llvm-c/Support.h>
#include <llvm-c/Transforms/PassBuilder.h>

/* Per-target init entry points (extern "C" in libLLVM). */
void LLVMInitializeRISCVTargetInfo(void);
void LLVMInitializeRISCVTarget(void);
void LLVMInitializeRISCVTargetMC(void);
void LLVMInitializeRISCVAsmPrinter(void);
void LLVMInitializeRISCVAsmParser(void);

/* The FS variant key's multisample fact for the translation in
 * flight on this thread, published by the lp_state_fs.c install
 * sites (which own the key) around lp_lgpu_translate_nir() through
 * lp_lgpu_translate_set_fs_multisample().  The translator proper is
 * key-agnostic; this one fact is the input to
 * xlate_load_fragcoord's z/w evaluation point (xlate-mseval:
 * under a multisample launch the position planes live in the
 * unshifted setup frame, so z/w take the center displacement the
 * native builder adds).  It was also the key of the B-DERIV
 * multisample gate in xlate_deriv, removed by xlate-mseval once
 * the interp CENTER point was fixed at the source. */
static _Thread_local bool lp_lgpu_fs_multisample_hint;

void
lp_lgpu_translate_set_fs_multisample(bool multisample)
{
   lp_lgpu_fs_multisample_hint = multisample;
}

/* The FS variant key's min_samples for the translation in flight
 * (xlate-smalls), published through the same pattern: > 1 means
 * the launch is per-sample (the sim's Tier-2 iterations), where
 * the native JIT evaluates gl_FragCoord at the iteration's
 * sample position rather than the pixel center -- see
 * xlate_load_fragcoord. */
static _Thread_local unsigned lp_lgpu_fs_min_samples_hint;

void
lp_lgpu_translate_set_fs_min_samples(unsigned min_samples)
{
   lp_lgpu_fs_min_samples_hint = min_samples;
}

/* The FS variant key's resolved sample-position table for the
 * translation in flight on this thread (xlate-smalls): the same
 * publication pattern as the multisample hint above.  The table
 * is the variant's own resolution of the key's sample state --
 * the standard 4x/8x tables, the key's programmable locations,
 * or the pixel center -- exactly as the native JIT's
 * sample_pos_array is built (generate_fragment) and as the FS
 * shim resolves its launch state (lp_lgpu_fs_resolve_sample_pos).
 * load_sample_pos lowers to a select chain over this table
 * indexed by the SAMPLEID CSR: the value is launch-uniform given
 * the variant, so no launch-state channel is needed.  Entries at
 * or beyond nr_samples hold the pixel center. */
static _Thread_local float lp_lgpu_fs_sample_pos_hint[16][2];
static _Thread_local unsigned lp_lgpu_fs_sample_pos_nr;

void
lp_lgpu_translate_set_fs_sample_pos(const float (*pos)[2],
                                    unsigned nr_samples)
{
   lp_lgpu_fs_sample_pos_nr = nr_samples < 16 ? nr_samples : 16;
   for (unsigned s = 0; s < 16; s++) {
      if (pos && s < nr_samples) {
         lp_lgpu_fs_sample_pos_hint[s][0] = pos[s][0];
         lp_lgpu_fs_sample_pos_hint[s][1] = pos[s][1];
      } else {
         lp_lgpu_fs_sample_pos_hint[s][0] = 0.5f;
         lp_lgpu_fs_sample_pos_hint[s][1] = 0.5f;
      }
   }
}

bool
lp_lgpu_debug_enabled(void)
{
   static int cached = -1;
   if (cached < 0)
      cached = getenv("LGPU_DEBUG") != NULL ? 1 : 0;
   return cached != 0;
}

/* LGPU-ACCT: machine-readable per-translation accounting for the
 * LGPU<->Lavapipe CTS harness (lgpu repo, tests/cts).  When the
 * LGPU_ACCT env var is set, every lp_lgpu_translate_nir() attempt
 * emits exactly one line to stderr:
 *
 *    LGPU-ACCT translated stage=<FS|CS|VS|TES|TCS|GS|MESH|TASK> words=<n>
 *    LGPU-ACCT declined stage=<FS|CS|VS|TES|TCS|GS|MESH|TASK> kind=<xlate|codegen|internal>
 *
 * (kind=xlate: the NIR translator rejected the shader and set a fail
 * reason; kind=codegen: translation succeeded but RISC-V code
 * generation produced no program; kind=internal: the attempt never
 * reached translation, e.g. a NULL shader or a failed NIR clone.)
 * A translated program can still fail to publish for a launch
 * (lp_lgpu_tex_build_tables refuses a resource the resident-table
 * model cannot represent, e.g. a sparse storage image); the shim
 * then emits one additional line, kind=publish, and runs the
 * launch natively — so a case is only counted retired when no
 * declined line of any kind was emitted for it.
 * The harness runs deqp-vk with stderr merged into the console
 * stream and attributes each line to the test case that was
 * executing, giving per-case translated/declined counts.  When
 * LGPU_ACCT is unset there is no output and no behaviour change:
 * translation results and every caller-visible outcome are
 * identical.
 */
static bool
lp_lgpu_acct_enabled(void)
{
   static int cached = -1;
   if (cached < 0)
      cached = getenv("LGPU_ACCT") != NULL ? 1 : 0;
   return cached != 0;
}

/* Stage classification (stage execution landing 1, diag-stages.md
 * section 1.2). Every stage-sensitive decision in the translator
 * goes through these explicit classes; no decision defaults an
 * unknown or unadmitted stage to VS or FS (the pre-landing
 * ternaries did, which is a silent-mistranslation risk the moment
 * a new stage is attempted). Admission is separate from
 * classification: lp_lgpu_translate_nir() admits
 * VS/FS/CS/TES/TCS/GS/MESH/TASK and declines every other stage
 * by name. Task (landing 5) is a workgroup stage like mesh: it
 * executes on the CS launch machinery, writes the task payload
 * through the a3 state record's payload address, and launches
 * the mesh grid by lane-0-predicated stores to the payload
 * record's grid words. Mesh (landing 4)
 * is a workgroup stage: it executes on the CS launch machinery
 * with per-vertex/per-primitive output stores into the a2
 * output array and set-count/task-payload carriage on the a3
 * state record. GS (landing 3) is a
 * record-graphics stage (per-lane current-vertex record) whose
 * per-vertex inputs ride the patch channel-linear addressing
 * form and whose emit/end-primitive are memory carriage on the
 * a3 state record. TCS (landing 2) is a patch
 * stage with workgroup-like shared/barrier surface: it joins
 * neither the workgroup class (its system values are invocation/
 * patch values, not workgroup values) nor the record-graphics
 * class (its outputs are a shared per-vertex/patch array, not a
 * per-lane record); the shared/barrier/scratch sites name it
 * explicitly. */
static bool
lgpu_stage_admitted(unsigned stage)
{
   return stage == MESA_SHADER_VERTEX ||
          stage == MESA_SHADER_FRAGMENT ||
          stage == MESA_SHADER_COMPUTE ||
          stage == MESA_SHADER_TESS_EVAL ||
          stage == MESA_SHADER_TESS_CTRL ||
          stage == MESA_SHADER_GEOMETRY ||
          stage == MESA_SHADER_MESH ||
          stage == MESA_SHADER_TASK;
}

/* Workgroup stages: shared memory, barrier arrival, subgroup id
 * and the CS launch machinery. */
static bool
lgpu_stage_workgroup(unsigned stage)
{
   return stage == MESA_SHADER_COMPUTE ||
          stage == MESA_SHADER_MESH ||
          stage == MESA_SHADER_TASK;
}

/* Record-graphics stages: per-lane output slot record stores
 * (a2/a3), no interp, no workgroup. */
static bool
lgpu_stage_record_graphics(unsigned stage)
{
   return stage == MESA_SHADER_VERTEX ||
          stage == MESA_SHADER_TESS_EVAL ||
          stage == MESA_SHADER_GEOMETRY;
}

/* Patch stages: per-vertex + patch input arrays. */
static bool
lgpu_stage_patch(unsigned stage)
{
   return stage == MESA_SHADER_TESS_EVAL ||
          stage == MESA_SHADER_TESS_CTRL;
}

static const char *
lgpu_stage_str(unsigned stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:    return "VS";
   case MESA_SHADER_FRAGMENT:  return "FS";
   case MESA_SHADER_COMPUTE:   return "CS";
   case MESA_SHADER_TESS_EVAL: return "TES";
   case MESA_SHADER_TESS_CTRL: return "TCS";
   case MESA_SHADER_GEOMETRY:  return "GS";
   case MESA_SHADER_MESH:      return "MESH";
   case MESA_SHADER_TASK:      return "TASK";
   default:                    return "UNKNOWN";
   }
}

static void
lp_lgpu_acct_translated(const char *stage, unsigned words)
{
   if (!lp_lgpu_acct_enabled())
      return;
   fprintf(stderr, "LGPU-ACCT translated stage=%s words=%u\n",
           stage, words);
   fflush(stderr);
}

void
lp_lgpu_acct_declined(const char *stage, const char *kind)
{
   if (!lp_lgpu_acct_enabled())
      return;
   fprintf(stderr, "LGPU-ACCT declined stage=%s kind=%s\n",
           stage, kind);
   fflush(stderr);
}

static unsigned
lgpu_type_size_vec4(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return glsl_count_attribute_slots(type, false) * 4;
}

/* Host-side table size only: NIR def indices never enter the
 * instruction encoding.  The giant unrolled tensor-layout programs
 * (cooperative_matrix tensorlayout/spacetodepth) reach ~114K defs. */
#define LGPU_MAX_DEFS 131072
#define LGPU_MAX_SLOTS 64
/* FS render-target slots collected by xlate_store_output: the
 * interpreter's LP_LGPU_MAX_OUTPUTS, and PIPE_MAX_COLOR_BUFS. */
#define LGPU_MAX_OUTPUTS 8

struct lgpu_def {
   LLVMValueRef comp[NIR_MAX_VEC_COMPONENTS];
   unsigned ncomp;
   unsigned bit_size;
   bool is_float;
   bool valid;
};

struct lgpu_xlate {
   nir_shader *nir; /* clone, IO-lowered */
   LLVMContextRef ctx;
   LLVMModuleRef mod;
   LLVMBuilderRef bld;
   LLVMValueRef func;
   LLVMValueRef arg[4]; /* a0..a3 (i64) */
   /* RT family: real multi-function carriage.  When the NIR call
    * graph is cyclic (ray-tracing dispatcher calling stage impls
    * that trace / execute-callable back), inlining cannot close
    * it; each impl becomes an internal LLVM function taking the
    * same a0..a3 param carriage plus the entry scratch base
    * (payload / shader-call-data lives in scratch, shared across
    * the call).  Only parameterless void callees are admitted --
    * the RT stage shape; anything else declines by name. */
   bool multi_fn;
   bool cur_is_entry;
   LLVMValueRef scratch_base_arg; /* callee param 4, else NULL */
   nir_function **fn_nir;         /* [nr_fns], entry first */
   LLVMValueRef *fn_llvm;
   unsigned nr_fns;
   uint64_t *fn_offsets; /* .text offset per fn, codegen */
   /* Retry-path options (set only after a codegen decline of the
    * plain form, so existing programs stay byte-identical):
    * no_inline keeps acyclic multi-impl shaders as real calls
    * (4096-shader dispatcher), setrecon_wide emits the two-word
    * reach tier, compact_slots narrows cross-block SSA slots to
    * the def width/component count (ray-query tess frame). */
   bool opt_no_inline;
   bool opt_setrecon_wide;
   bool opt_compact_slots;
   int decline_kind; /* 0 none, 1 xlate, 2 codegen reach/frame,
                        3 codegen other */
   bool saw_multi_impl;
   struct lgpu_def *defs;
   bool fail;
   char fail_reason[128];

   unsigned stage;
   /* FS per-input-slot interp mode bits (LGPU_INTERP_MODE_*), -1 = not
    * an input slot; position input slots are marked separately. */
   int8_t in_interp_mode[LGPU_MAX_SLOTS];
   bool in_is_position[LGPU_MAX_SLOTS];
   /* Patch stages: the slot is a patch input (load_input reads vertex row
    * 0 of the a1 array; per-vertex inputs arrive as
    * load_per_vertex_input). */
   bool in_is_patch[LGPU_MAX_SLOTS];
   bool in_is_float[LGPU_MAX_SLOTS];
   bool in_is_double[LGPU_MAX_SLOTS];
   bool out_is_float[LGPU_MAX_SLOTS];
   bool out_is_double[LGPU_MAX_SLOTS];
   /* Compact scalar-array IO (tessellation levels, clip/cull
    * distances): channels per array element at the var's base
    * slot, 0 = not compact. nir_lower_io scales a dynamic
    * compact index by type_size(element) = 4 channels (the
    * vec4-slot stride every other array element carries), but
    * a compact element strides one channel (two for double);
    * patch_io_chan rescales the dynamic offset by this. The
    * constant-index form needs no rescale: nir_lower_io folds
    * it into component + slot offset itself. */
   uint8_t in_compact_chans[LGPU_MAX_SLOTS];
   uint8_t out_compact_chans[LGPU_MAX_SLOTS];
   unsigned interp_channels;
   unsigned nr_input_slots;
   unsigned nr_output_slots;
   /* Declared IO slot extents from collect_io_info (patch stages: the a1
    * array stride and the output record extent; the shim repacks
    * exactly these slots). */
   unsigned declared_input_slots;
   unsigned declared_output_slots;

   /* S3 tex: defs that produce tex handle srcs (bindless handle
    * plumbing) are skipped by the walk; uses_textures is set when a
    * tex instruction was translated. Each handle def is traced to
    * its (cbuf_idx, offset) descriptor address and deduped into
    * tex_slots; handle_slot_* maps a handle def index to its slot
    * (-1 = none), split by kind because a def's role is fixed by
    * the src type that referenced it. */
   /* M5: ray queries (see emit_trace). Query state is keyed by
    * the ray-query deref's SSA index; at most LGPU_MAX_QUERIES
    * live query objects per shader. Group bases alternate 16/8
    * so two queries can be outstanding from one warp (the M5
    * async gate shape). */
   struct lgpu_query {
      bool present;
      unsigned deref_index;
      int as_slot;
      unsigned base;
      bool emitted;
      uint32_t flags, cull;
      nir_def *origin_def, *dir_def, *tmin_def, *tmax_def;
      LLVMValueRef summary[8];
      LLVMValueRef handle;
   } queries[8];
   unsigned nr_queries;
   unsigned query_pool;
   int as_slot_cbuf[LP_LGPU_MAX_AS_SLOTS];
   uint32_t as_slot_offset[LP_LGPU_MAX_AS_SLOTS];
   unsigned nr_as_slots;
   bool uses_ray_queries;
   bool global_addr_native_unsafe;

   bool *tex_handle_defs; /* [LGPU_MAX_DEFS] */
   bool uses_textures;
   struct lp_lgpu_tex_slot tex_slots[LP_LGPU_MAX_TEX_SLOTS];
   unsigned nr_tex_slots;
   int *handle_slot_img;   /* [LGPU_MAX_DEFS] */
   int *handle_slot_samp;  /* [LGPU_MAX_DEFS] */
   nir_def **dyn_idx_of;   /* [LGPU_MAX_DEFS] index def per dynamic
                            * handle def (gates item 4) */
   nir_def **dyn_idx2_of;  /* second index def when the chain
                            * carries two same-stride scaled terms
                            * (descriptor_heap binding_mapping:
                            * mapping index + indirect index);
                            * the tex use sums both */
   nir_def **dyn_byte_of;  /* unscaled byte-offset def when the
                            * chain carries one (descriptor_heap
                            * unaligned: scaledMappingStrides off,
                            * the mapping value is already a byte
                            * offset); the tex use adds byte/stride */
   uint32_t *dyn_bias_of;  /* [LGPU_MAX_DEFS] constant element
                            * bias per dynamic handle def, nonzero
                            * only for a canonical wide slot (see
                            * dyn_wide in lp_lgpu_nir.h); the tex
                            * use adds it to the index */

   /* S4 control flow: NIR block -> LLVM basic block map, stack
    * slots for SSA defs that cross block boundaries (and all phi
    * defs), phi edge stores keyed by predecessor block, and
    * setrecon sites computed by the structural prepass. */
   LLVMBasicBlockRef *block_bb;    /* [impl->num_blocks] */
   LLVMBasicBlockRef exit_bb;
   bool *def_slotted;              /* [LGPU_MAX_DEFS] */
   uint8_t *def_bit_size;          /* [LGPU_MAX_DEFS] compact slots */
   uint8_t *def_ncomp;             /* [LGPU_MAX_DEFS] */
   LLVMValueRef *def_slots;        /* [LGPU_MAX_DEFS * 4] i64 allocas */
   LLVMValueRef scratch_alloca;    /* per-lane scratch byte array
                                    * (mem_scratch), created lazily at
                                    * the first scratch access */
   LLVMValueRef tex_stage;         /* [24 x i32] Landing 3 tex staging
                                    * alloca, created lazily at the first
                                    * tex-class op (tex_stage_ptr) */
   /* M5: array registers. nir_lower_reg_intrinsics_to_ssa lowers
    * only scalar registers (num_array_elems == 0); array registers
    * (the BVH build kernels' local arrays, indexed dynamically)
    * survive to the walk and are demoted here to frame arrays of
    * i64 slots, one per (element, component). Indexed by the
    * decl_reg def's index. */
   struct lgpu_reg {
      LLVMValueRef base;   /* [elems * comps] i64 array alloca */
      unsigned elems, comps, bit_size;
      bool present;
   } *regs;                 /* [LGPU_MAX_DEFS] */
   int *def_block;                 /* [LGPU_MAX_DEFS] block index or -1 */
   struct lgpu_phi_edge {
      nir_block *pred;
      nir_def *phi;
      nir_def *src;
   } *phi_edges;
   unsigned nr_phi_edges, cap_phi_edges;
   struct lgpu_recon_site {
      nir_if *if_node;
      nir_block *target;         /**< merge reconvergence block */
      nir_block *break_target;   /**< loop exit (in-loop ifs) */
      nir_block *continue_target;/**< loop continue point (in-loop ifs) */
      unsigned label;
      unsigned break_label;
      unsigned continue_label;
   } *recon_sites;
   unsigned nr_recon_sites, cap_recon_sites;
   unsigned next_label;
   nir_block *cur_block;
   nir_block *end_block;           /* impl end block (= exit) */
   bool cur_terminated;

   /* Reduce lowering: nesting depth inside divergent nir_if arms
    * and loop bodies (see xlate_group_fold). */
   unsigned divergent_depth;
   /* Loop nesting depth alone (emit_loop): the FS
    * read_first_invocation step-cost bound reads it. */
   unsigned loop_depth;
   bool have_divergence;
   /* FS helper-free launch bound (lgpu_fs_helper_free_scan). */
   bool fs_helper_free;
   /* The clone carried a collapsed nested RFI loop: the program
    * is in the admission class the step-cost gate declined, so
    * the cost-form passes scoped to that class (LICM of the
    * loop-invariant access, mem2reg of the cross-block slots)
    * apply. Programs outside the class keep their exact form. */
   bool rfi_collapsed;

   /* FS color outputs collected from store_output, per
    * render-target slot (FRAG_RESULT_DATA0 + slot).  S5: the
    * producing def + component are recorded alongside, so the
    * exit-block epilogue can reload the value through def_comp_as
    * (a def used cross-block is slotted; reading the raw LLVM
    * value in the exit block would not dominate it when the store
    * sits under divergent control flow -- the S4 FS limitation
    * the fractal shader hits).  Slots 1..7 are the MRT outputs
    * (xlate B-OUT): the carriage below the translator -- the
    * rtwrite runtime RT index, the interpreter's rt_color[8],
    * the shim's per-RT rt_written-driven commit -- was already
    * general; only this collection was DATA0-only. */
   LLVMValueRef fs_color[LGPU_MAX_OUTPUTS][NIR_MAX_VEC_COMPONENTS];
   nir_def *fs_color_def[LGPU_MAX_OUTPUTS][NIR_MAX_VEC_COMPONENTS];
   unsigned fs_color_comp[LGPU_MAX_OUTPUTS][NIR_MAX_VEC_COMPONENTS];
   bool fs_color_written[LGPU_MAX_OUTPUTS];

   /* The fragment depth output (FRAG_RESULT_DEPTH), collected
    * like a color component and emitted as zwrite in the
    * epilogue; the shim's late depth test consumes the recorded
    * value in place of the interpolated z (xlate B-OUT). */
   LLVMValueRef fs_depth;
   nir_def *fs_depth_def;
   unsigned fs_depth_comp;
   bool fs_depth_written;

   /* The stencil output (FRAG_RESULT_STENCIL), collected like
    * the depth and emitted as stwrite in the epilogue; the shim's
    * late stencil test consumes the recorded value as the
    * reference for both faces (xlate B-OUT tail). */
   LLVMValueRef fs_stencil;
   nir_def *fs_stencil_def;
   unsigned fs_stencil_comp;
   bool fs_stencil_written;

   /* The dual-source second output: FRAG_RESULT_DATA0 at blend
    * index 1, collected exactly like fs_color and emitted as
    * rtwrite slot 1, where the FS shim's commit reads it as the
    * blend's second source (native: fs_out_color[1] under
    * dual_source_blend). */
   LLVMValueRef fs_color1[NIR_MAX_VEC_COMPONENTS];
   nir_def *fs_color1_def[NIR_MAX_VEC_COMPONENTS];
   unsigned fs_color1_comp[NIR_MAX_VEC_COMPONENTS];
   bool fs_color1_written;
};

static void
xlate_fail(struct lgpu_xlate *x, const char *reason)
{
   if (!x->fail) {
      x->fail = true;
      snprintf(x->fail_reason, sizeof(x->fail_reason), "%s", reason);
   }
}

static LLVMTypeRef
f32_type(struct lgpu_xlate *x)
{
   return LLVMFloatTypeInContext(x->ctx);
}

static LLVMTypeRef
f64_type(struct lgpu_xlate *x)
{
   return LLVMDoubleTypeInContext(x->ctx);
}

static LLVMTypeRef
int_type(struct lgpu_xlate *x, unsigned bit_size)
{
   return LLVMIntTypeInContext(x->ctx, bit_size);
}

static const char *
stage_name(const struct lgpu_xlate *x)
{
   return lgpu_stage_str(x->stage);
}

static bool
x_stage_workgroup(const struct lgpu_xlate *x)
{
   return lgpu_stage_workgroup(x->stage);
}

static bool
x_stage_record_graphics(const struct lgpu_xlate *x)
{
   return lgpu_stage_record_graphics(x->stage);
}

/* Convert a component value to the i64 bit pattern held in a stack
 * slot (floats bitcast, integers zero-extended from their LLVM
 * width; loads truncate back, so the round trip is exact). */
static LLVMValueRef
comp_to_bits(struct lgpu_xlate *x, LLVMValueRef v, unsigned bit_size,
             bool is_float)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   if (is_float) {
      LLVMValueRef bits = LLVMBuildBitCast(
         x->bld, v, bit_size == 64 ? i64 : int_type(x, 32), "");
      return bit_size == 64 ? bits : LLVMBuildZExt(x->bld, bits, i64, "");
   }
   const unsigned w = LLVMGetIntTypeWidth(LLVMTypeOf(v));
   if (w == 64)
      return v;
   if (w < 64)
      return LLVMBuildZExt(x->bld, v, i64, "");
   return LLVMBuildTrunc(x->bld, v, i64, "");
}

/* The i64 slot bits of a def's component (loading the slot when the
 * def is slotted), or NULL when the def is unknown. */
static LLVMValueRef
def_comp_bits(struct lgpu_xlate *x, nir_def *def, unsigned comp)
{
   if (!def || def->index >= LGPU_MAX_DEFS)
      return NULL;
   struct lgpu_def *d = &x->defs[def->index];
   if (!d->valid || comp >= d->ncomp || d->bit_size != def->bit_size)
      return NULL;
   if (x->def_slotted && x->def_slotted[def->index]) {
      LLVMValueRef slot =
         x->def_slots[def->index * NIR_MAX_VEC_COMPONENTS + comp];
      if (x->opt_compact_slots && def->bit_size <= 32) {
         LLVMValueRef v = LLVMBuildLoad2(
            x->bld, LLVMInt32TypeInContext(x->ctx), slot, "");
         return LLVMBuildZExt(x->bld, v,
                              LLVMInt64TypeInContext(x->ctx), "");
      }
      return LLVMBuildLoad2(
         x->bld, LLVMInt64TypeInContext(x->ctx), slot, "");
   }
   return comp_to_bits(x, d->comp[comp], d->bit_size, d->is_float);
}

/* Fetch a 16-bit def's component as f32 through LLVM half. The
 * def carries the raw f16 bit pattern in an i16 (loads and
 * constants record it that way), so bitcast the bits to half and
 * FPExt -- the idiom the f2f32 path in xlate_alu already uses. A
 * direct bitcast i16 -> float is size-mismatched: the backend
 * legalizes it through a stack temporary that stores 2 bytes and
 * loads 4, manufacturing undefined upper bits the source
 * semantics never had. */
static LLVMValueRef
def16_as_f32(struct lgpu_xlate *x, LLVMValueRef bits16)
{
   LLVMValueRef h = LLVMBuildBitCast(x->bld, bits16,
                                     LLVMHalfTypeInContext(x->ctx), "");
   return LLVMBuildFPExt(x->bld, h, f32_type(x), "");
}

/* Round an f32 value back to f16 and return the raw i16 bit
 * pattern: the storage form of every 16-bit float def (the
 * inverse of def16_as_f32). */
static LLVMValueRef
f32_to_f16_bits(struct lgpu_xlate *x, LLVMValueRef v)
{
   LLVMValueRef h = LLVMBuildFPTrunc(x->bld, v,
                                     LLVMHalfTypeInContext(x->ctx), "");
   return LLVMBuildBitCast(x->bld, h, int_type(x, 16), "");
}

/* A constant double operand folds to a ConstantFP in the IR, and
 * the RV32 backend loads those from a constant pool -- a
 * .rela.text the codegen must reject (the pool bytes are never
 * loaded by the interpreter). Route the bits through an empty
 * inline asm so the value is a runtime one by the time it is
 * bitcast back to double. (f32 constants are unaffected: the
 * backend materialises them in registers under the fpimm cost
 * the codegen sets.) */
static LLVMValueRef
fp64_unfold_const(struct lgpu_xlate *x, LLVMValueRef v)
{
   if (!LLVMIsConstant(v))
      return v;
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef bits = LLVMBuildBitCast(x->bld, v, i64, "");
   LLVMTypeRef asm_ty = LLVMFunctionType(i64, &i64, 1, false);
   const char *cons = "=r,0";
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, "", 0, cons,
                                           strlen(cons), true, false,
                                           LLVMInlineAsmDialectATT,
                                           false);
   LLVMValueRef r = LLVMBuildCall2(x->bld, asm_ty, asm_val, &bits, 1,
                                   "");
   return LLVMBuildBitCast(x->bld, r,
                           LLVMDoubleTypeInContext(x->ctx), "");
}

/* A double constant as a runtime value: a bare ConstantFP double
 * would be pooled by the backend (see fp64_unfold_const), so every
 * f64 constant the translator synthesises goes through here. */
static LLVMValueRef
f64_const(struct lgpu_xlate *x, double v)
{
   return fp64_unfold_const(x, LLVMConstReal(f64_type(x), v));
}

/* Fetch a def's component as the requested kind, bitcasting when the
 * producer's natural kind differs (same width only, else NULL). */
static LLVMValueRef
def_comp_as(struct lgpu_xlate *x, nir_def *def, unsigned comp, bool want_float)
{
   if (!def || def->index >= LGPU_MAX_DEFS)
      return NULL;
   struct lgpu_def *d = &x->defs[def->index];
   if (!d->valid || comp >= d->ncomp || d->bit_size != def->bit_size)
      return NULL;
   if (x->def_slotted && x->def_slotted[def->index]) {
      /* Cross-block value: reload the slot bits and convert to the
       * requested kind. A 1-bit def reloads as i32, matching the
       * width its producers store (comparisons zext to i32 here). */
      LLVMValueRef bits = def_comp_bits(x, def, comp);
      const unsigned w = def->bit_size == 1 ? 32 : def->bit_size;
      LLVMValueRef v = w == 64 ? bits
                               : LLVMBuildTrunc(x->bld, bits,
                                                int_type(x, w), "");
      if (!want_float)
         return v;
      if (def->bit_size == 16)
         return def16_as_f32(x, v);
      return LLVMBuildBitCast(
         x->bld, v,
         def->bit_size == 64 ? LLVMDoubleTypeInContext(x->ctx)
                             : f32_type(x), "");
   }
   LLVMValueRef v = d->comp[comp];
   if (d->is_float == want_float)
      return want_float && def->bit_size == 64
                ? fp64_unfold_const(x, v) : v;
   if (want_float && def->bit_size == 16)
      return def16_as_f32(x, v);
   LLVMTypeRef ty = want_float
                       ? (def->bit_size == 64
                             ? LLVMDoubleTypeInContext(x->ctx)
                             : f32_type(x))
                       : int_type(x, def->bit_size);
   LLVMValueRef r = LLVMBuildBitCast(x->bld, v, ty, "");
   return want_float && def->bit_size == 64
             ? fp64_unfold_const(x, r) : r;
}

static void
def_set(struct lgpu_xlate *x, nir_def *def, LLVMValueRef *comps,
        unsigned ncomp, bool is_float)
{
   if (!def || def->index >= LGPU_MAX_DEFS) {
      xlate_fail(x, "def index out of range");
      return;
   }
   struct lgpu_def *d = &x->defs[def->index];
   d->ncomp = ncomp;
   d->bit_size = def->bit_size;
   d->is_float = is_float;
   d->valid = true;
   for (unsigned i = 0; i < ncomp; i++)
      d->comp[i] = comps[i];
   if (x->def_slotted && x->def_slotted[def->index]) {
      for (unsigned i = 0; i < ncomp; i++) {
         LLVMValueRef bits = comp_to_bits(x, comps[i], def->bit_size,
                                          is_float);
         if (x->opt_compact_slots && def->bit_size <= 32)
            bits = LLVMBuildTrunc(x->bld, bits,
                                  LLVMInt32TypeInContext(x->ctx), "");
         LLVMBuildStore(x->bld, bits,
                        x->def_slots[def->index * NIR_MAX_VEC_COMPONENTS + i]);
      }
   }
}

/* ------------------------------------------------------------------ */
/* Xlgpu inline-asm emitters (encodings from lgpu_enc.h).             */
/* ------------------------------------------------------------------ */

static LLVMValueRef
emit_interp(struct lgpu_xlate *x, unsigned attr, unsigned mode)
{
   const uint32_t word =
      (LGPU_INTERP_FUNCT7 << 25) | (mode << 20) |
      ((attr & 0x1F) << 15) | (((attr >> 5) & 0x7) << 12) |
      (31 << 7) /* destination = t6 (x31) */ | LGPU_OP_CUSTOM1;
   char asm_text[96];
   snprintf(asm_text, sizeof(asm_text),
            ".word 0x%08x\n\tmv $0, t6", word);
   const char *constraints = "=r,~{x31}";
   LLVMTypeRef asm_ty = LLVMFunctionType(int_type(x, 32), NULL, 0, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, NULL, 0, "");
}

/* interp with an explicit sample index (xlate B-INTERPIDX): the
 * index is staged in t2 (x7) -- the fbfetch sample-index register,
 * and the register the ISA spec's INTERP_MODE_EXPLICIT carriage
 * names -- and the interp word carries AT_SAMPLE | EXPLICIT.  The
 * interpreter evaluates at the launch-published position of that
 * sample.  The result lands in t6 like every interp. */
static LLVMValueRef
emit_interp_samp(struct lgpu_xlate *x, unsigned attr, unsigned mode,
                 LLVMValueRef sample_idx)
{
   const uint32_t word =
      (LGPU_INTERP_FUNCT7 << 25) | (mode << 20) |
      ((attr & 0x1F) << 15) | (((attr >> 5) & 0x7) << 12) |
      (31 << 7) /* destination = t6 (x31) */ | LGPU_OP_CUSTOM1;
   char asm_text[128];
   snprintf(asm_text, sizeof(asm_text),
            "mv t2, $1\n\t.word 0x%08x\n\tmv $0, t6", word);
   const char *constraints = "=r,r,~{x7},~{x31}";
   LLVMTypeRef param_ty[1] = { int_type(x, 32) };
   LLVMTypeRef asm_ty = LLVMFunctionType(int_type(x, 32), param_ty, 1,
                                         false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[1] = { sample_idx };
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 1, "");
}

/* interp with an explicit offset (xlate B-INTERPIDX): the f32
 * offset pair's bits are staged in t4/t5 (x29/x30) -- the
 * shfl.idx-style staging registers under the t6 result -- and the
 * interp word carries EXPLICIT alone.  The interpreter displaces
 * the base point by the launch's center displacement, then the
 * staged offset. */
static LLVMValueRef
emit_interp_off(struct lgpu_xlate *x, unsigned attr, unsigned mode,
                LLVMValueRef offx_bits, LLVMValueRef offy_bits)
{
   const uint32_t word =
      (LGPU_INTERP_FUNCT7 << 25) | (mode << 20) |
      ((attr & 0x1F) << 15) | (((attr >> 5) & 0x7) << 12) |
      (31 << 7) /* destination = t6 (x31) */ | LGPU_OP_CUSTOM1;
   char asm_text[160];
   snprintf(asm_text, sizeof(asm_text),
            "mv t4, $1\n\tmv t5, $2\n\t.word 0x%08x\n\tmv $0, t6",
            word);
   const char *constraints = "=r,r,r,~{x29},~{x30},~{x31}";
   LLVMTypeRef param_ty[2] = { int_type(x, 32), int_type(x, 32) };
   LLVMTypeRef asm_ty = LLVMFunctionType(int_type(x, 32), param_ty, 2,
                                         false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[2] = { offx_bits, offy_bits };
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 2, "");
}

static void
emit_rtwrite(struct lgpu_xlate *x, LLVMValueRef rgba_bits[4],
             unsigned rt_index)
{
   const uint32_t word =
      (LGPU_GFXIO_FUNCT7 << 25) | (6 << 15) /* rs1 = t1 (x6) */ |
      (LGPU_RTWRITE_FUNCT3 << 12) | (28 << 7) /* group base = x28 */ |
      LGPU_OP_CUSTOM1;
   char asm_text[256];
   snprintf(asm_text, sizeof(asm_text),
            "mv t3, $0\n\tmv t4, $1\n\tmv t5, $2\n\t"
            "mv t6, $3\n\tmv t1, $4\n\t.word 0x%08x", word);
   LLVMTypeRef param_ty[5];
   for (unsigned i = 0; i < 5; i++)
      param_ty[i] = int_type(x, 32);
   LLVMTypeRef asm_ty =
      LLVMFunctionType(LLVMVoidTypeInContext(x->ctx), param_ty, 5, false);
   const char *constraints =
      "r,r,r,r,r,~{x28},~{x29},~{x30},~{x31},~{x6},~{memory}";
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[5];
   for (unsigned i = 0; i < 4; i++)
      args[i] = rgba_bits[i];
   args[4] = LLVMConstInt(int_type(x, 32), rt_index, false);
   LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 5, "");
}


/* zwrite (GFXIO funct3 = ZWRITE): the fragment-depth override
 * (gl_FragDepth).  The depth bits are staged in x28, the register
 * the word's rd-position field names; the interpreter records the
 * value per lane (depth_value / depth_written) and the FS shim's
 * late depth test consumes it in place of the interpolated z. */
static void
emit_zwrite(struct lgpu_xlate *x, LLVMValueRef depth_bits)
{
   const uint32_t word =
      (LGPU_GFXIO_FUNCT7 << 25) | (LGPU_ZWRITE_FUNCT3 << 12) |
      (28 << 7) /* depth register = x28 */ | LGPU_OP_CUSTOM1;
   char asm_text[128];
   snprintf(asm_text, sizeof(asm_text),
            "mv t3, $0\n\t.word 0x%08x", word);
   LLVMTypeRef param_ty[1] = { int_type(x, 32) };
   LLVMTypeRef asm_ty =
      LLVMFunctionType(LLVMVoidTypeInContext(x->ctx), param_ty, 1, false);
   const char *constraints = "r,~{x28},~{memory}";
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[1] = { depth_bits };
   LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 1, "");
}


/* stwrite (GFXIO funct3 = STWRITE; xlate B-OUT tail): the
 * shader-written stencil reference (gl_FragStencilRef).  The value
 * bits are staged in x28, the register the word's rd-position
 * field names, exactly as zwrite stages the depth; the
 * interpreter records the value per lane (stencil_value /
 * stencil_written) and the FS shim's late stencil test consumes
 * it as the reference for both faces. */
static void
emit_stwrite(struct lgpu_xlate *x, LLVMValueRef stencil_bits)
{
   const uint32_t word =
      (LGPU_GFXIO_FUNCT7 << 25) | (LGPU_STWRITE_FUNCT3 << 12) |
      (28 << 7) /* stencil register = x28 */ | LGPU_OP_CUSTOM1;
   char asm_text[128];
   snprintf(asm_text, sizeof(asm_text),
            "mv t3, $0\n\t.word 0x%08x", word);
   LLVMTypeRef param_ty[1] = { int_type(x, 32) };
   LLVMTypeRef asm_ty =
      LLVMFunctionType(LLVMVoidTypeInContext(x->ctx), param_ty, 1, false);
   const char *constraints = "r,~{x28},~{memory}";
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[1] = { stencil_bits };
   LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 1, "");
}


/* smaskwrite (GFXIO funct3 = SMASKWRITE; xlate B-OUT tail): one
 * word of the shader-written sample mask (gl_SampleMask).  The
 * mask word is staged in x28 (the word's rd-position field), the
 * word index in t1 (x6, the rs1 field) -- rtwrite's field usage.
 * Emitted at each gl_SampleMask store site in program order; the
 * interpreter records the words per lane and the FS shim ANDs
 * them into the commit coverage. */
static void
emit_smaskwrite(struct lgpu_xlate *x, LLVMValueRef word_idx,
                LLVMValueRef mask_bits)
{
   const uint32_t word =
      (LGPU_GFXIO_FUNCT7 << 25) | (6 << 15) /* rs1 = t1 (x6) */ |
      (LGPU_SMASKWRITE_FUNCT3 << 12) |
      (28 << 7) /* mask register = x28 */ | LGPU_OP_CUSTOM1;
   char asm_text[160];
   snprintf(asm_text, sizeof(asm_text),
            "mv t3, $0\n\tmv t1, $1\n\t.word 0x%08x", word);
   LLVMTypeRef param_ty[2] = { int_type(x, 32), int_type(x, 32) };
   LLVMTypeRef asm_ty =
      LLVMFunctionType(LLVMVoidTypeInContext(x->ctx), param_ty, 2, false);
   const char *constraints = "r,r,~{x28},~{x6},~{memory}";
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[2] = { mask_bits, word_idx };
   LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 2, "");
}


/* fbfetch (GFXIO funct3 = FBFETCH; gates item 5): the dedicated
 * framebuffer-fetch path. The selector (the subpass slot's
 * published fetch-entry handle) rides t1 (x6, the word's rs1
 * field), the sample index t2 (x7, rs2) -- the API's only selector
 * beside the attachment itself. The shader stages NO coordinates:
 * the executor services the request from its own launch state at
 * the fragment's position. The texel lands in the x28..x31 group
 * (the word's rd field) and is read back like rtwrite's group in
 * reverse / dquery's pair. */
static LLVMValueRef
emit_fbfetch(struct lgpu_xlate *x, LLVMValueRef sel_handle,
             LLVMValueRef sample_val)
{
   const uint32_t word =
      (LGPU_GFXIO_FUNCT7 << 25) | (7 << 20) /* rs2 = t2 (x7) */ |
      (6 << 15) /* rs1 = t1 (x6) */ |
      (LGPU_FBFETCH_FUNCT3 << 12) | (28 << 7) /* group base = x28 */ |
      LGPU_OP_CUSTOM1;
   char asm_text[256];
   snprintf(asm_text, sizeof(asm_text),
            "mv t1, $4\n\tmv t2, $5\n\t.word 0x%08x\n\t"
            "mv $0, t3\n\tmv $1, t4\n\tmv $2, t5\n\tmv $3, t6",
            word);
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef out_elem[4] = { i32, i32, i32, i32 };
   LLVMTypeRef ret_ty = LLVMStructTypeInContext(x->ctx, out_elem, 4,
                                                false);
   LLVMTypeRef param_ty[2] = { i32, i32 };
   LLVMTypeRef asm_ty = LLVMFunctionType(ret_ty, param_ty, 2, false);
   const char *constraints =
      "=r,=r,=r,=r,r,r,~{x6},~{x7},~{x28},~{x29},~{x30},~{x31},~{memory}";
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true,
                                           false,
                                           LLVMInlineAsmDialectATT,
                                           false);
   LLVMValueRef args[2] = { sel_handle, sample_val };
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 2, "");
}

/* kill (MASKCTL funct3 = KILL): the executing lanes become dead /
 * helper lanes -- side effects stop, data flow continues. */
static void
emit_kill(struct lgpu_xlate *x)
{
   const uint32_t word = (LGPU_MASKCTL_FUNCT7 << 25) |
                         (LGPU_KILL_FUNCT3 << 12) | LGPU_OP_CUSTOM0;
   char asm_text[48];
   snprintf(asm_text, sizeof(asm_text), ".word 0x%08x", word);
   const char *constraints = "~{memory}";
   LLVMTypeRef asm_ty =
      LLVMFunctionType(LLVMVoidTypeInContext(x->ctx), NULL, 0, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMBuildCall2(x->bld, asm_ty, asm_val, NULL, 0, "");
}

static void
emit_endpgm(struct lgpu_xlate *x)
{
   const uint32_t word = (LGPU_MASKCTL_FUNCT7 << 25) |
                         (LGPU_ENDPGM_FUNCT3 << 12) | LGPU_OP_CUSTOM0;
   char asm_text[48];
   snprintf(asm_text, sizeof(asm_text), ".word 0x%08x", word);
   const char *constraints = "~{memory}";
   LLVMTypeRef asm_ty =
      LLVMFunctionType(LLVMVoidTypeInContext(x->ctx), NULL, 0, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMBuildCall2(x->bld, asm_ty, asm_val, NULL, 0, "");
}

/* Tex (S3), Landing 2 bank operand model, Landing 3 staging
 * (docs/records/LGPU_SPR_RV32_Design.md section 2,
 * docs/spec/top/LGPU_SPR_Slot_Table.md): operands are staged
 * into SPR banks through the
 * mapped window and results read back the same way. The bank
 * assignment is the translator's convention: source bank 3
 * (and bank 4 when the slot layout crosses slot 7, flagged in
 * the tex word's aux source-second-bank bit), destination
 * bank 5 -- one spr.map to base 3 maps source, second source
 * and destination simultaneously (x8..x15 = bank 3,
 * x16..x23 = bank 4, x24..x31 = bank 5), and the home banks
 * 0..2 are never tex banks. The image handle rides in t1
 * (x6, named by the word's rs1 field); the sampler handle
 * rides in t2 (x7) -- pinned architecturally (grill item 3,
 * 2026-12-14). Slot layouts are the slot table's, built by
 * the callers. */
#define LGPU_SPR_SRC_BANK 3
#define LGPU_SPR_DST_BANK 5

/* Window position register names at base 3: position 0 backs
 * bank 3, position 1 bank 4, position 2 bank 5. */
static const char *const lgpu_spr_pos0[8] = {
   "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5"
};
static const char *const lgpu_spr_pos1[8] = {
   "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7"
};
static const char *const lgpu_spr_window[8] = {
   "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"
};

/* One spr window switch word (Landing 3): funct7 =
 * (aux<<5)|LGPU_SPRS_FUNCT5, rs1 field = target base bank,
 * funct3 / rs2 / rd = 0. */
static uint32_t
sprmap_word(unsigned base, bool wait, bool divergent)
{
   const unsigned aux = (wait ? LGPU_SPRS_AUX_WAIT : 0) |
                        (divergent ? LGPU_SPRS_AUX_DIVERGENT : 0);
   return ((((aux << 5) | LGPU_SPRS_FUNCT5) & 0x7F) << 25) |
          ((base & 0x1F) << 15) | LGPU_OP_CUSTOM1;
}

/* Clobber set of a switch: the switch rewrites the whole
 * window, so every window register is clobbered -- the
 * barrier that keeps LLVM values out of the window across a
 * mapping change. */
static const char lgpu_sprmap_clobbers[] =
   "~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},"
   "~{x16},~{x17},~{x18},~{x19},~{x20},~{x21},~{x22},~{x23},"
   "~{x24},~{x25},~{x26},~{x27},~{x28},~{x29},~{x30},~{x31},"
   "~{memory}";

/* One staging asm call: nout struct outputs (0 = void), nargs
 * i32 inputs. */
static LLVMValueRef
emit_tex_asm(struct lgpu_xlate *x, const char *asm_text,
             const char *constraints, LLVMValueRef *args,
             unsigned nargs, unsigned nout)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef out_elem[5] = { i32, i32, i32, i32, i32 };
   LLVMTypeRef ret_ty = nout
      ? LLVMStructTypeInContext(x->ctx, out_elem, nout, false)
      : LLVMVoidTypeInContext(x->ctx);
   LLVMTypeRef param_ty[18];
   for (unsigned i = 0; i < nargs; i++)
      param_ty[i] = i32;
   LLVMTypeRef asm_ty =
      LLVMFunctionType(ret_ty, param_ty, nargs, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text),
                                           constraints,
                                           strlen(constraints),
                                           true, false,
                                           LLVMInlineAsmDialectATT,
                                           false);
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, args, nargs, "");
}

/* Stage slots[0..nslots) into the source bank span starting at
 * LGPU_SPR_SRC_BANK, emit the tex-class word, and read back
 * nout destination slots from LGPU_SPR_DST_BANK (nout = 0 for
 * tex.store: no readback, and the word's rd field is 0 there --
 * the caller builds the word). outs[] receives the readback
 * values (slots 0..nout-1; slot 4, when requested, is the stex
 * residency code). The asm inputs are the slot values followed
 * by the image and sampler handles.
 *
 * Landing 3 staging form: ONE clobber-declared asm block does
 * the whole sequence -- spr.map to the source base, load the
 * slot values from the staging alloca into the window
 * positions, load the handles into t1/t2, the tex word,
 * spr.map.sync at the same base (the readback wait), store
 * the destination position back to the alloca, spr.map home.
 * The slot values and handles reach the block through the
 * per-function staging alloca (x->tex_stage: slots at words
 * 0..15, handles at 16/17, readback at 18..22), written by
 * ordinary LLVM stores before the block and read by ordinary
 * LLVM loads after it; the block's only register input is the
 * alloca address, allocated outside its full-window clobber
 * set.
 *
 * Why not move the values register-to-register across a
 * sequence of smaller blocks (the form this replaced)? Any
 * LLVM instruction materialized BETWEEN two blocks of the
 * sequence may use a window register as scratch, because to
 * the allocator a staged slot in a window register is a
 * clobbered, dead value. That is exactly what the first
 * Landing 3 build did wrong: in the min-lod texelFetch
 * shaders the image-handle reload between the staging block
 * and the tex block reused a0 -- bank 3's slot 2, holding the
 * staged lod -- and every fetch read lod 0 (8 CTS cases,
 * Pass->Fail, found in the Stage 6 differential; the L2
 * bisect and the executor-side traces are in the landing
 * record). A single block has no inter-block gap, and the
 * values cross it through memory, where the ~{memory}
 * clobber plus the block's side-effect flag keep the stores
 * and loads ordered around it. The single block also keeps
 * the ruled form literally: switch and use inside the same
 * clobber-declared asm block; the operand-exhaustion
 * objection to a single block applied to carrying the slot
 * values as register operands, which the alloca removes.
 * Switches emitted at nonzero divergent depth carry the
 * divergent marker for the elimination pass. */
static LLVMValueRef
tex_stage_ptr(struct lgpu_xlate *x, unsigned idx)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef arr = LLVMArrayType2(i32, 24);
   if (!x->tex_stage) {
      /* First tex-class op in this shader: create the staging
       * alloca, positioned in the entry block. Landing 3 created
       * it unconditionally in begin_block, which put a 96-byte
       * stack frame on EVERY shader, tex-free ones included;
       * a shader with no tex op carries no staging frame. */
      LLVMBasicBlockRef cur = LLVMGetInsertBlock(x->bld);
      LLVMBasicBlockRef entry = x->block_bb[0];
      LLVMValueRef term = LLVMGetBasicBlockTerminator(entry);
      /* Position before the entry block's terminator if it has
       * one: LLVMPositionBuilderAtEnd would append the alloca
       * AFTER a completed block's terminator -- invalid IR the
       * backend later dies on (seen on tex ops first reached
       * under control flow). */
      if (term)
         LLVMPositionBuilderBefore(x->bld, term);
      else
         LLVMPositionBuilderAtEnd(x->bld, entry);
      x->tex_stage = LLVMBuildArrayAlloca(
         x->bld, i32, LLVMConstInt(LLVMInt32TypeInContext(x->ctx),
                                   24, false), "");
      LLVMPositionBuilderAtEnd(x->bld, cur);
   }
   LLVMValueRef indices[2] = {
      LLVMConstInt(LLVMInt32TypeInContext(x->ctx), 0, false),
      LLVMConstInt(LLVMInt32TypeInContext(x->ctx), idx, false)
   };
   return LLVMBuildGEP2(x->bld, arr, x->tex_stage, indices, 2, "");
}

static void
emit_tex_bank(struct lgpu_xlate *x, uint32_t word,
              LLVMValueRef slots[16], unsigned nslots,
              LLVMValueRef img_handle, LLVMValueRef samp_handle,
              LLVMValueRef outs[5], unsigned nout)
{
   const bool divergent = x->divergent_depth != 0;
   LLVMTypeRef i32 = int_type(x, 32);
   char asm_text[2048];
   char constraints[640];
   int n = 0;

   for (unsigned j = 0; j < nslots; j++)
      LLVMBuildStore(x->bld, slots[j], tex_stage_ptr(x, j));
   LLVMBuildStore(x->bld, img_handle, tex_stage_ptr(x, 16));
   LLVMBuildStore(x->bld, samp_handle, tex_stage_ptr(x, 17));

   /* Switch to the staging triple (always-switch form). */
   n += snprintf(asm_text + n, sizeof(asm_text) - n,
                 ".word 0x%08x",
                 sprmap_word(LGPU_SPR_SRC_BANK, false, divergent));
   /* Load the staged slots into their window positions:
    * slots 0..7 to position 0 (bank 3), 8..15 to position 1
    * (bank 4). */
   for (unsigned j = 0; j < nslots; j++) {
      const char *reg = j < 8 ? lgpu_spr_pos0[j] : lgpu_spr_pos1[j - 8];
      n += snprintf(asm_text + n, sizeof(asm_text) - n,
                    "\n\tlw %s, %u($0)", reg, j * 4);
   }
   /* Handles: image in t1, sampler in t2 (grill item 3 pin). */
   n += snprintf(asm_text + n, sizeof(asm_text) - n,
                 "\n\tlw t1, 64($0)\n\tlw t2, 68($0)");
   /* The tex-class word. */
   n += snprintf(asm_text + n, sizeof(asm_text) - n,
                 "\n\t.word 0x%08x", word);
   /* Readback: spr.map.sync at the same base is the wait for
    * the destination bank (the successor of spr.ld.sync's
    * ordered read), then store the destination position to
    * the alloca's readback words. */
   if (nout) {
      n += snprintf(asm_text + n, sizeof(asm_text) - n,
                    "\n\t.word 0x%08x",
                    sprmap_word(LGPU_SPR_SRC_BANK, true, divergent));
      for (unsigned j = 0; j < nout; j++)
         n += snprintf(asm_text + n, sizeof(asm_text) - n,
                       "\n\tsw %s, %u($0)",
                       lgpu_spr_window[j < 4 ? j : 4], 72 + j * 4);
   }
   /* Switch back home: every staging sequence leaves the
    * mapping at base 0, the translator's standing invariant
    * for all other emission. */
   n += snprintf(asm_text + n, sizeof(asm_text) - n,
                 "\n\t.word 0x%08x", sprmap_word(0, false, divergent));
   if (n < 0 || (size_t)n >= sizeof(asm_text)) {
      xlate_fail(x, "tex asm overflow");
      return;
   }
   /* The block writes t1/t2 (the handle registers) as well as
    * the whole window: x6/x7 must be in the clobber set, or
    * the allocator may keep a live value in t1 across the
    * block -- or allocate the staging base itself to t2,
    * which the sampler load then destroys before the
    * readback stores use it as their base. */
   snprintf(constraints, sizeof(constraints), "r,~{x6},~{x7},%s",
            lgpu_sprmap_clobbers);
   LLVMValueRef base = LLVMBuildPtrToInt(x->bld, x->tex_stage, i32, "");
   emit_tex_asm(x, asm_text, constraints, &base, 1, 0);

   for (unsigned j = 0; j < nout; j++)
      outs[j] = LLVMBuildLoad2(x->bld, i32, tex_stage_ptr(x, 18 + j), "");
}

/* The tex word for the bank model: funct7 = (aux<<5)|tag with
 * aux carrying the source-second-bank flag when the layout
 * crosses slot 7 (never for gather, whose aux is the component
 * and whose implemented layouts fit one bank); rs1 = t1 (x6),
 * rs2 field = source bank, rd field = destination bank. */
static uint32_t
tex_bank_word(unsigned tag, unsigned funct3, unsigned aux,
              unsigned nslots, bool is_gather)
{
   unsigned f7aux = aux;
   if (!is_gather && nslots > 8)
      f7aux |= LGPU_TEX_AUX_SRC2;
   return ((((f7aux << 5) | tag) & 0x7F) << 25) |
          (LGPU_SPR_SRC_BANK << 20) | (6 << 15) |
          ((funct3 & 0x7) << 12) | (LGPU_SPR_DST_BANK << 7) |
          LGPU_OP_CUSTOM1;
}

static void
emit_tex(struct lgpu_xlate *x, unsigned funct3, unsigned aux,
         LLVMValueRef slots[16], unsigned nslots,
         LLVMValueRef img_handle, LLVMValueRef samp_handle,
         LLVMValueRef out_bits[4])
{
   const uint32_t word = tex_bank_word(LGPU_TEX_FUNCT5, funct3, aux,
                                       nslots,
                                       funct3 == LGPU_TEX_F3_GATHER);
   LLVMValueRef outs[5];
   emit_tex_bank(x, word, slots, nslots, img_handle, samp_handle,
                 outs, 4);
   for (unsigned i = 0; i < 4; i++)
      out_bits[i] = outs[i];
}

/* Sparse tex (stex group, pinned 2026-12-07): exactly emit_tex's
 * staging, but the word carries the LGPU_STEX_FUNCT5 group tag
 * and the residency code is read back from destination slot 4
 * into a fifth result. funct3/aux values are the tex-mirrored
 * ones the caller selected (the two groups' funct3 spaces agree
 * on the forms that have sparse variants). */
static void
emit_tex_sparse(struct lgpu_xlate *x, unsigned funct3, unsigned aux,
                LLVMValueRef slots[16], unsigned nslots,
                LLVMValueRef img_handle, LLVMValueRef samp_handle,
                LLVMValueRef out_bits[4], LLVMValueRef *residency_bits)
{
   const uint32_t word = tex_bank_word(LGPU_STEX_FUNCT5, funct3, aux,
                                       nslots,
                                       funct3 == LGPU_STEX_F3_GATHER);
   LLVMValueRef outs[5];
   emit_tex_bank(x, word, slots, nslots, img_handle, samp_handle,
                 outs, 5);
   for (unsigned i = 0; i < 4; i++)
      out_bits[i] = outs[i];
   *residency_bits = outs[4];
}

static LLVMValueRef param_handle(struct lgpu_xlate *x, unsigned qword);
static bool const_eval_u64(nir_def *def, unsigned depth, uint64_t *out);

/* Descriptor query (Landing 2): the dquery group (tag 0x08)
 * that replaced the tex group's SIZE form under ruling 7(c).
 * Stage the image handle in t1 (x6) and the integer lod in t3
 * (x28), emit the word with rd = t5 (x30), and move the result
 * pair out: for dquery.size the packed result (width |
 * height<<16 in the low word, depth | levels<<16 in the high
 * word), for dquery.levels / dquery.samples the single count in
 * the low word, for dquery.size32 (entrants L3) the single
 * aux-selected dimension at full 32-bit width in the low word.
 * The interpreter's dquery arm writes the pair at rd/rd+1 (the
 * translator stages rd = x30, so the pair is x30/x31; size32
 * writes rd only). Returns the {low, high} struct value. */
static LLVMValueRef
emit_dquery(struct lgpu_xlate *x, unsigned funct3, unsigned aux,
            LLVMValueRef lod_val, LLVMValueRef img_handle)
{
   const uint32_t word =
      ((((aux & 0x3) << 5) | LGPU_DQUERY_FUNCT5) << 25) |
      (28 << 20) /* rs2 = t3 (x28): the lod register */ |
      (6 << 15) /* rs1 = t1 (x6) */ |
      ((funct3 & 0x7) << 12) |
      (30 << 7) /* rd = t5 (x30); the result pair is x30/x31 */ |
      LGPU_OP_CUSTOM1;
   char asm_text[256];
   snprintf(asm_text, sizeof(asm_text),
            "mv t1, $2\n\tmv t3, $3\n\t.word 0x%08x\n\t"
            "mv $0, t5\n\tmv $1, t6", word);
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef out_elem[2] = { i32, i32 };
   LLVMTypeRef ret_ty = LLVMStructTypeInContext(x->ctx, out_elem, 2, false);
   LLVMTypeRef param_ty[2] = { i32, i32 };
   LLVMTypeRef asm_ty = LLVMFunctionType(ret_ty, param_ty, 2, false);
   const char *constraints =
      "=r,=r,r,r,~{x6},~{x28},~{x30},~{x31},~{memory}";
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[2] = { img_handle, lod_val };
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 2, "");
}


/* dquery.lodq (B-LODQ, 2026-12-22): textureQueryLod serviced
 * by gallivm itself (route (a) of the census): stage the
 * coordinates (slot-table order: spatial coords, array layer,
 * shadow comparator when present) into source bank 3 through
 * the tex staging alloca, the image handle in t1 (x6, the
 * word's rs1) and the sampler handle in t2 (x7, the tex
 * convention), emit the word with rs2 = source bank and
 * rd = t5 (x30), and store the result pair x30/x31 --
 * (clamped lod, computed lod) f32 bit patterns, the
 * lp_build_sample_common is_lodq texel_out[0]/[1] -- back
 * through the alloca before switching home, exactly as
 * emit_tex_bank reads its destination bank back. One
 * clobber-declared block, for the same reason. */
static void
emit_dquery_lodq(struct lgpu_xlate *x, LLVMValueRef slots[16],
                 unsigned nslots, LLVMValueRef img_handle,
                 LLVMValueRef samp_handle, LLVMValueRef out_bits[2])
{
   const bool divergent = x->divergent_depth != 0;
   LLVMTypeRef i32 = int_type(x, 32);
   const uint32_t word =
      (LGPU_DQUERY_FUNCT5 << 25) |
      (LGPU_SPR_SRC_BANK << 20) /* rs2 = source SPR bank */ |
      (6 << 15) /* rs1 = t1 (x6) */ |
      (LGPU_DQUERY_F3_LODQ << 12) |
      (30 << 7) /* rd = t5 (x30); the result pair is x30/x31 */ |
      LGPU_OP_CUSTOM1;
   char asm_text[1024];
   char constraints[640];
   int n = 0;
   for (unsigned j = 0; j < nslots; j++)
      LLVMBuildStore(x->bld, slots[j], tex_stage_ptr(x, j));
   LLVMBuildStore(x->bld, img_handle, tex_stage_ptr(x, 16));
   LLVMBuildStore(x->bld, samp_handle, tex_stage_ptr(x, 17));
   n += snprintf(asm_text + n, sizeof(asm_text) - n,
                 ".word 0x%08x",
                 sprmap_word(LGPU_SPR_SRC_BANK, false, divergent));
   for (unsigned j = 0; j < nslots; j++)
      n += snprintf(asm_text + n, sizeof(asm_text) - n,
                    "\n\tlw %s, %u($0)", lgpu_spr_pos0[j], j * 4);
   n += snprintf(asm_text + n, sizeof(asm_text) - n,
                 "\n\tlw t1, 64($0)\n\tlw t2, 68($0)");
   n += snprintf(asm_text + n, sizeof(asm_text) - n,
                 "\n\t.word 0x%08x", word);
   n += snprintf(asm_text + n, sizeof(asm_text) - n,
                 "\n\tsw t5, 72($0)\n\tsw t6, 76($0)");
   n += snprintf(asm_text + n, sizeof(asm_text) - n,
                 "\n\t.word 0x%08x", sprmap_word(0, false, divergent));
   if (n < 0 || (size_t)n >= sizeof(asm_text)) {
      xlate_fail(x, "tex asm overflow");
      return;
   }
   snprintf(constraints, sizeof(constraints), "r,~{x6},~{x7},%s",
            lgpu_sprmap_clobbers);
   LLVMValueRef base = LLVMBuildPtrToInt(x->bld, x->tex_stage, i32, "");
   emit_tex_asm(x, asm_text, constraints, &base, 1, 0);
   for (unsigned j = 0; j < 2; j++)
      out_bits[j] = LLVMBuildLoad2(x->bld, i32,
                                   tex_stage_ptr(x, 18 + j), "");
}

/* One dimension of a size query at full 32-bit width
 * (dquery.size32, entrants L3): the packed dquery.size fields
 * truncate a dimension past 65535 -- a 1 MiB texel buffer has
 * 262144 texels, which the 16-bit field reads as 0 -- so every
 * size consumer asks per component instead. Component order is
 * the packed form's field order: 0 width, 1 height, 2 depth,
 * 3 levels. */
static LLVMValueRef
tex_size32_comp(struct lgpu_xlate *x, LLVMValueRef lod,
                LLVMValueRef img_handle, unsigned c)
{
   LLVMValueRef r = emit_dquery(x, LGPU_DQUERY_F3_SIZE32, c, lod,
                                img_handle);
   return LLVMBuildExtractValue(x->bld, r, 0, "");
}

/* ------------------------------------------------------------------ */
/* Ray queries (M5, E-M5-1). rq_initialize records its operands    */
/* (traced like tex handles); the first rq_proceed of a query      */
/* emits ONE trace.query send (custom-1 funct7 0x7F) and captures  */
/* the 8-word hit summary out of the f-register group into SSA;    */
/* rq_load reads the summary (or, for the instance-node getters,   */
/* loads through the summary's node offset). Only the opaque       */
/* one-shot subset is supported: the initialize flags must be a    */
/* compile-time constant carrying Opaque, which makes every hit    */
/* commit in the RT block (force_opaque), so the proceed loop      */
/* terminates after one send and candidate flows never arise.      */
/* ------------------------------------------------------------------ */

static const char *const lgpu_trace_group_regs[2][8] = {
   { "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7" }, /* base 16 */
   { "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5" }, /* base 8 */
};

static int
as_slot_for(struct lgpu_xlate *x, unsigned cbuf, uint32_t offset)
{
   for (unsigned i = 0; i < x->nr_as_slots; i++)
      if (x->as_slot_cbuf[i] == (int)cbuf && x->as_slot_offset[i] == offset)
         return (int)i;
   if (x->nr_as_slots >= LP_LGPU_MAX_AS_SLOTS)
      return -1;
   const unsigned i = x->nr_as_slots++;
   x->as_slot_cbuf[i] = (int)cbuf;
   x->as_slot_offset[i] = offset;
   return (int)i;
}

static struct lgpu_query *
query_for(struct lgpu_xlate *x, unsigned deref_index, bool create)
{
   for (unsigned i = 0; i < x->nr_queries; i++)
      if (x->queries[i].present &&
          x->queries[i].deref_index == deref_index)
         return &x->queries[i];
   if (!create || x->nr_queries >= 8)
      return NULL;
   struct lgpu_query *q = &x->queries[x->nr_queries++];
   memset(q, 0, sizeof(*q));
   q->present = true;
   q->deref_index = deref_index;
   q->as_slot = -1;
   return q;
}

static void
emit_trace(struct lgpu_xlate *x, struct lgpu_query *q)
{
   const unsigned base = q->base;
   const unsigned gi = base == 16 ? 0 : 1;
   const uint32_t word = (LGPU_TRACE_FUNCT7 << 25) |
                         (30 << 20) /* rs2 = t5 (packed flags/cull) */ |
                         (29 << 15) /* rs1 = t4 (TLAS handle) */ |
                         (LGPU_TRACE_F3_QUERY << 12) |
                         (base << 7) /* rd field = group base */ |
                         LGPU_OP_CUSTOM1;
   LLVMValueRef in_bits[8];
   for (unsigned c = 0; c < 3; c++) {
      in_bits[c] = def_comp_as(x, q->origin_def, c, true);
      in_bits[3 + c] = def_comp_as(x, q->dir_def, c, true);
   }
   in_bits[6] = def_comp_as(x, q->tmin_def, 0, true);
   in_bits[7] = def_comp_as(x, q->tmax_def, 0, true);
   for (unsigned i = 0; i < 8; i++) {
      if (!in_bits[i]) {
         xlate_fail(x, "trace operand missing");
         return;
      }
      in_bits[i] = LLVMBuildBitCast(x->bld, in_bits[i], int_type(x, 32), "");
   }
   LLVMValueRef handle =
      param_handle(x, LGPU_PARAM_FIRST_HANDLE_W + (unsigned)q->as_slot);
   LLVMValueRef packed = LLVMConstInt(
      int_type(x, 32),
      (uint32_t)q->flags | ((uint32_t)q->cull << 16), false);
   q->handle = handle;

   char asm_text[1024];
   int n = snprintf(asm_text, sizeof(asm_text),
                    "mv %s, $8\n\tmv %s, $9\n\tmv %s, $10\n\t"
                    "mv %s, $11\n\tmv %s, $12\n\tmv %s, $13\n\t"
                    "mv %s, $14\n\tmv %s, $15\n\t"
                    "mv t4, $16\n\tmv t5, $17\n\t.word 0x%08x\n\t"
                    "mv $0, %s\n\tmv $1, %s\n\tmv $2, %s\n\t"
                    "mv $3, %s\n\tmv $4, %s\n\tmv $5, %s\n\t"
                    "mv $6, %s\n\tmv $7, %s",
                    lgpu_trace_group_regs[gi][0], lgpu_trace_group_regs[gi][1],
                    lgpu_trace_group_regs[gi][2], lgpu_trace_group_regs[gi][3],
                    lgpu_trace_group_regs[gi][4], lgpu_trace_group_regs[gi][5],
                    lgpu_trace_group_regs[gi][6], lgpu_trace_group_regs[gi][7],
                    word,
                    lgpu_trace_group_regs[gi][0], lgpu_trace_group_regs[gi][1],
                    lgpu_trace_group_regs[gi][2], lgpu_trace_group_regs[gi][3],
                    lgpu_trace_group_regs[gi][4], lgpu_trace_group_regs[gi][5],
                    lgpu_trace_group_regs[gi][6], lgpu_trace_group_regs[gi][7]);
   if (n < 0 || (size_t)n >= sizeof(asm_text)) {
      xlate_fail(x, "trace asm overflow");
      return;
   }
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef out_elem[8] = { i32, i32, i32, i32, i32, i32, i32, i32 };
   LLVMTypeRef ret_ty = LLVMStructTypeInContext(x->ctx, out_elem, 8, false);
   LLVMTypeRef param_ty[10] = { i32, i32, i32, i32, i32, i32,
                                i32, i32, i32, i32 };
   LLVMTypeRef asm_ty = LLVMFunctionType(ret_ty, param_ty, 10, false);
   char constraints[256];
   snprintf(constraints, sizeof(constraints),
            "=r,=r,=r,=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,"
            "~{%s},~{%s},~{%s},~{%s},~{%s},~{%s},~{%s},~{%s},"
            "~{x29},~{x30},~{memory}",
            lgpu_trace_group_regs[gi][0], lgpu_trace_group_regs[gi][1],
            lgpu_trace_group_regs[gi][2], lgpu_trace_group_regs[gi][3],
            lgpu_trace_group_regs[gi][4], lgpu_trace_group_regs[gi][5],
            lgpu_trace_group_regs[gi][6], lgpu_trace_group_regs[gi][7]);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[10];
   for (unsigned i = 0; i < 8; i++)
      args[i] = in_bits[i];
   args[8] = handle;
   args[9] = packed;
   LLVMValueRef call = LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 10, "");
   for (unsigned i = 0; i < 8; i++)
      q->summary[i] = LLVMBuildExtractValue(x->bld, call, i, "");
   q->emitted = true;
   x->uses_ray_queries = true;
}

/* Load one f32/u32 field of the query's committed instance node:
 * address = TLAS handle + summary node offset + byte offset. */
static LLVMValueRef
rq_node_load(struct lgpu_xlate *x, struct lgpu_query *q, uint32_t byte_off,
             bool is_float)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef addr = LLVMBuildAdd(
      x->bld, q->handle,
      LLVMBuildAdd(x->bld, q->summary[7],
                   LLVMConstInt(i32, byte_off, false), ""), "");
   LLVMValueRef ptr = LLVMBuildIntToPtr(x->bld, addr,
                                        LLVMPointerType(i32, 0), "");
   LLVMValueRef v = LLVMBuildLoad2(x->bld, i32, ptr, "");
   LLVMSetAlignment(v, 4);
   return is_float ? LLVMBuildBitCast(x->bld, v, f32_type(x), "") : v;
}

static LLVMValueRef
param_handle(struct lgpu_xlate *x, unsigned w)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef addr = LLVMBuildAdd(x->bld, x->arg[0],
                                    LLVMConstInt(i32, w * 4, false), "");
   LLVMValueRef ptr = LLVMBuildIntToPtr(x->bld, addr,
                                        LLVMPointerType(i32, 0), "");
   LLVMValueRef v = LLVMBuildLoad2(x->bld, i32, ptr, "");
   LLVMSetAlignment(v, 4);
   return v;
}

/* A bare Xlgpu word with memory side effects (bar.wg, fence.*). */
static void
emit_word_asm(struct lgpu_xlate *x, uint32_t word)
{
   char asm_text[48];
   snprintf(asm_text, sizeof(asm_text), ".word 0x%08x", word);
   const char *constraints = "~{memory}";
   LLVMTypeRef asm_ty =
      LLVMFunctionType(LLVMVoidTypeInContext(x->ctx), NULL, 0, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMBuildCall2(x->bld, asm_ty, asm_val, NULL, 0, "");
}

static void
emit_barwg(struct lgpu_xlate *x)
{
   emit_word_asm(x, (LGPU_SYNC_FUNCT7 << 25) | (LGPU_BARWG_FUNCT3 << 12) |
                    LGPU_OP_CUSTOM0);
}

static void
emit_fence(struct lgpu_xlate *x, uint32_t funct7, uint32_t scope)
{
   emit_word_asm(x, (funct7 << 25) | (scope << 12) | LGPU_OP_CUSTOM0);
}

/* csrr staged through t6 (x31), like the other register-named ops:
 * the encoding is a literal .word (csrrs rd=t6, csr, x0), so no
 * assembler CSR-name support is needed. Returns the i32 value. */
static LLVMValueRef
emit_csrr(struct lgpu_xlate *x, uint32_t csr)
{
   const uint32_t word = (csr << 20) | (2 << 12) | (31 << 7) | 0x73;
   char asm_text[96];
   snprintf(asm_text, sizeof(asm_text), ".word 0x%08x\n\tmv $0, t6", word);
   const char *constraints = "=r,~{x31}";
   LLVMTypeRef asm_ty = LLVMFunctionType(int_type(x, 32), NULL, 0, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, NULL, 0, "");
}

/* Ballot (M5, E-M5-3): stage the predicate in t4, emit the ballot
 * word (rd = t5), move the warp mask out. The caller relativizes
 * the mask to the subgroup. */
static LLVMValueRef
emit_ballot(struct lgpu_xlate *x, LLVMValueRef pred_i32)
{
   const uint32_t word = (LGPU_MASK_FUNCT7 << 25) | (29 << 15) |
                         (LGPU_MASK_F3_BALLOT << 12) | (30 << 7) |
                         LGPU_OP_CUSTOM0;
   char asm_text[96];
   snprintf(asm_text, sizeof(asm_text),
            "mv t4, $1\n\t.word 0x%08x\n\tmv $0, t5", word);
   const char *constraints = "=r,r,~{x29},~{x30},~{memory}";
   LLVMTypeRef param_ty[1] = { int_type(x, 32) };
   LLVMTypeRef asm_ty = LLVMFunctionType(int_type(x, 32), param_ty, 1, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[1] = { pred_i32 };
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 1, "");
}

/* groupmask (pinned 2026-12-25): snapshot the subgroup
 * participant mask (rd = t5; the interpreter ignores rs1 for
 * this form) -- the innermost setrecon region's exec mask minus
 * dead/helper and exited lanes, expanding through compiler-
 * created (unarmed) divergence.  The subgroup lowerings below
 * use it to decide which lanes participate, mirroring gallivm's
 * group_op_mask_vec (coverage mask AND exec mask); the raw
 * activemask carries neither the helper exclusion nor the
 * deferred-lane inclusion, so no lowering reads it. */
static LLVMValueRef
emit_groupmask(struct lgpu_xlate *x)
{
   const uint32_t word = (LGPU_MASK_FUNCT7 << 25) |
                         (LGPU_MASK_F3_GROUPMASK << 12) | (30 << 7) |
                         LGPU_OP_CUSTOM0;
   char asm_text[96];
   snprintf(asm_text, sizeof(asm_text), ".word 0x%08x\n\tmv $0, t5",
            word);
   const char *constraints = "=r,~{x30},~{memory}";
   LLVMTypeRef asm_ty = LLVMFunctionType(int_type(x, 32), NULL, 0, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, NULL, 0, "");
}

/* shfl.idx (M5, E-M5-3): value bits in t4 (x-form), absolute
 * source lane in t5, result via t6. Under the RV32 pivot the
 * interpreter reads the value from the x register named by rs1
 * regardless of the F3 class bit, so float values ride the x-form
 * on their bit pattern; 64-bit values shuffle as two 32-bit
 * halves with the same source lane (a pure lane select, so the
 * split is exact) -- see the shuffle intrinsic cases. */
static LLVMValueRef
emit_shfl_idx(struct lgpu_xlate *x, LLVMValueRef value, LLVMValueRef lane_i32)
{
   const uint32_t word = (LGPU_SHFL_IDX_FUNCT7 << 25) | (30 << 20) |
                         (29 << 15) | (LGPU_SHFL_F3_X << 12) |
                         (31 << 7) | LGPU_OP_CUSTOM0;
   char asm_text[160];
   snprintf(asm_text, sizeof(asm_text),
            "mv t4, $1\n\tmv t5, $2\n\t.word 0x%08x\n\tmv $0, t6",
            word);
   const char *constraints = "=r,r,r,~{x29},~{x30},~{x31},~{memory}";
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef param_ty[2] = { i32, i32 };
   LLVMTypeRef asm_ty = LLVMFunctionType(i32, param_ty, 2, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[2] = { value, lane_i32 };
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 2, "");
}

/* ------------------------------------------------------------------ */
/* S5: LLVM intrinsic helpers + the SFU emitter. The intrinsics used  */
/* here (fma, minnum, maxnum, sqrt, round) all lower to pure RISC-V  */
/* instruction sequences on this target (verified with llc against  */
/* the deps LLVM 20.1.8: fma -> fmadd.s, minnum -> fmin.s, sqrt ->    */
/* fsqrt.s, round -> a magic-constant + fcvt RMM sequence), so no    */
/* libcall relocation ever reaches .text.                            */
/* ------------------------------------------------------------------ */

static bool src_is_float(struct lgpu_xlate *x, nir_alu_src *src);

static LLVMValueRef
intrinsic_decl(struct lgpu_xlate *x, const char *name, LLVMTypeRef *types,
               unsigned ntypes)
{
   const unsigned id = LLVMLookupIntrinsicID(name, strlen(name));
   if (!id)
      return NULL;
   return LLVMGetIntrinsicDeclaration(x->mod, id, types, ntypes);
}

static LLVMValueRef
emit_fma(struct lgpu_xlate *x, LLVMValueRef a, LLVMValueRef b,
         LLVMValueRef c)
{
/* Width from the operand: llvm.fma.f32 -> fmadd.s, llvm.fma.f64
    * -> fmadd.d, both single native instructions on this target. */
   LLVMTypeRef ty = LLVMTypeOf(a);
   LLVMValueRef fn = intrinsic_decl(x, "llvm.fma", &ty, 1);
   LLVMTypeRef pty[3] = { ty, ty, ty };
   LLVMValueRef args[3] = { a, b, c };
   return LLVMBuildCall2(x->bld, LLVMFunctionType(ty, pty, 3, false), fn,
                         args, 3, "");
}

static LLVMValueRef emit_blend_int(struct lgpu_xlate *x,
                                   LLVMValueRef cond, LLVMValueRef a,
                                   LLVMValueRef b);

static LLVMValueRef
emit_minmax(struct lgpu_xlate *x, bool is_min, LLVMValueRef a,
            LLVMValueRef b)
{
   /* llvm.minnum/maxnum lower to fmin.s/fmax.s (fmin.d/fmax.d at
    * f64), whose semantics are exactly NIR fmin/fmax and RISC-V:
    * a NaN operand yields the other operand, both NaN yields the
    * canonical NaN, and min(+0,-0) = -0 / max(+0,-0) = +0. The
    * interpreter's fmin_s / fmax_s implement the same rules
    * (verified in S5); the f64 form is spelled out below. */
   LLVMTypeRef ty = LLVMTypeOf(a);
   if (ty == f64_type(x)) {
      /* llvm.minnum.f64 lowers to a libm call on this target
       * (the .rela.text codegen refusal), so spell the fmin.d /
       * fmax.d semantics branchlessly on the bit patterns: the
       * ordered compare picks the winner, an equal-zero pair
       * picks -0 for min and +0 for max, a NaN operand yields
       * the other operand, and both NaN yields the canonical
       * NaN. */
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      a = fp64_unfold_const(x, a);
      b = fp64_unfold_const(x, b);
      LLVMValueRef ab = LLVMBuildBitCast(x->bld, a, i64, "");
      LLVMValueRef bb = LLVMBuildBitCast(x->bld, b, i64, "");
      LLVMValueRef pick_a = LLVMBuildFCmp(
         x->bld, is_min ? LLVMRealOLT : LLVMRealOGT, a, b, "");
      LLVMValueRef r = emit_blend_int(x, pick_a, ab, bb);
      LLVMValueRef zero_eq = LLVMBuildAnd(
         x->bld, LLVMBuildFCmp(x->bld, LLVMRealOEQ, a, b, ""),
         LLVMBuildFCmp(
            x->bld, LLVMRealOEQ, a,
            LLVMBuildBitCast(x->bld, LLVMConstInt(i64, 0, false), ty,
                             ""), ""), "");
      LLVMValueRef zero_bits = is_min
         ? LLVMBuildOr(x->bld, ab, bb, "")
         : LLVMBuildAnd(x->bld, ab, bb, "");
      r = emit_blend_int(x, zero_eq, zero_bits, r);
      LLVMValueRef a_nan = LLVMBuildFCmp(x->bld, LLVMRealUNO, a, a, "");
      LLVMValueRef b_nan = LLVMBuildFCmp(x->bld, LLVMRealUNO, b, b, "");
      r = emit_blend_int(x, a_nan, bb, r);
      r = emit_blend_int(x, b_nan, ab, r);
      r = emit_blend_int(
         x, LLVMBuildAnd(x->bld, a_nan, b_nan, ""),
         LLVMConstInt(i64, 0x7ff8000000000000ull, false), r);
      return LLVMBuildBitCast(x->bld, r, ty, "");
   }
   LLVMValueRef fn = intrinsic_decl(x, is_min ? "llvm.minnum" : "llvm.maxnum",
                                    &ty, 1);
   LLVMTypeRef pty[2] = { ty, ty };
   LLVMValueRef args[2] = { a, b };
   return LLVMBuildCall2(x->bld, LLVMFunctionType(ty, pty, 2, false), fn,
                         args, 2, "");
}

/* Branchless per-lane select on integer values of one width:
 * (a & m) | (b & ~m) with m = -(cond ? 1 : 0).  Used wherever a
 * data select would otherwise reach the RISC-V backend, which
 * lowers scalar selects to divergent branches -- and the
 * interpreter defers one side of backend-created branches,
 * corrupting later cross-lane operations (see nir_op_bcsel). */
static LLVMValueRef
emit_blend_int(struct lgpu_xlate *x, LLVMValueRef cond,
               LLVMValueRef a, LLVMValueRef b)
{
   LLVMTypeRef ty = LLVMTypeOf(a);
   LLVMValueRef m = LLVMBuildNeg(
      x->bld, LLVMBuildZExt(x->bld, cond, ty, ""), "");
   return LLVMBuildOr(
      x->bld, LLVMBuildAnd(x->bld, a, m, ""),
      LLVMBuildAnd(x->bld, b, LLVMBuildNot(x->bld, m, ""), ""), "");
}

static LLVMValueRef
emit_sqrt(struct lgpu_xlate *x, LLVMValueRef a)
{
   /* llvm.sqrt.f32 -> fsqrt.s, llvm.sqrt.f64 -> fsqrt.d. */
   LLVMTypeRef ty = LLVMTypeOf(a);
   LLVMValueRef fn = intrinsic_decl(x, "llvm.sqrt", &ty, 1);
   return LLVMBuildCall2(x->bld, LLVMFunctionType(ty, &ty, 1, false), fn,
                         &a, 1, "");
}

static LLVMValueRef
emit_round32(struct lgpu_xlate *x, LLVMValueRef a)
{
   LLVMTypeRef ty = f32_type(x);
   LLVMValueRef fn = intrinsic_decl(x, "llvm.round", &ty, 1);
   return LLVMBuildCall2(x->bld, LLVMFunctionType(ty, &ty, 1, false), fn,
                         &a, 1, "");
}

/* One SFU instruction (custom-0, funct7 = op): stage the source in
 * t6 (x31), emit the word with rs1 = rd = t6, move the result
 * back out -- the same staging pattern as emit_interp. */
static LLVMValueRef
emit_sfu(struct lgpu_xlate *x, unsigned funct7, LLVMValueRef src)
{
   const uint32_t word = (funct7 << 25) | (31 << 15) /* rs1 = t6 */ |
                         (31 << 7) /* rd = t6 */ | LGPU_OP_CUSTOM0;
   char asm_text[96];
   snprintf(asm_text, sizeof(asm_text),
            "mv t6, $1\n\t.word 0x%08x\n\tmv $0, t6", word);
   const char *constraints = "=r,r,~{x31}";
   LLVMTypeRef asm_ty = LLVMFunctionType(int_type(x, 32),
                                         (LLVMTypeRef[]){ int_type(x, 32) },
                                         1, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef bits = LLVMBuildBitCast(x->bld, src, int_type(x, 32), "");
   LLVMValueRef call = LLVMBuildCall2(x->bld, asm_ty, asm_val, &bits, 1, "");
   return LLVMBuildBitCast(x->bld, call, f32_type(x), "");
}

/* An f32 constant from its exact bit pattern. */
static LLVMValueRef
f32_const_bits(struct lgpu_xlate *x, uint32_t bits)
{
   return LLVMBuildBitCast(
      x->bld, LLVMConstInt(int_type(x, 32), bits, false), f32_type(x), "");
}

/* Range reduction for fsin/fcos (S5): the SFU hardware domain is
 * [-pi, pi], so reduce x by kf = round(x / (2pi)) with the two-term
 * Cody-Waite split 2pi ~= C1 + C2:
 *   C0 = f32(1/(2pi)) = 0.15915493667125702  (bits 0x3E22F983)
 *   C1 = f32(2pi)     = 6.2831854820251465   (bits 0x40C90FDB)
 *   C2 = f32(2pi - C1) = -1.7484555314695172e-07 (bits 0xB43BBD2E)
 * r = fmaf(-kf, C1, x); r = fmaf(-kf, C2, r). For |x| <= pi the
 * product x*C0 rounds to at most 0.5 in magnitude and the only
 * nonzero kf case is the hairline at |x| = f32(pi) itself, where
 * r lands within ~2e-7 of -+pi -- inside the SFU domain and within
 * its error class; for all smaller |x|, kf = 0 and the reduction is
 * an exact identity (both fmaf steps add -0). The fractal shader
 * feeds |args| up to 8*pi (kf up to 4), where the residual 2pi
 * representation error contributes < 1e-7 rad. */
static LLVMValueRef
emit_trig_reduce(struct lgpu_xlate *x, LLVMValueRef a)
{
   LLVMValueRef kf = emit_round32(
      x, LLVMBuildFMul(x->bld, a, f32_const_bits(x, 0x3E22F983u), ""));
   LLVMValueRef r = emit_fma(x, LLVMBuildFNeg(x->bld, kf, ""),
                               f32_const_bits(x, 0x40C90FDBU), a);
   r = emit_fma(x, LLVMBuildFNeg(x->bld, kf, ""),
                  f32_const_bits(x, 0xB43BBD2Eu), r);
   return r;
}

/* |a| via the integer bit mask (the nir_op_fabs expansion). */
static LLVMValueRef
emit_fabs32(struct lgpu_xlate *x, LLVMValueRef a)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef bits = LLVMBuildBitCast(x->bld, a, i32, "");
   bits = LLVMBuildAnd(x->bld, bits,
                       LLVMConstInt(i32, 0x7FFFFFFFu, false), "");
   return LLVMBuildBitCast(x->bld, bits, f32_type(x), "");
}

/* |a| via the integer bit mask at 64 bits (nir_op_fabs at f64). */
static LLVMValueRef
emit_fabs64(struct lgpu_xlate *x, LLVMValueRef a)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef bits = LLVMBuildBitCast(x->bld, a, i64, "");
   bits = LLVMBuildAnd(x->bld, bits,
                       LLVMConstInt(i64, 0x7FFFFFFFFFFFFFFFull, false),
                       "");
   return LLVMBuildBitCast(x->bld, bits, f64_type(x), "");
}

/* nir ftrunc via an i64 round trip: FPToSI lowers to fcvt.l.s with
 * rm = RTZ (truncation), SIToFP back to fcvt.s.l.  The round trip
 * saturates for |x| >= 2^63 (and maps NaN to 0); every float that
 * large is already an integer, and NaN must propagate, so select
 * the input itself outside the ordered |x| < 2^63 range.  The
 * builtin.precision family feeds exactly those values. */
static LLVMValueRef
emit_ftrunc32(struct lgpu_xlate *x, LLVMValueRef a)
{
   /* ftrunc at 32 bits, exactly: |x| < 1 (biased exponent < 127,
    * subnormals and zero included) truncates to signed zero;
    * exponent >= 150 means no fractional bits and the value
    * passes through unchanged (inf/NaN included); in between,
    * the low (150 - exp) mantissa bits are masked off. This
    * replaces the old f2i64/i2f64 round trip, which libcalls on
    * RV32 (__fixsfdi / __floatdisf). */
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef bits = LLVMBuildBitCast(x->bld, a, i32, "");
   LLVMValueRef exp = LLVMBuildAnd(
      x->bld, LLVMBuildLShr(x->bld, bits, LLVMConstInt(i32, 23, false), ""),
      LLVMConstInt(i32, 0xFF, false), "");
   LLVMValueRef sign = LLVMBuildAnd(x->bld, bits,
                                    LLVMConstInt(i32, 0x80000000u, false),
                                    "");
   LLVMValueRef clear = LLVMBuildSub(x->bld,
                                     LLVMConstInt(i32, 150, false), exp, "");
   LLVMValueRef masked = LLVMBuildAnd(
      x->bld, bits,
      LLVMBuildShl(x->bld, LLVMConstInt(i32, 0xFFFFFFFFu, false), clear,
                   ""), "");
   LLVMValueRef is_small = LLVMBuildICmp(x->bld, LLVMIntULT, exp,
                                         LLVMConstInt(i32, 127, false), "");
   LLVMValueRef is_big = LLVMBuildICmp(x->bld, LLVMIntUGE, exp,
                                       LLVMConstInt(i32, 150, false), "");
   /* Selections are emit_blend_int bit blends, not LLVMBuildSelect:
    * the backend lowers scalar selects to divergent branches, and a
    * backend branch inside this construction splits the warp ahead
    * of later cross-lane operations (the emit_blend_int comment;
    * emit_ftrunc64 already blends). */
   LLVMValueRef r = emit_blend_int(x, is_small, sign, masked);
   r = emit_blend_int(x, is_big, bits, r);
   return LLVMBuildBitCast(x->bld, r, f32_type(x), "");
}

/* copysign(mag, sign_src) from integer bit ops. */
static LLVMValueRef
emit_copysign32(struct lgpu_xlate *x, LLVMValueRef mag, LLVMValueRef sign_src)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef mb = LLVMBuildBitCast(x->bld, mag, i32, "");
   LLVMValueRef sb = LLVMBuildBitCast(x->bld, sign_src, i32, "");
   LLVMValueRef bits = LLVMBuildOr(
      x->bld,
      LLVMBuildAnd(x->bld, mb, LLVMConstInt(i32, 0x7FFFFFFFu, false), ""),
      LLVMBuildAnd(x->bld, sb, LLVMConstInt(i32, 0x80000000u, false), ""),
      "");
   return LLVMBuildBitCast(x->bld, bits, f32_type(x), "");
}

/* copysign(mag, sign_src) from integer bit ops at 64 bits. */
static LLVMValueRef
emit_copysign64(struct lgpu_xlate *x, LLVMValueRef mag,
                LLVMValueRef sign_src)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef mb = LLVMBuildBitCast(x->bld, mag, i64, "");
   LLVMValueRef sb = LLVMBuildBitCast(x->bld, sign_src, i64, "");
   LLVMValueRef bits = LLVMBuildOr(
      x->bld,
      LLVMBuildAnd(x->bld, mb,
                   LLVMConstInt(i64, 0x7FFFFFFFFFFFFFFFull, false), ""),
      LLVMBuildAnd(x->bld, sb,
                   LLVMConstInt(i64, 0x8000000000000000ull, false), ""),
      "");
   return LLVMBuildBitCast(x->bld, bits, f64_type(x), "");
}

/* nir ftrunc at f64: the emit_ftrunc32 construction at 64 bits.
 * |x| < 1 (biased exponent < 1023, subnormals and zero included)
 * truncates to signed zero; exponent >= 1075 means no fractional
 * bits and the value passes through unchanged (inf/NaN included);
 * in between, the low (1075 - exp) mantissa bits are masked off.
 * Selections are emit_blend_int bit blends (the nir_op_bcsel
 * doctrine: no backend branches in straight-line code).  Outside
 * the middle range the shift amount leaves [1, 52] and the masked
 * arm holds poison; the blend masks those bits out, the same
 * idiom emit_ftrunc32's selects rely on. */
static LLVMValueRef
emit_ftrunc64(struct lgpu_xlate *x, LLVMValueRef a)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef bits = LLVMBuildBitCast(x->bld, a, i64, "");
   LLVMValueRef exp = LLVMBuildAnd(
      x->bld, LLVMBuildLShr(x->bld, bits, LLVMConstInt(i64, 52, false),
                            ""),
      LLVMConstInt(i64, 0x7FF, false), "");
   LLVMValueRef sign = LLVMBuildAnd(
      x->bld, bits, LLVMConstInt(i64, 0x8000000000000000ull, false),
      "");
   LLVMValueRef clear = LLVMBuildSub(x->bld,
                                     LLVMConstInt(i64, 1075, false),
                                     exp, "");
   LLVMValueRef masked = LLVMBuildAnd(
      x->bld, bits,
      LLVMBuildShl(x->bld, LLVMConstInt(i64, ~0ull, false), clear,
                   ""), "");
   LLVMValueRef is_small = LLVMBuildICmp(x->bld, LLVMIntULT, exp,
                                         LLVMConstInt(i64, 1023,
                                                      false), "");
   LLVMValueRef is_big = LLVMBuildICmp(x->bld, LLVMIntUGE, exp,
                                       LLVMConstInt(i64, 1075, false),
                                       "");
   LLVMValueRef r = emit_blend_int(x, is_small, sign, masked);
   r = emit_blend_int(x, is_big, bits, r);
   return LLVMBuildBitCast(x->bld, r, f64_type(x), "");
}

/* nir ffloor at f64: trunc, minus 1 where trunc overshoots (a
 * negative non-integer).  NaN passes through: trunc keeps its
 * bits and the ordered comparison is false. */
static LLVMValueRef
emit_ffloor64(struct lgpu_xlate *x, LLVMValueRef a)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef t = emit_ftrunc64(x, a);
   LLVMValueRef gt = LLVMBuildFCmp(x->bld, LLVMRealOGT, t, a, "");
   LLVMValueRef adj = LLVMBuildFSub(x->bld, t, f64_const(x, 1.0), "");
   LLVMValueRef r = emit_blend_int(
      x, gt, LLVMBuildBitCast(x->bld, adj, i64, ""),
      LLVMBuildBitCast(x->bld, t, i64, ""));
   return LLVMBuildBitCast(x->bld, r, f64_type(x), "");
}

/* nir ffloor at f32: trunc, minus 1 where trunc overshoots (a
 * negative non-integer).  Factored verbatim from the ffloor case
 * in xlate_alu so ffract shares the one construction. */
static LLVMValueRef
emit_ffloor32(struct lgpu_xlate *x, LLVMValueRef a)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef t = emit_ftrunc32(x, a);
   LLVMValueRef gt = LLVMBuildFCmp(x->bld, LLVMRealOGT, t, a, "");
   LLVMValueRef adj = LLVMBuildFSub(x->bld, t,
                                    LLVMConstReal(f32_type(x), 1.0), "");
   LLVMValueRef r = emit_blend_int(
      x, gt, LLVMBuildBitCast(x->bld, adj, i32, ""),
      LLVMBuildBitCast(x->bld, t, i32, ""));
   return LLVMBuildBitCast(x->bld, r, f32_type(x), "");
}

/* nir fceil at f64: trunc, plus 1 where trunc undershoots. */
static LLVMValueRef
emit_fceil64(struct lgpu_xlate *x, LLVMValueRef a)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef t = emit_ftrunc64(x, a);
   LLVMValueRef lt = LLVMBuildFCmp(x->bld, LLVMRealOLT, t, a, "");
   LLVMValueRef adj = LLVMBuildFAdd(x->bld, t, f64_const(x, 1.0), "");
   LLVMValueRef r = emit_blend_int(
      x, lt, LLVMBuildBitCast(x->bld, adj, i64, ""),
      LLVMBuildBitCast(x->bld, t, i64, ""));
   return LLVMBuildBitCast(x->bld, r, f64_type(x), "");
}

/* nir fround_even at f64 (round to nearest, ties to even), an
 * integer construction on the bit pattern: the f64 rounding
 * intrinsics (llvm.rint / llvm.round / llvm.trunc &c.) are libm
 * libcalls on this target (f64-probe/PROBE.md), and the f32
 * case's magic-add route is only exact below 2^51 at this width.
 * Middle range (1023 <= exp < 1075): add the rounding bias
 * (half - 1 + the least significant kept bit) and mask off the
 * low (1075 - exp) bits; the add's carry into the exponent field
 * is the required renormalisation.  |a| < 1: +-1 when |a| > 1/2,
 * else signed zero (exactly 1/2 ties to the even zero).
 * exp >= 1075 (already integral, inf, NaN): unchanged. */
static LLVMValueRef
emit_fround_even64(struct lgpu_xlate *x, LLVMValueRef a)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef bits = LLVMBuildBitCast(x->bld, a, i64, "");
   LLVMValueRef exp = LLVMBuildAnd(
      x->bld, LLVMBuildLShr(x->bld, bits, LLVMConstInt(i64, 52, false),
                            ""),
      LLVMConstInt(i64, 0x7FF, false), "");
   LLVMValueRef sign = LLVMBuildAnd(
      x->bld, bits, LLVMConstInt(i64, 0x8000000000000000ull, false),
      "");
   LLVMValueRef clear = LLVMBuildSub(x->bld,
                                     LLVMConstInt(i64, 1075, false),
                                     exp, "");
   LLVMValueRef half = LLVMBuildShl(
      x->bld, LLVMConstInt(i64, 1, false),
      LLVMBuildSub(x->bld, clear, LLVMConstInt(i64, 1, false), ""),
      "");
   LLVMValueRef lsb = LLVMBuildAnd(
      x->bld, LLVMBuildLShr(x->bld, bits, clear, ""),
      LLVMConstInt(i64, 1, false), "");
   LLVMValueRef biased = LLVMBuildAdd(
      x->bld, bits,
      LLVMBuildAdd(x->bld,
                   LLVMBuildSub(x->bld, half,
                                LLVMConstInt(i64, 1, false), ""),
                   lsb, ""), "");
   LLVMValueRef rounded = LLVMBuildAnd(
      x->bld, biased,
      LLVMBuildShl(x->bld, LLVMConstInt(i64, ~0ull, false), clear,
                   ""), "");
   LLVMValueRef mag = LLVMBuildAnd(
      x->bld, bits, LLVMConstInt(i64, 0x7FFFFFFFFFFFFFFFull, false),
      "");
   LLVMValueRef gt_half = LLVMBuildICmp(
      x->bld, LLVMIntUGT, mag,
      LLVMConstInt(i64, 0x3FE0000000000000ull, false), "");
   LLVMValueRef small = emit_blend_int(
      x, gt_half,
      LLVMBuildOr(x->bld, sign,
                  LLVMConstInt(i64, 0x3FF0000000000000ull, false), ""),
      sign);
   LLVMValueRef is_small = LLVMBuildICmp(x->bld, LLVMIntULT, exp,
                                         LLVMConstInt(i64, 1023,
                                                      false), "");
   LLVMValueRef is_big = LLVMBuildICmp(x->bld, LLVMIntUGE, exp,
                                       LLVMConstInt(i64, 1075, false),
                                       "");
   LLVMValueRef r = emit_blend_int(x, is_small, small, rounded);
   r = emit_blend_int(x, is_big, bits, r);
   return LLVMBuildBitCast(x->bld, r, f64_type(x), "");
}

/* i64 -> f32/f64 with round-to-nearest-even, spelled out in IR:
 * SIToFP/UIToFP on a 64-bit source lower to __floatdisf /
 * __floatundisf (f32) and __floatdidf / __floatundidf (f64)
 * libcalls on RV32, which the codegen relocation check rejects.
 * This is the compiler-rt algorithm, parameterized by the target
 * significand precision (24 for f32, 53 for f64): take the
 * magnitude, find its top bit, and round the significand to prec
 * bits with the discarded bits compared against the half value
 * (ties to even; rem > half carries the sticky information
 * exactly, since it holds iff some discarded bit below the round
 * bit is set). Selections are emit_blend_int bit blends, not LLVM
 * selects (the nir_op_bcsel branch discipline); the unselected
 * arm of each blend may hold poison shift amounts, which the
 * blend masks out. Returns the target bit pattern in an i64
 * (the f32 pattern in the low word). */
static LLVMValueRef
emit_i64_to_fp_bits(struct lgpu_xlate *x, LLVMValueRef a, bool is_signed,
                    unsigned prec, unsigned bias, unsigned width)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef zero64 = LLVMConstInt(i64, 0, false);
   const unsigned frac = prec - 1;
   LLVMValueRef v = a;
   LLVMValueRef sign = zero64;
   if (is_signed) {
      LLVMValueRef neg = LLVMBuildICmp(x->bld, LLVMIntSLT, v, zero64, "");
      v = emit_blend_int(x, neg, LLVMBuildNeg(x->bld, v, ""), v);
      sign = emit_blend_int(x, neg,
                            LLVMConstInt(i64, 1ull << (width - 1), false),
                            zero64);
   }
   /* e = index of the top set bit of the magnitude. */
   LLVMTypeRef clz_tys[1] = { i64 };
   LLVMValueRef clz_fn = intrinsic_decl(x, "llvm.ctlz", clz_tys, 1);
   LLVMTypeRef clz_pty[2] = { i64, LLVMInt1TypeInContext(x->ctx) };
   LLVMValueRef clz_args[2] = { v, LLVMConstInt(LLVMInt1TypeInContext(x->ctx),
                                                0, false) };
   LLVMValueRef clz = LLVMBuildCall2(
      x->bld, LLVMFunctionType(i64, clz_pty, 2, false), clz_fn, clz_args,
      2, "");
   LLVMValueRef e = LLVMBuildSub(x->bld, LLVMConstInt(i64, 63, false),
                                 clz, "");
   /* Small case (e <= frac): the significand is exact. */
   LLVMValueRef small_mant = LLVMBuildShl(
      x->bld, v, LLVMBuildSub(x->bld, LLVMConstInt(i64, frac, false), e, ""),
      "");
   /* Big case: shift = e - frac >= 1; round the shifted-out bits. */
   LLVMValueRef shift = LLVMBuildSub(x->bld, e,
                                     LLVMConstInt(i64, frac, false), "");
   LLVMValueRef mant = LLVMBuildLShr(x->bld, v, shift, "");
   LLVMValueRef rem_mask = LLVMBuildSub(
      x->bld, LLVMBuildShl(x->bld, LLVMConstInt(i64, 1, false), shift, ""),
      LLVMConstInt(i64, 1, false), "");
   LLVMValueRef rem = LLVMBuildAnd(x->bld, v, rem_mask, "");
   LLVMValueRef half = LLVMBuildShl(
      x->bld, LLVMConstInt(i64, 1, false),
      LLVMBuildSub(x->bld, shift, LLVMConstInt(i64, 1, false), ""), "");
   LLVMValueRef round_up = LLVMBuildOr(
      x->bld,
      LLVMBuildICmp(x->bld, LLVMIntUGT, rem, half, ""),
      LLVMBuildAnd(
         x->bld, LLVMBuildICmp(x->bld, LLVMIntEQ, rem, half, ""),
         LLVMBuildICmp(x->bld, LLVMIntNE,
                       LLVMBuildAnd(x->bld, mant,
                                    LLVMConstInt(i64, 1, false), ""),
                       zero64, ""), ""), "");
   mant = LLVMBuildAdd(x->bld, mant,
                       LLVMBuildZExt(x->bld, round_up, i64, ""), "");
   /* A rounded-up significand of 2^prec renormalizes. */
   LLVMValueRef overflow = LLVMBuildICmp(
      x->bld, LLVMIntEQ, mant, LLVMConstInt(i64, 1ull << prec, false), "");
   mant = emit_blend_int(x, overflow,
                         LLVMConstInt(i64, 1ull << frac, false), mant);
   LLVMValueRef e_big = LLVMBuildAdd(
      x->bld, e, LLVMBuildZExt(x->bld, overflow, i64, ""), "");
   LLVMValueRef is_big = LLVMBuildICmp(x->bld, LLVMIntUGT, e,
                                       LLVMConstInt(i64, frac, false), "");
   LLVMValueRef sig = emit_blend_int(x, is_big, mant, small_mant);
   LLVMValueRef e_fin = emit_blend_int(x, is_big, e_big, e);
   LLVMValueRef fbits = LLVMBuildOr(
      x->bld, sign,
      LLVMBuildOr(
         x->bld,
         LLVMBuildShl(x->bld,
                      LLVMBuildAdd(x->bld, e_fin,
                                   LLVMConstInt(i64, bias, false), ""),
                      LLVMConstInt(i64, frac, false), ""),
         LLVMBuildAnd(x->bld, sig,
                      LLVMConstInt(i64, (1ull << frac) - 1, false), ""),
         ""), "");
   LLVMValueRef is_zero = LLVMBuildICmp(x->bld, LLVMIntEQ, v, zero64, "");
   return emit_blend_int(x, is_zero, sign, fbits);
}

static LLVMValueRef
emit_i64_to_f32(struct lgpu_xlate *x, LLVMValueRef a, bool is_signed)
{
   LLVMValueRef bits = emit_i64_to_fp_bits(x, a, is_signed, 24, 127, 32);
   return LLVMBuildBitCast(x->bld,
                           LLVMBuildTrunc(x->bld, bits, int_type(x, 32), ""),
                           f32_type(x), "");
}

static LLVMValueRef
emit_i64_to_f64(struct lgpu_xlate *x, LLVMValueRef a, bool is_signed)
{
   LLVMValueRef bits = emit_i64_to_fp_bits(x, a, is_signed, 53, 1023, 64);
   return LLVMBuildBitCast(x->bld, bits, f64_type(x), "");
}

/* Unsigned 64-bit division and remainder, spelled out in IR:
 * UDiv/URem on i64 lower to __udivdi3 / __umoddi3 libcalls on
 * RV32, which the codegen relocation check rejects. This is
 * restoring long division, 64 unrolled branchless steps (a data
 * select or a loop would reach the backend as divergent branches;
 * see nir_op_bcsel). The shifted remainder never overflows u64:
 * before step i it is at most the already-processed prefix of a
 * (bits 63..i+1), so (r << 1) | bit_i is at most the prefix
 * through bit i, which fits. A zero divisor takes every step
 * (r >= 0 always), giving quotient all-ones and remainder a --
 * exactly the RISC-V divu/remu result, which is the safe choice
 * where SPIR-V leaves division by zero undefined. */
static void
emit_udivrem64(struct lgpu_xlate *x, LLVMValueRef a, LLVMValueRef b,
               LLVMValueRef *quotient, LLVMValueRef *remainder)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef one = LLVMConstInt(i64, 1, false);
   LLVMValueRef q = LLVMConstInt(i64, 0, false);
   LLVMValueRef r = LLVMConstInt(i64, 0, false);
   for (int i = 63; i >= 0; i--) {
      LLVMValueRef bit = LLVMBuildAnd(
         x->bld,
         LLVMBuildLShr(x->bld, a, LLVMConstInt(i64, i, false), ""), one, "");
      r = LLVMBuildOr(x->bld, LLVMBuildShl(x->bld, r, one, ""), bit, "");
      LLVMValueRef ge = LLVMBuildZExt(
         x->bld, LLVMBuildICmp(x->bld, LLVMIntUGE, r, b, ""), i64, "");
      /* r -= b where the step is taken, r -= 0 where it is not. */
      r = LLVMBuildSub(
         x->bld, r,
         LLVMBuildAnd(x->bld, b, LLVMBuildNeg(x->bld, ge, ""), ""), "");
      q = LLVMBuildOr(x->bld, LLVMBuildShl(x->bld, q, one, ""), ge, "");
   }
   *quotient = q;
   *remainder = r;
}

/* Signed 64-bit division or remainder over the unsigned core:
 * magnitudes in, sign fixup out (quotient negated where the signs
 * differ, remainder takes the dividend's sign -- truncating
 * division, matching SDiv/SRem). The two SPIR-V-undefined edges
 * take the RISC-V div/rem results: division by zero gives
 * quotient -1 and remainder a (the core already leaves the
 * magnitude as the remainder; the quotient needs the explicit
 * blend, since the sign fixup would turn all-ones into 1 for a
 * negative dividend), and INT64_MIN / -1 gives INT64_MIN with
 * remainder 0 (magnitude 2^63 negated back to itself). */
static LLVMValueRef
emit_idivrem64(struct lgpu_xlate *x, LLVMValueRef a, LLVMValueRef b,
               bool want_quotient)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef zero = LLVMConstInt(i64, 0, false);
   LLVMValueRef neg_a = LLVMBuildICmp(x->bld, LLVMIntSLT, a, zero, "");
   LLVMValueRef neg_b = LLVMBuildICmp(x->bld, LLVMIntSLT, b, zero, "");
   LLVMValueRef ua = emit_blend_int(x, neg_a, LLVMBuildNeg(x->bld, a, ""), a);
   LLVMValueRef ub = emit_blend_int(x, neg_b, LLVMBuildNeg(x->bld, b, ""), b);
   LLVMValueRef q, r;
   emit_udivrem64(x, ua, ub, &q, &r);
   if (!want_quotient)
      return emit_blend_int(x, neg_a, LLVMBuildNeg(x->bld, r, ""), r);
   LLVMValueRef sd = LLVMBuildXor(x->bld, neg_a, neg_b, "");
   q = emit_blend_int(x, sd, LLVMBuildNeg(x->bld, q, ""), q);
   LLVMValueRef b_zero = LLVMBuildICmp(x->bld, LLVMIntEQ, b, zero, "");
   return emit_blend_int(x, b_zero, LLVMConstInt(i64, ~0ull, false), q);
}

/* Load one f32 from the FS param block (a0 + byte offset). */
static LLVMValueRef
param_f32(struct lgpu_xlate *x, unsigned byte_off)
{
   LLVMValueRef addr = LLVMBuildAdd(
      x->bld, x->arg[0],
      LLVMConstInt(int_type(x, 32), byte_off, false), "");
   LLVMValueRef ptr = LLVMBuildIntToPtr(x->bld, addr,
                                        LLVMPointerType(f32_type(x), 0), "");
   LLVMValueRef v = LLVMBuildLoad2(x->bld, f32_type(x), ptr, "");
   LLVMSetAlignment(v, 4);
   return v;
}

/* gl_FragCoord (S5), reproducing llvmpipe's lp_bld_interp.c exactly:
 * chan 0/1 are the pixel coords + the evaluation offset (0.5, or
 * the iteration's sample position in a per-sample launch),
 * chan 2/3 are interp_attrib_linear over the position slot's z/w
 * plane coefficients -- NO perspective divide -- evaluated at
 * their own frame-relative points (see the z/w comment in the
 * body). The coefficients are the six f32 at param byte offset
 * LGPU_PARAM_FS_POS_W*4, filled by the FS shim from the JIT
 * a0/dadx/dady arrays (coefficient indices 2 and 3). pxf/pyf are
 * the fcvt'd pix.x/pix.y CSRs. */
/* One component of the launch's sample position for the current
 * SAMPLEID: a select chain over the published table (see
 * lp_lgpu_translate_set_fs_sample_pos).  Shared by
 * load_sample_pos and the per-sample form of load_frag_coord. */
static LLVMValueRef
emit_sample_pos_comp(struct lgpu_xlate *x, LLVMValueRef sid,
                     unsigned c)
{
   LLVMValueRef v = LLVMConstReal(
      f32_type(x), lp_lgpu_fs_sample_pos_hint[0][c]);
   for (unsigned s = 1; s < lp_lgpu_fs_sample_pos_nr; s++) {
      LLVMValueRef is_s = LLVMBuildICmp(
         x->bld, LLVMIntEQ, sid,
         LLVMConstInt(int_type(x, 32), s, false), "");
      v = LLVMBuildSelect(
         x->bld, is_s,
         LLVMConstReal(f32_type(x),
                       lp_lgpu_fs_sample_pos_hint[s][c]),
         v, "");
   }
   return v;
}

static void
xlate_load_fragcoord(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   const unsigned comp0 = nir_intrinsic_component(instr);
   const unsigned ncomp = instr->def.num_components;
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef px = emit_csrr(x, LGPU_CSR_PIX_X);
   LLVMValueRef py = emit_csrr(x, LGPU_CSR_PIX_Y);
   LLVMValueRef pxf = LLVMBuildSIToFP(x->bld, px, f32_type(x), "");
   LLVMValueRef pyf = LLVMBuildSIToFP(x->bld, py, f32_type(x), "");
   const unsigned base = LGPU_PARAM_FS_POS_W * 4;
   /* Per-sample launch (key min_samples > 1): the native JIT
    * evaluates FragCoord at the iteration's sample position --
    * the same published table load_sample_pos reads, indexed by
    * the same SAMPLEID the shim sets per iteration.  At any
    * other launch the evaluation point is the pixel center.
    * (xlate-smalls: the pipeline min_sample_shading cases count
    * distinct fract(FragCoord) colors per sample; a fixed center
    * collapses them.) */
   const bool per_sample = lp_lgpu_fs_min_samples_hint > 1;
   LLVMValueRef off_x = NULL, off_y = NULL;
   if (per_sample) {
      LLVMValueRef sid = emit_csrr(x, LGPU_CSR_SAMPLEID);
      off_x = emit_sample_pos_comp(x, sid, 0);
      off_y = emit_sample_pos_comp(x, sid, 1);
   } else {
      off_x = LLVMConstReal(f32_type(x), 0.5);
      off_y = LLVMConstReal(f32_type(x), 0.5);
   }
   /* The z/w planes live in the setup frame (PARAM_FS_POS_W
    * carries the raw setup coefficients), so their evaluation
    * point is frame-relative (xlate-mseval): z takes the
    * iteration's sample position in a per-sample launch and the
    * center displacement otherwise; w takes the center
    * displacement in every launch -- the native builder's
    * points for position chans 2/3 (lp_bld_interp.c
    * attribs_update_simple: chan 2 follows sample_id, chan 3
    * only ever gets pix_center_offset).  The center displacement
    * is 0.5 under a multisample key and 0 at coverage 1, where
    * the frame is pre-shifted to pixel centers (lp_setup.c
    * pixel_offset). */
   const LLVMValueRef cen = LLVMConstReal(
      f32_type(x), lp_lgpu_fs_multisample_hint ? 0.5 : 0.0);
   LLVMValueRef zx = per_sample ? off_x : cen;
   LLVMValueRef zy = per_sample ? off_y : cen;
   LLVMValueRef zpx = LLVMBuildFAdd(x->bld, pxf, zx, "");
   LLVMValueRef zpy = LLVMBuildFAdd(x->bld, pyf, zy, "");
   LLVMValueRef wpx = LLVMBuildFAdd(x->bld, pxf, cen, "");
   LLVMValueRef wpy = LLVMBuildFAdd(x->bld, pyf, cen, "");
   LLVMValueRef all[4];
   all[0] = LLVMBuildFAdd(x->bld, pxf, off_x, "");
   all[1] = LLVMBuildFAdd(x->bld, pyf, off_y, "");
   all[2] = emit_fma(x, param_f32(x, base + 4), zpx,
                       param_f32(x, base + 0));
   all[2] = emit_fma(x, param_f32(x, base + 8), zpy, all[2]);
   all[3] = emit_fma(x, param_f32(x, base + 16), wpx,
                       param_f32(x, base + 12));
   all[3] = emit_fma(x, param_f32(x, base + 20), wpy, all[3]);
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < ncomp; i++)
      comps[i] = all[comp0 + i];
   def_set(x, &instr->def, comps, ncomp, true);
}

/* The GPU address of param-block word `w` (the a0 pointer plus a
 * word index), with a dynamic index value. */
static LLVMValueRef
param_word_addr(struct lgpu_xlate *x, LLVMValueRef w_i32)
{
   LLVMTypeRef i32 = int_type(x, 32);
   return LLVMBuildAdd(
      x->bld, x->arg[0], LLVMBuildShl(x->bld, w_i32,
                                      LLVMConstInt(i32, 2, false), ""), "");
}

/* Load param-block word `w`, with a dynamic index value. */
static LLVMValueRef
param_word_dyn(struct lgpu_xlate *x, LLVMValueRef w_i32)
{
   LLVMValueRef addr = param_word_addr(x, w_i32);
   LLVMValueRef ptr = LLVMBuildIntToPtr(x->bld, addr,
                                        LLVMPointerType(int_type(x, 32),
                                                        0), "");
   LLVMValueRef v = LLVMBuildLoad2(x->bld, int_type(x, 32), ptr, "");
   LLVMSetAlignment(v, 4);
   return v;
}

/* The param-block qword of tex slot 0's handle, by stage: the FS
 * handle area sits at qword 4; the CS handle area appended by the
 * 2026-12-07 section 9 amendment sits at qword 52, and the VS
 * handle area pinned by the 2026-12-20 amendment (xlate B-VSTEX)
 * at qword 52 under its own constant. All three shims publish
 * through the shared builder (lp_lgpu_tex.c) at their stage's
 * base. */
static unsigned
handle_base_w(struct lgpu_xlate *x)
{
   switch (x->stage) {
   case MESA_SHADER_FRAGMENT:  return LGPU_PARAM_FIRST_HANDLE_W;
   case MESA_SHADER_COMPUTE:   return LGPU_PARAM_CS_FIRST_HANDLE_W;
   case MESA_SHADER_VERTEX:    return LGPU_PARAM_VS_FIRST_HANDLE_W;
   case MESA_SHADER_TESS_EVAL: return LGPU_PARAM_TES_FIRST_HANDLE_W;
   case MESA_SHADER_TESS_CTRL: return LGPU_PARAM_TCS_FIRST_HANDLE_W;
   case MESA_SHADER_GEOMETRY:  return LGPU_PARAM_GS_FIRST_HANDLE_W;
   case MESA_SHADER_MESH:      return LGPU_PARAM_MESH_FIRST_HANDLE_W;
   case MESA_SHADER_TASK:      return LGPU_PARAM_TASK_FIRST_HANDLE_W;
   default:
      xlate_fail(x, "tex handle area for unadmitted stage");
      return LGPU_PARAM_FIRST_HANDLE_W;
   }
}

/* Extended-area handle base (section 9 amendment, 2026-12-25,
 * entrants L4): slots 32..LP_LGPU_MAX_TEX_SLOTS-1 publish past
 * the stage block's previous end; slots 0..31 keep the base
 * area above, so a <=32-slot program translates identically. */
static unsigned
ext_handle_base_w(struct lgpu_xlate *x)
{
   switch (x->stage) {
   case MESA_SHADER_FRAGMENT:  return LGPU_PARAM_FS_EXT_HANDLE_W;
   case MESA_SHADER_COMPUTE:   return LGPU_PARAM_CS_EXT_HANDLE_W;
   case MESA_SHADER_VERTEX:    return LGPU_PARAM_VS_EXT_HANDLE_W;
   case MESA_SHADER_TESS_EVAL: return LGPU_PARAM_TES_EXT_HANDLE_W;
   case MESA_SHADER_TESS_CTRL: return LGPU_PARAM_TCS_EXT_HANDLE_W;
   case MESA_SHADER_GEOMETRY:  return LGPU_PARAM_GS_EXT_HANDLE_W;
   case MESA_SHADER_MESH:      return LGPU_PARAM_MESH_EXT_HANDLE_W;
   case MESA_SHADER_TASK:      return LGPU_PARAM_TASK_EXT_HANDLE_W;
   default:
      xlate_fail(x, "tex ext handle area for unadmitted stage");
      return LGPU_PARAM_FS_EXT_HANDLE_W;
   }
}

static unsigned
handle_word_w(struct lgpu_xlate *x, unsigned slot)
{
   return slot < LGPU_PARAM_BASE_TEX_SLOTS
             ? handle_base_w(x) + slot
             : ext_handle_base_w(x) + (slot - LGPU_PARAM_BASE_TEX_SLOTS);
}

/* The param-block word of tex slot 0's dynamic-count word, by
 * stage (section 9 amendment, 2026-12-24: 32 count words appended
 * after each stage's param block -- FS 106..137, CS/VS 132..163).
 * The builder publishes a dynamic slot's resolved element count
 * there; the guard in tex_handle_value loads it when the count
 * was not declared in the shader. */
static unsigned
count_base_w(struct lgpu_xlate *x)
{
   switch (x->stage) {
   case MESA_SHADER_FRAGMENT:  return LGPU_PARAM_FS_FIRST_COUNT_W;
   case MESA_SHADER_COMPUTE:   return LGPU_PARAM_CS_FIRST_COUNT_W;
   case MESA_SHADER_VERTEX:    return LGPU_PARAM_VS_FIRST_COUNT_W;
   case MESA_SHADER_TESS_EVAL: return LGPU_PARAM_TES_FIRST_COUNT_W;
   case MESA_SHADER_TESS_CTRL: return LGPU_PARAM_TCS_FIRST_COUNT_W;
   case MESA_SHADER_GEOMETRY:  return LGPU_PARAM_GS_FIRST_COUNT_W;
   case MESA_SHADER_MESH:      return LGPU_PARAM_MESH_FIRST_COUNT_W;
   case MESA_SHADER_TASK:      return LGPU_PARAM_TASK_FIRST_COUNT_W;
   default:
      xlate_fail(x, "tex count area for unadmitted stage");
      return LGPU_PARAM_FS_FIRST_COUNT_W;
   }
}

static unsigned
ext_count_base_w(struct lgpu_xlate *x)
{
   switch (x->stage) {
   case MESA_SHADER_FRAGMENT:  return LGPU_PARAM_FS_EXT_COUNT_W;
   case MESA_SHADER_COMPUTE:   return LGPU_PARAM_CS_EXT_COUNT_W;
   case MESA_SHADER_VERTEX:    return LGPU_PARAM_VS_EXT_COUNT_W;
   case MESA_SHADER_TESS_EVAL: return LGPU_PARAM_TES_EXT_COUNT_W;
   case MESA_SHADER_TESS_CTRL: return LGPU_PARAM_TCS_EXT_COUNT_W;
   case MESA_SHADER_GEOMETRY:  return LGPU_PARAM_GS_EXT_COUNT_W;
   case MESA_SHADER_MESH:      return LGPU_PARAM_MESH_EXT_COUNT_W;
   case MESA_SHADER_TASK:      return LGPU_PARAM_TASK_EXT_COUNT_W;
   default:
      xlate_fail(x, "tex ext count area for unadmitted stage");
      return LGPU_PARAM_FS_EXT_COUNT_W;
   }
}

/* Param-block buffer-area words by stage (FS has its own map;
 * CS/VS/TES/TCS share the 484-word layout under per-stage constants,
 * isa PARAM_<stage>_*; mesh/task likewise). Unadmitted stages fail by name. */
static unsigned
param_const_base_w(struct lgpu_xlate *x)
{
   switch (x->stage) {
   case MESA_SHADER_FRAGMENT:  return LGPU_PARAM_FS_CONST_BASE_W;
   case MESA_SHADER_COMPUTE:   return LGPU_PARAM_CS_CONST_BASE_W;
   case MESA_SHADER_VERTEX:    return LGPU_PARAM_VS_CONST_BASE_W;
   case MESA_SHADER_TESS_EVAL: return LGPU_PARAM_TES_CONST_BASE_W;
   case MESA_SHADER_TESS_CTRL: return LGPU_PARAM_TCS_CONST_BASE_W;
   case MESA_SHADER_GEOMETRY:  return LGPU_PARAM_GS_CONST_BASE_W;
   case MESA_SHADER_MESH:      return LGPU_PARAM_MESH_CONST_BASE_W;
   case MESA_SHADER_TASK:      return LGPU_PARAM_TASK_CONST_BASE_W;
   default:
      xlate_fail(x, "const area for unadmitted stage");
      return LGPU_PARAM_FS_CONST_BASE_W;
   }
}

static unsigned
param_const_size_w(struct lgpu_xlate *x)
{
   switch (x->stage) {
   case MESA_SHADER_FRAGMENT:  return LGPU_PARAM_FS_CONST_SIZE_W;
   case MESA_SHADER_COMPUTE:   return LGPU_PARAM_CS_CONST_SIZE_W;
   case MESA_SHADER_VERTEX:    return LGPU_PARAM_VS_CONST_SIZE_W;
   case MESA_SHADER_TESS_EVAL: return LGPU_PARAM_TES_CONST_SIZE_W;
   case MESA_SHADER_TESS_CTRL: return LGPU_PARAM_TCS_CONST_SIZE_W;
   case MESA_SHADER_GEOMETRY:  return LGPU_PARAM_GS_CONST_SIZE_W;
   case MESA_SHADER_MESH:      return LGPU_PARAM_MESH_CONST_SIZE_W;
   case MESA_SHADER_TASK:      return LGPU_PARAM_TASK_CONST_SIZE_W;
   default:
      xlate_fail(x, "const size area for unadmitted stage");
      return LGPU_PARAM_FS_CONST_SIZE_W;
   }
}

static unsigned
param_ssbo_base_w(struct lgpu_xlate *x)
{
   switch (x->stage) {
   case MESA_SHADER_FRAGMENT:  return LGPU_PARAM_FS_SSBO_BASE_W;
   case MESA_SHADER_COMPUTE:   return LGPU_PARAM_CS_SSBO_BASE_W;
   case MESA_SHADER_VERTEX:    return LGPU_PARAM_VS_SSBO_BASE_W;
   case MESA_SHADER_TESS_EVAL: return LGPU_PARAM_TES_SSBO_BASE_W;
   case MESA_SHADER_TESS_CTRL: return LGPU_PARAM_TCS_SSBO_BASE_W;
   case MESA_SHADER_GEOMETRY:  return LGPU_PARAM_GS_SSBO_BASE_W;
   case MESA_SHADER_MESH:      return LGPU_PARAM_MESH_SSBO_BASE_W;
   case MESA_SHADER_TASK:      return LGPU_PARAM_TASK_SSBO_BASE_W;
   default:
      xlate_fail(x, "ssbo area for unadmitted stage");
      return LGPU_PARAM_FS_SSBO_BASE_W;
   }
}

static unsigned
param_ssbo_size_w(struct lgpu_xlate *x)
{
   switch (x->stage) {
   case MESA_SHADER_FRAGMENT:  return LGPU_PARAM_FS_SSBO_SIZE_W;
   case MESA_SHADER_COMPUTE:   return LGPU_PARAM_CS_SSBO_SIZE_W;
   case MESA_SHADER_VERTEX:    return LGPU_PARAM_VS_SSBO_SIZE_W;
   case MESA_SHADER_TESS_EVAL: return LGPU_PARAM_TES_SSBO_SIZE_W;
   case MESA_SHADER_TESS_CTRL: return LGPU_PARAM_TCS_SSBO_SIZE_W;
   case MESA_SHADER_GEOMETRY:  return LGPU_PARAM_GS_SSBO_SIZE_W;
   case MESA_SHADER_MESH:      return LGPU_PARAM_MESH_SSBO_SIZE_W;
   case MESA_SHADER_TASK:      return LGPU_PARAM_TASK_SSBO_SIZE_W;
   default:
      xlate_fail(x, "ssbo size area for unadmitted stage");
      return LGPU_PARAM_FS_SSBO_SIZE_W;
   }
}

static unsigned
count_word_w(struct lgpu_xlate *x, unsigned slot)
{
   return slot < LGPU_PARAM_BASE_TEX_SLOTS
             ? count_base_w(x) + slot
             : ext_count_base_w(x) + (slot - LGPU_PARAM_BASE_TEX_SLOTS);
}

/* The runtime handle value for a tex slot.  A static slot's param
 * word IS the handle.  A dynamic slot's param word carries the
 * published run's entry base, and the handle is computed at the
 * use from the handle def's recorded index: base + idx *
 * entry_size, with an out-of-range index (idx >= the declared
 * array size, unsigned) selecting the all-ones handle, which
 * fails the alignment/range checks of every tex consumer and so
 * faults like any bad handle (gates item 4). */
static LLVMValueRef
tex_handle_value(struct lgpu_xlate *x, int slot, nir_def *handle_def)
{
   LLVMValueRef base = param_handle(x, handle_word_w(x, slot));
   const struct lp_lgpu_tex_slot *ts = &x->tex_slots[slot];
   if (!ts->is_dynamic)
      return base;
   LLVMTypeRef i32 = int_type(x, 32);
   nir_def *idx_def = (x->dyn_idx_of && handle_def)
                         ? x->dyn_idx_of[handle_def->index]
                         : NULL;
   LLVMValueRef idx = idx_def ? def_comp_as(x, idx_def, 0, false)
                              : NULL;
   if (!idx) {
      xlate_fail(x, "tex dynamic handle index missing");
      return base;
   }
   if (LLVMTypeOf(idx) != i32) {
      idx = idx_def->bit_size > 32
               ? LLVMBuildTrunc(x->bld, idx, i32, "")
               : LLVMBuildZExt(x->bld, idx, i32, "");
   }
   nir_def *idx2_def = (x->dyn_idx2_of && handle_def)
                          ? x->dyn_idx2_of[handle_def->index]
                          : NULL;
   if (idx2_def) {
      LLVMValueRef idx2 = def_comp_as(x, idx2_def, 0, false);
      if (!idx2) {
         xlate_fail(x, "tex dynamic handle index missing");
         return base;
      }
      if (LLVMTypeOf(idx2) != i32)
         idx2 = idx2_def->bit_size > 32
                   ? LLVMBuildTrunc(x->bld, idx2, i32, "")
                   : LLVMBuildZExt(x->bld, idx2, i32, "");
      idx = LLVMBuildAdd(x->bld, idx, idx2, "");
   }
   nir_def *byte_def = (x->dyn_byte_of && handle_def)
                          ? x->dyn_byte_of[handle_def->index]
                          : NULL;
   if (byte_def) {
      LLVMValueRef byte = def_comp_as(x, byte_def, 0, false);
      if (!byte || !ts->dyn_stride) {
         xlate_fail(x, "tex dynamic handle byte offset missing");
         return base;
      }
      if (LLVMTypeOf(byte) != i32)
         byte = byte_def->bit_size > 32
                   ? LLVMBuildTrunc(x->bld, byte, i32, "")
                   : LLVMBuildZExt(x->bld, byte, i32, "");
      idx = LLVMBuildAdd(
         x->bld, idx,
         LLVMBuildUDiv(x->bld, byte,
                       LLVMConstInt(i32, ts->dyn_stride, false), ""),
         "");
   }
   const uint32_t bias = (x->dyn_bias_of && handle_def)
                            ? x->dyn_bias_of[handle_def->index]
                            : 0;
   if (bias)
      idx = LLVMBuildAdd(x->bld, idx,
                         LLVMConstInt(i32, bias, false), "");
   /* Guard bound: the count the builder resolved at publish
    * and wrote to the slot's count word -- the declared count
    * for a descriptor-set array, the noted extent when the
    * shader declared none, and the heap-extent count for a
    * descriptor-heap slot, whose legal indices are bounded by
    * heap capacity, not by the shader's declared array size
    * (descriptor_heap admission).  The builder writes the
    * count word for every dynamic slot, so the declared-count
    * form reads the same value it used to bake in. */
   LLVMValueRef bound = param_handle(x, count_word_w(x, slot));
   LLVMValueRef in_range = LLVMBuildICmp(
      x->bld, LLVMIntULT, idx, bound, "");
   LLVMValueRef h = LLVMBuildAdd(
      x->bld, base,
      LLVMBuildMul(x->bld, idx,
                   LLVMConstInt(i32,
                                ts->is_image ? LGPU_IMG_DESC_SIZE
                                             : LGPU_SAMP_DESC_SIZE,
                                false),
                   ""),
      "");
   return LLVMBuildSelect(x->bld, in_range, h,
                          LLVMConstInt(i32, 0xFFFFFFFFu, false), "");
}

/* Index-keyed slot allocation (gates item 9, ruling A,
 * 2026-12-16): the slot for (unit, kind) in the index form --
 * a tex / dquery instruction with no handle srcs, whose
 * texture_index (image) or sampler_index (sampler) names a
 * unit of the launch's bound state.  The native JIT resolves
 * the same indices against the draw's lp_jit_resources unit
 * arrays and the variant key's per-unit static states
 * (lp_bld_nir_soa.c visit_tex / visit_txs pass the indices
 * through; lp_bld_jit_sample.c indexes static_state[] and
 * lp_jit_resources by them); the shim publishes the identical
 * state into this slot at launch (lp_lgpu_tex.c).  Identity
 * is partitioned from descriptor slots by the is_index flag:
 * this allocator matches only index slots, tex_slot_for()
 * matches only descriptor slots, so the two identities never
 * collide in the shared slot list.  An index past the pipe
 * unit counts cannot name a unit of any launch and declines. */
static int
tex_slot_for_index(struct lgpu_xlate *x, unsigned index, bool is_image)
{
   if (index >= (is_image ? PIPE_MAX_SHADER_SAMPLER_VIEWS
                          : PIPE_MAX_SAMPLERS))
      return -1;
   for (unsigned s = 0; s < x->nr_tex_slots; s++)
      if (x->tex_slots[s].is_index &&
          x->tex_slots[s].is_image == is_image &&
          (is_image ? x->tex_slots[s].tex_index
                    : x->tex_slots[s].samp_index) == index)
         return (int)s;
   if (x->nr_tex_slots >= LP_LGPU_MAX_TEX_SLOTS)
      return -1;
   const unsigned s = x->nr_tex_slots++;
   x->tex_slots[s].is_index = true;
   x->tex_slots[s].is_image = is_image;
   if (is_image)
      x->tex_slots[s].tex_index = (uint8_t)index;
   else
      x->tex_slots[s].samp_index = (uint8_t)index;
   return (int)s;
}

/* nir_texop_txs / nir_texop_query_levels / nir_texop_texture_samples
 * -> dquery.size / dquery.levels / dquery.samples.
 * The packed result's depth field is the descriptor's depth: for
 * array textures that is the layer count, except cube arrays, whose
 * depth counts faces (6 per array slice) and is divided back here --
 * the same convention the native size query applies. */
/* The shader-visible pipe target for a tex instruction's
 * sampler dimensionality, recorded on the image handle slot
 * (see lp_lgpu_tex_slot.shader_target): the resident
 * descriptor and the interpreter's slot-layout derivation
 * follow the dimensionality the shader addresses, which the
 * llvmpipe view state does not reliably carry. Returns 0
 * (leave unrecorded) for dimensionalities with no pipe target
 * in the model. */
static uint8_t
tex_shader_target(const nir_tex_instr *t)
{
   switch (t->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
      return t->is_array ? PIPE_TEXTURE_1D_ARRAY : PIPE_TEXTURE_1D;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
      return t->is_array ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
   case GLSL_SAMPLER_DIM_3D:
      return PIPE_TEXTURE_3D;
   case GLSL_SAMPLER_DIM_CUBE:
      return t->is_array ? PIPE_TEXTURE_CUBE_ARRAY : PIPE_TEXTURE_CUBE;
   case GLSL_SAMPLER_DIM_RECT:
      return PIPE_TEXTURE_RECT;
   case GLSL_SAMPLER_DIM_BUF:
      return PIPE_BUFFER;
   default:
      return 0;
   }
}

static void
xlate_tex_size(struct lgpu_xlate *x, nir_tex_instr *t)
{
   const bool levels_only = t->op == nir_texop_query_levels;
   const bool samples_only = t->op == nir_texop_texture_samples;
   if (t->def.bit_size != 32 || t->def.num_components > 4) {
      xlate_fail(x, "tex size dest outside subset");
      return;
   }
   nir_src *lod_src = NULL;
   nir_def *img_def = NULL;
   for (unsigned i = 0; i < t->num_srcs; i++) {
      switch (t->src[i].src_type) {
      case nir_tex_src_lod:
         lod_src = &t->src[i].src;
         break;
      case nir_tex_src_texture_handle:
         img_def = t->src[i].src.ssa;
         break;
      case nir_tex_src_sampler_handle:
         break; /* the query does not consume the sampler */
      default:
         xlate_fail(x, "tex size src outside subset");
         return;
      }
   }
   int img_slot;
   if (img_def) {
      if (img_def->index >= LGPU_MAX_DEFS ||
          x->handle_slot_img[img_def->index] < 0) {
         xlate_fail(x, "tex size without a traced image handle slot");
         return;
      }
      img_slot = x->handle_slot_img[img_def->index];
   } else {
      /* Index form (gates item 9): the query carries no handle
       * srcs; texture_index names the unit directly. */
      img_slot = tex_slot_for_index(x, t->texture_index, true);
      if (img_slot < 0) {
         xlate_fail(x, "tex size index slot outside subset");
         return;
      }
   }
   LLVMValueRef lod = LLVMConstInt(int_type(x, 32), 0, false);
   if (!levels_only && !samples_only) {
      if (!lod_src) {
         xlate_fail(x, "tex size lod src missing");
         return;
      }
      LLVMValueRef v = def_comp_as(x, lod_src->ssa, 0, false);
      if (!v) {
         xlate_fail(x, "tex size lod source missing");
         return;
      }
      lod = v;
   }
   if (x->tex_slots[img_slot].is_dynamic && !levels_only &&
       !samples_only) {
      /* The dynamic run publishes one level-0 entry per element
       * whose levels field is the element's level count, so
       * levels/samples and size at lod 0 are exact on the element
       * entry; size at lod > 0 would walk into the next
       * element's entry and declines exactly. */
      uint64_t lod_val;
      if (!lod_src || !const_eval_u64(lod_src->ssa, 0, &lod_val) ||
          lod_val != 0) {
         xlate_fail(x, "tex size lod>0 on a dynamically-indexed "
                       "handle outside subset");
         return;
      }
   }
   const uint8_t shtgt = tex_shader_target(t);
   if (shtgt)
      x->tex_slots[img_slot].shader_target = shtgt;
   LLVMValueRef img_handle = tex_handle_value(x, img_slot, img_def);
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   if (levels_only || samples_only) {
      LLVMValueRef packed =
         emit_dquery(x, samples_only ? LGPU_DQUERY_F3_SAMPLES
                                     : LGPU_DQUERY_F3_LEVELS,
                     0, lod, img_handle);
      comps[0] = LLVMBuildExtractValue(x->bld, packed, 0, "");
   } else {
      for (unsigned c = 0; c < t->def.num_components; c++) {
         /* A 1D array's def is (width, layers), and the JIT fills
          * store the layer count in the depth field for every array
          * target: component 1 reads field 2, not height. */
         LLVMValueRef v = tex_size32_comp(
            x, lod, img_handle,
            c == 1 && t->is_array &&
                   t->sampler_dim == GLSL_SAMPLER_DIM_1D
               ? 2
               : c);
         if (c == 2 && t->is_array &&
             t->sampler_dim == GLSL_SAMPLER_DIM_CUBE)
            v = LLVMBuildUDiv(x->bld, v,
                              LLVMConstInt(int_type(x, 32), 6, false),
                              "");
         comps[c] = v;
      }
   }
   def_set(x, &t->def, comps, t->def.num_components, false);
   x->uses_textures = true;
}



/* Explicit-gradient sampling (B-TXD, 2026-12-19). The helpers
 * below compute, per lane, the lod the native backend's derivs
 * path hands its lod selector, so the tex service's explicit-lod
 * form reproduces the native result: the service's selector
 * applies the same tail to an explicit lod (sampler lod bias,
 * apply_max_lod, apply_min_lod, view min lod, then the shader
 * min-lod operand, then lod_positive and the ifloor/iround
 * split). The math transcribes lp_build_rho and
 * lp_build_lod_selector's general path under the default
 * gallivm_perf (no_rho_approx set, brilinear off):
 *   dims == 1: rho = w * max(|ddx|, |ddy|); rho2 = rho * rho
 *   dims >= 2: rho2 = max(sum_i (dim_i*ddx_i)^2,
 *                         sum_i (dim_i*ddy_i)^2)
 *   rho inf/NaN -> 0 (lp_build_rho's exponent-field fixup)
 *   lod = 0.5 * fast_log2(rho2) (lp_build_fast_log2: exponent
 *         extraction biased by -128, mantissa rebiased to [1,2))
 * floatdim is the view's level-0 size (int_size minified by
 * first_level), read through dquery.size at lod 0 -- the same
 * values a txs at lod 0 returns. max() uses the SSE MAXPS form
 * select(ogt(a,b), a, b) that lp_build_max emits on this host.
 * The lod is per lane from the lane's own gradient operands: the
 * native SOA path forms per-element rho/lod for explicit
 * gradients, and its AoS sub-path packs element 0 exactly as the
 * service's explicit-lod AoS path does.
 * One native sub-path is NOT reproduced: with mip NEAREST and no
 * lod adjustments at all, the native selector shortcuts to
 * ilog2_sqrt(rho) (an exact integer iround) instead of the float
 * lod; 0.5*fast_log2(rho2) can straddle a .5 boundary the exact
 * form does not (fast_log2 undershoots log2 by up to 0.087).
 * The mip filter is sampler state, invisible at translate time,
 * so the shape cannot be refused at the gate either; mip NONE
 * stays exact (fast_log2(rho2) > 0 iff rho > 1, so lod_positive
 * agrees). */
static LLVMValueRef
txd_fabs(struct lgpu_xlate *x, LLVMValueRef v)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef bits = LLVMBuildBitCast(x->bld, v, i32, "");
   bits = LLVMBuildAnd(x->bld, bits,
                       LLVMConstInt(i32, 0x7fffffffu, false), "");
   return LLVMBuildBitCast(x->bld, bits, f32_type(x), "");
}

static LLVMValueRef
txd_fmax(struct lgpu_xlate *x, LLVMValueRef a, LLVMValueRef b)
{
   LLVMValueRef cond = LLVMBuildFCmp(x->bld, LLVMRealOGT, a, b, "");
   return LLVMBuildSelect(x->bld, cond, a, b, "");
}

/* select3(sel0, sel1, v0, v1, v2) = sel1 ? v2 : (sel0 ? v0 : v1),
 * lp_build_select3; type-generic (float and int bit forms). */
static LLVMValueRef
txd_sel3(struct lgpu_xlate *x, LLVMValueRef sel0, LLVMValueRef sel1,
         LLVMValueRef v0, LLVMValueRef v1, LLVMValueRef v2)
{
   LLVMValueRef tmp = LLVMBuildSelect(x->bld, sel0, v0, v1, "");
   return LLVMBuildSelect(x->bld, sel1, v2, tmp, "");
}

static LLVMValueRef
txd_xor_sign(struct lgpu_xlate *x, LLVMValueRef bits)
{
   return LLVMBuildXor(x->bld, bits,
                       LLVMConstInt(int_type(x, 32), 0x80000000u,
                                    false), "");
}

/* lp_build_cube_lookup's derivative branch, transcribed: given
 * the direction coords (s, t, r) and their gradients, produce the
 * per-face 2D gradients. The major axis is the largest magnitude
 * component (z wins ties over y over x, per the compares below);
 * the minor axes are mirrored by the major axis' sign bit, and
 * the quotient rule corrects for the major-axis division:
 *   d.s = 0.5 * (d.sc - sc * d.ma / ma) / ma, likewise d.t.
 * The transform is outcome-equivalent in the configurations
 * where the native path skips it (need_derivs false): with mip
 * NONE and equal min/mag filters the lod never steers filtering,
 * and with min == max lod the selector overrides the lod. */
static void
txd_cube_derivs(struct lgpu_xlate *x, LLVMValueRef s, LLVMValueRef t,
                LLVMValueRef r, LLVMValueRef ddx[3], LLVMValueRef ddy[3],
                LLVMValueRef out_ddx[2], LLVMValueRef out_ddy[2])
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef f32 = f32_type(x);
   LLVMValueRef signmask = LLVMConstInt(i32, 0x80000000u, false);
   LLVMValueRef as = txd_fabs(x, s), at = txd_fabs(x, t),
                ar = txd_fabs(x, r);
   LLVMValueRef as_ge_at = LLVMBuildFCmp(x->bld, LLVMRealOGT, as, at, "");
   LLVMValueRef maxasat = txd_fmax(x, as, at);
   LLVMValueRef ar_ge = LLVMBuildFCmp(x->bld, LLVMRealOGE, ar, maxasat, "");

   LLVMValueRef ma = txd_sel3(x, as_ge_at, ar_ge, s, t, r);
   LLVMValueRef mai = LLVMBuildBitCast(x->bld, ma, i32, "");
   LLVMValueRef signmabit = LLVMBuildAnd(x->bld, mai, signmask, "");
   LLVMValueRef ima = LLVMBuildFDiv(x->bld, LLVMConstReal(f32, 1.0), ma, "");
   LLVMValueRef imahalf = LLVMBuildFMul(x->bld, LLVMConstReal(f32, 0.5),
                                        ima, "");
   LLVMValueRef madx = txd_sel3(x, as_ge_at, ar_ge, ddx[0], ddx[1], ddx[2]);
   LLVMValueRef mady = txd_sel3(x, as_ge_at, ar_ge, ddy[0], ddy[1], ddy[2]);

   LLVMValueRef si = LLVMBuildBitCast(x->bld, s, i32, "");
   LLVMValueRef ti = LLVMBuildBitCast(x->bld, t, i32, "");
   LLVMValueRef ri = LLVMBuildBitCast(x->bld, r, i32, "");
   LLVMValueRef dxi[3], dyi[3];
   for (unsigned i = 0; i < 3; i++) {
      dxi[i] = LLVMBuildBitCast(x->bld, ddx[i], i32, "");
      dyi[i] = LLVMBuildBitCast(x->bld, ddy[i], i32, "");
   }
   /* Mirrored minor axes (sign-bit form): for the x face
    * (s,t) = (-signma*r, -t); y face (s, signma*r); z face
    * (signma*s, -t); the same forms apply to the gradients. */
   LLVMValueRef tnegi = txd_xor_sign(x, ti), rnegi = txd_xor_sign(x, ri);
   LLVMValueRef snew[3], tnew[3], sdxnew[3], tdxnew[3], sdynew[3], tdynew[3];
   snew[0] = LLVMBuildXor(x->bld, signmabit, rnegi, "");
   tnew[0] = tnegi;
   sdxnew[0] = LLVMBuildXor(x->bld, signmabit, txd_xor_sign(x, dxi[2]), "");
   tdxnew[0] = txd_xor_sign(x, dxi[1]);
   sdynew[0] = LLVMBuildXor(x->bld, signmabit, txd_xor_sign(x, dyi[2]), "");
   tdynew[0] = txd_xor_sign(x, dyi[1]);
   snew[1] = si;
   tnew[1] = LLVMBuildXor(x->bld, signmabit, ri, "");
   sdxnew[1] = dxi[0];
   tdxnew[1] = LLVMBuildXor(x->bld, signmabit, dxi[2], "");
   sdynew[1] = dyi[0];
   tdynew[1] = LLVMBuildXor(x->bld, signmabit, dyi[2], "");
   snew[2] = LLVMBuildXor(x->bld, signmabit, si, "");
   tnew[2] = tnegi;
   sdxnew[2] = LLVMBuildXor(x->bld, signmabit, dxi[0], "");
   tdxnew[2] = txd_xor_sign(x, dxi[1]);
   sdynew[2] = LLVMBuildXor(x->bld, signmabit, dyi[0], "");
   tdynew[2] = txd_xor_sign(x, dyi[1]);

   LLVMValueRef face_s = txd_sel3(x, as_ge_at, ar_ge,
                                  snew[0], snew[1], snew[2]);
   LLVMValueRef face_t = txd_sel3(x, as_ge_at, ar_ge,
                                  tnew[0], tnew[1], tnew[2]);
   LLVMValueRef face_sdx = txd_sel3(x, as_ge_at, ar_ge,
                                    sdxnew[0], sdxnew[1], sdxnew[2]);
   LLVMValueRef face_tdx = txd_sel3(x, as_ge_at, ar_ge,
                                    tdxnew[0], tdxnew[1], tdxnew[2]);
   LLVMValueRef face_sdy = txd_sel3(x, as_ge_at, ar_ge,
                                    sdynew[0], sdynew[1], sdynew[2]);
   LLVMValueRef face_tdy = txd_sel3(x, as_ge_at, ar_ge,
                                    tdynew[0], tdynew[1], tdynew[2]);
   face_s = LLVMBuildBitCast(x->bld, face_s, f32, "");
   face_t = LLVMBuildBitCast(x->bld, face_t, f32, "");
   face_sdx = LLVMBuildBitCast(x->bld, face_sdx, f32, "");
   face_tdx = LLVMBuildBitCast(x->bld, face_tdx, f32, "");
   face_sdy = LLVMBuildBitCast(x->bld, face_sdy, f32, "");
   face_tdy = LLVMBuildBitCast(x->bld, face_tdy, f32, "");

   LLVMValueRef madxdivma = LLVMBuildFMul(x->bld, madx, ima, "");
   LLVMValueRef tmp = LLVMBuildFMul(x->bld, madxdivma, face_s, "");
   tmp = LLVMBuildFSub(x->bld, face_sdx, tmp, "");
   out_ddx[0] = LLVMBuildFMul(x->bld, tmp, imahalf, "");
   tmp = LLVMBuildFMul(x->bld, madxdivma, face_t, "");
   tmp = LLVMBuildFSub(x->bld, face_tdx, tmp, "");
   out_ddx[1] = LLVMBuildFMul(x->bld, tmp, imahalf, "");
   LLVMValueRef madydivma = LLVMBuildFMul(x->bld, mady, ima, "");
   tmp = LLVMBuildFMul(x->bld, madydivma, face_s, "");
   tmp = LLVMBuildFSub(x->bld, face_sdy, tmp, "");
   out_ddy[0] = LLVMBuildFMul(x->bld, tmp, imahalf, "");
   tmp = LLVMBuildFMul(x->bld, madydivma, face_t, "");
   tmp = LLVMBuildFSub(x->bld, face_tdy, tmp, "");
   out_ddy[1] = LLVMBuildFMul(x->bld, tmp, imahalf, "");
}

/* The explicit-gradient lod for a txd op, or NULL (with the fail
 * recorded) when a shape is outside the subset. slots[] carries
 * the staged coord bit patterns (sampled form), used for the
 * cube transform's coords. */
static LLVMValueRef
emit_txd_lod(struct lgpu_xlate *x, nir_tex_instr *t,
             LLVMValueRef img_handle, int img_slot,
             nir_src *ddx_src, nir_src *ddy_src, LLVMValueRef *slots)
{
   /* A dynamic handle's element entry carries the exact level-0
    * size this footprint query reads (dquery admission,
    * 2026-12-24); img_handle is already the element handle. */
   (void)img_slot;
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef f32 = f32_type(x);
   LLVMValueRef fd[3];
   for (unsigned i = 0; i < 3; i++)
      fd[i] = LLVMBuildSIToFP(
         x->bld,
         tex_size32_comp(x, LLVMConstInt(i32, 0, false), img_handle, i),
         f32, "");
   unsigned dims;
   switch (t->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D: dims = 1; break;
   case GLSL_SAMPLER_DIM_3D: dims = 3; break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_CUBE: dims = 2; break;
   default:
      xlate_fail(x, "txd dim outside subset");
      return NULL;
   }
   /* The gradient component count (lp_bld_nir_soa): the coord
    * components minus the array layer. */
   const unsigned nderiv = t->coord_components - (t->is_array ? 1 : 0);
   if (nderiv > 3 || (t->sampler_dim != GLSL_SAMPLER_DIM_CUBE &&
                      nderiv != dims)) {
      xlate_fail(x, "txd gradient components outside subset");
      return NULL;
   }
   LLVMValueRef ddx[3] = { NULL, NULL, NULL };
   LLVMValueRef ddy[3] = { NULL, NULL, NULL };
   for (unsigned i = 0; i < nderiv; i++) {
      ddx[i] = def_comp_as(x, ddx_src->ssa, i, true);
      ddy[i] = def_comp_as(x, ddy_src->ssa, i, true);
      if (!ddx[i] || !ddy[i]) {
         xlate_fail(x, "txd gradient source missing");
         return NULL;
      }
   }
   if (t->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
      if (nderiv != 3) {
         xlate_fail(x, "txd cube gradient components outside subset");
         return NULL;
      }
      LLVMValueRef coord[3];
      for (unsigned i = 0; i < 3; i++)
         coord[i] = LLVMBuildBitCast(x->bld, slots[i], f32, "");
      LLVMValueRef cdx[2], cdy[2];
      txd_cube_derivs(x, coord[0], coord[1], coord[2], ddx, ddy,
                      cdx, cdy);
      ddx[0] = cdx[0]; ddx[1] = cdx[1];
      ddy[0] = cdy[0]; ddy[1] = cdy[1];
   }
   LLVMValueRef rho;
   if (dims == 1) {
      LLVMValueRef m = txd_fmax(x, txd_fabs(x, ddx[0]),
                                txd_fabs(x, ddy[0]));
      rho = LLVMBuildFMul(x->bld, fd[0], m, "");
   } else {
      LLVMValueRef rx = NULL, ry = NULL;
      for (unsigned i = 0; i < dims; i++) {
         LLVMValueRef tx = LLVMBuildFMul(x->bld, fd[i], ddx[i], "");
         tx = LLVMBuildFMul(x->bld, tx, tx, "");
         LLVMValueRef ty = LLVMBuildFMul(x->bld, fd[i], ddy[i], "");
         ty = LLVMBuildFMul(x->bld, ty, ty, "");
         rx = rx ? LLVMBuildFAdd(x->bld, rx, tx, "") : tx;
         ry = ry ? LLVMBuildFAdd(x->bld, ry, ty, "") : ty;
      }
      rho = txd_fmax(x, rx, ry);
   }
   /* inf/NaN -> 0 (lp_build_is_inf_or_nan on the exponent field). */
   LLVMValueRef rbits = LLVMBuildBitCast(x->bld, rho, i32, "");
   LLVMValueRef expf = LLVMBuildAnd(x->bld, rbits,
                                    LLVMConstInt(i32, 0x7f800000u,
                                                 false), "");
   LLVMValueRef bad = LLVMBuildICmp(x->bld, LLVMIntEQ, expf,
                                    LLVMConstInt(i32, 0x7f800000u,
                                                 false), "");
   rho = LLVMBuildSelect(x->bld, bad, LLVMConstReal(f32, 0.0), rho, "");
   LLVMValueRef rho2 = dims == 1
      ? LLVMBuildFMul(x->bld, rho, rho, "") : rho;
   /* fast_log2(rho2) = (expfield - 128) + mantissa rebiased. */
   LLVMValueRef bits = LLVMBuildBitCast(x->bld, rho2, i32, "");
   LLVMValueRef e = LLVMBuildLShr(x->bld, bits,
                                  LLVMConstInt(i32, 23, false), "");
   e = LLVMBuildAnd(x->bld, e, LLVMConstInt(i32, 0xff, false), "");
   e = LLVMBuildSub(x->bld, e, LLVMConstInt(i32, 128, false), "");
   LLVMValueRef ipart = LLVMBuildSIToFP(x->bld, e, f32, "");
   LLVMValueRef mb = LLVMBuildAnd(x->bld, bits,
                                  LLVMConstInt(i32, 0x7fffffu, false), "");
   mb = LLVMBuildOr(x->bld, mb, LLVMConstInt(i32, 0x3f800000u, false), "");
   LLVMValueRef fpart = LLVMBuildBitCast(x->bld, mb, f32, "");
   LLVMValueRef fl = LLVMBuildFAdd(x->bld, ipart, fpart, "");
   return LLVMBuildFMul(x->bld, fl, LLVMConstReal(f32, 0.5), "");
}


/* nir_texop_lod (textureQueryLod) -> dquery.lodq (B-LODQ).
 * The service computes the gallivm is_lodq result from the
 * staged coordinates and the full static sampler/view state,
 * so the translator stages exactly what the native visit_tex
 * hands lp_build_sample_soa_code: the coord components in NIR
 * order (spatial, then array layer) and the comparator when
 * the instr carries one. Shapes the carriage cannot carry
 * exactly keep declining: a non-FS stage (the implicit quad
 * derivatives are a fragment concept; the warp lane order is
 * a quad order only there), the sparse form (no residency
 * channel in the pair), bias/lod/min-lod/offset/gradient
 * operands (the native sample key would consume them; the
 * lodq word has no staging for them), and dimensions with no
 * lod to query (buffer / multisample / rect). Workgroup stages
 * (CS/mesh/task) with a derivative group are admitted (deferred
 * batch, 2026-12-27): LINEAR groups are consecutive invocation
 * indices and QUADS programs get the native tid permutation in
 * the CS shim, so warp lanes are quad-ordered exactly as the
 * tex service's SoA packing assumes -- the same implicit-rho
 * path lod_op.sample already executes through. VS/TES/TCS/GS
 * lane order is not a quad; derivative_group NONE has no quad
 * semantics to query. Both keep declining by name. */
static void
xlate_tex_lodq(struct lgpu_xlate *x, nir_tex_instr *t)
{
   if (x->stage != MESA_SHADER_FRAGMENT &&
       !(lgpu_stage_workgroup(x->stage) &&
         x->nir->info.derivative_group != DERIVATIVE_GROUP_NONE)) {
      xlate_fail(x, "tex lod query outside FS subset");
      return;
   }
   if (t->is_sparse) {
      xlate_fail(x, "sparse tex lod query outside subset");
      return;
   }
   switch (t->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      break;
   default:
      xlate_fail(x, "tex lod query dim outside subset");
      return;
   }
   if (t->def.bit_size != 32 || t->def.num_components > 2) {
      xlate_fail(x, "tex lod query dest outside subset");
      return;
   }
   nir_src *coord_src = NULL, *cmp_src = NULL;
   nir_def *img_def = NULL, *samp_def = NULL;
   for (unsigned i = 0; i < t->num_srcs; i++) {
      switch (t->src[i].src_type) {
      case nir_tex_src_coord:
         coord_src = &t->src[i].src;
         break;
      case nir_tex_src_comparator:
         cmp_src = &t->src[i].src;
         break;
      case nir_tex_src_texture_handle:
         img_def = t->src[i].src.ssa;
         break;
      case nir_tex_src_sampler_handle:
         samp_def = t->src[i].src.ssa;
         break;
      default:
         xlate_fail(x, "tex lod query src outside subset");
         return;
      }
   }
   if (!coord_src || coord_src->ssa->bit_size != 32 ||
       t->coord_components > 4) {
      xlate_fail(x, "tex lod query coord outside subset");
      return;
   }
   if (t->is_shadow && !cmp_src) {
      xlate_fail(x, "shadow tex lod query without a comparator "
                    "src outside subset");
      return;
   }
   LLVMValueRef slots[16];
   LLVMValueRef zero = LLVMConstInt(int_type(x, 32), 0, false);
   for (unsigned c = 0; c < 16; c++)
      slots[c] = zero;
   unsigned pos = 0;
   for (unsigned c = 0; c < t->coord_components; c++) {
      LLVMValueRef v = def_comp_as(x, coord_src->ssa, c, true);
      if (!v) {
         xlate_fail(x, "tex lod query coord source missing");
         return;
      }
      slots[pos++] = LLVMBuildBitCast(x->bld, v, int_type(x, 32), "");
   }
   if (cmp_src) {
      LLVMValueRef cv = def_comp_as(x, cmp_src->ssa, 0, true);
      if (!cv) {
         xlate_fail(x, "tex lod query comparator source missing");
         return;
      }
      slots[pos++] = LLVMBuildBitCast(x->bld, cv, int_type(x, 32), "");
   }
   int img_slot;
   if (img_def) {
      if (img_def->index >= LGPU_MAX_DEFS ||
          x->handle_slot_img[img_def->index] < 0) {
         xlate_fail(x, "tex lod query without a traced image "
                       "handle slot");
         return;
      }
      img_slot = x->handle_slot_img[img_def->index];
   } else {
      img_slot = tex_slot_for_index(x, t->texture_index, true);
      if (img_slot < 0) {
         xlate_fail(x, "tex lod query index slot outside subset");
         return;
      }
   }
   const uint8_t shtgt = tex_shader_target(t);
   if (shtgt)
      x->tex_slots[img_slot].shader_target = shtgt;
   LLVMValueRef img_handle = tex_handle_value(x, img_slot, img_def);
   LLVMValueRef samp_handle;
   if (samp_def) {
      if (samp_def->index >= LGPU_MAX_DEFS ||
          x->handle_slot_samp[samp_def->index] < 0) {
         xlate_fail(x, "tex lod query sampler handle has no slot");
         return;
      }
      samp_handle = tex_handle_value(
         x, x->handle_slot_samp[samp_def->index], samp_def);
   } else {
      const int samp_slot =
         tex_slot_for_index(x, t->sampler_index, false);
      if (samp_slot < 0) {
         xlate_fail(x, "tex lod query sampler index slot outside "
                       "subset");
         return;
      }
      samp_handle = tex_handle_value(x, samp_slot, NULL);
   }
   LLVMValueRef out_bits[2];
   emit_dquery_lodq(x, slots, pos, img_handle, samp_handle, out_bits);
   LLVMValueRef comps[2];
   for (unsigned c = 0; c < t->def.num_components; c++)
      comps[c] = LLVMBuildBitCast(x->bld, out_bits[c], f32_type(x), "");
   def_set(x, &t->def, comps, t->def.num_components, true);
   x->uses_textures = true;
}

static void
xlate_tex(struct lgpu_xlate *x, nir_tex_instr *t)
{
   if (!lgpu_stage_admitted(x->stage)) {
      xlate_fail(x, "tex in unadmitted stage");
      return;
   }
   if (t->op == nir_texop_txs || t->op == nir_texop_query_levels ||
       t->op == nir_texop_texture_samples) {
      xlate_tex_size(x, t);
      return;
   }
   if (t->op == nir_texop_lod) {
      xlate_tex_lodq(x, t);
      return;
   }
   unsigned funct3, aux = 0;
   switch (t->op) {
   case nir_texop_tex: funct3 = LGPU_TEX_F3_SAMPLE; break;
   case nir_texop_txl: funct3 = LGPU_TEX_F3_SAMPLE_LOD; break;
   case nir_texop_txd: funct3 = LGPU_TEX_F3_SAMPLE_LOD; break;
   case nir_texop_txb: funct3 = LGPU_TEX_F3_SAMPLE_BIAS; break;
   case nir_texop_tg4:
      funct3 = LGPU_TEX_F3_GATHER;
      aux = t->component;
      break;
   case nir_texop_txf: funct3 = LGPU_TEX_F3_FETCH; break;
   case nir_texop_txf_ms: funct3 = LGPU_TEX_F3_FETCH; break;
   default:
      xlate_fail(x, "tex op outside S3 subset");
      return;
   }
   const bool is_txd = t->op == nir_texop_txd;
   /* Sparse forms emit in the stex group (pinned 2026-12-07):
    * the funct3/aux selection above is the tex-mirrored one, and
    * the residency code comes back at f[base+4] as the def's
    * last component. */
   const bool sparse = t->is_sparse;
   switch (t->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
   case GLSL_SAMPLER_DIM_BUF:
      break;
   case GLSL_SAMPLER_DIM_MS:
      if (t->op != nir_texop_txf_ms) {
         xlate_fail(x, "non-2D tex outside S3 subset");
         return;
      }
      break;
   default:
      xlate_fail(x, "non-2D tex outside S3 subset");
      return;
   }
   if (t->def.bit_size != 32 ||
       t->def.num_components > 4 + (sparse ? 1 : 0)) {
      xlate_fail(x, "tex dest outside S3 subset");
      return;
   }
   const unsigned ntexel = t->def.num_components - (sparse ? 1 : 0);
   nir_src *coord_src = NULL, *lod_src = NULL, *off_src = NULL,
           *ms_src = NULL, *cmp_src = NULL, *minlod_src = NULL,
           *ddx_src = NULL, *ddy_src = NULL;
   nir_def *img_def = NULL, *samp_def = NULL;
   for (unsigned i = 0; i < t->num_srcs; i++) {
      switch (t->src[i].src_type) {
      case nir_tex_src_coord:
         coord_src = &t->src[i].src;
         break;
      case nir_tex_src_offset:
         off_src = &t->src[i].src;
         break;
      case nir_tex_src_ms_index:
         ms_src = &t->src[i].src;
         break;
      case nir_tex_src_ddx:
         ddx_src = &t->src[i].src;
         break;
      case nir_tex_src_ddy:
         ddy_src = &t->src[i].src;
         break;
      case nir_tex_src_comparator:
         cmp_src = &t->src[i].src;
         break;
      case nir_tex_src_lod:
         if (funct3 != LGPU_TEX_F3_SAMPLE_LOD &&
             funct3 != LGPU_TEX_F3_FETCH) {
            xlate_fail(x, "tex lod src on non-lod op");
            return;
         }
         lod_src = &t->src[i].src;
         break;
      case nir_tex_src_min_lod:
         /* Sampled forms only: the presence channel is the
          * word's aux MINLOD flag (ruling, 2026-12-14), which
          * gather cannot carry (its aux is the component
          * selector) and fetch/load have no use for. */
         if (funct3 != LGPU_TEX_F3_SAMPLE &&
             funct3 != LGPU_TEX_F3_SAMPLE_LOD &&
             funct3 != LGPU_TEX_F3_SAMPLE_BIAS) {
            xlate_fail(x, "tex min-lod src on non-sampled op");
            return;
         }
         minlod_src = &t->src[i].src;
         break;
      case nir_tex_src_bias:
         if (funct3 != LGPU_TEX_F3_SAMPLE_BIAS) {
            xlate_fail(x, "tex bias src on non-bias op");
            return;
         }
         lod_src = &t->src[i].src;
         break;
      case nir_tex_src_texture_handle:
         /* Handles come from the param block (one qword per slot),
          * not from evaluating these srcs (their defs are skipped
          * by the walk); the slot was assigned in the pre-pass. */
         img_def = t->src[i].src.ssa;
         break;
      case nir_tex_src_sampler_handle:
         samp_def = t->src[i].src.ssa;
         break;
      default:
         xlate_fail(x, "tex src outside S3 subset");
         return;
      }
   }
   if (!coord_src || coord_src->ssa->bit_size != 32) {
      xlate_fail(x, "tex coord outside S3 subset");
      return;
   }
   if (is_txd && (!ddx_src || !ddy_src)) {
      xlate_fail(x, "txd gradient src missing");
      return;
   }
   if (t->is_shadow && !cmp_src) {
      /* Old-style shadow (the comparator packed into the coord's
       * last component) is not produced by the SPIR-V/GLSL
       * builders; only the separate comparator src form is staged. */
      xlate_fail(x, "shadow tex without a comparator src outside subset");
      return;
   }
   const bool is_fetch = funct3 == LGPU_TEX_F3_FETCH;
   /* SPR source-slot layout (slot table sections 0..4), packed
    * by presence in canonical order: spatial coordinates in
    * dimension order, the array layer immediately after them
    * (NIR's coord components are already in exactly that
    * order), then the lod/bias scalar (sample_lod/sample_bias)
    * or the level/sample-index scalar (fetch), then the shadow
    * comparator, then the min-lod (sampled forms carrying one;
    * its presence is flagged in the word's aux, not derivable
    * from the layout), then the texel offsets. The interpreter
    * callback computes the same positions from the form and
    * the descriptor target. The 1D-array layer move the old
    * x-group staging needed is the callback's business now: the
    * SPR layout carries NIR's order verbatim. */
   LLVMValueRef slots[16];
   LLVMValueRef zero = LLVMConstInt(int_type(x, 32), 0, false);
   for (unsigned c = 0; c < 16; c++)
      slots[c] = zero;
   unsigned pos = 0;
   int lod_slot = -1;
   for (unsigned c = 0; c < t->coord_components; c++) {
      LLVMValueRef v = def_comp_as(x, coord_src->ssa, c, !is_fetch);
      if (!v) {
         xlate_fail(x, "tex coord source missing");
         return;
      }
      slots[pos++] = is_fetch ? v
                              : LLVMBuildBitCast(x->bld, v,
                                                 int_type(x, 32), "");
   }
   const bool lod_operand = funct3 == LGPU_TEX_F3_SAMPLE_LOD ||
                            funct3 == LGPU_TEX_F3_SAMPLE_BIAS ||
                            is_fetch;
   if (t->op == nir_texop_txf_ms) {
      /* The sample index rides the level/sample slot (slot
       * table section 4: one slot serves both post-coordinate
       * roles; the descriptor decides which it is). */
      if (!ms_src) {
         xlate_fail(x, "tex ms index src missing");
         return;
      }
      LLVMValueRef v = def_comp_as(x, ms_src->ssa, 0, false);
      if (!v) {
         xlate_fail(x, "tex ms index source missing");
         return;
      }
      slots[pos++] = v;
   } else if (lod_operand) {
      if (is_txd) {
         /* The lod is computed from the gradient operands once
          * the image handle is resolved (emit_txd_lod needs it
          * for the level-0 size query); stage a placeholder here
          * and overwrite the slot below. */
         lod_slot = (int)pos;
         slots[pos++] = zero;
      } else {
         if (!lod_src) {
            xlate_fail(x, "tex lod/bias src missing");
            return;
         }
         LLVMValueRef v = def_comp_as(x, lod_src->ssa, 0, !is_fetch);
         if (!v) {
            xlate_fail(x, "tex lod source missing");
            return;
         }
         slots[pos++] = is_fetch ? v
                                 : LLVMBuildBitCast(x->bld, v,
                                                    int_type(x, 32), "");
      }
   }
   if (cmp_src) {
      LLVMValueRef cv = def_comp_as(x, cmp_src->ssa, 0, true);
      if (!cv) {
         xlate_fail(x, "tex comparator source missing");
         return;
      }
      slots[pos++] =
         LLVMBuildBitCast(x->bld, cv, int_type(x, 32), "");
   }
   if (minlod_src) {
      LLVMValueRef v = def_comp_as(x, minlod_src->ssa, 0, true);
      if (!v) {
         xlate_fail(x, "tex min-lod source missing");
         return;
      }
      slots[pos++] =
         LLVMBuildBitCast(x->bld, v, int_type(x, 32), "");
      aux |= LGPU_TEX_AUX_MINLOD;
   }
   const unsigned off_pos = pos;
   if (off_src) {
      if (off_src->ssa->bit_size != 32 ||
          off_src->ssa->num_components > 3) {
         xlate_fail(x, "tex offset outside S3 subset");
         return;
      }
      for (unsigned c = 0; c < off_src->ssa->num_components; c++) {
         LLVMValueRef v = def_comp_as(x, off_src->ssa, c, false);
         if (!v) {
            xlate_fail(x, "tex offset source missing");
            return;
         }
         slots[pos++] = v;
      }
   }
   /* Stage through off_pos+2 (zeros where the op carries no
    * offset component): the callback probes three offset slots
    * at the computed position to decide the OFFSETS key, so
    * those slots must carry defined values. */
   unsigned nslots = pos < off_pos + 3 ? off_pos + 3 : pos;
   if (nslots > 16) {
      xlate_fail(x, "tex slot layout over two banks");
      return;
   }
   int img_slot;
   if (img_def) {
      if (img_def->index >= LGPU_MAX_DEFS ||
          x->handle_slot_img[img_def->index] < 0) {
         xlate_fail(x, "tex without a traced image handle slot");
         return;
      }
      img_slot = x->handle_slot_img[img_def->index];
   } else {
      /* Index form (gates item 9): no handle srcs; the instr
       * names its texture unit directly. */
      img_slot = tex_slot_for_index(x, t->texture_index, true);
      if (img_slot < 0) {
         xlate_fail(x, "tex index slot outside subset");
         return;
      }
   }
   const uint8_t shtgt = tex_shader_target(t);
   if (shtgt)
      x->tex_slots[img_slot].shader_target = shtgt;
   LLVMValueRef img_handle = tex_handle_value(x, img_slot, img_def);
   if (is_txd) {
      LLVMValueRef lod = emit_txd_lod(x, t, img_handle, img_slot,
                                      ddx_src, ddy_src, slots);
      if (!lod)
         return;
      slots[lod_slot] = LLVMBuildBitCast(x->bld, lod,
                                         int_type(x, 32), "");
   }
   LLVMValueRef samp_handle;
   if (samp_def) {
      if (samp_def->index >= LGPU_MAX_DEFS ||
          x->handle_slot_samp[samp_def->index] < 0) {
         xlate_fail(x, "tex sampler handle has no slot");
         return;
      }
      samp_handle = tex_handle_value(
         x, x->handle_slot_samp[samp_def->index], samp_def);
   } else if (is_fetch) {
      /* nir_texop_txf needs no sampler: pass handle 0; the
       * callback never dereferences the sampler staging
       * register for fetch. */
      samp_handle = LLVMConstInt(int_type(x, 32), 0, false);
   } else {
      /* Index form (gates item 9): no sampler handle src; the
       * instr names its sampler unit directly.  The two
       * indices are independent fields (the native JIT indexes
       * the texture and sampler arrays separately); in the
       * TGSI programs that produce this form they are equal,
       * ttn assigning one register index to both. */
      const int samp_slot =
         tex_slot_for_index(x, t->sampler_index, false);
      if (samp_slot < 0) {
         xlate_fail(x, "tex sampler index slot outside subset");
         return;
      }
      samp_handle = tex_handle_value(x, samp_slot, NULL);
   }
   LLVMValueRef out_bits[4];
   LLVMValueRef residency_bits = NULL;
   if (sparse)
      emit_tex_sparse(x, funct3, aux, slots, nslots,
                      img_handle, samp_handle, out_bits, &residency_bits);
   else
      emit_tex(x, funct3, aux, slots, nslots,
               img_handle, samp_handle, out_bits);
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < ntexel; c++)
      comps[c] = is_fetch ? out_bits[c]
                          : LLVMBuildBitCast(x->bld, out_bits[c],
                                             f32_type(x), "");
   if (sparse)
      /* The residency code is the def's last component (the NIR
       * sparse layout): an integer value, delivered as the raw
       * bits read back from destination bank slot 4. */
      comps[ntexel] = residency_bits;
   def_set(x, &t->def, comps, t->def.num_components, !is_fetch);
   x->uses_textures = true;
}

/* Bindless image intrinsics take their image handle as src[0]:
 * for the handle prepass that src is a plumbing use, exactly like
 * a tex instruction's handle srcs. (bindless_image_store/atomic
 * have no def, so without this their src[0] uses counted as
 * non-plumbing and broke the plumbing fixed point for every
 * handle chain feeding them.) */
static bool
is_bindless_image_intrinsic(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_bindless_image_samples:
   case nir_intrinsic_bindless_image_texel_address:
      return true;
   default:
      return false;
   }
}

/* Pre-pass: collect the SSA defs of tex handle srcs and verify they
 * have no uses outside tex handle srcs. */
struct lgpu_handle_use_chk {
   struct lgpu_xlate *x;
   unsigned *uses_total;
   unsigned *uses_nonplumbing;
   bool user_plumbing;
   nir_src *plumbing_src; /* one src (an image handle) counted as
                           * a plumbing use even in a real instr */
};

static bool
lgpu_handle_use_cb(nir_src *src, void *state)
{
   struct lgpu_handle_use_chk *chk = state;
   nir_def *d = src->ssa;
   if (d && d->index < LGPU_MAX_DEFS) {
      chk->uses_total[d->index]++;
      if (!chk->user_plumbing && src != chk->plumbing_src)
         chk->uses_nonplumbing[d->index]++;
   }
   return true;
}

static int
lgpu_instr_def_index(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_def *d = &nir_instr_as_alu(instr)->def;
      return d->index < LGPU_MAX_DEFS ? (int)d->index : -1;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
      if (!ii->def.num_components)
         return -1;
      return ii->def.index < LGPU_MAX_DEFS ? (int)ii->def.index : -1;
   }
   case nir_instr_type_load_const: {
      nir_def *d = &nir_instr_as_load_const(instr)->def;
      return d->index < LGPU_MAX_DEFS ? (int)d->index : -1;
   }
   case nir_instr_type_tex: {
      nir_def *d = &nir_instr_as_tex(instr)->def;
      return d->index < LGPU_MAX_DEFS ? (int)d->index : -1;
   }
   default:
      return -1;
   }
}

/* The def an instruction defines, or NULL when it defines none. */
static nir_def *
lgpu_instr_def_ptr(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
      return &nir_instr_as_alu(instr)->def;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
      return ii->def.num_components ? &ii->def : NULL;
   }
   case nir_instr_type_load_const:
      return &nir_instr_as_load_const(instr)->def;
   case nir_instr_type_tex:
      return &nir_instr_as_tex(instr)->def;
   default:
      return NULL;
   }
}

/* The operand a read_first_invocation handle wraps, or the def
 * itself (descriptor_heap admission): nir_lower_non_uniform_access
 * wraps the whole 64-bit heap handle in an RFI + ieq loop, even
 * for a static handle, so the handle seed's producer is the RFI
 * intrinsic and the traceable chain is its operand.  The RFI
 * materialises as an ordinary value (its ieq loop executes as
 * written; the materialised handle is GPU-form, the heap copy's
 * address plus offset, so no host pointer leaks) and the tex
 * consumer reads the param slot plus the per-lane index the
 * operand chain traces. */
static nir_def *
unwrap_rfi_handle(nir_def *def)
{
   for (unsigned depth = 0; def && depth < 4; depth++) {
      nir_instr *instr = nir_def_instr(def);
      if (!instr || instr->type != nir_instr_type_intrinsic ||
          nir_instr_as_intrinsic(instr)->intrinsic !=
             nir_intrinsic_read_first_invocation)
         break;
      def = nir_instr_as_intrinsic(instr)->src[0].ssa;
   }
   return def;
}

/* Trace a bindless handle def back to the descriptor it points at:
 * a chain of constant iadds bottoming out at a
 * load_const_buf_base_addr_lvp intrinsic. Yields the constant-buffer
 * index and the total byte offset of the descriptor inside it (the
 * handle value is constants[cbuf].base + offset at run time).
 * Anything else — a non-constant addend, a different producer —
 * fails the trace and the caller declines the variant. */
static bool
trace_handle_def(nir_def *def, unsigned depth,
                 unsigned *out_cbuf, uint64_t *out_offset)
{
   if (!def || depth > 8)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (!instr)
      return false;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
      if (ii->intrinsic != nir_intrinsic_load_const_buf_base_addr_lvp)
         return false;
      if (!nir_src_is_const(ii->src[0]))
         return false;
      const uint64_t idx = nir_src_as_uint(ii->src[0]);
      if (idx >= LP_MAX_TGSI_CONST_BUFFERS)
         return false;
      *out_cbuf = (unsigned)idx;
      *out_offset = 0;
      return true;
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_iadd)
         return false;
      const bool c0 = nir_src_is_const(alu->src[0].src);
      const bool c1 = nir_src_is_const(alu->src[1].src);
      if (c0 == c1)
         return false; /* exactly one side must be the traced chain */
      const unsigned chain = c0 ? 1 : 0;
      if (alu->src[chain].swizzle[0] != 0)
         return false;
      const uint64_t addend =
         nir_src_as_uint(alu->src[chain ^ 1].src);
      unsigned cbuf;
      uint64_t off;
      if (!trace_handle_def(alu->src[chain].src.ssa, depth + 1,
                            &cbuf, &off))
         return false;
      *out_cbuf = cbuf;
      *out_offset = off + addend;
      return true;
   }
   return false;
}

/* Clear a successfully traced handle def and every def on its
 * trace chain (the constant iadds down to the base intrinsic)
 * from the plumbing set, so emit_instr materialises them as
 * ordinary values.  Mirrors trace_handle_def's walk; call only
 * after the trace succeeded. */
static void
unforce_handle_chain(nir_def *def, bool *plumbing)
{
   for (unsigned depth = 0; def && depth <= 8; depth++) {
      if (def->index < LGPU_MAX_DEFS)
         plumbing[def->index] = false;
      nir_instr *instr = nir_def_instr(def);
      if (!instr || instr->type != nir_instr_type_alu)
         return;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_iadd)
         return;
      const bool c0 = nir_src_is_const(alu->src[0].src);
      const bool c1 = nir_src_is_const(alu->src[1].src);
      if (c0 == c1)
         return;
      def = alu->src[c0 ? 1 : 0].src.ssa;
   }
}

/* Dynamic handle trace (gates item 4): like trace_handle_def, but
 * the chain may carry non-constant terms of the form idx*S (or
 * idx<<log2(S)): the address arithmetic lavapipe's layout
 * lowering emits for a dynamically-indexed descriptor array
 * element, cbuf_base + K + idx*S.  A second term at the same
 * stride is the descriptor_heap binding_mapping form (mapping
 * index + indirect index, each scaled); the tex use sums both
 * index defs.  Yields the constant-buffer
 * index, the total constant offset K (element 0's offset for this
 * handle kind), the element stride S, and the index SSA defs.
 * The index candidate must not be a scaled
 * subexpression (imul(imul(i,2),48) is (2i)*48, not i*96):
 * load/intrinsic/phi results and value-arithmetic ALU results
 * (ior/iadd/isub/iand/ixor/bcsel/mov -- the index arithmetic
 * descriptorset_random walks descriptors with) are admitted,
 * imul/ishl producers still decline, and the caller validates
 * the traced stride against the handle kind so a decomposed
 * chain like (3i)*32 for a combined sampler fails the
 * stride/kind check instead of publishing a wrong run. */
struct lgpu_dyn_acc {
   bool failed;
   bool base_found;
   unsigned cbuf;
   uint64_t konst;
   bool dyn_found;
   nir_def *idx;
   nir_def *idx2;
   nir_def *byte_idx;
   uint64_t stride;
};

static void
trace_dyn_walk(struct lgpu_dyn_acc *a, nir_def *def, unsigned depth)
{
   if (a->failed)
      return;
   if (!def || depth > 10 || def->index >= LGPU_MAX_DEFS) {
      a->failed = true;
      return;
   }
   nir_instr *instr = nir_def_instr(def);
   if (!instr) {
      a->failed = true;
      return;
   }
   if (instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      a->konst += nir_const_value_as_uint(lc->value[0],
                                          lc->def.bit_size);
      return;
   }
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
      if (ii->intrinsic != nir_intrinsic_load_const_buf_base_addr_lvp) {
         /* One unscaled byte-offset term (descriptor_heap
          * unaligned): the mapping value loaded from push data,
          * an indirect buffer, or the shader record is already
          * a byte offset into the heap. */
         if (!a->byte_idx &&
             (ii->intrinsic == nir_intrinsic_load_ubo ||
              ii->intrinsic == nir_intrinsic_load_ssbo ||
              ii->intrinsic == nir_intrinsic_load_global ||
              ii->intrinsic ==
                 nir_intrinsic_load_global_constant)) {
            a->byte_idx = def;
            return;
         }
         a->failed = true;
         return;
      }
      if (a->base_found || !nir_src_is_const(ii->src[0])) {
         a->failed = true;
         return;
      }
      const uint64_t cbuf = nir_src_as_uint(ii->src[0]);
      if (cbuf >= LP_MAX_TGSI_CONST_BUFFERS) {
         a->failed = true;
         return;
      }
      a->base_found = true;
      a->cbuf = (unsigned)cbuf;
      return;
   }
   if (instr->type != nir_instr_type_alu) {
      a->failed = true;
      return;
   }
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
      if (alu->src[0].swizzle[0] != 0) {
         a->failed = true;
         return;
      }
      trace_dyn_walk(a, alu->src[0].src.ssa, depth + 1);
      return;
   case nir_op_u2u64:
   case nir_op_i2i64:
   case nir_op_u2u32:
   case nir_op_i2i32:
      trace_dyn_walk(a, alu->src[0].src.ssa, depth + 1);
      return;
   case nir_op_iadd:
      trace_dyn_walk(a, alu->src[0].src.ssa, depth + 1);
      trace_dyn_walk(a, alu->src[1].src.ssa, depth + 1);
      return;
   case nir_op_imul:
   case nir_op_ishl: {
      /* A second scaled term is admitted only at the same
       * stride (descriptor_heap binding_mapping: the mapping
       * index and the indirect index each scale by the
       * descriptor stride and sum); a third, or a different
       * stride, is a decomposed scaling and declines. */
      if (a->idx2) {
         a->failed = true;
         return;
      }
      const bool c0 = nir_src_is_const(alu->src[0].src);
      const bool c1 = nir_src_is_const(alu->src[1].src);
      if (c0 == c1) {
         a->failed = true;
         return;
      }
      const unsigned term = c0 ? 1 : 0;
      const uint64_t k = nir_src_as_uint(alu->src[term ^ 1].src);
      nir_def *idx = alu->src[term].src.ssa;
      nir_instr *idx_instr = idx ? nir_def_instr(idx) : NULL;
      bool idx_ok = idx && idx->index < LGPU_MAX_DEFS &&
                    alu->src[term].swizzle[0] == 0 && idx_instr;
      if (idx_ok && idx_instr->type == nir_instr_type_alu) {
         switch (nir_instr_as_alu(idx_instr)->op) {
         case nir_op_ior:
         case nir_op_iadd:
         case nir_op_isub:
         case nir_op_iand:
         case nir_op_ixor:
         case nir_op_bcsel:
         case nir_op_mov:
            break;
         default:
            idx_ok = false;
            break;
         }
      }
      if (!idx_ok) {
         a->failed = true;
         return;
      }
      const uint64_t stride = alu->op == nir_op_imul
                                 ? k
                                 : (k < 32 ? (uint64_t)1 << k : 0);
      if (stride == 0 || (a->dyn_found && stride != a->stride)) {
         a->failed = true;
         return;
      }
      if (a->dyn_found)
         a->idx2 = idx;
      else
         a->idx = idx;
      a->dyn_found = true;
      a->stride = stride;
      return;
   }
   default:
      a->failed = true;
      return;
   }
}

static bool
trace_handle_def_dyn(nir_def *def, unsigned *out_cbuf,
                     uint64_t *out_offset, uint64_t *out_stride,
                     nir_def **out_idx, nir_def **out_idx2,
                     nir_def **out_byte)
{
   struct lgpu_dyn_acc a = { 0 };
   trace_dyn_walk(&a, def, 0);
   if (a.failed || !a.base_found || !a.dyn_found ||
       a.konst > UINT32_MAX || a.stride < 16 ||
       a.stride > UINT32_MAX)
      return false;
   *out_cbuf = a.cbuf;
   *out_offset = a.konst;
   *out_stride = a.stride;
   *out_idx = a.idx;
   if (out_idx2)
      *out_idx2 = a.idx2;
   if (out_byte)
      *out_byte = a.byte_idx;
   return true;
}

/* The declared size of the shader's descriptor array binding for
 * dynamic slots, or 0 when the link cannot be made: a dynamic
 * descriptor-array chain can only arise from an array-typed
 * sampler/image variable, so when the shader carries exactly one
 * such variable, every dynamic chain in it belongs to that
 * variable and its GLSL array size is the binding's declared
 * size.  Zero or several such variables leave the link ambiguous
 * and dynamic chains decline. */
static uint32_t
lgpu_dyn_array_size(struct lgpu_xlate *x)
{
   unsigned found = 0;
   uint32_t size = 0;
   nir_foreach_variable_with_modes(var, x->nir, nir_var_uniform) {
      const struct glsl_type *t = var->type;
      if (!glsl_type_is_array(t))
         continue;
      const struct glsl_type *elem = glsl_without_array(t);
      if (!glsl_type_is_sampler(elem) && !glsl_type_is_image(elem))
         continue;
      found++;
      size = glsl_get_aoa_size(t);
   }
   return found == 1 ? size : 0;
}

/* Dedupe a dynamically-traced array binding into the slot table:
 * keyed by (cbuf, element-0 offset, kind, stride) -- the index
 * is per-use and lives on the handle def, not the slot.
 *
 * Canonical form (canonical && count == 0): when the program's
 * exact handle identities exceed the slot cap, count==0 chains
 * of one (cbuf, kind, storage form, stride) merge into a wide
 * slot keyed by the offset residue; *bias_out receives the
 * chain's constant element bias.  The storage form is part of
 * the canonical identity because a merged sampled slot and a
 * merged storage slot publish different entries for the same
 * positions and must not collide into the sampled/storage
 * conflict the exact form declines on. */
static int
tex_slot_for_dyn(struct lgpu_xlate *x, unsigned cbuf, uint64_t offset,
                 bool is_image, uint64_t stride, uint32_t count,
                 bool canonical, bool is_storage,
                 uint32_t *bias_out)
{
   if (offset > UINT32_MAX || stride > UINT32_MAX || !stride)
      return -1;
   const bool wide = canonical && count == 0;
   const uint32_t slot_off = wide ? (uint32_t)(offset % stride)
                                  : (uint32_t)offset;
   *bias_out = wide ? (uint32_t)(offset / stride) : 0;
   for (unsigned s = 0; s < x->nr_tex_slots; s++)
      if (x->tex_slots[s].is_dynamic &&
          x->tex_slots[s].dyn_wide == wide &&
          x->tex_slots[s].cbuf_idx == cbuf &&
          x->tex_slots[s].offset == slot_off &&
          x->tex_slots[s].is_image == is_image &&
          (!wide || x->tex_slots[s].is_storage == is_storage) &&
          x->tex_slots[s].dyn_stride == (uint32_t)stride &&
          x->tex_slots[s].dyn_count == count)
         return (int)s;
   if (x->nr_tex_slots >= LP_LGPU_MAX_TEX_SLOTS)
      return -1;
   const unsigned s = x->nr_tex_slots++;
   x->tex_slots[s].cbuf_idx = (uint8_t)cbuf;
   x->tex_slots[s].offset = slot_off;
   x->tex_slots[s].is_image = is_image;
   x->tex_slots[s].is_storage = wide && is_storage;
   x->tex_slots[s].is_dynamic = true;
   x->tex_slots[s].dyn_stride = (uint32_t)stride;
   x->tex_slots[s].dyn_count = count;
   x->tex_slots[s].dyn_wide = wide;
   return (int)s;
}

/* Dedupe a traced (cbuf, offset, kind) triple into the program's
 * slot table; returns the slot index or -1 when the table is full. */
static int
tex_slot_for(struct lgpu_xlate *x, unsigned cbuf, uint64_t offset,
             bool is_image)
{
   if (offset > UINT32_MAX)
      return -1;
   for (unsigned s = 0; s < x->nr_tex_slots; s++)
      if (!x->tex_slots[s].is_dynamic &&
          !x->tex_slots[s].is_fb_output &&
          x->tex_slots[s].cbuf_idx == cbuf &&
          x->tex_slots[s].offset == (uint32_t)offset &&
          x->tex_slots[s].is_image == is_image)
         return (int)s;
   if (x->nr_tex_slots >= LP_LGPU_MAX_TEX_SLOTS)
      return -1;
   const unsigned s = x->nr_tex_slots++;
   x->tex_slots[s].cbuf_idx = (uint8_t)cbuf;
   x->tex_slots[s].offset = (uint32_t)offset;
   x->tex_slots[s].is_image = is_image;
   return (int)s;
}

/* Count the program's distinct exact handle identities (static
 * (cbuf, offset, kind) and dynamic (cbuf, offset, kind, stride,
 * count)) over every tex handle src and bindless image intrinsic,
 * mirroring the resolution loops in collect_tex_handles.  The
 * count selects the canonical wide-slot form: only a program
 * whose exact identities exceed the param-area slot cap merges
 * its count==0 dynamic chains, so every program that translates
 * today keeps the identical slot table and emission.  Returns
 * early once the cap is exceeded. */
static unsigned
count_exact_handle_slots(struct lgpu_xlate *x, uint32_t dyn_size)
{
   struct {
      unsigned cbuf;
      uint64_t offset;
      uint64_t stride; /* 0 = static */
      uint32_t count;
      bool is_image;
   } keys[LP_LGPU_MAX_TEX_SLOTS + 1];
   unsigned n = 0;
   nir_foreach_function(func_, x->nir) if (func_->impl)
   nir_foreach_block(block, func_->impl) {
      nir_foreach_instr(instr, block) {
         nir_def *defs[2];
         bool images[2];
         unsigned ndefs = 0;
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *t = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < t->num_srcs && ndefs < 2; i++) {
               if (t->src[i].src_type == nir_tex_src_texture_handle ||
                   t->src[i].src_type == nir_tex_src_sampler_handle) {
                  defs[ndefs] = t->src[i].src.ssa;
                  images[ndefs] =
                     t->src[i].src_type == nir_tex_src_texture_handle;
                  ndefs++;
               }
            }
         } else if (is_bindless_image_intrinsic(instr)) {
            defs[0] = nir_instr_as_intrinsic(instr)->src[0].ssa;
            images[0] = true;
            ndefs = 1;
         }
         for (unsigned k = 0; k < ndefs; k++) {
            nir_def *d = defs[k];
            if (!d || d->index >= LGPU_MAX_DEFS)
               continue;
            nir_def *chain = unwrap_rfi_handle(d);
            unsigned cbuf;
            uint64_t off, stride = 0;
            uint32_t count = 0;
            nir_def *idx_dummy;
            if (trace_handle_def(chain, 0, &cbuf, &off)) {
               /* static identity */
            } else if (trace_handle_def_dyn(chain, &cbuf, &off,
                                            &stride, &idx_dummy,
                                            NULL, NULL)) {
               count = dyn_size;
            } else {
               continue; /* declines at resolution regardless */
            }
            bool seen = false;
            for (unsigned i = 0; i < n; i++)
               if (keys[i].cbuf == cbuf && keys[i].offset == off &&
                   keys[i].stride == stride &&
                   keys[i].count == count &&
                   keys[i].is_image == images[k]) {
                  seen = true;
                  break;
               }
            if (!seen) {
               keys[n].cbuf = cbuf;
               keys[n].offset = off;
               keys[n].stride = stride;
               keys[n].count = count;
               keys[n].is_image = images[k];
               if (++n > LP_LGPU_MAX_TEX_SLOTS)
                  return n;
            }
         }
      }
   }
   return n;
}

/* Count, for every def, its total uses and its non-plumbing uses
 * under the given plumbing set.  A use is plumbing when the using
 * instruction is itself plumbing, when it is a tex handle src, or
 * when it is the handle src (src[0]) of a bindless image
 * intrinsic. */
static void
count_handle_uses(struct lgpu_xlate *x,
                  const bool *plumbing, unsigned *uses_total,
                  unsigned *uses_nonplumbing)
{
   memset(uses_total, 0, LGPU_MAX_DEFS * sizeof(unsigned));
   memset(uses_nonplumbing, 0, LGPU_MAX_DEFS * sizeof(unsigned));
   nir_foreach_function(func_, x->nir) if (func_->impl) nir_foreach_block(block, func_->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *t = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < t->num_srcs; i++) {
               if (t->src[i].src_type == nir_tex_src_texture_handle ||
                   t->src[i].src_type == nir_tex_src_sampler_handle)
                  continue; /* ok use */
               nir_def *d = t->src[i].src.ssa;
               if (d && d->index < LGPU_MAX_DEFS) {
                  uses_total[d->index]++;
                  uses_nonplumbing[d->index]++;
               }
            }
            continue;
         }
         const int di = lgpu_instr_def_index(instr);
         struct lgpu_handle_use_chk chk = {
            x, uses_total, uses_nonplumbing,
            di >= 0 && plumbing[di],
            is_bindless_image_intrinsic(instr)
               ? &nir_instr_as_intrinsic(instr)->src[0]
               : NULL,
         };
         nir_foreach_src(instr, lgpu_handle_use_cb, &chk);
      }
   }
}

/* A dynamic chain's stride must be a descriptor size for its
 * handle kind: image 64 (image descriptor) or 96 (combined /
 * mutable element), sampler 32 or 96.  Anything else is a
 * decomposed scaling, a planar binding (planes x size), or a
 * kind confusion, and declines rather than publishing a wrong
 * run; the launch-time extent lookup re-validates stride and
 * kind against the bound set exactly.  A descriptor-heap
 * constant buffer (CB1 resource, CB2 sampler, CB3 embedded;
 * descriptor_heap admission) admits the non-packed heap
 * strides instead: any multiple of 8 at least the descriptor
 * size (image 64, sampler 32), because the heap layout pads
 * each descriptor to the app's stride.  The publish side
 * re-validates: a noted descriptor set at a heap CB still
 * resolves (or refuses) by its noted extent exactly, and only
 * an un-noted heap resolves by heap extent, with every
 * published position's functions field validated by registry
 * membership before it is dereferenced. */
static bool
dyn_stride_kind_ok(bool is_image, uint64_t stride, unsigned cbuf)
{
   if (is_image ? (stride == 64 || stride == 96)
                : (stride == 32 || stride == 96))
      return true;
   if (cbuf < 1 || cbuf > 3 || (stride & 7))
      return false;
   return stride >= (is_image ? 64 : 32);
}

/* ------------------------------------------------------------------ */
/* RFI-loop collapse (descriptor_indexing in_loop, 2026-12-27):       */
/* nir_lower_non_uniform_access wraps a non-uniform read in           */
/*   loop { if (read_first_invocation(idx) == idx) { access; break; } } */
/* so the access runs once per distinct index in the subgroup.  The  */
/* LGPU tex/image/ubo services already take the index per lane        */
/* (dynamic tex slots read the traced index def at the use site,      */
/* load_ubo computes its address per lane, a dead lane's load miss    */
/* returns zero under ruling A), so for a read-only access the loop   */
/* is pure overhead: executing the access once with each lane's own   */
/* index yields exactly the value the loop's break delivered to that  */
/* lane.  Nested inside a user loop in FS that overhead is the whole  */
/* cost (measured gate-disabled: minutes per descriptor_indexing      */
/* in_loop case against ~1 s native), which is why the translator     */
/* declines the nested form; collapsing the loop on the clone         */
/* retires the shape instead of declining it.                         */
/*                                                                    */
/* The collapse is bounded to the generated shape, read-only forms,   */
/* FS, nested inside a user loop (the gated population; a top-level   */
/* RFI loop keeps its existing program words):                        */
/*  - body is exactly [RFI/ieq head block, if, empty tail block],     */
/*    then-list one block ending in break, else-list one empty block; */
/*  - head carries only read_first_invocation + ieq/iand compares;    */
/*  - then-block carries only tex, read-only intrinsics (load_ubo,    */
/*    image load/query family, load_const_buf_base_addr_lvp), alu     */
/*    and load_const -- no store, atomic, barrier or jump but break;  */
/*  - every RFI operand is convergent or flat-input-derived, so a     */
/*    helper/demoted lane's index equals a live lane's in its quad    */
/*    and cannot select a descriptor no live lane selected (the tex   */
/*    service faults a bad handle on a dead lane; it does not forgive */
/*    it the way load_mem does).  A divergent interpolated index      */
/*    keeps the loop, and the nested-loop gate declines it as today.  */
/* Anything outside the bound is left untouched.                      */
/* ------------------------------------------------------------------ */

static bool
lgpu_rfi_readonly_intrinsic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_const_buf_base_addr_lvp:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_bindless_image_samples:
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_levels:
   case nir_intrinsic_image_samples:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_levels:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_heap_load:
   case nir_intrinsic_image_heap_sparse_load:
   case nir_intrinsic_image_heap_size:
   case nir_intrinsic_image_heap_levels:
   case nir_intrinsic_image_heap_samples:
      return true;
   default:
      return false;
   }
}

/* An RFI operand whose per-lane value cannot select a descriptor no
 * live lane selected: convergent (one value for the subgroup), or
 * arithmetic over flat fragment inputs and constants (one value per
 * quad, helper lanes included). */
static bool
lgpu_rfi_operand_bounded(struct lgpu_xlate *x, nir_def *def,
                         unsigned depth)
{
   if (!def || depth > 16)
      return false;
   if (!def->divergent)
      return true;
   nir_instr *instr = nir_def_instr(def);
   if (!instr)
      return false;
   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const unsigned n = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < n; i++)
         if (!lgpu_rfi_operand_bounded(x, alu->src[i].src.ssa,
                                       depth + 1))
            return false;
      return true;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
      if (ii->intrinsic != nir_intrinsic_load_input)
         return false;
      nir_src *io_off = nir_get_io_offset_src(ii);
      if (!io_off || !nir_src_is_const(*io_off))
         return false;
      const unsigned slot = nir_intrinsic_base(ii) +
                            (unsigned)nir_src_as_uint(*io_off) / 4;
      /* in_interp_mode is -1 for a slot collect_io_info did not
       * record -- the position slot (gl_FragCoord) among them,
       * whose mode is never written. -1 has every bit set, so a
       * bare FLAT mask test calls fragcoord-derived values flat:
       * the helper-free scan then launched coverage lanes only
       * for an implicit-derivative sample on fragcoord
       * coordinates, the quad derivative collapsed to zero, and
       * lod = fast_log2(0) / 2 + shader bias sampled level 0
       * (pipeline sampler.max_sampler_lod_bias.shader_bias).
       * Require a recorded flat mode, and never the position
       * slot. */
      return slot < LGPU_MAX_SLOTS && !x->in_is_position[slot] &&
             x->in_interp_mode[slot] >= 0 &&
             (x->in_interp_mode[slot] & LGPU_INTERP_MODE_FLAT) != 0;
   }
   default:
      return false;
   }
}

struct lgpu_rfi_src_chk {
   nir_block *head;
   nir_block *then_block;
   nir_block *tail;
   nir_block *else_block;
   nir_def *rfi_defs[8];
   nir_def *rfi_ops[8];
   unsigned nr_rfi;
   bool ok;
};

/* Every source of a then-block instruction must be defined in the
 * then-block itself, outside the loop, or be an RFI result (rewritten
 * to its operand by the caller). */
static bool
lgpu_rfi_then_src_cb(nir_src *src, void *state)
{
   struct lgpu_rfi_src_chk *chk = state;
   nir_def *d = src->ssa;
   if (!d)
      return true;
   for (unsigned i = 0; i < chk->nr_rfi; i++)
      if (d == chk->rfi_defs[i])
         return true;
   nir_instr *di = nir_def_instr(d);
   if (!di)
      return true;
   nir_block *db = di->block;
   if (db == chk->head || db == chk->tail || db == chk->else_block)
      chk->ok = false;
   return true;
}

static bool
lgpu_rfi_collapse_loop(struct lgpu_xlate *x, nir_loop *loop)
{
   if (nir_loop_has_continue_construct(loop))
      return false;

   /* Body: [head block, if, tail block]. */
   nir_cf_node *n0 = NULL, *n1 = NULL, *n2 = NULL;
   unsigned nbody = 0;
   foreach_list_typed(nir_cf_node, node, node, &loop->body) {
      if (nbody == 0) n0 = node;
      else if (nbody == 1) n1 = node;
      else if (nbody == 2) n2 = node;
      nbody++;
   }
   if (nbody != 3 || n0->type != nir_cf_node_block ||
       n1->type != nir_cf_node_if || n2->type != nir_cf_node_block)
      return false;
   nir_block *head = nir_cf_node_as_block(n0);
   nir_if *nif = nir_cf_node_as_if(n1);
   nir_block *tail = nir_cf_node_as_block(n2);
   if (!exec_list_is_empty(&tail->instr_list) ||
       !nir_cf_list_is_empty_block(&nif->else_list) ||
       !exec_list_is_singular(&nif->then_list))
      return false;
   nir_block *then_block = nir_if_first_then_block(nif);
   nir_block *else_block = nir_if_first_else_block(nif);

   /* Insertion point: the block before the loop.  The block after
    * the loop must carry no phis (deleting the break would orphan
    * their sources). */
   nir_cf_node *prev = nir_cf_node_prev(&loop->cf_node);
   if (!prev || prev->type != nir_cf_node_block)
      return false;
   nir_block *prev_block = nir_cf_node_as_block(prev);
   nir_cf_node *next = nir_cf_node_next(&loop->cf_node);
   if (next && next->type == nir_cf_node_block) {
      nir_foreach_instr(instr, nir_cf_node_as_block(next))
         if (instr->type == nir_instr_type_phi)
            return false;
   }

   /* Head: RFI + compares only; condition defined in the head. */
   struct lgpu_rfi_src_chk chk = {
      .head = head, .then_block = then_block, .tail = tail,
      .else_block = else_block, .ok = true,
   };
   bool cond_in_head = false;
   nir_foreach_instr(instr, head) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_read_first_invocation) {
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
         if (chk.nr_rfi >= ARRAY_SIZE(chk.rfi_defs))
            return false;
         nir_def *op = ii->src[0].ssa;
         if (!op || op->num_components != ii->def.num_components ||
             op->bit_size != ii->def.bit_size ||
             !lgpu_rfi_operand_bounded(x, op, 0))
            return false;
         chk.rfi_defs[chk.nr_rfi] = &ii->def;
         chk.rfi_ops[chk.nr_rfi] = op;
         chk.nr_rfi++;
      } else if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_ieq && alu->op != nir_op_iand &&
             alu->op != nir_op_mov)
            return false;
      } else if (instr->type != nir_instr_type_load_const) {
         return false;
      }
      nir_def *d = lgpu_instr_def_ptr(instr);
      if (d && d == nif->condition.ssa)
         cond_in_head = true;
   }
   if (!chk.nr_rfi || !cond_in_head)
      return false;

   /* Head defs may be used only in the head, the condition, and
    * (RFI results only) the then-block. */
   nir_foreach_instr(instr, head) {
      nir_def *d = lgpu_instr_def_ptr(instr);
      if (!d)
         continue;
      bool is_rfi = false;
      for (unsigned i = 0; i < chk.nr_rfi; i++)
         is_rfi |= d == chk.rfi_defs[i];
      nir_foreach_use(use, d) {
         if (nir_src_is_if(use))
            continue;
         nir_instr *user = nir_src_use_instr(use);
         if (user->block == head)
            continue;
         if (is_rfi && user->block == then_block)
            continue;
         return false;
      }
   }

   /* Then-block: read-only accesses + pure arithmetic, ending in
    * the loop's only break. */
   bool saw_access = false;
   nir_instr *last = nir_block_last_instr(then_block);
   if (!last || last->type != nir_instr_type_jump ||
       nir_instr_as_jump(last)->type != nir_jump_break)
      return false;
   nir_foreach_instr(instr, then_block) {
      if (instr == last)
         continue;
      switch (instr->type) {
      case nir_instr_type_tex:
         saw_access = true;
         break;
      case nir_instr_type_alu:
      case nir_instr_type_load_const:
         break;
      case nir_instr_type_intrinsic: {
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (!lgpu_rfi_readonly_intrinsic(op))
            return false;
         if (op != nir_intrinsic_load_const_buf_base_addr_lvp)
            saw_access = true;
         break;
      }
      default:
         return false;
      }
      nir_foreach_src(instr, lgpu_rfi_then_src_cb, &chk);
      if (!chk.ok)
         return false;
   }
   if (!saw_access)
      return false;

   /* Rewrite RFI results to their per-lane operands, move the
    * access block before the loop, delete the loop. */
   nir_foreach_instr(instr, then_block) {
      if (instr == last)
         continue;
      for (unsigned i = 0; i < chk.nr_rfi; i++) {
         nir_foreach_use_safe(use, chk.rfi_defs[i]) {
            if (!nir_src_is_if(use) &&
                nir_src_use_instr(use)->block == then_block)
               nir_src_rewrite(use, chk.rfi_ops[i]);
         }
      }
   }
   nir_builder b = nir_builder_create(
      nir_cf_node_get_function(&loop->cf_node));
   b.cursor = nir_after_block(prev_block);
   nir_foreach_instr_safe(instr, then_block) {
      if (instr == last)
         continue;
      nir_instr_remove(instr);
      nir_builder_instr_insert(&b, instr);
   }
   nir_cf_node_remove(&loop->cf_node);
   return true;
}

static bool
lgpu_rfi_collapse_walk(struct lgpu_xlate *x, struct exec_list *cf_list,
                       unsigned loop_depth)
{
   foreach_list_typed_safe(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (loop_depth >= 1 && lgpu_rfi_collapse_loop(x, loop))
            return true;
         if (lgpu_rfi_collapse_walk(x, &loop->body, loop_depth + 1))
            return true;
         if (nir_loop_has_continue_construct(loop) &&
             lgpu_rfi_collapse_walk(x, &loop->continue_list,
                                    loop_depth + 1))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lgpu_rfi_collapse_walk(x, &nif->then_list, loop_depth) ||
             lgpu_rfi_collapse_walk(x, &nif->else_list, loop_depth))
            return true;
      }
   }
   return false;
}

/* Collapse every bounded nested RFI loop in the FS clone; returns
 * true when the clone changed (metadata must be refreshed). */
static bool
lgpu_collapse_rfi_loops(struct lgpu_xlate *x, nir_function_impl *impl)
{
   if (x->stage != MESA_SHADER_FRAGMENT)
      return false;
   bool changed = false;
   while (lgpu_rfi_collapse_walk(x, &impl->body, 0))
      changed = true;
   return changed;
}

/* LICM filter for the collapsed class: pure forms hoist freely;
 * a read-only access (tex or the collapse bound's intrinsic set)
 * hoists only from a block that dominates the loop exit -- it
 * then executes at least once whenever the loop is entered, so
 * hoisting speculates no new access -- and an implicit-
 * derivative tex additionally needs convergent or flat-derived
 * coordinates, the helper-free bound, so its lod is the same
 * outside the loop. The xlate pointer rides a thread-local
 * because the NIR filter callback carries no userdata. */
static _Thread_local struct lgpu_xlate *lgpu_licm_x;

static bool
lgpu_rfi_licm_filter(nir_instr *instr, nir_loop *loop,
                     bool current_block_dominates_exit)
{
   (void)loop;
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_deref:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_tex: {
      if (!current_block_dominates_exit)
         return false;
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (!nir_tex_instr_has_implicit_derivative(tex))
         return true;
      const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      return ci >= 0 && lgpu_licm_x &&
             lgpu_rfi_operand_bounded(lgpu_licm_x,
                                      tex->src[ci].src.ssa, 0);
   }
   case nir_instr_type_intrinsic:
      return current_block_dominates_exit &&
             lgpu_rfi_readonly_intrinsic(
                nir_instr_as_intrinsic(instr)->intrinsic);
   default:
      return false;
   }
}

static void
lgpu_rfi_licm(struct lgpu_xlate *x)
{
   lgpu_licm_x = x;
   NIR_PASS(_, x->nir, nir_opt_licm, lgpu_rfi_licm_filter);
   lgpu_licm_x = NULL;
}


/* ------------------------------------------------------------------ */
/* FS helper-free launch bound (RFI cut, 2026-12-27): a stamp is     */
/* 16 lanes but a point stamp covers one pixel -- the other 15 lanes */
/* are born-dead helpers executing data flow only so derivatives    */
/* and subgroup ops can observe them. When no live lane can observe */
/* a helper, the shim launches only the coverage lanes and the      */
/* interpreter's per-step lane work falls by the coverage ratio.    */
/* The scan is a whitelist over the translated clone: pure ALU,     */
/* constants, phis and jumps; per-lane IO and read-only memory      */
/* intrinsics; read-only image loads/queries (the collapse bound's  */
/* set); demote (output suppression for the demoted lane itself).   */
/* Anything else -- subgroup/quad ops, derivative intrinsics,       */
/* memory writes, atomics, barriers, interlock, ray queries, an     */
/* unlisted intrinsic -- keeps the full-stamp launch. A tex form    */
/* with implicit derivatives additionally needs convergent or       */
/* flat-derived coordinates (lgpu_rfi_operand_bounded): its quad    */
/* derivative is then zero with or without helper lanes, and the    */
/* tex service's replicated-coordinate staging computes the same    */
/* lod the full stamp computed. Explicit-lod/fetch/gather forms     */
/* read only their own lane's staged operands.                      */
/* ------------------------------------------------------------------ */

static bool
lgpu_fs_helper_free_intrinsic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_output:
   case nir_intrinsic_store_output:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_get_ubo_size:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_const_buf_base_addr_lvp:
   case nir_intrinsic_load_scratch:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_decl_reg:
   case nir_intrinsic_load_reg:
   case nir_intrinsic_store_reg:
   case nir_intrinsic_load_reg_indirect:
   case nir_intrinsic_store_reg_indirect:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_layer_id:
   case nir_intrinsic_load_view_index:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_interp_deref_at_centroid:
   case nir_intrinsic_interp_deref_at_sample:
   case nir_intrinsic_interp_deref_at_offset:
   case nir_intrinsic_demote:
      return true;
   default:
      return lgpu_rfi_readonly_intrinsic(op);
   }
}

static bool
lgpu_fs_helper_free_scan(struct lgpu_xlate *x)
{
   if (x->stage != MESA_SHADER_FRAGMENT ||
       x->nir->info.fs.require_full_quads ||
       x->nir->info.writes_memory)
      return false;
   nir_foreach_function(func, x->nir) {
      if (!func->impl)
         continue;
      nir_foreach_block(block, func->impl) {
         nir_foreach_instr(instr, block) {
            switch (instr->type) {
            case nir_instr_type_alu:
            case nir_instr_type_load_const:
            case nir_instr_type_phi:
            case nir_instr_type_jump:
            case nir_instr_type_undef:
            case nir_instr_type_deref:
               break;
            case nir_instr_type_tex: {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (nir_tex_instr_has_implicit_derivative(tex)) {
                  const int ci = nir_tex_instr_src_index(
                     tex, nir_tex_src_coord);
                  if (ci < 0 ||
                      !lgpu_rfi_operand_bounded(
                         x, tex->src[ci].src.ssa, 0))
                     return false;
               }
               break;
            }
            case nir_instr_type_intrinsic:
               if (!lgpu_fs_helper_free_intrinsic(
                      nir_instr_as_intrinsic(instr)->intrinsic))
                  return false;
               break;
            default:
               return false;
            }
         }
      }
   }
   return true;
}

/* Pre-pass: compute the bindless-handle plumbing set — the SSA defs
 * of tex handle srcs, plus (transitively) every def whose uses all
 * lie inside the plumbing or in tex handle srcs. The walk skips
 * plumbing instructions entirely.  A handle def that real code
 * also reads is un-forced -- materialised as an ordinary value
 * -- when its chain traces, and declines the variant when it
 * does not. */
static void
collect_tex_handles(struct lgpu_xlate *x)
{
   bool *plumbing = calloc(LGPU_MAX_DEFS, sizeof(bool));
   bool *handle = calloc(LGPU_MAX_DEFS, sizeof(bool));
   x->tex_handle_defs = plumbing;
   nir_foreach_function(func_, x->nir) if (func_->impl) nir_foreach_block(block, func_->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *t = nir_instr_as_tex(instr);
         for (unsigned i = 0; i < t->num_srcs; i++) {
            if (t->src[i].src_type == nir_tex_src_texture_handle ||
                t->src[i].src_type == nir_tex_src_sampler_handle) {
               nir_def *d = t->src[i].src.ssa;
               if (d && d->index < LGPU_MAX_DEFS) {
                  handle[d->index] = true;
                  plumbing[d->index] = true;
               }
            }
         }
      }
   }
   /* Image intrinsics consume handles through src[0]: seed those
    * defs as handles too, or a shader whose only handle consumers
    * are image ops never traces its chains. */
   nir_foreach_function(func_, x->nir) if (func_->impl) nir_foreach_block(block, func_->impl) {
      nir_foreach_instr(instr, block) {
         if (!is_bindless_image_intrinsic(instr))
            continue;
         nir_def *d = nir_instr_as_intrinsic(instr)->src[0].ssa;
         if (d && d->index < LGPU_MAX_DEFS) {
            handle[d->index] = true;
            plumbing[d->index] = true;
         }
      }
   }

   unsigned *uses_total = calloc(LGPU_MAX_DEFS, sizeof(unsigned));
   unsigned *uses_nonplumbing = calloc(LGPU_MAX_DEFS, sizeof(unsigned));
   for (unsigned iter = 0; iter < 16; iter++) {
      count_handle_uses(x, plumbing, uses_total, uses_nonplumbing);
      bool changed = false;
      for (unsigned d = 0; d < LGPU_MAX_DEFS; d++) {
         if (!plumbing[d] && uses_total[d] > 0 &&
             uses_nonplumbing[d] == 0) {
            plumbing[d] = true;
            changed = true;
         }
      }
      if (!changed)
         break;
   }
   count_handle_uses(x, plumbing, uses_total, uses_nonplumbing);

   /* A handle seed that real code also reads used to decline
    * outright.  The handle machinery needs the seed's trace, never
    * its erasure: resolution below re-traces every handle src
    * independently of the plumbing set, and handle consumers read
    * param-area slots, not the value.  So when a seed with real
    * uses traces, un-force it and its chain and let emit_instr
    * materialise them as the ordinary values they are -- the cbuf
    * base address and the constant offsets on it, the same values
    * cs_buffer_addr already materialises for buffer addressing.
    * When the trace fails, keep declining: resolution would fail
    * the same shader on the trace, with the more accurate reason.
    * The un-force triggers exactly on today's rejection condition,
    * so a program that already translates keeps the identical
    * plumbing set and therefore identical emission. */
   bool unforced = false;
   nir_foreach_function(func_, x->nir) if (func_->impl) nir_foreach_block(block, func_->impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = lgpu_instr_def_ptr(instr);
         if (!def || def->index >= LGPU_MAX_DEFS)
            continue;
         const unsigned d = def->index;
         if (!handle[d] || uses_nonplumbing[d] == 0)
            continue;
         unsigned cbuf;
         uint64_t off;
         nir_def *chain = unwrap_rfi_handle(def);
         uint64_t stride;
         nir_def *idx_def;
         if (trace_handle_def(chain, 0, &cbuf, &off)) {
            unforce_handle_chain(chain, plumbing);
            if (chain != def)
               plumbing[d] = false;
            unforced = true;
         } else if (trace_handle_def_dyn(chain, &cbuf, &off,
                                         &stride, &idx_def, NULL,
                                         NULL)) {
            /* Dynamic chain with real uses (the RFI ieq loop
             * over a heap handle): un-force the seed and let
             * the invariant fixed point below un-force the
             * operand chain and index producers in turn.  The
             * stride/kind check runs at resolution below. */
            plumbing[d] = false;
            unforced = true;
         } else {
            xlate_fail(x, "tex handle def used outside tex");
         }
      }
   }

   /* Un-forcing a chain makes its instructions real, which hands
    * a non-plumbing use to any def that only ever fed the chain
    * (the constant addends).  Restore the erasure invariant --
    * no def left in the plumbing set may have a non-plumbing
    * use -- by un-forcing those too, to a fixed point, then
    * re-check the invariant over the final set. */
   if (unforced && !x->fail) {
      for (;;) {
         count_handle_uses(x, plumbing, uses_total,
                           uses_nonplumbing);
         bool changed = false;
         for (unsigned d = 0; d < LGPU_MAX_DEFS; d++) {
            if (plumbing[d] && uses_nonplumbing[d] > 0) {
               plumbing[d] = false;
               changed = true;
            }
         }
         if (!changed)
            break;
      }
      for (unsigned d = 0; d < LGPU_MAX_DEFS; d++)
         if (plumbing[d] && uses_nonplumbing[d] > 0)
            xlate_fail(x, "tex handle plumbing invariant violated");
   }

   /* Resolve every tex handle src to its slot.  A src whose chain
    * carries a dynamic array index falls back to the dynamic
    * trace (gates item 4); the slot's count is the declared size
    * when the single-array-variable link makes it, else 0 =
    * resolve at launch from the bound set's noted binding extent
    * (handle-chain admission, 2026-12-24). */
   const uint32_t dyn_size = lgpu_dyn_array_size(x);
   const bool canonical =
      count_exact_handle_slots(x, dyn_size) >
      LP_LGPU_MAX_TEX_SLOTS;
   bool dyn_used = false;
   bool tex_slot_seen[LP_LGPU_MAX_TEX_SLOTS] = { false };
   if (!x->fail) {
      x->handle_slot_img = malloc(LGPU_MAX_DEFS * sizeof(int));
      x->handle_slot_samp = malloc(LGPU_MAX_DEFS * sizeof(int));
      x->dyn_idx_of = calloc(LGPU_MAX_DEFS, sizeof(nir_def *));
      x->dyn_idx2_of = calloc(LGPU_MAX_DEFS, sizeof(nir_def *));
      x->dyn_byte_of = calloc(LGPU_MAX_DEFS, sizeof(nir_def *));
      x->dyn_bias_of = calloc(LGPU_MAX_DEFS, sizeof(uint32_t));
      for (unsigned d = 0; d < LGPU_MAX_DEFS; d++)
         x->handle_slot_img[d] = x->handle_slot_samp[d] = -1;
      nir_foreach_function(func_, x->nir) if (func_->impl) nir_foreach_block(block, func_->impl) {
         nir_foreach_instr(instr, block) {
            if (x->fail || instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *t = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < t->num_srcs; i++) {
               const bool is_image =
                  t->src[i].src_type == nir_tex_src_texture_handle;
               if (!is_image &&
                   t->src[i].src_type != nir_tex_src_sampler_handle)
                  continue;
               nir_def *d = t->src[i].src.ssa;
               unsigned cbuf;
               uint64_t off;
               bool traced = false;
               bool stride_bad = false;
               int slot = -1;
               if (d && d->index < LGPU_MAX_DEFS) {
                  nir_def *chain = unwrap_rfi_handle(d);
                  if (trace_handle_def(chain, 0, &cbuf, &off)) {
                     traced = true;
                     slot = tex_slot_for(x, cbuf, off, is_image);
                  } else {
                     uint64_t stride;
                     nir_def *idx_def;
                     nir_def *idx2_def;
                     nir_def *byte_def;
                     if (trace_handle_def_dyn(chain, &cbuf, &off,
                                              &stride, &idx_def,
                                              &idx2_def, &byte_def)) {
                        if (!dyn_stride_kind_ok(is_image, stride,
                                                cbuf)) {
                           stride_bad = true;
                        } else {
                           traced = true;
                           uint32_t bias;
                           slot = tex_slot_for_dyn(x, cbuf, off,
                                                   is_image, stride,
                                                   dyn_size,
                                                   canonical, false,
                                                   &bias);
                           if (slot >= 0) {
                              x->dyn_idx_of[d->index] = idx_def;
                              x->dyn_idx2_of[d->index] = idx2_def;
                              x->dyn_byte_of[d->index] = byte_def;
                              x->dyn_bias_of[d->index] = bias;
                              dyn_used = true;
                           }
                        }
                     }
                  }
               }
               if (slot < 0) {
                  xlate_fail(x, stride_bad
                                ? "tex handle dynamic stride/kind "
                                  "outside subset"
                                : traced
                                ? "tex handle slots exhausted or "
                                  "offset out of range"
                                : "tex handle chain does not bottom "
                                  "out at a constant-buffer base");
                  break;
               }
               tex_slot_seen[slot] = true;
               (is_image ? x->handle_slot_img : x->handle_slot_samp)
                  [d->index] = slot;
            }
         }
      }
      /* Resolve every image intrinsic's handle src the same way
       * (always an image slot, marked storage): static trace,
       * else the dynamic trace with the same count rule as tex
       * srcs (handle-chain admission, 2026-12-24).  A slot a tex
       * src already resolved as sampled cannot also publish as
       * storage; that shape declines exactly. */
      nir_foreach_function(func_, x->nir) if (func_->impl) nir_foreach_block(block, func_->impl) {
         nir_foreach_instr(instr, block) {
            if (x->fail || !is_bindless_image_intrinsic(instr))
               continue;
            nir_def *d = nir_instr_as_intrinsic(instr)->src[0].ssa;
            unsigned cbuf;
            uint64_t off;
            bool traced = false;
            bool stride_bad = false;
            int slot = -1;
            if (d && d->index < LGPU_MAX_DEFS) {
               nir_def *chain = unwrap_rfi_handle(d);
               if (trace_handle_def(chain, 0, &cbuf, &off)) {
                  traced = true;
                  slot = tex_slot_for(x, cbuf, off, true);
               } else {
                  uint64_t stride;
                  nir_def *idx_def;
                  nir_def *idx2_def;
                  nir_def *byte_def;
                  if (trace_handle_def_dyn(chain, &cbuf, &off,
                                           &stride, &idx_def,
                                           &idx2_def, &byte_def)) {
                     if (!dyn_stride_kind_ok(true, stride, cbuf)) {
                        stride_bad = true;
                     } else {
                        traced = true;
                        uint32_t bias;
                        slot = tex_slot_for_dyn(x, cbuf, off, true,
                                                stride, dyn_size,
                                                canonical, true,
                                                &bias);
                        if (slot >= 0) {
                           x->dyn_idx_of[d->index] = idx_def;
                           x->dyn_idx2_of[d->index] = idx2_def;
                           x->dyn_byte_of[d->index] = byte_def;
                           x->dyn_bias_of[d->index] = bias;
                           dyn_used = true;
                        }
                     }
                  }
               }
            }
            if (slot < 0) {
               xlate_fail(x, stride_bad
                             ? "image handle dynamic stride/kind "
                               "outside subset"
                             : traced
                             ? "tex handle slots exhausted or "
                               "offset out of range"
                             : "image handle chain does not bottom "
                               "out at a constant-buffer base");
               break;
            }
            if (tex_slot_seen[slot] &&
                !x->tex_slots[slot].is_storage) {
               xlate_fail(x, "handle slot used as both sampled "
                             "and storage");
               break;
            }
            x->tex_slots[slot].is_storage = true;
            x->handle_slot_img[d->index] = slot;
         }
      }
   }
   /* Dynamic slots (gates item 4): the index defs recorded during
    * resolution are ordinary values the tex site reads, but the
    * plumbing fixed point erased them (their only uses were the
    * handle chains' multiply terms).  Un-force them, then restore
    * the erasure invariant exactly as the un-force pass above
    * does: un-forcing hands a non-plumbing use to any def that
    * only ever fed the index defs (their producer closures), and
    * the fixed point un-forces those in turn.  Handle consumers
    * read param-area slots, never the values, so shrinking the
    * plumbing set cannot disturb the resolutions recorded above. */
   if (dyn_used && !x->fail) {
      for (unsigned d = 0; d < LGPU_MAX_DEFS; d++) {
         if (x->dyn_idx_of[d])
            plumbing[x->dyn_idx_of[d]->index] = false;
         if (x->dyn_idx2_of && x->dyn_idx2_of[d])
            plumbing[x->dyn_idx2_of[d]->index] = false;
         if (x->dyn_byte_of && x->dyn_byte_of[d])
            plumbing[x->dyn_byte_of[d]->index] = false;
      }
      for (;;) {
         count_handle_uses(x, plumbing, uses_total,
                           uses_nonplumbing);
         bool changed = false;
         for (unsigned d = 0; d < LGPU_MAX_DEFS; d++) {
            if (plumbing[d] && uses_nonplumbing[d] > 0) {
               plumbing[d] = false;
               changed = true;
            }
         }
         if (!changed)
            break;
      }
      for (unsigned d = 0; d < LGPU_MAX_DEFS; d++)
         if (plumbing[d] && uses_nonplumbing[d] > 0)
            xlate_fail(x, "tex handle plumbing invariant violated");
   }
   free(handle);
   free(uses_total);
   free(uses_nonplumbing);
}

/* ------------------------------------------------------------------ */
/* Address helper (VS attribute / output records, ISA section 9).     */
/* ------------------------------------------------------------------ */

static LLVMValueRef
record_ptr(struct lgpu_xlate *x, LLVMValueRef base, LLVMValueRef stride,
           unsigned slot, unsigned comp)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef off = LLVMBuildMul(x->bld, stride,
                                   LLVMConstInt(i32, slot, false), "");
   off = LLVMBuildAdd(x->bld, off, LLVMConstInt(i32, comp * 4, false), "");
   LLVMValueRef addr = LLVMBuildAdd(x->bld, base, off, "");
   return LLVMBuildIntToPtr(x->bld, addr,
                            LLVMPointerType(f32_type(x), 0), "");
}

/* ------------------------------------------------------------------ */
/* Intrinsics.                                                        */
/* ------------------------------------------------------------------ */

/* Evaluate a compile-time-constant unsigned value from an SSA def
 * tree.  nir_lower_io builds io offsets as small alu trees over
 * load_consts (iadd/ishl of the element index), so nir_src_is_const
 * (which only accepts a bare load_const def) rejects almost every
 * load_input in a lowered shader.  Fold the address-arithmetic ops
 * here; anything else is genuinely dynamic. */
static bool
const_eval_u64(nir_def *def, unsigned depth, uint64_t *out)
{
   if (depth > 8 || !def)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      *out = nir_const_value_as_uint(lc->value[0], lc->def.bit_size);
      return true;
   }
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_mov) {
      nir_alu_src *src = &alu->src[0];
      return const_eval_u64(src->src.ssa, depth + 1, out) &&
             src->swizzle[0] == 0;
   }
   if (alu->op != nir_op_iadd && alu->op != nir_op_imul &&
       alu->op != nir_op_ishl && alu->op != nir_op_isub)
      return false;
   uint64_t a, b;
   if (!const_eval_u64(alu->src[0].src.ssa, depth + 1, &a) ||
       !const_eval_u64(alu->src[1].src.ssa, depth + 1, &b))
      return false;
   switch (alu->op) {
   case nir_op_iadd: *out = a + b; return true;
   case nir_op_imul: *out = a * b; return true;
   case nir_op_ishl: *out = a << (b & 63); return true;
   case nir_op_isub: *out = a - b; return true;
   default: return false;
   }
}

/* Patch-stage IO addressing (TES landing 1, TCS landing 2):
 * a1 points at the shim-repacked patch input array
 * [32][declared_slots][4] f32 (translator slot space; patch
 * inputs live at vertex row 0, exactly where the native
 * fetch_patch_input reads them), and at TCS a2 points at the
 * shared output array of the same shape over the declared
 * output slots (patch outputs at row 0, where the host
 * tess-factor fetch reads them). vertex == NULL reads/writes
 * row 0 (patch load_input/store_output/load_output); otherwise
 * the per-vertex index is address arithmetic over the
 * declared-slot stride.
 *
 * Channels are linear across slots: the channel index is
 * base*4 + component + io_offset, where the io offset is in
 * channel units. That one form covers slot-aligned array/
 * matrix elements, compact variables (the TCS tessellation
 * levels are a compact float[4]: element k is channel k of
 * its slot, an offset that is not a multiple of 4), and
 * 64-bit components packing lo/hi from adjacent channels
 * exactly as the native arrays lay them out. A dynamic io
 * offset (runtime-indexed IO array, compact or not) is
 * address arithmetic too -- the arrays are memory, unlike
 * the FS interp / VS record immediates that decline it.
 * An out-of-range vertex or channel index faults the warp
 * through the interpreter region check (the a1/a2 regions
 * are exactly the repacked arrays) instead of reading or
 * writing host memory; the shim zero-outputs the patch. */

/* Resolve an IO intrinsic's channel base: constant part in
 * *chan_const, dynamic io-offset value (channels) in *dyn_chan
 * or NULL when the offset folded. */
static bool
patch_io_chan(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
              unsigned base, unsigned comp0, bool is_out,
              unsigned *chan_const, LLVMValueRef *dyn_chan)
{
   nir_src *io_off = nir_get_io_offset_src(instr);
   uint64_t io_off_val;
   *chan_const = base * 4 + comp0;
   *dyn_chan = NULL;
   if (const_eval_u64(io_off->ssa, 0, &io_off_val)) {
      if (io_off_val > LGPU_MAX_SLOTS * 4) {
         xlate_fail(x, "patch IO offset beyond slot space");
         return false;
      }
      *chan_const += (unsigned)io_off_val;
      return true;
   }
   LLVMValueRef dyn = def_comp_as(x, io_off->ssa, 0, false);
   if (!dyn) {
      xlate_fail(x, "patch IO offset missing");
      return false;
   }
   const unsigned w = LLVMGetIntTypeWidth(LLVMTypeOf(dyn));
   if (w > 32)
      dyn = LLVMBuildTrunc(x->bld, dyn, int_type(x, 32), "");
   else if (w < 32)
      dyn = LLVMBuildZExt(x->bld, dyn, int_type(x, 32), "");
   /* Compact scalar array (see in/out_compact_chans): the
    * dynamic offset nir_lower_io built is index * 4 channels;
    * the element stride is chans channels, so rescale. The
    * offset is an exact multiple of 4 by construction (the
    * index tree times type_size(element) = 4); an arithmetic
    * shift keeps a (undefined-behaviour) negative index
    * negative so the region check still faults it. */
   const unsigned chans = base < LGPU_MAX_SLOTS
      ? (is_out ? x->out_compact_chans[base]
                : x->in_compact_chans[base])
      : 0;
   if (chans && chans != 4) {
      dyn = LLVMBuildAShr(x->bld, dyn,
                          LLVMConstInt(int_type(x, 32), 2, false), "");
      if (chans != 1)
         dyn = LLVMBuildMul(x->bld, dyn,
                            LLVMConstInt(int_type(x, 32), chans, false),
                            "");
   }
   *dyn_chan = dyn;
   return true;
}

static LLVMValueRef
patch_array_ptr(struct lgpu_xlate *x, LLVMValueRef array_base,
                unsigned declared_slots, LLVMValueRef vertex,
                unsigned chan_const, LLVMValueRef dyn_chan)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef off = LLVMConstInt(i32, chan_const * 4, false);
   if (dyn_chan)
      off = LLVMBuildAdd(
         x->bld, off,
         LLVMBuildMul(x->bld, dyn_chan, LLVMConstInt(i32, 4, false),
                      ""),
         "");
   if (vertex) {
      LLVMValueRef vstride =
         LLVMConstInt(i32, declared_slots * 16, false);
      off = LLVMBuildAdd(
         x->bld, LLVMBuildMul(x->bld, vertex, vstride, ""), off, "");
   }
   LLVMValueRef addr = LLVMBuildAdd(x->bld, array_base, off, "");
   return LLVMBuildIntToPtr(x->bld, addr,
                            LLVMPointerType(i32, 0), "");
}

static void
xlate_patch_load_input(struct lgpu_xlate *x,
                       nir_intrinsic_instr *instr,
                       LLVMValueRef vertex)
{
   const unsigned base = nir_intrinsic_base(instr);
   const unsigned comp0 = nir_intrinsic_component(instr);
   const unsigned ncomp = instr->def.num_components;
   if (base >= LGPU_MAX_SLOTS ||
       (instr->def.bit_size != 32 && instr->def.bit_size != 64)) {
      xlate_fail(x, "patch load_input slot/bit_size out of subset");
      return;
   }
   if (x->declared_input_slots == 0 ||
       x->declared_input_slots > LGPU_MAX_SLOTS ||
       base >= x->declared_input_slots) {
      xlate_fail(x, "patch load_input slot beyond declared inputs");
      return;
   }
   unsigned chan_const;
   LLVMValueRef dyn_chan;
   if (!patch_io_chan(x, instr, base, comp0, false, &chan_const, &dyn_chan))
      return;
   const unsigned chan_step = instr->def.bit_size == 64 ? 2 : 1;
   if (!dyn_chan &&
       chan_const + chan_step * ncomp >
          x->declared_input_slots * 4) {
      xlate_fail(x, "patch load_input channel beyond declared inputs");
      return;
   }
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   if (instr->def.bit_size == 64) {
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      for (unsigned i = 0; i < ncomp; i++) {
         const unsigned chan = chan_const + 2 * i;
         LLVMValueRef lo = LLVMBuildLoad2(
            x->bld, int_type(x, 32),
            patch_array_ptr(x, x->arg[1], x->declared_input_slots,
                            vertex, chan, dyn_chan), "");
         LLVMSetAlignment(lo, 4);
         LLVMValueRef hi = LLVMBuildLoad2(
            x->bld, int_type(x, 32),
            patch_array_ptr(x, x->arg[1], x->declared_input_slots,
                            vertex, chan + 1, dyn_chan), "");
         LLVMSetAlignment(hi, 4);
         LLVMValueRef bits = LLVMBuildOr(
            x->bld, LLVMBuildZExt(x->bld, lo, i64, ""),
            LLVMBuildShl(x->bld, LLVMBuildZExt(x->bld, hi, i64, ""),
                         LLVMConstInt(i64, 32, false), ""),
            "");
         comps[i] = x->in_is_double[base]
            ? LLVMBuildBitCast(x->bld, bits, f64_type(x), "")
            : bits;
      }
      def_set(x, &instr->def, comps, ncomp, x->in_is_double[base]);
   } else {
      const bool is_float = x->in_is_float[base];
      for (unsigned i = 0; i < ncomp; i++) {
         LLVMValueRef bits = LLVMBuildLoad2(
            x->bld, int_type(x, 32),
            patch_array_ptr(x, x->arg[1], x->declared_input_slots,
                            vertex, chan_const + i, dyn_chan), "");
         LLVMSetAlignment(bits, 4);
         comps[i] = is_float
            ? LLVMBuildBitCast(x->bld, bits, f32_type(x), "")
            : bits;
      }
      def_set(x, &instr->def, comps, ncomp, is_float);
   }
   if (base + 1 > x->nr_input_slots)
      x->nr_input_slots = base + 1;
}

static void
xlate_load_per_vertex_input(struct lgpu_xlate *x,
                            nir_intrinsic_instr *instr)
{
   if (!lgpu_stage_patch(x->stage) &&
       x->stage != MESA_SHADER_GEOMETRY) {
      xlate_fail(x, "load_per_vertex_input outside patch/GS subset");
      return;
   }
   LLVMValueRef vertex = def_comp_as(x, instr->src[0].ssa, 0, false);
   if (!vertex) {
      xlate_fail(x, "load_per_vertex_input vertex index missing");
      return;
   }
   if (LLVMGetIntTypeWidth(LLVMTypeOf(vertex)) != 32)
      vertex = LLVMBuildTrunc(x->bld, vertex, int_type(x, 32), "");
   xlate_patch_load_input(x, instr, vertex);
}

static void
xlate_load_input(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   const unsigned base = nir_intrinsic_base(instr);
   const unsigned comp0 = nir_intrinsic_component(instr);
   const unsigned ncomp = instr->def.num_components;
   if (base >= LGPU_MAX_SLOTS ||
       (instr->def.bit_size != 32 && instr->def.bit_size != 64)) {
      xlate_fail(x, "load_input slot/bit_size out of subset");
      return;
   }
   if (lgpu_stage_patch(x->stage)) {
      /* Patch input: vertex row 0 of the a1 array. The patch
       * addressing form carries compact and dynamic io offsets
       * (see patch_io_chan), so it runs before the constant-
       * offset refusal below. */
      xlate_patch_load_input(x, instr, NULL);
      return;
   }
   if (x->stage == MESA_SHADER_GEOMETRY) {
      /* GS inputs are per-vertex (load_per_vertex_input); a
       * plain load_input has no GS carriage and declines by
       * name rather than falling into the FS interp path. */
      xlate_fail(x, "load_input in GS subset");
      return;
   }
   if (x->stage == MESA_SHADER_MESH ||
       x->stage == MESA_SHADER_TASK) {
      /* Mesh/task have no shader inputs; task data arrives
       * through the payload intrinsics. Decline by name. */
      xlate_fail(x, "load_input in mesh/task subset");
      return;
   }
   /* The io offset selects the array/matrix element in channel
    * units (a matrix column or array element is one 4-channel
    * slot).  It was silently ignored: the second column of a
    * mat2 input re-read the first column's channels.  Constant
    * offsets fold into the channel base; a dynamic offset cannot
    * be expressed (the interp attribute and the VS record slot
    * are immediates), so decline it like store_output does. */
   nir_src *io_off = nir_get_io_offset_src(instr);
   uint64_t io_off_val;
   if (!const_eval_u64(io_off->ssa, 0, &io_off_val)) {
      xlate_fail(x, "load_input with non-constant offset");
      return;
   }
   const unsigned io_offset = (unsigned)io_off_val;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];

   if (x->stage == MESA_SHADER_VERTEX) {
      if (instr->def.bit_size == 64) {
         /* B-F64IN is FS-only: the VS record load below is f32 per
          * channel and no VS 64-bit load_input decline exists in
          * the census population to prove a paired-channel record
          * load against; it keeps declining until a population
          * prices it. */
         xlate_fail(x, "load_input 64-bit VS input out of subset");
         return;
      }
      /* a1 = attribute record base; one vec4 slot per input slot,
       * stride 16 bytes (ISA section 9 marshaling contract). */
      if (io_offset % 4 != 0) {
         xlate_fail(x, "load_input offset not slot-aligned");
         return;
      }
      const unsigned slot = base + io_offset / 4;
      if (slot >= 32) {
         /* The shim's per-lane attribute record is 32 vec4 slots
          * (lp_lgpu_vs.c LP_LGPU_VS_MAX_INPUT_SLOTS, widened from
          * 2 for GS/TES-feeding VSs 2026-12-26; PIPE_MAX_ATTRIBS
          * bounds element layouts at 32, so this declines only a
          * declared input past every element the key can carry).
          * Decline accounted instead of translating into a record
          * the shim would clip-all, so the variant keeps the
          * native JIT; the GS/TES gate refuses it first by census. */
         xlate_fail(x, "load_input VS input slot >= 32 out of subset");
         return;
      }
      for (unsigned i = 0; i < ncomp; i++) {
         LLVMValueRef ptr = record_ptr(
            x, x->arg[1],
            LLVMConstInt(int_type(x, 32), 16, false),
            slot, comp0 + i);
         comps[i] = LLVMBuildLoad2(x->bld, f32_type(x), ptr, "");
         LLVMSetAlignment(comps[i], 4);
      }
      if (slot + 1 > x->nr_input_slots)
         x->nr_input_slots = slot + 1;
      def_set(x, &instr->def, comps, ncomp, true);
      return;
   }

   /* Fragment: the position slot is gl_FragCoord (S5). */
   if (x->in_is_position[base]) {
      if (instr->def.bit_size == 64) {
         xlate_fail(x, "load_input 64-bit position out of subset");
         return;
      }
      if (io_offset != 0) {
         xlate_fail(x, "load_input of position with offset");
         return;
      }
      xlate_load_fragcoord(x, instr);
      return;
   }
   /* Fragment: interp per component.  The member slot (for
    * struct/array inputs) selects the leaf's recorded mode and
    * float-ness; plain inputs have io_offset 0 and land on base. */
   const unsigned member_slot = base + io_offset / 4;
   const int mode = member_slot < LGPU_MAX_SLOTS
                       ? x->in_interp_mode[member_slot]
                       : -1;
   if (mode < 0) {
      xlate_fail(x, "load_input of unknown/non-float FS input");
      return;
   }
   const bool is_float = x->in_is_float[member_slot];
   if (instr->def.bit_size == 64) {
      /* 64-bit FS input (xlate B-F64IN): a double component
       * occupies two adjacent interp channels (lo, hi) of its
       * slot -- component 0 is channels 0,1 and component 2 is
       * channels 2,3 -- and the varying data arrives through the
       * native producer + rasterizer path exactly as for admitted
       * FSs, so the coefficient a0 words already carry the two
       * halves in channel order.  FLAT interp returns the a0 bits
       * untouched per channel (lp_lgpu_interp.c), so admission is
       * two emit_interp calls packed lo | hi<<32 into the f64
       * def.  Flat-only is complete, not partial: Vulkan forbids
       * interpolating 64-bit varyings, so every legal shader is
       * flat by construction and a non-flat double input stays
       * refused.  The refusals below keep the boundary exact:
       * only a declared double leaf (an int64 input is a different
       * unpopulated shape), a slot-aligned io offset, an even
       * component whose components fit the slot (a dvec3/dvec4
       * spanning slots is unpopulated), and channels inside the
       * 128-channel coefficient carriage the FS shim publishes. */
      /* Capability tranche generalization: the channel index is
       * linear (base*4 + io_offset + comp0 + 2i), so a dvec3/
       * dvec4 or a struct member at an odd channel spans slots
       * exactly as the native coefficient array lays it out;
       * an int64 leaf packs the same two channels as raw bits
       * (transform-feedback fuzz / mesh in_out populations).
       * Flat-only remains complete (64-bit varyings are never
       * interpolated). */
      if (!(mode & LGPU_INTERP_MODE_FLAT)) {
         xlate_fail(x, "load_input of non-flat 64-bit FS input");
         return;
      }
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      for (unsigned i = 0; i < ncomp; i++) {
         const unsigned attr = base * 4 + io_offset + comp0 + 2 * i;
         if (attr + 2 > 128) {
            xlate_fail(x,
                       "load_input 64-bit channel beyond interp carriage");
            return;
         }
         LLVMValueRef lo = emit_interp(x, attr, (unsigned)mode);
         LLVMValueRef hi = emit_interp(x, attr + 1, (unsigned)mode);
         LLVMValueRef bits = LLVMBuildOr(
            x->bld, LLVMBuildZExt(x->bld, lo, i64, ""),
            LLVMBuildShl(x->bld, LLVMBuildZExt(x->bld, hi, i64, ""),
                         LLVMConstInt(i64, 32, false), ""),
            "");
         comps[i] = x->in_is_double[member_slot]
            ? LLVMBuildBitCast(x->bld, bits,
                               LLVMDoubleTypeInContext(x->ctx), "")
            : bits;
         if (attr + 2 > x->interp_channels)
            x->interp_channels = attr + 2;
      }
      def_set(x, &instr->def, comps, ncomp,
              x->in_is_double[member_slot]);
      return;
   }
   if (!is_float && !(mode & LGPU_INTERP_MODE_FLAT)) {
      /* Integer varyings are only ever flat; a non-flat integer
       * input has no interpolation semantics to implement. */
      xlate_fail(x, "load_input of unknown/non-float FS input");
      return;
   }
   for (unsigned i = 0; i < ncomp; i++) {
      const unsigned attr = base * 4 + io_offset + comp0 + i;
      LLVMValueRef bits = emit_interp(x, attr, (unsigned)mode);
      /* FLAT interp returns the a0 coefficient's bits untouched,
       * so integer inputs ride the same path unconverted. */
      comps[i] = is_float ? LLVMBuildBitCast(x->bld, bits, f32_type(x), "")
                          : bits;
      if (attr + 1 > x->interp_channels)
         x->interp_channels = attr + 1;
   }
   def_set(x, &instr->def, comps, ncomp, is_float);
}

/* interp_deref_at_centroid (xlate-smalls): interpolateAtCentroid()
 * reaches the translator as an intrinsic -- nir_lower_io lowers it
 * only under nir_lower_io_use_interpolated_input_intrinsics /
 * lower_interpolate_at, neither of which this pipeline sets (the
 * native path implements it in gallivm directly).  Resolve the
 * deref chain to the same (base, io offset, component) triple
 * nir_lower_io's get_io_offset computes under the vec4 type size
 * used here (lgpu_type_size_vec4), then emit the per-component
 * interp with the member slot's recorded mode overridden to
 * CENTROID: the intrinsic evaluates at the centroid regardless of
 * the declared qualifier, and AT_SAMPLE is cleared because the
 * interpreter's mode decode gives it precedence over CENTROID.
 *
 * interp_deref_at_sample / interp_deref_at_offset (xlate
 * B-INTERPIDX) share the resolution and differ only in the
 * evaluation point they stage: at_sample stages the sample index
 * in t2 (x7) and sets AT_SAMPLE | EXPLICIT (the interpreter
 * evaluates at the launch-published position of that sample);
 * at_offset stages the f32 offset pair in t4/t5 (x29/x30) and
 * sets EXPLICIT alone (the interpreter displaces the base point
 * by the launch's center displacement, then the staged offset --
 * the native builder's add order).  Both clear the declared
 * CENTROID bit: the intrinsic IS the evaluation point, and
 * EXPLICIT | CENTROID is an undefined mode combination. */

struct interp_deref_info {
   unsigned base, offset, comp0;
   int mode0;
   bool is_float;
};

/* Resolve an interp_deref_at_* intrinsic's deref to the input
 * slot data the per-component emission needs.  `what` is the
 * calling intrinsic's name, carried into every refusal string so
 * each intrinsic's accounting text stays its own. */
static bool
interp_deref_resolve(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
                     const char *what, struct interp_deref_info *info)
{
   char msg[192];
   if (x->stage != MESA_SHADER_FRAGMENT ||
       instr->def.bit_size != 32) {
      snprintf(msg, sizeof(msg), "%s outside FS subset", what);
      xlate_fail(x, msg);
      return false;
   }
   nir_deref_instr *deref = nir_src_as_deref(instr->src[0]);
   nir_variable *var = deref ? nir_deref_instr_get_variable(deref)
                             : NULL;
   if (!var || var->data.mode != nir_var_shader_in) {
      snprintf(msg, sizeof(msg), "%s of non-input deref", what);
      xlate_fail(x, msg);
      return false;
   }
   /* Collect the chain leaf-first, then walk it root-first. */
   nir_deref_instr *chain[16];
   unsigned nchain = 0;
   for (nir_deref_instr *d = deref; d;
        d = nir_deref_instr_parent(d)) {
      if (nchain >= 16) {
         snprintf(msg, sizeof(msg), "%s deref too deep", what);
         xlate_fail(x, msg);
         return false;
      }
      chain[nchain++] = d;
   }
   unsigned offset = 0; /* channel units, as in xlate_load_input */
   for (int i = (int)nchain - 2; i >= 0; i--) {
      nir_deref_instr *step = chain[i];
      const struct glsl_type *parent_type = chain[i + 1]->type;
      if (step->deref_type == nir_deref_type_array) {
         if (!nir_src_is_const(step->arr.index)) {
            snprintf(msg, sizeof(msg),
                     "%s with non-constant index", what);
            xlate_fail(x, msg);
            return false;
         }
         offset += (unsigned)nir_src_as_uint(step->arr.index) *
                   lgpu_type_size_vec4(
                      glsl_get_array_element(parent_type), false);
      } else if (step->deref_type == nir_deref_type_struct) {
         for (unsigned f = 0; f < step->strct.index; f++)
            offset += lgpu_type_size_vec4(
               glsl_get_struct_field(parent_type, f), false);
      } else {
         snprintf(msg, sizeof(msg),
                  "%s deref shape outside subset", what);
         xlate_fail(x, msg);
         return false;
      }
   }
   const unsigned base = var->data.driver_location;
   const unsigned comp0 = var->data.location_frac;
   if (base >= LGPU_MAX_SLOTS || offset % 4 != 0) {
      snprintf(msg, sizeof(msg), "%s slot out of subset", what);
      xlate_fail(x, msg);
      return false;
   }
   const unsigned member_slot = base + offset / 4;
   const int mode0 = member_slot < LGPU_MAX_SLOTS
                        ? x->in_interp_mode[member_slot] : -1;
   if (mode0 < 0) {
      snprintf(msg, sizeof(msg),
               "%s of unknown/non-float FS input", what);
      xlate_fail(x, msg);
      return false;
   }
   const bool is_float = x->in_is_float[member_slot];
   if (!is_float && !(mode0 & LGPU_INTERP_MODE_FLAT)) {
      snprintf(msg, sizeof(msg),
               "%s of unknown/non-float FS input", what);
      xlate_fail(x, msg);
      return false;
   }
   info->base = base;
   info->offset = offset;
   info->comp0 = comp0;
   info->mode0 = mode0;
   info->is_float = is_float;
   return true;
}
static void
xlate_interp_deref_at_centroid(struct lgpu_xlate *x,
                               nir_intrinsic_instr *instr)
{
   struct interp_deref_info info;
   if (!interp_deref_resolve(x, instr, "interp_deref_at_centroid",
                             &info))
      return;
   const unsigned mode =
      ((unsigned)info.mode0 | LGPU_INTERP_MODE_CENTROID) &
      ~LGPU_INTERP_MODE_AT_SAMPLE;
   const unsigned ncomp = instr->def.num_components;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < ncomp; i++) {
      const unsigned attr = info.base * 4 + info.offset + info.comp0 + i;
      LLVMValueRef bits = emit_interp(x, attr, mode);
      comps[i] = info.is_float ? LLVMBuildBitCast(x->bld, bits,
                                                  f32_type(x), "")
                               : bits;
      if (attr + 1 > x->interp_channels)
         x->interp_channels = attr + 1;
   }
   def_set(x, &instr->def, comps, ncomp, info.is_float);
}

static void
xlate_interp_deref_at_sample(struct lgpu_xlate *x,
                             nir_intrinsic_instr *instr)
{
   struct interp_deref_info info;
   if (!interp_deref_resolve(x, instr, "interp_deref_at_sample",
                             &info))
      return;
   LLVMValueRef k = def_comp_as(x, instr->src[1].ssa, 0, false);
   if (!k) {
      xlate_fail(x, "interp_deref_at_sample operand missing");
      return;
   }
   const unsigned mode =
      ((unsigned)info.mode0 & ~LGPU_INTERP_MODE_CENTROID) |
      LGPU_INTERP_MODE_AT_SAMPLE | LGPU_INTERP_MODE_EXPLICIT;
   const unsigned ncomp = instr->def.num_components;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < ncomp; i++) {
      const unsigned attr = info.base * 4 + info.offset + info.comp0 + i;
      LLVMValueRef bits = emit_interp_samp(x, attr, mode, k);
      comps[i] = info.is_float ? LLVMBuildBitCast(x->bld, bits,
                                                  f32_type(x), "")
                               : bits;
      if (attr + 1 > x->interp_channels)
         x->interp_channels = attr + 1;
   }
   def_set(x, &instr->def, comps, ncomp, info.is_float);
}

static void
xlate_interp_deref_at_offset(struct lgpu_xlate *x,
                             nir_intrinsic_instr *instr)
{
   struct interp_deref_info info;
   if (!interp_deref_resolve(x, instr, "interp_deref_at_offset",
                             &info))
      return;
   LLVMValueRef ox = def_comp_as(x, instr->src[1].ssa, 0, true);
   LLVMValueRef oy = def_comp_as(x, instr->src[1].ssa, 1, true);
   if (!ox || !oy) {
      xlate_fail(x, "interp_deref_at_offset operand missing");
      return;
   }
   ox = LLVMBuildBitCast(x->bld, ox, int_type(x, 32), "");
   oy = LLVMBuildBitCast(x->bld, oy, int_type(x, 32), "");
   const unsigned mode =
      ((unsigned)info.mode0 & ~(LGPU_INTERP_MODE_CENTROID |
                                LGPU_INTERP_MODE_AT_SAMPLE)) |
      LGPU_INTERP_MODE_EXPLICIT;
   const unsigned ncomp = instr->def.num_components;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < ncomp; i++) {
      const unsigned attr = info.base * 4 + info.offset + info.comp0 + i;
      LLVMValueRef bits = emit_interp_off(x, attr, mode, ox, oy);
      comps[i] = info.is_float ? LLVMBuildBitCast(x->bld, bits,
                                                  f32_type(x), "")
                               : bits;
      if (attr + 1 > x->interp_channels)
         x->interp_channels = attr + 1;
   }
   def_set(x, &instr->def, comps, ncomp, info.is_float);
}

/* TCS output array store/load (stage execution landing 2):
 * a2 is the shared output array [32][declared_slots][4] in
 * translator slot space, one row per output vertex; patch
 * outputs (tessellation levels included -- ordinary patch
 * slots) land at row 0. Every invocation lane addresses the
 * same array, so cross-invocation output reads (before or
 * after a barrier) see exactly the native shared output
 * array's contents in program order. Addressing is the patch
 * channel-linear form (patch_io_chan): compact tess-level
 * elements, dynamic vertex and dynamic io offsets included.
 * The shim zero-initializes the array per patch, so a claimed
 * slot no invocation wrote reads back 0 where native would
 * expose the previous patch's stale value -- undefined in the
 * shader either way, and zero is the safer defined choice. */
static bool
record_output_chan(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
                unsigned base, unsigned comp0, unsigned chan_span,
                unsigned *chan_const, LLVMValueRef *dyn_chan)
{
   if (base >= LGPU_MAX_SLOTS ||
       x->declared_output_slots == 0 ||
       x->declared_output_slots > LGPU_MAX_SLOTS ||
       base >= x->declared_output_slots) {
      xlate_fail(x, "record output slot beyond declared outputs");
      return false;
   }
   if (!patch_io_chan(x, instr, base, comp0, true, chan_const, dyn_chan))
      return false;
   if (!*dyn_chan &&
       *chan_const + chan_span > x->declared_output_slots * 4) {
      xlate_fail(x, "record output channel beyond declared outputs");
      return false;
   }
   return true;
}

static void
xlate_record_store_output(struct lgpu_xlate *x,
                       nir_intrinsic_instr *instr,
                       LLVMValueRef vertex)
{
   const unsigned base = nir_intrinsic_base(instr);
   const unsigned comp0 = nir_intrinsic_component(instr);
   const unsigned mask = nir_intrinsic_write_mask(instr);
   const unsigned bit_size = nir_src_bit_size(instr->src[0]);
   if (bit_size != 32 && bit_size != 64) {
      xlate_fail(x, "record store_output bit_size out of subset");
      return;
   }
   /* Channel span of the masked components, for the constant
    * bounds check. */
   unsigned span = 0;
   for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++)
      if (mask & (1u << i))
         span = (bit_size == 64 ? 2 * i + 2 : i + 1);
   unsigned chan_const;
   LLVMValueRef dyn_chan;
   if (!record_output_chan(x, instr, base, comp0, span,
                        &chan_const, &dyn_chan))
      return;
   if (bit_size == 64) {
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
         if (!(mask & (1u << i)))
            continue;
         LLVMValueRef bits = def_comp_as(x, instr->src[0].ssa, i,
                                         false);
         if (!bits) {
            xlate_fail(x, "record store_output source missing");
            return;
         }
         LLVMValueRef halves[2];
         halves[0] = LLVMBuildTrunc(x->bld, bits, int_type(x, 32),
                                    "");
         halves[1] = LLVMBuildTrunc(
            x->bld,
            LLVMBuildLShr(x->bld, bits,
                          LLVMConstInt(i64, 32, false), ""),
            int_type(x, 32), "");
         for (unsigned h = 0; h < 2; h++) {
            LLVMValueRef ptr = patch_array_ptr(
               x, x->arg[2], x->declared_output_slots, vertex,
               chan_const + 2 * i + h, dyn_chan);
            LLVMValueRef store =
               LLVMBuildStore(x->bld, halves[h], ptr);
            LLVMSetAlignment(store, 4);
         }
      }
   } else {
      const bool out_float = x->out_is_float[base];
      for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
         if (!(mask & (1u << i)))
            continue;
         LLVMValueRef v = def_comp_as(x, instr->src[0].ssa, i,
                                      out_float);
         if (!v) {
            xlate_fail(x, "record store_output source missing");
            return;
         }
         LLVMValueRef ptr = patch_array_ptr(
            x, x->arg[2], x->declared_output_slots, vertex,
            chan_const + i, dyn_chan);
         /* The array is f32-typed host memory; integer outputs
          * store their raw bits through the i32 pointer the
          * patch addressing form returns, float outputs bitcast
          * to the same bits. */
         if (out_float)
            v = LLVMBuildBitCast(x->bld, v, int_type(x, 32), "");
         LLVMValueRef store = LLVMBuildStore(x->bld, v, ptr);
         LLVMSetAlignment(store, 4);
      }
   }
   if (base + 1 > x->nr_output_slots)
      x->nr_output_slots = base + 1;
}

static void
xlate_record_load_output(struct lgpu_xlate *x,
                      nir_intrinsic_instr *instr,
                      LLVMValueRef vertex)
{
   const unsigned base = nir_intrinsic_base(instr);
   const unsigned comp0 = nir_intrinsic_component(instr);
   const unsigned ncomp = instr->def.num_components;
   if (instr->def.bit_size != 32 && instr->def.bit_size != 64) {
      xlate_fail(x, "record load_output bit_size out of subset");
      return;
   }
   const unsigned chan_step = instr->def.bit_size == 64 ? 2 : 1;
   unsigned chan_const;
   LLVMValueRef dyn_chan;
   if (!record_output_chan(x, instr, base, comp0, chan_step * ncomp,
                        &chan_const, &dyn_chan))
      return;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   if (instr->def.bit_size == 64) {
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      for (unsigned i = 0; i < ncomp; i++) {
         const unsigned chan = chan_const + 2 * i;
         LLVMValueRef lo = LLVMBuildLoad2(
            x->bld, int_type(x, 32),
            patch_array_ptr(x, x->arg[2], x->declared_output_slots,
                            vertex, chan, dyn_chan), "");
         LLVMSetAlignment(lo, 4);
         LLVMValueRef hi = LLVMBuildLoad2(
            x->bld, int_type(x, 32),
            patch_array_ptr(x, x->arg[2], x->declared_output_slots,
                            vertex, chan + 1, dyn_chan), "");
         LLVMSetAlignment(hi, 4);
         LLVMValueRef bits = LLVMBuildOr(
            x->bld, LLVMBuildZExt(x->bld, lo, i64, ""),
            LLVMBuildShl(x->bld, LLVMBuildZExt(x->bld, hi, i64, ""),
                         LLVMConstInt(i64, 32, false), ""),
            "");
         comps[i] = x->out_is_double[base]
            ? LLVMBuildBitCast(x->bld, bits, f64_type(x), "")
            : bits;
      }
      def_set(x, &instr->def, comps, ncomp, x->out_is_double[base]);
   } else {
      const bool is_float = x->out_is_float[base];
      for (unsigned i = 0; i < ncomp; i++) {
         LLVMValueRef bits = LLVMBuildLoad2(
            x->bld, int_type(x, 32),
            patch_array_ptr(x, x->arg[2], x->declared_output_slots,
                            vertex, chan_const + i, dyn_chan), "");
         LLVMSetAlignment(bits, 4);
         comps[i] = is_float
            ? LLVMBuildBitCast(x->bld, bits, f32_type(x), "")
            : bits;
      }
      def_set(x, &instr->def, comps, ncomp, is_float);
   }
}

static LLVMValueRef
tcs_vertex_index(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
                 unsigned src_idx)
{
   LLVMValueRef vertex = def_comp_as(x, instr->src[src_idx].ssa, 0,
                                     false);
   if (!vertex) {
      xlate_fail(x, "per-vertex output index missing");
      return NULL;
   }
   if (LLVMGetIntTypeWidth(LLVMTypeOf(vertex)) != 32)
      vertex = LLVMBuildTrunc(x->bld, vertex, int_type(x, 32), "");
   return vertex;
}

static void
xlate_store_output(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   const unsigned base = nir_intrinsic_base(instr);
   const unsigned comp0 = nir_intrinsic_component(instr);
   const unsigned mask = nir_intrinsic_write_mask(instr);
   nir_src *offset = nir_get_io_offset_src(instr);
   /* gl_SampleMask (xlate B-OUT tail): emitted at the store site,
    * in program order, as smaskwrite -- the interpreter records
    * the words sequentially, so the last store wins per word,
    * which is the native array-store semantics.  The word index
    * rides the store's own offset (constant for the declared
    * int[1] output at the supported sample counts, dynamic in
    * general); the value is the store's source word.  This runs
    * before the constant-offset refusal below: the mask output
    * is the one FS output whose offset is a real operand. */
   if (x->stage == MESA_SHADER_FRAGMENT &&
       nir_src_bit_size(instr->src[0]) == 32 &&
       nir_intrinsic_io_semantics(instr).location ==
          FRAG_RESULT_SAMPLE_MASK) {
      LLVMValueRef idx;
      if (nir_src_is_const(*offset)) {
         idx = LLVMConstInt(int_type(x, 32),
                            nir_src_as_uint(*offset), false);
      } else {
         idx = def_comp_as(x, offset->ssa, 0, false);
         if (!idx) {
            xlate_fail(x, "store_output sample-mask index missing");
            return;
         }
      }
      for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
         if (!(mask & (1u << i)))
            continue;
         LLVMValueRef v = def_comp_as(x, instr->src[0].ssa, i, false);
         if (!v) {
            xlate_fail(x, "store_output source missing");
            return;
         }
         emit_smaskwrite(x, idx, v);
      }
      return;
   }
   if (x->stage == MESA_SHADER_TESS_CTRL) {
      /* Patch output store: row 0 of the shared a2 array. The
       * patch addressing form carries compact (tess levels) and
       * dynamic io offsets, so it runs before the constant-
       * offset refusal below. */
      xlate_record_store_output(x, instr, NULL);
      return;
   }
   if (x->stage == MESA_SHADER_TASK) {
      /* Task has no shader outputs; its results are the payload
       * writes and the launch grid. Decline by name rather than
       * falling into the FS collection model. */
      xlate_fail(x, "store_output in task subset");
      return;
   }
   if (x->stage == MESA_SHADER_MESH) {
      /* Mesh outputs are per-vertex/per-primitive array stores
       * (store_per_vertex_output / store_per_primitive_output
       * into the a2 output array); a plain store_output names a
       * non-arrayed output (the NV primitive-indices flat array
       * form), which the install gate refuses. Decline by name
       * rather than falling into the FS collection model. */
      xlate_fail(x, "store_output in mesh subset");
      return;
   }
   if (x->stage == MESA_SHADER_GEOMETRY) {
      /* GS current-vertex record store: the same channel-linear
       * form on the per-lane a2 record (vertex row absent), so
       * compact outputs and dynamic io offsets are address
       * arithmetic exactly as at TCS. emit_vertex copies the
       * record to the emit log; the record itself persists
       * across emits, as the native output registers do. */
      xlate_record_store_output(x, instr, NULL);
      return;
   }
   /* The io offset selects the array element in channel units
    * (xlate B-OUTARRAY): nir_lower_io builds it as index
    * arithmetic (0 + (0 << 2) for element 0 of a vec4 array), so
    * fold it with const_eval_u64 exactly as xlate_load_input
    * does instead of accepting only a bare load_const 0.  A
    * dynamic offset (runtime-indexed output array) still
    * declines: the collection model below is immediate-indexed.
    * A non-slot-aligned offset declines too: the component
    * field carries the within-slot part, so an offset that is
    * not a multiple of 4 names a shape this carriage does not
    * express. */
   uint64_t io_off_val;
   if (!const_eval_u64(offset->ssa, 0, &io_off_val)) {
      xlate_fail(x, "store_output with non-constant offset");
      return;
   }
   if (io_off_val % 4 != 0) {
      xlate_fail(x, "store_output offset not slot-aligned");
      return;
   }
   if (io_off_val / 4 >= LGPU_MAX_SLOTS) {
      xlate_fail(x, "store_output slot/bit_size out of subset");
      return;
   }
   const unsigned io_slot = (unsigned)(io_off_val / 4);
   if (base >= LGPU_MAX_SLOTS ||
       (nir_src_bit_size(instr->src[0]) != 32 &&
        nir_src_bit_size(instr->src[0]) != 64)) {
      xlate_fail(x, "store_output slot/bit_size out of subset");
      return;
   }

   if (x_stage_record_graphics(x)) {
      /* Record-graphics output stores: VS (64-slot shim table,
       * widened from 8 for GS/TES-feeding VSs 2026-12-26; the
       * narrow non-GS/TES gate still admits at most 8) and TES
       * (64-slot record, stage execution landing 1) share the
       * a2/a3 slot-record carriage.
       * VS array-element stores (B-VSGLOBAL, revisiting the
       * B-OUTARRAY named decision): that decision kept a nonzero
       * VS io offset declining because no population exercised
       * it.  The B-VSGLOBAL variant-gate widening (one-element
       * pipelines) created the population: interface_matching
       * VSs writing struct/array varyings at nonzero offsets now
       * reach the translator, and declining them would
       * reintroduce xlate declines the census round retired.
       * Admit exactly the FS carriage: slot = base + io_slot in
       * the output record, nr_output_slots extended.  The bound
       * is the VS shim's slot table (LP_LGPU_VS_MAX_SLOTS, 64):
       * a store beyond it declines honestly (native fallback)
       * rather than translating into a record the shim would
       * clip-all.  Dynamic/non-slot-aligned offsets already
       * declined above, as at FS. */
      const unsigned slot = base + io_slot;
      const unsigned slot_cap = LGPU_MAX_SLOTS;
      if (slot >= slot_cap) {
         xlate_fail(x, "store_output record slot beyond shim table");
         return;
      }
      if (nir_src_bit_size(instr->src[0]) == 64) {
         /* VS 64-bit output stores (Landing 2, mirroring xlate
          * B-F64IN's FS load_input): a double component occupies
          * two adjacent record channels of its slot (component 0
          * = channels 0,1; component 2 = channels 2,3), stored
          * lo then hi as raw 32-bit words.  The shim copies the
          * record slots verbatim into vertex_header data[], so
          * the pair arrives exactly where B-F64IN's flat interp
          * channels read it.  Flat-only needs no check here:
          * Vulkan forbids interpolating 64-bit varyings and the
          * FS side already refuses a non-flat double input.
          * Boundary exact, as B-F64IN: only a declared double
          * leaf (int64 is a different unpopulated shape), an
          * even component, and written components contained in
          * the slot (a dvec3/dvec4 spanning slots is
          * unpopulated). */
         /* Capability tranche generalization, mirroring the FS
          * load_input side: channels are linear across slots
          * (a dvec3/dvec4 or odd-channel struct member spans
          * the slot boundary as the native record does) and an
          * int64 leaf stores the same raw lo/hi pair.  The one
          * bound left is the shim's slot table. */
         for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
            if ((mask & (1u << i)) &&
                slot + (comp0 + 2 * i + 1) / 4 >= slot_cap) {
               xlate_fail(x,
                          "store_output record slot beyond shim table");
               return;
            }
         }
         for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
            if (!(mask & (1u << i)))
               continue;
            LLVMValueRef bits = def_comp_as(x, instr->src[0].ssa, i,
                                            false);
            if (!bits) {
               xlate_fail(x, "store_output source missing");
               return;
            }
            LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
            LLVMValueRef halves[2];
            halves[0] = LLVMBuildTrunc(x->bld, bits, int_type(x, 32),
                                       "");
            halves[1] = LLVMBuildTrunc(
               x->bld,
               LLVMBuildLShr(x->bld, bits,
                             LLVMConstInt(i64, 32, false), ""),
               int_type(x, 32), "");
            for (unsigned h = 0; h < 2; h++) {
               const unsigned chan = comp0 + 2 * i + h;
               LLVMValueRef ptr = record_ptr(x, x->arg[2], x->arg[3],
                                             slot + chan / 4, chan % 4);
               LLVMValueRef store = LLVMBuildStore(x->bld, halves[h],
                                                   ptr);
               LLVMSetAlignment(store, 4);
            }
         }
         for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
            if (!(mask & (1u << i)))
               continue;
            const unsigned last = slot + (comp0 + 2 * i + 1) / 4;
            if (last + 1 > x->nr_output_slots)
               x->nr_output_slots = last + 1;
         }
         return;
      }
      /* VS outputs are raw 32-bit record slots, laid out exactly as
       * the native draw codegen lays them into the vertex_header
       * data[] slots: each component is stored in the output's own
       * kind (float as float, integer as integer), so an integer
       * output's bits reach the slot unconverted -- no float
       * conversion of integer varyings anywhere on the path (the
       * VS shim copies the slots verbatim, and the FS side reads
       * flat integer inputs back through the FLAT interp path,
       * whose a0 coefficient is the same bits).  Integer varyings
       * are flat by definition, so no interpolation semantics are
       * involved.  (xlate-vsint: this replaces the former
       * "store_output of non-float VS output" refusal.) */
      const bool out_float = x->out_is_float[base];
      for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
         if (!(mask & (1u << i)))
            continue;
         LLVMValueRef v = def_comp_as(x, instr->src[0].ssa, i,
                                      out_float);
         if (!v) {
            xlate_fail(x, "store_output source missing");
            return;
         }
         /* a2 = output slot base, a3 = slot stride (bytes). */
         LLVMValueRef ptr = record_ptr(x, x->arg[2], x->arg[3], slot,
                                       comp0 + i);
         LLVMValueRef store = LLVMBuildStore(x->bld, v, ptr);
         LLVMSetAlignment(store, 4);
      }
      if (slot + 1 > x->nr_output_slots)
         x->nr_output_slots = slot + 1;
      return;
   }

   if (nir_src_bit_size(instr->src[0]) == 64) {
      /* 64-bit store_output outside the record stages (FS
       * color/depth/stencil/sample-mask): no population prices
       * it; B-F64IN admitted FS 64-bit load_input only, so this
       * keeps declining. */
      xlate_fail(x, "store_output 64-bit non-record output out of subset");
      return;
   }

   /* Fragment outputs (xlate B-OUT generalized the S2 DATA0-only
    * surface): the color outputs FRAG_RESULT_DATA0..7 collect per
    * slot, FRAG_RESULT_DEPTH collects as the fragment depth,
    * FRAG_RESULT_STENCIL collects as the shader-written stencil
    * reference, and FRAG_RESULT_SAMPLE_MASK was emitted at the
    * store site above as smaskwrite (xlate B-OUT tail). */
   const struct nir_io_semantics sem = nir_intrinsic_io_semantics(instr);
   if (sem.location == FRAG_RESULT_DEPTH) {
      if (io_slot != 0) {
         xlate_fail(x, "store_output depth/stencil with offset");
         return;
      }
      for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
         if (!(mask & (1u << i)))
            continue;
         LLVMValueRef v = def_comp_as(x, instr->src[0].ssa, i, true);
         if (!v) {
            xlate_fail(x, "store_output source missing");
            return;
         }
         x->fs_depth = v;
         x->fs_depth_def = instr->src[0].ssa;
         x->fs_depth_comp = i;
      }
      x->fs_depth_written = true;
      return;
   }
   if (sem.location == FRAG_RESULT_STENCIL) {
      if (io_slot != 0) {
         xlate_fail(x, "store_output depth/stencil with offset");
         return;
      }
      for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
         if (!(mask & (1u << i)))
            continue;
         LLVMValueRef v = def_comp_as(x, instr->src[0].ssa, i, false);
         if (!v) {
            xlate_fail(x, "store_output source missing");
            return;
         }
         x->fs_stencil = v;
         x->fs_stencil_def = instr->src[0].ssa;
         x->fs_stencil_comp = i;
      }
      x->fs_stencil_written = true;
      return;
   }
   if (sem.location < FRAG_RESULT_DATA0 ||
       sem.location >= FRAG_RESULT_DATA0 + LGPU_MAX_OUTPUTS) {
      xlate_fail(x, "store_output to non-DATA0 FS output");
      return;
   }
   /* Array element slot (B-OUTARRAY): an output array declared
    * at DATA0 stores element k at DATA0 + k, so the collection
    * slot is the location slot plus the folded io offset.  A
    * slot beyond DATA7 declines; the dual-source split below
    * then refuses a blend index of 1 on any nonzero slot,
    * array element included. */
   const unsigned slot = sem.location - FRAG_RESULT_DATA0 + io_slot;
   if (slot >= LGPU_MAX_OUTPUTS) {
      xlate_fail(x, "store_output FS slot beyond DATA7");
      return;
   }
   LLVMValueRef *col = x->fs_color[slot];
   nir_def **col_def = x->fs_color_def[slot];
   unsigned *col_comp = x->fs_color_comp[slot];
   bool *col_written = &x->fs_color_written[slot];
   /* DATA0 at blend index 0 (the color) or 1 (the dual-source
    * second source).  A dual-source store carries location DATA0
    * with dual_source_blend_index == 1 (set by nir_lower_io); it
    * must land in the second collection, not overwrite the primary
    * one: before this split both stores wrote fs_color and the
    * second silently won, so the epilogue emitted the index-1 value
    * as the color and the commit's src1 alias of src made every
    * dual_index_0 case produce the index-1 color. */
   if (slot == 0 && sem.dual_source_blend_index == 1) {
      col = x->fs_color1;
      col_def = x->fs_color1_def;
      col_comp = x->fs_color1_comp;
      col_written = &x->fs_color1_written;
   } else if (sem.dual_source_blend_index != 0) {
      /* A nonzero blend index on any other slot (or > 1 on DATA0)
       * names a per-target second source the shim's commit does
       * not consume; it declines as it did before B-OUT. */
      xlate_fail(x, "store_output dual-source blend index > 1");
      return;
   }
   for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
      if (!(mask & (1u << i)))
         continue;
      LLVMValueRef v = def_comp_as(x, instr->src[0].ssa, i, true);
      if (!v) {
         xlate_fail(x, "store_output source missing");
         return;
      }
      col[comp0 + i] = v;
      col_def[comp0 + i] = instr->src[0].ssa;
      col_comp[comp0 + i] = i;
   }
   *col_written = true;
}

/* ------------------------------------------------------------------ */
/* Compute intrinsics (S4). The addressing forms are the ones lvp's   */
/* NIR pipeline produces (see the S4 report): load_ubo reads          */
/* constants[binding] directly; load_ssbo / store_ssbo take a 64-bit  */
/* descriptor address (an lp_jit_buffer-shaped {base, num_elements}   */
/* record in the descriptor heap bound as constant buffer 1) or a     */
/* 32-bit SSBO binding index; shared accesses are byte offsets into   */
/* the SLM aperture. All bases come from the CS param block (spec     */
/* section 9 CS ABI, isa PARAM_CS_*), which the CS shim publishes     */
/* from the same lp_jit_resources the native path reads. The          */
/* 2026-12-20 section 9 amendment (xlate B-VSMEM) mirrors the buffer  */
/* areas for the VS stage under isa PARAM_VS_*: the VS shim          */
/* publishes the same state for VS launches, and the buffer surface  */
/* below runs at the VS stage against the VS words.                   */
/* ------------------------------------------------------------------ */

/* Workgroup-only surface (subgroup id, workgroup system
 * values): CS today; mesh/task join the class at their
 * landings. TES lanes are domain points -- none of it exists
 * there; TCS invocations are not a workgroup either (its
 * system values are invocation/patch values). */
static bool
cs_stage(struct lgpu_xlate *x)
{
   if (!x_stage_workgroup(x)) {
      xlate_fail(x, "compute intrinsic in non-CS stage");
      return false;
   }
   return true;
}

/* Shared-memory surface: workgroup stages plus TCS (landing
 * 2), whose patch invocations share one SLM buffer exactly as
 * a workgroup does -- the TCS shim provisions it and the
 * single warp's bar.wg arrival is trivially complete, so
 * visibility is by construction. */
static bool
shared_stage(struct lgpu_xlate *x)
{
   if (!x_stage_workgroup(x) &&
       x->stage != MESA_SHADER_TESS_CTRL) {
      xlate_fail(x, "shared intrinsic in stage without shared memory");
      return false;
   }
   return true;
}

/* Global-address memory forms (load_global / store_global /
 * global_atomic(_swap), xlate B-FSGLOBAL + B-VSGLOBAL): admitted
 * at the FS and VS stages as well as CS.  The FS/VS address
 * chains already bottom out in published stage state
 * (load_const_buf_base_addr_lvp / load_ubo / load_ssbo against
 * the FS/VS param areas; the VS block mirrors the CS buffer
 * areas since B-VSMEM), and the cs_load / cs_store /
 * emit_atomic_rmw machinery below is stage-agnostic.  Helper-lane
 * suppression needs no translator guard at FS: the FS shim
 * launches helper lanes born dead (initial_dead, lp_lgpu_fs.c),
 * the interpreter seeds its killed mask with them, and killed
 * lanes lose store/AMO side effects while keeping data flow
 * (lp_lgpu_interp.c) -- the same mask machinery the FS
 * ssbo_atomic admission already rides.  At VS there are no
 * helper lanes: every launched lane is a real vertex (the shim's
 * initial_mask covers exactly the batch's vertices), so atomics
 * execute once per vertex, matching native.  The genuinely
 * compute-only surface (workgroup/shared/scratch sysvals and
 * memory, barrier, subgroup id) keeps the cs_stage refusal
 * above at both FS and VS. */
static bool
cs_fs_vs_stage(struct lgpu_xlate *x)
{
   /* Every admitted stage (VS/FS/CS/TES/TCS/GS) carries the buffer
    * surface and the fence half of barrier; only workgroup
    * stages carry shared/barrier-arrival/subgroup-id (cs_stage;
    * TCS carries shared/barrier through shared_stage).
    * At TES/TCS/GS there are no helper lanes either: every launched
    * lane is a real domain point / patch invocation / input
    * primitive, so atomics
    * execute once per invocation, matching native. */
   if (!lgpu_stage_admitted(x->stage)) {
      xlate_fail(x, "compute intrinsic in unadmitted stage");
      return false;
   }
   return true;
}

/* True when a global-address value is derived from a
 * driver-published constant-buffer base (the descriptor-heap /
 * descriptor-set record form: load_const_buf_base_addr_lvp plus
 * offsets). Such an address is host-form in the native JIT
 * resources, so a native fallback dereferences it correctly.
 * An address with no constant-buffer-base leaf is an
 * app-supplied device address (buffer device address /
 * physical storage buffer pointer loaded from push constants,
 * a buffer, or a descriptor): GPU-form while the sim is
 * enabled, and the native JIT would dereference it as a host
 * pointer. The VS shim gates its native fallback on this
 * (lp_lgpu_program.global_addr_native_unsafe). Conservative:
 * any chain shape not recognised here counts as app-supplied. */
static bool
global_addr_has_const_base(nir_def *def, unsigned depth)
{
   if (!def || depth > 16)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (!instr)
      return false;
   if (instr->type == nir_instr_type_intrinsic)
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_const_buf_base_addr_lvp;
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      bool any = false;
      nir_foreach_phi_src(src, phi) {
         any = true;
         if (!global_addr_has_const_base(src->src.ssa, depth + 1))
            return false;
      }
      return any;
   }
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_iadd:
   case nir_op_isub:
      /* Base plus offset: the offset term's source does not
       * matter, it is a value in both address forms. */
      return global_addr_has_const_base(alu->src[0].src.ssa, depth + 1) ||
             global_addr_has_const_base(alu->src[1].src.ssa, depth + 1);
   case nir_op_mov:
   case nir_op_u2u64:
   case nir_op_i2i64:
   case nir_op_u2u32:
   case nir_op_i2i32:
      return global_addr_has_const_base(alu->src[0].src.ssa, depth + 1);
   case nir_op_bcsel:
      return global_addr_has_const_base(alu->src[1].src.ssa, depth + 1) &&
             global_addr_has_const_base(alu->src[2].src.ssa, depth + 1);
   default:
      return false;
   }
}

static void
note_global_addr(struct lgpu_xlate *x, nir_def *addr)
{
   if (!global_addr_has_const_base(addr, 0))
      x->global_addr_native_unsafe = true;
}

static LLVMValueRef
cs_offset(struct lgpu_xlate *x, nir_src *src)
{
   LLVMValueRef off = def_comp_as(x, src->ssa, 0, false);
   if (!off) {
      xlate_fail(x, "memory offset missing");
      return NULL;
   }
   const unsigned w = LLVMGetIntTypeWidth(LLVMTypeOf(off));
   if (w > 32)
      return LLVMBuildTrunc(x->bld, off, int_type(x, 32), "");
   if (w < 32)
      return LLVMBuildZExt(x->bld, off, int_type(x, 32), "");
   return off;
}

/* i32 GPU address of a UBO access.  Two source forms,
 * discriminated by the index source's bit size exactly as in
 * cs_ssbo_base: a 32-bit source is a buffer INDEX (base VA in
 * param word base_w + index, plus the access offset; index 0 is
 * the push-constant form from lvp_nir_lower_push_constants); a
 * 64-bit source is the ADDRESS OF an lp_buffer_descriptor in
 * descriptor-set memory -- the def of
 * load_const_buf_base_addr_lvp plus the binding offset, the form
 * llvmpipe's Vulkan lowering emits -- whose low word is the
 * descriptor's GPU address in the published shadow copy, and the
 * data base is the descriptor's first field.  Treating the 64-bit
 * form as an index emits a second param-word load through the
 * pointer value, producing a wild address (param_word(base_w +
 * descriptor VA)) that faults the interpreter's load path. */
/* Load the data base from an lp_buffer_descriptor record at GPU
 * address desc (the published shadow copy in descriptor-set
 * memory).  When bound_out is non-NULL, also load the record's
 * num_elements word (offset 8: lp_jit_buffer's second field) --
 * the bound native's robust-access checks read from this same
 * record (lp_llvm_buffer_num_elements on a 64-bit buffer offset
 * treats the offset as a pointer to the record).  The descriptor
 * shadow copies the record verbatim apart from the base slot, so
 * the word survives publishing.  When desc_out is non-NULL it
 * receives desc itself: the checked load's safe address, the
 * record being always a mapped, readable region. */
static LLVMValueRef
desc_record_base(struct lgpu_xlate *x, LLVMValueRef desc,
                 LLVMValueRef *bound_out, LLVMValueRef *desc_out)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef ptr =
      LLVMBuildIntToPtr(x->bld, desc, LLVMPointerType(i32, 0), "");
   LLVMValueRef base = LLVMBuildLoad2(x->bld, i32, ptr, "");
   LLVMSetAlignment(base, 4);
   if (bound_out) {
      LLVMValueRef nptr = LLVMBuildIntToPtr(
         x->bld,
         LLVMBuildAdd(x->bld, desc, LLVMConstInt(i32, 8, false), ""),
         LLVMPointerType(i32, 0), "");
      LLVMValueRef n = LLVMBuildLoad2(x->bld, i32, nptr, "");
      LLVMSetAlignment(n, 4);
      *bound_out = n;
   }
   if (desc_out)
      *desc_out = desc;
   return base;
}

/* The data base VA of a UBO access (cs_buffer_addr without the
 * access offset), with bound/desc outputs as in desc_record_base.
 * The index form publishes the slot's size in the param block at
 * word size_w + index (shim-published, see the robustness2 note
 * above cs_ssbo_base): bound_out receives it and desc_out the size
 * word's own address. */
static LLVMValueRef
cs_buffer_base(struct lgpu_xlate *x, unsigned base_w, unsigned size_w,
               nir_src *index_src, LLVMValueRef *bound_out,
               LLVMValueRef *desc_out)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef idx = def_comp_as(x, index_src->ssa, 0, false);
   if (!idx)
      return NULL;
   if (bound_out)
      *bound_out = NULL;
   if (desc_out)
      *desc_out = NULL;
   if (nir_src_bit_size(*index_src) == 64) {
      LLVMValueRef desc = LLVMBuildTrunc(x->bld, idx, i32, "");
      return desc_record_base(x, desc, bound_out, desc_out);
   }
   LLVMValueRef w = LLVMBuildAdd(x->bld, idx,
                                 LLVMConstInt(i32, base_w, false), "");
   if (bound_out || desc_out) {
      /* The size area appended beside the bases (PARAM_*_CONST_
       * SIZE_W) publishes the same num_elements the descriptor
       * form reads from its record; the checked load's safe
       * address is the size word itself, in the always-mapped
       * param block. */
      LLVMValueRef sw = LLVMBuildAdd(x->bld, idx,
                                     LLVMConstInt(i32, size_w, false),
                                     "");
      if (bound_out)
         *bound_out = param_word_dyn(x, sw);
      if (desc_out)
         *desc_out = param_word_addr(x, sw);
   }
   return param_word_dyn(x, w);
}

static LLVMValueRef
cs_buffer_addr(struct lgpu_xlate *x, unsigned base_w, unsigned size_w,
               nir_src *index_src, nir_src *offset_src)
{
   LLVMValueRef off = cs_offset(x, offset_src);
   LLVMValueRef base = cs_buffer_base(x, base_w, size_w, index_src,
                                      NULL, NULL);
   if (!base || !off)
      return NULL;
   return LLVMBuildAdd(x->bld, base, off, "");
}

/* The base VA for an ssbo access whose address source is either a
 * 64-bit descriptor address (dereference its base field, exactly
 * like the native ssbo_base_pointer) or a 32-bit binding index
 * (the calling stage's param-block SSBO area: FS its own map at
 * LGPU_PARAM_FS_SSBO_BASE_W, CS/VS/TES the shared 484-word layout
 * under per-stage constants -- stage execution landing 1 folded
 * the three per-stage copies into this one). */
static LLVMValueRef
stage_ssbo_base(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
                unsigned addr_idx, LLVMValueRef *bound_out,
                LLVMValueRef *desc_out)
{
   LLVMTypeRef i32 = int_type(x, 32);
   if (bound_out)
      *bound_out = NULL;
   if (desc_out)
      *desc_out = NULL;
   if (nir_src_bit_size(instr->src[addr_idx]) == 64) {
      LLVMValueRef desc = def_comp_as(x, instr->src[addr_idx].ssa, 0, false);
      if (!desc) {
         xlate_fail(x, "ssbo descriptor address missing");
         return NULL;
      }
      LLVMValueRef d32 = LLVMBuildTrunc(x->bld, desc, i32, "");
      return desc_record_base(x, d32, bound_out, desc_out);
   }
   LLVMValueRef idx = def_comp_as(x, instr->src[addr_idx].ssa, 0, false);
   if (!idx) {
      xlate_fail(x, "ssbo index missing");
      return NULL;
   }
   LLVMValueRef w = LLVMBuildAdd(
      x->bld, idx,
      LLVMConstInt(i32, param_ssbo_base_w(x), false), "");
   if (bound_out || desc_out) {
      LLVMValueRef sw = LLVMBuildAdd(
         x->bld, idx,
         LLVMConstInt(i32, param_ssbo_size_w(x), false), "");
      if (bound_out)
         *bound_out = param_word_dyn(x, sw);
      if (desc_out)
         *desc_out = param_word_addr(x, sw);
   }
   return param_word_dyn(x, w);
}

static void
cs_load(struct lgpu_xlate *x, nir_intrinsic_instr *instr, LLVMValueRef addr)
{
   const unsigned bs = instr->def.bit_size;
   if (LLVMGetIntTypeWidth(LLVMTypeOf(addr)) != 32)
      addr = LLVMBuildTrunc(x->bld, addr, int_type(x, 32), "");
   /* A bool element occupies one byte in memory and reloads as
    * a clean i32 0/1. */
   const unsigned elem_bytes = bs == 1 ? 1 : bs / 8;
   const unsigned load_bs = bs == 1 ? 8 : bs;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < instr->def.num_components; c++) {
      LLVMValueRef a = LLVMBuildAdd(
         x->bld, addr,
         LLVMConstInt(int_type(x, 32), c * elem_bytes, false),
         "");
      LLVMValueRef ptr = LLVMBuildIntToPtr(
         x->bld, a, LLVMPointerType(int_type(x, load_bs), 0), "");
      comps[c] = LLVMBuildLoad2(x->bld, int_type(x, load_bs), ptr, "");
      LLVMSetAlignment(comps[c], elem_bytes);
      if (bs == 1)
         comps[c] = LLVMBuildAnd(
            x->bld,
            LLVMBuildZExt(x->bld, comps[c], int_type(x, 32), ""),
            LLVMConstInt(int_type(x, 32), 1, false), "");
   }
   def_set(x, &instr->def, comps, instr->def.num_components, false);
}

static void
cs_store(struct lgpu_xlate *x, nir_intrinsic_instr *instr, LLVMValueRef addr,
         unsigned val_src_idx)
{
   nir_src *val_src = &instr->src[val_src_idx];
   const unsigned bs = nir_src_bit_size(*val_src);
   const unsigned nc = nir_src_num_components(*val_src);
   const unsigned mask = nir_intrinsic_write_mask(instr);
   if (LLVMGetIntTypeWidth(LLVMTypeOf(addr)) != 32)
      addr = LLVMBuildTrunc(x->bld, addr, int_type(x, 32), "");
   for (unsigned c = 0; c < nc; c++) {
      if (!(mask & (1u << c)))
         continue;
      LLVMValueRef v = def_comp_as(x, val_src->ssa, c, false);
      if (!v) {
         xlate_fail(x, "store value missing");
         return;
      }
      /* A bool element occupies one byte in memory. */
      const unsigned elem_bytes = bs == 1 ? 1 : bs / 8;
      const unsigned store_bs = bs == 1 ? 8 : bs;
      /* Store exactly the element width: a producer value
       * wider than the element (an i32 lane carrying an i8
       * result) stored through the element pointer writes
       * past the element and clobbers its neighbours, and a
       * narrower one leaves stale upper bytes.  Normalize
       * here so no producer width mismatch can reach memory,
       * whatever def it came from. */
      if (LLVMGetTypeKind(LLVMTypeOf(v)) == LLVMIntegerTypeKind &&
          LLVMGetIntTypeWidth(LLVMTypeOf(v)) != store_bs)
         v = LLVMGetIntTypeWidth(LLVMTypeOf(v)) > store_bs
                ? LLVMBuildTrunc(x->bld, v, int_type(x, store_bs), "")
                : LLVMBuildZExt(x->bld, v, int_type(x, store_bs), "");
      LLVMValueRef a = LLVMBuildAdd(
         x->bld, addr,
         LLVMConstInt(int_type(x, 32), c * elem_bytes, false),
         "");
      LLVMValueRef ptr = LLVMBuildIntToPtr(
         x->bld, a, LLVMPointerType(int_type(x, store_bs), 0), "");
      LLVMValueRef st = LLVMBuildStore(x->bld, v, ptr);
      LLVMSetAlignment(st, elem_bytes);
   }
}


/* ------------------------------------------------------------------ */
/* Scratch memory (nir_intrinsic_load_scratch / store_scratch).       */
/*                                                                    */
/* Native gallivm addresses a per-thread private buffer at            */
/* scratch_ptr + byte offset (visit_load_scratch / visit_store_       */
/* scratch in lp_bld_nir_soa.c), the buffer sized by the shader's     */
/* scratch_size. The model's per-lane provision is the lane's own     */
/* stack frame: the scratch area is one byte-array alloca in the      */
/* entry block, and accesses go through its integer address -- the    */
/* per-lane stacks are registered regions -- reusing the              */
/* cs_load/cs_store component walk. The alloca is uninitialized,      */
/* matching native scratch, whose initial contents are undefined.     */
/* ------------------------------------------------------------------ */

static LLVMValueRef
scratch_addr(struct lgpu_xlate *x, nir_src *off_src)
{
   if (!x->scratch_alloca && !x->scratch_base_arg) {
      const unsigned size = x->nir->scratch_size ? x->nir->scratch_size : 16;
      LLVMBasicBlockRef cur = LLVMGetInsertBlock(x->bld);
      LLVMBasicBlockRef entry = x->block_bb[0];
      LLVMValueRef term = LLVMGetBasicBlockTerminator(entry);
      if (term)
         LLVMPositionBuilderBefore(x->bld, term);
      else
         LLVMPositionBuilderAtEnd(x->bld, entry);
      x->scratch_alloca = LLVMBuildArrayAlloca(
         x->bld, LLVMInt8TypeInContext(x->ctx),
         LLVMConstInt(LLVMInt32TypeInContext(x->ctx), size, false), "");
      LLVMSetAlignment(x->scratch_alloca, 16);
      LLVMPositionBuilderAtEnd(x->bld, cur);
   }
   LLVMValueRef off = def_comp_as(x, off_src->ssa, 0, false);
   if (!off) {
      xlate_fail(x, "scratch offset missing");
      return NULL;
   }
   if (LLVMGetIntTypeWidth(LLVMTypeOf(off)) != 32)
      off = LLVMBuildTrunc(x->bld, off, int_type(x, 32), "");
   LLVMValueRef base = x->scratch_base_arg
      ? x->scratch_base_arg
      : LLVMBuildPtrToInt(x->bld, x->scratch_alloca,
                          int_type(x, 32), "");
   return LLVMBuildAdd(x->bld, base, off, "");
}

/* ------------------------------------------------------------------ */
/* Robust buffer access (the ACCESS_IN_BOUNDS checks).                */
/*                                                                    */
/* lvp's robustness lowering inserts no checks: lvp_nir_opt_          */
/* robustness only SETS ACCESS_IN_BOUNDS on a buffer access when      */
/* the pipeline's robustness state disables robust access for that    */
/* class, so an unflagged access obliges the backend to check.        */
/* Native gallivm checks every component against the descriptor's     */
/* num_elements and reads 0 / drops the store / skips the atomic      */
/* out of range (visit_load_ubo, emit_load_mem, emit_store_mem in     */
/* lp_bld_nir_soa.c; the bound is lp_llvm_buffer_num_elements, for    */
/* the descriptor-address form read from the descriptor record        */
/* itself).  The helpers below reproduce that construction in the     */
/* generated code, with the bound loaded from the record by           */
/* desc_record_base.  num_elements is in 32-bit units for constant    */
/* buffers and in bytes for storage buffers (the convention           */
/* lvp_descriptor_set.c's note machinery uses for the same word).     */
/*                                                                    */
/* The index (32-bit) address form's bound comes from the param       */
/* block's size areas (PARAM_*_SIZE_W, appended to the pinned map    */
/* 2026-12-18 beside the bases, in the same units); the checked       */
/* load's safe address in that form is the size word itself, the      */
/* param block being always mapped.                                   */
/* ------------------------------------------------------------------ */

/* The component limit in units of the access's element size,
 * converted from the raw num_elements word exactly as native
 * converts it (visit_load_ubo's scaling for constant buffers;
 * ssbo_base_pointer's num_elements >> shift for storage buffers). */
static LLVMValueRef
robust_limit(struct lgpu_xlate *x, LLVMValueRef bound_raw,
             unsigned bit_size, bool raw_is_bytes)
{
   LLVMTypeRef i32 = int_type(x, 32);
   if (raw_is_bytes) {
      const unsigned shift = bit_size == 64 ? 3 : bit_size == 32 ? 2 :
                             bit_size == 16 ? 1 : 0;
      if (!shift)
         return bound_raw;
      return LLVMBuildLShr(x->bld, bound_raw,
                           LLVMConstInt(i32, shift, false), "");
   }
   switch (bit_size) {
   case 64:
      return LLVMBuildLShr(x->bld, bound_raw,
                           LLVMConstInt(i32, 1, false), "");
   case 16:
      return LLVMBuildShl(x->bld, bound_raw,
                          LLVMConstInt(i32, 1, false), "");
   case 8:
      return LLVMBuildShl(x->bld, bound_raw,
                          LLVMConstInt(i32, 2, false), "");
   default:
      return bound_raw;
   }
}

/* (byte offset in element units) + comp, unsigned-compared against
 * the limit: native's lp_offset_in_range test. */
static LLVMValueRef
robust_in_range(struct lgpu_xlate *x, LLVMValueRef off, unsigned comp,
                unsigned bit_size, LLVMValueRef limit)
{
   LLVMTypeRef i32 = int_type(x, 32);
   const unsigned shift = bit_size == 64 ? 3 : bit_size == 32 ? 2 :
                          bit_size == 16 ? 1 : 0;
   LLVMValueRef elem = off;
   if (shift)
      elem = LLVMBuildLShr(x->bld, off,
                           LLVMConstInt(i32, shift, false), "");
   if (comp)
      elem = LLVMBuildAdd(x->bld, elem,
                          LLVMConstInt(i32, comp, false), "");
   return LLVMBuildICmp(x->bld, LLVMIntULT, elem, limit, "");
}

/* cs_load with the robust check: an out-of-range component reads 0.
 * The load itself must not run at the wild address (the interp
 * faults a live lane on an unmapped load), so it is pointed at the
 * descriptor record -- always a mapped, readable region -- for
 * out-of-range lanes and the value selected, the shape of native's
 * select-to-null-pointer load; the record plays the null page. */
static void
cs_load_checked(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
                LLVMValueRef base, LLVMValueRef off, LLVMValueRef limit,
                LLVMValueRef desc)
{
   const unsigned bs = instr->def.bit_size;
   if (LLVMGetIntTypeWidth(LLVMTypeOf(base)) != 32)
      base = LLVMBuildTrunc(x->bld, base, int_type(x, 32), "");
   const unsigned elem_bytes = bs == 1 ? 1 : bs / 8;
   const unsigned load_bs = bs == 1 ? 8 : bs;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < instr->def.num_components; c++) {
      LLVMValueRef in_range = robust_in_range(x, off, c, bs, limit);
      LLVMValueRef a = LLVMBuildAdd(
         x->bld, LLVMBuildAdd(x->bld, base, off, ""),
         LLVMConstInt(int_type(x, 32), c * elem_bytes, false), "");
      LLVMValueRef safe = LLVMBuildSelect(x->bld, in_range, a, desc, "");
      LLVMValueRef ptr = LLVMBuildIntToPtr(
         x->bld, safe, LLVMPointerType(int_type(x, load_bs), 0), "");
      LLVMValueRef v = LLVMBuildLoad2(x->bld, int_type(x, load_bs),
                                      ptr, "");
      LLVMSetAlignment(v, elem_bytes);
      comps[c] = LLVMBuildSelect(
         x->bld, in_range, v,
         LLVMConstInt(int_type(x, load_bs), 0, false), "");
      if (bs == 1)
         comps[c] = LLVMBuildAnd(
            x->bld,
            LLVMBuildZExt(x->bld, comps[c], int_type(x, 32), ""),
            LLVMConstInt(int_type(x, 32), 1, false), "");
   }
   def_set(x, &instr->def, comps, instr->def.num_components, false);
}

/* cs_store with the robust check: an out-of-range component store
 * is dropped.  A store cannot be value-selected or rerouted (the
 * rerouted store would still write), so it runs under a
 * block-split diamond -- the emit_atomic64_rmw idiom: the builder
 * ends in the continuation block, where the block walker
 * continues. */
static void
cs_store_checked(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
                 LLVMValueRef base, LLVMValueRef off, LLVMValueRef limit,
                 unsigned val_src_idx)
{
   nir_src *val_src = &instr->src[val_src_idx];
   const unsigned bs = nir_src_bit_size(*val_src);
   const unsigned nc = nir_src_num_components(*val_src);
   const unsigned mask = nir_intrinsic_write_mask(instr);
   if (LLVMGetIntTypeWidth(LLVMTypeOf(base)) != 32)
      base = LLVMBuildTrunc(x->bld, base, int_type(x, 32), "");
   for (unsigned c = 0; c < nc; c++) {
      if (!(mask & (1u << c)))
         continue;
      LLVMValueRef v = def_comp_as(x, val_src->ssa, c, false);
      if (!v) {
         xlate_fail(x, "store value missing");
         return;
      }
      const unsigned elem_bytes = bs == 1 ? 1 : bs / 8;
      const unsigned store_bs = bs == 1 ? 8 : bs;
      /* Element-width normalization, as in cs_store. */
      if (LLVMGetTypeKind(LLVMTypeOf(v)) == LLVMIntegerTypeKind &&
          LLVMGetIntTypeWidth(LLVMTypeOf(v)) != store_bs)
         v = LLVMGetIntTypeWidth(LLVMTypeOf(v)) > store_bs
                ? LLVMBuildTrunc(x->bld, v, int_type(x, store_bs), "")
                : LLVMBuildZExt(x->bld, v, int_type(x, store_bs), "");
      LLVMValueRef in_range = robust_in_range(x, off, c, bs, limit);
      LLVMValueRef a = LLVMBuildAdd(
         x->bld, LLVMBuildAdd(x->bld, base, off, ""),
         LLVMConstInt(int_type(x, 32), c * elem_bytes, false), "");
      LLVMValueRef ptr = LLVMBuildIntToPtr(
         x->bld, a, LLVMPointerType(int_type(x, store_bs), 0), "");
      LLVMBasicBlockRef then_bb = LLVMAppendBasicBlockInContext(
         x->ctx, x->func, "lgpu_robust_then");
      LLVMBasicBlockRef cont_bb = LLVMAppendBasicBlockInContext(
         x->ctx, x->func, "lgpu_robust_cont");
      LLVMBuildCondBr(x->bld, in_range, then_bb, cont_bb);
      LLVMPositionBuilderAtEnd(x->bld, then_bb);
      LLVMValueRef st = LLVMBuildStore(x->bld, v, ptr);
      LLVMSetAlignment(st, elem_bytes);
      LLVMBuildBr(x->bld, cont_bb);
      LLVMPositionBuilderAtEnd(x->bld, cont_bb);
   }
}

/* load_ubo for one stage's constant-base area: the unchecked path
 * is the historical cs_buffer_addr + cs_load; an access without
 * ACCESS_IN_BOUNDS takes the checked path (descriptor-record
 * bound, or the param-block size word in the index form). */
static void
xlate_load_ubo(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
               unsigned base_w, unsigned size_w)
{
   if (!(nir_intrinsic_access(instr) & ACCESS_IN_BOUNDS)) {
      LLVMValueRef bound = NULL, desc = NULL;
      LLVMValueRef base = cs_buffer_base(x, base_w, size_w,
                                         &instr->src[0], &bound, &desc);
      LLVMValueRef off = cs_offset(x, &instr->src[1]);
      if (!base || !off)
         return;
      if (!bound) {
         xlate_fail(x, "robust ubo load: no bound published");
         return;
      }
      cs_load_checked(x, instr, base, off,
                      robust_limit(x, bound, instr->def.bit_size, false),
                      desc);
      return;
   }
   LLVMValueRef addr = cs_buffer_addr(x, base_w, size_w, &instr->src[0],
                                      &instr->src[1]);
   if (addr)
      cs_load(x, instr, addr);
}

/* load_ssbo / store_ssbo for the calling stage (stage_ssbo_base
 * selects the stage's base area): the unchecked path is the
 * historical base + cs_load / cs_store; an access without
 * ACCESS_IN_BOUNDS takes the checked path, with the bound from
 * the descriptor record (descriptor form) or the param-block size
 * word (index form). */
/* Atomic-access ordering (entrants L3, 2026-12-25): an
 * atomicStore/atomicLoad lowers to a plain SSBO/global
 * store/load carrying ACCESS_ATOMIC, and the ordering that
 * access flag names was dropped end to end -- no fence in the
 * generated code, and the interpreter's fence arm was a no-op
 * -- so a payload store could become visible after the guard
 * store that publishes it, across FS stamps on llvmpipe
 * threads (memory_model message_passing .frag). The guard
 * access now carries its half of the ordering: fence.rel
 * before an atomic-access store, fence.acq after an
 * atomic-access load, at system scope (the access flag carries
 * no scope; system is the conservative form, and the
 * interpreter executes every fence scope as a host seq-cst
 * fence). Scope of the fix: SSBO and global accesses at every
 * stage that admits them (FS/VS/CS); shared/scratch accesses
 * are workgroup/private and keep program order under the
 * scheduler, and atomicRMW already serializes through the AMO
 * service. */
static bool
access_atomic(nir_intrinsic_instr *instr)
{
   return (nir_intrinsic_access(instr) & ACCESS_ATOMIC) != 0;
}

static void
xlate_load_ssbo(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   const bool robust =
      !(nir_intrinsic_access(instr) & ACCESS_IN_BOUNDS);
   LLVMValueRef bound = NULL, desc = NULL;
   LLVMValueRef base = stage_ssbo_base(x, instr, 0,
                                       robust ? &bound : NULL,
                                       robust ? &desc : NULL);
   LLVMValueRef off = cs_offset(x, &instr->src[1]);
   if (!base || !off)
      return;
   if (!robust) {
      cs_load(x, instr, LLVMBuildAdd(x->bld, base, off, ""));
   } else if (!bound) {
      xlate_fail(x, "robust ssbo load: no bound published");
   } else {
      cs_load_checked(x, instr, base, off,
                      robust_limit(x, bound, instr->def.bit_size, true),
                      desc);
   }
   if (!x->fail && access_atomic(instr))
      emit_fence(x, LGPU_FENCE_ACQ_FUNCT7, LGPU_FENCE_SCOPE_SYS);
}

static void
xlate_store_ssbo(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   const bool robust =
      !(nir_intrinsic_access(instr) & ACCESS_IN_BOUNDS);
   LLVMValueRef bound = NULL;
   LLVMValueRef base = stage_ssbo_base(x, instr, 1,
                                        robust ? &bound : NULL, NULL);
   LLVMValueRef off = cs_offset(x, &instr->src[2]);
   if (!base || !off)
      return;
   if (access_atomic(instr))
      emit_fence(x, LGPU_FENCE_REL_FUNCT7, LGPU_FENCE_SCOPE_SYS);
   if (!robust) {
      cs_store(x, instr, LLVMBuildAdd(x->bld, base, off, ""), 0);
   } else if (!bound) {
      xlate_fail(x, "robust ssbo store: no bound published");
   } else {
      cs_store_checked(x, instr, base, off,
                       robust_limit(x, bound,
                                    nir_src_bit_size(instr->src[0]), true),
                       0);
   }
}


/* Three consecutive CSRs as an i32 vec3 def (system values). */
static void
cs_sysval3(struct lgpu_xlate *x, nir_intrinsic_instr *instr, uint32_t csr0)
{
   LLVMValueRef comps[3];
   for (unsigned c = 0; c < 3; c++) {
      comps[c] = emit_csrr(x, csr0 + c);
   }
   def_set(x, &instr->def, comps, 3, false);
}

/* ------------------------------------------------------------------ */
/* Bindless image ops: tex.load / tex.store / iatom.                 */
/* ------------------------------------------------------------------ */

/* tex.store staging (Landing 2, slot table section 6): axis
 * coords in source bank slots 0..2, slot 3 zero, the data
 * anchored at slots 4..7; image handle in t1; the word's rd
 * field is 0 (a store names no destination bank and creates no
 * outstanding state) and its rs2 field is the source bank.
 * No result comes back.
 *
 * The instruction word carries no width (ruling (a), 2026-12-07,
 * applied to the store: the texel width is the image descriptor's
 * format, decided by the tex service at execution). Staging is
 * not width-free: a 64-bit single-channel value sits as the pair
 * at slot 4 (low word) and slot 5 (high word); the remaining
 * data slots are zero. 32-bit values stage one word per slot. */
static void
emit_tex_store(struct lgpu_xlate *x, LLVMValueRef coord_bits[4],
               LLVMValueRef data_bits[4], LLVMValueRef img_handle,
               bool is64)
{
   const uint32_t word =
      ((LGPU_TEX_FUNCT5 & 0x7F) << 25) |
      (LGPU_SPR_SRC_BANK << 20) /* rs2 field = source bank */ |
      (6 << 15) /* rs1 = t1 (x6) */ |
      ((LGPU_TEX_F3_STORE & 0x7) << 12) |
      (0 << 7) /* rd field = 0: no destination bank */ |
      LGPU_OP_CUSTOM1;
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef zero = LLVMConstInt(i32, 0, false);
   LLVMValueRef data[4];
   if (is64) {
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      data[0] = LLVMBuildTrunc(x->bld, data_bits[0], i32, "");
      data[1] = LLVMBuildTrunc(
         x->bld,
         LLVMBuildLShr(x->bld, data_bits[0],
                       LLVMConstInt(i64, 32, false), ""), i32, "");
      data[2] = zero;
      data[3] = zero;
   } else {
      for (unsigned i = 0; i < 4; i++)
         data[i] = data_bits[i];
   }
   LLVMValueRef slots[16];
   for (unsigned i = 0; i < 4; i++)
      slots[i] = coord_bits[i];
   for (unsigned i = 0; i < 4; i++)
      slots[4 + i] = data[i];
   LLVMValueRef outs[5];
   emit_tex_bank(x, word, slots, 8, img_handle, zero, outs, 0);
}

/* iatom staging (pinned 2026-12-07, ruling (a'); Landing 2
 * bank model): axis coords in source bank slots 0..2, the value
 * operand in slot 4 and the compare operand in slot 5, image
 * handle in t1. The old texel value comes back in destination
 * bank slot 0 (and slot 1 for 64-bit ops).
 *
 * The instruction word carries no width (ruling (a),
 * 2026-12-07: the RMW width is the image descriptor's format,
 * decided by the tex service at execution). Staging is not
 * width-free: 64-bit operands stage as pairs -- value at
 * slots 4/5, compare at slots 6/7, low word first -- and the
 * 64-bit old value returns as the pair at slots 0/1; 32-bit
 * operands stage one word each. */
static void
emit_tex_atomic(struct lgpu_xlate *x, unsigned funct3, unsigned aux,
                LLVMValueRef coord_bits[4], LLVMValueRef value_bits,
                LLVMValueRef compare_bits, LLVMValueRef img_handle,
                bool is64, LLVMValueRef out_bits[1])
{
   const uint32_t word =
      ((((aux << 5) | LGPU_IATOM_FUNCT5) & 0x7F) << 25) |
      (LGPU_SPR_SRC_BANK << 20) /* rs2 field = source bank */ |
      (6 << 15) /* rs1 = t1 (x6) */ |
      ((funct3 & 0x7) << 12) |
      (LGPU_SPR_DST_BANK << 7) /* rd field = destination bank */ |
      LGPU_OP_CUSTOM1;
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef zero = LLVMConstInt(i32, 0, false);
   LLVMValueRef v = value_bits, c = compare_bits;
   if (LLVMGetIntTypeWidth(LLVMTypeOf(v)) == 32)
      v = LLVMBuildZExt(x->bld, v, i64, "");
   if (LLVMGetIntTypeWidth(LLVMTypeOf(c)) == 32)
      c = LLVMBuildZExt(x->bld, c, i64, "");
   LLVMValueRef vlo = LLVMBuildTrunc(x->bld, v, i32, "");
   LLVMValueRef vhi = LLVMBuildTrunc(
      x->bld, LLVMBuildLShr(x->bld, v, LLVMConstInt(i64, 32, false), ""),
      i32, "");
   LLVMValueRef clo = LLVMBuildTrunc(x->bld, c, i32, "");
   LLVMValueRef chi = LLVMBuildTrunc(
      x->bld, LLVMBuildLShr(x->bld, c, LLVMConstInt(i64, 32, false), ""),
      i32, "");
   LLVMValueRef slots[16];
   for (unsigned i = 0; i < 4; i++)
      slots[i] = coord_bits[i];
   slots[4] = vlo;
   slots[5] = is64 ? vhi : clo;
   slots[6] = is64 ? clo : zero;
   slots[7] = is64 ? chi : zero;
   LLVMValueRef outs[5];
   emit_tex_bank(x, word, slots, 8, img_handle, zero, outs, 2);
   LLVMValueRef lo = outs[0];
   if (is64) {
      LLVMValueRef hi = outs[1];
      out_bits[0] = LLVMBuildOr(
         x->bld, LLVMBuildZExt(x->bld, lo, i64, ""),
         LLVMBuildShl(x->bld, LLVMBuildZExt(x->bld, hi, i64, ""),
                      LLVMConstInt(i64, 32, false), ""), "");
   } else {
      out_bits[0] = lo;
   }
}

/* Shared gates for the bindless image family: FS/CS/VS (the VS
 * param block has carried a handle area, words 52..83, since
 * B-VSTEX, and handle tracing, storage publication and the tex_op
 * service are stage-generic; VS has no helper lanes, so image
 * stores/atomics execute once per vertex, matching native), no
 * subpass images (subpass LOADS route to the dedicated fetch
 * path in xlate_subpass_load before reaching this gate; the store / atomic / sparse forms
 * stay gated here -- an input attachment is read-only), and the
 * handle src must have been traced to a slot by the prepass.
 * Multisample images are in scope since the sample-stride
 * landing (gates item 2): the per-sample stride is published in
 * the tex service's side table and each form stages the sample
 * index (load: the level/sample slot, slot table section 4;
 * store/atomic: source-bank slot 3). */
static bool
image_op_common(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
                int *out_slot)
{
   if (!lgpu_stage_admitted(x->stage)) {
      xlate_fail(x, "image op in unadmitted stage");
      return false;
   }
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(instr);
   if (dim == GLSL_SAMPLER_DIM_SUBPASS ||
       dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
      xlate_fail(x, "image op on subpass image outside subset");
      return false;
   }
   nir_def *hdef = instr->src[0].ssa;
   if (!hdef || hdef->index >= LGPU_MAX_DEFS ||
       x->handle_slot_img[hdef->index] < 0) {
      xlate_fail(x, "image op without a traced image handle slot");
      return false;
   }
   *out_slot = x->handle_slot_img[hdef->index];
   return true;
}

/* Gates for the bindless image size family: like image_op_common,
 * but a size query carries no sample index, so MS images are in
 * scope (their resident entry is the single level-0 entry); subpass
 * images stay gated with the framebuffer-fetch family. */
static bool
image_size_common(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
                  int *out_slot)
{
   if (!lgpu_stage_admitted(x->stage)) {
      xlate_fail(x, "image op in unadmitted stage");
      return false;
   }
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(instr);
   if (dim == GLSL_SAMPLER_DIM_SUBPASS ||
       dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
      xlate_fail(x, "image size query on subpass image outside subset");
      return false;
   }
   nir_def *hdef = instr->src[0].ssa;
   if (!hdef || hdef->index >= LGPU_MAX_DEFS ||
       x->handle_slot_img[hdef->index] < 0) {
      xlate_fail(x, "image op without a traced image handle slot");
      return false;
   }
   *out_slot = x->handle_slot_img[hdef->index];
   return true;
}

/* bindless_image_size / bindless_image_levels /
 * bindless_image_samples -> dquery.size / .levels / .samples
 * against the image slot's resident entry (the packed
 * result convention is xlate_tex_size's). */
static void
xlate_bindless_image_size(struct lgpu_xlate *x,
                          nir_intrinsic_instr *instr)
{
   const bool levels_only =
      instr->intrinsic == nir_intrinsic_bindless_image_levels;
   const bool samples_only =
      instr->intrinsic == nir_intrinsic_bindless_image_samples;
   int slot;
   if (!image_size_common(x, instr, &slot))
      return;
   if (instr->def.bit_size != 32 || instr->def.num_components > 4) {
      xlate_fail(x, "image size dest outside subset");
      return;
   }
   LLVMValueRef lod = LLVMConstInt(int_type(x, 32), 0, false);
   if (!levels_only && !samples_only) {
      if (x->tex_slots[slot].is_dynamic) {
         uint64_t lod_val;
         if (!const_eval_u64(instr->src[1].ssa, 0, &lod_val) ||
             lod_val != 0) {
            xlate_fail(x, "image size lod>0 on a dynamically-"
                          "indexed handle outside subset");
            return;
         }
      }
      LLVMValueRef v = def_comp_as(x, instr->src[1].ssa, 0, false);
      if (!v) {
         xlate_fail(x, "image size lod source missing");
         return;
      }
      lod = v;
   }
   LLVMValueRef img_handle =
      tex_handle_value(x, slot, instr->src[0].ssa);
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   if (levels_only || samples_only) {
      LLVMValueRef packed =
         emit_dquery(x, samples_only ? LGPU_DQUERY_F3_SAMPLES
                                     : LGPU_DQUERY_F3_LEVELS,
                     0, lod, img_handle);
      comps[0] = LLVMBuildExtractValue(x->bld, packed, 0, "");
   } else {
      const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(instr);
      for (unsigned c = 0; c < instr->def.num_components; c++) {
         /* 1D array: (width, layers), layers in the depth field --
          * see xlate_tex_size. */
         LLVMValueRef v = tex_size32_comp(
            x, lod, img_handle,
            c == 1 && nir_intrinsic_image_array(instr) &&
                   dim == GLSL_SAMPLER_DIM_1D
               ? 2
               : c);
         if (c == 2 && nir_intrinsic_image_array(instr) &&
             dim == GLSL_SAMPLER_DIM_CUBE)
            v = LLVMBuildUDiv(x->bld, v,
                              LLVMConstInt(int_type(x, 32), 6, false),
                              "");
         comps[c] = v;
      }
   }
   def_set(x, &instr->def, comps, instr->def.num_components, false);
   x->uses_textures = true;
}

/* bindless_image_load on a subpass image -> fbfetch (gates item
 * 5, ruled 2026-12-14): the dedicated fetch path, NOT the image
 * path -- no tex op, no staged coordinates, no descriptor handle
 * beyond the slot's published fetch-entry handle as the
 * attachment selector. The executor reads the fragment's own
 * texel of the attachment from the draw's render-target state;
 * the NIR's staged fragcoord triple is dead by construction and
 * is not consumed. The multisample form's only extra selector is
 * the sample index (src[2], as for MS image loads). FS only: a
 * subpass exists only inside a render pass's fragment stage. */
static void
xlate_subpass_load(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   if (x->stage != MESA_SHADER_FRAGMENT) {
      xlate_fail(x, "subpass load outside FS subset");
      return;
   }
   nir_def *hdef = instr->src[0].ssa;
   if (!hdef || hdef->index >= LGPU_MAX_DEFS ||
       x->handle_slot_img[hdef->index] < 0) {
      xlate_fail(x, "image op without a traced image handle slot");
      return;
   }
   const int slot = x->handle_slot_img[hdef->index];
   if (instr->def.bit_size != 32 ||
       instr->def.num_components > 4) {
      xlate_fail(x, "image load dest outside subset");
      return;
   }
   x->tex_slots[slot].is_subpass = true;
   LLVMValueRef zero = LLVMConstInt(int_type(x, 32), 0, false);
   LLVMValueRef sample_bits = zero;
   if (nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_SUBPASS_MS) {
      LLVMValueRef v = def_comp_as(x, instr->src[2].ssa, 0, false);
      if (!v) {
         xlate_fail(x, "image load sample source missing");
         return;
      }
      sample_bits = v;
   }
   LLVMValueRef sel = tex_handle_value(x, slot, hdef);
   LLVMValueRef packed = emit_fbfetch(x, sel, sample_bits);
   const bool is_float =
      nir_alu_type_get_base_type(
         nir_intrinsic_instr_dest_type(instr)) == nir_type_float;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < instr->def.num_components; c++) {
      LLVMValueRef v = LLVMBuildExtractValue(x->bld, packed, c, "");
      comps[c] = is_float ? LLVMBuildBitCast(x->bld, v, f32_type(x), "")
                          : v;
   }
   def_set(x, &instr->def, comps, instr->def.num_components, is_float);
   x->uses_textures = true;
}

/* Dedupe a framebuffer-output (render-target index) identity into
 * the program's slot table; returns the slot index or -1 when the
 * table is full.  Matches only fb-output slots: the identity space
 * is partitioned by the is_fb_output flag, as for the index form
 * (tex_slot_for_index / tex_slot_for). */
static int
tex_slot_for_fb_output(struct lgpu_xlate *x, unsigned rt)
{
   for (unsigned s = 0; s < x->nr_tex_slots; s++)
      if (x->tex_slots[s].is_fb_output &&
          x->tex_slots[s].fb_rt == (uint8_t)rt)
         return (int)s;
   if (x->nr_tex_slots >= LP_LGPU_MAX_TEX_SLOTS)
      return -1;
   const unsigned s = x->nr_tex_slots++;
   x->tex_slots[s].is_fb_output = true;
   x->tex_slots[s].fb_rt = (uint8_t)rt;
   return (int)s;
}

/* load_output on an fb_fetch_output output -> fbfetch (the
 * load_output family, ruling A, 2026-12-17): the documented
 * extension of the item-5 subpass fetch path.  lvp lowers
 * advanced blending into the fragment shader (nir_lower_blend,
 * reached from lvp_pipeline.c for static pipelines and from
 * lvp_execute.c's draw-time clone for dynamic blend state): the
 * shader reads the framebuffer DESTINATION color at its own
 * position and computes the blend itself, with the blend unit in
 * passthrough.  The NIR form is a load_output whose io_semantics
 * carry fb_fetch_output, at location FRAG_RESULT_DATA0 + rt,
 * with a constant zero offset -- no descriptor, no handle, no
 * subpass image.  The lowering is the subpass form's with the
 * selector naming an output instead of an attachment: an
 * fb-output slot keyed by the output index, whose fetch entry
 * the table builder publishes from the launch's live tile state,
 * so the read returns the tile's CURRENT contents at the
 * fragment's position (in-order fragment execution, as ruled
 * for item 5) -- never a draw-start snapshot.
 *
 * The staged sample index is the invocation's own SAMPLEID: the
 * lowering marks the shader sample-shading (uses_sample_shading)
 * when the destination is read, so under multisample it executes
 * in the per-sample tier where SAMPLEID is the executing sample
 * -- the native fetch's sample_id (lp_state_fs.c fs_fb_fetch
 * indexes the sample planes by the invocation's sample id).  In
 * the single execution tier SAMPLEID is 0, again as natively.
 *
 * A load_output NOT on fb_fetch_output is a different semantics
 * -- the invocation reading back its own stored output value,
 * which the native JIT serves from its output registers, not
 * from the framebuffer -- and declines under its own reason
 * below; it is never given fetch semantics.  FS only, like the
 * subpass form: outputs exist only in the fragment stage. */
static void
xlate_load_output(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   if (x->stage == MESA_SHADER_MESH ||
       x->stage == MESA_SHADER_TASK) {
      /* Mesh outputs read back through the per-vertex/
       * per-primitive load forms; task has no outputs. A plain
       * load_output has no carriage at either stage. */
      xlate_fail(x, "load_output in mesh/task subset");
      return;
   }
   if (x->stage == MESA_SHADER_TESS_CTRL) {
      /* Patch output readback: row 0 of the shared a2 array
       * (another invocation's patch store is visible here in
       * program order, exactly as in the native array). */
      xlate_record_load_output(x, instr, NULL);
      return;
   }
   if (x->stage == MESA_SHADER_GEOMETRY) {
      /* GS own-output readback: the per-lane a2 current-vertex
       * record store_output writes and emit_vertex copies. */
      xlate_record_load_output(x, instr, NULL);
      return;
   }
   if (x->stage == MESA_SHADER_TESS_EVAL ||
       x->stage == MESA_SHADER_VERTEX) {
      /* TES/VS own-output readback: the a2 record the shim
       * zero-initializes and store_output writes; load_output
       * reads it back in program order (the native JIT serves
       * the same value from its output registers). VS joined
       * this carriage with the GS/TES-feeding widening
       * (2026-12-26); it previously declined by name. */
      const unsigned base = nir_intrinsic_base(instr);
      const unsigned comp0 = nir_intrinsic_component(instr);
      nir_src *offset = nir_get_io_offset_src(instr);
      uint64_t io_off_val;
      if (base >= LGPU_MAX_SLOTS ||
          (instr->def.bit_size != 32 && instr->def.bit_size != 64) ||
          !const_eval_u64(offset->ssa, 0, &io_off_val) ||
          io_off_val % 4 != 0 ||
          base + io_off_val / 4 >= LGPU_MAX_SLOTS) {
         xlate_fail(x, "record load_output slot/bit_size out of subset");
         return;
      }
      const unsigned slot = base + (unsigned)(io_off_val / 4);
      LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
      if (instr->def.bit_size == 64) {
         LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
         for (unsigned i = 0; i < instr->def.num_components; i++) {
            const unsigned chan = comp0 + 2 * i;
            LLVMValueRef lo = LLVMBuildLoad2(
               x->bld, int_type(x, 32),
               record_ptr(x, x->arg[2], x->arg[3],
                          slot + chan / 4, chan % 4), "");
            LLVMSetAlignment(lo, 4);
            LLVMValueRef hi = LLVMBuildLoad2(
               x->bld, int_type(x, 32),
               record_ptr(x, x->arg[2], x->arg[3],
                          slot + (chan + 1) / 4, (chan + 1) % 4), "");
            LLVMSetAlignment(hi, 4);
            LLVMValueRef bits = LLVMBuildOr(
               x->bld, LLVMBuildZExt(x->bld, lo, i64, ""),
               LLVMBuildShl(x->bld, LLVMBuildZExt(x->bld, hi, i64, ""),
                            LLVMConstInt(i64, 32, false), ""),
               "");
            comps[i] = x->out_is_double[slot]
               ? LLVMBuildBitCast(x->bld, bits, f64_type(x), "")
               : bits;
         }
         def_set(x, &instr->def, comps, instr->def.num_components,
                 x->out_is_double[slot]);
      } else {
         const bool is_float = x->out_is_float[slot];
         for (unsigned i = 0; i < instr->def.num_components; i++) {
            LLVMValueRef bits = LLVMBuildLoad2(
               x->bld, int_type(x, 32),
               record_ptr(x, x->arg[2], x->arg[3], slot,
                          comp0 + i), "");
            LLVMSetAlignment(bits, 4);
            comps[i] = is_float
               ? LLVMBuildBitCast(x->bld, bits, f32_type(x), "")
               : bits;
         }
         def_set(x, &instr->def, comps, instr->def.num_components,
                 is_float);
      }
      return;
   }
   if (x->stage != MESA_SHADER_FRAGMENT) {
      xlate_fail(x, "load_output outside FS/VS/TES/TCS/GS subset");
      return;
   }
   const nir_io_semantics sem = nir_intrinsic_io_semantics(instr);
   if (!sem.fb_fetch_output) {
      xlate_fail(x, "load_output outside the fb_fetch_output form");
      return;
   }
   const int rt = (int)sem.location - FRAG_RESULT_DATA0;
   if (rt < 0 || rt >= PIPE_MAX_COLOR_BUFS) {
      xlate_fail(x, "load_output output index outside subset");
      return;
   }
   if (!nir_src_is_const(instr->src[0]) ||
       nir_src_as_uint(instr->src[0]) != 0) {
      xlate_fail(x, "load_output with a non-zero offset");
      return;
   }
   const unsigned comp0 = nir_intrinsic_component(instr);
   if (instr->def.bit_size != 32 ||
       comp0 + instr->def.num_components > 4) {
      xlate_fail(x, "load_output dest outside subset");
      return;
   }
   const int slot = tex_slot_for_fb_output(x, (unsigned)rt);
   if (slot < 0) {
      xlate_fail(x, "tex slot table full");
      return;
   }
   LLVMValueRef sample_bits = emit_csrr(x, LGPU_CSR_SAMPLEID);
   LLVMValueRef sel = param_handle(x, handle_word_w(x, slot));
   LLVMValueRef packed = emit_fbfetch(x, sel, sample_bits);
   const bool is_float =
      nir_alu_type_get_base_type(
         nir_intrinsic_instr_dest_type(instr)) == nir_type_float;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < instr->def.num_components; c++) {
      LLVMValueRef v = LLVMBuildExtractValue(x->bld, packed, comp0 + c,
                                             "");
      comps[c] = is_float ? LLVMBuildBitCast(x->bld, v, f32_type(x), "")
                          : v;
   }
   def_set(x, &instr->def, comps, instr->def.num_components, is_float);
   x->uses_textures = true;
}

/* bindless_image_load -> tex.load, riding the callback's fetch
 * path: integer coords in NIR's packed order (spatial, then
 * layer), the lod in the post-coordinate level slot (slot table
 * section 4), the level-0 handle in t1. The sparse variant
 * (bindless_image_sparse_load) emits stex.load instead: its def
 * carries the residency code as a fifth component, which comes
 * back at destination bank slot 4. Subpass loads never reach this
 * function: they route to xlate_subpass_load above. */
static void
xlate_bindless_image_load(struct lgpu_xlate *x,
                            nir_intrinsic_instr *instr, bool sparse)
{
   const enum glsl_sampler_dim dim0 = nir_intrinsic_image_dim(instr);
   if (!sparse &&
       (dim0 == GLSL_SAMPLER_DIM_SUBPASS ||
        dim0 == GLSL_SAMPLER_DIM_SUBPASS_MS)) {
      xlate_subpass_load(x, instr);
      return;
   }
   int slot;
   if (!image_op_common(x, instr, &slot))
      return;
   const unsigned ntexel = instr->def.num_components - (sparse ? 1 : 0);
   if (!((instr->def.bit_size == 32 && ntexel <= 4) ||
         (instr->def.bit_size == 64 && ntexel <= 4))) {
      xlate_fail(x, "image load dest outside subset");
      return;
   }
   nir_def *coord_def = instr->src[1].ssa;
   const unsigned ncoord = nir_image_intrinsic_coord_components(instr);
   LLVMValueRef slots[16];
   LLVMValueRef zero = LLVMConstInt(int_type(x, 32), 0, false);
   for (unsigned c = 0; c < 16; c++)
      slots[c] = zero;
   for (unsigned c = 0; c < ncoord; c++) {
      LLVMValueRef v = def_comp_as(x, coord_def, c, false);
      if (!v) {
         xlate_fail(x, "image load coord source missing");
         return;
      }
      slots[c] = v;
   }
   if (nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_MS) {
      /* MS load: the post-coordinate slot carries the sample index
       * (slot table section 4: one slot serves the level and the
       * sample index; the descriptor decides which). The lod
       * source is the level-0 convention for MS images and is not
       * staged. */
      LLVMValueRef sample_bits =
         def_comp_as(x, instr->src[2].ssa, 0, false);
      if (!sample_bits) {
         xlate_fail(x, "image load sample source missing");
         return;
      }
      slots[ncoord] = sample_bits;
   } else {
      LLVMValueRef lod_bits = def_comp_as(x, instr->src[3].ssa, 0, false);
      if (!lod_bits) {
         xlate_fail(x, "image load lod source missing");
         return;
      }
      slots[ncoord] = lod_bits;
   }
   /* The callback probes three offset slots past the level
    * slot; stage zeros through them (image loads carry no
    * offset operand). */
   const unsigned nslots = ncoord + 1 + 3;
   LLVMValueRef img_handle =
      tex_handle_value(x, slot, instr->src[0].ssa);
   LLVMValueRef samp_handle = zero;
   LLVMValueRef out_bits[4];
   LLVMValueRef residency_bits = NULL;
   if (sparse)
      emit_tex_sparse(x, LGPU_STEX_F3_LOAD, 0, slots, nslots,
                      img_handle, samp_handle, out_bits,
                      &residency_bits);
   else
      emit_tex(x, LGPU_TEX_F3_LOAD, 0, slots, nslots,
               img_handle, samp_handle, out_bits);
   const bool is_float =
      nir_alu_type_get_base_type(
         nir_intrinsic_instr_dest_type(instr)) == nir_type_float;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   if (instr->def.bit_size == 64) {
      /* B-IMG64: a 64-bit texel (the R64 formats) comes back in
       * the destination bank as two 32-bit slots, low word first
       * -- the fetch is the native gallivm fetch, which stages a
       * 64-bit channel across the pair exactly as the native NIR
       * builder reassembles it.  Pack the pair into the single
       * 64-bit component the def model carries.
       *
       * NIR models every image load's result as a vec4, so an
       * R64 load whose result is consumed whole (stored back
       * verbatim, or the sparse form) arrives with ntexel == 4
       * even though the format has one channel.  The native
       * builder fetches through the view format's description
       * (lp_build_fetch_rgba_soa on the R64 descriptor): channel
       * 0 is the texel and the remaining channels are the
       * descriptor's swizzle fill -- 0, 0, 1 -- not fetched
       * data (visit_load_image's R64G64B64A64 type override
       * does not change the access descriptor, which stays
       * the view's).  The fill is a descriptor property, not a
       * translator constant: the service returns it in bank
       * slots 2 (green fill) and 3 (alpha fill) -- 0 and 1 for
       * a real R64 entry, but 0 and 0 for a null descriptor,
       * whose robustness load is zero in every component.
       * Blue fill is 0 in both.  Take the fill from the
       * service slots so a null entry reads as null. */
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      LLVMValueRef v = LLVMBuildOr(
         x->bld, LLVMBuildZExt(x->bld, out_bits[0], i64, ""),
         LLVMBuildShl(x->bld,
                      LLVMBuildZExt(x->bld, out_bits[1], i64, ""),
                      LLVMConstInt(i64, 32, false), ""), "");
      comps[0] = is_float ? LLVMBuildBitCast(x->bld, v,
                                             f64_type(x), "")
                          : v;
      for (unsigned c = 1; c < ntexel; c++) {
         LLVMValueRef fill = c == 2
            ? LLVMConstInt(i64, 0, false)
            : LLVMBuildZExt(x->bld, out_bits[c == 1 ? 2 : 3],
                            i64, "");
         comps[c] = is_float ? LLVMBuildBitCast(x->bld, fill,
                                                f64_type(x), "")
                             : fill;
      }
   } else {
      for (unsigned c = 0; c < ntexel; c++)
         comps[c] = is_float ? LLVMBuildBitCast(x->bld, out_bits[c],
                                                f32_type(x), "")
                             : out_bits[c];
   }
   if (sparse)
      comps[ntexel] = residency_bits;
   def_set(x, &instr->def, comps, instr->def.num_components, is_float);
   x->uses_textures = true;
}

/* bindless_image_store -> tex.store. Coords are staged on the
 * descriptor axes (x, y, z): z is the depth slice, the array layer
 * or the cube face (cube arrays: layer * 6 + face). The lod must
 * be a compile-time constant: the tex.store form carries no lod,
 * so the translator offsets the slot handle by whole descriptor
 * entries and the callback's entry IS the target level. */
static void
xlate_bindless_image_store(struct lgpu_xlate *x,
                             nir_intrinsic_instr *instr)
{
   int slot;
   if (!image_op_common(x, instr, &slot))
      return;
   uint64_t lod_val;
   if (!const_eval_u64(instr->src[4].ssa, 0, &lod_val)) {
      xlate_fail(x, "image store with non-constant lod outside subset");
      return;
   }
   nir_def *coord_def = instr->src[1].ssa;
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(instr);
   const bool array = nir_intrinsic_image_array(instr);
   if (dim == GLSL_SAMPLER_DIM_MS && lod_val) {
      /* An MS image has a single level and a single published
       * entry; the handle-offset-by-lod convention would name
       * another image's entry. Valid MS stores carry lod 0. */
      xlate_fail(x, "image store on MS image with nonzero lod outside subset");
      return;
   }
   if (x->tex_slots[slot].is_dynamic && lod_val) {
      /* Same bound for a dynamic run: one entry per element, so
       * a lod handle offset would name the next element. */
      xlate_fail(x, "image store lod>0 on a dynamically-indexed "
                    "handle outside subset");
      return;
   }
   LLVMValueRef zero = LLVMConstInt(int_type(x, 32), 0, false);
   LLVMValueRef cx = def_comp_as(x, coord_def, 0, false);
   LLVMValueRef cy = zero, cz = zero;
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      if (array)
         cz = def_comp_as(x, coord_def, 1, false);
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
      cy = def_comp_as(x, coord_def, 1, false);
      if (array)
         cz = def_comp_as(x, coord_def, 2, false);
      break;
   case GLSL_SAMPLER_DIM_3D:
      cy = def_comp_as(x, coord_def, 1, false);
      cz = def_comp_as(x, coord_def, 2, false);
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      cy = def_comp_as(x, coord_def, 1, false);
      if (array) {
         LLVMValueRef face = def_comp_as(x, coord_def, 2, false);
         LLVMValueRef layer = def_comp_as(x, coord_def, 3, false);
         if (face && layer) {
            LLVMValueRef six =
               LLVMConstInt(int_type(x, 32), 6, false);
            cz = LLVMBuildAdd(x->bld,
                              LLVMBuildMul(x->bld, layer, six, ""),
                              face, "");
         } else {
            cz = NULL;
         }
      } else {
         cz = def_comp_as(x, coord_def, 2, false);
      }
      break;
   case GLSL_SAMPLER_DIM_BUF:
      break;
   default:
      xlate_fail(x, "image store dim outside subset");
      return;
   }
   if (!cx || !cy || !cz) {
      xlate_fail(x, "image store coord source missing");
      return;
   }
   nir_def *val_def = instr->src[3].ssa;
   if (val_def->bit_size != 32 && val_def->bit_size != 64) {
      xlate_fail(x, "image store value outside subset");
      return;
   }
   const bool is64 = val_def->bit_size == 64;
   if (is64) {
      /* A 64-bit value is in shape only as the single channel of
       * a 64-bit format: the texel width is the descriptor
       * format's first channel (ruling (a), 2026-12-07, applied
       * to the store -- the same consultation the iatom gate
       * makes). Only component 0 names a texel channel; the
       * remaining data slots are staged zero. */
      /* No format qualifier (PIPE_FORMAT_NONE, the
       * shaderStorageImageWriteWithoutFormat form): the shader
       * names no format, so there is nothing to check against
       * here -- the tex service takes the texel width from the
       * bound descriptor format at execution (ruling (a)), and
       * a 64-bit sampled type is only compatible with the R64
       * view formats.  A named format must still be the
       * 64-bit single channel. */
      const enum pipe_format fmt = nir_intrinsic_format(instr);
      const struct util_format_description *fdesc =
         util_format_description(fmt);
      if (fmt != PIPE_FORMAT_NONE &&
          (!fdesc || fdesc->channel[0].size != 64 ||
           fdesc->channel[0].shift % 8 != 0)) {
         xlate_fail(x, "image store format outside subset");
         return;
      }
   }
   LLVMValueRef data_bits[4];
   const unsigned nval = is64 ? 1 : val_def->num_components;
   for (unsigned c = 0; c < 4; c++) {
      if (c < nval) {
         LLVMValueRef v = def_comp_as(x, val_def, c, false);
         if (!v) {
            xlate_fail(x, "image store value source missing");
            return;
         }
         data_bits[c] = v;
      } else {
         data_bits[c] = zero;
      }
   }
   LLVMValueRef sample_bits = zero;
   if (dim == GLSL_SAMPLER_DIM_MS) {
      sample_bits = def_comp_as(x, instr->src[2].ssa, 0, false);
      if (!sample_bits) {
         xlate_fail(x, "image store sample source missing");
         return;
      }
   }
   /* Slot 3 carries the sample index for MS stores (zero for
    * every other dim, as staged before the stride landing); the
    * service adds sample * img_entry_sample_stride. */
   LLVMValueRef coord_bits[4] = { cx, cy, cz, sample_bits };
   LLVMValueRef img_handle =
      tex_handle_value(x, slot, instr->src[0].ssa);
   if (lod_val) {
      img_handle = LLVMBuildAdd(
         x->bld, img_handle,
         LLVMConstInt(int_type(x, 32),
                      lod_val * LGPU_IMG_DESC_SIZE, false), "");
   }
   emit_tex_store(x, coord_bits, data_bits, img_handle, is64);
   x->uses_textures = true;
}


/* bindless_image_atomic / bindless_image_atomic_swap -> the iatom
 * group (pinned 2026-12-07, ruling (a')). Coords are staged on the
 * descriptor axes exactly as for tex.store (the handle names the
 * level; there is no lod operand); the value operand rides in
 * f[base+4], the compare operand (swap forms) in f[base+5], and
 * the old texel value comes back as the def. The RMW width is
 * the format's first channel -- 32 or 64 (ruling (a), 2026-12-07:
 * width implied by the descriptor's format; the encoding carries
 * no width) -- and the operand width must match it. Float forms
 * exist only at 32 bits in the source language; a 64-bit float
 * atomic declines by name. */
static void
xlate_bindless_image_atomic(struct lgpu_xlate *x,
                            nir_intrinsic_instr *instr, bool is_swap)
{
   int slot;
   if (!image_op_common(x, instr, &slot))
      return;
   unsigned funct3, aux;
   if (is_swap) {
      funct3 = LGPU_IATOM_F3_XCHG;
      aux = nir_alu_type_get_base_type(
               nir_intrinsic_instr_dest_type(instr)) == nir_type_float
               ? LGPU_IATOM_AUX_XCHG_FCMPXCHG
               : LGPU_IATOM_AUX_XCHG_CMPXCHG;
   } else {
      switch (nir_intrinsic_atomic_op(instr)) {
      case nir_atomic_op_iadd:
         funct3 = LGPU_IATOM_F3_ADD; aux = LGPU_IATOM_AUX_ADD_IADD; break;
      case nir_atomic_op_fadd:
         funct3 = LGPU_IATOM_F3_ADD; aux = LGPU_IATOM_AUX_ADD_FADD; break;
      case nir_atomic_op_inc_wrap:
         funct3 = LGPU_IATOM_F3_ADD; aux = LGPU_IATOM_AUX_ADD_INC_WRAP; break;
      case nir_atomic_op_dec_wrap:
         funct3 = LGPU_IATOM_F3_ADD; aux = LGPU_IATOM_AUX_ADD_DEC_WRAP; break;
      case nir_atomic_op_isub:
         funct3 = LGPU_IATOM_F3_SUB; aux = LGPU_IATOM_AUX_SUB_ISUB; break;
      case nir_atomic_op_imin:
         funct3 = LGPU_IATOM_F3_MIN; aux = LGPU_IATOM_AUX_MIN_IMIN; break;
      case nir_atomic_op_umin:
         funct3 = LGPU_IATOM_F3_MIN; aux = LGPU_IATOM_AUX_MIN_UMIN; break;
      case nir_atomic_op_fmin:
         funct3 = LGPU_IATOM_F3_MIN; aux = LGPU_IATOM_AUX_MIN_FMIN; break;
      case nir_atomic_op_imax:
         funct3 = LGPU_IATOM_F3_MAX; aux = LGPU_IATOM_AUX_MAX_IMAX; break;
      case nir_atomic_op_umax:
         funct3 = LGPU_IATOM_F3_MAX; aux = LGPU_IATOM_AUX_MAX_UMAX; break;
      case nir_atomic_op_fmax:
         funct3 = LGPU_IATOM_F3_MAX; aux = LGPU_IATOM_AUX_MAX_FMAX; break;
      case nir_atomic_op_iand:
         funct3 = LGPU_IATOM_F3_AND; aux = LGPU_IATOM_AUX_BITOP; break;
      case nir_atomic_op_ior:
         funct3 = LGPU_IATOM_F3_OR; aux = LGPU_IATOM_AUX_BITOP; break;
      case nir_atomic_op_ixor:
         funct3 = LGPU_IATOM_F3_XOR; aux = LGPU_IATOM_AUX_BITOP; break;
      case nir_atomic_op_xchg:
         funct3 = LGPU_IATOM_F3_XCHG; aux = LGPU_IATOM_AUX_XCHG_XCHG; break;
      case nir_atomic_op_cmpxchg:
         funct3 = LGPU_IATOM_F3_XCHG; aux = LGPU_IATOM_AUX_XCHG_CMPXCHG; break;
      case nir_atomic_op_fcmpxchg:
         funct3 = LGPU_IATOM_F3_XCHG; aux = LGPU_IATOM_AUX_XCHG_FCMPXCHG; break;
      default:
         xlate_fail(x, "image atomic op outside subset");
         return;
      }
   }
   const unsigned value_width = instr->def.bit_size;
   if ((value_width != 32 && value_width != 64) ||
       nir_src_bit_size(instr->src[3]) != value_width ||
       (is_swap && nir_src_bit_size(instr->src[4]) != value_width)) {
      xlate_fail(x, "image atomic operand width outside subset");
      return;
   }
   if (value_width == 64 &&
       nir_alu_type_get_base_type(
          nir_intrinsic_instr_dest_type(instr)) == nir_type_float) {
      xlate_fail(x, "image atomic 64-bit float outside subset");
      return;
   }
   /* PIPE_FORMAT_NONE (no format qualifier) as in the store:
    * the service takes the RMW width from the bound
    * descriptor format; a named format must match the
    * operand width. */
   const enum pipe_format fmt = nir_intrinsic_format(instr);
   const struct util_format_description *fdesc =
      util_format_description(fmt);
   if (fmt != PIPE_FORMAT_NONE &&
       (!fdesc || fdesc->channel[0].size != value_width ||
        fdesc->channel[0].shift % 8 != 0)) {
      xlate_fail(x, "image atomic format outside subset");
      return;
   }
   const bool is64 = value_width == 64;
   nir_def *coord_def = instr->src[1].ssa;
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(instr);
   const bool array = nir_intrinsic_image_array(instr);
   LLVMValueRef zero = LLVMConstInt(int_type(x, 32), 0, false);
   LLVMValueRef cx = def_comp_as(x, coord_def, 0, false);
   LLVMValueRef cy = zero, cz = zero;
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      if (array)
         cz = def_comp_as(x, coord_def, 1, false);
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
      cy = def_comp_as(x, coord_def, 1, false);
      if (array)
         cz = def_comp_as(x, coord_def, 2, false);
      break;
   case GLSL_SAMPLER_DIM_3D:
      cy = def_comp_as(x, coord_def, 1, false);
      cz = def_comp_as(x, coord_def, 2, false);
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      cy = def_comp_as(x, coord_def, 1, false);
      if (array) {
         LLVMValueRef face = def_comp_as(x, coord_def, 2, false);
         LLVMValueRef layer = def_comp_as(x, coord_def, 3, false);
         if (face && layer) {
            LLVMValueRef six =
               LLVMConstInt(int_type(x, 32), 6, false);
            cz = LLVMBuildAdd(x->bld,
                              LLVMBuildMul(x->bld, layer, six, ""),
                              face, "");
         } else {
            cz = NULL;
         }
      } else {
         cz = def_comp_as(x, coord_def, 2, false);
      }
      break;
   case GLSL_SAMPLER_DIM_BUF:
      break;
   default:
      xlate_fail(x, "image atomic dim outside subset");
      return;
   }
   if (!cx || !cy || !cz) {
      xlate_fail(x, "image atomic coord source missing");
      return;
   }
   LLVMValueRef sample_bits = zero;
   if (dim == GLSL_SAMPLER_DIM_MS) {
      sample_bits = def_comp_as(x, instr->src[2].ssa, 0, false);
      if (!sample_bits) {
         xlate_fail(x, "image atomic sample source missing");
         return;
      }
   }
   /* Slot 3 carries the sample index for MS atomics, as for
    * tex.store; the service adds sample *
    * img_entry_sample_stride. */
   LLVMValueRef coord_bits[4] = { cx, cy, cz, sample_bits };
   /* The swap intrinsic's operand order is the SPIR-V
    * OpAtomicCompareExchange order: src[3] is the COMPARATOR and
    * src[4] is the value (gallivm passes src[3] as the cmpxchg
    * comparand and src[4] as the new value). The plain atomic's
    * src[3] is its value. */
   LLVMValueRef value_bits = def_comp_as(x, instr->src[3].ssa, 0, false);
   LLVMValueRef compare_bits = zero;
   if (is_swap) {
      compare_bits = value_bits;
      value_bits = def_comp_as(x, instr->src[4].ssa, 0, false);
   }
   if (!value_bits || !compare_bits) {
      xlate_fail(x, "image atomic operand source missing");
      return;
   }
   LLVMValueRef img_handle =
      tex_handle_value(x, slot, instr->src[0].ssa);
   LLVMValueRef out_bits[1];
   emit_tex_atomic(x, funct3, aux, coord_bits, value_bits, compare_bits,
                   img_handle, is64, out_bits);
   const bool is_float =
      nir_alu_type_get_base_type(
         nir_intrinsic_instr_dest_type(instr)) == nir_type_float;
   LLVMValueRef v = is_float ? LLVMBuildBitCast(x->bld, out_bits[0],
                                                f32_type(x), "")
                             : out_bits[0];
   def_set(x, &instr->def, &v, 1, is_float);
   x->uses_textures = true;
}

/* ------------------------------------------------------------------ */
/* Buffer / shared / global atomics. The 32-bit forms ride LLVM     */
/* atomicrmw / cmpxchg, which the RV32+Zacas backend lowers to AMO  */
/* instructions the interpreter's atomic provider executes. The     */
/* 64-bit forms cannot use the LLVM ops (LLVM 20 does not expand    */
/* i64 atomicrmw/cmpxchg on RV32 -- they libcall), so they are      */
/* built on a hand-emitted amocas.d: the plain compare-exchange     */
/* directly, and every other RMW as an IR CAS retry loop around     */
/* it (design: 64-bit RMWs without a standard encoding are          */
/* translator-lowered CAS retry loops). inc_wrap / dec_wrap have    */
/* no LLVM atomic op and stay declined, as in the M5 global subset. */
/* ------------------------------------------------------------------ */

/* Float-ness of a buffer / shared / global atomic RMW.
 * nir_intrinsic_instr_dest_type() is untyped (nir_type_invalid)
 * for the atomic intrinsics, so it cannot drive the choice; the
 * atomic op itself is the reliable signal -- the f* ops are the
 * float ones, and their operand and result are float-typed. (The
 * dest-type test made is_float always false, so the 32-bit float
 * RMWs were built as atomicrmw on i32 bit patterns, which the
 * RISC-V backend cannot select: "Cannot select: i32 = fadd".) */
static bool
atomic_op_is_float(unsigned nir_op)
{
   switch (nir_op) {
   case nir_atomic_op_fadd:
   case nir_atomic_op_fmin:
   case nir_atomic_op_fmax:
   case nir_atomic_op_fcmpxchg:
      return true;
   default:
      return false;
   }
}

/* One amocas.d: the i32 GPU address in t1 (x6), the comparand pair
 * in t3/t4 (x28/x29) -- the rd operand, which receives the old
 * value -- and the new-value pair in t5/t6 (x30/x31), the rs2
 * operand. Returns the old value as an i64. */
static LLVMValueRef
emit_amocas_d(struct lgpu_xlate *x, LLVMValueRef addr, LLVMValueRef cmp,
              LLVMValueRef val)
{
   const uint32_t word = (0x17 << 25) /* AMOCAS funct5 00101, aq+rl */ |
                         (30 << 20) /* rs2 = t5 (x30) */ |
                         (6 << 15) /* rs1 = t1 (x6) */ |
                         (3 << 12) /* funct3 = .D */ |
                         (28 << 7) /* rd = t3 (x28) */ | 0x2F;
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef clo = LLVMBuildTrunc(x->bld, cmp, i32, "");
   LLVMValueRef chi = LLVMBuildTrunc(
      x->bld, LLVMBuildLShr(x->bld, cmp, LLVMConstInt(i64, 32, false), ""),
      i32, "");
   LLVMValueRef vlo = LLVMBuildTrunc(x->bld, val, i32, "");
   LLVMValueRef vhi = LLVMBuildTrunc(
      x->bld, LLVMBuildLShr(x->bld, val, LLVMConstInt(i64, 32, false), ""),
      i32, "");
   char asm_text[256];
   snprintf(asm_text, sizeof(asm_text),
            "mv t3, $2\n\tmv t4, $3\n\tmv t5, $4\n\tmv t6, $5\n\t"
            "mv t1, $6\n\t.word 0x%08x\n\tmv $0, t3\n\tmv $1, t4",
            word);
   LLVMTypeRef out_elem[2] = { i32, i32 };
   LLVMTypeRef ret_ty = LLVMStructTypeInContext(x->ctx, out_elem, 2, false);
   LLVMTypeRef param_ty[5] = { i32, i32, i32, i32, i32 };
   LLVMTypeRef asm_ty = LLVMFunctionType(ret_ty, param_ty, 5, false);
   const char *constraints =
      "=r,=r,r,r,r,r,r,~{x28},~{x29},~{x30},~{x31},~{x6},~{memory}";
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[5] = { clo, chi, vlo, vhi, addr };
   LLVMValueRef call = LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 5, "");
   LLVMValueRef lo = LLVMBuildExtractValue(x->bld, call, 0, "");
   LLVMValueRef hi = LLVMBuildExtractValue(x->bld, call, 1, "");
   return LLVMBuildOr(
      x->bld, LLVMBuildZExt(x->bld, lo, i64, ""),
      LLVMBuildShl(x->bld, LLVMBuildZExt(x->bld, hi, i64, ""),
                   LLVMConstInt(i64, 32, false), ""), "");
}

/* The new value of a 64-bit RMW from the current value: integer
 * ops on the bit pattern; the float ops work on the double the
 * pattern names. NULL for ops outside the subset. */
static LLVMValueRef
atomic64_new_value(struct lgpu_xlate *x, unsigned nir_op, LLVMValueRef old,
                   LLVMValueRef val, bool is_float)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   if (is_float) {
      LLVMTypeRef dty = LLVMDoubleTypeInContext(x->ctx);
      LLVMValueRef a = LLVMBuildBitCast(x->bld, old, dty, "");
      LLVMValueRef b = LLVMBuildBitCast(x->bld, val, dty, "");
      LLVMValueRef r;
      switch (nir_op) {
      case nir_atomic_op_fadd:
         r = LLVMBuildFAdd(x->bld, a, b, "");
         break;
      case nir_atomic_op_fmin:
      case nir_atomic_op_fmax: {
         LLVMTypeRef tys[1] = { dty };
         LLVMValueRef fn = intrinsic_decl(
            x, nir_op == nir_atomic_op_fmin ? "llvm.minnum" : "llvm.maxnum",
            tys, 1);
         LLVMTypeRef pty[2] = { dty, dty };
         LLVMValueRef args[2] = { a, b };
         r = LLVMBuildCall2(x->bld, LLVMFunctionType(dty, pty, 2, false),
                            fn, args, 2, "");
         break;
      }
      default:
         return NULL;
      }
      return LLVMBuildBitCast(x->bld, r, i64, "");
   }
   switch (nir_op) {
   case nir_atomic_op_iadd: return LLVMBuildAdd(x->bld, old, val, "");
   case nir_atomic_op_isub: return LLVMBuildSub(x->bld, old, val, "");
   case nir_atomic_op_iand: return LLVMBuildAnd(x->bld, old, val, "");
   case nir_atomic_op_ior:  return LLVMBuildOr(x->bld, old, val, "");
   case nir_atomic_op_ixor: return LLVMBuildXor(x->bld, old, val, "");
   case nir_atomic_op_xchg: return val;
   case nir_atomic_op_imin:
      return LLVMBuildSelect(
         x->bld, LLVMBuildICmp(x->bld, LLVMIntSLT, old, val, ""), old,
         val, "");
   case nir_atomic_op_imax:
      return LLVMBuildSelect(
         x->bld, LLVMBuildICmp(x->bld, LLVMIntSGT, old, val, ""), old,
         val, "");
   case nir_atomic_op_umin:
      return LLVMBuildSelect(
         x->bld, LLVMBuildICmp(x->bld, LLVMIntULT, old, val, ""), old,
         val, "");
   case nir_atomic_op_umax:
      return LLVMBuildSelect(
         x->bld, LLVMBuildICmp(x->bld, LLVMIntUGT, old, val, ""), old,
         val, "");
   default: return NULL;
   }
}

/* A 64-bit RMW as a CAS retry loop. Splits the current block: the
 * loop blocks are appended to the function and the builder ends
 * in the continuation block, which is exactly where the block
 * walker continues (it emits the block terminator and the phi
 * edge stores from the builder's current position). */
static LLVMValueRef
emit_atomic64_rmw(struct lgpu_xlate *x, LLVMValueRef addr, LLVMValueRef val,
                  unsigned nir_op, bool is_float)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef ptr = LLVMBuildIntToPtr(x->bld, addr,
                                        LLVMPointerType(i64, 0), "");
   LLVMValueRef guess = LLVMBuildLoad2(x->bld, i64, ptr, "");
   LLVMSetAlignment(guess, 8);
   LLVMBasicBlockRef cur = LLVMGetInsertBlock(x->bld);
   LLVMBasicBlockRef head = LLVMAppendBasicBlockInContext(
      x->ctx, x->func, "lgpu_atomic_head");
   LLVMBasicBlockRef body = LLVMAppendBasicBlockInContext(
      x->ctx, x->func, "lgpu_atomic_body");
   LLVMBasicBlockRef cont = LLVMAppendBasicBlockInContext(
      x->ctx, x->func, "lgpu_atomic_cont");
   LLVMBuildBr(x->bld, head);
   LLVMPositionBuilderAtEnd(x->bld, head);
   LLVMValueRef old = LLVMBuildPhi(x->bld, i64, "");
   LLVMValueRef guess_in[1] = { guess };
   LLVMBasicBlockRef cur_in[1] = { cur };
   LLVMAddIncoming(old, guess_in, cur_in, 1);
   LLVMValueRef newv = atomic64_new_value(x, nir_op, old, val, is_float);
   if (!newv) {
      xlate_fail(x, "64-bit atomic op outside subset");
      LLVMBuildBr(x->bld, cont);
      LLVMPositionBuilderAtEnd(x->bld, cont);
      return guess;
   }
   LLVMBuildBr(x->bld, body);
   LLVMPositionBuilderAtEnd(x->bld, body);
   LLVMValueRef cas_old = emit_amocas_d(x, addr, old, newv);
   LLVMValueRef ok = LLVMBuildICmp(x->bld, LLVMIntEQ, cas_old, old, "");
   LLVMValueRef cas_in[1] = { cas_old };
   LLVMBasicBlockRef body_in[1] = { body };
   LLVMAddIncoming(old, cas_in, body_in, 1);
   LLVMBuildCondBr(x->bld, ok, cont, head);
   LLVMPositionBuilderAtEnd(x->bld, cont);
   return old;
}

/* One NIR atomic RMW against a 32-bit GPU address (buffer, shared
 * or global form): returns the old value, or NULL with x->fail
 * set for ops outside the subset. */
static LLVMValueRef
emit_atomic_rmw(struct lgpu_xlate *x, LLVMValueRef addr, LLVMValueRef val,
                LLVMValueRef cmp, unsigned nir_op, unsigned bit_size,
                bool is_float, bool is_swap)
{
   if (LLVMGetIntTypeWidth(LLVMTypeOf(addr)) != 32)
      addr = LLVMBuildTrunc(x->bld, addr, int_type(x, 32), "");
   if (bit_size == 64) {
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      LLVMValueRef v64 = val, c64 = cmp;
      if (is_float) {
         v64 = LLVMBuildBitCast(x->bld, val, i64, "");
         if (is_swap)
            c64 = LLVMBuildBitCast(x->bld, cmp, i64, "");
      }
      LLVMValueRef old;
      if (is_swap)
         old = emit_amocas_d(x, addr, c64, v64);
      else
         old = emit_atomic64_rmw(x, addr, v64, nir_op, is_float);
      if (x->fail)
         return NULL;
      return is_float
                ? LLVMBuildBitCast(x->bld, old,
                                   LLVMDoubleTypeInContext(x->ctx), "")
                : old;
   }
   LLVMTypeRef ety = is_float ? f32_type(x) : int_type(x, 32);
   LLVMValueRef ptr = LLVMBuildIntToPtr(x->bld, addr,
                                        LLVMPointerType(ety, 0), "");
   if (is_swap) {
      LLVMValueRef r = LLVMBuildAtomicCmpXchg(
         x->bld, ptr, cmp, val,
         LLVMAtomicOrderingSequentiallyConsistent,
         LLVMAtomicOrderingSequentiallyConsistent, false);
      return LLVMBuildExtractValue(x->bld, r, 0, "");
   }
   LLVMAtomicRMWBinOp op;
   switch (nir_op) {
   case nir_atomic_op_iadd: op = LLVMAtomicRMWBinOpAdd; break;
   case nir_atomic_op_isub: op = LLVMAtomicRMWBinOpSub; break;
   case nir_atomic_op_imin: op = LLVMAtomicRMWBinOpMin; break;
   case nir_atomic_op_imax: op = LLVMAtomicRMWBinOpMax; break;
   case nir_atomic_op_umin: op = LLVMAtomicRMWBinOpUMin; break;
   case nir_atomic_op_umax: op = LLVMAtomicRMWBinOpUMax; break;
   case nir_atomic_op_iand: op = LLVMAtomicRMWBinOpAnd; break;
   case nir_atomic_op_ior:  op = LLVMAtomicRMWBinOpOr; break;
   case nir_atomic_op_ixor: op = LLVMAtomicRMWBinOpXor; break;
   case nir_atomic_op_xchg: op = LLVMAtomicRMWBinOpXchg; break;
   case nir_atomic_op_fadd: op = LLVMAtomicRMWBinOpFAdd; break;
   case nir_atomic_op_fmin: op = LLVMAtomicRMWBinOpFMin; break;
   case nir_atomic_op_fmax: op = LLVMAtomicRMWBinOpFMax; break;
   default:
      xlate_fail(x, "atomic op outside subset (inc/dec wrap)");
      return NULL;
   }
   LLVMValueRef old = LLVMBuildAtomicRMW(
      x->bld, op, ptr, val, LLVMAtomicOrderingSequentiallyConsistent,
      false);
   LLVMSetAlignment(old, bit_size / 8);
   return old;
}


/* emit_atomic_rmw with the robust check: an out-of-range atomic is
 * skipped and reads 0.  The RMW runs in the in-range arm of a
 * block-split diamond (the emit_atomic64_rmw idiom) and the result
 * is a phi of the RMW's old value and 0. */
static LLVMValueRef
emit_atomic_guarded(struct lgpu_xlate *x, LLVMValueRef addr,
                    LLVMValueRef off, LLVMValueRef limit,
                    unsigned bit_size, LLVMValueRef val, LLVMValueRef cmp,
                    unsigned nir_op, bool is_float, bool is_swap)
{
   LLVMValueRef in_range = robust_in_range(x, off, 0, bit_size, limit);
   LLVMBasicBlockRef cur = LLVMGetInsertBlock(x->bld);
   LLVMBasicBlockRef then_bb = LLVMAppendBasicBlockInContext(
      x->ctx, x->func, "lgpu_robust_then");
   LLVMBasicBlockRef cont_bb = LLVMAppendBasicBlockInContext(
      x->ctx, x->func, "lgpu_robust_cont");
   LLVMBuildCondBr(x->bld, in_range, then_bb, cont_bb);
   LLVMPositionBuilderAtEnd(x->bld, then_bb);
   LLVMValueRef old = emit_atomic_rmw(x, addr, val, cmp, nir_op,
                                      bit_size, is_float, is_swap);
   LLVMBasicBlockRef rmw_exit = LLVMGetInsertBlock(x->bld);
   LLVMBuildBr(x->bld, cont_bb);
   LLVMPositionBuilderAtEnd(x->bld, cont_bb);
   if (!old)
      return NULL;
   LLVMValueRef res = LLVMBuildPhi(x->bld, LLVMTypeOf(old), "");
   LLVMValueRef in_vals[2] = {
      old, LLVMConstInt(LLVMTypeOf(old), 0, false)
   };
   LLVMBasicBlockRef in_bbs[2] = { rmw_exit, cur };
   LLVMAddIncoming(res, in_vals, in_bbs, 2);
   return res;
}

/* Subgroup reduce and scan (nir_intrinsic_reduce /
 * inclusive_scan / exclusive_scan), mirroring gallivm's
 * emit_reduce (lp_bld_nir_soa.c) for the subgroup case.  Gallivm
 * masks the input by the group-op mask -- non-participant lanes
 * contribute the op's nir_alu_binop_identity -- and folds in
 * ascending lane order (llvm.vector.reduce.* without fast flags
 * for a full-cluster reduce; the element loop for clustered
 * reduce and both scans).  A reduce fadd fold starts from -0.0
 * (the intrinsic's start value) while its non-participant
 * identity is +0.0; a scan fadd seeds from the identity +0.0
 * (the element loop's scan_store); fmul starts from its identity
 * 1.0; the min/max and integer folds start from the (absorbing)
 * identity.  16-bit floats fold at f32 (the width LLVM's own f16
 * reduction legalization promotes through) and round back once
 * at the end; narrow integers fold in an i32 container at their
 * natural width (bit_size 1 is treated as 8-bit unsigned, as
 * gallivm zexts it to 8).
 *
 * The participant set is the groupmask (see emit_groupmask):
 * partial-subgroup lanes, fragment helpers and lanes outside a
 * divergent region contribute the identity, and lanes deferred
 * by a compiler-created branch still contribute their value --
 * the shfl snapshot reads every lane's source register, so the
 * fold is exact in the main flow and in each deferred side.
 * (The previous convergent fold-all / divergent ACTIVEMASK split
 * folded partial-subgroup lanes as their zero-initialized source
 * register, which is the identity only for add/or/xor.)  The
 * cluster lies inside the 8-lane subgroup; a scan's cluster is
 * the whole subgroup, and its result is the prefix fold up to
 * the lane's own invocation index (inclusive) or before it
 * (exclusive), captured branchlessly as the fold passes it. */
/* Contribution of cluster lane i: the lane's fetched value when
 * its groupmask bit is set, else the identity. */
static LLVMValueRef
reduce_contrib(struct lgpu_xlate *x, LLVMValueRef group_mask,
               LLVMValueRef cbase, unsigned i, LLVMValueRef fetched,
               LLVMValueRef id_val)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef bit = LLVMBuildAnd(
      x->bld,
      LLVMBuildLShr(x->bld, group_mask,
                    LLVMBuildAdd(x->bld, cbase,
                                 LLVMConstInt(i32, i, false), ""), ""),
      LLVMConstInt(i32, 1, false), "");
   LLVMValueRef cond = LLVMBuildICmp(x->bld, LLVMIntNE, bit,
                                     LLVMConstInt(i32, 0, false), "");
   const LLVMTypeKind kind = LLVMGetTypeKind(LLVMTypeOf(fetched));
   if (kind == LLVMFloatTypeKind) {
      LLVMValueRef fb = LLVMBuildBitCast(x->bld, fetched, i32, "");
      LLVMValueRef ib = LLVMBuildBitCast(x->bld, id_val, i32, "");
      return LLVMBuildBitCast(x->bld,
                              emit_blend_int(x, cond, fb, ib),
                              f32_type(x), "");
   }
   if (kind == LLVMDoubleTypeKind) {
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      LLVMValueRef fb = LLVMBuildBitCast(x->bld, fetched, i64, "");
      LLVMValueRef ib = LLVMBuildBitCast(x->bld, id_val, i64, "");
      return LLVMBuildBitCast(x->bld,
                              emit_blend_int(x, cond, fb, ib),
                              f64_type(x), "");
   }
   return emit_blend_int(x, cond, fetched, id_val);
}

/* Branchless capture of a scan prefix: result = (inv == i) ?
 * acc : result, on the value's bit pattern for floats. */
static LLVMValueRef
scan_capture(struct lgpu_xlate *x, LLVMValueRef inv, unsigned i,
             LLVMValueRef acc, LLVMValueRef result)
{
   LLVMValueRef cond = LLVMBuildICmp(
      x->bld, LLVMIntEQ, inv,
      LLVMConstInt(int_type(x, 32), i, false), "");
   const LLVMTypeKind kind = LLVMGetTypeKind(LLVMTypeOf(acc));
   if (kind == LLVMFloatTypeKind) {
      LLVMTypeRef i32 = int_type(x, 32);
      return LLVMBuildBitCast(
         x->bld,
         emit_blend_int(x, cond,
                        LLVMBuildBitCast(x->bld, acc, i32, ""),
                        LLVMBuildBitCast(x->bld, result, i32, "")),
         f32_type(x), "");
   }
   if (kind == LLVMDoubleTypeKind) {
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      return LLVMBuildBitCast(
         x->bld,
         emit_blend_int(x, cond,
                        LLVMBuildBitCast(x->bld, acc, i64, ""),
                        LLVMBuildBitCast(x->bld, result, i64, "")),
         f64_type(x), "");
   }
   return emit_blend_int(x, cond, acc, result);
}

enum group_fold_mode {
   FOLD_REDUCE,
   FOLD_INCLUSIVE,
   FOLD_EXCLUSIVE,
};

static void
xlate_group_fold(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
                 enum group_fold_mode mode)
{
   const nir_op rop = nir_intrinsic_reduction_op(instr);
   unsigned cluster = 8;
   if (mode == FOLD_REDUCE) {
      cluster = nir_intrinsic_cluster_size(instr);
      if (cluster == 0)
         cluster = 8;
   }
   if (cluster > 8 || (cluster & (cluster - 1)) != 0) {
      xlate_fail(x, "reduce cluster size outside subset");
      return;
   }
   const unsigned bs = instr->def.bit_size;
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef lane = LLVMBuildTrunc(
      x->bld, emit_csrr(x, LGPU_CSR_LANEID), i32, "");
   LLVMValueRef cbase = LLVMBuildAdd(
      x->bld,
      LLVMBuildAnd(x->bld, lane, LLVMConstInt(i32, ~7u, false), ""),
      LLVMBuildAnd(
         x->bld,
         LLVMBuildAnd(x->bld, lane, LLVMConstInt(i32, 7, false), ""),
         LLVMConstInt(i32, ~(cluster - 1), false), ""), "");
   LLVMValueRef inv = LLVMBuildAnd(
      x->bld, lane, LLVMConstInt(i32, cluster - 1, false), "");
   LLVMValueRef group_mask = emit_groupmask(x);
   LLVMValueRef src_bits = def_comp_bits(x, instr->src[0].ssa, 0);
   if (!src_bits) {
      xlate_fail(x, "reduce operand missing");
      return;
   }

   if (rop == nir_op_fadd || rop == nir_op_fmul ||
       rop == nir_op_fmin || rop == nir_op_fmax) {
      if (bs != 16 && bs != 32 && bs != 64) {
         xlate_fail(x, "reduce float width outside subset");
         return;
      }
      /* Identity (non-participants) and fold seed, as bits at the
       * fold width: fadd identity +0.0, reduce seed -0.0, scan
       * seed +0.0; fmul 1.0 both; fmin +inf, fmax -inf. */
      const bool wide = bs == 64;
      uint64_t id_bits, seed_bits;
      switch (rop) {
      case nir_op_fadd:
         id_bits = 0;
         seed_bits = mode == FOLD_REDUCE
                        ? (wide ? 0x8000000000000000ull : 0x80000000ull)
                        : 0;
         break;
      case nir_op_fmul:
         id_bits = seed_bits = wide ? 0x3ff0000000000000ull
                                    : 0x3f800000ull;
         break;
      case nir_op_fmin:
         id_bits = seed_bits = wide ? 0x7ff0000000000000ull
                                    : 0x7f800000ull;
         break;
      case nir_op_fmax:
         id_bits = seed_bits = wide ? 0xfff0000000000000ull
                                    : 0xff800000ull;
         break;
      default: UNREACHABLE("float reduce op");
      }
      LLVMTypeRef fty = wide ? f64_type(x) : f32_type(x);
      LLVMTypeRef ity = wide ? i64 : i32;
      LLVMValueRef id_val = LLVMBuildBitCast(
         x->bld, LLVMConstInt(ity, id_bits, false), fty, "");
      LLVMValueRef acc = LLVMBuildBitCast(
         x->bld, LLVMConstInt(ity, seed_bits, false), fty, "");
      LLVMValueRef result = id_val;
      LLVMValueRef src_lo = LLVMBuildTrunc(x->bld, src_bits, i32, "");
      LLVMValueRef src_hi = wide
         ? LLVMBuildTrunc(
              x->bld,
              LLVMBuildLShr(x->bld, src_bits,
                            LLVMConstInt(i64, 32, false), ""),
              i32, "")
         : NULL;
      for (unsigned i = 0; i < cluster; i++) {
         if (mode == FOLD_EXCLUSIVE)
            result = scan_capture(x, inv, i, acc, result);
         LLVMValueRef al = LLVMBuildAdd(
            x->bld, cbase, LLVMConstInt(i32, i, false), "");
         LLVMValueRef fetched_bits = emit_shfl_idx(x, src_lo, al);
         LLVMValueRef fetched;
         if (wide) {
            LLVMValueRef fhi = emit_shfl_idx(x, src_hi, al);
            fetched = LLVMBuildBitCast(
               x->bld,
               LLVMBuildOr(
                  x->bld, LLVMBuildZExt(x->bld, fetched_bits, i64, ""),
                  LLVMBuildShl(x->bld,
                               LLVMBuildZExt(x->bld, fhi, i64, ""),
                               LLVMConstInt(i64, 32, false), ""), ""),
               fty, "");
         } else if (bs == 16) {
            fetched = def16_as_f32(
               x, LLVMBuildTrunc(x->bld, fetched_bits,
                                 int_type(x, 16), ""));
         } else {
            fetched = LLVMBuildBitCast(x->bld, fetched_bits, fty, "");
         }
         LLVMValueRef contrib = reduce_contrib(
            x, group_mask, cbase, i, fetched, id_val);
         switch (rop) {
         case nir_op_fadd:
            acc = LLVMBuildFAdd(x->bld, acc, contrib, "");
            break;
         case nir_op_fmul:
            acc = LLVMBuildFMul(x->bld, acc, contrib, "");
            break;
         case nir_op_fmin:
            acc = emit_minmax(x, true, acc, contrib);
            break;
         case nir_op_fmax:
            acc = emit_minmax(x, false, acc, contrib);
            break;
         default: UNREACHABLE("float reduce op");
         }
         if (mode == FOLD_INCLUSIVE)
            result = scan_capture(x, inv, i, acc, result);
      }
      if (mode == FOLD_REDUCE)
         result = acc;
      LLVMValueRef r;
      bool rf;
      if (bs == 16) {
         r = LLVMBuildBitCast(
            x->bld,
            LLVMBuildFPTrunc(x->bld, result,
                             LLVMHalfTypeInContext(x->ctx), ""),
            int_type(x, 16), "");
         rf = false;
      } else {
         r = result;
         rf = true;
      }
      def_set(x, &instr->def, &r, 1, rf);
      return;
   }

   /* Integer ops. */
   const bool is_sminmax = rop == nir_op_imin || rop == nir_op_imax;
   const bool is_uminmax = rop == nir_op_umin || rop == nir_op_umax;
   if (!is_sminmax && !is_uminmax && rop != nir_op_iadd &&
       rop != nir_op_imul && rop != nir_op_iand && rop != nir_op_ior &&
       rop != nir_op_ixor) {
      xlate_fail(x, "reduce op outside subset");
      return;
   }
   if (bs == 64) {
      uint64_t id_bits;
      switch (rop) {
      case nir_op_iadd: case nir_op_ior: case nir_op_ixor:
      case nir_op_umax: id_bits = 0; break;
      case nir_op_imul: id_bits = 1; break;
      case nir_op_iand: case nir_op_umin: id_bits = ~0ull; break;
      case nir_op_imin: id_bits = (uint64_t)INT64_MAX; break;
      case nir_op_imax: id_bits = (uint64_t)INT64_MIN; break;
      default: UNREACHABLE("int reduce op");
      }
      LLVMValueRef id_val = LLVMConstInt(i64, id_bits, false);
      LLVMValueRef lo = LLVMBuildTrunc(x->bld, src_bits, i32, "");
      LLVMValueRef hi = LLVMBuildTrunc(
         x->bld,
         LLVMBuildLShr(x->bld, src_bits, LLVMConstInt(i64, 32, false),
                       ""),
         i32, "");
      LLVMValueRef acc = id_val;
      LLVMValueRef result = id_val;
      for (unsigned i = 0; i < cluster; i++) {
         if (mode == FOLD_EXCLUSIVE)
            result = scan_capture(x, inv, i, acc, result);
         LLVMValueRef al = LLVMBuildAdd(
            x->bld, cbase, LLVMConstInt(i32, i, false), "");
         LLVMValueRef flo = emit_shfl_idx(x, lo, al);
         LLVMValueRef fhi = emit_shfl_idx(x, hi, al);
         LLVMValueRef fetched = LLVMBuildOr(
            x->bld, LLVMBuildZExt(x->bld, flo, i64, ""),
            LLVMBuildShl(x->bld, LLVMBuildZExt(x->bld, fhi, i64, ""),
                         LLVMConstInt(i64, 32, false), ""), "");
         LLVMValueRef contrib = reduce_contrib(
            x, group_mask, cbase, i, fetched, id_val);
         switch (rop) {
         case nir_op_iadd:
            acc = LLVMBuildAdd(x->bld, acc, contrib, "");
            break;
         case nir_op_imul:
            acc = LLVMBuildMul(x->bld, acc, contrib, "");
            break;
         case nir_op_iand:
            acc = LLVMBuildAnd(x->bld, acc, contrib, "");
            break;
         case nir_op_ior:
            acc = LLVMBuildOr(x->bld, acc, contrib, "");
            break;
         case nir_op_ixor:
            acc = LLVMBuildXor(x->bld, acc, contrib, "");
            break;
         case nir_op_imin:
            acc = emit_blend_int(
               x, LLVMBuildICmp(x->bld, LLVMIntSLT, acc, contrib, ""),
               acc, contrib);
            break;
         case nir_op_imax:
            acc = emit_blend_int(
               x, LLVMBuildICmp(x->bld, LLVMIntSGT, acc, contrib, ""),
               acc, contrib);
            break;
         case nir_op_umin:
            acc = emit_blend_int(
               x, LLVMBuildICmp(x->bld, LLVMIntULT, acc, contrib, ""),
               acc, contrib);
            break;
         case nir_op_umax:
            acc = emit_blend_int(
               x, LLVMBuildICmp(x->bld, LLVMIntUGT, acc, contrib, ""),
               acc, contrib);
            break;
         default: UNREACHABLE("int reduce op");
         }
         if (mode == FOLD_INCLUSIVE)
            result = scan_capture(x, inv, i, acc, result);
      }
      if (mode == FOLD_REDUCE)
         result = acc;
      def_set(x, &instr->def, &result, 1, false);
      return;
   }

   if (bs != 1 && bs != 8 && bs != 16 && bs != 32) {
      xlate_fail(x, "reduce int width outside subset");
      return;
   }
   const unsigned eff_bs = bs == 1 ? 8 : bs;
   const uint32_t mask = eff_bs == 32 ? 0xffffffffu
                                      : ((1u << eff_bs) - 1);
   /* Fold-domain identity: signed min/max fold on sign-extended
    * values, so their identities are the sign-extended extremes;
    * bit_size 1 folds as unsigned (gallivm zexts it to 8 bits). */
   const bool sminmax = is_sminmax && bs != 1;
   uint32_t id_bits;
   switch (rop) {
   case nir_op_iadd: case nir_op_ior: case nir_op_ixor:
   case nir_op_umax: id_bits = 0; break;
   case nir_op_imul: id_bits = 1; break;
   case nir_op_iand: case nir_op_umin: id_bits = mask; break;
   case nir_op_imin:
      id_bits = sminmax ? ((1u << (eff_bs - 1)) - 1) : mask;
      break;
   case nir_op_imax:
      id_bits = sminmax ? (uint32_t)(-(int32_t)(1u << (eff_bs - 1))) : 0;
      break;
   default: UNREACHABLE("int reduce op");
   }
   LLVMValueRef id_val = LLVMConstInt(i32, id_bits, false);
   LLVMValueRef src32 = LLVMBuildTrunc(x->bld, src_bits, i32, "");
   LLVMValueRef acc = id_val;
   LLVMValueRef result = id_val;
   for (unsigned i = 0; i < cluster; i++) {
      if (mode == FOLD_EXCLUSIVE)
         result = scan_capture(x, inv, i, acc, result);
      LLVMValueRef al = LLVMBuildAdd(
         x->bld, cbase, LLVMConstInt(i32, i, false), "");
      LLVMValueRef fetched = emit_shfl_idx(x, src32, al);
      if (sminmax && eff_bs < 32) {
         /* Sign-extend the narrow pattern into the fold domain. */
         LLVMValueRef sh = LLVMConstInt(i32, 32 - eff_bs, false);
         fetched = LLVMBuildAShr(
            x->bld, LLVMBuildShl(x->bld, fetched, sh, ""), sh, "");
      } else if (eff_bs < 32) {
         /* Confine the fetched pattern to the operand width: the
          * source register may carry wider producer bits. */
         fetched = LLVMBuildAnd(x->bld, fetched,
                                LLVMConstInt(i32, mask, false), "");
      }
      LLVMValueRef contrib = reduce_contrib(
         x, group_mask, cbase, i, fetched, id_val);
      switch (rop) {
      case nir_op_iadd:
         acc = LLVMBuildAdd(x->bld, acc, contrib, "");
         break;
      case nir_op_imul:
         acc = LLVMBuildMul(x->bld, acc, contrib, "");
         break;
      case nir_op_iand:
         acc = LLVMBuildAnd(x->bld, acc, contrib, "");
         break;
      case nir_op_ior:
         acc = LLVMBuildOr(x->bld, acc, contrib, "");
         break;
      case nir_op_ixor:
         acc = LLVMBuildXor(x->bld, acc, contrib, "");
         break;
      case nir_op_imin:
         acc = emit_blend_int(
            x,
            LLVMBuildICmp(x->bld, sminmax ? LLVMIntSLT : LLVMIntULT,
                          acc, contrib, ""),
            acc, contrib);
         break;
      case nir_op_imax:
         acc = emit_blend_int(
            x,
            LLVMBuildICmp(x->bld, sminmax ? LLVMIntSGT : LLVMIntUGT,
                          acc, contrib, ""),
            acc, contrib);
         break;
      case nir_op_umin:
         acc = emit_blend_int(
            x, LLVMBuildICmp(x->bld, LLVMIntULT, acc, contrib, ""),
            acc, contrib);
         break;
      case nir_op_umax:
         acc = emit_blend_int(
            x, LLVMBuildICmp(x->bld, LLVMIntUGT, acc, contrib, ""),
            acc, contrib);
         break;
      default: UNREACHABLE("int reduce op");
      }
      if (mode == FOLD_INCLUSIVE)
         result = scan_capture(x, inv, i, acc, result);
   }
   LLVMValueRef r = mode == FOLD_REDUCE ? acc : result;
   if (bs == 8 || bs == 16)
      r = LLVMBuildTrunc(x->bld, r, int_type(x, bs), "");
   else if (bs == 1)
      /* The iand identity in the 8-bit fold domain is 0xff; a
       * bool def is a clean i32 0/1 (an exclusive scan's first
       * lane captures the identity itself). */
      r = LLVMBuildAnd(x->bld, r, LLVMConstInt(i32, 1, false), "");
   else if (eff_bs < 32)
      r = LLVMBuildAnd(x->bld, r, LLVMConstInt(i32, mask, false), "");
   def_set(x, &instr->def, &r, 1, false);
}

/* First participant lane of the lane's subgroup, from the
 * groupmask: the lowest set bit of the subgroup-relative mask,
 * via ctpop((m & -m) - 1) (llvm.cttz would pull a .rodata table
 * this target rejects).  An all-non-participant subgroup yields
 * the subgroup base lane.  Also returns the relative mask. */
static LLVMValueRef
first_participant_lane(struct lgpu_xlate *x, LLVMValueRef group_mask,
                       LLVMValueRef lane, LLVMValueRef *rel_out)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef base = LLVMBuildAnd(
      x->bld, lane, LLVMConstInt(i32, ~7u, false), "");
   LLVMValueRef rel = LLVMBuildAnd(
      x->bld, LLVMBuildLShr(x->bld, group_mask, base, ""),
      LLVMConstInt(i32, 0xFF, false), "");
   if (rel_out)
      *rel_out = rel;
   LLVMTypeRef ty[1] = { i32 };
   LLVMValueRef decl = intrinsic_decl(x, "llvm.ctpop", ty, 1);
   if (!decl) {
      xlate_fail(x, "ctpop unavailable");
      return base;
   }
   LLVMValueRef lowbit = LLVMBuildAnd(
      x->bld, rel, LLVMBuildNeg(x->bld, rel, ""), "");
   LLVMValueRef below = LLVMBuildSub(
      x->bld, lowbit, LLVMConstInt(i32, 1, false), "");
   LLVMValueRef args[1] = { below };
   LLVMValueRef tz = LLVMBuildCall2(
      x->bld, LLVMFunctionType(i32, ty, 1, false), decl, args, 1, "");
   LLVMValueRef is_zero = LLVMBuildICmp(
      x->bld, LLVMIntEQ, rel, LLVMConstInt(i32, 0, false), "");
   tz = emit_blend_int(x, is_zero, LLVMConstInt(i32, 0, false), tz);
   return LLVMBuildAdd(x->bld, base, tz, "");
}

/* Subgroup vote (vote_all / vote_any / vote_ieq / vote_feq),
 * mirroring gallivm's emit_vote: fold over the groupmask
 * participants in ascending lane order; non-participants
 * contribute the identity (all/allequal: true, any: false), so
 * an empty participant set answers all/allequal true, any
 * false.  Allequal compares each participant against the first
 * participant's value (gallivm compares against the last; the
 * outcomes agree, NaN included: any NaN makes a UEQ comparison
 * false on either reference). */
static void
xlate_vote(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   if (instr->def.num_components != 1) {
      xlate_fail(x, "vote components outside subset");
      return;
   }
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef lane = LLVMBuildTrunc(
      x->bld, emit_csrr(x, LGPU_CSR_LANEID), i32, "");
   LLVMValueRef base = LLVMBuildAnd(
      x->bld, lane, LLVMConstInt(i32, ~7u, false), "");
   LLVMValueRef group_mask = emit_groupmask(x);
   const bool is_eq = instr->intrinsic == nir_intrinsic_vote_ieq ||
                      instr->intrinsic == nir_intrinsic_vote_feq;
   LLVMValueRef acc = LLVMConstInt(
      i32, instr->intrinsic == nir_intrinsic_vote_any ? 0 : 1, false);
   if (!is_eq) {
      LLVMValueRef pred = def_comp_as(x, instr->src[0].ssa, 0, false);
      if (!pred) {
         xlate_fail(x, "vote operand missing");
         return;
      }
      if (LLVMGetIntTypeWidth(LLVMTypeOf(pred)) < 32)
         pred = LLVMBuildZExt(x->bld, pred, i32, "");
      pred = LLVMBuildAnd(x->bld, pred, LLVMConstInt(i32, 1, false),
                          "");
      LLVMValueRef id_val = acc;
      for (unsigned i = 0; i < 8; i++) {
         LLVMValueRef al = LLVMBuildAdd(
            x->bld, base, LLVMConstInt(i32, i, false), "");
         LLVMValueRef fetched = emit_shfl_idx(x, pred, al);
         LLVMValueRef contrib = reduce_contrib(
            x, group_mask, base, i, fetched, id_val);
         acc = instr->intrinsic == nir_intrinsic_vote_any
                  ? LLVMBuildOr(x->bld, acc, contrib, "")
                  : LLVMBuildAnd(x->bld, acc, contrib, "");
      }
      def_set(x, &instr->def, &acc, 1, false);
      return;
   }
   const unsigned bs = nir_src_bit_size(instr->src[0]);
   LLVMValueRef src_bits = def_comp_bits(x, instr->src[0].ssa, 0);
   if (!src_bits) {
      xlate_fail(x, "vote operand missing");
      return;
   }
   LLVMValueRef first = first_participant_lane(x, group_mask, lane,
                                               NULL);
   if (x->fail)
      return;
   LLVMValueRef src_lo = LLVMBuildTrunc(x->bld, src_bits, i32, "");
   LLVMValueRef src_hi = bs == 64
      ? LLVMBuildTrunc(
           x->bld,
           LLVMBuildLShr(x->bld, src_bits,
                         LLVMConstInt(i64, 32, false), ""),
           i32, "")
      : NULL;
   /* The reference value, fetched once from the first
    * participant lane (two halves at 64 bits). */
   LLVMValueRef ref_lo = emit_shfl_idx(x, src_lo, first);
   LLVMValueRef ref_hi = bs == 64 ? emit_shfl_idx(x, src_hi, first)
                                  : NULL;
   const uint32_t mask32 = bs >= 32 ? 0xffffffffu
                                    : ((1u << bs) - 1);
   if (bs < 32)
      ref_lo = LLVMBuildAnd(x->bld, ref_lo,
                            LLVMConstInt(i32, mask32, false), "");
   for (unsigned i = 0; i < 8; i++) {
      LLVMValueRef al = LLVMBuildAdd(
         x->bld, base, LLVMConstInt(i32, i, false), "");
      LLVMValueRef flo = emit_shfl_idx(x, src_lo, al);
      if (bs < 32)
         flo = LLVMBuildAnd(x->bld, flo,
                            LLVMConstInt(i32, mask32, false), "");
      LLVMValueRef eq;
      if (instr->intrinsic == nir_intrinsic_vote_feq) {
         if (bs == 64) {
            LLVMValueRef fhi = emit_shfl_idx(x, src_hi, al);
            LLVMValueRef fv = LLVMBuildBitCast(
               x->bld,
               LLVMBuildOr(
                  x->bld, LLVMBuildZExt(x->bld, flo, i64, ""),
                  LLVMBuildShl(x->bld,
                               LLVMBuildZExt(x->bld, fhi, i64, ""),
                               LLVMConstInt(i64, 32, false), ""), ""),
               f64_type(x), "");
            LLVMValueRef rv = LLVMBuildBitCast(
               x->bld,
               LLVMBuildOr(
                  x->bld, LLVMBuildZExt(x->bld, ref_lo, i64, ""),
                  LLVMBuildShl(x->bld,
                               LLVMBuildZExt(x->bld, ref_hi, i64, ""),
                               LLVMConstInt(i64, 32, false), ""), ""),
               f64_type(x), "");
            eq = LLVMBuildFCmp(x->bld, LLVMRealUEQ, rv, fv, "");
         } else if (bs == 16) {
            LLVMValueRef fv = def16_as_f32(
               x, LLVMBuildTrunc(x->bld, flo, int_type(x, 16), ""));
            LLVMValueRef rv = def16_as_f32(
               x, LLVMBuildTrunc(x->bld, ref_lo, int_type(x, 16),
                                 ""));
            eq = LLVMBuildFCmp(x->bld, LLVMRealUEQ, rv, fv, "");
         } else {
            eq = LLVMBuildFCmp(
               x->bld, LLVMRealUEQ,
               LLVMBuildBitCast(x->bld, ref_lo, f32_type(x), ""),
               LLVMBuildBitCast(x->bld, flo, f32_type(x), ""), "");
         }
      } else if (bs == 64) {
         LLVMValueRef fhi = emit_shfl_idx(x, src_hi, al);
         eq = LLVMBuildAnd(
            x->bld,
            LLVMBuildICmp(x->bld, LLVMIntEQ, flo, ref_lo, ""),
            LLVMBuildICmp(x->bld, LLVMIntEQ, fhi, ref_hi, ""), "");
      } else {
         eq = LLVMBuildICmp(x->bld, LLVMIntEQ, flo, ref_lo, "");
      }
      LLVMValueRef eq32 = LLVMBuildZExt(x->bld, eq, i32, "");
      LLVMValueRef contrib = reduce_contrib(
         x, group_mask, base, i, eq32,
         LLVMConstInt(i32, 1, false));
      acc = LLVMBuildAnd(x->bld, acc, contrib, "");
   }
   def_set(x, &instr->def, &acc, 1, false);
}


/* Fragment derivatives (B-DERIV, 2026-12-19): the six NIR
 * derivative intrinsics. The native backend maps all three
 * x-forms to lp_build_ddx and all three y-forms to lp_build_ddy
 * (lp_bld_nir_soa.c, lp_bld_quad.c): a_right - a_left over the 2x2
 * quad, resp. a_bottom - a_top, with the quad in TL,TR,BL,BR
 * order. The FS launch maps lanes to the 4x4 stamp so that quads
 * are lanes {4k,4k+1,4k+2,4k+3} in exactly that order (measured
 * in lp_lgpu_fs.c: dx = (i&1) + ((i&4)>>1), dy = ((i&2)>>1) +
 * ((i&8)>>2); lane^1 is +x within the quad, lane^2 is +y), hence
 * two broadcast shuffles per component: the pair's left/top lane
 * is lane & ~1 (resp. lane & ~2), the right/bottom lane is
 * lane | 1 (resp. lane | 2). Helper lanes are born dead but
 * execute data flow with their true coordinates (the
 * interpreter's deferred-kill model), and shfl.idx snapshots
 * every lane's source register, so the differences see the same
 * helper values the native vector path computes with. f32 only:
 * the population carries no other width. */
static void
xlate_deriv(struct lgpu_xlate *x, nir_intrinsic_instr *instr, bool is_y)
{
   /* Derivatives need quad lane order: FS stamps have it, and
    * workgroup stages with a derivative group have it (LINEAR
    * consecutive invocations; QUADS via the CS shim tid
    * permutation -- deferred batch, 2026-12-27, restoring the
    * CS derivative execution the TES backstop gate had also
    * refused). At TES the lanes are domain points and a quad
    * shuffle would silently compute garbage -- decline by name
    * (the TES gate refuses the shape first, so this is the
    * backstop). */
   if (x->stage != MESA_SHADER_FRAGMENT &&
       !(lgpu_stage_workgroup(x->stage) &&
         x->nir->info.derivative_group != DERIVATIVE_GROUP_NONE)) {
      xlate_fail(x, "derivative outside FS subset");
      return;
   }
   if (instr->def.bit_size != 32 || instr->def.num_components > 4) {
      xlate_fail(x, "deriv width outside subset");
      return;
   }
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef lane = LLVMBuildTrunc(
      x->bld, emit_csrr(x, LGPU_CSR_LANEID), i32, "");
   LLVMValueRef lo_lane = LLVMBuildAnd(
      x->bld, lane, LLVMConstInt(i32, is_y ? ~2u : ~1u, false), "");
   LLVMValueRef hi_lane = LLVMBuildOr(
      x->bld, lane, LLVMConstInt(i32, is_y ? 2 : 1, false), "");
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < instr->def.num_components; c++) {
      LLVMValueRef v = def_comp_as(x, instr->src[0].ssa, c, true);
      if (!v) {
         xlate_fail(x, "deriv operand missing");
         return;
      }
      LLVMValueRef bits = LLVMBuildBitCast(x->bld, v, i32, "");
      LLVMValueRef lo = LLVMBuildBitCast(
         x->bld, emit_shfl_idx(x, bits, lo_lane), f32_type(x), "");
      LLVMValueRef hi = LLVMBuildBitCast(
         x->bld, emit_shfl_idx(x, bits, hi_lane), f32_type(x), "");
      comps[c] = LLVMBuildFSub(x->bld, hi, lo, "");
   }
   def_set(x, &instr->def, comps, instr->def.num_components, true);
}

/* Patch/GS-stage subgroup collectives decline by name (TES
 * landing 1, TCS landing 2, GS landing 3): TES lanes are domain
 * points in batches of 32 and native TCS/GS run SoA chunks of
 * vector_length=4 invocations/primitives, so neither native
 * subgroup grouping is the ISA's 8-consecutive-lane subgroup,
 * and admitting them would silently change ballot/shuffle/
 * reduce semantics against the native arm. The TES/TCS/GS
 * install gates refuse the shape first (LGPU-GATE census);
 * this is the translator backstop. VS/FS/CS subgroup behavior
 * is unchanged. */
static bool
patch_subgroup_decline(struct lgpu_xlate *x)
{
   if (!lgpu_stage_patch(x->stage) &&
       x->stage != MESA_SHADER_GEOMETRY)
      return false;
   xlate_fail(x, "subgroup op in patch/GS-stage subset");
   return true;
}

/* GS emit/end-primitive carriage (stage execution landing 3,
 * diag-stages.md section 4): memory carriage through the a3
 * per-lane state record (lp_lgpu_nir.h layout), no new ISA op.
 * The semantics are the native gallivm ones exactly
 * (lp_bld_nir_soa.c emit_vertex/end_primitive_masked +
 * draw_llvm.c draw_gs_llvm_emit_vertex/end_primitive):
 *   - a stream at or past the shader's vertex-stream count is
 *     a no-op (counters untouched);
 *   - emit past max_output_vertices (per stream total) is
 *     masked off: the copy lands in the sink slot
 *     (primitive_boundary - 1 == max_output_vertices) and the
 *     counters do not advance;
 *   - end_primitive with no vertices in the current primitive
 *     records nothing and does not advance the primitive count;
 *   - otherwise emit copies the current-vertex record into the
 *     emit log at the stream's total and advances total/current,
 *     and end_primitive records the current vertex count in the
 *     primitive-length log, advances the primitive count and
 *     clears the current count.
 * The shim scatters the emit log into the native per-stream
 * vertex_header regions and fills the native emitted-count /
 * primitive-length arrays from the counters, so transform
 * feedback and post-GS clipping read exactly the native layout.
 * Predication is branchless (selects on the counter updates and
 * a sink word for the length store): the CF walker owns basic
 * blocks, and a hand-built branch here would break its mask
 * discipline, the demote_if lesson. */
static LLVMValueRef
gs_state_ptr(struct lgpu_xlate *x, LLVMValueRef word_off)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef addr = LLVMBuildAdd(
      x->bld, x->arg[3],
      LLVMBuildMul(x->bld, word_off, LLVMConstInt(i32, 4, false),
                   ""),
      "");
   return LLVMBuildIntToPtr(x->bld, addr,
                            LLVMPointerType(i32, 0), "");
}

static LLVMValueRef
gs_state_load(struct lgpu_xlate *x, unsigned word)
{
   LLVMValueRef v = LLVMBuildLoad2(
      x->bld, int_type(x, 32),
      gs_state_ptr(x, LLVMConstInt(int_type(x, 32), word, false)),
      "");
   LLVMSetAlignment(v, 4);
   return v;
}

static void
gs_state_store(struct lgpu_xlate *x, unsigned word, LLVMValueRef v)
{
   LLVMValueRef store = LLVMBuildStore(
      x->bld, v,
      gs_state_ptr(x, LLVMConstInt(int_type(x, 32), word, false)));
   LLVMSetAlignment(store, 4);
}

static bool
gs_stream_ok(struct lgpu_xlate *x, nir_intrinsic_instr *instr,
             unsigned *stream)
{
   if (x->stage != MESA_SHADER_GEOMETRY) {
      xlate_fail(x, "emit/end-primitive outside GS subset");
      return false;
   }
   *stream = nir_intrinsic_stream_id(instr);
   if (*stream >= LP_LGPU_GS_MAX_STREAMS) {
      xlate_fail(x, "emit/end-primitive stream beyond 4");
      return false;
   }
   if (x->declared_output_slots > LGPU_MAX_SLOTS) {
      xlate_fail(x, "emit with declared outputs beyond slot space");
      return false;
   }
   return true;
}

static void
xlate_gs_emit_vertex(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   unsigned stream;
   if (!gs_stream_ok(x, instr, &stream))
      return;
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef one = LLVMConstInt(i32, 1, false);
   LLVMValueRef zero = LLVMConstInt(i32, 0, false);
   LLVMValueRef max_out = gs_state_load(x, LP_LGPU_GS_STATE_MAX_OUT_W);
   LLVMValueRef num_streams =
      gs_state_load(x, LP_LGPU_GS_STATE_NUM_STREAMS_W);
   LLVMValueRef total =
      gs_state_load(x, LP_LGPU_GS_STATE_TOTAL_W + stream);
   LLVMValueRef cur =
      gs_state_load(x, LP_LGPU_GS_STATE_CUR_W + stream);
   /* live = stream < num_streams && total < max_out */
   LLVMValueRef live = LLVMBuildAnd(
      x->bld,
      LLVMBuildICmp(x->bld, LLVMIntULT,
                    LLVMConstInt(i32, stream, false), num_streams, ""),
      LLVMBuildICmp(x->bld, LLVMIntULT, total, max_out, ""), "");
   LLVMValueRef inc = LLVMBuildSelect(x->bld, live, one, zero, "");
   /* Copy destination: log[stream][min(total, max_out)] -- the
    * sink slot is index max_out (boundary - 1), so a masked-off
    * emit overwrites the sink exactly as native does. */
   LLVMValueRef idx = LLVMBuildSelect(
      x->bld,
      LLVMBuildICmp(x->bld, LLVMIntULT, total, max_out, ""),
      total, max_out, "");
   const unsigned out_slots =
      x->declared_output_slots ? x->declared_output_slots : 1;
   LLVMValueRef boundary = LLVMBuildAdd(x->bld, max_out, one, "");
   LLVMValueRef slot_off = LLVMBuildMul(
      x->bld,
      LLVMBuildAdd(
         x->bld,
         LLVMBuildMul(x->bld, LLVMConstInt(i32, stream, false),
                      boundary, ""),
         idx, ""),
      LLVMConstInt(i32, out_slots * 16, false), "");
   LLVMValueRef log_base =
      gs_state_load(x, LP_LGPU_GS_STATE_EMIT_LOG_W);
   LLVMValueRef dst = LLVMBuildAdd(x->bld, log_base, slot_off, "");
   for (unsigned w = 0; w < x->declared_output_slots * 4; w++) {
      LLVMValueRef src_ptr = LLVMBuildIntToPtr(
         x->bld,
         LLVMBuildAdd(x->bld, x->arg[2],
                      LLVMConstInt(i32, w * 4, false), ""),
         LLVMPointerType(i32, 0), "");
      LLVMValueRef v = LLVMBuildLoad2(x->bld, i32, src_ptr, "");
      LLVMSetAlignment(v, 4);
      LLVMValueRef dst_ptr = LLVMBuildIntToPtr(
         x->bld,
         LLVMBuildAdd(x->bld, dst, LLVMConstInt(i32, w * 4, false),
                      ""),
         LLVMPointerType(i32, 0), "");
      LLVMValueRef store = LLVMBuildStore(x->bld, v, dst_ptr);
      LLVMSetAlignment(store, 4);
   }
   gs_state_store(x, LP_LGPU_GS_STATE_TOTAL_W + stream,
                  LLVMBuildAdd(x->bld, total, inc, ""));
   gs_state_store(x, LP_LGPU_GS_STATE_CUR_W + stream,
                  LLVMBuildAdd(x->bld, cur, inc, ""));
}

static void
xlate_gs_end_primitive(struct lgpu_xlate *x,
                       nir_intrinsic_instr *instr)
{
   unsigned stream;
   if (!gs_stream_ok(x, instr, &stream))
      return;
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef one = LLVMConstInt(i32, 1, false);
   LLVMValueRef zero = LLVMConstInt(i32, 0, false);
   LLVMValueRef max_out = gs_state_load(x, LP_LGPU_GS_STATE_MAX_OUT_W);
   LLVMValueRef num_streams =
      gs_state_load(x, LP_LGPU_GS_STATE_NUM_STREAMS_W);
   LLVMValueRef cur =
      gs_state_load(x, LP_LGPU_GS_STATE_CUR_W + stream);
   LLVMValueRef prims =
      gs_state_load(x, LP_LGPU_GS_STATE_PRIMS_W + stream);
   /* live = stream < num_streams && cur != 0 */
   LLVMValueRef live = LLVMBuildAnd(
      x->bld,
      LLVMBuildICmp(x->bld, LLVMIntULT,
                    LLVMConstInt(i32, stream, false), num_streams, ""),
      LLVMBuildICmp(x->bld, LLVMIntNE, cur, zero, ""), "");
   /* Length store: prim_lengths[stream][prims] when live, the
    * sink word otherwise. prims <= total <= max_out, and live
    * implies prims < max_out (each recorded primitive held at
    * least one vertex), so the live index is in the log. */
   LLVMValueRef len_word = LLVMBuildAdd(
      x->bld,
      LLVMConstInt(i32,
                   LP_LGPU_GS_STATE_PRIM_LENGTHS_W, false),
      LLVMBuildAdd(
         x->bld,
         LLVMBuildMul(x->bld, LLVMConstInt(i32, stream, false),
                      max_out, ""),
         prims, ""),
      "");
   LLVMValueRef dst_word = LLVMBuildSelect(
      x->bld, live, len_word,
      LLVMConstInt(i32, LP_LGPU_GS_STATE_SINK_W, false), "");
   LLVMValueRef store = LLVMBuildStore(
      x->bld, cur, gs_state_ptr(x, dst_word));
   LLVMSetAlignment(store, 4);
   gs_state_store(x, LP_LGPU_GS_STATE_PRIMS_W + stream,
                  LLVMBuildAdd(
                     x->bld, prims,
                     LLVMBuildSelect(x->bld, live, one, zero, ""),
                     ""));
   gs_state_store(x, LP_LGPU_GS_STATE_CUR_W + stream,
                  LLVMBuildSelect(x->bld, live, zero, cur, ""));
}

/* Mesh set-count / task-payload carriage (stage execution
 * landing 4, diag-stages.md section 5): memory carriage through
 * the a3 state record (lp_lgpu_nir.h layout), no new ISA op.
 * Per-vertex/per-primitive output stores and readbacks ride the
 * record channel-linear form on the a2 output array
 * [rows][declared_slots][4] -- the native gallivm output array
 * shape, with the declared-slot stride in place of the native
 * 80-slot width; the shim zero-initializes it per workgroup
 * (native leaves unwritten claimed slots undefined) and
 * converts it into the native io layout after the workgroup,
 * mirroring mesh_convert_to_aos. An out-of-range vertex/
 * primitive index faults the warp through the interpreter
 * region check (the a2 region is exactly the array) instead of
 * writing host memory; the shim zero-counts the workgroup.
 *
 * set_vertex_and_primitive_count stores both counts
 * predicated to local invocation 0: native gallivm stores the
 * scalar (lane-0) value of each count, and shaders in the wild
 * call SetMeshOutputsEXT per invocation with lane-varying
 * arguments relying on that (CTS memory_barrier_*_in_mesh_*).
 * The third NIR source (the decomposed primitive count) is
 * ignored, as native ignores it.
 *
 * Task payload: the a3 record carries the GPU address of the
 * payload record (grid xyz in words 0..2, payload data at +12
 * -- llvmpipe_draw_mesh_tasks); payload accesses are ordinary
 * memory accesses at +12+offset, atomics through the atomic
 * provider. At mesh (landing 4) the record is the one the task
 * stage wrote; at task (landing 5) it is the record this
 * workgroup writes for its mesh grid, and
 * launch_mesh_workgroups stores the grid into words 0..2
 * predicated to local invocation 0, as native gallivm does
 * (emit_launch_mesh_workgroups: local_invocation_index == 0
 * and the exec mask's lane 0 active; a per-lane branch on the
 * local index is the same predicate in this model, since an
 * inactive lane 0 does not execute the branch body). The
 * shader sees only the GPU address; payload values are shader
 * values (a buffer address among them is GPU-form under the
 * sim, exactly what the mesh program must dereference), and
 * the host reads the grid words back after the workgroup --
 * no host pointer is ever published (defect-8). */
static LLVMValueRef
mesh_state_load(struct lgpu_xlate *x, unsigned word)
{
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMValueRef addr = LLVMBuildAdd(
      x->bld, x->arg[3],
      LLVMConstInt(i32, word * 4, false), "");
   LLVMValueRef v = LLVMBuildLoad2(
      x->bld, i32,
      LLVMBuildIntToPtr(x->bld, addr,
                        LLVMPointerType(i32, 0), ""), "");
   LLVMSetAlignment(v, 4);
   return v;
}

static void
mesh_state_store(struct lgpu_xlate *x, unsigned word, LLVMValueRef v)
{
   LLVMTypeRef i32 = int_type(x, 32);
   if (LLVMGetIntTypeWidth(LLVMTypeOf(v)) != 32)
      v = LLVMBuildTrunc(x->bld, v, i32, "");
   LLVMValueRef addr = LLVMBuildAdd(
      x->bld, x->arg[3],
      LLVMConstInt(i32, word * 4, false), "");
   LLVMValueRef store = LLVMBuildStore(
      x->bld, v,
      LLVMBuildIntToPtr(x->bld, addr,
                        LLVMPointerType(i32, 0), ""));
   LLVMSetAlignment(store, 4);
}

static LLVMValueRef
mesh_payload_addr(struct lgpu_xlate *x, nir_src *off_src)
{
   LLVMValueRef off = cs_offset(x, off_src);
   if (!off)
      return NULL;
   LLVMValueRef base = mesh_state_load(
      x, LP_LGPU_MESH_STATE_PAYLOAD_W);
   return LLVMBuildAdd(
      x->bld,
      LLVMBuildAdd(x->bld, base,
                   LLVMConstInt(int_type(x, 32), 12, false), ""),
      off, "");
}

/* i1: this lane is local invocation 0 of its workgroup, from
 * the TID/WGSIZE CSRs. The mesh set-count and task launch
 * carriages predicate their stores on it, mirroring the native
 * scalar (lane-0) stores. */
static LLVMValueRef
local_invocation_zero(struct lgpu_xlate *x)
{
   LLVMValueRef tx = emit_csrr(x, LGPU_CSR_TID_X);
   LLVMValueRef ty = emit_csrr(x, LGPU_CSR_TID_Y);
   LLVMValueRef tz = emit_csrr(x, LGPU_CSR_TID_Z);
   LLVMValueRef sx = emit_csrr(x, LGPU_CSR_WGSIZE_X);
   LLVMValueRef sy = emit_csrr(x, LGPU_CSR_WGSIZE_Y);
   LLVMValueRef idx = LLVMBuildAdd(
      x->bld, tx,
      LLVMBuildMul(x->bld, sx,
                   LLVMBuildAdd(x->bld, ty,
                                LLVMBuildMul(x->bld, sy, tz, ""), ""),
                   ""), "");
   return LLVMBuildICmp(x->bld, LLVMIntEQ, idx,
                        LLVMConstInt(int_type(x, 32), 0, false),
                        "");
}

static void
xlate_mesh_set_count(struct lgpu_xlate *x,
                     nir_intrinsic_instr *instr)
{
   if (x->stage != MESA_SHADER_MESH) {
      xlate_fail(x, "set_vertex_and_primitive_count outside mesh subset");
      return;
   }
   LLVMValueRef verts = def_comp_as(x, instr->src[0].ssa, 0, false);
   LLVMValueRef prims = def_comp_as(x, instr->src[1].ssa, 0, false);
   if (!verts || !prims) {
      xlate_fail(x, "set_vertex_and_primitive_count operand missing");
      return;
   }
   /* Native stores the scalar (lane-0) value of each count
    * (lp_mesh_emit_vertex_and_primitive_count stores the SoA
    * source as a scalar), so a per-invocation call with
    * lane-varying arguments resolves to local invocation 0's
    * values -- CTS memory_barrier_*_in_mesh_* relies on exactly
    * that (only lane 0 sets vertPrim, every lane calls
    * SetMeshOutputsEXT). Predicate the stores the same way;
    * lane-0-predicated per-lane stores would let a later lane zero the
    * counts. */
   LLVMValueRef is_lane0 = local_invocation_zero(x);
   LLVMBasicBlockRef then_bb = LLVMAppendBasicBlockInContext(
      x->ctx, x->func, "lgpu_mesh_count_then");
   LLVMBasicBlockRef cont_bb = LLVMAppendBasicBlockInContext(
      x->ctx, x->func, "lgpu_mesh_count_cont");
   LLVMBuildCondBr(x->bld, is_lane0, then_bb, cont_bb);
   LLVMPositionBuilderAtEnd(x->bld, then_bb);
   mesh_state_store(x, LP_LGPU_MESH_STATE_VERT_COUNT_W, verts);
   mesh_state_store(x, LP_LGPU_MESH_STATE_PRIM_COUNT_W, prims);
   LLVMBuildBr(x->bld, cont_bb);
   LLVMPositionBuilderAtEnd(x->bld, cont_bb);
}

static void
xlate_task_launch(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   if (x->stage != MESA_SHADER_TASK) {
      xlate_fail(x, "launch_mesh_workgroups outside task subset");
      return;
   }
   LLVMValueRef grid[3];
   for (unsigned c = 0; c < 3; c++) {
      grid[c] = def_comp_as(x, instr->src[0].ssa, c, false);
      if (!grid[c]) {
         xlate_fail(x, "launch_mesh_workgroups operand missing");
         return;
      }
      if (LLVMGetIntTypeWidth(LLVMTypeOf(grid[c])) != 32)
         grid[c] = LLVMBuildTrunc(x->bld, grid[c],
                                  int_type(x, 32), "");
   }
   /* Native stores the grid from local invocation 0 only
    * (emit_launch_mesh_workgroups), predicated on that
    * invocation being active; an unpredicated per-lane store
    * would let the last lane win. The host reads the words
    * after the workgroup finishes and sizes the mesh grid
    * from them, so terminating semantics need no enforcement
    * here. A workgroup that never launches leaves the
    * calloc-zeroed grid, launching no mesh workgroups, as
    * native. */
   LLVMValueRef is_lane0 = local_invocation_zero(x);
   LLVMValueRef base = mesh_state_load(
      x, LP_LGPU_MESH_STATE_PAYLOAD_W);
   LLVMBasicBlockRef then_bb = LLVMAppendBasicBlockInContext(
      x->ctx, x->func, "lgpu_task_launch_then");
   LLVMBasicBlockRef cont_bb = LLVMAppendBasicBlockInContext(
      x->ctx, x->func, "lgpu_task_launch_cont");
   LLVMBuildCondBr(x->bld, is_lane0, then_bb, cont_bb);
   LLVMPositionBuilderAtEnd(x->bld, then_bb);
   for (unsigned c = 0; c < 3; c++) {
      LLVMValueRef addr = LLVMBuildAdd(
         x->bld, base,
         LLVMConstInt(int_type(x, 32), c * 4, false), "");
      LLVMValueRef store = LLVMBuildStore(
         x->bld, grid[c],
         LLVMBuildIntToPtr(x->bld, addr,
                           LLVMPointerType(int_type(x, 32), 0),
                           ""));
      LLVMSetAlignment(store, 4);
   }
   LLVMBuildBr(x->bld, cont_bb);
   LLVMPositionBuilderAtEnd(x->bld, cont_bb);
}

static void
xlate_intrinsic(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_primitive_input:
      /* Mesh per-primitive FS inputs (capability tranche): the
       * native FS state maps a per-primitive input to
       * LP_INTERP_CONSTANT (lp_state_fs.c) and collect_io_leaf
       * records the same FLAT mode here, so the coefficient a0
       * words already carry the primitive's value in channel
       * order -- load_per_primitive_input is load_input. */
      xlate_load_input(x, instr);
      break;
   case nir_intrinsic_interp_deref_at_centroid:
      xlate_interp_deref_at_centroid(x, instr);
      break;
   case nir_intrinsic_interp_deref_at_sample:
      xlate_interp_deref_at_sample(x, instr);
      break;
   case nir_intrinsic_interp_deref_at_offset:
      xlate_interp_deref_at_offset(x, instr);
      break;
   case nir_intrinsic_load_per_vertex_input:
      xlate_load_per_vertex_input(x, instr);
      break;
   case nir_intrinsic_store_output:
      xlate_store_output(x, instr);
      break;
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output: {
      /* TCS per-vertex output store into the shared a2 array
       * at the named vertex row (usually the invocation's own
       * row, any row is address arithmetic); mesh per-vertex
       * and per-primitive stores into the a2 output array at
       * the named vertex/primitive row (the same array, as
       * native). */
      const bool per_prim =
         instr->intrinsic ==
            nir_intrinsic_store_per_primitive_output;
      if (per_prim ? x->stage != MESA_SHADER_MESH
                   : (x->stage != MESA_SHADER_TESS_CTRL &&
                      x->stage != MESA_SHADER_MESH)) {
         xlate_fail(x, per_prim
            ? "store_per_primitive_output outside mesh subset"
            : "store_per_vertex_output outside TCS/mesh subset");
         break;
      }
      LLVMValueRef vertex = tcs_vertex_index(x, instr, 1);
      if (vertex)
         xlate_record_store_output(x, instr, vertex);
      break;
   }
   case nir_intrinsic_load_per_vertex_output:
   case nir_intrinsic_load_per_primitive_output: {
      const bool per_prim =
         instr->intrinsic ==
            nir_intrinsic_load_per_primitive_output;
      if (per_prim ? x->stage != MESA_SHADER_MESH
                   : (x->stage != MESA_SHADER_TESS_CTRL &&
                      x->stage != MESA_SHADER_MESH)) {
         xlate_fail(x, per_prim
            ? "load_per_primitive_output outside mesh subset"
            : "load_per_vertex_output outside TCS/mesh subset");
         break;
      }
      LLVMValueRef vertex = tcs_vertex_index(x, instr, 0);
      if (vertex)
         xlate_record_load_output(x, instr, vertex);
      break;
   }
   case nir_intrinsic_set_vertex_and_primitive_count:
      xlate_mesh_set_count(x, instr);
      break;
   case nir_intrinsic_load_task_payload: {
      if (x->stage != MESA_SHADER_MESH &&
          x->stage != MESA_SHADER_TASK) {
         xlate_fail(x, "load_task_payload outside mesh/task subset");
         break;
      }
      LLVMValueRef addr = mesh_payload_addr(x, &instr->src[0]);
      if (addr)
         cs_load(x, instr, addr);
      break;
   }
   case nir_intrinsic_store_task_payload: {
      if (x->stage != MESA_SHADER_MESH &&
          x->stage != MESA_SHADER_TASK) {
         xlate_fail(x, "store_task_payload outside mesh/task subset");
         break;
      }
      LLVMValueRef addr = mesh_payload_addr(x, &instr->src[1]);
      if (addr)
         cs_store(x, instr, addr, 0);
      break;
   }
   case nir_intrinsic_task_payload_atomic:
   case nir_intrinsic_task_payload_atomic_swap: {
      if (x->stage != MESA_SHADER_MESH &&
          x->stage != MESA_SHADER_TASK) {
         xlate_fail(x, "task_payload_atomic outside mesh/task subset");
         break;
      }
      const bool is_swap =
         instr->intrinsic == nir_intrinsic_task_payload_atomic_swap;
      LLVMValueRef addr = mesh_payload_addr(x, &instr->src[0]);
      const bool is_float =
         atomic_op_is_float(nir_intrinsic_atomic_op(instr));
      /* (comparand, value) data src order, as shared_atomic. */
      LLVMValueRef val = def_comp_as(
         x, instr->src[is_swap ? 2 : 1].ssa, 0, is_float);
      LLVMValueRef cmp = NULL;
      if (is_swap)
         cmp = def_comp_as(x, instr->src[1].ssa, 0, is_float);
      if (!addr || !val || (is_swap && !cmp)) {
         xlate_fail(x, "task payload atomic operand missing");
         break;
      }
      LLVMValueRef old = emit_atomic_rmw(
         x, addr, val, cmp, nir_intrinsic_atomic_op(instr),
         instr->def.bit_size, is_float, is_swap);
      if (old)
         def_set(x, &instr->def, &old, 1, is_float);
      break;
   }
   case nir_intrinsic_launch_mesh_workgroups:
      xlate_task_launch(x, instr);
      break;
   case nir_intrinsic_load_output:
      xlate_load_output(x, instr);
      break;
   case nir_intrinsic_load_invocation_id: {
      /* gl_InvocationID in TCS: the lane is the invocation
       * (one warp per patch, lanes = output vertices), served
       * by the laneid CSR. In GS the invocation id is uniform
       * per call (the draw code runs one JIT call per GS
       * invocation over the same primitives), so it rides the
       * a3 state record's invocation word, shim-initialized
       * per launch. Other stages have no invocation id in
       * this model and decline by name. */
      if (x->stage == MESA_SHADER_GEOMETRY) {
         LLVMValueRef v = gs_state_load(
            x, LP_LGPU_GS_STATE_INVOCATION_W);
         def_set(x, &instr->def, &v, 1, false);
         break;
      }
      if (x->stage != MESA_SHADER_TESS_CTRL) {
         xlate_fail(x, "load_invocation_id outside TCS/GS subset");
         break;
      }
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_LANEID);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_emit_vertex:
      xlate_gs_emit_vertex(x, instr);
      break;
   case nir_intrinsic_end_primitive:
      xlate_gs_end_primitive(x, instr);
      break;
   case nir_intrinsic_load_workgroup_id:
      if (cs_stage(x))
         cs_sysval3(x, instr, LGPU_CSR_WGID_X);
      break;
   case nir_intrinsic_load_local_invocation_id:
      if (cs_stage(x))
         cs_sysval3(x, instr, LGPU_CSR_TID_X);
      break;
   case nir_intrinsic_load_num_workgroups:
      if (cs_stage(x))
         cs_sysval3(x, instr, LGPU_CSR_GRIDSIZE_X);
      break;
   case nir_intrinsic_load_workgroup_size:
      if (cs_stage(x))
         cs_sysval3(x, instr, LGPU_CSR_WGSIZE_X);
      break;
   case nir_intrinsic_load_vertex_id: {
      /* M3 (block-validation phase): the VS system value behind
       * gl_VertexIndex; the CSR provider (VS shim / SH block)
       * serves LGPU_CSR_VERTEXID per lane. Needed by shaders that
       * source their position from the vertex index alone (no
       * vertex elements), e.g. fullscreen-triangle VSes. */
      if (x->stage != MESA_SHADER_VERTEX) {
         xlate_fail(x, "load_vertex_id in non-VS stage");
         break;
      }
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_VERTEXID);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_global_invocation_id: {
      if (!cs_stage(x))
         break;
      LLVMTypeRef i32 = int_type(x, 32);
      LLVMValueRef comps[3];
      for (unsigned c = 0; c < 3; c++) {
         LLVMValueRef wg = emit_csrr(x, LGPU_CSR_WGID_X + c);
         LLVMValueRef ws = emit_csrr(x, LGPU_CSR_WGSIZE_X + c);
         LLVMValueRef tid = emit_csrr(x, LGPU_CSR_TID_X + c);
         comps[c] = LLVMBuildAdd(x->bld, LLVMBuildMul(x->bld, wg, ws, ""),
                                 tid, "");
      }
      def_set(x, &instr->def, comps, 3, false);
      break;
   }
   case nir_intrinsic_load_local_invocation_index: {
      if (!cs_stage(x))
         break;
      LLVMTypeRef i32 = int_type(x, 32);
      LLVMValueRef tx = emit_csrr(x, LGPU_CSR_TID_X);
      LLVMValueRef ty = emit_csrr(x, LGPU_CSR_TID_Y);
      LLVMValueRef tz = emit_csrr(x, LGPU_CSR_TID_Z);
      LLVMValueRef sx = emit_csrr(x, LGPU_CSR_WGSIZE_X);
      LLVMValueRef sy = emit_csrr(x, LGPU_CSR_WGSIZE_Y);
      LLVMValueRef idx = LLVMBuildAdd(
         x->bld, tx,
         LLVMBuildMul(x->bld, sx,
                      LLVMBuildAdd(x->bld, ty,
                                   LLVMBuildMul(x->bld, sy, tz, ""), ""),
                      ""), "");
      def_set(x, &instr->def, &idx, 1, false);
      break;
   }
   case nir_intrinsic_load_const_buf_base_addr_lvp: {
      /* Descriptor chains bottom out here at every admitted
       * stage; const bases live at the stage's param words
       * (FS 36 + idx; CS/VS/TES 32 + idx). */
      if (!lgpu_stage_admitted(x->stage)) {
         xlate_fail(x, "const buf base in unadmitted stage");
         break;
      }
      LLVMValueRef idx = def_comp_as(x, instr->src[0].ssa, 0, false);
      if (!idx) {
         xlate_fail(x, "const buf index missing");
         break;
      }
      LLVMValueRef w = LLVMBuildAdd(
         x->bld, idx,
         LLVMConstInt(int_type(x, 32), param_const_base_w(x),
                      false), "");
      LLVMValueRef base = param_word_dyn(x, w);
      /* The def is NIR's 64-bit address value: producers store
       * comps at the def's own width (def_comp_as returns them
       * raw), so the 32-bit GPU address is zero-extended into
       * the def; the memory consumers truncate it back. */
      LLVMValueRef base_w = instr->def.bit_size > 32
         ? LLVMBuildZExt(x->bld, base,
                         int_type(x, instr->def.bit_size), "")
         : base;
      def_set(x, &instr->def, &base_w, 1, false);
      break;
   }
   case nir_intrinsic_resolve_bvh_addr_lvp: {
      /* Identity: the instance bvh_ptr is already in GPU form, which
       * is the address space translated traversal dereferences. The
       * intrinsic exists for the native (declined) path, where
       * gallivm resolves the GPU form back to a host pointer. */
      LLVMValueRef v = def_comp_as(x, instr->src[0].ssa, 0, false);
      if (!v) {
         xlate_fail(x, "resolve_bvh_addr_lvp source missing");
         break;
      }
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_ubo: {
      /* llvmpipe carries the Vulkan push constants as UBO 0;
       * every admitted stage's shim publishes its constant
       * buffers' bases at its param const area.
       * cs_buffer_addr discriminates the index form from the
       * 64-bit base-address form (load_const_buf_base_addr_lvp);
       * xlate_load_ubo adds the robust check for accesses without
       * ACCESS_IN_BOUNDS. */
      if (!lgpu_stage_admitted(x->stage)) {
         xlate_fail(x, "load_ubo in unadmitted stage");
         break;
      }
      xlate_load_ubo(x, instr, param_const_base_w(x),
                     param_const_size_w(x));
      break;
   }
   case nir_intrinsic_load_ssbo_address: {
      /* Gallivm's visit_load_ssbo_address: the buffer's base
       * address as a 64-bit integer (ptrtoint of the base
       * pointer).  Here that is exactly the base VA
       * stage_ssbo_base materialises for load_ssbo (either
       * address form), zero-extended from the 32-bit GPU
       * address space. */
      if (!lgpu_stage_admitted(x->stage)) {
         xlate_fail(x, "load_ssbo_address in unadmitted stage");
         break;
      }
      LLVMValueRef base = stage_ssbo_base(x, instr, 0, NULL, NULL);
      if (base) {
         LLVMValueRef r = LLVMBuildZExt(
            x->bld, base, LLVMInt64TypeInContext(x->ctx), "");
         def_set(x, &instr->def, &r, 1, false);
      }
      break;
   }
   case nir_intrinsic_get_ssbo_size: {
      /* B-SIZE: gallivm's visit_get_ssbo_size returns the
       * ssbo_base_pointer size word itself -- the descriptor
       * record's num_elements, or the param-block size word in
       * the index form -- which is the bound the robust paths
       * already consume.  SSBO bounds are raw bytes, so
       * robust_limit at bit_size 8 is the identity.  A launch
       * that published no bound has no truthful size: decline. */
      if (!lgpu_stage_admitted(x->stage)) {
         xlate_fail(x, "get_ssbo_size in unadmitted stage");
         break;
      }
      LLVMValueRef bound = NULL;
      (void)stage_ssbo_base(x, instr, 0, &bound, NULL);
      if (x->fail)
         break;
      if (!bound) {
         xlate_fail(x, "get_ssbo_size: no bound published");
         break;
      }
      LLVMValueRef r = robust_limit(x, bound, 8, true);
      def_set(x, &instr->def, &r, 1, false);
      break;
   }
   case nir_intrinsic_load_ssbo: {
      if (!lgpu_stage_admitted(x->stage)) {
         xlate_fail(x, "load_ssbo in unadmitted stage");
         break;
      }
      xlate_load_ssbo(x, instr);
      break;
   }
   case nir_intrinsic_store_ssbo: {
      if (!lgpu_stage_admitted(x->stage)) {
         xlate_fail(x, "store_ssbo in unadmitted stage");
         break;
      }
      xlate_store_ssbo(x, instr);
      break;
   }
   case nir_intrinsic_load_shared: {
      if (!shared_stage(x))
         break;
      LLVMValueRef off = cs_offset(x, &instr->src[0]);
      if (off) {
         LLVMValueRef addr = LLVMBuildAdd(
            x->bld, off,
            LLVMConstInt(int_type(x, 32),
                         (uint32_t)LGPU_SLM_APERTURE_BASE +
                            nir_intrinsic_base(instr),
                         false), "");
         cs_load(x, instr, addr);
      }
      break;
   }
   case nir_intrinsic_store_shared: {
      if (!shared_stage(x))
         break;
      LLVMValueRef off = cs_offset(x, &instr->src[1]);
      if (off) {
         LLVMValueRef addr = LLVMBuildAdd(
            x->bld, off,
            LLVMConstInt(int_type(x, 32),
                         (uint32_t)LGPU_SLM_APERTURE_BASE +
                            nir_intrinsic_base(instr),
                         false), "");
         cs_store(x, instr, addr, 0);
      }
      break;
   }
   case nir_intrinsic_load_scratch: {
      /* Scratch is a per-lane frame alloca (scratch_addr); the
       * TES/TCS/GS shims provision the same stack arena as VS/CS,
       * so they admit it beside CS. FS/VS keep declining (no
       * population prices widening them here). */
      if (!x_stage_workgroup(x) &&
          x->stage != MESA_SHADER_TESS_EVAL &&
          x->stage != MESA_SHADER_TESS_CTRL &&
          x->stage != MESA_SHADER_GEOMETRY) {
         xlate_fail(x, "scratch outside workgroup/TES/TCS/GS subset");
         break;
      }
      LLVMValueRef addr = scratch_addr(x, &instr->src[0]);
      if (addr)
         cs_load(x, instr, addr);
      break;
   }
   case nir_intrinsic_store_scratch: {
      if (!x_stage_workgroup(x) &&
          x->stage != MESA_SHADER_TESS_EVAL &&
          x->stage != MESA_SHADER_TESS_CTRL &&
          x->stage != MESA_SHADER_GEOMETRY) {
         xlate_fail(x, "scratch outside workgroup/TES/TCS/GS subset");
         break;
      }
      LLVMValueRef addr = scratch_addr(x, &instr->src[1]);
      if (addr)
         cs_store(x, instr, addr, 0);
      break;
   }
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant: {
      /* load_global_constant (descriptor_heap admission): the
       * index/address fetch from a push BDA or shader-record
       * address; the address is GPU-form while the sim is
       * enabled and cs_load truncates it to the GPU space,
       * exactly the load_global form. */
      if (!cs_fs_vs_stage(x))
         break;
      note_global_addr(x, instr->src[0].ssa);
      LLVMValueRef addr = def_comp_as(x, instr->src[0].ssa, 0, false);
      if (!addr) {
         xlate_fail(x, "global address missing");
         break;
      }
      cs_load(x, instr, addr);
      if (access_atomic(instr))
         emit_fence(x, LGPU_FENCE_ACQ_FUNCT7, LGPU_FENCE_SCOPE_SYS);
      break;
   }
   case nir_intrinsic_store_global: {
      if (!cs_fs_vs_stage(x))
         break;
      note_global_addr(x, instr->src[1].ssa);
      LLVMValueRef addr = def_comp_as(x, instr->src[1].ssa, 0, false);
      if (!addr) {
         xlate_fail(x, "global address missing");
         break;
      }
      if (access_atomic(instr))
         emit_fence(x, LGPU_FENCE_REL_FUNCT7, LGPU_FENCE_SCOPE_SYS);
      cs_store(x, instr, addr, 0);
      break;
   }
   case nir_intrinsic_barrier: {
      if (!cs_fs_vs_stage(x))
         break;
      /* Mesa 26.3.1 folds memory barriers into this intrinsic: a
       * nonzero memory-semantics index adds the fence half (the
       * bar.wg itself is already an arrival + .wg acqrel fence).
       * M5: the bar.wg half is emitted ONLY for a workgroup
       * execution scope — the BVH build kernels also emit this
       * intrinsic with execution_scope NONE (OpMemoryBarrier),
       * where an arrival would corrupt the generation count.
       * Entrants L3: FS/VS admit the fence half only (no arrival
       * exists outside a workgroup); before this the intrinsic
       * declined the whole shader at those stages, dropping the
       * ordering a retained memory barrier names. */
      if (nir_intrinsic_memory_semantics(instr) != 0) {
         const unsigned scope = nir_intrinsic_memory_scope(instr);
         emit_fence(x, LGPU_FENCE_ACQREL_FUNCT7,
                    scope == SCOPE_WORKGROUP ? LGPU_FENCE_SCOPE_WG
                                             : LGPU_FENCE_SCOPE_GPU);
      }
      if ((x_stage_workgroup(x) ||
           x->stage == MESA_SHADER_TESS_CTRL) &&
          nir_intrinsic_execution_scope(instr) == SCOPE_WORKGROUP)
         /* At TCS the warp is the whole patch: bar.wg suspends
          * and the single-warp run resumes it immediately, which
          * is the complete arrival -- every invocation is a lane
          * of this warp and lockstep execution has already made
          * every pre-barrier store visible. A subgroup-scope
          * barrier needs no arrival in this model for the same
          * lockstep reason; its fence half above still emits. */
         emit_barwg(x);
      break;
   }
   case nir_intrinsic_decl_reg: {
      /* Scalar registers were lowered to SSA on the clone; only
       * array registers (geometry recorded in cf_prepass) remain,
       * and they need no code here — accesses go to the frame
       * array. */
      if (!x->regs || instr->def.index >= LGPU_MAX_DEFS ||
          !x->regs[instr->def.index].present)
         xlate_fail(x, "decl_reg outside M5 array subset");
      break;
   }
   case nir_intrinsic_load_reg:
   case nir_intrinsic_load_reg_indirect: {
      if (nir_intrinsic_legacy_fabs(instr) || nir_intrinsic_legacy_fneg(instr)) {
         xlate_fail(x, "load_reg legacy modifiers outside subset");
         break;
      }
      nir_def *decl = instr->src[0].ssa;
      if (!x->regs || decl->index >= LGPU_MAX_DEFS ||
          !x->regs[decl->index].present || !x->regs[decl->index].base) {
         xlate_fail(x, "load_reg of unknown register");
         break;
      }
      struct lgpu_reg *r = &x->regs[decl->index];
      LLVMValueRef idx = LLVMConstInt(LLVMInt64TypeInContext(x->ctx),
                                      nir_intrinsic_base(instr), false);
      if (instr->intrinsic == nir_intrinsic_load_reg_indirect) {
         LLVMValueRef dyn = def_comp_as(x, instr->src[1].ssa, 0, false);
         if (!dyn) { xlate_fail(x, "load_reg index missing"); break; }
         idx = LLVMBuildAdd(x->bld, idx,
                            LLVMBuildZExt(x->bld, dyn,
                                          LLVMInt64TypeInContext(x->ctx),
                                          ""), "");
      }
      LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < instr->def.num_components; c++) {
         LLVMValueRef slot = LLVMBuildAdd(
            x->bld, LLVMBuildMul(x->bld, idx,
                                 LLVMConstInt(LLVMInt64TypeInContext(x->ctx),
                                              r->comps, false), ""),
            LLVMConstInt(LLVMInt64TypeInContext(x->ctx), c, false), "");
         LLVMValueRef gep = LLVMBuildGEP2(
            x->bld, LLVMInt64TypeInContext(x->ctx), r->base, &slot, 1, "");
         LLVMValueRef bits = LLVMBuildLoad2(
            x->bld, LLVMInt64TypeInContext(x->ctx), gep, "");
         /* A bool register reloads as a clean i32 0/1, matching
          * every other bool producer (an i1 def makes same-block
          * consumers build mixed-width IR). */
         comps[c] = r->bit_size == 64
                       ? bits
                       : LLVMBuildTrunc(
                            x->bld, bits,
                            int_type(x, r->bit_size == 1
                                           ? 32 : r->bit_size), "");
         if (r->bit_size == 1)
            comps[c] = LLVMBuildAnd(
               x->bld, comps[c],
               LLVMConstInt(int_type(x, 32), 1, false), "");
      }
      def_set(x, &instr->def, comps, instr->def.num_components, false);
      break;
   }
   case nir_intrinsic_store_reg:
   case nir_intrinsic_store_reg_indirect: {
      const bool indirect =
         instr->intrinsic == nir_intrinsic_store_reg_indirect;
      nir_def *decl = instr->src[1].ssa;
      if (!x->regs || decl->index >= LGPU_MAX_DEFS ||
          !x->regs[decl->index].present || !x->regs[decl->index].base) {
         xlate_fail(x, "store_reg of unknown register");
         break;
      }
      struct lgpu_reg *r = &x->regs[decl->index];
      LLVMValueRef idx = LLVMConstInt(LLVMInt64TypeInContext(x->ctx),
                                      nir_intrinsic_base(instr), false);
      if (indirect) {
         LLVMValueRef dyn = def_comp_as(x, instr->src[2].ssa, 0, false);
         if (!dyn) { xlate_fail(x, "store_reg index missing"); break; }
         idx = LLVMBuildAdd(x->bld, idx,
                            LLVMBuildZExt(x->bld, dyn,
                                          LLVMInt64TypeInContext(x->ctx),
                                          ""), "");
      }
      const unsigned wrmask = nir_intrinsic_write_mask(instr);
      for (unsigned c = 0; c < NIR_MAX_VEC_COMPONENTS; c++) {
         if (!(wrmask & (1u << c)))
            continue;
         LLVMValueRef bits = def_comp_bits(x, instr->src[0].ssa, c);
         if (!bits) { xlate_fail(x, "store_reg value missing"); break; }
         LLVMValueRef slot = LLVMBuildAdd(
            x->bld, LLVMBuildMul(x->bld, idx,
                                 LLVMConstInt(LLVMInt64TypeInContext(x->ctx),
                                              r->comps, false), ""),
            LLVMConstInt(LLVMInt64TypeInContext(x->ctx), c, false), "");
         LLVMValueRef gep = LLVMBuildGEP2(
            x->bld, LLVMInt64TypeInContext(x->ctx), r->base, &slot, 1, "");
         LLVMBuildStore(x->bld, bits, gep);
      }
      break;
   }
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap: {
      if (!lgpu_stage_admitted(x->stage)) {
         xlate_fail(x, "ssbo atomic in unadmitted stage");
         break;
      }
      const bool is_swap =
         instr->intrinsic == nir_intrinsic_ssbo_atomic_swap;
      const bool robust =
         !(nir_intrinsic_access(instr) & ACCESS_IN_BOUNDS);
      LLVMValueRef bound = NULL;
      LLVMValueRef base = stage_ssbo_base(x, instr, 0,
                                          robust ? &bound : NULL, NULL);
      LLVMValueRef off = cs_offset(x, &instr->src[1]);
      const bool is_float =
         atomic_op_is_float(nir_intrinsic_atomic_op(instr));
      /* NIR atomic_swap data srcs are ordered (comparand, value):
       * the comparand is the first data src, the new value the
       * second (nir_lower_atomics' reference CAS loop passes
       * before/expected in that order, and the ssbo remap in
       * nir_lower_atomics_to_ssbo preserves it). Reading them as
       * (value, comparand) inverts every compare-exchange. */
      LLVMValueRef val = def_comp_as(x, instr->src[is_swap ? 3 : 2].ssa, 0, is_float);
      LLVMValueRef cmp = NULL;
      if (is_swap)
         cmp = def_comp_as(x, instr->src[2].ssa, 0, is_float);
      if (!base || !off || !val || (is_swap && !cmp)) {
         xlate_fail(x, "ssbo atomic operand missing");
         break;
      }
      LLVMValueRef addr = LLVMBuildAdd(x->bld, base, off, "");
      LLVMValueRef old;
      if (!robust) {
         old = emit_atomic_rmw(x, addr, val, cmp,
                               nir_intrinsic_atomic_op(instr),
                               instr->def.bit_size, is_float, is_swap);
      } else if (!bound) {
         xlate_fail(x, "robust ssbo atomic: no bound published");
         break;
      } else {
         old = emit_atomic_guarded(
            x, addr, off,
            robust_limit(x, bound, instr->def.bit_size, true),
            instr->def.bit_size, val, cmp,
            nir_intrinsic_atomic_op(instr), is_float, is_swap);
      }
      if (old)
         def_set(x, &instr->def, &old, 1, is_float);
      break;
   }
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap: {
      if (!shared_stage(x))
         break;
      const bool is_swap =
         instr->intrinsic == nir_intrinsic_shared_atomic_swap;
      LLVMValueRef off = cs_offset(x, &instr->src[0]);
      const bool is_float =
         atomic_op_is_float(nir_intrinsic_atomic_op(instr));
      /* (comparand, value) data src order: see ssbo_atomic above. */
      LLVMValueRef val = def_comp_as(x, instr->src[is_swap ? 2 : 1].ssa, 0, is_float);
      LLVMValueRef cmp = NULL;
      if (is_swap)
         cmp = def_comp_as(x, instr->src[1].ssa, 0, is_float);
      if (!off || !val || (is_swap && !cmp)) {
         xlate_fail(x, "shared atomic operand missing");
         break;
      }
      LLVMValueRef addr = LLVMBuildAdd(
         x->bld, off,
         LLVMConstInt(int_type(x, 32),
                      (uint32_t)LGPU_SLM_APERTURE_BASE +
                         nir_intrinsic_base(instr),
                      false), "");
      LLVMValueRef old = emit_atomic_rmw(
         x, addr, val, cmp, nir_intrinsic_atomic_op(instr),
         instr->def.bit_size, is_float, is_swap);
      if (old)
         def_set(x, &instr->def, &old, 1, is_float);
      break;
   }
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap: {
      if (!cs_fs_vs_stage(x))
         break;
      const bool is_swap =
         instr->intrinsic == nir_intrinsic_global_atomic_swap;
      const bool is_float =
         atomic_op_is_float(nir_intrinsic_atomic_op(instr));
      note_global_addr(x, instr->src[0].ssa);
      LLVMValueRef addr = def_comp_as(x, instr->src[0].ssa, 0, false);
      /* (comparand, value) data src order: see ssbo_atomic above. */
      LLVMValueRef val = def_comp_as(x, instr->src[is_swap ? 2 : 1].ssa, 0, is_float);
      LLVMValueRef cmp = NULL;
      if (is_swap)
         cmp = def_comp_as(x, instr->src[1].ssa, 0, is_float);
      if (!addr || !val || (is_swap && !cmp)) {
         xlate_fail(x, "global_atomic operand missing");
         break;
      }
      LLVMValueRef old = emit_atomic_rmw(
         x, addr, val, cmp, nir_intrinsic_atomic_op(instr),
         instr->def.bit_size, is_float, is_swap);
      if (old)
         def_set(x, &instr->def, &old, 1, is_float);
      break;
   }
   case nir_intrinsic_load_subgroup_invocation: {
      if (patch_subgroup_decline(x))
         break;
      LLVMValueRef lane = emit_csrr(x, LGPU_CSR_LANEID);
      LLVMValueRef v = LLVMBuildAnd(
         x->bld, LLVMBuildTrunc(x->bld, lane, int_type(x, 32), ""),
         LLVMConstInt(int_type(x, 32), 7, false), "");
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_subgroup_id: {
      /* gl_SubgroupID: the subgroup's index within the workgroup.
       * Subgroups are 8 consecutive lanes, so the id is the lane's
       * workgroup-wide lane index / 8, derived from the WARPID /
       * LANEID CSRs.  Deriving it from the linearized tid index
       * instead would break under DerivativeGroupQuadsKHR, where
       * the CS shim permutes the lane<->tid correspondence (the
       * subgroup must stay constant over a derivative quad, and
       * lavapipe's cooperative-matrix lowering expects the
       * per-subgroup tile index in lane order); the two agree
       * whenever the permutation is off. */
      if (!cs_stage(x))
         break;
      LLVMTypeRef i32 = int_type(x, 32);
      LLVMValueRef warp = emit_csrr(x, LGPU_CSR_WARPID);
      LLVMValueRef lane = emit_csrr(x, LGPU_CSR_LANEID);
      LLVMValueRef idx = LLVMBuildAdd(
         x->bld,
         LLVMBuildShl(x->bld, warp, LLVMConstInt(i32, 5, false), ""),
         lane, "");
      LLVMValueRef v = LLVMBuildLShr(
         x->bld, idx, LLVMConstInt(i32, 3, false), "");
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_subgroup_size: {
      if (patch_subgroup_decline(x))
         break;
      /* Pipelines are created with requiredSubgroupSize = 8 (the
       * BVH build's spec constant); the ISA subgroup ops below
       * implement exactly that size. */
      LLVMValueRef v = LLVMConstInt(int_type(x, 32), 8, false);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_num_subgroups: {
      /* Native CS sets num_subgroups to the workgroup's subgroup
       * loop count, ceil(invocations / subgroup size)
       * (lp_state_cs.c); derive it from the workgroup-size CSRs
       * at the ISA subgroup size 8.  Other stages have no such
       * count in this model: decline by name. */
      if (!x_stage_workgroup(x)) {
         xlate_fail(x, "load_num_subgroups in non-workgroup stage");
         break;
      }
      LLVMTypeRef i32 = int_type(x, 32);
      LLVMValueRef n = LLVMBuildMul(
         x->bld,
         LLVMBuildMul(x->bld, emit_csrr(x, LGPU_CSR_WGSIZE_X),
                      emit_csrr(x, LGPU_CSR_WGSIZE_Y), ""),
         emit_csrr(x, LGPU_CSR_WGSIZE_Z), "");
      LLVMValueRef v = LLVMBuildLShr(
         x->bld,
         LLVMBuildAdd(x->bld, n, LLVMConstInt(i32, 7, false), ""),
         LLVMConstInt(i32, 3, false), "");
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_elect: {
      if (patch_subgroup_decline(x))
         break;
      /* Gallivm elects the first group-mask lane; a helper or
       * non-participant subgroup lane 0 must not elect (and a
       * divergent region's first participant must). */
      LLVMValueRef lane = emit_csrr(x, LGPU_CSR_LANEID);
      LLVMValueRef rel;
      LLVMValueRef first_lane = first_participant_lane(
         x, emit_groupmask(x), lane, &rel);
      if (x->fail) break;
      LLVMValueRef first = LLVMBuildAnd(
         x->bld,
         LLVMBuildICmp(x->bld, LLVMIntEQ, lane, first_lane, ""),
         LLVMBuildICmp(x->bld, LLVMIntNE, rel,
                       LLVMConstInt(int_type(x, 32), 0, false), ""),
         "");
      LLVMValueRef v = LLVMBuildZExt(x->bld, first, int_type(x, 32), "");
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_ballot: {
      if (patch_subgroup_decline(x))
         break;
      LLVMValueRef pred = def_comp_as(x, instr->src[0].ssa, 0, false);
      if (!pred) { xlate_fail(x, "ballot predicate missing"); break; }
      if (LLVMGetIntTypeWidth(LLVMTypeOf(pred)) < 32)
         pred = LLVMBuildZExt(x->bld, pred, int_type(x, 32), "");
      LLVMValueRef mask = emit_ballot(x, pred);
      /* Warp-absolute bits -> subgroup-relative: shift down by
       * the subgroup base lane and keep 8 bits. */
      LLVMValueRef lane = emit_csrr(x, LGPU_CSR_LANEID);
      LLVMValueRef base = LLVMBuildAnd(
         x->bld, LLVMBuildTrunc(x->bld, lane, int_type(x, 32), ""),
         LLVMConstInt(int_type(x, 32), ~7u, false), "");
      LLVMValueRef rel = LLVMBuildAnd(
         x->bld,
         LLVMBuildLShr(x->bld,
                       mask,
                       base, ""),
         LLVMConstInt(int_type(x, 32), 0xFF, false), "");
      LLVMValueRef v = instr->def.bit_size == 64
                          ? LLVMBuildZExt(x->bld, rel,
                                          LLVMInt64TypeInContext(x->ctx), "")
                          : rel;
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_helper_invocation: {
      /* FS stage state from the shim's CSR file: FACING is the
       * draw's front-face flag, HELPER the lane's born-dead
       * (outside-coverage) flag; both surface as booleans. */
      const uint32_t csr =
         instr->intrinsic == nir_intrinsic_load_front_face
            ? LGPU_CSR_FACING : LGPU_CSR_HELPER;
      LLVMValueRef v = emit_csrr(x, csr);
      LLVMValueRef b = LLVMBuildICmp(
         x->bld, LLVMIntNE, v, LLVMConstInt(int_type(x, 32), 0, false), "");
      LLVMValueRef vi = LLVMBuildZExt(x->bld, b, int_type(x, 32), "");
      def_set(x, &instr->def, &vi, 1, false);
      break;
   }
   case nir_intrinsic_load_sample_id: {
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_SAMPLEID);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_sample_mask_in: {
      /* gl_SampleMaskIn: the lane's pixel coverage bitmask,
       * computed by the FS shim at launch from the same per-sample
       * coverage the centroid offsets use and served through the
       * SAMPLEMASKIN CSR (native: system_values.sample_mask_in --
       * bit s set iff the rasterizer's coverage covers sample s
       * of this pixel; 1 for a covered pixel when not
       * multisampled). */
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_SAMPLEMASKIN);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_sample_pos: {
      /* gl_SamplePosition: the variant's resolved sample-position
       * table (published by the install sites through
       * lp_lgpu_translate_set_fs_sample_pos) indexed by the
       * launch's SAMPLEID -- a select chain over at most 16
       * entries per component.  Every table entry is a multiple
       * of 1/16, exact as an f32 immediate. */
      LLVMValueRef sid = emit_csrr(x, LGPU_CSR_SAMPLEID);
      LLVMValueRef comps[2];
      comps[0] = emit_sample_pos_comp(x, sid, 0);
      comps[1] = emit_sample_pos_comp(x, sid, 1);
      def_set(x, &instr->def, comps, 2, true);
      break;
   }
   case nir_intrinsic_shader_clock: {
      /* clockARB / OpReadClockKHR: the native arm returns
       * os_time_get_nano() -- the host CLOCK_MONOTONIC in
       * nanoseconds (lp_bld_init.c maps the JIT get_time_hook to
       * it) -- split lo/hi into the def's two 32-bit components,
       * exactly gallivm's emit_clock.  The sim's truthful source
       * is the same call, served live by the shims' csr_read
       * through the CLOCK_LO / CLOCK_HI CSRs.  Lo is read first,
       * then hi: the pair is monotonic even if a 2^32 ns carry
       * lands between the two reads (the later hi can only be
       * the earlier hi or one more, and a larger hi dominates
       * any lo the reader assembles). */
      LLVMValueRef comps[2];
      comps[0] = emit_csrr(x, LGPU_CSR_CLOCK_LO);
      comps[1] = emit_csrr(x, LGPU_CSR_CLOCK_HI);
      def_set(x, &instr->def, comps, 2, false);
      break;
   }
   case nir_intrinsic_load_instance_id: {
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_INSTANCEID);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_base_instance: {
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_BASEINSTANCE);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_draw_id: {
      /* gl_DrawID (Landing 2): the draw's index within the
       * multi-draw, served by the VS shim through the DRAWID
       * CSR from the draw_id its jit_func already receives
       * (native consumes the same argument as
       * system_values.draw_id).  Mesh (landing 4) joins: the
       * CS-family shim receives the mesh draw's index the same
       * way (llvmpipe_draw_mesh_tasks job_info.draw_id) and
       * serves the same CSR; task (landing 5) joins on the
       * same job_info. Other stages keep declining by name
       * rather than reading an unserved CSR. */
      if (x->stage != MESA_SHADER_VERTEX &&
          x->stage != MESA_SHADER_MESH &&
          x->stage != MESA_SHADER_TASK) {
         xlate_fail(x, "load_draw_id in non-VS/mesh/task stage");
         break;
      }
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_DRAWID);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_first_vertex: {
      /* gl_FirstVertex / DrawParameters base vertex (capability
       * tranche, DGC check_draw_params): the VS shim serves the
       * draw's vertex_id_offset through FIRSTVERTEX, the same
       * argument native consumes as system_values.firstvertex
       * (draw_llvm.c).  VS-only like load_draw_id. */
      if (x->stage != MESA_SHADER_VERTEX) {
         xlate_fail(x, "load_first_vertex in non-VS stage");
         break;
      }
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_FIRSTVERTEX);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_view_index: {
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_VIEWINDEX);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_tess_coord:
   case nir_intrinsic_load_tess_coord_xy: {
      /* gl_TessCoord: per-lane domain-point coordinates, served
       * by the TES shim through the TESSCOORD CSRs as f32 bit
       * patterns (z = 1-u-v for triangle domains, else 0 -- the
       * shim applies the native generate_tes rule). */
      if (x->stage != MESA_SHADER_TESS_EVAL) {
         xlate_fail(x, "load_tess_coord outside TES subset");
         break;
      }
      LLVMValueRef comps[3];
      const unsigned n = instr->def.num_components;
      for (unsigned c = 0; c < n && c < 3; c++)
         comps[c] = LLVMBuildBitCast(
            x->bld, emit_csrr(x, LGPU_CSR_TESSCOORD_X + c),
            f32_type(x), "");
      def_set(x, &instr->def, comps, n, true);
      break;
   }
   case nir_intrinsic_load_tess_level_outer:
   case nir_intrinsic_load_tess_level_inner:
   case nir_intrinsic_load_tess_level_outer_default:
   case nir_intrinsic_load_tess_level_inner_default: {
      /* gl_TessLevelOuter/Inner in TES: the levels the host
       * tessellator consumed for this patch, published by the
       * TES shim in the param tail (words 484..489). The
       * _default forms read the same words at TES: when no TCS
       * wrote levels the published factors are the draw
       * defaults, which is exactly what both forms mean here.
       * At TCS the levels are patch output slots the shader
       * stores (and reads back through load_output), not this
       * intrinsic; the _default form names the draw defaults,
       * which the TCS jit signature does not carry, so the TCS
       * gate refuses the shape and this declines by name. */
      if (x->stage != MESA_SHADER_TESS_EVAL) {
         xlate_fail(x, "load_tess_level outside TES subset");
         break;
      }
      const bool inner =
         instr->intrinsic == nir_intrinsic_load_tess_level_inner ||
         instr->intrinsic == nir_intrinsic_load_tess_level_inner_default;
      const unsigned word = LGPU_PARAM_TES_TESS_LEVEL_W + (inner ? 4 : 0);
      LLVMValueRef comps[4];
      const unsigned n = instr->def.num_components;
      for (unsigned c = 0; c < n && c < 4; c++)
         comps[c] = LLVMBuildBitCast(
            x->bld, param_handle(x, word + c), f32_type(x), "");
      def_set(x, &instr->def, comps, n, true);
      break;
   }
   case nir_intrinsic_load_patch_vertices_in: {
      if (!lgpu_stage_patch(x->stage)) {
         xlate_fail(x, "load_patch_vertices_in outside patch subset");
         break;
      }
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_PATCHVERTICESIN);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_load_primitive_id: {
      /* gl_PrimitiveID at the patch stages (the patch id) and
       * at GS (the input primitive's id, per lane): served by
       * the TES/TCS/GS shims through PRIMID. FS primid carriage
       * is its own population and keeps its current behavior
       * rather than changing under these landings. */
      if (!lgpu_stage_patch(x->stage) &&
          x->stage != MESA_SHADER_GEOMETRY) {
         xlate_fail(x, "load_primitive_id outside patch/GS subset");
         break;
      }
      LLVMValueRef v = emit_csrr(x, LGPU_CSR_PRIMID);
      def_set(x, &instr->def, &v, 1, false);
      break;
   }
   case nir_intrinsic_demote: {
      /* Demote = become a helper invocation; the interpreter's
       * kill word is exactly that (side effects stop, data flow
       * continues, the lane counts as helper for derivatives).
       * Fragment-only: at TES a kill would suppress the domain
       * point's output stores, which is not demote semantics. */
      if (x->stage != MESA_SHADER_FRAGMENT) {
         xlate_fail(x, "demote in non-FS stage");
         break;
      }
      emit_kill(x);
      break;
   }
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock: {
      /* Fragment-shader interlock (capability tranche): no-op,
       * by the same serialization argument native gallivm uses
       * (lp_bld_nir_soa.c): llvmpipe rasterizes in bins/tiles
       * handled one thread at a time, stamps within a bin run
       * sequentially, and the LGPU FS shim is substituted for
       * the JIT frag func on that same rasterizer thread -- one
       * 16-lane stamp per warp, run synchronously to completion
       * before the next stamp, MSAA per-sample iterations
       * sequential inside the shim.  Lanes of a stamp are
       * distinct pixels and per-sample iterations separate the
       * samples of a pixel, so two invocations the interlock
       * must mutually exclude (same pixel, same sample, or
       * rasterization order for the ordered forms) are never
       * concurrent in the sim either; the critical section
       * executes atomically with respect to every invocation it
       * must exclude.  Same-address accesses from different
       * pixels remain racy, as the spec allows.  REVISIT if FS
       * execution ever parallelizes across bins/stamps or
       * batches stamps into concurrent warps: this no-op then
       * becomes unsound.  Shading-rate interlock stays
       * unadvertised (fragmentShaderShadingRateInterlock=false),
       * so no VRS-rate invocation shape reaches here. */
      if (x->stage != MESA_SHADER_FRAGMENT) {
         xlate_fail(x, "invocation interlock in non-FS stage");
         break;
      }
      break;
   }
   case nir_intrinsic_demote_if:
      /* Unreachable: lgpu_lower_demote_if rewrites every
       * demote_if into if + demote on the clone before the walk.
       * Decline rather than improvise a branch the divergence
       * machinery cannot reconverge (see the pass comment). */
      xlate_fail(x, "demote_if survived lowering");
      break;
   case nir_intrinsic_shuffle:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_xor: {
      if (patch_subgroup_decline(x))
         break;
      const bool is_float =
         instr->src[0].ssa->index < LGPU_MAX_DEFS &&
         x->defs[instr->src[0].ssa->index].valid &&
         x->defs[instr->src[0].ssa->index].is_float;
      LLVMValueRef val = def_comp_as(x, instr->src[0].ssa, 0, is_float);
      LLVMValueRef sel =
         instr->intrinsic == nir_intrinsic_read_first_invocation
            ? NULL
            : def_comp_as(x, instr->src[1].ssa, 0, false);
      if (!val || (instr->intrinsic !=
                      nir_intrinsic_read_first_invocation && !sel)) {
         xlate_fail(x, "shuffle operand missing");
         break;
      }
      LLVMValueRef lane = emit_csrr(x, LGPU_CSR_LANEID);
      LLVMValueRef abs_lane;
      switch (instr->intrinsic) {
      case nir_intrinsic_read_first_invocation: {
         /* Step-cost bound (handle-chain admission, 2026-12-24):
          * the non-uniform-access lowering wraps the access in
          * its own RFI loop (depth 1, admitted); a user loop
          * around that (depth >= 2) is the descriptor_indexing
          * in_loop shape -- a frame-sized trip count executed
          * per FS stamp in the interpreter, minutes per case
          * against a native-fallback Pass.  Decline it exactly
          * in FS; CS/VS invocation counts bound the same shape
          * to seconds and keep executing. */
         if (x->stage == MESA_SHADER_FRAGMENT &&
             x->loop_depth >= 2) {
            xlate_fail(x, "read_first_invocation in nested loop "
                          "outside subset");
            abs_lane = lane;
            break;
         }
         /* The first participant lane of the subgroup, from the
          * groupmask: helper lanes, partial-subgroup lanes and
          * lanes outside the divergent region are not
          * participants, exactly as gallivm's
          * first_active_invocation excludes them (mask_vec, not
          * the helper-inclusive mask): a helper's index value
          * must not become the value every real lane compares
          * against in the non-uniform-access loop.  An
          * all-non-participant subgroup yields the subgroup
          * base lane, gallivm's any_active=false outcome. */
         abs_lane = first_participant_lane(x, emit_groupmask(x),
                                           lane, NULL);
         if (x->fail) break;
         break;
      }
      case nir_intrinsic_shuffle:
      case nir_intrinsic_read_invocation: {
         /* read_invocation is the same subgroup-relative lane
          * select as shuffle (id is an invocation index within
          * the subgroup).  The id is confined to the subgroup
          * (sel & 7): NIR subgroup ops are defined only within
          * the subgroup, and lavapipe's cooperative-matrix
          * lowering emits ids up to lane+4 whose wrapped target
          * is the intended lane (its row-reduce butterfly); an
          * unmasked id would read the NEXT subgroup's lane,
          * which no semantics permits.  In-range ids are
          * unaffected. */
         LLVMValueRef base = LLVMBuildAnd(
            x->bld, lane, LLVMConstInt(int_type(x, 32), ~7u, false), "");
         LLVMValueRef rel = LLVMBuildAnd(
            x->bld, sel, LLVMConstInt(int_type(x, 32), 7, false), "");
         abs_lane = LLVMBuildAdd(x->bld, base, rel, "");
         break;
      }
      case nir_intrinsic_shuffle_down:
         abs_lane = LLVMBuildAdd(x->bld, lane, sel, "");
         break;
      case nir_intrinsic_shuffle_up:
         abs_lane = LLVMBuildSub(x->bld, lane, sel, "");
         break;
      default: /* shuffle_xor */
         abs_lane = LLVMBuildXor(x->bld, lane, sel, "");
         break;
      }
      LLVMValueRef r;
      if (instr->def.bit_size == 64) {
         /* A 64-bit value shuffles as two 32-bit halves with the
          * same source lane (shfl is a pure lane select, so the
          * split is exact); float64 rides the same path on its
          * bit pattern. */
         LLVMValueRef bits = def_comp_bits(x, instr->src[0].ssa, 0);
         if (!bits) { xlate_fail(x, "shuffle operand missing"); break; }
         LLVMTypeRef i64t = LLVMInt64TypeInContext(x->ctx);
         LLVMValueRef lo = LLVMBuildTrunc(x->bld, bits,
                                          int_type(x, 32), "");
         LLVMValueRef hi = LLVMBuildTrunc(
            x->bld, LLVMBuildLShr(x->bld, bits,
                                  LLVMConstInt(i64t, 32, false), ""),
            int_type(x, 32), "");
         LLVMValueRef rlo = emit_shfl_idx(x, lo, abs_lane);
         LLVMValueRef rhi = emit_shfl_idx(x, hi, abs_lane);
         r = LLVMBuildOr(
            x->bld, LLVMBuildZExt(x->bld, rlo, i64t, ""),
            LLVMBuildShl(x->bld, LLVMBuildZExt(x->bld, rhi, i64t, ""),
                         LLVMConstInt(i64t, 32, false), ""), "");
         if (is_float)
            r = LLVMBuildBitCast(x->bld, r,
                                 LLVMDoubleTypeInContext(x->ctx), "");
      } else if (is_float) {
         LLVMValueRef bits = LLVMBuildBitCast(x->bld, val,
                                              int_type(x, 32), "");
         r = emit_shfl_idx(x, bits, abs_lane);
         r = LLVMBuildBitCast(x->bld, r, f32_type(x), "");
      } else {
         LLVMValueRef v32 = val;
         if (LLVMGetIntTypeWidth(LLVMTypeOf(val)) < 32)
            v32 = LLVMBuildZExt(x->bld, val, int_type(x, 32), "");
         r = emit_shfl_idx(x, v32, abs_lane);
         if (instr->def.bit_size == 1) {
            /* Bool defs are i32 0/1 lanes (the bcsel invariant);
             * an i1 def here makes same-block consumers build
             * mixed-width IR the backend rejects fatally. */
            r = LLVMBuildAnd(x->bld, r,
                             LLVMConstInt(int_type(x, 32), 1, false),
                             "");
         } else {
            r = LLVMBuildTrunc(x->bld, r,
                               int_type(x, instr->def.bit_size), "");
         }
      }
      def_set(x, &instr->def, &r, 1, is_float);
      break;
   }
   case nir_intrinsic_reduce:
      if (!patch_subgroup_decline(x))
         xlate_group_fold(x, instr, FOLD_REDUCE);
      break;
   case nir_intrinsic_inclusive_scan:
      if (!patch_subgroup_decline(x))
         xlate_group_fold(x, instr, FOLD_INCLUSIVE);
      break;
   case nir_intrinsic_exclusive_scan:
      if (patch_subgroup_decline(x))
         break;
      xlate_group_fold(x, instr, FOLD_EXCLUSIVE);
      break;
   case nir_intrinsic_vote_all:
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_vote_feq:
      if (!patch_subgroup_decline(x))
         xlate_vote(x, instr);
      break;
   case nir_intrinsic_rq_initialize: {
      if (x->stage != MESA_SHADER_FRAGMENT) {
         xlate_fail(x, "ray query outside FS subset");
         break;
      }
      /* Operands: [deref, accel, flags, cull_mask, origin, tmin,
       * dir, tmax]. Flags and cull mask must be compile-time
       * constants, and the flags must carry Opaque (the M5
       * one-shot subset, E-M5-1). */
      if (!nir_src_is_const(instr->src[2]) ||
          !nir_src_is_const(instr->src[3])) {
         xlate_fail(x, "ray query flags/cull not constant (M5 subset)");
         break;
      }
      const uint32_t flags = (uint32_t)nir_src_as_uint(instr->src[2]);
      const uint32_t cull = (uint32_t)nir_src_as_uint(instr->src[3]);
      if (!(flags & LGPU_TRACE_RAY_FLAG_OPAQUE)) {
         xlate_fail(x, "ray query without Opaque flag (M5 subset)");
         break;
      }
      nir_instr *accel_instr = nir_def_instr(instr->src[1].ssa);
      if (!accel_instr || accel_instr->type != nir_instr_type_intrinsic) {
         xlate_fail(x, "ray query AS operand form (M5 subset)");
         break;
      }
      nir_intrinsic_instr *accel_ii = nir_instr_as_intrinsic(accel_instr);
      if (accel_ii->intrinsic != nir_intrinsic_load_ubo ||
          !nir_src_is_const(accel_ii->src[0]) ||
          !nir_src_is_const(accel_ii->src[1])) {
         xlate_fail(x, "ray query AS operand not a traced load_ubo");
         break;
      }
      const int slot = as_slot_for(
         x, (unsigned)nir_src_as_uint(accel_ii->src[0]),
         (uint32_t)nir_src_as_uint(accel_ii->src[1]));
      if (slot < 0) {
         xlate_fail(x, "too many AS slots (M5 subset)");
         break;
      }
      struct lgpu_query *q = query_for(x, instr->src[0].ssa->index, true);
      if (!q) {
         xlate_fail(x, "too many ray query objects (M5 subset)");
         break;
      }
      q->as_slot = slot;
      q->flags = flags;
      q->cull = cull;
      q->base = (x->query_pool++ % 2 == 0) ? 16 : 8;
      q->emitted = false;
      q->origin_def = instr->src[4].ssa;
      q->tmin_def = instr->src[5].ssa;
      q->dir_def = instr->src[6].ssa;
      q->tmax_def = instr->src[7].ssa;
      break;
   }
   case nir_intrinsic_rq_proceed: {
      struct lgpu_query *q = query_for(x, instr->src[0].ssa->index, false);
      if (!q || q->as_slot < 0) {
         xlate_fail(x, "rq_proceed without initialize");
         break;
      }
      if (!q->emitted)
         emit_trace(x, q);
      if (x->fail)
         break;
      /* The one-shot send completes the query: proceed reports
       * false (no candidate iteration in the opaque subset). */
      LLVMValueRef done = LLVMConstInt(int_type(x, 1), 0, false);
      def_set(x, &instr->def, &done, 1, false);
      break;
   }
   case nir_intrinsic_rq_load: {
      struct lgpu_query *q = query_for(x, instr->src[0].ssa->index, false);
      if (!q || !q->emitted) {
         xlate_fail(x, "rq_load without a completed proceed");
         break;
      }
      if (!nir_intrinsic_committed(instr)) {
         xlate_fail(x, "candidate rq_load outside M5 subset");
         break;
      }
      LLVMTypeRef i32 = int_type(x, 32);
      switch (nir_intrinsic_ray_query_value(instr)) {
      case nir_ray_query_value_intersection_type: {
         LLVMValueRef v = LLVMBuildAnd(x->bld, q->summary[0],
                                       LLVMConstInt(i32, 3, false), "");
         def_set(x, &instr->def, &v, 1, false);
         break;
      }
      case nir_ray_query_value_intersection_t: {
         LLVMValueRef v = LLVMBuildBitCast(x->bld, q->summary[1],
                                           f32_type(x), "");
         def_set(x, &instr->def, &v, 1, true);
         break;
      }
      case nir_ray_query_value_intersection_barycentrics: {
         LLVMValueRef v[2];
         v[0] = LLVMBuildBitCast(x->bld, q->summary[2], f32_type(x), "");
         v[1] = LLVMBuildBitCast(x->bld, q->summary[3], f32_type(x), "");
         def_set(x, &instr->def, v, 2, true);
         break;
      }
      case nir_ray_query_value_intersection_primitive_index:
         def_set(x, &instr->def, &q->summary[4], 1, false);
         break;
      case nir_ray_query_value_intersection_geometry_index: {
         LLVMValueRef v = LLVMBuildAnd(x->bld, q->summary[5],
                                       LLVMConstInt(i32, 0xFFFFFF, false),
                                       "");
         def_set(x, &instr->def, &v, 1, false);
         break;
      }
      case nir_ray_query_value_intersection_instance_custom_index: {
         LLVMValueRef v = LLVMBuildAnd(x->bld, q->summary[6],
                                       LLVMConstInt(i32, 0xFFFFFF, false),
                                       "");
         def_set(x, &instr->def, &v, 1, false);
         break;
      }
      case nir_ray_query_value_intersection_instance_id: {
         LLVMValueRef v = rq_node_load(x, q, 68, false);
         def_set(x, &instr->def, &v, 1, false);
         break;
      }
      case nir_ray_query_value_intersection_instance_sbt_index: {
         LLVMValueRef raw = rq_node_load(x, q, 12, false);
         LLVMValueRef v = LLVMBuildAnd(x->bld, raw,
                                       LLVMConstInt(i32, 0xFFFFFF, false),
                                       "");
         def_set(x, &instr->def, &v, 1, false);
         break;
      }
      case nir_ray_query_value_intersection_front_face: {
         LLVMValueRef bit = LLVMBuildAnd(
            x->bld,
            LLVMBuildLShr(x->bld, q->summary[0],
                          LLVMConstInt(i32, 8, false), ""),
            LLVMConstInt(i32, 1, false), "");
         LLVMValueRef v = LLVMBuildICmp(x->bld, LLVMIntNE, bit,
                                        LLVMConstInt(i32, 0, false), "");
         def_set(x, &instr->def, &v, 1, false);
         break;
      }
      case nir_ray_query_value_intersection_object_to_world:
      case nir_ray_query_value_intersection_world_to_object: {
         const uint32_t mat_base =
            nir_intrinsic_ray_query_value(instr) ==
                   nir_ray_query_value_intersection_object_to_world
               ? 72 : 16;
         const unsigned col = nir_intrinsic_column(instr);
         LLVMValueRef v[3];
         for (unsigned r = 0; r < 3; r++)
            v[r] = rq_node_load(x, q, mat_base + col * 4 + r * 16, true);
         def_set(x, &instr->def, v, 3, true);
         break;
      }
      case nir_ray_query_value_world_ray_origin: {
         LLVMValueRef v[3];
         for (unsigned c = 0; c < 3; c++)
            v[c] = def_comp_as(x, q->origin_def, c, true);
         def_set(x, &instr->def, v, 3, true);
         break;
      }
      case nir_ray_query_value_world_ray_direction: {
         LLVMValueRef v[3];
         for (unsigned c = 0; c < 3; c++)
            v[c] = def_comp_as(x, q->dir_def, c, true);
         def_set(x, &instr->def, v, 3, true);
         break;
      }
      case nir_ray_query_value_tmin: {
         LLVMValueRef v = def_comp_as(x, q->tmin_def, 0, true);
         def_set(x, &instr->def, &v, 1, true);
         break;
      }
      case nir_ray_query_value_flags: {
         LLVMValueRef v = LLVMConstInt(i32, q->flags, false);
         def_set(x, &instr->def, &v, 1, false);
         break;
      }
      case nir_ray_query_value_intersection_object_ray_origin:
      case nir_ray_query_value_intersection_object_ray_direction: {
         /* mul_vec3_mat over the instance's wto matrix (node +
          * 16), in the reference lowering's operation order:
          * origin starts from the translation column, direction
          * from the j=0 product; both then accumulate j=1,2. */
         const bool is_origin =
            nir_intrinsic_ray_query_value(instr) ==
            nir_ray_query_value_intersection_object_ray_origin;
         nir_def *vec_def = is_origin ? q->origin_def : q->dir_def;
         LLVMValueRef vec[3], m[3][4];
         for (unsigned c = 0; c < 3; c++)
            vec[c] = def_comp_as(x, vec_def, c, true);
         for (unsigned r = 0; r < 3; r++)
            for (unsigned c = 0; c < 4; c++)
               m[r][c] = rq_node_load(x, q, 16 + r * 16 + c * 4, true);
         LLVMValueRef v[3];
         for (unsigned r = 0; r < 3; r++) {
            LLVMValueRef acc = is_origin
                                  ? m[r][3]
                                  : LLVMBuildFMul(x->bld, vec[0], m[r][0],
                                                  "");
            if (is_origin)
               acc = LLVMBuildFAdd(x->bld, acc,
                                   LLVMBuildFMul(x->bld, vec[0], m[r][0],
                                                 ""), "");
            acc = LLVMBuildFAdd(x->bld, acc,
                                LLVMBuildFMul(x->bld, vec[1], m[r][1], ""),
                                "");
            acc = LLVMBuildFAdd(x->bld, acc,
                                LLVMBuildFMul(x->bld, vec[2], m[r][2], ""),
                                "");
            v[r] = acc;
         }
         def_set(x, &instr->def, v, 3, true);
         break;
      }
      default:
         xlate_fail(x, "rq_load value outside M5 subset");
         break;
      }
      break;
   }
   case nir_intrinsic_bindless_image_load:
      xlate_bindless_image_load(x, instr, false);
      break;
   case nir_intrinsic_bindless_image_sparse_load:
      xlate_bindless_image_load(x, instr, true);
      break;
   case nir_intrinsic_bindless_image_store:
      xlate_bindless_image_store(x, instr);
      break;
   case nir_intrinsic_bindless_image_atomic:
      xlate_bindless_image_atomic(x, instr, false);
      break;
   case nir_intrinsic_bindless_image_atomic_swap:
      xlate_bindless_image_atomic(x, instr, true);
      break;
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_bindless_image_samples:
      xlate_bindless_image_size(x, instr);
      break;
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
      xlate_deriv(x, instr, false);
      break;
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      xlate_deriv(x, instr, true);
      break;
   default:
      if (lp_lgpu_debug_enabled())
         fprintf(stderr, "lp_lgpu: unhandled intrinsic %s\n",
                 nir_intrinsic_infos[instr->intrinsic].name);
      xlate_fail(x, "intrinsic outside S2 subset");
      break;
   }
}

/* ------------------------------------------------------------------ */
/* ALU.                                                               */
/* ------------------------------------------------------------------ */

static bool
src_is_float(struct lgpu_xlate *x, nir_alu_src *src)
{
   nir_def *def = src->src.ssa;
   if (!def || def->index >= LGPU_MAX_DEFS)
      return false;
   return x->defs[def->index].valid && x->defs[def->index].is_float;
}

static void
xlate_alu(struct lgpu_xlate *x, nir_alu_instr *alu)
{
   nir_def *def = &alu->def;
   const nir_op op = alu->op;
   if (def->bit_size != 32 && def->bit_size != 1 && def->bit_size != 64 &&
       def->bit_size != 16 && def->bit_size != 8) {
      xlate_fail(x, "alu bit_size outside S2 subset");
      return;
   }
   const unsigned ncomp = def->num_components;
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];

   /* Moves and vector construction: per-component gather. The result
    * kind follows the first source's producer kind. */
   if (op == nir_op_mov) {
      const bool is_float = src_is_float(x, &alu->src[0]);
      for (unsigned c = 0; c < ncomp; c++) {
         comps[c] = def_comp_as(x, alu->src[0].src.ssa,
                                alu->src[0].swizzle[c], is_float);
         if (!comps[c]) {
            xlate_fail(x, "mov source missing");
            return;
         }
      }
      def_set(x, def, comps, ncomp, is_float);
      return;
   }
   if (op == nir_op_vec2 || op == nir_op_vec3 || op == nir_op_vec4) {
      const bool is_float = src_is_float(x, &alu->src[0]);
      for (unsigned s = 0; s < ncomp; s++) {
         comps[s] = def_comp_as(x, alu->src[s].src.ssa,
                                alu->src[s].swizzle[0], is_float);
         if (!comps[s]) {
            xlate_fail(x, "vec component missing");
            return;
         }
      }
      def_set(x, def, comps, ncomp, is_float);
      return;
   }

   if (op == nir_op_f2f32 &&
       alu->src[0].src.ssa->bit_size == 16) {
      /* M5: f16 -> f32 (the BVH leaf kernel's vertex-format
       * conversions). The source def carries f16 bit patterns in
       * i16 lanes; go through the slot bits to avoid the generic
       * fetch's same-width bitcast assumption. fcvt.s.h in the
       * backend (Zfh), no libcall. */
      for (unsigned c = 0; c < ncomp; c++) {
         LLVMValueRef bits = def_comp_bits(x, alu->src[0].src.ssa,
                                           alu->src[0].swizzle[c]);
         if (!bits) {
            xlate_fail(x, "f2f32 f16 source missing");
            return;
         }
         LLVMValueRef h = LLVMBuildBitCast(
            x->bld, LLVMBuildTrunc(x->bld, bits, int_type(x, 16), ""),
            LLVMHalfTypeInContext(x->ctx), "");
         comps[c] = LLVMBuildFPExt(x->bld, h, f32_type(x), "");
      }
      def_set(x, def, comps, ncomp, true);
      return;
   }
   if (op == nir_op_f2f16 || op == nir_op_i2f16 || op == nir_op_u2f16 ||
       op == nir_op_b2f16) {
      /* Narrowing to f16: the result def carries the raw i16 bit
       * pattern with is_float=false (the 16-bit float model).
       * f2f16 truncates straight from the source width, so a
       * double source rounds exactly once.  b2f16 selects between
       * the exact half constants, the b2f32 construction at this
       * width. */
      for (unsigned c = 0; c < ncomp; c++) {
         LLVMValueRef h;
         if (op == nir_op_b2f16) {
            LLVMValueRef a = def_comp_as(x, alu->src[0].src.ssa,
                                         alu->src[0].swizzle[c],
                                         false);
            if (!a) {
               xlate_fail(x, "b2f16 source missing");
               return;
            }
            LLVMTypeRef half = LLVMHalfTypeInContext(x->ctx);
            LLVMValueRef ne = LLVMBuildICmp(
               x->bld, LLVMIntNE, a,
               LLVMConstInt(LLVMTypeOf(a), 0, false), "");
            h = LLVMBuildSelect(x->bld, ne,
                                LLVMConstReal(half, 1.0),
                                LLVMConstReal(half, 0.0), "");
         } else if (op == nir_op_f2f16) {
            LLVMValueRef a = def_comp_as(x, alu->src[0].src.ssa,
                                         alu->src[0].swizzle[c], true);
            if (!a) {
               xlate_fail(x, "f2f16 source missing");
               return;
            }
            h = LLVMBuildFPTrunc(x->bld, a,
                                 LLVMHalfTypeInContext(x->ctx), "");
         } else {
            LLVMValueRef a = def_comp_as(x, alu->src[0].src.ssa,
                                         alu->src[0].swizzle[c], false);
            if (!a) {
               xlate_fail(x, "i2f16 source missing");
               return;
            }
            if (alu->src[0].src.ssa->bit_size == 64) {
               /* SIToFP/UIToFP i64 -> half libcalls on RV32
                * (__floatdihf class). Route through the spelled-out
                * i64 -> f32 conversion and truncate to half: the
                * double rounding is innocuous at these widths
                * (the 24-bit intermediate precision is at least
                * 2*11+2, the bound under which round-to-nearest
                * through the wider format equals the direct
                * rounding), and overflow to inf matches. */
               LLVMValueRef f = emit_i64_to_f32(x, a, op == nir_op_i2f16);
               h = LLVMBuildFPTrunc(x->bld, f,
                                    LLVMHalfTypeInContext(x->ctx), "");
            } else {
               h = (op == nir_op_i2f16 ? LLVMBuildSIToFP : LLVMBuildUIToFP)(
                  x->bld, a, LLVMHalfTypeInContext(x->ctx), "");
            }
         }
         comps[c] = LLVMBuildBitCast(x->bld, h, int_type(x, 16), "");
      }
      def_set(x, def, comps, ncomp, false);
      return;
   }
   if (op == nir_op_ffma || op == nir_op_ffma_weak) {
      /* ffma_weak permits unfused mul+add; the fused form is what
       * the native path contracts to as well, and the interpreter
       * executes fmadd.s exactly. */
      for (unsigned c = 0; c < ncomp; c++) {
         LLVMValueRef fa = def_comp_as(x, alu->src[0].src.ssa,
                                       alu->src[0].swizzle[c], true);
         LLVMValueRef fb = def_comp_as(x, alu->src[1].src.ssa,
                                       alu->src[1].swizzle[c], true);
         LLVMValueRef fc = def_comp_as(x, alu->src[2].src.ssa,
                                       alu->src[2].swizzle[c], true);
         if (!fa || !fb || !fc) {
            xlate_fail(x, "ffma source missing");
            return;
         }
         comps[c] = emit_fma(x, fa, fb, fc);
         if (def->bit_size == 16)
            comps[c] = f32_to_f16_bits(x, comps[c]);
      }
      def_set(x, def, comps, ncomp, def->bit_size != 16);
      return;
   }

   const nir_op_info *info = &nir_op_infos[op];
   const bool out_float = (info->output_type & nir_type_float) != 0;
   if (def->bit_size == 64 && out_float) {
      /* B-F64: f64 ALU over native Zdinx primitives.  The ops
       * admitted here lower libcall-free on this target (measured
       * per-op in f64-probe/PROBE.md); everything else keeps an
       * exact refusal -- frem is libm fmod, the SFU class
       * (fexp2 / flog2 / fpow / fsin / fcos) is f32-only
       * hardware, and an op with no case below was never carried.
       * i2f64 / u2f64 are admitted here; their 64-bit-source
       * shape (compiler-rt __floatdidf / __floatundidf on RV32)
       * goes through the spelled-out conversion in their cases.
       * ffma / ffma_weak are
       * handled before this gate (emit_fma). */
      switch (op) {
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmul:
      case nir_op_fdiv:
      case nir_op_fneg:
      case nir_op_fabs:
      case nir_op_fmin:
      case nir_op_fmax:
      case nir_op_fsqrt:
      case nir_op_frcp:
      case nir_op_frsq:
      case nir_op_ftrunc:
      case nir_op_ffloor:
      case nir_op_fceil:
      case nir_op_fround_even:
      case nir_op_fsign:
      case nir_op_ffract:
      case nir_op_f2f64:
      case nir_op_i2f64:
      case nir_op_u2f64:
      case nir_op_b2f64:
         break;
      case nir_op_frem:
         xlate_fail(x, "frem f64 lowers to libm fmod outside "
                       "B-F64 subset");
         return;
      default:
         xlate_fail(x, "64-bit float alu outside S4 subset");
         return;
      }
   }

   for (unsigned c = 0; c < ncomp; c++) {
      LLVMValueRef a = NULL, b = NULL;
      if (op != nir_op_bcsel) {
         if (info->num_inputs >= 1) {
            const bool wf = (info->input_types[0] & nir_type_float) != 0;
            a = def_comp_as(x, alu->src[0].src.ssa,
                            alu->src[0].swizzle[c], wf);
         }
         if (info->num_inputs >= 2) {
            const bool wf = (info->input_types[1] & nir_type_float) != 0;
            b = def_comp_as(x, alu->src[1].src.ssa,
                            alu->src[1].swizzle[c], wf);
         }
         if ((info->num_inputs >= 1 && !a) ||
             (info->num_inputs >= 2 && !b)) {
            xlate_fail(x, "alu source missing");
            return;
         }
      }
      /* NIR shift amounts need not share the shifted value's
       * width; LLVM requires both shift operands to share a type,
       * so normalize the amount to a's width. Then mask the
       * amount to the shifted value's width - 1, exactly as the
       * reference gallivm lowering does for ishl/ishr/ushr
       * (lp_bld_nir_soa.c: amount & (src_bit_size - 1), at every
       * width; vectors reach here per component). An unmasked
       * amount >= width is LLVM poison, and the poison propagates
       * through the selects/branches that would otherwise fix the
       * result up (graphicsfuzz cov-fold-shift-gte32 shifts a
       * 32-bit value by 32/33/345 and diverged). The mask is on
       * def->bit_size, not the lane width, so a narrow value
       * carried in a wider lane still shifts by the reference
       * amount. */
      if ((op == nir_op_ishl || op == nir_op_ishr ||
           op == nir_op_ushr) && a && b) {
         if (LLVMTypeOf(a) != LLVMTypeOf(b)) {
            const unsigned aw = LLVMGetIntTypeWidth(LLVMTypeOf(a));
            const unsigned bw = LLVMGetIntTypeWidth(LLVMTypeOf(b));
            b = bw < aw ? LLVMBuildZExt(x->bld, b, LLVMTypeOf(a), "")
                        : LLVMBuildTrunc(x->bld, b, LLVMTypeOf(a), "");
         }
         b = LLVMBuildAnd(x->bld, b,
                          LLVMConstInt(LLVMTypeOf(b),
                                       def->bit_size - 1, false),
                          "");
      }
      LLVMValueRef r = NULL;
      switch (op) {
      case nir_op_fadd: r = LLVMBuildFAdd(x->bld, a, b, ""); break;
      case nir_op_fsub: r = LLVMBuildFSub(x->bld, a, b, ""); break;
      case nir_op_fmul: r = LLVMBuildFMul(x->bld, a, b, ""); break;
      case nir_op_fdiv: r = LLVMBuildFDiv(x->bld, a, b, ""); break;
      case nir_op_fneg: r = LLVMBuildFNeg(x->bld, a, ""); break;
      case nir_op_fabs: {
         if (def->bit_size == 64) {
            r = emit_fabs64(x, a);
            break;
         }
         LLVMValueRef bits = LLVMBuildBitCast(x->bld, a, int_type(x, 32), "");
         bits = LLVMBuildAnd(x->bld, bits,
                             LLVMConstInt(int_type(x, 32), 0x7FFFFFFF, false),
                             "");
         r = LLVMBuildBitCast(x->bld, bits, f32_type(x), "");
         break;
      }
      case nir_op_iadd: r = LLVMBuildAdd(x->bld, a, b, ""); break;
      case nir_op_isub: r = LLVMBuildSub(x->bld, a, b, ""); break;
      case nir_op_imul: r = LLVMBuildMul(x->bld, a, b, ""); break;
      case nir_op_ineg: {
         /* Same width discipline as inot: negate at the def's bit
          * size so narrow values stay clean in their i32 lane. */
         r = LLVMBuildNeg(x->bld, a, "");
         if (def->bit_size < 32)
            r = LLVMBuildAnd(x->bld, r,
                             LLVMConstInt(LLVMTypeOf(r),
                                          (1ull << def->bit_size) - 1,
                                          false), "");
         break;
      }
      case nir_op_iand: r = LLVMBuildAnd(x->bld, a, b, ""); break;
      case nir_op_ior:  r = LLVMBuildOr(x->bld, a, b, ""); break;
      case nir_op_ixor: r = LLVMBuildXor(x->bld, a, b, ""); break;
      case nir_op_inot: {
         /* NIR bools (and narrow ints) live in i32 lanes as clean
          * low-bit values (comparisons zext to i32). A full-width
          * NOT would set every high bit, making the result nonzero
          * under both inputs -- an inot-guarded branch would always
          * take the same side. Mask to the def's bit size. */
         r = LLVMBuildNot(x->bld, a, "");
         if (def->bit_size < 32)
            r = LLVMBuildAnd(x->bld, r,
                             LLVMConstInt(LLVMTypeOf(r),
                                          (1ull << def->bit_size) - 1,
                                          false), "");
         break;
      }
      case nir_op_ishl: r = LLVMBuildShl(x->bld, a, b, ""); break;
      case nir_op_ishr: r = LLVMBuildAShr(x->bld, a, b, ""); break;
      case nir_op_ushr: r = LLVMBuildLShr(x->bld, a, b, ""); break;
      case nir_op_flt:
         r = LLVMBuildZExt(x->bld, LLVMBuildFCmp(x->bld, LLVMRealOLT, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_fge:
         r = LLVMBuildZExt(x->bld, LLVMBuildFCmp(x->bld, LLVMRealOGE, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_feq:
         r = LLVMBuildZExt(x->bld, LLVMBuildFCmp(x->bld, LLVMRealOEQ, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_fneo:
         r = LLVMBuildZExt(x->bld, LLVMBuildFCmp(x->bld, LLVMRealONE, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_fneu:
         r = LLVMBuildZExt(x->bld, LLVMBuildFCmp(x->bld, LLVMRealUNE, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_ilt:
         r = LLVMBuildZExt(x->bld, LLVMBuildICmp(x->bld, LLVMIntSLT, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_ult:
         r = LLVMBuildZExt(x->bld, LLVMBuildICmp(x->bld, LLVMIntULT, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_ieq:
         r = LLVMBuildZExt(x->bld, LLVMBuildICmp(x->bld, LLVMIntEQ, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_ine:
         r = LLVMBuildZExt(x->bld, LLVMBuildICmp(x->bld, LLVMIntNE, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_ige:
         r = LLVMBuildZExt(x->bld, LLVMBuildICmp(x->bld, LLVMIntSGE, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_uge:
         r = LLVMBuildZExt(x->bld, LLVMBuildICmp(x->bld, LLVMIntUGE, a, b, ""),
                           int_type(x, 32), "");
         break;
      case nir_op_i2f64:
         /* A 64-bit source lowers to __floatdidf (compiler-rt)
          * on RV32, so it goes through the spelled-out 53-bit
          * conversion; narrower sources are a single fcvt.d.w. */
         r = alu->src[0].src.ssa->bit_size == 64
                ? emit_i64_to_f64(x, a, true)
                : LLVMBuildSIToFP(x->bld, a, f64_type(x), "");
         break;
      case nir_op_u2f64:
         r = alu->src[0].src.ssa->bit_size == 64
                ? emit_i64_to_f64(x, a, false)
                : LLVMBuildUIToFP(x->bld, a, f64_type(x), "");
         break;
      case nir_op_i2f32:
         /* M5: 64-bit sources occur in the BVH build kernels
          * (emulated-float header fields). On RV32 the IR ops
          * libcall for 64-bit sources, so those go through the
          * spelled-out conversion; 32-bit sources keep SIToFP. */
         r = alu->src[0].src.ssa->bit_size == 64
                ? emit_i64_to_f32(x, a, true)
                : LLVMBuildSIToFP(x->bld, a, f32_type(x), "");
         break;
      case nir_op_u2f32:
         r = alu->src[0].src.ssa->bit_size == 64
                ? emit_i64_to_f32(x, a, false)
                : LLVMBuildUIToFP(x->bld, a, f32_type(x), "");
         break;
      case nir_op_f2i32:
         r = LLVMBuildFPToSI(x->bld, a, int_type(x, 32), "");
         break;
      case nir_op_f2u32:
         r = LLVMBuildFPToUI(x->bld, a, int_type(x, 32), "");
         break;
      case nir_op_f2i16:
         r = LLVMBuildFPToSI(x->bld, a, int_type(x, 16), "");
         break;
      case nir_op_f2u16:
         r = LLVMBuildFPToUI(x->bld, a, int_type(x, 16), "");
         break;
      case nir_op_f2i8:
         r = LLVMBuildFPToSI(x->bld, a, int_type(x, 8), "");
         break;
      case nir_op_f2u8:
         r = LLVMBuildFPToUI(x->bld, a, int_type(x, 8), "");
         break;
      case nir_op_f2i64:
      case nir_op_f2u64: {
         /* A direct FPToSI/FPToUI to i64 libcalls on this target
          * (__fixdfdi / __fixsfdi / __fixunsdfdi class at the
          * translator's own feature set), so build the conversion
          * from carried primitives, exact on the whole defined
          * domain: split the magnitude at 2^32 in f64 (the
          * scaling, the trunc and the residual subtraction are
          * each exact there), convert the halves with f2u32 (one
          * fcvt each), reassemble in i64 and, for f2i64, negate
          * for negative inputs.  f2u64 needs no sign arm: its
          * defined domain is non-negative, and negative or NaN
          * inputs (undefined in GLSL/SPIR-V) fall through the
          * fcvt saturation to 0.  Out-of-range inputs likewise
          * produce the fcvt saturation pattern rather than the
          * native indefinite value. */
         LLVMTypeRef f64 = f64_type(x);
         LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
         LLVMValueRef d = LLVMTypeOf(a) == f64
                             ? a
                             : LLVMBuildFPExt(x->bld, a, f64, "");
         LLVMValueRef m = op == nir_op_f2i64 ? emit_fabs64(x, d) : d;
         LLVMValueRef scale = f64_const(x, 4294967296.0);
         LLVMValueRef q = emit_ftrunc64(
            x, LLVMBuildFDiv(x->bld, m, scale, ""));
         LLVMValueRef rem = LLVMBuildFSub(
            x->bld, m, LLVMBuildFMul(x->bld, q, scale, ""), "");
         LLVMValueRef hi = LLVMBuildFPToUI(x->bld, q,
                                           int_type(x, 32), "");
         LLVMValueRef lo = LLVMBuildFPToUI(x->bld, rem,
                                           int_type(x, 32), "");
         LLVMValueRef mag = LLVMBuildOr(
            x->bld, LLVMBuildZExt(x->bld, lo, i64, ""),
            LLVMBuildShl(x->bld,
                         LLVMBuildZExt(x->bld, hi, i64, ""),
                         LLVMConstInt(i64, 32, false), ""), "");
         if (op == nir_op_f2i64) {
            LLVMValueRef neg = LLVMBuildFCmp(x->bld, LLVMRealOLT, d,
                                             f64_const(x, 0.0), "");
            r = emit_blend_int(x, neg,
                               LLVMBuildNeg(x->bld, mag, ""), mag);
         } else {
            r = mag;
         }
         break;
      }
      case nir_op_f2f64:
         /* The fetch delivers a double (64-bit source), a float
          * (32), or a float widened exactly from half (16, via
          * def16_as_f32); each step is one fcvt and exact, and a
          * 64-bit source is the value itself. */
         r = LLVMTypeOf(a) == f64_type(x)
                ? a
                : LLVMBuildFPExt(x->bld, a, f64_type(x), "");
         break;
      case nir_op_f2f32:
         if (alu->src[0].src.ssa->bit_size == 64) {
            r = LLVMBuildFPTrunc(x->bld, a, f32_type(x), "");
            break;
         }
         if (alu->src[0].src.ssa->bit_size != 32) {
            xlate_fail(x, "f2f32 source width outside subset");
            return;
         }
         r = a;
         break;
      case nir_op_i2i8:
      case nir_op_i2i16:
      case nir_op_i2i32:
      case nir_op_i2i64:
      case nir_op_u2u8:
      case nir_op_u2u16:
      case nir_op_u2u32:
      case nir_op_u2u64: {
         const unsigned sw = alu->src[0].src.ssa->bit_size;
         const bool sign = op == nir_op_i2i8 || op == nir_op_i2i16 ||
                           op == nir_op_i2i32 || op == nir_op_i2i64;
         if (sw == def->bit_size)
            r = a;
         else if (def->bit_size < sw)
            r = LLVMBuildTrunc(x->bld, a, int_type(x, def->bit_size), "");
         else if (sign)
            r = LLVMBuildSExt(x->bld, a, int_type(x, def->bit_size), "");
         else
            r = LLVMBuildZExt(x->bld, a, int_type(x, def->bit_size), "");
         break;
      }
      case nir_op_b2i8:
      case nir_op_b2i16:
      case nir_op_b2i32:
      case nir_op_b2i64: {
         /* Bools live in i32 lanes as clean 0/1 values (the
          * comparison cases above), so the conversion to the
          * result width is a trunc below 32 bits and a zext
          * above.  The 8/16/64-bit forms are what a comparison
          * result stored at operand width lowers to. */
         const unsigned dw = def->bit_size;
         const unsigned aw = LLVMGetIntTypeWidth(LLVMTypeOf(a));
         if (aw == dw)
            r = a;
         else if (dw < aw)
            r = LLVMBuildTrunc(x->bld, a, int_type(x, dw), "");
         else
            r = LLVMBuildZExt(x->bld, a, int_type(x, dw), "");
         break;
      }
      case nir_op_bcsel: {
         /* Branchless bit blend rather than an LLVM select: the
          * RISC-V backend lowers a scalar select to a divergent
          * branch, and the interpreter defers one side of such a
          * backend-created branch to the region's reconvergence
          * point.  In straight-line code that leaves the main
          * flow running under an eroded exec mask with the
          * deferred lanes' registers frozen, which corrupts any
          * later cross-lane operation whose inputs those lanes
          * were still to produce -- the measured victim is the
          * cooperative-matrix lowering's bcsel chain between
          * subgroup reduces (acc = (inv == j) ? reduce_j : acc).
          * A bit blend is per-lane identical to the select (it
          * propagates the chosen operand's bits verbatim, NaN
          * payloads included) and creates no branch. */
         LLVMValueRef cb = def_comp_bits(x, alu->src[0].src.ssa,
                                         alu->src[0].swizzle[c]);
         LLVMValueRef tb = def_comp_bits(x, alu->src[1].src.ssa,
                                         alu->src[1].swizzle[c]);
         LLVMValueRef fb = def_comp_bits(x, alu->src[2].src.ssa,
                                         alu->src[2].swizzle[c]);
         if (!cb || !tb || !fb) {
            xlate_fail(x, "bcsel source missing");
            return;
         }
         LLVMTypeRef i64t = LLVMInt64TypeInContext(x->ctx);
         LLVMValueRef m = LLVMBuildNeg(
            x->bld,
            LLVMBuildAnd(x->bld, cb, LLVMConstInt(i64t, 1, false), ""),
            "");
         LLVMValueRef blended = LLVMBuildOr(
            x->bld, LLVMBuildAnd(x->bld, tb, m, ""),
            LLVMBuildAnd(x->bld, fb, LLVMBuildNot(x->bld, m, ""), ""),
            "");
         if (out_float && def->bit_size == 32) {
            r = LLVMBuildBitCast(
               x->bld, LLVMBuildTrunc(x->bld, blended, int_type(x, 32), ""),
               f32_type(x), "");
         } else if (def->bit_size == 64) {
            r = blended;
         } else if (def->bit_size == 1) {
            /* Bool defs are stored as i32 0/1 lanes (comparisons
             * zext to i32; the slotted reload assumes that width).
             * Truncating the blend to i1 here made same-block
             * consumers build invalid mixed-width IR (an iand of
             * i32 and i1), which the backend rejects fatally. */
            r = LLVMBuildTrunc(x->bld, blended, int_type(x, 32), "");
         } else {
            r = LLVMBuildTrunc(x->bld, blended,
                               int_type(x, def->bit_size), "");
         }
         break;
      }
      case nir_op_fmin: r = emit_minmax(x, true, a, b); break;
      case nir_op_fmax: r = emit_minmax(x, false, a, b); break;
      case nir_op_fsqrt: r = emit_sqrt(x, a); break;
      case nir_op_frcp:
         /* Exact: gallivm's lp_build_rcp is an IEEE FDiv in this
          * build (the RCPPS path is disabled), NOT sfu.rcp.  At
          * f64 the 1.0 goes through f64_const (a ConstantFP
          * double would be pooled by the backend). */
         r = LLVMBuildFDiv(x->bld,
                           def->bit_size == 64
                              ? f64_const(x, 1.0)
                              : LLVMConstReal(f32_type(x), 1.0),
                           a, "");
         break;
      case nir_op_frsq: {
         /* Exact: lp_build_rsqrt is rcp(sqrt(x)) -- an exact divide
          * of the exact sqrt, NOT sfu.rsqrt. */
         LLVMValueRef sq = emit_sqrt(x, a);
         r = LLVMBuildFDiv(x->bld,
                           def->bit_size == 64
                              ? f64_const(x, 1.0)
                              : LLVMConstReal(f32_type(x), 1.0),
                           sq, "");
         break;
      }
      case nir_op_fexp2: r = emit_sfu(x, LGPU_SFU_EXP2_FUNCT7, a); break;
      case nir_op_flog2: r = emit_sfu(x, LGPU_SFU_LOG2_FUNCT7, a); break;
      case nir_op_fpow: {
         /* SFU-class by design (plan-sanctioned divergence from
          * native): pow(x, y) = exp2(y * log2(x)). */
         LLVMValueRef lg = emit_sfu(x, LGPU_SFU_LOG2_FUNCT7, a);
         r = emit_sfu(x, LGPU_SFU_EXP2_FUNCT7,
                      LLVMBuildFMul(x->bld, lg, b, ""));
         break;
      }
      case nir_op_fsin:
         r = emit_sfu(x, LGPU_SFU_SIN_FUNCT7, emit_trig_reduce(x, a));
         break;
      case nir_op_fcos:
         r = emit_sfu(x, LGPU_SFU_COS_FUNCT7, emit_trig_reduce(x, a));
         break;
      case nir_op_ffract:
         /* x - floor(x), the GLSL definition and gallivm's
          * lp_build_fract construction, at every width: f64 via
          * emit_ffloor64 (B-F64); f32 via emit_ffloor32; f16
          * arrives widened to f32 and the epilogue narrows the
          * result -- exact, since an f16 input and its floor are
          * both f32-exact and their difference is the input's own
          * fraction bits. */
         r = def->bit_size == 64
                ? LLVMBuildFSub(x->bld, a, emit_ffloor64(x, a), "")
                : LLVMBuildFSub(x->bld, a, emit_ffloor32(x, a), "");
         break;
      case nir_op_ftrunc:
         r = def->bit_size == 64 ? emit_ftrunc64(x, a)
                                 : emit_ftrunc32(x, a);
         break;
      case nir_op_ffloor: {
         if (def->bit_size == 64) {
            r = emit_ffloor64(x, a);
            break;
         }
         r = emit_ffloor32(x, a);
         break;
      }
      case nir_op_fceil: {
         if (def->bit_size == 64) {
            r = emit_fceil64(x, a);
            break;
         }
         LLVMValueRef t = emit_ftrunc32(x, a);
         LLVMValueRef lt = LLVMBuildFCmp(x->bld, LLVMRealOLT, t, a, "");
         r = LLVMBuildSelect(
            x->bld, lt,
            LLVMBuildFAdd(x->bld, t, LLVMConstReal(f32_type(x), 1.0), ""),
            t, "");
         break;
      }
      case nir_op_fround_even: {
         if (def->bit_size == 64) {
            r = emit_fround_even64(x, a);
            break;
         }
         /* Round to nearest, ties to even.  The f32 magic add
          * (1.5*2^23) rounds at the granularity of the sum's ULP,
          * which exceeds 1 once |a| >= 2^22, so it is only exact
          * for small inputs.  Do the magic add in f64 instead
          * (1.5*2^52; exact for every f32 that is not already an
          * integer), and select the input itself for |a| >= 2^23,
          * where every float is already an integer, and for NaN.
          * Note: this Mesa's opcode set has no ties-away frnd op
          * (GLSL round() reaches NIR already lowered by the
          * SPIR-V frontend). */
         LLVMTypeRef f64 = LLVMDoubleTypeInContext(x->ctx);
         LLVMValueRef d = LLVMBuildFPExt(x->bld, a, f64, "");
         /* The magic constant must not reach the fadd/fsub as a
          * ConstantFP (the RV32 backend would pool it -- see
          * fp64_unfold_const). */
         LLVMValueRef magic = fp64_unfold_const(
            x, LLVMConstReal(f64, 6755399441055744.0));
         LLVMValueRef t = LLVMBuildFSub(
            x->bld, LLVMBuildFAdd(x->bld, d, magic, ""), magic, "");
         LLVMValueRef in_range = LLVMBuildFCmp(
            x->bld, LLVMRealOLT, emit_fabs32(x, a),
            f32_const_bits(x, 0x4B000000u), ""); /* 2^23 */
         r = LLVMBuildSelect(x->bld, in_range,
                             LLVMBuildFPTrunc(x->bld, t, f32_type(x), ""),
                             a, "");
         /* The magic add loses the sign of a zero result
          * (-0 + magic - magic = +0, and -0.4 rounds to +0);
          * round-to-nearest-even keeps the operand's sign on a
          * zero result, so blend copysign(r, a) back in where
          * r == 0 (nonzero results already carry a's sign; the
          * zero test is ordered, so NaN keeps its bits).  The
          * f64 construction (emit_fround_even64) preserves the
          * sign explicitly and needs no such arm.  An f16 def
          * arrives widened to f32 here and the epilogue narrows
          * the corrected -0 to the half pattern. */
         LLVMValueRef r_zero = LLVMBuildFCmp(
            x->bld, LLVMRealOEQ, r,
            LLVMConstReal(f32_type(x), 0.0), "");
         r = LLVMBuildBitCast(
            x->bld,
            emit_blend_int(
               x, r_zero,
               LLVMBuildBitCast(x->bld, emit_copysign32(x, r, a),
                                int_type(x, 32), ""),
               LLVMBuildBitCast(x->bld, r, int_type(x, 32), "")),
            f32_type(x), "");
         break;
      }
      case nir_op_fsign: {
         if (def->bit_size == 64) {
            /* The f32 construction at 64 bits (copysign of 1.0,
             * +0.0 on the equal arm), with the selection as a
             * bit blend (see emit_ftrunc64). */
            LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
            LLVMValueRef eq = LLVMBuildFCmp(x->bld, LLVMRealOEQ, a,
                                            f64_const(x, 0.0), "");
            LLVMValueRef cs = emit_copysign64(x, f64_const(x, 1.0),
                                              a);
            r = LLVMBuildBitCast(
               x->bld,
               emit_blend_int(
                  x, eq, LLVMConstInt(i64, 0, false),
                  LLVMBuildBitCast(x->bld, cs, i64, "")),
               f64_type(x), "");
            break;
         }
         LLVMValueRef eq = LLVMBuildFCmp(x->bld, LLVMRealOEQ, a,
                                         LLVMConstReal(f32_type(x), 0.0),
                                         "");
         LLVMValueRef cs = emit_copysign32(
            x, LLVMConstReal(f32_type(x), 1.0), a);
         r = LLVMBuildSelect(x->bld, eq,
                             LLVMConstReal(f32_type(x), 0.0), cs, "");
         break;
      }
      case nir_op_b2f32: {
         LLVMValueRef ne = LLVMBuildICmp(
            x->bld, LLVMIntNE, a, LLVMConstInt(LLVMTypeOf(a), 0, false),
            "");
         r = LLVMBuildSelect(x->bld, ne,
                             LLVMConstReal(f32_type(x), 1.0),
                             LLVMConstReal(f32_type(x), 0.0), "");
         break;
      }
      case nir_op_b2f64: {
         /* The b2f32 construction with the selection as a bit
          * blend (see emit_ftrunc64). */
         LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
         LLVMValueRef ne = LLVMBuildICmp(
            x->bld, LLVMIntNE, a, LLVMConstInt(LLVMTypeOf(a), 0, false),
            "");
         r = LLVMBuildBitCast(
            x->bld,
            emit_blend_int(
               x, ne,
               LLVMBuildBitCast(x->bld, f64_const(x, 1.0), i64, ""),
               LLVMConstInt(i64, 0, false)),
            f64_type(x), "");
         break;
      }
      case nir_op_imin:
         r = emit_blend_int(
            x, LLVMBuildICmp(x->bld, LLVMIntSLT, a, b, ""), a, b);
         break;
      case nir_op_imax:
         r = emit_blend_int(
            x, LLVMBuildICmp(x->bld, LLVMIntSGT, a, b, ""), a, b);
         break;
      case nir_op_umin:
         r = emit_blend_int(
            x, LLVMBuildICmp(x->bld, LLVMIntULT, a, b, ""), a, b);
         break;
      case nir_op_umax:
         r = emit_blend_int(
            x, LLVMBuildICmp(x->bld, LLVMIntUGT, a, b, ""), a, b);
         break;
      case nir_op_idiv:
         /* 64-bit division libcalls on RV32 (__divdi3); the
          * spelled-out core carries that width.  Narrower widths
          * are the hardware div. */
         r = LLVMGetIntTypeWidth(LLVMTypeOf(a)) == 64
                ? emit_idivrem64(x, a, b, true)
                : LLVMBuildSDiv(x->bld, a, b, "");
         break;
      case nir_op_udiv: {
         if (LLVMGetIntTypeWidth(LLVMTypeOf(a)) == 64) {
            LLVMValueRef rem64;
            emit_udivrem64(x, a, b, &r, &rem64);
         } else {
            r = LLVMBuildUDiv(x->bld, a, b, "");
         }
         break;
      }
      case nir_op_imod: {
         /* NIR imod is the modulus with the sign of the divisor
          * (floored), not SRem's sign-of-dividend result.
          * Mirror gallivm's do_int_mod (use_src2_sign): take
          * srem, and where the remainder is nonzero and the
          * operands' signs differ, add the divisor back.
          * Branchless (see nir_op_bcsel).  This is the
          * cooperative-matrix tensor-layout REPEAT/MIRROR
          * coordinate wrap, whose coordinates go negative. */
         LLVMValueRef rem =
            LLVMGetIntTypeWidth(LLVMTypeOf(a)) == 64
               ? emit_idivrem64(x, a, b, false)
               : LLVMBuildSRem(x->bld, a, b, "");
         LLVMValueRef zero = LLVMConstInt(LLVMTypeOf(a), 0, false);
         LLVMValueRef ne = LLVMBuildICmp(x->bld, LLVMIntNE, rem,
                                         zero, "");
         LLVMValueRef sd = LLVMBuildXor(
            x->bld, LLVMBuildICmp(x->bld, LLVMIntSLT, a, zero, ""),
            LLVMBuildICmp(x->bld, LLVMIntSLT, b, zero, ""), "");
         LLVMValueRef adj = LLVMBuildAnd(x->bld, ne, sd, "");
         r = emit_blend_int(x, adj,
                            LLVMBuildAdd(x->bld, rem, b, ""), rem);
         break;
      }
      case nir_op_irem:
         r = LLVMGetIntTypeWidth(LLVMTypeOf(a)) == 64
                ? emit_idivrem64(x, a, b, false)
                : LLVMBuildSRem(x->bld, a, b, "");
         break;
      case nir_op_umod: {
         if (LLVMGetIntTypeWidth(LLVMTypeOf(a)) == 64) {
            LLVMValueRef quot64;
            emit_udivrem64(x, a, b, &quot64, &r);
         } else {
            r = LLVMBuildURem(x->bld, a, b, "");
         }
         break;
      }
      case nir_op_bit_count: {
         /* ctpop returns at the source width, but the def width
          * is independent (maint9: 32-bit result over an
          * 8/16/64-bit base); normalize to the def width --
          * the count is non-negative, so widening zero-extends
          * and narrowing truncates a value that fits.  Leaving
          * the source width in the def made consumers and
          * cs_store read/store the wrong width verbatim. */
         LLVMTypeRef ty[1] = { LLVMTypeOf(a) };
         LLVMValueRef decl = intrinsic_decl(x, "llvm.ctpop", ty, 1);
         if (!decl) { xlate_fail(x, "ctpop unavailable"); return; }
         LLVMValueRef args[1] = { a };
         r = LLVMBuildCall2(x->bld, LLVMFunctionType(LLVMTypeOf(a), ty, 1,
                                                     false),
                            decl, args, 1, "");
         const unsigned rw = LLVMGetIntTypeWidth(LLVMTypeOf(r));
         if (rw < def->bit_size)
            r = LLVMBuildZExt(x->bld, r, int_type(x, def->bit_size), "");
         else if (rw > def->bit_size)
            r = LLVMBuildTrunc(x->bld, r, int_type(x, def->bit_size), "");
         break;
      }
      case nir_op_ufind_msb:
      case nir_op_ifind_msb: {
         /* findMSB: (width-1) - ctlz(v), with v = a (unsigned) or
          * ~a for negative signed inputs; ctlz(0) = width yields
          * the required -1. */
         LLVMValueRef v = a;
         if (op == nir_op_ifind_msb) {
            LLVMValueRef neg = LLVMBuildICmp(x->bld, LLVMIntSLT, a,
                                             LLVMConstInt(LLVMTypeOf(a), 0,
                                                          false), "");
            v = LLVMBuildSelect(x->bld, neg, LLVMBuildNot(x->bld, a, ""),
                                a, "");
         }
         const unsigned w = LLVMGetIntTypeWidth(LLVMTypeOf(a));
         LLVMTypeRef ty[1] = { LLVMTypeOf(a) };
         LLVMValueRef decl = intrinsic_decl(x, "llvm.ctlz", ty, 1);
         if (!decl) { xlate_fail(x, "ctlz unavailable"); return; }
         LLVMTypeRef fty = LLVMFunctionType(
            LLVMTypeOf(a),
            (LLVMTypeRef[]){ LLVMTypeOf(a), LLVMInt1TypeInContext(x->ctx) },
            2, false);
         LLVMValueRef args[2] = { v, LLVMConstInt(LLVMInt1TypeInContext(x->ctx),
                                                  0, false) };
         LLVMValueRef clz = LLVMBuildCall2(x->bld, fty, decl, args, 2, "");
         r = LLVMBuildSub(x->bld,
                          LLVMConstInt(LLVMTypeOf(a), w - 1, false), clz, "");
         /* Normalize to the def width (32 by the opcode type,
          * over an 8/16/64-bit source): the result can be -1,
          * so widening sign-extends -- a trunc to 32 of an
          * i8/i16 value was invalid IR, and of an i64 value
          * only accidentally the def width. */
         const unsigned rw = LLVMGetIntTypeWidth(LLVMTypeOf(r));
         if (rw < def->bit_size)
            r = LLVMBuildSExt(x->bld, r, int_type(x, def->bit_size), "");
         else if (rw > def->bit_size)
            r = LLVMBuildTrunc(x->bld, r, int_type(x, def->bit_size), "");
         break;
      }
      case nir_op_bitfield_reverse: {
         /* llvm.bitreverse lowers to a shift/mask network on
          * this target (no Zbb, no libcall -- measured with llc
          * at the translator's feature set), the same intrinsic
          * route as ctpop/ctlz above. */
         LLVMTypeRef ty[1] = { LLVMTypeOf(a) };
         LLVMValueRef decl = intrinsic_decl(x, "llvm.bitreverse",
                                            ty, 1);
         if (!decl) { xlate_fail(x, "bitreverse unavailable"); return; }
         LLVMValueRef args[1] = { a };
         r = LLVMBuildCall2(x->bld, LLVMFunctionType(LLVMTypeOf(a),
                                                     ty, 1, false),
                            decl, args, 1, "");
         break;
      }
      case nir_op_find_lsb: {
         /* findLSB: the count of trailing zeros, with the zero
          * input mapped to -1 (blended branchlessly, like imin).
          * NOT llvm.cttz: on this target (no Zbb) the backend
          * lowers cttz to a de Bruijn table lookup -- an lbu from
          * a .rodata constant pool addressed through %hi/%lo
          * relocations, and codegen rejects any module carrying
          * .rela.text (measured with llc at the translator's
          * feature set; ctlz/ctpop/bitreverse all expand to pure
          * shift/mask networks, which is why find_msb, bit_count
          * and bitfield_reverse never hit this).  Construct the
          * count from ctpop instead: for a != 0, ctpop((a & -a) - 1)
          * counts exactly the zeros below the lowest set bit; for
          * a == 0 the expression yields the width, which the blend
          * below replaces with -1. */
         LLVMTypeRef ty[1] = { LLVMTypeOf(a) };
         LLVMValueRef decl = intrinsic_decl(x, "llvm.ctpop", ty, 1);
         if (!decl) { xlate_fail(x, "ctpop unavailable"); return; }
         LLVMValueRef lowbit = LLVMBuildAnd(
            x->bld, a, LLVMBuildNeg(x->bld, a, ""), "");
         LLVMValueRef below = LLVMBuildSub(
            x->bld, lowbit,
            LLVMConstInt(LLVMTypeOf(a), 1, false), "");
         LLVMValueRef args[1] = { below };
         LLVMValueRef tz = LLVMBuildCall2(
            x->bld, LLVMFunctionType(LLVMTypeOf(a), ty, 1, false),
            decl, args, 1, "");
         LLVMValueRef is_zero = LLVMBuildICmp(
            x->bld, LLVMIntEQ, a,
            LLVMConstInt(LLVMTypeOf(a), 0, false), "");
         r = emit_blend_int(
            x, is_zero,
            LLVMConstInt(LLVMTypeOf(a), ~0ull, false), tz);
         /* Normalize to the def width as in find_msb above:
          * -1 on the zero input, so widening sign-extends. */
         const unsigned rw = LLVMGetIntTypeWidth(LLVMTypeOf(r));
         if (rw < def->bit_size)
            r = LLVMBuildSExt(x->bld, r, int_type(x, def->bit_size), "");
         else if (rw > def->bit_size)
            r = LLVMBuildTrunc(x->bld, r, int_type(x, def->bit_size), "");
         break;
      }
      case nir_op_umul_high:
      case nir_op_imul_high: {
         /* The high half of the widening multiply, computed at
          * twice the operand width and shifted down -- gallivm's
          * construction.  8/16-bit operands extend to 32 bits,
          * where the full product fits exactly, and the high
          * half is the product shifted down by the operand
          * width.  At 64 bits the widening multiply would be an
          * i128 libcall (__multi3) on this target, so the high
          * half is decomposed over 32-bit halves (each partial
          * product is an i64 multiply of zero-extended halves,
          * which the backend expands without a libcall), with
          * the standard sign correction for the signed form:
          * hi_s = hi_u - (a < 0 ? b : 0) - (b < 0 ? a : 0). */
         const unsigned w = alu->src[0].src.ssa->bit_size;
         const bool sign = op == nir_op_imul_high;
         /* Operands at exactly the operand width, whatever
          * lane form the producer left them in. */
         if (LLVMGetIntTypeWidth(LLVMTypeOf(a)) != w)
            a = LLVMGetIntTypeWidth(LLVMTypeOf(a)) > w
                   ? LLVMBuildTrunc(x->bld, a, int_type(x, w), "")
                   : LLVMBuildZExt(x->bld, a, int_type(x, w), "");
         if (LLVMGetIntTypeWidth(LLVMTypeOf(b)) != w)
            b = LLVMGetIntTypeWidth(LLVMTypeOf(b)) > w
                   ? LLVMBuildTrunc(x->bld, b, int_type(x, w), "")
                   : LLVMBuildZExt(x->bld, b, int_type(x, w), "");
         if (w == 64) {
            LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
            LLVMTypeRef i32 = int_type(x, 32);
            LLVMValueRef a0 = LLVMBuildZExt(
               x->bld, LLVMBuildTrunc(x->bld, a, i32, ""), i64, "");
            LLVMValueRef b0 = LLVMBuildZExt(
               x->bld, LLVMBuildTrunc(x->bld, b, i32, ""), i64, "");
            LLVMValueRef a1 = LLVMBuildLShr(
               x->bld, a, LLVMConstInt(i64, 32, false), "");
            LLVMValueRef b1 = LLVMBuildLShr(
               x->bld, b, LLVMConstInt(i64, 32, false), "");
            LLVMValueRef p0 = LLVMBuildMul(x->bld, a0, b0, "");
            LLVMValueRef p1 = LLVMBuildMul(x->bld, a0, b1, "");
            LLVMValueRef p2 = LLVMBuildMul(x->bld, a1, b0, "");
            LLVMValueRef p3 = LLVMBuildMul(x->bld, a1, b1, "");
            LLVMValueRef mask = LLVMConstInt(i64, 0xFFFFFFFFull, false);
            LLVMValueRef carry = LLVMBuildLShr(
               x->bld,
               LLVMBuildAdd(
                  x->bld,
                  LLVMBuildAdd(
                     x->bld,
                     LLVMBuildLShr(x->bld, p0,
                                   LLVMConstInt(i64, 32, false), ""),
                     LLVMBuildAnd(x->bld, p1, mask, ""), ""),
                  LLVMBuildAnd(x->bld, p2, mask, ""), ""),
               LLVMConstInt(i64, 32, false), "");
            r = LLVMBuildAdd(
               x->bld,
               LLVMBuildAdd(
                  x->bld,
                  LLVMBuildAdd(x->bld, p3,
                               LLVMBuildLShr(x->bld, p1,
                                             LLVMConstInt(i64, 32, false),
                                             ""), ""),
                  LLVMBuildLShr(x->bld, p2,
                                LLVMConstInt(i64, 32, false), ""), ""),
               carry, "");
            if (sign) {
               LLVMValueRef na = LLVMBuildAShr(
                  x->bld, a, LLVMConstInt(i64, 63, false), "");
               LLVMValueRef nb = LLVMBuildAShr(
                  x->bld, b, LLVMConstInt(i64, 63, false), "");
               r = LLVMBuildSub(
                  x->bld,
                  LLVMBuildSub(x->bld, r,
                               LLVMBuildAnd(x->bld, b, na, ""), ""),
                  LLVMBuildAnd(x->bld, a, nb, ""), "");
            }
            break;
         }
         if (w != 8 && w != 16 && w != 32) {
            xlate_fail(x, "mul_high outside carried widths");
            return;
         }
         const unsigned pw = w == 32 ? 64 : 32;
         LLVMTypeRef pty = int_type(x, pw);
         LLVMValueRef ea = sign ? LLVMBuildSExt(x->bld, a, pty, "")
                                : LLVMBuildZExt(x->bld, a, pty, "");
         LLVMValueRef eb = sign ? LLVMBuildSExt(x->bld, b, pty, "")
                                : LLVMBuildZExt(x->bld, b, pty, "");
         LLVMValueRef prod = LLVMBuildMul(x->bld, ea, eb, "");
         LLVMValueRef hi = sign
            ? LLVMBuildAShr(x->bld, prod,
                            LLVMConstInt(pty, w, false), "")
            : LLVMBuildLShr(x->bld, prod,
                            LLVMConstInt(pty, w, false), "");
         r = LLVMBuildTrunc(x->bld, hi, int_type(x, w), "");
         break;
      }
      case nir_op_isign: {
         /* Compute at the def's own width: an i32 -1 in a
          * 64-bit slot zero-extends to 0x00000000FFFFFFFF, and
          * in an 8/16-bit def it is read verbatim by widening
          * consumers (u2u32 zero-extending an already-i32 -1 is
          * the identity, not 0x0000FFFF) and stored at the
          * wrong width by cs_store.  The def width is the
          * source width for this op. */
         LLVMTypeRef rty = int_type(x, def->bit_size);
         LLVMValueRef zero = LLVMConstInt(LLVMTypeOf(a), 0, false);
         LLVMValueRef gt = LLVMBuildZExt(
            x->bld, LLVMBuildICmp(x->bld, LLVMIntSGT, a, zero, ""),
            rty, "");
         LLVMValueRef lt = LLVMBuildZExt(
            x->bld, LLVMBuildICmp(x->bld, LLVMIntSLT, a, zero, ""),
            rty, "");
         r = LLVMBuildSub(x->bld, gt, lt, "");
         break;
      }
      case nir_op_iabs: {
         LLVMValueRef neg = LLVMBuildICmp(
            x->bld, LLVMIntSLT, a, LLVMConstInt(LLVMTypeOf(a), 0, false),
            "");
         r = LLVMBuildSelect(x->bld, neg, LLVMBuildNeg(x->bld, a, ""), a,
                             "");
         break;
      }
      case nir_op_unpack_64_2x32_split_x:
      case nir_op_unpack_64_2x32_split_y: {
         /* The two halves of the 64-bit source as i32 lane
          * values: x is the low word verbatim, y the high word
          * shifted down -- lane-half moves in the i64 def model. */
         if (op == nir_op_unpack_64_2x32_split_y)
            r = LLVMBuildTrunc(
               x->bld,
               LLVMBuildLShr(x->bld, a,
                             LLVMConstInt(LLVMTypeOf(a), 32, false),
                             ""),
               int_type(x, 32), "");
         else
            r = LLVMBuildTrunc(x->bld, a, int_type(x, 32), "");
         break;
      }
      case nir_op_pack_64_2x32_split: {
         /* (src1 << 32) | src0 over the two 32-bit sources,
          * normalized to i32 first (the lane storage form may be
          * wider), then widened into the 64-bit result. */
         LLVMValueRef lo = a, hi = b;
         if (LLVMGetIntTypeWidth(LLVMTypeOf(lo)) > 32)
            lo = LLVMBuildTrunc(x->bld, lo, int_type(x, 32), "");
         else if (LLVMGetIntTypeWidth(LLVMTypeOf(lo)) < 32)
            lo = LLVMBuildZExt(x->bld, lo, int_type(x, 32), "");
         if (LLVMGetIntTypeWidth(LLVMTypeOf(hi)) > 32)
            hi = LLVMBuildTrunc(x->bld, hi, int_type(x, 32), "");
         else if (LLVMGetIntTypeWidth(LLVMTypeOf(hi)) < 32)
            hi = LLVMBuildZExt(x->bld, hi, int_type(x, 32), "");
         r = LLVMBuildOr(
            x->bld,
            LLVMBuildZExt(x->bld, lo, int_type(x, 64), ""),
            LLVMBuildShl(x->bld,
                         LLVMBuildZExt(x->bld, hi, int_type(x, 64), ""),
                         LLVMConstInt(int_type(x, 64), 32, false), ""),
            "");
         break;
      }
      case nir_op_b2b1:
         /* Bools live in i32 lanes as clean 0/1 values (the
          * comparison cases above); b2b1 is the identity on that
          * form up to the nonzero test, which also covers a
          * 1-bit source lane verbatim. */
         r = LLVMBuildZExt(
            x->bld,
            LLVMBuildICmp(x->bld, LLVMIntNE, a,
                          LLVMConstInt(LLVMTypeOf(a), 0, false), ""),
            int_type(x, 32), "");
         break;
      case nir_op_b2b32:
         /* The 32-bit bool form: native gallivm sign-extends
          * the i1, so true is 0xFFFFFFFF, not 1 -- bitwise
          * consumers (the RT traversal and memory-model shared
          * bool stores) depend on the all-ones pattern.  With
          * lane bools carried as clean 0/1 that is
          * sub(0, zext(a != 0)), not the identity. */
         r = LLVMBuildSub(
            x->bld, LLVMConstInt(int_type(x, 32), 0, false),
            LLVMBuildZExt(
               x->bld,
               LLVMBuildICmp(x->bld, LLVMIntNE, a,
                             LLVMConstInt(LLVMTypeOf(a), 0, false), ""),
               int_type(x, 32), ""),
            "");
         break;
      default:
         xlate_fail(x, "alu op outside S2 subset");
         return;
      }
      if (!r) {
         xlate_fail(x, "alu lowering failed");
         return;
      }
      if (!out_float && def->bit_size != 1 &&
          LLVMGetTypeKind(LLVMTypeOf(r)) == LLVMIntegerTypeKind &&
          LLVMGetIntTypeWidth(LLVMTypeOf(r)) != def->bit_size) {
         /* Width-normalization class guard: a def's components
          * are consumed verbatim (def_comp_as returns the
          * producer value; only the slotted reload truncates),
          * so an integer result must leave this switch at
          * exactly the def width -- producers that compute at
          * the source or lane width instead (bit_count over a
          * narrower/wider base, isign/find_msb/find_lsb at i32,
          * ineg/inot masked in an i32 lane) otherwise corrupt
          * widening consumers and cs_store's element width.
          * Those cases normalize in place where the extension
          * kind is op-specific (sign for find_msb/find_lsb);
          * this guard keeps the class dead for any producer
          * that forgets: trunc when wider, zext when narrower.
          * 1-bit defs are excluded (i32 0/1 lanes by design),
          * as are float results (f16 narrows just below). */
         const unsigned rw = LLVMGetIntTypeWidth(LLVMTypeOf(r));
         r = rw > def->bit_size
                ? LLVMBuildTrunc(x->bld, r, int_type(x, def->bit_size),
                                 "")
                : LLVMBuildZExt(x->bld, r, int_type(x, def->bit_size),
                                "");
      }
      if (def->bit_size == 16 && out_float &&
          LLVMTypeOf(r) == f32_type(x)) {
         /* 16-bit float result: the switch computed at f32 on
          * widened sources -- the same promotion gallivm uses,
          * and exact for +,-,*,/ and the selects by the
          * double-rounding bound at these widths -- so round
          * back to half and store the raw i16 bits (16-bit float
          * defs are carried as i16 patterns, is_float=false). */
         r = f32_to_f16_bits(x, r);
      }
      comps[c] = r;
   }
   def_set(x, def, comps, ncomp, out_float && def->bit_size != 16);
}

/* ------------------------------------------------------------------ */
/* Function translation + codegen.                                    */
/* ------------------------------------------------------------------ */

/* Record one leaf IO slot (a scalar/vector/matrix member of a
 * possibly nested struct/array variable): float-ness always, and
 * for FS inputs the interpolation mode, using the same mapping as
 * the flat-variable path (lp_create_fs_state's: NONE on a
 * non-integer, non-color input is PERSPECTIVE). */
static void
collect_io_leaf(struct lgpu_xlate *x, nir_variable *var,
                unsigned slot, enum glsl_base_type bt, bool is_in)
{
   if (slot >= LGPU_MAX_SLOTS)
      return;
   if (is_in) {
      x->in_is_float[slot] =
         bt == GLSL_TYPE_FLOAT || bt == GLSL_TYPE_FLOAT16;
      /* 64-bit float inputs (xlate B-F64IN): recorded separately
       * because in_is_float drives the 32-bit interp path; a double
       * leaf is not-float there and its load packs two channels. */
      x->in_is_double[slot] = bt == GLSL_TYPE_DOUBLE;
      if (x->stage != MESA_SHADER_FRAGMENT)
         return;
      unsigned mode = 0;
      switch (var->data.interpolation) {
      case INTERP_MODE_FLAT:
         mode = LGPU_INTERP_MODE_FLAT;
         break;
      case INTERP_MODE_NOPERSPECTIVE:
         mode = LGPU_INTERP_MODE_NOPERSPECTIVE;
         break;
      case INTERP_MODE_NONE:
         if (glsl_base_type_is_integer(bt) || var->data.per_primitive ||
             var->data.location == VARYING_SLOT_COL0 ||
             var->data.location == VARYING_SLOT_COL1)
            mode = LGPU_INTERP_MODE_FLAT;
         break;
      case INTERP_MODE_SMOOTH:
      default:
         break;
      }
      if (var->data.centroid)
         mode |= LGPU_INTERP_MODE_CENTROID;
      if (var->data.sample)
         mode |= LGPU_INTERP_MODE_AT_SAMPLE;
      x->in_interp_mode[slot] = (int8_t)mode;
   } else {
      x->out_is_float[slot] =
         bt == GLSL_TYPE_FLOAT || bt == GLSL_TYPE_FLOAT16;
      /* 64-bit float outputs (Landing 2): recorded separately
       * like in_is_double; a double leaf's store splits lo/hi
       * across two record channels (xlate_store_output). */
      x->out_is_double[slot] = bt == GLSL_TYPE_DOUBLE;
   }
}

static void
collect_io_walk(struct lgpu_xlate *x, nir_variable *var,
                const struct glsl_type *type, unsigned slot, bool is_in)
{
   if (glsl_type_is_struct_or_ifc(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); i++) {
         const struct glsl_type *ft = glsl_get_struct_field(type, i);
         collect_io_walk(x, var, ft, slot, is_in);
         slot += glsl_count_attribute_slots(ft, false);
      }
      return;
   }
   if (glsl_type_is_array(type)) {
      const struct glsl_type *et = glsl_get_array_element(type);
      const unsigned eslots = glsl_count_attribute_slots(et, false);
      for (unsigned i = 0; i < glsl_get_length(type); i++) {
         collect_io_walk(x, var, et, slot, is_in);
         slot += eslots;
      }
      return;
   }
   const enum glsl_base_type bt = glsl_get_base_type(type);
   const unsigned nslots = glsl_count_attribute_slots(type, false);
   for (unsigned i = 0; i < nslots; i++)
      collect_io_leaf(x, var, slot + i, bt, is_in);
}

/* Record a compact scalar-array var's element channel stride
 * at its base slot (see in/out_compact_chans). */
static void
collect_compact(struct lgpu_xlate *x, nir_variable *var,
                unsigned slot, bool is_in)
{
   if (!var->data.compact || slot >= LGPU_MAX_SLOTS ||
       !glsl_type_is_array(var->type))
      return;
   const struct glsl_type *et = glsl_get_array_element(var->type);
   if (!glsl_type_is_scalar(et))
      return;
   const unsigned chans =
      glsl_get_base_type(et) == GLSL_TYPE_DOUBLE ? 2 : 1;
   if (is_in)
      x->in_compact_chans[slot] = chans;
   else
      x->out_compact_chans[slot] = chans;
}

static void
collect_io_info(struct lgpu_xlate *x)
{
   memset(x->in_interp_mode, -1, sizeof(x->in_interp_mode));
   nir_foreach_shader_in_variable(var, x->nir) {
      const unsigned slot = var->data.driver_location;
      /* Arrayed IO at patch/GS stages (per-vertex inputs): the outer
       * array dimension is the vertex axis, not slot space; the
       * element type carries the slots (nir_is_arrayed_io, the
       * same strip nir_lower_io and nir_gather_info apply). */
      const struct glsl_type *type = var->type;
      if ((lgpu_stage_patch(x->stage) ||
           x->stage == MESA_SHADER_GEOMETRY) &&
          nir_is_arrayed_io(var, x->nir->info.stage))
         type = glsl_get_array_element(type);
      const unsigned slots = nir_variable_count_slots(var, type);
      if (slot + slots > x->declared_input_slots)
         x->declared_input_slots = slot + slots;
      if (slot >= LGPU_MAX_SLOTS)
         continue;
      for (unsigned k = 0; k < slots && slot + k < LGPU_MAX_SLOTS; k++)
         x->in_is_patch[slot + k] = var->data.patch;
      collect_compact(x, var, slot, true);
      if (x->stage == MESA_SHADER_FRAGMENT &&
          var->data.location == VARYING_SLOT_POS) {
         x->in_is_float[slot] = true;
         x->in_is_position[slot] = true;
         continue;
      }
      collect_io_walk(x, var, type, slot, true);
   }
   nir_foreach_shader_out_variable(var, x->nir) {
      const unsigned slot = var->data.driver_location;
      const struct glsl_type *type = var->type;
      if ((lgpu_stage_patch(x->stage) ||
           x->stage == MESA_SHADER_MESH) &&
          nir_is_arrayed_io(var, x->nir->info.stage))
         /* Mesh outputs: the outer array dimension is the
          * vertex/primitive axis, not slot space (as TCS
          * per-vertex outputs). A non-arrayed mesh output (the
          * NV primitive-indices flat array) keeps its full type
          * here and is refused at the install gate. */
         type = glsl_get_array_element(type);
      const unsigned slots = nir_variable_count_slots(var, type);
      if (slot + slots > x->declared_output_slots)
         x->declared_output_slots = slot + slots;
      if (slot >= LGPU_MAX_SLOTS)
         continue;
      collect_compact(x, var, slot, false);
      collect_io_walk(x, var, type, slot, false);
   }
}

/* ------------------------------------------------------------------ */
/* Control flow (S4).                                                 */
/*                                                                    */
/* The walker emits one LLVM basic block per NIR block, in CF-list    */
/* order. SSA defs used outside their defining block (and all phi     */
/* defs) are demoted to entry-block stack slots holding i64 bit       */
/* patterns; phi copies are emitted as edge stores on every incoming  */
/* edge. Reconvergence follows the compiler-owned discipline of the   */
/* spec (section 5.2): a structural prepass computes each if's        */
/* reconvergence block — its merge block, or the enclosing loop's     */
/* exit (an arm escapes by break) or header (by continue) — and the   */
/* branch site emits a setrecon naming that block through a unique    */
/* asm label defined at the block's head. codegen() patches every    */
/* emitted setrecon lands exactly on one of those labels.             */
/* ------------------------------------------------------------------ */

struct lgpu_cf_ctx {
   nir_block *loop_header;
   nir_block *loop_exit;
   nir_block *continue_target;
};

static bool
cf_add_phi_edge(struct lgpu_xlate *x, nir_block *pred, nir_def *phi,
                nir_def *src)
{
   if (x->nr_phi_edges == x->cap_phi_edges) {
      const unsigned ncap = x->cap_phi_edges ? x->cap_phi_edges * 2 : 64;
      void *p = realloc(x->phi_edges, ncap * sizeof(*x->phi_edges));
      if (!p)
         return false;
      x->phi_edges = p;
      x->cap_phi_edges = ncap;
   }
   x->phi_edges[x->nr_phi_edges].pred = pred;
   x->phi_edges[x->nr_phi_edges].phi = phi;
   x->phi_edges[x->nr_phi_edges].src = src;
   x->nr_phi_edges++;
   return true;
}

/* One label per arrival BLOCK, shared by every site slot that
 * targets it (merge, break and continue slots alike).  Several
 * ifs commonly reconverge at the same block (an if at the end of
 * an arm merges where the enclosing if merges; nested elect-break
 * ifs share a loop exit).  With a distinct label nop per site at
 * the block head, the mask-stack arrival cascade pops frames in
 * stack order but walks the label nops in emission order: when
 * the two orders disagree, a frame whose recon PC sits behind
 * the current PC never arrives, and the code after the block
 * runs under that frame's un-restored mask (reconvergence
 * maximal Fail shape: final ballot under the last elect-peeling
 * lane only).  A shared label gives every such frame the same
 * arrival PC, so the cascade pops them all there. */
static unsigned
cf_label_for_block(struct lgpu_xlate *x, nir_block *target)
{
   if (!target)
      return 0;
   for (unsigned i = 0; i < x->nr_recon_sites; i++) {
      const struct lgpu_recon_site *site = &x->recon_sites[i];
      if (site->target == target)
         return site->label;
      if (site->break_target == target)
         return site->break_label;
      if (site->continue_target == target)
         return site->continue_label;
   }
   return ++x->next_label;
}

static bool
cf_add_site(struct lgpu_xlate *x, nir_if *if_node, nir_block *target,
            nir_block *break_target, nir_block *continue_target)
{
   if (x->nr_recon_sites == x->cap_recon_sites) {
      const unsigned ncap = x->cap_recon_sites ? x->cap_recon_sites * 2 : 32;
      void *p = realloc(x->recon_sites, ncap * sizeof(*x->recon_sites));
      if (!p)
         return false;
      x->recon_sites = p;
      x->cap_recon_sites = ncap;
   }
   /* Labels are resolved against the sites recorded so far, so
    * resolve them before appending this one. */
   const unsigned label = cf_label_for_block(x, target);
   const unsigned break_label = cf_label_for_block(x, break_target);
   const unsigned continue_label =
      cf_label_for_block(x, continue_target);
   struct lgpu_recon_site *site = &x->recon_sites[x->nr_recon_sites++];
   site->if_node = if_node;
   site->target = target;
   site->break_target = break_target;
   site->continue_target = continue_target;
   site->label = label;
   site->break_label = break_label;
   site->continue_label = continue_label;
   return true;
}

static struct lgpu_recon_site *
cf_find_site(struct lgpu_xlate *x, nir_if *if_node)
{
   for (unsigned i = 0; i < x->nr_recon_sites; i++)
      if (x->recon_sites[i].if_node == if_node)
         return &x->recon_sites[i];
   return NULL;
}

/* The block control reaches after `node` in its CF list: the next
 * block node, or the list's continuation block when the node is
 * last (an if at the end of a loop body merges at the header, an if
 * at the end of an arm at the arm's merge). NULL on structural
 * surprises (an if/loop immediately following), which decline. */
static nir_block *
cf_next_block(struct exec_list *list, nir_cf_node *node, nir_block *cont)
{
   nir_cf_node *next = nir_cf_node_next(node);
   if (!next)
      return cont;
   if (next->type == nir_cf_node_block)
      return nir_cf_node_as_block(next);
   return NULL;
}

static bool
cf_scan_list(struct lgpu_xlate *x, struct exec_list *list, nir_block *cont,
             unsigned depth, nir_block *loop_continue, nir_block *loop_exit)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *f = nir_cf_node_as_if(node);
         nir_block *merge = cf_next_block(list, node, cont);
         if (!merge) {
            xlate_fail(x, "if without a merge block");
            return false;
         }
         if (!cf_scan_list(x, &f->then_list, merge, depth, loop_continue,
                           loop_exit) ||
             !cf_scan_list(x, &f->else_list, merge, depth, loop_continue,
                           loop_exit))
            return false;
         /* The frame always reconverges at the merge; arms that
          * can escape the loop additionally name the exit/continue
          * point as escape points (setrecon.break/.continue, pinned
          * 2026-12-25), where escaped lanes park until the
          * remaining lanes arrive.  Naming only the escape point
          * (the previous form) deferred the other arm until the
          * loop ended, so a partial escape -- arm lanes split
          * between breaking out and falling through to the merge
          * -- ran the merge code without the deferred arm. */
         /* Every if inside a loop names both escape points, even
          * when neither arm escapes: the interpreter uses them to
          * tell a frame whose deferred lanes are still in this
          * loop (and may yet arrive at its exit/continue point, so parked
          * escaped lanes must wait for them) from a frame outside
          * the loop, whose deferred arm will never reach this
          * exit and must not hold parked lanes back. */
         nir_block *break_target = depth > 0 ? loop_exit : NULL;
         nir_block *continue_target = depth > 0 ? loop_continue : NULL;
         if (!cf_add_site(x, f, merge, break_target, continue_target)) {
            xlate_fail(x, "out of memory (recon sites)");
            return false;
         }
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         nir_block *header = nir_loop_first_block(loop);
         nir_block *exit = cf_next_block(list, node, cont);
         if (!exit) {
            xlate_fail(x, "loop without an exit block");
            return false;
         }
         /* Continue jumps land on the continue construct when the
          * loop has one (the walker's continue target), else the
          * header: the escape point must name that block, or
          * continued lanes execute the construct alone and park
          * at the header while the remaining lanes are still in
          * the body. */
         nir_block *cont_block =
            nir_loop_has_continue_construct(loop)
               ? nir_loop_first_continue_block(loop)
               : header;
         if (!cf_scan_list(x, &loop->body, header, depth + 1,
                           cont_block, exit))
            return false;
         if (nir_loop_has_continue_construct(loop) &&
             !cf_scan_list(x, &loop->continue_list, header, depth + 1,
                           cont_block, exit))
            return false;
      }
   }
   return true;
}

static bool
cf_prepass(struct lgpu_xlate *x, nir_function_impl *impl)
{
   free(x->def_block); free(x->def_slotted); free(x->def_slots);
   free(x->def_bit_size); free(x->def_ncomp); free(x->regs);
   x->def_block = malloc(LGPU_MAX_DEFS * sizeof(int));
   x->def_slotted = calloc(LGPU_MAX_DEFS, sizeof(bool));
   x->def_slots = calloc(LGPU_MAX_DEFS * NIR_MAX_VEC_COMPONENTS,
                         sizeof(LLVMValueRef));
   x->def_bit_size = calloc(LGPU_MAX_DEFS, sizeof(uint8_t));
   x->def_ncomp = calloc(LGPU_MAX_DEFS, sizeof(uint8_t));
   if (!x->def_block || !x->def_slotted || !x->def_slots ||
       !x->def_bit_size || !x->def_ncomp) {
      xlate_fail(x, "out of memory (cf prepass)");
      return false;
   }
   x->regs = calloc(LGPU_MAX_DEFS, sizeof(*x->regs));
   if (!x->regs) {
      xlate_fail(x, "out of memory (regs)");
      return false;
   }
   /* M5: record array-register geometry (decl_reg defs). */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_decl_reg)
            continue;
         const unsigned elems = nir_intrinsic_num_array_elems(intr);
         if (elems == 0 || intr->def.index >= LGPU_MAX_DEFS)
            continue;
         struct lgpu_reg *r = &x->regs[intr->def.index];
         r->elems = elems;
         r->comps = nir_intrinsic_num_components(intr);
         r->bit_size = nir_intrinsic_bit_size(intr);
         r->present = true;
      }
   }
   for (unsigned i = 0; i < LGPU_MAX_DEFS; i++)
      x->def_block[i] = -1;

   /* Pass 1: defining block of every SSA def. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def && def->index < LGPU_MAX_DEFS) {
            x->def_block[def->index] = (int)block->index;
            x->def_bit_size[def->index] = def->bit_size;
            x->def_ncomp[def->index] = def->num_components;
         }
      }
   }

   /* Pass 2: a def used from a different block than its defining
    * block is demoted to a stack slot. Phi sources are handled with
    * the phi edges below (their use block is the predecessor). */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || def->index >= LGPU_MAX_DEFS)
            continue;
         nir_foreach_use_including_if(src, def) {
            if (nir_src_is_if(src)) {
               nir_if *f = nir_src_use_if(src);
               nir_cf_node *prev = nir_cf_node_prev(&f->cf_node);
               nir_block *use_block =
                  prev && prev->type == nir_cf_node_block
                     ? nir_cf_node_as_block(prev)
                     : NULL;
               if (!use_block || use_block->index != block->index)
                  x->def_slotted[def->index] = true;
               continue;
            }
            nir_instr *parent = nir_src_use_instr(src);
            if (parent->type == nir_instr_type_phi)
               continue;
            if (parent->block->index != block->index)
               x->def_slotted[def->index] = true;
         }
      }
   }

   /* Phi defs are always slotted; record their incoming edges. A
    * phi source defined outside the predecessor block is slotted
    * too (the edge store reads it at the end of the predecessor). */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_phi)
            continue;
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         nir_def *pd = &phi->def;
         if (pd->index >= LGPU_MAX_DEFS) {
            xlate_fail(x, "phi def index out of range");
            return false;
         }
         x->def_slotted[pd->index] = true;
         struct lgpu_def *d = &x->defs[pd->index];
         d->ncomp = pd->num_components;
         d->bit_size = pd->bit_size;
         d->is_float = false;
         d->valid = true;
         nir_foreach_phi_src(src, phi) {
            if (!cf_add_phi_edge(x, src->pred, pd, src->src.ssa)) {
               xlate_fail(x, "out of memory (phi edges)");
               return false;
            }
            nir_def *sd = src->src.ssa;
            if (sd->index < LGPU_MAX_DEFS && x->def_block[sd->index] >= 0 &&
                x->def_block[sd->index] != (int)src->pred->index)
               x->def_slotted[sd->index] = true;
         }
      }
   }

   /* Reconvergence sites for every conditional branch. */
   if (!cf_scan_list(x, &impl->body, NULL, 0, NULL, NULL))
      return false;
   return !x->fail;
}

static void
emit_setrecon_one(struct lgpu_xlate *x, unsigned funct7, unsigned label)
{
   if (x->opt_setrecon_wide) {
      const unsigned wide_f7 =
         funct7 == LGPU_SETRECON_BREAK_FUNCT7
            ? LGPU_SETRECON_BREAK_WIDE_FUNCT7
         : funct7 == LGPU_SETRECON_CONTINUE_FUNCT7
            ? LGPU_SETRECON_CONTINUE_WIDE_FUNCT7
            : LGPU_SETRECON_WIDE_FUNCT7;
      const uint32_t imm = ((label & 0x1FFF) << 12) |
                           (((label >> 13) & 0x1F) << 7);
      emit_word_asm(x, (LGPU_SETRECON_WIDE_HI_FUNCT7 << 25) | imm |
                       LGPU_OP_CUSTOM0);
      emit_word_asm(x, (wide_f7 << 25) | imm | LGPU_OP_CUSTOM0);
      return;
   }
   emit_word_asm(x, (funct7 << 25) |
                    ((label & 0x1FFF) << 12) |
                    (((label >> 13) & 0x1F) << 7) |
                    LGPU_OP_CUSTOM0);
}

static void
emit_setrecon(struct lgpu_xlate *x, struct lgpu_recon_site *site)
{
   /* Placeholder form: the imm field carries the site's label
    * number. codegen() knows every label's address from the object
    * symbol table and patches in the true offset (checking the
    * range), so no assembler expression is involved.  The merge
    * setrecon comes first (it clears any escape points armed for
    * an earlier branch), then the escape companions. */
   /* Label numbers split imm13 + rd-field bits 17:13 (the far
    * layout; rd is zero in placeholders today and only reused
    * after patching), so labels reach 262144. Labels < 8192
    * encode exactly as before. */
   emit_setrecon_one(x, LGPU_SETRECON_FUNCT7, site->label);
   if (site->break_label)
      emit_setrecon_one(x, LGPU_SETRECON_BREAK_FUNCT7,
                        site->break_label);
   if (site->continue_label)
      emit_setrecon_one(x, LGPU_SETRECON_CONTINUE_FUNCT7,
                        site->continue_label);
}

static void
begin_block(struct lgpu_xlate *x, nir_block *block)
{
   LLVMPositionBuilderAtEnd(x->bld, x->block_bb[block->index]);
   if (block->index == 0) {
      /* Entry block: allocate the cross-block SSA slots first, so a
       * recon label at the head of any block never points at an
       * alloca (the entry is never a recon target anyway). */
      for (unsigned i = 0; i < LGPU_MAX_DEFS; i++) {
         if (!x->def_slotted[i])
            continue;
         const unsigned nc = x->opt_compact_slots && x->def_ncomp[i]
            ? x->def_ncomp[i] : NIR_MAX_VEC_COMPONENTS;
         LLVMTypeRef sty = x->opt_compact_slots &&
                           x->def_bit_size[i] <= 32
            ? LLVMInt32TypeInContext(x->ctx)
            : LLVMInt64TypeInContext(x->ctx);
         for (unsigned c = 0; c < nc; c++)
            x->def_slots[i * NIR_MAX_VEC_COMPONENTS + c] =
               LLVMBuildAlloca(x->bld, sty, "");
      }
      if (x->multi_fn && x->cur_is_entry && !x->scratch_alloca) {
         /* Callees receive this base: create it before any call
          * site can be emitted, even if the entry itself never
          * touches scratch. */
         const unsigned size =
            x->nir->scratch_size ? x->nir->scratch_size : 16;
         x->scratch_alloca = LLVMBuildArrayAlloca(
            x->bld, LLVMInt8TypeInContext(x->ctx),
            LLVMConstInt(LLVMInt32TypeInContext(x->ctx), size, false),
            "");
         LLVMSetAlignment(x->scratch_alloca, 16);
      }
      /* x->tex_stage is created lazily by tex_stage_ptr. */
      if (x->regs) {
         for (unsigned i = 0; i < LGPU_MAX_DEFS; i++) {
            if (!x->regs[i].present)
               continue;
            x->regs[i].base = LLVMBuildArrayAlloca(
               x->bld, LLVMInt64TypeInContext(x->ctx),
               LLVMConstInt(LLVMInt64TypeInContext(x->ctx),
                            x->regs[i].elems * x->regs[i].comps, false),
               "");
         }
      }
   }
   /* Recon labels naming this block sit at its head: the label asm
    * defines a named symbol (checked in codegen) at the address of
    * the nop that follows it. */
   for (unsigned s = 0; s < x->nr_recon_sites; s++) {
      struct lgpu_recon_site *site = &x->recon_sites[s];
      /* Any slot (merge/break/continue) targeting this block names
       * its shared label (see cf_label_for_block): emit it once,
       * at its first occurrence in site/slot order. */
      unsigned label = 0;
      if (site->target == block)
         label = site->label;
      else if (site->break_target == block)
         label = site->break_label;
      else if (site->continue_target == block)
         label = site->continue_label;
      if (!label)
         continue;
      bool seen = false;
      for (unsigned t = 0; t < s && !seen; t++) {
         const struct lgpu_recon_site *prev = &x->recon_sites[t];
         seen = (prev->target == block && prev->label == label) ||
                (prev->break_target == block &&
                 prev->break_label == label) ||
                (prev->continue_target == block &&
                 prev->continue_label == label);
      }
      if (seen)
         continue;
      char asm_text[96];
      /* M5: the nop carries the label number as an addi-to-x0
       * immediate, making every label's encoding unique. Morton's
       * bitonic stages compile to runs of byte-identical blocks;
       * the backend's identical-block folding merged five of them
       * into a survivor and their (identical) label asms vanished
       * with the copies (48 sites, 43 labels). addi x0, x0, N is
       * an architectural nop (x0 discards the result) that both
       * interpreters execute as such, but its encoding differs
       * per label, so no two label blocks are fold-identical.
       * Labels past the addi 12-bit immediate use lui x0, label
       * (deferred batch, 2026-12-27): still one word, unique
       * encoding, architectural nop. The placeholder split
       * bounds labels to 262144. */
      if (label >= 262144) {
         xlate_fail(x, "recon label count outside M5 subset");
         return;
      }
      if (label < 2048)
         snprintf(asm_text, sizeof(asm_text),
                  "lgpu_recon_%u:\n\taddi x0, x0, %u",
                  label, label);
      else
         snprintf(asm_text, sizeof(asm_text),
                  "lgpu_recon_%u:\n\tlui x0, %u",
                  label, label);
      LLVMTypeRef asm_ty =
         LLVMFunctionType(LLVMVoidTypeInContext(x->ctx), NULL, 0, false);
      LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                              strlen(asm_text), "", 0, true,
                                              false, LLVMInlineAsmDialectATT,
                                              false);
      LLVMBuildCall2(x->bld, asm_ty, asm_val, NULL, 0, "");
   }
   x->cur_block = block;
   x->cur_terminated = false;
}

/* Phi copies for the edge pred -> target, emitted at the end of the
 * predecessor's code (before its branch).  The copies are parallel:
 * a phi source may be another phi whose slot this same edge also
 * overwrites (chained loop phis, e.g. counter = phi(0, next) with
 * next = phi(1, next + 1) -- sequential load/store pairs let the
 * counter copy read the already-updated next slot and skip an
 * iteration).  Load every source component into an SSA value
 * first, then store them all. */
static void
emit_edge_stores(struct lgpu_xlate *x, nir_block *pred, nir_block *target)
{
   unsigned n = 0;
   for (unsigned e = 0; e < x->nr_phi_edges; e++) {
      const struct lgpu_phi_edge *edge = &x->phi_edges[e];
      if (edge->pred == pred &&
          x->def_block[edge->phi->index] == (int)target->index)
         n += edge->phi->num_components;
   }
   if (!n)
      return;
   LLVMValueRef *vals = malloc(n * sizeof(*vals));
   LLVMValueRef *slots = malloc(n * sizeof(*slots));
   if (!vals || !slots) {
      free(vals);
      free(slots);
      xlate_fail(x, "out of memory (phi edge stores)");
      return;
   }
   unsigned k = 0;
   for (unsigned e = 0; e < x->nr_phi_edges; e++) {
      const struct lgpu_phi_edge *edge = &x->phi_edges[e];
      if (edge->pred != pred || x->def_block[edge->phi->index] != (int)target->index)
         continue;
      for (unsigned c = 0; c < edge->phi->num_components; c++) {
         LLVMValueRef bits = def_comp_bits(x, edge->src, c);
         if (!bits) {
            free(vals);
            free(slots);
            xlate_fail(x, "phi edge source missing");
            return;
         }
         if (x->opt_compact_slots && edge->phi->bit_size <= 32)
            bits = LLVMBuildTrunc(x->bld, bits,
                                  LLVMInt32TypeInContext(x->ctx), "");
         vals[k] = bits;
         slots[k] = x->def_slots[edge->phi->index * NIR_MAX_VEC_COMPONENTS + c];
         k++;
      }
   }
   for (unsigned i = 0; i < k; i++)
      LLVMBuildStore(x->bld, vals[i], slots[i]);
   free(vals);
   free(slots);
}

static void
terminate_block(struct lgpu_xlate *x, struct lgpu_cf_ctx *ctx,
                nir_block *fall_target)
{
   nir_block *block = x->cur_block;
   if (!block || x->cur_terminated)
      return;
   nir_instr *last = nir_block_last_instr(block);
   nir_jump_instr *jump =
      last && last->type == nir_instr_type_jump ? nir_instr_as_jump(last)
                                                : NULL;
   if (jump) {
      switch (jump->type) {
      case nir_jump_return:
         LLVMBuildBr(x->bld, x->exit_bb);
         break;
      case nir_jump_break:
         if (!ctx->loop_exit) {
            xlate_fail(x, "break outside a loop");
            return;
         }
         emit_edge_stores(x, block, ctx->loop_exit);
         if (!x->fail)
            LLVMBuildBr(x->bld, x->block_bb[ctx->loop_exit->index]);
         break;
      case nir_jump_continue: {
         nir_block *target = ctx->continue_target ? ctx->continue_target
                                                  : ctx->loop_header;
         if (!target) {
            xlate_fail(x, "continue outside a loop");
            return;
         }
         emit_edge_stores(x, block, target);
         if (!x->fail)
            LLVMBuildBr(x->bld, x->block_bb[target->index]);
         break;
      }
      default:
         xlate_fail(x, "goto jump outside S4 subset");
         return;
      }
   } else {
      nir_block *succ = fall_target ? fall_target : block->successors[0];
      if (!succ || succ == x->end_block) {
         LLVMBuildBr(x->bld, x->exit_bb);
      } else {
         emit_edge_stores(x, block, succ);
         if (!x->fail)
            LLVMBuildBr(x->bld, x->block_bb[succ->index]);
      }
   }
   x->cur_terminated = true;
}

static void
emit_instr(struct lgpu_xlate *x, nir_instr *instr)
{
   if (x->fail)
      return;
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (x->tex_handle_defs && x->tex_handle_defs[alu->def.index])
         break; /* bindless handle plumbing: skipped (S3) */
      xlate_alu(x, alu);
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
      if (ii->def.num_components && x->tex_handle_defs &&
          x->tex_handle_defs[ii->def.index])
         break; /* bindless handle plumbing: skipped (S3) */
      xlate_intrinsic(x, ii);
      break;
   }
   case nir_instr_type_tex:
      xlate_tex(x, nir_instr_as_tex(instr));
      break;
   case nir_instr_type_deref:
      /* Dead after nir_lower_io: loads/stores were rewritten to
       * intrinsics; the deref nodes themselves carry no code. */
      break;
   case nir_instr_type_undef: {
      /* Undefined SSA values (S5: the fractal FS carries one for
       * the unused FragCoord padding): any value is legal, use 0. */
      nir_undef_instr *undef = nir_instr_as_undef(instr);
      LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < undef->def.num_components; i++)
         comps[i] = LLVMConstInt(int_type(x, undef->def.bit_size), 0,
                                 false);
      def_set(x, &undef->def, comps, undef->def.num_components, false);
      break;
   }
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      if (x->tex_handle_defs && x->tex_handle_defs[lc->def.index])
         break; /* bindless handle plumbing: skipped (S3) */
      if (lc->def.bit_size != 1 && lc->def.bit_size != 8 &&
          lc->def.bit_size != 16 && lc->def.bit_size != 32 &&
          lc->def.bit_size != 64) {
         xlate_fail(x, "load_const bit_size outside subset");
         return;
      }
      LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < lc->def.num_components; i++)
         /* Bool constants are i32 0/1 lanes like every other
          * bool producer. */
         comps[i] = LLVMConstInt(
            int_type(x, lc->def.bit_size == 1 ? 32
                                              : lc->def.bit_size),
            lc->def.bit_size == 1 ? (lc->value[i].u64 != 0)
                                  : lc->value[i].u64, false);
      def_set(x, &lc->def, comps, lc->def.num_components, false);
      break;
   }
   case nir_instr_type_call: {
      nir_call_instr *call = nir_instr_as_call(instr);
      LLVMValueRef callee = NULL;
      if (x->multi_fn && call->num_params == 0 && call->callee &&
          call->callee->num_params == 0)
         for (unsigned i = 0; i < x->nr_fns; i++)
            if (x->fn_nir[i] == call->callee)
               callee = x->fn_llvm[i];
      if (!callee) {
         xlate_fail(x, "call outside parameterless multi-impl subset");
         return;
      }
      LLVMValueRef scratch = x->scratch_base_arg;
      if (!scratch) {
         if (!x->scratch_alloca) {
            xlate_fail(x, "call without entry scratch carriage");
            return;
         }
         scratch = LLVMBuildPtrToInt(x->bld, x->scratch_alloca,
                                     int_type(x, 32), "");
      }
      LLVMTypeRef i32 = int_type(x, 32);
      LLVMTypeRef pty[5] = { i32, i32, i32, i32, i32 };
      LLVMTypeRef fty = LLVMFunctionType(
         LLVMVoidTypeInContext(x->ctx), pty, 5, false);
      LLVMValueRef args[5] = { x->arg[0], x->arg[1], x->arg[2],
                               x->arg[3], scratch };
      LLVMBuildCall2(x->bld, fty, callee, args, 5, "");
      break;
   }
   case nir_instr_type_jump:
   case nir_instr_type_phi:
      /* Jumps are block terminators (terminate_block); phis are
       * materialized by edge stores (emit_edge_stores). */
      break;
   default:
      xlate_fail(x, "instruction type outside subset");
      break;
   }
}

static void
emit_block_instrs(struct lgpu_xlate *x, nir_block *block)
{
   nir_foreach_instr(instr, block) {
      emit_instr(x, instr);
      if (x->fail)
         return;
   }
}

static bool emit_cf_list(struct lgpu_xlate *x, struct exec_list *list,
                         nir_block *cont, struct lgpu_cf_ctx *ctx);

static bool
emit_if(struct lgpu_xlate *x, struct exec_list *list, nir_cf_node *node,
        nir_block *cont, struct lgpu_cf_ctx *ctx)
{
   nir_if *f = nir_cf_node_as_if(node);
   if (!x->cur_block || x->cur_terminated) {
      xlate_fail(x, "if without an open condition block");
      return false;
   }
   nir_block *cond_block = x->cur_block;
   struct lgpu_recon_site *site = cf_find_site(x, f);
   if (!site) {
      xlate_fail(x, "if without a recon site");
      return false;
   }
   nir_block *merge = cf_next_block(list, node, cont);
   if (!merge) {
      xlate_fail(x, "if without a merge block (emission)");
      return false;
   }
   const bool has_then = !exec_list_is_empty(&f->then_list);
   const bool has_else = !exec_list_is_empty(&f->else_list);
   nir_block *then_entry = has_then ? nir_if_first_then_block(f) : merge;
   nir_block *else_entry = has_else ? nir_if_first_else_block(f) : merge;

   emit_setrecon(x, site);
   LLVMValueRef cond = def_comp_as(x, f->condition.ssa, 0, false);
   if (!cond) {
      xlate_fail(x, "if condition missing");
      return false;
   }
   LLVMValueRef c1 = LLVMBuildICmp(x->bld, LLVMIntNE, cond,
                                   LLVMConstInt(LLVMTypeOf(cond), 0, false),
                                   "");
   /* Each arm is reached through a trampoline carrying that edge's
    * phi stores (the stores must run only on the taken edge). */
   LLVMBasicBlockRef tramp_t =
      LLVMAppendBasicBlockInContext(x->ctx, x->func, "if.then.edge");
   LLVMBasicBlockRef tramp_e =
      LLVMAppendBasicBlockInContext(x->ctx, x->func, "if.else.edge");
   LLVMBuildCondBr(x->bld, c1, tramp_t, tramp_e);
   x->cur_terminated = true;

   LLVMPositionBuilderAtEnd(x->bld, tramp_t);
   emit_edge_stores(x, cond_block, then_entry);
   if (x->fail)
      return false;
   LLVMBuildBr(x->bld, x->block_bb[then_entry->index]);

   LLVMPositionBuilderAtEnd(x->bld, tramp_e);
   emit_edge_stores(x, cond_block, else_entry);
   if (x->fail)
      return false;
   LLVMBuildBr(x->bld, x->block_bb[else_entry->index]);

   const bool div_if = x->have_divergence && f->condition.ssa->divergent;
   if (div_if)
      x->divergent_depth++;
   if (has_then) {
      if (!emit_cf_list(x, &f->then_list, merge, ctx))
         return false;
      if (x->cur_block && !x->cur_terminated)
         terminate_block(x, ctx, merge);
      if (x->fail)
         return false;
   }
   if (has_else) {
      if (!emit_cf_list(x, &f->else_list, merge, ctx))
         return false;
      if (x->cur_block && !x->cur_terminated)
         terminate_block(x, ctx, merge);
      if (x->fail)
         return false;
   }
   if (div_if)
      x->divergent_depth--;
   x->cur_block = NULL;
   x->cur_terminated = true;
   return true;
}

static bool
emit_loop(struct lgpu_xlate *x, struct exec_list *list, nir_cf_node *node,
          nir_block *cont, struct lgpu_cf_ctx *ctx)
{
   nir_loop *loop = nir_cf_node_as_loop(node);
   nir_block *header = nir_loop_first_block(loop);
   nir_block *exit = cf_next_block(list, node, cont);
   if (!exit) {
      xlate_fail(x, "loop without an exit block (emission)");
      return false;
   }
   if (!x->cur_block || x->cur_terminated) {
      xlate_fail(x, "loop without an open preheader block");
      return false;
   }
   /* Preheader edge into the header (carries the loop phis). */
   emit_edge_stores(x, x->cur_block, header);
   if (x->fail)
      return false;
   LLVMBuildBr(x->bld, x->block_bb[header->index]);
   x->cur_terminated = true;
   x->cur_block = NULL;

   struct lgpu_cf_ctx inner = { header, exit, NULL };
   if (nir_loop_has_continue_construct(loop))
      inner.continue_target = nir_loop_first_continue_block(loop);
   /* Loop bodies count as divergent context for reduce lowering:
    * the participant set of a reduce there is the dynamic mask,
    * not the full cluster (see xlate_group_fold). */
   x->divergent_depth++;
   x->loop_depth++;
   if (!emit_cf_list(x, &loop->body, header, &inner))
      return false;
   /* Latch: the body's last block falls back to the header. */
   if (x->cur_block && !x->cur_terminated)
      terminate_block(x, &inner, header);
   if (x->fail)
      return false;
   if (nir_loop_has_continue_construct(loop)) {
      if (!emit_cf_list(x, &loop->continue_list, header, &inner))
         return false;
      if (x->cur_block && !x->cur_terminated)
         terminate_block(x, &inner, header);
      if (x->fail)
         return false;
   }
   x->divergent_depth--;
   x->loop_depth--;
   x->cur_block = NULL;
   x->cur_terminated = true;
   return true;
}

static bool
emit_cf_list(struct lgpu_xlate *x, struct exec_list *list, nir_block *cont,
             struct lgpu_cf_ctx *ctx)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (x->fail)
         return false;
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         if (x->cur_block && !x->cur_terminated)
            terminate_block(x, ctx, block);
         if (x->fail)
            return false;
         begin_block(x, block);
         emit_block_instrs(x, block);
         break;
      }
      case nir_cf_node_if:
         if (!emit_if(x, list, node, cont, ctx))
            return false;
         break;
      case nir_cf_node_loop:
         if (!emit_loop(x, list, node, cont, ctx))
            return false;
         break;
      default:
         xlate_fail(x, "cf node type outside S4 subset");
         return false;
      }
   }
   return !x->fail;
}

static bool
xlate_function(struct lgpu_xlate *x, nir_function_impl *impl,
               bool is_entry)
{
   x->cur_is_entry = is_entry;
   x->tex_stage = NULL;
   x->scratch_alloca = NULL;
   x->divergent_depth = 0;
   x->loop_depth = 0;
   nir_index_blocks(impl);
   x->end_block = impl->end_block;
   if (!cf_prepass(x, impl))
      return false;

   /* One LLVM basic block per NIR block, created in block index
    * order so the entry block (index 0) starts the function and
    * the entry symbol stays at .text offset 0. */
   free(x->block_bb);
   x->block_bb = calloc(impl->num_blocks, sizeof(*x->block_bb));
   if (!x->block_bb) {
      xlate_fail(x, "out of memory (basic blocks)");
      return false;
   }
   for (unsigned i = 0; i < impl->num_blocks; i++)
      x->block_bb[i] = LLVMAppendBasicBlockInContext(x->ctx, x->func, "");
   x->exit_bb = LLVMAppendBasicBlockInContext(x->ctx, x->func, "lgpu.exit");

   struct lgpu_cf_ctx ctx = { NULL, NULL, NULL };
   if (!emit_cf_list(x, &impl->body, NULL, &ctx))
      return false;
   if (x->cur_block && !x->cur_terminated)
      terminate_block(x, &ctx, NULL);
   if (x->fail)
      return false;

   /* Stage epilogue in the shared exit block (entry only; a
    * callee simply returns -- returns were lowered, so every
    * lane reaches here reconverged). */
   LLVMPositionBuilderAtEnd(x->bld, x->exit_bb);
   if (!is_entry) {
      LLVMBuildRetVoid(x->bld);
      return !x->fail;
   }
   if (x->stage == MESA_SHADER_FRAGMENT) {
      /* One rtwrite per written output slot (xlate B-OUT
       * generalized the DATA0-only epilogue).  Slots the shader
       * never wrote stay unwritten in the interpreter and the
       * shim's commit is rt_written-driven, so a shader that
       * writes no color at all -- depth-only, or effects confined
       * to memory -- is no longer refused here: it commits
       * exactly what it wrote, as natively. */
      for (unsigned slot = 0; slot < LGPU_MAX_OUTPUTS; slot++) {
         if (!x->fs_color_written[slot])
            continue;
         LLVMValueRef bits[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
            LLVMValueRef v = x->fs_color[slot][i];
            if (x->fs_color_def[slot][i]) {
               /* Reload through the def slot (see the fs_color_def
                * comment): valid here even when the producing def
                * was computed under divergent control flow. */
               LLVMValueRef rv = def_comp_as(x, x->fs_color_def[slot][i],
                                             x->fs_color_comp[slot][i],
                                             true);
               if (rv)
                  v = rv;
            }
            bits[i] = LLVMBuildBitCast(x->bld, v, int_type(x, 32), "");
         }
         emit_rtwrite(x, bits, slot);
      }
      if (x->fs_color1_written) {
         LLVMValueRef bits1[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
            LLVMValueRef v = x->fs_color1[i];
            if (x->fs_color1_def[i]) {
               LLVMValueRef rv = def_comp_as(x, x->fs_color1_def[i],
                                             x->fs_color1_comp[i], true);
               if (rv)
                  v = rv;
            }
            bits1[i] = LLVMBuildBitCast(x->bld, v, int_type(x, 32), "");
         }
         emit_rtwrite(x, bits1, 1);
      }
      if (x->fs_depth_written) {
         LLVMValueRef v = x->fs_depth;
         if (x->fs_depth_def) {
            LLVMValueRef rv = def_comp_as(x, x->fs_depth_def,
                                          x->fs_depth_comp, true);
            if (rv)
               v = rv;
         }
         emit_zwrite(x, LLVMBuildBitCast(x->bld, v, int_type(x, 32), ""));
      }
      if (x->fs_stencil_written) {
         LLVMValueRef v = x->fs_stencil;
         if (x->fs_stencil_def) {
            LLVMValueRef rv = def_comp_as(x, x->fs_stencil_def,
                                          x->fs_stencil_comp, false);
            if (rv)
               v = rv;
         }
         emit_stwrite(x, v);
      }
   }
   emit_endpgm(x);
   LLVMBuildRetVoid(x->bld);
   return !x->fail;
}


/* Measure the compiled entry frame: the total byte adjustment the
 * entry prologue applies to sp. The module is a single
 * relocation-free function with no calls and no dynamic stack
 * objects, so the prologue's reservation is the deepest sp
 * excursion of the whole program. RISC-V frame lowering emits it
 * as an immediate addi (the callee-save area) plus, for large
 * frames, a materialised constant subtracted with sub --
 * interleaved only with callee-save stores and the constant
 * materialisation itself (lui / addi / addiw / slli into the
 * subtracted register). The scan accumulates exactly that
 * vocabulary and stops at the first word outside it (and 64 words
 * past the last adjustment regardless), so body code can never be
 * mistaken for prologue. Returns false when the prologue writes sp
 * in a form the scan cannot evaluate: the caller declines rather
 * than running a program whose frame it could not measure. */
static bool
lp_lgpu_measure_frame(const uint32_t *words, unsigned n_words,
                      unsigned *frame_out)
{
   int64_t reg[32];
   bool reg_known[32];
   for (unsigned i = 0; i < 32; i++) {
      reg[i] = 0;
      reg_known[i] = (i == 0);
   }
   int64_t frame = 0;
   unsigned since_adj = 0;
   bool saw_adj = false;
   const unsigned limit = n_words < 512 ? n_words : 512;
   for (unsigned i = 0; i < limit; i++) {
      if (saw_adj && since_adj >= 64)
         break;
      const uint32_t w = words[i];
      if ((w & 3) != 3)
         break; /* compressed form: never emitted (-c) */
      const unsigned op = w & 0x7F;
      const unsigned rd = (w >> 7) & 0x1F;
      const unsigned f3 = (w >> 12) & 0x7;
      const unsigned rs1 = (w >> 15) & 0x1F;
      const unsigned rs2 = (w >> 20) & 0x1F;
      const unsigned f7 = (w >> 25) & 0x7F;
      const int64_t imm_i = (int64_t)((int32_t)w >> 20);
      bool adj = false;
      if (op == 0x13 && f3 == 0) { /* ADDI */
         if (rd == 2 && rs1 == 2) {
            frame -= imm_i;
            adj = true;
         } else if (rd == 2) {
            return false;
         } else if (rs1 == 0) {
            reg[rd] = imm_i;
            reg_known[rd] = true;
         } else if (rd == rs1 && reg_known[rs1]) {
            reg[rd] += imm_i;
         } else
            break;
      } else if (op == 0x1B && f3 == 0) { /* ADDIW */
         if (rd == 2 && rs1 == 2) {
            frame -= imm_i;
            adj = true;
         } else if (rd == 2) {
            return false;
         } else if (rs1 == 0) {
            reg[rd] = (int32_t)imm_i;
            reg_known[rd] = true;
         } else if (rd == rs1 && reg_known[rs1]) {
            reg[rd] = (int32_t)(reg[rs1] + imm_i);
         } else
            break;
      } else if (op == 0x37) { /* LUI */
         if (rd == 2)
            return false;
         reg[rd] = (int32_t)(w & 0xFFFFF000u);
         reg_known[rd] = true;
      } else if (op == 0x13 && f3 == 1 && ((w >> 26) & 0x3F) == 0) { /* SLLI */
         if (rd == rs1 && reg_known[rs1])
            reg[rd] <<= (w >> 20) & 0x3F;
         else
            break;
      } else if (op == 0x33 && f3 == 0 && (f7 == 0x00 || f7 == 0x20)) {
         /* ADD / SUB */
         if (rd == 2 && rs1 == 2) {
            if (!reg_known[rs2])
               return false;
            frame += (f7 == 0x20) ? reg[rs2] : -reg[rs2];
            adj = true;
         } else if (rd == 2) {
            return false;
         } else
            break;
      } else if (op == 0x23 && rs1 == 2) {
         /* callee-save store to the frame: part of the prologue */
      } else if (op == 0x03 && rs1 == 2) {
         /* sp-relative load: does not move sp (an sp destination
          * would be the epilogue's restore, which the scan must
          * never reach; refuse to model it) */
         if (rd == 2)
            return false;
      } else {
         break;
      }
      if (adj) {
         saw_adj = true;
         since_adj = 0;
      } else
         since_adj++;
   }
   if (frame < 0)
      return false;
   *frame_out = (unsigned)frame;
   return true;
}

static bool lgpu_inline_prepass_safe(nir_shader *nir);

static int
lgpu_fn_index_of(struct lgpu_xlate *x, nir_function *f)
{
   for (unsigned i = 0; i < x->nr_fns; i++)
      if (x->fn_nir[i] == f)
         return (int)i;
   return -1;
}

/* Worst-case stack below fn idx (its own frame plus the deepest
 * call chain), acyclic graphs only; cyclic graphs are priced by
 * the caller at the Vulkan recursion cap. */
static unsigned
lgpu_worst_stack(struct lgpu_xlate *x, const unsigned *frames,
                 unsigned idx, unsigned *memo, uint8_t *state)
{
   if (state[idx] == 2)
      return memo[idx];
   state[idx] = 1;
   unsigned deepest = 0;
   nir_function_impl *impl = x->fn_nir[idx]->impl;
   if (impl) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_call)
               continue;
            const int ci =
               lgpu_fn_index_of(x, nir_instr_as_call(instr)->callee);
            if (ci < 0 || state[ci] == 1)
               continue;
            const unsigned v =
               lgpu_worst_stack(x, frames, (unsigned)ci, memo, state);
            if (v > deepest)
               deepest = v;
         }
      }
   }
   state[idx] = 2;
   memo[idx] = frames[idx] + deepest;
   return memo[idx];
}

/* Emit the module through the RISC-V backend and extract .text. */
static struct lp_lgpu_program *
codegen(struct lgpu_xlate *x)
{
   char *err = NULL;
   LLVMInitializeRISCVTargetInfo();
   LLVMInitializeRISCVTarget();
   LLVMInitializeRISCVTargetMC();
   LLVMInitializeRISCVAsmPrinter();
   LLVMInitializeRISCVAsmParser();

   /* The interpreter executes raw .text with no loader, so the module
    * must be relocation-free.  By default the RISC-V backend loads
    * general FP constants from a .rodata constant pool via %hi/%lo
    * pairs -- those are .text relocations and the pooled bytes would
    * never be loaded (S5: the fractal FS is the first shader with
    * non-lui-materializable constants; the pool loads silently read
    * address 0).  Force register materialization of FP immediates
    * (worst case lui+addiw+fmv for f32, a bounded sequence for f64)
    * and of large integer constants instead. */
   static bool llc_opts_done;
   if (!llc_opts_done) {
      llc_opts_done = true;
      /* Tail duplication must not copy a block carrying a recon
       * label (or a setrecon placeholder): the duplicated label
       * definition is an assembler error that kills the process
       * before the fixup can decline (reconvergence maximal Crash
       * shape), and a duplicated setrecon breaks the placeholder
       * count the fixup checks.  Reconvergence blocks are
       * compiler-owned merge points; duplicating them into their
       * predecessors is exactly what the mask-stack discipline
       * forbids. */
      const char *llc_argv[] = { "lgpu", "--riscv-lower-fpimm-cost=16",
                                 "--riscv-disable-using-constant-pool-for-large-ints",
                                 "--disable-tail-duplicate",
                                 "--disable-early-taildup" };
      LLVMParseCommandLineOptions(5, llc_argv, "lgpu codegen");
   }

   LLVMTargetRef target;
   if (LLVMGetTargetFromTriple("riscv32-unknown-elf", &target, &err)) {
      if (lp_lgpu_debug_enabled())
         fprintf(stderr, "lp_lgpu: no RISC-V target: %s\n", err);
      return NULL;
   }
   /* M5: the ISA base (docs/spec/isa/LGPU_Shader_ISA_Spec.md)
    * is
    * rv64imafd_..._zfh; without +zfh the backend lowers half->float
    * conversion (the BVH leaf kernel's f16 vertex format path) to a
    * __extendhfsf2 libcall, whose relocation codegen must reject.
    * The interpreters implement fcvt.s.h, so enable Zfh. */
   /* M5: two-attempt code generation. Neither selector level
    * survives every shader in the exercised set:
    *  - At O1+ the SelectionDAG instruction selector silently
    *    drops a handful of reachable blocks in very large,
    *    deeply-nested shaders -- morton_sort (261 blocks) loses
    *    exactly the five blocks carrying recon labels 17-21,
    *    with their setrecon placeholders, although the pre-ISel
    *    IR is complete and every block is reachable (verified
    *    with llc -stop-before=riscv-isel and -O0, which keeps
    *    all 48). The setrecon fixup then rightly refuses.
    *  - At O0 (FastISel) every block lowers 1:1, but the code
    *    bloats ~2.6x: the fractal FS grows from ~78 KiB to
    *    ~200 KiB of .text and its reconvergence offsets pass
    *    even setrecon.far's +-128 KiB reach, so the fixup
    *    rightly refuses that form too.
    * So emit at the default level first (compact code, the
    * S1-S5/M1-M4-proven form) and, when the object checks or
    * the setrecon fixup reject the result, retry at
    * CodeGenLevelNone, each attempt from a fresh clone of
    * the module (the first attempt's pipeline mutates it).
    * A program is accepted only from an
    * attempt that passes every check; if both attempts fail,
    * the variant declines -- never silent corruption. */
   struct lp_lgpu_program *prog = NULL;
   x->decline_kind = 3;
   static const LLVMCodeGenOptLevel attempt_levels[2] = {
      LLVMCodeGenLevelDefault, LLVMCodeGenLevelNone
   };
   static const LLVMCodeGenOptLevel attempt_levels_giant[2] = {
      LLVMCodeGenLevelNone, LLVMCodeGenLevelDefault
   };
   /* Giant-block modules swap the attempt order (None first).
    * SelectionDAG instruction selection works one basic block at
    * a time, and its combiner does not finish on the largest
    * blocks the scalarized tensor-layout shaders produce:
    * tensorlayout4d's deref block carries 123,112 instructions
    * and the Default level was still combining after 41 minutes,
    * while FastISel emits the same module in seconds.  Total
    * module size does not predict it (tensorlayout4dclip is
    * 397k instructions over 6,322 blocks, largest block 41,355,
    * and compiles at Default); the largest block does.  Measured
    * largest blocks that compile at Default: 68,576
    * (tensorlayout3d), 54,946 (tensorlayout2d), 41,355
    * (tensorlayout4dclip); the one that does not: 123,112
    * (tensorlayout4d).  The 100,000 threshold sits in that gap.
    * Default remains the second attempt, so a giant-block
    * shader whose None object is rejected still gets exactly
    * today's Default treatment; the swap only gives FastISel
    * first chance on modules whose Default compile may never
    * return. */
   unsigned n_instr = 0, n_blocks = 0, max_block = 0;
   for (LLVMValueRef fn = LLVMGetFirstFunction(x->mod); fn;
        fn = LLVMGetNextFunction(fn))
      for (LLVMBasicBlockRef bb = LLVMGetFirstBasicBlock(fn); bb;
           bb = LLVMGetNextBasicBlock(bb)) {
         unsigned nb = 0;
         n_blocks++;
         for (LLVMValueRef in = LLVMGetFirstInstruction(bb); in;
              in = LLVMGetNextInstruction(in))
            nb++;
         n_instr += nb;
         if (nb > max_block)
            max_block = nb;
      }
   if (lp_lgpu_debug_enabled())
      fprintf(stderr, "lp_lgpu: codegen module instructions=%u "
              "blocks=%u max_block=%u\n", n_instr, n_blocks, max_block);
   const LLVMCodeGenOptLevel *levels = attempt_levels;
   if (max_block > 100000)
      levels = attempt_levels_giant;
   for (unsigned attempt = 0; attempt < 2 && !prog; attempt++) {
   LLVMTargetMachineRef tm = LLVMCreateTargetMachine(
      target, "riscv32-unknown-elf", "generic-rv32",
      "+m,+a,+zfinx,+zdinx,+zhinx,+zhinxmin,+zacas,-c",
      levels[attempt], LLVMRelocStatic, LLVMCodeModelSmall);
   if (!tm)
      return NULL;

   LLVMMemoryBufferRef obj = NULL;
   /* Emit from a fresh clone per attempt: the default-level
    * pipeline mutates the module it runs on (its IR passes
    * rewrite blocks around the inline-asm recon labels), and
    * the retry must start from the pristine module -- with a
    * shared module the None attempt reproduced the Default
    * attempt's object exactly (morton_sort: 43 of 48 labels
    * in both). The object buffer is independent of the
    * module, so the clone dies with the emit. */
   LLVMModuleRef amod = LLVMCloneModule(x->mod);
   if (x->rfi_collapsed) {
      /* Admission-class codegen form: promote the cross-block
       * SSA slots to registers. The slot load/store traffic is
       * the majority of the loop body's steps; outside the
       * collapsed class programs keep their exact words. */
      LLVMPassBuilderOptionsRef pbo = LLVMCreatePassBuilderOptions();
      LLVMErrorRef perr = LLVMRunPasses(
         amod, "mem2reg,instcombine,simplifycfg", tm, pbo);
      if (perr) {
         char *msg = LLVMGetErrorMessage(perr);
         fprintf(stderr, "lp_lgpu: mem2reg failed: %s\n", msg);
         LLVMDisposeErrorMessage(msg);
      }
      LLVMDisposePassBuilderOptions(pbo);
   }
   const bool emit_failed =
      LLVMTargetMachineEmitToMemoryBuffer(tm, amod, LLVMObjectFile,
                                          &err, &obj) != 0;
   LLVMDisposeModule(amod);
   if (emit_failed) {
      if (lp_lgpu_debug_enabled())
         fprintf(stderr, "lp_lgpu: codegen failed: %s\n", err);
      LLVMDisposeTargetMachine(tm);
      goto next_attempt;
   }
   LLVMDisposeTargetMachine(tm);

   LLVMObjectFileRef of = LLVMCreateObjectFile(obj);
   if (!of)
      goto next_attempt;

   /* Belt and braces: any non-empty .rela.text section means .text
    * carries relocations, whatever the iterator query below says. */
   {
      LLVMSectionIteratorRef rs = LLVMGetSections(of);
      for (; !LLVMIsSectionIteratorAtEnd(of, rs);
           LLVMMoveToNextSection(rs)) {
         const char *rname = LLVMGetSectionName(rs);
         if (rname && strcmp(rname, ".rela.text") == 0 &&
             LLVMGetSectionSize(rs) > 0) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: .rela.text present (relocations)\n");
            LLVMDisposeSectionIterator(rs);
            LLVMDisposeObjectFile(of);
            goto next_attempt;
         }
      }
      LLVMDisposeSectionIterator(rs);
   }

   /* Host-side collection tables only, sized from the label
    * count (bound 262144, checked in begin_block). */
   const unsigned recon_cap = x->next_label + 1;
   uint64_t *recon_addrs = malloc(recon_cap * sizeof(*recon_addrs));
   unsigned *recon_labels = malloc(recon_cap * sizeof(*recon_labels));
   unsigned nr_recon_addrs = 0;
   if (!recon_addrs || !recon_labels) {
      free(recon_addrs);
      free(recon_labels);
      goto next_attempt;
   }
   LLVMSectionIteratorRef sec = LLVMGetSections(of);
   for (; !LLVMIsSectionIteratorAtEnd(of, sec); LLVMMoveToNextSection(sec)) {
      const char *name = LLVMGetSectionName(sec);
      if (!name || strcmp(name, ".text") != 0)
         continue;
      /* No relocation may target .text: the module is a single
       * self-contained function (Xlgpu ops are inline asm). */
      LLVMRelocationIteratorRef rel = LLVMGetRelocations(sec);
      const bool has_reloc = !LLVMIsRelocationIteratorAtEnd(sec, rel);
      LLVMDisposeRelocationIterator(rel);
      if (has_reloc) {
         if (lp_lgpu_debug_enabled())
            fprintf(stderr, "lp_lgpu: .text carries relocations\n");
         break;
      }
      const size_t text_size = LLVMGetSectionSize(sec);
      const uint8_t *text = (const uint8_t *)LLVMGetSectionContents(sec);
      /* The entry symbol must sit at .text offset 0 (single function,
       * defined first in the module). The same pass collects the
       * lgpu_recon_* label addresses for the setrecon check below. */
      bool entry_at_zero = false;
      LLVMSymbolIteratorRef sym = LLVMGetSymbols(of);
      for (; !LLVMIsSymbolIteratorAtEnd(of, sym);
           LLVMMoveToNextSymbol(sym)) {
         const char *sname = LLVMGetSymbolName(sym);
         if (!sname)
            continue;
         if (strcmp(sname, "lgpu_entry") == 0) {
            entry_at_zero = LLVMGetSymbolAddress(sym) == 0;
            if (x->fn_offsets && x->nr_fns > 0)
               x->fn_offsets[0] = LLVMGetSymbolAddress(sym);
         } else if (strncmp(sname, "lgpu_fn_", 8) == 0 &&
                    x->fn_offsets) {
            const unsigned fi = (unsigned)atoi(sname + 8);
            if (fi < x->nr_fns)
               x->fn_offsets[fi] = LLVMGetSymbolAddress(sym);
         }
         else if (strncmp(sname, "lgpu_recon_", 11) == 0 &&
                  nr_recon_addrs < recon_cap) {
            recon_labels[nr_recon_addrs] = atoi(sname + 11);
            recon_addrs[nr_recon_addrs] = LLVMGetSymbolAddress(sym);
            nr_recon_addrs++;
         }
      }
      LLVMDisposeSymbolIterator(sym);
      if (!text || text_size == 0 || text_size % 4 != 0 || !entry_at_zero) {
         if (lp_lgpu_debug_enabled())
            fprintf(stderr, "lp_lgpu: bad .text (size %zu, entry0 %d)\n",
                    text_size, (int)entry_at_zero);
         break;
      }
      prog = calloc(1, sizeof(*prog));
      prog->words = malloc(text_size);
      memcpy(prog->words, text, text_size);
      prog->n_words = (unsigned)(text_size / 4);
      break;
   }
   LLVMDisposeSectionIterator(sec);
   LLVMDisposeObjectFile(of);

   /* S4: patch the setrecon placeholders. Each setrecon word's
    * imm field carries its site's label number; replace it with
    * the true byte offset to the label's address (from the symbol
    * table above), checking the 13-bit range and that every site
    * is patched exactly once. Any mismatch declines the variant
    * instead of running a warp with a wrong reconvergence point. */
   if (prog && x->nr_recon_sites > 0) {
      unsigned found = 0;
      /* Sites sharing an arrival block share its label, so the
       * object carries one label per distinct target block, while
       * every site slot (merge, plus break/continue where the arm
       * can escape) still emits its own setrecon placeholder. */
      unsigned nr_labels = 0, nr_placeholders = 0;
      for (unsigned i = 0; i < x->nr_recon_sites; i++) {
         const unsigned labels[3] = { x->recon_sites[i].label,
                                      x->recon_sites[i].break_label,
                                      x->recon_sites[i].continue_label };
         for (unsigned k = 0; k < 3; k++) {
            if (!labels[k])
               continue;
            nr_placeholders++;
            bool seen = false;
            for (unsigned j = 0; j <= i && !seen; j++) {
               const unsigned prev[3] = { x->recon_sites[j].label,
                                          x->recon_sites[j].break_label,
                                          x->recon_sites[j].continue_label };
               for (unsigned m = 0; m < 3; m++)
                  if (prev[m] == labels[k] && (j < i || m < k))
                     seen = true;
            }
            if (!seen)
               nr_labels++;
         }
      }
      bool ok = nr_recon_addrs == nr_labels;
      int64_t fail_off = 0;
      unsigned fail_f7 = 0;
      for (unsigned wi = 0; ok && wi < prog->n_words; wi++) {
         const uint32_t w = prog->words[wi];
         const uint32_t f7 = (w >> 25) & 0x7F;
         if (x->opt_setrecon_wide) {
            if ((w & 0x7F) != LGPU_OP_CUSTOM0 ||
                f7 != LGPU_SETRECON_WIDE_HI_FUNCT7)
               continue;
            if (wi + 1 >= prog->n_words) { ok = false; break; }
            const uint32_t w2 = prog->words[wi + 1];
            const uint32_t f7b = (w2 >> 25) & 0x7F;
            const unsigned label = ((w >> 12) & 0x1FFF) |
                                   (((w >> 7) & 0x1F) << 13);
            const unsigned label2 = ((w2 >> 12) & 0x1FFF) |
                                    (((w2 >> 7) & 0x1F) << 13);
            if ((w2 & 0x7F) != LGPU_OP_CUSTOM0 || label2 != label ||
                (f7b != LGPU_SETRECON_WIDE_FUNCT7 &&
                 f7b != LGPU_SETRECON_BREAK_WIDE_FUNCT7 &&
                 f7b != LGPU_SETRECON_CONTINUE_WIDE_FUNCT7)) {
               ok = false; fail_f7 = f7b; break;
            }
            found++;
            int64_t addr = -1;
            for (unsigned li = 0; li < nr_recon_addrs; li++)
               if (recon_labels[li] == label)
                  addr = (int64_t)recon_addrs[li];
            const int64_t off = addr - (int64_t)(wi + 1) * 4;
            if (addr < 0 || (off & 3) != 0) {
               ok = false; fail_off = off; fail_f7 = f7b; break;
            }
            const uint32_t hi = (uint32_t)((off >> 18) & 0x3FFFF);
            const uint32_t lo = (uint32_t)(off & 0x3FFFF);
            prog->words[wi] = (LGPU_SETRECON_WIDE_HI_FUNCT7 << 25) |
               ((hi & 0x1FFF) << 12) | (((hi >> 13) & 0x1F) << 7) |
               LGPU_OP_CUSTOM0;
            prog->words[wi + 1] = (f7b << 25) |
               ((lo & 0x1FFF) << 12) | (((lo >> 13) & 0x1F) << 7) |
               LGPU_OP_CUSTOM0;
            wi++;
            continue;
         }
         if ((w & 0x7F) != LGPU_OP_CUSTOM0 ||
             (f7 != LGPU_SETRECON_FUNCT7 &&
              f7 != LGPU_SETRECON_BREAK_FUNCT7 &&
              f7 != LGPU_SETRECON_CONTINUE_FUNCT7))
            continue;
         found++;
         const unsigned label = ((w >> 12) & 0x1FFF) |
                                (((w >> 7) & 0x1F) << 13);
         int64_t addr = -1;
         for (unsigned li = 0; li < nr_recon_addrs; li++)
            if (recon_labels[li] == label)
               addr = (int64_t)recon_addrs[li];
         const int64_t off = addr - (int64_t)wi * 4;
         if (addr < 0 || (off & 3) != 0 ||
             !((off >= -4096 && off <= 4094) ||
               (off >= -131072 && off <= 131068) ||
               (off >= -524288 && off <= 524284))) {
            ok = false;
            fail_off = off;
            fail_f7 = f7;
            break;
         }
         if (off >= -4096 && off <= 4094) {
            prog->words[wi] = (f7 << 25) |
                              ((uint32_t)(off & 0x1FFF) << 12) |
                              LGPU_OP_CUSTOM0;
         } else if (off >= -131072 && off <= 131068) {
            /* setrecon.far (pinned, spec ADR-0014):
             * funct7 = LGPU_SETRECON_FAR_FUNCT7, signed byte offset
             * split imm[12:0] -> bits [24:12], imm[17:13] -> bits
             * [11:7] (the rd field position); range +-128 KiB. The
             * fractal FS is ~78 KiB of .text and its reconvergence
             * points sit up to ~74 KiB from their branch sites --
             * far outside the pinned 13-bit form's +-4094 range
             * (the S4 report's documented decline). Only the fixup
             * emits this form, only when the standard form cannot
             * reach; the interpreter decodes both. */
            const uint32_t imm = (uint32_t)(off & 0x3FFFF);
            const uint32_t far_f7 =
               f7 == LGPU_SETRECON_BREAK_FUNCT7
                  ? LGPU_SETRECON_BREAK_FAR_FUNCT7
               : f7 == LGPU_SETRECON_CONTINUE_FUNCT7
                  ? LGPU_SETRECON_CONTINUE_FAR_FUNCT7
                  : LGPU_SETRECON_FAR_FUNCT7;
            prog->words[wi] = (far_f7 << 25) |
                              ((imm & 0x1FFF) << 12) |
                              (((imm >> 13) & 0x1F) << 7) |
                              LGPU_OP_CUSTOM0;
         } else {
            /* setrecon.xfar (ADR-0014 amendment, 2026-12-27):
             * .far layout, 18-bit field a signed word offset
             * (byte offset >> 2), range +-512 KiB.  Only when
             * .far cannot reach; near/.far encodings unchanged. */
            const uint32_t imm = (uint32_t)((off >> 2) & 0x3FFFF);
            const uint32_t xfar_f7 =
               f7 == LGPU_SETRECON_BREAK_FUNCT7
                  ? LGPU_SETRECON_BREAK_XFAR_FUNCT7
               : f7 == LGPU_SETRECON_CONTINUE_FUNCT7
                  ? LGPU_SETRECON_CONTINUE_XFAR_FUNCT7
                  : LGPU_SETRECON_XFAR_FUNCT7;
            prog->words[wi] = (xfar_f7 << 25) |
                              ((imm & 0x1FFF) << 12) |
                              (((imm >> 13) & 0x1F) << 7) |
                              LGPU_OP_CUSTOM0;
         }
      }
      if (!ok || found != nr_placeholders) {
         if (lp_lgpu_debug_enabled())
            fprintf(stderr, "lp_lgpu: setrecon fixup failed "
                    "(sites %u, labels %u, setrecons %u, "
                    "placeholders %u, text_words %u, "
                    "fail_off %lld, fail_f7 0x%02x)\n",
                    x->nr_recon_sites, nr_recon_addrs, found,
                    nr_placeholders, prog->n_words,
                    (long long)fail_off, fail_f7);
         free(prog->words);
         free(prog);
         prog = NULL;
         x->decline_kind = 2; /* reach: wide retry may close it */
      }
   }

   free(recon_addrs);
   free(recon_labels);
   if (prog)
      lgpu_sprmap_eliminate(prog->words, prog->n_words);

   next_attempt:;
   } /* codegen attempt loop */

   /* Frame contract (lp_lgpu_nir.h): measure the entry frame and
    * refuse programs whose frame exceeds the per-lane stack bound
    * of the shim that will run them. Declining here (codegen
    * declines in the caller's accounting) keeps native fallback;
    * running an oversized frame would silently alias the
    * neighbouring lane's stack. */
   if (prog) {
      unsigned frame = 0;
      bool measured =
         lp_lgpu_measure_frame(prog->words, prog->n_words, &frame);
      if (measured && x->multi_fn && x->nr_fns > 1) {
         /* Price the call carriage: every callee frame measured
          * at its symbol; acyclic chains sum along the deepest
          * path, cyclic graphs (trace/callable recursion) price
          * at the device recursion cap 31 (lavapipe
          * maxRayRecursionDepth; its scratch formula prices
          * callable nesting at the same 31) times the largest
          * callee frame.  Past the bound declines by name --
          * running it would alias the neighbouring lane. */
         unsigned *frames = calloc(x->nr_fns, sizeof(unsigned));
         unsigned *memo = calloc(x->nr_fns, sizeof(unsigned));
         uint8_t *state = calloc(x->nr_fns, 1);
         if (!frames || !memo || !state)
            measured = false;
         unsigned max_callee = 0;
         for (unsigned i = 0; measured && i < x->nr_fns; i++) {
            const uint64_t off = x->fn_offsets ? x->fn_offsets[i]
                                               : UINT64_MAX;
            if (off == UINT64_MAX || off / 4 >= prog->n_words ||
                !lp_lgpu_measure_frame(prog->words + off / 4,
                                       prog->n_words - (unsigned)(off / 4),
                                       &frames[i]))
               measured = false;
            else if (i > 0 && frames[i] > max_callee)
               max_callee = frames[i];
         }
         if (measured) {
            if (lgpu_inline_prepass_safe(x->nir))
               frame = lgpu_worst_stack(x, frames, 0, memo, state);
            else
               frame = frames[0] + 31 * max_callee;
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: multi-fn %u fns entry frame "
                       "%u max callee %u worst stack %u\n",
                       x->nr_fns, frames[0], max_callee, frame);
         }
         free(frames); free(memo); free(state);
      }
      const unsigned bound =
         x->stage == MESA_SHADER_GEOMETRY
            ? LP_LGPU_GS_FRAME_MAX
         : x_stage_record_graphics(x) ||
                 x->stage == MESA_SHADER_TESS_CTRL
            ? LP_LGPU_VS_FRAME_MAX
         : x_stage_workgroup(x) ? LP_LGPU_CS_FRAME_MAX
         : x->stage == MESA_SHADER_FRAGMENT ? LP_LGPU_FS_FRAME_MAX
                                : LP_LGPU_FRAME_MAX;
      if (!measured || frame > bound) {
         if (lp_lgpu_debug_enabled())
            fprintf(stderr, "lp_lgpu: declining %s program: %s "
                    "(frame %u, bound %u)\n", stage_name(x),
                    measured ? "entry frame exceeds the per-lane "
                               "stack bound"
                             : "entry frame could not be measured",
                    frame, bound);
         free(prog->words);
         free(prog);
         prog = NULL;
         x->decline_kind = 2; /* frame: compact retry may close */
      } else {
         prog->frame_size = frame;
         x->decline_kind = 0;
      }
   }
   if (prog) {
      prog->stage = x->stage;
      prog->interp_channels = x->interp_channels;
      prog->nr_input_slots = x->nr_input_slots;
      prog->nr_output_slots = x->nr_output_slots;
      if (lgpu_stage_patch(x->stage) ||
          x->stage == MESA_SHADER_GEOMETRY ||
          x->stage == MESA_SHADER_MESH) {
         /* Patch/GS/mesh-stage slot counts are the declared
          * extents: the shims repack the a1 array at the
          * declared stride the translator emitted and scatter
          * the declared output slots. Install facts (maps and
          * stage facts) start unclaimed; the
          * lp_lgpu_tes/tcs/gs/mesh_set_install_facts hooks fill
          * them. */
         prog->nr_input_slots = x->declared_input_slots;
         prog->nr_output_slots = x->declared_output_slots;
         for (unsigned i = 0; i < 64; i++) {
            prog->tes_in_map[i] = -1;
            prog->tes_out_map[i] = -1;
            prog->tcs_in_map[i] = -1;
            prog->tcs_out_map[i] = -1;
            prog->gs_in_map[i] = -1;
            prog->gs_out_map[i] = -1;
            prog->mesh_out_map[i] = -1;
         }
         prog->tes_primid_slot = -1;
         prog->mesh_first_per_prim = -1;
         prog->tcs_shared_size = x->nir->info.shared_size;
      }
      prog->uses_textures = x->uses_textures;
      prog->nr_tex_slots = x->nr_tex_slots;
      memcpy(prog->tex_slots, x->tex_slots, sizeof(x->tex_slots));
      prog->uses_ray_queries = x->uses_ray_queries;
      prog->global_addr_native_unsafe = x->global_addr_native_unsafe;
      prog->nr_as_slots = x->nr_as_slots;
      for (unsigned i = 0; i < x->nr_as_slots; i++) {
         prog->as_slots[i].cbuf_idx = (uint8_t)x->as_slot_cbuf[i];
         prog->as_slots[i].offset = x->as_slot_offset[i];
      }
   }
   return prog;
}

/* ------------------------------------------------------------------ */
/* B-CALL (xlate-outcall): the multi-impl inline pre-pass.         */
/* nir_inline_functions() cannot inline a recursive callee (it    */
/* would clone the callee into itself without bound) and needs    */
/* every callee to carry an impl, so the pre-pass in              */
/* lp_lgpu_translate_nir runs only when the whole function graph  */
/* is acyclic and fully implemented; otherwise the shader keeps   */
/* its multi-impl form and the gate below declines it, exactly as */
/* before the pre-pass existed.  (Valid SPIR-V and GLSL admit no  */
/* recursion, so the guard fires only on malformed input.)        */
/* ------------------------------------------------------------------ */

static int
lgpu_func_index(nir_function **funcs, unsigned nfuncs, nir_function *f)
{
   for (unsigned i = 0; i < nfuncs; i++)
      if (funcs[i] == f)
         return (int)i;
   return -1;
}

static bool
lgpu_call_dfs(nir_function **funcs, unsigned nfuncs, uint8_t *state,
              unsigned idx)
{
   state[idx] = 1; /* on the DFS stack */
   nir_function_impl *impl = funcs[idx]->impl;
   if (impl) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_call)
               continue;
            nir_call_instr *call = nir_instr_as_call(instr);
            const int ci = lgpu_func_index(funcs, nfuncs, call->callee);
            if (ci < 0 || !call->callee->impl)
               return false; /* callee without an impl */
            if (state[ci] == 1)
               return false; /* back edge: a call cycle */
            if (state[ci] == 0 &&
                !lgpu_call_dfs(funcs, nfuncs, state, (unsigned)ci))
               return false;
         }
      }
   }
   state[idx] = 2; /* done */
   return true;
}

static bool
lgpu_inline_prepass_safe(nir_shader *nir)
{
   unsigned nfuncs = 0;
   nir_foreach_function(func, nir)
      nfuncs++;
   if (nfuncs < 2)
      return true;
   nir_function **funcs = ralloc_array(nir, nir_function *, nfuncs);
   uint8_t *state = rzalloc_array(nir, uint8_t, nfuncs);
   unsigned n = 0;
   nir_foreach_function(func, nir)
      funcs[n++] = func;
   for (unsigned i = 0; i < n; i++)
      if (state[i] == 0 && !lgpu_call_dfs(funcs, nfuncs, state, i))
         return false;
   return true;
}

/* B-FSSMALL: lower demote_if(cond) to a genuine NIR if whose then
 * arm holds the unconditional demote.  The SPIR-V frontend emits
 * the predicated form precisely to avoid the if, but this
 * translator's divergence machinery (setrecon sites, exec-mask
 * save/restore) is built on nir_if nodes: a hand-built LLVM-level
 * branch around the kill word leaves the warp running under an
 * eroded mask with the deferred lanes' registers frozen, which
 * corrupts the next cross-lane operation (measured: the five
 * glsl.demote *_deriv cases, whose post-demote derivative is a
 * quad shuffle).  Inside a real nir_if the interpreter's active
 * mask in the then arm is exactly the lanes whose condition held,
 * so the plain kill word demotes precisely those lanes. */
static bool
lgpu_lower_demote_if(nir_builder *b, nir_intrinsic_instr *instr,
                     void *data)
{
   (void)data;
   if (instr->intrinsic != nir_intrinsic_demote_if)
      return false;
   b->cursor = nir_before_instr(&instr->instr);
   nir_if *nif = nir_push_if(b, instr->src[0].ssa);
   nir_intrinsic_instr *dem =
      nir_intrinsic_instr_create(b->shader, nir_intrinsic_demote);
   nir_builder_instr_insert(b, &dem->instr);
   nir_pop_if(b, nif);
   nir_instr_remove(&instr->instr);
   return true;
}

struct lgpu_xlate_opts {
   bool no_inline, setrecon_wide, compact_slots;
};

static struct lp_lgpu_program *
lgpu_translate_once(struct nir_shader *nir, unsigned stage,
                    const struct lgpu_xlate_opts *opts,
                    int *decline_kind_out, bool *saw_multi_out)
{
   *decline_kind_out = 1;
   *saw_multi_out = false;
   if (!lgpu_stage_admitted(stage)) {
      /* An unadmitted stage declines by name
       * here and never defaults into another stage's subset.
       * Callers gate first (LGPU-GATE census), so this counted
       * decline is the backstop, not the policy surface. */
      if (lp_lgpu_debug_enabled())
         fprintf(stderr, "lp_lgpu: %s translation declined: "
                 "stage not admitted\n", lgpu_stage_str(stage));
      return NULL;
   }
   if (!nir)
      return NULL;

   struct lgpu_xlate *x = calloc(1, sizeof(*x));
   x->stage = stage;
   x->opt_no_inline = opts->no_inline;
   x->opt_setrecon_wide = opts->setrecon_wide;
   x->opt_compact_slots = opts->compact_slots;
   x->decline_kind = 1;

   /* Clone: the caller's NIR belongs to the native path and must not
    * be modified (fallback keeps it). Lower IO derefs to intrinsics
    * on the clone only (same recipe as lvp_nir_lower_blend). */
   x->nir = nir_shader_clone(NULL, nir);
   if (!x->nir) {
      free(x);
      return NULL;
   }
   /* The native JIT path runs lp_build_nir_soa_prepasses() on this
    * NIR in place before we are called (generate_compute /
    * generate_fragment), and the forms below are written against
    * its output.  But generate_* returns early when the gallivm
    * object cache hits (lp_state_cs.c / lp_state_fs.c:
    * gallivm->cache->data_size), so on a warm disk cache the shader
    * arrives in its pristine form instead: SSA values, but with
    * function_temp locals still memory variables accessed through
    * load_deref / store_deref, which the translator does not
    * implement -- it declined, fell back to the native JIT, and in
    * sim mode that JIT code dereferenced GPU-space buffer addresses
    * as host pointers (the warm-cache rtquery segfault).  Promote
    * the locals on the clone, exactly as the prepasses do, so the
    * translation no longer depends on the native path's cache
    * state.  On the cold-cache form the locals are already
    * registers, there are no memory variables left, and both passes
    * are no-ops. */
   NIR_PASS(_, x->nir, nir_lower_vars_to_ssa);
   /* B-FSSMALL: demote_if -> if + demote, before any analysis
    * runs (see lgpu_lower_demote_if).  CF changes, so no
    * metadata is preserved. */
   NIR_PASS(_, x->nir, nir_shader_intrinsics_pass,
            lgpu_lower_demote_if, nir_metadata_none, NULL);
   NIR_PASS(_, x->nir, nir_remove_dead_derefs);
   NIR_PASS(_, x->nir, nir_remove_dead_variables, nir_var_function_temp,
            NULL);
   /* vars_to_ssa cannot promote locals reached through dynamically
    * indexed derefs (the BVH sort shaders' key32_id_pair arrays);
    * the prepasses carry those through convert_from_ssa +
    * locals_to_regs into (array) registers, which the reg-to-SSA
    * lowering below already handles.  Mirror that spine here.  On
    * the cold-cache form there are no phis or memory locals left
    * and both calls are no-ops. */
   nir_convert_from_ssa(x->nir, true, true);
   nir_lower_locals_to_regs(x->nir, 1);
   /* Cold-cache shaders can arrive in register form (decl_reg /
    * load_reg / store_reg intrinsics); the native JIT path lowers
    * those to SSA before compiling, so do the same on the clone.
    * (With a warm shader cache the serialized NIR is already SSA
    * and this is a no-op.) */
   NIR_PASS(_, x->nir, nir_lower_reg_intrinsics_to_ssa);
   NIR_PASS(_, x->nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            lgpu_type_size_vec4, 0);

   /* B-CALL: normalize a multi-impl shader to the single-impl
    * form the walker requires, on the clone, before any analysis
    * runs.  The population is the ray-tracing dispatch shaders:
    * a compute dispatcher calling parameterless stage impls that
    * share shader-scope state.  The canonical inline recipe
    * (nir_functions.c; the same sequence lvp_pipeline.c runs for
    * its own late inlining): lower returns, inline every callee
    * into the entrypoint, clean the deref casts the inliner
    * leaves, drop the non-entrypoints -- followed by the locals
    * spine above, because inlining can carry callee locals into
    * the entrypoint in the memory/register forms the spine
    * normalizes.  The guard keeps the pre-pass off any shader it
    * cannot fully inline; those keep the gate's decline below.
    * Single-impl shaders -- the whole previously translating
    * population -- never enter this block. */
   {
      unsigned n_impls = 0;
      nir_foreach_function(func, x->nir)
         if (func->impl)
            n_impls++;
      x->saw_multi_impl = n_impls > 1;
      *saw_multi_out = x->saw_multi_impl;
      if (n_impls > 1 && !opts->no_inline &&
          lgpu_inline_prepass_safe(x->nir)) {
         NIR_PASS(_, x->nir, nir_lower_returns);
         NIR_PASS(_, x->nir, nir_inline_functions);
         NIR_PASS(_, x->nir, nir_opt_deref);
         nir_remove_non_entrypoints(x->nir);
         NIR_PASS(_, x->nir, nir_lower_vars_to_ssa);
         NIR_PASS(_, x->nir, nir_remove_dead_derefs);
         NIR_PASS(_, x->nir, nir_remove_dead_variables,
                  nir_var_function_temp, NULL);
         nir_convert_from_ssa(x->nir, true, true);
         nir_lower_locals_to_regs(x->nir, 1);
         NIR_PASS(_, x->nir, nir_lower_reg_intrinsics_to_ssa);
         /* A surviving call instruction means a callee could not
          * be inlined after all; decline with the gate's own
          * reason rather than walking calls. */
         nir_function_impl *eimpl = nir_shader_get_entrypoint(x->nir);
         bool call_left = false;
         if (eimpl) {
            nir_foreach_block(block, eimpl) {
               nir_foreach_instr(instr, block)
                  if (instr->type == nir_instr_type_call)
                     call_left = true;
            }
         }
         if (!eimpl || call_left) {
            xlate_fail(x, "multiple function impls");
            goto out;
         }
      } else if (n_impls > 1) {
         /* Cyclic call graph (trace/callable recursion) or the
          * no-inline retry: real calls.  Lower returns in every
          * impl (a divergent early return would otherwise jump
          * to the caller under a partial mask with callee mask
          * frames still open), re-run the locals spine, admit
          * only parameterless void callees, and renumber SSA
          * defs globally (indices are per-impl in NIR; the
          * translator tables are shader-wide). */
         x->multi_fn = true;
         NIR_PASS(_, x->nir, nir_lower_returns);
         NIR_PASS(_, x->nir, nir_lower_vars_to_ssa);
         NIR_PASS(_, x->nir, nir_remove_dead_derefs);
         NIR_PASS(_, x->nir, nir_remove_dead_variables,
                  nir_var_function_temp, NULL);
         nir_convert_from_ssa(x->nir, true, true);
         nir_lower_locals_to_regs(x->nir, 1);
         NIR_PASS(_, x->nir, nir_lower_reg_intrinsics_to_ssa);
         nir_foreach_function(func, x->nir) {
            if (!func->impl)
               continue;
            if (func->num_params != 0) {
               xlate_fail(x, "multi-impl function with parameters");
               goto out;
            }
            nir_foreach_block(block, func->impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_call)
                     continue;
                  nir_call_instr *call = nir_instr_as_call(instr);
                  if (call->num_params != 0 || !call->callee ||
                      !call->callee->impl ||
                      call->callee->num_params != 0) {
                     xlate_fail(x, "call outside parameterless "
                                   "multi-impl subset");
                     goto out;
                  }
               }
            }
         }
         unsigned base = 0;
         nir_foreach_function(func, x->nir) {
            if (!func->impl)
               continue;
            nir_index_ssa_defs(func->impl);
            nir_foreach_block(block, func->impl) {
               nir_foreach_instr(instr, block) {
                  nir_def *def = nir_instr_def(instr);
                  if (def)
                     def->index += base;
               }
            }
            base += func->impl->ssa_alloc;
            if (base > LGPU_MAX_DEFS) {
               xlate_fail(x, "multi-impl def count out of range");
               goto out;
            }
         }
      }
   }

   collect_io_info(x);

   nir_function_impl *impl = nir_shader_get_entrypoint(x->nir);
   if (!impl) {
      xlate_fail(x, "no entrypoint");
      goto out;
   }
   if (!x->multi_fn) {
      nir_foreach_function(func, x->nir) {
         if (func->impl && func->impl != impl) {
            xlate_fail(x, "multiple function impls");
            goto out;
         }
      }
   }

   /* RFI-loop collapse on the clone (see lgpu_collapse_rfi_loops):
    * divergence first (the operand bound reads it), then refresh
    * indices and divergence for the rewritten CF. */
   nir_divergence_analysis(x->nir);
   x->have_divergence = true;
   if (lgpu_collapse_rfi_loops(x, impl)) {
      x->rfi_collapsed = true;
      nir_index_ssa_defs(impl);
      nir_index_blocks(impl);
      nir_divergence_analysis(x->nir);
      /* Hoist the loop-invariant access out of the user loop
       * (the flat-index access repeats identically every
       * iteration). Scoped to the collapsed class; the filter
       * keeps speculation exact. */
      lgpu_rfi_licm(x);
      /* Admission-class NIR cleanup: the loop body carries the
       * non-uniform-access lowering's residue; standard scalar
       * opts shrink it before scalarization. Scoped to the
       * collapsed class like the codegen form. */
      NIR_PASS(_, x->nir, nir_opt_constant_folding);
      NIR_PASS(_, x->nir, nir_opt_algebraic);
      NIR_PASS(_, x->nir, nir_opt_copy_prop);
      NIR_PASS(_, x->nir, nir_opt_cse);
      NIR_PASS(_, x->nir, nir_opt_dce);
      nir_index_ssa_defs(impl);
      nir_index_blocks(impl);
      nir_divergence_analysis(x->nir);
   }
   x->fs_helper_free = lgpu_fs_helper_free_scan(x);

   {
      nir_function_impl *eimpl = nir_shader_get_entrypoint(x->nir);
      if (eimpl)
         collect_tex_handles(x);
      if (x->fail)
         goto out;
   }

   nir_divergence_analysis(x->nir);
   x->have_divergence = true;

   x->defs = calloc(LGPU_MAX_DEFS, sizeof(struct lgpu_def));
   x->ctx = LLVMContextCreate();
   x->mod = LLVMModuleCreateWithNameInContext("lgpu_shader", x->ctx);
   LLVMSetTarget(x->mod, "riscv32-unknown-elf");
   x->bld = LLVMCreateBuilderInContext(x->ctx);

   {
      LLVMTypeRef i32 = int_type(x, 32);
      LLVMTypeRef param_ty[4] = { i32, i32, i32, i32 };
      LLVMTypeRef fn_ty = LLVMFunctionType(
         LLVMVoidTypeInContext(x->ctx), param_ty, 4, false);
      x->func = LLVMAddFunction(x->mod, "lgpu_entry", fn_ty);
      for (unsigned i = 0; i < 4; i++)
         x->arg[i] = LLVMGetParam(x->func, i);
      if (x->multi_fn) {
         /* Entry first (offset 0), then one internal function
          * per callee impl.  Internal linkage keeps calls
          * relocation-free in .text; noinline + no tail calls
          * keep the recursion a real stack carriage the frame
          * pricing in codegen can bound. */
         unsigned n = 0;
         nir_foreach_function(func, x->nir)
            if (func->impl)
               n++;
         x->fn_nir = calloc(n, sizeof(*x->fn_nir));
         x->fn_llvm = calloc(n, sizeof(*x->fn_llvm));
         x->fn_offsets = malloc(n * sizeof(*x->fn_offsets));
         for (unsigned i = 0; i < n; i++)
            x->fn_offsets[i] = UINT64_MAX;
         x->nr_fns = n;
         x->fn_nir[0] = impl->function;
         x->fn_llvm[0] = x->func;
         unsigned idx = 1;
         LLVMTypeRef pty5[5] = { i32, i32, i32, i32, i32 };
         LLVMTypeRef fty5 = LLVMFunctionType(
            LLVMVoidTypeInContext(x->ctx), pty5, 5, false);
         nir_foreach_function(func, x->nir) {
            if (!func->impl || func->impl == impl)
               continue;
            char name[32];
            snprintf(name, sizeof(name), "lgpu_fn_%u", idx);
            LLVMValueRef fn = LLVMAddFunction(x->mod, name, fty5);
            LLVMSetLinkage(fn, LLVMInternalLinkage);
            LLVMAddAttributeAtIndex(
               fn, LLVMAttributeFunctionIndex,
               LLVMCreateEnumAttribute(
                  x->ctx, LLVMGetEnumAttributeKindForName(
                             "noinline", 8), 0));
            LLVMAddAttributeAtIndex(
               fn, LLVMAttributeFunctionIndex,
               LLVMCreateStringAttribute(
                  x->ctx, "disable-tail-calls", 18, "true", 4));
            x->fn_nir[idx] = func;
            x->fn_llvm[idx] = fn;
            idx++;
         }
         LLVMAddAttributeAtIndex(
            x->func, LLVMAttributeFunctionIndex,
            LLVMCreateStringAttribute(
               x->ctx, "disable-tail-calls", 18, "true", 4));
      }
   }

   for (unsigned s = 0; s < LGPU_MAX_OUTPUTS; s++)
      for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++)
         x->fs_color[s][i] = LLVMConstReal(f32_type(x), 0.0);
   for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++)
      x->fs_color1[i] = LLVMConstReal(f32_type(x), 0.0);
   x->fs_depth = LLVMConstReal(f32_type(x), 0.0);

   if (!xlate_function(x, impl, true))
      goto out;
   if (x->multi_fn) {
      for (unsigned i = 1; i < x->nr_fns; i++) {
         x->func = x->fn_llvm[i];
         for (unsigned a = 0; a < 4; a++)
            x->arg[a] = LLVMGetParam(x->func, a);
         x->scratch_base_arg = LLVMGetParam(x->func, 4);
         if (!xlate_function(x, x->fn_nir[i]->impl, false))
            goto out;
      }
      x->scratch_base_arg = NULL;
   }

out:
   if (x->fail) {
      *decline_kind_out = 1;
      if (lp_lgpu_debug_enabled()) {
         fprintf(stderr, "lp_lgpu: %s translation declined: %s\n",
                 stage_name(x),
                 x->fail_reason);
         nir_print_shader(x->nir, stderr);
      }
      if (x->bld)
         LLVMDisposeBuilder(x->bld);
      if (x->mod)
         LLVMDisposeModule(x->mod);
      if (x->ctx)
         LLVMContextDispose(x->ctx);
      free(x->defs);
      free(x->block_bb);
      free(x->def_slotted);
      free(x->def_slots);
      free(x->def_block);
      free(x->phi_edges);
      free(x->recon_sites);
      free(x->tex_handle_defs);
      free(x->handle_slot_img);
      free(x->handle_slot_samp);
      free(x->dyn_idx_of);
      free(x->dyn_idx2_of);
      free(x->dyn_byte_of);
      free(x->dyn_bias_of);
      free(x->def_bit_size);
      free(x->def_ncomp);
      free(x->regs);
      free(x->fn_nir);
      free(x->fn_llvm);
      free(x->fn_offsets);
      ralloc_free(x->nir);
      free(x);
      return NULL;
   }

   struct lp_lgpu_program *prog = codegen(x);
   if (prog && (stage == MESA_SHADER_COMPUTE ||
                stage == MESA_SHADER_MESH ||
                stage == MESA_SHADER_TASK))
      prog->cs_derivative_group_quads =
         nir->info.derivative_group == DERIVATIVE_GROUP_QUADS;
   if (prog && stage == MESA_SHADER_FRAGMENT) {
      /* The FS shim's depth/stencil placement (gates B-RT+B-ZS)
       * reproduces generate_fs_loop's early/late selection, whose
       * shader-side inputs are these NIR properties. */
      prog->fs_early_fragment_tests =
         nir->info.fs.early_fragment_tests ||
         nir->info.fs.post_depth_coverage;
      prog->fs_post_depth_coverage = nir->info.fs.post_depth_coverage;
      prog->fs_late_z_forced =
         (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)) ||
         (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_STENCIL)) ||
         nir->info.fs.uses_fbfetch_output || nir->info.writes_memory;
      prog->fs_deferred_z_write =
         nir->info.fs.uses_discard ||
         (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK));
      prog->fs_require_full_quads = nir->info.fs.require_full_quads;
      prog->fs_helper_free = x->fs_helper_free;
   }
   LLVMDisposeBuilder(x->bld);
   LLVMDisposeModule(x->mod);
   LLVMContextDispose(x->ctx);
   free(x->defs);
   free(x->block_bb);
   free(x->def_slotted);
   free(x->def_slots);
   free(x->def_block);
   free(x->phi_edges);
   free(x->recon_sites);
   free(x->tex_handle_defs);
   free(x->handle_slot_img);
   free(x->handle_slot_samp);
   free(x->dyn_idx_of);
   free(x->dyn_idx2_of);
   free(x->dyn_byte_of);
   free(x->dyn_bias_of);
   free(x->def_bit_size);
   free(x->def_ncomp);
   free(x->regs);
   free(x->fn_nir);
   free(x->fn_llvm);
   free(x->fn_offsets);
   ralloc_free(x->nir);
      if (prog && lp_lgpu_debug_enabled()) {
         fprintf(stderr, "lp_lgpu: %s words:", stage_name(x));
         for (unsigned wi = 0; wi < prog->n_words; wi++)
            fprintf(stderr, " %08x", prog->words[wi]);
         fprintf(stderr, "\n");
      }
   if (prog && lp_lgpu_debug_enabled())
      fprintf(stderr, "lp_lgpu: %s translated: %u words, %u interp "
              "channels, in %u / out %u slots, frame %u\n",
              stage_name(x), prog->n_words,
              prog->interp_channels, prog->nr_input_slots,
              prog->nr_output_slots, prog->frame_size);
   if (prog && lp_lgpu_debug_enabled())
      for (unsigned s = 0; s < prog->nr_tex_slots; s++) {
         const struct lp_lgpu_tex_slot *ts = &prog->tex_slots[s];
         if (ts->is_index)
            fprintf(stderr, "lp_lgpu: tex slot %u: %s index tex %u "
                    "samp %u\n",
                    s, ts->is_image ? "image" : "sampler",
                    ts->tex_index, ts->samp_index);
         else
            fprintf(stderr, "lp_lgpu: tex slot %u: %s cbuf %u offset "
                    "0x%x\n",
                    s, ts->is_image ? "image" : "sampler",
                    ts->cbuf_idx, ts->offset);
      }
   if (prog && lp_lgpu_debug_enabled())
      for (unsigned s = 0; s < prog->nr_as_slots; s++)
         fprintf(stderr, "lp_lgpu: as slot %u: cbuf %u offset 0x%x\n",
                 s, prog->as_slots[s].cbuf_idx, prog->as_slots[s].offset);
   *decline_kind_out = prog ? 0 : x->decline_kind;
   free(x);
   return prog;
}

struct lp_lgpu_program *
lp_lgpu_translate_nir(struct nir_shader *nir, unsigned stage)
{
   /* Plain form first: every program that translates today keeps
    * its exact emission.  Only a codegen decline for reach/frame
    * (kind 2) retries, in order: real calls instead of inlining
    * a multi-impl shader (the 4096-shader dispatcher), then the
    * wide setrecon tier + compact slots (ray-query tessellation).
    * Accounting fires once, on the final outcome. */
   static const struct lgpu_xlate_opts attempts[3] = {
      { false, false, false },
      { true, false, false },
      { true, true, true },
   };
   struct lp_lgpu_program *prog = NULL;
   int kind = 1;
   for (unsigned a = 0; a < 3 && !prog; a++) {
      bool saw_multi = false;
      prog = lgpu_translate_once(nir, stage, &attempts[a], &kind,
                                 &saw_multi);
      if (prog || kind != 2)
         break;
      if (a == 0 && !saw_multi)
         a = 1; /* skip no-inline: nothing to un-inline */
   }
   if (prog)
      lp_lgpu_acct_translated(lgpu_stage_str(stage), prog->n_words);
   else
      lp_lgpu_acct_declined(lgpu_stage_str(stage),
                            kind == 1 ? "xlate" : "codegen");
   return prog;
}

bool
lp_lgpu_nir_has_ray_queries(struct nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_rq_initialize ||
             intr->intrinsic == nir_intrinsic_rq_proceed ||
             intr->intrinsic == nir_intrinsic_rq_load)
            return true;
      }
   }
   return false;
}

void
lp_lgpu_program_destroy(struct lp_lgpu_program *prog)
{
   if (!prog)
      return;
   free(prog->words);
   free(prog);
}
