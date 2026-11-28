/*
 * lp_lgpu_nir.c — LGPU scalar NIR -> Xlgpu translator (Mesa LGPU sim
 * plan, milestone S2). See lp_lgpu_nir.h for the design. The Xlgpu
 * register-window problem (rtwrite names a base f-register whose 4
 * consecutive registers hold r,g,b,a; interp names its destination
 * register) is solved with inline asm using literal caller-saved
 * registers, verified against LLVM 20's RISC-V backend: interp
 * stages its result in ft11 (f31) and moves it out with fmv.x.w;
 * rtwrite stages the color in ft8-ft11 (f28-f31) and the RT index in
 * t6 (x31); all staged registers are declared as asm clobbers so the
 * allocator keeps live values out of them. The encodings in the asm
 * text are computed from lgpu_enc.h constants (generated from
 * isa/lgpu_isa.py). The emitted module contains a single function
 * and no relocations against .text (verified at translation time),
 * so the .text section bytes are the final program, entry at 0.
 */

#include "lp_lgpu_nir.h"
#include "lgpu_enc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pipe/p_defines.h"
#include "nir/nir.h"
#include "compiler/glsl_types.h"
#include "compiler/shader_enums.h"
#include "util/ralloc.h"
#include "gallivm/lp_bld_jit_sample.h"
#include "gallivm/lp_bld_limits.h"

#include <llvm-c/Core.h>
#include <llvm-c/Object.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>

/* Per-target init entry points (extern "C" in libLLVM). */
void LLVMInitializeRISCVTargetInfo(void);
void LLVMInitializeRISCVTarget(void);
void LLVMInitializeRISCVTargetMC(void);
void LLVMInitializeRISCVAsmPrinter(void);
void LLVMInitializeRISCVAsmParser(void);

bool
lp_lgpu_debug_enabled(void)
{
   static int cached = -1;
   if (cached < 0)
      cached = getenv("LGPU_DEBUG") != NULL ? 1 : 0;
   return cached != 0;
}

static unsigned
lgpu_type_size_vec4(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return glsl_count_attribute_slots(type, false) * 4;
}

#define LGPU_MAX_DEFS 16384
#define LGPU_MAX_SLOTS 64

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
   struct lgpu_def *defs;
   bool fail;
   char fail_reason[128];

   unsigned stage;
   /* FS per-input-slot interp mode bits (LGPU_INTERP_MODE_*), -1 = not
    * an input slot; position input slots are marked separately. */
   int8_t in_interp_mode[LGPU_MAX_SLOTS];
   bool in_is_position[LGPU_MAX_SLOTS];
   bool in_is_float[LGPU_MAX_SLOTS];
   bool out_is_float[LGPU_MAX_SLOTS];
   unsigned interp_channels;
   unsigned nr_input_slots;
   unsigned nr_output_slots;

   /* S3 tex: defs that produce tex handle srcs (bindless handle
    * plumbing) are skipped by the walk; uses_textures is set when a
    * tex instruction was translated. Each handle def is traced to
    * its (cbuf_idx, offset) descriptor address and deduped into
    * tex_slots; handle_slot_* maps a handle def index to its slot
    * (-1 = none), split by kind because a def's role is fixed by
    * the src type that referenced it. */
   bool *tex_handle_defs; /* [LGPU_MAX_DEFS] */
   bool uses_textures;
   struct lp_lgpu_tex_slot tex_slots[LP_LGPU_MAX_TEX_SLOTS];
   unsigned nr_tex_slots;
   int *handle_slot_img;   /* [LGPU_MAX_DEFS] */
   int *handle_slot_samp;  /* [LGPU_MAX_DEFS] */

   /* FS color output collected from store_output (FRAG_RESULT_DATA0). */
   LLVMValueRef fs_color[NIR_MAX_VEC_COMPONENTS];
   bool fs_color_written;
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
int_type(struct lgpu_xlate *x, unsigned bit_size)
{
   return LLVMIntTypeInContext(x->ctx, bit_size);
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
   LLVMValueRef v = d->comp[comp];
   if (d->is_float == want_float)
      return v;
   LLVMTypeRef ty = want_float ? f32_type(x) : int_type(x, def->bit_size);
   return LLVMBuildBitCast(x->bld, v, ty, "");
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
      (31 << 7) /* destination = ft11 (f31) */ | LGPU_OP_CUSTOM1;
   char asm_text[96];
   snprintf(asm_text, sizeof(asm_text),
            ".word 0x%08x\n\tfmv.x.w $0, ft11", word);
   const char *constraints = "=r,~{f31}";
   LLVMTypeRef asm_ty = LLVMFunctionType(int_type(x, 32), NULL, 0, false);
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   return LLVMBuildCall2(x->bld, asm_ty, asm_val, NULL, 0, "");
}

static void
emit_rtwrite(struct lgpu_xlate *x, LLVMValueRef rgba_bits[4],
             unsigned rt_index)
{
   const uint32_t word =
      (LGPU_GFXIO_FUNCT7 << 25) | (31 << 15) /* rs1 = t6 (x31) */ |
      (LGPU_RTWRITE_FUNCT3 << 12) | (28 << 7) /* fbase = ft8 (f28) */ |
      LGPU_OP_CUSTOM1;
   char asm_text[256];
   snprintf(asm_text, sizeof(asm_text),
            "fmv.w.x ft8, $0\n\tfmv.w.x ft9, $1\n\tfmv.w.x ft10, $2\n\t"
            "fmv.w.x ft11, $3\n\tmv t6, $4\n\t.word 0x%08x", word);
   LLVMTypeRef param_ty[5];
   for (unsigned i = 0; i < 5; i++)
      param_ty[i] = int_type(x, 32);
   LLVMTypeRef asm_ty =
      LLVMFunctionType(LLVMVoidTypeInContext(x->ctx), param_ty, 5, false);
   const char *constraints =
      "r,r,r,r,r,~{f28},~{f29},~{f30},~{f31},~{x31},~{memory}";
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

/* Tex (S3): stage coords in the pinned in-place f-group f24..f27
 * (fs8..fs11), lod/bias in f28 (ft8), handles in x29/x30 (t4/t5)
 * loaded from the param block (a0, qword 4 + slot), emit the tex
 * word, and move the group back out. The group registers are declared
 * as clobbers so the allocator keeps live values out of them. */
static void
emit_tex(struct lgpu_xlate *x, unsigned funct3, unsigned aux,
         LLVMValueRef coord_bits[4], LLVMValueRef lod_bits,
         LLVMValueRef img_handle, LLVMValueRef samp_handle,
         LLVMValueRef out_bits[4])
{
   const uint32_t word =
      ((((aux << 5) | LGPU_TEX_FUNCT5) & 0x7F) << 25) |
      (30 << 20) /* rs2 = t5 (x30) */ | (29 << 15) /* rs1 = t4 (x29) */ |
      ((funct3 & 0x7) << 12) | (24 << 7) /* group base = f24 */ |
      LGPU_OP_CUSTOM1;
   char asm_text[512];
   snprintf(asm_text, sizeof(asm_text),
            "fmv.w.x fs8, $4\n\tfmv.w.x fs9, $5\n\tfmv.w.x fs10, $6\n\t"
            "fmv.w.x fs11, $7\n\tfmv.w.x ft8, $8\n\tmv t4, $9\n\t"
            "mv t5, $10\n\t.word 0x%08x\n\tfmv.x.w $0, fs8\n\t"
            "fmv.x.w $1, fs9\n\tfmv.x.w $2, fs10\n\tfmv.x.w $3, fs11",
            word);
   LLVMTypeRef i32 = int_type(x, 32);
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMTypeRef out_elem[4] = { i32, i32, i32, i32 };
   LLVMTypeRef ret_ty = LLVMStructTypeInContext(x->ctx, out_elem, 4, false);
   LLVMTypeRef param_ty[7] = { i32, i32, i32, i32, i32, i64, i64 };
   LLVMTypeRef asm_ty = LLVMFunctionType(ret_ty, param_ty, 7, false);
   const char *constraints =
      "=r,=r,=r,=r,r,r,r,r,r,r,r,"
      "~{f24},~{f25},~{f26},~{f27},~{f28},~{x29},~{x30},~{memory}";
   LLVMValueRef asm_val = LLVMGetInlineAsm(asm_ty, asm_text,
                                           strlen(asm_text), constraints,
                                           strlen(constraints), true, false,
                                           LLVMInlineAsmDialectATT, false);
   LLVMValueRef args[7];
   for (unsigned i = 0; i < 4; i++)
      args[i] = coord_bits[i];
   args[4] = lod_bits;
   args[5] = img_handle;
   args[6] = samp_handle;
   LLVMValueRef call = LLVMBuildCall2(x->bld, asm_ty, asm_val, args, 7, "");
   for (unsigned i = 0; i < 4; i++)
      out_bits[i] = LLVMBuildExtractValue(x->bld, call, i, "");
}

static LLVMValueRef
param_handle(struct lgpu_xlate *x, unsigned qword)
{
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef addr = LLVMBuildAdd(x->bld, x->arg[0],
                                    LLVMConstInt(i64, qword * 8, false), "");
   LLVMValueRef ptr = LLVMBuildIntToPtr(x->bld, addr,
                                        LLVMPointerType(i64, 0), "");
   LLVMValueRef v = LLVMBuildLoad2(x->bld, i64, ptr, "");
   LLVMSetAlignment(v, 8);
   return v;
}

static void
xlate_tex(struct lgpu_xlate *x, nir_tex_instr *t)
{
   if (x->stage != MESA_SHADER_FRAGMENT) {
      xlate_fail(x, "tex outside FS subset");
      return;
   }
   unsigned funct3, aux = 0;
   switch (t->op) {
   case nir_texop_tex: funct3 = LGPU_TEX_F3_SAMPLE; break;
   case nir_texop_txl: funct3 = LGPU_TEX_F3_SAMPLE_LOD; break;
   case nir_texop_txb: funct3 = LGPU_TEX_F3_SAMPLE_BIAS; break;
   case nir_texop_tg4:
      funct3 = LGPU_TEX_F3_GATHER;
      aux = t->component;
      break;
   case nir_texop_txf: funct3 = LGPU_TEX_F3_FETCH; break;
   default:
      xlate_fail(x, "tex op outside S3 subset");
      return;
   }
   if (t->is_shadow || t->is_sparse) {
      xlate_fail(x, "shadow/sparse tex outside S3 subset");
      return;
   }
   if (t->sampler_dim != GLSL_SAMPLER_DIM_2D || t->is_array) {
      xlate_fail(x, "non-2D tex outside S3 subset");
      return;
   }
   if (t->def.bit_size != 32 || t->def.num_components > 4) {
      xlate_fail(x, "tex dest outside S3 subset");
      return;
   }
   nir_src *coord_src = NULL, *lod_src = NULL;
   nir_def *img_def = NULL, *samp_def = NULL;
   for (unsigned i = 0; i < t->num_srcs; i++) {
      switch (t->src[i].src_type) {
      case nir_tex_src_coord:
         coord_src = &t->src[i].src;
         break;
      case nir_tex_src_lod:
         if (funct3 != LGPU_TEX_F3_SAMPLE_LOD &&
             funct3 != LGPU_TEX_F3_FETCH) {
            xlate_fail(x, "tex lod src on non-lod op");
            return;
         }
         lod_src = &t->src[i].src;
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
   const bool is_fetch = funct3 == LGPU_TEX_F3_FETCH;
   LLVMValueRef coord_bits[4];
   for (unsigned c = 0; c < 4; c++) {
      if (c < t->coord_components) {
         LLVMValueRef v = def_comp_as(x, coord_src->ssa, c, !is_fetch);
         if (!v) {
            xlate_fail(x, "tex coord source missing");
            return;
         }
         coord_bits[c] = is_fetch ? v
                                  : LLVMBuildBitCast(x->bld, v,
                                                     int_type(x, 32), "");
      } else {
         coord_bits[c] = LLVMConstInt(int_type(x, 32), 0, false);
      }
   }
   LLVMValueRef lod_bits = LLVMConstInt(int_type(x, 32), 0, false);
   if (funct3 == LGPU_TEX_F3_SAMPLE_LOD ||
       funct3 == LGPU_TEX_F3_SAMPLE_BIAS || is_fetch) {
      if (!lod_src) {
         xlate_fail(x, "tex lod/bias src missing");
         return;
      }
      LLVMValueRef v = def_comp_as(x, lod_src->ssa, 0, !is_fetch);
      if (!v) {
         xlate_fail(x, "tex lod source missing");
         return;
      }
      lod_bits = is_fetch ? v
                          : LLVMBuildBitCast(x->bld, v, int_type(x, 32), "");
   }
   if (!img_def || img_def->index >= LGPU_MAX_DEFS ||
       x->handle_slot_img[img_def->index] < 0) {
      xlate_fail(x, "tex without a traced image handle slot");
      return;
   }
   const int img_slot = x->handle_slot_img[img_def->index];
   LLVMValueRef img_handle =
      param_handle(x, LGPU_PARAM_FIRST_HANDLE_QW + img_slot);
   LLVMValueRef samp_handle;
   if (samp_def) {
      if (samp_def->index >= LGPU_MAX_DEFS ||
          x->handle_slot_samp[samp_def->index] < 0) {
         xlate_fail(x, "tex sampler handle has no slot");
         return;
      }
      samp_handle = param_handle(
         x, LGPU_PARAM_FIRST_HANDLE_QW +
               x->handle_slot_samp[samp_def->index]);
   } else if (is_fetch) {
      /* nir_texop_txf needs no sampler: pass handle 0; the FS
       * callback never dereferences rs2 for fetch. */
      samp_handle = LLVMConstInt(LLVMInt64TypeInContext(x->ctx), 0, false);
   } else {
      xlate_fail(x, "tex without a sampler handle outside S3 subset");
      return;
   }
   LLVMValueRef out_bits[4];
   emit_tex(x, funct3, aux, coord_bits, lod_bits, img_handle, samp_handle,
            out_bits);
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < t->def.num_components; c++)
      comps[c] = is_fetch ? out_bits[c]
                          : LLVMBuildBitCast(x->bld, out_bits[c],
                                             f32_type(x), "");
   def_set(x, &t->def, comps, t->def.num_components, !is_fetch);
   x->uses_textures = true;
}

/* Pre-pass: collect the SSA defs of tex handle srcs and verify they
 * have no uses outside tex handle srcs. */
struct lgpu_handle_use_chk {
   struct lgpu_xlate *x;
   unsigned *uses_total;
   unsigned *uses_nonplumbing;
   bool user_plumbing;
};

static bool
lgpu_handle_use_cb(nir_src *src, void *state)
{
   struct lgpu_handle_use_chk *chk = state;
   nir_def *d = src->ssa;
   if (d && d->index < LGPU_MAX_DEFS) {
      chk->uses_total[d->index]++;
      if (!chk->user_plumbing)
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

/* Dedupe a traced (cbuf, offset, kind) triple into the program's
 * slot table; returns the slot index or -1 when the table is full. */
static int
tex_slot_for(struct lgpu_xlate *x, unsigned cbuf, uint64_t offset,
             bool is_image)
{
   if (offset > UINT32_MAX)
      return -1;
   for (unsigned s = 0; s < x->nr_tex_slots; s++)
      if (x->tex_slots[s].cbuf_idx == cbuf &&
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

/* Pre-pass: compute the bindless-handle plumbing set — the SSA defs
 * of tex handle srcs, plus (transitively) every def whose uses all
 * lie inside the plumbing or in tex handle srcs. The walk skips
 * plumbing instructions entirely; a plumbing def used by real code
 * declines the variant. */
static void
collect_tex_handles(struct lgpu_xlate *x, nir_function_impl *impl)
{
   bool *plumbing = calloc(LGPU_MAX_DEFS, sizeof(bool));
   bool *handle = calloc(LGPU_MAX_DEFS, sizeof(bool));
   x->tex_handle_defs = plumbing;
   nir_foreach_block(block, impl) {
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

   unsigned *uses_total = calloc(LGPU_MAX_DEFS, sizeof(unsigned));
   unsigned *uses_nonplumbing = calloc(LGPU_MAX_DEFS, sizeof(unsigned));
   for (unsigned iter = 0; iter < 16; iter++) {
      memset(uses_total, 0, LGPU_MAX_DEFS * sizeof(unsigned));
      memset(uses_nonplumbing, 0, LGPU_MAX_DEFS * sizeof(unsigned));
      nir_foreach_block(block, impl) {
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
            };
            nir_foreach_src(instr, lgpu_handle_use_cb, &chk);
         }
      }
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
   /* Handle defs themselves must not feed real code. */
   for (unsigned d = 0; d < LGPU_MAX_DEFS; d++)
      if (handle[d] && uses_nonplumbing[d] > 0)
         xlate_fail(x, "tex handle def used outside tex");

   /* Resolve every tex handle src to its slot. */
   if (!x->fail) {
      x->handle_slot_img = malloc(LGPU_MAX_DEFS * sizeof(int));
      x->handle_slot_samp = malloc(LGPU_MAX_DEFS * sizeof(int));
      for (unsigned d = 0; d < LGPU_MAX_DEFS; d++)
         x->handle_slot_img[d] = x->handle_slot_samp[d] = -1;
      nir_foreach_block(block, impl) {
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
               if (!d || d->index >= LGPU_MAX_DEFS ||
                   !trace_handle_def(d, 0, &cbuf, &off)) {
                  xlate_fail(x, "tex handle chain does not bottom out "
                                "at a constant-buffer base");
                  break;
               }
               const int slot = tex_slot_for(x, cbuf, off, is_image);
               if (slot < 0) {
                  xlate_fail(x, "tex handle slots exhausted or "
                                "offset out of range");
                  break;
               }
               (is_image ? x->handle_slot_img : x->handle_slot_samp)
                  [d->index] = slot;
            }
         }
      }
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
   LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
   LLVMValueRef off = LLVMBuildMul(x->bld, stride,
                                   LLVMConstInt(i64, slot, false), "");
   off = LLVMBuildAdd(x->bld, off, LLVMConstInt(i64, comp * 4, false), "");
   LLVMValueRef addr = LLVMBuildAdd(x->bld, base, off, "");
   return LLVMBuildIntToPtr(x->bld, addr,
                            LLVMPointerType(f32_type(x), 0), "");
}

/* ------------------------------------------------------------------ */
/* Intrinsics.                                                        */
/* ------------------------------------------------------------------ */

static void
xlate_load_input(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   const unsigned base = nir_intrinsic_base(instr);
   const unsigned comp0 = nir_intrinsic_component(instr);
   const unsigned ncomp = instr->def.num_components;
   if (base >= LGPU_MAX_SLOTS || instr->def.bit_size != 32) {
      xlate_fail(x, "load_input slot/bit_size out of subset");
      return;
   }
   LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];

   if (x->stage == MESA_SHADER_VERTEX) {
      /* a1 = attribute record base; one vec4 slot per input slot,
       * stride 16 bytes (ISA section 9 marshaling contract). */
      for (unsigned i = 0; i < ncomp; i++) {
         LLVMValueRef ptr = record_ptr(
            x, x->arg[1],
            LLVMConstInt(LLVMInt64TypeInContext(x->ctx), 16, false),
            base, comp0 + i);
         comps[i] = LLVMBuildLoad2(x->bld, f32_type(x), ptr, "");
         LLVMSetAlignment(comps[i], 4);
      }
      if (base + 1 > x->nr_input_slots)
         x->nr_input_slots = base + 1;
      def_set(x, &instr->def, comps, ncomp, true);
      return;
   }

   /* Fragment: interp per component. */
   if (x->in_is_position[base]) {
      xlate_fail(x, "load_input of position slot (system value path)");
      return;
   }
   const int mode = x->in_interp_mode[base];
   if (mode < 0 || !x->in_is_float[base]) {
      xlate_fail(x, "load_input of unknown/non-float FS input");
      return;
   }
   for (unsigned i = 0; i < ncomp; i++) {
      const unsigned attr = base * 4 + comp0 + i;
      LLVMValueRef bits = emit_interp(x, attr, (unsigned)mode);
      comps[i] = LLVMBuildBitCast(x->bld, bits, f32_type(x), "");
      if (attr + 1 > x->interp_channels)
         x->interp_channels = attr + 1;
   }
   def_set(x, &instr->def, comps, ncomp, true);
}

static void
xlate_store_output(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   const unsigned base = nir_intrinsic_base(instr);
   const unsigned comp0 = nir_intrinsic_component(instr);
   const unsigned mask = nir_intrinsic_write_mask(instr);
   nir_src *offset = nir_get_io_offset_src(instr);
   if (!nir_src_is_const(*offset) || nir_src_as_uint(*offset) != 0) {
      xlate_fail(x, "store_output with non-constant offset");
      return;
   }
   if (base >= LGPU_MAX_SLOTS || nir_src_bit_size(instr->src[0]) != 32) {
      xlate_fail(x, "store_output slot/bit_size out of subset");
      return;
   }

   if (x->stage == MESA_SHADER_VERTEX) {
      if (!x->out_is_float[base]) {
         xlate_fail(x, "store_output of non-float VS output");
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
         /* a2 = output slot base, a3 = slot stride (bytes). */
         LLVMValueRef ptr = record_ptr(x, x->arg[2], x->arg[3], base,
                                       comp0 + i);
         LLVMValueRef store = LLVMBuildStore(x->bld, v, ptr);
         LLVMSetAlignment(store, 4);
      }
      if (base + 1 > x->nr_output_slots)
         x->nr_output_slots = base + 1;
      return;
   }

   /* Fragment: only FRAG_RESULT_DATA0 in the S2 subset. */
   const struct nir_io_semantics sem = nir_intrinsic_io_semantics(instr);
   if (sem.location != FRAG_RESULT_DATA0) {
      xlate_fail(x, "store_output to non-DATA0 FS output");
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
      x->fs_color[comp0 + i] = v;
   }
   x->fs_color_written = true;
}

static void
xlate_intrinsic(struct lgpu_xlate *x, nir_intrinsic_instr *instr)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_input:
      xlate_load_input(x, instr);
      break;
   case nir_intrinsic_store_output:
      xlate_store_output(x, instr);
      break;
   default:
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
   if (def->bit_size != 32 && def->bit_size != 1) {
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

   const nir_op_info *info = &nir_op_infos[op];
   const bool out_float = (info->output_type & nir_type_float) != 0;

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
      LLVMValueRef r = NULL;
      switch (op) {
      case nir_op_fadd: r = LLVMBuildFAdd(x->bld, a, b, ""); break;
      case nir_op_fsub: r = LLVMBuildFSub(x->bld, a, b, ""); break;
      case nir_op_fmul: r = LLVMBuildFMul(x->bld, a, b, ""); break;
      case nir_op_fdiv: r = LLVMBuildFDiv(x->bld, a, b, ""); break;
      case nir_op_fneg: r = LLVMBuildFNeg(x->bld, a, ""); break;
      case nir_op_fabs: {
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
      case nir_op_ineg: r = LLVMBuildNeg(x->bld, a, ""); break;
      case nir_op_iand: r = LLVMBuildAnd(x->bld, a, b, ""); break;
      case nir_op_ior:  r = LLVMBuildOr(x->bld, a, b, ""); break;
      case nir_op_ixor: r = LLVMBuildXor(x->bld, a, b, ""); break;
      case nir_op_inot: r = LLVMBuildNot(x->bld, a, ""); break;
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
      case nir_op_i2f32:
         if (alu->src[0].src.ssa->bit_size != 32) {
            xlate_fail(x, "i2f32 source width outside subset");
            return;
         }
         r = LLVMBuildSIToFP(x->bld, a, f32_type(x), "");
         break;
      case nir_op_u2f32:
         if (alu->src[0].src.ssa->bit_size != 32) {
            xlate_fail(x, "u2f32 source width outside subset");
            return;
         }
         r = LLVMBuildUIToFP(x->bld, a, f32_type(x), "");
         break;
      case nir_op_f2i32:
         r = LLVMBuildFPToSI(x->bld, a, int_type(x, 32), "");
         break;
      case nir_op_f2u32:
         r = LLVMBuildFPToUI(x->bld, a, int_type(x, 32), "");
         break;
      case nir_op_f2f32:
         if (alu->src[0].src.ssa->bit_size != 32) {
            xlate_fail(x, "f2f32 source width outside subset");
            return;
         }
         r = a;
         break;
      case nir_op_i2i32:
         if (alu->src[0].src.ssa->bit_size != 32) {
            xlate_fail(x, "i2i32 source width outside subset");
            return;
         }
         r = a;
         break;
      case nir_op_b2i32:
         r = (LLVMTypeOf(a) == int_type(x, 32))
                ? a
                : LLVMBuildZExt(x->bld, a, int_type(x, 32), "");
         break;
      case nir_op_bcsel: {
         LLVMValueRef cond = def_comp_as(x, alu->src[0].src.ssa,
                                         alu->src[0].swizzle[c], false);
         LLVMValueRef tv = def_comp_as(x, alu->src[1].src.ssa,
                                       alu->src[1].swizzle[c], out_float);
         LLVMValueRef fv = def_comp_as(x, alu->src[2].src.ssa,
                                       alu->src[2].swizzle[c], out_float);
         if (!cond || !tv || !fv) {
            xlate_fail(x, "bcsel source missing");
            return;
         }
         LLVMValueRef c1 = LLVMBuildICmp(
            x->bld, LLVMIntNE, cond,
            LLVMConstInt(LLVMTypeOf(cond), 0, false), "");
         r = LLVMBuildSelect(x->bld, c1, tv, fv, "");
         break;
      }
      default:
         xlate_fail(x, "alu op outside S2 subset");
         return;
      }
      if (!r) {
         xlate_fail(x, "alu lowering failed");
         return;
      }
      comps[c] = r;
   }
   def_set(x, def, comps, ncomp, out_float);
}

/* ------------------------------------------------------------------ */
/* Function translation + codegen.                                    */
/* ------------------------------------------------------------------ */

static void
collect_io_info(struct lgpu_xlate *x)
{
   memset(x->in_interp_mode, -1, sizeof(x->in_interp_mode));
   nir_foreach_shader_in_variable(var, x->nir) {
      const unsigned slot = var->data.driver_location;
      if (slot >= LGPU_MAX_SLOTS)
         continue;
      const enum glsl_base_type bt =
         glsl_get_base_type(glsl_without_array(var->type));
      x->in_is_float[slot] =
         bt == GLSL_TYPE_FLOAT || bt == GLSL_TYPE_FLOAT16;
      if (var->data.location == VARYING_SLOT_POS) {
         x->in_is_position[slot] = true;
         continue;
      }
      if (x->stage != MESA_SHADER_FRAGMENT)
         continue;
      /* Mirror lp_create_fs_state's mapping (lp_state_fs.c) exactly:
       * NONE on a non-integer, non-color input is PERSPECTIVE. */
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
   }
   nir_foreach_shader_out_variable(var, x->nir) {
      const unsigned slot = var->data.driver_location;
      if (slot >= LGPU_MAX_SLOTS)
         continue;
      const enum glsl_base_type bt =
         glsl_get_base_type(glsl_without_array(var->type));
      x->out_is_float[slot] =
         bt == GLSL_TYPE_FLOAT || bt == GLSL_TYPE_FLOAT16;
   }
}

static bool
xlate_function(struct lgpu_xlate *x, nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (x->fail)
            return false;
         switch (instr->type) {
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (x->tex_handle_defs &&
                x->tex_handle_defs[alu->def.index])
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
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (x->tex_handle_defs &&
                x->tex_handle_defs[lc->def.index])
               break; /* bindless handle plumbing: skipped (S3) */
            if (lc->def.bit_size != 32) {
               xlate_fail(x, "load_const bit_size outside S2 subset");
               return false;
            }
            LLVMValueRef comps[NIR_MAX_VEC_COMPONENTS];
            for (unsigned i = 0; i < lc->def.num_components; i++)
               comps[i] = LLVMConstInt(int_type(x, 32),
                                       (uint32_t)lc->value[i].u64, false);
            def_set(x, &lc->def, comps, lc->def.num_components, false);
            break;
         }
         case nir_instr_type_jump: {
            nir_jump_instr *jump = nir_instr_as_jump(instr);
            if (jump->type != nir_jump_return) {
               xlate_fail(x, "non-return jump (control flow) in subset");
               return false;
            }
            break;
         }
         default:
            xlate_fail(x, "instruction type outside S2 subset");
            return false;
         }
      }
   }
   return !x->fail;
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

   LLVMTargetRef target;
   if (LLVMGetTargetFromTriple("riscv64-unknown-elf", &target, &err)) {
      if (lp_lgpu_debug_enabled())
         fprintf(stderr, "lp_lgpu: no RISC-V target: %s\n", err);
      return NULL;
   }
   LLVMTargetMachineRef tm = LLVMCreateTargetMachine(
      target, "riscv64-unknown-elf", "generic-rv64", "+m,+a,+f,+d,-c",
      LLVMCodeGenLevelDefault, LLVMRelocStatic, LLVMCodeModelSmall);
   if (!tm)
      return NULL;

   LLVMMemoryBufferRef obj = NULL;
   if (LLVMTargetMachineEmitToMemoryBuffer(tm, x->mod, LLVMObjectFile,
                                           &err, &obj)) {
      if (lp_lgpu_debug_enabled())
         fprintf(stderr, "lp_lgpu: codegen failed: %s\n", err);
      LLVMDisposeTargetMachine(tm);
      return NULL;
   }
   LLVMDisposeTargetMachine(tm);

   LLVMObjectFileRef of = LLVMCreateObjectFile(obj);
   if (!of)
      return NULL;

   struct lp_lgpu_program *prog = NULL;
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
       * defined first in the module). */
      bool entry_at_zero = false;
      LLVMSymbolIteratorRef sym = LLVMGetSymbols(of);
      for (; !LLVMIsSymbolIteratorAtEnd(of, sym);
           LLVMMoveToNextSymbol(sym)) {
         const char *sname = LLVMGetSymbolName(sym);
         if (sname && strcmp(sname, "lgpu_entry") == 0) {
            entry_at_zero = LLVMGetSymbolAddress(sym) == 0;
            break;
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

   if (prog) {
      prog->stage = x->stage;
      prog->interp_channels = x->interp_channels;
      prog->nr_input_slots = x->nr_input_slots;
      prog->nr_output_slots = x->nr_output_slots;
      prog->uses_textures = x->uses_textures;
      prog->nr_tex_slots = x->nr_tex_slots;
      memcpy(prog->tex_slots, x->tex_slots, sizeof(x->tex_slots));
   }
   return prog;
}

struct lp_lgpu_program *
lp_lgpu_translate_nir(struct nir_shader *nir, unsigned stage)
{
   if (!nir)
      return NULL;

   struct lgpu_xlate *x = calloc(1, sizeof(*x));
   x->stage = stage;

   /* Clone: the caller's NIR belongs to the native path and must not
    * be modified (fallback keeps it). Lower IO derefs to intrinsics
    * on the clone only (same recipe as lvp_nir_lower_blend). */
   x->nir = nir_shader_clone(NULL, nir);
   if (!x->nir) {
      free(x);
      return NULL;
   }
   NIR_PASS(_, x->nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            lgpu_type_size_vec4, 0);

   collect_io_info(x);

   nir_function_impl *impl = nir_shader_get_entrypoint(x->nir);
   if (!impl) {
      xlate_fail(x, "no entrypoint");
      goto out;
   }
   /* Only the entrypoint may carry code in the S2 subset. */
   nir_foreach_function(func, x->nir) {
      if (func->impl && func->impl != impl) {
         xlate_fail(x, "multiple function impls");
         goto out;
      }
   }

   {
      nir_function_impl *eimpl = nir_shader_get_entrypoint(x->nir);
      if (eimpl)
         collect_tex_handles(x, eimpl);
      if (x->fail)
         goto out;
   }

   x->defs = calloc(LGPU_MAX_DEFS, sizeof(struct lgpu_def));
   x->ctx = LLVMContextCreate();
   x->mod = LLVMModuleCreateWithNameInContext("lgpu_shader", x->ctx);
   LLVMSetTarget(x->mod, "riscv64-unknown-elf");
   x->bld = LLVMCreateBuilderInContext(x->ctx);

   {
      LLVMTypeRef i64 = LLVMInt64TypeInContext(x->ctx);
      LLVMTypeRef param_ty[4] = { i64, i64, i64, i64 };
      LLVMTypeRef fn_ty = LLVMFunctionType(
         LLVMVoidTypeInContext(x->ctx), param_ty, 4, false);
      x->func = LLVMAddFunction(x->mod, "lgpu_entry", fn_ty);
      for (unsigned i = 0; i < 4; i++)
         x->arg[i] = LLVMGetParam(x->func, i);
      LLVMBasicBlockRef entry =
         LLVMAppendBasicBlockInContext(x->ctx, x->func, "entry");
      LLVMPositionBuilderAtEnd(x->bld, entry);
   }

   for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++)
      x->fs_color[i] = LLVMConstReal(f32_type(x), 0.0);

   if (!xlate_function(x, impl))
      goto out;

   if (stage == MESA_SHADER_FRAGMENT) {
      if (!x->fs_color_written) {
         xlate_fail(x, "FS writes no color output");
         goto out;
      }
      LLVMValueRef bits[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++)
         bits[i] = LLVMBuildBitCast(x->bld, x->fs_color[i],
                                    int_type(x, 32), "");
      emit_rtwrite(x, bits, 0);
   }
   emit_endpgm(x);
   LLVMBuildRetVoid(x->bld);

out:
   if (x->fail) {
      if (lp_lgpu_debug_enabled()) {
         fprintf(stderr, "lp_lgpu: %s translation declined: %s\n",
                 stage == MESA_SHADER_FRAGMENT ? "FS" : "VS",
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
      free(x->tex_handle_defs);
      free(x->handle_slot_img);
      free(x->handle_slot_samp);
      ralloc_free(x->nir);
      free(x);
      return NULL;
   }

   struct lp_lgpu_program *prog = codegen(x);
   LLVMDisposeBuilder(x->bld);
   LLVMDisposeModule(x->mod);
   LLVMContextDispose(x->ctx);
   free(x->defs);
   free(x->tex_handle_defs);
   free(x->handle_slot_img);
   free(x->handle_slot_samp);
   ralloc_free(x->nir);
      if (prog && lp_lgpu_debug_enabled()) {
         fprintf(stderr, "lp_lgpu: %s words:", stage == MESA_SHADER_FRAGMENT ? "FS" : "VS");
         for (unsigned wi = 0; wi < prog->n_words; wi++)
            fprintf(stderr, " %08x", prog->words[wi]);
         fprintf(stderr, "\n");
      }
   if (prog && lp_lgpu_debug_enabled())
      fprintf(stderr, "lp_lgpu: %s translated: %u words, %u interp "
              "channels, in %u / out %u slots\n",
              stage == MESA_SHADER_FRAGMENT ? "FS" : "VS", prog->n_words,
              prog->interp_channels, prog->nr_input_slots,
              prog->nr_output_slots);
   if (prog && lp_lgpu_debug_enabled())
      for (unsigned s = 0; s < prog->nr_tex_slots; s++)
         fprintf(stderr, "lp_lgpu: tex slot %u: %s cbuf %u offset 0x%x\n",
                 s, prog->tex_slots[s].is_image ? "image" : "sampler",
                 prog->tex_slots[s].cbuf_idx, prog->tex_slots[s].offset);
   free(x);
   return prog;
}

void
lp_lgpu_program_destroy(struct lp_lgpu_program *prog)
{
   if (!prog)
      return;
   free(prog->words);
   free(prog);
}
