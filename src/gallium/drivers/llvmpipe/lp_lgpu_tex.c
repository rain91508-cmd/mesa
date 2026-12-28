/*
 * lp_lgpu_tex.c — LGPU sim texture sampling service (Mesa LGPU sim, S3).
 *
 * Modeled on get_sample_function in lp_texture_handle.c, but for the
 * CLASSIC resources path: the wrapper takes the per-draw
 * lp_jit_resources pointer and indexes it with the compile-time
 * texture/sampler units, instead of bindless descriptor arguments.
 * Derivs are NULL: with LOD_IMPLICIT, lp_build_sample_soa_code's
 * lp_build_rho computes quad derivatives internally from the coords
 * vector, exactly as in the native FS path.
 *
 * LP_USE_TEXTURE_CACHE is 0 in this build (lp_tex_sample.h), so the
 * dynamic state never dereferences thread_data for a format cache;
 * thread_data is passed as NULL.
 *
 * The resident descriptor tables and the interpreter tex callback
 * also live here, shared by the FS and CS shims (the CS handle area
 * appended by the 2026-12-07 section 9 amendment has the FS area's
 * shape, so one builder and one callback serve both stages):
 * lp_lgpu_tex_build_tables() resolves a program's bindless tex
 * slots into resident tables + param-block handles for one launch,
 * and lp_lgpu_tex_op() executes the tex group (sample / fetch /
 * image load / image store / size) against them.
 */

#include "lp_lgpu_tex.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/shader_enums.h"
#include "util/format/u_format.h"
#include "util/os_misc.h"
#include "util/u_pointer.h"

#include "gallivm/lp_bld.h"
#include "gallivm/lp_bld_const.h"
#include "gallivm/lp_bld_init.h"
#include "gallivm/lp_bld_misc.h"
#include "gallivm/lp_bld_jit_sample.h"
#include "gallivm/lp_bld_sample.h"
#include "gallivm/lp_bld_type.h"

#include "lp_jit.h"
#include "lp_lgpu.h"
#include "lp_tex_sample.h"

struct lp_lgpu_tex_entry {
   struct lp_static_texture_state tex_state;
   struct lp_static_sampler_state samp_state;
   unsigned sample_key;
   unsigned tex_unit;
   unsigned samp_unit;
   lp_lgpu_sample_fn fn;
   struct gallivm_state *gallivm; /* kept alive for the JIT code */
   uint64_t last_use;
   /* Held references (RFI cut): an entry with refs > 0 is never
    * evicted, so a fn cached by a launch ctx stays alive for the
    * launch. in_cache is false for a heap entry built when every
    * cache slot was referenced; its last put destroys it. */
   unsigned refs;
   bool in_cache;
};

static pthread_mutex_t lp_lgpu_tex_lock = PTHREAD_MUTEX_INITIALIZER;
/* Fixed-size sampler cache table: the cache is model data, so it
 * never grows. LP_LGPU_TEX_CACHE_SIZE is a build-time parameter
 * (override with -DLP_LGPU_TEX_CACHE_SIZE=<n>). A lookup that
 * misses with a full table evicts the least-recently-used entry
 * (destroying its JIT state) instead of failing: a long process
 * (a dEQP chunk runs hundreds of texture configurations) must
 * not lose sampling for every configuration past the 64th. */
#ifndef LP_LGPU_TEX_CACHE_SIZE
#define LP_LGPU_TEX_CACHE_SIZE 64
#endif

static struct lp_lgpu_tex_entry
   lp_lgpu_tex_cache[LP_LGPU_TEX_CACHE_SIZE];
static unsigned lp_lgpu_tex_cache_nr;
static uint64_t lp_lgpu_tex_tick;
static struct lp_context_ref lp_lgpu_tex_context;
static bool lp_lgpu_tex_context_ready;

unsigned
lp_lgpu_tex_vector_length(void)
{
   return MIN2(lp_native_vector_width / 32, 16);
}

/* Residency accessor for the wrapper's dynamic state. The stock
 * lp_build_llvm_texture_residency loads the bitmap pointer
 * through gallivm->texture_descriptor -- an argument only the
 * bindless handle functions have; this wrapper samples through
 * the classic lp_jit_resources struct instead, whose
 * lp_jit_texture carries the same pointer in its residency field
 * (the union slot over the stride arrays, populated for sparse
 * textures by the resident-table builder from the descriptor).
 * Load it by byte offset, the descriptor accessor's own
 * technique. Only called under LP_SAMPLER_RESIDENCY (stex). */
static LLVMValueRef
lp_lgpu_tex_residency(struct gallivm_state *gallivm,
                      LLVMTypeRef resources_type,
                      LLVMValueRef resources_ptr,
                      unsigned texture_unit,
                      LLVMValueRef texture_unit_offset)
{
   (void)resources_type;
   (void)texture_unit_offset;
   LLVMBuilderRef builder = gallivm->builder;
   const uint64_t off =
      offsetof(struct lp_jit_resources, textures) +
      (uint64_t)texture_unit * sizeof(struct lp_jit_texture) +
      offsetof(struct lp_jit_texture, residency);
   LLVMValueRef addr =
      LLVMBuildPtrToInt(builder, resources_ptr,
                        LLVMInt64TypeInContext(gallivm->context), "");
   addr = LLVMBuildAdd(builder, addr,
                       lp_build_const_int64(gallivm, off), "");
   LLVMTypeRef residency_type =
      LLVMPointerType(LLVMInt8TypeInContext(gallivm->context), 0);
   LLVMValueRef ptr =
      LLVMBuildIntToPtr(builder, addr,
                        LLVMPointerType(residency_type, 0), "");
   return LLVMBuildLoad2(builder, residency_type, ptr, "");
}

/* Base-offset accessor for the wrapper's dynamic state. The
 * stock lp_build_llvm_texture_base_offset also reads through
 * gallivm->texture_descriptor. Through this wrapper's resources
 * path the sampled entry's base is already the view base, and a
 * texture descriptor's base_offset is 0 (it is nonzero only for
 * buffer-backed views, which never take the residency path), so
 * the offset is 0. Only called under LP_SAMPLER_RESIDENCY. */
static LLVMValueRef
lp_lgpu_tex_base_offset(struct gallivm_state *gallivm,
                        LLVMTypeRef resources_type,
                        LLVMValueRef resources_ptr,
                        unsigned texture_unit,
                        LLVMValueRef texture_unit_offset)
{
   (void)resources_type;
   (void)resources_ptr;
   (void)texture_unit;
   (void)texture_unit_offset;
   return LLVMConstInt(LLVMInt32TypeInContext(gallivm->context), 0,
                       false);
}

static lp_lgpu_sample_fn
lp_lgpu_tex_build(const struct lp_static_texture_state *tex_state,
                  const struct lp_static_sampler_state *samp_state,
                  unsigned sample_key, unsigned tex_unit, unsigned samp_unit,
                  struct gallivm_state **out_gallivm)
{
   *out_gallivm = NULL;
   if (!lp_lgpu_tex_context_ready) {
      lp_context_create(&lp_lgpu_tex_context);
      if (!lp_lgpu_tex_context.ref)
         return NULL;
      lp_lgpu_tex_context_ready = true;
   }

   struct lp_cached_code cached = { 0 };
   struct gallivm_state *gallivm =
      gallivm_create("lgpu_sample", &lp_lgpu_tex_context, &cached);
   if (!gallivm)
      return NULL;

   struct lp_sampler_static_state combined;
   memset(&combined, 0, sizeof(combined));
   combined.texture_state = *tex_state;
   combined.sampler_state = *samp_state;
   struct lp_build_sampler_soa *sampler_soa =
      lp_llvm_sampler_soa_create(&combined, 1);
   struct lp_sampler_dynamic_state *dynamic_state =
      lp_build_sampler_soa_dynamic_state(sampler_soa);
   /* The stock residency/base_offset accessors read through
    * gallivm->texture_descriptor (see lp_lgpu_tex_residency);
    * substitute the resources-path forms above. */
   dynamic_state->residency = lp_lgpu_tex_residency;
   dynamic_state->base_offset = lp_lgpu_tex_base_offset;

   struct lp_type type;
   memset(&type, 0, sizeof(type));
   type.floating = true;
   type.sign = true;
   type.norm = false;
   type.width = 32;
   type.length = MIN2(lp_native_vector_width / 32, 16);

   struct lp_compute_shader_variant_jit cs = { 0 };
   lp_jit_init_cs_types(gallivm, &cs);

   /* Wrapper: void fn(const lp_jit_resources *res, const float *coords,
    *                  const float *lod, const int32_t *offsets,
    *                  const int32_t *ms_index, const float *min_lod,
    *                  float *out) */
   LLVMTypeRef ptr_ty = LLVMPointerType(LLVMInt8TypeInContext(gallivm->context), 0);
   LLVMTypeRef param_ty[7] = { ptr_ty, ptr_ty, ptr_ty, ptr_ty, ptr_ty,
                               ptr_ty, ptr_ty };
   LLVMTypeRef fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(gallivm->context),
                                        param_ty, 7, false);
   LLVMValueRef function = LLVMAddFunction(gallivm->module, "lgpu_sample", fn_ty);
   LLVMValueRef res_ptr = LLVMGetParam(function, 0);
   LLVMValueRef coords_ptr = LLVMGetParam(function, 1);
   LLVMValueRef lod_ptr = LLVMGetParam(function, 2);
   LLVMValueRef offsets_ptr = LLVMGetParam(function, 3);
   LLVMValueRef ms_ptr = LLVMGetParam(function, 4);
   LLVMValueRef min_lod_ptr = LLVMGetParam(function, 5);
   LLVMValueRef out_ptr = LLVMGetParam(function, 6);

   LLVMBuilderRef old_builder = gallivm->builder;
   LLVMBasicBlockRef block =
      LLVMAppendBasicBlockInContext(gallivm->context, function, "entry");
   gallivm->builder = LLVMCreateBuilderInContext(gallivm->context);
   LLVMPositionBuilderAtEnd(gallivm->builder, block);

   const unsigned lod_control =
      (sample_key & LP_SAMPLER_LOD_CONTROL_MASK) >> LP_SAMPLER_LOD_CONTROL_SHIFT;
   const unsigned op_type =
      (sample_key & LP_SAMPLER_OP_TYPE_MASK) >> LP_SAMPLER_OP_TYPE_SHIFT;
   const bool is_fetch = op_type == LP_SAMPLER_OP_FETCH;

   LLVMTypeRef vec_ty = is_fetch ? lp_build_vec_type(gallivm, lp_int_type(type))
                                 : lp_build_vec_type(gallivm, type);
   LLVMTypeRef elem_ty = is_fetch ? LLVMInt32TypeInContext(gallivm->context)
                                  : LLVMFloatTypeInContext(gallivm->context);
   LLVMValueRef coords[5];
   for (unsigned c = 0; c < 5; c++) {
      LLVMValueRef gep = LLVMBuildGEP2(
         gallivm->builder, elem_ty, coords_ptr,
         (LLVMValueRef[]){ LLVMConstInt(LLVMInt32TypeInContext(gallivm->context),
                                        c * type.length, false) },
         1, "");
      coords[c] = LLVMBuildLoad2(gallivm->builder, vec_ty, gep, "");
   }

   LLVMValueRef lod = NULL;
   if (lod_control == LP_SAMPLER_LOD_BIAS ||
       lod_control == LP_SAMPLER_LOD_EXPLICIT) {
      /* The fetch path consumes the lod as an integer vector (the
       * caller passes the texel lod's raw bits); the sample/bias
       * paths consume it as a float vector. Loading a fetch lod as
       * float makes lp_build_sample_soa_code emit type-mismatched
       * vector ops (icmp/and/lshr across float and int vectors),
       * which is invalid IR and crashes the LLVM pass pipeline. */
      LLVMTypeRef lod_ty = is_fetch
         ? lp_build_vec_type(gallivm, lp_int_type(type))
         : lp_build_vec_type(gallivm, type);
      lod = LLVMBuildLoad2(gallivm->builder, lod_ty, lod_ptr, "");
   }

   /* offsets must be an array of NULLs when unused, not NULL itself:
    * lp_build_sample_soa_code dereferences offsets[0..2]
    * unconditionally in the AoS path (native callers pass an
    * array, e.g. lp_texture_handle.c). */
   LLVMValueRef offsets[3] = { NULL, NULL, NULL };
   if (sample_key & LP_SAMPLER_OFFSETS) {
      LLVMTypeRef ivec_ty = lp_build_vec_type(gallivm, lp_int_type(type));
      for (unsigned c = 0; c < 3; c++) {
         LLVMValueRef gep = LLVMBuildGEP2(
            gallivm->builder, LLVMInt32TypeInContext(gallivm->context),
            offsets_ptr,
            (LLVMValueRef[]){ LLVMConstInt(LLVMInt32TypeInContext(gallivm->context),
                                           c * type.length, false) },
            1, "");
         offsets[c] = LLVMBuildLoad2(gallivm->builder, ivec_ty, gep, "");
      }
   }
   LLVMValueRef ms_index = NULL;
   if (sample_key & LP_SAMPLER_FETCH_MS) {
      LLVMTypeRef ivec_ty = lp_build_vec_type(gallivm, lp_int_type(type));
      ms_index = LLVMBuildLoad2(gallivm->builder, ivec_ty, ms_ptr, "");
   }
   /* The shader min-lod operand (the MIN_LOD key): a per-lane
    * float vector, consumed by lp_build_sample_soa_code exactly
    * as in the native handle path (lp_texture_handle.c) -- it
    * raises the computed lod's floor inside the lod selector. */
   LLVMValueRef min_lod = NULL;
   if (sample_key & LP_SAMPLER_MIN_LOD) {
      min_lod = LLVMBuildLoad2(gallivm->builder,
                               lp_build_vec_type(gallivm, type),
                               min_lod_ptr, "");
   }

   LLVMValueRef texel_out[5] = { 0 };
   lp_build_sample_soa_code(gallivm, tex_state, samp_state, dynamic_state,
                            type, sample_key, tex_unit, samp_unit,
                            cs.jit_resources_type, res_ptr,
                            cs.jit_cs_thread_data_type, NULL,
                            coords, offsets, NULL, lod, min_lod, ms_index,
                            texel_out);

   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef gep = LLVMBuildGEP2(
         gallivm->builder, elem_ty, out_ptr,
         (LLVMValueRef[]){ LLVMConstInt(LLVMInt32TypeInContext(gallivm->context),
                                        c * type.length, false) },
         1, "");
      LLVMBuildStore(gallivm->builder, texel_out[c], gep);
   }
   if (sample_key & LP_SAMPLER_RESIDENCY) {
      /* Row 4: the per-lane residency code (the stex group).
       * gallivm produces it as an i1 vector (the AND of the
       * per-texel resident bits in lp_build_gather_resident;
       * nonzero = resident, the lavapipe NIR convention). The
       * AoS sampling path never assigns texel_out[4]; the native
       * handle path substitutes all-resident in that case
       * (lp_texture_handle.c), and this wrapper does the same.
       * Stored widened to i32 0/1. */
      LLVMValueRef res32;
      if (texel_out[4]) {
         res32 = LLVMBuildZExt(gallivm->builder, texel_out[4],
                               lp_build_int_vec_type(gallivm, type), "");
      } else {
         res32 = lp_build_const_int_vec(gallivm, lp_int_type(type), 1);
      }
      LLVMValueRef gep = LLVMBuildGEP2(
         gallivm->builder, LLVMInt32TypeInContext(gallivm->context),
         out_ptr,
         (LLVMValueRef[]){ LLVMConstInt(LLVMInt32TypeInContext(gallivm->context),
                                        4 * type.length, false) },
         1, "");
      LLVMBuildStore(gallivm->builder, res32, gep);
   }
   LLVMBuildRetVoid(gallivm->builder);

   LLVMDisposeBuilder(gallivm->builder);
   gallivm->builder = old_builder;
   free(sampler_soa);

   gallivm_verify_function(gallivm, function);
   gallivm_compile_module(gallivm);
   void *fn_ptr = func_to_pointer(gallivm_jit_function(gallivm, function,
                                                       "lgpu_sample"));
   gallivm_free_ir(gallivm);
   *out_gallivm = gallivm;
   return (lp_lgpu_sample_fn)fn_ptr;
}

lp_lgpu_sample_fn
lp_lgpu_tex_get_fn_ref(const struct lp_static_texture_state *tex_state,
                       const struct lp_static_sampler_state *samp_state,
                       unsigned sample_key, unsigned tex_unit,
                       unsigned samp_unit, void **ref_out)
{
   *ref_out = NULL;
   pthread_mutex_lock(&lp_lgpu_tex_lock);
   for (unsigned i = 0; i < lp_lgpu_tex_cache_nr; i++) {
      struct lp_lgpu_tex_entry *e = &lp_lgpu_tex_cache[i];
      if (e->fn && e->sample_key == sample_key &&
          e->tex_unit == tex_unit && e->samp_unit == samp_unit &&
          !memcmp(&e->tex_state, tex_state, sizeof(*tex_state)) &&
          !memcmp(&e->samp_state, samp_state, sizeof(*samp_state))) {
         e->refs++;
         e->last_use = ++lp_lgpu_tex_tick;
         *ref_out = e;
         lp_lgpu_sample_fn fn = e->fn;
         pthread_mutex_unlock(&lp_lgpu_tex_lock);
         return fn;
      }
   }
   struct lp_lgpu_tex_entry *slot = NULL;
   bool fresh_slot = false;
   if (lp_lgpu_tex_cache_nr < LP_LGPU_TEX_CACHE_SIZE) {
      slot = &lp_lgpu_tex_cache[lp_lgpu_tex_cache_nr++];
      fresh_slot = true;
   } else {
      for (unsigned i = 0; i < lp_lgpu_tex_cache_nr; i++) {
         struct lp_lgpu_tex_entry *e = &lp_lgpu_tex_cache[i];
         if (!e->refs && (!slot || e->last_use < slot->last_use))
            slot = e;
      }
      if (slot)
         gallivm_destroy(slot->gallivm);
      else
         slot = calloc(1, sizeof(*slot));
   }
   if (!slot) {
      pthread_mutex_unlock(&lp_lgpu_tex_lock);
      return NULL;
   }
   struct gallivm_state *gallivm = NULL;
   lp_lgpu_sample_fn fn =
      lp_lgpu_tex_build(tex_state, samp_state, sample_key, tex_unit,
                        samp_unit, &gallivm);
   if (!fn) {
      if (fresh_slot)
         lp_lgpu_tex_cache_nr--;
      else if (slot->in_cache) {
         slot->fn = NULL;
         slot->gallivm = NULL;
      } else
         free(slot);
      pthread_mutex_unlock(&lp_lgpu_tex_lock);
      return NULL;
   }
   slot->tex_state = *tex_state;
   slot->samp_state = *samp_state;
   slot->sample_key = sample_key;
   slot->tex_unit = tex_unit;
   slot->samp_unit = samp_unit;
   slot->fn = fn;
   slot->gallivm = gallivm;
   slot->last_use = ++lp_lgpu_tex_tick;
   slot->refs = 1;
   slot->in_cache = fresh_slot || slot->in_cache ||
                    (slot >= lp_lgpu_tex_cache &&
                     slot < lp_lgpu_tex_cache + LP_LGPU_TEX_CACHE_SIZE);
   *ref_out = slot;
   pthread_mutex_unlock(&lp_lgpu_tex_lock);
   return fn;
}

void
lp_lgpu_tex_put_fn_ref(void *ref)
{
   if (!ref)
      return;
   struct lp_lgpu_tex_entry *e = ref;
   pthread_mutex_lock(&lp_lgpu_tex_lock);
   if (e->refs)
      e->refs--;
   if (!e->refs && !e->in_cache) {
      gallivm_destroy(e->gallivm);
      free(e);
   }
   pthread_mutex_unlock(&lp_lgpu_tex_lock);
}

/* ------------------------------------------------------------------ */
/* Resident descriptor tables + the interpreter tex callback.        */
/* Moved from lp_lgpu_fs.c (where they were FS-only) when the        */
/* section 9 amendment gave CS the same handle area; both shims      */
/* build tables with lp_lgpu_tex_build_tables() and install          */
/* lp_lgpu_tex_op() as the warp's tex callback.                      */
/* ------------------------------------------------------------------ */

/* Descriptor format codes (isa/lgpu_isa.py DESC_FMT_*). */
#define LP_LGPU_DESC_FMT_NONE 0
#define LP_LGPU_DESC_FMT_R8G8B8A8_UNORM 1
#define LP_LGPU_DESC_FMT_R8G8B8A8_SRGB 2
#define LP_LGPU_DESC_FMT_B8G8R8A8_UNORM 3
#define LP_LGPU_DESC_FMT_B8G8R8A8_SRGB 4
#define LP_LGPU_DESC_FMT_R8_UNORM 5
#define LP_LGPU_DESC_FMT_R8G8_UNORM 6
#define LP_LGPU_DESC_FMT_R16G16B16A16_FLOAT 7
#define LP_LGPU_DESC_FMT_R32_FLOAT 8
#define LP_LGPU_DESC_FMT_R32G32_FLOAT 9
#define LP_LGPU_DESC_FMT_R32G32B32A32_FLOAT 10
#define LP_LGPU_DESC_FMT_R8G8B8A8_SNORM 11
#define LP_LGPU_DESC_FMT_D32_SFLOAT 12

struct lp_lgpu_img_desc {
   uint64_t base_va;
   uint32_t row_stride;
   uint32_t img_stride;
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint8_t format;
   uint8_t target;
   uint8_t tiling;
   uint8_t levels;
};
static_assert(sizeof(struct lp_lgpu_img_desc) == LGPU_IMG_DESC_SIZE,
              "image descriptor must be 32 bytes");

struct lp_lgpu_samp_desc {
   uint8_t wrap_s, wrap_t, wrap_r;
   uint8_t min_filter, mag_filter, mip_filter;
   uint8_t compare_func;
   uint8_t max_aniso;
   float lod_bias;
   uint8_t min_lod_x16, max_lod_x16, border_color_idx, reserved;
};
static_assert(sizeof(struct lp_lgpu_samp_desc) == LGPU_SAMP_DESC_SIZE,
              "sampler descriptor must be 16 bytes");

static uint8_t
lp_lgpu_desc_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM: return LP_LGPU_DESC_FMT_R8G8B8A8_UNORM;
   case PIPE_FORMAT_R8G8B8A8_SRGB:  return LP_LGPU_DESC_FMT_R8G8B8A8_SRGB;
   case PIPE_FORMAT_B8G8R8A8_UNORM: return LP_LGPU_DESC_FMT_B8G8R8A8_UNORM;
   case PIPE_FORMAT_B8G8R8A8_SRGB:  return LP_LGPU_DESC_FMT_B8G8R8A8_SRGB;
   case PIPE_FORMAT_R8_UNORM:      return LP_LGPU_DESC_FMT_R8_UNORM;
   case PIPE_FORMAT_R8G8_UNORM:    return LP_LGPU_DESC_FMT_R8G8_UNORM;
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      return LP_LGPU_DESC_FMT_R16G16B16A16_FLOAT;
   case PIPE_FORMAT_R32_FLOAT:     return LP_LGPU_DESC_FMT_R32_FLOAT;
   case PIPE_FORMAT_R32G32_FLOAT:  return LP_LGPU_DESC_FMT_R32G32_FLOAT;
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      return LP_LGPU_DESC_FMT_R32G32B32A32_FLOAT;
   case PIPE_FORMAT_R8G8B8A8_SNORM: return LP_LGPU_DESC_FMT_R8G8B8A8_SNORM;
   case PIPE_FORMAT_Z32_FLOAT:     return LP_LGPU_DESC_FMT_D32_SFLOAT;
   default:                        return LP_LGPU_DESC_FMT_NONE;
   }
}

/* Descriptor dimensions are shader-visible view texels.  The
 * native dynamic state carries resource pixel dimensions, and
 * gallivm's size/image paths convert them with
 * lp_build_scale_view_dims(): ceil(dim / resource block) *
 * view block, independently per axis.  Mirror that conversion
 * at publication time so dquery SIZE and the host bounds
 * checks consume the same view dimensions.  This is the
 * identity when the view and resource formats agree (and,
 * more generally, whenever their block dimensions agree). */
static uint32_t
lp_lgpu_scale_view_dim(const struct lp_static_texture_state *st,
                       uint32_t dim, bool height)
{
   if (st->res_format == st->format)
      return dim;

   const struct util_format_description *res_desc =
      util_format_description(st->res_format);
   const struct util_format_description *view_desc =
      util_format_description(st->format);
   const uint32_t res_block = height ? res_desc->block.height
                                     : res_desc->block.width;
   const uint32_t view_block = height ? view_desc->block.height
                                      : view_desc->block.width;
   if (res_block == view_block)
      return dim;
   return DIV_ROUND_UP(dim, res_block) * view_block;
}

/* (The NaN-box helpers that used to sit here are gone with the
 * RV32/Zfinx pivot: group values are raw 32-bit patterns in the
 * x registers, converted by lp_lgpu_f32_from_bits /
 * lp_lgpu_bits_from_f32 below.) */

/* Landing 2 SPR slot accessors: slot s of the bank span starting
 * at bank b for lane l. Slots are numbered across the two-bank
 * span (slot table section 0): slots 0..7 are bank b, 8..15 are
 * bank b+1, so a single absolute index serves both banks. */
static uint32_t
lp_lgpu_spr_rd(struct lp_lgpu_warp_state *w, unsigned l,
               unsigned bank, unsigned slot)
{
   return w->spr[l][bank * 8 + slot];
}

static void
lp_lgpu_spr_wr(struct lp_lgpu_warp_state *w, unsigned l,
               unsigned bank, unsigned slot, uint32_t v)
{
   w->spr[l][bank * 8 + slot] = v;
}

/* ------------------------------------------------------------------ */
/* Sparse storage addressing (gates item 3, ruled 2026-12-14).      */
/* ------------------------------------------------------------------ */

/* Log2 of the host page size, cached: llvmpipe's residency
 * bitmaps carry one bit per page of the resource allocation
 * (lp_texture.c resource_bind_backing, os_get_page_size), and
 * the sparse paths below index them by page. */
static unsigned
lp_lgpu_sparse_page_log2(void)
{
   static unsigned cached;
   if (!cached) {
      uint64_t page_size = 0;
      os_get_page_size(&page_size);
      unsigned l = 0;
      while ((1ull << l) < page_size)
         l++;
      cached = l;
   }
   return cached;
}

/* Resolve one texel of a sparse storage entry to its byte
 * offset from the entry's base, through llvmpipe's tile model
 * (llvmpipe_get_texel_offset): 64 KiB tiles over the level's
 * texel grid, tile-major, the layer term on img_stride for
 * non-3D resources and z tiling for 3D ones. The texel is
 * resident iff the resource bitmap's page bit for its full
 * resource offset (base_offset + offset) is set -- the same
 * test gallivm's lp_build_gather_resident performs, so the
 * manual paths and the fetch path share one residency source
 * (the live bitmap the table build published). Coordinates
 * are already bounds-checked by the caller. Returns false
 * when the texel's tile is unbound; the caller applies the
 * model's unbound semantics (loads read zero, stores and
 * atomics are dropped). */
static bool
lp_lgpu_sparse_texel(struct lp_lgpu_tex_ctx *ctx, unsigned img_entry,
                     const struct lp_lgpu_img_desc *desc,
                     enum pipe_format format,
                     int32_t cx, int32_t cy, int32_t cz,
                     int32_t sample,
                     uint32_t *out_offset)
{
   const uint32_t *tile = ctx->img_entry_sparse_tile[img_entry];
   const struct util_format_description *fdesc =
      util_format_description(format);
   const uint32_t bx = (uint32_t)cx / fdesc->block.width;
   const uint32_t by = (uint32_t)cy / fdesc->block.height;
   uint32_t bz = 0;
   uint32_t layer = (uint32_t)cz;
   if (ctx->img_entry_sparse_3d[img_entry]) {
      bz = (uint32_t)cz / fdesc->block.depth;
      layer = 0;
   }
   const uint32_t tw = tile[0] / fdesc->block.width;
   const uint32_t th = tile[1] / fdesc->block.height;
   const uint32_t td = tile[2] / fdesc->block.depth;
   const uint32_t ntx = DIV_ROUND_UP(desc->width, tile[0]);
   const uint32_t nty = DIV_ROUND_UP(desc->height, tile[1]);
   /* Multisample sparse entries lay each sample out as its own
    * plane at img_entry_sample_stride (lp_texture.c: sample_stride
    * is the single-sample total size, the allocation repeats it
    * per sample; the tile geometry already shrinks with the
    * sample count through util_format_get_tilesize). The sample
    * term therefore joins the offset before the residency page
    * test, exactly as gallivm adds the MS offset before its
    * residency gather. Single-sample entries carry stride 0. */
   const uint64_t offset =
      ((uint64_t)(bx / tw) + (uint64_t)(by / th) * ntx +
       (uint64_t)(bz / td) * ntx * nty) * 65536 +
      ((uint64_t)(bx % tw) + (uint64_t)(by % th) * tw +
       (uint64_t)(bz % td) * tw * th) *
         util_format_get_blocksize(format) +
      (uint64_t)layer * desc->img_stride +
      (uint64_t)(uint32_t)sample *
         ctx->img_entry_sample_stride[img_entry];
   const uint64_t page_bit =
      ctx->img_entry_sparse_base_page[img_entry] +
      (offset >> lp_lgpu_sparse_page_log2());
   const uint32_t *bitmap = ctx->img_entry_sparse_residency[img_entry];
   if (!((bitmap[page_bit >> 5] >> (page_bit & 31)) & 1))
      return false;
   *out_offset = (uint32_t)offset;
   return true;
}

/* tex.store: a direct texel write through the level entry the
 * handle names (the translator offsets the handle by the store's
 * constant lod, so the entry IS the target level: its base_va,
 * strides and dims are that level's). Landing 2: the operands
 * sit in the SOURCE SPR bank (slot table section 6: axis
 * coordinates at slots 0..2, the value components anchored at
 * slots 4..7) as raw bits; for a multisample image the sample
 * index rides slot 3 -- the post-coordinate slot, free for the
 * 2D / 2D-array shapes that are the only MS shapes -- and the
 * address gains sample * img_entry_sample_stride, the side-table
 * stride the 32-byte descriptor does not carry. The pack
 * follows the image
 * format's class (pure uint / pure sint / float) — the same choice
 * the native image op makes from the shader's src type, which
 * valid shaders keep in agreement with the format. Out-of-range
 * coordinates discard the write (image-store semantics), and so
 * does an out-of-range sample index -- the discard gallivm's
 * out_of_bounds predication applies to the same access; dead
 * (helper/killed) and exited lanes never write — a store is a
 * side effect, not data flow. The descriptor's base_va is a GPU
 * address; it is translated through the warp's region table to
 * the texel backing before the offset arithmetic. For a sparse
 * entry the offset resolves through the tile model
 * (lp_lgpu_sparse_texel) and an unbound tile drops the write.
 * A store names
 * no destination bank and creates no outstanding state. */
static bool
lp_lgpu_tex_store(struct lp_lgpu_tex_ctx *ctx,
                  struct lp_lgpu_warp_state *w,
                  const struct lp_lgpu_tex_op *op)
{
   memset(ctx->memo, 0, sizeof(ctx->memo));
   const unsigned bank = op->src_bank;
   const uint32_t part = op->active & ~op->dead & ~op->exited;
   for (uint32_t lane_m = part; lane_m; lane_m &= lane_m - 1) {
      const unsigned l = __builtin_ctz(lane_m);
      const uint64_t img_h = w->x[l][op->rs1];
      if (img_h % LGPU_IMG_DESC_SIZE != 0 ||
          img_h + LGPU_IMG_DESC_SIZE > w->tex_img_table_bytes)
         return false;
      const uint32_t img_entry = (uint32_t)(img_h / LGPU_IMG_DESC_SIZE);
      if (img_entry >= ctx->nr_img_entries)
         return false;
      const struct lp_texture_functions *funcs =
         ctx->img_entry_funcs[img_entry];
      if (!funcs)
         return false;
      const struct lp_lgpu_img_desc *desc =
         (const struct lp_lgpu_img_desc *)(w->tex_img_table + img_h);
      const int32_t cx = (int32_t)lp_lgpu_spr_rd(w, l, bank, 0);
      const int32_t cy = (int32_t)lp_lgpu_spr_rd(w, l, bank, 1);
      const int32_t cz = (int32_t)lp_lgpu_spr_rd(w, l, bank, 2);
      const int32_t sample = (int32_t)lp_lgpu_spr_rd(w, l, bank, 3);
      if (cx < 0 || cy < 0 || cz < 0 ||
          (uint32_t)cx >= desc->width || (uint32_t)cy >= desc->height ||
          (uint32_t)cz >= desc->depth ||
          sample < 0 ||
          (uint32_t)sample >=
             (ctx->img_entry_samples[img_entry] > 0
                 ? ctx->img_entry_samples[img_entry]
                 : 1))
         continue;
      const enum pipe_format format = funcs->state.static_state.format;
      uint8_t *tex_base = lp_lgpu_host_ptr(w, (uint32_t)desc->base_va, 1);
      if (!tex_base)
         return false;
      uint8_t *dst;
      if (ctx->img_entry_sparse_residency[img_entry]) {
         /* Sparse entry: the texel resolves through the tile
          * model (sample plane included); an unbound tile drops
          * the write (the model's unbound semantics). */
         uint32_t soff;
         if (!lp_lgpu_sparse_texel(ctx, img_entry, desc, format,
                                   cx, cy, cz, sample, &soff))
            continue;
         dst = tex_base + soff;
      } else {
         dst = tex_base +
            (size_t)sample *
               ctx->img_entry_sample_stride[img_entry] +
            (size_t)cz * desc->img_stride +
            (size_t)cy * desc->row_stride +
            (size_t)cx * util_format_get_blocksize(format);
      }

      const struct util_format_description *fdesc =
         util_format_description(format);
      if (fdesc->channel[0].size == 64) {
         /* 64-bit single-channel texel (ruling (a), 2026-12-07,
          * applied to the store): the width is the format's, the
          * value sits in the x pair at base+4/base+5 (low word
          * first), and the pack path cannot carry it — its
          * component words are 32-bit and the generated R64 pack
          * zero-extends src[0]. Write the texel word directly, as
          * the iatom path does. */
         if (fdesc->channel[0].shift % 8 != 0)
            return false;
         const uint64_t v = (uint64_t)lp_lgpu_spr_rd(w, l, bank, 4) |
                            ((uint64_t)lp_lgpu_spr_rd(w, l, bank, 5) << 32);
         memcpy(dst + fdesc->channel[0].shift / 8, &v, sizeof(v));
      } else {
         /* util_format_pack_rgba dispatches on the format's class
          * (pure uint / pure sint / float) and reads the four raw
          * component words in that class — exactly the bits staged
          * in the source bank's data slots 4..7. */
         uint32_t v[4];
         for (unsigned c = 0; c < 4; c++)
            v[c] = lp_lgpu_spr_rd(w, l, bank, 4 + c);
         util_format_pack_rgba(format, dst, v, 1);
      }
   }
   return true;
}

/* ------------------------------------------------------------------ */
/* Framebuffer fetch (gates item 5, ruled 2026-12-14): the         */
/* dedicated fetch path -- the texture unit never sees the         */
/* framebuffer. The block-model form is a render-backend function  */
/* reading the slice's Tile SRAM at the fragment's tile-relative   */
/* position; here the same request is serviced from the draw's     */
/* render-target state against the memory-resident surface: the    */
/* subpass slot's published entry (storage-form publication from   */
/* the attachment's own descriptor) addressed at the fragment's    */
/* position, which the FS shim's launch state carries -- the       */
/* shader supplies no coordinates, only the attachment selector    */
/* and (multisample form) the sample index. Cross-subpass reads    */
/* see the earlier subpass's completed writes (its draws have      */
/* fully rasterized into the surface before this draw runs); a     */
/* same-draw fetch sees writes committed by earlier fragments at   */
/* that pixel, because the shim commits through a pointer into     */
/* this same surface memory -- the functional model's in-order     */
/* fragment execution, with no ordering machinery added.           */
/* ------------------------------------------------------------------ */

bool
lp_lgpu_tex_fb_fetch(struct lp_lgpu_tex_ctx *ctx,
                     struct lp_lgpu_warp_state *w,
                     const struct lp_lgpu_fb_fetch_op *op,
                     const uint32_t *pix_x, const uint32_t *pix_y,
                     uint32_t view_index)
{
   const unsigned fb = op->group_base;
   if (fb + 3 > 31)
      return false;
   /* Helper (dead) lanes participate, as for tex: their fetched
    * values feed the quad's data flow. Inactive and exited lanes
    * do not. */
   const uint32_t part = op->active & ~op->exited;
   for (uint32_t lane_m = part; lane_m; lane_m &= lane_m - 1) {
      const unsigned l = __builtin_ctz(lane_m);
      const uint64_t img_h = w->x[l][op->rs1];
      if (img_h % LGPU_IMG_DESC_SIZE != 0 ||
          img_h + LGPU_IMG_DESC_SIZE > w->tex_img_table_bytes)
         return false;
      const uint32_t img_entry = (uint32_t)(img_h / LGPU_IMG_DESC_SIZE);
      if (img_entry >= ctx->nr_img_entries ||
          !ctx->img_entry_is_fetch[img_entry])
         return false;
      const struct lp_texture_functions *funcs =
         ctx->img_entry_funcs[img_entry];
      if (!funcs)
         return false;
      const struct lp_lgpu_img_desc *desc =
         (const struct lp_lgpu_img_desc *)(w->tex_img_table + img_h);
      const int32_t cx = (int32_t)pix_x[l];
      const int32_t cy = (int32_t)pix_y[l];
      const int32_t cz = (int32_t)view_index;
      const int32_t sample = (int32_t)w->x[l][op->rs2];
      uint32_t out[4] = { 0, 0, 0, 0 };
      const unsigned nsamples =
         ctx->img_entry_samples[img_entry] > 0
            ? ctx->img_entry_samples[img_entry]
            : 1;
      if (cx >= 0 && cy >= 0 && cz >= 0 &&
          (uint32_t)cx < desc->width && (uint32_t)cy < desc->height &&
          (uint32_t)cz < desc->depth &&
          sample >= 0 && (uint32_t)sample < nsamples) {
         const enum pipe_format format =
            funcs->state.static_state.format;
         uint8_t *tex_base =
            lp_lgpu_host_ptr(w, (uint32_t)desc->base_va, 1);
         if (!tex_base)
            return false;
         const uint8_t *src = tex_base +
            (size_t)sample * ctx->img_entry_sample_stride[img_entry] +
            (size_t)cz * desc->img_stride +
            (size_t)cy * desc->row_stride +
            (size_t)cx * util_format_get_blocksize(format);
         /* Conversion follows the attachment format through the
          * same machinery the color path uses. Color formats go
          * through util_format_unpack_rgba -- the exact inverse
          * of the util_format_pack_rgba the store path and the
          * FS color commit use: float-class formats unpack to
          * float words (normalized where the format is
          * normalized), pure-integer formats to raw channel
          * words (sign-extended for signed formats); the NIR
          * dest type matches the format's class by construction.
          * A depth/stencil attachment has no rgba unpack in the
          * format tables at all: the JIT format layer fetches it
          * through the z/s unpacks and replicates the value into
          * rgb with 1 in a (zzz1 / sss1, lp_bld_format_soa.c),
          * and the fetch mirrors that exactly. */
         const struct util_format_description *fdesc =
            util_format_description(format);
         if (util_format_has_depth(fdesc)) {
            float z = 0.0f, one = 1.0f;
            uint32_t zw, ow;
            util_format_unpack_z_float(format, &z, src, 1);
            memcpy(&zw, &z, sizeof(zw));
            memcpy(&ow, &one, sizeof(ow));
            out[0] = out[1] = out[2] = zw;
            out[3] = ow;
         } else if (util_format_has_stencil(fdesc)) {
            uint8_t s8 = 0;
            util_format_unpack_s_8uint(format, &s8, src, 1);
            out[0] = out[1] = out[2] = s8;
            out[3] = 1;
         } else {
            util_format_unpack_rgba(format, out, src, 1);
         }
      }
      for (unsigned c = 0; c < 4; c++)
         w->x[l][fb + c] = out[c];
   }
   return true;
}

/* ------------------------------------------------------------------ */
/* iatom group: image atomic read-modify-write (pinned 2026-12-07,  */
/* ruling (a')).                                                     */
/* ------------------------------------------------------------------ */

static float
lp_lgpu_f32_from_bits(uint32_t bits)
{
   float f;
   memcpy(&f, &bits, 4);
   return f;
}

static uint32_t
lp_lgpu_bits_from_f32(float f)
{
   uint32_t bits;
   memcpy(&bits, &f, 4);
   return bits;
}

/* The computed forms (min/max, the float ops, wrap inc/dec) have no
 * single __atomic_fetch_* builtin; they run as a compare-exchange
 * loop on the texel word, which is still one indivisible RMW from
 * every other accessor's point of view. */
typedef uint32_t (*lp_lgpu_iatom_form_fn)(uint32_t old, uint32_t operand);

static uint32_t
lp_lgpu_iatom_cas_loop(uint32_t *word, lp_lgpu_iatom_form_fn form,
                       uint32_t operand)
{
   uint32_t old = __atomic_load_n(word, __ATOMIC_SEQ_CST);
   for (;;) {
      uint32_t expected = old;
      if (__atomic_compare_exchange_n(word, &expected,
                                      form(old, operand), false,
                                      __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
         return old;
      old = expected;
   }
}

static uint32_t lp_lgpu_form_imin(uint32_t o, uint32_t v)
{ return (int32_t)o < (int32_t)v ? o : v; }
static uint32_t lp_lgpu_form_umin(uint32_t o, uint32_t v)
{ return o < v ? o : v; }
static uint32_t lp_lgpu_form_imax(uint32_t o, uint32_t v)
{ return (int32_t)o > (int32_t)v ? o : v; }
static uint32_t lp_lgpu_form_umax(uint32_t o, uint32_t v)
{ return o > v ? o : v; }
static uint32_t lp_lgpu_form_fadd(uint32_t o, uint32_t v)
{ return lp_lgpu_bits_from_f32(lp_lgpu_f32_from_bits(o) +
                               lp_lgpu_f32_from_bits(v)); }
static uint32_t lp_lgpu_form_fmin(uint32_t o, uint32_t v)
{ return lp_lgpu_bits_from_f32(fminf(lp_lgpu_f32_from_bits(o),
                                     lp_lgpu_f32_from_bits(v))); }
static uint32_t lp_lgpu_form_fmax(uint32_t o, uint32_t v)
{ return lp_lgpu_bits_from_f32(fmaxf(lp_lgpu_f32_from_bits(o),
                                     lp_lgpu_f32_from_bits(v))); }
static uint32_t lp_lgpu_form_inc_wrap(uint32_t o, uint32_t v)
{ return o == v ? 0 : o + 1; }
static uint32_t lp_lgpu_form_dec_wrap(uint32_t o, uint32_t v)
{ return o == 0 ? v : o - 1; }

/* One indivisible RMW on one texel word; returns the old value.
 * The (funct3, aux) form was validated by the caller. The direct
 * forms use the matching __atomic_fetch_* builtin; compare-exchange
 * (integer and float -- the comparison is bitwise, as in the LLVM
 * cmpxchg the native path emits) is a single compare_exchange_n:
 * the returned old value is the pre-operation word either way. */
static uint32_t
lp_lgpu_iatom_rmw(uint32_t *word, unsigned funct3, unsigned aux,
                  uint32_t value, uint32_t compare)
{
   switch (funct3) {
   case LGPU_IATOM_F3_ADD:
      switch (aux) {
      case LGPU_IATOM_AUX_ADD_IADD:
         return __atomic_fetch_add(word, value, __ATOMIC_SEQ_CST);
      case LGPU_IATOM_AUX_ADD_FADD:
         return lp_lgpu_iatom_cas_loop(word, lp_lgpu_form_fadd, value);
      case LGPU_IATOM_AUX_ADD_INC_WRAP:
         return lp_lgpu_iatom_cas_loop(word, lp_lgpu_form_inc_wrap,
                                       value);
      case LGPU_IATOM_AUX_ADD_DEC_WRAP:
         return lp_lgpu_iatom_cas_loop(word, lp_lgpu_form_dec_wrap,
                                       value);
      }
      break;
   case LGPU_IATOM_F3_SUB:
      return __atomic_fetch_sub(word, value, __ATOMIC_SEQ_CST);
   case LGPU_IATOM_F3_MIN:
      if (aux == LGPU_IATOM_AUX_MIN_IMIN)
         return lp_lgpu_iatom_cas_loop(word, lp_lgpu_form_imin, value);
      if (aux == LGPU_IATOM_AUX_MIN_UMIN)
         return lp_lgpu_iatom_cas_loop(word, lp_lgpu_form_umin, value);
      return lp_lgpu_iatom_cas_loop(word, lp_lgpu_form_fmin, value);
   case LGPU_IATOM_F3_MAX:
      if (aux == LGPU_IATOM_AUX_MAX_IMAX)
         return lp_lgpu_iatom_cas_loop(word, lp_lgpu_form_imax, value);
      if (aux == LGPU_IATOM_AUX_MAX_UMAX)
         return lp_lgpu_iatom_cas_loop(word, lp_lgpu_form_umax, value);
      return lp_lgpu_iatom_cas_loop(word, lp_lgpu_form_fmax, value);
   case LGPU_IATOM_F3_AND:
      return __atomic_fetch_and(word, value, __ATOMIC_SEQ_CST);
   case LGPU_IATOM_F3_OR:
      return __atomic_fetch_or(word, value, __ATOMIC_SEQ_CST);
   case LGPU_IATOM_F3_XOR:
      return __atomic_fetch_xor(word, value, __ATOMIC_SEQ_CST);
   case LGPU_IATOM_F3_XCHG: {
      if (aux == LGPU_IATOM_AUX_XCHG_XCHG)
         return __atomic_exchange_n(word, value, __ATOMIC_SEQ_CST);
      uint32_t expected = compare;
      __atomic_compare_exchange_n(word, &expected, value, false,
                                  __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
      return expected;
   }
   }
   return 0; /* unreachable: the caller validated the form */
}

/* The 64-bit forms (ruling (a), 2026-12-07): the same indivisible
 * discipline on the 64-bit texel word -- __atomic fetch-ops where
 * they exist, a compare-exchange loop for the computed forms, a
 * single CAS for compare-exchange. Integer forms only: the float
 * aux forms have no 64-bit counterpart in the source language
 * (the translator declines them by name); one arriving here is a
 * fault, reported by the false return. */
typedef uint64_t (*lp_lgpu_iatom_form64_fn)(uint64_t old,
                                            uint64_t operand);

static uint64_t
lp_lgpu_iatom_cas_loop64(uint64_t *word, lp_lgpu_iatom_form64_fn form,
                         uint64_t operand)
{
   uint64_t old = __atomic_load_n(word, __ATOMIC_SEQ_CST);
   for (;;) {
      uint64_t expected = old;
      if (__atomic_compare_exchange_n(word, &expected,
                                      form(old, operand), false,
                                      __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
         return old;
      old = expected;
   }
}

static uint64_t lp_lgpu_form_imin64(uint64_t o, uint64_t v)
{ return (int64_t)o < (int64_t)v ? o : v; }
static uint64_t lp_lgpu_form_umin64(uint64_t o, uint64_t v)
{ return o < v ? o : v; }
static uint64_t lp_lgpu_form_imax64(uint64_t o, uint64_t v)
{ return (int64_t)o > (int64_t)v ? o : v; }
static uint64_t lp_lgpu_form_umax64(uint64_t o, uint64_t v)
{ return o > v ? o : v; }
static uint64_t lp_lgpu_form_inc_wrap64(uint64_t o, uint64_t v)
{ return o == v ? 0 : o + 1; }
static uint64_t lp_lgpu_form_dec_wrap64(uint64_t o, uint64_t v)
{ return o == 0 ? v : o - 1; }

static bool
lp_lgpu_iatom_rmw64(uint64_t *word, unsigned funct3, unsigned aux,
                    uint64_t value, uint64_t compare, uint64_t *out)
{
   switch (funct3) {
   case LGPU_IATOM_F3_ADD:
      switch (aux) {
      case LGPU_IATOM_AUX_ADD_IADD:
         *out = __atomic_fetch_add(word, value, __ATOMIC_SEQ_CST);
         return true;
      case LGPU_IATOM_AUX_ADD_INC_WRAP:
         *out = lp_lgpu_iatom_cas_loop64(word, lp_lgpu_form_inc_wrap64,
                                         value);
         return true;
      case LGPU_IATOM_AUX_ADD_DEC_WRAP:
         *out = lp_lgpu_iatom_cas_loop64(word, lp_lgpu_form_dec_wrap64,
                                         value);
         return true;
      }
      return false; /* FADD: no 64-bit float form */
   case LGPU_IATOM_F3_SUB:
      *out = __atomic_fetch_sub(word, value, __ATOMIC_SEQ_CST);
      return true;
   case LGPU_IATOM_F3_MIN:
      if (aux == LGPU_IATOM_AUX_MIN_IMIN) {
         *out = lp_lgpu_iatom_cas_loop64(word, lp_lgpu_form_imin64,
                                         value);
         return true;
      }
      if (aux == LGPU_IATOM_AUX_MIN_UMIN) {
         *out = lp_lgpu_iatom_cas_loop64(word, lp_lgpu_form_umin64,
                                         value);
         return true;
      }
      return false; /* FMIN: no 64-bit float form */
   case LGPU_IATOM_F3_MAX:
      if (aux == LGPU_IATOM_AUX_MAX_IMAX) {
         *out = lp_lgpu_iatom_cas_loop64(word, lp_lgpu_form_imax64,
                                         value);
         return true;
      }
      if (aux == LGPU_IATOM_AUX_MAX_UMAX) {
         *out = lp_lgpu_iatom_cas_loop64(word, lp_lgpu_form_umax64,
                                         value);
         return true;
      }
      return false; /* FMAX: no 64-bit float form */
   case LGPU_IATOM_F3_AND:
      *out = __atomic_fetch_and(word, value, __ATOMIC_SEQ_CST);
      return true;
   case LGPU_IATOM_F3_OR:
      *out = __atomic_fetch_or(word, value, __ATOMIC_SEQ_CST);
      return true;
   case LGPU_IATOM_F3_XOR:
      *out = __atomic_fetch_xor(word, value, __ATOMIC_SEQ_CST);
      return true;
   case LGPU_IATOM_F3_XCHG: {
      if (aux == LGPU_IATOM_AUX_XCHG_XCHG) {
         *out = __atomic_exchange_n(word, value, __ATOMIC_SEQ_CST);
         return true;
      }
      if (aux == LGPU_IATOM_AUX_XCHG_CMPXCHG) {
         uint64_t expected = compare;
         __atomic_compare_exchange_n(word, &expected, value, false,
                                     __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
         *out = expected;
         return true;
      }
      return false; /* FCMPXCHG: no 64-bit float form */
   }
   }
   return false; /* unreachable: the caller validated the form */
}

/* iatom group: image atomic RMW, executed here in the tex service.
 * The RMW must be genuinely indivisible: llvmpipe runs a launch's
 * warps concurrently on its thread pool and the native JIT path
 * performs these atomics with real atomicrmw on the same texel
 * storage, so an unsynchronized load/compute/store here would race
 * both -- the defect shape the bus-atomic landing removed from the
 * interpreter's global AMOs. lp_lgpu_iatom_rmw() therefore works
 * directly on the texel word with __atomic builtins.
 *
 * Addressing and lane discipline mirror tex.store: the handle
 * names the level entry itself (there is no lod operand).
 * Landing 2 (slot table section 8): the source bank carries the
 * axis coords at slots 0..2 and, for a multisample image, the
 * sample index at slot 3 (addressing as in tex.store); for a
 * 32-bit texel the value
 * operand is at slot 4 and the compare operand at slot 5, while
 * a 64-bit texel takes the value pair at slots 4..5 and the
 * compare pair at slots 6..7 (low word first); out-of-range
 * lanes drop the RMW and read back 0. The atomic applies to the
 * FIRST component of the texel. The RMW width is the descriptor
 * format's first channel -- 32 or 64 bits (ruling (a),
 * 2026-12-07: width implied by the descriptor's format; the
 * encoding carries no width); the translator gates the operand
 * width to match, so anything else here is a fault, as for a bad
 * handle. Side effects are gated like a store's (dead and
 * exited lanes never write); a dead lane's result is 0 -- data
 * flow continues for dead lanes, but a helper lane's atomic
 * result is unobservable by construction. The old value is
 * written raw to destination bank slot 0 (and slot 1 for the
 * 64-bit form): the value is not a float and must not round-trip
 * through one. A writer lane whose coords are out of range
 * drops the RMW and reads back 0 in its width's form. */
static bool
lp_lgpu_tex_iatom(struct lp_lgpu_tex_ctx *ctx,
                  struct lp_lgpu_warp_state *w,
                  const struct lp_lgpu_tex_op *op)
{
   memset(ctx->memo, 0, sizeof(ctx->memo));
   const unsigned bank = op->src_bank;
   const unsigned dbank = op->dst_bank;
   switch (op->funct3) {
   case LGPU_IATOM_F3_ADD:
      if (op->aux > LGPU_IATOM_AUX_ADD_DEC_WRAP)
         return false;
      break;
   case LGPU_IATOM_F3_SUB:
      if (op->aux != LGPU_IATOM_AUX_SUB_ISUB)
         return false;
      break;
   case LGPU_IATOM_F3_MIN:
      if (op->aux > LGPU_IATOM_AUX_MIN_FMIN)
         return false;
      break;
   case LGPU_IATOM_F3_MAX:
      if (op->aux > LGPU_IATOM_AUX_MAX_FMAX)
         return false;
      break;
   case LGPU_IATOM_F3_AND:
   case LGPU_IATOM_F3_OR:
   case LGPU_IATOM_F3_XOR:
      if (op->aux != LGPU_IATOM_AUX_BITOP)
         return false;
      break;
   case LGPU_IATOM_F3_XCHG:
      if (op->aux > LGPU_IATOM_AUX_XCHG_FCMPXCHG)
         return false;
      break;
   default:
      return false;
   }
   const uint32_t part = op->active & ~op->exited;
   const uint32_t writers = part & ~op->dead;
   for (uint32_t lane_m = part; lane_m; lane_m &= lane_m - 1) {
      const unsigned l = __builtin_ctz(lane_m);
      uint64_t old_bits = 0;
      bool old_is64 = false;
      if (writers & (1u << l)) {
         const uint64_t img_h = w->x[l][op->rs1];
         if (img_h % LGPU_IMG_DESC_SIZE != 0 ||
             img_h + LGPU_IMG_DESC_SIZE > w->tex_img_table_bytes)
            return false;
         const uint32_t img_entry =
            (uint32_t)(img_h / LGPU_IMG_DESC_SIZE);
         if (img_entry >= ctx->nr_img_entries)
            return false;
         const struct lp_texture_functions *funcs =
            ctx->img_entry_funcs[img_entry];
         if (!funcs)
            return false;
         const struct lp_lgpu_img_desc *desc =
            (const struct lp_lgpu_img_desc *)(w->tex_img_table + img_h);
         const enum pipe_format format =
            funcs->state.static_state.format;
         const struct util_format_description *fdesc =
            util_format_description(format);
         if ((fdesc->channel[0].size != 32 &&
              fdesc->channel[0].size != 64) ||
             fdesc->channel[0].shift % 8 != 0)
            return false;
         old_is64 = fdesc->channel[0].size == 64;
         const int32_t cx = (int32_t)lp_lgpu_spr_rd(w, l, bank, 0);
         const int32_t cy = (int32_t)lp_lgpu_spr_rd(w, l, bank, 1);
         const int32_t cz = (int32_t)lp_lgpu_spr_rd(w, l, bank, 2);
         const int32_t sample = (int32_t)lp_lgpu_spr_rd(w, l, bank, 3);
         if (cx >= 0 && cy >= 0 && cz >= 0 &&
             (uint32_t)cx < desc->width &&
             (uint32_t)cy < desc->height &&
             (uint32_t)cz < desc->depth &&
             sample >= 0 &&
             (uint32_t)sample <
                (ctx->img_entry_samples[img_entry] > 0
                    ? ctx->img_entry_samples[img_entry]
                    : 1)) {
            uint8_t *tex_base =
               lp_lgpu_host_ptr(w, (uint32_t)desc->base_va, 1);
            if (!tex_base)
               return false;
            uint8_t *texel;
            bool bound = true;
            if (ctx->img_entry_sparse_residency[img_entry]) {
               /* Sparse entry: tile-model addressing (sample
                * plane included); an unbound tile drops the RMW
                * and the readback stays zero -- the
                * out-of-range outcome. */
               uint32_t soff;
               bound = lp_lgpu_sparse_texel(ctx, img_entry, desc,
                                            format, cx, cy, cz,
                                            sample, &soff);
               texel = tex_base + soff +
                  fdesc->channel[0].shift / 8;
            } else {
               texel = tex_base +
                  (size_t)sample *
                     ctx->img_entry_sample_stride[img_entry] +
                  (size_t)cz * desc->img_stride +
                  (size_t)cy * desc->row_stride +
                  (size_t)cx * util_format_get_blocksize(format) +
                  fdesc->channel[0].shift / 8;
            }
            if (bound && old_is64) {
               /* 64-bit operands are SPR slot pairs, low word
                * first: the value at slots 4/5, the comparand
                * at slots 6/7. */
               uint64_t old64;
               if (!lp_lgpu_iatom_rmw64(
                      (uint64_t *)(void *)texel,
                      op->funct3, op->aux,
                      (uint64_t)lp_lgpu_spr_rd(w, l, bank, 4) |
                         ((uint64_t)lp_lgpu_spr_rd(w, l, bank, 5) << 32),
                      (uint64_t)lp_lgpu_spr_rd(w, l, bank, 6) |
                         ((uint64_t)lp_lgpu_spr_rd(w, l, bank, 7) << 32),
                      &old64))
                  return false;
               old_bits = old64;
            } else if (bound) {
               old_bits = lp_lgpu_iatom_rmw(
                  (uint32_t *)(void *)texel, op->funct3, op->aux,
                  lp_lgpu_spr_rd(w, l, bank, 4),
                  lp_lgpu_spr_rd(w, l, bank, 5));
            }
         }
      }
      lp_lgpu_spr_wr(w, l, dbank, 0, (uint32_t)old_bits);
      if (old_is64)
         lp_lgpu_spr_wr(w, l, dbank, 1, (uint32_t)(old_bits >> 32));
   }
   return true;
}

/* One gallivm coord row's bits for one lane, read from the SPR
 * source bank at the slot-table layout: rows 0..nspatial-1 are
 * the spatial coordinates (SPR slots of the same numbers), the
 * array layer sits in SPR slot nspatial and is presented in the
 * gallivm layer row for the target, row 4 is the shadow
 * comparator. Every other row is zero. */
static uint32_t
lp_lgpu_coord_row_bits(struct lp_lgpu_warp_state *w, unsigned l,
                       unsigned bank, unsigned row,
                       unsigned nspatial, bool is_array,
                       unsigned layer_row, bool shadow,
                       unsigned cmp_slot)
{
   if (row < nspatial)
      return lp_lgpu_spr_rd(w, l, bank, row);
   if (row == 4)
      return shadow ? lp_lgpu_spr_rd(w, l, bank, cmp_slot) : 0;
   if (is_array && row == layer_row)
      return lp_lgpu_spr_rd(w, l, bank, nspatial);
   return 0;
}


/* tex.load / stex.load on a 64-bit-channel format (the R64 family):
 * the gallivm fetch the sample path below builds cannot carry the
 * texel -- lp_build_sample_soa_code converts its result to the
 * 32-bit sampler type, truncating every 64-bit channel to its low
 * word (the native NIR image path avoids this through
 * lp_build_img_op_soa's 64-bit texel type; the SoA sampler wrapper
 * has no such form).  Service these loads directly, with the
 * store / iatom addressing: the handle names the view's first
 * level entry and the staged lod selects the level entry (clamped
 * to the view's range, as the fetch's lod clamp does); coordinates
 * ride the source bank in the slot-table layout (spatial axes,
 * then the array layer -- cube arrays fold face + 6 * layer, the
 * store's convention); the texel lands in the destination bank as
 * the (low, high) pair at slots 0..1 with the format description's
 * swizzle fill (0, 0, 1) at slots 2..3 -- the vec4 the native
 * builder's R64 fetch produces.  Out-of-range coordinates read the
 * fill with a zero texel (the fetch's out-of-bounds select).  A
 * sparse entry resolves through the tile model: an unbound tile
 * reads zero and reports residency 0 at slot 4 for the stex form
 * (the plain form on a sparse entry reads zero too -- the storage
 * model's unbound semantics); a stex form on a plain entry reports
 * the all-resident code 1, as the sample path's fill does.
 * Multisample entries take the sample index from the lod slot, as
 * the slot table pins.  Returns false on a malformed handle (a
 * fault, as in the other paths); *serviced is set only when the
 * op was a uniform 64-bit load and has been carried out -- a
 * mixed or 32-bit op falls through to the sample path. */
static bool
lp_lgpu_tex_load64(struct lp_lgpu_tex_ctx *ctx,
                   struct lp_lgpu_warp_state *w,
                   const struct lp_lgpu_tex_op *op,
                   bool *serviced)
{
   *serviced = false;
   const unsigned bank = op->src_bank;
   const unsigned dbank = op->dst_bank;
   const bool sparse = op->group == LGPU_STEX_FUNCT5;
   const uint32_t part = op->active & ~op->exited;
   for (uint32_t lane_m = part; lane_m; lane_m &= lane_m - 1) {
      const unsigned l = __builtin_ctz(lane_m);
      const uint64_t img_h = w->x[l][op->rs1];
      if (img_h % LGPU_IMG_DESC_SIZE != 0 ||
          img_h + LGPU_IMG_DESC_SIZE > w->tex_img_table_bytes)
         return false;
      const uint32_t img_entry = (uint32_t)(img_h / LGPU_IMG_DESC_SIZE);
      if (img_entry >= ctx->nr_img_entries)
         return false;
      const struct lp_texture_functions *funcs =
         ctx->img_entry_funcs[img_entry];
      if (!funcs)
         return false;
      const struct util_format_description *fdesc =
         util_format_description(funcs->state.static_state.format);
      if (fdesc->channel[0].size != 64 ||
          fdesc->channel[0].shift % 8 != 0)
         return true; /* not a 64-bit load: the sample path's op */
   }
   *serviced = true;
   for (uint32_t lane_m = part; lane_m; lane_m &= lane_m - 1) {
      const unsigned l = __builtin_ctz(lane_m);
      const uint64_t img_h0 = w->x[l][op->rs1];
      const uint32_t entry0 = (uint32_t)(img_h0 / LGPU_IMG_DESC_SIZE);
      const struct lp_lgpu_img_desc *desc0 =
         (const struct lp_lgpu_img_desc *)(w->tex_img_table + img_h0);
      unsigned nspatial;
      bool is_array;
      switch (ctx->img_entry_shader_target[entry0]) {
      case PIPE_TEXTURE_1D:
         nspatial = 1; is_array = false; break;
      case PIPE_TEXTURE_1D_ARRAY:
         nspatial = 1; is_array = true; break;
      case PIPE_TEXTURE_2D:
      case PIPE_TEXTURE_RECT:
         nspatial = 2; is_array = false; break;
      case PIPE_TEXTURE_2D_ARRAY:
         nspatial = 2; is_array = true; break;
      case PIPE_TEXTURE_3D:
      case PIPE_TEXTURE_CUBE:
         nspatial = 3; is_array = false; break;
      case PIPE_TEXTURE_CUBE_ARRAY:
         nspatial = 3; is_array = true; break;
      case PIPE_BUFFER:
         nspatial = 1; is_array = false; break;
      default:
         return false;
      }
      const unsigned ncoord = nspatial + (is_array ? 1 : 0);
      const int32_t cx = (int32_t)lp_lgpu_spr_rd(w, l, bank, 0);
      const int32_t cy = nspatial >= 2
         ? (int32_t)lp_lgpu_spr_rd(w, l, bank, 1) : 0;
      int32_t cz = 0;
      if (ctx->img_entry_shader_target[entry0] ==
             PIPE_TEXTURE_CUBE_ARRAY) {
         cz = (int32_t)lp_lgpu_spr_rd(w, l, bank, 2) +
            6 * (int32_t)lp_lgpu_spr_rd(w, l, bank, 3);
      } else if (nspatial >= 3) {
         cz = (int32_t)lp_lgpu_spr_rd(w, l, bank, 2);
      } else if (is_array) {
         cz = (int32_t)lp_lgpu_spr_rd(w, l, bank, nspatial);
      }
      const bool ms =
         ctx->img_entry_funcs[entry0]->state.static_state.level_zero_only &&
         ctx->img_entry_dyn[entry0].last_level >= 2;
      uint32_t entry = entry0;
      const struct lp_lgpu_img_desc *desc = desc0;
      int32_t sample = 0;
      if (ms) {
         sample = (int32_t)lp_lgpu_spr_rd(w, l, bank, ncoord);
      } else if (desc0->levels > 1) {
         int32_t lod = (int32_t)lp_lgpu_spr_rd(w, l, bank, ncoord);
         if (lod < 0)
            lod = 0;
         if (lod > (int32_t)desc0->levels - 1)
            lod = (int32_t)desc0->levels - 1;
         entry = entry0 + (uint32_t)lod;
         if (entry >= ctx->nr_img_entries)
            return false;
         desc = (const struct lp_lgpu_img_desc *)
            (w->tex_img_table + (size_t)entry * LGPU_IMG_DESC_SIZE);
      }
      const enum pipe_format format =
         ctx->img_entry_funcs[entry]->state.static_state.format;
      const struct util_format_description *fdesc =
         util_format_description(format);
      uint64_t texel = 0;
      bool resident = false;
      const bool in_range =
         cx >= 0 && cy >= 0 && cz >= 0 &&
         (uint32_t)cx < desc->width &&
         (uint32_t)cy < desc->height &&
         (uint32_t)cz < desc->depth &&
         sample >= 0 &&
         (uint32_t)sample <
            (ms ? ctx->img_entry_samples[entry] : 1);
      if (in_range) {
         uint8_t *tex_base =
            lp_lgpu_host_ptr(w, (uint32_t)desc->base_va, 1);
         if (!tex_base)
            return false;
         if (ctx->img_entry_sparse_residency[entry]) {
            uint32_t soff;
            resident = lp_lgpu_sparse_texel(ctx, entry, desc, format,
                                              cx, cy, cz, sample,
                                              &soff);
            if (resident)
               memcpy(&texel,
                      tex_base + soff + fdesc->channel[0].shift / 8,
                      sizeof(texel));
         } else {
            memcpy(&texel,
                   tex_base +
                      (size_t)sample *
                         ctx->img_entry_sample_stride[entry] +
                      (size_t)cz * desc->img_stride +
                      (size_t)cy * desc->row_stride +
                      (size_t)cx * util_format_get_blocksize(format) +
                      fdesc->channel[0].shift / 8,
                   sizeof(texel));
            resident = true;
         }
      }
      lp_lgpu_spr_wr(w, l, dbank, 0, (uint32_t)texel);
      lp_lgpu_spr_wr(w, l, dbank, 1, (uint32_t)(texel >> 32));
      lp_lgpu_spr_wr(w, l, dbank, 2, 0);
      lp_lgpu_spr_wr(w, l, dbank, 3, 1);
      if (sparse) {
         const uint32_t code =
            ctx->img_entry_sparse_residency[entry]
               ? (resident ? 1 : 0) : 1;
         lp_lgpu_spr_wr(w, l, dbank, 4, code);
      }
   }
   return true;
}

static bool
lp_lgpu_tex_op_impl(void *opaque, struct lp_lgpu_warp_state *w,
                    const struct lp_lgpu_tex_op *op)
{
   struct lp_lgpu_tex_ctx *ctx = opaque;
   if (op->group == LGPU_IATOM_FUNCT5)
      return lp_lgpu_tex_iatom(ctx, w, op);
   const unsigned f3 = op->funct3;
   const bool sparse = op->group == LGPU_STEX_FUNCT5;
   if (!sparse && op->group == LGPU_TEX_FUNCT5 &&
       f3 == LGPU_TEX_F3_STORE)
      return lp_lgpu_tex_store(ctx, w, op);
   const uint32_t part = op->active & ~op->exited;
   if (!part)
      return true;

   if ((op->group == LGPU_TEX_FUNCT5 && f3 == LGPU_TEX_F3_LOAD) ||
       (sparse && f3 == LGPU_STEX_F3_LOAD)) {
      bool serviced = false;
      if (!lp_lgpu_tex_load64(ctx, w, op, &serviced))
         return false;
      if (serviced)
         return true;
   }

   const bool is_lodq = op->group == LGPU_DQUERY_FUNCT5 &&
                        f3 == LGPU_DQUERY_F3_LODQ;
   if (op->group == LGPU_DQUERY_FUNCT5 && !is_lodq) {
      /* Descriptor-query group (Landing 2): the size/levels/
       * samples query that left the tex group under ruling 7(c).
       * Register result by construction: rd names the result
       * register (the packed pair base for size), rs1 the handle
       * register, rs2 the lod register (size/size32 only). No
       * texels, no SPR banks. The packed size result is the
       * 64-bit value the retired tex SIZE form produced (width |
       * height<<16 | depth<<32 | levels<<48), landed as the x
       * pair at rd (low word) and rd+1 (high word) under the
       * RV32 pair rule; the translator stages rd = x30, so the
       * pair is x30/x31. size32 (entrants L3) writes the single
       * aux-selected dimension at full 32-bit width at rd: the
       * packed form's 16-bit fields truncate a texel buffer
       * past 65535 texels. aux must be 0 outside size32. */
      if (op->aux != 0 && f3 != LGPU_DQUERY_F3_SIZE32)
         return false;
      for (uint32_t lane_m = part; lane_m; lane_m &= lane_m - 1) {
         const unsigned l = __builtin_ctz(lane_m);
         const uint64_t img_h = w->x[l][op->rs1];
         if (img_h % LGPU_IMG_DESC_SIZE != 0 ||
             img_h + LGPU_IMG_DESC_SIZE > w->tex_img_table_bytes)
            return false;
         const struct lp_lgpu_img_desc *desc =
            (const struct lp_lgpu_img_desc *)(w->tex_img_table + img_h);
         if (f3 == LGPU_DQUERY_F3_LEVELS) {
            w->x[l][op->rd] = desc->levels;
         } else if (f3 == LGPU_DQUERY_F3_SIZE) {
            if (op->rd + 1 > 31)
               return false;
            const uint64_t level = w->x[l][op->rs2];
            uint64_t result = 0;
            if (level < desc->levels) {
               const uint64_t off = img_h + level * LGPU_IMG_DESC_SIZE;
               if (off + LGPU_IMG_DESC_SIZE > w->tex_img_table_bytes)
                  return false;
               const struct lp_lgpu_img_desc *e =
                  (const struct lp_lgpu_img_desc *)(w->tex_img_table + off);
               result = (uint64_t)(e->width & 0xFFFF) |
                        ((uint64_t)(e->height & 0xFFFF) << 16) |
                        ((uint64_t)(e->depth & 0xFFFF) << 32) |
                        ((uint64_t)desc->levels << 48);
            }
            w->x[l][op->rd] = (uint32_t)result;
            w->x[l][op->rd + 1] = (uint32_t)(result >> 32);
         } else if (f3 == LGPU_DQUERY_F3_SIZE32) {
            const uint64_t level = w->x[l][op->rs2];
            uint32_t result = 0;
            if (level < desc->levels) {
               const uint64_t off = img_h + level * LGPU_IMG_DESC_SIZE;
               if (off + LGPU_IMG_DESC_SIZE > w->tex_img_table_bytes)
                  return false;
               const struct lp_lgpu_img_desc *e =
                  (const struct lp_lgpu_img_desc *)(w->tex_img_table + off);
               result = op->aux == 0 ? e->width
                        : op->aux == 1 ? e->height
                        : op->aux == 2 ? e->depth
                                       : desc->levels;
            }
            w->x[l][op->rd] = result;
         } else if (f3 == LGPU_DQUERY_F3_SAMPLES) {
            const uint32_t img_entry =
               (uint32_t)(img_h / LGPU_IMG_DESC_SIZE);
            if (img_entry >= ctx->nr_img_entries)
               return false;
            w->x[l][op->rd] = ctx->img_entry_samples[img_entry];
         } else {
            return false;
         }
      }
      return true;
   }
   if (op->group != LGPU_TEX_FUNCT5 && !sparse && !is_lodq)
      return false;
   /* dquery.lodq (B-LODQ): the textureQueryLod form. It rides
    * the sample-class path below with the native sample key
    * (OP_LODQ, implicit lod, scalar property; HAS_LAYER added
    * per group for array targets, as lp_build_nir_sample_key
    * sets it), so gallivm itself computes the result from the
    * staged coordinates: lp_build_sample_common's is_lodq arm
    * (cube derivative transform, lp_build_lod_selector with
    * is_lodq -- lod = 0.5 * lp_build_log2(rho^2) plus the
    * sampler lod bias is the computed lod, then the
    * apply_max_lod / apply_min_lod / view-min-lod clamps --
    * and the mip-filter clamp NONE -> 0, NEAREST -> round then
    * clamp to [0, last_level - first_level], LINEAR -> clamp
    * to the same range). The state is the full static state:
    * samp_entry_static / samp_entry_jit carry the sampler's
    * min/max lod and lod bias at full float precision and
    * img_entry_dyn the view first/last level, so no x16
    * descriptor quantization enters the clamp. Coordinates
    * ride the source bank in slot-table order (spatial, layer,
    * comparator); there is no lod/min-lod/offset operand, and
    * the result pair (clamped, computed) lands at x[rd]/x[rd+1]
    * instead of a destination bank. aux must be 0 and the pair
    * must fit, as for dquery.size. */
   if (is_lodq && (op->aux != 0 || op->rd + 1 > 31))
      return false;

   /* Sample-class ops (sample / sample.lod / sample.bias / gather /
    * fetch) and tex.load, which rides the fetch path: a storage
    * image load is a texel fetch at an explicit lod against the
    * level-0 entry. Landing 2: operands are read from the SOURCE
    * SPR bank and results written to the DESTINATION SPR bank,
    * at the slot-table positions
    * (docs/spec/top/LGPU_SPR_Slot_Table.md):
    * spatial coords first, then the array layer, then the
    * lod/bias or level/sample-index scalar, then the shadow
    * comparator, then the min-lod (sampled forms, per the aux
    * MINLOD flag), then the texel offsets -- packed by presence
    * in that canonical order. The per-group slot positions are
    * computed in the group key resolution below from the form
    * and the group's descriptor target. Results land at
    * destination slots 0..3; stex forms also write the residency
    * code at destination slot 4. */
   const unsigned bank = op->src_bank;
   const unsigned dbank = op->dst_bank;
   const bool is_fetch = f3 == LGPU_TEX_F3_FETCH ||
                         f3 == LGPU_TEX_F3_LOAD;
   const bool has_lod = f3 == LGPU_TEX_F3_SAMPLE_LOD ||
                        f3 == LGPU_TEX_F3_SAMPLE_BIAS || is_fetch;
   /* Min-lod presence (user ruling, 2026-12-14): for the sampled
    * forms the word's aux MINLOD flag says the shader's min-lod
    * operand is staged in the source layout (after the
    * comparator, before the offsets). The layout alone cannot
    * carry the fact -- a staged min-lod is bit-indistinguishable
    * from a first texel offset -- so every slot position after
    * it derives from the flag. Gather's aux is the component
    * selector and fetch/load stage no min-lod: the flag is read
    * only for the three sampled forms (tex and stex groups). */
   const bool has_minlod =
      (f3 == LGPU_TEX_F3_SAMPLE || f3 == LGPU_TEX_F3_SAMPLE_LOD ||
       f3 == LGPU_TEX_F3_SAMPLE_BIAS) &&
      (op->aux & LGPU_TEX_AUX_MINLOD);
   if (lp_lgpu_tex_vector_length() != 8)
      return false;

   unsigned sample_key;
   if (is_lodq) {
      sample_key = (LP_SAMPLER_OP_LODQ << LP_SAMPLER_OP_TYPE_SHIFT) |
                   (LP_SAMPLER_LOD_IMPLICIT << LP_SAMPLER_LOD_CONTROL_SHIFT) |
                   (LP_SAMPLER_LOD_SCALAR << LP_SAMPLER_LOD_PROPERTY_SHIFT);
   } else switch (f3) {
   case LGPU_TEX_F3_SAMPLE:
      sample_key = (LP_SAMPLER_OP_TEXTURE << LP_SAMPLER_OP_TYPE_SHIFT) |
                   (LP_SAMPLER_LOD_IMPLICIT << LP_SAMPLER_LOD_CONTROL_SHIFT) |
                   (LP_SAMPLER_LOD_SCALAR << LP_SAMPLER_LOD_PROPERTY_SHIFT);
      break;
   case LGPU_TEX_F3_SAMPLE_LOD:
      sample_key = (LP_SAMPLER_OP_TEXTURE << LP_SAMPLER_OP_TYPE_SHIFT) |
                   (LP_SAMPLER_LOD_EXPLICIT << LP_SAMPLER_LOD_CONTROL_SHIFT) |
                   (LP_SAMPLER_LOD_PER_QUAD << LP_SAMPLER_LOD_PROPERTY_SHIFT);
      break;
   case LGPU_TEX_F3_SAMPLE_BIAS:
      sample_key = (LP_SAMPLER_OP_TEXTURE << LP_SAMPLER_OP_TYPE_SHIFT) |
                   (LP_SAMPLER_LOD_BIAS << LP_SAMPLER_LOD_CONTROL_SHIFT) |
                   (LP_SAMPLER_LOD_PER_QUAD << LP_SAMPLER_LOD_PROPERTY_SHIFT);
      break;
   case LGPU_TEX_F3_GATHER:
      sample_key = (LP_SAMPLER_OP_GATHER << LP_SAMPLER_OP_TYPE_SHIFT) |
                   (LP_SAMPLER_LOD_IMPLICIT << LP_SAMPLER_LOD_CONTROL_SHIFT) |
                   (LP_SAMPLER_LOD_SCALAR << LP_SAMPLER_LOD_PROPERTY_SHIFT) |
                   ((op->aux & 3) << LP_SAMPLER_GATHER_COMP_SHIFT);
      break;
   case LGPU_TEX_F3_FETCH:
   case LGPU_TEX_F3_LOAD:
      sample_key = (LP_SAMPLER_OP_FETCH << LP_SAMPLER_OP_TYPE_SHIFT) |
                   (LP_SAMPLER_LOD_EXPLICIT << LP_SAMPLER_LOD_CONTROL_SHIFT) |
                   (LP_SAMPLER_LOD_PER_ELEMENT << LP_SAMPLER_LOD_PROPERTY_SHIFT);
      break;
   default:
      return false;
   }

   /* Group participating lanes by (image entry, sampler entry).
    * The service function is fetched for unit 0 and invoked with a
    * local lp_jit_resources whose textures[0]/samplers[0] carry
    * this group's bindless state — the classic-path wrapper indexes
    * the resources by its compile-time units. */
   static const struct lp_static_sampler_state zero_samp_state;
   struct {
      uint32_t img_entry;
      uint32_t samp_entry; /* unused for fetch */
      uint32_t lanes;
      lp_lgpu_sample_fn fn;
      struct lp_jit_resources local_res;
      bool shadow;       /* group's sampler has compare mode on */
      bool ms;           /* group's texture is multisample */
      bool use_offsets;  /* some lane staged a nonzero texel offset */
      bool fill_resident; /* stex on an entry with no residency bitmap */
      bool sparse_storage; /* fetch on a sparse storage entry */
      unsigned nspatial; /* spatial coordinate count (descriptor target) */
      bool is_array;     /* target carries an array layer */
      unsigned layer_row; /* gallivm coord row carrying the layer */
      unsigned lod_slot; /* SPR slot of the lod/level/sample scalar */
      unsigned cmp_slot; /* SPR slot of the shadow comparator */
      unsigned minlod_slot; /* SPR slot of the min-lod operand */
      unsigned off_slot; /* SPR slot of offset component 0 */
      uint32_t gkey;     /* resolved sample key (memo key) */
      int memo_idx;      /* pending memo slot, -1 = none */
      uint32_t memo_slots[12];
   } groups[LP_LGPU_WARP_WIDTH];
   unsigned nr_groups = 0;
   for (uint32_t lane_m = part; lane_m; lane_m &= lane_m - 1) {
      const unsigned l = __builtin_ctz(lane_m);
      const uint64_t img_h = w->x[l][op->rs1];
      if (img_h % LGPU_IMG_DESC_SIZE != 0 ||
          img_h + LGPU_IMG_DESC_SIZE > w->tex_img_table_bytes)
         return false;
      const uint32_t img_entry = (uint32_t)(img_h / LGPU_IMG_DESC_SIZE);
      if (img_entry >= ctx->nr_img_entries)
         return false;
      const struct lp_texture_functions *funcs =
         ctx->img_entry_funcs[img_entry];
      if (!funcs)
         return false;
      uint32_t samp_entry = 0;
      if (!is_fetch) {
         /* The sampler handle rides the fixed staging register
          * t2 (x7) by convention (Landing 2): the rs2 field of
          * the tex word is the source SPR bank now. */
         const uint64_t samp_h = w->x[l][7];
         if (samp_h % LGPU_SAMP_DESC_SIZE != 0 ||
             samp_h + LGPU_SAMP_DESC_SIZE > w->tex_samp_table_bytes)
            return false;
         samp_entry = (uint32_t)(samp_h / LGPU_SAMP_DESC_SIZE);
         if (samp_entry >= ctx->nr_samp_entries)
            return false;
      }
      unsigned g;
      for (g = 0; g < nr_groups; g++)
         if (groups[g].img_entry == img_entry &&
             (is_fetch || groups[g].samp_entry == samp_entry))
            break;
      if (g == nr_groups) {
         groups[g].img_entry = img_entry;
         groups[g].samp_entry = samp_entry;
         groups[g].lanes = 0;
         nr_groups++;
      }
      groups[g].lanes |= 1u << l;
   }

   /* Per-group key resolution. Slot positions follow the slot
    * table's packed canonical order, computed from the form and
    * the group's descriptor target: spatial coordinates (count
    * by target), the array layer, the lod/bias or level/sample
    * scalar (has_lod forms), the shadow comparator, then the
    * texel offsets. Shadow-ness is a property of the group's
    * sampler (compare mode on), the same agreement the native
    * path relies on between the NIR is_shadow flag and the
    * sampler state. The service function is fetched for
    * unit 0 and invoked with a local lp_jit_resources whose
    * textures[0]/samplers[0] carry this group's bindless state -- the
    * classic-path wrapper indexes the resources by its compile-time
    * units. */
   for (unsigned g = 0; g < nr_groups; g++) {
      const struct lp_texture_functions *funcs =
         ctx->img_entry_funcs[groups[g].img_entry];
      unsigned gkey = sample_key;
      /* Residency is a per-entry property. In lp_jit_texture the
       * residency bitmap pointer shares a union with the row/img
       * stride arrays: it is a pointer only when the entry's
       * resource is sparse -- the condition gallivm itself tests
       * (static_texture_state.tiled, set from
       * PIPE_RESOURCE_FLAG_SPARSE) before gathering from it in
       * the image path. For a plain resource the union holds
       * row_stride[0] (0x100 for a 64-wide r32ui face), and
       * gallivm's gather would dereference it as an address.
       * A sparse op on a plain resource has no bitmap to gather
       * from and every texel is resident by definition; mirror
       * the native convention (lp_texture_handle.c substitutes
       * all-resident when no residency value is produced): ask
       * the service for the bitmap gather only for sparse
       * entries, and fill the resident code in the writeback
       * otherwise. */
      groups[g].fill_resident = false;
      if (sparse) {
         if (funcs->state.static_state.tiled)
            gkey |= LP_SAMPLER_RESIDENCY;
         else
            groups[g].fill_resident = true;
      }
      /* A fetch (tex.load / stex.load) on a sparse STORAGE
       * entry: the entry's synthesized dyn state carries the
       * residency bitmap in the texture convention and its
       * static state is tiled, so ask for the gather exactly
       * as for a sparse texture; the writeback then applies
       * the storage model's unbound semantics (reads return
       * zero) from the gathered code. A multisample sparse
       * entry also carries FETCH_MS: gallivm composes the
       * tiled offset, the per-sample stride offset and the
       * residency gather over their sum, which is the native
       * sparse-MS layout. Sampled forms never name storage
       * entries. */
      groups[g].sparse_storage =
         is_fetch &&
         ctx->img_entry_sparse_residency[groups[g].img_entry] != NULL;
      if (groups[g].sparse_storage)
         gkey |= LP_SAMPLER_RESIDENCY;
      groups[g].shadow = false;
      if (!is_fetch &&
          ctx->samp_entry_static[groups[g].samp_entry].compare_mode !=
             PIPE_TEX_COMPARE_NONE) {
         groups[g].shadow = true;
         gkey |= LP_SAMPLER_SHADOW;
      }
      groups[g].ms = false;
      if (is_fetch && funcs->state.static_state.level_zero_only &&
          ctx->img_entry_dyn[groups[g].img_entry].last_level >= 2) {
         /* MS texture: llvmpipe encodes nr_samples in the dynamic
          * state's last_level (a level-zero-only view whose
          * last_level is not 0 can only be that encoding); fetch
          * per-sample, the index staged in the level/sample slot
          * (slot table section 4: one slot serves both roles,
          * the descriptor decides which). */
         groups[g].ms = true;
         gkey |= LP_SAMPLER_FETCH_MS;
      }
      /* Slot positions from the entry's shader-visible target
       * (slot table section 0; published by the table build from
       * the translator's NIR dimensionality record -- the
       * llvmpipe view target flattens array views and cannot be
       * trusted to carry the layout): the coordinate block is
       * the spatial coords
       * plus the array layer when the target has one; the
       * lod/level/sample scalar, the comparator, the min-lod
       * and the offsets follow in canonical order. The gallivm layer row is the
       * row the native path reads the layer from: 2 for 1D and
       * 2D arrays, 3 for cube arrays. */
      switch (ctx->img_entry_shader_target[groups[g].img_entry]) {
      case PIPE_TEXTURE_1D:
         groups[g].nspatial = 1; groups[g].is_array = false;
         groups[g].layer_row = 2;
         break;
      case PIPE_TEXTURE_1D_ARRAY:
         groups[g].nspatial = 1; groups[g].is_array = true;
         groups[g].layer_row = 2;
         break;
      case PIPE_TEXTURE_2D:
      case PIPE_TEXTURE_RECT:
         /* Multisample textures carry these same targets in
          * this gallium version; the ms flag comes from the
          * dynamic-state heuristic above, not the target. */
         groups[g].nspatial = 2; groups[g].is_array = false;
         groups[g].layer_row = 2;
         break;
      case PIPE_TEXTURE_2D_ARRAY:
         groups[g].nspatial = 2; groups[g].is_array = true;
         groups[g].layer_row = 2;
         break;
      case PIPE_TEXTURE_3D:
      case PIPE_TEXTURE_CUBE:
         groups[g].nspatial = 3; groups[g].is_array = false;
         groups[g].layer_row = 3;
         break;
      case PIPE_TEXTURE_CUBE_ARRAY:
         groups[g].nspatial = 3; groups[g].is_array = true;
         groups[g].layer_row = 3;
         break;
      case PIPE_BUFFER:
         groups[g].nspatial = 1; groups[g].is_array = false;
         groups[g].layer_row = 2;
         break;
      default:
         return false;
      }
      const unsigned ncoord =
         groups[g].nspatial + (groups[g].is_array ? 1 : 0);
      groups[g].lod_slot = ncoord;
      groups[g].cmp_slot = ncoord + (has_lod ? 1 : 0);
      groups[g].minlod_slot =
         groups[g].cmp_slot + (groups[g].shadow ? 1 : 0);
      groups[g].off_slot =
         groups[g].minlod_slot + (has_minlod ? 1 : 0);
      groups[g].use_offsets = false;
      for (unsigned l = 0; !is_lodq && l < LP_LGPU_WARP_WIDTH &&
                            !groups[g].use_offsets;
           l++) {
         if (!(groups[g].lanes & (1u << l)))
            continue;
         for (unsigned c = 0; c < 3; c++)
            if ((int32_t)lp_lgpu_spr_rd(w, l, bank,
                                        groups[g].off_slot + c) != 0) {
               groups[g].use_offsets = true;
               break;
            }
      }
      if (groups[g].use_offsets)
         gkey |= LP_SAMPLER_OFFSETS;
      if (has_minlod)
         gkey |= LP_SAMPLER_MIN_LOD;
      if (is_lodq && groups[g].is_array)
         gkey |= LP_SAMPLER_HAS_LAYER;
      groups[g].gkey = gkey;
      groups[g].memo_idx = -1;
      {
         /* Per-launch fn cache (RFI cut): entry indices name this
          * launch's descriptors, so (img, samp, key) identifies
          * the static states exactly until the next table build
          * clears the cache. A hit takes no global lock; the held
          * reference keeps the JIT code alive across eviction. */
         struct lp_lgpu_tex_fn_cache_entry *fc =
            &ctx->fn_cache[(groups[g].img_entry * 2654435761u ^
                            groups[g].samp_entry * 40503u ^ gkey) &
                           (LP_LGPU_TEX_FN_CACHE - 1)];
         if (fc->valid && fc->img_entry == groups[g].img_entry &&
             fc->samp_entry == groups[g].samp_entry &&
             fc->gkey == gkey) {
            groups[g].fn = fc->fn;
         } else {
            void *ref = NULL;
            groups[g].fn = lp_lgpu_tex_get_fn_ref(
               &funcs->state.static_state,
               is_fetch ? &zero_samp_state
                        : &ctx->samp_entry_static[groups[g].samp_entry],
               gkey, 0, 0, &ref);
            if (!groups[g].fn)
               return false;
            if (fc->valid)
               lp_lgpu_tex_put_fn_ref(fc->ref);
            fc->img_entry = groups[g].img_entry;
            fc->samp_entry = groups[g].samp_entry;
            fc->gkey = gkey;
            fc->fn = groups[g].fn;
            fc->ref = ref;
            fc->valid = true;
         }
      }
      /* No whole-struct memset (RFI cut): lp_jit_resources is
       * ~14 KiB of unit arrays and the wrapper is compiled for
       * unit 0 only, so the service function reads exactly
       * textures[0] and samplers[0] -- both assigned below. The
       * memset was the largest single staging cost per tex op. */
      groups[g].local_res.textures[0] =
         ctx->img_entry_dyn[groups[g].img_entry];
      if (!is_fetch)
         groups[g].local_res.samplers[0] =
            ctx->samp_entry_jit[groups[g].samp_entry];
   }

   /* FS sample memo (see lp_lgpu_tex.h): uniform-operand groups
    * only, so the recorded result is every lane's result and the
    * implicit-derivative lod (zero derivative) is the same on a
    * hit. A hit writes the destination bank exactly as the
    * sample writeback would and empties the group. */
   const bool memo_ok = !is_lodq && ctx->prog &&
                        ctx->prog->stage == MESA_SHADER_FRAGMENT;
   if (memo_ok) {
      for (unsigned g = 0; g < nr_groups; g++) {
         const unsigned nslots = groups[g].off_slot + 3;
         if (nslots > 12 || !groups[g].lanes)
            continue;
         const unsigned first = __builtin_ctz(groups[g].lanes);
         bool uniform = true;
         for (uint32_t lane_m = groups[g].lanes & ~(1u << first);
              lane_m && uniform; lane_m &= lane_m - 1) {
            const unsigned l = __builtin_ctz(lane_m);
            for (unsigned s2 = 0; s2 < nslots; s2++)
               if (lp_lgpu_spr_rd(w, l, bank, s2) !=
                   lp_lgpu_spr_rd(w, first, bank, s2)) {
                  uniform = false;
                  break;
               }
         }
         if (!uniform)
            continue;
         uint32_t hash = groups[g].img_entry * 2654435761u ^
                         groups[g].samp_entry * 40503u ^
                         groups[g].gkey * 2246822519u;
         for (unsigned s2 = 0; s2 < 12; s2++) {
            groups[g].memo_slots[s2] = s2 < nslots
               ? lp_lgpu_spr_rd(w, first, bank, s2) : 0;
            hash ^= groups[g].memo_slots[s2] * 3266489917u;
            hash = (hash << 13) | (hash >> 19);
         }
         const unsigned mi = hash & (LP_LGPU_TEX_MEMO - 1);
         const uint32_t f3aux = (uint32_t)f3 |
                                ((uint32_t)op->aux << 8) |
                                ((uint32_t)sparse << 16) |
                                ((uint32_t)is_fetch << 17);
         if (ctx->memo[mi].valid &&
             ctx->memo[mi].img_entry == groups[g].img_entry &&
             ctx->memo[mi].samp_entry == groups[g].samp_entry &&
             ctx->memo[mi].gkey == groups[g].gkey &&
             ctx->memo[mi].f3aux == f3aux &&
             !memcmp(ctx->memo[mi].slots, groups[g].memo_slots,
                     sizeof(groups[g].memo_slots))) {
            for (uint32_t lane_m = groups[g].lanes; lane_m;
                 lane_m &= lane_m - 1) {
               const unsigned l = __builtin_ctz(lane_m);
               for (unsigned c = 0; c < 4; c++)
                  lp_lgpu_spr_wr(w, l, dbank, c, ctx->memo[mi].out[c]);
               if (sparse)
                  lp_lgpu_spr_wr(w, l, dbank, 4, ctx->memo[mi].out[4]);
            }
            groups[g].lanes = 0;
         } else {
            groups[g].memo_idx = (int)mi;
         }
      }
   }

   /* Two blocks of 8 lanes; consecutive 4 lanes are one 2x2 quad in
    * the interpreter's lane order (see the pix-coordinate permutation
    * in lp_lgpu_frag_func), matching gallivm's SoA packing. */
   for (unsigned block = 0; block < LP_LGPU_WARP_WIDTH / 8; block++) {
      for (unsigned g = 0; g < nr_groups; g++) {
         const uint32_t block_lanes =
            (groups[g].lanes >> (block * 8)) & 0xFF;
         if (!block_lanes)
            continue;
         const unsigned first =
            block * 8 + (unsigned)__builtin_ctz(block_lanes);
         /* The JIT sample functions use aligned AVX loads/stores
          * (vmovaps, align 32 in the IR) on these SoA buffers —
          * they must be 32-byte aligned or the call faults (#GP). */
         _Alignas(32) float coords[5][8];
         _Alignas(32) float lod[8];
         _Alignas(32) float min_lod[8];
         _Alignas(32) int32_t offsets[3][8];
         _Alignas(32) int32_t ms_index[8];
         _Alignas(32) float out[5][8];
         /* Replicate the first lane across the block (the
          * derivative/gather neighbours), computing each scalar
          * once (RFI cut: the replicated fill re-read the same
          * spr slots 8x per row). Participating lanes overwrite
          * their own column below. */
         for (unsigned c = 0; c < 5; c++) {
            const uint32_t bits = lp_lgpu_coord_row_bits(
               w, first, bank, c, groups[g].nspatial,
               groups[g].is_array, groups[g].layer_row,
               groups[g].shadow, groups[g].cmp_slot);
            for (unsigned i = 0; i < 8; i++)
               memcpy(&coords[c][i], &bits, 4);
         }
         {
            const float lod0 = groups[g].ms || !has_lod
               ? 0.0f
               : lp_lgpu_f32_from_bits(
                    lp_lgpu_spr_rd(w, first, bank, groups[g].lod_slot));
            const int32_t ms0 = groups[g].ms
               ? (int32_t)lp_lgpu_spr_rd(w, first, bank,
                                         groups[g].lod_slot)
               : 0;
            const float min_lod0 = has_minlod
               ? lp_lgpu_f32_from_bits(
                    lp_lgpu_spr_rd(w, first, bank,
                                   groups[g].minlod_slot))
               : 0.0f;
            int32_t off0[3];
            for (unsigned c = 0; c < 3; c++)
               off0[c] = (int32_t)lp_lgpu_spr_rd(
                  w, first, bank, groups[g].off_slot + c);
            for (unsigned i = 0; i < 8; i++) {
               lod[i] = lod0;
               ms_index[i] = ms0;
               min_lod[i] = min_lod0;
               for (unsigned c = 0; c < 3; c++)
                  offsets[c][i] = off0[c];
            }
         }
         for (unsigned i = 0; i < 8; i++) {
            if (!(block_lanes & (1u << i)))
               continue;
            const unsigned l = block * 8 + i;
            for (unsigned c = 0; c < 5; c++) {
               const uint32_t bits = lp_lgpu_coord_row_bits(
                  w, l, bank, c, groups[g].nspatial,
                  groups[g].is_array, groups[g].layer_row,
                  groups[g].shadow, groups[g].cmp_slot);
               memcpy(&coords[c][i], &bits, 4);
            }
            lod[i] = groups[g].ms || !has_lod
               ? 0.0f
               : lp_lgpu_f32_from_bits(
                    lp_lgpu_spr_rd(w, l, bank, groups[g].lod_slot));
            ms_index[i] = groups[g].ms
               ? (int32_t)lp_lgpu_spr_rd(w, l, bank, groups[g].lod_slot)
               : 0;
            min_lod[i] = has_minlod
               ? lp_lgpu_f32_from_bits(
                    lp_lgpu_spr_rd(w, l, bank, groups[g].minlod_slot))
               : 0.0f;
            for (unsigned c = 0; c < 3; c++)
               offsets[c][i] =
                  (int32_t)lp_lgpu_spr_rd(w, l, bank,
                                          groups[g].off_slot + c);
         }
         groups[g].fn(&groups[g].local_res, &coords[0][0], lod,
                      groups[g].use_offsets ? &offsets[0][0] : NULL,
                      groups[g].ms ? ms_index : NULL,
                      has_minlod ? min_lod : NULL, &out[0][0]);
         for (unsigned i = 0; i < 8; i++) {
            if (!(block_lanes & (1u << i)))
               continue;
            const unsigned l = block * 8 + i;
            if (is_lodq) {
               /* (clamped, computed) at x[rd]/x[rd+1].  A null
                * descriptor (zero levels, the null entry)
                * answers textureQueryLod with zero in both
                * components: the gallivm lod selector over the
                * entry's 1x1 zero-page dyn state computes a
                * nonzero lod from the coordinate derivatives
                * for 3D/cube targets, which is not the null
                * semantics.  Groups are per-entry, so the
                * check is exact per lane. */
               const struct lp_lgpu_img_desc *desc =
                  (const struct lp_lgpu_img_desc *)
                     (w->tex_img_table +
                      (size_t)groups[g].img_entry *
                         LGPU_IMG_DESC_SIZE);
               if (desc->levels == 0) {
                  w->x[l][op->rd] = 0;
                  w->x[l][op->rd + 1] = 0;
               } else {
                  w->x[l][op->rd] = lp_lgpu_bits_from_f32(out[0][i]);
                  w->x[l][op->rd + 1] =
                     lp_lgpu_bits_from_f32(out[1][i]);
               }
               continue;
            }
            for (unsigned c = 0; c < 4; c++) {
               float v = out[c][i];
               if (groups[g].sparse_storage) {
                  /* Sparse storage reads return zero for an
                   * unbound tile (the model's unbound
                   * semantics): the gathered residency code in
                   * row 4 decides, per lane. For the stex forms
                   * the code itself is written to slot 4 below,
                   * unchanged. */
                  int32_t resident;
                  memcpy(&resident, &out[4][i], 4);
                  if (!resident)
                     v = 0.0f;
               }
               lp_lgpu_spr_wr(w, l, dbank, c,
                              lp_lgpu_bits_from_f32(v));
            }
            if (sparse) {
               /* The residency code lands at destination slot
                * 4 (slot table section 5). Row 4 of the out
                * buffer holds the code as i32 bits, moved
                * unchanged. When the group's entry has no
                * residency bitmap the service function was
                * fetched without LP_SAMPLER_RESIDENCY and never
                * wrote row 4: the code is the resident
                * constant 1. */
               if (groups[g].fill_resident) {
                  lp_lgpu_spr_wr(w, l, dbank, 4, 1);
               } else {
                  lp_lgpu_spr_wr(w, l, dbank, 4,
                                 lp_lgpu_bits_from_f32(out[4][i]));
               }
            }
         }
      }
   }
   if (memo_ok) {
      for (unsigned g = 0; g < nr_groups; g++) {
         if (groups[g].memo_idx < 0 || !groups[g].lanes)
            continue;
         const unsigned first = __builtin_ctz(groups[g].lanes);
         const unsigned mi = (unsigned)groups[g].memo_idx;
         ctx->memo[mi].img_entry = groups[g].img_entry;
         ctx->memo[mi].samp_entry = groups[g].samp_entry;
         ctx->memo[mi].gkey = groups[g].gkey;
         ctx->memo[mi].f3aux = (uint32_t)f3 |
                               ((uint32_t)op->aux << 8) |
                               ((uint32_t)sparse << 16) |
                               ((uint32_t)is_fetch << 17);
         memcpy(ctx->memo[mi].slots, groups[g].memo_slots,
                sizeof(groups[g].memo_slots));
         for (unsigned c = 0; c < 5; c++)
            ctx->memo[mi].out[c] =
               lp_lgpu_spr_rd(w, first, dbank, c);
         ctx->memo[mi].valid = true;
      }
   }
   return true;
}

bool
lp_lgpu_tex_op(void *opaque, struct lp_lgpu_warp_state *w,
               const struct lp_lgpu_tex_op *op)
{
   /* Outstanding-operation bookkeeping (design section 1.4):
    * the destination bank is busy for the duration of the op --
    * a tex launch whose destination bank is busy waits at
    * launch, and the sync transfer form waits on the bank.
    * Execution here is synchronous (the op completes before the
    * callback returns), so the bit is always clear again at the
    * next instruction boundary; it exists so the state model is
    * the architectural one, and so a sync form's wait is the
    * "operation completed" outcome by construction. tex.store
    * names no destination and creates no outstanding state;
    * dquery touches no banks. */
   const bool has_dst =
      (op->group == LGPU_TEX_FUNCT5 &&
       op->funct3 != LGPU_TEX_F3_STORE) ||
      op->group == LGPU_STEX_FUNCT5 ||
      op->group == LGPU_IATOM_FUNCT5;
   if (has_dst)
      w->spr_busy |= 1u << op->dst_bank;
   const bool ok = lp_lgpu_tex_op_impl(opaque, w, op);
   if (has_dst)
      w->spr_busy &= ~(1u << op->dst_bank);
   return ok;
}

/* Resolve prog's tex slots against one launch's resources and
 * publish the resident tables into the param block. The bindless
 * descriptors ARE the state source: each slot names a descriptor
 * inside one of this launch's constant buffers (handle value =
 * constants[cbuf].u + offset, the same base
 * lp_llvm_buffer_base returns for the native
 * load_const_buf_base_addr_lvp). */
/* Register one image entry's texel backing in the launch's
 * region table and return its GPU address (the descriptor's
 * base_va). The extent covers the entry's own level: img_stride
 * per layer over the entry's depth, with row-granular and
 * minimal fallbacks for degenerate (single-texel) layouts whose
 * strides llvmpipe leaves at zero. Returns 0 on failure. */
static uint32_t
lp_lgpu_entry_base_va(struct lp_lgpu_launch_regions *lr,
                      const uint8_t *tex_base, uint32_t row_stride,
                      uint32_t img_stride, uint32_t height,
                      uint32_t depth, size_t extent_floor)
{
   size_t extent = (size_t)img_stride * (depth ? depth : 1);
   if (!extent)
      extent = (size_t)row_stride * (height ? height : 1);
   if (!extent)
      extent = 64;
   if (extent < extent_floor)
      extent = extent_floor;
   return lp_lgpu_launch_add(lr, tex_base, extent);
}

/* Shim-owned texture-functions records for framebuffer-output
 * entries (the load_output family, ruling A, 2026-12-17): an
 * output entry has no descriptor or matrix record; the table
 * builder fills one of these per fb-output slot with the variant
 * key's per-output format.  Only the state is populated, as for
 * the index form's records: the fetch service converts through
 * state.static_state.format and reads nothing else from the
 * record.  The records live in a thread-local pool, NOT in the
 * launch context: the context is a stack local in both shims and
 * a second by-value functions array in it (beside the index
 * form's) overflowed the CS launch thread's stack (rtquery's
 * AS-build kernels segfaulted after translation, 2026-12-17).
 * Publication and execution are synchronous on the launching
 * thread, so a per-thread pool is exact. */
static _Thread_local struct lp_texture_functions
   lp_lgpu_rt_entry_funcs[LP_LGPU_MAX_TEX_SLOTS];
/* Null-element entry (handle-chain admission, 2026-12-24): a
 * partially-bound descriptor array's unwritten elements carry a
 * NULL descriptor (descriptor_indexing writes only the prime
 * indices of its frame-sized arrays).  The run publishes a dummy
 * 1x1x1 zero entry for such an element instead of refusing the
 * launch: an access to it reads zero texels and a store lands in
 * the shared zero page -- the robustness null-descriptor
 * outcome, and the only defined one; a shader that accesses an
 * unwritten element without that feature is in UB either way.
 * The functions record is the slot's shim-owned idx record (a
 * dynamic descriptor slot is never an index slot), filled with
 * an RGBA32F state: zero bytes convert to zero in every format
 * the shader could name. */
static uint8_t lp_lgpu_null_texel_page[4096];

static bool
lp_lgpu_publish_null_img_entry(struct lp_lgpu_tex_ctx *ctx,
                               const struct lp_lgpu_tex_slot *slot,
                               unsigned s, uint8_t *img_table,
                               struct lp_lgpu_launch_regions *lr)
{
   if (ctx->nr_img_entries >= LP_LGPU_MAX_IMG_ENTRIES)
      return false;
   struct lp_texture_functions *funcs = &ctx->idx_entry_funcs[s];
   const uint8_t target = slot->shader_target
      ? slot->shader_target : (uint8_t)PIPE_TEXTURE_2D;
   memset(funcs, 0, sizeof(*funcs));
   funcs->state.static_state.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
   funcs->state.static_state.res_format =
      PIPE_FORMAT_R32G32B32A32_FLOAT;
   funcs->state.static_state.swizzle_r = PIPE_SWIZZLE_X;
   funcs->state.static_state.swizzle_g = PIPE_SWIZZLE_Y;
   funcs->state.static_state.swizzle_b = PIPE_SWIZZLE_Z;
   funcs->state.static_state.swizzle_a = PIPE_SWIZZLE_W;
   funcs->state.static_state.target = target;
   funcs->state.static_state.res_target = target;
   funcs->state.static_state.pot_width = 1;
   funcs->state.static_state.pot_height = 1;
   funcs->state.static_state.pot_depth = 1;
   funcs->state.static_state.level_zero_only = 1;
   const unsigned e = ctx->nr_img_entries;
   struct lp_lgpu_img_desc *d = (struct lp_lgpu_img_desc *)
      (img_table + e * LGPU_IMG_DESC_SIZE);
   d->base_va = lp_lgpu_entry_base_va(lr, lp_lgpu_null_texel_page,
                                      16, 16, 1, 1, 4096);
   if (!d->base_va)
      return false;
   d->row_stride = 16;
   d->img_stride = 16;
   /* Shader-visible dimensions are the null descriptor's: zero
    * size and zero levels (null_image_queries), and the zero
    * bounds make fetch/load read zero and stores drop.  The
    * fetch dyn state below stays 1x1 over the zero page for
    * the sample service. */
   d->width = 0;
   d->height = 0;
   d->depth = 0;
   d->format = lp_lgpu_desc_format(PIPE_FORMAT_R32G32B32A32_FLOAT);
   d->target = target;
   d->tiling = 0;
   d->levels = 0;
   ctx->img_entry_shader_target[e] = target;
   ctx->img_entry_funcs[e] = funcs;
   /* Null descriptor samples query is zero, like size/levels
    * (robustness2 textureSamples/imageSamples on a null MS
    * descriptor); the store/iatom/fetch bounds treat 0 as the
    * single-sample bound and the zero dims drop every access
    * anyway, so no access path changes. */
   ctx->img_entry_samples[e] = 0;
   ctx->img_entry_sample_stride[e] = 0;
   ctx->img_entry_is_fetch[e] = slot->is_subpass;
   struct lp_jit_texture *dyn = &ctx->img_entry_dyn[e];
   memset(dyn, 0, sizeof(*dyn));
   dyn->base = lp_lgpu_null_texel_page;
   dyn->width = 1;
   dyn->height = 1;
   dyn->depth = 1;
   dyn->row_stride[0] = 16;
   dyn->img_stride[0] = 16;
   dyn->first_level = 0;
   dyn->last_level = 0;
   ctx->nr_img_entries++;
   return true;
}


/* Descriptor kind validation (binding_model fallback family,
 * 2026-12-27): a descriptor-form image element may be
 * dereferenced only when its functions field is a registered
 * lp_texture_functions record (pointer membership, never a
 * dereference of the field itself) registered for the slot's
 * kind (sampled vs storage). This is what makes dual-noted
 * mutable descriptor-buffer bindings sound
 * (lvp_descriptor_set.c): an element currently holding another
 * kind, or buffer bytes where an image descriptor was expected
 * (whose functions field is no registered record), fails
 * validation and publishes the null entry instead of being
 * reinterpreted (wild deref of a garbage functions field, or a
 * storage descriptor's lp_jit_image fields read as sampled
 * addressing). A record carrying both flags is a texel-buffer
 * state registered both ways -- the descriptor form is
 * identical either way, so either publish is faithful -- while
 * image states differ between the forms (a storage state's
 * dynamic_state is zeroed where a sampled state's carries the
 * view geometry), so an image descriptor of the other kind
 * never validates. It also closes the same reinterpretation
 * for legacy mutable sets and heap runs, which previously
 * validated registry membership only (heap) or not at all
 * (noted sets). */
static bool
lp_lgpu_tex_desc_kind_ok(const void *functions, bool is_storage)
{
   if (!functions ||
       !lp_lgpu_texture_functions_known(functions))
      return false;
   const struct lp_texture_functions *funcs = functions;
   return is_storage ? funcs->storage : funcs->sampled;
}

bool
lp_lgpu_tex_build_tables(const struct lp_lgpu_program *prog,
                         const struct lp_jit_resources *res,
                         const struct lp_lgpu_index_units *index_units,
                         const struct lp_lgpu_fb_outputs *fb_outputs,
                         unsigned table_base_w, unsigned first_handle_w,
                         unsigned count_base_w, unsigned ext_handle_w,
                         unsigned ext_count_w,
                         uint32_t *params, struct lp_lgpu_tex_ctx *ctx,
                         uint8_t *img_table, uint8_t *samp_table,
                         struct lp_lgpu_launch_regions *lr)
{
   memset(img_table, 0,
          ctx->prev_img_table == img_table
             ? (size_t)ctx->prev_nr_img_entries * LGPU_IMG_DESC_SIZE
             : LP_LGPU_TEX_IMG_TABLE_BYTES);
   memset(samp_table, 0,
          ctx->prev_samp_table == samp_table
             ? (size_t)ctx->prev_nr_samp_entries * LGPU_SAMP_DESC_SIZE
             : LP_LGPU_TEX_SAMP_TABLE_BYTES);
   ctx->prev_img_table = img_table;
   ctx->prev_samp_table = samp_table;
   /* The ctx is thread-local reusable storage in the shims
    * (handle-chain admission: at 8192-entry capacity a fresh
    * calloc per launch/stamp dominates dispatch cost and a
    * missed free leaks megabytes per dispatch).  Reset the
    * entry counts and the per-entry fields publish sites do
    * not unconditionally write. */
   ctx->nr_img_entries = 0;
   ctx->nr_samp_entries = 0;
   memset(ctx->memo, 0, sizeof(ctx->memo));
   for (unsigned i = 0; i < LP_LGPU_TEX_FN_CACHE; i++) {
      if (ctx->fn_cache[i].valid) {
         lp_lgpu_tex_put_fn_ref(ctx->fn_cache[i].ref);
         ctx->fn_cache[i].valid = false;
         ctx->fn_cache[i].ref = NULL;
         ctx->fn_cache[i].fn = NULL;
      }
   }
   memset(ctx->img_entry_sparse_residency, 0,
          ctx->prev_nr_img_entries *
             sizeof(ctx->img_entry_sparse_residency[0]));
   memset(ctx->img_entry_sparse_3d, 0,
          ctx->prev_nr_img_entries *
             sizeof(ctx->img_entry_sparse_3d[0]));
   memset(ctx->img_entry_is_fetch, 0,
          ctx->prev_nr_img_entries *
             sizeof(ctx->img_entry_is_fetch[0]));
   /* Until this build succeeds, the recorded extent is the
    * capacity: a failed build may have written any prefix, and
    * the next build must zero all of it. */
   ctx->prev_nr_img_entries = LP_LGPU_MAX_IMG_ENTRIES;
   ctx->prev_nr_samp_entries = LP_LGPU_MAX_SAMP_ENTRIES;
   ctx->prog = prog;
   const uint32_t img_table_gpu =
      lp_lgpu_launch_add(lr, img_table, LP_LGPU_TEX_IMG_TABLE_BYTES);
   const uint32_t samp_table_gpu =
      lp_lgpu_launch_add(lr, samp_table, LP_LGPU_TEX_SAMP_TABLE_BYTES);
   if (!img_table_gpu || !samp_table_gpu)
      return false;
   const struct lp_sampler_matrix *samp_matrix = NULL;
   for (unsigned s = 0; s < prog->nr_tex_slots; s++) {
      const struct lp_lgpu_tex_slot *slot = &prog->tex_slots[s];
      /* Base/extended param words (L4): slots 0..31 keep the
       * base areas; extended slots publish past the previous
       * block end. */
      const unsigned hw = s < LGPU_PARAM_BASE_TEX_SLOTS
                             ? first_handle_w + s
                             : ext_handle_w +
                                  (s - LGPU_PARAM_BASE_TEX_SLOTS);
      const unsigned cw = s < LGPU_PARAM_BASE_TEX_SLOTS
                             ? count_base_w + s
                             : ext_count_w +
                                  (s - LGPU_PARAM_BASE_TEX_SLOTS);
      if (slot->is_fb_output) {
         /* Framebuffer-output slot (the load_output family,
          * ruling A, 2026-12-17): publish ONE fetch entry for the
          * named output from the launch's live tile state -- the
          * same entry form the subpass publication produces and
          * the same service (lp_lgpu_tex_fb_fetch) consumes; the
          * entries differ only in provenance.  The base the FS
          * shim hands over is the surface origin behind this
          * stamp's color pointer, which already selects the
          * launch's layer/view, so the entry describes exactly
          * that plane: img_stride 0 makes the service's layer
          * term vanish, and depth = view_index + 1 admits exactly
          * the launch's layer index (the service bounds the
          * fragment's layer by the entry's depth).  The entry is
          * rebuilt at every stamp launch, so the description is
          * the launch's own and the registered extent covers the
          * whole surface, sample planes included.  An output the
          * draw does not have -- past the launch's nr_cbufs, or
          * with no surface bound -- refuses publication, and the
          * launch falls back under the standing publish
          * discipline: a selector naming such an output never
          * reaches the service.  (A hand-forged selector at run
          * time still meets the service's established discipline:
          * an entry without the fetch flag faults the warp,
          * gates item 5.) */
         if (!fb_outputs) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: fb-output "
                               "slot without launch outputs\n", s);
            return false;
         }
         const unsigned rt = slot->fb_rt;
         if (rt >= fb_outputs->nr_cbufs ||
             !fb_outputs->rt[rt].base) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: output %u "
                               "not bound in this launch\n", s, rt);
            return false;
         }
         if (ctx->nr_img_entries >= LP_LGPU_MAX_IMG_ENTRIES) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: image entry "
                               "capacity (fb-output slot)\n", s);
            return false;
         }
         const struct lp_lgpu_fb_output *fo = &fb_outputs->rt[rt];
         struct lp_texture_functions *funcs = &lp_lgpu_rt_entry_funcs[s];
         memset(funcs, 0, sizeof(*funcs));
         funcs->state.static_state.format = fo->format;
         funcs->state.static_state.target = PIPE_TEXTURE_2D;
         const unsigned e = ctx->nr_img_entries;
         struct lp_lgpu_img_desc *d =
            (struct lp_lgpu_img_desc *)
               (img_table + e * LGPU_IMG_DESC_SIZE);
         const size_t plane = (size_t)fo->row_stride * fo->height;
         const size_t extent = fo->nr_samples > 1
            ? plane + (size_t)(fo->nr_samples - 1) * fo->sample_stride
            : plane;
         d->base_va = lp_lgpu_entry_base_va(lr, fo->base,
                                            fo->row_stride, 0,
                                            fo->height,
                                            fb_outputs->view_index + 1,
                                            extent);
         if (!d->base_va)
            return false;
         d->row_stride = fo->row_stride;
         d->img_stride = 0;
         d->width = fo->width ? fo->width : 1;
         d->height = fo->height ? fo->height : 1;
         d->depth = fb_outputs->view_index + 1;
         d->format = lp_lgpu_desc_format(fo->format);
         d->target = PIPE_TEXTURE_2D;
         d->tiling = 0;
         d->levels = 1;
         ctx->img_entry_shader_target[e] = PIPE_TEXTURE_2D;
         ctx->img_entry_funcs[e] = funcs;
         ctx->img_entry_samples[e] = fo->nr_samples ? fo->nr_samples : 1;
         ctx->img_entry_sample_stride[e] =
            fo->nr_samples > 1 ? fo->sample_stride : 0;
         ctx->img_entry_is_fetch[e] = true;
         ctx->nr_img_entries++;
         params[hw] =
            (uint32_t)e * LGPU_IMG_DESC_SIZE;
         continue;
      }
      if (slot->is_index) {
         /* Index-keyed slot (gates item 9, ruling A, 2026-12-16):
          * publish the launch's bound unit state -- the same
          * state the native JIT indexes for this program:
          * lp_jit_resources' unit arrays carry the dynamic
          * state, the variant key's per-unit static states
          * (index_units) the static state.  A unit outside the
          * key's counted views / samplers, or a texture unit
          * with no data bound, refuses publication (each shim's
          * standing publish discipline then applies); no
          * texture is invented.  (An internal program only ever references
          * units its draw binds -- the variant key is built
          * from that same draw state -- so refusal cannot fire
          * for a launch the key describes; it is the
          * conservative equivalent of the native behaviour for
          * an unbound unit, which the program never reads.) */
         if (!index_units || !index_units->states) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: index slot "
                               "without launch unit states\n", s);
            return false;
         }
         if (slot->is_image) {
            const unsigned unit = slot->tex_index;
            if (unit >= index_units->nr_views) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: tex slot %u: texture "
                                  "index %u >= key views %u\n",
                          s, unit, index_units->nr_views);
               return false;
            }
            const struct lp_jit_texture *jt = &res->textures[unit];
            const struct lp_static_texture_state *st =
               &index_units->states[unit].texture_state;
            const void *tex_base = jt->base;
            if (!tex_base) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: tex slot %u: no "
                                  "texture bound at index %u\n",
                          s, unit);
               return false;
            }
            /* The entry's functions record is shim-owned (an
             * index entry has no sampler-matrix record): fill
             * its state from the key's static state and the
             * launch's unit dynamic state, verbatim -- for a
             * bound unit lp_setup wrote res->textures[unit]
             * from the view at state time, residency pointer
             * included, so the copy is exactly the state the
             * native JIT samples through. */
            struct lp_texture_functions *funcs =
               &ctx->idx_entry_funcs[s];
            memset(funcs, 0, sizeof(*funcs));
            funcs->state.static_state = *st;
            funcs->state.dynamic_state = *jt;
            unsigned first = jt->first_level;
            unsigned last = jt->last_level;
            if (last >= PIPE_MAX_TEXTURE_LEVELS)
               last = PIPE_MAX_TEXTURE_LEVELS - 1;
            if (first > last)
               continue;
            const unsigned levels = last - first + 1;
            const enum pipe_texture_target target = st->target;
            const uint8_t entry_target = slot->shader_target
               ? slot->shader_target : (uint8_t)target;
            const unsigned img_entry_of = ctx->nr_img_entries;
            if (st->level_zero_only && jt->last_level >= 2) {
               /* MS texture: single level-0 entry, as the
                * descriptor branch publishes (nr_samples rides
                * last_level in the dynamic state). */
               if (ctx->nr_img_entries >= LP_LGPU_MAX_IMG_ENTRIES) {
                  if (lp_lgpu_debug_enabled())
                     fprintf(stderr, "lp_lgpu: tex slot %u: image entry capacity\n", s);
                  return false;
               }
               struct lp_lgpu_img_desc *d =
                  (struct lp_lgpu_img_desc *)
                     (img_table +
                      ctx->nr_img_entries * LGPU_IMG_DESC_SIZE);
               d->base_va = lp_lgpu_entry_base_va(
                  lr, (const uint8_t *)tex_base + jt->mip_offsets[0],
                  jt->row_stride[0], jt->img_stride[0],
                  jt->height, jt->depth,
                  (size_t)(jt->last_level - 1) *
                     jt->mip_offsets[LP_JIT_TEXTURE_SAMPLE_STRIDE]);
               if (!d->base_va)
                  return false;
               d->row_stride = jt->row_stride[0];
               d->img_stride = jt->img_stride[0];
               d->width = lp_lgpu_scale_view_dim(
                  st, jt->width ? jt->width : 1, false);
               d->height = lp_lgpu_scale_view_dim(
                  st, jt->height ? jt->height : 1, true);
               d->depth = jt->depth;
               d->format = lp_lgpu_desc_format(st->format);
               d->target = entry_target;
               d->tiling = 0;
               d->levels = 1;
               ctx->img_entry_shader_target[ctx->nr_img_entries] =
                  entry_target;
               ctx->img_entry_funcs[ctx->nr_img_entries] = funcs;
               ctx->img_entry_samples[ctx->nr_img_entries] =
                  (uint32_t)jt->last_level;
               ctx->img_entry_sample_stride[ctx->nr_img_entries] =
                  jt->mip_offsets[LP_JIT_TEXTURE_SAMPLE_STRIDE];
               ctx->img_entry_dyn[ctx->nr_img_entries] = *jt;
               ctx->nr_img_entries++;
            } else for (unsigned l = first; l <= last; l++) {
               if (ctx->nr_img_entries >= LP_LGPU_MAX_IMG_ENTRIES) {
                  if (lp_lgpu_debug_enabled())
                     fprintf(stderr, "lp_lgpu: tex slot %u: image entry capacity\n", s);
                  return false;
               }
               struct lp_lgpu_img_desc *d =
                  (struct lp_lgpu_img_desc *)
                     (img_table +
                      ctx->nr_img_entries * LGPU_IMG_DESC_SIZE);
               d->base_va = lp_lgpu_entry_base_va(
                  lr, (const uint8_t *)tex_base + jt->mip_offsets[l],
                  jt->row_stride[l], jt->img_stride[l],
                  jt->height >> l ? jt->height >> l : 1,
                  target == PIPE_TEXTURE_3D
                     ? (jt->depth >> l ? jt->depth >> l : 1)
                     : jt->depth, 0);
               if (!d->base_va)
                  return false;
               d->row_stride = jt->row_stride[l];
               d->img_stride = jt->img_stride[l];
               d->width = lp_lgpu_scale_view_dim(
                  st, jt->width >> l ? jt->width >> l : 1, false);
               d->height = lp_lgpu_scale_view_dim(
                  st, jt->height >> l ? jt->height >> l : 1, true);
               d->depth = target == PIPE_TEXTURE_3D
                             ? (jt->depth >> l ? jt->depth >> l : 1)
                             : jt->depth;
               d->format = lp_lgpu_desc_format(st->format);
               d->target = entry_target;
               d->tiling = 0;
               d->levels = (uint8_t)levels;
               ctx->img_entry_shader_target[ctx->nr_img_entries] =
                  entry_target;
               ctx->img_entry_funcs[ctx->nr_img_entries] = funcs;
               ctx->img_entry_samples[ctx->nr_img_entries] = 1;
               ctx->img_entry_sample_stride[ctx->nr_img_entries] =
                  0;
               ctx->img_entry_dyn[ctx->nr_img_entries] = *jt;
               ctx->nr_img_entries++;
            }
            params[hw] =
               (uint32_t)img_entry_of * LGPU_IMG_DESC_SIZE;
         } else {
            const unsigned unit = slot->samp_index;
            if (unit >= index_units->nr_samplers) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: tex slot %u: sampler "
                                  "index %u >= key samplers %u\n",
                          s, unit, index_units->nr_samplers);
               return false;
            }
            if (ctx->nr_samp_entries >= LP_LGPU_MAX_SAMP_ENTRIES) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: tex slot %u: sampler "
                                  "entry capacity (index slot)\n",
                          s);
               return false;
            }
            const struct lp_static_sampler_state *ss =
               &index_units->states[unit].sampler_state;
            const struct lp_jit_sampler *jit = &res->samplers[unit];
            const unsigned e = ctx->nr_samp_entries;
            struct lp_lgpu_samp_desc *sd =
               (struct lp_lgpu_samp_desc *)
                  (samp_table + e * LGPU_SAMP_DESC_SIZE);
            sd->wrap_s = (uint8_t)ss->wrap_s;
            sd->wrap_t = (uint8_t)ss->wrap_t;
            sd->wrap_r = (uint8_t)ss->wrap_r;
            sd->min_filter = (uint8_t)ss->min_img_filter;
            sd->mag_filter = (uint8_t)ss->mag_img_filter;
            sd->mip_filter = (uint8_t)ss->min_mip_filter;
            sd->compare_func =
               ss->compare_mode ? (uint8_t)(ss->compare_func + 1) : 0;
            sd->max_aniso = (uint8_t)ss->aniso;
            sd->lod_bias = jit->lod_bias;
            const float min_lod16 = jit->min_lod * 16.0f;
            const float max_lod16 = jit->max_lod * 16.0f;
            sd->min_lod_x16 = (uint8_t)(min_lod16 < 0 ? 0 :
                                        min_lod16 > 255 ? 255 :
                                        min_lod16);
            sd->max_lod_x16 = (uint8_t)(max_lod16 < 0 ? 0 :
                                        max_lod16 > 255 ? 255 :
                                        max_lod16);
            sd->border_color_idx = 0;
            ctx->samp_entry_static[e] = *ss;
            ctx->samp_entry_jit[e] = *jit;
            ctx->nr_samp_entries++;
            params[hw] =
               (uint32_t)e * LGPU_SAMP_DESC_SIZE;
         }
         continue;
      }
      const uint8_t *cbuf_base =
         (const uint8_t *)(uintptr_t)res->constants[slot->cbuf_idx].u;
      /* Dynamic-slot count resolution (handle-chain admission,
       * 2026-12-24): a slot whose count the shader did not declare
       * (dyn_count == 0) resolves exactly against the bound set's
       * noted binding extent -- offset, stride and kind must all
       * match, so a mutable element whose effective type switched
       * away, a planar binding, a descriptor-buffer heap base
       * (no noted set), or a kind confusion refuses publication
       * here, before any descriptor byte is dereferenced.  A
       * declared count keeps publishing as before, bounded by
       * the extent when one is noted.  The resolved count rides
       * the slot's param count word for the translator's guard,
       * and capacity refuses here rather than mid-run. */
      uint32_t dyn_resolved = slot->dyn_count;
      /* Bias entries reserved before a dynamic run whose chain
       * constant sits before the binding (see
       * lp_lgpu_desc_extent_for): the guard bound dyn_resolved
       * counts them, dyn_publish is the element count actually
       * published from the binding start. */
      uint32_t dyn_bias = 0;
      /* Valid-position map for the dynamic run (see
       * lp_lgpu_desc_extent_for): gap positions publish the
       * null entry.  Thread-local; the builder is not reentrant
       * per thread.  All-ones when no extent was consulted
       * (declared count, no noted set: the pre-existing form). */
      static __thread uint8_t dyn_valid[32768];
      memset(dyn_valid, 1, sizeof(dyn_valid));
      /* Descriptor-heap dynamic run (descriptor_heap admission):
       * an un-noted heap constant buffer (CB1 resource, CB2
       * sampler, CB3 embedded) with no noted binding extent
       * resolves its count from the bound heap extent
       * (constants[cbuf].num_elements * 4, the true
       * heapRange.size), because a heap index is bounded by
       * heap capacity, not by the shader's declared array
       * size.  A noted descriptor set at a heap CB never takes
       * this path: its extent resolves or refuses exactly as
       * before.  Publishing the run interprets every stride
       * position as a descriptor of the slot's kind, so each
       * image position's functions field is validated by
       * registry membership (lp_lgpu_texture_functions_known)
       * before any dereference and a mixed-kind or gap
       * position publishes the null entry; sampler positions
       * whose sampler_index names no matrix entry likewise
       * publish the default entry.  The run is trimmed to the
       * last plausible descriptor position (at least the
       * declared count when the heap holds it), so a large
       * heap with descriptors at its start does not publish
       * thousands of null entries per launch or FS stamp; an
       * index past the trimmed run faults on the guard
       * instead of reading a null descriptor, the named bound
       * of the trim. */
      bool heap_run = false;
      if (slot->is_dynamic) {
         uint32_t extent_count = 0;
         const bool found = cbuf_base &&
            lp_lgpu_desc_extent_for(cbuf_base, slot->offset,
                                    slot->dyn_stride, slot->is_image,
                                    slot->is_storage, slot->dyn_wide,
                                    &extent_count,
                                    &dyn_bias, dyn_valid,
                                    sizeof(dyn_valid));
         heap_run = !found && cbuf_base &&
                    slot->cbuf_idx >= 1 && slot->cbuf_idx <= 3 &&
                    !lp_lgpu_desc_set_noted(cbuf_base);
         if (heap_run) {
            const size_t heap_bytes =
               (size_t)res->constants[slot->cbuf_idx].num_elements * 4;
            const uint32_t desc_size = slot->is_image ? 64 : 32;
            if ((int32_t)slot->offset < 0 ||
                slot->offset > heap_bytes ||
                heap_bytes - slot->offset < desc_size ||
                !slot->dyn_stride) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: tex slot %u: heap "
                                  "dynamic offset %u stride %u "
                                  "outside heap extent %zu\n",
                          s, slot->offset, slot->dyn_stride,
                          heap_bytes);
               return false;
            }
            const uint32_t full =
               (uint32_t)((heap_bytes - slot->offset - desc_size) /
                          slot->dyn_stride) + 1;
            uint32_t last = full;
            while (last > 0) {
               const uint8_t *rec = cbuf_base + slot->offset +
                  (size_t)(last - 1) * slot->dyn_stride;
               bool plausible;
               if (slot->is_image) {
                  const struct lp_image_descriptor *d =
                     (const struct lp_image_descriptor *)rec;
                  plausible = lp_lgpu_tex_desc_kind_ok(
                     d->functions, slot->is_storage);
               } else {
                  uint64_t q[4];
                  memcpy(q, rec, sizeof(q));
                  plausible = q[0] || q[1] || q[2] || q[3];
               }
               if (plausible)
                  break;
               last--;
            }
            dyn_resolved = last ? last : 1;
            if (slot->dyn_count > dyn_resolved)
               dyn_resolved = slot->dyn_count < full
                                 ? slot->dyn_count : full;
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: heap "
                               "dynamic cbuf %u offset %u stride "
                               "%u heap %zu full %u resolved %u "
                               "declared %u\n",
                       s, slot->cbuf_idx, slot->offset,
                       slot->dyn_stride, heap_bytes, full,
                       dyn_resolved, slot->dyn_count);
         } else if (!slot->dyn_count && !found) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: no noted "
                               "binding extent for dynamic slot "
                               "(offset %u stride %u)\n",
                       s, slot->offset, slot->dyn_stride);
            return false;
         }
         if (found && extent_count < slot->dyn_count) {
            /* Declared count past the noted extent (L5): the
             * chain constant can sit inside the binding (an
             * index shift), so declared size + shift exceeds
             * the binding while every executed access lands
             * inside it (mutable single_and_array: array[7] at
             * element 1, declared 7, guard 6).  Publish the
             * declared run with null entries past the extent:
             * descriptor bytes are dereferenced only at
             * valid-map positions, which stay inside the
             * same-kind runs, so this cannot reinterpret
             * another kind's bytes; an access past the extent
             * reads the null descriptor. */
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: declared "
                               "dynamic count %u exceeds noted "
                               "extent %u, null tail\n",
                       s, slot->dyn_count, extent_count);
            if (slot->dyn_count > sizeof(dyn_valid))
               return false;
            memset(dyn_valid + extent_count, 0,
                   slot->dyn_count - extent_count);
         }
         if (!slot->dyn_count && !heap_run)
            dyn_resolved = extent_count;
         if (dyn_bias >= dyn_resolved) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: dynamic "
                               "bias %u >= count %u\n",
                       s, dyn_bias, dyn_resolved);
            return false;
         }
         if (slot->is_image &&
             dyn_resolved >
                LP_LGPU_MAX_IMG_ENTRIES - ctx->nr_img_entries) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: image entry "
                               "capacity (dynamic run of %u)\n",
                       s, dyn_resolved);
            return false;
         }
         if (!slot->is_image &&
             dyn_resolved >
                LP_LGPU_MAX_SAMP_ENTRIES - ctx->nr_samp_entries) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: sampler entry "
                               "capacity (dynamic run of %u)\n",
                       s, dyn_resolved);
            return false;
         }
         params[cw] = dyn_resolved;
         if (dyn_bias && lp_lgpu_debug_enabled())
            fprintf(stderr, "lp_lgpu: tex slot %u: dynamic bias "
                            "%u of %u (bias positions publish "
                            "null)\n", s, dyn_bias, dyn_resolved);
      }
      if (slot->is_image) {
         if (!cbuf_base) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: NULL "
                               "constants[%u] base\n",
                       s, slot->cbuf_idx);
            return false;
         }
         const struct lp_image_descriptor *desc =
            (const struct lp_image_descriptor *)
               (cbuf_base + (int32_t)slot->offset +
                (slot->is_dynamic
                    ? (int64_t)dyn_bias * slot->dyn_stride : 0));
         /* Null static slot (descriptor_heap admission, fix E):
          * a static image/storage slot whose descriptor carries
          * no functions record -- or, at an un-noted heap CB, a
          * functions field that is not a registered record --
          * publishes the null entry the dynamic runs already
          * use for unwritten elements, instead of refusing the
          * launch. */
         if (!slot->is_dynamic &&
             !lp_lgpu_tex_desc_kind_ok(desc->functions,
                                       slot->is_storage)) {
            /* Seed the sampler matrix from any registered
             * record, even a kind-mismatched one: the matrix is
             * the device's, and a following sampler slot must
             * not refuse for want of it. */
            if (!samp_matrix && desc->functions &&
                lp_lgpu_texture_functions_known(desc->functions)) {
               const struct lp_texture_functions *mf =
                  (const struct lp_texture_functions *)
                     desc->functions;
               if (mf->matrix)
                  samp_matrix =
                     (const struct lp_sampler_matrix *)mf->matrix;
            }
            const unsigned e = ctx->nr_img_entries;
            if (!lp_lgpu_publish_null_img_entry(ctx, slot, s,
                                                img_table, lr))
               return false;
            params[hw] =
               (uint32_t)e * LGPU_IMG_DESC_SIZE;
            continue;
         }
         /* A dynamic run validates each element in its loop
          * (unwritten elements publish the null entry); element
          * 0 here only seeds the sampler matrix when written.
          * A heap run's element 0 may be a gap or another
          * kind's bytes, so its functions field seeds the
          * matrix only when the registry knows it; otherwise
          * the first known position in the run seeds it. */
         const struct lp_texture_functions *funcs =
            (const struct lp_texture_functions *)desc->functions;
         const bool funcs_known = funcs &&
            lp_lgpu_texture_functions_known(desc->functions);
         if (!samp_matrix && funcs_known && funcs->matrix)
            samp_matrix = (const struct lp_sampler_matrix *)
               funcs->matrix;
         if (heap_run && !samp_matrix) {
            for (unsigned j = 0; j < dyn_resolved; j++) {
               const struct lp_image_descriptor *ed =
                  (const struct lp_image_descriptor *)
                     (cbuf_base + slot->offset +
                      (size_t)j * slot->dyn_stride);
               if (lp_lgpu_texture_functions_known(ed->functions)) {
                  const struct lp_texture_functions *ef =
                     (const struct lp_texture_functions *)
                        ed->functions;
                  if (ef->matrix)
                     samp_matrix =
                        (const struct lp_sampler_matrix *)ef->matrix;
                  break;
               }
            }
         }
         const struct lp_static_texture_state *st =
            funcs_known ? &funcs->state.static_state : NULL;
         if (slot->is_storage) {
            /* Dynamic storage slot (handle-chain admission,
             * 2026-12-24): publish the run's entries
             * consecutively, one single-level entry per element
             * through the same body a static storage slot uses;
             * the param word carries the run's first entry and
             * the count word the resolved count.  A static slot
             * is the count-1 case. */
            const unsigned run_first = ctx->nr_img_entries;
            const uint32_t storage_count =
               slot->is_dynamic ? dyn_resolved : 1;
            /* Bias positions publish the null entry like gap
             * positions (L5 poison hole): reserving them by count
             * bump alone left the table bytes zero but the
             * thread-local ctx per-entry fields (funcs/dyn/
             * samples/target) stale from a previous launch on
             * this thread, so a lane indexing a bias position
             * sampled through freed state. */
            for (unsigned j = 0; j < storage_count; j++) {
            if (slot->is_dynamic &&
                (j < dyn_bias || !dyn_valid[j])) {
               if (!lp_lgpu_publish_null_img_entry(
                      ctx, slot, s, img_table, lr))
                  return false;
               continue;
            }
            const struct lp_image_descriptor *desc =
               (const struct lp_image_descriptor *)
                  (cbuf_base + (int32_t)slot->offset +
                   (int64_t)j * slot->dyn_stride);
            if (!lp_lgpu_tex_desc_kind_ok(desc->functions,
                                          true)) {
               if (!lp_lgpu_publish_null_img_entry(
                      ctx, slot, s, img_table, lr))
                  return false;
               continue;
            }
            const struct lp_texture_functions *funcs =
               (const struct lp_texture_functions *)desc->functions;
            if (!samp_matrix && funcs->matrix)
               samp_matrix = (const struct lp_sampler_matrix *)
                  funcs->matrix;
            const struct lp_static_texture_state *st =
               &funcs->state.static_state;
            /* Storage-image slot: llvmpipe_create_image_handle
             * leaves dynamic_state zeroed — a storage descriptor
             * carries its addressing in its own lp_jit_image (the
             * view's single level, base already adjusted for the
             * level and first layer by lp_jit_image_from_pipe).
             * Publish one entry, and synthesize the fetch dyn
             * state as a single-level texture over the same base
             * so tex.load rides the fetch path unchanged. */
            const struct lp_jit_image *ji = &desc->image;
            const bool sparse = ji->residency != NULL;
            /* Sparse multisample storage images publish like
             * sparse single-sample ones (fallback-311 misc,
             * 2026-12-27: the multisampled_image_sparse_binding
             * population, 22 cases, reached this refusal). The
             * synthesized fetch state below carries both
             * encodings at once -- nr_samples in last_level and
             * the sample stride in mip_offsets[SAMPLE_STRIDE]
             * for the MS fetch, residency in the stride-array
             * union slot and the view offset in mip_offsets[0]
             * for the tiled fetch -- and gallivm composes them
             * (tiled offset + sample * sample_stride, residency
             * gathered over the sum), mirroring the native
             * layout and the sampled sparse-MS publication in
             * the texture branch. The manual store/iatom/load64
             * paths add the same sample-plane term in
             * lp_lgpu_sparse_texel. */
            if (!ji->base) {
               /* Null storage descriptor (fix E): publish the
                * null entry, static and dynamic alike. */
               if (!lp_lgpu_publish_null_img_entry(
                      ctx, slot, s, img_table, lr))
                  return false;
               continue;
            }
            /* Sparse storage (gates item 3, ruled 2026-12-14):
             * llvmpipe lays a sparse resource out tile-major
             * behind a residency bitmap (lp_texture.c); neither
             * fits the 32-byte descriptor, so the tile geometry
             * and the residency carriage ride the side
             * publication beside img_entry_samples[] -- the
             * geometry computed here, the ctx arrays filled
             * below. The descriptor itself publishes exactly
             * as for a dense entry (img_stride is the level's
             * per-layer tile space); the region extent floor
             * covers the view's whole tile space, the range
             * the tile addressing can reach. */
            uint32_t sparse_tile[3] = { 1, 1, 1 };
            bool sparse_3d = false;
            size_t sparse_floor = 0;
            if (sparse) {
               const struct util_format_description *fdesc =
                  util_format_description(st->format);
               /* Mirror the native dimensions switch
                * (lp_texture.c) exactly: 2 only for
                * 2D/CUBE/RECT/2D_ARRAY, 3 for 3D, else 1.
                * The previous 1D-exclusion form put
                * PIPE_BUFFER (storage texel buffers) in the
                * 2D arm, publishing a {128,64,1} tile for a
                * 1D {8192,1,1} layout -- wrong offsets and an
                * out-of-bounds residency bitmap read
                * (diverged-79 sparse r64ui pair). */
               unsigned res_dims = 1;
               switch (st->res_target) {
               case PIPE_TEXTURE_2D:
               case PIPE_TEXTURE_CUBE:
               case PIPE_TEXTURE_RECT:
               case PIPE_TEXTURE_2D_ARRAY:
                  res_dims = 2;
                  break;
               case PIPE_TEXTURE_3D:
                  res_dims = 3;
                  sparse_3d = true;
                  break;
               default:
                  break;
               }
               const unsigned samples =
                  ji->num_samples > 1 ? ji->num_samples : 1;
               sparse_tile[0] =
                  util_format_get_tilesize(st->format, res_dims,
                                           samples, 0) *
                  fdesc->block.width;
               sparse_tile[1] =
                  util_format_get_tilesize(st->format, res_dims,
                                           samples, 1) *
                  fdesc->block.height;
               sparse_tile[2] =
                  util_format_get_tilesize(st->format, res_dims,
                                           samples, 2) *
                  fdesc->block.depth;
               const uint32_t ntx =
                  DIV_ROUND_UP(ji->width, sparse_tile[0]);
               const uint32_t nty =
                  DIV_ROUND_UP(ji->height ? ji->height : 1,
                               sparse_tile[1]);
               const uint32_t ntz =
                  DIV_ROUND_UP(ji->depth ? ji->depth : 1,
                               sparse_tile[2]);
               sparse_floor = (size_t)ntx * nty * 65536 *
                  (sparse_3d ? ntz
                             : (ji->depth ? ji->depth : 1));
               /* The region extent must also cover the sample
                * planes past the first: each plane repeats the
                * tile space at ji->sample_stride. */
               if (samples > 1)
                  sparse_floor += (size_t)(samples - 1) *
                                  ji->sample_stride;
            }
            if (ctx->nr_img_entries >= LP_LGPU_MAX_IMG_ENTRIES) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: tex slot %u: image entry capacity\n", s);
               return false;
            }
            struct lp_lgpu_img_desc *d = (struct lp_lgpu_img_desc *)
               (img_table + ctx->nr_img_entries * LGPU_IMG_DESC_SIZE);
            d->base_va = lp_lgpu_entry_base_va(
               lr, (const uint8_t *)(uintptr_t)ji->base,
               ji->row_stride, ji->img_stride, ji->height, ji->depth,
               sparse ? sparse_floor
                      : ji->num_samples > 1
                           ? (size_t)(ji->num_samples - 1) *
                                ji->sample_stride
                           : 0);
            if (!d->base_va)
               return false;
            d->row_stride = ji->row_stride;
            d->img_stride = ji->img_stride;
            d->width = lp_lgpu_scale_view_dim(st, ji->width, false);
            d->height = lp_lgpu_scale_view_dim(
               st, ji->height ? ji->height : 1, true);
            d->depth = ji->depth ? ji->depth : 1;
            d->format = lp_lgpu_desc_format(st->format);
            d->target = slot->shader_target
               ? slot->shader_target : (uint8_t)st->target;
            d->tiling = 0;
            d->levels = 1;
            ctx->img_entry_shader_target[ctx->nr_img_entries] =
               d->target;
            ctx->img_entry_funcs[ctx->nr_img_entries] = funcs;
            ctx->img_entry_is_fetch[ctx->nr_img_entries] =
               slot->is_subpass;
            ctx->img_entry_samples[ctx->nr_img_entries] =
               ji->num_samples;
            ctx->img_entry_sample_stride[ctx->nr_img_entries] =
               ji->num_samples > 1 ? ji->sample_stride : 0;
            if (sparse) {
               uint64_t page_size = 0;
               os_get_page_size(&page_size);
               ctx->img_entry_sparse_residency[ctx->nr_img_entries] =
                  (const uint32_t *)(uintptr_t)ji->residency;
               ctx->img_entry_sparse_base_page[ctx->nr_img_entries] =
                  (uint32_t)(ji->base_offset / page_size);
               ctx->img_entry_sparse_tile[ctx->nr_img_entries][0] =
                  sparse_tile[0];
               ctx->img_entry_sparse_tile[ctx->nr_img_entries][1] =
                  sparse_tile[1];
               ctx->img_entry_sparse_tile[ctx->nr_img_entries][2] =
                  sparse_tile[2];
               ctx->img_entry_sparse_3d[ctx->nr_img_entries] =
                  sparse_3d;
            }
            struct lp_jit_texture *dyn =
               &ctx->img_entry_dyn[ctx->nr_img_entries];
            memset(dyn, 0, sizeof(*dyn));
            dyn->base = ji->base;
            dyn->width = ji->width;
            dyn->height = ji->height;
            dyn->depth = ji->depth;
            dyn->row_stride[0] = ji->row_stride;
            dyn->img_stride[0] = ji->img_stride;
            dyn->first_level = 0;
            dyn->last_level = 0;
            if (ji->num_samples > 1) {
               /* MS storage image: give the synthesized fetch
                * state the encoding lp_jit_texture_from_pipe gives
                * a sampled MS texture -- nr_samples in last_level
                * and the per-sample byte stride in the
                * SAMPLE_STRIDE mip slot -- so the fetch path's MS
                * detection fires for tex.load and gallivm
                * addresses per-sample, exactly as for txf_ms. */
               dyn->last_level = ji->num_samples;
               dyn->mip_offsets[LP_JIT_TEXTURE_SAMPLE_STRIDE] =
                  ji->sample_stride;
            }
            if (sparse) {
               /* Tiled fetch state, in the convention the
                * texture branch below uses for sparse textures:
                * the base is the RESOURCE base, the view's
                * level/layer offset rides mip_offsets[0], and
                * the residency pointer occupies the union slot
                * over the stride arrays (the tiled addressing
                * gallivm emits for this entry never reads
                * row_stride). img_stride[0] keeps the tile
                * layer stride the tiled offset math adds per
                * layer. */
               dyn->base = (const uint8_t *)(uintptr_t)ji->base -
                  ji->base_offset;
               dyn->mip_offsets[0] = ji->base_offset;
               dyn->residency = ji->residency;
            }
            ctx->nr_img_entries++;
            }
            params[hw] =
               (uint32_t)run_first * LGPU_IMG_DESC_SIZE;
            continue;
         }
         if (slot->is_dynamic) {
            /* Dynamic slot (gates item 4): publish the declared
             * array's entries consecutively, ONE entry per
             * element -- the element's level-0 entry form, whose
             * dyn state carries the element's full level
             * addressing for the sample/fetch service, as the MS
             * and storage single-entry publications already rely
             * on.  The param word carries the run's first entry.
             * Element descriptors sit at slot->offset +
             * j*slot->dyn_stride in the slot's constant buffer and
             * each is validated exactly as a static slot's
             * descriptor is; any failure refuses the launch. */
            const unsigned run_first = ctx->nr_img_entries;
            for (unsigned j = 0; j < dyn_resolved; j++) {
               if (j < dyn_bias || !dyn_valid[j]) {
                  if (!lp_lgpu_publish_null_img_entry(
                         ctx, slot, s, img_table, lr))
                     return false;
                  continue;
               }
               const struct lp_image_descriptor *edesc =
                  (const struct lp_image_descriptor *)
                     (cbuf_base + (int32_t)slot->offset +
                      (int64_t)j * slot->dyn_stride);
               if (!lp_lgpu_tex_desc_kind_ok(edesc->functions,
                                             false)) {
                  if (!lp_lgpu_publish_null_img_entry(
                         ctx, slot, s, img_table, lr))
                     return false;
                  continue;
               }
               const struct lp_texture_functions *efuncs =
                  (const struct lp_texture_functions *)
                     edesc->functions;
               if (!samp_matrix && efuncs->matrix)
                  samp_matrix = (const struct lp_sampler_matrix *)
                     efuncs->matrix;
               const struct lp_static_texture_state *est =
                  &efuncs->state.static_state;
               const struct lp_jit_texture *ejt =
                  &efuncs->state.dynamic_state;
               const void *etex_base = edesc->texture.base;
               if (!etex_base) {
                  if (!lp_lgpu_publish_null_img_entry(
                         ctx, slot, s, img_table, lr))
                     return false;
                  continue;
               }
               unsigned efirst = ejt->first_level;
               unsigned elast = ejt->last_level;
               if (elast >= PIPE_MAX_TEXTURE_LEVELS)
                  elast = PIPE_MAX_TEXTURE_LEVELS - 1;
               if (efirst > elast) {
                  if (lp_lgpu_debug_enabled())
                     fprintf(stderr, "lp_lgpu: tex slot %u: empty "
                                     "level range (dynamic element "
                                     "%u)\n", s, j);
                  return false;
               }
               const unsigned elevels = elast - efirst + 1;
               const uint8_t eentry_target = slot->shader_target
                  ? slot->shader_target : (uint8_t)est->target;
               if (ctx->nr_img_entries >= LP_LGPU_MAX_IMG_ENTRIES) {
                  if (lp_lgpu_debug_enabled())
                     fprintf(stderr, "lp_lgpu: tex slot %u: image "
                                     "entry capacity (dynamic "
                                     "element %u)\n", s, j);
                  return false;
               }
               struct lp_lgpu_img_desc *d =
                  (struct lp_lgpu_img_desc *)
                     (img_table +
                      ctx->nr_img_entries * LGPU_IMG_DESC_SIZE);
               if (est->level_zero_only && ejt->last_level >= 2) {
                  /* MS element: the static MS single-entry body. */
                  d->base_va = lp_lgpu_entry_base_va(
                     lr, (const uint8_t *)etex_base +
                            ejt->mip_offsets[0],
                     ejt->row_stride[0], ejt->img_stride[0],
                     ejt->height, ejt->depth,
                     (size_t)(ejt->last_level - 1) *
                        ejt->mip_offsets[
                           LP_JIT_TEXTURE_SAMPLE_STRIDE]);
                  if (!d->base_va)
                     return false;
                  d->row_stride = ejt->row_stride[0];
                  d->img_stride = ejt->img_stride[0];
                  d->width = lp_lgpu_scale_view_dim(
                     est, ejt->width ? ejt->width : 1, false);
                  d->height = lp_lgpu_scale_view_dim(
                     est, ejt->height ? ejt->height : 1, true);
                  d->depth = ejt->depth;
                  d->format = lp_lgpu_desc_format(est->format);
                  d->target = eentry_target;
                  d->tiling = 0;
                  d->levels = 1;
                  ctx->img_entry_samples[ctx->nr_img_entries] =
                     (uint32_t)ejt->last_level;
                  ctx->img_entry_sample_stride[ctx->nr_img_entries] =
                     ejt->mip_offsets[LP_JIT_TEXTURE_SAMPLE_STRIDE];
               } else {
                  const unsigned l = efirst;
                  d->base_va = lp_lgpu_entry_base_va(
                     lr, (const uint8_t *)etex_base +
                            ejt->mip_offsets[l],
                     ejt->row_stride[l], ejt->img_stride[l],
                     ejt->height >> l ? ejt->height >> l : 1,
                     est->target == PIPE_TEXTURE_3D
                        ? (ejt->depth >> l ? ejt->depth >> l : 1)
                        : ejt->depth, 0);
                  if (!d->base_va)
                     return false;
                  d->row_stride = ejt->row_stride[l];
                  d->img_stride = ejt->img_stride[l];
                  d->width = lp_lgpu_scale_view_dim(
                     est, ejt->width >> l ? ejt->width >> l : 1,
                     false);
                  d->height = lp_lgpu_scale_view_dim(
                     est, ejt->height >> l ? ejt->height >> l : 1,
                     true);
                  d->depth = est->target == PIPE_TEXTURE_3D
                                ? (ejt->depth >> l
                                      ? ejt->depth >> l : 1)
                                : ejt->depth;
                  d->format = lp_lgpu_desc_format(est->format);
                  d->target = eentry_target;
                  d->tiling = 0;
                  d->levels = (uint8_t)elevels;
                  ctx->img_entry_samples[ctx->nr_img_entries] = 1;
                  ctx->img_entry_sample_stride[ctx->nr_img_entries] =
                     0;
               }
               ctx->img_entry_shader_target[ctx->nr_img_entries] =
                  eentry_target;
               ctx->img_entry_funcs[ctx->nr_img_entries] = efuncs;
               ctx->img_entry_dyn[ctx->nr_img_entries] = *ejt;
               ctx->img_entry_dyn[ctx->nr_img_entries].base =
                  etex_base;
               if (edesc->texture.residency)
                  ctx->img_entry_dyn[ctx->nr_img_entries].residency =
                     edesc->texture.residency;
               ctx->nr_img_entries++;
            }
            params[hw] =
               (uint32_t)run_first * LGPU_IMG_DESC_SIZE;
            continue;
         }
         const struct lp_jit_texture *jt =
            &funcs->state.dynamic_state;
         /* dynamic_state.base is NULL by construction for
          * bindless handles; the texel base is the descriptor's
          * own bindless base (see img_entry_dyn). */
         const void *tex_base = desc->texture.base;
         if (!tex_base) {
            /* Null sampled descriptor (fix E): publish the
             * null entry instead of refusing the launch.  The
             * functions record above already seeded the sampler
             * matrix for a following sampler slot. */
            const unsigned e = ctx->nr_img_entries;
            if (!lp_lgpu_publish_null_img_entry(ctx, slot, s,
                                                img_table, lr))
               return false;
            params[hw] =
               (uint32_t)e * LGPU_IMG_DESC_SIZE;
            continue;
         }
         unsigned first = jt->first_level;
         unsigned last = jt->last_level;
         if (last >= PIPE_MAX_TEXTURE_LEVELS)
            last = PIPE_MAX_TEXTURE_LEVELS - 1;
         if (first > last)
            continue;
         const unsigned levels = last - first + 1;
         const enum pipe_texture_target target = st->target;
         /* The published target is the shader-visible one when
          * the program recorded it (see lp_lgpu_tex_slot):
          * the (form, descriptor) slot layout follows the
          * dimensionality the shader addresses. */
         const uint8_t entry_target = slot->shader_target
            ? slot->shader_target : (uint8_t)target;
         const unsigned img_entry_of = ctx->nr_img_entries;
         if (st->level_zero_only && jt->last_level >= 2) {
            /* MS texture: llvmpipe encodes nr_samples in the dynamic
             * state's last_level (lp_jit_texture_from_pipe); the
             * resource has exactly one level. Publish a single
             * level-0 entry (levels = 1); the dyn-state copy keeps
             * the MS encoding the fetch service reads. */
            if (ctx->nr_img_entries >= LP_LGPU_MAX_IMG_ENTRIES) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: tex slot %u: image entry capacity\n", s);
               return false;
            }
            struct lp_lgpu_img_desc *d = (struct lp_lgpu_img_desc *)
               (img_table + ctx->nr_img_entries * LGPU_IMG_DESC_SIZE);
            d->base_va = lp_lgpu_entry_base_va(
               lr, (const uint8_t *)tex_base + jt->mip_offsets[0],
               jt->row_stride[0], jt->img_stride[0],
               jt->height, jt->depth,
               (size_t)(jt->last_level - 1) *
                  jt->mip_offsets[LP_JIT_TEXTURE_SAMPLE_STRIDE]);
            if (!d->base_va)
               return false;
            d->row_stride = jt->row_stride[0];
            d->img_stride = jt->img_stride[0];
            d->width = lp_lgpu_scale_view_dim(
               st, jt->width ? jt->width : 1, false);
            d->height = lp_lgpu_scale_view_dim(
               st, jt->height ? jt->height : 1, true);
            d->depth = jt->depth;
            d->format = lp_lgpu_desc_format(st->format);
            d->target = entry_target;
            d->tiling = 0;
            d->levels = 1;
            ctx->img_entry_shader_target[ctx->nr_img_entries] =
               entry_target;
            ctx->img_entry_funcs[ctx->nr_img_entries] = funcs;
            ctx->img_entry_samples[ctx->nr_img_entries] =
               (uint32_t)jt->last_level;
            ctx->img_entry_sample_stride[ctx->nr_img_entries] =
               jt->mip_offsets[LP_JIT_TEXTURE_SAMPLE_STRIDE];
            ctx->img_entry_dyn[ctx->nr_img_entries] = *jt;
            ctx->img_entry_dyn[ctx->nr_img_entries].base = tex_base;
            if (desc->texture.residency)
               /* Sparse texture: the descriptor carries the
                * residency bitmap pointer (the dynamic state's
                * copy is NULLed for tiled textures); the dyn
                * state's residency field is the union slot over
                * the strides, unused for tiled addressing. */
               ctx->img_entry_dyn[ctx->nr_img_entries].residency =
                  desc->texture.residency;
            ctx->nr_img_entries++;
         } else for (unsigned l = first; l <= last; l++) {
            if (ctx->nr_img_entries >= LP_LGPU_MAX_IMG_ENTRIES) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: tex slot %u: image entry capacity\n", s);
               return false;
            }
            struct lp_lgpu_img_desc *d = (struct lp_lgpu_img_desc *)
               (img_table + ctx->nr_img_entries * LGPU_IMG_DESC_SIZE);
            d->base_va = lp_lgpu_entry_base_va(
               lr, (const uint8_t *)tex_base + jt->mip_offsets[l],
               jt->row_stride[l], jt->img_stride[l],
               jt->height >> l ? jt->height >> l : 1,
               target == PIPE_TEXTURE_3D
                  ? (jt->depth >> l ? jt->depth >> l : 1)
                  : jt->depth, 0);
            if (!d->base_va)
               return false;
            d->row_stride = jt->row_stride[l];
            d->img_stride = jt->img_stride[l];
            d->width = lp_lgpu_scale_view_dim(
               st, jt->width >> l ? jt->width >> l : 1, false);
            d->height = lp_lgpu_scale_view_dim(
               st, jt->height >> l ? jt->height >> l : 1, true);
            d->depth = target == PIPE_TEXTURE_3D
                          ? (jt->depth >> l ? jt->depth >> l : 1)
                          : jt->depth;
            d->format = lp_lgpu_desc_format(st->format);
            d->target = entry_target;
            d->tiling = 0;
            d->levels = (uint8_t)levels;
            ctx->img_entry_shader_target[ctx->nr_img_entries] =
               entry_target;
            ctx->img_entry_funcs[ctx->nr_img_entries] = funcs;
            ctx->img_entry_samples[ctx->nr_img_entries] = 1;
            ctx->img_entry_sample_stride[ctx->nr_img_entries] = 0;
            ctx->img_entry_dyn[ctx->nr_img_entries] = *jt;
            ctx->img_entry_dyn[ctx->nr_img_entries].base = tex_base;
            if (desc->texture.residency)
               ctx->img_entry_dyn[ctx->nr_img_entries].residency =
                  desc->texture.residency;
            ctx->nr_img_entries++;
         }
         params[hw] =
            (uint32_t)img_entry_of * LGPU_IMG_DESC_SIZE;
      } else if (slot->is_dynamic) {
         /* Dynamic slot (gates item 4): publish the declared
          * array's sampler entries consecutively, one per
          * element, from the descriptors at slot->offset +
          * j*slot->dyn_stride; the param word carries the run's
          * first entry. */
         if (!cbuf_base) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: NULL "
                               "constants[%u] base\n",
                       s, slot->cbuf_idx);
            return false;
         }
         if (!samp_matrix) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: sampler "
                               "slot before any image slot (no "
                               "sampler matrix)\n", s);
            return false;
         }
         const unsigned run_first = ctx->nr_samp_entries;
         for (unsigned j = 0; j < dyn_resolved; j++) {
            const struct lp_sampler_descriptor *esdesc =
               (const struct lp_sampler_descriptor *)
                  (cbuf_base + (int32_t)slot->offset +
                   (int64_t)j * slot->dyn_stride);
            const bool gap = j < dyn_bias || !dyn_valid[j] ||
               (heap_run &&
                esdesc->sampler_index >= samp_matrix->sampler_count);
            if (!gap &&
                esdesc->sampler_index >= samp_matrix->sampler_count) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: tex slot %u: "
                                  "sampler_index %u >= matrix count "
                                  "%u (dynamic element %u)\n", s,
                          esdesc->sampler_index,
                          samp_matrix->sampler_count, j);
               return false;
            }
            if (ctx->nr_samp_entries >= LP_LGPU_MAX_SAMP_ENTRIES) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: tex slot %u: sampler "
                                  "entry capacity (dynamic element "
                                  "%u)\n", s, j);
               return false;
            }
            const struct lp_static_sampler_state *ess =
               &samp_matrix->samplers[gap ? 0
                                          : esdesc->sampler_index];
            const unsigned e = ctx->nr_samp_entries;
            struct lp_lgpu_samp_desc *sd =
               (struct lp_lgpu_samp_desc *)
                  (samp_table + e * LGPU_SAMP_DESC_SIZE);
            sd->wrap_s = (uint8_t)ess->wrap_s;
            sd->wrap_t = (uint8_t)ess->wrap_t;
            sd->wrap_r = (uint8_t)ess->wrap_r;
            sd->min_filter = (uint8_t)ess->min_img_filter;
            sd->mag_filter = (uint8_t)ess->mag_img_filter;
            sd->mip_filter = (uint8_t)ess->min_mip_filter;
            sd->compare_func =
               ess->compare_mode ? (uint8_t)(ess->compare_func + 1)
                                 : 0;
            sd->max_aniso = (uint8_t)ess->aniso;
            sd->lod_bias = gap ? 0 : esdesc->jit.lod_bias;
            const float emin_lod16 =
               (gap ? 0 : esdesc->jit.min_lod) * 16.0f;
            const float emax_lod16 =
               (gap ? 0 : esdesc->jit.max_lod) * 16.0f;
            sd->min_lod_x16 = (uint8_t)(emin_lod16 < 0 ? 0 :
                                        emin_lod16 > 255 ? 255 :
                                        emin_lod16);
            sd->max_lod_x16 = (uint8_t)(emax_lod16 < 0 ? 0 :
                                        emax_lod16 > 255 ? 255 :
                                        emax_lod16);
            sd->border_color_idx = 0;
            ctx->samp_entry_static[e] = *ess;
            if (gap)
               memset(&ctx->samp_entry_jit[e], 0,
                      sizeof(ctx->samp_entry_jit[e]));
            else
               ctx->samp_entry_jit[e] = esdesc->jit;
            ctx->nr_samp_entries++;
         }
         params[hw] =
            (uint32_t)run_first * LGPU_SAMP_DESC_SIZE;
      } else {
         if (!cbuf_base) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: NULL "
                               "constants[%u] base\n",
                       s, slot->cbuf_idx);
            return false;
         }
         const struct lp_sampler_descriptor *sdesc =
            (const struct lp_sampler_descriptor *)(cbuf_base +
                                                   slot->offset);
         if (!samp_matrix) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: sampler "
                               "slot before any image slot (no "
                               "sampler matrix)\n", s);
            return false;
         }
         if (sdesc->sampler_index >= samp_matrix->sampler_count) {
            if (lp_lgpu_debug_enabled())
               fprintf(stderr, "lp_lgpu: tex slot %u: "
                               "sampler_index %u >= matrix count "
                               "%u\n", s, sdesc->sampler_index,
                       samp_matrix->sampler_count);
            return false;
         }
         const struct lp_static_sampler_state *ss =
            &samp_matrix->samplers[sdesc->sampler_index];
         const unsigned e = ctx->nr_samp_entries;
         struct lp_lgpu_samp_desc *sd = (struct lp_lgpu_samp_desc *)
            (samp_table + e * LGPU_SAMP_DESC_SIZE);
         sd->wrap_s = (uint8_t)ss->wrap_s;
         sd->wrap_t = (uint8_t)ss->wrap_t;
         sd->wrap_r = (uint8_t)ss->wrap_r;
         sd->min_filter = (uint8_t)ss->min_img_filter;
         sd->mag_filter = (uint8_t)ss->mag_img_filter;
         sd->mip_filter = (uint8_t)ss->min_mip_filter;
         sd->compare_func =
            ss->compare_mode ? (uint8_t)(ss->compare_func + 1) : 0;
         sd->max_aniso = (uint8_t)ss->aniso;
         sd->lod_bias = sdesc->jit.lod_bias;
         const float min_lod16 = sdesc->jit.min_lod * 16.0f;
         const float max_lod16 = sdesc->jit.max_lod * 16.0f;
         sd->min_lod_x16 = (uint8_t)(min_lod16 < 0 ? 0 :
                                     min_lod16 > 255 ? 255 : min_lod16);
         sd->max_lod_x16 = (uint8_t)(max_lod16 < 0 ? 0 :
                                     max_lod16 > 255 ? 255 : max_lod16);
         sd->border_color_idx = 0;
         ctx->samp_entry_static[e] = *ss;
         ctx->samp_entry_jit[e] = sdesc->jit;
         ctx->nr_samp_entries++;
         params[hw] =
            (uint32_t)e * LGPU_SAMP_DESC_SIZE;
      }
   }
   params[table_base_w + LGPU_PARAM_IMG_TABLE_BASE_W] = img_table_gpu;
   params[table_base_w + LGPU_PARAM_IMG_TABLE_BYTES_W] =
      (uint32_t)ctx->nr_img_entries * LGPU_IMG_DESC_SIZE;
   params[table_base_w + LGPU_PARAM_SAMP_TABLE_BASE_W] =
      samp_table_gpu;
   params[table_base_w + LGPU_PARAM_SAMP_TABLE_BYTES_W] =
      (uint32_t)ctx->nr_samp_entries * LGPU_SAMP_DESC_SIZE;
   ctx->prev_nr_img_entries = ctx->nr_img_entries;
   ctx->prev_nr_samp_entries = ctx->nr_samp_entries;
   if (lp_lgpu_debug_enabled()) {
      static bool tex_once;
      if (!tex_once) {
         tex_once = true;
         fprintf(stderr, "lp_lgpu: tex tables: %u img entries, "
                         "%u samp entries\n",
                 ctx->nr_img_entries, ctx->nr_samp_entries);
      }
   }
   return true;
}
