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
 */

#include "lp_lgpu_tex.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "util/u_pointer.h"

#include "gallivm/lp_bld.h"
#include "gallivm/lp_bld_const.h"
#include "gallivm/lp_bld_init.h"
#include "gallivm/lp_bld_misc.h"
#include "gallivm/lp_bld_jit_sample.h"
#include "gallivm/lp_bld_sample.h"
#include "gallivm/lp_bld_type.h"

#include "lp_jit.h"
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
    *                  const float *lod, float *out) */
   LLVMTypeRef ptr_ty = LLVMPointerType(LLVMInt8TypeInContext(gallivm->context), 0);
   LLVMTypeRef param_ty[4] = { ptr_ty, ptr_ty, ptr_ty, ptr_ty };
   LLVMTypeRef fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(gallivm->context),
                                        param_ty, 4, false);
   LLVMValueRef function = LLVMAddFunction(gallivm->module, "lgpu_sample", fn_ty);
   LLVMValueRef res_ptr = LLVMGetParam(function, 0);
   LLVMValueRef coords_ptr = LLVMGetParam(function, 1);
   LLVMValueRef lod_ptr = LLVMGetParam(function, 2);
   LLVMValueRef out_ptr = LLVMGetParam(function, 3);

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
   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef gep = LLVMBuildGEP2(
         gallivm->builder, elem_ty, coords_ptr,
         (LLVMValueRef[]){ LLVMConstInt(LLVMInt32TypeInContext(gallivm->context),
                                        c * type.length, false) },
         1, "");
      coords[c] = LLVMBuildLoad2(gallivm->builder, vec_ty, gep, "");
   }
   coords[4] = lp_build_undef(gallivm, type);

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

   LLVMValueRef texel_out[5] = { 0 };
   /* offsets must be an array of NULLs, not NULL itself:
    * lp_build_sample_soa_code dereferences offsets[0..2]
    * unconditionally in the AoS path (native callers pass an
    * array, e.g. lp_texture_handle.c). */
   LLVMValueRef no_offsets[3] = { NULL, NULL, NULL };
   lp_build_sample_soa_code(gallivm, tex_state, samp_state, dynamic_state,
                            type, sample_key, tex_unit, samp_unit,
                            cs.jit_resources_type, res_ptr,
                            cs.jit_cs_thread_data_type, NULL,
                            coords, no_offsets, NULL, lod, NULL, NULL,
                            texel_out);

   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef gep = LLVMBuildGEP2(
         gallivm->builder, elem_ty, out_ptr,
         (LLVMValueRef[]){ LLVMConstInt(LLVMInt32TypeInContext(gallivm->context),
                                        c * type.length, false) },
         1, "");
      LLVMBuildStore(gallivm->builder, texel_out[c], gep);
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
lp_lgpu_tex_get_fn(const struct lp_static_texture_state *tex_state,
                   const struct lp_static_sampler_state *samp_state,
                   unsigned sample_key, unsigned tex_unit, unsigned samp_unit)
{
   pthread_mutex_lock(&lp_lgpu_tex_lock);
   for (unsigned i = 0; i < lp_lgpu_tex_cache_nr; i++) {
      struct lp_lgpu_tex_entry *e = &lp_lgpu_tex_cache[i];
      if (e->sample_key == sample_key && e->tex_unit == tex_unit &&
          e->samp_unit == samp_unit &&
          !memcmp(&e->tex_state, tex_state, sizeof(*tex_state)) &&
          !memcmp(&e->samp_state, samp_state, sizeof(*samp_state))) {
         lp_lgpu_sample_fn fn = e->fn;
         e->last_use = ++lp_lgpu_tex_tick;
         pthread_mutex_unlock(&lp_lgpu_tex_lock);
         return fn;
      }
   }
   struct lp_lgpu_tex_entry *slot;
   if (lp_lgpu_tex_cache_nr >= LP_LGPU_TEX_CACHE_SIZE) {
      slot = &lp_lgpu_tex_cache[0];
      for (unsigned i = 1; i < lp_lgpu_tex_cache_nr; i++)
         if (lp_lgpu_tex_cache[i].last_use < slot->last_use)
            slot = &lp_lgpu_tex_cache[i];
      gallivm_destroy(slot->gallivm);
   } else {
      slot = &lp_lgpu_tex_cache[lp_lgpu_tex_cache_nr++];
   }
   struct gallivm_state *gallivm = NULL;
   lp_lgpu_sample_fn fn =
      lp_lgpu_tex_build(tex_state, samp_state, sample_key, tex_unit,
                        samp_unit, &gallivm);
   if (fn) {
      struct lp_lgpu_tex_entry *e = slot;
      e->tex_state = *tex_state;
      e->samp_state = *samp_state;
      e->sample_key = sample_key;
      e->tex_unit = tex_unit;
      e->samp_unit = samp_unit;
      e->fn = fn;
      e->gallivm = gallivm;
      e->last_use = ++lp_lgpu_tex_tick;
   }
   pthread_mutex_unlock(&lp_lgpu_tex_lock);
   return fn;
}
