/*
 * lp_lgpu_stages.c — LGPU stage-execution common shim machinery +
 * TES (tessellation evaluation) shim (stage execution landing 1,
 * 2026-12-26; design diag-stages.md sections 1-2) + TCS
 * (tessellation control) shim (landing 2, diag-stages.md
 * section 3) + GS (geometry) shim (landing 3, diag-stages.md
 * section 4) + mesh/task install gates/facts (landings 4-5,
 * diag-stages.md section 5; mesh/task execution reuses the
 * compute shim in lp_lgpu_cs.c).
 *
 * The common pieces are what the draw-stage shims share: param
 * publication from lp_jit_resources (extracted from the VS shim,
 * which now calls it with the VS words), the one-warp per-lane
 * stack arena, publish-decline accounting, the defect-8
 * native-fallback safety predicate, and the gate-refusal census.
 *
 * TES execution: lanes are tessellation domain points, batched 32
 * per warp; the tessellator stays host fixed-function. Marshaling
 * follows the ISA section 9 TES ABI:
 *   a0 = param block pointer (484-word CS/VS layout under the TES
 *        constants, plus the tess-level tail at words 484..489)
 *   a1 = repacked patch input array [32][declared_slots][4] f32,
 *        translator slot space, shared by all lanes (patch inputs
 *        at vertex row 0)
 *   a2 = per-lane output slot record base (translator slot space)
 *   a3 = output slot stride in bytes (16)
 * Scatter mirrors the native generate_tes contract: vertex_header
 * clipmask 0, edgeflag 1, vertex_id 0xffff, data[] slots from the
 * output record through the install-captured map, the synthetic
 * primid slot filled when the variant key asks, COLOR outputs
 * clamped when the key asks. clip_pos is not written by native
 * TES and is not invented here; the post-TES stage owns it.
 *
 * Gate policy: lp_lgpu_tes_variant_supported mirrors the
 * translator subset; a refused variant keeps its native JIT and
 * the refusal is censused (LGPU-GATE), never counted as a
 * decline. A publish refusal after translation falls back to the
 * retained native JIT only when the program does not dereference
 * app-supplied GPU-form addresses (defect-8) and does not use ray
 * queries; otherwise the patch produces zero output.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pipe/p_state.h"
#include "util/os_time.h"

#include "draw/draw_llvm.h"
#include "draw/draw_vertex_header.h"

#include "nir/nir.h"
#include "compiler/shader_enums.h"
#include "tgsi/tgsi_info.h"

#include "gallivm/lp_bld_limits.h"

#include "lp_lgpu.h"
#include "lp_lgpu_interp.h"
#include "lp_lgpu_nir.h"
#include "lp_lgpu_tex.h"
#include "lgpu_enc.h"

/* ------------------------------------------------------------------ */
/* Common: stack arena.                                               */
/* ------------------------------------------------------------------ */

static _Thread_local uint8_t *lp_lgpu_stage_stack;
static _Thread_local size_t lp_lgpu_stage_stack_cap; /* bytes */

uint8_t *
lp_lgpu_stage_stack_arena(size_t stack_per_lane, size_t floor_per_lane,
                          unsigned lanes)
{
   const size_t need = (size_t)lanes * stack_per_lane;
   if (lp_lgpu_stage_stack && lp_lgpu_stage_stack_cap >= need)
      return lp_lgpu_stage_stack;
   size_t cap = lp_lgpu_stage_stack_cap
                   ? lp_lgpu_stage_stack_cap
                   : (size_t)lanes * floor_per_lane;
   while (cap < need)
      cap *= 2;
   uint8_t *arena = aligned_alloc(16, cap);
   if (!arena)
      return NULL;
   lp_lgpu_stage_stack = arena; /* previous arena retired */
   lp_lgpu_stage_stack_cap = cap;
   return arena;
}

/* ------------------------------------------------------------------ */
/* Common: accounting, fallback safety, gate census.                  */
/* ------------------------------------------------------------------ */

void
lp_lgpu_stage_publish_declined(struct lp_lgpu_program *prog,
                               const char *stage_name)
{
   if (prog && !prog->publish_declined_reported) {
      prog->publish_declined_reported = true;
      lp_lgpu_acct_declined(stage_name, "publish");
   }
}

bool
lp_lgpu_stage_native_fallback_safe(const struct lp_lgpu_program *prog)
{
   return prog && prog->native_jit &&
          !prog->global_addr_native_unsafe &&
          !prog->uses_ray_queries;
}

void
lp_lgpu_program_set_native_jit(void *prog, void *native_jit)
{
   ((struct lp_lgpu_program *)prog)->native_jit = native_jit;
}

void
lp_lgpu_gate_refused(const char *stage_name, const char *reason)
{
   if (getenv("LGPU_ACCT"))
      fprintf(stderr, "LGPU-GATE stage=%s reason=%s\n",
              stage_name, reason);
}

/* ------------------------------------------------------------------ */
/* Common: param publication (extracted from lp_lgpu_vs.c).           */
/* ------------------------------------------------------------------ */

bool
lp_lgpu_stage_publish_params(const struct lp_lgpu_program *prog,
                             const struct lp_jit_resources *resources,
                             uint32_t *params,
                             const struct lp_lgpu_stage_param_words *words,
                             struct lp_lgpu_launch_regions *lr,
                             const char *stage_name,
                             struct lp_lgpu_stage_publish *pub)
{
   bool publish_failed = false;
   memset(pub, 0, sizeof(*pub));

   for (unsigned i = 0; i < LP_MAX_TGSI_SHADER_BUFFERS; i++) {
      const uint8_t *host = (const uint8_t *)(uintptr_t)resources->ssbos[i].u;
      if (!host)
         continue;
      /* A zero-size binding publishes base 0 and is not a refusal:
       * no region backs it, so any access the shader nevertheless
       * makes faults cleanly as unmapped (the CS shim's rule). */
      uint32_t gpu = 0;
      if (resources->ssbos[i].num_elements) {
         struct lp_lgpu_ptr_struct_note pnote;
         if (lp_lgpu_ptr_struct_note_for(host,
                                         resources->ssbos[i].num_elements,
                                         &pnote)) {
            uint8_t *copy = NULL;
            if (pub->rt_copy) {
               publish_failed = true;
            } else if (!(copy = malloc(resources->ssbos[i].num_elements))) {
               publish_failed = true;
            } else {
               memcpy(copy, host, resources->ssbos[i].num_elements);
               for (unsigned f = 0; f < pnote.n_offsets; f++) {
                  uint64_t v;
                  memcpy(&v, copy + pnote.offsets[f], sizeof(v));
                  if (!v)
                     continue;
                  const uint32_t g =
                     lp_lgpu_gpu_addr_of((const void *)(uintptr_t)v);
                  if (!g) {
                     publish_failed = true;
                     break;
                  }
                  const uint64_t nv = g;
                  memcpy(copy + pnote.offsets[f], &nv, sizeof(nv));
               }
               if (!publish_failed) {
                  gpu = lp_lgpu_launch_add(lr, copy,
                                           resources->ssbos[i].num_elements);
                  if (gpu)
                     pub->rt_copy = copy;
                  else
                     publish_failed = true;
               }
               if (!gpu)
                  free(copy);
            }
         } else {
            gpu = lp_lgpu_launch_add(lr, host,
                                     resources->ssbos[i].num_elements);
         }
         if (!gpu)
            publish_failed = true;
      }
      params[words->ssbo_base_w + i] = gpu;
      params[words->ssbo_size_w + i] = resources->ssbos[i].num_elements;
   }
   for (unsigned i = 0; i < LP_MAX_TGSI_CONST_BUFFERS; i++) {
      const uint8_t *host =
         (const uint8_t *)(uintptr_t)resources->constants[i].u;
      if (!host)
         continue;
      const size_t bytes = (size_t)resources->constants[i].num_elements * 4;
      uint32_t gpu = 0;
      if (bytes) {
         bool refused = false;
         gpu = lp_lgpu_launch_add_desc_set(lr, host, bytes, &refused);
         if (refused)
            /* A refused descriptor set (mutable descriptor-buffer
             * layout, unbacked extent): decline the launch. The
             * raw bytes hold host pointers and must not be
             * heap-scanned or published as-is. */
            publish_failed = true;
         else if (!gpu && i == 1)
            /* CB1 is llvmpipe's descriptor heap, as in the CS
             * shim: publish the translated copy (field 0 -> GPU
             * address) or descriptor-form reads dereference host
             * values as GPU addresses. */
            gpu = lp_lgpu_launch_add_heap(lr, host, bytes, &pub->heap_copy);
         if (!gpu && !publish_failed)
            /* Copy-publish fresh small slices, as in the CS
             * shim: no per-dispatch registry growth. */
            gpu = lp_lgpu_launch_add_const(lr, host, bytes);
         if (!gpu)
            publish_failed = true;
      }
      if (getenv("LGPU_DEBUG"))
         fprintf(stderr, "lp_lgpu: %s CB%u host %p bytes %zu gpu "
                         "0x%x failed %d\n", stage_name, i,
                 (const void *)host, bytes, gpu, publish_failed);
      params[words->const_base_w + i] = gpu;
      params[words->const_size_w + i] = resources->constants[i].num_elements;
   }

   /* Handle area: when the program uses textures, publish the
    * resident tables + handles at the stage's words with the
    * builder shared with the FS/CS shims. Index-form slots are
    * refused by the builder without launch unit states (the draw
    * variant key publishes none to this shim; the draw-stage
    * texture population is descriptor-form), and fb-output slots
    * cannot occur at a draw stage. */
   if (!publish_failed && prog->uses_textures) {
      static __thread uint8_t *tls_img_table;
      if (!tls_img_table)
         tls_img_table = malloc(LP_LGPU_TEX_IMG_TABLE_BYTES);
      pub->img_table = tls_img_table;
      static __thread uint8_t *tls_samp_table;
      if (!tls_samp_table)
         tls_samp_table = malloc(LP_LGPU_TEX_SAMP_TABLE_BYTES);
      pub->samp_table = tls_samp_table;
      static __thread struct lp_lgpu_tex_ctx *tls_tex_ctx;
      if (!tls_tex_ctx)
         tls_tex_ctx = calloc(1, sizeof(*tls_tex_ctx));
      pub->tex_ctx = tls_tex_ctx;
      if (!pub->img_table || !pub->samp_table || !pub->tex_ctx ||
          !lp_lgpu_tex_build_tables(prog, resources, NULL, NULL,
                                     words->img_table_base_w,
                                     words->first_handle_w,
                                     words->first_count_w,
                                     words->ext_handle_w,
                                     words->ext_count_w,
                                     params, pub->tex_ctx,
                                     pub->img_table, pub->samp_table,
                                     lr)) {
         fprintf(stderr, "lp_lgpu: %s tex table build failed\n",
                 stage_name);
         publish_failed = true;
      }
   }
   return !publish_failed;
}

/* ------------------------------------------------------------------ */
/* TES install gate.                                                  */
/* ------------------------------------------------------------------ */

#define LP_LGPU_TES_MAX_SLOTS 64

static bool
tes_gate_refuse(const char *reason)
{
   lp_lgpu_gate_refused("TES", reason);
   return false;
}

/* IO leaf width check: the translator admits 32/64-bit IO only;
 * 16-bit and bool leaves decline there, so the gate refuses them
 * first. */
static bool
patch_io_type_ok(const struct glsl_type *type)
{
   if (glsl_type_is_struct_or_ifc(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); i++)
         if (!patch_io_type_ok(glsl_get_struct_field(type, i)))
            return false;
      return true;
   }
   if (glsl_type_is_array(type))
      return patch_io_type_ok(glsl_get_array_element(type));
   switch (glsl_get_base_type(type)) {
   case GLSL_TYPE_FLOAT:
   case GLSL_TYPE_DOUBLE:
   case GLSL_TYPE_INT:
   case GLSL_TYPE_UINT:
   case GLSL_TYPE_INT64:
   case GLSL_TYPE_UINT64:
      return true;
   default:
      return false;
   }
}

static bool
tes_io_var_ok(const struct nir_shader *nir, nir_variable *var)
{
   if (var->data.compact &&
       var->data.mode == nir_var_shader_in &&
       nir_is_arrayed_io(var, nir->info.stage) &&
       !(var->data.location == VARYING_SLOT_CLIP_DIST0 ||
         var->data.location == VARYING_SLOT_CLIP_DIST1 ||
         var->data.location == VARYING_SLOT_CULL_DIST0 ||
         var->data.location == VARYING_SLOT_CULL_DIST1)) {
      /* Compact IO is admitted at TES (Q15, completing Q6):
       * patch inputs (the tessellation levels are a compact
       * float[4]/float[2] patch input when the shader reads
       * gl_TessLevelOuter/Inner as a variable) ride the
       * translator channel-linear patch addressing over the
       * shim-repacked [32][slots][4] input array -- draw's
       * fetch copies the TCS TESSOUTER/TESSINNER slot into
       * the TES input slot by semantic, compact elements as
       * channels, exactly the layout patch_io_chan addresses
       * (constant index folded into the component, dynamic
       * index rescaled to the one-channel element stride).
       * Compact outputs (clip/cull distances, Q6) pack as
       * channels of the claimed record slot(s) and scatter
       * through the identity out-map. The one compact shape
       * with no carriage is a per-vertex (arrayed) input:
       * the translator compact-stride record keys on the
       * var's scalar-array type, which the vertex axis wraps,
       * so a dynamic element index would keep the vec4-slot
       * stride; it stays refused by name. Per-vertex compact
       * clip/cull inputs are the Q6 exception: constant
       * indices fold into the component, and tes_deref_ok
       * keeps a dynamic element index refused. */
      lp_lgpu_gate_refused("TES", "compact-io");
      return false;
   }
   const struct glsl_type *type = var->type;
   if (nir_is_arrayed_io(var, nir->info.stage))
      type = glsl_get_array_element(type);
   const unsigned slots = nir_variable_count_slots(var, type);
   if (var->data.driver_location + slots > LP_LGPU_TES_MAX_SLOTS) {
      lp_lgpu_gate_refused("TES", "io-slot-cap");
      return false;
   }
   if (!patch_io_type_ok(type)) {
      lp_lgpu_gate_refused("TES", "io-width");
      return false;
   }
   return true;
}

/* A deref of an output variable whose array indices past the
 * vertex axis are not constant lowers to a dynamic IO offset,
 * which the translator record store declines; refuse it at the
 * gate. Input derefs lower to the channel-linear patch load
 * addressing, where a dynamic index (compact tess-level index
 * included) is address arithmetic over the repacked input
 * array, as at TCS. */
static bool
tes_deref_ok(const struct nir_shader *nir, nir_deref_instr *deref)
{
   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || (var->data.mode != nir_var_shader_in &&
                var->data.mode != nir_var_shader_out))
      return true;
   /* Collect the chain leaf-first, then walk root-first. */
   nir_deref_instr *chain[32];
   unsigned n = 0;
   for (nir_deref_instr *d = deref; d; d = nir_deref_instr_parent(d)) {
      if (n >= 32)
         return tes_gate_refuse("io-deref-deep");
      chain[n++] = d;
   }
   const bool arrayed = nir_is_arrayed_io(var, nir->info.stage);
   bool first_array = true;
   for (unsigned i = n; i-- > 0;) {
      nir_deref_instr *d = chain[i];
      if (d->deref_type == nir_deref_type_array) {
         if (arrayed && first_array) {
            /* The vertex axis: any index is address arithmetic. */
         } else if ((var->data.mode == nir_var_shader_out ||
                     (var->data.compact && arrayed)) &&
                    !nir_src_is_const(d->arr.index)) {
            /* Dynamic output index: record store declines.
             * Dynamic element index into a per-vertex compact
             * input (clip/cull): no compact-stride record, so
             * the offset would keep the vec4-slot stride. */
            return tes_gate_refuse("dynamic-io-offset");
         }
         first_array = false;
      } else if (d->deref_type == nir_deref_type_cast) {
         return tes_gate_refuse("io-deref-cast");
      }
   }
   return true;
}

bool
lp_lgpu_tes_variant_supported(const struct draw_tes_llvm_variant_key *key,
                              const struct nir_shader *nir,
                              const struct tgsi_shader_info *info,
                              unsigned extra_outputs)
{
   if (!key || !nir || !info)
      return tes_gate_refuse("no-nir");
   /* Clip/cull-distance writes are admitted (Q6): native TES
    * packs clipmask 0 and the ccdistance slots scatter as
    * ordinary data through tes_out_map, exactly as the GS
    * shim already carries them; downstream clipping reads
    * the data slots. */
   if (info->num_inputs > PIPE_MAX_SHADER_INPUTS ||
       info->num_outputs + extra_outputs > PIPE_MAX_SHADER_INPUTS)
      return tes_gate_refuse("io-slot-cap");
   if (key->clamp_vertex_color) {
      for (unsigned i = 0; i < info->num_outputs; i++) {
         if ((info->output_semantic_name[i] == TGSI_SEMANTIC_COLOR ||
              info->output_semantic_name[i] == TGSI_SEMANTIC_BCOLOR) &&
             i >= LP_LGPU_TES_MAX_SLOTS)
            return tes_gate_refuse("clamp-color-slot");
      }
   }
   nir_foreach_shader_in_variable(var, nir) {
      if (!tes_io_var_ok(nir, var))
         return false;
   }
   nir_foreach_shader_out_variable(var, nir) {
      if (!tes_io_var_ok(nir, var))
         return false;
   }
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared) {
      (void)var;
      return tes_gate_refuse("shared-memory");
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return tes_gate_refuse("no-entrypoint");
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            if (!tes_deref_ok(nir, nir_instr_as_deref(instr)))
               return false;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
         switch (ii->intrinsic) {
         /* Shapes the translator declines at TES (subgroup
          * grouping over domain points is not the ISA subgroup;
          * derivatives are a fragment concept; shared memory,
          * ray query, demote and interlock do not exist here;
          * workgroup/vertex/draw system values are not served
          * by the TES shim). Refusing them at the gate keeps
          * them native with a census line instead of a counted
          * decline in a strict group. */
         case nir_intrinsic_load_subgroup_invocation:
         case nir_intrinsic_load_subgroup_size:
         case nir_intrinsic_load_subgroup_id:
         case nir_intrinsic_load_num_subgroups:
         case nir_intrinsic_elect:
         case nir_intrinsic_ballot:
         case nir_intrinsic_shuffle:
         case nir_intrinsic_shuffle_down:
         case nir_intrinsic_shuffle_up:
         case nir_intrinsic_shuffle_xor:
         case nir_intrinsic_read_invocation:
         case nir_intrinsic_read_first_invocation:
         case nir_intrinsic_reduce:
         case nir_intrinsic_inclusive_scan:
         case nir_intrinsic_exclusive_scan:
         case nir_intrinsic_vote_all:
         case nir_intrinsic_vote_any:
         case nir_intrinsic_vote_ieq:
         case nir_intrinsic_vote_feq:
            return tes_gate_refuse("subgroup");
         case nir_intrinsic_ddx:
         case nir_intrinsic_ddx_coarse:
         case nir_intrinsic_ddx_fine:
         case nir_intrinsic_ddy:
         case nir_intrinsic_ddy_coarse:
         case nir_intrinsic_ddy_fine:
            return tes_gate_refuse("derivative");
         case nir_intrinsic_load_shared:
         case nir_intrinsic_store_shared:
         case nir_intrinsic_shared_atomic:
         case nir_intrinsic_shared_atomic_swap:
            return tes_gate_refuse("shared-memory");
         case nir_intrinsic_rq_initialize:
         case nir_intrinsic_rq_proceed:
         case nir_intrinsic_rq_load:
            return tes_gate_refuse("ray-query");
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_begin_invocation_interlock:
         case nir_intrinsic_end_invocation_interlock:
            return tes_gate_refuse("demote-interlock");
         case nir_intrinsic_interp_deref_at_centroid:
         case nir_intrinsic_interp_deref_at_sample:
         case nir_intrinsic_interp_deref_at_offset:
            return tes_gate_refuse("interp");
         case nir_intrinsic_load_workgroup_id:
         case nir_intrinsic_load_local_invocation_id:
         case nir_intrinsic_load_local_invocation_index:
         case nir_intrinsic_load_global_invocation_id:
         case nir_intrinsic_load_num_workgroups:
         case nir_intrinsic_load_workgroup_size:
         case nir_intrinsic_load_vertex_id:
         case nir_intrinsic_load_draw_id:
         case nir_intrinsic_load_first_vertex:
         case nir_intrinsic_load_front_face:
         case nir_intrinsic_load_helper_invocation:
         case nir_intrinsic_load_sample_id:
         case nir_intrinsic_load_sample_mask_in:
         case nir_intrinsic_load_sample_pos:
            return tes_gate_refuse("sysval");
         case nir_intrinsic_barrier:
            if (nir_intrinsic_execution_scope(ii) == SCOPE_WORKGROUP ||
                nir_intrinsic_execution_scope(ii) == SCOPE_SUBGROUP)
               return tes_gate_refuse("barrier-scope");
            break;
         case nir_intrinsic_load_input:
         case nir_intrinsic_load_per_vertex_input: {
            /* Patch/per-vertex loads: constant or dynamic io
             * offset, slot-aligned or compact-channel, all
             * address the repacked input array through
             * patch_io_chan; an out-of-range dynamic channel
             * faults the warp through the region check. The
             * exception mirrors tes_deref_ok for the lowered
             * form: a dynamic offset into a per-vertex compact
             * input (clip/cull) has no compact-stride record
             * to rescale it, so it stays refused. */
            nir_src *off = nir_get_io_offset_src(ii);
            if (off && !nir_src_is_const(*off)) {
               nir_foreach_shader_in_variable(var, nir) {
                  if (var->data.compact &&
                      nir_is_arrayed_io(var, nir->info.stage) &&
                      var->data.driver_location ==
                         nir_intrinsic_base(ii))
                     return tes_gate_refuse("dynamic-io-offset");
               }
            }
            break;
         }
         case nir_intrinsic_store_output:
         case nir_intrinsic_load_output: {
            nir_src *off = nir_get_io_offset_src(ii);
            if (!off || !nir_src_is_const(*off) ||
                nir_src_as_uint(*off) % 4 != 0)
               return tes_gate_refuse("dynamic-io-offset");
            break;
         }
         default:
            break;
         }
      }
   }
   return true;
}

/* ------------------------------------------------------------------ */
/* TES install facts.                                                 */
/* ------------------------------------------------------------------ */

void
lp_lgpu_tes_set_install_facts(void *prog_ptr,
                              const struct draw_tes_llvm_variant_key *key,
                              const struct nir_shader *nir,
                              const struct tgsi_shader_info *info,
                              unsigned extra_outputs,
                              unsigned prim_mode)
{
   struct lp_lgpu_program *prog = prog_ptr;
   /* Translator slot -> draw slot maps. The native codegen
    * indexes the input array and the output data[] by NIR
    * driver_location against arrays filled in tgsi-info slot
    * order (draw_tess.c / lp_bld_nir_soa.c), so identity is the
    * native contract; the maps record exactly the claimed
    * slots, and unclaimed slots repack/scatter as zero where
    * native leaves them unwritten. */
   nir_foreach_shader_in_variable(var, nir) {
      const struct glsl_type *type = var->type;
      if (nir_is_arrayed_io(var, nir->info.stage))
         type = glsl_get_array_element(type);
      const unsigned slots = nir_variable_count_slots(var, type);
      for (unsigned k = 0; k < slots; k++) {
         const unsigned s = var->data.driver_location + k;
         if (s < LP_LGPU_TES_MAX_SLOTS)
            prog->tes_in_map[s] = (int)s;
      }
   }
   nir_foreach_shader_out_variable(var, nir) {
      const struct glsl_type *type = var->type;
      if (nir_is_arrayed_io(var, nir->info.stage))
         type = glsl_get_array_element(type);
      const unsigned slots = nir_variable_count_slots(var, type);
      for (unsigned k = 0; k < slots; k++) {
         const unsigned s = var->data.driver_location + k;
         if (s < LP_LGPU_TES_MAX_SLOTS)
            prog->tes_out_map[s] = (int)s;
      }
   }
   prog->tes_num_draw_outputs = info->num_outputs + extra_outputs;
   prog->tes_primid_slot = key->primid_needed
                              ? (int)key->primid_output : -1;
   prog->tes_clamp_color = key->clamp_vertex_color;
   prog->tes_color_mask = 0;
   for (unsigned i = 0; i < info->num_outputs &&
                         i < LP_LGPU_TES_MAX_SLOTS; i++) {
      if (info->output_semantic_name[i] == TGSI_SEMANTIC_COLOR ||
          info->output_semantic_name[i] == TGSI_SEMANTIC_BCOLOR)
         prog->tes_color_mask |= 1ull << i;
   }
   prog->tes_prim_triangles = prim_mode == MESA_PRIM_TRIANGLES;
}

/* ------------------------------------------------------------------ */
/* TES jit func.                                                      */
/* ------------------------------------------------------------------ */

#define LP_LGPU_TES_STACK_FLOOR 2048

struct lp_lgpu_tes_csr {
   uint32_t prim_id;
   uint32_t patch_vertices_in;
   uint32_t view_index;
   float tess_coord[LP_LGPU_WARP_WIDTH][3];
};

static bool
lp_lgpu_tes_csr_read(void *opaque, unsigned lane, uint32_t csr,
                     uint64_t *value)
{
   struct lp_lgpu_tes_csr *c = opaque;
   switch (csr) {
   case LGPU_CSR_LANEID: *value = lane; return true;
   case LGPU_CSR_PRIMID: *value = c->prim_id; return true;
   case LGPU_CSR_PATCHVERTICESIN:
      *value = c->patch_vertices_in; return true;
   case LGPU_CSR_TESSCOORD_X:
   case LGPU_CSR_TESSCOORD_Y:
   case LGPU_CSR_TESSCOORD_Z: {
      const float f = c->tess_coord[lane][csr - LGPU_CSR_TESSCOORD_X];
      uint32_t bits;
      memcpy(&bits, &f, sizeof(bits));
      *value = bits;
      return true;
   }
   case LGPU_CSR_VIEWINDEX: *value = c->view_index; return true;
   /* Native generate_tes leaves instance/base-instance at zero
    * (no such system values at TES); serve the same zero. */
   case LGPU_CSR_INSTANCEID: *value = 0; return true;
   case LGPU_CSR_BASEINSTANCE: *value = 0; return true;
   case LGPU_CSR_WARPWIDTH: *value = LP_LGPU_WARP_WIDTH; return true;
   case LGPU_CSR_STAGE: *value = LGPU_STAGE_TES; return true;
   case LGPU_CSR_SLMSIZE: *value = 0; return true;
   case LGPU_CSR_CLOCK_LO:
      *value = (uint32_t)os_time_get_nano(); return true;
   case LGPU_CSR_CLOCK_HI: *value = os_time_get_nano() >> 32; return true;
   default:
      if (csr >= 0x8C0 && csr <= 0x8CF) {
         *value = 0;
         return true;
      }
      return false;
   }
}

static unsigned
lp_lgpu_tes_vertex_stride(const struct lp_lgpu_program *prog)
{
   return (unsigned)sizeof(struct vertex_header) +
          prog->tes_num_draw_outputs * 4 * sizeof(float);
}

static void
lp_lgpu_tes_zero_output(const struct lp_lgpu_program *prog,
                        struct vertex_header *io, unsigned count)
{
   const unsigned stride = lp_lgpu_tes_vertex_stride(prog);
   for (unsigned i = 0; i < count; i++) {
      struct vertex_header *vh =
         (struct vertex_header *)((uint8_t *)io + (size_t)i * stride);
      memset(vh, 0, stride);
      vh->clipmask = (1u << DRAW_TOTAL_CLIP_PLANES) - 1;
      vh->edgeflag = 1;
      vh->vertex_id = 0xFFFF;
   }
}

/* Pre-execution refusal fallback, mirroring the VS shim: native
 * only when defect-8-safe, else zero output; accounted once. */
static int
lp_lgpu_tes_fallback(const struct lp_jit_resources *resources,
                     const struct lp_lgpu_program *prog,
                     float inputs[32][PIPE_MAX_SHADER_INPUTS][4],
                     struct vertex_header *io, unsigned prim_id,
                     unsigned num_tess_coord,
                     const float *tess_coord_x,
                     const float *tess_coord_y,
                     const float *tess_outer,
                     const float *tess_inner,
                     unsigned patch_vertices_in, unsigned view_id)
{
   lp_lgpu_stage_publish_declined(
      (struct lp_lgpu_program *)prog, "TES");
   if (lp_lgpu_stage_native_fallback_safe(prog))
      return ((draw_tes_jit_func)prog->native_jit)(
         resources, inputs, io, prim_id, num_tess_coord,
         (float *)tess_coord_x, (float *)tess_coord_y,
         (float *)tess_outer, (float *)tess_inner,
         patch_vertices_in, view_id);
   lp_lgpu_tes_zero_output(prog, io, num_tess_coord);
   return 0;
}

static _Thread_local const struct lp_lgpu_program *lp_lgpu_tes_prog;

void
lp_lgpu_tes_prepare(const void *prog)
{
   lp_lgpu_tes_prog = prog;
}

int
lp_lgpu_tes_jit_func(const struct lp_jit_resources *resources,
                     float inputs[32][PIPE_MAX_SHADER_INPUTS][4],
                     struct vertex_header *io,
                     unsigned prim_id,
                     unsigned num_tess_coord,
                     const float *tess_coord_x,
                     const float *tess_coord_y,
                     const float *tess_outer,
                     const float *tess_inner,
                     unsigned patch_vertices_in,
                     unsigned view_id)
{
   const struct lp_lgpu_program *prog = lp_lgpu_tes_prog;
   if (!prog || prog->frame_size > LP_LGPU_VS_FRAME_MAX ||
       prog->nr_input_slots > LP_LGPU_TES_MAX_SLOTS ||
       prog->nr_output_slots > LP_LGPU_TES_MAX_SLOTS)
      return lp_lgpu_tes_fallback(resources, prog, inputs, io, prim_id,
                                  num_tess_coord, tess_coord_x,
                                  tess_coord_y, tess_outer, tess_inner,
                                  patch_vertices_in, view_id);

   const size_t stack_per_lane =
      prog->frame_size > LP_LGPU_TES_STACK_FLOOR
         ? (size_t)((prog->frame_size + 15) & ~(size_t)15)
         : (size_t)LP_LGPU_TES_STACK_FLOOR;
   uint8_t *stack = lp_lgpu_stage_stack_arena(stack_per_lane,
                                              LP_LGPU_TES_STACK_FLOOR,
                                              LP_LGPU_WARP_WIDTH);
   if (!stack) {
      fprintf(stderr, "lp_lgpu: TES stack arena allocation failed\n");
      return lp_lgpu_tes_fallback(resources, prog, inputs, io, prim_id,
                                  num_tess_coord, tess_coord_x,
                                  tess_coord_y, tess_outer, tess_inner,
                                  patch_vertices_in, view_id);
   }

   uint32_t params[LGPU_PARAM_TES_WORDS];
   memset(params, 0, sizeof(params));
   /* Tess-level tail: the levels the host tessellator consumed
    * for this patch (outer 4, inner 2, f32). */
   memcpy(&params[LGPU_PARAM_TES_TESS_LEVEL_W], tess_outer,
          4 * sizeof(float));
   memcpy(&params[LGPU_PARAM_TES_TESS_LEVEL_W + 4], tess_inner,
          2 * sizeof(float));

   struct lp_lgpu_launch_regions *lr = lp_lgpu_launch_begin();
   static const struct lp_lgpu_stage_param_words tes_words = {
      .ssbo_base_w = LGPU_PARAM_TES_SSBO_BASE_W,
      .ssbo_size_w = LGPU_PARAM_TES_SSBO_SIZE_W,
      .const_base_w = LGPU_PARAM_TES_CONST_BASE_W,
      .const_size_w = LGPU_PARAM_TES_CONST_SIZE_W,
      .img_table_base_w = LGPU_PARAM_TES_IMG_TABLE_BASE_W,
      .first_handle_w = LGPU_PARAM_TES_FIRST_HANDLE_W,
      .first_count_w = LGPU_PARAM_TES_FIRST_COUNT_W,
      .ext_handle_w = LGPU_PARAM_TES_EXT_HANDLE_W,
      .ext_count_w = LGPU_PARAM_TES_EXT_COUNT_W,
   };
   struct lp_lgpu_stage_publish pub;
   if (!lp_lgpu_stage_publish_params(prog, resources, params, &tes_words,
                                     lr, "TES", &pub)) {
      free(pub.heap_copy);
      free(pub.rt_copy);
      return lp_lgpu_tes_fallback(resources, prog, inputs, io, prim_id,
                                  num_tess_coord, tess_coord_x,
                                  tess_coord_y, tess_outer, tess_inner,
                                  patch_vertices_in, view_id);
   }

   /* Repack the patch input array into translator slot space:
    * claimed slots copy through the install map, unclaimed slots
    * zero (native reads them only through declared vars). The
    * array is shared by every lane and every batch of this
    * patch. */
   /* Flat [32][in_slots][4]: the vertex stride is the declared
    * slot count, exactly the stride the translator emitted. */
   static __thread float patch_in[32 * LP_LGPU_TES_MAX_SLOTS][4];
   const unsigned in_slots = prog->nr_input_slots;
   memset(patch_in, 0,
          32 * (size_t)(in_slots ? in_slots : 1) * 4 * sizeof(float));
   for (unsigned v = 0; v < 32; v++)
      for (unsigned s = 0; s < in_slots; s++)
         if (prog->tes_in_map[s] >= 0)
            memcpy(patch_in[v * in_slots + s],
                   inputs[v][prog->tes_in_map[s]],
                   4 * sizeof(float));

   const uint32_t params_gpu =
      lp_lgpu_launch_add(lr, params, sizeof(params));
   const uint32_t stack_gpu = lp_lgpu_launch_add(
      lr, stack, LP_LGPU_WARP_WIDTH * stack_per_lane);
   const uint32_t patch_gpu = lp_lgpu_launch_add(
      lr, patch_in,
      32 * (size_t)(in_slots ? in_slots : 1) * 4 * sizeof(float));
   if (!params_gpu || !stack_gpu || !patch_gpu) {
      free(pub.heap_copy);
      free(pub.rt_copy);
      return lp_lgpu_tes_fallback(resources, prog, inputs, io, prim_id,
                                  num_tess_coord, tess_coord_x,
                                  tess_coord_y, tess_outer, tess_inner,
                                  patch_vertices_in, view_id);
   }
   /* Overflow floor, before any batch executes (diverged-79):
    * a registry grown past the launch table by earlier work
    * in the process routes the whole patch through the
    * accounted native fallback, as TCS/GS already do, never
    * zero output silently. */
   lp_lgpu_launch_add_all(lr);
   if (lr->overflow) {
      free(pub.heap_copy);
      free(pub.rt_copy);
      return lp_lgpu_tes_fallback(resources, prog, inputs, io, prim_id,
                                  num_tess_coord, tess_coord_x,
                                  tess_coord_y, tess_outer, tess_inner,
                                  patch_vertices_in, view_id);
   }

   static __thread float outs[LP_LGPU_WARP_WIDTH][LP_LGPU_TES_MAX_SLOTS][4];
   const unsigned stride = lp_lgpu_tes_vertex_stride(prog);

   for (unsigned base = 0; base < num_tess_coord;
        base += LP_LGPU_WARP_WIDTH) {
      const unsigned n = num_tess_coord - base < LP_LGPU_WARP_WIDTH
                            ? num_tess_coord - base
                            : LP_LGPU_WARP_WIDTH;
      memset(outs, 0, sizeof(outs));
      const uint32_t outs_gpu =
         lp_lgpu_launch_add(lr, outs, sizeof(outs));
      if (!outs_gpu) {
         /* Accounted whole-patch fallback, never silent zero
          * output; a native rerun overwrites io in full. */
         free(pub.heap_copy);
         free(pub.rt_copy);
         return lp_lgpu_tes_fallback(resources, prog, inputs, io,
                                     prim_id, num_tess_coord,
                                     tess_coord_x, tess_coord_y,
                                     tess_outer, tess_inner,
                                     patch_vertices_in, view_id);
      }
      lp_lgpu_launch_add_all(lr);
      if (lr->overflow) {
         free(pub.heap_copy);
         free(pub.rt_copy);
         return lp_lgpu_tes_fallback(resources, prog, inputs, io,
                                     prim_id, num_tess_coord,
                                     tess_coord_x, tess_coord_y,
                                     tess_outer, tess_inner,
                                     patch_vertices_in, view_id);
      }

      struct lp_lgpu_tes_csr csr;
      csr.prim_id = prim_id;
      csr.patch_vertices_in = patch_vertices_in;
      csr.view_index = view_id;
      struct lp_lgpu_warp_state w;
      memset(&w, 0, sizeof(w));
      for (unsigned i = 0; i < n; i++) {
         const float u = tess_coord_x[base + i];
         const float v = tess_coord_y[base + i];
         csr.tess_coord[i][0] = u;
         csr.tess_coord[i][1] = v;
         /* Native generate_tes: z = 1-u-v for triangle domains
          * (in that operation order), else 0. */
         csr.tess_coord[i][2] = prog->tes_prim_triangles
                                   ? 1.0f - u - v : 0.0f;
         w.x[i][10] = params_gpu; /* a0 */
         w.x[i][11] = patch_gpu;  /* a1 */
         w.x[i][12] = outs_gpu +
                      (uint32_t)i * LP_LGPU_TES_MAX_SLOTS * 4 * 4; /* a2 */
         w.x[i][13] = 16;         /* a3: output slot stride */
         w.x[i][2] = stack_gpu +
                     (uint32_t)(i + 1) * (uint32_t)stack_per_lane; /* sp */
      }
      w.initial_mask = n == LP_LGPU_WARP_WIDTH
                          ? 0xFFFFFFFFu : ((1u << n) - 1);
      w.csr_read = lp_lgpu_tes_csr_read;
      w.csr_opaque = &csr;
      w.atomic_op = lp_lgpu_host_atomic;
      w.atomic_opaque = NULL;
      w.regions = lr->e;
      w.nr_regions = lr->n;
      w.region_cache = -1;
      w.stack_gpu_base = stack_gpu;
      w.stack_stride = (uint32_t)stack_per_lane;
      w.stack_lanes = LP_LGPU_WARP_WIDTH;
      w.local_stack_addr = stack_gpu;
      w.local_stack_host = stack;
      w.local_stack_size =
         (uint32_t)(LP_LGPU_WARP_WIDTH * stack_per_lane);
      if (prog->uses_textures) {
         w.tex_op = lp_lgpu_tex_op;
         w.tex_opaque = pub.tex_ctx;
         w.tex_img_table = pub.img_table;
         w.tex_img_table_bytes =
            pub.tex_ctx->nr_img_entries * LGPU_IMG_DESC_SIZE;
         w.tex_samp_table = pub.samp_table;
         w.tex_samp_table_bytes =
            pub.tex_ctx->nr_samp_entries * LGPU_SAMP_DESC_SIZE;
      }

      if (lp_lgpu_warp_run(&w, prog->words, prog->n_words) != 0) {
         if (w.fault_access)
            fprintf(stderr, "lp_lgpu: TES memory fault at pc=%u: %s at "
                    "GPU 0x%08x\n", w.fault_pc,
                    w.fault_access == LP_LGPU_FAULT_LOAD ? "load" :
                    w.fault_access == LP_LGPU_FAULT_STORE ? "store" : "amo",
                    w.fault_addr);
         else
            fprintf(stderr, "lp_lgpu: TES interpreter fault at pc=%u "
                    "word=0x%08x\n", w.fault_pc, w.fault_word);
         lp_lgpu_tes_zero_output(
            prog,
            (struct vertex_header *)((uint8_t *)io +
                                     (size_t)base * stride),
            n);
         continue;
      }

      for (unsigned i = 0; i < n; i++) {
         struct vertex_header *vh = (struct vertex_header *)
            ((uint8_t *)io + (size_t)(base + i) * stride);
         memset(vh, 0, stride);
         vh->clipmask = 0;      /* native TES writes clipmask 0 */
         vh->edgeflag = 1;
         vh->vertex_id = 0xFFFF;
         for (unsigned s = 0; s < prog->nr_output_slots; s++) {
            const int draw_slot = prog->tes_out_map[s];
            if (draw_slot < 0 ||
                (unsigned)draw_slot >= prog->tes_num_draw_outputs)
               continue;
            memcpy(vh->data[draw_slot], outs[i][s],
                   4 * sizeof(float));
         }
         if (prog->tes_clamp_color) {
            for (unsigned s = 0; s < prog->tes_num_draw_outputs &&
                                 s < LP_LGPU_TES_MAX_SLOTS; s++) {
               if (!(prog->tes_color_mask & (1ull << s)))
                  continue;
               for (unsigned c = 0; c < 4; c++) {
                  float f = vh->data[s][c];
                  /* lp_build_clamp: min(max(f, 0), 1) with the
                   * native NaN behavior of fminf/fmaxf. */
                  vh->data[s][c] = fminf(fmaxf(f, 0.0f), 1.0f);
               }
            }
         }
         if (prog->tes_primid_slot >= 0 &&
             (unsigned)prog->tes_primid_slot <
                prog->tes_num_draw_outputs) {
            uint32_t *d = (uint32_t *)vh->data[prog->tes_primid_slot];
            d[0] = d[1] = d[2] = d[3] = prim_id;
         }
      }
   }
   free(pub.heap_copy);
   free(pub.rt_copy);
   return 0;
}

/* ------------------------------------------------------------------ */
/* TCS install gate (stage execution landing 2).                      */
/* ------------------------------------------------------------------ */

/* Native TCS array widths (draw_tess.h): inputs
 * [32][NUM_TCS_INPUTS=48][4], outputs
 * [32][PIPE_MAX_SHADER_INPUTS=80][4]. The translator slot cap
 * is 64, so inputs gate at the native width and outputs at
 * the translator cap. */
#define LP_LGPU_TCS_MAX_INPUT_SLOTS 48
#define LP_LGPU_TCS_MAX_OUTPUT_SLOTS 64
#define LP_LGPU_TCS_SLM_SIZE (64 * 1024)

static bool
tcs_gate_refuse(const char *reason)
{
   lp_lgpu_gate_refused("TCS", reason);
   return false;
}

static bool
tcs_io_var_ok(const struct nir_shader *nir, nir_variable *var,
              bool is_input)
{
   /* Compact IO is admitted at TCS (unlike TES): the
    * tessellation levels are a compact float[4] patch output
    * in essentially every TCS, and the translator's
    * channel-linear patch addressing carries compact elements
    * and dynamic io offsets as address arithmetic. */
   const struct glsl_type *type = var->type;
   if (nir_is_arrayed_io(var, nir->info.stage))
      type = glsl_get_array_element(type);
   const unsigned slots = nir_variable_count_slots(var, type);
   const unsigned cap = is_input ? LP_LGPU_TCS_MAX_INPUT_SLOTS
                                 : LP_LGPU_TCS_MAX_OUTPUT_SLOTS;
   if (var->data.driver_location + slots > cap) {
      lp_lgpu_gate_refused("TCS", "io-slot-cap");
      return false;
   }
   if (!patch_io_type_ok(type)) {
      lp_lgpu_gate_refused("TCS", "io-width");
      return false;
   }
   return true;
}

bool
lp_lgpu_tcs_variant_supported(const struct nir_shader *nir,
                              const struct tgsi_shader_info *info,
                              unsigned vertices_out)
{
   if (!nir || !info)
      return tcs_gate_refuse("no-nir");
   if (vertices_out == 0 || vertices_out > 32)
      return tcs_gate_refuse("vertices-out");
   if (info->num_inputs > LP_LGPU_TCS_MAX_INPUT_SLOTS ||
       info->num_outputs > PIPE_MAX_SHADER_INPUTS)
      return tcs_gate_refuse("io-slot-cap");
   if (nir->info.shared_size > LP_LGPU_TCS_SLM_SIZE)
      return tcs_gate_refuse("shared-size");
   nir_foreach_shader_in_variable(var, nir) {
      if (!tcs_io_var_ok(nir, var, true))
         return false;
   }
   nir_foreach_shader_out_variable(var, nir) {
      if (!tcs_io_var_ok(nir, var, false))
         return false;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return tcs_gate_refuse("no-entrypoint");
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            nir_variable *var =
               nir_deref_instr_get_variable(deref);
            if (var && (var->data.mode == nir_var_shader_in ||
                        var->data.mode == nir_var_shader_out) &&
                deref->deref_type == nir_deref_type_cast)
               return tcs_gate_refuse("io-deref-cast");
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
         switch (ii->intrinsic) {
         /* Shapes the translator declines at TCS. Subgroup
          * collectives: native TCS SoA grouping is chunks of
          * vector_length=4 invocations, not the ISA 8-lane
          * subgroup. Derivatives are a fragment concept.
          * Ray query, demote and interlock do not exist here.
          * Tess-coord is a TES value; the tess-level system
          * values name the draw defaults, which the TCS jit
          * signature does not carry (the levels themselves are
          * patch output slots, admitted). Workgroup/vertex/
          * draw/sample system values are not served by the
          * TCS shim. Shared memory and barrier (any scope)
          * are admitted: one warp is the whole patch.
          * Refusing these at the gate keeps them native with
          * a census line instead of a counted decline in a
          * strict group. */
         case nir_intrinsic_load_subgroup_invocation:
         case nir_intrinsic_load_subgroup_size:
         case nir_intrinsic_load_subgroup_id:
         case nir_intrinsic_load_num_subgroups:
         case nir_intrinsic_elect:
         case nir_intrinsic_ballot:
         case nir_intrinsic_shuffle:
         case nir_intrinsic_shuffle_down:
         case nir_intrinsic_shuffle_up:
         case nir_intrinsic_shuffle_xor:
         case nir_intrinsic_read_invocation:
         case nir_intrinsic_read_first_invocation:
         case nir_intrinsic_reduce:
         case nir_intrinsic_inclusive_scan:
         case nir_intrinsic_exclusive_scan:
         case nir_intrinsic_vote_all:
         case nir_intrinsic_vote_any:
         case nir_intrinsic_vote_ieq:
         case nir_intrinsic_vote_feq:
            return tcs_gate_refuse("subgroup");
         case nir_intrinsic_ddx:
         case nir_intrinsic_ddx_coarse:
         case nir_intrinsic_ddx_fine:
         case nir_intrinsic_ddy:
         case nir_intrinsic_ddy_coarse:
         case nir_intrinsic_ddy_fine:
            return tcs_gate_refuse("derivative");
         case nir_intrinsic_rq_initialize:
         case nir_intrinsic_rq_proceed:
         case nir_intrinsic_rq_load:
            return tcs_gate_refuse("ray-query");
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_begin_invocation_interlock:
         case nir_intrinsic_end_invocation_interlock:
            return tcs_gate_refuse("demote-interlock");
         case nir_intrinsic_interp_deref_at_centroid:
         case nir_intrinsic_interp_deref_at_sample:
         case nir_intrinsic_interp_deref_at_offset:
            return tcs_gate_refuse("interp");
         case nir_intrinsic_load_tess_coord:
         case nir_intrinsic_load_tess_coord_xy:
         case nir_intrinsic_load_tess_level_outer:
         case nir_intrinsic_load_tess_level_inner:
         case nir_intrinsic_load_tess_level_outer_default:
         case nir_intrinsic_load_tess_level_inner_default:
            return tcs_gate_refuse("tess-level-sysval");
         case nir_intrinsic_load_workgroup_id:
         case nir_intrinsic_load_local_invocation_id:
         case nir_intrinsic_load_local_invocation_index:
         case nir_intrinsic_load_global_invocation_id:
         case nir_intrinsic_load_num_workgroups:
         case nir_intrinsic_load_workgroup_size:
         case nir_intrinsic_load_vertex_id:
         case nir_intrinsic_load_draw_id:
         case nir_intrinsic_load_first_vertex:
         case nir_intrinsic_load_front_face:
         case nir_intrinsic_load_helper_invocation:
         case nir_intrinsic_load_sample_id:
         case nir_intrinsic_load_sample_mask_in:
         case nir_intrinsic_load_sample_pos:
            return tcs_gate_refuse("sysval");
         case nir_intrinsic_emit_vertex:
         case nir_intrinsic_end_primitive:
         case nir_intrinsic_set_vertex_and_primitive_count:
         case nir_intrinsic_launch_mesh_workgroups:
            return tcs_gate_refuse("stage-intrinsic");
         default:
            break;
         }
      }
   }
   return true;
}

/* ------------------------------------------------------------------ */
/* TCS install facts.                                                 */
/* ------------------------------------------------------------------ */

void
lp_lgpu_tcs_set_install_facts(void *prog_ptr,
                              const struct nir_shader *nir,
                              const struct tgsi_shader_info *info,
                              unsigned vertices_out)
{
   struct lp_lgpu_program *prog = prog_ptr;
   (void)info;
   /* Translator slot -> draw slot maps, identity as at TES:
    * the native codegen indexes the input and output arrays
    * by NIR driver_location against arrays filled in
    * tgsi-info slot order (draw_tess.c / lp_bld_nir_soa.c).
    * The maps record exactly the claimed slots; unclaimed
    * input slots repack as zero and unclaimed output slots
    * keep their native (stale) contents. */
   nir_foreach_shader_in_variable(var, nir) {
      const struct glsl_type *type = var->type;
      if (nir_is_arrayed_io(var, nir->info.stage))
         type = glsl_get_array_element(type);
      const unsigned slots = nir_variable_count_slots(var, type);
      for (unsigned k = 0; k < slots; k++) {
         const unsigned s = var->data.driver_location + k;
         if (s < LP_LGPU_TCS_MAX_INPUT_SLOTS)
            prog->tcs_in_map[s] = (int)s;
      }
   }
   nir_foreach_shader_out_variable(var, nir) {
      const struct glsl_type *type = var->type;
      if (nir_is_arrayed_io(var, nir->info.stage))
         type = glsl_get_array_element(type);
      const unsigned slots = nir_variable_count_slots(var, type);
      for (unsigned k = 0; k < slots; k++) {
         const unsigned s = var->data.driver_location + k;
         if (s < LP_LGPU_TCS_MAX_OUTPUT_SLOTS)
            prog->tcs_out_map[s] = (int)s;
      }
   }
   prog->tcs_vertices_out = vertices_out;
}

/* ------------------------------------------------------------------ */
/* TCS jit func.                                                      */
/* ------------------------------------------------------------------ */

/* TCS execution: one warp per patch, lanes are the patch
 * invocations (vertices_out of them, at most 32). Marshaling
 * follows the ISA section 9 TCS ABI:
 *   a0 = param block pointer (484-word CS/VS layout under the
 *        TCS constants)
 *   a1 = repacked patch input array [32][declared_slots][4]
 *        f32, translator slot space, shared by all lanes
 *   a2 = shared output array [32][declared_slots][4] f32,
 *        translator slot space (patch outputs at row 0)
 *   a3 = output slot stride in bytes (16)
 * Barrier: the warp is the whole patch, so bar.wg arrival is
 * trivially complete in the single-warp run and every
 * pre-barrier store (shared memory, output array, SSBO) is
 * visible by construction -- lockstep execution on one host
 * thread, where native uses coroutines over SoA chunks to
 * the same end. Shared memory is a per-patch SLM buffer,
 * zeroed when the shader declares any.
 * Scatter writes the claimed output slots for the
 * vertices_out rows back through the install map; unclaimed
 * slots and rows past vertices_out keep their native
 * contents, and a claimed slot no invocation wrote scatters
 * as zero (the array is zero-initialized per patch) where
 * native would expose the previous patch's stale value. */

#define LP_LGPU_TCS_STACK_FLOOR 2048

struct lp_lgpu_tcs_csr {
   uint32_t prim_id;
   uint32_t patch_vertices_in;
   uint32_t view_index;
   uint32_t vertices_out;
};

static bool
lp_lgpu_tcs_csr_read(void *opaque, unsigned lane, uint32_t csr,
                     uint64_t *value)
{
   struct lp_lgpu_tcs_csr *c = opaque;
   switch (csr) {
   case LGPU_CSR_LANEID: *value = lane; return true;
   case LGPU_CSR_PRIMID: *value = c->prim_id; return true;
   case LGPU_CSR_PATCHVERTICESIN:
      *value = c->patch_vertices_in; return true;
   case LGPU_CSR_VIEWINDEX: *value = c->view_index; return true;
   /* Native generate_tcs leaves instance/base-instance at
    * zero (no such system values at TCS); serve the same. */
   case LGPU_CSR_INSTANCEID: *value = 0; return true;
   case LGPU_CSR_BASEINSTANCE: *value = 0; return true;
   case LGPU_CSR_WARPWIDTH: *value = LP_LGPU_WARP_WIDTH; return true;
   case LGPU_CSR_STAGE: *value = LGPU_STAGE_TCS; return true;
   case LGPU_CSR_SLMSIZE: *value = LP_LGPU_TCS_SLM_SIZE; return true;
   case LGPU_CSR_CLOCK_LO:
      *value = (uint32_t)os_time_get_nano(); return true;
   case LGPU_CSR_CLOCK_HI: *value = os_time_get_nano() >> 32; return true;
   /* Defensive workgroup identity (the gate refuses those
    * system values; the translator backstop declines them):
    * the patch as a one-warp workgroup of vertices_out. */
   case LGPU_CSR_TID_X: *value = lane; return true;
   case LGPU_CSR_WGSIZE_X: *value = c->vertices_out; return true;
   case LGPU_CSR_WGSIZE_Y:
   case LGPU_CSR_WGSIZE_Z:
   case LGPU_CSR_GRIDSIZE_X:
   case LGPU_CSR_GRIDSIZE_Y:
   case LGPU_CSR_GRIDSIZE_Z: *value = 1; return true;
   default:
      if (csr >= 0x8C0 && csr <= 0x8CF) {
         *value = 0;
         return true;
      }
      return false;
   }
}

static void
lp_lgpu_tcs_zero_output(const struct lp_lgpu_program *prog,
                        float outputs[32][PIPE_MAX_SHADER_INPUTS][4])
{
   if (!prog) {
      memset(outputs, 0,
             32 * PIPE_MAX_SHADER_INPUTS * 4 * sizeof(float));
      return;
   }
   for (unsigned v = 0; v < prog->tcs_vertices_out && v < 32; v++)
      for (unsigned s = 0; s < prog->nr_output_slots; s++)
         if (prog->tcs_out_map[s] >= 0)
            memset(outputs[v][prog->tcs_out_map[s]], 0,
                   4 * sizeof(float));
}

/* Pre-execution refusal fallback, mirroring TES: native only
 * when defect-8-safe, else zero output (zero tessellation
 * levels cull the patch in the host tessellator); accounted
 * once. */
static int
lp_lgpu_tcs_fallback(const struct lp_jit_resources *resources,
                     const struct lp_lgpu_program *prog,
                     float inputs[32][48][4],
                     float outputs[32][PIPE_MAX_SHADER_INPUTS][4],
                     unsigned prim_id, unsigned patch_vertices_in,
                     unsigned view_id)
{
   lp_lgpu_stage_publish_declined(
      (struct lp_lgpu_program *)prog, "TCS");
   if (lp_lgpu_stage_native_fallback_safe(prog))
      return ((draw_tcs_jit_func)prog->native_jit)(
         resources, inputs, outputs, prim_id, patch_vertices_in,
         view_id);
   lp_lgpu_tcs_zero_output(prog, outputs);
   return 0;
}

static _Thread_local const struct lp_lgpu_program *lp_lgpu_tcs_prog;

void
lp_lgpu_tcs_prepare(const void *prog)
{
   lp_lgpu_tcs_prog = prog;
}

int
lp_lgpu_tcs_jit_func(const struct lp_jit_resources *resources,
                     float inputs[32][48][4],
                     float outputs[32][PIPE_MAX_SHADER_INPUTS][4],
                     unsigned prim_id,
                     unsigned patch_vertices_in,
                     unsigned view_id)
{
   const struct lp_lgpu_program *prog = lp_lgpu_tcs_prog;
   if (!prog || prog->frame_size > LP_LGPU_VS_FRAME_MAX ||
       prog->nr_input_slots > LP_LGPU_TCS_MAX_INPUT_SLOTS ||
       prog->nr_output_slots > LP_LGPU_TCS_MAX_OUTPUT_SLOTS ||
       prog->tcs_vertices_out == 0 || prog->tcs_vertices_out > 32)
      return lp_lgpu_tcs_fallback(resources, prog, inputs, outputs,
                                  prim_id, patch_vertices_in,
                                  view_id);
   const unsigned vertices_out = prog->tcs_vertices_out;

   const size_t stack_per_lane =
      prog->frame_size > LP_LGPU_TCS_STACK_FLOOR
         ? (size_t)((prog->frame_size + 15) & ~(size_t)15)
         : (size_t)LP_LGPU_TCS_STACK_FLOOR;
   uint8_t *stack = lp_lgpu_stage_stack_arena(stack_per_lane,
                                              LP_LGPU_TCS_STACK_FLOOR,
                                              LP_LGPU_WARP_WIDTH);
   if (!stack) {
      fprintf(stderr, "lp_lgpu: TCS stack arena allocation failed\n");
      return lp_lgpu_tcs_fallback(resources, prog, inputs, outputs,
                                  prim_id, patch_vertices_in,
                                  view_id);
   }

   uint32_t params[LGPU_PARAM_TCS_WORDS];
   memset(params, 0, sizeof(params));

   struct lp_lgpu_launch_regions *lr = lp_lgpu_launch_begin();
   static const struct lp_lgpu_stage_param_words tcs_words = {
      .ssbo_base_w = LGPU_PARAM_TCS_SSBO_BASE_W,
      .ssbo_size_w = LGPU_PARAM_TCS_SSBO_SIZE_W,
      .const_base_w = LGPU_PARAM_TCS_CONST_BASE_W,
      .const_size_w = LGPU_PARAM_TCS_CONST_SIZE_W,
      .img_table_base_w = LGPU_PARAM_TCS_IMG_TABLE_BASE_W,
      .first_handle_w = LGPU_PARAM_TCS_FIRST_HANDLE_W,
      .first_count_w = LGPU_PARAM_TCS_FIRST_COUNT_W,
      .ext_handle_w = LGPU_PARAM_TCS_EXT_HANDLE_W,
      .ext_count_w = LGPU_PARAM_TCS_EXT_COUNT_W,
   };
   struct lp_lgpu_stage_publish pub;
   if (!lp_lgpu_stage_publish_params(prog, resources, params, &tcs_words,
                                     lr, "TCS", &pub)) {
      free(pub.heap_copy);
      free(pub.rt_copy);
      return lp_lgpu_tcs_fallback(resources, prog, inputs, outputs,
                                  prim_id, patch_vertices_in,
                                  view_id);
   }

   /* Repack the patch input array into translator slot space:
    * claimed slots copy through the install map, unclaimed
    * slots zero. Flat [32][in_slots][4]: the vertex stride is
    * the declared slot count, exactly the stride the
    * translator emitted. */
   static __thread float patch_in[32 * LP_LGPU_TCS_MAX_INPUT_SLOTS][4];
   const unsigned in_slots = prog->nr_input_slots;
   memset(patch_in, 0,
          32 * (size_t)(in_slots ? in_slots : 1) * 4 * sizeof(float));
   for (unsigned v = 0; v < 32; v++)
      for (unsigned s = 0; s < in_slots; s++)
         if (prog->tcs_in_map[s] >= 0)
            memcpy(patch_in[v * in_slots + s],
                   inputs[v][prog->tcs_in_map[s]],
                   4 * sizeof(float));

   static __thread float outs[32 * LP_LGPU_TCS_MAX_OUTPUT_SLOTS][4];
   const unsigned out_slots = prog->nr_output_slots;
   memset(outs, 0,
          32 * (size_t)(out_slots ? out_slots : 1) * 4 * sizeof(float));

   const uint32_t params_gpu =
      lp_lgpu_launch_add(lr, params, sizeof(params));
   const uint32_t stack_gpu = lp_lgpu_launch_add(
      lr, stack, LP_LGPU_WARP_WIDTH * stack_per_lane);
   const uint32_t patch_gpu = lp_lgpu_launch_add(
      lr, patch_in,
      32 * (size_t)(in_slots ? in_slots : 1) * 4 * sizeof(float));
   const uint32_t outs_gpu = lp_lgpu_launch_add(
      lr, outs,
      32 * (size_t)(out_slots ? out_slots : 1) * 4 * sizeof(float));
   if (!params_gpu || !stack_gpu || !patch_gpu || !outs_gpu) {
      free(pub.heap_copy);
      free(pub.rt_copy);
      return lp_lgpu_tcs_fallback(resources, prog, inputs, outputs,
                                  prim_id, patch_vertices_in,
                                  view_id);
   }
   lp_lgpu_launch_add_all(lr);
   if (lr->overflow) {
      free(pub.heap_copy);
      free(pub.rt_copy);
      return lp_lgpu_tcs_fallback(resources, prog, inputs, outputs,
                                  prim_id, patch_vertices_in,
                                  view_id);
   }

   /* Shared memory: one SLM buffer per patch. Zeroed in full
    * when the shader declares any (the declared size can
    * understate the frontend layout, the CS shim's morton-sort
    * lesson); a shader declaring none gets no buffer and a
    * shared access faults instead of reading stale data. */
   static __thread uint8_t *tls_slm;
   uint8_t *slm = NULL;
   if (prog->tcs_shared_size) {
      if (!tls_slm)
         tls_slm = malloc(LP_LGPU_TCS_SLM_SIZE);
      slm = tls_slm;
      if (slm)
         memset(slm, 0, LP_LGPU_TCS_SLM_SIZE);
   }

   struct lp_lgpu_tcs_csr csr;
   csr.prim_id = prim_id;
   csr.patch_vertices_in = patch_vertices_in;
   csr.view_index = view_id;
   csr.vertices_out = vertices_out;
   struct lp_lgpu_warp_state w;
   memset(&w, 0, sizeof(w));
   for (unsigned i = 0; i < vertices_out; i++) {
      w.x[i][10] = params_gpu; /* a0 */
      w.x[i][11] = patch_gpu;  /* a1 */
      w.x[i][12] = outs_gpu;   /* a2: shared output array base */
      w.x[i][13] = 16;         /* a3: output slot stride */
      w.x[i][2] = stack_gpu +
                  (uint32_t)(i + 1) * (uint32_t)stack_per_lane; /* sp */
   }
   w.initial_mask = vertices_out == LP_LGPU_WARP_WIDTH
                       ? 0xFFFFFFFFu : ((1u << vertices_out) - 1);
   w.csr_read = lp_lgpu_tcs_csr_read;
   w.csr_opaque = &csr;
   w.atomic_op = lp_lgpu_host_atomic;
   w.atomic_opaque = NULL;
   w.regions = lr->e;
   w.nr_regions = lr->n;
   w.region_cache = -1;
   w.stack_gpu_base = stack_gpu;
   w.stack_stride = (uint32_t)stack_per_lane;
   w.stack_lanes = LP_LGPU_WARP_WIDTH;
   w.local_stack_addr = stack_gpu;
   w.local_stack_host = stack;
   w.local_stack_size =
      (uint32_t)(LP_LGPU_WARP_WIDTH * stack_per_lane);
   w.slm = slm;
   w.slm_size = slm ? LP_LGPU_TCS_SLM_SIZE : 0;
   if (prog->uses_textures) {
      w.tex_op = lp_lgpu_tex_op;
      w.tex_opaque = pub.tex_ctx;
      w.tex_img_table = pub.img_table;
      w.tex_img_table_bytes =
         pub.tex_ctx->nr_img_entries * LGPU_IMG_DESC_SIZE;
      w.tex_samp_table = pub.samp_table;
      w.tex_samp_table_bytes =
         pub.tex_ctx->nr_samp_entries * LGPU_SAMP_DESC_SIZE;
   }

   if (lp_lgpu_warp_run(&w, prog->words, prog->n_words) != 0) {
      if (w.fault_access)
         fprintf(stderr, "lp_lgpu: TCS memory fault at pc=%u: %s at "
                 "GPU 0x%08x\n", w.fault_pc,
                 w.fault_access == LP_LGPU_FAULT_LOAD ? "load" :
                 w.fault_access == LP_LGPU_FAULT_STORE ? "store" : "amo",
                 w.fault_addr);
      else
         fprintf(stderr, "lp_lgpu: TCS interpreter fault at pc=%u "
                 "word=0x%08x\n", w.fault_pc, w.fault_word);
      lp_lgpu_tcs_zero_output(prog, outputs);
      free(pub.heap_copy);
      free(pub.rt_copy);
      return 0;
   }

   for (unsigned v = 0; v < vertices_out; v++)
      for (unsigned s = 0; s < out_slots; s++) {
         const int draw_slot = prog->tcs_out_map[s];
         if (draw_slot < 0 ||
             draw_slot >= PIPE_MAX_SHADER_INPUTS)
            continue;
         memcpy(outputs[v][draw_slot], outs[v * out_slots + s],
                4 * sizeof(float));
      }
   free(pub.heap_copy);
   free(pub.rt_copy);
   return 0;
}

/* ------------------------------------------------------------------ */
/* GS install gate (stage execution landing 3).                       */
/* ------------------------------------------------------------------ */

/* Native GS array widths (draw_gs.h): inputs SoA
 * [6][PIPE_MAX_SHADER_INPUTS=80][4][4], per-stream vertex_header
 * output regions of primitive_boundary = max_output_vertices + 1
 * headers per input primitive. The translator slot cap is 64.
 * The emit log is [4 streams][boundary][out_slots][4] f32 per
 * lane; the max-output cap bounds its retained size (at the cap
 * and 64 output slots, 4 lanes x 4 streams x 1025 x 1 KiB). */
#define LP_LGPU_GS_MAX_SLOTS 64
#define LP_LGPU_GS_MAX_OUTPUT_VERTICES 1024
#define LP_LGPU_GS_LANES 4

static bool
gs_gate_refuse(const char *reason)
{
   lp_lgpu_gate_refused("GS", reason);
   return false;
}

static bool
gs_io_var_ok(const struct nir_shader *nir, nir_variable *var,
             bool is_input)
{
   /* Compact IO is admitted at GS (as at TCS): the translator's
    * channel-linear per-vertex/record addressing carries compact
    * elements and dynamic io offsets as address arithmetic. */
   const struct glsl_type *type = var->type;
   if (is_input && nir_is_arrayed_io(var, nir->info.stage))
      type = glsl_get_array_element(type);
   const unsigned slots = nir_variable_count_slots(var, type);
   if (var->data.driver_location + slots > LP_LGPU_GS_MAX_SLOTS) {
      lp_lgpu_gate_refused("GS", "io-slot-cap");
      return false;
   }
   if (!patch_io_type_ok(type)) {
      lp_lgpu_gate_refused("GS", "io-width");
      return false;
   }
   return true;
}

bool
lp_lgpu_gs_variant_supported(const struct draw_gs_llvm_variant_key *key,
                             const struct nir_shader *nir,
                             const struct tgsi_shader_info *info,
                             unsigned max_output_vertices,
                             unsigned num_vertex_streams,
                             unsigned vector_length)
{
   if (!key || !nir || !info)
      return gs_gate_refuse("no-nir");
   if (vector_length != LP_LGPU_GS_LANES)
      return gs_gate_refuse("vector-length");
   if (max_output_vertices == 0 ||
       max_output_vertices > LP_LGPU_GS_MAX_OUTPUT_VERTICES ||
       nir->info.gs.vertices_out > max_output_vertices)
      return gs_gate_refuse("max-output-vertices");
   /* Zero streams is the emit-nothing GS (active_stream_mask
    * 0): admitted, its side effects still execute on the sim
    * and every emit/end-primitive is a no-op by the stream
    * check, exactly as native. */
   if (num_vertex_streams > LP_LGPU_GS_MAX_STREAMS)
      return gs_gate_refuse("vertex-streams");
   if (info->num_inputs > PIPE_MAX_SHADER_INPUTS ||
       info->num_outputs > PIPE_MAX_SHADER_INPUTS ||
       key->num_outputs > PIPE_MAX_SHADER_INPUTS + 16)
      return gs_gate_refuse("io-slot-cap");
   if (nir->info.shared_size)
      return gs_gate_refuse("shared-memory");
   nir_foreach_shader_in_variable(var, nir) {
      if (!gs_io_var_ok(nir, var, true))
         return false;
   }
   nir_foreach_shader_out_variable(var, nir) {
      if (!gs_io_var_ok(nir, var, false))
         return false;
   }
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared) {
      (void)var;
      return gs_gate_refuse("shared-memory");
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return gs_gate_refuse("no-entrypoint");
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            nir_variable *var =
               nir_deref_instr_get_variable(deref);
            if (var && (var->data.mode == nir_var_shader_in ||
                        var->data.mode == nir_var_shader_out) &&
                deref->deref_type == nir_deref_type_cast)
               return gs_gate_refuse("io-deref-cast");
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
         switch (ii->intrinsic) {
         /* Shapes the translator declines at GS. Subgroup
          * collectives: native GS SoA grouping is chunks of
          * vector_length=4 primitives, not the ISA 8-lane
          * subgroup. Derivatives are a fragment concept. Ray
          * query, demote and interlock are FS-only in the
          * translator subset. Shared memory does not exist at
          * GS. Tessellation system values and workgroup/vertex/
          * draw/sample system values are not served by the GS
          * shim; a plain load_input has no GS carriage (inputs
          * are per-vertex). Emit/end-primitive, invocation id,
          * primitive id, instance id and view index are
          * admitted. Refusing these at the gate keeps them
          * native with a census line instead of a counted
          * decline in a strict group. */
         case nir_intrinsic_load_subgroup_invocation:
         case nir_intrinsic_load_subgroup_size:
         case nir_intrinsic_load_subgroup_id:
         case nir_intrinsic_load_num_subgroups:
         case nir_intrinsic_elect:
         case nir_intrinsic_ballot:
         case nir_intrinsic_shuffle:
         case nir_intrinsic_shuffle_down:
         case nir_intrinsic_shuffle_up:
         case nir_intrinsic_shuffle_xor:
         case nir_intrinsic_read_invocation:
         case nir_intrinsic_read_first_invocation:
         case nir_intrinsic_reduce:
         case nir_intrinsic_inclusive_scan:
         case nir_intrinsic_exclusive_scan:
         case nir_intrinsic_vote_all:
         case nir_intrinsic_vote_any:
         case nir_intrinsic_vote_ieq:
         case nir_intrinsic_vote_feq:
            return gs_gate_refuse("subgroup");
         case nir_intrinsic_ddx:
         case nir_intrinsic_ddx_coarse:
         case nir_intrinsic_ddx_fine:
         case nir_intrinsic_ddy:
         case nir_intrinsic_ddy_coarse:
         case nir_intrinsic_ddy_fine:
            return gs_gate_refuse("derivative");
         case nir_intrinsic_load_shared:
         case nir_intrinsic_store_shared:
         case nir_intrinsic_shared_atomic:
         case nir_intrinsic_shared_atomic_swap:
            return gs_gate_refuse("shared-memory");
         case nir_intrinsic_rq_initialize:
         case nir_intrinsic_rq_proceed:
         case nir_intrinsic_rq_load:
            return gs_gate_refuse("ray-query");
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_begin_invocation_interlock:
         case nir_intrinsic_end_invocation_interlock:
            return gs_gate_refuse("demote-interlock");
         case nir_intrinsic_interp_deref_at_centroid:
         case nir_intrinsic_interp_deref_at_sample:
         case nir_intrinsic_interp_deref_at_offset:
            return gs_gate_refuse("interp");
         case nir_intrinsic_load_tess_coord:
         case nir_intrinsic_load_tess_coord_xy:
         case nir_intrinsic_load_tess_level_outer:
         case nir_intrinsic_load_tess_level_inner:
         case nir_intrinsic_load_tess_level_outer_default:
         case nir_intrinsic_load_tess_level_inner_default:
         case nir_intrinsic_load_patch_vertices_in:
            return gs_gate_refuse("tess-sysval");
         case nir_intrinsic_load_workgroup_id:
         case nir_intrinsic_load_local_invocation_id:
         case nir_intrinsic_load_local_invocation_index:
         case nir_intrinsic_load_global_invocation_id:
         case nir_intrinsic_load_num_workgroups:
         case nir_intrinsic_load_workgroup_size:
         case nir_intrinsic_load_vertex_id:
         case nir_intrinsic_load_draw_id:
         case nir_intrinsic_load_first_vertex:
         case nir_intrinsic_load_front_face:
         case nir_intrinsic_load_helper_invocation:
         case nir_intrinsic_load_sample_id:
         case nir_intrinsic_load_sample_mask_in:
         case nir_intrinsic_load_sample_pos:
            return gs_gate_refuse("sysval");
         case nir_intrinsic_load_input:
         case nir_intrinsic_load_per_primitive_input:
         case nir_intrinsic_store_per_vertex_output:
         case nir_intrinsic_load_per_vertex_output:
         case nir_intrinsic_set_vertex_and_primitive_count:
         case nir_intrinsic_launch_mesh_workgroups:
            return gs_gate_refuse("stage-intrinsic");
         case nir_intrinsic_emit_vertex:
         case nir_intrinsic_end_primitive:
            if (nir_intrinsic_stream_id(ii) >=
                LP_LGPU_GS_MAX_STREAMS)
               return gs_gate_refuse("stream-id");
            break;
         default:
            break;
         }
      }
   }
   return true;
}

/* ------------------------------------------------------------------ */
/* GS install facts.                                                  */
/* ------------------------------------------------------------------ */

void
lp_lgpu_gs_set_install_facts(void *prog_ptr,
                             const struct draw_gs_llvm_variant_key *key,
                             const struct nir_shader *nir,
                             const struct tgsi_shader_info *info,
                             unsigned primitive_boundary,
                             unsigned max_output_vertices,
                             unsigned num_vertex_streams)
{
   struct lp_lgpu_program *prog = prog_ptr;
   /* Translator slot -> draw slot maps, identity as at TES/TCS:
    * the native codegen indexes the SoA input array and the
    * vertex_header data[] by NIR driver_location against arrays
    * filled in tgsi-info slot order (draw_gs.c /
    * lp_bld_nir_soa.c). The maps record exactly the claimed
    * slots; unclaimed input slots repack as zero and unclaimed
    * output slots scatter as zero where native writes its
    * (zero-initialized) output registers. */
   nir_foreach_shader_in_variable(var, nir) {
      const struct glsl_type *type = var->type;
      if (nir_is_arrayed_io(var, nir->info.stage))
         type = glsl_get_array_element(type);
      const unsigned slots = nir_variable_count_slots(var, type);
      for (unsigned k = 0; k < slots; k++) {
         const unsigned s = var->data.driver_location + k;
         if (s < LP_LGPU_GS_MAX_SLOTS)
            prog->gs_in_map[s] = (int)s;
      }
   }
   nir_foreach_shader_out_variable(var, nir) {
      const struct glsl_type *type = var->type;
      const unsigned slots = nir_variable_count_slots(var, type);
      for (unsigned k = 0; k < slots; k++) {
         const unsigned s = var->data.driver_location + k;
         if (s < LP_LGPU_GS_MAX_SLOTS)
            prog->gs_out_map[s] = (int)s;
      }
   }
   prog->gs_num_draw_outputs = key->num_outputs;
   prog->gs_primitive_boundary = primitive_boundary;
   prog->gs_max_output_vertices = max_output_vertices;
   prog->gs_clamp_vertices = nir->info.gs.vertices_out
                                ? nir->info.gs.vertices_out
                                : max_output_vertices;
   prog->gs_num_vertex_streams = num_vertex_streams;
   prog->gs_clamp_color = key->clamp_vertex_color;
   prog->gs_color_mask = 0;
   for (unsigned i = 0; i < info->num_outputs &&
                         i < LP_LGPU_GS_MAX_SLOTS; i++) {
      if (info->output_semantic_name[i] == TGSI_SEMANTIC_COLOR ||
          info->output_semantic_name[i] == TGSI_SEMANTIC_BCOLOR)
         prog->gs_color_mask |= 1ull << i;
   }
}

/* ------------------------------------------------------------------ */
/* GS jit func.                                                       */
/* ------------------------------------------------------------------ */

/* GS execution: one warp per JIT call, lanes are the input
 * primitives (num_prims <= vector_length 4; the draw code
 * flushes at 4 primitives and runs one call per GS invocation,
 * so instancing is the caller's loop and the invocation id is
 * uniform per call). Marshaling follows the ISA section 9 GS
 * ABI:
 *   a0 = param block pointer (484-word CS/VS layout under the
 *        GS constants)
 *   a1 = per-lane repacked input array [6][declared_slots][4]
 *        f32, translator slot space (adjacency rows included;
 *        rows past the input primitive's vertex count repack
 *        whatever the native SoA array holds, as native reads
 *        them only through declared per-vertex vars)
 *   a2 = per-lane current-vertex output record
 *        [declared_slots][4] f32, zero-initialized per call
 *   a3 = per-lane emit state record (lp_lgpu_nir.h): header,
 *        per-stream counters and the primitive-length log; the
 *        emit log it names is
 *        [4 streams][primitive_boundary][declared_slots][4] f32
 * emit_vertex/end_primitive are translator memory carriage on
 * that state with the native clamp semantics. After the warp,
 * the shim scatters each lane/stream's emit log into the native
 * per-stream vertex_header region at lane*primitive_boundary
 * (clipmask 0, edgeflag 1, vertex_id 0xffff, claimed data slots
 * through the install map, COLOR clamped when the variant key
 * asks -- the native convert_to_aos contract) and fills the
 * native emitted_vertices/emitted_prims/prim_lengths arrays in
 * their native layout, so fetch_outputs, transform feedback
 * and post-GS clipping consume exactly what native produced.
 * The sink slot (boundary - 1 of each lane region) is never
 * scattered: native masked-off emits write a shared sink at
 * boundary - 1 of the whole region, which fetch_outputs never
 * reads (it compacts by the emitted counts). */

#define LP_LGPU_GS_STACK_FLOOR 2048

struct lp_lgpu_gs_csr {
   uint32_t prim_ids[LP_LGPU_GS_LANES];
   uint32_t instance_id;
   uint32_t view_index;
};

static bool
lp_lgpu_gs_csr_read(void *opaque, unsigned lane, uint32_t csr,
                    uint64_t *value)
{
   struct lp_lgpu_gs_csr *c = opaque;
   switch (csr) {
   case LGPU_CSR_LANEID: *value = lane; return true;
   case LGPU_CSR_PRIMID:
      *value = lane < LP_LGPU_GS_LANES ? c->prim_ids[lane] : 0;
      return true;
   case LGPU_CSR_INSTANCEID: *value = c->instance_id; return true;
   /* Native generate_gs leaves base-instance at zero (no such
    * system value at GS); serve the same zero. */
   case LGPU_CSR_BASEINSTANCE: *value = 0; return true;
   case LGPU_CSR_VIEWINDEX: *value = c->view_index; return true;
   case LGPU_CSR_WARPWIDTH: *value = LP_LGPU_WARP_WIDTH; return true;
   case LGPU_CSR_STAGE: *value = LGPU_STAGE_GS; return true;
   case LGPU_CSR_SLMSIZE: *value = 0; return true;
   case LGPU_CSR_CLOCK_LO:
      *value = (uint32_t)os_time_get_nano(); return true;
   case LGPU_CSR_CLOCK_HI: *value = os_time_get_nano() >> 32; return true;
   default:
      if (csr >= 0x8C0 && csr <= 0x8CF) {
         *value = 0;
         return true;
      }
      return false;
   }
}

/* Zero the native emitted counts: fetch_outputs then compacts
 * zero vertices/primitives for this call. */
static void
lp_lgpu_gs_zero_output(const struct lp_lgpu_program *prog,
                       struct draw_gs_jit_context *context)
{
   const unsigned streams = prog ? prog->gs_num_vertex_streams : 0;
   for (unsigned s = 0; s < streams; s++)
      for (unsigned lane = 0; lane < LP_LGPU_GS_LANES; lane++) {
         context->emitted_vertices[s * LP_LGPU_GS_LANES + lane] = 0;
         context->emitted_prims[s * LP_LGPU_GS_LANES + lane] = 0;
      }
}

/* Pre-execution refusal fallback, mirroring TES/TCS: native
 * only when defect-8-safe, else zero emitted counts; accounted
 * once. */
static int
lp_lgpu_gs_fallback(struct draw_gs_jit_context *context,
                    const struct lp_jit_resources *resources,
                    const struct lp_lgpu_program *prog,
                    float inputs[6][PIPE_MAX_SHADER_INPUTS][4][4],
                    struct vertex_header **output,
                    unsigned num_prims, unsigned instance_id,
                    int *prim_ids, unsigned invocation_id,
                    unsigned view_id)
{
   lp_lgpu_stage_publish_declined(
      (struct lp_lgpu_program *)prog, "GS");
   if (lp_lgpu_stage_native_fallback_safe(prog))
      return ((draw_gs_jit_func)prog->native_jit)(
         context, resources, inputs, output, num_prims,
         instance_id, prim_ids, invocation_id, view_id);
   lp_lgpu_gs_zero_output(prog, context);
   return 0;
}

static _Thread_local const struct lp_lgpu_program *lp_lgpu_gs_prog;

void
lp_lgpu_gs_prepare(const void *prog)
{
   lp_lgpu_gs_prog = prog;
}

/* Retained per-thread GS buffers, grown to the high-water mark
 * (the stack-arena pattern): input repack, current-vertex
 * records, state records and emit logs for LP_LGPU_GS_LANES
 * lanes. Replaced buffers are retired, never freed (their GPU
 * region stays registered for the process life). */
static _Thread_local uint8_t *lp_lgpu_gs_buf;
static _Thread_local size_t lp_lgpu_gs_buf_cap;

static uint8_t *
lp_lgpu_gs_buffer(size_t need)
{
   if (lp_lgpu_gs_buf && lp_lgpu_gs_buf_cap >= need)
      return lp_lgpu_gs_buf;
   size_t cap = lp_lgpu_gs_buf_cap ? lp_lgpu_gs_buf_cap : 65536;
   while (cap < need)
      cap *= 2;
   uint8_t *buf = aligned_alloc(16, cap);
   if (!buf)
      return NULL;
   lp_lgpu_gs_buf = buf; /* previous buffer retired */
   lp_lgpu_gs_buf_cap = cap;
   return buf;
}

int
lp_lgpu_gs_jit_func(struct draw_gs_jit_context *context,
                    const struct lp_jit_resources *resources,
                    float inputs[6][PIPE_MAX_SHADER_INPUTS][4][4],
                    struct vertex_header **output,
                    unsigned num_prims,
                    unsigned instance_id,
                    int *prim_ids,
                    unsigned invocation_id,
                    unsigned view_id)
{
   const struct lp_lgpu_program *prog = lp_lgpu_gs_prog;
   if (!prog || prog->frame_size > LP_LGPU_GS_FRAME_MAX ||
       prog->nr_input_slots > LP_LGPU_GS_MAX_SLOTS ||
       prog->nr_output_slots > LP_LGPU_GS_MAX_SLOTS ||
       prog->gs_max_output_vertices == 0 ||
       prog->gs_max_output_vertices >
          LP_LGPU_GS_MAX_OUTPUT_VERTICES ||
       prog->gs_num_vertex_streams > LP_LGPU_GS_MAX_STREAMS ||
       prog->gs_primitive_boundary !=
          prog->gs_max_output_vertices + 1 ||
       num_prims == 0 || num_prims > LP_LGPU_GS_LANES)
      return lp_lgpu_gs_fallback(context, resources, prog, inputs,
                                 output, num_prims, instance_id,
                                 prim_ids, invocation_id, view_id);
   const unsigned in_slots = prog->nr_input_slots;
   const unsigned out_slots = prog->nr_output_slots;
   const unsigned boundary = prog->gs_primitive_boundary;
   const unsigned max_out = prog->gs_max_output_vertices;
   const unsigned clamp_out = prog->gs_clamp_vertices
                                 ? prog->gs_clamp_vertices : max_out;
   const unsigned streams = prog->gs_num_vertex_streams;

   const size_t stack_per_lane =
      prog->frame_size > LP_LGPU_GS_STACK_FLOOR
         ? (size_t)((prog->frame_size + 15) & ~(size_t)15)
         : (size_t)LP_LGPU_GS_STACK_FLOOR;
   /* Only LP_LGPU_GS_LANES lanes run (num_prims <= that, sp
    * set per running lane below), so the arena and its
    * registered extent cover those lanes only -- this is
    * what bounds the retained arena under the GS frame cap. */
   uint8_t *stack = lp_lgpu_stage_stack_arena(stack_per_lane,
                                              LP_LGPU_GS_STACK_FLOOR,
                                              LP_LGPU_GS_LANES);
   if (!stack) {
      fprintf(stderr, "lp_lgpu: GS stack arena allocation failed\n");
      return lp_lgpu_gs_fallback(context, resources, prog, inputs,
                                 output, num_prims, instance_id,
                                 prim_ids, invocation_id, view_id);
   }

   /* Buffer layout (per lane): input array, output record,
    * state record, emit log; each 16-byte aligned. */
   const size_t in_bytes =
      6 * (size_t)(in_slots ? in_slots : 1) * 4 * sizeof(float);
   const size_t rec_bytes =
      (size_t)(out_slots ? out_slots : 1) * 4 * sizeof(float);
   const size_t state_bytes =
      (LP_LGPU_GS_STATE_PRIM_LENGTHS_W +
       LP_LGPU_GS_MAX_STREAMS * (size_t)max_out) * sizeof(uint32_t);
   const size_t log_bytes =
      LP_LGPU_GS_MAX_STREAMS * (size_t)boundary *
      (out_slots ? out_slots : 1) * 4 * sizeof(float);
   const size_t lane_bytes =
      ((in_bytes + 15) & ~(size_t)15) +
      ((rec_bytes + 15) & ~(size_t)15) +
      ((state_bytes + 15) & ~(size_t)15) +
      ((log_bytes + 15) & ~(size_t)15);
   uint8_t *buf = lp_lgpu_gs_buffer(LP_LGPU_GS_LANES * lane_bytes);
   if (!buf) {
      fprintf(stderr, "lp_lgpu: GS buffer allocation failed\n");
      return lp_lgpu_gs_fallback(context, resources, prog, inputs,
                                 output, num_prims, instance_id,
                                 prim_ids, invocation_id, view_id);
   }
   uint8_t *lane_in[LP_LGPU_GS_LANES];
   uint8_t *lane_rec[LP_LGPU_GS_LANES];
   uint8_t *lane_state[LP_LGPU_GS_LANES];
   uint8_t *lane_log[LP_LGPU_GS_LANES];
   for (unsigned lane = 0; lane < LP_LGPU_GS_LANES; lane++) {
      uint8_t *p = buf + lane * lane_bytes;
      lane_in[lane] = p;
      p += (in_bytes + 15) & ~(size_t)15;
      lane_rec[lane] = p;
      p += (rec_bytes + 15) & ~(size_t)15;
      lane_state[lane] = p;
      p += (state_bytes + 15) & ~(size_t)15;
      lane_log[lane] = p;
   }

   uint32_t params[LGPU_PARAM_GS_WORDS];
   memset(params, 0, sizeof(params));

   struct lp_lgpu_launch_regions *lr = lp_lgpu_launch_begin();
   static const struct lp_lgpu_stage_param_words gs_words = {
      .ssbo_base_w = LGPU_PARAM_GS_SSBO_BASE_W,
      .ssbo_size_w = LGPU_PARAM_GS_SSBO_SIZE_W,
      .const_base_w = LGPU_PARAM_GS_CONST_BASE_W,
      .const_size_w = LGPU_PARAM_GS_CONST_SIZE_W,
      .img_table_base_w = LGPU_PARAM_GS_IMG_TABLE_BASE_W,
      .first_handle_w = LGPU_PARAM_GS_FIRST_HANDLE_W,
      .first_count_w = LGPU_PARAM_GS_FIRST_COUNT_W,
      .ext_handle_w = LGPU_PARAM_GS_EXT_HANDLE_W,
      .ext_count_w = LGPU_PARAM_GS_EXT_COUNT_W,
   };
   struct lp_lgpu_stage_publish pub;
   if (!lp_lgpu_stage_publish_params(prog, resources, params, &gs_words,
                                     lr, "GS", &pub)) {
      free(pub.heap_copy);
      free(pub.rt_copy);
      return lp_lgpu_gs_fallback(context, resources, prog, inputs,
                                 output, num_prims, instance_id,
                                 prim_ids, invocation_id, view_id);
   }

   /* Repack the SoA input array into per-lane AoS translator
    * slot space: claimed slots copy through the install map,
    * unclaimed slots zero. Zero the current-vertex records and
    * state records; the emit log is read back only up to each
    * stream's emitted count, so it needs no clearing. */
   for (unsigned lane = 0; lane < num_prims; lane++) {
      float *dst = (float *)lane_in[lane];
      memset(dst, 0, in_bytes);
      for (unsigned v = 0; v < 6; v++)
         for (unsigned s = 0; s < in_slots; s++) {
            const int draw_slot = prog->gs_in_map[s];
            if (draw_slot < 0)
               continue;
            for (unsigned c = 0; c < 4; c++)
               dst[(v * in_slots + s) * 4 + c] =
                  inputs[v][draw_slot][c][lane];
         }
      memset(lane_rec[lane], 0, rec_bytes);
      memset(lane_state[lane], 0, state_bytes);
   }

   const uint32_t params_gpu =
      lp_lgpu_launch_add(lr, params, sizeof(params));
   const uint32_t stack_gpu = lp_lgpu_launch_add(
      lr, stack, LP_LGPU_GS_LANES * stack_per_lane);
   const uint32_t buf_gpu =
      lp_lgpu_launch_add(lr, buf, LP_LGPU_GS_LANES * lane_bytes);
   if (!params_gpu || !stack_gpu || !buf_gpu) {
      free(pub.heap_copy);
      free(pub.rt_copy);
      return lp_lgpu_gs_fallback(context, resources, prog, inputs,
                                 output, num_prims, instance_id,
                                 prim_ids, invocation_id, view_id);
   }
   lp_lgpu_launch_add_all(lr);
   if (lr->overflow) {
      free(pub.heap_copy);
      free(pub.rt_copy);
      return lp_lgpu_gs_fallback(context, resources, prog, inputs,
                                 output, num_prims, instance_id,
                                 prim_ids, invocation_id, view_id);
   }

   for (unsigned lane = 0; lane < num_prims; lane++) {
      uint32_t *state = (uint32_t *)lane_state[lane];
      state[LP_LGPU_GS_STATE_INVOCATION_W] = invocation_id;
      state[LP_LGPU_GS_STATE_MAX_OUT_W] = clamp_out;
      state[LP_LGPU_GS_STATE_NUM_STREAMS_W] = streams;
      state[LP_LGPU_GS_STATE_EMIT_LOG_W] =
         buf_gpu + (uint32_t)(lane_log[lane] - buf);
   }

   struct lp_lgpu_gs_csr csr;
   for (unsigned lane = 0; lane < LP_LGPU_GS_LANES; lane++)
      csr.prim_ids[lane] =
         lane < num_prims ? (uint32_t)prim_ids[lane] : 0;
   csr.instance_id = instance_id;
   csr.view_index = view_id;
   struct lp_lgpu_warp_state w;
   memset(&w, 0, sizeof(w));
   for (unsigned i = 0; i < num_prims; i++) {
      w.x[i][10] = params_gpu; /* a0 */
      w.x[i][11] = buf_gpu + (uint32_t)(lane_in[i] - buf);    /* a1 */
      w.x[i][12] = buf_gpu + (uint32_t)(lane_rec[i] - buf);   /* a2 */
      w.x[i][13] = buf_gpu + (uint32_t)(lane_state[i] - buf); /* a3 */
      w.x[i][2] = stack_gpu +
                  (uint32_t)(i + 1) * (uint32_t)stack_per_lane; /* sp */
   }
   w.initial_mask = (1u << num_prims) - 1;
   w.csr_read = lp_lgpu_gs_csr_read;
   w.csr_opaque = &csr;
   w.atomic_op = lp_lgpu_host_atomic;
   w.atomic_opaque = NULL;
   w.regions = lr->e;
   w.nr_regions = lr->n;
   w.region_cache = -1;
   w.stack_gpu_base = stack_gpu;
   w.stack_stride = (uint32_t)stack_per_lane;
   w.stack_lanes = LP_LGPU_GS_LANES; /* 4-primitive packing (Q13) */
   w.local_stack_addr = stack_gpu;
   w.local_stack_host = stack;
   w.local_stack_size =
      (uint32_t)(LP_LGPU_GS_LANES * stack_per_lane);
   if (prog->uses_textures) {
      w.tex_op = lp_lgpu_tex_op;
      w.tex_opaque = pub.tex_ctx;
      w.tex_img_table = pub.img_table;
      w.tex_img_table_bytes =
         pub.tex_ctx->nr_img_entries * LGPU_IMG_DESC_SIZE;
      w.tex_samp_table = pub.samp_table;
      w.tex_samp_table_bytes =
         pub.tex_ctx->nr_samp_entries * LGPU_SAMP_DESC_SIZE;
   }

   if (lp_lgpu_warp_run(&w, prog->words, prog->n_words) != 0) {
      if (w.fault_access)
         fprintf(stderr, "lp_lgpu: GS memory fault at pc=%u: %s at "
                 "GPU 0x%08x\n", w.fault_pc,
                 w.fault_access == LP_LGPU_FAULT_LOAD ? "load" :
                 w.fault_access == LP_LGPU_FAULT_STORE ? "store" : "amo",
                 w.fault_addr);
      else
         fprintf(stderr, "lp_lgpu: GS interpreter fault at pc=%u "
                 "word=0x%08x\n", w.fault_pc, w.fault_word);
      lp_lgpu_gs_zero_output(prog, context);
      free(pub.heap_copy);
      free(pub.rt_copy);
      return 0;
   }

   /* Implicit final EndPrimitive per stream: native gallivm's
    * epilogue calls end_primitive_masked for every stream at
    * shader end, recording a trailing primitive the shader
    * emitted vertices into but never ended. Mirror it on the
    * state counters before scattering. */
   for (unsigned lane = 0; lane < num_prims; lane++) {
      uint32_t *state = (uint32_t *)lane_state[lane];
      for (unsigned s = 0; s < streams; s++) {
         const unsigned cur = state[LP_LGPU_GS_STATE_CUR_W + s];
         if (!cur)
            continue;
         unsigned prims = state[LP_LGPU_GS_STATE_PRIMS_W + s];
         if (prims < clamp_out)
            state[LP_LGPU_GS_STATE_PRIM_LENGTHS_W +
                  s * clamp_out + prims] = cur;
         state[LP_LGPU_GS_STATE_PRIMS_W + s] = prims + 1;
         state[LP_LGPU_GS_STATE_CUR_W + s] = 0;
      }
   }

   /* Scatter the emit logs and fill the native count/length
    * arrays. Lanes past num_prims emitted nothing (native
    * epilogue writes their zero counters the same way). */
   const unsigned vertex_size =
      (unsigned)sizeof(struct vertex_header) +
      prog->gs_num_draw_outputs * 4 * sizeof(float);
   for (unsigned s = 0; s < streams; s++) {
      for (unsigned lane = 0; lane < LP_LGPU_GS_LANES; lane++) {
         unsigned total = 0, prims = 0;
         if (lane < num_prims) {
            const uint32_t *state =
               (const uint32_t *)lane_state[lane];
            total = state[LP_LGPU_GS_STATE_TOTAL_W + s];
            prims = state[LP_LGPU_GS_STATE_PRIMS_W + s];
            if (total > clamp_out)
               total = clamp_out;
            if (prims > clamp_out)
               prims = clamp_out;
            const float *log = (const float *)lane_log[lane];
            for (unsigned j = 0; j < total; j++) {
               struct vertex_header *vh = (struct vertex_header *)
                  ((uint8_t *)output[s] +
                   (size_t)(lane * boundary + j) * vertex_size);
               memset(vh, 0, vertex_size);
               vh->clipmask = 0; /* native GS writes clipmask 0 */
               vh->edgeflag = 1;
               vh->vertex_id = 0xFFFF;
               const float *rec =
                  log + ((size_t)s * boundary + j) *
                           (out_slots ? out_slots : 1) * 4;
               for (unsigned slot = 0; slot < out_slots; slot++) {
                  const int draw_slot = prog->gs_out_map[slot];
                  if (draw_slot < 0 ||
                      (unsigned)draw_slot >=
                         prog->gs_num_draw_outputs)
                     continue;
                  memcpy(vh->data[draw_slot], rec + slot * 4,
                         4 * sizeof(float));
               }
               if (prog->gs_clamp_color) {
                  for (unsigned slot = 0;
                       slot < prog->gs_num_draw_outputs &&
                       slot < LP_LGPU_GS_MAX_SLOTS; slot++) {
                     if (!(prog->gs_color_mask & (1ull << slot)))
                        continue;
                     for (unsigned c = 0; c < 4; c++) {
                        float f = vh->data[slot][c];
                        vh->data[slot][c] =
                           fminf(fmaxf(f, 0.0f), 1.0f);
                     }
                  }
               }
            }
            for (unsigned j = 0; j < prims; j++)
               context->prim_lengths[j * streams + s][lane] =
                  (int)state[LP_LGPU_GS_STATE_PRIM_LENGTHS_W +
                             s * clamp_out + j];
         }
         context->emitted_vertices[s * LP_LGPU_GS_LANES + lane] =
            (int)total;
         context->emitted_prims[s * LP_LGPU_GS_LANES + lane] =
            (int)prims;
      }
   }
   free(pub.heap_copy);
   free(pub.rt_copy);
   return 0;
}

/* ------------------------------------------------------------------ */
/* Mesh install gate + facts (stage execution landing 4).             */
/* ------------------------------------------------------------------ */

/* Mesh execution reuses the compute shim (lp_lgpu_cs.c): the
 * workgroup runs on the CS scheduler/SLM/barrier machinery, the
 * translator stores per-vertex/per-primitive outputs into the
 * a2 output array and the set counts into the a3 state record,
 * and the shim converts the array into the native io layout
 * (mesh_convert_to_aos mirror). This file owns only the install
 * gate and facts, mirroring the GS side. */

#define LP_LGPU_MESH_MAX_SLOTS 64
#define LP_LGPU_MESH_MAX_OUTPUT 1024
#define LP_LGPU_MESH_MAX_PAYLOAD 16384
#define LP_LGPU_MESH_MAX_SHARED (64 * 1024)

static bool
mesh_gate_refuse(const char *reason)
{
   lp_lgpu_gate_refused("MESH", reason);
   return false;
}

/* IO leaf width check: the translator record form admits
 * 32/64-bit IO; bool leaves lower to 32-bit stores in
 * nir_lower_io (the cull-primitive output is the common case)
 * and ride the same word. 16/8-bit leaves decline in the
 * translator, so the gate refuses them first -- the FS side
 * declines 16-bit inputs today as well, so admitting mesh
 * 16-bit outputs alone would not retire those cases. */
static bool
mesh_io_type_ok(const struct glsl_type *type)
{
   if (glsl_type_is_struct_or_ifc(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); i++)
         if (!mesh_io_type_ok(glsl_get_struct_field(type, i)))
            return false;
      return true;
   }
   if (glsl_type_is_array(type))
      return mesh_io_type_ok(glsl_get_array_element(type));
   switch (glsl_get_base_type(type)) {
   case GLSL_TYPE_FLOAT:
   case GLSL_TYPE_DOUBLE:
   case GLSL_TYPE_INT:
   case GLSL_TYPE_UINT:
   case GLSL_TYPE_INT64:
   case GLSL_TYPE_UINT64:
   case GLSL_TYPE_BOOL:
      return true;
   default:
      return false;
   }
}

bool
lp_lgpu_mesh_variant_supported(const struct nir_shader *nir)
{
   if (!nir)
      return mesh_gate_refuse("no-nir");
   if (nir->info.mesh.nv)
      return mesh_gate_refuse("nv-mesh");
   if (nir->info.mesh.max_vertices_out == 0 ||
       nir->info.mesh.max_vertices_out > LP_LGPU_MESH_MAX_OUTPUT ||
       nir->info.mesh.max_primitives_out == 0 ||
       nir->info.mesh.max_primitives_out > LP_LGPU_MESH_MAX_OUTPUT)
      return mesh_gate_refuse("max-output");
   if (nir->info.task_payload_size > LP_LGPU_MESH_MAX_PAYLOAD)
      return mesh_gate_refuse("payload-size");
   if (nir->info.shared_size > LP_LGPU_MESH_MAX_SHARED)
      return mesh_gate_refuse("shared-size");
   nir_foreach_shader_in_variable(var, nir) {
      (void)var;
      /* Mesh has no shader inputs; task data is the payload. */
      return mesh_gate_refuse("shader-input");
   }
   /* The io record geometry the shim conversion writes into,
    * in the native llvmpipe_draw_mesh_tasks arithmetic. The
    * conversion replicates mesh_convert_to_aos exactly
    * (per-vertex data[driver_slot], per-primitive
    * data[slot - first_per_prim]); refuse a layout whose
    * furthest write would leave the caller's io allocation,
    * which native would also overrun. */
   const int per_prim_count =
      util_bitcount64(nir->info.per_primitive_outputs);
   const int out_count =
      util_bitcount64(nir->info.outputs_written);
   const int per_vert_count = out_count - per_prim_count;
   if (per_vert_count < 0)
      return mesh_gate_refuse("io-layout");
   const size_t vsize =
      (sizeof(struct vertex_header) +
       (size_t)per_vert_count * 4 * sizeof(float)) * 8;
   const size_t psize =
      ((size_t)per_prim_count * 4 * sizeof(float)) * 8;
   const size_t prim_offset =
      vsize * (nir->info.mesh.max_vertices_out + 8);
   const size_t task_out_size =
      prim_offset + psize * (nir->info.mesh.max_primitives_out + 8);
   int first_per_prim = -1;
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.per_primitive &&
          (first_per_prim < 0 ||
           (int)var->data.driver_location < first_per_prim))
         first_per_prim = var->data.driver_location;
   }
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.per_view)
         return mesh_gate_refuse("per-view-output");
      if (!nir_is_arrayed_io(var, nir->info.stage))
         /* A non-arrayed mesh output: the NV primitive-indices
          * flat array form, whose index axis is not the
          * per-primitive row the record form addresses. */
         return mesh_gate_refuse("non-arrayed-output");
      const struct glsl_type *type =
         glsl_get_array_element(var->type);
      const unsigned slots = nir_variable_count_slots(var, type);
      if (var->data.driver_location + slots >
          LP_LGPU_MESH_MAX_SLOTS)
         return mesh_gate_refuse("io-slot-cap");
      if (!mesh_io_type_ok(type))
         return mesh_gate_refuse("io-width");
      for (unsigned k = 0; k < slots; k++) {
         const unsigned slot = var->data.driver_location + k;
         size_t end;
         if (var->data.per_primitive) {
            const int aos = (int)slot - first_per_prim;
            if (aos < 0)
               return mesh_gate_refuse("io-layout");
            end = prim_offset +
                  (size_t)(nir->info.mesh.max_primitives_out - 1) *
                     psize +
                  (size_t)aos * 4 * sizeof(float) +
                  4 * sizeof(float);
         } else {
            end = (size_t)(nir->info.mesh.max_vertices_out - 1) *
                     vsize +
                  sizeof(struct vertex_header) +
                  (size_t)slot * 4 * sizeof(float) +
                  4 * sizeof(float);
         }
         if (end > task_out_size)
            return mesh_gate_refuse("io-layout");
      }
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return mesh_gate_refuse("no-entrypoint");
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            nir_variable *var =
               nir_deref_instr_get_variable(deref);
            if (var && var->data.mode == nir_var_shader_out &&
                deref->deref_type == nir_deref_type_cast)
               return mesh_gate_refuse("io-deref-cast");
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
         switch (ii->intrinsic) {
         /* Shapes the translator declines at mesh. Derivatives
          * are a fragment/quad concept in this model (the
          * derivative-group lane permutation is admitted for
          * tex rho, the derivative intrinsics are not). Ray
          * query, demote and interlock are FS-only in the
          * translator subset. Tessellation/fragment/vertex
          * system values are not served by the mesh shim;
          * plain load/store_output have no mesh carriage
          * (outputs are per-vertex/per-primitive array stores);
          * emit/end-primitive and launch belong to GS/task.
          * Subgroup, shared, barrier, payload, set-count,
          * workgroup/draw/view system values are admitted
          * (workgroup stage, as CS). Refusing these at the
          * gate keeps them native with a census line instead
          * of a counted decline in a strict group. */
         case nir_intrinsic_ddx:
         case nir_intrinsic_ddx_coarse:
         case nir_intrinsic_ddx_fine:
         case nir_intrinsic_ddy:
         case nir_intrinsic_ddy_coarse:
         case nir_intrinsic_ddy_fine:
            return mesh_gate_refuse("derivative");
         case nir_intrinsic_rq_initialize:
         case nir_intrinsic_rq_proceed:
         case nir_intrinsic_rq_load:
            return mesh_gate_refuse("ray-query");
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_begin_invocation_interlock:
         case nir_intrinsic_end_invocation_interlock:
            return mesh_gate_refuse("demote-interlock");
         case nir_intrinsic_interp_deref_at_centroid:
         case nir_intrinsic_interp_deref_at_sample:
         case nir_intrinsic_interp_deref_at_offset:
            return mesh_gate_refuse("interp");
         case nir_intrinsic_load_tess_coord:
         case nir_intrinsic_load_tess_coord_xy:
         case nir_intrinsic_load_tess_level_outer:
         case nir_intrinsic_load_tess_level_inner:
         case nir_intrinsic_load_tess_level_outer_default:
         case nir_intrinsic_load_tess_level_inner_default:
         case nir_intrinsic_load_patch_vertices_in:
            return mesh_gate_refuse("tess-sysval");
         case nir_intrinsic_load_invocation_id:
         case nir_intrinsic_load_primitive_id:
         case nir_intrinsic_load_instance_id:
         case nir_intrinsic_load_base_instance:
         case nir_intrinsic_load_first_vertex:
         case nir_intrinsic_load_vertex_id:
         case nir_intrinsic_load_front_face:
         case nir_intrinsic_load_helper_invocation:
         case nir_intrinsic_load_sample_id:
         case nir_intrinsic_load_sample_mask_in:
         case nir_intrinsic_load_sample_pos:
            return mesh_gate_refuse("sysval");
         case nir_intrinsic_load_input:
         case nir_intrinsic_load_per_vertex_input:
         case nir_intrinsic_load_per_primitive_input:
         case nir_intrinsic_store_output:
         case nir_intrinsic_load_output:
         case nir_intrinsic_store_per_view_output:
         case nir_intrinsic_load_per_view_output:
         case nir_intrinsic_emit_vertex:
         case nir_intrinsic_end_primitive:
         case nir_intrinsic_launch_mesh_workgroups:
            return mesh_gate_refuse("stage-intrinsic");
         default:
            break;
         }
      }
   }
   return true;
}

void
lp_lgpu_mesh_set_install_facts(void *prog_ptr,
                               const struct nir_shader *nir)
{
   struct lp_lgpu_program *prog = prog_ptr;
   /* Translator slot -> draw slot map, identity as at
    * TES/TCS/GS: native mesh_convert_to_aos indexes the output
    * array by NIR driver_location. The map records exactly the
    * claimed slots and which of them are per-primitive;
    * unclaimed slots convert as zero (the io buffer is
    * caller-zeroed and the shim writes claimed slots only). */
   prog->mesh_per_prim_mask = 0;
   prog->mesh_first_per_prim = -1;
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.per_primitive &&
          (prog->mesh_first_per_prim < 0 ||
           (int)var->data.driver_location <
              prog->mesh_first_per_prim))
         prog->mesh_first_per_prim = var->data.driver_location;
   }
   nir_foreach_shader_out_variable(var, nir) {
      const struct glsl_type *type =
         nir_is_arrayed_io(var, nir->info.stage)
            ? glsl_get_array_element(var->type) : var->type;
      const unsigned slots = nir_variable_count_slots(var, type);
      for (unsigned k = 0; k < slots; k++) {
         const unsigned s = var->data.driver_location + k;
         if (s < LP_LGPU_MESH_MAX_SLOTS) {
            prog->mesh_out_map[s] = (int)s;
            if (var->data.per_primitive)
               prog->mesh_per_prim_mask |= 1ull << s;
         }
      }
   }
   const int per_prim_count =
      util_bitcount64(nir->info.per_primitive_outputs);
   const int out_count =
      util_bitcount64(nir->info.outputs_written);
   prog->mesh_per_prim_count = per_prim_count;
   prog->mesh_per_vert_count =
      out_count > per_prim_count ? out_count - per_prim_count : 0;
   prog->mesh_max_vertices_out = nir->info.mesh.max_vertices_out;
   prog->mesh_max_primitives_out =
      nir->info.mesh.max_primitives_out;
   prog->mesh_payload_size = nir->info.task_payload_size;
}

/* ------------------------------------------------------------------ */
/* Task install gate + facts (stage execution landing 5).             */
/* ------------------------------------------------------------------ */

/* Task execution reuses the compute shim (lp_lgpu_cs.c) as mesh
 * does: the workgroup runs on the CS scheduler/SLM/barrier
 * machinery over the payload record llvmpipe_draw_mesh_tasks
 * allocated for it (grid xyz + payload data at +12, calloc-
 * zeroed, so a workgroup that never launches launches no mesh
 * workgroups). The translator's payload accesses ride the a3
 * state record's payload address and launch_mesh_workgroups
 * stores the grid into the record's first three words
 * predicated to local invocation 0, as native gallivm does;
 * the host reads the grid back after the workgroup and sizes
 * the mesh grid from it, handing the same record to the mesh
 * workgroups. This file owns only the install gate and facts,
 * mirroring the mesh side. */

#define LP_LGPU_TASK_MAX_PAYLOAD 16384
#define LP_LGPU_TASK_MAX_SHARED (64 * 1024)

static bool
task_gate_refuse(const char *reason)
{
   lp_lgpu_gate_refused("TASK", reason);
   return false;
}

bool
lp_lgpu_task_variant_supported(const struct nir_shader *nir)
{
   if (!nir)
      return task_gate_refuse("no-nir");
   if (nir->info.mesh.nv)
      return task_gate_refuse("nv-task");
   if (nir->info.task_payload_size > LP_LGPU_TASK_MAX_PAYLOAD)
      return task_gate_refuse("payload-size");
   if (nir->info.shared_size > LP_LGPU_TASK_MAX_SHARED)
      return task_gate_refuse("shared-size");
   nir_foreach_shader_in_variable(var, nir) {
      (void)var;
      /* Task has no shader inputs; its input is the draw grid
       * and its output channel is the payload. */
      return task_gate_refuse("shader-input");
   }
   nir_foreach_shader_out_variable(var, nir) {
      (void)var;
      return task_gate_refuse("shader-output");
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return task_gate_refuse("no-entrypoint");
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
         switch (ii->intrinsic) {
         /* Shapes the translator declines at task, as at mesh:
          * derivatives, ray query, demote/interlock and interp
          * are fragment/quad concepts in this model;
          * tessellation/fragment/vertex system values are not
          * served by the task shim; plain and per-vertex/
          * per-primitive IO, emit/end-primitive and set-count
          * belong to other stages. Subgroup, shared, barrier,
          * payload, launch and workgroup/draw/view system
          * values are admitted (workgroup stage, as CS).
          * Refusing these at the gate keeps them native with a
          * census line instead of a counted decline in a
          * strict group. */
         case nir_intrinsic_ddx:
         case nir_intrinsic_ddx_coarse:
         case nir_intrinsic_ddx_fine:
         case nir_intrinsic_ddy:
         case nir_intrinsic_ddy_coarse:
         case nir_intrinsic_ddy_fine:
            return task_gate_refuse("derivative");
         case nir_intrinsic_rq_initialize:
         case nir_intrinsic_rq_proceed:
         case nir_intrinsic_rq_load:
            return task_gate_refuse("ray-query");
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_begin_invocation_interlock:
         case nir_intrinsic_end_invocation_interlock:
            return task_gate_refuse("demote-interlock");
         case nir_intrinsic_interp_deref_at_centroid:
         case nir_intrinsic_interp_deref_at_sample:
         case nir_intrinsic_interp_deref_at_offset:
            return task_gate_refuse("interp");
         case nir_intrinsic_load_tess_coord:
         case nir_intrinsic_load_tess_coord_xy:
         case nir_intrinsic_load_tess_level_outer:
         case nir_intrinsic_load_tess_level_inner:
         case nir_intrinsic_load_tess_level_outer_default:
         case nir_intrinsic_load_tess_level_inner_default:
         case nir_intrinsic_load_patch_vertices_in:
            return task_gate_refuse("tess-sysval");
         case nir_intrinsic_load_invocation_id:
         case nir_intrinsic_load_primitive_id:
         case nir_intrinsic_load_instance_id:
         case nir_intrinsic_load_base_instance:
         case nir_intrinsic_load_first_vertex:
         case nir_intrinsic_load_vertex_id:
         case nir_intrinsic_load_front_face:
         case nir_intrinsic_load_helper_invocation:
         case nir_intrinsic_load_sample_id:
         case nir_intrinsic_load_sample_mask_in:
         case nir_intrinsic_load_sample_pos:
            return task_gate_refuse("sysval");
         case nir_intrinsic_load_input:
         case nir_intrinsic_load_per_vertex_input:
         case nir_intrinsic_load_per_primitive_input:
         case nir_intrinsic_store_output:
         case nir_intrinsic_load_output:
         case nir_intrinsic_store_per_vertex_output:
         case nir_intrinsic_load_per_vertex_output:
         case nir_intrinsic_store_per_primitive_output:
         case nir_intrinsic_load_per_primitive_output:
         case nir_intrinsic_store_per_view_output:
         case nir_intrinsic_load_per_view_output:
         case nir_intrinsic_emit_vertex:
         case nir_intrinsic_end_primitive:
         case nir_intrinsic_set_vertex_and_primitive_count:
            return task_gate_refuse("stage-intrinsic");
         default:
            break;
         }
      }
   }
   return true;
}

void
lp_lgpu_task_set_install_facts(void *prog_ptr,
                               const struct nir_shader *nir)
{
   struct lp_lgpu_program *prog = prog_ptr;
   prog->task_payload_size = nir->info.task_payload_size;
}
