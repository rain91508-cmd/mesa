/*
 * lp_lgpu_vs.c — LGPU vertex-shader shim (Mesa LGPU sim plan, S2).
 *
 * Drop-in replacement for draw_jit_vert_func on supported variants
 * when LGPU_SIM is set (substituted in draw_llvm.c, only when the
 * variant's NIR translated successfully — see lp_lgpu_nir.c). The
 * draw JIT context carries no vertex-element layout, so
 * lp_lgpu_vs_prepare() — called from the fetch/shade pipeline
 * immediately before jit_func, with the variant's translated
 * program — stashes the layout and the translator-slot -> draw-slot
 * output mapping in thread-local storage.
 *
 * Marshaling follows the ISA section 9 VS ABI exactly:
 *   a0 = param block pointer (the section 9 VS param block: the
 *        launch's published buffer bases/sizes and, for texture
 *        programs, the resident descriptor tables + handles --
 *        the 2026-12-20 amendment, see lp_lgpu_vs_jit_func)
 *   a1 = per-lane attribute record: one vec4 slot per input location
 *        (slot = NIR driver_location = vertex element index),
 *        missing components filled (0,0,0,1)
 *   a2 = per-lane output slot base (translator slot space)
 *   a3 = output slot stride in bytes (16 per vec4 slot)
 * The shim keeps the S1 scatter contract bit-for-bit: clip_pos holds
 * the clip-space position, data[position_output] holds the
 * viewport-transformed position (fmaf, matching lp_build_fmuladd),
 * the header word carries the frustum clipmask computed with the
 * native unordered comparisons, edgeflag=1, vertex_id=0xffff, and
 * the return value reports whether any vertex needs clipping.
 *
 * Supported subset (lp_lgpu_vs_variant_supported), two arms:
 *
 * GS/TES-feeding arm (key->has_gs_or_tes, VS widening
 * 2026-12-26): the blanket has_gs_or_tes refusal is retired.
 * Native draw_llvm_generate with GS/TES present bypasses the
 * viewport transform (the scatter already mirrors that),
 * disables the clip test (clipmask 0 -- the scatter now mirrors
 * that too; a frustum mask here would clip vertices before
 * TCS/GS ever see them), disables vertex-color clamping (the
 * variant key already carries clamp_vertex_color=0), and
 * forces the header edgeflag to 1, so user clip planes and an
 * edgeflag output are not VS-stage facts in this arm and do
 * not refuse. What the gate does refuse, censused LGPU-GATE
 * stage=VS reason=<r> with the native JIT kept, is exactly
 * what the carriage cannot express: more than
 * LP_LGPU_VS_MAX_INPUT_SLOTS input slots or
 * LP_LGPU_VS_MAX_SLOTS output slots, a non-float32 vertex
 * element format, 16-bit/bool IO leaves, a 64-bit input leaf
 * (the attribute record is f32 per channel; 64-bit outputs
 * ride paired channels as before), clip/cull-distance writes,
 * a dynamic IO deref index or IO deref cast (the translator
 * declines dynamic/non-slot-aligned IO offsets), derivatives
 * and other-stage intrinsics, and an output pairing the
 * prepare() bridge cannot express. Instanced elements fetch
 * at start_instance + instance_id / divisor, mirroring native.
 * The widened records are scoped to this arm: the same VS
 * shape feeding the rasterizer directly keeps the narrow arm
 * below, whose downstream (interp carriage) this landing does
 * not widen.
 *
 * Narrow arm (no GS/TES), unchanged admission: either exactly
 * two non-instanced float32 vertex elements (R32G32_FLOAT /
 * R32G32B32_FLOAT in any pairing, the S1/S2+M2 subset), or --
 * B-VSGLOBAL widening -- exactly one non-instanced float32
 * element (R32/R32G32/R32G32B32/R32G32B32A32_FLOAT) with no
 * vertex-color clamping and at most
 * LP_LGPU_VS_NARROW_MAX_SLOTS outputs, or -- zero-element
 * widening -- no vertex elements at all under the same
 * clamping/output bounds (the fullscreen-triangle and
 * gl_VertexIndex-sourced VS shapes; gl_Position itself is
 * optional in every branch -- see the no-position
 * prepare/scatter below); no edgeflags, no user clip planes
 * in any narrow branch. The two-element branch now carries
 * the same output cap as the other narrow branches: past it
 * prepare() poisoned the layout into a counted publish
 * decline with native fallback, so refusing at the gate
 * changes accounting only, never execution. Translation
 * success is an additional gate in both arms. Every other
 * variant keeps the native JIT.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pipe/p_state.h"
#include "util/format/u_format.h"
#include "util/os_time.h"

#include "draw/draw_context.h"
#include "draw/draw_llvm.h"
#include "draw/draw_private.h"
#include "draw/draw_vertex_header.h"

#include "nir/nir.h"
#include "compiler/shader_enums.h"

#include "gallivm/lp_bld_limits.h"

#include "lp_lgpu.h"
#include "lp_lgpu_interp.h"
#include "lp_lgpu_nir.h"
#include "lp_lgpu_tex.h"
#include "lgpu_enc.h"

/* Output record slots (translator slot space) the shim table
 * carries; the GS/TES-feeding arm admits up to this many, the
 * narrow arm keeps its historical 8. The translator's VS
 * store_output cap mirrors LP_LGPU_VS_MAX_SLOTS. */
#define LP_LGPU_VS_MAX_SLOTS 64
#define LP_LGPU_VS_NARROW_MAX_SLOTS 8
/* Attribute record slots; the translator's VS load_input cap
 * mirrors this. PIPE_MAX_ATTRIBS bounds vertex elements, so
 * 32 covers every element layout the draw key can carry. */
#define LP_LGPU_VS_MAX_INPUT_SLOTS 32
/* Per-lane stack, provisioned from the program's measured entry
 * frame (lp_lgpu_program.frame_size) as the CS shim provisions
 * its arena: the per-lane stride of a launch is
 * max(LP_LGPU_VS_STACK_FLOOR, align16(frame_size)), so a frame
 * can never alias the neighbouring lane's slice, and the
 * translator's LP_LGPU_VS_FRAME_MAX cap (lp_lgpu_nir.h) bounds
 * the stride. The floor keeps the pre-existing 2 KiB window for
 * ordinary programs bit-for-bit. The arena itself is the shared
 * stage arena (lp_lgpu_stages.c): one warp resident per thread
 * at a time, retained at its high-water mark, replaced arenas
 * retired never freed. */
#define LP_LGPU_VS_STACK_FLOOR 2048

struct lp_lgpu_vs_layout {
   bool valid;
   bool poison;             /**< prepare found an out-of-subset fact */
   struct pipe_vertex_element elems[LP_LGPU_VS_MAX_INPUT_SLOTS];
   unsigned nr_elems;       /**< valid entries in elems[] */
   bool has_gs_or_tes;      /**< clip test off, viewport bypassed */
   int pos_slot;            /**< draw data[] slot of position */
   int pos_xlate_slot;      /**< translator slot of position */
   /** translator output slot -> draw data[] slot (-1 = unmapped) */
   int out_map[LP_LGPU_VS_MAX_SLOTS];
   const struct lp_lgpu_program *prog;
   bool clip_xy;
   bool clip_z;
   bool clip_halfz;
   bool bypass_viewport;
};

/* prepare() and the jit_func it feeds always run back-to-back on the
 * same thread inside llvm_pipeline_generic, so thread-local storage
 * is the correct home for the layout (and race-free). */
static _Thread_local struct lp_lgpu_vs_layout lp_lgpu_vs_layout;

struct lp_lgpu_vs_csr {
   uint32_t vertex_id[LP_LGPU_WARP_WIDTH];
   uint32_t instance_id;
   uint32_t base_instance;
   uint32_t view_index;
   uint32_t draw_id;
   uint32_t first_vertex;
};

static bool
lp_lgpu_vs_csr_read(void *opaque, unsigned lane, uint32_t csr, uint64_t *value)
{
   struct lp_lgpu_vs_csr *c = opaque;
   switch (csr) {
   case LGPU_CSR_LANEID:     *value = lane; return true;
   case LGPU_CSR_VERTEXID:   *value = c->vertex_id[lane]; return true;
   case LGPU_CSR_INSTANCEID: *value = c->instance_id; return true;
   case LGPU_CSR_BASEINSTANCE: *value = c->base_instance; return true;
   case LGPU_CSR_VIEWINDEX: *value = c->view_index; return true;
   case LGPU_CSR_DRAWID:    *value = c->draw_id; return true;
   case LGPU_CSR_FIRSTVERTEX: *value = c->first_vertex; return true;
   case LGPU_CSR_WARPWIDTH:  *value = LP_LGPU_WARP_WIDTH; return true;
   case LGPU_CSR_STAGE:      *value = 0; /* STAGE_VS */ return true;
   case LGPU_CSR_SLMSIZE:    *value = 0; return true;
   case LGPU_CSR_CLOCK_LO:   *value = (uint32_t)os_time_get_nano(); return true;
   case LGPU_CSR_CLOCK_HI:   *value = os_time_get_nano() >> 32; return true;
   default:
      if (csr >= 0x8C0 && csr <= 0x8CF) {
         *value = 0;
         return true;
      }
      return false;
   }
}

static bool
vs_gate_refuse(const char *reason)
{
   lp_lgpu_gate_refused("VS", reason);
   return false;
}

/* IO leaf width check for the GS/TES-feeding arm, mirroring the
 * translator: 32-bit leaves in both directions, 64-bit leaves on
 * outputs only (paired record channels); 16-bit/bool leaves and
 * 64-bit input leaves decline in the translator, so the gate
 * refuses them first, by name. */
static const char *
vs_io_type_refusal(const struct glsl_type *type, bool is_input)
{
   if (glsl_type_is_struct_or_ifc(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); i++) {
         const char *r =
            vs_io_type_refusal(glsl_get_struct_field(type, i), is_input);
         if (r)
            return r;
      }
      return NULL;
   }
   if (glsl_type_is_array(type))
      return vs_io_type_refusal(glsl_get_array_element(type), is_input);
   switch (glsl_get_base_type(type)) {
   case GLSL_TYPE_FLOAT:
   case GLSL_TYPE_INT:
   case GLSL_TYPE_UINT:
      return NULL;
   case GLSL_TYPE_DOUBLE:
   case GLSL_TYPE_INT64:
   case GLSL_TYPE_UINT64:
      return is_input ? "input-64bit" : NULL;
   default:
      return "io-width";
   }
}

/* A deref of an IO variable with a non-constant array index
 * lowers to a dynamic IO offset, which the VS translator
 * declines (the attribute/output record slot is an immediate);
 * refuse it at the gate. There is no vertex axis at VS. */
static bool
vs_deref_ok(nir_deref_instr *deref)
{
   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || (var->data.mode != nir_var_shader_in &&
                var->data.mode != nir_var_shader_out))
      return true;
   for (nir_deref_instr *d = deref; d; d = nir_deref_instr_parent(d)) {
      if (d->deref_type == nir_deref_type_array &&
          !nir_src_is_const(d->arr.index))
         return vs_gate_refuse("dynamic-io-offset");
      if (d->deref_type == nir_deref_type_cast)
         return vs_gate_refuse("io-deref-cast");
   }
   return true;
}

/* GS/TES-feeding arm: admit every shape the widened carriage
 * expresses, refuse the rest by census reason. The gate mirrors
 * the translator subset and the prepare() pairing so an admitted
 * variant neither declines in translation for an IO shape nor
 * poisons in prepare into a counted publish decline. */
static bool
lp_lgpu_vs_gs_tes_supported(const struct draw_llvm_variant_key *key,
                            const struct nir_shader *nir,
                            const struct tgsi_shader_info *info)
{
   if (!nir || !info)
      return vs_gate_refuse("no-nir");
   if (info->num_written_clipdistance ||
       info->num_written_culldistance)
      return vs_gate_refuse("clip-cull-distance");
   /* The key carries clamp_vertex_color=0 whenever GS/TES is
    * present (draw_llvm_make_variant_key); refuse defensively --
    * the shim has no clamp carriage. */
   if (key->clamp_vertex_color)
      return vs_gate_refuse("clamp-color");
   if (key->num_outputs > LP_LGPU_VS_MAX_SLOTS ||
       key->nr_vertex_elements > LP_LGPU_VS_MAX_INPUT_SLOTS)
      return vs_gate_refuse("io-slot-cap");
   for (unsigned i = 0; i < key->nr_vertex_elements; i++) {
      const enum pipe_format f = key->vertex_element[i].src_format;
      if (f != PIPE_FORMAT_R32_FLOAT &&
          f != PIPE_FORMAT_R32G32_FLOAT &&
          f != PIPE_FORMAT_R32G32B32_FLOAT &&
          f != PIPE_FORMAT_R32G32B32A32_FLOAT)
         return vs_gate_refuse("element-format");
   }
   nir_foreach_shader_in_variable(var, nir) {
      const unsigned slots = nir_variable_count_slots(var, var->type);
      if (var->data.driver_location + slots >
          LP_LGPU_VS_MAX_INPUT_SLOTS)
         return vs_gate_refuse("io-slot-cap");
      const char *r = vs_io_type_refusal(var->type, true);
      if (r)
         return vs_gate_refuse(r);
   }
   /* Output pairing, mirroring prepare(): position pairs with
    * the info position slot, distinct generic driver_locations
    * pair with generic info indices in order (component-packed
    * siblings share a slot and count once). A mismatch poisons
    * prepare, so refuse it here instead. */
   int pos_slot = -1;
   unsigned n_generic_info = 0;
   for (unsigned i = 0; i < info->num_outputs; i++) {
      if (info->output_semantic_name[i] == TGSI_SEMANTIC_POSITION &&
          pos_slot < 0)
         pos_slot = (int)i;
      else
         n_generic_info++;
   }
   bool claimed[LP_LGPU_VS_MAX_SLOTS] = { false };
   bool have_pos_var = false;
   unsigned n_generic_nir = 0;
   nir_foreach_shader_out_variable(var, nir) {
      const unsigned dl = var->data.driver_location;
      const unsigned slots = nir_variable_count_slots(var, var->type);
      if (slots == 0 || dl + slots > LP_LGPU_VS_MAX_SLOTS)
         return vs_gate_refuse("io-slot-cap");
      const char *r = vs_io_type_refusal(var->type, false);
      if (r)
         return vs_gate_refuse(r);
      if (var->data.location == VARYING_SLOT_POS) {
         if (slots != 1)
            return vs_gate_refuse("io-pairing");
         have_pos_var = true;
         claimed[dl] = true;
      } else {
         for (unsigned k = 0; k < slots; k++) {
            if (claimed[dl + k])
               continue;
            claimed[dl + k] = true;
            n_generic_nir++;
         }
      }
   }
   if ((pos_slot < 0) != !have_pos_var ||
       n_generic_nir != n_generic_info)
      return vs_gate_refuse("io-pairing");
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared) {
      (void)var;
      return vs_gate_refuse("shared-memory");
   }
   nir_function_impl *impl = nir_shader_get_entrypoint(
      (nir_shader *)nir);
   if (!impl)
      return vs_gate_refuse("no-entrypoint");
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            if (!vs_deref_ok(nir_instr_as_deref(instr)))
               return false;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
         switch (ii->intrinsic) {
         case nir_intrinsic_ddx:
         case nir_intrinsic_ddx_coarse:
         case nir_intrinsic_ddx_fine:
         case nir_intrinsic_ddy:
         case nir_intrinsic_ddy_coarse:
         case nir_intrinsic_ddy_fine:
            return vs_gate_refuse("derivative");
         /* Other-stage IO forms have no VS carriage; the
          * translator declines them by name, so refuse here. */
         case nir_intrinsic_load_per_vertex_input:
         case nir_intrinsic_store_per_vertex_output:
         case nir_intrinsic_load_per_vertex_output:
         case nir_intrinsic_store_per_primitive_output:
         case nir_intrinsic_load_per_primitive_output:
         case nir_intrinsic_emit_vertex:
         case nir_intrinsic_end_primitive:
         case nir_intrinsic_set_vertex_and_primitive_count:
         case nir_intrinsic_launch_mesh_workgroups:
            return vs_gate_refuse("stage-intrinsic");
         default:
            break;
         }
      }
   }
   return true;
}

bool
lp_lgpu_vs_variant_supported(const struct draw_llvm_variant_key *key,
                             const struct nir_shader *nir,
                             const struct tgsi_shader_info *info)
{
   if (key->has_gs_or_tes)
      return lp_lgpu_vs_gs_tes_supported(key, nir, info);
   if (key->need_edgeflags || key->clip_user)
      return false;
   /* Zero-element widening (general, ex-M3 capture-only): a
    * zero-element VS sources everything from system values
    * (gl_VertexIndex) and marshals trivially -- the fetch loop
    * in the jit func never touches an element or a vertex
    * buffer, and any input slot it nevertheless declares reads
    * the (0,0,0,1) unbacked fill (slots past the 2-slot
    * attribute record decline in the translator). This branch
    * is load-bearing, not just debt retirement: shader-visible
    * buffer device addresses are GPU-form under LGPU_SIM
    * (defect-8: a translated shader must never see a host
    * pointer), and the dual obligation is that a shader which
    * dereferences such an address must not run on the native
    * JIT, which would dereference the GPU address as a host
    * pointer (the buffer_device_address .vert and memory_model
    * physbuffer .vert segfaults: zero-element pipelines whose
    * VS dereferences a BDA). Admission therefore mirrors the
    * one-element branch's guards exactly -- no vertex-color
    * clamp (no shim counterpart) and the distinct output-slot
    * count inside the shim's slot table -- on top of the
    * GS/TES/edgeflag/clip-user refusal above. A zero-element
    * VS that then declines in translation still runs native
    * (accounted); a BDA-dereferencing decline shape remains
    * exposed until a native-side address-resolve floor lands,
    * which is why declines in this population must stay 0. */
   if (key->nr_vertex_elements == 0)
      return !key->clamp_vertex_color &&
             key->num_outputs <= LP_LGPU_VS_NARROW_MAX_SLOTS;
   /* B-VSGLOBAL widening: a single non-instanced float32
    * element (the atomic *_reference vertex pipelines: one
    * R32G32_FLOAT GENERIC0 element feeding a vec4 shader input,
    * missing components filled). The marshaling is already
    * element-count generic (fetch loop over nr_input_slots,
    * format channel count, (0,0,0,1) fill), so this admits
    * exactly that shape and nothing else: one element only,
    * float32 1-4 channels only, no instancing, no vertex-color
    * clamp (the shim does not clamp COLOR outputs -- native
    * do_clamp_vertex_color has no shim counterpart), and the
    * distinct output-slot count inside the shim's slot table.
    * That bound alone does not make prepare() poison-free for
    * an admitted variant: prepare() also poisons on facts this
    * key does not carry (clip/cull distances written -- refused
    * at the install site in draw_llvm.c -- a non-NIR shader, a
    * missing/multi-slot position, or a distinct-slot count
    * mismatch against the tgsi info). Pipelines
    * matching this branch newly translate; all other
    * one-element (and 3+-element) variants keep native JIT. */
   if (key->nr_vertex_elements == 1) {
      const struct pipe_vertex_element *e0 = &key->vertex_element[0];
      return !e0->instance_divisor &&
             (e0->src_format == PIPE_FORMAT_R32_FLOAT ||
              e0->src_format == PIPE_FORMAT_R32G32_FLOAT ||
              e0->src_format == PIPE_FORMAT_R32G32B32_FLOAT ||
              e0->src_format == PIPE_FORMAT_R32G32B32A32_FLOAT) &&
             !key->clamp_vertex_color &&
             key->num_outputs <= LP_LGPU_VS_NARROW_MAX_SLOTS;
   }
   if (key->nr_vertex_elements != 2)
      return false;
   const struct pipe_vertex_element *e0 = &key->vertex_element[0];
   const struct pipe_vertex_element *e1 = &key->vertex_element[1];
   if (e0->instance_divisor || e1->instance_divisor)
      return false;
   /* M2 widening (block-validation phase): the marshaling below is
    * format-generic (util_format_description channel counts), so any
    * pair of float32 elements is in the subset -- the S2 gate's
    * pos+color pairing was a bring-up restriction, not a marshaling
    * requirement. texquad (pos2+uv2) and pos3+color3 pairs land here. */
   const bool e0_f32 = e0->src_format == PIPE_FORMAT_R32G32_FLOAT ||
                       e0->src_format == PIPE_FORMAT_R32G32B32_FLOAT;
   const bool e1_f32 = e1->src_format == PIPE_FORMAT_R32G32_FLOAT ||
                       e1->src_format == PIPE_FORMAT_R32G32B32_FLOAT;
   return e0_f32 && e1_f32 &&
          key->num_outputs <= LP_LGPU_VS_NARROW_MAX_SLOTS;
}

void
lp_lgpu_vs_prepare(struct draw_context *draw,
                   const struct draw_llvm_variant_key *key,
                   const void *prog)
{
   struct lp_lgpu_vs_layout *layout = &lp_lgpu_vs_layout;
   memset(layout, 0, sizeof(*layout));
   layout->valid = true;
   layout->prog = (const struct lp_lgpu_program *)prog;
   /* vertex_element[] is a trailing flexible array sized by
    * nr_vertex_elements; copy only the entries the key carries
    * (the one-element B-VSGLOBAL branch has no second entry --
    * reading it would consume sampler-state bytes), bounded by
    * the attribute record the gate admitted. */
   layout->nr_elems =
      key->nr_vertex_elements < LP_LGPU_VS_MAX_INPUT_SLOTS
         ? key->nr_vertex_elements : LP_LGPU_VS_MAX_INPUT_SLOTS;
   layout->has_gs_or_tes = key->has_gs_or_tes;
   for (unsigned i = 0; i < layout->nr_elems; i++)
      layout->elems[i] = key->vertex_element[i];
   layout->pos_slot = (int)draw->vs.position_output;
   layout->pos_xlate_slot = -1;
   for (unsigned i = 0; i < LP_LGPU_VS_MAX_SLOTS; i++)
      layout->out_map[i] = -1;
   layout->clip_xy = key->clip_xy;
   layout->clip_z = key->clip_z;
   layout->clip_halfz = key->clip_halfz;
   /* Mirror native draw_llvm_generate exactly: the viewport
    * transform is bypassed for GS/TES (the position crosses to
    * TCS/GS in clip space), key->bypass_viewport, and a VS
    * writing gl_ViewportIndex -- in the last case the post-VS /
    * clip stages apply viewports[viewport_index], so applying
    * the transform here too would double-transform. */
   layout->bypass_viewport =
      key->has_gs_or_tes || key->bypass_viewport ||
      draw->vs.vertex_shader->info.writes_viewport_index;

   /* pos_slot < 0 is not poison by itself: a VS may write no
    * gl_Position at all (imageStore/SSBO side effects plus
    * gl_PointSize, the buffer_device_address .vert shape).
    * Native draw_llvm guards its clip-store/cliptest/viewport
    * block on pos != -1 and still stores the generic outputs;
    * the scatter below mirrors that. Poison is reserved for a
    * mismatch between the tgsi-info position slot and the NIR
    * VARYING_SLOT_POS variable, checked after the pairing. */
   if (!layout->prog ||
       draw->vs.vertex_shader->info.num_written_clipdistance != 0 ||
       draw->vs.vertex_shader->state.type != PIPE_SHADER_IR_NIR) {
      layout->poison = true;
      return;
   }

   /* Translator slots are NIR driver_locations; draw data[] slots
    * are tgsi-info output indices. Build the bridge from the NIR
    * output variables: position maps to draw->vs.position_output;
    * the remaining outputs pair up in order (driver_location order
    * against info order) — the same correspondence the native draw
    * codegen relies on. An array/struct output variable occupies
    * nir_variable_count_slots() consecutive slots on both sides
    * (B-VSGLOBAL: interface_matching struct[3] varyings admitted
    * by the one-element gate), so the pairing is per slot, not
    * per variable; counting variables poisoned those variants
    * into clip-all. The dual shape pairs per distinct slot:
    * component-packed variables share one driver_location
    * (location_frac components of one vec4 slot), so a slot
    * already claimed by a packed sibling keeps its mapping and
    * is not counted again -- claiming per variable-slot
    * over-counted the generic entries and poisoned the
    * interface_matching component-packed variants the same
    * way. Distinct driver_locations in NIR variable order pair
    * with generic info indices in order (nir_assign_io_var_
    * locations assigns dense ascending driver_locations and
    * info indices are driver_locations); a partially
    * overlapping packed array claims its unclaimed tail slots
    * in ascending order under the same argument. Poison only
    * on a distinct-count mismatch or table overflow. */
   nir_shader *nir = draw->vs.vertex_shader->state.ir.nir;
   const struct tgsi_shader_info *info = &draw->vs.vertex_shader->info;
   int generic_info[LP_LGPU_VS_MAX_SLOTS];
   unsigned n_generic_info = 0;
   for (unsigned i = 0; i < info->num_outputs; i++) {
      if ((int)i != layout->pos_slot && n_generic_info < LP_LGPU_VS_MAX_SLOTS)
         generic_info[n_generic_info++] = (int)i;
   }
   unsigned n_generic_nir = 0;
   nir_foreach_shader_out_variable(var, nir) {
      const unsigned dl = var->data.driver_location;
      const unsigned slots = nir_variable_count_slots(var, var->type);
      if (dl + slots > LP_LGPU_VS_MAX_SLOTS || slots == 0) {
         layout->poison = true;
         return;
      }
      if (var->data.location == VARYING_SLOT_POS) {
         if (slots != 1) {
            layout->poison = true;
            return;
         }
         layout->out_map[dl] = layout->pos_slot;
         layout->pos_xlate_slot = (int)dl;
      } else {
         for (unsigned k = 0; k < slots; k++) {
            if (layout->out_map[dl + k] >= 0)
               continue; /* claimed by a component-packed sibling */
            if (n_generic_nir >= n_generic_info) {
               layout->poison = true;
               return;
            }
            layout->out_map[dl + k] = generic_info[n_generic_nir++];
         }
      }
   }
   if ((layout->pos_slot < 0) != (layout->pos_xlate_slot < 0) ||
       n_generic_nir != n_generic_info) {
      layout->poison = true;
      return;
   }
   if (lp_lgpu_debug_enabled()) {
      fprintf(stderr, "lp_lgpu: VS prepare: pos draw slot %d, pos "
              "xlate slot %d, out_map [%d %d %d %d]\n",
              layout->pos_slot, layout->pos_xlate_slot,
              layout->out_map[0], layout->out_map[1],
              layout->out_map[2], layout->out_map[3]);
   }
}

/* Frustum clipmask with the native generate_clipmask conventions:
 * unordered comparisons, so NaN counts as clipped. */
static unsigned
lp_lgpu_clipmask(const struct lp_lgpu_vs_layout *layout, const float pos[4])
{
   unsigned mask = 0;
   const float x = pos[0], y = pos[1], z = pos[2], w = pos[3];
   if (layout->clip_xy) {
      if (!(x <= w))
         mask |= 1u << 0;
      if (!(0.0f <= x + w))
         mask |= 1u << 1;
      if (!(y <= w))
         mask |= 1u << 2;
      if (!(0.0f <= y + w))
         mask |= 1u << 3;
   }
   if (layout->clip_z) {
      if (layout->clip_halfz) {
         if (!(0.0f <= z))
            mask |= 1u << 4;
      } else {
         if (!(0.0f <= z + w))
            mask |= 1u << 4;
      }
      if (!(z <= w))
         mask |= 1u << 5;
   }
   return mask;
}

static void
lp_lgpu_vs_clip_all(struct vertex_header *io, unsigned count, unsigned stride)
{
   for (unsigned i = 0; i < count; i++) {
      struct vertex_header *vh =
         (struct vertex_header *)((uint8_t *)io + (size_t)i * stride);
      memset(vh, 0, stride);
      vh->clipmask = (1u << DRAW_TOTAL_CLIP_PLANES) - 1;
      vh->edgeflag = 1;
      vh->vertex_id = 0xFFFF;
   }
}

void
lp_lgpu_vs_set_native_jit(void *prog, void *native_jit)
{
   lp_lgpu_program_set_native_jit(prog, native_jit);
}

/* Pre-execution refusal fallback: a batch the shim cannot
 * publish (refused descriptor set, tex-table refusal, arena
 * or region exhaustion) or cannot marshal (poisoned layout,
 * slot/frame overflow) executes on the variant's retained
 * native JIT function, exactly the bounded refusal CS/FS
 * launches make, instead of dropping through clip-all. The
 * shim decides before any vertex side effect, so the native
 * function sees the batch untouched; the refusal is accounted
 * once per program as a publish decline.
 *
 * Defect-8 gate: a program that dereferences an app-supplied
 * device address (buffer device address / physical storage
 * buffer; global_addr_native_unsafe) must not run native --
 * the address value is GPU-form while the sim is enabled and
 * the native JIT would dereference it as a host pointer.
 * Ray-query programs likewise keep clip-all (the AS handle is
 * GPU-form and gallivm has no ray-query lowering to fall back
 * to). Descriptor-form programs (mutable descriptor buffers
 * included) read the app descriptor bytes through the native
 * resources, the same native path FS/CS refusals already
 * take, so no host pointer reaches a translated shader. */
static bool
lp_lgpu_vs_fallback(struct draw_vs_jit_context *context,
                    const struct lp_jit_resources *resources,
                    struct vertex_header *io,
                    const struct draw_vertex_buffer *vbuffers,
                    unsigned count, unsigned start, unsigned stride,
                    struct pipe_vertex_buffer *vertex_buffers,
                    unsigned instance_id, unsigned vertex_id_offset,
                    unsigned start_instance,
                    const unsigned *fetch_elts,
                    unsigned draw_id, unsigned view_id)
{
   const struct lp_lgpu_program *prog = lp_lgpu_vs_layout.prog;
   lp_lgpu_stage_publish_declined(
      (struct lp_lgpu_program *)prog, "VS");
   if (lp_lgpu_stage_native_fallback_safe(prog))
      return ((draw_jit_vert_func)prog->native_jit)(
         context, resources, io, vbuffers, count, start, stride,
         vertex_buffers, instance_id, vertex_id_offset, start_instance,
         fetch_elts, draw_id, view_id);
   lp_lgpu_vs_clip_all(io, count, stride);
   return true;
}

bool
lp_lgpu_vs_jit_func(struct draw_vs_jit_context *context,
                    const struct lp_jit_resources *resources,
                    struct vertex_header *io,
                    const struct draw_vertex_buffer *vbuffers,
                    unsigned count, unsigned start, unsigned stride,
                    struct pipe_vertex_buffer *vertex_buffers,
                    unsigned instance_id, unsigned vertex_id_offset,
                    unsigned start_instance,
                    const unsigned *fetch_elts,
                    unsigned draw_id, unsigned view_id)
{
   const struct lp_lgpu_vs_layout *layout = &lp_lgpu_vs_layout;
   if (lp_lgpu_debug_enabled()) {
      static bool once;
      if (!once) {
         once = true;
         fprintf(stderr, "lp_lgpu: VS shim running (prog %p, poison %d)\n",
                 (const void *)layout->prog, (int)layout->poison);
      }
   }
   if (!layout->valid || layout->poison || !layout->prog) {
      /* The install-site predicate and prepare() are meant to
       * keep admitted variants out of here; reaching it is a
       * shim bug. Fall back to the native JIT for the batch
       * (accounted) rather than clipping it. */
      return lp_lgpu_vs_fallback(context, resources, io, vbuffers, count, start,
                                 stride, vertex_buffers, instance_id,
                                 vertex_id_offset, start_instance, fetch_elts,
                                 draw_id, view_id);
   }
   const struct lp_lgpu_program *prog = layout->prog;
   const unsigned nr_in_slots = prog->nr_input_slots;
   const unsigned nr_out_slots = prog->nr_output_slots;
   if (nr_in_slots > LP_LGPU_VS_MAX_INPUT_SLOTS ||
       nr_out_slots > LP_LGPU_VS_MAX_SLOTS)
      return lp_lgpu_vs_fallback(context, resources, io, vbuffers, count, start,
                                 stride, vertex_buffers, instance_id,
                                 vertex_id_offset, start_instance, fetch_elts,
                                 draw_id, view_id);

   /* Stack provisioning for this launch (see the arena comment
    * above): stride from the measured frame, floor for ordinary
    * programs. The translator already declined frames past
    * LP_LGPU_VS_FRAME_MAX, so the cap check here is unreachable
    * by contract; it keeps the shim from ever running a frame
    * its arena does not cover if that contract is broken. An
    * allocation failure likewise drops the batch through the
    * clip-all fail-safe rather than running undersized. */
   if (prog->frame_size > LP_LGPU_VS_FRAME_MAX)
      return lp_lgpu_vs_fallback(context, resources, io, vbuffers, count, start,
                                 stride, vertex_buffers, instance_id,
                                 vertex_id_offset, start_instance, fetch_elts,
                                 draw_id, view_id);
   const size_t stack_per_lane =
      prog->frame_size > LP_LGPU_VS_STACK_FLOOR
         ? (size_t)((prog->frame_size + 15) & ~(size_t)15)
         : (size_t)LP_LGPU_VS_STACK_FLOOR;
   uint8_t *stack = lp_lgpu_stage_stack_arena(stack_per_lane,
                                              LP_LGPU_VS_STACK_FLOOR,
                                              LP_LGPU_WARP_WIDTH);
   if (!stack) {
      fprintf(stderr, "lp_lgpu: VS stack arena allocation failed\n");
      return lp_lgpu_vs_fallback(context, resources, io, vbuffers, count, start,
                                 stride, vertex_buffers, instance_id,
                                 vertex_id_offset, start_instance, fetch_elts,
                                 draw_id, view_id);
   }

   /* ISA section 9: VS a0 = param block pointer. a1/a2 are the
    * per-lane attribute / output record bases: GPU addresses in
    * the section 6 space, backed by the launch's region table.
    *
    * Param block (section 9 VS amendment, 2026-12-20, xlate
    * B-VSMEM + B-VSTEX): the VS block mirrors the CS buffer and
    * handle areas word-for-word under the LGPU_PARAM_VS_* words,
    * and this launch publishes them from the draw's own
    * lp_jit_resources (jit_resources[MESA_SHADER_VERTEX]) exactly
    * as the CS shim publishes a dispatch's: SSBO bases/sizes with
    * ptr-struct translated copies, constant bases through the
    * descriptor-set shadow (the CB1 heap copy translating record
    * bases), and -- when the program uses textures -- the resident
    * descriptor tables + handles from the shared builder. A
    * binding that cannot be published refuses the launch: the
    * refusal is accounted once per program and the batch falls
    * back to the variant's retained native JIT function
    * (lp_lgpu_vs_fallback), gated on the program not
    * dereferencing GPU-form device addresses. No descriptor
    * is ever fabricated. */
   uint32_t params[LGPU_PARAM_VS_WORDS];
   memset(params, 0, sizeof(params));
   struct lp_lgpu_launch_regions *lr = lp_lgpu_launch_begin();
   static const struct lp_lgpu_stage_param_words vs_words = {
      .ssbo_base_w = LGPU_PARAM_VS_SSBO_BASE_W,
      .ssbo_size_w = LGPU_PARAM_VS_SSBO_SIZE_W,
      .const_base_w = LGPU_PARAM_VS_CONST_BASE_W,
      .const_size_w = LGPU_PARAM_VS_CONST_SIZE_W,
      .img_table_base_w = LGPU_PARAM_VS_IMG_TABLE_BASE_W,
      .first_handle_w = LGPU_PARAM_VS_FIRST_HANDLE_W,
      .first_count_w = LGPU_PARAM_VS_FIRST_COUNT_W,
      .ext_handle_w = LGPU_PARAM_VS_EXT_HANDLE_W,
      .ext_count_w = LGPU_PARAM_VS_EXT_COUNT_W,
   };
   struct lp_lgpu_stage_publish pub;
   if (!lp_lgpu_stage_publish_params(prog, resources, params, &vs_words,
                                     lr, "VS", &pub)) {
      free(pub.heap_copy);
      free(pub.rt_copy);
      return lp_lgpu_vs_fallback(context, resources, io, vbuffers, count, start,
                                 stride, vertex_buffers, instance_id,
                                 vertex_id_offset, start_instance, fetch_elts,
                                 draw_id, view_id);
   }
   void *heap_copy = pub.heap_copy;
   void *rt_copy = pub.rt_copy;
   uint8_t *img_table = pub.img_table;
   uint8_t *samp_table = pub.samp_table;
   struct lp_lgpu_tex_ctx *tex_ctx = pub.tex_ctx;

   const uint32_t params_gpu =
      lp_lgpu_launch_add(lr, params, sizeof(params));
   const uint32_t stack_gpu = lp_lgpu_launch_add(
      lr, stack, LP_LGPU_WARP_WIDTH * stack_per_lane);
   if (!params_gpu || !stack_gpu) {
      free(heap_copy);
      free(rt_copy);
      return lp_lgpu_vs_fallback(context, resources, io, vbuffers, count, start,
                                 stride, vertex_buffers, instance_id,
                                 vertex_id_offset, start_instance, fetch_elts,
                                 draw_id, view_id);
   }
   /* Overflow floor, before any batch executes (diverged-79):
    * a registry grown past the launch table by earlier work
    * in the process routes the whole draw through the
    * accounted native fallback, as TCS/GS already do, never
    * clip-all silently. */
   lp_lgpu_launch_add_all(lr);
   if (lr->overflow) {
      free(heap_copy);
      free(rt_copy);
      return lp_lgpu_vs_fallback(context, resources, io, vbuffers, count, start,
                                 stride, vertex_buffers, instance_id,
                                 vertex_id_offset, start_instance, fetch_elts,
                                 draw_id, view_id);
   }

   bool any_clip = false;
   for (unsigned base = 0; base < count; base += LP_LGPU_WARP_WIDTH) {
      const unsigned n = count - base < LP_LGPU_WARP_WIDTH
                            ? count - base : LP_LGPU_WARP_WIDTH;
      float attrs[LP_LGPU_WARP_WIDTH][LP_LGPU_VS_MAX_INPUT_SLOTS * 4];
      float outs[LP_LGPU_WARP_WIDTH][LP_LGPU_VS_MAX_SLOTS * 4];
      struct lp_lgpu_vs_csr csr;
      struct lp_lgpu_warp_state w;

      memset(outs, 0, sizeof(outs));
      memset(&w, 0, sizeof(w));
      const uint32_t attrs_gpu =
         lp_lgpu_launch_add(lr, attrs, sizeof(attrs));
      const uint32_t outs_gpu =
         lp_lgpu_launch_add(lr, outs, sizeof(outs));
      if (!attrs_gpu || !outs_gpu) {
         /* Accounted whole-draw fallback, never silent
          * clip-all; a native rerun overwrites io in full. */
         free(heap_copy);
         free(rt_copy);
         return lp_lgpu_vs_fallback(context, resources, io, vbuffers,
                                    count, start, stride,
                                    vertex_buffers, instance_id,
                                    vertex_id_offset, start_instance,
                                    fetch_elts, draw_id, view_id);
      }
      lp_lgpu_launch_add_all(lr);
      if (lr->overflow) {
         free(heap_copy);
         free(rt_copy);
         return lp_lgpu_vs_fallback(context, resources, io, vbuffers,
                                    count, start, stride,
                                    vertex_buffers, instance_id,
                                    vertex_id_offset, start_instance,
                                    fetch_elts, draw_id, view_id);
      }
      csr.instance_id = instance_id;
      csr.base_instance = start_instance;
      csr.view_index = view_id;
      csr.draw_id = draw_id;
      csr.first_vertex = vertex_id_offset;
      for (unsigned i = 0; i < n; i++) {
         const unsigned vi = fetch_elts ? fetch_elts[base + i]
                                        : start + base + i;
         csr.vertex_id[i] = vi;
         /* Attribute record: one vec4 slot per input location,
          * missing components filled (0,0,0,1). */
         for (unsigned e = 0; e < nr_in_slots; e++) {
            float *rec = &attrs[i][e * 4];
            rec[0] = 0.0f; rec[1] = 0.0f; rec[2] = 0.0f; rec[3] = 1.0f;
            if (e >= layout->nr_elems)
               continue; /* unbacked input slot: (0,0,0,1) fill */
            const struct pipe_vertex_element *elem = &layout->elems[e];
            const struct util_format_description *desc =
               util_format_description(elem->src_format);
            unsigned ncomp = desc->nr_channels;
            if (ncomp > 4)
               ncomp = 4;
            /* Out-of-range fetch outcome: fetched components
             * read zero; only components the format does not
             * carry take the (0,0,1) conversion fill.  A
             * four-component format therefore reads
             * (0,0,0,0) out of range, not (0,0,0,1). */
            rec[3] = ncomp < 4 ? 1.0f : 0.0f;
            /* The gate restricts elements to float32 formats; copy
             * the raw float components verbatim. The address is
             * the native fetch's: buffer base + the binding's
             * buffer_offset + index * stride + src_offset (cf.
             * draw_llvm.c's buf_offset = vb_buffer_offset +
             * src_offset). The buffer_offset term was missing
             * here until the 2026-12-20 B-VSMEM landing exposed
             * it: every VS that could reach this fetch with a
             * non-zero binding offset previously declined at the
             * VS UBO gate, so the fetch never ran on such a draw. */
            const uint8_t *map =
               (const uint8_t *)vbuffers[elem->vertex_buffer_index].map;
            /* Robust vertex fetch bound, mirroring the native
             * draw fetch (draw_llvm.c buffer_size_adj): the
             * element at vi is in range only when
             * vi * stride < size - (blocksize - 1) -
             * (buffer_offset + src_offset), with underflow
             * making every index out of range.  A null vertex
             * buffer (robustness2 null descriptor) has no map
             * and size 0; an out-of-range index likewise must
             * not read past the buffer.  Both keep the fill
             * already in rec -- the robust fetch outcome with
             * format conversion applied to the components the
             * format does not carry. */
            const uint32_t vb_size =
               vbuffers[elem->vertex_buffer_index].size;
            const uint32_t buf_off =
               vertex_buffers[elem->vertex_buffer_index].buffer_offset +
               elem->src_offset;
            const uint32_t blocksize =
               util_format_get_blocksize(elem->src_format);
            uint32_t adj = 0;
            if (vb_size >= blocksize - 1 &&
                vb_size - (blocksize - 1) >= buf_off)
               adj = vb_size - (blocksize - 1) - buf_off;
            /* Instanced elements fetch the instance index, not
             * the vertex index, mirroring native draw_llvm:
             * start_instance + instance_id / divisor. The
             * robust bound applies to that index identically. */
            const unsigned fetch_idx =
               elem->instance_divisor
                  ? start_instance + instance_id / elem->instance_divisor
                  : vi;
            if (map &&
                (uint64_t)fetch_idx * elem->src_stride < adj)
               memcpy(rec, map + buf_off +
                      (size_t)fetch_idx * elem->src_stride,
                      ncomp * sizeof(float));
         }
         w.x[i][10] = params_gpu; /* a0 */
         w.x[i][11] = attrs_gpu +
                      (uint32_t)i * LP_LGPU_VS_MAX_INPUT_SLOTS * 4 * 4; /* a1 */
         w.x[i][12] = outs_gpu +
                      (uint32_t)i * LP_LGPU_VS_MAX_SLOTS * 4 * 4; /* a2 */
         w.x[i][13] = 16; /* a3: output slot stride (one vec4, ISA S9) */
         w.x[i][2] = stack_gpu +
                     (uint32_t)(i + 1) * (uint32_t)stack_per_lane; /* sp */
      }
      w.initial_mask = n == LP_LGPU_WARP_WIDTH
                          ? 0xFFFFFFFFu : ((1u << n) - 1);
      w.csr_read = lp_lgpu_vs_csr_read;
      w.csr_opaque = &csr;
      w.atomic_op = lp_lgpu_host_atomic;
      w.atomic_opaque = NULL;
      w.regions = lr->e;
      w.nr_regions = lr->n;
      w.region_cache = -1;
      w.stack_gpu_base = stack_gpu;
      w.stack_stride = (uint32_t)stack_per_lane;
      if (prog->uses_textures) {
         w.tex_op = lp_lgpu_tex_op;
         w.tex_opaque = tex_ctx;
         w.tex_img_table = img_table;
         w.tex_img_table_bytes =
            tex_ctx->nr_img_entries * LGPU_IMG_DESC_SIZE;
         w.tex_samp_table = samp_table;
         w.tex_samp_table_bytes =
            tex_ctx->nr_samp_entries * LGPU_SAMP_DESC_SIZE;
      }

      if (lp_lgpu_warp_run(&w, prog->words, prog->n_words) != 0) {
         if (w.fault_access)
            fprintf(stderr, "lp_lgpu: VS memory fault at pc=%u: %s at "
                    "GPU 0x%08x\n", w.fault_pc,
                    w.fault_access == LP_LGPU_FAULT_LOAD ? "load" :
                    w.fault_access == LP_LGPU_FAULT_STORE ? "store" : "amo",
                    w.fault_addr);
         else
            fprintf(stderr, "lp_lgpu: VS interpreter fault at pc=%u "
                    "word=0x%08x\n", w.fault_pc, w.fault_word);
         lp_lgpu_vs_clip_all(
            (struct vertex_header *)((uint8_t *)io + (size_t)base * stride),
            n, stride);
         any_clip = true;
         continue;
      }

      for (unsigned i = 0; i < n; i++) {
         struct vertex_header *vh = (struct vertex_header *)
            ((uint8_t *)io + (size_t)(base + i) * stride);
         memset(vh, 0, stride);
         vh->edgeflag = 1;      /* need_edgeflags is gated off */
         vh->vertex_id = 0xFFFF; /* UNDEFINED_VERTEX_ID, as the JIT writes */
         unsigned mask = 0;
         if (layout->pos_xlate_slot >= 0) {
            const float *pos = &outs[i][layout->pos_xlate_slot * 4];
            /* Native disables the clip test when GS/TES follows
             * (enable_cliptest in draw_llvm_generate): the
             * header clipmask is 0 and the return value reports
             * no clipping, whatever the clip-space position --
             * clipping here would drop vertices before TCS/GS.
             * clip_pos still carries the position verbatim. */
            mask = layout->has_gs_or_tes
                      ? 0 : lp_lgpu_clipmask(layout, pos);
            memcpy(vh->clip_pos, pos, 4 * sizeof(float));
            float *dpos = vh->data[layout->pos_slot];
            if (layout->bypass_viewport) {
               memcpy(dpos, pos, 4 * sizeof(float));
            } else {
               /* viewports[0], not viewports[view_id]: native
                * generate_viewport always reads viewport 0;
                * gl_ViewIndex selects the framebuffer layer, not
                * the viewport (a gl_ViewportIndex-writing VS
                * bypasses this transform entirely, above).
                * Indexing by view_id read unset or stale viewport
                * state for multiview draws and collapsed view 1. */
               const struct pipe_viewport_state *vp = &context->viewports[0];
               const float invw = 1.0f / pos[3];
               /* Match generate_viewport in draw_llvm.c exactly: the JIT
                * emits a fused multiply-add (lp_build_fmuladd), so the C
                * must use fmaf -- a separately rounded multiply and add
                * differ by 1 ulp and flip edge coverage in setup. */
               dpos[0] = fmaf(pos[0] * invw, vp->scale[0], vp->translate[0]);
               dpos[1] = fmaf(pos[1] * invw, vp->scale[1], vp->translate[1]);
               dpos[2] = fmaf(pos[2] * invw, vp->scale[2], vp->translate[2]);
               dpos[3] = invw;
            }
         }
         /* No-position VS (pos_xlate_slot < 0): mask stays 0 and
          * clip_pos stays zero from the memset, mirroring native
          * draw_llvm's pos == -1 arm (clipmask = zero, no
          * clip-store/cliptest/viewport); the generic outputs
          * below (gl_PointSize et al.) still scatter. No position
          * is invented. */
         vh->clipmask = mask;
         for (unsigned s = 0; s < nr_out_slots; s++) {
            if ((int)s == layout->pos_xlate_slot)
               continue;
            const int draw_slot = layout->out_map[s];
            if (draw_slot < 0)
               continue;
            memcpy(vh->data[draw_slot], &outs[i][s * 4], 4 * sizeof(float));
         }
         any_clip = any_clip || mask != 0;
      }
   }
   free(heap_copy);
   free(rt_copy);
   return any_clip;
}
