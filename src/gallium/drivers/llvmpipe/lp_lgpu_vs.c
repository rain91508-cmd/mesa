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
 * Supported subset (lp_lgpu_vs_variant_supported): either exactly
 * two non-instanced float32 vertex elements (R32G32_FLOAT /
 * R32G32B32_FLOAT in any pairing, the S1/S2+M2 subset), or --
 * B-VSGLOBAL widening -- exactly one non-instanced float32
 * element (R32/R32G32/R32G32B32/R32G32B32A32_FLOAT) with no
 * vertex-color clamping and at most LP_LGPU_VS_MAX_SLOTS
 * outputs, or -- zero-element widening -- no vertex elements at
 * all under the same clamping/output bounds (the fullscreen-
 * triangle and gl_VertexIndex-sourced VS shapes; gl_Position
 * itself is optional in every branch -- see the no-position
 * prepare/scatter below); no GS/TES, no edgeflags, no
 * user clip planes in any branch. Translation success is an
 * additional gate. Every other variant keeps the native JIT.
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

#define LP_LGPU_VS_MAX_SLOTS 8
/* Per-lane stack, provisioned from the program's measured entry
 * frame (lp_lgpu_program.frame_size) as the CS shim provisions
 * its arena: the per-lane stride of a launch is
 * max(LP_LGPU_VS_STACK_FLOOR, align16(frame_size)), so a frame
 * can never alias the neighbouring lane's slice, and the
 * translator's LP_LGPU_VS_FRAME_MAX cap (lp_lgpu_nir.h) bounds
 * the stride. The floor keeps the pre-existing 2 KiB window for
 * ordinary programs bit-for-bit. One warp is resident per
 * thread at a time (the jit_func loop reuses the arena warp by
 * warp), so the arena is one warp wide and is retained at its
 * high-water mark: 64 KiB for ordinary programs, 32 x frame
 * for a large-frame program, at most 32 x 256 KiB = 8 MiB per
 * thread at the cap -- the FS shim's fixed per-thread stack.
 * Capacity doubles on growth, so retained capacity stays below
 * twice the largest need. A replaced arena is retired, never
 * freed: its GPU region stays registered for the life of the
 * process (lp_lgpu.c), so freeing it would leave a registered
 * region naming dead host memory. */
#define LP_LGPU_VS_STACK_FLOOR 2048
static _Thread_local uint8_t *lp_lgpu_vs_stack;
static _Thread_local size_t lp_lgpu_vs_stack_cap; /* bytes */

static uint8_t *
lp_lgpu_vs_stack_arena(size_t stack_per_lane)
{
   const size_t need = LP_LGPU_WARP_WIDTH * stack_per_lane;
   if (lp_lgpu_vs_stack && lp_lgpu_vs_stack_cap >= need)
      return lp_lgpu_vs_stack;
   size_t cap = lp_lgpu_vs_stack_cap
                   ? lp_lgpu_vs_stack_cap
                   : LP_LGPU_WARP_WIDTH * LP_LGPU_VS_STACK_FLOOR;
   while (cap < need)
      cap *= 2;
   uint8_t *arena = aligned_alloc(16, cap);
   if (!arena)
      return NULL;
   lp_lgpu_vs_stack = arena; /* previous arena retired, see above */
   lp_lgpu_vs_stack_cap = cap;
   return arena;
}

struct lp_lgpu_vs_layout {
   bool valid;
   bool poison;             /**< prepare found an out-of-subset fact */
   struct pipe_vertex_element elems[2];
   unsigned nr_elems;       /**< valid entries in elems[] (<= 2) */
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

bool
lp_lgpu_vs_variant_supported(const struct draw_llvm_variant_key *key)
{
   if (key->has_gs_or_tes || key->need_edgeflags || key->clip_user)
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
             key->num_outputs <= LP_LGPU_VS_MAX_SLOTS;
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
             key->num_outputs <= LP_LGPU_VS_MAX_SLOTS;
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
   return e0_f32 && e1_f32;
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
    * reading it would consume sampler-state bytes). */
   layout->nr_elems = key->nr_vertex_elements < 2
                         ? key->nr_vertex_elements : 2;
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
    * transform is bypassed for GS/TES (gated off above, kept so
    * the invariant is exact), key->bypass_viewport, and a VS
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
   ((struct lp_lgpu_program *)prog)->vs_native_jit = native_jit;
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
   if (prog && !prog->publish_declined_reported) {
      ((struct lp_lgpu_program *)prog)->publish_declined_reported = true;
      lp_lgpu_acct_declined("VS", "publish");
   }
   if (prog && prog->vs_native_jit &&
       !prog->global_addr_native_unsafe && !prog->uses_ray_queries)
      return ((draw_jit_vert_func)prog->vs_native_jit)(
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
   if (nr_in_slots > 2 || nr_out_slots > LP_LGPU_VS_MAX_SLOTS)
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
   uint8_t *stack = lp_lgpu_vs_stack_arena(stack_per_lane);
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
   bool publish_failed = false;
   void *heap_copy = NULL;
   void *rt_copy = NULL;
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
            if (rt_copy) {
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
                     rt_copy = copy;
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
      params[LGPU_PARAM_VS_SSBO_BASE_W + i] = gpu;
      params[LGPU_PARAM_VS_SSBO_SIZE_W + i] =
         resources->ssbos[i].num_elements;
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
            gpu = lp_lgpu_launch_add_heap(lr, host, bytes, &heap_copy);
         if (!gpu && !publish_failed)
            gpu = lp_lgpu_launch_add(lr, host, bytes);
         if (!gpu)
            publish_failed = true;
      }
      if (getenv("LGPU_DEBUG"))
         fprintf(stderr, "lp_lgpu: VS CB%u host %p bytes %zu gpu "
                         "0x%x failed %d\n", i, (const void *)host,
                 bytes, gpu, publish_failed);
      params[LGPU_PARAM_VS_CONST_BASE_W + i] = gpu;
      params[LGPU_PARAM_VS_CONST_SIZE_W + i] =
         resources->constants[i].num_elements;
   }

   /* Handle area: when the program uses textures, publish the
    * resident tables + handles at the VS words with the builder
    * shared with the FS/CS shims. Index-form slots are refused by
    * the builder without launch unit states (the draw variant key
    * publishes none to this shim; the VS texture population is
    * descriptor-form), and fb-output slots cannot occur at VS. */
   uint8_t *img_table = NULL;
   uint8_t *samp_table = NULL;
   struct lp_lgpu_tex_ctx *tex_ctx = NULL;
   if (!publish_failed && prog->uses_textures) {
      static __thread uint8_t *tls_img_table;
      if (!tls_img_table)
         tls_img_table = malloc(LP_LGPU_TEX_IMG_TABLE_BYTES);
      img_table = tls_img_table;
      static __thread uint8_t *tls_samp_table;
      if (!tls_samp_table)
         tls_samp_table = malloc(LP_LGPU_TEX_SAMP_TABLE_BYTES);
      samp_table = tls_samp_table;
      static __thread struct lp_lgpu_tex_ctx *tls_tex_ctx;
      if (!tls_tex_ctx)
         tls_tex_ctx = calloc(1, sizeof(*tls_tex_ctx));
      tex_ctx = tls_tex_ctx;
      if (!img_table || !samp_table || !tex_ctx ||
          !lp_lgpu_tex_build_tables(prog, resources, NULL, NULL,
                                     LGPU_PARAM_VS_IMG_TABLE_BASE_W,
                                     LGPU_PARAM_VS_FIRST_HANDLE_W,
                                     LGPU_PARAM_VS_FIRST_COUNT_W,
                                     LGPU_PARAM_VS_EXT_HANDLE_W,
                                     LGPU_PARAM_VS_EXT_COUNT_W,
                                     params, tex_ctx,
                                     img_table, samp_table, lr)) {
         fprintf(stderr, "lp_lgpu: VS tex table build failed\n");
         publish_failed = true;
      }
   }
   if (publish_failed) {
      free(heap_copy);
      free(rt_copy);
      return lp_lgpu_vs_fallback(context, resources, io, vbuffers, count, start,
                                 stride, vertex_buffers, instance_id,
                                 vertex_id_offset, start_instance, fetch_elts,
                                 draw_id, view_id);
   }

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

   bool any_clip = false;
   for (unsigned base = 0; base < count; base += LP_LGPU_WARP_WIDTH) {
      const unsigned n = count - base < LP_LGPU_WARP_WIDTH
                            ? count - base : LP_LGPU_WARP_WIDTH;
      float attrs[LP_LGPU_WARP_WIDTH][2 * 4];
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
         lp_lgpu_vs_clip_all(
            (struct vertex_header *)((uint8_t *)io + (size_t)base * stride),
            n, stride);
         any_clip = true;
         continue;
      }
      lp_lgpu_launch_add_all(lr);
      if (lr->overflow) {
         lp_lgpu_vs_clip_all(
            (struct vertex_header *)((uint8_t *)io + (size_t)base * stride),
            n, stride);
         any_clip = true;
         continue;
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
            if (map && (uint32_t)(vi * elem->src_stride) < adj)
               memcpy(rec, map + buf_off +
                      (size_t)vi * elem->src_stride,
                      ncomp * sizeof(float));
         }
         w.x[i][10] = params_gpu; /* a0 */
         w.x[i][11] = attrs_gpu + (uint32_t)i * 2 * 4 * 4; /* a1 */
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
            mask = lp_lgpu_clipmask(layout, pos);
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
