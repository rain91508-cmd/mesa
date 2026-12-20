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
 *   a0 = param block pointer (zeroed placeholder; the S2 translator
 *        declines shaders that read the param block)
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
 * S2 supported subset (lp_lgpu_vs_variant_supported, unchanged from
 * S1): exactly two non-instanced vertex elements — one R32G32_FLOAT
 * and one R32G32B32_FLOAT in either order — no GS/TES, no edgeflags,
 * no user clip planes. Translation success is an additional gate.
 */

#include <math.h>
#include <stdio.h>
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

#include "lp_lgpu.h"
#include "lp_lgpu_interp.h"
#include "lp_lgpu_nir.h"
#include "lgpu_enc.h"

#define LP_LGPU_VS_MAX_SLOTS 8
/* Fixed per-lane stack. The translator declines VS programs whose
 * entry frame exceeds LP_LGPU_VS_FRAME_MAX (lp_lgpu_nir.h), so
 * this always covers the frame of any program the shim is handed;
 * before that bound existed, an oversized VS frame would have
 * aliased the neighbouring lane's slice of this array. */
#define LP_LGPU_STACK_PER_LANE LP_LGPU_VS_FRAME_MAX
static _Thread_local _Alignas(16)
   uint8_t lp_lgpu_vs_stack[LP_LGPU_WARP_WIDTH * LP_LGPU_STACK_PER_LANE];

struct lp_lgpu_vs_layout {
   bool valid;
   bool poison;             /**< prepare found an out-of-subset fact */
   struct pipe_vertex_element elems[2];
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

/* Capture mode (LGPU_CAPTURE env), mirroring lp_lgpu_fs.c: the
 * block pipeline's COMP runs the ICD in this mode to extract word
 * streams; subset widenings for capture live behind it. */
static bool
lp_lgpu_vs_capture_mode(void)
{
   static int cached = -1;
   if (cached < 0)
      cached = getenv("LGPU_CAPTURE") != NULL ? 1 : 0;
   return cached != 0;
}

bool
lp_lgpu_vs_variant_supported(const struct draw_llvm_variant_key *key)
{
   /* M3 widening (block-validation phase): a zero-element VS
    * sources everything from system values (gl_VertexIndex) and
    * marshals trivially -- nr_in_slots is 0, so the fetch loop in
    * the jit func never touches an element or a vertex buffer.
    * Admitted under LGPU_CAPTURE only, mirroring the M2 FS
    * widening discipline; the block GEOM/SH path is the gate. */
   if (key->nr_vertex_elements == 0 && lp_lgpu_vs_capture_mode() &&
       !key->has_gs_or_tes && !key->need_edgeflags && !key->clip_user)
      return true;
   if (key->nr_vertex_elements != 2 || key->has_gs_or_tes ||
       key->need_edgeflags || key->clip_user)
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
   layout->elems[0] = key->vertex_element[0];
   layout->elems[1] = key->vertex_element[1];
   layout->pos_slot = (int)draw->vs.position_output;
   layout->pos_xlate_slot = -1;
   for (unsigned i = 0; i < LP_LGPU_VS_MAX_SLOTS; i++)
      layout->out_map[i] = -1;
   layout->clip_xy = key->clip_xy;
   layout->clip_z = key->clip_z;
   layout->clip_halfz = key->clip_halfz;
   layout->bypass_viewport = key->bypass_viewport;

   if (!layout->prog || layout->pos_slot < 0 ||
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
    * codegen relies on. */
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
      if (dl >= LP_LGPU_VS_MAX_SLOTS) {
         layout->poison = true;
         return;
      }
      if (var->data.location == VARYING_SLOT_POS) {
         layout->out_map[dl] = layout->pos_slot;
         layout->pos_xlate_slot = (int)dl;
      } else {
         if (n_generic_nir >= n_generic_info) {
            layout->poison = true;
            return;
         }
         layout->out_map[dl] = generic_info[n_generic_nir++];
      }
   }
   if (layout->pos_xlate_slot < 0 ||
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
      /* Unreachable given the variant gating plus the prepare hook;
       * fail safe by clipping the whole batch. */
      lp_lgpu_vs_clip_all(io, count, stride);
      return true;
   }
   const struct lp_lgpu_program *prog = layout->prog;
   const unsigned nr_in_slots = prog->nr_input_slots;
   const unsigned nr_out_slots = prog->nr_output_slots;
   if (nr_in_slots > 2 || nr_out_slots > LP_LGPU_VS_MAX_SLOTS) {
      lp_lgpu_vs_clip_all(io, count, stride);
      return true;
   }

   /* ISA section 9: VS a0 = param block pointer (zeroed placeholder;
    * the translator declines param-block readers). a1/a2 are the
    * per-lane attribute / output record bases: GPU addresses in
    * the section 6 space, backed by the launch's region table. */
   static const float params[16] = { 0 };
   struct lp_lgpu_launch_regions *lr = lp_lgpu_launch_begin();
   const uint32_t params_gpu =
      lp_lgpu_launch_add(lr, params, sizeof(params));
   const uint32_t stack_gpu =
      lp_lgpu_launch_add(lr, lp_lgpu_vs_stack, sizeof(lp_lgpu_vs_stack));
   if (!params_gpu || !stack_gpu) {
      lp_lgpu_vs_clip_all(io, count, stride);
      return true;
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
      for (unsigned i = 0; i < n; i++) {
         const unsigned vi = fetch_elts ? fetch_elts[base + i]
                                        : start + base + i;
         csr.vertex_id[i] = vi;
         /* Attribute record: one vec4 slot per input location,
          * missing components filled (0,0,0,1). */
         for (unsigned e = 0; e < nr_in_slots; e++) {
            float *rec = &attrs[i][e * 4];
            rec[0] = 0.0f; rec[1] = 0.0f; rec[2] = 0.0f; rec[3] = 1.0f;
            const struct pipe_vertex_element *elem = &layout->elems[e];
            const struct util_format_description *desc =
               util_format_description(elem->src_format);
            unsigned ncomp = desc->nr_channels;
            if (ncomp > 4)
               ncomp = 4;
            /* The gate restricts elements to float32 formats; copy
             * the raw float components verbatim. */
            const uint8_t *map =
               (const uint8_t *)vbuffers[elem->vertex_buffer_index].map;
            memcpy(rec, map + (size_t)vi * elem->src_stride +
                   elem->src_offset, ncomp * sizeof(float));
         }
         w.x[i][10] = params_gpu; /* a0 */
         w.x[i][11] = attrs_gpu + (uint32_t)i * 2 * 4 * 4; /* a1 */
         w.x[i][12] = outs_gpu +
                      (uint32_t)i * LP_LGPU_VS_MAX_SLOTS * 4 * 4; /* a2 */
         w.x[i][13] = 16; /* a3: output slot stride (one vec4, ISA S9) */
         w.x[i][2] = stack_gpu +
                     (uint32_t)(i + 1) * LP_LGPU_STACK_PER_LANE; /* sp */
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
      w.stack_stride = LP_LGPU_STACK_PER_LANE;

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
         const float *pos = &outs[i][layout->pos_xlate_slot * 4];
         const unsigned mask = lp_lgpu_clipmask(layout, pos);
         memset(vh, 0, stride);
         vh->clipmask = mask;
         vh->edgeflag = 1;      /* need_edgeflags is gated off */
         vh->vertex_id = 0xFFFF; /* UNDEFINED_VERTEX_ID, as the JIT writes */
         memcpy(vh->clip_pos, pos, 4 * sizeof(float));
         float *dpos = vh->data[layout->pos_slot];
         if (layout->bypass_viewport) {
            memcpy(dpos, pos, 4 * sizeof(float));
         } else {
            const struct pipe_viewport_state *vp = &context->viewports[view_id];
            const float invw = 1.0f / pos[3];
            /* Match generate_viewport in draw_llvm.c exactly: the JIT
             * emits a fused multiply-add (lp_build_fmuladd), so the C
             * must use fmaf — a separately rounded multiply and add
             * differ by 1 ulp and flip edge coverage in setup. */
            dpos[0] = fmaf(pos[0] * invw, vp->scale[0], vp->translate[0]);
            dpos[1] = fmaf(pos[1] * invw, vp->scale[1], vp->translate[1]);
            dpos[2] = fmaf(pos[2] * invw, vp->scale[2], vp->translate[2]);
            dpos[3] = invw;
         }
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
   return any_clip;
}
