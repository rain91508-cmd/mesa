/*
 * lp_lgpu_vs.c — LGPU vertex-shader shim (Mesa LGPU sim plan, S1).
 *
 * Drop-in replacement for draw_jit_vert_func on supported variants
 * when LGPU_SIM is set (substituted in draw_llvm.c). The draw JIT
 * context carries no vertex-element layout, so
 * lp_lgpu_vs_prepare() — called from the fetch/shade pipeline
 * immediately before jit_func — stashes the layout in thread-local
 * storage.
 *
 * Per batch of up to 32 vertices the shim marshals llvmpipe's vertex
 * data into the ISA spec section 9 VS ABI (a1 = attribute record,
 * a2 = output slot, a3 = record stride), runs the S1 Xlgpu vertex
 * shader on the warp interpreter, and scatters results back into
 * vertex_header records exactly as the native JIT does: clip_pos
 * holds the clip-space position, data[position_output] holds the
 * viewport-transformed position (or the raw position when the variant
 * bypasses the viewport transform), the header word carries the
 * frustum clipmask computed with the same unordered comparisons as
 * draw's generate_clipmask, and the return value reports whether any
 * vertex needs the clip pipeline.
 *
 * S1 supported subset (lp_lgpu_vs_variant_supported): exactly two
 * non-instanced vertex elements — one R32G32_FLOAT (position) and
 * one R32G32B32_FLOAT (color), in either order — no GS/TES, no
 * edgeflags, no user clip planes. The S1 record layout shared by the
 * attribute record and the output slot is 32 bytes: vec4 position at
 * offset 0, vec4 color at offset 16.
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "pipe/p_state.h"

#include "draw/draw_context.h"
#include "draw/draw_llvm.h"
#include "draw/draw_private.h"
#include "draw/draw_vertex_header.h"

#include "lp_lgpu.h"
#include "lp_lgpu_interp.h"
#include "lp_lgpu_shaders.h"

#define LGPU_CSR_LANEID    0x8C0
#define LGPU_CSR_VERTEXID  0x8D6
#define LGPU_CSR_INSTANCEID 0x8D7
#define LGPU_CSR_WARPWIDTH 0x8E0
#define LGPU_CSR_STAGE     0x8E1
#define LGPU_CSR_SLMSIZE   0x8E2

#define LP_LGPU_VS_RECORD_BYTES 32

struct lp_lgpu_vs_layout {
   bool valid;
   bool poison;             /**< prepare found an out-of-subset fact */
   unsigned pos_elem;       /**< vertex_element index of the position */
   unsigned color_elem;     /**< vertex_element index of the color */
   struct pipe_vertex_element elems[2];
   int pos_slot;
   int color_slot;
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
};

static bool
lp_lgpu_vs_csr_read(void *opaque, unsigned lane, uint32_t csr, uint64_t *value)
{
   struct lp_lgpu_vs_csr *c = opaque;
   switch (csr) {
   case LGPU_CSR_LANEID:     *value = lane; return true;
   case LGPU_CSR_VERTEXID:   *value = c->vertex_id[lane]; return true;
   case LGPU_CSR_INSTANCEID: *value = c->instance_id; return true;
   case LGPU_CSR_WARPWIDTH:  *value = LP_LGPU_WARP_WIDTH; return true;
   case LGPU_CSR_STAGE:      *value = 0; /* STAGE_VS */ return true;
   case LGPU_CSR_SLMSIZE:    *value = 0; return true;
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
   if (key->nr_vertex_elements != 2 || key->has_gs_or_tes ||
       key->need_edgeflags || key->clip_user)
      return false;
   const struct pipe_vertex_element *e0 = &key->vertex_element[0];
   const struct pipe_vertex_element *e1 = &key->vertex_element[1];
   if (e0->instance_divisor || e1->instance_divisor)
      return false;
   const bool e0_pos = e0->src_format == PIPE_FORMAT_R32G32_FLOAT;
   const bool e1_pos = e1->src_format == PIPE_FORMAT_R32G32_FLOAT;
   const bool e0_col = e0->src_format == PIPE_FORMAT_R32G32B32_FLOAT;
   const bool e1_col = e1->src_format == PIPE_FORMAT_R32G32B32_FLOAT;
   return (e0_pos && e1_col) || (e1_pos && e0_col);
}

void
lp_lgpu_vs_prepare(struct draw_context *draw,
                   const struct draw_llvm_variant_key *key)
{
   struct lp_lgpu_vs_layout *layout = &lp_lgpu_vs_layout;
   memset(layout, 0, sizeof(*layout));
   layout->valid = true;
   layout->elems[0] = key->vertex_element[0];
   layout->elems[1] = key->vertex_element[1];
   layout->pos_elem =
      key->vertex_element[0].src_format == PIPE_FORMAT_R32G32_FLOAT ? 0 : 1;
   layout->color_elem = 1 - layout->pos_elem;
   layout->pos_slot = (int)draw->vs.position_output;
   layout->color_slot = -1;
   {
      const struct tgsi_shader_info *info = &draw->vs.vertex_shader->info;
      if (info->num_outputs == 2) {
         for (unsigned i = 0; i < info->num_outputs; i++) {
            if ((int)i != layout->pos_slot)
               layout->color_slot = (int)i;
         }
      }
   }
   layout->clip_xy = key->clip_xy;
   layout->clip_z = key->clip_z;
   layout->clip_halfz = key->clip_halfz;
   layout->bypass_viewport = key->bypass_viewport;
   if (layout->pos_slot < 0 || layout->color_slot < 0 ||
       draw->vs.vertex_shader->info.num_written_clipdistance != 0)
      layout->poison = true;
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
   if (!layout->valid || layout->poison) {
      /* Unreachable given the variant gating plus the prepare hook;
       * fail safe by clipping the whole batch. */
      lp_lgpu_vs_clip_all(io, count, stride);
      return true;
   }

   bool any_clip = false;
   const struct pipe_vertex_element *pos_elem = &layout->elems[layout->pos_elem];
   const struct pipe_vertex_element *col_elem = &layout->elems[layout->color_elem];
   const uint8_t *pos_map =
      (const uint8_t *)vbuffers[pos_elem->vertex_buffer_index].map;
   const uint8_t *col_map =
      (const uint8_t *)vbuffers[col_elem->vertex_buffer_index].map;
   const unsigned pos_stride = pos_elem->src_stride;
   const unsigned col_stride = col_elem->src_stride;

   for (unsigned base = 0; base < count; base += LP_LGPU_WARP_WIDTH) {
      const unsigned n = count - base < LP_LGPU_WARP_WIDTH
                            ? count - base : LP_LGPU_WARP_WIDTH;
      float attrs[LP_LGPU_WARP_WIDTH][8];
      float outs[LP_LGPU_WARP_WIDTH][8];
      struct lp_lgpu_vs_csr csr;
      struct lp_lgpu_warp_state w;

      memset(outs, 0, sizeof(outs));
      memset(&w, 0, sizeof(w));
      csr.instance_id = instance_id;
      for (unsigned i = 0; i < n; i++) {
         const unsigned vi = fetch_elts ? fetch_elts[base + i]
                                        : start + base + i;
         csr.vertex_id[i] = vi;
         float *rec = attrs[i];
         rec[0] = rec[1] = rec[2] = 0.0f;
         rec[3] = 1.0f;
         rec[4] = rec[5] = rec[6] = 0.0f;
         rec[7] = 1.0f;
         memcpy(&rec[0], pos_map + (size_t)vi * pos_stride +
                pos_elem->src_offset, 2 * sizeof(float));
         memcpy(&rec[4], col_map + (size_t)vi * col_stride +
                col_elem->src_offset, 3 * sizeof(float));
         w.x[i][11] = (uint64_t)(uintptr_t)&attrs[i][0]; /* a1 */
         w.x[i][12] = (uint64_t)(uintptr_t)&outs[i][0];  /* a2 */
         w.x[i][13] = LP_LGPU_VS_RECORD_BYTES;           /* a3 */
      }
      w.initial_mask = n == LP_LGPU_WARP_WIDTH
                          ? 0xFFFFFFFFu : ((1u << n) - 1);
      w.csr_read = lp_lgpu_vs_csr_read;
      w.csr_opaque = &csr;

      if (lp_lgpu_warp_run(&w, lgpu_s1_vs, LGPU_S1_VS_LEN) != 0) {
         fprintf(stderr, "lp_lgpu: VS interpreter fault at pc=%u word=0x%08x\n",
                 w.fault_pc, w.fault_word);
         lp_lgpu_vs_clip_all(
            (struct vertex_header *)((uint8_t *)io + (size_t)base * stride),
            n, stride);
         any_clip = true;
         continue;
      }

      for (unsigned i = 0; i < n; i++) {
         struct vertex_header *vh = (struct vertex_header *)
            ((uint8_t *)io + (size_t)(base + i) * stride);
         const float *pos = &outs[i][0];
         const float *col = &outs[i][4];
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
         memcpy(vh->data[layout->color_slot], col, 4 * sizeof(float));
         any_clip = any_clip || mask != 0;
      }
   }
   return any_clip;
}
