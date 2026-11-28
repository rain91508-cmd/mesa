/*
 * lp_lgpu_fs.c — LGPU fragment-shader shim (Mesa LGPU sim plan, S2).
 *
 * Drop-in replacement for lp_jit_frag_func on supported variants when
 * LGPU_SIM is set (substituted in lp_state_fs.c, only when the
 * variant's NIR translated successfully — see lp_lgpu_nir.c). The
 * rasterizer call sites (lp_rast_priv.h / lp_rast.c) hand the current
 * variant's translated program to lp_lgpu_fs_prepare() immediately
 * before invoking the JIT pointer, on the same rasterizer thread.
 *
 * Per stamp the shim runs the translated Xlgpu program on the warp
 * interpreter with one stamp (16 lanes) per warp: it fills the interp
 * coefficient channel from the JIT's a0/dadx/dady arrays (flat
 * channel index = input_slot*4 + component, position slot excluded —
 * the arrays' slot 0 is position, so shader channel attr lives at
 * coefficient index attr + 4; the perspective w plane is coefficient
 * slot 0 channel 3, passed as a dedicated triple), then commits the
 * rtwrite results through the same color buffers the JIT code writes.
 *
 * S2 supported subset (lp_lgpu_fs_variant_supported, unchanged from
 * S1): a single R8G8B8A8_UNORM color buffer, no depth/stencil, no
 * blending, no alpha test, no MSAA, no occlusion query. Translation
 * success is an additional gate at variant creation.
 */

#include <stdio.h>
#include <string.h>

#include "pipe/p_state.h"
#include "util/format/u_format.h"

#include "lp_jit.h"
#include "lp_state_fs.h"

#include "lp_lgpu.h"
#include "lp_lgpu_interp.h"
#include "lp_lgpu_nir.h"
#include "lgpu_enc.h"

/* Per-lane stack for translated code (function calls / spills). The
 * interpreter addresses host memory by identity, so a plain buffer
 * works; 2 KiB per lane is far above the translated shaders' frames. */
#define LP_LGPU_STACK_PER_LANE 2048
static _Thread_local _Alignas(16)
   uint8_t lp_lgpu_fs_stack[LP_LGPU_WARP_WIDTH * LP_LGPU_STACK_PER_LANE];

/* The current variant's program, set by lp_lgpu_fs_prepare() on the
 * rasterizer thread immediately before the frag func runs. */
static _Thread_local const struct lp_lgpu_program *lp_lgpu_fs_prog;

void
lp_lgpu_fs_prepare(const void *prog)
{
   lp_lgpu_fs_prog = (const struct lp_lgpu_program *)prog;
}

struct lp_lgpu_fs_csr {
   uint32_t pix_x[LP_LGPU_WARP_WIDTH];
   uint32_t pix_y[LP_LGPU_WARP_WIDTH];
   uint32_t facing;
};

static bool
lp_lgpu_fs_csr_read(void *opaque, unsigned lane, uint32_t csr, uint64_t *value)
{
   struct lp_lgpu_fs_csr *c = opaque;
   switch (csr) {
   case LGPU_CSR_LANEID:    *value = lane; return true;
   case LGPU_CSR_PIX_X:     *value = c->pix_x[lane]; return true;
   case LGPU_CSR_PIX_Y:     *value = c->pix_y[lane]; return true;
   case LGPU_CSR_PRIMID:    *value = 0; return true;
   case LGPU_CSR_SAMPLEID:  *value = 0; return true;
   case LGPU_CSR_FACING:    *value = c->facing; return true;
   case LGPU_CSR_HELPER:    *value = 0; return true;
   case LGPU_CSR_WARPWIDTH: *value = LP_LGPU_WARP_WIDTH; return true;
   case LGPU_CSR_STAGE:     *value = 1; /* STAGE_FS */ return true;
   case LGPU_CSR_SLMSIZE:   *value = 0; return true;
   default:
      /* Remaining identity CSRs (tid/wgid/warpid/coreid/sliceid) read
       * as zero; anything else is unimplemented. */
      if (csr >= 0x8C0 && csr <= 0x8CF) {
         *value = 0;
         return true;
      }
      return false;
   }
}

bool
lp_lgpu_fs_variant_supported(const struct lp_fragment_shader_variant_key *key)
{
   return key->nr_cbufs == 1 &&
          key->cbuf_format[0] == PIPE_FORMAT_R8G8B8A8_UNORM &&
          key->zsbuf_format == PIPE_FORMAT_NONE &&
          key->cbuf_nr_samples[0] == 1 &&
          !key->multisample &&
          !key->depth.enabled &&
          !key->alpha.enabled &&
          !key->blend.logicop_enable &&
          !key->blend.alpha_to_coverage &&
          !key->blend.rt[0].blend_enable &&
          key->blend.rt[0].colormask == PIPE_MASK_RGBA &&
          !key->occlusion_count;
}

void
lp_lgpu_frag_func(const struct lp_jit_context *context,
                  const struct lp_jit_resources *res,
                  uint32_t x, uint32_t y, uint32_t facing,
                  const void *a0, const void *dadx, const void *dady,
                  uint8_t **color, uint8_t *depth,
                  uint64_t mask0, uint64_t mask1,
                  struct lp_jit_thread_data *thread_data,
                  unsigned *stride, unsigned depth_stride,
                  unsigned *color_sample_stride,
                  unsigned depth_sample_stride)
{
   const struct lp_lgpu_program *prog = lp_lgpu_fs_prog;
   if (lp_lgpu_debug_enabled()) {
      static bool once;
      if (!once) {
         once = true;
         fprintf(stderr, "lp_lgpu: FS shim running (prog %p)\n",
                 (const void *)prog);
      }
   }
   if (!prog) {
      /* Unreachable: the shim is only installed on variants whose
       * translation succeeded, and prepare() runs before each call. */
      fprintf(stderr, "lp_lgpu: FS shim invoked without a program\n");
      return;
   }

   /* Mask permute from raster order into lane order (see S1 report:
    * the ABI pairs mask bit k with raster pixel k, while lane i
    * shades the swizzled pixel below). */
   const uint32_t raw_mask = (uint32_t)(mask0 & 0xFFFFu);
   uint32_t stamp_mask = 0;
   for (unsigned i = 0; i < 16; i++) {
      const unsigned dx = (i & 1) + ((i & 4) >> 1);
      const unsigned dy = ((i & 2) >> 1) + ((i & 8) >> 2);
      if (raw_mask & (1u << (dy * 4 + dx)))
         stamp_mask |= 1u << i;
   }
   if (!stamp_mask)
      return;

   /* Interp coefficient channel. The JIT coefficient arrays are
    * vec4-major with slot 0 = position; shader channel attr (input
    * slot*4 + component) lives at coefficient index attr + 4. */
   if (prog->interp_channels > 128) {
      fprintf(stderr, "lp_lgpu: FS interp channel overflow (%u)\n",
              prog->interp_channels);
      return;
   }
   float coef_a0[128], coef_dadx[128], coef_dady[128];
   const float *src_a0 = (const float *)a0;
   const float *src_dadx = (const float *)dadx;
   const float *src_dady = (const float *)dady;
   for (unsigned attr = 0; attr < prog->interp_channels; attr++) {
      coef_a0[attr] = src_a0[attr + 4];
      coef_dadx[attr] = src_dadx[attr + 4];
      coef_dady[attr] = src_dady[attr + 4];
   }

   /* ISA section 9: FS a0 = param block pointer. The S2 subset has
    * no param-block reads (the translator declines shaders that use
    * one), so a zeroed block is a conforming placeholder. */
   static const float params[16] = { 0 };

   struct lp_lgpu_fs_csr csr;
   csr.facing = facing;
   for (unsigned i = 0; i < 16; i++) {
      const unsigned dx = (i & 1) + ((i & 4) >> 1);
      const unsigned dy = ((i & 2) >> 1) + ((i & 8) >> 2);
      csr.pix_x[i] = x + dx;
      csr.pix_y[i] = y + dy;
   }
   for (unsigned i = 16; i < LP_LGPU_WARP_WIDTH; i++) {
      csr.pix_x[i] = x;
      csr.pix_y[i] = y;
   }

   struct lp_lgpu_warp_state w;
   memset(&w, 0, sizeof(w));
   w.initial_mask = stamp_mask;
   w.csr_read = lp_lgpu_fs_csr_read;
   w.csr_opaque = &csr;
   w.interp_a0 = coef_a0;
   w.interp_dadx = coef_dadx;
   w.interp_dady = coef_dady;
   w.interp_channels = prog->interp_channels;
   /* Perspective w plane: position slot (0), channel 3. */
   w.interp_w_a0 = src_a0[3];
   w.interp_w_dadx = src_dadx[3];
   w.interp_w_dady = src_dady[3];
   for (unsigned i = 0; i < LP_LGPU_WARP_WIDTH; i++) {
      w.interp_pix_x[i] = csr.pix_x[i];
      w.interp_pix_y[i] = csr.pix_y[i];
      w.x[i][10] = (uint64_t)(uintptr_t)params; /* a0 */
      w.x[i][2] = (uint64_t)(uintptr_t)(lp_lgpu_fs_stack +
                     (size_t)(i + 1) * LP_LGPU_STACK_PER_LANE); /* sp */
   }

   if (lp_lgpu_warp_run(&w, prog->words, prog->n_words) != 0) {
      fprintf(stderr, "lp_lgpu: FS interpreter fault at pc=%u word=0x%08x\n",
              w.fault_pc, w.fault_word);
      return;
   }

   /* Commit RT 0 through the tile-local color buffer (stamp-relative
    * pointer; only the in-stamp lane offset is added — S1 finding). */
   for (unsigned i = 0; i < 16; i++) {
      if (!(stamp_mask & (1u << i)))
         continue;
      if (!(w.rt_written[0] & (1u << i)))
         continue;
      const unsigned dx = (i & 1) + ((i & 4) >> 1);
      const unsigned dy = ((i & 2) >> 1) + ((i & 8) >> 2);
      uint8_t *dst = color[0] + (size_t)dy * stride[0] + (size_t)dx * 4;
      util_format_pack_rgba(PIPE_FORMAT_R8G8B8A8_UNORM, dst,
                            w.rt_color[0][i], 1);
   }
}
