/*
 * lp_lgpu_fs.c — LGPU fragment-shader shim (Mesa LGPU sim plan, S1).
 *
 * Drop-in replacement for lp_jit_frag_func on supported variants when
 * LGPU_SIM is set (substituted in lp_state_fs.c). Per stamp it runs
 * the S1 Xlgpu fragment shader (lp_lgpu_shaders.h) on the warp
 * interpreter with one stamp (16 lanes) per warp, then commits the
 * rtwrite results through the same color buffers the JIT code writes.
 *
 * S1 supported subset (lp_lgpu_fs_variant_supported): a single
 * R8G8B8A8_UNORM color buffer, no depth/stencil, no blending, no alpha
 * test, no MSAA, no occlusion query. The shim's fixed signature
 * carries no format information, so other formats stay native until
 * S2 passes the variant key through.
 */

#include <stdio.h>
#include <string.h>

#include "pipe/p_state.h"
#include "util/format/u_format.h"

#include "lp_jit.h"
#include "lp_state_fs.h"

#include "lp_lgpu.h"
#include "lp_lgpu_interp.h"
#include "lp_lgpu_shaders.h"

/* Xlgpu CSR addresses (isa/lgpu_isa.py). */
#define LGPU_CSR_LANEID    0x8C0
#define LGPU_CSR_PIX_X     0x8D0
#define LGPU_CSR_PIX_Y     0x8D1
#define LGPU_CSR_PRIMID    0x8D2
#define LGPU_CSR_SAMPLEID  0x8D3
#define LGPU_CSR_FACING    0x8D4
#define LGPU_CSR_HELPER    0x8D5
#define LGPU_CSR_WARPWIDTH 0x8E0
#define LGPU_CSR_STAGE     0x8E1
#define LGPU_CSR_SLMSIZE   0x8E2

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
       * as zero in S1; anything else is unimplemented. */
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
   /* S1 is gated to a single sample: sample 0's 16 stamp pixels live
    * in mask0 bits [15:0]. The rasterizer delivers that mask in
    * raster order (bit y*4+x), while lane i of the warp shades pixel
    * ((i&1)+((i&4)>>1), ((i&2)>>1)+((i&8)>>2)) — the pairing the
    * native JIT builds in generate_quad_mask (lp_state_fs.c).
    * Permute the mask into lane order. */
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

   /* The S1 fragment shader's param block (ISA spec section 9: a0 =
    * param block pointer): a constant color, magenta. */
   static const float params[4] = { 1.0f, 0.0f, 1.0f, 1.0f };

   struct lp_lgpu_fs_csr csr;
   csr.facing = facing;
   for (unsigned i = 0; i < 16; i++) {
      /* Lane -> pixel map within the 4x4 stamp, matching the native
       * JIT's emit_fetch order in lp_state_fs.c. */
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
   w.x[0][10] = (uint64_t)(uintptr_t)params; /* a0, lane-uniform below */
   for (unsigned i = 1; i < LP_LGPU_WARP_WIDTH; i++)
      w.x[i][10] = w.x[0][10];

   if (lp_lgpu_warp_run(&w, lgpu_s1_fs, LGPU_S1_FS_LEN) != 0) {
      fprintf(stderr, "lp_lgpu: FS interpreter fault at pc=%u word=0x%08x\n",
              w.fault_pc, w.fault_word);
      return;
   }

   /* Commit RT 0 through the tile-local color buffer, exactly where
    * the native JIT stores: color[0] is already offset to this stamp
    * within the 64x64 tile (lp_rast_get_color_block_pointer), so only
    * the lane's offset within the 4x4 stamp is added — dy*stride +
    * dx*bytes_per_pixel (sample offset is zero for the
    * single-sample gate). */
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
