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
#include <stdlib.h>
#include <string.h>

#include "pipe/p_state.h"
#include "util/format/u_format.h"

#include "lp_jit.h"
#include "lp_state_fs.h"

#include "gallivm/lp_bld_jit_sample.h"
#include "gallivm/lp_bld_jit_types.h"
#include "gallivm/lp_bld_sample.h"
#include "lp_texture_handle.h"

#include "lp_lgpu.h"
#include "lp_lgpu_trav.h"
#include "lp_lgpu_interp.h"
#include "lp_lgpu_nir.h"
#include "lp_lgpu_tex.h"
#include "lgpu_enc.h"

/* Per-lane stack for translated code (SSA slots / spills). The
 * interpreter addresses host memory by identity, so a plain buffer
 * works. S5: the fractal FS demotes thousands of SSA defs to stack
 * slots, so its per-lane frame is tens of KiB -- the S2-era 2 KiB
 * per lane overflowed the buffer and segfaulted the host. 256 KiB
 * per lane, heap-allocated once per rasterizer thread. */
#define LP_LGPU_STACK_PER_LANE (256 * 1024)
static _Thread_local uint8_t *lp_lgpu_fs_stack;

static uint8_t *
lp_lgpu_fs_stack_base(void)
{
   if (!lp_lgpu_fs_stack) {
      lp_lgpu_fs_stack = aligned_alloc(
         16, LP_LGPU_WARP_WIDTH * LP_LGPU_STACK_PER_LANE);
      if (!lp_lgpu_fs_stack) {
         fprintf(stderr, "lp_lgpu: FS stack allocation failed\n");
         abort();
      }
   }
   return lp_lgpu_fs_stack;
}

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
   uint32_t helper[LP_LGPU_WARP_WIDTH];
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
   case LGPU_CSR_HELPER:    *value = c->helper[lane]; return true;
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

/* ------------------------------------------------------------------ */
/* S3 tex: descriptor tables + sampling callback.                     */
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

static uint64_t
lp_lgpu_box_f32(float f)
{
   uint32_t bits;
   memcpy(&bits, &f, 4);
   return 0xFFFFFFFF00000000ull | bits;
}

static float
lp_lgpu_f32_of(uint64_t v)
{
   const uint32_t bits = (uint32_t)v;
   float f;
   memcpy(&f, &bits, 4);
   return f;
}

/* Host-side state for the LGPU resident tables built per frag call
 * from the program's bindless tex slots. Per LGPU image entry: the
 * lp_texture_functions of the bindless descriptor the slot resolved
 * to (its state holds the complete classic texture state). Per LGPU
 * sampler entry: the static sampler state (from the screen's
 * sampler matrix) and the dynamic lp_jit_sampler (from the bindless
 * sampler descriptor), both copied. */
#define LP_LGPU_MAX_IMG_ENTRIES \
   (LP_LGPU_MAX_TEX_SLOTS * PIPE_MAX_TEXTURE_LEVELS)
#define LP_LGPU_MAX_SAMP_ENTRIES LP_LGPU_MAX_TEX_SLOTS

struct lp_lgpu_tex_ctx {
   const struct lp_lgpu_program *prog;
   unsigned nr_img_entries;
   unsigned nr_samp_entries;
   const struct lp_texture_functions *
      img_entry_funcs[LP_LGPU_MAX_IMG_ENTRIES];
   /* Per-entry dynamic texture state: the descriptor's
    * functions->state.dynamic_state with base patched in from the
    * bindless descriptor itself (llvmpipe_create_texture_handle
    * deliberately NULLs dynamic_state.base; the native JIT sample
    * code loads LP_JIT_TEXTURE_BASE from the descriptor instead —
    * lp_bld_jit_types.c). */
   struct lp_jit_texture img_entry_dyn[LP_LGPU_MAX_IMG_ENTRIES];
   struct lp_static_sampler_state
      samp_entry_static[LP_LGPU_MAX_SAMP_ENTRIES];
   struct lp_jit_sampler samp_entry_jit[LP_LGPU_MAX_SAMP_ENTRIES];
};

/* M5: synchronous ray-query service (the fork form of the RT
 * block's traversal; the block pipeline's SH issues the same
 * queries asynchronously to the RT block process). Runs the
 * traversal core over the AS in process memory -- the handle is
 * the AS buffer's host address, exactly the lvp form. A
 * candidate (non-opaque / AABB) result is outside the pinned
 * one-shot subset and faults the warp. */
static bool
lp_lgpu_fs_trace_op(void *opaque, struct lp_lgpu_warp_state *w,
                    const struct lp_lgpu_trace_op *op)
{
   (void)opaque;
   const unsigned B = op->group_base;
   if (B + 7 > 31)
      return false;
   for (unsigned l = 0; l < LP_LGPU_WARP_WIDTH; l++) {
      if (!(op->active & (1u << l)))
         continue;
      const uint64_t handle = w->x[l][op->rs1];
      const uint32_t packed = (uint32_t)w->x[l][op->rs2];
      if (!handle)
         return false;
      float origin[3], dir[3];
      uint32_t ray_bits[8];
      for (unsigned k = 0; k < 8; k++)
         ray_bits[k] = (uint32_t)w->f[l][B + k];
      memcpy(origin, ray_bits + 0, 12);
      memcpy(dir, ray_bits + 3, 12);
      float tmin, tmax;
      memcpy(&tmin, ray_bits + 6, 4);
      memcpy(&tmax, ray_bits + 7, 4);
      struct lgpu_trav_hit hit;
      const int rc = lp_lgpu_trav_query(NULL, handle, origin, dir,
                                        tmin, tmax,
                                        packed & 0xFFFF,
                                        (packed >> 16) & 0xFF,
                                        &hit, NULL);
      if (rc != LGPU_TRAV_OK)
         return false;
      const uint32_t *hw = (const uint32_t *)&hit;
      for (unsigned k = 0; k < 8; k++)
         w->f[l][B + k] = 0xFFFFFFFF00000000ull | hw[k];
   }
   return true;
}

static bool
lp_lgpu_fs_tex_op(void *opaque, struct lp_lgpu_warp_state *w,
                  const struct lp_lgpu_tex_op *op)
{
   struct lp_lgpu_tex_ctx *ctx = opaque;
   const unsigned f3 = op->funct3;
   if (f3 == LGPU_TEX_F3_STORE || f3 == LGPU_TEX_F3_LOAD)
      return false; /* not implemented in S3 (translator declines) */
   const uint32_t part = op->active & ~op->exited;
   if (!part)
      return true;

   if (f3 == LGPU_TEX_F3_SIZE) {
      for (unsigned l = 0; l < LP_LGPU_WARP_WIDTH; l++) {
         if (!(part & (1u << l)))
            continue;
         const uint64_t img_h = w->x[l][op->rs1];
         if (img_h % LGPU_IMG_DESC_SIZE != 0 ||
             img_h + LGPU_IMG_DESC_SIZE > w->tex_img_table_bytes)
            return false;
         const struct lp_lgpu_img_desc *desc =
            (const struct lp_lgpu_img_desc *)(w->tex_img_table + img_h);
         if (op->aux == LGPU_TEX_AUX_LEVELS) {
            w->x[l][op->rd] = desc->levels;
         } else if (op->aux == LGPU_TEX_AUX_SIZE) {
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
            w->x[l][op->rd] = result;
         } else {
            return false;
         }
      }
      return true;
   }

   /* Sample-class ops (sample / sample.lod / sample.bias / gather /
    * fetch): in-place f-group at op->group_base. */
   const unsigned base = op->group_base;
   if (base + 3 > 31)
      return false;
   const bool is_fetch = f3 == LGPU_TEX_F3_FETCH;
   const bool has_lod = f3 == LGPU_TEX_F3_SAMPLE_LOD ||
                        f3 == LGPU_TEX_F3_SAMPLE_BIAS || is_fetch;
   if (has_lod && base + 4 > 31)
      return false;
   if (lp_lgpu_tex_vector_length() != 8)
      return false;

   unsigned sample_key;
   switch (f3) {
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
   } groups[LP_LGPU_WARP_WIDTH];
   unsigned nr_groups = 0;
   for (unsigned l = 0; l < LP_LGPU_WARP_WIDTH; l++) {
      if (!(part & (1u << l)))
         continue;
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
         const uint64_t samp_h = w->x[l][op->rs2];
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
         groups[g].fn = lp_lgpu_tex_get_fn(
            &funcs->state.static_state,
            is_fetch ? &zero_samp_state
                     : &ctx->samp_entry_static[samp_entry],
            sample_key, 0, 0);
         if (!groups[g].fn)
            return false;
         memset(&groups[g].local_res, 0, sizeof(groups[g].local_res));
         groups[g].local_res.textures[0] = ctx->img_entry_dyn[img_entry];
         if (!is_fetch)
            groups[g].local_res.samplers[0] =
               ctx->samp_entry_jit[samp_entry];
         nr_groups++;
      }
      groups[g].lanes |= 1u << l;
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
         _Alignas(32) float coords[4][8];
         _Alignas(32) float lod[8];
         _Alignas(32) float out[4][8];
         for (unsigned c = 0; c < 4; c++)
            for (unsigned i = 0; i < 8; i++) {
               const uint32_t bits = (uint32_t)w->f[first][base + c];
               memcpy(&coords[c][i], &bits, 4);
            }
         for (unsigned i = 0; i < 8; i++)
            lod[i] = lp_lgpu_f32_of(w->f[first][base + 4]);
         for (unsigned i = 0; i < 8; i++) {
            if (!(block_lanes & (1u << i)))
               continue;
            const unsigned l = block * 8 + i;
            for (unsigned c = 0; c < 4; c++) {
               const uint32_t bits = (uint32_t)w->f[l][base + c];
               memcpy(&coords[c][i], &bits, 4);
            }
            lod[i] = lp_lgpu_f32_of(w->f[l][base + 4]);
         }
         groups[g].fn(&groups[g].local_res, &coords[0][0], lod,
                      &out[0][0]);
         for (unsigned i = 0; i < 8; i++) {
            if (!(block_lanes & (1u << i)))
               continue;
            const unsigned l = block * 8 + i;
            for (unsigned c = 0; c < 4; c++)
               w->f[l][base + c] = lp_lgpu_box_f32(out[c][i]);
         }
      }
   }
   return true;
}

/* Capture mode (LGPU_CAPTURE env, used by the block pipeline's
 * COMP step): the translator runs and dumps words for variants
 * the sim execution path does not support -- notably depth-tested
 * pipelines, where depth is the block pipeline's BE/ZS function,
 * not the FS's. Execution in capture mode still runs the LGPU FS
 * function (which ignores depth), so capture renders are not
 * reference images; only the word dump is consumed. Default sim
 * behavior (no env) is unchanged. */
static bool
lp_lgpu_capture_mode(void)
{
   static int cached = -1;
   if (cached < 0)
      cached = getenv("LGPU_CAPTURE") != NULL ? 1 : 0;
   return cached != 0;
}

bool
lp_lgpu_fs_variant_supported(const struct lp_fragment_shader_variant_key *key)
{
   const bool capture = lp_lgpu_capture_mode();
   return key->nr_cbufs == 1 &&
          key->cbuf_format[0] == PIPE_FORMAT_R8G8B8A8_UNORM &&
          (capture || key->zsbuf_format == PIPE_FORMAT_NONE) &&
          key->cbuf_nr_samples[0] == 1 &&
          !key->multisample &&
          (capture || !key->depth.enabled) &&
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
   /* Pipeline statistics (FRAGMENT_SHADER_INVOCATIONS): count the
    * invocations the way the JIT-emitted code does. In
    * generate_fs_loop (lp_state_fs.c) the increment is emitted at
    * shader entry, before the shader body runs: per loop iteration
    * it adds the popcount of the execution mask -- the coverage
    * mask as modified by the early depth/stencil test -- to
    * thread_data->ps_invocations via lp_build_occlusion_count.
    * Variants the sim supports have no depth/stencil test, so the
    * mask at the equivalent point here is exactly the coverage mask
    * the rasterizer handed in, and the per-stamp total is its
    * popcount. The count precedes the body in the JIT too, so
    * discards in the shader cannot subtract from it. The JIT skips
    * the count for the null shader (num_instructions <= 1); that
    * case cannot reach the sim, because the translator declines
    * any FS that writes no color output (lp_lgpu_nir.c) and the
    * shim is only installed for translated programs. */
   thread_data->ps_invocations += __builtin_popcount(stamp_mask);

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

   /* ISA section 9: FS a0 = param block pointer. S3 fills the
    * descriptor tables + handle qwords (isa/lgpu_isa.py param-block
    * layout) when the program uses textures; other programs keep the
    * zeroed placeholder behavior of S2. S5: the block extends to
    * qword 80 so it also carries the constant-buffer bases (qwords
    * 36..51, for FS load_ubo / push constants) and the position
    * plane coefficients at qword LGPU_PARAM_FS_POS_QW (byte 544). */
   uint64_t params[80] = { 0 };
   {
      /* Position slot z/w plane coefficients: the JIT coefficient
       * arrays are [attrib][chan] with attrib 0 = position, so the
       * z and w planes are flat indices 2 and 3 (the same indices
       * the interp w triple below reads). */
      float *pos = (float *)&params[LGPU_PARAM_FS_POS_QW];
      pos[0] = src_a0[2];
      pos[1] = src_dadx[2];
      pos[2] = src_dady[2];
      pos[3] = src_a0[3];
      pos[4] = src_dadx[3];
      pos[5] = src_dady[3];
      /* Constant-buffer bases for FS load_ubo. */
      for (unsigned i = 0; i < LP_MAX_TGSI_CONST_BUFFERS; i++)
         params[LGPU_PARAM_FS_CONST_BASE_QW + i] =
            (uint64_t)(uintptr_t)res->constants[i].u;
      /* M5 (E-M5-2): FS SSBO base VAs at qwords 52 + binding. */
      for (unsigned i = 0; i < LP_MAX_TGSI_SHADER_BUFFERS; i++)
         params[LGPU_PARAM_FS_SSBO_BASE_QW + i] =
            (uint64_t)(uintptr_t)res->ssbos[i].u;
      /* M5: acceleration-structure handles. Each AS slot names a
       * u64 inside a constant buffer (the descriptor set's AS
       * entry); publish its value -- the AS buffer's address --
       * at handle qword 4 + slot. */
      for (unsigned i = 0; i < prog->nr_as_slots; i++) {
         const uint8_t *cbuf_base =
            (const uint8_t *)(uintptr_t)res->constants[prog->as_slots[i].cbuf_idx].u;
         uint64_t va = 0;
         if (cbuf_base)
            memcpy(&va, cbuf_base + prog->as_slots[i].offset, 8);
         params[LGPU_PARAM_FIRST_HANDLE_QW + i] = va;
         if (lp_lgpu_debug_enabled())
            fprintf(stderr, "lp_lgpu: FS as slot %u: addr 0x%llx\n",
                    i, (unsigned long long)va);
      }
   }
   uint8_t img_table[LP_LGPU_MAX_IMG_ENTRIES * LGPU_IMG_DESC_SIZE];
   uint8_t samp_table[LP_LGPU_MAX_SAMP_ENTRIES * LGPU_SAMP_DESC_SIZE];
   unsigned nr_img_entries = 0;
   unsigned nr_samp_entries = 0;
   struct lp_lgpu_tex_ctx tex_ctx;
   memset(&tex_ctx, 0, sizeof(tex_ctx));
   if (prog->uses_textures) {
      memset(img_table, 0, sizeof(img_table));
      memset(samp_table, 0, sizeof(samp_table));
      tex_ctx.prog = prog;
      /* The bindless descriptors ARE the state source: each slot
       * names a descriptor inside one of this draw's constant
       * buffers (handle value = constants[cbuf].u + offset, the
       * same base lp_llvm_buffer_base returns for the native
       * load_const_buf_base_addr_lvp). */
      const struct lp_sampler_matrix *samp_matrix = NULL;
      for (unsigned s = 0; s < prog->nr_tex_slots; s++) {
         const struct lp_lgpu_tex_slot *slot = &prog->tex_slots[s];
         const uint8_t *cbuf_base =
            (const uint8_t *)(uintptr_t)res->constants[slot->cbuf_idx].u;
         if (slot->is_image) {
            if (!cbuf_base) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: FS tex slot %u: NULL "
                                  "constants[%u] base\n",
                          s, slot->cbuf_idx);
               return;
            }
            const struct lp_image_descriptor *desc =
               (const struct lp_image_descriptor *)(cbuf_base +
                                                    slot->offset);
            if (!desc->functions) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: FS tex slot %u: NULL "
                                  "image descriptor functions\n", s);
               return;
            }
            const struct lp_texture_functions *funcs =
               (const struct lp_texture_functions *)desc->functions;
            if (!samp_matrix && funcs->matrix)
               samp_matrix = (const struct lp_sampler_matrix *)
                  funcs->matrix;
            const struct lp_jit_texture *jt =
               &funcs->state.dynamic_state;
            const struct lp_static_texture_state *st =
               &funcs->state.static_state;
            /* dynamic_state.base is NULL by construction for
             * bindless handles; the texel base is the descriptor's
             * own bindless base (see img_entry_dyn). */
            const void *tex_base = desc->texture.base;
            if (!tex_base) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: FS tex slot %u: NULL "
                                  "bindless texture base\n", s);
               return;
            }
            unsigned first = jt->first_level;
            unsigned last = jt->last_level;
            if (last >= PIPE_MAX_TEXTURE_LEVELS)
               last = PIPE_MAX_TEXTURE_LEVELS - 1;
            if (first > last)
               continue;
            const unsigned levels = last - first + 1;
            const enum pipe_texture_target target = st->target;
            const unsigned img_entry_of = nr_img_entries;
            for (unsigned l = first; l <= last; l++) {
               struct lp_lgpu_img_desc *d = (struct lp_lgpu_img_desc *)
                  (img_table + nr_img_entries * LGPU_IMG_DESC_SIZE);
               d->base_va = (uint64_t)(uintptr_t)
                  ((const uint8_t *)tex_base + jt->mip_offsets[l]);
               d->row_stride = jt->row_stride[l];
               d->img_stride = jt->img_stride[l];
               d->width = jt->width >> l ? jt->width >> l : 1;
               d->height = jt->height >> l ? jt->height >> l : 1;
               d->depth = target == PIPE_TEXTURE_3D
                             ? (jt->depth >> l ? jt->depth >> l : 1)
                             : jt->depth;
               d->format = lp_lgpu_desc_format(st->format);
               d->target = (uint8_t)target;
               d->tiling = 0;
               d->levels = (uint8_t)levels;
               tex_ctx.img_entry_funcs[nr_img_entries] = funcs;
               tex_ctx.img_entry_dyn[nr_img_entries] = *jt;
               tex_ctx.img_entry_dyn[nr_img_entries].base = tex_base;
               nr_img_entries++;
            }
            params[LGPU_PARAM_FIRST_HANDLE_QW + s] =
               (uint64_t)img_entry_of * LGPU_IMG_DESC_SIZE;
         } else {
            if (!cbuf_base) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: FS tex slot %u: NULL "
                                  "constants[%u] base\n",
                          s, slot->cbuf_idx);
               return;
            }
            const struct lp_sampler_descriptor *sdesc =
               (const struct lp_sampler_descriptor *)(cbuf_base +
                                                      slot->offset);
            if (!samp_matrix) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: FS tex slot %u: sampler "
                                  "slot before any image slot (no "
                                  "sampler matrix)\n", s);
               return;
            }
            if (sdesc->sampler_index >= samp_matrix->sampler_count) {
               if (lp_lgpu_debug_enabled())
                  fprintf(stderr, "lp_lgpu: FS tex slot %u: "
                                  "sampler_index %u >= matrix count "
                                  "%u\n", s, sdesc->sampler_index,
                          samp_matrix->sampler_count);
               return;
            }
            const struct lp_static_sampler_state *ss =
               &samp_matrix->samplers[sdesc->sampler_index];
            const unsigned e = nr_samp_entries;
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
            tex_ctx.samp_entry_static[e] = *ss;
            tex_ctx.samp_entry_jit[e] = sdesc->jit;
            nr_samp_entries++;
            params[LGPU_PARAM_FIRST_HANDLE_QW + s] =
               (uint64_t)e * LGPU_SAMP_DESC_SIZE;
         }
      }
      params[LGPU_PARAM_IMG_TABLE_BASE_QW] = (uint64_t)(uintptr_t)img_table;
      params[LGPU_PARAM_IMG_TABLE_BYTES_QW] =
         (uint64_t)nr_img_entries * LGPU_IMG_DESC_SIZE;
      params[LGPU_PARAM_SAMP_TABLE_BASE_QW] = (uint64_t)(uintptr_t)samp_table;
      params[LGPU_PARAM_SAMP_TABLE_BYTES_QW] =
         (uint64_t)nr_samp_entries * LGPU_SAMP_DESC_SIZE;
      tex_ctx.nr_img_entries = nr_img_entries;
      tex_ctx.nr_samp_entries = nr_samp_entries;
      if (lp_lgpu_debug_enabled()) {
         static bool tex_once;
         if (!tex_once) {
            tex_once = true;
            fprintf(stderr, "lp_lgpu: FS tex tables: %u img entries, "
                            "%u samp entries\n",
                    nr_img_entries, nr_samp_entries);
         }
      }
   }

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
   /* Helper = born dead: a stamp lane outside the coverage mask.
    * Lanes past the stamp width never execute. */
   for (unsigned i = 0; i < LP_LGPU_WARP_WIDTH; i++)
      csr.helper[i] = (i < 16 && !(stamp_mask & (1u << i))) ? 1 : 0;


   struct lp_lgpu_warp_state w;
   memset(&w, 0, sizeof(w));
   /* All 16 stamp lanes execute; lanes outside the stamp mask are
    * born dead (helpers): they run data flow (interp, tex — quad
    * derivatives need their true coords) but have no side effects.
    * The commit loop below still gates on stamp_mask. */
   w.initial_mask = 0xFFFF;
   w.initial_dead = (~stamp_mask) & 0xFFFF;
   w.trace_op = lp_lgpu_fs_trace_op;
   w.trace_opaque = NULL;
   if (prog->uses_textures) {
      w.tex_op = lp_lgpu_fs_tex_op;
      w.tex_opaque = &tex_ctx;
      w.tex_img_table = img_table;
      w.tex_img_table_bytes = nr_img_entries * LGPU_IMG_DESC_SIZE;
      w.tex_samp_table = samp_table;
      w.tex_samp_table_bytes = nr_samp_entries * LGPU_SAMP_DESC_SIZE;
   }
   w.csr_read = lp_lgpu_fs_csr_read;
   w.csr_opaque = &csr;
   w.atomic_op = lp_lgpu_host_atomic;
   w.atomic_opaque = NULL;
   w.stack_base = lp_lgpu_fs_stack_base();
   w.stack_stride = LP_LGPU_STACK_PER_LANE;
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
      w.x[i][2] = (uint64_t)(uintptr_t)(lp_lgpu_fs_stack_base() +
                     (size_t)(i + 1) * LP_LGPU_STACK_PER_LANE); /* sp */
   }

   const int rc = lp_lgpu_warp_run(&w, prog->words, prog->n_words);
   if (rc != 0) {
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
      if (prog->fs_alpha_to_one) {
         float rgba[4];
         memcpy(rgba, w.rt_color[0][i], sizeof(rgba));
         rgba[3] = 1.0f;
         util_format_pack_rgba(PIPE_FORMAT_R8G8B8A8_UNORM, dst, rgba, 1);
      } else {
         util_format_pack_rgba(PIPE_FORMAT_R8G8B8A8_UNORM, dst,
                               w.rt_color[0][i], 1);
      }
   }
}
