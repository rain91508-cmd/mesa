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
 * Supported subset (lp_lgpu_fs_variant_supported): the envelope
 * lp_lgpu_fs_variant_reasons() states -- since gates B-RT+B-ZS:
 * any color-buffer count (the population's shaders write output 0
 * only; further outputs stay untouched), per-output formats in
 * the commit's pack classes, per-output sample counts up to the
 * coverage count, and a depth/stencil surface the shim's ZS
 * machinery implements, with the native depth/stencil test run in
 * the native placement. Still outside: blending, the alpha test's
 * kill path beyond the gate's terms, the output epilogue
 * (colormask / blend / logic-op / alpha-to-coverage), and
 * occlusion queries. Multisample variants execute in the native
 * forms described at the mask code below. Translation success is
 * an additional gate at variant creation. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pipe/p_state.h"
#include "util/format/u_format.h"

#include "lp_jit.h"
#include "lp_state_fs.h"
#include "lp_rast.h"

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

#if defined(__x86_64__) && defined(__SSE__)
#include <xmmintrin.h>
#endif

/* Per-lane stack for translated code (SSA slots / spills). The
 * buffer is registered in each launch's region table and the
 * shader addresses it by its GPU address. S5: the fractal FS demotes thousands of SSA defs to stack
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

/* The current variant's sample state (gates item 6 Phase 2): the
 * coverage sample count, the min_samples execution tier and the
 * sample-position table, resolved
 * exactly as generate_fragment builds the JIT's sample_pos_array
 * (lp_state_fs.c): the standard 4x/8x tables, or the key's
 * programmable locations at those counts, or the pixel center for
 * every other count (including 2x, where the native array is a
 * single center entry). */
static _Thread_local unsigned lp_lgpu_fs_nr_samples;
static _Thread_local unsigned lp_lgpu_fs_min_samples;
static _Thread_local bool lp_lgpu_fs_multisample;
static _Thread_local float lp_lgpu_fs_sample_pos[LP_MAX_SAMPLES][2];

/* The current variant key's per-unit static states (gates
 * item 9): index-keyed tex slots publish from these at launch
 * (lp_lgpu_tex.c).  The array is the variant's own key storage
 * and prepare runs on the rasterizer thread immediately
 * before the frag func, so the pointer covers the launch. */
static _Thread_local const struct lp_sampler_static_state *
   lp_lgpu_fs_key_samplers;
static _Thread_local unsigned lp_lgpu_fs_key_nr_views;
static _Thread_local unsigned lp_lgpu_fs_key_nr_samplers;

/* The current launch's framebuffer state (the load_output family,
 * ruling A, 2026-12-17): the framebuffer's cbuf count and per-cbuf
 * surface dimensions, handed to prepare() by the rasterizer call
 * sites (which all have the scene), plus the variant key's
 * per-output formats and sample counts.  The frag func assembles
 * the publication records for fb-output slots from these and its
 * own launch arguments (the stamp color pointers and strides). */
static _Thread_local unsigned lp_lgpu_fs_fb_nr_cbufs;
static _Thread_local uint32_t
   lp_lgpu_fs_fb_width[PIPE_MAX_COLOR_BUFS];
static _Thread_local uint32_t
   lp_lgpu_fs_fb_height[PIPE_MAX_COLOR_BUFS];
static _Thread_local enum pipe_format
   lp_lgpu_fs_key_cbuf_format[PIPE_MAX_COLOR_BUFS];
static _Thread_local unsigned
   lp_lgpu_fs_key_cbuf_nr_samples[PIPE_MAX_COLOR_BUFS];

/* The current variant key's depth/stencil state (gates B-RT+B-ZS):
 * the ZS test state, the zsbuf format and the native early/late
 * placement the shim reproduces (the mode selection itself is
 * lp_lgpu_zs_mode_for() below, computed in prepare() from the key
 * and the program's recorded NIR properties). */
static _Thread_local struct lp_depth_state lp_lgpu_fs_key_depth;
static _Thread_local struct pipe_stencil_state
   lp_lgpu_fs_key_stencil[2];
static _Thread_local enum pipe_format lp_lgpu_fs_key_zsbuf_format;
static _Thread_local bool lp_lgpu_fs_key_depth_clamp;
static _Thread_local bool lp_lgpu_fs_key_restrict_depth;
static _Thread_local unsigned lp_lgpu_fs_zs_mode;

static unsigned lp_lgpu_zs_mode_for(
   const struct lp_fragment_shader_variant_key *key,
   const struct lp_lgpu_program *prog);

void
lp_lgpu_fs_prepare(const void *prog,
                   const struct lp_fragment_shader_variant_key *key,
                   const struct pipe_framebuffer_state *fb)
{
   lp_lgpu_fs_prog = (const struct lp_lgpu_program *)prog;
   lp_lgpu_fs_key_samplers =
      key ? lp_fs_variant_key_samplers(key) : NULL;
   lp_lgpu_fs_key_nr_views = key ? key->nr_sampler_views : 0;
   lp_lgpu_fs_key_nr_samplers = key ? key->nr_samplers : 0;
   lp_lgpu_fs_fb_nr_cbufs = fb ? fb->nr_cbufs : 0;
   for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; i++) {
      lp_lgpu_fs_fb_width[i] = fb ? fb->width : 0;
      lp_lgpu_fs_fb_height[i] = fb ? fb->height : 0;
      lp_lgpu_fs_key_cbuf_format[i] =
         key ? key->cbuf_format[i] : PIPE_FORMAT_NONE;
      lp_lgpu_fs_key_cbuf_nr_samples[i] =
         key ? key->cbuf_nr_samples[i] : 1;
   }
   if (key) {
      lp_lgpu_fs_key_depth = key->depth;
      lp_lgpu_fs_key_stencil[0] = key->stencil[0];
      lp_lgpu_fs_key_stencil[1] = key->stencil[1];
      lp_lgpu_fs_key_zsbuf_format = key->zsbuf_format;
      lp_lgpu_fs_key_depth_clamp = key->depth_clamp;
      lp_lgpu_fs_key_restrict_depth = key->restrict_depth_values;
   } else {
      memset(&lp_lgpu_fs_key_depth, 0, sizeof lp_lgpu_fs_key_depth);
      memset(lp_lgpu_fs_key_stencil, 0, sizeof lp_lgpu_fs_key_stencil);
      lp_lgpu_fs_key_zsbuf_format = PIPE_FORMAT_NONE;
      lp_lgpu_fs_key_depth_clamp = false;
      lp_lgpu_fs_key_restrict_depth = false;
   }
   lp_lgpu_fs_zs_mode = lp_lgpu_zs_mode_for(key, lp_lgpu_fs_prog);
   lp_lgpu_fs_nr_samples = key ? key->coverage_samples : 1;
   lp_lgpu_fs_min_samples = key ? key->min_samples : 1;
   lp_lgpu_fs_multisample = key && key->multisample;
   for (unsigned s = 0; s < LP_MAX_SAMPLES; s++) {
      lp_lgpu_fs_sample_pos[s][0] = 0.5f;
      lp_lgpu_fs_sample_pos[s][1] = 0.5f;
   }
   if (!key || !key->multisample)
      return;
   if (key->coverage_samples == 4 || key->coverage_samples == 8) {
      const unsigned n = key->coverage_samples;
      for (unsigned s = 0; s < n; s++) {
         if (key->sample_locations_enabled) {
            lp_lgpu_fs_sample_pos[s][0] =
               (key->sample_locations[s] & 0xF) * 0.0625f;
            lp_lgpu_fs_sample_pos[s][1] =
               (key->sample_locations[s] >> 4) * 0.0625f;
         } else if (n == 4) {
            lp_lgpu_fs_sample_pos[s][0] = lp_sample_pos_4x[s][0];
            lp_lgpu_fs_sample_pos[s][1] = lp_sample_pos_4x[s][1];
         } else {
            lp_lgpu_fs_sample_pos[s][0] = lp_sample_pos_8x[s][0];
            lp_lgpu_fs_sample_pos[s][1] = lp_sample_pos_8x[s][1];
         }
      }
   }
}


struct lp_lgpu_fs_csr {
   uint32_t pix_x[LP_LGPU_WARP_WIDTH];
   uint32_t pix_y[LP_LGPU_WARP_WIDTH];
   uint32_t helper[LP_LGPU_WARP_WIDTH];
   uint32_t facing;
   uint32_t view_index;
   uint32_t sample_id;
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
   case LGPU_CSR_SAMPLEID:  *value = c->sample_id; return true;
   case LGPU_CSR_FACING:    *value = c->facing; return true;
   case LGPU_CSR_HELPER:    *value = c->helper[lane]; return true;
   case LGPU_CSR_VIEWINDEX: *value = c->view_index; return true;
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
/* S3 tex: the resident descriptor tables, their builder and the     */
/* interpreter tex callback live in lp_lgpu_tex.c, shared with the   */
/* CS shim since the 2026-12-07 section 9 CS handle-area amendment.  */
/* ------------------------------------------------------------------ */

/* M5: synchronous ray-query service (the fork form of the RT
 * block's traversal; the block pipeline's SH issues the same
 * queries asynchronously to the RT block process). Runs the
 * traversal core over the AS in process memory -- the handle is
 * the AS buffer's GPU address, translated to its host backing
 * through the warp's region table (the traversal core itself
 * addresses the AS by host pointer, including the BLAS addresses
 * stored inside instance nodes, which are driver-internal and
 * never shader-visible). A candidate (non-opaque / AABB) result
 * is outside the pinned one-shot subset and faults the warp. */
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
      const uint32_t handle = w->x[l][op->rs1];
      const uint32_t packed = w->x[l][op->rs2];
      if (!handle)
         return false;
      const uint8_t *as_host = lp_lgpu_host_ptr(w, handle, 1);
      if (!as_host)
         return false;
      float origin[3], dir[3];
      uint32_t ray_bits[8];
      for (unsigned k = 0; k < 8; k++)
         ray_bits[k] = w->x[l][B + k];
      memcpy(origin, ray_bits + 0, 12);
      memcpy(dir, ray_bits + 3, 12);
      float tmin, tmax;
      memcpy(&tmin, ray_bits + 6, 4);
      memcpy(&tmax, ray_bits + 7, 4);
      struct lgpu_trav_hit hit;
      const int rc = lp_lgpu_trav_query(NULL, (uint64_t)(uintptr_t)as_host,
                                        origin, dir,
                                        tmin, tmax,
                                        packed & 0xFFFF,
                                        (packed >> 16) & 0xFF,
                                        &hit, NULL);
      if (rc != LGPU_TRAV_OK)
         return false;
      const uint32_t *hw = (const uint32_t *)&hit;
      for (unsigned k = 0; k < 8; k++)
         w->x[l][B + k] = hw[k];
   }
   return true;
}

/* Framebuffer fetch (gates item 5): the interpreter's fb_fetch
 * callback. The service proper lives in lp_lgpu_tex.c with the
 * other launch-state services (it reads the subpass slot's
 * published fetch entry); this wrapper hands it the launch state
 * only the shim owns -- the per-lane fragment positions and the
 * view index (the attachment layer). The shader supplies neither
 * coordinates nor a layer: the fetch is the fragment's own texel
 * by construction. */
struct lp_lgpu_fb_fetch_env {
   struct lp_lgpu_tex_ctx *ctx;
   struct lp_lgpu_fs_csr *csr;
};

static bool
lp_lgpu_fs_fb_fetch(void *opaque, struct lp_lgpu_warp_state *w,
                    const struct lp_lgpu_fb_fetch_op *op)
{
   struct lp_lgpu_fb_fetch_env *env = opaque;
   return lp_lgpu_tex_fb_fetch(env->ctx, w, op, env->csr->pix_x,
                               env->csr->pix_y, env->csr->view_index);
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

/* The variant gate's conditions, one bit each, named after the key
 * field the condition tests. lp_lgpu_fs_variant_supported() is
 * exactly "no bits set", so the LGPU-ACCT accounting below names
 * precisely the conditions the gate applies -- including the
 * capture-mode relaxations, which are part of the gate as
 * configured. (Gates item 6 Phase 1: this gate was the decline
 * census's one blind spot -- it refused variants silently, so a
 * case whose shaders all translated could still run its fragment
 * stage natively with no accounting line anywhere.)
 * Phase 2 (same item) opened the gate to multisample variants:
 * the sample conditions are now an envelope -- the color buffer's
 * sample count must equal the coverage count and fit the
 * invocation mask, and min_samples must be 1 or the coverage
 * count (the only values lvp produces: its frontend quantizes
 * any sample shading to the full count, from the pipeline state
 * or the shader's own uses_sample_shading). Any other value
 * stays refused and is counted as variant_min_samples. */
/* ------------------------------------------------------------------ */
/* Gates B-RT+B-ZS: the widened envelope's support predicates and    */
/* the native ZS placement selection.                                */
/* ------------------------------------------------------------------ */

/* A color format the generalized commit can pack: a plain
 * (uncompressed) 1x1-block RGB/SRGB format with at most 128 bits
 * per texel whose channels are unsigned/signed-normalized, integer
 * or float -- the classes the generic util pack entry points cover
 * (util_format_pack_rgba dispatches on exactly this). Bit-exactness
 * against gallivm's lp_build_conv output conversion is directed-
 * tested per channel class (gates-rtzs record); anything outside
 * these classes keeps the variant_cbuf_format refusal. */
static bool lp_lgpu_srgb_manual_class(
   const struct util_format_description *desc);

static bool
lp_lgpu_fs_cbuf_format_supported(enum pipe_format fmt)
{
   /* No attachment in the slot: nothing is ever packed for it (the
    * rasterizer hands the shim a NULL color pointer there and the
    * commit skips it), so it is inside the envelope by construction. */
   if (fmt == PIPE_FORMAT_NONE)
      return true;
   const struct util_format_description *desc =
      util_format_description(fmt);
   if (!desc || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->block.width != 1 || desc->block.height != 1 ||
       desc->block.bits == 0 || desc->block.bits > 128 ||
       (desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB &&
        desc->colorspace != UTIL_FORMAT_COLORSPACE_SRGB))
      return false;
   /* sRGB is packed by the transcribed native approximation, which
    * is implemented for the 4x8 class only; other sRGB shapes keep
    * the refusal (none occur in the bundle population). */
   if (desc->colorspace == UTIL_FORMAT_COLORSPACE_SRGB &&
       !lp_lgpu_srgb_manual_class(desc))
      return false;
   for (unsigned c = 0; c < desc->nr_channels; c++) {
      const unsigned t = desc->channel[c].type;
      if (t != UTIL_FORMAT_TYPE_VOID &&
          t != UTIL_FORMAT_TYPE_UNSIGNED &&
          t != UTIL_FORMAT_TYPE_SIGNED &&
          t != UTIL_FORMAT_TYPE_FLOAT)
         return false;
   }
   return true;
}

/* A zsbuf format the shim's ZS machinery implements: a ZS-colorspace
 * 1x1-block format of 8/16/24/32/64 bits whose depth channel (when
 * present) is float32 or unsigned-normalized 16/24/32 and whose
 * stencil channel (when present) is unsigned 8. The surface's own
 * sample count must equal the coverage count: the shim iterates ZS
 * planes by the coverage count with the rasterizer's
 * depth_sample_stride, exactly as the native loop consumes them, so
 * a mismatched zsbuf stays refused. */
static bool
lp_lgpu_fs_zs_format_supported(enum pipe_format fmt,
                               unsigned zsbuf_nr_samples,
                               unsigned coverage_samples)
{
   if (fmt == PIPE_FORMAT_NONE)
      return true;
   const struct util_format_description *desc =
      util_format_description(fmt);
   if (!desc || desc->colorspace != UTIL_FORMAT_COLORSPACE_ZS ||
       desc->block.width != 1 || desc->block.height != 1 ||
       (desc->block.bits != 8 && desc->block.bits != 16 &&
        desc->block.bits != 24 && desc->block.bits != 32 &&
        desc->block.bits != 64))
      return false;
   const unsigned zs = desc->swizzle[0];
   if (zs < 4) {
      const struct util_format_channel_description *ch =
         &desc->channel[zs];
      if (ch->type == UTIL_FORMAT_TYPE_FLOAT) {
         if (ch->size != 32)
            return false;
      } else if (ch->type == UTIL_FORMAT_TYPE_UNSIGNED &&
                 ch->normalized) {
         if (ch->size != 16 && ch->size != 24 && ch->size != 32)
            return false;
      } else {
         return false;
      }
   }
   const unsigned ss = desc->swizzle[1];
   if (ss < 4) {
      const struct util_format_channel_description *ch =
         &desc->channel[ss];
      if (ch->type != UTIL_FORMAT_TYPE_UNSIGNED || ch->size != 8)
         return false;
   }
   if (zs >= 4 && ss >= 4)
      return false;
   return zsbuf_nr_samples == coverage_samples;
}

/* The native ZS placement (generate_fs_loop in lp_state_fs.c):
 * early/late test and write bits, selected from the variant key and
 * the shader's recorded NIR properties. */
#define LP_LGPU_ZS_EARLY_TEST   (1u << 0)
#define LP_LGPU_ZS_EARLY_WRITE  (1u << 1)
#define LP_LGPU_ZS_LATE_TEST    (1u << 2)
#define LP_LGPU_ZS_LATE_WRITE   (1u << 3)
#define LP_LGPU_ZS_INFERRED     (1u << 4)

static unsigned
lp_lgpu_zs_mode_for(const struct lp_fragment_shader_variant_key *key,
                    const struct lp_lgpu_program *prog)
{
   if (!key || !prog || key->zsbuf_format == PIPE_FORMAT_NONE ||
       !(key->depth.enabled || key->depth.depth_bounds_test ||
         key->stencil[0].enabled))
      return 0;
   unsigned mode;
   if (prog->fs_early_fragment_tests) {
      mode = LP_LGPU_ZS_EARLY_TEST | LP_LGPU_ZS_EARLY_WRITE;
   } else if (!prog->fs_late_z_forced) {
      if (key->alpha.enabled || key->blend.alpha_to_coverage ||
          prog->fs_deferred_z_write) {
         /* The depth test can run early, but the write must wait
          * for the final mask -- unless a stencil write is in play,
          * in which case the whole test defers. */
         if (key->stencil[0].enabled &&
             (key->stencil[0].writemask ||
              (key->stencil[1].enabled && key->stencil[1].writemask)))
            mode = LP_LGPU_ZS_LATE_TEST | LP_LGPU_ZS_LATE_WRITE;
         else
            mode = LP_LGPU_ZS_EARLY_TEST | LP_LGPU_ZS_LATE_WRITE |
                   LP_LGPU_ZS_INFERRED;
      } else {
         mode = LP_LGPU_ZS_EARLY_TEST | LP_LGPU_ZS_EARLY_WRITE |
                LP_LGPU_ZS_INFERRED;
      }
   } else {
      mode = LP_LGPU_ZS_LATE_TEST | LP_LGPU_ZS_LATE_WRITE;
   }
   if (!(key->depth.enabled && key->depth.writemask) &&
       !(key->stencil[0].enabled &&
         (key->stencil[0].writemask ||
          (key->stencil[1].enabled && key->stencil[1].writemask))))
      mode &= ~(LP_LGPU_ZS_EARLY_WRITE | LP_LGPU_ZS_LATE_WRITE);
   return mode;
}

#define LP_LGPU_FSVAR_NR_CBUFS          (1u << 0)
#define LP_LGPU_FSVAR_CBUF_FORMAT       (1u << 1)
#define LP_LGPU_FSVAR_ZSBUF             (1u << 2)
#define LP_LGPU_FSVAR_CBUF_SAMPLES      (1u << 3)
/* (1u << 4) retired: key->multisample alone refused until gates
 * item 6 Phase 2 opened the gate to MS variants. */
#define LP_LGPU_FSVAR_DEPTH             (1u << 5)
#define LP_LGPU_FSVAR_ALPHA             (1u << 6)
#define LP_LGPU_FSVAR_BLEND_LOGICOP     (1u << 7)
#define LP_LGPU_FSVAR_BLEND_A2C         (1u << 8)
#define LP_LGPU_FSVAR_BLEND_ENABLE      (1u << 9)
#define LP_LGPU_FSVAR_COLORMASK         (1u << 10)
#define LP_LGPU_FSVAR_OCCLUSION         (1u << 11)
#define LP_LGPU_FSVAR_MIN_SAMPLES       (1u << 12)

static unsigned
lp_lgpu_fs_variant_reasons(const struct lp_fragment_shader_variant_key *key)
{
   const bool capture = lp_lgpu_capture_mode();
   unsigned reasons = 0;
   /* Gates B-RT+B-ZS widened the envelope: any cbuf count (the
    * population's shaders write DATA0 only -- DATA1+ stores decline
    * in the translator, so the extra outputs are never written and
    * stay untouched, exactly as natively); per-output formats in
    * the commit's pack classes; a zsbuf the shim's ZS machinery
    * implements, with the depth test it carries; and per-output
    * sample counts up to the coverage count (the native blend loop
    * bounds each output's stores by its own count). */
   if (key->nr_cbufs > PIPE_MAX_COLOR_BUFS)
      reasons |= LP_LGPU_FSVAR_NR_CBUFS;
   for (unsigned rt = 0; rt < key->nr_cbufs &&
                           rt < PIPE_MAX_COLOR_BUFS; rt++)
      if (!lp_lgpu_fs_cbuf_format_supported(key->cbuf_format[rt]))
         reasons |= LP_LGPU_FSVAR_CBUF_FORMAT;
   if (!capture &&
       !lp_lgpu_fs_zs_format_supported(key->zsbuf_format,
                                       key->zsbuf_nr_samples,
                                       key->coverage_samples))
      reasons |= LP_LGPU_FSVAR_ZSBUF;
   if (key->coverage_samples < 1 ||
       key->coverage_samples > LP_MAX_SAMPLES)
      reasons |= LP_LGPU_FSVAR_CBUF_SAMPLES;
   for (unsigned rt = 0; rt < key->nr_cbufs &&
                           rt < PIPE_MAX_COLOR_BUFS; rt++)
      if (key->cbuf_format[rt] != PIPE_FORMAT_NONE &&
          (key->cbuf_nr_samples[rt] < 1 ||
           key->cbuf_nr_samples[rt] > key->coverage_samples))
         reasons |= LP_LGPU_FSVAR_CBUF_SAMPLES;
   if (key->min_samples != 1 &&
       key->min_samples != key->coverage_samples)
      reasons |= LP_LGPU_FSVAR_MIN_SAMPLES;
   if (!capture && key->depth.enabled &&
       !lp_lgpu_fs_zs_format_supported(key->zsbuf_format,
                                       key->zsbuf_nr_samples,
                                       key->coverage_samples))
      reasons |= LP_LGPU_FSVAR_DEPTH;
   if (key->alpha.enabled)
      reasons |= LP_LGPU_FSVAR_ALPHA;
   if (key->blend.logicop_enable)
      reasons |= LP_LGPU_FSVAR_BLEND_LOGICOP;
   if (key->blend.alpha_to_coverage)
      reasons |= LP_LGPU_FSVAR_BLEND_A2C;
   if (key->blend.rt[0].blend_enable)
      reasons |= LP_LGPU_FSVAR_BLEND_ENABLE;
   if (key->blend.rt[0].colormask != PIPE_MASK_RGBA)
      reasons |= LP_LGPU_FSVAR_COLORMASK;
   if (key->occlusion_count)
      reasons |= LP_LGPU_FSVAR_OCCLUSION;
   return reasons;
}

bool
lp_lgpu_fs_variant_supported(const struct lp_fragment_shader_variant_key *key)
{
   return lp_lgpu_fs_variant_reasons(key) == 0;
}

/* Emit one LGPU-ACCT declined line per failing gate condition for a
 * variant the sim will not execute (called from the variant-install
 * decision in lp_state_fs.c, the one place the refusal takes
 * effect). Kind names follow the key fields the gate tests:
 * variant_<field>. */
void
lp_lgpu_fs_variant_acct_declined(const struct lp_fragment_shader_variant_key *key)
{
   static const struct {
      unsigned bit;
      const char *kind;
   } kinds[] = {
      { LP_LGPU_FSVAR_NR_CBUFS,     "variant_nr_cbufs" },
      { LP_LGPU_FSVAR_CBUF_FORMAT,  "variant_cbuf_format" },
      { LP_LGPU_FSVAR_ZSBUF,        "variant_zsbuf" },
      { LP_LGPU_FSVAR_CBUF_SAMPLES, "variant_cbuf_samples" },
      { LP_LGPU_FSVAR_MIN_SAMPLES, "variant_min_samples" },
      { LP_LGPU_FSVAR_DEPTH,        "variant_depth" },
      { LP_LGPU_FSVAR_ALPHA,        "variant_alpha" },
      { LP_LGPU_FSVAR_BLEND_LOGICOP, "variant_blend_logicop" },
      { LP_LGPU_FSVAR_BLEND_A2C,    "variant_blend_alpha_to_coverage" },
      { LP_LGPU_FSVAR_BLEND_ENABLE, "variant_blend_enable" },
      { LP_LGPU_FSVAR_COLORMASK,    "variant_colormask" },
      { LP_LGPU_FSVAR_OCCLUSION,    "variant_occlusion" },
   };
   const unsigned reasons = lp_lgpu_fs_variant_reasons(key);
   for (unsigned i = 0; i < sizeof(kinds) / sizeof(kinds[0]); i++)
      if (reasons & kinds[i].bit)
         lp_lgpu_acct_declined("FS", kinds[i].kind);
}

/* ------------------------------------------------------------------ */
/* Gates B-RT+B-ZS: the shim's depth/stencil test and write, a       */
/* scalar transcription of gallivm's lp_build_depth_stencil_test     */
/* (lp_bld_depth.c), driven in the native placement lp_lgpu_zs_      */
/* mode_for() selected. The block model assigns this function to     */
/* BE; on the CTS sim path there is no BE, so the shim stands in     */
/* for it, exactly as it already stands in for SH+BE on the color    */
/* path.                                                             */
/* ------------------------------------------------------------------ */

struct lp_lgpu_zs_env {
   const struct util_format_description *desc;
   bool have_z, have_s, z_float;
   unsigned z_shift, z_width, s_shift;
   struct lp_depth_state depth;
   struct pipe_stencil_state stencil[2];
   uint32_t stencil_ref[2];
   float min_bounds, max_bounds;  /* depth bounds, from the JIT context */
   bool restrict_depth;           /* key->restrict_depth_values */
};

/* lp_build_clamped_float_to_unsigned_norm (lp_bld_conv.c), for the
 * widths a depth channel can have: <= 23 takes the magic-coefficient
 * form (mantissa 23), 24 the iround form. The input is the value the
 * native sequence presents (already clamped by the depth-clamp step
 * when the key restricts depth values); no clamping is added here,
 * so out-of-range inputs wrap exactly as natively. */
static uint32_t
lp_lgpu_float_to_unorm(float z, unsigned width)
{
   if (width == 24) {
      /* scale (2^24 - 1) rounds to 2^24 as an f32 constant, exactly
       * as lp_build_const_vec presents it; iround is rintf. */
      return (uint32_t)rintf(z * 16777215.0f);
   }
   const uint32_t mask = (1u << width) - 1;
   const float scale = (float)((double)mask / (double)(1u << width));
   const float bias = (float)(1u << (23 - width));
   float t = z * scale;
   t = t + bias;
   uint32_t bits;
   memcpy(&bits, &t, sizeof bits);
   return bits & mask;
}

static bool
lp_lgpu_cmp_func(unsigned func, bool less, bool equal, bool greater)
{
   switch (func) {
   case PIPE_FUNC_NEVER:    return false;
   case PIPE_FUNC_LESS:     return less;
   case PIPE_FUNC_EQUAL:    return equal;
   case PIPE_FUNC_LEQUAL:   return less || equal;
   case PIPE_FUNC_GREATER:  return greater;
   case PIPE_FUNC_NOTEQUAL: return !equal;
   case PIPE_FUNC_GEQUAL:   return greater || equal;
   case PIPE_FUNC_ALWAYS:   return true;
   default:                 return false;
   }
}

static bool
lp_lgpu_cmp_f32(unsigned func, float a, float b)
{
   /* Ordered predicates, as lp_build_cmp emits for float types
    * (NOTEQUAL is the ordered-not-equal: true when unordered). */
   return lp_lgpu_cmp_func(func, a < b, a == b, a > b);
}

static bool
lp_lgpu_cmp_u32(unsigned func, uint32_t a, uint32_t b)
{
   return lp_lgpu_cmp_func(func, a < b, a == b, a > b);
}

/* One stencil op with the writemask select lp_build_stencil_op
 * applies to the lanes in its op mask. `which` indexes the op kind:
 * 0 = fail_op, 1 = zfail_op, 2 = zpass_op. */
static uint32_t
lp_lgpu_stencil_op(const struct pipe_stencil_state *st, unsigned which,
                   uint32_t ref, uint32_t val)
{
   const unsigned op = which == 0 ? st->fail_op :
                       which == 1 ? st->zfail_op : st->zpass_op;
   uint32_t res;
   switch (op) {
   case PIPE_STENCIL_OP_KEEP:      res = val; break;
   case PIPE_STENCIL_OP_ZERO:      res = 0; break;
   case PIPE_STENCIL_OP_REPLACE:   res = ref; break;
   case PIPE_STENCIL_OP_INCR:      res = val < 255 ? val + 1 : 255; break;
   case PIPE_STENCIL_OP_DECR:      res = val > 0 ? val - 1 : 0; break;
   case PIPE_STENCIL_OP_INCR_WRAP: res = (val + 1) & 0xff; break;
   case PIPE_STENCIL_OP_DECR_WRAP: res = (val - 1) & 0xff; break;
   case PIPE_STENCIL_OP_INVERT:    res = ~val & 0xff; break;
   default:                        res = val; break;
   }
   return (res & st->writemask) | (val & ~st->writemask & 0xff);
}

/* Run one lane/sample of the native ZS test against a texel.
 * word/word2 are the texel's raw storage words (word2 only for
 * 64-bit formats, where it carries the stencil byte in its low 8
 * bits). z_src is the fragment depth after the native depth-clamp
 * step. Returns the pass verdict; the merged write-back value --
 * stencil ops applied, depth selected -- is returned through
 * out_word/out_word2 and equals the input in every field no enabled
 * state touches. The step order is lp_build_depth_stencil_test's:
 * stencil test (+ fail op), depth bounds (which replaces the
 * current mask the remaining steps consult), depth test, stencil
 * zfail/zpass ops. One deviation, by construction: the native
 * bounds step drops the incoming coverage restriction from the
 * write masks it derives, which would let a bounds-tested draw
 * write ZS for lanes outside its own coverage; this transcription
 * is only ever invoked for covered lanes and its verdict keeps the
 * coverage restriction, so the op masks below are the native ones
 * ANDed with coverage -- identical for every covered lane. */
static bool
lp_lgpu_zs_test(const struct lp_lgpu_zs_env *zs, bool front_facing,
                float z_src, uint32_t word, uint32_t word2,
                uint32_t *out_word, uint32_t *out_word2)
{
   const bool is64 = zs->desc->block.bits > 32;
   /* Extract the framebuffer depth (right-aligned) and stencil. */
   uint32_t z_dst_i = 0;
   float z_dst_f = 0.0f;
   if (zs->have_z) {
      if (zs->z_float) {
         const uint32_t bits = is64 ? word :
            ((word >> zs->z_shift) & 0xffffffffu);
         memcpy(&z_dst_f, &bits, sizeof bits);
         z_dst_i = bits;
      } else {
         z_dst_i = (word >> zs->z_shift) &
                   ((1u << zs->z_width) - 1);
      }
   }
   uint32_t s_val = 0;
   if (zs->have_s)
      s_val = ((is64 ? word2 : word) >> zs->s_shift) & 0xff;

   const struct pipe_stencil_state *st = &zs->stencil[0];
   uint32_t ref = zs->stencil_ref[0];
   if (!front_facing && zs->stencil[1].enabled) {
      st = &zs->stencil[1];
      ref = zs->stencil_ref[1];
   }

   bool cur = true;      /* the current mask (this lane is covered) */
   bool s_pass = true;
   if (zs->stencil[0].enabled) {
      s_pass = lp_lgpu_cmp_u32(st->func,
                               ref & st->valuemask,
                               s_val & st->valuemask);
      if (!s_pass)
         s_val = lp_lgpu_stencil_op(st, 0, ref, s_val);
   }

   if (zs->depth.depth_bounds_test) {
      bool b_pass;
      if (zs->z_float) {
         /* lp_build_cmp's OGE/ULE pair: negated ordered compares,
          * so an unordered (NaN) stored depth passes, as natively. */
         b_pass = !(z_dst_f < zs->min_bounds) &&
                  !(z_dst_f > zs->max_bounds);
      } else {
         const float fmin = fmaxf(0.0f, zs->min_bounds);
         const float fmax = fminf(1.0f, zs->max_bounds);
         const uint32_t bmin = lp_lgpu_float_to_unorm(fmin, zs->z_width);
         const uint32_t bmax = lp_lgpu_float_to_unorm(fmax, zs->z_width);
         b_pass = z_dst_i >= bmin && z_dst_i <= bmax;
      }
      cur = b_pass;
   }

   bool pass;
   uint32_t z_new_i = z_dst_i;  /* right-aligned merged depth */
   float z_new_f = z_dst_f;
   if (zs->depth.enabled) {
      bool z_pass;
      uint32_t z_src_i = 0;
      if (zs->z_float) {
         z_pass = lp_lgpu_cmp_f32(zs->depth.func, z_src, z_dst_f);
      } else {
         z_src_i = lp_lgpu_float_to_unorm(z_src, zs->z_width);
         z_pass = lp_lgpu_cmp_u32(zs->depth.func, z_src_i, z_dst_i);
      }
      const bool cur2 = cur && s_pass;
      if (zs->depth.writemask && cur2 && z_pass) {
         z_new_i = z_src_i;
         z_new_f = z_src;
      }
      if (zs->stencil[0].enabled) {
         if (cur2 && !z_pass)
            s_val = lp_lgpu_stencil_op(st, 1, ref, s_val);
         if (cur2 && z_pass)
            s_val = lp_lgpu_stencil_op(st, 2, ref, s_val);
      }
      pass = cur2 && z_pass;
   } else {
      if (zs->stencil[0].enabled && cur && s_pass)
         s_val = lp_lgpu_stencil_op(st, 2, ref, s_val);
      pass = cur && s_pass;
   }

   /* Merge back, preserving every untouched field. */
   uint32_t ow = word, ow2 = word2;
   if (zs->have_z) {
      if (is64) {
         memcpy(&ow, &z_new_f, sizeof ow);
      } else if (zs->z_float) {
         uint32_t bits;
         memcpy(&bits, &z_new_f, sizeof bits);
         ow = (ow & ~(0xffffffffu << zs->z_shift)) |
              (bits << zs->z_shift);
      } else {
         const uint32_t zmask = ((1u << zs->z_width) - 1) << zs->z_shift;
         ow = (ow & ~zmask) | ((z_new_i << zs->z_shift) & zmask);
      }
   }
   if (zs->have_s) {
      if (is64)
         ow2 = (ow2 & ~0xffu) | (s_val & 0xff);
      else
         ow = (ow & ~(0xffu << zs->s_shift)) |
              ((s_val & 0xff) << zs->s_shift);
   }
   *out_word = ow;
   *out_word2 = ow2;
   return pass;
}

static void
lp_lgpu_zs_texel_load(const uint8_t *ptr, unsigned bytes,
                      uint32_t *word, uint32_t *word2)
{
   *word = 0;
   *word2 = 0;
   if (bytes == 8) {
      uint64_t w64;
      memcpy(&w64, ptr, 8);
      *word = (uint32_t)w64;
      *word2 = (uint32_t)(w64 >> 32);
   } else if (bytes > 0) {
      memcpy(word, ptr, bytes <= 4 ? bytes : 4);
   }
}

static void
lp_lgpu_zs_texel_store(uint8_t *ptr, unsigned bytes,
                       uint32_t word, uint32_t word2)
{
   if (bytes == 8) {
      const uint64_t w64 = (uint64_t)word | ((uint64_t)word2 << 32);
      memcpy(ptr, &w64, 8);
   } else if (bytes > 0) {
      memcpy(ptr, &word, bytes <= 4 ? bytes : 4);
   }
}

/* ------------------------------------------------------------------ */
/* sRGB output conversion (gates B-RT+B-ZS).                          */
/*                                                                    */
/* The generic util pack encodes sRGB with the exact curve; the       */
/* native compiler encodes with lp_build_linear_to_srgb's rational-   */
/* polynomial approximation (lp_bld_format_srgb.c), which differs     */
/* by 1 ulp on some inputs (0.5 -> 187 native, 188 exact). For the     */
/* 4x8 sRGB formats the native store path is                          */
/* lp_build_float_to_srgb_packed: channels 0..2 through that          */
/* approximation, alpha through iround(clamp01(a) * 255). The two     */
/* helpers below transcribe that path op for op (the fast rsqrt is    */
/* the raw SSE rsqrt instruction, no Newton step; lp_build_mad is     */
/* an FMA on this target; iround is round-to-nearest-even), and the   */
/* pack entry assembles the texel from the channel shifts. sRGB       */
/* formats outside this class stay refused at the gate.               */
/* ------------------------------------------------------------------ */

static float
lp_lgpu_rsqrt_approx(float x)
{
#if defined(__x86_64__) && defined(__SSE__)
   return _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x)));
#else
   return 1.0f / sqrtf(x);
#endif
}

static uint32_t
lp_lgpu_linear_to_srgb(float x, unsigned chan_bits)
{
   x = fmaxf(0.0f, fminf(1.0f, x));
   const float x05 = x * lp_lgpu_rsqrt_approx(x);
   const float t = x05 * x;
   const float x0375 = lp_lgpu_rsqrt_approx(lp_lgpu_rsqrt_approx(t));
   const float a_const = (float)(0.675f * 1.0622 * 255.0);
   const float b_const = (float)(0.325f * 1.0622 * 255.0);
   const float c_const = -0.0620f * 255.0f;
   const float pow_final = a_const * x0375 + fmaf(b_const, x05, c_const);
   const float lin = x * (12.92f * 255.0f);
   float v = x <= 0.0031308f ? lin : pow_final;
   if (chan_bits != 8)
      v *= (float)((1u << chan_bits) - 1) / 255.0f;
   return (uint32_t)rintf(v);
}

static bool
lp_lgpu_srgb_manual_class(const struct util_format_description *desc)
{
   if (desc->block.bits != 32 || desc->nr_channels < 3)
      return false;
   for (unsigned c = 0; c < desc->nr_channels; c++)
      if (desc->channel[c].type != UTIL_FORMAT_TYPE_VOID &&
          desc->channel[c].size != 8)
         return false;
   return true;
}

static void
lp_lgpu_pack_rgba(enum pipe_format fmt, uint8_t *dst,
                  const void *rgba_words)
{
   const uint32_t *rgba = (const uint32_t *)rgba_words;
   const struct util_format_description *desc =
      util_format_description(fmt);
   if (desc->colorspace == UTIL_FORMAT_COLORSPACE_SRGB &&
       lp_lgpu_srgb_manual_class(desc)) {
      uint32_t word = 0;
      for (unsigned c = 0; c < 4; c++) {
         if (desc->swizzle[c] > PIPE_SWIZZLE_W)
            continue;
         const struct util_format_channel_description *ch =
            &desc->channel[desc->swizzle[c]];
         float v;
         memcpy(&v, &rgba[c], sizeof v);
         const uint32_t bits = c < 3
            ? lp_lgpu_linear_to_srgb(v, ch->size)
            : (uint32_t)rintf(fmaxf(0.0f, fminf(1.0f, v)) * 255.0f);
         word |= bits << ch->shift;
      }
      memcpy(dst, &word, sizeof word);
      return;
   }
   util_format_pack_rgba(fmt, dst, rgba_words, 1);
}

/* The fragment depth at (lane, sample): the interpolated-z plane
 * evaluated exactly as the interp op evaluates it (the pinned
 * sample-position convention), then lp_build_depth_clamp's steps --
 * the [0,1] restriction when the key restricts depth values, then
 * the viewport clamp when the key carries depth_clamp. */
static float
lp_lgpu_zs_eval(const void *a0, const void *dadx, const void *dady,
                int x, int y, unsigned dx, unsigned dy, unsigned s,
                unsigned nr_samples, const struct lp_lgpu_zs_env *zs,
                const struct lp_jit_context *context, unsigned vp_index)
{
   const float *za0 = (const float *)a0;
   const float *zdadx = (const float *)dadx;
   const float *zdady = (const float *)dady;
   float px = (float)(x + (int)dx), py = (float)(y + (int)dy);
   if (nr_samples > 1) {
      px += lp_lgpu_fs_sample_pos[s][0];
      py += lp_lgpu_fs_sample_pos[s][1];
   }
   float z = fmaf(zdadx[2], px, za0[2]);
   z = fmaf(zdady[2], py, z);
   /* The polygon offset (depth bias): the setup stores it in the
    * X component of the position a0 coefficient, and the native
    * interp adds it to the interpolated z before the depth clamp
    * (lp_bld_interp.c, attribs[0][2]). */
   z += za0[0];
   if (zs->restrict_depth)
      z = fmaxf(0.0f, fminf(1.0f, z));
   if (lp_lgpu_fs_key_depth_clamp) {
      const struct lp_jit_viewport *vp = &context->viewports[vp_index];
      z = fmaxf(vp->min_depth, fminf(vp->max_depth, z));
   }
   return z;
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
    * shades the swizzled pixel below). The invocation mask carries
    * one 16-bit group per sample (sample s at bits [16s, 16s+16)
    * of the mask0/mask1 pair); each group permutes exactly as the
    * single group did before MS support. A min_samples == 1
    * variant executes once under the OR of the groups (the
    * recombined mask) and replicates its stores to every covered
    * sample plane; a min_samples == coverage variant re-runs per
    * sample under that sample's group (see the iteration code
    * below). */
   const unsigned nr_samples =
      lp_lgpu_fs_nr_samples >= 1 &&
      lp_lgpu_fs_nr_samples <= LP_MAX_SAMPLES
         ? lp_lgpu_fs_nr_samples : 1;
   uint32_t group_mask[LP_MAX_SAMPLES] = { 0 };
   uint32_t stamp_mask = 0;
   for (unsigned s = 0; s < nr_samples; s++) {
      const uint32_t raw_mask = (uint32_t)(
         (s < 4 ? (mask0 >> (16 * s)) : (mask1 >> (16 * (s - 4)))) &
         0xFFFFu);
      for (unsigned i = 0; i < 16; i++) {
         const unsigned dx = (i & 1) + ((i & 4) >> 1);
         const unsigned dy = ((i & 2) >> 1) + ((i & 8) >> 2);
         if (raw_mask & (1u << (dy * 4 + dx)))
            group_mask[s] |= 1u << i;
      }
      /* State sample mask (gates item 6): generate_fragment ANDs
       * each sample plane's mask with the state sample-mask bit
       * for that sample when it builds mask_store (lp_state_fs.c)
       * -- before execution, pipeline statistics and stores.
       * Mirror it here, immediately after the permute and before
       * the invocation count and the stamp_mask early-out below:
       * a sample whose state bit is clear contributes no coverage
       * at all. Native applies the AND only for multisample-keyed
       * variants, hence the gate on the recorded key flag. */
      if (lp_lgpu_fs_multisample &&
          !(context->sample_mask & (1u << s)))
         group_mask[s] = 0;
      stamp_mask |= group_mask[s];
   }
   /* Coverage snapshot for the centroid computation below: the
    * native offsets read the coverage mask as handed in, before any
    * depth/stencil test modifies it. */
   uint32_t cov_mask[LP_MAX_SAMPLES];
   memcpy(cov_mask, group_mask, sizeof cov_mask);

   /* Depth/stencil (gates B-RT+B-ZS): the env is the launch's ZS
    * state; the early test (when the placement selects one) runs
    * here, before the body -- it updates the group masks the
    * invocation count and the warp's initial-dead mask are taken
    * from, exactly as the native early test updates the mask the
    * JIT counts and executes with. A deferred (early-test /
    * late-write) placement stashes the merged texel words for the
    * post-body write under the final mask. */
   struct lp_lgpu_zs_env zs_env;
   memset(&zs_env, 0, sizeof zs_env);
   const bool zs_active = lp_lgpu_fs_zs_mode != 0 && depth != NULL;
   const unsigned zs_texel_bytes = zs_active
      ? util_format_description(lp_lgpu_fs_key_zsbuf_format)->block.bits / 8
      : 0;
   uint32_t zs_def_word[LP_MAX_SAMPLES][16];
   uint32_t zs_def_word2[LP_MAX_SAMPLES][16];
   if (zs_active) {
      const struct util_format_description *d =
         util_format_description(lp_lgpu_fs_key_zsbuf_format);
      zs_env.desc = d;
      zs_env.depth = lp_lgpu_fs_key_depth;
      zs_env.stencil[0] = lp_lgpu_fs_key_stencil[0];
      zs_env.stencil[1] = lp_lgpu_fs_key_stencil[1];
      zs_env.stencil_ref[0] = context->stencil_ref_front;
      zs_env.stencil_ref[1] = context->stencil_ref_back;
      zs_env.min_bounds = context->min_depth_bounds;
      zs_env.max_bounds = context->max_depth_bounds;
      zs_env.restrict_depth = lp_lgpu_fs_key_restrict_depth;
      if (d->swizzle[0] < 4) {
         const struct util_format_channel_description *ch =
            &d->channel[d->swizzle[0]];
         zs_env.have_z = true;
         zs_env.z_float = ch->type == UTIL_FORMAT_TYPE_FLOAT;
         zs_env.z_shift = ch->shift;
         zs_env.z_width = ch->size;
      }
      if (d->swizzle[1] < 4) {
         zs_env.have_s = true;
         zs_env.s_shift = d->block.bits > 32
            ? 0 : d->channel[d->swizzle[1]].shift;
      }
   }
   if (zs_active && (lp_lgpu_fs_zs_mode & LP_LGPU_ZS_EARLY_TEST)) {
      for (unsigned s = 0; s < nr_samples; s++) {
         for (unsigned i = 0; i < 16; i++) {
            if (!(group_mask[s] & (1u << i)))
               continue;
            const unsigned dx = (i & 1) + ((i & 4) >> 1);
            const unsigned dy = ((i & 2) >> 1) + ((i & 8) >> 2);
            uint8_t *ptr = depth + (size_t)s * depth_sample_stride +
                           (size_t)dy * depth_stride +
                           (size_t)dx * zs_texel_bytes;
            uint32_t word, word2, ow, ow2;
            lp_lgpu_zs_texel_load(ptr, zs_texel_bytes, &word, &word2);
            const float z = lp_lgpu_zs_eval(
               a0, dadx, dady, x, y, dx, dy, s, nr_samples, &zs_env,
               context, thread_data->raster_state.viewport_index);
            const bool pass = lp_lgpu_zs_test(&zs_env, facing != 0, z,
                                              word, word2, &ow, &ow2);
            if (lp_lgpu_fs_zs_mode & LP_LGPU_ZS_EARLY_WRITE) {
               lp_lgpu_zs_texel_store(ptr, zs_texel_bytes, ow, ow2);
            } else {
               zs_def_word[s][i] = ow;
               zs_def_word2[s][i] = ow2;
            }
            if (!pass)
               group_mask[s] &= ~(1u << i);
         }
      }
      stamp_mask = 0;
      for (unsigned s = 0; s < nr_samples; s++)
         stamp_mask |= group_mask[s];
   }

   /* Pipeline statistics (FRAGMENT_SHADER_INVOCATIONS): count the
    * invocations the way the JIT-emitted code does. In
    * generate_fs_loop (lp_state_fs.c) the increment is emitted at
    * shader entry, before the shader body runs: per loop iteration
    * it adds the popcount of the execution mask -- the coverage
    * mask as modified by the early depth/stencil test -- to
    * thread_data->ps_invocations via lp_build_occlusion_count.
    * The mask at the equivalent point here is the coverage mask
    * the rasterizer handed in, as modified by the early
    * depth/stencil test above when the variant's placement has one
    * (the late placement counts the pre-test mask, as natively),
    * and the per-stamp total is its popcount. The count precedes the body in the JIT too, so
    * discards in the shader cannot subtract from it. The JIT skips
    * the count for the null shader (num_instructions <= 1); that
    * case cannot reach the sim, because the translator declines
    * any FS that writes no color output (lp_lgpu_nir.c) and the
    * shim is only installed for translated programs. For an MS
    * variant stamp_mask is the recombined (OR) mask, which is
    * also the mask the native loop counts with at min_samples
    * == 1. At min_samples > 1 the native increment sits inside
    * the sample loop and counts each iteration's forced mask, so
    * the total is the sum of the groups' popcounts. */
   if (lp_lgpu_fs_min_samples > 1) {
      unsigned total = 0;
      for (unsigned s = 0; s < nr_samples; s++)
         total += __builtin_popcount(group_mask[s]);
      thread_data->ps_invocations += total;
   } else {
      thread_data->ps_invocations += __builtin_popcount(stamp_mask);
   }

   if (!stamp_mask) {
         return;
   }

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

   /* ISA section 9: FS a0 = param block pointer (a GPU address in
    * the section 6 space; the block itself is registered in the
    * launch's region table below). S3 fills the descriptor tables
    * + handle words (isa/lgpu_isa.py param-block layout) when the
    * program uses textures; other programs keep the zeroed
    * placeholder behavior of S2. S5: the block also carries the
    * constant-buffer bases (words 36..51, for FS load_ubo / push
    * constants) and the position plane coefficients at word
    * LGPU_PARAM_FS_POS_W (byte 272). Every base published here is
    * the GPU address of its object: constant buffers that are
    * descriptor sets are published as their shadow (descriptor
    * fields inside hold GPU addresses), everything else through
    * the registry. */
   uint32_t params[LGPU_PARAM_FS_POS_W + 6] = { 0 };
   struct lp_lgpu_launch_regions *lr = lp_lgpu_launch_begin();
   bool publish_failed = false;
   {
      /* Position slot z/w plane coefficients: the JIT coefficient
       * arrays are [attrib][chan] with attrib 0 = position, so the
       * z and w planes are flat indices 2 and 3 (the same indices
       * the interp w triple below reads). */
      float *pos = (float *)&params[LGPU_PARAM_FS_POS_W];
      /* Native attribs[0][2] carries the polygon offset (stored in
       * a0[0]) added to the plane value; fold it into the published
       * a0 so the interpreter's position z matches. */
      pos[0] = src_a0[2] + src_a0[0];
      pos[1] = src_dadx[2];
      pos[2] = src_dady[2];
      pos[3] = src_a0[3];
      pos[4] = src_dadx[3];
      pos[5] = src_dady[3];
      /* Constant-buffer bases for FS load_ubo. */
      for (unsigned i = 0; i < LP_MAX_TGSI_CONST_BUFFERS; i++) {
         const uint8_t *host = (const uint8_t *)(uintptr_t)res->constants[i].u;
         if (!host)
            continue;
         const size_t bytes = (size_t)res->constants[i].num_elements * 4;
         /* Zero-size slots (llvmpipe's dummy for unbound slots)
          * publish base 0, as in the CS shim: no region backs
          * them, so an access faults cleanly as unmapped. */
         uint32_t gpu = 0;
         if (bytes) {
            gpu = lp_lgpu_launch_add_desc_set(lr, host, bytes);
            if (!gpu)
               gpu = lp_lgpu_launch_add(lr, host, bytes);
            if (!gpu)
               publish_failed = true;
         }
         params[LGPU_PARAM_FS_CONST_BASE_W + i] = gpu;
      }
      /* M5 (E-M5-2): FS SSBO base VAs at words 52 + binding. The
       * pinned FS area holds 16 bases (words 52..67; isa
       * PARAM_FS_SSBO_BASE_W, bindings 0..15) while the JIT
       * resources array carries LP_MAX_TGSI_SHADER_BUFFERS (32)
       * entries -- bound the loop by the area, not the array. */
      for (unsigned i = 0; i < 16; i++) {
         const uint8_t *host = (const uint8_t *)(uintptr_t)res->ssbos[i].u;
         if (!host)
            continue;
         uint32_t gpu = 0;
         if (res->ssbos[i].num_elements) {
            gpu = lp_lgpu_launch_add(lr, host,
                                     res->ssbos[i].num_elements);
            if (!gpu)
               publish_failed = true;
         }
         params[LGPU_PARAM_FS_SSBO_BASE_W + i] = gpu;
      }
      /* M5: acceleration-structure handles. Each AS slot names a
       * u64 inside a constant buffer (the descriptor set's AS
       * entry); publish its value -- the AS buffer's GPU address
       * (the value in set memory is the host address lvp assigned;
       * the registry resolves it to the GPU space) -- at handle
       * word 4 + slot. */
      for (unsigned i = 0; i < prog->nr_as_slots; i++) {
         const uint8_t *cbuf_base =
            (const uint8_t *)(uintptr_t)res->constants[prog->as_slots[i].cbuf_idx].u;
         uint64_t va = 0;
         if (cbuf_base)
            memcpy(&va, cbuf_base + prog->as_slots[i].offset, 8);
         const uint32_t gpu = va
            ? lp_lgpu_launch_add(lr, (const void *)(uintptr_t)va, 1)
            : 0;
         if (va && !gpu)
            publish_failed = true;
         params[LGPU_PARAM_FIRST_HANDLE_W + i] = gpu;
         if (lp_lgpu_debug_enabled())
            fprintf(stderr, "lp_lgpu: FS as slot %u: addr 0x%llx "
                    "gpu 0x%x\n", i, (unsigned long long)va, gpu);
      }
   }
   /* The stack arena and the param block itself join the table. */
   const uint32_t stack_gpu =
      lp_lgpu_launch_add(lr, lp_lgpu_fs_stack_base(),
                         LP_LGPU_WARP_WIDTH * LP_LGPU_STACK_PER_LANE);
   const uint32_t params_gpu =
      lp_lgpu_launch_add(lr, params, sizeof(params));
   if (!stack_gpu || !params_gpu)
      publish_failed = true;
   if (publish_failed) {
      /* No native pointer to fall back to at this call site; the
       * tile is dropped and the refusal accounted once per
       * program, exactly like a tex publish refusal below. */
      if (!prog->publish_declined_reported) {
         ((struct lp_lgpu_program *)prog)->publish_declined_reported =
            true;
         lp_lgpu_acct_declined("FS", "publish");
      }
      return;
   }
   uint8_t img_table[LP_LGPU_TEX_IMG_TABLE_BYTES];
   uint8_t samp_table[LP_LGPU_TEX_SAMP_TABLE_BYTES];
   struct lp_lgpu_tex_ctx tex_ctx;
   memset(&tex_ctx, 0, sizeof(tex_ctx));
   if (prog->uses_textures) {
      /* Shared with the CS shim (lp_lgpu_tex.c): resolve the
       * program's tex slots against this draw's resources and
       * publish the resident tables + handles at the FS handle
       * area (table words 0..3, handles at 4 + slot). */
      const struct lp_lgpu_index_units index_units = {
         lp_lgpu_fs_key_samplers, lp_lgpu_fs_key_nr_views,
         lp_lgpu_fs_key_nr_samplers
      };
      /* The draw's live framebuffer outputs for fb-output slot
       * publication (the load_output family, ruling A,
       * 2026-12-17): per output, the surface origin behind this
       * stamp's color pointer -- color[rt] addresses the stamp's
       * top-left texel of the surface's selected layer/view, so
       * the origin is that pointer walked back by the stamp
       * anchor -- with the launch's row and sample strides, the
       * framebuffer dimensions prepare() stashed, and the
       * variant key's per-output sample count and format.  An
       * output with no surface or no format stays baseless and
       * its slot refuses publication in the table builder. */
      struct lp_lgpu_fb_outputs fb_outputs;
      memset(&fb_outputs, 0, sizeof(fb_outputs));
      fb_outputs.nr_cbufs = lp_lgpu_fs_fb_nr_cbufs;
      fb_outputs.view_index = thread_data->raster_state.view_index;
      for (unsigned rt = 0; rt < PIPE_MAX_COLOR_BUFS; rt++) {
         const enum pipe_format fmt = lp_lgpu_fs_key_cbuf_format[rt];
         if (rt < fb_outputs.nr_cbufs && color[rt] &&
             fmt != PIPE_FORMAT_NONE) {
            struct lp_lgpu_fb_output *fo = &fb_outputs.rt[rt];
            fo->base = color[rt]
               - (size_t)y * stride[rt]
               - (size_t)x * util_format_get_blocksize(fmt);
            fo->row_stride = stride[rt];
            fo->sample_stride = color_sample_stride[rt];
            fo->width = lp_lgpu_fs_fb_width[rt];
            fo->height = lp_lgpu_fs_fb_height[rt];
            fo->nr_samples = lp_lgpu_fs_key_cbuf_nr_samples[rt];
            fo->format = fmt;
         }
      }
      if (!lp_lgpu_tex_build_tables(prog, res, &index_units,
                                     &fb_outputs,
                                     LGPU_PARAM_IMG_TABLE_BASE_W,
                                     LGPU_PARAM_FIRST_HANDLE_W,
                                     params, &tex_ctx,
                                     img_table, samp_table, lr)) {
         /* The rasterizer has no native pointer to fall back to
          * at this call site (jit_function IS this function), so
          * the tile is dropped; the refusal is still accounted
          * (once per program) so the case is not counted retired. */
         if (!prog->publish_declined_reported) {
            ((struct lp_lgpu_program *)prog)->publish_declined_reported =
               true;
            lp_lgpu_acct_declined("FS", "publish");
         }
         return;
      }
   }

   /* The warp table is the whole registered address space (see
    * the CS shim): trace handles and BDA values inside buffers
    * name objects this launch did not publish. */
   lp_lgpu_launch_add_all(lr);
   if (lr->overflow) {
      if (!prog->publish_declined_reported) {
         ((struct lp_lgpu_program *)prog)->publish_declined_reported =
            true;
         lp_lgpu_acct_declined("FS", "publish");
      }
      return;
   }

   /* Sample iteration (gates item 6). Tier 1 (min_samples == 1):
    * one execution under the recombined mask, stores replicated
    * to every covered sample plane. Tier 2 (min_samples ==
    * coverage_samples > 1): the warp re-runs once per sample with
    * the state the native sample loop forces -- the iteration's
    * own coverage group as the execution mask, SAMPLEID = the
    * sample index, AT_SAMPLE evaluation at that sample's position
    * -- and stores to that sample's plane only; side effects
    * re-execute per sample, as natively. The CENTROID deltas
    * follow llvmpipe's centroid rule (calc_centroid_offsets) over
    * the stamp's full per-sample coverage in BOTH tiers (the
    * native offsets read the whole mask store in both modes):
    * every sample covered -> the center; else the lowest-index
    * covered sample's position; none covered -> the nonecovered
    * position (the center when the state sample mask is empty or
    * covers every sample, else the position of its lowest set
    * sample).
    *
    * Op-level interp convention (pinned, gates item 6): the interp
    * op evaluates the coefficient planes at the lane pixel's
    * integer index plus a per-mode delta, add-then-fma. The delta
    * channels carry ABSOLUTE in-pixel positions in the planes'
    * window frame -- the same quantities the native builder adds
    * to its integer pixel offset (lp_bld_interp.c:449-450):
    * AT_SAMPLE carries sample_pos[k] (sample_pos[0] in Tier 1,
    * the iteration's own sample in Tier 2); CENTROID carries
    * calc_centroid_offsets' return value (lp_bld_interp.c:
    * 205-257) -- the lowest-index covered sample's position, 0.5
    * (pix_center_offset) when every sample is covered, the
    * nonecovered position when none is. Plain (unqualified)
    * inputs carry delta 0: the base point itself is their
    * evaluation point, exactly as before MS support. That is the
    * faithful choice, not an approximation -- at coverage 1 the
    * native builder adds no mode offset at all (every offset in
    * lp_bld_interp.c is gated on coverage_samples > 1), so the
    * base point is the native point on the shared planes; and
    * the qualifier displacements are the only per-mode
    * displacements the native MS path applies on top of that
    * same base. The launch therefore leaves both channels zero
    * at coverage 1 even though the position table's single
    * entry is the center: a 0.5 delta there would move
    * single-sample CENTROID/AT_SAMPLE evaluations off the
    * native point. */
   const bool per_sample = lp_lgpu_fs_min_samples > 1;
   const unsigned nr_iterations = per_sample ? nr_samples : 1;
   float cent_dx[16] = { 0 }, cent_dy[16] = { 0 };
   if (nr_samples > 1) {
      const uint32_t all = (1u << nr_samples) - 1;
      const uint32_t smask = context->sample_mask & all;
      float none_dx = 0.5f, none_dy = 0.5f;
      if (smask && smask != all) {
         const unsigned f = __builtin_ctz(smask);
         none_dx = lp_lgpu_fs_sample_pos[f][0];
         none_dy = lp_lgpu_fs_sample_pos[f][1];
      }
      for (unsigned i = 0; i < 16; i++) {
         unsigned covered = 0;
         for (unsigned s = 0; s < nr_samples; s++)
            if (cov_mask[s] & (1u << i))
               covered |= 1u << s;
         if (covered == all) {
            cent_dx[i] = 0.5f;
            cent_dy[i] = 0.5f;
         } else if (covered) {
            const unsigned f = __builtin_ctz(covered);
            cent_dx[i] = lp_lgpu_fs_sample_pos[f][0];
            cent_dy[i] = lp_lgpu_fs_sample_pos[f][1];
         } else {
            cent_dx[i] = none_dx;
            cent_dy[i] = none_dy;
         }
      }
   }

   for (unsigned iter = 0; iter < nr_iterations; iter++) {
      const uint32_t iter_mask =
         per_sample ? group_mask[iter] : stamp_mask;
      const unsigned iter_sample = per_sample ? iter : 0;

      struct lp_lgpu_fs_csr csr;
      csr.facing = facing;
      csr.view_index = thread_data->raster_state.view_index;
      csr.sample_id = iter_sample;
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
      /* Helper = born dead: a stamp lane outside the iteration's
       * coverage mask. Lanes past the stamp width never execute. */
      for (unsigned i = 0; i < LP_LGPU_WARP_WIDTH; i++)
         csr.helper[i] = (i < 16 && !(iter_mask & (1u << i))) ? 1 : 0;

      struct lp_lgpu_fb_fetch_env fb_env;
      fb_env.ctx = &tex_ctx;
      fb_env.csr = &csr;

      struct lp_lgpu_warp_state w;
      memset(&w, 0, sizeof(w));
      /* All 16 stamp lanes execute; lanes outside the iteration
       * mask are born dead (helpers): they run data flow (interp,
       * tex — quad derivatives need their true coords) but have
       * no side effects. The commit loop below still gates on the
       * iteration mask. */
      w.initial_mask = 0xFFFF;
      w.initial_dead = (~iter_mask) & 0xFFFF;
      w.trace_op = lp_lgpu_fs_trace_op;
      w.trace_opaque = NULL;
      if (prog->uses_textures) {
         w.tex_op = lp_lgpu_tex_op;
         w.tex_opaque = &tex_ctx;
         w.fb_fetch = lp_lgpu_fs_fb_fetch;
         w.fb_fetch_opaque = &fb_env;
         w.tex_img_table = img_table;
         w.tex_img_table_bytes = tex_ctx.nr_img_entries * LGPU_IMG_DESC_SIZE;
         w.tex_samp_table = samp_table;
         w.tex_samp_table_bytes = tex_ctx.nr_samp_entries * LGPU_SAMP_DESC_SIZE;
      }
      w.csr_read = lp_lgpu_fs_csr_read;
      w.csr_opaque = &csr;
      w.atomic_op = lp_lgpu_host_atomic;
      w.atomic_opaque = NULL;
      w.regions = lr->e;
      w.nr_regions = lr->n;
      w.region_cache = -1;
      w.stack_gpu_base = stack_gpu;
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
         w.x[i][10] = params_gpu; /* a0 */
         w.x[i][2] = stack_gpu +
                     (uint32_t)(i + 1) * LP_LGPU_STACK_PER_LANE; /* sp */
      }
      /* AT_SAMPLE delta: the iteration sample's absolute
       * in-pixel position (pinned convention above); zero at
       * coverage 1, where native applies no qualifier
       * displacement. */
      w.interp_samp_dx = nr_samples > 1
         ? lp_lgpu_fs_sample_pos[iter_sample][0] : 0.0f;
      w.interp_samp_dy = nr_samples > 1
         ? lp_lgpu_fs_sample_pos[iter_sample][1] : 0.0f;
      for (unsigned i = 0; i < 16; i++) {
         w.interp_cent_dx[i] = cent_dx[i];
         w.interp_cent_dy[i] = cent_dy[i];
      }

      const int rc = lp_lgpu_warp_run(&w, prog->words, prog->n_words);
      if (rc != 0) {
         if (w.fault_access)
            fprintf(stderr, "lp_lgpu: FS memory fault at pc=%u: %s at "
                    "GPU 0x%08x\n", w.fault_pc,
                    w.fault_access == LP_LGPU_FAULT_LOAD ? "load" :
                    w.fault_access == LP_LGPU_FAULT_STORE ? "store" : "amo",
                    w.fault_addr);
         else
            fprintf(stderr, "lp_lgpu: FS interpreter fault at pc=%u "
                    "word=0x%08x\n", w.fault_pc, w.fault_word);
         return;
      }
      /* Commit RT 0 through the tile-local color buffer (stamp-relative
       * pointer; only the in-stamp lane offset is added — S1 finding).
       * Tier 1 replicates the single per-pixel result to every sample
       * plane the pixel is covered in (the native blend epilogue at
       * min_samples == 1); Tier 2 stores the iteration's result to
       * its own plane only. Each plane is offset by the color sample
       * stride. At one sample this is exactly the pre-MS loop. */
      /* The iteration's final masks: the group mask minus the
       * lanes the run killed (discard / helper kill), further
       * reduced by the late depth/stencil test when the placement
       * has one. The deferred early placement writes its stashed
       * texel words under exactly this mask. */
      uint32_t color_mask[LP_MAX_SAMPLES];
      for (unsigned s = 0; s < nr_samples; s++)
         color_mask[s] = group_mask[s];
      if (zs_active) {
         const uint32_t alive = ~w.exec_killed & 0xFFFFu;
         if (lp_lgpu_fs_zs_mode & LP_LGPU_ZS_LATE_TEST) {
            const unsigned ls_begin = per_sample ? iter : 0;
            const unsigned ls_end = per_sample ? iter + 1 : nr_samples;
            for (unsigned s = ls_begin; s < ls_end; s++) {
               uint32_t pm = 0;
               for (unsigned i = 0; i < 16; i++) {
                  if (!((group_mask[s] & alive) & (1u << i)))
                     continue;
                  const unsigned dx = (i & 1) + ((i & 4) >> 1);
                  const unsigned dy = ((i & 2) >> 1) + ((i & 8) >> 2);
                  uint8_t *ptr = depth +
                     (size_t)s * depth_sample_stride +
                     (size_t)dy * depth_stride +
                     (size_t)dx * zs_texel_bytes;
                  uint32_t word, word2, ow, ow2;
                  lp_lgpu_zs_texel_load(ptr, zs_texel_bytes,
                                        &word, &word2);
                  const float z = lp_lgpu_zs_eval(
                     a0, dadx, dady, x, y, dx, dy, s, nr_samples,
                     &zs_env, context,
                     thread_data->raster_state.viewport_index);
                  if (lp_lgpu_zs_test(&zs_env, facing != 0, z,
                                      word, word2, &ow, &ow2))
                     pm |= 1u << i;
                  /* The merged word is stored for every tested
                   * lane, passing or not: the stencil fail/zfail
                   * ops live in it. */
                  if (lp_lgpu_fs_zs_mode & LP_LGPU_ZS_LATE_WRITE)
                     lp_lgpu_zs_texel_store(ptr, zs_texel_bytes,
                                            ow, ow2);
               }
               color_mask[s] = group_mask[s] & alive & pm;
            }
         } else {
            for (unsigned s = 0; s < nr_samples; s++)
               color_mask[s] = group_mask[s] & alive;
            if ((lp_lgpu_fs_zs_mode & LP_LGPU_ZS_EARLY_TEST) &&
                (lp_lgpu_fs_zs_mode & LP_LGPU_ZS_LATE_WRITE)) {
               for (unsigned s = 0; s < nr_samples; s++) {
                  for (unsigned i = 0; i < 16; i++) {
                     if (!(color_mask[s] & (1u << i)))
                        continue;
                     const unsigned dx = (i & 1) + ((i & 4) >> 1);
                     const unsigned dy = ((i & 2) >> 1) + ((i & 8) >> 2);
                     uint8_t *ptr = depth +
                        (size_t)s * depth_sample_stride +
                        (size_t)dy * depth_stride +
                        (size_t)dx * zs_texel_bytes;
                     lp_lgpu_zs_texel_store(ptr, zs_texel_bytes,
                                            zs_def_word[s][i],
                                            zs_def_word2[s][i]);
                  }
               }
            }
         }
      }
      /* Color commit, generalized (gates B-RT+B-ZS): every output
       * the key carries, packed through its own format's generic
       * pack entry and bounded by its own sample count -- the
       * native loop's shape. Outputs the shader never wrote stay
       * untouched (rt_written), exactly as natively. The register
       * block already holds each channel in the representation the
       * format's pack class consumes (float bits for float and
       * normalized classes, raw integers for the integer classes);
       * the alpha-to-one fixup supplies 1.0 in that same
       * representation. */
      for (unsigned rt = 0; rt < lp_lgpu_fs_fb_nr_cbufs; rt++) {
         if (!color[rt])
            continue;
         const enum pipe_format cfmt = lp_lgpu_fs_key_cbuf_format[rt];
         const unsigned rt_samples =
            lp_lgpu_fs_key_cbuf_nr_samples[rt] >= 1
               ? lp_lgpu_fs_key_cbuf_nr_samples[rt] : 1;
         if (per_sample && iter >= rt_samples)
            continue;
         const unsigned s_begin = per_sample ? iter : 0;
         const unsigned s_end = per_sample ? iter + 1 : rt_samples;
         const unsigned blocksize = util_format_get_blocksize(cfmt);
         for (unsigned s = s_begin; s < s_end; s++) {
         for (unsigned i = 0; i < 16; i++) {
            if (!(color_mask[s] & (1u << i)))
               continue;
            if (!(w.rt_written[rt] & (1u << i)))
               continue;
            const unsigned dx = (i & 1) + ((i & 4) >> 1);
            const unsigned dy = ((i & 2) >> 1) + ((i & 8) >> 2);
            uint8_t *dst = color[rt] +
                           (size_t)s * color_sample_stride[rt] +
                           (size_t)dy * stride[rt] +
                           (size_t)dx * blocksize;
            if (prog->fs_alpha_to_one) {
               uint32_t rgba[4];
               memcpy(rgba, w.rt_color[rt][i], sizeof rgba);
               const struct util_format_description *cd =
                  util_format_description(cfmt);
               /* The generic pack consumes a float source unless
                * the format is pure integer: normalized (and
                * float) alpha takes 1.0f's bits, a pure-integer
                * alpha takes 1. */
               const bool float_src = cd->nr_channels <= 3 ||
                  cd->channel[cd->swizzle[3]].type ==
                     UTIL_FORMAT_TYPE_FLOAT ||
                  cd->channel[cd->swizzle[3]].normalized;
               rgba[3] = float_src ? 0x3f800000u : 1u;
               lp_lgpu_pack_rgba(cfmt, dst, rgba);
            } else {
               lp_lgpu_pack_rgba(cfmt, dst, w.rt_color[rt][i]);
            }
         }
         }
      }
   }
}
