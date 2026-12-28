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
 * coverage count (or, for a non-multisample variant -- bresenham
 * / rectangular-smooth lines into a multisample framebuffer,
 * coverage 1 -- up to LP_MAX_SAMPLES, the commit replicating the
 * single mask to every plane as the native blend loop does), and
 * a depth/stencil surface the shim's ZS
 * machinery implements, with the native depth/stencil test run in
 * the native placement. Gates B-EPI + B-OCC added the output
 * epilogue (colormask / blend / logic-op / alpha-to-coverage,
 * executed as a destination read-modify-write in the commit) and
 * the occlusion visible counter. Still outside: the alpha test.
 * Multisample variants execute in the native
 * forms described at the mask code below. Translation success is
 * an additional gate at variant creation. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pipe/p_state.h"
#include "util/u_dual_blend.h"
#include "util/os_time.h"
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
 * shader addresses it by its GPU address. S5: the fractal FS
 * demotes thousands of SSA defs to stack slots, so its per-lane
 * frame is tens of KiB -- the S2-era 2 KiB per lane overflowed
 * the buffer and segfaulted the host. Provisioned from the
 * program's measured entry frame (deferred batch, 2026-12-27,
 * as VS/CS provision theirs): per-lane stride
 * max(256 KiB floor, align16(frame_size)), arena the shared
 * stage arena (retained at high-water, replaced arenas retired
 * never freed). The floor keeps ordinary programs' stack layout
 * bit-for-bit. Allocation failure refuses the launch to native
 * fallback instead of aborting. */
#define LP_LGPU_STACK_PER_LANE (256 * 1024)

static size_t
lp_lgpu_fs_stack_stride(const struct lp_lgpu_program *prog)
{
   return prog->frame_size > LP_LGPU_STACK_PER_LANE
             ? (size_t)((prog->frame_size + 15) & ~(size_t)15)
             : (size_t)LP_LGPU_STACK_PER_LANE;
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

/* The current variant key's blend state and occlusion flag
 * (gates B-EPI + B-OCC): the commit's output epilogue (per-output
 * blend state, the global logic-op and alpha-to-coverage state)
 * and the visible-counter enable. */
static _Thread_local struct pipe_blend_state lp_lgpu_fs_key_blend;
static _Thread_local bool lp_lgpu_fs_key_occlusion;
static _Thread_local bool lp_lgpu_fs_key_depth_clamp;
static _Thread_local bool lp_lgpu_fs_key_restrict_depth;
static _Thread_local unsigned lp_lgpu_fs_zs_mode;

static unsigned lp_lgpu_zs_mode_for(
   const struct lp_fragment_shader_variant_key *key,
   const struct lp_lgpu_program *prog);

/* Resolve a variant key's sample-position table exactly as
 * generate_fragment builds the JIT's sample_pos_array (see the
 * lp_lgpu_fs_sample_pos comment above).  Shared by prepare()
 * (the launch state) and the lp_state_fs.c install sites, which
 * publish the same table to the translator for load_sample_pos
 * (xlate-smalls) -- one resolution, so the sim's launch state
 * and the translated program cannot drift apart. */
void
lp_lgpu_fs_resolve_sample_pos(
   const struct lp_fragment_shader_variant_key *key,
   float pos[16][2])
{
   for (unsigned s = 0; s < LP_MAX_SAMPLES; s++) {
      pos[s][0] = 0.5f;
      pos[s][1] = 0.5f;
   }
   if (!key || !key->multisample)
      return;
   if (key->coverage_samples == 4 || key->coverage_samples == 8) {
      const unsigned n = key->coverage_samples;
      for (unsigned s = 0; s < n; s++) {
         if (key->sample_locations_enabled) {
            pos[s][0] = (key->sample_locations[s] & 0xF) * 0.0625f;
            pos[s][1] = (key->sample_locations[s] >> 4) * 0.0625f;
         } else if (n == 4) {
            pos[s][0] = lp_sample_pos_4x[s][0];
            pos[s][1] = lp_sample_pos_4x[s][1];
         } else {
            pos[s][0] = lp_sample_pos_8x[s][0];
            pos[s][1] = lp_sample_pos_8x[s][1];
         }
      }
   }
}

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
      lp_lgpu_fs_key_blend = key->blend;
      lp_lgpu_fs_key_occlusion = key->occlusion_count;
      lp_lgpu_fs_key_depth = key->depth;
      lp_lgpu_fs_key_stencil[0] = key->stencil[0];
      lp_lgpu_fs_key_stencil[1] = key->stencil[1];
      lp_lgpu_fs_key_zsbuf_format = key->zsbuf_format;
      lp_lgpu_fs_key_depth_clamp = key->depth_clamp;
      lp_lgpu_fs_key_restrict_depth = key->restrict_depth_values;
   } else {
      memset(&lp_lgpu_fs_key_blend, 0, sizeof lp_lgpu_fs_key_blend);
      lp_lgpu_fs_key_occlusion = false;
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
   lp_lgpu_fs_resolve_sample_pos(key, lp_lgpu_fs_sample_pos);
}


struct lp_lgpu_fs_csr {
   uint32_t pix_x[LP_LGPU_WARP_WIDTH];
   uint32_t pix_y[LP_LGPU_WARP_WIDTH];
   uint32_t helper[LP_LGPU_WARP_WIDTH];
   uint32_t sample_mask_in[LP_LGPU_WARP_WIDTH];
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
   case LGPU_CSR_SAMPLEMASKIN: *value = c->sample_mask_in[lane]; return true;
   case LGPU_CSR_CLOCK_LO:  *value = (uint32_t)os_time_get_nano(); return true;
   case LGPU_CSR_CLOCK_HI:  *value = os_time_get_nano() >> 32; return true;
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
 * stored inside instance nodes; the encoded BVH carries them in
 * the app-visible (GPU) address space, so this host-space walk
 * translates them in a private TLAS copy first). A candidate
 * (non-opaque / AABB) result is outside the pinned one-shot
 * subset and faults the warp. */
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
      if (!handle) {
         /* Null AS: native semantics are a miss (incomplete =
          * false, committed type none, t = tmax), not a fault.
          * The ray words are still in the group at B; write the
          * miss summary over them.  A nonzero handle that does
          * not resolve below remains a fault: publish refusal
          * should have caught it. */
         const uint32_t tmax_bits = w->x[l][B + 7];
         for (unsigned k = 0; k < 8; k++)
            w->x[l][B + k] = 0;
         w->x[l][B + 1] = tmax_bits;
         continue;
      }
      const uint8_t *as_host = lp_lgpu_host_ptr(w, handle, 1);
      if (!as_host)
         return false;
      /* The encoded BVH's instance nodes carry the BLAS address
       * in the app-visible (GPU) space, but this service walks
       * the TLAS in host space (space == NULL below).  When the
       * TLAS has instances, walk a private copy with each
       * instance reference resolved back to the host pointer it
       * names; the app-visible BVH is never written.  Header
       * field offsets and the 120-byte instance node are the
       * lvp_bvh format (lvp_acceleration_structure.h), the same
       * layout lp_lgpu_trav.c reads. */
      uint8_t *tlas_copy = NULL;
      {
         uint32_t compacted, inst_count, leaf_off;
         memcpy(&compacted, as_host + 24, 4);
         memcpy(&inst_count, as_host + 32, 4);
         memcpy(&leaf_off, as_host + 36, 4);
         if (inst_count > 0) {
            tlas_copy = malloc(compacted);
            if (!tlas_copy)
               return false;
            memcpy(tlas_copy, as_host, compacted);
            for (uint32_t i = 0; i < inst_count; i++) {
               uint8_t *node = tlas_copy + leaf_off + i * 120;
               uint64_t blas_gpu;
               memcpy(&blas_gpu, node, 8);
               const uint8_t *blas_host =
                  lp_lgpu_host_ptr(w, (uint32_t)blas_gpu, 1);
               if (!blas_host) {
                  free(tlas_copy);
                  return false;
               }
               uint64_t hv = (uint64_t)(uintptr_t)blas_host;
               memcpy(node, &hv, 8);
            }
            as_host = tlas_copy;
         }
      }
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
      free(tlas_copy);
      if (lp_lgpu_debug_enabled())
         fprintf(stderr, "lp_lgpu: trace handle=0x%08x rc=%d type=%u t=%g\n",
                 handle, rc, hit.hit_word, hit.t);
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
   /* R11G11B10_FLOAT: the non-PLAIN member of native's
    * format_expands_to_float_soa class.  Its blend-domain
    * conversions are transcribed in the pack substrate below
    * (lp_lgpu_float_to_smallfloat / lp_lgpu_smallfloat_to_float),
    * so the format is inside the envelope. */
   if (fmt == PIPE_FORMAT_R11G11B10_FLOAT)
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
/* (1u << 7) retired: key->blend.logicop_enable refused until gates
 * B-EPI executed the logic-op path in the commit's epilogue. */
/* (1u << 8) retired: key->blend.alpha_to_coverage refused until
 * gates B-EPI applied it (with the native dither) to the final
 * masks. */
/* (1u << 9) retired: key->blend.rt[0].blend_enable refused until
 * gates B-EPI executed blending in the commit's epilogue. */
/* (1u << 10) retired: a non-full key->blend.rt[0].colormask refused
 * until gates B-EPI applied the per-channel masks at the store. */
/* (1u << 11) retired: key->occlusion_count refused until gates
 * B-OCC mirrored the visible counter. */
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
    * bounds each output's stores by its own count).  A
    * non-multisample variant may carry cbuf counts above the
    * coverage count, up to LP_MAX_SAMPLES: bresenham /
    * rectangular-smooth line mode clears rasterizer multisample
    * into a multisample framebuffer (coverage 1, cbuf 4/8), and
    * the native blend loop replicates mask 0 to every plane
    * (mask_idx = multisample ? s : 0); the commit below mirrors
    * that index.  The ZS bound is unchanged -- an MS zsbuf under
    * coverage 1 still refuses (variant_zsbuf), since the ZS
    * planes iterate by coverage.  Occlusion and load_output need
    * no extra guard at cbuf > coverage: the visible counter
    * counts the single coverage mask once, as native counts
    * lp_build_mask_value(&mask) when !multisample, and the
    * fb-fetch sample is SAMPLEID, 0 in the single tier, reading
    * plane 0 exactly as native fs_fb_fetch applies no sample
    * offset when !multisample. */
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
           key->cbuf_nr_samples[rt] >
              (key->multisample ? key->coverage_samples
                                : LP_MAX_SAMPLES)))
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
   /* Gates B-EPI + B-OCC: the output epilogue (per-output blend
    * state, logic ops, colormasks, alpha-to-coverage) and the
    * occlusion counter are executed by the commit below, so none
    * of that state refuses any more. */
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
   /* lp_build_clamp_zero_one_nanzero: NaN lands on 0, not on 1
    * (the plain fminf/fmaxf pair maps NaN to 1.0). */
   x = isnan(x) ? 0.0f : fmaxf(0.0f, fminf(1.0f, x));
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

/* ------------------------------------------------------------------ */
/* Pack substrate (2026-12-18): the native store conversions whose    */
/* rules differ from the util pack. The native store converts the     */
/* shader output to the format's blend type with lp_build_conv        */
/* (lp_bld_conv.c) and then to the memory type with                   */
/* convert_from_blend_type (lp_state_fs.c); util_format_pack_rgba     */
/* applies the exact per-channel rule instead. A dense value census   */
/* over every cbuf format in the CTS population (record               */
/* docs/records/pack-substrate-2026-12-18.md in the lgpu repo)        */
/* shows the two disagree for exactly the classes transcribed here:   */
/*                                                                    */
/* - arithmetic UNORM formats (channel widths differ from the blend   */
/*   width, e.g. A2B10G10R10_UNORM_PACK32, R5G6B5_UNORM_PACK16):      */
/*   clamp to [0,1], lp_build_clamped_float_to_unsigned_norm at the   */
/*   blend width, then scale_bits down to each channel width.         */
/* - 8-bit SNORM formats: the lp_build_conv width-8 special case --   */
/*   min against +1 only (NaN propagates through it), scale by 127,   */
/*   iround, saturating pack -- so NaN and x < -1 land on -128,       */
/*   where the util pack clamps to -127.                              */
/*                                                                    */
/* - PIPE_FORMAT_R11G11B10_FLOAT (the non-PLAIN smallfloat class):  */
/*   gallivm converts with lp_build_float_to_smallfloat /           */
/*   lp_build_smallfloat_to_float (a truncating pack), where the    */
/*   util helpers round to nearest-even -- transcribed below.       */
/*                                                                    */
/* Formats outside these classes keep the util pack: their dense      */
/* sweeps are bit-identical on both arms.                             */
/* ------------------------------------------------------------------ */

static uint32_t lp_lgpu_scale_bits(unsigned src_bits, unsigned dst_bits,
                                   uint32_t src, bool src_sign);
static bool lp_lgpu_is_arithmetic_format(
   const struct util_format_description *desc);

/* The lp_build_max/min clamp to [0, 1] of lp_build_conv: the
 * ordered-compare select form, so a NaN input lands on 0. */
static float
lp_lgpu_pack_clamp01(float x)
{
   float v = x > 0.0f ? x : 0.0f;
   return v < 1.0f ? v : 1.0f;
}

/* lp_build_clamped_float_to_unsigned_norm (lp_bld_conv.c), the
 * dst_width <= mantissa branch; x is already clamped to [0, 1].
 * The multiply and the bias add are separate operations (the
 * native IR carries them uncontracted). */
static uint32_t
lp_lgpu_pack_bias_norm(float x, unsigned w)
{
   const float scale = (float)((double)((1ull << w) - 1) /
                               (double)(1ull << w));
   float y = x * scale;
   y += (float)(1u << (23 - w));
   uint32_t bits;
   memcpy(&bits, &y, sizeof bits);
   return bits & ((1u << w) - 1);
}

/* The float -> snorm8 step of the lp_build_conv width-8 special
 * case: lp_build_min against +1 (NaN propagates), scale by
 * lp_const_scale (127), lp_build_iround (cvtps2dq: round-to-
 * nearest-even, invalid -> INT32_MIN), then the saturating pack
 * to int8. */
static uint32_t
lp_lgpu_pack_snorm8(float x)
{
   const float y = isnan(x) ? x : fminf(x, 1.0f);
   const float p = y * 127.0f;
   int32_t v;
   if (isnan(p) || p >= 2147483648.0f || p < -2147483648.0f)
      v = INT32_MIN;
   else
      v = (int32_t)rintf(p);
   if (v > 127)
      v = 127;
   else if (v < -128)
      v = -128;
   return (uint32_t)v & 0xffu;
}


/* ------------------------------------------------------------------ */
/* Packed smallfloat (xlate B10G11R11, 2026-12-21): the conversions   */
/* gallivm builds for PIPE_FORMAT_R11G11B10_FLOAT, the                */
/* format_expands_to_float_soa member whose layout is not PLAIN.      */
/* Native converts the destination to the blend domain with           */
/* lp_build_r11g11b10_to_float and back with                          */
/* lp_build_float_to_r11g11b10 (lp_bld_format_float.c; called from    */
/* convert_to_blend_type / convert_from_blend_type in lp_state_fs.c)  */
/* -- NOT with the util_format helpers: lp_build_float_to_smallfloat  */
/* rounds towards zero (it masks the excess mantissa bits and never   */
/* adds a rounding bias), where util's f32_to_uf11 / f32_to_uf10      */
/* round to nearest-even via _mesa_lroundevenf.  The two disagree      */
/* wherever the dropped bits reach half an ulp, so -- as with the      */
/* other pack-substrate classes -- the native construction is         */
/* transcribed here.  The format has no alpha channel: the native     */
/* unpack sets the blend domain's alpha to one ("Just set alpha to    */
/* one", lp_bld_format_float.c).                                      */
/* ------------------------------------------------------------------ */

/* lp_build_float_to_smallfloat (lp_bld_format_float.c), the
 * has_sign == false instantiation gallivm builds for both field
 * widths of this format (exponent_bits == 5 throughout): the
 * component is returned already placed at mantissa_start. */
static uint32_t
lp_lgpu_float_to_smallfloat(float src, unsigned mantissa_bits,
                            unsigned mantissa_start)
{
   const unsigned exponent_bits = 5;
   const unsigned exponent_start = mantissa_start + mantissa_bits;
   uint32_t src_bits;
   memcpy(&src_bits, &src, sizeof src_bits);

   /* clamp to pos range (can still have sign bit if NaN or
    * negative zero); the NaN/Inf result is selected below, so the
    * clamped value only shapes the ordinary path. */
   const float clamped = src > 0.0f ? src : 0.0f;
   uint32_t rescale;
   memcpy(&rescale, &clamped, sizeof rescale);
   /* get rid of excess mantissa bits and the sign bit */
   rescale &= ~((1u << (23 - mantissa_bits)) - 1) & 0x7fffffffu;

   /* largest non-infinity number, as an int pattern */
   const uint32_t small_max =
      ((127u + ((1u << (exponent_bits - 1)) - 1)) << 23) |
      (((1u << mantissa_bits) - 1) << (23 - mantissa_bits));
   /* clamp to max value (the integer min of lp_build_min: both
    * patterns are non-negative, so signed and unsigned agree) */
   int32_t normal =
      (int32_t)(rescale < small_max ? rescale : small_max);
   /* bias the exponent (and denormalize if necessary) */
   normal -= (int32_t)((127u - ((1u << (exponent_bits - 1)) - 1))
                       << 23);
   if (normal <= (int32_t)0x007fffffu) {
      /* denorm (or zero): the magic add shifts the mantissa bits
       * to the right position; denorm_scale is the smallest normal
       * number of the rescaled frame. */
      const uint32_t denorm_scale_bits =
         (127u - ((1u << (exponent_bits - 1)) - 2)) << 23;
      float denorm_scale, rescale_f;
      memcpy(&denorm_scale, &denorm_scale_bits, sizeof denorm_scale);
      memcpy(&rescale_f, &rescale, sizeof rescale_f);
      const float sum = rescale_f + denorm_scale;
      uint32_t denorm;
      memcpy(&denorm, &sum, sizeof denorm);
      normal = (int32_t)(denorm & 0x007fffffu);
   }

   /* handle nan/inf cases: -Inf -> 0, +Inf -> +Inf, +-NaN -> +NaN
    * (is_inf compares the unclamped source bits, sign included, so
    * -Inf takes the ordinary path on the clamped zero). */
   const bool is_nan = (src_bits & 0x7fffffffu) > 0x7f800000u;
   const bool is_inf = src_bits == 0x7f800000u;
   uint32_t res;
   if (is_nan || is_inf)
      res = (((1u << exponent_bits) - 1) << 23) |
            (is_nan ? (1u << 22) : 0u);
   else
      res = (uint32_t)normal;

   /* mask off excess bits */
   res &= ((1u << (mantissa_bits + exponent_bits)) - 1)
          << (23 - mantissa_bits);
   /* shift to final position */
   if (exponent_start < 23)
      res >>= 23 - exponent_start;
   else
      res <<= exponent_start - 23;
   return res;
}

/* lp_build_smallfloat_to_float (lp_bld_format_float.c), the
 * has_sign == false instantiation: the component is extracted from
 * its place at mantissa_start in the packed word. */
static float
lp_lgpu_smallfloat_to_float(uint32_t src, unsigned mantissa_bits,
                            unsigned mantissa_start)
{
   const unsigned exponent_bits = 5;
   const unsigned exponent_start = mantissa_start + mantissa_bits;

   /* extract the component to "float position" (the arithmetic
    * shift gallivm builds can only smear ones above the field,
    * which the mask below removes, so the logical shift agrees) */
   if (exponent_start < 23)
      src <<= 23 - exponent_start;
   else
      src >>= exponent_start - 23;
   const uint32_t srcabs = src &
      (((1u << (mantissa_bits + exponent_bits)) - 1)
       << (23 - mantissa_bits));

   uint32_t res;
   if (srcabs < (1u << 23)) {
      /* denorm (or zero): or the magic exponent into the mantissa
       * (as int), then subtract it (as float) */
      const uint32_t magic =
         (127u - ((1u << (exponent_bits - 1)) - 2)) << 23;
      const uint32_t denorm_bits = srcabs | magic;
      float denorm, magic_f;
      memcpy(&denorm, &denorm_bits, sizeof denorm);
      memcpy(&magic_f, &magic, sizeof magic_f);
      denorm -= magic_f;
      memcpy(&res, &denorm, sizeof res);
   } else {
      /* normals, Infs, NaNs: fix up the exponent */
      uint32_t normal = srcabs +
         ((127u - ((1u << (exponent_bits - 1)) - 1)) << 23);
      if (srcabs >= (((1u << exponent_bits) - 1) << 23))
         normal |= 0x7f800000u;
      res = normal;
   }
   float f;
   memcpy(&f, &res, sizeof f);
   return f;
}

/* The R11G11B10_FLOAT pack: one 32-bit texel, three smallfloat
 * fields placed by the channel descriptions (mantissa width is
 * size - exponent width throughout this format). */
static void
lp_lgpu_pack_r11g11b10(const uint32_t *rgba, uint8_t *dst)
{
   const struct util_format_description *desc =
      util_format_description(PIPE_FORMAT_R11G11B10_FLOAT);
   uint32_t word = 0;
   for (unsigned c = 0; c < 4; c++) {
      if (desc->swizzle[c] > PIPE_SWIZZLE_W)
         continue;
      const struct util_format_channel_description *ch =
         &desc->channel[desc->swizzle[c]];
      float v;
      memcpy(&v, &rgba[c], sizeof v);
      word |= lp_lgpu_float_to_smallfloat(v, ch->size - 5, ch->shift);
   }
   memcpy(dst, &word, sizeof word);
}

static void
lp_lgpu_pack_rgba(enum pipe_format fmt, uint8_t *dst,
                  const void *rgba_words)
{
   const uint32_t *rgba = (const uint32_t *)rgba_words;
   const struct util_format_description *desc =
      util_format_description(fmt);
   if (fmt == PIPE_FORMAT_R11G11B10_FLOAT) {
      lp_lgpu_pack_r11g11b10(rgba, dst);
      return;
   }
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
            : (uint32_t)rintf((isnan(v) ? 0.0f
                                        : fmaxf(0.0f, fminf(1.0f, v)))
                              * 255.0f);
         word |= bits << ch->shift;
      }
      memcpy(dst, &word, sizeof word);
      return;
   }
   if (desc->block.bits <= 32 &&
       !util_format_is_pure_integer(fmt)) {
      const int chan = util_format_get_first_non_void_channel(fmt);
      const struct util_format_channel_description *fc =
         &desc->channel[chan];
      if (fc->type != UTIL_FORMAT_TYPE_FLOAT && fc->normalized) {
         unsigned bw = 0;
         for (unsigned i = 0; i < desc->nr_channels; i++)
            if (desc->channel[i].size > bw)
               bw = desc->channel[i].size;
         const unsigned blend_w = bw <= 8 ? 8 : (bw <= 16 ? 16 : 32);
         const bool arith = lp_lgpu_is_arithmetic_format(desc);
         const bool arith_unorm =
            arith && blend_w <= 16 &&
            fc->type == UTIL_FORMAT_TYPE_UNSIGNED;
         const bool snorm8 =
            !arith && blend_w == 8 &&
            fc->type == UTIL_FORMAT_TYPE_SIGNED;
         if (arith_unorm || snorm8) {
            uint32_t word = 0;
            for (unsigned c = 0; c < 4; c++) {
               if (desc->swizzle[c] > PIPE_SWIZZLE_W)
                  continue;
               const struct util_format_channel_description *ch =
                  &desc->channel[desc->swizzle[c]];
               float v;
               memcpy(&v, &rgba[c], sizeof v);
               const uint32_t bits = arith_unorm
                  ? lp_lgpu_scale_bits(
                       blend_w, ch->size,
                       lp_lgpu_pack_bias_norm(
                          lp_lgpu_pack_clamp01(v), blend_w),
                       false)
                  : lp_lgpu_pack_snorm8(v);
               word |= bits << ch->shift;
            }
            memcpy(dst, &word, desc->block.bits / 8);
            return;
         }
      }
   }
   util_format_pack_rgba(fmt, dst, rgba_words, 1);
}

/* lp_build_depth_clamp's steps, shared by the interpolated-z
 * path (lp_lgpu_zs_eval) and the shader-written depth the late
 * test consumes (xlate B-OUT): the [0,1] restriction when the key
 * restricts depth values, then the viewport clamp when the key
 * carries depth_clamp.  (The polygon offset belongs to the
 * interpolated path only; native never adds it to a
 * shader-written depth.) */
static float
lp_lgpu_zs_clamp(float z, const struct lp_lgpu_zs_env *zs,
                 const struct lp_jit_context *context, unsigned vp_index)
{
   if (zs->restrict_depth)
      z = fmaxf(0.0f, fminf(1.0f, z));
   if (lp_lgpu_fs_key_depth_clamp) {
      const struct lp_jit_viewport *vp = &context->viewports[vp_index];
      z = fmaxf(vp->min_depth, fminf(vp->max_depth, z));
   }
   return z;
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
   return lp_lgpu_zs_clamp(z, zs, context, vp_index);
}

/* ------------------------------------------------------------------ */
/* Gates B-EPI + B-OCC: the FS output epilogue -- blending, logic     */
/* ops and the per-channel colormask as a destination read-modify-    */
/* write inside the commit, alpha-to-coverage applied to the final   */
/* masks, and the occlusion visible counter. The code below is a      */
/* scalar transcription of the native epilogue: the type/swizzle      */
/* resolution and conversions of generate_unswizzled_blend            */
/* (lp_state_fs.c), lp_build_blend_aos with its factor and blend      */
/* kernels (lp_bld_blend_aos.c, lp_bld_blend.c, lp_bld_arit.c),       */
/* lp_build_logicop (lp_bld_blend_logicop.c) and the generic          */
/* lp_build_conv conversions (lp_bld_conv.c). The block model         */
/* assigns the epilogue to BE; on the CTS sim path there is no BE,    */
/* so the shim stands in for it, as it already stands in for the      */
/* depth/stencil test.                                                */
/* ------------------------------------------------------------------ */

struct lp_lgpu_bv_type {
   bool floating, sign, norm;
   unsigned width;    /* element width: 8, 16 or 32 */
};

/* One blend-domain element. Integer values are kept sign-extended
 * (signed types) or zero-extended (unsigned types) in i; float
 * values in f. */
struct lp_lgpu_bv {
   float f;
   int32_t i;
};

static uint32_t
lp_lgpu_bv_bits(const struct lp_lgpu_bv_type *t, struct lp_lgpu_bv v)
{
   if (t->width >= 32)
      return (uint32_t)v.i;
   return (uint32_t)v.i & ((1u << t->width) - 1);
}

static struct lp_lgpu_bv
lp_lgpu_bv_from_bits(const struct lp_lgpu_bv_type *t, uint32_t bits)
{
   struct lp_lgpu_bv v;
   v.f = 0.0f;
   if (t->width >= 32) {
      v.i = (int32_t)bits;
   } else {
      bits &= (1u << t->width) - 1;
      if (t->sign && (bits & (1u << (t->width - 1))))
         v.i = (int32_t)(bits | ~((1u << t->width) - 1));
      else
         v.i = (int32_t)bits;
   }
   return v;
}

static struct lp_lgpu_bv
lp_lgpu_bv_zero(const struct lp_lgpu_bv_type *t)
{
   struct lp_lgpu_bv v = { 0.0f, 0 };
   (void)t;
   return v;
}

static struct lp_lgpu_bv
lp_lgpu_bv_one(const struct lp_lgpu_bv_type *t)
{
   struct lp_lgpu_bv v = { 0.0f, 0 };
   if (t->floating) {
      v.f = 1.0f;
   } else if (t->norm) {
      v.i = t->sign ? (int32_t)((1u << (t->width - 1)) - 1)
                    : (int32_t)((1ull << t->width) - 1);
   } else {
      v.i = 1;
   }
   return v;
}

static int64_t
lp_lgpu_sext64(uint64_t v, unsigned w)
{
   if (w >= 64)
      return (int64_t)v;
   return (int64_t)(v << (64 - w)) >> (64 - w);
}

/* lp_build_comp (lp_bld_arit.c). */
static struct lp_lgpu_bv
lp_lgpu_bv_comp(const struct lp_lgpu_bv_type *t, struct lp_lgpu_bv a)
{
   if (t->floating) {
      a.f = 1.0f - a.f;
      return a;
   }
   if (t->norm && !t->sign)
      return lp_lgpu_bv_from_bits(t, ~lp_lgpu_bv_bits(t, a));
   struct lp_lgpu_bv one = lp_lgpu_bv_one(t);
   return lp_lgpu_bv_from_bits(t, lp_lgpu_bv_bits(t, one) -
                                  lp_lgpu_bv_bits(t, a));
}

/* lp_build_add / lp_build_sub: saturating for normalized integer
 * types, wrapping otherwise, plain for floats. */
static struct lp_lgpu_bv
lp_lgpu_bv_add(const struct lp_lgpu_bv_type *t, struct lp_lgpu_bv a,
               struct lp_lgpu_bv b)
{
   if (t->floating) {
      a.f += b.f;
      return a;
   }
   if (t->norm) {
      int64_t r = (int64_t)a.i + b.i;
      if (t->sign) {
         const int64_t lo = -(1ll << (t->width - 1));
         const int64_t hi = (1ll << (t->width - 1)) - 1;
         r = r < lo ? lo : (r > hi ? hi : r);
      } else {
         const int64_t hi = (1ll << t->width) - 1;
         r = r < 0 ? 0 : (r > hi ? hi : r);
      }
      a.i = (int32_t)r;
      return a;
   }
   return lp_lgpu_bv_from_bits(t, lp_lgpu_bv_bits(t, a) +
                                  lp_lgpu_bv_bits(t, b));
}

static struct lp_lgpu_bv
lp_lgpu_bv_sub(const struct lp_lgpu_bv_type *t, struct lp_lgpu_bv a,
               struct lp_lgpu_bv b)
{
   if (t->floating) {
      a.f -= b.f;
      return a;
   }
   if (t->norm) {
      int64_t r = (int64_t)a.i - b.i;
      if (t->sign) {
         const int64_t lo = -(1ll << (t->width - 1));
         const int64_t hi = (1ll << (t->width - 1)) - 1;
         r = r < lo ? lo : (r > hi ? hi : r);
      } else {
         const int64_t hi = (1ll << t->width) - 1;
         r = r < 0 ? 0 : (r > hi ? hi : r);
      }
      a.i = (int32_t)r;
      return a;
   }
   return lp_lgpu_bv_from_bits(t, lp_lgpu_bv_bits(t, a) -
                                  lp_lgpu_bv_bits(t, b));
}

static struct lp_lgpu_bv
lp_lgpu_bv_min(const struct lp_lgpu_bv_type *t, struct lp_lgpu_bv a,
               struct lp_lgpu_bv b)
{
   if (t->floating) {
      a.f = fminf(a.f, b.f);
      return a;
   }
   a.i = t->sign ? (a.i < b.i ? a.i : b.i)
                 : ((uint32_t)a.i < (uint32_t)b.i ? a.i : b.i);
   return a;
}

static struct lp_lgpu_bv
lp_lgpu_bv_max(const struct lp_lgpu_bv_type *t, struct lp_lgpu_bv a,
               struct lp_lgpu_bv b)
{
   if (t->floating) {
      a.f = fmaxf(a.f, b.f);
      return a;
   }
   a.i = t->sign ? (a.i > b.i ? a.i : b.i)
                 : ((uint32_t)a.i > (uint32_t)b.i ? a.i : b.i);
   return a;
}

/* lp_build_mul_norm (lp_bld_arit.c) at the wide type W = 2 * narrow
 * width, on raw wide patterns; returns the wide value (sign-extended
 * when sign). Transcribed literally, including the second adjustment
 * comparing the already-updated a. */
static int64_t
lp_lgpu_mul_norm_wide(uint64_t a, uint64_t b, unsigned W, bool sign)
{
   const uint64_t maskW = W >= 64 ? ~0ull : ((1ull << W) - 1);
   unsigned n = W / 2;
   if (sign)
      n -= 1;
   a &= maskW;
   b &= maskW;
   if (sign) {
      const int64_t min_value = (int64_t)(1ull << n);
      int64_t as = lp_lgpu_sext64(a, W);
      int64_t bs = lp_lgpu_sext64(b, W);
      as += (as == min_value);
      bs += (lp_lgpu_sext64((uint64_t)as & maskW, W) == min_value);
      a = (uint64_t)as & maskW;
      b = (uint64_t)bs & maskW;
   }
   uint64_t ab = (a * b) & maskW;
   uint64_t rounding = 1ull << (n - 1);
   if (sign && lp_lgpu_sext64(ab, W) < 0)
      rounding -= 1;
   ab = (ab + rounding) & maskW;
   const uint64_t sh = sign ? (uint64_t)(lp_lgpu_sext64(ab, W) >> n) & maskW
                            : ab >> n;
   ab = (ab + sh) & maskW;
   ab = sign ? (uint64_t)(lp_lgpu_sext64(ab, W) >> n) & maskW : ab >> n;
   return sign ? lp_lgpu_sext64(ab, W) : (int64_t)ab;
}

/* Saturating pack from a wide value to the narrow type
 * (lp_build_pack2_native's clamping packs). */
static struct lp_lgpu_bv
lp_lgpu_bv_pack2_sat(const struct lp_lgpu_bv_type *t, int64_t v)
{
   struct lp_lgpu_bv r = { 0.0f, 0 };
   if (t->sign) {
      const int64_t lo = -(1ll << (t->width - 1));
      const int64_t hi = (1ll << (t->width - 1)) - 1;
      v = v < lo ? lo : (v > hi ? hi : v);
   } else {
      const int64_t hi = (1ll << t->width) - 1;
      v = v < 0 ? 0 : (v > hi ? hi : v);
   }
   r.i = (int32_t)v;
   return r;
}

/* lp_build_mul (lp_bld_arit.c). */
static struct lp_lgpu_bv
lp_lgpu_bv_mul(const struct lp_lgpu_bv_type *t, struct lp_lgpu_bv a,
               struct lp_lgpu_bv b)
{
   if (t->floating) {
      a.f *= b.f;
      return a;
   }
   if (t->norm) {
      const int64_t r = lp_lgpu_mul_norm_wide((uint64_t)(int64_t)a.i,
                                              (uint64_t)(int64_t)b.i,
                                              t->width * 2, t->sign);
      return lp_lgpu_bv_pack2_sat(t, r);
   }
   return lp_lgpu_bv_from_bits(t, lp_lgpu_bv_bits(t, a) *
                                  lp_lgpu_bv_bits(t, b));
}

/* lp_build_lerp (lp_bld_arit.c): float via FMA (lp_build_mad on this
 * target), plain integers via lerp_simple, normalized integers via
 * the widened forms. */
static struct lp_lgpu_bv
lp_lgpu_bv_lerp(const struct lp_lgpu_bv_type *t, struct lp_lgpu_bv x,
                struct lp_lgpu_bv v0, struct lp_lgpu_bv v1)
{
   if (t->floating) {
      struct lp_lgpu_bv r = { 0.0f, 0 };
      r.f = fmaf(x.f, v1.f - v0.f, v0.f);
      return r;
   }
   if (!t->norm) {
      const uint32_t delta = lp_lgpu_bv_bits(t, v1) - lp_lgpu_bv_bits(t, v0);
      const uint32_t res = lp_lgpu_bv_bits(t, x) * delta;
      return lp_lgpu_bv_from_bits(t, lp_lgpu_bv_bits(t, v0) + res);
   }
   const unsigned w = t->width, W = 2 * w;
   const uint64_t maskW = (1ull << W) - 1;
   if (!t->sign) {
      uint64_t xw = lp_lgpu_bv_bits(t, x);
      const uint64_t delta =
         (lp_lgpu_bv_bits(t, v1) - lp_lgpu_bv_bits(t, v0)) & maskW;
      xw += xw >> (w - 1);
      uint64_t res = (xw * delta) & maskW;
      const uint64_t is_odd = (res & (1ull << w)) >> w;
      res = (res + ((1ull << (w - 1)) - 1) + is_odd) & maskW;
      res >>= w;
      return lp_lgpu_bv_from_bits(t, lp_lgpu_bv_bits(t, v0) + (uint32_t)res);
   }
   const int64_t delta = lp_lgpu_sext64(
      (uint64_t)(int64_t)(v1.i - v0.i) & maskW, W);
   const int64_t res = lp_lgpu_mul_norm_wide((uint64_t)(int64_t)x.i,
                                             (uint64_t)delta, W, true);
   const int64_t tot = lp_lgpu_sext64(
      (uint64_t)(int64_t)(v0.i + (int32_t)res) & maskW, W);
   return lp_lgpu_bv_pack2_sat(t, tot);
}

static struct lp_lgpu_bv
lp_lgpu_bv_blend_func(const struct lp_lgpu_bv_type *t, unsigned func,
                      struct lp_lgpu_bv t1, struct lp_lgpu_bv t2)
{
   switch (func) {
   case PIPE_BLEND_ADD:
      return lp_lgpu_bv_add(t, t1, t2);
   case PIPE_BLEND_SUBTRACT:
      return lp_lgpu_bv_sub(t, t1, t2);
   case PIPE_BLEND_REVERSE_SUBTRACT:
      return lp_lgpu_bv_sub(t, t2, t1);
   case PIPE_BLEND_MIN:
      return lp_lgpu_bv_min(t, t1, t2);
   case PIPE_BLEND_MAX:
      return lp_lgpu_bv_max(t, t1, t2);
   default:
      return t1;
   }
}

static bool
lp_lgpu_factor_is_inverse(unsigned factor)
{
   /* is_inverse_factor (lp_bld_blend.c): PIPE_BLENDFACTOR_ZERO is
    * 0x11 and every inverse factor sorts above it. */
   return factor > PIPE_BLENDFACTOR_ZERO;
}

/* lp_build_mul_norm_expand's product for one element: the value
 * widened with the type's signedness, the factor widened with the
 * flipped signedness when its factor is inverse. */
static int64_t
lp_lgpu_mul_norm_expand(const struct lp_lgpu_bv_type *t,
                        struct lp_lgpu_bv value, struct lp_lgpu_bv factor,
                        bool signedness_differs)
{
   const uint64_t fw = signedness_differs
      ? lp_lgpu_bv_bits(t, factor)
      : (uint64_t)(int64_t)factor.i;
   return lp_lgpu_mul_norm_wide((uint64_t)(int64_t)value.i, fw,
                                t->width * 2, true);
}

/* lp_build_blend (lp_bld_blend.c), per element over n elements. */
static void
lp_lgpu_bv_blend(const struct lp_lgpu_bv_type *t, unsigned func,
                 unsigned factor_src, unsigned factor_dst,
                 const struct lp_lgpu_bv *src, const struct lp_lgpu_bv *dst,
                 const struct lp_lgpu_bv *src_factor,
                 const struct lp_lgpu_bv *dst_factor,
                 bool not_alpha_dependent, unsigned n,
                 struct lp_lgpu_bv *result)
{
   if (not_alpha_dependent) {
      if (factor_dst == (factor_src ^ 0x10)) {
         /* lp_build_blend_factor_complementary */
         if (func == PIPE_BLEND_ADD) {
            const bool fs_lt = factor_src < factor_dst;
            for (unsigned j = 0; j < n; j++)
               result[j] = lp_lgpu_bv_lerp(t,
                  fs_lt ? src_factor[j] : dst_factor[j],
                  fs_lt ? dst[j] : src[j],
                  fs_lt ? src[j] : dst[j]);
            return;
         }
         if (t->floating && func == PIPE_BLEND_SUBTRACT) {
            const bool fs_lt = factor_src < factor_dst;
            for (unsigned j = 0; j < n; j++) {
               struct lp_lgpu_bv r = lp_lgpu_bv_add(t, src[j], dst[j]);
               result[j] = fs_lt
                  ? lp_lgpu_bv_sub(t, lp_lgpu_bv_mul(t, r, src_factor[j]), dst[j])
                  : lp_lgpu_bv_sub(t, src[j], lp_lgpu_bv_mul(t, r, dst_factor[j]));
            }
            return;
         }
         if (t->floating && func == PIPE_BLEND_REVERSE_SUBTRACT) {
            const bool fs_lt = factor_src < factor_dst;
            for (unsigned j = 0; j < n; j++) {
               struct lp_lgpu_bv r = lp_lgpu_bv_add(t, src[j], dst[j]);
               result[j] = fs_lt
                  ? lp_lgpu_bv_sub(t, dst[j], lp_lgpu_bv_mul(t, r, src_factor[j]))
                  : lp_lgpu_bv_sub(t, lp_lgpu_bv_mul(t, r, dst_factor[j]), src[j]);
            }
            return;
         }
      }
      if (t->floating && factor_src == factor_dst &&
          (func == PIPE_BLEND_ADD || func == PIPE_BLEND_SUBTRACT ||
           func == PIPE_BLEND_REVERSE_SUBTRACT)) {
         for (unsigned j = 0; j < n; j++)
            result[j] = lp_lgpu_bv_mul(t,
               lp_lgpu_bv_blend_func(t, func, src[j], dst[j]), src_factor[j]);
         return;
      }
   }
   if (t->norm && t->sign &&
       (lp_lgpu_factor_is_inverse(factor_src) ||
        lp_lgpu_factor_is_inverse(factor_dst))) {
      /* The snorm wide path: clamp the value whose factor is inverse
       * to >= -1.0 (in domain units), multiply in the wide type via
       * mul_norm with flipped factor signedness, apply the func in
       * the wide type (norm = 0: plain ops), pack saturating. */
      const bool inv_s = lp_lgpu_factor_is_inverse(factor_src);
      const bool inv_d = lp_lgpu_factor_is_inverse(factor_dst);
      const unsigned W = t->width * 2;
      const uint64_t maskW = (1ull << W) - 1;
      struct lp_lgpu_bv floor_v = { 0.0f, 0 };
      floor_v.i = -(int32_t)((1u << (t->width - 1)) - 1);
      for (unsigned j = 0; j < n; j++) {
         struct lp_lgpu_bv sv = src[j], dv = dst[j];
         if (inv_s)
            sv = lp_lgpu_bv_max(t, sv, floor_v);
         if (inv_d)
            dv = lp_lgpu_bv_max(t, dv, floor_v);
         const int64_t st = lp_lgpu_mul_norm_expand(t, sv, src_factor[j], inv_s);
         const int64_t dt = lp_lgpu_mul_norm_expand(t, dv, dst_factor[j], inv_d);
         int64_t r;
         switch (func) {
         case PIPE_BLEND_ADD:
            r = lp_lgpu_sext64((uint64_t)(st + dt) & maskW, W);
            break;
         case PIPE_BLEND_SUBTRACT:
            r = lp_lgpu_sext64((uint64_t)(st - dt) & maskW, W);
            break;
         case PIPE_BLEND_REVERSE_SUBTRACT:
            r = lp_lgpu_sext64((uint64_t)(dt - st) & maskW, W);
            break;
         case PIPE_BLEND_MIN:
            r = st < dt ? st : dt;
            break;
         case PIPE_BLEND_MAX:
            r = st > dt ? st : dt;
            break;
         default:
            r = st;
            break;
         }
         result[j] = lp_lgpu_bv_pack2_sat(t, r);
      }
      return;
   }
   for (unsigned j = 0; j < n; j++)
      result[j] = lp_lgpu_bv_blend_func(t, func,
         lp_lgpu_bv_mul(t, src[j], src_factor[j]),
         lp_lgpu_bv_mul(t, dst[j], dst_factor[j]));
}
/* lp_build_logicop (lp_bld_blend_logicop.c), at the element width. */
static struct lp_lgpu_bv
lp_lgpu_bv_logicop(const struct lp_lgpu_bv_type *t, unsigned func,
                   struct lp_lgpu_bv s, struct lp_lgpu_bv d)
{
   const uint32_t sv = lp_lgpu_bv_bits(t, s);
   const uint32_t dv = lp_lgpu_bv_bits(t, d);
   uint32_t r;
   switch (func) {
   case PIPE_LOGICOP_CLEAR:         r = 0; break;
   case PIPE_LOGICOP_NOR:           r = ~(sv | dv); break;
   case PIPE_LOGICOP_AND_INVERTED:  r = ~sv & dv; break;
   case PIPE_LOGICOP_COPY_INVERTED: r = ~sv; break;
   case PIPE_LOGICOP_AND_REVERSE:   r = sv & ~dv; break;
   case PIPE_LOGICOP_INVERT:         r = ~dv; break;
   case PIPE_LOGICOP_XOR:           r = sv ^ dv; break;
   case PIPE_LOGICOP_NAND:          r = ~(sv & dv); break;
   case PIPE_LOGICOP_AND:           r = sv & dv; break;
   case PIPE_LOGICOP_EQUIV:         r = ~(sv ^ dv); break;
   case PIPE_LOGICOP_NOOP:          r = dv; break;
   case PIPE_LOGICOP_OR_INVERTED:   r = ~sv | dv; break;
   case PIPE_LOGICOP_COPY:          r = sv; break;
   case PIPE_LOGICOP_OR_REVERSE:    r = sv | ~dv; break;
   case PIPE_LOGICOP_OR:            r = sv | dv; break;
   case PIPE_LOGICOP_SET:           r = ~0u; break;
   default:                         r = sv; break;
   }
   return lp_lgpu_bv_from_bits(t, r);
}

/* The blend_aos build context (lp_bld_blend_aos.c): the domain
 * vectors plus the lazily computed complement/saturate vectors. */
struct lp_lgpu_factor_ctx {
   const struct lp_lgpu_bv_type *t;
   struct lp_lgpu_bv src[4];
   struct lp_lgpu_bv dst[4];
   struct lp_lgpu_bv cst[4];
   struct lp_lgpu_bv src_alpha_v[4]; /* separate alpha broadcast, or src */
   struct lp_lgpu_bv src1[4];        /* dual-source second output */
   struct lp_lgpu_bv src1_alpha_v[4]; /* its alpha broadcast, or src1 */
   struct lp_lgpu_bv cst_alpha_v[4]; /* separate alpha broadcast, or cst */
   bool has_dst_alpha;
   unsigned alpha_swizzle;           /* PIPE_SWIZZLE_NONE when in-vector */
   struct lp_lgpu_bv inv_src[4], inv_dst[4], inv_cst[4], inv_cst_alpha[4];
   struct lp_lgpu_bv inv_src1[4];
   struct lp_lgpu_bv saturate[4];
   bool inv_src_ok, inv_dst_ok, inv_cst_ok, inv_cst_alpha_ok, saturate_ok;
   bool inv_src1_ok;
};

static void
lp_lgpu_bv_copy4(struct lp_lgpu_bv *dst, const struct lp_lgpu_bv *src)
{
   for (unsigned j = 0; j < 4; j++)
      dst[j] = src[j];
}

static void
lp_lgpu_bv_broadcast4(struct lp_lgpu_bv *dst, struct lp_lgpu_bv v)
{
   for (unsigned j = 0; j < 4; j++)
      dst[j] = v;
}

/* lp_build_blend_factor_unswizzled (lp_bld_blend_aos.c). */
static void
lp_lgpu_factor_unswizzled(struct lp_lgpu_factor_ctx *c, unsigned factor,
                          bool alpha, struct lp_lgpu_bv *out)
{
   const struct lp_lgpu_bv_type *t = c->t;
   switch (factor) {
   case PIPE_BLENDFACTOR_ZERO:
      lp_lgpu_bv_broadcast4(out, lp_lgpu_bv_zero(t));
      return;
   case PIPE_BLENDFACTOR_ONE:
      lp_lgpu_bv_broadcast4(out, lp_lgpu_bv_one(t));
      return;
   case PIPE_BLENDFACTOR_SRC_COLOR:
      lp_lgpu_bv_copy4(out, c->src);
      return;
   case PIPE_BLENDFACTOR_SRC_ALPHA:
      lp_lgpu_bv_copy4(out, c->src_alpha_v);
      return;
   case PIPE_BLENDFACTOR_DST_COLOR:
   case PIPE_BLENDFACTOR_DST_ALPHA:
      lp_lgpu_bv_copy4(out, c->dst);
      return;
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE:
      if (alpha) {
         lp_lgpu_bv_broadcast4(out, lp_lgpu_bv_one(t));
         return;
      }
      if (!c->saturate_ok) {
         c->saturate_ok = true;
         for (unsigned j = 0; j < 4; j++) {
            if (!c->has_dst_alpha) {
               c->saturate[j] = lp_lgpu_bv_min(t, c->src_alpha_v[j],
                                               lp_lgpu_bv_zero(t));
            } else if (t->norm && t->sign) {
               struct lp_lgpu_bv m = lp_lgpu_bv_max(t, lp_lgpu_bv_zero(t),
                                                    c->dst[j]);
               m = lp_lgpu_bv_comp(t, m);
               c->saturate[j] = lp_lgpu_bv_min(t, c->src_alpha_v[j], m);
            } else {
               if (!c->inv_dst_ok) {
                  c->inv_dst_ok = true;
                  for (unsigned k = 0; k < 4; k++)
                     c->inv_dst[k] = lp_lgpu_bv_comp(t, c->dst[k]);
               }
               c->saturate[j] = lp_lgpu_bv_min(t, c->src_alpha_v[j],
                                               c->inv_dst[j]);
            }
         }
      }
      lp_lgpu_bv_copy4(out, c->saturate);
      return;
   case PIPE_BLENDFACTOR_CONST_COLOR:
      lp_lgpu_bv_copy4(out, c->cst);
      return;
   case PIPE_BLENDFACTOR_CONST_ALPHA:
      lp_lgpu_bv_copy4(out, c->cst_alpha_v);
      return;
   case PIPE_BLENDFACTOR_SRC1_COLOR:
      /* Dual-source: the shader's second output, built by the
       * caller alongside src (and aliased to it when the shader
       * wrote no second output). */
      lp_lgpu_bv_copy4(out, c->src1);
      return;
   case PIPE_BLENDFACTOR_SRC1_ALPHA:
      lp_lgpu_bv_copy4(out, c->src1_alpha_v);
      return;
   case PIPE_BLENDFACTOR_INV_SRC_COLOR:
      if (!c->inv_src_ok) {
         c->inv_src_ok = true;
         for (unsigned j = 0; j < 4; j++)
            c->inv_src[j] = lp_lgpu_bv_comp(t, c->src[j]);
      }
      lp_lgpu_bv_copy4(out, c->inv_src);
      return;
   case PIPE_BLENDFACTOR_INV_SRC_ALPHA:
      if (!c->inv_src_ok) {
         c->inv_src_ok = true;
         for (unsigned j = 0; j < 4; j++)
            c->inv_src[j] = lp_lgpu_bv_comp(t, c->src[j]);
      }
      /* inv_src_alpha is comp(src_alpha), cached in the same field
       * family in the native code (bld->inv_src_alpha is separate
       * there; the value is comp of the src_alpha vector). */
      for (unsigned j = 0; j < 4; j++)
         out[j] = lp_lgpu_bv_comp(t, c->src_alpha_v[j]);
      return;
   case PIPE_BLENDFACTOR_INV_DST_COLOR:
   case PIPE_BLENDFACTOR_INV_DST_ALPHA:
      if (!c->inv_dst_ok) {
         c->inv_dst_ok = true;
         for (unsigned j = 0; j < 4; j++)
            c->inv_dst[j] = lp_lgpu_bv_comp(t, c->dst[j]);
      }
      lp_lgpu_bv_copy4(out, c->inv_dst);
      return;
   case PIPE_BLENDFACTOR_INV_CONST_COLOR:
      if (!c->inv_cst_ok) {
         c->inv_cst_ok = true;
         for (unsigned j = 0; j < 4; j++)
            c->inv_cst[j] = lp_lgpu_bv_comp(t, c->cst[j]);
      }
      lp_lgpu_bv_copy4(out, c->inv_cst);
      return;
   case PIPE_BLENDFACTOR_INV_CONST_ALPHA:
      if (!c->inv_cst_alpha_ok) {
         c->inv_cst_alpha_ok = true;
         for (unsigned j = 0; j < 4; j++)
            c->inv_cst_alpha[j] = lp_lgpu_bv_comp(t, c->cst_alpha_v[j]);
      }
      lp_lgpu_bv_copy4(out, c->inv_cst_alpha);
      return;
   case PIPE_BLENDFACTOR_INV_SRC1_COLOR:
      if (!c->inv_src1_ok) {
         c->inv_src1_ok = true;
         for (unsigned j = 0; j < 4; j++)
            c->inv_src1[j] = lp_lgpu_bv_comp(t, c->src1[j]);
      }
      lp_lgpu_bv_copy4(out, c->inv_src1);
      return;
   case PIPE_BLENDFACTOR_INV_SRC1_ALPHA:
      for (unsigned j = 0; j < 4; j++)
         out[j] = lp_lgpu_bv_comp(t, c->src1_alpha_v[j]);
      return;
   default:
      lp_lgpu_bv_broadcast4(out, lp_lgpu_bv_zero(t));
      return;
   }
}

/* lp_build_blend_factor_swizzle's class: RGBA keeps the vector,
 * AAAA broadcasts the alpha element. */
static bool
lp_lgpu_factor_is_aaaa(unsigned factor)
{
   switch (factor) {
   case PIPE_BLENDFACTOR_SRC_ALPHA:
   case PIPE_BLENDFACTOR_DST_ALPHA:
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE:
   case PIPE_BLENDFACTOR_SRC1_ALPHA:
   case PIPE_BLENDFACTOR_CONST_ALPHA:
   case PIPE_BLENDFACTOR_INV_SRC_ALPHA:
   case PIPE_BLENDFACTOR_INV_DST_ALPHA:
   case PIPE_BLENDFACTOR_INV_CONST_ALPHA:
   case PIPE_BLENDFACTOR_INV_SRC1_ALPHA:
      return true;
   default:
      return false;
   }
}

/* lp_build_blend_factor (lp_bld_blend_aos.c). */
static void
lp_lgpu_factor_full(struct lp_lgpu_factor_ctx *c, unsigned rgb_factor,
                    unsigned alpha_factor, unsigned alpha_swizzle,
                    unsigned num_channels, struct lp_lgpu_bv *out)
{
   if (alpha_swizzle == PIPE_SWIZZLE_X && num_channels == 1) {
      lp_lgpu_factor_unswizzled(c, alpha_factor, true, out);
      return;
   }
   struct lp_lgpu_bv rgb_[4];
   lp_lgpu_factor_unswizzled(c, rgb_factor, false, rgb_);
   if (alpha_swizzle == PIPE_SWIZZLE_NONE) {
      lp_lgpu_bv_copy4(out, rgb_);
      return;
   }
   struct lp_lgpu_bv alpha_[4];
   lp_lgpu_factor_unswizzled(c, alpha_factor, true, alpha_);
   if (lp_lgpu_factor_is_aaaa(rgb_factor))
      lp_lgpu_bv_broadcast4(rgb_, rgb_[alpha_swizzle]);
   rgb_[alpha_swizzle] = alpha_[alpha_swizzle];
   lp_lgpu_bv_copy4(out, rgb_);
}

/* lp_build_blend_aos (lp_bld_blend_aos.c), for one texel. The
 * context's alpha_swizzle / has_dst_alpha were resolved by the
 * caller exactly as the native function resolves them. */
static void
lp_lgpu_blend_aos(struct lp_lgpu_factor_ctx *c,
                  const struct pipe_blend_state *blend,
                  const struct pipe_rt_blend_state *st,
                  const unsigned char *bswizzle, unsigned nr_channels,
                  const struct util_format_description *desc,
                  struct lp_lgpu_bv *result)
{
   const struct lp_lgpu_bv_type *t = c->t;
   const unsigned alpha_swizzle = c->alpha_swizzle;
   if (blend->logicop_enable) {
      if (!t->floating) {
         for (unsigned j = 0; j < nr_channels; j++)
            result[j] = lp_lgpu_bv_logicop(t, blend->logicop_func,
                                           c->src[j], c->dst[j]);
      } else {
         lp_lgpu_bv_copy4(result, c->src);
      }
   } else if (!st->blend_enable) {
      lp_lgpu_bv_copy4(result, c->src);
   } else {
      const bool rgb_alpha_same =
         (st->rgb_src_factor == st->rgb_dst_factor &&
          st->alpha_src_factor == st->alpha_dst_factor) ||
         nr_channels == 1;
      const bool alpha_only =
         nr_channels == 1 && alpha_swizzle == PIPE_SWIZZLE_X;
      struct lp_lgpu_bv src_factor[4], dst_factor[4];
      lp_lgpu_factor_full(c, st->rgb_src_factor, st->alpha_src_factor,
                          alpha_swizzle, nr_channels, src_factor);
      lp_lgpu_factor_full(c, st->rgb_dst_factor, st->alpha_dst_factor,
                          alpha_swizzle, nr_channels, dst_factor);
      lp_lgpu_bv_blend(t, st->rgb_func,
                       alpha_only ? st->alpha_src_factor : st->rgb_src_factor,
                       alpha_only ? st->alpha_dst_factor : st->rgb_dst_factor,
                       c->src, c->dst, src_factor, dst_factor,
                       rgb_alpha_same, nr_channels, result);
      const bool snorm_split = t->norm && t->sign &&
         (lp_lgpu_factor_is_inverse(st->rgb_src_factor) !=
          lp_lgpu_factor_is_inverse(st->alpha_src_factor) ||
          lp_lgpu_factor_is_inverse(st->rgb_dst_factor) !=
          lp_lgpu_factor_is_inverse(st->alpha_dst_factor));
      if ((st->rgb_func != st->alpha_func || snorm_split) &&
          nr_channels > 1 && alpha_swizzle != PIPE_SWIZZLE_NONE) {
         struct lp_lgpu_bv ares[4];
         lp_lgpu_bv_blend(t, st->alpha_func, st->alpha_src_factor,
                          st->alpha_dst_factor, c->src, c->dst,
                          src_factor, dst_factor, rgb_alpha_same,
                          nr_channels, ares);
         result[alpha_swizzle] = ares[alpha_swizzle];
      }
   }
   if (!util_format_colormask_full(desc, st->colormask)) {
      for (unsigned j = 0; j < nr_channels; j++)
         if (!(bswizzle[j] < 4 && (st->colormask & (1u << bswizzle[j]))))
            result[j] = c->dst[j];
   }
}
/* ------------------------------------------------------------------ */
/* Conversions between shader/JIT values and the blend domain: the    */
/* generic lp_build_conv path (lp_bld_conv.c), scale_bits             */
/* (lp_state_fs.c) and the sRGB decode (lp_bld_format_srgb.c).        */
/* ------------------------------------------------------------------ */

/* lp_build_clamp via lp_build_max/min: NaN passes through (the
 * float->snorm evidence: a NaN reaches iround and becomes the
 * saturating pack's -2^(w-1)). */
static float
lp_lgpu_clampf(float x, float lo, float hi)
{
   if (!isnan(x)) {
      x = fmaxf(x, lo);
      x = fminf(x, hi);
   }
   return x;
}

/* lp_const_min / lp_const_max for an integer blend type, in the
 * float units the conversion thresholds are built in. */
static float
lp_lgpu_bv_dst_min_f(const struct lp_lgpu_bv_type *t)
{
   if (t->norm)
      return t->sign ? -1.0f : 0.0f;
   if (t->sign)
      return (float)(-(double)(1ull << (t->width - 1)));
   return 0.0f;
}

static float
lp_lgpu_bv_dst_max_f(const struct lp_lgpu_bv_type *t)
{
   if (t->norm)
      return 1.0f;
   if (t->sign)
      return (float)((double)((1ull << (t->width - 1)) - 1));
   return (float)((double)((1ull << t->width) - 1));
}

/* Float -> blend domain (lp_build_conv, generic path). */
static struct lp_lgpu_bv
lp_lgpu_bv_from_float(const struct lp_lgpu_bv_type *t, float x)
{
   struct lp_lgpu_bv v = { 0.0f, 0 };
   if (t->floating) {
      v.f = x;
      return v;
   }
   x = lp_lgpu_clampf(x, lp_lgpu_bv_dst_min_f(t), lp_lgpu_bv_dst_max_f(t));
   if (!t->sign && t->norm) {
      /* lp_build_clamped_float_to_unsigned_norm */
      const unsigned w = t->width;
      if (w <= 23) {
         float y = x * (float)(((1ull << w) - 1) / (double)(1ull << w));
         y += (float)(1u << (23 - w));
         uint32_t bits;
         memcpy(&bits, &y, sizeof bits);
         v.i = (int32_t)(bits & ((1u << w) - 1));
      } else {
         /* w == 24 (wider widths do not occur for color formats) */
         v.i = (int32_t)rintf(x * (float)((1u << 24) - 1));
      }
      return v;
   }
   const float y = x * (t->norm
      ? (float)((1u << (t->width - 1)) - 1) : 1.0f);
   if (t->sign && t->norm) {
      return lp_lgpu_bv_pack2_sat(t, (int32_t)rintf(y));
   }
   /* Pure integer: FPToSI with x86 semantics, then the resize's
    * saturating pack where the width narrows. */
   int32_t iv;
   if (isnan(y) || y >= 2147483648.0f || y < -2147483648.0f)
      iv = INT32_MIN;
   else
      iv = (int32_t)y;
   if (t->width < 32) {
      if (t->sign) {
         return lp_lgpu_bv_pack2_sat(t, iv);
      }
      const int64_t hi = (1ll << t->width) - 1;
      const int64_t c = iv < 0 ? 0 : (iv > hi ? hi : iv);
      v.i = (int32_t)c;
      return v;
   }
   v.i = iv;
   return v;
}

/* Integer -> blend domain (lp_build_conv int->int: clamp to the
 * destination range, then resize). Pure-integer blend types are
 * never normalized. */
static struct lp_lgpu_bv
lp_lgpu_bv_from_int(const struct lp_lgpu_bv_type *t, int32_t v, bool src_sign)
{
   const int64_t sv = src_sign ? (int64_t)v : (int64_t)(uint32_t)v;
   int64_t lo, hi;
   if (t->sign) {
      lo = -(1ll << (t->width - 1));
      hi = (1ll << (t->width - 1)) - 1;
   } else {
      lo = 0;
      hi = (int64_t)((1ull << t->width) - 1);
   }
   struct lp_lgpu_bv r = { 0.0f, 0 };
   r.i = (int32_t)(sv < lo ? lo : (sv > hi ? hi : sv));
   return r;
}

/* scale_bits (lp_state_fs.c), on raw patterns. src_sign is the
 * sign of the type the value is carried in (it only gates the
 * rounding term of the large-ratio downscale). */
static uint32_t
lp_lgpu_scale_bits(unsigned src_bits, unsigned dst_bits, uint32_t src,
                   bool src_sign)
{
   if (src_bits == 0 || dst_bits == 0)
      return 0;   /* a zero-size channel carries no bits */
   if (dst_bits < src_bits) {
      const unsigned delta = src_bits - dst_bits;
      if (delta <= dst_bits) {
         if (dst_bits == 4) {
            const float f = (float)src *
               (float)(1.0 / (double)((1ull << src_bits) - 1));
            float y = f * (float)(15.0 / 16.0);
            y += (float)(1u << (23 - 4));
            uint32_t bits;
            memcpy(&bits, &y, sizeof bits);
            return bits & 0xfu;
         }
         return src >> delta;
      }
      uint32_t r = src >> dst_bits;
      r *= (1u << dst_bits) - 1;
      if (!src_sign)
         r += 1u << (delta - 1);
      return r >> delta;
   }
   if (dst_bits > src_bits) {
      const unsigned db = dst_bits - src_bits;
      uint32_t r = src << db;
      if (db <= src_bits) {
         r |= src >> (src_bits - db);
      } else {
         for (unsigned n = src_bits; n < dst_bits; n *= 2)
            r |= r >> n;
      }
      return r;
   }
   return src;
}

/* lp_build_srgb_to_linear (lp_bld_format_srgb.c) for an 8-bit
 * channel: the polynomial form with FMA evaluation. */
static float
lp_lgpu_srgb_to_linear(uint32_t byte)
{
   const float srcf = (float)byte;
   const float part_lin = srcf * (1.0f / (12.6f * 255.0f));
   const float c0 = 0.0023f;
   const float c1 = 0.0030f / 255.0f;
   const float c2 = 0.6935f / (255.0f * 255.0f);
   const float c3 = 0.3012f / (255.0f * 255.0f * 255.0f);
   const float x2 = srcf * srcf;
   const float odd = fmaf(x2, c3, c1);
   const float even = fmaf(x2, c2, c0);
   const float part_pow = fmaf(odd, srcf, even);
   return srcf <= 15.0f ? part_lin : part_pow;
}

/* Exact half -> float (the _mesa_half_to_float bit construction). */
static float
lp_lgpu_half_to_float(uint32_t h)
{
   const uint32_t sign = (h >> 15) & 1;
   const uint32_t exp = (h >> 10) & 0x1f;
   const uint32_t mant = h & 0x3ff;
   uint32_t bits;
   if (exp == 0) {
      if (mant == 0) {
         bits = sign << 31;
      } else {
         int e = -14;
         uint32_t m = mant;
         while (!(m & 0x400)) {
            m <<= 1;
            e--;
         }
         bits = (sign << 31) | ((uint32_t)(e + 127) << 23) |
                ((m & 0x3ff) << 13);
      }
   } else if (exp == 31) {
      bits = (sign << 31) | 0x7f800000u | (mant << 13);
   } else {
      bits = (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13);
   }
   float f;
   memcpy(&f, &bits, sizeof f);
   return f;
}

static uint32_t
lp_lgpu_texel_channel(const uint8_t *texel,
                      const struct util_format_channel_description *ch)
{
   if (ch->size == 0)
      return 0;
   const unsigned byte_off = ch->shift / 8;
   const unsigned bit_off = ch->shift % 8;
   uint64_t window = 0;
   for (unsigned b = 0; b < 8 && byte_off + b < 16; b++)
      window |= (uint64_t)texel[byte_off + b] << (8 * b);
   return (uint32_t)((window >> bit_off) & ((1ull << ch->size) - 1));
}

static void
lp_lgpu_texel_insert(uint8_t *texel,
                     const struct util_format_channel_description *ch,
                     uint32_t v)
{
   if (ch->size == 0)
      return;
   const unsigned byte_off = ch->shift / 8;
   const unsigned bit_off = ch->shift % 8;
   uint64_t window = 0;
   for (unsigned b = 0; b < 8 && byte_off + b < 16; b++)
      window |= (uint64_t)texel[byte_off + b] << (8 * b);
   const uint64_t mask = ((1ull << ch->size) - 1) << bit_off;
   window = (window & ~mask) | (((uint64_t)v << bit_off) & mask);
   for (unsigned b = 0; b < 8 && byte_off + b < 16; b++)
      texel[byte_off + b] = (uint8_t)(window >> (8 * b));
}
/* ------------------------------------------------------------------ */
/* The per-output epilogue: the variant-static resolution (blend      */
/* type, the local swizzle, channel counts, the converted blend      */
/* constant) computed once per launch, and the per-lane               */
/* read-modify-write the commit runs through it.                      */
/* ------------------------------------------------------------------ */

struct lp_lgpu_epi_rt {
   bool active;
   bool srgb;
   bool is_arith;
   bool pure_int;
   struct lp_lgpu_bv_type bt;
   unsigned char bswizzle[4];
   unsigned nr_channels;    /* the blend vector length */
   bool has_alpha;
   unsigned alpha_swizzle;  /* PIPE_SWIZZLE_NONE when has_alpha */
   bool has_dst_alpha;
   struct lp_lgpu_bv const_v[4];
   struct lp_lgpu_bv const_alpha;
   const struct pipe_rt_blend_state *st;
   const struct util_format_description *desc;
   enum pipe_format fmt;
};

static bool
lp_lgpu_is_arithmetic_format(const struct util_format_description *desc)
{
   bool arith = false;
   for (unsigned i = 0; i < desc->nr_channels; ++i) {
      arith |= desc->channel[i].size != desc->channel[0].size;
      arith |= (desc->channel[i].size % 8) != 0;
   }
   return arith;
}

/* lp_blend_type_from_format_desc (lp_state_fs.c). */
static void
lp_lgpu_blend_type(const struct util_format_description *desc,
                   struct lp_lgpu_bv_type *bt)
{
   if (desc->colorspace == UTIL_FORMAT_COLORSPACE_SRGB) {
      /* format_expands_to_float_soa: sRGB (the R11G11B10_FLOAT
       * member of that class takes the float path with its own
       * transcribed conversions, in the pack substrate below). */
      bt->floating = true;
      bt->sign = true;
      bt->norm = false;
      bt->width = 32;
      return;
   }
   const int chan = util_format_get_first_non_void_channel(desc->format);
   bt->floating = desc->channel[chan].type == UTIL_FORMAT_TYPE_FLOAT;
   bt->sign = desc->channel[chan].type != UTIL_FORMAT_TYPE_UNSIGNED;
   bt->norm = desc->channel[chan].normalized;
   unsigned w = desc->channel[chan].size;
   for (unsigned i = 1; i < desc->nr_channels; ++i)
      if (desc->channel[i].size > w)
         w = desc->channel[i].size;
   if (bt->floating)
      bt->width = 32;
   else if (w <= 8)
      bt->width = 8;
   else if (w <= 16)
      bt->width = 16;
   else
      bt->width = 32;
}

static void
lp_lgpu_epi_setup_rt(struct lp_lgpu_epi_rt *e, unsigned rt,
                     const float *blend_color)
{
   const struct pipe_blend_state *blend = &lp_lgpu_fs_key_blend;
   e->fmt = lp_lgpu_fs_key_cbuf_format[rt];
   e->desc = util_format_description(e->fmt);
   e->st = &blend->rt[rt];
   const struct util_format_description *desc = e->desc;
   e->active = blend->logicop_enable || e->st->blend_enable ||
               !util_format_colormask_full(desc, e->st->colormask);
   if (!e->active)
      return;
   e->srgb = desc->colorspace == UTIL_FORMAT_COLORSPACE_SRGB;
   e->pure_int = util_format_is_pure_integer(e->fmt);
   lp_lgpu_blend_type(desc, &e->bt);
   e->is_arith = lp_lgpu_is_arithmetic_format(desc) && !e->bt.floating;
   /* The local swizzle and channel counts, exactly as
    * generate_unswizzled_blend computes them (channel-indexed:
    * bswizzle[chan] = the component the channel carries). */
   bool pad_inline;
   unsigned dst_channels = 0;
   bool has_alpha = false;
   if (e->srgb) {
      e->bswizzle[0] = 0;
      e->bswizzle[1] = 1;
      e->bswizzle[2] = 2;
      e->bswizzle[3] = 3;
      dst_channels = 4;
      has_alpha = true;
      pad_inline = true;
   } else {
      for (unsigned i = 0; i < 4; i++)
         e->bswizzle[i] = 7;    /* LP_BLD_SWIZZLE_DONTCARE */
      for (unsigned i = 0; i < TGSI_NUM_CHANNELS; ++i) {
         if (desc->swizzle[i] >= TGSI_NUM_CHANNELS)
            continue;
         if (e->bswizzle[desc->swizzle[i]] < TGSI_NUM_CHANNELS)
            continue;
         if (dst_channels >= desc->nr_channels)
            continue;
         e->bswizzle[desc->swizzle[i]] = i;
         ++dst_channels;
         if (i == 3)
            has_alpha = true;
      }
      if (dst_channels == 3) {
         for (unsigned i = 0; i < TGSI_NUM_CHANNELS; i++)
            if (e->bswizzle[i] > TGSI_NUM_CHANNELS)
               e->bswizzle[i] = 3;
         if (desc->nr_channels == 4) {
            dst_channels = 4;
            has_alpha = true;
         }
      }
      pad_inline = lp_lgpu_is_arithmetic_format(desc);
   }
   e->nr_channels = pad_inline ? 4 : dst_channels;
   e->has_alpha = has_alpha;
   if (has_alpha) {
      /* blend_aos searches the local swizzle for the channel
       * carrying W when no separate alpha vector is provided. */
      e->alpha_swizzle = PIPE_SWIZZLE_NONE;
      for (unsigned j = 0; j < 4; j++)
         if (e->bswizzle[j] == PIPE_SWIZZLE_W)
            e->alpha_swizzle = j;
      e->has_dst_alpha = desc->swizzle[3] <= PIPE_SWIZZLE_W;
   } else {
      e->alpha_swizzle = PIPE_SWIZZLE_NONE;
      e->has_dst_alpha = false;
   }
   /* The blend constant, converted once (lp_build_conv from the
    * float context value into the blend type, then swizzled by
    * the local swizzle; sRGB clamps to [0, 1] after conversion). */
   for (unsigned j = 0; j < e->nr_channels; j++) {
      float bc = blend_color[e->bswizzle[j]];
      e->const_v[j] = e->srgb
         ? lp_lgpu_bv_from_float(&e->bt, lp_lgpu_clampf(bc, 0.0f, 1.0f))
         : lp_lgpu_bv_from_float(&e->bt, bc);
   }
   if (!has_alpha)
      e->const_alpha = lp_lgpu_bv_from_float(&e->bt, blend_color[3]);
}

static struct lp_lgpu_bv
lp_lgpu_epi_src_value(const struct lp_lgpu_epi_rt *e, uint32_t word)
{
   if (e->pure_int)
      return lp_lgpu_bv_from_int(&e->bt, (int32_t)word, e->bt.sign);
   float f;
   memcpy(&f, &word, sizeof f);
   return lp_lgpu_bv_from_float(&e->bt, f);
}

/* The epilogue store for one lane: read the destination texel,
 * build the domain vectors, run lp_build_blend_aos, write back. */
static void
lp_lgpu_epi_store(const struct lp_lgpu_epi_rt *e, uint8_t *dst_ptr,
                  const uint32_t rgba[4], const uint32_t rgba1[4],
                  unsigned blocksize)
{
   const struct util_format_description *desc = e->desc;
   uint8_t texel[16] = { 0 };
   memcpy(texel, dst_ptr, blocksize);
   struct lp_lgpu_factor_ctx c;
   memset(&c, 0, sizeof c);
   c.t = &e->bt;
   c.alpha_swizzle = e->alpha_swizzle;
   c.has_dst_alpha = e->has_dst_alpha;
   const struct lp_lgpu_bv alpha_src =
      lp_lgpu_epi_src_value(e, rgba[3]);
   /* The dual-source second source (native: fs_src1, loaded from
    * output slot 1 under dual_source_blend and put through the
    * same domain construction as src).  rgba1 is NULL when the
    * shader wrote no second output for this lane; src1 then
    * aliases src, the pre-dual-source behaviour. */
   const struct lp_lgpu_bv alpha_src1 = rgba1
      ? lp_lgpu_epi_src_value(e, rgba1[3]) : alpha_src;
   if (e->srgb) {
      for (unsigned comp = 0; comp < 4; comp++) {
         const unsigned chan = desc->swizzle[comp];
         float v;
         if (chan >= 4) {
            v = chan == 4 ? 0.0f : 1.0f;
         } else {
            const uint32_t raw = lp_lgpu_texel_channel(texel,
                                                       &desc->channel[chan]);
            v = desc->swizzle[3] == chan
               ? raw * (float)(1.0 / 255.0)
               : lp_lgpu_srgb_to_linear(raw);
         }
         c.dst[comp].f = v;
         c.dst[comp].i = 0;
         float x;
         memcpy(&x, &rgba[comp], sizeof x);
         /* lp_build_clamp_zero_one_nanzero on the shader color. */
         c.src[comp].f = isnan(x) ? 0.0f : fmaxf(0.0f, fminf(1.0f, x));
         c.src[comp].i = 0;
         if (rgba1) {
            float x1;
            memcpy(&x1, &rgba1[comp], sizeof x1);
            c.src1[comp].f = isnan(x1) ? 0.0f : fmaxf(0.0f, fminf(1.0f, x1));
            c.src1[comp].i = 0;
         }
      }
   } else if (e->bt.floating) {
      for (unsigned j = 0; j < 4; j++) {
         c.dst[j] = lp_lgpu_bv_one(&e->bt);
         c.src[j] = alpha_src;
         c.src1[j] = alpha_src1;
      }
      for (unsigned j = 0; j < e->nr_channels; j++) {
         const uint32_t raw = lp_lgpu_texel_channel(texel,
                                                    &desc->channel[j]);
         if (e->fmt == PIPE_FORMAT_R11G11B10_FLOAT) {
            /* The packed smallfloat class: the destination fields
             * are 11/10-bit unsigned floats, converted with the
             * transcribed lp_build_r11g11b10_to_float; the format
             * has no alpha channel and the native unpack sets the
             * blend domain's alpha to one, so the padded slot
             * takes one rather than a field conversion. */
            if (j < desc->nr_channels) {
               uint32_t texel_word;
               memcpy(&texel_word, texel, sizeof texel_word);
               const struct util_format_channel_description *ch =
                  &desc->channel[j];
               c.dst[j].f = lp_lgpu_smallfloat_to_float(
                  texel_word, ch->size - 5, ch->shift);
            } else {
               c.dst[j].f = 1.0f;
            }
         } else if (desc->channel[j].size == 32) {
            memcpy(&c.dst[j].f, &raw, sizeof raw);
         } else {
            c.dst[j].f = lp_lgpu_half_to_float(raw);
         }
         c.dst[j].i = 0;
         float x;
         const uint32_t word = rgba[e->bswizzle[j]];
         memcpy(&x, &word, sizeof x);
         c.src[j].f = x;
         c.src[j].i = 0;
         if (rgba1) {
            float x1;
            const uint32_t word1 = rgba1[e->bswizzle[j]];
            memcpy(&x1, &word1, sizeof x1);
            c.src1[j].f = x1;
            c.src1[j].i = 0;
         }
      }
   } else {
      for (unsigned j = 0; j < 4; j++) {
         c.dst[j] = lp_lgpu_bv_one(&e->bt);
         c.src[j] = alpha_src;
         c.src1[j] = alpha_src1;
      }
      for (unsigned j = 0; j < e->nr_channels; j++) {
         uint32_t raw = lp_lgpu_texel_channel(texel, &desc->channel[j]);
         if (e->is_arith && e->bt.norm)
            raw = lp_lgpu_scale_bits(desc->channel[j].size, e->bt.width,
                                     raw, e->bt.sign);
         c.dst[j] = lp_lgpu_bv_from_bits(&e->bt, raw);
         c.src[j] = lp_lgpu_epi_src_value(e, rgba[e->bswizzle[j]]);
         if (rgba1)
            c.src1[j] = lp_lgpu_epi_src_value(e, rgba1[e->bswizzle[j]]);
      }
   }
   if (!rgba1)
      lp_lgpu_bv_copy4(c.src1, c.src);
   if (e->has_alpha) {
      lp_lgpu_bv_copy4(c.src_alpha_v, c.src);
      lp_lgpu_bv_copy4(c.src1_alpha_v, c.src1);
      lp_lgpu_bv_copy4(c.cst_alpha_v, e->const_v);
   } else {
      lp_lgpu_bv_broadcast4(c.src_alpha_v, alpha_src);
      lp_lgpu_bv_broadcast4(c.src1_alpha_v, alpha_src1);
      lp_lgpu_bv_broadcast4(c.cst_alpha_v, e->const_alpha);
   }
   lp_lgpu_bv_copy4(c.cst, e->const_v);
   struct lp_lgpu_bv result[4];
   lp_lgpu_blend_aos(&c, &lp_lgpu_fs_key_blend, e->st, e->bswizzle,
                     e->nr_channels, desc, result);
   if (e->srgb || e->bt.floating) {
      uint32_t out[4];
      for (unsigned comp = 0; comp < 4; comp++)
         out[comp] = rgba[comp];
      for (unsigned j = 0; j < e->nr_channels; j++) {
         const float f = result[j].f;
         memcpy(&out[e->bswizzle[j]], &f, sizeof f);
      }
      lp_lgpu_pack_rgba(e->fmt, dst_ptr, out);
      return;
   }
   uint8_t out_texel[16];
   memcpy(out_texel, texel, sizeof out_texel);
   for (unsigned j = 0; j < e->nr_channels; j++) {
      uint32_t v = lp_lgpu_bv_bits(&e->bt, result[j]);
      const struct util_format_channel_description *ch = &desc->channel[j];
      if (e->is_arith) {
         if (e->bt.norm) {
            v = lp_lgpu_scale_bits(e->bt.width, ch->size, v, e->bt.sign);
         } else if (ch->size < e->bt.width) {
            const uint32_t mx = (1u << ch->size) - 1;
            if (v > mx)
               v = mx;
         }
      }
      lp_lgpu_texel_insert(out_texel, ch, v);
   }
   memcpy(dst_ptr, out_texel, blocksize);
}

/* Publish-refusal fallback (handle-chain admission, 2026-12-24):
 * a stamp whose tables cannot publish (capacity, null or
 * kind-mismatched element, missing extent) executes on the
 * variant's retained native JIT function, exactly the bounded
 * refusal a CS/VS launch makes, instead of dropping the tile.
 * The shim decides publication before any framebuffer side
 * effect (the ZS early test and the invocation counts run after
 * the tables build), so the native function sees the stamp
 * untouched.  The refusal is accounted once per program. */
static void
lp_lgpu_fs_publish_refused(const struct lp_lgpu_program *prog,
                           unsigned mode,
                           const struct lp_jit_context *context,
                           const struct lp_jit_resources *res,
                           uint32_t x, uint32_t y, uint32_t facing,
                           const void *a0, const void *dadx,
                           const void *dady, uint8_t **color,
                           uint8_t *depth, uint64_t mask0,
                           uint64_t mask1,
                           struct lp_jit_thread_data *thread_data,
                           unsigned *stride, unsigned depth_stride,
                           unsigned *color_sample_stride,
                           unsigned depth_sample_stride)
{
   if (!prog->publish_declined_reported) {
      ((struct lp_lgpu_program *)prog)->publish_declined_reported =
         true;
      lp_lgpu_acct_declined("FS", "publish");
   }
   if (prog->fs_native_jit[mode])
      ((lp_jit_frag_func)prog->fs_native_jit[mode])(
         context, res, x, y, facing, a0, dadx, dady, color, depth,
         mask0, mask1, thread_data, stride, depth_stride,
         color_sample_stride, depth_sample_stride);
}

#define FS_REFUSE()                                                  \
   lp_lgpu_fs_publish_refused(prog, mode, context, res, x, y,       \
                              facing, a0, dadx, dady, color, depth, \
                              mask0, mask1, thread_data, stride,    \
                              depth_stride, color_sample_stride,    \
                              depth_sample_stride)

static void
lp_lgpu_frag_func_mode(const struct lp_jit_context *context,
                  const struct lp_jit_resources *res,
                  uint32_t x, uint32_t y, uint32_t facing,
                  const void *a0, const void *dadx, const void *dady,
                  uint8_t **color, uint8_t *depth,
                  uint64_t mask0, uint64_t mask1,
                  struct lp_jit_thread_data *thread_data,
                  unsigned *stride, unsigned depth_stride,
                  unsigned *color_sample_stride,
                  unsigned depth_sample_stride,
                  unsigned mode)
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
   uint32_t params[LGPU_PARAM_FS_WORDS] = { 0 };
   struct lp_lgpu_launch_regions *lr = lp_lgpu_launch_begin();
   bool publish_failed = false;
   void *heap_copy = NULL;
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
            bool refused = false;
            gpu = lp_lgpu_launch_add_desc_set(lr, host, bytes, &refused);
            if (refused)
               /* Refused descriptor set: decline, never publish
                * the raw descriptor bytes (host pointers). */
               publish_failed = true;
            else if (!gpu && i == 1)
               /* CB1 is llvmpipe's descriptor heap, as in the CS
                * and VS shims (descriptor_heap admission): publish
                * the scanned copy whose registered pointer fields
                * hold GPU addresses, never the raw heap bytes --
                * a translated FS buffer access loads the record's
                * base field, and the raw host pointer faults.
                * CB2 (sampler heap) and CB3 (embedded) keep the
                * CS/VS parity raw publish below: the shader does
                * not normally read sampler record bytes, and the
                * pre-existing unregistered-host-pointer scan
                * limitation is not widened. */
               gpu = lp_lgpu_launch_add_heap(lr, host, bytes,
                                             &heap_copy);
            if (!gpu && !publish_failed)
               /* Copy-publish fresh small slices, as in the CS
                * shim: no per-dispatch registry growth. */
               gpu = lp_lgpu_launch_add_const(lr, host, bytes);
            if (!gpu)
               publish_failed = true;
         }
         params[LGPU_PARAM_FS_CONST_BASE_W + i] = gpu;
         /* Robust-access bound for the index address form: the
          * same num_elements (32-bit units) the descriptor form
          * carries in its record. */
         params[LGPU_PARAM_FS_CONST_SIZE_W + i] =
            res->constants[i].num_elements;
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
         params[LGPU_PARAM_FS_SSBO_SIZE_W + i] =
            res->ssbos[i].num_elements;
      }
      /* M5: acceleration-structure handles. Each AS slot names a
       * u64 inside a constant buffer (the descriptor set's AS
       * entry); publish its value -- the AS buffer's GPU address
       * -- at handle word 4 + slot. The value's form depends on
       * the set kind: a legacy set holds the host address lvp
       * assigned (the registry resolves it to the GPU space),
       * a descriptor-buffer set holds the app-visible device
       * address verbatim, which is already the registry GPU
       * address while the sim is enabled. Resolve the GPU form
       * back to its host range for publication; a <=32-bit value
       * naming no registered range is not an address this
       * process handed out, so refuse rather than register the
       * bare value as a host range. */
      for (unsigned i = 0; i < prog->nr_as_slots; i++) {
         const uint8_t *cbuf_base =
            (const uint8_t *)(uintptr_t)res->constants[prog->as_slots[i].cbuf_idx].u;
         uint64_t va = 0;
         if (cbuf_base)
            memcpy(&va, cbuf_base + prog->as_slots[i].offset, 8);
         const void *host = (const void *)(uintptr_t)va;
         if (va && va <= UINT32_MAX) {
            host = lp_lgpu_host_addr_for((uint32_t)va);
            if (!host)
               publish_failed = true;
         }
         const uint32_t gpu = host
            ? lp_lgpu_launch_add(lr, host, 1)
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
   const size_t stack_stride = lp_lgpu_fs_stack_stride(prog);
   uint8_t *stack_arena = prog->frame_size > LP_LGPU_FS_FRAME_MAX
                             ? NULL
                             : lp_lgpu_stage_stack_arena(
                                  stack_stride, LP_LGPU_STACK_PER_LANE,
                                  LP_LGPU_WARP_WIDTH);
   const uint32_t stack_gpu =
      stack_arena
         ? lp_lgpu_launch_add(lr, stack_arena,
                              LP_LGPU_WARP_WIDTH * stack_stride)
         : 0;
   const uint32_t params_gpu =
      lp_lgpu_launch_add(lr, params, sizeof(params));
   if (!stack_gpu || !params_gpu)
      publish_failed = true;
   if (publish_failed) {
      FS_REFUSE();
      free(heap_copy);
      return;
   }
   /* Heap tables/ctx: at the whole-array entry capacities these
    * are far past stack size (handle-chain admission). */
   uint8_t *img_table = NULL;
   uint8_t *samp_table = NULL;
   struct lp_lgpu_tex_ctx *tex_ctx = NULL;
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
          !lp_lgpu_tex_build_tables(prog, res, &index_units,
                                     &fb_outputs,
                                     LGPU_PARAM_IMG_TABLE_BASE_W,
                                     LGPU_PARAM_FIRST_HANDLE_W,
                                     LGPU_PARAM_FS_FIRST_COUNT_W,
                                     LGPU_PARAM_FS_EXT_HANDLE_W,
                                     LGPU_PARAM_FS_EXT_COUNT_W,
                                     params, tex_ctx,
                                     img_table, samp_table, lr)) {
         FS_REFUSE();
         free(heap_copy);
         return;
      }
   }

   /* The warp table is the whole registered address space (see
    * the CS shim): trace handles and BDA values inside buffers
    * name objects this launch did not publish. */
   lp_lgpu_launch_add_all(lr);
   if (lr->overflow) {
      FS_REFUSE();
      free(heap_copy);
      return;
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

   /* Gates B-OCC, placement (a): with a genuine early depth test
    * the native count runs here, inside the first sample loop,
    * on the post-early-test mask (lp_state_fs.c:1019); discards,
    * alpha-to-coverage and the sample mask do not reduce it. */
   if (lp_lgpu_fs_key_occlusion &&
       (lp_lgpu_fs_zs_mode & LP_LGPU_ZS_EARLY_TEST) &&
       !(lp_lgpu_fs_zs_mode & LP_LGPU_ZS_INFERRED)) {
      unsigned vis = 0;
      for (unsigned s = 0; s < nr_samples; s++)
         vis += __builtin_popcount(group_mask[s]);
      thread_data->vis_counter += vis;
   }

   if (!stamp_mask) {
         free(heap_copy);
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
    * inputs take the launch's center displacement
    * (interp_off_cen, published below): the setup frame the
    * coefficient planes live in is pre-shifted to pixel centers
    * only at coverage 1 (lp_setup.c:632 pixel_offset =
    * !multisample && half_pixel_center ? 0.5 : 0, applied when
    * the setup snaps vertex positions), so at coverage 1 the
    * base point (integer index, displacement 0) IS the center,
    * while at coverage > 1 the frame is unshifted and the
    * native builder adds pix_center_offset (0.5) for CENTER
    * inputs on top of the integer offset (lp_bld_interp.c
    * attribs_update_simple) -- the op adds the same 0.5
    * through interp_off_cen. (Corrected 2026-12-21,
    * xlate-mseval: the original text here claimed delta 0 was
    * the faithful choice at every coverage; that overlooked
    * the pixel_offset frame flip and evaluated plain inputs
    * at the pixel corner under MS.) The launch therefore
    * leaves both qualifier channels zero at coverage 1 even
    * though the position table's single entry is the center:
    * a 0.5 delta there would move single-sample
    * CENTROID/AT_SAMPLE evaluations off the native point. */
   const bool per_sample = lp_lgpu_fs_min_samples > 1;
   /* Gates B-EPI: the per-output epilogue descriptors, resolved
    * once per launch from the variant key's blend state. */
   struct lp_lgpu_epi_rt epi[PIPE_MAX_COLOR_BUFS];
   memset(epi, 0, sizeof epi);
   if (context)
      for (unsigned rt = 0; rt < PIPE_MAX_COLOR_BUFS; rt++)
         if (lp_lgpu_fs_key_cbuf_format[rt] != PIPE_FORMAT_NONE)
            lp_lgpu_epi_setup_rt(&epi[rt], rt, context->f_blend_color);
   const bool a2c_active = lp_lgpu_fs_key_blend.alpha_to_coverage;

   const unsigned nr_iterations = per_sample ? nr_samples : 1;
   float cent_dx[16] = { 0 }, cent_dy[16] = { 0 };
   /* gl_SampleMaskIn per lane (xlate-smalls): the pixel's
    * coverage bitmask over the pre-depth coverage (cov_mask) --
    * or, for a layout(post_depth_coverage) variant, over the
    * post-ZS group masks, which is the coverage that variant's
    * SampleMaskIn is defined to read.  The centroid rule below
    * always uses the pre-depth coverage.  A covered pixel reads
    * 1 when not multisampled.  In the per-sample tier the value
    * is cut to the iteration's own sample bit when the CSR is
    * filled below: a per-sample invocation's SampleMaskIn holds
    * only its own sample (the dEQP bit_count cases enforce
    * popcount == 1 at minSampleShading 1.0). */
   uint32_t smask_in[LP_LGPU_WARP_WIDTH] = { 0 };
   if (nr_samples > 1) {
      const uint32_t *cov_src =
         prog->fs_post_depth_coverage ? group_mask : cov_mask;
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
         unsigned covered_in = 0;
         for (unsigned s = 0; s < nr_samples; s++)
            if (cov_src[s] & (1u << i))
               covered_in |= 1u << s;
         smask_in[i] = covered_in;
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
   } else {
      for (unsigned i = 0; i < 16; i++)
         smask_in[i] = (stamp_mask & (1u << i)) ? 1 : 0;
   }

   /* Deferred per-sample commit (entrants L3, 2026-12-25): in
    * the per-sample tier every iteration executes before any
    * iteration commits color or ZS, mirroring the native loop,
    * which buffers all samples' outputs and blends after the
    * sample loop. Committing inside the loop let a later
    * iteration's framebuffer fetch (feedback loop,
    * subpassLoad of the draw's own output at sample k) read
    * back the value iteration k had just committed instead of
    * the pre-draw surface -- renderpasses feedback_loop
    * sample_2 diverged on exactly the samples after the read
    * sample. Phase 0 runs the iterations and saves each one's
    * outputs (the fields the commit consumes); phase 1 replays
    * the commit per iteration from the saved outputs, so the
    * late ZS test/write, the deferred early ZS write, the
    * occlusion count and the blend epilogue all land after the
    * last execution, and every same-surface read during
    * execution -- fbfetch, image load, blend dst -- sees the
    * pre-draw surface. The early-test/early-write ZS placement
    * above the loop is unchanged: it is the native early
    * placement, and a program that fetches its own depth
    * forces the late placement (fs_late_z_forced) unless it
    * also forces early fragment tests. Tier 1 (one iteration)
    * keeps the single-phase in-place commit. */
   struct lp_lgpu_fs_saved_out {
      float rt_color[LP_LGPU_MAX_OUTPUTS][LP_LGPU_WARP_WIDTH][4];
      uint32_t rt_written[LP_LGPU_MAX_OUTPUTS];
      float depth_value[LP_LGPU_WARP_WIDTH];
      uint32_t depth_written;
      uint32_t stencil_value[LP_LGPU_WARP_WIDTH];
      uint32_t stencil_written;
      uint32_t smask_value[LP_LGPU_WARP_WIDTH][LP_LGPU_MAX_SMASK_WORDS];
      uint32_t smask_written[LP_LGPU_WARP_WIDTH];
      uint32_t exec_killed;
   };
   static _Thread_local struct lp_lgpu_fs_saved_out
      tls_saved[LP_MAX_SAMPLES];
   struct lp_lgpu_fs_saved_out *saved = per_sample ? tls_saved : NULL;
   const unsigned nr_phases = per_sample ? 2 : 1;
   for (unsigned phase = 0; phase < nr_phases; phase++)
   for (unsigned iter = 0; iter < nr_iterations; iter++) {
      const uint32_t iter_mask =
         per_sample ? group_mask[iter] : stamp_mask;
      const unsigned iter_sample = per_sample ? iter : 0;

      struct lp_lgpu_warp_state w;
      memset(&w, 0, sizeof(w));
      if (phase == 0) {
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
      for (unsigned i = 0; i < LP_LGPU_WARP_WIDTH; i++)
         csr.sample_mask_in[i] =
            per_sample ? (smask_in[i] & (1u << iter_sample))
                       : smask_in[i];

      struct lp_lgpu_fb_fetch_env fb_env;
      fb_env.ctx = tex_ctx;
      fb_env.csr = &csr;

      /* All 16 stamp lanes execute; lanes outside the iteration
       * mask are born dead (helpers): they run data flow (interp,
       * tex — quad derivatives need their true coords) but have
       * no side effects. The commit loop below still gates on the
       * iteration mask. A helper-free program (translator scan:
       * no live lane can observe a helper) launches only the
       * coverage lanes: the commit, invocation count and ZS
       * masks are all iteration-mask based, so the unlaunched
       * lanes' absence is unobservable by construction. */
      if (prog->fs_helper_free) {
         w.initial_mask = iter_mask;
         w.initial_dead = 0;
         w.group_include_dead = false;
      } else {
         w.initial_mask = 0xFFFF;
         w.initial_dead = (~iter_mask) & 0xFFFF;
         w.group_include_dead = prog->fs_require_full_quads;
      }
      w.trace_op = lp_lgpu_fs_trace_op;
      w.trace_opaque = NULL;
      if (prog->uses_textures) {
         w.tex_op = lp_lgpu_tex_op;
         w.tex_opaque = tex_ctx;
         w.fb_fetch = lp_lgpu_fs_fb_fetch;
         w.fb_fetch_opaque = &fb_env;
         w.tex_img_table = img_table;
         w.tex_img_table_bytes = tex_ctx->nr_img_entries * LGPU_IMG_DESC_SIZE;
         w.tex_samp_table = samp_table;
         w.tex_samp_table_bytes = tex_ctx->nr_samp_entries * LGPU_SAMP_DESC_SIZE;
      }
      w.csr_read = lp_lgpu_fs_csr_read;
      w.csr_opaque = &csr;
      w.atomic_op = lp_lgpu_host_atomic;
      w.atomic_opaque = NULL;
      w.regions = lr->e;
      w.nr_regions = lr->n;
      w.region_cache = -1;
      w.stack_gpu_base = stack_gpu;
      w.stack_stride = (uint32_t)stack_stride;
      w.stack_lanes = LP_LGPU_WARP_WIDTH;
      w.local_stack_addr = stack_gpu;
      w.local_stack_host = stack_arena;
      w.local_stack_size =
         (uint32_t)(LP_LGPU_WARP_WIDTH * stack_stride);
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
                     (uint32_t)(i + 1) * (uint32_t)stack_stride; /* sp */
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
      /* Explicit evaluation points (xlate B-INTERPIDX): publish
       * the launch's whole sample-position table for the EXPLICIT
       * interp forms -- the same lp_lgpu_fs_sample_pos entries
       * the AT_SAMPLE delta above is drawn from.  At coverage 1
       * the single entry is (0,0): native applies no sample
       * displacement there (lp_bld_interp.c gates every sample
       * offset on coverage > 1), and the offset form's center
       * displacement is likewise 0; at coverage > 1 it is 0.5
       * (the native builder's gated pix_center_offset add).
       * The plain (CENTER) interp form consumes
       * interp_off_cen too (xlate-mseval). */
      w.interp_samp_count =
         nr_samples < LP_LGPU_MAX_SAMPLES ? nr_samples
                                          : LP_LGPU_MAX_SAMPLES;
      for (unsigned s = 0; s < w.interp_samp_count; s++) {
         w.interp_samp_pos[s][0] = nr_samples > 1
            ? lp_lgpu_fs_sample_pos[s][0] : 0.0f;
         w.interp_samp_pos[s][1] = nr_samples > 1
            ? lp_lgpu_fs_sample_pos[s][1] : 0.0f;
      }
      w.interp_off_cen = nr_samples > 1 ? 0.5f : 0.0f;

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
         free(heap_copy);
         return;
      }
      if (per_sample) {
         struct lp_lgpu_fs_saved_out *sv = &saved[iter];
         memcpy(sv->rt_color, w.rt_color, sizeof(sv->rt_color));
         memcpy(sv->rt_written, w.rt_written, sizeof(sv->rt_written));
         memcpy(sv->depth_value, w.depth_value,
                sizeof(sv->depth_value));
         sv->depth_written = w.depth_written;
         memcpy(sv->stencil_value, w.stencil_value,
                sizeof(sv->stencil_value));
         sv->stencil_written = w.stencil_written;
         memcpy(sv->smask_value, w.smask_value,
                sizeof(sv->smask_value));
         memcpy(sv->smask_written, w.smask_written,
                sizeof(sv->smask_written));
         sv->exec_killed = w.exec_killed;
         continue;
      }
      } else {
         const struct lp_lgpu_fs_saved_out *sv = &saved[iter];
         memcpy(w.rt_color, sv->rt_color, sizeof(w.rt_color));
         memcpy(w.rt_written, sv->rt_written, sizeof(w.rt_written));
         memcpy(w.depth_value, sv->depth_value,
                sizeof(w.depth_value));
         w.depth_written = sv->depth_written;
         memcpy(w.stencil_value, sv->stencil_value,
                sizeof(w.stencil_value));
         w.stencil_written = sv->stencil_written;
         memcpy(w.smask_value, sv->smask_value,
                sizeof(w.smask_value));
         memcpy(w.smask_written, sv->smask_written,
                sizeof(w.smask_written));
         w.exec_killed = sv->exec_killed;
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
      /* Gates B-EPI: alpha-to-coverage survival, a lane mask per
       * sample, computed from the raw shader alpha of output 0
       * (the alpha_to_one fixup does not apply) with the native
       * dither applied first; native folds it into the mask the
       * late depth test and the stores consume
       * (lp_state_fs.c:1187, lp_bld_blend.c). Tier 2 keeps only
       * the current iteration's sample meaningful. */
      uint32_t a2c_mask[LP_MAX_SAMPLES];
      for (unsigned s = 0; s < LP_MAX_SAMPLES; s++)
         a2c_mask[s] = ~0u;
      if (a2c_active) {
         const bool dither =
            lp_lgpu_fs_key_blend.alpha_to_coverage_dither;
         const float step = (float)(1.0 / (double)lp_lgpu_fs_nr_samples);
         for (unsigned i = 0; i < 16; i++) {
            float alpha = w.rt_color[0][i][3];
            if (dither) {
               static const float thr[4] =
                  { 0.125f, 0.625f, 0.875f, 0.375f };
               const unsigned dx = (i & 1) + ((i & 4) >> 1);
               const unsigned dy = ((i & 2) >> 1) + ((i & 8) >> 2);
               const unsigned dix =
                  ((x + dx) & 1) | (((y + dy) & 1) << 1);
               alpha -= thr[dix] / (float)lp_lgpu_fs_nr_samples;
            }
            if (nr_samples == 1) {
               if (!(alpha > (dither ? 0.0f : 0.5f)))
                  a2c_mask[0] &= ~(1u << i);
            } else if (!per_sample) {
               for (unsigned smp = 0; smp < nr_samples; smp++)
                  if (!(alpha > step * (float)smp))
                     a2c_mask[smp] &= ~(1u << i);
            } else {
               const uint32_t ib = iter;
               float ref_f;
               memcpy(&ref_f, &ib, sizeof ref_f);
               if (!(alpha > step * ref_f))
                  a2c_mask[iter] &= ~(1u << i);
            }
         }
      }
      /* Shader-written sample mask (gl_SampleMask, xlate B-OUT
       * tail): the words the body recorded with smaskwrite, folded
       * per sample -- a lane leaves sample s's mask when its
       * written word 0 has bit s clear.  Unwritten lanes keep full
       * coverage (native: the shader mask starts as the incoming
       * coverage and the store ANDs into it, lp_state_fs.c). */
      uint32_t smask[LP_MAX_SAMPLES];
      for (unsigned s = 0; s < LP_MAX_SAMPLES; s++)
         smask[s] = ~0u;
      for (unsigned i = 0; i < 16; i++) {
         if (!(w.smask_written[i] & 1u))
            continue;
         const uint32_t word0 = w.smask_value[i][0];
         for (unsigned s = 0; s < nr_samples; s++)
            if (!((word0 >> s) & 1u))
               smask[s] &= ~(1u << i);
      }
      uint32_t color_mask[LP_MAX_SAMPLES];
      for (unsigned s = 0; s < nr_samples; s++)
         color_mask[s] = group_mask[s] & a2c_mask[s] & smask[s];
      if (zs_active) {
         const uint32_t alive = ~w.exec_killed & 0xFFFFu;
         if (lp_lgpu_fs_zs_mode & LP_LGPU_ZS_LATE_TEST) {
            const unsigned ls_begin = per_sample ? iter : 0;
            const unsigned ls_end = per_sample ? iter + 1 : nr_samples;
            for (unsigned s = ls_begin; s < ls_end; s++) {
               uint32_t pm = 0;
               for (unsigned i = 0; i < 16; i++) {
                  if (!((group_mask[s] & alive & a2c_mask[s] &
                         smask[s]) & (1u << i)))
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
                  /* A lane whose shader wrote fragment depth
                   * (zwrite) is tested on that value, clamped the
                   * way native's late test clamps it
                   * (lp_state_fs.c); every other lane on the
                   * interpolated z.  A depth-writing program
                   * always selects this late placement
                   * (lp_lgpu_zs_mode_for, via fs_late_z_forced),
                   * so this site is depth_value's only consumer. */
                  const float z = (w.depth_written & (1u << i))
                     ? lp_lgpu_zs_clamp(
                          w.depth_value[i], &zs_env, context,
                          thread_data->raster_state.viewport_index)
                     : lp_lgpu_zs_eval(
                          a0, dadx, dady, x, y, dx, dy, s, nr_samples,
                          &zs_env, context,
                          thread_data->raster_state.viewport_index);
                  /* A lane whose shader wrote the stencil
                   * reference (stwrite) is tested against that
                   * value for both faces: native replaces both
                   * face references with the shader value
                   * (lp_state_fs.c). */
                  const struct lp_lgpu_zs_env *tenv = &zs_env;
                  struct lp_lgpu_zs_env lane_env;
                  if (w.stencil_written & (1u << i)) {
                     lane_env = zs_env;
                     lane_env.stencil_ref[0] = w.stencil_value[i];
                     lane_env.stencil_ref[1] = w.stencil_value[i];
                     tenv = &lane_env;
                  }
                  if (lp_lgpu_zs_test(tenv, facing != 0, z,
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
               color_mask[s] = group_mask[s] & alive & a2c_mask[s] &
                               smask[s];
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
      /* Gates B-OCC, placement (b): every other placement counts
       * here, on the final mask, after the body and the late
       * depth test (lp_state_fs.c:1441). Tier 1 sums the
       * per-sample masks; tier 2 counts the current iteration's
       * mask inside its sample loop; the plain case counts the
       * pixel mask. Discarded lanes are excluded through the
       * warp's kill mask. */
      if (lp_lgpu_fs_key_occlusion &&
          !((lp_lgpu_fs_zs_mode & LP_LGPU_ZS_EARLY_TEST) &&
            !(lp_lgpu_fs_zs_mode & LP_LGPU_ZS_INFERRED))) {
         const uint32_t alive = ~w.exec_killed & 0xFFFFu;
         unsigned vis = 0;
         if (per_sample) {
            vis = __builtin_popcount(color_mask[iter] & alive);
         } else {
            for (unsigned s = 0; s < nr_samples; s++)
               vis += __builtin_popcount(color_mask[s] & alive);
         }
         thread_data->vis_counter += vis;
      }

      /* Dual-source blending (native: dual_source_blend in
       * lp_state_fs.c is rt[0].blend_enable && the rt 0 factors
       * naming SRC1): output slot 1 then carries the shader's
       * second output as rt 0's src1, not an attachment -- it is
       * consumed at rt 0 below and never committed as a target. */
      const bool dual_src =
         lp_lgpu_fs_key_blend.rt[0].blend_enable &&
         util_blend_state_is_dual(&lp_lgpu_fs_key_blend, 0);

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
         if (rt == 1 && dual_src)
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
         /* Native mask_idx (lp_state_fs.c blend loop): a
          * non-multisample variant (coverage 1) into a multisample
          * cbuf replicates the single final mask -- group, a2c,
          * smask and late-ZS folding all land in color_mask[0] --
          * to every sample plane; color_mask[s] for s >= nr_samples
          * is never built.  Per-plane dst read-modify-write in the
          * epilogue below already matches native per-plane blend. */
         const uint32_t plane_mask =
            color_mask[lp_lgpu_fs_multisample ? s : 0];
         for (unsigned i = 0; i < 16; i++) {
            if (!(plane_mask & (1u << i)))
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
               if (epi[rt].active) {
                  uint32_t rgba1[4];
                  const uint32_t *src1 = NULL;
                  if (rt == 0 && dual_src &&
                      (w.rt_written[1] & (1u << i))) {
                     memcpy(rgba1, w.rt_color[1][i], sizeof rgba1);
                     /* alpha_to_one writes the second output too
                      * (native writes outputs[1][3] under
                      * dual_source_blend). */
                     rgba1[3] = float_src ? 0x3f800000u : 1u;
                     src1 = rgba1;
                  }
                  lp_lgpu_epi_store(&epi[rt], dst, rgba, src1,
                                    blocksize);
               } else {
                  lp_lgpu_pack_rgba(cfmt, dst, rgba);
               }
            } else if (epi[rt].active) {
               uint32_t rgba[4];
               memcpy(rgba, w.rt_color[rt][i], sizeof rgba);
               uint32_t rgba1[4];
               const uint32_t *src1 = NULL;
               if (rt == 0 && dual_src &&
                   (w.rt_written[1] & (1u << i))) {
                  memcpy(rgba1, w.rt_color[1][i], sizeof rgba1);
                  src1 = rgba1;
               }
               lp_lgpu_epi_store(&epi[rt], dst, rgba, src1, blocksize);
            } else {
               lp_lgpu_pack_rgba(cfmt, dst, w.rt_color[rt][i]);
            }
         }
         }
      }
   }
   free(heap_copy);
}

void
lp_lgpu_frag_func_whole(const struct lp_jit_context *context,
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
   lp_lgpu_frag_func_mode(context, res, x, y, facing, a0, dadx, dady,
                          color, depth, mask0, mask1, thread_data,
                          stride, depth_stride, color_sample_stride,
                          depth_sample_stride, 0);
}

void
lp_lgpu_frag_func_edge(const struct lp_jit_context *context,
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
   lp_lgpu_frag_func_mode(context, res, x, y, facing, a0, dadx, dady,
                          color, depth, mask0, mask1, thread_data,
                          stride, depth_stride, color_sample_stride,
                          depth_sample_stride, 1);
}
