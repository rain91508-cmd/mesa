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
 * Supported subset (lp_lgpu_fs_variant_supported): a single
 * R8G8B8A8_UNORM color buffer, no depth/stencil, no blending, no
 * alpha test, no occlusion query. Multisample variants are inside
 * the subset since gates item 6 Phase 2, within the sample
 * envelope the gate states (the color buffer's sample count equal
 * to the coverage count, at most LP_MAX_SAMPLES samples,
 * min_samples 1 or equal to the coverage count); they execute in
 * the native forms described at the mask code below. Translation
 * success is an additional gate at variant creation. */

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
   if (key->nr_cbufs != 1)
      reasons |= LP_LGPU_FSVAR_NR_CBUFS;
   if (key->cbuf_format[0] != PIPE_FORMAT_R8G8B8A8_UNORM)
      reasons |= LP_LGPU_FSVAR_CBUF_FORMAT;
   if (!capture && key->zsbuf_format != PIPE_FORMAT_NONE)
      reasons |= LP_LGPU_FSVAR_ZSBUF;
   if (key->cbuf_nr_samples[0] != key->coverage_samples ||
       key->coverage_samples < 1 ||
       key->coverage_samples > LP_MAX_SAMPLES)
      reasons |= LP_LGPU_FSVAR_CBUF_SAMPLES;
   if (key->min_samples != 1 &&
       key->min_samples != key->coverage_samples)
      reasons |= LP_LGPU_FSVAR_MIN_SAMPLES;
   if (!capture && key->depth.enabled)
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
      pos[0] = src_a0[2];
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
            if (group_mask[s] & (1u << i))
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
      const unsigned s_begin = per_sample ? iter : 0;
      const unsigned s_end = per_sample ? iter + 1 : nr_samples;
      for (unsigned s = s_begin; s < s_end; s++) {
      for (unsigned i = 0; i < 16; i++) {
         if (!(group_mask[s] & (1u << i)))
            continue;
         if (!(w.rt_written[0] & (1u << i)))
            continue;
         const unsigned dx = (i & 1) + ((i & 4) >> 1);
         const unsigned dy = ((i & 2) >> 1) + ((i & 8) >> 2);
         uint8_t *dst = color[0] + (size_t)s * color_sample_stride[0] +
                        (size_t)dy * stride[0] + (size_t)dx * 4;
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
   }
}
