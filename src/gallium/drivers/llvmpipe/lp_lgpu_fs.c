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
   uint32_t view_index;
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
      if (!lp_lgpu_tex_build_tables(prog, res,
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

   struct lp_lgpu_fs_csr csr;
   csr.facing = facing;
   csr.view_index = thread_data->raster_state.view_index;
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


   struct lp_lgpu_fb_fetch_env fb_env;
   fb_env.ctx = &tex_ctx;
   fb_env.csr = &csr;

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
