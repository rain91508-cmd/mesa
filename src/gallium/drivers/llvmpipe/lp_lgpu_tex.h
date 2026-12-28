/*
 * lp_lgpu_tex.h — LGPU sim texture sampling service (Mesa LGPU sim, S3).
 *
 * JIT-compiles small wrapper functions around gallivm's classic
 * resources-path sampling codegen (lp_build_sample_soa_code) so the
 * scalar Xlgpu interpreter's shims can sample textures through
 * exactly the code the native llvmpipe JIT uses, driven by the
 * per-draw lp_jit_resources and the variant's static states.
 *
 * The resident-table machinery also lives here (shared by the FS
 * and CS shims): lp_lgpu_tex_build_tables() resolves a translated
 * program's bindless tex slots against one launch's
 * lp_jit_resources, builds the LGPU resident descriptor tables and
 * publishes the table bases and per-slot handles into the launch's
 * param block at the caller's (stage-dependent) qwords, and
 * lp_lgpu_tex_op() is the interpreter tex callback both shims
 * install. The FS handle area (qwords 0..3 / 4..35) and the CS
 * handle area appended by the 2026-12-07 section 9 amendment
 * (qwords 48..51 / 52..83) have identical shape; only the bases
 * differ.
 */

#ifndef LP_LGPU_TEX_H
#define LP_LGPU_TEX_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_defines.h"

#include "lp_jit.h"
#include "lp_texture_handle.h"

#include "lgpu_enc.h"
#include "lp_lgpu_interp.h"
#include "lp_lgpu_nir.h"

struct lp_jit_resources;
struct lp_lgpu_launch_regions;
struct lp_sampler_static_state;
struct lp_static_sampler_state;
struct lp_static_texture_state;

/* One sampling call: coords is SoA [5][8] (rows 0..3 the staged
 * coords -- raw int bits for fetch keys -- row 4 the shadow
 * comparator, read only under the SHADOW key), lod is [8] (read only
 * for BIAS/EXPLICIT keys, may be NULL otherwise), min_lod is [8]
 * (read only under the MIN_LOD key, may be NULL otherwise), offsets is SoA
 * [3][8] texel offsets (read only under the OFFSETS key, may be NULL
 * otherwise), ms_index is [8] (read only under the FETCH_MS key, may
 * be NULL otherwise), out is SoA [5][8]: rows 0..3 the texel,
 * row 4 the residency code as i32 0/1 (written only under the
 * LP_SAMPLER_RESIDENCY key, for the stex group). The vector length baked into
 * the JIT function is MIN2(lp_native_vector_width / 32, 16) == 8 on
 * the reference host; lp_lgpu_tex_vector_length() exposes it. */
typedef void (*lp_lgpu_sample_fn)(const struct lp_jit_resources *res,
                                  const float *coords,
                                  const float *lod,
                                  const int32_t *offsets,
                                  const int32_t *ms_index,
                                  const float *min_lod,
                                  float *out);

/* Process-lifetime cache, keyed by (memcmp of both static states,
 * sample_key, tex_unit, samp_unit), fixed-size table
 * (LP_LGPU_TEX_CACHE_SIZE entries, a build-time parameter defined
 * in lp_lgpu_tex.c). Refcounted (RFI cut): the returned fn stays
 * alive until lp_lgpu_tex_put_fn_ref() on the token; eviction
 * skips referenced entries, and a build with every slot
 * referenced returns a heap entry its last put destroys. The
 * per-launch tex ctx caches (entry, sampler, key) -> fn across a
 * stamp's tex ops under one held reference, so the hot path
 * takes no global lock. Returns NULL on build failure. */
lp_lgpu_sample_fn
lp_lgpu_tex_get_fn_ref(const struct lp_static_texture_state *tex_state,
                       const struct lp_static_sampler_state *samp_state,
                       unsigned sample_key,
                       unsigned tex_unit, unsigned samp_unit,
                       void **ref_out);
void lp_lgpu_tex_put_fn_ref(void *ref);

unsigned lp_lgpu_tex_vector_length(void);

/* ------------------------------------------------------------------ */
/* Resident descriptor tables (S3; shared FS/CS since the section 9  */
/* CS handle-area amendment, 2026-12-07).                            */
/* ------------------------------------------------------------------ */

/* Per LGPU image entry: the lp_texture_functions of the bindless
 * descriptor the slot resolved to (its state holds the complete
 * classic texture state). Per LGPU sampler entry: the static
 * sampler state (from the screen's sampler matrix) and the dynamic
 * lp_jit_sampler (from the bindless sampler descriptor), both
 * copied. One image entry per mip level of a slot's texture. */
/* Entry capacities (handle-chain admission, 2026-12-24): a
 * dynamic slot publishes its descriptor array's whole run, and
 * descriptor-indexing arrays are frame-sized (4096 elements at
 * the CTS frame resolution, prime-indexed across the array), so
 * the resident tables hold two such runs.  Image entries are
 * 32768 (L5): descriptorset_random storageimghigh/nosampledimg
 * programs carry ~100-166 dynamic storage slots whose runs
 * total past 8192 entries (refused at slot 74 of the call
 * representative) and past 16384 in the vert shape (slot 143,
 * run 92); sampler entries stay 8192 (no measured
 * population reaches it).  The tex ctx and the
 * tables are heap-allocated by the shims at these sizes; a run
 * past capacity still refuses publication (bounded fallback). */
#define LP_LGPU_MAX_IMG_ENTRIES 32768
#define LP_LGPU_MAX_SAMP_ENTRIES 8192

#define LP_LGPU_TEX_IMG_TABLE_BYTES \
   (LP_LGPU_MAX_IMG_ENTRIES * LGPU_IMG_DESC_SIZE)
#define LP_LGPU_TEX_SAMP_TABLE_BYTES \
   (LP_LGPU_MAX_SAMP_ENTRIES * LGPU_SAMP_DESC_SIZE)

#define LP_LGPU_TEX_FN_CACHE 16
struct lp_lgpu_tex_fn_cache_entry {
   uint32_t img_entry;
   uint32_t samp_entry;
   uint32_t gkey;
   lp_lgpu_sample_fn fn;
   void *ref;
   bool valid;
};

struct lp_lgpu_tex_ctx {
   const struct lp_lgpu_program *prog;
   /* Per-launch sample-fn cache (RFI cut), cleared (references
    * released) by lp_lgpu_tex_build_tables() before the entry
    * tables are rebuilt: entry indices name this launch's
    * descriptors only. The ctx is thread-local in every shim. */
   struct lp_lgpu_tex_fn_cache_entry fn_cache[LP_LGPU_TEX_FN_CACHE];
   /* FS sample memo (RFI cut): a uniform-operand read-only
    * sample/fetch group whose (entry, sampler, key, staged
    * operands) repeats within the launch -- the loop-invariant
    * access of a descriptor-indexing loop -- answers from the
    * recorded result instead of re-staging and re-sampling.
    * Texture-cache semantics: cleared by every table build and
    * invalidated by any image store/atomic through this ctx;
    * FS only, where a sampled image cannot be written by the
    * same draw outside the undefined feedback form. */
#define LP_LGPU_TEX_MEMO 64
   struct {
      bool valid;
      uint32_t img_entry;
      uint32_t samp_entry;
      uint32_t gkey;
      uint32_t f3aux;
      uint32_t slots[12];
      uint32_t out[5];
   } memo[LP_LGPU_TEX_MEMO];
   unsigned nr_img_entries;
   unsigned nr_samp_entries;
   /* Previous build's table buffers/extents (RFI cut): the
    * table memsets cover only the extent the previous build
    * wrote -- beyond it the buffer is still zero by induction,
    * so the published contents are identical to a full memset
    * without rewriting megabytes per stamp. A different buffer
    * pointer forces the full memset. */
   const uint8_t *prev_img_table;
   const uint8_t *prev_samp_table;
   unsigned prev_nr_img_entries;
   unsigned prev_nr_samp_entries;
   const struct lp_texture_functions *
      img_entry_funcs[LP_LGPU_MAX_IMG_ENTRIES];
   /* Per-entry dynamic texture state: the descriptor's
    * functions->state.dynamic_state with base patched in from the
    * bindless descriptor itself (llvmpipe_create_texture_handle
    * deliberately NULLs dynamic_state.base; the native JIT sample
    * code loads LP_JIT_TEXTURE_BASE from the descriptor instead —
    * lp_bld_jit_types.c). */
   struct lp_jit_texture img_entry_dyn[LP_LGPU_MAX_IMG_ENTRIES];
   /* Per-entry sample count for tex.samples (SIZE aux = SAMPLES):
    * captured at publish time -- for storage entries from the
    * lp_jit_image num_samples field the 32-byte descriptor does
    * not carry, for texture entries from the MS encoding of the
    * dynamic state (last_level under a level-zero-only view),
    * else 1. */
   uint32_t img_entry_samples[LP_LGPU_MAX_IMG_ENTRIES];
   /* Per-entry sample stride for multisample images (gates item
    * 2, ruled 2026-12-14): the byte distance between consecutive
    * sample planes of the entry's texel backing, published beside
    * the entries like img_entry_samples[] because the 32-byte
    * descriptor does not carry it. The descriptor-addressed paths
    * (tex.store, iatom) add sample_index * stride to the texel
    * address; the fetch path reads the same value from the entry's
    * dynamic state instead. Zero for single-sample entries, where
    * the term is identically zero. */
   uint32_t img_entry_sample_stride[LP_LGPU_MAX_IMG_ENTRIES];
   /* Per-entry sparse storage carriage (gates item 3, ruled
    * 2026-12-14): for a storage entry whose resource is sparse,
    * the residency bitmap pointer llvmpipe keeps for the
    * resource (lp_jit_image.residency -- a live pointer into
    * llvmpipe_resource state; sparse binds update the bitmap
    * in place, and every sparse path reads through it, so the
    * manual storage addressing and the fetch path share one
    * residency source), the page index of the entry's base
    * within the resource allocation, the tile dimensions in
    * texels, and whether the resource is 3D (z tiles; for
    * every other target z is the layer). residency is NULL
    * for dense entries, whose publication and addressing are
    * unchanged. The 32-byte descriptor carries none of this. */
   const uint32_t *img_entry_sparse_residency[LP_LGPU_MAX_IMG_ENTRIES];
   uint32_t img_entry_sparse_base_page[LP_LGPU_MAX_IMG_ENTRIES];
   uint32_t img_entry_sparse_tile[LP_LGPU_MAX_IMG_ENTRIES][3];
   bool img_entry_sparse_3d[LP_LGPU_MAX_IMG_ENTRIES];
   /* Per-entry fetch flag (gates item 5, ruled 2026-12-14): the
    * entry is a subpass input attachment. Its publication is the
    * storage form -- the descriptor lavapipe wrote for the
    * attachment IS a storage-image descriptor -- and the flag
    * records the fetch discipline: only lp_lgpu_tex_fb_fetch
    * reads a fetch entry (the translator emits no tex op against
    * a subpass slot; the texture unit never sees the
    * framebuffer). */
   bool img_entry_is_fetch[LP_LGPU_MAX_IMG_ENTRIES];
   /* Shader-visible texture target per entry (PIPE_TEXTURE_*),
    * published by the table build from the program's tex-slot
    * record (the translator's NIR dimensionality), falling back
    * to the llvmpipe static-state target when the program did
    * not record one. The interpreter's SPR slot-layout
    * derivation reads this, never the view target: see
    * lp_lgpu_tex_slot.shader_target. */
   uint8_t img_entry_shader_target[LP_LGPU_MAX_IMG_ENTRIES];
   struct lp_static_sampler_state
      samp_entry_static[LP_LGPU_MAX_SAMP_ENTRIES];
   struct lp_jit_sampler samp_entry_jit[LP_LGPU_MAX_SAMP_ENTRIES];
   /* Shim-owned texture-functions records for index-keyed image
    * entries (gates item 9): a descriptor entry's
    * img_entry_funcs record belongs to the sampler matrix; an
    * index entry has no matrix record, so the table builder
    * fills one of these per index image slot (all of the slot's
    * level entries point at it) from the variant key's per-unit
    * static texture state and the launch's lp_jit_texture.
    * Only the state fields are populated: the executor reads an
    * entry's static / dynamic state through this record and
    * never its function tables (the JIT size/fetch function
    * pointers are the native bindless machinery's; the LGPU
    * size service answers from the published entry fields, and
    * the sample path JIT-compiles its own function from the
    * static states).  matrix stays NULL -- index publication
    * reads the key's states directly, never the matrix. */
   struct lp_texture_functions
      idx_entry_funcs[LP_LGPU_MAX_TEX_SLOTS];
};

/* Per-unit static states for index-keyed slot publication
 * (gates item 9): the variant key's sampler array -- one
 * lp_sampler_static_state per unit, pairing the static texture
 * state and static sampler state the native JIT compiles
 * against for that unit -- plus the array's extents as the key
 * counts them (nr_sampler_views bounds texture_index,
 * nr_samplers bounds sampler_index).  The FS shim passes the
 * fragment variant key's array, stashed by its prepare hook;
 * a NULL states pointer (CS launches carry no key into the
 * shim) refuses index slots at publication, and the launch
 * falls back to the native path. */
struct lp_lgpu_index_units {
   const struct lp_sampler_static_state *states;
   unsigned nr_views;
   unsigned nr_samplers;
};

/* The draw's live framebuffer outputs, for framebuffer-output
 * slot publication (the load_output family, ruling A,
 * 2026-12-17): one record per render target, assembled by the FS
 * shim from the rasterizer's own launch state.  base is the
 * surface origin -- the mapped memory of the surface's selected
 * layer/view at pixel (0,0) -- behind the stamp color pointers
 * the rasterizer hands the frag func; row_stride and
 * sample_stride are the launch's per-row and per-sample byte
 * strides for that output; width / height are the surface's
 * dimensions; nr_samples and format are the variant key's
 * per-output sample count and format.  base is NULL for an output
 * the draw does not have, and such an output's slot refuses
 * publication.  view_index is the launch's view index: the
 * rasterizer's color pointer already selects that layer/view, so
 * the published entry describes exactly the selected plane (its
 * img_stride is 0 and its depth view_index + 1 -- see
 * lp_lgpu_tex.c).  A compute launch has no framebuffer: the CS
 * shim passes NULL for the whole struct and an fb-output slot
 * refuses publication there. */
struct lp_lgpu_fb_output {
   const uint8_t *base;
   uint32_t row_stride;
   uint32_t sample_stride;
   uint32_t width;
   uint32_t height;
   uint32_t nr_samples;
   enum pipe_format format;
};

struct lp_lgpu_fb_outputs {
   unsigned nr_cbufs;
   uint32_t view_index;
   struct lp_lgpu_fb_output rt[PIPE_MAX_COLOR_BUFS];
};

/* Resolve prog's tex slots against res (the launch's
 * lp_jit_resources): build the resident tables into img_table /
 * samp_table (LP_LGPU_TEX_IMG_TABLE_BYTES /
 * LP_LGPU_TEX_SAMP_TABLE_BYTES bytes each, zeroed by the callee),
 * fill ctx, and publish into the param block at params[]: the
 * table base/size words at table_base_w..+3 and each slot's
 * handle at first_handle_w + slot (slots 0..31) or
 * ext_handle_w + slot - 32 (extended area, section 9 amendment
 * 2026-12-25); dynamic counts likewise at count_base_w /
 * ext_count_w. The tables and every entry's
 * texel backing are registered in the launch's region table (lr);
 * the published table bases and the descriptors' base_va fields
 * are GPU addresses. Returns false on the defensive
 * failures the FS shim has always treated as launch-fatal (a slot's
 * constant buffer is unbound, a descriptor has no functions or no
 * texel base, a sampler slot precedes any image slot, a sampler
 * index is out of the matrix, a region cannot be registered).
 * index_units carries the variant key's per-unit static states for
 * index-keyed slots (gates item 9); it is consulted only by those
 * slots and may be NULL when the launch has no key (CS), in which
 * case an index slot refuses publication like the failures above.
 * fb_outputs carries the draw's live framebuffer outputs for
 * fb-output slots (the load_output family); it is consulted only
 * by those slots and is NULL for compute launches, in which case
 * an fb-output slot refuses publication the same way. */
bool
lp_lgpu_tex_build_tables(const struct lp_lgpu_program *prog,
                         const struct lp_jit_resources *res,
                         const struct lp_lgpu_index_units *index_units,
                         const struct lp_lgpu_fb_outputs *fb_outputs,
                         unsigned table_base_w, unsigned first_handle_w,
                         unsigned count_base_w, unsigned ext_handle_w,
                         unsigned ext_count_w,
                         uint32_t *params, struct lp_lgpu_tex_ctx *ctx,
                         uint8_t *img_table, uint8_t *samp_table,
                         struct lp_lgpu_launch_regions *lr);

/* The interpreter tex callback (tex.sample / .lod / .bias /
 * .gather / .fetch / .load / .store / .size / .levels, the stex
 * group's sparse forms, and the iatom group's image atomic RMWs,
 * dispatched on op->group),
 * installed by both shims with a struct lp_lgpu_tex_ctx as the
 * opaque. */
bool lp_lgpu_tex_op(void *opaque, struct lp_lgpu_warp_state *w,
                    const struct lp_lgpu_tex_op *op);

/* The fbfetch service (gates item 5): the interpreter's fb_fetch
 * callback body, installed by the FS shim (the only stage with a
 * framebuffer). Reads each participating lane's own texel of the
 * input attachment the op's selector handle names, at the
 * fragment position the shim's launch state carries (pix_x /
 * pix_y per lane, view_index as the attachment layer) plus the
 * op's per-lane sample index, and installs the four texel words
 * at the op's group base. Format conversion follows the
 * attachment format through the util_format family the color
 * paths use. Returns false on a bad selector (not a published
 * fetch entry) or an untranslatable base, faulting the warp. */
bool lp_lgpu_tex_fb_fetch(struct lp_lgpu_tex_ctx *ctx,
                          struct lp_lgpu_warp_state *w,
                          const struct lp_lgpu_fb_fetch_op *op,
                          const uint32_t *pix_x, const uint32_t *pix_y,
                          uint32_t view_index);

#endif
