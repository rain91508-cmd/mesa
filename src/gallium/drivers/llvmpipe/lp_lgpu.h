/*
 * lp_lgpu.h — LGPU_SIM interception hooks for llvmpipe / draw
 * (Mesa LGPU sim plan, milestone S1).
 *
 * When the LGPU_SIM environment variable is set, the fragment and
 * vertex JIT function pointers of supported variants are replaced by
 * the Xlgpu interpreter shims in lp_lgpu_fs.c / lp_lgpu_vs.c. The
 * native path is untouched when the variable is unset.
 */

#ifndef LP_LGPU_H
#define LP_LGPU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lp_lgpu_interp.h" /* struct lp_lgpu_region */

struct draw_context;
struct draw_llvm_variant_key;
struct draw_vs_jit_context;
struct draw_vertex_buffer;
struct lp_fragment_shader_variant_key;
struct lp_jit_context;
struct lp_jit_cs_context;
struct lp_jit_cs_thread_data;
struct lp_jit_resources;
struct lp_jit_thread_data;
struct pipe_framebuffer_state;
struct pipe_vertex_buffer;
struct vertex_header;

/* True when LGPU_SIM is set in the environment (read once, cached). */
bool lp_lgpu_sim_enabled(void);

/* Fragment side (lp_lgpu_fs.c). */
bool lp_lgpu_fs_variant_supported(const struct lp_fragment_shader_variant_key *key);
void lp_lgpu_fs_variant_acct_declined(const struct lp_fragment_shader_variant_key *key);

/* Rasterizer call-site hook: hands the current variant's translated
 * program (struct lp_lgpu_program, lp_lgpu_nir.h) to the FS shim on
 * the rasterizer thread, immediately before the JIT pointer runs.
 * The variant key rides along: the shim resolves the variant's
 * sample state (coverage count, sample positions) from it.  The
 * scene's framebuffer state rides along too (the load_output
 * family, 2026-12-17): the shim resolves the launch's surface
 * dimensions from it when it publishes framebuffer-output fetch
 * entries from the frag func's live tile pointers. */
void lp_lgpu_fs_prepare(const void *prog,
                        const struct lp_fragment_shader_variant_key *key,
                        const struct pipe_framebuffer_state *fb);

void lp_lgpu_frag_func(const struct lp_jit_context *context,
                       const struct lp_jit_resources *res,
                       uint32_t x, uint32_t y, uint32_t facing,
                       const void *a0, const void *dadx, const void *dady,
                       uint8_t **color, uint8_t *depth,
                       uint64_t mask0, uint64_t mask1,
                       struct lp_jit_thread_data *thread_data,
                       unsigned *stride, unsigned depth_stride,
                       unsigned *color_sample_stride,
                       unsigned depth_sample_stride);

/* Vertex side (lp_lgpu_vs.c). NOTE: these are declared here for the
 * llvmpipe-side translation units; the draw-module call sites in
 * auxiliary/draw declare them locally because libgallium cannot
 * include llvmpipe driver headers. */
bool lp_lgpu_vs_variant_supported(const struct draw_llvm_variant_key *key);

/* Call-site hook (draw_pt_fetch_shade_pipeline_llvm.c): the draw JIT
 * context carries no vertex-element layout, so the shim's layout is
 * stashed here (thread-local) immediately before jit_func runs. */
void lp_lgpu_vs_prepare(struct draw_context *draw,
                        const struct draw_llvm_variant_key *key,
                        const void *prog);

bool lp_lgpu_vs_jit_func(struct draw_vs_jit_context *context,
                         const struct lp_jit_resources *resources,
                         struct vertex_header *io,
                         const struct draw_vertex_buffer *vbuffers,
                         unsigned count, unsigned start, unsigned stride,
                         struct pipe_vertex_buffer *vertex_buffers,
                         unsigned instance_id, unsigned vertex_id_offset,
                         unsigned start_instance,
                         const unsigned *fetch_elts,
                         unsigned draw_id, unsigned view_id);

/* Compute side (lp_lgpu_cs.c, S4). Called from cs_exec_fn instead
 * of the variant's JIT function when the variant carries a
 * translated program; the argument list mirrors lp_jit_cs_func
 * with the program prepended. Returns false when the launch is
 * refused (the program's tex tables cannot be published for these
 * resources, or the shim could not allocate its state): the
 * caller then runs the workgroup through the native JIT
 * function. */
/* ------------------------------------------------------------------ */
/* GPU address-space registry (ISA spec section 6; Landing 1).       */
/*                                                                   */
/* One 32-bit GPU address space backs every shader-visible object.   */
/* The registry (lp_lgpu.c) owns GPU address assignment: a host      */
/* range registered once keeps its GPU base for the process life,    */
/* so addresses the driver itself publishes (param blocks, BDA       */
/* returns, descriptor shadows) stay valid across launches. The      */
/* shims snapshot the regions a launch can touch into the warp       */
/* state's region table through the launch builder below.            */
/* ------------------------------------------------------------------ */

/* Assign-or-return the GPU address of a host range (subrange-aware:
 * a host pointer inside a registered range yields that range's GPU
 * base plus the offset). Returns 0 when the space is exhausted or
 * host is NULL. size may be 0 to resolve an existing registration
 * without extending it. */
uint32_t lp_lgpu_gpu_addr_for(const void *host, size_t size);

/* Reverse lookup: the host pointer for a GPU address inside a
 * registered range, or NULL. Used where driver code must turn an
 * app-supplied device address back into memory (lvp BDA paths). */
void *lp_lgpu_host_addr_for(uint32_t gpu_addr);

/* Note an lvp buffer allocation's mapped range with its exact size,
 * so later registrations of the same range (and AS handles that
 * name it) resolve to the exact region. Called from lvp at buffer
 * memory binding; a no-op cost when the sim is off is one call. */
void lp_lgpu_note_buffer(const void *map, size_t size);

/* Descriptor-set bookkeeping for the shadow machinery: lvp notes a
 * set's memory at allocation, notes every buffer descriptor it
 * writes into the set (byte offset of the lp_jit_buffer slot, the
 * data range it points at), and forgets the set when its memory is
 * recycled. The shims ask for the set's shadow (below) instead of
 * publishing the set memory itself: the shadow is a private copy
 * whose buffer-descriptor base fields hold GPU addresses, so a
 * shader reading a descriptor through the published constant-buffer
 * base sees GPU addresses while the native path keeps reading the
 * original set memory untouched. */
void lp_lgpu_note_desc_set(const void *base, size_t size);
void lp_lgpu_note_desc_buffer(const void *set_base, size_t byte_off,
                              const void *data, size_t size);
void lp_lgpu_forget_desc_set(const void *base);

/** One buffer-descriptor note for lp_lgpu_note_desc_buffers(). */
struct lp_lgpu_desc_note {
   uint32_t slot_off;
   const void *data;
   uint32_t size;
};

/* Note a whole array of one set's buffer descriptors in a single
 * locked pass. The per-slot lp_lgpu_note_desc_buffer() in a loop
 * is quadratic on many-descriptor sets (its note search is linear
 * per slot). Input order does not matter; on duplicate slot
 * offsets the last entry wins. */
void lp_lgpu_note_desc_buffers(const void *set_base,
                               const struct lp_lgpu_desc_note *notes,
                               unsigned n_notes);

/* Pointer-struct notes: a driver-built struct whose fields hold
 * host pointers the native path dereferences directly (the
 * trace-rays command struct lvp builds for its internal dispatch:
 * lvp resolves its SBT addresses to host form because the native
 * JIT reads them raw). lvp notes the struct's base, exact size and
 * the byte offsets of its address fields for the duration of the
 * dispatch; when a shim publishes a buffer whose (base, size)
 * matches a note, it publishes a translated copy whose noted
 * fields hold registry GPU addresses instead -- the same
 * copy-and-translate pattern as lp_lgpu_launch_add_heap for the
 * CB1 descriptor heap -- while the original stays in host form,
 * so a launch the shim refuses still runs natively on valid
 * pointers. */
#define LP_LGPU_PTR_STRUCT_MAX_OFFSETS 8
struct lp_lgpu_ptr_struct_note {
   const void *base;
   size_t size;
   unsigned n_offsets;
   uint32_t offsets[LP_LGPU_PTR_STRUCT_MAX_OFFSETS];
};
void lp_lgpu_note_ptr_struct(const void *base, size_t size,
                             const uint32_t *offsets, unsigned n_offsets);
void lp_lgpu_forget_ptr_struct(const void *base);
bool lp_lgpu_ptr_struct_note_for(const void *base, size_t size,
                                 struct lp_lgpu_ptr_struct_note *out);

/* Per-launch region-table builder. The struct lives in thread-local
 * storage inside lp_lgpu.c; lp_lgpu_launch_begin() resets and
 * returns it. A shim fills it for one launch and points every warp
 * state of the launch at launch->e / launch->n. */
#define LP_LGPU_LAUNCH_MAX_REGIONS 65536
struct lp_lgpu_launch_regions {
   struct lp_lgpu_region e[LP_LGPU_LAUNCH_MAX_REGIONS];
   unsigned n;
   bool overflow; /**< a region did not fit; the launch must refuse */
};
struct lp_lgpu_launch_regions *lp_lgpu_launch_begin(void);

/* Register a host range and append its registry region (the full
 * registered extent) to the launch table, deduplicated by GPU base.
 * Returns the GPU address of host, or 0 on failure (unregistrable
 * range or table overflow; launch->overflow is set). */
uint32_t lp_lgpu_launch_add(struct lp_lgpu_launch_regions *lr,
                            const void *host, size_t size);

/* If host is the base of a noted descriptor set, build (or reuse)
 * its shadow, append the shadow's region and every descriptor
 * target's region to the launch table, and return the shadow's GPU
 * address. Returns 0 when host is not a noted set base (the caller
 * then publishes the range itself) or on failure (overflow set). */
uint32_t lp_lgpu_launch_add_desc_set(struct lp_lgpu_launch_regions *lr,
                                     const void *host, size_t size);

/* The GPU address of a host pointer that an existing registry
 * entry already covers, or 0 when no entry covers it. Never
 * registers (unlike lp_lgpu_gpu_addr_for). */
uint32_t lp_lgpu_gpu_addr_of(const void *host);

/* Publish a translated copy of a descriptor heap (an array of
 * 16-byte lp_jit_buffer records whose field 0 is a host data
 * pointer -- llvmpipe's CS CB1). Each record whose field 0
 * resolves through the registry is rewritten to the GPU address
 * in the copy; the copy is registered and appended like
 * lp_lgpu_launch_add. *out_copy receives the copy (the caller
 * frees it once the launch completes; the registration stays).
 * Returns 0 on failure (out_copy NULL then). */
uint32_t lp_lgpu_launch_add_heap(struct lp_lgpu_launch_regions *lr,
                                 const void *host, size_t size,
                                 void **out_copy);

/* Replace the launch table with a snapshot of the whole registry.
 * The GPU address space is flat and global: a shader may
 * dereference any address it is handed as a value (a BDA stored
 * in a buffer, a pointer field inside an args struct), not just
 * the bases its own descriptors publish, so the warp's region
 * table must cover every registered object, not only this
 * launch's. Call after the launch's own publishes (which register
 * the launch-local ranges) and before the warps run. Sets
 * overflow (launch must refuse) when the registry outgrows the
 * table. */
void lp_lgpu_launch_add_all(struct lp_lgpu_launch_regions *lr);

bool lp_lgpu_cs_func(const void *prog,
                     const struct lp_jit_cs_context *context,
                     const struct lp_jit_resources *resources,
                     uint32_t x, uint32_t y, uint32_t z,
                     uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                     uint32_t grid_size_x, uint32_t grid_size_y,
                     uint32_t grid_size_z,
                     uint32_t work_dim, uint32_t draw_id,
                     struct vertex_header *io,
                     struct lp_jit_cs_thread_data *thread_data);

#endif
