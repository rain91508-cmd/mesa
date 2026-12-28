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
struct draw_tes_llvm_variant_key;
struct draw_tcs_llvm_variant_key;
struct nir_shader;
struct tgsi_shader_info;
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

void lp_lgpu_frag_func_whole(const struct lp_jit_context *context,
                       const struct lp_jit_resources *res,
                       uint32_t x, uint32_t y, uint32_t facing,
                       const void *a0, const void *dadx, const void *dady,
                       uint8_t **color, uint8_t *depth,
                       uint64_t mask0, uint64_t mask1,
                       struct lp_jit_thread_data *thread_data,
                       unsigned *stride, unsigned depth_stride,
                       unsigned *color_sample_stride,
                       unsigned depth_sample_stride);

void lp_lgpu_frag_func_edge(const struct lp_jit_context *context,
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
bool lp_lgpu_vs_variant_supported(const struct draw_llvm_variant_key *key,
                                  const struct nir_shader *nir,
                                  const struct tgsi_shader_info *info);

/* Install-site hook (draw_llvm.c): retain the variant's native
 * JIT vertex function in the translated program before the
 * shim overwrites jit_func, so a publish refusal in the shim
 * falls back to native for the batch instead of clipping it. */
void lp_lgpu_vs_set_native_jit(void *prog, void *native_jit);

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

/* ------------------------------------------------------------------ */
/* Stage execution common + TES/TCS/GS side (lp_lgpu_stages.c, stage        */
/* execution landing 1, diag-stages.md sections 1-2). The common     */
/* pieces are the draw-stage shim machinery TES shares with VS:     */
/* param publication from lp_jit_resources, the per-lane stack       */
/* arena, publish-decline accounting, native-fallback safety, and    */
/* the gate-refusal census. A gate refusal is not a decline: the     */
/* variant keeps its native JIT and the refusal is censused on its   */
/* own line (LGPU-GATE stage=<s> reason=<r>, emitted when LGPU_ACCT  */
/* is set) so the CTS harness's decline accounting never counts it,  */
/* while the refused population stays exactly measurable.            */
/* ------------------------------------------------------------------ */

struct lp_lgpu_program;
struct lp_lgpu_launch_regions;
struct lp_lgpu_tex_ctx;

/* Param-block word bases for one stage's 484-word layout (isa
 * PARAM_<stage>_*; FS keeps its own map and its own publisher). */
struct lp_lgpu_stage_param_words {
   unsigned ssbo_base_w;
   unsigned ssbo_size_w;
   unsigned const_base_w;
   unsigned const_size_w;
   unsigned img_table_base_w;
   unsigned first_handle_w;
   unsigned first_count_w;
   unsigned ext_handle_w;
   unsigned ext_count_w;
};

/* Launch-owned publication state: copies the caller frees after
 * the warp(s) run, and the tex tables/context the warp state
 * points at while running. */
struct lp_lgpu_stage_publish {
   void *heap_copy;
   void *rt_copy;
   uint8_t *img_table;
   uint8_t *samp_table;
   struct lp_lgpu_tex_ctx *tex_ctx;
};

/* Publish SSBO/const bases+sizes and (when the program uses
 * textures) the resident descriptor tables + handles into
 * params[] at the stage's words, registering every backing
 * region in lr. Returns false on a publish refusal (refused
 * descriptor set, unpublishable ptr-struct, tex-table refusal,
 * region exhaustion): the caller accounts a publish decline and
 * falls back; no descriptor is ever fabricated and no host
 * pointer is published. params must be zeroed by the caller at
 * the stage's word count (TES appends its tess-level tail). */
bool lp_lgpu_stage_publish_params(const struct lp_lgpu_program *prog,
                                  const struct lp_jit_resources *resources,
                                  uint32_t *params,
                                  const struct lp_lgpu_stage_param_words *words,
                                  struct lp_lgpu_launch_regions *lr,
                                  const char *stage_name,
                                  struct lp_lgpu_stage_publish *pub);

/* Per-lane stack arena for `lanes` lanes (one warp for most
 * stages; GS provisions only its 4 primitive lanes, so its
 * larger frame cap stays cheap), retained at its high-water
 * mark; replaced arenas are retired, never freed (their GPU
 * region stays registered for the process life). */
uint8_t *lp_lgpu_stage_stack_arena(size_t stack_per_lane,
                                   size_t floor_per_lane,
                                   unsigned lanes);

/* Account a publish decline once per program (LGPU-ACCT line). */
void lp_lgpu_stage_publish_declined(struct lp_lgpu_program *prog,
                                    const char *stage_name);

/* Native fallback is safe only when the program does not
 * dereference app-supplied GPU-form device addresses and does
 * not use ray queries (defect-8 gate); otherwise the shim must
 * produce zero output instead of running the native JIT. */
bool lp_lgpu_stage_native_fallback_safe(const struct lp_lgpu_program *prog);

/* Retain the variant's native JIT function in the program
 * (draw-stage install sites). */
void lp_lgpu_program_set_native_jit(void *prog, void *native_jit);

/* Census one gate refusal (LGPU-GATE line, LGPU_ACCT-gated). */
void lp_lgpu_gate_refused(const char *stage_name, const char *reason);

/* TES side: install gate + facts + jit func. The gate mirrors
 * the translator subset exactly (slot cap, IO forms, subgroup /
 * derivative / shared / ray-query / demote shapes, dynamic IO
 * offsets); every refusal is censused and the variant keeps its
 * native JIT. extra_outputs is draw's extra_shader_outputs.num
 * for the TES stage. prim_mode is the MESA_PRIM_* tessellation
 * domain the variant was generated for. */
bool lp_lgpu_tes_variant_supported(const struct draw_tes_llvm_variant_key *key,
                                   const struct nir_shader *nir,
                                   const struct tgsi_shader_info *info,
                                   unsigned extra_outputs);
void lp_lgpu_tes_set_install_facts(void *prog,
                                   const struct draw_tes_llvm_variant_key *key,
                                   const struct nir_shader *nir,
                                   const struct tgsi_shader_info *info,
                                   unsigned extra_outputs,
                                   unsigned prim_mode);
/* Call-site hook (draw_tess.c): the TES jit_func signature
 * carries no program, so the variant's translated program is
 * stashed here (thread-local) immediately before jit_func runs,
 * the VS prepare pattern. */
void lp_lgpu_tes_prepare(const void *prog);
int lp_lgpu_tes_jit_func(const struct lp_jit_resources *resources,
                         float inputs[32][80][4],
                         struct vertex_header *io,
                         unsigned prim_id,
                         unsigned num_tess_coord,
                         const float *tess_coord_x,
                         const float *tess_coord_y,
                         const float *tess_outer,
                         const float *tess_inner,
                         unsigned patch_vertices_in,
                         unsigned view_id);

/* TCS side (stage execution landing 2): install gate + facts
 * + jit func, mirroring the TES side. The gate mirrors the
 * translator subset (slot caps against the native input array
 * width, IO forms, subgroup / derivative / ray-query / demote
 * shapes, unserved system values); compact IO and dynamic IO
 * offsets are admitted (channel-linear patch addressing).
 * vertices_out is the shader's patch output vertex count
 * (draw_tess_ctrl_shader.vertices_out). */
bool lp_lgpu_tcs_variant_supported(const struct nir_shader *nir,
                                   const struct tgsi_shader_info *info,
                                   unsigned vertices_out);
void lp_lgpu_tcs_set_install_facts(void *prog,
                                   const struct nir_shader *nir,
                                   const struct tgsi_shader_info *info,
                                   unsigned vertices_out);
/* Call-site hook (draw_tess.c): stash the variant's translated
 * program (thread-local) immediately before jit_func runs, the
 * TES prepare pattern. */
void lp_lgpu_tcs_prepare(const void *prog);
int lp_lgpu_tcs_jit_func(const struct lp_jit_resources *resources,
                         float inputs[32][48][4],
                         float outputs[32][80][4],
                         unsigned prim_id,
                         unsigned patch_vertices_in,
                         unsigned view_id);

/* GS side (stage execution landing 3): install gate + facts
 * + jit func, mirroring the TES/TCS sides. The gate mirrors
 * the translator subset (slot caps, IO forms, subgroup /
 * derivative / ray-query / demote shapes, unserved system
 * values, output-vertex/stream/vector-length caps); compact
 * IO, dynamic IO offsets, multiple streams, instancing
 * (invocation count) and clip/cull-distance / layer /
 * viewport-index output slots are admitted as record data.
 * The scalar facts come from the draw geometry shader and
 * the variant key at install (draw_llvm.c). */
struct draw_gs_llvm_variant_key;
struct draw_gs_jit_context;
bool lp_lgpu_gs_variant_supported(const struct draw_gs_llvm_variant_key *key,
                                  const struct nir_shader *nir,
                                  const struct tgsi_shader_info *info,
                                  unsigned max_output_vertices,
                                  unsigned num_vertex_streams,
                                  unsigned vector_length);
void lp_lgpu_gs_set_install_facts(void *prog,
                                  const struct draw_gs_llvm_variant_key *key,
                                  const struct nir_shader *nir,
                                  const struct tgsi_shader_info *info,
                                  unsigned primitive_boundary,
                                  unsigned max_output_vertices,
                                  unsigned num_vertex_streams);
/* Call-site hook (draw_gs.c): stash the variant's translated
 * program (thread-local) immediately before jit_func runs, the
 * TES/TCS prepare pattern. */
void lp_lgpu_gs_prepare(const void *prog);
int lp_lgpu_gs_jit_func(struct draw_gs_jit_context *context,
                        const struct lp_jit_resources *resources,
                        float inputs[6][80][4][4],
                        struct vertex_header **output,
                        unsigned num_prims,
                        unsigned instance_id,
                        int *prim_ids,
                        unsigned invocation_id,
                        unsigned view_id);

/* Mesh side (stage execution landing 4): install gate + facts
 * in lp_lgpu_stages.c, mirroring the GS side; execution reuses
 * the compute shim below (lp_lgpu_cs_func runs a mesh program
 * as a workgroup and converts its output array into the native
 * io layout). The gate mirrors the translator subset (slot
 * cap, IO forms, output-count/payload caps, derivative /
 * ray-query / demote shapes, unserved system values); compact
 * IO, dynamic IO offsets, per-vertex/per-primitive outputs,
 * primitive indices/cull, clip/cull-distance / layer /
 * viewport-index slots, shared/barrier/subgroup (workgroup
 * stage, as CS) and task-payload reads are admitted. */
bool lp_lgpu_mesh_variant_supported(const struct nir_shader *nir);
void lp_lgpu_mesh_set_install_facts(void *prog,
                                    const struct nir_shader *nir);

/* Task side (stage execution landing 5): install gate + facts
 * in lp_lgpu_stages.c, mirroring the mesh side; execution
 * reuses the compute shim below (lp_lgpu_cs_func runs a task
 * program as a workgroup over the payload record: payload
 * load/store/atomic at record +12, launch_mesh_workgroups as
 * lane-0-predicated grid stores to record words 0..2, which
 * the host reads back to size the mesh grid). The gate mirrors
 * the translator subset (payload/shared caps, no shader IO,
 * derivative / ray-query / demote shapes, unserved system
 * values, mesh/GS stage intrinsics); shared/barrier/subgroup
 * (workgroup stage, as CS) and payload/launch are admitted. */
bool lp_lgpu_task_variant_supported(const struct nir_shader *nir);
void lp_lgpu_task_set_install_facts(void *prog,
                                    const struct nir_shader *nir);

/* Compute side (lp_lgpu_cs.c, S4; mesh workgroups since stage
 * execution landing 4, task since landing 5). Called from
 * cs_exec_fn instead of the variant's JIT function when the variant carries a
 * translated program; the argument list mirrors lp_jit_cs_func
 * with the program prepended. Returns false when the launch is
 * refused (the program's tex tables cannot be published for these
 * resources, or the shim could not allocate its state): the
 * caller then runs the workgroup through the native JIT
 * function. For a mesh/task program the refusal is
 * defect-8-gated inside the shim: native only when the
 * program does not dereference app GPU-form addresses, else
 * zero output counts (mesh) / zero launch grid (task) and
 * true (the accounted refusal), never native. */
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
/* Mark a descriptor-set base as refused for publication: the set
 * exists at this base but its contents must not reach a translated
 * shader (a descriptor-buffer set whose layout carries a mutable
 * binding, whose extent is not backed, or the like). The shims'
 * shadow lookup then reports a refusal -- an accounted publish
 * decline to native fallback -- instead of a miss, so no caller
 * falls through to publishing the raw app memory (whose buffer
 * slots hold host pointers) or heap-scanning it. A later
 * authoritative lp_lgpu_note_desc_set at the same base clears the
 * refusal. */
void lp_lgpu_refuse_desc_set(const void *base, size_t size);
/* Bytes from host to the end of the longest registered range
 * containing it, or 0 when no registered range contains host.
 * Used to check that a descriptor-buffer set's layout extent is
 * backed by the allocation its address names. */
size_t lp_lgpu_registered_range_remaining(const void *host);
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

/* Image/sampler binding extents (handle-chain admission,
 * 2026-12-24): a dynamically-indexed descriptor array's exact
 * element count is a property of the bound set's layout, not of
 * the shader (runtime-sized arrays, several array bindings, and
 * the RT dispatcher carry no usable declared size). lvp notes
 * every image/sampler binding's extent in the same authoritative
 * re-note that notes buffer slots, keyed by each element's
 * effective type for mutable bindings, so a type switch drops a
 * stale extent exactly as it drops a stale buffer note. The tex
 * table builder resolves a dynamic slot's count against the
 * extent at launch; no extent, a kind/stride mismatch, or a
 * planar binding refuses publication (bounded fallback), never a
 * guessed count. */
enum lp_lgpu_desc_extent_kind {
   LP_LGPU_EXTENT_SAMPLED = 0,  /* sampled image / uniform texel */
   LP_LGPU_EXTENT_STORAGE,      /* storage image/texel, input att. */
   LP_LGPU_EXTENT_SAMPLER,      /* sampler */
   LP_LGPU_EXTENT_COMBINED,     /* combined image sampler */
};
struct lp_lgpu_desc_extent {
   uint32_t offset;   /**< binding byte offset in the set */
   uint32_t count;    /**< array elements */
   uint32_t stride;   /**< per-element byte stride */
   uint32_t bind_end; /**< binding end byte offset: the guard
                       * bound spans the whole binding, including
                       * trailing other-kind elements past the
                       * last same-kind run (L5) */
   uint32_t binding;  /**< layout binding index: same-kind run
                       * extents of one (mutable) binding cluster
                       * across other-kind gaps, whose positions
                       * publish the null entry (L5) */
   uint8_t kind;      /**< enum lp_lgpu_desc_extent_kind */
   uint8_t planes;    /**< max plane count; >1 never resolves */
};
void lp_lgpu_note_desc_extents(const void *set_base,
                               const struct lp_lgpu_desc_extent *extents,
                               unsigned n_extents);
/* Resolve a dynamic tex slot's run against the bound set's
 * noted extents.  The chain constant K (offset, signed) need not
 * be a binding start: the index expression carries a constant,
 * so K can sit before or inside the binding the accesses land
 * in, and K alone cannot distinguish an exact match on one
 * binding from a shifted match on the next same-kind binding.
 * The address arithmetic is the truth, so the run publishes
 * every descriptor position K + idx*stride across the contiguous
 * cluster of kind/stride-compatible extents reachable from K:
 * count_out is the guard bound (positions from K to the cluster
 * end), bias_out the dummy positions before the first extent,
 * and valid_out[pos] marks positions inside a compatible extent
 * (gap positions publish the null entry).  Returns false when
 * no compatible extent is reachable from K. */
bool lp_lgpu_desc_extent_for(const void *set_base, uint32_t offset,
                             uint32_t stride, bool is_image,
                             bool is_storage, bool wide,
                             uint32_t *count_out,
                             uint32_t *bias_out,
                             uint8_t *valid_out, uint32_t valid_cap);

/* True when base is a noted descriptor set (descriptor_heap
 * admission): the tex table builder must not reinterpret a noted
 * set's bytes as a descriptor heap when no binding extent matches
 * a dynamic slot; only an un-noted heap constant buffer resolves
 * its dynamic count from the heap extent. */
bool lp_lgpu_desc_set_noted(const void *base);

/* Texture-functions registry (descriptor_heap admission): every
 * lp_texture_functions record llvmpipe registers is noted here by
 * pointer, and forgotten when its sampler matrix is destroyed.
 * A descriptor-heap dynamic run publishes every stride position
 * in the heap as a descriptor of the slot's kind, so a position
 * holding another kind's bytes (or a gap) carries a functions
 * field that is not a functions record at all; the builder
 * validates the field by pointer membership in this registry --
 * never by dereferencing it -- and publishes the null entry for
 * a position that fails. */
void lp_lgpu_note_texture_functions(const void *functions);
void lp_lgpu_forget_texture_functions(const void *functions);
bool lp_lgpu_texture_functions_known(const void *functions);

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
 * state of the launch at launch->e / launch->n. Publishes append
 * to the embedded append table (bounded by
 * LP_LGPU_LAUNCH_MAX_REGIONS appends per launch);
 * lp_lgpu_launch_add_all then points e/n at the registry's
 * address-stable region mirror by reference, so the warp table
 * covers the whole registry with no per-launch copy and no cap
 * on registry size. */
#define LP_LGPU_LAUNCH_MAX_REGIONS 65536
struct lp_lgpu_launch_regions {
   struct lp_lgpu_region append[LP_LGPU_LAUNCH_MAX_REGIONS];
   struct lp_lgpu_region *e; /**< current table: append, then mirror */
   unsigned n;               /**< entries in e */
   unsigned append_n;        /**< entries appended this launch */
   bool overflow; /**< a region did not fit; the launch must refuse */
};
struct lp_lgpu_launch_regions *lp_lgpu_launch_begin(void);

/* Register a host range and append its registry region (the full
 * registered extent) to the launch table, deduplicated by GPU base.
 * Returns the GPU address of host, or 0 on failure (unregistrable
 * range or table overflow; launch->overflow is set). */
uint32_t lp_lgpu_launch_add(struct lp_lgpu_launch_regions *lr,
                            const void *host, size_t size);

/* Publish a constant-buffer range for one launch. A range an
 * existing registry entry already covers publishes through
 * lp_lgpu_launch_add (stable address, no registry growth). A
 * fresh small range (push-constant slices and driver args
 * structs, whose host address advances through an upload
 * allocation per dispatch) is instead copied into a reused
 * per-thread arena registered once, so per-dispatch slices
 * consume no permanent registry entry: registering each fresh
 * slice grew the append-only registry by ~1 entry per launch
 * until the launch region table overflowed permanently for
 * the process (diverged-79: DGC many_sequences_131072 and the
 * AS-build leaf dispatches poisoned every later launch in the
 * chunk). Constants are read-only to the shader and the copy
 * is launch-local (the arena bump resets at
 * lp_lgpu_launch_begin, launches are synchronous in the
 * shims); descriptor-set shadows and the CB1 heap copy claim
 * their ranges before this path and never reach it. The
 * residual hazard is address escape: a CB base GPU address a
 * shader stores and a later launch dereferences names the
 * reused arena, not the original slice -- the same aliasing
 * class the registry documents for host reuse, and the
 * original slice is itself upload staging with no lifetime
 * past the submit. Larger fresh ranges keep registering the
 * host range (stable buffer-backed ranges dedupe by
 * containment). Returns the GPU address of the published
 * bytes, or 0 on failure (overflow set when the table is
 * full). */
uint32_t lp_lgpu_launch_add_const(struct lp_lgpu_launch_regions *lr,
                                  const void *host, size_t size);

/* If host is the base of a noted descriptor set, build (or reuse)
 * its shadow, append the shadow's region and every descriptor
 * target's region to the launch table, and return the shadow's GPU
 * address. Returns 0 when host is not a noted set base (the caller
 * then publishes the range itself) or on failure (overflow set).
 * When the set at host is noted as refused (lp_lgpu_refuse_desc_set)
 * or its extent cannot be published, returns 0 with *refused set:
 * the caller must refuse the launch (accounted publish decline),
 * never publish the range itself. refused may be NULL only where
 * the caller already refuses on any 0. */
uint32_t lp_lgpu_launch_add_desc_set(struct lp_lgpu_launch_regions *lr,
                                     const void *host, size_t size,
                                     bool *refused);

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
 * Returns 0 on failure (out_copy NULL then), including an extent
 * that cannot be a descriptor heap: zero, not a multiple of the
 * 16-byte record, or larger than the GPU address space (a bogus
 * UINT32_MAX extent from an un-noted descriptor-buffer set bound
 * at CB1 must refuse publication, never memcpy gigabytes). */
uint32_t lp_lgpu_launch_add_heap(struct lp_lgpu_launch_regions *lr,
                                 const void *host, size_t size,
                                 void **out_copy);

/* Point the launch table at the whole registry, by reference.
 * The GPU address space is flat and global: a shader may
 * dereference any address it is handed as a value (a BDA stored
 * in a buffer, a pointer field inside an args struct), not just
 * the bases its own descriptors publish, so the warp's region
 * table must cover every registered object, not only this
 * launch's. Call after the launch's own publishes (which register
 * the launch-local ranges) and before the warps run. The mirror
 * is address-stable and entries are immutable once published
 * (the tail entry's size only grows), so this is O(1) at any
 * registry size; the previous copy snapshot was quadratic in
 * launches x registry size and overflowed permanently past
 * 65536 entries (diverged-79). Overflow is set only when the
 * mirror could not be reserved and the registry outgrows the
 * append table. */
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
