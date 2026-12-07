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
#include <stdint.h>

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
struct pipe_vertex_buffer;
struct vertex_header;

/* True when LGPU_SIM is set in the environment (read once, cached). */
bool lp_lgpu_sim_enabled(void);

/* Fragment side (lp_lgpu_fs.c). */
bool lp_lgpu_fs_variant_supported(const struct lp_fragment_shader_variant_key *key);

/* Rasterizer call-site hook: hands the current variant's translated
 * program (struct lp_lgpu_program, lp_lgpu_nir.h) to the FS shim on
 * the rasterizer thread, immediately before the JIT pointer runs. */
void lp_lgpu_fs_prepare(const void *prog);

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
