/*
 * lp_lgpu_cs.c — LGPU compute-shader shim (Mesa LGPU sim plan, S4).
 *
 * Called from cs_exec_fn (lp_state_cs.c) instead of the variant's
 * JIT function when the variant carries a translated Xlgpu program.
 * Runs the program workgroup by workgroup on the warp interpreter
 * under the ISA spec section 9 CS launch ABI:
 *
 *   - a0 = param block (SW contract, isa/lgpu_isa.py PARAM_CS_*):
 *     words [0,32) hold the SSBO base VAs by binding and words
 *     [32,48) the constant-buffer base VAs by binding, published
 *     from lp_jit_resources as GPU addresses in the section 6
 *     space (descriptor-set constant buffers publish their
 *     shadow; the launch's region table, built alongside, backs
 *     every published address);
 *     words [48,84) are the handle area appended by the 2026-12-07
 *     section 9 amendment — resident descriptor tables at [48,52)
 *     and tex-slot handles at [52,84) — published by the builder
 *     shared with the FS shim (lp_lgpu_tex_build_tables) whenever
 *     the program uses textures, with lp_lgpu_tex_op as the warps'
 *     tex callback;
 *   - a1 = the workgroup's linear ID within the grid;
 *   - sp = per-lane stack top (thread-local stacks, as in the FS
 *     shim);
 *   - CSRs carry tid / wgid / wgsize / gridsize / warpid / laneid /
 *     slmsize per the spec section 4 map.
 *
 * Mesh workgroups (stage execution landing 4) run through the
 * same machinery with the mesh launch ABI (ISA spec section 9):
 * a0 = param block (the 484-word MESH alias block, layout-equal
 * to CS), a1 = workgroup linear ID, a2 = output array
 * [rows][declared_slots][4] f32 zero-initialized per workgroup,
 * a3 = state record (lp_lgpu_nir.h: set counts, payload record
 * GPU address/size, maxima), sp per lane, stage CSR = MESH,
 * draw id served through DRAWID. The payload record is the one
 * the native task stage wrote (thread_data->payload, grid xyz
 * + payload data at +12; the empty payload when no task stage
 * is bound), registered at its exact extent -- the shader sees
 * only its GPU address, never a host pointer. After the
 * workgroup the shim converts the output array into the native
 * io layout, mirroring mesh_convert_to_aos: counts at io[1]/
 * io[2] clamped to the declared maxima, vertex headers
 * clipmask 0 / edgeflag 1 / vertex_id 0xffff, per-vertex slots
 * at data[slot], per-primitive slots at data[slot -
 * first_per_prim] in the primitive region.
 *
 * Task workgroups (stage execution landing 5) run through the
 * same machinery with the task launch ABI (ISA spec section
 * 9): a0 = param block (the 484-word TASK alias block,
 * layout-equal to CS), a1 = workgroup linear ID, a2 = payload
 * record GPU address, a3 = state record (payload record GPU
 * address/size; count/maxima words unused), sp per lane, stage
 * CSR = TASK, draw id through DRAWID. The payload record is
 * the one llvmpipe_draw_mesh_tasks allocated for this task
 * workgroup (calloc-zeroed grid xyz + payload data at +12);
 * payload load/store/atomic
 * ride record +12 and launch_mesh_workgroups stores the mesh
 * grid into words 0..2 predicated to local invocation 0, as
 * native. The host reads the grid back after the workgroup
 * and hands the same record to the mesh workgroups, so a
 * mesh+task pipeline executes end to end on the sim when both
 * stages translate.
 *
 * A publish refusal at mesh/task falls back to native only
 * when defect-8-safe (the draw-stage rule); otherwise the
 * workgroup produces zero counts (mesh) / a zero launch grid
 * (task), and a warp fault does the same.
 *
 * SLM: the workgroup's shared memory is llvmpipe's own
 * per-workgroup buffer (thread_data->shared, context->shared_size
 * bytes), wired to the interpreter's SLM aperture window.
 *
 * Workgroup execution and bar.wg: warps run as interpreter slices
 * (lp_lgpu_warp_run_slice). A warp that executes bar.wg suspends
 * with its state saved; the cooperative scheduler below releases
 * barrier generation g once every warp of the workgroup has
 * arrived at g or finished (an exited warp does not block, spec
 * section 5.5). bar.wg is arrival + .wg acqrel fence: within a
 * workgroup the scheduler runs the warps cooperatively on one
 * host thread, so every write an arrived warp made is visible to
 * all warps once the barrier releases — the fence is honored by
 * construction. Across workgroups there is no such shelter:
 * llvmpipe runs a dispatch's workgroups concurrently on its
 * thread pool, so device-scope effects may not be performed as
 * load/store pairs — AMOs are issued to the atomic provider
 * (lp_lgpu_host_atomic), which performs each read-modify-write
 * indivisibly on the memory side. A full
 * scheduler pass with no slice run and no release while warps
 * remain unfinished means the barriers diverged (a bar.wg under
 * non-uniform control flow): that is reported and the workgroup
 * abandoned rather than hanging like hardware would.
 */

#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/os_time.h"

#include "lp_jit.h"

#include "compiler/shader_enums.h"
#include "draw/draw_vertex_header.h"

#include "gallivm/lp_bld_jit_types.h"
#include "gallivm/lp_bld_limits.h"

#include "lp_lgpu.h"
#include "lp_lgpu_interp.h"
#include "lp_lgpu_nir.h"
#include "lp_lgpu_tex.h"
#include "lgpu_enc.h"

/* Per-lane stack for translated code (spills / demoted SSA slots). */
/* Per-lane interpreter stack. 2048 B sufficed for the S4 kernels,
 * but the BVH build kernels are far larger: lbvh_main's compiled
 * entry frame alone is 5136 B, and a frame that overruns the lane's
 * slice writes into the neighbouring lane / the heap (found at M5
 * as a free() abort in this function). The floor below matches the
 * block SH's CS stack: 64 KiB per lane. The provisioned size is
 * max(floor, the program's measured entry frame) -- see
 * lp_lgpu_program.frame_size (lp_lgpu_nir.h). A fixed 64 KiB alone
 * was not enough: the cooperative-matrix family's compiled frames
 * are 83,936-84,816 B, and their lanes silently overwrote each
 * other's frames (diagnosed 2026-12-06, tests/cts/runs/
 * coop-matrix-diagnosis-2026-12-06.md in the lgpu repo). The
 * translator declines frames past LP_LGPU_FRAME_MAX, so the arena
 * allocated below is bounded by 1024 lanes x 256 KiB. */
#define LP_LGPU_CS_STACK_PER_LANE (64 * 1024)
#define LP_LGPU_CS_SLM_SIZE (64 * 1024)
/* Per-lane stacks are allocated per workgroup (below), indexed by
 * (warp, lane): the translator's cross-block SSA slots live on the
 * stack, so a warp suspended at bar.wg must find its stack exactly
 * as it left it when the scheduler resumes it — a stack shared
 * across warps (indexed by lane only) lets sibling warps overwrite
 * a suspended warp's slots. */

/* Per-warp CSR provider state for one workgroup launch. */
struct lp_lgpu_cs_csr {
   uint32_t tid[LP_LGPU_WARP_WIDTH][3];
   uint32_t wgid[3];
   uint32_t wgsize[3];
   uint32_t gridsize[3];
   uint32_t warpid;
   uint32_t slmsize;
   uint32_t stage;   /* LGPU_STAGE_CS / MESH / TASK */
   uint32_t draw_id; /* mesh/task: the draw's index (DRAWID CSR) */
};

static bool
lp_lgpu_cs_csr_read(void *opaque, unsigned lane, uint32_t csr,
                    uint64_t *value)
{
   const struct lp_lgpu_cs_csr *c = opaque;
   switch (csr) {
   case LGPU_CSR_LANEID:     *value = lane; break;
   case LGPU_CSR_TID_X:      *value = c->tid[lane][0]; break;
   case LGPU_CSR_TID_Y:      *value = c->tid[lane][1]; break;
   case LGPU_CSR_TID_Z:      *value = c->tid[lane][2]; break;
   case LGPU_CSR_WGID_X:     *value = c->wgid[0]; break;
   case LGPU_CSR_WGID_Y:     *value = c->wgid[1]; break;
   case LGPU_CSR_WGID_Z:     *value = c->wgid[2]; break;
   case LGPU_CSR_WGSIZE_X:   *value = c->wgsize[0]; break;
   case LGPU_CSR_WGSIZE_Y:   *value = c->wgsize[1]; break;
   case LGPU_CSR_WGSIZE_Z:   *value = c->wgsize[2]; break;
   case LGPU_CSR_GRIDSIZE_X: *value = c->gridsize[0]; break;
   case LGPU_CSR_GRIDSIZE_Y: *value = c->gridsize[1]; break;
   case LGPU_CSR_GRIDSIZE_Z: *value = c->gridsize[2]; break;
   case LGPU_CSR_WARPID:     *value = c->warpid; break;
   case LGPU_CSR_COREID:     *value = 0; break;
   case LGPU_CSR_SLICEID:    *value = 0; break;
   case LGPU_CSR_WARPWIDTH:  *value = LP_LGPU_WARP_WIDTH; break;
   case LGPU_CSR_STAGE:      *value = c->stage; break;
   case LGPU_CSR_SLMSIZE:    *value = c->slmsize; break;
   case LGPU_CSR_DRAWID:     *value = c->draw_id; break;
   /* Native generate_compute leaves view/instance at zero (no
    * such system values at CS/mesh/task); serve the same zero. */
   case LGPU_CSR_VIEWINDEX:  *value = 0; break;
   case LGPU_CSR_INSTANCEID: *value = 0; break;
   case LGPU_CSR_BASEINSTANCE: *value = 0; break;
   /* shader_clock (xlate-smalls): the native arm's get_time_hook
    * is os_time_get_nano itself; serve the same live call. */
   case LGPU_CSR_CLOCK_LO:   *value = (uint32_t)os_time_get_nano(); break;
   case LGPU_CSR_CLOCK_HI:   *value = os_time_get_nano() >> 32; break;
   default: return false;
   }
   return true;
}

static bool
lp_lgpu_prog_is_mesh(const struct lp_lgpu_program *prog)
{
   return prog->stage == MESA_SHADER_MESH;
}

static bool
lp_lgpu_prog_is_task(const struct lp_lgpu_program *prog)
{
   return prog->stage == MESA_SHADER_TASK;
}

/* Mesh/task pre-execution refusal: accounted once; native
 * fallback only when defect-8-safe, else zero output counts
 * (mesh) / zero launch grid (task) (the draw-stage rule -- a
 * native run would dereference app GPU-form addresses as host
 * pointers). Returns the value lp_lgpu_cs_func returns: false
 * = run native, true = handled. */
static bool
lp_lgpu_stage_refuse(struct lp_lgpu_program *prog,
                     const char *stage_name,
                     struct vertex_header *io, void *payload)
{
   lp_lgpu_stage_publish_declined(prog, stage_name);
   if (lp_lgpu_stage_native_fallback_safe(prog))
      return false;
   if (lp_lgpu_prog_is_mesh(prog) && io) {
      uint32_t *words = (uint32_t *)io;
      words[1] = 0;
      words[2] = 0;
   }
   if (lp_lgpu_prog_is_task(prog) && payload) {
      uint32_t *grid = payload;
      grid[0] = 0;
      grid[1] = 0;
      grid[2] = 0;
   }
   return true;
}

/* Convert the mesh output array into the native io layout,
 * mirroring mesh_convert_to_aos + the count stores in
 * generate_compute (lp_state_cs.c): counts at io[1]/io[2]
 * clamped to the declared maxima (a count past the maximum is
 * undefined in the shader; native would convert past its
 * allocation), per-vertex claimed slots at data[slot] with
 * the header word written when slot 0 is a claimed per-vertex
 * slot, per-primitive claimed slots at data[slot -
 * first_per_prim] in the primitive region. Unclaimed slots and
 * clip_pos stay as the caller zeroed them, as native leaves
 * them. The install gate refused layouts whose furthest write
 * would leave the io allocation. */
static void
lp_lgpu_mesh_convert(const struct lp_lgpu_program *prog,
                     const float *out, unsigned out_slots,
                     const uint32_t *state,
                     struct vertex_header *io)
{
   uint32_t verts = state[LP_LGPU_MESH_STATE_VERT_COUNT_W];
   uint32_t prims = state[LP_LGPU_MESH_STATE_PRIM_COUNT_W];
   if (verts > prog->mesh_max_vertices_out)
      verts = prog->mesh_max_vertices_out;
   if (prims > prog->mesh_max_primitives_out)
      prims = prog->mesh_max_primitives_out;
   uint32_t *words = (uint32_t *)io;
   words[1] = verts;
   words[2] = prims;
   const size_t vsize =
      (sizeof(struct vertex_header) +
       (size_t)prog->mesh_per_vert_count * 4 * sizeof(float)) * 8;
   const size_t psize =
      ((size_t)prog->mesh_per_prim_count * 4 * sizeof(float)) * 8;
   const size_t prim_offset =
      vsize * (prog->mesh_max_vertices_out + 8);
   for (uint32_t v = 0; v < verts; v++) {
      struct vertex_header *vh = (struct vertex_header *)
         ((uint8_t *)io + (size_t)v * vsize);
      if (prog->mesh_out_map[0] >= 0 &&
          !(prog->mesh_per_prim_mask & 1ull)) {
         vh->clipmask = 0;
         vh->edgeflag = 1;
         vh->pad = 0;
         vh->vertex_id = 0xFFFF;
      }
      for (unsigned slot = 0; slot < out_slots; slot++) {
         if (prog->mesh_out_map[slot] < 0 ||
             (prog->mesh_per_prim_mask & (1ull << slot)))
            continue;
         memcpy(vh->data[slot],
                out + ((size_t)v * out_slots + slot) * 4,
                4 * sizeof(float));
      }
   }
   for (uint32_t pr = 0; pr < prims; pr++) {
      uint8_t *prim = (uint8_t *)io + prim_offset +
                      (size_t)pr * psize;
      for (unsigned slot = 0; slot < out_slots; slot++) {
         if (prog->mesh_out_map[slot] < 0 ||
             !(prog->mesh_per_prim_mask & (1ull << slot)))
            continue;
         const int aos = (int)slot - prog->mesh_first_per_prim;
         if (aos < 0)
            continue;
         memcpy(prim + (size_t)aos * 4 * sizeof(float),
                out + ((size_t)pr * out_slots + slot) * 4,
                4 * sizeof(float));
      }
   }
}

bool
lp_lgpu_cs_func(const void *prog_,
                const struct lp_jit_cs_context *context,
                const struct lp_jit_resources *resources,
                uint32_t bx, uint32_t by, uint32_t bz,
                uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                uint32_t grid_size_x, uint32_t grid_size_y,
                uint32_t grid_size_z,
                uint32_t work_dim, uint32_t draw_id,
                struct vertex_header *io,
                struct lp_jit_cs_thread_data *thread_data)
{
   const struct lp_lgpu_program *prog = prog_;
   const bool is_mesh = lp_lgpu_prog_is_mesh(prog);
   const bool is_task = lp_lgpu_prog_is_task(prog);
   const char *stage_name = is_mesh ? "MESH"
                            : is_task ? "TASK" : "CS";
   (void)work_dim;
   if ((is_mesh && !io) || (is_task && !thread_data->payload))
      return lp_lgpu_stage_refuse(
         (struct lp_lgpu_program *)prog, stage_name, io,
         thread_data->payload);

   /* Param block: buffer bases from the JIT resources, as GPU
    * addresses; the launch's region table is built alongside and
    * backs every published address (plus the param block and the
    * stack arena, registered further below). */
   uint32_t params[LGPU_PARAM_CS_WORDS];
   memset(params, 0, sizeof(params));
   struct lp_lgpu_launch_regions *lr = lp_lgpu_launch_begin();
   bool publish_failed = false;
   void *heap_copy = NULL;
   void *rt_copy = NULL;
   for (unsigned i = 0; i < LP_MAX_TGSI_SHADER_BUFFERS; i++) {
      const uint8_t *host = (const uint8_t *)(uintptr_t)resources->ssbos[i].u;
      if (!host)
         continue;
      /* A zero-size binding (llvmpipe points unbound slots at a
       * dummy with num_elements 0) publishes base 0 and is not a
       * refusal: no region backs it, so any access the shader
       * nevertheless makes faults cleanly as unmapped. */
      uint32_t gpu = 0;
      if (resources->ssbos[i].num_elements) {
         struct lp_lgpu_ptr_struct_note pnote;
         if (lp_lgpu_ptr_struct_note_for(host,
                                         resources->ssbos[i].num_elements,
                                         &pnote)) {
            /* A driver-built struct whose noted fields hold host
             * pointers (the trace-rays command struct): publish a
             * translated copy whose noted fields hold the registry
             * GPU addresses of the ranges they name, as the CB1
             * heap copy below translates its pointer fields. The
             * original stays in host form, so a refused launch
             * still runs natively on valid pointers. A noted field
             * naming no registered range refuses the launch: the
             * registry cannot back the address the shader would
             * dereference. */
            uint8_t *copy = NULL;
            if (rt_copy) {
               publish_failed = true;
            } else if (!(copy = malloc(resources->ssbos[i].num_elements))) {
               publish_failed = true;
            } else {
               memcpy(copy, host, resources->ssbos[i].num_elements);
               for (unsigned f = 0; f < pnote.n_offsets; f++) {
                  uint64_t v;
                  memcpy(&v, copy + pnote.offsets[f], sizeof(v));
                  if (!v)
                     continue;
                  const uint32_t g =
                     lp_lgpu_gpu_addr_of((const void *)(uintptr_t)v);
                  if (!g) {
                     publish_failed = true;
                     break;
                  }
                  const uint64_t nv = g;
                  memcpy(copy + pnote.offsets[f], &nv, sizeof(nv));
               }
               if (!publish_failed) {
                  gpu = lp_lgpu_launch_add(lr, copy,
                                           resources->ssbos[i].num_elements);
                  if (gpu)
                     rt_copy = copy;
                  else
                     publish_failed = true;
               }
               if (!gpu)
                  free(copy);
            }
         } else {
            gpu = lp_lgpu_launch_add(lr, host,
                                     resources->ssbos[i].num_elements);
         }
         if (!gpu)
            publish_failed = true;
      }
      params[LGPU_PARAM_CS_SSBO_BASE_W + i] = gpu;
      params[LGPU_PARAM_CS_SSBO_SIZE_W + i] =
         resources->ssbos[i].num_elements;
   }
   for (unsigned i = 0; i < LP_MAX_TGSI_CONST_BUFFERS; i++) {
      const uint8_t *host =
         (const uint8_t *)(uintptr_t)resources->constants[i].u;
      if (!host)
         continue;
      const size_t bytes = (size_t)resources->constants[i].num_elements * 4;
      uint32_t gpu = 0;
      if (bytes) {
         bool refused = false;
         gpu = lp_lgpu_launch_add_desc_set(lr, host, bytes, &refused);
         if (refused)
            /* A refused descriptor set (mutable descriptor-buffer
             * layout, unbacked extent): decline the launch. The
             * raw bytes hold host pointers and must not be
             * heap-scanned or published as-is. */
            publish_failed = true;
         else if (!gpu && i == 1)
            /* CB1 is llvmpipe's descriptor heap: an array of
             * lp_jit_buffer records holding HOST data pointers.
             * Publish a translated copy (field 0 -> GPU address)
             * or the kernel's form-2 descriptor reads dereference
             * host values as GPU addresses. */
            gpu = lp_lgpu_launch_add_heap(lr, host, bytes, &heap_copy);
         if (!gpu && !publish_failed)
            gpu = lp_lgpu_launch_add(lr, host, bytes);
         if (!gpu)
            publish_failed = true;
      }
      if (getenv("LGPU_DEBUG"))
         fprintf(stderr, "lp_lgpu: CS CB%u host %p bytes %zu gpu "
                         "0x%x failed %d\n", i, (const void *)host,
                 bytes, gpu, publish_failed);
      params[LGPU_PARAM_CS_CONST_BASE_W + i] = gpu;
      /* Robust-access bound for the index address form: the
       * same num_elements (32-bit units) the descriptor form
       * carries in its record. */
      params[LGPU_PARAM_CS_CONST_SIZE_W + i] =
         resources->constants[i].num_elements;
   }
   if (publish_failed) {
      /* Refuse the launch (native fallback), accounted like the
       * tex publish refusal below. */
      if (!prog->publish_declined_reported) {
         ((struct lp_lgpu_program *)prog)->publish_declined_reported =
            true;
         lp_lgpu_acct_declined(stage_name, "publish");
      }
      free(heap_copy); free(rt_copy);
      if (is_mesh || is_task)
         return lp_lgpu_stage_refuse(
            (struct lp_lgpu_program *)prog, stage_name, io,
            thread_data->payload);
      return false;
   }

   /* Handle area (section 9 amendment, 2026-12-07): when the
    * program uses textures, publish the resident tables + handles
    * at words [48,84) with the FS shim's builder, shared through
    * lp_lgpu_tex.c — one builder, both stages. */
   uint8_t *img_table = NULL;
   uint8_t *samp_table = NULL;
   struct lp_lgpu_tex_ctx *tex_ctx = NULL;
   if (prog->uses_textures) {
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
          !lp_lgpu_tex_build_tables(prog, resources, NULL, NULL,
                                     LGPU_PARAM_CS_IMG_TABLE_BASE_W,
                                     LGPU_PARAM_CS_FIRST_HANDLE_W,
                                     LGPU_PARAM_CS_FIRST_COUNT_W,
                                     LGPU_PARAM_CS_EXT_HANDLE_W,
                                     LGPU_PARAM_CS_EXT_COUNT_W,
                                     params, tex_ctx,
                                     img_table, samp_table, lr)) {
         fprintf(stderr, "lp_lgpu: %s tex table build failed\n",
                 stage_name);
         /* Refuse the launch: the caller runs this workgroup
          * through the native JIT function instead. The publish
          * decline is accounted once per program (the refusal is
          * a property of the program's slots, not of the launch). */
         if (!prog->publish_declined_reported) {
            ((struct lp_lgpu_program *)prog)->publish_declined_reported =
               true;
            lp_lgpu_acct_declined(stage_name, "publish");
         }
         free(heap_copy); free(rt_copy);
         if (is_mesh || is_task)
            return lp_lgpu_stage_refuse(
               (struct lp_lgpu_program *)prog, stage_name, io,
               thread_data->payload);
         return false;
      }
   }

   const uint32_t n_inv = bx * by * bz;
   const uint32_t n_warps =
      (n_inv + LP_LGPU_WARP_WIDTH - 1) / LP_LGPU_WARP_WIDTH;
   const uint64_t wg_linear =
      grid_x + (uint64_t)grid_size_x *
                  (grid_y + (uint64_t)grid_size_y * grid_z);

   uint8_t *slm_buf = calloc(1, LP_LGPU_CS_SLM_SIZE);
   if (!slm_buf) {
      fprintf(stderr, "lp_lgpu: %s shim SLM alloc failed\n",
              stage_name);
      free(heap_copy); free(rt_copy);
      if (is_mesh || is_task)
         return lp_lgpu_stage_refuse(
            (struct lp_lgpu_program *)prog, stage_name, io,
            thread_data->payload);
      return false;
   }

   /* Mesh output array + mesh/task state record (landings
    * 4-5): rows cover both maxima at the native align-8 row
    * count, slots are the declared extent the translator
    * emitted. Zero-initialized: a claimed slot no invocation
    * wrote converts as 0 where native exposes its
    * uninitialized alloca -- undefined in the shader either
    * way, zero the safer defined choice. */
   const unsigned mesh_out_slots =
      prog->nr_output_slots ? prog->nr_output_slots : 1;
   const unsigned mesh_rows = is_mesh
      ? ((prog->mesh_max_vertices_out >
                 prog->mesh_max_primitives_out
              ? prog->mesh_max_vertices_out
              : prog->mesh_max_primitives_out) + 7) & ~7u
      : 0;
   float *mesh_out = is_mesh
      ? calloc((size_t)mesh_rows * mesh_out_slots * 4,
               sizeof(float))
      : NULL;
   uint32_t *mesh_state = (is_mesh || is_task)
      ? calloc(LP_LGPU_MESH_STATE_WORDS, sizeof(uint32_t))
      : NULL;

   struct lp_lgpu_warp_state *warps = calloc(n_warps, sizeof(*warps));
   struct lp_lgpu_cs_csr *csrs = calloc(n_warps, sizeof(*csrs));
   uint32_t *arrivals = calloc(n_warps, sizeof(uint32_t));
   /* Per-lane stack sized to the program: the floor for small
    * frames, the measured entry frame (16 B aligned) past it. */
   const size_t stack_per_lane =
      prog->frame_size > LP_LGPU_CS_STACK_PER_LANE
         ? (size_t)((prog->frame_size + 15) & ~(size_t)15)
         : (size_t)LP_LGPU_CS_STACK_PER_LANE;
   uint8_t *stacks = malloc((size_t)n_warps * LP_LGPU_WARP_WIDTH *
                            stack_per_lane);
   if (!warps || !csrs || !arrivals || !stacks ||
       (is_mesh && !mesh_out) ||
       ((is_mesh || is_task) && !mesh_state)) {
      fprintf(stderr, "lp_lgpu: %s shim out of memory\n",
              stage_name);
      free(warps);
      free(csrs);
      free(arrivals);
      free(stacks);
      free(slm_buf);
      free(mesh_out);
      free(mesh_state);
      free(heap_copy); free(rt_copy);
      if (is_mesh || is_task)
         return lp_lgpu_stage_refuse(
            (struct lp_lgpu_program *)prog, stage_name, io,
            thread_data->payload);
      return false;
   }
   /* The stack arena and the param block join the region table. */
   const uint32_t stacks_gpu =
      lp_lgpu_launch_add(lr, stacks,
                         (size_t)n_warps * LP_LGPU_WARP_WIDTH *
                         stack_per_lane);
   const uint32_t params_gpu =
      lp_lgpu_launch_add(lr, params, sizeof(params));
   uint32_t mesh_out_gpu = 0, mesh_state_gpu = 0, payload_gpu = 0;
   if (is_mesh || is_task) {
      if (is_mesh)
         mesh_out_gpu = lp_lgpu_launch_add(
            lr, mesh_out,
            (size_t)mesh_rows * mesh_out_slots * 4 *
               sizeof(float));
      mesh_state_gpu = lp_lgpu_launch_add(
         lr, mesh_state,
         LP_LGPU_MESH_STATE_WORDS * sizeof(uint32_t));
      /* The payload record: grid words plus the declared
       * payload. At mesh, thread_data->payload is the record
       * the task stage wrote for this mesh workgroup, or the
       * screen's empty payload when no task stage is bound; at
       * task it is the record this workgroup writes, whose
       * grid words the host reads back to size the mesh grid.
       * llvmpipe_draw_mesh_tasks registers the whole payload
       * array once, so the record resolves inside that one
       * registry entry (a per-record entry per task workgroup
       * would exhaust the launch region table on
       * many-task-workgroups draws and poison every later
       * launch in the process); the empty payload registers
       * at its exact extent here. Either way the shader sees
       * only the GPU address. */
      const unsigned payload_size = is_task
         ? prog->task_payload_size : prog->mesh_payload_size;
      if (thread_data->payload)
         payload_gpu = lp_lgpu_launch_add(
            lr, thread_data->payload,
            12 + (size_t)payload_size);
      mesh_state[LP_LGPU_MESH_STATE_PAYLOAD_W] = payload_gpu;
      mesh_state[LP_LGPU_MESH_STATE_PAYLOAD_SIZE_W] =
         payload_size;
      if (is_mesh) {
         mesh_state[LP_LGPU_MESH_STATE_MAX_VERT_W] =
            prog->mesh_max_vertices_out;
         mesh_state[LP_LGPU_MESH_STATE_MAX_PRIM_W] =
            prog->mesh_max_primitives_out;
      }
   }
   /* The warp table is the whole registered address space, not
    * only this launch's publishes: build kernels dereference
    * addresses handed to them as values inside args buffers. */
   lp_lgpu_launch_add_all(lr);
   if (!stacks_gpu || !params_gpu || lr->overflow ||
       (is_mesh && !mesh_out_gpu) ||
       ((is_mesh || is_task) &&
        (!mesh_state_gpu || !payload_gpu))) {
      if (!prog->publish_declined_reported) {
         ((struct lp_lgpu_program *)prog)->publish_declined_reported =
            true;
         lp_lgpu_acct_declined(stage_name, "publish");
      }
      free(warps);
      free(csrs);
      free(arrivals);
      free(stacks);
      free(slm_buf);
      free(mesh_out);
      free(mesh_state);
      free(heap_copy); free(rt_copy);
      if (is_mesh || is_task)
         return lp_lgpu_stage_refuse(
            (struct lp_lgpu_program *)prog, stage_name, io,
            thread_data->payload);
      return false;
   }

   for (uint32_t wi = 0; wi < n_warps; wi++) {
      struct lp_lgpu_warp_state *w = &warps[wi];
      struct lp_lgpu_cs_csr *c = &csrs[wi];
      const uint32_t first = wi * LP_LGPU_WARP_WIDTH;
      const uint32_t lanes = n_inv - first < LP_LGPU_WARP_WIDTH
                                ? n_inv - first
                                : LP_LGPU_WARP_WIDTH;

      c->wgid[0] = grid_x;
      c->wgid[1] = grid_y;
      c->wgid[2] = grid_z;
      c->wgsize[0] = bx;
      c->wgsize[1] = by;
      c->wgsize[2] = bz;
      c->gridsize[0] = grid_size_x;
      c->gridsize[1] = grid_size_y;
      c->gridsize[2] = grid_size_z;
      c->warpid = wi;
      c->slmsize = context->shared_size;
      c->stage = is_mesh ? LGPU_STAGE_MESH
                 : is_task ? LGPU_STAGE_TASK : LGPU_STAGE_CS;
      c->draw_id = draw_id;

      w->initial_mask = lanes == LP_LGPU_WARP_WIDTH
                           ? 0xFFFFFFFFu
                           : ((1u << lanes) - 1);
      w->initial_dead = 0;
      /* M5: do not use thread_data->shared. llvmpipe sizes it from
       * nir->info.shared_size, which UNDERSTATES the kernel's true
       * shared footprint for the BVH morton sort (8192 declared;
       * the front-end's shared layout places wg_id at byte 8192
       * and the merge params beyond, a 8212+ byte footprint the
       * native path tolerates only via heap slack). The LGPU SLM
       * aperture is 64 KiB (the ISA slmsize); back the workgroup
       * with a zeroed 64 KiB buffer of our own and let the
       * interpreter window-check against the aperture. */
      w->slm = slm_buf;
      w->slm_size = LP_LGPU_CS_SLM_SIZE;
      w->regions = lr->e;
      w->nr_regions = lr->n;
      w->region_cache = -1;
      w->stack_gpu_base = stacks_gpu + (uint32_t)wi *
                          LP_LGPU_WARP_WIDTH * (uint32_t)stack_per_lane;
      w->stack_stride = (uint32_t)stack_per_lane;
      w->csr_read = lp_lgpu_cs_csr_read;
      w->csr_opaque = c;
      w->atomic_op = lp_lgpu_host_atomic;
      w->atomic_opaque = NULL;
      if (prog->uses_textures) {
         w->tex_op = lp_lgpu_tex_op;
         w->tex_opaque = tex_ctx;
         w->tex_img_table = img_table;
         w->tex_img_table_bytes =
            tex_ctx->nr_img_entries * LGPU_IMG_DESC_SIZE;
         w->tex_samp_table = samp_table;
         w->tex_samp_table_bytes =
            tex_ctx->nr_samp_entries * LGPU_SAMP_DESC_SIZE;
      }

      for (uint32_t l = 0; l < lanes; l++) {
         const uint32_t idx = first + l;
         if (prog->cs_derivative_group_quads) {
            /* DerivativeGroupQuadsKHR: permute the lane<->tid
             * assignment exactly as native lavapipe does
             * (lp_state_cs.c), so lanes {4k..4k+3} are the
             * TL,TR,BL,BR of a 2x2 quad in local-invocation-ID
             * space.  Every quad consumer in the translated
             * program (xlate_deriv's lane^1/lane^2 pairing, the
             * lowered quad subgroup ops, implicit-deriv tex rho)
             * assumes consecutive lanes form that quad, as does
             * the native path.  local_invocation_id/index and
             * global id derive from these TID CSRs in the
             * translator, so they stay true; only which lane
             * carries which invocation changes. */
            c->tid[l][0] = ((idx & ~3u) / 2 + idx % 2) % bx;
            c->tid[l][1] = (((idx / bx) & ~1u) + (idx / 2) % 2) % by;
         } else {
            c->tid[l][0] = idx % bx;
            c->tid[l][1] = (idx / bx) % by;
         }
         c->tid[l][2] = idx / (bx * by);
         w->x[l][10] = params_gpu; /* a0 */
         w->x[l][11] = (uint32_t)wg_linear; /* a1 */
         if (is_mesh) {
            w->x[l][12] = mesh_out_gpu;   /* a2 */
            w->x[l][13] = mesh_state_gpu; /* a3 */
         } else if (is_task) {
            w->x[l][12] = payload_gpu;    /* a2 */
            w->x[l][13] = mesh_state_gpu; /* a3 */
         }
         w->x[l][2] = w->stack_gpu_base +
                      (uint32_t)(l + 1) * (uint32_t)stack_per_lane; /* sp */
      }
   }

   /* Cooperative workgroup scheduler (see the file header). */
   uint32_t released = 0;
   uint32_t n_done = 0;
   bool faulted = false;
   while (n_done < n_warps) {
      bool progress = false;
      for (uint32_t wi = 0; wi < n_warps; wi++) {
         struct lp_lgpu_warp_state *w = &warps[wi];
         if (w->exec_done || arrivals[wi] != released)
            continue;
         const int rc =
            lp_lgpu_warp_run_slice(w, prog->words, prog->n_words);
         progress = true;
         if (rc == LP_LGPU_RUN_YIELD) {
            /* The warp may be spinning on a device-scope counter
             * whose producer is a peer workgroup on another pool
             * thread (BVH global-sync build phases). Yield the
             * host thread so the producer can run; sibling warps
             * of this workgroup also get their slices in the
             * scheduler rotation below. */
            sched_yield();
         } else if (rc == LP_LGPU_RUN_BARRIER) {
            arrivals[wi]++;
         } else if (rc == 0) {
            n_done++;
         } else {
            if (!faulted) {
               if (w->fault_access)
                  fprintf(stderr, "lp_lgpu: %s memory fault at pc=%u: "
                          "%s at GPU 0x%08x\n", stage_name, w->fault_pc,
                          w->fault_access == LP_LGPU_FAULT_LOAD ? "load" :
                          w->fault_access == LP_LGPU_FAULT_STORE ? "store"
                                                                 : "amo",
                          w->fault_addr);
               else
                  fprintf(stderr, "lp_lgpu: %s interpreter fault at "
                          "pc=%u word=0x%08x reason=%u steps=%u "
                          "prog_words=%u wg=(%u,%u,%u) warp=%u\n",
                          stage_name, w->fault_pc, w->fault_word,
                          w->fault_reason, w->exec_steps,
                          prog->n_words, grid_x, grid_y, grid_z, wi);
            }
            faulted = true;
            n_done++;
         }
      }
      if (n_done == n_warps)
         break;
      /* Release the next barrier generation once every warp has
       * arrived at it or finished. */
      bool can_release = true;
      for (uint32_t wi = 0; wi < n_warps; wi++) {
         if (!warps[wi].exec_done && arrivals[wi] < released + 1)
            can_release = false;
      }
      if (can_release) {
         released++;
         progress = true;
      }
      if (!progress) {
         fprintf(stderr,
                 "lp_lgpu: %s barrier mismatch in workgroup (%u,%u,%u): "
                 "%u of %u warps unfinished at generation %u\n",
                 stage_name, grid_x, grid_y, grid_z,
                 n_warps - n_done, n_warps, released);
         faulted = true;
         break;
      }
   }

   if (is_mesh) {
      if (faulted) {
         uint32_t *words = (uint32_t *)io;
         words[1] = 0;
         words[2] = 0;
      } else {
         lp_lgpu_mesh_convert(prog, mesh_out, mesh_out_slots,
                              mesh_state, io);
      }
   } else if (is_task && faulted && thread_data->payload) {
      /* A faulted task workgroup launches no mesh workgroups:
       * zero the grid rather than sizing the mesh grid from a
       * partially written record. */
      uint32_t *grid = thread_data->payload;
      grid[0] = 0;
      grid[1] = 0;
      grid[2] = 0;
   }
   free(warps);
   free(csrs);
   free(arrivals);
   free(stacks);
   free(slm_buf);
   free(mesh_out);
   free(mesh_state);
   free(heap_copy); free(rt_copy);
   return true;
}
