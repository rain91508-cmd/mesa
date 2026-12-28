/*
 * lp_lgpu_nir.h — LGPU scalar NIR -> Xlgpu translator (Mesa LGPU sim
 * plan, milestone S2).
 *
 * Translates a pipe shader's NIR (the deref form llvmpipe receives)
 * into an Xlgpu machine-code program: NIR is cloned and lowered to
 * IO intrinsics (nir_lower_io), then each NIR SSA value becomes one
 * scalar LLVM value in a per-lane RISC-V function whose i32
 * parameters land in a0..a3 per the ISA spec section 9 launch ABI.
 * Xlgpu operations are emitted as llvm.lgpu-style inline-asm .word
 * sequences whose encodings come from lgpu_enc.h (generated from the
 * LGPU repo's isa/lgpu_isa.py, the single source of truth).
 *
 * Anything outside the implemented subset fails cleanly (NULL) and
 * the caller keeps the native JIT for that variant.
 */

#ifndef LP_LGPU_NIR_H
#define LP_LGPU_NIR_H

#include <stdbool.h>
#include <stdint.h>

struct nir_shader;

/* S3 tex: one resident-table slot per distinct bindless handle the
 * translated program can reference. A slot names a descriptor inside
 * a constant buffer of the draw's lp_jit_resources: the FS shim
 * resolves it per draw (constants[cbuf_idx] base + offset) into an
 * lp_image_descriptor / lp_sampler_descriptor and builds the LGPU
 * resident tables from the state found there. */
/* Section 9 amendment (2026-12-25, entrants L4): slots 0..31
 * keep their base handle/count words; slots 32..191 publish in
 * the extended areas appended past each stage block's previous
 * end (isa PARAM_*_EXT_HANDLE_W / PARAM_*_EXT_COUNT_W), so
 * existing offsets are preserved. Sized from the measured
 * decline population; see the landing record. */
#define LP_LGPU_MAX_TEX_SLOTS 192

struct lp_lgpu_tex_slot {
   uint8_t cbuf_idx;
   uint32_t offset;
   bool is_image;
   /* The slot's handle feeds a bindless image intrinsic: the
    * descriptor is a storage image (lp_jit_image addressing in
    * the descriptor itself), not a sampled texture (dynamic_state
    * addressing). Set by the prepass resolution; the table
    * builder in lp_lgpu_tex.c reads the two kinds differently. */
   bool is_storage;
   /* The slot's descriptor is a subpass input attachment (gates
    * item 5, ruled 2026-12-14): set by the translator when a
    * bindless image load on the slot carries the Subpass /
    * SubpassMS dimension. The table builder publishes the entry
    * exactly as for a storage image and marks it a fetch entry;
    * the executor's fbfetch service -- never the tex unit --
    * reads it, from the fragment's own position. */
   bool is_subpass;
   /* The shader-visible texture target for an image slot,
    * synthesized by the translator from the NIR sampler
    * dimensionality of the tex/image ops that reference the
    * slot (PIPE_TEXTURE_*); 0 = not recorded. The resident
    * descriptor published for the entry carries this target:
    * the (form, descriptor) slot layout of the SPR slot table
    * is a function of the dimensionality the shader addresses,
    * and the llvmpipe view state cannot be trusted to carry it
    * (lavapipe flattens array views -- an array texture sampled
    * through a layer-count-1 view publishes a non-array view
    * target, while the shader still stages a layer coordinate). */
   uint8_t shader_target;
   /* Dynamic-slot form (gates item 4, ruled 2026-12-14, the
    * dynamic-slot design): the slot names a declared descriptor
    * ARRAY binding, not one descriptor.  offset is element 0's
    * cbuf offset for this handle kind; dyn_stride is the array's
    * per-element cbuf stride (the S of the shader's idx*S address
    * arithmetic); dyn_count is the binding's declared array size
    * when the shader links it (the single-array-variable link),
    * or 0 when the exact count is resolved at launch from the
    * bound set's noted binding extent (handle-chain admission,
    * 2026-12-24: runtime-sized arrays, several array bindings,
    * RT-dispatcher shaders).  The table builder publishes that
    * many consecutive entries, one per element, writes the
    * resolved count into the slot's param count word, and the
    * slot's param handle word carries the run's entry base; the
    * translator computes the runtime handle as base + idx *
    * entry_size at the use, guarding idx against the declared
    * count or the published count word. */
   bool is_dynamic;
   uint32_t dyn_stride;
   uint32_t dyn_count;
   /* Canonical wide dynamic slot (binding_model task family):
    * allocated only when the program's exact dynamic/static
    * handle identities exceed the param-area slot cap.  Several
    * count==0 dynamic chains of one (cbuf, kind, storage form,
    * stride) whose constant offsets differ by whole strides --
    * the descriptorset_random shape, one shifted chain per
    * descriptor access -- merge into one slot whose offset is
    * the shared residue (offset % stride); each handle def
    * carries its constant element bias (offset / stride) into
    * the index arithmetic, so the published run is addressed
    * exactly as the shader's address arithmetic addresses the
    * set.  The builder resolves the run wide: every compatible
    * extent of the set clusters into the guard bound, gap and
    * other-kind positions publish the null entry, and kind
    * validation still gates every dereference.  Declared-count
    * chains never merge: their guard is the declared array
    * size, which a shifted bias would falsify. */
   bool dyn_wide;
   /* Index-keyed slot (gates item 9, ruling A, 2026-12-16): the
    * slot names a texture / sampler UNIT of the launch's bound
    * state, not a descriptor in a constant buffer.  Allocated
    * for tex / dquery instructions in the pre-bindless index
    * form -- the tex instrs of llvmpipe-internal TGSI programs
    * (converted by tgsi_to_nir at FS creation), which carry
    * texture_index / sampler_index and no handle srcs.  The
    * table builder publishes the entry from the launch's
    * lp_jit_resources unit arrays and the variant key's per-unit
    * static states, exactly the state the native JIT indexes
    * for the same program.  tex_index is the unit for an image
    * slot, samp_index the unit for a sampler slot.  Slot
    * identity is partitioned by this flag: tex_slot_for() never
    * matches an index slot and tex_slot_for_index() never
    * matches a descriptor slot, so an index identity cannot
    * collide with a descriptor identity inside the shared slot
    * list or the shared param handle area (handles are the slot
    * numbers, unique per program by construction).  cbuf_idx /
    * offset are unused for an index slot. */
   bool is_index;
   uint8_t tex_index;
   uint8_t samp_index;
   /* Framebuffer-output slot (the load_output family, ruling A,
    * 2026-12-17): the slot names a render-target OUTPUT of the
    * draw, not a descriptor in a constant buffer and not a unit
    * of the launch's bound state.  Allocated by the translator
    * for nir_intrinsic_load_output on an fb_fetch_output output
    * (advanced blending lowered into the fragment shader by
    * nir_lower_blend): the read rides the same gfxio fbfetch op
    * as the subpass form (gates item 5), with this slot's
    * published fetch entry as the selector.  The table builder
    * publishes that entry from the launch's LIVE tile state --
    * the rasterizer's color pointers into the surface's mapped
    * memory -- so the fetch returns the tile's current contents
    * at the fragment's own position, including values committed
    * by earlier fragments of the same draw (in-order fragment
    * execution, as ruled for item 5).  Identity is partitioned
    * by this flag, as for the index form: tex_slot_for_fb_output()
    * matches only fb-output slots and tex_slot_for() never
    * matches one.  fb_rt is the output index (the io_semantics
    * location minus FRAG_RESULT_DATA0).  cbuf_idx / offset are
    * unused for an fb-output slot. */
   bool is_fb_output;
   uint8_t fb_rt;
};

#define LP_LGPU_MAX_AS_SLOTS 8

struct lp_lgpu_as_slot {
   uint8_t cbuf_idx;
   uint32_t offset;
};

/* Per-lane stack contract. The translator measures every compiled
 * program's entry frame (the total sp adjustment of its entry
 * prologue) and carries it on the program (frame_size below); each
 * shim provisions per-lane stack from it, so a frame can never
 * alias the neighbouring lane's stack.
 *
 * LP_LGPU_FRAME_MAX is the largest frame translation accepts, for
 * any stage. Derivation: the CS launch path provisions one stack
 * arena per workgroup, and a workgroup has at most 1024 lanes
 * (llvmpipe's max_threads_per_block); at 256 KiB per lane the
 * worst-case arena is 256 MiB per workgroup -- the most the launch
 * path will provision. The FS shim's fixed per-lane allocation is
 * also 256 KiB, so the same bound covers the FS stack by
 * construction. A program past the cap declines at translation
 * time (native fallback) instead of corrupting a neighbour lane.
 *
 * LP_LGPU_CS_FRAME_MAX is the CS-specific bound.  The CS shim
 * provisions by the program's measured frame (lp_lgpu_cs.c), so a
 * larger CS cap costs nothing for ordinary programs; the cap only
 * gates acceptance.  The giant unrolled cooperative-matrix
 * tensor-layout programs measure up to ~345 KiB (their cross-block
 * SSA slots dominate), so the CS bound is 512 KiB -- a 512 MiB
 * theoretical worst-case arena at 1024 lanes, with actual
 * provisioning always the measured frame times the workgroup's
 * lane count (the tensor-layout workgroups are small).  FS keeps
 * LP_LGPU_FRAME_MAX: its shim's fixed 256 KiB per-lane allocation
 * is the binding constraint there.
 *
 * LP_LGPU_VS_FRAME_MAX is the VS acceptance cap. It was 2048
 * while the VS shim provisioned a fixed 32-lane x 2 KiB
 * thread-local array: the bound was that array's size, not a
 * program property, and it declined translated VS programs
 * whose cross-block SSA slots measured past it (the glsl
 * uniform-array/struct vertex frames of 2,064-5,808 B). The
 * shim now provisions from the measured frame as CS does
 * (lp_lgpu_vs.c: per-lane stride max(2 KiB floor,
 * align16(frame)), one warp resident per thread at a time,
 * arena retained at its high-water mark), so the bound is
 * purely an acceptance cap and takes the general
 * LP_LGPU_FRAME_MAX: the worst-case retained arena is
 * 32 lanes x 256 KiB = 8 MiB per thread, exactly the FS
 * shim's fixed per-thread stack, while an ordinary program
 * retains only 32 x max(2 KiB, its frame). A VS program past
 * the cap declines at translation time for the same reason
 * as any stage: its frame would alias a neighbouring lane. */
#define LP_LGPU_FRAME_MAX (256 * 1024)
#define LP_LGPU_CS_FRAME_MAX (512 * 1024)
/* FS/VS caps raised to the CS bound (deferred batch, 2026-12-27):
 * the FS shim provisions its stack arena from the measured frame
 * (256 KiB floor) and the VS/TES/TCS/GS arena already grows to
 * need, so the 256 KiB cap was the only bound refusing the
 * descriptor-buffer multiple frag/vert frames (309008/374832)
 * and the spirv matrix-frag frames (346592/377312). Worst
 * retained arena 32 lanes x 512 KiB = 16 MiB per thread, only on
 * threads that run such a program. */
#define LP_LGPU_FS_FRAME_MAX (512 * 1024)
#define LP_LGPU_VS_FRAME_MAX (512 * 1024)
/* GS frame cap (fallback311 families A+C, 2026-12-27): the
 * descriptor-buffer multiple/push geometry programs measure
 * 607-1076 KiB frames and the spirv_assembly 16bit_storage
 * geom programs 653280..1340464 bytes -- the same bodies whose
 * frag/vert forms measure ~310-377 KiB, widened by per-vertex
 * IO carriage and uncoalesced cross-block slots -- past the
 * 512 KiB record-graphics bound. The GS shim provisions its
 * stack arena from the measured frame for its 4 lanes only
 * (lp_lgpu_stages.c), so a 2 MiB cap retains at most
 * 4 x 2 MiB = 8 MiB per thread, only on threads running such
 * a program. VS/TES/TCS keep the 512 KiB bound: their arenas
 * are warp-wide. The cap is an acceptance bound only; ordinary
 * GS programs provision only their measured frame. */
#define LP_LGPU_GS_FRAME_MAX (2 * 1024 * 1024)

struct lp_lgpu_program {
   uint32_t *words;          /**< .text words; entry at word 0 */
   unsigned n_words;
   unsigned stage;           /**< MESA_SHADER_* (VS/FS/CS/TES/TCS/GS/MESH/TASK admitted) */
   /** Entry frame size in bytes: the total sp adjustment of the
    * compiled entry prologue, measured at codegen (see
    * lp_lgpu_nir.c). Bounded by LP_LGPU_CS_FRAME_MAX for CS,
    * LP_LGPU_FS_FRAME_MAX for FS, LP_LGPU_VS_FRAME_MAX for
    * VS/TES/TCS, and LP_LGPU_GS_FRAME_MAX for GS;
    * translation declines past the bound, so a translated
    * program's frame always fits the per-lane stack its shim
    * provisions for it. */
   unsigned frame_size;
   /** FS: number of flat interp channels (attr space) referenced. */
   unsigned interp_channels;
   /** VS: number of output slots (driver_location space) written. */
   unsigned nr_output_slots;
   /** VS: number of input slots (driver_location space) read. */
   unsigned nr_input_slots;
   /* S3: texture sampling. tex_slots are discovered by the
    * translator from the tex instructions' bindless handle chains
    * (see lp_lgpu_nir.c); param-block qword 4 + slot holds the slot's
    * LGPU handle at run time. */
   bool uses_textures;
   unsigned nr_tex_slots;
   struct lp_lgpu_tex_slot tex_slots[LP_LGPU_MAX_TEX_SLOTS];
   /* M5: ray queries. as_slots are discovered by the translator
    * from the rq_initialize acceleration-structure operand (a
    * load_ubo of the descriptor-set buffer); param-block qword
    * 4 + slot holds the AS address at run time (the handle area
    * is shared with tex slots; a shader uses disjoint slots for
    * the two kinds in practice -- rtquery uses slot 0 for the AS
    * and no tex slots). */
   bool uses_ray_queries;
   unsigned nr_as_slots;
   /** FS: the variant key had blend.alpha_to_one; the shim forces
    * the RT alpha to 1.0 at commit (the native JIT overwrites the
    * output alpha before blending). Set by the install site in
    * lp_state_fs.c, which owns the key. */
   bool fs_alpha_to_one;
   /* FS depth/stencil placement properties (gates B-RT+B-ZS): the
    * shader-side inputs to llvmpipe's early/late depth-mode
    * selection (generate_fs_loop in lp_state_fs.c), captured at
    * translation time from the NIR info so the FS shim can
    * reproduce the selection for each variant key it serves. */
   bool fs_early_fragment_tests; /**< early_fragment_tests || post_depth_coverage */
   bool fs_post_depth_coverage;  /**< layout(post_depth_coverage): SampleMaskIn is post-ZS */
   bool fs_late_z_forced;        /**< depth/stencil outputs, fb-fetch output, or writes memory */
   bool fs_deferred_z_write;     /**< uses discard or writes the sample mask */
   /* FS: layout(full_quads) (nir info.fs.require_full_quads):
    * subgroup participants include helper lanes (gallivm's
    * group_op_mask_vec returns the helper-inclusive mask), so
    * the FS shim launches the warp in group-include-dead mode. */
   bool fs_require_full_quads;
   /* FS: no live lane can observe a helper lane (translator scan,
    * lgpu_fs_helper_free_scan): no subgroup/quad/derivative op, no
    * memory write, atomic, barrier or interlock, and every
    * implicit-derivative tex form's coordinates are convergent or
    * flat-derived (zero quad derivative either way). The FS shim
    * launches only the coverage lanes for such a program instead
    * of the full 16-lane stamp with born-dead helpers. */
   bool fs_helper_free;
   /* Set by a shim the first time it refuses to publish this
    * program for a launch (kind=publish accounting emitted once). */
   bool publish_declined_reported;
   /* CS: the shader declared DerivativeGroupQuadsKHR
    * (nir->info.derivative_group).  The CS shim permutes its
    * lane<->tid assignment for such programs so consecutive
    * lanes form the 2x2 ID-space quad every quad consumer
    * (derivative intrinsics, quad subgroup ops, implicit-deriv
    * tex rho) assumes -- the native lp_state_cs.c assignment.
    * LINEAR/NONE compute, FS and VS programs never set it. */
   bool cs_derivative_group_quads;
   /* FS: the variant's native JIT fragment functions
    * (RAST_WHOLE / RAST_EDGE_TEST order), retained by the install
    * site before it overwrites jit_function with the shim.  A
    * publish refusal in the shim falls back to the native
    * function for the stamp -- the same bounded refusal CS/VS
    * launches already make -- instead of dropping the tile.
    * Stored untyped: this header does not include lp_jit.h. */
   void *fs_native_jit[2];
   /* Draw-stage (VS/TES/TCS): the variant's native JIT function,
    * retained by the install site (draw_llvm.c) before it
    * overwrites jit_func with the shim. A publish refusal (or
    * another pre-execution shim refusal) falls back to the
    * native function for the batch/patch instead of clipping
    * it -- the bounded refusal CS/FS launches already make,
    * gated on global_addr_native_unsafe / uses_ray_queries
    * below. Stored untyped: this header does not include
    * draw_llvm.h. (Generalized from vs_native_jit at stage
    * execution landing 1.) */
   void *native_jit;
   /* TES install facts (stage execution landing 1), captured by
    * lp_lgpu_tes_set_install_facts() in lp_lgpu_stages.c from
    * the variant key + shader info at install: the translator-
    * slot -> draw-slot maps (identity, verified against the
    * tgsi-info counts the native codegen itself indexes by;
    * -1 = unclaimed slot), the vertex_header data[] slot count
    * the scatter must cover, the synthetic primid slot (-1 =
    * none), vertex-color clamp (draw slots in tes_color_mask),
    * and whether the tessellation domain is triangles (the
    * tesscoord.z barycentric rule). nr_input_slots /
    * nr_output_slots carry the declared TES slot counts. */
   int tes_in_map[64];
   int tes_out_map[64];
   unsigned tes_num_draw_outputs;
   int tes_primid_slot;
   bool tes_clamp_color;
   uint64_t tes_color_mask;
   bool tes_prim_triangles;
   /* TCS install facts (stage execution landing 2), captured
    * by lp_lgpu_tcs_set_install_facts() in lp_lgpu_stages.c:
    * translator-slot -> draw-slot maps (identity, as TES;
    * -1 = unclaimed), the patch output vertex count (the warp
    * lane count), and the declared shared-memory size from
    * the NIR info (the shim zeroes its SLM buffer when
    * nonzero). nr_input_slots / nr_output_slots carry the
    * declared TCS slot counts. */
   int tcs_in_map[64];
   int tcs_out_map[64];
   unsigned tcs_vertices_out;
   unsigned tcs_shared_size;
   /* GS install facts (stage execution landing 3), captured by
    * lp_lgpu_gs_set_install_facts() in lp_lgpu_stages.c from the
    * variant key + shader info + draw geometry shader at
    * install: translator-slot -> draw-slot maps (identity, as
    * TES/TCS; -1 = unclaimed), the vertex_header data[] slot
    * count the scatter stride covers (key num_outputs, extra
    * outputs included), the native primitive boundary
    * (max_output_vertices + 1, the sink slot), the output
    * vertex cap, the vertex stream count, and vertex-color
    * clamp (draw slots in gs_color_mask). nr_input_slots /
    * nr_output_slots carry the declared GS slot counts. */
   int gs_in_map[64];
   int gs_out_map[64];
   unsigned gs_num_draw_outputs;
   unsigned gs_primitive_boundary;
   unsigned gs_max_output_vertices;
   /* The emit clamp cap: NIR info.gs.vertices_out, the value
    * native gallivm clamps total emitted vertices against
    * (max_output_vertices_vec), which can sit below the
    * primitive-boundary cap above. */
   unsigned gs_clamp_vertices;
   unsigned gs_num_vertex_streams;
   bool gs_clamp_color;
   uint64_t gs_color_mask;
   /* Mesh install facts (stage execution landing 4), captured by
    * lp_lgpu_mesh_set_install_facts() in lp_lgpu_stages.c from
    * the NIR info at install: translator-slot -> draw-slot map
    * (identity, as TES/TCS/GS; -1 = unclaimed), which claimed
    * slots are per-primitive (bit per slot), the lowest
    * per-primitive slot (the native mesh_convert_to_aos
    * subtraction; -1 = none), the per-vertex/per-primitive
    * output counts in the native outputs_written arithmetic
    * (the io record geometry llvmpipe_draw_mesh_tasks sizes),
    * the declared max vertices/primitives out, and the task
    * payload size the mesh shader declares (the payload record
    * the shim registers is 12 + this many bytes; the task stage
    * itself still runs native and writes that record).
    * nr_output_slots carries the declared mesh slot extent. */
   int mesh_out_map[64];
   uint64_t mesh_per_prim_mask;
   int mesh_first_per_prim;
   unsigned mesh_per_vert_count;
   unsigned mesh_per_prim_count;
   unsigned mesh_max_vertices_out;
   unsigned mesh_max_primitives_out;
   unsigned mesh_payload_size;
   /* Task install fact (stage execution landing 5), captured by
    * lp_lgpu_task_set_install_facts() in lp_lgpu_stages.c: the
    * declared task payload size; the payload record the shim
    * registers for the task workgroup is 12 + this many bytes
    * (grid xyz + payload data), the record the host then reads
    * the mesh grid from and hands to the mesh workgroups. */
   unsigned task_payload_size;
   /* The program dereferences a global address whose value is
    * not derived from a driver-published constant-buffer base
    * (load/store/global_atomic address chain with no
    * load_const_buf_base_addr_lvp leaf): a buffer device
    * address / physical-storage-buffer pointer, GPU-form while
    * the sim is enabled. The native JIT would dereference the
    * GPU address as a host pointer, so the VS shim must not
    * fall back to native for such a program; it keeps the
    * accounted clip-all refusal. Heap/descriptor-form global
    * accesses bottom out in the constant-buffer base (host
    * form in the native resources) and do not set this. */
   bool global_addr_native_unsafe;
   struct lp_lgpu_as_slot as_slots[LP_LGPU_MAX_AS_SLOTS];
};

/* True when LGPU_DEBUG is set in the environment (read once, cached). */
bool lp_lgpu_debug_enabled(void);

/* GS emit state record (stage execution landing 3): the a3
 * per-lane record the translator's emit_vertex/end_primitive
 * carriage and the shim share. All words u32. The header and
 * counters are shim-initialized per launch (invocation id, caps,
 * emit-log base; counters zero); the translator updates the
 * counters and the primitive-length log in program order; the
 * shim reads them back after the warp to scatter the emit log
 * and fill the native emitted/prim-length arrays. The emit log
 * itself is a separate per-lane buffer
 * [4 streams][primitive_boundary][declared_output_slots][4] f32
 * whose base the header carries; emit copies the current-vertex
 * record (a2) into it. Primitive lengths are inline at
 * LP_LGPU_GS_STATE_PRIM_LENGTHS_W, [4 streams][max_output_vertices]
 * (a primitive holds at least one vertex, so the primitive count
 * per stream is bounded by the vertex cap). */
#define LP_LGPU_GS_MAX_STREAMS 4
#define LP_LGPU_GS_STATE_INVOCATION_W 0
#define LP_LGPU_GS_STATE_MAX_OUT_W 1
#define LP_LGPU_GS_STATE_NUM_STREAMS_W 2
#define LP_LGPU_GS_STATE_EMIT_LOG_W 3
#define LP_LGPU_GS_STATE_SINK_W 4
#define LP_LGPU_GS_STATE_TOTAL_W 5    /* + stream: total emitted */
#define LP_LGPU_GS_STATE_CUR_W 9      /* + stream: verts in prim */
#define LP_LGPU_GS_STATE_PRIMS_W 13   /* + stream: emitted prims */
#define LP_LGPU_GS_STATE_PRIM_LENGTHS_W 17

/* Mesh/task state record (stage execution landings 4-5): the
 * a3 record the translator's set_vertex_and_primitive_count,
 * launch_mesh_workgroups and task payload carriage and the
 * CS-family shim share. All words u32. The shim initializes
 * payload addr/size and (mesh) the maxima per workgroup
 * (counts zero); the translator stores the counts in program
 * order; the shim reads them back after a mesh workgroup to
 * convert the a2 output array into the native io layout. At
 * task the count/maxima words are unused: a2 is the payload
 * record's GPU address itself, and the launch carriage stores
 * the mesh grid into the record's words 0..2. The payload
 * address is the GPU address of the payload record (grid xyz
 * in words 0..2, payload data at +12, the native
 * llvmpipe_draw_mesh_tasks layout); no host pointer is ever
 * published to the shader. */
#define LP_LGPU_MESH_STATE_VERT_COUNT_W 0
#define LP_LGPU_MESH_STATE_PRIM_COUNT_W 1
#define LP_LGPU_MESH_STATE_PAYLOAD_W 2
#define LP_LGPU_MESH_STATE_PAYLOAD_SIZE_W 3
#define LP_LGPU_MESH_STATE_MAX_VERT_W 4
#define LP_LGPU_MESH_STATE_MAX_PRIM_W 5
#define LP_LGPU_MESH_STATE_WORDS 6

/* Translate NIR for stage (MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT,
 * MESA_SHADER_COMPUTE, MESA_SHADER_TESS_EVAL, MESA_SHADER_TESS_CTRL,
 * MESA_SHADER_GEOMETRY, MESA_SHADER_MESH or MESA_SHADER_TASK; other
 * stages decline by name).
 * Returns NULL when the shader uses anything outside the implemented
 * subset;
 * the NIR passed in is never modified (translation works on a clone). */
struct lp_lgpu_program *
lp_lgpu_translate_nir(struct nir_shader *nir, unsigned stage);

/* Publish the FS variant key's multisample fact for the
 * translation that follows on this thread (lp_state_fs.c install
 * sites, which own the key); reset to false after the call.  Read
 * by the B-DERIV multisample gate in the translator. */
void lp_lgpu_translate_set_fs_multisample(bool multisample);
void lp_lgpu_translate_set_fs_min_samples(unsigned min_samples);

/* Publish the FS variant key's resolved sample-position table
 * for the translation that follows on this thread (the same
 * lp_state_fs.c install sites; the table is resolved from the
 * key by lp_lgpu_fs_resolve_sample_pos(), exactly as the FS
 * shim's launch state resolves it).  Read by the load_sample_pos
 * lowering in the translator; reset by passing nr_samples == 0. */
void lp_lgpu_translate_set_fs_sample_pos(const float (*pos)[2],
                                         unsigned nr_samples);

/* Resolve a variant key's sample-position table (lp_lgpu_fs.c):
 * the standard 4x/8x tables, the key's programmable locations,
 * or the pixel center, exactly as generate_fragment builds the
 * JIT's sample_pos_array.  Shared by the FS shim's launch state
 * and the install sites above so the two cannot drift. */
struct lp_fragment_shader_variant_key;
void lp_lgpu_fs_resolve_sample_pos(
   const struct lp_fragment_shader_variant_key *key,
   float pos[16][2]);

/* LGPU-ACCT accounting (see lp_lgpu_nir.c): the shims emit
 * kind=publish through this when a translated program cannot be
 * published for a launch and the launch falls back to native. */
void lp_lgpu_acct_declined(const char *stage, const char *kind);

/* M5: true when the shader's NIR still carries ray-query
 * intrinsics (lvp's ray-query lowering was skipped under the LGPU
 * pipeline guard), i.e. the gallivm path cannot compile it. */
bool lp_lgpu_nir_has_ray_queries(struct nir_shader *nir);

void lp_lgpu_program_destroy(struct lp_lgpu_program *prog);

#endif
