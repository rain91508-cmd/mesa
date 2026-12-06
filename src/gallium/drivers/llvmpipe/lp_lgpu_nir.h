/*
 * lp_lgpu_nir.h — LGPU scalar NIR -> Xlgpu translator (Mesa LGPU sim
 * plan, milestone S2).
 *
 * Translates a pipe shader's NIR (the deref form llvmpipe receives)
 * into an Xlgpu machine-code program: NIR is cloned and lowered to
 * IO intrinsics (nir_lower_io), then each NIR SSA value becomes one
 * scalar LLVM value in a per-lane RISC-V function whose i64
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
#define LP_LGPU_MAX_TEX_SLOTS 32

struct lp_lgpu_tex_slot {
   uint8_t cbuf_idx;
   uint32_t offset;
   bool is_image;
};

#define LP_LGPU_MAX_AS_SLOTS 8

struct lp_lgpu_as_slot {
   uint8_t cbuf_idx;
   uint32_t offset;
};

struct lp_lgpu_program {
   uint32_t *words;          /**< .text words; entry at word 0 */
   unsigned n_words;
   unsigned stage;           /**< MESA_SHADER_VERTEX / FRAGMENT / COMPUTE */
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
   struct lp_lgpu_as_slot as_slots[LP_LGPU_MAX_AS_SLOTS];
};

/* True when LGPU_DEBUG is set in the environment (read once, cached). */
bool lp_lgpu_debug_enabled(void);

/* Translate NIR for stage (MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT
 * or MESA_SHADER_COMPUTE).
 * Returns NULL when the shader uses anything outside the implemented
 * subset;
 * the NIR passed in is never modified (translation works on a clone). */
struct lp_lgpu_program *
lp_lgpu_translate_nir(struct nir_shader *nir, unsigned stage);

/* M5: true when the shader's NIR still carries ray-query
 * intrinsics (lvp's ray-query lowering was skipped under the LGPU
 * pipeline guard), i.e. the gallivm path cannot compile it. */
bool lp_lgpu_nir_has_ray_queries(struct nir_shader *nir);

void lp_lgpu_program_destroy(struct lp_lgpu_program *prog);

#endif
