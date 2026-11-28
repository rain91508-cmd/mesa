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

struct lp_lgpu_program {
   uint32_t *words;          /**< .text words; entry at word 0 */
   unsigned n_words;
   unsigned stage;           /**< MESA_SHADER_VERTEX / MESA_SHADER_FRAGMENT */
   /** FS: number of flat interp channels (attr space) referenced. */
   unsigned interp_channels;
   /** VS: number of output slots (driver_location space) written. */
   unsigned nr_output_slots;
   /** VS: number of input slots (driver_location space) read. */
   unsigned nr_input_slots;
};

/* True when LGPU_DEBUG is set in the environment (read once, cached). */
bool lp_lgpu_debug_enabled(void);

/* Translate NIR for stage (MESA_SHADER_VERTEX or MESA_SHADER_FRAGMENT).
 * Returns NULL when the shader uses anything outside the S2 subset;
 * the NIR passed in is never modified (translation works on a clone). */
struct lp_lgpu_program *
lp_lgpu_translate_nir(struct nir_shader *nir, unsigned stage);

void lp_lgpu_program_destroy(struct lp_lgpu_program *prog);

#endif
