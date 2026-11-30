/*
 * lp_lgpu_tex.h — LGPU sim texture sampling service (Mesa LGPU sim, S3).
 *
 * JIT-compiles small wrapper functions around gallivm's classic
 * resources-path sampling codegen (lp_build_sample_soa_code) so the
 * scalar Xlgpu interpreter's FS shim can sample textures through
 * exactly the code the native llvmpipe JIT uses, driven by the
 * per-draw lp_jit_resources and the variant's static states.
 */

#ifndef LP_LGPU_TEX_H
#define LP_LGPU_TEX_H

struct lp_jit_resources;
struct lp_static_sampler_state;
struct lp_static_texture_state;

/* One sampling call: coords is SoA [4][8] (raw int bits for fetch
 * keys), lod is [8] (read only for BIAS/EXPLICIT keys, may be NULL
 * otherwise), out is SoA [4][8]. The vector length baked into the JIT
 * function is MIN2(lp_native_vector_width / 32, 16) == 8 on the
 * reference host; lp_lgpu_tex_vector_length() exposes it. */
typedef void (*lp_lgpu_sample_fn)(const struct lp_jit_resources *res,
                                  const float *coords,
                                  const float *lod,
                                  float *out);

/* Process-lifetime cache, keyed by (memcmp of both static states,
 * sample_key, tex_unit, samp_unit). The cache is a fixed-size
 * table (LP_LGPU_TEX_CACHE_SIZE entries, a build-time parameter
 * defined in lp_lgpu_tex.c); returns NULL on build failure or when
 * the table is full. */
lp_lgpu_sample_fn
lp_lgpu_tex_get_fn(const struct lp_static_texture_state *tex_state,
                   const struct lp_static_sampler_state *samp_state,
                   unsigned sample_key,
                   unsigned tex_unit, unsigned samp_unit);

unsigned lp_lgpu_tex_vector_length(void);

#endif
