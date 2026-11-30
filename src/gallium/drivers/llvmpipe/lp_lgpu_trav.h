/* LGPU RT traversal core: one ray query run to completion against a
 * Lavapipe-format acceleration structure.
 *
 * This file (with lgpu_trav.c) is the traversal semantics of the
 * LGPU RT block, transcribed from Mesa's own ray-query traversal
 * builder (src/gallium/frontends/lavapipe/nir/
 * lvp_nir_ray_tracing.c + the candidate handling of
 * lvp_nir_lower_ray_queries.c) into scalar C, operation by
 * operation, in the builder's order. It is shared verbatim between:
 *
 *   - the RT block process (blocks/rt/), where `space` is the GPU
 *     space mapping and all addresses are GPU-space offsets, and
 *   - the fork's capture-time trace service (lp_lgpu_fs.c), where
 *     `space` is NULL and all addresses are process addresses (the
 *     lvp form: node refs are offsets within an AS buffer whose
 *     base is passed in, the instance bvh_ptr is absolute).
 *
 * The block copy in blocks/rt/ is authoritative; the fork carries
 * an identical copy (the M2 TEX pattern).
 *
 * Function list (the RT block's whole contract): BVH node fetch,
 * box (dual-AABB) test, watertight triangle test, instance
 * transform, traversal stack management, committed-closest-hit and
 * TerminateOnFirstHit semantics. Nothing else.
 *
 * Subset (pinned at M5, E-M5-1): the query must be one that runs to
 * completion in one pass -- every accepted triangle hit commits
 * immediately (the opaque path). If traversal reaches a candidate
 * that would NOT commit (a non-opaque triangle hit or an AABB
 * leaf), the query stops and reports LGPU_TRAV_CANDIDATE; callers
 * treat that as outside the pinned subset.
 */
#ifndef LGPU_TRAV_H
#define LGPU_TRAV_H

#include <stdint.h>

/* Committed hit record: the trace.query summary layout (E-M5-1). */
struct lgpu_trav_hit {
  uint32_t hit_word;   /* bits [1:0]: 0 none / 1 triangle / 2 AABB;
                          bit 8: front-face */
  float t;             /* committed t; the query tmax on a miss */
  float bary_u;
  float bary_v;
  uint32_t primitive_id;
  uint32_t geometry_id;           /* & 0xFFFFFF */
  uint32_t instance_custom_index; /* & 0xFFFFFF */
  uint32_t instance_node_off;     /* instance node offset within the
                                     TLAS buffer; 0 on a miss */
};

struct lgpu_trav_stats {
  uint64_t box_tests;
  uint64_t tri_tests;
  uint64_t instance_nodes;
};

#define LGPU_TRAV_OK        0
#define LGPU_TRAV_CANDIDATE 1  /* stopped at a non-committed candidate */
#define LGPU_TRAV_BAD_STACK 2  /* traversal stack overflow (defensive;
                                  unreachable for valid bounded-depth
                                  BVHs) */

/* Run one query. `space` is the base such that space[addr] reads
 * the byte at address `addr` for every address the AS uses (GPU
 * space base for the block; NULL for process addresses in the
 * fork). `tlas` is the TLAS buffer's base address in the same
 * space. flags/cull_mask are the SPIR-V ray-query values. */
int lp_lgpu_trav_query(const uint8_t *space, uint64_t tlas,
                    const float origin[3], const float dir[3],
                    float tmin, float tmax, uint32_t flags,
                    uint32_t cull_mask, struct lgpu_trav_hit *out,
                    struct lgpu_trav_stats *stats);

#endif
