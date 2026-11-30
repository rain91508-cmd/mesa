/* LGPU RT traversal core. See lp_lgpu_trav.h for the contract and the
 * provenance (a scalar-C transcription of Mesa's lvp ray-query
 * traversal builder). All floating-point expressions follow the
 * builder's operation order exactly; this file must be compiled
 * with FP contraction off (the blocks Makefile does) so the order
 * is preserved bit for bit.
 */

#include "lp_lgpu_trav.h"

#include <float.h>
#include <math.h>
#include <string.h>

/* Node layout (Lavapipe BVH format; blocks/common/lgpu_m5.h pins
 * the same constants for the block build -- duplicated here so this
 * file stays self-contained for the fork copy). */
#define BVH_NODE_TRIANGLE 0u
#define BVH_NODE_INTERNAL 1u
#define BVH_NODE_INSTANCE 2u
#define BVH_NODE_AABB     3u
#define BVH_INVALID_NODE  0xFFFFFFFFu
#define BVH_ROOT_NODE     (40u | BVH_NODE_INTERNAL)

#define GEOM_OPAQUE_BIT        (1u << 31)
#define INST_FORCE_OPAQUE      (1u << 31)
#define INST_NO_FORCE_NOT_OPAQUE (1u << 30)
#define INST_CULL_DISABLE      (1u << 29)
#define INST_FLIP_FACING       (1u << 28)

/* SPIR-V RayFlags bits. */
#define RF_OPAQUE            0x001u
#define RF_NO_OPAQUE         0x002u
#define RF_TERMINATE_ON_FIRST_HIT 0x004u
#define RF_SKIP_CLOSEST_HIT  0x008u
#define RF_CULL_BACK_FACING  0x010u
#define RF_CULL_FRONT_FACING 0x020u
#define RF_CULL_OPAQUE       0x040u
#define RF_CULL_NO_OPAQUE    0x080u
#define RF_SKIP_TRIANGLES    0x100u
#define RF_SKIP_AABBS        0x200u

#define TRAV_STACK_MAX 64

static uint32_t
rd32(const uint8_t *space, uint64_t addr)
{
   uint32_t v;
   memcpy(&v, space + addr, 4);
   return v;
}

static uint64_t
rd64(const uint8_t *space, uint64_t addr)
{
   uint64_t v;
   memcpy(&v, space + addr, 8);
   return v;
}

static float
rdf(const uint8_t *space, uint64_t addr)
{
   float v;
   memcpy(&v, space + addr, 4);
   return v;
}

/* lvp_mul_vec3_mat: result[i] starts at the translation column
 * (origin) or at the j=0 product (direction), then accumulates
 * j = 1, 2 in order. matrix rows are the node's [3][4] rows. */
static void
mul_vec3_mat(const float vec[3], const float m[3][4], int translation,
             float out[3])
{
   for (int i = 0; i < 3; i++) {
      float r = m[i][3];
      for (int j = 0; j < 3; j++) {
         float v = vec[j] * m[i][j];
         r = (translation || j) ? r + v : v;
      }
      out[i] = r;
   }
}

/* lvp_build_intersect_ray_box: both children of one box node.
 * Returns the (nearer-first) child refs; unaccepted children are
 * BVH_INVALID_NODE. */
static void
intersect_ray_box(const uint8_t *space, uint64_t node_addr,
                  const float origin[3], const float dir[3],
                  const float inv_dir_in[3], float ray_tmax,
                  uint32_t out_idx[2])
{
   float distances[2] = { INFINITY, INFINITY };
   uint32_t indices[2] = { BVH_INVALID_NODE, BVH_INVALID_NODE };
   float inv_dir[3];
   for (int c = 0; c < 3; c++)
      inv_dir[c] = (dir[c] == 0.0f) ? FLT_MAX : inv_dir_in[c];

   for (int i = 0; i < 2; i++) {
      uint32_t child = rd32(space, node_addr + 48 + 4 * i);
      float mn[3], mx[3];
      for (int c = 0; c < 3; c++) {
         mn[c] = rdf(space, node_addr + i * 24 + c * 4);
         mx[c] = rdf(space, node_addr + i * 24 + 12 + c * 4);
      }
      int min_x_not_nan = !(mn[0] != mn[0]);
      float bound0[3], bound1[3];
      for (int c = 0; c < 3; c++) {
         bound0[c] = (mn[c] - origin[c]) * inv_dir[c];
         bound1[c] = (mx[c] - origin[c]) * inv_dir[c];
      }
      float tmin = fmaxf(fmaxf(fminf(bound0[0], bound1[0]),
                               fminf(bound0[1], bound1[1])),
                         fminf(bound0[2], bound1[2]));
      float tmax = fminf(fminf(fmaxf(bound0[0], bound1[0]),
                               fmaxf(bound0[1], bound1[1])),
                         fmaxf(bound0[2], bound1[2]));
      if (min_x_not_nan && tmax >= fmaxf(0.0f, tmin) && tmin < ray_tmax) {
         indices[i] = child;
         distances[i] = tmin;
      }
   }
   if (distances[1] < distances[0]) {
      uint32_t t = indices[0];
      indices[0] = indices[1];
      indices[1] = t;
   }
   out_idx[0] = indices[0];
   out_idx[1] = indices[1];
}

static int
intersect_edge(float v0_x, float v0_y, float v1_x, float v1_y)
{
   float t_x = v1_x - v0_x;
   int test_y = (t_x == 0.0f);
   float t_y = v1_y - v0_y;
   return test_y ? (t_y < 0.0f) : (t_x < 0.0f);
}

static int
intersect_vertex(float v0_x, float v1_x, float v2_x)
{
   float edge0 = v1_x - v0_x;
   float edge1 = v2_x - v0_x;
   return (edge0 <= 0.0f) && (edge1 > 0.0f);
}

/* lvp_build_intersect_ray_tri (watertight). Result = (t, det, v, w)
 * with t = INFINITY when there is no intersection. */
static void
intersect_ray_tri(const uint8_t *space, uint64_t node_addr,
                  const float origin[3], const float dir[3],
                  float result[4])
{
   float coords[3][3];
   for (int v = 0; v < 3; v++)
      for (int c = 0; c < 3; c++)
         coords[v][c] = rdf(space, node_addr + v * 12 + c * 4);

   result[0] = INFINITY;
   result[1] = 1.0f;
   result[2] = 0.0f;
   result[3] = 0.0f;

   float abs_dir[3] = { fabsf(dir[0]), fabsf(dir[1]), fabsf(dir[2]) };
   int kz = (abs_dir[0] >= abs_dir[1])
               ? ((abs_dir[0] >= abs_dir[2]) ? 0 : 2)
               : ((abs_dir[1] >= abs_dir[2]) ? 1 : 2);
   int kx = (kz + 1) % 3;
   int ky = (kx + 1) % 3;
   if (dir[kz] < 0.0f) {
      int t = kx;
      kx = ky;
      ky = t;
   }

   float sz = 1.0f / dir[kz];
   float sx = dir[kx] * sz;
   float sy = dir[ky] * sz;

   float va[3], vb[3], vc[3];
   for (int c = 0; c < 3; c++) {
      va[c] = coords[0][c] - origin[c];
      vb[c] = coords[1][c] - origin[c];
      vc[c] = coords[2][c] - origin[c];
   }

   float ax = va[kx] - sx * va[kz];
   float ay = va[ky] - sy * va[kz];
   float bx = vb[kx] - sx * vb[kz];
   float by = vb[ky] - sy * vb[kz];
   float cx = vc[kx] - sx * vc[kz];
   float cy = vc[ky] - sy * vc[kz];

   float u = cx * by - cy * bx;
   float v = ax * cy - ay * cx;
   float w = bx * ay - by * ax;

   int cond_back = (u < 0.0f) || (v < 0.0f) || (w < 0.0f);
   int cond_front = (u > 0.0f) || (v > 0.0f) || (w > 0.0f);
   int cond = !(cond_back && cond_front);

   int is_edge_a = (u == 0.0f);
   int is_edge_b = (v == 0.0f);
   int is_edge_c = (w == 0.0f);
   if (is_edge_a || is_edge_b || is_edge_c) {
      int ie = cond;
      int ie_a = is_edge_a && intersect_edge(bx, by, cx, cy);
      int ie_b = is_edge_b && intersect_edge(cx, cy, ax, ay);
      int ie_c = is_edge_c && intersect_edge(ax, ay, bx, by);
      ie = ie && (ie_a || ie_b || ie_c);

      int is_vertex_a = is_edge_b && is_edge_c;
      int is_vertex_b = is_edge_a && is_edge_c;
      int is_vertex_c = is_edge_a && is_edge_b;
      int iv_a = is_vertex_a && intersect_vertex(ax, bx, cx);
      int iv_b = is_vertex_b && intersect_vertex(bx, cx, ax);
      int iv_c = is_vertex_c && intersect_vertex(cx, ax, bx);
      int is_vertex = is_vertex_a || is_vertex_b || is_vertex_c;
      int iv = iv_a || iv_b || iv_c;
      iv = (!is_vertex) || iv;
      ie = ie && iv;
      cond = ie;
   }

   if (cond) {
      float det = u + (v + w);
      float az = sz * va[kz];
      float bz = sz * vb[kz];
      float cz = sz * vc[kz];
      float t = (u * az + v * bz) + w * cz;
      float sign = (det > 0.0f) ? 1.0f : (det < 0.0f) ? -1.0f : 0.0f;
      float t_signed = sign * t;
      if (!(t_signed < 0.0f)) {
         result[0] = t / det;
         result[1] = det;
         result[2] = v / det;
         result[3] = w / det;
      }
   }
}

static int
hit_is_opaque(uint32_t geometry_id_and_flags, uint32_t sbt_offset_and_flags,
              uint32_t flags)
{
   int opaque =
      ((geometry_id_and_flags | sbt_offset_and_flags) >= 0xC0000000u);
   if (flags & RF_OPAQUE)
      opaque = 1;
   if (flags & RF_NO_OPAQUE)
      opaque = 0;
   return opaque;
}

int
lp_lgpu_trav_query(const uint8_t *space, uint64_t tlas,
                const float origin_in[3], const float dir_in[3],
                float tmin, float tmax_in, uint32_t flags,
                uint32_t cull_mask, struct lgpu_trav_hit *out,
                struct lgpu_trav_stats *stats)
{
   memset(out, 0, sizeof(*out));
   out->t = tmax_in;

   const int force_opaque = (flags & RF_OPAQUE) != 0;
   (void)force_opaque;  /* folded into hit_is_opaque */
   const int no_cull_front = (flags & RF_CULL_FRONT_FACING) == 0;
   const int no_cull_back = (flags & RF_CULL_BACK_FACING) == 0;
   const int no_cull_opaque = (flags & RF_CULL_OPAQUE) == 0;
   const int no_cull_no_opaque = (flags & RF_CULL_NO_OPAQUE) == 0;
   const int no_skip_triangles = (flags & RF_SKIP_TRIANGLES) == 0;
   const int no_skip_aabbs = (flags & RF_SKIP_AABBS) == 0;
   const int terminate = (flags & RF_TERMINATE_ON_FIRST_HIT) != 0;

   uint64_t root_base = tlas;
   uint64_t bvh_base = tlas;
   uint32_t current_node = BVH_ROOT_NODE;
   uint32_t stack[TRAV_STACK_MAX];
   int stack_ptr = 0;
   int stack_base = -1;

   float origin[3] = { origin_in[0], origin_in[1], origin_in[2] };
   float dir[3] = { dir_in[0], dir_in[1], dir_in[2] };
   float inv_dir[3];
   for (int c = 0; c < 3; c++)
      inv_dir[c] = 1.0f / dir[c];

   /* Committed-closest state. */
   float closest_t = tmax_in;
   float closest_u = 0.0f, closest_v = 0.0f;
   uint32_t closest_prim = 0, closest_geom_flags = 0;
   int closest_front = 0, closest_hit = 0;
   uint64_t closest_instance_addr = 0;

   /* Candidate-side state (the lowerer's candidate vars): the
    * instance most recently descended into and its sbt word. */
   uint64_t cand_instance_addr = 0;
   uint32_t sbt_offset_and_flags = 0;

   for (;;) {
      if (current_node == BVH_INVALID_NODE) {
         if (stack_ptr == 0)
            break;
         if (stack_base >= stack_ptr) {
            stack_base = -1;
            bvh_base = root_base;
            for (int c = 0; c < 3; c++) {
               origin[c] = origin_in[c];
               dir[c] = dir_in[c];
               inv_dir[c] = 1.0f / dir_in[c];
            }
         }
         current_node = stack[--stack_ptr];
      }

      uint32_t node = current_node;
      current_node = BVH_INVALID_NODE;
      uint64_t node_addr = bvh_base + (node & ~3u);
      uint32_t node_type = node & 3u;

      if (node_type == BVH_NODE_INTERNAL) {
         uint32_t res[2];
         if (stats)
            stats->box_tests++;
         intersect_ray_box(space, node_addr, origin, dir, inv_dir,
                           closest_t, res);
         current_node = res[0];
         if (res[1] != BVH_INVALID_NODE) {
            if (stack_ptr >= TRAV_STACK_MAX)
               return LGPU_TRAV_BAD_STACK;
            stack[stack_ptr++] = res[1];
         }
      } else if (node_type == BVH_NODE_INSTANCE) {
         cand_instance_addr = node_addr;
         uint32_t cam = rd32(space, node_addr + 8);
         uint32_t sbt = rd32(space, node_addr + 12);
         sbt_offset_and_flags = sbt;
         if ((cam & (cull_mask << 24)) < (1u << 24))
            continue;
         if (stats)
            stats->instance_nodes++;
         bvh_base = rd64(space, node_addr);
         stack_base = stack_ptr;
         current_node = BVH_ROOT_NODE;
         float wto[3][4];
         for (int i = 0; i < 3; i++)
            for (int j = 0; j < 4; j++)
               wto[i][j] = rdf(space, node_addr + 16 + i * 16 + j * 4);
         float o2[3], d2[3];
         mul_vec3_mat(origin_in, wto, 1, o2);
         mul_vec3_mat(dir_in, wto, 0, d2);
         for (int c = 0; c < 3; c++) {
            origin[c] = o2[c];
            dir[c] = d2[c];
            inv_dir[c] = 1.0f / d2[c];
         }
      } else if (node_type == BVH_NODE_AABB) {
         uint32_t gflags = rd32(space, node_addr + 28);
         int opaque = hit_is_opaque(gflags, sbt_offset_and_flags, flags);
         int not_cull = (opaque ? no_cull_opaque : no_cull_no_opaque) &&
                        no_skip_aabbs;
         if (!not_cull)
            continue;
         /* A candidate AABB stops the query in the source
          * semantics (the shader would generate the intersection);
          * outside the pinned one-shot subset. */
         out->hit_word = 2;
         out->primitive_id = rd32(space, node_addr + 24);
         out->geometry_id = gflags & 0xFFFFFFu;
         out->instance_node_off =
            cand_instance_addr ? (uint32_t)(cand_instance_addr - tlas) : 0;
         out->instance_custom_index =
            cand_instance_addr
               ? (rd32(space, cand_instance_addr + 8) & 0xFFFFFFu)
               : 0;
         return LGPU_TRAV_CANDIDATE;
      } else {  /* BVH_NODE_TRIANGLE */
         float result[4];
         if (stats)
            stats->tri_tests++;
         intersect_ray_tri(space, node_addr, origin, dir, result);
         float t = result[0];
         if (!(t < closest_t))
            continue;
         int frontface = (result[1] > 0.0f);
         if (sbt_offset_and_flags & INST_FLIP_FACING)
            frontface ^= 1;
         int facing_ok = frontface ? no_cull_front : no_cull_back;
         int not_cull = no_skip_triangles &&
                        (facing_ok ||
                         (sbt_offset_and_flags & INST_CULL_DISABLE));
         if (!(tmin < t) || !not_cull)
            continue;
         uint32_t gflags = rd32(space, node_addr + 44);
         int opaque = hit_is_opaque(gflags, sbt_offset_and_flags, flags);
         int class_ok = opaque ? no_cull_opaque : no_cull_no_opaque;
         if (!class_ok)
            continue;
         if (!opaque) {
            /* Non-committed candidate: the shader would confirm or
             * re-proceed; outside the pinned one-shot subset. */
            out->hit_word = 1;
            out->t = t;
            out->bary_u = result[2];
            out->bary_v = result[3];
            out->primitive_id = rd32(space, node_addr + 40);
            out->geometry_id = gflags & 0xFFFFFFu;
            out->instance_node_off =
               cand_instance_addr ? (uint32_t)(cand_instance_addr - tlas)
                                  : 0;
            out->instance_custom_index =
               cand_instance_addr
                  ? (rd32(space, cand_instance_addr + 8) & 0xFFFFFFu)
                  : 0;
            if (frontface)
               out->hit_word |= 0x100u;
            return LGPU_TRAV_CANDIDATE;
         }
         /* Opaque: commit immediately (copy candidate to closest). */
         closest_hit = 1;
         closest_t = t;
         closest_u = result[2];
         closest_v = result[3];
         closest_prim = rd32(space, node_addr + 40);
         closest_geom_flags = gflags;
         closest_front = frontface;
         closest_instance_addr = cand_instance_addr;
         if (terminate)
            break;
      }
   }

   if (closest_hit) {
      out->hit_word = 1 | (closest_front ? 0x100u : 0u);
      out->t = closest_t;
      out->bary_u = closest_u;
      out->bary_v = closest_v;
      out->primitive_id = closest_prim;
      out->geometry_id = closest_geom_flags & 0xFFFFFFu;
      out->instance_node_off =
         closest_instance_addr
            ? (uint32_t)(closest_instance_addr - tlas)
            : 0;
      out->instance_custom_index =
         closest_instance_addr
            ? (rd32(space, closest_instance_addr + 8) & 0xFFFFFFu)
            : 0;
   }
   return LGPU_TRAV_OK;
}
