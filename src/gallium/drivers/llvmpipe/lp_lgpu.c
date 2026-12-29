/*
 * lp_lgpu.c -- LGPU_SIM environment flag, the GPU address-space
 * registry, the descriptor-set shadow machinery, the per-launch
 * region-table builder and the shims' shared atomic provider
 * (Mesa LGPU sim plan; ISA spec section 6; Landing 1).
 *
 * Reconstruction note (2026-12-13): the Landing-1 version of this
 * file was lost to an accidental `git checkout` of uncommitted
 * work during defect-14 diagnosis. This file was reconstructed
 * from the header contracts, the surviving callers, the defect
 * records and the disassembly of the pre-loss build, and the
 * reconstruction was re-verified against the full close-out
 * gates. See the Landing 1 record under docs/records/ in the
 * lgpu repo.
 */

#include "lp_lgpu.h"
#include "lp_lgpu_interp.h"

#include "gallivm/lp_bld_init.h"

#include "util/simple_mtx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static uint64_t lp_lgpu_resolve_bvh_addr(uint64_t addr);

bool
lp_lgpu_sim_enabled(void)
{
   /* Read once and cached. The benign race on first use can only ever
    * compute the same value twice. */
   static int cached = -1;
   if (cached < 0) {
      cached = getenv("LGPU_SIM") != NULL ? 1 : 0;
      if (cached)
         lp_build_set_bvh_addr_resolver(lp_lgpu_resolve_bvh_addr);
   }
   return cached != 0;
}

static bool
lgpu_debug_enabled(void)
{
   static int cached = -1;
   if (cached < 0)
      cached = getenv("LGPU_DEBUG") != NULL ? 1 : 0;
   return cached != 0;
}

/* ------------------------------------------------------------------ */
/* GPU address-space registry (ISA spec section 6).                  */
/*                                                                   */
/* One 32-bit GPU address space [LP_LGPU_GPU_SPACE_BASE,             */
/* LP_LGPU_GPU_SPACE_END) backs every shader-visible object; the     */
/* SLM aperture sits directly above it. The registry assigns GPU     */
/* ranges by bump allocation in registration order and never frees   */
/* them, so a GPU address, once handed out (a BDA return, a param    */
/* block field, a descriptor shadow word), names the same host       */
/* range for the life of the process.                                */
/* ------------------------------------------------------------------ */

#define LP_LGPU_GPU_SPACE_BASE 0x40000000u
#define LP_LGPU_GPU_SPACE_END  LP_LGPU_SLM_APERTURE_BASE
#define LP_LGPU_GPU_ALIGN      256u

struct lgpu_reg_entry {
   const uint8_t *host;
   uint32_t size;
   uint32_t span;  /**< size aligned up to LP_LGPU_GPU_ALIGN */
   uint32_t gpu;
};

static simple_mtx_t lgpu_reg_lock;
static struct lgpu_reg_entry *lgpu_reg;
static unsigned lgpu_reg_n;
static unsigned lgpu_reg_cap;
static uint32_t lgpu_reg_next = LP_LGPU_GPU_SPACE_BASE;

/* Address-stable mirror of the registry in warp region form,
 * one entry per registry entry in the same (GPU-base-sorted)
 * order. Warps binary-search it directly: lp_lgpu_launch_add_all
 * snapshots it by reference (base pointer + count under the
 * lock), so a launch's table costs O(1) however large the
 * registry grows -- whole-array descriptor publishes and
 * long processes grow it past any fixed launch table, and
 * copying it per launch was quadratic in launches x registry
 * size (diverged-79).
 * Virtual space is reserved for the most entries the GPU space
 * can hold (3 GiB / 256 B align ~= 12.5M); pages commit on
 * first write. Entries are written under lgpu_reg_lock before
 * the count that publishes them is visible to a snapshot, and
 * never move or change afterwards except the tail entry's
 * size, which only grows over the same host range (a warp
 * reading the old or new size is byte-correct for every
 * address valid under either). Reservation failure leaves the
 * mirror NULL and add_all falls back to copying into the
 * launch append table, with its cap. */
#define LGPU_REG_REGIONS_MAX (16u << 20)
static struct lp_lgpu_region *lgpu_reg_regions;
static bool lgpu_reg_regions_failed;

/* Caller holds lgpu_reg_lock. */
static bool
lgpu_reg_regions_ensure(void)
{
   if (lgpu_reg_regions)
      return true;
   if (lgpu_reg_regions_failed)
      return false;
   void *p = mmap(NULL,
                  (size_t)LGPU_REG_REGIONS_MAX *
                     sizeof(struct lp_lgpu_region),
                  PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS
#ifdef MAP_NORESERVE
                     | MAP_NORESERVE
#endif
                  ,
                  -1, 0);
   if (p == MAP_FAILED) {
      lgpu_reg_regions_failed = true;
      return false;
   }
   lgpu_reg_regions = p;
   return true;
}

/* Host-page hash over the registry (handle-chain admission,
 * 2026-12-24): a whole-array dynamic run publishes thousands of
 * element entries per launch, and each publication assigns the
 * element's base through the registry; the linear containment
 * scan made that quadratic in the registry size (a
 * descriptor_indexing frame-sized array against a registry of
 * its own thousands of images, rebuilt per FS stamp).  Entries
 * are indexed by every 64KiB host page they span; entries
 * spanning more than 256 pages ride a short always-scanned
 * list.  Lookup preserves the linear scan's semantics exactly:
 * among containing entries the earliest registered wins. */
#define LGPU_REG_PAGE_SHIFT 16
#define LGPU_REG_HASH_BITS 14
#define LGPU_REG_HASH_SIZE (1u << LGPU_REG_HASH_BITS)
#define LGPU_REG_BIG_PAGES 256
struct lgpu_reg_hash_node {
   uint32_t entry;
   int32_t next;
};
static int32_t lgpu_reg_hash[LGPU_REG_HASH_SIZE];
static struct lgpu_reg_hash_node *lgpu_reg_nodes;
static unsigned lgpu_reg_n_nodes;
static unsigned lgpu_reg_cap_nodes;
static uint32_t *lgpu_reg_big;
static unsigned lgpu_reg_n_big;
static unsigned lgpu_reg_cap_big;
static int lgpu_reg_hash_state; /* 0 uninit, 1 on, -1 off (alloc failure) */

static unsigned
lgpu_reg_hash_bucket(uintptr_t page)
{
   return (unsigned)((page * 0x9E3779B97F4A7C15ull) >>
                     (64 - LGPU_REG_HASH_BITS));
}

/* Index entry idx for host pages [first_page, last_page].
 * Caller holds lgpu_reg_lock.  Allocation failure leaves the
 * entry unindexed and flips the whole registry back to linear
 * scans (lgpu_reg_hash_init false with nodes present is the
 * fallback state; correctness never depends on the hash). */
static void
lgpu_reg_index_pages(uint32_t idx, uintptr_t first_page,
                     uintptr_t last_page)
{
   if (lgpu_reg_hash_state < 0)
      return;
   if (lgpu_reg_hash_state == 0) {
      for (unsigned i = 0; i < LGPU_REG_HASH_SIZE; i++)
         lgpu_reg_hash[i] = -1;
      lgpu_reg_hash_state = 1;
   }
   if (last_page - first_page + 1 > LGPU_REG_BIG_PAGES) {
      if (lgpu_reg_n_big == lgpu_reg_cap_big) {
         const unsigned cap = lgpu_reg_cap_big
            ? lgpu_reg_cap_big * 2 : 64;
         uint32_t *grown = realloc(lgpu_reg_big,
                                   cap * sizeof(*grown));
         if (!grown) {
            lgpu_reg_hash_state = -1;
            return;
         }
         lgpu_reg_big = grown;
         lgpu_reg_cap_big = cap;
      }
      lgpu_reg_big[lgpu_reg_n_big++] = idx;
      return;
   }
   for (uintptr_t page = first_page; page <= last_page; page++) {
      if (lgpu_reg_n_nodes == lgpu_reg_cap_nodes) {
         const unsigned cap = lgpu_reg_cap_nodes
            ? lgpu_reg_cap_nodes * 2 : 4096;
         struct lgpu_reg_hash_node *grown =
            realloc(lgpu_reg_nodes, cap * sizeof(*grown));
         if (!grown) {
            lgpu_reg_hash_state = -1;
            return;
         }
         lgpu_reg_nodes = grown;
         lgpu_reg_cap_nodes = cap;
      }
      const unsigned b = lgpu_reg_hash_bucket(page);
      lgpu_reg_nodes[lgpu_reg_n_nodes].entry = idx;
      lgpu_reg_nodes[lgpu_reg_n_nodes].next = lgpu_reg_hash[b];
      lgpu_reg_hash[b] = (int32_t)lgpu_reg_n_nodes++;
   }
}

static void
lgpu_reg_index_entry(uint32_t idx)
{
   const struct lgpu_reg_entry *e = &lgpu_reg[idx];
   if (!e->size)
      return;
   lgpu_reg_index_pages(idx,
                        (uintptr_t)e->host >> LGPU_REG_PAGE_SHIFT,
                        ((uintptr_t)e->host + e->size - 1) >>
                           LGPU_REG_PAGE_SHIFT);
}

static uint32_t
lgpu_align_up(uint32_t v, uint32_t align)
{
   return (v + align - 1) & ~(align - 1);
}

/* The earliest-registered entry containing [host, host+size)
 * (size 0: containing host), or NULL.  Caller holds
 * lgpu_reg_lock. */
static struct lgpu_reg_entry *
lgpu_reg_find_range(const uint8_t *host, size_t size)
{
   struct lgpu_reg_entry *best = NULL;
   unsigned best_i = 0;
   if (lgpu_reg_hash_state > 0) {
      const unsigned b = lgpu_reg_hash_bucket(
         (uintptr_t)host >> LGPU_REG_PAGE_SHIFT);
      for (int32_t n = lgpu_reg_hash[b]; n >= 0;
           n = lgpu_reg_nodes[n].next) {
         const unsigned i = lgpu_reg_nodes[n].entry;
         if (best && i >= best_i)
            continue;
         struct lgpu_reg_entry *e = &lgpu_reg[i];
         if (host >= e->host &&
             (size_t)(host - e->host) < e->size &&
             (size == 0 ||
              (size_t)(host - e->host) + size <= e->size)) {
            best = e;
            best_i = i;
         }
      }
      for (unsigned k = 0; k < lgpu_reg_n_big; k++) {
         const unsigned i = lgpu_reg_big[k];
         if (best && i >= best_i)
            continue;
         struct lgpu_reg_entry *e = &lgpu_reg[i];
         if (host >= e->host &&
             (size_t)(host - e->host) < e->size &&
             (size == 0 ||
              (size_t)(host - e->host) + size <= e->size)) {
            best = e;
            best_i = i;
         }
      }
      return best;
   }
   for (unsigned i = 0; i < lgpu_reg_n; i++) {
      struct lgpu_reg_entry *e = &lgpu_reg[i];
      if (host >= e->host &&
          (size_t)(host - e->host) < e->size &&
          (size == 0 ||
           (size_t)(host - e->host) + size <= e->size))
         return e;
   }
   return NULL;
}

static struct lgpu_reg_entry *
lgpu_reg_find(const uint8_t *host)
{
   return lgpu_reg_find_range(host, 0);
}

/* Assign-or-return the GPU address of a host range. With
 * out_host/out_size, also returns the registered region the
 * address belongs to (the full registered extent, which may
 * extend beyond the requested range), copied out under the lock:
 * the entry array reallocs as it grows, so an entry pointer
 * escaping the lock is a use-after-free under concurrent
 * launches (L5 poison hole).  Returns 0 when no address can be
 * assigned.
 *
 * Earliest-containing wins (audit, L5): entries are never
 * invalidated, so under host-address reuse an assign can return
 * a GPU address first handed out for a freed range now naming
 * the reused bytes.  That is byte-correct for the live range
 * (the region maps to the current host bytes at the same
 * offset) and it is what keeps one host object at one GPU
 * address for descriptor/BDA equality; switching to
 * latest-containing would move a live object's address as
 * overlapping registrations arrive.  The residual hazard is a
 * stale embedded GPU address (shadow word, SBT, AS instance)
 * aliasing whatever reused its host range -- no registry-local
 * fix exists without invalidation hooks on free, which the
 * allocator paths do not offer; the shadow generation tag
 * below removes the stale-shadow source, and the debug log at
 * the overlap-new-entry path marks reuse onsets. */
static uint32_t
lgpu_reg_assign(const uint8_t *host, size_t size,
                const uint8_t **out_host, uint32_t *out_size)
{
   if (out_host)
      *out_host = NULL;
   if (out_size)
      *out_size = 0;
   if (!host)
      return 0;
   if ((uintptr_t)host >= LP_LGPU_GPU_SPACE_BASE &&
       (uintptr_t)host < LP_LGPU_GPU_SPACE_END) {
      /* A value inside the GPU address space is a GPU address,
       * never a host range to register: a caller handing one
       * here has confused the two forms (the
       * device_address-commands AS va reaching
       * GetAccelerationStructureDeviceAddress), and registering
       * it would create a region whose host backing is the GPU
       * address itself, faulting every later translation into
       * it on the GPU address as a host pointer.  Refuse the
       * assign (callers account it as a publish refusal or fall
       * back to the value they already hold, which is the
       * correct app-visible form); lp_lgpu_gpu_addr_for below
       * is the identity for a registered GPU address. */
      if (lgpu_debug_enabled())
         fprintf(stderr, "lp_lgpu: registry assign refused for "
                         "GPU-form value %p size %zu\n",
                 (const void *)host, size);
      return 0;
   }
   simple_mtx_lock(&lgpu_reg_lock);
   {
      struct lgpu_reg_entry *e = lgpu_reg_find_range(host, size);
      if (e) {
         if (out_host)
            *out_host = e->host;
         if (out_size)
            *out_size = e->size;
         const uint32_t gpu = e->gpu + (uint32_t)(host - e->host);
         simple_mtx_unlock(&lgpu_reg_lock);
         return gpu;
      }
   }
   struct lgpu_reg_entry *e = lgpu_reg_find(host);
   if (e && size > 0) {
      const uint32_t off = (uint32_t)(host - e->host);
      if (off + size > e->size &&
          (off + size <= e->span ||
           e->gpu + e->span == lgpu_reg_next)) {
         /* The containing entry grows to cover the range: within
          * its span the GPU space is already reserved for it, and
          * the tail entry may also grow into unassigned space.
          * Growing keeps one GPU address for the bytes.  The
          * within-span case is the sub-element descriptor: a
          * 1-3 byte uniform buffer registers at its true size,
          * its descriptor note extent rounds up to one element
          * (num_elements 1, note size 4), and the shadow names
          * this entry's address (gpu_addr_of first, for address
          * equality) -- so the robust load of that element,
          * which native serves from the host word, faulted in
          * the interpreter against the 1-3 byte region and the
          * warp's stores never ran (robustness oob_uniform_read
          * range_1/3_bytes, first/fresh-address occurrence in a
          * process; later occurrences reused a host address an
          * earlier sized assign had already registered at 4
          * bytes and passed).  Registering an overlapping entry
          * instead, as before, backs the extent only at the new
          * entry's address, not at the address the shadow
          * published. */
         uint32_t grown = lgpu_align_up((uint32_t)(off + size),
                                        LP_LGPU_GPU_ALIGN);
         if (grown < e->span)
            grown = e->span;
         if (e->gpu + grown < LP_LGPU_GPU_SPACE_END) {
            const uintptr_t old_last =
               ((uintptr_t)e->host + e->size - 1) >>
                  LGPU_REG_PAGE_SHIFT;
            const bool tail = e->gpu + e->span == lgpu_reg_next;
            e->size = (uint32_t)(off + size);
            e->span = grown;
            if (lgpu_reg_regions)
               lgpu_reg_regions[e - lgpu_reg].size = e->size;
            if (tail)
               lgpu_reg_next = e->gpu + grown;
            const uintptr_t new_last =
               ((uintptr_t)e->host + e->size - 1) >>
                  LGPU_REG_PAGE_SHIFT;
            if (new_last > old_last)
               lgpu_reg_index_pages((uint32_t)(e - lgpu_reg),
                                    old_last + 1, new_last);
            if (out_host)
               *out_host = e->host;
            if (out_size)
               *out_size = e->size;
            const uint32_t gpu = e->gpu + off;
            simple_mtx_unlock(&lgpu_reg_lock);
            return gpu;
         }
      }
   }
   if (size == 0 || size > LP_LGPU_GPU_SPACE_END - LP_LGPU_GPU_SPACE_BASE) {
      simple_mtx_unlock(&lgpu_reg_lock);
      return 0;
   }
   if (e && lgpu_debug_enabled())
      /* A containing entry exists but cannot grow to cover the
       * range: a new overlapping entry is
       * about to be registered.  Under host reuse this is the
       * onset shape (a stale small range inside a live larger
       * object); earliest-containing keeps naming the stale
       * entry for subranges it covers. */
      fprintf(stderr, "lp_lgpu: registry overlap: host %p size "
                      "%zu inside entry host %p size %u gpu "
                      "0x%x, registering new entry\n",
              (const void *)host, size, (const void *)e->host,
              e->size, e->gpu);
   const uint32_t gpu = lgpu_reg_next;
   const uint32_t span = lgpu_align_up((uint32_t)size, LP_LGPU_GPU_ALIGN);
   if (gpu + span >= LP_LGPU_GPU_SPACE_END) {
      fprintf(stderr, "lp_lgpu: GPU address space exhausted "
              "(%zu bytes at %p unassigned)\n", size, (const void *)host);
      simple_mtx_unlock(&lgpu_reg_lock);
      return 0;
   }
   if (lgpu_reg_n == lgpu_reg_cap) {
      const unsigned cap = lgpu_reg_cap ? lgpu_reg_cap * 2 : 256;
      struct lgpu_reg_entry *grown =
         realloc(lgpu_reg, cap * sizeof(*grown));
      if (!grown) {
         simple_mtx_unlock(&lgpu_reg_lock);
         return 0;
      }
      lgpu_reg = grown;
      lgpu_reg_cap = cap;
   }
   (void)lgpu_reg_regions_ensure();
   e = &lgpu_reg[lgpu_reg_n++];
   e->host = host;
   e->size = (uint32_t)size;
   e->span = span;
   e->gpu = gpu;
   if (lgpu_reg_regions &&
       (unsigned)(e - lgpu_reg) < LGPU_REG_REGIONS_MAX) {
      struct lp_lgpu_region *r =
         &lgpu_reg_regions[e - lgpu_reg];
      r->base = gpu;
      r->size = (uint32_t)size;
      r->host = host;
   }
   lgpu_reg_next = gpu + span;
   lgpu_reg_index_entry((uint32_t)(e - lgpu_reg));
   if (out_host)
      *out_host = e->host;
   if (out_size)
      *out_size = e->size;
   simple_mtx_unlock(&lgpu_reg_lock);
   return gpu;
}

uint32_t
lp_lgpu_gpu_addr_for(const void *host_, size_t size)
{
   /* Identity for an already-GPU-form value naming a
    * registered range: the app-visible address of those bytes
    * is the value itself.  An unregistered value inside the
    * GPU space falls through to the assign refusal above. */
   if ((uintptr_t)host_ >= LP_LGPU_GPU_SPACE_BASE &&
       (uintptr_t)host_ < LP_LGPU_GPU_SPACE_END &&
       lp_lgpu_host_addr_for((uint32_t)(uintptr_t)host_))
      return (uint32_t)(uintptr_t)host_;
   return lgpu_reg_assign((const uint8_t *)host_, size, NULL, NULL);
}

void *
lp_lgpu_host_addr_for(uint32_t gpu_addr)
{
   void *out = NULL;
   simple_mtx_lock(&lgpu_reg_lock);
   /* Entries are bump-allocated in GPU order with disjoint
    * spans, so the containing entry, if any, is the last one
    * whose base is at or below the address. */
   unsigned lo = 0, hi = lgpu_reg_n;
   while (lo < hi) {
      const unsigned mid = lo + (hi - lo) / 2;
      if (lgpu_reg[mid].gpu <= gpu_addr)
         lo = mid + 1;
      else
         hi = mid;
   }
   if (lo > 0) {
      const struct lgpu_reg_entry *e = &lgpu_reg[lo - 1];
      if (gpu_addr - e->gpu < e->size)
         out = (void *)(e->host + (gpu_addr - e->gpu));
   }
   simple_mtx_unlock(&lgpu_reg_lock);
   return out;
}

/* Native-traversal side of resolve_bvh_addr_lvp: a BVH instance
 * pointer in GPU form (<= 32 bits, inside a registered range) maps
 * back to its host pointer; anything else (a real host address,
 * sim off -- the resolver is only registered then) is identity.
 * An unregistered <=32-bit value stays identity too: it was never a
 * GPU address this process handed out, and native traversal faults
 * on it exactly as it would have without the intrinsic. */
static uint64_t
lp_lgpu_resolve_bvh_addr(uint64_t addr)
{
   if (addr > UINT32_MAX)
      return addr;
   void *host = lp_lgpu_host_addr_for((uint32_t)addr);
   return host ? (uint64_t)(uintptr_t)host : addr;
}

void
lp_lgpu_note_buffer(const void *map, size_t size)
{
   if (!lp_lgpu_sim_enabled() || !map || size == 0)
      return;
   (void)lp_lgpu_gpu_addr_for(map, size);
}

uint32_t
lp_lgpu_gpu_addr_of(const void *host_)
{
   const uint8_t *host = (const uint8_t *)host_;
   if (!host)
      return 0;
   uint32_t gpu = 0;
   simple_mtx_lock(&lgpu_reg_lock);
   /* The containing entry with the largest remaining extent,
    * not the earliest registered (descriptor_heap chunk
    * context): registry entries are never invalidated when a
    * host allocation is freed and its address reused, so the
    * earliest entry naming a reused address can be a stale
    * small range (a prior case's heap copy or descriptor
    * record) while the live object's own registration carries
    * its true size.  Every candidate maps to the same current
    * host bytes; the largest remaining extent is the one
    * whose region backs the accesses the caller is about to
    * publish (SBT record fields, heap descriptor bases). */
   const struct lgpu_reg_entry *best = NULL;
   size_t best_rem = 0;
   if (lgpu_reg_hash_state > 0) {
      const unsigned b = lgpu_reg_hash_bucket(
         (uintptr_t)host >> LGPU_REG_PAGE_SHIFT);
      for (int32_t n = lgpu_reg_hash[b]; n >= 0;
           n = lgpu_reg_nodes[n].next) {
         const struct lgpu_reg_entry *e =
            &lgpu_reg[lgpu_reg_nodes[n].entry];
         if (host >= e->host &&
             (size_t)(host - e->host) < e->size &&
             e->size - (size_t)(host - e->host) > best_rem) {
            best = e;
            best_rem = e->size - (size_t)(host - e->host);
         }
      }
      for (unsigned k = 0; k < lgpu_reg_n_big; k++) {
         const struct lgpu_reg_entry *e = &lgpu_reg[lgpu_reg_big[k]];
         if (host >= e->host &&
             (size_t)(host - e->host) < e->size &&
             e->size - (size_t)(host - e->host) > best_rem) {
            best = e;
            best_rem = e->size - (size_t)(host - e->host);
         }
      }
   } else {
      for (unsigned i = 0; i < lgpu_reg_n; i++) {
         const struct lgpu_reg_entry *e = &lgpu_reg[i];
         if (host >= e->host &&
             (size_t)(host - e->host) < e->size &&
             e->size - (size_t)(host - e->host) > best_rem) {
            best = e;
            best_rem = e->size - (size_t)(host - e->host);
         }
      }
   }
   if (best)
      gpu = best->gpu + (uint32_t)(host - best->host);
   simple_mtx_unlock(&lgpu_reg_lock);
   return gpu;
}

size_t
lp_lgpu_registered_range_remaining(const void *host_)
{
   const uint8_t *host = (const uint8_t *)host_;
   if (!host)
      return 0;
   size_t best = 0;
   simple_mtx_lock(&lgpu_reg_lock);
   for (unsigned i = 0; i < lgpu_reg_n; i++) {
      const struct lgpu_reg_entry *e = &lgpu_reg[i];
      if (host >= e->host && (size_t)(host - e->host) < e->size) {
         const size_t rem = e->size - (size_t)(host - e->host);
         if (rem > best)
            best = rem;
      }
   }
   simple_mtx_unlock(&lgpu_reg_lock);
   return best;
}

/* ------------------------------------------------------------------ */
/* Descriptor-set shadows.                                           */
/*                                                                   */
/* A descriptor set's memory holds lp_jit_buffer slots whose first   */
/* field is the pointed-to buffer's host address; a translated       */
/* shader must read GPU addresses there instead. lvp notes the set   */
/* and every buffer descriptor written into it; at launch time the   */
/* shim publishes a shadow -- a private copy of the set memory in    */
/* which every noted slot's base field holds the target's GPU        */
/* address (an 8-byte field: GPU address low, zero high) -- while     */
/* the original set memory, which the native path reads, is never    */
/* touched. A rebuilt shadow retires its predecessor into the set's  */
/* copies list instead of freeing it: an earlier launch may still    */
/* be reading it, and its registry region stays valid either way.    */
/* The copies are freed when the set is forgotten.                   */
/* ------------------------------------------------------------------ */

struct lgpu_desc_note {
   uint32_t slot_off;  /**< byte offset of the slot in the set */
   const uint8_t *data;
   uint32_t size;
};

struct lgpu_desc_set {
   const uint8_t *base;
   uint32_t size;
   struct lgpu_desc_note *notes;
   unsigned n_notes;
   unsigned notes_cap;
   struct lp_lgpu_desc_extent *extents;
   unsigned n_extents;
   unsigned extents_cap;
   uint8_t *shadow;
   uint32_t shadow_gpu;
   bool shadow_current;
   /* Generation of the noted state (L5 poison hole): bumped
    * from a process-wide counter on every mutation (re-note,
    * buffer/extent note, refusal, size growth), so a shadow
    * built unlocked from a snapshot installs only if the state
    * it was built from is still the noted state -- and a set
    * forgotten and re-noted at the same base never collides
    * with the previous incarnation's generation. */
   uint64_t gen;
   bool refused; /**< publish refusal, not a miss (see lp_lgpu.h) */
   void **copies;  /**< retired shadows, freed at forget */
   unsigned n_copies;
   unsigned copies_cap;
};

static struct lgpu_desc_set *lgpu_desc_sets;
static unsigned lgpu_desc_n;
static unsigned lgpu_desc_cap;
static uint64_t lgpu_desc_gen_next;

/* Caller holds lgpu_reg_lock. */
static void
lgpu_desc_bump(struct lgpu_desc_set *s)
{
   s->gen = ++lgpu_desc_gen_next;
}

/* The noted set with this base, or NULL. Caller holds
 * lgpu_reg_lock. */
static struct lgpu_desc_set *
lgpu_desc_find(const uint8_t *base)
{
   for (unsigned i = 0; i < lgpu_desc_n; i++)
      if (lgpu_desc_sets[i].base == base)
         return &lgpu_desc_sets[i];
   return NULL;
}

void
lp_lgpu_note_desc_set(const void *base_, size_t size)
{
   const uint8_t *base = (const uint8_t *)base_;
   if (!lp_lgpu_sim_enabled() || !base)
      return;
   simple_mtx_lock(&lgpu_reg_lock);
   struct lgpu_desc_set *s = lgpu_desc_find(base);
   if (!s) {
      if (lgpu_desc_n == lgpu_desc_cap) {
         const unsigned cap = lgpu_desc_cap ? lgpu_desc_cap * 2 : 64;
         struct lgpu_desc_set *grown =
            realloc(lgpu_desc_sets, cap * sizeof(*grown));
         if (!grown) {
            simple_mtx_unlock(&lgpu_reg_lock);
            return;
         }
         lgpu_desc_sets = grown;
         lgpu_desc_cap = cap;
      }
      s = &lgpu_desc_sets[lgpu_desc_n++];
      memset(s, 0, sizeof(*s));
      s->base = base;
   }
   s->size = (uint32_t)size;
   s->n_notes = 0;
   s->n_extents = 0;
   s->shadow_current = false;
   s->refused = false;
   lgpu_desc_bump(s);
   simple_mtx_unlock(&lgpu_reg_lock);
}

void
lp_lgpu_refuse_desc_set(const void *base_, size_t size)
{
   const uint8_t *base = (const uint8_t *)base_;
   if (!lp_lgpu_sim_enabled() || !base)
      return;
   /* Note the set first (authoritative reset), then mark it
    * refused: the shadow lookup must find the base and decline,
    * where a plain miss would let the caller publish the raw
    * descriptor bytes -- host pointers and all -- or heap-scan
    * them as if they were llvmpipe's descriptor heap. */
   lp_lgpu_note_desc_set(base, size);
   simple_mtx_lock(&lgpu_reg_lock);
   struct lgpu_desc_set *s = lgpu_desc_find(base);
   if (s) {
      s->refused = true;
      lgpu_desc_bump(s);
   }
   simple_mtx_unlock(&lgpu_reg_lock);
}

void
lp_lgpu_note_desc_buffer(const void *set_base_, size_t byte_off,
                         const void *data_, size_t size)
{
   const uint8_t *set_base = (const uint8_t *)set_base_;
   const uint8_t *data = (const uint8_t *)data_;
   if (!lp_lgpu_sim_enabled() || !set_base || !data)
      return;
   simple_mtx_lock(&lgpu_reg_lock);
   struct lgpu_desc_set *s = lgpu_desc_find(set_base);
   if (!s) {
      simple_mtx_unlock(&lgpu_reg_lock);
      return;
   }
   /* The set's notes are kept sorted by slot offset (the bulk
    * merge in lp_lgpu_note_desc_buffers relies on it), so the
    * search stops at the first greater offset. */
   unsigned pos = 0;
   while (pos < s->n_notes && s->notes[pos].slot_off < (uint32_t)byte_off)
      pos++;
   if (pos < s->n_notes && s->notes[pos].slot_off == (uint32_t)byte_off) {
      s->notes[pos].data = data;
      s->notes[pos].size = (uint32_t)size;
      s->shadow_current = false;
      lgpu_desc_bump(s);
      simple_mtx_unlock(&lgpu_reg_lock);
      return;
   }
   if (s->n_notes == s->notes_cap) {
      const unsigned cap = s->notes_cap ? s->notes_cap * 2 : 32;
      struct lgpu_desc_note *grown =
         realloc(s->notes, cap * sizeof(*grown));
      if (!grown) {
         simple_mtx_unlock(&lgpu_reg_lock);
         return;
      }
      s->notes = grown;
      s->notes_cap = cap;
   }
   memmove(&s->notes[pos + 1], &s->notes[pos],
           (s->n_notes - pos) * sizeof(*s->notes));
   s->notes[pos].slot_off = (uint32_t)byte_off;
   s->notes[pos].data = data;
   s->notes[pos].size = (uint32_t)size;
   s->n_notes++;
   s->shadow_current = false;
   lgpu_desc_bump(s);
   simple_mtx_unlock(&lgpu_reg_lock);
}

static int
lgpu_desc_note_cmp(const void *a_, const void *b_)
{
   const struct lp_lgpu_desc_note *a = a_, *b = b_;
   return a->slot_off < b->slot_off ? -1 : a->slot_off > b->slot_off;
}

void
lp_lgpu_note_desc_buffers(const void *set_base_,
                          const struct lp_lgpu_desc_note *notes_in,
                          unsigned n_in)
{
   const uint8_t *set_base = (const uint8_t *)set_base_;
   if (!lp_lgpu_sim_enabled() || !set_base || !notes_in || n_in == 0)
      return;
   /* Sort a scratch copy of the incoming notes by slot offset so
    * they merge against the set's (sorted) note array in one
    * pass, under one lock hold; the merged array replaces the old
    * one wholesale. A full re-note of an N-slot set is O(N) here,
    * where the per-slot loop was O(N) per slot (defect 14). */
   struct lp_lgpu_desc_note *in = malloc(n_in * sizeof(*in));
   if (!in)
      return;
   memcpy(in, notes_in, n_in * sizeof(*in));
   qsort(in, n_in, sizeof(*in), lgpu_desc_note_cmp);
   simple_mtx_lock(&lgpu_reg_lock);
   struct lgpu_desc_set *s = lgpu_desc_find(set_base);
   if (!s) {
      simple_mtx_unlock(&lgpu_reg_lock);
      free(in);
      return;
   }
   const unsigned cap = s->n_notes + n_in;
   struct lgpu_desc_note *merged = malloc(cap * sizeof(*merged));
   if (!merged) {
      simple_mtx_unlock(&lgpu_reg_lock);
      free(in);
      return;
   }
   unsigned i = 0, j = 0, k = 0;
   while (i < s->n_notes && j < n_in) {
      if (in[j].slot_off < s->notes[i].slot_off) {
         if (k && merged[k - 1].slot_off == in[j].slot_off) {
            merged[k - 1].data = (const uint8_t *)in[j].data;
            merged[k - 1].size = in[j].size;
         } else {
            merged[k].slot_off = in[j].slot_off;
            merged[k].data = (const uint8_t *)in[j].data;
            merged[k].size = in[j].size;
            k++;
         }
         j++;
      } else if (in[j].slot_off > s->notes[i].slot_off) {
         merged[k++] = s->notes[i++];
      } else {
         merged[k].slot_off = in[j].slot_off;
         merged[k].data = (const uint8_t *)in[j].data;
         merged[k].size = in[j].size;
         k++; i++; j++;
      }
   }
   while (i < s->n_notes)
      merged[k++] = s->notes[i++];
   while (j < n_in) {
      if (k && merged[k - 1].slot_off == in[j].slot_off) {
         merged[k - 1].data = (const uint8_t *)in[j].data;
         merged[k - 1].size = in[j].size;
      } else {
         merged[k].slot_off = in[j].slot_off;
         merged[k].data = (const uint8_t *)in[j].data;
         merged[k].size = in[j].size;
         k++;
      }
      j++;
   }
   free(s->notes);
   s->notes = merged;
   s->n_notes = k;
   s->notes_cap = cap;
   s->shadow_current = false;
   lgpu_desc_bump(s);
   simple_mtx_unlock(&lgpu_reg_lock);
   free(in);
}

void
lp_lgpu_note_desc_extents(const void *set_base_,
                          const struct lp_lgpu_desc_extent *extents_in,
                          unsigned n_in)
{
   const uint8_t *set_base = (const uint8_t *)set_base_;
   if (!lp_lgpu_sim_enabled() || !set_base)
      return;
   simple_mtx_lock(&lgpu_reg_lock);
   struct lgpu_desc_set *s = lgpu_desc_find(set_base);
   if (!s) {
      simple_mtx_unlock(&lgpu_reg_lock);
      return;
   }
   if (n_in > s->extents_cap) {
      struct lp_lgpu_desc_extent *grown =
         realloc(s->extents, n_in * sizeof(*grown));
      if (!grown) {
         simple_mtx_unlock(&lgpu_reg_lock);
         return;
      }
      s->extents = grown;
      s->extents_cap = n_in;
   }
   if (n_in)
      memcpy(s->extents, extents_in, n_in * sizeof(*s->extents));
   s->n_extents = n_in;
   lgpu_desc_bump(s);
   simple_mtx_unlock(&lgpu_reg_lock);
}

struct lgpu_extent_cand {
   int64_t base, end;      /* valid (same-kind) range */
   int64_t bind_end;       /* whole-binding end, guard bound */
   uint32_t binding;
};

static int
lgpu_extent_cand_cmp(const void *a_, const void *b_)
{
   const struct lgpu_extent_cand *a = a_, *b = b_;
   return a->base < b->base ? -1 : a->base > b->base;
}

bool
lp_lgpu_desc_extent_for(const void *set_base_, uint32_t offset,
                        uint32_t stride, bool is_image,
                        bool is_storage, bool wide,
                        uint32_t *count_out,
                        uint32_t *bias_out,
                        uint8_t *valid_out, uint32_t valid_cap)
{
   const uint8_t *set_base = (const uint8_t *)set_base_;
   if (!set_base || !stride)
      return false;
   const int64_t k = (int32_t)offset;
   bool found = false;
   simple_mtx_lock(&lgpu_reg_lock);
   struct lgpu_desc_set *s = lgpu_desc_find(set_base);
   if (s && s->n_extents) {
      /* Compatible extents as [base, end) ranges, sorted by base
       * (note order is binding order, but do not rely on it).
       * Heap-allocated: same-kind run extents of mutable bindings
       * (L5) can carry a set past the old fixed 256 candidates,
       * and silently ignoring every extent past that bound would
       * refuse the whole set. */
      struct lgpu_extent_cand *cand =
         malloc(s->n_extents * sizeof(*cand));
      unsigned n_cand = 0;
      if (cand) {
         for (unsigned i = 0; i < s->n_extents; i++) {
            const struct lp_lgpu_desc_extent *e = &s->extents[i];
            if (e->stride != stride || e->planes != 1 ||
                e->count == 0)
               continue;
            int64_t base;
            switch (e->kind) {
            case LP_LGPU_EXTENT_SAMPLED:
               if (!is_image || is_storage)
                  continue;
               base = e->offset;
               break;
            case LP_LGPU_EXTENT_STORAGE:
               if (!is_image || !is_storage)
                  continue;
               base = e->offset;
               break;
            case LP_LGPU_EXTENT_SAMPLER:
               if (is_image)
                  continue;
               base = e->offset;
               break;
            case LP_LGPU_EXTENT_COMBINED:
               /* Image part at the binding offset, sampler part
                * 64 bytes into each 96-byte element. */
               if (is_image && is_storage)
                  continue;
               base = (int64_t)e->offset + (is_image ? 0 : 64);
               break;
            default:
               continue;
            }
            /* Positions K + idx*stride must land on element
             * starts of this extent. */
            if ((base - k) % (int64_t)stride != 0)
               continue;
            const int64_t end = base + (int64_t)e->count * stride;
            if (end <= k && (int64_t)e->bind_end <= k)
               continue;
            cand[n_cand].base = base;
            cand[n_cand].end = end;
            cand[n_cand].bind_end = (int64_t)e->bind_end +
               (e->kind == LP_LGPU_EXTENT_COMBINED && !is_image
                   ? 64 : 0);
            cand[n_cand].binding = e->binding;
            n_cand++;
         }
         qsort(cand, n_cand, sizeof(*cand), lgpu_extent_cand_cmp);
      }
      if (n_cand) {
         /* Cluster from the first reachable extent, extending
          * while the next extent starts within one position of
          * the cluster end or continues the same binding (a
          * mutable binding's same-kind runs separated by
          * other-kind elements: the gap positions are inside
          * the guard bound and publish the null entry).  A
          * first extent more than 1024 positions past K is not
          * this chain's binding. */
         const int64_t first = cand[0].base;
         const int64_t bias = first > k
            ? (first - k) / (int64_t)stride : 0;
         if (wide || bias <= 1024) {
            int64_t cluster_end = cand[0].end > cand[0].bind_end
               ? cand[0].end : cand[0].bind_end;
            uint32_t last_binding = cand[0].binding;
            unsigned last = 0;
            for (unsigned i = 1; i < n_cand; i++) {
               if (!wide &&
                   cand[i].base > cluster_end + (int64_t)stride &&
                   cand[i].binding != last_binding)
                  break;
               if (cand[i].end > cluster_end)
                  cluster_end = cand[i].end;
               if (cand[i].bind_end > cluster_end)
                  cluster_end = cand[i].bind_end;
               last_binding = cand[i].binding;
               last = i;
            }
            const int64_t guard = (cluster_end - k) / stride;
            if (guard > 0 && guard <= (int64_t)valid_cap) {
               memset(valid_out, 0, (size_t)guard);
               for (unsigned i = 0; i <= last; i++) {
                  int64_t pos = cand[i].base;
                  if (pos < k)
                     pos = k;
                  for (; pos < cand[i].end; pos += stride)
                     valid_out[(pos - k) / stride] = 1;
               }
               *count_out = (uint32_t)guard;
               *bias_out = (uint32_t)bias;
               found = true;
            }
         }
      }
      free(cand);
   }
   simple_mtx_unlock(&lgpu_reg_lock);
   return found;
}

bool
lp_lgpu_desc_set_noted(const void *base_)
{
   const uint8_t *base = (const uint8_t *)base_;
   if (!base)
      return false;
   simple_mtx_lock(&lgpu_reg_lock);
   const bool noted = lgpu_desc_find(base) != NULL;
   simple_mtx_unlock(&lgpu_reg_lock);
   return noted;
}

/* Texture-functions pointer registry: open-addressing set, sized
 * far past any sampler matrix's texture count.  A full table
 * simply stops noting (validation then publishes the null entry
 * for an unnoted record, a bounded wrong answer, never a deref
 * of an unvalidated pointer). */
#define LGPU_TEX_FUNCS_SLOTS 16384
static const void *lgpu_tex_funcs[LGPU_TEX_FUNCS_SLOTS];
static simple_mtx_t lgpu_tex_funcs_lock = SIMPLE_MTX_INITIALIZER;

static unsigned
lgpu_tex_funcs_hash(const void *functions)
{
   uintptr_t v = (uintptr_t)functions >> 4;
   v ^= v >> 16;
   v *= 0x9E3779B97F4A7C15ull;
   return (unsigned)(v >> 32) & (LGPU_TEX_FUNCS_SLOTS - 1);
}

void
lp_lgpu_note_texture_functions(const void *functions)
{
   if (!functions || !lp_lgpu_sim_enabled())
      return;
   simple_mtx_lock(&lgpu_tex_funcs_lock);
   unsigned h = lgpu_tex_funcs_hash(functions);
   for (unsigned i = 0; i < LGPU_TEX_FUNCS_SLOTS; i++) {
      const void *cur = lgpu_tex_funcs[(h + i) &
                                       (LGPU_TEX_FUNCS_SLOTS - 1)];
      if (cur == functions)
         break;
      if (!cur) {
         lgpu_tex_funcs[(h + i) & (LGPU_TEX_FUNCS_SLOTS - 1)] =
            functions;
         break;
      }
   }
   simple_mtx_unlock(&lgpu_tex_funcs_lock);
}

void
lp_lgpu_forget_texture_functions(const void *functions)
{
   if (!functions)
      return;
   simple_mtx_lock(&lgpu_tex_funcs_lock);
   /* Tombstone-free deletion would break probe chains; rebuild
    * is overkill for a screen-destroy path, so mark the slot
    * with a sentinel no record can equal and let note/known
    * probe past it. */
   unsigned h = lgpu_tex_funcs_hash(functions);
   for (unsigned i = 0; i < LGPU_TEX_FUNCS_SLOTS; i++) {
      const unsigned slot = (h + i) & (LGPU_TEX_FUNCS_SLOTS - 1);
      if (lgpu_tex_funcs[slot] == functions) {
         lgpu_tex_funcs[slot] = (const void *)(uintptr_t)1;
         break;
      }
      if (!lgpu_tex_funcs[slot])
         break;
   }
   simple_mtx_unlock(&lgpu_tex_funcs_lock);
}

bool
lp_lgpu_texture_functions_known(const void *functions)
{
   if (!functions)
      return false;
   bool known = false;
   simple_mtx_lock(&lgpu_tex_funcs_lock);
   unsigned h = lgpu_tex_funcs_hash(functions);
   for (unsigned i = 0; i < LGPU_TEX_FUNCS_SLOTS; i++) {
      const void *cur = lgpu_tex_funcs[(h + i) &
                                       (LGPU_TEX_FUNCS_SLOTS - 1)];
      if (cur == functions) {
         known = true;
         break;
      }
      if (!cur)
         break;
   }
   simple_mtx_unlock(&lgpu_tex_funcs_lock);
   return known;
}

/* Retired-shadow graveyard (L5 poison audit): forget runs on
 * the emission/submit thread (heap bind, renote at every
 * emission, set destroy) while an earlier launch may still be
 * reading the shadow on a llvmpipe stamp/workgroup thread --
 * freeing it there is a use-after-free whose reused bytes then
 * serve as descriptor contents.  Shadows and their retired
 * copies therefore retire into a bounded FIFO graveyard
 * instead of being freed; only eviction past the bound frees,
 * by which point any launch that named the shadow has long
 * completed (the bound is in forget events, each at least an
 * emission apart).  Notes/extents are read only under
 * lgpu_reg_lock or from snapshots, so they still free here. */
#define LGPU_SHADOW_GRAVEYARD 512
static void *lgpu_shadow_graveyard[LGPU_SHADOW_GRAVEYARD];
static unsigned lgpu_shadow_graveyard_next;

/* Caller holds lgpu_reg_lock. */
static void
lgpu_shadow_retire(void *shadow)
{
   if (!shadow)
      return;
   free(lgpu_shadow_graveyard[lgpu_shadow_graveyard_next]);
   lgpu_shadow_graveyard[lgpu_shadow_graveyard_next] = shadow;
   lgpu_shadow_graveyard_next =
      (lgpu_shadow_graveyard_next + 1) % LGPU_SHADOW_GRAVEYARD;
}

void
lp_lgpu_forget_desc_set(const void *base_)
{
   const uint8_t *base = (const uint8_t *)base_;
   if (!base)
      return;
   simple_mtx_lock(&lgpu_reg_lock);
   for (unsigned i = 0; i < lgpu_desc_n; i++) {
      struct lgpu_desc_set *s = &lgpu_desc_sets[i];
      if (s->base != base)
         continue;
      free(s->notes);
      free(s->extents);
      lgpu_shadow_retire(s->shadow);
      for (unsigned j = 0; j < s->n_copies; j++)
         lgpu_shadow_retire(s->copies[j]);
      free(s->copies);
      *s = lgpu_desc_sets[--lgpu_desc_n];
      break;
   }
   simple_mtx_unlock(&lgpu_reg_lock);
}

/* ------------------------------------------------------------------ */
/* Pointer-struct notes (see lp_lgpu.h).                             */
/* ------------------------------------------------------------------ */

#define LGPU_PTR_STRUCT_MAX_NOTES 64
static struct lp_lgpu_ptr_struct_note lgpu_ptr_notes[LGPU_PTR_STRUCT_MAX_NOTES];
static unsigned lgpu_ptr_notes_n;

void
lp_lgpu_note_ptr_struct(const void *base, size_t size,
                        const uint32_t *offsets, unsigned n_offsets)
{
   if (!base || !size || n_offsets > LP_LGPU_PTR_STRUCT_MAX_OFFSETS)
      return;
   simple_mtx_lock(&lgpu_reg_lock);
   struct lp_lgpu_ptr_struct_note *n = NULL;
   for (unsigned i = 0; i < lgpu_ptr_notes_n; i++)
      if (lgpu_ptr_notes[i].base == base) {
         n = &lgpu_ptr_notes[i];
         break;
      }
   if (!n && lgpu_ptr_notes_n < LGPU_PTR_STRUCT_MAX_NOTES)
      n = &lgpu_ptr_notes[lgpu_ptr_notes_n++];
   if (n) {
      n->base = base;
      n->size = size;
      n->n_offsets = n_offsets;
      for (unsigned i = 0; i < n_offsets; i++)
         n->offsets[i] = offsets[i];
   }
   simple_mtx_unlock(&lgpu_reg_lock);
}

void
lp_lgpu_forget_ptr_struct(const void *base)
{
   simple_mtx_lock(&lgpu_reg_lock);
   for (unsigned i = 0; i < lgpu_ptr_notes_n; i++) {
      if (lgpu_ptr_notes[i].base == base) {
         lgpu_ptr_notes[i] = lgpu_ptr_notes[--lgpu_ptr_notes_n];
         break;
      }
   }
   simple_mtx_unlock(&lgpu_reg_lock);
}

bool
lp_lgpu_ptr_struct_note_for(const void *base, size_t size,
                            struct lp_lgpu_ptr_struct_note *out)
{
   bool found = false;
   simple_mtx_lock(&lgpu_reg_lock);
   for (unsigned i = 0; i < lgpu_ptr_notes_n; i++) {
      if (lgpu_ptr_notes[i].base == base && lgpu_ptr_notes[i].size == size) {
         *out = lgpu_ptr_notes[i];
         found = true;
         break;
      }
   }
   simple_mtx_unlock(&lgpu_reg_lock);
   return found;
}

/* ------------------------------------------------------------------ */
/* Per-launch region-table builder.                                  */
/* ------------------------------------------------------------------ */

static __thread struct lp_lgpu_launch_regions lgpu_launch;

/* Copy-publish arena for fresh small constant-buffer slices
 * (lp_lgpu_launch_add_const): one registered allocation per
 * thread, bump-allocated per launch and reset at
 * lp_lgpu_launch_begin. Growth retires (leaks) the previous
 * arena instead of freeing it -- copies already published
 * this launch name the old arena's registry entry, and a
 * stored GPU address may name it past the launch; the leak
 * is bounded by the doubling series, as with the stage stack
 * arena. */
#define LP_LGPU_CONST_COPY_MAX 4096
static __thread uint8_t *lgpu_const_arena;
static __thread size_t lgpu_const_arena_cap;
static __thread size_t lgpu_const_arena_used;
static __thread uint32_t lgpu_const_arena_gpu;
static __thread const uint8_t *lgpu_const_arena_reg_host;
static __thread uint32_t lgpu_const_arena_reg_size;

/* Dedupe set for lgpu_launch_append, generation-tagged so a
 * launch reset is O(1): the linear dedupe scan was the second
 * quadratic in whole-array publication (thousands of distinct
 * element regions per stamp). */
#define LGPU_LAUNCH_DEDUPE_BITS 17
#define LGPU_LAUNCH_DEDUPE_SIZE (1u << LGPU_LAUNCH_DEDUPE_BITS)
static __thread uint32_t lgpu_launch_dedupe_key[LGPU_LAUNCH_DEDUPE_SIZE];
static __thread uint32_t lgpu_launch_dedupe_gen[LGPU_LAUNCH_DEDUPE_SIZE];
static __thread uint32_t lgpu_launch_gen;

struct lp_lgpu_launch_regions *
lp_lgpu_launch_begin(void)
{
   lgpu_launch.append_n = 0;
   lgpu_launch.e = lgpu_launch.append;
   lgpu_launch.n = 0;
   lgpu_launch.overflow = false;
   lgpu_const_arena_used = 0;
   if (++lgpu_launch_gen == 0) {
      memset(lgpu_launch_dedupe_gen, 0,
             sizeof(lgpu_launch_dedupe_gen));
      lgpu_launch_gen = 1;
   }
   return &lgpu_launch;
}

/* Append one region to the launch's append table, deduplicated
 * by GPU base. Every appended region is a registry entry, so
 * after lp_lgpu_launch_add_all has pointed the launch at the
 * registry mirror, an append only refreshes the snapshot count
 * to cover the entry. Returns false (and sets overflow) when
 * the append table is full. */
static bool
lgpu_launch_append(struct lp_lgpu_launch_regions *lr,
                   uint32_t gpu, const uint8_t *host, uint32_t size)
{
   unsigned h = (gpu * 0x9E3779B1u) >>
                (32 - LGPU_LAUNCH_DEDUPE_BITS);
   while (lgpu_launch_dedupe_gen[h] == lgpu_launch_gen) {
      if (lgpu_launch_dedupe_key[h] == gpu) {
         if (lr->e != lr->append) {
            simple_mtx_lock(&lgpu_reg_lock);
            lr->n = lgpu_reg_n;
            simple_mtx_unlock(&lgpu_reg_lock);
         }
         return true;
      }
      h = (h + 1) & (LGPU_LAUNCH_DEDUPE_SIZE - 1);
   }
   if (lr->append_n >= LP_LGPU_LAUNCH_MAX_REGIONS) {
      lr->overflow = true;
      return false;
   }
   lgpu_launch_dedupe_gen[h] = lgpu_launch_gen;
   lgpu_launch_dedupe_key[h] = gpu;
   lr->append[lr->append_n].base = gpu;
   lr->append[lr->append_n].size = size;
   lr->append[lr->append_n].host = host;
   lr->append_n++;
   if (lr->e == lr->append) {
      lr->n = lr->append_n;
   } else {
      simple_mtx_lock(&lgpu_reg_lock);
      lr->n = lgpu_reg_n;
      simple_mtx_unlock(&lgpu_reg_lock);
   }
   return true;
}

uint32_t
lp_lgpu_launch_add(struct lp_lgpu_launch_regions *lr,
                   const void *host_, size_t size)
{
   const uint8_t *host = (const uint8_t *)host_;
   if (!host || lr->overflow)
      return 0;
   const uint8_t *reg_host = NULL;
   uint32_t reg_size = 0;
   const uint32_t gpu =
      lgpu_reg_assign(host, size, &reg_host, &reg_size);
   if (!gpu || !reg_host)
      return 0;
   /* Append the registry region the assignment used, not just
    * the requested subrange: the shader may address any byte of
    * the object the range belongs to.  The region base GPU
    * address is the returned address less the host offset. */
   if (!lgpu_launch_append(lr,
                           gpu - (uint32_t)(host - reg_host),
                           reg_host, reg_size))
      return 0;
   return gpu;
}

uint32_t
lp_lgpu_launch_add_heap(struct lp_lgpu_launch_regions *lr,
                        const void *host_, size_t size, void **out_copy)
{
   const uint8_t *host = (const uint8_t *)host_;
   *out_copy = NULL;
   /* Size sanity (descriptor-buffer crash floor): an extent that
    * cannot be a descriptor heap refuses publication instead of
    * copying it. The bogus UINT32_MAX extent an un-noted
    * descriptor-buffer set at CB1 carried derived a ~4 GiB byte
    * count that passed the record-alignment check and segfaulted
    * in the memcpy below; a real heap's extent is its true size,
    * bounded by the GPU space it must be published into. */
   if (!host || size == 0 ||
       size > LP_LGPU_GPU_SPACE_END - LP_LGPU_GPU_SPACE_BASE ||
       lr->overflow)
      return 0;
   /* Copy extent: the heap range rounded up to a record, at
    * least 128 bytes.  An app can under-size the heap range
    * below the descriptor records the shader reads (CTS
    * graphics_and_compute: heapRange 8 bytes, buffer
    * descriptors at stride 16); native reads the host bytes
    * past the range, so the copy mirrors that bounded read
    * instead of faulting the launch region. */
   size_t copy_size = (size + 15) & ~(size_t)15;
   if (copy_size < 128)
      copy_size = 128;
   uint8_t *copy = malloc(copy_size);
   if (!copy)
      return 0;
   memcpy(copy, host, copy_size);
   for (size_t off = 0; off + 16 <= copy_size; off += 16) {
      uint64_t v;
      memcpy(&v, copy + off, 8);
      if (!v)
         continue;
      const uint32_t gpu =
         lp_lgpu_gpu_addr_of((const void *)(uintptr_t)v);
      if (gpu) {
         const uint64_t nv = gpu;
         memcpy(copy + off, &nv, 8);
      }
   }
   const uint32_t gpu = lp_lgpu_launch_add(lr, copy, copy_size);
   if (!gpu) {
      free(copy);
      return 0;
   }
   if (lgpu_debug_enabled())
      fprintf(stderr, "lp_lgpu: add_heap host %p size %zu copy %p "
                      "gpu 0x%x\n", (const void *)host, size,
              (void *)copy, gpu);
   *out_copy = copy;
   return gpu;
}

uint32_t
lp_lgpu_launch_add_const(struct lp_lgpu_launch_regions *lr,
                         const void *host_, size_t size)
{
   const uint8_t *host = (const uint8_t *)host_;
   if (!host || size == 0 || lr->overflow)
      return 0;
   if (size > LP_LGPU_CONST_COPY_MAX)
      return lp_lgpu_launch_add(lr, host, size);
   /* Already covered: publish the range itself, keeping its
    * stable GPU address and adding no registry entry. */
   simple_mtx_lock(&lgpu_reg_lock);
   const bool covered = lgpu_reg_find_range(host, size) != NULL;
   simple_mtx_unlock(&lgpu_reg_lock);
   if (covered)
      return lp_lgpu_launch_add(lr, host, size);
   /* Fresh small slice: copy it into the per-thread arena.
    * Any allocation/registration failure falls back to
    * registering the host range, preserving execution at the
    * cost of one registry entry. */
   const size_t off = (lgpu_const_arena_used + 15) & ~(size_t)15;
   if (off + size > lgpu_const_arena_cap) {
      size_t cap = lgpu_const_arena_cap
         ? lgpu_const_arena_cap * 2 : 65536;
      while (cap < off + size)
         cap *= 2;
      uint8_t *arena = malloc(cap);
      if (!arena)
         return lp_lgpu_launch_add(lr, host, size);
      if (lgpu_const_arena_used)
         memcpy(arena, lgpu_const_arena, lgpu_const_arena_used);
      const uint8_t *reg_host = NULL;
      uint32_t reg_size = 0;
      const uint32_t gpu =
         lgpu_reg_assign(arena, cap, &reg_host, &reg_size);
      if (!gpu || !reg_host) {
         free(arena);
         return lp_lgpu_launch_add(lr, host, size);
      }
      /* Previous arena retired, not freed (see arena comment). */
      lgpu_const_arena = arena;
      lgpu_const_arena_cap = cap;
      lgpu_const_arena_gpu = gpu;
      lgpu_const_arena_reg_host = reg_host;
      lgpu_const_arena_reg_size = reg_size;
   }
   memcpy(lgpu_const_arena + off, host, size);
   lgpu_const_arena_used = off + size;
   if (!lgpu_launch_append(
          lr,
          lgpu_const_arena_gpu -
             (uint32_t)(lgpu_const_arena -
                        lgpu_const_arena_reg_host),
          lgpu_const_arena_reg_host, lgpu_const_arena_reg_size))
      return 0;
   return lgpu_const_arena_gpu + (uint32_t)off;
}

void
lp_lgpu_launch_add_all(struct lp_lgpu_launch_regions *lr)
{
   simple_mtx_lock(&lgpu_reg_lock);
   const bool had_mirror = lgpu_reg_regions != NULL;
   if (lgpu_reg_regions_ensure()) {
      if (!had_mirror) {
         /* Mirror reserved after entries already existed
          * (not reachable while assign ensures it first):
          * backfill before publishing the count. */
         for (unsigned i = 0; i < lgpu_reg_n; i++) {
            lgpu_reg_regions[i].base = lgpu_reg[i].gpu;
            lgpu_reg_regions[i].size = lgpu_reg[i].size;
            lgpu_reg_regions[i].host = lgpu_reg[i].host;
         }
      }
      /* Registry entries are appended in bump-allocation
       * order, so the mirror is sorted by GPU base (the
       * interpreter's translate() binary-searches it). */
      lr->e = lgpu_reg_regions;
      lr->n = lgpu_reg_n;
      simple_mtx_unlock(&lgpu_reg_lock);
      return;
   }
   /* Mirror reservation failed: copy into the append table,
    * with its cap, as before. */
   if (lgpu_reg_n > LP_LGPU_LAUNCH_MAX_REGIONS) {
      lr->overflow = true;
      simple_mtx_unlock(&lgpu_reg_lock);
      return;
   }
   for (unsigned i = 0; i < lgpu_reg_n; i++) {
      lr->append[i].base = lgpu_reg[i].gpu;
      lr->append[i].size = lgpu_reg[i].size;
      lr->append[i].host = lgpu_reg[i].host;
   }
   lr->e = lr->append;
   lr->append_n = lgpu_reg_n;
   lr->n = lgpu_reg_n;
   simple_mtx_unlock(&lgpu_reg_lock);
}

uint32_t
lp_lgpu_launch_add_desc_set(struct lp_lgpu_launch_regions *lr,
                            const void *host_, size_t size,
                            bool *refused)
{
   const uint8_t *host = (const uint8_t *)host_;
   if (refused)
      *refused = false;
   if (!host || lr->overflow)
      return 0;

   /* Snapshot the set's state under the lock; the shadow build
    * itself (which registers target ranges, taking the lock again
    * per target) runs unlocked, and the finished shadow installs
    * only if the snapshot generation is still the noted
    * generation (L5 poison hole: install previously checked only
    * shadow_current, so a re-note landing during the unlocked
    * build set shadow_current=false and the stale builder then
    * installed over it and set it true, pinning stale buffer/AS
    * GPU addresses until the next re-note).  A generation change
    * during the build discards the shadow and rebuilds from a
    * fresh snapshot; bounded retries, then an accounted refusal
    * rather than a stale publish. */
   for (unsigned attempt = 0; attempt < 16; attempt++) {
   simple_mtx_lock(&lgpu_reg_lock);
   struct lgpu_desc_set *s = lgpu_desc_find(host);
   if (!s) {
      simple_mtx_unlock(&lgpu_reg_lock);
      return 0;
   }
   if (s->refused ||
       size > LP_LGPU_GPU_SPACE_END - LP_LGPU_GPU_SPACE_BASE ||
       s->size > LP_LGPU_GPU_SPACE_END - LP_LGPU_GPU_SPACE_BASE) {
      /* Refused set (or an extent that cannot be a descriptor
       * set): the launch must decline, never fall through to a
       * raw or heap-scanned publish of the descriptor bytes. */
      if (refused)
         *refused = true;
      simple_mtx_unlock(&lgpu_reg_lock);
      return 0;
   }
   if (size > s->size) {
      /* The caller's extent disagrees with the noted one; trust the
       * larger (the set grew without a re-note is not expected, but
       * a truncated shadow would fault legitimate descriptor
       * reads). */
      s->size = (uint32_t)size;
      s->shadow_current = false;
      lgpu_desc_bump(s);
   }
   const uint32_t set_size = s->size;
   const uint64_t snap_gen = s->gen;
   struct lgpu_desc_note *notes = NULL;
   unsigned n_notes = 0;
   if (s->n_notes) {
      notes = malloc(s->n_notes * sizeof(*notes));
      if (notes) {
         memcpy(notes, s->notes, s->n_notes * sizeof(*notes));
         n_notes = s->n_notes;
      }
   }
   const bool current = s->shadow_current;
   const uint32_t cur_gpu = s->shadow_gpu;
   const uint8_t *cur_host = s->shadow;
   simple_mtx_unlock(&lgpu_reg_lock);

   uint32_t shadow_gpu = cur_gpu;
   const uint8_t *shadow_host = cur_host;
   if (!current) {
      uint8_t *shadow = malloc(set_size);
      if (!shadow) {
         free(notes);
         return 0;
      }
      memcpy(shadow, host, set_size);
      for (unsigned i = 0; i < n_notes; i++) {
         if (notes[i].slot_off + 8 > set_size)
            continue;
         /* Containing entry first (capability tranche AS
          * device-address crash): a noted range extending past
          * its registered buffer/memory entry (an AS at a
          * nonzero bind offset, sized to the whole allocation)
          * must keep the buffer-base-plus-offset address every
          * other path names it by; a sized assign would
          * register an overlapping entry at a different GPU
          * address for the same bytes. */
         uint32_t gpu = lp_lgpu_gpu_addr_of(notes[i].data);
         if (!gpu)
            gpu = lp_lgpu_gpu_addr_for(notes[i].data, notes[i].size);
         const uint32_t lo = gpu, hi = 0;
         memcpy(shadow + notes[i].slot_off, &lo, 4);
         memcpy(shadow + notes[i].slot_off + 4, &hi, 4);
      }
      const uint32_t gpu = lp_lgpu_gpu_addr_for(shadow, set_size);
      if (!gpu) {
         free(shadow);
         free(notes);
         return 0;
      }
      bool rebuild = false;
      simple_mtx_lock(&lgpu_reg_lock);
      s = lgpu_desc_find(host);
      if (!s || s->gen != snap_gen) {
         /* Re-noted (or forgotten/recreated) during the build:
          * this shadow names a superseded state.  Discard and
          * rebuild from the fresh snapshot. */
         if (lgpu_debug_enabled())
            fprintf(stderr, "lp_lgpu: shadow generation changed "
                            "during build host %p snap %llu now "
                            "%llu attempt %u, rebuilding\n",
                    (const void *)host,
                    (unsigned long long)snap_gen,
                    s ? (unsigned long long)s->gen : 0, attempt);
         free(shadow);
         rebuild = true;
      } else if (s->shadow_current) {
         /* Another launch rebuilt the shadow first; keep theirs. */
         free(shadow);
         shadow_gpu = s->shadow_gpu;
         shadow_host = s->shadow;
      } else {
         if (s->shadow) {
            /* Retire the old shadow: an earlier launch may still
             * be reading it. It is freed at forget. */
            if (s->n_copies == s->copies_cap) {
               const unsigned cap = s->copies_cap ? s->copies_cap * 2 : 4;
               void **grown = realloc(s->copies, cap * sizeof(*grown));
               if (grown) {
                  s->copies = grown;
                  s->copies_cap = cap;
               }
            }
            if (s->n_copies < s->copies_cap)
               s->copies[s->n_copies++] = s->shadow;
         }
         s->shadow = shadow;
         s->shadow_gpu = gpu;
         s->shadow_current = true;
         shadow_gpu = gpu;
         shadow_host = shadow;
      }
      simple_mtx_unlock(&lgpu_reg_lock);
      if (rebuild) {
         free(notes);
         continue;
      }
      if (!shadow_gpu) {
         free(notes);
         return 0;
      }
   }
   if (!lgpu_launch_append(lr, shadow_gpu, shadow_host, set_size)) {
      free(notes);
      return 0;
   }
   for (unsigned i = 0; i < n_notes; i++) {
      if (!notes[i].data || lr->overflow)
         continue;
      const uint8_t *reg_host = NULL;
      uint32_t reg_size = 0;
      const uint32_t gpu = lgpu_reg_assign(notes[i].data,
                                           notes[i].size,
                                           &reg_host, &reg_size);
      if (!gpu || !reg_host)
         continue;
      (void)lgpu_launch_append(
         lr, gpu - (uint32_t)(notes[i].data - reg_host),
         reg_host, reg_size);
   }
   free(notes);
   if (lgpu_debug_enabled())
      fprintf(stderr, "lp_lgpu: add_desc_set host %p size %zu "
                      "set_size %u shadow %p gpu 0x%x notes %u\n",
              (const void *)host, size, set_size,
              (const void *)shadow_host, shadow_gpu, n_notes);
   return lr->overflow ? 0 : shadow_gpu;
   }
   if (lgpu_debug_enabled())
      fprintf(stderr, "lp_lgpu: shadow rebuild retries exhausted "
                      "host %p, refusing publish\n",
              (const void *)host);
   if (refused)
      *refused = true;
   return 0;
}

/* ------------------------------------------------------------------ */
/* Shared atomic provider for the host-side shims (the interp TU     */
/* executes translated atomics on translated code; the gfxio block  */
/* model calls the same operation through the bus). The GPU address  */
/* is translated through the launch's region table; an address with  */
/* no backing is a no-op returning 0 (the interpreter faults its own  */
/* unmapped accesses before ever reaching this provider; this path   */
/* serves callers that probe). amo_op is funct7>>2 of the AMO        */
/* encoding: 0x00 add, 0x01 swap, 0x04 xor, 0x05 amocas (comparand    */
/* in the last argument), 0x08 or, 0x0C and, 0x10/0x14 signed         */
/* min/max, 0x18/0x1C unsigned min/max. Every operation is a          */
/* compare-exchange retry loop and returns the value the location    */
/* held before the operation.                                        */
/* ------------------------------------------------------------------ */

uint64_t
lp_lgpu_host_atomic(void *opaque, struct lp_lgpu_warp_state *w,
                    uint32_t addr, unsigned amo_op, unsigned size,
                    uint64_t operand, uint64_t comparand)
{
   (void)opaque;
   uint64_t stack_old;
   if (lp_lgpu_stack_atomic(w, addr, amo_op, size, operand,
                            comparand, &stack_old))
      return stack_old; /* transposed stack arena (Q13) */
   uint8_t *p = lp_lgpu_host_ptr(w, addr, size);
   if (!p)
      return 0;
   const bool cas = amo_op == 0x05;
   if (size == 4) {
      uint32_t *q = (uint32_t *)(void *)p;
      uint32_t o = *q;
      if (cas) {
         for (;;) {
            const uint32_t n =
               o == (uint32_t)comparand ? (uint32_t)operand : o;
            if (__atomic_compare_exchange_n(q, &o, n, false,
                                            __ATOMIC_SEQ_CST,
                                            __ATOMIC_SEQ_CST))
               return o;
         }
      }
      for (;;) {
         uint32_t n;
         switch (amo_op) {
         case 0x00: n = o + (uint32_t)operand; break;
         case 0x01: n = (uint32_t)operand; break;
         case 0x04: n = o ^ (uint32_t)operand; break;
         case 0x08: n = o | (uint32_t)operand; break;
         case 0x0C: n = o & (uint32_t)operand; break;
         case 0x10: n = (int32_t)o < (int32_t)operand
                           ? o : (uint32_t)operand; break;
         case 0x14: n = (int32_t)o > (int32_t)operand
                           ? o : (uint32_t)operand; break;
         case 0x18: n = o < (uint32_t)operand ? o : (uint32_t)operand; break;
         case 0x1C: n = o > (uint32_t)operand ? o : (uint32_t)operand; break;
         default:   n = o; break;
         }
         if (__atomic_compare_exchange_n(q, &o, n, false,
                                         __ATOMIC_SEQ_CST,
                                         __ATOMIC_SEQ_CST))
            return o;
      }
   }
   uint64_t *q = (uint64_t *)(void *)p;
   uint64_t o = *q;
   for (;;) {
      uint64_t n;
      switch (amo_op) {
      case 0x00: n = o + operand; break;
      case 0x01: n = operand; break;
      case 0x04: n = o ^ operand; break;
      case 0x05: n = o == comparand ? operand : o; break;
      case 0x08: n = o | operand; break;
      case 0x0C: n = o & operand; break;
      case 0x10: n = (int64_t)o < (int64_t)operand ? o : operand; break;
      case 0x14: n = (int64_t)o > (int64_t)operand ? o : operand; break;
      case 0x18: n = o < operand ? o : operand; break;
      case 0x1C: n = o > operand ? o : operand; break;
      default:   n = o; break;
      }
      if (__atomic_compare_exchange_n(q, &o, n, false,
                                      __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
         return o;
   }
}
