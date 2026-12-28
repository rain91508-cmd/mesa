/*
 * Copyright © 2019 Red Hat.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "lvp_private.h"
#include "vk_acceleration_structure.h"
#include "vk_descriptor_update_template.h"
#include "vk_descriptors.h"
#include "vk_util.h"
#include "util/u_math.h"
#include "util/u_inlines.h"
#include "lp_texture.h"
#include "lp_texture_handle.h"
#include "lp_lgpu.h"

static bool
binding_has_immutable_samplers(const VkDescriptorSetLayoutBinding *binding)
{
   switch (binding->descriptorType) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return binding->pImmutableSamplers != NULL;

   default:
      return false;
   }
}

static void
lvp_descriptor_set_layout_destroy(struct vk_device *_device, struct vk_descriptor_set_layout *_layout)
{
   struct lvp_device *device = container_of(_device, struct lvp_device, vk);
   struct lvp_descriptor_set_layout *set_layout = (void*)vk_to_lvp_descriptor_set_layout(_layout);

   _layout->ref_cnt = UINT32_MAX;
   lvp_descriptor_set_destroy(device, set_layout->immutable_set);

   vk_descriptor_set_layout_destroy(_device, _layout);
}

uint32_t
lvp_get_descriptor_size(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return sizeof(struct lp_buffer_descriptor);
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return 0;
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      return sizeof(struct lp_image_descriptor);
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return sizeof(struct lvp_image_sampler_descriptor);
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return sizeof(struct lp_sampler_descriptor);
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      return sizeof(uint64_t);
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      return sizeof(struct lvp_image_sampler_descriptor);
   default:
      break;
   }

   return 0;
}


uint32_t
lvp_get_sampler_descriptor_offset(VkDescriptorType type)
{
   if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      return offsetof(struct lvp_image_sampler_descriptor, sampler);

   return 0;
}


VKAPI_ATTR VkResult VKAPI_CALL lvp_CreateDescriptorSetLayout(
    VkDevice                                    _device,
    const VkDescriptorSetLayoutCreateInfo*      pCreateInfo,
    const VkAllocationCallbacks*                pAllocator,
    VkDescriptorSetLayout*                      pSetLayout)
{
   VK_FROM_HANDLE(lvp_device, device, _device);
   struct lvp_descriptor_set_layout *set_layout;

   const VkMutableDescriptorTypeCreateInfoEXT *mutable_info =
      vk_find_struct_const(pCreateInfo->pNext, MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
   uint32_t num_bindings = 0;
   uint32_t immutable_sampler_count = 0;
   for (uint32_t j = 0; j < pCreateInfo->bindingCount; j++) {
      num_bindings = MAX2(num_bindings, pCreateInfo->pBindings[j].binding + 1);
      /* From the Vulkan 1.1.97 spec for VkDescriptorSetLayoutBinding:
       *
       *    "If descriptorType specifies a VK_DESCRIPTOR_TYPE_SAMPLER or
       *    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER type descriptor, then
       *    pImmutableSamplers can be used to initialize a set of immutable
       *    samplers. [...]  If descriptorType is not one of these descriptor
       *    types, then pImmutableSamplers is ignored.
       *
       * We need to be careful here and only parse pImmutableSamplers if we
       * have one of the right descriptor types.
       */
      if (binding_has_immutable_samplers(&pCreateInfo->pBindings[j]))
         immutable_sampler_count += pCreateInfo->pBindings[j].descriptorCount;
   }

   size_t size = sizeof(struct lvp_descriptor_set_layout) +
                 num_bindings * sizeof(set_layout->binding[0]) +
                 immutable_sampler_count * sizeof(struct lp_sampler_descriptor) +
                 immutable_sampler_count * sizeof(struct vk_ycbcr_conversion_state);

   set_layout = vk_descriptor_set_layout_zalloc(&device->vk, size, pCreateInfo);
   if (!set_layout)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   set_layout->immutable_sampler_count = immutable_sampler_count;
   /* We just allocate all the samplers at the end of the struct */
   struct lp_sampler_descriptor *samplers =
      (struct lp_sampler_descriptor *)&set_layout->binding[num_bindings];
   struct vk_ycbcr_conversion_state *ycbcr = (void*)(samplers + immutable_sampler_count);

   set_layout->binding_count = num_bindings;
   set_layout->shader_stages = 0;
   set_layout->size = 0;

   VkDescriptorSetLayoutBinding *bindings = NULL;
   VkResult result = vk_create_sorted_bindings(pCreateInfo->pBindings,
                                               pCreateInfo->bindingCount,
                                               &bindings, NULL, NULL);
   if (result != VK_SUCCESS) {
      vk_descriptor_set_layout_unref(&device->vk, &set_layout->vk);
      return vk_error(device, result);
   }

   uint32_t uniform_block_size = 0;

   uint32_t dynamic_offset_count = 0;
   for (uint32_t j = 0; j < pCreateInfo->bindingCount; j++) {
      const VkDescriptorSetLayoutBinding *binding = bindings + j;
      uint32_t b = binding->binding;

      uint32_t descriptor_count = binding->descriptorCount;
      if (binding->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
         descriptor_count = 1;

      set_layout->binding[b].array_size = descriptor_count;
      set_layout->binding[b].offset = set_layout->size;
      set_layout->binding[b].type = binding->descriptorType;
      set_layout->binding[b].valid = true;
      set_layout->binding[b].uniform_block_offset = 0;
      set_layout->binding[b].uniform_block_size = 0;

      if (vk_descriptor_type_is_dynamic(binding->descriptorType)) {
         set_layout->binding[b].dynamic_index = dynamic_offset_count;
         dynamic_offset_count += binding->descriptorCount;
      }

      uint8_t max_plane_count = 1;
      if (binding_has_immutable_samplers(binding)) {
         set_layout->binding[b].immutable_samplers = samplers;
         set_layout->binding[b].immutable_ycbcr = ycbcr;
         samplers += binding->descriptorCount;
         ycbcr += binding->descriptorCount;

         for (uint32_t i = 0; i < binding->descriptorCount; i++) {
            VK_FROM_HANDLE(lvp_sampler, sampler, binding->pImmutableSamplers[i]);
            set_layout->binding[b].immutable_samplers[i] = sampler->desc;
            if (sampler->vk.ycbcr_conversion)
               set_layout->binding[b].immutable_ycbcr[i] = sampler->vk.ycbcr_conversion->state;
            else
               memset(&set_layout->binding[b].immutable_ycbcr[i], 0, sizeof(struct vk_ycbcr_conversion_state));
            const uint8_t sampler_plane_count = sampler->vk.ycbcr_conversion ?
               vk_format_get_plane_count(sampler->vk.ycbcr_conversion->state.format) : 1;
            if (max_plane_count < sampler_plane_count)
               max_plane_count = sampler_plane_count;
         }
      }

      set_layout->binding[b].max_plane_count = max_plane_count;

      uint32_t descriptor_size = lvp_get_descriptor_size(binding->descriptorType);
      if (binding->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT && mutable_info) {
         /* pMutableDescriptorTypeLists is indexed by the original
          * pBindings order, not the sorted order iterated here:
          * look the list up by binding number. */
         const VkMutableDescriptorTypeListEXT *type_list = NULL;
         for (uint32_t k = 0; k < pCreateInfo->bindingCount &&
              k < mutable_info->mutableDescriptorTypeListCount; k++) {
            if (pCreateInfo->pBindings[k].binding == b) {
               type_list = &mutable_info->pMutableDescriptorTypeLists[k];
               break;
            }
         }
         if (type_list) {
            descriptor_size = 0;
            for (uint32_t k = 0; k < type_list->descriptorTypeCount; k++) {
               const VkDescriptorType t = type_list->pDescriptorTypes[k];
               descriptor_size = MAX2(descriptor_size, lvp_get_descriptor_size(t));
               if (t <= VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
                  set_layout->binding[b].mutable_type_mask |= 1u << t;
               else
                  set_layout->binding[b].mutable_type_other = true;
            }
         } else {
            set_layout->binding[b].mutable_type_other = true;
         }
      } else if (binding->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
         set_layout->binding[b].mutable_type_other = true;
      }

      set_layout->binding[b].stride = max_plane_count * descriptor_size;
      set_layout->size += descriptor_count * max_plane_count * descriptor_size;

      if (binding->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         set_layout->binding[b].uniform_block_offset = uniform_block_size;
         set_layout->binding[b].uniform_block_size = binding->descriptorCount;
         uniform_block_size += binding->descriptorCount;
      }

      set_layout->shader_stages |= binding->stageFlags & MESA_VK_SHADER_STAGE_ALL;
   }

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++)
      set_layout->binding[i].uniform_block_offset += set_layout->size;

   free(bindings);

   set_layout->dynamic_offset_count = dynamic_offset_count;

   if (set_layout->binding_count == set_layout->immutable_sampler_count) {
      /* create a bindable set with all the immutable samplers */
      lvp_descriptor_set_create(device, set_layout, &set_layout->immutable_set);
      vk_descriptor_set_layout_unref(&device->vk, &set_layout->vk);
      set_layout->vk.destroy = lvp_descriptor_set_layout_destroy;
   }

   *pSetLayout = lvp_descriptor_set_layout_to_handle(set_layout);

   return VK_SUCCESS;
}

struct lvp_pipeline_layout *
lvp_pipeline_layout_create(struct lvp_device *device,
                           const VkPipelineLayoutCreateInfo*           pCreateInfo,
                           const VkAllocationCallbacks*                pAllocator)
{
   struct lvp_pipeline_layout *layout = vk_pipeline_layout_zalloc(&device->vk, sizeof(*layout),
                                                                  pCreateInfo);

   layout->push_constant_size = 0;
   for (unsigned i = 0; i < pCreateInfo->pushConstantRangeCount; ++i) {
      const VkPushConstantRange *range = pCreateInfo->pPushConstantRanges + i;
      layout->push_constant_size = MAX2(layout->push_constant_size,
                                        range->offset + range->size);
      layout->push_constant_stages |= (range->stageFlags & LVP_STAGE_MASK);
   }
   layout->push_constant_size = align(layout->push_constant_size, 16);
   return layout;
}

VKAPI_ATTR VkResult VKAPI_CALL lvp_CreatePipelineLayout(
    VkDevice                                    _device,
    const VkPipelineLayoutCreateInfo*           pCreateInfo,
    const VkAllocationCallbacks*                pAllocator,
    VkPipelineLayout*                           pPipelineLayout)
{
   VK_FROM_HANDLE(lvp_device, device, _device);
   struct lvp_pipeline_layout *layout = lvp_pipeline_layout_create(device, pCreateInfo, pAllocator);
   *pPipelineLayout = lvp_pipeline_layout_to_handle(layout);

   return VK_SUCCESS;
}

static struct pipe_resource *
get_buffer_resource(struct pipe_screen *pscreen, VkDeviceAddress address, size_t range)
{
   struct pipe_resource templ = {0};

   templ.screen = pscreen;
   templ.target = PIPE_BUFFER;
   templ.format = PIPE_FORMAT_R8_UNORM;
   templ.width0 = range;
   templ.height0 = 1;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.bind |= PIPE_BIND_SAMPLER_VIEW;
   templ.bind |= PIPE_BIND_SHADER_IMAGE;
   templ.flags = PIPE_RESOURCE_FLAG_DONT_OVER_ALLOCATE;

   uint64_t size;
   struct pipe_resource *pres = pscreen->resource_create_unbacked(pscreen, &templ, &size);
   assert(size == range);

   struct llvmpipe_memory_allocation alloc = {
      /* The address is an app-supplied device address; while the
       * sim is enabled it is a GPU-space address and must be
       * resolved to the host backing before llvmpipe reads
       * through it (defect 12). */
      .cpu_addr = lvp_lgpu_resolve_bda(address),
   };

   pscreen->resource_bind_backing(pscreen, pres, (void *)&alloc, 0, 0, 0);
   return pres;
}

static struct lp_texture_handle
get_texture_handle_bda(struct lvp_device *device, VkDeviceAddress address, size_t range, enum pipe_format format)
{
   struct pipe_resource *pres = get_buffer_resource(device->pscreen, address, range);

   struct pipe_sampler_view templ;
   memset(&templ, 0, sizeof(templ));
   templ.target = PIPE_BUFFER;
   templ.swizzle_r = PIPE_SWIZZLE_X;
   templ.swizzle_g = PIPE_SWIZZLE_Y;
   templ.swizzle_b = PIPE_SWIZZLE_Z;
   templ.swizzle_a = PIPE_SWIZZLE_W;
   templ.format = format;
   templ.u.buf.size = range;
   templ.texture = pres;

   struct lp_texture_handle *handle = llvmpipe_create_texture_handle(device->drv_pscreen, &templ, NULL);

   simple_mtx_lock(&device->bda_lock);
   util_dynarray_append(&device->bda_texture_handles, handle);
   simple_mtx_unlock(&device->bda_lock);

   pipe_resource_reference(&pres, NULL);

   return *handle;
}

static struct lp_texture_handle
get_image_handle_bda(struct lvp_device *device, VkDeviceAddress address, size_t range, enum pipe_format format)
{
   struct pipe_resource *pres = get_buffer_resource(device->pscreen, address, range);
   struct pipe_image_view view = {0};
   view.resource = pres;
   view.format = format;
   view.u.buf.size = range;

   struct lp_texture_handle *handle = llvmpipe_create_image_handle(device->drv_pscreen, &view);

   simple_mtx_lock(&device->bda_lock);
   util_dynarray_append(&device->bda_image_handles, handle);
   simple_mtx_unlock(&device->bda_lock);

   pipe_resource_reference(&pres, NULL);

   return *handle;
}

/* LGPU mutable-descriptor type record (see lvp_private.h):
 * index of (binding, element) in set->mutable_types, or -1 when
 * the binding is not mutable or the element is out of range. */
static int64_t
lvp_mutable_type_index(const struct lvp_descriptor_set *set,
                       uint32_t binding, uint32_t element)
{
   if (!set->mutable_types || binding >= set->layout->binding_count)
      return -1;
   const struct lvp_descriptor_set_binding_layout *bind =
      &set->layout->binding[binding];
   if (bind->type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT ||
       element >= bind->array_size)
      return -1;
   uint32_t idx = element;
   for (uint32_t i = 0; i < binding; i++)
      if (set->layout->binding[i].type ==
          VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
         idx += set->layout->binding[i].array_size;
   return idx < set->mutable_type_count ? (int64_t)idx : -1;
}

/* Record that count elements starting at (binding, element) now
 * hold descriptors of the given type. No-op for non-mutable
 * bindings. */
static void
lvp_record_mutable_types(struct lvp_descriptor_set *set,
                         uint32_t binding, uint32_t element,
                         uint32_t count, VkDescriptorType type)
{
   for (uint32_t j = 0; j < count; j++) {
      const int64_t idx =
         lvp_mutable_type_index(set, binding, element + j);
      if (idx >= 0)
         set->mutable_types[idx] = type;
   }
}

/* The type an element's bytes currently mean: the recorded type
 * for a mutable binding, the layout type otherwise. */
static VkDescriptorType
lvp_effective_descriptor_type(const struct lvp_descriptor_set *set,
                              uint32_t binding, uint32_t element)
{
   const int64_t idx = lvp_mutable_type_index(set, binding, element);
   if (idx >= 0)
      return set->mutable_types[idx];
   return set->layout->binding[binding].type;
}

void
lvp_descriptor_set_clone_mutable_types(struct lvp_descriptor_set *dst,
                                       const struct lvp_descriptor_set *src)
{
   if (!dst->mutable_types || !src->mutable_types ||
       dst->mutable_type_count != src->mutable_type_count)
      return;
   memcpy(dst->mutable_types, src->mutable_types,
          dst->mutable_type_count * sizeof(VkDescriptorType));
}

VkResult
lvp_descriptor_set_create(struct lvp_device *device,
                          struct lvp_descriptor_set_layout *layout,
                          struct lvp_descriptor_set **out_set)
{
   struct lvp_descriptor_set *set = vk_zalloc(&device->vk.alloc /* XXX: Use the pool */,
      sizeof(struct lvp_descriptor_set), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!set)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&device->vk, &set->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set->layout = layout;
   vk_descriptor_set_layout_ref(&layout->vk);

   for (uint32_t i = 0; i < layout->binding_count; i++)
      if (layout->binding[i].type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
         set->mutable_type_count += layout->binding[i].array_size;
   if (set->mutable_type_count) {
      set->mutable_types = malloc(set->mutable_type_count *
                                  sizeof(VkDescriptorType));
      if (!set->mutable_types) {
         vk_descriptor_set_layout_unref(&device->vk, &layout->vk);
         vk_object_base_finish(&set->base);
         vk_free(&device->vk.alloc, set);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      for (uint32_t i = 0; i < set->mutable_type_count; i++)
         set->mutable_types[i] = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   }

   uint64_t bo_size = layout->size;

   for (unsigned i = 0; i < layout->binding_count; i++)
      bo_size += layout->binding[i].uniform_block_size;

   bo_size = MAX2(bo_size, 64);

   struct pipe_resource template = {
      .bind = PIPE_BIND_CONSTANT_BUFFER,
      .screen = device->pscreen,
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = bo_size,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .flags = PIPE_RESOURCE_FLAG_DONT_OVER_ALLOCATE,
   };

   set->bo = device->pscreen->resource_create_unbacked(device->pscreen, &template, &bo_size);
   set->pmem = device->pscreen->allocate_memory(device->pscreen, bo_size);

   set->map = device->pscreen->map_memory(device->pscreen, set->pmem);
   memset(set->map, 0, bo_size);

   device->pscreen->resource_bind_backing(device->pscreen, set->bo, set->pmem, 0, 0, 0);

   for (uint32_t binding_index = 0; binding_index < layout->binding_count; binding_index++) {
      const struct lvp_descriptor_set_binding_layout *bind_layout = &set->layout->binding[binding_index];
      if (!bind_layout->immutable_samplers)
         continue;

      uint8_t *desc = set->map + bind_layout->offset;
      for (uint32_t sampler_index = 0; sampler_index < bind_layout->array_size; sampler_index++) {
         for (uint32_t s = 0; s < bind_layout->max_plane_count; s++)  {
            memcpy(desc + sampler_index * bind_layout->stride + s * lvp_get_descriptor_size(bind_layout->type) +
                   lvp_get_sampler_descriptor_offset(bind_layout->type),
                   &bind_layout->immutable_samplers[sampler_index], sizeof(struct lp_sampler_descriptor));
         }
      }
   }

   if (lp_lgpu_sim_enabled()) {
      /* Note the set and its binding extents at creation too: a
       * set that is only ever bound (immutable samplers, no
       * update) still needs its extents for dynamic-slot count
       * resolution. The re-note resets both note kinds first. */
      lvp_lgpu_renote_set(set);
   }

   *out_set = set;

   return VK_SUCCESS;
}

void
lvp_descriptor_set_destroy(struct lvp_device *device,
                           struct lvp_descriptor_set *set)
{
   if (lp_lgpu_sim_enabled()) {
      lp_lgpu_forget_desc_set(set->map);
      void *alias = llvmpipe_resource_data(set->bo);
      if (alias && alias != set->map)
         lp_lgpu_forget_desc_set(alias);
   }
   pipe_resource_reference(&set->bo, NULL);
   device->pscreen->unmap_memory(device->pscreen, set->pmem);
   device->pscreen->free_memory(device->pscreen, set->pmem);

   free(set->mutable_types);
   vk_descriptor_set_layout_unref(&device->vk, &set->layout->vk);
   vk_object_base_finish(&set->base);
   vk_free(&device->vk.alloc, set);
}

/* LGPU Landing 1 (ISA section 6): (re)note every buffer
 * descriptor slot of a set from its current contents, under both
 * host bases the set memory is known by (lvp writes through
 * set->map; the JIT resources name the same memory through the
 * bo's data pointer). The sim's descriptor shadow is rebuilt from
 * these notes, so its buffer slots carry GPU addresses while the
 * original memory keeps host pointers for the native path.
 * Called after every write path that can change a buffer
 * descriptor: updates, copies, template updates, and the
 * dynamic-offset adjustment in lvp_execute.c. Mutable
 * bindings are noted by each element's current type (the
 * mutable_types record), so a type switch is carried into
 * the shadow on the next re-note. */
static bool
lvp_lgpu_type_is_buffer(VkDescriptorType type, bool *is_const)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      *is_const = true;
      return true;
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      *is_const = false;
      return true;
   default:
      return false;
   }
}

/* The extent kind of one descriptor type, or -1 when the type
 * carries no image/sampler descriptor a dynamic tex slot can
 * name. */
static int
lvp_lgpu_extent_kind(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      return LP_LGPU_EXTENT_SAMPLED;
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return LP_LGPU_EXTENT_STORAGE;
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return LP_LGPU_EXTENT_SAMPLER;
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return LP_LGPU_EXTENT_COMBINED;
   default:
      return -1;
   }
}

/* The type a descriptor-buffer binding's elements are noted as,
 * from the layout alone (set == NULL path): the layout type for
 * non-mutable bindings; for mutable bindings the singleton
 * allowed type, or UNIFORM_BUFFER as the representative of the
 * uniform+storage pair (identical slot layout; the note size is
 * handled separately). VK_DESCRIPTOR_TYPE_MUTABLE_EXT when the
 * layout does not determine the carriage -- the caller refuses
 * the set. Combined/dynamic/AS/inline singletons are refused:
 * their carriage is not the plain slot noting below. */
static VkDescriptorType
lvp_lgpu_descbuf_effective_type(
   const struct lvp_descriptor_set_binding_layout *bind)
{
   if (bind->type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
      return bind->type;
   if (bind->mutable_type_other || !bind->mutable_type_mask)
      return VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   if (bind->mutable_type_mask ==
       ((1u << VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) |
        (1u << VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)))
      return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   if (bind->mutable_type_mask & (bind->mutable_type_mask - 1))
      return VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   VkDescriptorType type = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   for (uint32_t t = 0; t <= VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT; t++)
      if (bind->mutable_type_mask == (1u << t))
         type = (VkDescriptorType)t;
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return type;
   default:
      return VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   }
}

static bool
lvp_lgpu_descbuf_buffer_pair(
   const struct lvp_descriptor_set_binding_layout *bind)
{
   return bind->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          !bind->mutable_type_other &&
          bind->mutable_type_mask ==
             ((1u << VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) |
              (1u << VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
}

/* Dual-noted mutable bindings (binding_model fallback family,
 * 2026-12-27): a mutable binding whose allowed types are all
 * image kinds (sampled/storage/input/texel) and/or the plain
 * uniform/storage buffer pair is noted for every carriage its
 * elements could currently hold, because the current type of an
 * app-written element is recorded nowhere:
 *  - one image extent per extent kind present, spanning the
 *    whole binding, so a dynamic slot of either kind resolves;
 *  - a buffer note per element when a buffer type is allowed,
 *    so the shadow rewrites the element's first word to the GPU
 *    address of whatever it names (buffer data, or a texel
 *    descriptor's base -- the same backing either way).
 * Soundness rests on the tex table builder's kind validation
 * (lp_lgpu_tex.c): every descriptor-form image element's
 * functions field must be a registered record of the slot's
 * kind (sampled vs storage) before any descriptor
 * byte is dereferenced, and an element of another kind -- or
 * buffer bytes where an image descriptor was expected, whose
 * functions field is not a registered record -- publishes the
 * null entry instead of being reinterpreted. A shader access
 * whose type matches the element's current type (the only
 * defined access) therefore publishes exactly as the
 * non-mutable layout does, and no host pointer reaches a
 * shader: buffer-form reads go through the shadow, image-form
 * reads through the validated builder. Sampler/combined (the
 * sampler half has no registry-validated kind), dynamic-buffer
 * (offset adjustment), AS (device-address form) and inline
 * types stay refused. */
static bool
lvp_lgpu_descbuf_mutable_dual(
   const struct lvp_descriptor_set_binding_layout *bind)
{
   const uint32_t allowed =
      (1u << VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) |
      (1u << VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) |
      (1u << VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) |
      (1u << VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) |
      (1u << VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) |
      (1u << VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) |
      (1u << VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
   return bind->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          !bind->mutable_type_other && bind->mutable_type_mask &&
          !(bind->mutable_type_mask & ~allowed);
}

/* Extent kinds present in a dual-noted binding, as a bitmask of
 * 1 << LP_LGPU_EXTENT_*. */
static unsigned
lvp_lgpu_descbuf_dual_extent_kinds(
   const struct lvp_descriptor_set_binding_layout *bind)
{
   unsigned kinds = 0;
   if (bind->mutable_type_mask &
       ((1u << VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) |
        (1u << VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)))
      kinds |= 1u << LP_LGPU_EXTENT_SAMPLED;
   if (bind->mutable_type_mask &
       ((1u << VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) |
        (1u << VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) |
        (1u << VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)))
      kinds |= 1u << LP_LGPU_EXTENT_STORAGE;
   return kinds;
}

static bool
lvp_lgpu_descbuf_dual_has_buffer(
   const struct lvp_descriptor_set_binding_layout *bind)
{
   return bind->mutable_type_mask &
          ((1u << VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) |
           (1u << VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
}

/* A dual-noted binding whose buffer carriage is ambiguous with
 * another allowed type: the note size cannot come from
 * num_elements (its meaning depends on the unrecorded current
 * type), so it names the registered range remaining at the
 * data pointer, as the uniform+storage pair already does. */
static bool
lvp_lgpu_descbuf_dual_buffer_ambiguous(
   const struct lvp_descriptor_set_binding_layout *bind)
{
   return lvp_lgpu_descbuf_mutable_dual(bind) &&
          lvp_lgpu_descbuf_dual_has_buffer(bind) &&
          (bind->mutable_type_mask &
           (bind->mutable_type_mask - 1));
}

/* The shared re-note core: note every buffer/AS slot and image
 * extent of the set at base, from the layout and the descriptor
 * bytes themselves. set is the legacy descriptor set when there
 * is one (its mutable-type record gives each mutable element's
 * effective type); a descriptor-buffer set has no set object --
 * the app wrote the bytes into its own buffer -- so set is NULL,
 * types come from the layout alone, and a layout carrying a
 * mutable binding is refused before this core runs (the current
 * type of a mutable element is recorded nowhere). size is the
 * set extent: the legacy bo size, or the layout size plus inline
 * uniform blocks for a descriptor buffer. */
static void
lvp_lgpu_renote_layout_base(const struct lvp_descriptor_set_layout *layout,
                            struct lvp_descriptor_set *set,
                            const uint8_t *base, size_t size)
{
   /* The re-note is authoritative: reset the set's notes first,
    * so a slot whose type switched away from buffer/AS (mutable
    * descriptors) loses its old note instead of having the
    * shadow rewrite the first word of its new image/sampler
    * descriptor. This function is the only note source for a
    * set, so nothing else is wiped. */
   lp_lgpu_note_desc_set(base, size);

   /* Image/sampler binding extents for dynamic-slot count
    * resolution, noted in this same authoritative pass.  A
    * binding notes one extent per maximal same-kind run of its
    * elements (L5; previously a mutable binding noted an extent
    * only when every element mapped to one kind, so a mixed or
    * partly-unwritten mutable array refused publication):
    * lp_lgpu_desc_extent_for clusters a binding's runs across
    * the other-kind gaps and the tex builder publishes the
    * null entry at gap/bias positions, so an element written
    * as another kind reads as the null descriptor through this
    * slot kind instead of being reinterpreted.  A binding
    * alternating kinds past the run cap notes no extent (the
    * previous bounded refusal for that shape). */
   {
      unsigned cap = 0;
      for (uint32_t i = 0; i < layout->binding_count; i++)
         if (layout->binding[i].valid)
            cap += 2 * layout->binding[i].array_size;
      struct lp_lgpu_desc_extent *extents = NULL;
      unsigned n_extents = 0;
      if (cap)
         extents = malloc(cap * sizeof(*extents));
      if (extents) {
         for (uint32_t i = 0; i < layout->binding_count; i++) {
            const struct lvp_descriptor_set_binding_layout *bind =
               &layout->binding[i];
            if (!bind->valid || bind->array_size == 0)
               continue;
            if (!set && lvp_lgpu_descbuf_mutable_dual(bind)) {
               /* Dual-noted mutable binding: one whole-binding
                * extent per kind present; the builder's kind
                * validation nulls the other-kind positions. */
               const unsigned kinds =
                  lvp_lgpu_descbuf_dual_extent_kinds(bind);
               for (unsigned kind = 0; kind < 2; kind++) {
                  if (!(kinds & (1u << kind)))
                     continue;
                  extents[n_extents].offset = bind->offset;
                  extents[n_extents].count = bind->array_size;
                  extents[n_extents].stride = bind->stride;
                  extents[n_extents].bind_end =
                     bind->offset + bind->array_size * bind->stride;
                  extents[n_extents].binding = i;
                  extents[n_extents].kind = (uint8_t)kind;
                  extents[n_extents].planes =
                     (uint8_t)bind->max_plane_count;
                  n_extents++;
               }
               continue;
            }
            const unsigned bind_start = n_extents;
            uint32_t j = 0;
            while (j < bind->array_size) {
               const int kind = lvp_lgpu_extent_kind(
                  set ? lvp_effective_descriptor_type(set, i, j)
                      : lvp_lgpu_descbuf_effective_type(bind));
               uint32_t run = 1;
               while (j + run < bind->array_size &&
                      lvp_lgpu_extent_kind(
                         set ? lvp_effective_descriptor_type(
                                  set, i, j + run)
                             : lvp_lgpu_descbuf_effective_type(bind))
                         == kind)
                  run++;
               if (kind >= 0) {
                  extents[n_extents].offset =
                     bind->offset + j * bind->stride;
                  extents[n_extents].count = run;
                  extents[n_extents].stride = bind->stride;
                  extents[n_extents].bind_end =
                     bind->offset + bind->array_size * bind->stride;
                  extents[n_extents].binding = i;
                  extents[n_extents].kind = (uint8_t)kind;
                  extents[n_extents].planes =
                     (uint8_t)bind->max_plane_count;
                  n_extents++;
               }
               j += run;
            }
            if (n_extents - bind_start > 128)
               n_extents = bind_start;
         }
         lp_lgpu_note_desc_extents(base, extents, n_extents);
         free(extents);
      }
   }

   /* Collect the notes first and hand them over in one bulk call:
    * noting slot by slot re-searched the set's note array for
    * every slot of every re-note, which made a write to a
    * many-descriptor set effectively cubic in its descriptor
    * count (defect 14: the 16K/32K descriptor_limits sets never
    * finished). A mutable element is noted by the type it
    * currently holds, not by its layout type: the layout says
    * MUTABLE_EXT for every element, which is how buffer/AS
    * descriptors written into mutable bindings used to reach
    * the shadow unrewritten, host pointer and all. */
   unsigned total = 0;
   for (uint32_t i = 0; i < layout->binding_count; i++) {
      const struct lvp_descriptor_set_binding_layout *bind =
         &layout->binding[i];
      if (!set || bind->type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
         bool is_const;
         const VkDescriptorType type =
            set ? bind->type : lvp_lgpu_descbuf_effective_type(bind);
         if (lvp_lgpu_type_is_buffer(type, &is_const) ||
             type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR ||
             (!set && lvp_lgpu_descbuf_mutable_dual(bind) &&
              lvp_lgpu_descbuf_dual_has_buffer(bind)))
            total += bind->array_size;
         continue;
      }
      for (uint32_t j = 0; j < bind->array_size; j++) {
         bool is_const;
         const VkDescriptorType type =
            lvp_effective_descriptor_type(set, i, j);
         if (lvp_lgpu_type_is_buffer(type, &is_const) ||
             type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
            total++;
      }
   }
   if (!total)
      return;
   struct lp_lgpu_desc_note *notes = malloc(total * sizeof(*notes));
   if (!notes)
      return;
   unsigned n = 0;
   for (uint32_t i = 0; i < layout->binding_count; i++) {
      const struct lvp_descriptor_set_binding_layout *bind =
         &layout->binding[i];
      for (uint32_t j = 0; j < bind->array_size; j++) {
         const VkDescriptorType type =
            set ? lvp_effective_descriptor_type(set, i, j)
                : lvp_lgpu_descbuf_effective_type(bind);
         bool is_const;
         const bool dual_buffer =
            !set && lvp_lgpu_descbuf_mutable_dual(bind) &&
            lvp_lgpu_descbuf_dual_has_buffer(bind);
         if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
            /* An AS descriptor is a bare u64 device address in set
             * memory.  Note it like a buffer slot so the shadow
             * carries the GPU address of the AS range and the
             * range joins the launch region table; without the
             * note a shader-side traversal dereferences the wrong
             * address space.  The value's form depends on the set
             * kind: a legacy set holds the host VA lvp assigned, a
             * descriptor-buffer set holds the app-visible device
             * address verbatim -- the registry GPU address while
             * the sim is enabled, already the value the shadow
             * must carry, noted here by its host-resolved target.
             * The size is the registered range remaining at the
             * target, not 0: a size-0 note resolves by earliest
             * containment, and a small stale registration inside
             * the AS buffer's host range (a recycled allocation
             * from an earlier submission) would win over the AS
             * buffer's own range, publishing a root address whose
             * region ends before the traversal's first node read.
             * Naming the full remaining extent forces resolution
             * to a range that actually contains the AS.  A VA
             * naming no registered range (capture-replay form) is
             * left unnoted, keeping the set memory's value, exactly
             * as the heap-copy publication leaves it. */
            uint64_t va;
            memcpy(&va, base + bind->offset + j * bind->stride, 8);
            const void *data = NULL;
            if (va && va <= UINT32_MAX)
               data = lp_lgpu_host_addr_for((uint32_t)va);
            else if (va &&
                     lp_lgpu_gpu_addr_of((const void *)(uintptr_t)va))
               data = (const void *)(uintptr_t)va;
            if (!data)
               continue;
            notes[n].slot_off = bind->offset + j * bind->stride;
            notes[n].data = data;
            notes[n].size =
               (uint32_t)MIN2(lp_lgpu_registered_range_remaining(data),
                              (size_t)UINT32_MAX);
            n++;
            continue;
         }
         if (!lvp_lgpu_type_is_buffer(type, &is_const) &&
             !dual_buffer)
            continue;
         struct lp_buffer_descriptor *desc =
            (struct lp_buffer_descriptor *)(base + bind->offset +
                                            j * bind->stride);
         notes[n].slot_off = (uint32_t)((uint8_t *)&desc->jit - base);
         notes[n].data = is_const ? (const void *)desc->jit.f
                                  : (const void *)desc->jit.u;
         if (!set && (lvp_lgpu_descbuf_buffer_pair(bind) ||
                      lvp_lgpu_descbuf_dual_buffer_ambiguous(bind))) {
            /* Uniform+storage mutable pair: num_elements means
             * elements x4 for uniform, bytes for storage, and the
             * element's current type is unrecorded. The shadow
             * keeps num_elements verbatim (the shader-declared
             * type's robust bound stays correct); the note size
             * only has to name a containing registered range, so
             * use the range remaining at the data pointer (0 for
             * the null/fake-const descriptor, as today). */
            notes[n].size = desc->jit.num_elements
               ? (uint32_t)MIN2(
                    lp_lgpu_registered_range_remaining(notes[n].data),
                    (size_t)UINT32_MAX)
               : 0;
         } else {
            notes[n].size = (uint32_t)(is_const
                                          ? (size_t)desc->jit.num_elements * 4
                                          : (size_t)desc->jit.num_elements);
         }
         n++;
      }
   }
   lp_lgpu_note_desc_buffers(base, notes, n);
   free(notes);
}

static void
lvp_lgpu_renote_set_base(struct lvp_descriptor_set *set,
                         const uint8_t *base)
{
   lvp_lgpu_renote_layout_base(set->layout, set, base,
                               set->bo->width0);
}

/* Note a descriptor-buffer set from its layout and the app bytes
 * at base (descriptor_buffer mechanism): buffer slots are noted
 * by layout type reading the host pointer out of app memory, AS
 * slots by their host-resolved target, image extents for dynamic
 * tex slots -- the same shadow a legacy set gets, so FS/CS/VS
 * translate instead of falling back and no host pointer reaches a
 * shader (the shadow is the only carrier; app memory is never
 * rewritten here). Called at offsets execution and re-called at
 * draw/dispatch/trace emission, because the app can change the
 * contents between binds without re-binding offsets.
 *
 * Refusal predicates (accounted publish decline to native
 * fallback, never a crash, never a raw publish):
 *  - a mutable binding whose allowed-type set does not determine
 *    the carriage from the layout alone: the current type of
 *    each mutable element is recorded nowhere for app-written
 *    bytes (vkGetDescriptorEXT + copy, aliasing views), so
 *    noting cannot know whether a slot holds a buffer (rewrite)
 *    or an image (leave). Singleton allowed sets and the
 *    uniform+storage buffer pair are determined and noted
 *    (lvp_lgpu_descbuf_effective_type), and image/buffer-kind
 *    allowed sets are dual-noted under builder kind validation
 *    (lvp_lgpu_descbuf_mutable_dual);
 *  - an extent not backed by the allocation the base names
 *    (no registered range contains it, or the layout extent
 *    runs past the registered range: sparse holes inside the
 *    descriptor extent and rebind races land here). */
void
lvp_lgpu_renote_descriptor_buffer(
   const struct lvp_descriptor_set_layout *layout,
   const uint8_t *base)
{
   if (!lp_lgpu_sim_enabled() || !layout || !base)
      return;
   size_t size = layout->size;
   bool mutable_layout = false;
   for (uint32_t i = 0; i < layout->binding_count; i++) {
      size += layout->binding[i].uniform_block_size;
      if (layout->binding[i].valid &&
          lvp_lgpu_descbuf_effective_type(&layout->binding[i]) ==
             VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          !lvp_lgpu_descbuf_mutable_dual(&layout->binding[i]))
         mutable_layout = true;
   }
   if (mutable_layout ||
       lp_lgpu_registered_range_remaining(base) < size) {
      lp_lgpu_refuse_desc_set(base, size);
      return;
   }
   lvp_lgpu_renote_layout_base(layout, NULL, base, size);
}

void
lvp_lgpu_renote_set(struct lvp_descriptor_set *set)
{
   if (!lp_lgpu_sim_enabled() || !set)
      return;
   lvp_lgpu_renote_set_base(set, set->map);
   void *alias = llvmpipe_resource_data(set->bo);
   if (alias && alias != set->map)
      lvp_lgpu_renote_set_base(set, (const uint8_t *)alias);
}

VKAPI_ATTR VkResult VKAPI_CALL lvp_AllocateDescriptorSets(
    VkDevice                                    _device,
    const VkDescriptorSetAllocateInfo*          pAllocateInfo,
    VkDescriptorSet*                            pDescriptorSets)
{
   VK_FROM_HANDLE(lvp_device, device, _device);
   VK_FROM_HANDLE(lvp_descriptor_pool, pool, pAllocateInfo->descriptorPool);
   VkResult result = VK_SUCCESS;
   struct lvp_descriptor_set *set;
   uint32_t i;

   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(lvp_descriptor_set_layout, layout,
                      pAllocateInfo->pSetLayouts[i]);

      result = lvp_descriptor_set_create(device, layout, &set);
      if (result != VK_SUCCESS)
         break;

      list_addtail(&set->link, &pool->sets);
      pDescriptorSets[i] = lvp_descriptor_set_to_handle(set);
   }

   if (result != VK_SUCCESS)
      lvp_FreeDescriptorSets(_device, pAllocateInfo->descriptorPool,
                             i, pDescriptorSets);

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL lvp_FreeDescriptorSets(
    VkDevice                                    _device,
    VkDescriptorPool                            descriptorPool,
    uint32_t                                    count,
    const VkDescriptorSet*                      pDescriptorSets)
{
   VK_FROM_HANDLE(lvp_device, device, _device);
   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(lvp_descriptor_set, set, pDescriptorSets[i]);

      if (!set)
         continue;
      list_del(&set->link);
      lvp_descriptor_set_destroy(device, set);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL lvp_UpdateDescriptorSets(
    VkDevice                                    _device,
    uint32_t                                    descriptorWriteCount,
    const VkWriteDescriptorSet*                 pDescriptorWrites,
    uint32_t                                    descriptorCopyCount,
    const VkCopyDescriptorSet*                  pDescriptorCopies)
{
   VK_FROM_HANDLE(lvp_device, device, _device);

   /* LGPU: the re-note reads the set's current contents, so one
    * re-note per touched set per call is enough; noting after
    * every write entry made an N-entry update of an N-slot set
    * quadratic in re-notes alone (defect 14). A set is flushed
    * when the writes move on to another set, and after the loop. */
   struct lvp_descriptor_set *renote_pending = NULL;
   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[i];
      VK_FROM_HANDLE(lvp_descriptor_set, set, write->dstSet);
      if (set != renote_pending) {
         if (renote_pending)
            lvp_lgpu_renote_set(renote_pending);
         renote_pending = set;
      }
      const struct lvp_descriptor_set_binding_layout *bind_layout =
         &set->layout->binding[write->dstBinding];

      /* LGPU: a write into a mutable binding is a type switch;
       * record the new current type for the re-note. */
      lvp_record_mutable_types(set, write->dstBinding,
                               write->dstArrayElement,
                               write->descriptorCount,
                               write->descriptorType);

      if (write->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         const VkWriteDescriptorSetInlineUniformBlock *uniform_data =
            vk_find_struct_const(write->pNext, WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
         assert(uniform_data);
         memcpy((uint8_t *)set->map + bind_layout->uniform_block_offset + write->dstArrayElement, uniform_data->pData, uniform_data->dataSize);
         continue;
      }

      uint8_t *descs = set->map + bind_layout->offset + (write->dstArrayElement * bind_layout->stride);

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
         if (!bind_layout->immutable_samplers) {
            for (uint32_t j = 0; j < write->descriptorCount; j++) {
               VK_FROM_HANDLE(lvp_sampler, sampler, write->pImageInfo[j].sampler);
               struct lp_sampler_descriptor *desc = (struct lp_sampler_descriptor *)(descs + j * bind_layout->stride);
               for (unsigned k = 0; k < bind_layout->max_plane_count; k++)
                  desc[k] = sampler->desc;
            }
         }
         break;

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            VK_FROM_HANDLE(lvp_image_view, iview,
                            write->pImageInfo[j].imageView);
            struct lvp_image_sampler_descriptor *desc = (struct lvp_image_sampler_descriptor *)(descs + j * bind_layout->stride);
            if (iview) {
               unsigned plane_count = iview->plane_count;

               for (unsigned p = 0; p < plane_count; p++) {
                  lp_jit_bindless_texture_from_pipe(&desc[p].image.texture, &iview->planes[p].sv);
                  desc[p].image.functions = iview->planes[p].texture_handle->functions;
               }

               if (!bind_layout->immutable_samplers) {
                  VK_FROM_HANDLE(lvp_sampler, sampler,
                                  write->pImageInfo[j].sampler);

                  for (unsigned p = 0; p < plane_count; p++) {
                     desc[p].sampler = sampler->desc;
                  }
               }
            } else {
               for (unsigned k = 0; k < bind_layout->max_plane_count; k++) {
                  desc[k].image.functions = device->null_texture_handle->functions;
                  desc[k].sampler.sampler_index = 0;
               }
            }
         }
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            VK_FROM_HANDLE(lvp_image_view, iview,
                            write->pImageInfo[j].imageView);
            struct lp_image_descriptor *desc = (struct lp_image_descriptor *)(descs + j * bind_layout->stride);
            if (iview) {
               unsigned plane_count = iview->plane_count;

               for (unsigned p = 0; p < plane_count; p++) {
                  lp_jit_bindless_texture_from_pipe(&desc[p].texture, &iview->planes[p].sv);
                  desc[p].functions = iview->planes[p].texture_handle->functions;
               }
            } else {
               for (unsigned k = 0; k < bind_layout->max_plane_count; k++)
                  desc[k].functions = device->null_texture_handle->functions;
            }
         }
         break;
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            VK_FROM_HANDLE(lvp_image_view, iview,
                            write->pImageInfo[j].imageView);
            struct lp_image_descriptor *desc = (struct lp_image_descriptor *)(descs + j * bind_layout->stride);
            if (iview) {
               unsigned plane_count = iview->plane_count;

               for (unsigned p = 0; p < plane_count; p++) {
                  lp_jit_image_from_pipe(&desc[p].image, &iview->planes[p].iv);
                  desc[p].functions = iview->planes[p].image_handle->functions;
               }
            } else {
               memset(desc, 0, bind_layout->stride);
               for (unsigned k = 0; k < bind_layout->max_plane_count; k++)
                  desc[k].functions = device->null_image_handle->functions;
            }
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: {
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            VK_FROM_HANDLE(lvp_buffer_view, bview,
                            write->pTexelBufferView[j]);
            struct lp_image_descriptor *desc =
               (struct lp_image_descriptor *)(descs + j * bind_layout->stride);
            if (bview) {
               lp_jit_bindless_texture_from_pipe(&desc->texture, &bview->sv);
               desc->functions = bview->texture_handle->functions;
            } else {
               desc->functions = device->null_texture_handle->functions;
            }
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            VK_FROM_HANDLE(lvp_buffer_view, bview,
                           write->pTexelBufferView[j]);
            struct lp_image_descriptor *desc =
               (struct lp_image_descriptor *)(descs + j * bind_layout->stride);
            if (bview) {
               lp_jit_image_from_pipe(&desc->image, &bview->iv);
               desc->functions = bview->image_handle->functions;
            } else {
               memset(&desc->image, 0, sizeof(desc->image));
               desc->functions = device->null_image_handle->functions;
            }
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: {
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            VK_FROM_HANDLE(lvp_buffer, buffer, write->pBufferInfo[j].buffer);
            struct lp_buffer_descriptor *desc =
               (struct lp_buffer_descriptor *)(descs + j * bind_layout->stride);
            if (buffer) {
               struct pipe_constant_buffer ubo = {
                  .buffer = buffer->bo,
                  .buffer_offset = write->pBufferInfo[j].offset,
                  .buffer_size = write->pBufferInfo[j].range,
               };

               if (write->pBufferInfo[j].range == VK_WHOLE_SIZE)
                  ubo.buffer_size = buffer->bo->width0 - ubo.buffer_offset;

               lp_jit_buffer_from_pipe_const(&desc->jit, &ubo, device->pscreen);
            } else {
               lp_jit_buffer_from_pipe_const(&desc->jit, &((struct pipe_constant_buffer){0}), device->pscreen);
            }
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            VK_FROM_HANDLE(lvp_buffer, buffer, write->pBufferInfo[j].buffer);
            struct lp_buffer_descriptor *desc =
               (struct lp_buffer_descriptor *)(descs + j * bind_layout->stride);
            if (buffer) {
               struct pipe_shader_buffer ubo = {
                  .buffer = buffer->bo,
                  .buffer_offset = write->pBufferInfo[j].offset,
                  .buffer_size = write->pBufferInfo[j].range,
               };

               if (write->pBufferInfo[j].range == VK_WHOLE_SIZE)
                  ubo.buffer_size = buffer->bo->width0 - ubo.buffer_offset;

               lp_jit_buffer_from_pipe(&desc->jit, &ubo);
            } else {
               lp_jit_buffer_from_pipe(&desc->jit, &((struct pipe_shader_buffer){0}));
            }
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
         for (uint32_t j = 0; j < write->descriptorCount; j++) {
            const VkWriteDescriptorSetAccelerationStructureKHR *accel_structs =
               vk_find_struct_const(write->pNext, WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
            VK_FROM_HANDLE(vk_acceleration_structure, accel_struct, accel_structs->pAccelerationStructures[j]);
            uint64_t *desc = (uint64_t *)(descs + j * bind_layout->stride);
            *desc = accel_struct ? vk_acceleration_structure_get_va(accel_struct) : 0;
         }
         break;
      }

      default:
         UNREACHABLE("Unsupported descriptor type");
         break;
      }
   }
   if (renote_pending)
      lvp_lgpu_renote_set(renote_pending);

   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[i];
      VK_FROM_HANDLE(lvp_descriptor_set, src, copy->srcSet);
      VK_FROM_HANDLE(lvp_descriptor_set, dst, copy->dstSet);

      const struct lvp_descriptor_set_binding_layout *src_layout =
         &src->layout->binding[copy->srcBinding];
      const struct lvp_descriptor_set_binding_layout *dst_layout =
         &dst->layout->binding[copy->dstBinding];

      if (src_layout->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         memcpy((uint8_t *)dst->map + dst_layout->uniform_block_offset + copy->dstArrayElement,
                (uint8_t *)src->map + src_layout->uniform_block_offset + copy->srcArrayElement,
                copy->descriptorCount);
      } else {
         /* The sizes can be different if mutable descriptors are used. */
         uint32_t desc_size = MIN2(src_layout->stride, dst_layout->stride);
         /* LGPU: the copied elements keep the type they had in
          * the source (a mutable source's current type, else its
          * layout type); snapshot the types first so an
          * overlapping same-set copy cannot read a type it has
          * already overwritten. */
         VkDescriptorType *copy_types = NULL;
         if (dst_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
             copy->descriptorCount)
            copy_types = malloc(copy->descriptorCount *
                                sizeof(VkDescriptorType));
         for (uint32_t j = 0; j < copy->descriptorCount; j++) {
            uint8_t *src_desc = src->map + src_layout->offset + (copy->srcArrayElement + j) * src_layout->stride;
            uint8_t *dst_desc = dst->map + dst_layout->offset + (copy->dstArrayElement + j) * dst_layout->stride;
            if (copy_types)
               copy_types[j] = lvp_effective_descriptor_type(
                  src, copy->srcBinding, copy->srcArrayElement + j);
            memcpy(dst_desc, src_desc, desc_size);
         }
         if (copy_types) {
            for (uint32_t j = 0; j < copy->descriptorCount; j++)
               lvp_record_mutable_types(dst, copy->dstBinding,
                                        copy->dstArrayElement + j,
                                        1, copy_types[j]);
            free(copy_types);
         }
      }
      lvp_lgpu_renote_set(dst);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL lvp_CreateDescriptorPool(
    VkDevice                                    _device,
    const VkDescriptorPoolCreateInfo*           pCreateInfo,
    const VkAllocationCallbacks*                pAllocator,
    VkDescriptorPool*                           pDescriptorPool)
{
   VK_FROM_HANDLE(lvp_device, device, _device);
   struct lvp_descriptor_pool *pool;
   size_t size = sizeof(struct lvp_descriptor_pool);
   pool = vk_zalloc2(&device->vk.alloc, pAllocator, size, 8,
                     VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pool)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&device->vk, &pool->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   pool->flags = pCreateInfo->flags;
   list_inithead(&pool->sets);
   *pDescriptorPool = lvp_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

static void lvp_reset_descriptor_pool(struct lvp_device *device,
                                      struct lvp_descriptor_pool *pool)
{
   struct lvp_descriptor_set *set, *tmp;
   LIST_FOR_EACH_ENTRY_SAFE(set, tmp, &pool->sets, link) {
      list_del(&set->link);
      lvp_descriptor_set_destroy(device, set);
   }
}

VKAPI_ATTR void VKAPI_CALL lvp_DestroyDescriptorPool(
    VkDevice                                    _device,
    VkDescriptorPool                            _pool,
    const VkAllocationCallbacks*                pAllocator)
{
   VK_FROM_HANDLE(lvp_device, device, _device);
   VK_FROM_HANDLE(lvp_descriptor_pool, pool, _pool);

   if (!_pool)
      return;

   lvp_reset_descriptor_pool(device, pool);
   vk_object_base_finish(&pool->base);
   vk_free2(&device->vk.alloc, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL lvp_ResetDescriptorPool(
    VkDevice                                    _device,
    VkDescriptorPool                            _pool,
    VkDescriptorPoolResetFlags                  flags)
{
   VK_FROM_HANDLE(lvp_device, device, _device);
   VK_FROM_HANDLE(lvp_descriptor_pool, pool, _pool);

   lvp_reset_descriptor_pool(device, pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL lvp_GetDescriptorSetLayoutSupport(VkDevice device,
                                       const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
                                       VkDescriptorSetLayoutSupport* pSupport)
{
   const VkDescriptorSetLayoutBindingFlagsCreateInfo *variable_flags =
      vk_find_struct_const(pCreateInfo->pNext, DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   VkDescriptorSetVariableDescriptorCountLayoutSupport *variable_count =
      vk_find_struct(pSupport->pNext, DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT);
   const VkMutableDescriptorTypeCreateInfoEXT *mutable_info =
      vk_find_struct_const(pCreateInfo->pNext, MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);

   if (variable_count) {
      variable_count->maxVariableDescriptorCount = 0;
      if (variable_flags) {
         for (unsigned i = 0; i < variable_flags->bindingCount; i++) {
            if (variable_flags->pBindingFlags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
               variable_count->maxVariableDescriptorCount = MAX_DESCRIPTORS;
         }
      }
   }

   pSupport->supported = true;
   if (mutable_info) {
      for (uint32_t i = 0; i < mutable_info->mutableDescriptorTypeListCount; i++) {
         const VkMutableDescriptorTypeListEXT *type_list = &mutable_info->pMutableDescriptorTypeLists[i];
         for (uint32_t j = 0; j < type_list->descriptorTypeCount; j++) {
            /* Combined image samplers use a different offset for sampler descriptors which
             * lvp_nir_lower_pipeline_layout would has to account for. For mutable descriptors,
             * the pass cannot know the descriptor type and apply the offset.
             */
            if (type_list->pDescriptorTypes[j] == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
               pSupport->supported = false;
               break;
            }
         }
      }
   }
}

void
lvp_descriptor_set_update_with_template(VkDevice _device, VkDescriptorSet descriptorSet,
                                        VkDescriptorUpdateTemplate descriptorUpdateTemplate,
                                        const void *pData)
{
   VK_FROM_HANDLE(lvp_device, device, _device);
   VK_FROM_HANDLE(lvp_descriptor_set, set, descriptorSet);
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, descriptorUpdateTemplate);
   uint32_t i, j;

   for (i = 0; i < templ->entry_count; ++i) {
      struct vk_descriptor_template_entry *entry = &templ->entries[i];

      const uint8_t *pSrc = ((const uint8_t *) pData) + entry->offset;

      const struct lvp_descriptor_set_binding_layout *bind_layout =
         &set->layout->binding[entry->binding];

      /* LGPU: template update into a mutable binding records
       * the new current type, as the write path does. */
      lvp_record_mutable_types(set, entry->binding,
                               entry->array_element,
                               entry->array_count, entry->type);

      if (entry->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         memcpy((uint8_t *)set->map + bind_layout->uniform_block_offset + entry->array_element, pSrc, entry->array_count);
         continue;
      }

      for (j = 0; j < entry->array_count; ++j) {
         uint8_t *descs = set->map + bind_layout->offset + (entry->array_element + j) * bind_layout->stride;

         switch (entry->type) {
         case VK_DESCRIPTOR_TYPE_SAMPLER: {
            VkDescriptorImageInfo *info = (VkDescriptorImageInfo *)pSrc;
            VK_FROM_HANDLE(lvp_sampler, sampler, info->sampler);
            struct lp_sampler_descriptor *sampler_desc = (struct lp_sampler_descriptor *)descs;
            for (unsigned k = 0; k < bind_layout->max_plane_count; k++)
               sampler_desc[k] = sampler->desc;
            break;
         }
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
            VkDescriptorImageInfo *info = (VkDescriptorImageInfo *)pSrc;
            VK_FROM_HANDLE(lvp_image_view, iview, info->imageView);

            struct lvp_image_sampler_descriptor *desc = (struct lvp_image_sampler_descriptor *)descs;

            if (iview) {
               for (unsigned p = 0; p < iview->plane_count; p++) {
                  lp_jit_bindless_texture_from_pipe(&desc[p].image.texture, &iview->planes[p].sv);
                  desc[p].image.functions = iview->planes[p].texture_handle->functions;
               }

               if (!bind_layout->immutable_samplers) {
                  VK_FROM_HANDLE(lvp_sampler, sampler, info->sampler);

                  for (unsigned p = 0; p < iview->plane_count; p++) {
                     desc[p].sampler = sampler->desc;
                  }
               }
            } else {
               for (unsigned k = 0; k < bind_layout->max_plane_count; k++) {
                  desc[k].image.functions = device->null_texture_handle->functions;
                  desc[k].sampler.sampler_index = 0;
               }
            }
            break;
         }
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: {
            VkDescriptorImageInfo *info = (VkDescriptorImageInfo *)pSrc;
            VK_FROM_HANDLE(lvp_image_view, iview, info->imageView);

            struct lp_image_descriptor *image_desc = (struct lp_image_descriptor *)descs;

            if (iview) {
               for (unsigned p = 0; p < iview->plane_count; p++) {
                  lp_jit_bindless_texture_from_pipe(&image_desc[p].texture, &iview->planes[p].sv);
                  image_desc[p].functions = iview->planes[p].texture_handle->functions;
               }
            } else {
               for (unsigned k = 0; k < bind_layout->max_plane_count; k++)
                  image_desc[k].functions = device->null_texture_handle->functions;
            }
            break;
         }
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
            VK_FROM_HANDLE(lvp_image_view, iview,
                            ((VkDescriptorImageInfo *)pSrc)->imageView);

            struct lp_image_descriptor *image_desc = (struct lp_image_descriptor *)descs;

            if (iview) {
               for (unsigned p = 0; p < iview->plane_count; p++) {
                  lp_jit_image_from_pipe(&image_desc[p].image, &iview->planes[p].iv);
                  image_desc[p].functions = iview->planes[p].image_handle->functions;
               }
            } else {
               memset(image_desc, 0, bind_layout->stride);
               for (unsigned k = 0; k < bind_layout->max_plane_count; k++)
                  image_desc[k].functions = device->null_image_handle->functions;
            }
            break;
         }
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: {
            VK_FROM_HANDLE(lvp_buffer_view, bview,
                            *(VkBufferView *)pSrc);
            struct lp_image_descriptor *image_desc = (struct lp_image_descriptor *)descs;
            if (bview) {
               lp_jit_bindless_texture_from_pipe(&image_desc->texture, &bview->sv);
               image_desc->functions = bview->texture_handle->functions;
            } else {
               image_desc->functions = device->null_texture_handle->functions;
            }
            break;
         }
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
            VK_FROM_HANDLE(lvp_buffer_view, bview,
                            *(VkBufferView *)pSrc);
            struct lp_image_descriptor *image_desc = (struct lp_image_descriptor *)descs;
            if (bview) {
               lp_jit_image_from_pipe(&image_desc->image, &bview->iv);
               image_desc->functions = bview->image_handle->functions;
            } else {
               memset(&image_desc->image, 0, sizeof(image_desc->image));
               image_desc->functions = device->null_image_handle->functions;
            }
            break;
         }

         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: {
            VkDescriptorBufferInfo *info = (VkDescriptorBufferInfo *)pSrc;
            VK_FROM_HANDLE(lvp_buffer, buffer, info->buffer);
            struct lp_buffer_descriptor *buffer_desc = (struct lp_buffer_descriptor *)descs;
            if (buffer) {
               struct pipe_constant_buffer ubo = {
                  .buffer = buffer->bo,
                  .buffer_offset = info->offset,
                  .buffer_size = info->range,
               };

               if (info->range == VK_WHOLE_SIZE)
                  ubo.buffer_size = buffer->bo->width0 - ubo.buffer_offset;

               lp_jit_buffer_from_pipe_const(&buffer_desc->jit, &ubo, device->pscreen);
            } else {
               lp_jit_buffer_from_pipe_const(&buffer_desc->jit, &((struct pipe_constant_buffer){0}), device->pscreen);
            }
            break;
         }

         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
            VkDescriptorBufferInfo *info = (VkDescriptorBufferInfo *)pSrc;
            VK_FROM_HANDLE(lvp_buffer, buffer, info->buffer);
            struct lp_buffer_descriptor *buffer_desc = (struct lp_buffer_descriptor *)descs;
            if (buffer) {
               struct pipe_shader_buffer ubo = {
                  .buffer = buffer->bo,
                  .buffer_offset = info->offset,
                  .buffer_size = info->range,
               };

               if (info->range == VK_WHOLE_SIZE)
                  ubo.buffer_size = buffer->bo->width0 - ubo.buffer_offset;

               lp_jit_buffer_from_pipe(&buffer_desc->jit, &ubo);
            } else {
               lp_jit_buffer_from_pipe(&buffer_desc->jit, &((struct pipe_shader_buffer){0}));
            }
            break;
         }

         case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
            VK_FROM_HANDLE(vk_acceleration_structure, accel_struct, *(VkAccelerationStructureKHR *)pSrc);
            uint64_t *accel_struct_desc = (uint64_t *)descs;
            *accel_struct_desc = accel_struct ? vk_acceleration_structure_get_va(accel_struct) : 0;
            break;
         }

         default:
            UNREACHABLE("Unsupported descriptor type");
            break;
         }

         pSrc += entry->stride;
      }
   }
   lvp_lgpu_renote_set(set);
}

VKAPI_ATTR void VKAPI_CALL
lvp_UpdateDescriptorSetWithTemplate(VkDevice device, VkDescriptorSet descriptorSet,
                                    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
                                    const void *pData)
{
   lvp_descriptor_set_update_with_template(device, descriptorSet, descriptorUpdateTemplate, pData);
}

VKAPI_ATTR void VKAPI_CALL lvp_GetDescriptorSetLayoutSizeEXT(
    VkDevice                                    _device,
    VkDescriptorSetLayout                       _layout,
    VkDeviceSize*                               pSize)
{
   VK_FROM_HANDLE(lvp_descriptor_set_layout, layout, _layout);

   *pSize = layout->size;

   for (unsigned i = 0; i < layout->binding_count; i++)
      *pSize += layout->binding[i].uniform_block_size;
}

VKAPI_ATTR void VKAPI_CALL lvp_GetDescriptorSetLayoutBindingOffsetEXT(
    VkDevice                                    _device,
    VkDescriptorSetLayout                       _layout,
    uint32_t                                    binding,
    VkDeviceSize*                               pOffset)
{
   VK_FROM_HANDLE(lvp_descriptor_set_layout, layout, _layout);
   assert(binding < layout->binding_count);

   const struct lvp_descriptor_set_binding_layout *bind_layout = &layout->binding[binding];
   if (bind_layout->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
      *pOffset = bind_layout->uniform_block_offset;
   else
      *pOffset = bind_layout->offset;
}

/* LGPU Landing 1: an app-supplied device address is a GPU
 * address while the sim is enabled (lvp_GetBufferDeviceAddress
 * hands them out); resolve it back to the host pointer the
 * native descriptor needs. Values that are not registered pass
 * through unchanged. Only a <=32-bit value can be a GPU address
 * this process handed out: a wider value is already a host
 * pointer (the AS encode output, vk_acceleration_structure_
 * get_va) and must pass through untouched -- truncating it to
 * 32 bits aliases whatever registered GPU range its low half
 * lands in once the bump-packed registry grows over that value,
 * which wrote encoded BVHs into unrelated host ranges and
 * poisoned every later RT case in the process (L6). */
void *
lvp_lgpu_resolve_bda(uint64_t addr)
{
   if (addr <= UINT32_MAX && lp_lgpu_sim_enabled()) {
      void *host = lp_lgpu_host_addr_for((uint32_t)addr);
      if (host)
         return host;
   }
   return (void *)(uintptr_t)addr;
}

VKAPI_ATTR void VKAPI_CALL lvp_GetDescriptorEXT(
    VkDevice                                        _device,
    const VkDescriptorGetInfoEXT*                   pCreateInfo,
    size_t                                          size,
    void*                                           pDescriptor)
{
   VK_FROM_HANDLE(lvp_device, device, _device);

   struct lp_image_descriptor *image_desc = pDescriptor;
   struct lvp_image_sampler_descriptor *image_sampler_desc = pDescriptor;
   struct lp_sampler_descriptor *sampler_desc = pDescriptor;
   struct lp_buffer_descriptor *buffer_desc = pDescriptor;
   uint64_t *accel_struct_desc = pDescriptor;

   struct pipe_sampler_state sampler = {
      .seamless_cube_map = 1,
      .max_lod = 0.25,
   };

   switch (pCreateInfo->type) {
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
      UNREACHABLE("this is a spec violation");
      break;
   }
   case VK_DESCRIPTOR_TYPE_SAMPLER: {
      if (pCreateInfo->data.pSampler) {
         VK_FROM_HANDLE(lvp_sampler, sampler, pCreateInfo->data.pSampler[0]);
         *sampler_desc = sampler->desc;
      } else {
         lp_jit_sampler_from_pipe(&sampler_desc->jit, &sampler);
         sampler_desc->sampler_index = 0;
      }
      break;
   }

   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
      const VkDescriptorImageInfo *info = pCreateInfo->data.pCombinedImageSampler;
      if (info && info->imageView) {
         VK_FROM_HANDLE(lvp_image_view, iview, info->imageView);

         unsigned plane_count = iview->plane_count;

         for (unsigned p = 0; p < plane_count; p++) {
            lp_jit_bindless_texture_from_pipe(&image_sampler_desc[p].image.texture, &iview->planes[p].sv);
            image_sampler_desc[p].image.functions = iview->planes[p].texture_handle->functions;

            if (info->sampler) {
               VK_FROM_HANDLE(lvp_sampler, sampler, info->sampler);
               image_sampler_desc[p].sampler = sampler->desc;
            } else {
               lp_jit_sampler_from_pipe(&image_sampler_desc[p].sampler.jit, &sampler);
               image_sampler_desc[p].sampler.sampler_index = 0;
            }
         }
      } else {
         unsigned plane_count = size / sizeof(struct lvp_image_sampler_descriptor);

         for (unsigned p = 0; p < plane_count; p++) {
            image_sampler_desc[p].image.functions = device->null_texture_handle->functions;
            image_sampler_desc[p].sampler.sampler_index = 0;
         }
      }

      break;
   }

   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: {
      if (pCreateInfo->data.pSampledImage && pCreateInfo->data.pSampledImage->imageView) {
         VK_FROM_HANDLE(lvp_image_view, iview, pCreateInfo->data.pSampledImage->imageView);

         unsigned plane_count = iview->plane_count;

         for (unsigned p = 0; p < plane_count; p++) {
            lp_jit_bindless_texture_from_pipe(&image_desc[p].texture, &iview->planes[p].sv);
            image_desc[p].functions = iview->planes[p].texture_handle->functions;
         }
      } else {
         unsigned plane_count = size / sizeof(struct lp_image_descriptor);
         for (unsigned p = 0; p < plane_count; p++)
            image_desc[p].functions = device->null_texture_handle->functions;
      }
      break;
   }

   /* technically these use different pointers, but it's a union, so they're all the same */
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
      if (pCreateInfo->data.pStorageImage && pCreateInfo->data.pStorageImage->imageView) {
         VK_FROM_HANDLE(lvp_image_view, iview, pCreateInfo->data.pStorageImage->imageView);

         unsigned plane_count = iview->plane_count;

         for (unsigned p = 0; p < plane_count; p++) {
            lp_jit_image_from_pipe(&image_desc[p].image, &iview->planes[p].iv);
            image_desc[p].functions = iview->planes[p].image_handle->functions;
         }
      } else {
         memset(image_desc, 0, size);

         unsigned plane_count = size / sizeof(struct lp_image_descriptor);
         for (unsigned p = 0; p < plane_count; p++)
            image_desc[p].functions = device->null_image_handle->functions;
      }
      break;
   }
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: {
      const VkDescriptorAddressInfoEXT *bda = pCreateInfo->data.pUniformTexelBuffer;
      if (bda && bda->address) {
         enum pipe_format pformat = vk_format_to_pipe_format(bda->format);
         lp_jit_bindless_texture_buffer_from_bda(&image_desc->texture, lvp_lgpu_resolve_bda(bda->address));
         image_desc->functions = get_texture_handle_bda(device, bda->address, bda->range, pformat).functions;
      } else {
         memset(image_desc, 0, size);
         image_desc->functions = device->null_texture_handle->functions;
      }
      break;
   }
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
      const VkDescriptorAddressInfoEXT *bda = pCreateInfo->data.pStorageTexelBuffer;
      if (bda && bda->address) {
         enum pipe_format pformat = vk_format_to_pipe_format(bda->format);
         lp_jit_image_buffer_from_bda(&image_desc->image, lvp_lgpu_resolve_bda(bda->address), bda->range, pformat);
         image_desc->functions = get_image_handle_bda(device, bda->address, bda->range, pformat).functions;
      } else {
         memset(image_desc, 0, size);
         image_desc->functions = device->null_image_handle->functions;
      }
      break;
   }
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: {
      const VkDescriptorAddressInfoEXT *bda = pCreateInfo->data.pUniformBuffer;
      if (bda && bda->address) {
         struct pipe_constant_buffer ubo = {
            .user_buffer = lvp_lgpu_resolve_bda(bda->address),
            .buffer_size = bda->range,
         };

         lp_jit_buffer_from_pipe_const(&buffer_desc->jit, &ubo, device->pscreen);
      } else {
         lp_jit_buffer_from_pipe_const(&buffer_desc->jit, &((struct pipe_constant_buffer){0}), device->pscreen);
      }
      break;
   }
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      const VkDescriptorAddressInfoEXT *bda = pCreateInfo->data.pStorageBuffer;
      if (bda && bda->address) {
         lp_jit_buffer_from_bda(&buffer_desc->jit, lvp_lgpu_resolve_bda(bda->address), bda->range);
      } else {
         lp_jit_buffer_from_pipe(&buffer_desc->jit, &((struct pipe_shader_buffer){0}));
      }
      break;
   }
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
      *accel_struct_desc = pCreateInfo->data.accelerationStructure;
      break;
   }
   default:
      UNREACHABLE("Unsupported descriptor type");
      break;
   }
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL lvp_GetPhysicalDeviceDescriptorSizeEXT(
    VkPhysicalDevice        physicalDevice,
    VkDescriptorType        descriptorType)
{
   return lvp_get_descriptor_size(descriptorType);
}

VKAPI_ATTR VkResult VKAPI_CALL lvp_GetImageOpaqueCaptureDataEXT(
   VkDevice                                    device,
   uint32_t                                    imageCount,
   const VkImage*                              pImages,
   VkHostAddressRangeEXT*                      pDatas)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL lvp_WriteSamplerDescriptorsEXT(
    VkDevice                                    _device,
    uint32_t                                    samplerCount,
    const VkSamplerCreateInfo*                  pSamplers,
    const VkHostAddressRangeEXT*                pDescriptors)
{
   VK_FROM_HANDLE(lvp_device, device, _device);

   struct pipe_sampler_state null_sampler = {
      .seamless_cube_map = 1,
      .max_lod = 0.25,
   };

   for (unsigned i = 0; i < samplerCount; i++) {
      struct lp_sampler_descriptor *desc = pDescriptors[i].address;
      /* invariance tests require whole struct to be zeroed */
      memset(desc, 0, sizeof(*desc));
      if (pSamplers) {
         struct vk_sampler_state state;
         vk_sampler_state_init(&state, &pSamplers[i]);
         lvp_sampler_init(device, desc, &state);
      } else {
         lp_jit_sampler_from_pipe(&desc->jit, &null_sampler);
         desc->sampler_index = 0;
      }
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL lvp_WriteResourceDescriptorsEXT(
   VkDevice                                    _device,
   uint32_t                                    resourceCount,
   const VkResourceDescriptorInfoEXT*          pResources,
   const VkHostAddressRangeEXT*                pDescriptors)
{
   VK_FROM_HANDLE(lvp_device, device, _device);

   for (unsigned i = 0; i < resourceCount; i++) {
      struct lp_image_descriptor *image_desc = pDescriptors[i].address;
      struct lp_buffer_descriptor *buffer_desc = pDescriptors[i].address;
      uint64_t *accel_struct_desc = pDescriptors[i].address;

      switch (pResources[i].type) {
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
         /* invariance tests require the descriptor to be zeroed */
         memset(image_desc, 0, sizeof(*image_desc));

         const VkImageDescriptorInfoEXT *image = pResources[i].data.pImage;
         if (image && image->pView) { // 0x7ffff7521080
            VkImageView view;
            device->vk.dispatch_table.CreateImageView(_device, image->pView, NULL, &view);
            VK_FROM_HANDLE(lvp_image_view, iview, view);

            unsigned plane_count = iview->plane_count;

            for (unsigned p = 0; p < plane_count; p++) {
               if (pResources[i].type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
                  lp_jit_bindless_texture_from_pipe(&image_desc[p].texture, &iview->planes[p].sv);
                  image_desc[p].functions = iview->planes[p].texture_handle->functions;
               } else {
                  lp_jit_image_from_pipe(&image_desc[p].image, &iview->planes[p].iv);
                  image_desc[p].functions = iview->planes[p].image_handle->functions;
               }
            }
            device->vk.dispatch_table.DestroyImageView(_device, view, NULL);
         } else {
            if (pResources[i].type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
               image_desc->functions = device->null_texture_handle->functions;
            else
               image_desc->functions = device->null_image_handle->functions;
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: {
         /* invariance tests require the descriptor to be zeroed */
         memset(image_desc, 0, sizeof(*image_desc));

         const VkTexelBufferDescriptorInfoEXT *bda = pResources[i].data.pTexelBuffer;
         if (bda && bda->addressRange.address) {
            enum pipe_format pformat = vk_format_to_pipe_format(bda->format);
            lp_jit_bindless_texture_buffer_from_bda(&image_desc->texture, lvp_lgpu_resolve_bda(bda->addressRange.address));
            image_desc->functions = get_texture_handle_bda(device, bda->addressRange.address, bda->addressRange.size, pformat).functions;
         } else {
            image_desc->functions = device->null_texture_handle->functions;
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
         /* invariance tests require the descriptor to be zeroed */
         memset(image_desc, 0, sizeof(*image_desc));

         const VkTexelBufferDescriptorInfoEXT *bda = pResources[i].data.pTexelBuffer;
         if (bda && bda->addressRange.address) {
            enum pipe_format pformat = vk_format_to_pipe_format(bda->format);
            lp_jit_image_buffer_from_bda(&image_desc->image, lvp_lgpu_resolve_bda(bda->addressRange.address), bda->addressRange.size, pformat);
            image_desc->functions = get_image_handle_bda(device, bda->addressRange.address, bda->addressRange.size, pformat).functions;
         } else {
            image_desc->functions = device->null_image_handle->functions;
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: {
         /* invariance tests require the descriptor to be zeroed */
         memset(buffer_desc, 0, sizeof(buffer_desc->jit));

         const VkDeviceAddressRangeEXT *bda = pResources[i].data.pAddressRange;
         if (bda) {
            struct pipe_constant_buffer ubo = {
               .user_buffer = lvp_lgpu_resolve_bda(bda->address),
               .buffer_size = bda->size,
            };

            lp_jit_buffer_from_pipe_const(&buffer_desc->jit, &ubo, device->pscreen);
         } else {
            lp_jit_buffer_from_pipe_const(&buffer_desc->jit, &((struct pipe_constant_buffer){0}), device->pscreen);
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
         /* invariance tests require the descriptor to be zeroed */
         memset(buffer_desc, 0, sizeof(buffer_desc->jit));

         const VkDeviceAddressRangeEXT *bda = pResources[i].data.pAddressRange;
         if (bda) {
            lp_jit_buffer_from_bda(&buffer_desc->jit, lvp_lgpu_resolve_bda(bda->address), bda->size);
         } else {
            lp_jit_buffer_from_pipe(&buffer_desc->jit, &((struct pipe_shader_buffer){0}));
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
         const VkDeviceAddressRangeEXT *bda = pResources[i].data.pAddressRange;
         *accel_struct_desc = bda ? bda->address : 0;
         break;
      }
      default:
         UNREACHABLE("illegal type passed");
      }
   }
   return VK_SUCCESS;
}
