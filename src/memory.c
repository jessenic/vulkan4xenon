#include <malloc.h>

#include <vulkan/vulkan.h>

#include "host.h"
#include "objects.h"
#include "xsdk/gpu.h"
#include "xsdk/log.h"

enum {
	// A vertex fetch constant needs a dword address (xsdk:src/gpu_draw.c), and the GPU loads uniform blocks from
	// 64-byte aligned memory (xsdk:include/xsdk/gpu.h).
	BUFFER_ALIGNMENT = 64,
	// A buffer only copied to and from, at a texture fetch's 4 KB, so a copy into an image can draw its rows
	// (command_buffer.c, drawn_upload).
	TRANSFER_ALIGNMENT = 4096,
	// Type 0 is the GPU's write-combined memory; type 1 the CPU's cached memory, for buffers only copied to and from
	// (physical_device.c, vkGetPhysicalDeviceMemoryProperties).
	MEMORY_TYPE_GPU = 0,
	MEMORY_TYPE_CACHED = 1,
	// Cache lines, so a copy's reads don't share a line with anything else.
	CACHED_ALIGNMENT = 128,
	// VK_EXT_external_memory_host's: an image's (image.c, IMAGE_ALIGNMENT).
	IMPORT_ALIGNMENT = 4096,
	// Copies from and to cached memory run on the CPU, so a buffer only copied to and from may take it.
	TRANSFER_USAGE = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
};

// Where the kernel maps physical memory in 64 KB pages, as xsdk_gpu_alloc asks for, and above it the other views of it
// (xenia:src/xenia/memory.cc, the heaps from vA0000000 on).
static const uintptr_t PHYSICAL_FIRST = 0xA0000000;

// The host pointer pAllocateInfo imports, or NULL.
static void *imported_pointer(const VkMemoryAllocateInfo *info)
{
	for (const VkBaseInStructure *next = info->pNext; next; next = next->pNext) {
		if (next->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT)
			return ((const VkImportMemoryHostPointerInfoEXT *)next)->pHostPointer;
	}
	return NULL;
}

// Whether a pointer is into the write-combined physical memory xsdk_gpu_alloc gives, at IMPORT_ALIGNMENT.
static bool importable(const void *pointer)
{
	return !((uintptr_t)pointer % IMPORT_ALIGNMENT) && (uintptr_t)pointer >= PHYSICAL_FIRST;
}

// The GPU reads xsdk_gpu_alloc's memory alone: type 0, and no type for another pointer.
VKAPI_ATTR VkResult VKAPI_CALL vkGetMemoryHostPointerPropertiesEXT(VkDevice device,
	VkExternalMemoryHandleTypeFlagBits handleType, const void *pHostPointer,
	VkMemoryHostPointerPropertiesEXT *pMemoryHostPointerProperties)
{
	(void)device;
	if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT || !importable(pHostPointer))
		return VK_ERROR_INVALID_EXTERNAL_HANDLE;
	pMemoryHostPointerProperties->memoryTypeBits = 1u << MEMORY_TYPE_GPU;
	return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
	const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory)
{
	const uint32_t type = pAllocateInfo->memoryTypeIndex;
	if (type != MEMORY_TYPE_GPU && type != MEMORY_TYPE_CACHED)
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	if (pAllocateInfo->allocationSize > UINT32_MAX)
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	void *const imported = imported_pointer(pAllocateInfo);
	if (imported && (type != MEMORY_TYPE_GPU || !importable(imported)))
		return VK_ERROR_INVALID_EXTERNAL_HANDLE;
	const VkAllocationCallbacks *const allocator = v4x_host_device_allocator(device, pAllocator);
	DeviceMemory *const memory = v4x_host_alloc(allocator, sizeof *memory, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
	if (!memory)
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	memory->size_bytes = (uint32_t)pAllocateInfo->allocationSize;
	memory->cached = type == MEMORY_TYPE_CACHED;
	memory->imported = imported != NULL;
	if (imported)
		memory->pointer = imported;
	else
		memory->pointer =
			memory->cached ? memalign(CACHED_ALIGNMENT, memory->size_bytes) : xsdk_gpu_alloc(memory->size_bytes);
	if (!memory->pointer) {
		xsdk_log_write("vulkan4xenon: %u bytes of %s memory not allocated", (unsigned)memory->size_bytes,
			memory->cached ? "cached" : "GPU");
		v4x_host_free(allocator, memory);
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	}
	memory->address = memory->cached ? 0 : xsdk_gpu_address(memory->pointer);
	*pMemory = v4x_handle(memory);
	return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkFreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *pAllocator)
{
	DeviceMemory *const object = v4x_object(memory);
	if (!object)
		return;
	if (object->cached)
		free((void *)(uintptr_t)object->pointer);
	else if (!object->imported)
		xsdk_gpu_free(object->pointer);
	v4x_host_free(v4x_host_device_allocator(device, pAllocator), object);
}

// Write-combined memory: memcpy into it is safe, and an 8-byte store needs an 8-byte-aligned address (docs/SUPPORT.md).
VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
	VkDeviceSize size, VkMemoryMapFlags flags, void **ppData)
{
	(void)device;
	(void)size;
	(void)flags;
	const DeviceMemory *const object = v4x_object(memory);
	*ppData = (uint8_t *)(uintptr_t)object->pointer + offset;
	return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkUnmapMemory(VkDevice device, VkDeviceMemory memory)
{
	(void)device;
	(void)memory;
}

// Coherent: vkQueueSubmit drains the CPU's write-combining before the GPU reads.
VKAPI_ATTR VkResult VKAPI_CALL vkFlushMappedMemoryRanges(
	VkDevice device, uint32_t memoryRangeCount, const VkMappedMemoryRange *pMemoryRanges)
{
	(void)device;
	(void)memoryRangeCount;
	(void)pMemoryRanges;
	return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkInvalidateMappedMemoryRanges(
	VkDevice device, uint32_t memoryRangeCount, const VkMappedMemoryRange *pMemoryRanges)
{
	(void)device;
	(void)memoryRangeCount;
	(void)pMemoryRanges;
	return VK_SUCCESS;
}

// No memory type is lazily allocated, so all of an allocation is committed.
VKAPI_ATTR void VKAPI_CALL vkGetDeviceMemoryCommitment(
	VkDevice device, VkDeviceMemory memory, VkDeviceSize *pCommittedMemoryInBytes)
{
	(void)device;
	*pCommittedMemoryInBytes = ((const DeviceMemory *)v4x_object(memory))->size_bytes;
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateBuffer(
	VkDevice device, const VkBufferCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer)
{
	if (pCreateInfo->flags)
		return v4x_host_unsupported("sparse buffers");
	Buffer *const buffer = v4x_host_alloc(
		v4x_host_device_allocator(device, pAllocator), sizeof *buffer, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
	if (!buffer)
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	buffer->size = pCreateInfo->size;
	buffer->usage = pCreateInfo->usage;
	*pBuffer = v4x_handle(buffer);
	return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *pAllocator)
{
	v4x_host_free(v4x_host_device_allocator(device, pAllocator), v4x_object(buffer));
}

VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements(
	VkDevice device, VkBuffer buffer, VkMemoryRequirements *pMemoryRequirements)
{
	(void)device;
	const Buffer *const object = v4x_object(buffer);
	const bool transfer = !(object->usage & ~TRANSFER_USAGE);
	*pMemoryRequirements = (VkMemoryRequirements){
		.size = (object->size + BUFFER_ALIGNMENT - 1) & ~(VkDeviceSize)(BUFFER_ALIGNMENT - 1),
		.alignment = transfer ? TRANSFER_ALIGNMENT : BUFFER_ALIGNMENT,
		.memoryTypeBits = 1u << MEMORY_TYPE_GPU | (transfer ? 1u << MEMORY_TYPE_CACHED : 0),
	};
}

VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory(
	VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize memoryOffset)
{
	(void)device;
	Buffer *const object = v4x_object(buffer);
	const DeviceMemory *const bound = v4x_object(memory);
	// Invalid use: only buffers copied to and from take cached memory (vkGetBufferMemoryRequirements).
	if (bound->cached && (object->usage & ~TRANSFER_USAGE)) {
		xsdk_log_write("vulkan4xenon: a buffer the GPU reads bound to cached memory");
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	}
	object->memory = bound;
	object->offset_bytes = (uint32_t)memoryOffset;
	return VK_SUCCESS;
}

// No format has texel buffer features (docs/SUPPORT.md, Formats), so no view is ever made.
VKAPI_ATTR VkResult VKAPI_CALL vkCreateBufferView(VkDevice device, const VkBufferViewCreateInfo *pCreateInfo,
	const VkAllocationCallbacks *pAllocator, VkBufferView *pView)
{
	(void)device;
	(void)pCreateInfo;
	(void)pAllocator;
	(void)pView;
	return v4x_host_unsupported("buffer views");
}

VKAPI_ATTR void VKAPI_CALL vkDestroyBufferView(
	VkDevice device, VkBufferView bufferView, const VkAllocationCallbacks *pAllocator)
{
	(void)device;
	(void)bufferView;
	(void)pAllocator;
}
