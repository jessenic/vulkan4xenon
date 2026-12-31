#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "harness.h"
#include "tests.h"
#include "xsdk/log.h"

// Video planes whose height is no multiple of 8, the grid a resolve copies on: R8 images copied on the GPU from rows as
// long as xsdk's linear pitch, whole, at every remainder and at the size of a 1918x1036 film's planes. Each image holds
// the texels' complements before, from a copy of its own on the CPU, so a texel the resolve leaves out shows.

enum {
	FENCE_TIMEOUT_NS = 1000000000,
	MOST_ROW = 2048,
	MOST_ROWS = 1036,
	STAGING_BYTES = MOST_ROW * MOST_ROWS,
	BLOCK = 8,
	MAX_ROWS_LOGGED = 8,
};

typedef struct {
	uint32_t width;
	uint32_t height;
	uint32_t row;
} Size;

static const Size sizes[] = {
	{ 960, 512, 1024 },
	{ 960, 513, 1024 },
	{ 960, 514, 1024 },
	{ 960, 515, 1024 },
	{ 960, 516, 1024 },
	{ 960, 517, 1024 },
	{ 960, 518, 1024 },
	{ 960, 519, 1024 },
	{ 1920, 800, 2048 },
	{ 1920, 1036, 2048 },
	{ 1920, 1034, 2048 },
	{ 1920, 1030, 2048 },
	{ 854, 478, 1024 },
	{ 640, 270, 768 },
};

typedef struct {
	VkBuffer buffer;
	VkDeviceMemory memory;
	void *mapped;
} Memory;

static uint8_t texel(uint32_t x, uint32_t y)
{
	return (uint8_t)(x * 5 + y * 3 + (x >> 8) * 17);
}

static bool make_buffer(const Harness *harness, bool cached, Memory *out)
{
	const VkBufferCreateInfo info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = STAGING_BYTES,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT };
	if (!harness_ok("vkCreateBuffer", vkCreateBuffer(harness->device, &info, NULL, &out->buffer)))
		return false;
	VkMemoryRequirements requirements;
	vkGetBufferMemoryRequirements(harness->device, out->buffer, &requirements);
	VkPhysicalDeviceMemoryProperties properties;
	vkGetPhysicalDeviceMemoryProperties(harness->physical_device, &properties);
	uint32_t type = UINT32_MAX;
	for (uint32_t i = 0; i < properties.memoryTypeCount && type == UINT32_MAX; i++) {
		const bool is_cached = (properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
		if ((requirements.memoryTypeBits & 1u << i) && is_cached == cached)
			type = i;
	}
	if (type == UINT32_MAX)
		return false;
	const VkMemoryAllocateInfo allocate = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = requirements.size, .memoryTypeIndex = type
	};
	return harness_ok("vkAllocateMemory", vkAllocateMemory(harness->device, &allocate, NULL, &out->memory)) &&
		harness_ok("vkBindBufferMemory", vkBindBufferMemory(harness->device, out->buffer, out->memory, 0)) &&
		harness_ok("vkMapMemory", vkMapMemory(harness->device, out->memory, 0, VK_WHOLE_SIZE, 0, &out->mapped));
}

static void free_buffer(const Harness *harness, const Memory *memory)
{
	vkDestroyBuffer(harness->device, memory->buffer, NULL);
	vkFreeMemory(harness->device, memory->memory, NULL);
}

// One copy, in or out, in a submission of its own.
static bool copy(const Harness *harness, VkCommandBuffer commands, VkBuffer buffer, VkImage image, const Size *size,
	uint32_t row, bool in)
{
	const VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	const VkBufferImageCopy region = { .bufferRowLength = row,
		.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.imageExtent = { size->width, size->height, 1 } };
	const VkSubmitInfo submit = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &commands
	};
	if (!harness_ok("vkBeginCommandBuffer", vkBeginCommandBuffer(commands, &begin)))
		return false;
	if (in)
		vkCmdCopyBufferToImage(commands, buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	else
		vkCmdCopyImageToBuffer(commands, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &region);
	const bool done = harness_ok("vkEndCommandBuffer", vkEndCommandBuffer(commands)) &&
		harness_ok("vkQueueSubmit", vkQueueSubmit(harness->queue, 1, &submit, harness->fence)) &&
		harness_ok("vkWaitForFences", vkWaitForFences(harness->device, 1, &harness->fence, VK_TRUE, FENCE_TIMEOUT_NS));
	(void)vkResetFences(harness->device, 1, &harness->fence);
	return done;
}

static uint32_t wrong_texels(const uint8_t *read, const Size *size)
{
	uint32_t wrong = 0;
	uint32_t rows_logged = 0;
	for (uint32_t y = 0; y < size->height; y++) {
		uint32_t in_row = 0;
		uint32_t kept = 0;
		uint32_t first = 0;
		// Which of the first 32 columns of 8 have a wrong texel.
		uint32_t blocks = 0;
		for (uint32_t x = 0; x < size->width; x++) {
			const uint8_t got = read[y * size->width + x];
			if (got == texel(x, y))
				continue;
			if (!in_row++)
				first = x;
			kept += got == (uint8_t)~texel(x, y);
			if (x / BLOCK < 32)
				blocks |= 0x80000000u >> x / BLOCK;
		}
		if (in_row && rows_logged++ < MAX_ROWS_LOGGED)
			xsdk_log_write(
				"plane rows: %ux%u, row %u: %u wrong, %u of them as before the copy, from column %u, blocks %08X",
				(unsigned)size->width, (unsigned)size->height, (unsigned)y, (unsigned)in_row, (unsigned)kept,
				(unsigned)first, (unsigned)blocks);
		wrong += in_row;
	}
	return wrong;
}

static bool check_size(
	const Harness *harness, VkCommandBuffer commands, const Memory *drawn, const Memory *cached, const Size *size)
{
	const VkImageUsageFlags usage =
		VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	VkImage image = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	bool ok = harness_ok(
		"plane", harness_image(harness, VK_FORMAT_R8_UNORM, size->width, size->height, usage, &image, &memory, &view));
	uint8_t *const before = cached->mapped;
	uint8_t *const rows = drawn->mapped;
	for (uint32_t y = 0; y < size->height; y++) {
		for (uint32_t x = 0; x < size->row; x++) {
			rows[y * size->row + x] = x < size->width ? texel(x, y) : 0xAA;
			if (x < size->width)
				before[y * size->width + x] = (uint8_t)~texel(x, y);
		}
	}
	ok = ok && copy(harness, commands, cached->buffer, image, size, 0, true) &&
		copy(harness, commands, drawn->buffer, image, size, size->row, true);
	memset(cached->mapped, 0, size->width * size->height);
	ok = ok && copy(harness, commands, cached->buffer, image, size, 0, false);
	const uint32_t wrong = ok ? wrong_texels(cached->mapped, size) : 1;
	xsdk_log_write("plane rows: %ux%u, %u rows past a multiple of 8: %u texels wrong", (unsigned)size->width,
		(unsigned)size->height, (unsigned)(size->height % BLOCK), (unsigned)wrong);
	vkDestroyImageView(harness->device, view, NULL);
	vkDestroyImage(harness->device, image, NULL);
	vkFreeMemory(harness->device, memory, NULL);
	return ok && !wrong;
}

void test_plane_rows(const Harness *harness)
{
	Memory drawn = { .mapped = NULL };
	Memory cached = { .mapped = NULL };
	VkCommandBuffer commands = VK_NULL_HANDLE;
	const VkCommandBufferAllocateInfo info = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = harness->pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1 };
	const bool made = make_buffer(harness, false, &drawn) && make_buffer(harness, true, &cached) &&
		harness_ok("vkAllocateCommandBuffers", vkAllocateCommandBuffers(harness->device, &info, &commands));
	check("plane rows: the buffers made", made);
	uint32_t right = 0;
	const uint32_t count = sizeof sizes / sizeof sizes[0];
	for (uint32_t i = 0; made && i < count; i++)
		right += check_size(harness, commands, &drawn, &cached, &sizes[i]);
	check("plane rows: R8 planes of heights off the 8-pixel grid copied on the GPU hold every texel", right == count);
	if (commands)
		vkFreeCommandBuffers(harness->device, harness->pool, 1, &commands);
	free_buffer(harness, &cached);
	free_buffer(harness, &drawn);
}
