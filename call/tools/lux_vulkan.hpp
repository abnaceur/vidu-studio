// Vulkan resources for a single speech worker. All calls are synchronous.
// The sole device-local allocation is bounded by the model workspace.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <vector>
#include <vulkan/vulkan.h>

static void check(VkResult result) {
    if (result != VK_SUCCESS)
        throw std::runtime_error("Vulkan speech operation failed");
}
struct Buffer {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    char *data{};
    size_t size{};
};
using Pipeline = VkPipeline;
struct Commands {
    Commands() = default;
    Commands(const Commands &) = delete;
    Commands &operator=(const Commands &) = delete;
    VkInstance instance{};
    VkPhysicalDevice gpu{};
    VkDevice device{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkDescriptorSetLayout resources{};
    VkPipelineLayout layout{};
    VkDescriptorPool heap{};
    VkDescriptorSet set{};
    VkFence fence{};
    VkPhysicalDeviceMemoryProperties types{};
    uint32_t family{};
    Buffer work{}, upload{};
    std::vector<Pipeline> pipelines;
    uint32_t localHeap = UINT32_MAX;
    size_t available() {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                               &b};
        vkGetPhysicalDeviceMemoryProperties2(gpu, &info);
        if (localHeap >= types.memoryHeapCount || b.heapBudget[localHeap] <= b.heapUsage[localHeap])
            return 0;
        return b.heapBudget[localHeap] - b.heapUsage[localHeap];
    }
    void make(Buffer &b, size_t size, bool local) {
        VkBufferCreateInfo desc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        desc.size = size;
        b.size = size;
        desc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (local)
            desc.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(vkCreateBuffer(device, &desc, nullptr, &b.buffer));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = req.size;
        unsigned flags =
            local ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                  : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t type = 0;
        for (; type < types.memoryTypeCount; type++) {
            auto info = types.memoryTypes[type];
            if (!(req.memoryTypeBits & (1u << type)) || (info.propertyFlags & flags) != flags)
                continue;
            bool vram = types.memoryHeaps[info.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
            if (vram != local || (local && info.heapIndex != localHeap))
                continue;
            break;
        }
        if (type == types.memoryTypeCount)
            throw std::runtime_error("No suitable memory type");
        if (local && available() < req.size + (40u << 20))
            throw std::runtime_error("Not enough free video memory");
        alloc.memoryTypeIndex = type;
        check(vkAllocateMemory(device, &alloc, nullptr, &b.memory));
        check(vkBindBufferMemory(device, b.buffer, b.memory, 0));
        if (!local)
            check(vkMapMemory(device, b.memory, 0, size, 0, (void **)&b.data));
    }
    void init(size_t arena, size_t source) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        instanceInfo.pApplicationInfo = &app;
        check(vkCreateInstance(&instanceInfo, nullptr, &instance));
        uint32_t count = 0;
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
        for (auto dev : devices) {
            // Match the NVIDIA 16-series target. Reductions in lux_ops.comp need
            // eight 32-lane subgroups per workgroup and support for shuffle XOR.
            VkPhysicalDeviceSubgroupProperties subgroups{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
            VkPhysicalDeviceProperties2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subgroups};
            vkGetPhysicalDeviceProperties2(dev, &info);
            auto &props = info.properties;
            if (props.vendorID != 0x10de || !std::strstr(props.deviceName, "GTX 16") ||
                props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                props.apiVersion < VK_API_VERSION_1_2 || props.limits.maxStorageBufferRange < arena ||
                props.limits.maxComputeSharedMemorySize < 16448 ||
                props.limits.maxComputeWorkGroupInvocations < 256 || subgroups.subgroupSize != 32 ||
                !(subgroups.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
                !(subgroups.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT))
                continue;
            gpu = dev;
            break;
        }
        if (!gpu)
            throw std::runtime_error("Unsupported graphics device");
        vkGetPhysicalDeviceMemoryProperties(gpu, &types);
        for (unsigned i = 0; i < types.memoryHeapCount; i++) {
            if (types.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                localHeap = i;
                break;
            }
        }
        if (available() < arena + (48u << 20))
            throw std::runtime_error("Insufficient GPU memory");
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
        std::vector<VkQueueFamilyProperties> qs(count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, qs.data());
        family = count;
        for (unsigned i = 0; i < count; i++) {
            if (!(qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
                continue;
            family = i;
            if (!(qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))
                break;
        }
        if (family == count)
            throw std::runtime_error("No compute queue");
        float priority = .2f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = family;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        f11.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                             &f11};
        f12.shaderFloat16 = VK_TRUE;
        const char *extensions[] = {VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
        VkDeviceCreateInfo dev{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f12};
        dev.queueCreateInfoCount = 1;
        dev.pQueueCreateInfos = &q;
        dev.enabledExtensionCount = 1;
        dev.ppEnabledExtensionNames = extensions;
        check(vkCreateDevice(gpu, &dev, nullptr, &device));
        vkGetDeviceQueue(device, family, 0, &queue);
        make(work, arena, true);
        make(upload, source, false);
        VkCommandPoolCreateInfo p{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        p.queueFamilyIndex = family;
        p.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(vkCreateCommandPool(device, &p, nullptr, &pool));
        VkCommandBufferAllocateInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cb.commandPool = pool;
        cb.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &cb, &cmd));
        VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                             VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo r{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        r.bindingCount = 1;
        r.pBindings = &binding;
        check(vkCreateDescriptorSetLayout(device, &r, nullptr, &resources));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &resources;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(device, &pl, nullptr, &layout));
        VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 1;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &poolSize;
        check(vkCreateDescriptorPool(device, &dp, nullptr, &heap));
        VkDescriptorSetAllocateInfo sets{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sets.descriptorPool = heap;
        sets.descriptorSetCount = 1;
        sets.pSetLayouts = &resources;
        check(vkAllocateDescriptorSets(device, &sets, &set));
        VkDescriptorBufferInfo region{work.buffer, 0, arena};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = set;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &region;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device, &fi, nullptr, &fence));
    }
    void release(Buffer &b) {
        if (b.data)
            vkUnmapMemory(device, b.memory);
        vkDestroyBuffer(device, b.buffer, nullptr);
        vkFreeMemory(device, b.memory, nullptr);
    }
    ~Commands() {
        if (device) {
            vkDeviceWaitIdle(device);
            vkDestroyFence(device, fence, nullptr);
            vkDestroyCommandPool(device, pool, nullptr);
            for (auto p : pipelines)
                vkDestroyPipeline(device, p, nullptr);
            vkDestroyDescriptorPool(device, heap, nullptr);
            vkDestroyPipelineLayout(device, layout, nullptr);
            vkDestroyDescriptorSetLayout(device, resources, nullptr);
            release(work);
            release(upload);
            vkDestroyDevice(device, nullptr);
        }
        if (instance)
            vkDestroyInstance(instance, nullptr);
    }
    template <size_t N> VkPipeline shader(const uint32_t (&words)[N]) {
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.pCode = words;
        sm.codeSize = sizeof(words);
        VkShaderModule module;
        check(vkCreateShaderModule(device, &sm, nullptr, &module));
        VkComputePipelineCreateInfo p{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        p.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        p.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        p.stage.module = module;
        p.stage.pName = "main";
        p.layout = layout;
        Pipeline pipe{};
        VkResult result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &p, nullptr, &pipe);
        vkDestroyShaderModule(device, module, nullptr);
        check(result);
        pipelines.push_back(pipe);
        return pipe;
    }
    void begin() {
        check(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo desc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(cmd, &desc));
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    }
    void barrier(bool readback = false) {
        VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        m.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        const auto stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkPipelineStageFlags target = stages;
        if (readback) {
            m.dstAccessMask |= VK_ACCESS_HOST_READ_BIT;
            target |= VK_PIPELINE_STAGE_HOST_BIT;
        }
        vkCmdPipelineBarrier(cmd, stages, target, 0, 1, &m, 0, nullptr, 0, nullptr);
    }
    void copy(Buffer &src, size_t s, Buffer &dst, size_t d, size_t size) {
        if (s + size > src.size || d + size > dst.size || size % 4 || s % 4 || d % 4)
            throw std::runtime_error("Invalid audio copy");
        VkBufferCopy r{s, d, size};
        vkCmdCopyBuffer(cmd, src.buffer, dst.buffer, 1, &r);
        barrier(&dst == &upload);
    }
    void dispatch(Pipeline pipeline, int width, int height, std::initializer_list<int> params,
                  int depth = 1) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, params.size() * sizeof(int),
                           params.begin());
        vkCmdDispatch(cmd, width, height, depth);
        barrier();
    }
    void finish() {
        check(vkEndCommandBuffer(cmd));
    }
    void submit() {
        check(vkResetFences(device, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue, 1, &si, fence));
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    }
};
