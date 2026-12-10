#include "gpu.h"
#include "vk_min.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

namespace {

static constexpr uint32_t kFramesInFlight = 2;
static constexpr uint32_t kSetsPerFrame   = 1024;

VkFormat toVkFormat(TextureFormat fmt) {
    switch (fmt) {
        case TextureFormat::RGBA8_UNORM: return VK_FORMAT_R8G8B8A8_UNORM;
        case TextureFormat::RGBA16F:     return VK_FORMAT_R16G16B16A16_SFLOAT;
        case TextureFormat::RG16F:       return VK_FORMAT_R16G16_SFLOAT;
        case TextureFormat::R32_UINT:    return VK_FORMAT_R32_UINT;
        case TextureFormat::R32F:        return VK_FORMAT_R32_SFLOAT;
        case TextureFormat::RGBA32F:     return VK_FORMAT_R32G32B32A32_SFLOAT;
        case TextureFormat::R16F:        return VK_FORMAT_R16_SFLOAT;
    }
    return VK_FORMAT_R8G8B8A8_UNORM;
}

bool loadSpvFile(const std::string& path, std::vector<uint32_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    out.resize(static_cast<size_t>(sz) / 4);
    f.seekg(0);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

struct VkBufferObj {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint64_t size = 0;
    BufferUsage usage = BufferUsage::Device;
    void* mapped = nullptr;
};

struct VkTextureObj {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView fullView = VK_NULL_HANDLE;
    std::vector<VkImageView> mipViews;
    std::vector<VkImageLayout> mipLayouts;
    TextureDesc desc{};
};

struct VkPipelineObj {
    VkPipeline pipeline = VK_NULL_HANDLE;
};

class VulkanDevice final : public GpuDevice {
public:
    ~VulkanDevice() override { shutdown(); }

    bool init(const GpuInitDesc& desc) override {
        m_headless  = desc.headless;
        m_vsync     = desc.vsync;
        m_width     = std::max(1u, desc.width);
        m_height    = std::max(1u, desc.height);
        m_shaderDir = desc.shaderDir;
        m_hwnd      = reinterpret_cast<HWND>(desc.hwnd);

        if (!m_vk.loadGlobal()) {
            std::fprintf(stderr, "[vk] failed to load vulkan-1.dll\n");
            return false;
        }

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "Spectral-MPM-PathTracer";
        appInfo.apiVersion = VK_API_VERSION_1_3;

        std::vector<const char*> instExts;
        if (!m_headless && m_hwnd) {
            instExts.push_back("VK_KHR_surface");
            instExts.push_back("VK_KHR_win32_surface");
        }

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &appInfo;
        ici.enabledExtensionCount = static_cast<uint32_t>(instExts.size());
        ici.ppEnabledExtensionNames = instExts.empty() ? nullptr : instExts.data();

        if (m_vk.vkCreateInstance(&ici, nullptr, &m_instance) != VK_SUCCESS) {
            std::fprintf(stderr, "[vk] vkCreateInstance failed\n");
            return false;
        }
        if (!m_vk.loadInstance(m_instance)) return false;

        if (!m_headless && m_hwnd) {
            VkWin32SurfaceCreateInfoKHR sci{};
            sci.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
            sci.hinstance = GetModuleHandleA(nullptr);
            sci.hwnd = m_hwnd;
            if (!m_vk.vkCreateWin32SurfaceKHR ||
                m_vk.vkCreateWin32SurfaceKHR(m_instance, &sci, nullptr, &m_surface) != VK_SUCCESS) {
                std::fprintf(stderr, "[vk] vkCreateWin32SurfaceKHR failed\n");
                return false;
            }
        }

        // Select best discrete GPU
        uint32_t gpuCount = 0;
        m_vk.vkEnumeratePhysicalDevices(m_instance, &gpuCount, nullptr);
        if (gpuCount == 0) {
            std::fprintf(stderr, "[vk] no Vulkan physical devices found\n");
            return false;
        }
        std::vector<VkPhysicalDevice> gpus(gpuCount);
        m_vk.vkEnumeratePhysicalDevices(m_instance, &gpuCount, gpus.data());

        int64_t bestScore = -1;
        for (VkPhysicalDevice pd : gpus) {
            VkPhysicalDeviceProperties props{};
            m_vk.vkGetPhysicalDeviceProperties(pd, &props);
            if (props.apiVersion < VK_API_VERSION_1_3) continue;

            uint32_t qfCount = 0;
            m_vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, nullptr);
            std::vector<VkQueueFamilyProperties> qfs(qfCount);
            m_vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, qfs.data());

            uint32_t chosenQf = UINT32_MAX;
            for (uint32_t i = 0; i < qfCount; ++i) {
                VkFlags req = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | (m_surface ? VK_QUEUE_GRAPHICS_BIT : 0);
                if ((qfs[i].queueFlags & req) != req) continue;
                if (m_surface) {
                    VkBool32 sup = VK_FALSE;
                    m_vk.vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, m_surface, &sup);
                    if (!sup) continue;
                }
                chosenQf = i;
                break;
            }
            if (chosenQf == UINT32_MAX) continue;

            VkPhysicalDeviceMemoryProperties mp{};
            m_vk.vkGetPhysicalDeviceMemoryProperties(pd, &mp);
            uint64_t vramMB = 0;
            for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
                if (mp.memoryHeaps[i].flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                    vramMB += mp.memoryHeaps[i].size / (1024ULL * 1024ULL);
            }
            int64_t score = int64_t(vramMB) + ((props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 1000000LL : 0LL);
            if (score > bestScore) {
                bestScore = score;
                m_physDev = pd;
                m_queueFamily = chosenQf;
                m_physProps = props;
                m_memProps = mp;
            }
        }
        if (!m_physDev) {
            std::fprintf(stderr, "[vk] no Vulkan 1.3 capable GPU found\n");
            return false;
        }
        strncpy_s(m_adapterName, sizeof(m_adapterName), m_physProps.deviceName, _TRUNCATE);
        m_timestampPeriodNs = m_physProps.limits.timestampPeriod;

        float qPrio = 1.0f;
        VkDeviceQueueCreateInfo dqci{};
        dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        dqci.queueFamilyIndex = m_queueFamily;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &qPrio;

        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        f13.synchronization2 = VK_TRUE;
        f13.maintenance4 = VK_TRUE;

        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.pNext = &f13;
        f12.descriptorBindingPartiallyBound = VK_TRUE;
        f12.scalarBlockLayout = VK_TRUE;

        std::vector<const char*> devExts;
        if (m_surface) devExts.push_back("VK_KHR_swapchain");

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f12;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;
        dci.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
        dci.ppEnabledExtensionNames = devExts.empty() ? nullptr : devExts.data();

        if (m_vk.vkCreateDevice(m_physDev, &dci, nullptr, &m_device) != VK_SUCCESS) {
            std::fprintf(stderr, "[vk] vkCreateDevice failed\n");
            return false;
        }
        if (!m_vk.loadDevice(m_device)) return false;
        m_vk.vkGetDeviceQueue(m_device, m_queueFamily, 0, &m_queue);

        if (!createSamplersAndLayout()) return false;

        // Command pools & buffers per frame + immediate
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = m_queueFamily;

        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            if (m_vk.vkCreateCommandPool(m_device, &cpci, nullptr, &m_cmdPool[i]) != VK_SUCCESS) return false;
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = m_cmdPool[i];
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            if (m_vk.vkAllocateCommandBuffers(m_device, &cbai, &m_cmdBuf[i]) != VK_SUCCESS) return false;

            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            if (m_vk.vkCreateFence(m_device, &fci, nullptr, &m_fence[i]) != VK_SUCCESS) return false;

            VkSemaphoreCreateInfo smci{};
            smci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            if (m_vk.vkCreateSemaphore(m_device, &smci, nullptr, &m_imgAvailSem[i]) != VK_SUCCESS) return false;
            if (m_vk.vkCreateSemaphore(m_device, &smci, nullptr, &m_renderDoneSem[i]) != VK_SUCCESS) return false;

            VkDescriptorPoolSize poolSizes[] = {
                {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2 * kSetsPerFrame},
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16 * kSetsPerFrame},
                {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  12 * kSetsPerFrame},
                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  12 * kSetsPerFrame},
                {VK_DESCRIPTOR_TYPE_SAMPLER,        2 * kSetsPerFrame}
            };
            VkDescriptorPoolCreateInfo dpci{};
            dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            dpci.maxSets = kSetsPerFrame;
            dpci.poolSizeCount = 5;
            dpci.pPoolSizes = poolSizes;
            if (m_vk.vkCreateDescriptorPool(m_device, &dpci, nullptr, &m_descPool[i]) != VK_SUCCESS) return false;

            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = MAX_GPU_TIMERS * 2;
            if (m_vk.vkCreateQueryPool(m_device, &qpci, nullptr, &m_queryPool[i]) != VK_SUCCESS) return false;
        }

        if (m_vk.vkCreateCommandPool(m_device, &cpci, nullptr, &m_immPool) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo immAi{};
        immAi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        immAi.commandPool = m_immPool;
        immAi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        immAi.commandBufferCount = 1;
        if (m_vk.vkAllocateCommandBuffers(m_device, &immAi, &m_immCmd) != VK_SUCCESS) return false;
        VkFenceCreateInfo immFci{};
        immFci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (m_vk.vkCreateFence(m_device, &immFci, nullptr, &m_immFence) != VK_SUCCESS) return false;

        if (m_surface) {
            if (!createSwapchain()) return false;
        }

        // Dummy resources for unused bindings
        m_dummyCbv   = createBuffer({256, 0, BufferUsage::Uniform, false, "dummy_cbv"});
        m_dummyBuf   = createBuffer({64, 0, BufferUsage::Device, false, "dummy_buf"});
        m_dummyTex2D = createTexture({1, 1, 1, 1, TextureFormat::RGBA8_UNORM, "dummy_tex2d"});
        m_dummyTex3D = createTexture({1, 1, 2, 1, TextureFormat::RGBA8_UNORM, "dummy_tex3d"});

        // Transition dummy textures to GENERAL once
        beginImm();
        transitionImage(m_immCmd, m_textures[m_dummyTex2D.id], -1, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        transitionImage(m_immCmd, m_textures[m_dummyTex3D.id], -1, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        endImm();

        return true;
    }

    void shutdown() override {
        if (!m_device) {
            if (m_instance) {
                if (m_surface) m_vk.vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
                m_vk.vkDestroyInstance(m_instance, nullptr);
                m_instance = nullptr;
            }
            m_vk.unload();
            return;
        }
        waitIdle();

        for (auto& kv : m_pipelines) m_vk.vkDestroyPipeline(m_device, kv.second.pipeline, nullptr);
        m_pipelines.clear();

        for (auto& kv : m_textures) {
            for (VkImageView v : kv.second.mipViews) m_vk.vkDestroyImageView(m_device, v, nullptr);
            if (kv.second.fullView) m_vk.vkDestroyImageView(m_device, kv.second.fullView, nullptr);
            if (kv.second.image) m_vk.vkDestroyImage(m_device, kv.second.image, nullptr);
            if (kv.second.mem) m_vk.vkFreeMemory(m_device, kv.second.mem, nullptr);
        }
        m_textures.clear();

        for (auto& kv : m_buffers) {
            if (kv.second.mapped) m_vk.vkUnmapMemory(m_device, kv.second.mem);
            if (kv.second.buffer) m_vk.vkDestroyBuffer(m_device, kv.second.buffer, nullptr);
            if (kv.second.mem) m_vk.vkFreeMemory(m_device, kv.second.mem, nullptr);
        }
        m_buffers.clear();

        if (m_swapchain) { m_vk.vkDestroySwapchainKHR(m_device, m_swapchain, nullptr); m_swapchain = VK_NULL_HANDLE; }
        if (m_immFence) m_vk.vkDestroyFence(m_device, m_immFence, nullptr);
        if (m_immPool) m_vk.vkDestroyCommandPool(m_device, m_immPool, nullptr);

        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            if (m_queryPool[i]) m_vk.vkDestroyQueryPool(m_device, m_queryPool[i], nullptr);
            if (m_descPool[i]) m_vk.vkDestroyDescriptorPool(m_device, m_descPool[i], nullptr);
            if (m_renderDoneSem[i]) m_vk.vkDestroySemaphore(m_device, m_renderDoneSem[i], nullptr);
            if (m_imgAvailSem[i]) m_vk.vkDestroySemaphore(m_device, m_imgAvailSem[i], nullptr);
            if (m_fence[i]) m_vk.vkDestroyFence(m_device, m_fence[i], nullptr);
            if (m_cmdPool[i]) m_vk.vkDestroyCommandPool(m_device, m_cmdPool[i], nullptr);
        }

        if (m_pipeLayout) m_vk.vkDestroyPipelineLayout(m_device, m_pipeLayout, nullptr);
        if (m_setLayout) m_vk.vkDestroyDescriptorSetLayout(m_device, m_setLayout, nullptr);
        if (m_linearSampler) m_vk.vkDestroySampler(m_device, m_linearSampler, nullptr);
        if (m_pointSampler) m_vk.vkDestroySampler(m_device, m_pointSampler, nullptr);

        m_vk.vkDestroyDevice(m_device, nullptr);
        m_device = nullptr;
        if (m_surface) { m_vk.vkDestroySurfaceKHR(m_instance, m_surface, nullptr); m_surface = VK_NULL_HANDLE; }
        if (m_instance) { m_vk.vkDestroyInstance(m_instance, nullptr); m_instance = nullptr; }
        m_vk.unload();
    }

    void resize(uint32_t width, uint32_t height) override {
        if (width == 0 || height == 0) return;
        if (width == m_width && height == m_height) return;
        waitIdle();
        m_width = width;
        m_height = height;
        if (m_surface) createSwapchain();
    }

    void waitIdle() override {
        if (m_device) m_vk.vkDeviceWaitIdle(m_device);
    }

    BufferHandle createBuffer(const BufferDesc& desc) override {
        uint64_t sz = std::max<uint64_t>(desc.size, 16);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkFlags memReq = 0;
        switch (desc.usage) {
            case BufferUsage::Device:
                bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT | (desc.indirect ? VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT : 0);
                memReq = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                break;
            case BufferUsage::Upload:
                bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
                memReq = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                break;
            case BufferUsage::Uniform:
                bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
                memReq = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                break;
            case BufferUsage::Readback:
                bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                memReq = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                break;
        }

        VkBufferObj obj{};
        obj.size = sz;
        obj.usage = desc.usage;
        if (m_vk.vkCreateBuffer(m_device, &bci, nullptr, &obj.buffer) != VK_SUCCESS) return {};

        VkMemoryRequirements mr{};
        m_vk.vkGetBufferMemoryRequirements(m_device, obj.buffer, &mr);
        uint32_t memType = findMemoryType(mr.memoryTypeBits, memReq);
        if (memType == UINT32_MAX && desc.usage == BufferUsage::Readback) {
            memType = findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        if (memType == UINT32_MAX) {
            m_vk.vkDestroyBuffer(m_device, obj.buffer, nullptr);
            return {};
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = memType;
        if (m_vk.vkAllocateMemory(m_device, &mai, nullptr, &obj.mem) != VK_SUCCESS) {
            m_vk.vkDestroyBuffer(m_device, obj.buffer, nullptr);
            return {};
        }
        m_vk.vkBindBufferMemory(m_device, obj.buffer, obj.mem, 0);

        if (desc.usage != BufferUsage::Device) {
            m_vk.vkMapMemory(m_device, obj.mem, 0, sz, 0, &obj.mapped);
        }

        uint32_t id = ++m_nextId;
        m_buffers.emplace(id, obj);
        return BufferHandle{id};
    }

    void destroyBuffer(BufferHandle h) override {
        auto it = m_buffers.find(h.id);
        if (it == m_buffers.end()) return;
        if (it->second.mapped) m_vk.vkUnmapMemory(m_device, it->second.mem);
        if (it->second.buffer) m_vk.vkDestroyBuffer(m_device, it->second.buffer, nullptr);
        if (it->second.mem) m_vk.vkFreeMemory(m_device, it->second.mem, nullptr);
        m_buffers.erase(it);
    }

    void* mapBuffer(BufferHandle h) override {
        auto it = m_buffers.find(h.id);
        return (it != m_buffers.end()) ? it->second.mapped : nullptr;
    }

    bool uploadBuffer(BufferHandle dst, const void* data, uint64_t bytes, uint64_t dstOffset) override {
        auto it = m_buffers.find(dst.id);
        if (it == m_buffers.end() || !data || bytes == 0) return false;
        if (it->second.mapped && it->second.usage != BufferUsage::Readback) {
            std::memcpy(static_cast<uint8_t*>(it->second.mapped) + dstOffset, data, static_cast<size_t>(bytes));
            return true;
        }
        BufferHandle st = createBuffer({bytes, 0, BufferUsage::Upload, false, "vk_stage"});
        if (!st) return false;
        std::memcpy(mapBuffer(st), data, static_cast<size_t>(bytes));

        beginImm();
        VkBufferCopy cp{0, dstOffset, bytes};
        m_vk.vkCmdCopyBuffer(m_immCmd, m_buffers[st.id].buffer, it->second.buffer, 1, &cp);
        endImm();
        destroyBuffer(st);
        return true;
    }

    TextureHandle createTexture(const TextureDesc& desc) override {
        VkTextureObj tex{};
        tex.desc = desc;
        tex.desc.width = std::max(1u, desc.width);
        tex.desc.height = std::max(1u, desc.height);
        tex.desc.depth = std::max(1u, desc.depth);
        tex.desc.mipLevels = std::max(1u, desc.mipLevels);

        VkFormat fmt = toVkFormat(desc.format);
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = (tex.desc.depth > 1) ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {tex.desc.width, tex.desc.height, tex.desc.depth};
        ici.mipLevels = tex.desc.mipLevels;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        if (m_vk.vkCreateImage(m_device, &ici, nullptr, &tex.image) != VK_SUCCESS) return {};
        VkMemoryRequirements mr{};
        m_vk.vkGetImageMemoryRequirements(m_device, tex.image, &mr);
        uint32_t memType = findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (memType == UINT32_MAX) {
            m_vk.vkDestroyImage(m_device, tex.image, nullptr);
            return {};
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = memType;
        if (m_vk.vkAllocateMemory(m_device, &mai, nullptr, &tex.mem) != VK_SUCCESS) {
            m_vk.vkDestroyImage(m_device, tex.image, nullptr);
            return {};
        }
        m_vk.vkBindImageMemory(m_device, tex.image, tex.mem, 0);

        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = tex.image;
        ivci.viewType = (tex.desc.depth > 1) ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fmt;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, tex.desc.mipLevels, 0, 1};
        if (m_vk.vkCreateImageView(m_device, &ivci, nullptr, &tex.fullView) != VK_SUCCESS) return {};

        tex.mipViews.resize(tex.desc.mipLevels, VK_NULL_HANDLE);
        for (uint32_t m = 0; m < tex.desc.mipLevels; ++m) {
            ivci.subresourceRange.baseMipLevel = m;
            ivci.subresourceRange.levelCount = 1;
            if (m_vk.vkCreateImageView(m_device, &ivci, nullptr, &tex.mipViews[m]) != VK_SUCCESS) return {};
        }
        tex.mipLayouts.assign(tex.desc.mipLevels, VK_IMAGE_LAYOUT_UNDEFINED);

        uint32_t id = ++m_nextId;
        m_textures.emplace(id, std::move(tex));
        return TextureHandle{id};
    }

    void destroyTexture(TextureHandle h) override {
        auto it = m_textures.find(h.id);
        if (it == m_textures.end()) return;
        for (VkImageView v : it->second.mipViews) m_vk.vkDestroyImageView(m_device, v, nullptr);
        if (it->second.fullView) m_vk.vkDestroyImageView(m_device, it->second.fullView, nullptr);
        if (it->second.image) m_vk.vkDestroyImage(m_device, it->second.image, nullptr);
        if (it->second.mem) m_vk.vkFreeMemory(m_device, it->second.mem, nullptr);
        m_textures.erase(it);
    }

    PipelineHandle createComputePipeline(const std::string& shaderName) override {
        std::string path = m_shaderDir + "/spv/" + shaderName + ".spv";
        std::vector<uint32_t> code;
        if (!loadSpvFile(path, code)) {
            std::fprintf(stderr, "[vk] failed to load shader: %s\n", path.c_str());
            return {};
        }

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code.size() * 4;
        smci.pCode = code.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        if (m_vk.vkCreateShaderModule(m_device, &smci, nullptr, &mod) != VK_SUCCESS) {
            std::fprintf(stderr, "[vk] vkCreateShaderModule failed: %s\n", shaderName.c_str());
            return {};
        }

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = m_pipeLayout;

        VkPipelineObj obj{};
        VkResult r = m_vk.vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &cpci, nullptr, &obj.pipeline);
        m_vk.vkDestroyShaderModule(m_device, mod, nullptr);
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "[vk] vkCreateComputePipelines failed: %s\n", shaderName.c_str());
            return {};
        }

        uint32_t id = ++m_nextId;
        m_pipelines.emplace(id, obj);
        return PipelineHandle{id};
    }

    void destroyPipeline(PipelineHandle h) override {
        auto it = m_pipelines.find(h.id);
        if (it != m_pipelines.end()) {
            m_vk.vkDestroyPipeline(m_device, it->second.pipeline, nullptr);
            m_pipelines.erase(it);
        }
    }

    bool beginFrame() override {
        m_frameIdx = m_frameNumber % kFramesInFlight;
        m_vk.vkWaitForFences(m_device, 1, &m_fence[m_frameIdx], VK_TRUE, UINT64_MAX);

        // Readback timestamps from previous execution of this slot
        if (m_frameRan[m_frameIdx]) {
            for (uint32_t p = 0; p < MAX_GPU_TIMERS; ++p) {
                if (!m_passWritten[m_frameIdx][p]) continue;
                uint64_t pair[2] = {};
                if (m_vk.vkGetQueryPoolResults(m_device, m_queryPool[m_frameIdx], p * 2, 2,
                        sizeof(pair), pair, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                    if (pair[1] >= pair[0]) {
                        m_passTimesMs[p] = double(pair[1] - pair[0]) * double(m_timestampPeriodNs) * 1e-6;
                    }
                }
                m_passWritten[m_frameIdx][p] = false;
            }
        }

        m_acquiredSwapIdx = UINT32_MAX;
        if (!m_headless && m_swapchain) {
            VkResult r = m_vk.vkAcquireNextImageKHR(m_device, m_swapchain, UINT64_MAX, m_imgAvailSem[m_frameIdx], VK_NULL_HANDLE, &m_acquiredSwapIdx);
            if (r == VK_ERROR_OUT_OF_DATE_KHR) {
                waitIdle();
                createSwapchain();
                return false;
            }
        }

        m_vk.vkResetFences(m_device, 1, &m_fence[m_frameIdx]);
        m_vk.vkResetCommandPool(m_device, m_cmdPool[m_frameIdx], 0);
        m_vk.vkResetDescriptorPool(m_device, m_descPool[m_frameIdx], 0);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        m_vk.vkBeginCommandBuffer(m_cmdBuf[m_frameIdx], &bi);
        m_vk.vkCmdResetQueryPool(m_cmdBuf[m_frameIdx], m_queryPool[m_frameIdx], 0, MAX_GPU_TIMERS * 2);
        m_recording = true;
        return true;
    }

    void cmdBindPipeline(PipelineHandle p) override {
        auto it = m_pipelines.find(p.id);
        if (it != m_pipelines.end()) {
            m_vk.vkCmdBindPipeline(m_cmdBuf[m_frameIdx], VK_PIPELINE_BIND_POINT_COMPUTE, it->second.pipeline);
        }
    }

    void cmdPushConstants(const void* data, uint32_t bytes) override {
        uint32_t sz = std::min(bytes, 64u);
        if (sz > 0 && data) {
            m_vk.vkCmdPushConstants(m_cmdBuf[m_frameIdx], m_pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, data);
        }
    }

    void cmdBind(const ComputeBindings& b) override {
        VkCommandBuffer cmd = m_cmdBuf[m_frameIdx];

        // Transition bound textures
        std::vector<VkImageMemoryBarrier2> imgBars;
        imgBars.reserve(16);
        auto pushTexTrans = [&](TextureHandle h, int32_t mip, VkImageLayout newLayout, VkFlags64 access) {
            auto it = m_textures.find(h.id);
            if (it == m_textures.end()) return;
            VkTextureObj& tex = it->second;
            uint32_t startM = (mip >= 0) ? static_cast<uint32_t>(mip) : 0;
            uint32_t endM   = (mip >= 0) ? (startM + 1) : tex.desc.mipLevels;
            endM = std::min(endM, tex.desc.mipLevels);
            for (uint32_t m = startM; m < endM; ++m) {
                if (tex.mipLayouts[m] == newLayout) continue;
                VkImageMemoryBarrier2 bar{};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                bar.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                bar.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
                bar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                bar.dstAccessMask = access;
                bar.oldLayout = tex.mipLayouts[m];
                bar.newLayout = newLayout;
                bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bar.image = tex.image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1};
                imgBars.push_back(bar);
                tex.mipLayouts[m] = newLayout;
            }
        };

        for (uint32_t i = 0; i < 8; ++i) {
            if (b.srvTex2D[i].tex) pushTexTrans(b.srvTex2D[i].tex, b.srvTex2D[i].mip, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_2_SHADER_READ_BIT);
            if (b.uavTex2D[i].tex) pushTexTrans(b.uavTex2D[i].tex, b.uavTex2D[i].mip >= 0 ? b.uavTex2D[i].mip : 0, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            if (b.srvTex3D[i].tex) pushTexTrans(b.srvTex3D[i].tex, b.srvTex3D[i].mip, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_2_SHADER_READ_BIT);
            if (b.uavTex3D[i].tex) pushTexTrans(b.uavTex3D[i].tex, b.uavTex3D[i].mip >= 0 ? b.uavTex3D[i].mip : 0, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        }
        if (!imgBars.empty()) {
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = static_cast<uint32_t>(imgBars.size());
            dep.pImageMemoryBarriers = imgBars.data();
            m_vk.vkCmdPipelineBarrier2(cmd, &dep);
        }

        // Allocate descriptor set for this bind
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = m_descPool[m_frameIdx];
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &m_setLayout;
        if (m_vk.vkAllocateDescriptorSets(m_device, &dsai, &set) != VK_SUCCESS) return;

        VkDescriptorBufferInfo bufInfos[18]{};
        VkDescriptorImageInfo  imgInfos[24]{};
        VkWriteDescriptorSet   writes[42]{};
        uint32_t nw = 0, nb = 0, ni = 0;

        auto addBuf = [&](uint32_t binding, VkDescriptorType type, BufferHandle h, BufferHandle fallback) {
            BufferHandle use = h ? h : fallback;
            const VkBufferObj& bo = m_buffers.at(use.id);
            bufInfos[nb] = {bo.buffer, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet& w = writes[nw++];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = set;
            w.dstBinding = binding;
            w.descriptorCount = 1;
            w.descriptorType = type;
            w.pBufferInfo = &bufInfos[nb++];
        };

        auto addImg = [&](uint32_t binding, VkDescriptorType type, TexBind tb, TextureHandle fallback, VkImageLayout layout) {
            TextureHandle use = tb.tex ? tb.tex : fallback;
            const VkTextureObj& to = m_textures.at(use.id);
            VkImageView view = to.fullView;
            if (tb.tex && tb.mip >= 0 && static_cast<uint32_t>(tb.mip) < to.mipViews.size()) {
                view = to.mipViews[tb.mip];
            } else if (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
                view = to.mipViews[0];
            }
            imgInfos[ni] = {VK_NULL_HANDLE, view, tb.tex ? layout : VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet& w = writes[nw++];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = set;
            w.dstBinding = binding;
            w.descriptorCount = 1;
            w.descriptorType = type;
            w.pImageInfo = &imgInfos[ni++];
        };

        for (uint32_t i = 0; i < 2; ++i) addBuf(1 + i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, b.cbv[i], m_dummyCbv);
        for (uint32_t i = 0; i < 8; ++i) addBuf(10 + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b.srvBuf[i], m_dummyBuf);
        for (uint32_t i = 0; i < 8; ++i) addImg(18 + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, b.srvTex2D[i], m_dummyTex2D, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        for (uint32_t i = 0; i < 4; ++i) addImg(26 + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, b.srvTex3D[i], m_dummyTex3D, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        for (uint32_t i = 0; i < 8; ++i) addBuf(40 + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b.uavBuf[i], m_dummyBuf);
        for (uint32_t i = 0; i < 8; ++i) addImg(48 + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, b.uavTex2D[i], m_dummyTex2D, VK_IMAGE_LAYOUT_GENERAL);
        for (uint32_t i = 0; i < 4; ++i) addImg(56 + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, b.uavTex3D[i], m_dummyTex3D, VK_IMAGE_LAYOUT_GENERAL);

        m_vk.vkUpdateDescriptorSets(m_device, nw, writes, 0, nullptr);
        m_vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeLayout, 0, 1, &set, 0, nullptr);
    }

    void cmdDispatch(uint32_t gx, uint32_t gy, uint32_t gz) override {
        if (gx == 0 || gy == 0 || gz == 0) return;
        m_vk.vkCmdDispatch(m_cmdBuf[m_frameIdx], gx, gy, gz);
    }

    void cmdDispatchIndirect(BufferHandle argsBuf, uint64_t byteOffset) override {
        auto it = m_buffers.find(argsBuf.id);
        if (it == m_buffers.end()) return;
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        m_vk.vkCmdPipelineBarrier2(m_cmdBuf[m_frameIdx], &dep);
        m_vk.vkCmdDispatchIndirect(m_cmdBuf[m_frameIdx], it->second.buffer, byteOffset);
    }

    void cmdBarrier() override {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        m_vk.vkCmdPipelineBarrier2(m_cmdBuf[m_frameIdx], &dep);
    }

    void cmdCopyBuffer(BufferHandle dst, uint64_t dstOff, BufferHandle src, uint64_t srcOff, uint64_t bytes) override {
        auto itD = m_buffers.find(dst.id);
        auto itS = m_buffers.find(src.id);
        if (itD == m_buffers.end() || itS == m_buffers.end() || bytes == 0) return;
        cmdBarrier();
        VkBufferCopy cp{srcOff, dstOff, bytes};
        m_vk.vkCmdCopyBuffer(m_cmdBuf[m_frameIdx], itS->second.buffer, itD->second.buffer, 1, &cp);
    }

    void cmdCopyTexture(TextureHandle dst, TextureHandle src) override {
        auto itD = m_textures.find(dst.id);
        auto itS = m_textures.find(src.id);
        if (itD == m_textures.end() || itS == m_textures.end()) return;
        VkCommandBuffer cmd = m_cmdBuf[m_frameIdx];
        transitionImage(cmd, itS->second, -1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        transitionImage(cmd, itD->second, -1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        uint32_t mips = std::min(itD->second.desc.mipLevels, itS->second.desc.mipLevels);
        for (uint32_t m = 0; m < mips; ++m) {
            VkImageCopy cp{};
            cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            cp.extent = {
                std::max(1u, itD->second.desc.width >> m),
                std::max(1u, itD->second.desc.height >> m),
                std::max(1u, itD->second.desc.depth >> m)
            };
            m_vk.vkCmdCopyImage(cmd, itS->second.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                itD->second.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
        }
    }

    void cmdTimestampBegin(uint32_t passId) override {
        if (passId >= MAX_GPU_TIMERS) return;
        m_vk.vkCmdWriteTimestamp(m_cmdBuf[m_frameIdx], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, m_queryPool[m_frameIdx], passId * 2);
    }

    void cmdTimestampEnd(uint32_t passId) override {
        if (passId >= MAX_GPU_TIMERS) return;
        m_vk.vkCmdWriteTimestamp(m_cmdBuf[m_frameIdx], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, m_queryPool[m_frameIdx], passId * 2 + 1);
        m_passWritten[m_frameIdx][passId] = true;
    }

    void endFrame(TextureHandle presentTex) override {
        if (!m_recording) return;
        VkCommandBuffer cmd = m_cmdBuf[m_frameIdx];
        bool doPresent = (!m_headless && m_swapchain && m_acquiredSwapIdx != UINT32_MAX && presentTex);

        if (doPresent) {
            auto it = m_textures.find(presentTex.id);
            if (it != m_textures.end()) {
                VkImage swapImg = m_swapImages[m_acquiredSwapIdx];
                transitionImage(cmd, it->second, 0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

                VkImageMemoryBarrier2 sbIn{};
                sbIn.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                sbIn.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
                sbIn.srcAccessMask = VK_ACCESS_2_NONE;
                sbIn.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                sbIn.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                sbIn.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                sbIn.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                sbIn.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                sbIn.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                sbIn.image = swapImg;
                sbIn.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkDependencyInfo depIn{};
                depIn.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                depIn.imageMemoryBarrierCount = 1;
                depIn.pImageMemoryBarriers = &sbIn;
                m_vk.vkCmdPipelineBarrier2(cmd, &depIn);

                // Blit handles RGBA -> BGRA swizzle and any window resize automatically
                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.srcOffsets[0] = {0, 0, 0};
                blit.srcOffsets[1] = {int32_t(it->second.desc.width), int32_t(it->second.desc.height), 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.dstOffsets[0] = {0, 0, 0};
                blit.dstOffsets[1] = {int32_t(m_swapExtent.width), int32_t(m_swapExtent.height), 1};
                m_vk.vkCmdBlitImage(cmd, it->second.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    swapImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

                VkImageMemoryBarrier2 sbOut{};
                sbOut.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                sbOut.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                sbOut.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                sbOut.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
                sbOut.dstAccessMask = VK_ACCESS_2_NONE;
                sbOut.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                sbOut.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                sbOut.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                sbOut.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                sbOut.image = swapImg;
                sbOut.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkDependencyInfo depOut{};
                depOut.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                depOut.imageMemoryBarrierCount = 1;
                depOut.pImageMemoryBarriers = &sbOut;
                m_vk.vkCmdPipelineBarrier2(cmd, &depOut);
            }
        }

        m_vk.vkEndCommandBuffer(cmd);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VkFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        if (doPresent) {
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &m_imgAvailSem[m_frameIdx];
            si.pWaitDstStageMask = &waitStage;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &m_renderDoneSem[m_frameIdx];
        }
        m_vk.vkQueueSubmit(m_queue, 1, &si, m_fence[m_frameIdx]);

        if (doPresent) {
            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &m_renderDoneSem[m_frameIdx];
            pi.swapchainCount = 1;
            pi.pSwapchains = &m_swapchain;
            pi.pImageIndices = &m_acquiredSwapIdx;
            VkResult pr = m_vk.vkQueuePresentKHR(m_queue, &pi);
            if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) {
                waitIdle();
                createSwapchain();
            }
        }

        m_frameRan[m_frameIdx] = true;
        m_frameNumber++;
        m_recording = false;
    }

    bool readbackTextureRGBA8(TextureHandle tex, std::vector<uint8_t>& outRGBA, uint32_t& outW, uint32_t& outH) override {
        auto it = m_textures.find(tex.id);
        if (it == m_textures.end()) return false;
        VkTextureObj& t = it->second;
        if (t.desc.format != TextureFormat::RGBA8_UNORM) return false;

        waitIdle();
        outW = t.desc.width;
        outH = t.desc.height;
        uint64_t bytes = uint64_t(outW) * outH * 4;
        BufferHandle rb = createBuffer({bytes, 0, BufferUsage::Readback, false, "vk_tex_rb"});
        if (!rb) return false;

        beginImm();
        transitionImage(m_immCmd, t, 0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {outW, outH, 1};
        m_vk.vkCmdCopyImageToBuffer(m_immCmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_buffers[rb.id].buffer, 1, &bic);
        endImm();

        outRGBA.resize(static_cast<size_t>(bytes));
        std::memcpy(outRGBA.data(), mapBuffer(rb), static_cast<size_t>(bytes));
        destroyBuffer(rb);
        return true;
    }

    bool readbackBuffer(BufferHandle src, void* dst, uint64_t bytes, uint64_t srcOffset) override {
        auto it = m_buffers.find(src.id);
        if (it == m_buffers.end() || !dst || bytes == 0) return false;
        waitIdle();
        if (it->second.mapped && it->second.usage == BufferUsage::Readback) {
            std::memcpy(dst, static_cast<const uint8_t*>(it->second.mapped) + srcOffset, static_cast<size_t>(bytes));
            return true;
        }
        BufferHandle rb = createBuffer({bytes, 0, BufferUsage::Readback, false, "vk_buf_rb"});
        if (!rb) return false;
        beginImm();
        VkBufferCopy cp{srcOffset, 0, bytes};
        m_vk.vkCmdCopyBuffer(m_immCmd, it->second.buffer, m_buffers[rb.id].buffer, 1, &cp);
        endImm();
        std::memcpy(dst, mapBuffer(rb), static_cast<size_t>(bytes));
        destroyBuffer(rb);
        return true;
    }

    double      getPassTimeMs(uint32_t passId) const override { return (passId < MAX_GPU_TIMERS) ? m_passTimesMs[passId] : 0.0; }
    BackendType backendType() const override { return BackendType::Vulkan; }
    const char* backendName() const override { return "Vulkan"; }
    const char* adapterName() const override { return m_adapterName; }

private:
    uint32_t findMemoryType(uint32_t typeBits, VkFlags req) const {
        for (uint32_t i = 0; i < m_memProps.memoryTypeCount; ++i) {
            if ((typeBits & (1u << i)) && (m_memProps.memoryTypes[i].propertyFlags & req) == req)
                return i;
        }
        return UINT32_MAX;
    }

    bool createSamplersAndLayout() {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = 1000.0f;
        if (m_vk.vkCreateSampler(m_device, &sci, nullptr, &m_linearSampler) != VK_SUCCESS) return false;

        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        if (m_vk.vkCreateSampler(m_device, &sci, nullptr, &m_pointSampler) != VK_SUCCESS) return false;

        std::vector<VkDescriptorSetLayoutBinding> bindings;
        auto pushB = [&](uint32_t b, VkDescriptorType t, const VkSampler* imm = nullptr) {
            VkDescriptorSetLayoutBinding lb{};
            lb.binding = b;
            lb.descriptorType = t;
            lb.descriptorCount = 1;
            lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            lb.pImmutableSamplers = imm;
            bindings.push_back(lb);
        };
        for (uint32_t i = 0; i < 2; ++i) pushB(1 + i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        for (uint32_t i = 0; i < 8; ++i) pushB(10 + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        for (uint32_t i = 0; i < 8; ++i) pushB(18 + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        for (uint32_t i = 0; i < 4; ++i) pushB(26 + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        for (uint32_t i = 0; i < 8; ++i) pushB(40 + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        for (uint32_t i = 0; i < 8; ++i) pushB(48 + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        for (uint32_t i = 0; i < 4; ++i) pushB(56 + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        pushB(70, VK_DESCRIPTOR_TYPE_SAMPLER, &m_linearSampler);
        pushB(71, VK_DESCRIPTOR_TYPE_SAMPLER, &m_pointSampler);

        std::vector<VkFlags> bFlags(bindings.size(), VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{};
        bfci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bfci.bindingCount = static_cast<uint32_t>(bFlags.size());
        bfci.pBindingFlags = bFlags.data();

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.pNext = &bfci;
        dslci.bindingCount = static_cast<uint32_t>(bindings.size());
        dslci.pBindings = bindings.data();
        if (m_vk.vkCreateDescriptorSetLayout(m_device, &dslci, nullptr, &m_setLayout) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &m_setLayout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        return m_vk.vkCreatePipelineLayout(m_device, &plci, nullptr, &m_pipeLayout) == VK_SUCCESS;
    }

    bool createSwapchain() {
        VkSurfaceCapabilitiesKHR caps{};
        m_vk.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(m_physDev, m_surface, &caps);
        if (caps.currentExtent.width == 0 || caps.currentExtent.height == 0) return false;

        uint32_t fmtCount = 0;
        m_vk.vkGetPhysicalDeviceSurfaceFormatsKHR(m_physDev, m_surface, &fmtCount, nullptr);
        std::vector<VkSurfaceFormatKHR> fmts(fmtCount);
        m_vk.vkGetPhysicalDeviceSurfaceFormatsKHR(m_physDev, m_surface, &fmtCount, fmts.data());
        VkSurfaceFormatKHR chosen = fmts[0];
        for (auto& f : fmts) {
            if (f.format == VK_FORMAT_R8G8B8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosen = f;
                break;
            }
            if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosen = f;
            }
        }

        uint32_t pmCount = 0;
        m_vk.vkGetPhysicalDeviceSurfacePresentModesKHR(m_physDev, m_surface, &pmCount, nullptr);
        std::vector<VkPresentModeKHR> pms(pmCount);
        m_vk.vkGetPhysicalDeviceSurfacePresentModesKHR(m_physDev, m_surface, &pmCount, pms.data());
        VkPresentModeKHR pm = VK_PRESENT_MODE_FIFO_KHR;
        if (!m_vsync) {
            for (auto m : pms) if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) { pm = m; break; }
            if (pm == VK_PRESENT_MODE_FIFO_KHR) {
                for (auto m : pms) if (m == VK_PRESENT_MODE_MAILBOX_KHR) { pm = m; break; }
            }
        }

        m_swapExtent = (caps.currentExtent.width != UINT32_MAX) ? caps.currentExtent : VkExtent2D{m_width, m_height};
        uint32_t imgCount = std::max(caps.minImageCount + 1, 2u);
        if (caps.maxImageCount > 0 && imgCount > caps.maxImageCount) imgCount = caps.maxImageCount;

        VkSwapchainKHR oldSc = m_swapchain;
        VkSwapchainCreateInfoKHR sci{};
        sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        sci.surface = m_surface;
        sci.minImageCount = imgCount;
        sci.imageFormat = chosen.format;
        sci.imageColorSpace = chosen.colorSpace;
        sci.imageExtent = m_swapExtent;
        sci.imageArrayLayers = 1;
        sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        sci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : caps.currentTransform;
        sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        sci.presentMode = pm;
        sci.clipped = VK_TRUE;
        sci.oldSwapchain = oldSc;

        if (m_vk.vkCreateSwapchainKHR(m_device, &sci, nullptr, &m_swapchain) != VK_SUCCESS) return false;
        if (oldSc) m_vk.vkDestroySwapchainKHR(m_device, oldSc, nullptr);

        uint32_t scImgCount = 0;
        m_vk.vkGetSwapchainImagesKHR(m_device, m_swapchain, &scImgCount, nullptr);
        m_swapImages.resize(scImgCount);
        m_vk.vkGetSwapchainImagesKHR(m_device, m_swapchain, &scImgCount, m_swapImages.data());
        return true;
    }

    void transitionImage(VkCommandBuffer cmd, VkTextureObj& tex, int32_t mip, VkImageLayout newLayout, VkFlags64 dstStage, VkFlags64 dstAccess) {
        uint32_t startM = (mip >= 0) ? static_cast<uint32_t>(mip) : 0;
        uint32_t endM   = (mip >= 0) ? (startM + 1) : tex.desc.mipLevels;
        endM = std::min(endM, tex.desc.mipLevels);
        std::vector<VkImageMemoryBarrier2> bars;
        for (uint32_t m = startM; m < endM; ++m) {
            if (tex.mipLayouts[m] == newLayout) continue;
            VkImageMemoryBarrier2 b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
            b.dstStageMask = dstStage;
            b.dstAccessMask = dstAccess;
            b.oldLayout = tex.mipLayouts[m];
            b.newLayout = newLayout;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = tex.image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1};
            bars.push_back(b);
            tex.mipLayouts[m] = newLayout;
        }
        if (!bars.empty()) {
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = static_cast<uint32_t>(bars.size());
            dep.pImageMemoryBarriers = bars.data();
            m_vk.vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

    void beginImm() {
        m_vk.vkResetCommandPool(m_device, m_immPool, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        m_vk.vkBeginCommandBuffer(m_immCmd, &bi);
    }

    void endImm() {
        m_vk.vkEndCommandBuffer(m_immCmd);
        m_vk.vkResetFences(m_device, 1, &m_immFence);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &m_immCmd;
        m_vk.vkQueueSubmit(m_queue, 1, &si, m_immFence);
        m_vk.vkWaitForFences(m_device, 1, &m_immFence, VK_TRUE, UINT64_MAX);
    }

    VkDispatch m_vk{};
    bool m_headless = false;
    bool m_vsync = false;
    bool m_recording = false;
    uint32_t m_width = 1920;
    uint32_t m_height = 1080;
    std::string m_shaderDir = "build";
    HWND m_hwnd = nullptr;
    char m_adapterName[256] = "Vulkan Adapter";

    VkInstance m_instance = nullptr;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    VkPhysicalDevice m_physDev = nullptr;
    VkPhysicalDeviceProperties m_physProps{};
    VkPhysicalDeviceMemoryProperties m_memProps{};
    uint32_t m_queueFamily = 0;
    VkDevice m_device = nullptr;
    VkQueue m_queue = nullptr;

    VkSwapchainKHR m_swapchain = VK_NULL_HANDLE;
    VkExtent2D m_swapExtent{1920, 1080};
    std::vector<VkImage> m_swapImages;
    uint32_t m_acquiredSwapIdx = UINT32_MAX;

    VkSampler m_linearSampler = VK_NULL_HANDLE;
    VkSampler m_pointSampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipeLayout = VK_NULL_HANDLE;

    VkCommandPool m_cmdPool[kFramesInFlight]{};
    VkCommandBuffer m_cmdBuf[kFramesInFlight]{};
    VkFence m_fence[kFramesInFlight]{};
    VkSemaphore m_imgAvailSem[kFramesInFlight]{};
    VkSemaphore m_renderDoneSem[kFramesInFlight]{};
    VkDescriptorPool m_descPool[kFramesInFlight]{};
    VkQueryPool m_queryPool[kFramesInFlight]{};

    VkCommandPool m_immPool = VK_NULL_HANDLE;
    VkCommandBuffer m_immCmd = VK_NULL_HANDLE;
    VkFence m_immFence = VK_NULL_HANDLE;

    float m_timestampPeriodNs = 1.0f;
    uint64_t m_frameNumber = 0;
    uint32_t m_frameIdx = 0;
    bool m_frameRan[kFramesInFlight] = {};
    bool m_passWritten[kFramesInFlight][MAX_GPU_TIMERS] = {};
    double m_passTimesMs[MAX_GPU_TIMERS] = {};

    uint32_t m_nextId = 0;
    std::unordered_map<uint32_t, VkBufferObj> m_buffers;
    std::unordered_map<uint32_t, VkTextureObj> m_textures;
    std::unordered_map<uint32_t, VkPipelineObj> m_pipelines;

    BufferHandle m_dummyCbv{};
    BufferHandle m_dummyBuf{};
    TextureHandle m_dummyTex2D{};
    TextureHandle m_dummyTex3D{};
};

} // namespace

std::unique_ptr<GpuDevice> createVulkanDevice() {
    return std::make_unique<VulkanDevice>();
}
