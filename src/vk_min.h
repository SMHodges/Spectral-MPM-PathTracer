#pragma once
// Self-contained minimal Vulkan 1.3 declarations + dynamic vulkan-1.dll loader (zero SDK required).
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdint>

#define VKAPI_CALL __stdcall
#define VKAPI_PTR  VKAPI_CALL

#define VK_MAKE_API_VERSION(variant, major, minor, patch) \
    ((((uint32_t)(variant)) << 29U) | (((uint32_t)(major)) << 22U) | (((uint32_t)(minor)) << 12U) | ((uint32_t)(patch)))
#define VK_API_VERSION_1_3 VK_MAKE_API_VERSION(0, 1, 3, 0)

#define VK_NULL_HANDLE 0
#define VK_TRUE  1U
#define VK_FALSE 0U
#define VK_QUEUE_FAMILY_IGNORED (~0U)
#define VK_WHOLE_SIZE (~0ULL)
#define VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256U
#define VK_UUID_SIZE 16U
#define VK_MAX_MEMORY_TYPES 32U
#define VK_MAX_MEMORY_HEAPS 16U

typedef uint32_t VkBool32;
typedef uint32_t VkFlags;
typedef uint64_t VkFlags64;
typedef uint64_t VkDeviceSize;

// Dispatchable handles (pointers)
typedef struct VkInstance_T*       VkInstance;
typedef struct VkPhysicalDevice_T* VkPhysicalDevice;
typedef struct VkDevice_T*         VkDevice;
typedef struct VkQueue_T*          VkQueue;
typedef struct VkCommandBuffer_T*  VkCommandBuffer;

// Non-dispatchable handles (64-bit on x64)
typedef uint64_t VkSurfaceKHR;
typedef uint64_t VkSwapchainKHR;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkBuffer;
typedef uint64_t VkImage;
typedef uint64_t VkImageView;
typedef uint64_t VkSampler;
typedef uint64_t VkShaderModule;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkPipelineCache;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkSemaphore;
typedef uint64_t VkQueryPool;

typedef void (VKAPI_PTR* PFN_vkVoidFunction)(void);

enum VkResult : int32_t {
    VK_SUCCESS = 0,
    VK_NOT_READY = 1,
    VK_TIMEOUT = 2,
    VK_SUBOPTIMAL_KHR = 1000001003,
    VK_ERROR_OUT_OF_DATE_KHR = -1000001004
};

enum VkStructureType : int32_t {
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
    VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO = 9,
    VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO = 11,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO = 14,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO = 15,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO = 31,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES = 51,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES = 53,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000,
    VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR = 1000001000,
    VK_STRUCTURE_TYPE_PRESENT_INFO_KHR = 1000001001,
    VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR = 1000009000,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO = 1000161000,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 = 1000314000,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 = 1000314001,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 = 1000314002,
    VK_STRUCTURE_TYPE_DEPENDENCY_INFO = 1000314003
};

enum VkPhysicalDeviceType : int32_t {
    VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
    VK_PHYSICAL_DEVICE_TYPE_CPU = 4
};

enum VkFormat : int32_t {
    VK_FORMAT_UNDEFINED = 0,
    VK_FORMAT_R8G8B8A8_UNORM = 37,
    VK_FORMAT_B8G8R8A8_UNORM = 44,
    VK_FORMAT_R16_SFLOAT = 76,
    VK_FORMAT_R16G16_SFLOAT = 83,
    VK_FORMAT_R16G16B16A16_SFLOAT = 97,
    VK_FORMAT_R32_UINT = 98,
    VK_FORMAT_R32_SFLOAT = 100,
    VK_FORMAT_R32G32B32A32_SFLOAT = 109
};

enum VkImageType : int32_t {
    VK_IMAGE_TYPE_1D = 0,
    VK_IMAGE_TYPE_2D = 1,
    VK_IMAGE_TYPE_3D = 2
};

enum VkImageViewType : int32_t {
    VK_IMAGE_VIEW_TYPE_2D = 1,
    VK_IMAGE_VIEW_TYPE_3D = 2
};

enum VkImageTiling : int32_t {
    VK_IMAGE_TILING_OPTIMAL = 0,
    VK_IMAGE_TILING_LINEAR = 1
};

enum VkImageLayout : int32_t {
    VK_IMAGE_LAYOUT_UNDEFINED = 0,
    VK_IMAGE_LAYOUT_GENERAL = 1,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL = 5,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL = 6,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL = 7,
    VK_IMAGE_LAYOUT_PRESENT_SRC_KHR = 1000001002
};

enum VkSharingMode : int32_t {
    VK_SHARING_MODE_EXCLUSIVE = 0
};

enum VkDescriptorType : int32_t {
    VK_DESCRIPTOR_TYPE_SAMPLER = 0,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE = 2,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE = 3,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
};

enum VkFilter : int32_t {
    VK_FILTER_NEAREST = 0,
    VK_FILTER_LINEAR = 1
};

enum VkSamplerMipmapMode : int32_t {
    VK_SAMPLER_MIPMAP_MODE_NEAREST = 0,
    VK_SAMPLER_MIPMAP_MODE_LINEAR = 1
};

enum VkSamplerAddressMode : int32_t {
    VK_SAMPLER_ADDRESS_MODE_REPEAT = 0,
    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE = 2
};

enum VkCompareOp : int32_t { VK_COMPARE_OP_NEVER = 0 };
enum VkBorderColor : int32_t { VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK = 0 };
enum VkComponentSwizzle : int32_t { VK_COMPONENT_SWIZZLE_IDENTITY = 0 };
enum VkCommandBufferLevel : int32_t { VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0 };
enum VkPipelineBindPoint : int32_t { VK_PIPELINE_BIND_POINT_COMPUTE = 1 };
enum VkQueryType : int32_t { VK_QUERY_TYPE_TIMESTAMP = 2 };
enum VkPresentModeKHR : int32_t {
    VK_PRESENT_MODE_IMMEDIATE_KHR = 0,
    VK_PRESENT_MODE_MAILBOX_KHR = 1,
    VK_PRESENT_MODE_FIFO_KHR = 2
};
enum VkColorSpaceKHR : int32_t { VK_COLOR_SPACE_SRGB_NONLINEAR_KHR = 0 };

// Bit flags
static constexpr VkFlags VK_QUEUE_GRAPHICS_BIT = 0x00000001;
static constexpr VkFlags VK_QUEUE_COMPUTE_BIT  = 0x00000002;
static constexpr VkFlags VK_QUEUE_TRANSFER_BIT = 0x00000004;

static constexpr VkFlags VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT  = 0x00000001;
static constexpr VkFlags VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT  = 0x00000002;
static constexpr VkFlags VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004;
static constexpr VkFlags VK_MEMORY_PROPERTY_HOST_CACHED_BIT   = 0x00000008;

static constexpr VkFlags VK_BUFFER_USAGE_TRANSFER_SRC_BIT     = 0x00000001;
static constexpr VkFlags VK_BUFFER_USAGE_TRANSFER_DST_BIT     = 0x00000002;
static constexpr VkFlags VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT   = 0x00000010;
static constexpr VkFlags VK_BUFFER_USAGE_STORAGE_BUFFER_BIT   = 0x00000020;
static constexpr VkFlags VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT  = 0x00000100;

static constexpr VkFlags VK_IMAGE_USAGE_TRANSFER_SRC_BIT      = 0x00000001;
static constexpr VkFlags VK_IMAGE_USAGE_TRANSFER_DST_BIT      = 0x00000002;
static constexpr VkFlags VK_IMAGE_USAGE_SAMPLED_BIT           = 0x00000004;
static constexpr VkFlags VK_IMAGE_USAGE_STORAGE_BIT           = 0x00000008;
static constexpr VkFlags VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT  = 0x00000010;

static constexpr VkFlags VK_IMAGE_ASPECT_COLOR_BIT            = 0x00000001;
static constexpr VkFlags VK_SAMPLE_COUNT_1_BIT                = 0x00000001;
static constexpr VkFlags VK_SHADER_STAGE_COMPUTE_BIT          = 0x00000020;
static constexpr VkFlags VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002;
static constexpr VkFlags VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT     = 0x00000001;
static constexpr VkFlags VK_FENCE_CREATE_SIGNALED_BIT         = 0x00000001;
static constexpr VkFlags VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR = 0x00000001;
static constexpr VkFlags VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR    = 0x00000001;
static constexpr VkFlags VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT    = 0x00000001;
static constexpr VkFlags VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800;
static constexpr VkFlags VK_PIPELINE_STAGE_TRANSFER_BIT       = 0x00001000;
static constexpr VkFlags VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT = 0x00002000;
static constexpr VkFlags VK_QUERY_RESULT_64_BIT               = 0x00000001;
static constexpr VkFlags VK_QUERY_RESULT_WAIT_BIT             = 0x00000002;
static constexpr VkFlags VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT = 0x00000004;

// Synchronization2 64-bit flags (core in Vulkan 1.3)
static constexpr VkFlags64 VK_PIPELINE_STAGE_2_NONE               = 0ULL;
static constexpr VkFlags64 VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT  = 0x00000002ULL;
static constexpr VkFlags64 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT = 0x00000800ULL;
static constexpr VkFlags64 VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT   = 0x00001000ULL;
static constexpr VkFlags64 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT   = 0x00010000ULL;

static constexpr VkFlags64 VK_ACCESS_2_NONE                       = 0ULL;
static constexpr VkFlags64 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT  = 0x00000001ULL;
static constexpr VkFlags64 VK_ACCESS_2_SHADER_READ_BIT            = 0x00000020ULL;
static constexpr VkFlags64 VK_ACCESS_2_SHADER_WRITE_BIT           = 0x00000040ULL;
static constexpr VkFlags64 VK_ACCESS_2_TRANSFER_READ_BIT          = 0x00000800ULL;
static constexpr VkFlags64 VK_ACCESS_2_TRANSFER_WRITE_BIT         = 0x00001000ULL;
static constexpr VkFlags64 VK_ACCESS_2_MEMORY_READ_BIT            = 0x00008000ULL;
static constexpr VkFlags64 VK_ACCESS_2_MEMORY_WRITE_BIT           = 0x00010000ULL;

struct VkExtent2D { uint32_t width, height; };
struct VkExtent3D { uint32_t width, height, depth; };
struct VkOffset3D { int32_t x, y, z; };

struct VkApplicationInfo {
    VkStructureType sType;
    const void*     pNext;
    const char*     pApplicationName;
    uint32_t        applicationVersion;
    const char*     pEngineName;
    uint32_t        engineVersion;
    uint32_t        apiVersion;
};

struct VkInstanceCreateInfo {
    VkStructureType          sType;
    const void*              pNext;
    VkFlags                  flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char* const*       ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char* const*       ppEnabledExtensionNames;
};

struct VkPhysicalDeviceLimits {
    uint32_t maxImageDimension1D;
    uint32_t maxImageDimension2D;
    uint32_t maxImageDimension3D;
    uint32_t maxImageDimensionCube;
    uint32_t maxImageArrayLayers;
    uint32_t maxTexelBufferElements;
    uint32_t maxUniformBufferRange;
    uint32_t maxStorageBufferRange;
    uint32_t maxPushConstantsSize;
    uint32_t maxMemoryAllocationCount;
    uint32_t maxSamplerAllocationCount;
    VkDeviceSize bufferImageGranularity;
    VkDeviceSize sparseAddressSpaceSize;
    uint32_t maxBoundDescriptorSets;
    uint32_t maxPerStageDescriptorSamplers;
    uint32_t maxPerStageDescriptorUniformBuffers;
    uint32_t maxPerStageDescriptorStorageBuffers;
    uint32_t maxPerStageDescriptorSampledImages;
    uint32_t maxPerStageDescriptorStorageImages;
    uint32_t maxPerStageDescriptorInputAttachments;
    uint32_t maxPerStageResources;
    uint32_t maxDescriptorSetSamplers;
    uint32_t maxDescriptorSetUniformBuffers;
    uint32_t maxDescriptorSetUniformBuffersDynamic;
    uint32_t maxDescriptorSetStorageBuffers;
    uint32_t maxDescriptorSetStorageBuffersDynamic;
    uint32_t maxDescriptorSetSampledImages;
    uint32_t maxDescriptorSetStorageImages;
    uint32_t maxDescriptorSetInputAttachments;
    uint32_t maxVertexInputAttributes;
    uint32_t maxVertexInputBindings;
    uint32_t maxVertexInputAttributeOffset;
    uint32_t maxVertexInputBindingStride;
    uint32_t maxVertexOutputComponents;
    uint32_t maxTessellationGenerationLevel;
    uint32_t maxTessellationPatchSize;
    uint32_t maxTessellationControlPerVertexInputComponents;
    uint32_t maxTessellationControlPerVertexOutputComponents;
    uint32_t maxTessellationControlPerPatchOutputComponents;
    uint32_t maxTessellationControlTotalOutputComponents;
    uint32_t maxTessellationEvaluationInputComponents;
    uint32_t maxTessellationEvaluationOutputComponents;
    uint32_t maxGeometryShaderInvocations;
    uint32_t maxGeometryInputComponents;
    uint32_t maxGeometryOutputComponents;
    uint32_t maxGeometryOutputVertices;
    uint32_t maxGeometryTotalOutputComponents;
    uint32_t maxFragmentInputComponents;
    uint32_t maxFragmentOutputAttachments;
    uint32_t maxFragmentDualSrcAttachments;
    uint32_t maxFragmentCombinedOutputResources;
    uint32_t maxComputeSharedMemorySize;
    uint32_t maxComputeWorkGroupCount[3];
    uint32_t maxComputeWorkGroupInvocations;
    uint32_t maxComputeWorkGroupSize[3];
    uint32_t subPixelPrecisionBits;
    uint32_t subTexelPrecisionBits;
    uint32_t mipmapPrecisionBits;
    uint32_t maxDrawIndexedIndexValue;
    uint32_t maxDrawIndirectCount;
    float    maxSamplerLodBias;
    float    maxSamplerAnisotropy;
    uint32_t maxViewports;
    uint32_t maxViewportDimensions[2];
    float    viewportBoundsRange[2];
    uint32_t viewportSubPixelBits;
    size_t   minMemoryMapAlignment;
    VkDeviceSize minTexelBufferOffsetAlignment;
    VkDeviceSize minUniformBufferOffsetAlignment;
    VkDeviceSize minStorageBufferOffsetAlignment;
    int32_t  minTexelOffset;
    uint32_t maxTexelOffset;
    int32_t  minTexelGatherOffset;
    uint32_t maxTexelGatherOffset;
    float    minInterpolationOffset;
    float    maxInterpolationOffset;
    uint32_t subPixelInterpolationOffsetBits;
    uint32_t maxFramebufferWidth;
    uint32_t maxFramebufferHeight;
    uint32_t maxFramebufferLayers;
    VkFlags  framebufferColorSampleCounts;
    VkFlags  framebufferDepthSampleCounts;
    VkFlags  framebufferStencilSampleCounts;
    VkFlags  framebufferNoAttachmentsSampleCounts;
    uint32_t maxColorAttachments;
    VkFlags  sampledImageColorSampleCounts;
    VkFlags  sampledImageIntegerSampleCounts;
    VkFlags  sampledImageDepthSampleCounts;
    VkFlags  sampledImageStencilSampleCounts;
    VkFlags  storageImageSampleCounts;
    uint32_t maxSampleMaskWords;
    VkBool32 timestampComputeAndGraphics;
    float    timestampPeriod;
    uint32_t maxClipDistances;
    uint32_t maxCullDistances;
    uint32_t maxCombinedClipAndCullDistances;
    uint32_t discreteQueuePriorities;
    float    pointSizeRange[2];
    float    lineWidthRange[2];
    float    pointSizeGranularity;
    float    lineWidthGranularity;
    VkBool32 strictLines;
    VkBool32 standardSampleLocations;
    VkDeviceSize optimalBufferCopyOffsetAlignment;
    VkDeviceSize optimalBufferCopyRowPitchAlignment;
    VkDeviceSize nonCoherentAtomSize;
};

struct VkPhysicalDeviceSparseProperties {
    VkBool32 residencyStandard2DBlockShape;
    VkBool32 residencyStandard2DMultisampleBlockShape;
    VkBool32 residencyStandard3DBlockShape;
    VkBool32 residencyAlignedMipSize;
    VkBool32 residencyNonResidentStrict;
};

struct VkPhysicalDeviceProperties {
    uint32_t                         apiVersion;
    uint32_t                         driverVersion;
    uint32_t                         vendorID;
    uint32_t                         deviceID;
    VkPhysicalDeviceType             deviceType;
    char                             deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t                          pipelineCacheUUID[VK_UUID_SIZE];
    VkPhysicalDeviceLimits           limits;
    VkPhysicalDeviceSparseProperties sparseProperties;
};

struct VkMemoryType { VkFlags propertyFlags; uint32_t heapIndex; };
struct VkMemoryHeap { VkDeviceSize size; VkFlags flags; };
struct VkPhysicalDeviceMemoryProperties {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
};

struct VkQueueFamilyProperties {
    VkFlags    queueFlags;
    uint32_t   queueCount;
    uint32_t   timestampValidBits;
    VkExtent3D minImageTransferGranularity;
};

struct VkPhysicalDeviceFeatures {
    VkBool32 raw[55]; // shaderInt64 is index 52, shaderImageCubeArray etc.
};

struct VkPhysicalDeviceVulkan12Features {
    VkStructureType sType;
    void*           pNext;
    VkBool32        samplerMirrorClampToEdge;
    VkBool32        drawIndirectCount;
    VkBool32        storageBuffer8BitAccess;
    VkBool32        uniformAndStorageBuffer8BitAccess;
    VkBool32        storagePushConstant8;
    VkBool32        shaderBufferInt64Atomics;
    VkBool32        shaderSharedInt64Atomics;
    VkBool32        shaderFloat16;
    VkBool32        shaderInt8;
    VkBool32        descriptorIndexing;
    VkBool32        shaderInputAttachmentArrayDynamicIndex;
    VkBool32        shaderUniformTexelBufferArrayDynamicIndex;
    VkBool32        shaderStorageTexelBufferArrayDynamicIndex;
    VkBool32        shaderUniformBufferArrayNonUniformIndexing;
    VkBool32        shaderSampledImageArrayNonUniformIndexing;
    VkBool32        shaderStorageBufferArrayNonUniformIndexing;
    VkBool32        shaderStorageImageArrayNonUniformIndexing;
    VkBool32        shaderInputAttachmentArrayNonUniformIndexing;
    VkBool32        shaderUniformTexelBufferArrayNonUniformIndexing;
    VkBool32        shaderStorageTexelBufferArrayNonUniformIndexing;
    VkBool32        descriptorBindingUniformBufferUpdateAfterBind;
    VkBool32        descriptorBindingSampledImageUpdateAfterBind;
    VkBool32        descriptorBindingStorageImageUpdateAfterBind;
    VkBool32        descriptorBindingStorageBufferUpdateAfterBind;
    VkBool32        descriptorBindingUniformTexelBufferUpdateAfterBind;
    VkBool32        descriptorBindingStorageTexelBufferUpdateAfterBind;
    VkBool32        descriptorBindingUpdateUnusedWhilePending;
    VkBool32        descriptorBindingPartiallyBound;
    VkBool32        descriptorBindingVariableDescriptorCount;
    VkBool32        runtimeDescriptorArray;
    VkBool32        samplerFilterMinmax;
    VkBool32        scalarBlockLayout;
    VkBool32        imagelessFramebuffer;
    VkBool32        uniformBufferStandardLayout;
    VkBool32        shaderSubgroupExtendedTypes;
    VkBool32        separateDepthStencilLayouts;
    VkBool32        hostQueryReset;
    VkBool32        timelineSemaphore;
    VkBool32        bufferDeviceAddress;
    VkBool32        bufferDeviceAddressCaptureReplay;
    VkBool32        bufferDeviceAddressMultiDevice;
    VkBool32        vulkanMemoryModel;
    VkBool32        vulkanMemoryModelDeviceScope;
    VkBool32        vulkanMemoryModelAvailabilityVisibilityChains;
    VkBool32        shaderOutputViewportIndex;
    VkBool32        shaderOutputLayer;
    VkBool32        subgroupBroadcastDynamicId;
};

struct VkPhysicalDeviceVulkan13Features {
    VkStructureType sType;
    void*           pNext;
    VkBool32        robustImageAccess;
    VkBool32        inlineUniformBlock;
    VkBool32        descriptorBindingInlineUniformBlockUpdateAfterBind;
    VkBool32        pipelineCreationCacheControl;
    VkBool32        privateData;
    VkBool32        shaderDemoteToHelperInvocation;
    VkBool32        shaderTerminateInvocation;
    VkBool32        subgroupSizeControl;
    VkBool32        computeFullSubgroups;
    VkBool32        synchronization2;
    VkBool32        textureCompressionASTC_HDR;
    VkBool32        shaderZeroInitializeWorkgroupMemory;
    VkBool32        dynamicRendering;
    VkBool32        shaderIntegerDotProduct;
    VkBool32        maintenance4;
};

struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
    uint32_t        queueCount;
    const float*    pQueuePriorities;
};

struct VkDeviceCreateInfo {
    VkStructureType                 sType;
    const void*                     pNext;
    VkFlags                         flags;
    uint32_t                        queueCreateInfoCount;
    const VkDeviceQueueCreateInfo*  pQueueCreateInfos;
    uint32_t                        enabledLayerCount;
    const char* const*              ppEnabledLayerNames;
    uint32_t                        enabledExtensionCount;
    const char* const*              ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
};

struct VkWin32SurfaceCreateInfoKHR {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    HINSTANCE       hinstance;
    HWND            hwnd;
};

struct VkSurfaceCapabilitiesKHR {
    uint32_t   minImageCount;
    uint32_t   maxImageCount;
    VkExtent2D currentExtent;
    VkExtent2D minImageExtent;
    VkExtent2D maxImageExtent;
    uint32_t   maxImageArrayLayers;
    VkFlags    supportedTransforms;
    VkFlags    currentTransform;
    VkFlags    supportedCompositeAlpha;
    VkFlags    supportedUsageFlags;
};

struct VkSurfaceFormatKHR {
    VkFormat        format;
    VkColorSpaceKHR colorSpace;
};

struct VkSwapchainCreateInfoKHR {
    VkStructureType  sType;
    const void*      pNext;
    VkFlags          flags;
    VkSurfaceKHR     surface;
    uint32_t         minImageCount;
    VkFormat         imageFormat;
    VkColorSpaceKHR  imageColorSpace;
    VkExtent2D       imageExtent;
    uint32_t         imageArrayLayers;
    VkFlags          imageUsage;
    VkSharingMode    imageSharingMode;
    uint32_t         queueFamilyIndexCount;
    const uint32_t*  pQueueFamilyIndices;
    VkFlags          preTransform;
    VkFlags          compositeAlpha;
    VkPresentModeKHR presentMode;
    VkBool32         clipped;
    VkSwapchainKHR   oldSwapchain;
};

struct VkPresentInfoKHR {
    VkStructureType       sType;
    const void*           pNext;
    uint32_t              waitSemaphoreCount;
    const VkSemaphore*    pWaitSemaphores;
    uint32_t              swapchainCount;
    const VkSwapchainKHR* pSwapchains;
    const uint32_t*       pImageIndices;
    VkResult*             pResults;
};

struct VkBufferCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    VkDeviceSize    size;
    VkFlags         usage;
    VkSharingMode   sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};

struct VkImageCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    VkImageType     imageType;
    VkFormat        format;
    VkExtent3D      extent;
    uint32_t        mipLevels;
    uint32_t        arrayLayers;
    VkFlags         samples;
    VkImageTiling   tiling;
    VkFlags         usage;
    VkSharingMode   sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
    VkImageLayout   initialLayout;
};

struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t     memoryTypeBits;
};

struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkDeviceSize    allocationSize;
    uint32_t        memoryTypeIndex;
};

struct VkComponentMapping {
    VkComponentSwizzle r, g, b, a;
};

struct VkImageSubresourceRange {
    VkFlags  aspectMask;
    uint32_t baseMipLevel;
    uint32_t levelCount;
    uint32_t baseArrayLayer;
    uint32_t layerCount;
};

struct VkImageViewCreateInfo {
    VkStructureType         sType;
    const void*             pNext;
    VkFlags                 flags;
    VkImage                 image;
    VkImageViewType         viewType;
    VkFormat                format;
    VkComponentMapping      components;
    VkImageSubresourceRange subresourceRange;
};

struct VkSamplerCreateInfo {
    VkStructureType      sType;
    const void*          pNext;
    VkFlags              flags;
    VkFilter             magFilter;
    VkFilter             minFilter;
    VkSamplerMipmapMode  mipmapMode;
    VkSamplerAddressMode addressModeU;
    VkSamplerAddressMode addressModeV;
    VkSamplerAddressMode addressModeW;
    float                mipLodBias;
    VkBool32             anisotropyEnable;
    float                maxAnisotropy;
    VkBool32             compareEnable;
    VkCompareOp          compareOp;
    float                minLod;
    float                maxLod;
    VkBorderColor        borderColor;
    VkBool32             unnormalizedCoordinates;
};

struct VkDescriptorSetLayoutBinding {
    uint32_t         binding;
    VkDescriptorType descriptorType;
    uint32_t         descriptorCount;
    VkFlags          stageFlags;
    const VkSampler* pImmutableSamplers;
};

struct VkDescriptorSetLayoutBindingFlagsCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    uint32_t        bindingCount;
    const VkFlags*  pBindingFlags;
};

struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType                     sType;
    const void*                         pNext;
    VkFlags                             flags;
    uint32_t                            bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
    VkFlags  stageFlags;
    uint32_t offset;
    uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
    VkStructureType              sType;
    const void*                  pNext;
    VkFlags                      flags;
    uint32_t                     setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t                     pushConstantRangeCount;
    const VkPushConstantRange*   pPushConstantRanges;
};

struct VkDescriptorPoolSize {
    VkDescriptorType type;
    uint32_t         descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
    VkStructureType             sType;
    const void*                 pNext;
    VkFlags                     flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
    VkStructureType              sType;
    const void*                  pNext;
    VkDescriptorPool             descriptorPool;
    uint32_t                     descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};

struct VkDescriptorBufferInfo {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct VkDescriptorImageInfo {
    VkSampler     sampler;
    VkImageView   imageView;
    VkImageLayout imageLayout;
};

struct VkWriteDescriptorSet {
    VkStructureType               sType;
    const void*                   pNext;
    VkDescriptorSet               dstSet;
    uint32_t                      dstBinding;
    uint32_t                      dstArrayElement;
    uint32_t                      descriptorCount;
    VkDescriptorType              descriptorType;
    const VkDescriptorImageInfo*  pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const uint64_t*               pTexelBufferView;
};

struct VkShaderModuleCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    size_t          codeSize;
    const uint32_t* pCode;
};

struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    VkFlags         stage;
    VkShaderModule  module;
    const char*     pName;
    const void*     pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    VkStructureType                 sType;
    const void*                     pNext;
    VkFlags                         flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout                layout;
    VkPipeline                      basePipelineHandle;
    int32_t                         basePipelineIndex;
};

struct VkCommandPoolCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
    VkStructureType      sType;
    const void*          pNext;
    VkCommandPool        commandPool;
    VkCommandBufferLevel level;
    uint32_t             commandBufferCount;
};

struct VkCommandBufferBeginInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    const void*     pInheritanceInfo;
};

struct VkSubmitInfo {
    VkStructureType        sType;
    const void*            pNext;
    uint32_t               waitSemaphoreCount;
    const VkSemaphore*     pWaitSemaphores;
    const VkFlags*         pWaitDstStageMask;
    uint32_t               commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t               signalSemaphoreCount;
    const VkSemaphore*     pSignalSemaphores;
};

struct VkFenceCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
};

struct VkSemaphoreCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
};

struct VkQueryPoolCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    VkQueryType     queryType;
    uint32_t        queryCount;
    VkFlags         pipelineStatistics;
};

struct VkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
};

struct VkImageSubresourceLayers {
    VkFlags  aspectMask;
    uint32_t mipLevel;
    uint32_t baseArrayLayer;
    uint32_t layerCount;
};

struct VkImageCopy {
    VkImageSubresourceLayers srcSubresource;
    VkOffset3D               srcOffset;
    VkImageSubresourceLayers dstSubresource;
    VkOffset3D               dstOffset;
    VkExtent3D               extent;
};

struct VkImageBlit {
    VkImageSubresourceLayers srcSubresource;
    VkOffset3D               srcOffsets[2];
    VkImageSubresourceLayers dstSubresource;
    VkOffset3D               dstOffsets[2];
};

struct VkBufferImageCopy {
    VkDeviceSize             bufferOffset;
    uint32_t                 bufferRowLength;
    uint32_t                 bufferImageHeight;
    VkImageSubresourceLayers imageSubresource;
    VkOffset3D               imageOffset;
    VkExtent3D               imageExtent;
};

struct VkMemoryBarrier2 {
    VkStructureType sType;
    const void*     pNext;
    VkFlags64       srcStageMask;
    VkFlags64       srcAccessMask;
    VkFlags64       dstStageMask;
    VkFlags64       dstAccessMask;
};

struct VkBufferMemoryBarrier2 {
    VkStructureType sType;
    const void*     pNext;
    VkFlags64       srcStageMask;
    VkFlags64       srcAccessMask;
    VkFlags64       dstStageMask;
    VkFlags64       dstAccessMask;
    uint32_t        srcQueueFamilyIndex;
    uint32_t        dstQueueFamilyIndex;
    VkBuffer        buffer;
    VkDeviceSize    offset;
    VkDeviceSize    size;
};

struct VkImageMemoryBarrier2 {
    VkStructureType         sType;
    const void*             pNext;
    VkFlags64               srcStageMask;
    VkFlags64               srcAccessMask;
    VkFlags64               dstStageMask;
    VkFlags64               dstAccessMask;
    VkImageLayout           oldLayout;
    VkImageLayout           newLayout;
    uint32_t                srcQueueFamilyIndex;
    uint32_t                dstQueueFamilyIndex;
    VkImage                 image;
    VkImageSubresourceRange subresourceRange;
};

struct VkDependencyInfo {
    VkStructureType               sType;
    const void*                   pNext;
    VkFlags                       dependencyFlags;
    uint32_t                      memoryBarrierCount;
    const VkMemoryBarrier2*       pMemoryBarriers;
    uint32_t                      bufferMemoryBarrierCount;
    const VkBufferMemoryBarrier2* pBufferMemoryBarriers;
    uint32_t                      imageMemoryBarrierCount;
    const VkImageMemoryBarrier2*  pImageMemoryBarriers;
};

// Function pointer typedefs
typedef PFN_vkVoidFunction (VKAPI_PTR* PFN_vkGetInstanceProcAddr)(VkInstance, const char*);
typedef PFN_vkVoidFunction (VKAPI_PTR* PFN_vkGetDeviceProcAddr)(VkDevice, const char*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*);
typedef void     (VKAPI_PTR* PFN_vkDestroyInstance)(VkInstance, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*);
typedef void     (VKAPI_PTR* PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
typedef void     (VKAPI_PTR* PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
typedef void     (VKAPI_PTR* PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
typedef void     (VKAPI_PTR* PFN_vkDestroyDevice)(VkDevice, const void*);
typedef void     (VKAPI_PTR* PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*);
typedef VkResult (VKAPI_PTR* PFN_vkDeviceWaitIdle)(VkDevice);
typedef VkResult (VKAPI_PTR* PFN_vkCreateWin32SurfaceKHR)(VkInstance, const VkWin32SurfaceCreateInfoKHR*, const void*, VkSurfaceKHR*);
typedef void     (VKAPI_PTR* PFN_vkDestroySurfaceKHR)(VkInstance, VkSurfaceKHR, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkGetPhysicalDeviceSurfaceSupportKHR)(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32*);
typedef VkResult (VKAPI_PTR* PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR*);
typedef VkResult (VKAPI_PTR* PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)(VkPhysicalDevice, VkSurfaceKHR, uint32_t*, VkSurfaceFormatKHR*);
typedef VkResult (VKAPI_PTR* PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)(VkPhysicalDevice, VkSurfaceKHR, uint32_t*, VkPresentModeKHR*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateSwapchainKHR)(VkDevice, const VkSwapchainCreateInfoKHR*, const void*, VkSwapchainKHR*);
typedef void     (VKAPI_PTR* PFN_vkDestroySwapchainKHR)(VkDevice, VkSwapchainKHR, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkGetSwapchainImagesKHR)(VkDevice, VkSwapchainKHR, uint32_t*, VkImage*);
typedef VkResult (VKAPI_PTR* PFN_vkAcquireNextImageKHR)(VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t*);
typedef VkResult (VKAPI_PTR* PFN_vkQueuePresentKHR)(VkQueue, const VkPresentInfoKHR*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
typedef void     (VKAPI_PTR* PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void*);
typedef void     (VKAPI_PTR* PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*);
typedef VkResult (VKAPI_PTR* PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (VKAPI_PTR* PFN_vkCreateImage)(VkDevice, const VkImageCreateInfo*, const void*, VkImage*);
typedef void     (VKAPI_PTR* PFN_vkDestroyImage)(VkDevice, VkImage, const void*);
typedef void     (VKAPI_PTR* PFN_vkGetImageMemoryRequirements)(VkDevice, VkImage, VkMemoryRequirements*);
typedef VkResult (VKAPI_PTR* PFN_vkBindImageMemory)(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize);
typedef VkResult (VKAPI_PTR* PFN_vkCreateImageView)(VkDevice, const VkImageViewCreateInfo*, const void*, VkImageView*);
typedef void     (VKAPI_PTR* PFN_vkDestroyImageView)(VkDevice, VkImageView, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateSampler)(VkDevice, const VkSamplerCreateInfo*, const void*, VkSampler*);
typedef void     (VKAPI_PTR* PFN_vkDestroySampler)(VkDevice, VkSampler, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
typedef void     (VKAPI_PTR* PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
typedef void     (VKAPI_PTR* PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (VKAPI_PTR* PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
typedef void     (VKAPI_PTR* PFN_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
typedef void     (VKAPI_PTR* PFN_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
typedef void     (VKAPI_PTR* PFN_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkResetDescriptorPool)(VkDevice, VkDescriptorPool, VkFlags);
typedef VkResult (VKAPI_PTR* PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
typedef void     (VKAPI_PTR* PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
typedef void     (VKAPI_PTR* PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
typedef void     (VKAPI_PTR* PFN_vkDestroyPipeline)(VkDevice, VkPipeline, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
typedef void     (VKAPI_PTR* PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkResetCommandPool)(VkDevice, VkCommandPool, VkFlags);
typedef VkResult (VKAPI_PTR* PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
typedef VkResult (VKAPI_PTR* PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
typedef VkResult (VKAPI_PTR* PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef VkResult (VKAPI_PTR* PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
typedef VkResult (VKAPI_PTR* PFN_vkQueueWaitIdle)(VkQueue);
typedef VkResult (VKAPI_PTR* PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
typedef void     (VKAPI_PTR* PFN_vkDestroyFence)(VkDevice, VkFence, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
typedef VkResult (VKAPI_PTR* PFN_vkResetFences)(VkDevice, uint32_t, const VkFence*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateSemaphore)(VkDevice, const VkSemaphoreCreateInfo*, const void*, VkSemaphore*);
typedef void     (VKAPI_PTR* PFN_vkDestroySemaphore)(VkDevice, VkSemaphore, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateQueryPool)(VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*);
typedef void     (VKAPI_PTR* PFN_vkDestroyQueryPool)(VkDevice, VkQueryPool, const void*);
typedef VkResult (VKAPI_PTR* PFN_vkGetQueryPoolResults)(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkFlags);
typedef void     (VKAPI_PTR* PFN_vkCmdResetQueryPool)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t);
typedef void     (VKAPI_PTR* PFN_vkCmdWriteTimestamp)(VkCommandBuffer, VkFlags, VkQueryPool, uint32_t);
typedef void     (VKAPI_PTR* PFN_vkCmdBindPipeline)(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
typedef void     (VKAPI_PTR* PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
typedef void     (VKAPI_PTR* PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*);
typedef void     (VKAPI_PTR* PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef void     (VKAPI_PTR* PFN_vkCmdDispatchIndirect)(VkCommandBuffer, VkBuffer, VkDeviceSize);
typedef void     (VKAPI_PTR* PFN_vkCmdPipelineBarrier2)(VkCommandBuffer, const VkDependencyInfo*);
typedef void     (VKAPI_PTR* PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
typedef void     (VKAPI_PTR* PFN_vkCmdCopyImage)(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageCopy*);
typedef void     (VKAPI_PTR* PFN_vkCmdBlitImage)(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageBlit*, VkFilter);
typedef void     (VKAPI_PTR* PFN_vkCmdCopyImageToBuffer)(VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t, const VkBufferImageCopy*);

struct VkDispatch {
    HMODULE lib = nullptr;
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkCreateInstance vkCreateInstance = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkCreateDevice vkCreateDevice = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;
    PFN_vkCreateWin32SurfaceKHR vkCreateWin32SurfaceKHR = nullptr;
    PFN_vkDestroySurfaceKHR vkDestroySurfaceKHR = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR vkGetPhysicalDeviceSurfaceSupportKHR = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR vkGetPhysicalDeviceSurfaceCapabilitiesKHR = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR vkGetPhysicalDeviceSurfaceFormatsKHR = nullptr;
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR vkGetPhysicalDeviceSurfacePresentModesKHR = nullptr;

    // Device functions
    PFN_vkDestroyDevice vkDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
    PFN_vkDeviceWaitIdle vkDeviceWaitIdle = nullptr;
    PFN_vkCreateSwapchainKHR vkCreateSwapchainKHR = nullptr;
    PFN_vkDestroySwapchainKHR vkDestroySwapchainKHR = nullptr;
    PFN_vkGetSwapchainImagesKHR vkGetSwapchainImagesKHR = nullptr;
    PFN_vkAcquireNextImageKHR vkAcquireNextImageKHR = nullptr;
    PFN_vkQueuePresentKHR vkQueuePresentKHR = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
    PFN_vkCreateImage vkCreateImage = nullptr;
    PFN_vkDestroyImage vkDestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements vkGetImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory vkBindImageMemory = nullptr;
    PFN_vkCreateImageView vkCreateImageView = nullptr;
    PFN_vkDestroyImageView vkDestroyImageView = nullptr;
    PFN_vkCreateSampler vkCreateSampler = nullptr;
    PFN_vkDestroySampler vkDestroySampler = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory = nullptr;
    PFN_vkFreeMemory vkFreeMemory = nullptr;
    PFN_vkMapMemory vkMapMemory = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
    PFN_vkResetDescriptorPool vkResetDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
    PFN_vkResetCommandPool vkResetCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;
    PFN_vkCreateFence vkCreateFence = nullptr;
    PFN_vkDestroyFence vkDestroyFence = nullptr;
    PFN_vkWaitForFences vkWaitForFences = nullptr;
    PFN_vkResetFences vkResetFences = nullptr;
    PFN_vkCreateSemaphore vkCreateSemaphore = nullptr;
    PFN_vkDestroySemaphore vkDestroySemaphore = nullptr;
    PFN_vkCreateQueryPool vkCreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool vkDestroyQueryPool = nullptr;
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults = nullptr;
    PFN_vkCmdResetQueryPool vkCmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch = nullptr;
    PFN_vkCmdDispatchIndirect vkCmdDispatchIndirect = nullptr;
    PFN_vkCmdPipelineBarrier2 vkCmdPipelineBarrier2 = nullptr;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
    PFN_vkCmdCopyImage vkCmdCopyImage = nullptr;
    PFN_vkCmdBlitImage vkCmdBlitImage = nullptr;
    PFN_vkCmdCopyImageToBuffer vkCmdCopyImageToBuffer = nullptr;

    bool loadGlobal() {
        lib = LoadLibraryA("vulkan-1.dll");
        if (!lib) return false;
        vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(lib, "vkGetInstanceProcAddr"));
        if (!vkGetInstanceProcAddr) return false;
        vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
        return vkCreateInstance != nullptr;
    }

    bool loadInstance(VkInstance inst) {
        auto get = [&](const char* n) { return vkGetInstanceProcAddr(inst, n); };
        #define VK_LOAD_I(fn) fn = reinterpret_cast<PFN_##fn>(get(#fn)); if (!fn) return false
        VK_LOAD_I(vkDestroyInstance);
        VK_LOAD_I(vkEnumeratePhysicalDevices);
        VK_LOAD_I(vkGetPhysicalDeviceProperties);
        VK_LOAD_I(vkGetPhysicalDeviceMemoryProperties);
        VK_LOAD_I(vkGetPhysicalDeviceQueueFamilyProperties);
        VK_LOAD_I(vkCreateDevice);
        VK_LOAD_I(vkGetDeviceProcAddr);
        #undef VK_LOAD_I
        vkCreateWin32SurfaceKHR = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(get("vkCreateWin32SurfaceKHR"));
        vkDestroySurfaceKHR = reinterpret_cast<PFN_vkDestroySurfaceKHR>(get("vkDestroySurfaceKHR"));
        vkGetPhysicalDeviceSurfaceSupportKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceSupportKHR>(get("vkGetPhysicalDeviceSurfaceSupportKHR"));
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(get("vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
        vkGetPhysicalDeviceSurfaceFormatsKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>(get("vkGetPhysicalDeviceSurfaceFormatsKHR"));
        vkGetPhysicalDeviceSurfacePresentModesKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(get("vkGetPhysicalDeviceSurfacePresentModesKHR"));
        return true;
    }

    bool loadDevice(VkDevice dev) {
        auto get = [&](const char* n) { return vkGetDeviceProcAddr(dev, n); };
        #define VK_LOAD_D(fn) fn = reinterpret_cast<PFN_##fn>(get(#fn)); if (!fn) return false
        VK_LOAD_D(vkDestroyDevice);
        VK_LOAD_D(vkGetDeviceQueue);
        VK_LOAD_D(vkDeviceWaitIdle);
        VK_LOAD_D(vkCreateBuffer);
        VK_LOAD_D(vkDestroyBuffer);
        VK_LOAD_D(vkGetBufferMemoryRequirements);
        VK_LOAD_D(vkBindBufferMemory);
        VK_LOAD_D(vkCreateImage);
        VK_LOAD_D(vkDestroyImage);
        VK_LOAD_D(vkGetImageMemoryRequirements);
        VK_LOAD_D(vkBindImageMemory);
        VK_LOAD_D(vkCreateImageView);
        VK_LOAD_D(vkDestroyImageView);
        VK_LOAD_D(vkCreateSampler);
        VK_LOAD_D(vkDestroySampler);
        VK_LOAD_D(vkAllocateMemory);
        VK_LOAD_D(vkFreeMemory);
        VK_LOAD_D(vkMapMemory);
        VK_LOAD_D(vkUnmapMemory);
        VK_LOAD_D(vkCreateDescriptorSetLayout);
        VK_LOAD_D(vkDestroyDescriptorSetLayout);
        VK_LOAD_D(vkCreatePipelineLayout);
        VK_LOAD_D(vkDestroyPipelineLayout);
        VK_LOAD_D(vkCreateDescriptorPool);
        VK_LOAD_D(vkDestroyDescriptorPool);
        VK_LOAD_D(vkResetDescriptorPool);
        VK_LOAD_D(vkAllocateDescriptorSets);
        VK_LOAD_D(vkUpdateDescriptorSets);
        VK_LOAD_D(vkCreateShaderModule);
        VK_LOAD_D(vkDestroyShaderModule);
        VK_LOAD_D(vkCreateComputePipelines);
        VK_LOAD_D(vkDestroyPipeline);
        VK_LOAD_D(vkCreateCommandPool);
        VK_LOAD_D(vkDestroyCommandPool);
        VK_LOAD_D(vkResetCommandPool);
        VK_LOAD_D(vkAllocateCommandBuffers);
        VK_LOAD_D(vkBeginCommandBuffer);
        VK_LOAD_D(vkEndCommandBuffer);
        VK_LOAD_D(vkQueueSubmit);
        VK_LOAD_D(vkQueueWaitIdle);
        VK_LOAD_D(vkCreateFence);
        VK_LOAD_D(vkDestroyFence);
        VK_LOAD_D(vkWaitForFences);
        VK_LOAD_D(vkResetFences);
        VK_LOAD_D(vkCreateSemaphore);
        VK_LOAD_D(vkDestroySemaphore);
        VK_LOAD_D(vkCreateQueryPool);
        VK_LOAD_D(vkDestroyQueryPool);
        VK_LOAD_D(vkGetQueryPoolResults);
        VK_LOAD_D(vkCmdResetQueryPool);
        VK_LOAD_D(vkCmdWriteTimestamp);
        VK_LOAD_D(vkCmdBindPipeline);
        VK_LOAD_D(vkCmdBindDescriptorSets);
        VK_LOAD_D(vkCmdPushConstants);
        VK_LOAD_D(vkCmdDispatch);
        VK_LOAD_D(vkCmdDispatchIndirect);
        VK_LOAD_D(vkCmdPipelineBarrier2);
        VK_LOAD_D(vkCmdCopyBuffer);
        VK_LOAD_D(vkCmdCopyImage);
        VK_LOAD_D(vkCmdBlitImage);
        VK_LOAD_D(vkCmdCopyImageToBuffer);
        #undef VK_LOAD_D
        vkCreateSwapchainKHR = reinterpret_cast<PFN_vkCreateSwapchainKHR>(get("vkCreateSwapchainKHR"));
        vkDestroySwapchainKHR = reinterpret_cast<PFN_vkDestroySwapchainKHR>(get("vkDestroySwapchainKHR"));
        vkGetSwapchainImagesKHR = reinterpret_cast<PFN_vkGetSwapchainImagesKHR>(get("vkGetSwapchainImagesKHR"));
        vkAcquireNextImageKHR = reinterpret_cast<PFN_vkAcquireNextImageKHR>(get("vkAcquireNextImageKHR"));
        vkQueuePresentKHR = reinterpret_cast<PFN_vkQueuePresentKHR>(get("vkQueuePresentKHR"));
        return true;
    }

    void unload() {
        if (lib) { FreeLibrary(lib); lib = nullptr; }
    }
};
