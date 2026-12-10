#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct HWND__;
using WindowHandle = HWND__*;

enum class BackendType : uint32_t {
    DX12   = 0,
    Vulkan = 1
};

enum class BufferUsage : uint32_t {
    Device   = 0, // GPU-only read/write storage buffer
    Upload   = 1, // CPU-write -> GPU-read staging/streaming
    Readback = 2, // GPU-write -> CPU-read
    Uniform  = 3  // CPU-write constant/uniform buffer (persistently mapped)
};

enum class TextureFormat : uint32_t {
    RGBA8_UNORM = 0,
    RGBA16F     = 1,
    RG16F       = 2,
    R32_UINT    = 3,
    R32F        = 4,
    RGBA32F     = 5,
    R16F        = 6
};

struct BufferHandle   { uint32_t id = 0; explicit operator bool() const { return id != 0; } };
struct TextureHandle  { uint32_t id = 0; explicit operator bool() const { return id != 0; } };
struct PipelineHandle { uint32_t id = 0; explicit operator bool() const { return id != 0; } };

struct BufferDesc {
    uint64_t    size     = 0;
    uint32_t    stride   = 0; // 0 = raw ByteAddressBuffer, >0 = StructuredBuffer
    BufferUsage usage    = BufferUsage::Device;
    bool        indirect = false;
    const char* name     = nullptr;
};

struct TextureDesc {
    uint32_t      width     = 1;
    uint32_t      height    = 1;
    uint32_t      depth     = 1; // 1 = 2D, >1 = 3D
    uint32_t      mipLevels = 1;
    TextureFormat format    = TextureFormat::RGBA8_UNORM;
    const char*   name      = nullptr;
};

struct TexBind {
    TextureHandle tex{};
    int32_t       mip = -1; // -1 = full chain for SRV or mip 0 for UAV
};

// Universal compute binding layout shared across all shaders on DX12 & Vulkan:
//   b0       : 64-byte push/root constants
//   b1..b2   : Uniform buffers (cbv[0..1])
//   t0..t7   : Storage buffer SRVs (srvBuf[0..7])
//   t8..t15  : 2D Texture SRVs (srvTex2D[0..7])
//   t16..t19 : 3D Texture SRVs (srvTex3D[0..3])
//   u0..u7   : Storage buffer UAVs (uavBuf[0..7])
//   u8..u15  : 2D Texture UAVs (uavTex2D[0..7])
//   u16..u19 : 3D Texture UAVs (uavTex3D[0..3])
//   s0, s1   : Immutable samplers (linear clamp, point clamp)
struct ComputeBindings {
    BufferHandle cbv[2]{};
    BufferHandle srvBuf[8]{};
    BufferHandle uavBuf[8]{};
    TexBind      srvTex2D[8]{};
    TexBind      srvTex3D[4]{};
    TexBind      uavTex2D[8]{};
    TexBind      uavTex3D[4]{};
};

struct GpuInitDesc {
    BackendType  backend   = BackendType::DX12;
    WindowHandle hwnd      = nullptr;
    uint32_t     width     = 1920;
    uint32_t     height    = 1080;
    bool         headless  = false;
    bool         vsync     = false;
    std::string  shaderDir = "build";
};

static constexpr uint32_t MAX_GPU_TIMERS = 32;

class GpuDevice {
public:
    virtual ~GpuDevice() = default;

    virtual bool init(const GpuInitDesc& desc) = 0;
    virtual void shutdown() = 0;
    virtual void resize(uint32_t width, uint32_t height) = 0;
    virtual void waitIdle() = 0;

    virtual BufferHandle   createBuffer(const BufferDesc& desc) = 0;
    virtual void           destroyBuffer(BufferHandle h) = 0;
    virtual void*          mapBuffer(BufferHandle h) = 0;
    virtual bool           uploadBuffer(BufferHandle dst, const void* data, uint64_t bytes, uint64_t dstOffset = 0) = 0;

    virtual TextureHandle  createTexture(const TextureDesc& desc) = 0;
    virtual void           destroyTexture(TextureHandle h) = 0;

    virtual PipelineHandle createComputePipeline(const std::string& shaderName) = 0;
    virtual void           destroyPipeline(PipelineHandle h) = 0;

    virtual bool beginFrame() = 0;
    virtual void cmdBindPipeline(PipelineHandle p) = 0;
    virtual void cmdPushConstants(const void* data, uint32_t bytes) = 0;
    virtual void cmdBind(const ComputeBindings& bindings) = 0;
    virtual void cmdDispatch(uint32_t gx, uint32_t gy, uint32_t gz) = 0;
    virtual void cmdDispatchIndirect(BufferHandle argsBuf, uint64_t byteOffset) = 0;
    virtual void cmdBarrier() = 0;
    virtual void cmdCopyBuffer(BufferHandle dst, uint64_t dstOff, BufferHandle src, uint64_t srcOff, uint64_t bytes) = 0;
    virtual void cmdCopyTexture(TextureHandle dst, TextureHandle src) = 0;
    virtual void cmdTimestampBegin(uint32_t passId) = 0;
    virtual void cmdTimestampEnd(uint32_t passId) = 0;
    virtual void endFrame(TextureHandle presentTex) = 0;

    virtual bool readbackTextureRGBA8(TextureHandle tex, std::vector<uint8_t>& outRGBA, uint32_t& outW, uint32_t& outH) = 0;
    virtual bool readbackBuffer(BufferHandle src, void* dst, uint64_t bytes, uint64_t srcOffset = 0) = 0;

    virtual double      getPassTimeMs(uint32_t passId) const = 0;
    virtual BackendType backendType() const = 0;
    virtual const char* backendName() const = 0;
    virtual const char* adapterName() const = 0;
};

std::unique_ptr<GpuDevice> createDX12Device();
std::unique_ptr<GpuDevice> createVulkanDevice();

inline std::unique_ptr<GpuDevice> createGpuDevice(BackendType type) {
    return (type == BackendType::Vulkan) ? createVulkanDevice() : createDX12Device();
}
