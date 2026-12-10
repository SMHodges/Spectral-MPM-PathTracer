#include "gpu.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

static constexpr uint32_t kFramesInFlight = 2;
static constexpr uint32_t kDescsPerFrame  = 32768;
static constexpr uint32_t kTotalDescs     = kFramesInFlight * kDescsPerFrame;

DXGI_FORMAT toDxgiFormat(TextureFormat fmt) {
    switch (fmt) {
        case TextureFormat::RGBA8_UNORM: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case TextureFormat::RGBA16F:     return DXGI_FORMAT_R16G16B16A16_FLOAT;
        case TextureFormat::RG16F:       return DXGI_FORMAT_R16G16_FLOAT;
        case TextureFormat::R32_UINT:    return DXGI_FORMAT_R32_UINT;
        case TextureFormat::R32F:        return DXGI_FORMAT_R32_FLOAT;
        case TextureFormat::RGBA32F:     return DXGI_FORMAT_R32G32B32A32_FLOAT;
        case TextureFormat::R16F:        return DXGI_FORMAT_R16_FLOAT;
    }
    return DXGI_FORMAT_R8G8B8A8_UNORM;
}

uint32_t formatBytesPerPixel(TextureFormat fmt) {
    switch (fmt) {
        case TextureFormat::RGBA8_UNORM: return 4;
        case TextureFormat::RGBA16F:     return 8;
        case TextureFormat::RG16F:       return 4;
        case TextureFormat::R32_UINT:    return 4;
        case TextureFormat::R32F:        return 4;
        case TextureFormat::RGBA32F:     return 16;
        case TextureFormat::R16F:        return 2;
    }
    return 4;
}

bool loadBinaryFile(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

struct DxBuffer {
    ComPtr<ID3D12Resource> res;
    uint64_t size = 0;
    uint32_t stride = 0;
    BufferUsage usage = BufferUsage::Device;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    void* mapped = nullptr;
};

struct DxTexture {
    ComPtr<ID3D12Resource> res;
    TextureDesc desc{};
    std::vector<D3D12_RESOURCE_STATES> mipStates;
};

struct DxPipeline {
    ComPtr<ID3D12PipelineState> pso;
};

class DX12Device final : public GpuDevice {
public:
    ~DX12Device() override { shutdown(); }

    bool init(const GpuInitDesc& desc) override {
        m_headless  = desc.headless;
        m_vsync     = desc.vsync;
        m_width     = std::max(1u, desc.width);
        m_height    = std::max(1u, desc.height);
        m_shaderDir = desc.shaderDir;
        m_hwnd      = reinterpret_cast<HWND>(desc.hwnd);

        UINT factoryFlags = 0;
        ComPtr<IDXGIFactory4> factory4;
        if (FAILED(CreateDXGIFactory2(factoryFlags, IID_PPV_ARGS(&factory4)))) {
            std::fprintf(stderr, "[dx12] CreateDXGIFactory2 failed\n");
            return false;
        }
        factory4.As(&m_factory6);

        ComPtr<IDXGIFactory5> factory5;
        if (SUCCEEDED(factory4.As(&factory5))) {
            BOOL allow = FALSE;
            if (SUCCEEDED(factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allow, sizeof(allow))))
                m_allowTearing = (allow == TRUE);
        }

        ComPtr<IDXGIAdapter1> adapter;
        if (m_factory6) {
            for (UINT i = 0; m_factory6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)) != DXGI_ERROR_NOT_FOUND; ++i) {
                DXGI_ADAPTER_DESC1 ad{};
                adapter->GetDesc1(&ad);
                if (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) { adapter.Reset(); continue; }
                if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&m_device)))) {
                    WideCharToMultiByte(CP_UTF8, 0, ad.Description, -1, m_adapterName, sizeof(m_adapterName), nullptr, nullptr);
                    break;
                }
                adapter.Reset();
            }
        }
        if (!m_device) {
            for (UINT i = 0; factory4->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
                DXGI_ADAPTER_DESC1 ad{};
                adapter->GetDesc1(&ad);
                if (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) { adapter.Reset(); continue; }
                if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&m_device)))) {
                    WideCharToMultiByte(CP_UTF8, 0, ad.Description, -1, m_adapterName, sizeof(m_adapterName), nullptr, nullptr);
                    break;
                }
                adapter.Reset();
            }
        }
        if (!m_device) {
            std::fprintf(stderr, "[dx12] failed to create D3D12 device\n");
            return false;
        }

        // Direct command queue (supports compute, copy, and swapchain present)
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(m_device->CreateCommandQueue(&qd, IID_PPV_ARGS(&m_queue)))) return false;
        m_queue->GetTimestampFrequency(&m_timestampFreq);

        // Fence
        if (FAILED(m_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence)))) return false;
        m_fenceEvent = CreateEventA(nullptr, FALSE, FALSE, nullptr);
        if (!m_fenceEvent) return false;

        // Swapchain if windowed
        if (!m_headless && m_hwnd) {
            DXGI_SWAP_CHAIN_DESC1 scd{};
            scd.Width = m_width;
            scd.Height = m_height;
            scd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            scd.SampleDesc.Count = 1;
            scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            scd.BufferCount = kFramesInFlight;
            scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
            scd.Flags = m_allowTearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;

            ComPtr<IDXGISwapChain1> sc1;
            if (FAILED(factory4->CreateSwapChainForHwnd(m_queue.Get(), m_hwnd, &scd, nullptr, nullptr, &sc1))) {
                std::fprintf(stderr, "[dx12] CreateSwapChainForHwnd failed\n");
                return false;
            }
            factory4->MakeWindowAssociation(m_hwnd, DXGI_MWA_NO_ALT_ENTER);
            sc1.As(&m_swapchain);
            refreshSwapchainImages();
        }

        // Universal compute root signature
        if (!createRootSignature()) return false;

        // DispatchIndirect command signature
        D3D12_INDIRECT_ARGUMENT_DESC indArg{};
        indArg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC indDesc{};
        indDesc.ByteStride = 12;
        indDesc.NumArgumentDescs = 1;
        indDesc.pArgumentDescs = &indArg;
        if (FAILED(m_device->CreateCommandSignature(&indDesc, nullptr, IID_PPV_ARGS(&m_dispatchIndirectSig))))
            return false;

        // Shader-visible CBV/SRV/UAV descriptor heap
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = kTotalDescs;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(m_device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&m_descHeap)))) return false;
        m_descInc = m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

        // Command allocators & command lists
        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            if (FAILED(m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m_cmdAlloc[i]))))
                return false;
        }
        if (FAILED(m_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, m_cmdAlloc[0].Get(), nullptr, IID_PPV_ARGS(&m_cmdList))))
            return false;
        m_cmdList->Close();

        // Immediate helper allocator + list for sync uploads/readbacks
        if (FAILED(m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m_immAlloc)))) return false;
        if (FAILED(m_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, m_immAlloc.Get(), nullptr, IID_PPV_ARGS(&m_immList)))) return false;
        m_immList->Close();

        // Timestamp query heap + readback buffer
        D3D12_QUERY_HEAP_DESC qhd{};
        qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qhd.Count = kFramesInFlight * MAX_GPU_TIMERS * 2;
        if (FAILED(m_device->CreateQueryHeap(&qhd, IID_PPV_ARGS(&m_queryHeap)))) return false;

        D3D12_HEAP_PROPERTIES rbHeap{};
        rbHeap.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rbDesc{};
        rbDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rbDesc.Width = uint64_t(qhd.Count) * sizeof(uint64_t);
        rbDesc.Height = 1;
        rbDesc.DepthOrArraySize = 1;
        rbDesc.MipLevels = 1;
        rbDesc.SampleDesc.Count = 1;
        rbDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(m_device->CreateCommittedResource(&rbHeap, D3D12_HEAP_FLAG_NONE, &rbDesc,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&m_queryReadback))))
            return false;
        m_queryReadback->Map(0, nullptr, reinterpret_cast<void**>(&m_queryMapped));

        // Dummy resources for unused descriptor slots
        m_dummyCbv   = createBuffer({256, 0, BufferUsage::Uniform, false, "dummy_cbv"});
        m_dummyBuf   = createBuffer({64, 0, BufferUsage::Device, false, "dummy_buf"});
        m_dummyTex2D = createTexture({1, 1, 1, 1, TextureFormat::RGBA8_UNORM, "dummy_tex2d"});
        m_dummyTex3D = createTexture({1, 1, 2, 1, TextureFormat::RGBA8_UNORM, "dummy_tex3d"});

        return true;
    }

    void shutdown() override {
        if (!m_device) return;
        waitIdle();
        if (m_queryReadback && m_queryMapped) {
            m_queryReadback->Unmap(0, nullptr);
            m_queryMapped = nullptr;
        }
        m_buffers.clear();
        m_textures.clear();
        m_pipelines.clear();
        for (auto& img : m_backbuffers) img.Reset();
        m_swapchain.Reset();
        m_queryReadback.Reset();
        m_queryHeap.Reset();
        m_immList.Reset();
        m_immAlloc.Reset();
        m_cmdList.Reset();
        for (auto& a : m_cmdAlloc) a.Reset();
        m_descHeap.Reset();
        m_dispatchIndirectSig.Reset();
        m_rootSig.Reset();
        if (m_fenceEvent) { CloseHandle(m_fenceEvent); m_fenceEvent = nullptr; }
        m_fence.Reset();
        m_queue.Reset();
        m_device.Reset();
        m_factory6.Reset();
    }

    void resize(uint32_t width, uint32_t height) override {
        if (width == 0 || height == 0) return;
        if (width == m_width && height == m_height) return;
        waitIdle();
        m_width = width;
        m_height = height;
        if (!m_swapchain) return;
        for (auto& img : m_backbuffers) img.Reset();
        UINT flags = m_allowTearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
        if (SUCCEEDED(m_swapchain->ResizeBuffers(kFramesInFlight, m_width, m_height, DXGI_FORMAT_R8G8B8A8_UNORM, flags))) {
            refreshSwapchainImages();
        }
    }

    void waitIdle() override {
        if (!m_queue || !m_fence) return;
        uint64_t val = ++m_fenceValue;
        m_queue->Signal(m_fence.Get(), val);
        waitForFence(val);
    }

    BufferHandle createBuffer(const BufferDesc& desc) override {
        uint64_t sz = std::max<uint64_t>(desc.size, 16);
        if (desc.usage == BufferUsage::Uniform) sz = (sz + 255ULL) & ~255ULL;

        D3D12_HEAP_PROPERTIES hp{};
        D3D12_RESOURCE_FLAGS rf = D3D12_RESOURCE_FLAG_NONE;
        D3D12_RESOURCE_STATES initState = D3D12_RESOURCE_STATE_COMMON;
        switch (desc.usage) {
            case BufferUsage::Device:
                hp.Type = D3D12_HEAP_TYPE_DEFAULT;
                rf = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                initState = D3D12_RESOURCE_STATE_COMMON;
                break;
            case BufferUsage::Upload:
            case BufferUsage::Uniform:
                hp.Type = D3D12_HEAP_TYPE_UPLOAD;
                initState = D3D12_RESOURCE_STATE_GENERIC_READ;
                break;
            case BufferUsage::Readback:
                hp.Type = D3D12_HEAP_TYPE_READBACK;
                initState = D3D12_RESOURCE_STATE_COPY_DEST;
                break;
        }

        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = sz;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = rf;

        DxBuffer buf{};
        buf.size = sz;
        buf.stride = desc.stride;
        buf.usage = desc.usage;
        buf.state = initState;

        if (FAILED(m_device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&buf.res)))) {
            std::fprintf(stderr, "[dx12] createBuffer failed (%s, %llu bytes)\n", desc.name ? desc.name : "?", (unsigned long long)sz);
            return {};
        }

        if (desc.usage == BufferUsage::Upload || desc.usage == BufferUsage::Uniform || desc.usage == BufferUsage::Readback) {
            D3D12_RANGE rr{0, 0};
            buf.res->Map(0, (desc.usage == BufferUsage::Readback) ? nullptr : &rr, &buf.mapped);
        }

        uint32_t id = ++m_nextId;
        m_buffers.emplace(id, std::move(buf));
        return BufferHandle{id};
    }

    void destroyBuffer(BufferHandle h) override {
        auto it = m_buffers.find(h.id);
        if (it != m_buffers.end()) {
            if (it->second.mapped && it->second.res) it->second.res->Unmap(0, nullptr);
            m_buffers.erase(it);
        }
    }

    void* mapBuffer(BufferHandle h) override {
        auto it = m_buffers.find(h.id);
        return (it != m_buffers.end()) ? it->second.mapped : nullptr;
    }

    bool uploadBuffer(BufferHandle dst, const void* data, uint64_t bytes, uint64_t dstOffset) override {
        auto it = m_buffers.find(dst.id);
        if (it == m_buffers.end() || !data || bytes == 0) return false;
        DxBuffer& b = it->second;
        if (b.mapped && b.usage != BufferUsage::Readback) {
            std::memcpy(static_cast<uint8_t*>(b.mapped) + dstOffset, data, static_cast<size_t>(bytes));
            return true;
        }
        BufferHandle staging = createBuffer({bytes, 0, BufferUsage::Upload, false, "upload_stage"});
        if (!staging) return false;
        std::memcpy(mapBuffer(staging), data, static_cast<size_t>(bytes));

        waitIdle();
        m_immAlloc->Reset();
        m_immList->Reset(m_immAlloc.Get(), nullptr);
        if (b.state != D3D12_RESOURCE_STATE_COPY_DEST) {
            D3D12_RESOURCE_BARRIER bar{};
            bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bar.Transition.pResource = b.res.Get();
            bar.Transition.StateBefore = b.state;
            bar.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
            bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            m_immList->ResourceBarrier(1, &bar);
            b.state = D3D12_RESOURCE_STATE_COPY_DEST;
        }
        m_immList->CopyBufferRegion(b.res.Get(), dstOffset, m_buffers[staging.id].res.Get(), 0, bytes);
        m_immList->Close();
        ID3D12CommandList* lists[] = {m_immList.Get()};
        m_queue->ExecuteCommandLists(1, lists);
        waitIdle();
        destroyBuffer(staging);
        return true;
    }

    TextureHandle createTexture(const TextureDesc& desc) override {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;

        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = (desc.depth > 1) ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = std::max(1u, desc.width);
        rd.Height = std::max(1u, desc.height);
        rd.DepthOrArraySize = static_cast<UINT16>(std::max(1u, desc.depth));
        rd.MipLevels = static_cast<UINT16>(std::max(1u, desc.mipLevels));
        rd.Format = toDxgiFormat(desc.format);
        rd.SampleDesc.Count = 1;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        DxTexture tex{};
        tex.desc = desc;
        tex.desc.mipLevels = rd.MipLevels;
        tex.mipStates.assign(rd.MipLevels, D3D12_RESOURCE_STATE_COMMON);

        if (FAILED(m_device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&tex.res)))) {
            std::fprintf(stderr, "[dx12] createTexture failed (%s)\n", desc.name ? desc.name : "?");
            return {};
        }

        uint32_t id = ++m_nextId;
        m_textures.emplace(id, std::move(tex));
        return TextureHandle{id};
    }

    void destroyTexture(TextureHandle h) override {
        m_textures.erase(h.id);
    }

    PipelineHandle createComputePipeline(const std::string& shaderName) override {
        std::string path = m_shaderDir + "/dxil/" + shaderName + ".dxil";
        std::vector<uint8_t> bytecode;
        if (!loadBinaryFile(path, bytecode)) {
            std::fprintf(stderr, "[dx12] failed to load shader: %s\n", path.c_str());
            return {};
        }

        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = m_rootSig.Get();
        pd.CS = {bytecode.data(), bytecode.size()};

        DxPipeline pipe{};
        if (FAILED(m_device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pipe.pso)))) {
            std::fprintf(stderr, "[dx12] CreateComputePipelineState failed: %s\n", shaderName.c_str());
            return {};
        }
        uint32_t id = ++m_nextId;
        m_pipelines.emplace(id, std::move(pipe));
        return PipelineHandle{id};
    }

    void destroyPipeline(PipelineHandle h) override {
        m_pipelines.erase(h.id);
    }

    bool beginFrame() override {
        m_frameIdx = m_frameNumber % kFramesInFlight;
        waitForFence(m_frameFenceValues[m_frameIdx]);

        // Resolve timestamps from the previous completed execution of this slot
        if (m_queryMapped && m_timestampFreq > 0) {
            uint32_t base = m_frameIdx * MAX_GPU_TIMERS * 2;
            for (uint32_t p = 0; p < MAX_GPU_TIMERS; ++p) {
                if (m_passWritten[m_frameIdx][p]) {
                    uint64_t t0 = m_queryMapped[base + p * 2 + 0];
                    uint64_t t1 = m_queryMapped[base + p * 2 + 1];
                    if (t1 >= t0) {
                        m_passTimesMs[p] = double(t1 - t0) * 1000.0 / double(m_timestampFreq);
                    }
                    m_passWritten[m_frameIdx][p] = false;
                }
            }
        }

        m_cmdAlloc[m_frameIdx]->Reset();
        m_cmdList->Reset(m_cmdAlloc[m_frameIdx].Get(), nullptr);

        ID3D12DescriptorHeap* heaps[] = {m_descHeap.Get()};
        m_cmdList->SetDescriptorHeaps(1, heaps);
        m_cmdList->SetComputeRootSignature(m_rootSig.Get());

        m_descCursor = m_frameIdx * kDescsPerFrame;
        m_recording = true;
        return true;
    }

    void cmdBindPipeline(PipelineHandle p) override {
        auto it = m_pipelines.find(p.id);
        if (it != m_pipelines.end()) {
            m_cmdList->SetPipelineState(it->second.pso.Get());
        }
    }

    void cmdPushConstants(const void* data, uint32_t bytes) override {
        uint32_t count = std::min(bytes / 4, 16u);
        if (count > 0 && data) {
            m_cmdList->SetComputeRoot32BitConstants(0, count, data, 0);
        }
    }

    void cmdBind(const ComputeBindings& b) override {
        std::vector<D3D12_RESOURCE_BARRIER> bars;
        bars.reserve(16);

        // Transition all bound resources
        for (uint32_t i = 0; i < 8; ++i) {
            if (b.srvBuf[i]) transitionBuffer(b.srvBuf[i], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, bars);
            if (b.uavBuf[i]) transitionBuffer(b.uavBuf[i], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, bars);
        }
        for (uint32_t i = 0; i < 8; ++i) {
            if (b.srvTex2D[i].tex) transitionTexture(b.srvTex2D[i].tex, b.srvTex2D[i].mip, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, bars);
            if (b.uavTex2D[i].tex) transitionTexture(b.uavTex2D[i].tex, b.uavTex2D[i].mip >= 0 ? b.uavTex2D[i].mip : 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, bars);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            if (b.srvTex3D[i].tex) transitionTexture(b.srvTex3D[i].tex, b.srvTex3D[i].mip, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, bars);
            if (b.uavTex3D[i].tex) transitionTexture(b.uavTex3D[i].tex, b.uavTex3D[i].mip >= 0 ? b.uavTex3D[i].mip : 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, bars);
        }
        if (!bars.empty()) {
            m_cmdList->ResourceBarrier(static_cast<UINT>(bars.size()), bars.data());
        }

        // Allocate 2 CBV + 20 SRV + 20 UAV descriptors in the frame ring
        uint32_t frameEnd = (m_frameIdx + 1) * kDescsPerFrame;
        if (m_descCursor + 42 > frameEnd) {
            m_descCursor = m_frameIdx * kDescsPerFrame; // shouldn't happen (<780 binds/frame)
        }
        uint32_t cbvBase = m_descCursor; m_descCursor += 2;
        uint32_t srvBase = m_descCursor; m_descCursor += 20;
        uint32_t uavBase = m_descCursor; m_descCursor += 20;

        // CBVs (b1..b2)
        for (uint32_t i = 0; i < 2; ++i) {
            BufferHandle h = b.cbv[i] ? b.cbv[i] : m_dummyCbv;
            const DxBuffer& buf = m_buffers.at(h.id);
            D3D12_CONSTANT_BUFFER_VIEW_DESC d{};
            d.BufferLocation = buf.res->GetGPUVirtualAddress();
            d.SizeInBytes = static_cast<UINT>((buf.size + 255ULL) & ~255ULL);
            m_device->CreateConstantBufferView(&d, cpuHandle(cbvBase + i));
        }

        // Buffer SRVs (t0..t7)
        for (uint32_t i = 0; i < 8; ++i) {
            BufferHandle h = b.srvBuf[i] ? b.srvBuf[i] : m_dummyBuf;
            const DxBuffer& buf = m_buffers.at(h.id);
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            if (buf.stride > 0) {
                d.Format = DXGI_FORMAT_UNKNOWN;
                d.Buffer.NumElements = static_cast<UINT>(buf.size / buf.stride);
                d.Buffer.StructureByteStride = buf.stride;
            } else {
                d.Format = DXGI_FORMAT_R32_TYPELESS;
                d.Buffer.NumElements = static_cast<UINT>(buf.size / 4);
                d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            }
            m_device->CreateShaderResourceView(buf.res.Get(), &d, cpuHandle(srvBase + i));
        }

        // Texture2D SRVs (t8..t15)
        for (uint32_t i = 0; i < 8; ++i) {
            TextureHandle h = b.srvTex2D[i].tex ? b.srvTex2D[i].tex : m_dummyTex2D;
            const DxTexture& tex = m_textures.at(h.id);
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.Format = toDxgiFormat(tex.desc.format);
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            if (b.srvTex2D[i].mip >= 0 && b.srvTex2D[i].tex) {
                d.Texture2D.MostDetailedMip = static_cast<UINT>(b.srvTex2D[i].mip);
                d.Texture2D.MipLevels = 1;
            } else {
                d.Texture2D.MostDetailedMip = 0;
                d.Texture2D.MipLevels = tex.desc.mipLevels;
            }
            m_device->CreateShaderResourceView(tex.res.Get(), &d, cpuHandle(srvBase + 8 + i));
        }

        // Texture3D SRVs (t16..t19)
        for (uint32_t i = 0; i < 4; ++i) {
            TextureHandle h = b.srvTex3D[i].tex ? b.srvTex3D[i].tex : m_dummyTex3D;
            const DxTexture& tex = m_textures.at(h.id);
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.Format = toDxgiFormat(tex.desc.format);
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            if (b.srvTex3D[i].mip >= 0 && b.srvTex3D[i].tex) {
                d.Texture3D.MostDetailedMip = static_cast<UINT>(b.srvTex3D[i].mip);
                d.Texture3D.MipLevels = 1;
            } else {
                d.Texture3D.MostDetailedMip = 0;
                d.Texture3D.MipLevels = tex.desc.mipLevels;
            }
            m_device->CreateShaderResourceView(tex.res.Get(), &d, cpuHandle(srvBase + 16 + i));
        }

        // Buffer UAVs (u0..u7)
        for (uint32_t i = 0; i < 8; ++i) {
            BufferHandle h = b.uavBuf[i] ? b.uavBuf[i] : m_dummyBuf;
            const DxBuffer& buf = m_buffers.at(h.id);
            D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
            d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            if (buf.stride > 0) {
                d.Format = DXGI_FORMAT_UNKNOWN;
                d.Buffer.NumElements = static_cast<UINT>(buf.size / buf.stride);
                d.Buffer.StructureByteStride = buf.stride;
            } else {
                d.Format = DXGI_FORMAT_R32_TYPELESS;
                d.Buffer.NumElements = static_cast<UINT>(buf.size / 4);
                d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            }
            m_device->CreateUnorderedAccessView(buf.res.Get(), nullptr, &d, cpuHandle(uavBase + i));
        }

        // Texture2D UAVs (u8..u15)
        for (uint32_t i = 0; i < 8; ++i) {
            TextureHandle h = b.uavTex2D[i].tex ? b.uavTex2D[i].tex : m_dummyTex2D;
            const DxTexture& tex = m_textures.at(h.id);
            D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
            d.Format = toDxgiFormat(tex.desc.format);
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            d.Texture2D.MipSlice = (b.uavTex2D[i].tex && b.uavTex2D[i].mip >= 0) ? static_cast<UINT>(b.uavTex2D[i].mip) : 0;
            m_device->CreateUnorderedAccessView(tex.res.Get(), nullptr, &d, cpuHandle(uavBase + 8 + i));
        }

        // Texture3D UAVs (u16..u19)
        for (uint32_t i = 0; i < 4; ++i) {
            TextureHandle h = b.uavTex3D[i].tex ? b.uavTex3D[i].tex : m_dummyTex3D;
            const DxTexture& tex = m_textures.at(h.id);
            D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
            d.Format = toDxgiFormat(tex.desc.format);
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            uint32_t mip = (b.uavTex3D[i].tex && b.uavTex3D[i].mip >= 0) ? static_cast<uint32_t>(b.uavTex3D[i].mip) : 0;
            d.Texture3D.MipSlice = mip;
            d.Texture3D.WSize = std::max(1u, tex.desc.depth >> mip);
            m_device->CreateUnorderedAccessView(tex.res.Get(), nullptr, &d, cpuHandle(uavBase + 16 + i));
        }

        m_cmdList->SetComputeRootDescriptorTable(1, gpuHandle(cbvBase));
        m_cmdList->SetComputeRootDescriptorTable(2, gpuHandle(srvBase));
        m_cmdList->SetComputeRootDescriptorTable(3, gpuHandle(uavBase));
    }

    void cmdDispatch(uint32_t gx, uint32_t gy, uint32_t gz) override {
        if (gx == 0 || gy == 0 || gz == 0) return;
        m_cmdList->Dispatch(gx, gy, gz);
    }

    void cmdDispatchIndirect(BufferHandle argsBuf, uint64_t byteOffset) override {
        auto it = m_buffers.find(argsBuf.id);
        if (it == m_buffers.end()) return;
        std::vector<D3D12_RESOURCE_BARRIER> bars;
        transitionBuffer(argsBuf, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, bars);
        if (!bars.empty()) m_cmdList->ResourceBarrier(static_cast<UINT>(bars.size()), bars.data());
        m_cmdList->ExecuteIndirect(m_dispatchIndirectSig.Get(), 1, it->second.res.Get(), byteOffset, nullptr, 0);
    }

    void cmdBarrier() override {
        D3D12_RESOURCE_BARRIER bar{};
        bar.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        bar.UAV.pResource = nullptr; // global UAV barrier
        m_cmdList->ResourceBarrier(1, &bar);
    }

    void cmdCopyBuffer(BufferHandle dst, uint64_t dstOff, BufferHandle src, uint64_t srcOff, uint64_t bytes) override {
        auto itD = m_buffers.find(dst.id);
        auto itS = m_buffers.find(src.id);
        if (itD == m_buffers.end() || itS == m_buffers.end() || bytes == 0) return;
        std::vector<D3D12_RESOURCE_BARRIER> bars;
        transitionBuffer(dst, D3D12_RESOURCE_STATE_COPY_DEST, bars);
        transitionBuffer(src, D3D12_RESOURCE_STATE_COPY_SOURCE, bars);
        if (!bars.empty()) m_cmdList->ResourceBarrier(static_cast<UINT>(bars.size()), bars.data());
        m_cmdList->CopyBufferRegion(itD->second.res.Get(), dstOff, itS->second.res.Get(), srcOff, bytes);
    }

    void cmdCopyTexture(TextureHandle dst, TextureHandle src) override {
        auto itD = m_textures.find(dst.id);
        auto itS = m_textures.find(src.id);
        if (itD == m_textures.end() || itS == m_textures.end()) return;
        std::vector<D3D12_RESOURCE_BARRIER> bars;
        transitionTexture(dst, -1, D3D12_RESOURCE_STATE_COPY_DEST, bars);
        transitionTexture(src, -1, D3D12_RESOURCE_STATE_COPY_SOURCE, bars);
        if (!bars.empty()) m_cmdList->ResourceBarrier(static_cast<UINT>(bars.size()), bars.data());
        m_cmdList->CopyResource(itD->second.res.Get(), itS->second.res.Get());
    }

    void cmdTimestampBegin(uint32_t passId) override {
        if (passId >= MAX_GPU_TIMERS) return;
        uint32_t idx = m_frameIdx * MAX_GPU_TIMERS * 2 + passId * 2;
        m_cmdList->EndQuery(m_queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, idx);
    }

    void cmdTimestampEnd(uint32_t passId) override {
        if (passId >= MAX_GPU_TIMERS) return;
        uint32_t idx = m_frameIdx * MAX_GPU_TIMERS * 2 + passId * 2 + 1;
        m_cmdList->EndQuery(m_queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, idx);
        m_passWritten[m_frameIdx][passId] = true;
    }

    void endFrame(TextureHandle presentTex) override {
        if (!m_recording) return;

        // Resolve timestamp queries written this frame
        uint32_t qStart = m_frameIdx * MAX_GPU_TIMERS * 2;
        m_cmdList->ResolveQueryData(m_queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
            qStart, MAX_GPU_TIMERS * 2, m_queryReadback.Get(), uint64_t(qStart) * sizeof(uint64_t));

        // Copy presentTex -> swapchain backbuffer if windowed
        if (!m_headless && m_swapchain && presentTex) {
            auto it = m_textures.find(presentTex.id);
            if (it != m_textures.end()) {
                UINT bbIdx = m_swapchain->GetCurrentBackBufferIndex();
                ID3D12Resource* bb = m_backbuffers[bbIdx].Get();
                if (bb) {
                    std::vector<D3D12_RESOURCE_BARRIER> bars;
                    transitionTexture(presentTex, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, bars);
                    D3D12_RESOURCE_BARRIER bbIn{};
                    bbIn.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    bbIn.Transition.pResource = bb;
                    bbIn.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
                    bbIn.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
                    bbIn.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    bars.push_back(bbIn);
                    m_cmdList->ResourceBarrier(static_cast<UINT>(bars.size()), bars.data());

                    D3D12_TEXTURE_COPY_LOCATION dstLoc{};
                    dstLoc.pResource = bb;
                    dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                    dstLoc.SubresourceIndex = 0;
                    D3D12_TEXTURE_COPY_LOCATION srcLoc{};
                    srcLoc.pResource = it->second.res.Get();
                    srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                    srcLoc.SubresourceIndex = 0;

                    D3D12_RESOURCE_DESC bbDesc = bb->GetDesc();
                    UINT copyW = std::min<UINT>(static_cast<UINT>(bbDesc.Width), it->second.desc.width);
                    UINT copyH = std::min<UINT>(bbDesc.Height, it->second.desc.height);
                    D3D12_BOX box{0, 0, 0, copyW, copyH, 1};
                    m_cmdList->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, &box);

                    D3D12_RESOURCE_BARRIER bbOut{};
                    bbOut.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    bbOut.Transition.pResource = bb;
                    bbOut.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                    bbOut.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
                    bbOut.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    m_cmdList->ResourceBarrier(1, &bbOut);
                }
            }
        }

        m_cmdList->Close();
        ID3D12CommandList* lists[] = {m_cmdList.Get()};
        m_queue->ExecuteCommandLists(1, lists);

        if (!m_headless && m_swapchain) {
            UINT sync = m_vsync ? 1 : 0;
            UINT flags = (!m_vsync && m_allowTearing) ? DXGI_PRESENT_ALLOW_TEARING : 0;
            m_swapchain->Present(sync, flags);
        }

        uint64_t val = ++m_fenceValue;
        m_queue->Signal(m_fence.Get(), val);
        m_frameFenceValues[m_frameIdx] = val;
        m_frameNumber++;
        m_recording = false;
    }

    bool readbackTextureRGBA8(TextureHandle tex, std::vector<uint8_t>& outRGBA, uint32_t& outW, uint32_t& outH) override {
        auto it = m_textures.find(tex.id);
        if (it == m_textures.end()) return false;
        DxTexture& t = it->second;
        if (t.desc.format != TextureFormat::RGBA8_UNORM) return false;

        waitIdle();
        outW = t.desc.width;
        outH = t.desc.height;
        uint32_t bpp = formatBytesPerPixel(t.desc.format);
        uint32_t rowPitch = (outW * bpp + 255u) & ~255u;
        uint64_t totalBytes = uint64_t(rowPitch) * outH;

        BufferHandle rb = createBuffer({totalBytes, 0, BufferUsage::Readback, false, "tex_readback"});
        if (!rb) return false;

        m_immAlloc->Reset();
        m_immList->Reset(m_immAlloc.Get(), nullptr);

        if (t.mipStates[0] != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            D3D12_RESOURCE_BARRIER bar{};
            bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bar.Transition.pResource = t.res.Get();
            bar.Transition.StateBefore = t.mipStates[0];
            bar.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            bar.Transition.Subresource = 0;
            m_immList->ResourceBarrier(1, &bar);
            t.mipStates[0] = D3D12_RESOURCE_STATE_COPY_SOURCE;
        }

        D3D12_TEXTURE_COPY_LOCATION srcLoc{};
        srcLoc.pResource = t.res.Get();
        srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        srcLoc.SubresourceIndex = 0;

        D3D12_TEXTURE_COPY_LOCATION dstLoc{};
        dstLoc.pResource = m_buffers[rb.id].res.Get();
        dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dstLoc.PlacedFootprint.Offset = 0;
        dstLoc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        dstLoc.PlacedFootprint.Footprint.Width = outW;
        dstLoc.PlacedFootprint.Footprint.Height = outH;
        dstLoc.PlacedFootprint.Footprint.Depth = 1;
        dstLoc.PlacedFootprint.Footprint.RowPitch = rowPitch;

        m_immList->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
        m_immList->Close();
        ID3D12CommandList* lists[] = {m_immList.Get()};
        m_queue->ExecuteCommandLists(1, lists);
        waitIdle();

        outRGBA.resize(size_t(outW) * outH * 4);
        const uint8_t* srcPtr = static_cast<const uint8_t*>(mapBuffer(rb));
        for (uint32_t y = 0; y < outH; ++y) {
            std::memcpy(outRGBA.data() + size_t(y) * outW * 4, srcPtr + size_t(y) * rowPitch, size_t(outW) * 4);
        }
        destroyBuffer(rb);
        return true;
    }

    bool readbackBuffer(BufferHandle src, void* dst, uint64_t bytes, uint64_t srcOffset) override {
        auto it = m_buffers.find(src.id);
        if (it == m_buffers.end() || !dst || bytes == 0) return false;
        DxBuffer& b = it->second;
        waitIdle();
        if (b.usage == BufferUsage::Readback && b.mapped) {
            std::memcpy(dst, static_cast<const uint8_t*>(b.mapped) + srcOffset, static_cast<size_t>(bytes));
            return true;
        }
        BufferHandle rb = createBuffer({bytes, 0, BufferUsage::Readback, false, "buf_readback"});
        if (!rb) return false;

        m_immAlloc->Reset();
        m_immList->Reset(m_immAlloc.Get(), nullptr);
        if (b.state != D3D12_RESOURCE_STATE_COPY_SOURCE && b.usage == BufferUsage::Device) {
            D3D12_RESOURCE_BARRIER bar{};
            bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bar.Transition.pResource = b.res.Get();
            bar.Transition.StateBefore = b.state;
            bar.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            m_immList->ResourceBarrier(1, &bar);
            b.state = D3D12_RESOURCE_STATE_COPY_SOURCE;
        }
        m_immList->CopyBufferRegion(m_buffers[rb.id].res.Get(), 0, b.res.Get(), srcOffset, bytes);
        m_immList->Close();
        ID3D12CommandList* lists[] = {m_immList.Get()};
        m_queue->ExecuteCommandLists(1, lists);
        waitIdle();

        std::memcpy(dst, mapBuffer(rb), static_cast<size_t>(bytes));
        destroyBuffer(rb);
        return true;
    }

    double      getPassTimeMs(uint32_t passId) const override { return (passId < MAX_GPU_TIMERS) ? m_passTimesMs[passId] : 0.0; }
    BackendType backendType() const override { return BackendType::DX12; }
    const char* backendName() const override { return "DX12"; }
    const char* adapterName() const override { return m_adapterName; }

private:
    bool createRootSignature() {
        D3D12_DESCRIPTOR_RANGE cbvRange{};
        cbvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
        cbvRange.NumDescriptors = 2;
        cbvRange.BaseShaderRegister = 1; // b1..b2

        D3D12_DESCRIPTOR_RANGE srvRange{};
        srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srvRange.NumDescriptors = 20;
        srvRange.BaseShaderRegister = 0; // t0..t19

        D3D12_DESCRIPTOR_RANGE uavRange{};
        uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        uavRange.NumDescriptors = 20;
        uavRange.BaseShaderRegister = 0; // u0..u19

        D3D12_ROOT_PARAMETER params[4]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.ShaderRegister = 0; // b0
        params[0].Constants.Num32BitValues = 16;

        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable.NumDescriptorRanges = 1;
        params[1].DescriptorTable.pDescriptorRanges = &cbvRange;

        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable.NumDescriptorRanges = 1;
        params[2].DescriptorTable.pDescriptorRanges = &srvRange;

        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[3].DescriptorTable.NumDescriptorRanges = 1;
        params[3].DescriptorTable.pDescriptorRanges = &uavRange;

        D3D12_STATIC_SAMPLER_DESC samplers[2]{};
        samplers[0].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samplers[0].AddressU = samplers[0].AddressV = samplers[0].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samplers[0].MaxLOD = D3D12_FLOAT32_MAX;
        samplers[0].ShaderRegister = 0; // s0
        samplers[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        samplers[1].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
        samplers[1].AddressU = samplers[1].AddressV = samplers[1].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samplers[1].MaxLOD = D3D12_FLOAT32_MAX;
        samplers[1].ShaderRegister = 1; // s1
        samplers[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC rsd{};
        rsd.NumParameters = 4;
        rsd.pParameters = params;
        rsd.NumStaticSamplers = 2;
        rsd.pStaticSamplers = samplers;

        ComPtr<ID3DBlob> blob, err;
        if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) {
            if (err) std::fprintf(stderr, "[dx12] root sig error: %s\n", static_cast<const char*>(err->GetBufferPointer()));
            return false;
        }
        return SUCCEEDED(m_device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&m_rootSig)));
    }

    void refreshSwapchainImages() {
        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            m_backbuffers[i].Reset();
            m_swapchain->GetBuffer(i, IID_PPV_ARGS(&m_backbuffers[i]));
        }
    }

    void waitForFence(uint64_t value) {
        if (value == 0) return;
        if (m_fence->GetCompletedValue() < value) {
            m_fence->SetEventOnCompletion(value, m_fenceEvent);
            WaitForSingleObject(m_fenceEvent, INFINITE);
        }
    }

    D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle(uint32_t idx) const {
        D3D12_CPU_DESCRIPTOR_HANDLE h = m_descHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += SIZE_T(idx) * m_descInc;
        return h;
    }

    D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle(uint32_t idx) const {
        D3D12_GPU_DESCRIPTOR_HANDLE h = m_descHeap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += UINT64(idx) * m_descInc;
        return h;
    }

    void transitionBuffer(BufferHandle h, D3D12_RESOURCE_STATES dst, std::vector<D3D12_RESOURCE_BARRIER>& bars) {
        auto it = m_buffers.find(h.id);
        if (it == m_buffers.end()) return;
        DxBuffer& buf = it->second;
        if (buf.usage != BufferUsage::Device) return; // Upload/Readback stay fixed
        if (buf.state == dst) return;
        D3D12_RESOURCE_BARRIER bar{};
        bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bar.Transition.pResource = buf.res.Get();
        bar.Transition.StateBefore = buf.state;
        bar.Transition.StateAfter = dst;
        bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        bars.push_back(bar);
        buf.state = dst;
    }

    void transitionTexture(TextureHandle h, int32_t mip, D3D12_RESOURCE_STATES dst, std::vector<D3D12_RESOURCE_BARRIER>& bars) {
        auto it = m_textures.find(h.id);
        if (it == m_textures.end()) return;
        DxTexture& tex = it->second;
        uint32_t startMip = (mip >= 0) ? static_cast<uint32_t>(mip) : 0;
        uint32_t endMip   = (mip >= 0) ? (startMip + 1) : tex.desc.mipLevels;
        endMip = std::min(endMip, tex.desc.mipLevels);
        for (uint32_t m = startMip; m < endMip; ++m) {
            if (tex.mipStates[m] == dst) continue;
            D3D12_RESOURCE_BARRIER bar{};
            bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bar.Transition.pResource = tex.res.Get();
            bar.Transition.StateBefore = tex.mipStates[m];
            bar.Transition.StateAfter = dst;
            bar.Transition.Subresource = m;
            bars.push_back(bar);
            tex.mipStates[m] = dst;
        }
    }

    bool m_headless = false;
    bool m_vsync = false;
    bool m_allowTearing = false;
    bool m_recording = false;
    uint32_t m_width = 1920;
    uint32_t m_height = 1080;
    std::string m_shaderDir = "build";
    HWND m_hwnd = nullptr;
    char m_adapterName[256] = "DX12 Adapter";

    ComPtr<IDXGIFactory6> m_factory6;
    ComPtr<ID3D12Device> m_device;
    ComPtr<ID3D12CommandQueue> m_queue;
    ComPtr<IDXGISwapChain3> m_swapchain;
    ComPtr<ID3D12Resource> m_backbuffers[kFramesInFlight];

    ComPtr<ID3D12RootSignature> m_rootSig;
    ComPtr<ID3D12CommandSignature> m_dispatchIndirectSig;
    ComPtr<ID3D12DescriptorHeap> m_descHeap;
    UINT m_descInc = 0;
    uint32_t m_descCursor = 0;

    ComPtr<ID3D12CommandAllocator> m_cmdAlloc[kFramesInFlight];
    ComPtr<ID3D12GraphicsCommandList> m_cmdList;
    ComPtr<ID3D12CommandAllocator> m_immAlloc;
    ComPtr<ID3D12GraphicsCommandList> m_immList;

    ComPtr<ID3D12Fence> m_fence;
    HANDLE m_fenceEvent = nullptr;
    uint64_t m_fenceValue = 0;
    uint64_t m_frameFenceValues[kFramesInFlight] = {};
    uint64_t m_frameNumber = 0;
    uint32_t m_frameIdx = 0;

    ComPtr<ID3D12QueryHeap> m_queryHeap;
    ComPtr<ID3D12Resource> m_queryReadback;
    uint64_t* m_queryMapped = nullptr;
    uint64_t m_timestampFreq = 1;
    bool m_passWritten[kFramesInFlight][MAX_GPU_TIMERS] = {};
    double m_passTimesMs[MAX_GPU_TIMERS] = {};

    uint32_t m_nextId = 0;
    std::unordered_map<uint32_t, DxBuffer> m_buffers;
    std::unordered_map<uint32_t, DxTexture> m_textures;
    std::unordered_map<uint32_t, DxPipeline> m_pipelines;

    BufferHandle m_dummyCbv{};
    BufferHandle m_dummyBuf{};
    TextureHandle m_dummyTex2D{};
    TextureHandle m_dummyTex3D{};
};

} // namespace

std::unique_ptr<GpuDevice> createDX12Device() {
    return std::make_unique<DX12Device>();
}
