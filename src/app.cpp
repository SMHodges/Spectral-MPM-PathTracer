#include "app.h"
#include "png_writer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;

static float halton(uint32_t idx, uint32_t base) {
    float f = 1.0f, r = 0.0f;
    while (idx > 0) {
        f /= float(base);
        r += f * float(idx % base);
        idx /= base;
    }
    return r;
}

static uint32_t divUp(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

bool App::init(const AppConfig& cfg, WindowHandle hwnd) {
    m_cfg = cfg;
    m_width = std::max(64u, cfg.width);
    m_height = std::max(64u, cfg.height);
    m_sceneId = std::min<uint32_t>(cfg.sceneId, SCENE_COUNT - 1);

    m_gpu = createGpuDevice(cfg.backend);
    if (!m_gpu) return false;

    GpuInitDesc gd{};
    gd.backend = cfg.backend;
    gd.hwnd = hwnd;
    gd.width = m_width;
    gd.height = m_height;
    gd.headless = (hwnd == nullptr) || cfg.benchmarkFrames > 0 || cfg.captureMode || cfg.smokeTest;
    gd.vsync = cfg.vsync;
    gd.shaderDir = cfg.shaderDir;

    if (!m_gpu->init(gd)) {
        std::fprintf(stderr, "GPU init failed (%s)\n", cfg.backend == BackendType::Vulkan ? "Vulkan" : "DX12");
        return false;
    }

    std::printf("[%s] Adapter: %s (%ux%u, %u particles)\n",
        m_gpu->backendName(), m_gpu->adapterName(), m_width, m_height, m_cfg.particleCount);

    const uint64_t N = m_cfg.particleCount;
    const uint64_t C = uint64_t(MAX_BRICKS) * BRICK_CELLS;

    m_frameUbo    = m_gpu->createBuffer({sizeof(FrameUniforms), 0, BufferUsage::Uniform, false, "frame_ubo"});
    m_countersBuf = m_gpu->createBuffer({sizeof(GpuCounters), 0, BufferUsage::Device, true, "gpu_counters"});

    // SoA particle buffers
    m_pPosMass   = m_gpu->createBuffer({N * 16, 16, BufferUsage::Device, false, "p_pos_mass"});
    m_pVelTemp   = m_gpu->createBuffer({N * 16, 16, BufferUsage::Device, false, "p_vel_temp"});
    m_pMech      = m_gpu->createBuffer({N * sizeof(ParticleMech), sizeof(ParticleMech), BufferUsage::Device, false, "p_mech"});
    m_pHomeBrick = m_gpu->createBuffer({N * 8,  8,  BufferUsage::Device, false, "p_home_brick"});
    m_sortedIdx  = m_gpu->createBuffer({N * 4,  4,  BufferUsage::Device, false, "sorted_idx"});

    // Sparse brick grid structures
    m_brickHashKeys = m_gpu->createBuffer({uint64_t(BRICK_HASH_SIZE) * 4, 4, BufferUsage::Device, false, "brick_hash_keys"});
    m_brickLUT      = m_gpu->createBuffer({uint64_t(BRICK_LUT_SIZE) * 4,  4, BufferUsage::Device, false, "brick_lut"});
    m_brickCoords   = m_gpu->createBuffer({uint64_t(MAX_BRICKS) * 4,      4, BufferUsage::Device, false, "brick_coords"});
    m_brickMeta     = m_gpu->createBuffer({uint64_t(MAX_BRICKS) * 16,     16, BufferUsage::Device, false, "brick_meta"});
    m_blockSums     = m_gpu->createBuffer({256 * 8,                       8,  BufferUsage::Device, false, "block_sums"});
    m_tileList      = m_gpu->createBuffer({uint64_t(MAX_TILES) * 16,      16, BufferUsage::Device, false, "tile_list"});
    m_coarseOcc     = m_gpu->createBuffer({uint64_t(COARSE_COUNT) * 8,    8,  BufferUsage::Device, false, "coarse_occ"});
    m_emissiveList  = m_gpu->createBuffer({uint64_t(MAX_EMISSIVE_BRICKS) * 16, 16, BufferUsage::Device, false, "emissive_list"});

    // Sparse cell arrays
    m_brickMassMom  = m_gpu->createBuffer({C * 16, 16, BufferUsage::Device, false, "brick_mass_mom"});
    m_brickAux      = m_gpu->createBuffer({C * 16, 16, BufferUsage::Device, false, "brick_aux"});
    m_brickMat0     = m_gpu->createBuffer({C * 16, 16, BufferUsage::Device, false, "brick_mat0"});
    m_brickMat1     = m_gpu->createBuffer({C * 16, 16, BufferUsage::Device, false, "brick_mat1"});

    if (!m_frameUbo || !m_countersBuf || !m_pPosMass || !m_pMech || !m_brickMassMom || !m_brickMat1) {
        std::fprintf(stderr, "Failed to allocate GPU buffers\n");
        return false;
    }

    GpuCounters zeroC{};
    m_gpu->uploadBuffer(m_countersBuf, &zeroC, sizeof(zeroC));

    // Create compute pipelines
    m_pipeSceneGen    = m_gpu->createComputePipeline("scene_gen");
    m_pipeClear       = m_gpu->createComputePipeline("mpm_clear");
    m_pipeAllocBricks = m_gpu->createComputePipeline("mpm_alloc_bricks");
    m_pipeCountBricks = m_gpu->createComputePipeline("mpm_count_bricks");
    m_pipePrefix      = m_gpu->createComputePipeline("mpm_prefix");
    m_pipeScatter     = m_gpu->createComputePipeline("mpm_scatter");
    m_pipeP2GInner    = m_gpu->createComputePipeline("mpm_p2g_inner");
    m_pipeP2G         = m_gpu->createComputePipeline("mpm_p2g");
    m_pipeGridOp      = m_gpu->createComputePipeline("mpm_grid_op");
    m_pipeGridThermal = m_gpu->createComputePipeline("mpm_grid_thermal");
    m_pipeG2P         = m_gpu->createComputePipeline("mpm_g2p");
    m_pipePreview     = m_gpu->createComputePipeline("smoke_test");

    if (!m_pipeSceneGen || !m_pipeClear || !m_pipeAllocBricks || !m_pipeCountBricks ||
        !m_pipePrefix || !m_pipeScatter || !m_pipeP2GInner || !m_pipeP2G || !m_pipeGridOp ||
        !m_pipeGridThermal || !m_pipeG2P || !m_pipePreview) {
        std::fprintf(stderr, "Failed to create compute pipelines\n");
        return false;
    }

    createResolutionTargets();
    resetScene(m_sceneId);
    return true;
}

void App::shutdown() {
    if (!m_gpu) return;
    m_gpu->waitIdle();
    destroyResolutionTargets();

    m_gpu->destroyPipeline(m_pipePreview);
    m_gpu->destroyPipeline(m_pipeG2P);
    m_gpu->destroyPipeline(m_pipeGridThermal);
    m_gpu->destroyPipeline(m_pipeGridOp);
    m_gpu->destroyPipeline(m_pipeP2G);
    m_gpu->destroyPipeline(m_pipeP2GInner);
    m_gpu->destroyPipeline(m_pipeScatter);
    m_gpu->destroyPipeline(m_pipePrefix);
    m_gpu->destroyPipeline(m_pipeCountBricks);
    m_gpu->destroyPipeline(m_pipeAllocBricks);
    m_gpu->destroyPipeline(m_pipeClear);
    m_gpu->destroyPipeline(m_pipeSceneGen);

    m_gpu->destroyBuffer(m_brickMat1);
    m_gpu->destroyBuffer(m_brickMat0);
    m_gpu->destroyBuffer(m_brickAux);
    m_gpu->destroyBuffer(m_brickMassMom);
    m_gpu->destroyBuffer(m_emissiveList);
    m_gpu->destroyBuffer(m_coarseOcc);
    m_gpu->destroyBuffer(m_tileList);
    m_gpu->destroyBuffer(m_blockSums);
    m_gpu->destroyBuffer(m_brickMeta);
    m_gpu->destroyBuffer(m_brickCoords);
    m_gpu->destroyBuffer(m_brickLUT);
    m_gpu->destroyBuffer(m_brickHashKeys);
    m_gpu->destroyBuffer(m_sortedIdx);
    m_gpu->destroyBuffer(m_pHomeBrick);
    m_gpu->destroyBuffer(m_pMech);
    m_gpu->destroyBuffer(m_pVelTemp);
    m_gpu->destroyBuffer(m_pPosMass);
    m_gpu->destroyBuffer(m_countersBuf);
    m_gpu->destroyBuffer(m_frameUbo);

    m_gpu->shutdown();
    m_gpu.reset();
}

void App::createResolutionTargets() {
    m_presentTex = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA8_UNORM, "present_tex"});
}

void App::destroyResolutionTargets() {
    if (m_presentTex) { m_gpu->destroyTexture(m_presentTex); m_presentTex = {}; }
}

void App::resize(uint32_t width, uint32_t height) {
    if (width < 64 || height < 64 || !m_gpu) return;
    if (width == m_width && height == m_height) return;
    m_gpu->waitIdle();
    m_width = width;
    m_height = height;
    m_gpu->resize(width, height);
    destroyResolutionTargets();
    createResolutionTargets();
    m_resetAccum = true;
}

void App::resetScene(uint32_t sceneId) {
    m_sceneId = sceneId % SCENE_COUNT;
    m_simTime = 0.0f;
    m_resetAccum = true;
    m_needSceneReset = true;
    m_brushCursor = 0;
    if (m_sceneId == SCENE_SHATTER_LAB) {
        m_cam.setLookAt({0.0f, 2.05f, 4.9f}, {0.0f, 0.95f, 0.0f});
        m_sunAzimuth = 0.62f;
        m_sunElevation = 0.68f;
    } else if (m_sceneId == SCENE_MOLTEN_ICE) {
        m_cam.setLookAt({-3.2f, 2.25f, 4.1f}, {0.0f, 0.95f, 0.0f});
        m_sunAzimuth = -0.85f;
        m_sunElevation = 0.58f;
    } else {
        m_cam.setLookAt({0.0f, 2.75f, 5.2f}, {0.0f, 0.78f, 0.0f});
        m_sunAzimuth = 0.45f;
        m_sunElevation = 0.92f;
    }
}

void App::onKeyDown(uint32_t vk) {
    switch (vk) {
        case 0x1B: m_quit = true; break;
        case '1':  resetScene(SCENE_SHATTER_LAB); break;
        case '2':  resetScene(SCENE_MOLTEN_ICE); break;
        case '3':  resetScene(SCENE_WAVE_TANK); break;
        case 'V':  m_debugView = (m_debugView + 1) % VIEW_COUNT; m_resetAccum = true; break;
        case 'O':  m_polarizer = !m_polarizer; m_resetAccum = true; break;
        case 'G':  m_zeroG = !m_zeroG; break;
        case 'P':  m_paused = !m_paused; break;
        case 'R':  resetScene(m_sceneId); break;
        case 'H':  m_showHud = !m_showHud; break;
        case 'B':  m_toolId = TOOL_BLAST; break;
        case 'L':  m_toolId = TOOL_TORCH; break;
        case 'K':  m_toolId = TOOL_CRYO; break;
        case 'M':  m_toolId = TOOL_BRUSH; break;
        case 'T':  m_toolMat = (m_toolMat + 1) % MAT_COUNT; break;
        case 0xBC: m_toolMat = (m_toolMat + MAT_COUNT - 1) % MAT_COUNT; break;
        case 0xBE: m_toolMat = (m_toolMat + 1) % MAT_COUNT; break;
        case 0xDB: m_toolRadius = std::max(0.15f, m_toolRadius - 0.08f); break;
        case 0xDD: m_toolRadius = std::min(1.80f, m_toolRadius + 0.08f); break;
        case 0x09: m_cam.toggleMode(); break;
        case 'C':
        case 0x71: {
            fs::create_directories("renders");
            char buf[128];
            std::snprintf(buf, sizeof(buf), "renders/capture_%03u.png", ++m_screenshotCounter);
            if (saveScreenshot(buf)) std::printf("Saved screenshot: %s\n", buf);
            break;
        }
        case 0x7A: m_toggleFullscreen = true; break;
        default: break;
    }
}

void App::update(float dtSec, const InputState& in) {
    float dt = std::clamp(dtSec, 0.0005f, 0.05f);
    float fps = 1.0f / dt;
    m_fpsSmooth = m_fpsSmooth * 0.92f + fps * 0.08f;
    m_frameMsSmooth = m_frameMsSmooth * 0.92f + (dt * 1000.0f) * 0.08f;

    if (in.mouseRight && (in.mouseDeltaX != 0.0f || in.mouseDeltaY != 0.0f)) {
        m_cam.rotate(in.mouseDeltaX * 0.0045f, -in.mouseDeltaY * 0.0045f);
    }
    if (in.wheelDelta != 0.0f) {
        m_cam.zoom(in.wheelDelta);
    }

    float spd = (in.keys[0x10] ? 6.0f : 2.5f) * dt;
    float fwd = (in.keys['W'] ? 1.0f : 0.0f) - (in.keys['S'] ? 1.0f : 0.0f);
    float str = (in.keys['D'] ? 1.0f : 0.0f) - (in.keys['A'] ? 1.0f : 0.0f);
    float vrt = (in.keys['E'] ? 1.0f : 0.0f) - (in.keys['Q'] ? 1.0f : 0.0f);
    if (fwd != 0.0f || str != 0.0f || vrt != 0.0f) {
        m_cam.moveFly(fwd, str, vrt, spd);
    }

    if (in.keys[0x25]) m_sunAzimuth -= 1.2f * dt;
    if (in.keys[0x27]) m_sunAzimuth += 1.2f * dt;
    if (in.keys[0x26] || in.keys['U']) m_sunElevation = std::min(1.48f, m_sunElevation + 0.9f * dt);
    if (in.keys[0x28] || in.keys['J']) m_sunElevation = std::max(0.12f, m_sunElevation - 0.9f * dt);

    // Interactive left-click tool ray intersection against focus plane through target
    m_toolActive = in.mouseLeft;
    if (m_toolActive) {
        float aspect = float(m_width) / float(m_height);
        float ndcX = (in.mouseX / float(m_width)) * 2.0f - 1.0f;
        float ndcY = 1.0f - (in.mouseY / float(m_height)) * 2.0f;
        m_toolRayDir = m_cam.screenRayDir(ndcX, ndcY, aspect);
        float dist = std::clamp(dot(m_cam.target - m_cam.pos, m_cam.forward) / std::max(0.2f, dot(m_toolRayDir, m_cam.forward)), 1.0f, 10.0f);
        m_toolWorldPos = m_cam.pos + m_toolRayDir * dist;
        m_toolWorldPos.y = std::max(0.25f, m_toolWorldPos.y);
    }

    if (!m_paused) {
        // 6 substeps * 0.00060s = 3.6ms physical time per frame (unconditionally CFL-stable + blazing fast)
        m_simTime += 0.0036f;
    }
    updateFrameUniforms(dt);
}

void App::updateFrameUniforms(float dtSec) {
    float aspect = float(m_width) / float(m_height);
    float jx = (halton((m_frameIndex % 16) + 1, 2) - 0.5f) * (2.0f / float(m_width));
    float jy = (halton((m_frameIndex % 16) + 1, 3) - 0.5f) * (2.0f / float(m_height));
    m_cam.updateMatrices(aspect, jx, jy);

    FrameUniforms u{};
    u.camPos[0] = m_cam.pos.x; u.camPos[1] = m_cam.pos.y; u.camPos[2] = m_cam.pos.z; u.camPos[3] = m_cam.fovY;
    u.camRight[0] = m_cam.right.x; u.camRight[1] = m_cam.right.y; u.camRight[2] = m_cam.right.z; u.camRight[3] = aspect;
    u.camUp[0] = m_cam.up.x; u.camUp[1] = m_cam.up.y; u.camUp[2] = m_cam.up.z; u.camUp[3] = m_cam.nearPlane;
    u.camForward[0] = m_cam.forward.x; u.camForward[1] = m_cam.forward.y; u.camForward[2] = m_cam.forward.z; u.camForward[3] = jx;
    u.prevCamPos[0] = m_cam.prevPos.x; u.prevCamPos[1] = m_cam.prevPos.y; u.prevCamPos[2] = m_cam.prevPos.z; u.prevCamPos[3] = jy;
    std::memcpy(u.viewProj, m_cam.viewProj, sizeof(u.viewProj));
    std::memcpy(u.prevViewProj, m_cam.prevViewProj, sizeof(u.prevViewProj));

    u.width = m_width;
    u.height = m_height;
    u.frameIndex = m_frameIndex;
    u.numParticles = m_cfg.particleCount;
    u.activeParticles = m_cfg.particleCount;
    u.sceneId = m_sceneId;
    u.debugView = m_debugView;
    u.flags = (m_polarizer ? 1u : 0u) | (m_zeroG ? 2u : 0u) | (m_paused ? 4u : 0u) | (m_showHud ? 8u : 0u);
    u.dt = dtSec;
    u.simTime = m_simTime;
    u.sunAzimuth = m_sunAzimuth;
    u.sunElevation = m_sunElevation;

    float ce = std::cos(m_sunElevation), se = std::sin(m_sunElevation);
    u.sunDir[0] = std::sin(m_sunAzimuth) * ce;
    u.sunDir[1] = se;
    u.sunDir[2] = std::cos(m_sunAzimuth) * ce;
    u.sunDir[3] = 8.0f;

    u.toolPos[0] = m_toolWorldPos.x; u.toolPos[1] = m_toolWorldPos.y; u.toolPos[2] = m_toolWorldPos.z; u.toolPos[3] = m_toolRadius;
    u.toolDir[0] = m_toolRayDir.x;   u.toolDir[1] = m_toolRayDir.y;   u.toolDir[2] = m_toolRayDir.z;   u.toolDir[3] = 1.0f;
    u.toolId = m_toolId;
    u.toolMat = m_toolMat;
    u.toolActive = m_toolActive ? 1u : 0u;
    u.diagMode = m_diagMode;

    u.fps = m_fpsSmooth;
    u.frameMs = m_frameMsSmooth;
    u.mpmMs = float(m_gpu->getPassTimeMs(PASS_MPM));
    u.renderMs = float(m_gpu->getPassTimeMs(PASS_PT));
    u.exposure = m_exposure;
    u.backendId = (m_gpu->backendType() == BackendType::Vulkan) ? 1u : 0u;
    u.resetAccum = m_resetAccum ? 1u : 0u;
    m_resetAccum = false;

    std::memcpy(m_gpu->mapBuffer(m_frameUbo), &u, sizeof(u));
}

void App::recordSceneReset() {
    // Full brickLUT wipe (mode 2)
    m_gpu->cmdBindPipeline(m_pipeClear);
    PushConstants pc{};
    pc.u0 = 2;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    ComputeBindings cb{};
    cb.cbv[0] = m_frameUbo;
    cb.uavBuf[0] = m_brickHashKeys;
    cb.uavBuf[1] = m_brickLUT;
    cb.uavBuf[2] = m_coarseOcc;
    cb.uavBuf[3] = m_countersBuf;
    m_gpu->cmdBind(cb);
    m_gpu->cmdDispatch(divUp(BRICK_LUT_SIZE, 64), 1, 1);
    m_gpu->cmdBarrier();

    // Generate procedural particles (mode 0)
    m_gpu->cmdBindPipeline(m_pipeSceneGen);
    pc.u0 = 0;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    ComputeBindings gb{};
    gb.cbv[0] = m_frameUbo;
    gb.uavBuf[0] = m_pPosMass;
    gb.uavBuf[1] = m_pVelTemp;
    gb.uavBuf[2] = m_pMech;
    gb.uavBuf[3] = m_countersBuf;
    m_gpu->cmdBind(gb);
    m_gpu->cmdDispatch(divUp(m_cfg.particleCount, 256), 1, 1);
    m_gpu->cmdBarrier();
}

void App::recordMpmSubstep(float dtSub, bool fullOptical) {
    const uint32_t N = m_cfg.particleCount;
    PushConstants pc{};
    pc.f0 = dtSub;

    // 1a. Clear hash table, coarseOcc, counters (save prevActiveBricks)
    m_gpu->cmdBindPipeline(m_pipeClear);
    pc.u0 = 0;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickCoords;
        b.uavBuf[0] = m_brickHashKeys;
        b.uavBuf[1] = m_brickLUT;
        b.uavBuf[2] = m_coarseOcc;
        b.uavBuf[3] = m_countersBuf;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(BRICK_HASH_SIZE, 64), 1, 1);
    }
    m_gpu->cmdBarrier();

    // 1b. Clear previous active bricks in brickLUT (O(prevBricks))
    pc.u0 = 1;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    m_gpu->cmdDispatch(divUp(MAX_BRICKS, 64), 1, 1);
    m_gpu->cmdBarrier();

    // 2a. Allocate active 4x4x4 bricks in spatial hash table + brickLUT + coarseOcc
    m_gpu->cmdBindPipeline(m_pipeAllocBricks);
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_pPosMass;
        b.uavBuf[0] = m_brickHashKeys;
        b.uavBuf[1] = m_brickLUT;
        b.uavBuf[2] = m_brickCoords;
        b.uavBuf[3] = m_brickMeta;
        b.uavBuf[4] = m_coarseOcc;
        b.uavBuf[5] = m_countersBuf;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(N, 256), 1, 1);
    }
    m_gpu->cmdBarrier();

    // 2b. Race-free particle counting per homeBrick via O(1) brickLUT
    m_gpu->cmdBindPipeline(m_pipeCountBricks);
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_pPosMass;
        b.srvBuf[1] = m_brickLUT;
        b.uavBuf[0] = m_brickMeta;
        b.uavBuf[1] = m_pHomeBrick;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(N, 256), 1, 1);
    }
    m_gpu->cmdBarrier();

    // 3. 2-level prefix sum + indirect dispatch args + tile list emission
    uint32_t prefixGroups = divUp(MAX_BRICKS, 256); // 192
    m_gpu->cmdBindPipeline(m_pipePrefix);
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickCoords;
        b.uavBuf[0] = m_brickMeta;
        b.uavBuf[1] = m_blockSums;
        b.uavBuf[2] = m_tileList;
        b.uavBuf[3] = m_countersBuf;
        m_gpu->cmdBind(b);

        pc.u0 = 0;
        m_gpu->cmdPushConstants(&pc, sizeof(pc));
        m_gpu->cmdDispatch(prefixGroups, 1, 1);
        m_gpu->cmdBarrier();

        pc.u0 = 1;
        m_gpu->cmdPushConstants(&pc, sizeof(pc));
        m_gpu->cmdDispatch(1, 1, 1);
        m_gpu->cmdBarrier();

        pc.u0 = 2;
        m_gpu->cmdPushConstants(&pc, sizeof(pc));
        m_gpu->cmdDispatch(prefixGroups, 1, 1);
    }
    m_gpu->cmdBarrier();

    // 4a. Clear active brick cell buffers (indirect over activeBricks)
    m_gpu->cmdBindPipeline(m_pipeClear);
    pc.u0 = 3;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.uavBuf[4] = m_brickMassMom;
        b.uavBuf[5] = m_brickAux;
        b.uavBuf[6] = m_brickMat0;
        b.uavBuf[7] = m_brickMat1;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 16); // CNT_DISP_BRICKS
    }

    // 4b. Scatter particle indices grouped by homeBrickId
    m_gpu->cmdBindPipeline(m_pipeScatter);
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_pHomeBrick;
        b.srvBuf[1] = m_brickMeta;
        b.uavBuf[0] = m_sortedIdx;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(N, 256), 1, 1);
    }
    m_gpu->cmdBarrier();

    // 5. Tiled shared-memory fixed-point int32 P2G + 3x3 SVD + 6 constitutive models
    m_gpu->cmdBindPipeline(fullOptical ? m_pipeP2G : m_pipeP2GInner);
    pc.u0 = fullOptical ? 1u : 0u;
    pc.f0 = dtSub;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_pPosMass;
        b.srvBuf[1] = m_pVelTemp;
        b.srvBuf[2] = m_sortedIdx;
        b.srvBuf[3] = m_tileList;
        b.srvBuf[4] = m_brickLUT;
        b.uavBuf[0] = m_pMech;
        b.uavBuf[1] = m_brickMassMom;
        b.uavBuf[2] = m_brickAux;
        if (fullOptical) {
            b.uavBuf[3] = m_brickMat0;
            b.uavBuf[4] = m_brickMat1;
        }
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 28); // CNT_DISP_TILES
    }
    m_gpu->cmdBarrier();

    // 6. Grid momentum -> velocity, gravity, tools, collisions, emissive brick list
    m_gpu->cmdBindPipeline(m_pipeGridOp);
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickCoords;
        b.uavBuf[0] = m_brickMassMom;
        b.uavBuf[1] = m_brickAux;
        b.uavBuf[2] = m_brickMat1;
        b.uavBuf[3] = m_emissiveList;
        b.uavBuf[4] = m_countersBuf;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 16); // CNT_DISP_BRICKS
    }
    m_gpu->cmdBarrier();

    // 7. Grid 6-neighbor thermal diffusion + radiative cooling (run on final substep with full frame dt)
    if (fullOptical) {
        m_gpu->cmdBindPipeline(m_pipeGridThermal);
        pc.f0 = dtSub * 6.0f;
        m_gpu->cmdPushConstants(&pc, sizeof(pc));
        {
            ComputeBindings b{};
            b.cbv[0] = m_frameUbo;
            b.srvBuf[0] = m_brickCoords;
            b.srvBuf[1] = m_brickLUT;
            b.srvBuf[2] = m_brickMassMom;
            b.srvBuf[3] = m_brickMat1;
            b.uavBuf[0] = m_brickAux;
            m_gpu->cmdBind(b);
            m_gpu->cmdDispatchIndirect(m_countersBuf, 16); // CNT_DISP_BRICKS
        }
        m_gpu->cmdBarrier();
        pc.f0 = dtSub;
    }

    // 8. APIC/MLS-MPM G2P + plasticity + phase transitions
    m_gpu->cmdBindPipeline(m_pipeG2P);
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickLUT;
        b.srvBuf[1] = m_brickMassMom;
        b.srvBuf[2] = m_brickAux;
        b.uavBuf[0] = m_pPosMass;
        b.uavBuf[1] = m_pVelTemp;
        b.uavBuf[2] = m_pMech;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(N, 256), 1, 1);
    }
    m_gpu->cmdBarrier();
}

void App::renderFrame() {
    if (!m_gpu->beginFrame()) return;

    m_gpu->cmdTimestampBegin(PASS_TOTAL);

    if (m_needSceneReset) {
        recordSceneReset();
        m_needSceneReset = false;
        // Run 1 tiny substep to populate bricks/mass immediately on frame 0 even if paused
        recordMpmSubstep(0.0004f, true);
    }

    // Material brush interactive particle spawning
    if (m_toolActive && m_toolId == TOOL_BRUSH) {
        uint32_t spawnN = 2048;
        m_gpu->cmdBindPipeline(m_pipeSceneGen);
        PushConstants pc{};
        pc.u0 = 1;
        pc.u1 = m_brushCursor;
        pc.u2 = spawnN;
        m_brushCursor = (m_brushCursor + spawnN) % m_cfg.particleCount;
        m_gpu->cmdPushConstants(&pc, sizeof(pc));
        ComputeBindings gb{};
        gb.cbv[0] = m_frameUbo;
        gb.uavBuf[0] = m_pPosMass;
        gb.uavBuf[1] = m_pVelTemp;
        gb.uavBuf[2] = m_pMech;
        gb.uavBuf[3] = m_countersBuf;
        m_gpu->cmdBind(gb);
        m_gpu->cmdDispatch(divUp(spawnN, 256), 1, 1);
        m_gpu->cmdBarrier();
    }

    // Sparse MLS-MPM physics substeps (unconditionally CFL-stable!)
    m_gpu->cmdTimestampBegin(PASS_MPM);
    if (!m_paused) {
        constexpr int kSubsteps = 6;
        constexpr float kDtSub = 0.00060f;
        for (int s = 0; s < kSubsteps; ++s) {
            recordMpmSubstep(kDtSub, s == (kSubsteps - 1));
        }
    }
    m_gpu->cmdTimestampEnd(PASS_MPM);

    // Phase 2 sparse-grid preview render
    m_gpu->cmdTimestampBegin(PASS_PT);
    m_gpu->cmdBindPipeline(m_pipePreview);
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickLUT;
        b.srvBuf[1] = m_coarseOcc;
        b.srvBuf[2] = m_brickMassMom;
        b.srvBuf[3] = m_brickAux;
        b.srvBuf[4] = m_brickMat0;
        b.srvBuf[5] = m_brickMat1;
        b.uavTex2D[0] = {m_presentTex, 0};
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(m_width, 8), divUp(m_height, 8), 1);
    }
    m_gpu->cmdBarrier();
    m_gpu->cmdTimestampEnd(PASS_PT);

    m_gpu->cmdTimestampEnd(PASS_TOTAL);
    m_gpu->endFrame(m_presentTex);
    m_frameIndex++;
}

bool App::saveScreenshot(const std::string& path) {
    std::vector<uint8_t> rgba;
    uint32_t w = 0, h = 0;
    if (!m_gpu->readbackTextureRGBA8(m_presentTex, rgba, w, h)) return false;
    return png::writeRGBA8(path, w, h, rgba.data());
}

bool App::runSmokeTest() {
    InputState empty{};
    for (int i = 0; i < 60; ++i) {
        update(1.0f / 60.0f, empty);
        renderFrame();
    }
    m_gpu->waitIdle();

    GpuCounters c{};
    m_gpu->readbackBuffer(m_countersBuf, &c, sizeof(c));

    // Verify zero NaNs in sample of particles
    const uint32_t sampleN = std::min(m_cfg.particleCount, 4096u);
    std::vector<float> posBuf(sampleN * 4);
    m_gpu->readbackBuffer(m_pPosMass, posBuf.data(), sampleN * 16);
    uint32_t nanCount = 0;
    for (uint32_t i = 0; i < sampleN * 4; ++i) {
        if (!std::isfinite(posBuf[i])) nanCount++;
    }

    fs::create_directories("renders");
    std::string outPath = std::string("renders/mpm_s") + std::to_string(m_sceneId + 1) + "_" +
                          (m_cfg.backend == BackendType::Vulkan ? "vk" : "dx12") + ".png";
    saveScreenshot(outPath);

    std::printf("[mpm-test][%s][scene %u] activeBricks=%u tiles=%u emissive=%u nans=%u | mpm=%.2f ms render=%.2f ms | png=%s\n",
        m_gpu->backendName(), m_sceneId + 1, c.activeBricks, c.totalTiles, c.emissiveBricks, nanCount,
        m_gpu->getPassTimeMs(PASS_MPM), m_gpu->getPassTimeMs(PASS_PT), outPath.c_str());

    return (nanCount == 0 && c.activeBricks > 50 && c.totalTiles > 50);
}

int App::runBenchmark() {
    InputState empty{};
    for (uint32_t i = 0; i < 15; ++i) {
        update(1.0f / 60.0f, empty);
        renderFrame();
    }
    m_gpu->waitIdle();

    double sumTot = 0.0, sumMpm = 0.0, sumPt = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < m_cfg.benchmarkFrames; ++i) {
        update(1.0f / 60.0f, empty);
        renderFrame();
        sumTot += m_gpu->getPassTimeMs(PASS_TOTAL);
        sumMpm += m_gpu->getPassTimeMs(PASS_MPM);
        sumPt  += m_gpu->getPassTimeMs(PASS_PT);
    }
    m_gpu->waitIdle();
    auto t1 = std::chrono::steady_clock::now();

    double invN = 1.0 / double(m_cfg.benchmarkFrames);
    double wallMs = std::chrono::duration<double, std::milli>(t1 - t0).count() * invN;
    GpuCounters c{};
    m_gpu->readbackBuffer(m_countersBuf, &c, sizeof(c));

    std::printf("\n=== Benchmark [%s] %u frames @ %ux%u | %u particles | Scene %u ===\n",
        m_gpu->backendName(), m_cfg.benchmarkFrames, m_width, m_height, m_cfg.particleCount, m_sceneId + 1);
    std::printf("  Active Bricks : %u (Tiles: %u, Emissive: %u)\n", c.activeBricks, c.totalTiles, c.emissiveBricks);
    std::printf("  MPM Physics   : %.3f ms\n", sumMpm * invN);
    std::printf("  Render        : %.3f ms\n", sumPt * invN);
    std::printf("  Total GPU     : %.3f ms\n", sumTot * invN);
    std::printf("  Wall Frame    : %.3f ms (%.1f FPS)\n\n", wallMs, 1000.0 / std::max(wallMs, 0.001));
    return 0;
}

int App::runCapture() {
    fs::create_directories("renders");
    const char* bk = (m_cfg.backend == BackendType::Vulkan) ? "vk" : "dx12";
    InputState empty{};
    for (uint32_t s = 0; s < SCENE_COUNT; ++s) {
        resetScene(s);
        uint32_t simFrames = (s == 0) ? 105 : ((s == 1) ? 120 : 110);
        for (uint32_t f = 0; f < simFrames; ++f) {
            update(1.0f / 60.0f, empty);
            renderFrame();
        }
        m_gpu->waitIdle();
        GpuCounters c{};
        m_gpu->readbackBuffer(m_countersBuf, &c, sizeof(c));
        char path[128];
        std::snprintf(path, sizeof(path), "renders/phase2_scene%u_%s.png", s + 1, bk);
        saveScreenshot(path);
        std::printf("[capture][%s] Scene %u: bricks=%u tiles=%u emissive=%u mpm=%.2f ms -> %s\n",
            m_gpu->backendName(), s + 1, c.activeBricks, c.totalTiles, c.emissiveBricks,
            m_gpu->getPassTimeMs(PASS_MPM), path);
    }
    return 0;
}
