#include "app.h"
#include "png_writer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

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

    std::printf("[%s] Adapter: %s (%ux%u)\n", m_gpu->backendName(), m_gpu->adapterName(), m_width, m_height);

    m_frameUbo = m_gpu->createBuffer({sizeof(FrameUniforms), 0, BufferUsage::Uniform, false, "frame_ubo"});
    m_countersBuf = m_gpu->createBuffer({sizeof(GpuCounters), 0, BufferUsage::Device, true, "gpu_counters"});
    if (!m_frameUbo || !m_countersBuf) return false;

    GpuCounters zeroC{};
    m_gpu->uploadBuffer(m_countersBuf, &zeroC, sizeof(zeroC));

    m_smokePipe = m_gpu->createComputePipeline("smoke_test");
    if (!m_smokePipe) return false;

    createResolutionTargets();
    resetScene(m_sceneId);
    return true;
}

void App::shutdown() {
    if (!m_gpu) return;
    m_gpu->waitIdle();
    destroyResolutionTargets();
    m_gpu->destroyPipeline(m_smokePipe);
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
    if (m_sceneId == SCENE_SHATTER_LAB) {
        m_cam.setLookAt({0.0f, 2.15f, 5.2f}, {0.0f, 1.05f, 0.0f});
        m_sunAzimuth = 0.62f;
        m_sunElevation = 0.68f;
    } else if (m_sceneId == SCENE_MOLTEN_ICE) {
        m_cam.setLookAt({-3.6f, 2.4f, 4.3f}, {0.0f, 0.9f, 0.0f});
        m_sunAzimuth = -0.85f;
        m_sunElevation = 0.58f;
    } else {
        m_cam.setLookAt({0.0f, 2.8f, 5.4f}, {0.0f, 0.75f, 0.0f});
        m_sunAzimuth = 0.45f;
        m_sunElevation = 0.92f;
    }
}

void App::onKeyDown(uint32_t vk) {
    switch (vk) {
        case 0x1B: m_quit = true; break;                        // Esc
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
        case 0xBC: m_toolMat = (m_toolMat + MAT_COUNT - 1) % MAT_COUNT; break; // ','
        case 0xBE: m_toolMat = (m_toolMat + 1) % MAT_COUNT; break;             // '.'
        case 0xDB: m_toolRadius = std::max(0.15f, m_toolRadius - 0.08f); break; // '['
        case 0xDD: m_toolRadius = std::min(1.80f, m_toolRadius + 0.08f); break; // ']'
        case 0x09: m_cam.toggleMode(); break;                   // Tab
        case 'C':
        case 0x71: {                                            // F2
            fs::create_directories("renders");
            char buf[128];
            std::snprintf(buf, sizeof(buf), "renders/capture_%03u.png", ++m_screenshotCounter);
            if (saveScreenshot(buf)) std::printf("Saved screenshot: %s\n", buf);
            break;
        }
        case 0x7A: m_toggleFullscreen = true; break;            // F11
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

    float spd = (in.keys[0x10] ? 6.0f : 2.5f) * dt; // Shift boosts speed
    float fwd = (in.keys['W'] ? 1.0f : 0.0f) - (in.keys['S'] ? 1.0f : 0.0f);
    float str = (in.keys['D'] ? 1.0f : 0.0f) - (in.keys['A'] ? 1.0f : 0.0f);
    float vrt = (in.keys['E'] ? 1.0f : 0.0f) - (in.keys['Q'] ? 1.0f : 0.0f);
    if (fwd != 0.0f || str != 0.0f || vrt != 0.0f) {
        m_cam.moveFly(fwd, str, vrt, spd);
    }

    // Sun rotation (Arrows / U / J)
    if (in.keys[0x25]) m_sunAzimuth -= 1.2f * dt; // Left
    if (in.keys[0x27]) m_sunAzimuth += 1.2f * dt; // Right
    if (in.keys[0x26] || in.keys['U']) m_sunElevation = std::min(1.48f, m_sunElevation + 0.9f * dt);
    if (in.keys[0x28] || in.keys['J']) m_sunElevation = std::max(0.12f, m_sunElevation - 0.9f * dt);

    if (!m_paused) {
        m_simTime += dt;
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

    u.toolId = m_toolId;
    u.toolMat = m_toolMat;
    u.toolPos[3] = m_toolRadius;
    u.diagMode = m_diagMode;

    u.fps = m_fpsSmooth;
    u.frameMs = m_frameMsSmooth;
    u.renderMs = float(m_gpu->getPassTimeMs(0));
    u.exposure = m_exposure;
    u.backendId = (m_gpu->backendType() == BackendType::Vulkan) ? 1u : 0u;
    u.resetAccum = m_resetAccum ? 1u : 0u;
    m_resetAccum = false;

    std::memcpy(m_gpu->mapBuffer(m_frameUbo), &u, sizeof(u));
}

void App::renderFrame() {
    if (!m_gpu->beginFrame()) return;

    m_gpu->cmdTimestampBegin(0);
    m_gpu->cmdBindPipeline(m_smokePipe);
    PushConstants pc{};
    pc.u0 = m_frameIndex;
    pc.f0 = 0.25f;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));

    ComputeBindings b{};
    b.cbv[0] = m_frameUbo;
    b.uavBuf[0] = m_countersBuf;
    b.uavTex2D[0] = {m_presentTex, 0};
    m_gpu->cmdBind(b);
    m_gpu->cmdDispatch((m_width + 7) / 8, (m_height + 7) / 8, 1);
    m_gpu->cmdBarrier();
    m_gpu->cmdTimestampEnd(0);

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
    for (int i = 0; i < 4; ++i) {
        update(1.0f / 60.0f, empty);
        renderFrame();
    }
    m_gpu->waitIdle();

    GpuCounters c{};
    if (!m_gpu->readbackBuffer(m_countersBuf, &c, sizeof(c))) {
        std::fprintf(stderr, "[smoke] counter readback failed\n");
        return false;
    }
    if (c.activeBricks != 4) {
        std::fprintf(stderr, "[smoke] atomic counter mismatch: got %u expected 4\n", c.activeBricks);
        return false;
    }

    fs::create_directories("renders");
    std::string outPath = std::string("renders/smoke_") + (m_cfg.backend == BackendType::Vulkan ? "vk" : "dx12") + ".png";
    if (!saveScreenshot(outPath)) {
        std::fprintf(stderr, "[smoke] PNG capture failed\n");
        return false;
    }
    std::printf("[smoke][%s] PASS (atomic=%u, pass=%.3f ms, png=%s)\n",
        m_gpu->backendName(), c.activeBricks, m_gpu->getPassTimeMs(0), outPath.c_str());
    return true;
}

int App::runBenchmark() {
    InputState empty{};
    // Warmup
    for (uint32_t i = 0; i < 10; ++i) {
        update(1.0f / 60.0f, empty);
        renderFrame();
    }
    m_gpu->waitIdle();

    double sumPass = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < m_cfg.benchmarkFrames; ++i) {
        update(1.0f / 60.0f, empty);
        renderFrame();
        sumPass += m_gpu->getPassTimeMs(0);
    }
    m_gpu->waitIdle();
    auto t1 = std::chrono::steady_clock::now();
    double wallMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(m_cfg.benchmarkFrames);
    double gpuMs = sumPass / double(m_cfg.benchmarkFrames);
    std::printf("[benchmark][%s] %u frames @ %ux%u | wall=%.3f ms (%.1f FPS) | gpu=%.3f ms\n",
        m_gpu->backendName(), m_cfg.benchmarkFrames, m_width, m_height, wallMs, 1000.0 / std::max(wallMs, 0.001), gpuMs);
    return 0;
}

int App::runCapture() {
    return runSmokeTest() ? 0 : 1;
}
