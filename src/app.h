#pragma once
#include "camera.h"
#include "gpu.h"
#include "sim_types.h"

#include <memory>
#include <string>

struct AppConfig {
    BackendType backend       = BackendType::DX12;
    uint32_t    width         = 1920;
    uint32_t    height        = 1080;
    uint32_t    sceneId       = SCENE_SHATTER_LAB;
    uint32_t    particleCount = DEFAULT_PARTICLES;
    uint32_t    benchmarkFrames = 0; // >0 runs headless benchmark and exits
    bool        captureMode   = false;
    bool        smokeTest     = false;
    bool        vsync         = false;
    std::string shaderDir     = "build";
};

struct InputState {
    bool  keys[256] = {};
    bool  mouseRight = false;
    bool  mouseLeft = false;
    float mouseX = 0.0f;
    float mouseY = 0.0f;
    float mouseDeltaX = 0.0f;
    float mouseDeltaY = 0.0f;
    float wheelDelta = 0.0f;
};

class App {
public:
    bool init(const AppConfig& cfg, WindowHandle hwnd);
    void shutdown();
    void resize(uint32_t width, uint32_t height);

    void onKeyDown(uint32_t vkCode);
    void update(float dtSec, const InputState& input);
    void renderFrame();

    bool runSmokeTest();
    int  runBenchmark();
    int  runCapture();
    bool saveScreenshot(const std::string& path);

    bool shouldQuit() const { return m_quit; }
    bool isFullscreenRequested() const { return m_toggleFullscreen; }
    void clearFullscreenRequest() { m_toggleFullscreen = false; }

private:
    void createResolutionTargets();
    void destroyResolutionTargets();
    void resetScene(uint32_t sceneId);
    void updateFrameUniforms(float dtSec);

    AppConfig m_cfg{};
    std::unique_ptr<GpuDevice> m_gpu;
    Camera m_cam{};

    // Buffers & textures
    BufferHandle  m_frameUbo{};
    BufferHandle  m_countersBuf{};
    TextureHandle m_presentTex{};
    PipelineHandle m_smokePipe{};

    // Simulation & UI state
    uint32_t m_width = 1920;
    uint32_t m_height = 1080;
    uint32_t m_frameIndex = 0;
    uint32_t m_sceneId = SCENE_SHATTER_LAB;
    uint32_t m_debugView = VIEW_FINAL;
    uint32_t m_toolId = TOOL_BLAST;
    uint32_t m_toolMat = MAT_GLASS;
    uint32_t m_diagMode = 0;
    float    m_toolRadius = 0.45f;
    float    m_sunAzimuth = 0.65f;
    float    m_sunElevation = 0.72f;
    float    m_simTime = 0.0f;
    float    m_exposure = 1.0f;
    float    m_fpsSmooth = 60.0f;
    float    m_frameMsSmooth = 16.6f;

    bool m_polarizer = false;
    bool m_zeroG = false;
    bool m_paused = false;
    bool m_showHud = true;
    bool m_resetAccum = true;
    bool m_quit = false;
    bool m_toggleFullscreen = false;
    uint32_t m_screenshotCounter = 0;
};
