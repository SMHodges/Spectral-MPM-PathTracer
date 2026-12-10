#pragma once
#include "camera.h"
#include "gpu.h"
#include "sim_types.h"

#include <memory>
#include <string>

enum GpuTimerPass : uint32_t {
    PASS_TOTAL   = 0,
    PASS_MPM     = 1,
    PASS_SDF     = 2,
    PASS_CAUSTIC = 3,
    PASS_PT      = 4,
    PASS_DENOISE = 5,
    PASS_POST    = 6,
    PASS_COUNT   = 7
};

struct AppConfig {
    BackendType backend         = BackendType::DX12;
    uint32_t    width           = 1920;
    uint32_t    height          = 1080;
    uint32_t    sceneId         = SCENE_SHATTER_LAB;
    uint32_t    particleCount   = DEFAULT_PARTICLES;
    uint32_t    benchmarkFrames = 0;
    bool        captureMode     = false;
    bool        smokeTest       = false;
    bool        vsync           = false;
    std::string shaderDir       = "build";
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
    void recordSceneReset();
    void recordMpmSubstep(float dtSub, bool fullOptical);
    void recordFieldReconstruct();
    void recordCaustics();
    void recordPathTraceAndDenoise();

    AppConfig m_cfg{};
    std::unique_ptr<GpuDevice> m_gpu;
    Camera m_cam{};

    // Uniforms & counters
    BufferHandle m_frameUbo{};
    BufferHandle m_countersBuf{};
    BufferHandle m_countersReadback{};

    // SoA Particle buffers
    BufferHandle m_pPosMass{};
    BufferHandle m_pVelTemp{};
    BufferHandle m_pMech{};
    BufferHandle m_pHomeBrick{};
    BufferHandle m_sortedIdx{};

    // Sparse brick grid & hash buffers
    BufferHandle m_brickHashKeys{};
    BufferHandle m_brickLUT{};
    BufferHandle m_brickCoords{};
    BufferHandle m_brickMeta{};
    BufferHandle m_blockSums{};
    BufferHandle m_tileList{};
    BufferHandle m_coarseOcc{};
    BufferHandle m_emissiveList{};

    // Sparse brick cell buffers (MAX_BRICKS * 64)
    BufferHandle  m_brickMassMom{};
    BufferHandle  m_brickAux{};
    BufferHandle  m_brickMat0{};
    BufferHandle  m_brickMat1{};
    BufferHandle  m_brickSDF{};
    BufferHandle  m_brickOpt{};
    TextureHandle m_texSdf3D{}; // Hardware-filtered 256x160x256 R16F 3D narrow-band SDF texture!

    // Caustic photon hash grid buffers
    BufferHandle m_photonKeys{};
    BufferHandle m_photonCurr{};
    BufferHandle m_photonHist{};

    // Resolution-dependent ReSTIR DI reservoirs & render targets
    BufferHandle  m_resBuf[2]{};
    TextureHandle m_texRawDiff{};
    TextureHandle m_texRawSpec{};
    TextureHandle m_texGBuf0[2]{};
    TextureHandle m_texGBuf1{};
    TextureHandle m_texHistDiff[2]{};
    TextureHandle m_texHistSpec[2]{};
    TextureHandle m_texAtrousDiff{};
    TextureHandle m_texAtrousSpec{};
    TextureHandle m_texMoments[2]{};
    TextureHandle m_texBloom{};
    TextureHandle m_presentTex{};
    uint32_t      m_bloomMips = 5;

    // Compute pipelines
    PipelineHandle m_pipeSceneGen{};
    PipelineHandle m_pipeClear{};
    PipelineHandle m_pipeAllocBricks{};
    PipelineHandle m_pipeCountBricks{};
    PipelineHandle m_pipePrefix{};
    PipelineHandle m_pipeScatter{};
    PipelineHandle m_pipeP2GInner{};
    PipelineHandle m_pipeP2G{};
    PipelineHandle m_pipeGridOp{};
    PipelineHandle m_pipeGridThermal{};
    PipelineHandle m_pipeG2P{};
    PipelineHandle m_pipeFieldRecon{};
    PipelineHandle m_pipeCaustics{};
    PipelineHandle m_pipeSpectralPT{};
    PipelineHandle m_pipeSvgfTemporal{};
    PipelineHandle m_pipeSvgfAtrous{};
    PipelineHandle m_pipeBloom{};
    PipelineHandle m_pipeTonemapHud{};

    // Simulation & UI state
    uint32_t m_width = 1920;
    uint32_t m_height = 1080;
    uint32_t m_frameIndex = 0;
    uint32_t m_sceneId = SCENE_SHATTER_LAB;
    uint32_t m_debugView = VIEW_FINAL;
    uint32_t m_toolId = TOOL_BLAST;
    uint32_t m_toolMat = MAT_GLASS;
    uint32_t m_diagMode = 0;
    uint32_t m_brushCursor = 0;

    float m_toolRadius = 0.45f;
    float m_sunAzimuth = 0.62f;
    float m_sunElevation = 0.68f;
    float m_simTime = 0.0f;
    float m_exposure = 1.05f;
    float m_fpsSmooth = 60.0f;
    float m_frameMsSmooth = 16.6f;

    Vec3  m_toolWorldPos{0.0f, 1.0f, 0.0f};
    Vec3  m_toolRayDir{0.0f, 0.0f, -1.0f};
    uint32_t m_mousePxX = 0;
    uint32_t m_mousePxY = 0;
    float m_lastMpmMs = 0.0f;
    bool  m_toolActive = false;

    bool m_polarizer = false;
    bool m_zeroG = false;
    bool m_paused = false;
    bool m_showHud = true;
    bool m_resetAccum = true;
    bool m_needSceneReset = true;
    bool m_quit = false;
    bool m_toggleFullscreen = false;
    uint32_t m_screenshotCounter = 0;
};
