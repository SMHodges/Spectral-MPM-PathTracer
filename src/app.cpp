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
    gd.headless = (hwnd == nullptr) || cfg.benchmarkFrames > 0 || cfg.recordFrames > 0 || cfg.captureMode || cfg.smokeTest;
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
    const uint64_t F = uint64_t(MAX_BRICKS) * FINE_BRICK_CELLS;

    m_frameUbo         = m_gpu->createBuffer({sizeof(FrameUniforms), 0, BufferUsage::Uniform, false, "frame_ubo"});
    m_countersBuf      = m_gpu->createBuffer({sizeof(GpuCounters), 0, BufferUsage::Device, true, "gpu_counters"});
    m_countersReadback = m_gpu->createBuffer({sizeof(GpuCounters), 0, BufferUsage::Readback, false, "counters_rb"});

    // SoA particle buffers
    m_pPosMass   = m_gpu->createBuffer({N * 16, 16, BufferUsage::Device, false, "p_pos_mass"});
    m_pVelTemp   = m_gpu->createBuffer({N * 16, 16, BufferUsage::Device, false, "p_vel_temp"});
    m_pMech      = m_gpu->createBuffer({N * sizeof(ParticleMech), sizeof(ParticleMech), BufferUsage::Device, false, "p_mech"});
    m_pHomeBrick = m_gpu->createBuffer({N * 8,  8,  BufferUsage::Device, false, "p_home_brick"});
    m_sortedIdx  = m_gpu->createBuffer({N * 4,  4,  BufferUsage::Device, false, "sorted_idx"});

    // Sparse brick grid structures
    m_brickHashKeys    = m_gpu->createBuffer({uint64_t(BRICK_HASH_SIZE) * 4, 4, BufferUsage::Device, false, "brick_hash_keys"});
    m_brickLUT         = m_gpu->createBuffer({uint64_t(BRICK_LUT_SIZE) * 4,  4, BufferUsage::Device, false, "brick_lut"});
    m_brickCoords      = m_gpu->createBuffer({uint64_t(MAX_BRICKS) * 4,      4, BufferUsage::Device, false, "brick_coords"});
    m_prevRenderBricks = m_gpu->createBuffer({uint64_t(MAX_BRICKS) * 4,      4, BufferUsage::Device, false, "prev_render_bricks"});
    m_brickMeta        = m_gpu->createBuffer({uint64_t(MAX_BRICKS) * 16,     16, BufferUsage::Device, false, "brick_meta"});
    m_blockSums        = m_gpu->createBuffer({256 * 8,                       8,  BufferUsage::Device, false, "block_sums"});
    m_tileList         = m_gpu->createBuffer({uint64_t(MAX_TILES) * 16,      16, BufferUsage::Device, false, "tile_list"});
    m_coarseOcc        = m_gpu->createBuffer({uint64_t(COARSE_COUNT) * 8,    8,  BufferUsage::Device, false, "coarse_occ"});
    m_emissiveList     = m_gpu->createBuffer({uint64_t(MAX_EMISSIVE_BRICKS) * 16, 16, BufferUsage::Device, false, "emissive_list"});

    // Sparse cell arrays + 2x Super-Res 512x320x512 SDF
    m_brickMassMom = m_gpu->createBuffer({C * 16, 16, BufferUsage::Device, false, "brick_mass_mom"});
    m_brickAux     = m_gpu->createBuffer({C * 16, 16, BufferUsage::Device, false, "brick_aux"});
    m_brickMat0    = m_gpu->createBuffer({C * 16, 16, BufferUsage::Device, false, "brick_mat0"});
    m_brickMat1    = m_gpu->createBuffer({C * 16, 16, BufferUsage::Device, false, "brick_mat1"});
    m_brickOpt     = m_gpu->createBuffer({C * 16, 16, BufferUsage::Device, false, "brick_opt"});
    m_fineDens     = m_gpu->createBuffer({F * 4,  4,  BufferUsage::Device, false, "fine_dens"});
    m_fineShard    = m_gpu->createBuffer({F * 4,  4,  BufferUsage::Device, false, "fine_shard"});
    m_fineSdfTmp   = m_gpu->createBuffer({F * 4,  4,  BufferUsage::Device, false, "fine_sdf_tmp"});
    m_texSdf3D     = m_gpu->createTexture({FINE_X, FINE_Y, FINE_Z, 1, TextureFormat::R16F, "sdf_3d_512_r16f"});

    // Caustic spatial hash grid + 3D volumetric scattering grid + 131K secondary ballistic particles
    m_photonKeys = m_gpu->createBuffer({uint64_t(PHOTON_HASH_SIZE) * 4,  4,  BufferUsage::Device, false, "photon_keys"});
    m_photonCurr = m_gpu->createBuffer({uint64_t(PHOTON_HASH_SIZE) * 16, 16, BufferUsage::Device, false, "photon_curr"});
    m_photonHist = m_gpu->createBuffer({uint64_t(PHOTON_HASH_SIZE) * 16, 16, BufferUsage::Device, false, "photon_hist"});
    m_volCurr    = m_gpu->createBuffer({uint64_t(VOL_CELLS) * 16,        16, BufferUsage::Device, false, "vol_curr"});
    m_texVol3D   = m_gpu->createTexture({VOL_X, VOL_Y, VOL_Z, 1, TextureFormat::RGBA16F, "vol_3d_rgba16f"});
    m_secPosLife = m_gpu->createBuffer({uint64_t(MAX_SEC_PARTICLES) * 16, 16, BufferUsage::Device, false, "sec_pos_life"});
    m_secVelType = m_gpu->createBuffer({uint64_t(MAX_SEC_PARTICLES) * 16, 16, BufferUsage::Device, false, "sec_vel_type"});

    if (!m_frameUbo || !m_countersBuf || !m_pPosMass || !m_pMech || !m_brickMassMom ||
        !m_brickOpt || !m_fineDens || !m_fineShard || !m_fineSdfTmp || !m_texSdf3D || !m_photonHist ||
        !m_volCurr || !m_texVol3D || !m_secPosLife || !m_secVelType) {
        std::fprintf(stderr, "Failed to allocate GPU buffers\n");
        return false;
    }

    GpuCounters zeroC{};
    zeroC.dispPrevRender[0] = 1;
    zeroC.dispPrevRender[1] = 1;
    zeroC.dispPrevRender[2] = 1;
    m_gpu->uploadBuffer(m_countersBuf, &zeroC, sizeof(zeroC));
    std::memset(m_gpu->mapBuffer(m_countersReadback), 0, sizeof(GpuCounters));

    // Create compute pipelines
    m_pipeSceneGen     = m_gpu->createComputePipeline("scene_gen");
    m_pipeClear        = m_gpu->createComputePipeline("mpm_clear");
    m_pipeAllocBricks  = m_gpu->createComputePipeline("mpm_alloc_bricks");
    m_pipeCountBricks  = m_gpu->createComputePipeline("mpm_count_bricks");
    m_pipePrefix       = m_gpu->createComputePipeline("mpm_prefix");
    m_pipeScatter      = m_gpu->createComputePipeline("mpm_scatter");
    m_pipeP2GInner     = m_gpu->createComputePipeline("mpm_p2g_inner");
    m_pipeP2G          = m_gpu->createComputePipeline("mpm_p2g");
    m_pipeGridOp       = m_gpu->createComputePipeline("mpm_grid_op");
    m_pipeGridThermal  = m_gpu->createComputePipeline("mpm_grid_thermal");
    m_pipeG2P          = m_gpu->createComputePipeline("mpm_g2p");
    m_pipeFineSplat    = m_gpu->createComputePipeline("fine_splat");
    m_pipeFieldRecon   = m_gpu->createComputePipeline("field_reconstruct");
    m_pipeCaustics     = m_gpu->createComputePipeline("caustic_photons");
    m_pipeSecParticles = m_gpu->createComputePipeline("sec_particles");
    m_pipeVolResolve   = m_gpu->createComputePipeline("vol_resolve");
    m_pipeVolMarch     = m_gpu->createComputePipeline("vol_march");
    m_pipeSpectralPT   = m_gpu->createComputePipeline("spectral_pt");
    m_pipeSvgfTemporal = m_gpu->createComputePipeline("svgf_temporal");
    m_pipeSvgfAtrous   = m_gpu->createComputePipeline("svgf_atrous");
    m_pipeBloom        = m_gpu->createComputePipeline("bloom");
    m_pipeTonemapHud   = m_gpu->createComputePipeline("tonemap_hud");

    if (!m_pipeSceneGen || !m_pipeClear || !m_pipeAllocBricks || !m_pipeCountBricks ||
        !m_pipePrefix || !m_pipeScatter || !m_pipeP2GInner || !m_pipeP2G || !m_pipeGridOp ||
        !m_pipeGridThermal || !m_pipeG2P || !m_pipeFineSplat || !m_pipeFieldRecon ||
        !m_pipeCaustics || !m_pipeSecParticles || !m_pipeVolResolve || !m_pipeVolMarch ||
        !m_pipeSpectralPT || !m_pipeSvgfTemporal || !m_pipeSvgfAtrous ||
        !m_pipeBloom || !m_pipeTonemapHud) {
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

    m_gpu->destroyPipeline(m_pipeTonemapHud);
    m_gpu->destroyPipeline(m_pipeBloom);
    m_gpu->destroyPipeline(m_pipeSvgfAtrous);
    m_gpu->destroyPipeline(m_pipeSvgfTemporal);
    m_gpu->destroyPipeline(m_pipeSpectralPT);
    m_gpu->destroyPipeline(m_pipeVolMarch);
    m_gpu->destroyPipeline(m_pipeVolResolve);
    m_gpu->destroyPipeline(m_pipeSecParticles);
    m_gpu->destroyPipeline(m_pipeCaustics);
    m_gpu->destroyPipeline(m_pipeFieldRecon);
    m_gpu->destroyPipeline(m_pipeFineSplat);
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

    m_gpu->destroyBuffer(m_secVelType);
    m_gpu->destroyBuffer(m_secPosLife);
    m_gpu->destroyTexture(m_texVol3D);
    m_gpu->destroyBuffer(m_volCurr);
    m_gpu->destroyBuffer(m_photonHist);
    m_gpu->destroyBuffer(m_photonCurr);
    m_gpu->destroyBuffer(m_photonKeys);
    m_gpu->destroyTexture(m_texSdf3D);
    m_gpu->destroyBuffer(m_fineSdfTmp);
    m_gpu->destroyBuffer(m_fineShard);
    m_gpu->destroyBuffer(m_fineDens);
    m_gpu->destroyBuffer(m_brickOpt);
    m_gpu->destroyBuffer(m_brickMat1);
    m_gpu->destroyBuffer(m_brickMat0);
    m_gpu->destroyBuffer(m_brickAux);
    m_gpu->destroyBuffer(m_brickMassMom);
    m_gpu->destroyBuffer(m_emissiveList);
    m_gpu->destroyBuffer(m_coarseOcc);
    m_gpu->destroyBuffer(m_tileList);
    m_gpu->destroyBuffer(m_blockSums);
    m_gpu->destroyBuffer(m_brickMeta);
    m_gpu->destroyBuffer(m_prevRenderBricks);
    m_gpu->destroyBuffer(m_brickCoords);
    m_gpu->destroyBuffer(m_brickLUT);
    m_gpu->destroyBuffer(m_brickHashKeys);
    m_gpu->destroyBuffer(m_sortedIdx);
    m_gpu->destroyBuffer(m_pHomeBrick);
    m_gpu->destroyBuffer(m_pMech);
    m_gpu->destroyBuffer(m_pVelTemp);
    m_gpu->destroyBuffer(m_pPosMass);
    m_gpu->destroyBuffer(m_countersReadback);
    m_gpu->destroyBuffer(m_countersBuf);
    m_gpu->destroyBuffer(m_frameUbo);

    m_gpu->shutdown();
    m_gpu.reset();
}

void App::createResolutionTargets() {
    uint64_t pxCount = uint64_t(m_width) * m_height;
    m_resBuf[0] = m_gpu->createBuffer({pxCount * 16, 16, BufferUsage::Device, false, "res_a"});
    m_resBuf[1] = m_gpu->createBuffer({pxCount * 16, 16, BufferUsage::Device, false, "res_b"});

    m_texRawDiff    = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "raw_diff"});
    m_texRawSpec    = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "raw_spec"});
    m_texAlbedo     = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "albedo_4k"});
    m_texGBuf0[0]   = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "gbuf0_a"});
    m_texGBuf0[1]   = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "gbuf0_b"});
    m_texGBuf1      = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "gbuf1"});
    m_texHistDiff[0]= m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "hist_diff_a"});
    m_texHistDiff[1]= m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "hist_diff_b"});
    m_texHistSpec[0]= m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "hist_spec_a"});
    m_texHistSpec[1]= m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "hist_spec_b"});
    m_texAtrousDiff = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "atrous_diff"});
    m_texAtrousSpec = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA16F, "atrous_spec"});
    m_texMoments[0] = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RG16F,   "mom_a"});
    m_texMoments[1] = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RG16F,   "mom_b"});

    uint32_t hw = std::max(16u, divUp(m_width, 2));
    uint32_t hh = std::max(16u, divUp(m_height, 2));
    m_texVolScatter = m_gpu->createTexture({hw, hh, 1, 1, TextureFormat::RGBA16F, "vol_scatter"});

    uint32_t bw = std::max(16u, m_width / 2);
    uint32_t bh = std::max(16u, m_height / 2);
    m_bloomMips = 5;
    while (m_bloomMips > 1 && ((bw >> (m_bloomMips - 1)) < 4 || (bh >> (m_bloomMips - 1)) < 4)) m_bloomMips--;
    m_texBloom   = m_gpu->createTexture({bw, bh, 1, m_bloomMips, TextureFormat::RGBA16F, "bloom"});
    m_presentTex = m_gpu->createTexture({m_width, m_height, 1, 1, TextureFormat::RGBA8_UNORM, "present_tex"});
}

void App::destroyResolutionTargets() {
    auto dt = [&](TextureHandle& h) { if (h) { m_gpu->destroyTexture(h); h = {}; } };
    auto db = [&](BufferHandle& h)  { if (h) { m_gpu->destroyBuffer(h); h = {}; } };
    dt(m_presentTex);
    dt(m_texBloom);
    dt(m_texVolScatter);
    dt(m_texMoments[1]); dt(m_texMoments[0]);
    dt(m_texAtrousSpec); dt(m_texAtrousDiff);
    dt(m_texHistSpec[1]); dt(m_texHistSpec[0]);
    dt(m_texHistDiff[1]); dt(m_texHistDiff[0]);
    dt(m_texGBuf1);
    dt(m_texGBuf0[1]); dt(m_texGBuf0[0]);
    dt(m_texAlbedo);
    dt(m_texRawSpec); dt(m_texRawDiff);
    db(m_resBuf[1]); db(m_resBuf[0]);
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
    m_pourCursor = 0;
    if (m_sceneId == SCENE_SHATTER_LAB) {
        m_cam.setLookAt({0.15f, 1.95f, 4.45f}, {-0.10f, 0.85f, -0.10f});
        m_sunAzimuth = 0.82f;
        m_sunElevation = 0.64f;
    } else if (m_sceneId == SCENE_MOLTEN_ICE) {
        m_cam.setLookAt({-2.95f, 2.10f, 3.70f}, {0.0f, 0.90f, 0.0f});
        m_sunAzimuth = -0.92f;
        m_sunElevation = 0.56f;
    } else {
        m_cam.setLookAt({0.25f, 2.45f, 4.65f}, {0.05f, 0.65f, 0.0f});
        m_sunAzimuth = 0.42f;
        m_sunElevation = 1.05f;
    }
}

void App::onKeyDown(uint32_t vk) {
    switch (vk) {
        case 0x1B: m_quit = true; break;
        case '1':  resetScene(SCENE_SHATTER_LAB); break;
        case '2':  resetScene(SCENE_MOLTEN_ICE); break;
        case '3':  resetScene(SCENE_WAVE_TANK); break;
        case 'V':  m_debugView = (m_debugView + 1) % VIEW_COUNT; m_resetAccum = true; break;
        case 'N':  m_diagMode = (m_diagMode + 1) % 4; break;
        case 'O':  m_polarizerMode = (m_polarizerMode + 1) % POL_COUNT; m_resetAccum = true; break;
        case 'Z':
        case 0x20: m_bulletTime = !m_bulletTime; break; // Z or Space toggles 0.15x bullet-time!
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

    m_mousePxX = std::clamp(uint32_t(std::max(0.0f, in.mouseX)), 0u, m_width - 1u);
    m_mousePxY = std::clamp(uint32_t(std::max(0.0f, in.mouseY)), 0u, m_height - 1u);

    // Interactively follow cursor with Magic-Lens Polariscope when mouse moves inside window
    if (m_polarizerMode == POL_LENS && (in.mouseX > 1.0f || in.mouseY > 1.0f)) {
        m_lensPosX = std::clamp(in.mouseX / float(m_width), 0.05f, 0.95f);
        m_lensPosY = std::clamp(in.mouseY / float(m_height), 0.05f, 0.95f);
    }

    m_toolActive = in.mouseLeft;
    if (m_toolActive) {
        float aspect = float(m_width) / float(m_height);
        float ndcX = (in.mouseX / float(m_width)) * 2.0f - 1.0f;
        float ndcY = 1.0f - (in.mouseY / float(m_height)) * 2.0f;
        m_toolRayDir = m_cam.screenRayDir(ndcX, ndcY, aspect);

        GpuCounters prevCnt{};
        if (void* ptr = m_gpu->mapBuffer(m_countersReadback)) {
            std::memcpy(&prevCnt, ptr, sizeof(prevCnt));
        }
        if (prevCnt.pickPos[3] > 0.15f && prevCnt.pickPos[3] < 16.0f &&
            std::isfinite(prevCnt.pickPos[0]) && std::isfinite(prevCnt.pickPos[1]) && std::isfinite(prevCnt.pickPos[2])) {
            m_toolWorldPos = Vec3{prevCnt.pickPos[0], std::max(0.22f, prevCnt.pickPos[1]), prevCnt.pickPos[2]};
        } else {
            float dist = std::clamp(dot(m_cam.target - m_cam.pos, m_cam.forward) / std::max(0.2f, dot(m_toolRayDir, m_cam.forward)), 1.0f, 10.0f);
            m_toolWorldPos = m_cam.pos + m_toolRayDir * dist;
            m_toolWorldPos.y = std::max(0.22f, m_toolWorldPos.y);
        }
    }

    m_simDtFrame = m_paused ? 0.0f : (m_bulletTime ? 0.00045f : 0.0030f);
    m_simTime += m_simDtFrame;
    updateFrameUniforms(dt);
}

void App::updateFrameUniforms(float dtSec) {
    float aspect = float(m_width) / float(m_height);
    float jx = (halton((m_frameIndex % 16) + 1, 2) - 0.5f) * (1.8f / float(m_width));
    float jy = (halton((m_frameIndex % 16) + 1, 3) - 0.5f) * (1.8f / float(m_height));
    m_cam.updateMatrices(aspect, jx, jy);

    GpuCounters prevCnt{};
    if (void* ptr = m_gpu->mapBuffer(m_countersReadback)) {
        std::memcpy(&prevCnt, ptr, sizeof(prevCnt));
    }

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
    u.flags = ((m_polarizerMode == POL_FULL) ? 1u : 0u) | (m_zeroG ? 2u : 0u) | (m_paused ? 4u : 0u) | (m_showHud ? 8u : 0u);
    u.dt = dtSec;
    u.simTime = m_simTime;
    u.sunAzimuth = m_sunAzimuth;
    u.sunElevation = m_sunElevation;

    float ce = std::cos(m_sunElevation), se = std::sin(m_sunElevation);
    u.sunDir[0] = std::sin(m_sunAzimuth) * ce;
    u.sunDir[1] = se;
    u.sunDir[2] = std::cos(m_sunAzimuth) * ce;
    u.sunDir[3] = (m_sceneId == SCENE_WAVE_TANK) ? 4.2f : ((m_sceneId == SCENE_MOLTEN_ICE) ? 1.8f : 3.6f);

    // Collimated optical bench laser/xenon emitter aimed into Scene 1 flint prism
    Vec3 spotP{2.25f, 1.56f, 0.92f};
    Vec3 spotD = normalize(Vec3{0.42f, 0.96f, 0.0f} - spotP);
    u.spotPos[0] = spotP.x; u.spotPos[1] = spotP.y; u.spotPos[2] = spotP.z; u.spotPos[3] = 15.0f;
    u.spotDir[0] = spotD.x; u.spotDir[1] = spotD.y; u.spotDir[2] = spotD.z; u.spotDir[3] = 0.88f;

    u.toolPos[0] = m_toolWorldPos.x; u.toolPos[1] = m_toolWorldPos.y; u.toolPos[2] = m_toolWorldPos.z; u.toolPos[3] = m_toolRadius;
    u.toolDir[0] = m_toolRayDir.x;   u.toolDir[1] = m_toolRayDir.y;   u.toolDir[2] = m_toolRayDir.z;   u.toolDir[3] = 1.0f;
    u.toolId = m_toolId;
    u.toolMat = m_toolMat;
    u.toolActive = m_toolActive ? 1u : 0u;
    u.diagMode = m_diagMode;

    float curMpmMs = float(m_gpu->getPassTimeMs(PASS_MPM));
    if (!m_paused && curMpmMs > 0.05f) m_lastMpmMs = curMpmMs;
    float curTotMs = float(m_gpu->getPassTimeMs(PASS_TOTAL));

    u.fps = (m_cfg.captureMode && curTotMs > 0.1f) ? (1000.0f / (curTotMs + (m_paused ? m_lastMpmMs : 0.0f))) : m_fpsSmooth;
    u.frameMs = curTotMs + (m_paused ? m_lastMpmMs : 0.0f);
    u.mpmMs = m_paused ? m_lastMpmMs : curMpmMs;
    u.sdfMs = float(m_gpu->getPassTimeMs(PASS_SDF));
    u.causticMs = float(m_gpu->getPassTimeMs(PASS_CAUSTIC));
    u.renderMs = float(m_gpu->getPassTimeMs(PASS_PT));
    u.denoiseMs = float(m_gpu->getPassTimeMs(PASS_DENOISE));
    u.exposure = m_exposure;
    u.hudActiveBricks = prevCnt.activeBricks;
    u.hudPhotonHits = prevCnt.photonHits;
    u.backendId = (m_gpu->backendType() == BackendType::Vulkan) ? 1u : 0u;
    u.resetAccum = m_resetAccum ? 1u : 0u;

    u.polarizerMode = m_polarizerMode;
    u.bulletTime = m_bulletTime ? 1u : 0u;
    u.volMs = float(m_gpu->getPassTimeMs(PASS_VOL));
    u.lensRadius = m_lensRadius;
    u.lensPos[0] = m_lensPosX;
    u.lensPos[1] = m_lensPosY;
    u.simDtFrame = m_simDtFrame;
    m_resetAccum = false;

    std::memcpy(m_gpu->mapBuffer(m_frameUbo), &u, sizeof(u));
}

void App::recordSceneReset() {
    PushConstants pc{};

    // 1. Full brickLUT wipe + reset counters
    m_gpu->cmdBindPipeline(m_pipeClear);
    pc.u0 = 2;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings cb{};
        cb.cbv[0] = m_frameUbo;
        cb.uavBuf[0] = m_brickHashKeys;
        cb.uavBuf[1] = m_brickLUT;
        cb.uavBuf[2] = m_coarseOcc;
        cb.uavBuf[3] = m_countersBuf;
        m_gpu->cmdBind(cb);
        m_gpu->cmdDispatch(divUp(BRICK_LUT_SIZE, 64), 1, 1);
    }

    // 2. Full wipe of 512x320x512 3D R16F SDF texture (scene reset only!)
    m_gpu->cmdBindPipeline(m_pipeFieldRecon);
    pc.u0 = 3;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings fb{};
        fb.cbv[0] = m_frameUbo;
        fb.uavTex3D[0] = {m_texSdf3D, 0};
        m_gpu->cmdBind(fb);
        m_gpu->cmdDispatch((FINE_X / 128u) * FINE_Y, FINE_Z, 1);
    }

    // 3. Reset 131K secondary ballistic particles & 3D volume buffer
    m_gpu->cmdBindPipeline(m_pipeSecParticles);
    pc.u0 = 0;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings sb{};
        sb.cbv[0] = m_frameUbo;
        sb.uavBuf[0] = m_secPosLife;
        sb.uavBuf[1] = m_secVelType;
        m_gpu->cmdBind(sb);
        m_gpu->cmdDispatch(divUp(MAX_SEC_PARTICLES, 64), 1, 1);
    }

    m_gpu->cmdBindPipeline(m_pipeVolResolve);
    pc.u0 = 0;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings vb{};
        vb.cbv[0] = m_frameUbo;
        vb.uavBuf[0] = m_volCurr;
        m_gpu->cmdBind(vb);
        m_gpu->cmdDispatch(divUp(VOL_CELLS, 64), 1, 1);
    }
    m_gpu->cmdBarrier();

    // 4. Generate scene continuum particles & Voronoi shards
    m_gpu->cmdBindPipeline(m_pipeSceneGen);
    pc.u0 = 0;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings gb{};
        gb.cbv[0] = m_frameUbo;
        gb.uavBuf[0] = m_pPosMass;
        gb.uavBuf[1] = m_pVelTemp;
        gb.uavBuf[2] = m_pMech;
        gb.uavBuf[3] = m_countersBuf;
        m_gpu->cmdBind(gb);
        m_gpu->cmdDispatch(divUp(m_cfg.particleCount, 256), 1, 1);
    }
    m_gpu->cmdBarrier();
}

void App::recordMpmSubstep(float dtSub, bool fullOptical) {
    const uint32_t N = m_cfg.particleCount;
    PushConstants pc{};
    pc.f0 = dtSub;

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

    pc.u0 = 1;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    m_gpu->cmdDispatch(divUp(MAX_BRICKS, 64), 1, 1);
    m_gpu->cmdBarrier();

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

    uint32_t prefixGroups = divUp(MAX_BRICKS, 256);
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

    m_gpu->cmdBindPipeline(m_pipeClear);
    pc.u0 = 3;
    pc.u1 = fullOptical ? 1u : 0u;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.uavBuf[4] = m_brickMassMom;
        if (fullOptical) {
            b.uavBuf[5] = m_brickAux;
            b.uavBuf[6] = m_brickMat0;
            b.uavBuf[7] = m_brickMat1;
        }
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 16);
    }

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
        if (fullOptical) {
            b.uavBuf[2] = m_brickAux;
            b.uavBuf[3] = m_brickMat0;
            b.uavBuf[4] = m_brickMat1;
        }
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 28);
    }
    m_gpu->cmdBarrier();

    m_gpu->cmdBindPipeline(m_pipeGridOp);
    pc.u0 = fullOptical ? 1u : 0u;
    pc.f0 = dtSub;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickCoords;
        b.uavBuf[0] = m_brickMassMom;
        if (fullOptical) {
            b.uavBuf[1] = m_brickAux;
            b.uavBuf[2] = m_brickMat1;
            b.uavBuf[3] = m_emissiveList;
            b.uavBuf[4] = m_countersBuf;
        }
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 16);
    }
    m_gpu->cmdBarrier();

    if (fullOptical) {
        m_gpu->cmdBindPipeline(m_pipeGridThermal);
        pc.f0 = dtSub * 4.0f;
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
            m_gpu->cmdDispatchIndirect(m_countersBuf, 16);
        }
        m_gpu->cmdBarrier();
        pc.f0 = dtSub;
    }

    m_gpu->cmdBindPipeline(m_pipeG2P);
    pc.u0 = fullOptical ? 1u : 0u;
    pc.f0 = dtSub;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickLUT;
        b.srvBuf[1] = m_brickMassMom;
        if (fullOptical) b.srvBuf[2] = m_brickAux;
        b.uavBuf[0] = m_pPosMass;
        b.uavBuf[1] = m_pVelTemp;
        b.uavBuf[2] = m_pMech;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(N, 256), 1, 1);
    }
    m_gpu->cmdBarrier();
}

void App::recordFieldReconstruct() {
    PushConstants pc{};

    // Stage 1 (concurrent): clear active fine bricks + sparse-wipe prevRenderBricks in 512x SDF + build coarse brickOpt
    m_gpu->cmdBindPipeline(m_pipeFineSplat);
    pc.u0 = 0;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.uavBuf[0] = m_fineDens;
        b.uavBuf[1] = m_fineShard;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 16);
    }

    m_gpu->cmdBindPipeline(m_pipeFieldRecon);
    pc.u0 = 0;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.uavBuf[0] = m_prevRenderBricks;
        b.uavBuf[2] = m_countersBuf;
        b.uavTex3D[0] = {m_texSdf3D, 0};
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 108); // CNT_DISP_PREV_RENDER
    }

    pc.u0 = 2;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickCoords;
        b.srvBuf[1] = m_brickLUT;
        b.srvBuf[2] = m_brickMassMom;
        b.srvBuf[3] = m_brickAux;
        b.srvBuf[4] = m_brickMat0;
        b.srvBuf[5] = m_brickMat1;
        b.uavBuf[1] = m_brickOpt;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 16);
    }
    m_gpu->cmdBarrier();

    // Stage 2: Anisotropic 512x320x512 particle splatting into sparse 8x8x8 fine bricks
    m_gpu->cmdBindPipeline(m_pipeFineSplat);
    pc.u0 = 1;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_pPosMass;
        b.srvBuf[1] = m_pVelTemp;
        b.srvBuf[2] = m_pMech;
        b.srvBuf[3] = m_brickLUT;
        b.uavBuf[0] = m_fineDens;
        b.uavBuf[1] = m_fineShard;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(m_cfg.particleCount, 128), 1, 1);
    }
    m_gpu->cmdBarrier();

    // Stage 3: Crack-preserving 27-tap bilateral SDF filter -> writes scratch m_fineSdfTmp
    m_gpu->cmdBindPipeline(m_pipeFieldRecon);
    pc.u0 = 1;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickCoords;
        b.srvBuf[1] = m_brickLUT;
        b.srvBuf[4] = m_brickMat0;
        b.srvBuf[5] = m_brickMat1;
        b.srvBuf[6] = m_fineDens;
        b.srvBuf[7] = m_fineShard;
        b.uavBuf[0] = m_prevRenderBricks;
        b.uavBuf[2] = m_countersBuf;
        b.uavBuf[3] = m_fineSdfTmp;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 16);
    }
    m_gpu->cmdBarrier();

    // Stage 4: Material-adaptive 12x12x12 dual-iteration liquid-mirror polish -> writes final 512x320x512 3D R16F texture!
    pc.u0 = 4;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickCoords;
        b.srvBuf[1] = m_brickLUT;
        b.srvBuf[7] = m_fineShard;
        b.uavBuf[1] = m_brickOpt;
        b.uavBuf[3] = m_fineSdfTmp;
        b.uavTex3D[0] = {m_texSdf3D, 0};
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 16);
    }
    m_gpu->cmdBarrier();
}

void App::recordCausticsAndVolume() {
    PushConstants pc{};

    // 1. Clear volumetric 3D buffer + caustic current frame buffer concurrently
    m_gpu->cmdBindPipeline(m_pipeVolResolve);
    pc.u0 = 0;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.uavBuf[0] = m_volCurr;
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(VOL_CELLS, 64), 1, 1);
    }

    m_gpu->cmdBindPipeline(m_pipeCaustics);
    ComputeBindings cb{};
    cb.cbv[0] = m_frameUbo;
    cb.srvBuf[0] = m_brickLUT;
    cb.srvBuf[1] = m_coarseOcc;
    cb.srvBuf[3] = m_brickOpt;
    cb.srvBuf[4] = m_emissiveList;
    cb.srvTex3D[0] = {m_texSdf3D, 0};
    cb.uavBuf[0] = m_photonKeys;
    cb.uavBuf[1] = m_photonCurr;
    cb.uavBuf[2] = m_photonHist;
    cb.uavBuf[3] = m_countersBuf;
    cb.uavBuf[4] = m_volCurr;
    m_gpu->cmdBind(cb);

    pc.u0 = 0;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    m_gpu->cmdDispatch(divUp(PHOTON_HASH_SIZE, 256), 1, 1);
    m_gpu->cmdBarrier();

    // 2. Trace 524K spectral photons (deposits surface caustics + 3D volumetric laser/god-ray shafts!)
    pc.u0 = 1;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    m_gpu->cmdDispatch(divUp(PHOTON_COUNT, 256), 1, 1);
    m_gpu->cmdBarrier();

    // 3. Temporal caustic merge + spawn secondary particles from active bricks concurrently
    pc.u0 = 2;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    m_gpu->cmdDispatch(divUp(PHOTON_HASH_SIZE, 256), 1, 1);

    m_gpu->cmdBindPipeline(m_pipeSecParticles);
    pc.u0 = 1;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings sb{};
        sb.cbv[0] = m_frameUbo;
        sb.srvBuf[0] = m_brickCoords;
        sb.srvBuf[1] = m_brickLUT;
        sb.srvBuf[2] = m_brickMassMom;
        sb.srvBuf[3] = m_brickOpt;
        sb.uavBuf[0] = m_secPosLife;
        sb.uavBuf[1] = m_secVelType;
        sb.uavBuf[2] = m_countersBuf;
        sb.uavBuf[3] = m_volCurr;
        m_gpu->cmdBind(sb);
        m_gpu->cmdDispatchIndirect(m_countersBuf, 16);
    }
    m_gpu->cmdBarrier();

    // 4. Advect 131K secondary particles & splat steam puffs into 3D gVolCurr
    pc.u0 = 2;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    m_gpu->cmdDispatch(divUp(MAX_SEC_PARTICLES, 64), 1, 1);
    m_gpu->cmdBarrier();

    // 5. 7-tap 3D spatial/temporal resolve gVolCurr -> hardware-trilinear m_texVol3D (160x96x160)
    m_gpu->cmdBindPipeline(m_pipeVolResolve);
    pc.u0 = 1;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings vb{};
        vb.cbv[0] = m_frameUbo;
        vb.srvBuf[0] = m_volCurr;
        vb.uavTex3D[0] = {m_texVol3D, 0};
        m_gpu->cmdBind(vb);
        m_gpu->cmdDispatch(VOL_X / 4u, VOL_Y / 4u, VOL_Z / 4u);
    }
    m_gpu->cmdBarrier();
}

void App::recordPathTraceAndDenoise() {
    uint32_t cur = m_frameIndex & 1u;
    uint32_t prv = 1u - cur;
    uint32_t gx = divUp(m_width, 8);
    uint32_t gy = divUp(m_height, 8);

    // 1. Hero-Wavelength Polarized Spectral Path Tracer (with 512x SDF + 3-lambda Dispersion + Underwater God-Rays)
    m_gpu->cmdTimestampBegin(PASS_PT);
    m_gpu->cmdBindPipeline(m_pipeSpectralPT);
    {
        PushConstants ptPc{};
        ptPc.u0 = m_mousePxX;
        ptPc.u1 = m_mousePxY;
        m_gpu->cmdPushConstants(&ptPc, sizeof(ptPc));
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvBuf[0] = m_brickLUT;
        b.srvBuf[1] = m_coarseOcc;
        b.srvBuf[3] = m_brickOpt;
        b.srvBuf[4] = m_brickMassMom;
        b.srvBuf[5] = m_emissiveList;
        b.srvBuf[6] = m_photonKeys;
        b.srvBuf[7] = m_photonHist;
        b.srvTex3D[0] = {m_texSdf3D, 0};
        b.srvTex3D[1] = {m_texVol3D, 0};
        b.uavBuf[0] = m_countersBuf;
        b.uavBuf[1] = m_resBuf[cur];
        b.uavBuf[2] = m_resBuf[prv];
        b.uavTex2D[0] = {m_texRawDiff, 0};
        b.uavTex2D[1] = {m_texRawSpec, 0};
        b.uavTex2D[2] = {m_texGBuf0[cur], 0};
        b.uavTex2D[3] = {m_texGBuf1, 0};
        b.uavTex2D[4] = {m_texAlbedo, 0};
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(gx, gy, 1);
    }
    m_gpu->cmdBarrier();
    m_gpu->cmdTimestampEnd(PASS_PT);

    // 2. Half-Res 3D Volumetric Raymarcher + Depth-Tested Secondary HDR Particle Streaks (concurrent!)
    m_gpu->cmdTimestampBegin(PASS_VOL);
    {
        uint32_t hw = std::max(16u, divUp(m_width, 2));
        uint32_t hh = std::max(16u, divUp(m_height, 2));
        PushConstants vpc{};
        vpc.u0 = hw;
        vpc.u1 = hh;
        m_gpu->cmdBindPipeline(m_pipeVolMarch);
        m_gpu->cmdPushConstants(&vpc, sizeof(vpc));
        ComputeBindings vb{};
        vb.cbv[0] = m_frameUbo;
        vb.srvTex2D[0] = {m_texGBuf0[cur], 0};
        vb.srvTex3D[0] = {m_texVol3D, 0};
        vb.uavTex2D[0] = {m_texVolScatter, 0};
        m_gpu->cmdBind(vb);
        m_gpu->cmdDispatch(divUp(hw, 8), divUp(hh, 8), 1);

        PushConstants spc{};
        spc.u0 = 3;
        m_gpu->cmdBindPipeline(m_pipeSecParticles);
        m_gpu->cmdPushConstants(&spc, sizeof(spc));
        ComputeBindings sb{};
        sb.cbv[0] = m_frameUbo;
        sb.srvTex2D[0] = {m_texGBuf0[cur], 0};
        sb.uavBuf[0] = m_secPosLife;
        sb.uavBuf[1] = m_secVelType;
        sb.uavTex2D[0] = {m_texRawSpec, 0};
        m_gpu->cmdBind(sb);
        m_gpu->cmdDispatch(divUp(MAX_SEC_PARTICLES, 64), 1, 1);
    }
    m_gpu->cmdBarrier();
    m_gpu->cmdTimestampEnd(PASS_VOL);

    // 3. SVGF Temporal Reprojection + 2-Iteration Crisp A-Trous Denoiser (step = 1, 3 -> sharp & fast at 4K!)
    m_gpu->cmdTimestampBegin(PASS_DENOISE);
    m_gpu->cmdBindPipeline(m_pipeSvgfTemporal);
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvTex2D[0] = {m_texRawDiff, 0};
        b.srvTex2D[1] = {m_texRawSpec, 0};
        b.srvTex2D[2] = {m_texGBuf0[cur], 0};
        b.srvTex2D[3] = {m_texGBuf1, 0};
        b.srvTex2D[4] = {m_texHistDiff[prv], 0};
        b.srvTex2D[5] = {m_texHistSpec[prv], 0};
        b.srvTex2D[6] = {m_texGBuf0[prv], 0};
        b.srvTex2D[7] = {m_texMoments[prv], 0};
        b.uavTex2D[0] = {m_texHistDiff[cur], 0};
        b.uavTex2D[1] = {m_texHistSpec[cur], 0};
        b.uavTex2D[2] = {m_texMoments[cur], 0};
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(gx, gy, 1);
    }
    m_gpu->cmdBarrier();

    m_gpu->cmdBindPipeline(m_pipeSvgfAtrous);
    PushConstants pc{};
    auto runAtrous = [&](uint32_t step, uint32_t doSpec, TextureHandle inD, TextureHandle inS, TextureHandle outD, TextureHandle outS) {
        pc.u0 = step;
        pc.u1 = doSpec;
        m_gpu->cmdPushConstants(&pc, sizeof(pc));
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvTex2D[0] = {inD, 0};
        b.srvTex2D[1] = {inS, 0};
        b.srvTex2D[2] = {m_texGBuf0[cur], 0};
        b.srvTex2D[3] = {m_texGBuf1, 0};
        b.uavTex2D[0] = {outD, 0};
        b.uavTex2D[1] = {outS, 0};
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(gx, gy, 1);
        m_gpu->cmdBarrier();
    };
    runAtrous(1, 0, m_texHistDiff[cur], m_texHistSpec[cur], m_texAtrousDiff, m_texAtrousSpec);
    runAtrous(3, 0, m_texAtrousDiff,    m_texAtrousSpec,    m_texHistDiff[cur], m_texHistSpec[cur]);
    runAtrous(6, 0, m_texHistDiff[cur], m_texHistSpec[cur], m_texAtrousDiff, m_texAtrousSpec);
    m_gpu->cmdTimestampEnd(PASS_DENOISE);

    // 4. HDR Spectral Bloom + Volumetric Composite + ACES + CAS + Magic-Lens + 4K HUD
    m_gpu->cmdTimestampBegin(PASS_POST);
    m_gpu->cmdBindPipeline(m_pipeBloom);
    uint32_t bw = std::max(16u, m_width / 2);
    uint32_t bh = std::max(16u, m_height / 2);

    pc.u0 = 0; pc.u1 = bw; pc.u2 = bh; pc.f0 = 3.40f;
    m_gpu->cmdPushConstants(&pc, sizeof(pc));
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvTex2D[0] = {m_texAtrousDiff, 0};
        b.srvTex2D[1] = {m_texAtrousSpec, 0};
        b.srvTex2D[2] = {m_texAlbedo, 0};
        b.uavTex2D[0] = {m_texBloom, 0};
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(bw, 8), divUp(bh, 8), 1);
    }
    m_gpu->cmdBarrier();

    for (uint32_t m = 1; m < m_bloomMips; ++m) {
        uint32_t mw = std::max(1u, bw >> m);
        uint32_t mh = std::max(1u, bh >> m);
        pc.u0 = 1; pc.u1 = mw; pc.u2 = mh;
        m_gpu->cmdPushConstants(&pc, sizeof(pc));
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvTex2D[0] = {m_texBloom, int32_t(m - 1)};
        b.uavTex2D[0] = {m_texBloom, int32_t(m)};
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(mw, 8), divUp(mh, 8), 1);
        m_gpu->cmdBarrier();
    }

    for (int32_t m = int32_t(m_bloomMips) - 2; m >= 0; --m) {
        uint32_t mw = std::max(1u, bw >> m);
        uint32_t mh = std::max(1u, bh >> m);
        pc.u0 = 2; pc.u1 = mw; pc.u2 = mh;
        m_gpu->cmdPushConstants(&pc, sizeof(pc));
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvTex2D[0] = {m_texBloom, m + 1};
        b.uavTex2D[0] = {m_texBloom, m};
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(divUp(mw, 8), divUp(mh, 8), 1);
        m_gpu->cmdBarrier();
    }

    m_gpu->cmdBindPipeline(m_pipeTonemapHud);
    {
        ComputeBindings b{};
        b.cbv[0] = m_frameUbo;
        b.srvTex2D[0] = {m_texAtrousDiff, 0};
        b.srvTex2D[1] = {m_texAtrousSpec, 0};
        b.srvTex2D[2] = {m_texBloom, 0};
        b.srvTex2D[3] = {m_texVolScatter, 0};
        b.srvTex2D[4] = {m_texAlbedo, 0};
        b.uavTex2D[0] = {m_presentTex, 0};
        m_gpu->cmdBind(b);
        m_gpu->cmdDispatch(gx, gy, 1);
    }
    m_gpu->cmdBarrier();
    m_gpu->cmdTimestampEnd(PASS_POST);
}

void App::renderFrame() {
    if (!m_gpu->beginFrame()) return;

    m_gpu->cmdTimestampBegin(PASS_TOTAL);

    if (m_needSceneReset) {
        recordSceneReset();
        m_needSceneReset = false;
        recordMpmSubstep(0.0004f, true);
    }

    // Scene 2 live continuous molten-glass pouring crucible
    if (!m_paused && m_sceneId == SCENE_MOLTEN_ICE && m_simTime > 0.08f) {
        uint32_t pourN = m_bulletTime ? 80u : 480u;
        m_gpu->cmdBindPipeline(m_pipeSceneGen);
        PushConstants pc{};
        pc.u0 = 2;
        pc.u1 = m_pourCursor;
        pc.u2 = pourN;
        m_pourCursor += pourN;
        m_gpu->cmdPushConstants(&pc, sizeof(pc));
        ComputeBindings gb{};
        gb.cbv[0] = m_frameUbo;
        gb.uavBuf[0] = m_pPosMass;
        gb.uavBuf[1] = m_pVelTemp;
        gb.uavBuf[2] = m_pMech;
        gb.uavBuf[3] = m_countersBuf;
        m_gpu->cmdBind(gb);
        m_gpu->cmdDispatch(divUp(pourN, 256), 1, 1);
        m_gpu->cmdBarrier();
    }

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

    m_gpu->cmdTimestampBegin(PASS_MPM);
    if (!m_paused) {
        constexpr int kSubsteps = 5;
        float dtSub = m_bulletTime ? 0.00009f : 0.00060f;
        for (int s = 0; s < kSubsteps; ++s) {
            recordMpmSubstep(dtSub, s == (kSubsteps - 1));
        }
    }
    m_gpu->cmdTimestampEnd(PASS_MPM);

    m_gpu->cmdTimestampBegin(PASS_SDF);
    recordFieldReconstruct();
    m_gpu->cmdTimestampEnd(PASS_SDF);

    m_gpu->cmdTimestampBegin(PASS_CAUSTIC);
    recordCausticsAndVolume();
    m_gpu->cmdTimestampEnd(PASS_CAUSTIC);

    recordPathTraceAndDenoise();

    m_gpu->cmdCopyBuffer(m_countersReadback, 0, m_countersBuf, 0, sizeof(GpuCounters));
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
    for (int i = 0; i < 40; ++i) {
        update(1.0f / 60.0f, empty);
        renderFrame();
    }
    m_gpu->waitIdle();

    GpuCounters c{};
    m_gpu->readbackBuffer(m_countersBuf, &c, sizeof(c));

    const uint32_t sampleN = std::min(m_cfg.particleCount, 4096u);
    std::vector<float> posBuf(sampleN * 4);
    m_gpu->readbackBuffer(m_pPosMass, posBuf.data(), sampleN * 16);
    uint32_t nanCount = 0;
    for (uint32_t i = 0; i < sampleN * 4; ++i) {
        if (!std::isfinite(posBuf[i])) nanCount++;
    }

    fs::create_directories("renders");
    std::string outPath = std::string("renders/smoke_") + (m_cfg.backend == BackendType::Vulkan ? "vk" : "dx12") + ".png";
    saveScreenshot(outPath);

    std::printf("[smoke][%s] bricks=%u photons=%u nans=%u | total=%.2f ms (mpm=%.2f sdf=%.2f caust=%.2f pt=%.2f vol=%.2f den=%.2f post=%.2f)\n",
        m_gpu->backendName(), c.activeBricks, c.photonHits, nanCount,
        m_gpu->getPassTimeMs(PASS_TOTAL), m_gpu->getPassTimeMs(PASS_MPM), m_gpu->getPassTimeMs(PASS_SDF),
        m_gpu->getPassTimeMs(PASS_CAUSTIC), m_gpu->getPassTimeMs(PASS_PT), m_gpu->getPassTimeMs(PASS_VOL),
        m_gpu->getPassTimeMs(PASS_DENOISE), m_gpu->getPassTimeMs(PASS_POST));

    return (nanCount == 0 && c.activeBricks > 50 && c.photonHits > 100);
}

int App::runBenchmark() {
    InputState empty{};
    for (uint32_t i = 0; i < 15; ++i) {
        update(1.0f / 60.0f, empty);
        renderFrame();
    }
    m_gpu->waitIdle();

    double sum[PASS_COUNT] = {};
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < m_cfg.benchmarkFrames; ++i) {
        update(1.0f / 60.0f, empty);
        renderFrame();
        for (uint32_t p = 0; p < PASS_COUNT; ++p) sum[p] += m_gpu->getPassTimeMs(p);
    }
    m_gpu->waitIdle();
    auto t1 = std::chrono::steady_clock::now();

    double invN = 1.0 / double(m_cfg.benchmarkFrames);
    double wallMs = std::chrono::duration<double, std::milli>(t1 - t0).count() * invN;
    GpuCounters c{};
    m_gpu->readbackBuffer(m_countersBuf, &c, sizeof(c));

    std::printf("\n=== Benchmark [%s] %u frames @ %ux%u | %u particles | Scene %u ===\n",
        m_gpu->backendName(), m_cfg.benchmarkFrames, m_width, m_height, m_cfg.particleCount, m_sceneId + 1);
    std::printf("  Active Bricks   : %u (Tiles: %u, Emissive: %u, Caustic Hits: %u)\n",
        c.activeBricks, c.totalTiles, c.emissiveBricks, c.photonHits);
    std::printf("  MPM Physics     : %6.3f ms\n", sum[PASS_MPM] * invN);
    std::printf("  512x SDF Recon  : %6.3f ms\n", sum[PASS_SDF] * invN);
    std::printf("  Caustics + Vol3D: %6.3f ms\n", sum[PASS_CAUSTIC] * invN);
    std::printf("  Spectral PT     : %6.3f ms\n", sum[PASS_PT] * invN);
    std::printf("  VolMarch + SecP : %6.3f ms\n", sum[PASS_VOL] * invN);
    std::printf("  SVGF Denoiser   : %6.3f ms\n", sum[PASS_DENOISE] * invN);
    std::printf("  Bloom + HUD     : %6.3f ms\n", sum[PASS_POST] * invN);
    std::printf("  Total GPU       : %6.3f ms\n", sum[PASS_TOTAL] * invN);
    std::printf("  Wall Frame      : %6.3f ms (%.1f FPS)\n\n", wallMs, 1000.0 / std::max(wallMs, 0.001));
    return 0;
}

int App::runRecord() {
    fs::create_directories("renders");
    InputState empty{};
    m_showHud = false;
    m_paused = false;

    float baseYaw = m_cam.yaw;
    for (uint32_t f = 0; f < m_cfg.recordFrames; ++f) {
        float t = float(f) / float(std::max(1u, m_cfg.recordFrames - 1u));
        // Smooth cinematic slow orbit showcase rail
        m_cam.yaw = baseYaw + std::sin(t * 6.2831853f) * 0.28f;
        update(1.0f / 60.0f, empty);
        renderFrame();
        m_gpu->waitIdle();
        char path[160];
        std::snprintf(path, sizeof(path), "renders/seq_%04u.png", f);
        saveScreenshot(path);
    }
    std::printf("[record][%s] wrote %u frames (%ux%u) to renders/seq_XXXX.png\n",
        m_gpu->backendName(), m_cfg.recordFrames, m_width, m_height);
    return 0;
}

int App::runCapture() {
    fs::create_directories("renders");
    const char* bk = (m_cfg.backend == BackendType::Vulkan) ? "vk" : "dx12";
    InputState empty{};

    auto captureView = [&](const char* name, uint32_t view, uint32_t polMode, bool hud, uint32_t accumFrames) {
        m_debugView = view;
        m_polarizerMode = polMode;
        m_showHud = hud;
        m_paused = true;
        m_resetAccum = true;
        for (uint32_t f = 0; f < accumFrames; ++f) {
            update(1.0f / 60.0f, empty);
            renderFrame();
        }
        m_gpu->waitIdle();
        char path[160];
        std::snprintf(path, sizeof(path), "renders/%s_%s.png", name, bk);
        saveScreenshot(path);
        std::printf("[capture][%s] saved %s (%ux%u)\n", m_gpu->backendName(), path, m_width, m_height);
    };

    // Scene 1: Optical Shatter & Stress Lab (simulate to crisp impact + Voronoi shatter + rainbow beams!)
    resetScene(SCENE_SHATTER_LAB);
    m_paused = false;
    m_debugView = VIEW_FINAL;
    m_polarizerMode = POL_OFF;
    m_showHud = true;
    for (uint32_t f = 0; f < 110; ++f) { update(1.0f / 60.0f, empty); renderFrame(); }
    captureView("scene1_shatter_lab", VIEW_FINAL, POL_OFF, true, 16);
    m_lensPosX = 0.42f; m_lensPosY = 0.56f; m_lensRadius = 0.27f;
    captureView("scene1_magic_lens",  VIEW_FINAL, POL_LENS, true, 16);
    captureView("scene1_polarizer",   VIEW_POLARIZER, POL_FULL, false, 16);
    captureView("scene1_caustics",    VIEW_CAUSTICS, POL_OFF, false, 16);
    captureView("scene1_bricks_sdf",  VIEW_BRICKS_SDF, POL_OFF, false, 4);
    captureView("scene1_physics_diag",VIEW_PHYSICS_DIAG, POL_OFF, false, 4);

    // High orbited side-top angle verifying 360-deg room architecture, 3D optical table & sharp 4K clarity
    m_cam.setLookAt({-3.15f, 3.25f, 3.35f}, {0.10f, 0.45f, -0.35f});
    captureView("scene1_orbited",     VIEW_FINAL, POL_OFF, true, 8);

    // Scene 2: Molten Glass & Ice Foundry (live pouring crucible + steam + embers + obsidian!)
    resetScene(SCENE_MOLTEN_ICE);
    m_paused = false;
    m_debugView = VIEW_FINAL;
    m_polarizerMode = POL_OFF;
    m_showHud = true;
    for (uint32_t f = 0; f < 125; ++f) { update(1.0f / 60.0f, empty); renderFrame(); }
    captureView("scene2_molten_ice", VIEW_FINAL, POL_OFF, true, 16);
    captureView("scene2_gi_sss",     VIEW_GI_SSS, POL_OFF, false, 16);

    // Scene 3: Wave Tank & Submerged Crystal Caustics (curling plunging wave crest + crystal-clear underwater caustics!)
    resetScene(SCENE_WAVE_TANK);
    m_paused = false;
    m_debugView = VIEW_FINAL;
    m_polarizerMode = POL_OFF;
    m_showHud = true;
    for (uint32_t f = 0; f < 128; ++f) { update(1.0f / 60.0f, empty); renderFrame(); }
    captureView("scene3_wave_tank", VIEW_FINAL, POL_OFF, true, 16);
    captureView("scene3_caustics",  VIEW_CAUSTICS, POL_OFF, false, 16);

    return 0;
}
