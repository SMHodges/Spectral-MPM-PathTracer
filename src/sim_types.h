#pragma once
#include <cstdint>

// World & sparse brick grid dimensions (shared with shaders/common.hlsli)
static constexpr uint32_t GRID_X = 256;
static constexpr uint32_t GRID_Y = 160;
static constexpr uint32_t GRID_Z = 256;

static constexpr uint32_t BRICK_SIZE = 4;
static constexpr uint32_t BRICK_CELLS = 64; // 4*4*4
static constexpr uint32_t BRICK_DIM_X = GRID_X / BRICK_SIZE; // 64
static constexpr uint32_t BRICK_DIM_Y = GRID_Y / BRICK_SIZE; // 40
static constexpr uint32_t BRICK_DIM_Z = GRID_Z / BRICK_SIZE; // 64
static constexpr uint32_t BRICK_LUT_SIZE = BRICK_DIM_X * BRICK_DIM_Y * BRICK_DIM_Z; // 163,840

static constexpr uint32_t COARSE_X = BRICK_DIM_X / 4; // 16
static constexpr uint32_t COARSE_Y = BRICK_DIM_Y / 4; // 10
static constexpr uint32_t COARSE_Z = BRICK_DIM_Z / 4; // 16
static constexpr uint32_t COARSE_COUNT = COARSE_X * COARSE_Y * COARSE_Z; // 2,560

static constexpr uint32_t MAX_BRICKS = 49152;
static constexpr uint32_t BRICK_HASH_SIZE = 131072; // power of 2
static constexpr uint32_t MAX_TILES = 131072;
static constexpr uint32_t MAX_EMISSIVE_BRICKS = 8192;

static constexpr uint32_t PHOTON_HASH_SIZE = 524288; // 512K spatial hash entries
static constexpr uint32_t PHOTON_COUNT = 1048576;    // 1M spectral caustic + volumetric photons/frame

// 2x Super-Res narrow-band SDF grid (512x320x512 = 8x8x8 fine cells per coarse brick)
static constexpr uint32_t FINE_X = GRID_X * 2; // 512
static constexpr uint32_t FINE_Y = GRID_Y * 2; // 320
static constexpr uint32_t FINE_Z = GRID_Z * 2; // 512
static constexpr uint32_t FINE_BRICK_CELLS = 512; // 8*8*8

// 3D volumetric scattering & photon beam grid (160x96x160)
static constexpr uint32_t VOL_X = 160;
static constexpr uint32_t VOL_Y = 96;
static constexpr uint32_t VOL_Z = 160;
static constexpr uint32_t VOL_CELLS = VOL_X * VOL_Y * VOL_Z; // 2,457,600

// Secondary GPU ballistic particles (ember sparks, steam puffs, wave spray, crystal micro-shards)
static constexpr uint32_t MAX_SEC_PARTICLES = 131072;

static constexpr float DOMAIN_MIN_X = -4.0f;
static constexpr float DOMAIN_MIN_Y =  0.0f;
static constexpr float DOMAIN_MIN_Z = -4.0f;
static constexpr float DOMAIN_SIZE_X = 8.0f;
static constexpr float DOMAIN_SIZE_Y = 5.0f;
static constexpr float DOMAIN_SIZE_Z = 8.0f;
static constexpr float GRID_DX = DOMAIN_SIZE_X / float(GRID_X); // 0.03125m
static constexpr float GRID_INV_DX = float(GRID_X) / DOMAIN_SIZE_X; // 32.0
static constexpr float FINE_DX = DOMAIN_SIZE_X / float(FINE_X); // 0.015625m
static constexpr float FINE_INV_DX = float(FINE_X) / DOMAIN_SIZE_X; // 64.0

static constexpr uint32_t DEFAULT_WIDTH = 3840;
static constexpr uint32_t DEFAULT_HEIGHT = 2160;
static constexpr uint32_t DEFAULT_PARTICLES = 1048576; // 1M
static constexpr uint32_t MAX_PARTICLES = 4194304;     // 4M

enum PolarizerMode : uint32_t {
    POL_OFF  = 0,
    POL_LENS = 1, // interactive circular Magic-Lens Polariscope
    POL_FULL = 2, // full-screen crossed-polarizer analyzer
    POL_COUNT = 3
};

enum MaterialId : uint32_t {
    MAT_GLASS  = 0, // optical crystal / flint glass (Corotated + brittle fracture + dispersion + birefringence)
    MAT_WATER  = 1, // clear weakly-compressible fluid
    MAT_ICE    = 2, // glacial brittle elastoplastic ice (melts -> water)
    MAT_SNOW   = 3, // Drucker-Prager/Stomakhin snow / translucent wax (SSS)
    MAT_GEL    = 4, // Neo-Hookean hyperelastic photoelastic gel (vivid stress fringes)
    MAT_MOLTEN = 5, // high-temp thermo-viscoplastic blackbody magma/molten glass (quenches -> glass)
    MAT_COUNT  = 6
};

enum ToolId : uint32_t {
    TOOL_BLAST   = 0, // impact cannon / shockwave
    TOOL_TORCH   = 1, // thermal torch (heats/melts/ignites molten glow)
    TOOL_CRYO    = 2, // cryo beam (freezes liquid -> brittle ice)
    TOOL_BRUSH   = 3, // material emitter brush
    TOOL_COUNT   = 4
};

enum DebugView : uint32_t {
    VIEW_FINAL        = 0, // final spectral path-traced
    VIEW_POLARIZER    = 1, // crossed-polarizer photoelasticity (Stokes / birefringence)
    VIEW_CAUSTICS     = 2, // caustic photon map only
    VIEW_GI_SSS       = 3, // indirect GI + subsurface scattering
    VIEW_BRICKS_SDF   = 4, // sparse active bricks + SDF normals
    VIEW_PHYSICS_DIAG = 5, // Cauchy stress / temperature / plastic strain / velocity
    VIEW_COUNT        = 6
};

enum SceneId : uint32_t {
    SCENE_SHATTER_LAB = 0, // 1: Optical Shatter & Stress Lab
    SCENE_MOLTEN_ICE  = 1, // 2: Molten Glass & Ice Foundry
    SCENE_WAVE_TANK   = 2, // 3: Wave Tank & Submerged Crystal Caustics
    SCENE_COUNT       = 3
};

// 64-byte push constants (register b0, [[vk::push_constant]])
struct PushConstants {
    uint32_t u0, u1, u2, u3;
    uint32_t u4, u5, u6, u7;
    float    f0, f1, f2, f3;
    float    f4, f5, f6, f7;
};
static_assert(sizeof(PushConstants) == 64, "PushConstants must be 64 bytes");

// Shared simulation + rendering frame uniform buffer (b1, 256-byte aligned)
struct alignas(16) FrameUniforms {
    // Camera matrices (row-major float4x4, clip-space inverse / view-proj)
    float camPos[4];          // xyz = world pos, w = fovY radians
    float camRight[4];        // xyz = right, w = aspect
    float camUp[4];           // xyz = up, w = nearPlane
    float camForward[4];      // xyz = forward, w = jitterX
    float prevCamPos[4];      // xyz = prev world pos, w = jitterY
    float viewProj[16];       // current view-proj
    float prevViewProj[16];   // previous view-proj

    // Resolution, timing, counts
    uint32_t width;
    uint32_t height;
    uint32_t frameIndex;
    uint32_t numParticles;

    uint32_t activeParticles;
    uint32_t sceneId;
    uint32_t debugView;
    uint32_t flags;           // bit0: polarizer, bit1: zeroG, bit2: paused, bit3: showHud, bit4: hasImpactor

    float    dt;
    float    simTime;
    float    sunAzimuth;
    float    sunElevation;

    float    sunDir[4];       // xyz = normalized toward sun, w = sun intensity
    float    spotPos[4];      // xyz = optical spot/laser origin, w = spot intensity
    float    spotDir[4];      // xyz = spot direction, w = cos(halfAngle)

    // Interactive tool state
    float    toolPos[4];      // xyz = world ray hit / focus point, w = radius
    float    toolDir[4];      // xyz = world ray dir, w = strength
    uint32_t toolId;
    uint32_t toolMat;
    uint32_t toolActive;
    uint32_t diagMode;        // sub-mode for physics diagnostics (0: stress, 1: temp, 2: damage, 3: vel)

    // HUD telemetry (populated on CPU from previous frame readbacks / timers)
    float    fps;
    float    frameMs;
    float    mpmMs;
    float    renderMs;

    float    sdfMs;
    float    causticMs;
    float    denoiseMs;
    float    exposure;

    uint32_t hudActiveBricks;
    uint32_t hudPhotonHits;
    uint32_t backendId;       // 0 = DX12, 1 = Vulkan
    uint32_t resetAccum;

    // 4K optics & volumetric state (16-byte aligned)
    uint32_t polarizerMode;   // 0 = OFF, 1 = LENS, 2 = FULL
    uint32_t bulletTime;      // 0 = normal, 1 = 0.15x slow-mo
    float    volMs;           // volumetric + secondary particle pass ms
    float    lensRadius;      // Magic-Lens polariscope screen-height radius

    float    lensPos[2];      // normalized [0..1] screen center of Magic-Lens polariscope
    float    simDtFrame;      // actual physical dt advanced this frame (for accurate motion vectors)
    float    padOpt;
};
static_assert(sizeof(FrameUniforms) % 16 == 0, "FrameUniforms must be 16-byte aligned");

// Global GPU counters / indirect dispatch args buffer (32 uints = 128 bytes)
struct GpuCounters {
    uint32_t activeBricks;
    uint32_t totalTiles;
    uint32_t emissiveBricks;
    uint32_t photonHits;
    // Indirect dispatch args (each 3 uints: x, y, z)
    uint32_t dispBricks[3];   // (activeBricks, 1, 1)
    uint32_t dispTiles[3];    // (totalTiles, 1, 1)
    uint32_t dispBricks64[3]; // (ceil(activeBricks/64), 1, 1)
    uint32_t activeParticles; // live particle count
    uint32_t prevActiveBricks;
    uint32_t pad0;            // aligns pickPos to byte offset 64
    float    pickPos[4];      // xyz = world hit under mouse cursor, w = hit distance (offset 64..79)
    uint32_t minBrick[3];     // tight active MPM brick AABB min (offset 80..91)
    uint32_t maxBrick[3];     // tight active MPM brick AABB max (offset 92..103)
    uint32_t prevRenderBricks;// brick count written into 512x SDF last frame (offset 104)
    uint32_t dispPrevRender[3];// indirect args (max(prevRenderBricks,1), 1, 1) (offset 108..119)
    uint32_t secCursor;       // ring-buffer cursor for secondary particles (offset 120)
    uint32_t padLast;         // offset 124
};
static_assert(sizeof(GpuCounters) == 128, "GpuCounters must be 128 bytes");

struct ParticleMech {
    float f0[4]; // F row 0, w = damage [0..1]
    float f1[4]; // F row 1, w = Jp (plastic volume ratio)
    float f2[4]; // F row 2, w = asfloat(matFlags)
    float c0[4]; // C row 0, w = stressDiff (sigma1 - sigma2)
    float c1[4]; // C row 1, w = phaseProgress [0..1]
    float c2[4]; // C row 2, w = restVol (V0)
};
static_assert(sizeof(ParticleMech) == 96, "ParticleMech must be 96 bytes");
