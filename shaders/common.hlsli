#ifndef COMMON_HLSLI
#define COMMON_HLSLI

// Shared constants matching src/sim_types.h
static const uint GRID_X = 256;
static const uint GRID_Y = 160;
static const uint GRID_Z = 256;

static const uint BRICK_SIZE = 4;
static const uint BRICK_CELLS = 64;
static const uint BRICK_DIM_X = 64;
static const uint BRICK_DIM_Y = 40;
static const uint BRICK_DIM_Z = 64;
static const uint BRICK_LUT_SIZE = 163840;

static const uint COARSE_X = 16;
static const uint COARSE_Y = 10;
static const uint COARSE_Z = 16;
static const uint COARSE_COUNT = 2560;

static const uint MAX_BRICKS = 49152;
static const uint BRICK_HASH_SIZE = 131072;
static const uint BRICK_HASH_MASK = 131071;
static const uint MAX_TILES = 131072;
static const uint MAX_EMISSIVE_BRICKS = 8192;

static const uint PHOTON_HASH_SIZE = 524288;
static const uint PHOTON_HASH_MASK = 524287;
static const uint PHOTON_COUNT = 1048576;

static const uint FINE_X = 512;
static const uint FINE_Y = 320;
static const uint FINE_Z = 512;
static const uint FINE_BRICK_CELLS = 512;

static const uint VOL_X = 160;
static const uint VOL_Y = 96;
static const uint VOL_Z = 160;
static const uint VOL_CELLS = 2457600;

static const uint MAX_SEC_PARTICLES = 131072;
static const uint MAX_SEC_MASK = 131071;

static const uint INVALID_BRICK = 0xFFFFFFFFu;

static const float3 DOMAIN_MIN = float3(-4.0, 0.0, -4.0);
static const float3 DOMAIN_SIZE = float3(8.0, 5.0, 8.0);
static const float3 DOMAIN_MAX = float3(4.0, 5.0, 4.0);
static const float3 INV_DOMAIN_SIZE = float3(1.0 / 8.0, 1.0 / 5.0, 1.0 / 8.0);
static const float  GRID_DX = 0.03125;
static const float  GRID_INV_DX = 32.0;
static const float  FINE_DX = 0.015625;
static const float  FINE_INV_DX = 64.0;

static const uint POL_OFF  = 0;
static const uint POL_LENS = 1;
static const uint POL_FULL = 2;

static const float PI = 3.14159265359;
static const float TWO_PI = 6.28318530718;
static const float INV_PI = 0.31830988618;

// Materials
static const uint MAT_GLASS  = 0;
static const uint MAT_WATER  = 1;
static const uint MAT_ICE    = 2;
static const uint MAT_SNOW   = 3;
static const uint MAT_GEL    = 4;
static const uint MAT_MOLTEN = 5;

// Tools
static const uint TOOL_BLAST = 0;
static const uint TOOL_TORCH = 1;
static const uint TOOL_CRYO  = 2;
static const uint TOOL_BRUSH = 3;

// Debug views
static const uint VIEW_FINAL        = 0;
static const uint VIEW_POLARIZER    = 1;
static const uint VIEW_CAUSTICS     = 2;
static const uint VIEW_GI_SSS       = 3;
static const uint VIEW_BRICKS_SDF   = 4;
static const uint VIEW_PHYSICS_DIAG = 5;

// Fixed-point atomic scales (int32, cross-API DX12 + Vulkan portable)
static const float FP_MASS   = 65536.0;
static const float FP_MOM    = 16384.0;
static const float FP_TEMP   = 1024.0;
static const float FP_STRESS = 8192.0;
static const float FP_PHOTON = 4096.0;
static const float FP_FINE   = 4096.0;
static const float FP_VOL    = 1024.0;

// Particle mechanical state (96 bytes = 6 float4s, SoA paired with pPosMass & pVelTemp)
struct ParticleMech {
    float4 f0; // F row 0, w = damage [0..1]
    float4 f1; // F row 1, w = Jp (plastic volume ratio)
    float4 f2; // F row 2, w = asfloat(matFlags)
    float4 c0; // C row 0, w = stressDiff (sigma1 - sigma2)
    float4 c1; // C row 1, w = phaseProgress [0..1]
    float4 c2; // C row 2, w = restVol (V0)
};

uint packMatFlags(uint matId, uint flawSeed, uint extraFlags) {
    return (matId & 0xFu) | ((flawSeed & 0xFFFu) << 4) | ((extraFlags & 0xFFFFu) << 16);
}

uint unpackMatId(uint matFlags) {
    return matFlags & 0xFu;
}

float unpackFlawFactor(uint matFlags) {
    // Returns micro-flaw heterogeneity multiplier in [0.65, 1.35] for realistic crack branching
    uint s = (matFlags >> 4) & 0xFFFu;
    return 0.65 + 0.70 * (float(s) / 4095.0);
}

uint unpackShardId(uint matFlags) {
    return (matFlags >> 16) & 0x3Fu;
}

bool unpackCleaved(uint matFlags) {
    return ((matFlags >> 22) & 1u) != 0u;
}

// Counter byte offsets inside GpuCounters RWByteAddressBuffer
static const uint CNT_ACTIVE_BRICKS      = 0;
static const uint CNT_TOTAL_TILES        = 4;
static const uint CNT_EMISSIVE_BRICKS    = 8;
static const uint CNT_PHOTON_HITS        = 12;
static const uint CNT_DISP_BRICKS        = 16; // 3 uints
static const uint CNT_DISP_TILES         = 28; // 3 uints
static const uint CNT_DISP_BRICKS64      = 40; // 3 uints
static const uint CNT_ACTIVE_PARTICLES   = 52;
static const uint CNT_PREV_BRICKS        = 56;
static const uint CNT_PICK_POS           = 64; // float4(worldPos.xyz, hitDist) as uint4
static const uint CNT_MIN_BRICK_X        = 80;
static const uint CNT_MIN_BRICK_Y        = 84;
static const uint CNT_MIN_BRICK_Z        = 88;
static const uint CNT_MAX_BRICK_X        = 92;
static const uint CNT_MAX_BRICK_Y        = 96;
static const uint CNT_MAX_BRICK_Z        = 100;
static const uint CNT_PREV_RENDER_BRICKS = 104;
static const uint CNT_DISP_PREV_RENDER   = 108; // 3 uints (108..119)
static const uint CNT_SEC_CURSOR         = 120;

// Scene 3 submerged low-profile wave-maker paddle position and velocity
void getWavePaddle(float simTime, out float px, out float vx) {
    float t0 = 0.25;
    if (simTime <= t0) {
        px = -2.56;
        vx = 0.0;
        return;
    }
    float w = 2.6;
    float amp = 0.22;
    float dt = simTime - t0;
    px = -2.56 + amp * (1.0 - cos(dt * w));
    vx = amp * w * sin(dt * w);
}

// Scene container / tank bounds helper (used identically by physics collision & ray tracer!)
void getSceneContainerBounds(uint sceneId, out float3 bMin, out float3 bMax) {
    if (sceneId == 2) {
        // Scene 3: Wave Tank & Submerged Crystal Caustics (glass aquarium walls)
        bMin = float3(-2.65, 0.14, -1.55);
        bMax = float3( 2.65, 4.40,  1.55);
    } else if (sceneId == 1) {
        // Scene 2: Molten Glass & Ice Foundry (hearth basin)
        bMin = float3(-2.80, 0.14, -2.20);
        bMax = float3( 2.80, 4.50,  2.20);
    } else {
        // Scene 1: Optical Shatter & Stress Lab (stone optical table)
        bMin = float3(-3.20, 0.14, -2.40);
        bMax = float3( 3.20, 4.50,  2.40);
    }
}

// Scene 1 moving heavy impactor sphere (cleaves upper glass prism crown cleanly, stops before touching gel arch!)
float4 getSceneImpactor(uint sceneId, float simTime, out float3 vel) {
    vel = float3(0, 0, 0);
    if (sceneId != 0) return float4(0, -100, 0, 0);
    float t0 = 0.06;
    float r = 0.21;
    if (simTime < t0) {
        return float4(2.05, 1.34, 0.0, r);
    }
    float t = simTime - t0;
    float dur = 0.24;
    if (t < dur) {
        float x = 2.05 - 7.2 * t; // reaches x = +0.32 (cleaving cleanly through upper prism at x = 0.45!)
        vel = float3(-7.2, 0.0, 0.0);
        return float4(x, 1.34, 0.0, r);
    }
    float t2 = t - dur;
    // Heavy deceleration after shattering upper prism -> rolls gently to rest without hitting gel at x = -1.07!
    float vx = -2.2 * exp(-t2 * 7.5);
    float x = (2.05 - 7.2 * dur) + (2.2 / 7.5) * (exp(-t2 * 7.5) - 1.0);
    float y = max(0.14 + r, 1.34 - 0.5 * 9.81 * t2 * t2);
    float vy = (y > 0.14 + r) ? (-9.81 * t2) : 0.0;
    vel = float3(vx, vy, 0.0);
    return float4(max(x, 0.02), y, 0.0, r);
}

// 64-byte Push Constants (b0 -> root constants in DX12, push_constant in SPIR-V)
struct PushConstants {
    uint  u0, u1, u2, u3;
    uint  u4, u5, u6, u7;
    float f0, f1, f2, f3;
    float f4, f5, f6, f7;
};

#ifdef __spirv__
[[vk::push_constant]]
#endif
ConstantBuffer<PushConstants> gPush : register(b0);

// Frame Uniforms (b1) matching FrameUniforms in src/sim_types.h
cbuffer FrameCB : register(b1) {
    float4 gCamPos;          // xyz = world pos, w = fovY
    float4 gCamRight;        // xyz = right, w = aspect
    float4 gCamUp;           // xyz = up, w = nearPlane
    float4 gCamForward;      // xyz = forward, w = jitterX
    float4 gPrevCamPos;      // xyz = prev world pos, w = jitterY
    row_major float4x4 gViewProj;
    row_major float4x4 gPrevViewProj;

    uint gWidth;
    uint gHeight;
    uint gFrameIndex;
    uint gNumParticles;

    uint gActiveParticles;
    uint gSceneId;
    uint gDebugView;
    uint gFlags;

    float gDt;
    float gSimTime;
    float gSunAzimuth;
    float gSunElevation;

    float4 gSunDir;          // xyz = dir toward sun, w = intensity
    float4 gSpotPos;         // xyz = spot/laser pos, w = intensity
    float4 gSpotDir;         // xyz = spot dir, w = cosHalfAngle

    float4 gToolPos;         // xyz = hit point, w = radius
    float4 gToolDir;         // xyz = dir, w = strength
    uint   gToolId;
    uint   gToolMat;
    uint   gToolActive;
    uint   gDiagMode;

    float gFps;
    float gFrameMs;
    float gMpmMs;
    float gRenderMs;

    float gSdfMs;
    float gCausticMs;
    float gDenoiseMs;
    float gExposure;

    uint gHudActiveBricks;
    uint gHudPhotonHits;
    uint gBackendId;
    uint gResetAccum;

    uint  gPolarizerMode;
    uint  gBulletTime;
    float gVolMs;
    float gLensRadius;

    float2 gLensPos;
    float  gSimDtFrame;
    float  gPadOpt;
};

SamplerState gLinearClamp : register(s0);
SamplerState gPointClamp  : register(s1);

// Fast PCG hash & RNG
uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint state) {
    state = pcgHash(state);
    return float(state & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

// 3D Morton code (6 bits per axis -> 18 bits total, covers 64x40x64 bricks)
uint part1By2(uint n) {
    n &= 0x3Fu;
    n = (n | (n << 8)) & 0x0000F00Fu;
    n = (n | (n << 4)) & 0x000C30C3u;
    n = (n | (n << 2)) & 0x00249249u;
    return n;
}

uint morton3D(uint3 c) {
    return part1By2(c.x) | (part1By2(c.y) << 1) | (part1By2(c.z) << 2);
}

uint packBrickCoord(uint3 b) {
    return (b.x & 0xFFu) | ((b.y & 0xFFu) << 8) | ((b.z & 0xFFu) << 16);
}

uint3 unpackBrickCoord(uint packed) {
    return uint3(packed & 0xFFu, (packed >> 8) & 0xFFu, (packed >> 16) & 0xFFu);
}

uint brickLutIndex(uint3 b) {
    return b.x + b.y * BRICK_DIM_X + b.z * (BRICK_DIM_X * BRICK_DIM_Y);
}

uint localCellIndex(uint3 lc) {
    return lc.x + lc.y * 4u + lc.z * 16u;
}

uint fineCellIndex(uint3 fc) {
    return fc.x + fc.y * 8u + fc.z * 64u;
}

uint volCellIndex(uint3 vc) {
    return vc.x + vc.y * VOL_X + vc.z * (VOL_X * VOL_Y);
}

// Physical Airy thin-film spectral reflectance across 4 wavelengths (thickness in nm)
float4 evalThinFilmReflectance(float cosI, float nFilm, float thicknessNm, float4 lambdas) {
    float sinT2 = (1.0 - cosI * cosI) / max(nFilm * nFilm, 1.01);
    float cosT = sqrt(max(0.01, 1.0 - sinT2));
    float opd = 2.0 * nFilm * thicknessNm * cosT;
    float4 phase = TWO_PI * opd / max(lambdas, 350.0);
    // Air-film-substrate interference modulation (classic soap/bismuth/AR-coating spectrum)
    return 0.5 - 0.5 * cos(phase + 0.5 * PI);
}

// Analytical CIE 1931 2-deg color matching functions (Wyman et al. 2013 piecewise Gaussian fit)
float3 wavelengthToXYZ(float lambdaNm) {
    float t1 = (lambdaNm - 442.0) * ((lambdaNm < 442.0) ? 0.0624 : 0.0374);
    float t2 = (lambdaNm - 599.8) * ((lambdaNm < 599.8) ? 0.0264 : 0.0323);
    float t3 = (lambdaNm - 501.1) * ((lambdaNm < 501.1) ? 0.0490 : 0.0382);
    float x = 0.362 * exp(-0.5 * t1 * t1) + 1.056 * exp(-0.5 * t2 * t2) - 0.065 * exp(-0.5 * t3 * t3);

    float u1 = (lambdaNm - 568.8) * ((lambdaNm < 568.8) ? 0.0213 : 0.0247);
    float u2 = (lambdaNm - 530.9) * ((lambdaNm < 530.9) ? 0.0613 : 0.0322);
    float y = 0.821 * exp(-0.5 * u1 * u1) + 0.286 * exp(-0.5 * u2 * u2);

    float v1 = (lambdaNm - 437.0) * ((lambdaNm < 437.0) ? 0.0845 : 0.0278);
    float v2 = (lambdaNm - 459.0) * ((lambdaNm < 459.0) ? 0.0385 : 0.0725);
    float z = 1.217 * exp(-0.5 * v1 * v1) + 0.681 * exp(-0.5 * v2 * v2);

    return max(float3(x, y, z), 0.0);
}

float3 xyzToLinearSRGB(float3 xyz) {
    float r =  3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z;
    float g = -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z;
    float b =  0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z;
    return float3(r, g, b);
}

// Cauchy/Sellmeier dispersive refractive index n(lambda) in nm
float materialIOR(uint matId, float lambdaNm) {
    float lamUm = lambdaNm * 0.001;
    float invL2 = 1.0 / (lamUm * lamUm);
    float invL4 = invL2 * invL2;
    if (matId == MAT_GLASS) {
        // High-dispersion optical flint glass (dramatic prism rainbows, n_d ~ 1.72, strong dispersion)
        return 1.66 + 0.0185 * invL2 + 0.0014 * invL4;
    }
    if (matId == MAT_WATER) {
        // Clear liquid water (n_d ~ 1.333)
        return 1.320 + 0.0046 * invL2;
    }
    if (matId == MAT_ICE) {
        // Glacial ice (n_d ~ 1.309)
        return 1.298 + 0.0038 * invL2;
    }
    if (matId == MAT_GEL) {
        // Photoelastic polyurethane/polycarbonate gel (n_d ~ 1.51)
        return 1.485 + 0.0090 * invL2;
    }
    if (matId == MAT_MOLTEN) {
        return 1.58 + 0.0110 * invL2;
    }
    return 1.35; // snow/wax micro-facet IOR
}

// Planck blackbody spectral radiance normalized for visual HDR scale (lambda in nm, T in Kelvin)
float blackbodyRadiance(float lambdaNm, float tempK) {
    if (tempK < 650.0) return 0.0;
    float l = lambdaNm * 1e-9;
    // c2 = h*c/k_B = 1.438776877e-2 m*K
    float x = 1.438776877e-2 / (l * tempK);
    if (x > 60.0) return 0.0;
    float lUm = lambdaNm * 0.001;
    float l5 = lUm * lUm * lUm * lUm * lUm;
    float rad = 1.0 / (l5 * (exp(x) - 1.0));
    // Normalized so 1550 K @ 620nm ~ 11.0 HDR, 1200 K ~ 1.1 (cherry-orange), 1800 K ~ 42 (white-gold)
    return rad * 2400000.0;
}

// Spectral reflectance helper from RGB albedo (smooth 3-band spectral upsampling)
float rgbToSpectrum(float3 rgb, float lambdaNm) {
    float r = exp(-0.5 * pow((lambdaNm - 615.0) / 62.0, 2.0));
    float g = exp(-0.5 * pow((lambdaNm - 540.0) / 52.0, 2.0));
    float b = exp(-0.5 * pow((lambdaNm - 455.0) / 48.0, 2.0));
    float wSum = max(r + g + b, 1e-4);
    return (rgb.r * r + rgb.g * g + rgb.b * b) / wSum;
}

// ACES fitted filmic tone map
float3 acesFilmic(float3 x) {
    float3 a = x * (2.51 * x + 0.03);
    float3 b = x * (2.43 * x + 0.59) + 0.14;
    return saturate(a / max(b, 1e-5));
}

float3 linearToSRGB(float3 c) {
    c = max(c, 0.0);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    return lerp(lo, hi, step(0.0031308, c));
}

#endif
