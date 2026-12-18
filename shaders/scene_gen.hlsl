#include "common.hlsli"

// Procedural GPU scene generator (mode 0) and interactive Material Brush spawner (mode 1).
// gPush.u0: mode (0 = reset scene, 1 = brush spawn)
// gPush.u1: spawnStartIdx (mode 1)
// gPush.u2: spawnCount (mode 1)

RWStructuredBuffer<float4>       gPosMass  : register(u0);
RWStructuredBuffer<float4>       gVelTemp  : register(u1);
RWStructuredBuffer<ParticleMech> gMech     : register(u2);
RWByteAddressBuffer              gCounters : register(u3);

float initDensity(uint matId) {
    if (matId == MAT_GLASS)  return 2.4;
    if (matId == MAT_WATER)  return 1.0;
    if (matId == MAT_ICE)    return 0.92;
    if (matId == MAT_SNOW)   return 0.55;
    if (matId == MAT_GEL)    return 1.25;
    if (matId == MAT_MOLTEN) return 2.2;
    return 1.0;
}

float initTemp(uint matId) {
    if (matId == MAT_ICE)    return 248.0;
    if (matId == MAT_SNOW)   return 255.0;
    if (matId == MAT_MOLTEN) return 1580.0;
    return 295.0;
}

// Deterministic 3D Voronoi cell ID in [1..48] for crisp polyhedral crystal cleavage planes
uint computeVoronoiShard(float3 pos, uint matId) {
    if (matId != MAT_GLASS && matId != MAT_ICE) return 0u;
    // Spatial Voronoi lattice (~0.24m cell pitch -> realistic 15-30cm faceted crystal shards)
    float3 p = pos * 4.2 + float3(17.3, 5.1, 11.7);
    int3 base = int3(floor(p));
    float bestD2 = 1e9;
    uint bestId = 1u;
    [unroll]
    for (int dz = -1; dz <= 1; ++dz) {
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                int3 cell = base + int3(dx, dy, dz);
                uint h = pcgHash(uint(cell.x + 128) * 73856093u ^ uint(cell.y + 128) * 19349663u ^ uint(cell.z + 128) * 83492791u);
                float3 jitter = float3(
                    float(h & 255u) / 255.0,
                    float((h >> 8) & 255u) / 255.0,
                    float((h >> 16) & 255u) / 255.0
                );
                float3 seed = float3(cell) + 0.15 + 0.70 * jitter;
                float3 d = p - seed;
                float d2 = dot(d, d);
                if (d2 < bestD2) {
                    bestD2 = d2;
                    bestId = 1u + (h % 48u);
                }
            }
        }
    }
    return bestId;
}

void writeParticle(uint idx, float3 pos, float3 vel, uint matId, float tempOverride, inout uint rng) {
    float rho = initDensity(matId);
    // Unit-normalized particle rest volume (cancels identically with mass = rho * restVol in MLS-MPM)
    // Keeping mass in [0.55, 2.4] gives >20 bits of precision in int32 fixed-point atomics with huge headroom.
    float restVol = 1.0;
    float mass = rho * restVol;
    float temp = (tempOverride > 0.0) ? tempOverride : initTemp(matId);

    gPosMass[idx] = float4(pos, mass);
    gVelTemp[idx] = float4(vel, temp);

    ParticleMech m;
    m.f0 = float4(1.0, 0.0, 0.0, 0.0); // row 0, damage = 0
    m.f1 = float4(0.0, 1.0, 0.0, 1.0); // row 1, Jp = 1
    uint flaw = pcgHash(rng++) & 0xFFFu;
    uint shardId = computeVoronoiShard(pos, matId);
    m.f2 = float4(0.0, 0.0, 1.0, asfloat(packMatFlags(matId, flaw, shardId)));
    m.c0 = float4(0.0, 0.0, 0.0, 0.0);
    m.c1 = float4(0.0, 0.0, 0.0, 0.0);
    m.c2 = float4(0.0, 0.0, 0.0, restVol);
    gMech[idx] = m;
}

// Rejection-free equilateral triangular prism sampler
float3 sampleTriPrism(float3 center, float radius, float height, inout uint rng) {
    float u = rand01(rng);
    float v = rand01(rng);
    if (u + v > 1.0) { u = 1.0 - u; v = 1.0 - v; }
    float w = 1.0 - u - v;
    float2 v0 = float2(0.0, radius);
    float2 v1 = float2(-radius * 0.8660254, -radius * 0.5);
    float2 v2 = float2( radius * 0.8660254, -radius * 0.5);
    float2 xz = v0 * u + v1 * v + v2 * w;
    float y = (rand01(rng) - 0.5) * height;
    return center + float3(xz.x, y, xz.y);
}

float3 sampleBox(float3 bMin, float3 bMax, inout uint rng) {
    return lerp(bMin, bMax, float3(rand01(rng), rand01(rng), rand01(rng)));
}

float3 sampleSphere(float3 center, float radius, inout uint rng) {
    float u = rand01(rng) * 2.0 - 1.0;
    float phi = rand01(rng) * TWO_PI;
    float r = radius * pow(rand01(rng), 1.0 / 3.0);
    float s = sqrt(max(0.0, 1.0 - u * u));
    return center + r * float3(s * cos(phi), u, s * sin(phi));
}

float3 sampleCylinderY(float3 center, float rInner, float rOuter, float height, inout uint rng) {
    float r = sqrt(lerp(rInner * rInner, rOuter * rOuter, rand01(rng)));
    float a = rand01(rng) * TWO_PI;
    float y = (rand01(rng) - 0.5) * height;
    return center + float3(r * cos(a), y, r * sin(a));
}

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint tid = dtid.x;

    // Mode 1: interactive material brush spawn
    if (gPush.u0 == 1) {
        if (tid >= gPush.u2) return;
        uint dst = (gPush.u1 + tid) % gNumParticles;
        uint rng = pcgHash(dst ^ (gFrameIndex * 9781u) ^ 0xA511E9B3u);
        float3 pos = sampleSphere(gToolPos.xyz, max(0.08, gToolPos.w * 0.55), rng);
        float3 bMin, bMax;
        getSceneContainerBounds(gSceneId, bMin, bMax);
        pos = clamp(pos, bMin + 0.08, bMax - 0.08);
        float3 vel = gToolDir.xyz * 2.2 + float3(rand01(rng) - 0.5, rand01(rng) - 0.5, rand01(rng) - 0.5) * 0.4;
        writeParticle(dst, pos, vel, gToolMat, -1.0, rng);
        return;
    }

    // Mode 2: Scene 2 live pouring crucible stream (gently recycles molten reservoir range [0.60..0.93])
    if (gPush.u0 == 2) {
        if (tid >= gPush.u2) return;
        uint moltenStart = uint(float(gNumParticles) * 0.60);
        uint moltenRange = max(1u, uint(float(gNumParticles) * 0.33));
        uint dst = moltenStart + ((gPush.u1 + tid) % moltenRange);
        uint rng = pcgHash(dst ^ (gFrameIndex * 19349663u) ^ 0x7F4A7C15u);
        // Pour cleanly from tilted crucible spout lip near (0.04, 1.92, 0.0)
        float3 spout = float3(0.04, 1.92, 0.0);
        float3 pos = sampleCylinderY(spout, 0.0, 0.13, 0.14, rng);
        float sway = sin(gSimTime * 2.1) * 0.18;
        float3 vel = float3(-0.32 + sway, -2.35, (rand01(rng) - 0.5) * 0.25);
        writeParticle(dst, pos, vel, MAT_MOLTEN, 1660.0 + 180.0 * rand01(rng), rng);
        return;
    }

    // Mode 0: full scene generation
    if (tid >= gNumParticles) return;
    uint rng = pcgHash(tid * 1664525u + gSceneId * 1013904223u + 1337u);
    float frac = float(tid) / float(max(gNumParticles, 1u));

    float3 pos = float3(0.0, 1.0, 0.0);
    float3 vel = float3(0.0, 0.0, 0.0);
    uint matId = MAT_GLASS;
    float tempOvr = -1.0;

    if (gSceneId == 0) {
        // Scenario 1: Optical Shatter & Stress Lab
        // - Tall optical flint glass prism at center-right (struck cleanly by impactor!)
        // - Second standing crystal monolith behind-right
        // - Hyperelastic photoelastic gel arch + heavy compressing cylinder on left (smooth vivid stress fringes!)
        // - Soft translucent snow cushion catching shards
        if (frac < 0.36) {
            pos = sampleTriPrism(float3(0.45, 0.98, 0.0), 0.52, 1.62, rng);
            matId = MAT_GLASS;
        } else if (frac < 0.52) {
            float3 local = sampleBox(float3(-0.16, -0.68, -0.46), float3(0.16, 0.68, 0.46), rng);
            float ca = cos(-0.42), sa = sin(-0.42);
            pos = float3(0.05 + local.x * ca - local.z * sa, 0.84 + local.y, -1.05 + local.x * sa + local.z * ca);
            matId = MAT_GLASS;
        } else if (frac < 0.78) {
            // Photoelastic gel specimen block with smooth bottom arch cutout to concentrate stress fringes
            float3 p = sampleBox(float3(-1.62, 0.16, -0.42), float3(-0.52, 1.12, 0.42), rng);
            float2 rel = float2(p.x + 1.07, p.y - 0.16);
            if (length(rel) < 0.28) {
                p.y += 0.52;
            }
            pos = p;
            matId = MAT_GEL;
        } else if (frac < 0.90) {
            // Compressing gel cylinder gently dropping onto gel arch
            pos = sampleCylinderY(float3(-1.07, 1.38, 0.0), 0.0, 0.34, 0.38, rng);
            vel = float3(0.0, -1.1, 0.0);
            matId = MAT_GEL;
        } else {
            // Smaller snow cushion off to front-right corner so prism + caustics stay completely unobstructed!
            pos = sampleBox(float3(1.15, 0.16, 0.65), float3(2.05, 0.44, 1.35), rng);
            matId = MAT_SNOW;
        }
    } else if (gSceneId == 1) {
        // Scenario 2: Molten Glass & Ice Foundry (disjoint volumes, zero overlap!)
        if (frac < 0.38) {
            if (frac < 0.22) {
                pos = sampleBox(float3(-1.25, 0.16, -0.95), float3(1.25, 0.62, 0.95), rng);
            } else if (frac < 0.30) {
                pos = sampleTriPrism(float3(-0.78, 0.96, 0.28), 0.42, 0.66, rng);
            } else {
                pos = sampleTriPrism(float3(0.78, 0.94, -0.25), 0.40, 0.62, rng);
            }
            matId = MAT_ICE;
        } else if (frac < 0.60) {
            if (frac < 0.49) {
                pos = sampleBox(float3(-2.15, 0.16, -1.20), float3(-1.30, 0.78, 1.20), rng);
            } else {
                pos = sampleBox(float3(1.30, 0.16, -1.20), float3(2.15, 0.72, 1.20), rng);
            }
            float dx = (pos.x < 0.0) ? (pos.x + 1.72) : (pos.x - 1.72);
            float mound = max(0.0, 1.0 - (dx * dx * 1.4 + pos.z * pos.z * 0.32));
            pos.y = 0.16 + (pos.y - 0.16) * (0.45 + 0.80 * mound);
            matId = MAT_SNOW;
        } else if (frac < 0.93) {
            if (frac < 0.76) {
                // Pouring incandescent molten stream emerging from the overhead graphite crucible!
                pos = sampleSphere(float3(0.04, 1.62, 0.0), 0.36, rng);
                vel = float3(-0.22, -2.2, 0.08);
            } else {
                // Streaming glowing molten glass column impacting the ice ridge
                pos = sampleCylinderY(float3(0.02, 1.02, 0.0), 0.0, 0.19, 0.68, rng);
                vel = float3(-0.10, -2.6, 0.0);
            }
            matId = MAT_MOLTEN;
            tempOvr = 1520.0 + 240.0 * rand01(rng);
        } else {
            // Shallow clear turquoise meltwater pool around front of ice slab
            pos = sampleBox(float3(-1.25, 0.16, 0.98), float3(1.25, 0.34, 1.48), rng);
            matId = MAT_WATER;
            tempOvr = 278.0;
        }
    } else {
        // Scenario 3: Wave Tank & Submerged Crystal Caustics (sculpted plunging surf wave + crystal lagoon!)
        if (frac < 0.68) {
            if (frac < 0.40) {
                // Sculpted forward-sloping ocean surf swell ramping cleanly to a plunging crest at x ~ -1.35!
                float u = rand01(rng);
                float v = rand01(rng);
                float w = rand01(rng);
                float wx = lerp(-2.50, -0.58, u);
                // Smooth steepening wave profile: deeper trough on left, high curling crest on right face
                float crest = exp(-pow((wx + 1.28) / 0.62, 2.0));
                float maxH = lerp(0.88, 1.66, crest) * smoothstep(-0.52, -0.95, wx) + 0.56 * smoothstep(-0.95, -0.52, wx);
                float wy = lerp(0.16, maxH, v);
                float wz = lerp(-1.44, 1.44, w);
                pos = float3(wx, wy, wz);
                // Plunging wave kinematics: faster horizontal surge + slight upward curl near top crest!
                float topFrac = saturate((wy - 0.58) / 1.05);
                vel = float3(1.15 + 1.85 * topFrac * crest, 0.38 * topFrac * (1.0 - u), 0.0);
            } else {
                // Crystal-clear deeper lagoon covering the submerged diamond-cut glass prisms
                pos = sampleBox(float3(-0.56, 0.16, -1.44), float3(2.54, 0.60, 1.44), rng);
                if (length(pos.xz - float2(0.55, 0.0)) < 0.56) pos.x = -0.56 + rand01(rng) * 0.50;
                if (length(pos.xz - float2(1.68, -0.35)) < 0.44) pos.x = -0.56 + rand01(rng) * 0.50;
                vel = float3(0.12, 0.0, 0.0);
            }
            matId = MAT_WATER;
        } else if (frac < 0.85) {
            // Submerged dispersive optical glass prisms resting on sunlit travertine floor
            if (frac < 0.76) {
                pos = sampleTriPrism(float3(0.55, 0.58, 0.0), 0.50, 0.82, rng);
            } else {
                pos = sampleTriPrism(float3(1.68, 0.50, -0.35), 0.40, 0.66, rng);
            }
            matId = MAT_GLASS;
        } else if (frac < 0.94) {
            // Floating glacial ice blocks riding cleanly in the clear surf
            if (frac < 0.895) {
                pos = sampleBox(float3(-0.32, 0.64, 0.48), float3(0.30, 1.04, 1.08), rng);
            } else {
                pos = sampleBox(float3(0.98, 0.64, 0.52), float3(1.54, 1.00, 1.08), rng);
            }
            matId = MAT_ICE;
        } else {
            // Photoelastic gel buoy bobbing in the surf
            pos = sampleSphere(float3(-0.08, 0.94, -0.62), 0.28, rng);
            matId = MAT_GEL;
        }
    }

    writeParticle(tid, pos, vel, matId, tempOvr, rng);

    if (tid == 0) {
        gCounters.Store(CNT_ACTIVE_PARTICLES, gNumParticles);
    }
}
