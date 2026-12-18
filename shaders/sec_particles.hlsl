#include "common.hlsli"

// Secondary GPU Ballistic Particles (131K): ember sparks, billowing quench steam, wave spray, crystal micro-shards!
// gPush.u0 == 0: Reset all secondary particles (divUp(MAX_SEC_PARTICLES, 64))
// gPush.u0 == 1: Spawn from active MPM bricks (indirect CNT_DISP_BRICKS, 64 threads/brick)
// gPush.u0 == 2: Advect ballistic physics + splat billowing steam puffs into 3D gVolCurr (divUp(MAX_SEC_PARTICLES, 64))
// gPush.u0 == 3: Depth-tested screen-space HDR streak/sparkle splat into gRawSpec (divUp(MAX_SEC_PARTICLES, 64))

StructuredBuffer<uint>   gBrickCoords : register(t0);
StructuredBuffer<uint>   gBrickLUT    : register(t1);
StructuredBuffer<int4>   gMassMom     : register(t2);
StructuredBuffer<float4> gBrickOpt    : register(t3);
Texture2D<float4>        gGBuf0       : register(t8);

RWStructuredBuffer<float4> gSecPosLife : register(u0); // xyz = world pos, w = remaining life (<=0 dead)
RWStructuredBuffer<float4> gSecVelType : register(u1); // xyz = velocity, w = asfloat((seed<<4) | type)
RWByteAddressBuffer        gCounters   : register(u2);
RWStructuredBuffer<int4>   gVolCurr    : register(u3);
RWTexture2D<float4>        gRawSpec    : register(u8);

static const uint SEC_NONE    = 0;
static const uint SEC_SPARK   = 1; // glowing orange molten quench ember streak
static const uint SEC_STEAM   = 2; // rising curl-noise volumetric quench steam puff
static const uint SEC_SPRAY   = 3; // sunlit white breaking-wave water droplet
static const uint SEC_GLITTER = 4; // glittering dispersive fractured crystal dust

float3 curlNoise3(float3 p, float t) {
    float3 q = p * 2.4 + float3(0.0, -t * 1.4, 0.0);
    return float3(
        sin(q.y * 1.7 + cos(q.z * 2.1)),
        0.5 + 0.5 * cos(q.x * 1.9 + sin(q.z * 1.5)),
        cos(q.x * 2.1 - sin(q.y * 1.6))
    );
}

void spawnOne(float3 pos, float3 vel, float life, uint type, uint seed) {
    uint slot;
    gCounters.InterlockedAdd(CNT_SEC_CURSOR, 1u, slot);
    slot &= MAX_SEC_MASK;
    gSecPosLife[slot] = float4(pos, life);
    gSecVelType[slot] = float4(vel, asfloat(((seed & 0x0FFFFFFFu) << 4) | (type & 0xFu)));
}

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint mode = gPush.u0;

    // Mode 0: Reset all secondary particles
    if (mode == 0) {
        uint idx = dtid.x;
        if (idx >= MAX_SEC_PARTICLES) return;
        gSecPosLife[idx] = float4(0, -100, 0, 0);
        gSecVelType[idx] = float4(0, 0, 0, 0);
        return;
    }

    // Mode 1: Spawn directly from active MPM brick cells (zero CPU intervention!)
    if (mode == 1) {
        if ((gFlags & 4u) != 0u) return; // paused
        uint bId = gid.x;
        if (bId >= MAX_BRICKS) return;
        uint cellIdx = bId * 64u + tid;

        float4 vm = asfloat(gMassMom[cellIdx]);
        if (vm.w <= 1e-4) return;

        float4 opt = gBrickOpt[cellIdx];
        float temp = opt.x;
        uint pk = asuint(opt.w);
        uint matId = pk & 0xFu;
        float dmg = float((pk >> 4) & 0xFFu) * (1.0 / 255.0);

        uint3 bCoord = unpackBrickCoord(gBrickCoords[bId]);
        uint3 lc = uint3(tid & 3u, (tid >> 2) & 3u, (tid >> 4) & 3u);
        float3 wp = DOMAIN_MIN + (float3(bCoord * 4u + lc) + 0.5) * GRID_DX;

        uint rng = pcgHash(cellIdx * 747796405u ^ (gFrameIndex * 2654435761u) ^ 0x9E3779B9u);
        float3 vel = vm.xyz;
        float spd = length(vel);

        // 1. Molten quench steam + crisp flying orange ember sparks!
        if (temp > 760.0) {
            bool nearQuench = (wp.y < 1.15 && (temp < 1420.0 || spd > 1.25));
            if (nearQuench && rand01(rng) < 0.024) {
                float3 j = float3(rand01(rng)-0.5, rand01(rng), rand01(rng)-0.5);
                if (rand01(rng) < 0.36) {
                    float3 sv = vel * 0.45 + float3(j.x * 4.2, 2.0 + j.y * 3.6, j.z * 4.2);
                    spawnOne(wp + float3(0, 0.05, 0), sv, 0.35 + 0.55 * rand01(rng), SEC_SPARK, pcgHash(rng++));
                } else {
                    float3 sv = float3(j.x * 0.70, 0.90 + j.y * 1.00, j.z * 0.70);
                    spawnOne(wp + float3(0, 0.05, 0), sv, 0.85 + 1.15 * rand01(rng), SEC_STEAM, pcgHash(rng++));
                }
            }
        }
        // 2. Delicate sunlit spray droplets hugging fast breaking ocean wave crests!
        else if (matId == MAT_WATER && spd > 2.35 && wp.y > 0.88) {
            if (rand01(rng) < 0.0055) {
                float3 j = float3(rand01(rng)-0.5, rand01(rng), rand01(rng)-0.5);
                float3 sv = vel * 0.82 + float3(j.x * 0.75, 0.35 + j.y * 0.75, j.z * 0.75);
                spawnOne(wp + float3(0, 0.025, 0), sv, 0.22 + 0.32 * rand01(rng), SEC_SPRAY, pcgHash(rng++));
            }
        }
        // 3. Subtle diamond micro-shard sparkles off fracturing glass/ice!
        else if ((matId == MAT_GLASS || matId == MAT_ICE) && dmg > 0.56 && spd > 1.35) {
            if (rand01(rng) < 0.0042) {
                float3 j = float3(rand01(rng)-0.5, rand01(rng)-0.2, rand01(rng)-0.5);
                float3 sv = vel * 0.95 + j * 1.6;
                spawnOne(wp, sv, 0.35 + 0.55 * rand01(rng), SEC_GLITTER, pcgHash(rng++));
            }
        }
        return;
    }

    uint idx = dtid.x;
    if (idx >= MAX_SEC_PARTICLES) return;

    float4 pl = gSecPosLife[idx];
    if (pl.w <= 0.0) return;

    float4 vt = gSecVelType[idx];
    uint meta = asuint(vt.w);
    uint type = meta & 0xFu;
    uint seed = meta >> 4;

    // Mode 2: Ballistic advection + volumetric steam density splat into gVolCurr
    if (mode == 2) {
        float3 pos = pl.xyz;
        float  life = pl.w;
        float3 vel = vt.xyz;

        if ((gFlags & 4u) == 0u) {
            float dt = max(gSimDtFrame * 3.8, 0.001); // lively visual advection scaled cleanly with bullet-time!
            life -= dt;
            if (life <= 0.0) {
                gSecPosLife[idx].w = 0.0;
                return;
            }
            bool zeroG = ((gFlags & 2u) != 0u);
            if (type == SEC_STEAM) {
                float3 curl = curlNoise3(pos, gSimTime);
                vel += (float3(curl.x * 0.9, zeroG ? 0.2 : 1.55, curl.z * 0.9) - vel * 1.45) * dt;
                pos += vel * dt;
            } else if (type == SEC_SPARK) {
                float3 curl = curlNoise3(pos * 1.8, gSimTime * 2.0);
                vel += (float3(curl.x * 1.2, zeroG ? 0.0 : -6.2, curl.z * 1.2) - vel * 0.65) * dt;
                pos += vel * dt;
                if (pos.y < 0.15) {
                    pos.y = 0.15;
                    vel.y = abs(vel.y) * 0.48;
                    vel.xz *= 0.78;
                }
            } else {
                vel.y += (zeroG ? 0.0 : -9.81) * dt;
                vel *= exp(-0.35 * dt);
                pos += vel * dt;
                if (pos.y < 0.15) {
                    if (type == SEC_SPRAY) { life = 0.0; }
                    else { pos.y = 0.15; vel.y = abs(vel.y) * 0.35; vel.xz *= 0.72; }
                }
            }
            gSecPosLife[idx] = float4(pos, life);
            gSecVelType[idx] = float4(vel, vt.w);
        }

        // Splat active steam puffs into 160x96x160 3D volumetric grid (even when paused so capture stays full!)
        if (type == SEC_STEAM && life > 0.0) {
            float3 uvw = (pos - DOMAIN_MIN) * INV_DOMAIN_SIZE;
            if (all(uvw > 0.01) && all(uvw < 0.99)) {
                int3 vc0 = int3(uvw * float3(VOL_X, VOL_Y, VOL_Z));
                float fade = saturate(life * 1.3) * saturate((2.0 - life) * 2.5);
                // Warm orange molten under-glow near the foundry hearth (y < 1.3m)
                float fireGlow = exp(-max(0.0, pos.y - 0.55) * 1.85) * fade * 0.065;
                int igX = int(round(fireGlow * 1.15 * 65536.0));
                int igY = int(round(fireGlow * 0.52 * 65536.0));
                int igZ = int(round(fireGlow * 0.08 * 65536.0));

                [unroll]
                for (int dz = -1; dz <= 1; ++dz) {
                    [unroll]
                    for (int dy = -1; dy <= 1; ++dy) {
                        [unroll]
                        for (int dx = -1; dx <= 1; ++dx) {
                            int3 vc = vc0 + int3(dx, dy, dz);
                            if (any(vc < 0) || vc.x >= int(VOL_X) || vc.y >= int(VOL_Y) || vc.z >= int(VOL_Z)) continue;
                            float r2 = float(dx*dx + dy*dy + dz*dz);
                            float w = (r2 < 0.5) ? 1.0 : ((r2 < 1.5) ? 0.55 : 0.22);
                            uint vIdx = volCellIndex(uint3(vc));
                            int dens = int(round(w * fade * 0.22 * FP_VOL));
                            if (dens > 0) InterlockedAdd(gVolCurr[vIdx].w, dens);
                            if (igX > 0 && r2 < 1.5) {
                                InterlockedAdd(gVolCurr[vIdx].x, int(float(igX) * w));
                                InterlockedAdd(gVolCurr[vIdx].y, int(float(igY) * w));
                                InterlockedAdd(gVolCurr[vIdx].z, int(float(igZ) * w));
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // Mode 3: Screen-space depth-tested HDR particle streak/sparkle splat into gRawSpec!
    if (mode == 3) {
        if (type == SEC_STEAM || type == SEC_NONE) return;
        if (gDebugView >= VIEW_CAUSTICS) return;

        float3 pHead = pl.xyz;
        float3 vel   = vt.xyz;
        float  life  = pl.w;
        float  streakLen = (type == SEC_SPARK) ? 0.018 : ((type == SEC_SPRAY) ? 0.008 : 0.005);
        float3 pTail = pHead - vel * streakLen;

        float4 c0 = mul(float4(pHead, 1.0), gViewProj);
        float4 c1 = mul(float4(pTail, 1.0), gViewProj);
        if (c0.w <= 0.1 || c1.w <= 0.1) return;

        float2 uv0 = float2(c0.x / c0.w * 0.5 + 0.5, 0.5 - c0.y / c0.w * 0.5);
        float2 uv1 = float2(c1.x / c1.w * 0.5 + 0.5, 0.5 - c1.y / c1.w * 0.5);
        if (any(uv0 < -0.02) || any(uv0 > 1.02)) return;

        float distCam = length(pHead - gCamPos.xyz);

        // Compute spectral/physical HDR color per secondary type
        float3 col = float3(1, 1, 1);
        float fade = saturate(life * 2.4);
        if (type == SEC_SPARK) {
            float hot = saturate(life * 1.4);
            col = lerp(float3(1.8, 0.30, 0.02), float3(4.5, 1.9, 0.38), hot) * (1.35 * fade);
        } else if (type == SEC_SPRAY) {
            col = float3(0.85, 0.96, 1.05) * (0.95 * fade);
        } else {
            // Crisp diamond-white crystal micro-shard glint with delicate spectral tint
            float lam = 430.0 + float(seed & 255u) * (280.0 / 255.0);
            float3 glint = max(xyzToLinearSRGB(wavelengthToXYZ(lam)), 0.0);
            float tw = 0.40 + 0.60 * pow(abs(sin(gSimTime * 18.0 + float(seed))), 4.0);
            col = lerp(float3(1.0, 1.02, 1.08), glint * 1.6, 0.28) * (1.8 * tw * fade);
        }

        // Polarizer dims non-birefringent background dust gently
        if (gPolarizerMode == POL_FULL || gDebugView == VIEW_POLARIZER) col *= 0.15;

        float2 px0 = uv0 * float2(gWidth, gHeight);
        float2 px1 = uv1 * float2(gWidth, gHeight);
        float2 delta = px1 - px0;
        float pixLen = clamp(length(delta), 1.0, 14.0);
        int steps = clamp(int(ceil(pixLen)), 1, 10);
        int rad = (gHeight >= 1800u && type == SEC_SPARK) ? 1 : 0;

        for (int s = 0; s <= steps; ++s) {
            float t = float(s) / float(steps);
            int2 pCenter = int2(lerp(px0, px1, t));
            float wTail = 1.0 - 0.65 * t;
            for (int dy = -rad; dy <= rad; ++dy) {
                for (int dx = -rad; dx <= rad; ++dx) {
                    int2 q = pCenter + int2(dx, dy);
                    if (q.x < 0 || q.y < 0 || q.x >= int(gWidth) || q.y >= int(gHeight)) continue;
                    float sceneD = gGBuf0[q].w;
                    if (distCam < sceneD + 0.06) {
                        float k = (dx == 0 && dy == 0) ? 1.0 : 0.45;
                        float4 prev = gRawSpec[q];
                        gRawSpec[q] = float4(min(prev.rgb + col * (wTail * k), 36.0), prev.a);
                    }
                }
            }
        }
    }
}
