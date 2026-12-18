#include "common.hlsli"

// Grid momentum->velocity solve, gravity/zero-G, interactive tools, obstacle & container collisions,
// and active emissive molten-glass brick list generation (for ReSTIR DI).
// Dispatched indirectly via dispBricks: (activeBricks, 1, 1) x 64 threads (1 thread per brick cell).
// gPush.f0 = substep dt

StructuredBuffer<uint>    gBrickCoords   : register(t0);

RWStructuredBuffer<int4>  gMassMom       : register(u0); // in: fixed-point, out: asint(float4(vx, vy, vz, mass))
RWStructuredBuffer<int4>  gAux           : register(u1); // in: fixed-point, out: asint(float4(temp, sigDiff, theta, damage))
RWStructuredBuffer<int4>  gMat1          : register(u2); // reads .z damage, writes .w tempCopy for thermal diffusion
RWStructuredBuffer<uint4> gEmissiveList  : register(u3); // (packedCoord, asuint(maxTemp), asuint(radSum), brickId)
RWByteAddressBuffer       gCounters      : register(u4);

groupshared uint gsHotCount;
groupshared uint gsMaxTempBits;

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint bId = gid.x;
    if (bId >= MAX_BRICKS) return;

    if (tid == 0) {
        gsHotCount = 0;
        gsMaxTempBits = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint packedCoord = gBrickCoords[bId];
    uint3 bCoord = unpackBrickCoord(packedCoord);
    uint3 lc = uint3(tid & 3u, (tid >> 2) & 3u, (tid >> 4) & 3u);
    uint3 gc = bCoord * 4u + lc;
    float3 worldPos = DOMAIN_MIN + (float3(gc) + 0.5) * GRID_DX;

    uint cellIdx = bId * 64u + tid;
    int4 mm = gMassMom[cellIdx];
    float mass = float(mm.w) / FP_MASS;
    bool fullOptical = (gPush.u0 != 0u);

    if (mass > 1e-6) {
        float invMass = 1.0 / mass;
        float dt = gPush.f0;

        float3 vel = (float3(mm.xyz) / FP_MOM) * invMass;

        float temp = 295.0, sigDiff = 0.0, theta = 0.0, dmg = 0.0;
        if (fullOptical) {
            int4 auxI = gAux[cellIdx];
            int4 mat1I = gMat1[cellIdx];
            temp    = clamp((float(auxI.x) / FP_TEMP) * invMass, 120.0, 2600.0);
            sigDiff = max(0.0, (float(auxI.y) / FP_STRESS) * invMass);
            float sigCos  = (float(auxI.z) / FP_STRESS) * invMass;
            float sigSin  = (float(auxI.w) / FP_STRESS) * invMass;
            theta   = 0.5 * atan2(sigSin, sigCos);
            dmg     = saturate((float(mat1I.z) / FP_MASS) * invMass);
        }

        // Gravity (unless Zero-G flag bit1 set)
        if ((gFlags & 2u) == 0u) {
            vel.y -= 9.81 * dt;
        }

        // Interactive tools on grid
        if (gToolActive != 0u) {
            float3 toCell = worldPos - gToolPos.xyz;
            float dist = length(toCell);
            float rad = max(gToolPos.w, 0.15);
            if (dist < rad) {
                float falloff = 1.0 - dist / rad;
                falloff = falloff * falloff;
                if (gToolId == TOOL_BLAST) {
                    float3 dir = (dist > 1e-4) ? (toCell / dist) : float3(0, 1, 0);
                    vel += (dir * 18.0 + gToolDir.xyz * 22.0) * falloff * dt * 8.0;
                } else if (gToolId == TOOL_TORCH && fullOptical) {
                    temp = lerp(temp, 1850.0, saturate(falloff * dt * 96.0));
                    vel.y += 4.5 * falloff * dt;
                } else if (gToolId == TOOL_CRYO && fullOptical) {
                    temp = lerp(temp, 200.0, saturate(falloff * dt * 120.0));
                }
            }
        }

        // Scene 1 moving heavy impactor sphere collision
        float3 impVel;
        float4 imp = getSceneImpactor(gSceneId, gSimTime, impVel);
        if (imp.w > 0.0) {
            float3 rel = worldPos - imp.xyz;
            float d = length(rel);
            if (d < imp.w + GRID_DX * 1.2) {
                float3 n = (d > 1e-5) ? (rel / d) : float3(-1.0, 0.0, 0.0);
                float3 vRel = vel - impVel;
                float vn = dot(vRel, n);
                if (vn < 0.0) {
                    vel -= n * vn * 1.18;
                }
                if (d < imp.w) {
                    vel += n * (imp.w - d) * 18.0;
                }
            }
        }

        // Scene 3 submerged low-profile wave-maker paddle on left end of aquarium tank
        if (gSceneId == 2) {
            float padX, padVx;
            getWavePaddle(gSimTime, padX, padVx);
            if (worldPos.y < 0.92 && worldPos.x < padX + GRID_DX * 1.8) {
                if (vel.x < padVx) vel.x = padVx;
                if (worldPos.x < padX) vel.x += (padX - worldPos.x) * 20.0;
            }
        }

        // Container / optical table / wave tank boundary collisions
        float3 bMin, bMax;
        getSceneContainerBounds(gSceneId, bMin, bMax);
        float margin = GRID_DX * 1.5;

        if (worldPos.y < bMin.y + margin) {
            if (vel.y < 0.0) vel.y = 0.0;
            float fric = (gSceneId == 2) ? 0.996 : 0.94;
            vel.x *= fric;
            vel.z *= fric;
        }
        if (worldPos.y > bMax.y - margin && vel.y > 0.0) vel.y = 0.0;
        if (worldPos.x < bMin.x + margin && vel.x < 0.0) vel.x = 0.0;
        if (worldPos.x > bMax.x - margin && vel.x > 0.0) vel.x = 0.0;
        if (worldPos.z < bMin.z + margin && vel.z < 0.0) vel.z = 0.0;
        if (worldPos.z > bMax.z - margin && vel.z > 0.0) vel.z = 0.0;

        float spd = length(vel);
        if (spd > 22.0) vel *= (22.0 / spd);
        vel *= exp(((gSceneId == 2) ? -0.06 : -0.15) * dt);

        gMassMom[cellIdx] = asint(float4(vel, mass));
        if (fullOptical) {
            gAux[cellIdx]    = asint(float4(temp, sigDiff, theta, dmg));
            gMat1[cellIdx].w = asint(temp);
            if (temp > 920.0) {
                InterlockedAdd(gsHotCount, 1u);
                InterlockedMax(gsMaxTempBits, asuint(temp));
            }
        }
    } else {
        gMassMom[cellIdx] = int4(0, 0, 0, 0);
        if (fullOptical) {
            gAux[cellIdx]    = asint(float4(295.0, 0.0, 0.0, 0.0));
            gMat1[cellIdx].w = asint(295.0);
        }
    }

    if (!fullOptical) return;
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0 && gsHotCount >= 2u) {
        uint eIdx;
        gCounters.InterlockedAdd(CNT_EMISSIVE_BRICKS, 1u, eIdx);
        if (eIdx < MAX_EMISSIVE_BRICKS) {
            float maxT = asfloat(gsMaxTempBits);
            float radWeight = float(gsHotCount) * pow(max(0.0, (maxT - 850.0) / 700.0), 3.0);
            gEmissiveList[eIdx] = uint4(packedCoord, gsMaxTempBits, asuint(radWeight), bId);
        }
    }
}
