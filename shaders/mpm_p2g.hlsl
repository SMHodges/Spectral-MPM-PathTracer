#include "mpm_stress.hlsli"

// Full optical tiled P2G (final substep of frame): scatters mass, momentum, temp, Cauchy stress tensor,
// material weights, and damage into global sparse 4x4x4 bricks for rendering & photoelasticity.

StructuredBuffer<float4>       gPosMass   : register(t0);
StructuredBuffer<float4>       gVelTemp   : register(t1);
StructuredBuffer<uint>         gSortedIdx : register(t2);
StructuredBuffer<uint4>        gTileList  : register(t3);
StructuredBuffer<uint>         gBrickLUT  : register(t4);

RWStructuredBuffer<ParticleMech> gMech    : register(u0);
RWStructuredBuffer<int4>         gMassMom : register(u1);
RWStructuredBuffer<int4>         gAux     : register(u2);
RWStructuredBuffer<int4>         gMat0    : register(u3);
RWStructuredBuffer<int4>         gMat1    : register(u4);

groupshared int gsMomX[216];
groupshared int gsMomY[216];
groupshared int gsMomZ[216];
groupshared int gsMass[216];

groupshared int gsTemp[216];
groupshared int gsSigDiff[216];
groupshared int gsSigCos[216];
groupshared int gsSigSin[216];

groupshared int gsMat0[216];
groupshared int gsMat1[216];
groupshared int gsMat2[216];
groupshared int gsMat3[216];
groupshared int gsMat4[216];
groupshared int gsMat5[216];
groupshared int gsDmg[216];

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint4 tile = gTileList[gid.x];
    uint startIdx = tile.y;
    uint count    = tile.z;
    uint3 homeCoord = unpackBrickCoord(tile.w);

    for (uint s = tid; s < 216u; s += 128u) {
        gsMomX[s] = 0; gsMomY[s] = 0; gsMomZ[s] = 0; gsMass[s] = 0;
        gsTemp[s] = 0; gsSigDiff[s] = 0; gsSigCos[s] = 0; gsSigSin[s] = 0;
        gsMat0[s] = 0; gsMat1[s] = 0; gsMat2[s] = 0; gsMat3[s] = 0;
        gsMat4[s] = 0; gsMat5[s] = 0; gsDmg[s]  = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    float dt = gPush.f0;

    if (tid < count) {
        uint p = gSortedIdx[startIdx + tid];
        float4 pm = gPosMass[p];
        float4 vt = gVelTemp[p];
        ParticleMech mech = gMech[p];

        float3 pos  = pm.xyz;
        float  mass = pm.w;
        float3 vel  = vt.xyz;
        float  temp = vt.w;

        float damage   = mech.f0.w;
        float Jp       = mech.f1.w;
        uint  matFlags = asuint(mech.f2.w);
        uint  matId    = unpackMatId(matFlags);
        float flaw     = unpackFlawFactor(matFlags);
        float restVol  = max(mech.c2.w, 0.01);

        float3x3 F = float3x3(mech.f0.xyz, mech.f1.xyz, mech.f2.xyz);
        float3x3 C = float3x3(mech.c0.xyz, mech.c1.xyz, mech.c2.xyz);

        float3x3 PFt;
        float J, sigmaDiff;
        evalConstitutive(matId, flaw, temp, dt, Jp, F, C, damage, PFt, J, sigmaDiff);

        mech.f0.w = damage;
        mech.c0.w = sigmaDiff;
        gMech[p] = mech;

        float invJ = 1.0 / max(J, 0.2);
        float3x3 sigma = PFt * invJ;
        float devDiff = (sigma[0][0] - sigma[1][1]) + 0.5 * (sigma[0][0] - sigma[2][2]);
        float devShear = 2.0 * sigma[0][1] + sigma[0][2];
        float2 devVec = float2(devDiff, devShear);
        float devLen = length(devVec);
        float2 dir2 = (devLen > 1e-4) ? (devVec / devLen) : float2(1.0, 0.0);
        float sigCos = sigmaDiff * dir2.x;
        float sigSin = sigmaDiff * dir2.y;

        float stressScale = -dt * 4.0 * GRID_INV_DX * GRID_INV_DX * restVol;
        float3x3 affine = stressScale * PFt + mass * C;

        float3 gp = (pos - DOMAIN_MIN) * GRID_INV_DX;
        int3 base = clamp(int3(floor(gp - 0.5)), int3(2, 2, 2), int3(GRID_X - 5, GRID_Y - 5, GRID_Z - 5));
        float3 fx = gp - float3(base);

        float3 w0 = 0.5 * (1.5 - fx) * (1.5 - fx);
        float3 w1 = 0.75 - (fx - 1.0) * (fx - 1.0);
        float3 w2 = 0.5 * (fx - 0.5) * (fx - 0.5);
        float3 W[3] = {w0, w1, w2};

        int3 localBase = base - int3(homeCoord * 4u);

        [unroll]
        for (int oz = 0; oz < 3; ++oz) {
            [unroll]
            for (int oy = 0; oy < 3; ++oy) {
                [unroll]
                for (int ox = 0; ox < 3; ++ox) {
                    int3 lc = localBase + int3(ox, oy, oz);
                    if (any(lc < 0) || any(lc >= 6)) continue;
                    uint sIdx = uint(lc.x + lc.y * 6 + lc.z * 36);

                    float w = W[ox].x * W[oy].y * W[oz].z;
                    float3 dpos = (float3(ox, oy, oz) - fx) * GRID_DX;
                    float3 mom = w * (mass * vel + mul(affine, dpos));
                    float wm = w * mass;

                    int iMass = clampFixed(wm * FP_MASS, 8000000.0);
                    InterlockedAdd(gsMass[sIdx], iMass);
                    InterlockedAdd(gsMomX[sIdx], clampFixed(mom.x * FP_MOM, 8000000.0));
                    InterlockedAdd(gsMomY[sIdx], clampFixed(mom.y * FP_MOM, 8000000.0));
                    InterlockedAdd(gsMomZ[sIdx], clampFixed(mom.z * FP_MOM, 8000000.0));
                    InterlockedAdd(gsTemp[sIdx], clampFixed(wm * temp * FP_TEMP, 8000000.0));

                    InterlockedAdd(gsSigDiff[sIdx], clampFixed(wm * clamp(sigmaDiff, 0.0, 200.0) * FP_STRESS, 8000000.0));
                    InterlockedAdd(gsSigCos[sIdx],  clampFixed(wm * clamp(sigCos, -200.0, 200.0) * FP_STRESS, 8000000.0));
                    InterlockedAdd(gsSigSin[sIdx],  clampFixed(wm * clamp(sigSin, -200.0, 200.0) * FP_STRESS, 8000000.0));
                    InterlockedAdd(gsDmg[sIdx],     clampFixed(wm * damage * FP_MASS, 8000000.0));

                    if (matId == 0)      InterlockedAdd(gsMat0[sIdx], iMass);
                    else if (matId == 1) InterlockedAdd(gsMat1[sIdx], iMass);
                    else if (matId == 2) InterlockedAdd(gsMat2[sIdx], iMass);
                    else if (matId == 3) InterlockedAdd(gsMat3[sIdx], iMass);
                    else if (matId == 4) InterlockedAdd(gsMat4[sIdx], iMass);
                    else                 InterlockedAdd(gsMat5[sIdx], iMass);
                }
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint s = tid; s < 216u; s += 128u) {
        int m = gsMass[s];
        if (m == 0) continue;

        uint lx = s % 6u;
        uint ly = (s / 6u) % 6u;
        uint lz = s / 36u;
        uint3 nb = homeCoord + uint3(lx >> 2, ly >> 2, lz >> 2);
        if (nb.x >= BRICK_DIM_X || nb.y >= BRICK_DIM_Y || nb.z >= BRICK_DIM_Z) continue;

        uint bId = gBrickLUT[brickLutIndex(nb)];
        if (bId >= MAX_BRICKS) continue;

        uint cellIdx = bId * 64u + localCellIndex(uint3(lx & 3u, ly & 3u, lz & 3u));
        InterlockedAdd(gMassMom[cellIdx].x, gsMomX[s]);
        InterlockedAdd(gMassMom[cellIdx].y, gsMomY[s]);
        InterlockedAdd(gMassMom[cellIdx].z, gsMomZ[s]);
        InterlockedAdd(gMassMom[cellIdx].w, m);

        InterlockedAdd(gAux[cellIdx].x, gsTemp[s]);
        InterlockedAdd(gAux[cellIdx].y, gsSigDiff[s]);
        InterlockedAdd(gAux[cellIdx].z, gsSigCos[s]);
        InterlockedAdd(gAux[cellIdx].w, gsSigSin[s]);

        if (gsMat0[s] != 0) InterlockedAdd(gMat0[cellIdx].x, gsMat0[s]);
        if (gsMat1[s] != 0) InterlockedAdd(gMat0[cellIdx].y, gsMat1[s]);
        if (gsMat2[s] != 0) InterlockedAdd(gMat0[cellIdx].z, gsMat2[s]);
        if (gsMat3[s] != 0) InterlockedAdd(gMat0[cellIdx].w, gsMat3[s]);
        if (gsMat4[s] != 0) InterlockedAdd(gMat1[cellIdx].x, gsMat4[s]);
        if (gsMat5[s] != 0) InterlockedAdd(gMat1[cellIdx].y, gsMat5[s]);
        if (gsDmg[s]  != 0) InterlockedAdd(gMat1[cellIdx].z, gsDmg[s]);
    }
}
