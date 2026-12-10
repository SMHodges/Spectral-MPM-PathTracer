#include "mpm_stress.hlsli"

// Fast inner-substep tiled P2G: only 4.3 KB shared memory (mass + momentum + temp) -> max SM occupancy!
// Dispatched indirectly over totalTiles for inner physics substeps; final substep uses mpm_p2g.hlsl.

StructuredBuffer<float4>       gPosMass   : register(t0);
StructuredBuffer<float4>       gVelTemp   : register(t1);
StructuredBuffer<uint>         gSortedIdx : register(t2);
StructuredBuffer<uint4>        gTileList  : register(t3);
StructuredBuffer<uint>         gBrickLUT  : register(t4);

RWStructuredBuffer<ParticleMech> gMech    : register(u0);
RWStructuredBuffer<int4>         gMassMom : register(u1);
RWStructuredBuffer<int4>         gAux     : register(u2);

groupshared int gsMomX[216];
groupshared int gsMomY[216];
groupshared int gsMomZ[216];
groupshared int gsMass[216];
groupshared int gsTemp[216];

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint4 tile = gTileList[gid.x];
    uint startIdx = tile.y;
    uint count    = tile.z;
    uint3 homeCoord = unpackBrickCoord(tile.w);

    for (uint s = tid; s < 216u; s += 128u) {
        gsMomX[s] = 0; gsMomY[s] = 0; gsMomZ[s] = 0; gsMass[s] = 0; gsTemp[s] = 0;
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

        if (damage != mech.f0.w) {
            gMech[p].f0.w = damage;
        }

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

                    InterlockedAdd(gsMass[sIdx], clampFixed(wm * FP_MASS, 8000000.0));
                    InterlockedAdd(gsMomX[sIdx], clampFixed(mom.x * FP_MOM, 8000000.0));
                    InterlockedAdd(gsMomY[sIdx], clampFixed(mom.y * FP_MOM, 8000000.0));
                    InterlockedAdd(gsMomZ[sIdx], clampFixed(mom.z * FP_MOM, 8000000.0));
                    InterlockedAdd(gsTemp[sIdx], clampFixed(wm * temp * FP_TEMP, 8000000.0));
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
    }
}
