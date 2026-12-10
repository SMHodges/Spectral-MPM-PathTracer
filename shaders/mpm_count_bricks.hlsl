#include "common.hlsli"

// Pass 2b: Race-free particle counting per home brick via O(1) brickLUT lookup.
// Stores (homeBrickId, localSlotInBrick) in gHomeBrick for O(1) counting-sort scatter.

StructuredBuffer<float4>  gPosMass   : register(t0);
StructuredBuffer<uint>    gBrickLUT  : register(t1);

RWStructuredBuffer<uint4> gBrickMeta : register(u0);
RWStructuredBuffer<uint2> gHomeBrick : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint p = dtid.x;
    if (p >= gActiveParticles) return;

    float4 pm = gPosMass[p];
    if (pm.w <= 0.0) {
        gHomeBrick[p] = uint2(INVALID_BRICK, 0);
        return;
    }

    float3 gp = (pm.xyz - DOMAIN_MIN) * GRID_INV_DX;
    int3 base = clamp(int3(floor(gp - 0.5)), int3(2, 2, 2), int3(GRID_X - 5, GRID_Y - 5, GRID_Z - 5));
    uint3 hb = uint3(base) >> 2;
    uint bId = gBrickLUT[brickLutIndex(hb)];

    if (bId < MAX_BRICKS) {
        uint localSlot;
        InterlockedAdd(gBrickMeta[bId].x, 1u, localSlot);
        gHomeBrick[p] = uint2(bId, localSlot);
    } else {
        gHomeBrick[p] = uint2(INVALID_BRICK, 0);
    }
}
