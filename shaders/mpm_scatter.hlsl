#include "common.hlsli"

// O(1) counting-sort scatter grouping particles contiguously by homeBrickId for coherent tiled P2G.

StructuredBuffer<uint2>  gHomeBrick : register(t0);
StructuredBuffer<uint4>  gBrickMeta : register(t1);
RWStructuredBuffer<uint> gSortedIdx : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint p = dtid.x;
    if (p >= gActiveParticles) return;

    uint2 hb = gHomeBrick[p];
    if (hb.x >= MAX_BRICKS) return;

    uint dst = gBrickMeta[hb.x].y + hb.y;
    if (dst < gNumParticles) {
        gSortedIdx[dst] = p;
    }
}
