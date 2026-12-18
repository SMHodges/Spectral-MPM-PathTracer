#include "common.hlsli"

// Pass 2a: Allocate sparse 4x4x4 bricks for every particle's 3x3x3 quadratic B-spline stencil.
// Uses lock-free linear-probing spatial hash table + stamps O(1) brickLUT and 64-bit coarse occupancy.

StructuredBuffer<float4>   gPosMass     : register(t0);

RWStructuredBuffer<uint>   gHashKeys    : register(u0);
RWStructuredBuffer<uint>   gBrickLUT    : register(u1);
RWStructuredBuffer<uint>   gBrickCoords : register(u2);
RWStructuredBuffer<uint4>  gBrickMeta   : register(u3);
RWStructuredBuffer<uint2>  gCoarseOcc   : register(u4);
RWByteAddressBuffer        gCounters    : register(u5);

void allocateBrick(uint3 b) {
    uint key = packBrickCoord(b);
    uint slot = pcgHash(key) & BRICK_HASH_MASK;

    [loop]
    for (uint probe = 0; probe < 64; ++probe) {
        uint prev;
        InterlockedCompareExchange(gHashKeys[slot], INVALID_BRICK, key, prev);
        if (prev == key) {
            return; // already allocated by another thread
        }
        if (prev == INVALID_BRICK) {
            uint bId;
            gCounters.InterlockedAdd(CNT_ACTIVE_BRICKS, 1u, bId);
            if (bId < MAX_BRICKS) {
                gBrickCoords[bId] = key;
                gBrickLUT[brickLutIndex(b)] = bId;
                gBrickMeta[bId] = uint4(0, 0, morton3D(b), 0);

                // Tight active MPM bounding box in brick coordinates (skips ~70% empty studio rays!)
                gCounters.InterlockedMin(CNT_MIN_BRICK_X, b.x);
                gCounters.InterlockedMin(CNT_MIN_BRICK_Y, b.y);
                gCounters.InterlockedMin(CNT_MIN_BRICK_Z, b.z);
                gCounters.InterlockedMax(CNT_MAX_BRICK_X, b.x);
                gCounters.InterlockedMax(CNT_MAX_BRICK_Y, b.y);
                gCounters.InterlockedMax(CNT_MAX_BRICK_Z, b.z);

                // Stamp 64-bit occupancy bit in 16x10x16 coarse superbrick grid
                uint3 cb = b >> 2;
                uint3 lb = b & 3u;
                uint cIdx = cb.x + cb.y * COARSE_X + cb.z * (COARSE_X * COARSE_Y);
                uint bit = lb.x + lb.y * 4u + lb.z * 16u;
                if (bit < 32u) {
                    InterlockedOr(gCoarseOcc[cIdx].x, 1u << bit);
                } else {
                    InterlockedOr(gCoarseOcc[cIdx].y, 1u << (bit - 32u));
                }
            }
            return;
        }
        slot = (slot + 1u) & BRICK_HASH_MASK;
    }
}

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint p = dtid.x;
    if (p >= gActiveParticles) return;

    float4 pm = gPosMass[p];
    if (pm.w <= 0.0) return;

    float3 gp = (pm.xyz - DOMAIN_MIN) * GRID_INV_DX;
    int3 base = clamp(int3(floor(gp - 0.5)), int3(2, 2, 2), int3(GRID_X - 5, GRID_Y - 5, GRID_Z - 5));

    uint3 hb = uint3(base) >> 2;
    uint3 lb = uint3(base) & 3u;

    // A 3x3x3 stencil starting at base spans [base .. base+2].
    // Only touches neighbor brick along axis if local base >= 2!
    uint dxMax = (lb.x >= 2u) ? 1u : 0u;
    uint dyMax = (lb.y >= 2u) ? 1u : 0u;
    uint dzMax = (lb.z >= 2u) ? 1u : 0u;

    for (uint dz = 0; dz <= dzMax; ++dz) {
        for (uint dy = 0; dy <= dyMax; ++dy) {
            for (uint dx = 0; dx <= dxMax; ++dx) {
                uint3 nb = hb + uint3(dx, dy, dz);
                if (nb.x < BRICK_DIM_X && nb.y < BRICK_DIM_Y && nb.z < BRICK_DIM_Z) {
                    // Fast path: skip atomic probe if LUT already populated (huge contention win!)
                    if (gBrickLUT[brickLutIndex(nb)] == INVALID_BRICK) {
                        allocateBrick(nb);
                    }
                }
            }
        }
    }
}
