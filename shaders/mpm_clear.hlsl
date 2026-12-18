#include "common.hlsli"

// Multi-mode GPU clear utility for sparse brick structures:
// gPush.u0 == 0: clear hash table, coarse occupancy, and reset per-substep counters
// gPush.u0 == 1: clear previous active bricks from brickLUT (indirect over prevActiveBricks)
// gPush.u0 == 2: full brickLUT wipe to INVALID_BRICK (used on init / scene reset)
// gPush.u0 == 3: clear active brick cell arrays (indirect over activeBricks, 64 threads/brick)

RWStructuredBuffer<uint>  gHashKeys   : register(u0);
RWStructuredBuffer<uint>  gBrickLUT   : register(u1);
RWStructuredBuffer<uint2> gCoarseOcc  : register(u2);
RWByteAddressBuffer       gCounters   : register(u3);
RWStructuredBuffer<int4>  gMassMom    : register(u4);
RWStructuredBuffer<int4>  gAux        : register(u5);
RWStructuredBuffer<int4>  gMat0       : register(u6);
RWStructuredBuffer<int4>  gMat1       : register(u7);

StructuredBuffer<uint>    gBrickCoords : register(t0);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex) {
    uint mode = gPush.u0;

    if (mode == 0) {
        uint idx = dtid.x;
        if (idx < BRICK_HASH_SIZE) {
            gHashKeys[idx] = INVALID_BRICK;
        }
        if (idx < COARSE_COUNT) {
            gCoarseOcc[idx] = uint2(0, 0);
        }
        if (idx == 0) {
            uint prev = gCounters.Load(CNT_ACTIVE_BRICKS);
            gCounters.Store(CNT_PREV_BRICKS, min(prev, MAX_BRICKS));
            gCounters.Store(CNT_ACTIVE_BRICKS, 0);
            gCounters.Store(CNT_TOTAL_TILES, 0);
            gCounters.Store(CNT_EMISSIVE_BRICKS, 0);
            gCounters.Store(CNT_MIN_BRICK_X, BRICK_DIM_X);
            gCounters.Store(CNT_MIN_BRICK_Y, BRICK_DIM_Y);
            gCounters.Store(CNT_MIN_BRICK_Z, BRICK_DIM_Z);
            gCounters.Store(CNT_MAX_BRICK_X, 0);
            gCounters.Store(CNT_MAX_BRICK_Y, 0);
            gCounters.Store(CNT_MAX_BRICK_Z, 0);
        }
        return;
    }

    if (mode == 1) {
        uint prevBricks = gCounters.Load(CNT_PREV_BRICKS);
        uint idx = dtid.x;
        if (idx < prevBricks) {
            uint packed = gBrickCoords[idx];
            uint3 b = unpackBrickCoord(packed);
            if (b.x < BRICK_DIM_X && b.y < BRICK_DIM_Y && b.z < BRICK_DIM_Z) {
                gBrickLUT[brickLutIndex(b)] = INVALID_BRICK;
            }
        }
        return;
    }

    if (mode == 2) {
        uint idx = dtid.x;
        if (idx < BRICK_LUT_SIZE) {
            gBrickLUT[idx] = INVALID_BRICK;
        }
        if (idx == 0) {
            gCounters.Store(CNT_ACTIVE_BRICKS, 0);
            gCounters.Store(CNT_PREV_BRICKS, 0);
            gCounters.Store(CNT_TOTAL_TILES, 0);
            gCounters.Store(CNT_EMISSIVE_BRICKS, 0);
            gCounters.Store(CNT_MIN_BRICK_X, BRICK_DIM_X);
            gCounters.Store(CNT_MIN_BRICK_Y, BRICK_DIM_Y);
            gCounters.Store(CNT_MIN_BRICK_Z, BRICK_DIM_Z);
            gCounters.Store(CNT_MAX_BRICK_X, 0);
            gCounters.Store(CNT_MAX_BRICK_Y, 0);
            gCounters.Store(CNT_MAX_BRICK_Z, 0);
            gCounters.Store(CNT_PREV_RENDER_BRICKS, 0);
            gCounters.Store3(CNT_DISP_PREV_RENDER, uint3(1, 1, 1));
            gCounters.Store(CNT_SEC_CURSOR, 0);
        }
        return;
    }

    if (mode == 3) {
        uint bId = gid.x;
        if (bId >= MAX_BRICKS) return;
        uint cellIdx = bId * 64u + gtid;
        gMassMom[cellIdx] = int4(0, 0, 0, 0);
        if (gPush.u1 != 0u) {
            gAux[cellIdx]  = int4(0, 0, 0, 0);
            gMat0[cellIdx] = int4(0, 0, 0, 0);
            gMat1[cellIdx] = int4(0, 0, 0, 0);
        }
        return;
    }
}
