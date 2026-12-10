#include "common.hlsli"

// 2-level Blelloch prefix scan over active bricks (supports up to 65536 bricks = 256 blocks x 256 threads).
// Computes global particle offsets per brick, emits 128-particle P2G tiles, and fills indirect dispatch args.
// gPush.u0 == 0: local block scan of particle counts & tile counts
// gPush.u0 == 1: scan block sums (1 group of 256 threads) + write indirect dispatch args
// gPush.u0 == 2: add block base offsets to brickMeta.y and emit tileList entries

RWStructuredBuffer<uint4> gBrickMeta   : register(u0); // .x = count, .y = particleOffset, .z = morton, .w = tileOffset
RWStructuredBuffer<uint2> gBlockSums   : register(u1); // .x = particleSum, .y = tileSum (256 entries)
RWStructuredBuffer<uint4> gTileList    : register(u2); // (brickId, startIdx, count, packedCoord)
RWByteAddressBuffer       gCounters    : register(u3);

StructuredBuffer<uint>    gBrickCoords : register(t0);

groupshared uint gsPart[256];
groupshared uint gsTile[256];

void scan256(uint tid, uint valP, uint valT, out uint exclP, out uint exclT, out uint totalP, out uint totalT) {
    gsPart[tid] = valP;
    gsTile[tid] = valT;
    GroupMemoryBarrierWithGroupSync();

    // Hillis-Steele inclusive scan (8 steps, zero bank-conflict headaches, super clean)
    [unroll]
    for (uint offset = 1u; offset < 256u; offset <<= 1u) {
        uint addP = (tid >= offset) ? gsPart[tid - offset] : 0u;
        uint addT = (tid >= offset) ? gsTile[tid - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gsPart[tid] += addP;
        gsTile[tid] += addT;
        GroupMemoryBarrierWithGroupSync();
    }

    totalP = gsPart[255];
    totalT = gsTile[255];
    exclP = gsPart[tid] - valP;
    exclT = gsTile[tid] - valT;
}

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint mode = gPush.u0;
    uint activeBricks = min(gCounters.Load(CNT_ACTIVE_BRICKS), MAX_BRICKS);

    if (mode == 0) {
        uint idx = dtid.x;
        uint pCount = (idx < activeBricks) ? gBrickMeta[idx].x : 0u;
        uint tCount = (pCount > 0u) ? ((pCount + 127u) >> 7u) : 0u;

        uint exP, exT, totP, totT;
        scan256(tid, pCount, tCount, exP, exT, totP, totT);

        if (idx < activeBricks) {
            gBrickMeta[idx].y = exP;
            gBrickMeta[idx].w = exT;
        }
        if (tid == 0) {
            gBlockSums[gid.x] = uint2(totP, totT);
        }
        return;
    }

    if (mode == 1) {
        uint numBlocks = (MAX_BRICKS + 255u) / 256u; // 192
        uint2 bs = (tid < numBlocks) ? gBlockSums[tid] : uint2(0, 0);
        uint exP, exT, totP, totT;
        scan256(tid, bs.x, bs.y, exP, exT, totP, totT);

        if (tid < numBlocks) {
            gBlockSums[tid] = uint2(exP, exT);
        }
        if (tid == 0) {
            uint clampedTiles = min(totT, MAX_TILES);
            gCounters.Store(CNT_ACTIVE_BRICKS, activeBricks);
            gCounters.Store(CNT_TOTAL_TILES, clampedTiles);

            // Indirect dispatch args: dispBricks = (activeBricks, 1, 1)
            gCounters.Store3(CNT_DISP_BRICKS, uint3(activeBricks, 1u, 1u));
            // dispTiles = (clampedTiles, 1, 1)
            gCounters.Store3(CNT_DISP_TILES, uint3(clampedTiles, 1u, 1u));
            // dispBricks64 = (ceil(activeBricks/256), 1, 1)
            gCounters.Store3(CNT_DISP_BRICKS64, uint3((activeBricks + 255u) / 256u, 1u, 1u));
        }
        return;
    }

    if (mode == 2) {
        uint idx = dtid.x;
        if (idx >= activeBricks) return;

        uint2 blockOff = gBlockSums[gid.x];
        uint4 meta = gBrickMeta[idx];
        uint pCount = meta.x;
        uint pBase  = meta.y + blockOff.x;
        uint tBase  = meta.w + blockOff.y;
        gBrickMeta[idx].y = pBase;
        gBrickMeta[idx].w = tBase;

        if (pCount == 0u) return;
        uint numTiles = (pCount + 127u) >> 7u;
        uint packedCoord = gBrickCoords[idx];
        for (uint t = 0; t < numTiles; ++t) {
            uint dstTile = tBase + t;
            if (dstTile < MAX_TILES) {
                uint start = pBase + t * 128u;
                uint cnt = min(128u, pCount - t * 128u);
                gTileList[dstTile] = uint4(idx, start, cnt, packedCoord);
            }
        }
    }
}
