#include "common.hlsli"

// 2x Super-Res (512x320x512) Material-Adaptive SDF & Optical Field Reconstruction:
// - Glass, Ice, Gel & Fractured Voronoi Shards: 1-pass razor-sharp 27-tap crack-preserving bilateral SDF!
// - Water, Snow & Molten Liquid: 3-pass (in-shared-memory 12x12x12 -> 10x10x10 -> 8x8x8) liquid-mirror smooth SDF!
//
// gPush.u0 == 0: Sparse clear of prevRenderBricks in 512x320x512 3D R16F SDF texture (indirect CNT_DISP_PREV_RENDER)
// gPush.u0 == 1: 10x10x10 groupshared 27-tap crack-preserving bilateral filter -> gFineSdfOut (indirect CNT_DISP_BRICKS)
// gPush.u0 == 2: Smooth coarse 4x4x4 optical field (temp, Cauchy stress, damage, matId) -> gBrickOpt (indirect CNT_DISP_BRICKS)
// gPush.u0 == 3: Full wipe of 512x320x512 3D R16F SDF texture (scene reset only, 2D dispatch (1280, 512, 1))
// gPush.u0 == 4: 12x12x12 dual-iteration liquid-mirror polish -> writes final 512x320x512 gSdfTexOut (indirect CNT_DISP_BRICKS)

StructuredBuffer<uint>   gBrickCoords      : register(t0);
StructuredBuffer<uint>   gBrickLUT         : register(t1);
StructuredBuffer<int4>   gMassMom          : register(t2);
StructuredBuffer<int4>   gAux              : register(t3);
StructuredBuffer<int4>   gMat0             : register(t4);
StructuredBuffer<int4>   gMat1             : register(t5);
StructuredBuffer<int>    gFineDens         : register(t6);
StructuredBuffer<uint>   gFineShard        : register(t7);

RWStructuredBuffer<uint>   gPrevRenderBricks : register(u0);
RWStructuredBuffer<float4> gBrickOpt         : register(u1);
RWByteAddressBuffer        gCounters         : register(u2);
RWStructuredBuffer<float>  gFineSdfBuf       : register(u3);
RWTexture3D<float>         gSdfTexOut        : register(u16);

// 12x12x12 (1728 floats = 6.9 KB) + 10x10x10 (1000 floats/uints = 4.0 KB) = 10.9 KB total groupshared!
groupshared float gsBufA[1728];
groupshared float gsBufB[1000];
groupshared uint  gsTag[1000];

float sampleCoarseVf(int3 gc, out float waterFrac, out float snowFrac) {
    waterFrac = 0.0;
    snowFrac  = 0.0;
    if (any(gc < 0) || gc.x >= int(GRID_X) || gc.y >= int(GRID_Y) || gc.z >= int(GRID_Z)) return 0.0;
    uint3 b = uint3(gc) >> 2;
    uint bId = gBrickLUT[brickLutIndex(b)];
    if (bId >= MAX_BRICKS) return 0.0;
    uint cIdx = bId * 64u + localCellIndex(uint3(gc) & 3u);
    int4 m0 = gMat0[cIdx];
    int4 m1 = gMat1[cIdx];
    float v0 = float(max(m0.x, 0)) / (FP_MASS * 2.40);
    float v1 = float(max(m0.y, 0)) / (FP_MASS * 1.00);
    float v2 = float(max(m0.z, 0)) / (FP_MASS * 0.92);
    float v3 = float(max(m0.w, 0)) / (FP_MASS * 0.55);
    float v4 = float(max(m1.x, 0)) / (FP_MASS * 1.25);
    float v5 = float(max(m1.y, 0)) / (FP_MASS * 2.20);
    float tot = v0 + v1 + v2 + v3 + v4 + v5;
    if (tot > 1e-5) {
        waterFrac = v1 / tot;
        snowFrac  = v3 / tot;
    }
    return tot;
}

float sampleCoarseVfTrilinear(int3 fc, out float waterFrac, out float snowFrac) {
    float3 cp = (float3(fc) + 0.5) * 0.5 - 0.5;
    int3 c0 = int3(floor(cp));
    float3 f = cp - float3(c0);

    float wf0, sf0, wTmp, sTmp;
    float c000 = sampleCoarseVf(c0 + int3(0,0,0), wf0, sf0);
    float c100 = sampleCoarseVf(c0 + int3(1,0,0), wTmp, sTmp);
    float c010 = sampleCoarseVf(c0 + int3(0,1,0), wTmp, sTmp);
    float c110 = sampleCoarseVf(c0 + int3(1,1,0), wTmp, sTmp);
    float c001 = sampleCoarseVf(c0 + int3(0,0,1), wTmp, sTmp);
    float c101 = sampleCoarseVf(c0 + int3(1,0,1), wTmp, sTmp);
    float c011 = sampleCoarseVf(c0 + int3(0,1,1), wTmp, sTmp);
    float c111 = sampleCoarseVf(c0 + int3(1,1,1), wTmp, sTmp);

    waterFrac = wf0;
    snowFrac  = sf0;

    float c00 = lerp(c000, c100, f.x);
    float c10 = lerp(c010, c110, f.x);
    float c01 = lerp(c001, c101, f.x);
    float c11 = lerp(c011, c111, f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z);
}

float evalRawFineSdf(int3 fc, float iso, out uint tagOut) {
    tagOut = 0u;
    if (any(fc < 0) || fc.x >= int(FINE_X) || fc.y >= int(FINE_Y) || fc.z >= int(FINE_Z))
        return 3.0 * FINE_DX;

    uint3 b = uint3(fc) >> 3;
    uint bId = gBrickLUT[brickLutIndex(b)];
    if (bId >= MAX_BRICKS) return 3.0 * FINE_DX;

    uint fIdx = bId * FINE_BRICK_CELLS + fineCellIndex(uint3(fc) & 7u);
    float vfFine = float(max(gFineDens[fIdx], 0)) / FP_FINE;

    uint tag = gFineShard[fIdx];
    tagOut = tag & 0xFFu;
    bool isFrac = ((tag & 128u) != 0u);

    float vf = vfFine;
    if (!isFrac) {
        float waterFrac, snowFrac;
        float vfCoarse = sampleCoarseVfTrilinear(fc, waterFrac, snowFrac);
        float blendW = max(max(waterFrac * 0.85, snowFrac * 0.68), 0.25);
        vf = lerp(vfFine, vfCoarse, blendW);
    }

    if (vf <= 1e-5) return 3.0 * FINE_DX;
    float normD = clamp((iso - vf) * 1.45, -3.0, 3.0);
    return normD * FINE_DX;
}

float sampleFineSdfTmp(int3 fc) {
    if (any(fc < 0) || fc.x >= int(FINE_X) || fc.y >= int(FINE_Y) || fc.z >= int(FINE_Z))
        return 3.0 * FINE_DX;
    uint3 b = uint3(fc) >> 3;
    uint bId = gBrickLUT[brickLutIndex(b)];
    if (bId >= MAX_BRICKS) return 3.0 * FINE_DX;
    return gFineSdfBuf[bId * FINE_BRICK_CELLS + fineCellIndex(uint3(fc) & 7u)];
}

[numthreads(128, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint mode = gPush.u0;

    // Mode 3: Full 512x320x512 wipe on scene reset only (dispatch: (1280, 512, 1))
    if (mode == 3) {
        uint x = (gid.x & 3u) * 128u + tid;
        uint y = gid.x >> 2u;
        uint z = gid.y;
        if (x < FINE_X && y < FINE_Y && z < FINE_Z) {
            gSdfTexOut[uint3(x, y, z)] = 3.0 * FINE_DX;
        }
        return;
    }

    // Mode 0: Fast sparse wipe of prevRenderBricks in 512x320x512 SDF texture
    if (mode == 0) {
        uint prevN = min(gCounters.Load(CNT_PREV_RENDER_BRICKS), MAX_BRICKS);
        if (gid.x >= prevN) return;
        uint3 bCoord = unpackBrickCoord(gPrevRenderBricks[gid.x]);
        uint3 baseF = bCoord * 8u;
        [unroll]
        for (uint k = 0; k < 4u; ++k) {
            uint cell = tid + k * 128u;
            uint3 flc = uint3(cell & 7u, (cell >> 3) & 7u, cell >> 6);
            gSdfTexOut[baseF + flc] = 3.0 * FINE_DX;
        }
        return;
    }

    uint bId = gid.x;
    if (bId >= MAX_BRICKS) return;
    uint packedCoord = gBrickCoords[bId];
    uint3 bCoord = unpackBrickCoord(packedCoord);

    // Mode 1: Shared-memory 27-tap crack-preserving bilateral filter -> writes gFineSdfOut
    if (mode == 1) {
        if (tid == 0) {
            gPrevRenderBricks[bId] = packedCoord;
            if (bId == 0) {
                uint ab = min(gCounters.Load(CNT_ACTIVE_BRICKS), MAX_BRICKS);
                gCounters.Store(CNT_PREV_RENDER_BRICKS, ab);
                gCounters.Store3(CNT_DISP_PREV_RENDER, uint3(max(ab, 1u), 1u, 1u));
            }
        }

        float iso = 0.80 * clamp(float(gNumParticles) / 1048576.0, 0.45, 2.5);
        int3 baseF = int3(bCoord * 8u);

        for (uint s = tid; s < 1000u; s += 128u) {
            int lx = int(s % 10u) - 1;
            int ly = int((s / 10u) % 10u) - 1;
            int lz = int(s / 100u) - 1;
            uint tag;
            gsBufB[s] = evalRawFineSdf(baseF + int3(lx, ly, lz), iso, tag);
            gsTag[s]  = tag;
        }
        GroupMemoryBarrierWithGroupSync();

        uint outBase = bId * FINE_BRICK_CELLS;
        [unroll]
        for (uint k = 0; k < 4u; ++k) {
            uint cell = tid + k * 128u;
            uint3 flc = uint3(cell & 7u, (cell >> 3) & 7u, cell >> 6);
            uint sx = flc.x + 1u;
            uint sy = flc.y + 1u;
            uint sz = flc.z + 1u;
            uint cS = sx + sy * 10u + sz * 100u;

            uint t0 = gsTag[cS];
            uint s0 = t0 & 63u;
            bool f0 = ((t0 & 128u) != 0u);

            float acc = 0.0;
            float wSum = 0.0;
            bool onCleavageSeam = false;

            [unroll]
            for (int oz = -1; oz <= 1; ++oz) {
                float wz = (oz == 0) ? 2.2 : 1.0;
                [unroll]
                for (int oy = -1; oy <= 1; ++oy) {
                    float wy = (oy == 0) ? 2.2 : 1.0;
                    [unroll]
                    for (int ox = -1; ox <= 1; ++ox) {
                        float wx = (ox == 0) ? 2.2 : 1.0;
                        float w = wx * wy * wz;
                        uint nS = uint(int(sx) + ox) + uint(int(sy) + oy) * 10u + uint(int(sz) + oz) * 100u;
                        float dn = gsBufB[nS];
                        uint tn = gsTag[nS];
                        uint sn = tn & 63u;
                        bool fn = ((tn & 128u) != 0u);

                        if (f0 && fn && s0 != 0u && sn != 0u && s0 != sn) {
                            dn = 2.8 * FINE_DX;
                            if (abs(ox) + abs(oy) + abs(oz) == 1) onCleavageSeam = true;
                        }
                        acc += w * dn;
                        wSum += w;
                    }
                }
            }

            float smoothed = acc / wSum;
            if (onCleavageSeam) {
                smoothed = max(smoothed, 0.14 * FINE_DX);
            }
            gFineSdfBuf[outBase + cell] = smoothed;
        }
        return;
    }

    // Mode 4: Dual-iteration in-shared-memory 12x12x12 -> 10x10x10 -> 8x8x8 Liquid-Mirror Polish!
    // Keeps Glass/Ice/Gel 100% razor-sharp while making Water/Snow/Molten silky glass-smooth!
    if (mode == 4) {
        int3 baseF = int3(bCoord * 8u);

        // Load 12x12x12 padded fine tile from gFineSdfIn + 10x10x10 fracture tags
        for (uint s = tid; s < 1728u; s += 128u) {
            int lx = int(s % 12u) - 2;
            int ly = int((s / 12u) % 12u) - 2;
            int lz = int(s / 144u) - 2;
            gsBufA[s] = sampleFineSdfTmp(baseF + int3(lx, ly, lz));
        }
        for (uint s2 = tid; s2 < 1000u; s2 += 128u) {
            int lx = int(s2 % 10u) - 1;
            int ly = int((s2 / 10u) % 10u) - 1;
            int lz = int(s2 / 100u) - 1;
            int3 fc = baseF + int3(lx, ly, lz);
            uint tagV = 0u;
            if (!any(fc < 0) && fc.x < int(FINE_X) && fc.y < int(FINE_Y) && fc.z < int(FINE_Z)) {
                uint nbId = gBrickLUT[brickLutIndex(uint3(fc) >> 3)];
                if (nbId < MAX_BRICKS) tagV = gFineShard[nbId * FINE_BRICK_CELLS + fineCellIndex(uint3(fc) & 7u)] & 0xFFu;
            }
            gsTag[s2] = tagV;
        }
        GroupMemoryBarrierWithGroupSync();

        // Pass A in shared memory: 12x12x12 -> 10x10x10 smooth Gaussian filter (eliminates particle-spacing dimples!)
        for (uint s = tid; s < 1000u; s += 128u) {
            uint sx = (s % 10u) + 1u;
            uint sy = ((s / 10u) % 10u) + 1u;
            uint sz = (s / 100u) + 1u;
            float acc = 0.0;
            [unroll]
            for (int oz = -1; oz <= 1; ++oz) {
                float wz = (oz == 0) ? 1.8 : 1.0;
                [unroll]
                for (int oy = -1; oy <= 1; ++oy) {
                    float wy = (oy == 0) ? 1.8 : 1.0;
                    [unroll]
                    for (int ox = -1; ox <= 1; ++ox) {
                        float wx = (ox == 0) ? 1.8 : 1.0;
                        uint idxA = uint(int(sx) + ox) + uint(int(sy) + oy) * 12u + uint(int(sz) + oz) * 144u;
                        acc += (wx * wy * wz) * gsBufA[idxA];
                    }
                }
            }
            // (1.8 + 2)^3 = 3.8^3 = 54.872
            gsBufB[s] = acc * (1.0 / 54.872);
        }
        GroupMemoryBarrierWithGroupSync();

        // Pass B -> final 512x320x512 3D R16F texture (adaptive per material!)
        [unroll]
        for (uint k = 0; k < 4u; ++k) {
            uint cell = tid + k * 128u;
            uint3 flc = uint3(cell & 7u, (cell >> 3) & 7u, cell >> 6);
            uint3 cc = flc >> 1;
            uint cIdx = bId * 64u + localCellIndex(cc);
            uint matId = asuint(gBrickOpt[cIdx].w) & 0xFu;

            uint idxA = (flc.x + 2u) + (flc.y + 2u) * 12u + (flc.z + 2u) * 144u;
            uint idxB = (flc.x + 1u) + (flc.y + 1u) * 10u + (flc.z + 1u) * 100u;

            uint tag0 = gsTag[idxB];
            uint s0 = tag0 & 63u;
            bool isFrac = ((tag0 & 128u) != 0u);
            float outVal = gsBufA[idxA];

            if (matId == MAT_WATER) {
                // Full 3rd-pass liquid-mirror smooth on water!
                float acc = 0.0;
                [unroll]
                for (int oz = -1; oz <= 1; ++oz) {
                    float wz = (oz == 0) ? 1.6 : 1.0;
                    [unroll]
                    for (int oy = -1; oy <= 1; ++oy) {
                        float wy = (oy == 0) ? 1.6 : 1.0;
                        [unroll]
                        for (int ox = -1; ox <= 1; ++ox) {
                            float wx = (ox == 0) ? 1.6 : 1.0;
                            uint nB = uint(int(flc.x + 1u) + ox) + uint(int(flc.y + 1u) + oy) * 10u + uint(int(flc.z + 1u) + oz) * 100u;
                            acc += (wx * wy * wz) * gsBufB[nB];
                        }
                    }
                }
                // (1.6 + 2)^3 = 3.6^3 = 46.656
                outVal = acc * (1.0 / 46.656);
            } else if (matId == MAT_SNOW || matId == MAT_MOLTEN) {
                // Silky 2nd-pass smooth on snow drifts and pouring molten glass!
                outVal = gsBufB[idxB];
            } else if (matId == MAT_GEL) {
                outVal = lerp(gsBufA[idxA], gsBufB[idxB], 0.72);
            } else if (matId == MAT_GLASS || matId == MAT_ICE) {
                if (!isFrac) {
                    // Optical-grade smooth prism faces on intact glass & ice!
                    outVal = lerp(gsBufA[idxA], gsBufB[idxB], 0.78);
                } else {
                    // Shard-aware 2nd-pass polish: mirror-smooth faces inside each broken shard, razor-sharp cleavage cracks between shards!
                    float acc = 0.0;
                    bool onSeam = false;
                    [unroll]
                    for (int oz = -1; oz <= 1; ++oz) {
                        float wz = (oz == 0) ? 1.4 : 1.0;
                        [unroll]
                        for (int oy = -1; oy <= 1; ++oy) {
                            float wy = (oy == 0) ? 1.4 : 1.0;
                            [unroll]
                            for (int ox = -1; ox <= 1; ++ox) {
                                float wx = (ox == 0) ? 1.4 : 1.0;
                                uint nA = uint(int(flc.x + 2u) + ox) + uint(int(flc.y + 2u) + oy) * 12u + uint(int(flc.z + 2u) + oz) * 144u;
                                uint nT = uint(int(flc.x + 1u) + ox) + uint(int(flc.y + 1u) + oy) * 10u + uint(int(flc.z + 1u) + oz) * 100u;
                                float dn = gsBufA[nA];
                                uint tn = gsTag[nT];
                                uint sn = tn & 63u;
                                bool fn = ((tn & 128u) != 0u);
                                if (s0 != 0u && fn && sn != 0u && s0 != sn) {
                                    dn = 2.8 * FINE_DX;
                                    if (abs(ox) + abs(oy) + abs(oz) == 1) onSeam = true;
                                }
                                acc += (wx * wy * wz) * dn;
                            }
                        }
                    }
                    // (1.4 + 2)^3 = 3.4^3 = 39.304
                    outVal = acc * (1.0 / 39.304);
                    if (onSeam) outVal = max(outVal, 0.14 * FINE_DX);
                }
            }

            gSdfTexOut[uint3(baseF) + flc] = outVal;
        }
        return;
    }

    // Mode 2: Smooth coarse 4x4x4 optical field (temp, Cauchy stress, damage, matId) -> gBrickOpt
    if (mode == 2) {
        if (tid >= 64u) return;
        uint3 lc = uint3(tid & 3u, (tid >> 2) & 3u, (tid >> 4) & 3u);
        int3 gc = int3(bCoord * 4u + lc);
        uint cellIdx = bId * 64u + tid;

        float wSum = 0.0;
        float tempAcc = 0.0;
        float sigAcc = 0.0;
        float cosAcc = 0.0;
        float sinAcc = 0.0;
        float dmgAcc = 0.0;
        float matW[6] = {0, 0, 0, 0, 0, 0};

        static const int3 nbrs[7] = {
            int3(0,0,0), int3(1,0,0), int3(-1,0,0),
            int3(0,1,0), int3(0,-1,0), int3(0,0,1), int3(0,0,-1)
        };
        static const float kw[7] = {5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

        [unroll]
        for (int k = 0; k < 7; ++k) {
            int3 nc = gc + nbrs[k];
            if (any(nc < 0) || nc.x >= int(GRID_X) || nc.y >= int(GRID_Y) || nc.z >= int(GRID_Z)) continue;
            uint3 nb = uint3(nc) >> 2;
            uint nbId = gBrickLUT[brickLutIndex(nb)];
            if (nbId >= MAX_BRICKS) continue;
            uint nIdx = nbId * 64u + localCellIndex(uint3(nc) & 3u);
            float m = asfloat(gMassMom[nIdx].w);
            if (m <= 1e-5) continue;

            float w = kw[k] * m;
            float4 aux = asfloat(gAux[nIdx]);
            wSum += w;
            tempAcc += w * aux.x;
            sigAcc  += w * aux.y;
            cosAcc  += w * aux.y * cos(2.0 * aux.z);
            sinAcc  += w * aux.y * sin(2.0 * aux.z);
            dmgAcc  += w * aux.w;

            int4 mm0 = gMat0[nIdx];
            int4 mm1 = gMat1[nIdx];
            matW[0] += kw[k] * float(max(mm0.x, 0)) / 2.40;
            matW[1] += kw[k] * float(max(mm0.y, 0)) / 1.00;
            matW[2] += kw[k] * float(max(mm0.z, 0)) / 0.92;
            matW[3] += kw[k] * float(max(mm0.w, 0)) / 0.55;
            matW[4] += kw[k] * float(max(mm1.x, 0)) / 1.25;
            matW[5] += kw[k] * float(max(mm1.y, 0)) / 2.20;
        }

        uint bestMat = 0;
        float bestW = matW[0];
        [unroll]
        for (uint m = 1; m < 6; ++m) {
            if (matW[m] > bestW) {
                bestW = matW[m];
                bestMat = m;
            }
        }

        float invW = (wSum > 1e-6) ? (1.0 / wSum) : 0.0;
        float temp   = (wSum > 1e-6) ? (tempAcc * invW) : 295.0;
        float sig    = sigAcc * invW;
        float theta  = 0.5 * atan2(sinAcc, cosAcc);
        float dmg    = saturate(dmgAcc * invW);

        uint dmgU8 = uint(round(dmg * 255.0)) & 0xFFu;
        uint packed = (bestMat & 0xFu) | (dmgU8 << 4);
        gBrickOpt[cellIdx] = float4(temp, sig, theta, asfloat(packed));
    }
}
