#include "common.hlsli"

// Live Sparse Narrow-Band SDF & Optical Field Reconstruction on active 4x4x4 bricks.
// Dispatched indirectly via dispBricks: (activeBricks, 1, 1) x 64 threads (1 thread/cell).
// gPush.u0 == 0: Build initial volume-fraction normalized narrow-band SDF -> gSdfOut
// gPush.u0 == 1: 3x3x3 Gaussian narrow-band smoothing pass: gSdfIn -> gSdfOut
// gPush.u0 == 2: Smooth Cauchy stress tensor, temp, damage & pack optical brick field -> gBrickOpt

StructuredBuffer<uint>   gBrickCoords : register(t0);
StructuredBuffer<uint>   gBrickLUT    : register(t1);
StructuredBuffer<int4>   gMassMom     : register(t2);
StructuredBuffer<int4>   gAux         : register(t3);
StructuredBuffer<int4>   gMat0        : register(t4);
StructuredBuffer<int4>   gMat1        : register(t5);
StructuredBuffer<float>  gSdfIn       : register(t6);

RWStructuredBuffer<float>  gSdfOut    : register(u0);
RWStructuredBuffer<float4> gBrickOpt  : register(u1);

float sampleSdfCell(int3 gc) {
    if (any(gc < 0) || gc.x >= int(GRID_X) || gc.y >= int(GRID_Y) || gc.z >= int(GRID_Z))
        return 2.5 * GRID_DX;
    uint3 b = uint3(gc) >> 2;
    uint bId = gBrickLUT[brickLutIndex(b)];
    if (bId >= MAX_BRICKS) return 2.5 * GRID_DX;
    return gSdfIn[bId * 64u + localCellIndex(uint3(gc) & 3u)];
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint bId = gid.x;
    if (bId >= MAX_BRICKS) return;

    uint3 bCoord = unpackBrickCoord(gBrickCoords[bId]);
    uint3 lc = uint3(tid & 3u, (tid >> 2) & 3u, (tid >> 4) & 3u);
    int3 gc = int3(bCoord * 4u + lc);
    uint cellIdx = bId * 64u + tid;

    uint mode = gPush.u0;

    if (mode == 0) {
        // Compute density-normalized volume fraction across all 6 materials so light snow & heavy glass share exact surface iso!
        float mass = asfloat(gMassMom[cellIdx].w);
        if (mass <= 1e-5) {
            gSdfOut[cellIdx] = 2.5 * GRID_DX;
            return;
        }
        int4 m0 = gMat0[cellIdx];
        int4 m1 = gMat1[cellIdx];
        float vf = (float(max(m0.x, 0)) / (FP_MASS * 2.40))
                 + (float(max(m0.y, 0)) / (FP_MASS * 1.00))
                 + (float(max(m0.z, 0)) / (FP_MASS * 0.92))
                 + (float(max(m0.w, 0)) / (FP_MASS * 0.55))
                 + (float(max(m1.x, 0)) / (FP_MASS * 1.25))
                 + (float(max(m1.y, 0)) / (FP_MASS * 2.20));

        // Typical interior cell has ~4-8 particles -> vf ~ 4.0..8.0; iso at vf = 0.85 yields crisp, watertight volume!
        float iso = 0.85;
        float normD = clamp((iso - vf) * 1.35, -2.5, 2.5);
        gSdfOut[cellIdx] = normD * GRID_DX;
        return;
    }

    if (mode == 1) {
        // 27-tap binomial Gaussian filter (weights 1,2,4,8 -> sum=64) across active bricks for mirror-smooth SDF normals!
        float acc = 0.0;
        [unroll]
        for (int oz = -1; oz <= 1; ++oz) {
            float wz = (oz == 0) ? 2.0 : 1.0;
            [unroll]
            for (int oy = -1; oy <= 1; ++oy) {
                float wy = (oy == 0) ? 2.0 : 1.0;
                [unroll]
                for (int ox = -1; ox <= 1; ++ox) {
                    float wx = (ox == 0) ? 2.0 : 1.0;
                    acc += (wx * wy * wz) * sampleSdfCell(gc + int3(ox, oy, oz));
                }
            }
        }
        gSdfOut[cellIdx] = acc * (1.0 / 64.0);
        return;
    }

    if (mode == 2) {
        // Smooth optical fields (temp, Cauchy stress diff, principal stress angle 2*theta, damage) across 7-neighbor stencil
        // so photoelastic stress fringes and refracted glass/molten gradients are silky smooth!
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
        static const float kw[7] = {4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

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
