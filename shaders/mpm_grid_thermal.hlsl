#include "common.hlsli"

// 6-neighbor grid thermal diffusion + free-surface radiative cooling on active sparse bricks.
// Reads pre-diffusion temp from gMat1.w (float bits) and writes diffused temp into gAux.x (float bits).
// Dispatched indirectly via dispBricks: (activeBricks, 1, 1) x 64 threads.
// gPush.f0 = substep dt

StructuredBuffer<uint>   gBrickCoords : register(t0);
StructuredBuffer<uint>   gBrickLUT    : register(t1);
StructuredBuffer<int4>   gMassMom     : register(t2); // float4(vel, mass) as int4
StructuredBuffer<int4>   gMat1        : register(t3); // .w = pre-diffusion temp (asint)

RWStructuredBuffer<int4> gAux         : register(u0); // updates .x = new temp (asint)

void sampleNeighborTemp(int3 nc, out float tNbr, out float mNbr) {
    tNbr = 295.0;
    mNbr = 0.0;
    if (any(nc < 0) || nc.x >= int(GRID_X) || nc.y >= int(GRID_Y) || nc.z >= int(GRID_Z)) return;
    uint3 nb = uint3(nc) >> 2;
    uint bId = gBrickLUT[brickLutIndex(nb)];
    if (bId >= MAX_BRICKS) return;
    uint cIdx = bId * 64u + localCellIndex(uint3(nc) & 3u);
    mNbr = asfloat(gMassMom[cIdx].w);
    if (mNbr > 1e-6) {
        tNbr = asfloat(gMat1[cIdx].w);
    }
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint bId = gid.x;
    if (bId >= MAX_BRICKS) return;

    uint cellIdx = bId * 64u + tid;
    float mass = asfloat(gMassMom[cellIdx].w);
    if (mass <= 1e-6) return;

    uint3 bCoord = unpackBrickCoord(gBrickCoords[bId]);
    uint3 lc = uint3(tid & 3u, (tid >> 2) & 3u, (tid >> 4) & 3u);
    int3 gc = int3(bCoord * 4u + lc);

    float T = asfloat(gMat1[cellIdx].w);
    float dt = gPush.f0;

    static const int3 offsets[6] = {
        int3( 1, 0, 0), int3(-1, 0, 0),
        int3( 0, 1, 0), int3( 0,-1, 0),
        int3( 0, 0, 1), int3( 0, 0,-1)
    };

    float lap = 0.0;
    float airExposure = 0.0;
    [unroll]
    for (int k = 0; k < 6; ++k) {
        float tn, mn;
        sampleNeighborTemp(gc + offsets[k], tn, mn);
        if (mn > 1e-5) {
            // Mass-weighted heat conduction across material interfaces (molten <-> ice/water!)
            float w = (2.0 * mn) / (mass + mn);
            lap += w * (tn - T);
        } else {
            airExposure += 1.0;
        }
    }

    // Effective thermal diffusivity clamped strictly below explicit 3D CFL limit (1/6)
    float diffCoeff = min(0.11, 0.055 * dt * GRID_INV_DX * GRID_INV_DX);
    float Tnew = T + diffCoeff * lap;

    // Stefan-Boltzmann radiative cooling + ambient air convection at free surface
    if (airExposure > 0.0) {
        float surf = airExposure * (1.0 / 6.0);
        if (Tnew > 600.0) {
            float tRatio = Tnew * 0.001; // in kK
            Tnew -= surf * dt * 28.0 * (tRatio * tRatio * tRatio * tRatio);
        }
        // Subtle ambient drift toward room temp (295 K)
        Tnew += surf * dt * 0.35 * (295.0 - Tnew);
    }

    Tnew = clamp(Tnew, 140.0, 2400.0);
    gAux[cellIdx].x = asint(Tnew);
}
