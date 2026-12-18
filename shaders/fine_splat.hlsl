#include "common.hlsli"
#include "svd3.hlsli"

// 2x Super-Res (512x320x512) Anisotropic Particle Splatter into sparse 8x8x8 fine bricks.
// gPush.u0 == 0: Clear gFineDens & gFineShard on active bricks (indirect CNT_DISP_BRICKS, 128 threads x 4 cells)
// gPush.u0 == 1: Anisotropic 3x3x3 fine-cell splat for every active particle (divUp(N, 128))

StructuredBuffer<float4>       gPosMass  : register(t0);
StructuredBuffer<float4>       gVelTemp  : register(t1);
StructuredBuffer<ParticleMech> gMech     : register(t2);
StructuredBuffer<uint>         gBrickLUT : register(t3);

RWStructuredBuffer<int>        gFineDens  : register(u0);
RWStructuredBuffer<uint>       gFineShard : register(u1);

[numthreads(128, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint mode = gPush.u0;

    if (mode == 0) {
        uint bId = gid.x;
        if (bId >= MAX_BRICKS) return;
        uint base = bId * FINE_BRICK_CELLS;
        [unroll]
        for (uint k = 0; k < 4u; ++k) {
            uint idx = base + tid + k * 128u;
            gFineDens[idx] = 0;
            gFineShard[idx] = 0u;
        }
        return;
    }

    uint p = dtid.x;
    if (p >= gActiveParticles) return;

    float4 pm = gPosMass[p];
    if (pm.w <= 0.0) return;

    float3 pos = pm.xyz;
    float3 vel = gVelTemp[p].xyz;
    ParticleMech mech = gMech[p];

    uint  matFlags = asuint(mech.f2.w);
    uint  matId    = unpackMatId(matFlags);
    uint  shardId  = unpackShardId(matFlags);
    bool  isFrac   = (mech.f0.w > 0.56) || unpackCleaved(matFlags);
    float restVol  = max(mech.c2.w, 0.01);

    // Build smooth anisotropic inverse-stretch transform (preserves flat shards & thin water sheets)
    float3x3 invA = float3x3(1,0,0, 0,1,0, 0,0,1);
    if (matId == MAT_WATER) {
        float spd = length(vel);
        if (spd > 0.4) {
            float3 vDir = vel / spd;
            float stretch = 1.0 + 0.14 * min(spd, 3.5);
            float invS = 1.0 / stretch;
            // Compress metric along velocity -> elongates splatted ellipsoid along flow direction
            float c = invS - 1.0;
            invA = float3x3(
                1.0 + c * vDir.x * vDir.x,       c * vDir.x * vDir.y,       c * vDir.x * vDir.z,
                      c * vDir.y * vDir.x, 1.0 + c * vDir.y * vDir.y,       c * vDir.y * vDir.z,
                      c * vDir.z * vDir.x,       c * vDir.z * vDir.y, 1.0 + c * vDir.z * vDir.z
            );
        }
    } else if (matId == MAT_GLASS || matId == MAT_ICE || matId == MAT_GEL || matId == MAT_MOLTEN) {
        float3x3 F = float3x3(mech.f0.xyz, mech.f1.xyz, mech.f2.xyz);
        float detF = clamp(det3(F), 0.35, 3.0);
        float3x3 invF = transpose(cofactor3(F)) * (1.0 / detF);
        // Clamp entries and blend 55% with isotropic so sheared crystals stay crisp without thinning out
        invF[0] = clamp(invF[0], -1.8, 1.8);
        invF[1] = clamp(invF[1], -1.8, 1.8);
        invF[2] = clamp(invF[2], -1.8, 1.8);
        invA = lerp(float3x3(1,0,0, 0,1,0, 0,0,1), invF, 0.50);
    }

    float3 fp = (pos - DOMAIN_MIN) * FINE_INV_DX;
    int3 c0 = clamp(int3(floor(fp)), int3(1, 1, 1), int3(FINE_X - 2, FINE_Y - 2, FINE_Z - 2));

    // Radius 1.50 fine cells -> C1 quartic kernel hits zero right at 3x3x3 stencil boundary, integral = 8.0
    static const float INV_R2 = 1.0 / (1.50 * 1.50);
    static const float KERNEL_GAIN = 2.48;

    uint cachedLutIdx = 0xFFFFFFFFu;
    uint cachedBId = INVALID_BRICK;

    bool tagShard = (matId == MAT_GLASS || matId == MAT_ICE) && (shardId != 0u);
    uint shardBaseBits = (isFrac ? 128u : 0u) | (shardId & 63u);

    [unroll]
    for (int oz = -1; oz <= 1; ++oz) {
        [unroll]
        for (int oy = -1; oy <= 1; ++oy) {
            [unroll]
            for (int ox = -1; ox <= 1; ++ox) {
                int3 fc = c0 + int3(ox, oy, oz);
                float3 d = (float3(fc) + 0.5) - fp;
                float3 da = mul(invA, d);
                float r2 = dot(da, da) * INV_R2;
                if (r2 >= 1.0) continue;

                float t = 1.0 - r2;
                float w = KERNEL_GAIN * t * t;

                uint3 nb = uint3(fc) >> 3;
                uint lutIdx = brickLutIndex(nb);
                if (lutIdx != cachedLutIdx) {
                    cachedLutIdx = lutIdx;
                    cachedBId = gBrickLUT[lutIdx];
                }
                if (cachedBId >= MAX_BRICKS) continue;

                uint fIdx = cachedBId * FINE_BRICK_CELLS + fineCellIndex(uint3(fc) & 7u);
                int iw = int(round(clamp(w * restVol * FP_FINE, 0.0, 2000000.0)));
                if (iw > 0) {
                    InterlockedAdd(gFineDens[fIdx], iw);
                    if (tagShard) {
                        uint w16 = uint(clamp(w * 20000.0, 1.0, 65535.0));
                        uint tag = (w16 << 8) | shardBaseBits;
                        InterlockedMax(gFineShard[fIdx], tag);
                    }
                }
            }
        }
    }
}
