#include "common.hlsli"
#include "svd3.hlsli"

// APIC/MLS-MPM G2P gather, advection, deformation gradient update, plasticity,
// and coupled thermo-mechanical phase transitions (Ice <-> Water, Molten <-> Glass).
// gPush.f0 = substep dt

StructuredBuffer<uint> gBrickLUT : register(t0);
StructuredBuffer<int4> gMassMom  : register(t1); // float4(vel, mass) as int4
StructuredBuffer<int4> gAux      : register(t2); // float4(temp, sigDiff, theta, dmg) as int4

RWStructuredBuffer<float4>       gPosMass : register(u0);
RWStructuredBuffer<float4>       gVelTemp : register(u1);
RWStructuredBuffer<ParticleMech> gMech    : register(u2);

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint p = dtid.x;
    if (p >= gActiveParticles) return;

    float4 pm = gPosMass[p];
    float mass = pm.w;
    if (mass <= 0.0) return;

    float3 pos = pm.xyz;
    float4 vt  = gVelTemp[p];
    ParticleMech mech = gMech[p];

    float dt = gPush.f0;
    bool doThermal = (gPush.u0 != 0u);
    float3 gp = (pos - DOMAIN_MIN) * GRID_INV_DX;
    int3 base = clamp(int3(floor(gp - 0.5)), int3(2, 2, 2), int3(GRID_X - 5, GRID_Y - 5, GRID_Z - 5));
    float3 fx = gp - float3(base);

    float3 w0 = 0.5 * (1.5 - fx) * (1.5 - fx);
    float3 w1 = 0.75 - (fx - 1.0) * (fx - 1.0);
    float3 w2 = 0.5 * (fx - 0.5) * (fx - 0.5);
    float3 W[3] = {w0, w1, w2};

    float3 newVel = float3(0, 0, 0);
    float3x3 newC = float3x3(0,0,0, 0,0,0, 0,0,0);
    float newTemp = 0.0;
    float wTempSum = 0.0;

    [unroll]
    for (int oz = 0; oz < 3; ++oz) {
        [unroll]
        for (int oy = 0; oy < 3; ++oy) {
            [unroll]
            for (int ox = 0; ox < 3; ++ox) {
                int3 nc = base + int3(ox, oy, oz);
                uint3 nb = uint3(nc) >> 2;
                uint bId = gBrickLUT[brickLutIndex(nb)];
                if (bId >= MAX_BRICKS) continue;

                uint cIdx = bId * 64u + localCellIndex(uint3(nc) & 3u);
                float4 vm = asfloat(gMassMom[cIdx]);
                if (vm.w <= 1e-6) continue;

                float w = W[ox].x * W[oy].y * W[oz].z;
                float3 dpos = (float3(ox, oy, oz) - fx) * GRID_DX;
                float3 gv = vm.xyz;

                newVel += w * gv;
                float s = 4.0 * GRID_INV_DX * GRID_INV_DX * w;
                newC[0] += s * gv.x * dpos;
                newC[1] += s * gv.y * dpos;
                newC[2] += s * gv.z * dpos;

                if (doThermal) {
                    float gT = asfloat(gAux[cIdx].x);
                    newTemp += w * gT;
                    wTempSum += w;
                }
            }
        }
    }

    // Advect position safely inside container bounds
    pos += dt * newVel;
    float3 bMin, bMax;
    getSceneContainerBounds(gSceneId, bMin, bMax);
    pos = clamp(pos, bMin + GRID_DX * 0.5, bMax - GRID_DX * 0.5);

    float oldTemp = vt.w;
    float temp = (doThermal && wTempSum > 1e-4) ? (newTemp / wTempSum) : oldTemp;
    float dtPhase = dt * 4.0;
    float dTdt = doThermal ? ((temp - oldTemp) / max(dtPhase, 1e-5)) : 0.0;

    // Update deformation gradient F = (I + dt * C) * F
    float3x3 F = float3x3(mech.f0.xyz, mech.f1.xyz, mech.f2.xyz);
    float3x3 IplusDtC = float3x3(
        1.0 + dt * newC[0][0],       dt * newC[0][1],       dt * newC[0][2],
              dt * newC[1][0], 1.0 + dt * newC[1][1],       dt * newC[1][2],
              dt * newC[2][0],       dt * newC[2][1], 1.0 + dt * newC[2][2]
    );
    F = mul(IplusDtC, F);

    float damage   = mech.f0.w;
    float Jp       = mech.f1.w;
    uint  matFlags = asuint(mech.f2.w);
    uint  matId    = unpackMatId(matFlags);
    float phase    = mech.c1.w;

    // Material-specific plasticity & thermo-mechanical phase transitions
    if (matId == MAT_WATER) {
        float trC = newC[0][0] + newC[1][1] + newC[2][2];
        Jp = clamp(Jp * (1.0 + dt * trC), 0.72, 1.35);
        float cbrtJ = pow(Jp, 1.0 / 3.0);
        F = float3x3(cbrtJ, 0, 0, 0, cbrtJ, 0, 0, 0, cbrtJ);
        damage = 0.0;

        // Freezing transition: Water -> Glacial Ice below 270 K
        if (doThermal) {
            if (temp < 270.0) {
                phase += dtPhase * 0.85 * saturate((270.0 - temp) / 35.0);
                if (phase >= 1.0) {
                    matId = MAT_ICE;
                    phase = 0.0;
                    Jp = 1.0;
                    F = float3x3(1,0,0, 0,1,0, 0,0,1);
                    mass = 0.92 * mech.c2.w;
                }
            } else {
                phase = max(0.0, phase - dtPhase * 0.5);
            }
        }
    } else if (matId == MAT_SNOW) {
        // Stomakhin snow SVD singular-value clamping
        float3x3 U, V;
        float3 S;
        svd3(F, U, S, V);
        float3 Sc = clamp(S, float3(0.975, 0.975, 0.975), float3(1.0075, 1.0075, 1.0075));
        float oldJ = max(S.x * S.y * S.z, 0.05);
        float newJ = max(Sc.x * Sc.y * Sc.z, 0.05);
        Jp = clamp(Jp * (oldJ / newJ), 0.15, 4.0);
        F = mul(mul(U, float3x3(Sc.x, 0, 0, 0, Sc.y, 0, 0, 0, Sc.z)), transpose(V));

        // Melting: Snow -> Water above 276 K
        if (doThermal && temp > 276.0) {
            phase += dtPhase * 1.4 * saturate((temp - 276.0) / 80.0);
            if (phase >= 1.0) {
                matId = MAT_WATER;
                phase = 0.0;
                Jp = 1.0;
                F = float3x3(1,0,0, 0,1,0, 0,0,1);
                mass = 1.0 * mech.c2.w;
            }
        }
    } else if (matId == MAT_ICE) {
        if (damage > 0.58 && !unpackCleaved(matFlags)) {
            matFlags |= (1u << 22);
            uint sid = unpackShardId(matFlags);
            uint h = pcgHash(sid * 747796405u ^ 0x3C6EF372u);
            float3 kick = normalize(float3(
                float(h & 255u) / 127.5 - 1.0,
                0.20 + float((h >> 8) & 255u) / 255.0,
                float((h >> 16) & 255u) / 127.5 - 1.0
            ));
            newVel += kick * 0.45;
        }
        if (damage > 0.82) {
            float3x3 U, V; float3 S;
            svd3(F, U, S, V);
            float3x3 R = mul(U, transpose(V));
            F = lerp(F, R, saturate(dt * 1.8));
        }

        if (doThermal && temp > 276.0) {
            phase += dtPhase * 1.6 * saturate((temp - 276.0) / 110.0);
            if (phase >= 1.0) {
                matId = MAT_WATER;
                phase = 0.0;
                damage = 0.0;
                Jp = 1.0;
                F = float3x3(1,0,0, 0,1,0, 0,0,1);
                mass = 1.0 * mech.c2.w;
            }
        }
    } else if (matId == MAT_GLASS) {
        // Coherent Voronoi shard cleavage impulse: solid heavy crystal chunks separate cleanly without exploding!
        if (damage > 0.62 && !unpackCleaved(matFlags)) {
            matFlags |= (1u << 22);
            uint sid = unpackShardId(matFlags);
            uint h = pcgHash(sid * 2654435761u ^ 0x9E3779B9u);
            float3 kick = normalize(float3(
                -0.45 + (float(h & 255u) / 127.5 - 1.0) * 0.70,
                0.35 + 0.65 * float((h >> 8) & 255u) / 255.0,
                float((h >> 16) & 255u) / 127.5 - 1.0
            ));
            newVel += kick * 0.90;
        }
        if (damage > 0.85) {
            float3x3 U, V; float3 S;
            svd3(F, U, S, V);
            float3x3 R = mul(U, transpose(V));
            F = lerp(F, R, saturate(dt * 2.0));
        }

        if (doThermal && temp > 1150.0) {
            phase += dtPhase * 1.2 * saturate((temp - 1150.0) / 250.0);
            if (phase >= 1.0) {
                matId = MAT_MOLTEN;
                phase = 0.0;
                damage = 0.0;
                F = float3x3(1,0,0, 0,1,0, 0,0,1);
            }
        }
    } else if (matId == MAT_GEL) {
        float3x3 U, V; float3 S;
        svd3(F, U, S, V);
        float3 Sc = clamp(S, float3(0.40, 0.40, 0.40), float3(2.4, 2.4, 2.4));
        F = mul(mul(U, float3x3(Sc.x, 0, 0, 0, Sc.y, 0, 0, 0, Sc.z)), transpose(V));
    } else {
        float3x3 U, V; float3 S;
        svd3(F, U, S, V);
        float Jm = clamp(S.x * S.y * S.z, 0.72, 1.35);
        float cbrtJm = pow(Jm, 1.0 / 3.0);
        float3x3 R = mul(U, transpose(V));
        float flowRate = lerp(1.5, 22.0, saturate((temp - 880.0) / 650.0));
        F = lerp(F, cbrtJm * R, saturate(dt * flowRate));

        if (doThermal && temp < 960.0) {
            phase += dtPhase * 1.8 * saturate((960.0 - temp) / 180.0);
            if (phase >= 1.0) {
                matId = MAT_GLASS;
                phase = 0.0;
                float quenchShock = saturate((-dTdt - 120.0) / 600.0);
                damage = max(damage, quenchShock * 0.75);
                F = float3x3(1,0,0, 0,1,0, 0,0,1);
                mass = 2.4 * mech.c2.w;
            }
        }
    }

    // Repack matFlags preserving flaw seed
    uint newMatFlags = (matFlags & ~0xFu) | (matId & 0xFu);

    gPosMass[p] = float4(pos, mass);
    gVelTemp[p] = float4(newVel, temp);

    mech.f0 = float4(F[0], damage);
    mech.f1 = float4(F[1], Jp);
    mech.f2 = float4(F[2], asfloat(newMatFlags));
    mech.c0 = float4(newC[0], mech.c0.w);
    mech.c1 = float4(newC[1], phase);
    mech.c2 = float4(newC[2], mech.c2.w);
    gMech[p] = mech;
}
