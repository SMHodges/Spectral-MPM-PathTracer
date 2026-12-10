#include "scene_trace.hlsli"

// GPU Stochastic Spectral Caustic Photon Tracer & Spatial Hash Grid.
// gPush.u0 == 0: Clear current frame deposits & decay temporal caustic history
// gPush.u0 == 1: Emit & trace 262,144 continuous-wavelength spectral photons (380-780nm) through live MPM SDF
// gPush.u0 == 2: Temporal EMA merge of current frame photon CIE XYZ deposits into history

StructuredBuffer<uint>   gBrickLUT     : register(t0);
StructuredBuffer<uint2>  gCoarseOcc    : register(t1);
StructuredBuffer<float4> gBrickOpt     : register(t3);
StructuredBuffer<uint4>  gEmissiveList : register(t4);
Texture3D<float>         gSdfTex       : register(t16);

RWStructuredBuffer<uint>   gPhotonKeys : register(u0);
RWStructuredBuffer<int4>   gPhotonCurr : register(u1);
RWStructuredBuffer<float4> gPhotonHist : register(u2);
RWByteAddressBuffer        gCounters   : register(u3);

float fresnelDielectricScalar(float cosI, float eta) {
    float sinT2 = eta * eta * max(0.0, 1.0 - cosI * cosI);
    if (sinT2 >= 1.0) return 1.0;
    float cosT = sqrt(1.0 - sinT2);
    float rs = (eta * cosI - cosT) / max(eta * cosI + cosT, 1e-5);
    float rp = (cosI - eta * cosT) / max(cosI + eta * cosT, 1e-5);
    return 0.5 * (rs * rs + rp * rp);
}

float3 spectralAbsorptionCoeff(uint matId, float lambdaNm) {
    // Returns scalar absorption sigma_a(lambda) packed into .x (Beer-Lambert exp(-sigma_a * dist))
    if (matId == MAT_GLASS) {
        // Ultra-clear optical flint glass with faint crystal tint
        return float3(0.06, 0, 0);
    }
    if (matId == MAT_WATER) {
        // Real water absorbs red strongly (~650-750nm), passes clear cyan-blue (~450-520nm)!
        float redAbs = smoothstep(540.0, 700.0, lambdaNm);
        return float3(0.08 + 0.85 * redAbs, 0, 0);
    }
    if (matId == MAT_ICE) {
        float redAbs = smoothstep(530.0, 680.0, lambdaNm);
        return float3(0.22 + 1.15 * redAbs, 0, 0);
    }
    if (matId == MAT_GEL) {
        // Optical amber-emerald photoelastic urethane
        float blueAbs = smoothstep(510.0, 410.0, lambdaNm);
        return float3(0.20 + 0.55 * blueAbs, 0, 0);
    }
    return float3(2.5, 0, 0);
}

void depositPhoton(float3 wp, float3 n, float3 xyzFlux) {
    int3 cell = int3(floor(wp / PHOTON_CELL_SIZE));
    uint n6 = quantizeNormal6(n);
    uint key = photonCellKey(cell, n6);
    uint slot = photonHashSlot(key);

    // 4-probe open addressing for ultra-low collision rate
    [unroll]
    for (uint p = 0; p < 4; ++p) {
        uint curKey = gPhotonKeys[slot];
        if (curKey == key) break;
        if (curKey == 0u) {
            uint prev;
            InterlockedCompareExchange(gPhotonKeys[slot], 0u, key, prev);
            if (prev == 0u || prev == key) break;
        }
        slot = (slot + 1u) & PHOTON_HASH_MASK;
    }

    if (gPhotonKeys[slot] == key) {
        int ix = int(round(clamp(xyzFlux.x * FP_PHOTON, 0.0, 4000000.0)));
        int iy = int(round(clamp(xyzFlux.y * FP_PHOTON, 0.0, 4000000.0)));
        int iz = int(round(clamp(xyzFlux.z * FP_PHOTON, 0.0, 4000000.0)));
        InterlockedAdd(gPhotonCurr[slot].x, ix);
        InterlockedAdd(gPhotonCurr[slot].y, iy);
        InterlockedAdd(gPhotonCurr[slot].z, iz);
        InterlockedAdd(gPhotonCurr[slot].w, 1);
        gCounters.InterlockedAdd(CNT_PHOTON_HITS, 1u);
    }
}

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint mode = gPush.u0;
    uint idx = dtid.x;

    if (mode == 0) {
        if (idx < PHOTON_HASH_SIZE) {
            gPhotonCurr[idx] = int4(0, 0, 0, 0);
            if (gResetAccum != 0u) {
                gPhotonKeys[idx] = 0u;
                gPhotonHist[idx] = float4(0, 0, 0, 0);
            }
        }
        if (idx == 0) {
            gCounters.Store(CNT_PHOTON_HITS, 0u);
        }
        return;
    }

    if (mode == 2) {
        if (idx >= PHOTON_HASH_SIZE) return;
        int4 cur = gPhotonCurr[idx];
        float3 curXYZ = float3(cur.xyz) / FP_PHOTON;
        float4 hist = gPhotonHist[idx];

        // Fast temporal response when physics is moving, tighter smooth convergence when paused!
        float alpha = ((gFlags & 4u) != 0u) ? 0.08 : 0.28;
        float3 nextXYZ = lerp(hist.xyz, curXYZ, alpha);
        if (dot(nextXYZ, nextXYZ) < 1e-8 && cur.w == 0) {
            gPhotonHist[idx] = float4(0, 0, 0, 0);
            gPhotonKeys[idx] = 0u;
        } else {
            gPhotonHist[idx] = float4(nextXYZ, lerp(hist.w, float(cur.w), alpha));
        }
        return;
    }

    // Mode 1: Emit & trace continuous-wavelength spectral photons
    if (idx >= PHOTON_COUNT) return;
    uint rng = pcgHash(idx * 747796405u ^ (gFrameIndex * 2654435761u) ^ 0x517CC1B7u);

    // Continuous stratified visible wavelength in [380, 780] nm
    float lambda = 380.0 + frac((float(idx & 255u) + rand01(rng)) / 256.0) * 400.0;
    float3 cie = wavelengthToXYZ(lambda);

    float3 ro, rd;
    float power = 1.0;

    uint emissiveCount = min(gCounters.Load(CNT_EMISSIVE_BRICKS), MAX_EMISSIVE_BRICKS);
    float lightPick = rand01(rng);

    if (gSceneId == 0 && lightPick < 0.48) {
        // Intense collimated optical bench beam aimed tightly into the flint prism -> crisp vivid rainbow spectrum fan!
        float3 target = float3(0.42 + (rand01(rng) - 0.5) * 0.92, 0.92 + (rand01(rng) - 0.5) * 1.05, (rand01(rng) - 0.5) * 0.78);
        float3 src = gSpotPos.xyz;
        rd = normalize(target - src);
        ro = src;
        power = 3.4;
    } else if (gSceneId == 1 && emissiveCount > 0u && lightPick < 0.35) {
        // Emit continuous warm blackbody XYZ photons from molten-glass bricks (avoids monochromatic speckles!)
        uint eIdx = pcgHash(rng++) % emissiveCount;
        uint4 eb = gEmissiveList[eIdx];
        uint3 bc = unpackBrickCoord(eb.x);
        float temp = asfloat(eb.y);
        ro = DOMAIN_MIN + (float3(bc) * 4.0 + float3(rand01(rng), rand01(rng), rand01(rng)) * 4.0) * GRID_DX;
        float z = rand01(rng) * 2.0 - 1.0;
        float phi = rand01(rng) * TWO_PI;
        float r = sqrt(max(0.0, 1.0 - z * z));
        rd = float3(r * cos(phi), z, r * sin(phi));
        // Integrate warm blackbody XYZ directly across R/G/B bands for smooth fiery ice-refracted caustics
        cie = wavelengthToXYZ(630.0) * blackbodyRadiance(630.0, temp) * 0.45
            + wavelengthToXYZ(555.0) * blackbodyRadiance(555.0, temp) * 0.35
            + wavelengthToXYZ(470.0) * blackbodyRadiance(470.0, temp) * 0.20;
        power = 0.06;
        if (dot(cie, cie) < 1e-4) return;
    } else {
        // Directional sun/sky collimated bundle tightly framing the active MPM optics region
        float3 sunDir = normalize(gSunDir.xyz);
        float3 t1 = normalize(cross(abs(sunDir.y) < 0.9 ? float3(0,1,0) : float3(1,0,0), sunDir));
        float3 t2 = cross(sunDir, t1);
        float span = (gSceneId == 2) ? 2.65 : 2.25;
        float u = (rand01(rng) * 2.0 - 1.0) * span;
        float v = (rand01(rng) * 2.0 - 1.0) * span;
        // Slight solar angular radius for physically authentic soft caustic penumbra
        float3 jitter = (t1 * (rand01(rng) - 0.5) + t2 * (rand01(rng) - 0.5)) * 0.014;
        rd = normalize(-sunDir + jitter);
        ro = float3(0.0, 0.9, 0.0) + t1 * u + t2 * v - rd * 4.2;
        power = gSunDir.w * 0.28;
    }

    float3 flux = cie * power;
    bool hadSpecular = false;

    [loop]
    for (int bounce = 0; bounce < 4; ++bounce) {
        HitInfo hit;
        if (!traceScene(ro, rd, 12.0, gBrickLUT, gCoarseOcc, gSdfTex, gBrickOpt, hit)) break;

        if (hit.kind == HIT_MIRROR) {
            hadSpecular = true;
            ro = hit.pos + hit.normal * 0.004;
            rd = reflect(rd, hit.normal);
            flux *= 0.94;
            continue;
        }

        if (hit.kind == HIT_MPM) {
            bool isDielectric = (hit.matId == MAT_GLASS || hit.matId == MAT_WATER ||
                                 hit.matId == MAT_ICE   || hit.matId == MAT_GEL);
            if (isDielectric) {
                float3 n = hit.normal;
                if (dot(n, rd) > 0.0) n = -n;
                float nIOR = materialIOR(hit.matId, lambda);
                float eta = 1.0 / nIOR;
                float cosI = clamp(-dot(rd, n), 0.0, 1.0);
                float F = fresnelDielectricScalar(cosI, eta);

                // Roughness perturbation from brittle damage/ice micro-facets
                float rough = (hit.matId == MAT_ICE) ? (0.04 + 0.14 * hit.damage) : (0.01 + 0.12 * hit.damage);
                if (rough > 0.015) {
                    float3 jitter = float3(rand01(rng)-0.5, rand01(rng)-0.5, rand01(rng)-0.5) * rough;
                    n = normalize(n + jitter);
                }

                if (rand01(rng) < F) {
                    // Reflective caustic bounce!
                    hadSpecular = true;
                    ro = hit.pos + n * 0.005;
                    rd = reflect(rd, n);
                    continue;
                }

                // Dispersive Snell refraction INTO MPM volume!
                float3 refrIn = refract(rd, n, eta);
                if (dot(refrIn, refrIn) < 0.01) {
                    hadSpecular = true;
                    ro = hit.pos + n * 0.005;
                    rd = reflect(rd, n);
                    continue;
                }

                hadSpecular = true;
                InteriorIntegral inside = marchMPMInterior(hit.pos - n * 0.004, refrIn, 4.5, false, gBrickLUT, gSdfTex, gBrickOpt);
                float sigmaA = spectralAbsorptionCoeff(hit.matId, lambda).x;
                flux *= exp(-sigmaA * inside.dist);

                if (!inside.exited || (inside.exitPos.y <= 0.175 && refrIn.y < -0.02)) {
                    // Exited directly onto submerged floor underneath water/glass -> deposit underwater caustic directly!
                    if (refrIn.y < -1e-4) {
                        float tf = (0.14 - hit.pos.y) / refrIn.y;
                        if (tf > 0.0 && tf < inside.dist + 0.35) {
                            float3 fp = hit.pos + refrIn * tf;
                            depositPhoton(fp, float3(0, 1, 0), flux * 1.25);
                        }
                    }
                    break;
                }

                // Refract OUT of MPM volume back into air!
                float3 nOut = inside.exitNormal;
                if (dot(nOut, refrIn) < 0.0) nOut = -nOut; // ensure nOut points into air (same hemisphere as refrIn)
                float3 refrOut = refract(refrIn, -nOut, nIOR);
                if (dot(refrOut, refrOut) < 0.01) {
                    // Total internal reflection (TIR) — classic prism dispersion!
                    ro = inside.exitPos - nOut * 0.005;
                    rd = reflect(refrIn, -nOut);
                    continue;
                }
                ro = inside.exitPos + nOut * 0.005;
                rd = normalize(refrOut);
                continue;
            } else if (hit.matId == MAT_SNOW && hadSpecular) {
                depositPhoton(hit.pos, hit.normal, flux);
                break;
            }
            break;
        }

        // Diffuse/rough lab receiver (optical bench, wave tank floor, studio wall): deposit caustic photon!
        if (hadSpecular && (hit.kind == HIT_FLOOR || hit.kind == HIT_WALL)) {
            depositPhoton(hit.pos, hit.normal, flux);
        }
        break;
    }
}
