#include "scene_trace.hlsli"

// GPU Stochastic Spectral Caustic Photon Tracer + 3D Volumetric Photon Beam Splatting.
// gPush.u0 == 0: Clear current frame deposits & reset history if requested
// gPush.u0 == 1: Emit & trace 524,288 continuous-wavelength spectral photons (380-780nm)
//                Depositing both surface caustics (gPhotonCurr) and 3D volumetric shafts (gVolCurr)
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
RWStructuredBuffer<int4>   gVolCurr    : register(u4);

float fresnelDielectricScalar(float cosI, float eta) {
    float sinT2 = eta * eta * max(0.0, 1.0 - cosI * cosI);
    if (sinT2 >= 1.0) return 1.0;
    float cosT = sqrt(1.0 - sinT2);
    float rs = (eta * cosI - cosT) / max(eta * cosI + cosT, 1e-5);
    float rp = (cosI - eta * cosT) / max(cosI + eta * cosT, 1e-5);
    return 0.5 * (rs * rs + rp * rp);
}

float3 spectralAbsorptionCoeff(uint matId, float lambdaNm) {
    if (matId == MAT_GLASS) return float3(0.06, 0, 0);
    if (matId == MAT_WATER) {
        float redAbs = smoothstep(540.0, 700.0, lambdaNm);
        return float3(0.08 + 0.85 * redAbs, 0, 0);
    }
    if (matId == MAT_ICE) {
        float redAbs = smoothstep(530.0, 680.0, lambdaNm);
        return float3(0.22 + 1.15 * redAbs, 0, 0);
    }
    if (matId == MAT_GEL) {
        float blueAbs = smoothstep(510.0, 410.0, lambdaNm);
        return float3(0.20 + 0.55 * blueAbs, 0, 0);
    }
    return float3(2.5, 0, 0);
}

void depositVolSegment(float3 p0, float3 p1, float3 xyzFlux, float weight, uint samples, inout uint rng) {
    float3 seg = p1 - p0;
    float len = length(seg);
    if (len < 0.04) return;
    float3 scaled = xyzFlux * (weight * min(len, 4.5) / float(samples));
    int ix = int(round(clamp(scaled.x * 65536.0, 0.0, 2000000.0)));
    int iy = int(round(clamp(scaled.y * 65536.0, 0.0, 2000000.0)));
    int iz = int(round(clamp(scaled.z * 65536.0, 0.0, 2000000.0)));
    if ((ix | iy | iz) == 0) return;

    float invN = 1.0 / float(samples);
    [loop]
    for (uint s = 0; s < samples; ++s) {
        float t = (float(s) + rand01(rng)) * invN;
        float3 wp = lerp(p0, p1, t);
        float3 uvw = (wp - DOMAIN_MIN) * INV_DOMAIN_SIZE;
        if (any(uvw <= 0.002) || any(uvw >= 0.998)) continue;
        uint3 vc = uint3(uvw * float3(VOL_X, VOL_Y, VOL_Z));
        vc = min(vc, uint3(VOL_X - 1u, VOL_Y - 1u, VOL_Z - 1u));
        uint vIdx = volCellIndex(vc);
        if (ix > 0) InterlockedAdd(gVolCurr[vIdx].x, ix);
        if (iy > 0) InterlockedAdd(gVolCurr[vIdx].y, iy);
        if (iz > 0) InterlockedAdd(gVolCurr[vIdx].z, iz);
    }
}

void depositPhotonCell(int3 cell, uint n6, float3 xyzFlux, int countAdd) {
    uint key = photonCellKey(cell, n6);
    uint slot = photonHashSlot(key);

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
        if (ix > 0) InterlockedAdd(gPhotonCurr[slot].x, ix);
        if (iy > 0) InterlockedAdd(gPhotonCurr[slot].y, iy);
        if (iz > 0) InterlockedAdd(gPhotonCurr[slot].z, iz);
        if (countAdd > 0) {
            InterlockedAdd(gPhotonCurr[slot].w, countAdd);
            gCounters.InterlockedAdd(CNT_PHOTON_HITS, 1u);
        }
    }
}

// Smooth 2x2 bilinear tangent photon splat -> eliminates cell-grid aliasing & sparse chroma speckle!
void depositPhoton(float3 wp, float3 n, float3 xyzFlux) {
    uint n6 = quantizeNormal6(n);
    float3 gp = wp / PHOTON_CELL_SIZE - 0.5;
    int3 base = int3(floor(gp));
    float3 f = saturate(gp - float3(base));

    if (n6 == 2u || n6 == 3u) {
        float w00 = (1.0 - f.x) * (1.0 - f.z);
        float w10 = f.x * (1.0 - f.z);
        float w01 = (1.0 - f.x) * f.z;
        float w11 = f.x * f.z;
        int cy = int(floor(wp.y / PHOTON_CELL_SIZE));
        depositPhotonCell(int3(base.x,     cy, base.z),     n6, xyzFlux * w00, 1);
        depositPhotonCell(int3(base.x + 1, cy, base.z),     n6, xyzFlux * w10, 0);
        depositPhotonCell(int3(base.x,     cy, base.z + 1), n6, xyzFlux * w01, 0);
        depositPhotonCell(int3(base.x + 1, cy, base.z + 1), n6, xyzFlux * w11, 0);
    } else {
        depositPhotonCell(int3(floor(wp / PHOTON_CELL_SIZE)), n6, xyzFlux, 1);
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

    uint3 minB = gCounters.Load3(CNT_MIN_BRICK_X);
    uint3 maxB = gCounters.Load3(CNT_MAX_BRICK_X);
    float3 activeMin = DOMAIN_MIN + float3(minB) * (GRID_DX * 4.0);
    float3 activeMax = DOMAIN_MIN + float3(maxB + 1u) * (GRID_DX * 4.0);
    if (minB.x > maxB.x) { activeMin = float3(1,1,1); activeMax = float3(0,0,0); }

    float lambda = 380.0 + frac((float(idx & 255u) + rand01(rng)) / 256.0) * 400.0;
    float3 cie = wavelengthToXYZ(lambda);

    float3 ro, rd;
    float power = 1.0;
    bool isSpotBeam = false;
    bool isMoltenBeam = false;

    uint emissiveCount = min(gCounters.Load(CNT_EMISSIVE_BRICKS), MAX_EMISSIVE_BRICKS);
    float lightPick = rand01(rng);

    if (gSceneId == 0 && lightPick < 0.54) {
        // Tight collimated white-light optical laser shaft aimed into the lower-mid intact flint glass prism!
        float3 axis = normalize(gSpotDir.xyz);
        float3 t1 = normalize(cross(abs(axis.y) < 0.9 ? float3(0,1,0) : float3(1,0,0), axis));
        float3 t2 = cross(axis, t1);
        float aR = sqrt(rand01(rng)) * 0.095;
        float aPhi = rand01(rng) * TWO_PI;
        float3 src = gSpotPos.xyz + (t1 * cos(aPhi) + t2 * sin(aPhi)) * aR + axis * 0.02;
        float3 target = float3(0.45 + (rand01(rng) - 0.5) * 0.48, 0.84 + (rand01(rng) - 0.5) * 0.62, (rand01(rng) - 0.5) * 0.34);
        rd = normalize(target - src);
        ro = src;
        power = 2.25; // calibrated for 1M photons/frame (2x smoother caustics!)
        isSpotBeam = true;
    } else if (gSceneId == 1 && emissiveCount > 0u && lightPick < 0.38) {
        uint eIdx = pcgHash(rng++) % emissiveCount;
        uint4 eb = gEmissiveList[eIdx];
        uint3 bc = unpackBrickCoord(eb.x);
        float temp = asfloat(eb.y);
        ro = DOMAIN_MIN + (float3(bc) * 4.0 + float3(rand01(rng), rand01(rng), rand01(rng)) * 4.0) * GRID_DX;
        float z = rand01(rng) * 2.0 - 1.0;
        float phi = rand01(rng) * TWO_PI;
        float r = sqrt(max(0.0, 1.0 - z * z));
        rd = float3(r * cos(phi), z, r * sin(phi));
        cie = wavelengthToXYZ(630.0) * blackbodyRadiance(630.0, temp) * 0.45
            + wavelengthToXYZ(555.0) * blackbodyRadiance(555.0, temp) * 0.35
            + wavelengthToXYZ(470.0) * blackbodyRadiance(470.0, temp) * 0.20;
        power = 0.036;
        isMoltenBeam = true;
        if (dot(cie, cie) < 1e-4) return;
    } else {
        float3 sunDir = normalize(gSunDir.xyz);
        float3 t1 = normalize(cross(abs(sunDir.y) < 0.9 ? float3(0,1,0) : float3(1,0,0), sunDir));
        float3 t2 = cross(sunDir, t1);
        float span = (gSceneId == 2) ? 2.65 : 2.25;
        float u = (rand01(rng) * 2.0 - 1.0) * span;
        float v = (rand01(rng) * 2.0 - 1.0) * span;
        float3 jitter = (t1 * (rand01(rng) - 0.5) + t2 * (rand01(rng) - 0.5)) * 0.012;
        rd = normalize(-sunDir + jitter);
        ro = float3(0.0, 0.9, 0.0) + t1 * u + t2 * v - rd * 4.2;
        power = gSunDir.w * 0.15;
    }

    float3 flux = cie * power;
    bool hadSpecular = false;

    [loop]
    for (int bounce = 0; bounce < 4; ++bounce) {
        HitInfo hit;
        bool didHit = traceScene(ro, rd, 12.0, activeMin, activeMax, gBrickLUT, gCoarseOcc, gSdfTex, gBrickOpt, hit);
        float3 segEnd = didHit ? hit.pos : (ro + rd * 5.0);

        // Splat 3D volumetric spectral light shafts in air (Scene 1 laser beam + dispersed rainbow fan!)
        if (gSceneId == 0) {
            if (isSpotBeam && bounce == 0) {
                // Crisp collimated white-light beam emerging from collimator aperture to prism
                depositVolSegment(ro, segEnd, flux, 0.00024, 6u, rng);
            } else if (hadSpecular && bounce > 0) {
                // Vivid dispersed 3D rainbow light shafts fanning through lab air after refraction/reflection!
                depositVolSegment(ro, segEnd, flux, isSpotBeam ? 0.0022 : 0.00055, 6u, rng);
            }
        } else if (gSceneId == 1 && isMoltenBeam && bounce == 0 && (idx & 3u) == 0u) {
            // Subtle incandescent firelight volumetric haze around molten pour
            depositVolSegment(ro, lerp(ro, segEnd, 0.65), flux, 0.00055, 2u, rng);
        }

        if (!didHit) break;

        if (hit.kind == HIT_MIRROR) {
            hadSpecular = true;
            ro = hit.pos + hit.normal * 0.004;
            rd = reflect(rd, hit.normal);
            flux *= 0.94;
            continue;
        }

        if (hit.kind == HIT_GOLD) {
            // Polished gold concave parabolic reflector -> crisp golden caustic cardioid on wave-tank bed!
            hadSpecular = true;
            ro = hit.pos + hit.normal * 0.005;
            rd = reflect(rd, hit.normal);
            float goldRefl = rgbToSpectrum(float3(1.0, 0.78, 0.34), lambda);
            flux *= goldRefl * 0.95;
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

                float rough = (hit.matId == MAT_ICE) ? (0.02 + 0.08 * hit.damage) : (0.04 * hit.damage);
                if (rough > 0.02) {
                    float3 jitter = float3(rand01(rng)-0.5, rand01(rng)-0.5, rand01(rng)-0.5) * rough;
                    n = normalize(n + jitter);
                }

                if (rand01(rng) < F) {
                    hadSpecular = true;
                    ro = hit.pos + n * 0.005;
                    rd = reflect(rd, n);
                    continue;
                }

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

                // Scene 3: Deposit dancing volumetric underwater sunbeam god-rays inside clear wave tank!
                if (gSceneId == 2 && hit.matId == MAT_WATER && bounce == 0) {
                    float3 rayEnd = inside.exitPos;
                    if (!inside.exited && refrIn.y < -1e-4) {
                        float tf = (0.14 - hit.pos.y) / refrIn.y;
                        if (tf > 0.0) rayEnd = hit.pos + refrIn * min(tf, 3.2);
                    }
                    depositVolSegment(hit.pos, rayEnd, flux * exp(-sigmaA * 0.35), 0.018, 4u, rng);
                }

                flux *= exp(-sigmaA * inside.dist);

                if (!inside.exited || (inside.exitPos.y <= 0.175 && refrIn.y < -0.02)) {
                    if (refrIn.y < -1e-4) {
                        float tf = (0.14 - hit.pos.y) / refrIn.y;
                        if (tf > 0.0 && tf < inside.dist + 0.35) {
                            float3 fp = hit.pos + refrIn * tf;
                            depositPhoton(fp, float3(0, 1, 0), flux * 1.28);
                        }
                    }
                    break;
                }

                float3 nOut = inside.exitNormal;
                if (dot(nOut, refrIn) < 0.0) nOut = -nOut;
                float3 refrOut = refract(refrIn, -nOut, nIOR);
                if (dot(refrOut, refrOut) < 0.01) {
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

        if (hadSpecular && (hit.kind == HIT_FLOOR || hit.kind == HIT_WALL || hit.kind == HIT_ROOM_FLOOR || hit.kind == HIT_TABLE_SIDE)) {
            depositPhoton(hit.pos, hit.normal, flux);
        }
        break;
    }
}
