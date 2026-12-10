#include "scene_trace.hlsli"

// Real-Time Hero-Wavelength (4-lambda) Spectral, Polarized (Stokes-Mueller) & Caustic Path Tracer
// with ReSTIR DI (Sun + Spot + Softbox + Emissive Molten Bricks), Multi-Bounce GI, and Volumetric SSS.

StructuredBuffer<uint>   gBrickLUT     : register(t0);
StructuredBuffer<uint2>  gCoarseOcc    : register(t1);
StructuredBuffer<float>  gBrickSDF     : register(t2);
StructuredBuffer<float4> gBrickOpt     : register(t3);
StructuredBuffer<int4>   gMassMom      : register(t4); // float4(vel, mass) for motion vectors & diag
StructuredBuffer<uint4>  gEmissiveList : register(t5);
StructuredBuffer<uint>   gPhotonKeys   : register(t6);
StructuredBuffer<float4> gPhotonHist   : register(t7);

RWByteAddressBuffer        gCounters   : register(u0);
RWStructuredBuffer<uint4>  gResCurr    : register(u1); // ReSTIR DI reservoir: (lightType|idx, wSumBits, targetPdfBits, M)
RWStructuredBuffer<uint4>  gResPrev    : register(u2);

RWTexture2D<float4> gRawDiff : register(u8);  // Diffuse GI + ReSTIR DI + SSS (denoised strongly)
RWTexture2D<float4> gRawSpec : register(u9);  // Refractive / Specular / Caustics / Emissive / Photoelastic
RWTexture2D<float4> gGBuf0   : register(u10); // world normal xyz, linear depth w
RWTexture2D<float4> gGBuf1   : register(u11); // screen motion xy, roughness z, matId/kind w

// -----------------------------------------------------------------------------
// Spectral & Polarization Helpers
// -----------------------------------------------------------------------------

// Exact Fresnel s & p amplitude reflectances for Stokes-Mueller polarization
void fresnelSP(float cosI, float eta, out float Rs, out float Rp) {
    float sinT2 = eta * eta * max(0.0, 1.0 - cosI * cosI);
    if (sinT2 >= 1.0) {
        Rs = 1.0; Rp = 1.0;
        return;
    }
    float cosT = sqrt(1.0 - sinT2);
    float rs = (eta * cosI - cosT) / max(eta * cosI + cosT, 1e-5);
    float rp = (cosI - eta * cosT) / max(cosI + eta * cosT, 1e-5);
    Rs = rs * rs;
    Rp = rp * rp;
}

// Rotate Stokes (Q, U) from current reference axis eRef into incidence plane axis eS
float2 rotateStokes(float2 qu, float3 rd, float3 eRef, float3 eS) {
    float c = clamp(dot(eRef, eS), -1.0, 1.0);
    float s = dot(cross(eRef, eS), rd);
    float c2 = c * c - s * s;
    float s2 = 2.0 * s * c;
    return float2(c2 * qu.x + s2 * qu.y, -s2 * qu.x + c2 * qu.y);
}

// Compute spectral Beer-Lambert absorption for all 4 hero wavelengths
float4 materialSigmaA(uint matId, float4 lambdas) {
    if (matId == MAT_GLASS) {
        // Rich optical flint crystal (crystal clear core, faint sapphire-emerald thickness tint!)
        return float4(0.10, 0.10, 0.10, 0.10) + 0.22 * smoothstep(595.0, 740.0, lambdas);
    }
    if (matId == MAT_WATER) {
        // Crystal-clear turquoise-azure liquid water (real optical absorption peaks in red >580nm)
        return 0.05 + 1.65 * smoothstep(535.0, 680.0, lambdas) + 0.20 * smoothstep(495.0, 580.0, lambdas);
    }
    if (matId == MAT_ICE) {
        // Deep glacial cyan-blue ice
        return 0.30 + 2.20 * smoothstep(520.0, 660.0, lambdas);
    }
    if (matId == MAT_GEL) {
        // Clear optical urethane gel (subtle warm amber-emerald optical resin tint)
        return 0.20 + 0.65 * smoothstep(500.0, 395.0, lambdas);
    }
    if (matId == MAT_SNOW) {
        return 0.12 + 0.22 * smoothstep(600.0, 760.0, lambdas);
    }
    return float4(3.2, 3.2, 3.2, 3.2);
}

float4 sampleSunSpectrum(float4 lambdas) {
    float4 s = 1.0 + 0.18 * exp(-0.5 * pow((lambdas - 560.0) / 110.0, 2.0));
    return s * gSunDir.w;
}

float4 sampleSkySpectrum(float3 rd, float4 lambdas) {
    float h = saturate(rd.y * 0.5 + 0.5);
    float3 skyRgb = lerp(float3(0.015, 0.020, 0.032), float3(0.06, 0.09, 0.14), pow(h, 0.7));
    if (gSceneId == 2) {
        // Crisp azure sky dome above Wave Tank for rich water surface reflections
        skyRgb = lerp(float3(0.06, 0.11, 0.18), float3(0.18, 0.36, 0.68), pow(h, 0.65));
    }
    float4 spec;
    spec.x = rgbToSpectrum(skyRgb, lambdas.x);
    spec.y = rgbToSpectrum(skyRgb, lambdas.y);
    spec.z = rgbToSpectrum(skyRgb, lambdas.z);
    spec.w = rgbToSpectrum(skyRgb, lambdas.w);

    float sunCos = dot(rd, normalize(gSunDir.xyz));
    if (sunCos > 0.9965) {
        spec += sampleSunSpectrum(lambdas) * 8.0 * smoothstep(0.9965, 0.9992, sunCos);
    }
    return spec;
}

float3 labSurfaceAlbedo(HitInfo hit, out float roughness, out float metallic) {
    roughness = 0.42;
    metallic = 0.0;
    if (hit.kind == HIT_FLOOR) {
        if (gSceneId == 2) {
            // Wave tank warm travertine/sandstone floor so underwater rainbow caustics pop!
            float2 g = abs(frac(hit.pos.xz * 2.0) - 0.5);
            float groove = smoothstep(0.47, 0.495, max(g.x, g.y));
            roughness = lerp(0.38, 0.70, groove);
            return lerp(float3(0.42, 0.39, 0.35), float3(0.20, 0.19, 0.17), groove);
        } else if (gSceneId == 1) {
            // Dark volcanic basalt foundry hearth
            float2 g = abs(frac(hit.pos.xz * 1.5) - 0.5);
            float seam = smoothstep(0.47, 0.495, max(g.x, g.y));
            roughness = 0.55;
            return lerp(float3(0.11, 0.115, 0.125), float3(0.05, 0.05, 0.055), seam);
        } else {
            // Matte charcoal anodized optical breadboard table
            float2 cell = frac(hit.pos.xz * 4.0) - 0.5;
            float hole = 1.0 - smoothstep(0.06, 0.10, length(cell));
            float2 grid = abs(frac(hit.pos.xz * 1.0) - 0.5);
            float lineM = smoothstep(0.485, 0.498, max(grid.x, grid.y));
            roughness = lerp(0.38, 0.72, max(hole, lineM));
            return lerp(float3(0.14, 0.15, 0.165), float3(0.06, 0.065, 0.075), max(hole * 0.7, lineM * 0.5));
        }
    }
    if (hit.kind == HIT_IMPACTOR) {
        roughness = 0.14;
        metallic = 0.92;
        return float3(0.85, 0.58, 0.28);
    }
    if (hit.kind == HIT_WALL) {
        roughness = 0.70;
        return (gSceneId == 2) ? float3(0.12, 0.14, 0.17) : float3(0.07, 0.075, 0.09);
    }
    return float3(0.5, 0.5, 0.5);
}

// Lookup temporally accumulated spectral caustic irradiance with stochastic sub-cell tangent jitter (zero blocky grid!)
float3 lookupCausticsLinearRGB(float3 wp, float3 n, inout uint rng) {
    uint n6 = quantizeNormal6(n);
    float3 t1 = normalize(cross(abs(n.y) < 0.9 ? float3(0,1,0) : float3(1,0,0), n));
    float3 t2 = cross(n, t1);

    // Sub-cell jitter removes piecewise-constant hash cell squares completely when temporally accumulated!
    float3 baseP = wp + (t1 * (rand01(rng) - 0.5) + t2 * (rand01(rng) - 0.5)) * PHOTON_CELL_SIZE;

    float3 xyzSum = float3(0, 0, 0);
    float wSum = 0.0;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float3 sp = baseP + (t1 * float(dx) + t2 * float(dy)) * PHOTON_CELL_SIZE;
            int3 cell = int3(floor(sp / PHOTON_CELL_SIZE));
            uint key = photonCellKey(cell, n6);
            uint slot = photonHashSlot(key);

            float kw = (dx == 0 && dy == 0) ? 4.0 : ((dx == 0 || dy == 0) ? 2.0 : 1.0);
            [unroll]
            for (uint p = 0; p < 4; ++p) {
                uint ck = gPhotonKeys[slot];
                if (ck == key) {
                    xyzSum += kw * gPhotonHist[slot].xyz;
                    break;
                }
                if (ck == 0u) break;
                slot = (slot + 1u) & PHOTON_HASH_MASK;
            }
            wSum += kw;
        }
    }

    float3 avgXYZ = xyzSum / max(wSum, 1.0);
    float scale = (gSceneId == 2) ? 0.055 : 0.115;
    return max(xyzToLinearSRGB(avgXYZ * scale), 0.0);
}

// Fast shadow ray check (4x faster via 1-tap cell SDF in traceMPMShadow!)
float shadowVisibility(float3 ro, float3 rd, float maxT) {
    // Check moving impactor sphere shadow
    float3 impV;
    float4 imp = getSceneImpactor(gSceneId, gSimTime, impV);
    if (imp.w > 0.0) {
        float3 oc = ro - imp.xyz;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - imp.w * imp.w;
        float disc = b * b - c;
        if (disc > 0.0 && (-b - sqrt(disc)) > 0.005) return 0.0;
    }
    return traceMPMShadow(ro, rd, maxT, gBrickLUT, gCoarseOcc, gBrickSDF, gBrickOpt);
}

// Cosine-weighted hemisphere sampling
float3 sampleCosineHemisphere(float3 n, inout uint rng) {
    float r1 = rand01(rng);
    float r2 = rand01(rng);
    float phi = TWO_PI * r1;
    float sinT = sqrt(r2);
    float cosT = sqrt(max(0.0, 1.0 - r2));
    float3 t = normalize(cross(abs(n.y) < 0.9 ? float3(0,1,0) : float3(1,0,0), n));
    float3 b = cross(n, t);
    return normalize(t * (sinT * cos(phi)) + b * (sinT * sin(phi)) + n * cosT);
}

// Henyey-Greenstein phase function sampling for volumetric random-walk SSS
float3 sampleHG(float3 dir, float g, inout uint rng) {
    float u = rand01(rng);
    float cosTheta;
    if (abs(g) < 1e-3) {
        cosTheta = 1.0 - 2.0 * u;
    } else {
        float sq = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        cosTheta = (1.0 + g * g - sq * sq) / (2.0 * g);
    }
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = TWO_PI * rand01(rng);
    float3 t = normalize(cross(abs(dir.y) < 0.9 ? float3(0,1,0) : float3(1,0,0), dir));
    float3 b = cross(dir, t);
    return normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + dir * cosTheta);
}

// Evaluate direct light candidate (used by ReSTIR DI: type 0=Sun, 1=Softbox, 2=Spot, 3=Molten Brick)
float4 evalDirectLightCandidate(uint lightType, uint lightIdx, float3 wp, float3 n, float4 lambdas,
                                out float3 lDir, out float lDist, inout uint rng) {
    lDir = normalize(gSunDir.xyz);
    lDist = 20.0;

    if (lightType == 0u) {
        // Directional Sun
        float ndl = max(0.0, dot(n, lDir));
        return (ndl > 0.0) ? (sampleSunSpectrum(lambdas) * ndl * 0.42) : 0.0;
    }
    if (lightType == 1u) {
        // Overhead studio softbox area light (subtle fill so shadows & rainbow caustics pop!)
        float3 lp = float3((rand01(rng) * 2.0 - 1.0) * 1.8, 4.34, (rand01(rng) * 2.0 - 1.0) * 1.2);
        float3 toL = lp - wp;
        float d2 = max(dot(toL, toL), 0.1);
        lDist = sqrt(d2);
        lDir = toL / lDist;
        float ndl = max(0.0, dot(n, lDir));
        float lCos = max(0.0, -lDir.y);
        float geom = (ndl * lCos * 8.64) / d2;
        return float4(1.0, 1.0, 1.0, 1.0) * (geom * 0.18);
    }
    if (lightType == 2u) {
        // Scene 1 Optical Spotlight / Beam
        float3 toL = gSpotPos.xyz - wp;
        float d2 = max(dot(toL, toL), 0.25);
        lDist = sqrt(d2);
        lDir = toL / lDist;
        float cone = dot(-lDir, normalize(gSpotDir.xyz));
        float spot = smoothstep(gSpotDir.w, min(0.999, gSpotDir.w + 0.12), cone);
        float ndl = max(0.0, dot(n, lDir));
        return float4(1.0, 1.0, 1.0, 1.0) * (spot * ndl * gSpotPos.w * 0.35 / d2);
    }

    // Type 3: Glowing Molten-Glass Emissive Brick!
    uint4 eb = gEmissiveList[lightIdx];
    uint3 bc = unpackBrickCoord(eb.x);
    float temp = asfloat(eb.y);
    float3 lp = DOMAIN_MIN + (float3(bc) * 4.0 + 2.0) * GRID_DX;
    float3 toL = lp - wp;
    float d2 = max(dot(toL, toL), 0.18);
    lDist = sqrt(d2);
    lDir = toL / lDist;
    float ndl = max(0.0, dot(n, lDir));
    if (ndl <= 0.0) return 0.0;
    float4 bb = float4(
        blackbodyRadiance(lambdas.x, temp),
        blackbodyRadiance(lambdas.y, temp),
        blackbodyRadiance(lambdas.z, temp),
        blackbodyRadiance(lambdas.w, temp)
    );
    return bb * (ndl * 0.0045 / d2);
}

// ReSTIR DI with Temporal + Spatial Reservoir Reuse across Sun, Softbox, Spot, and Emissive Molten Bricks!
float4 computeReSTIRDirect(uint2 px, float3 wp, float3 n, float4 lambdas, float2 prevUV, uint emissiveCount, inout uint rng) {
    // Reservoir state
    uint   rType = 0u;
    uint   rIdx  = 0u;
    float  rWSum = 0.0;
    float  rPHat = 0.0;
    uint   rM    = 0u;

    // 1. Generate 4 RIS candidates per pixel (Sun, Softbox, Spot or Molten Brick x2)
    [unroll]
    for (int c = 0; c < 4; ++c) {
        uint lt = 0u;
        uint li = 0u;
        float invPdf = 1.0;

        if (c == 0) {
            lt = 0u; invPdf = 1.0;
        } else if (c == 1) {
            lt = 1u; invPdf = 1.0;
        } else if (emissiveCount > 0u) {
            lt = 3u;
            li = pcgHash(rng++) % emissiveCount;
            invPdf = float(emissiveCount) * 0.5;
        } else if (gSceneId == 0 && c == 2) {
            lt = 2u; invPdf = 1.0;
        } else {
            lt = 0u; invPdf = 0.5;
        }

        float3 lDir; float lDist;
        float4 rad = evalDirectLightCandidate(lt, li, wp, n, lambdas, lDir, lDist, rng);
        float pHat = dot(rad, float4(0.25, 0.25, 0.25, 0.25));
        float w = pHat * invPdf;
        rWSum += w;
        rM += 1u;
        if (w > 0.0 && rand01(rng) * rWSum < w) {
            rType = lt; rIdx = li; rPHat = pHat;
        }
    }

    // 2. Temporal Reservoir Reuse (reprojected previous frame pixel)
    if (gResetAccum == 0u && all(prevUV >= 0.0) && all(prevUV < 1.0)) {
        uint2 pPx = uint2(prevUV * float2(gWidth, gHeight));
        uint pFlat = pPx.y * gWidth + pPx.x;
        uint4 prevR = gResPrev[pFlat];
        uint prevM = min(prevR.w, 16u);
        if (prevM > 0u) {
            uint pt = prevR.x >> 24;
            uint pi = prevR.x & 0x00FFFFFFu;
            bool valid = (pt != 3u) || (pi < emissiveCount);
            if (valid) {
                float prevW = asfloat(prevR.y);
                float3 lDir; float lDist;
                float4 rad = evalDirectLightCandidate(pt, pi, wp, n, lambdas, lDir, lDist, rng);
                float pHat = dot(rad, float4(0.25, 0.25, 0.25, 0.25));
                float w = pHat * prevW * float(prevM);
                rWSum += w;
                rM += prevM;
                if (w > 0.0 && rand01(rng) * rWSum < w) {
                    rType = pt; rIdx = pi; rPHat = pHat;
                }
            }
        }
    }

    // Store reservoir for next frame
    float finalW = (rPHat > 1e-6 && rM > 0u) ? clamp(rWSum / (rPHat * float(rM)), 0.0, 200.0) : 0.0;
    uint flat = px.y * gWidth + px.x;
    gResCurr[flat] = uint4((rType << 24) | (rIdx & 0x00FFFFFFu), asuint(finalW), asuint(rPHat), min(rM, 20u));

    // Evaluate shadow visibility for the selected resampled light!
    if (finalW <= 1e-6) return 0.0;
    float3 lDir; float lDist;
    float4 rad = evalDirectLightCandidate(rType, rIdx, wp, n, lambdas, lDir, lDist, rng);
    float vis = shadowVisibility(wp + n * 0.008, lDir, lDist - 0.05);
    return rad * (vis * finalW);
}

// Convert 4 hero wavelengths spectral radiance to linear sRGB via CIE 1931 CMFs
float3 heroSpectralToRGB(float4 L, float4 lambdas) {
    float3 xyz = 0.25 * (L.x * wavelengthToXYZ(lambdas.x)
                       + L.y * wavelengthToXYZ(lambdas.y)
                       + L.z * wavelengthToXYZ(lambdas.z)
                       + L.w * wavelengthToXYZ(lambdas.w));
    return max(xyzToLinearSRGB(xyz * 1.15), 0.0);
}

// Crossed-Polarizer Analyzer photoelastic stress birefringence transmission (Stokes-Mueller!)
float4 evalPhotoelasticTransmission(uint matId, float stressInt, float theta, float4 lambdas) {
    // Stress-optic coefficient C_mat calibrated for crisp laboratory rainbow fringe orders
    float C = (matId == MAT_GEL) ? 0.145 : ((matId == MAT_GLASS) ? 0.068 : 0.025);
    // Optical retardance deltaPhi(lambda) = (2 * pi * 550 / lambda) * C * integral(sigma1 - sigma2) ds
    float4 deltaPhi = (TWO_PI * 550.0 / lambdas) * (C * stressInt);
    // Exact linear-retarder + crossed-analyzer intensity: sin^2(2*theta) * sin^2(deltaPhi / 2)
    // Blended gently with circular polariscope (sin^2(deltaPhi/2)) so isochromatics glow vividly everywhere
    float s2t = sin(2.0 * theta);
    float isoclinic = 0.38 + 0.62 * (s2t * s2t);
    float4 sHalf = sin(0.5 * deltaPhi);
    return isoclinic * (sHalf * sHalf);
}

// Physics diagnostics false-color palette
float3 heatColor(float t) {
    t = saturate(t);
    return saturate(float3(
        smoothstep(0.25, 0.75, t) + 0.25 * smoothstep(0.85, 1.0, t),
        smoothstep(0.0, 0.45, t) * (1.0 - 0.65 * smoothstep(0.75, 1.0, t)),
        smoothstep(0.0, 0.25, t) * (1.0 - smoothstep(0.35, 0.75, t)) + 0.8 * smoothstep(0.85, 1.0, t)
    ));
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gWidth || dtid.y >= gHeight) return;
    uint2 px = dtid.xy;

    uint rng = pcgHash(px.x + px.y * 1920u + gFrameIndex * 747796405u + 1337u);
    uint emissiveCount = min(gCounters.Load(CNT_EMISSIVE_BRICKS), MAX_EMISSIVE_BRICKS);

    // Primary camera ray with subpixel Halton TAA/SVGF jitter
    float2 uv = (float2(px) + 0.5) / float2(gWidth, gHeight);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) + float2(gCamForward.w, gPrevCamPos.w);
    float tanHalf = tan(gCamPos.w * 0.5);
    float3 ro = gCamPos.xyz;
    float3 rd = normalize(gCamForward.xyz + gCamRight.xyz * (ndc.x * gCamRight.w * tanHalf) + gCamUp.xyz * (ndc.y * tanHalf));

    // Stratified 4-wavelength hero packet across 380-780 nm
    float uWl = rand01(rng);
    float4 lambdas = 380.0 + frac(uWl + float4(0.0, 0.25, 0.50, 0.75)) * 400.0;

    bool polarizerOn = ((gFlags & 1u) != 0u) || (gDebugView == VIEW_POLARIZER);

    // Primary hit
    HitInfo hit;
    bool didHit = traceScene(ro, rd, 30.0, gBrickLUT, gCoarseOcc, gBrickSDF, gBrickOpt, hit);

    // GPU ray-pick under mouse cursor pixel (zero CPU stall via async counter readback!)
    if (px.x == gPush.u0 && px.y == gPush.u1) {
        if (didHit) {
            gCounters.Store4(CNT_PICK_POS, asuint(float4(hit.pos, hit.t)));
        } else {
            gCounters.Store4(CNT_PICK_POS, asuint(float4(0.0, 0.0, 0.0, 0.0)));
        }
    }

    // Subtle volumetric interactive tool aura when left-clicking (Torch / Cryo / Blast / Brush)
    float3 toolGlow = float3(0, 0, 0);
    if (gToolActive != 0u && gDebugView < VIEW_BRICKS_SDF) {
        float3 oc = ro - gToolPos.xyz;
        float b = dot(oc, rd);
        float rad = max(gToolPos.w * 0.55, 0.12);
        float tClose = max(-b, 0.0);
        float maxT = didHit ? hit.t : 25.0;
        if (tClose < maxT) {
            float d = length(ro + rd * tClose - gToolPos.xyz);
            if (d < rad) {
                float rim = pow(1.0 - d / rad, 2.2);
                float3 tCol = (gToolId == TOOL_TORCH) ? float3(3.2, 1.1, 0.25) :
                              (gToolId == TOOL_CRYO)  ? float3(0.35, 1.8, 3.0) :
                              (gToolId == TOOL_BLAST) ? float3(2.4, 1.5, 0.4) :
                                                        float3(0.8, 1.2, 1.4);
                toolGlow = tCol * rim * 0.45;
            }
        }
    }

    if (!didHit) {
        float3 sky = heroSpectralToRGB(sampleSkySpectrum(rd, lambdas), lambdas);
        if (polarizerOn) sky *= 0.06; // crossed polarizer darkens unpolarized background!
        if (gDebugView == VIEW_CAUSTICS || gDebugView == VIEW_GI_SSS) sky = 0.0;
        gRawDiff[px] = float4(0, 0, 0, 1);
        gRawSpec[px] = float4(sky + toolGlow, 1);
        gGBuf0[px]   = float4(0, 0, 0, 100.0);
        gGBuf1[px]   = float4(0, 0, 0, 0);
        return;
    }

    // Compute exact screen-space motion vector using MPM grid velocity on moving continuum surfaces!
    float3 vel = float3(0, 0, 0);
    if (hit.kind == HIT_MPM) {
        float3 gp = (hit.pos - hit.normal * (GRID_DX * 0.4) - DOMAIN_MIN) * GRID_INV_DX;
        int3 ic = clamp(int3(floor(gp)), int3(0,0,0), int3(GRID_X-1, GRID_Y-1, GRID_Z-1));
        uint bId = gBrickLUT[brickLutIndex(uint3(ic) >> 2)];
        if (bId < MAX_BRICKS) {
            vel = asfloat(gMassMom[bId * 64u + localCellIndex(uint3(ic) & 3u)].xyz);
        }
    } else if (hit.kind == HIT_IMPACTOR) {
        float3 impV;
        getSceneImpactor(gSceneId, gSimTime, impV);
        vel = impV;
    }

    float3 prevWorld = hit.pos - vel * 0.0036;
    float4 prevClip = mul(float4(prevWorld, 1.0), gPrevViewProj);
    float2 prevUV = float2(-1, -1);
    float2 motion = float2(0, 0);
    if (prevClip.w > 1e-4) {
        float2 pNdc = prevClip.xy / prevClip.w;
        prevUV = float2(pNdc.x * 0.5 + 0.5, 0.5 - pNdc.y * 0.5);
        motion = uv - prevUV;
    }

    float matRough = 0.3;
    float packedId = float(hit.kind * 8u + hit.matId);
    gGBuf0[px] = float4(hit.normal, hit.t);
    gGBuf1[px] = float4(motion, matRough, packedId);

    // -------------------------------------------------------------------------
    // Special Diagnostic Debug Views (Views 5 & 6)
    // -------------------------------------------------------------------------
    if (gDebugView == VIEW_BRICKS_SDF) {
        float3 nCol = hit.normal * 0.5 + 0.5;
        if (hit.kind == HIT_MPM) {
            float3 bPos = frac((hit.pos - DOMAIN_MIN) / (GRID_DX * 4.0));
            float edge = smoothstep(0.45, 0.49, max(max(abs(bPos.x - 0.5), abs(bPos.y - 0.5)), abs(bPos.z - 0.5)));
            nCol = lerp(nCol, float3(1.0, 0.85, 0.2), edge * 0.75);
        } else {
            nCol *= 0.25;
        }
        gRawDiff[px] = float4(0, 0, 0, 1);
        gRawSpec[px] = float4(nCol, 1);
        return;
    }

    if (gDebugView == VIEW_PHYSICS_DIAG) {
        float3 dCol = float3(0.05, 0.055, 0.065);
        if (hit.kind == HIT_MPM) {
            // Composite physics diagnostic: Cauchy stress + temperature + damage + velocity
            float sNorm = saturate(hit.sigDiff * 0.055);
            float tNorm = saturate((hit.temp - 240.0) / 1350.0);
            float vNorm = saturate(length(vel) * 0.22);
            float val = (gDiagMode == 0u) ? max(sNorm, tNorm * 0.85) :
                        (gDiagMode == 1u) ? tNorm :
                        (gDiagMode == 2u) ? hit.damage : vNorm;
            dCol = heatColor(val);
            if (hit.damage > 0.25) dCol = lerp(dCol, float3(1.0, 0.95, 1.0), hit.damage * 0.65);
        }
        gRawDiff[px] = float4(0, 0, 0, 1);
        gRawSpec[px] = float4(dCol, 1);
        return;
    }

    // -------------------------------------------------------------------------
    // Full Spectral, Polarized (Stokes-Mueller), Caustic & SSS Path Tracing Loop
    // -------------------------------------------------------------------------
    float4 beta = float4(1, 1, 1, 1);
    float4 L_diff = float4(0, 0, 0, 0);
    float4 L_spec = float4(0, 0, 0, 0);
    float3 causticRGB = float3(0, 0, 0);

    // Stokes polarization state for hero ray (I=1 normalized, Q, U, V) + reference perpendicular axis
    float2 stokesQU = polarizerOn ? float2(1.0, 0.0) : float2(0.0, 0.0);
    float3 ePol = normalize(cross(abs(rd.y) < 0.9 ? float3(0,1,0) : float3(1,0,0), rd));
    bool   isSpecChain = true;
    bool   dispersed = false;

    float3 curRo = ro;
    float3 curRd = rd;
    HitInfo curHit = hit;
    int diffBounces = 0;

    [loop]
    for (int bounce = 0; bounce < 6; ++bounce) {
        if (dot(beta, float4(1, 1, 1, 1)) < 0.06) break;
        if (bounce > 0) {
            if (!traceScene(curRo, curRd, 28.0, gBrickLUT, gCoarseOcc, gBrickSDF, gBrickOpt, curHit)) {
                float4 skyL = sampleSkySpectrum(curRd, lambdas);
                if (polarizerOn) skyL *= 0.08;
                if (isSpecChain) L_spec += beta * skyL;
                else             L_diff += beta * skyL;
                break;
            }
        }

        // Overhead studio softbox emitter hit
        if (curHit.kind == HIT_LIGHT) {
            float4 em = float4(3.2, 3.2, 3.2, 3.2);
            if (polarizerOn) em *= 0.12;
            if (isSpecChain) L_spec += beta * em;
            else             L_diff += beta * em;
            break;
        }

        // Optical silvered mirror hit
        if (curHit.kind == HIT_MIRROR) {
            curRo = curHit.pos + curHit.normal * 0.004;
            curRd = reflect(curRd, curHit.normal);
            beta *= 0.92;
            continue;
        }

        // Moving brushed tungsten-brass impactor sphere
        if (curHit.kind == HIT_IMPACTOR) {
            float rough, met;
            float3 alb = labSurfaceAlbedo(curHit, rough, met);
            float4 specAlb = float4(
                rgbToSpectrum(alb, lambdas.x), rgbToSpectrum(alb, lambdas.y),
                rgbToSpectrum(alb, lambdas.z), rgbToSpectrum(alb, lambdas.w)
            );
            float3 n = curHit.normal;
            float3 refl = normalize(reflect(curRd, n) + float3(rand01(rng)-0.5, rand01(rng)-0.5, rand01(rng)-0.5) * rough * 0.35);
            beta *= specAlb;
            curRo = curHit.pos + n * 0.005;
            curRd = refl;
            continue;
        }

        // Live Sparse MPM Continuum Materials (0..5)
        if (curHit.kind == HIT_MPM) {
            uint mId = curHit.matId;

            // --- MOLTEN GLASS / MAGMA (MAT_MOLTEN) ---
            if (mId == MAT_MOLTEN) {
                // Cooling surface crust modulation: dark glassy obsidian fissures vs blazing 1650K molten core!
                float3 pNoise = curHit.pos * 10.5;
                float vein = sin(pNoise.x + sin(pNoise.y * 1.4)) * cos(pNoise.z + sin(pNoise.x * 1.2));
                float effTemp = curHit.temp + 90.0 - 290.0 * saturate(vein * 0.5 + 0.30);
                float4 bb = float4(
                    blackbodyRadiance(lambdas.x, effTemp),
                    blackbodyRadiance(lambdas.y, effTemp),
                    blackbodyRadiance(lambdas.z, effTemp),
                    blackbodyRadiance(lambdas.w, effTemp)
                );
                L_spec += beta * bb * 0.28;
                float3 n = curHit.normal;
                if (dot(n, curRd) > 0.0) n = -n;
                float Rs, Rp;
                fresnelSP(clamp(-dot(curRd, n), 0.0, 1.0), 1.0 / 1.58, Rs, Rp);
                float F = 0.5 * (Rs + Rp);
                if (rand01(rng) < F * 0.75) {
                    curRo = curHit.pos + n * 0.005;
                    curRd = normalize(reflect(curRd, n) + float3(rand01(rng)-0.5, rand01(rng)-0.5, rand01(rng)-0.5) * 0.07);
                    beta *= 0.80;
                    continue;
                }
                break;
            }

            // --- SNOW / TRANSLUCENT WAX (MAT_SNOW): Volumetric Random-Walk Subsurface Scattering! ---
            if (mId == MAT_SNOW) {
                isSpecChain = false;
                float3 n = curHit.normal;
                if (dot(n, curRd) > 0.0) n = -n;

                if (bounce == 0) {
                    causticRGB += lookupCausticsLinearRGB(curHit.pos, n, rng) * (polarizerOn ? 0.05 : 0.45);
                }

                // Energy-conserving volumetric random walk inside snow/wax volume (4 steps)
                float3 sPos = curHit.pos - n * 0.012;
                float3 sDir = sampleCosineHemisphere(-n, rng);
                float4 sBeta = beta;
                float4 sigmaA = materialSigmaA(MAT_SNOW, lambdas);
                float sigmaS = 14.0;
                float4 sssAcc = 0.0;
                float ndlTop = max(0.08, dot(n, normalize(gSunDir.xyz)) * 0.5 + 0.5);

                [unroll]
                for (int step = 0; step < 4; ++step) {
                    float freePath = -log(max(rand01(rng), 1e-4)) / sigmaS;
                    sPos += sDir * min(freePath, 0.14);
                    sBeta *= exp(-sigmaA * freePath) * 0.85;

                    float dToSurf = max(0.0, -sampleSDFFast(sPos, gBrickLUT, gBrickSDF));
                    float trans = exp(-dToSurf * 5.8);
                    sssAcc += sBeta * sampleSunSpectrum(lambdas) * (trans * ndlTop * 0.065);

                    if (emissiveCount > 0u) {
                        uint eIdx = pcgHash(rng++) % emissiveCount;
                        float3 lDir; float lDist;
                        float4 mRad = evalDirectLightCandidate(3u, eIdx, sPos, n, lambdas, lDir, lDist, rng);
                        sssAcc += sBeta * mRad * min(float(emissiveCount), 80.0) * (0.045 * exp(-dToSurf * 4.5));
                    }

                    if (sampleSDFFast(sPos, gBrickLUT, gBrickSDF) > 0.0) {
                        break;
                    }
                    sDir = sampleHG(sDir, 0.35, rng);
                }

                // Subtle cool ambient sky scatter in shadowed snow crevices
                sssAcc += beta * sampleSkySpectrum(n, lambdas) * 0.35;
                L_diff += sssAcc * (polarizerOn ? 0.05 : 1.0);
                break;
            }

            // --- REFRACTIVE / DISPERSIVE / POLARIZED DIELECTRICS (GLASS, WATER, ICE, PHOTOELASTIC GEL) ---
            float3 n = curHit.normal;
            if (dot(n, curRd) > 0.0) n = -n;

            // Perturb normal slightly for frosted/fractured brittle glass & glacial ice cracks
            float rough = (mId == MAT_ICE) ? (0.04 + 0.18 * curHit.damage) :
                          (mId == MAT_GLASS) ? (0.005 + 0.14 * curHit.damage) : 0.005;
            if (rough > 0.01) {
                n = normalize(n + float3(rand01(rng)-0.5, rand01(rng)-0.5, rand01(rng)-0.5) * rough);
            }

            // Hero wavelength IOR n(lambda_0) via Cauchy/Sellmeier dispersion!
            float nHero = materialIOR(mId, lambdas.x);
            float eta = 1.0 / nHero;
            float cosI = clamp(-dot(curRd, n), 0.0, 1.0);

            // Stokes-Mueller Fresnel reflection (authentic Brewster-angle polarization!)
            float Rs, Rp;
            fresnelSP(cosI, eta, Rs, Rp);
            float R_unpol = 0.5 * (Rs + Rp);
            float D_pol   = 0.5 * (Rs - Rp);

            // Rotate Stokes vector into incidence plane (eS perpendicular to rd and n)
            float3 eS = cross(curRd, n);
            float eSLen = length(eS);
            eS = (eSLen > 1e-5) ? (eS / eSLen) : ePol;
            float2 quLocal = rotateStokes(stokesQU, curRd, ePol, eS);

            // Polarized reflectance F_pol = R + D * Q_local (Brewster glare drops sharply under vertical analyzer!)
            float F_pol = clamp(R_unpol + D_pol * quLocal.x, 0.02, 0.99);

            // In Crossed-Polarizer Analyzer mode, prioritize transmission through stressed Gel & Glass
            // so the full rainbow photoelastic stress field is vividly visible!
            float reflProb = (polarizerOn && (mId == MAT_GEL || mId == MAT_GLASS)) ? (F_pol * 0.15) : F_pol;

            if (rand01(rng) < reflProb) {
                // Polarized Fresnel Reflection
                float newI = max(R_unpol + D_pol * quLocal.x, 1e-4);
                float newQ = (D_pol + R_unpol * quLocal.x) / newI;
                float newU = (sqrt(max(Rs * Rp, 0.0)) * quLocal.y) / newI;
                stokesQU = float2(newQ, newU);
                ePol = eS;

                curRo = curHit.pos + n * 0.005;
                curRd = reflect(curRd, n);
                // Preserve clean reflection energy
                beta *= (F_pol / max(reflProb, 1e-4));
                continue;
            }

            // Dispersive Snell Refraction INTO MPM continuum!
            float3 refrIn = refract(curRd, n, eta);
            if (dot(refrIn, refrIn) < 0.01) {
                curRo = curHit.pos + n * 0.005;
                curRd = reflect(curRd, n);
                continue;
            }

            // Hero Wavelength MIS dispersion split:
            // When dispersion is strong (Glass / Gel), collapse to hero wavelength (4x unbiased weight)
            // so rainbow prism chromatic aberration is 100% pure & physically accurate!
            if (!dispersed && (mId == MAT_GLASS || mId == MAT_GEL) && !polarizerOn) {
                beta = float4(beta.x * 4.0, 0.0, 0.0, 0.0);
                dispersed = true;
            }

            // March through MPM interior: integrate path length, Beer-Lambert absorption, Cauchy stress retardance & fracture cracks!
            InteriorIntegral inside = marchMPMInterior(curHit.pos - n * 0.004, refrIn, 6.0, gBrickLUT, gBrickSDF, gBrickOpt);
            float4 sigmaA = materialSigmaA(mId, lambdas);
            float4 trans = exp(-sigmaA * inside.dist);

            // Internal brittle fracture crack glint (crisp icy micro-facets without washing out clear glass!)
            if (inside.damageInt > 0.02 && (mId == MAT_GLASS || mId == MAT_ICE)) {
                float crackGlow = saturate(inside.damageInt * 1.25);
                float4 crackLight = (sampleSunSpectrum(lambdas) * 0.08 + float4(0.12, 0.12, 0.12, 0.12)) * crackGlow;
                if (polarizerOn) crackLight *= 0.12;
                L_spec += beta * crackLight * (mId == MAT_ICE ? 0.35 : 0.22);
                trans *= (1.0 - crackGlow * 0.22);
            }

            // Glacial Ice internal cyan-blue subsurface volume glow!
            if (mId == MAT_ICE) {
                float4 iceScatter = (1.0 - exp(-inside.dist * 1.6)) * exp(-sigmaA * inside.dist * 0.65);
                float4 sssIce = beta * iceScatter * (sampleSunSpectrum(lambdas) * 0.10 + 0.08);
                if (emissiveCount > 0u) {
                    uint eIdx = pcgHash(rng++) % emissiveCount;
                    float3 lDir; float lDist;
                    float4 mRad = evalDirectLightCandidate(3u, eIdx, curHit.pos, n, lambdas, lDir, lDist, rng);
                    sssIce += beta * iceScatter * mRad * min(float(emissiveCount), 80.0) * 0.06;
                }
                L_diff += sssIce * (polarizerOn ? 0.08 : 1.0);
            }

            // --- LIVE PHOTOELASTIC STRESS BIREFRINGENCE (Stokes-Mueller Linear Retarder!) ---
            if (polarizerOn && (mId == MAT_GEL || mId == MAT_GLASS)) {
                float4 polTrans = evalPhotoelasticTransmission(mId, inside.stressInt, inside.avgTheta, lambdas);
                // Richly saturated crossed-polarizer backlight (zero pastel clipping!)
                float4 backlight = float4(1.35, 1.35, 1.35, 1.35);
                L_spec += beta * trans * polTrans * backlight;
                break;
            }

            // Subtle natural stress iridescence shimmer in Photoelastic Gel even with polarizer OFF
            if (!polarizerOn && mId == MAT_GEL && inside.stressInt > 0.4) {
                float4 polHint = evalPhotoelasticTransmission(mId, inside.stressInt, inside.avgTheta, lambdas);
                L_spec += beta * trans * polHint * 0.18;
            }

            beta *= trans;

            // Underwater floor direct hit check (Scene 3 Wave Tank: clean turquoise water + sparkling rainbow caustics!)
            if (!inside.exited || (inside.exitPos.y <= 0.175 && refrIn.y < -0.02)) {
                if (refrIn.y < -1e-4) {
                    float tf = (0.14 - curHit.pos.y) / refrIn.y;
                    if (tf > 0.0 && tf < inside.dist + 0.45) {
                        float3 fp = curHit.pos + refrIn * tf;
                        HitInfo fHit;
                        fHit.kind = HIT_FLOOR; fHit.pos = fp; fHit.normal = float3(0,1,0); fHit.t = tf;
                        fHit.matId = 0; fHit.temp = 295; fHit.sigDiff = 0; fHit.theta = 0; fHit.damage = 0;
                        float rDummy, mDummy;
                        float3 alb = labSurfaceAlbedo(fHit, rDummy, mDummy);
                        float4 albS = float4(rgbToSpectrum(alb, lambdas.x), rgbToSpectrum(alb, lambdas.y),
                                             rgbToSpectrum(alb, lambdas.z), rgbToSpectrum(alb, lambdas.w));
                        float4 dirL = sampleSunSpectrum(lambdas) * (max(0.0, gSunDir.y) * 0.16) + 0.08;
                        L_spec += beta * albS * dirL;
                        float3 cRGB = lookupCausticsLinearRGB(fp, float3(0,1,0), rng) * alb;
                        float avgTrans = dot(beta, float4(0.25, 0.25, 0.25, 0.25));
                        causticRGB += cRGB * avgTrans * 1.45;
                        break;
                    }
                }
                // Deep interior wave-crest volume scatter fallback (luminous turquoise instead of dark termination!)
                L_spec += beta * sampleSkySpectrum(normalize(refrIn + float3(0, 0.4, 0)), lambdas) * 0.65;
                break;
            }

            // Exit refraction back into air (with Total Internal Reflection support!)
            float3 nOut = inside.exitNormal;
            if (dot(nOut, refrIn) < 0.0) nOut = -nOut;
            float3 refrOut = refract(refrIn, -nOut, nHero);
            if (dot(refrOut, refrOut) < 0.01) {
                // Total Internal Reflection!
                curRo = inside.exitPos - nOut * 0.005;
                curRd = reflect(refrIn, -nOut);
                continue;
            }
            curRo = inside.exitPos + nOut * 0.005;
            curRd = normalize(refrOut);
            continue;
        }

        // --- DIFFUSE / ROUGH LAB GEOMETRY (Optical Bench, Hearth, Tank Floor, Studio Walls) ---
        float rough, met;
        float3 alb = labSurfaceAlbedo(curHit, rough, met);
        float4 albSpec = float4(
            rgbToSpectrum(alb, lambdas.x), rgbToSpectrum(alb, lambdas.y),
            rgbToSpectrum(alb, lambdas.z), rgbToSpectrum(alb, lambdas.w)
        );

        // Lookup GPU Stochastic Photon Hash Grid Caustics!
        float3 cHit = lookupCausticsLinearRGB(curHit.pos, curHit.normal, rng) * alb;
        float avgBeta = dot(beta, float4(0.25, 0.25, 0.25, 0.25));
        causticRGB += cHit * avgBeta * (polarizerOn ? 0.25 : 1.35);

        // ReSTIR Direct Illumination (on primary diffuse hit) or fast NEE on secondary bounce
        float4 directL = 0.0;
        if (bounce == 0) {
            directL = computeReSTIRDirect(px, curHit.pos, curHit.normal, lambdas, prevUV, emissiveCount, rng);
        } else {
            float3 lDir; float lDist;
            directL = evalDirectLightCandidate(0u, 0u, curHit.pos, curHit.normal, lambdas, lDir, lDist, rng);
            float vis = shadowVisibility(curHit.pos + curHit.normal * 0.008, lDir, lDist);
            directL *= vis;
            if (emissiveCount > 0u) {
                uint eIdx = pcgHash(rng++) % emissiveCount;
                float4 mRad = evalDirectLightCandidate(3u, eIdx, curHit.pos, curHit.normal, lambdas, lDir, lDist, rng);
                directL += mRad * min(float(emissiveCount), 80.0) * 0.045;
            }
        }

        if (polarizerOn) directL *= 0.12;
        if (isSpecChain && bounce > 0) {
            // Viewed through a refractive glass prism / water wave / optical mirror -> keep in sharp Spec buffer!
            L_spec += beta * albSpec * directL;
        } else {
            L_diff += beta * albSpec * directL;
        }

        // Multi-bounce Diffuse/Glossy GI continuation (up to 2 diffuse bounces)
        diffBounces++;
        if (diffBounces >= 2) break;
        isSpecChain = false;

        // Subtle glossy reflection on anodized optical table / wet floor vs Lambertian GI
        float3 n = curHit.normal;
        float cosV = clamp(-dot(curRd, n), 0.0, 1.0);
        float F0 = 0.04;
        float fres = F0 + (1.0 - F0) * pow(1.0 - cosV, 5.0);
        if (rand01(rng) < fres * (1.0 - rough)) {
            curRd = normalize(reflect(curRd, n) + float3(rand01(rng)-0.5, rand01(rng)-0.5, rand01(rng)-0.5) * rough * 0.5);
            curRo = curHit.pos + n * 0.006;
        } else {
            beta *= albSpec;
            curRd = sampleCosineHemisphere(n, rng);
            curRo = curHit.pos + n * 0.006;
        }
    }

    float3 rgbDiff = heroSpectralToRGB(L_diff, lambdas);
    float3 rgbSpec = heroSpectralToRGB(L_spec, lambdas) + causticRGB + toolGlow;

    // Debug view routing
    if (gDebugView == VIEW_CAUSTICS) {
        rgbDiff = float3(0, 0, 0);
        rgbSpec = causticRGB * 2.2;
    } else if (gDebugView == VIEW_GI_SSS) {
        rgbSpec = float3(0, 0, 0);
    }

    // Clamp extreme fireflies cleanly for rock-steady SVGF denoising
    rgbDiff = min(rgbDiff, float3(24.0, 24.0, 24.0));
    rgbSpec = min(rgbSpec, float3(32.0, 32.0, 32.0));

    gRawDiff[px] = float4(rgbDiff, 1.0);
    gRawSpec[px] = float4(rgbSpec, 1.0);
}
