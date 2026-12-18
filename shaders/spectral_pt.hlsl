#include "scene_trace.hlsli"

// Real-Time 4K Hero-Wavelength (4-lambda) Spectral, Polarized (Stokes-Mueller) & Caustic Path Tracer
// Deterministic Primary Fresnel Split + Studio HDRI + 512x320x512 Liquid-Mirror/Crystal SDF
// + Adaptive Zero-Noise 1M Caustics + 3-Wavelength Sellmeier Dispersion + Airy Thin-Film + Magic-Lens.

StructuredBuffer<uint>   gBrickLUT     : register(t0);
StructuredBuffer<uint2>  gCoarseOcc    : register(t1);
StructuredBuffer<float4> gBrickOpt     : register(t3);
StructuredBuffer<int4>   gMassMom      : register(t4);
StructuredBuffer<uint4>  gEmissiveList : register(t5);
StructuredBuffer<uint>   gPhotonKeys   : register(t6);
StructuredBuffer<float4> gPhotonHist   : register(t7);
Texture3D<float>         gSdfTex       : register(t16);
Texture3D<float4>        gVolTex       : register(t17);

RWByteAddressBuffer        gCounters   : register(u0);
RWStructuredBuffer<uint4>  gResCurr    : register(u1);
RWStructuredBuffer<uint4>  gResPrev    : register(u2);

RWTexture2D<float4> gRawDiff : register(u8);
RWTexture2D<float4> gRawSpec : register(u9);
RWTexture2D<float4> gGBuf0   : register(u10);
RWTexture2D<float4> gGBuf1   : register(u11);

// -----------------------------------------------------------------------------
// Spectral, Studio HDRI & Polarization Helpers
// -----------------------------------------------------------------------------

void fresnelSP(float cosI, float eta, out float Rs, out float Rp) {
    float sinT2 = eta * eta * max(0.0, 1.0 - cosI * cosI);
    if (sinT2 >= 1.0) { Rs = 1.0; Rp = 1.0; return; }
    float cosT = sqrt(1.0 - sinT2);
    float rs = (eta * cosI - cosT) / max(eta * cosI + cosT, 1e-5);
    float rp = (cosI - eta * cosT) / max(cosI + eta * cosT, 1e-5);
    Rs = rs * rs;
    Rp = rp * rp;
}

float2 rotateStokes(float2 qu, float3 rd, float3 eRef, float3 eS) {
    float c = clamp(dot(eRef, eS), -1.0, 1.0);
    float s = dot(cross(eRef, eS), rd);
    float c2 = c * c - s * s;
    float s2 = 2.0 * s * c;
    return float2(c2 * qu.x + s2 * qu.y, -s2 * qu.x + c2 * qu.y);
}

float4 materialSigmaA(uint matId, float4 lambdas) {
    if (matId == MAT_GLASS) {
        // Ultra-clear museum optical flint crystal (luminous transparency, subtle crown tint)
        return float4(0.022, 0.022, 0.022, 0.022) + 0.095 * smoothstep(615.0, 755.0, lambdas);
    }
    if (matId == MAT_WATER) {
        // Crystal-clear tropical ocean water (real red absorption >555nm, luminous aquamarine clarity)
        return 0.032 + 1.38 * smoothstep(545.0, 690.0, lambdas) + 0.14 * smoothstep(495.0, 580.0, lambdas);
    }
    if (matId == MAT_ICE) {
        return 0.20 + 2.15 * smoothstep(520.0, 660.0, lambdas);
    }
    if (matId == MAT_GEL) {
        return 0.14 + 0.50 * smoothstep(505.0, 395.0, lambdas);
    }
    if (matId == MAT_SNOW) {
        return 0.09 + 0.16 * smoothstep(600.0, 760.0, lambdas);
    }
    return float4(3.2, 3.2, 3.2, 3.2);
}

float4 sampleSunSpectrum(float4 lambdas) {
    float4 s = 1.0 + 0.18 * exp(-0.5 * pow((lambdas - 560.0) / 110.0, 2.0));
    return s * gSunDir.w;
}

// Rich studio HDRI & sunlit sky dome (makes glass, water, metal, and obsidian gleam like cinema CGI!)
float3 sampleSkyRGB(float3 rd) {
    float h = saturate(rd.y * 0.5 + 0.5);
    float3 skyRgb;
    if (gSceneId == 2) {
        // Bright sunlit coastal sky dome with warm horizon glow & subtle sunlit cloud wisps
        float3 hor = float3(0.42, 0.58, 0.72);
        float3 zen = float3(0.14, 0.36, 0.74);
        skyRgb = lerp(hor, zen, pow(saturate(rd.y), 0.52));
        if (rd.y > 0.04) {
            float2 cuv = rd.xz / (rd.y + 0.22);
            float cl = sin(cuv.x * 1.4 + sin(cuv.y * 1.1)) * cos(cuv.y * 1.3 - cuv.x * 0.8);
            float cloud = smoothstep(0.28, 0.88, cl * 0.5 + 0.5) * smoothstep(0.04, 0.28, rd.y);
            skyRgb = lerp(skyRgb, float3(0.88, 0.92, 0.98), cloud * 0.35);
        }
    } else if (gSceneId == 1) {
        // Dark volcanic foundry dome with cool icy-blue skylight rim contrasting against warm molten glow
        skyRgb = lerp(float3(0.015, 0.014, 0.020), float3(0.055, 0.088, 0.145), pow(h, 0.75));
        float keyPanel = smoothstep(0.74, 0.90, dot(rd, normalize(float3(-0.55, 0.78, 0.28))));
        skyRgb += float3(0.55, 0.78, 1.15) * (keyPanel * 1.35);
    } else {
        // Dark optical laboratory with crisp narrow photographic strip softboxes (deep optical glass contrast!)
        skyRgb = lerp(float3(0.010, 0.012, 0.018), float3(0.032, 0.046, 0.075), pow(h, 0.72));
        float softA = smoothstep(0.91, 0.975, dot(rd, normalize(float3(-0.62, 0.65, 0.44))));
        float softB = smoothstep(0.92, 0.980, dot(rd, normalize(float3( 0.65, 0.62, 0.44))));
        float rimTop = smoothstep(0.92, 0.985, rd.y);
        skyRgb += float3(0.85, 0.95, 1.15) * (softA * 1.15)
                + float3(1.05, 0.95, 0.82) * (softB * 0.95)
                + float3(0.65, 0.75, 0.92) * (rimTop * 0.65);
    }

    float sunCos = dot(rd, normalize(gSunDir.xyz));
    if (sunCos > 0.9940) {
        skyRgb += float3(1.08, 1.00, 0.90) * (gSunDir.w * 9.0 * smoothstep(0.9940, 0.9990, sunCos));
    }
    return skyRgb;
}

float4 sampleSkySpectrum(float3 rd, float4 lambdas) {
    float3 skyRgb = sampleSkyRGB(rd);
    return float4(
        rgbToSpectrum(skyRgb, lambdas.x), rgbToSpectrum(skyRgb, lambdas.y),
        rgbToSpectrum(skyRgb, lambdas.z), rgbToSpectrum(skyRgb, lambdas.w)
    );
}

float3 labSurfaceAlbedo(HitInfo hit, out float roughness, out float metallic) {
    roughness = 0.42;
    metallic = 0.0;
    if (hit.kind == HIT_FLOOR) {
        if (gSceneId == 2) {
            float2 g = abs(frac(hit.pos.xz * 2.0) - 0.5);
            float groove = smoothstep(0.472, 0.495, max(g.x, g.y));
            float grain = 0.95 + 0.10 * sin(hit.pos.x * 19.0 + sin(hit.pos.z * 13.0));
            roughness = lerp(0.28, 0.65, groove);
            return lerp(float3(0.48, 0.45, 0.40) * grain, float3(0.20, 0.19, 0.17), groove);
        } else if (gSceneId == 1) {
            float2 g = abs(frac(hit.pos.xz * 1.5) - 0.5);
            float seam = smoothstep(0.472, 0.495, max(g.x, g.y));
            float tex = 0.92 + 0.16 * sin(hit.pos.x * 23.0 + cos(hit.pos.z * 17.0));
            roughness = lerp(0.36, 0.70, seam);
            return lerp(float3(0.10, 0.105, 0.118) * tex, float3(0.04, 0.04, 0.045), seam);
        } else {
            bool onRail = (abs(hit.pos.x) > 3.16 && abs(hit.pos.x) < 3.28 && abs(hit.pos.z) < 2.48) ||
                          (abs(hit.pos.z) > 2.36 && abs(hit.pos.z) < 2.48 && abs(hit.pos.x) < 3.28);
            if (onRail) {
                roughness = 0.20;
                metallic = 0.85;
                return float3(0.42, 0.45, 0.50);
            }
            float2 cell = frac(hit.pos.xz * 4.0) - 0.5;
            float hole = 1.0 - smoothstep(0.055, 0.095, length(cell));
            float2 grid = abs(frac(hit.pos.xz * 1.0) - 0.5);
            float lineM = smoothstep(0.486, 0.498, max(grid.x, grid.y));
            roughness = lerp(0.24, 0.72, max(hole, lineM));
            return lerp(float3(0.125, 0.135, 0.15), float3(0.045, 0.05, 0.06), max(hole * 0.75, lineM * 0.55));
        }
    }
    if (hit.kind == HIT_IMPACTOR) {
        roughness = 0.09;
        metallic = 0.96;
        return float3(0.94, 0.68, 0.34);
    }
    if (hit.kind == HIT_GOLD) {
        roughness = 0.03;
        metallic = 0.99;
        return float3(1.0, 0.78, 0.34);
    }
    if (hit.kind == HIT_CRUCIBLE) {
        roughness = 0.48;
        metallic = 0.28;
        float rib = 0.88 + 0.12 * sin(hit.pos.y * 42.0);
        return float3(0.085, 0.08, 0.078) * rib;
    }
    if (hit.kind == HIT_PADDLE) {
        roughness = 0.14;
        metallic = 0.10;
        return float3(0.75, 0.86, 0.92);
    }
    if (hit.kind == HIT_FRAME) {
        roughness = 0.20;
        metallic = 0.88;
        float fin = 0.88 + 0.12 * sin(hit.pos.x * 55.0 + hit.pos.y * 55.0);
        return float3(0.52, 0.56, 0.62) * fin;
    }
    if (hit.kind == HIT_WALL) {
        roughness = 0.76;
        if (gSceneId == 1) return float3(0.050, 0.054, 0.064);
        return (gSceneId == 2) ? float3(0.14, 0.17, 0.22) : float3(0.048, 0.054, 0.068);
    }
    return float3(0.5, 0.5, 0.5);
}

// Lookup CIE XYZ flux + sample hit count in the caustic photon spatial hash grid
float4 fetchPhotonCell4(int3 cell, uint n6) {
    uint key = photonCellKey(cell, n6);
    uint slot = photonHashSlot(key);
    [unroll]
    for (uint p = 0; p < 4; ++p) {
        uint ck = gPhotonKeys[slot];
        if (ck == key) return gPhotonHist[slot];
        if (ck == 0u) return float4(0, 0, 0, 0);
        slot = (slot + 1u) & PHOTON_HASH_MASK;
    }
    return float4(0, 0, 0, 0);
}

// Adaptive zero-grain caustic reconstruction: crisp 2x2 bilinear on bright focuses, wide smooth average on sparse fringes!
float3 lookupCausticsLinearRGB(float3 wp, float3 n) {
    uint n6 = quantizeNormal6(n);
    float3 gridP = wp / PHOTON_CELL_SIZE - 0.5;
    int3 base = int3(floor(gridP));
    float3 f = gridP - float3(base);

    float4 v = float4(0, 0, 0, 0);
    if (n6 == 2u || n6 == 3u) {
        int cy = int(floor(wp.y / PHOTON_CELL_SIZE));
        float4 c00 = fetchPhotonCell4(int3(base.x,     cy, base.z),     n6);
        float4 c10 = fetchPhotonCell4(int3(base.x + 1, cy, base.z),     n6);
        float4 c01 = fetchPhotonCell4(int3(base.x,     cy, base.z + 1), n6);
        float4 c11 = fetchPhotonCell4(int3(base.x + 1, cy, base.z + 1), n6);
        v = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.z);

        // Adaptive wider smoothing when sparse (< 6 hits/cell) -> eliminates rainbow confetti dots completely!
        if (v.w < 6.0 && dot(v.xyz, v.xyz) > 1e-6) {
            float4 wSum = v * 2.0
                + fetchPhotonCell4(int3(base.x - 1, cy, base.z),     n6)
                + fetchPhotonCell4(int3(base.x + 2, cy, base.z),     n6)
                + fetchPhotonCell4(int3(base.x,     cy, base.z - 1), n6)
                + fetchPhotonCell4(int3(base.x,     cy, base.z + 2), n6);
            float blend = saturate(1.0 - v.w / 6.0);
            v = lerp(v, wSum * (1.0 / 6.0), blend * 0.80);
        }
    } else if (n6 == 0u || n6 == 1u) {
        float4 c00 = fetchPhotonCell4(base + int3(0, 0, 0), n6);
        float4 c10 = fetchPhotonCell4(base + int3(0, 1, 0), n6);
        float4 c01 = fetchPhotonCell4(base + int3(0, 0, 1), n6);
        float4 c11 = fetchPhotonCell4(base + int3(0, 1, 1), n6);
        v = lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z);
    } else {
        float4 c00 = fetchPhotonCell4(base + int3(0, 0, 0), n6);
        float4 c10 = fetchPhotonCell4(base + int3(1, 0, 0), n6);
        float4 c01 = fetchPhotonCell4(base + int3(0, 1, 0), n6);
        float4 c11 = fetchPhotonCell4(base + int3(1, 1, 0), n6);
        v = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
    }

    float scale = (gSceneId == 2) ? 0.032 : 0.068;
    float3 rgb = max(xyzToLinearSRGB(v.xyz * scale), 0.0);

    // Gently desaturate isolated 1-photon outliers so dark outer studio tiles stay clean & velvety
    float satKeep = smoothstep(0.25, 2.2, v.w);
    float luma = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    return lerp(float3(luma, luma, luma) * 0.65, rgb, satKeep);
}

// Ultra-lean analytic studio environment probe for deterministic reflections & 3-wavelength Sellmeier dispersion!
float3 evalFastLabProbeRGB(float3 ro, float3 rd) {
    if (rd.y < -1e-4) {
        float tf = (0.14 - ro.y) / rd.y;
        if (tf > 0.01 && tf < 18.0) {
            float3 fp = ro + rd * tf;
            float2 grid = abs(frac(fp.xz) - 0.5);
            float lineM = smoothstep(0.47, 0.498, max(grid.x, grid.y));
            float3 baseAlb = (gSceneId == 2) ? lerp(float3(0.45, 0.42, 0.37), float3(0.19, 0.18, 0.16), lineM)
                           : (gSceneId == 1) ? lerp(float3(0.10, 0.10, 0.11), float3(0.04, 0.04, 0.05), lineM)
                                             : lerp(float3(0.13, 0.14, 0.16), float3(0.045, 0.05, 0.06), lineM);
            return baseAlb * (max(0.1, gSunDir.y) * gSunDir.w * 0.42 + 0.11);
        }
    }
    if (rd.y > 1e-4) {
        float tl = (4.35 - ro.y) / rd.y;
        if (tl > 0.01 && tl < 16.0) {
            float3 lp = ro + rd * tl;
            if (abs(lp.x) < 1.8 && abs(lp.z) < 1.2) return float3(3.4, 3.4, 3.5);
        }
    }
    return sampleSkyRGB(rd);
}

float evalFastLabProbe(float3 ro, float3 rd, float lambdaNm) {
    return rgbToSpectrum(evalFastLabProbeRGB(ro, rd), lambdaNm);
}

float shadowVisibility(float3 ro, float3 rd, float maxT, float3 activeMin, float3 activeMax) {
    float3 impV;
    float4 imp = getSceneImpactor(gSceneId, gSimTime, impV);
    if (imp.w > 0.0) {
        float3 oc = ro - imp.xyz;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - imp.w * imp.w;
        float disc = b * b - c;
        if (disc > 0.0 && (-b - sqrt(disc)) > 0.005) return 0.0;
    }
    return traceMPMShadow(ro, rd, maxT, activeMin, activeMax, gBrickLUT, gCoarseOcc, gSdfTex, gBrickOpt);
}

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

float3 sampleHG(float3 dir, float g, inout uint rng) {
    float u = rand01(rng);
    float cosTheta;
    if (abs(g) < 1e-3) cosTheta = 1.0 - 2.0 * u;
    else {
        float sq = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        cosTheta = (1.0 + g * g - sq * sq) / (2.0 * g);
    }
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = TWO_PI * rand01(rng);
    float3 t = normalize(cross(abs(dir.y) < 0.9 ? float3(0,1,0) : float3(1,0,0), dir));
    float3 b = cross(dir, t);
    return normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + dir * cosTheta);
}

float4 evalDirectLightCandidate(uint lightType, uint lightIdx, float3 wp, float3 n, float4 lambdas,
                                out float3 lDir, out float lDist, inout uint rng) {
    lDir = normalize(gSunDir.xyz);
    lDist = 20.0;

    if (lightType == 0u) {
        float ndl = max(0.0, dot(n, lDir));
        return (ndl > 0.0) ? (sampleSunSpectrum(lambdas) * ndl * 0.44) : 0.0;
    }
    if (lightType == 1u) {
        float3 lp = float3((rand01(rng) * 2.0 - 1.0) * 1.8, 4.34, (rand01(rng) * 2.0 - 1.0) * 1.2);
        float3 toL = lp - wp;
        float d2 = max(dot(toL, toL), 0.15);
        lDist = sqrt(d2);
        lDir = toL / lDist;
        float ndl = max(0.0, dot(n, lDir));
        float lCos = max(0.0, -lDir.y);
        return float4(1,1,1,1) * ((ndl * lCos * 8.64 / d2) * 0.16);
    }
    if (lightType == 2u) {
        float3 toL = gSpotPos.xyz - wp;
        float d2 = max(dot(toL, toL), 0.25);
        lDist = sqrt(d2);
        lDir = toL / lDist;
        float cone = dot(-lDir, normalize(gSpotDir.xyz));
        float spot = smoothstep(gSpotDir.w, min(0.999, gSpotDir.w + 0.12), cone);
        float ndl = max(0.0, dot(n, lDir));
        return float4(1,1,1,1) * (spot * ndl * gSpotPos.w * 0.35 / d2);
    }

    uint4 eb = gEmissiveList[lightIdx];
    uint3 bc = unpackBrickCoord(eb.x);
    float temp = asfloat(eb.y);
    float3 lp = DOMAIN_MIN + (float3(bc) * 4.0 + 2.0) * GRID_DX;
    float3 toL = lp - wp;
    // Soft finite-brick area falloff (+0.38) prevents 1/r^2 firefly spikes on nearby walls & floor!
    float distSq = dot(toL, toL);
    lDist = sqrt(max(distSq, 0.04));
    lDir = toL / lDist;
    float ndl = max(0.0, dot(n, lDir));
    if (ndl <= 0.0) return 0.0;
    float4 bb = float4(
        blackbodyRadiance(lambdas.x, temp), blackbodyRadiance(lambdas.y, temp),
        blackbodyRadiance(lambdas.z, temp), blackbodyRadiance(lambdas.w, temp)
    );
    return bb * (ndl * 0.0046 / (distSq + 0.38));
}

// 5-candidate ReSTIR DI with Temporal Reuse (kills Scene 2 emissive wall/floor fireflies!)
float4 computeReSTIRDirect(uint2 px, float3 wp, float3 n, float4 lambdas, float2 prevUV, uint emissiveCount,
                           float3 activeMin, float3 activeMax, inout uint rng) {
    uint  rType = 0u, rIdx = 0u, rM = 0u;
    float rWSum = 0.0, rPHat = 0.0;

    int numCand = (emissiveCount > 0u) ? 5 : 3;
    [loop]
    for (int c = 0; c < numCand; ++c) {
        uint lt = 0u, li = 0u;
        float invPdf = 1.0;
        if (c == 0)      { lt = 0u; invPdf = 1.0; }
        else if (c == 1) { lt = 1u; invPdf = 1.0; }
        else if (emissiveCount > 0u) {
            lt = 3u;
            li = pcgHash(rng++) % emissiveCount;
            invPdf = float(emissiveCount) * (1.0 / 3.0);
        } else if (gSceneId == 0) {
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

    if (gResetAccum == 0u && all(prevUV >= 0.0) && all(prevUV < 1.0)) {
        uint2 pPx = uint2(prevUV * float2(gWidth, gHeight));
        uint4 prevR = gResPrev[pPx.y * gWidth + pPx.x];
        uint prevM = min(prevR.w, 20u);
        if (prevM > 0u) {
            uint pt = prevR.x >> 24;
            uint pi = prevR.x & 0x00FFFFFFu;
            if (pt != 3u || pi < emissiveCount) {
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

    float finalW = (rPHat > 1e-6 && rM > 0u) ? clamp(rWSum / (rPHat * float(rM)), 0.0, 140.0) : 0.0;
    gResCurr[px.y * gWidth + px.x] = uint4((rType << 24) | (rIdx & 0x00FFFFFFu), asuint(finalW), asuint(rPHat), min(rM, 24u));

    if (finalW <= 1e-6) return 0.0;
    float3 lDir; float lDist;
    float4 rad = evalDirectLightCandidate(rType, rIdx, wp, n, lambdas, lDir, lDist, rng);
    float vis = shadowVisibility(wp + n * 0.008, lDir, lDist - 0.05, activeMin, activeMax);
    return rad * (vis * finalW);
}

// Exact D65 white-point normalized hero-wavelength CIE conversion:
// Uniform spectrum L=(1,1,1,1) maps to EXACT neutral white for ALL uWl -> ZERO spectral chroma grain!
float3 heroSpectralToRGB(float4 L, float4 lambdas) {
    float3 w0 = wavelengthToXYZ(lambdas.x);
    float3 w1 = wavelengthToXYZ(lambdas.y);
    float3 w2 = wavelengthToXYZ(lambdas.z);
    float3 w3 = wavelengthToXYZ(lambdas.w);
    float3 wSum = max(w0 + w1 + w2 + w3, 1e-4);
    static const float3 D65_XYZ = float3(0.95047, 1.00000, 1.08883) * 0.42;
    float3 xyz = (L.x * w0 + L.y * w1 + L.z * w2 + L.w * w3) * (D65_XYZ / wSum);
    return max(xyzToLinearSRGB(xyz), 0.0);
}

float4 evalPhotoelasticTransmission(uint matId, float stressInt, float theta, float4 lambdas) {
    float C = (matId == MAT_GEL) ? 0.148 : ((matId == MAT_GLASS) ? 0.072 : 0.025);
    float4 deltaPhi = (TWO_PI * 550.0 / lambdas) * (C * stressInt);
    float s2t = sin(2.0 * theta);
    float isoclinic = 0.38 + 0.62 * (s2t * s2t);
    float4 sHalf = sin(0.5 * deltaPhi);
    return isoclinic * (sHalf * sHalf);
}

float3 heatColor(float t) {
    t = saturate(t);
    return saturate(float3(
        smoothstep(0.25, 0.75, t) + 0.25 * smoothstep(0.85, 1.0, t),
        smoothstep(0.0, 0.45, t) * (1.0 - 0.65 * smoothstep(0.75, 1.0, t)),
        smoothstep(0.0, 0.25, t) * (1.0 - 0.35 * smoothstep(0.35, 0.75, t)) + 0.8 * smoothstep(0.85, 1.0, t)
    ));
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gWidth || dtid.y >= gHeight) return;
    uint2 px = dtid.xy;

    uint rng = pcgHash(px.x + px.y * 4096u + gFrameIndex * 747796405u + 1337u);
    uint emissiveCount = min(gCounters.Load(CNT_EMISSIVE_BRICKS), MAX_EMISSIVE_BRICKS);

    uint3 minB = gCounters.Load3(CNT_MIN_BRICK_X);
    uint3 maxB = gCounters.Load3(CNT_MAX_BRICK_X);
    float3 activeMin = DOMAIN_MIN + float3(minB) * (GRID_DX * 4.0);
    float3 activeMax = DOMAIN_MIN + float3(maxB + 1u) * (GRID_DX * 4.0);
    if (minB.x > maxB.x) { activeMin = float3(1,1,1); activeMax = float3(0,0,0); }

    float2 uv = (float2(px) + 0.5) / float2(gWidth, gHeight);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) + float2(gCamForward.w, gPrevCamPos.w);
    float tanHalf = tan(gCamPos.w * 0.5);
    float3 ro = gCamPos.xyz;
    float3 rd = normalize(gCamForward.xyz + gCamRight.xyz * (ndc.x * gCamRight.w * tanHalf) + gCamUp.xyz * (ndc.y * tanHalf));

    // Blue-noise IGN stratified hero wavelength (zero low-frequency chroma noise!)
    float uWl = frac(52.9829189 * frac(dot(float2(px) + float(gFrameIndex & 15u) * 5.588238, float2(0.06711056, 0.00583715))));
    float4 lambdas = 380.0 + frac(uWl + float4(0.0, 0.25, 0.50, 0.75)) * 400.0;

    bool inMagicLens = false;
    if (gPolarizerMode == POL_LENS && gDebugView == VIEW_FINAL) {
        float2 lDelta = (uv - gLensPos) * float2(gCamRight.w, 1.0);
        inMagicLens = (length(lDelta) < gLensRadius);
    }
    bool polarizerOn = (gPolarizerMode == POL_FULL) || (gDebugView == VIEW_POLARIZER) || inMagicLens;

    HitInfo hit;
    bool didHit = traceScene(ro, rd, 30.0, activeMin, activeMax, gBrickLUT, gCoarseOcc, gSdfTex, gBrickOpt, hit);

    if (px.x == gPush.u0 && px.y == gPush.u1) {
        if (didHit) gCounters.Store4(CNT_PICK_POS, asuint(float4(hit.pos, hit.t)));
        else        gCounters.Store4(CNT_PICK_POS, asuint(float4(0, 0, 0, 0)));
    }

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
        if (polarizerOn) sky *= 0.05;
        if (gDebugView == VIEW_CAUSTICS || gDebugView == VIEW_GI_SSS) sky = 0.0;
        gRawDiff[px] = float4(0, 0, 0, 1);
        gRawSpec[px] = float4(sky + toolGlow, 1);
        gGBuf0[px]   = float4(0, 0, 0, 100.0);
        gGBuf1[px]   = float4(0, 0, 0, inMagicLens ? 128.0 : 0.0);
        return;
    }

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

    float3 prevWorld = hit.pos - vel * gSimDtFrame;
    float4 prevClip = mul(float4(prevWorld, 1.0), gPrevViewProj);
    float2 prevUV = float2(-1, -1);
    float2 motion = float2(0, 0);
    if (prevClip.w > 1e-4) {
        float2 pNdc = prevClip.xy / prevClip.w;
        prevUV = float2(pNdc.x * 0.5 + 0.5, 0.5 - pNdc.y * 0.5);
        motion = uv - prevUV;
    }

    gGBuf0[px] = float4(hit.normal, hit.t);
    gGBuf1[px] = float4(motion, 0.3, float(hit.kind * 8u + hit.matId + (inMagicLens ? 128u : 0u)));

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
    // Main Hero-Wavelength Polarized Spectral Path Tracing Loop (up to 7 specular bounces!)
    // -------------------------------------------------------------------------
    float4 beta = float4(1, 1, 1, 1);
    float4 L_diff = float4(0, 0, 0, 0);
    float4 L_spec = float4(0, 0, 0, 0);
    float3 causticRGB = float3(0, 0, 0);
    float3 dispRGB    = float3(0, 0, 0);

    float2 stokesQU = polarizerOn ? float2(1.0, 0.0) : float2(0.0, 0.0);
    float3 ePol = normalize(cross(abs(rd.y) < 0.9 ? float3(0,1,0) : float3(1,0,0), rd));
    bool   isSpecChain = true;

    float3 curRo = ro;
    float3 curRd = rd;
    HitInfo curHit = hit;
    int diffBounces = 0;

    [loop]
    for (int bounce = 0; bounce < 6; ++bounce) {
        if (dot(beta, float4(1, 1, 1, 1)) < 0.05) break;
        if (bounce > 0) {
            if (!traceScene(curRo, curRd, 26.0, activeMin, activeMax, gBrickLUT, gCoarseOcc, gSdfTex, gBrickOpt, curHit)) {
                float4 skyL = sampleSkySpectrum(curRd, lambdas);
                if (polarizerOn) skyL *= 0.06;
                if (isSpecChain) L_spec += beta * skyL;
                else             L_diff += beta * skyL;
                break;
            }
        }

        if (curHit.kind == HIT_LIGHT) {
            float4 em = float4(3.2, 3.2, 3.2, 3.2);
            if (polarizerOn) em *= 0.10;
            if (isSpecChain) L_spec += beta * em;
            else             L_diff += beta * em;
            break;
        }

        if (curHit.kind == HIT_EMITTER) {
            float cosV = clamp(-dot(curRd, curHit.normal), 0.0, 1.0);
            float4 ar = evalThinFilmReflectance(cosV, 1.38, 118.0, lambdas);
            float4 em = (float4(11.0, 11.0, 11.0, 11.0) * pow(cosV, 0.5) + ar * 2.5);
            if (polarizerOn) em *= 0.18;
            if (isSpecChain) L_spec += beta * em;
            else             L_diff += min(beta * em, 4.0);
            break;
        }

        if (curHit.kind == HIT_MIRROR) {
            float cosV = clamp(-dot(curRd, curHit.normal), 0.0, 1.0);
            float4 arTint = lerp(float4(1,1,1,1), 0.92 + 0.14 * evalThinFilmReflectance(cosV, 1.38, 112.0, lambdas), 0.25);
            curRo = curHit.pos + curHit.normal * 0.004;
            curRd = reflect(curRd, curHit.normal);
            beta *= 0.94 * arTint;
            continue;
        }

        if (curHit.kind == HIT_IMPACTOR || curHit.kind == HIT_FRAME || curHit.kind == HIT_GOLD || curHit.kind == HIT_PADDLE) {
            float rough, met;
            float3 alb = labSurfaceAlbedo(curHit, rough, met);
            float4 specAlb = float4(
                rgbToSpectrum(alb, lambdas.x), rgbToSpectrum(alb, lambdas.y),
                rgbToSpectrum(alb, lambdas.z), rgbToSpectrum(alb, lambdas.w)
            );
            float3 n = curHit.normal;
            float cosV = clamp(-dot(curRd, n), 0.0, 1.0);

            float3 hVec = normalize(normalize(gSunDir.xyz) - curRd);
            float specPow = (curHit.kind == HIT_GOLD) ? 200.0 : ((curHit.kind == HIT_IMPACTOR) ? 110.0 : 52.0);
            float specPk = pow(max(0.0, dot(n, hVec)), specPow);
            float4 hiL = beta * specAlb * sampleSunSpectrum(lambdas) * (specPk * (polarizerOn ? 0.12 : 0.72));
            if (isSpecChain) L_spec += hiL;
            else             L_diff += min(hiL, 4.0);

            if (curHit.kind == HIT_FRAME && gSceneId == 0 && !polarizerOn) {
                float4 ar = evalThinFilmReflectance(cosV, 1.38, 122.0, lambdas);
                specAlb = lerp(specAlb, specAlb * (0.85 + 0.45 * ar), 0.35);
            }

            curRo = curHit.pos + n * 0.005;
            curRd = normalize(reflect(curRd, n) + float3(rand01(rng)-0.5, rand01(rng)-0.5, rand01(rng)-0.5) * rough * 0.16);
            beta *= specAlb * ((curHit.kind == HIT_GOLD) ? 0.95 : 0.86);
            continue;
        }

        if (curHit.kind == HIT_CRUCIBLE) {
            if (curHit.temp > 1000.0) {
                float4 bb = float4(
                    blackbodyRadiance(lambdas.x, curHit.temp), blackbodyRadiance(lambdas.y, curHit.temp),
                    blackbodyRadiance(lambdas.z, curHit.temp), blackbodyRadiance(lambdas.w, curHit.temp)
                );
                if (isSpecChain) L_spec += beta * bb * 0.36;
                else             L_diff += min(beta * bb * 0.36, 4.0);
                break;
            }
        }

        // --- LIVE SPARSE MPM CONTINUUM MATERIALS ---
        if (curHit.kind == HIT_MPM) {
            uint mId = curHit.matId;

            if (mId == MAT_MOLTEN) {
                float coolFrac = smoothstep(1450.0, 1020.0, curHit.temp);
                float3 pNoise = curHit.pos * 10.5;
                float vein = sin(pNoise.x + 1.4 * sin(pNoise.y * 1.3 + pNoise.z)) * cos(pNoise.z * 1.2 + 1.1 * sin(pNoise.x * 1.3));
                float crustMask = smoothstep(0.05, 0.68, vein * 0.5 + 0.45) * coolFrac;
                float effTemp = curHit.temp + 120.0 - 520.0 * crustMask;
                float4 bb = float4(
                    blackbodyRadiance(lambdas.x, effTemp), blackbodyRadiance(lambdas.y, effTemp),
                    blackbodyRadiance(lambdas.z, effTemp), blackbodyRadiance(lambdas.w, effTemp)
                );
                if (isSpecChain) L_spec += beta * bb * 0.25;
                else             L_diff += min(beta * bb * 0.25, 4.0);

                float3 n = curHit.normal;
                if (dot(n, curRd) > 0.0) n = -n;
                float cosI = clamp(-dot(curRd, n), 0.0, 1.0);
                float Rs, Rp;
                fresnelSP(cosI, 1.0 / 1.60, Rs, Rp);
                float F = 0.5 * (Rs + Rp);

                float filmThick = 340.0 + 180.0 * sin(curHit.pos.x * 9.0 + curHit.pos.z * 8.0 + curHit.pos.y * 6.0);
                float4 thinFilm = evalThinFilmReflectance(cosI, 1.52, filmThick, lambdas);
                float3 reflRGB = evalFastLabProbeRGB(curHit.pos + n * 0.005, reflect(curRd, n));
                float4 reflS = float4(rgbToSpectrum(reflRGB, lambdas.x), rgbToSpectrum(reflRGB, lambdas.y),
                                      rgbToSpectrum(reflRGB, lambdas.z), rgbToSpectrum(reflRGB, lambdas.w));
                float4 tint = lerp(float4(1,1,1,1), 0.50 + 0.85 * thinFilm, crustMask * 0.78);
                float4 rOut = beta * reflS * tint * (F * (0.55 + 0.45 * crustMask));
                if (isSpecChain) L_spec += rOut;
                else             L_diff += min(rOut, 3.0);
                break;
            }

            if (mId == MAT_SNOW) {
                isSpecChain = false;
                float3 n = curHit.normal;
                if (dot(n, curRd) > 0.0) n = -n;

                if (bounce == 0) {
                    causticRGB += lookupCausticsLinearRGB(curHit.pos, n) * (polarizerOn ? 0.04 : 0.45);
                }

                // Sub-millimeter fine powdery snow sparkle (pinpoint micro-crystals, zero square polka-dots!)
                if (bounce == 0 && !polarizerOn) {
                    uint3 cellHash = uint3(floor(curHit.pos * 380.0 + 4096.0));
                    uint hSnow = pcgHash(cellHash.x ^ pcgHash(cellHash.y ^ pcgHash(cellHash.z)));
                    if ((hSnow & 1023u) < 4u) {
                        float3 glintN = normalize(n + float3(float((hSnow>>10)&31u)-15.5, float((hSnow>>15)&31u)-15.5, float((hSnow>>20)&31u)-15.5) * 0.015);
                        float gSpec = pow(max(0.0, dot(glintN, normalize(normalize(gSunDir.xyz) - curRd))), 180.0);
                        L_spec += beta * sampleSunSpectrum(lambdas) * (gSpec * 0.42);
                    }
                }

                float3 sPos = curHit.pos - n * 0.012;
                float3 sDir = sampleCosineHemisphere(-n, rng);
                float4 sBeta = beta;
                float4 sigmaA = materialSigmaA(MAT_SNOW, lambdas);
                float4 sssAcc = 0.0;
                float ndlTop = max(0.08, dot(n, normalize(gSunDir.xyz)) * 0.5 + 0.5);

                [unroll]
                for (int step = 0; step < 3; ++step) {
                    float freePath = -log(max(rand01(rng), 1e-4)) / 14.0;
                    sPos += sDir * min(freePath, 0.14);
                    sBeta *= exp(-sigmaA * freePath) * 0.86;

                    float dToSurf = max(0.0, -sampleSDF(sPos, gSdfTex));
                    float trans = exp(-dToSurf * 5.6);
                    sssAcc += sBeta * sampleSunSpectrum(lambdas) * (trans * ndlTop * 0.085);

                    if (emissiveCount > 0u) {
                        uint eIdx = pcgHash(rng++) % emissiveCount;
                        float3 lDir; float lDist;
                        float4 mRad = evalDirectLightCandidate(3u, eIdx, sPos, n, lambdas, lDir, lDist, rng);
                        sssAcc += sBeta * mRad * min(float(emissiveCount), 80.0) * (0.050 * exp(-dToSurf * 4.5));
                    }
                    if (sampleSDF(sPos, gSdfTex) > 0.0) break;
                    sDir = sampleHG(sDir, 0.35, rng);
                }

                sssAcc += beta * sampleSkySpectrum(n, lambdas) * 0.34;
                L_diff += sssAcc * (polarizerOn ? 0.05 : 1.0);
                break;
            }

            // --- REFRACTIVE / DISPERSIVE / POLARIZED DIELECTRICS (GLASS, WATER, ICE, PHOTOELASTIC GEL) ---
            float3 n = curHit.normal;
            if (dot(n, curRd) > 0.0) n = -n;

            // Smooth cellular breaking-wave white foam ONLY on fast aerated plunging surf crests!
            if (mId == MAT_WATER && bounce == 0 && !polarizerOn && gSceneId == 2) {
                float spd = length(vel);
                float f1 = sin(curHit.pos.x * 24.0 + sin(curHit.pos.z * 21.0)) * cos(curHit.pos.z * 26.0 - curHit.pos.y * 18.0);
                float f2 = sin(curHit.pos.x * 47.0 - curHit.pos.z * 39.0);
                float foamTex = saturate(0.50 + 0.35 * f1 + 0.20 * f2);
                float crestFoam = smoothstep(1.65, 2.75, spd) * smoothstep(0.76, 1.25, curHit.pos.y) * smoothstep(0.32, 0.85, foamTex);
                if (crestFoam > 0.06) {
                    float ndl = max(0.30, dot(n, normalize(gSunDir.xyz)) * 0.65 + 0.35);
                    float4 foamL = sampleSunSpectrum(lambdas) * (ndl * 0.24) + sampleSkySpectrum(n, lambdas) * 0.62;
                    L_spec += beta * foamL * (crestFoam * 0.78);
                    beta *= (1.0 - crestFoam * 0.68);
                }
            }

            // Deterministic crystal cleavage facets ONLY on actually fractured glass/ice (intact prism stays Leica-flat!)
            if ((mId == MAT_GLASS || mId == MAT_ICE) && curHit.damage > 0.45) {
                float3 pF = curHit.pos * 24.0;
                float3 facet = float3(sin(pF.x + pF.y), cos(pF.y - pF.z), sin(pF.z + pF.x));
                float amt = (mId == MAT_ICE ? 0.036 : 0.014) * saturate((curHit.damage - 0.45) * 2.0);
                n = normalize(n + facet * amt);
            }

            float nMean = materialIOR(mId, 545.0);
            float eta = 1.0 / nMean;
            float cosI = clamp(-dot(curRd, n), 0.0, 1.0);

            float Rs, Rp;
            fresnelSP(cosI, eta, Rs, Rp);
            float R_unpol = 0.5 * (Rs + Rp);
            float D_pol   = 0.5 * (Rs - Rp);

            float3 eS = cross(curRd, n);
            float eSLen = length(eS);
            eS = (eSLen > 1e-5) ? (eS / eSLen) : ePol;
            float2 quLocal = rotateStokes(stokesQU, curRd, ePol, eS);

            float F_pol = clamp(R_unpol + D_pol * quLocal.x, 0.02, 0.98);
            if (polarizerOn && (mId == MAT_GEL || mId == MAT_GLASS)) F_pol *= 0.14;

            // Iridescent thin-film tempered sheen on freshly quenched hot glass (Scene 2!)
            float4 quenchFilm = float4(1,1,1,1);
            if (!polarizerOn && mId == MAT_GLASS && curHit.temp > 340.0) {
                float qMask = saturate((curHit.temp - 340.0) / 380.0);
                float ft = 360.0 + 160.0 * sin(curHit.pos.x * 10.0 + curHit.pos.z * 9.0);
                quenchFilm = lerp(float4(1,1,1,1), 0.70 + 0.65 * evalThinFilmReflectance(cosI, 1.48, ft, lambdas), qMask * 0.75);
            }

            // Crisp specular sun highlight on smooth dielectrics
            if (!polarizerOn) {
                float3 sunD = normalize(gSunDir.xyz);
                float3 hVec = normalize(sunD - curRd);
                float ndh = max(0.0, dot(n, hVec));
                float glint = pow(ndh, (mId == MAT_WATER) ? 320.0 : 240.0);
                if (glint > 1e-4) {
                    float4 sunGlint = beta * sampleSunSpectrum(lambdas) * (glint * F_pol * 2.4);
                    if (isSpecChain) L_spec += sunGlint;
                    else             L_diff += min(sunGlint, 3.0);
                }
            }

            // DETERMINISTIC FRESNEL SPLIT ON PRIMARY HIT (bounce == 0)
            float3 reflDir = reflect(curRd, n);
            if (bounce == 0) {
                float3 envReflRGB = evalFastLabProbeRGB(curHit.pos + n * 0.005, reflDir);
                if (polarizerOn) envReflRGB *= 0.10;
                float4 envReflS = float4(
                    rgbToSpectrum(envReflRGB, lambdas.x), rgbToSpectrum(envReflRGB, lambdas.y),
                    rgbToSpectrum(envReflRGB, lambdas.z), rgbToSpectrum(envReflRGB, lambdas.w)
                );
                L_spec += beta * envReflS * quenchFilm * F_pol;
                beta *= (1.0 - F_pol);
                float tS = 1.0 - Rs, tP = 1.0 - Rp;
                float T_unpol = 0.5 * (tS + tP);
                float T_diff  = 0.5 * (tS - tP);
                float newI = max(T_unpol + T_diff * quLocal.x, 1e-4);
                stokesQU = float2((T_diff + T_unpol * quLocal.x) / newI, (sqrt(max(tS * tP, 0.0)) * quLocal.y) / newI);
                ePol = eS;
            } else if (!isSpecChain) {
                // Indirect floor/wall bounce hitting MPM glass/water: evaluate clean smooth reflection & stop (ZERO floor static!)
                float3 envR = evalFastLabProbeRGB(curHit.pos + n * 0.005, reflDir);
                float4 envS = float4(rgbToSpectrum(envR, lambdas.x), rgbToSpectrum(envR, lambdas.y),
                                     rgbToSpectrum(envR, lambdas.z), rgbToSpectrum(envR, lambdas.w));
                L_diff += min(beta * envS * (0.35 + 0.65 * F_pol), 2.5);
                break;
            } else if (rand01(rng) < F_pol) {
                curRo = curHit.pos + n * 0.004;
                curRd = reflDir;
                beta *= quenchFilm;
                continue;
            }

            float3 refrIn = refract(curRd, n, eta);
            if (dot(refrIn, refrIn) < 0.01) {
                curRo = curHit.pos + n * 0.004;
                curRd = reflDir;
                continue;
            }

            bool needOpt = (mId == MAT_GEL || mId == MAT_GLASS || mId == MAT_ICE);
            InteriorIntegral inside = marchMPMInterior(curHit.pos - n * 0.003, refrIn, 7.6, needOpt, gBrickLUT, gSdfTex, gBrickOpt);
            float4 sigmaA = materialSigmaA(mId, lambdas);
            float4 trans = exp(-sigmaA * inside.dist);

            // Snell-refracted 3D volumetric underwater caustic god-rays (Scene 3)
            if (gSceneId == 2 && mId == MAT_WATER && bounce == 0 && !polarizerOn) {
                float marchLen = min(inside.dist, 2.2);
                if (marchLen > 0.05) {
                    float3 uwVol = float3(0, 0, 0);
                    float ds = marchLen * 0.25;
                    [unroll]
                    for (int k = 0; k < 4; ++k) {
                        float tS = (float(k) + rand01(rng)) * ds;
                        float3 wpS = curHit.pos + refrIn * tS;
                        float3 uvwS = (wpS - DOMAIN_MIN) * INV_DOMAIN_SIZE;
                        uwVol += gVolTex.SampleLevel(gLinearClamp, uvwS, 0).rgb * ds;
                    }
                    dispRGB += uwVol * float3(0.45, 0.94, 1.08) * 0.72;
                }
            }

            // Subtle internal brittle fracture crack glints (keeps shattered glass crystal-clear instead of white foil!)
            if (inside.damageInt > 0.04 && (mId == MAT_GLASS || mId == MAT_ICE)) {
                float crackGlow = saturate(inside.damageInt * 0.85);
                float4 coolTint = 0.88 + 0.28 * smoothstep(580.0, 440.0, lambdas);
                float4 crackLight = (sampleSunSpectrum(lambdas) * 0.035 + 0.045) * coolTint * crackGlow;
                if (polarizerOn) crackLight *= 0.10;
                L_spec += beta * crackLight * (mId == MAT_ICE ? 0.24 : 0.065);
                trans *= (1.0 - crackGlow * 0.06);
            }

            // Glacial Ice cyan-blue SSS
            if (mId == MAT_ICE) {
                float4 iceScatter = (1.0 - exp(-inside.dist * 1.7)) * exp(-sigmaA * inside.dist * 0.55);
                float4 sssIce = beta * iceScatter * (sampleSunSpectrum(lambdas) * 0.11 + 0.09);
                if (emissiveCount > 0u) {
                    uint eIdx = pcgHash(rng++) % emissiveCount;
                    float3 lDir; float lDist;
                    float4 mRad = evalDirectLightCandidate(3u, eIdx, curHit.pos, n, lambdas, lDir, lDist, rng);
                    sssIce += beta * iceScatter * mRad * min(float(emissiveCount), 80.0) * 0.075;
                }
                L_diff += sssIce * (polarizerOn ? 0.08 : 1.0);
            }

            // Luminous backlit aquamarine glow inside curling ocean wave lip (Scene 3)
            if (mId == MAT_WATER && !polarizerOn && gSceneId == 2) {
                float sunBack = pow(max(0.0, dot(curRd, -normalize(gSunDir.xyz))), 1.8);
                float crestMask = smoothstep(0.55, 1.25, curHit.pos.y);
                float4 aquaGlow = exp(-sigmaA * min(inside.dist, 1.1)) * sampleSunSpectrum(lambdas) * ((0.045 + 0.18 * sunBack) * crestMask);
                L_spec += beta * aquaGlow;
            }

            // Live Crossed-Polarizer Photoelastic Stress Birefringence!
            if (polarizerOn && (mId == MAT_GEL || mId == MAT_GLASS)) {
                float4 polTrans = evalPhotoelasticTransmission(mId, inside.stressInt, inside.avgTheta, lambdas);
                L_spec += beta * trans * polTrans * 2.15;
                break;
            }

            if (!polarizerOn && mId == MAT_GEL && inside.stressInt > 0.35) {
                float4 polHint = evalPhotoelasticTransmission(mId, inside.stressInt, inside.avgTheta, lambdas);
                L_spec += beta * trans * polHint * 0.24;
            }

            beta *= trans;

            // Direct submerged floor hit (Scene 3 Wave Tank & Scene 2 Meltwater Pool)
            if (!inside.exited || (inside.exitPos.y <= 0.175 && refrIn.y < -0.02)) {
                if (refrIn.y < -1e-4) {
                    float tf = (0.14 - curHit.pos.y) / refrIn.y;
                    if (tf > 0.0 && tf < inside.dist + 0.55) {
                        float3 fp = curHit.pos + refrIn * tf;
                        HitInfo fHit;
                        fHit.kind = HIT_FLOOR; fHit.pos = fp; fHit.normal = float3(0,1,0); fHit.t = tf;
                        fHit.matId = 0; fHit.temp = 295; fHit.sigDiff = 0; fHit.theta = 0; fHit.damage = 0;
                        float rDummy, mDummy;
                        float3 alb = labSurfaceAlbedo(fHit, rDummy, mDummy);
                        float4 albS = float4(rgbToSpectrum(alb, lambdas.x), rgbToSpectrum(alb, lambdas.y),
                                             rgbToSpectrum(alb, lambdas.z), rgbToSpectrum(alb, lambdas.w));
                        float4 dirL = sampleSunSpectrum(lambdas) * (max(0.0, gSunDir.y) * 0.20) + 0.09;
                        L_spec += beta * albS * dirL;
                        float3 cRGB = lookupCausticsLinearRGB(fp, float3(0,1,0)) * alb;
                        float avgTrans = dot(beta, float4(0.25, 0.25, 0.25, 0.25));
                        causticRGB += cRGB * avgTrans * 1.75;
                        break;
                    }
                }
                L_spec += beta * sampleSkySpectrum(normalize(refrIn + float3(0, 0.45, 0)), lambdas) * 0.78;
                break;
            }

            float3 nOut = inside.exitNormal;
            if (dot(nOut, refrIn) < 0.0) nOut = -nOut;

            // Real 3-Wavelength Sellmeier Chromatic Dispersion on primary glass/gel prism & shard exits!
            if (bounce == 0 && !polarizerOn && (mId == MAT_GLASS || mId == MAT_GEL)) {
                float nR = materialIOR(mId, 640.0);
                float nG = nMean;
                float nB = materialIOR(mId, 455.0);
                float3 rdR = refract(refrIn, -nOut, nR);
                float3 rdG = refract(refrIn, -nOut, nG);
                float3 rdB = refract(refrIn, -nOut, nB);
                if (dot(rdG, rdG) > 0.01) {
                    rdG = normalize(rdG);
                    float3 pOut = inside.exitPos + nOut * 0.005;
                    float3 rDirR = (dot(rdR, rdR) > 0.01) ? normalize(rdR) : reflect(refrIn, -nOut);
                    float3 rDirB = (dot(rdB, rdB) > 0.01) ? normalize(rdB) : reflect(refrIn, -nOut);
                    if (dot(rDirR, rdG) < 0.99990 || dot(rDirB, rdG) < 0.99990) {
                        float vR = evalFastLabProbe(pOut, rDirR, 640.0);
                        float vG = evalFastLabProbe(pOut, rdG,   545.0);
                        float vB = evalFastLabProbe(pOut, rDirB, 455.0);
                        float3 dispDelta = clamp(float3(vR - vG, 0.0, vB - vG), 0.0, 1.4);
                        float avgT = dot(beta, float4(0.25, 0.25, 0.25, 0.25));
                        dispRGB += dispDelta * (avgT * 0.85);
                    }
                }
            }

            float3 refrOut = refract(refrIn, -nOut, nMean);
            if (dot(refrOut, refrOut) < 0.01) {
                curRo = inside.exitPos - nOut * 0.004;
                curRd = reflect(refrIn, -nOut);
                continue;
            }
            curRo = inside.exitPos + nOut * 0.004;
            curRd = normalize(refrOut);
            continue;
        }

        // --- DIFFUSE / ROUGH LAB SURFACES ---
        float rough, met;
        float3 alb = labSurfaceAlbedo(curHit, rough, met);
        float4 albSpec = float4(
            rgbToSpectrum(alb, lambdas.x), rgbToSpectrum(alb, lambdas.y),
            rgbToSpectrum(alb, lambdas.z), rgbToSpectrum(alb, lambdas.w)
        );

        float3 cHit = lookupCausticsLinearRGB(curHit.pos, curHit.normal) * alb;
        float avgBeta = dot(beta, float4(0.25, 0.25, 0.25, 0.25));
        causticRGB += cHit * avgBeta * (polarizerOn ? 0.20 : 1.65);

        float4 directL = 0.0;
        if (bounce == 0) {
            directL = computeReSTIRDirect(px, curHit.pos, curHit.normal, lambdas, prevUV, emissiveCount, activeMin, activeMax, rng);
        } else {
            float3 lDir; float lDist;
            directL = evalDirectLightCandidate(0u, 0u, curHit.pos, curHit.normal, lambdas, lDir, lDist, rng);
            directL *= shadowVisibility(curHit.pos + curHit.normal * 0.008, lDir, lDist, activeMin, activeMax);
            if (emissiveCount > 0u) {
                uint eIdx = pcgHash(rng++) % emissiveCount;
                float4 mRad = evalDirectLightCandidate(3u, eIdx, curHit.pos, curHit.normal, lambdas, lDir, lDist, rng);
                directL += min(mRad * min(float(emissiveCount), 80.0) * 0.042, 2.2);
            }
        }

        if (polarizerOn) directL *= 0.10;
        if (isSpecChain && bounce > 0) L_spec += beta * albSpec * directL;
        else                           L_diff += beta * albSpec * directL;

        diffBounces++;
        if (diffBounces >= 2) break;
        isSpecChain = false;

        float3 n = curHit.normal;
        float cosV = clamp(-dot(curRd, n), 0.0, 1.0);
        float fres = 0.04 + 0.96 * pow(1.0 - cosV, 5.0);

        // Deterministic glossy floor specular highlight (zero 1-spp coin-flip floor static!)
        if (bounce == 0 && !polarizerOn && rough < 0.45) {
            float3 hVec = normalize(normalize(gSunDir.xyz) - curRd);
            float gPow = lerp(85.0, 16.0, rough);
            float gSpec = pow(max(0.0, dot(n, hVec)), gPow);
            L_spec += beta * sampleSunSpectrum(lambdas) * (gSpec * fres * (1.0 - rough) * 0.65);

            // Subtle smooth glossy reflection of overhead softbox/sky on dark anodized table
            float3 rEnv = evalFastLabProbeRGB(curHit.pos + n * 0.005, reflect(curRd, n));
            float4 rEnvS = float4(rgbToSpectrum(rEnv, lambdas.x), rgbToSpectrum(rEnv, lambdas.y),
                                  rgbToSpectrum(rEnv, lambdas.z), rgbToSpectrum(rEnv, lambdas.w));
            L_diff += beta * rEnvS * (fres * (1.0 - rough) * 0.42);
        }

        // Clean diffuse hemisphere bounce routed strictly to SVGF-denoised L_diff!
        beta *= albSpec * (1.0 - fres * (1.0 - rough) * 0.5);
        curRd = sampleCosineHemisphere(n, rng);
        curRo = curHit.pos + n * 0.006;
    }

    float3 rgbDiff = heroSpectralToRGB(L_diff, lambdas);
    float3 rgbSpec = heroSpectralToRGB(L_spec, lambdas) + causticRGB + dispRGB + toolGlow;

    if (gDebugView == VIEW_CAUSTICS) {
        rgbDiff = float3(0, 0, 0);
        rgbSpec = causticRGB * 2.0;
    } else if (gDebugView == VIEW_GI_SSS) {
        rgbSpec = float3(0, 0, 0);
    }

    gRawDiff[px] = float4(min(rgbDiff, 16.0), 1.0);
    gRawSpec[px] = float4(min(rgbSpec, 32.0), 1.0);
}
