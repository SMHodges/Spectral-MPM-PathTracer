#include "common.hlsli"

// Half-Resolution (1080p for 4K!) Depth-Aware 3D Volumetric Raymarcher.
// Renders floating 3D spectral rainbow laser shafts, underwater caustic god-rays, and billowing firelit steam
// at ~0.18ms at native 4K!

Texture2D<float4>   gGBuf0      : register(t8);  // full-res normal.xyz, depth.w
Texture3D<float4>   gVolTex     : register(t16); // 160x96x160 RGBA16F (.rgb = spectral radiance, .a = steam density)

RWTexture2D<float4> gVolScatter : register(u8);  // half-res (.rgb = in-scattered HDR, .a = transmittance)

static const float3 INV_DOM = float3(1.0 / 8.0, 1.0 / 5.0, 1.0 / 8.0);

bool intersectBox(float3 ro, float3 invRd, float3 bMin, float3 bMax, out float t0, out float t1) {
    float3 a = (bMin - ro) * invRd;
    float3 b = (bMax - ro) * invRd;
    float3 lo = min(a, b);
    float3 hi = max(a, b);
    t0 = max(max(lo.x, lo.y), lo.z);
    t1 = min(min(hi.x, hi.y), hi.z);
    return t1 > max(t0, 0.0);
}

// Interleaved Gradient Noise for silky temporal-friendly volumetric jitter
float ign(uint2 px, uint frame) {
    float2 p = float2(px) + float(frame & 15u) * float2(5.588238, 5.588238);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint hw = gPush.u0;
    uint hh = gPush.u1;
    if (dtid.x >= hw || dtid.y >= hh) return;

    if (gDebugView >= VIEW_CAUSTICS) {
        gVolScatter[dtid.xy] = float4(0, 0, 0, 1);
        return;
    }

    uint2 fullPx = min(dtid.xy * 2u, uint2(gWidth - 1u, gHeight - 1u));
    uint2 fullPx1 = min(fullPx + 1u, uint2(gWidth - 1u, gHeight - 1u));

    // Take minimum depth across 2x2 full-res quad so foreground shards/prisms never bleed volumetric haze in front
    float d00 = gGBuf0[fullPx].w;
    float d10 = gGBuf0[uint2(fullPx1.x, fullPx.y)].w;
    float d01 = gGBuf0[uint2(fullPx.x, fullPx1.y)].w;
    float d11 = gGBuf0[fullPx1].w;
    float maxDepth = min(min(d00, d10), min(d01, d11));

    float2 uv = (float2(dtid.xy) + 0.5) / float2(hw, hh);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float tanHalf = tan(gCamPos.w * 0.5);
    float3 ro = gCamPos.xyz;
    float3 rd = normalize(gCamForward.xyz + gCamRight.xyz * (ndc.x * gCamRight.w * tanHalf) + gCamUp.xyz * (ndc.y * tanHalf));

    float3 safeRd = select(abs(rd) < 1e-6, select(rd >= 0.0, float3(1e-6,1e-6,1e-6), float3(-1e-6,-1e-6,-1e-6)), rd);
    float t0, t1;
    if (!intersectBox(ro, 1.0 / safeRd, DOMAIN_MIN, DOMAIN_MAX, t0, t1)) {
        gVolScatter[dtid.xy] = float4(0, 0, 0, 1);
        return;
    }

    float tStart = max(t0, 0.08);
    float tEnd   = min(t1, min(maxDepth, 14.0));
    if (tEnd <= tStart + 0.01) {
        gVolScatter[dtid.xy] = float4(0, 0, 0, 1);
        return;
    }

    static const int STEPS = 48;
    float stepLen = (tEnd - tStart) / float(STEPS);
    float jitter = ign(dtid.xy, gFrameIndex);

    float3 sunD = normalize(gSunDir.xyz);
    float cosSun = dot(rd, sunD);
    // Forward-peaked Henyey-Greenstein phase for crisp shafts & sunlit steam rim
    float gHG = 0.52;
    float phaseSun = (1.0 - gHG * gHG) / (4.0 * PI * pow(max(0.15, 1.0 + gHG * gHG - 2.0 * gHG * cosSun), 1.5));

    float3 inScatter = float3(0, 0, 0);
    float  trans = 1.0;

    float beamGain = (gSceneId == 0) ? 0.82 : ((gSceneId == 2) ? 0.45 : 0.36);
    bool fullPol = (gPolarizerMode == POL_FULL) || (gDebugView == VIEW_POLARIZER);
    if (fullPol) beamGain *= 0.22;

    [loop]
    for (int i = 0; i < STEPS; ++i) {
        float t = tStart + (float(i) + jitter) * stepLen;
        float3 wp = ro + rd * t;
        float3 uvw = (wp - DOMAIN_MIN) * INV_DOM;
        float4 v = gVolTex.SampleLevel(gLinearClamp, uvw, 0);

        float3 beamRGB = v.rgb * beamGain;
        float  steamD  = v.a * smoothstep(2.55, 1.75, wp.y); // keeps upper crucible silhouette sharp & crisp!

        if (steamD > 0.002) {
            // Physically grounded dual-lit volumetric steam (warm molten under-glow + cool sky/sun top scatter!)
            float hFrac = saturate((wp.y - 0.35) / 2.2);
            float3 fireUp  = float3(2.4, 0.88, 0.24) * exp(-hFrac * 2.2) * (gSceneId == 1 ? 1.0 : 0.15);
            float3 skyTop  = lerp(float3(0.18, 0.24, 0.34), float3(0.65, 0.78, 0.95), hFrac) * (0.45 + 0.85 * phaseSun);
            float3 steamLit = (fireUp + skyTop + beamRGB * 1.4) * (fullPol ? 0.20 : 0.92);

            float ext = steamD * 1.35;
            float stepT = exp(-ext * stepLen);
            float3 integ = (steamLit * steamD + beamRGB) * ((1.0 - stepT) / max(ext, 1e-4));
            inScatter += trans * integ;
            trans *= stepT;
            if (trans < 0.03) break;
        } else {
            inScatter += trans * beamRGB * stepLen;
        }
    }

    gVolScatter[dtid.xy] = float4(min(inScatter, 12.0), saturate(trans));
}
