#include "common.hlsli"

// Variance-Guided Edge-Stopping 5x5 A-Trous Wavelet Filter (SVGF).
// gPush.u0 = stepSize (1, 2, 4)
// gPush.u1 = filterSpec (1 on pass 0 only -> tiny edge-preserving polish without blurring caustics/refraction!)

Texture2D<float4> gInDiff  : register(t8);  // rgb + historyLen.w
Texture2D<float4> gInSpec  : register(t9);  // rgb + variance.w
Texture2D<float4> gGBuf0   : register(t10); // normal.xyz, depth.w
Texture2D<float4> gGBuf1   : register(t11); // motion.xy, rough.z, packedId.w

RWTexture2D<float4> gOutDiff : register(u8);
RWTexture2D<float4> gOutSpec : register(u9);

float lum(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gWidth || dtid.y >= gHeight) return;
    int2 px = int2(dtid.xy);

    float4 cDiff = gInDiff[px];
    float4 cSpec = gInSpec[px];

    // Bypass spatial blur on diagnostic views or sky background
    float4 gb0 = gGBuf0[px];
    if (gDebugView >= VIEW_BRICKS_SDF || gb0.w > 90.0) {
        gOutDiff[px] = cDiff;
        gOutSpec[px] = cSpec;
        return;
    }

    int stepSize = int(max(gPush.u0, 1u));
    bool doSpec  = (gPush.u1 != 0u);

    float3 n0 = gb0.xyz;
    float  d0 = gb0.w;
    float  id0 = gGBuf1[px].w;
    float  l0 = lum(cDiff.rgb);
    float  lSpec0 = lum(cSpec.rgb);
    float  var0 = cSpec.w;
    float  darkBoost = (l0 < 0.15) ? 0.26 : 0.14;
    float  sigmaL = max(sqrt(max(var0, 1e-4)) * 3.0, darkBoost);

    static const float kW[3] = { 1.0, 0.6667, 0.25 };

    float3 sumDiff = cDiff.rgb;
    float  wDiffSum = 1.0;

    float3 sumSpec = cSpec.rgb;
    float  wSpecSum = 1.0;

    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 q = px + int2(dx, dy) * stepSize;
            if (q.x < 0 || q.y < 0 || q.x >= int(gWidth) || q.y >= int(gHeight)) continue;

            float4 qGb0 = gGBuf0[q];
            if (qGb0.w > 90.0) continue;

            // Normal, depth, and material edge-stopping weights
            float wNorm = pow(max(0.0, dot(n0, qGb0.xyz)), 48.0);
            float dz = abs(d0 - qGb0.w) / max(d0 * 0.04 * float(stepSize), 0.02);
            float wDepth = exp(-dz * dz);
            float wMat = (abs(id0 - gGBuf1[q].w) < 0.5) ? 1.0 : 0.05;

            float kw = kW[abs(dx)] * kW[abs(dy)] * wNorm * wDepth * wMat;
            if (kw < 1e-5) continue;

            float3 qDiff = gInDiff[q].rgb;
            float dl = abs(l0 - lum(qDiff)) / sigmaL;
            float wd = kw * exp(-dl);
            sumDiff += qDiff * wd;
            wDiffSum += wd;

            // Tight edge-preserving filter on Spec (step 1) to smooth hero-wavelength chromatic noise on glass/gel
            // while keeping rainbow caustics & sharp silhouettes crystal-crisp!
            if (doSpec && abs(dx) <= 1 && abs(dy) <= 1) {
                float3 qSpec = gInSpec[q].rgb;
                uint uid = uint(round(id0)) & 127u;
                bool isRefrGlass = (uid == 8u || uid == 12u);
                float lumTol = isRefrGlass ? 0.65 : 0.20;
                float dls = abs(lSpec0 - lum(qSpec)) / max(lumTol * (lSpec0 + 0.18), 0.05);
                float ws = kw * exp(-dls * (isRefrGlass ? 1.2 : 2.5)) * (isRefrGlass ? 0.85 : 0.45);
                sumSpec += qSpec * ws;
                wSpecSum += ws;
            }
        }
    }

    gOutDiff[px] = float4(sumDiff / wDiffSum, cDiff.w);
    gOutSpec[px] = float4(doSpec ? (sumSpec / wSpecSum) : cSpec.rgb, var0 * 0.65);
}
