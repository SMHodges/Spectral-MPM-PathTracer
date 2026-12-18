#include "common.hlsli"

// SVGF Temporal Reprojection & Variance Moment Accumulation (motion vectors include live MPM brick velocity!).
// Reads current raw Diff/Spec + G-Buffer, reprojects previous history & moments with normal/depth/mat rejection.

Texture2D<float4> gRawDiff    : register(t8);
Texture2D<float4> gRawSpec    : register(t9);
Texture2D<float4> gGBuf0      : register(t10); // normal.xyz, depth.w
Texture2D<float4> gGBuf1      : register(t11); // motion.xy, rough.z, matId.w
Texture2D<float4> gPrevDiff   : register(t12); // prev filtered diff + historyLen.w
Texture2D<float4> gPrevSpec   : register(t13); // prev spec + specHistoryLen.w
Texture2D<float4> gPrevGBuf0  : register(t14);
Texture2D<float2> gPrevMom    : register(t15); // prev (meanLum, meanLum2)

RWTexture2D<float4> gOutDiff  : register(u8);  // accum diff + historyLen.w
RWTexture2D<float4> gOutSpec  : register(u9);  // accum spec + variance.w
RWTexture2D<float2> gOutMom   : register(u10); // updated (meanLum, meanLum2)

float lum(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gWidth || dtid.y >= gHeight) return;
    uint2 px = dtid.xy;

    float3 curDiff = gRawDiff[px].rgb;
    float3 curSpec = gRawSpec[px].rgb;
    float4 gb0 = gGBuf0[px];
    float4 gb1 = gGBuf1[px];

    float3 nCur = gb0.xyz;
    float  dCur = gb0.w;
    float2 uv = (float2(px) + 0.5) / float2(gWidth, gHeight);
    float2 prevUV = uv - gb1.xy;

    bool valid = (gResetAccum == 0u) && (gDebugView < VIEW_BRICKS_SDF) &&
                 all(prevUV >= 0.0) && all(prevUV < 1.0) && (dCur < 90.0);

    float3 histDiff = curDiff;
    float3 histSpec = curSpec;
    float2 histMom  = float2(lum(curDiff), lum(curDiff) * lum(curDiff));
    float  histLen  = 1.0;

    if (valid) {
        int2 pPx = clamp(int2(prevUV * float2(gWidth, gHeight)), int2(0, 0), int2(int(gWidth) - 1, int(gHeight) - 1));
        float4 pGb0 = gPrevGBuf0[pPx];
        float depthRel = abs(dCur - pGb0.w) / max(dCur, 0.1);
        float normDot  = dot(nCur, pGb0.xyz);

        float motionPx = length(gb1.xy * float2(gWidth, gHeight));
        float depthTol = (motionPx > 0.5) ? 0.055 : 0.08;

        if (depthRel < depthTol && normDot > 0.85) {
            float4 pd = gPrevDiff.SampleLevel(gLinearClamp, prevUV, 0);
            // Point fetch previous Spec whenever camera/surface moves -> eliminates bilinear TAA smear during orbit!
            float4 ps = (motionPx > 0.35) ? gPrevSpec[pPx] : gPrevSpec.SampleLevel(gLinearClamp, prevUV, 0);
            float2 pm = gPrevMom.SampleLevel(gLinearClamp, prevUV, 0);

            histLen = min(pd.w + 1.0, 32.0);
            // Tight 3x3 neighborhood clamp on Spec so reflections, refractions & moving caustics stay razor-sharp!
            float3 sMin = curSpec, sMax = curSpec;
            [unroll]
            for (int oy = -1; oy <= 1; ++oy) {
                [unroll]
                for (int ox = -1; ox <= 1; ++ox) {
                    int2 q = clamp(int2(px) + int2(ox, oy), int2(0, 0), int2(int(gWidth) - 1, int(gHeight) - 1));
                    float3 s = gRawSpec[q].rgb;
                    sMin = min(sMin, s);
                    sMax = max(sMax, s);
                }
            }
            float3 clampedSpec = clamp(ps.rgb, sMin * 0.88, sMax * 1.12 + 0.015);

            float alphaDiff = max(1.0 / histLen, 0.06);
            float baseSpecA = ((gFlags & 4u) != 0u) ? 0.12 : 0.42;
            float moveSpecA = lerp(baseSpecA, 0.88, saturate(motionPx * 0.28));
            float alphaSpec = max(1.0 / min(histLen, 8.0), moveSpecA);
            float alphaMom  = max(1.0 / histLen, 0.12);

            histDiff = lerp(pd.rgb, curDiff, alphaDiff);
            histSpec = lerp(clampedSpec, curSpec, alphaSpec);

            float l = lum(curDiff);
            histMom = lerp(pm, float2(l, l * l), alphaMom);
        }
    }

    float variance = max(0.0, histMom.y - histMom.x * histMom.x);
    // Boost spatial variance slightly on newly disoccluded pixels so à-trous cleans them immediately
    if (histLen < 4.0) {
        variance = max(variance, 0.25);
    }

    gOutDiff[px] = float4(histDiff, histLen);
    gOutSpec[px] = float4(histSpec, variance);
    gOutMom[px]  = histMom;
}
