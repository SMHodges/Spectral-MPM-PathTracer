#include "common.hlsli"

// Multi-Mip HDR Spectral Bloom (Karis-weighted threshold downsample + smooth tent upsample).
// gPush.u0 == 0: Prefilter & downsample (Diff + Spec -> Bloom mip 0 at half-res)
// gPush.u0 == 1: Downsample mip k-1 -> mip k
// gPush.u0 == 2: Additive tent upsample mip k+1 -> mip k
// gPush.u1 = dstW, gPush.u2 = dstH, gPush.f0 = threshold/intensity

Texture2D<float4> gSrcA      : register(t8);
Texture2D<float4> gSrcB      : register(t9);
Texture2D<float4> gAlbedoTex : register(t10);
RWTexture2D<float4> gDst     : register(u8);

float3 softThreshold(float3 c, float thresh) {
    float b = max(c.r, max(c.g, c.b));
    float knee = thresh * 0.5;
    float soft = clamp(b - thresh + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / max(4.0 * knee, 1e-4);
    float contrib = max(soft, b - thresh) / max(b, 1e-4);
    return c * max(contrib, 0.0);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint dstW = gPush.u1;
    uint dstH = gPush.u2;
    if (dtid.x >= dstW || dtid.y >= dstH) return;

    float2 invDst = 1.0 / float2(dstW, dstH);
    float2 uv = (float2(dtid.xy) + 0.5) * invDst;
    uint mode = gPush.u0;

    if (mode == 0) {
        // Karis-weighted 4-tap HDR prefilter combining re-modulated Diff*Albedo + Spec
        float2 d = invDst * 0.5;
        float2 uv0 = uv + float2(-d.x, -d.y);
        float2 uv1 = uv + float2( d.x, -d.y);
        float2 uv2 = uv + float2(-d.x,  d.y);
        float2 uv3 = uv + float2( d.x,  d.y);
        float3 s0 = gSrcA.SampleLevel(gLinearClamp, uv0, 0).rgb * gAlbedoTex.SampleLevel(gLinearClamp, uv0, 0).rgb + gSrcB.SampleLevel(gLinearClamp, uv0, 0).rgb;
        float3 s1 = gSrcA.SampleLevel(gLinearClamp, uv1, 0).rgb * gAlbedoTex.SampleLevel(gLinearClamp, uv1, 0).rgb + gSrcB.SampleLevel(gLinearClamp, uv1, 0).rgb;
        float3 s2 = gSrcA.SampleLevel(gLinearClamp, uv2, 0).rgb * gAlbedoTex.SampleLevel(gLinearClamp, uv2, 0).rgb + gSrcB.SampleLevel(gLinearClamp, uv2, 0).rgb;
        float3 s3 = gSrcA.SampleLevel(gLinearClamp, uv3, 0).rgb * gAlbedoTex.SampleLevel(gLinearClamp, uv3, 0).rgb + gSrcB.SampleLevel(gLinearClamp, uv3, 0).rgb;

        float thresh = gPush.f0;
        s0 = softThreshold(s0, thresh);
        s1 = softThreshold(s1, thresh);
        s2 = softThreshold(s2, thresh);
        s3 = softThreshold(s3, thresh);

        float w0 = 1.0 / (1.0 + max(s0.r, max(s0.g, s0.b)));
        float w1 = 1.0 / (1.0 + max(s1.r, max(s1.g, s1.b)));
        float w2 = 1.0 / (1.0 + max(s2.r, max(s2.g, s2.b)));
        float w3 = 1.0 / (1.0 + max(s3.r, max(s3.g, s3.b)));
        float3 avg = (s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3) / max(w0 + w1 + w2 + w3, 1e-4);
        gDst[dtid.xy] = float4(avg, 1.0);
        return;
    }

    if (mode == 1) {
        // 5-tap box downsample
        float2 d = invDst;
        float3 c = gSrcA.SampleLevel(gLinearClamp, uv, 0).rgb * 0.4;
        c += gSrcA.SampleLevel(gLinearClamp, uv + float2(-d.x, -d.y), 0).rgb * 0.15;
        c += gSrcA.SampleLevel(gLinearClamp, uv + float2( d.x, -d.y), 0).rgb * 0.15;
        c += gSrcA.SampleLevel(gLinearClamp, uv + float2(-d.x,  d.y), 0).rgb * 0.15;
        c += gSrcA.SampleLevel(gLinearClamp, uv + float2( d.x,  d.y), 0).rgb * 0.15;
        gDst[dtid.xy] = float4(c, 1.0);
        return;
    }

    // Mode 2: 9-tap tent upsample + additive blend with current mip
    float2 d = invDst * 1.25;
    float3 up = gSrcA.SampleLevel(gLinearClamp, uv, 0).rgb * 0.25;
    up += (gSrcA.SampleLevel(gLinearClamp, uv + float2(-d.x, 0), 0).rgb +
           gSrcA.SampleLevel(gLinearClamp, uv + float2( d.x, 0), 0).rgb +
           gSrcA.SampleLevel(gLinearClamp, uv + float2(0, -d.y), 0).rgb +
           gSrcA.SampleLevel(gLinearClamp, uv + float2(0,  d.y), 0).rgb) * 0.125;
    up += (gSrcA.SampleLevel(gLinearClamp, uv + float2(-d.x, -d.y), 0).rgb +
           gSrcA.SampleLevel(gLinearClamp, uv + float2( d.x, -d.y), 0).rgb +
           gSrcA.SampleLevel(gLinearClamp, uv + float2(-d.x,  d.y), 0).rgb +
           gSrcA.SampleLevel(gLinearClamp, uv + float2( d.x,  d.y), 0).rgb) * 0.0625;

    float3 cur = gDst[dtid.xy].rgb;
    gDst[dtid.xy] = float4(cur + up * 0.78, 1.0);
}
