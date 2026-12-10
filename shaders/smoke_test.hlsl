#include "common.hlsli"

// Phase 1 dual-backend smoke test shader:
// Exercises push constants, uniform buffer, RWByteAddressBuffer InterlockedAdd, and RWTexture2D.
RWByteAddressBuffer gCounters : register(u0);
RWTexture2D<float4> gOutTex   : register(u8);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gWidth || dtid.y >= gHeight) return;

    float2 uv = (float2(dtid.xy) + 0.5) / float2(gWidth, gHeight);

    // Visualize continuous visible spectrum 380-780 nm across X + animated interference wave
    float lambda = lerp(380.0, 780.0, uv.x);
    float3 xyz = wavelengthToXYZ(lambda);
    float3 rgb = max(xyzToLinearSRGB(xyz), 0.0);

    float wave = 0.5 + 0.5 * sin(uv.x * 24.0 + uv.y * 12.0 + gSimTime * 2.0 + gPush.f0);
    float band = 0.35 + 0.65 * wave;

    // Subtle photoelastic-style ring test in center
    float2 p = (uv - 0.5) * float2(float(gWidth) / float(gHeight), 1.0);
    float r = length(p);
    float ring = 0.5 + 0.5 * cos(r * 45.0 - gSimTime * 3.0);
    float retard = sin(r * 25.0 * (550.0 / lambda));
    float3 col = rgb * lerp(band, retard * retard * 1.4, smoothstep(0.45, 0.15, r));
    col += 0.04 * ring;

    col = linearToSRGB(acesFilmic(col * 1.2));
    gOutTex[dtid.xy] = float4(col, 1.0);

    if (dtid.x == 0 && dtid.y == 0) {
        gCounters.InterlockedAdd(0, 1);
    }
}
