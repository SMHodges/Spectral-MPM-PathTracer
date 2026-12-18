#include "common.hlsli"

// Final Volumetric Composite + HDR Spectral Bloom + ACES Filmic Tonemap
// + Circular Magic-Lens Polariscope Mount + Resolution-Adaptive 4K Compute-Shader HUD.

Texture2D<float4> gDiffTex       : register(t8);
Texture2D<float4> gSpecTex       : register(t9);
Texture2D<float4> gBloomTex      : register(t10);
Texture2D<float4> gVolScatterTex : register(t11);
Texture2D<float4> gAlbedoTex     : register(t12);

RWTexture2D<float4> gOutTex : register(u8);

uint2 glyphBits(uint ch) {
    #define G(r0,r1,r2,r3,r4,r5,r6) uint2((r0)|((r1)<<5)|((r2)<<10)|((r3)<<15), (r4)|((r5)<<5)|((r6)<<10))
    switch (ch) {
        case 48: return G(14,17,19,21,25,17,14); // 0
        case 49: return G( 4,12, 4, 4, 4, 4,14); // 1
        case 50: return G(14,17, 1, 2, 4, 8,31); // 2
        case 51: return G(30, 1, 1,14, 1, 1,30); // 3
        case 52: return G( 2, 6,10,18,31, 2, 2); // 4
        case 53: return G(31,16,30, 1, 1,17,14); // 5
        case 54: return G(14,16,30,17,17,17,14); // 6
        case 55: return G(31, 1, 2, 4, 8, 8, 8); // 7
        case 56: return G(14,17,17,14,17,17,14); // 8
        case 57: return G(14,17,17,15, 1, 1,14); // 9
        case 65: return G(14,17,17,31,17,17,17); // A
        case 66: return G(30,17,17,30,17,17,30); // B
        case 67: return G(14,17,16,16,16,17,14); // C
        case 68: return G(28,18,17,17,17,18,28); // D
        case 69: return G(31,16,16,30,16,16,31); // E
        case 70: return G(31,16,16,30,16,16,16); // F
        case 71: return G(14,17,16,23,17,17,14); // G
        case 72: return G(17,17,17,31,17,17,17); // H
        case 73: return G(14, 4, 4, 4, 4, 4,14); // I
        case 74: return G( 7, 2, 2, 2,18,18,12); // J
        case 75: return G(17,18,20,24,20,18,17); // K
        case 76: return G(16,16,16,16,16,16,31); // L
        case 77: return G(17,27,21,21,17,17,17); // M
        case 78: return G(17,25,21,19,17,17,17); // N
        case 79: return G(14,17,17,17,17,17,14); // O
        case 80: return G(30,17,17,30,16,16,16); // P
        case 81: return G(14,17,17,17,21,18,13); // Q
        case 82: return G(30,17,17,30,20,18,17); // R
        case 83: return G(15,16,16,14, 1, 1,30); // S
        case 84: return G(31, 4, 4, 4, 4, 4, 4); // T
        case 85: return G(17,17,17,17,17,17,14); // U
        case 86: return G(17,17,17,17,10,10, 4); // V
        case 87: return G(17,17,17,21,21,27,17); // W
        case 88: return G(17,17,10, 4,10,17,17); // X
        case 89: return G(17,17,10, 4, 4, 4, 4); // Y
        case 90: return G(31, 1, 2, 4, 8,16,31); // Z
        case 46: return G( 0, 0, 0, 0, 0,12,12); // .
        case 58: return G( 0,12,12, 0,12,12, 0); // :
        case 45: return G( 0, 0, 0,31, 0, 0, 0); // -
        case 47: return G( 1, 2, 2, 4, 8, 8,16); // /
        case 43: return G( 0, 4, 4,31, 4, 4, 0); // +
        case 91: return G(14, 8, 8, 8, 8, 8,14); // [
        case 93: return G(14, 2, 2, 2, 2, 2,14); // ]
        case 124:return G( 4, 4, 4, 4, 4, 4, 4); // |
        default: return uint2(0, 0);
    }
    #undef G
}

bool sampleChar(uint ch, uint gx, uint gy) {
    if (gx >= 5u || gy >= 7u) return false;
    uint2 bits = glyphBits(ch);
    uint rowBits = (gy < 4u) ? ((bits.x >> (gy * 5u)) & 31u) : ((bits.y >> ((gy - 4u) * 5u)) & 31u);
    return ((rowBits >> (4u - gx)) & 1u) != 0u;
}

uint digitChar(uint v) { return 48u + (v % 10u); }

uint hudCharForRow(uint row, uint col) {
    // Row 0: "SPECTRAL MPM  DX12|VK  FPS 000.0"
    if (row == 0u) {
        static const uint hdr[14] = {83,80,69,67,84,82,65,76,32,77,80,77,32,32};
        if (col < 14u) return hdr[col];
        if (col >= 14u && col < 18u) {
            static const uint dx[4] = {68,88,49,50};
            static const uint vk[4] = {86,75,49,51};
            return (gBackendId == 0u) ? dx[col - 14u] : vk[col - 14u];
        }
        if (col == 20u) return 70;
        if (col == 21u) return 80;
        if (col == 22u) return 83;
        uint fps10 = uint(round(clamp(gFps, 0.0, 999.9) * 10.0));
        if (col == 24u) return (fps10 >= 1000u) ? digitChar(fps10 / 1000u) : 32u;
        if (col == 25u) return (fps10 >= 100u)  ? digitChar(fps10 / 100u) : 32u;
        if (col == 26u) return digitChar(fps10 / 10u);
        if (col == 27u) return 46u;
        if (col == 28u) return digitChar(fps10);
        return 32u;
    }

    // Row 1: "MS 00.0  MPM 00.0  PT 00.0  4K"
    if (row == 1u) {
        uint tot10 = uint(round(clamp(gFrameMs, 0.0, 99.9) * 10.0));
        uint mpm10 = uint(round(clamp(gMpmMs,   0.0, 99.9) * 10.0));
        uint pt10  = uint(round(clamp(gRenderMs,0.0, 99.9) * 10.0));
        if (col == 0u) return 77; if (col == 1u) return 83;
        if (col == 3u) return (tot10 >= 100u) ? digitChar(tot10 / 100u) : 32u;
        if (col == 4u) return digitChar(tot10 / 10u);
        if (col == 5u) return 46u;
        if (col == 6u) return digitChar(tot10);

        if (col == 9u) return 77; if (col == 10u) return 80; if (col == 11u) return 77;
        if (col == 13u) return (mpm10 >= 100u) ? digitChar(mpm10 / 100u) : 32u;
        if (col == 14u) return digitChar(mpm10 / 10u);
        if (col == 15u) return 46u;
        if (col == 16u) return digitChar(mpm10);

        if (col == 19u) return 80; if (col == 20u) return 84;
        if (col == 22u) return (pt10 >= 100u) ? digitChar(pt10 / 100u) : 32u;
        if (col == 23u) return digitChar(pt10 / 10u);
        if (col == 24u) return 46u;
        if (col == 25u) return digitChar(pt10);

        if (gWidth >= 3800u) {
            if (col == 28u) return 52; // 4
            if (col == 29u) return 75; // K
        }
        return 32u;
    }

    // Row 2: "PART 0000K  BRICKS 00000"
    if (row == 2u) {
        uint pk = gActiveParticles / 1000u;
        uint br = gHudActiveBricks;
        if (col == 0u) return 80; if (col == 1u) return 65; if (col == 2u) return 82; if (col == 3u) return 84;
        if (col == 5u) return (pk >= 1000u) ? digitChar(pk / 1000u) : 32u;
        if (col == 6u) return (pk >= 100u)  ? digitChar(pk / 100u)  : 32u;
        if (col == 7u) return (pk >= 10u)   ? digitChar(pk / 10u)   : 32u;
        if (col == 8u) return digitChar(pk);
        if (col == 9u) return 75;

        if (col == 12u) return 66; if (col == 13u) return 82; if (col == 14u) return 73;
        if (col == 15u) return 67; if (col == 16u) return 75; if (col == 17u) return 83;
        if (col == 19u) return (br >= 10000u) ? digitChar(br / 10000u) : 32u;
        if (col == 20u) return (br >= 1000u)  ? digitChar(br / 1000u)  : 32u;
        if (col == 21u) return (br >= 100u)   ? digitChar(br / 100u)   : 32u;
        if (col == 22u) return (br >= 10u)    ? digitChar(br / 10u)    : 32u;
        if (col == 23u) return digitChar(br);
        return 32u;
    }

    // Row 3: "TOOL:BLAST  MAT:GLASS  POL:LENS"
    if (row == 3u) {
        static const uint tLbl[5] = {84,79,79,76,58};
        if (col < 5u) return tLbl[col];
        if (col >= 5u && col < 10u) {
            static const uint tools[4][5] = {
                {66,76,65,83,84}, // BLAST
                {84,79,82,67,72}, // TORCH
                {67,82,89,79,32}, // CRYO
                {66,82,85,83,72}  // BRUSH
            };
            return tools[min(gToolId, 3u)][col - 5u];
        }
        static const uint mLbl[4] = {77,65,84,58};
        if (col >= 12u && col < 16u) return mLbl[col - 12u];
        if (col >= 16u && col < 22u) {
            static const uint mats[6][6] = {
                {71,76,65,83,83,32},
                {87,65,84,69,82,32},
                {73,67,69,32,32,32},
                {83,78,79,87,32,32},
                {71,69,76,32,32,32},
                {77,79,76,84,69,78}
            };
            return mats[min(gToolMat, 5u)][col - 16u];
        }
        static const uint pLbl[4] = {80,79,76,58};
        if (col >= 23u && col < 27u) return pLbl[col - 23u];
        uint pm = (gDebugView == VIEW_POLARIZER) ? POL_FULL : min(gPolarizerMode, 2u);
        static const uint pols[3][4] = {
            {79,70,70,32}, // OFF
            {76,69,78,83}, // LENS
            {70,85,76,76}  // FULL
        };
        if (col >= 27u && col < 31u) return pols[pm][col - 27u];
        return 32u;
    }

    // Row 4: "SCENE 1  VIEW:FINAL    SLOW|0G"
    if (row == 4u) {
        static const uint sLbl[6] = {83,67,69,78,69,32};
        if (col < 6u) return sLbl[col];
        if (col == 6u) return digitChar(gSceneId + 1u);

        static const uint vLbl[5] = {86,73,69,87,58};
        if (col >= 9u && col < 14u) return vLbl[col - 9u];
        if (col >= 14u && col < 21u) {
            static const uint views[6][7] = {
                {70,73,78,65,76,32,32},
                {80,79,76,65,82,73,90},
                {67,65,85,83,84,73,67},
                {71,73,43,83,83,83,32},
                {66,82,73,67,75,83,32},
                {80,72,89,83,73,67,83}
            };
            return views[min(gDebugView, 5u)][col - 14u];
        }
        if (gBulletTime != 0u) {
            static const uint sl[4] = {83,76,79,87}; // SLOW
            if (col >= 24u && col < 28u) return sl[col - 24u];
            return 32u;
        }
        if (col == 23u) return 48; if (col == 24u) return 71; if (col == 25u) return 58;
        bool zg = (gFlags & 2u) != 0u;
        if (col == 26u) return 79;
        if (col == 27u) return zg ? 78u : 70u;
        if (col == 28u) return zg ? 32u : 70u;
        return 32u;
    }
    return 32u;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gWidth || dtid.y >= gHeight) return;
    uint2 px = dtid.xy;
    float2 uv = (float2(px) + 0.5) / float2(gWidth, gHeight);

    // Native 4K albedo re-modulation: denoised pure irradiance * razor-sharp 4K PBR albedo + untouched 4K Spec!
    float3 hdr = gDiffTex[px].rgb * gAlbedoTex[px].rgb + gSpecTex[px].rgb;

    float  volTrans = 1.0;
    float3 volBloomAdd = float3(0, 0, 0);

    // Composite half-res 3D volumetric photon beams + steam via 4-tap rotated bilinear tent filter
    if (gDebugView < VIEW_CAUSTICS) {
        float2 volTexel = 2.0 / float2(gWidth, gHeight);
        float4 vol = 0.25 * (
            gVolScatterTex.SampleLevel(gLinearClamp, uv + float2(-0.75, -0.25) * volTexel, 0) +
            gVolScatterTex.SampleLevel(gLinearClamp, uv + float2( 0.75,  0.25) * volTexel, 0) +
            gVolScatterTex.SampleLevel(gLinearClamp, uv + float2( 0.25, -0.75) * volTexel, 0) +
            gVolScatterTex.SampleLevel(gLinearClamp, uv + float2(-0.25,  0.75) * volTexel, 0)
        );
        float volMask = 1.0;
        if (gPolarizerMode == POL_LENS && gDebugView == VIEW_FINAL) {
            float2 dVec = (uv - gLensPos) * float2(gCamRight.w, 1.0);
            if (length(dVec) < gLensRadius) volMask = 0.14;
        }
        volTrans = lerp(1.0, vol.a, volMask);
        volBloomAdd += vol.rgb * volMask;
    }

    if (gDebugView < VIEW_BRICKS_SDF) {
        // Restrained optical halation bloom (threshold 3.4 -> zero milky haze on crystal & highlights!)
        float3 bloom = gBloomTex.SampleLevel(gLinearClamp, uv, 0).rgb;
        volBloomAdd += bloom * 0.075;
    }

    hdr = hdr * volTrans + volBloomAdd;

    float3 col;
    if (gDebugView >= VIEW_BRICKS_SDF) {
        col = saturate(hdr);
    } else {
        col = acesFilmic(hdr * gExposure);
        // Zero-ringing 5-tap Contrast-Adaptive Sharpening (CAS) for razor-sharp native 4K optical bite!
        int2 ipx = int2(px);
        int2 pL = int2(max(ipx.x - 1, 0), ipx.y);
        int2 pR = int2(min(ipx.x + 1, int(gWidth) - 1), ipx.y);
        int2 pU = int2(ipx.x, max(ipx.y - 1, 0));
        int2 pD = int2(ipx.x, min(ipx.y + 1, int(gHeight) - 1));
        float3 cL = acesFilmic(((gDiffTex[pL].rgb * gAlbedoTex[pL].rgb + gSpecTex[pL].rgb) * volTrans + volBloomAdd) * gExposure);
        float3 cR = acesFilmic(((gDiffTex[pR].rgb * gAlbedoTex[pR].rgb + gSpecTex[pR].rgb) * volTrans + volBloomAdd) * gExposure);
        float3 cU = acesFilmic(((gDiffTex[pU].rgb * gAlbedoTex[pU].rgb + gSpecTex[pU].rgb) * volTrans + volBloomAdd) * gExposure);
        float3 cD = acesFilmic(((gDiffTex[pD].rgb * gAlbedoTex[pD].rgb + gSpecTex[pD].rgb) * volTrans + volBloomAdd) * gExposure);
        float3 mn = min(col, min(min(cL, cR), min(cU, cD)));
        float3 mx = max(col, max(max(cL, cR), max(cU, cD)));
        float3 amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-4)));
        float3 wCas = -0.14 * amp;
        col = saturate((col + wCas * (cL + cR + cU + cD)) / (1.0 + 4.0 * wCas));

        float luma = dot(col, float3(0.2126, 0.7152, 0.0722));
        col = saturate(lerp(float3(luma, luma, luma), col, 1.12));
    }
    col = linearToSRGB(col);

    if (gDebugView < VIEW_BRICKS_SDF) {
        float2 vc = uv * 2.0 - 1.0;
        col *= saturate(1.0 - dot(vc, vc) * 0.08);
    }

    // Crisp physical circular Magic-Lens Polariscope optical bezel & etched analyzer ring!
    if (gPolarizerMode == POL_LENS && gDebugView == VIEW_FINAL) {
        float2 dVec = (uv - gLensPos) * float2(gCamRight.w, 1.0);
        float dLen = length(dVec);
        float rIn  = gLensRadius;
        float rOut = rIn + 0.014;
        if (dLen >= rIn - 0.004 && dLen < rOut + 0.005) {
            float angle = atan2(dVec.y, dVec.x);
            if (dLen >= rIn && dLen <= rOut) {
                // Machined dark-anodized circular polariscope ring with specular bevel & degree ticks
                float uRing = (dLen - rIn) / (rOut - rIn);
                float bevel = sin(uRing * PI);
                float lightHilite = 0.25 + 0.75 * pow(max(0.0, dot(normalize(dVec), normalize(float2(-0.6, -0.8)))), 2.0);
                float tick = smoothstep(0.92, 0.99, abs(cos(angle * 18.0))) * smoothstep(0.20, 0.55, uRing) * smoothstep(0.85, 0.55, uRing);
                float3 metal = float3(0.09, 0.10, 0.12) + float3(0.26, 0.30, 0.36) * (bevel * lightHilite);
                col = lerp(metal, float3(0.62, 0.88, 1.0), tick * 0.75);
            } else if (dLen < rIn) {
                // Subtle purple-cyan optical AR coating inner edge rim inside the lens glass
                float rim = smoothstep(rIn - 0.004, rIn, dLen);
                col = lerp(col, float3(0.32, 0.78, 0.95), rim * 0.42);
            } else {
                // Soft outer drop shadow onto scene
                float sh = 1.0 - smoothstep(rOut, rOut + 0.005, dLen);
                col *= (1.0 - sh * 0.48);
            }
        }
    }

    // Resolution-adaptive crisp compute-shader HUD overlay (scale 3x at 4K, 2x at 1080p, 1x at 720p)
    if ((gFlags & 8u) != 0u) {
        uint sc = max(1u, (gHeight + 320u) / 720u);
        uint padX = 8u * sc, padY = 8u * sc;
        uint panelW = 204u * sc, panelH = 66u * sc;
        if (px.x >= padX && px.x < padX + panelW && px.y >= padY && px.y < padY + panelH) {
            uint lx = px.x - padX;
            uint ly = px.y - padY;

            uint bdr = max(1u, sc / 2u);
            bool isBorder = (lx < bdr || ly < bdr || lx + bdr >= panelW || ly + bdr >= panelH);
            col = isBorder ? lerp(col, float3(0.28, 0.72, 0.92), 0.78) : (col * 0.24 + float3(0.015, 0.02, 0.03));

            uint txtX0 = 6u * sc, txtY0 = 5u * sc;
            uint pitchX = 6u * sc, pitchY = 9u * sc;
            if (lx >= txtX0 && ly >= txtY0 && ly < txtY0 + 5u * pitchY) {
                uint rx = lx - txtX0;
                uint ry = ly - txtY0;
                uint row = ry / pitchY;
                uint subY = (ry % pitchY) / sc;
                uint colIdx = rx / pitchX;
                uint subX = (rx % pitchX) / sc;
                if (row < 5u && colIdx < 32u) {
                    uint ch = hudCharForRow(row, colIdx);
                    if (ch != 32u && sampleChar(ch, subX, subY)) {
                        bool polHi = (gPolarizerMode != POL_OFF) || (gDebugView == VIEW_POLARIZER);
                        float3 txtCol = (row == 0u) ? float3(0.42, 0.92, 1.0) :
                                        (row == 1u && colIdx >= 28u) ? float3(0.45, 1.0, 0.65) :
                                        (row == 3u && polHi && colIdx >= 23u) ? float3(1.0, 0.72, 0.25) :
                                        (row == 4u && gBulletTime != 0u && colIdx >= 24u) ? float3(1.0, 0.45, 0.85) :
                                        float3(0.92, 0.95, 0.98);
                        col = txtCol;
                    }
                }
            }

            // Live stacked GPU pass timing bar (MPM=amber, SDF=cyan, Caustic=magenta, Vol=violet, PT=green, Denoise=blue)
            uint barX0 = 6u * sc, barX1 = panelW - 6u * sc;
            uint barY0 = 54u * sc, barY1 = 60u * sc;
            if (lx >= barX0 && lx < barX1 && ly >= barY0 && ly < barY1) {
                float barW = float(barX1 - barX0);
                float tPos = (float(lx - barX0) / barW) * 16.67;
                float tMpm = gMpmMs;
                float tSdf = tMpm + gSdfMs;
                float tCau = tSdf + gCausticMs;
                float tVol = tCau + gVolMs;
                float tPt  = tVol + gRenderMs;
                float tDen = tPt  + gDenoiseMs;
                if (tPos < tMpm)      col = float3(0.95, 0.58, 0.18);
                else if (tPos < tSdf) col = float3(0.20, 0.85, 0.92);
                else if (tPos < tCau) col = float3(0.92, 0.32, 0.85);
                else if (tPos < tVol) col = float3(0.68, 0.35, 1.00);
                else if (tPos < tPt)  col = float3(0.28, 0.88, 0.45);
                else if (tPos < tDen) col = float3(0.35, 0.55, 0.98);
                else                  col = float3(0.10, 0.12, 0.16);
            }
        }
    }

    gOutTex[px] = float4(saturate(col), 1.0);
}
