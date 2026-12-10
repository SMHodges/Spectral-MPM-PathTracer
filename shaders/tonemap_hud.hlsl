#include "common.hlsli"

// Final ACES Filmic Tonemap + HDR Spectral Bloom Composite + Crisp Compute-Shader Bitmap HUD.

Texture2D<float4> gDiffTex  : register(t8);
Texture2D<float4> gSpecTex  : register(t9);
Texture2D<float4> gBloomTex : register(t10);

RWTexture2D<float4> gOutTex : register(u8);

// Compact 5x7 uppercase + digit + punctuation bitmap font (each glyph = 7 rows x 5 bits packed in uint)
// Row 0 = top (bits 4..0), row 6 = bottom. Pack rows 0..5 in 30 bits; row 6 handled cleanly via uint2!
uint2 glyphBits(uint ch) {
    // Returns (rows 0..3 packed 5 bits each, rows 4..6 packed 5 bits each)
    // Helper macro style via bit constants: row0 | (row1<<5) | (row2<<10) | (row3<<15)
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

// Compute character at column c on a HUD row (returns ASCII code, 32 = space)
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
        if (col == 20u) return 70; // F
        if (col == 21u) return 80; // P
        if (col == 22u) return 83; // S
        uint fps10 = uint(round(clamp(gFps, 0.0, 999.9) * 10.0));
        if (col == 24u) return (fps10 >= 1000u) ? digitChar(fps10 / 1000u) : 32u;
        if (col == 25u) return (fps10 >= 100u)  ? digitChar(fps10 / 100u) : 32u;
        if (col == 26u) return digitChar(fps10 / 10u);
        if (col == 27u) return 46u; // .
        if (col == 28u) return digitChar(fps10);
        return 32u;
    }

    // Row 1: "MS 00.0  MPM 00.0  PT 00.0"
    if (row == 1u) {
        uint tot10 = uint(round(clamp(gFrameMs, 0.0, 99.9) * 10.0));
        uint mpm10 = uint(round(clamp(gMpmMs,   0.0, 99.9) * 10.0));
        uint pt10  = uint(round(clamp(gRenderMs,0.0, 99.9) * 10.0));
        if (col == 0u) return 77; if (col == 1u) return 83; // MS
        if (col == 3u) return (tot10 >= 100u) ? digitChar(tot10 / 100u) : 32u;
        if (col == 4u) return digitChar(tot10 / 10u);
        if (col == 5u) return 46u;
        if (col == 6u) return digitChar(tot10);

        if (col == 9u) return 77; if (col == 10u) return 80; if (col == 11u) return 77; // MPM
        if (col == 13u) return (mpm10 >= 100u) ? digitChar(mpm10 / 100u) : 32u;
        if (col == 14u) return digitChar(mpm10 / 10u);
        if (col == 15u) return 46u;
        if (col == 16u) return digitChar(mpm10);

        if (col == 19u) return 80; if (col == 20u) return 84; // PT
        if (col == 22u) return (pt10 >= 100u) ? digitChar(pt10 / 100u) : 32u;
        if (col == 23u) return digitChar(pt10 / 10u);
        if (col == 24u) return 46u;
        if (col == 25u) return digitChar(pt10);
        return 32u;
    }

    // Row 2: "PART 0000K  BRICKS 00000"
    if (row == 2u) {
        uint pk = gActiveParticles / 1000u;
        uint br = gHudActiveBricks;
        if (col == 0u) return 80; if (col == 1u) return 65; if (col == 2u) return 82; if (col == 3u) return 84; // PART
        if (col == 5u) return (pk >= 1000u) ? digitChar(pk / 1000u) : 32u;
        if (col == 6u) return (pk >= 100u)  ? digitChar(pk / 100u)  : 32u;
        if (col == 7u) return (pk >= 10u)   ? digitChar(pk / 10u)   : 32u;
        if (col == 8u) return digitChar(pk);
        if (col == 9u) return 75; // K

        if (col == 12u) return 66; if (col == 13u) return 82; if (col == 14u) return 73;
        if (col == 15u) return 67; if (col == 16u) return 75; if (col == 17u) return 83; // BRICKS
        if (col == 19u) return (br >= 10000u) ? digitChar(br / 10000u) : 32u;
        if (col == 20u) return (br >= 1000u)  ? digitChar(br / 1000u)  : 32u;
        if (col == 21u) return (br >= 100u)   ? digitChar(br / 100u)   : 32u;
        if (col == 22u) return (br >= 10u)    ? digitChar(br / 10u)    : 32u;
        if (col == 23u) return digitChar(br);
        return 32u;
    }

    // Row 3: "TOOL:BLAST  MAT:GLASS  POL:OFF"
    if (row == 3u) {
        static const uint tLbl[5] = {84,79,79,76,58}; // TOOL:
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
        static const uint mLbl[4] = {77,65,84,58}; // MAT:
        if (col >= 12u && col < 16u) return mLbl[col - 12u];
        if (col >= 16u && col < 22u) {
            static const uint mats[6][6] = {
                {71,76,65,83,83,32}, // GLASS
                {87,65,84,69,82,32}, // WATER
                {73,67,69,32,32,32}, // ICE
                {83,78,79,87,32,32}, // SNOW
                {71,69,76,32,32,32}, // GEL
                {77,79,76,84,69,78}  // MOLTEN
            };
            return mats[min(gToolMat, 5u)][col - 16u];
        }
        static const uint pLbl[4] = {80,79,76,58}; // POL:
        if (col >= 23u && col < 27u) return pLbl[col - 23u];
        bool polOn = ((gFlags & 1u) != 0u) || (gDebugView == VIEW_POLARIZER);
        if (col == 27u) return 79; // O
        if (col == 28u) return polOn ? 78u : 70u; // N / F
        if (col == 29u) return polOn ? 32u : 70u; //   / F
        return 32u;
    }

    // Row 4: "SCENE 1  VIEW:FINAL    0G:OFF"
    if (row == 4u) {
        static const uint sLbl[6] = {83,67,69,78,69,32};
        if (col < 6u) return sLbl[col];
        if (col == 6u) return digitChar(gSceneId + 1u);

        static const uint vLbl[5] = {86,73,69,87,58};
        if (col >= 9u && col < 14u) return vLbl[col - 9u];
        if (col >= 14u && col < 21u) {
            static const uint views[6][7] = {
                {70,73,78,65,76,32,32}, // FINAL
                {80,79,76,65,82,73,90}, // POLARIZ
                {67,65,85,83,84,73,67}, // CAUSTIC
                {71,73,43,83,83,83,32}, // GI+SSS
                {66,82,73,67,75,83,32}, // BRICKS
                {80,72,89,83,73,67,83}  // PHYSICS
            };
            return views[min(gDebugView, 5u)][col - 14u];
        }
        if (col == 23u) return 48; if (col == 24u) return 71; if (col == 25u) return 58; // 0G:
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

    float3 diff = gDiffTex[px].rgb;
    float3 spec = gSpecTex[px].rgb;
    float3 hdr  = diff + spec;

    // Add HDR spectral bloom on visual modes (skip on Bricks/Physics diagnostic views)
    if (gDebugView < VIEW_BRICKS_SDF) {
        float3 bloom = gBloomTex.SampleLevel(gLinearClamp, uv, 0).rgb;
        hdr += bloom * 0.28;
    }

    float3 col;
    if (gDebugView >= VIEW_BRICKS_SDF) {
        col = saturate(hdr);
    } else {
        col = acesFilmic(hdr * gExposure);
        // Subtle cinema micro-contrast & saturation lift so dark optical tables stay deep obsidian while rainbows pop
        float luma = dot(col, float3(0.2126, 0.7152, 0.0722));
        col = saturate(lerp(float3(luma, luma, luma), col, 1.12));
    }
    col = linearToSRGB(col);

    // Subtle vignette framing for optical lab studio polish
    if (gDebugView < VIEW_BRICKS_SDF) {
        float2 vc = uv * 2.0 - 1.0;
        col *= saturate(1.0 - dot(vc, vc) * 0.08);
    }

    // Crisp compute-shader HUD overlay (top-left panel, toggled with H key)
    if ((gFlags & 8u) != 0u) {
        uint padX = 16u, padY = 16u;
        uint panelW = 396u, panelH = 128u;
        if (px.x >= padX && px.x < padX + panelW && px.y >= padY && px.y < padY + panelH) {
            uint lx = px.x - padX;
            uint ly = px.y - padY;

            // Translucent dark obsidian HUD backdrop + subtle cyan border
            bool isBorder = (lx == 0u || ly == 0u || lx + 1u == panelW || ly + 1u == panelH);
            col = isBorder ? lerp(col, float3(0.28, 0.72, 0.92), 0.75) : (col * 0.24 + float3(0.015, 0.02, 0.03));

            // 5 text rows (scale 2x -> 12x18 px cell pitch)
            if (lx >= 12u && ly >= 10u && ly < 100u) {
                uint rx = lx - 12u;
                uint ry = ly - 10u;
                uint row = ry / 18u;
                uint subY = (ry % 18u) / 2u;
                uint colIdx = rx / 12u;
                uint subX = (rx % 12u) / 2u;
                if (row < 5u && colIdx < 31u) {
                    uint ch = hudCharForRow(row, colIdx);
                    if (ch != 32u && sampleChar(ch, subX, subY)) {
                        float3 txtCol = (row == 0u) ? float3(0.42, 0.92, 1.0) :
                                        (row == 3u && ((gFlags & 1u) != 0u) && colIdx >= 23u) ? float3(1.0, 0.72, 0.25) :
                                        float3(0.92, 0.95, 0.98);
                        col = txtCol;
                    }
                }
            }

            // Live stacked GPU pass timing bar (bottom of HUD panel: MPM=amber, SDF=cyan, Caustic=magenta, PT=green, Denoise=blue)
            if (lx >= 12u && lx < panelW - 12u && ly >= 106u && ly < 118u) {
                float barW = float(panelW - 24u);
                float tPos = (float(lx - 12u) / barW) * 16.67; // 16.67 ms = 60 FPS full scale
                float tMpm = gMpmMs;
                float tSdf = tMpm + gSdfMs;
                float tCau = tSdf + gCausticMs;
                float tPt  = tCau + gRenderMs;
                float tDen = tPt  + gDenoiseMs;
                if (tPos < tMpm)      col = float3(0.95, 0.58, 0.18);
                else if (tPos < tSdf) col = float3(0.20, 0.85, 0.92);
                else if (tPos < tCau) col = float3(0.92, 0.32, 0.85);
                else if (tPos < tPt)  col = float3(0.28, 0.88, 0.45);
                else if (tPos < tDen) col = float3(0.35, 0.55, 0.98);
                else                  col = float3(0.10, 0.12, 0.16);
            }
        }
    }

    gOutTex[px] = float4(saturate(col), 1.0);
}
