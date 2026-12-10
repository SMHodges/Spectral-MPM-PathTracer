#include "common.hlsli"

// Phase 2 live sparse-grid raymarch preview (replaced in Phase 3 by full spectral polarized caustic path tracer).
// Visualizes the live sparse 4x4x4 bricks, material colors, temperature glow, brittle cracks, and photoelastic stress!

StructuredBuffer<uint>  gBrickLUT  : register(t0);
StructuredBuffer<uint2> gCoarseOcc : register(t1);
StructuredBuffer<int4>  gMassMom   : register(t2);
StructuredBuffer<int4>  gAux       : register(t3);
StructuredBuffer<int4>  gMat0      : register(t4);
StructuredBuffer<int4>  gMat1      : register(t5);

RWTexture2D<float4>     gOutTex    : register(u8);

bool rayBox(float3 ro, float3 invRd, float3 bMin, float3 bMax, out float tMin, out float tMax) {
    float3 t0 = (bMin - ro) * invRd;
    float3 t1 = (bMax - ro) * invRd;
    float3 lo = min(t0, t1);
    float3 hi = max(t0, t1);
    tMin = max(max(lo.x, lo.y), lo.z);
    tMax = min(min(hi.x, hi.y), hi.z);
    return tMax > max(tMin, 0.0);
}

bool brickOccupied(uint3 b) {
    uint3 cb = b >> 2;
    uint3 lb = b & 3u;
    uint cIdx = cb.x + cb.y * COARSE_X + cb.z * (COARSE_X * COARSE_Y);
    uint bit = lb.x + lb.y * 4u + lb.z * 16u;
    uint2 mask = gCoarseOcc[cIdx];
    return (bit < 32u) ? ((mask.x & (1u << bit)) != 0u) : ((mask.y & (1u << (bit - 32u))) != 0u);
}

float sampleDensity(float3 wp, out float4 auxOut, out uint matIdOut) {
    auxOut = float4(295, 0, 0, 0);
    matIdOut = 0;
    float3 gp = (wp - DOMAIN_MIN) * GRID_INV_DX;
    int3 ic = int3(floor(gp));
    if (any(ic < 0) || ic.x >= int(GRID_X) || ic.y >= int(GRID_Y) || ic.z >= int(GRID_Z)) return 0.0;
    uint3 b = uint3(ic) >> 2;
    if (!brickOccupied(b)) return 0.0;
    uint bId = gBrickLUT[brickLutIndex(b)];
    if (bId >= MAX_BRICKS) return 0.0;
    uint cIdx = bId * 64u + localCellIndex(uint3(ic) & 3u);
    float m = asfloat(gMassMom[cIdx].w);
    if (m <= 0.12) return 0.0;

    auxOut = asfloat(gAux[cIdx]);
    int4 m0 = gMat0[cIdx];
    int4 m1 = gMat1[cIdx];
    int best = m0.x; matIdOut = 0;
    if (m0.y > best) { best = m0.y; matIdOut = 1; }
    if (m0.z > best) { best = m0.z; matIdOut = 2; }
    if (m0.w > best) { best = m0.w; matIdOut = 3; }
    if (m1.x > best) { best = m1.x; matIdOut = 4; }
    if (m1.y > best) { best = m1.y; matIdOut = 5; }
    return m;
}

float3 materialColor(uint matId, float4 aux) {
    float temp = aux.x;
    float sig = aux.y;
    float dmg = aux.w;
    if (matId == MAT_GLASS) {
        float3 base = float3(0.72, 0.90, 1.0);
        return lerp(base, float3(1.0, 0.98, 0.95), dmg * 0.7) + float3(0.2, 0.05, 0.3) * saturate(sig * 0.04);
    }
    if (matId == MAT_WATER)  return float3(0.16, 0.62, 0.88);
    if (matId == MAT_ICE)    return lerp(float3(0.55, 0.84, 0.98), float3(0.92, 0.97, 1.0), dmg * 0.6);
    if (matId == MAT_SNOW)   return float3(0.95, 0.96, 0.99);
    if (matId == MAT_GEL) {
        // Show photoelastic stress rainbow right in preview
        float phase = sig * 0.12;
        float3 fringe = 0.5 + 0.5 * cos(phase * 6.28318 + float3(0.0, 2.094, 4.188));
        return lerp(float3(0.28, 0.85, 0.62), fringe, saturate(sig * 0.08));
    }
    // MAT_MOLTEN blackbody glow
    float3 bb = float3(
        blackbodyRadiance(620.0, temp),
        blackbodyRadiance(540.0, temp),
        blackbodyRadiance(460.0, temp)
    );
    return max(float3(0.08, 0.04, 0.03), bb * 0.45);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gWidth || dtid.y >= gHeight) return;

    float2 uv = (float2(dtid.xy) + 0.5) / float2(gWidth, gHeight);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float tanHalf = tan(gCamPos.w * 0.5);
    float3 ro = gCamPos.xyz;
    float3 rd = normalize(gCamForward.xyz + gCamRight.xyz * (ndc.x * gCamRight.w * tanHalf) + gCamUp.xyz * (ndc.y * tanHalf));
    float3 invRd = 1.0 / select(abs(rd) < 1e-6, float3(1e-6, 1e-6, 1e-6), rd);

    // Background dark optical studio gradient
    float3 col = lerp(float3(0.02, 0.025, 0.035), float3(0.06, 0.08, 0.12), saturate(rd.y * 0.5 + 0.5));

    // Floor plane y = 0.14
    float tFloor = 1e9;
    if (rd.y < -1e-4) {
        float tf = (0.14 - ro.y) / rd.y;
        if (tf > 0.0) {
            tFloor = tf;
            float3 fp = ro + rd * tf;
            float chk = fmod(floor(fp.x * 2.0) + floor(fp.z * 2.0), 2.0);
            col = lerp(float3(0.07, 0.075, 0.085), float3(0.11, 0.115, 0.125), abs(chk));
        }
    }

    // Scene 1 moving impactor sphere
    float3 impV;
    float4 imp = getSceneImpactor(gSceneId, gSimTime, impV);
    float tBest = tFloor;
    if (imp.w > 0.0) {
        float3 oc = ro - imp.xyz;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - imp.w * imp.w;
        float h = b * b - c;
        if (h > 0.0) {
            float ts = -b - sqrt(h);
            if (ts > 0.0 && ts < tBest) {
                tBest = ts;
                float3 n = normalize(ro + rd * ts - imp.xyz);
                float ndl = max(0.15, dot(n, gSunDir.xyz));
                col = float3(0.85, 0.35, 0.18) * ndl + 0.35 * pow(max(0.0, dot(reflect(-gSunDir.xyz, n), -rd)), 24.0);
            }
        }
    }

    // Raymarch sparse MPM domain
    float t0, t1;
    if (rayBox(ro, invRd, DOMAIN_MIN, DOMAIN_MAX, t0, t1)) {
        float t = max(t0, 0.01);
        float tEnd = min(t1, tBest);
        float stepSize = GRID_DX * 0.75;
        for (int iter = 0; iter < 320 && t < tEnd; ++iter) {
            float3 wp = ro + rd * t;
            float4 aux;
            uint matId;
            float d = sampleDensity(wp, aux, matId);
            if (d > 0.35) {
                // Estimate gradient normal
                float4 dum; uint dm;
                float gx = sampleDensity(wp + float3(GRID_DX, 0, 0), dum, dm) - sampleDensity(wp - float3(GRID_DX, 0, 0), dum, dm);
                float gy = sampleDensity(wp + float3(0, GRID_DX, 0), dum, dm) - sampleDensity(wp - float3(0, GRID_DX, 0), dum, dm);
                float gz = sampleDensity(wp + float3(0, 0, GRID_DX), dum, dm) - sampleDensity(wp - float3(0, 0, GRID_DX), dum, dm);
                float3 n = normalize(-float3(gx, gy, gz) + float3(0, 1e-4, 0));
                float ndl = max(0.12, dot(n, gSunDir.xyz));
                float fres = pow(1.0 - max(0.0, dot(n, -rd)), 3.0);
                float3 mc = materialColor(matId, aux);
                col = (matId == MAT_MOLTEN) ? mc : (mc * (0.25 + 0.85 * ndl) + 0.45 * fres);
                break;
            }
            // Coarse brick skip if outside active brick
            float3 gp = (wp - DOMAIN_MIN) * GRID_INV_DX;
            int3 bc = int3(floor(gp)) >> 2;
            if (all(bc >= 0) && bc.x < int(BRICK_DIM_X) && bc.y < int(BRICK_DIM_Y) && bc.z < int(BRICK_DIM_Z)) {
                if (!brickOccupied(uint3(bc))) {
                    t += GRID_DX * 3.0;
                    continue;
                }
            }
            t += stepSize;
        }
    }

    gOutTex[dtid.xy] = float4(linearToSRGB(acesFilmic(col * gExposure)), 1.0);
}
