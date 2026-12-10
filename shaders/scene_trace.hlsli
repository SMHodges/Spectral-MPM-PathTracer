#ifndef SCENE_TRACE_HLSLI
#define SCENE_TRACE_HLSLI

#include "common.hlsli"

// Shared hierarchical sparse brick DDA + fast intra-brick trilinear SDF surface/interior traversal
// + procedural optical lab geometry (bench/hearth/tank, glass tank frame, optical mirror, impactor, lights).

static const uint HIT_NONE     = 0;
static const uint HIT_MPM      = 1;
static const uint HIT_FLOOR    = 2;
static const uint HIT_MIRROR   = 3;
static const uint HIT_IMPACTOR = 4;
static const uint HIT_TANKWALL = 5;
static const uint HIT_WALL     = 6;
static const uint HIT_LIGHT    = 7;

struct HitInfo {
    float  t;
    uint   kind;
    uint   matId;
    float3 pos;
    float3 normal;
    float  temp;
    float  sigDiff;
    float  theta;
    float  damage;
};

bool brickIsOccupied(uint3 b, StructuredBuffer<uint2> coarseOcc) {
    uint3 cb = b >> 2;
    uint3 lb = b & 3u;
    uint cIdx = cb.x + cb.y * COARSE_X + cb.z * (COARSE_X * COARSE_Y);
    uint bit = lb.x + lb.y * 4u + lb.z * 16u;
    uint2 mask = coarseOcc[cIdx];
    return (bit < 32u) ? ((mask.x & (1u << bit)) != 0u) : ((mask.y & (1u << (bit - 32u))) != 0u);
}

float readCellSDF(int3 ic, StructuredBuffer<uint> brickLUT, StructuredBuffer<float> brickSDF) {
    if (any(ic < 0) || ic.x >= int(GRID_X) || ic.y >= int(GRID_Y) || ic.z >= int(GRID_Z))
        return 2.5 * GRID_DX;
    uint3 b = uint3(ic) >> 2;
    uint bId = brickLUT[brickLutIndex(b)];
    if (bId >= MAX_BRICKS) return 2.5 * GRID_DX;
    return brickSDF[bId * 64u + localCellIndex(uint3(ic) & 3u)];
}

// Fast nearest-cell SDF (1 LUT lookup + 1 float load — used for coarse march & shadow rays!)
float sampleSDFFast(float3 wp, StructuredBuffer<uint> brickLUT, StructuredBuffer<float> brickSDF) {
    int3 ic = int3(floor((wp - DOMAIN_MIN) * GRID_INV_DX));
    return readCellSDF(ic, brickLUT, brickSDF);
}

// Smooth trilinear SDF with intra-brick fast path (1 LUT lookup instead of 8 whenever inside brick interior!)
float sampleSDF(float3 wp, StructuredBuffer<uint> brickLUT, StructuredBuffer<float> brickSDF) {
    float3 gp = (wp - DOMAIN_MIN) * GRID_INV_DX - 0.5;
    int3 i0 = int3(floor(gp));
    float3 f = gp - float3(i0);

    if (all(i0 >= 0) && i0.x < int(GRID_X - 1) && i0.y < int(GRID_Y - 1) && i0.z < int(GRID_Z - 1)) {
        uint3 lc = uint3(i0) & 3u;
        if (lc.x < 3u && lc.y < 3u && lc.z < 3u) {
            uint bId = brickLUT[brickLutIndex(uint3(i0) >> 2)];
            if (bId >= MAX_BRICKS) return 2.5 * GRID_DX;
            uint base = bId * 64u + lc.x + lc.y * 4u + lc.z * 16u;
            float d000 = brickSDF[base];
            float d100 = brickSDF[base + 1u];
            float d010 = brickSDF[base + 4u];
            float d110 = brickSDF[base + 5u];
            float d001 = brickSDF[base + 16u];
            float d101 = brickSDF[base + 17u];
            float d011 = brickSDF[base + 20u];
            float d111 = brickSDF[base + 21u];
            float dx00 = lerp(d000, d100, f.x);
            float dx10 = lerp(d010, d110, f.x);
            float dx01 = lerp(d001, d101, f.x);
            float dx11 = lerp(d011, d111, f.x);
            return lerp(lerp(dx00, dx10, f.y), lerp(dx01, dx11, f.y), f.z);
        }
    }

    float d000 = readCellSDF(i0 + int3(0,0,0), brickLUT, brickSDF);
    float d100 = readCellSDF(i0 + int3(1,0,0), brickLUT, brickSDF);
    float d010 = readCellSDF(i0 + int3(0,1,0), brickLUT, brickSDF);
    float d110 = readCellSDF(i0 + int3(1,1,0), brickLUT, brickSDF);
    float d001 = readCellSDF(i0 + int3(0,0,1), brickLUT, brickSDF);
    float d101 = readCellSDF(i0 + int3(1,0,1), brickLUT, brickSDF);
    float d011 = readCellSDF(i0 + int3(0,1,1), brickLUT, brickSDF);
    float d111 = readCellSDF(i0 + int3(1,1,1), brickLUT, brickSDF);

    float dx00 = lerp(d000, d100, f.x);
    float dx10 = lerp(d010, d110, f.x);
    float dx01 = lerp(d001, d101, f.x);
    float dx11 = lerp(d011, d111, f.x);
    return lerp(lerp(dx00, dx10, f.y), lerp(dx01, dx11, f.y), f.z);
}

// Analytical smooth gradient normal (tetrahedron 4-tap finite difference)
float3 sampleSDFNormal(float3 wp, StructuredBuffer<uint> brickLUT, StructuredBuffer<float> brickSDF) {
    float h = GRID_DX * 0.72;
    float3 k0 = float3( 1, -1, -1);
    float3 k1 = float3(-1, -1,  1);
    float3 k2 = float3(-1,  1, -1);
    float3 k3 = float3( 1,  1,  1);
    float3 n = k0 * sampleSDF(wp + k0 * h, brickLUT, brickSDF)
             + k1 * sampleSDF(wp + k1 * h, brickLUT, brickSDF)
             + k2 * sampleSDF(wp + k2 * h, brickLUT, brickSDF)
             + k3 * sampleSDF(wp + k3 * h, brickLUT, brickSDF);
    float len = length(n);
    return (len > 1e-6) ? (n / len) : float3(0.0, 1.0, 0.0);
}

// Single-tap lookup into pre-smoothed optical brick field (fast!)
float4 sampleOptCell(float3 wp, StructuredBuffer<uint> brickLUT, StructuredBuffer<float4> brickOpt) {
    int3 ic = clamp(int3(floor((wp - DOMAIN_MIN) * GRID_INV_DX)), int3(0,0,0), int3(GRID_X-1, GRID_Y-1, GRID_Z-1));
    uint bId = brickLUT[brickLutIndex(uint3(ic) >> 2)];
    if (bId >= MAX_BRICKS) return float4(295.0, 0.0, 0.0, 0.0);
    return brickOpt[bId * 64u + localCellIndex(uint3(ic) & 3u)];
}

void sampleOpticalField(float3 wp, StructuredBuffer<uint> brickLUT, StructuredBuffer<float4> brickOpt,
                        out uint matId, out float temp, out float sigDiff, out float theta, out float damage) {
    float4 opt = sampleOptCell(wp, brickLUT, brickOpt);
    temp = opt.x;
    sigDiff = opt.y;
    theta = opt.z;
    uint packed = asuint(opt.w);
    matId = packed & 0xFu;
    damage = float((packed >> 4) & 0xFFu) * (1.0 / 255.0);
}

bool intersectAABB(float3 ro, float3 invRd, float3 bMin, float3 bMax, out float t0, out float t1) {
    float3 a = (bMin - ro) * invRd;
    float3 b = (bMax - ro) * invRd;
    float3 lo = min(a, b);
    float3 hi = max(a, b);
    t0 = max(max(lo.x, lo.y), lo.z);
    t1 = min(min(hi.x, hi.y), hi.z);
    return t1 > max(t0, 0.0);
}

// Fast hierarchical sparse brick DDA + adaptive coarse->trilinear SDF root-finding
bool traceMPMSurface(float3 ro, float3 rd, float tMax,
                     StructuredBuffer<uint> brickLUT, StructuredBuffer<uint2> coarseOcc,
                     StructuredBuffer<float> brickSDF, StructuredBuffer<float4> brickOpt,
                     out HitInfo hit) {
    hit.t = tMax;
    hit.kind = HIT_NONE;
    hit.matId = 0; hit.pos = 0; hit.normal = float3(0,1,0);
    hit.temp = 295; hit.sigDiff = 0; hit.theta = 0; hit.damage = 0;

    float3 safeRd = select(abs(rd) < 1e-6, select(rd >= 0.0, float3(1e-6,1e-6,1e-6), float3(-1e-6,-1e-6,-1e-6)), rd);
    float3 invRd = 1.0 / safeRd;

    float tEnter, tExit;
    if (!intersectAABB(ro, invRd, DOMAIN_MIN, DOMAIN_MAX, tEnter, tExit)) return false;

    float t = max(tEnter, 0.002);
    float tLimit = min(tExit, tMax);
    if (t >= tLimit) return false;

    float brickWorld = GRID_DX * 4.0; // 0.125 m
    float invBrick = 1.0 / brickWorld;

    float3 pStart = (ro + rd * (t + 1e-4) - DOMAIN_MIN) * invBrick;
    int3 b = clamp(int3(floor(pStart)), int3(0,0,0), int3(BRICK_DIM_X-1, BRICK_DIM_Y-1, BRICK_DIM_Z-1));
    int3 stepDir = select(rd >= 0.0, int3(1,1,1), int3(-1,-1,-1));
    float3 tDelta = abs(brickWorld * invRd);

    float3 nextBound = DOMAIN_MIN + float3(b + select(rd >= 0.0, int3(1,1,1), int3(0,0,0))) * brickWorld;
    float3 tNext = (nextBound - ro) * invRd;

    float prevT = t;

    [loop]
    for (int dda = 0; dda < 140; ++dda) {
        if (t >= tLimit) break;
        float tCellExit = min(min(tNext.x, tNext.y), min(tNext.z, tLimit));

        if (b.x >= 0 && b.y >= 0 && b.z >= 0 &&
            b.x < int(BRICK_DIM_X) && b.y < int(BRICK_DIM_Y) && b.z < int(BRICK_DIM_Z)) {

            if (brickIsOccupied(uint3(b), coarseOcc)) {
                uint bId = brickLUT[brickLutIndex(uint3(b))];
                float tm = t;
                [loop]
                for (int s = 0; s < 10 && tm < tCellExit; ++s) {
                    float3 wp = ro + rd * tm;
                    // Fast 1-tap cell precheck; only invoke 8-tap trilinear when near zero isosurface!
                    float dCoarse = 2.5 * GRID_DX;
                    if (bId < MAX_BRICKS) {
                        uint3 lc = uint3(clamp(int3(floor((wp - DOMAIN_MIN) * GRID_INV_DX)) - b * 4, int3(0,0,0), int3(3,3,3)));
                        dCoarse = brickSDF[bId * 64u + localCellIndex(lc)];
                    }
                    if (dCoarse > GRID_DX * 1.15) {
                        prevT = tm;
                        tm += max(dCoarse * 0.72, GRID_DX * 0.55);
                        continue;
                    }
                    float d = sampleSDF(wp, brickLUT, brickSDF);
                    if (d <= 0.0) {
                        float loT = max(prevT, tm - GRID_DX * 0.75);
                        float hiT = tm;
                        [unroll]
                        for (int r = 0; r < 3; ++r) {
                            float mid = 0.5 * (loT + hiT);
                            if (sampleSDF(ro + rd * mid, brickLUT, brickSDF) <= 0.0) hiT = mid;
                            else loT = mid;
                        }
                        float bestT = 0.5 * (loT + hiT);
                        float3 hp = ro + rd * bestT;
                        hit.t = bestT;
                        hit.kind = HIT_MPM;
                        hit.pos = hp;
                        hit.normal = sampleSDFNormal(hp, brickLUT, brickSDF);
                        sampleOpticalField(hp - hit.normal * (GRID_DX * 0.55), brickLUT, brickOpt,
                                           hit.matId, hit.temp, hit.sigDiff, hit.theta, hit.damage);
                        return true;
                    }
                    prevT = tm;
                    tm += max(d * 0.80, GRID_DX * 0.35);
                }
            }
        }

        t = tCellExit;
        prevT = t;
        if (tNext.x <= tNext.y && tNext.x <= tNext.z) {
            tNext.x += tDelta.x; b.x += stepDir.x;
        } else if (tNext.y <= tNext.z) {
            tNext.y += tDelta.y; b.y += stepDir.y;
        } else {
            tNext.z += tDelta.z; b.z += stepDir.z;
        }
        if (b.x < 0 || b.y < 0 || b.z < 0 || b.x >= int(BRICK_DIM_X) || b.y >= int(BRICK_DIM_Y) || b.z >= int(BRICK_DIM_Z))
            break;
    }

    return false;
}

// Ultra-fast shadow ray test against MPM bricks (1-tap cell SDF, no normals, 4x faster!)
float traceMPMShadow(float3 ro, float3 rd, float tMax,
                     StructuredBuffer<uint> brickLUT, StructuredBuffer<uint2> coarseOcc,
                     StructuredBuffer<float> brickSDF, StructuredBuffer<float4> brickOpt) {
    float3 safeRd = select(abs(rd) < 1e-6, select(rd >= 0.0, float3(1e-6,1e-6,1e-6), float3(-1e-6,-1e-6,-1e-6)), rd);
    float3 invRd = 1.0 / safeRd;
    float tEnter, tExit;
    if (!intersectAABB(ro, invRd, DOMAIN_MIN, DOMAIN_MAX, tEnter, tExit)) return 1.0;
    float t = max(tEnter, 0.005);
    float tLimit = min(tExit, tMax);
    if (t >= tLimit) return 1.0;

    float brickWorld = GRID_DX * 4.0;
    float invBrick = 1.0 / brickWorld;
    float3 pStart = (ro + rd * (t + 1e-4) - DOMAIN_MIN) * invBrick;
    int3 b = clamp(int3(floor(pStart)), int3(0,0,0), int3(BRICK_DIM_X-1, BRICK_DIM_Y-1, BRICK_DIM_Z-1));
    int3 stepDir = select(rd >= 0.0, int3(1,1,1), int3(-1,-1,-1));
    float3 tDelta = abs(brickWorld * invRd);
    float3 nextBound = DOMAIN_MIN + float3(b + select(rd >= 0.0, int3(1,1,1), int3(0,0,0))) * brickWorld;
    float3 tNext = (nextBound - ro) * invRd;

    [loop]
    for (int dda = 0; dda < 96; ++dda) {
        if (t >= tLimit) break;
        float tCellExit = min(min(tNext.x, tNext.y), min(tNext.z, tLimit));
        if (b.x >= 0 && b.y >= 0 && b.z >= 0 &&
            b.x < int(BRICK_DIM_X) && b.y < int(BRICK_DIM_Y) && b.z < int(BRICK_DIM_Z)) {
            if (brickIsOccupied(uint3(b), coarseOcc)) {
                uint bId = brickLUT[brickLutIndex(uint3(b))];
                if (bId < MAX_BRICKS) {
                    float tm = t;
                    [loop]
                    for (int s = 0; s < 5 && tm < tCellExit; ++s) {
                        float3 wp = ro + rd * tm;
                        uint3 lc = uint3(clamp(int3(floor((wp - DOMAIN_MIN) * GRID_INV_DX)) - b * 4, int3(0,0,0), int3(3,3,3)));
                        uint cIdx = bId * 64u + localCellIndex(lc);
                        if (brickSDF[cIdx] <= 0.0) {
                            uint matId = asuint(brickOpt[cIdx].w) & 0xFu;
                            if (matId == MAT_WATER) return 0.28;
                            if (matId == MAT_GLASS || matId == MAT_GEL) return 0.14;
                            if (matId == MAT_ICE) return 0.10;
                            return 0.0;
                        }
                        tm += GRID_DX * 0.95;
                    }
                }
            }
        }
        t = tCellExit;
        if (tNext.x <= tNext.y && tNext.x <= tNext.z) { tNext.x += tDelta.x; b.x += stepDir.x; }
        else if (tNext.y <= tNext.z)                 { tNext.y += tDelta.y; b.y += stepDir.y; }
        else                                         { tNext.z += tDelta.z; b.z += stepDir.z; }
        if (b.x < 0 || b.y < 0 || b.z < 0 || b.x >= int(BRICK_DIM_X) || b.y >= int(BRICK_DIM_Y) || b.z >= int(BRICK_DIM_Z))
            break;
    }
    return 1.0;
}

// Fast interior volume march (uses 1-tap pre-smoothed brickOpt + 1-tap cell SDF, trilinear binary root only at exit!)
struct InteriorIntegral {
    bool   exited;
    float  dist;
    float3 exitPos;
    float3 exitNormal;
    float  stressInt;
    float  avgTheta;
    float  damageInt;
    float  avgTemp;
};

InteriorIntegral marchMPMInterior(float3 ro, float3 rd, float maxDist,
                                  StructuredBuffer<uint> brickLUT,
                                  StructuredBuffer<float> brickSDF,
                                  StructuredBuffer<float4> brickOpt) {
    InteriorIntegral res;
    res.exited = false;
    res.dist = 0.0;
    res.exitPos = ro;
    res.exitNormal = -rd;
    res.stressInt = 0.0;
    res.avgTheta = 0.0;
    res.damageInt = 0.0;
    res.avgTemp = 295.0;

    float t = GRID_DX * 0.65;
    float step = GRID_DX * 0.85;
    float2 dirAcc = float2(0, 0);
    float tempAcc = 0.0;
    float lenAcc = 0.0;

    [loop]
    for (int i = 0; i < 64 && t < maxDist; ++i) {
        float3 wp = ro + rd * t;
        int3 ic = int3(floor((wp - DOMAIN_MIN) * GRID_INV_DX));
        float d = 2.5 * GRID_DX;
        float4 opt = float4(295.0, 0.0, 0.0, 0.0);

        if (all(ic >= 0) && ic.x < int(GRID_X) && ic.y < int(GRID_Y) && ic.z < int(GRID_Z)) {
            uint bId = brickLUT[brickLutIndex(uint3(ic) >> 2)];
            if (bId < MAX_BRICKS) {
                uint cIdx = bId * 64u + localCellIndex(uint3(ic) & 3u);
                d = brickSDF[cIdx];
                opt = brickOpt[cIdx];
            }
        }

        float ds = step;
        res.stressInt += opt.y * ds;
        dirAcc += (opt.y * ds) * float2(cos(2.0 * opt.z), sin(2.0 * opt.z));
        uint pk = asuint(opt.w);
        res.damageInt += (float((pk >> 4) & 0xFFu) * (1.0 / 255.0)) * ds;
        tempAcc += opt.x * ds;
        lenAcc += ds;

        if (d > -GRID_DX * 0.15) {
            // Confirm with smooth trilinear SDF & binary refine exit root
            float dTri = sampleSDF(wp, brickLUT, brickSDF);
            if (dTri > 0.0) {
                float loT = max(0.0, t - step);
                float hiT = t;
                [unroll]
                for (int r = 0; r < 3; ++r) {
                    float mid = 0.5 * (loT + hiT);
                    if (sampleSDF(ro + rd * mid, brickLUT, brickSDF) > 0.0) hiT = mid;
                    else loT = mid;
                }
                float bestT = 0.5 * (loT + hiT);
                res.exited = true;
                res.dist = bestT;
                res.exitPos = ro + rd * bestT;
                res.exitNormal = sampleSDFNormal(res.exitPos, brickLUT, brickSDF);
                res.avgTheta = 0.5 * atan2(dirAcc.y, dirAcc.x);
                res.avgTemp = (lenAcc > 1e-5) ? (tempAcc / lenAcc) : 295.0;
                return res;
            }
        }

        step = clamp(max(abs(d) * 1.15, GRID_DX * 0.85), GRID_DX * 0.85, GRID_DX * 3.0);
        t += step;
    }

    res.dist = t;
    res.exitPos = ro + rd * t;
    res.avgTheta = 0.5 * atan2(dirAcc.y, dirAcc.x);
    res.avgTemp = (lenAcc > 1e-5) ? (tempAcc / lenAcc) : 295.0;
    return res;
}

// Intersect procedural optical lab geometry
void traceLabGeometry(float3 ro, float3 rd, float tMax, inout HitInfo hit) {
    if (rd.y < -1e-5) {
        float tf = (0.14 - ro.y) / rd.y;
        if (tf > 0.001 && tf < hit.t) {
            float3 fp = ro + rd * tf;
            if (abs(fp.x) < 12.0 && abs(fp.z) < 12.0) {
                hit.t = tf;
                hit.kind = HIT_FLOOR;
                hit.pos = fp;
                hit.normal = float3(0, 1, 0);
            }
        }
    }

    if (rd.y > 1e-5) {
        float tl = (4.35 - ro.y) / rd.y;
        if (tl > 0.001 && tl < hit.t) {
            float3 lp = ro + rd * tl;
            if (abs(lp.x) < 1.8 && abs(lp.z) < 1.2) {
                hit.t = tl;
                hit.kind = HIT_LIGHT;
                hit.pos = lp;
                hit.normal = float3(0, -1, 0);
            }
        }
    }

    if (gSceneId == 0) {
        float3 mCenter = float3(-0.10, 1.32, -2.15);
        float3 mNorm   = normalize(float3(0.18, -0.06, 0.98));
        float denom = dot(rd, mNorm);
        if (abs(denom) > 1e-5) {
            float tm = dot(mCenter - ro, mNorm) / denom;
            if (tm > 0.001 && tm < hit.t) {
                float3 mp = ro + rd * tm;
                float3 rel = mp - mCenter;
                float3 mRight = normalize(cross(float3(0,1,0), mNorm));
                float3 mUp    = cross(mNorm, mRight);
                float u = dot(rel, mRight);
                float v = dot(rel, mUp);
                if (abs(u) < 1.65 && abs(v) < 1.15) {
                    hit.t = tm;
                    hit.kind = (abs(u) > 1.56 || abs(v) > 1.06) ? HIT_WALL : HIT_MIRROR;
                    hit.pos = mp;
                    hit.normal = (denom < 0.0) ? mNorm : -mNorm;
                }
            }
        }
    }

    float3 impV;
    float4 imp = getSceneImpactor(gSceneId, gSimTime, impV);
    if (imp.w > 0.0) {
        float3 oc = ro - imp.xyz;
        float b = dot(oc, rd);
        float c = dot(oc, oc) - imp.w * imp.w;
        float disc = b * b - c;
        if (disc > 0.0) {
            float ts = -b - sqrt(disc);
            if (ts > 0.001 && ts < hit.t) {
                hit.t = ts;
                hit.kind = HIT_IMPACTOR;
                hit.pos = ro + rd * ts;
                hit.normal = normalize(hit.pos - imp.xyz);
            }
        }
    }

    if (gSceneId == 2) {
        float3 safeRd = select(abs(rd) < 1e-6, float3(1e-6,1e-6,1e-6), rd);
        float3 invRd = 1.0 / safeRd;
        float t0, t1;
        float3 wMin = float3(-2.70, 0.14, -1.60);
        float3 wMax = float3( 2.70, 2.00,  1.60);
        if (intersectAABB(ro, invRd, wMin, wMax, t0, t1)) {
            float cand[2] = {t0, t1};
            [unroll]
            for (int k = 0; k < 2; ++k) {
                float tw = cand[k];
                if (tw <= 0.002 || tw >= hit.t) continue;
                float3 wp = ro + rd * tw;
                if (wp.y > 1.98 || wp.y < 0.15) continue;
                bool isPost = (abs(abs(wp.x) - 2.70) < 0.045 && abs(abs(wp.z) - 1.60) < 0.045) || (wp.y > 1.94);
                if (isPost) {
                    hit.t = tw;
                    hit.kind = HIT_WALL;
                    hit.pos = wp;
                    float3 n = float3(0,1,0);
                    if (abs(abs(wp.x) - 2.70) < 0.01) n = float3(sign(wp.x), 0, 0);
                    else if (abs(abs(wp.z) - 1.60) < 0.01) n = float3(0, 0, sign(wp.z));
                    hit.normal = (dot(n, rd) < 0.0) ? n : -n;
                }
            }
        }
    }

    if (rd.z < -1e-5) {
        float tz = (-3.65 - ro.z) / rd.z;
        if (tz > 0.001 && tz < hit.t) {
            float3 wp = ro + rd * tz;
            if (wp.y >= 0.14 && wp.y < 5.5 && abs(wp.x) < 6.5) {
                hit.t = tz;
                hit.kind = HIT_WALL;
                hit.pos = wp;
                hit.normal = float3(0, 0, 1);
            }
        }
    }
}

bool traceScene(float3 ro, float3 rd, float tMax,
                StructuredBuffer<uint> brickLUT, StructuredBuffer<uint2> coarseOcc,
                StructuredBuffer<float> brickSDF, StructuredBuffer<float4> brickOpt,
                out HitInfo hit) {
    hit.t = tMax;
    hit.kind = HIT_NONE;
    hit.matId = 0; hit.pos = 0; hit.normal = float3(0,1,0);
    hit.temp = 295; hit.sigDiff = 0; hit.theta = 0; hit.damage = 0;

    traceLabGeometry(ro, rd, tMax, hit);

    HitInfo mpmHit;
    if (traceMPMSurface(ro, rd, hit.t, brickLUT, coarseOcc, brickSDF, brickOpt, mpmHit)) {
        hit = mpmHit;
    }
    return hit.kind != HIT_NONE;
}

static const float PHOTON_CELL_SIZE = 0.036;

uint quantizeNormal6(float3 n) {
    float3 a = abs(n);
    if (a.x >= a.y && a.x >= a.z) return (n.x >= 0.0) ? 0u : 1u;
    if (a.y >= a.x && a.y >= a.z) return (n.y >= 0.0) ? 2u : 3u;
    return (n.z >= 0.0) ? 4u : 5u;
}

uint photonCellKey(int3 cell, uint n6) {
    uint x = uint(cell.x + 1024) & 0x7FFu;
    uint y = uint(cell.y + 1024) & 0x3FFu;
    uint z = uint(cell.z + 1024) & 0x7FFu;
    return (x) | (y << 11) | (z << 21) | ((n6 & 7u) << 29);
}

uint photonHashSlot(uint key) {
    return pcgHash(key ^ 0x9E3779B9u) & PHOTON_HASH_MASK;
}

#endif
