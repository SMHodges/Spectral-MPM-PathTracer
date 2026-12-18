#include "common.hlsli"

// 3D Volumetric Photon Beam & Steam Grid Clear + 7-Tap Spatial/Temporal Resolve (160x96x160).
// gPush.u0 == 0: Clear gVolCurr (divUp(VOL_CELLS, 64) -> wait: 38,400 groups <= 65535!)
// gPush.u0 == 1: 7-tap spatial smooth + temporal EMA -> hardware-filtered Texture3D<RGBA16F> gVolTex (dispatch (20, 12, 40))

StructuredBuffer<int4> gVolCurrIn : register(t0);
RWStructuredBuffer<int4> gVolCurrOut : register(u0);
RWTexture3D<float4> gVolTex : register(u16);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint mode = gPush.u0;

    if (mode == 0) {
        uint idx = dtid.x;
        if (idx < VOL_CELLS) {
            gVolCurrOut[idx] = int4(0, 0, 0, 0);
        }
        return;
    }

    // Mode 1: Dispatch (VOL_X/4, VOL_Y/4, VOL_Z/4) = (40, 24, 40) -> 64 threads = 4x4x4 voxel block!
    uint3 lc = uint3(tid & 3u, (tid >> 2) & 3u, (tid >> 4) & 3u);
    int3 vc = int3(gid * 4u + lc);
    if (vc.x >= int(VOL_X) || vc.y >= int(VOL_Y) || vc.z >= int(VOL_Z)) return;

    static const int3 nbr7[7] = {
        int3(0,0,0), int3(1,0,0), int3(-1,0,0),
        int3(0,1,0), int3(0,-1,0), int3(0,0,1), int3(0,0,-1)
    };
    static const float w7[7] = { 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };

    float3 xyzAcc = float3(0, 0, 0);
    float  densAcc = 0.0;
    float  wSum = 0.0;

    [unroll]
    for (int k = 0; k < 7; ++k) {
        int3 nc = vc + nbr7[k];
        if (any(nc < 0) || nc.x >= int(VOL_X) || nc.y >= int(VOL_Y) || nc.z >= int(VOL_Z)) continue;
        int4 raw = gVolCurrIn[volCellIndex(uint3(nc))];
        float w = w7[k];
        xyzAcc  += w * (float3(raw.xyz) * (1.0 / 65536.0));
        densAcc += w * (float(max(raw.w, 0)) / FP_VOL);
        wSum += w;
    }

    float invW = 1.0 / max(wSum, 1.0);
    float3 curRGB  = max(xyzToLinearSRGB(xyzAcc * invW), 0.0);
    float  curDens = min(densAcc * invW, 6.0);

    float4 prev = (gResetAccum != 0u) ? float4(0, 0, 0, 0) : gVolTex[uint3(vc)];
    float alpha = ((gFlags & 4u) != 0u) ? 0.10 : 0.26;
    float4 nextV = lerp(prev, float4(curRGB, curDens), alpha);
    gVolTex[uint3(vc)] = nextV;
}
