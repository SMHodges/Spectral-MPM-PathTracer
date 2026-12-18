#ifndef MPM_STRESS_HLSLI
#define MPM_STRESS_HLSLI

#include "common.hlsli"
#include "svd3.hlsli"

int clampFixed(float v, float maxAbs) {
    return int(round(clamp(v, -maxAbs, maxAbs)));
}

void computeLame(float E, float nu, out float mu, out float lam) {
    mu  = E / (2.0 * (1.0 + nu));
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
}

// Evaluates constitutive model for all 6 coupled thermo-mechanical materials.
// Outputs PFt = P * F^T, J = det(F), sigmaDiff = (sigma1 - sigma2), and evolves brittle damage in-place.
void evalConstitutive(uint matId, float flaw, float temp, float dt, float Jp,
                      float3x3 F, float3x3 C, inout float damage,
                      out float3x3 PFt, out float J, out float sigmaDiff) {
    PFt = float3x3(0,0,0, 0,0,0, 0,0,0);
    J = 1.0;
    sigmaDiff = 0.0;

    if (matId == MAT_WATER) {
        // Crisp low-viscosity gamma=7 Tait EOS water (incompressible, lively curling wave crests!)
        float Jw = clamp(Jp, 0.78, 1.25);
        J = Jw;
        float invJ = 1.0 / Jw;
        float invJ2 = invJ * invJ;
        float invJ7 = invJ2 * invJ2 * invJ2 * invJ;
        float pressure = clamp(24.0 * (invJ7 - 1.0), 0.0, 62.0);
        float3x3 symC = 0.5 * (C + transpose(C));
        PFt = float3x3(-pressure, 0, 0, 0, -pressure, 0, 0, 0, -pressure) + 0.022 * symC;
        sigmaDiff = pressure * 0.12;
        return;
    }

    float3x3 U, V;
    float3 S;
    svd3(F, U, S, V);

    float3 Sc = clamp(S, float3(0.30, 0.30, 0.30), float3(3.0, 3.0, 3.0));
    J = Sc.x * Sc.y * Sc.z;
    float3x3 R = mul(U, transpose(V));
    float3x3 Fs = mul(mul(U, float3x3(Sc.x, 0, 0, 0, Sc.y, 0, 0, 0, Sc.z)), transpose(V));
    float3x3 P = float3x3(0,0,0, 0,0,0, 0,0,0);

    if (matId == MAT_GLASS) {
        float mu, lam;
        computeLame(240.0, 0.22, mu, lam);

        float3 sigP = (2.0 * mu * (Sc - 1.0) + lam * (J - 1.0) * (J / Sc)) * (Sc / J);
        float maxTensile = max(sigP.x, max(sigP.y, sigP.z));
        float minSig     = min(sigP.x, min(sigP.y, sigP.z));
        sigmaDiff = maxTensile - minSig;

        float critStress = 15.5 * flaw;
        if (maxTensile > critStress) {
            float excess = (maxTensile - critStress) / critStress;
            damage = saturate(damage + dt * 240.0 * excess + 0.26 * saturate(excess));
        }
        if (sigmaDiff > 34.0 * flaw) {
            damage = saturate(damage + 0.32);
        }

        // Energy-conserving Fixed Corotated elasticity:
        // Keeps 38% shear & 100% compressive stiffness so broken shards stay solid rigid crystal chunks (never slump or explode!)
        float gDeg = (1.0 - damage) * (1.0 - damage);
        float muEff = mu * lerp(0.38, 1.0, gDeg);
        float volTerm = (J >= 1.0) ? (lam * (J - 1.0) * lerp(0.08, 1.0, gDeg)) : (lam * (J - 1.0));
        P = 2.0 * muEff * (Fs - R) + volTerm * cofactor3(Fs);
        PFt = mul(P, transpose(Fs));
    } else if (matId == MAT_ICE) {
        float mu, lam;
        computeLame(155.0, 0.28, mu, lam);

        float3 sigP = (2.0 * mu * (Sc - 1.0) + lam * (J - 1.0) * (J / Sc)) * (Sc / J);
        float maxTensile = max(sigP.x, max(sigP.y, sigP.z));
        float minSig     = min(sigP.x, min(sigP.y, sigP.z));
        sigmaDiff = maxTensile - minSig;

        float critIce = 11.5 * flaw;
        if (maxTensile > critIce) {
            damage = saturate(damage + 0.28 * saturate((maxTensile - critIce) / critIce));
        }
        float gDeg = (1.0 - damage) * (1.0 - damage);
        float muEff = mu * lerp(0.36, 1.0, gDeg);
        float volTerm = (J >= 1.0) ? (lam * (J - 1.0) * lerp(0.10, 1.0, gDeg)) : (lam * (J - 1.0));
        P = 2.0 * muEff * (Fs - R) + volTerm * cofactor3(Fs);
        PFt = mul(P, transpose(Fs));
    } else if (matId == MAT_SNOW) {
        float hard = exp(clamp(6.0 * (1.0 - Jp), -2.0, 2.0));
        float mu, lam;
        computeLame(38.0 * hard, 0.20, mu, lam);
        P = 2.0 * mu * (Fs - R) + lam * (J - 1.0) * cofactor3(Fs);
        PFt = mul(P, transpose(Fs));
        sigmaDiff = abs(Sc.x - Sc.z) * mu * 0.5;
    } else if (matId == MAT_GEL) {
        float mu, lam;
        computeLame(45.0, 0.36, mu, lam);
        float3x3 FinvT = cofactor3(Fs) * (1.0 / max(J, 0.05));
        P = mu * (Fs - FinvT) + lam * log(max(J, 0.05)) * FinvT;
        PFt = mul(P, transpose(Fs));

        float3 sigP = (mu * (Sc * Sc - 1.0) + lam * log(max(J, 0.05))) / max(J, 0.05);
        sigmaDiff = (max(sigP.x, max(sigP.y, sigP.z)) - min(sigP.x, min(sigP.y, sigP.z)));
    } else {
        // MAT_MOLTEN: Thermo-viscoplastic glass-forming fluid
        float coolFrac = saturate((1550.0 - temp) / 700.0);
        float visc = lerp(0.55, 6.5, coolFrac * coolFrac);
        float mu = lerp(2.5, 55.0, coolFrac * coolFrac);
        float lam = 48.0;
        float3x3 symC = 0.5 * (C + transpose(C));
        P = 2.0 * mu * (Fs - R) + lam * (J - 1.0) * cofactor3(Fs);
        PFt = mul(P, transpose(Fs)) + visc * symC;
        sigmaDiff = length(float3(PFt[0][1], PFt[0][2], PFt[1][2]));
    }
}

#endif
