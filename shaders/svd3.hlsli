#ifndef SVD3_HLSLI
#define SVD3_HLSLI

// Fast, robust GPU 3x3 SVD: F = U * diag(S) * transpose(V)
// Uses Jacobi symmetric eigensolver on F^T * F (5 sweeps) + Givens QR polar cleanup.
// Guarantees det(U) = +1, det(V) = +1 (signed minimal singular value if det(F) < 0).

void jacobiStep(inout float a_pp, inout float a_qq, inout float a_pq,
                inout float a_pr, inout float a_qr,
                inout float3 vp, inout float3 vq) {
    if (abs(a_pq) < 1e-10) return;
    float tau = (a_qq - a_pp) / (2.0 * a_pq);
    float t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                           : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
    float c = rsqrt(1.0 + t * t);
    float s = t * c;

    float new_pp = a_pp - t * a_pq;
    float new_qq = a_qq + t * a_pq;
    a_pp = new_pp;
    a_qq = new_qq;
    a_pq = 0.0;

    float new_pr = c * a_pr - s * a_qr;
    float new_qr = s * a_pr + c * a_qr;
    a_pr = new_pr;
    a_qr = new_qr;

    float3 new_vp = c * vp - s * vq;
    float3 new_vq = s * vp + c * vq;
    vp = new_vp;
    vq = new_vq;
}

void givensQRStep(inout float3 rowA, inout float3 rowB, inout float3 uColA, inout float3 uColB, float a, float b) {
    float r = sqrt(a * a + b * b);
    if (r < 1e-10) return;
    float c = a / r;
    float s = -b / r;

    float3 nA = c * rowA - s * rowB;
    float3 nB = s * rowA + c * rowB;
    rowA = nA;
    rowB = nB;

    float3 nuA = c * uColA - s * uColB;
    float3 nuB = s * uColA + c * uColB;
    uColA = nuA;
    uColB = nuB;
}

void svd3(float3x3 F, out float3x3 U, out float3 S, out float3x3 V) {
    // Symmetric matrix A = F^T * F
    float3x3 FtF = mul(transpose(F), F);
    float a00 = FtF[0][0], a11 = FtF[1][1], a22 = FtF[2][2];
    float a01 = FtF[0][1], a02 = FtF[0][2], a12 = FtF[1][2];

    float3 v0 = float3(1.0, 0.0, 0.0);
    float3 v1 = float3(0.0, 1.0, 0.0);
    float3 v2 = float3(0.0, 0.0, 1.0);

    [unroll]
    for (int sweep = 0; sweep < 5; ++sweep) {
        jacobiStep(a00, a11, a01, a02, a12, v0, v1);
        jacobiStep(a00, a22, a02, a01, a12, v0, v2);
        jacobiStep(a11, a22, a12, a01, a02, v1, v2);
    }

    // Sort eigenvalues descending (a00 >= a11 >= a22) keeping det(V) = +1
    if (a00 < a11) {
        float tmp = a00; a00 = a11; a11 = tmp;
        float3 tv = v0; v0 = v1; v1 = -tv;
    }
    if (a00 < a22) {
        float tmp = a00; a00 = a22; a22 = tmp;
        float3 tv = v0; v0 = v2; v2 = -tv;
    }
    if (a11 < a22) {
        float tmp = a11; a11 = a22; a22 = tmp;
        float3 tv = v1; v1 = v2; v2 = -tv;
    }

    v0 = normalize(v0);
    v1 = normalize(v1 - dot(v1, v0) * v0);
    v2 = cross(v0, v1);

    // V has columns v0, v1, v2
    V = float3x3(
        v0.x, v1.x, v2.x,
        v0.y, v1.y, v2.y,
        v0.z, v1.z, v2.z
    );

    // B = F * V; now QR-decompose B = U * R (since columns of B are orthogonal, R is diagonal = S!)
    float3x3 B = mul(F, V);
    float3 r0 = B[0];
    float3 r1 = B[1];
    float3 r2 = B[2];

    float3 u0 = float3(1.0, 0.0, 0.0);
    float3 u1 = float3(0.0, 1.0, 0.0);
    float3 u2 = float3(0.0, 0.0, 1.0);

    // Zero subdiagonal entries of B via Givens rotations
    givensQRStep(r0, r1, u0, u1, r0.x, r1.x);
    givensQRStep(r0, r2, u0, u2, r0.x, r2.x);
    givensQRStep(r1, r2, u1, u2, r1.y, r2.y);

    S = float3(r0.x, r1.y, r2.z);

    // Ensure non-negative S.x, S.y while preserving det(U) = +1
    if (S.x < 0.0) { S.x = -S.x; u0 = -u0; S.z = -S.z; u2 = -u2; }
    if (S.y < 0.0) { S.y = -S.y; u1 = -u1; S.z = -S.z; u2 = -u2; }

    U = float3x3(
        u0.x, u1.x, u2.x,
        u0.y, u1.y, u2.y,
        u0.z, u1.z, u2.z
    );
}

// Fast 3x3 determinant & inverse transpose (cofactor matrix / det)
float det3(float3x3 m) {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
         - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
         + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

float3x3 cofactor3(float3x3 m) {
    float3x3 c;
    c[0][0] =  (m[1][1] * m[2][2] - m[1][2] * m[2][1]);
    c[0][1] = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    c[0][2] =  (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

    c[1][0] = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    c[1][1] =  (m[0][0] * m[2][2] - m[0][2] * m[2][0]);
    c[1][2] = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);

    c[2][0] =  (m[0][1] * m[1][2] - m[0][2] * m[1][1]);
    c[2][1] = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    c[2][2] =  (m[0][0] * m[1][1] - m[0][1] * m[1][0]);
    return c;
}

#endif
