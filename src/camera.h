#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec3 operator-(const Vec3& b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3& operator+=(const Vec3& b) { x += b.x; y += b.y; z += b.z; return *this; }
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(const Vec3& a) {
    float l = length(a);
    return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 0.0f, 1.0f};
}

class Camera {
public:
    bool  orbitMode = true;
    Vec3  pos{0.0f, 2.2f, 5.4f};
    Vec3  target{0.0f, 1.1f, 0.0f};
    float yaw = 0.0f;        // radians around Y (0 looks toward -Z)
    float pitch = -0.22f;    // radians
    float orbitDist = 5.5f;
    float fovY = 0.785398f;  // 45 deg
    float nearPlane = 0.05f;
    float farPlane = 100.0f;

    Vec3  right{1.0f, 0.0f, 0.0f};
    Vec3  up{0.0f, 1.0f, 0.0f};
    Vec3  forward{0.0f, 0.0f, -1.0f};

    Vec3  prevPos{0.0f, 2.2f, 5.4f};
    float viewProj[16] = {};
    float prevViewProj[16] = {};
    bool  hasPrev = false;

    void setLookAt(const Vec3& eye, const Vec3& lookTarget) {
        pos = eye;
        target = lookTarget;
        Vec3 dir = lookTarget - eye;
        orbitDist = std::max(0.5f, length(dir));
        Vec3 f = normalize(dir);
        yaw = std::atan2(f.x, -f.z);
        pitch = std::asin(std::clamp(f.y, -0.99f, 0.99f));
        hasPrev = false;
        updateBasis();
    }

    void toggleMode() {
        orbitMode = !orbitMode;
        if (orbitMode) {
            target = pos + forward * orbitDist;
        }
        updateBasis();
    }

    void rotate(float dYaw, float dPitch) {
        yaw += dYaw;
        pitch = std::clamp(pitch + dPitch, -1.48f, 1.48f);
        updateBasis();
    }

    void zoom(float delta) {
        if (orbitMode) {
            orbitDist = std::clamp(orbitDist * std::pow(0.9f, delta), 0.7f, 18.0f);
            updateBasis();
        } else {
            pos += forward * (delta * 0.45f);
            target = pos + forward * orbitDist;
        }
    }

    void moveFly(float fwd, float str, float vert, float speedDt) {
        Vec3 delta = forward * (fwd * speedDt) + right * (str * speedDt) + Vec3{0.0f, 1.0f, 0.0f} * (vert * speedDt);
        pos += delta;
        target += delta;
        updateBasis();
    }

    void updateBasis() {
        float cp = std::cos(pitch);
        float sp = std::sin(pitch);
        float sy = std::sin(yaw);
        float cy = std::cos(yaw);
        forward = normalize(Vec3{sy * cp, sp, -cy * cp});
        right = normalize(cross(forward, Vec3{0.0f, 1.0f, 0.0f}));
        up = normalize(cross(right, forward));
        if (orbitMode) {
            pos = target - forward * orbitDist;
        }
    }

    // Build row-major clip projection (LH/RH compatible with shader mul(float4(p,1), viewProj))
    // Convention: clip.x in [-w, w] left->right, clip.y in [-w, w] bottom->top, clip.z in [0, w] near->far
    void updateMatrices(float aspect, float jitterX, float jitterY) {
        updateBasis();
        if (hasPrev) {
            prevPos = lastPos;
            std::memcpy(prevViewProj, viewProj, sizeof(viewProj));
        } else {
            prevPos = pos;
        }

        float f = 1.0f / std::tan(fovY * 0.5f);
        float fx = f / aspect;
        float fy = f;
        float q = farPlane / (farPlane - nearPlane);
        float qn = -nearPlane * q;

        // View matrix transforms world p to camera space:
        // cx = dot(right, p - pos), cy = dot(up, p - pos), cz = dot(forward, p - pos)
        // Clip: x = fx*cx + jitterX*cz, y = fy*cy + jitterY*cz, z = q*cz + qn, w = cz
        // Stored so clip = mul(float4(p, 1), M) where M is row-major (columns = clip x,y,z,w)
        auto setCol = [&](int c, float m0, float m1, float m2, float m3) {
            viewProj[0 * 4 + c] = m0;
            viewProj[1 * 4 + c] = m1;
            viewProj[2 * 4 + c] = m2;
            viewProj[3 * 4 + c] = m3;
        };

        float tx = -dot(right, pos);
        float ty = -dot(up, pos);
        float tz = -dot(forward, pos);

        setCol(0, fx * right.x + jitterX * forward.x,
                  fx * right.y + jitterX * forward.y,
                  fx * right.z + jitterX * forward.z,
                  fx * tx + jitterX * tz);
        setCol(1, fy * up.x + jitterY * forward.x,
                  fy * up.y + jitterY * forward.y,
                  fy * up.z + jitterY * forward.z,
                  fy * ty + jitterY * tz);
        setCol(2, q * forward.x, q * forward.y, q * forward.z, q * tz + qn);
        setCol(3, forward.x, forward.y, forward.z, tz);

        if (!hasPrev) {
            std::memcpy(prevViewProj, viewProj, sizeof(viewProj));
            hasPrev = true;
        }
        lastPos = pos;
    }

    Vec3 screenRayDir(float ndcX, float ndcY, float aspect) const {
        float tanHalf = std::tan(fovY * 0.5f);
        return normalize(forward + right * (ndcX * aspect * tanHalf) + up * (ndcY * tanHalf));
    }

private:
    Vec3 lastPos{0.0f, 2.2f, 5.4f};
};
