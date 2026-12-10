#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace png {

inline uint32_t crc32(const uint8_t* data, size_t len) {
    static uint32_t table[256] = {};
    static bool init = false;
    if (!init) {
        for (uint32_t n = 0; n < 256; ++n) {
            uint32_t c = n;
            for (int k = 0; k < 8; ++k)
                c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[n] = c;
        }
        init = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i)
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

inline uint32_t adler32(const uint8_t* data, size_t len) {
    uint32_t a = 1, b = 0;
    constexpr uint32_t MOD = 65521;
    size_t i = 0;
    while (i < len) {
        size_t chunk = (len - i > 5552) ? 5552 : (len - i);
        for (size_t j = 0; j < chunk; ++j) {
            a += data[i + j];
            b += a;
        }
        a %= MOD;
        b %= MOD;
        i += chunk;
    }
    return (b << 16) | a;
}

inline void pushBE32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(uint8_t((v >> 24) & 0xFF));
    out.push_back(uint8_t((v >> 16) & 0xFF));
    out.push_back(uint8_t((v >> 8) & 0xFF));
    out.push_back(uint8_t(v & 0xFF));
}

inline void writeChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    pushBE32(out, uint32_t(len));
    size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    if (len > 0)
        out.insert(out.end(), data, data + len);
    uint32_t c = crc32(out.data() + start, 4 + len);
    pushBE32(out, c);
}

// Writes an RGBA8 buffer as a lossless RGB8 PNG (strips alpha so opaque images never show stray transparency).
inline bool writeRGBA8(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba) {
    if (!rgba || width == 0 || height == 0) return false;

    const size_t rowBytes = size_t(width) * 3;
    std::vector<uint8_t> raw(size_t(height) * (1 + rowBytes));
    for (uint32_t y = 0; y < height; ++y) {
        uint8_t* dst = raw.data() + size_t(y) * (1 + rowBytes);
        const uint8_t* src = rgba + size_t(y) * width * 4;
        dst[0] = 0; // filter None
        uint8_t* p = dst + 1;
        for (uint32_t x = 0; x < width; ++x) {
            p[x * 3 + 0] = src[x * 4 + 0];
            p[x * 3 + 1] = src[x * 4 + 1];
            p[x * 3 + 2] = src[x * 4 + 2];
        }
    }

    // zlib wrapper with uncompressed stored deflate blocks (max 65535 bytes each)
    std::vector<uint8_t> zbuf;
    zbuf.reserve(raw.size() + (raw.size() / 65535 + 2) * 5 + 6);
    zbuf.push_back(0x78); // CMF: deflate, 32K window
    zbuf.push_back(0x01); // FLG: no dict, check bits valid

    size_t pos = 0;
    while (pos < raw.size()) {
        size_t block = raw.size() - pos;
        if (block > 65535) block = 65535;
        bool last = (pos + block == raw.size());
        zbuf.push_back(last ? 0x01 : 0x00);
        uint16_t len = uint16_t(block);
        uint16_t nlen = uint16_t(~len);
        zbuf.push_back(uint8_t(len & 0xFF));
        zbuf.push_back(uint8_t(len >> 8));
        zbuf.push_back(uint8_t(nlen & 0xFF));
        zbuf.push_back(uint8_t(nlen >> 8));
        zbuf.insert(zbuf.end(), raw.begin() + ptrdiff_t(pos), raw.begin() + ptrdiff_t(pos + block));
        pos += block;
    }
    pushBE32(zbuf, adler32(raw.data(), raw.size()));

    std::vector<uint8_t> out;
    out.reserve(zbuf.size() + 64);
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    out.insert(out.end(), sig, sig + 8);

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13);
    pushBE32(ihdr, width);
    pushBE32(ihdr, height);
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // RGB truecolor
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    writeChunk(out, "IHDR", ihdr.data(), ihdr.size());
    writeChunk(out, "IDAT", zbuf.data(), zbuf.size());
    writeChunk(out, "IEND", nullptr, 0);

    FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "wb") != 0 || !f) return false;
    bool ok = fwrite(out.data(), 1, out.size(), f) == out.size();
    fclose(f);
    return ok;
}

} // namespace png
