#include "app.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <windowsx.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

struct WindowCtx {
    App* app = nullptr;
    InputState input{};
    bool running = true;
    bool fullscreen = false;
    WINDOWPLACEMENT prevPlacement{sizeof(WINDOWPLACEMENT)};
    uint32_t pendingW = 0;
    uint32_t pendingH = 0;
};

void toggleFullscreen(HWND hwnd, WindowCtx& ctx) {
    DWORD style = static_cast<DWORD>(GetWindowLongPtrA(hwnd, GWL_STYLE));
    if (!ctx.fullscreen) {
        MONITORINFO mi{sizeof(mi)};
        if (GetWindowPlacement(hwnd, &ctx.prevPlacement) &&
            GetMonitorInfoA(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &mi)) {
            SetWindowLongPtrA(hwnd, GWL_STYLE, style & ~WS_OVERLAPPEDWINDOW);
            SetWindowPos(hwnd, HWND_TOP,
                mi.rcMonitor.left, mi.rcMonitor.top,
                mi.rcMonitor.right - mi.rcMonitor.left,
                mi.rcMonitor.bottom - mi.rcMonitor.top,
                SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
            ctx.fullscreen = true;
        }
    } else {
        SetWindowLongPtrA(hwnd, GWL_STYLE, style | WS_OVERLAPPEDWINDOW);
        SetWindowPlacement(hwnd, &ctx.prevPlacement);
        SetWindowPos(hwnd, nullptr, 0, 0, 0, 0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        ctx.fullscreen = false;
    }
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* ctx = reinterpret_cast<WindowCtx*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_CLOSE:
        case WM_DESTROY:
            if (ctx) ctx->running = false;
            PostQuitMessage(0);
            return 0;
        case WM_SIZE:
            if (ctx && wp != SIZE_MINIMIZED) {
                ctx->pendingW = LOWORD(lp);
                ctx->pendingH = HIWORD(lp);
            }
            return 0;
        case WM_KEYDOWN:
            if (ctx) {
                uint32_t vk = static_cast<uint32_t>(wp & 0xFF);
                bool repeat = (lp & (1 << 30)) != 0;
                ctx->input.keys[vk] = true;
                if (!repeat && ctx->app) ctx->app->onKeyDown(vk);
            }
            return 0;
        case WM_KEYUP:
            if (ctx) ctx->input.keys[wp & 0xFF] = false;
            return 0;
        case WM_RBUTTONDOWN:
            if (ctx) {
                ctx->input.mouseRight = true;
                ctx->input.mouseX = float(GET_X_LPARAM(lp));
                ctx->input.mouseY = float(GET_Y_LPARAM(lp));
                SetCapture(hwnd);
            }
            return 0;
        case WM_RBUTTONUP:
            if (ctx) {
                ctx->input.mouseRight = false;
                if (!ctx->input.mouseLeft) ReleaseCapture();
            }
            return 0;
        case WM_LBUTTONDOWN:
            if (ctx) {
                ctx->input.mouseLeft = true;
                ctx->input.mouseX = float(GET_X_LPARAM(lp));
                ctx->input.mouseY = float(GET_Y_LPARAM(lp));
                SetCapture(hwnd);
            }
            return 0;
        case WM_LBUTTONUP:
            if (ctx) {
                ctx->input.mouseLeft = false;
                if (!ctx->input.mouseRight) ReleaseCapture();
            }
            return 0;
        case WM_MOUSEMOVE:
            if (ctx) {
                float mx = float(GET_X_LPARAM(lp));
                float my = float(GET_Y_LPARAM(lp));
                ctx->input.mouseDeltaX += mx - ctx->input.mouseX;
                ctx->input.mouseDeltaY += my - ctx->input.mouseY;
                ctx->input.mouseX = mx;
                ctx->input.mouseY = my;
            }
            return 0;
        case WM_MOUSEWHEEL:
            if (ctx) ctx->input.wheelDelta += float(GET_WHEEL_DELTA_WPARAM(wp)) / 120.0f;
            return 0;
        default:
            return DefWindowProcA(hwnd, msg, wp, lp);
    }
}

void printUsage() {
    std::printf(
        "Spectral-MPM-PathTracer\n"
        "Usage: spectral_mpm.exe [options]\n"
        "  --backend dx12|vk    Select GPU backend (default: dx12)\n"
        "  --scene 1|2|3        Starting showcase scene (default: 1)\n"
        "  --particles N        Particle count (default: 1048576, max: 4194304)\n"
        "  --width W            Render width (default: 3840)\n"
        "  --height H           Render height (default: 2160)\n"
        "  --benchmark N        Headless GPU benchmark for N frames\n"
        "  --capture            Headless 4K capture of all scenes & debug views to renders/\n"
        "  --record N           Headless N-frame orbit sequence capture to renders/seq_XXXX.png\n"
        "  --smoketest          Run headless dual-backend RHI smoke test\n"
        "  --vsync              Enable V-Sync\n"
    );
}

bool parseArgs(int argc, char** argv, AppConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nextStr = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : nullptr; };
        if (a == "--backend") {
            const char* v = nextStr();
            if (!v) return false;
            if (std::strcmp(v, "vk") == 0 || std::strcmp(v, "vulkan") == 0) cfg.backend = BackendType::Vulkan;
            else if (std::strcmp(v, "dx12") == 0 || std::strcmp(v, "d3d12") == 0) cfg.backend = BackendType::DX12;
            else { std::fprintf(stderr, "Unknown backend: %s\n", v); return false; }
        } else if (a == "--scene") {
            const char* v = nextStr();
            if (!v) return false;
            int s = std::atoi(v);
            cfg.sceneId = (s >= 1 && s <= int(SCENE_COUNT)) ? uint32_t(s - 1) : 0u;
        } else if (a == "--particles") {
            const char* v = nextStr();
            if (!v) return false;
            cfg.particleCount = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            if (cfg.particleCount < 4096) cfg.particleCount = 4096;
            if (cfg.particleCount > MAX_PARTICLES) cfg.particleCount = MAX_PARTICLES;
        } else if (a == "--width") {
            const char* v = nextStr();
            if (!v) return false;
            cfg.width = static_cast<uint32_t>(std::atoi(v));
            cfg.customRes = true;
        } else if (a == "--height") {
            const char* v = nextStr();
            if (!v) return false;
            cfg.height = static_cast<uint32_t>(std::atoi(v));
            cfg.customRes = true;
        } else if (a == "--benchmark") {
            const char* v = nextStr();
            if (!v) return false;
            cfg.benchmarkFrames = static_cast<uint32_t>(std::max(1, std::atoi(v)));
        } else if (a == "--record") {
            const char* v = nextStr();
            if (!v) return false;
            cfg.recordFrames = static_cast<uint32_t>(std::max(1, std::atoi(v)));
        } else if (a == "--capture") {
            cfg.captureMode = true;
        } else if (a == "--smoketest") {
            cfg.smokeTest = true;
        } else if (a == "--vsync") {
            cfg.vsync = true;
        } else if (a == "--help" || a == "-h") {
            printUsage();
            std::exit(0);
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    AppConfig cfg{};
    if (!parseArgs(argc, argv, cfg)) {
        printUsage();
        return 1;
    }

    bool headless = (cfg.benchmarkFrames > 0) || (cfg.recordFrames > 0) || cfg.captureMode || cfg.smokeTest;

    App app;
    if (headless) {
        if (!app.init(cfg, nullptr)) return 1;
        int rc = 0;
        if (cfg.smokeTest) rc = app.runSmokeTest() ? 0 : 1;
        else if (cfg.benchmarkFrames > 0) rc = app.runBenchmark();
        else if (cfg.recordFrames > 0) rc = app.runRecord();
        else if (cfg.captureMode) rc = app.runCapture();
        app.shutdown();
        return rc;
    }

    SetProcessDPIAware();
    if (!cfg.customRes) {
        // Fit default windowed mode cleanly to monitor work area (while F11 / headless defaults to native 4K)
        RECT wa{};
        if (SystemParametersInfoA(SPI_GETWORKAREA, 0, &wa, 0)) {
            uint32_t maxW = static_cast<uint32_t>(std::max<LONG>(640, (wa.right - wa.left) - 40));
            uint32_t maxH = static_cast<uint32_t>(std::max<LONG>(360, (wa.bottom - wa.top) - 60));
            if (cfg.width > maxW || cfg.height > maxH) {
                float s = std::min(float(maxW) / float(cfg.width), float(maxH) / float(cfg.height));
                cfg.width  = std::max(640u, uint32_t(float(cfg.width) * s) & ~7u);
                cfg.height = std::max(360u, uint32_t(float(cfg.height) * s) & ~7u);
            }
        }
    }
    HINSTANCE hInst = GetModuleHandleA(nullptr);
    WNDCLASSEXA wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorA(nullptr, MAKEINTRESOURCEA(32512));
    wc.lpszClassName = "SpectralMPMWindowClass";
    RegisterClassExA(&wc);

    RECT rc{0, 0, LONG(cfg.width), LONG(cfg.height)};
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);
    const char* title = (cfg.backend == BackendType::Vulkan)
        ? "Spectral-MPM-PathTracer [Vulkan 1.3]"
        : "Spectral-MPM-PathTracer [DirectX 12]";

    HWND hwnd = CreateWindowExA(0, wc.lpszClassName, title, WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top,
        nullptr, nullptr, hInst, nullptr);
    if (!hwnd) return 1;

    WindowCtx ctx{};
    ctx.app = &app;
    SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&ctx));

    if (!app.init(cfg, reinterpret_cast<WindowHandle>(hwnd))) {
        DestroyWindow(hwnd);
        return 1;
    }

    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);

    auto prevTime = std::chrono::steady_clock::now();
    MSG msg{};
    while (ctx.running && !app.shouldQuit()) {
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) { ctx.running = false; break; }
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        if (!ctx.running || app.shouldQuit()) break;

        if (ctx.pendingW > 0 && ctx.pendingH > 0) {
            app.resize(ctx.pendingW, ctx.pendingH);
            ctx.pendingW = ctx.pendingH = 0;
        }
        if (app.isFullscreenRequested()) {
            toggleFullscreen(hwnd, ctx);
            app.clearFullscreenRequest();
        }

        auto now = std::chrono::steady_clock::now();
        float dt = std::chrono::duration<float>(now - prevTime).count();
        prevTime = now;

        app.update(dt, ctx.input);
        ctx.input.mouseDeltaX = 0.0f;
        ctx.input.mouseDeltaY = 0.0f;
        ctx.input.wheelDelta = 0.0f;

        app.renderFrame();
    }

    app.shutdown();
    DestroyWindow(hwnd);
    return 0;
}
