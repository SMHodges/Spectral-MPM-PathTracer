# Spectral-MPM-PathTracer

Real-time GPU multi-material thermo-mechanical MLS-MPM continuum physics engine coupled to a hero-wavelength spectral, polarized, caustic-capable path tracer, running natively on both DirectX 12 and Vulkan 1.3 from a single HLSL `cs_6_6` compute shader codebase with zero external C++ libraries or assets.

## Overview

- **Dual GPU backends**: native DX12 and Vulkan 1.3 compute sharing one HLSL `cs_6_6` codebase (`--backend dx12` or `--backend vk`), loading `vulkan-1.dll` dynamically via a minimal self-contained `src/vk_min.h` (no Vulkan SDK required).
- **Pure compute pipeline**: all physics, sparse brick hashing, narrow-band SDF reconstruction, caustic photon tracing, spectral path tracing, SVGF denoising, spectral bloom, and bitmap HUD rendering run in compute shaders; the swapchain only receives the final present copy/blit.
- **Sparse thermo-mechanical MLS-MPM (`1M-4M+` particles)**:
  - Dynamic GPU spatial hash table + `4x4x4` sparse brick grid (`256x160x256` virtual domain) with race-free brick counting sort, indirect active-brick dispatches, and tiled `6x6x6` groupshared fixed-point `int32` P2G atomics (portable across DX12 & Vulkan without float atomics).
  - Per-particle GPU `3x3` SVD (`F = U Sigma V^T`) driving 6 coupled materials:
    1. **Optical Flint Glass**: Fixed Corotated elasticity, brittle principal-stress fracture, high-dispersion Cauchy IOR, and stress birefringence.
    2. **Water**: Weakly compressible Tait EOS fluid with free surfaces and underwater caustics.
    3. **Glacial Ice**: Brittle elastoplastic solid that melts into water via grid thermal diffusion.
    4. **Snow / Translucent Wax**: Stomakhin elastoplasticity with volumetric random-walk subsurface scattering.
    5. **Hyperelastic Photoelastic Gel**: Compressible Neo-Hookean rubber displaying live stress-induced birefringence fringes under polarized light.
    6. **Molten Glass / Magma**: High-temperature thermo-viscoplastic fluid emitting Planck blackbody radiation and quenching into fractured solid glass on contact with water or ice.
- **Spectral, polarized & caustic path tracing**:
  - Sparse narrow-band SDF smoothing and smooth Cauchy stress/temperature optical fields with hierarchical coarse-bitmask brick DDA traversal.
  - 4-wavelength stratified hero-wavelength spectral transport (`380-780 nm`), Cauchy/Sellmeier dispersion, Beer-Lambert spectral absorption, and CIE 1931 XYZ to ACES filmic sRGB conversion.
  - Real-time rainbow caustics via a GPU stochastic photon spatial hash grid with temporal accumulation and sub-cell tangent filtering.
  - Stokes-Mueller Fresnel polarization (Brewster glare) and live stress-optic retardance (`Delta n = C * (sigma1 - sigma2)`) with a toggleable Virtual Crossed-Polarizer Analyzer (`O`).
  - ReSTIR DI across directional sun, optical spotlight, studio softbox, and glowing molten-glass bricks, plus multi-bounce GI, volumetric random-walk SSS, motion-vector SVGF temporal + a-trous denoising, and multi-mip HDR spectral bloom.

## Build

Requires Windows x64 with Visual Studio (C++20 toolset). `build.ps1` automatically fetches portable DXC into `tools/dxc/` and compiles all shaders to both DXIL and SPIR-V.

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1
```

## Run

- `run.bat` - interactive window using DirectX 12
- `run_vk.bat` - interactive window using Vulkan 1.3

Or invoke the binary directly:

```powershell
.\build\spectral_mpm.exe --backend dx12
.\build\spectral_mpm.exe --backend vk
```

### CLI Flags

- `--backend dx12|vk` - select GPU backend (default: `dx12`)
- `--scene 1|2|3` - starting scenario (1: Optical Shatter & Stress Lab, 2: Molten Glass & Ice Foundry, 3: Wave Tank & Submerged Crystal Caustics)
- `--particles N` - particle count (default: `1048576`, max: `4194304`)
- `--width W --height H` - window / render resolution (default: `1920x1080`)
- `--benchmark N` - headless GPU pass timing breakdown over `N` frames
- `--capture` - render 1080p PNGs of all 3 showcase scenes and key debug views into `renders/`
- `--smoketest` - headless dual-backend physics + caustic verification check
- `--vsync` - enable V-Sync

## Controls

- `WASD` / `Q` `E` / `Shift` - move camera (`Tab` toggles Fly / Orbit)
- Right-click drag / Scroll - rotate camera / zoom
- Left-click - apply active tool at GPU-picked surface point:
  - `B` - Impact Cannon / Blast
  - `L` - Thermal Torch (heats, melts ice/snow, remelts glass into glowing molten flow)
  - `K` - Cryo Beam (chills and freezes water into brittle glacial ice)
  - `M` - Material Brush (`T` or `,` `.` cycles material, `[` `]` adjusts radius)
- `1` `2` `3` - switch procedural showcase scenario
- `O` - toggle Virtual Crossed-Polarizer Analyzer (live photoelastic stress fringes)
- `G` - toggle Zero-G
- Arrow keys / `U` `J` - rotate sun azimuth and elevation
- `V` - cycle debug views (Final Spectral PT, Crossed-Polarizer Photoelasticity, Caustic Photon Map, Indirect GI + SSS, Sparse Bricks + SDF Normals, Physics Diagnostics)
- `N` - cycle Physics Diagnostics channel (Cauchy Stress / Temperature / Fracture Damage / Velocity)
- `P` pause, `R` reset scene, `H` toggle HUD, `C` or `F2` PNG screenshot, `F11` fullscreen, `Esc` quit

## Performance (RTX 5090, 1920x1080)

Measured via `--benchmark` (4 CFL-safe MLS-MPM substeps/frame, hardware 3D `R16F` narrow-band SDF, 524K spectral caustic photons/frame, 1080p hero-wavelength polarized PT + SVGF + spectral bloom + HUD):

| Workload | DX12 | Vulkan 1.3 |
|---|---:|---:|
| Scene 1 — Optical Shatter & Stress Lab (1M particles) | 6.90 ms (144.9 FPS) | 6.05 ms (165.2 FPS) |
| Scene 2 — Molten Glass & Ice Foundry (1M particles) | 6.03 ms (165.8 FPS) | 5.77 ms (173.4 FPS) |
| Scene 3 — Wave Tank & Submerged Crystals (1M particles) | 7.32 ms (136.6 FPS) | 6.48 ms (154.3 FPS) |
| Scene 1 — High-Density Stress Test (4M particles) | 14.13 ms (70.8 FPS) | 14.62 ms (68.4 FPS) |

Per-pass GPU breakdown on Scene 1 (`1,048,576` particles, `2,087` active `4x4x4` bricks, `231K` caustic photon deposits/frame):

| Pass | DX12 | Vulkan 1.3 |
|---|---:|---:|
| MPM Physics (4 substeps, 1M particles) | 2.28 ms | 2.69 ms |
| Sparse Narrow-Band SDF (`R16F` 3D) + Optical Field | 0.10 ms | 0.10 ms |
| Spectral Caustic Photon Hash Grid (524K photons) | 0.57 ms | 0.39 ms |
| Hero-Wavelength Polarized Path Tracer | 3.43 ms | 2.39 ms |
| SVGF Temporal + 3x A-Trous Denoiser | 0.43 ms | 0.40 ms |
| Spectral Bloom + Tonemap + HUD | 0.04 ms | 0.07 ms |
| **Total Frame Time** | **6.90 ms (144.9 FPS)** | **6.05 ms (165.2 FPS)** |
