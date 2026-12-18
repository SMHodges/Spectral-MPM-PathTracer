# Spectral-MPM-PathTracer

Real-time 4K GPU multi-material thermo-mechanical MLS-MPM continuum physics engine coupled to a hero-wavelength spectral, polarized, caustic & volumetric path tracer, running natively on both DirectX 12 and Vulkan 1.3 from a single HLSL `cs_6_6` compute shader codebase with zero external C++ libraries or assets.

## Overview

- **Dual GPU backends**: native DX12 and Vulkan 1.3 compute sharing one HLSL `cs_6_6` codebase (`--backend dx12` or `--backend vk`), loading `vulkan-1.dll` dynamically via a minimal self-contained `src/vk_min.h` (no Vulkan SDK required).
- **Pure compute pipeline**: physics, sparse brick hashing, 2x super-res narrow-band SDF reconstruction, caustic & volumetric photon tracing, secondary ballistic particles, spectral path tracing, half-res volumetric raymarching, SVGF denoising, spectral bloom, and resolution-adaptive bitmap HUD all run in compute shaders; the swapchain only receives the final present copy/blit.
- **Sparse thermo-mechanical MLS-MPM (`1M-4M+` particles) + 131K secondary ballistic particles**:
  - Dynamic GPU spatial hash table + `4x4x4` sparse brick grid (`256x160x256` virtual domain) with race-free brick counting sort, indirect active-brick dispatches, tight active-MPM AABB bounds, and tiled `6x6x6` groupshared fixed-point `int32` P2G atomics (portable across DX12 & Vulkan without float atomics).
  - Per-particle GPU `3x3` SVD (`F = U Sigma V^T`), 3D Voronoi brittle cleavage planes, and 6 coupled materials:
    1. **Optical Flint Glass**: Fixed Corotated elasticity, brittle Voronoi fracture shards, high-dispersion Sellmeier IOR, and stress birefringence.
    2. **Water**: Weakly compressible Tait EOS fluid with free surfaces, breaking-wave micro-foam, spray droplets, and underwater caustics.
    3. **Glacial Ice**: Brittle elastoplastic solid that fractures and melts into water via grid thermal diffusion.
    4. **Snow / Translucent Wax**: Stomakhin elastoplasticity with volumetric random-walk subsurface scattering and crystal glints.
    5. **Hyperelastic Photoelastic Gel**: Compressible Neo-Hookean rubber displaying live stress-induced birefringence fringes under polarized light.
    6. **Molten Glass / Magma**: High-temperature thermo-viscoplastic fluid emitting Planck blackbody radiation, pouring live from a foundry crucible, spawning ember sparks and curl-noise steam plumes on contact with ice/water, and quenching into iridescent tempered glass.
- **4K Spectral, Polarized, Caustic & Volumetric Path Tracing**:
  - **2x Super-Res `512x320x512` `R16F` 3D SDF**: anisotropic particle splatting + `10x10x10` crack-preserving bilateral filter + `12x12x12` shared-memory dual-pass liquid-mirror smoothing (keeps glass/ice prisms & Voronoi shards razor-sharp while smoothing water, snow, and molten streams) with sparse previous-brick clear.
  - **Zero-grain spectral transport & optics**: deterministic primary Fresnel reflection/refraction split, rich procedural studio HDRI softboxes/sky dome, 4-wavelength stratified spectral transport (`380-780 nm`), deterministic 3-wavelength Sellmeier chromatic prism exit splitting, Airy thin-film interference (AR coatings & temperature-driven tempered obsidian), Beer-Lambert absorption, and CIE 1931 XYZ to ACES filmic sRGB conversion.
  - **Real-time 1M caustics & 3D volumetric photon shafts**: 1,048,576 spectral photons/frame with 2x2 bilinear tangent splatting and density-adaptive sparse-cell filtering deposit noise-free rainbow caustics AND scatter into a `160x96x160` `RGBA16F` 3D volume grid for floating rainbow laser shafts, Snell-refracted underwater sunbeam god-rays, and firelit quench steam.
  - **Stokes-Mueller polarization & Magic-Lens Polariscope (`O`)**: cycles `OFF` -> interactive circular **Magic-Lens Polariscope** (reveals live Cauchy stress birefringence inside a physical analyzer ring) -> `FULL` crossed-polarizer view.
  - **4K clarity & 360-degree 3D architecture**: full enclosed procedural rooms (cast-concrete lab with 3D elevated Thorlabs optical table, pneumatic legs, thick machined mirror housing & recessed frosted studio light bays; carved basalt foundry chamber; sunlit travertine gallery atrium) with analytic 4K PBR normal/roughness maps (countersunk M6 holes, grout bevels, formwork panel reveals).
  - **Albedo-demodulated 4K SVGF + CAS + ReSTIR DI**: 5-candidate ReSTIR direct lighting over sun, collimator beam, studio softboxes, and live molten-glass bricks, plus multi-bounce GI and volumetric SSS. Pure irradiance is denoised separately via motion-vector SVGF (`step = 1, 3, 6`) while specular/caustics pass untouched at native 4K before albedo re-modulation, restrained HDR bloom, and zero-ringing 5-tap CAS sharpening.

## Build

Requires Windows x64 with Visual Studio (C++20 toolset). `build.ps1` automatically fetches portable DXC into `tools/dxc/` and compiles all 22 compute shaders to both DXIL and SPIR-V.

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
- `--width W --height H` - render resolution (default: `3840x2160` 4K headless; windowed mode auto-fits desktop unless specified)
- `--benchmark N` - headless GPU pass timing breakdown over `N` frames (defaults to 4K)
- `--capture` - render native 4K PNGs of all 3 showcase scenes, Magic-Lens Polariscope, and debug views into `renders/`
- `--record N` - render an `N`-frame orbiting sequence to `renders/seq_XXXX.png`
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
- `O` - cycle Polariscope mode (`OFF` -> cursor-following `Magic-Lens` -> `FULL` Crossed-Polarizer)
- `Z` or `Space` - toggle `0.15x` Bullet-Time slow motion
- `G` - toggle Zero-G
- Arrow keys / `U` `J` - rotate sun azimuth and elevation
- `V` - cycle debug views (Final Spectral PT, Crossed-Polarizer Photoelasticity, Caustic Photon Map, Indirect GI + SSS, Sparse Bricks + SDF Normals, Physics Diagnostics)
- `N` - cycle Physics Diagnostics channel (Cauchy Stress / Temperature / Fracture Damage / Velocity)
- `P` pause, `R` reset scene, `H` toggle HUD, `C` or `F2` PNG screenshot, `F11` fullscreen, `Esc` quit

## Performance (RTX 5090, Native 4K `3840x2160`)

Measured via `--benchmark 60` at native 4K (`3840x2160`, 5 MLS-MPM substeps/frame, `512x320x512` material-adaptive `R16F` SDF, 1M bilinear-splat spectral caustic + volumetric photons, 131K secondary particles, full 360-degree architectural rooms, 4K albedo-demodulated SVGF + PBR normals + CAS):

| Workload | DX12 | Vulkan 1.3 |
|---|---:|---:|
| Scene 1 — Optical Shatter & Stress Lab (4K, 1M particles) | 13.92 ms (71.8 FPS) | 11.87 ms (84.3 FPS) |
| Scene 2 — Molten Glass & Ice Foundry (4K, 1M particles) | 11.32 ms (88.3 FPS) | 11.72 ms (85.3 FPS) |
| Scene 3 — Wave Tank & Submerged Crystals (4K, 1M particles) | 10.63 ms (94.1 FPS) | 10.46 ms (95.6 FPS) |

Per-pass native 4K GPU breakdown on Scene 3 (`1,048,576` particles, `7,046` active `4x4x4` bricks on both backends, `527K` caustic deposits/frame):

| Pass | DX12 | Vulkan 1.3 |
|---|---:|---:|
| MPM Physics (5 substeps, 1M particles) | 2.91 ms | 3.49 ms |
| 512x320x512 Liquid-Mirror / Crystal SDF Recon | 0.67 ms | 0.65 ms |
| 1M Caustic Photons + 3D Volume + SecP | 0.67 ms | 0.72 ms |
| 4K Deterministic-Fresnel Spectral Path Tracer | 4.36 ms | 3.55 ms |
| Half-Res VolMarch + Secondary Particle Streaks | 0.21 ms | 0.22 ms |
| 4K Albedo-Demodulated SVGF (Temporal + 3x A-Trous) | 1.62 ms | 1.64 ms |
| 4K Bloom + CAS + Tonemap + HUD | 0.21 ms | 0.24 ms |
| **Total 4K Frame Time** | **10.63 ms (94.1 FPS)** | **10.46 ms (95.6 FPS)** |
