param(
    [switch]$ShadersOnly,
    [switch]$DebugBuild,
    [switch]$Ansi
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# download portable DXC if missing
$dxc = Join-Path $root 'tools\dxc\bin\x64\dxc.exe'
if (-not (Test-Path $dxc)) {
    Write-Host 'downloading portable DXC into tools/dxc...'
    New-Item -ItemType Directory -Force -Path (Join-Path $root 'tools\dxc') | Out-Null
    $headers = @{ 'User-Agent' = 'spectral-mpm-build' }
    if ($env:GITHUB_TOKEN) {
        $headers['Authorization'] = "Bearer $($env:GITHUB_TOKEN)"
    }
    $rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/microsoft/DirectXShaderCompiler/releases/latest' -Headers $headers
    $asset = $rel.assets | Where-Object { $_.name -match '^dxc_.*\.zip$' } | Select-Object -First 1
    if (-not $asset) { throw 'failed to locate DXC windows zip release' }
    $zip = Join-Path $root 'tools\dxc\dxc.zip'
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zip -UseBasicParsing
    Expand-Archive -Path $zip -DestinationPath (Join-Path $root 'tools\dxc') -Force
    Remove-Item $zip -Force
}

$dxilDir = Join-Path $root 'build\dxil'
$spvDir  = Join-Path $root 'build\spv'
$objDir  = Join-Path $root 'build\obj'
New-Item -ItemType Directory -Force -Path $dxilDir, $spvDir, $objDir | Out-Null

# compile all HLSL compute shaders to DXIL + SPIR-V
$shaderFiles = Get-ChildItem -Path (Join-Path $root 'shaders') -Filter '*.hlsl' -ErrorAction SilentlyContinue
$incDir = Join-Path $root 'shaders'
foreach ($sf in $shaderFiles) {
    $base = $sf.BaseName
    $dxilOut = Join-Path $dxilDir "$base.dxil"
    $spvOut  = Join-Path $spvDir  "$base.spv"

    Write-Host "compiling $base.hlsl -> DXIL + SPIR-V"
    & $dxc -T cs_6_6 -E main -O3 -WX -HV 2021 -I $incDir -Fo $dxilOut $sf.FullName
    if ($LASTEXITCODE -ne 0) { throw "DXIL compile failed for $($sf.Name)" }

    & $dxc -T cs_6_6 -E main -O3 -WX -HV 2021 -spirv '-fspv-target-env=vulkan1.3' -fvk-use-dx-layout `
        -fvk-b-shift 0 0 -fvk-t-shift 10 0 -fvk-u-shift 40 0 -fvk-s-shift 70 0 `
        -I $incDir -Fo $spvOut $sf.FullName
    if ($LASTEXITCODE -ne 0) { throw "SPIR-V compile failed for $($sf.Name)" }
}

if ($ShadersOnly) {
    Write-Host 'shader build complete'
    exit 0
}

# locate MSVC x64 toolset via vswhere
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw 'vswhere.exe not found' }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $vsPath) { throw 'Visual Studio C++ x64 toolset not found' }
$vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'

$cppFiles = Get-ChildItem -Path (Join-Path $root 'src') -Filter '*.cpp' | ForEach-Object { "`"$($_.FullName)`"" }
if (-not $cppFiles) { throw 'no C++ source files found in src/' }

$optFlags = if ($DebugBuild) { '/Od /Zi /RTC1 /MDd' } else { '/O2 /Oi /Ot /GL /MT /DNDEBUG' }
$uniFlags = if ($Ansi) { '' } else { '/DUNICODE /D_UNICODE' }
$linkOpt  = if ($DebugBuild) { '/DEBUG' } else { '/LTCG /OPT:REF /OPT:ICF' }
$exeOut   = Join-Path $root 'build\spectral_mpm.exe'

$clCmd = "call `"$vcvars`" >nul && cl.exe /nologo /std:c++20 /EHsc /W4 /WX /permissive- /utf-8 $optFlags $uniFlags /I`"$root\src`" /Fo`"$objDir\\`" /Fe`"$exeOut`" $($cppFiles -join ' ') /link $linkOpt d3d12.lib dxgi.lib user32.lib gdi32.lib shell32.lib"

Write-Host 'building spectral_mpm.exe...'
cmd.exe /c $clCmd
if ($LASTEXITCODE -ne 0) { throw 'C++ build failed' }
Write-Host "build succeeded: $exeOut"
