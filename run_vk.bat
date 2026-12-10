@echo off
cd /d "%~dp0"
if not exist "build\spectral_mpm.exe" (
    powershell -ExecutionPolicy Bypass -File build.ps1
    if errorlevel 1 exit /b %errorlevel%
)
"build\spectral_mpm.exe" --backend vk %*
