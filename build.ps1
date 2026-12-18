param([string]$Architecture = "native")
$ErrorActionPreference = "Stop"
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $locator = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $install = & $locator -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$install) { throw 'Install the Visual Studio C++ tools first' }
    & "$install\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    $env:PATH = "$install\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;$env:PATH"
}
$build = Join-Path $PSScriptRoot 'build'
cmake -S $PSScriptRoot -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=$Architecture"
if ($LASTEXITCODE) { throw 'Configure failed' }
cmake --build $build --parallel
if ($LASTEXITCODE) { throw 'Build failed' }
ctest --test-dir $build --output-on-failure
if ($LASTEXITCODE) { throw 'Test failed' }
