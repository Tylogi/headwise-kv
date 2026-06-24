param(
  [string]$LlamaCppRoot,
  [string]$BuildDir,
  [string]$TempDir = "",
  [string]$VsDevCmd = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if (-not $LlamaCppRoot -or -not $BuildDir) {
  throw "Pass -LlamaCppRoot and -BuildDir for an existing llama.cpp checkout/build directory."
}
if (-not $TempDir) {
  $TempDir = Join-Path $Root "_build_tmp"
}
if (-not $VsDevCmd) {
  $VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  if (Test-Path $VsWhere) {
    $InstallPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($InstallPath) {
      $VsDevCmd = Join-Path $InstallPath "Common7\Tools\VsDevCmd.bat"
    }
  }
}
if (-not $VsDevCmd -or -not (Test-Path $VsDevCmd)) {
  throw "Could not find VsDevCmd.bat. Pass -VsDevCmd explicitly."
}

New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
$cmd = "call `"$VsDevCmd`" -arch=x64 -host_arch=x64 >nul && set TEMP=$TempDir&& set TMP=$TempDir&& cmake --build `"$BuildDir`" --target llama-perplexity --config Release -j 8"
& cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
  throw "Build failed with exit code $LASTEXITCODE"
}
