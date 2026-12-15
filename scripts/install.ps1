[CmdletBinding()]
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "dubu\bin"),
    [string]$SrcDir = (Join-Path $env:LOCALAPPDATA "dubu\src"),
    [string]$FromSource = "",
    [ValidateSet("auto", "wgpu", "dx12", "vulkan", "cuda", "cpu")]
    [string]$Backend = "auto",
    [string]$Model = "",
    [string]$HfRepo = "",
    [switch]$NoPull,
    [switch]$NoInit,
    [switch]$AddToPath
)

$ErrorActionPreference = "Stop"
$RepoUrl = if ($env:DUBU_GIT_URL) { $env:DUBU_GIT_URL } else { "https://github.com/han-minhee/dubu-stack.git" }

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Error @"
Rust/Cargo is required to build Dubu.
Install rustup from https://rustup.rs/ or run:
  winget install Rustlang.Rustup
"@
    exit 1
}

if ($FromSource) {
    $BuildRoot = (Resolve-Path $FromSource).Path
} else {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        Write-Error "git is required to clone $RepoUrl (or pass -FromSource <path>)."
        exit 1
    }
    $Parent = Split-Path -Parent $SrcDir
    if ($Parent -and -not (Test-Path $Parent)) {
        New-Item -ItemType Directory -Force -Path $Parent | Out-Null
    }
    if (Test-Path (Join-Path $SrcDir ".git")) {
        git -C $SrcDir fetch --depth 1 origin main
        git -C $SrcDir checkout -q origin/main
    } else {
        git clone --depth 1 $RepoUrl $SrcDir
    }
    $BuildRoot = $SrcDir
}

$Feature = if ($Backend -eq "auto") { "wgpu" } else { $Backend }
$Manifest = Join-Path $BuildRoot "Cargo.toml"

Write-Host "Building dubu-cli (backend feature: $Feature)..."
if ($Feature -eq "wgpu") {
    cargo build --manifest-path $Manifest --locked --release -p dubu-cli
} else {
    cargo build --manifest-path $Manifest --locked --release -p dubu-cli --no-default-features --features $Feature
}
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$BuiltExe = Join-Path $BuildRoot "target\release\dubu.exe"
$TargetExe = Join-Path $InstallDir "dubu.exe"
Copy-Item -Force $BuiltExe $TargetExe

if ($AddToPath) {
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Segments = @()
    if ($UserPath) { $Segments = $UserPath.Split(';') | Where-Object { $_ -ne "" } }
    if ($Segments -notcontains $InstallDir) {
        $NewPath = ($Segments + $InstallDir) -join ';'
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        $env:Path = "$env:Path;$InstallDir"
        Write-Host "Added $InstallDir to your user PATH."
    }
} elseif (($env:Path.Split(';')) -notcontains $InstallDir) {
    Write-Host "Add $InstallDir to your PATH, or run with -AddToPath."
    Write-Host "  `$env:Path += `";$InstallDir`""
}

if ($NoInit) {
    Write-Host "Installed dubu to $TargetExe"
    exit 0
}

$InitArgs = @("init", "--mode", "local")
if ($NoPull) {
    $InitArgs += "--no-pull"
} else {
    $InitArgs += "--pull"
}
if ($Model) {
    $InitArgs += @("--model", $Model)
}
if ($HfRepo) {
    $InitArgs += @("--hf-repo", $HfRepo)
}

& $TargetExe @InitArgs
exit $LASTEXITCODE
