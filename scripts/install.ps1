[CmdletBinding()]
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "dubu\bin"),
    [string]$SrcDir = (Join-Path $env:LOCALAPPDATA "dubu\src"),
    [switch]$Source,
    [ValidatePattern('^v[0-9]+\.[0-9]+\.[0-9]+$')]
    [string]$Version = "v0.1.0",
    [string]$FromSource = "",
    [ValidateSet("auto", "wgpu", "vulkan", "cuda", "cpu")]
    [string]$Backend = "auto",
    [string]$Model = "",
    [string]$HfRepo = "",
    [switch]$NoPull,
    [switch]$NoInit,
    [switch]$AddToPath,
    [switch]$CheckDeps,
    [switch]$InstallDeps,
    [switch]$NoAutoDeps
)

$ErrorActionPreference = "Stop"
$RepoUrl = if ($env:DUBU_GIT_URL) { $env:DUBU_GIT_URL } else { "https://github.com/han-minhee/dubu-stack.git" }
$Feature = if ($Backend -eq "auto") { "wgpu" } else { $Backend.ToLowerInvariant() }
$script:MissingRequired = 0

function Write-DepOk([string]$Message) {
    Write-Host "  [ok     ] $Message"
}

function Write-DepWarn([string]$Message, [string]$Fix = "") {
    Write-Host "  [warn   ] $Message"
    if ($Fix) { Write-Host "            fix: $Fix" }
}

function Write-DepMissing([string]$Message, [string]$Fix = "") {
    Write-Host "  [missing] $Message"
    if ($Fix) { Write-Host "            fix: $Fix" }
    $script:MissingRequired++
}

function Test-MsvcLinker {
    $linkCmd = Get-Command link.exe -ErrorAction SilentlyContinue
    if ($linkCmd -and $linkCmd.Source -like "*MSVC*") {
        return $linkCmd.Source
    }
    $clCmd = Get-Command cl.exe -ErrorAction SilentlyContinue
    if ($clCmd) {
        return $clCmd.Source
    }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if (-not $vsPath) {
            $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath 2>$null
        }
        if ($vsPath) {
            return $vsPath
        }
    }
    foreach ($root in @("C:\Program Files\Microsoft Visual Studio", "C:\Program Files (x86)\Microsoft Visual Studio")) {
        if (Test-Path $root) {
            $vc = Get-ChildItem -Path $root -Directory -Recurse -Depth 3 -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match '\\VC\\Tools\\MSVC$' } |
                Select-Object -First 1
            if ($vc) { return $vc.FullName }
        }
    }
    return $null
}

function Test-WindowsNpuDeps {
    Write-Host ""
    Write-Host "NPU runtime (optional):"

    $qnnSeen = [bool]$env:QNN_SDK_ROOT
    $intelSeen = [bool]$env:OPENVINO_DIR
    $amdSeen = [bool]($env:XILINX_XRT -or $env:RYZEN_AI_INSTALLATION_PATH)

    $qnnDlls = @()
    $intelDlls = @()
    $amdDlls = @()

    if ($env:QNN_SDK_ROOT) {
        foreach ($sub in @("lib\aarch64-windows-msvc\QnnHtp.dll", "lib\arm64x-windows-msvc\QnnHtp.dll", "lib\x86_64-windows-msvc\QnnHtp.dll")) {
            $p = Join-Path $env:QNN_SDK_ROOT $sub
            if (Test-Path $p) { $qnnDlls += $p }
        }
    }
    if ($env:OPENVINO_DIR) {
        foreach ($sub in @("runtime\bin\intel64\Release\openvino_c.dll", "bin\openvino_c.dll", "openvino_c.dll")) {
            $p = Join-Path $env:OPENVINO_DIR $sub
            if (Test-Path $p) { $intelDlls += $p }
        }
    }
    foreach ($root in @($env:XILINX_XRT, $env:RYZEN_AI_INSTALLATION_PATH)) {
        if ($root) {
            foreach ($sub in @("xrt_coreutil.dll", "bin\xrt_coreutil.dll", "lib\xrt_coreutil.dll")) {
                $p = Join-Path $root $sub
                if (Test-Path $p) { $amdDlls += $p }
            }
        }
    }

    if (Test-Path "C:\Windows\System32\QnnHtp.dll") { $qnnDlls += "C:\Windows\System32\QnnHtp.dll" }
    if (Test-Path "C:\Windows\System32\ze_intel_vpu.dll") { $intelDlls += "C:\Windows\System32\ze_intel_vpu.dll" }
    if (Test-Path "C:\Windows\System32\ze_loader.dll") { $intelDlls += "C:\Windows\System32\ze_loader.dll" }
    if (Test-Path "C:\Windows\System32\AMD\xrt_coreutil.dll") { $amdDlls += "C:\Windows\System32\AMD\xrt_coreutil.dll" }

    $driverRepo = "C:\Windows\System32\DriverStore\FileRepository"
    if (Test-Path $driverRepo) {
        $dirs = Get-ChildItem -Path $driverRepo -Directory -ErrorAction SilentlyContinue
        foreach ($d in $dirs) {
            $n = $d.Name.ToLowerInvariant()
            if ($n.StartsWith("qcnspmcdm") -or $n.StartsWith("microsofteffectpack") -or $n.StartsWith("voiceassistantdriver")) {
                $qnnSeen = $true
                $found = Get-ChildItem -Path $d.FullName -Filter "QnnHtp.dll" -Recurse -Depth 2 -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($found) { $qnnDlls += $found.FullName }
            } elseif ($n.StartsWith("npu") -or $n.StartsWith("ivpu") -or $n.StartsWith("intel_vpu") -or $n.StartsWith("mup")) {
                $intelSeen = $true
                $found = Get-ChildItem -Path $d.FullName -Include "ze_intel_vpu.dll", "ze_loader.dll", "openvino_c.dll" -Recurse -Depth 1 -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($found) { $intelDlls += $found.FullName }
            } elseif ($n.StartsWith("amdipu") -or $n.StartsWith("amdxdna")) {
                $amdSeen = $true
                $found = Get-ChildItem -Path $d.FullName -Filter "xrt_coreutil.dll" -Recurse -Depth 1 -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($found) { $amdDlls += $found.FullName }
            }
        }
    }

    $reported = 0
    if ($qnnDlls.Count -gt 0) {
        Write-DepOk "Qualcomm Hexagon NPU ($($qnnDlls[0]))"
        $reported++
    } elseif ($qnnSeen -or $env:PROCESSOR_ARCHITECTURE -eq "ARM64") {
        Write-DepWarn "Qualcomm Hexagon QnnHtp.dll not found" `
            "Run 'dubu doctor --fix deps' or set QNN_SDK_ROOT (QnnHtp.dll)"
        $reported++
    }

    if ($intelDlls.Count -gt 0) {
        Write-DepOk "Intel NPU runtime ($($intelDlls[0]))"
        $reported++
    } elseif ($intelSeen) {
        Write-DepWarn "Intel NPU driver folder found, but ze_intel_vpu.dll / openvino_c.dll missing" `
            "Run 'dubu doctor --fix deps' to install minimal OpenVINO runtime"
        $reported++
    }

    if ($amdDlls.Count -gt 0) {
        Write-DepOk "AMD XDNA XRT runtime ($($amdDlls[0]))"
        $reported++
    } elseif ($amdSeen) {
        Write-DepWarn "AMD XDNA driver folder found, but xrt_coreutil.dll missing" `
            "Install AMD Ryzen AI driver or set RYZEN_AI_INSTALLATION_PATH / XILINX_XRT"
        $reported++
    }

    if ($reported -eq 0) {
        Write-DepWarn "No NPU runtime detected on Windows; GPU inference will run without NPU offload"
    }
}

function Invoke-DepCheck {
    $script:MissingRequired = 0
    $arch = if ($env:PROCESSOR_ARCHITECTURE) { $env:PROCESSOR_ARCHITECTURE } else { "AMD64" }
    Write-Host "Dubu dependency check (windows / $arch, backend: $Feature)"
    Write-Host ""
    Write-Host "Build tools (required):"

    if ((Get-Command cargo -ErrorAction SilentlyContinue) -and (Get-Command rustc -ErrorAction SilentlyContinue)) {
        $rver = (& rustc --version)
        Write-DepOk "cargo / rustc ($rver)"
    } else {
        Write-DepMissing "Rust / Cargo not found" "winget install Rustlang.Rustup"
    }

    if ($FromSource) {
        if (Test-Path (Join-Path $FromSource "Cargo.toml")) {
            Write-DepOk "local source ($FromSource)"
        } else {
            Write-DepMissing "Cargo.toml not found in -FromSource $FromSource"
        }
    } else {
        if (Get-Command git -ErrorAction SilentlyContinue) {
            Write-DepOk "git ($((& git --version)))"
        } else {
            Write-DepMissing "git not found" "winget install Git.Git"
        }
    }

    $msvc = Test-MsvcLinker
    if ($msvc) {
        Write-DepOk "MSVC C++ build tools ($msvc)"
    } else {
        Write-DepMissing "MSVC C++ build tools not found (needed by Rust linker)" `
            "winget install Microsoft.VisualStudio.2022.BuildTools (Desktop development with C++)"
    }

    Write-Host ""
    Write-Host "GPU backend ($Feature):"
    switch ($Feature) {
        { $_ -eq "wgpu" -or $_ -eq "vulkan" } {
            try {
                $gpus = (Get-CimInstance Win32_VideoController -ErrorAction Stop | Select-Object -ExpandProperty Name) -join ", "
                if ($gpus) {
                    Write-DepOk "Display adapter(s): $gpus"
                } else {
                    Write-DepWarn "No display adapters reported"
                }
            } catch {
                Write-DepWarn "Could not query display adapters; wgpu uses DX12/Vulkan drivers"
            }
            if ($Feature -eq "vulkan") {
                if (Test-Path "C:\Windows\System32\vulkan-1.dll") {
                    Write-DepOk "Vulkan loader (vulkan-1.dll)"
                } else {
                    Write-DepWarn "C:\Windows\System32\vulkan-1.dll not found for -Backend vulkan"
                }
            }
        }
        "cuda" {
            if (Get-Command nvcc -ErrorAction SilentlyContinue) {
                Write-DepOk "CUDA toolkit (nvcc)"
            } else {
                Write-DepMissing "nvcc not found for -Backend cuda" "Install NVIDIA CUDA toolkit"
            }
            if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
                Write-DepOk "NVIDIA driver (nvidia-smi)"
            } else {
                Write-DepWarn "nvidia-smi not found"
            }
        }
        "cpu" {
            Write-DepOk "CPU backend (no GPU driver required)"
        }
    }

    Test-WindowsNpuDeps
}

function Install-Release {
    $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    switch ($arch) {
        'X64' { $triple = 'x86_64-pc-windows-msvc' }
        'Arm64' { $triple = 'aarch64-pc-windows-msvc' }
        default { throw 'Unsupported platform. Use -Source.' }
    }
    if ($Feature -eq 'vulkan' -or ($arch -eq 'Arm64' -and $Feature -ne 'wgpu')) {
        throw 'This backend has no prebuilt binary. Use -Backend wgpu or -Source.'
    }
    $stem = "dubu-$Version-$triple-$Feature"
    $base = "https://github.com/han-minhee/dubu-stack/releases/download/$Version"
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $tmp = Join-Path $InstallDir ([guid]::NewGuid().ToString())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    $zip = Join-Path $tmp 'archive.zip'
    $exe = Join-Path $tmp 'dubu.exe'
    try {
        $sums = (Invoke-WebRequest -UseBasicParsing -Uri "$base/SHA256SUMS.txt").Content
        if ($sums -is [byte[]]) { $sums = [Text.Encoding]::UTF8.GetString($sums) }
        $lines = @($sums -split "\r?\n" | Where-Object { $_ -cmatch "^[a-f0-9]{64}  $([regex]::Escape($stem))\.zip$" })
        if ($lines.Count -ne 1) { throw 'Missing or duplicate checksum. Use -Source if unpublished.' }
        Invoke-WebRequest -UseBasicParsing -Uri "$base/$stem.zip" -OutFile $zip
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $lines[0].Substring(0,64)) {
            throw 'SHA-256 mismatch'
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [IO.Compression.ZipFile]::OpenRead($zip)
        try {
            $entries = @($archive.Entries | Where-Object { $_.FullName.Replace('\','/') -ceq "$stem/dubu.exe" })
            if ($entries.Count -ne 1 -or !$entries[0].Length) { throw 'Invalid executable entry' }
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entries[0], $exe)
        } finally { $archive.Dispose() }
        if ([IO.File]::Exists($TargetExe)) {
            [IO.File]::Replace($exe, $TargetExe, (Join-Path $tmp 'old.exe'))
        } else {
            [IO.File]::Move($exe, $TargetExe)
        }
    } finally {
        foreach ($file in @($zip, $exe, (Join-Path $tmp 'old.exe'))) {
            if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file -Force }
        }
        [IO.Directory]::Delete($tmp)
    }
}

function Install-WindowsBuildDeps {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Write-Warning "winget not found; install Rust, Git, and MSVC Build Tools manually."
        return
    }
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        winget install --id Rustlang.Rustup -e --accept-package-agreements --accept-source-agreements
    }
    if (-not $FromSource -and -not (Get-Command git -ErrorAction SilentlyContinue)) {
        winget install --id Git.Git -e --accept-package-agreements --accept-source-agreements
    }
    if (-not (Test-MsvcLinker)) {
        winget install --id Microsoft.VisualStudio.2022.BuildTools -e --accept-package-agreements --accept-source-agreements --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
    }
}

$TargetExe = Join-Path $InstallDir "dubu.exe"
if ($Source -or $FromSource -or $CheckDeps -or $InstallDeps -or $PSBoundParameters.ContainsKey('SrcDir')) {
    if ($InstallDeps) {
        Install-WindowsBuildDeps
    }
    Invoke-DepCheck

    if ($CheckDeps) {
        Write-Host ""
        if ($script:MissingRequired -gt 0) {
            Write-Error "Missing $($script:MissingRequired) required build dependencies."
            exit 1
        }
        Write-Host "All required build dependencies are ready."
        exit 0
    }

    if ($script:MissingRequired -gt 0) {
        Write-Error "Cannot build Dubu until the required dependencies above are installed."
        exit 1
    }

    if ($FromSource) {
        $BuildRoot = (Resolve-Path $FromSource).Path
    } else {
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

    $Manifest = Join-Path $BuildRoot "Cargo.toml"

    Write-Host ""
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
    Copy-Item -Force $BuiltExe $TargetExe

} else {
    Install-Release
}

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

if ($NoInit -or (-not ($Model -or $HfRepo -or $NoPull))) {
    if (-not $NoInit -and -not $NoAutoDeps) {
        try { & $TargetExe doctor --fix deps *> $null } catch { }
    }
    Write-Host "Installed dubu to $TargetExe"
    exit 0
}

$InitArgs = @()
if ($HfRepo) {
    $InitArgs += @("-s", "hub.repo=$HfRepo")
}
$InitArgs += "init"
if ($Model) {
    $InitArgs += $Model
}
if (-not $NoPull) {
    $InitArgs += "--pull"
}
if ($NoAutoDeps) {
    $InitArgs += "--no-auto-deps"
}

"" | & $TargetExe @InitArgs
exit $LASTEXITCODE
