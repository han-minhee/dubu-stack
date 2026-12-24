"""Exercise both installers with inert release files and no network."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

root = Path(__file__).resolve().parent
bash = shutil.which("bash") if os.name != "nt" else "C:/Program Files/Git/bin/bash.exe"
payload = b"installer fixture"
shell = r'''
uname() { if [[ "$1" == -s ]]; then echo "$OS_NAME"; else echo "$ARCH"; fi; }
curl() {
    while [[ $1 != https:* ]]; do shift; done
    [[ $1 == https://github.com/han-minhee/dubu-stack/releases/download/v0.1.0/* ]] || exit 90
    cp "./@{1##*/}" "$3"
}
source "$SCRIPT" --dir bin --backend "$FEATURE" --no-init
'''.replace("@{", "$" + "{")
powershell = r'''
function Invoke-WebRequest {
    param([switch]$UseBasicParsing, $Uri, $OutFile)
    $path = Join-Path $PWD (Split-Path $Uri -Leaf)
    if ($OutFile) { Copy-Item -LiteralPath $path -Destination $OutFile }
    else { @{ Content = Get-Content -Raw -LiteralPath $path } }
}
& $env:SCRIPT -InstallDir "$PWD/bin" -NoInit -Backend $env:FEATURE
'''


def test(target, backend, system, arch):
    windows = system == "Windows"
    binary = "dubu.exe" if windows else "dubu"
    stem = f"dubu-v0.1.0-{target}-{backend}"
    name = stem + (".zip" if windows else ".tar.gz")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base / binary).write_bytes(payload)
        archive = base / name
        if windows:
            with zipfile.ZipFile(archive, "w") as z:
                z.write(base / binary, f"{stem}/{binary}")
            command = ["pwsh", "-NoProfile", "-Command", powershell]
        else:
            with tarfile.open(archive, "w:gz") as z:
                z.add(base / binary, f"{stem}/{binary}")
            command = [bash, "-c", shell]
        env = dict(os.environ, FEATURE=backend, OS_NAME=system, ARCH=arch,
                   SCRIPT=(root / ("install.ps1" if windows else "install.sh")).as_posix())
        if windows:
            # Simulate both Windows runner architectures without executing a binary.
            script = base / "install.ps1"
            lookup = "[System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()"
            original = Path(env["SCRIPT"]).read_text()
            if original.count(lookup) != 1:
                raise SystemExit("review Windows architecture detection")
            script.write_text(original.replace(lookup, repr(arch)))
            env["SCRIPT"] = str(script)
        sha = hashlib.sha256(archive.read_bytes()).hexdigest()
        installed = base / "bin" / binary
        for checksum, success in [(sha, True), ("0"*64, False), (sha, True)]:
            (base / "SHA256SUMS.txt").write_text(f"{checksum}  {name}\n")
            if not success:
                installed.write_bytes(b"existing installation")
            expected = payload if success else b"existing installation"
            result = subprocess.run(command, cwd=tmp, env=env, capture_output=True, text=True)
            if (result.returncode == 0) != success or installed.read_bytes() != expected:
                raise SystemExit(f"{name}: {result.stdout} {result.stderr}")
        print(name, "passed")


for target, system, arch, features in [
    ("x86_64-unknown-linux-gnu", "Linux", "x86_64", ["wgpu", "hip", "cpu", "cuda"]),
    ("aarch64-unknown-linux-gnu", "Linux", "aarch64", ["wgpu", "cpu"]),
    ("aarch64-apple-darwin", "Darwin", "arm64", ["metal-native", "cpu"]),
]:
    for feature in features:
        test(target, feature, system, arch)
if os.name == "nt":
    for feature in ["wgpu", "cuda", "cpu"]:
        test("x86_64-pc-windows-msvc", feature, "Windows", "X64")
    test("aarch64-pc-windows-msvc", "wgpu", "Windows", "Arm64")
