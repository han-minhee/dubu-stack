#!/bin/sh
set -eu
# Prefer the same ROCm release scoped to gfx1151 on runners with limited disk.
if test -x /opt/rocm/llvm/bin/clang++; then
    exit 0
fi
install -d -m0755 /etc/apt/keyrings
curl --fail --silent --show-error --location \
    https://stable.repo.amd.com/rocm/gpg/packages.gpg -o /tmp/amdrocm.asc
printf '%s  %s\n' 090a4bf906822c5eb450ae8024b728b9281f2fccb0304641eb75018e4ec6a6dd /tmp/amdrocm.asc | sha256sum -c -
gpg --dearmor -o /etc/apt/keyrings/amdrocm.gpg /tmp/amdrocm.asc
rm -f /tmp/amdrocm.asc
cat > /etc/apt/sources.list.d/amdrocm.sources <<'APT'
Types: deb
URIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/
Suites: stable
Components: main
Architectures: amd64
Signed-By: /etc/apt/keyrings/amdrocm.gpg
APT
ROCM_SERIES="${ROCM_SERIES:-10.2}"
ROCM_VERSION="${ROCM_VERSION:-10.2.0-2}"

apt-update.sh
apt-get install -y --no-install-recommends \
    "amdrocm${ROCM_SERIES}-gfx1151=${ROCM_VERSION}" \
    "amdrocm-core-dev${ROCM_SERIES}-gfx1151=${ROCM_VERSION}"
rm -rf /var/lib/apt/lists/*
test -x /opt/rocm/llvm/bin/clang++
