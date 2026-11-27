#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
    echo 'Run this check on the Linux Halo host.' >&2
    exit 2
fi
render=${RENDER_DEVICE:-/dev/dri/renderD128}
[[ $render =~ ^/dev/dri/renderD[0-9]+$ ]]
node=${render##*/}
sys=/sys/class/drm/$node/device
[[ -c /dev/kfd && -c $render && -r $sys/mem_info_gtt_total ]]
[[ $(cat "$sys/vendor") == 0x1002 ]]
[[ $(basename "$(readlink "$sys/driver")") == amdgpu ]]
module=$(modinfo -n amdgpu 2>/dev/null || true)
if [[ $module == */updates/dkms/* || $module == */extra/* ]]; then
    echo 'Unexpected amdgpu module location. Use the distro inbox driver.' >&2
    exit 1
fi
page_size=$(getconf PAGESIZE)
mem_kib=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
gtt=$(cat "$sys/mem_info_gtt_total")
total_bytes=$((mem_kib * 1024))
target_pages=$((total_bytes * 88 / 100 / page_size))
printf 'Kernel %s\nGPU device %s\nInbox driver %s\n' "$(uname -r)" "$render" "$module"
printf 'KFD_GID=%s\nRENDER_GID=%s\n' "$(stat -c %g /dev/kfd)" "$(stat -c %g "$render")"
printf 'GTT bytes %s, %s%% of OS-visible RAM\n' "$gtt" "$((gtt * 100 / total_bytes))"
printf 'TTM pages_limit preview %s (%s-byte pages)\n' "$target_pages" "$page_size"
for path in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    if grep -qx "drm_render_minor ${node#renderD}" "$path"; then
        awk '/^(gfx_target_version|cwsr_size) /' "$path"
    fi
done
find /dev -maxdepth 1 -name 'tbstream*' -printf 'USB4STREAM device %f\n'
if command -v usb4-rdma-ctl >/dev/null; then
    usb4-rdma-ctl doctor
elif command -v usb4-rdma-daemon >/dev/null; then
    usb4-rdma-daemon doctor
fi
if (( $# == 0 )); then exit 0; fi
[[ $# == 1 && $1 == --write-ttm && $EUID == 0 ]]
[[ -r /sys/module/ttm/parameters/pages_limit ]]
config=/etc/modprobe.d/90-halo-llm-ttm.conf
if grep -sHE '^[[:space:]]*options[[:space:]]+ttm([[:space:]]|$)' /etc/modprobe.d/*.conf /usr/lib/modprobe.d/*.conf; then
    echo 'Review the existing TTM policy before writing a new setting.' >&2
    exit 1
fi
(
    umask 022
    set -o noclobber
    printf 'options ttm pages_limit=%s\n' "$target_pages" > "$config"
)
printf 'Wrote %s. Schedule initramfs regeneration and a reboot separately.\n' "$config"
