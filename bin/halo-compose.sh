#!/usr/bin/env bash
# Discover host GPU groups before invoking Docker Compose.
set -euo pipefail
render=${RENDER_DEVICE:-/dev/dri/renderD128}
[[ -c /dev/kfd && -c $render ]]
export KFD_GID RENDER_GID
KFD_GID=$(stat -c %g /dev/kfd)
RENDER_GID=$(stat -c %g "$render")
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
overlays=(-f "$root/compose.yaml")
if [[ $KFD_GID != "$RENDER_GID" ]]; then
    overlays+=(-f "$root/compose.gpu-groups.yaml")
fi

resolve_compose_settings() {
    local -a project_options=()
    local settings name value transport_seen=0 level_seen=0
    # Only options before the subcommand are Compose project options. A
    # service command can have its own options with the same names.
    while (( $# )); do
        case $1 in
            --ansi|--env-file|-f|--file|--parallel|--profile|--progress|--project-directory|-p|--project-name)
                if (( $# < 2 )); then
                    echo "Missing value for Compose option $1." >&2
                    return 2
                fi
                if [[ ( $1 == -f || $1 == --file ) && $2 == - ]]; then
                    echo 'Export HALO_RPC_TRANSPORT and any USB4 SELinux level when reading a Compose file from stdin.' >&2
                    return 2
                fi
                project_options+=("$1" "$2")
                shift
                ;;
            -f-|-f=-|--file=-)
                echo 'Export HALO_RPC_TRANSPORT and any USB4 SELinux level when reading a Compose file from stdin.' >&2
                return 2
                ;;
            --ansi=*|--env-file=*|-f?*|--file=*|--parallel=*|--profile=*|--progress=*|--project-directory=*|-p?*|--project-name=*)
                project_options+=("$1")
                ;;
            --all-resources|--all-resources=*|--compatibility|--compatibility=*) project_options+=("$1") ;;
            --dry-run|--dry-run=*|-h|--help) ;;
            --) break ;;
            -*) echo 'Export HALO_RPC_TRANSPORT when passing an unrecognized Compose project option.' >&2; return 2 ;;
            *) break ;;
        esac
        shift
    done
    # Ask Compose to apply its own interpolation precedence. Filter before
    # capture to keep unrelated settings and credentials out of shell output.
    if ! settings=$(docker compose "${overlays[@]}" "${project_options[@]}" config --environment </dev/null |
            awk -F= '$1 == "HALO_RPC_TRANSPORT" || $1 == "HALO_USB4_SELINUX_LEVEL"'); then
        echo 'Could not resolve Compose transport settings. Check the Compose environment or export HALO_RPC_TRANSPORT.' >&2
        return 2
    fi
    while IFS='=' read -r name value; do
        case $name in
            HALO_RPC_TRANSPORT)
                if (( transport_seen )); then
                    echo 'Compose returned ambiguous HALO_RPC_TRANSPORT settings.' >&2
                    return 2
                fi
                transport_seen=1
                transport=${value:-local}
                ;;
            HALO_USB4_SELINUX_LEVEL)
                if (( level_seen )); then
                    echo 'Compose returned ambiguous HALO_USB4_SELINUX_LEVEL settings.' >&2
                    return 2
                fi
                level_seen=1
                selinux_level=$value
                ;;
        esac
    done <<< "$settings"
}

transport=${HALO_RPC_TRANSPORT:-local}
selinux_level=${HALO_USB4_SELINUX_LEVEL:-}
if [[ ! -v HALO_RPC_TRANSPORT || ( $transport == usb4 && ! -v HALO_USB4_SELINUX_LEVEL ) ]]; then
    resolve_compose_settings "$@"
fi
case $transport in
    local|tcp|usb4) export HALO_RPC_TRANSPORT="$transport" ;;
    *) echo 'Set HALO_RPC_TRANSPORT to local, tcp, or usb4.' >&2; exit 2 ;;
esac
if [[ $transport == usb4 ]]; then
    overlays+=(-f "$root/compose.usb4.yaml")
    if [[ -n $selinux_level ]]; then
        if [[ ! $selinux_level =~ ^s0:c[0-9]+,c[0-9]+$ ]]; then
            echo 'Set HALO_USB4_SELINUX_LEVEL to the running sidecar MCS level.' >&2
            exit 2
        fi
        export HALO_USB4_SELINUX_LEVEL="$selinux_level"
        overlays+=(-f "$root/compose.usb4.selinux.yaml")
    fi
fi
exec docker compose "${overlays[@]}" "$@"
