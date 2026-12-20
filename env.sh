# Environment for building/running cobble with the OpenVINO backend.
# Usage: source env.sh
#
# OpenVINO runtime comes from a sudo-free pip install:
#   python3 -m venv ~/.venvs/openvino && ~/.venvs/openvino/bin/pip install openvino
# plus unversioned .so symlinks next to the versioned libraries (needed for
# build-time linking):
#   cd ~/.venvs/openvino/lib/python3.12/site-packages/openvino/libs
#   for f in *.so.*; do ln -sf "$f" "${f%.*}"; done
# openvino-rs's finder locates the runtime through LD_LIBRARY_PATH.

_OV_LIBS="$HOME/.venvs/openvino/lib/python3.12/site-packages/openvino/libs"
if [ -d "$_OV_LIBS" ]; then
    export LD_LIBRARY_PATH="$_OV_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
    echo "warning: OpenVINO libs not found at $_OV_LIBS" >&2
fi
unset _OV_LIBS

# hf-hub cache (the default ~/.cache/huggingface is not writable on this host).
export HF_HOME="$HOME/.cache/cobble-hf"
