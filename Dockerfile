FROM ubuntu@sha256:78d4744ead1f5b19b04d0df558ab182a5300903900755e515b2ca4d10eb2044d
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

ARG COMFYUI_REVISION=a277b5bf213e8a44fa34817b7770b54f86ef4cea
ARG COMFYUI_GGUF_REVISION=3ae2b682c5fdb77609171ceb66cc93f18b976ba1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl git python3-venv python3-dev gcc libc6-dev \
        libgomp1 libnuma1 libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/comfy-env

ENV PATH=/opt/comfy-env/bin:${PATH}

RUN pip install --no-cache-dir --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    'torch[device-gfx1151]==2.14.0+rocm10.1.0' \
    'torchvision[device-gfx1151]==0.29.0a0+rocm10.1.0' \
    'torchaudio==2.11.0.3+rocm10.1.0'

WORKDIR /app
RUN git init /app/ComfyUI \
    && git -C /app/ComfyUI fetch --depth 1 https://github.com/Comfy-Org/ComfyUI.git "${COMFYUI_REVISION}" \
    && git -C /app/ComfyUI checkout --detach "${COMFYUI_REVISION}" \
    && git init /app/ComfyUI/custom_nodes/ComfyUI-GGUF \
    && git -C /app/ComfyUI/custom_nodes/ComfyUI-GGUF fetch --depth 1 https://github.com/city96/ComfyUI-GGUF.git "${COMFYUI_GGUF_REVISION}" \
    && git -C /app/ComfyUI/custom_nodes/ComfyUI-GGUF checkout --detach "${COMFYUI_GGUF_REVISION}"

WORKDIR /app/ComfyUI
RUN python -c 'from importlib.metadata import version; print("torch==" + version("torch"))' > /tmp/torch-constraint \
    && pip install --no-cache-dir -c /tmp/torch-constraint -r requirements.txt \
    && pip install --no-cache-dir -c /tmp/torch-constraint -r custom_nodes/ComfyUI-GGUF/requirements.txt \
    && pip check \
    && rm -f /tmp/torch-constraint

RUN python -c 'from importlib.metadata import version; import torch; assert version("rocm") == "10.1.0" and torch.__version__.endswith("+rocm10.1.0") and torch.version.hip; print("ROCm SDK", version("rocm"), "HIP", torch.version.hip)'

ENTRYPOINT ["python", "main.py"]
