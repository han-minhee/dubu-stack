# Flowy and Glancey Data Generation Pipeline

As part of the `Dubu` stack, these pipelines focus on Unified Memory Architecture (UMA) devices (currently validated on AMD Strix Halo `gfx1151`). Text generation uses `dubu-llm` (OpenAI-compatible `/v1/chat/completions` endpoint with Bearer auth). Image and video generation use `dubu-image` (including the `dubu-video` workload; ROCm `gfx1151` ComfyUI + bounded gateway).

## 1. Model Staging on Storage Host

Verify and assemble all 12 pinned image artifacts (`krea-2-turbo-bf16` + 6 Glancey style LoRAs + `minimax-h3-image`):

```sh
python3 -m dubu_image.cli models stage --cache /path/to/cache
python3 -m dubu_image.cli models assemble --source /path/to/krea --source /path/to/h3 --dest /path/to/dubu-image-models
python3 -m dubu_image.cli models verify --root /path/to/dubu-image-models
```

## 2. Check GPU Idle Window Before Syncing or Starting

```sh
python3 -m dubu_image.cli probe-idle gpu-a.example.invalid gpu-b.example.invalid
```

Replace the example names with your GPU hosts' SSH names. Only stage weights or start `compose.yaml` on a GPU node whose `idle` status is `true`.

## 3. Build and Start on an Idle GPU Node

Set the model, state, and private directories in `.env`. Set `DUBU_IMAGE_RENDER_GID` to the numeric group ID from `stat -c '%g' /dev/dri/renderD128` on the selected host.

```sh
docker build -t dubu-image-comfy:gfx1151 -f Dockerfile .
docker build -t dubu-image-gateway:latest -f Dockerfile.gateway .
# Prepare state/{comfy/{input,output,user,cache},gateway} and 0600 private/api_key
docker compose --env-file .env up -d
```

Forward the loopback gateway over SSH from a workstation (`ssh -L 8100:127.0.0.1:8100 <gpu-host>`), and forward `dubu-llm` on port `8000` (`ssh -L 8000:127.0.0.1:8000 <gpu-host>`).

## 4. Flowy Pipeline (`ni-kitchen` + `flowy`)

- **Text enrichment & verification (`ni-kitchen`)**:

```sh
export OPENAI_API_KEY="$(cat /path/to/dubu_llm_api_key)"
python scripts/launch/run_local.py \
  --endpoint http://127.0.0.1:8000/v1 \
  --model gemma-4-31b \
  --run-dir ../flowy-candidates \
  --books gift_of_the_magi \
  --target-langs ko
```

- **Covers & photo-referenced portraits (`dubu-image` + `flowy`)**:

```sh
python -m dubu_image.cli render-flowy WORK_DIR cover BOOK_ID --endpoint http://127.0.0.1:8100/v1 --token-file /path/to/api_key
python -m dubu_image.cli render-flowy WORK_DIR portrait AUTHOR_ID --reference AUTHOR_ID.jpg --endpoint http://127.0.0.1:8100/v1 --token-file /path/to/api_key
python scripts/import_generated_images.py WORK_DIR --generator minimax-h3-image --variant 1
```

## 5. Glancey Scene Pipeline (`glancey`)

```sh
export GLANCEY_ENDPOINT=http://127.0.0.1:8000/v1
export GLANCEY_ENDPOINT_KEY="$(cat /path/to/dubu_llm_api_key)"
export GLANCEY_GATEWAY_KEY="$(cat /path/to/dubu_image_api_key)"

PYTHONUTF8=1 python scripts/sentence_image_pipeline.py plan --run-dir ../glancey-run --styles retro-anime
PYTHONUTF8=1 python scripts/sentence_image_pipeline.py prompt --run-dir ../glancey-run --model gemma-4-31b
PYTHONUTF8=1 python scripts/sentence_image_pipeline.py generate --run-dir ../glancey-run --gateway http://127.0.0.1:8100/v1 --styles retro-anime --max-in-flight 1
PYTHONUTF8=1 python scripts/sentence_image_pipeline.py select --run-dir ../glancey-run --styles retro-anime
PYTHONUTF8=1 python scripts/sentence_image_pipeline.py pack --run-dir ../glancey-run --style retro-anime --base-url https://assets.example.invalid/packs/ --out-dir ../glancey-packs
```
