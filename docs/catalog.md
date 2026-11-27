# Model catalog

The head selects `configs/<N>-node.json` from the active cluster node count, pinned by `HF_REPO` and `HF_REVISION`. Each file lock records `bytes`, `sha256`, `repo`, and `revision` (plus `source_path` when the upstream filename differs from the local `path`).

- A schema-1 tier with multiple generation models specifies `default_generation`.
- Generation profiles can configure `placement: "head"` (head-local execution on multi-node tiers), `reasoning` (`on` / `off` / `auto`), `reasoning_budget_tokens`, `prompt_cache_ram_mib: 0`, and verified `lazy_table` settings.
- Candidate entries (`status: "candidate"`) require `HALO_ALLOW_CANDIDATE=1` until promoted.

See [catalog/README.md](../catalog/README.md) for checkpoint recipes and [qualification.md](qualification.md) for measured status.

## Qwen3 embeddings

Embeddings run locally on the head with a 4,096-token context and return L2-normalized vectors from `POST /v1/embeddings`:

| API model ID | Output dimensions | Activation |
| --- | ---: | --- |
| `qwen3-embedding-0.6b` | 1,024 | Default |
| `qwen3-embedding-4b` | 2,560 | Opt-in (`HALO_OPTIONAL_EMBEDDINGS`) |
| `qwen3-embedding-8b` | 4,096 | Opt-in (`HALO_OPTIONAL_EMBEDDINGS`) |

```sh
export HALO_OPTIONAL_EMBEDDINGS=qwen3-embedding-4b,qwen3-embedding-8b
```

## Validate and publish

Run local validation against materialized GGUF files before uploading to Hugging Face:

```sh
bin/halo_publish.py --models "$MODEL_ROOT" --output "$VERIFIED_CATALOG" \
  --variant "inkling-2-mini=$INKLING_1NODE_MANIFEST" \
  --variant "inkling-2-mini=$INKLING_2NODE_MANIFEST"
```

Publish approved model weights (`LICENSE`, optional `NOTICE`, `README.md`, `SHA256SUMS`) to dedicated `han-minhee/*-halo` repositories and update `han-minhee/halo-catalog` cleanly via `--expected-parent`:

```sh
CATALOG_COMMIT=$(
  bin/halo_publish.py --configs "$PINNED_CONFIG_DIR" \
    --models "$MODEL_ROOT" --output "$VERIFIED_CATALOG" \
    --variant "inkling-2-mini=$INKLING_1NODE_MANIFEST" \
    --variant "inkling-2-mini=$INKLING_2NODE_MANIFEST" \
    --model-repo "inkling-2-mini=han-minhee/Inkling-2-Mini-halo" \
    --model-docs "inkling-2-mini=$INKLING_DOCS" \
    --repo han-minhee/halo-catalog --expected-parent "$CATALOG_PARENT" \
    --token-file "$HF_WRITE_TOKEN_FILE" \
    --redistribution-approved
)
```

`bin/halo_publish.py` verifies GGUF integrity, shard ordering, KV geometry, and tier memory budgets before committing, then tags and reads back every immutable Hub commit.
