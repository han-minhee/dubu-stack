# Model catalog

The head loads `configs/<N>-node.json` from `HF_REPO` at immutable `HF_REVISION`. `UNSOWN_MANIFEST_FILE` accepts a local manifest or a directory of `<N>-node.json` manifests. A manifest locks artifact paths, byte counts, and SHA-256 hashes. Generation profiles can declare head-only placement, reasoning controls, zero RAM prompt cache, and verified lazy tables. A tier with multiple generation IDs declares `default_generation`.

Use the same model ID across tiers so hardware selection also selects the model's weights and serving profile. A local catalog assembled from multiple tiers records the minimum node count for models available only in a larger tier.

```sh
unsown-llm catalog validate --tier 1 --tier 2 --configs configs --models "$MODELS" \
  --variant "gemma-4-31b=$SINGLE_VARIANT" --variant "gemma-4-31b=$PAIR_VARIANT" \
  --output "$CANDIDATE"
```

The variants keep candidate status and require `UNSOWN_ALLOW_CANDIDATE=1` for an isolated serving test.

Qwen3 embeddings use a head-local 4,096-token slot and return L2-normalized vectors.

| Model ID | Dimensions | Activation |
| --- | ---: | --- |
| `qwen3-embedding-0.6b` | 1,024 | Default when listed |
| `qwen3-embedding-4b` | 2,560 | Opt-in |
| `qwen3-embedding-8b` | 4,096 | Opt-in |

Use `unsown-llm catalog assemble`, `materialize`, and `validate` before publishing. Stage weights to dedicated model repositories and update the pinned catalog with `--expected-parent`. See [releases](release.md) and [model recipes](../catalog/README.md).
