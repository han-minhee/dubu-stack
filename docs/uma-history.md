# UMA source history

Use [Dubu setup](setup.md), [the Rust engine](engine/architecture.md) and
[ComfyUI media serving](media/pipeline.md) for current deployments.
The historical sources below are for comparison and reproducibility.
Do not run old deployment scripts against current hosts.

| Original project | Exact source tag | Commits | Equivalent Dubu import |
| --- | --- | ---: | --- |
| UMA Image | [archive/uma-image](https://github.com/han-minhee/dubu-stack/tree/archive/uma-image) | 6 | `f07c0a7` |
| UMA LLM | [archive/uma-llm](https://github.com/han-minhee/dubu-stack/tree/archive/uma-llm) | 191 | `d34d3f1` |

Every main-branch snapshot matches its counterpart in the earlier import.
The tags retain the original commit IDs, directory layout and licenses.

## Finding the original implementation

- Image generation: [Python workers and gateway](https://github.com/han-minhee/dubu-stack/tree/e7b3869d86f6ffaa1184f81ecc8a0597d3dbc8c3/uma_image),
  [workflow examples](https://github.com/han-minhee/dubu-stack/tree/e7b3869d86f6ffaa1184f81ecc8a0597d3dbc8c3/workflows),
  [model lock](https://github.com/han-minhee/dubu-stack/blob/e7b3869d86f6ffaa1184f81ecc8a0597d3dbc8c3/models/lock.json)
  and [pipeline notes](https://github.com/han-minhee/dubu-stack/tree/e7b3869d86f6ffaa1184f81ecc8a0597d3dbc8c3/docs).
- Text inference: [Rust appliance and backend patches](https://github.com/han-minhee/dubu-stack/tree/a360e87063ef1d90cf1cc1ab08c7c6ea171bc373/appliance),
  [Python tools](https://github.com/han-minhee/dubu-stack/tree/a360e87063ef1d90cf1cc1ab08c7c6ea171bc373/uma_llm),
  [deployment and qualification](https://github.com/han-minhee/dubu-stack/tree/a360e87063ef1d90cf1cc1ab08c7c6ea171bc373/docs)
  and [Strix Halo results](https://github.com/han-minhee/dubu-stack/blob/a360e87063ef1d90cf1cc1ab08c7c6ea171bc373/benchmarks/gfx1151-results.md).

## Recovery

From a Dubu clone, inspect a tag in a separate worktree.

```sh
git fetch origin tag archive/uma-image tag archive/uma-llm
git worktree add --detach ../uma-image-reference refs/tags/archive/uma-image
git worktree add --detach ../uma-llm-reference refs/tags/archive/uma-llm
```

The [UMA LLM bundle](https://github.com/han-minhee/dubu-stack/releases/tag/archive/uma-llm)
also preserves five merged pull request heads. Those refs add 195 commits
outside the original main history. Download the asset in an empty directory.

```sh
gh release download archive/uma-llm -R han-minhee/dubu-stack -p uma-llm.bundle
git clone --mirror uma-llm.bundle restored.git
git -C restored.git fsck --full
git -C restored.git for-each-ref --format='%(objectname) %(refname)'
git -C restored.git rev-list --count --all
```

Expect `refs/heads/main`, `refs/pull/1/head` through `refs/pull/5/head`
and 386 distinct commits. The bundle SHA-256 is
`8d390de5d59b815f477a6c56cf9b7d604e2cef4d6247ba9a4accc1cff7b0e617`.
