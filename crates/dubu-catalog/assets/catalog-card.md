# Dubu model catalog

This private preview contains metadata and ComfyUI workflows. Native `.dubu` weights are hosted in `dubu-stack/*-DUBU` model repositories; upstream GGUF and media weights remain in their upstream repositories. Access and licensing terms apply separately to each source.

- `registry.json` provides the version 2 task index, profiles, pipelines, components, artifacts, recipes and workflow graphs.
- `registry.json.sha256` pins the SHA-256 checksum of `registry.json`.
- `media-lock.json` and `workflows.json` contain the media source lock and named ComfyUI graphs.

Select an exact pipeline ID from the task index. Recipes describe build inputs and are not downloadable checkpoints. Pinned files establish identity, not hardware qualification. Pin the catalog commit for reproducible installations.
