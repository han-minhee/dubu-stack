#!/usr/bin/env bash
# Promote an already signed and qualified candidate by attaching a version tag.
set -euo pipefail

if [[ $# != 5 ]]; then
    echo "Usage: $0 vMAJOR.MINOR.PATCH RECEIPT IMAGE_DIGEST SOURCE_COMMIT CATALOG_REVISION" >&2
    exit 2
fi
version=$1
receipt=$2
image_digest=$3
source_commit=$4
catalog_revision=$5
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repository=ghcr.io/han-minhee/unsown-llm
source_url=https://github.com/han-minhee/unsown-llm

fail() {
    printf 'promote_candidate: %s\n' "$1" >&2
    exit 1
}

[[ $version =~ ^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]] ||
    fail 'the destination must be a semantic version tag'
python3 "$root/bin/verify_release.py" "$receipt" --image-digest "$image_digest" \
    --source-commit "$source_commit" --catalog-revision "$catalog_revision" --require-native-placement

private_package() {
    [[ $(gh api --hostname github.com users/han-minhee/packages/container/unsown-llm --jq .visibility) == private ]] ||
        fail 'could not verify private GHCR package visibility'
}

private_package
[[ $(crane digest "$repository:candidate-$source_commit") == "$image_digest" ]] ||
    fail 'registry candidate tag does not resolve to the qualified digest'
candidate="$repository@$image_digest"
cosign verify --key "$root/keys/cosign.pub" --insecure-ignore-tlog "$candidate" > /dev/null

index=$(crane manifest "$candidate")
runtime=$(jq -er '
  select(.schemaVersion == 2 and .mediaType == "application/vnd.oci.image.index.v1+json")
  | [.manifests[] | select(.platform.os == "linux" and .platform.architecture == "amd64")]
  | select(length == 1)
  | .[0]
  | select(.mediaType == "application/vnd.oci.image.manifest.v1+json")
  | .digest
  | select(test("^sha256:[a-f0-9]{64}$"))
' <<< "$index") || fail 'candidate requires one Linux amd64 runtime in an OCI index'

crane config "$repository@$runtime" | jq -e --arg revision "$source_commit" --arg source "$source_url" '
  .config.Labels["org.opencontainers.image.revision"] == $revision and
  .config.Labels["org.opencontainers.image.source"] == $source
' > /dev/null || fail 'candidate runtime source labels do not match'

attestations=$(jq -er --arg runtime "$runtime" '
  .manifests[]
  | select(.mediaType == "application/vnd.oci.image.manifest.v1+json"
           and .annotations["vnd.docker.reference.type"] == "attestation-manifest"
           and .annotations["vnd.docker.reference.digest"] == $runtime)
  | .digest
  | select(test("^sha256:[a-f0-9]{64}$"))
' <<< "$index") || fail 'candidate has no attestation manifest for its runtime'
sbom=false
provenance=false
while IFS= read -r manifest; do
    layers=$(crane manifest "$repository@$manifest" | jq -c '
      .layers[]
      | select(.mediaType == "application/vnd.in-toto+json")
      | {digest, predicate: .annotations["in-toto.io/predicate-type"]}
      | select((.digest | test("^sha256:[a-f0-9]{64}$")) and
               (.predicate == "https://spdx.dev/Document" or
                .predicate == "https://slsa.dev/provenance/v0.2" or
                .predicate == "https://slsa.dev/provenance/v1"))
    ')
    while IFS= read -r layer; do
        [[ -n $layer ]] || continue
        blob=$(jq -er .digest <<< "$layer")
        predicate=$(jq -er .predicate <<< "$layer")
        crane blob "$repository@$blob" | jq -e --arg runtime "${runtime#sha256:}" --arg predicate "$predicate" '
          (._type == "https://in-toto.io/Statement/v1" or ._type == "https://in-toto.io/Statement/v0.1") and
          .predicateType == $predicate and
          any(.subject[]; .digest.sha256 == $runtime) and
          (if $predicate == "https://spdx.dev/Document" then
               (.predicate.spdxVersion | strings | startswith("SPDX-")) and
               (.predicate.packages | arrays | length > 0)
           else
               ((.predicate.buildDefinition.buildType // .predicate.buildType) | strings | length > 0)
           end)
        ' > /dev/null || fail 'attestation statement does not match the runtime and predicate'
        if [[ $predicate == https://spdx.dev/Document ]]; then
            sbom=true
        else
            provenance=true
        fi
    done <<< "$layers"
done <<< "$attestations"
[[ $sbom == true && $provenance == true ]] || fail 'candidate requires both SPDX SBOM and SLSA provenance'

lock="${TMPDIR:-/tmp}/unsown-llm-release-$(id -u).lock"
(umask 077 && mkdir -- "$lock") || fail 'another local promotion holds the lock'
lookup_error="$lock/tag-lookup"
cleanup() {
    if [[ -f $lookup_error ]]; then rm -- "$lookup_error"; fi
    rmdir -- "$lock"
}
trap cleanup EXIT

destination="$repository:$version"
if crane manifest "$destination" > /dev/null 2> "$lookup_error"; then
    [[ $(crane digest "$destination") == "$image_digest" ]] ||
        fail 'version tag already points to a different digest'
elif grep -q 'MANIFEST_UNKNOWN' "$lookup_error"; then
    crane tag "$candidate" "$version"
else
    fail 'could not verify that the destination version tag is absent'
fi

[[ $(crane digest "$destination") == "$image_digest" ]] ||
    fail 'version digest readback does not match the qualified candidate'
private_package
printf '%s resolves to %s\n' "$destination" "$image_digest"
