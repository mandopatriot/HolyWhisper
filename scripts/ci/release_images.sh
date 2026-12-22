#!/usr/bin/env bash
# One commit, one set of images (ci.yml): a commit's images are built once, as <target>-<sha7>, and a
# release tag on that commit points at those digests instead of building them again.
#   release_images.sh find <target>         write the commit's published digest to GITHUB_OUTPUT, empty if none.
#                                           On a release tag, none fails the run unless BUILD_MISSING is true
#   release_images.sh promote <target>...   point the release's tags at the commit's published digests
# Reads IMAGE, the GITHUB_* variables and, for promote, LATEST_TARGET (the target behind :latest).
set -euo pipefail

# The digest of <target>-<sha7>, or nothing when it doesn't exist or another commit's image holds the tag.
# Any other registry error fails the run, so an outage can't turn into a quiet rebuild.
published() {
	local ref="$IMAGE:$1-${GITHUB_SHA::7}" found error
	local format='{{.Manifest.Digest}} {{index .Image.Config.Labels "org.opencontainers.image.revision"}}'
	error=$(mktemp)
	if ! found=$(docker buildx imagetools inspect "$ref" --format "$format" 2>"$error"); then
		if grep -qF "$ref: not found" "$error"; then return 0; fi
		cat "$error" >&2
		return 1
	fi
	if [ "${found#* }" = "$GITHUB_SHA" ]; then echo "${found%% *}"; fi
}

find_image() {
	local digest
	digest=$(published "$1")
	echo "digest=$digest" >>"$GITHUB_OUTPUT"
	if [ -n "$digest" ]; then
		echo "$1-${GITHUB_SHA::7} is already published ($digest), so it isn't built again."
	elif [[ $GITHUB_REF == refs/tags/* ]]; then
		if [ "${BUILD_MISSING:-}" != true ]; then
			echo "::error title=$1-${GITHUB_SHA::7} isn't published::Wait for main's run on this commit, then re-run."
			return 1
		fi
		echo "::warning title=$1 is a new build::main never published an image of ${GITHUB_SHA::7}, so this release's is new."
	fi
}

promote() {
	local version="${GITHUB_REF_NAME#v}" releases target tag tags versions plain=false
	local -A digests
	# A re-run of an older release leaves the tags a newer one has taken over.
	releases=$(git ls-remote --tags --refs "https://github.com/$GITHUB_REPOSITORY.git" |
		sed -nE 's#.*refs/tags/(v[0-9]+\.[0-9]+\.[0-9]+)$#\1#p' | sort -V)
	versions=("$version")
	if [ "$(grep -F "v${version%.*}." <<<"$releases" | tail -n 1)" = "$GITHUB_REF_NAME" ]; then versions+=("${version%.*}"); fi
	if [ "$(tail -n 1 <<<"$releases")" = "$GITHUB_REF_NAME" ]; then plain=true; fi

	# Every digest first, so no tag moves unless every target has its image.
	for target in "$@"; do
		digests[$target]=$(published "$target")
		if [ -z "${digests[$target]}" ]; then
			echo "::error::$IMAGE:$target-${GITHUB_SHA::7} isn't published, so no release tag was moved."
			return 1
		fi
	done
	for target in "$@"; do
		tags=("${versions[@]/%/-$target}")
		if [ "$plain" = true ]; then tags+=("$target"); fi
		if [ "$target" = "$LATEST_TARGET" ]; then
			tags+=("${versions[@]}")
			if [ "$plain" = true ]; then tags+=(latest); fi
		fi
		# prefer-index=false copies the manifest as it is: the default can wrap it, which changes the digest.
		docker buildx imagetools create --prefer-index=false "${tags[@]/#/--tag=$IMAGE:}" "$IMAGE@${digests[$target]}"
		for tag in "${tags[@]}"; do
			if [ "$(docker buildx imagetools inspect "$IMAGE:$tag" --format '{{.Manifest.Digest}}')" != "${digests[$target]}" ]; then
				echo "::error::$IMAGE:$tag isn't ${digests[$target]} after the move. Re-run this job."
				return 1
			fi
		done
		echo "- \`${digests[$target]}\`: ${tags[*]}" >>"$GITHUB_STEP_SUMMARY"
	done
}

case "${1:-}" in
find) find_image "$2" ;;
promote) promote "${@:2}" ;;
*)
	echo "usage: release_images.sh find <target> | promote <target>..." >&2
	exit 2
	;;
esac
