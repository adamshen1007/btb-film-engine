#!/usr/bin/env bash
# Build (and optionally push) the pre-baked Blender 5.1 Cycles Docker image (macOS Bash 3.2 safe).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE_REF="${BTB_RUNPOD_IMAGE:-ghcr.io/adamshen1007/btb-blender-cycles:5.1}"
PLATFORM="linux/amd64"
DO_PUSH=0
DO_VERIFY=1
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: bash docker/build_and_push.sh [OPTIONS]

Options:
  --image <ref>       Target OCI image ref (default: ghcr.io/adamshen1007/btb-blender-cycles:5.1)
  --platform <plat>   Target platform (default: linux/amd64)
  --push              Push image to registry after build (requires `docker login ghcr.io`)
  --no-verify         Skip post-build container verification run
  --dry-run           Print planned docker buildx commands without executing
  -h, --help          Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE_REF="$2"; shift 2 ;;
    --platform) PLATFORM="$2"; shift 2 ;;
    --push) DO_PUSH=1; shift ;;
    --no-verify) DO_VERIFY=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

if [[ "$DRY_RUN" -eq 0 ]] && ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] docker CLI not found. Install Docker Desktop or trigger .github/workflows/build-blender-image.yml." >&2
  exit 1
fi

BUILD_ARGS=(
  docker buildx build
  --platform "$PLATFORM"
  -f "${REPO_ROOT}/docker/Dockerfile"
  -t "$IMAGE_REF"
)

if [[ "$DO_PUSH" -eq 1 ]]; then
  BUILD_ARGS+=(--push)
else
  BUILD_ARGS+=(--load)
fi

BUILD_ARGS+=("$REPO_ROOT")

echo "[build_and_push] Target image=${IMAGE_REF} platform=${PLATFORM} push=${DO_PUSH}"
run_cmd "${BUILD_ARGS[@]}"

if [[ "$DO_VERIFY" -eq 1 && "$DO_PUSH" -eq 0 ]]; then
  run_cmd docker run --rm --platform "$PLATFORM" --entrypoint /bin/bash "$IMAGE_REF" -lc "/usr/local/bin/btb-verify-image"
fi

echo "[build_and_push] Done."
