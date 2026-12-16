#!/usr/bin/env bash
# Publish the thin Open-Core `vllm-bitloom` runtime image to GitHub Container Registry (GHCR).
#
# Safety guarantees:
#   1. Never hardcodes a personal GitHub username/owner (`--owner` > `$GHCR_OWNER` > `gh api user -q .login`).
#   2. Runs a fail-closed zero-`csrc/`, 7-extension (30 ops) fatbin manifest, `modelscope` SDK,
#      and `BITLOOM_HUB` entrypoint audit on the source image before tagging or pushing (blocks
#      accidental publication of `--target dev` or leaked `.cu/.cuh/.cpp`).
#   3. Checks `ghcr.io` authentication and `gh` `write:packages` scope, providing exact one-step login commands.
set -euo pipefail

SOURCE_IMAGE="bitloom/vllm-bitloom:v0.35.0"
IMAGE_NAME="vllm-bitloom"
TAG="v0.35.0"
OWNER="${GHCR_OWNER:-}"
ALSO_LATEST=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/publish_ghcr.sh [OPTIONS]

Tag, audit (zero csrc/), and push the BitLoom Open-Core runtime image to GHCR.

Options:
  --owner <owner>          GHCR namespace (GitHub user or org). Defaults to $GHCR_OWNER
                           or `gh api user -q .login` if authenticated.
  --image-name <name>      Target repository name under ghcr.io/<owner>/ (default: vllm-bitloom).
  --tag <tag>              Target image tag on GHCR (default: v0.35.0).
  --source-image <image>   Local source Docker image (default: bitloom/vllm-bitloom:v0.35.0).
  --also-latest            Also tag and push `ghcr.io/<owner>/<image-name>:latest`.
  --dry-run                Validate inputs and print audit/auth/push plan without calling Docker push.
  -h, --help               Show this help message and exit.

Environment:
  GHCR_OWNER               Default GHCR owner if `--owner` is not passed.
  DOCKER_CONFIG            Optional Docker config directory (default: ~/.docker).
EOF
}

die() {
  echo "[publish-ghcr] ERROR: $*" >&2
  exit 1
}

require_value() {
  local opt="$1"
  local remaining="$2"
  if [ "$remaining" -lt 2 ]; then
    die "Option '${opt}' requires a value. Run with --help for usage."
  fi
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --owner)
      require_value "$1" "$#"
      OWNER="$2"
      shift 2
      ;;
    --owner=*)
      OWNER="${1#*=}"
      shift
      ;;
    --image-name)
      require_value "$1" "$#"
      IMAGE_NAME="$2"
      shift 2
      ;;
    --image-name=*)
      IMAGE_NAME="${1#*=}"
      shift
      ;;
    --tag)
      require_value "$1" "$#"
      TAG="$2"
      shift 2
      ;;
    --tag=*)
      TAG="${1#*=}"
      shift
      ;;
    --source-image)
      require_value "$1" "$#"
      SOURCE_IMAGE="$2"
      shift 2
      ;;
    --source-image=*)
      SOURCE_IMAGE="${1#*=}"
      shift
      ;;
    --also-latest)
      ALSO_LATEST=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: '$1'. Run with --help for usage."
      ;;
  esac
done

# Dynamically resolve GHCR owner if not explicitly provided.
if [ -z "$OWNER" ]; then
  if command -v gh >/dev/null 2>&1; then
    OWNER="$(gh api user -q .login 2>/dev/null || true)"
  fi
fi

if [ -z "$OWNER" ]; then
  die "GHCR owner not specified. Pass --owner <owner>, export GHCR_OWNER=<owner>, or authenticate with \`gh auth login\`."
fi

OWNER_LOWER="$(printf '%s' "$OWNER" | tr '[:upper:]' '[:lower:]')"
IMAGE_NAME_LOWER="$(printf '%s' "$IMAGE_NAME" | tr '[:upper:]' '[:lower:]')"

if ! printf '%s' "$OWNER_LOWER" | grep -Eq '^[a-z0-9][a-z0-9._-]{0,63}$'; then
  die "Invalid --owner value: '${OWNER}' (expected OCI/GitHub namespace matching [a-z0-9][a-z0-9._-]*)."
fi

if ! printf '%s' "$IMAGE_NAME_LOWER" | grep -Eq '^[a-z0-9][a-z0-9._/-]{0,127}$'; then
  die "Invalid --image-name value: '${IMAGE_NAME}'."
fi

if [ -z "$TAG" ] || ! printf '%s' "$TAG" | grep -Eq '^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$'; then
  die "Invalid --tag value: '${TAG}' (expected valid OCI tag)."
fi

if [ -z "$SOURCE_IMAGE" ] || printf '%s' "$SOURCE_IMAGE" | grep -Eq '[[:space:]]'; then
  die "Invalid --source-image value: '${SOURCE_IMAGE}'."
fi

TARGET_PRIMARY="ghcr.io/${OWNER_LOWER}/${IMAGE_NAME_LOWER}:${TAG}"
TARGET_REFS=("${TARGET_PRIMARY}")
if [ "$ALSO_LATEST" -eq 1 ] && [ "$TAG" != "latest" ]; then
  TARGET_REFS+=("ghcr.io/${OWNER_LOWER}/${IMAGE_NAME_LOWER}:latest")
fi

audit_zero_csrc_image() {
  local img="$1"
  echo "[publish-ghcr] Running zero-csrc Open-Core security audit on '${img}'..."

  if ! docker image inspect "$img" >/dev/null 2>&1; then
    die "Local Docker image '${img}' not found. Build it first via docker/Dockerfile.vllm-bitloom."
  fi

  # 1. Inspect OCI layer history to block accidentally publishing `--target dev` or copied `csrc/`.
  local history_hits
  history_hits="$(docker history --no-trunc --format '{{.CreatedBy}}' "$img" | grep -E 'packages/kernels/csrc|/opt/bitloom/csrc|BITLOOM_CSRC_DIR' || true)"
  if [ -n "$history_hits" ]; then
    echo "$history_hits" >&2
    die "Zero-csrc audit FAILED: Docker history for '${img}' references csrc/ layers (did you build --target dev?)."
  fi

  # 2. Scan live container filesystem for BitLoom csrc paths, proprietary CUDA/C++ sources, and fatbin manifest.
  local fs_audit_output
  fs_audit_output="$(docker run --rm -e NVIDIA_VISIBLE_DEVICES=void --entrypoint sh "$img" -c '
    set -eu
    leaked="$(find / \
      \( -path /proc -o -path /sys -o -path /dev \) -prune -o \
      \( -path "*/bitloom_kernels/csrc*" \
         -o -path "*/bitloom/csrc*" \
         -o -path "*/packages/kernels/csrc*" \
         -o -name "*escape_int6*.cu" -o -name "*escape_int6*.cuh" \
         -o -name "*bitmap_bf16*.cu" -o -name "*bitmap_bf16*.cuh" \
         -o -name "*bitmap_fp8*.cu" -o -name "*bitmap_fp8*.cuh" \
         -o -name "*afp8_prefill*.cu" -o -name "*afp8_prefill*.cuh" \
         -o -name "*qat_mxfp4*.cu" -o -name "*qat_mxfp4*.cuh" \
         -o -name "*lut5_sel*.cu" -o -name "*lut5_sel*.cuh" \
         -o -name "*lut4_silver*.cu" -o -name "*lut4_silver*.cuh" \) \
      -print 2>/dev/null || true)"
    if [ -n "$leaked" ]; then
      echo "LEAKED_CSRC:"
      echo "$leaked"
      exit 42
    fi

    opt_leaked="$(find /opt/bitloom \
      \( -name "*.cu" -o -name "*.cuh" -o -name "*.cpp" -o -name "*.cc" -o -name "*.cxx" -o -name "*.ptx" -o -name "*.cubin" \) \
      -print 2>/dev/null || true)"
    if [ -n "$opt_leaked" ]; then
      echo "LEAKED_OPT_SOURCES:"
      echo "$opt_leaked"
      exit 43
    fi

    python3 - <<'\''PY'\''
import importlib, json, os, pathlib, sys
manifest_path = pathlib.Path("/opt/bitloom/prebuilt/manifest.json")
if not manifest_path.is_file():
    print("MISSING_MANIFEST: /opt/bitloom/prebuilt/manifest.json", file=sys.stderr)
    sys.exit(44)
data = json.loads(manifest_path.read_text(encoding="utf-8"))
expected = {
    "escape_int6",
    "bitmap_bf16",
    "bitmap_fp8",
    "afp8_prefill",
    "qat_mxfp4",
    "lut5_sel",
    "lut4_silver",
}
extensions = data.get("extensions") or {}
present = set(extensions.keys())
missing = sorted(expected - present)
if missing:
    print(f"MISSING_EXTENSIONS: {missing}", file=sys.stderr)
    sys.exit(45)
total_ops = 0
for name in sorted(expected):
    ext = extensions[name]
    rel = ext["so_relpath"]
    so_path = manifest_path.parent / rel
    if not so_path.is_file():
        print(f"MISSING_SO: {so_path}", file=sys.stderr)
        sys.exit(46)
    total_ops += len(ext.get("ops") or [])
if total_ops != 30:
    print(f"UNEXPECTED_OP_COUNT: expected 30 ops across 7 extensions, got {total_ops}", file=sys.stderr)
    sys.exit(47)
try:
    ms = importlib.import_module("modelscope")
    ms_ver = getattr(ms, "__version__", "unknown")
except Exception as exc:
    print(f"MISSING_MODELSCOPE_SDK: {exc}", file=sys.stderr)
    sys.exit(48)
ep_path = pathlib.Path("/opt/bitloom/entrypoint.sh")
if not ep_path.is_file() or not os.access(ep_path, os.X_OK):
    print(f"MISSING_ENTRYPOINT: {ep_path}", file=sys.stderr)
    sys.exit(49)
ep_text = ep_path.read_text(encoding="utf-8")
for marker in ("BITLOOM_HUB", "resolve_bitloom_hub", "_has_local_model_arg"):
    if marker not in ep_text:
        print(f"OUTDATED_ENTRYPOINT: missing {marker} in {ep_path}", file=sys.stderr)
        sys.exit(50)
archs = data.get("archs")
print(f"AUDIT_OK extensions={len(expected)} ops={total_ops} modelscope={ms_ver} entrypoint=BITLOOM_HUB archs={archs}")
PY
  ')" || {
    echo "$fs_audit_output" >&2
    die "Zero-csrc / prebuilt fatbin audit FAILED for '${img}'."
  }

  echo "[publish-ghcr] ${fs_audit_output}"
}

has_docker_ghcr_login() {
  local cfg="${DOCKER_CONFIG:-$HOME/.docker}/config.json"
  if [ ! -f "$cfg" ]; then
    return 1
  fi
  python3 - "$cfg" <<'PY'
import json, pathlib, sys
try:
    data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
except Exception:
    sys.exit(1)
auths = data.get("auths") or {}
cred_helpers = data.get("credHelpers") or {}
for key in ("ghcr.io", "https://ghcr.io", "https://ghcr.io/v2/"):
    if key in cred_helpers and cred_helpers[key]:
        sys.exit(0)
    if key in auths:
        entry = auths[key]
        if isinstance(entry, dict) and (entry.get("auth") or data.get("credsStore")):
            sys.exit(0)
sys.exit(1)
PY
}

ensure_ghcr_auth() {
  if has_docker_ghcr_login; then
    echo "[publish-ghcr] Detected existing Docker credentials for ghcr.io."
    return 0
  fi

  echo "[publish-ghcr] No existing Docker login found for ghcr.io; checking GitHub CLI (\`gh\`) scopes..."
  if command -v gh >/dev/null 2>&1; then
    local gh_status=""
    if gh_status="$(gh auth status -h github.com 2>&1)"; then
      local has_scope=0
      if python3 - "$gh_status" <<'PY'
import sys
text = sys.argv[1]
blocks = text.split("Logged in to ")
active_blocks = [b for b in blocks[1:] if "Active account: true" in b]
targets = active_blocks if active_blocks else blocks[1:] or [text]
for block in targets:
    for line in block.splitlines():
        if "Token scopes:" in line and "write:packages" in line:
            sys.exit(0)
sys.exit(1)
PY
      then
        has_scope=1
      fi
      if [ "$has_scope" -eq 1 ]; then
        echo "[publish-ghcr] Found \`write:packages\` scope in active \`gh\` token; logging into ghcr.io..."
        gh auth token | docker login ghcr.io -u "${OWNER_LOWER}" --password-stdin
        return 0
      else
        cat >&2 <<EOF
[publish-ghcr] ERROR: Not logged into ghcr.io, and your active \`gh\` token lacks the \`write:packages\` scope.

Run these exact commands to grant package publish access and log Docker into ghcr.io:
  gh auth refresh -h github.com -s write:packages
  gh auth token | docker login ghcr.io -u ${OWNER_LOWER} --password-stdin

Then re-run:
  scripts/publish_ghcr.sh --owner ${OWNER_LOWER} --tag ${TAG}$([ "$ALSO_LATEST" -eq 1 ] && printf ' --also-latest' || true)
EOF
        exit 1
      fi
    fi
  fi

  cat >&2 <<EOF
[publish-ghcr] ERROR: Not logged into ghcr.io (and \`gh\` is not authenticated with \`write:packages\`).

Log in with a GitHub PAT (classic or fine-grained with \`write:packages\`) or via \`gh\`:
  echo "\$CR_PAT" | docker login ghcr.io -u ${OWNER_LOWER} --password-stdin
  # or:
  gh auth refresh -h github.com -s write:packages && gh auth token | docker login ghcr.io -u ${OWNER_LOWER} --password-stdin
EOF
  exit 1
}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[publish-ghcr] DRY-RUN PLAN"
  echo "  source_image : ${SOURCE_IMAGE}"
  echo "  ghcr_owner   : ${OWNER_LOWER}"
  echo "  image_name   : ${IMAGE_NAME_LOWER}"
  echo "  tag          : ${TAG}"
  echo "  also_latest  : ${ALSO_LATEST}"
  for ref in "${TARGET_REFS[@]}"; do
    echo "  target_ref   : ${ref}"
  done
  echo "  [step 1] audit zero-csrc, 7-ext (30 ops) prebuilt fatbin manifest, modelscope SDK & BITLOOM_HUB entrypoint on ${SOURCE_IMAGE}"
  echo "  [step 2] verify ghcr.io Docker login (or check \`gh\` write:packages scope)"
  for ref in "${TARGET_REFS[@]}"; do
    echo "  [step 3] docker tag ${SOURCE_IMAGE} ${ref}"
    echo "  [step 4] docker push ${ref}"
  done
  exit 0
fi

command -v docker >/dev/null 2>&1 || die "\`docker\` CLI not found on PATH."

audit_zero_csrc_image "$SOURCE_IMAGE"
ensure_ghcr_auth

for ref in "${TARGET_REFS[@]}"; do
  echo "[publish-ghcr] Tagging ${SOURCE_IMAGE} -> ${ref}"
  docker tag "$SOURCE_IMAGE" "$ref"
  echo "[publish-ghcr] Pushing ${ref}"
  docker push "$ref"
done

echo "[publish-ghcr] Published successfully:"
for ref in "${TARGET_REFS[@]}"; do
  echo "  - ${ref}"
done
