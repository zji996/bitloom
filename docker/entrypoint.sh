#!/usr/bin/env bash
set -euo pipefail

# Optional fast (<30ms) startup guard asserting vLLM 0.35.0 + BitLoom overlay
# and prebuilt CUDA fatbin manifest integrity before launching vLLM.
if [ "${BITLOOM_VERIFY_OVERLAY_ON_START:-1}" != "0" ]; then
  python3 /opt/bitloom/overlay/apply_vllm_bitloom_overlay.py \
    --expected-version "${BITLOOM_EXPECTED_VLLM_VERSION:-0.35.0}" \
    --verify >/dev/null
fi

_has_remote_speculative_model() {
  # Return 0 if --speculative-config JSON specifies a non-local "model" repo ID.
  local spec_json=""
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --speculative-config=*)
        spec_json="${1#*=}"
        shift
        ;;
      --speculative-config)
        if [ "$#" -ge 2 ]; then
          spec_json="$2"
          shift 2
        else
          shift
        fi
        ;;
      *)
        shift
        ;;
    esac
  done
  if [ -z "$spec_json" ]; then
    return 1
  fi
  local spec_model=""
  if command -v python3 >/dev/null 2>&1; then
    spec_model="$(python3 - "$spec_json" <<'PY' 2>/dev/null || true
import json
import sys

try:
    data = json.loads(sys.argv[1])
except Exception:
    sys.exit(0)
if isinstance(data, dict):
    model = data.get("model")
    if isinstance(model, str) and model.strip():
        print(model.strip())
PY
)"
  fi
  if [ -n "$spec_model" ] && [ ! -e "$spec_model" ]; then
    return 0
  fi
  return 1
}

_has_local_model_arg() {
  # Check if the first positional model argument after serve/complete/chat
  # (or an explicit --model / --model= flag) points to an existing local file or directory,
  # AND no remote model repo ID is referenced inside --speculative-config.
  if [ "$#" -lt 2 ]; then
    return 1
  fi
  if _has_remote_speculative_model "$@"; then
    return 1
  fi
  local subcmd="$1"
  shift
  case "$subcmd" in
    serve|complete|chat)
      if [ "$#" -ge 1 ] && [[ "$1" != -* ]] && [ -e "$1" ]; then
        return 0
      fi
      ;;
  esac
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --model=*)
        local model_val="${1#*=}"
        if [ -n "$model_val" ] && [ -e "$model_val" ]; then
          return 0
        fi
        shift
        ;;
      --model)
        if [ "$#" -ge 2 ] && [ -e "$2" ]; then
          return 0
        fi
        shift
        ;;
      *)
        shift
        ;;
    esac
  done
  return 1
}

resolve_bitloom_hub() {
  # Respect an explicit non-empty VLLM_USE_MODELSCOPE setting (including "0").
  if [ -n "${VLLM_USE_MODELSCOPE:-}" ]; then
    return 0
  fi

  # Never probe or override when offline mode is requested.
  if [ "${HF_HUB_OFFLINE:-0}" = "1" ] || [ "${MODELSCOPE_OFFLINE:-0}" = "1" ]; then
    return 0
  fi

  local hub_mode="${BITLOOM_HUB:-auto}"
  hub_mode="${hub_mode,,}"

  case "$hub_mode" in
    huggingface)
      return 0
      ;;
    modelscope)
      export VLLM_USE_MODELSCOPE=1
      return 0
      ;;
    auto|"")
      ;;
    *)
      return 0
      ;;
  esac

  # Skip public ModelScope probe when launching with an existing local model path.
  if _has_local_model_arg "$@"; then
    return 0
  fi

  local probe_url="${BITLOOM_MODELSCOPE_PROBE_URL:-https://www.modelscope.cn}"
  local probe_timeout="${BITLOOM_HUB_PROBE_TIMEOUT_S:-${BITLOOM_MODELSCOPE_PROBE_TIMEOUT:-3.0}}"

  if command -v python3 >/dev/null 2>&1 && python3 - "$probe_url" "$probe_timeout" <<'PY' >/dev/null 2>&1
import sys
import urllib.error
import urllib.request

url = sys.argv[1]
try:
    timeout = float(sys.argv[2])
    if timeout <= 0:
        sys.exit(1)
except ValueError:
    sys.exit(1)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


opener = urllib.request.build_opener(_NoRedirect)


def _probe(method: str) -> int:
    req = urllib.request.Request(
        url,
        method=method,
        headers={"User-Agent": "bitloom-hub-probe/1.0"},
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", resp.getcode()))
    except urllib.error.HTTPError as exc:
        return int(exc.code)


try:
    status = _probe("HEAD")
    if status in (405, 501):
        status = _probe("GET")
    sys.exit(0 if 200 <= status < 400 else 1)
except Exception:
    sys.exit(1)
PY
  then
    export VLLM_USE_MODELSCOPE=1
    echo "[bitloom] ModelScope reachable -> VLLM_USE_MODELSCOPE=1 (set BITLOOM_HUB=huggingface to force Hugging Face)" >&2
  else
    if [[ "$*" == *"kuohao/"* ]]; then
      echo "[bitloom] ModelScope probe timed out (>${probe_timeout}s) -> falling back to Hugging Face; official kuohao/* BitLoom weights are hosted on ModelScope, pass -e BITLOOM_HUB=modelscope to force ModelScope" >&2
    else
      echo "[bitloom] ModelScope probe timed out (>${probe_timeout}s) -> falling back to Hugging Face (pass -e BITLOOM_HUB=modelscope to force ModelScope)" >&2
    fi
  fi
}

if [ "$#" -eq 0 ]; then
  resolve_bitloom_hub
  exec vllm --help
fi

case "$1" in
  serve|bench|complete|chat|collect-env|-*)
    resolve_bitloom_hub "$@"
    exec vllm "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
