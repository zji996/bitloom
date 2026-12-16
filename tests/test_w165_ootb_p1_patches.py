"""Unit tests for W165 OOTB P1 code and container patches.

Covers:
1.1 Native `qwen4_moe* -> qwen4_exp*` config alias in `compat/vllm_v1.py` & `plugin.py`.
1.2 `docker/entrypoint.sh` hub probe timeout (3.0s / `BITLOOM_HUB_PROBE_TIMEOUT_S`),
    actionable fallback stderr message for `kuohao/*`, and local-model + remote
    `--speculative-config` hub resolution.
1.3 `bitloom_packer.cli` real-time stderr progress, CPU GPU-extra hint, Format 0.3
    `--resume` warning, clean single-line error handling (`BITLOOM_DEBUG=1` override),
    and root `pyproject.toml` `gpu` extra.
1.4 `jit.py` prebuilt rejection diagnostics + GHCR pull hint, `linear.py` `LUT4_SILVER`
    dense guard, `_engram_ple.py` `PIECEWISE` flag hint, `Dockerfile.vllm-bitloom`
    `chmod 1777 /var/run/bitloom-locks` & image name unification, and `docker/README.md`
    direct Qwen4 launch.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
import types
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

import bitloom_kernels.jit as jit_mod  # noqa: E402
from bitloom_core.schema import FormatPrimitive, LayerFormatSpec, ScaleGranularity  # noqa: E402
from bitloom_packer.cli import main as cli_main  # noqa: E402
from bitloom_packer.safetensors_io import write_safetensors_file  # noqa: E402
from bitloom_vllm._engram_ple import _assert_not_capturing_full_cudagraph  # noqa: E402
from bitloom_vllm.compat.vllm_v1 import install_qwen4_moe_config_alias  # noqa: E402
from bitloom_vllm.linear import BitLoomLinearMethod  # noqa: E402
from bitloom_vllm.plugin import register as plugin_register  # noqa: E402

# ---------------------------------------------------------------------------
# 1.1 Native `qwen4_moe* -> qwen4_exp*` config alias
# ---------------------------------------------------------------------------


class _FakeLazyConfigMapping:
    """Minimal stand-in for `transformers.models.auto.configuration_auto._LazyConfigMapping`."""

    def __init__(self, mapping: dict[str, type]) -> None:
        self._mapping = dict(mapping)
        self._extra_content: dict[str, type] = {}

    def __contains__(self, key: object) -> bool:
        return key in self._mapping or key in self._extra_content

    def __getitem__(self, key: str) -> type:
        if key in self._extra_content:
            return self._extra_content[key]
        return self._mapping[key]

    def register(self, key: str, value: type, exist_ok: bool = False) -> None:
        if key in self._mapping and not exist_ok:
            raise ValueError(f"'{key}' is already used by a Transformers config")
        self._extra_content[key] = value


def test_qwen4_moe_config_alias_resolves_nested_configs_and_preserves_native(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Qwen4ExpTextConfig:
        model_type = "qwen4_exp_text"

        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class Qwen4ExpVisionConfig:
        model_type = "qwen4_exp_vision"

        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class Qwen4ExpConfig:
        model_type = "qwen4_exp"

        def __init__(
            self,
            text_config: dict[str, object] | None = None,
            vision_config: dict[str, object] | None = None,
            **kwargs: object,
        ) -> None:
            self.text_config = (
                config_mapping[str(text_config["model_type"])](**text_config)
                if isinstance(text_config, dict)
                else text_config
            )
            self.vision_config = (
                config_mapping[str(vision_config["model_type"])](**vision_config)
                if isinstance(vision_config, dict)
                else vision_config
            )
            self.kwargs = kwargs

        @classmethod
        def from_dict(cls, cfg_dict: dict[str, object]) -> Qwen4ExpConfig:
            return cls(**cfg_dict)

    config_mapping = _FakeLazyConfigMapping(
        {
            "qwen4_exp": Qwen4ExpConfig,
            "qwen4_exp_text": Qwen4ExpTextConfig,
            "qwen4_exp_vision": Qwen4ExpVisionConfig,
        }
    )

    fake_tf = types.ModuleType("transformers")
    fake_models = types.ModuleType("transformers.models")
    fake_auto = types.ModuleType("transformers.models.auto")
    fake_cfg_auto = types.ModuleType("transformers.models.auto.configuration_auto")
    fake_cfg_auto.CONFIG_MAPPING = config_mapping  # type: ignore[attr-defined]
    fake_auto.configuration_auto = fake_cfg_auto  # type: ignore[attr-defined]
    fake_models.auto = fake_auto  # type: ignore[attr-defined]
    fake_tf.models = fake_models  # type: ignore[attr-defined]

    fake_vllm = types.ModuleType("vllm")
    fake_vllm_tu = types.ModuleType("vllm.transformers_utils")
    fake_vllm_cfg = types.ModuleType("vllm.transformers_utils.config")
    fake_vllm_cfg._CONFIG_REGISTRY = {"qwen4_exp": Qwen4ExpConfig}  # type: ignore[attr-defined]
    fake_vllm_tu.config = fake_vllm_cfg  # type: ignore[attr-defined]
    fake_vllm.transformers_utils = fake_vllm_tu  # type: ignore[attr-defined]

    for mod_name, mod_obj in (
        ("transformers", fake_tf),
        ("transformers.models", fake_models),
        ("transformers.models.auto", fake_auto),
        ("transformers.models.auto.configuration_auto", fake_cfg_auto),
        ("vllm", fake_vllm),
        ("vllm.transformers_utils", fake_vllm_tu),
        ("vllm.transformers_utils.config", fake_vllm_cfg),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    # First registration installs all three aliases + vLLM _CONFIG_REGISTRY alias.
    assert install_qwen4_moe_config_alias() is True
    assert config_mapping["qwen4_moe"] is Qwen4ExpConfig
    assert config_mapping["qwen4_moe_text"] is Qwen4ExpTextConfig
    assert config_mapping["qwen4_moe_vision"] is Qwen4ExpVisionConfig
    assert fake_vllm_cfg._CONFIG_REGISTRY["qwen4_moe"] is Qwen4ExpConfig  # type: ignore[attr-defined]

    # Simulated AutoConfig resolution of nested qwen4_moe / qwen4_moe_text / qwen4_moe_vision.
    raw_cfg = {
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text", "hidden_size": 2048},
        "vision_config": {"model_type": "qwen4_moe_vision", "depth": 24},
    }
    parsed = config_mapping[str(raw_cfg["model_type"])].from_dict(raw_cfg)
    assert isinstance(parsed, Qwen4ExpConfig)
    assert isinstance(parsed.text_config, Qwen4ExpTextConfig)
    assert isinstance(parsed.vision_config, Qwen4ExpVisionConfig)

    # Idempotent second call is a safe no-op.
    assert install_qwen4_moe_config_alias() is False

    # Native `qwen4_moe` implementation must NEVER be overwritten.
    class NativeQwen4MoeConfig:
        model_type = "qwen4_moe"

    native_mapping = _FakeLazyConfigMapping(
        {
            "qwen4_exp": Qwen4ExpConfig,
            "qwen4_moe": NativeQwen4MoeConfig,
        }
    )
    fake_cfg_auto.CONFIG_MAPPING = native_mapping  # type: ignore[attr-defined]
    fake_vllm_cfg._CONFIG_REGISTRY = {  # type: ignore[attr-defined]
        "qwen4_exp": Qwen4ExpConfig,
        "qwen4_moe": NativeQwen4MoeConfig,
    }
    assert install_qwen4_moe_config_alias() is False
    assert native_mapping["qwen4_moe"] is NativeQwen4MoeConfig
    assert fake_vllm_cfg._CONFIG_REGISTRY["qwen4_moe"] is NativeQwen4MoeConfig  # type: ignore[attr-defined]

    # `plugin.register()` also invokes the alias installer safely.
    plugin_register()


def test_qwen4_moe_config_alias_safe_noop_without_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "transformers.models.auto.configuration_auto", None)
    monkeypatch.setitem(sys.modules, "vllm.transformers_utils.config", None)
    assert install_qwen4_moe_config_alias() is False


# ---------------------------------------------------------------------------
# 1.2 `docker/entrypoint.sh` hub probe timeout, fallback hint & speculative-config
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _probe_http_server(status_code: int = 200) -> Iterator[tuple[str, list[str]]]:
    hits: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def _send(self) -> None:
            self.send_response(status_code)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_HEAD(self) -> None:  # noqa: N802
            hits.append("HEAD")
            self._send()

        def do_GET(self) -> None:  # noqa: N802
            hits.append("GET")
            self._send()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/", hits
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _dead_local_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/"


def _run_entrypoint(
    tmp_path: Path,
    args: list[str],
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    entrypoint = _REPO_ROOT / "docker" / "entrypoint.sh"
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir(exist_ok=True)
    fake_vllm = fake_bin / "vllm"
    fake_vllm.write_text(
        "#!/usr/bin/env bash\n"
        'printf "VLLM_USE_MODELSCOPE=%s\\n" "${VLLM_USE_MODELSCOPE-<unset>}"\n'
        'printf "ARGS=%s\\n" "$*"\n',
        encoding="utf-8",
    )
    fake_vllm.chmod(0o755)
    py_dir = str(Path(sys.executable).resolve().parent)
    env: dict[str, str] = {
        "PATH": f"{fake_bin}:{py_dir}:/usr/bin:/bin",
        "BITLOOM_VERIFY_OVERLAY_ON_START": "0",
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(entrypoint), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_entrypoint_local_model_with_remote_speculative_config_still_probes(
    tmp_path: Path,
) -> None:
    local_main = tmp_path / "local_main_model"
    local_main.mkdir()
    local_draft = tmp_path / "local_draft_model"
    local_draft.mkdir()

    remote_spec = json.dumps(
        {
            "method": "dflash",
            "model": "kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond",
            "num_speculative_tokens": 7,
        }
    )
    local_spec = json.dumps(
        {
            "method": "mtp",
            "model": str(local_draft),
            "num_speculative_tokens": 2,
        }
    )

    with _probe_http_server(status_code=200) as (probe_url, hits):
        # Local main + remote draft (`--speculative-config <json>`) MUST NOT skip probe.
        proc = _run_entrypoint(
            tmp_path,
            ["serve", str(local_main), "--speculative-config", remote_spec],
            {
                "BITLOOM_HUB": "auto",
                "BITLOOM_MODELSCOPE_PROBE_URL": probe_url,
                "BITLOOM_HUB_PROBE_TIMEOUT_S": "1.0",
            },
        )
        assert proc.returncode == 0, proc.stderr
        assert "VLLM_USE_MODELSCOPE=1" in proc.stdout
        assert hits == ["HEAD"]

        # Same with `--speculative-config=<json>` form.
        hits.clear()
        proc_eq = _run_entrypoint(
            tmp_path,
            ["serve", str(local_main), f"--speculative-config={remote_spec}"],
            {
                "BITLOOM_HUB": "auto",
                "BITLOOM_MODELSCOPE_PROBE_URL": probe_url,
                "BITLOOM_HUB_PROBE_TIMEOUT_S": "1.0",
            },
        )
        assert proc_eq.returncode == 0, proc_eq.stderr
        assert "VLLM_USE_MODELSCOPE=1" in proc_eq.stdout
        assert hits == ["HEAD"]

        # Local main + local draft DOES skip probe.
        hits.clear()
        proc_both_local = _run_entrypoint(
            tmp_path,
            ["serve", str(local_main), "--speculative-config", local_spec],
            {
                "BITLOOM_HUB": "auto",
                "BITLOOM_MODELSCOPE_PROBE_URL": probe_url,
            },
        )
        assert proc_both_local.returncode == 0, proc_both_local.stderr
        assert "VLLM_USE_MODELSCOPE=<unset>" in proc_both_local.stdout
        assert hits == []


def test_entrypoint_probe_fallback_warning_for_kuohao_and_default_timeout(
    tmp_path: Path,
) -> None:
    entrypoint_text = (_REPO_ROOT / "docker" / "entrypoint.sh").read_text(encoding="utf-8")
    assert "BITLOOM_HUB_PROBE_TIMEOUT_S" in entrypoint_text
    assert ":-3.0" in entrypoint_text

    dead_url = _dead_local_url()
    proc = _run_entrypoint(
        tmp_path,
        ["serve", "kuohao/SenseNova-Loop-9B-BitLoom-Gold"],
        {
            "BITLOOM_HUB": "auto",
            "BITLOOM_MODELSCOPE_PROBE_URL": dead_url,
            "BITLOOM_HUB_PROBE_TIMEOUT_S": "0.3",
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert "VLLM_USE_MODELSCOPE=<unset>" in proc.stdout
    assert "ModelScope probe timed out (>0.3s) -> falling back to Hugging Face" in proc.stderr
    assert "official kuohao/* BitLoom weights are hosted on ModelScope" in proc.stderr
    assert "-e BITLOOM_HUB=modelscope" in proc.stderr

    # Offline mode suppresses both probe and fallback warning.
    proc_offline = _run_entrypoint(
        tmp_path,
        ["serve", "kuohao/SenseNova-Loop-9B-BitLoom-Gold"],
        {
            "BITLOOM_HUB": "auto",
            "HF_HUB_OFFLINE": "1",
            "BITLOOM_MODELSCOPE_PROBE_URL": dead_url,
        },
    )
    assert proc_offline.returncode == 0, proc_offline.stderr
    assert "VLLM_USE_MODELSCOPE=<unset>" in proc_offline.stdout
    assert "falling back to Hugging Face" not in proc_offline.stderr


# ---------------------------------------------------------------------------
# 1.3 `bitloom_packer` CLI progress, CPU hint, --resume warning, clean errors, `gpu` extra
# ---------------------------------------------------------------------------


def _make_tiny_bf16_dense_checkpoint(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((64, 64)) * 0.02).astype(np.float32)
    norm = np.ones((64,), dtype=np.float32)
    write_safetensors_file(
        model_dir / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": w,
            "model.layers.0.input_layernorm.weight": norm,
        },
        bf16_keys={
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.input_layernorm.weight",
        },
    )
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 1}),
        encoding="utf-8",
    )


def test_cli_pack_gold_cpu_hint_progress_and_format03_resume_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src_dir = tmp_path / "tiny_bf16"
    out_dir = tmp_path / "tiny_gold_out"
    _make_tiny_bf16_dense_checkpoint(src_dir)

    rc = cli_main(
        [
            "pack-gold",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--resume",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err

    # stdout remains valid machine-readable JSON (unpolluted by progress/hints).
    payload = json.loads(captured.out)
    assert payload["format_version"] == "0.3"

    # stderr carries banner, CPU GPU-extra hint, and Format 0.3 --resume warning.
    assert "[bitloom] Packing " in captured.err
    assert "tier=gold, device=cpu" in captured.err
    assert "uv sync --extra gpu" in captured.err
    assert "--resume" in captured.err
    assert "Format 0.3" in captured.err


def test_cli_clean_error_handling_and_debug_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_src = tmp_path / "does_not_exist"
    out_dir = tmp_path / "out_missing"

    monkeypatch.delenv("BITLOOM_DEBUG", raising=False)
    rc = cli_main(["pack-gold", str(missing_src), "--output-dir", str(out_dir), "--device", "cpu"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "[bitloom] Error:" in captured.err
    assert "Traceback" not in captured.err

    monkeypatch.setenv("BITLOOM_DEBUG", "1")
    with pytest.raises(FileNotFoundError):
        cli_main(["pack-gold", str(missing_src), "--output-dir", str(out_dir), "--device", "cpu"])


def test_root_pyproject_exposes_gpu_extra() -> None:
    import tomllib  # noqa: PLC0415

    data = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    opt_deps = data.get("project", {}).get("optional-dependencies", {})
    assert "gpu" in opt_deps
    assert "bitloom-packer[gpu]" in opt_deps["gpu"]


# ---------------------------------------------------------------------------
# 1.4 `jit.py` diagnostics, `linear.py` LUT4_SILVER guard, `_engram_ple.py`, Dockerfile & README
# ---------------------------------------------------------------------------


def test_jit_prebuilt_rejection_reasons_and_missing_csrc_docker_hint(tmp_path: Path) -> None:
    prebuilt_dir = tmp_path / "prebuilt"
    so_rel = "bitloom_escape_int6_sm_80_86/bitloom_escape_int6_sm_80_86.so"
    so_path = prebuilt_dir / so_rel
    so_path.parent.mkdir(parents=True)
    so_path.write_bytes(b"\x7fELF")
    (prebuilt_dir / jit_mod.MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "archs": ["sm_80", "sm_86"],
                "torch_version": "2.14.0+cu130",
                "cuda_version": "13.0",
                "extensions": {
                    "escape_int6": {
                        "so_relpath": so_rel,
                        "archs": ["sm_80", "sm_86"],
                        "torch_version": "2.14.0+cu130",
                        "cuda_version": "13.0",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with mock.patch.dict(os.environ, {jit_mod.PREBUILT_KERNELS_ENV: str(prebuilt_dir)}, clear=True):
        # 1. GPU below minimum SM80.
        assert (
            jit_mod.find_prebuilt_extension_so(
                "escape_int6",
                target_arch="sm_75",
                torch_version="2.14.0+cu130",
                cuda_version="13.0",
            )
            is None
        )
        reasons_sm75 = " | ".join(jit_mod.get_last_prebuilt_rejection_reasons("escape_int6"))
        assert "GPU sm_75 < minimum sm_80" in reasons_sm75

        # 2. Uncovered SM architecture.
        assert (
            jit_mod.find_prebuilt_extension_so(
                "escape_int6",
                target_arch="sm_100",
                torch_version="2.14.0+cu130",
                cuda_version="13.0",
            )
            is None
        )
        reasons_sm100 = " | ".join(jit_mod.get_last_prebuilt_rejection_reasons("escape_int6"))
        assert "GPU sm_100 not in prebuilt manifest archs" in reasons_sm100

        # 3. PyTorch / CUDA ABI mismatch.
        assert (
            jit_mod.find_prebuilt_extension_so(
                "escape_int6",
                target_arch="sm_86",
                torch_version="2.15.0+cu130",
                cuda_version="13.0",
            )
            is None
        )
        reasons_abi = " | ".join(jit_mod.get_last_prebuilt_rejection_reasons("escape_int6"))
        assert "PyTorch/CUDA ABI mismatch" in reasons_abi

    # 4. Missing csrc error includes both the rejection diagnostics and official GHCR pull command.
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.15.0+cu130"
    fake_torch.version = types.SimpleNamespace(cuda="13.0")
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda: (8, 6),
    )
    missing_csrc = tmp_path / "empty_csrc"
    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch.object(jit_mod.importlib.util, "find_spec", return_value=object()),
        mock.patch.dict(os.environ, {jit_mod.CSRC_DIR_ENV: str(missing_csrc)}, clear=False),
        pytest.raises(RuntimeError) as exc_info,
    ):
        jit_mod.compile_kernel_extension("escape_int6", require_gpu=True)

    err_msg = str(exc_info.value)
    assert "PyTorch/CUDA ABI mismatch" in err_msg
    assert "docker pull ghcr.io/zji996/vllm-bitloom:v0.35.0" in err_msg


def test_linear_method_rejects_lut4_silver_with_clear_error() -> None:
    spec = LayerFormatSpec(
        primitive=FormatPrimitive.LUT4_SILVER,
        logical_bits=4,
        scale_granularity=ScaleGranularity.GROUP_64,
        k_group=64,
        sinq_absorbed=True,
        use_hadamard=False,
    )
    with pytest.raises(ValueError, match="lut4_silver.*MoE routed experts.*pack-gold"):
        BitLoomLinearMethod(None, spec, k_group=64)


def test_engram_full_cudagraph_error_includes_piecewise_cli_flag() -> None:
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            is_current_stream_capturing=lambda: True,
        )
    )
    with pytest.raises(RuntimeError) as exc_info:
        _assert_not_capturing_full_cudagraph(fake_torch)
    assert """--compilation-config '{"cudagraph_mode":"PIECEWISE"}'""" in str(exc_info.value)


def test_dockerfile_lock_dir_permissions_and_docker_readme_qwen4_direct() -> None:
    dockerfile_text = (_REPO_ROOT / "docker" / "Dockerfile.vllm-bitloom").read_text(
        encoding="utf-8"
    )
    assert "chmod 1777 /var/run/bitloom-locks" in dockerfile_text
    assert "ghcr.io/zji996/vllm-bitloom:v0.35.0" in dockerfile_text
    assert "v0.34.0" not in dockerfile_text

    docker_readme = (_REPO_ROOT / "docker" / "README.md").read_text(encoding="utf-8")
    assert "serve kuohao/Qwen4-35B-A3B-BitLoom-Gold" in docker_readme
    assert "ln -s /path/to/Qwen4-35B-A3B-BitLoom-Gold" not in docker_readme
