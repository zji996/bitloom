"""Top-level pytest discovery shim for W072 PLE pinned ring & Optane preadv/QoS/lease/SWA tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

_TARGET = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "vllm-plugin"
    / "tests"
    / "test_ple_ring_and_optane_preadv.py"
)
_SPEC = importlib.util.spec_from_file_location("_bitloom_pkg_tests_w072", _TARGET)
assert _SPEC is not None and _SPEC.loader is not None
_MOD: Any = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
for _name, _obj in vars(_MOD).items():
    if _name.startswith("test_") and callable(_obj):
        globals()[_name] = _obj
