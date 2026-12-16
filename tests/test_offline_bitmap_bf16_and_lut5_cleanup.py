"""Top-level pytest entrypoint for offline `bitmap_bf16` linear loader & `lut5_sel` leak tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _reexport_test_functions(rel_path: str) -> None:
    target = _REPO_ROOT / rel_path
    if not target.is_file():
        return
    mod_name = "_bitloom_pkg_tests_" + target.stem
    spec = importlib.util.spec_from_file_location(mod_name, target)
    if spec is None or spec.loader is None:
        return
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, obj in vars(module).items():
        if name.startswith("test_") and callable(obj):
            globals()[name] = obj


_reexport_test_functions("packages/vllm-plugin/tests/test_offline_bitmap_bf16_and_lut5_cleanup.py")
