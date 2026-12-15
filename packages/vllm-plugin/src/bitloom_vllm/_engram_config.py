"""Configuration, environment parsing, and Optane/DAX media guardrails for Engram tiering.

Internal module split out of :mod:`bitloom_vllm.engram_tier` to keep every
file compact and modular. Public and backward-compatible imports are
re-exported from :mod:`bitloom_vllm.engram_tier`.
"""

from __future__ import annotations

import errno
import logging
import math
import mmap
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger("bitloom_vllm.engram_tier")

ENGRAM_TIER_ENV = "VLLM_BITLOOM_ENGRAM_TIER"
OPTANE_PATH_ENV = "VLLM_BITLOOM_OPTANE_PATH"
ENGRAM_RAM_BUDGET_ENV = "VLLM_BITLOOM_ENGRAM_RAM_BUDGET_GIB"
ENGRAM_ALLOW_SSD_ENV = "VLLM_BITLOOM_ENGRAM_ALLOW_SSD"
ENGRAM_BITMAP_BF16_ENV = "VLLM_BITLOOM_ENGRAM_BITMAP_BF16"
ENGRAM_USE_THP_ENV = "VLLM_BITLOOM_ENGRAM_USE_THP"
ENGRAM_SORT_THRESHOLD_ENV = "VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD"
ENGRAM_NUM_LAYERS_ENV = "VLLM_BITLOOM_ENGRAM_NUM_LAYERS"
ENGRAM_SLOT_METADATA_BYTES_ENV = "VLLM_BITLOOM_ENGRAM_SLOT_METADATA_BYTES"
ENGRAM_PREFETCH_SLOTS_ENV = "VLLM_BITLOOM_ENGRAM_PREFETCH_SLOTS"

DEFAULT_NUM_PREFETCH_SLOTS = 2
MIN_NUM_PREFETCH_SLOTS = 2
MAX_NUM_PREFETCH_SLOTS = 4

DEFAULT_OPTANE_MOUNT = "/mnt/optane"  # sanitize: allow
_GIB = 1 << 30
_PAGE_ALIGN = 4096
# Calibrated per-slot Python/S3-FIFO steady-state metadata overhead
# (dict entry + _S3Entry + deque/ghost refs + optional BitmapBF16Row headers).
DEFAULT_HOT_SLOT_METADATA_BYTES = 320
_HOT_SLOT_METADATA_BYTES = DEFAULT_HOT_SLOT_METADATA_BYTES
_FALLOCATE_FALLBACK_ERRNOS: frozenset[int] = frozenset(
    {
        errno.EOPNOTSUPP,
        errno.ENOTSUP,
        errno.EINVAL,
        errno.ENOSYS,
    }
)
_DISABLED_VALUES = frozenset({"", "0", "false", "off", "none"})
_SORT_DISABLED_VALUES = frozenset({"false", "off", "none"})
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_VALID_TIERS = frozenset({"ram", "optane"})
_BF16_DTYPE_NAMES = frozenset({"bfloat16", "bf16"})

# Verified Intel Optane model keywords (NVMe & PCIe AIC families).
OPTANE_MODEL_KEYWORDS: tuple[str, ...] = (
    "OPTANE",
    "SSDPE21",
    "MEMPEK",
    "P5800X",
    "P5801X",
    "P4800X",
    "P1600X",
    "905P",
    "900P",
    "800P",
)
_OPTANE_UNAMBIGUOUS_KEYWORDS: tuple[str, ...] = (
    "OPTANE",
    "SSDPE21",
    "MEMPEK",
    "P5800X",
    "P5801X",
    "P4800X",
    "P1600X",
)
_OPTANE_SHORT_SERIES_RE = re.compile(r"\b(?:800P|900P|905P)\b")

_RAM_FS_TYPES = frozenset({"tmpfs", "ramfs"})
_NET_FS_TYPES = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smb",
        "smb3",
        "fuse.sshfs",
        "ceph",
        "glusterfs",
        "lustre",
        "9p",
        "virtiofs",
    }
)
_DAX_MOUNT_OPTIONS = frozenset({"dax", "dax=always", "fsdax", "devdax"})

_NVME_PART_RE = re.compile(r"^(nvme\d+n\d+)p\d+$")
_MMC_PART_RE = re.compile(r"^(mmcblk\d+)p\d+$")
_LOOP_PART_RE = re.compile(r"^(loop\d+)p\d+$")
_MD_PMEM_PART_RE = re.compile(r"^((?:md|pmem)\d+)p\d+$")
# Only strip partition digits from sd/hd/vd/xvd names; never strip md0/zram0/dm-0/pmem0.
_STD_PART_RE = re.compile(r"^((?:sd|hd|vd|xvd)[a-z]+)\d+$")

_MADV_WILLNEED = getattr(mmap, "MADV_WILLNEED", 3)
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)


class StorageMediaClass(str, Enum):
    """Hardware storage class inferred from mount table and sysfs metadata."""

    RAM = "ram"
    OPTANE_NVM = "optane_nvm"
    DAX = "dax"
    NAND_SSD = "nand_ssd"
    HDD_OR_NET = "hdd_or_net"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class StorageClassification:
    """Detailed result of classifying a host filesystem path."""

    path: str
    media_class: StorageMediaClass
    mount_point: str
    fs_type: str
    device: str
    block_device: str | None
    model: str | None
    rotational: bool | None
    mount_options: tuple[str, ...]
    reason: str

    @property
    def is_low_latency_nvm(self) -> bool:
        """Return True iff media is RAM, Intel Optane NVM, or DAX."""
        return self.media_class in (
            StorageMediaClass.RAM,
            StorageMediaClass.OPTANE_NVM,
            StorageMediaClass.DAX,
        )


class UnsupportedStorageMediaError(RuntimeError):
    """Raised when an Engram or KV tier path resolves to non-Optane/non-NVM media."""

    def __init__(self, classification: StorageClassification, message: str) -> None:
        super().__init__(message)
        self.classification = classification


def _parse_bool_env(
    env: Mapping[str, str] | None,
    name: str,
    default: bool = False,
) -> bool:
    source = os.environ if env is None else env
    raw = source.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUE_VALUES:
        return True
    if raw in _DISABLED_VALUES:
        return False
    raise ValueError(f"Invalid boolean value for {name}={raw!r}")


def _unescape_mount_field(text: str) -> str:
    return (
        text.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _base_block_device_name(
    device: str,
    *,
    dev_realpath: Callable[[str], str] = os.path.realpath,
) -> str | None:
    """Resolve symlinks (e.g. ``/dev/mapper/*``) and strip partition suffix."""
    if not device.startswith("/dev/"):
        return None
    resolved_dev = dev_realpath(device)
    if not resolved_dev.startswith("/dev/"):
        resolved_dev = device
    name = os.path.basename(resolved_dev)
    if not name:
        return None
    for pattern in (
        _NVME_PART_RE,
        _MMC_PART_RE,
        _LOOP_PART_RE,
        _MD_PMEM_PART_RE,
        _STD_PART_RE,
    ):
        match = pattern.match(name)
        if match:
            return match.group(1)
    return name


def _read_sysfs_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def _is_optane_model(model: str | None) -> bool:
    if not model:
        return False
    upper = model.upper()
    if any(keyword in upper for keyword in _OPTANE_UNAMBIGUOUS_KEYWORDS):
        return True
    # Short consumer/pro series codes (800P/900P/905P) require both INTEL and word boundaries
    # so consumer TLC SSDs like NM800PRO or FX900PRO are never misclassified as Optane.
    return "INTEL" in upper and _OPTANE_SHORT_SERIES_RE.search(upper) is not None


def _resolve_sysfs_block_devices(base_name: str, sys_block_root: Path) -> list[str]:
    """Recursively expand dm/md ``slaves/`` to leaf sysfs block device names."""
    leaves: list[str] = []
    seen: set[str] = set()

    def _walk(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        slaves_dir = sys_block_root / name / "slaves"
        slaves: list[str] = []
        if slaves_dir.is_dir():
            try:
                slaves = sorted(entry.name for entry in slaves_dir.iterdir())
            except OSError:
                slaves = []
        if not slaves:
            leaves.append(name)
            return
        for slave in slaves:
            slave_base = _base_block_device_name(f"/dev/{slave}", dev_realpath=lambda p: p) or slave
            _walk(slave_base)

    _walk(base_name)
    return leaves


def _inspect_block_device(
    base_name: str,
    sys_block_root: Path,
) -> tuple[StorageMediaClass, str | None, bool | None, str]:
    """Classify a Linux block device via ``<sys_block_root>/<dev>``."""
    candidates = _resolve_sysfs_block_devices(base_name, sys_block_root)
    models: list[str] = []
    rotational_flags: list[bool] = []
    dax_flags: list[bool] = []

    for cand in candidates:
        dev_dir = sys_block_root / cand
        if not dev_dir.exists():
            continue
        dax_raw = _read_sysfs_text(dev_dir / "queue" / "dax")
        if dax_raw == "1":
            dax_flags.append(True)
        model = _read_sysfs_text(dev_dir / "device" / "model") or _read_sysfs_text(
            dev_dir / "device" / "name"
        )
        if model:
            models.append(model)
        rot_raw = _read_sysfs_text(dev_dir / "queue" / "rotational")
        if rot_raw in ("0", "1"):
            rotational_flags.append(rot_raw == "1")

    joined_model = ", ".join(models) if models else None
    rotational: bool | None = any(rotational_flags) if rotational_flags else None

    if dax_flags and len(dax_flags) == len(candidates):
        return (
            StorageMediaClass.DAX,
            joined_model,
            rotational,
            f"block device {base_name!r} exposes queue/dax=1",
        )
    if candidates and len(models) == len(candidates) and all(_is_optane_model(m) for m in models):
        return (
            StorageMediaClass.OPTANE_NVM,
            joined_model,
            rotational,
            f"matched Intel Optane model {joined_model!r}",
        )
    if rotational is True:
        return (
            StorageMediaClass.HDD_OR_NET,
            joined_model,
            True,
            f"block device {base_name!r} is rotational (model={joined_model!r})",
        )
    if rotational is False:
        return (
            StorageMediaClass.NAND_SSD,
            joined_model,
            False,
            f"non-Optane flash SSD detected (model={joined_model!r})",
        )
    return (
        StorageMediaClass.UNKNOWN,
        joined_model,
        None,
        f"unable to determine media class for block device {base_name!r}",
    )


def classify_storage_path(
    path: str | os.PathLike[str],
    *,
    sys_block_root: str | os.PathLike[str] = "/sys/block",
    proc_mounts: str | os.PathLike[str] = "/proc/mounts",
    dev_realpath: Callable[[str], str] = os.path.realpath,
) -> StorageClassification:
    """Classify the backing storage media of ``path``.

    Resolves symlinks on ``path`` and ``/dev/mapper/*`` targets via ``realpath``
    to prevent symlink bypasses, and supports injectable ``sys_block_root`` and
    ``proc_mounts`` for pure-CPU deterministic unit testing.
    """
    norm_path = os.path.realpath(os.fspath(path))
    sys_root = Path(sys_block_root)
    mounts_file = Path(proc_mounts)

    best_match: tuple[str, str, str, tuple[str, ...]] | None = None
    try:
        lines = mounts_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        lines = []

    for line in lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        device = _unescape_mount_field(parts[0])
        mount_point = _unescape_mount_field(parts[1])
        fs_type = parts[2].lower()
        opts = tuple(opt.strip().lower() for opt in parts[3].split(",") if opt.strip())
        if mount_point == "/":
            matches = norm_path.startswith("/")
        else:
            matches = norm_path == mount_point or norm_path.startswith(mount_point + "/")
        if not matches:
            continue
        if best_match is None or len(mount_point) >= len(best_match[1]):
            best_match = (device, mount_point, fs_type, opts)

    if best_match is None:
        return StorageClassification(
            path=norm_path,
            media_class=StorageMediaClass.UNKNOWN,
            mount_point="",
            fs_type="",
            device="",
            block_device=None,
            model=None,
            rotational=None,
            mount_options=(),
            reason=f"no matching mount entry found in {mounts_file}",
        )

    device, mount_point, fs_type, opts = best_match

    if fs_type in _RAM_FS_TYPES:
        return StorageClassification(
            path=norm_path,
            media_class=StorageMediaClass.RAM,
            mount_point=mount_point,
            fs_type=fs_type,
            device=device,
            block_device=None,
            model=None,
            rotational=False,
            mount_options=opts,
            reason=f"memory-backed filesystem ({fs_type})",
        )

    if fs_type in _NET_FS_TYPES or device.startswith("//") or (":" in device and "/" in device):
        return StorageClassification(
            path=norm_path,
            media_class=StorageMediaClass.HDD_OR_NET,
            mount_point=mount_point,
            fs_type=fs_type,
            device=device,
            block_device=None,
            model=None,
            rotational=None,
            mount_options=opts,
            reason=f"network/remote filesystem ({fs_type}, device={device!r})",
        )

    if (
        any(opt in _DAX_MOUNT_OPTIONS or opt.startswith("dax=") for opt in opts)
        or device.startswith("/dev/pmem")
        or device.startswith("/dev/dax")
    ):
        return StorageClassification(
            path=norm_path,
            media_class=StorageMediaClass.DAX,
            mount_point=mount_point,
            fs_type=fs_type,
            device=device,
            block_device=_base_block_device_name(device, dev_realpath=dev_realpath),
            model=None,
            rotational=False,
            mount_options=opts,
            reason=f"DAX/PMEM direct-access mount ({fs_type}, device={device!r})",
        )

    base_block = _base_block_device_name(device, dev_realpath=dev_realpath)
    if base_block is None:
        return StorageClassification(
            path=norm_path,
            media_class=StorageMediaClass.UNKNOWN,
            mount_point=mount_point,
            fs_type=fs_type,
            device=device,
            block_device=None,
            model=None,
            rotational=None,
            mount_options=opts,
            reason=f"non-block mount source ({device!r}, fs={fs_type!r})",
        )

    media_class, model, rotational, reason = _inspect_block_device(base_block, sys_root)
    return StorageClassification(
        path=norm_path,
        media_class=media_class,
        mount_point=mount_point,
        fs_type=fs_type,
        device=device,
        block_device=base_block,
        model=model,
        rotational=rotational,
        mount_options=opts,
        reason=reason,
    )


def validate_optane_storage_path(
    path: str | os.PathLike[str],
    *,
    allow_ssd: bool = False,
    env: Mapping[str, str] | None = None,
    sys_block_root: str | os.PathLike[str] = "/sys/block",
    proc_mounts: str | os.PathLike[str] = "/proc/mounts",
    purpose: str = "Engram/KV offload",
) -> StorageClassification:
    """Enforce the RAM / Intel Optane / DAX storage guardrail (fail-closed by default)."""
    classification = classify_storage_path(
        path,
        sys_block_root=sys_block_root,
        proc_mounts=proc_mounts,
    )
    if classification.is_low_latency_nvm:
        return classification

    effective_allow_ssd = allow_ssd or _parse_bool_env(env, ENGRAM_ALLOW_SSD_ENV, default=False)
    if effective_allow_ssd:
        logger.warning(
            "BitLoom %s: allowing non-Optane storage at %r (media=%s, model=%r, reason=%s) "
            "because allow_ssd / %s=1 is explicitly enabled. Expect severe 4K random-read "
            "tail-latency spikes and flash write amplification on ordinary NAND SSDs or "
            "network storage.",
            purpose,
            classification.path,
            classification.media_class.value,
            classification.model,
            classification.reason,
            ENGRAM_ALLOW_SSD_ENV,
        )
        return classification

    raise UnsupportedStorageMediaError(
        classification,
        f"Refusing {purpose} on non-Optane storage {classification.path!r} "
        f"(detected media={classification.media_class.value}, device={classification.device!r}, "
        f"model={classification.model!r}: {classification.reason}). "
        f"BitLoom defaults to RAM -> Intel Optane / DAX NVM to avoid NAND SSD 4K random-read "
        f"tail-latency collapse and endurance wear. Mount an Intel Optane/DAX volume and set "
        f"{OPTANE_PATH_ENV}=<OPTANE_MOUNT>, or explicitly override at your own risk with "
        f"{ENGRAM_ALLOW_SSD_ENV}=1 (allow_ssd=True).",
    )


@dataclass(frozen=True)
class EngramTierPolicy:
    """Resolved tiering policy for BitLoom N-gram / Engram offload."""

    enabled: bool = False
    raw_mode: str = "auto"
    tiers: tuple[str, ...] = ("ram", "optane")
    optane_path: str | None = None
    ram_budget_bytes: int | None = None
    allow_ssd: bool = False
    use_bitmap_bf16: bool = False
    use_thp: bool = True
    prefetch_workers: int = 4
    num_engram_layers: int = 1
    hot_slot_metadata_bytes: int = DEFAULT_HOT_SLOT_METADATA_BYTES
    num_prefetch_slots: int = DEFAULT_NUM_PREFETCH_SLOTS

    def __post_init__(self) -> None:
        if not (MIN_NUM_PREFETCH_SLOTS <= int(self.num_prefetch_slots) <= MAX_NUM_PREFETCH_SLOTS):
            raise ValueError(
                f"num_prefetch_slots must be in "
                f"[{MIN_NUM_PREFETCH_SLOTS}, {MAX_NUM_PREFETCH_SLOTS}], "
                f"got {self.num_prefetch_slots}"
            )

    @property
    def uses_optane(self) -> bool:
        return "optane" in self.tiers

    @property
    def uses_ram(self) -> bool:
        return "ram" in self.tiers

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        default_optane_probe: str = DEFAULT_OPTANE_MOUNT,
        path_exists: Any = os.path.isdir,
    ) -> EngramTierPolicy:
        """Parse ``VLLM_BITLOOM_ENGRAM_*`` and ``VLLM_BITLOOM_OPTANE_PATH`` variables."""
        source = os.environ if env is None else env
        raw_tier = source.get(ENGRAM_TIER_ENV, "").strip().lower()
        explicit_optane = source.get(OPTANE_PATH_ENV, "").strip()

        if raw_tier in _DISABLED_VALUES - {""}:
            enabled = False
            raw_mode = raw_tier
            tiers: tuple[str, ...] = ("ram", "optane")
        elif not raw_tier:
            enabled = bool(explicit_optane)
            raw_mode = "auto"
            tiers = ("ram", "optane")
        elif raw_tier in ("auto", "1", "true"):
            enabled = True
            raw_mode = "auto"
            tiers = ("ram", "optane")
        else:
            parsed = tuple(part.strip() for part in raw_tier.split(",") if part.strip())
            if not parsed or any(part not in _VALID_TIERS for part in parsed):
                raise ValueError(
                    f"Invalid {ENGRAM_TIER_ENV}={raw_tier!r}; expected 'auto', 'ram', 'optane', "
                    "or 'ram,optane'"
                )
            # Deduplicate preserving order
            deduped: list[str] = []
            for item in parsed:
                if item not in deduped:
                    deduped.append(item)
            enabled = True
            raw_mode = ",".join(deduped)
            tiers = tuple(deduped)

        optane_path: str | None = explicit_optane or None
        if optane_path is None and "optane" in tiers and default_optane_probe:
            if path_exists(default_optane_probe):
                optane_path = default_optane_probe

        ram_budget_bytes: int | None = None
        raw_budget = source.get(ENGRAM_RAM_BUDGET_ENV, "").strip()
        if raw_budget:
            try:
                budget_gib = float(raw_budget)
            except ValueError as exc:
                raise ValueError(f"Invalid {ENGRAM_RAM_BUDGET_ENV}={raw_budget!r}") from exc
            if not math.isfinite(budget_gib) or budget_gib <= 0.0:
                raise ValueError(f"{ENGRAM_RAM_BUDGET_ENV} must be > 0 GiB, got {budget_gib}")
            ram_budget_bytes = int(round(budget_gib * _GIB))

        allow_ssd = _parse_bool_env(source, ENGRAM_ALLOW_SSD_ENV, default=False)
        use_bitmap_bf16 = _parse_bool_env(source, ENGRAM_BITMAP_BF16_ENV, default=False)
        use_thp = _parse_bool_env(source, ENGRAM_USE_THP_ENV, default=True)

        num_engram_layers = 1
        raw_layers = source.get(ENGRAM_NUM_LAYERS_ENV, "").strip()
        if raw_layers:
            try:
                num_engram_layers = int(raw_layers)
            except ValueError as exc:
                raise ValueError(f"Invalid {ENGRAM_NUM_LAYERS_ENV}={raw_layers!r}") from exc
            if num_engram_layers <= 0:
                raise ValueError(f"{ENGRAM_NUM_LAYERS_ENV} must be >= 1, got {num_engram_layers}")

        hot_slot_metadata_bytes = DEFAULT_HOT_SLOT_METADATA_BYTES
        raw_slot_meta = source.get(ENGRAM_SLOT_METADATA_BYTES_ENV, "").strip()
        if raw_slot_meta:
            try:
                hot_slot_metadata_bytes = int(raw_slot_meta)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid {ENGRAM_SLOT_METADATA_BYTES_ENV}={raw_slot_meta!r}"
                ) from exc
            if hot_slot_metadata_bytes < 0:
                raise ValueError(
                    f"{ENGRAM_SLOT_METADATA_BYTES_ENV} must be >= 0, got {hot_slot_metadata_bytes}"
                )

        num_prefetch_slots = DEFAULT_NUM_PREFETCH_SLOTS
        raw_slots = source.get(ENGRAM_PREFETCH_SLOTS_ENV, "").strip()
        if raw_slots:
            try:
                num_prefetch_slots = int(raw_slots)
            except ValueError as exc:
                raise ValueError(f"Invalid {ENGRAM_PREFETCH_SLOTS_ENV}={raw_slots!r}") from exc
            if not (MIN_NUM_PREFETCH_SLOTS <= num_prefetch_slots <= MAX_NUM_PREFETCH_SLOTS):
                raise ValueError(
                    f"{ENGRAM_PREFETCH_SLOTS_ENV} must be in "
                    f"[{MIN_NUM_PREFETCH_SLOTS}, {MAX_NUM_PREFETCH_SLOTS}], "
                    f"got {num_prefetch_slots}"
                )

        return cls(
            enabled=enabled,
            raw_mode=raw_mode,
            tiers=tiers,
            optane_path=optane_path,
            ram_budget_bytes=ram_budget_bytes,
            allow_ssd=allow_ssd,
            use_bitmap_bf16=use_bitmap_bf16,
            use_thp=use_thp,
            num_engram_layers=num_engram_layers,
            hot_slot_metadata_bytes=hot_slot_metadata_bytes,
            num_prefetch_slots=num_prefetch_slots,
        )


def is_engram_tier_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Fast check for whether BitLoom tiered Engram offload is enabled."""
    return EngramTierPolicy.from_env(env, path_exists=lambda _p: False).enabled


def parse_sort_threshold_override(
    env: Mapping[str, str] | None = None,
) -> tuple[int | None, int | None] | None:
    """Parse ``VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD`` as ``(sort_min_rows, inline_min_tokens)``.

    Returns:
    - ``None`` when unset/empty (keep platform default).
    - ``(None, None)`` when explicitly disabled via ``off`` / ``false`` / ``none``.
    - ``(0, None)`` when set to ``0`` (always sort, default inline disabled).
    """
    source = os.environ if env is None else env
    raw = source.get(ENGRAM_SORT_THRESHOLD_ENV, "").strip()
    if not raw:
        return None
    if raw.lower() in _SORT_DISABLED_VALUES:
        return None, None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) > 2:
        raise ValueError(
            f"Invalid {ENGRAM_SORT_THRESHOLD_ENV}={raw!r}; expected '<rows>' or '<rows>,<tokens>'"
        )

    def _parse_opt_int(token: str) -> int | None:
        if not token or token.lower() in _SORT_DISABLED_VALUES:
            return None
        val = int(token)
        if val < 0:
            raise ValueError(f"{ENGRAM_SORT_THRESHOLD_ENV} values must be >= 0, got {val}")
        return val

    sort_rows = _parse_opt_int(parts[0])
    inline_tokens = _parse_opt_int(parts[1]) if len(parts) == 2 else None
    return sort_rows, inline_tokens
