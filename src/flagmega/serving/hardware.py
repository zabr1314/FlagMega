# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime hardware model detection, alias resolution, and exact card-model matching."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError

# Canonical card model SKU -> (vendor, target_arch, arch, aliases)
_KNOWN_HARDWARE: Mapping[str, tuple[str, str, str, tuple[str, ...]]] = {
    "nvidia-rtx5060ti": ("nvidia", "nvidia-sm120", "sm120", ("rtx5060ti", "5060ti", "rtx-5060-ti", "5060-ti")),
    "nvidia-rtx5070": ("nvidia", "nvidia-sm120", "sm120", ("rtx5070", "5070", "rtx-5070")),
    "nvidia-rtx5070ti": ("nvidia", "nvidia-sm120", "sm120", ("rtx5070ti", "5070ti", "rtx-5070-ti")),
    "nvidia-rtx5080": ("nvidia", "nvidia-sm120", "sm120", ("rtx5080", "5080", "rtx-5080")),
    "nvidia-rtx5090": ("nvidia", "nvidia-sm120", "sm120", ("rtx5090", "5090", "rtx-5090")),
    "nvidia-rtxpro6000": ("nvidia", "nvidia-sm120", "sm120", ("rtxpro6000", "rtx-pro-6000", "pro6000")),
    "nvidia-h800-sxm": ("nvidia", "nvidia-sm90", "sm90", ("nvidia-h800", "h800", "h800-sxm")),
    "nvidia-h100-sxm": ("nvidia", "nvidia-sm90", "sm90", ("nvidia-h100", "h100", "h100-sxm")),
    "nvidia-h200-sxm": ("nvidia", "nvidia-sm90", "sm90", ("nvidia-h200", "h200", "h200-sxm")),
    "nvidia-h20-sxm": ("nvidia", "nvidia-sm90", "sm90", ("nvidia-h20", "h20", "h20-sxm")),
    "nvidia-rtx4090": ("nvidia", "nvidia-sm89", "sm89", ("rtx4090", "4090", "rtx-4090")),
    "nvidia-l40s": ("nvidia", "nvidia-sm89", "sm89", ("l40s",)),
    "nvidia-l40": ("nvidia", "nvidia-sm89", "sm89", ("l40",)),
    "amd-r9700": ("amd", "amd-gfx1201", "gfx1201", ("r9700", "radeon-ai-pro-r9700")),
    "amd-rx9070xt": ("amd", "amd-gfx1201", "gfx1201", ("rx9070xt", "9070xt", "rx-9070-xt")),
    "amd-w7900": ("amd", "amd-gfx1100", "gfx1100", ("w7900", "radeon-pro-w7900")),
    "amd-rx7900xtx": ("amd", "amd-gfx1100", "gfx1100", ("rx7900xtx", "7900xtx", "rx-7900-xtx")),
    "amd-ryzen-ai-max-395": (
        "amd",
        "amd-gfx1151",
        "gfx1151",
        ("ryzen-ai-max-395", "ryzen-ai-max-plus-395", "radeon-8060s", "8060s"),
    ),
    "amd-mi300x": ("amd", "amd-gfx942", "gfx942", ("mi300x", "instinct-mi300x", "mi300x-192gb")),
    "amd-mi308x": ("amd", "amd-gfx942", "gfx942", ("mi308x", "instinct-mi308x", "mi308x-192gb")),
    "amd-mi325x": ("amd", "amd-gfx942", "gfx942", ("mi325x", "instinct-mi325x")),
    "amd-mi300a": ("amd", "amd-gfx942", "gfx942", ("mi300a", "instinct-mi300a")),
    "ascend-910c-24aic": ("ascend", "ascend-910", "910", ("ascend-910c", "910c")),
    "ascend-910b-24aic": ("ascend", "ascend-910", "910", ("ascend-910b", "910b", "910b-24aic")),
    "ascend-910b-20aic": ("ascend", "ascend-910", "910", ("910b-20aic",)),
    "iluvatar-bi-v150": ("iluvatar", "iluvatar-bi-v150", "bi-v150", ("bi-v150", "biv150")),
    "qualcomm-x2-elite-extreme": (
        "qualcomm",
        "hexagon-v81",
        "v81",
        ("x2-elite-extreme", "x2ee", "x2e94100", "snapdragon-x2-elite-extreme"),
    ),
    "qualcomm-x2-elite": (
        "qualcomm",
        "hexagon-v81",
        "v81",
        ("x2-elite", "x2e", "x2e88100", "snapdragon-x2-elite"),
    ),
    "spacemit-k3": ("spacemit", "spacemit-k3", "k3", ("k3", "spacemit-k3-pico-itx")),
}

# Architecture-only tokens that cannot uniquely identify a card model.
_ARCH_ONLY_EXAMPLES: Mapping[str, tuple[str, ...]] = {
    "nvidia-sm120": ("nvidia-rtx5060ti", "nvidia-rtx5090"),
    "sm120": ("nvidia-rtx5060ti", "nvidia-rtx5090"),
    "nvidia-sm90": ("nvidia-h800-sxm", "nvidia-h100-sxm", "nvidia-h20-sxm"),
    "sm90": ("nvidia-h800-sxm", "nvidia-h100-sxm", "nvidia-h20-sxm"),
    "nvidia-sm89": ("nvidia-rtx4090", "nvidia-l40s"),
    "sm89": ("nvidia-rtx4090", "nvidia-l40s"),
    "amd-gfx1201": ("amd-r9700", "amd-rx9070xt"),
    "gfx1201": ("amd-r9700", "amd-rx9070xt"),
    "amd-gfx1100": ("amd-w7900", "amd-rx7900xtx"),
    "gfx1100": ("amd-w7900", "amd-rx7900xtx"),
    "amd-gfx1151": ("amd-ryzen-ai-max-395",),
    "gfx1151": ("amd-ryzen-ai-max-395",),
    "amd-gfx942": ("amd-mi300x", "amd-mi308x", "amd-mi325x", "amd-mi300a"),
    "gfx942": ("amd-mi300x", "amd-mi308x", "amd-mi325x", "amd-mi300a"),
    "ascend-910": ("ascend-910b-24aic", "ascend-910b-20aic", "ascend-910c-24aic"),
    "hexagon-v81": ("qualcomm-x2-elite-extreme", "qualcomm-x2-elite"),
    "hexagon-v73": ("qualcomm-x2-elite-extreme", "qualcomm-x2-elite"),
}

_CUDA_CC_NAME_MATCHERS: tuple[tuple[tuple[int, int], str, str, int | None], ...] = (
    ((12, 0), r"\b5060\s*ti\b", "nvidia-rtx5060ti", 36),
    ((12, 0), r"\b5090\b", "nvidia-rtx5090", 170),
    ((12, 0), r"\b5080\b", "nvidia-rtx5080", None),
    ((12, 0), r"\b5070\s*ti\b", "nvidia-rtx5070ti", None),
    ((12, 0), r"\b5070\b", "nvidia-rtx5070", None),
    ((12, 0), r"\bpro\s*6000\b", "nvidia-rtxpro6000", None),
    ((9, 0), r"\bh800\b", "nvidia-h800-sxm", 132),
    ((9, 0), r"\bh200\b", "nvidia-h200-sxm", None),
    ((9, 0), r"\bh20\b", "nvidia-h20-sxm", 78),
    ((9, 0), r"\bh100\b", "nvidia-h100-sxm", None),
    ((8, 9), r"\b4090\b", "nvidia-rtx4090", 128),
    ((8, 9), r"\bl40s\b", "nvidia-l40s", None),
    ((8, 9), r"\bl40\b", "nvidia-l40", None),
)

_ROCM_NAME_MATCHERS: tuple[tuple[str, str], ...] = (
    (r"\bmi325x\b", "amd-mi325x"),
    (r"\bmi308x\b", "amd-mi308x"),
    (r"\bmi300x\b", "amd-mi300x"),
    (r"\bmi300a\b", "amd-mi300a"),
    (r"\br9700\b", "amd-r9700"),
    (r"\b9070\s*xt\b", "amd-rx9070xt"),
    (r"\bw7900\b", "amd-w7900"),
    (r"\b7900\s*xtx\b", "amd-rx7900xtx"),
    (r"\b8060s\b", "amd-ryzen-ai-max-395"),
    (r"\bryzen\s+ai\s+max(?:\s*\+)?\s+395\b", "amd-ryzen-ai-max-395"),
)

_QUALCOMM_NAME_MATCHERS: tuple[tuple[str, str], ...] = (
    (r"\bx2e94100\b|\bx2\s+elite\s+extreme\b", "qualcomm-x2-elite-extreme"),
    (r"\bx2e88100\b|\bx2\s+elite\b", "qualcomm-x2-elite"),
)


def normalize_token(value: str) -> str:
    """Normalize hardware identifiers into lowercase hyphen-separated form."""
    return re.sub(r"[^a-z0-9]+", "-", value.strip().casefold()).strip("-")


def _compact_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.strip().casefold())


def _build_alias_lookup() -> dict[str, tuple[str, str, str, str]]:
    lookup: dict[str, tuple[str, str, str, str]] = {}
    for canonical, (vendor, target, arch, aliases) in _KNOWN_HARDWARE.items():
        entry = (vendor, target, arch, canonical)
        for token in (canonical, *aliases):
            lookup[normalize_token(token)] = entry
            lookup[_compact_token(token)] = entry
    return lookup


_ALIAS_LOOKUP = _build_alias_lookup()


def known_hardware_models() -> tuple[str, ...]:
    """Return all registered canonical hardware card model IDs."""
    return tuple(sorted(_KNOWN_HARDWARE))


@dataclass(frozen=True)
class HardwareProfile:
    """Detected or explicitly requested hardware card model for artifact selection."""

    vendor: str
    target: str
    hardware: str
    arch: str
    device: str
    device_name: str | None = None
    sm_count: int | None = None
    vram_bytes: int | None = None
    compute_capability: tuple[int, int] | None = None
    detected: bool = False

    def match_keys(self) -> tuple[str, ...]:
        """Return ordered card-model match keys (never bare architecture targets)."""
        keys: list[str] = []
        known = _KNOWN_HARDWARE.get(self.hardware)
        candidates = [self.hardware]
        if known is not None:
            candidates.extend(known[3])
        for item in candidates:
            norm = normalize_token(item)
            if norm and norm not in keys:
                keys.append(norm)
        return tuple(keys)

    def to_dict(self) -> dict[str, object]:
        return {
            "vendor": self.vendor,
            "target": self.target,
            "hardware": self.hardware,
            "arch": self.arch,
            "device": self.device,
            "device_name": self.device_name,
            "sm_count": self.sm_count,
            "vram_bytes": self.vram_bytes,
            "compute_capability": list(self.compute_capability) if self.compute_capability is not None else None,
            "detected": self.detected,
            "match_keys": list(self.match_keys()),
        }


def parse_hardware_spec(hardware: str) -> tuple[str, str, str, str]:
    """Resolve an explicit hardware card model to (vendor, target, arch, hardware_id).

    Architecture-only targets (such as ``nvidia-sm120`` or ``nvidia-sm90``) are rejected
    because FlagMega artifacts are compiled for a specific card model (SM count, VRAM,
    placement, and staging plan).
    """
    norm = normalize_token(hardware)
    compact = _compact_token(hardware)
    if norm in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[norm]
    if compact in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[compact]
    if norm in _ARCH_ONLY_EXAMPLES:
        examples = ", ".join(_ARCH_ONLY_EXAMPLES[norm])
        raise ArtifactError(
            f"{hardware!r} is an architecture target, not a specific hardware card model. "
            f"Specify an exact card model instead (for example: {examples})."
        )
    raise ArtifactError(
        f"Unknown hardware card model {hardware!r}. "
        f"Supported card models: {', '.join(known_hardware_models())}."
    )


def canonicalize_hardware_id(hardware: str) -> str | None:
    """Return the canonical card model ID if known, otherwise None."""
    norm = normalize_token(hardware)
    compact = _compact_token(hardware)
    entry = _ALIAS_LOOKUP.get(norm) or _ALIAS_LOOKUP.get(compact)
    return None if entry is None else entry[3]


def _slugify_unknown_card(vendor: str, device_name: str, arch: str) -> str:
    slug = normalize_token(device_name)
    if slug:
        if not slug.startswith(f"{vendor}-"):
            slug = f"{vendor}-{slug}"
        return slug
    return f"{vendor}-{arch}-unknown"


def _match_nvidia_sku(cc: tuple[int, int], device_name: str, sm_count: int) -> str:
    lowered = re.sub(r"[\W_]+", " ", device_name.casefold())
    for matcher_cc, pattern, sku, expected_sm in _CUDA_CC_NAME_MATCHERS:
        if matcher_cc != cc:
            continue
        if re.search(pattern, lowered) and (expected_sm is None or sm_count == expected_sm or sm_count <= 0):
            return sku
    for matcher_cc, pattern, sku, _ in _CUDA_CC_NAME_MATCHERS:
        if matcher_cc == cc and re.search(pattern, lowered):
            return sku
    return _slugify_unknown_card("nvidia", device_name, f"sm{cc[0]}{cc[1]}")


def _match_rocm_sku(arch: str, device_name: str) -> str:
    lowered = re.sub(r"[\W_]+", " ", device_name.casefold())
    for pattern, sku in _ROCM_NAME_MATCHERS:
        if re.search(pattern, lowered):
            return sku
    return _slugify_unknown_card("amd", device_name, arch or "unknown")


def _detect_cuda_or_hip(torch: Any, device: str) -> HardwareProfile | None:
    if not hasattr(torch, "cuda") or not torch.cuda.is_available():
        return None
    selected = device if device.startswith("cuda") else "cuda:0"
    props = torch.cuda.get_device_properties(selected)
    device_name = str(getattr(props, "name", "") or "")
    sm_count = int(getattr(props, "multi_processor_count", 0) or 0) or None
    vram_bytes = int(getattr(props, "total_memory", 0) or 0) or None
    major = int(getattr(props, "major", 0) or 0)
    minor = int(getattr(props, "minor", 0) or 0)
    cc = (major, minor) if major or minor else None

    if getattr(torch, "corex", False):
        return HardwareProfile(
            vendor="iluvatar",
            target="iluvatar-bi-v150",
            hardware="iluvatar-bi-v150",
            arch="bi-v150",
            device=selected,
            device_name=device_name or None,
            sm_count=sm_count,
            vram_bytes=vram_bytes,
            compute_capability=cc,
            detected=True,
        )

    if getattr(getattr(torch, "version", None), "hip", None) is not None:
        raw_arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0].strip().casefold()
        arch = raw_arch or (f"gfx{major}{minor}" if cc is not None else "unknown")
        target = f"amd-{arch}"
        hardware = _match_rocm_sku(arch, device_name)
        return HardwareProfile(
            vendor="amd",
            target=target,
            hardware=hardware,
            arch=arch,
            device=selected,
            device_name=device_name or None,
            sm_count=sm_count,
            vram_bytes=vram_bytes,
            compute_capability=cc,
            detected=True,
        )

    if cc is None:
        return None
    arch = f"sm{cc[0]}{cc[1]}"
    target = f"nvidia-{arch}"
    hardware = _match_nvidia_sku(cc, device_name, sm_count or 0)
    return HardwareProfile(
        vendor="nvidia",
        target=target,
        hardware=hardware,
        arch=arch,
        device=selected,
        device_name=device_name or None,
        sm_count=sm_count,
        vram_bytes=vram_bytes,
        compute_capability=cc,
        detected=True,
    )


def _detect_ascend(torch: Any, device: str) -> HardwareProfile | None:
    npu = getattr(torch, "npu", None)
    if npu is None:
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            return None
        npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        return None
    selected = device if device.startswith("npu") else "npu:0"
    props = npu.get_device_properties(selected)
    device_name = str(getattr(props, "name", "") or "")
    lowered = device_name.casefold()
    aic = int(getattr(props, "cube_core_num", 0) or 0) or None
    vram_bytes = int(getattr(props, "total_memory", 0) or 0) or None
    if "910c" in lowered or "93" in lowered:
        hardware = "ascend-910c-24aic"
    elif "910b" in lowered:
        hardware = "ascend-910b-20aic" if aic == 20 else "ascend-910b-24aic"
    else:
        hardware = _slugify_unknown_card("ascend", device_name, "910")
    return HardwareProfile(
        vendor="ascend",
        target="ascend-910",
        hardware=hardware,
        arch="910",
        device=selected,
        device_name=device_name or None,
        sm_count=aic,
        vram_bytes=vram_bytes,
        compute_capability=None,
        detected=True,
    )


def _match_qualcomm_sku(device_name: str) -> str:
    lowered = re.sub(r"[\W_]+", " ", device_name.casefold())
    for pattern, sku in _QUALCOMM_NAME_MATCHERS:
        if re.search(pattern, lowered):
            return sku
    return _slugify_unknown_card("qualcomm", device_name, "v81")


def _windows_processor_name() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(value).strip() or None
    except OSError:
        return None


def _windows_total_memory_bytes() -> int | None:
    if sys.platform != "win32":
        return None
    try:
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys) or None
    except (AttributeError, OSError):
        return None
    return None


def _windows_has_hexagon_driver() -> bool:
    if sys.platform != "win32":
        return False
    repo = Path(r"C:\Windows\System32\DriverStore\FileRepository")
    if not repo.is_dir():
        return False
    return any(entry.is_dir() for entry in repo.glob("qcnspmcdm*"))


def _detect_qualcomm_hexagon(device: str) -> HardwareProfile | None:
    if sys.platform != "win32" or platform.machine().upper() not in {"ARM64", "AARCH64"}:
        return None
    if not _windows_has_hexagon_driver():
        return None
    device_name = _windows_processor_name() or ""
    if not device_name or ("qualcomm" not in device_name.casefold() and "snapdragon" not in device_name.casefold()):
        return None
    hardware = _match_qualcomm_sku(device_name)
    selected = device if device.startswith("hexagon") else "hexagon:0"
    return HardwareProfile(
        vendor="qualcomm",
        target="hexagon-v81",
        hardware=hardware,
        arch="v81",
        device=selected,
        device_name=device_name,
        sm_count=None,
        vram_bytes=_windows_total_memory_bytes(),
        compute_capability=None,
        detected=True,
    )


def _host_ram_bytes(*, proc_root: Path = Path("/proc")) -> int | None:
    try:
        for line in (proc_root / "meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def _detect_spacemit_k3(
    *,
    machine: str | None = None,
    proc_root: Path = Path("/proc"),
) -> HardwareProfile | None:
    arch_machine = (machine or platform.machine() or "").casefold()
    if arch_machine != "riscv64":
        return None
    compat_text = ""
    model_text = ""
    for rel, target in (("device-tree/compatible", "compat"), ("device-tree/model", "model")):
        try:
            raw = (proc_root / rel).read_bytes().replace(b"\x00", b"\n").decode("utf-8", errors="replace").strip()
        except OSError:
            continue
        if target == "compat":
            compat_text = raw
        else:
            model_text = raw
    haystack = f"{compat_text}\n{model_text}".casefold()
    if "spacemit,k3" not in haystack and not ("spacemit" in haystack and "k3" in haystack):
        return None
    device_name = model_text.splitlines()[0].strip() if model_text else "SpacemiT K3"
    return HardwareProfile(
        vendor="spacemit",
        target="spacemit-k3",
        hardware="spacemit-k3",
        arch="k3",
        device="cpu",
        device_name=device_name,
        sm_count=os.cpu_count() or None,
        vram_bytes=_host_ram_bytes(proc_root=proc_root),
        compute_capability=None,
        detected=True,
    )


def _detect_cpu_or_k3(device: str) -> HardwareProfile:
    k3 = _detect_spacemit_k3()
    if k3 is not None:
        return k3
    return HardwareProfile("cpu", "cpu", "cpu", "cpu", device, device_name="CPU", detected=True)


def detect_hardware(device: str | None = None, *, torch_module: Any = None) -> HardwareProfile:
    """Auto-detect the active accelerator card model."""
    requested = None if device in (None, "", "auto") else str(device)
    if requested == "cpu":
        return _detect_cpu_or_k3("cpu")

    if requested is not None and requested.startswith("hexagon"):
        profile = _detect_qualcomm_hexagon(requested)
        if profile is not None:
            return profile
        raise ArtifactError(f"Requested Qualcomm Hexagon device {requested!r} is not available.")

    torch = torch_module
    if torch is None:
        try:
            import torch as imported_torch
        except ImportError:
            torch = None
        else:
            torch = imported_torch

    if torch is not None:
        if requested is not None and requested.startswith("npu"):
            profile = _detect_ascend(torch, requested)
            if profile is not None:
                return profile
            raise ArtifactError(f"Requested Ascend device {requested!r} is not available.")

        for probe in (_detect_cuda_or_hip, _detect_ascend):
            try:
                profile = probe(torch, requested or "auto")
            except (RuntimeError, ValueError, TypeError, AssertionError, OSError):
                profile = None
            if profile is not None:
                return profile
    elif requested is not None and requested.startswith("npu"):
        raise ArtifactError(f"Requested Ascend device {requested!r} is not available.")

    if torch_module is None:
        try:
            profile = _detect_qualcomm_hexagon(requested or "auto")
        except OSError:
            profile = None
        if profile is not None:
            return profile

    return _detect_cpu_or_k3(requested or "cpu")


def _default_device_for_vendor(vendor: str) -> str:
    if vendor in {"nvidia", "amd", "iluvatar"}:
        return "cuda:0"
    if vendor == "ascend":
        return "npu:0"
    if vendor == "qualcomm":
        return "hexagon:0"
    return "cpu"


def resolve_hardware(
    *,
    hardware: str | None = None,
    device: str | None = None,
    torch_module: Any = None,
) -> HardwareProfile:
    """Resolve an exact hardware card model from explicit --hardware or live auto-detection."""
    explicit_hardware = None if hardware in (None, "", "auto") else hardware
    explicit_device = None if device in (None, "", "auto") else device

    if explicit_hardware is None:
        return detect_hardware(explicit_device, torch_module=torch_module)

    vendor, canonical_target, arch, hardware_id = parse_hardware_spec(explicit_hardware)
    resolved_device = explicit_device or _default_device_for_vendor(vendor)
    return HardwareProfile(
        vendor=vendor,
        target=canonical_target,
        hardware=hardware_id,
        arch=arch,
        device=resolved_device,
        detected=False,
    )


def _variant_hardware_tokens(variant: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    hw_tokens: set[str] = set()
    for raw in variant.get("hardware", ()) or ():
        if isinstance(raw, str) and raw.strip():
            canonical = canonicalize_hardware_id(raw)
            for item in (raw, canonical) if canonical else (raw,):
                hw_tokens.add(normalize_token(item))
                hw_tokens.add(_compact_token(item))
    target_tokens: set[str] = set()
    raw_target = variant.get("target")
    if isinstance(raw_target, str) and raw_target.strip():
        target_tokens.add(normalize_token(raw_target))
        target_tokens.add(_compact_token(raw_target))
    return hw_tokens, target_tokens


def _fits_vram(variant: Mapping[str, Any], profile: HardwareProfile) -> bool:
    min_vram_gb = variant.get("min_vram_gb")
    if min_vram_gb is None or profile.vram_bytes is None:
        return True
    try:
        required_bytes = float(min_vram_gb) * (1024 ** 3)
    except (TypeError, ValueError):
        return True
    return profile.vram_bytes >= required_bytes * 0.95


def _score_variant(variant: Mapping[str, Any], profile: HardwareProfile) -> tuple[int, int] | None:
    """Require an exact hardware card-model match (never fall back to architecture-only or another card)."""
    hw_tokens, target_tokens = _variant_hardware_tokens(variant)
    variant_id = normalize_token(str(variant.get("id", "")))
    profile_keys = profile.match_keys()
    profile_target = normalize_token(profile.target)
    profile_hw = normalize_token(profile.hardware)

    # Reject explicit target mismatch when the variant declares a target.
    if target_tokens and profile_target and profile_target not in target_tokens:
        return None

    vram_bonus = 1 if _fits_vram(variant, profile) else 0
    if profile_hw and (profile_hw in hw_tokens or _compact_token(profile_hw) in hw_tokens):
        return (400, vram_bonus)
    for key in profile_keys:
        if key in hw_tokens or _compact_token(key) in hw_tokens:
            return (350, vram_bonus)
        if not hw_tokens and key and key == variant_id:
            return (300, vram_bonus)
    return None


def select_matching_variant(
    variants: Sequence[Mapping[str, Any]],
    profile: HardwareProfile,
    *,
    variant_hint: str | None = None,
) -> Mapping[str, Any]:
    """Select an artifact variant matching the exact hardware card model."""
    if not variants:
        raise ArtifactError("No FlagMega artifact variants were found in the repository.")
    if profile.vendor == "cpu":
        raise ArtifactError(
            "No accelerator was detected (resolved hardware is 'cpu'). "
            f"Pass --hardware <card-model> explicitly (for example: {', '.join(known_hardware_models()[:5])})."
        )

    candidates: Sequence[Mapping[str, Any]] = variants
    if variant_hint:
        norm_hint = normalize_token(variant_hint)
        compact_hint = _compact_token(variant_hint)
        exact = [
            item for item in variants
            if normalize_token(str(item.get("id", ""))) == norm_hint
            or _compact_token(str(item.get("id", ""))) == compact_hint
        ]
        if exact:
            chosen = exact[0]
            if _score_variant(chosen, profile) is None:
                raise ArtifactError(
                    f"Requested variant {variant_hint!r} (hardware={list(chosen.get('hardware', ()) or ())}, "
                    f"target={chosen.get('target')!r}) does not match hardware card model {profile.hardware!r}. "
                    "Pass --hardware explicitly if you intend to pull for a different card model."
                )
            return chosen
        filtered = [
            item for item in variants
            if norm_hint in normalize_token(str(item.get("id", "")))
            or norm_hint == normalize_token(str(item.get("quantization", "")))
            or norm_hint in _variant_hardware_tokens(item)[0]
        ]
        if filtered:
            candidates = filtered
        else:
            available_ids = ", ".join(str(item.get("id", "?")) for item in variants)
            raise ArtifactError(
                f"Requested variant {variant_hint!r} was not found. Available variants: {available_ids}."
            )

    scored: list[tuple[tuple[int, int], int, Mapping[str, Any]]] = []
    for index, variant in enumerate(candidates):
        score = _score_variant(variant, profile)
        if score is not None:
            scored.append((score, -index, variant))

    if scored:
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return scored[0][2]

    available = ", ".join(
        f"{item.get('id', '?')} (hardware={list(item.get('hardware', ()) or ())}, "
        f"target={item.get('target', 'unknown')})"
        for item in variants
    )
    raise ArtifactError(
        f"No FlagMega artifact variant matches exact hardware card model {profile.hardware!r}. "
        f"Available variants: {available}."
    )


__all__ = [
    "HardwareProfile",
    "canonicalize_hardware_id",
    "detect_hardware",
    "known_hardware_models",
    "normalize_token",
    "parse_hardware_spec",
    "resolve_hardware",
    "select_matching_variant",
]
