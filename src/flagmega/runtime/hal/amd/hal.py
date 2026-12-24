# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grid-barrier launch admission for AMD RDNA megakernels.

A kernel with a TLE grid barrier asks for a cooperative launch, which HIP
admits only when its occupancy estimate says every block is resident at once.
On RDNA3/RDNA4 in WGP mode that estimate budgets 64 KiB of LDS per
"multiprocessor" while counting WGPs, whose LDS is 128 KiB. A megakernel with
26.7 KiB of LDS is therefore capped at 2 blocks per WGP (96 blocks on a W7900,
64 on an R9700), although 4 blocks per WGP are physically resident; the 8x24
(W7900) and 8x16 (R9700) decode meshes ran that way as ordinary launches.

``rdna_resident_launch`` keeps HIP's cooperative admission whenever it admits
the grid. When HIP rejects it, the runtime cannot itself guarantee that every
block becomes resident: an ordinary launch shares the WGPs with any concurrent
kernel, which could leave a grid-barrier participant unscheduled. The ordinary
launch is therefore opt-in: the caller states that the device is exclusive to
this kernel with ``FLAGMEGA_RDNA_RESIDENT_LAUNCH=1`` at prepare time. With that
statement it proves co-residency from HIP's register/wave-limited occupancy
and the WGP's LDS, and every block must fit; without it the rejection stands.
The prepared global scratch that holds the barrier counter is zeroed at
prepare time, so the driver's per-launch cooperative clear is not needed.
"""

from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import prod

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.base import BaseDeviceHal

# LDS per workgroup processor on RDNA3 (gfx11) and RDNA4 (gfx12).
RDNA_LDS_BYTES_PER_WGP = 128 * 1024
_RDNA_ARCH_PREFIXES = ("gfx11", "gfx12")
# The caller's statement that the device runs no concurrent kernel.
RESIDENT_LAUNCH_ENVIRONMENT = "FLAGMEGA_RDNA_RESIDENT_LAUNCH"


def exclusive_device_declared() -> bool:
    import os

    return os.environ.get(RESIDENT_LAUNCH_ENVIRONMENT, "0") == "1"


@dataclass(frozen=True)
class RdnaLaunchAdmission:
    blocks: int
    wgps: int
    hip_blocks_per_wgp: int
    resident_blocks_per_wgp: int
    ordinary_launch: bool

    @property
    def report(self) -> dict[str, object]:
        return {
            "launch_admission": "rdna-resident" if self.ordinary_launch else "hip-cooperative",
            **({"residency_assumption": f"exclusive device ({RESIDENT_LAUNCH_ENVIRONMENT}=1)"}
               if self.ordinary_launch else {}),
            "hip_cooperative_blocks_per_wgp": self.hip_blocks_per_wgp,
            "rdna_resident_blocks_per_wgp": self.resident_blocks_per_wgp,
            "wgp_count": self.wgps,
        }


def _hip_occupancy(function: int, threads: int, shared_bytes: int) -> int:
    hip = ctypes.CDLL("libamdhip64.so")
    query = hip.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor
    query.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t)
    query.restype = ctypes.c_int
    blocks = ctypes.c_int()
    status = query(ctypes.byref(blocks), ctypes.c_void_p(function), threads, shared_bytes)
    if status:
        raise RuntimeContractError(f"hipModuleOccupancyMaxActiveBlocksPerMultiprocessor failed with {status}.")
    return int(blocks.value)


def rdna_resident_launch(compiled, grid, device, *, occupancy=_hip_occupancy,
                         exclusive_device=None) -> RdnaLaunchAdmission | None:
    """Admission for a cooperative-grid kernel on an RDNA device, or None elsewhere.

    ``exclusive_device`` (default: ``FLAGMEGA_RDNA_RESIDENT_LAUNCH=1``) is the
    caller's statement that no concurrent kernel shares the device. Raises when
    HIP rejects the grid and either that statement is absent or the RDNA
    residency proof does not admit the grid.
    """
    metadata = compiled.metadata
    if not getattr(metadata, "launch_cooperative_grid", False):
        return None
    import torch

    if not torch.version.hip:
        return None
    properties = torch.cuda.get_device_properties(device)
    arch = str(getattr(properties, "gcnArchName", "")).split(":")[0]
    if not arch.startswith(_RDNA_ARCH_PREFIXES):
        return None
    wgps = int(properties.multi_processor_count)
    blocks = prod(int(value) for value in grid) * int(getattr(metadata, "num_ctas", 1) or 1)
    threads = int(metadata.num_warps) * int(getattr(metadata, "warp_size", 32) or 32)
    shared = int(metadata.shared)
    hip_blocks = occupancy(int(compiled.function), threads, shared)
    if blocks <= hip_blocks * wgps:
        return RdnaLaunchAdmission(blocks, wgps, hip_blocks, hip_blocks, ordinary_launch=False)
    if not (exclusive_device_declared() if exclusive_device is None else exclusive_device):
        raise RuntimeContractError(
            f"HIP's cooperative launch admits {hip_blocks} blocks per WGP on {wgps} WGPs, but the grid-barrier "
            f"kernel launches {blocks} blocks. An ordinary launch keeps every block resident only on a device "
            f"no concurrent kernel shares; set {RESIDENT_LAUNCH_ENVIRONMENT}=1 to state that and launch it "
            "as a proven-resident grid.")
    # HIP's estimate without LDS is limited by registers and waves only.
    register_blocks = occupancy(int(compiled.function), threads, 0)
    lds_blocks = RDNA_LDS_BYTES_PER_WGP // shared if shared else register_blocks
    resident = min(register_blocks, lds_blocks)
    if blocks > resident * wgps:
        raise RuntimeContractError(
            f"Grid-barrier kernel launches {blocks} blocks, but only {resident} per WGP "
            f"({register_blocks} by registers/waves, {lds_blocks} by {shared} LDS bytes against "
            f"{RDNA_LDS_BYTES_PER_WGP} per WGP) fit on {wgps} WGPs; HIP admits {hip_blocks} per WGP.")
    return RdnaLaunchAdmission(blocks, wgps, hip_blocks, resident, ordinary_launch=True)


__all__ = ["RDNA_LDS_BYTES_PER_WGP", "RESIDENT_LAUNCH_ENVIRONMENT", "RdnaLaunchAdmission", "exclusive_device_declared",
           "rdna_resident_launch"]

class AmdDeviceHal(BaseDeviceHal):
    platform = "amd"
    shared_memory_limits = {"amd-gfx1100": 65536, "amd-gfx1151": 65536, "amd-gfx1201": 65536, "amd-gfx942": 65536}
    _CDNA_TARGETS = frozenset({"amd-gfx942"})

    def _warp_size_for_target(self, target: str, snapshot=None) -> int:
        value = (snapshot or {}).get("warp_size")
        if type(value) is int and value > 0:
            return value
        return 64 if target in self._CDNA_TARGETS else self.warp_size

    def supports_target(self, target):
        return target.startswith("amd-")

    def query_device_properties(self, device, target):
        import torch

        properties = super().query_device_properties(device, target)
        props = torch.cuda.get_device_properties(device)
        threads_per_sm = int(
            getattr(props, "max_threads_per_multi_processor", 0)
            or getattr(props, "max_threads_per_multiprocessor", 0)
            or (2048 if target in self._CDNA_TARGETS else properties.max_threads_per_sm)
        )
        shared_bytes = properties.max_shared_memory_bytes or self.shared_memory_capacity(target)
        return replace(
            properties,
            warp_size=self._warp_size_for_target(target),
            max_shared_memory_bytes=shared_bytes,
            max_threads_per_sm=threads_per_sm,
        )

    def validate_device(self, torch, device, target):
        super().validate_device(torch, device, target)
        if getattr(torch.version, "hip", None) is None:
            raise RuntimeContractError(f"Artifact target {target!r} requires a ROCm/HIP torch build.")
        expected_arch = target[len("amd-"):]
        properties = torch.cuda.get_device_properties(torch.device(device))
        # gcnArchName may carry feature suffixes, e.g. "gfx1100:sramecc+:xnack-".
        actual_arch = str(getattr(properties, "gcnArchName", "") or "").split(":")[0]
        if actual_arch != expected_arch:
            raise RuntimeContractError(
                f"Artifact target {target!r} requires a {expected_arch} GPU, "
                f"got {actual_arch or 'unknown'!r}."
            )
        return

    def build_resource_contract(self, codegen, target, **kwargs):
        snapshot = kwargs.get("capability_snapshot")
        is_cdna = target in self._CDNA_TARGETS
        register_capacity = (snapshot or {}).get("max_registers_per_sm")
        if type(register_capacity) is not int or register_capacity <= 0:
            register_capacity = 131072 if is_cdna else 65536
        return replace(
            super().build_resource_contract(codegen, target, **kwargs),
            warp_size=self._warp_size_for_target(target, snapshot),
            register_file_capacity_per_sm=register_capacity,
            forbid_spills=False,
            reports_ptxas_resource_fields=False,
            registers_per_thread_limit=512 if is_cdna else 256,
        )

    @contextmanager
    def compilation_knobs(self, target):
        """Process-wide compiler knobs to hold while compiling a megakernel.

        gfx1201: ConvertToBufferOps turns the megakernel's small-phase loads into
        buffer loads, but their base pointers arrive as noinline-call arguments in
        VGPRs, so each one becomes a serial readfirstlane waterfall loop. The
        GEMVs use int64 offsets and never take the buffer path, so disabling it
        only removes those waterfalls. Not on gfx1100: with FlagTree's LLVM 22,
        the rope function's gfx1100 code under that schedule corrupts one 4-lane
        quad of the query nondeterministically. LLVM 23 avoids it only by changing
        codegen (llvm #142716, #168169, #182446), so revisit after an LLVM bump
        with a multi-process reproducibility check. The knob mirrors itself into
        AMDGCN_USE_BUFFER_OPS, a cache-invalidating variable, so the cache key
        stays correct; the scope restores both afterwards.
        """
        # An explicit AMDGCN_USE_BUFFER_OPS from the user wins over this default.
        if target != "amd-gfx1201" or "AMDGCN_USE_BUFFER_OPS" in os.environ:
            yield
            return
        from triton import knobs

        with knobs.amd.scope():
            knobs.amd.use_buffer_ops = False
            yield

