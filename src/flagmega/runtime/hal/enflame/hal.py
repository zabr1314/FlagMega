# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Enflame GCU400 device validation and cooperative launch contract."""

from __future__ import annotations

import os
from dataclasses import replace
from math import prod

from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.hal.base import BaseDeviceHal, DeviceProperties

_SHARED_BYTES_PER_SIP = 896 * 1024
_REGISTERS_PER_SIP = 792 * 512 // 4  # 792 OACC x 512 B / 4 B = 101376


def _enflame_sip_count(torch, index: int) -> int:
    """Usable SIPs on one GCU card (full card 4x6=24, cut-down 2x6=12)."""
    props = torch.gcu.get_device_properties(index)
    value = int(getattr(props, "sip_count", 0) or 0)
    if value <= 0:
        value = int(props.multi_processor_count) * int(props.max_threads_per_multi_processor)
    return value


def _device_index(torch, device) -> int:
    index = torch.device(device).index if device is not None else None
    return torch.gcu.current_device() if index is None else index


class EnflameDeviceHal(BaseDeviceHal):
    platform = "enflame"
    shared_memory_limits = {"enflame-gcu400": _SHARED_BYTES_PER_SIP}
    warp_size = 1

    def supports_target(self, target):
        return target.startswith("enflame-")

    def prepare_process_environment(self, target):
        # GCU400 supports native 8-byte int64/uint64 storage. torch_gcu narrows
        # these dtypes to 4-byte device storage unless this switch is enabled,
        # which makes i64 kernels misread multi-row int64 inputs. FlagMega
        # wants native dtype semantics, so default it on while still honoring
        # an explicit user setting (including 0).
        os.environ.setdefault("TORCH_GCU_ENABLE_INT64_AND_UINT64", "1")
        # torch_gcu registers the "gcu" device namespace and its torch.cuda
        # transfer shims; import it before any gcu device object is built.
        try:
            import torch_gcu  # noqa: F401
            from torch_gcu import transfer_to_gcu  # noqa: F401
        except ImportError:
            pass

    def validate_device(self, torch, device, target):
        self.prepare_process_environment(target)
        if not self.supports_target(target):
            raise RuntimeContractError(f"Unsupported executable FlagMega target {target!r}.")
        if str(device).partition(":")[0] != "gcu":
            raise RuntimeContractError(
                f"Executable target {target!r} requires an Enflame GCU device, got {device!r}.")
        if not getattr(torch, "gcu", None):
            raise RuntimeContractError(
                "Artifact target enflame-gcu400 requires torch.gcu (import torch_gcu).")
        if not torch.gcu.is_available():
            raise RuntimeContractError(f"Executable target {target!r} requires a visible GCU device.")
        index = _device_index(torch, device)
        properties = torch.gcu.get_device_properties(index)
        if (properties.major, properties.minor) != (4, 0):
            raise RuntimeContractError(
                f"Artifact target enflame-gcu400 requires a GCU400 device, "
                f"got {properties.major}.{properties.minor}.")

    def query_device_properties(self, device, target):
        self.prepare_process_environment(target)
        import torch

        index = _device_index(torch, device)
        props = torch.gcu.get_device_properties(index)
        return DeviceProperties(
            self.platform, index, _enflame_sip_count(torch, index), self.warp_size,
            (int(getattr(props, "major", 4)), int(getattr(props, "minor", 0))),
            self.shared_memory_capacity(target),
            # Eight physical threads per SIP; a CTA packs at most four warps of
            # one thread each, so up to two CTAs can share a SIP.
            max_threads_per_sm=8, max_blocks_per_sm=2, joint_warpgroup_warps=1,
        )

    def verify_joint_dag_device(self, device, target):
        if not self.supports_target(target):
            return super().verify_joint_dag_device(device, target)
        self.prepare_process_environment(target)
        import torch

        if str(device).partition(":")[0] != "gcu":
            raise RuntimeContractError(
                f"Concurrent kernel programs require an Enflame GCU device, got {device!r}."
            )
        if not getattr(torch, "gcu", None):
            raise RuntimeContractError(
                "Concurrent kernel programs require torch.gcu (import torch_gcu)."
            )
        properties = self.query_device_properties(device, target)
        if properties.compute_capability != (4, 0):
            raise RuntimeContractError(
                f"Concurrent kernel programs require a GCU400 device, "
                f"got {properties.compute_capability[0]}.{properties.compute_capability[1]}."
            )
        return properties

    def build_resource_contract(self, codegen, target, *, capability_snapshot=None,
                                requires_grid_wide_sync=False, device=None,
                                diagnostic_resources=None):
        contract = super().build_resource_contract(
            codegen, target, capability_snapshot=capability_snapshot,
            requires_grid_wide_sync=requires_grid_wide_sync, device=device,
            diagnostic_resources=diagnostic_resources,
        )
        self.prepare_process_environment(target)
        import torch

        if not getattr(torch, "gcu", None):
            raise ArtifactError("Artifact target enflame-gcu400 requires torch.gcu.")
        index = _device_index(torch, device)
        actual_sips = _enflame_sip_count(torch, index)
        grid = codegen.get("grid")
        if requires_grid_wide_sync and grid:
            total_ctas = prod(int(value) for value in grid)
            if total_ctas > actual_sips:
                raise ArtifactError(
                    f"Artifact launches {total_ctas} cooperative CTA(s), but this GCU "
                    f"exposes only {actual_sips} usable SIP(s). Recompile with a "
                    "placement/topology that fits the device (for example "
                    "--placement x=12/b on a 2-cluster card).")
        # One GCU400 SIP is FlagMega's "sm": 792 OACC x 512 B of registers
        # (101,376 32-bit registers) and 896 KiB of shared memory. Cooperative
        # launch is available on GCU400, so the grid is not forced to one CTA
        # per SIP; the hardware may host two CTAs when the compiled kernel fits
        # twice. n_spills is not yet reported by the GCU loader, so the spill
        # gate stays off until gcu.cpp populates it.
        return replace(
            contract,
            compute_num_warps=int(codegen["num_warps"]),
            resident_blocks_per_sm=1,
            registers_per_thread_limit=255,
            register_file_capacity_per_sm=_REGISTERS_PER_SIP,
            shared_memory_capacity_bytes=_SHARED_BYTES_PER_SIP,
            warp_size=self.warp_size,
            requires_grid_wide_sync=requires_grid_wide_sync,
            cooperative_launch_admission=True,
            available_sm_count=actual_sips,
            reports_ptxas_resource_fields=False,
            forbid_spills=False,
        )
