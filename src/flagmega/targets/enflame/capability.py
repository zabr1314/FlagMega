# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical capabilities of one Enflame GCU400 device."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar

from flagmega.errors import IRSchemaError

# One GCU400 SIP exposes 792 OACC of 512 bytes. FlagMega models one SIP as its
# "sm" unit; a cluster contains six of them.
_REGISTERS_PER_SIP = 792 * 512 // 4  # 792 OACC x 512 B / 4 B = 101376
_SHARED_BYTES_PER_SIP = 896 * 1024


@dataclass(frozen=True)
class EnflameGcu400Capability:
    """Physical capabilities of one Enflame GCU400 device.

    ``warp_size`` is one because GCU is SIMD: a Triton warp maps to one
    physical thread, not a 32-lane CUDA warp. ``max_threads_per_block`` follows
    the silicon limit (8), while the Triton compiler and this target further
    cap ``num_warps`` at four.
    """

    schema: ClassVar[str] = "flagmega.enflame-gcu400-capability/v1"
    package_profile: ClassVar[str] = "enflame_gcu400"

    compute_capability: tuple[int, int] = (4, 0)
    # Physical topology. torch.gcu reports the cluster/SIC count as
    # multi_processor_count and the SIPs per cluster as
    # max_threads_per_multi_processor; a full card is 4 x 6 = 24 SIPs, while a
    # cut-down/partitioned card exposes e.g. 2 x 6 = 12.
    clusters: int = 4
    sips_per_cluster: int = 6
    warp_size: int = 1
    max_threads_per_block: int = 8
    # FlagMega's "sm" unit is one SIP, not one cluster: the joint-residency
    # formula divides a grid by sm_count and compares per-block usage against
    # these capacities. A GCU400 cluster has six SIPs, so the runtime sm_count
    # must be torch.gcu's sip_count (24 on a four-cluster card), not its
    # multi_processor_count (4).
    max_threads_per_sm: int = 8
    max_registers_per_sm: int = _REGISTERS_PER_SIP
    max_shared_memory_bytes: int = _SHARED_BYTES_PER_SIP
    supports_fp8: bool = True
    supports_fp8_mma: bool = False
    supports_async_copy: bool = True
    supports_cooperative_grid: bool = True
    supports_tma: bool = False
    supports_warp_specialize: bool = True
    supports_grid_sync: bool = True
    supports_mma_v3: bool = False
    # GCU400 keeps native 8-byte int64/uint64 storage when torch_gcu's
    # TORCH_GCU_ENABLE_INT64_AND_UINT64 switch is enabled; otherwise torch_gcu
    # narrows these dtypes to 4-byte device storage and i64 kernels can
    # misread multi-row int64 inputs.
    supports_int64: bool = True
    supports_uint64: bool = True
    # GCU400 has its own SIMD GMM/matmul instruction (M multiple of 8,
    # N multiple of 128, OACC 512-byte lines per row) lowered from tl.dot.
    # This is distinct from NVIDIA mma_v3/WGMMA and CUDA TMA descriptors.
    supports_gcu_gemm: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "compute_capability", tuple(self.compute_capability))
        if self.compute_capability != (4, 0):
            raise IRSchemaError("EnflameGcu400Capability requires compute capability (4, 0).")
        for name in (
            "clusters",
            "sips_per_cluster",
            "warp_size",
            "max_threads_per_block",
            "max_threads_per_sm",
            "max_registers_per_sm",
            "max_shared_memory_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise IRSchemaError(f"EnflameGcu400Capability {name} must be positive.")
        if self.max_threads_per_block > self.max_threads_per_sm:
            raise IRSchemaError(
                "GCU400 max_threads_per_block cannot exceed max_threads_per_sm."
            )
        for name in (
            "supports_fp8",
            "supports_fp8_mma",
            "supports_async_copy",
            "supports_cooperative_grid",
            "supports_tma",
            "supports_warp_specialize",
            "supports_grid_sync",
            "supports_mma_v3",
            "supports_int64",
            "supports_uint64",
            "supports_gcu_gemm",
        ):
            if type(getattr(self, name)) is not bool:
                raise IRSchemaError(f"EnflameGcu400Capability {name} must be bool.")

    @property
    def sip_count(self) -> int:
        return self.clusters * self.sips_per_cluster

    @property
    def features(self) -> frozenset[str]:
        values = {"fp8"} if self.supports_fp8 else set()
        for enabled, name in (
            (self.supports_fp8_mma, "fp8_mma"),
            (self.supports_async_copy, "async_copy"),
            (self.supports_cooperative_grid, "cooperative_grid"),
            (self.supports_tma, "tma"),
            (self.supports_warp_specialize, "warp_specialize"),
            (self.supports_grid_sync, "grid_sync"),
            (self.supports_mma_v3, "mma_v3"),
            (self.supports_int64, "int64"),
            (self.supports_uint64, "uint64"),
            (self.supports_gcu_gemm, "gcu_gemm"),
        ):
            if enabled:
                values.add(name)
        return frozenset(values)

    def missing(self, requirements: Iterable[object]) -> tuple[str, ...]:
        return tuple(sorted({str(value) for value in requirements} - self.features))

    def supports(self, requirements: Iterable[object]) -> bool:
        return not self.missing(requirements)

    def to_data(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "compute_capability": list(self.compute_capability),
            "clusters": self.clusters,
            "sips_per_cluster": self.sips_per_cluster,
            "warp_size": self.warp_size,
            "max_threads_per_block": self.max_threads_per_block,
            "max_threads_per_sm": self.max_threads_per_sm,
            "max_registers_per_sm": self.max_registers_per_sm,
            "max_shared_memory_bytes": self.max_shared_memory_bytes,
            "supports_fp8": self.supports_fp8,
            "supports_fp8_mma": self.supports_fp8_mma,
            "supports_async_copy": self.supports_async_copy,
            "supports_cooperative_grid": self.supports_cooperative_grid,
            "supports_tma": self.supports_tma,
            "supports_warp_specialize": self.supports_warp_specialize,
            "supports_grid_sync": self.supports_grid_sync,
            "supports_mma_v3": self.supports_mma_v3,
            "supports_int64": self.supports_int64,
            "supports_uint64": self.supports_uint64,
            "supports_gcu_gemm": self.supports_gcu_gemm,
        }

    def to_snapshot(self) -> dict[str, object]:
        return self.to_data()

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> EnflameGcu400Capability:
        if data.get("schema") != cls.schema:
            raise IRSchemaError(
                f"Unsupported GCU400 capability schema {data.get('schema')!r}."
            )
        return cls(
            compute_capability=tuple(data["compute_capability"]),
            clusters=data.get("clusters", 4),
            sips_per_cluster=data.get("sips_per_cluster", 6),
            warp_size=data["warp_size"],
            max_threads_per_block=data["max_threads_per_block"],
            max_threads_per_sm=data["max_threads_per_sm"],
            max_registers_per_sm=data["max_registers_per_sm"],
            max_shared_memory_bytes=data["max_shared_memory_bytes"],
            supports_fp8=data["supports_fp8"],
            supports_fp8_mma=data["supports_fp8_mma"],
            supports_async_copy=data["supports_async_copy"],
            supports_cooperative_grid=data["supports_cooperative_grid"],
            supports_tma=data["supports_tma"],
            supports_warp_specialize=data["supports_warp_specialize"],
            supports_grid_sync=data["supports_grid_sync"],
            supports_mma_v3=data["supports_mma_v3"],
            supports_int64=data.get("supports_int64", True),
            supports_uint64=data.get("supports_uint64", True),
            supports_gcu_gemm=data.get("supports_gcu_gemm", True),
        )
