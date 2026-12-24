# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime device properties and the hardware abstraction contract."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Protocol

from flagmega.abi.memory.resources import ResourceContract
from flagmega.errors import ArtifactError, RuntimeContractError


@dataclass(frozen=True)
class DeviceProperties:
    platform: str
    device_index: int
    sm_count: int
    warp_size: int
    compute_capability: tuple[int, int] | None
    max_shared_memory_bytes: int
    max_threads_per_sm: int
    max_blocks_per_sm: int
    # Warp-group granularity required for joint DAG residency. NVIDIA requires
    # complete four-warp groups; platforms without warp groups admit any count.
    joint_warpgroup_warps: int = 4


class DeviceHal(Protocol):
    platform: str

    def supports_target(self, target: str) -> bool: ...
    def prepare_process_environment(self, target: str) -> None: ...
    def query_device_properties(self, device: Any, target: str) -> DeviceProperties: ...
    def validate_device(self, torch: Any, device: Any, target: str) -> None: ...
    def build_resource_contract(
        self, codegen: Mapping[str, object], target: str, *,
        capability_snapshot: Mapping[str, object] | None = None,
        requires_grid_wide_sync: bool = False, device: Any = None,
        diagnostic_resources: Any = None,
    ) -> ResourceContract: ...
    def compilation_options(
        self, contract: ResourceContract, target: str, *,
        floating_point_contract: str | None = None, num_stages: int | None = None,
        launch_pdl: bool | None = None,
    ) -> dict[str, object]: ...
    def supports_triton_step_graph(self, device: Any) -> bool: ...
    def minimum_workspace_bytes(self, codegen: Mapping[str, object]) -> int: ...
    def triton_program_context(self, module: Any) -> Any: ...
    def triton_program_grid(self, grid: tuple, partition: Mapping, device: Any) -> tuple: ...
    def triton_program_options(self, module: Any, target: str, device: Any, spec: Mapping, grid: tuple,
                               contract: ResourceContract, context: Any) -> tuple[ResourceContract, dict]: ...
    def verify_triton_program_resources(self, spec: Mapping, instance: Any, context: Any) -> None: ...
    def compilation_knobs(self, target: str) -> Any: ...
    def verify_joint_dag_device(self, device: Any, target: str) -> DeviceProperties: ...
    def configure_joint_shared_carveout(
        self, prepared: Any, required_bytes: int, physical_capacity: int,
    ) -> int | None: ...


class BaseDeviceHal:
    platform = ""
    shared_memory_limits: Mapping[str, int] = {}
    warp_size = 32

    def supports_target(self, target: str) -> bool:
        return target in self.shared_memory_limits

    def prepare_process_environment(self, target: str) -> None:
        pass

    def shared_memory_capacity(self, target, snapshot=None):
        value = (snapshot or {}).get("max_shared_memory_bytes")
        if type(value) is int and value > 0:
            return value
        return self.shared_memory_limits.get(target, ResourceContract.shared_memory_capacity_bytes)

    def validate_device(self, torch, device, target):
        if not str(device).startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeContractError(
                f"Executable target {target!r} requires a CUDA-compatible device, got {device!r}.")
        if not self.supports_target(target):
            raise RuntimeContractError(f"Unsupported executable FlagMega target {target!r}.")

    def query_device_properties(self, device, target):
        import torch

        props = torch.cuda.get_device_properties(device)
        index = getattr(torch.device(device), "index", None)
        cc = (props.major, props.minor) if hasattr(props, "major") else None
        return DeviceProperties(
            self.platform, torch.cuda.current_device() if index is None else index,
            props.multi_processor_count, self.warp_size, cc,
            getattr(props, "shared_memory_per_multiprocessor", 0),
            getattr(props, "max_threads_per_multiprocessor", 2048 if cc == (9, 0) else 1536),
            getattr(props, "max_blocks_per_multiprocessor", 24 if cc == (8, 9) else 32),
        )

    def build_resource_contract(self, codegen, target, *, capability_snapshot=None,
                                requires_grid_wide_sync=False, device=None, diagnostic_resources=None):
        if diagnostic_resources is not None:
            raise ArtifactError("Diagnostic resources require the NVIDIA SM90 Triton runtime.")
        return ResourceContract(
            compute_num_warps=int(codegen["num_warps"]), resident_blocks_per_sm=1,
            requires_grid_wide_sync=requires_grid_wide_sync,
            shared_memory_capacity_bytes=self.shared_memory_capacity(target, capability_snapshot),
        )

    def compilation_options(self, contract, target, *, floating_point_contract=None,
                            num_stages=None, launch_pdl=None):
        if launch_pdl is not None:
            raise ValueError("launch_pdl requires a strict bool and NVIDIA target.")
        options = {"num_warps": contract.compute_num_warps}
        if floating_point_contract == "strict":
            options["enable_fp_fusion"] = False
        if num_stages is not None:
            if type(num_stages) is not int or not 1 <= num_stages <= 8:
                raise ValueError(f"num_stages must be in [1, 8], got {num_stages}")
            options["num_stages"] = num_stages
        return options

    def supports_triton_step_graph(self, device):
        return False

    def minimum_workspace_bytes(self, codegen: Mapping[str, object]) -> int:
        """Return the device-specific minimum for private trace workspace."""
        return 0

    def triton_program_context(self, module):
        return None

    def triton_program_grid(self, grid, partition, device):
        return grid

    def triton_program_options(self, module, target, device, spec, grid, contract, context):
        if {"launch_pdl", "enable_static_shared"} & spec.keys():
            raise ArtifactError("Program requests NVIDIA-only compilation options.")
        options = self.compilation_options(
            contract, target, floating_point_contract=module.metadata.get("floating_point_contract"),
        )
        if spec.get("task_owner_partition") and any(
                getattr(module.node_map.get(call), "metadata", {}).get("lowered_from") == "nn.gdn_recurrent_core"
                for call in spec.get("calls", ())):
            options["enable_fp_fusion"] = False
        if "maxnreg" in spec:
            contract = replace(contract, registers_per_thread_limit=min(
                contract.registers_per_thread_limit, spec["maxnreg"]))
            options["maxnreg"] = spec["maxnreg"]
        return contract, options

    def verify_triton_program_resources(self, spec, instance, context):
        pass

    @contextmanager
    def compilation_knobs(self, target: str) -> Iterator[None]:
        yield

    def verify_joint_dag_device(self, device, target):
        raise RuntimeContractError(f"Concurrent kernel programs require a supported NVIDIA target, got {target!r}.")

    def configure_joint_shared_carveout(self, prepared, required_bytes, physical_capacity):
        """Request a device cache preference covering the joint DAG frontier.

        Returns the configured shared-memory carveout percentage, or None when
        the platform exposes no equivalent driver setting.
        """
        return None
