# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Enflame GCU400 physical machine policy."""

from __future__ import annotations

import os
from dataclasses import replace

from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.ir import Placement
from flagmega.targets.enflame.capability import EnflameGcu400Capability
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.nvidia.machine import NvidiaSm90Machine

# GCU400 software cap. The hardware reports a larger per-block thread limit,
# but triton-gcu resets num_warps above four for gcu400/gcu410, so the physical
# model must not select a kernel that cannot launch.
_ENFLAME_MAX_WARPS = 4


def _cap_enflame_warps(implementation):
    """Return ``implementation`` within the GCU400 warp budget, or ``None``.

    ``compute_num_warps`` is rewritten to the software cap. Warp-specialized
    kernels declare producer and consumer groups instead; their sum has to fit
    in the same four-warp budget, so such a kernel is dropped rather than
    silently resized.
    """
    params = dict(implementation.parameters)
    producer = params.get("producer_warps")
    consumer = params.get("consumer_warps")
    if (producer is not None or consumer is not None) and (
            (producer or 0) + (consumer or 0) > _ENFLAME_MAX_WARPS):
        return None
    warps = params.get("compute_num_warps")
    if warps is not None and warps > _ENFLAME_MAX_WARPS:
        params["compute_num_warps"] = _ENFLAME_MAX_WARPS
        return replace(implementation, parameters=params)
    return implementation


def restrict_enflame_model(model, *, capability):
    """Apply GCU400 capability and launch invariants to any implementation model."""
    implementations = []
    for implementation in model.implementations:
        # Capability and descriptor invariants apply to a caller-supplied model
        # as well: a recipe must not inject a TMA or mma_v3 kernel that this
        # device cannot execute.
        if not capability.supports(implementation.requires):
            continue
        if implementation.facts.get("host_tensor_descriptor"):
            continue
        # Phase 1 (non-fused / no in-kernel grid barrier) opt-out. Cooperative
        # remains the default capability, but this lets a bring-up compile a
        # pure multi-kernel sequence without grid barriers.
        if (os.environ.get("FLAGMEGA_ENFLAME_NONCOOPERATIVE") == "1"
                and {"cooperative_grid", "grid_sync"} & set(implementation.requires)):
            continue
        capped = _cap_enflame_warps(implementation)
        if capped is not None:
            implementations.append(capped)
    supported = {implementation.id for implementation in implementations}
    preferences = {
        family: tuple(candidate for candidate in candidates if candidate in supported)
        for family, candidates in model.preferences.items()
    }
    preferences = {family: candidates for family, candidates in preferences.items() if candidates}
    return replace(model, implementations=tuple(implementations), preferences=preferences)


class EnflameGcu400Machine(NvidiaSm90Machine):
    """Physical services shared with Triton templates, tuned for one GCU400."""

    name = "enflame-gcu400"
    policy_version = "enflame-gcu400-machine/v1"
    codegen_platform = "enflame"
    codegen_architecture = "gcu400"

    def __init__(
        self,
        capability: EnflameGcu400Capability | None = None,
        *,
        implementation_model=None,
    ):
        self.capability = capability or EnflameGcu400Capability()
        if implementation_model is not None:
            from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces

            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    def triton_implementation_model(self, supplied=None):
        model = (
            supplied
            if supplied is not None
            else self._implementation_model
            if self._implementation_model is not None
            else default_tir_backend().catalog("enflame", self.capability)
        )
        # The four-warp budget and device capability filters are launch
        # invariants, so they apply to a caller-supplied model too, not only to
        # the machine default.
        return restrict_enflame_model(model, capability=self.capability)

    def default_ftt_options(self) -> FttTargetOptions:
        # One-dimensional mesh: GCU does not implement the TLE grid_axis
        # barrier, and a 2-D block mesh makes the planner attach axis-group
        # barriers. The extent comes from the capability topology, so a full
        # 4x6 card gets 24 CTAs and a cut-down 2x6 card gets 12.
        return FttTargetOptions(
            placements=(Placement((self.capability.sip_count,), "x", "b"),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def plan_launch(self, module, kernel_nodes) -> dict[str, object]:
        """SM90's planner returns eight warps for warp-specialized entries.

        GCU400 resets num_warps above four inside triton-gcu, so the launch
        contract must stay within the same budget the implementation model
        enforces. Capping here keeps the artifact self-consistent instead of
        letting a proposal-time eight-warp entry fail at compile time.
        """
        from flagmega.targets.nvidia.launch import sm90_launch_parameters

        launch = dict(sm90_launch_parameters(module, kernel_nodes))
        launch["num_warps"] = min(int(launch["num_warps"]), _ENFLAME_MAX_WARPS)
        return launch

    def distributed_operation_cost_model(self):
        from flagmega.passes.distributed.cost.operation_cost import (
            DistributedOperationCostModel,
        )

        # Placeholder GCU400 numbers; retune after the Phase 0 calibration.
        return DistributedOperationCostModel(
            block_local_read_bytes_per_cycle=512,
            block_local_write_bytes_per_cycle=512,
            block_local_latency_cycles=20,
            elementwise_elements_per_cycle=64,
            simt_fma_per_cycle=64,
            chip_global_read_bytes_per_cycle=512,
            chip_global_write_bytes_per_cycle=512,
            chip_global_latency_cycles=300,
            block_synchronization_cycles=25,
            grid_synchronization_cycles=2200,
            identity="enflame.gcu400-target-op-cost/v0",
        )
