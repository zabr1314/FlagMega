# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD RDNA physical target-machine profile (FlagMega-on-Radeon T0).

This registers a selectable amd-gfx1100 / amd-gfx1201 machine with real RDNA
capability + a single-GPU (degenerate 1-device) mesh. The *planner* services
(implementation model, bufferization, package, verifier, launch, workspaces)
are, for T0, reused from the NVIDIA machine as PLACEHOLDERS — they are only
invoked once a module is compiled past propose-tir, which is the T1-T5 scope.
They let the target construct and register; replacing each with an RDNA policy
(WMMA microkernels, LDS memory spaces, mbarrier sync, RDNA cost model) is the
remaining Target work.
"""

from __future__ import annotations

from dataclasses import replace

# T0 placeholders — reused from the NVIDIA machine until RDNA policies land.
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.dialects.ftt.rules.decompose_paged_attention import head_divisible_paged_attention_split_plan
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Placement
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.passes.distributed.materialize.realization import SameChipParameterViewReshardRealizationPolicy
from flagmega.passes.graph.norm.form_norm_stats import fold_widening_norm_stats_casts
from flagmega.targets.amd.capability import (
    AmdCapability,
    gfx942_capability,
    gfx1100_capability,
    gfx1151_capability,
    gfx1201_capability,
)
from flagmega.targets.core.selection import CapabilitySelectionPolicy
from flagmega.targets.core.topology import (
    AMD_MI300X_304CU,
    DeviceTopologyProfile,
    bound_transfer_pipeline_to_shared_memory,
    cost_model_from_topology,
    default_cooperative_placement,
    resolve_device_topology,
)
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.nvidia.launch import (
    sm90_launch_parameters as _placeholder_launch_parameters,
)
from flagmega.targets.nvidia.memory import (
    sm90_bufferization_options as _placeholder_bufferization_options,
)
from flagmega.targets.nvidia.package import (
    sm90_codegen_package_plan as _placeholder_codegen_package_plan,
)
from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces
from flagmega.targets.nvidia.verifier import verify_sm90_module as _placeholder_verify_module
from flagmega.targets.nvidia.workspaces import attach_workspace_requirements


class _AmdRdnaMachine:
    """Physical services for an RDNA device, independent of FTT graph rules."""

    codegen_platform = "amd"
    # Keep native IQ4 query/gate projections in the block-scaled MatMul family
    # so they use the RDNA GEMV instead of the generic interleaved kernel.
    forms_interleaved_projection = False

    def __init__(self, capability: AmdCapability, *, implementation_model=None) -> None:
        self.capability = capability
        self.codegen_architecture = capability.gfx_arch
        self.name = f"amd-{capability.gfx_arch}"
        self.policy_version = f"amd-{capability.gfx_arch}-machine/v0"
        if implementation_model is not None:
            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    @property
    def roofline_topology(self):
        # RDNA workgroups use the existing 128-owner cooperative profile.
        # The device-specific DRAM model uses reference board rates.
        if self.codegen_architecture == "gfx1100":
            return DeviceTopologyProfile("amd-rdna3-reference", 48, 96 << 20, 960, 2500)
        if self.codegen_architecture == "gfx1151":
            return DeviceTopologyProfile("amd-rdna3.5-strix-halo", 20, 32 << 20, 220, 2900)
        return DeviceTopologyProfile("amd-rdna4-reference", 32, 64 << 20, 640, 2970)

    def default_ftt_options(self) -> FttTargetOptions:
        # The placement is the on-chip physical block hierarchy ("bb") that tiles
        # a megakernel across the block grid of a single GPU -- not a device mesh.
        # It must stay non-degenerate (at least one block axis extent > 1) or the
        # paged-attention decomposition has no block axis to split across.
        mesh = (8, 8) if self.codegen_architecture == "gfx1151" else (8, 16)
        return FttTargetOptions(
            placements=(Placement(mesh, "yx", "bb"),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def paged_attention_split_plan(self, module, placements):
        """Split decode attention context on the smallest axis that keeps heads sharded.

        RDNA decode keeps every query head count divisible by the blocks left
        after the context split. For 24 heads this selects x on an 8x16 mesh
        and y on an 8x24 mesh. Prefill and meshes with no shardable axis fall
        back to the workload plan.
        """

        query_heads = []
        for node in module.nodes:
            if node.op != "nn.paged_attention":
                continue
            layout = tuple(node.attrs["layout"])
            shape = tensor_of(node.type).shape
            seq = shape[layout.index("seq")]
            heads = shape[layout.index("head")]
            if not (seq.is_fixed and seq.fixed_value == 1 and heads.is_fixed):
                return None
            query_heads.append(heads.fixed_value)
        return head_divisible_paged_attention_split_plan(placements, query_heads)

    # RDNA runs the whole model as ONE cooperative megakernel: every workgroup
    # in the launch grid must be co-resident for the grid barriers to make
    # progress. Upstream's portable kernels are tuned for NVIDIA's independent
    # (non-cooperative) launch and use compute_num_warps=16; on RDNA that many
    # warps raises per-block register residency so high that the grid's blocks
    # cannot all co-reside on the available WGPs, and the grid barrier
    # deadlocks. Cap the warp count so the cooperative launch fits. (Perf tuning
    # of RDNA-native tiles is later Target work; correctness first.)
    _COOPERATIVE_MAX_WARPS = 4

    # RDNA parameter defaults for the machine's own model. A recipe-supplied
    # model keeps its parameters. GDN recurrent: 16-value state tiles (the AMD
    # template computes head-only q/k and gates once per head, so wider tiles
    # mean fewer serialized per-tile load/update chains).
    _RDNA_PARAMETERS = {"tir.gdn_recurrent.persistent": {"tile_state": (128, 16)}}

    def distributed_reshard_realization_policy(self):
        # Restoring a function's distributed parameter otherwise copies it into
        # every block before each use; a same-chip view reads it in place.
        return SameChipParameterViewReshardRealizationPolicy()

    def pre_vectorization_rewrite(self, module):
        # Lets each RMSNorm's statistics fuse with its residual add and be
        # threaded to the next layer instead of running as cast + stats calls.
        return fold_widening_norm_stats_casts(module)

    def triton_implementation_model(self, supplied=None):
        # The cooperative warp cap is a correctness invariant for the grid-wide
        # launch, so it must apply to ANY implementation model -- including one
        # supplied by a recipe/tutorial via the target. Returning a caller's
        # model uncapped let its compute_num_warps=16 kernels blow the RDNA
        # register budget (needs ~127K regs, SM capacity 65536) and deadlock the
        # grid barrier. A caller-supplied model is preserved (its other params
        # survive), subject to the cap and the exclusion of NVIDIA's threaded
        # FMA template.
        model = (
            supplied
            if supplied is not None
            else self._implementation_model
            if self._implementation_model is not None
            else default_tir_backend().portable_catalog()
        )

        def _cap_cooperative_warps(impl):
            if (
                self.codegen_architecture == "gfx1151"
                and (impl.facts.get("portable_triton") is False or "_wmma" in impl.id)
            ):
                return impl
            params = dict(impl.parameters)
            warps = params.get("compute_num_warps")
            if warps is not None and warps > self._COOPERATIVE_MAX_WARPS:
                params["compute_num_warps"] = self._COOPERATIVE_MAX_WARPS
                return replace(impl, parameters=params)
            return impl

        def _rdna_parameters(impl):
            if supplied is not None or self._implementation_model is not None or impl.id not in self._RDNA_PARAMETERS:
                return impl
            return replace(impl, parameters={**impl.parameters, **self._RDNA_PARAMETERS[impl.id]})

        return replace(
            model,
            implementations=tuple(
                _cap_cooperative_warps(
                    bound_transfer_pipeline_to_shared_memory(_rdna_parameters(impl), self.capability)
                )
                for impl in model.implementations
                if impl.variant != "packed_k_major_threaded_fma"
            ),
            use_cost_model=model.use_cost_model or (supplied is None and self._implementation_model is None),
        )

    def bufferization_options(self):
        return _placeholder_bufferization_options(self.capability)

    def distributed_reshard_cost_model(self):
        operation_cost = self.distributed_operation_cost_model()
        return DistributedReshardCostModel(
            grid_synchronization_cost=operation_cost.grid_synchronization_cycles,
            operation_cost_model=operation_cost,
        )

    def distributed_operation_cost_model(self):
        # Placeholder RDNA numbers; retune for gfx1100/gfx1201 in a later pass.
        return DistributedOperationCostModel(
            block_local_read_bytes_per_cycle=1024,
            block_local_write_bytes_per_cycle=1024,
            block_local_latency_cycles=20,
            elementwise_elements_per_cycle=64,
            simt_fma_per_cycle=32,
            tensor_core_mac_per_cycle=512,
            dp4a_mac_per_cycle=128,
            inter_chip_read_bytes_per_cycle=13,
            inter_chip_write_bytes_per_cycle=13,
            inter_chip_collective_latency_cycles=37500,
            chip_global_read_bytes_per_cycle=1024,
            chip_global_write_bytes_per_cycle=1024,
            chip_global_latency_cycles=300,
            block_synchronization_cycles=25,
            grid_synchronization_cycles=2200,
            identity=f"amd.{self.codegen_architecture}-target-op-cost/v0",
        )

    def selection_policy(self, options: FttTargetOptions):
        del options
        return CapabilitySelectionPolicy()

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        return attach_workspace_requirements(
            node,
            candidates,
            module,
            mesh_hierarchy=mesh_hierarchy,
            topology=getattr(self, "topology", None),
        )

    def plan_launch(self, module, kernel_nodes) -> dict[str, object]:
        return _placeholder_launch_parameters(module, kernel_nodes)

    def plan_codegen_package(self, module, kernel_nodes, options: FttTargetOptions) -> dict[str, object]:
        return _placeholder_codegen_package_plan(module, kernel_nodes, self.capability, options)

    def verify(
        self,
        module: IRModule,
        *,
        target_name: str,
        target_backend: str,
        policy_version: str,
        target_options: FttTargetOptions,
        implementation_model,
    ) -> None:
        if module.stage in {
            "selected_tir",
            "canonicalized_tir",
            "microkernel_candidates",
            "selected_microkernels",
            "packaged_tir",
            "memory_placed_tir",
            "allocated_tir",
            "scheduled_tir",
            "synchronized_tir",
            "bufferized_tir",
        }:
            expected = {
                "target_backend": target_backend,
                "target_machine": self.name,
                "target_machine_policy": self.policy_version,
            }
            mismatches = {
                name: (value, module.metadata.get(name))
                for name, value in expected.items()
                if module.metadata.get(name) != value
            }
            if mismatches:
                raise IRVerificationError(
                    f"AMD backend/machine identity differs from the active target: {mismatches}.",
                    stage=module.stage,
                )
        _placeholder_verify_module(
            module,
            self.capability,
            target_name=target_name,
            policy_version=policy_version,
            target_options=target_options,
            implementation_model=implementation_model,
        )


class AmdGfx1100Machine(_AmdRdnaMachine):
    def __init__(self, capability: AmdCapability | None = None, *, implementation_model=None) -> None:
        super().__init__(capability or gfx1100_capability(), implementation_model=implementation_model)


class _Gfx1151SplitCandidateProvider:
    """Wrap the target split provider to keep multi-token activation rows whole on gfx1151."""

    keep_multi_token_rows_whole = True

    def __init__(self, base) -> None:
        self._base = base
        self.identity = f"{base.identity}:gfx1151-whole-token-rows"

    def get_candidates(self, context):
        return self._base.get_candidates(context)


class AmdGfx1151Machine(_AmdRdnaMachine):
    # There is no gfx1151 C++ kernel for the fused whole-head RMSNorm + RoPE.
    supports_rms_norm_rope = False

    def __init__(self, capability: AmdCapability | None = None, *, implementation_model=None) -> None:
        super().__init__(capability or gfx1151_capability(), implementation_model=implementation_model)

    def distributed_split_candidate_provider(self, options, base_provider):
        del options
        return _Gfx1151SplitCandidateProvider(base_provider)

    def bufferization_options(self):
        # Expert banks and embeddings lead the readonly pool, so that the decode, verify
        # and prefill programs of one model can map one copy of them.
        return replace(_placeholder_bufferization_options(self.capability), rdata_leading_bytes=64 << 20)

    def triton_implementation_model(self, supplied=None):
        if supplied is not None or self._implementation_model is not None:
            return super().triton_implementation_model(supplied=supplied)
        return super().triton_implementation_model(
            supplied=default_tir_backend().catalog("amd-gfx1151")
        )


class AmdGfx1201Machine(_AmdRdnaMachine):
    def __init__(self, capability: AmdCapability | None = None, *, implementation_model=None) -> None:
        super().__init__(capability or gfx1201_capability(), implementation_model=implementation_model)


class AmdGfx942Machine(_AmdRdnaMachine):
    """Physical services for an AMD CDNA3 (gfx942 / Instinct MI300X & MI308X) device."""

    def __init__(
        self,
        capability: AmdCapability | None = None,
        *,
        topology: DeviceTopologyProfile | str | None = None,
        implementation_model=None,
    ) -> None:
        self.topology = resolve_device_topology(
            topology, default=AMD_MI300X_304CU, expected_platform=self.codegen_platform,
        )
        super().__init__(capability or gfx942_capability(), implementation_model=implementation_model)

    @property
    def roofline_topology(self):
        return self.topology

    def default_ftt_options(self) -> FttTargetOptions:
        return FttTargetOptions(
            placements=(default_cooperative_placement(self.topology),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def distributed_operation_cost_model(self):
        return cost_model_from_topology(self.topology)


__all__ = ["AmdGfx942Machine", "AmdGfx1100Machine", "AmdGfx1151Machine", "AmdGfx1201Machine"]
