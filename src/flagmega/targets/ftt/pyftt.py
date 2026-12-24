# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT/Triton backend composition over a replaceable target machine."""

from __future__ import annotations

from dataclasses import replace

from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.dialects.ftt.rules.decompose_paged_attention import (
    PagedAttentionWork,
    paged_attention_split_plan,
    paged_attention_work,
)
from flagmega.dialects.ftt.rules.promote_packing import FttPackingPolicy
from flagmega.dialects.ftt.rules.vectorize.policy import FttVectorizationPolicy
from flagmega.passes.distributed.materialize.realization import PyFttDistributedReshardRealizationPolicy
from flagmega.passes.distributed.policy import FttDistributionPolicy
from flagmega.passes.tir.bufferize import FttBufferizationPolicy
from flagmega.targets.core.machine import FttTargetMachine
from flagmega.targets.ftt.ftt import FttTarget
from flagmega.targets.ftt.options import FttTargetOptions, PyFttTargetOptions
from flagmega.targets.ftt.pyftt_split import PyFttDistributedSplitCandidateProvider


def _placements_shard_rdata(placements) -> bool:
    return any(
        extent > 1 and level in {"c", "d"}
        for placement in placements
        for extent, level in zip(placement.hierarchy, placement.hierarchy_levels, strict=True)
    )


class PyFttTarget(FttTarget):

    def pre_post_ops_rules(self):
        return default_tir_backend().fusion_rules()

    """FTT graph stages plus Triton codegen, parameterized by a machine.

    This target registers semantic rules. The injected machine contributes
    physical implementation and legality services.
    """

    backend_name = "pyftt"

    def __init__(
        self,
        machine: FttTargetMachine,
        *,
        target_name: str | None = None,
        policy_version: str | None = None,
        options: FttTargetOptions | None = None,
        vectorization_policy=None,
        distribution_policy=None,
        selection_policy=None,
        bufferization_policy=None,
        packing_policy=None,
        tir_selection_policy=None,
        tir_lowering_policy=None,
        microkernel_selection_policy=None,
        triton_implementation_model=None,
        codegen_backend=None,
        bufferize_opt_level=None,
    ) -> None:
        self.machine = machine
        self.machine_name = machine.name
        self.machine_policy_version = machine.policy_version
        self.name = target_name or f"{self.backend_name}:{machine.name}"
        self.policy_version = policy_version or (f"{self.backend_name}/v1+{machine.policy_version}")
        self.codegen_platform = machine.codegen_platform
        self.codegen_architecture = machine.codegen_architecture
        options = PyFttTargetOptions.from_ftt_options(options or machine.default_ftt_options())
        packing_policy = packing_policy or FttPackingPolicy(
            vector_bytes=options.packing_vector_bytes,
            k_pack=options.packing_k_pack,
        )
        # Resolve the implementation model through the machine so backend
        # invariants (e.g. the RDNA cooperative compute_num_warps cap) apply --
        # but hand the machine any caller-supplied model so explicit injection is
        # preserved (the machine applies its constraints to it) rather than
        # silently replaced by the machine default.
        implementation_model = machine.triton_implementation_model(triton_implementation_model)
        split_candidate_provider = PyFttDistributedSplitCandidateProvider(options.block_cyclic_block_bytes)
        split_provider_factory = getattr(machine, "distributed_split_candidate_provider", None)
        if split_provider_factory is not None:
            split_candidate_provider = split_provider_factory(options, split_candidate_provider)
        bufferization_options = machine.bufferization_options()
        chip_sharded_rdata = _placements_shard_rdata(options.placements)
        bufferization_options = replace(
            bufferization_options,
            rdata_chip_sharding=chip_sharded_rdata,
        )
        realization_policy = getattr(machine, "distributed_reshard_realization_policy",
                                     PyFttDistributedReshardRealizationPolicy)
        backend = default_tir_backend()
        super().__init__(
            machine.capability,
            options,
            launch_planner=machine.plan_launch,
            package_planner=lambda module, kernels, _capability, active_options:
            (machine.plan_codegen_package(module, kernels, active_options)),
            vectorization_policy=(vectorization_policy or FttVectorizationPolicy(
                lane_bytes=options.vector_lane_bytes,
                max_axes=options.vector_max_axes,
            )),
            distribution_policy=(distribution_policy or FttDistributionPolicy(
                options.placements,
                split_candidate_provider,
                realization_policy(),
            )),
            reshard_cost_model=machine.distributed_reshard_cost_model(),
            operation_cost_model=machine.distributed_operation_cost_model(),
            selection_policy=selection_policy or machine.selection_policy(options),
            bufferization_policy=(bufferization_policy or FttBufferizationPolicy(
                bufferization_options, synchronization_protocol_provider=getattr(
                    machine, "memory_synchronization_protocol", lambda module: None))),
            packing_policy=packing_policy,
            tir_selection_policy=(tir_selection_policy or backend.selection(machine.annotate_workspaces)),
            tir_lowering_policy=tir_lowering_policy or backend.lowering(),
            microkernel_selection_policy=(microkernel_selection_policy
                                          or backend.microkernel_selection()),
            triton_implementation_model=implementation_model,
            codegen_backend=codegen_backend,
            bufferize_opt_level=bufferize_opt_level,
        )
        self._default_selection_policy = None if selection_policy is not None else self.selection_policy
        self._default_bufferization_policy = None if bufferization_policy is not None else self.bufferization_policy
        self._default_triton_implementation_model = (
            None if triton_implementation_model is not None else self.triton_implementation_model
        )
        self._default_tir_selection_policy = None if tir_selection_policy is not None else self.tir_selection_policy

    def _configured_policies(self):
        profile_tir = getattr(self, "_profile_tir_selection_policy", None)
        tir_policy = (
            None
            if profile_tir is not None and self.tir_selection_policy is profile_tir
            else self.tir_selection_policy
        )
        return dict(
            codegen_backend=self.codegen_backend,
            bufferize_opt_level=self.bufferize_opt_level,
            vectorization_policy=self.vectorization_policy,
            distribution_policy=self.distribution_policy,
            selection_policy=self.selection_policy,
            bufferization_policy=self.bufferization_policy,
            packing_policy=self.packing_policy,
            tir_selection_policy=tir_policy,
            tir_lowering_policy=self.tir_lowering_policy,
            microkernel_selection_policy=self.microkernel_selection_policy,
            triton_implementation_model=self.triton_implementation_model,
        )

    def _reconfiguration_policies(self, *, placements):
        selection_overridden = self.selection_policy is not self._default_selection_policy
        bufferization_overridden = self.bufferization_policy is not self._default_bufferization_policy
        catalog_overridden = self.triton_implementation_model is not self._default_triton_implementation_model
        keep_bufferization = (
            bufferization_overridden
            or _placements_shard_rdata(placements) == _placements_shard_rdata(self.options.placements)
        )
        return dict(
            codegen_backend=self.codegen_backend,
            bufferize_opt_level=self.bufferize_opt_level,
            vectorization_policy=self.vectorization_policy,
            selection_policy=self.selection_policy if selection_overridden else None,
            bufferization_policy=self.bufferization_policy if keep_bufferization else None,
            packing_policy=self.packing_policy,
            tir_lowering_policy=self.tir_lowering_policy,
            microkernel_selection_policy=self.microkernel_selection_policy,
            triton_implementation_model=self.triton_implementation_model if catalog_overridden else None,
        )

    def _reconfigure_extra_kwargs(self, *, explicit_placement: bool):
        del explicit_placement
        return {}

    def _copy_default_policy_refs(self, configured):
        if self.selection_policy is self._default_selection_policy:
            configured._default_selection_policy = configured.selection_policy
        if self.bufferization_policy is self._default_bufferization_policy:
            configured._default_bufferization_policy = configured.bufferization_policy
        if self.triton_implementation_model is self._default_triton_implementation_model:
            configured._default_triton_implementation_model = configured.triton_implementation_model
        if (
            self.tir_selection_policy is self._default_tir_selection_policy
            and getattr(configured, "_profile_tir_selection_policy", None) is None
        ):
            configured._default_tir_selection_policy = configured.tir_selection_policy
        return configured

    def _reconfigure_with_placement(self, placement):
        """Rebuild a facade target (accepting ``(capability, *, options=..., **policies)``) for one placement."""
        from flagmega.targets.core.topology import _rebind_tir_selection_policy

        options = replace(self.options, placements=(placement,))
        configured = type(self)(
            self.machine.capability,
            options=options,
            **self._reconfiguration_policies(placements=options.placements),
            **self._reconfigure_extra_kwargs(explicit_placement=True),
        )
        configured = _rebind_tir_selection_policy(self, configured)
        return self._copy_default_policy_refs(configured)

    def register_package_planning_passes(self, registry) -> None:
        registry.add("FinalizeTIRPackage", "finalize-tir-package")

    def plan_execution_programs(self, module, kernels):
        from flagmega.targets.core.execution_programs import plan_execution_programs

        return plan_execution_programs(module, self, kernels)

    def propose_vectorization(self, module):
        rewrite = getattr(self.machine, "pre_vectorization_rewrite", None)
        return super().propose_vectorization(module if rewrite is None else rewrite(module))

    def verify(self, module) -> None:
        self.machine.verify(
            module,
            target_name=self.name,
            target_backend=self.backend_name,
            policy_version=self.policy_version,
            target_options=self.options,
            implementation_model=self.triton_implementation_model,
        )

    def register_post_auto_packing_passes(self, registry) -> None:
        super().register_post_auto_packing_passes(registry)
        registry.add("DecomposePagedAttention", "decompose-paged-attention")


__all__ = [
    "PagedAttentionWork",
    "PyFttTarget",
    "paged_attention_split_plan",
    "paged_attention_work",
]
