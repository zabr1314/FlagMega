# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Backend-independent FTT target composition.

The target owns the FTT compilation stages and their rule registration.
Concrete machines provide capabilities, memory
spaces, workspace annotation, and legality verification.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from flagmega.contracts.target import ImplementationCatalog
from flagmega.dialects.ftt.rules.vectorize import VectorizeRuleRegistry
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import IRModule, LaunchGeometry, Placement, SelectionPoint, TaskLaunchRecipe
from flagmega.passes.distributed import DistributedCandidateProviderRegistry
from flagmega.passes.distributed.materialize.realization import DistributedReshardRealizationPolicy
from flagmega.passes.distributed.pass_driver import AutoDistributedPass
from flagmega.passes.vectorize.auto_vectorize import AutoVectorizePass
from flagmega.targets.ftt.options import FttTargetOptions


class FttTarget(ABC):
    """Shared FTT policy facade parameterized by a concrete target machine."""

    name: str
    policy_version: str
    codegen_platform: str
    codegen_architecture: str

    def pre_post_ops_rules(self) -> tuple:
        """Backend overrides register only implemented kernel boundaries."""
        return ()

    def __init__(
        self,
        capability,
        options: FttTargetOptions,
        *,
        launch_planner,
        package_planner,
        packing_policy,
        vectorization_policy,
        distribution_policy,
        reshard_cost_model,
        operation_cost_model,
        selection_policy,
        bufferization_policy,
        tir_selection_policy,
        tir_lowering_policy,
        microkernel_selection_policy,
        triton_implementation_model=None,
        codegen_backend: str | None = None,
        bufferize_opt_level: str | None = None,
    ) -> None:
        self.capability = capability
        self.options = options
        if not callable(launch_planner):
            raise ValueError("FttTarget requires a concrete launch planner.")
        if not callable(package_planner):
            raise ValueError("FttTarget requires a concrete package planner.")
        self.launch_planner = launch_planner
        self.package_planner = package_planner
        for name, value in (
            ("vectorization policy", vectorization_policy),
            ("distribution policy", distribution_policy),
            ("distributed reshard cost model", reshard_cost_model),
            ("distributed operation cost model", operation_cost_model),
            ("selection policy", selection_policy),
            ("bufferization policy", bufferization_policy),
            ("packing policy", packing_policy),
            ("TIR selection policy", tir_selection_policy),
            ("TIR lowering policy", tir_lowering_policy),
            ("TIR microkernel selection policy", microkernel_selection_policy),
        ):
            if value is None:
                raise ValueError(f"FttTarget requires a concrete {name}.")
        self.vectorization_policy = vectorization_policy
        self.distribution_policy = distribution_policy
        self.reshard_cost_model = reshard_cost_model
        self.operation_cost_model = operation_cost_model
        self.selection_policy = selection_policy
        self.bufferize_opt_level = bufferize_opt_level
        self.bufferization_policy = (
            bufferization_policy
            if bufferize_opt_level is None
            or getattr(getattr(bufferization_policy, "options", None), "optimization_level", None)
            == bufferize_opt_level
            else bufferization_policy.with_optimization_level(bufferize_opt_level)
        )
        self.packing_policy = packing_policy
        self.tir_selection_policy = tir_selection_policy
        self.tir_lowering_policy = tir_lowering_policy
        self.microkernel_selection_policy = microkernel_selection_policy
        self.triton_implementation_model = triton_implementation_model
        self.codegen_backend = codegen_backend

    supports_symbolic_checkpoints = True

    def implementation_catalog(self, backend_name: str | None = None) -> ImplementationCatalog | None:
        catalog = self.triton_implementation_model
        if catalog is None:
            return None
        selected = self.codegen_backend if backend_name is None else backend_name
        return catalog if selected in (None, catalog.backend_name) else None

    @property
    def execution_domain_policy(self):
        from flagmega.targets.ftt.triton_policies import FttExecutionDomainPolicy

        return FttExecutionDomainPolicy(self)

    def prepare_pre_vectorize(self, module):
        return module

    def prepare_distribution_domains(self, module):
        from flagmega.passes.graph.recurrent.form_parallel_ple import mark_parallel_ple_domains

        return mark_parallel_ple_domains(self.form_dsa_attention(module))

    def prepare_before_hoist(self, module):
        from flagmega.targets.ftt.triton_policies import fuse_routed_expert_banks

        if module.stage not in {"routed_expert_banks_fused", "hc_pre_formed", "shared_expert_and_inject_fused"}:
            module = fuse_routed_expert_banks(module, self)
        return self.pack_sibling_projections(module)

    def pack_sibling_projections(self, module):
        return module

    def form_dsa_attention(self, module):
        return module

    def fuse_shared_expert_and_inject(self, module):
        return module

    def iq4_q8_preparation_policy(self, module):
        from flagmega.passes.graph.quantized.insert_iq4_xs_q8_1_preparation import insert_iq4_q8_preparation

        return insert_iq4_q8_preparation(module)

    def run_extension_stage(self, name, module):
        from flagmega.dialects.ftt.passes.decompose_paged_attention import decompose_paged_attention
        from flagmega.passes.graph.matmul.form_dense_linear import form_dense_linear
        from flagmega.passes.graph.matmul.form_interleaved_projection import form_interleaved_projection
        from flagmega.passes.graph.residual.form_hc_pre import form_hc_pre
        from flagmega.passes.graph.residual.form_hyper_inject import form_hyper_inject
        from flagmega.targets.ftt.triton_policies import fuse_routed_expert_banks

        transforms = {
            "decompose-paged-attention": lambda value: decompose_paged_attention(value, self),
            "form-hyper-inject": form_hyper_inject,
            "form-dsa-attention": self.form_dsa_attention,
            "form-interleaved-projection": lambda value: form_interleaved_projection(value, allow_q8_fp32=True),
            "form-dense-linear": form_dense_linear,
            "form-hc-pre": lambda value: form_hc_pre(value, cofusion=self._supports_hc_pre_cofusion(value)),
            "fuse-routed-expert-banks": lambda value: fuse_routed_expert_banks(value, self),
            "fuse-shared-expert-and-inject": self.fuse_shared_expert_and_inject,
            "insert-iq4-q8-preparation": self.iq4_q8_preparation_policy,
        }
        transform = transforms.get(name)
        return module if transform is None else transform(module)

    def _supports_hc_pre_cofusion(self, module):
        catalog = self.implementation_catalog()
        return (module.metadata.get("hc_prologue_cofusion") is True and catalog is not None
                and any(impl.variant == "norm_down_gate" for impl in catalog.find("hc_pre_norm"))
                and any(impl.variant == "up_collapse" for impl in catalog.find("hc_pre_collapse")))

    def prepare_pre_tir_proposal(self, module):
        from flagmega.passes.graph.moe.form_router_staged_topk import form_router_staged_topk

        catalog = self.implementation_catalog()
        if module.metadata.get("router_topk_fusion", True) and catalog is not None:
            shapes = {
                (impl.parameters["elements_per_program"], impl.parameters["router_k"])
                for impl in catalog.find("staged_routing", indexing="local", fused_projection=True)
            }
            if shapes:
                return form_router_staged_topk(module, shapes)
        return module

    def prepare_constant_cse(self, module):
        return module

    def fuse_target_distributed_ops(self, module):
        from flagmega.passes.tir.fusion.fuse_distributed_ops import fuse_distributed_ops

        return fuse_distributed_ops(module, fusion_rules=self.pre_post_ops_rules(), fuse_qkv_cache_front=False)

    def canonicalize_tir_weights(self, module, *, final=False):
        return module

    def plan_execution_programs(self, module, kernels):
        return module

    def with_bufferize_opt_level(self, level: str) -> FttTarget:
        """Configure one compiler without mutating the registered target."""
        new_policy = self.bufferization_policy.with_optimization_level(level)
        state = {
            **vars(self),
            "bufferization_policy": new_policy,
            "bufferize_opt_level": level,
        }
        if getattr(self, "_default_bufferization_policy", None) is self.bufferization_policy:
            state["_default_bufferization_policy"] = new_policy
        target = type(self).__new__(type(self))
        object.__setattr__(target, "__dict__", state)
        previous_pdl = getattr(self, "_annotate_pdl_workspaces", None)
        target_pdl = getattr(target, "_annotate_pdl_workspaces", None)
        if (
            previous_pdl is not None
            and target_pdl is not None
            and getattr(self.tir_selection_policy, "workspace_annotator", None) == previous_pdl
        ):
            from flagmega.contracts.tir_backend import default_tir_backend

            rebound = default_tir_backend().rebind_selection(
                self.tir_selection_policy, previous_pdl, target_pdl,
            )
            target.tir_selection_policy = rebound
            if getattr(self, "_profile_tir_selection_policy", None) is self.tir_selection_policy:
                target._profile_tir_selection_policy = rebound
        return target

    def propose_vectorization(self, module: IRModule) -> IRModule:
        return AutoVectorizePass.propose(module, self)

    def apply_vectorization(self, module: IRModule) -> IRModule:
        return AutoVectorizePass.run(module, self)

    def register_auto_vectorize_rules(self, registry: VectorizeRuleRegistry) -> None:
        self.vectorization_policy.register_rules(registry)

    def register_pack_propagation_rules(self, registry: VectorizeRuleRegistry) -> None:
        self.vectorization_policy.register_propagation_rules(registry)

    def distributed_placements(self, module: IRModule) -> tuple[Placement, ...]:
        return self.distribution_policy.placements(module)

    def register_auto_distributed_candidate_providers(
        self,
        registry: DistributedCandidateProviderRegistry,
    ) -> None:
        self.distribution_policy.register_candidate_providers(registry)

    def distributed_reshard_realization_policy(self, ) -> DistributedReshardRealizationPolicy:
        return self.distribution_policy.reshard_realization_policy()

    def distributed_reshard_cost_model(self):
        return self.reshard_cost_model

    def distributed_operation_cost_model(self):
        return self.operation_cost_model

    def auto_distribute(self, module: IRModule, *, locked_constant_chip_sbps=None) -> IRModule:
        # Distributed type inference owns VectorType just like every other
        # element type.  Lowering a selected vector expression to a scalar
        # schedule contract here used to erase its physical type before the
        # distribution search and made the distributed dump misleading.
        return AutoDistributedPass.run(module, self, locked_constant_chip_sbps=locked_constant_chip_sbps)

    def propose_distribution(self, module: IRModule, *, locked_constant_chip_sbps=None) -> IRModule:
        return AutoDistributedPass.propose(module, self, locked_constant_chip_sbps=locked_constant_chip_sbps)

    def apply_distribution(self, module: IRModule, *, locked_constant_chip_sbps=None) -> IRModule:
        return AutoDistributedPass.apply(module, self, locked_constant_chip_sbps=locked_constant_chip_sbps)

    def propose_packing(self, module: IRModule) -> IRModule:
        return self.packing_policy.propose(module, self)

    def apply_packing(self, module: IRModule) -> IRModule:
        return self.packing_policy.apply(module, self)

    def register_post_auto_packing_passes(self, registry) -> None:
        """Register backend-level graph passes that run after ABI threading.

        Concrete physical machines do not participate in this hook. Backends
        such as PyFTT may extend it with semantic FTT rewrites.
        """

        del registry

    def register_post_decompose_passes(self, registry) -> None:
        del registry

    def register_pre_vectorize_passes(self, registry) -> None:
        del registry

    def register_post_auto_distributed_passes(self, registry) -> None:
        del registry

    def register_pre_tir_proposal_passes(self, registry) -> None:
        if self.implementation_catalog() is not None:
            registry.add("ProposeTIRCandidates", "propose-tir")

    def register_package_planning_passes(self, registry) -> None:
        del registry

    def register_pre_bufferization_passes(self, registry) -> None:
        del registry

    def register_post_synchronization_passes(self, registry) -> None:
        del registry

    def propose_tir(self, module: IRModule) -> IRModule:
        return self.tir_selection_policy.propose(module, self)

    def lower_to_tir(self, module: IRModule) -> IRModule:
        return self.tir_lowering_policy.lower(module, self)

    def launch_geometry_candidates(
        self,
        module: IRModule,
        node,
        candidates,
        default_candidate: str,
    ) -> tuple[LaunchGeometry, ...]:
        """Offer target-proven execution variants for one selected kernel.

        The default hook adds no variant: an implementation keeps exactly
        the launch geometry it was reviewed with. A target opts in per
        candidate through ``facts["launch_geometry"]`` (exact warp counts
        and register budgets), and a persistent independent-task mapping
        under a dynamic execution mesh may expose a smaller CTA cap. The
        hook never changes data ownership; the TIR lowering applies the
        selected geometry after the distribution is frozen.
        """
        from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, KernelProgramKind, effective_execution_mesh

        base = next((candidate for candidate in candidates if candidate.id == default_candidate), None)
        if base is None:
            return ()
        variants: list[LaunchGeometry] = []
        for candidate in candidates:
            declared = candidate.facts.get("launch_geometry")
            if declared is None:
                continue
            if not isinstance(declared, Mapping):
                raise IRSchemaError("launch_geometry facts must be a mapping.")
            required = candidate.parameters.get("compute_num_warps", 1)
            required = required if type(required) is int and required > 0 else 1
            for value in _declared_launch_values(declared, "num_warps"):
                geometry = LaunchGeometry(num_warps=value, base_candidate=candidate.id)
                if geometry.num_warps >= required:
                    variants.append(geometry)
            variants.extend(
                LaunchGeometry(maxnreg=value, base_candidate=candidate.id)
                for value in _declared_launch_values(declared, "maxnreg"))
            for warps, cap in declared.get("warp_register_pairs", ()):
                geometry = LaunchGeometry(num_warps=warps, maxnreg=cap, base_candidate=candidate.id)
                if geometry.num_warps >= required:
                    variants.append(geometry)
        mesh = effective_execution_mesh(module, node)
        if mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC:
            from flagmega.abi.package.package_plan import task_recipe
            try:
                recipe = task_recipe(base.parameters, node.type, node_id=node.id)
            except (IRSchemaError, IRVerificationError, KeyError, TypeError, ValueError):
                # A mapping this node type cannot express is not a launch
                # choice; execution planning still reports it in context.
                recipe = None
            if (type(recipe) is TaskLaunchRecipe
                    and recipe.program_kind is KernelProgramKind.PERSISTENT):
                mapping = dict(base.parameters["task_mapping"])
                variants.extend(
                    LaunchGeometry(
                        task_mapping={**mapping,
                                      "max_ctas": cap},
                        base_candidate=base.id,
                    ) for cap in _launch_cta_caps(recipe))
        seen: set[str] = set()
        unique = []
        for geometry in variants:
            identifier = geometry.candidate_id(geometry.base_candidate or base.id)
            if identifier not in seen:
                seen.add(identifier)
                unique.append(geometry)
        return tuple(unique)

    def propose_microkernels(self, module: IRModule) -> IRModule:
        return self.microkernel_selection_policy.propose(module, self)

    def plan_storage_alignments(self, module: IRModule) -> IRModule:
        from flagmega.passes.tir.lowering.plan_storage_alignments import plan_storage_alignments

        return plan_storage_alignments(module, self.microkernel_selection_policy.registry,
                                       self.triton_implementation_model, capability=self.capability)

    def select_microkernels(self, module: IRModule) -> IRModule:
        return self.microkernel_selection_policy.apply(module, self)

    def plan_launch(self, module: IRModule, kernel_nodes) -> dict[str, object]:
        return dict(self.launch_planner(module, tuple(kernel_nodes)))

    def plan_codegen_package(
        self,
        module: IRModule,
        kernel_nodes,
    ) -> dict[str, object]:
        return dict(self.package_planner(
            module,
            tuple(kernel_nodes),
            self.capability,
            self.options,
        ))

    def bufferize(self, module: IRModule, *, pinned_readonly_plan=None) -> IRModule:
        return self.bufferization_policy.bufferize(module, pinned_readonly_plan=pinned_readonly_plan)

    def plan_function_memory(self, module: IRModule) -> IRModule:
        return self.bufferization_policy.plan_function_memory(module)

    def plan_memory_synchronization(self, module: IRModule) -> IRModule:
        return self.bufferization_policy.plan_memory_synchronization(module)

    def add_default_selections(
        self,
        module: IRModule,
        points: tuple[SelectionPoint, ...],
        rationale: str,
        *,
        policy_version: str | None = None,
    ) -> IRModule:
        return self.selection_policy.add_defaults(
            module,
            points,
            rationale,
            capability=self.capability,
            target_name=self.name,
            policy_version=policy_version or self.policy_version,
        )

    @abstractmethod
    def verify(self, module: IRModule) -> None:
        """Verify concrete-machine legality and serialized target identity."""


def _declared_launch_values(declared: Mapping, name: str) -> tuple:
    values = declared.get(name, ())
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise IRSchemaError(f"launch_geometry.{name} must be a sequence of exact values.")
    return tuple(values)


def _launch_cta_caps(recipe: TaskLaunchRecipe) -> tuple[int, ...]:
    """Smaller caps down to 1/16 of the reviewed grid, then the full domain."""
    effective = recipe.grid_upper_bound[0]
    caps: list[int] = []
    for divisor in (2, 4, 8, 16):
        cap = max(effective // divisor, 1)
        if cap < effective and cap not in caps:
            caps.append(cap)
    tasks = recipe.task_count
    full_grid = tasks if isinstance(tasks, int) else tasks.maximum
    if full_grid is not None and effective < full_grid:
        caps.append(full_grid)
    return tuple(caps)


__all__ = ["FttTarget"]
