# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility facade for PyFTT configured with an SM90 machine."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.ir import DType, Placement, tensor_type
from flagmega.targets.core.topology import (
    DeviceTopologyProfile,
    _rebind_tir_selection_policy,
    _reconfigure_topology_target,
)
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.ftt.pyftt import PyFttTarget
from flagmega.targets.nvidia import Sm90Capability
from flagmega.targets.nvidia.machine import NvidiaSm90Machine


class NvidiaSm90Target(PyFttTarget):
    """Legacy target spelling; graph policies are owned by :class:`PyFttTarget`."""

    name = "nvidia-sm90"
    policy_version = "pyftt-nvidia-sm90/v31"
    codegen_platform = "nvidia"
    codegen_architecture = "sm90"

    def __init__(
        self,
        capability: Sm90Capability | None = None,
        *,
        topology: DeviceTopologyProfile | str | None = None,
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
        module_profile=None,
        explicit_placement=None,
        sm90_pdl_ordinary_decode=None,
    ) -> None:
        self._explicit_placement = options is not None if explicit_placement is None else explicit_placement
        machine = NvidiaSm90Machine(
            capability,
            topology=topology,
            implementation_model=triton_implementation_model,
        )
        active_options = options or machine.default_ftt_options()
        from flagmega.targets.nvidia.sm90.pdl_policy import supports_sm90_pdl_ordinary_decode

        eligibility = SimpleNamespace(
            capability=machine.capability, options=active_options, codegen_backend=codegen_backend,
            codegen_architecture=self.codegen_architecture, _explicit_placement=self._explicit_placement,
        )
        self._module_profile = module_profile
        self._pdl_decode_override = sm90_pdl_ordinary_decode
        self.sm90_pdl_ordinary_decode = (
            module_profile is not None and supports_sm90_pdl_ordinary_decode(module_profile.module, eligibility)
            if sm90_pdl_ordinary_decode is None else sm90_pdl_ordinary_decode
        )
        self._profile_tir_selection_policy = None
        if self.sm90_pdl_ordinary_decode:
            tir_selection_policy = self._pdl_selection_policy()
            self._profile_tir_selection_policy = tir_selection_policy
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            vectorization_policy=vectorization_policy,
            distribution_policy=distribution_policy,
            selection_policy=selection_policy,
            bufferization_policy=bufferization_policy,
            packing_policy=packing_policy,
            tir_selection_policy=tir_selection_policy,
            tir_lowering_policy=tir_lowering_policy,
            microkernel_selection_policy=microkernel_selection_policy,
            triton_implementation_model=triton_implementation_model,
            codegen_backend=codegen_backend,
            bufferize_opt_level=bufferize_opt_level,
        )

    def _pdl_selection_policy(self):
        return default_tir_backend().selection_policy("nvidia-sm90-pdl", self._annotate_pdl_workspaces)

    def _reconfigure_extra_kwargs(self, *, explicit_placement: bool):
        return {
            "module_profile": self._module_profile,
            "explicit_placement": explicit_placement,
            "sm90_pdl_ordinary_decode": self._pdl_decode_override,
        }

    def for_profile(self, profile):
        configured = type(self)(
            self.capability, topology=self.machine.topology, options=self.options,
            module_profile=profile, explicit_placement=self._explicit_placement,
            sm90_pdl_ordinary_decode=self._pdl_decode_override, **self._configured_policies(),
        )
        if configured._profile_tir_selection_policy is None:
            configured = _rebind_tir_selection_policy(self, configured)
        return self._copy_default_policy_refs(configured)

    @property
    def execution_domain_policy(self):
        if not self.sm90_pdl_ordinary_decode:
            return super().execution_domain_policy
        from flagmega.targets.nvidia.sm90.pdl_policy import Sm90PdlExecutionDomainPolicy

        return Sm90PdlExecutionDomainPolicy(self)

    def register_pre_vectorize_passes(self, registry) -> None:
        super().register_pre_vectorize_passes(registry)
        if self.sm90_pdl_ordinary_decode:
            registry.add("AutoVectorize", "propose-vectorization")

    def fuse_target_distributed_ops(self, module):
        if self.implementation_catalog() is None:
            return super().fuse_target_distributed_ops(module)
        from flagmega.targets.nvidia.sm90.passes.fuse_distributed import fuse_sm90_distributed_ops

        return fuse_sm90_distributed_ops(module, self)

    def fuse_shared_expert_and_inject(self, module):
        from flagmega.passes.graph.residual.fuse_shared_expert_and_inject import fuse_shared_expert_and_inject

        return fuse_shared_expert_and_inject(module) if self.implementation_catalog() is not None else module

    def iq4_q8_preparation_policy(self, module):
        from flagmega.targets.nvidia.sm120.passes.insert_iq4_xs_q8_1_preparation import prepare_iq4_q8

        return prepare_iq4_q8(module, self.implementation_catalog())

    def _annotate_pdl_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        candidates = self.machine.annotate_workspaces(node, candidates, module, mesh_hierarchy=mesh_hierarchy)
        kinds = {node.op for node in module.nodes}
        if {"nn.rms_qkv_proj", "nn.matmul_residual", "nn.rms_dense_matmul_glu"} <= kinds:
            scratch = {"name": "norm_sum_sq_shards", "type": tensor_type(DType.FLOAT32, (64,)),
                       "memory_space": "workspace", "alignment": 128, "lifetime": "persistent_zeroed"}
            candidates = tuple(
                replace(candidate, parameters={**candidate.parameters, "workspaces": (
                    *candidate.parameters.get("workspaces", ()), scratch)})
                if (candidate.parameters.get("family"), candidate.parameters.get("variant")) ==
                ("sm90_pdl_gemv", "rms_lm_head_argmax") else candidate
                for candidate in candidates
            )
        counter = {"name": "gqa_arrival_counter", "type": tensor_type(DType.INT32, (1,)),
                   "memory_space": "workspace", "alignment": 128, "lifetime": "persistent_zeroed"}

        def annotate_gqa(candidate):
            parameters = candidate.parameters
            if (parameters.get("family"), parameters.get("variant")) != ("rope_kv_cache_gqa_decode", "sm90_pdl"):
                return candidate
            workspaces = (*parameters.get("workspaces", ()), counter)
            split_kv = parameters.get("split_kv", 1)
            if split_kv > 1:
                from flagmega.ir import logical_type

                _, heads, width = logical_type(module.node_map[node.inputs[0]].type).shape
                workspaces += (
                    {"name": "gqa_split_partials", "type": tensor_type(DType.FLOAT32, (heads, split_kv, width + 4)),
                     "memory_space": "workspace", "alignment": 128, "lifetime": "invocation"},
                    {"name": "gqa_split_arrival", "type": tensor_type(DType.INT32, (heads,)),
                     "memory_space": "workspace", "alignment": 128, "lifetime": "persistent_zeroed"},
                )
            if (parameters.get("fuse_output_projection", False) and not parameters.get("small_cache_fallback")
                    and "nn.matmul_residual" in kinds):
                workspaces += tuple(
                    {"name": name, "type": tensor_type(DType.INT64, (size,)),
                     "memory_space": "workspace", "alignment": 128, "lifetime": "persistent_zeroed"}
                    for name, size in (("pdl_layer_epoch", 1), ("gqa_oproj_ready", 4))
                )
            return replace(candidate, parameters={**parameters, "workspaces": workspaces})

        return tuple(annotate_gqa(candidate) for candidate in candidates)

    def register_auto_distributed_candidate_providers(self, registry):
        from flagmega.passes.distributed.providers.registry import BroadcastCandidateProvider
        from flagmega.targets.nvidia.distributed_providers import (
            RmsQkvProjDistribution,
            RopeKvCacheGqaDecodeDistribution,
        )

        super().register_auto_distributed_candidate_providers(registry)
        registry.add(BroadcastCandidateProvider(frozenset({
            "nn.matmul_residual", "nn.rms_dense_matmul_glu", "nn.rms_lm_head_argmax",
        })))
        registry.add(RmsQkvProjDistribution(frozenset({"nn.rms_qkv_proj"})))
        registry.add(RopeKvCacheGqaDecodeDistribution(frozenset({"nn.rope_kv_cache_gqa_decode"})))

    def form_dsa_attention(self, module):
        from flagmega.passes.graph.attention.form_dsa_attention import form_dsa_attention_blocks

        if (getattr(self, "codegen_backend", None) in (None, "triton")
                and any(impl.variant == "gqa_split_kv"
                        for impl in self.triton_implementation_model.find("dsa_paged_attention", mode="decode"))
                and self.triton_implementation_model.find("rms_norm_rope", mode="decode")):
            return form_dsa_attention_blocks(module)
        return module

    def register_post_decompose_passes(self, registry) -> None:
        super().register_post_decompose_passes(registry)
        candidates = getattr(self.tir_selection_policy, "registry", None)
        if candidates is not None and candidates.provider_for("math.q8_1_prepare") is not None:
            registry.add("InsertIQ4Q8Preparation", "insert-iq4-q8-preparation")
        registry.add("FormHyperInject", "form-hyper-inject")
        registry.add("FormDsaAttention", "form-dsa-attention")
        registry.add("FormInterleavedProjection", "form-interleaved-projection")
        if getattr(self, "codegen_backend", None) in (None, "triton"):
            registry.add("FormDenseLinear", "form-dense-linear")
            registry.add("FuseRoutedExpertBanks", "fuse-routed-expert-banks")
            registry.add("FormHcPre", "form-hc-pre")
            registry.add("FuseSharedExpertAndInject", "fuse-shared-expert-and-inject")

    def with_placement(self, placement: Placement) -> NvidiaSm90Target:
        """Return the same SM90 policy with one explicit physical placement.

        Placement is a target configuration, so it is applied before
        distribution proposal and participates in candidate identities.  The
        target is rebuilt instead of mutating its distribution policy after
        the pipeline has started.
        """
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return _reconfigure_topology_target(self, self.machine.topology, placement=placement)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> NvidiaSm90Target:
        return _reconfigure_topology_target(self, topology)
