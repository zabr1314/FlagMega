# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 profile for RTX 5060 Ti native quantized kernels."""

from dataclasses import dataclass, replace
from typing import ClassVar

from flagmega.abi.formats.iq4_xs_q8_1.contract import FUSED_NORM_OPS as FUSED_OPS
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.dialects.quantized.nvfp4.ops.layout import SM120_PROJECTION_TILES as SM120_PROJECTION_TILES
from flagmega.ir import Placement
from flagmega.targets.core.topology import (
    RTX_5060TI_36SM,
    DeviceTopologyProfile,
    _rebind_tir_selection_policy,
    _reconfigure_topology_target,
    resolve_device_topology,
)
from flagmega.targets.ftt.pyftt import PyFttTarget
from flagmega.targets.nvidia.capability import Sm90Capability
from flagmega.targets.nvidia.machine import NvidiaSm90Machine


@dataclass(frozen=True)
class Sm120Capability(Sm90Capability):
    compute_major: ClassVar[int] = 12
    # The target declares its source-level option ABI for offline compilation.
    # Runtime preparation checks the installed NVIDIA compiler separately.
    supported_program_compile_options: ClassVar[frozenset[str]] = (
        Sm90Capability.supported_program_compile_options | {"enable_static_shared", "num_stages"}
    )
    schema: ClassVar[str] = "flagmega.nvidia-sm120-capability/v1"
    compute_capability: tuple[int, int] = (12, 0)
    max_threads_per_sm: int = 1536
    max_shared_memory_bytes: int = 101376
    supports_tma: bool = True
    supports_warp_specialize: bool = True
    # WGMMA is sm_90a-only; sm_120 has no Hopper MMA v3.
    supports_mma_v3: bool = False


class NvidiaSm120Machine(NvidiaSm90Machine):
    """Reuse portable NVIDIA services with SM120 resource limits."""

    name = "nvidia-sm120"
    policy_version = "nvidia-sm120-machine/v1"
    codegen_architecture = "sm120"

    def __init__(
        self, capability=None, *, topology: DeviceTopologyProfile | str | None = None,
        implementation_model=None,
    ):
        super().__init__(
            capability or Sm120Capability(),
            topology=resolve_device_topology(topology, default=RTX_5060TI_36SM, expected_platform="nvidia"),
            implementation_model=implementation_model,
        )

    def triton_implementation_model(self, supplied=None):
        base = super().triton_implementation_model(supplied)
        if supplied is not None or self._implementation_model is not None:
            return base
        return default_tir_backend().catalog("nvidia-sm120", base, self.capability)


class NvidiaSm120Target(PyFttTarget):
    name = "nvidia-sm120"
    policy_version = "pyftt-nvidia-sm120/v1"
    codegen_platform = "nvidia"
    codegen_architecture = "sm120"

    def __init__(
        self, capability=None, *, topology: DeviceTopologyProfile | str | None = None, options=None,
        module_profile=None, explicit_placement=None, ordinary_decode=None, enable_iq4_q8_preparation=None, **policies,
    ):
        self._explicit_placement = options is not None if explicit_placement is None else explicit_placement
        machine = NvidiaSm120Machine(
            capability,
            topology=topology,
            implementation_model=policies.get("triton_implementation_model"),
        )
        active_options = options or machine.default_ftt_options()
        self._module_profile = module_profile
        self._ordinary_decode_override = ordinary_decode
        self._iq4_q8_preparation_override = enable_iq4_q8_preparation
        self._profile_tir_selection_policy = None
        ordinary, preparation = False, False
        if (module_profile is not None
                and policies.get("codegen_backend") in (None, "triton")
                and active_options.placements == (Placement((1,), "x", "b"),)):
            ordinary, preparation, selection = self._decode_configuration(module_profile, machine)
            if selection is not None:
                policies = {**policies, "tir_selection_policy": selection}
                self._profile_tir_selection_policy = selection
        self.ordinary_decode = ordinary if ordinary_decode is None else ordinary_decode
        sb = module_profile.metadata_flags.get("shape_bucket", {}) if module_profile is not None else {}
        binding = module_profile.metadata_flags.get("shape_bucket_binding", {}) if module_profile is not None else {}
        is_prefill_bucket = (
            str(sb.get("bucket") or "").startswith("prefill")
            or binding.get("is_static_point") is False
        )
        self.symbolic_prefill = (
            module_profile is not None
            and active_options.placements == (Placement((1,), "x", "b"),)
            and policies.get("codegen_backend") in (None, "triton")
            and is_prefill_bucket
        )
        self.fp32_residual_fusions = (
            (self.ordinary_decode or self.symbolic_prefill) and module_profile is not None
            and module_profile.metadata_flags.get("fp32_residual_fusions") is True
        )
        self.enable_iq4_q8_preparation = preparation if enable_iq4_q8_preparation is None else enable_iq4_q8_preparation
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            **policies,
        )

    def _reconfigure_extra_kwargs(self, *, explicit_placement: bool):
        return {
            "module_profile": self._module_profile,
            "explicit_placement": explicit_placement,
            "ordinary_decode": self._ordinary_decode_override,
            "enable_iq4_q8_preparation": self._iq4_q8_preparation_override,
        }

    def for_profile(self, profile):
        configured = type(self)(
            self.capability, topology=self.machine.topology, options=self.options,
            module_profile=profile, explicit_placement=self._explicit_placement,
            ordinary_decode=self._ordinary_decode_override,
            enable_iq4_q8_preparation=self._iq4_q8_preparation_override,
            **self._configured_policies(),
        )
        if configured._profile_tir_selection_policy is None:
            configured = _rebind_tir_selection_policy(self, configured)
        return self._copy_default_policy_refs(configured)

    @staticmethod
    def _decode_configuration(profile, machine):
        from flagmega.targets.nvidia.sm120.decode_policy import supports_sm120_ordinary_decode

        metadata = profile.metadata_flags
        share_preparation = metadata.get("iq4_q8_share_same_source") is True
        shared_insertion = metadata.get("iq4_q8_insertion", {}).get("sharing") == "same-source"
        ordinary = not profile.has_kernel_program_partition and supports_sm120_ordinary_decode(profile.module)
        has_gdn_fused = "nn.gdn_fused_q8" in profile.ops
        has_gqa = "nn.gqa_decode_attn" in profile.ops
        has_fused_norm = not profile.ops.isdisjoint(FUSED_OPS)
        has_q8_prepare = "math.q8_1_prepare" in profile.ops
        has_explicit_native = has_gdn_fused or has_gqa or has_fused_norm or (has_q8_prepare and not shared_insertion)
        selection = None
        if ordinary or has_explicit_native:
            selection = default_tir_backend().selection_policy(
                "nvidia-sm120",
                machine.annotate_workspaces, ordinary=ordinary, has_fused_norm=has_fused_norm,
                has_gqa=has_gqa, has_gdn_fused=has_gdn_fused,
            )
        preparation = (ordinary or share_preparation) and not (has_q8_prepare or has_gdn_fused)
        return ordinary, preparation, selection

    def register_post_decompose_passes(self, registry) -> None:
        super().register_post_decompose_passes(registry)
        if self.enable_iq4_q8_preparation:
            registry.add("InsertIQ4Q8Preparation", "insert-iq4-q8-preparation")

        if self.fp32_residual_fusions:
            registry.add("FormHyperInject", "form-hyper-inject")
            if not self.symbolic_prefill:
                registry.add("FormDsaAttention", "form-dsa-attention")
            registry.add("FormHcPre", "form-hc-pre")
            if not self.symbolic_prefill:
                registry.add("FuseSharedExpertAndInject", "fuse-shared-expert-and-inject")

    def form_dsa_attention(self, module):
        from flagmega.passes.graph.attention.form_dsa_attention import form_dsa_attention_blocks

        return form_dsa_attention_blocks(module) if self.fp32_residual_fusions else module

    def lower_to_tir(self, module):
        if module.metadata.get("sm120_bf16_residual_rounding") and not self.symbolic_prefill:
            from flagmega.ir import verify_module

            module = verify_module(replace(module, nodes=tuple(
                replace(node, attrs={**node.attrs, "round_output_bf16": True})
                if node.op in ("nn.hyper_inject", "nn.gated_residual_inject") else node
                for node in module.nodes)))
        if module.metadata.get("sm120_nvfp4_overlap_gather"):
            from flagmega.passes.graph.moe.plan_expert_gather import schedule_expert_gather

            module = schedule_expert_gather(module)
        return super().lower_to_tir(module)

    def fuse_shared_expert_and_inject(self, module):
        from flagmega.passes.graph.residual.fuse_shared_expert_and_inject import fuse_shared_expert_and_inject

        return fuse_shared_expert_and_inject(module) if self.fp32_residual_fusions else module

    def register_pre_vectorize_passes(self, registry) -> None:
        super().register_pre_vectorize_passes(registry)
        if self.codegen_backend == "triton":
            registry.add("AutoVectorize", "propose-vectorization")

    def register_post_auto_distributed_passes(self, registry) -> None:
        super().register_post_auto_distributed_passes(registry)
        if self.implementation_catalog() is not None:
            registry.add("ConstantCSE", "constant-cse")

    def prepare_pre_vectorize(self, module):
        if (self.codegen_backend == "triton"
                and any(node.op in {"nn.causal_conv_frame", "nn.row_normalize"} for node in module.nodes)):
            from flagmega.passes.graph.tensor.prepare_image_primitives import prepare_image_primitives

            return prepare_image_primitives(module)
        return module

    def prepare_constant_cse(self, module):
        from flagmega.targets.nvidia.sm120.passes.lower_nvfp4 import lower_sm120_nvfp4

        return lower_sm120_nvfp4(module, self)

    def fuse_target_distributed_ops(self, module):
        from flagmega.targets.nvidia.sm120.passes.fuse_norm_q8 import fuse_sm120_norm_q8

        module = super().fuse_target_distributed_ops(module)
        return fuse_sm120_norm_q8(module) if self.ordinary_decode else module

    def iq4_q8_preparation_policy(self, module):
        from flagmega.targets.nvidia.sm120.passes.insert_iq4_xs_q8_1_preparation import prepare_iq4_q8

        return prepare_iq4_q8(module, self.implementation_catalog(), ordinary_decode=self.ordinary_decode)

    def register_auto_distributed_candidate_providers(self, registry):
        from flagmega.dialects.quantized.iq4_xs_q8_1.ops.common import OPS
        from flagmega.passes.distributed.providers.registry import BroadcastCandidateProvider
        from flagmega.targets.nvidia.distributed_providers import GqaDecodeDistribution, register_warp_row_distribution

        super().register_auto_distributed_candidate_providers(registry)
        if self.options.placements != (Placement((1,), "x", "b"),):
            return
        if self.ordinary_decode or self.tir_selection_policy.registry.provider_for("nn.gdn_fused_q8") is not None:
            registry.add(BroadcastCandidateProvider(frozenset({"nn.gdn_fused_q8"})))
        if self.tir_selection_policy.registry.provider_for("nn.gqa_decode_attn") is not None:
            registry.add(GqaDecodeDistribution(frozenset({"nn.gqa_decode_attn"})))

        fused_norms = frozenset(op for op in FUSED_OPS
                                if self.tir_selection_policy.registry.provider_for(op) is not None)
        if fused_norms:
            registry.add(BroadcastCandidateProvider(fused_norms))
        if self.ordinary_decode or any(self.tir_selection_policy.registry.provider_for(op) is not None for op in OPS):
            unregistered = frozenset(op for op in OPS if registry.try_get(op) is None)
            if unregistered:
                registry.add(BroadcastCandidateProvider(unregistered))
        else:
            register_warp_row_distribution(registry)
            remaining = frozenset(op for op in OPS if registry.try_get(op) is None)
            if remaining:
                registry.add(BroadcastCandidateProvider(remaining))

    def launch_geometry_candidates(self, module, node, candidates, default_candidate):
        from functools import partial

        launch_geometries = partial(default_tir_backend().launch_geometries, "nvidia-sm120")

        return (*super().launch_geometry_candidates(module, node, candidates, default_candidate),
                *(geometry for candidate in candidates for geometry in launch_geometries(candidate)))

    def with_placement(self, placement: Placement) -> "NvidiaSm120Target":
        """Reconfigure distribution before proposal, retaining installed kernels."""
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return _reconfigure_topology_target(self, self.machine.topology, placement=placement)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> "NvidiaSm120Target":
        return _reconfigure_topology_target(self, topology)
