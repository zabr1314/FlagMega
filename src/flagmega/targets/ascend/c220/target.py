# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT facade for Ascend 910 machines."""

from dataclasses import replace

from flagmega.ir import ExecutionMesh, Placement
from flagmega.ir.schemas.execution_mesh import node_execution_mesh
from flagmega.targets.ascend import Ascend910Capability, Ascend910Machine
from flagmega.targets.core.topology import DeviceTopologyProfile, _reconfigure_topology_target
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.ftt.pyftt import PyFttTarget


class Ascend910Target(PyFttTarget):
    name = "ascend-910"
    policy_version = "pyftt-ascend-910/v1"
    codegen_platform = "ascend"
    codegen_architecture = "c220"
    ordinary_decode = True

    def __init__(
        self, capability: Ascend910Capability | None = None, *,
        topology: DeviceTopologyProfile | str | None = None,
        options: FttTargetOptions | None = None, triton_implementation_model=None, **policies,
    ) -> None:
        self._explicit_placement = options is not None
        machine = Ascend910Machine(capability, topology=topology, implementation_model=triton_implementation_model)
        super().__init__(
            machine, target_name=self.name, policy_version=self.policy_version, options=options,
            triton_implementation_model=triton_implementation_model, **policies,
        )

    def with_placement(self, placement: Placement) -> "Ascend910Target":
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return _reconfigure_topology_target(self, self.machine.topology, placement=placement)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> "Ascend910Target":
        return _reconfigure_topology_target(self, topology)

    def _supports_hc_pre_cofusion(self, module):
        return (self.capability.vector_core_num or 0) >= 37 and super()._supports_hc_pre_cofusion(module)

    def _ordinary_domains(self, module):
        mesh = ExecutionMesh.fixed((1,), axes=("b",)).to_data()
        nodes = tuple(
            replace(node, metadata={
                **node.metadata, "execution_mesh": mesh, "kernel_program_kind": "ordinary",
            })
            if node_execution_mesh(node) is None
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and not node.op.startswith("builtin.")
            else node for node in module.nodes
        )
        return replace(module, nodes=nodes)

    def propose_distribution(self, module, **options):
        return super().propose_distribution(self._ordinary_domains(module), **options)

    def auto_distribute(self, module, **options):
        return super().auto_distribute(self._ordinary_domains(module), **options)

    def form_dsa_attention(self, module):
        from flagmega.passes.graph.attention.form_dsa_attention import form_dsa_attention_blocks

        catalog = self.triton_implementation_model
        if (getattr(self, "codegen_backend", None) in (None, "triton")
                and catalog.find("rms_norm_rope", mode="decode")
                and any(impl.variant == "gqa_split_kv"
                        for impl in catalog.find("dsa_paged_attention", mode="decode"))):
            return form_dsa_attention_blocks(module, extended=True)
        return module

    def pack_sibling_projections(self, module):
        from flagmega.passes.graph.matmul.pack_sibling_projections import pack_sibling_projections

        if getattr(self, "codegen_backend", None) in (None, "triton"):
            return pack_sibling_projections(module)
        return module

    def register_post_decompose_passes(self, registry) -> None:
        if getattr(self, "codegen_backend", None) not in (None, "triton"):
            return
        registry.add("FormHyperInject", "form-hyper-inject")
        registry.add("FormDsaAttention", "form-dsa-attention")
        registry.add("FormInterleavedProjection", "form-interleaved-projection")
        registry.add("FormDenseLinear", "form-dense-linear")
        registry.add("FuseRoutedExpertBanks", "fuse-routed-expert-banks")
        registry.add("FormHcPre", "form-hc-pre")
        registry.add("FuseSharedExpertAndInject", "fuse-shared-expert-and-inject")


    def fuse_shared_expert_and_inject(self, module):
        from flagmega.passes.graph.residual.fuse_shared_expert_and_inject import fuse_shared_expert_and_inject
        from flagmega.passes.tir.lowering.canonicalize_planar_q4_weights import is_planar_q4_weight_candidate

        if self.implementation_catalog() is None:
            return module
        return fuse_shared_expert_and_inject(
            module, encoding="Q4_0", readonly=lambda value: is_planar_q4_weight_candidate(module, value),
        )

    def canonicalize_tir_weights(self, module, *, final=False):
        from flagmega.passes.tir.lowering.canonicalize_planar_q4_weights import canonicalize_planar_q4_weights
        from flagmega.passes.tir.lowering.canonicalize_planar_routed_q4_weights import (
            canonicalize_planar_routed_q4_weights,
        )

        if not final:
            module = canonicalize_planar_routed_q4_weights(module)
        return canonicalize_planar_q4_weights(module)

    def fuse_target_distributed_ops(self, module):
        from flagmega.targets.nvidia.sm120.passes.fuse_norm_q8 import fuse_sm120_norm_q8

        return fuse_sm120_norm_q8(super().fuse_target_distributed_ops(module))
