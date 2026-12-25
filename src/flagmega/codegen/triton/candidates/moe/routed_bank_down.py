# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct-bank down-projection task coverage."""

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.ir.ops.nn.moe.routed_bank_down import ACTIVATION_QUANTIZATION
from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.types.distributed_inference import tensor_of

from .routed_bank_gate_up import routed_bank_parameters, supports_routed_bank_layout


def supports_routed_bank_down(implementation, encoding, routes, width, rows):
    contract = implementation.contract
    alignment = contract.get("k_alignment", 256)
    return (contract.get("weight_encoding") == encoding and contract.get("route_count", routes) == routes
            and width % alignment == 0
            and (contract.get("masked_rows") or rows % implementation.parameters["tile_n"] == 0))


class RoutedBankDownCandidateProvider:
    op_names = frozenset({"nn.routed_bank_down"})

    def propose(self, node, context):
        mesh = effective_execution_mesh(context.module, node)
        is_dynamic = mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
        if not is_dynamic and getattr(context.target, "codegen_platform", None) != "amd":
            return None
        if node.attrs.get("activation_quantization") == "fp16_operands":
            from .routed_bank_gate_up import _q4_wmma_proposal

            return _q4_wmma_proposal("routed_bank_down", node, context)
        ids = tensor_of(context.module.node_map[node.inputs[1]].type)
        if ids.shape[0].value != 1:
            return None
        if node.attrs.get("per_route", False):
            return None
        tokens = int(node.attrs.get("tokens", 1))
        result = tensor_of(node.type)
        if (tokens != 1 or result.shape[0].value != 1) and getattr(context.target, "codegen_platform", None) != "amd":
            return None
        activation = tensor_of(context.module.node_map[node.inputs[0]].type)
        routes, width = (dim.fixed_value for dim in activation.shape)
        rows = result.shape[1].fixed_value
        architecture = context.target.codegen_architecture
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters=(parameters if is_dynamic else {}),
            )
            for implementation in context.implementations(
                "routed_bank_down", weight_encoding=node.attrs["weight_encoding"]
            )
            if implementation.contract.get("architecture", architecture) == architecture
            and node.attrs["activation_quantization"] == ACTIVATION_QUANTIZATION.get(node.attrs["weight_encoding"])
            and supports_routed_bank_down(implementation, node.attrs["weight_encoding"], routes, width, rows)
            and supports_routed_bank_layout(implementation, node, context.module, (2,))
            and (parameters := routed_bank_parameters(context.target, implementation, rows, width, routes,
                                                     gate_up=False)) is not None
        )
        if not candidates:
            return None
        if context.target.codegen_platform != "ascend":
            default = context.choose_default(
                "routed_bank_down", candidates, node=node, portable_fallback=candidates[0].id
            )
            return TritonCandidateProposal(candidates, default)
        baseline = next((candidate for candidate in candidates if not candidate.parameters.get("routed_schedule")),
                        candidates[0])
        cores = getattr(context.target.machine.capability, "vector_core_num", None)
        baseline_tiles = (rows + baseline.parameters["tile_n"] - 1) // baseline.parameters["tile_n"]
        # Split across routes when the serial projection would leave part of a wave idle.
        can_use_schedule = (
            baseline.parameters.get("planar_q4_0_tile_n") and cores and baseline_tiles < cores <= 2 * baseline_tiles
        )
        default = candidates[0] if can_use_schedule else baseline
        return TritonCandidateProposal(candidates, default.id)
