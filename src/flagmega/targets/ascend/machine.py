# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical machine policies for Ascend 910 Triton compilation."""

from dataclasses import replace

from flagmega.abi.platforms.ascend.geometry import (
    ascend_inline_f16_projection_geometry,
    ascend_split_k_vocab_geometry,
)
from flagmega.abi.platforms.ascend.geometry import (
    ascend_planar_q4_parameters as ascend_planar_q4_parameters,
)
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.errors import IRVerificationError
from flagmega.ir import CallableType, RefType, TupleType, tensor_type
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.passes.distributed.materialize.realization import SameChipParameterViewReshardRealizationPolicy
from flagmega.targets.ascend.capability import Ascend910Capability
from flagmega.targets.core.selection import CapabilitySelectionPolicy
from flagmega.targets.core.topology import (
    ASCEND_910C_24AIC,
    cost_model_from_topology,
    default_cooperative_placement,
    resolve_device_topology,
)
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.nvidia.memory import sm90_bufferization_options
from flagmega.targets.nvidia.package import sm90_codegen_package_plan
from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces
from flagmega.targets.nvidia.verifier import verify_sm90_module
from flagmega.targets.nvidia.workspaces import attach_workspace_requirements


class AscendSelectionPolicy(CapabilitySelectionPolicy):
    def __init__(self, vector_cores: int):
        self.vector_cores = vector_cores

    def choose_default(self, module, point, candidates):
        node = module.node_map.get(point.owner)
        if node is not None and node.op == "math.matmul" and node.attrs.get("round_product"):
            width = tensor_of(node.type).shape[-1]
            if width.is_fixed:
                min_tasks = (2 * self.vector_cores + 2) // 3
                options = tuple(candidate for candidate in candidates
                                if candidate.parameters.get("variant") == "warp_gemv")
                tiled = tuple(candidate for candidate in options
                              if width.fixed_value // candidate.parameters["tile_n"] >= min_tasks)
                if tiled:
                    return max(tiled, key=lambda candidate: candidate.parameters["tile_n"]).id
                if options:
                    # Keep as many independent output tasks as the shape permits.
                    return min(options, key=lambda candidate: candidate.parameters["tile_n"]).id
        return super().choose_default(module, point, candidates)


def _ascend_f16_projection_parameters(value_type, result_type, cores):
    from flagmega.ir import DistributedType, DType, TensorLayout

    value, output = tensor_of(value_type), tensor_of(result_type)
    if (value.rank != 2 or output.rank != 2
            or value.shape[0].value != 1 or output.shape[0].value != 1
            or value.dtype not in (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32)
            or output.dtype != DType.FLOAT32
            or any(t.layout != TensorLayout() for t in (value, output))
            or any(isinstance(t, DistributedType) and t.placement.physical_level_size("b") != 1
                   for t in (value_type, result_type))):
        return {}
    k, n = value.shape[1].fixed_value, output.shape[1].fixed_value
    if not 1024 <= k <= 8192 or k & (k - 1):
        return {}
    tile = next((tile for tile in (256, 64) if n % tile == 0 and n // tile >= (2 * cores + 2) // 3), None)
    if tile is None:
        return {}
    # Keep one 16 KiB FP16 code load within the vector core's UB budget.
    return {
        "planar_q4_layout": "tiled_transposed_f16_codes",
        "planar_q4_tile_n": tile,
        "planar_q4_tile_k": (512 // tile) * 32,
        "planar_q4_expand_scales": False,
        "planar_q4_loop_stages": 1,
        "ascend_enable_ubuf_saving": True,
    }


def _verify_ascend_state_type(value_type, stage: str) -> None:
    if isinstance(value_type, TupleType):
        for field_type in value_type.fields:
            _verify_ascend_state_type(field_type, stage)
        return
    if isinstance(value_type, CallableType):
        for parameter_type in value_type.parameters:
            _verify_ascend_state_type(parameter_type, stage)
        _verify_ascend_state_type(value_type.return_type, stage)
        return
    if isinstance(value_type, RefType):
        if value_type.name == "paged_attention_kv_cache":
            params = dict(value_type.parameters)
            if "kv_quant" in params:
                raise IRVerificationError("Ascend 910 does not support quantized paged KV cache.", stage=stage)
            if "pooled_ratio" in params:
                raise IRVerificationError("Ascend 910 does not support pooled paged KV cache.", stage=stage)
        for _, field_type in value_type.fields:
            _verify_ascend_state_type(field_type, stage)


def _verify_ascend_module_states(module) -> None:
    for node in module.nodes:
        _verify_ascend_state_type(node.type, module.stage)
    for function in (*module.prim_functions, *module.execution_functions, *module.kernel_definitions):
        for parameter in getattr(function, "parameters", ()):
            if hasattr(parameter, "type"):
                _verify_ascend_state_type(parameter.type, module.stage)
        results = getattr(function, "results", None)
        if results is not None:
            items = results if isinstance(results, (tuple, list)) else getattr(results, "values", (results,))
            for item in items:
                if hasattr(item, "type"):
                    _verify_ascend_state_type(item.type, module.stage)


def ascend_triton_implementation_model(capability: Ascend910Capability):
    return default_tir_backend().catalog("ascend", capability, weighted_route_cores=2 * ASCEND_910C_24AIC.sm_count)


class Ascend910Machine:
    name = "ascend-910"
    policy_version = "ascend-910-machine/v1"
    codegen_platform = "ascend"
    codegen_architecture = "c220"
    forms_interleaved_projection = True

    def __init__(self, capability=None, *, topology=None, implementation_model=None) -> None:
        self.topology = resolve_device_topology(topology, default=ASCEND_910C_24AIC, expected_platform="ascend")
        if capability is None:
            capability = Ascend910Capability()
        count = self.topology.sm_count
        if capability.cube_core_num != count:
            capability = replace(capability, cube_core_num=count, vector_core_num=2 * count)
        self.capability = capability
        if implementation_model is not None:
            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    def default_ftt_options(self) -> FttTargetOptions:
        return FttTargetOptions(
            placements=(default_cooperative_placement(self.topology),),
            vector_lane_bytes=16, vector_max_axes=1, packing_vector_bytes=16, packing_k_pack=2,
        )

    def triton_implementation_model(self, supplied=None):
        return supplied or self._implementation_model or ascend_triton_implementation_model(self.capability)

    def bufferization_options(self):
        return sm90_bufferization_options(self.capability)

    def memory_synchronization_protocol(self, module):
        return None

    def distributed_operation_cost_model(self):
        return cost_model_from_topology(self.topology)

    def distributed_reshard_realization_policy(self) -> SameChipParameterViewReshardRealizationPolicy:
        return SameChipParameterViewReshardRealizationPolicy()

    def distributed_reshard_cost_model(self):
        operation_cost = self.distributed_operation_cost_model()
        return DistributedReshardCostModel(
            grid_synchronization_cost=operation_cost.grid_synchronization_cycles,
            operation_cost_model=operation_cost,
        )

    def selection_policy(self, options):
        return AscendSelectionPolicy(self.capability.vector_core_num)

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        annotated = attach_workspace_requirements(node, candidates, module, mesh_hierarchy=mesh_hierarchy,
                                                 topology=self.topology)
        result = []
        for candidate in annotated:
            if node.op == "nn.swiglu_block_scaled_matmul" and "swiglu_splits" in candidate.parameters:
                n = tensor_of(node.type).shape[1].fixed_value
                partials = {
                    "name": "swiglu_partials",
                    "type": tensor_type("float32", (2, candidate.parameters["swiglu_splits"], n)),
                    "memory_space": "workspace", "alignment": 256, "lifetime": "invocation",
                }
                candidate = replace(candidate, parameters={**candidate.parameters, "workspaces": (partials,)})
            if candidate.parameters.get("wide_schedule") == "proj":
                params = dict(candidate.parameters)
                if params.get("planar_q4_0") and node.op == "math.block_scaled_matmul":
                    value_type = module.node_map[node.inputs[0]].type
                    cores = self.capability.vector_core_num
                    f16 = _ascend_f16_projection_parameters(
                        value_type, node.type, cores,
                    )
                    gates = [
                        user for user in module.nodes
                        if user.op == "nn.hc_pre_down_gate" and user.inputs[0] == node.id
                    ] if f16 else []
                    if f16 and not any(
                        gate.attrs["up_rank"] % f16["planar_q4_tile_n"] for gate in gates
                    ):
                        params.update(f16)
                        n = tensor_of(node.type).shape[1].fixed_value
                        k = tensor_of(value_type).shape[1].fixed_value
                        geometry = None if gates else ascend_inline_f16_projection_geometry(n, k, cores)
                        if geometry is not None:
                            tile, splits = geometry
                            params.update(
                                planar_q4_tile_n=tile, planar_q4_tile_k=32, planar_q4_inline_splits=splits,
                                planar_q4_loop_stages=1 if splits == 3 else 2,
                                ascend_enable_ubuf_saving=False,
                                workspaces=({
                                    "name": "partials", "type": tensor_type("float32", (n // tile, splits, tile)),
                                    "memory_space": "workspace", "alignment": 256, "lifetime": "invocation",
                                },),
                            )
                params["ascend_num_stages"] = params.get("planar_q4_loop_stages") or 2
                candidate = replace(candidate, parameters=params)
            if candidate.parameters.get("variant") == "warp_gemv":
                tile = candidate.parameters["tile_n"]
                width = tensor_of(node.type).shape[-1]
                if tile > 1 and (not width.is_fixed or width.fixed_value % tile):
                    continue
            if candidate.parameters.get("variant") == "router_topk":
                size = candidate.parameters["elements_per_program"]
                workspaces = (
                    {"name": "router_logits", "type": tensor_type("float32", (1, size))},
                    {"name": "router_flags", "type": tensor_type("int32", (size,)), "lifetime": "persistent_zeroed"},
                )
                candidate = replace(candidate, parameters={**candidate.parameters, "workspaces": workspaces})
            splits = candidate.parameters.get("routed_k_splits", 1)
            route_groups = candidate.parameters.get("routed_route_groups", 1)
            if splits * route_groups > 1:
                output = tensor_of(node.type)
                rows = output.shape[1].fixed_value
                if node.op == "nn.routed_bank_gate_up":
                    shape = (2, splits, output.shape[0].fixed_value, rows)
                else:
                    tile = candidate.parameters["tile_n"]
                    shape = (rows // tile, route_groups, tile)
                partials = {
                    "name": "routed_partials", "type": tensor_type("float32", shape),
                    "memory_space": "workspace", "alignment": 256, "lifetime": "invocation",
                }
                candidate = replace(candidate, parameters={**candidate.parameters, "workspaces": (partials,)})
            if candidate.parameters.get("planar_q4_0_split_k"):
                k = tensor_of(module.node_map[node.inputs[0]].type).shape[1].fixed_value
                n = tensor_of(node.type).shape[1].fixed_value
                tile = candidate.parameters["tile_n"]
                cores = self.capability.vector_core_num
                _, tail, splits = ascend_split_k_vocab_geometry(n, k, tile, cores)
                shapes = {"activation_coefficients": (k + k // 32,)}
                if tail:
                    shapes["tail_partials"] = (tail, splits, tile)
                requirements = tuple({
                    "name": name, "type": tensor_type("float32", shape), "memory_space": "workspace",
                    "alignment": 256, "lifetime": "invocation",
                } for name, shape in shapes.items())
                candidate = replace(candidate, parameters={
                    **candidate.parameters, "ascend_vector_cores": cores, "workspaces": requirements,
                })
            if node.op == "nn.gdn_recurrent_core" and candidate.parameters.get("gdn_split_v"):
                params = candidate.parameters
                heads = node.attrs["num_value_heads"]
                value_dim = node.attrs["value_head_dim"]
                shapes = {"split_core": (heads, 1 << (value_dim - 1).bit_length())}
                if params["gdn_prepare_heads"]:
                    key_dim = node.attrs["key_head_dim"]
                    shapes.update(head_gates=(2, heads),
                                  head_qk=(2, heads, 1 << (key_dim - 1).bit_length()))
                requirements = tuple({
                    "name": name, "type": tensor_type("float32", shape), "alignment": 256,
                    "memory_space": "workspace", "lifetime": "invocation",
                } for name, shape in shapes.items())
                candidate = replace(candidate, parameters={**params, "workspaces": requirements})
            result.append(candidate)
        return tuple(result)

    def plan_launch(self, module, kernel_nodes):
        return {"num_warps": 32}

    def plan_codegen_package(self, module, kernel_nodes, options):
        return sm90_codegen_package_plan(module, kernel_nodes, self.capability, options)

    def verify(self, module, *, target_name, target_backend, policy_version, target_options, implementation_model):
        _verify_ascend_module_states(module)
        if module.stage in {
            "selected_tir", "canonicalized_tir", "microkernel_candidates", "selected_microkernels",
            "packaged_tir", "memory_placed_tir", "allocated_tir", "scheduled_tir", "synchronized_tir", "bufferized_tir",
        }:
            expected = {
                "target_backend": target_backend, "target_machine": self.name,
                "target_machine_policy": self.policy_version,
            }
            mismatches = {
                name: (value, module.metadata.get(name)) for name, value in expected.items()
                if module.metadata.get(name) != value
            }
            if mismatches:
                raise IRVerificationError(
                    f"Ascend backend/machine identity differs from the active target: {mismatches}.",
                    stage=module.stage,
                )
        verify_sm90_module(
            module, self.capability, target_name=target_name, policy_version=policy_version,
            target_options=target_options, implementation_model=implementation_model,
        )
