# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from flagmega.codegen.triton.candidates.core import _default_proposal, _proposal
from flagmega.codegen.triton.renderers.residual.hyper_inject import (
    ascend_hyper_inject_tiles,
    resolve_ascend_hyper_inject_cores,
)
from flagmega.ir.types.dim_expr import dim_min
from flagmega.ir.types.distributed_inference import tensor_of


class HcPreCandidateProvider:
    _cofused = {
        "nn.hc_norm_down_gate": ("hc_pre_norm", "norm_down_gate"),
        "nn.hc_up_collapse": ("hc_pre_collapse", "up_collapse"),
    }
    op_names = frozenset({
        "nn.hc_pre_norm", "nn.hc_pre_down_gate", "nn.hc_pre_collapse", "nn.hc8_up_collapse",
        "nn.hc_up_collapse_rows", "nn.hc_inject_norm_rows", *_cofused,
    })

    @staticmethod
    def _propose_hc8_up_collapse(node, context):
        from flagmega.ir import ceil_div
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        if effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
            return None
        norm = tensor_of(context.module.node_map[node.inputs[0]].type)
        tokens = norm.shape[0]
        width = norm.shape[1].fixed_value // int(node.attrs["hc_count"])
        candidates = []
        for impl in context.implementations("hc_pre_collapse"):
            if impl.variant != "sm120_hc8_up_collapse":
                continue
            tile_m, tile_n = int(impl.parameters["tile_m"]), int(impl.parameters["tile_n"])
            recipe = TaskLaunchRecipe(ceil_div(tokens, tile_m) * ((width + tile_n - 1) // tile_n), 1, "ordinary")
            candidates.append(context.configure_implementation(
                impl, semantic_parameters={"task_mapping": recipe.to_data()},
            ))
        return _proposal(tuple(candidates)) if candidates else None

    def _propose_special_hc(self, node, context):
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        if node.op == "nn.hc8_up_collapse":
            return self._propose_hc8_up_collapse(node, context)
        if node.op in self._cofused:
            family, variant = self._cofused[node.op]
            cores = getattr(context.target.capability, "vector_core_num", 0)
            if cores != 48 or effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
                return None
            recipe = TaskLaunchRecipe(cores, 1, "ordinary")
            candidates = tuple(
                context.configure_implementation(impl, semantic_parameters={"task_mapping": recipe.to_data()})
                for impl in context.implementations(family)
                if impl.variant == variant
            )
            return _proposal(candidates) if candidates else None
        if node.op == "nn.hc_inject_norm_rows":
            if effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
                return None
            rows, count = (dim.fixed_value for dim in tensor_of(node.type.fields[-1]).shape)
            candidates = tuple(
                context.configure_implementation(impl, semantic_parameters={
                    "task_mapping": TaskLaunchRecipe(rows * count, 1, "ordinary").to_data()})
                for impl in context.implementations("hc_pre_norm") if impl.variant == "inject_norm_rows")
            return _proposal(candidates) if candidates else None
        if node.op == "nn.hc_up_collapse_rows":
            if effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic():
                return None
            rows, width = (dim.fixed_value for dim in tensor_of(node.type).shape)
            candidates = tuple(
                context.configure_implementation(impl, semantic_parameters={
                    "task_mapping": TaskLaunchRecipe(
                        -(-rows // impl.parameters["tile_m"]) * (width // impl.parameters["tile_n"]),
                        1,
                        "ordinary",
                    ).to_data(),
                })
                for impl in context.implementations("hc_pre_collapse") if impl.variant == "q4_wmma")
            return _proposal(candidates) if candidates else None
        return False

    def propose(self, node, context):
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        special = self._propose_special_hc(node, context)
        if special is not False:
            return special

        tokens = None
        gate_rows = None
        if effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic():
            from math import prod

            streams = tensor_of(context.module.node_map[node.inputs[0]].type)
            rows, *features = streams.shape
            if node.op != "nn.hc_pre_down_gate":
                tokens = rows
                count = int(node.attrs["hc_count"])
                width = prod(axis.fixed_value for axis in features) // count
            elif getattr(context.target, "codegen_platform", None) == "amd" and rows.is_fixed:
                gate_rows = rows.fixed_value
            elif rows.minimum is not None and rows.minimum >= 2:
                tokens = rows

        candidates = []
        skip_variants = ("norm_down_gate", "up_collapse", "sm120_hc8_up_collapse", "q4_wmma", "inject_norm_rows")
        for impl in context.implementations(node.op.removeprefix("nn.")):
            if impl.variant in skip_variants:
                continue
            semantic = {}
            if tokens is not None and tokens.maximum is not None:
                tile = int(impl.parameters["elements_per_program"])
                if node.op == "nn.hc_pre_norm":
                    tasks_per_token = count
                elif node.op == "nn.hc_pre_collapse":
                    tasks_per_token = (width + tile - 1) // tile
                else:
                    tasks_per_token = 1
                tasks = tokens * tasks_per_token
                if impl.contract.get("cap_vector_tasks"):
                    # AIVs own disjoint hidden tiles and can stride over extra rows.
                    tasks = dim_min(tasks, context.target.capability.vector_core_num)
                recipe = TaskLaunchRecipe(tasks, 1, "ordinary")
                semantic["task_mapping"] = recipe.to_data()
            elif gate_rows is not None:
                semantic["task_mapping"] = TaskLaunchRecipe(gate_rows, 1, "ordinary").to_data()
            elif impl.contract.get("cap_vector_tasks"):
                continue
            candidates.append(context.configure_implementation(impl, semantic_parameters=semantic))
        if (node.op == "nn.hc_pre_collapse" and tokens is not None
                and tokens.minimum is not None and tokens.minimum >= 2
                and getattr(context.target, "codegen_architecture", None) == "sm120"):
            preferred = "tir.hc_pre_collapse.local_t1024"
            if any(candidate.id == preferred for candidate in candidates):
                return _proposal(tuple(candidates), preferred)
        return _default_proposal(context, node, node.op.removeprefix("nn."), tuple(candidates))


class HyperInjectCandidateProvider:
    op_names = frozenset({"nn.hyper_inject", "nn.hc_inject_routed_rows"})

    def propose(self, node, context):
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        mesh = effective_execution_mesh(context.module, node)
        operands = tuple(context.module.node_map[name].type for name in node.inputs)
        if node.op == "nn.hc_inject_routed_rows":
            if mesh != ExecutionMesh.dynamic():
                return None
            recipe = TaskLaunchRecipe(tensor_of(operands[0]).shape[0].fixed_value, 1, "ordinary")
            return _default_proposal(context, node, "hyper_inject", tuple(
                context.configure_implementation(impl, semantic_parameters={"task_mapping": recipe.to_data()})
                for impl in context.implementations("hyper_inject") if impl.variant == "routed_rows"))
        rows, width = tensor_of(operands[0]).shape
        if (mesh == ExecutionMesh.dynamic() and rows.is_fixed
                and getattr(context.target, "codegen_platform", None) == "amd"):
            recipe = TaskLaunchRecipe(rows.fixed_value, 1, "ordinary")
            return _default_proposal(context, node, "hyper_inject", tuple(
                context.configure_implementation(impl, semantic_parameters={"task_mapping": recipe.to_data()})
                for impl in context.implementations("hyper_inject") if impl.variant == "local"))
        candidates = []
        batched = (mesh == ExecutionMesh.dynamic() and rows.minimum is not None and rows.minimum >= 2
                   and rows.maximum is not None and width.is_fixed)
        preferred = None
        for impl in context.implementations("hyper_inject"):
            if impl.variant in ("routed_rows", "gate_dot"):
                continue
            if impl.contract.get("batched_streams"):
                if not batched:
                    continue
                preferred = impl.id
            if impl.variant == "local" and batched:
                from math import prod

                stream = tensor_of(operands[0])
                tile = impl.parameters["elements_per_program"]
                lanes = prod(getattr(stream.dtype, "lanes", ()))
                tiles_per_row = (width.fixed_value * lanes + tile - 1) // tile
                recipe = TaskLaunchRecipe(rows * tiles_per_row, 1, "ordinary")
                candidates.append(context.configure_implementation(
                    impl, semantic_parameters={"task_mapping": recipe.to_data()},
                ))
            elif impl.variant == "ascend_tiles":
                cap = getattr(getattr(context.target, "capability", None), "vector_core_num", None)
                cores = resolve_ascend_hyper_inject_cores(impl.parameters, cap)
                if (
                    mesh is not None and mesh.fixed_size == 1 and mesh.mapping == "row_major"
                    and cores > 1
                    and ascend_hyper_inject_tiles(operands, impl.parameters["elements_per_program"], cores) > 1
                ):
                    semantic = {} if "vector_cores" in impl.parameters else {"vector_cores": cores}
                    candidates.append(context.configure_implementation(impl, semantic_parameters=semantic))
            else:
                candidates.append(context.configure_implementation(impl))
        if preferred is not None:
            return _proposal(tuple(candidates), preferred)
        return _default_proposal(context, node, "hyper_inject", tuple(candidates))
