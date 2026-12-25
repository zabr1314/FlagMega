# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the direct-bank kernel's contiguous CHIP buffer contract."""

from math import prod

from flagmega.abi.formats.q4_0.routed_layout import (
    F16_CODE_BLOCK_BYTES,
    Q4_BLOCK_BYTES,
    routed_planar_tile_n,
)
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def routed_bank_schedule(raw, rows, width, routes, buffers, *, gate_up):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape

    parameters = raw["parameters"]
    splits = parameters.get("routed_k_splits")
    if splits is None:
        return {}
    groups = parameters.get("routed_route_groups", 1)
    fp16 = parameters.get("planar_q4_0_fp16_codes", False)
    weights = buffers[2:4] if gate_up else buffers[2:3]
    expected_bytes = width // 32 * (F16_CODE_BLOCK_BYTES if fp16 else Q4_BLOCK_BYTES)
    if any(_static_shape(weight["abi"], "logical_shape")[-2:] != (rows, expected_bytes) for weight in weights):
        raise CodegenError("Scheduled routed Q4_0 requires a matching packed weight layout.")
    plan = {
        "routed_k_splits": splits, "routed_route_groups": groups,
        "routed_fp16_codes": fp16, "routed_vector_cores": parameters["routed_vector_cores"],
    }
    partial_count = splits * groups
    if partial_count > 1:
        elements = rows * routes if gate_up else rows
        if gate_up:
            shape = (2, splits, routes, rows)
            cores = parameters["routed_vector_cores"]
            extent = (elements + cores - 1) // cores
            tile = max(32, 1 << (extent - 1).bit_length())
        else:
            tile = parameters["tile_n"]
            shape = (rows // tile, groups, tile)
        workspace = _buffer(raw, "workspaces", "routed_partials")
        abi = workspace["abi"]
        if (_static_shape(abi, "logical_shape") != shape or abi["scalar_dtype"] != "float32"
                or abi["owner_count"] != 1 or abi["memory_sharing_scope"] != "chip"):
            raise CodegenError("Scheduled routed Q4_0 requires a single CHIP partial workspace.")
        plan.update(
            routed_partials=_pointer(workspace), routed_reduce_tile=tile, routed_reduce_elements=elements,
            routed_partial_count=partial_count, routed_phase="partials",
        )
    return plan


def _q4_wmma_call(raw, names, *, gate_up):
    """Prefill routes: dense one-owner rows, an [experts, rows, bytes] bank, one result row per route."""
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape
    from flagmega.ir.ops.nn.moe.group_routes import group_layout

    buffers = tuple(_buffer(raw, "outputs" if name == "result" else "inputs", name) for name in names)
    shapes = tuple(_static_shape(buffer["abi"], "logical_shape") for buffer in buffers)
    for name, shape, buffer in zip(names, shapes, buffers, strict=True):
        abi = buffer["abi"]
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        if (tuple(abi["local_capacity_shape"]) != shape or tuple(abi["scalar_storage_strides"]) != strides
                or abi["scalar_lane_count"] != 1 or abi["owner_count"] != 1):
            raise CodegenError(f"Routed WMMA {name!r} requires contiguous storage with one owner.")
    routes, width = shapes[-1][0], shapes[0][1]
    experts, rows = shapes[2][0], shapes[2][1]
    tokens = int(raw.get("semantic_attrs", {}).get("tokens", 1))
    parameters, group = raw["parameters"], int(raw.get("semantic_attrs", {}).get("group_rows", 0))
    if group not in (64, 128):
        raise CodegenError("Routed WMMA needs grouped routes.")
    table, order, length, tiles = group_layout(routes, experts, group)
    result_dtypes = ("float32",) if gate_up else ("float32", "float16")
    if (shapes[-1] != (routes, rows) or shapes[1] != (1, length) or width % 64 or rows % 128
            or buffers[-1]["abi"]["scalar_dtype"] not in result_dtypes
            or (not gate_up and buffers[0]["abi"]["scalar_dtype"] != "float32")):
        raise CodegenError(
            "Routed WMMA needs one result row per route (FP32, or FP16 for down) and whole 128-column tiles."
        )
    splits = parameters.get("column_splits", 1)
    return {
        "pointers": [_pointer(buffer) for buffer in buffers],
        "hidden_size": width, "expert_rows": rows, "routes": routes, "experts": experts,
        "routes_per_token": routes // tokens,
        "group_rows": group, "tile_table": table, "route_order": order,
        "column_splits": splits,
        "activation_quantization": raw.get("semantic_attrs", {}).get("activation_quantization"),
        "wmma_tasks": tiles * (rows // parameters["tile_n"] if gate_up else splits),
        "cpp_task_mapping": "independent-cta",
    }


def routed_bank_gate_up_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape

    if raw.get("variant") == "q4_wmma":
        return _q4_wmma_call(raw, ("value", "router_expert_ids", "gate_weight", "up_weight", "result"), gate_up=True)

    names = ("value", "router_expert_ids", "gate_weight", "up_weight", "result")
    buffers = tuple(_buffer(raw, "outputs" if name == "result" else "inputs", name) for name in names)
    shapes = tuple(_static_shape(buffer["abi"], "logical_shape") for buffer in buffers)
    if shapes[1][0] != 1:
        raise CodegenError("Routed gate/up requires single-row router_expert_ids.")
    tokens = int(raw.get("semantic_attrs", {}).get("tokens", 1))
    if raw.get("platform") != "amd" and (shapes[0][0] != 1 or tokens != 1):
        raise CodegenError("Routed gate/up requires single-token activations on this target.")
    if (
        tokens < 1
        or shapes[0][0] != tokens
        or shapes[1][1] % shapes[0][0] != 0
        or shapes[-1] != (shapes[1][1], shapes[2][1])
        or shapes[2] != shapes[3]
    ):
        raise CodegenError("Routed gate/up operand shapes disagree.")
    parameters = raw["parameters"]
    cooperative = "task_mapping" not in parameters
    for name, shape, buffer in zip(names, shapes, buffers, strict=True):
        abi = buffer["abi"]
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        if (tuple(abi["local_capacity_shape"]) != shape or tuple(abi["scalar_storage_strides"]) != strides
                or abi["scalar_lane_count"] != 1 or (not cooperative and abi["owner_count"] != 1)
                or abi["memory_sharing_scope"] != "chip"):
            raise CodegenError(f"Routed gate/up {name!r} requires contiguous chip storage with one owner.")
    value_abi = buffers[0]["abi"]
    mapping = parameters.get("task_mapping")
    return {
        "pointers": [_pointer(buffer) for buffer in buffers],
        **routed_bank_schedule(raw, shapes[-1][1], shapes[0][1], shapes[1][1], buffers, gate_up=True),
        "hidden_size": shapes[0][1],
        "expert_rows": shapes[-1][1],
        "tile_n": parameters["tile_n"],
        "cooperative": cooperative,
        "compute_num_warps": parameters["compute_num_warps"],
        "pair_unroll": parameters.get("pair_unroll"),
        "prefetch": parameters.get("prefetch"),
        "v3": parameters.get("v3", False),
        "v4": parameters.get("v4", False),
        "fp32_simt": parameters.get("fp32_simt", False),
        "cache": parameters.get("cache", ""),
        "pre_load": parameters.get("pre_load", False),
        "pipeline": parameters.get("pipeline", False),
        "vector_source": (value_abi["alignment_bytes"] % 16 == 0
                          and value_abi["pool_byte_offset"] % 16 == 0),
        "gate_aligned": buffers[2]["abi"]["alignment_bytes"] % 8 == 0,
        "up_aligned": buffers[3]["abi"]["alignment_bytes"] % 8 == 0,
        "routes": shapes[1][1],
        "tokens": shapes[0][0],
        "blk_blocks": parameters.get("blk_blocks"),
        "num_stages": parameters.get("num_stages", 1),
        "hoist_x": parameters.get("hoist_x", False),
        "planar_tile_n": routed_planar_tile_n(parameters, shapes[-1][1], shapes[0][1]),
        "grid_ctas": TaskLaunchRecipe.from_data(mapping).task_count if mapping else None,
        "bank_aligned_2b": all(
            buffers[i]["abi"]["alignment_bytes"] % 2 == buffers[i]["abi"]["pool_byte_offset"] % 2 == 0
            for i in (2, 3)
        ),
        "weight_encoding": raw.get("semantic_attrs", {}).get("weight_encoding", "IQ4_XS"),
    }
