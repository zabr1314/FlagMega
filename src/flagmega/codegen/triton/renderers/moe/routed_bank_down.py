# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind contiguous one-owner buffers to the routed down kernel."""

from math import prod

from flagmega.abi.formats.q4_0.routed_layout import routed_planar_tile_n
from flagmega.codegen.triton.renderers.moe.routed_bank_gate_up import _q4_wmma_call, routed_bank_schedule
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def routed_bank_down_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape

    if raw.get("variant") == "q4_wmma":
        return _q4_wmma_call(
            raw, ("value", "router_expert_ids", "down_weight", "router_expert_weights", "result"), gate_up=False
        )

    names = ("value", "router_expert_ids", "down_weight", "router_expert_weights", "result")
    buffers = tuple(_buffer(raw, "outputs" if name == "result" else "inputs", name) for name in names)
    shapes = tuple(_static_shape(buffer["abi"], "logical_shape") for buffer in buffers)
    semantic_attrs = raw.get("semantic_attrs", {})
    if shapes[1][0] != 1:
        raise CodegenError("Routed down requires single-row router_expert_ids.")
    if semantic_attrs.get("per_route", False):
        raise CodegenError("Routed down per_route output requires the q4_wmma variant.")
    tokens = int(semantic_attrs.get("tokens", 1))
    if raw.get("platform") != "amd" and (shapes[-1][0] != 1 or tokens != 1):
        raise CodegenError("Routed down requires single-token outputs on this target.")
    if (
        tokens < 1
        or shapes[-1][0] != tokens
        or shapes[1][1] % shapes[-1][0] != 0
        or shapes[0][0] != shapes[1][1]
        or shapes[3] != shapes[1]
        or shapes[-1][1] != shapes[2][1]
    ):
        raise CodegenError("Routed down operand shapes disagree.")
    parameters = raw["parameters"]
    cooperative = "task_mapping" not in parameters
    for name, shape, buffer in zip(names, shapes, buffers, strict=True):
        abi = buffer["abi"]
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        if (tuple(abi["local_capacity_shape"]) != shape or tuple(abi["scalar_storage_strides"]) != strides
                or abi["scalar_lane_count"] != 1 or (not cooperative and abi["owner_count"] != 1)
                or abi["memory_sharing_scope"] != "chip"):
            raise CodegenError(f"Routed down {name!r} requires contiguous chip storage with one owner.")
    mapping = parameters.get("task_mapping")
    bank_abi = buffers[2]["abi"]
    return {
        "pointers": [_pointer(buffer) for buffer in buffers],
        **routed_bank_schedule(raw, shapes[-1][1], shapes[0][1], shapes[1][1], buffers, gate_up=False),
        "hidden_size": shapes[0][1],
        "expert_rows": shapes[-1][1],
        "tile_n": parameters["tile_n"],
        "cooperative": cooperative,
        "exact_div": parameters.get("exact_div", False),
        "weight_cache": parameters.get("weight_cache", 0),
        "num_warps": parameters["compute_num_warps"],
        "pre_load": parameters.get("pre_load", False),
        "vector_source": buffers[0]["abi"]["alignment_bytes"] % 16 == 0,
        "vector_result": buffers[-1]["abi"]["alignment_bytes"] % 16 == 0,
        "bank_aligned": buffers[2]["abi"]["alignment_bytes"] % 8 == 0,
        "routes": shapes[1][1],
        "tokens": shapes[-1][0],
        "blk_blocks": parameters.get("blk_blocks"),
        "num_stages": parameters.get("num_stages", 1),
        "hoist_x": parameters.get("hoist_x", False),
        "planar_tile_n": routed_planar_tile_n(parameters, shapes[-1][1], shapes[0][1]),
        "grid_ctas": TaskLaunchRecipe.from_data(mapping).task_count if mapping else None,
        "bank_aligned_2b": bank_abi["alignment_bytes"] % 2 == bank_abi["pool_byte_offset"] % 2 == 0,
        "weight_encoding": raw.get("semantic_attrs", {}).get("weight_encoding", "IQ4_XS"),
    }
