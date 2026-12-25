# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Paged partial."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _local_domain,
    _parameter,
    _pointer,
    _scalar_expression,
    _static_shape,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _mesh_coordinate,
    _mesh_rank,
    _single_partial_hierarchy_axis,
)
from flagmega.errors import CodegenError
from flagmega.ir import type_from_data
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type

_COMPACT_CONTEXT_SHARD_LIMIT = 8


def _compact_context_shards(split_count: int) -> int:
    if _COMPACT_CONTEXT_SHARD_LIMIT is None:
        return split_count
    return min(split_count, _COMPACT_CONTEXT_SHARD_LIMIT)


def _paged_attention_partial_call(raw) -> dict[str, object]:
    query = _buffer(raw, "inputs", "q")
    state = tuple(
        _buffer(raw, "inputs", "state", index) for index in range(5)
    )
    layer_id = _buffer(raw, "inputs", "layer_id")
    state_type = _parameter(raw, "inputs", "state").get("type")
    ragged = state_type is not None and is_ragged_paged_type(type_from_data(state_type))
    partial_max = _buffer(raw, "outputs", "result_0")
    partial_sum = _buffer(raw, "outputs", "result_1")
    partial_accumulator = _buffer(raw, "outputs", "result_2")
    max_abi = partial_max["abi"]
    max_domain = _local_domain(max_abi, "attention_state_offsets")
    query_abi = query["abi"]
    cache_abi = state[0]["abi"]
    query_shape = _static_shape(query_abi, "logical_shape")
    cache_shape = _static_shape(cache_abi, "logical_shape")
    if cache_abi["scalar_dtype"] == "uint8":
        raise CodegenError("Paged-attention partial decode does not support int8_g64 KV cache.")
    if cache_shape[2] != 2:
        raise CodegenError("Paged-attention partial decode requires a two-plane KV cache.")
    attrs = raw.get("semantic_attrs", {})
    layout = tuple(str(value) for value in attrs["layout"])
    head_axis = layout.index("head")
    dim_axis = layout.index("dim")
    query_head_dim = query_shape[dim_axis] * int(
        query_abi.get("scalar_lane_count", 1)
    )
    cache_head_dim = cache_shape[-1] * int(
        cache_abi.get("scalar_lane_count", 1)
    )
    if query_head_dim != cache_head_dim:
        raise CodegenError(
            "Paged-attention query and KV-cache scalar head dimensions differ: "
            f"{query_head_dim} != {cache_head_dim}."
        )
    split_axis = int(attrs["split_hierarchy_axis"])
    partial_axis = _single_partial_hierarchy_axis(max_abi)
    if split_axis != partial_axis:
        raise CodegenError(
            "Paged-attention partial-state ABI disagrees with its split axis."
        )
    state_coordinates = list(max_domain["local_coordinates"])
    state_coordinates[layout.index("dim")] = "0"

    def head_pointer(binding: Mapping[str, object]) -> str:
        offset = emit_local_scalar_offset(
            binding["abi"], state_coordinates
        )
        return f"({_pointer(binding)} + ({offset}))"

    result = {
        # The local loop selects one head.  Pass pointers already rebased to
        # that head so the microkernel only iterates its scalar dimension.
        # This is required both for compact head shards and for partial-state
        # components containing more than one local head.
        "query": head_pointer(query),
        "query_token": max_domain["logical_coordinates"][layout.index("seq")],
        "query_dim_stride": int(query_abi["scalar_storage_strides"][dim_axis]),
        "query_lanes": int(query_abi.get("scalar_lane_count", 1)),
        "accumulator_dim_stride": int(partial_accumulator["abi"]["scalar_storage_strides"][dim_axis]),
        "kv_cache": _pointer(state[0]),
        "slot_mapping": _pointer(state[3]),
        **({"sequence_lengths": _pointer(state[2])} if ragged else {}),
        "block_table": _pointer(state[4]),
        "layer_id": _scalar_expression(layer_id),
        "partial_max": head_pointer(partial_max),
        "partial_sum": head_pointer(partial_sum),
        "partial_accumulator": head_pointer(partial_accumulator),
        # Physical block count: the kernel clamps block_table entries against
        # it, because the host driver refreshes only the leading columns per
        # step and a stale tail entry would otherwise address outside the
        # cache. The template referenced this field but the encoder never
        # provided it, so this kernel failed to render at all.
        "num_blocks": cache_shape[0],
        "num_layers": cache_shape[1],
        "num_query_heads": query_shape[head_axis],
        "num_kv_heads": cache_shape[-2],
        "head_dim": query_head_dim,
        "block_size": cache_shape[3],
        "scale": repr(float(attrs["scale"])),
        "token_tile": int(raw["parameters"].get("token_tile", 0)),
        "probability_rounding": attrs.get("probability_rounding", "normalized"),
        "softmax_block_size": attrs.get("softmax_block_size", 64),
        "softmax_traversal": attrs.get("softmax_traversal", "forward"),
        "context_shards": int(attrs["split_count"]),
        "local_capacity": max_domain["capacity"],
        "active": max_domain["active"],
        "context_shard": _mesh_coordinate(split_axis, _mesh_rank(max_abi)),
        "head": max_domain["logical_coordinates"][head_axis],
    }
    variant = str(raw.get("variant", ""))
    # Local-shard ABI covers every fixed-token-tile decode variant; the tile
    # value itself comes from the selected implementation parameters and only
    # has to be a valid Triton tile extent.
    if variant.startswith("decode_t") and variant[len("decode_t"):].isdecimal():
        return result
    if variant != "mma_tma_smem_pipeline":
        raise CodegenError(
            f"PagedAttentionPartial variant {variant!r} has no local-shard ABI."
        )

    parameters = raw.get("parameters", {})
    pipeline = raw.get("transfer_pipeline")
    workspaces = raw.get("shared_workspaces")
    if (
        not isinstance(parameters, Mapping)
        or not isinstance(pipeline, Mapping)
        or not isinstance(workspaces, (tuple, list))
        or len(workspaces) != 2
    ):
        raise CodegenError(
            "Paged-attention MMA requires a typed two-channel transfer pipeline."
        )
    block_m = int(parameters["block_m"])
    block_n = int(parameters["block_n"])
    block_k = int(parameters["block_k"])
    num_stages = int(parameters["num_stages"])
    consumer_warps = int(parameters["consumer_warps"])
    worker_width = int(parameters["worker_width"])
    query_lanes = tuple(int(value) for value in query_abi["scalar_lane_shape"])
    cache_lanes = tuple(int(value) for value in cache_abi["scalar_lane_shape"])
    local_query_shape = _static_shape(query_abi, "local_capacity_shape")
    local_query_heads = local_query_shape[head_axis]
    cache_strides = tuple(
        int(value) for value in cache_abi["scalar_storage_strides"]
    )
    if (
        block_m != 1
        or block_k != query_head_dim
        or block_n <= 0
        or cache_shape[3] % block_n
        or num_stages <= 0
        or consumer_warps != 8
        or worker_width != 32
        or query_lanes != (8,)
        or cache_lanes != (8,)
        or str(query_abi["scalar_dtype"]) != "bfloat16"
        or str(cache_abi["scalar_dtype"]) != "bfloat16"
        or local_query_shape[layout.index("seq")] != 1
        or local_query_heads < 1
        or len(cache_strides) != 6
    ):
        raise CodegenError(
            "Paged-attention MMA requires at least one owner-local BF16x8 "
            "decode head, a complete K dimension, eight consumer warps, and a "
            "page-aligned attention tile."
        )
    descriptor_shape = (
        cache_shape[0],
        cache_shape[1],
        cache_shape[3],
        cache_shape[4],
        cache_head_dim,
    )
    descriptor_strides = (
        cache_strides[0],
        cache_strides[1],
        cache_strides[3],
        cache_strides[4],
        1,
    )
    descriptor_block_shape = (1, 1, block_n, 1, cache_head_dim)
    expected_shared_shape = (
        num_stages,
        *descriptor_block_shape,
    )
    if tuple(tuple(value["shape"]) for value in workspaces) != (
        expected_shared_shape,
        expected_shared_shape,
    ):
        raise CodegenError(
            "Paged-attention MMA Shared K/V stages disagree with selected tiles."
        )
    cache_offset_bytes = (
        int(cache_abi["pool_byte_offset"])
        if str(cache_abi.get("storage")) in {"rdata", "workspace"}
        else 0
    )
    value_offset_bytes = (
        cache_offset_bytes
        + cache_strides[2] * int(cache_abi["scalar_itemsize"])
    )
    descriptor_source = str(state[0]["runtime_argument"])
    result.update({
        # A decode combine can probe one row only when the mode is uniform
        # across the complete query. Multi-token chunks use the standard ABI.
        "compact_context_shards": (
            _compact_context_shards(int(attrs["split_count"]))
            if query_shape[layout.index("seq")] == 1 else int(attrs["split_count"])
        ),
        "single_pass_max_tokens": block_n if query_shape[layout.index("seq")] == 1 else 0,
        "host_tensor_descriptor_requests": (
            {
                "parameter": "key_descriptor",
                "source": descriptor_source,
                "kind": "single",
                "offset_bytes": cache_offset_bytes,
                "dtype": str(cache_abi["scalar_dtype"]),
                "shape": descriptor_shape,
                "strides": descriptor_strides,
                "block_shape": descriptor_block_shape,
                "source_shape_axes": tuple(() for _ in descriptor_shape),
                "padding": "zero",
            },
            {
                "parameter": "value_descriptor",
                "source": descriptor_source,
                "kind": "single",
                "offset_bytes": value_offset_bytes,
                "dtype": str(cache_abi["scalar_dtype"]),
                "shape": descriptor_shape,
                "strides": descriptor_strides,
                "block_shape": descriptor_block_shape,
                "source_shape_axes": tuple(() for _ in descriptor_shape),
                "padding": "zero",
            },
        ),
        "key_descriptor": "key_descriptor",
        "value_descriptor": "value_descriptor",
        "descriptor_block_shape": descriptor_block_shape,
        "pipeline_contract": dict(pipeline),
        "shared_workspaces": tuple(workspaces),
        "pipeline_channel_field_names": {
            "key": ("key",),
            "value": ("value",),
        },
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "num_stages": num_stages,
        "q_head_group_size": query_shape[head_axis] // cache_shape[-2],
        "local_query_heads": local_query_heads,
        "query_head_stride": int(query_abi["scalar_storage_strides"][head_axis]),
        "consumer_warps": consumer_warps,
        "worker_width": worker_width,
        "producer_warps": int(parameters["producer_warps"]),
        "producer_registers": int(parameters["producer_registers"]),
    })
    if result["q_head_group_size"] <= 0 or query_shape[head_axis] % cache_shape[-2]:
        raise CodegenError(
            "Paged-attention MMA requires a whole number of query heads per "
            "KV head."
        )
    _verify_paged_attention_mma_head_rows(
        int(result["q_head_group_size"]),
        local_query_heads,
        head_axis,
        query_head_dim,
        {
            "partial_max": max_abi,
            "partial_sum": partial_sum["abi"],
            "partial_accumulator": partial_accumulator["abi"],
        },
    )
    return result


def _verify_paged_attention_mma_head_rows(
    q_head_group_size: int,
    local_query_heads: int,
    head_axis: int,
    query_head_dim: int,
    partial_state: Mapping[str, Mapping[str, object]],
) -> None:
    """Prove the MMA tile's owned head rows stay inside the owner's own span.

    The tile always carries ``q_head_group_size`` rows because ``m16n8k16``
    computes them whether or not they are owned; ``local_query_heads`` of them
    belong to this participant.  Publishing rows ``1..`` therefore depends on
    three facts that the tile shape does not imply, so each is checked against
    the bufferized partial-state ABI rather than assumed by the template:

    1. the owned rows are a whole sub-block of one GQA group, so a single KV
       stream feeds them and ``head // q_head_group_size`` is their one KV head;
    2. the partial-state head strides are exactly the ones the template
       publishes with -- ``1`` scalar for the statistics and ``head_dim`` for
       the accumulator -- so a row step lands on the next row of this owner's
       span and never in the next owner's;
    3. the owner's head-axis capacity is wholly active, because this template
       carries no per-row active predicate, only the owned-row mask.
    """

    if (
        local_query_heads > q_head_group_size
        or q_head_group_size % local_query_heads
    ):
        raise CodegenError(
            "Paged-attention MMA requires the owner-local query heads to be a "
            "whole sub-block of one KV group: "
            f"{local_query_heads} of {q_head_group_size}."
        )
    expected_head_strides = {
        "partial_max": 1,
        "partial_sum": 1,
        "partial_accumulator": query_head_dim,
    }
    for name, abi in partial_state.items():
        strides = tuple(int(value) for value in abi["scalar_storage_strides"])
        expected = expected_head_strides[name]
        if strides[head_axis] != expected:
            raise CodegenError(
                f"Paged-attention MMA publishes {name} head rows with stride "
                f"{expected}, but its owner-local ABI stride is "
                f"{strides[head_axis]}."
            )
        capacity = _static_shape(abi, "local_capacity_shape")[head_axis]
        if capacity < local_query_heads:
            raise CodegenError(
                f"Paged-attention MMA owns {local_query_heads} query heads but "
                f"{name} has room for {capacity}."
            )
        active = str(tuple(abi["active_shape_expressions"])[head_axis])
        if active != str(capacity):
            raise CodegenError(
                f"Paged-attention MMA has no per-row active predicate, so "
                f"{name} must be wholly active on its head axis; capacity "
                f"{capacity} against active extent {active!r}."
            )
