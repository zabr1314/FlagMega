# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Indexer."""

from __future__ import annotations

from ctypes import c_float
from math import (
    isfinite,
    log2,
)

from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _scalar_expression,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _chip_local_unique_writer_active,
    _tensor_output_writer_active,
)
from flagmega.errors import CodegenError


def _dsa_indexer_call(raw) -> dict[str, object]:
    q = _buffer(raw, "inputs", "q")
    key = _buffer(raw, "inputs", "key")
    gate = _buffer(raw, "inputs", "gate")
    weights = _buffer(raw, "inputs", "weights")
    state = tuple(_buffer(raw, "inputs", "state", index) for index in range(2))
    layer_id = _buffer(raw, "inputs", "layer_id")
    advance = _buffer(raw, "inputs", "advance_sequence")
    norm_weight = _buffer(raw, "inputs", "k_norm_weight")
    norm_bias = _buffer(raw, "inputs", "k_norm_bias")
    compress_ape = _buffer(raw, "inputs", "compress_ape")
    result = _buffer(raw, "outputs", "result")
    attrs = raw.get("semantic_attrs", {})
    q_shape = _static_shape(q["abi"], "logical_shape")
    key_shape = _static_shape(key["abi"], "logical_shape")
    state_shape = _static_shape(state[0]["abi"], "logical_shape")
    state_layer_ids = tuple(attrs.get("state_layer_ids", ()))
    if not state_layer_ids or len(state_layer_ids) != state_shape[0]:
        raise CodegenError(
            "DSA indexer codegen requires explicit state_layer_ids matching its cache; "
            "regenerate the imported IR with the state contract."
        )
    pool = int(attrs["index_kpool"])
    topk = int(attrs["index_topk"])
    output_width = topk + (pool - 1 if attrs.get("always_select_tail", False) else 0)
    output_tile = 1
    while output_tile < output_width:
        output_tile *= 2
    return {
        "q": _pointer(q),
        "key": _pointer(key),
        "gate": _pointer(gate),
        "weights": _pointer(weights),
        "state": _pointer(state[0]),
        "sequence_lengths": _pointer(state[1]),
        "layer_id": _scalar_expression(layer_id),
        "state_layer_ids": state_layer_ids,
        "advance_sequence": _scalar_expression(advance),
        "k_norm_weight": _pointer(norm_weight),
        "k_norm_bias": _pointer(norm_bias),
        "compress_ape": _pointer(compress_ape),
        "result": _pointer(result),
        "q_width": q_shape[-1],
        "index_dim": key_shape[-1],
        "index_heads": int(attrs["index_n_heads"]),
        "index_topk": topk,
        "pool": pool,
        "output_width": output_width,
        "output_tile": output_tile,
        "state_layers": state_shape[0],
        "state_capacity": state_shape[1],
        "state_tile": 1 << (state_shape[1] - 1).bit_length(),
        "pool_tile": 1 << (max(1, (state_shape[1] + pool - 1) // pool) - 1).bit_length(),
        "state_width": state_shape[2],
        "q_stride": int(q["abi"]["scalar_storage_strides"][-1]),
        "key_stride": int(key["abi"]["scalar_storage_strides"][-1]),
        "gate_stride": int(gate["abi"]["scalar_storage_strides"][-1]),
        "weights_stride": int(weights["abi"]["scalar_storage_strides"][-1]),
        "state_layer_stride": int(state[0]["abi"]["scalar_storage_strides"][0]),
        "state_token_stride": int(state[0]["abi"]["scalar_storage_strides"][1]),
        "state_value_stride": int(state[0]["abi"]["scalar_storage_strides"][2]),
        "ape_row_stride": int(compress_ape["abi"]["scalar_storage_strides"][0]),
        "ape_dim_stride": int(compress_ape["abi"]["scalar_storage_strides"][1]),
        "norm_stride": int(norm_weight["abi"]["scalar_storage_strides"][-1]),
        "writer_active": _chip_local_unique_writer_active(q["abi"]),
        "value_type": _triton_dtype(str(key["abi"]["scalar_dtype"])),
        "epsilon": repr(float(attrs["epsilon"])),
        "scale": repr(float(key_shape[-1] ** -0.5)),
    }


def _qsa_indexer_call(raw) -> dict[str, object]:
    query = _buffer(raw, "inputs", "query")
    state = tuple(_buffer(raw, "inputs", "state", i) for i in range(5))
    norm = _buffer(raw, "inputs", "key_norm")
    layer = _buffer(raw, "inputs", "layer_id")
    result = _buffer(raw, "outputs", "result")
    attrs = raw["semantic_attrs"]
    tokens, heads, dim = _static_shape(query["abi"], "logical_shape")
    strides = tuple(int(x) for x in state[0]["abi"]["scalar_storage_strides"])
    pages, _, cache_planes, storage_rows, _, _ = _static_shape(state[0]["abi"], "logical_shape")
    for value in (query, norm, result):
        abi = value["abi"]
        if _static_shape(abi, "logical_shape") != _static_shape(abi, "local_capacity_shape"):
            raise CodegenError("QSA index selection requires complete owner-local tensors.")
    prefill = raw["variant"] in ("sm120_prefill", "bi_v150_prefill")
    is_amd = raw.get("platform") == "amd"
    if tokens != 1 and not prefill and not is_amd:
        raise CodegenError("QSA index selection currently lowers single-token decode queries only.")
    if int(attrs.get("query_block", 1)) != 1 and not is_amd:
        raise CodegenError("QSA shared query_block > 1 is currently supported on AMD C++ codegen only.")
    ratio = int(attrs["compress_ratio"])
    pooled_index = cache_planes == 1
    page_size = (storage_rows - ratio) * ratio if pooled_index else storage_rows
    budget = int(attrs["token_budget"])
    width = budget + ratio - 1
    score_tile = int(raw["parameters"]["groups_per_tile"])
    ascend = raw.get("platform") == "ascend"
    if ascend:
        if pooled_index:
            raise CodegenError("Ascend QSA indexer does not support pooled KV cache.")
        if state[0]["abi"]["scalar_dtype"] == "uint8":
            raise CodegenError("Ascend QSA indexer does not support int8_g64 KV cache.")
    rotary_half = int(attrs["rotary_dim"]) // 2
    theta = float(attrs["theta"])
    log2_theta = log2(theta)
    frequencies = []
    if ascend and raw["variant"] == "decode_phased":
        # Apply the same FP32 rounding as the semantic op before multiplying
        # by position. Computing exp2 in the kernel can shift rank near a tie.
        for lane in range(rotary_half):
            exponent = -lane / rotary_half
            value = c_float(theta ** exponent).value if log2_theta * exponent < 128 else float("inf")
            frequencies.append(repr(value) if isfinite(value) else 'float("inf")')
    if ascend:
        # Both the key pool and the head score contraction use FP32 scratch.
        group_bytes = _next_power_of_two(max(ratio, heads)) * _next_power_of_two(dim) * 8
        ub_groups = max(1, (128 << 10) // group_bytes)
        score_tile = min(score_tile, 1 << (ub_groups.bit_length() - 1))
    groups = pages * page_size // ratio
    can_rank = groups * ratio > budget
    rank_keys = None
    if can_rank:
        rank = _buffer(raw, "workspaces", "rank_keys")
        if raw.get("platform") == "ascend":
            key_type = "int32" if raw["variant"] == "decode_phased" else "float32"
            rank = {**rank, "abi": {**rank["abi"], "scalar_dtype": key_type,
                                    "scalar_itemsize": 4, "address_cast": False}}
        rank_keys = _pointer(rank)
    score_tasks = int(raw["parameters"].get("score_tasks", 1))
    index_order = attrs.get("selection_order", "score") == "index"
    phased = raw["variant"] == "decode_phased"
    rank_tile = min(8192, _next_power_of_two(max(1, groups)))
    merge_group_tile = 32
    parallel_rank_tile = min(rank_tile, 1024)
    parallel_merge = (
        ascend and phased and index_order and can_rank
        and merge_group_tile <= parallel_rank_tile <= score_tasks * merge_group_tile
        and budget // ratio < parallel_rank_tile
        and ratio == _next_power_of_two(ratio) and ratio <= 8
    )
    from flagmega.codegen.triton.layout.physical_access import emit_active_extent

    active_tokens = emit_active_extent(query["abi"], 0) if prefill else "1"
    pooled_strip = min(tokens, 512) if (pooled_index and prefill) else 1
    pooled_strips = (tokens + pooled_strip - 1) // pooled_strip if (pooled_index and prefill) else 1
    warps = int(raw["parameters"].get("compute_num_warps", 4))
    return {
        "phased_qsa": phased and not parallel_merge,
        "pooled_index": pooled_index,
        "pooled_prefill": pooled_index and prefill,
        "pooled_decode": pooled_index and not prefill,
        "pooled_strip": pooled_strip,
        "pooled_strips": pooled_strips,
        "num_pages": pages,
        "active_tokens": active_tokens,
        "max_tokens": tokens,
        "query_stride": int(query["abi"]["scalar_storage_strides"][0]),
        "query_head_stride": int(query["abi"]["scalar_storage_strides"][1]),
        "output_stride": int(result["abi"]["scalar_storage_strides"][0]),
        "groups": groups,
        "parallel_merge": parallel_merge,
        **({
            "phased_whole_head": True,
            "phase_launches": (("score", score_tasks, warps), ("core", parallel_rank_tile // merge_group_tile, warps)),
            "parallel_rank_tile": parallel_rank_tile,
            "rank_count_bits": (parallel_rank_tile - 1).bit_length(),
            "merge_group_tile": merge_group_tile,
        } if parallel_merge else {}),
        "score_tasks": score_tasks,
        "query": _pointer(query), "cache": _pointer(state[0]), "position": _pointer(state[3]),
        "table": _pointer(state[4]), "layer": _scalar_expression(layer), "norm": _pointer(norm),
        "result": _pointer(result), "writer_active": _tensor_output_writer_active(result["abi"]),
        "page_size": page_size, "cache_strides": strides, "heads": heads, "dim": dim,
        # Query row r selects for the token at position + r.
        "tokens": tokens, "query_token_stride": int(query["abi"]["scalar_storage_strides"][0]),
        "result_token_stride": int(result["abi"]["scalar_storage_strides"][0]),
        "ratio": ratio, "budget": budget, "width": width, "can_rank": can_rank,
        # Present only for a shared selection, so the calls of per-row selection stay as they were.
        **({"query_block": int(attrs["query_block"])} if attrs.get("query_block", 1) != 1 else {}),
        "rank_keys": rank_keys,
        "qsa_index_order": index_order,
        "ascend_ordered_qsa": ascend and not index_order,
        "rank_tile": rank_tile,
        "score_tile": score_tile,
        "score_page_tile": (page_size % (score_tile * ratio) == 0
                            and ratio == _next_power_of_two(ratio)
                            and strides[-1] == int(state[0]["abi"].get("scalar_lane_count", 1))),
        "winner_tile": _next_power_of_two(budget // ratio),
        "group_tile": _next_power_of_two(max(1, groups)), "output_tile": _next_power_of_two(width),
        "slice_rotary": rotary_half == _next_power_of_two(rotary_half),
        "ratio_tile": _next_power_of_two(ratio), "head_tile": _next_power_of_two(heads),
        "dim_tile": _next_power_of_two(dim), "rotary_half": rotary_half,
        "theta": repr(theta), "log2_theta": repr(log2_theta), "frequencies": tuple(frequencies),
        "epsilon": repr(float(attrs["epsilon"])),
        "scale": repr(dim**-0.5),
    }
