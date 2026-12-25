# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind one-owner ragged kernels to bufferized scalar storage."""

from flagmega.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _scalar_expression,
    _static_shape,
    _triton_dtype,
)
from flagmega.errors import CodegenError


def _input(raw, name, index=0):
    return _buffer(raw, "inputs", name, index)


def _output(raw, name="result"):
    return _buffer(raw, "outputs", name)


def _shape(buffer):
    return _static_shape(buffer["abi"], "local_capacity_shape")


def _dtype(buffer):
    return _triton_dtype(buffer["abi"]["scalar_dtype"])


def _axis(buffer, axis=0):
    return emit_active_extent(buffer["abi"], axis)


def _attention_offset(raw, buffer, token, head, dim):
    axes = {"seq": token, "head": head, "dim": dim}
    lanes = int(buffer["abi"].get("scalar_lane_count", 1))
    if lanes > 1:
        axes["dim"] = f"(({dim}) // {lanes})"
    coordinates = tuple(axes[axis] for axis in raw["semantic_attrs"]["layout"])
    lane = None if lanes == 1 else f"(({dim}) % {lanes})"
    return emit_local_scalar_offset(buffer["abi"], coordinates, lane_coordinate=lane)


def rotary_positions_call(raw):
    positions = _input(raw, "state")
    attrs = raw["semantic_attrs"]
    width = attrs["head_dim"]
    cache = raw["inputs"][2].get("buffers", ()) if len(raw["inputs"]) > 2 else ()
    table = _input(raw, "cache") if cache else None
    return {
        "positions": _pointer(positions),
        "cos": _pointer(_output(raw, "result_0")),
        "sin": _pointer(_output(raw, "result_1")),
        "width": width, "tile": _next_power_of_two(width),
        "theta": repr(attrs["theta"]), "scale": repr(attrs["attention_scaling"]),
        "accurate": attrs.get("math_mode") == "accurate",
        "frequencies": tuple(repr(value) for value in attrs.get("inverse_frequencies", ())),
        "table": _pointer(table) if table else None,
        "positions_in_table": _shape(table)[0] if table else None,
    }


def _paged_bindings(raw):
    cache, offsets, lengths, slots, pages = (_input(raw, "state", index) for index in range(5))
    blocks, layers, planes, block, heads, packed_width = _shape(cache)
    if cache["abi"]["scalar_dtype"] == "uint8":
        raise CodegenError("Ragged paged attention does not support int8_g64 KV cache.")
    if planes != 2:
        raise CodegenError("Ragged paged attention requires a two-plane KV cache.")
    width = packed_width * int(cache["abi"]["scalar_lane_count"])
    return {
        "cache": _pointer(cache), "offsets": _pointer(offsets), "lengths": _pointer(lengths),
        "slots": _pointer(slots), "pages": _pointer(pages),
        "blocks": blocks, "layers": layers, "block": block, "heads": heads, "width": width,
        "page_width": _shape(pages)[1], "sequences": _axis(lengths),
        "layer": _scalar_expression(_input(raw, "layer_id")),
    }


def ragged_kv_update_call(raw):
    result = _paged_bindings(raw)
    slots = _input(raw, "slots")
    attrs = raw["semantic_attrs"]
    width, heads = result["width"], result["heads"]
    pair = raw["semantic_op"] == "nn.update_paged_attention_kv_cache_pair"
    return {
        **result, "chunk": _pointer(slots), "tile": min(256, _next_power_of_two(width * heads)),
        "key": pair or attrs["cache_kind"] == "key", "value": pair or attrs["cache_kind"] == "value",
        "key_offset": _attention_offset(raw, slots, "token", "head", "dim"),
        "value_offset": _attention_offset(
            raw, slots, "token", "head", "dim" if not pair or attrs.get("shared_kv") else f"(dim + {width})"),
    }


def ragged_paged_attention_call(raw):
    result = _paged_bindings(raw)
    query = _input(raw, "q")
    output = _output(raw)
    attrs = raw["semantic_attrs"]
    heads = _shape(query)[attrs["layout"].index("head")]
    online = attrs.get("probability_rounding") == "online_bf16"
    block_size = attrs["softmax_block_size"] if online else 32
    return {
        **result, "query": _pointer(query), "output": _pointer(output), "query_heads": heads,
        "tile_d": _next_power_of_two(result["width"]), "tile_kv": _next_power_of_two(block_size),
        "online": online, "softmax_block": block_size, "reverse": attrs.get("softmax_traversal") == "reverse",
        "scale": repr(attrs["scale"]), "query_dtype": _dtype(query),
        "query_offset": _attention_offset(raw, query, "token", "head", "dim"),
        "output_offset": _attention_offset(raw, output, "token", "head", "dim"),
    }


