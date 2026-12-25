# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rope."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
)
from flagmega.codegen.triton.renderers.attention.dsa import (
    _head_window_pointer as _head_window_pointer,
)
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _contiguous_vector_strides,
    _logical_dimensions,
    _next_power_of_two,
    _pointer,
    _scalar_local_domain,
    _scalar_logical_axis_extent,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _owner_local_operand_offset,
    _tensor_output_writer_active,
)
from flagmega.errors import CodegenError


def _rotary_embedding_call(raw) -> dict[str, object]:
    state = tuple(
        _buffer(raw, "inputs", "state", index) for index in range(5)
    )
    cosine = _buffer(raw, "outputs", "result_0")
    sine = _buffer(raw, "outputs", "result_1")
    cosine_abi = cosine["abi"]
    domain = _scalar_local_domain(cosine_abi, "rotary_offsets")
    lanes = int(cosine_abi.get("scalar_lane_count", 1))
    dimension = domain["logical_coordinates"][-1]
    if lanes != 1:
        dimension = f"(({dimension}) * {lanes} + ({domain['lane_coordinate']}))"
    attrs = raw.get("semantic_attrs", {})
    cache_shape = _static_shape(state[0]["abi"], "logical_shape")
    frequencies = tuple(float(value) for value in attrs.get("inverse_frequencies", ()))
    # Paged positions are bounded by the typed cache capacity. NVIDIA's
    # accurate finite-angle reduction therefore needs no Payne-Hanek array.
    bounded_accurate = (bool(raw["parameters"].get("bounded_accurate_trig", False))
                        and attrs.get("math_mode") == "accurate" and bool(frequencies)
                        and len(cache_shape) == 6
                        and cache_shape[0] * cache_shape[3] * max(frequencies) < 105615.0)
    cache_parameters = tuple(p for p in raw.get("inputs", ())
                             if isinstance(p, Mapping) and p.get("formal") == "cache")
    cache_bindings = () if not cache_parameters else tuple(cache_parameters[0].get("buffers", ()))
    cache_table = _buffer(raw, "inputs", "cache", 0) if cache_bindings else None
    cache_offsets = ()
    if cache_table is not None:
        abi = cache_table["abi"]
        cache_lanes = int(abi.get("scalar_lane_count", 1))
        cache_dimension = dimension if cache_lanes == 1 else f"(({dimension}) // {cache_lanes})"
        cache_lane = None if cache_lanes == 1 else f"(({dimension}) % {cache_lanes})"
        position = f"(rotary_base_position + ({domain['logical_coordinates'][0]}))"
        cache_offsets = tuple(_owner_local_operand_offset(abi, (position, str(index), cache_dimension), cache_lane)
                              for index in range(2))
    return {
        "sequence_lengths": _pointer(state[2]),
        "bounded_accurate": bounded_accurate,
        "cache_table": None if cache_table is None else _pointer(cache_table),
        "cache_offsets": cache_offsets,
        "cosine": _pointer(cosine),
        "sine": _pointer(sine),
        "cosine_writer_active": _tensor_output_writer_active(cosine_abi),
        "sine_writer_active": _tensor_output_writer_active(sine["abi"]),
        "local_capacity": domain["capacity"],
        **({"active_elements": _active_prefix_size(cosine_abi, None, scale=lanes)}
           if cosine_abi.get("active_shape_data") else {}),
        "active": domain["active"],
        "local_coordinates": domain["local_coordinates"],
        "logical_coordinates": domain["logical_coordinates"],
        "dimension_coordinate": dimension,
        "cosine_offset": emit_local_scalar_offset(
            cosine_abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
        ),
        "sine_offset": _access_in_result_domain(
            sine["abi"], cosine_abi, domain, lane_coordinate=domain["lane_coordinate"],
        ),
        "token_coordinate": domain["logical_coordinates"][0],
        "head_dim": int(attrs["head_dim"]),
        "theta": repr(float(attrs["theta"])),
        "attention_scaling": repr(float(attrs["attention_scaling"])),
        "math_mode": attrs.get("math_mode", "fast"),
        "inverse_frequencies": tuple(repr(float(value)) for value in attrs.get("inverse_frequencies", ())),
        "tile": _bounded_vector_tile(
            raw["parameters"]["elements_per_program"],
            domain["capacity"],
            name="rotary_embedding.elements_per_program",
        ),
    }


def _rope_call(raw) -> dict[str, object]:
    source = _buffer(raw, "inputs", "input")
    cosine = _buffer(raw, "inputs", "cos")
    sine = _buffer(raw, "inputs", "sin")
    result = _buffer(raw, "outputs", "result")
    result_abi = result["abi"]
    # VectorizedRoPE stores one or more VectorType lanes after the physical
    # tensor rank.  Iterate scalar payload coordinates so the same local-shard
    # renderer handles both nn.rope and ftt.vectorized_rope.
    domain = _scalar_local_domain(result_abi, "rope_offsets")
    shape = _logical_dimensions(result_abi)
    if len(shape) < 3:
        raise CodegenError("RoPE TIR requires [sequence, head, dimension].")
    local_coordinates = domain["local_coordinates"]
    logical_coordinates = domain["logical_coordinates"]
    result_lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_coordinate = domain.get("lane_coordinate")
    dimension = (
        logical_coordinates[-1]
        if result_lane_count == 1
        else (
            f"(({logical_coordinates[-1]}) * {result_lane_count} "
            f"+ ({lane_coordinate}))"
        )
    )
    head_dim = _scalar_logical_axis_extent(result_abi, -1)
    rotary_dim = raw.get("semantic_attrs", {}).get("rotary_dim")
    if rotary_dim is None:
        rotary_dim = head_dim
    partner_dimension = (
        f"tl.where(({dimension}) < {rotary_dim} // 2, "
        f"({dimension}) + {rotary_dim} // 2, "
        f"({dimension}) - {rotary_dim} // 2)"
    )

    def source_offset(scalar_dimension: str) -> str:
        abi = source["abi"]
        source_lane_count = int(abi.get("scalar_lane_count", 1))
        coordinates = list(logical_coordinates)
        source_lane = None
        if source_lane_count == 1:
            coordinates[-1] = scalar_dimension
        else:
            coordinates[-1] = f"(({scalar_dimension}) // {source_lane_count})"
            source_lane = f"(({scalar_dimension}) % {source_lane_count})"
        return _owner_local_operand_offset(abi, coordinates, source_lane)

    def table_offset(binding: Mapping[str, object]) -> str:
        abi = binding["abi"]
        table_shape = _logical_dimensions(abi)
        if len(table_shape) > len(shape):
            raise CodegenError("RoPE rotary table rank exceeds the result rank.")
        table_lane_count = int(abi.get("scalar_lane_count", 1))
        result_coordinates = (
            logical_coordinates
            if str(abi["coordinate_space"]) == "canonical_global"
            else local_coordinates
        )
        table_coordinates = result_coordinates
        if len(table_shape) == 2:
            table_coordinates = (result_coordinates[0], result_coordinates[-1])
        coordinates = [
            "0" if extent.is_fixed and extent.fixed_value == 1 else coordinate
            for extent, coordinate in zip(table_shape, table_coordinates, strict=True)
        ]
        table_lane = None
        if table_lane_count == 1:
            coordinates[-1] = dimension
        else:
            coordinates[-1] = f"(({dimension}) // {table_lane_count})"
            table_lane = f"(({dimension}) % {table_lane_count})"
        if str(abi["coordinate_space"]) == "canonical_global":
            return emit_global_scalar_offset(
                abi, coordinates, lane_coordinate=table_lane
            )
        return emit_local_scalar_offset(
            abi, coordinates, lane_coordinate=table_lane
        )

    return {
        "source": _pointer(source),
        "cosine": _pointer(cosine),
        "sine": _pointer(sine),
        "result": _pointer(result),
        "local_capacity": domain["capacity"],
        **({"active_elements": _active_prefix_size(result_abi, None, scale=result_lane_count)}
           if result_abi.get("active_shape_data") else {}),
        "active": domain["active"],
        "dimension": dimension,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "source_offset": source_offset(dimension),
        "input_type": _triton_dtype(str(source["abi"]["scalar_dtype"])),
        "partner_offset": source_offset(partner_dimension),
        "cosine_offset": table_offset(cosine),
        "sine_offset": table_offset(sine),
        "result_offset": emit_local_scalar_offset(
            result_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "tile": int(raw["parameters"]["elements_per_program"]),
    }


def _rms_norm_rope_call(raw) -> dict[str, object]:
    value, weight, cos, sin = (_buffer(raw, "inputs", name) for name in ("value", "weight", "cos", "sin"))
    bias = next((item["buffers"][0] for item in raw["inputs"] if item["formal"] == "bias"), None)
    result = _buffer(raw, "outputs", "result")
    attrs = raw["semantic_attrs"]

    shape = _static_shape(result["abi"], "logical_shape")
    dim = shape[-1] * int(result["abi"].get("scalar_lane_count", 1))
    value_pointer, value_strides = _head_window_pointer(value, attrs.get("value_window"))
    tasks = min(shape[-2], int(raw["parameters"].get("vector_cores", shape[-2])))
    rope_type = _triton_dtype(attrs.get("norm_dtype") or attrs.get("rope_input_dtype") or result["abi"]["scalar_dtype"])
    cos_shape = _static_shape(cos["abi"], "logical_shape")
    sin_shape = _static_shape(sin["abi"], "logical_shape")
    prefill = raw["variant"] in ("sm120_prefill", "bi_v150_prefill")
    return {
        "value": value_pointer,
        "tokens": emit_active_extent(result["abi"], 0),
        "cos_token_stride": _contiguous_vector_strides(cos)[0] if cos_shape[0] != 1 else 0,
        "sin_token_stride": _contiguous_vector_strides(sin)[0] if sin_shape[0] != 1 else 0,
        "weight": _pointer(weight),
        "cos": _pointer(cos),
        "sin": _pointer(sin),
        "bias": _pointer(bias) if bias else None,
        "result": _pointer(result),
        "whole_head_cta": not prefill,
        "num_heads": shape[-2],
        "head_dim": dim,
        "padded_head_dim": 1 << (dim - 1).bit_length(),
        **({} if prefill else {"task_partition": {
            "tasks_per_owner": tasks,
            "owner_extent": shape[-2] * dim,
            "task_extent": dim,
            "disjoint_writes": True,
        }}),
        "compact_table": cos_shape[-1] * int(cos["abi"]["scalar_lane_count"]) * 2 == (attrs.get("rotary_dim") or dim),
        "rotary_dim": attrs.get("rotary_dim") or dim,
        "tasks": tasks,
        "rope_type": rope_type,
        "value_type": _triton_dtype(value["abi"]["scalar_dtype"]),
        "result_type": _triton_dtype(result["abi"]["scalar_dtype"]),
        "slice_rotary": (attrs.get("rotary_dim") or dim) // 2
        == _next_power_of_two((attrs.get("rotary_dim") or dim) // 2),
        "value_strides": value_strides,
        "weight_stride": _contiguous_vector_strides(weight)[-1],
        "cos_head_stride": _contiguous_vector_strides(cos)[-2] if cos_shape[-2] > 1 else 0,
        "sin_head_stride": _contiguous_vector_strides(sin)[-2] if sin_shape[-2] > 1 else 0,
        "cos_dim_stride": _contiguous_vector_strides(cos)[-1], "sin_dim_stride": _contiguous_vector_strides(sin)[-1],
        "result_strides": _contiguous_vector_strides(result),
        "bias_stride": _contiguous_vector_strides(bias)[-1] if bias else 0,
        "epsilon": repr(attrs["epsilon"]), "weight_bias": repr(attrs.get("weight_bias", 0.0)),
        "input_round_dtype": _triton_dtype(attrs["input_round_dtype"]) if "input_round_dtype" in attrs else None,
        "round_before_scale": attrs.get("round_before_scale", False),
        "compute_profile": attrs.get("compute_profile", "default"),
    }
