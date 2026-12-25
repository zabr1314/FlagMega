# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical buffer bindings for stream injection."""

from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, TensorType, VectorType, local_tensor_type


def resolve_ascend_hyper_inject_cores(parameters, capability_cores=None):
    """Resolve and clamp the Ascend AIV core count for HyperInject."""
    if capability_cores is not None and (type(capability_cores) is not int or capability_cores <= 0):
        raise CodegenError("Ascend HyperInject requires a positive integer vector_core_num.")
    raw_cores = parameters.get("vector_cores")
    if raw_cores is None:
        return capability_cores if capability_cores is not None else 48
    if type(raw_cores) is not int or raw_cores <= 0:
        raise CodegenError("Ascend HyperInject vector_cores must be a positive integer.")
    return min(raw_cores, capability_cores) if capability_cores is not None else raw_cores


def _ascend_hyper_inject_tile(tokens, gates, width, tile, vector_cores=48):
    # On c220, cover three AIVs with each pair of full tiles when that fills
    # the chip. Preserve the usual tile width for other work sizes.
    full_tiles = tokens * gates * (width // tile)
    if (
        type(vector_cores) is int
        and vector_cores > 0
        and vector_cores % 3 == 0
        and tile >= 32
        and width % (2 * tile) == 0
        and 3 * full_tiles == 2 * vector_cores
    ):
        return tile // 2
    return tile


def ascend_hyper_inject_tiles(operands, tile, vector_cores=48):
    tensors = tuple(local_tensor_type(t) if isinstance(t, DistributedType) else t for t in operands)
    if any(not isinstance(t, TensorType) or any(not d.is_fixed for d in t.shape) for t in tensors):
        return 0
    streams, value, injection = tensors
    tokens, width = (dim.fixed_value for dim in value.shape)
    width *= value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1
    packed = streams.shape[-1].fixed_value
    packed *= streams.dtype.lane_count if isinstance(streams.dtype, VectorType) else 1
    gates = injection.shape[-1].fixed_value
    if width < tile or width % tile or packed != gates * width:
        return 0
    return tokens * gates * (width // _ascend_hyper_inject_tile(tokens, gates, width, tile, vector_cores))


def _routed_rows_call(raw):
    """Whole dense rows of a prefill chunk; one ordinary CTA per token."""
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, dense_row_abi

    names = ("streams", "rows", "shared", "shared_gate", "injection")
    buffers = {**{name: _buffer(raw, "inputs", name) for name in names}, "result": _buffer(raw, "outputs", "result")}
    rows_dtype = buffers["rows"]["abi"]["scalar_dtype"]
    if rows_dtype not in {"float32", "float16"}:
        raise CodegenError("Injection of routed rows requires FP32 or FP16 route activations.")
    shapes = {
        name: dense_row_abi(item["abi"], rows_dtype if name == "rows" else "float32")
        for name, item in buffers.items()
    }
    tokens, packed = shapes["streams"]
    width, routes = packed // 4, shapes["rows"][0] // tokens
    if (width % 256 or not raw["parameters"].get("task_mapping")
            or shapes != {"streams": (tokens, 4 * width), "rows": (tokens * routes, width), "shared": (tokens, width),
                          "shared_gate": (tokens, 1), "injection": (tokens, 4), "result": (tokens, 4 * width)}):
        raise CodegenError("Injection of routed rows needs dense chunk rows.")
    return {**{name: _pointer(item) for name, item in buffers.items()}, "tokens": tokens, "width": width,
            "routes": routes, "cpp_task_mapping": "independent-cta"}


def hyper_inject_call(raw):
    from flagmega.codegen.triton.layout.physical_access import emit_active_extent
    from flagmega.codegen.triton.renderers.common import (
        _buffer,
        _logical_dimensions,
        _next_power_of_two,
        _pointer,
        _scalar_last_axis_domain,
        dense_token_abi,
    )
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    if raw["variant"] == "routed_rows":
        return _routed_rows_call(raw)

    streams, value, injection = (_buffer(raw, "inputs", name) for name in ("streams", "value", "injection"))
    result = _buffer(raw, "outputs", "result")
    result_abi = result["abi"]
    value_abi = value["abi"]
    tokens, gates = dense_token_abi(injection["abi"], "float32")
    value_rows, value_width = _logical_dimensions(value_abi)
    value_tokens = value_rows.fixed_value if value_rows.is_fixed else emit_active_extent(value_abi, 0)
    width = value_width.fixed_value
    width *= int(value_abi.get("scalar_lane_count", 1))
    source = _scalar_last_axis_domain(streams["abi"], "lane", owner="HyperInject streams", row_coordinate="token")
    output = _scalar_last_axis_domain(result_abi, "lane", owner="HyperInject output", row_coordinate="token")
    ascend = raw["variant"] == "ascend_tiles"
    value_lane = "(start + col)" if ascend else f"(global_lane % {width})"
    contribution = _scalar_last_axis_domain(value_abi, value_lane, owner="HyperInject value",
                                            row_coordinate="token")
    if (tokens != value_tokens or width != contribution["capacity"]
            or source["capacity"] != output["capacity"] or source["global_scalar"] != output["global_scalar"]):
        raise CodegenError("HyperInject must use one replicated value row and matching stream/output owners.")
    tile = min(_next_power_of_two(output["capacity"]), int(raw["parameters"]["elements_per_program"]))
    cap_cores = (raw.get("target_capability") or {}).get("vector_core_num")
    vector_cores = resolve_ascend_hyper_inject_cores(raw["parameters"], cap_cores) if ascend else 48
    ascend_tile = _ascend_hyper_inject_tile(tokens, gates, width, tile, vector_cores) if ascend else tile
    return {
        **{name: _pointer(binding) for name, binding in
           (("streams", streams), ("value", value), ("injection", injection), ("result", result))},
        "tokens": tokens, "gates": gates, "width": width, "local_width": output["capacity"],
        "tile": ascend_tile, "full_tile": tile,
        "batched_grid": raw["parameters"].get("task_mapping") is not None and not ascend and tokens != 1,
        "tiles_per_token": (output["capacity"] + tile - 1) // tile,
        "global_lane": output["global_scalar"], "active": output["active"],
        "stream_offset": source["offset"], "value_offset": contribution["offset"], "result_offset": output["offset"],
        "writer_active": _canonical_writer_active(result_abi),
        "round_output_bf16": raw["semantic_attrs"].get("round_output_bf16", False),
        # Only prefill calls carry the key: small-T manifests stay as they were.
        **({"cpp_task_mapping": "independent-cta"} if raw["parameters"].get("task_mapping") else {}),
    }
