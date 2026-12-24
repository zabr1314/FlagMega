# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tensor allocation, validation, and device lookup for generated packages."""

from __future__ import annotations

import os
from collections.abc import Mapping

from flagmega.errors import ArtifactError, IRSchemaError, RuntimeContractError
from flagmega.ir import DType, RefType, TensorType, VectorType, logical_type
from flagmega.ir.types import data_type_from_data
from flagmega.runtime.core.device_backend import ACCELERATOR_TYPES, device_namespace
from flagmega.runtime.hal import builtin_device_hal


def _torch():
    try:
        import torch
    except ImportError as error:
        raise RuntimeContractError("FlagMega generated runtime requires PyTorch tensor/storage APIs.") from error
    return torch


def _runtime_chip_index(chip_count: int) -> int:
    """Resolve the row-major chip index used by chip-local rdata segments."""

    if chip_count <= 1:
        return 0
    raw = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    try:
        chip = int(raw)
    except (TypeError, ValueError) as error:
        raise ArtifactError(f"Invalid distributed runtime chip index {raw!r}.") from error
    if chip < 0 or chip >= chip_count:
        raise ArtifactError(
            f"Distributed runtime chip index {chip} is outside rdata chip range [0, {chip_count})."
        )
    return chip


def _fixed_shape(value_type: TensorType, name: str) -> tuple[int, ...]:
    if not all(dimension.is_fixed for dimension in value_type.shape):
        raise ArtifactError(f"{name} requires a static shape.")
    return tuple(dimension.fixed_value for dimension in value_type.shape)


def _bind_ref_buffers(
    ref_type: RefType,
    buffers: tuple[str, ...],
    values_by_field: Mapping[str, object],
) -> dict[str, object]:
    fields = tuple(name for name, _ in ref_type.fields)
    if len(fields) != len(buffers):
        raise RuntimeContractError(
            f"RefType {ref_type.name!r} field/buffer arity differs."
        )
    try:
        return {
            buffer: values_by_field[field]
            for field, buffer in zip(fields, buffers, strict=True)
        }
    except KeyError as error:
        raise RuntimeContractError(
            f"Runtime state does not bind RefType field {error.args[0]!r}."
        ) from error


def _named_tensor_outputs(ir_module) -> dict[str, TensorType]:
    function = ir_module.function_map[ir_module.entry]
    result: dict[str, TensorType] = {}
    for value in function.outputs:
        value_type = ir_module.node_map[value].type
        if isinstance(value_type, RefType):
            continue
        logical = logical_type(value_type)
        if not isinstance(logical, TensorType):
            raise ArtifactError(
                f"Entry output {value!r} does not have a tensor runtime ABI."
            )
        result[value] = logical
    return result


def _single_tensor_output(ir_module) -> tuple[str, TensorType]:
    outputs = _named_tensor_outputs(ir_module)
    if len(outputs) != 1:
        raise ArtifactError(
            f"Layer runtime requires one tensor output, found {tuple(outputs)}."
        )
    return next(iter(outputs.items()))


def _output_by_dtype(
    outputs: Mapping[str, TensorType], dtype: DType
) -> tuple[str, TensorType]:
    matched = tuple(
        (name, value_type)
        for name, value_type in outputs.items()
        if value_type.dtype == dtype
    )
    if len(matched) != 1:
        raise ArtifactError(
            f"Entry requires one {dtype.value} output, found "
            f"{tuple(name for name, _ in matched)}."
        )
    return matched[0]


def _allocate_tensor(torch, value_type: TensorType, device: str, *, zero: bool = False):
    allocator = torch.zeros if zero else torch.empty
    return allocator(
        _runtime_tensor_shape(value_type, "Runtime output"),
        dtype=_torch_dtype(torch, value_type.dtype),
        device=device,
    )


def _validate_ir_tensor(
    name: str,
    value,
    value_type: TensorType,
    device: str,
) -> None:
    torch = _torch()
    shape = _runtime_tensor_shape(value_type, f"Runtime {name}")
    dtype = _torch_dtype(torch, value_type.dtype)
    if (
        not isinstance(value, torch.Tensor)
        or tuple(value.shape) != shape
        or value.dtype != dtype
    ):
        raise RuntimeContractError(
            f"{name} must have shape {shape} and dtype {dtype}."
        )
    if str(value.device) != device or not value.is_contiguous():
        raise RuntimeContractError(
            f"{name} must be contiguous and on {device}."
        )


def _runtime_tensor_shape(value_type: TensorType, name: str) -> tuple[int, ...]:
    shape = _fixed_shape(value_type, name)
    if isinstance(value_type.dtype, VectorType):
        shape += tuple(value_type.dtype.lanes)
    return shape


def _torch_dtype(torch, dtype):
    scalar = dtype.elem_type if isinstance(dtype, VectorType) else dtype
    try:
        return {
            DType.UINT8: torch.uint8,
            DType.BFLOAT16: torch.bfloat16,
            DType.FLOAT16: torch.float16,
            DType.FLOAT32: torch.float32,
            DType.INT32: torch.int32,
            DType.INT64: torch.int64,
            DType.FLOAT8_E4M3FN: torch.float8_e4m3fn,
        }[scalar]
    except KeyError as error:
        raise ArtifactError(f"Runtime cannot materialize dtype {scalar!r}.") from error


def _resolve_runtime_device(torch, device: str) -> str:
    if device in ACCELERATOR_TYPES:
        return f"{device}:{device_namespace(torch, device).current_device()}"
    return device


def _device_core_count(torch, device: str) -> int:
    properties = device_namespace(torch, device).get_device_properties(device)
    kind = str(device).partition(":")[0]
    # The launch recipe's capacity uses the target topology's Cube core count.
    if kind == "npu":
        return int(properties.cube_core_num)
    if kind == "gcu":
        # FlagMega models one GCU SIP as its "sm" unit; torch.gcu reports the
        # cluster count as multi_processor_count and SIPs per cluster as
        # max_threads_per_multi_processor.
        count = int(getattr(properties, "sip_count", 0) or 0)
        if count <= 0:
            count = int(properties.multi_processor_count) * int(
                getattr(properties, "max_threads_per_multi_processor", 1) or 1)
        return count
    return int(properties.multi_processor_count)


def _validate_artifact_device(torch, device: str, target: object) -> None:
    target = str(target or "")
    builtin_device_hal(target).validate_device(torch, device, target)


def _typed_byte_view(storage, offset: int, nbytes: int, dtype: object, shape: tuple[int, ...]):
    torch = _torch()
    try:
        data_type = data_type_from_data(dtype)
    except (IRSchemaError, TypeError, ValueError) as error:
        raise ArtifactError(f"Generated runtime cannot decode rdata/workspace dtype {dtype!r}.") from error
    scalar_type = data_type.elem_type if isinstance(data_type, VectorType) else data_type
    dtype_value = {
        "uint8": torch.uint8,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float8_e4m3fn": torch.float8_e4m3fn,
    }.get(scalar_type.value)
    if dtype_value is None:
        raise ArtifactError(f"Generated runtime cannot materialize rdata/workspace dtype {dtype!r}.")
    if offset < 0 or nbytes < 0 or offset + nbytes > storage.numel():
        raise ArtifactError(f"Typed byte view [{offset}, {offset + nbytes}) is outside its storage.")
    lanes = data_type.lanes if isinstance(data_type, VectorType) else ()
    view = storage.narrow(0, offset, nbytes).view(dtype_value).reshape((*shape, *lanes))
    if view.data_ptr() % 16:
        raise ArtifactError("Generated static buffer is not 16-byte aligned.")
    return view
