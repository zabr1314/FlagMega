# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyTorch accelerator namespaces and stream interoperability."""

import importlib

from flagmega.errors import RuntimeContractError

ACCELERATOR_TYPES = {"cuda", "npu", "gcu"}


def device_namespace(torch, device):
    """Return the accelerator API, or None for a host device."""
    # torch.device("npu"/"gcu") requires the extension to register its device type.
    kind = getattr(device, "type", None)
    if kind is None:
        kind = "cuda" if device is None else str(device).partition(":")[0]
    if kind == "npu" and not hasattr(torch, "npu"):
        importlib.import_module("torch_npu")
    if kind == "gcu" and not hasattr(torch, "gcu"):
        importlib.import_module("torch_gcu")
    return getattr(torch, kind) if kind in ACCELERATOR_TYPES else None


def stream_pointer(stream):
    for name in ("cuda_stream", "npu_stream", "gcu_stream"):
        if hasattr(stream, name):
            return getattr(stream, name)
    return stream


def stream_handle(stream):
    return int(stream_pointer(stream))


def torch_stream(namespace, device, stream):
    """Resolve a prepared launch's raw stream handle for PyTorch event timing."""
    args = () if device is None else (device,)
    if stream is None:
        return namespace.current_stream(*args)
    if hasattr(stream, "record_event"):
        return stream
    pointer = stream_handle(stream)
    current = namespace.current_stream(*args)
    if stream_handle(current) == pointer:
        return current
    external = getattr(namespace, "ExternalStream", None)
    if external is not None:
        return external(pointer) if device is None else external(pointer, device=device)
    default = namespace.default_stream(*args)
    if stream_handle(default) == pointer:
        return default
    raise RuntimeContractError(
        "This PyTorch backend cannot wrap an external stream handle. "
        "Pass the PyTorch stream object or select it as the current stream."
    )


def device_graph_cls(torch, device):
    namespace = device_namespace(torch, device)
    kind = str(device).partition(":")[0]
    name = {"npu": "NPUGraph", "gcu": "GCUGraph"}.get(kind, "CUDAGraph")
    return getattr(namespace, name, None)


def device_graph_ctx(torch, device):
    return getattr(device_namespace(torch, device), "graph", None)


def make_event(torch, device, *, enable_timing=False):
    return device_namespace(torch, device).Event(enable_timing=enable_timing)


def synchronize_device(torch, device):
    namespace = device_namespace(torch, device)
    if namespace is not None:
        namespace.synchronize(device)


def is_capturing(torch, device):
    namespace = device_namespace(torch, device)
    check = getattr(namespace, "is_current_stream_capturing", None)
    if check is None:
        return False
    with namespace.device(device):
        return check()
