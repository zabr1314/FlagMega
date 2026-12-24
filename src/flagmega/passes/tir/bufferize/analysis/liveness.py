# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Analyze buffer uses, result lifetimes, and storage demands."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import (
    BufferDescriptor,
    MemorySharingScope,
)
from flagmega.ir.bufferization.leaves import buffer_leaves
from flagmega.ir.core.model import DistributedType, IRModule, IRType, RefType, TensorType, TupleType, logical_type
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import SBPSplit, is_fully_sharded_across_placement
from flagmega.passes.tir.bufferize.analysis.graph import function_nodes


class BufferLiveness:
    def _output_leaf_ids(self, function, get_items):
        result = set()

        def add_value(value_id):
            node = self.module.node_map[value_id]
            if node.op == "builtin.tuple":
                for input_id in node.inputs:
                    add_value(input_id)
                return
            if value_id in get_items:
                source, index = get_items[value_id]
                source_node = self.module.node_map[source]
                if source_node.op == "builtin.tuple":
                    add_value(source_node.inputs[index])
                    return
                result.update(value[0] for value in _leaf_types(
                    f"{source}.{index}", logical_type(source_node.type).fields[index]
                ))
                return
            result.update(value[0] for value in _leaf_types(value_id, node.type))
            if node.op == "tir.buffer_view" and node.type == self.module.node_map[node.inputs[0]].type:
                # A complete, type-preserving view has the same external
                # storage contract as its producer. Constrain that allocation
                # before temporary placement can choose a different ABI.
                add_value(node.inputs[0])

        for output_id in function.outputs:
            add_value(output_id)
        return result

    @staticmethod
    def _field_live_end(node_id, field_index, default, last_use, get_item_users):
        if field_index is None:
            return last_use[node_id]
        return max(
            (last_use[value] for value in get_item_users.get((node_id, field_index), ())),
            default=default,
        )


def _reusable_call_arguments(node, function_names):
    callee = str(node.attrs.get("callee", ""))
    if node.op == "control.for" and callee in function_names:
        return node.inputs[3:]
    if node.op == "builtin.call" or (node.op == "tir.call" and callee in function_names):
        return node.inputs
    return ()


def _function_argument_leaf_requirements(nodes, node_map, function_names):
    """Trace reusable-call ABI storage requirements to allocating producers.

    ``builtin.tuple``, ``builtin.get_item`` and buffer views do not allocate
    storage.  A call argument reached through one of those nodes therefore
    constrains the corresponding producer leaf, not merely the final SSA
    forwarding node.  The result maps each allocating value to the flattened
    leaf ordinals that must use the canonical function-call ABI.
    """

    pending: list[tuple[str, frozenset[int]]] = []
    for node in nodes:
        for input_id in _reusable_call_arguments(node, function_names):
            kind = logical_type(node_map[input_id].type)
            if isinstance(kind, RefType) and kind.name == "parameter_bank":
                continue
            leaf_count = len(_leaf_types("argument", node_map[input_id].type))
            pending.append((input_id, frozenset(range(leaf_count))))

    visited: dict[str, set[int]] = {}
    required: dict[str, set[int]] = {}
    while pending:
        value_id, ordinals = pending.pop()
        unseen = set(ordinals) - visited.setdefault(value_id, set())
        if not unseen:
            continue
        visited[value_id].update(unseen)
        node = node_map[value_id]

        if node.op == "builtin.get_item":
            source_id = node.inputs[0]
            source_type = node_map[source_id].type
            if not isinstance(source_type, TupleType):
                raise IRVerificationError(
                    "builtin.get_item source must have TupleType.",
                    node_id=node.id,
                )
            field_index = int(node.attrs["index"])
            field_counts = [
                len(_leaf_types("field", field)) for field in source_type.fields
            ]
            if field_index < 0 or field_index >= len(field_counts):
                raise IRVerificationError(
                    f"builtin.get_item index {field_index} is out of range.",
                    node_id=node.id,
                )
            if unseen and max(unseen) >= field_counts[field_index]:
                raise IRVerificationError(
                    f"builtin.get_item {node.id!r} has an inconsistent leaf ABI.",
                    node_id=node.id,
                )
            start = sum(field_counts[:field_index])
            pending.append((
                source_id,
                frozenset(start + ordinal for ordinal in unseen),
            ))
            continue

        if node.op == "builtin.tuple":
            offset = 0
            for input_id in node.inputs:
                count = len(_leaf_types("field", node_map[input_id].type))
                selected = frozenset(
                    ordinal - offset
                    for ordinal in unseen
                    if offset <= ordinal < offset + count
                )
                if selected:
                    pending.append((input_id, selected))
                offset += count
            if unseen and max(unseen) >= offset:
                raise IRVerificationError(
                    f"builtin.tuple {node.id!r} has an inconsistent leaf ABI.",
                    node_id=node.id,
                )
            continue

        if node.op in {"distributed.sharded_view", "tir.buffer_view", "tir.buffer_subspan"}:
            if len(node.inputs) != 1:
                raise IRVerificationError(
                    f"Buffer view {node.id!r} must have one input.",
                    node_id=node.id,
                )
            source_id = node.inputs[0]
            source_count = len(_leaf_types("source", node_map[source_id].type))
            result_count = len(_leaf_types("result", node.type))
            if source_count != result_count:
                raise IRVerificationError(
                    f"Buffer view {node.id!r} changes physical leaf arity.",
                    node_id=node.id,
                )
            pending.append((source_id, frozenset(unseen)))
            continue

        required.setdefault(value_id, set()).update(unseen)

    return {
        value_id: frozenset(sorted(ordinals))
        for value_id, ordinals in required.items()
    }


def _metadata_only_structural_values(module, nodes, function):
    """Return structural values reached only by metadata kernel operands."""

    physical_roots = set(function.outputs)
    metadata_roots = set()
    function_names = frozenset(module.function_map)
    primitive_map = module.kernel_callable_map
    for node in nodes:
        primitive = (
            primitive_map.get(str(node.attrs.get("callee", "")))
            if node.op == "tir.call"
            else None
        )
        if primitive is not None:
            if len(primitive.runtime_parameters) != len(node.inputs):
                raise IRVerificationError(
                    f"Kernel call {node.id!r} argument arity differs from "
                    f"@{primitive.name}.",
                    stage=module.stage,
                    node_id=node.id,
                )
            for parameter, input_id in zip(
                primitive.runtime_parameters, node.inputs, strict=True
            ):
                (
                    metadata_roots
                    if parameter.role.value == "metadata"
                    else physical_roots
                ).add(input_id)
            continue
        if node.op == "builtin.call" or (
            node.op in {"tir.call", "control.for"}
            and str(node.attrs.get("callee", "")) in function_names
        ):
            physical_roots.update(node.inputs)

    structural = {
        "builtin.get_item",
        "builtin.tuple",
        "distributed.sharded_view",
        "tir.buffer_view",
        "tir.buffer_subspan",
    }
    def closure(roots):
        result = set(roots)
        pending = list(roots)
        while pending:
            value_id = pending.pop()
            node = module.node_map.get(value_id)
            if node is None or node.op not in structural:
                continue
            for input_id in node.inputs:
                if input_id not in result:
                    result.add(input_id)
                    pending.append(input_id)
        return result

    physical = closure(physical_roots)
    metadata = closure(metadata_roots)
    return frozenset(
        value_id
        for value_id in metadata - physical
        if module.node_map[value_id].op in structural
    )


def _leaf_types(prefix: str, value_type: IRType):
    return buffer_leaves(prefix, value_type)


def _field_binding(binding, value_type, field_index):
    if not isinstance(value_type, TupleType):
        raise IRVerificationError("builtin.get_item source must have TupleType.")
    counts = [len(_leaf_types("field", field)) for field in value_type.fields]
    start = sum(counts[:field_index])
    return tuple(binding[start:start + counts[field_index]])


def _top_level_leaf_indices(value_type):
    if not isinstance(value_type, TupleType):
        return (None,) * len(_leaf_types("result", value_type))
    result = []
    for index, field in enumerate(value_type.fields):
        result.extend((index,) * len(_leaf_types("field", field)))
    return tuple(result)


def _maximum_shape(value_type, stage, node_id):
    value_type = _tensor_type(value_type)
    shape = []
    for dimension in value_type.shape:
        value = dimension.value if dimension.value is not None else dimension.maximum
        if value is None:
            raise IRVerificationError(
                f"Bufferization requires a finite upper bound for dimension {dimension}.",
                stage=stage,
                node_id=node_id,
            )
        if value < 0:
            raise IRVerificationError("Buffer dimensions cannot be negative.", stage=stage, node_id=node_id)
        shape.append(int(value))
    return tuple(shape)


def _finite_dimension(value, owner: str) -> int:
    result = value.fixed_value if value.is_fixed else value.maximum
    if result is None or result < 0:
        raise IRVerificationError(f"{owner} requires a finite non-negative bound.")
    return int(result)


def _tensor_type(value_type):
    if isinstance(value_type, DistributedType):
        return value_type.tensor
    if isinstance(value_type, TensorType):
        return value_type
    raise IRVerificationError(f"Expected tensor buffer leaf, got {type(value_type).__name__}.")


def _dynamic_logical_shape(value_type):
    shape = _tensor_type(value_type).shape
    return shape if any(not axis.is_fixed for axis in shape) else None


def _descriptor_matches_type(
    descriptor: BufferDescriptor,
    value_type: IRType,
) -> bool:
    tensor = _tensor_type(value_type)
    shape = tuple(
        dimension.fixed_value if dimension.is_fixed else dimension.maximum
        for dimension in tensor.shape
    )
    return (
        None not in shape
        and descriptor.dtype == tensor.dtype
        and descriptor.shape == tuple(shape)
        and descriptor.logical_shape == _dynamic_logical_shape(value_type)
        and descriptor.distributed_type
        == (value_type if isinstance(value_type, DistributedType) else None)
    )


def _distributed_storage_kind(
    value_type,
    storage,
    role,
    *,
    function_pool_sharing_scope=None,
    function_pool=False,
    rdata_chip_sharding=False,
):
    if not isinstance(value_type, DistributedType):
        return DistributedBufferStorageKind.COMPACT_LOCAL
    if value_type.exclusive is not None:
        if any(not value_type.placement.is_physical_block_axis(axis) for axis in value_type.exclusive.axes):
            raise IRVerificationError("Exclusive SBP requires physical block placement axes.")
        if function_pool and function_pool_sharing_scope is MemorySharingScope.BLOCK:
            return DistributedBufferStorageKind.EXCLUSIVE_LOCAL
    if value_type.partial is not None:
        # Partial values contain distinct owner components, even when their
        # logical tensor is broadcast. A function boundary changes ownership
        # of the allocation, not its representation. Canonical-global storage
        # would alias all contributions and lose the later reduction.
        if (
            function_pool
            and function_pool_sharing_scope is MemorySharingScope.BLOCK
            and role != "function_argument"
        ):
            return DistributedBufferStorageKind.COMPACT_LOCAL
        if (
            function_pool
            and function_pool_sharing_scope is MemorySharingScope.CHIP
            and role != "function_argument"
            and rdata_chip_sharding
            and all(value_type.placement.hierarchy_levels[axis] in {"c", "d"}
                    for axis in value_type.partial.axes)
        ):
            # Each device owns a separate pool image. Chip partials therefore
            # need distinct components only for block split axes, not for
            # broadcast block replicas. In particular a cooperative producer
            # assembles one complete chip partial, not one fragment per copy.
            return DistributedBufferStorageKind.COMPACT_PER_CHIP
        return DistributedBufferStorageKind.COMPACT_PER_OWNER
    chip_split = any(
        isinstance(policy, SBPSplit)
        and any(
            axis in {index for index, level in enumerate(value_type.placement.hierarchy_levels) if level in {"c", "d"}}
            for stage in policy.stages
            for axis in stage.hierarchy_axes
        )
        for policy in value_type.axis_policies
    )
    if (
        rdata_chip_sharding
        and chip_split
        and value_type.placement.physical_level_size("c")
        * value_type.placement.physical_level_size("d") > 1
        and (storage == "parameter" or role in {"parameter", "function_argument", "function_result"})
    ):
        # Function boundaries in a chip-sharded launch carry the same local
        # component as the caller.  Keeping canonical storage here would make
        # an rdata-backed boundary fail the physical ABI equality check.
        return DistributedBufferStorageKind.COMPACT_PER_CHIP
    if (
        storage in {"rdata", "input", "output", "state", "external"}
        or role == "function_argument"
        or role in {
            "readonly_data",
            "readonly_data_group_member",
            "parameter",
            "function_result",
        } and not function_pool
    ):
        if (
            storage == "rdata"
            and rdata_chip_sharding
            and chip_split
            and value_type.placement.physical_level_size("c")
            * value_type.placement.physical_level_size("d") > 1
        ):
            return DistributedBufferStorageKind.COMPACT_PER_CHIP
        return DistributedBufferStorageKind.CANONICAL_GLOBAL
    if (
        function_pool
        and function_pool_sharing_scope is MemorySharingScope.BLOCK
    ):
        # One physical arena exists per block, so it stores exactly one local
        # component. The runtime pool stride, rather than the PhysicalBuffer,
        # selects the current owner instance.
        return DistributedBufferStorageKind.COMPACT_LOCAL
    if is_fully_sharded_across_placement(value_type):
        return DistributedBufferStorageKind.COMPACT_PER_OWNER
    return DistributedBufferStorageKind.CANONICAL_GLOBAL


def _canonical_global_values(module: IRModule) -> frozenset[str]:
    """Find values consumed by descriptor kernels and their call arguments.

    Tensor descriptors encode a canonical module-global base address.  The
    requirement belongs to the selected kernel capability, rather than to a
    model weight name or a particular graph function.  Start at descriptor
    primitive calls, then propagate through graph-function actual/formal
    bindings until reaching the rdata-producing value.
    """

    # Explicit readonly ABI constraints must reach descriptor creation and
    # alias/call planning, as well as the initial physical allocation.
    required: set[str] = {
        node.id for node in module.nodes
        if str(node.metadata.get("canonical_global", "")) == "true"
    }
    function_map = module.function_map
    primitive_map = module.kernel_callable_map
    from flagmega.ir.tir import kernel_dispatch_of

    for function in module.functions:
        for node in function_nodes(module, function):
            if node.op not in {"builtin.call", "tir.call"}:
                continue
            primitive = primitive_map.get(str(node.attrs.get("callee", "")))
            if primitive is None:
                continue
            dispatch = kernel_dispatch_of(primitive)
            if dispatch is None or dispatch.microkernel is None:
                continue
            descriptor_arguments = set(dispatch.microkernel.facts.get("canonical_global_arguments", ()))
            unknown = descriptor_arguments - set(dispatch.arguments)
            if unknown:
                raise IRVerificationError(
                    f"Kernel {primitive.name!r} declares unknown canonical arguments {sorted(unknown)}."
                )
            indices = {
                index for index, argument in enumerate(dispatch.arguments)
                if argument in descriptor_arguments
            }
            required.update(
                node.inputs[index]
                for index in indices
                if index < len(node.inputs)
            )

    # A descriptor operand is often a graph-function formal parameter.  Carry
    # the physical-storage requirement to each caller's actual value, which
    # may be a builtin.const_asset/tir.buffer rdata root.
    changed = True
    while changed:
        changed = False
        for function in module.functions:
            for node in function_nodes(module, function):
                if node.id in required and node.op in {
                    "builtin.get_item", "builtin.tuple", "distributed.sharded_view",
                    "tir.buffer_view", "tir.buffer_subspan",
                    # A bank row access carries the requirement to the bank,
                    # whose rows are the rdata roots behind the descriptor.
                    "control.bank_get", "tir.bank_get",
                }:
                    for input_id in node.inputs:
                        if input_id not in required:
                            required.add(input_id)
                            changed = True
                if node.op not in {"builtin.call", "tir.call", "control.for"}:
                    continue
                callee = function_map.get(str(node.attrs.get("callee", "")))
                if callee is None:
                    continue
                # A For's first three operands are its bounds and its body's
                # first formal is the loop-supplied induction value.
                if node.op == "control.for":
                    pairs = zip(callee.parameters[1:], node.inputs[3:], strict=True)
                else:
                    pairs = zip(callee.parameters, node.inputs, strict=False)
                for formal, actual in pairs:
                    if formal in required and actual not in required:
                        required.add(actual)
                        changed = True
    return frozenset(required)
