# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only byte hazards and publication requirements for typed calls."""

from __future__ import annotations

from dataclasses import dataclass, replace

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import MemorySharingScope
from flagmega.ir.bufferization.call_accesses import CallAccessResolver, physical_identity
from flagmega.ir.core.memory_effect import (
    MemoryAccessDomain,
    MemoryAccessMode,
    MemoryAccessPartitionKind,
    MemoryAccessScope,
    MemoryEffect,
    MemoryOwnerAccess,
    expand_memory_effect,
)
from flagmega.ir.core.model import (
    DistributedType,
    IRModule,
    RefType,
    TensorLayout,
    TupleType,
    logical_type,
)
from flagmega.ir.tir.execution.execution_kind import KernelExecutionKind, kernel_execution_kind_for_call
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import (
    SBP,
    BlockCyclicSplit,
    ContiguousSplit,
    SBPSplit,
)


@dataclass(frozen=True)
class _Access:
    node: str
    buffer: str
    storage: str
    physical_id: str
    offset: int
    nbytes: int
    mode: str
    distributed_type: DistributedType | None
    distributed_storage_kind: DistributedBufferStorageKind
    effect: MemoryEffect
    access_partition: tuple[str, object | None]
    is_reference: bool
    requires_full_chip: bool
    sharing_scope: MemorySharingScope
    owner_stride_bytes: int = 0
    affine_span: tuple[str, int, int, int, int] | None = None
    distributed_backing_type: DistributedType | None = None


def transfer_source_dependencies(module, plan, function_name, calls):
    """Reuse the physical hazard analysis for reads moved to producer tasks.

    Keep every preceding writer, including disjoint portions of one source
    and pooled-storage reuse. A newer local write cannot discharge an older
    cross-owner publication requirement.
    """
    resolver = CallAccessResolver(module, plan, _node_accesses)
    bindings = dict(plan.function_map[function_name].values)
    history = []
    result = {}
    for call in calls:
        accesses = resolver.accesses(function_name, module.node_map[call.call_id], bindings)
        source_spans = tuple(plan.buffer_map[value].physical_access_span for value in call.transfer_sources)
        reads = tuple(access for access in accesses
                      if access.effect.physical_mode & MemoryAccessMode.READ
                      and any(span.may_alias(plan.buffer_map[access.buffer].physical_access_span)
                              for span in source_spans))
        result[call.call_id] = tuple(dict.fromkeys(
            (previous.node, _hazard_requirement(previous, current))
            for previous in history for current in reads
            if _conflicts(previous, current)
        ))
        history.extend(access for access in accesses if access.effect.physical_mode & MemoryAccessMode.WRITE)
    return result


def _node_accesses(module, plan, function_name, node, bindings):
    result: dict[tuple[object, ...], _Access] = {}
    # A cooperative/synchronized-local kernel may execute an internal grid
    # barrier without publishing a value to every placement owner.  Its
    # inter-kernel visibility is still described by typed memory effects and
    # DistributedType owner maps (for example, paged-attention merge only
    # rendezvous over its partial axis).  Only a true collective changes the
    # owner set and therefore forces the conservative full-chip fallback.
    publishes_across_chip = (
        kernel_execution_kind_for_call(module, node)
        is KernelExecutionKind.COLLECTIVE
    )
    dispatch = kernel_dispatch_for_call(module, node)
    effect_map = {} if dispatch is None else dict(dispatch.memory_effect_map)
    has_typed_effects = dispatch is not None and bool(dispatch.memory_effects)

    def add(
        buffer_id,
        effect: MemoryEffect,
        *,
        reference_access=False,
        publishes=False,
        input_access=False,
    ):
        descriptor = plan.buffer_map[buffer_id]
        if descriptor.storage in {"scalar", "rdata"} or descriptor.nbytes == 0:
            return
        # All workspace allocations of one function are ranges in the same
        # pool even when SAT assigns them distinct allocation ids.
        physical_id = physical_identity(plan, function_name, descriptor)
        access_partition = _resolve_access_partition(effect, node, module)
        # The ABI's MemSpan exposes one owner component. Cross-kernel hazards
        # in a shared pool must include all components, including SAT reuse
        # intersecting only a nonzero owner. Keep owner maps for scope proofs;
        # expanding the byte footprint does not itself require a grid barrier.
        access_span = descriptor.physical_access_span
        # Runtime-indexed views retain symbolic MemSpans for alias analysis.
        # Barrier byte ranges conservatively cover their bounded envelope;
        # never pretend a dynamic view begins at the parent's zero offset.
        access_start = access_span.absolute_start.minimum
        access_end = access_span.absolute_end.maximum
        if access_start is None or access_end is None:
            raise IRVerificationError("Synchronization requires bounded memory access spans.")
        access_bytes = access_end - access_start
        mode = effect.physical_mode
        owner_type = descriptor.distributed_type
        canonical_non_exclusive_read = (
            input_access and bool(mode & MemoryAccessMode.READ)
            and descriptor.distributed_storage_kind is DistributedBufferStorageKind.CANONICAL_GLOBAL
            and owner_type is not None and owner_type.exclusive is not None
            and not _consumer_preserves_exclusive_blocks(owner_type, node.type)
        )
        if canonical_non_exclusive_read:
            # The input's E annotation identifies its writer. Canonical
            # readers executing for non-E outputs also include other blocks.
            exclusive = owner_type.exclusive
            owners = exclusive.owner_coordinates or (0,) * len(exclusive.axes)
            retained = tuple((axis, owner) for axis, owner in zip(exclusive.axes, owners, strict=True)
                             if not owner_type.placement.is_physical_block_axis(axis))
            owner_type = replace(owner_type, exclusive=(
                SBP.exclusive(tuple(axis for axis, _ in retained), tuple(owner for _, owner in retained))
                if retained else None))
        storage_backing = descriptor.distributed_backing_type
        key = (
            descriptor.storage,
            physical_id,
            access_start,
            access_bytes,
            access_partition,
            descriptor.component_stride_bytes,
            owner_type,
            storage_backing,
            descriptor.distributed_storage_kind,
        )
        previous = result.get(key)
        previous_mode = (
            MemoryAccessMode.NONE
            if previous is None
            else previous.effect.physical_mode
        )
        merged_mode = mode | previous_mode
        merged_effect = MemoryEffect(
            merged_mode,
            _merge_access_scope(
                MemoryAccessScope.CHIP if canonical_non_exclusive_read else effect.scope,
                MemoryAccessScope.INFERRED if previous is None else previous.effect.scope,
            ),
            effect.kind if previous is None or effect.kind == previous.effect.kind else "direct",
            effect.access_domain
            if previous is None or effect.access_domain == previous.effect.access_domain
            else MemoryAccessDomain(),
            effect.access_partition
            if previous is None or effect.access_partition == previous.effect.access_partition
            else {},
            effect.owner_access
            if previous is None or effect.owner_access == previous.effect.owner_access
            else MemoryOwnerAccess.PARTIAL_GROUP,
        )
        result[key] = _Access(
            node.id,
            buffer_id,
            descriptor.storage,
            physical_id,
            access_start,
            access_bytes,
            _mode_name(merged_mode),
            owner_type,
            descriptor.distributed_storage_kind,
            merged_effect,
            access_partition,
            reference_access or bool(previous and previous.is_reference),
            (effect.scope in {MemoryAccessScope.CHIP, MemoryAccessScope.DEVICE}
             or publishes
             or bool(previous and previous.requires_full_chip)),
            plan.memory_space_map[descriptor.mem_span.buffer.memory_space].sharing_scope,
            descriptor.component_stride_bytes,
            (
                None
                if descriptor.mem_span.buffer.affine is None
                else (
                    descriptor.mem_span.buffer.affine.symbol,
                    descriptor.mem_span.buffer.affine.start_base + (
                        descriptor.mem_span.start.fixed_value if descriptor.mem_span.start.is_fixed else 0
                    ),
                    descriptor.mem_span.buffer.affine.start_stride,
                    descriptor.mem_span.buffer.affine.size_base,
                    descriptor.mem_span.buffer.affine.size_stride,
                )
            ),
            storage_backing,
        )

    argument_names = (
        tuple(dispatch.arguments)
        if dispatch is not None and len(dispatch.arguments) == len(node.inputs)
        else tuple(f"argument_{index}" for index in range(len(node.inputs)))
    )
    for input_id, argument_name in zip(node.inputs, argument_names, strict=True):
        is_reference = isinstance(
            logical_type(module.node_map[input_id].type), RefType
        )
        effect = effect_map.get(
            argument_name,
            MemoryEffect.NONE if has_typed_effects else MemoryEffect.READ,
        )
        buffers = bindings.get(input_id, ())
        leaf_effects = expand_memory_effect(module.node_map[input_id].type, effect)
        for buffer_id, leaf_effect in zip(buffers, leaf_effects if buffers else (), strict=True):
            if leaf_effect.physical_mode is not MemoryAccessMode.NONE:
                add(
                    buffer_id,
                    leaf_effect,
                    reference_access=is_reference,
                    publishes=publishes_across_chip,
                    input_access=True,
                )
    output_buffers = tuple(bindings.get(node.id, ()))
    output_effects = _expanded_output_effects(
        module,
        node,
        dispatch,
        effect_map,
        has_typed_effects,
        len(output_buffers),
    )
    for buffer_id, output_effect in zip(
        output_buffers, output_effects, strict=True
    ):
        if output_effect.physical_mode is not MemoryAccessMode.NONE:
            add(buffer_id, output_effect, publishes=publishes_across_chip)
    workspace_binding = plan.kernel_call_map.get(node.id)
    if workspace_binding is not None:
        # Invocation lifetime permits SAT reuse, but does not mean all owners
        # have finished reading scratch when one owner returns from the call.
        # Scratch is a mutable ABI buffer, not an SSA output. Include both its
        # writes and final reads so reuse by another scratch or ordinary value
        # observes the arena's real sharing scope (block-local remains local).
        for _, buffer_id in workspace_binding.workspaces:
            add(buffer_id, MemoryEffect.READ_WRITE)
    return tuple(result.values())


def _expanded_output_effects(
    module: IRModule,
    node,
    dispatch,
    effect_map,
    has_typed_effects: bool,
    output_buffer_count: int,
) -> tuple[MemoryEffect, ...]:
    if dispatch is None:
        return (MemoryEffect.WRITE,) * output_buffer_count
    default = MemoryEffect.NONE if has_typed_effects else MemoryEffect.WRITE
    effects = tuple(effect_map.get(name, default) for name in dispatch.outputs)
    primitive = module.kernel_callable_map.get(str(node.attrs.get("callee", "")))
    if primitive is None or len(primitive.output_parameters) != len(effects):
        return (_merge_effects(effects),) * output_buffer_count
    expanded = tuple(
        leaf
        for parameter, effect in zip(
            primitive.output_parameters, effects, strict=True
        )
        for leaf in expand_memory_effect(parameter.type, effect)
    )
    return (
        expanded
        if len(expanded) == output_buffer_count
        else (_merge_effects(effects),) * output_buffer_count
    )


def _affine_ranges_may_overlap(
    lhs: tuple[str, int, int, int, int] | None,
    rhs: tuple[str, int, int, int, int] | None,
    lhs_offset: int,
    lhs_nbytes: int,
    rhs_offset: int,
    rhs_nbytes: int,
) -> bool:
    if lhs is not None and rhs is not None and lhs[0] == rhs[0]:
        _, lo, lk, lc, la = lhs
        _, ro, rk, rc, ra = rhs
        lhs_before = lo + lc <= ro and lk + la <= rk
        rhs_before = ro + rc <= lo and rk + ra <= lk
        return not (lhs_before or rhs_before)
    return lhs_offset < rhs_offset + rhs_nbytes and rhs_offset < lhs_offset + lhs_nbytes


def _conflicts(previous: _Access, current: _Access) -> bool:
    # Two accesses can only conflict when they overlap the same physical
    # bytes.  That test is a handful of comparisons and rejects almost every
    # candidate pair, so it runs before the effect/partition analysis below;
    # the predicate is a conjunction, so the order does not change its result.
    if not (
        previous.storage == current.storage
        and previous.physical_id == current.physical_id
        and _affine_ranges_may_overlap(
            previous.affine_span, current.affine_span,
            previous.offset, previous.nbytes,
            current.offset, current.nbytes,
        )
    ):
        return False
    producer_reads = bool(previous.effect.physical_mode & MemoryAccessMode.READ)
    producer_writes = bool(previous.effect.physical_mode & MemoryAccessMode.WRITE)
    consumer_reads = bool(current.effect.physical_mode & MemoryAccessMode.READ)
    consumer_writes = bool(current.effect.physical_mode & MemoryAccessMode.WRITE)
    requires_synchronization = (
        (producer_writes and consumer_reads)
        or (producer_reads and consumer_writes)
        or (
            producer_writes
            and consumer_writes
            and previous.buffer != current.buffer
        )
    )
    return bool(requires_synchronization and _partitions_may_alias(
        previous.access_partition, current.access_partition
    ))


def _conflict_requirement(
    conflicts: list[tuple[_Access, _Access]],
) -> tuple[str, tuple[int, ...]]:
    """Infer the weakest barrier and owner axis group for all byte hazards.

    This is the executable subset of nncase's ``MemoryEffectAnalyzer`` scope
    rule.  Ordinary storage and a RAW whose producer/consumer retain the exact
    same distributed owner map are block-local.  Reference effects, explicit
    collective/synchronized implementations, and a changed/unknown owner map
    require chip synchronization.  A future axis-group representation can
    refine the latter without weakening this contract.
    """

    requirements = tuple(
        _hazard_requirement(previous, current) for previous, current in conflicts
    )
    if any(scope == "device" for scope, _, _ in requirements):
        return "device", ()
    if all(scope == "block" for scope, _, _ in requirements):
        return "block", ()
    chip = tuple(value for value in requirements if value[0] == "grid")
    placements = {value[2] for value in chip}
    if any(not axes for _, axes, _ in chip) or len(placements) != 1:
        return "grid", ()
    placement = next(iter(placements))
    if placement is None:
        return "grid", ()
    axes = tuple(sorted({axis for _, values, _ in chip for axis in values}))
    block_axes = _block_axes(placement)
    return ("grid", ()) if axes == block_axes else ("grid", axes)


def _hazard_requirement(
    previous: _Access,
    current: _Access,
) -> tuple[str, tuple[int, ...], object | None]:
    producer = previous.distributed_type
    consumer = current.distributed_type
    placement = (
        producer.placement
        if producer is not None and consumer is not None and producer.placement == consumer.placement
        else None
    )
    if _requires_device(previous) or _requires_device(current):
        # One side of the hazard reads or writes a peer chip's instance of these
        # bytes.  Chip-local barriers order nothing across chips, so the event
        # must escalate to a device rendezvous.
        return "device", (), placement
    if previous.effect.access_domain.is_same_fixed_block(
        current.effect.access_domain
    ) and (
        None if producer is None else producer.placement
    ) == (
        None if consumer is None else consumer.placement
    ):
        return "block", (), placement
    if (
        _resolved_scope(previous) is MemoryAccessScope.BLOCK
        and _resolved_scope(current) is MemoryAccessScope.BLOCK
    ):
        # Match nncase's ordering: a physically replicated block-local arena
        # cannot create a cross-block byte hazard, even when the producing op
        # also has collective semantics for another operand or result.
        return "block", (), placement
    if previous.requires_full_chip or current.requires_full_chip:
        return "grid", (), placement
    producer_reads = bool(previous.effect.physical_mode & MemoryAccessMode.READ)
    producer_writes = bool(previous.effect.physical_mode & MemoryAccessMode.WRITE)
    consumer_reads = bool(current.effect.physical_mode & MemoryAccessMode.READ)
    consumer_writes = bool(current.effect.physical_mode & MemoryAccessMode.WRITE)
    has_raw = producer_writes and consumer_reads
    has_war = producer_reads and consumer_writes
    has_waw = (
        producer_writes
        and consumer_writes
        and previous.buffer != current.buffer
    )
    if has_raw and not has_war and not has_waw:
        axes = _infer_raw_axis_group(previous, current)
        if axes is not None:
            if not axes:
                return "block", (), placement
            return "grid", axes, placement
    if has_war and not has_raw and not has_waw:
        # A WAR is the ownership dual of a RAW: every old reader must finish
        # before a new writer may reuse the byte range.  Reverse the owner-map
        # relation so a broadcast reader followed by an axis-sharded writer,
        # for example, rendezvous only on the newly introduced owner axis.
        axes = _infer_raw_axis_group(current, previous)
        if axes is not None:
            if not axes:
                return "block", (), placement
            return "grid", axes, placement
    return "grid", (), placement


def _requires_device(access: _Access) -> bool:
    """Whether this access reaches another chip's instance of the bytes.

    A typed partial-group access reaches every owner of that group, including
    peer chips. Ordinary local accesses to the same type do not. Storage alone
    cannot establish that distinction.
    """
    if access.effect.scope is MemoryAccessScope.DEVICE:
        return True
    value_type = access.distributed_type
    return (
        access.effect.owner_access is MemoryOwnerAccess.PARTIAL_GROUP
        and value_type is not None
        and value_type.partial is not None
        and any(
            value_type.placement.hierarchy_levels[axis] in {"c", "d"}
            and value_type.placement.hierarchy[axis] > 1
            for axis in value_type.partial.axes
        )
    )


def _resolved_scope(access: _Access) -> MemoryAccessScope:
    if access.effect.scope is not MemoryAccessScope.INFERRED:
        return access.effect.scope
    if access.sharing_scope is MemorySharingScope.BLOCK:
        return MemoryAccessScope.BLOCK
    return (
        MemoryAccessScope.CHIP
        if access.sharing_scope in {
            MemorySharingScope.DIE,
            MemorySharingScope.CHIP,
        }
        or access.is_reference
        # The current NVIDIA workspace is explicitly chip-scoped. Distributed
        # views in that arena are therefore chip-visible unless pure-RAW
        # owner-map inference below proves a block or placement-axis group.
        or access.distributed_type is not None
        or access.distributed_storage_kind
        in {
            DistributedBufferStorageKind.COMPACT_PER_OWNER,
            DistributedBufferStorageKind.COMPACT_PER_CHIP,
        }
        else MemoryAccessScope.BLOCK
    )


def _resolve_access_partition(
    effect: MemoryEffect,
    node,
    module: IRModule,
) -> tuple[str, object | None]:
    partition = effect.access_partition
    if partition.kind is MemoryAccessPartitionKind.WHOLE_RESOURCE:
        return ("whole", None)
    assert partition.argument_index is not None
    if partition.argument_index >= len(node.inputs):
        # Verification of a selected kernel must reject this eventually.  At
        # planning time an invalid dynamic provider is conservatively treated
        # as the whole resource rather than proving a false disjointness.
        return ("whole", None)
    selector = module.node_map[node.inputs[partition.argument_index]]
    if selector.op in {"builtin.scalar_const", "tir.scalar_const"}:
        value = selector.attrs.get("value")
        if isinstance(value, int) and not isinstance(value, bool):
            return ("static", value)
    return ("symbolic", selector.id)


def _partitions_may_alias(
    lhs: tuple[str, object | None],
    rhs: tuple[str, object | None],
) -> bool:
    # This deliberately mirrors nncase's ResolvedMemoryAccessPartition:
    # distinct compile-time integers prove disjointness; whole-resource and
    # symbolic selectors remain conservative, even when their SSA ids differ.
    return not (
        lhs[0] == rhs[0] == "static"
        and lhs[1] != rhs[1]
    )


def _infer_raw_axis_group(
    previous: _Access,
    current: _Access,
) -> tuple[int, ...] | None:
    producer = previous.distributed_type
    consumer = current.distributed_type
    if (
        producer is None
        or consumer is None
        or producer.placement != consumer.placement
        or producer.partial != consumer.partial
    ):
        return None
    block_axes = _block_axes(producer.placement)
    exclusive_state = _exclusive_axis_state(producer, consumer, block_axes)
    if exclusive_state is None:
        return None
    common_exclusive_fixed, changed_exclusive = exclusive_state
    if (
        producer.exclusive is not None
        and producer.exclusive == consumer.exclusive
        and set(block_axes).issubset(common_exclusive_fixed)
    ):
        # E->E covering every physical block axis stays on one CTA and never
        # crosses an owner boundary.
        return ()
    # SBP describes ownership of logical coordinates, not ownership of an
    # arbitrary reused arena address. A shifted allocation can make writer
    # owner 0 alias reader owner 1 despite identical SBP. Likewise a compact
    # owner-major array and canonical cyclic storage have different byte maps.
    # The logical owner-map proof below applies only at a common physical
    # origin and in the same coordinate system/owner stride.
    if not _compatible_physical_storage(previous, current, producer, consumer):
        return None
    producer_split = _split_assignments(producer)
    consumer_split = _split_assignments(consumer)
    if producer_split is None or consumer_split is None:
        return None
    producer_assignments, producer_orders = producer_split
    consumer_assignments, consumer_orders = consumer_split
    if not _collect_axis_assignments(producer, consumer, producer_orders, consumer_orders):
        return None
    required: list[int] = list(changed_exclusive)
    for access, distributed in ((previous, producer), (current, consumer)):
        if (
            access.effect.owner_access is MemoryOwnerAccess.PARTIAL_GROUP
            and distributed.partial is not None
        ):
            required.extend(distributed.partial.axes)
    for access, assignments in (
        (previous, producer_assignments),
        (current, consumer_assignments),
    ):
        if (
            access.distributed_storage_kind
            is not DistributedBufferStorageKind.COMPACT_PER_OWNER
            and access.sharing_scope is not MemorySharingScope.BLOCK
        ):
            # Only COMPACT_PER_OWNER allocates a disjoint slot per CTA. Both
            # canonical/global and COMPACT_PER_CHIP share physical bytes across
            # every unassigned (broadcast) block axis that is not fixed to one
            # common exclusive owner coordinate on both sides.
            required.extend(
                axis
                for axis in block_axes
                if axis not in assignments and axis not in common_exclusive_fixed
            )
    if not _reconcile_axis_assignments(producer_assignments, consumer_assignments, required):
        return None
    for tensor_axis in range(min(len(producer.axis_policies), len(consumer.axis_policies))):
        producer_order = producer_orders.get(tensor_axis, ())
        consumer_order = consumer_orders.get(tensor_axis, ())
        if (
            producer_order
            and producer_order == consumer_order
            and not _equivalent_split_byte_units(
                producer.axis_policies[tensor_axis],
                consumer.axis_policies[tensor_axis],
                producer,
                consumer,
                tensor_axis,
            )
        ):
            required.extend(producer_order)
    axes = tuple(sorted(set(required)))
    if any(axis not in block_axes for axis in axes):
        return None
    return axes


def _exclusive_owner_map(exclusive) -> dict[int, int]:
    if exclusive is None:
        return {}
    owners = exclusive.owner_coordinates or (0,) * len(exclusive.axes)
    return dict(zip(exclusive.axes, owners, strict=True))


def _exclusive_axis_state(
    producer: DistributedType,
    consumer: DistributedType,
    block_axes: tuple[int, ...],
) -> tuple[set[int], list[int]] | None:
    """Return ``(common_fixed_block_axes, changed_exclusive_block_axes)``.

    Returns ``None`` if a non-block (chip/device) exclusive axis differs
    between producer and consumer, since a chip-local grid barrier cannot
    order across chips or name non-block axes.
    """
    prod_owners = _exclusive_owner_map(producer.exclusive)
    cons_owners = _exclusive_owner_map(consumer.exclusive)
    block_axis_set = set(block_axes)
    common_fixed: set[int] = set()
    changed: list[int] = []
    for axis in sorted(set(prod_owners) | set(cons_owners)):
        if prod_owners.get(axis) == cons_owners.get(axis):
            if axis in block_axis_set:
                common_fixed.add(axis)
        else:
            if axis not in block_axis_set:
                return None
            changed.append(axis)
    return common_fixed, changed


def _compatible_physical_storage(
    previous: _Access,
    current: _Access,
    producer: DistributedType,
    consumer: DistributedType,
) -> bool:
    if previous.offset != current.offset:
        return False
    producer_storage = previous.distributed_storage_kind
    consumer_storage = current.distributed_storage_kind
    if producer_storage != consumer_storage and not (
        producer_storage.exposes_logical_coordinates
        and consumer_storage.exposes_logical_coordinates
    ):
        return False
    if producer_storage in {
        DistributedBufferStorageKind.COMPACT_LOCAL,
        DistributedBufferStorageKind.EXCLUSIVE_LOCAL,
    } and (
        previous.sharing_scope is not MemorySharingScope.BLOCK
        or current.sharing_scope is not MemorySharingScope.BLOCK
    ):
        return False
    if producer_storage in {
        DistributedBufferStorageKind.COMPACT_PER_OWNER,
        DistributedBufferStorageKind.COMPACT_PER_CHIP,
    }:
        if previous.nbytes != current.nbytes or previous.owner_stride_bytes != current.owner_stride_bytes:
            return False
        producer_backing = previous.distributed_backing_type or producer
        consumer_backing = current.distributed_backing_type or consumer
        if (
            producer_storage is DistributedBufferStorageKind.COMPACT_PER_CHIP
            and producer_backing != consumer_backing
        ):
            return False
        if (
            producer_storage is DistributedBufferStorageKind.COMPACT_PER_OWNER
            and (
                previous.distributed_backing_type is not None
                or current.distributed_backing_type is not None
            )
            and producer_backing != consumer_backing
        ):
            return False
    return True


def _collect_axis_assignments(producer, consumer, producer_orders, consumer_orders) -> bool:
    for tensor_axis in range(max(len(producer.axis_policies), len(consumer.axis_policies))):
        producer_order = producer_orders.get(tensor_axis, ())
        consumer_order = consumer_orders.get(tensor_axis, ())
        common = tuple(axis for axis in producer_order if axis in consumer_order)
        if common != tuple(axis for axis in consumer_order if axis in producer_order):
            return False
        removes_axis = any(axis not in consumer_order for axis in producer_order)
        if removes_axis and (
            len(consumer_order) > len(producer_order)
            or producer_order[:len(consumer_order)] != consumer_order
        ):
            return False
        if removes_axis and consumer_order and not _is_prefix_coarsening(
            producer.axis_policies[tensor_axis],
            consumer.axis_policies[tensor_axis],
            producer,
            consumer,
            tensor_axis,
        ):
            return False
        adds_axis = any(axis not in producer_order for axis in consumer_order)
        if adds_axis and (
            len(producer_order) > len(consumer_order)
            or consumer_order[:len(producer_order)] != producer_order
        ):
            return False
        if adds_axis and producer_order and not _is_prefix_coarsening(
            consumer.axis_policies[tensor_axis],
            producer.axis_policies[tensor_axis],
            consumer,
            producer,
            tensor_axis,
        ):
            return False
    return True


def _reconcile_axis_assignments(producer_assignments, consumer_assignments, required) -> bool:
    for axis in sorted(set(producer_assignments) | set(consumer_assignments)):
        producer_tensor_axis = producer_assignments.get(axis)
        consumer_tensor_axis = consumer_assignments.get(axis)
        if (
            producer_tensor_axis is not None
            and consumer_tensor_axis is not None
            and producer_tensor_axis != consumer_tensor_axis
        ):
            return False
        if producer_tensor_axis != consumer_tensor_axis:
            required.append(axis)
    return True


def _split_assignments(distributed_type: DistributedType):
    assignments: dict[int, int] = {}
    orders: dict[int, tuple[int, ...]] = {}
    for tensor_axis, policy in enumerate(distributed_type.axis_policies):
        if not isinstance(policy, SBPSplit):
            continue
        axes = tuple(policy.hierarchy_axes)
        if (
            len(set(axes)) != len(axes)
            or any(
                axis >= distributed_type.placement.rank
                or not distributed_type.placement.is_physical_block_axis(axis)
                for axis in axes
            )
        ):
            return None
        orders[tensor_axis] = axes
        for axis in axes:
            if axis in assignments:
                return None
            assignments[axis] = tensor_axis
    return assignments, orders


def _is_prefix_coarsening(
    producer_policy,
    consumer_policy,
    producer_type: DistributedType,
    consumer_type: DistributedType,
    tensor_axis: int,
) -> bool:
    if (
        not isinstance(producer_policy, SBPSplit)
        or not isinstance(consumer_policy, SBPSplit)
        or not _same_fixed_axis_byte_extent(producer_type, consumer_type, tensor_axis)
    ):
        return False
    producer_index = 0
    for consumer_index, consumer_stage in enumerate(consumer_policy.stages):
        if producer_index >= len(producer_policy.stages):
            return False
        producer_stage = producer_policy.stages[producer_index]
        producer_index += 1
        if _equivalent_split_stage_bytes(
            producer_stage,
            consumer_stage,
            producer_type,
            consumer_type,
            tensor_axis,
            stage_index=consumer_index,
        ):
            continue
        if (
            consumer_index != len(consumer_policy.stages) - 1
            or producer_stage.hierarchy_axes[:len(consumer_stage.hierarchy_axes)]
            != consumer_stage.hierarchy_axes
            or not isinstance(producer_stage.distribution, ContiguousSplit)
            or not isinstance(consumer_stage.distribution, ContiguousSplit)
        ):
            return False
        producer_granularity = producer_stage.distribution.granularity
        consumer_granularity = consumer_stage.distribution.granularity
        if producer_granularity is None or consumer_granularity is None:
            return consumer_index == 0 and producer_granularity is consumer_granularity
        if not producer_granularity.is_fixed or not consumer_granularity.is_fixed:
            return False
        removed_axes = producer_stage.hierarchy_axes[
            len(consumer_stage.hierarchy_axes):
        ]
        removed_owner_count = 1
        for axis in removed_axes:
            removed_owner_count *= producer_type.placement.hierarchy[axis]
        if producer_type.tensor == consumer_type.tensor:
            return (
                producer_granularity.fixed_value * removed_owner_count
                == consumer_granularity.fixed_value
            )
        producer_unit = _axis_unit_bytes(producer_type, tensor_axis)
        consumer_unit = _axis_unit_bytes(consumer_type, tensor_axis)
        if producer_unit is None or consumer_unit is None:
            return False
        producer_bytes = (
            producer_granularity.fixed_value
            * producer_unit
            * removed_owner_count
        )
        consumer_bytes = consumer_granularity.fixed_value * consumer_unit
        return producer_bytes == consumer_bytes
    return True


def _axis_unit_bytes(value: DistributedType, tensor_axis: int) -> int | None:
    """Return the byte stride of one step along ``tensor_axis``."""

    if tensor_axis >= len(value.tensor.shape):
        return None
    unit = value.tensor.dtype.itemsize
    for trailing in value.tensor.shape[tensor_axis + 1:]:
        if not trailing.is_fixed:
            return None
        unit *= trailing.fixed_value
    return unit


def _same_fixed_axis_byte_extent(
    lhs: DistributedType,
    rhs: DistributedType,
    tensor_axis: int,
) -> bool:
    """Compare split-axis byte extents and outer indexing across views."""

    if (
        tensor_axis >= len(lhs.tensor.shape)
        or tensor_axis >= len(rhs.tensor.shape)
    ):
        return False
    if lhs.tensor == rhs.tensor:
        return True
    if lhs.tensor.layout != TensorLayout() or rhs.tensor.layout != TensorLayout():
        return False
    if any(
        not lhs_dim.equivalent(rhs_dim)
        for lhs_dim, rhs_dim in zip(
            lhs.tensor.shape[:tensor_axis],
            rhs.tensor.shape[:tensor_axis],
            strict=True,
        )
    ):
        return False
    lhs_extent = lhs.tensor.shape[tensor_axis]
    rhs_extent = rhs.tensor.shape[tensor_axis]
    lhs_unit = _axis_unit_bytes(lhs, tensor_axis)
    rhs_unit = _axis_unit_bytes(rhs, tensor_axis)
    return (
        lhs_extent.is_fixed
        and rhs_extent.is_fixed
        and lhs_unit is not None
        and rhs_unit is not None
        and lhs_extent.fixed_value * lhs_unit == rhs_extent.fixed_value * rhs_unit
    )


def _equivalent_split_stage_bytes(
    lhs_stage,
    rhs_stage,
    lhs_type: DistributedType,
    rhs_type: DistributedType,
    tensor_axis: int,
    *,
    stage_index: int = 0,
) -> bool:
    if lhs_stage.hierarchy_axes != rhs_stage.hierarchy_axes:
        return False
    if lhs_stage == rhs_stage and lhs_type.tensor == rhs_type.tensor:
        return True
    lhs_distribution = lhs_stage.distribution
    rhs_distribution = rhs_stage.distribution
    if isinstance(lhs_distribution, ContiguousSplit) and isinstance(
        rhs_distribution, ContiguousSplit
    ):
        lhs_granularity = lhs_distribution.granularity
        rhs_granularity = rhs_distribution.granularity
        if lhs_granularity is None or rhs_granularity is None:
            return stage_index == 0 and lhs_granularity is rhs_granularity
        if not lhs_granularity.is_fixed or not rhs_granularity.is_fixed:
            return False
        lhs_unit = _axis_unit_bytes(lhs_type, tensor_axis)
        rhs_unit = _axis_unit_bytes(rhs_type, tensor_axis)
        return (
            lhs_unit is not None
            and rhs_unit is not None
            and lhs_granularity.fixed_value * lhs_unit
            == rhs_granularity.fixed_value * rhs_unit
        )
    if isinstance(lhs_distribution, BlockCyclicSplit) and isinstance(
        rhs_distribution, BlockCyclicSplit
    ):
        lhs_unit = _axis_unit_bytes(lhs_type, tensor_axis)
        rhs_unit = _axis_unit_bytes(rhs_type, tensor_axis)
        return (
            lhs_unit is not None
            and rhs_unit is not None
            and lhs_distribution.block_size * lhs_unit
            == rhs_distribution.block_size * rhs_unit
        )
    return False


def _equivalent_split_byte_units(
    lhs_policy,
    rhs_policy,
    lhs_type: DistributedType,
    rhs_type: DistributedType,
    tensor_axis: int,
) -> bool:
    """Compare an unchanged split owner map in physical byte coordinates."""

    if lhs_policy == rhs_policy and lhs_type.tensor == rhs_type.tensor:
        return True
    if (
        not isinstance(lhs_policy, SBPSplit)
        or not isinstance(rhs_policy, SBPSplit)
        or len(lhs_policy.stages) != len(rhs_policy.stages)
        or not _same_fixed_axis_byte_extent(lhs_type, rhs_type, tensor_axis)
    ):
        return False
    return all(
        _equivalent_split_stage_bytes(
            lhs_stage,
            rhs_stage,
            lhs_type,
            rhs_type,
            tensor_axis,
            stage_index=stage_index,
        )
        for stage_index, (lhs_stage, rhs_stage) in enumerate(
            zip(lhs_policy.stages, rhs_policy.stages, strict=True)
        )
    )


def _block_axes(placement) -> tuple[int, ...]:
    return tuple(
        axis for axis in range(placement.rank)
        if placement.is_physical_block_axis(axis)
    )


def _merge_access_scope(
    lhs: MemoryAccessScope,
    rhs: MemoryAccessScope,
) -> MemoryAccessScope:
    if MemoryAccessScope.DEVICE in {lhs, rhs}:
        return MemoryAccessScope.DEVICE
    if MemoryAccessScope.CHIP in {lhs, rhs}:
        return MemoryAccessScope.CHIP
    if MemoryAccessScope.BLOCK in {lhs, rhs}:
        return MemoryAccessScope.BLOCK
    return MemoryAccessScope.INFERRED


def _merge_effects(effects: tuple[MemoryEffect, ...]) -> MemoryEffect:
    if not effects:
        return MemoryEffect.WRITE
    result = effects[0]
    for value in effects[1:]:
        result = MemoryEffect(
            result.mode | value.mode,
            _merge_access_scope(result.scope, value.scope),
            result.kind if result.kind == value.kind else "direct",
            result.access_domain if result.access_domain == value.access_domain else MemoryAccessDomain(),
            result.access_partition if result.access_partition == value.access_partition else {},
            result.owner_access if result.owner_access == value.owner_access else MemoryOwnerAccess.PARTIAL_GROUP,
        )
    return result


def _mode_name(mode: MemoryAccessMode) -> str:
    if mode == MemoryAccessMode.READ:
        return "read"
    if mode == MemoryAccessMode.WRITE:
        return "write"
    return "read_write"


def _consumer_preserves_exclusive_blocks(source_type, result_type) -> bool:
    """Private E data is readable only by the blocks that publish it.

    An owner-local read effect describes coordinates within an allocation;
    it does not prove that every executing block owns a populated allocation.
    An E input feeding a non-E result therefore needs chip-wide backing.
    """
    if isinstance(source_type, TupleType):
        return all(_consumer_preserves_exclusive_blocks(field, result_type)
                   for field in source_type.fields)
    if not isinstance(source_type, DistributedType) or source_type.exclusive is None:
        return True
    exclusive = source_type.exclusive
    owners = exclusive.owner_coordinates or (0,) * len(exclusive.axes)
    required = {axis: owner for axis, owner in zip(exclusive.axes, owners, strict=True)
                if source_type.placement.is_physical_block_axis(axis)}
    if not required:
        return True
    if isinstance(result_type, TupleType):
        return bool(result_type.fields) and all(
            _consumer_preserves_exclusive_blocks(source_type, field)
            for field in result_type.fields)
    if (not isinstance(result_type, DistributedType)
            or result_type.placement != source_type.placement
            or result_type.exclusive is None):
        return False
    result_exclusive = result_type.exclusive
    result_owners = result_exclusive.owner_coordinates or (0,) * len(result_exclusive.axes)
    retained = dict(zip(result_exclusive.axes, result_owners, strict=True))
    return all(retained.get(axis) == owner for axis, owner in required.items())
