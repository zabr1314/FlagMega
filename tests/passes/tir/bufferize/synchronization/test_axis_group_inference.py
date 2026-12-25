# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
from flagmega import ir as fm
from flagmega.ir.bufferization import (
    AllocationStrategy,
    MemoryAllocationScope,
    MemorySharingScope,
    MemorySpace,
)
from flagmega.passes.tir.bufferize import (
    BufferizationOptions,
    plan_memory_synchronization,
)


def _chip_workspace_options() -> BufferizationOptions:
    maximum = (1 << 31) - 1
    return BufferizationOptions((
        MemorySpace(
            "workspace",
            "device",
            64,
            maximum,
            AllocationStrategy.SAT,
            allocation_scope=MemoryAllocationScope.FUNCTION,
            sharing_scope=MemorySharingScope.CHIP,
        ),
        MemorySpace(
            "rdata",
            "readonly_device",
            64,
            maximum,
            AllocationStrategy.LINEAR,
            allocation_scope=MemoryAllocationScope.MODULE,
            sharing_scope=MemorySharingScope.CHIP,
        ),
        MemorySpace(
            "external",
            "external",
            1,
            maximum,
            AllocationStrategy.EXTERNAL,
            allocation_scope=MemoryAllocationScope.EXTERNAL,
            sharing_scope=MemorySharingScope.CHIP,
        ),
    ))


def _kernel(
        name: str,
        value_type: fm.IRType,
        input_effect: fm.MemoryEffect,
        *,
        requires: tuple[str, ...] = (),
        output_effect: fm.MemoryEffect = fm.MemoryEffect.WRITE,
) -> fm.PrimFunction:
    input_parameter = fm.PrimParameter("input", value_type, fm.PrimParameterRole.INPUT)
    output_parameter = fm.PrimParameter("result", value_type, fm.PrimParameterRole.OUTPUT)
    dispatch = fm.KernelDispatch(
        semantic_op=f"test.{name}",
        semantic_candidate=f"test.{name}",
        microkernel=fm.TIRMicroKernelSelection(
            f"test.{name}", "test", name, parameters={"family": "test", "variant": name},
            requires=requires,
        ),
        arguments=("input", ),
        outputs=("result", ),
        reads=("input", ),
        writes=("result", ),
        memory_effects=(("input", input_effect), ("result", output_effect)),
    )
    return fm.PrimFunction(
        name,
        "triton",
        (input_parameter, output_parameter),
        fm.Sequential((dispatch, )),
        fm.Return((fm.ReturnBinding(fm.ValueRef("result", value_type), "result"), )),
    )


def _typed_kernel(
    name: str,
    input_type: fm.IRType,
    output_type: fm.IRType,
) -> fm.PrimFunction:
    input_parameter = fm.PrimParameter("input", input_type, fm.PrimParameterRole.INPUT)
    output_parameter = fm.PrimParameter("result", output_type, fm.PrimParameterRole.OUTPUT)
    dispatch = fm.KernelDispatch(
        semantic_op=f"test.{name}",
        semantic_candidate=f"test.{name}",
        microkernel=fm.TIRMicroKernelSelection(
            f"test.{name}", "test", name, parameters={"family": "test", "variant": name},
        ),
        arguments=("input", ),
        outputs=("result", ),
        reads=("input", ),
        writes=("result", ),
        memory_effects=(
            ("input", fm.MemoryEffect.READ),
            ("result", fm.MemoryEffect.WRITE),
        ),
    )
    return fm.PrimFunction(
        name,
        "triton",
        (input_parameter, output_parameter),
        fm.Sequential((dispatch, )),
        fm.Return((fm.ReturnBinding(fm.ValueRef("result", output_type), "result"), )),
    )


def test_partial_owner_raw_uses_only_its_mesh_axis_group():
    placement = fm.Placement((8, 16), "yx", "bb")
    tensor = fm.tensor_type("float32", (1, 128))
    partial = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((1, ))),
        placement,
        partial=fm.SBP.partial((0, )),
    )
    producer = _kernel("producer", partial, fm.MemoryEffect.READ)
    consumer = _kernel("consumer", partial, fm.MemoryEffect.READ.across_partial_owners())
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", partial, id="source")
    produced = builder.call(
        "tir.call",
        (source, ),
        partial,
        id="produced",
        attrs={"callee": producer.name},
    )
    consumed = builder.call(
        "tir.call",
        (produced, ),
        partial,
        id="consumed",
        attrs={"callee": consumer.name},
    )
    builder.prim_function(producer)
    builder.prim_function(consumer)
    builder.function("main", (source, ), (consumed, ))
    module = builder.build(entry="main")

    plan = plan_memory_synchronization(
        module,
        fm.make_buffer_plan(module, options=_chip_workspace_options()),
    )

    assert len(plan.events) == 1
    event = plan.events[0]
    assert (event.after, event.before) == ("produced", "consumed")
    assert event.scope == "grid"
    assert event.axis_group_axes == (0, )


@pytest.mark.parametrize("axes,scope", [((0, ), "device"), ((0, 2), "device"), ((2, ), "grid")])
def test_partial_owner_visibility_follows_the_reduction_group(axes, scope):
    placement = fm.Placement((4, 8, 16), "cyx", "cbb")
    partial = fm.DistributedType(
        fm.tensor_type("float32", (1, )),
        (fm.SBP.broadcast(), ),
        placement,
        partial=fm.SBP.partial(axes),
    )
    producer = _kernel("producer", partial, fm.MemoryEffect.READ)
    consumer = _kernel("consumer", partial, fm.MemoryEffect.READ.across_partial_owners())
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", partial, id="source")
    produced = builder.call("tir.call", (source, ), partial, id="produced", attrs={"callee": producer.name})
    consumed = builder.call("tir.call", (produced, ), partial, id="consumed", attrs={"callee": consumer.name})
    builder.prim_function(producer)
    builder.prim_function(consumer)
    builder.function("main", (source, ), (consumed, ))
    module = builder.build(entry="main")

    plan = plan_memory_synchronization(module, fm.make_buffer_plan(module, options=_chip_workspace_options()))
    event, = (event for event in plan.events if event.after == "produced" and event.before == "consumed")
    assert event.scope == scope
    assert event.axis_group_axes == (() if scope == "device" else axes)


@pytest.mark.parametrize('producer_scope', (fm.MemoryAccessScope.INFERRED, fm.MemoryAccessScope.BLOCK))
def test_chip_barrier_retains_a_writer_needed_by_a_later_peer_read(producer_scope):
    """A local consumer cannot publish its producer to a later remote one."""
    placement = fm.Placement((4, 8, 16), "cyx", "cbb")
    value_type = fm.DistributedType(
        fm.tensor_type("float32", (1, 512)),
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1, 2), 1)),
        placement,
    )
    producer = _kernel("producer", value_type, fm.MemoryEffect.READ,
                       output_effect=fm.MemoryEffect(fm.MemoryAccessMode.WRITE, producer_scope))
    local = _kernel("local", value_type, fm.MemoryEffect(fm.MemoryAccessMode.READ, fm.MemoryAccessScope.CHIP))
    remote = _kernel("remote", value_type, fm.MemoryEffect(fm.MemoryAccessMode.READ, fm.MemoryAccessScope.DEVICE))
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", value_type, id="source")
    produced = builder.call("tir.call", (source, ), value_type, id="produced", attrs={"callee": producer.name})
    local_result = builder.call("tir.call", (produced, ), value_type, id="local_result", attrs={"callee": local.name})
    remote_result = builder.call("tir.call", (produced, ), value_type, id="remote_result",
                                 attrs={"callee": remote.name})
    for kernel in (producer, local, remote):
        builder.prim_function(kernel)
    builder.function("main", (source, ), (local_result, remote_result))
    module = builder.build(entry="main")
    sync = plan_memory_synchronization(module, fm.make_buffer_plan(module, options=_chip_workspace_options()))
    assert any(event.before == "local_result" and event.scope == "grid" for event in sync.events)
    assert any(event.before == "remote_result" and event.scope == "device" for event in sync.events)


def test_synchronized_local_kernel_does_not_widen_partial_owner_hazard():
    """Internal grid synchronization is not an all-owner publication effect."""

    placement = fm.Placement((8, 16), "yx", "bb")
    tensor = fm.tensor_type("float32", (1, 128))
    partial = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((1, ))),
        placement,
        partial=fm.SBP.partial((0, )),
    )
    producer = _kernel("synchronized_producer", partial, fm.MemoryEffect.READ)
    consumer = _kernel(
        "synchronized_consumer",
        partial,
        fm.MemoryEffect.READ.across_partial_owners(),
        requires=("cooperative_grid", "grid_sync"),
    )
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", partial, id="source")
    produced = builder.call(
        "tir.call",
        (source, ),
        partial,
        id="produced",
        attrs={"callee": producer.name},
    )
    consumed = builder.call(
        "tir.call",
        (produced, ),
        partial,
        id="consumed",
        attrs={"callee": consumer.name},
    )
    builder.prim_function(producer)
    builder.prim_function(consumer)
    builder.function("main", (source, ), (consumed, ))
    module = builder.build(entry="main")

    event = plan_memory_synchronization(
        module,
        fm.make_buffer_plan(module, options=_chip_workspace_options()),
    ).events[0]

    assert event.scope == "grid"
    assert event.axis_group_axes == (0, )


def test_sat_reuse_keeps_both_war_and_waw_pending_after_a_block_barrier():
    """Reading a dead view does not discharge its earlier chip-visible write."""

    placement = fm.Placement((8, 16), "yx", "bb")
    tensor = fm.tensor_type("float32", (1, 128))
    reader_type = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((1, ))),
        placement,
    )
    writer_type = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((1, 0))),
        placement,
    )
    scalar_type = fm.tensor_type("float32", ())
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", reader_type, id="source")
    resident = builder.call("tir.kernel", (source, ), reader_type, id="resident")
    observed = builder.call("tir.kernel", (resident, ), scalar_type, id="observed")
    one = builder.call("tir.scalar_const", (), scalar_type, id="one", attrs={"value": 1.0})
    reused = builder.call("tir.kernel", (one, ), writer_type, id="reused")
    result = builder.call("tir.kernel", (reused, ), writer_type, id="result")
    builder.function("main", (source, ), (observed, result))
    module = builder.build(entry="main")
    plan = fm.make_buffer_plan(module, options=_chip_workspace_options())

    assert plan.buffer_map["resident"].offset == plan.buffer_map["reused"].offset
    event = next(value for value in plan_memory_synchronization(module, plan).events if value.before == "reused")

    assert event.hazards == ("READ->WRITE", "WRITE->WRITE")
    assert event.scope == "grid"
    assert event.axis_group_axes == ()


def test_vector_reinterpret_prefix_coarsening_uses_removed_axis_group():
    """Granularity is compared in bytes across vector/scalar buffer views."""

    placement = fm.Placement((8, 16), "yx", "bb")
    vector_tensor = fm.tensor_type(fm.vector_type("bfloat16", (8, )), (1, 256))
    scalar_tensor = fm.tensor_type("bfloat16", (1, 2048))
    fine = fm.DistributedType(
        vector_tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1), 2)),
        placement,
    )
    fine_scalar = fm.DistributedType(
        scalar_tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1), 16)),
        placement,
    )
    coarse = fm.DistributedType(
        scalar_tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ), 256)),
        placement,
    )
    producer = _typed_kernel("vector_producer", fine, fine)
    consumer = _typed_kernel("coarse_consumer", coarse, coarse)
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", fine, id="source")
    produced = builder.call("tir.call", (source, ), fine, id="produced", attrs={"callee": producer.name})
    unpacked = builder.call(
        "tir.buffer_view",
        (produced, ),
        fine_scalar,
        id="unpacked",
        attrs={"alias_kind": "vector_reinterpret"},
    )
    coarse_view = builder.call(
        "distributed.sharded_view",
        (unpacked, ),
        coarse,
        id="coarse_view",
        attrs={"new_type": coarse},
    )
    consumed = builder.call(
        "tir.call",
        (coarse_view, ),
        coarse,
        id="consumed",
        attrs={"callee": consumer.name},
    )
    builder.prim_function(producer)
    builder.prim_function(consumer)
    builder.function("main", (source, ), (consumed, ))
    module = builder.build(entry="main")
    event = plan_memory_synchronization(
        module,
        fm.make_buffer_plan(module, options=_chip_workspace_options()),
    ).events[0]

    assert (event.after, event.before) == ("produced", "consumed")
    assert event.scope == "grid"
    assert event.axis_group_axes == (1, )


def test_vector_reinterpret_equivalent_split_does_not_widen_axis_group():
    """The same byte split expressed in vector/scalar units is one owner map."""

    placement = fm.Placement((8, 16), "yx", "bb")
    vector_tensor = fm.tensor_type(fm.vector_type("bfloat16", (8, )), (1, 256))
    scalar_tensor = fm.tensor_type("bfloat16", (1, 2048))
    vector_split = fm.DistributedType(
        vector_tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ), 32)),
        placement,
    )
    scalar_split = fm.DistributedType(
        scalar_tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ), 256)),
        placement,
    )
    producer = _typed_kernel("vector_split_producer", vector_split, vector_split)
    consumer = _typed_kernel("scalar_split_consumer", scalar_split, scalar_split)
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", vector_split, id="source")
    produced = builder.call("tir.call", (source, ), vector_split, id="produced", attrs={"callee": producer.name})
    unpacked = builder.call(
        "tir.buffer_view",
        (produced, ),
        scalar_split,
        id="unpacked",
        attrs={"alias_kind": "vector_reinterpret"},
    )
    consumed = builder.call(
        "tir.call",
        (unpacked, ),
        scalar_split,
        id="consumed",
        attrs={"callee": consumer.name},
    )
    builder.prim_function(producer)
    builder.prim_function(consumer)
    builder.function("main", (source, ), (consumed, ))
    module = builder.build(entry="main")
    event = plan_memory_synchronization(
        module,
        fm.make_buffer_plan(module, options=_chip_workspace_options()),
    ).events[0]

    assert event.scope == "grid"
    assert event.axis_group_axes == (1, )


def test_full_physical_axis_group_is_canonicalized_to_full_grid():
    placement = fm.Placement((8, ), "x", "b")
    tensor = fm.tensor_type("float32", (1, 128))
    partial = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ))),
        placement,
        partial=fm.SBP.partial((0, )),
    )
    producer = _kernel("producer_full", partial, fm.MemoryEffect.READ)
    consumer = _kernel(
        "consumer_full",
        partial,
        fm.MemoryEffect.READ.across_partial_owners(),
    )
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", partial, id="source")
    produced = builder.call(
        "tir.call",
        (source, ),
        partial,
        id="produced",
        attrs={"callee": producer.name},
    )
    consumed = builder.call(
        "tir.call",
        (produced, ),
        partial,
        id="consumed",
        attrs={"callee": consumer.name},
    )
    builder.prim_function(producer)
    builder.prim_function(consumer)
    builder.function("main", (source, ), (consumed, ))
    module = builder.build(entry="main")

    event = plan_memory_synchronization(
        module,
        fm.make_buffer_plan(module, options=_chip_workspace_options()),
    ).events[0]

    assert event.scope == "grid"
    assert event.axis_group_axes == ()


def _plan_sharded_view_raw(
    producer_type: fm.DistributedType,
    consumer_type: fm.DistributedType,
):
    producer = _typed_kernel("producer", producer_type, producer_type)
    consumer = _typed_kernel("consumer", consumer_type, consumer_type)
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", producer_type, id="source")
    produced = builder.call("tir.call", (source, ), producer_type, id="produced", attrs={"callee": producer.name})
    viewed = builder.call(
        "distributed.sharded_view",
        (produced, ),
        consumer_type,
        id="viewed",
        attrs={"new_type": consumer_type},
    )
    consumed = builder.call("tir.call", (viewed, ), consumer_type, id="consumed", attrs={"callee": consumer.name})
    builder.prim_function(producer)
    builder.prim_function(consumer)
    builder.function("main", (source, ), (consumed, ))
    module = builder.build(entry="main")
    return plan_memory_synchronization(
        module,
        fm.make_buffer_plan(module, options=_chip_workspace_options()),
    ).events[0]


def test_non_prefix_split_coarsening_falls_back_to_full_grid():
    """Dropping a major split axis (0, 1) -> (1,) requires full grid sync."""

    placement = fm.Placement((5, 16), "yx", "bb")
    tensor = fm.tensor_type("bfloat16", (1, 1280))
    producer_type = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1))), placement)
    consumer_type = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.split_contiguous((1, ))), placement)

    event = _plan_sharded_view_raw(producer_type, consumer_type)

    assert (event.after, event.before) == ("produced", "consumed")
    assert event.scope == "grid"
    assert event.axis_group_axes == ()


def test_reordered_split_axes_falls_back_to_full_grid():
    """Transposing split axis order (0, 1) -> (1, 0) cannot use a block barrier."""

    placement = fm.Placement((4, 8), "yx", "bb")
    tensor = fm.tensor_type("float32", (1, 128))
    producer_type = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1))), placement)
    consumer_type = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.split_contiguous((1, 0))), placement)

    event = _plan_sharded_view_raw(producer_type, consumer_type)

    assert event.scope == "grid"
    assert event.axis_group_axes == ()


@pytest.mark.parametrize(
    "producer_policy",
    [
        fm.SBP.split_block_cyclic((0, 1), 16),
        fm.SBP.split_contiguous((0, 1), 8),
    ],
)
def test_non_prefix_coarsening_distribution_falls_back_to_full_grid(producer_policy):
    """Block-cyclic or mismatched-granularity coarsening requires full grid sync."""

    placement = fm.Placement((8, 16), "yx", "bb")
    tensor = fm.tensor_type("bfloat16", (1, 2048))
    producer_type = fm.DistributedType(tensor, (fm.SBP.broadcast(), producer_policy), placement)
    consumer_type = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ), 256)), placement)

    event = _plan_sharded_view_raw(producer_type, consumer_type)

    assert event.scope == "grid"
    assert event.axis_group_axes == ()


def test_mesh_axis_reassigned_across_tensor_axes_falls_back_to_full_grid():
    """Moving a mesh axis between tensor dimensions requires full grid sync."""

    placement = fm.Placement((4, 8), "yx", "bb")
    tensor = fm.tensor_type("float32", (32, 32))
    producer_type = fm.DistributedType(
        tensor,
        (fm.SBP.split_contiguous((0, )), fm.SBP.split_contiguous((1, ))),
        placement,
    )
    consumer_type = fm.DistributedType(
        tensor,
        (fm.SBP.split_contiguous((1, )), fm.SBP.split_contiguous((0, ))),
        placement,
    )

    event = _plan_sharded_view_raw(producer_type, consumer_type)

    assert event.scope == "grid"
    assert event.axis_group_axes == ()


@pytest.mark.parametrize(
    ("producer_policy", "consumer_policy", "expected_axes"),
    [
        # Non-prefix refinement (1,) -> (0, 1): consumer (y, x) reads across x' != x.
        (fm.SBP.split_contiguous((1, )), fm.SBP.split_contiguous((0, 1)), ()),
        # Block-cyclic refinement (0,) -> (0, 1): cyclic producer spans different y' != y.
        (fm.SBP.split_block_cyclic((0, ), 16), fm.SBP.split_contiguous((0, 1), 16), ()),
        # Mismatched contiguous granularity refinement: 64 != 16 * 16.
        (fm.SBP.split_contiguous((0, ), 64), fm.SBP.split_contiguous((0, 1), 16), ()),
        # Valid contiguous prefix refinement: consumer (y, x) stays inside producer y.
        (fm.SBP.split_contiguous((0, ), 256), fm.SBP.split_contiguous((0, 1), 16), (1, )),
    ],
)
def test_split_refinement_axis_group_soundness(producer_policy, consumer_policy, expected_axes):
    """Refinement narrows only when the producer forms an exact contiguous prefix."""

    placement = fm.Placement((8, 16), "yx", "bb")
    tensor = fm.tensor_type("bfloat16", (1, 2048))
    producer_type = fm.DistributedType(tensor, (fm.SBP.broadcast(), producer_policy), placement)
    consumer_type = fm.DistributedType(tensor, (fm.SBP.broadcast(), consumer_policy), placement)

    event = _plan_sharded_view_raw(producer_type, consumer_type)

    assert event.scope == "grid"
    assert event.axis_group_axes == expected_axes


def test_war_non_prefix_coarsening_falls_back_to_full_grid():
    """WAR dual of non-prefix refinement cannot narrow to the dropped major axis."""

    from flagmega.ir.bufferization.access_analysis import _Access, _hazard_requirement

    placement = fm.Placement((5, 16), "yx", "bb")
    tensor = fm.tensor_type("bfloat16", (1, 1280))
    reader_type = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1))), placement)
    writer_type = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.split_contiguous((1, ))), placement)
    read = _Access(
        node="reader",
        buffer="buf_a",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=2560,
        mode="read",
        distributed_type=reader_type,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.READ,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )
    write = _Access(
        node="writer",
        buffer="buf_b",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=2560,
        mode="write",
        distributed_type=writer_type,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.WRITE,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )

    scope, axes, _ = _hazard_requirement(read, write)

    assert scope == "grid"
    assert axes == ()


def test_partial_exclusive_synchronizes_non_exclusive_block_axes():
    """E on a subset of block axes only exempts those exclusive axes."""

    placement = fm.Placement((4, 8), "yx", "bb")
    tensor = fm.tensor_type("float32", (1, 128))
    partial_exclusive = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.broadcast()),
        placement,
        exclusive=fm.SBP.exclusive((0, )),
    )
    full_exclusive = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.broadcast()),
        placement,
        exclusive=fm.SBP.exclusive((0, 1)),
    )

    def _plan_same_type(value_type):
        producer = _typed_kernel("e_prod", value_type, value_type)
        consumer = _typed_kernel("e_cons", value_type, value_type)
        builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
        source = builder.var("source", value_type, id="source")
        produced = builder.call("tir.call", (source, ), value_type, id="produced", attrs={"callee": producer.name})
        consumed = builder.call("tir.call", (produced, ), value_type, id="consumed", attrs={"callee": consumer.name})
        builder.prim_function(producer)
        builder.prim_function(consumer)
        builder.function("main", (source, ), (consumed, ))
        module = builder.build(entry="main")
        return plan_memory_synchronization(
            module,
            fm.make_buffer_plan(module, options=_chip_workspace_options()),
        ).events[0]

    partial_event = _plan_same_type(partial_exclusive)
    assert partial_event.scope == "grid"
    assert partial_event.axis_group_axes == (1, )

    full_event = _plan_same_type(full_exclusive)
    assert full_event.scope == "block"
    assert full_event.axis_group_axes == ()


def test_reused_canonical_buffer_with_different_shape_cannot_keep_block_proof():
    """Identical SBP policies on different tensor extents map different bytes."""

    from flagmega.ir.bufferization.access_analysis import _Access, _conflict_requirement

    placement = fm.Placement((2, 4), "yx", "bb")
    big = fm.DistributedType(
        fm.tensor_type("bfloat16", (1, 128)),
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1))),
        placement,
    )
    small = fm.DistributedType(
        fm.tensor_type("bfloat16", (1, 64)),
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, 1))),
        placement,
    )
    read_big = _Access(
        node="reader",
        buffer="buf_big",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=256,
        mode="read",
        distributed_type=big,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.READ,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )
    write_small = _Access(
        node="writer",
        buffer="buf_small",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=128,
        mode="write",
        distributed_type=small,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.WRITE,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )

    scope, axes = _conflict_requirement([(read_big, write_small)])
    assert scope == "grid"
    assert axes == ()

    # Same byte size (4096B) but changed row stride ((8, 128) vs (16, 64)):
    # axis 0 retains the same 512B slab per y, while axis 1 changes ownership.
    placement_2d = fm.Placement((8, 16), "yx", "bb")
    wide = fm.DistributedType(
        fm.tensor_type("float32", (8, 128)),
        (fm.SBP.split_contiguous((0, )), fm.SBP.split_contiguous((1, ))),
        placement_2d,
    )
    tall = fm.DistributedType(
        fm.tensor_type("float32", (16, 64)),
        (fm.SBP.split_contiguous((0, )), fm.SBP.split_contiguous((1, ))),
        placement_2d,
    )
    read_wide = _Access(
        node="reader_2d",
        buffer="buf_wide",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=4096,
        mode="read",
        distributed_type=wide,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.READ,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )
    write_tall = _Access(
        node="writer_2d",
        buffer="buf_tall",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=4096,
        mode="write",
        distributed_type=tall,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.WRITE,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )

    scope_2d, axes_2d = _conflict_requirement([(read_wide, write_tall)])
    assert scope_2d == "grid"
    assert axes_2d == (1, )


def test_compact_per_chip_broadcast_and_backing_type_soundness():
    """COMPACT_PER_CHIP syncs broadcast block axes and respects backing types."""

    from dataclasses import replace

    from flagmega.ir.bufferization.access_analysis import _Access, _conflict_requirement

    # P0-1 E2E: COMPACT_PER_CHIP allocates slots by block_owner_axes only, so
    # broadcast block axes share physical bytes and must synchronize.
    placement = fm.Placement((2, 4, 8), "cyx", "cbb")
    tensor = fm.tensor_type("float32", (1, 128))
    sharded_x = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((2, ))),
        placement,
        partial=fm.SBP.partial((0, )),
    )
    all_broadcast = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.broadcast()),
        placement,
        partial=fm.SBP.partial((0, )),
    )
    chip_opts = replace(_chip_workspace_options(), rdata_chip_sharding=True)
    for dt, expected_axes in ((sharded_x, (1, )), (all_broadcast, ())):
        producer = _typed_kernel("cpc_prod", dt, dt)
        consumer = _typed_kernel("cpc_cons", dt, dt)
        builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
        source = builder.var("source", dt, id="source")
        produced = builder.call("tir.call", (source, ), dt, id="produced", attrs={"callee": producer.name})
        consumed = builder.call("tir.call", (produced, ), dt, id="consumed", attrs={"callee": consumer.name})
        builder.prim_function(producer)
        builder.prim_function(consumer)
        builder.function("main", (source, ), (consumed, ))
        module = builder.build(entry="main")
        plan = fm.make_buffer_plan(module, options=chip_opts)
        assert plan.buffer_map["produced"].distributed_storage_kind is fm.DistributedBufferStorageKind.COMPACT_PER_CHIP
        event = plan_memory_synchronization(module, plan).events[0]
        assert event.scope == "grid"
        assert event.axis_group_axes == expected_axes

    # P0-2: Transposed COMPACT_PER_CHIP backing types under the same semantic
    # DistributedType must fall back to full grid, while matching backing
    # types preserve the narrow barrier on the newly refined axis.
    placement_2d = fm.Placement((2, 4, 4), "cyx", "cbb")
    t4x4 = fm.tensor_type("float32", (4, 4))
    dt_xy = fm.DistributedType(
        t4x4,
        (fm.SBP.split_contiguous((1, )), fm.SBP.split_contiguous((2, ))),
        placement_2d,
        partial=fm.SBP.partial((0, )),
    )
    backing_y = fm.DistributedType(
        t4x4,
        (fm.SBP.split_contiguous((1, )), fm.SBP.broadcast()),
        placement_2d,
        partial=fm.SBP.partial((0, )),
    )
    backing_x = fm.DistributedType(
        t4x4,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((2, ))),
        placement_2d,
        partial=fm.SBP.partial((0, )),
    )

    def _cpc_access(node, buf, dt, mode, effect, backing=None):
        return _Access(
            node=node,
            buffer=buf,
            storage="workspace",
            physical_id="main:workspace",
            offset=0,
            nbytes=64,
            mode=mode,
            distributed_type=dt,
            distributed_storage_kind=fm.DistributedBufferStorageKind.COMPACT_PER_CHIP,
            effect=effect,
            access_partition=("whole", None),
            is_reference=False,
            requires_full_chip=False,
            sharing_scope=MemorySharingScope.CHIP,
            owner_stride_bytes=16,
            distributed_backing_type=backing,
        )

    read_b1 = _cpc_access("r1", "b1", dt_xy, "read", fm.MemoryEffect.READ, backing_y)
    write_b2 = _cpc_access("w2", "b2", dt_xy, "write", fm.MemoryEffect.WRITE, backing_x)
    assert _conflict_requirement([(read_b1, write_b2)]) == ("grid", ())

    write_parent = _cpc_access("w1", "b1", backing_y, "write", fm.MemoryEffect.WRITE, None)
    read_subview = _cpc_access("r1", "v1", dt_xy, "read", fm.MemoryEffect.READ, backing_y)
    assert _conflict_requirement([(write_parent, read_subview)]) == ("grid", (2, ))


@pytest.mark.parametrize(
    "stage0",
    [
        fm.SplitStage.contiguous((0, ), 10),
        fm.SplitStage.block_cyclic((0, ), 3),
    ],
)
def test_multistage_none_granularity_coarsening_falls_back_to_full_grid(stage0):
    """Later-stage granularity=None uses ceil_div on ragged parents and must not narrow."""

    placement = fm.Placement((2, 2, 2), "zyx", "bbb")
    tensor = fm.tensor_type("float32", (1, 16))
    fine = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split(stage0, fm.SplitStage.contiguous((1, 2)))),
        placement,
    )
    coarse = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split(stage0, fm.SplitStage.contiguous((1, )))),
        placement,
    )
    coarsened = _plan_sharded_view_raw(fine, coarse)
    assert coarsened.scope == "grid"
    assert coarsened.axis_group_axes == ()

    refined = _plan_sharded_view_raw(coarse, fine)
    assert refined.scope == "grid"
    assert refined.axis_group_axes == ()


def test_multistage_none_granularity_vector_reinterpret_falls_back_to_full_grid():
    """ceil_div on stage >= 1 differs across vector vs scalar element counts."""

    placement = fm.Placement((2, 2, 2), "zyx", "bbb")
    vec_tensor = fm.tensor_type(fm.vector_type("bfloat16", (4, )), (1, 16))
    scalar_tensor = fm.tensor_type("bfloat16", (1, 64))
    vec_type = fm.DistributedType(
        vec_tensor,
        (fm.SBP.broadcast(), fm.SBP.split(fm.SplitStage.contiguous((1, ), 9), fm.SplitStage.contiguous((2, )))),
        placement,
    )
    scalar_type = fm.DistributedType(
        scalar_tensor,
        (fm.SBP.broadcast(), fm.SBP.split(fm.SplitStage.contiguous((1, ), 36), fm.SplitStage.contiguous((2, )))),
        placement,
    )
    producer = _typed_kernel("vec_ms_prod", vec_type, vec_type)
    consumer = _typed_kernel("scalar_ms_cons", scalar_type, scalar_type)
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", vec_type, id="source")
    produced = builder.call("tir.call", (source, ), vec_type, id="produced", attrs={"callee": producer.name})
    unpacked = builder.call(
        "tir.buffer_view",
        (produced, ),
        scalar_type,
        id="unpacked",
        attrs={"alias_kind": "vector_reinterpret"},
    )
    consumed = builder.call("tir.call", (unpacked, ), scalar_type, id="consumed", attrs={"callee": consumer.name})
    builder.prim_function(producer)
    builder.prim_function(consumer)
    builder.function("main", (source, ), (consumed, ))
    module = builder.build(entry="main")
    event = plan_memory_synchronization(
        module,
        fm.make_buffer_plan(module, options=_chip_workspace_options()),
    ).events[0]

    assert event.scope == "grid"
    assert event.axis_group_axes == ()


def test_exclusive_transitions_respect_broadcast_chip_and_hazard_guards():
    """Partial/chip E transitions must sync non-exclusive axes and honor guards."""

    from flagmega.ir.bufferization.access_analysis import _Access, _conflict_requirement

    placement_2d = fm.Placement((4, 8), "yx", "bb")
    tensor = fm.tensor_type("float32", (1, 128))
    e0 = fm.DistributedType(
        tensor, (fm.SBP.broadcast(), fm.SBP.broadcast()), placement_2d, exclusive=fm.SBP.exclusive((0, ), (0, )),
    )
    e0_alt = fm.DistributedType(
        tensor, (fm.SBP.broadcast(), fm.SBP.broadcast()), placement_2d, exclusive=fm.SBP.exclusive((0, ), (1, )),
    )
    e01_a = fm.DistributedType(
        tensor, (fm.SBP.broadcast(), fm.SBP.broadcast()), placement_2d, exclusive=fm.SBP.exclusive((0, 1), (0, 0)),
    )
    e01_b = fm.DistributedType(
        tensor, (fm.SBP.broadcast(), fm.SBP.broadcast()), placement_2d, exclusive=fm.SBP.exclusive((0, 1), (0, 1)),
    )
    broad = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.broadcast()), placement_2d)

    # E(0) -> B and E(0)@0 -> E(0)@1 share axis 1 in canonical storage -> full grid.
    ev_e0_to_b = _plan_sharded_view_raw(e0, broad)
    assert (ev_e0_to_b.scope, ev_e0_to_b.axis_group_axes) == ("grid", ())
    ev_e0_to_alt = _plan_sharded_view_raw(e0, e0_alt)
    assert (ev_e0_to_alt.scope, ev_e0_to_alt.axis_group_axes) == ("grid", ())
    # E(0, 1)@[0, 0] -> E(0, 1)@[0, 1] keeps axis 0 fixed -> narrows to (1,).
    ev_e01_swap = _plan_sharded_view_raw(e01_a, e01_b)
    assert (ev_e01_swap.scope, ev_e01_swap.axis_group_axes) == ("grid", (1, ))

    # 3D E(0, 1) -> E(0) keeps axis 0 fixed, must sync both 1 and 2 (not (0, 1)).
    placement_3d = fm.Placement((2, 4, 8), "zyx", "bbb")
    e01_3d = fm.DistributedType(
        tensor, (fm.SBP.broadcast(), fm.SBP.broadcast()), placement_3d, exclusive=fm.SBP.exclusive((0, 1)),
    )
    e0_3d = fm.DistributedType(
        tensor, (fm.SBP.broadcast(), fm.SBP.broadcast()), placement_3d, exclusive=fm.SBP.exclusive((0, )),
    )
    ev_3d = _plan_sharded_view_raw(e01_3d, e0_3d)
    assert (ev_3d.scope, ev_3d.axis_group_axes) == ("grid", (1, 2))

    # Chip-axis E(c) -> B must never return non-block axis (0,) as a grid axis group.
    placement_chip = fm.Placement((2, 4, 8), "cyx", "cbb")
    e_chip = fm.DistributedType(
        tensor, (fm.SBP.broadcast(), fm.SBP.broadcast()), placement_chip, exclusive=fm.SBP.exclusive((0, )),
    )
    b_chip = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.broadcast()), placement_chip)
    write_chip = _Access(
        node="w_chip",
        buffer="buf_chip",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=512,
        mode="write",
        distributed_type=e_chip,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.WRITE,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )
    read_chip = _Access(
        node="r_chip",
        buffer="buf_chip",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=512,
        mode="read",
        distributed_type=b_chip,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.READ,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )
    assert _conflict_requirement([(write_chip, read_chip)]) == ("grid", ())

    # Collective / WAW / shifted-offset hazards cannot be narrowed by E transitions.
    write_e = _Access(
        node="w_e",
        buffer="buf_1",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=512,
        mode="write",
        distributed_type=e01_a,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.WRITE,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=True,
        sharing_scope=MemorySharingScope.CHIP,
    )
    write_b_shifted = _Access(
        node="w_b",
        buffer="buf_2",
        storage="workspace",
        physical_id="main:workspace",
        offset=64,
        nbytes=512,
        mode="write",
        distributed_type=e01_b,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.WRITE,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )
    assert _conflict_requirement([(write_e, write_b_shifted)]) == ("grid", ())


def test_non_default_layout_and_chip_compact_local_fall_back_to_full_grid():
    """Non-default layouts across distinct shapes and chip-scoped COMPACT_LOCAL cannot narrow."""

    from flagmega.ir.bufferization.access_analysis import _Access, _conflict_requirement

    placement = fm.Placement((4, 4), "yx", "bb")
    col_major = fm.TensorLayout(order=(1, 0))
    lhs_dt = fm.DistributedType(
        fm.tensor_type("float32", (8, 16), layout=col_major),
        (fm.SBP.split_contiguous((0, )), fm.SBP.split_contiguous((1, ))),
        placement,
    )
    rhs_dt = fm.DistributedType(
        fm.tensor_type("float32", (16, 8), layout=col_major),
        (fm.SBP.split_contiguous((0, )), fm.SBP.split_contiguous((1, ))),
        placement,
    )
    read_col = _Access(
        node="r_col",
        buffer="b_lhs",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=512,
        mode="read",
        distributed_type=lhs_dt,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.READ,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )
    write_col = _Access(
        node="w_col",
        buffer="b_rhs",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=512,
        mode="write",
        distributed_type=rhs_dt,
        distributed_storage_kind=fm.DistributedBufferStorageKind.CANONICAL_GLOBAL,
        effect=fm.MemoryEffect.WRITE,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )
    assert _conflict_requirement([(read_col, write_col)]) == ("grid", ())

    compact_local_w = _Access(
        node="w_cl",
        buffer="b_cl",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=512,
        mode="write",
        distributed_type=lhs_dt,
        distributed_storage_kind=fm.DistributedBufferStorageKind.COMPACT_LOCAL,
        effect=fm.MemoryEffect.WRITE,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )
    compact_local_r = _Access(
        node="r_cl",
        buffer="b_cl",
        storage="workspace",
        physical_id="main:workspace",
        offset=0,
        nbytes=512,
        mode="read",
        distributed_type=lhs_dt,
        distributed_storage_kind=fm.DistributedBufferStorageKind.COMPACT_LOCAL,
        effect=fm.MemoryEffect.READ,
        access_partition=("whole", None),
        is_reference=False,
        requires_full_chip=False,
        sharing_scope=MemorySharingScope.CHIP,
    )
    assert _conflict_requirement([(compact_local_w, compact_local_r)]) == ("grid", ())


def test_prefix_coarsening_and_refinement_with_symbolic_trailing_dim_preserve_narrow_group():
    """Identical tensors with symbolic trailing dims still narrow valid prefix transitions."""

    placement = fm.Placement((8, 16), "yx", "bb")
    tensor = fm.tensor_type("float32", (128, fm.dim("S", 1, 64)))
    fine = fm.DistributedType(tensor, (fm.SBP.split_contiguous((0, 1), 1), fm.SBP.broadcast()), placement)
    coarse = fm.DistributedType(tensor, (fm.SBP.split_contiguous((0, ), 16), fm.SBP.broadcast()), placement)

    coarsened = _plan_sharded_view_raw(fine, coarse)
    assert (coarsened.scope, coarsened.axis_group_axes) == ("grid", (1, ))

    refined = _plan_sharded_view_raw(coarse, fine)
    assert (refined.scope, refined.axis_group_axes) == ("grid", (1, ))


def test_intra_call_aliased_views_preserve_distinct_distributed_types():
    """Reading a parent buffer and its narrower subview in one call keeps both owner maps."""

    from dataclasses import replace

    placement = fm.Placement((2, 4, 4), "cyx", "cbb")
    tensor = fm.tensor_type("float32", (4, 4))
    partial = fm.SBP.partial((0, ))
    b1 = fm.DistributedType(
        tensor,
        (fm.SBP.split_contiguous((1, )), fm.SBP.broadcast()),
        placement,
        partial=partial,
    )
    dt_xy = fm.DistributedType(
        tensor,
        (fm.SBP.split_contiguous((1, )), fm.SBP.split_contiguous((2, ))),
        placement,
        partial=partial,
    )
    k_init = _typed_kernel("k_init", b1, b1)
    k_write_sub = fm.PrimFunction(
        "k_write_sub",
        "triton",
        (
            fm.PrimParameter("buf", dt_xy, fm.PrimParameterRole.INPUT),
            fm.PrimParameter("result", dt_xy, fm.PrimParameterRole.OUTPUT),
        ),
        fm.Sequential((
            fm.KernelDispatch(
                semantic_op="test.k_write_sub",
                semantic_candidate="test.k_write_sub",
                microkernel=fm.TIRMicroKernelSelection(
                    "test.k_write_sub", "test", "k_write_sub", parameters={"family": "test", "variant": "k_write_sub"},
                ),
                arguments=("buf", ),
                outputs=("result", ),
                reads=(),
                writes=("buf", "result"),
                memory_effects=(("buf", fm.MemoryEffect.WRITE), ("result", fm.MemoryEffect.WRITE)),
            ),
        )),
        fm.Return((fm.ReturnBinding(fm.ValueRef("result", dt_xy), "result"), )),
    )
    k_read_both = fm.PrimFunction(
        "k_read_both",
        "triton",
        (
            fm.PrimParameter("parent", b1, fm.PrimParameterRole.INPUT),
            fm.PrimParameter("sub", dt_xy, fm.PrimParameterRole.INPUT),
            fm.PrimParameter("result", b1, fm.PrimParameterRole.OUTPUT),
        ),
        fm.Sequential((
            fm.KernelDispatch(
                semantic_op="test.k_read_both",
                semantic_candidate="test.k_read_both",
                microkernel=fm.TIRMicroKernelSelection(
                    "test.k_read_both", "test", "k_read_both", parameters={"family": "test", "variant": "k_read_both"},
                ),
                arguments=("parent", "sub"),
                outputs=("result", ),
                reads=("parent", "sub"),
                writes=("result", ),
                memory_effects=(
                    ("parent", fm.MemoryEffect.READ),
                    ("sub", fm.MemoryEffect.READ),
                    ("result", fm.MemoryEffect.WRITE),
                ),
            ),
        )),
        fm.Return((fm.ReturnBinding(fm.ValueRef("result", b1), "result"), )),
    )
    builder = fm.IRBuilder(dialect="tir", stage="selected_tir")
    source = builder.var("source", b1, id="source")
    w0 = builder.call("tir.call", (source, ), b1, id="w0", attrs={"callee": k_init.name})
    v1 = builder.call("distributed.sharded_view", (w0, ), dt_xy, id="v1", attrs={"new_type": dt_xy})
    w1 = builder.call("tir.call", (v1, ), dt_xy, id="w1", attrs={"callee": k_write_sub.name})
    r2 = builder.call("tir.call", (w0, v1), b1, id="r2", attrs={"callee": k_read_both.name})
    for kernel in (k_init, k_write_sub, k_read_both):
        builder.prim_function(kernel)
    builder.function("main", (source, ), (w1, r2))
    module = builder.build(entry="main")
    chip_opts = replace(_chip_workspace_options(), rdata_chip_sharding=True)
    plan = fm.make_buffer_plan(module, options=chip_opts)
    sync = plan_memory_synchronization(module, plan)
    event = next(ev for ev in sync.events if ev.after == "w1" and ev.before == "r2")
    assert event.scope == "grid"
    assert event.axis_group_axes == (2, )
