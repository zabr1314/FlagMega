# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Loop-carried synchronization, affine spans, ownership, alignment, and nested-For materialization."""

from dataclasses import replace

from flagmega import ir as fm
from flagmega.ir import DType, IRBuilder, make_buffer_plan, tensor_type
from flagmega.passes.tir.bufferize import plan_memory_synchronization


def carried_loop_module(trips=4):
    """Build a loop whose body reads, then overwrites, the carried value.

    The body's first kernel reads the carry and its last kernel writes it, so
    trip N's write is ordered against trip N+1's read only if the analysis
    treats the body as cyclic.
    """
    builder = IRBuilder(dialect="tir", stage="selected_tir")
    value_type = tensor_type(DType.FLOAT32, [1, 128])
    index_type = tensor_type(DType.INT64, [])

    iv = builder.var("iv", index_type, id="iv")
    carried = builder.var("carried", value_type, id="carried")
    consumed = builder.call("tir.kernel", [carried], value_type, id="body_read")
    produced = builder.call("tir.kernel", [consumed], value_type, id="body_write")
    builder.region("body", (iv, carried), (produced, ), iter_count=1)

    lower = builder.var("lower", index_type, id="lower")
    upper = builder.var("upper", index_type, id="upper")
    step = builder.var("step", index_type, id="step")
    seed = builder.var("seed", value_type, id="seed")
    loop = builder.call(
        "control.for",
        [lower, upper, step, seed],
        fm.TupleType((value_type, )),
        id="loop",
        attrs={"callee": "body", "iter_count": 1},
    )
    output = builder.call("builtin.get_item", [loop], value_type, id="output", attrs={"index": 0})
    builder.function("main", (lower, upper, step, seed), (output, ))
    return builder.build(entry="main")


def test_loop_body_orders_its_own_carried_write_against_the_next_trip():
    module = carried_loop_module()
    plan = make_buffer_plan(module)
    events = plan_memory_synchronization(module, plan).events
    wrap = [
        event for event in events
        if event.function == "body" and event.after == "body_write" and event.before == "body_read"
    ]
    assert wrap, ("The body's trailing write to the carry must be ordered against the "
                  f"next trip's read of it; planned events were {events!r}")
    # The pair spans the trip boundary either way round: the trailing write
    # must not land before the leading read of the same bytes, and the
    # leading read must see the previous trip's write.
    assert set(wrap[0].hazards) & {"WRITE->READ", "READ->WRITE"}


def test_loop_copy_accesses_preserve_affine_span_across_affine_pool_instantiation():
    """Loop-carry buffers in an affine pool must keep symbolic affine spans (not upper-bound offsets)."""
    from flagmega.ir import DimVar
    from flagmega.ir.bufferization.access_analysis import _affine_ranges_may_overlap, _node_accesses
    from flagmega.ir.bufferization.call_accesses import CallAccessResolver
    from flagmega.passes.tir.bufferize.plan_builder import plan_buffers
    from flagmega.targets.nvidia.capability import Sm90Capability
    from flagmega.targets.nvidia.memory import sm90_bufferization_options

    tokens = DimVar("tokens", 2, 128)
    dyn_type = tensor_type(DType.FLOAT32, (tokens, 64))
    index_type = tensor_type(DType.INT64, ())

    builder = IRBuilder(dialect="tir", stage="selected_tir")
    iv = builder.var("iv", index_type, id="iv")
    carried = builder.var("carried", dyn_type, id="carried")
    step_out = builder.call("tir.kernel", [carried], dyn_type, id="step_k")
    builder.region("body", (iv, carried), (step_out,), iter_count=1)

    l_lower = builder.var("l_lower", index_type, id="l_lower")
    l_upper = builder.var("l_upper", index_type, id="l_upper")
    l_step = builder.var("l_step", index_type, id="l_step")
    l_seed = builder.var("l_seed", dyn_type, id="l_seed")
    # Allocate a filler dynamic buffer in @layer so loop-carry staging sits at nonzero affine stride.
    filler = builder.call("tir.kernel", [l_seed], tensor_type(DType.FLOAT32, (tokens, 1024)), id="filler_k")
    loop = builder.call(
        "control.for", [l_lower, l_upper, l_step, l_seed],
        fm.TupleType((dyn_type,)), id="l_loop", attrs={"callee": "body", "iter_count": 1},
    )
    loop_out = builder.call("builtin.get_item", [loop], dyn_type, id="l_out", attrs={"index": 0})
    layer_out = builder.call("tir.kernel", [loop_out, filler], dyn_type, id="layer_join")
    builder.function("layer", (l_lower, l_upper, l_step, l_seed), (layer_out,))

    m_lower = builder.var("m_lower", index_type, id="m_lower")
    m_upper = builder.var("m_upper", index_type, id="m_upper")
    m_step = builder.var("m_step", index_type, id="m_step")
    m_seed = builder.var("m_seed", dyn_type, id="m_seed")
    m_pad = builder.call("tir.kernel", [m_seed], dyn_type, id="m_pad")
    call_layer = builder.call(
        "tir.call", [m_lower, m_upper, m_step, m_pad], dyn_type, id="call_layer", attrs={"callee": "layer"},
    )
    k_mix = builder.call("tir.kernel", [call_layer], tensor_type(DType.FLOAT32, (tokens, 1088)), id="k_mix")
    builder.function("main", (m_lower, m_upper, m_step, m_seed), (k_mix,))
    module = builder.build(entry="main")

    plan = plan_buffers(module, options=sm90_bufferization_options(Sm90Capability()))
    resolver = CallAccessResolver(module, plan, _node_accesses)
    loop_accesses = resolver._loop_copy_accesses("layer", module.node_map["l_loop"], plan.call_map["l_loop"])
    affine_loop_accesses = [a for a in loop_accesses if plan.buffer_map[a.buffer].mem_span.buffer.affine is not None]
    assert affine_loop_accesses, "Expected affine-placed loop-carry buffers in @layer"
    for acc in affine_loop_accesses:
        assert acc.affine_span is not None, f"Loop-carry access {acc.buffer!r} lost its affine_span"
        buf_affine = plan.buffer_map[acc.buffer].mem_span.buffer.affine
        assert acc.affine_span[0] == buf_affine.symbol
        assert acc.affine_span[2] == buf_affine.start_stride
        assert acc.affine_span[4] == buf_affine.size_stride

    # Instantiate @layer accesses into @main and confirm instantiated loop-carry spans compose affinely.
    main_accesses = resolver.instantiate("main", module.node_map["call_layer"], resolver._summary("layer"))
    instantiated_carries = [
        a for a in main_accesses
        if a.buffer in {acc.buffer for acc in affine_loop_accesses}
    ]
    assert instantiated_carries
    pool = plan.call_map["call_layer"].memory_pool_map["workspace"]
    assert pool.affine is not None
    checked_nonzero_stride = False
    for inst in instantiated_carries:
        buf_affine = plan.buffer_map[inst.buffer].mem_span.buffer.affine
        assert inst.affine_span is not None
        assert inst.affine_span[1] == pool.affine.start_base + buf_affine.start_base
        assert inst.affine_span[2] == pool.affine.start_stride + buf_affine.start_stride
        assert inst.affine_span[4] == buf_affine.size_stride
        if buf_affine.start_stride > 0:
            checked_nonzero_stride = True
            # Derive the true T=2 address independently from pool.affine + buf_affine (NOT from inst.affine_span):
            # a fixed probe covering [0, true_end_at_T2) sits strictly below inst.offset (evaluated at T=128)
            # and MUST still overlap inst.affine_span.
            true_t2_end = (
                pool.affine.start_at(2) + buf_affine.start_at(2) + buf_affine.size_at(2)
            )
            assert true_t2_end < inst.offset
            probe = (buf_affine.symbol, 0, 0, true_t2_end, 0)
            assert _affine_ranges_may_overlap(inst.affine_span, probe, inst.offset, inst.nbytes, 0, true_t2_end)
    assert checked_nonzero_stride, "Expected at least one affine loop-carry buffer with start_stride > 0"

    sync_plan = plan_memory_synchronization(module, plan)
    assert any(
        ev.function == "main" and ev.after == "call_layer" and ev.before == "k_mix"
        for ev in sync_plan.events
    )


def test_affine_callee_instantiation_into_static_caller_and_mismatched_symbols():
    """Static callers hosting affine callees and mismatched-symbol pairs must stay conservative at small T."""
    from flagmega.ir import DimVar
    from flagmega.ir.bufferization.access_analysis import _affine_ranges_may_overlap, _node_accesses
    from flagmega.ir.bufferization.call_accesses import CallAccessResolver
    from flagmega.ir.bufferization.physical_buffer import AffinePlacement
    from flagmega.passes.tir.bufferize.plan_builder import plan_buffers
    from flagmega.targets.nvidia.capability import Sm90Capability
    from flagmega.targets.nvidia.memory import sm90_bufferization_options

    # Direct fallback check: mismatched symbols (S1 vs S2) disjoint at max ([12800, 15360) vs [5120, 11264)),
    # yet overlapping at S1=1, S2=1 ([1024, 1280) vs [512, 2048)).
    assert _affine_ranges_may_overlap(
        ("S1", 0, 1024, 0, 256),
        ("S2", 0, 512, 1024, 512),
        12800, 2560,
        5120, 6144,
    )
    assert _affine_ranges_may_overlap(
        None,
        ("S1", 0, 512, 1024, 512),
        12800, 2560,
        5120, 6144,
    ) is False  # Both truly disjoint: [12800, 15360) vs [0, 11264).
    assert _affine_ranges_may_overlap(
        ("S1", 0, 256, 0, 256),
        None,
        32768, 32768,
        0, 4096,
    ) is True  # Affine span starts at 0 for T=0 and overlaps static [0, 4096) at small T.

    # Multi-symbol module: @layer uses only `tokens` (affine pool), while @main uses `tokens` + `kv_len` (static pool).
    tokens = DimVar("tokens", 2, 128)
    kv_len = DimVar("kv_len", 2, 64)
    tok_type = tensor_type(DType.FLOAT32, (tokens, 64))
    kv_type = tensor_type(DType.FLOAT32, (kv_len, 64))

    builder = IRBuilder(dialect="tir", stage="selected_tir")
    l_in = builder.var("l_in", tok_type, id="l_in")
    l_filler = builder.call("tir.kernel", [l_in], tensor_type(DType.FLOAT32, (tokens, 512)), id="l_filler")
    l_hi = builder.call("tir.kernel", [l_in], tok_type, id="l_hi")
    l_out = builder.call("tir.kernel", [l_hi, l_filler], tok_type, id="l_out")
    builder.function("layer", (l_in,), (l_out,))

    m_tok = builder.var("m_tok", tok_type, id="m_tok")
    m_kv = builder.var("m_kv", kv_type, id="m_kv")
    m_kv_tmp = builder.call("tir.kernel", [m_kv], kv_type, id="m_kv_tmp")
    call_layer = builder.call("tir.call", [m_tok], tok_type, id="call_layer", attrs={"callee": "layer"})
    m_after = builder.call("tir.kernel", [call_layer, m_kv_tmp], tok_type, id="m_after")
    builder.function("main", (m_tok, m_kv), (m_after,))
    module = builder.build(entry="main")

    plan = plan_buffers(module, options=sm90_bufferization_options(Sm90Capability()))
    pool = plan.call_map["call_layer"].memory_pool_map["workspace"]
    assert pool.affine is None, "Multi-symbol @main must allocate a static workspace pool"
    assert plan.buffer_map["l_hi"].mem_span.buffer.affine is not None

    resolver = CallAccessResolver(module, plan, _node_accesses)
    instantiated = resolver.instantiate("main", module.node_map["call_layer"], resolver._summary("layer"))
    hi_accesses = [a for a in instantiated if a.buffer == "l_hi"]
    assert hi_accesses
    buf_affine = plan.buffer_map["l_hi"].mem_span.buffer.affine
    assert buf_affine.start_stride > 0
    for acc in hi_accesses:
        assert acc.affine_span is None
        # Static caller instantiation must cover down to pool.offset + start_base (T=0), not T=128 upper bound.
        assert acc.offset == pool.offset + buf_affine.start_base
        assert acc.offset + acc.nbytes == pool.offset + plan.buffer_map["l_hi"].offset + plan.buffer_map["l_hi"].nbytes

    # Mismatched-symbol caller pool: mutate pool.affine to symbol "other_sym" and confirm conservative frame widening.
    mismatched_pool = replace(pool, affine=AffinePlacement("other_sym", 128, 64, 256, 32))
    mismatched_call = replace(plan.call_map["call_layer"], memory_pools=(mismatched_pool,))
    mismatched_plan = replace(
        plan,
        functions=tuple(
            replace(fn, calls=(mismatched_call,)) if fn.name == "main" else fn
            for fn in plan.functions
        ),
    )
    mismatched_resolver = CallAccessResolver(module, mismatched_plan, _node_accesses)
    widened = [
        a for a in mismatched_resolver.instantiate(
            "main", module.node_map["call_layer"], mismatched_resolver._summary("layer"),
        )
        if a.buffer == "l_hi"
    ]
    assert widened
    for acc in widened:
        assert acc.affine_span == ("other_sym", 128, 64, 256, 32)
        assert acc.offset == mismatched_pool.offset
        assert acc.nbytes == mismatched_pool.scope_bytes


def test_fixed_subspan_in_affine_pool_uses_subspan_size():
    """A fixed tir.buffer_subspan inside an affine pool must keep its subspan byte size, not parent size."""
    from flagmega.ir import DimVar
    from flagmega.ir.bufferization.access_analysis import _node_accesses
    from flagmega.ir.bufferization.call_accesses import CallAccessResolver
    from flagmega.passes.tir.bufferize.plan_builder import plan_buffers
    from flagmega.targets.nvidia.capability import Sm90Capability
    from flagmega.targets.nvidia.memory import sm90_bufferization_options

    tokens = DimVar("tokens", 2, 128)
    dyn_type = tensor_type(DType.FLOAT32, (tokens, 64))
    parent_type = tensor_type(DType.FLOAT32, (2, 64))
    slice_type = tensor_type(DType.FLOAT32, (1, 64))
    index_type = tensor_type(DType.INT64, ())

    builder = IRBuilder(dialect="tir", stage="selected_tir")
    iv = builder.var("iv", index_type, id="iv")
    carried = builder.var("carried", slice_type, id="carried")
    step_out = builder.call("tir.kernel", [carried], slice_type, id="step_k")
    builder.region("body", (iv, carried), (step_out,), iter_count=1)

    lower = builder.var("lower", index_type, id="lower")
    upper = builder.var("upper", index_type, id="upper")
    step = builder.var("step", index_type, id="step")
    dyn_in = builder.var("dyn_in", dyn_type, id="dyn_in")
    dyn_tmp = builder.call("tir.kernel", [dyn_in], dyn_type, id="dyn_tmp")
    parent = builder.call("tir.kernel", [dyn_tmp], parent_type, id="parent")
    sub = builder.call(
        "tir.buffer_subspan", [parent], slice_type, id="sub",
        attrs={"offsets": (1, 0), "shape": (1, 64)},
    )
    loop = builder.call(
        "control.for", [lower, upper, step, sub],
        fm.TupleType((slice_type,)), id="loop", attrs={"callee": "body", "iter_count": 1},
    )
    loop_out = builder.call("builtin.get_item", [loop], slice_type, id="loop_out", attrs={"index": 0})
    final_k = builder.call("tir.kernel", [sub, loop_out], slice_type, id="final_k")
    builder.function("main", (lower, upper, step, dyn_in), (final_k,))
    module = builder.build(entry="main")

    plan = plan_buffers(module, options=sm90_bufferization_options(Sm90Capability()))
    parent_affine = plan.buffer_map["parent"].mem_span.buffer.affine
    assert parent_affine is not None and parent_affine.size_base == 512 and parent_affine.size_stride == 0

    resolver = CallAccessResolver(module, plan, _node_accesses)
    loop_accesses = resolver._loop_copy_accesses("main", module.node_map["loop"], plan.call_map["loop"])
    initial_accesses = [a for a in loop_accesses if a.buffer == "sub"]
    assert initial_accesses
    for acc in initial_accesses:
        assert acc.affine_span == (parent_affine.symbol, parent_affine.start_base + 256, 0, 256, 0)

    bindings = dict(plan.function_map["main"].values)
    node_accesses = _node_accesses(module, plan, "main", module.node_map["final_k"], bindings)
    sub_node_accesses = [a for a in node_accesses if a.buffer == "sub"]
    assert sub_node_accesses
    for acc in sub_node_accesses:
        assert acc.affine_span == (parent_affine.symbol, parent_affine.start_base + 256, 0, 256, 0)


def test_control_for_accepts_fully_sharded_distributed_tensor_argument():
    """Passing a fully-sharded DistributedType kernel output into control.for must promote it to CANONICAL_GLOBAL."""
    from flagmega.ir import DistributedType, Placement, SBP

    placement = Placement((2, 2), "yx", "bb")
    sharded = DistributedType(
        tensor_type(DType.FLOAT32, (4, 16)),
        (SBP.split_contiguous((0,)), SBP.split_contiguous((1,))),
        placement,
    )
    index_type = tensor_type(DType.INT64, ())

    builder = IRBuilder(dialect="tir", stage="selected_tir")
    iv = builder.var("iv", index_type, id="iv")
    carried = builder.var("carried", sharded, id="carried")
    step = builder.call("tir.kernel", [carried], sharded, id="body_k")
    builder.region("body", (iv, carried), (step,), iter_count=1)

    lower = builder.var("lower", index_type, id="lower")
    upper = builder.var("upper", index_type, id="upper")
    stride = builder.var("stride", index_type, id="stride")
    seed = builder.var("seed", sharded, id="seed")
    produced = builder.call("tir.kernel", [seed], sharded, id="k0")
    viewed = builder.call("tir.buffer_view", [produced], sharded, id="v0")
    loop = builder.call(
        "control.for", [lower, upper, stride, viewed],
        fm.TupleType((sharded,)), id="loop", attrs={"callee": "body", "iter_count": 1},
    )
    output = builder.call("builtin.get_item", [loop], sharded, id="output", attrs={"index": 0})
    builder.function("main", (lower, upper, stride, seed), (output,))
    module = builder.build(entry="main")

    plan = make_buffer_plan(module)
    assert plan.buffer_map["k0"].distributed_storage_kind.value == "canonical_global"


def test_control_for_prevents_metadata_only_elision_of_structural_view():
    """A structural buffer view passed to both a metadata kernel operand and control.for must keep a binding."""
    from flagmega.passes.tir.bufferize.analysis.liveness import _metadata_only_structural_values

    value_type = tensor_type(DType.FLOAT32, (1, 128))
    index_type = tensor_type(DType.INT64, ())
    dispatch = fm.T.kernel_dispatch(
        semantic_op="test.meta_user",
        semantic_candidate="tir.meta_user",
        arguments=("meta",),
        outputs=("out",),
        semantic_attrs={},
        reads=(),
        writes=("out",),
    )
    meta_prim = fm.T.prim_function(
        "meta_kernel",
        "triton",
        (
            fm.T.prim_parameter("meta", value_type, fm.T.PrimParameterRole.METADATA),
            fm.T.prim_parameter("out", value_type, fm.T.PrimParameterRole.OUTPUT),
        ),
        fm.T.sequential((dispatch,)),
        fm.T.return_((fm.T.return_binding(fm.T.value_ref("out", value_type), "out"),)),
    )

    builder = IRBuilder(dialect="semantic_tir", stage="packaged_tir")
    builder.prim_function(meta_prim)
    iv = builder.var("iv", index_type, id="iv")
    carried = builder.var("carried", value_type, id="carried")
    body_k = builder.call("tir.kernel", [carried], value_type, id="body_k")
    builder.region("body", (iv, carried), (body_k,), iter_count=1)

    lower = builder.var("lower", index_type, id="lower")
    upper = builder.var("upper", index_type, id="upper")
    step = builder.var("step", index_type, id="step")
    seed = builder.var("seed", value_type, id="seed")
    view = builder.call("tir.buffer_view", [seed], value_type, id="shared_view", attrs={"alias_kind": "reshape"})
    meta_out = builder.call("tir.call", [view], value_type, id="meta_call", attrs={"callee": "meta_kernel"})
    loop = builder.call(
        "control.for", [lower, upper, step, view],
        fm.TupleType((value_type,)), id="loop", attrs={"callee": "body", "iter_count": 1},
    )
    loop_out = builder.call("builtin.get_item", [loop], value_type, id="loop_out", attrs={"index": 0})
    builder.function("main", (lower, upper, step, seed), (meta_out, loop_out))
    module = builder.build(entry="main")

    from flagmega.ir.core.graph_walk import function_nodes

    main_fn = module.function_map["main"]
    main_nodes = function_nodes(module, main_fn)
    assert "shared_view" not in _metadata_only_structural_values(module, main_nodes, main_fn)
    plan = make_buffer_plan(module)
    assert dict(plan.function_map["main"].values)["shared_view"]


def test_control_for_protects_loop_captures_and_live_initial_from_inplace_overwrite():
    """Loop-invariant captures (and forwarded helpers) and live initials must never be overwritten in place."""
    from flagmega.passes.tir.bufferize.analysis.call_input_ownership import non_consumable_parameters

    value_type = tensor_type(DType.BFLOAT16, (1, 128))
    index_type = tensor_type(DType.INT64, ())
    builder = IRBuilder(dialect="tir", stage="selected_tir")

    # Helper with an optional in-place add on its formal parameter.
    h_param = builder.var("h_param", value_type, id="h_param")
    h_out = builder.call("math.add", (h_param, h_param), value_type, id="h_out")
    builder.function("helper", (h_param,), (h_out,))

    # Loop body uses capture `cap` both directly in math.add and via @helper, and adds onto `carried`.
    iv = builder.var("iv", index_type, id="iv")
    carried = builder.var("carried", value_type, id="carried")
    cap = builder.var("cap", value_type, id="cap")
    cap_used = builder.call("tir.call", (cap,), value_type, id="cap_used", attrs={"callee": "helper"})
    next_carried = builder.call("math.add", (carried, cap_used), value_type, id="next_carried")
    builder.region("body", (iv, carried, cap), (next_carried,), iter_count=1)

    lower = builder.var("lower", index_type, id="lower")
    upper = builder.var("upper", index_type, id="upper")
    step = builder.var("step", index_type, id="step")
    seed_in = builder.var("seed_in", value_type, id="seed_in")
    # `cap_buf` is dead after the loop; only loop-capture protection keeps @helper from overwriting it on trip 0.
    cap_buf = builder.call("test.unary", (seed_in,), value_type, id="cap_buf")
    # `live_init` is also returned from main, so `carried` must not destructively alias its initial argument.
    live_init = builder.call("test.unary", (seed_in,), value_type, id="live_init")
    loop = builder.call(
        "control.for", [lower, upper, step, live_init, cap_buf],
        fm.TupleType((value_type,)), id="loop", attrs={"callee": "body", "iter_count": 1},
    )
    loop_out = builder.call("builtin.get_item", [loop], value_type, id="loop_out", attrs={"index": 0})
    builder.function("main", (lower, upper, step, seed_in), (loop_out, live_init))
    module = builder.build(entry="main")

    protected = non_consumable_parameters(module)
    assert "cap" in protected["body"]
    assert "carried" in protected["body"]
    assert "h_param" in protected["helper"]

    plan = make_buffer_plan(module)
    assert plan.function_map["helper"].result_aliases == ()
    assert not plan.buffer_map["h_param"].mem_span.may_alias(plan.buffer_map["h_out"].mem_span)
    assert not plan.buffer_map["cap_buf"].mem_span.may_alias(plan.buffer_map["next_carried"].mem_span)


def test_storage_alignment_propagates_across_control_for():
    """Alignment contracts inside a control.for body must propagate to caller inputs, captures, and loop results."""
    from flagmega.ir.bufferization.storage_alignment import storage_alignment_requirements

    value_type = tensor_type(DType.FLOAT32, (1, 128))
    index_type = tensor_type(DType.INT64, ())
    dispatch = fm.T.kernel_dispatch(
        semantic_op="math.add",
        semantic_candidate="tir.binary.aligned",
        arguments=("lhs", "rhs"),
        outputs=("out",),
        semantic_attrs={},
        reads=("lhs", "rhs"),
        writes=("out",),
    )
    aligned_prim = fm.T.prim_function(
        "aligned_add",
        "triton",
        (
            fm.T.prim_parameter("lhs", value_type, fm.T.PrimParameterRole.INPUT, alignment_bytes=128),
            fm.T.prim_parameter("rhs", value_type, fm.T.PrimParameterRole.INPUT, alignment_bytes=64),
            fm.T.prim_parameter("out", value_type, fm.T.PrimParameterRole.OUTPUT, alignment_bytes=128),
        ),
        fm.T.sequential((dispatch,)),
        fm.T.return_((fm.T.return_binding(fm.T.value_ref("out", value_type), "out"),)),
    )

    builder = IRBuilder(dialect="semantic_tir", stage="packaged_tir")
    builder.prim_function(aligned_prim)
    iv = builder.var("iv", index_type, id="iv")
    carried = builder.var("carried", value_type, id="carried")
    cap = builder.var("cap", value_type, id="cap")
    body_out = builder.call("tir.call", [carried, cap], value_type, id="body_out", attrs={"callee": "aligned_add"})
    builder.region("body", (iv, carried, cap), (body_out,), iter_count=1)

    lower = builder.var("lower", index_type, id="lower")
    upper = builder.var("upper", index_type, id="upper")
    step = builder.var("step", index_type, id="step")
    seed = builder.var("seed", value_type, id="seed")
    cap_in = builder.var("cap_in", value_type, id="cap_in")
    loop = builder.call(
        "control.for", [lower, upper, step, seed, cap_in],
        fm.TupleType((value_type,)), id="loop", attrs={"callee": "body", "iter_count": 1},
    )
    loop_out = builder.call("builtin.get_item", [loop], value_type, id="loop_out", attrs={"index": 0})
    builder.function("main", (lower, upper, step, seed, cap_in), (loop_out,))
    module = builder.build(entry="main")

    reqs = storage_alignment_requirements(module)
    assert reqs["seed"] == 128
    assert reqs["cap_in"] == 64
    assert reqs["loop_out"] == 128

    # End-to-end buffer planning at alignment=16 must preserve >=128B alignment across all loop-carry slots.
    from flagmega.passes.tir.bufferize.plan_builder import plan_buffers

    plan = plan_buffers(module, alignment=16)
    carry = plan.call_map["loop"].loop_carries[0]
    for slot_id in (carry.initial, carry.current, carry.staging, carry.yielded, carry.result):
        assert plan.buffer_map[slot_id].alignment >= 128, (
            f"Loop carry slot {slot_id!r} lost its 128-byte alignment contract: {plan.buffer_map[slot_id]}"
        )


def test_materialize_memory_synchronization_handles_wrap_around_from_nested_for():
    """End-to-end nested control.for wrap-around barriers with after=inner_loop must materialize and verify."""
    from flagmega.ir.tir.execution.execution import verify_execution_functions
    from flagmega.passes.tir.lowering.bind_prim_function_buffers import bind_prim_function_buffers
    from flagmega.passes.tir.lowering.materialize_execution_functions import materialize_execution_functions
    from flagmega.passes.tir.lowering.materialize_memory_synchronization import (
        materialize_memory_synchronization,
        memory_synchronization_from_execution_functions,
    )

    value_type = tensor_type(DType.FLOAT32, (1, 128))
    index_type = tensor_type(DType.INT64, ())
    dispatch = fm.T.kernel_dispatch(
        semantic_op="math.silu",
        semantic_candidate="tir.unary.scalar",
        arguments=("x",),
        outputs=("y",),
        semantic_attrs={},
        reads=("x",),
        writes=("y",),
    )
    unary_prim = fm.T.prim_function(
        "unary_k",
        "triton",
        (
            fm.T.prim_parameter("x", value_type, fm.T.PrimParameterRole.INPUT),
            fm.T.prim_parameter("y", value_type, fm.T.PrimParameterRole.OUTPUT),
        ),
        fm.T.sequential((dispatch,)),
        fm.T.return_((fm.T.return_binding(fm.T.value_ref("y", value_type), "y"),)),
    )

    builder = IRBuilder(dialect="semantic_tir", stage="packaged_tir")
    builder.prim_function(unary_prim)

    # Inner loop body: reads & writes its carried tensor.
    in_iv = builder.var("in_iv", index_type, id="in_iv")
    in_carried = builder.var("in_carried", value_type, id="in_carried")
    in_out = builder.call("tir.call", [in_carried], value_type, id="inner_k", attrs={"callee": "unary_k"})
    builder.region("inner_body", (in_iv, in_carried), (in_out,), iter_count=1)

    # Outer loop body: lead_k reads carried, then inner_loop produces the next outer carried value.
    out_iv = builder.var("out_iv", index_type, id="out_iv")
    out_carried = builder.var("out_carried", value_type, id="out_carried")
    out_lo = builder.call("builtin.scalar_const", [], index_type, id="out_lo", attrs={"value": 0})
    out_hi = builder.call("builtin.scalar_const", [], index_type, id="out_hi", attrs={"value": 2})
    out_st = builder.call("builtin.scalar_const", [], index_type, id="out_st", attrs={"value": 1})
    lead_out = builder.call("tir.call", [out_carried], value_type, id="lead_k", attrs={"callee": "unary_k"})
    inner_loop = builder.call(
        "control.for", [out_lo, out_hi, out_st, lead_out],
        fm.TupleType((value_type,)), id="inner_loop",
        attrs={"callee": "inner_body", "iter_count": 1, "effect_kind": "pure", "effect_resource": None},
    )
    inner_res = builder.call("builtin.get_item", [inner_loop], value_type, id="inner_res", attrs={"index": 0})
    builder.region("outer_body", (out_iv, out_carried), (inner_res,), iter_count=1)

    m_lo = builder.call("builtin.scalar_const", [], index_type, id="m_lo", attrs={"value": 0})
    m_hi = builder.call("builtin.scalar_const", [], index_type, id="m_hi", attrs={"value": 3})
    m_st = builder.call("builtin.scalar_const", [], index_type, id="m_st", attrs={"value": 1})
    seed = builder.var("seed", value_type, id="seed")
    outer_loop = builder.call(
        "control.for", [m_lo, m_hi, m_st, seed],
        fm.TupleType((value_type,)), id="outer_loop",
        attrs={"callee": "outer_body", "iter_count": 1, "effect_kind": "pure", "effect_resource": None},
    )
    final_out = builder.call("builtin.get_item", [outer_loop], value_type, id="final_out", attrs={"index": 0})
    builder.function("main", (seed,), (final_out,))
    module = fm.verify_module(builder.build(entry="main"))

    plan = make_buffer_plan(module)
    bound = bind_prim_function_buffers(module, plan=plan)
    allocated = fm.verify_module(
        replace(bound, stage="bufferized_tir", metadata={**bound.metadata, "buffer_plan": plan.to_data()})
    )
    scheduled = materialize_execution_functions(allocated)
    sync_plan = plan_memory_synchronization(allocated, plan)
    wrap_events = [
        ev for ev in sync_plan.events
        if ev.function == "outer_body" and ev.after == "inner_loop" and ev.before == "lead_k"
    ]
    assert wrap_events, f"Expected wrap-around barrier inner_loop->lead_k in outer_body; got {sync_plan.events!r}"

    materialized = materialize_memory_synchronization(scheduled, sync_plan)
    verify_execution_functions(materialized)
    recovered = memory_synchronization_from_execution_functions(materialized)
    assert any(
        (ev.function, ev.after, ev.before) == ("outer_body", "inner_loop", "lead_k")
        for ev in recovered.events
    )
