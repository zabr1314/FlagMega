# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega-on-GCU400 target registration and CPU-constructible compile.

The GCU400 capability is a compile-time contract: one Triton warp is one
physical thread, the hardware allows eight threads per block, and the target
further caps selected kernels at four warps. These tests do not need a GCU.
"""

import pytest

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.targets import get_target, target_names

TARGET_NAME = "enflame-gcu400"

# propose-tir emits the selected_tir_variants stage.
_PROPOSE_TIR_STAGE = "selected_tir_variants"


def _bf16_matmul_module() -> fm.IRModule:
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    value_type = fm.tensor_type("bfloat16", (1, 128))
    weight_type = fm.tensor_type("bfloat16", (128, 128))
    value = builder.var("value", value_type, id="value")
    weight = builder.weight("weight", weight_type, source="memory", key="weight", id="weight")
    projection = builder.call(
        "math.matmul",
        (value, weight),
        value_type,
        id="projection",
        attrs={"transpose_a": False, "transpose_b": True},
    )
    builder.function("main", (value, ), (projection, ))
    return builder.build(entry="main")


def test_enflame_target_is_registered():
    assert TARGET_NAME in target_names()


def test_enflame_target_constructs():
    target = get_target(TARGET_NAME)
    assert target.name == TARGET_NAME
    assert target.codegen_platform == "enflame"
    assert target.codegen_architecture == "gcu400"


def test_enflame_capability_roundtrip_and_limits():
    from flagmega.targets.enflame.capability import EnflameGcu400Capability

    capability = EnflameGcu400Capability()
    assert capability.clusters == 4
    assert capability.sips_per_cluster == 6
    assert capability.sip_count == 24
    assert capability.warp_size == 1
    assert capability.max_threads_per_block == 8
    assert capability.max_threads_per_sm == 8
    assert capability.max_registers_per_sm == 792 * 512 // 4
    assert capability.max_shared_memory_bytes == 896 * 1024
    assert capability.package_profile == "enflame_gcu400"
    assert capability.supports_int64
    assert capability.supports_uint64
    assert capability.supports_gcu_gemm
    assert capability.supports({"int64", "uint64", "gcu_gemm"})
    assert EnflameGcu400Capability.from_data(capability.to_data()) == capability
    assert EnflameGcu400Capability.from_data(capability.to_snapshot()) == capability


def test_enflame_bf16_matmul_reaches_propose_tir():
    module = Compiler(CompileOptions(target=TARGET_NAME)).compile(
        _bf16_matmul_module(), stop_after="propose-tir"
    ).module

    assert module.stage == _PROPOSE_TIR_STAGE

    points = list(module.selection_points)
    assert points, "propose-tir produced no selection points"
    for point in points:
        assert point.candidates, (
            f"selection point {point.id!r} has no capability-supported candidate"
        )


def test_enflame_implementation_model_enforces_four_warps_and_no_tma():
    from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
    from flagmega.targets.enflame.machine import EnflameGcu400Machine

    portable = portable_triton_implementation_model()
    assert any(
        (dict(impl.parameters).get("compute_num_warps") or 0) > 4
        for impl in portable.implementations
    )

    model = EnflameGcu400Machine(implementation_model=portable).triton_implementation_model()
    assert model.implementations
    for implementation in model.implementations:
        warps = dict(implementation.parameters).get("compute_num_warps")
        assert warps is None or warps <= 4
        assert not ({"tma", "mma_v3", "fp8_mma"} & set(implementation.requires))
        assert not implementation.facts.get("host_tensor_descriptor")


def test_enflame_capability_rejects_invalid_thread_limits():
    from flagmega.errors import IRSchemaError
    from flagmega.targets.enflame.capability import EnflameGcu400Capability

    with pytest.raises(IRSchemaError):
        EnflameGcu400Capability(max_threads_per_block=64, max_threads_per_sm=48)


def test_enflame_launch_plan_caps_warp_specialize_at_four():
    from types import SimpleNamespace

    from flagmega.targets.enflame.machine import EnflameGcu400Machine

    node = SimpleNamespace(
        id="warp_specialized",
        attrs={
            "facts": {"requires": ("warp_specialize",)},
            "parameters": {"compute_num_warps": 8},
        },
    )
    launch = EnflameGcu400Machine().plan_launch(None, (node,))
    assert launch["num_warps"] <= 4


def test_enflame_default_placement_is_one_dimensional():
    from flagmega.targets.enflame.machine import EnflameGcu400Machine

    placements = EnflameGcu400Machine().default_ftt_options().placements
    assert len(placements) == 1
    placement = placements[0]
    # A 2-D block mesh makes the planner emit grid_axis barriers, which GCU
    # does not implement. The extent follows the default full-card topology.
    assert tuple(placement.hierarchy) == (24,)
    assert placement.name == "x"
    assert placement.hierarchy_levels == "b"


def test_enflame_residual_card_placement_follows_capability():
    from flagmega.targets.enflame.capability import EnflameGcu400Capability
    from flagmega.targets.enflame.machine import EnflameGcu400Machine

    machine = EnflameGcu400Machine(
        EnflameGcu400Capability(clusters=2, sips_per_cluster=6))
    placement = machine.default_ftt_options().placements[0]
    assert tuple(placement.hierarchy) == (12,)
    assert machine.capability.sip_count == 12


def test_enflame_target_accepts_explicit_placement():
    target = get_target(TARGET_NAME)
    placed = target.with_placement(fm.Placement((24,), "x", "b"))
    assert placed is not target
    assert tuple(placed.options.placements[0].hierarchy) == (24,)
