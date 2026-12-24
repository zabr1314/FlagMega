# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check grouped-stream Q4_0 lowering and Ascend device numerics."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import pytest


BENCHMARK = (
    Path(__file__).resolve().parents[2]
    / "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_s2_g003_unit3_hc_prologue.py"
)
SPEC = spec_from_file_location("ascend_hc_prologue_benchmark", BENCHMARK)
bench = module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


@pytest.fixture(scope="module")
def prologue(tmp_path_factory):
    pytest.importorskip("gguf")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)

    def build(label, **options):
        directory = tmp_path_factory.mktemp(label)
        job = directory / "optimize" / "jobs" / "regression"
        job.mkdir(parents=True)
        with pytest.MonkeyPatch.context() as env:
            env.setenv("FLAGMEGA_JOB_DIR", str(job))
            artifact = bench.compile_prologue(directory, residual=True, **options)
        return directory, artifact

    return build


@pytest.fixture(scope="module")
def fused_prologue(prologue):
    return prologue("hc-cofused", cofusion=True)


@pytest.fixture(scope="module")
def default_prologue(prologue):
    return prologue("hc-decoupled")


def test_ascend_hc_prologue_lowers_to_two_full_vector_grids(fused_prologue):
    from flagmega import ir

    directory, artifact = fused_prologue
    formed = ir.load_module(directory / "formed.py")
    ops = {node.op for node in formed.nodes}
    assert {"nn.hc_norm_down_gate", "nn.hc_up_collapse"} <= ops
    assert "math.block_scaled_matmul" not in ops
    assert "nn.hc_pre_collapse" not in ops
    down = next(node for node in formed.nodes if node.op == "nn.hc_norm_down_gate")
    up = next(node for node in formed.nodes if node.op == "nn.hc_up_collapse")
    assert down.attrs["weight_layout"] == "legacy"
    assert formed.node_map[down.inputs[3]].metadata["planar_q4_0_layout"] == "matrix"
    assert up.attrs["weight_layout"] == "tiled_transposed"
    assert formed.node_map[up.inputs[2]].metadata["planar_q4_0_tile_n"] == 64
    kernels = bench.manifest(artifact)["codegen"]["kernels"]
    assert [kernel["grid"] for kernel in kernels] == [[48, 1, 1], [48, 1, 1]]
    assert all(not kernel["requires_grid_wide_sync"] for kernel in kernels)
    assert "hc_pre_norm/norm_down_gate" in (artifact / "generated_kernels.py").read_text()
    assert "hc_pre_collapse/up_collapse" in (artifact / "generated_kernels.py").read_text()
    analysis = json.loads((directory / "analyze.json").read_text().splitlines()[-1])["analysis"]
    assert analysis["summary"]["by_severity"]["warning"] == 0


def test_ascend_hc_prologue_defaults_to_four_launches(default_prologue):
    from flagmega import ir

    directory, artifact = default_prologue
    formed = ir.load_module(directory / "formed.py")
    assert "hc_prologue_cofusion" not in formed.metadata
    ops = [node.op for node in formed.nodes]
    assert {"nn.hc_pre_norm", "nn.hc_pre_down_gate", "nn.hc_pre_collapse"} <= set(ops)
    assert ops.count("math.block_scaled_matmul") == 2
    assert not {"nn.hc_norm_down_gate", "nn.hc_up_collapse"} & set(ops)
    kernels = bench.manifest(artifact)["codegen"]["kernels"]
    assert len(kernels) == 4
    assert all(not kernel["requires_grid_wide_sync"] for kernel in kernels)
    analysis = json.loads((directory / "analyze.json").read_text().splitlines()[-1])["analysis"]
    assert analysis["findings"] == []


@pytest.mark.parametrize(("residual", "injection", "via_rebind"), [
    (True, True, False),
    (True, True, True),
    (True, False, False),
    (False, True, False),
])
def test_ascend_910b_20aic_hc_prologue_cofusion_lowers_to_two_40aiv_grids(tmp_path, residual, injection, via_rebind):
    import ast

    from flagmega import CompileOptions, Compiler, ir, targets
    from flagmega.codegen.triton import render_triton_package
    from tests.compiler_host import compiler_for_target

    graph = bench.build_graph(residual=residual, injection=injection, cofusion=True)
    if via_rebind:
        target = targets.get_target("ascend-910").with_topology("ascend-910b-20aic")
        compiler = compiler_for_target(target, CompileOptions(target="ascend-910", codegen_backend="triton"))
    else:
        compiler = Compiler(CompileOptions(target="ascend-910", topology="ascend-910b-20aic", codegen_backend="triton"))
    compiled = compiler.compile(graph).module
    ir.verify_module(compiled, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
    assert [kernel["grid"] for kernel in compiled.metadata["kernel_program_partition"]] == [(40, 1, 1), (40, 1, 1)]
    package = render_triton_package(compiled, tmp_path / "pkg")
    assert [kernel["grid"] for kernel in package["kernels"]] == [[40, 1, 1], [40, 1, 1]]
    assert all(not kernel["requires_grid_wide_sync"] for kernel in package["kernels"])
    source = (tmp_path / "pkg" / "generated_kernels.py").read_text()
    tree = ast.parse(source)
    calls = {
        node.func.id: node.args
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in {"_flagmega_hc_norm_down_gate", "_flagmega_hc_up_collapse"}
    }
    assert set(calls) == {"_flagmega_hc_norm_down_gate", "_flagmega_hc_up_collapse"}
    # Both call sites must emit CORES=40 matching the 40-AIV launch grid (never stale 48).
    assert isinstance(calls["_flagmega_hc_norm_down_gate"][-1], ast.Constant)
    assert calls["_flagmega_hc_norm_down_gate"][-1].value == 40
    assert isinstance(calls["_flagmega_hc_up_collapse"][-3], ast.Constant)
    assert calls["_flagmega_hc_up_collapse"][-3].value == 40


@pytest.mark.parametrize(("sm_count", "expected_cofused"), [(18, False), (19, True)])
def test_ascend_hc_prologue_cofusion_core_threshold(sm_count, expected_cofused):
    from dataclasses import replace

    from flagmega import CompileOptions, ir, targets
    from tests.compiler_host import compiler_for_target

    custom = replace(targets.ASCEND_910B_20AIC, profile_id=f"ascend-910-{sm_count}aic-test", sm_count=sm_count)
    target = targets.get_target("ascend-910").with_topology(custom)
    graph = bench.build_graph(residual=True, cofusion=True)
    assert target._supports_hc_pre_cofusion(graph) is expected_cofused
    compiler = compiler_for_target(target, CompileOptions(target="ascend-910", codegen_backend="triton"))
    compiled = compiler.compile(graph).module
    ir.verify_module(compiled, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
    lowered_from = {node.metadata.get("lowered_from") for node in compiled.nodes}
    if expected_cofused:
        assert {"nn.hc_norm_down_gate", "nn.hc_up_collapse"} <= lowered_from
        assert [k["grid"] for k in compiled.metadata["kernel_program_partition"]] == [
            (2 * sm_count, 1, 1), (2 * sm_count, 1, 1),
        ]
    else:
        assert not {"nn.hc_norm_down_gate", "nn.hc_up_collapse"} & lowered_from
        assert len(compiled.metadata["kernel_program_partition"]) >= 4


def test_ascend_qwen4_compile_script_omits_removed_mode_and_parses_cli(monkeypatch, tmp_path):
    from flagmega.cli import _parser

    script = Path(__file__).resolve().parents[2] / "examples/04-qwen4-35b-a3b/ascend-910-q4_0/compile.py"
    spec = spec_from_file_location("ascend_qwen4_compile_script", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    commands = []
    monkeypatch.setattr(module.subprocess, "run", lambda cmd, check=True: commands.append(cmd))
    monkeypatch.setattr(
        "sys.argv",
        ["compile.py", "--checkpoint", str(tmp_path / "model.gguf"), "--topology", "ascend-910b-20aic",
         "--output", str(tmp_path / "out"), "--decisions", "none"],
    )
    assert module.main() == 0
    assert commands
    parser = _parser()
    for cmd in commands:
        assert "--mode" not in cmd
        assert "--bucket" not in cmd
        # Verify the emitted flagmega subcommand parses cleanly with the live CLI parser.
        sub_argv = cmd[3:]  # strip [python, -m, flagmega]
        parser.parse_args(sub_argv)


@pytest.mark.gpu
@pytest.mark.parametrize("prologue_fixture", ["fused_prologue", "default_prologue"])
def test_ascend_hc_prologue_npu_graph_parity(prologue_fixture, request):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("Ascend c220 device required")

    _, artifact = request.getfixturevalue(prologue_fixture)
    weights, streams = bench.fixture()
    residual = streams.roll(7, dims=-1) * 0.13
    expected = bench.reference(weights, streams, residual)
    errors = bench.parity((artifact,), streams, expected, residual)
    assert errors["reference_max_abs_err"] <= bench.MAX_ERROR
