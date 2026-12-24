# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Enflame GCU400 fork-join prefix DAG: two streams and repeated captures.

Mirrors tests/runtime/test_program_prefix_device.py for the enflame-gcu400
target. The partition is injected by the target the same way the SM90 graph
test does, since neither target derives fork/join edges automatically.
"""

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.options import CompileOptions
from flagmega.runtime import load as load_runtime
from flagmega.runtime.core.module import GeneratedTirCallGraphModule as Runtime
from flagmega.targets.enflame.capability import EnflameGcu400Capability
from flagmega.targets.enflame.gcu400.target import EnflameGcu400Target

from tests.compiler_host import compiler_for_target

torch = pytest.importorskip("torch")

try:
    import torch_gcu  # noqa: F401
    from torch_gcu import transfer_to_gcu  # noqa: F401
except ImportError:
    torch_gcu = None

ENFLAME_TARGET = "enflame-gcu400"


def _gcu_capability():
    if torch_gcu is None or not hasattr(torch, "gcu"):
        return None
    if not torch.gcu.is_available() or torch.gcu.device_count() < 1:
        return None
    torch.gcu.set_device(0)
    properties = torch.gcu.get_device_properties(0)
    clusters = int(properties.multi_processor_count)
    sips_per_cluster = int(
        getattr(properties, "max_threads_per_multi_processor", 0) or 0)
    if clusters <= 0 or sips_per_cluster <= 0:
        return None
    return EnflameGcu400Capability(
        clusters=clusters, sips_per_cluster=sips_per_cluster)


class PrefixForkJoin(fm.Module):

    def forward(self):
        x = self.input("x", fm.tensor_type("bfloat16", (1, 128)), id="x")
        bias = self.input("bias", fm.tensor_type("bfloat16", (1, 128)), id="bias")
        a = self.input("a", fm.tensor_type("bfloat16", (64, 128)), id="a")
        b = self.input("b", fm.tensor_type("bfloat16", (32, 64)), id="b")
        c = self.input("c", fm.tensor_type("bfloat16", (64, 128)), id="c")
        d = self.input("d", fm.tensor_type("bfloat16", (32, 64)), id="d")
        value = fm.F.math.add(x, bias, name="prefix")
        left0 = fm.F.math.matmul(value, a, transpose_b=True, name="left0")
        left1 = fm.F.math.matmul(left0, b, transpose_b=True, name="left1")
        right0 = fm.F.math.matmul(value, c, transpose_b=True, name="right0")
        right1 = fm.F.math.matmul(right0, d, transpose_b=True, name="right1")
        joined = fm.F.math.add(left1, right1, name="joined")
        self.function("main", (x, bias, a, b, c, d), (left1, right1, joined))


class EnflameForkJoinTarget(EnflameGcu400Target):

    def propose_tir(self, module):
        module = super().propose_tir(module)
        owners = {p.owner for p in module.selection_points if p.kind == "tir"}
        calls = tuple(node.id for node in module.nodes if node.id in owners)
        expected = ("prefix", "left0", "left1", "right0", "right1", "joined")
        assert calls == expected, calls
        dependencies = {
            "prefix": (),
            "left0": ("prefix", ),
            "left1": ("left0", ),
            "right0": ("prefix", ),
            "right1": ("right0", ),
            "joined": ("left1", "right1"),
        }
        return replace(
            module,
            metadata={
                **module.metadata,
                "kernel_program_partition":
                tuple({
                    "symbol": f"program_{name}",
                    "calls": (name, ),
                    "num_warps": 4,
                    "depends_on": tuple(f"program_{p}" for p in dependencies[name]),
                } for name in calls),
            },
        )


def _compile_prefix_fork_join(capability):
    target = EnflameForkJoinTarget(capability)
    compiler = compiler_for_target(target, CompileOptions(target=ENFLAME_TARGET))
    return compiler.compile(
        PrefixForkJoin(dialect="nn", stage="frozen_constants", entry="main").build()
    ).module


@pytest.mark.gpu
def test_enflame_prefix_fork_join_matches_fp64_and_orders_repeated_requests(tmp_path):
    capability = _gcu_capability()
    if capability is None:
        pytest.skip("Enflame GCU400 (torch.gcu) is required")

    device = "gcu:0"
    runtime = load_runtime(
        write_artifact(
            _compile_prefix_fork_join(capability),
            tmp_path / "artifact",
            target=ENFLAME_TARGET,
            emit_executable=True,
        ),
        device=device,
    )
    generator = torch.Generator(device=device).manual_seed(19373)
    shapes = dict(x=(1, 128), bias=(1, 128), a=(64, 128), b=(32, 64), c=(64, 128), d=(32, 64))
    values = {name: torch.empty(shape, dtype=torch.bfloat16, device=device) for name, shape in shapes.items()}
    guards = [torch.full((64, ), 128., dtype=torch.bfloat16, device=device) for _ in range(3)]
    for name, storage in zip(("left1", "right1", "joined"), guards):
        values[name] = storage[16:-16].reshape(1, 32)
    arguments = tuple(values[spec["value"]] for spec in runtime.external_arguments)
    caller = torch.cuda.Stream(device=device)
    caller.wait_stream(torch.cuda.current_stream(device))

    def populate():
        for name, shape in shapes.items():
            values[name].copy_(torch.randint(-8, 9, shape, generator=generator, device=device).float() / 8)
        for name in ("left1", "right1", "joined"):
            values[name].fill_(float("nan"))

    def check():
        source = (values["x"].double() + values["bias"].double()).bfloat16().double()
        left = ((source @ values["a"].double().T).bfloat16().double() @ values["b"].double().T).bfloat16()
        right = ((source @ values["c"].double().T).bfloat16().double() @ values["d"].double().T).bfloat16()
        expected = dict(left1=left, right1=right, joined=(left.double() + right.double()).bfloat16())
        for name, gold in expected.items():
            torch.testing.assert_close(values[name], gold, rtol=0, atol=0)
        assert all(bool((guard[:16] == 128).all() & (guard[-16:] == 128).all()) for guard in guards)

    try:
        with torch.cuda.stream(caller):
            Runtime.prepare(runtime, *arguments)
            assert len(runtime._program_dag.streams) == 2
            assert all(kernel.resource_report["spill_bytes"] == 0 for kernel in runtime._prepared)
            for _ in range(3):
                populate()
                Runtime.run_into(runtime, *arguments)
                caller.synchronize()
                check()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=caller):
                for _ in range(3):
                    Runtime.run_into(runtime, *arguments)
            for _ in range(3):
                populate()
                graph.replay()
                caller.synchronize()
                check()
    finally:
        torch.cuda.synchronize(device)
        runtime.close()
