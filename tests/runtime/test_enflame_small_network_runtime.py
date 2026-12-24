# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-card FlagMega-on-GCU400 runtime tests for small synthetic networks."""

import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.importer import MemoryCheckpoint, TensorInfo
from flagmega.options import CompileOptions
from flagmega.runtime import load as load_runtime
from flagmega.targets.enflame.capability import EnflameGcu400Capability
from flagmega.targets.enflame.gcu400.target import EnflameGcu400Target

from tests.compiler_host import compiler_for_target
from tests.runtime.test_dynamic_shape_triton_e2e import DynamicModel, VOCAB

torch = pytest.importorskip("torch")

try:
    import torch_gcu  # noqa: F401
    from torch_gcu import transfer_to_gcu  # noqa: F401
except ImportError:
    torch_gcu = None

ENFLAME_TARGET = "enflame-gcu400"
HIDDEN = 128
# At least 16 leading rows so packing keeps the logical RHS and selection
# reaches the GCU400 GMM tl.dot path (masked to tile_m=32).
TOKENS = 16


class HiddenModel(fm.Module):
    def forward(self):
        x = self.input("x", fm.tensor_type("bfloat16", (TOKENS, HIDDEN)), id="x")
        scale = self.weight("scale", fm.tensor_type("bfloat16", (HIDDEN, )),
                            source="checkpoint", key="scale")
        weight = self.weight("weight", fm.tensor_type("bfloat16", (HIDDEN, HIDDEN)),
                             source="checkpoint", key="weight")
        norm = fm.F.nn.rms_norm(x, scale, epsilon=1e-5, name="norm")
        product = fm.F.math.matmul(norm, weight, transpose_b=True, name="product")
        activation = fm.F.math.silu(product, name="activation")
        result = fm.F.math.add(activation, x, name="result")
        self.function("main", (x, ), (result, ))


def _gcu_capability():
    if torch_gcu is None or not hasattr(torch, "gcu"):
        return None
    if torch.gcu.device_count() < 1:
        return None
    torch.gcu.set_device(0)
    properties = torch.gcu.get_device_properties(0)
    clusters = int(properties.multi_processor_count)
    sips_per_cluster = int(getattr(properties, "max_threads_per_multi_processor", 0) or 0)
    if clusters <= 0 or sips_per_cluster <= 0:
        return None
    return EnflameGcu400Capability(clusters=clusters, sips_per_cluster=sips_per_cluster)


def _compiler(capability, options=None):
    target = EnflameGcu400Target(capability)
    return compiler_for_target(
        target, options or CompileOptions(target=ENFLAME_TARGET))


def _checkpoint(weights):
    infos = {
        name: TensorInfo(name, fm.DType.BFLOAT16, tuple(tensor.shape), "weights.safetensors")
        for name, tensor in weights.items()
    }
    return MemoryCheckpoint({}, infos, weights)


def _hidden_weights():
    rng = torch.Generator().manual_seed(8128)
    return {
        "scale": torch.ones(HIDDEN, dtype=torch.bfloat16),
        "weight": (torch.randn(HIDDEN, HIDDEN, generator=rng) / HIDDEN**0.5).to(torch.bfloat16),
    }


def _dynamic_weights():
    rng = torch.Generator().manual_seed(8128)
    return {
        "embedding": torch.randn(VOCAB, HIDDEN, generator=rng).to(torch.bfloat16),
        "scale": torch.ones(HIDDEN, dtype=torch.bfloat16),
        "weight": (torch.randn(HIDDEN, HIDDEN, generator=rng) / HIDDEN**0.5).to(torch.bfloat16),
    }


@pytest.mark.gpu
def test_dynamic_small_model_runs_on_enflame(tmp_path):
    capability = _gcu_capability()
    if capability is None:
        pytest.skip("Enflame GCU400 (torch.gcu) is required")

    module = DynamicModel(dialect="high_level", stage="imported", entry="main").build()
    weights = _dynamic_weights()
    compiled = _compiler(capability).compile(module).module
    assert compiled.stage == "bufferized_tir"

    artifact = write_artifact(
        compiled, tmp_path / "dynamic",
        target=ENFLAME_TARGET, checkpoint=_checkpoint(weights), emit_executable=True,
    )
    runtime = load_runtime(artifact, device="gcu:0")
    try:
        reference = TorchEvaluator(DictWeightResolver(weights))
        ids = torch.arange(64, dtype=torch.int64, device="gcu:0")
        runtime.prepare(ids[:2].clone())
        for tokens in (2, 7, 17, 64):
            actual_ids = ids[:tokens].clone()
            expected, = reference.run(module, {"input_ids": actual_ids.cpu()})
            returned = runtime.run(actual_ids)
            output = torch.full_like(returned, float("nan"))
            runtime.run_into(output, actual_ids)
            for actual in (returned, output):
                assert actual.shape == (tokens, HIDDEN)
                torch.testing.assert_close(actual.cpu(), expected, atol=0.03125, rtol=0.015625)
    finally:
        runtime.close()


@pytest.mark.gpu
def test_small_hidden_network_runs_on_enflame(tmp_path):
    capability = _gcu_capability()
    if capability is None:
        pytest.skip("Enflame GCU400 (torch.gcu) is required")

    module = HiddenModel(dialect="high_level", stage="imported", entry="main").build()
    weights = _hidden_weights()
    compiled = _compiler(capability).compile(module).module
    assert compiled.stage == "bufferized_tir"

    artifact = write_artifact(
        compiled, tmp_path / "hidden",
        target=ENFLAME_TARGET, checkpoint=_checkpoint(weights), emit_executable=True,
    )
    runtime = load_runtime(artifact, device="gcu:0")
    try:
        reference = TorchEvaluator(DictWeightResolver(weights))
        x = torch.randn((TOKENS, HIDDEN), generator=torch.Generator().manual_seed(1)).to(
            torch.bfloat16).to("gcu:0")
        runtime.prepare(x.clone())
        expected, = reference.run(module, {"x": x.cpu()})
        returned = runtime.run(x)
        output = torch.full_like(returned, float("nan"))
        runtime.run_into(output, x)
        for actual in (returned, output):
            assert actual.shape == (TOKENS, HIDDEN)
            torch.testing.assert_close(actual.cpu(), expected, atol=0.03125, rtol=0.015625)
    finally:
        runtime.close()


@pytest.mark.gpu
def test_add_artifact_prepare_run_into_on_enflame(tmp_path):
    capability = _gcu_capability()
    if capability is None:
        pytest.skip("Enflame GCU400 (torch.gcu) is required")

    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    value_type = fm.tensor_type("float32", (257, ))
    lhs = builder.var("lhs", value_type, id="lhs")
    rhs = builder.var("rhs", value_type, id="rhs")
    output = builder.call("math.add", (lhs, rhs), value_type, id="output")
    builder.function("main", (lhs, rhs), (output, ))
    module = builder.build(entry="main")

    compiled = _compiler(capability).compile(module).module
    artifact = write_artifact(
        compiled, tmp_path / "add", target=ENFLAME_TARGET, emit_executable=True,
    )
    runtime = load_runtime(artifact, device="gcu:0")
    try:
        lhs_value = torch.full((257, ), 2.0, dtype=torch.float32, device="gcu:0")
        rhs_value = torch.full((257, ), 3.0, dtype=torch.float32, device="gcu:0")
        output_value = torch.empty_like(lhs_value)
        runtime.prepare(lhs_value, rhs_value, output=output_value)
        runtime.run_into(output_value, lhs_value, rhs_value)
        torch.gcu.synchronize()
        torch.testing.assert_close(output_value, torch.full_like(output_value, 5.0))

        lhs_value.fill_(7.0)
        runtime.run_into(output_value, lhs_value, rhs_value)
        torch.gcu.synchronize()
        assert runtime.prepare_count == 1
        torch.testing.assert_close(output_value, torch.full_like(output_value, 10.0))
    finally:
        runtime.close()
