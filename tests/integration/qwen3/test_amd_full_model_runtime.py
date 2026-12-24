# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega-on-AMD end-to-end: a real Qwen3 bf16 model compiles through an
amd-gfx1100/gfx1201/gfx942 target, renders an AMD megakernel, runs on an AMD
ROCm/HIP GPU (RDNA or CDNA3), and matches the torch evaluator.

Both compile paths are exercised: the plain ``Compiler(target=...)`` default
distribution, and the ``amd-rdna`` recipe path, which supplies its own
implementation model *through the target*. The two reach the compiler
differently, so testing only the default path would miss regressions on the
recipe path (e.g. a supplied model bypassing the cooperative warp cap)."""

from dataclasses import replace

from tests.compiler_host import compiler_for_target

import pytest

from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.evaluator import (
    CheckpointWeightResolver,
    TorchEvaluator,
    create_paged_attention_state,
)
from flagmega.importer import import_qwen3_model
from flagmega.runtime import load as load_runtime

from tests.integration.qwen3.helpers import full_checkpoint

torch = pytest.importorskip("torch")


def _amd_rdna_target():
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
        return None
    # Read the real gfx arch; gcnArchName may carry feature suffixes, e.g.
    # "gfx1100:sramecc+:xnack-". Map only known AMD GPU parts -- an unknown arch
    # returns None so the test skips rather than silently compiling for the
    # wrong target.
    arch = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or "").split(":")[0]
    return {"gfx942": "amd-gfx942", "gfx1100": "amd-gfx1100", "gfx1201": "amd-gfx1201"}.get(arch)


def _compiler_for(target_name, *, supplied_model):
    """Build the Compiler for an AMD target. When ``supplied_model`` is set, feed
    an implementation model *through the target* -- the path the amd-rdna recipe
    uses -- instead of letting the machine build its own."""
    topology = "auto" if target_name == "amd-gfx942" else None
    options = CompileOptions(target=target_name, topology=topology, shape_bucket_segment=0)
    if not supplied_model:
        return Compiler(options)
    from flagmega.targets.amd.gfx942.target import AmdGfx942Target
    from flagmega.targets.amd.gfx1100.target import AmdGfx1100Target
    from flagmega.targets.amd.gfx1201.target import AmdGfx1201Target
    from flagmega.codegen.triton.catalogs.core import (
        portable_triton_implementation_model, )

    target_cls = {
        "amd-gfx942": AmdGfx942Target,
        "amd-gfx1100": AmdGfx1100Target,
        "amd-gfx1201": AmdGfx1201Target,
    }[target_name]
    target = target_cls(triton_implementation_model=portable_triton_implementation_model())
    if topology == "auto":
        from flagmega.targets.core.topology import detect_device_topology_for_target

        target = target.with_topology(detect_device_topology_for_target(target))
    return compiler_for_target(target, replace(options, topology=None))


@pytest.mark.parametrize("supplied_model", [False, True], ids=["default-distribution", "recipe-supplied-model"])
@pytest.mark.gpu
def test_two_layer_qwen3_runs_on_amd_rdna(tmp_path, supplied_model):
    target = _amd_rdna_target()
    if target is None:
        pytest.skip("AMD ROCm/HIP (RDNA / CDNA3) GPU is required")

    checkpoint = full_checkpoint(num_hidden_layers=2)
    imported = import_qwen3_model(checkpoint)
    compiled = _compiler_for(target, supplied_model=supplied_model).compile(imported).module
    assert compiled.stage == "bufferized_tir"

    artifact = write_artifact(
        compiled,
        tmp_path / "qwen3-amd",
        target=target,
        checkpoint=checkpoint,
        emit_executable=True,
    )
    runtime = load_runtime(artifact, device="cuda:0")
    try:
        runtime._pool_values["workspace"].fill_(0xA5)

        state = runtime.create_state()
        reference_state = create_paged_attention_state(runtime.state_config, device="cuda:0").bind_batch(
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="cuda:0"),
            seq_lens=torch.tensor([1], dtype=torch.int32, device="cuda:0"),
            slot_mapping=torch.tensor([0], dtype=torch.int64, device="cuda:0"),
            block_table=torch.arange(runtime.state_config.max_blocks_per_seq, dtype=torch.int32, device="cuda:0").reshape(1, -1),
        )
        input_ids = torch.tensor([3], dtype=torch.int32, device="cuda:0")

        evaluator = TorchEvaluator(CheckpointWeightResolver(checkpoint, device="cuda:0"))
        expected_logits, expected_token, _ = evaluator.run(
            imported,
            {
                "input_ids": input_ids,
                "positions": torch.tensor([0], dtype=torch.int32, device="cuda:0"),
                "logits_indices": torch.tensor([0], dtype=torch.int32, device="cuda:0"),
                "paged_attention_kv_cache": reference_state,
            },
        )

        logits, next_token = runtime.create_outputs()
        runtime.prepare(input_ids, state, logits=logits, next_token=next_token)
        runtime.run_into(logits, next_token, input_ids, state)
        torch.cuda.synchronize()

        torch.testing.assert_close(logits, expected_logits, atol=0.15, rtol=0.04)
        assert next_token.item() == expected_token.item()
        # gfx1201 compiles the megakernel without buffer ops: its small-phase loads
        # would otherwise become serial waterfall loops over VGPR base pointers.
        if target == "amd-gfx1201":
            for prepared in runtime._prepared:
                assert "buffer_load" not in prepared.compiled_kernel.asm["amdgcn"]
    finally:
        runtime.close()
