# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega-on-GCU400 end-to-end: a 2-layer Qwen3 bf16 model compiles through
the enflame-gcu400 target, runs as a cooperative single-card megakernel, and
matches the torch evaluator.

The topology is read from torch.gcu (clusters x SIPs per cluster), so the same
test covers a full 4x6 card (24 CTAs) and a cut-down 2x6 card (12 CTAs).
"""

import pytest

from tests.compiler_host import compiler_for_target

from flagmega.artifacts import write_artifact
from flagmega.evaluator import (
    CheckpointWeightResolver,
    TorchEvaluator,
    create_paged_attention_state,
)
from flagmega.importer import import_qwen3_model
from flagmega.options import CompileOptions
from flagmega.runtime import load as load_runtime
from flagmega.targets.enflame.capability import EnflameGcu400Capability
from flagmega.targets.enflame.gcu400.target import EnflameGcu400Target

from .helpers import full_checkpoint

torch = pytest.importorskip("torch")

try:
    import torch_gcu  # noqa: F401
    from torch_gcu import transfer_to_gcu  # noqa: F401
except ImportError:
    torch_gcu = None


def _gcu_capability():
    if torch_gcu is None or not hasattr(torch, "gcu"):
        return None
    if torch.gcu.device_count() < 1:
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


@pytest.mark.gpu
def test_two_layer_qwen3_runs_on_enflame_gcu400(tmp_path):
    capability = _gcu_capability()
    if capability is None:
        pytest.skip("Enflame GCU400 (torch.gcu) is required")

    checkpoint = full_checkpoint(num_hidden_layers=2)
    imported = import_qwen3_model(checkpoint)

    # The registered target defaults to a full 4x6 card. Build one from the
    # live topology so a cut-down card compiles for its actual SIP count.
    # Segment 0 is the static single-token decode bucket the Qwen3 importer
    # declares first; the default selection would pick the largest bucket.
    target = EnflameGcu400Target(capability)
    compiler = compiler_for_target(
        target, CompileOptions(target="enflame-gcu400", shape_bucket_segment=0))
    compiled = compiler.compile(imported).module
    assert compiled.stage == "bufferized_tir"

    launch = compiled.metadata["launch_contract"]
    mesh = launch["grid_mesh"]
    grid = 1
    for extent in mesh["hierarchy"]:
        grid *= int(extent)
    assert launch["cooperative_grid"] is True
    assert grid == capability.sip_count

    artifact = write_artifact(
        compiled,
        tmp_path / "qwen3-enflame",
        target="enflame-gcu400",
        checkpoint=checkpoint,
        emit_executable=True,
    )
    runtime = load_runtime(artifact, device="gcu:0")
    # SAT workspaces have no initialization contract; poison every byte so a
    # kernel that reads uninitialized workspace fails deterministically.
    runtime._pool_values["workspace"].fill_(0xA5)

    try:
        state = runtime.create_state()
        reference_state = create_paged_attention_state(
            runtime.state_config, device="gcu:0")
        reference_state = reference_state.bind_batch(
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="gcu:0"),
            seq_lens=torch.tensor([1], dtype=torch.int32, device="gcu:0"),
            slot_mapping=torch.tensor([0], dtype=torch.int64, device="gcu:0"),
            block_table=torch.arange(
                runtime.state_config.max_blocks_per_seq, dtype=torch.int32, device="gcu:0"
            ).reshape(1, -1),
        )
        input_ids = torch.tensor([3], dtype=torch.int32, device="gcu:0")

        evaluator = TorchEvaluator(
            CheckpointWeightResolver(checkpoint, device="gcu:0"))
        expected_logits, expected_token, _ = evaluator.run(
            imported,
            {
                "input_ids": input_ids,
                "positions": torch.tensor([0], dtype=torch.int32, device="gcu:0"),
                "logits_indices": torch.tensor([0], dtype=torch.int32, device="gcu:0"),
                "paged_attention_kv_cache": reference_state,
            },
        )

        logits, next_token = runtime.create_outputs()
        runtime.prepare(input_ids, state, logits=logits, next_token=next_token)
        # The compiled artifact must not request more cooperative CTAs than the
        # device exposes. The runtime contract enforces the same bound.
        report = runtime.resource_report
        assert report["cooperative_grid"] is True
        assert report["grid"][0] <= capability.sip_count

        runtime.run_into(logits, next_token, input_ids, state)
        torch.cuda.synchronize()

        torch.testing.assert_close(logits, expected_logits, atol=0.15, rtol=0.04)
        assert next_token.item() == expected_token.item()
        assert torch.isfinite(state.kv_caches.float()).all()
    finally:
        runtime.close()
