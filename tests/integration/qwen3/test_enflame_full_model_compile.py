# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega-on-GCU400 small-model compile and artifact tests (CPU-only)."""

import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.codegen.triton import describe_tir_package
from flagmega.compiler import Compiler
from flagmega.importer import import_qwen3_model
from flagmega.options import CompileOptions
from flagmega.runtime import GeneratedTirPagedAttentionModelModule, load

from tests.integration.qwen3.helpers import full_checkpoint

ENFLAME_TARGET = "enflame-gcu400"


def test_qwen3_bf16_reaches_propose_tir_on_enflame():
    module = import_qwen3_model(full_checkpoint(num_hidden_layers=2))

    result = Compiler(CompileOptions(target=ENFLAME_TARGET)).compile(
        module, stop_after="propose-tir").module

    assert result.stage == "selected_tir_variants"

    points = list(result.selection_points)
    assert points
    empty = [point.id for point in points if not point.candidates]
    assert not empty, f"{ENFLAME_TARGET}: selection points with no candidates: {empty}"


def test_two_layer_decode_compiles_and_loads_on_enflame(tmp_path):
    checkpoint = full_checkpoint(num_hidden_layers=2)
    model = import_qwen3_model(checkpoint)
    result = Compiler(CompileOptions(target=ENFLAME_TARGET, shape_bucket_segment=0)).compile(model).module
    assert result.stage == "bufferized_tir"

    descriptor = describe_tir_package(result)
    assert result.metadata["codegen_package_plan"]["kind"] == "tir_call_graph"
    assert descriptor["grid"] == [24, 1, 1]
    calls = [event for event in descriptor["entry_events"] if event["kind"] == "function_call"]
    first, second = (event for event in calls if event["callee"] == "decode_layer")
    assert first["symbol"] == second["symbol"]
    assert first["arguments"] != second["arguments"]
    assert result.function_map["decode_layer"].attrs["noinline"]

    artifact = write_artifact(result, tmp_path / "model", target=ENFLAME_TARGET,
                              checkpoint=checkpoint, emit_executable=True)
    runtime = load(artifact)
    assert isinstance(runtime, GeneratedTirPagedAttentionModelModule)
    assert runtime.state_config.num_layers == 2
    plan = fm.verify_buffer_plan(result)
    state, = (node for node in result.function_map[result.entry].parameters
              if isinstance(result.node_map[node].type, fm.RefType))
    assert dict(plan.entry_outputs)["updated_state"] == dict(plan.entry_inputs)[state]
