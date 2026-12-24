# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Q4_0 routed-bank target admission, fusion, and launch geometry."""

from dataclasses import replace
from pathlib import Path
import runpy

import pytest
import torch

from flagmega import CompileOptions, Compiler, ir
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir import kernel_dispatch_for_call


BENCHMARK = (
    Path(__file__).resolve().parents[2]
    / "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_routed_bank_q4_0.py"
)
GRAPH = runpy.run_path(str(BENCHMARK))


@pytest.mark.parametrize("part", ["gate_up", "down"])
@pytest.mark.parametrize("shapes", [GRAPH["PRIMARY"], GRAPH["PERTURBED"]])
def test_ascend_fuses_q4_0_routed_bank(part, shapes):
    module = GRAPH["build_graph"](part, shapes[part == "down"])
    compiler = Compiler(CompileOptions(target="ascend-910", codegen_backend="triton"))
    fused = compiler.compile(module, stop_after="hoist-call-invariants").module
    ir.verify_module(fused, expected_stage="call_invariants_hoisted", expected_dialect="high_level")
    routed, = (node for node in fused.nodes if node.op == f"nn.routed_bank_{part}")
    assert routed.attrs["weight_encoding"] == "Q4_0"
    assert routed.attrs["activation_quantization"] == "none"
    assert not {"nn.embedding", "math.block_scaled_matmul"} & {node.op for node in fused.nodes}
    if shapes == GRAPH["PERTURBED"]:
        inputs = GRAPH["inputs_for_case"](torch, part, shapes[part == "down"])
        evaluator = TorchEvaluator(DictWeightResolver({}))
        expected, = evaluator.run(module, inputs)
        actual, = evaluator.run(fused, inputs)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("topology, cores", [("ascend-910c-24aic", 48), ("ascend-910b-20aic", 40)])
@pytest.mark.parametrize("part", ["gate_up", "down"])
def test_ascend_routed_bank_grid_uses_vector_cores(topology, cores, part):
    source = GRAPH["build_graph"](part, GRAPH["PRIMARY"][part == "down"])
    compiler = Compiler(CompileOptions(target="ascend-910", topology=topology, codegen_backend="triton"))
    module = compiler.compile(source).module
    ir.verify_module(module, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
    program, = module.metadata["kernel_program_partition"]
    assert tuple(program["grid"]) == (cores, 1, 1)
    dispatch, = (dispatch for node in module.nodes
                 if (dispatch := kernel_dispatch_for_call(module, node)) is not None
                 and dispatch.semantic_op == f"nn.routed_bank_{part}")
    assert dispatch.microkernel.variant == "q4_0_persistent"


def test_unsupported_target_preserves_q4_0_expert_lookups():
    module = GRAPH["build_graph"]("down", GRAPH["PERTURBED"][1])
    fused = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(
        module, stop_after="hoist-call-invariants").module
    assert any(node.op == "nn.embedding" for node in fused.nodes)
    assert all(node.op != "nn.routed_bank_down" for node in fused.nodes)


@pytest.mark.parametrize("part", ["gate_up", "down"])
def test_ascend_packs_only_selected_constant_routed_banks(part):
    shape = GRAPH["PERTURBED"][part == "down"]
    source = GRAPH["build_graph"](part, shape, checkpoint_weights=True)
    compiler = Compiler(CompileOptions(target="ascend-910", codegen_backend="triton"))
    selected = compiler.compile(source, stop_after="lower-tir").module
    canonicalized = compiler.compile(source, stop_after="canonicalize-packed-qkv-weights").module
    ir.verify_module(canonicalized, expected_stage="canonicalized_tir", expected_dialect="semantic_tir")
    old_fingerprints = {recipe.fingerprint for recipe in selected.constant_recipes}
    call, = (node for node in canonicalized.nodes
             if (dispatch := kernel_dispatch_for_call(canonicalized, node)) is not None
             and dispatch.semantic_op == f"nn.routed_bank_{part}")
    dispatch = kernel_dispatch_for_call(canonicalized, call)
    assert dispatch.microkernel.parameters["planar_q4_0"] is True
    values = GRAPH["inputs_for_case"](torch, part, shape)
    experts, rows, width, _ = shape
    recipes = {recipe.id: recipe for recipe in canonicalized.constant_recipes}
    keys = ("gate", "up") if part == "gate_up" else ("bank",)
    for weight_id, key in zip(call.inputs[2:2 + len(keys)], keys, strict=True):
        asset = canonicalized.node_map[weight_id]
        assert asset.op == "builtin.const_asset"
        recipe = recipes[asset.attrs["recipe"]]
        assert recipe.fingerprint not in old_fingerprints
        added_ops = {node.op for node in recipe.nodes if ".planar_q4_0." in node.id}
        assert added_ops == {"tensors.reshape", "tensors.slice", "tensors.concat"}
        builder = ir.IRBuilder(dialect="high_level", stage="imported")
        for node in recipe.nodes:
            builder.node(op=node.op, type=node.type, id=node.id, inputs=node.inputs,
                         effect=node.effect, attrs=node.attrs, metadata=node.metadata)
        builder.function("main", (), (asset.attrs["output"],))
        evaluator = TorchEvaluator(DictWeightResolver({key: values[key]}))
        actual, = evaluator.run(builder.build(entry="main"), {})
        raw = values[key].reshape(experts, rows, width // 32, 18)
        expected = torch.cat((raw[..., 2:].reshape(experts, -1),
                              raw[..., :2].reshape(experts, -1)), dim=1).reshape_as(values[key])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("part", ["gate_up", "down"])
def test_ascend_packs_each_caller_of_an_outlined_routed_bank(part):
    source = GRAPH["build_graph"](part, GRAPH["PERTURBED"][part == "down"])
    layer = source.function_map[part]
    bank_names = ("gate", "up") if part == "gate_up" else ("bank",)
    runtime_params = tuple(source.node_map[name] for name in layer.parameters if name not in bank_names)
    entry_params = tuple(replace(node, id=f"main.{node.id}") for node in runtime_params)
    nodes = [*source.nodes, *entry_params]
    entry_outputs = []
    for layer_index in range(2):
        weights = tuple(
            ir.Node(f"weight{layer_index}.{name}", "builtin.weight", (), source.node_map[name].type,
                    attrs={"name": name, "source": "fixture.gguf", "key": f"{layer_index}.{name}"})
            for name in bank_names
        )
        nodes.extend(weights)
        args = (*entry_params[:2], *weights, *entry_params[2:])
        result = ir.Node(f"layer_call{layer_index}", "builtin.call", tuple(node.id for node in args),
                         source.node_map[layer.outputs[0]].type, attrs={"callee": part})
        nodes.append(result)
        entry_outputs.append(result.id)
    entry = ir.Function("main", tuple(node.id for node in entry_params), tuple(entry_outputs))
    outlined = replace(source, nodes=tuple(nodes), functions=(layer, entry), entry="main")

    compiler = Compiler(CompileOptions(target="ascend-910", codegen_backend="triton"))
    module = compiler.compile(outlined, stop_after="canonicalize-packed-qkv-weights").module
    ir.verify_module(module, expected_stage="canonicalized_tir", expected_dialect="semantic_tir")
    dispatch, = (dispatch for node in module.nodes
                 if (dispatch := kernel_dispatch_for_call(module, node)) is not None
                 and dispatch.semantic_op == f"nn.routed_bank_{part}")
    assert dispatch.microkernel.variant == "q4_0_planar"
    calls = tuple(node for node in module.nodes if node.op == "tir.call" and node.attrs["callee"] == part)
    assert len(calls) == 2
    for call in calls:
        banks = tuple(module.node_map[operand] for operand in call.inputs if
                      module.node_map[operand].op == "builtin.const_asset")
        assert len(banks) == len(bank_names)
        assert all(bank.metadata["planar_q4_0"] is True for bank in banks)


@pytest.mark.parametrize(
    "topology, part, expected_impl, expected_schedule, expected_splits, expected_groups",
    [
        ("ascend-910c-24aic", "gate_up", "tir.routed_bank_gate_up.q4_0_planar_buffered_split_k", "split_k", 3, 1),
        ("ascend-910c-24aic", "down", "tir.routed_bank_down.q4_0_planar_buffered_per_route", "per_route", 1, 8),
        ("ascend-910b-20aic", "gate_up", "tir.routed_bank_gate_up.q4_0_planar_buffered_split_k", "split_k", 5, 1),
        ("ascend-910b-20aic", "down", "tir.routed_bank_down.q4_0_planar_buffered_per_route", "per_route", 1, 8),
    ],
)
def test_ascend_routed_bank_selects_scheduled_planar_kernels_across_910_topologies(
    topology, part, expected_impl, expected_schedule, expected_splits, expected_groups,
):
    shape = GRAPH["PRIMARY"][part == "down"]
    source = GRAPH["build_graph"](part, shape, checkpoint_weights=True)
    compiler = Compiler(CompileOptions(target="ascend-910", topology=topology, codegen_backend="triton"))
    module = compiler.compile(source).module
    ir.verify_module(module, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
    dispatch, = (
        dispatch for node in module.nodes
        if (dispatch := kernel_dispatch_for_call(module, node)) is not None
        and dispatch.semantic_op == f"nn.routed_bank_{part}"
    )
    assert dispatch.microkernel.implementation == expected_impl
    assert dispatch.microkernel.parameters["routed_schedule"] == expected_schedule
    assert dispatch.microkernel.parameters["routed_k_splits"] == expected_splits
    assert dispatch.microkernel.parameters["routed_route_groups"] == expected_groups
