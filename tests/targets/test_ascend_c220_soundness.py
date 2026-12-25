# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Ascend c220 codegen, ABI, and soundness fixes."""

import ast
from dataclasses import replace
import json

import pytest

from flagmega import CompileOptions, Compiler, ir
from flagmega.abi.platforms.ascend.geometry import ascend_planar_q4_parameters
from flagmega.artifacts import verify_artifact, write_artifact
from flagmega.codegen.triton.renderers.attention.cache_update import _cache_update_call
from flagmega.codegen.triton.renderers.attention.dsa import _dsa_paged_attention_call
from flagmega.codegen.triton.renderers.attention.indexer import _qsa_indexer_call
from flagmega.codegen.triton.renderers.attention.paged_decode import _ordinary_paged_attention_call
from flagmega.codegen.triton.renderers.attention.paged_partial import _paged_attention_partial_call
from flagmega.codegen.triton.renderers.attention.ragged import (
    ragged_kv_update_call,
    ragged_paged_attention_call,
)
from flagmega.codegen.triton.renderers.moe.routed_bank_down import routed_bank_down_call
from flagmega.codegen.triton.renderers.moe.routed_bank_gate_up import routed_bank_gate_up_call
from flagmega.codegen.triton.renderers.residual.hyper_inject import (
    _ascend_hyper_inject_tile,
    ascend_hyper_inject_tiles,
    resolve_ascend_hyper_inject_cores,
)
from flagmega.errors import CodegenError, IRVerificationError
from flagmega.evaluator import PagedAttentionStateConfig
from flagmega.ir.formats.quantized import BLOCK_BYTES
from flagmega.targets import Ascend910Target
from tests.compiler_host import compiler_for_target


def _compile_ascend_source(tmp_path, module, *, topology=None, emit_source=False, verify=False):
    options = CompileOptions(target="ascend-910", topology=topology)
    compiled = Compiler(options).compile(module).module
    artifact = write_artifact(
        compiled, tmp_path / "artifact", target="ascend-910",
        emit_executable=not emit_source, emit_source=emit_source,
    )
    if verify:
        verify_artifact(artifact)
    manifest = json.loads((artifact / "artifact.json").read_text())
    source = (artifact / "generated_kernels.py").read_text()
    ast.parse(source)
    return manifest, source


@pytest.mark.parametrize(("width", "k", "cores", "expected_tile_k"), [
    (16, 3072, 48, 1024),
    (16, 5120, 48, 1024),
    (16, 7168, 48, 1024),
    (40, 5120, 40, 1024),
    (16, 2048, 48, 2048),
    (16, 4096, 48, 2048),
    (16, 6144, 48, 2048),
    (16, 8192, 48, 2048),
])
def test_ascend_planar_q4_tile_k_always_divides_k(width, k, cores, expected_tile_k):
    params = ascend_planar_q4_parameters(width, k, cores)
    tile_k = params["planar_q4_tile_k"]
    assert tile_k == expected_tile_k
    assert tile_k >= 32
    assert (tile_k & (tile_k - 1)) == 0
    assert k % tile_k == 0


@pytest.mark.parametrize("k", [3072, 5120, 7168])
def test_ascend_planar_q4_narrow_projection_compiles_for_odd_k_multiples(tmp_path, k):
    n = 16
    groups = k // 32
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    value = builder.var("value", ir.tensor_type("float32", (1, k)))
    weight = builder.weight("weight", ir.tensor_type("uint8", (n, groups * BLOCK_BYTES["Q4_0"])),
                            source="weight.gguf", key="w")
    scale = builder.var("scale", ir.tensor_type("float32", (n, groups)))
    result = builder.call("math.block_scaled_matmul", [value, weight, scale], ir.tensor_type("float32", (1, n)), attrs={
        "weight_encoding": "Q4_0", "weight_block_n": 1, "weight_block_k": 32, "output_data_type": "float32",
    })
    builder.function("main", (value, scale), (result,))

    _, source = _compile_ascend_source(tmp_path, builder.build(entry="main"), emit_source=True)
    assert "_flagmega_planar_q4_matrix(" in source
    normalized = " ".join(source.split())
    assert f", {n}, {k}, 1024, False, 2," in normalized


def _dsa_attention_module(*, cache_dtype, kv_quant=None, num_blocks=4, num_layers=1,
                          num_kv_heads=2, num_query_heads=8, head_dim=128,
                          query_dtype="bfloat16", probability_rounding="normalized", gated=False):
    config = PagedAttentionStateConfig(
        num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim,
        block_size=256, num_blocks=num_blocks, lanes=8,
        cache_dtype=cache_dtype, kv_quant=kv_quant,
    )

    class Attention(ir.Module):
        def forward(self):
            q = self.input("q", ir.tensor_type(query_dtype, (1, num_query_heads, head_dim)))
            topk = self.input("topk", ir.tensor_type("int32", (1, 16)))
            state = self.input("state", config.ref_type)
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            if gated:
                gate = self.input("gate", ir.tensor_type(query_dtype, (1, num_query_heads, head_dim)))
                out = ir.F.nn.dsa_paged_attention_gated(
                    q, topk, state, layer, gate, scale=head_dim ** -0.5, layout=("seq", "head", "dim"),
                    hidden_size=num_query_heads * head_dim, lanes=8,
                    probability_rounding=probability_rounding,
                )
                self.function("main", (q, topk, state, gate), (out,))
            else:
                out = ir.F.nn.dsa_paged_attention(
                    q, topk, state, layer, scale=head_dim ** -0.5, layout=("seq", "head", "dim"),
                    hidden_size=num_query_heads * head_dim, lanes=8,
                    probability_rounding=probability_rounding,
                )
                self.function("main", (q, topk, state), (out,))

    return Attention(dialect="high_level", stage="imported", entry="main").build()


def _paged_attention_module(*, cache_dtype, kv_quant=None, ragged=False):
    extra = {"max_num_seqs": 2, "max_batched_tokens": 4} if ragged else {}
    config = PagedAttentionStateConfig(
        num_layers=1, num_kv_heads=2, head_dim=128,
        block_size=256, num_blocks=4, lanes=8,
        cache_dtype=cache_dtype, kv_quant=kv_quant, **extra,
    )

    class Attention(ir.Module):
        def forward(self):
            seq = config.tokens if ragged else 1
            q = self.input("q", ir.tensor_type("bfloat16", (seq, 8, 128)))
            state = self.input("state", config.ref_type)
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            out = ir.F.nn.paged_attention(
                q, state, layer, scale=128 ** -0.5, layout=("seq", "head", "dim"),
                hidden_size=8 * 128,
            )
            self.function("main", (q, state), (out,))

    return Attention(dialect="high_level", stage="imported", entry="main").build()


def _cache_update_module(*, cache_dtype, kv_quant=None, pooled_ratio=None, pair=False):
    num_kv_heads = 1 if pooled_ratio is not None else 2
    head_dim = 128
    config = PagedAttentionStateConfig(
        num_layers=1, num_kv_heads=num_kv_heads, head_dim=head_dim,
        block_size=256, num_blocks=4, lanes=8,
        cache_dtype=cache_dtype, kv_quant=kv_quant, pooled_ratio=pooled_ratio,
    )
    slot_dim = head_dim * 2 if pair else head_dim

    class Update(ir.Module):
        def forward(self):
            slots = self.input("slots", ir.tensor_type("bfloat16", (1, num_kv_heads, slot_dim)))
            state = self.input("state", config.ref_type)
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            advance = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), True)
            if pair:
                out = ir.F.nn.update_paged_attention_kv_cache_pair(
                    slots, state, layer, advance, layout=("seq", "head", "dim"),
                )
            else:
                out = ir.F.nn.update_paged_attention_kv_cache(
                    slots, state, layer, advance, cache_kind="key", layout=("seq", "head", "dim"),
                )
            self.function("main", (slots, state), (out,))

    return Update(dialect="high_level", stage="imported", entry="main").build()


def _qsa_indexer_module(*, cache_dtype, kv_quant=None, pooled_ratio=None):
    config = PagedAttentionStateConfig(
        num_layers=1, num_kv_heads=1, head_dim=128,
        block_size=256, num_blocks=16, lanes=8,
        cache_dtype=cache_dtype, kv_quant=kv_quant, pooled_ratio=pooled_ratio,
    )

    class Indexer(ir.Module):
        def forward(self):
            q = self.input("q", ir.tensor_type("bfloat16", (1, 4, 128)))
            state = self.input("state", config.ref_type)
            norm = self.input("norm", ir.tensor_type("bfloat16", (128,)))
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            out = ir.F.nn.qsa_indexer(
                q, state, layer, norm, compress_ratio=4, token_budget=2048,
                rotary_dim=64, theta=10000.0, epsilon=1e-6,
            )
            self.function("main", (q, state, norm), (out,))

    return Indexer(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize(("module_factory", "match"), [
    (lambda: _dsa_attention_module(cache_dtype=ir.DType.UINT8, kv_quant="int8_g64", query_dtype="float32"),
     "quantized"),
    (lambda: _dsa_attention_module(cache_dtype=ir.DType.UINT8, kv_quant="int8_g64", query_dtype="float32", gated=True),
     "quantized"),
    (lambda: _paged_attention_module(cache_dtype=ir.DType.UINT8, kv_quant="int8_g64", ragged=False), "quantized"),
    (lambda: _paged_attention_module(cache_dtype=ir.DType.UINT8, kv_quant="int8_g64", ragged=True), "quantized"),
    (lambda: _cache_update_module(cache_dtype=ir.DType.UINT8, kv_quant="int8_g64", pair=False), "quantized"),
    (lambda: _cache_update_module(cache_dtype=ir.DType.UINT8, kv_quant="int8_g64", pair=True), "quantized"),
    (lambda: _cache_update_module(cache_dtype=ir.DType.BFLOAT16, pooled_ratio=4, pair=False), "pooled"),
    (lambda: _qsa_indexer_module(cache_dtype=ir.DType.BFLOAT16, pooled_ratio=4), "pooled"),
    (lambda: _qsa_indexer_module(cache_dtype=ir.DType.UINT8, kv_quant="int8_g64"), "quantized"),
])
def test_ascend_compiler_rejects_int8_g64_and_pooled_kv_caches(module_factory, match):
    with pytest.raises(IRVerificationError, match=match):
        Compiler(CompileOptions(target="ascend-910")).compile(module_factory())


def _plain_buffer(arg, shape, dtype, *, lanes=1):
    strides = []
    stride = lanes
    for extent in reversed(shape):
        strides.append(stride)
        stride *= extent
    strides.reverse()
    return {
        "runtime_argument": arg,
        "abi": {
            "logical_shape": list(shape),
            "local_capacity_shape": list(shape),
            "active_shape_expressions": [str(dim) for dim in shape],
            "scalar_dtype": dtype,
            "scalar_lane_count": lanes,
            "scalar_lane_shape": [lanes] if lanes > 1 else [],
            "scalar_storage_strides": strides,
            "coordinate_space": "canonical_global",
            "logical_coordinate_expressions": [f"local_coord_{i}" for i in range(len(shape))],
            "owner_count": 1,
            "memory_sharing_scope": "chip",
            "alignment_bytes": 16,
            "pool_byte_offset": 0,
            "storage": "buffer",
        },
    }


def _state_buffers(cache_shape, cache_dtype, *, lanes=8):
    return [
        _plain_buffer("kv_cache", cache_shape, cache_dtype, lanes=lanes),
        _plain_buffer("qsl", (2,), "int32"),
        _plain_buffer("seq_lens", (1,), "int32"),
        _plain_buffer("slot_map", (1,), "int64"),
        _plain_buffer("block_table", (1, cache_shape[0]), "int32"),
    ]


def test_ascend_attention_renderers_fail_closed_on_int8_g64_and_pooled_cache():
    layer_id = {"formal": "layer_id", "buffers": [{"runtime_argument": "0", "abi": {"storage": "scalar", "scalar_dtype": "int32"}}]}
    advance = {"formal": "advance_sequence", "buffers": [{"runtime_argument": "True", "abi": {"storage": "scalar", "scalar_dtype": "bool"}}]}

    dsa_raw = {
        "platform": "ascend",
        "family": "dsa_paged_attention",
        "variant": "decode",
        "parameters": {},
        "semantic_attrs": {"layout": ("seq", "head", "dim"), "scale": 0.125},
        "inputs": [
            {"formal": "q", "buffers": [_plain_buffer("q", (1, 8, 16), "float32", lanes=8)]},
            {"formal": "topk", "buffers": [_plain_buffer("topk", (1, 16), "int32")]},
            {"formal": "state", "buffers": _state_buffers((4, 1, 2, 264, 2, 16), "uint8")},
            layer_id,
        ],
        "outputs": [{"formal": "result", "buffers": [_plain_buffer("out", (1, 8, 16), "float32", lanes=8)]}],
    }
    with pytest.raises(CodegenError, match="int8_g64"):
        _dsa_paged_attention_call(dsa_raw)

    dsa_pooled_raw = {
        **dsa_raw,
        "inputs": [
            dsa_raw["inputs"][0],
            dsa_raw["inputs"][1],
            {"formal": "state", "buffers": _state_buffers((4, 1, 1, 68, 2, 16), "bfloat16")},
            layer_id,
        ],
    }
    with pytest.raises(CodegenError, match="two-plane"):
        _dsa_paged_attention_call(dsa_pooled_raw)

    for cache_shape, cache_dtype, match in (
        ((4, 1, 2, 264, 2, 16), "uint8", "int8_g64"),
        ((4, 1, 1, 68, 2, 16), "bfloat16", "pooled"),
    ):
        update_raw = {
            "platform": "ascend",
            "family": "update_paged_attention_kv_cache",
            "variant": "decode_local",
            "parameters": {"elements_per_program": 256},
            "semantic_attrs": {"layout": ("seq", "head", "dim"), "cache_kind": "key"},
            "inputs": [
                {"formal": "slots", "buffers": [_plain_buffer("slots", (1, 2, 128), "bfloat16")]},
                {"formal": "state", "buffers": _state_buffers(cache_shape, cache_dtype)},
                layer_id,
                advance,
            ],
            "outputs": [],
        }
        with pytest.raises(CodegenError, match=match):
            _cache_update_call(update_raw)

    for cache_shape, cache_dtype, match in (
        ((16, 1, 1, 68, 1, 16), "bfloat16", "pooled"),
        ((16, 1, 2, 264, 1, 16), "uint8", "int8_g64"),
    ):
        qsa_raw = {
            "platform": "ascend",
            "family": "qsa_indexer",
            "variant": "decode_phased",
            "parameters": {"groups_per_tile": 16, "score_tasks": 48, "compute_num_warps": 4},
            "semantic_attrs": {
                "compress_ratio": 4, "token_budget": 2048, "rotary_dim": 64,
                "theta": 10000.0, "epsilon": 1e-6,
            },
            "inputs": [
                {"formal": "query", "buffers": [_plain_buffer("q", (1, 4, 128), "bfloat16")]},
                {"formal": "state", "buffers": _state_buffers(cache_shape, cache_dtype)},
                layer_id,
                {"formal": "key_norm", "buffers": [_plain_buffer("norm", (128,), "bfloat16")]},
            ],
            "outputs": [{"formal": "result", "buffers": [_plain_buffer("out", (1, 2051), "int32")]}],
            "workspaces": [],
        }
        with pytest.raises(CodegenError, match=match):
            _qsa_indexer_call(qsa_raw)

    for cache_shape, cache_dtype, match in (
        ((4, 1, 2, 264, 2, 16), "uint8", "int8_g64"),
        ((4, 1, 1, 68, 2, 16), "bfloat16", "two-plane"),
    ):
        ragged_state = {"formal": "state", "buffers": _state_buffers(cache_shape, cache_dtype)}
        with pytest.raises(CodegenError, match=match):
            ragged_kv_update_call({
                "platform": "ascend",
                "semantic_op": "nn.update_paged_attention_kv_cache",
                "semantic_attrs": {"layout": ("seq", "head", "dim"), "cache_kind": "key"},
                "inputs": [
                    {"formal": "slots", "buffers": [_plain_buffer("slots", (1, 2, 128), "bfloat16")]},
                    ragged_state,
                    layer_id,
                ],
                "outputs": [],
            })
        with pytest.raises(CodegenError, match=match):
            ragged_paged_attention_call({
                "platform": "ascend",
                "semantic_attrs": {"layout": ("seq", "head", "dim"), "scale": 0.125},
                "inputs": [
                    {"formal": "q", "buffers": [_plain_buffer("q", (1, 8, 16), "bfloat16", lanes=8)]},
                    ragged_state,
                    layer_id,
                ],
                "outputs": [{"formal": "result", "buffers": [_plain_buffer("out", (1, 8, 16), "bfloat16", lanes=8)]}],
            })
        with pytest.raises(CodegenError, match=match):
            _ordinary_paged_attention_call({
                "platform": "ascend",
                "parameters": {"d_chunk": 64, "token_tile": 32, "num_warps": 4},
                "semantic_attrs": {"layout": ("seq", "head", "dim"), "scale": 0.125, "probability_rounding": "none"},
                "inputs": [
                    {"formal": "q", "buffers": [_plain_buffer("q", (1, 8, 16), "bfloat16", lanes=8)]},
                    ragged_state,
                    layer_id,
                ],
                "outputs": [{"formal": "result", "buffers": [_plain_buffer("out", (1, 8, 16), "bfloat16", lanes=8)]}],
                "workspaces": [],
            })
        with pytest.raises(CodegenError, match=match):
            _paged_attention_partial_call({
                "platform": "ascend",
                "variant": "decode_t32",
                "parameters": {"token_tile": 32},
                "semantic_attrs": {"layout": ("seq", "head", "dim"), "scale": 0.125, "split_hierarchy_axis": 0, "split_count": 2},
                "inputs": [
                    {"formal": "q", "buffers": [_plain_buffer("q", (1, 8, 16), "bfloat16", lanes=8)]},
                    ragged_state,
                    layer_id,
                ],
                "outputs": [
                    {"formal": "result_0", "buffers": [_plain_buffer("pmax", (1, 8, 1), "float32")]},
                    {"formal": "result_1", "buffers": [_plain_buffer("psum", (1, 8, 1), "float32")]},
                    {"formal": "result_2", "buffers": [_plain_buffer("pacc", (1, 8, 128), "float32")]},
                ],
            })


@pytest.mark.parametrize("probability_rounding", ["normalized", "online_bf16"])
def test_ascend_dsa_decode_uses_int64_page_offsets_above_4gib(tmp_path, probability_rounding):
    # 160 * 32 * 2 * 256 * 8 * 128 = 2,684,354,560 elements (> 2**31).
    module = _dsa_attention_module(
        cache_dtype=ir.DType.BFLOAT16, num_blocks=160, num_layers=32,
        num_kv_heads=8, num_query_heads=8, head_dim=128,
        query_dtype="bfloat16", probability_rounding=probability_rounding,
    )
    _, source = _compile_ascend_source(tmp_path, module)
    assert "layer_offset = (tl.full((), 0, tl.int64) + (" in source
    assert source.count("page = tl.load(") == 2
    assert source.count(".to(tl.int64)") >= 2
    assert ".to(tl.int32)\n                    base = (page *" not in source
    assert ".to(tl.int32)\n                base = (page *" not in source


def _routed_gate_up_module(tokens):
    experts, rows, k, routes_per_token = 16, 256, 256, 8
    total_routes = tokens * routes_per_token
    meta = {"execution_mesh": ir.ExecutionMesh.dynamic().to_data(), "kernel_program_kind": "ordinary"}

    class GateUp(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (tokens, k)))
            ids = self.input("ids", ir.tensor_type("int32", (1, total_routes)))
            bank = ir.tensor_type("uint8", (experts, rows, k // 32 * BLOCK_BYTES["Q4_0"]))
            gate = self.input("gate", bank)
            up = self.input("up", bank)
            attrs = {"weight_encoding": "Q4_0", "activation_quantization": "none"}
            if tokens != 1:
                attrs["tokens"] = tokens
            out = ir.F.nn.routed_bank_gate_up(value, ids, gate, up, metadata=meta, **attrs)
            self.function("main", (value, ids, gate, up), (out,))

    return GateUp(dialect="high_level", stage="imported", entry="main").build()


def _routed_down_module(tokens, *, per_route=False):
    experts, rows, k, routes_per_token = 16, 256, 256, 8
    total_routes = tokens * routes_per_token
    meta = {"execution_mesh": ir.ExecutionMesh.dynamic().to_data(), "kernel_program_kind": "ordinary"}

    class Down(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (total_routes, k)))
            ids = self.input("ids", ir.tensor_type("int32", (1, total_routes)))
            bank = self.input("bank", ir.tensor_type("uint8", (experts, rows, k // 32 * BLOCK_BYTES["Q4_0"])))
            scores = self.input("scores", ir.tensor_type("float32", (1, total_routes)))
            attrs = {"weight_encoding": "Q4_0", "activation_quantization": "none", "per_route": per_route}
            if tokens != 1:
                attrs["tokens"] = tokens
            out = ir.F.nn.routed_bank_down(value, ids, bank, scores, metadata=meta, **attrs)
            self.function("main", (value, ids, bank, scores), (out,))

    return Down(dialect="high_level", stage="imported", entry="main").build()


def test_ascend_routed_bank_rejects_multi_token_and_per_route():
    compiler = Compiler(CompileOptions(target="ascend-910", codegen_backend="triton"))
    for module in (
        _routed_gate_up_module(tokens=4),
        _routed_down_module(tokens=4),
        _routed_down_module(tokens=1, per_route=True),
    ):
        with pytest.raises((CodegenError, IRVerificationError)):
            compiler.compile(module)


def test_routed_bank_renderers_enforce_token_per_route_and_shape_contracts():
    row_bytes = 256 // 32 * BLOCK_BYTES["Q4_0"]

    def gate_up_raw(platform, tokens, *, routes=None, result_rows=None):
        routes = 8 * tokens if routes is None else routes
        result_rows = routes if result_rows is None else result_rows
        return {
            "platform": platform,
            "family": "routed_bank_gate_up",
            "variant": "q4_0_persistent" if platform == "ascend" else "amd_dp4a_q4_0x8",
            "parameters": {"tile_n": 32, "compute_num_warps": 1, "blk_blocks": 4},
            "semantic_attrs": {"weight_encoding": "Q4_0", "tokens": tokens},
            "inputs": [
                {"formal": "value", "buffers": [_plain_buffer("v", (tokens, 256), "float32")]},
                {"formal": "router_expert_ids", "buffers": [_plain_buffer("ids", (1, routes), "int32")]},
                {"formal": "gate_weight", "buffers": [_plain_buffer("g", (16, 256, row_bytes), "uint8")]},
                {"formal": "up_weight", "buffers": [_plain_buffer("u", (16, 256, row_bytes), "uint8")]},
            ],
            "outputs": [{"formal": "result", "buffers": [_plain_buffer("out", (result_rows, 256), "float32")]}],
        }

    def down_raw(platform, tokens, *, per_route=False, value_rows=None, score_shape=None):
        routes = 8 * tokens
        out_rows = routes if per_route else tokens
        return {
            "platform": platform,
            "family": "routed_bank_down",
            "variant": "q4_0_persistent" if platform == "ascend" else "amd_dp4a_q4_0x8",
            "parameters": {"tile_n": 16, "compute_num_warps": 1, "blk_blocks": 8},
            "semantic_attrs": {"weight_encoding": "Q4_0", "tokens": tokens, "per_route": per_route},
            "inputs": [
                {"formal": "value", "buffers": [_plain_buffer("v", (value_rows or routes, 256), "float32")]},
                {"formal": "router_expert_ids", "buffers": [_plain_buffer("ids", (1, routes), "int32")]},
                {"formal": "down_weight", "buffers": [_plain_buffer("d", (16, 256, row_bytes), "uint8")]},
                {"formal": "router_expert_weights", "buffers": [_plain_buffer("w", score_shape or (1, routes), "float32")]},
            ],
            "outputs": [{"formal": "result", "buffers": [_plain_buffer("out", (out_rows, 256), "float32")]}],
        }

    for platform in ("ascend", "nvidia"):
        with pytest.raises(CodegenError, match="single-token"):
            routed_bank_gate_up_call(gate_up_raw(platform, tokens=4))
        with pytest.raises(CodegenError, match="single-token"):
            routed_bank_down_call(down_raw(platform, tokens=4))
        with pytest.raises(CodegenError, match="per_route"):
            routed_bank_down_call(down_raw(platform, tokens=1, per_route=True))

    with pytest.raises(CodegenError, match="operand shapes disagree"):
        routed_bank_gate_up_call(gate_up_raw("ascend", tokens=1, result_rows=16))
    with pytest.raises(CodegenError, match="operand shapes disagree"):
        routed_bank_down_call(down_raw("ascend", tokens=1, value_rows=16))
    with pytest.raises(CodegenError, match="operand shapes disagree"):
        routed_bank_down_call(down_raw("ascend", tokens=1, score_shape=(4, 8)))

    # AMD multi-token dp4a path stays accepted, while per_route and tokens < 1 stay blocked.
    assert routed_bank_gate_up_call(gate_up_raw("amd", tokens=4))["tokens"] == 4
    assert routed_bank_down_call(down_raw("amd", tokens=4))["tokens"] == 4
    with pytest.raises(CodegenError, match="per_route"):
        routed_bank_down_call(down_raw("amd", tokens=1, per_route=True))
    with pytest.raises(CodegenError, match="operand shapes disagree"):
        routed_bank_gate_up_call(gate_up_raw("amd", tokens=0, routes=0, result_rows=0))
    with pytest.raises(CodegenError, match="operand shapes disagree"):
        routed_bank_down_call(down_raw("amd", tokens=0, value_rows=0, score_shape=(1, 0)))


@pytest.mark.parametrize(
    ("value_dtype", "input_round_dtype", "norm_dtype", "output_dtype", "round_before_scale",
     "expect_input_cast", "expect_norm_cast", "expect_rope_cast", "expect_res_rope_cast"),
    [
        ("float32", "bfloat16", None, None, True,
         '_fm_value = _fm_value.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)',
         '_fm_norm = _fm_norm.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)',
         None, None),
        ("float32", "float16", None, None, False,
         '_fm_value = _fm_value.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)',
         None, None, None),
        ("bfloat16", None, None, None, True,
         None,
         '_fm_norm = _fm_norm.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)',
         '_fm_norm = _fm_norm.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)',
         None),
        ("bfloat16", "float32", None, None, True,
         None, None,
         '_fm_norm = _fm_norm.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)',
         None),
        ("float16", None, None, None, True,
         None,
         '_fm_norm = _fm_norm.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)',
         '_fm_norm = _fm_norm.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)',
         None),
        ("float32", None, "float16", "float32", False,
         None, None,
         '_fm_norm = _fm_norm.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)',
         '_fm_res = _fm_res.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)'),
    ],
)
def test_ascend_rms_norm_rope_honors_input_round_dtype_and_rtne(
    tmp_path, value_dtype, input_round_dtype, norm_dtype, output_dtype, round_before_scale,
    expect_input_cast, expect_norm_cast, expect_rope_cast, expect_res_rope_cast,
):
    class NormRope(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type(value_dtype, (1, 4, 128)))
            weight = self.input("weight", ir.tensor_type(value_dtype if value_dtype != "float32" else "bfloat16", (128,)))
            cos = self.input("cos", ir.tensor_type("float32", (1, 1, 64)))
            sin = self.input("sin", ir.tensor_type("float32", (1, 1, 64)))
            attrs = {"epsilon": 1e-6, "rotary_dim": 64, "round_before_scale": round_before_scale}
            if input_round_dtype is not None:
                attrs["input_round_dtype"] = input_round_dtype
            if norm_dtype is not None:
                attrs["norm_dtype"] = norm_dtype
            if output_dtype is not None:
                attrs["output_dtype"] = output_dtype
            out = ir.F.nn.rms_norm_rope(value, weight, cos, sin, **attrs)
            self.function("main", (value, weight, cos, sin), (out,))

    _, source = _compile_ascend_source(tmp_path, NormRope(dialect="high_level", stage="imported", entry="main").build())
    scale_pos = source.index("_fm_norm *= _fm_weight")
    if expect_input_cast is not None:
        assert expect_input_cast in source
        assert source.index(expect_input_cast) < source.index("_fm_squares = _fm_value * _fm_value")
    else:
        assert "_fm_value = _fm_value.to(" not in source
    if expect_norm_cast is not None:
        assert expect_norm_cast in source[:scale_pos]
    else:
        assert "_fm_norm = _fm_norm.to(" not in source[:scale_pos]
    if expect_rope_cast is not None:
        assert expect_rope_cast in source[scale_pos:]
    if expect_res_rope_cast is not None:
        assert expect_res_rope_cast in source[scale_pos:]
    assert ".to(tl.float16).to(tl.float32)" not in source
    assert ".to(tl.bfloat16).to(tl.float32)" not in source


def _hyper_inject_module(width=2048, gates=4, tokens=1):
    class Inject(ir.Module):
        def forward(self):
            streams = self.input("streams", ir.tensor_type("float32", (tokens, gates * width)))
            value = self.input("value", ir.tensor_type("float32", (tokens, width)))
            gate = self.input("gate", ir.tensor_type("float32", (tokens, gates)))
            out = ir.F.nn.hyper_inject(streams, value, gate)
            self.function("main", (streams, value, gate), (out,))

    return Inject(dialect="high_level", stage="imported", entry="main").build()


def test_ascend_hyper_inject_tile_adapts_to_vector_cores(tmp_path):
    assert _ascend_hyper_inject_tile(1, 4, 2048, 256, 48) == 128
    assert _ascend_hyper_inject_tile(1, 4, 2048, 256, 40) == 256
    assert _ascend_hyper_inject_tile(1, 4, 1024, 256, 24) == 128
    assert _ascend_hyper_inject_tile(1, 4, 256, 32, 48) == 16
    assert _ascend_hyper_inject_tile(1, 4, 512, 64, 48) == 32
    assert _ascend_hyper_inject_tile(1, 4, 1024, 128, 48) == 64

    for bad in (0, -4, True, "48"):
        with pytest.raises(CodegenError, match="vector_cores"):
            resolve_ascend_hyper_inject_cores({"vector_cores": bad}, 48)

    operands = (
        ir.tensor_type("float32", (1, 8192)),
        ir.tensor_type("float32", (1, 2048)),
        ir.tensor_type("float32", (1, 4)),
    )
    assert ascend_hyper_inject_tiles(operands, 256, 48) == 64
    assert ascend_hyper_inject_tiles(operands, 256, 40) == 32

    module = _hyper_inject_module(width=2048)

    manifest_910c, source_910c = _compile_ascend_source(
        tmp_path / "c", module, topology="ascend-910c-24aic", verify=True,
    )
    kernel_910c, = manifest_910c["codegen"]["kernels"]
    assert kernel_910c["grid"] == [48, 1, 1]
    assert "piece = task // 16" in source_910c

    manifest_910b, source_910b = _compile_ascend_source(
        tmp_path / "b", module, topology="ascend-910b-20aic", verify=True,
    )
    kernel_910b, = manifest_910b["codegen"]["kernels"]
    assert kernel_910b["grid"] == [32, 1, 1]
    assert "for task in tl.range(" not in source_910b
    assert ", 256)" in source_910b


def test_ascend_hyper_inject_subcore_overcore_and_legacy_checkpoint_consistency(tmp_path):
    def custom_compiler(topology, override_cores):
        base_target = Ascend910Target(topology=topology)
        base = base_target.triton_implementation_model
        updated = tuple(
            replace(
                impl,
                parameters={
                    **{k: v for k, v in impl.parameters.items() if k != "vector_cores"},
                    **({} if override_cores is None else {"vector_cores": override_cores}),
                },
            )
            if impl.id == "tir.hyper_inject.ascend_tiles" else impl
            for impl in base.implementations
        )
        target = Ascend910Target(topology=topology, triton_implementation_model=replace(base, implementations=updated))
        return compiler_for_target(target)

    # 1. Sub-core vector_cores=24 on 48-AIV 910C with width=1024 triggers 3-way split on 24 tasks cleanly.
    sub_compiler = custom_compiler("ascend-910c-24aic", 24)
    compiled_sub = sub_compiler.compile(_hyper_inject_module(width=1024)).module
    art_sub = write_artifact(compiled_sub, tmp_path / "sub", target="ascend-910", emit_executable=True)
    verify_artifact(art_sub)
    kernel_sub, = json.loads((art_sub / "artifact.json").read_text())["codegen"]["kernels"]
    assert kernel_sub["grid"] == [24, 1, 1]
    assert "piece = task // 8" in (art_sub / "generated_kernels.py").read_text()

    # 2. Over-core vector_cores=48 on 40-AIV 910B clamps cleanly to 40 cores (32 full-tile tasks).
    over_compiler = custom_compiler("ascend-910b-20aic", 48)
    compiled_over = over_compiler.compile(_hyper_inject_module(width=2048)).module
    art_over = write_artifact(compiled_over, tmp_path / "over", target="ascend-910", emit_executable=True)
    verify_artifact(art_over)
    kernel_over, = json.loads((art_over / "artifact.json").read_text())["codegen"]["kernels"]
    assert kernel_over["grid"] == [32, 1, 1]
    assert ", 256)" in (art_over / "generated_kernels.py").read_text()

    # 3. Legacy checkpoint without "vector_cores" on 40-AIV 910B resolves from target_capability without crashing.
    legacy_compiler = custom_compiler("ascend-910b-20aic", None)
    compiled_legacy = legacy_compiler.compile(_hyper_inject_module(width=2048)).module
    stripped_kernels = tuple(
        replace(
            kernel,
            dispatch=replace(
                kernel.dispatch,
                microkernel=replace(
                    kernel.dispatch.microkernel,
                    parameters={
                        k: v for k, v in kernel.dispatch.microkernel.parameters.items()
                        if k != "vector_cores"
                    },
                ),
            ),
        )
        if kernel.dispatch is not None and kernel.dispatch.microkernel is not None else kernel
        for kernel in compiled_legacy.kernel_definitions
    )
    legacy_module = replace(compiled_legacy, kernel_definitions=stripped_kernels)
    art_legacy = write_artifact(legacy_module, tmp_path / "legacy", target="ascend-910", emit_executable=True)
    verify_artifact(art_legacy)
    kernel_legacy, = json.loads((art_legacy / "artifact.json").read_text())["codegen"]["kernels"]
    assert kernel_legacy["grid"] == [32, 1, 1]
    assert ", 256)" in (art_legacy / "generated_kernels.py").read_text()

    # 4. Single-core vector_cores=1 falls back to tir.hyper_inject.local cleanly without UndefinedError.
    single_compiler = custom_compiler("ascend-910c-24aic", 1)
    compiled_single = single_compiler.compile(_hyper_inject_module(width=2048)).module
    art_single = write_artifact(compiled_single, tmp_path / "single", target="ascend-910", emit_executable=True)
    verify_artifact(art_single)
    single_manifest = json.loads((art_single / "artifact.json").read_text())
    single_calls = single_manifest["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
    assert single_calls[0]["variant"] == "local"
