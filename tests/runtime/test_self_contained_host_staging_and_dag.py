# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Relocatable host lookup tables and device-specific DAG admission."""

import ast
from contextlib import nullcontext
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.optimize.generalization_gate import (
    FROZEN_VARIANT_TEMPLATE_PATHS,
    FROZEN_WIRE_SCHEMA_LITERALS,
    scan_source_hygiene,
)
from flagmega.runtime.core.prepared import ResourceContract
from flagmega.runtime.programs.program_dag import ProgramDAG


def _artifact_cli(*args):
    result = subprocess.run(
        [sys.executable, "-m", "flagmega", *map(str, args), "--json"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def host_staged_artifact(tmp_path):
    pytest.importorskip("gguf")
    from tests.integration.qwen4.gguf_fixture import build_split_checkpoint

    source = tmp_path / "source_ckpt"
    source.mkdir()
    shards, _, _ = build_split_checkpoint(source, finite_weights=True)
    artifact = tmp_path / "built_artifact"
    _artifact_cli("compile", "--model", shards[0], "--full-model", "--target", "nvidia-sm90",
                  "--emit-executable", "--no-rdata-cache", "--output", artifact)
    _artifact_cli("artifact", "verify", artifact)
    return source, artifact


def _relocate(source, artifact):
    relocated = artifact.rename(artifact.with_name("relocated_artifact"))
    shutil.rmtree(source)
    _artifact_cli("artifact", "verify", relocated)
    return relocated


def test_host_staged_artifact_packages_lookup_sources(host_staged_artifact):
    source, artifact = host_staged_artifact
    manifest = json.loads((artifact / "artifact.json").read_text())
    assert manifest["host_staging"]["schema"] == "flagmega.host-staging/v1"
    assert any(section["kind"] == "host_staging.source/v1" for section in manifest["sections"])
    _relocate(source, artifact)


def test_generic_host_staging_packages_sharded_bfloat16_rows(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    from flagmega.artifacts.host_staging import pack_host_staging, verify_host_staging
    from flagmega.artifacts.manifest import section_map
    from flagmega.importer.core.checkpoint import DirectoryCheckpoint
    from flagmega.ir import tensor_type
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable

    source = tmp_path / "source_ckpt"
    source.mkdir()
    (source / "config.json").write_text("{}")
    weight_map = {"first": "a.safetensors", "second": "b.safetensors"}
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    values = torch.arange(16, dtype=torch.bfloat16).reshape(8, 2)
    for key, rows in zip(weight_map, values.chunk(2), strict=True):
        safetensors.save_file({key: rows}, source / weight_map[key])

    reader = DirectoryCheckpoint(source)
    first, second = (reader.tensor_byte_range(key) for key in weight_map)
    bounds = [(1, first, 4), (2, second, 8)]
    entry = SimpleNamespace(
        parameters=("token", "gdn", "paged", "index", "rows", "history"),
        outputs=("logits", "next", "gdn", "paged", "index", "history"),
    )
    module = SimpleNamespace(
        entry="main", function_map={"main": entry},
        node_map={
            "logits": SimpleNamespace(type=tensor_type("float32", (1, 16))),
            "rows": SimpleNamespace(type=tensor_type("bfloat16", (1, 4))),
            "history": SimpleNamespace(type=tensor_type("float32", (1, 4))),
        },
        metadata={"host_staging_tables": {
            "vocab_size": 16, "eos_token_id": 0, "ngram_size": 3, "ngram_heads": 2, "heads_per_ngram": 1,
            "sources": [{"path": str(span.path)} for span in (second, first, second)],
            "tables": [{
                "multipliers": [2**63 - 1, 3, 9], "sizes": [4, 4], "offsets": [0, 4],
                "host_dtype": "bfloat16", "host_shape": [1, 4], "row_bytes": 4,
                "shards": [{"source": index, "offset": span.offset, "nbytes": span.nbytes, "row_end": end}
                           for index, span, end in bounds],
            }],
        }},
    )
    artifact = tmp_path / "artifact"
    descriptor, sections = pack_host_staging(module, DirectoryCheckpoint(source), artifact)
    assert len(sections) == 2
    shutil.rmtree(source)
    verify_host_staging(artifact, descriptor, section_map(tuple(sections)))
    table = ArtifactHostLookupTable(
        tuple(artifact / item["path"] for item in descriptor["sources"]),
        descriptor["tables"][0], eos=0, heads_per_ngram=1,
    )
    try:
        assert torch.equal(table.gather(2, [1, 1]), values[[1, 4]].reshape(1, 4))
        assert torch.equal(table.gather(3, [1, 0]), values[[1, 5]].reshape(1, 4))
    finally:
        table.close()


def _decode_host_staged_artifact(artifact):
    import torch
    from flagmega.runtime import load

    with load(artifact, device="cuda:0") as runtime:
        state = runtime.create_state()
        logits, next_token = runtime.create_outputs()
        tokens = [torch.tensor([token], device="cuda:0", dtype=torch.int32) for token in (1, 2, 0)]
        runtime.prepare(tokens[0], state, logits=logits, next_token=next_token)
        results = []
        for step, token in enumerate(tokens):
            runtime.run_into(logits, next_token, token, state)
            assert torch.isfinite(logits).all(), f"Nonfinite logits at decode step {step}"
            results.append((logits.cpu(), next_token.cpu()))
        return results


@pytest.mark.gpu
def test_host_staged_artifact_runs_isolated_without_source_checkpoint_or_importer(
    host_staged_artifact, tmp_path, capsys,
):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("CUDA SM90 is required")

    from flagmega import cli

    source, artifact = host_staged_artifact
    reference = tmp_path / "reference.pt"
    torch.save(_decode_host_staged_artifact(artifact), reference)
    relocated = _relocate(source, artifact)

    script = """
import sys

class NoImporter:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "flagmega.importer" or fullname.startswith("flagmega.importer."):
            raise ImportError("runtime must not import flagmega.importer")

sys.meta_path.insert(0, NoImporter())

import torch
from tests.runtime.test_self_contained_host_staging_and_dag import _decode_host_staged_artifact

expected = torch.load(sys.argv[2], weights_only=True)
actual = _decode_host_staged_artifact(sys.argv[1])
assert "flagmega.importer" not in sys.modules
for (logits, token), (ref_logits, ref_token) in zip(actual, expected, strict=True):
    assert torch.equal(logits, ref_logits)
    assert torch.equal(token, ref_token)
"""
    subprocess.run([sys.executable, "-c", script, str(relocated), str(reference)], check=True)
    input_path, output_path = tmp_path / "input.pt", tmp_path / "output.pt"
    torch.save(torch.tensor([1], dtype=torch.int32), input_path)
    code = cli.main(["artifact", "run", str(relocated), "--input", str(input_path),
                     "--steps", "2", "--device", "cuda:0", "--output", str(output_path)])
    assert code == 0, capsys.readouterr()
    outputs = torch.load(output_path, weights_only=True)
    assert torch.isfinite(outputs["logits"]).all()
    assert outputs["ple_history"] and all(torch.isfinite(history).all() for history in outputs["ple_history"])


def test_program_dag_generalized_across_nvidia_capabilities_and_device_limits(monkeypatch):
    torch = pytest.importorskip("torch")
    properties = SimpleNamespace(
        major=12, minor=0, multi_processor_count=36, shared_memory_per_multiprocessor=101376,
        max_threads_per_multiprocessor=1536, max_blocks_per_multiprocessor=24,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: object())

    def set_attribute(*args):
        return 0

    monkeypatch.setattr(ctypes, "CDLL", lambda name: SimpleNamespace(cuFuncSetAttribute=set_attribute))

    def build(target, ctas):
        specs = tuple(dict(symbol=symbol, depends_on=(), stream_index=i, external_writes=(),
                           grid=(ctas, 1, 1), requires_grid_wide_sync=True)
                      for i, symbol in enumerate(("left", "right")))
        prepared = tuple(
            SimpleNamespace(compiled_kernel=SimpleNamespace(function=0x1000 + i),
                            contract=ResourceContract(8, 1, shared_memory_capacity_bytes=101376),
                            resource_report=dict(num_warps=8, registers_per_thread=16, shared_memory_bytes=0))
            for i in range(len(specs))
        )
        return ProgramDAG(specs, prepared, device="cuda:0", target=target)

    assert build("nvidia-sm120", 36).resource_report["threads"] == 512
    properties.multi_processor_count = 170
    assert build("nvidia-sm120", 170).resource_report["threads"] == 512
    properties.multi_processor_count = 36
    with pytest.raises(RuntimeContractError, match="joint SM120 residency.*threads=2048"):
        build("nvidia-sm120", 144)

    properties.major, properties.minor = 8, 9
    assert build("nvidia-sm89", 36).resource_report["threads"] == 512
    properties.major, properties.minor = 9, 0
    with pytest.raises(RuntimeContractError, match="SM89 device"):
        build("nvidia-sm89", 36)


def test_p2_source_hygiene_and_zero_runtime_importer_imports():
    repo = Path(__file__).resolve().parents[2]
    runtime = repo / "src/flagmega/runtime"
    regression_paths = {
        "src/flagmega/ir/core/verify.py", "src/flagmega/runtime/core/module.py", "src/flagmega/runtime/qwen4.py",
        "src/flagmega/runtime/memory/host_staging.py", "src/flagmega/runtime/programs/program_dag.py",
    }
    assert not regression_paths & (FROZEN_WIRE_SCHEMA_LITERALS.keys() | FROZEN_VARIANT_TEMPLATE_PATHS)
    assert not (runtime / "qwen4.py").exists()
    assert not (repo / "src/flagmega/codegen/triton/kernels/recurrent/gdn_recurrent/r004_helpers_v3.py.jinja").exists()
    for path in runtime.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ((node.module or "",) if isinstance(node, ast.ImportFrom)
                     else tuple(alias.name for alias in node.names) if isinstance(node, ast.Import) else ())
            assert not any(name == "flagmega.importer" or name.startswith("flagmega.importer.") for name in names), path
    result = scan_source_hygiene(repo)
    assert result["ok"] and result["violations"] == []
    strict = scan_source_hygiene(repo, strict=True)
    assert not [item for item in strict["violations"] if item["path"] in regression_paths]


def test_host_staged_decode_rejects_missing_descriptor():
    from flagmega.errors import ArtifactError
    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry
    from flagmega.runtime.core.lifecycle import RuntimeState

    runtime = SimpleNamespace(runtime_state=RuntimeState.CREATED, manifest={})
    with pytest.raises(ArtifactError, match="requires a host staging descriptor"):
        HostStagedDecodeEntry.load(runtime)

@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_q8_batch_decode_matches_row_decode(dtype):
    import numpy as np

    from flagmega.ir.formats.host_fp8 import dequantize_q8_0_row, dequantize_q8_0_rows

    rng = np.random.default_rng(59)
    payload = rng.integers(0, 256, (13, 4, 34), dtype=np.uint8)
    scales = rng.uniform(-2, 2, (13, 4)).astype("<f2")
    scales[0, :2] = [0.0, -0.0]
    payload[..., :2] = scales.view(np.uint8).reshape(13, 4, 2)
    assert dequantize_q8_0_rows(payload, 13, dtype) == b"".join(
        dequantize_q8_0_row(row, dtype) for row in payload
    )


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_q8_staging_batches_unique_misses_and_predecodes_embeddings(tmp_path, monkeypatch, dtype):
    from flagmega.runtime.memory import host_staging
    from flagmega.ir.formats.host_fp8 import dequantize_q8_0_row

    rows = [b"\x00\x38" + bytes([row, 128 + row] * 16) for row in range(6)]
    weight = tmp_path / "weights"
    weight.write_bytes(b"".join(rows))
    desc = {
        "encoding": "q8_0", "host_dtype": dtype, "host_shape": [1, 128], "row_bytes": 34,
        "multipliers": [1, 1], "sizes": [2, 3, 2, 1], "offsets": [0, 2, 0, 5],
        "shards": [{"source": 0, "offset": 0, "row_end": 3},
                   {"source": 0, "offset": 102, "row_end": 6}],
    }
    decode = host_staging.dequantize_q8_0_rows
    batch_sizes = []

    def record_decode(payload, count, dtype):
        batch_sizes.append(count)
        return decode(payload, count, dtype)

    monkeypatch.setattr(host_staging, "dequantize_q8_0_rows", record_decode)
    decoded = [dequantize_q8_0_row(row, dtype) for row in rows]
    stride = len(decoded[0])
    lookup = host_staging.ArtifactHostLookupTable([weight], desc, eos=0, heads_per_ngram=4)
    try:
        output = memoryview(bytearray(4 * stride))
        for _ in range(2):
            lookup.gather_into(1, (0,), output)
            assert output == b"".join(decoded[i] for i in (1, 3, 1, 5))
        assert batch_sizes == [3]
        lookup.gather_into(2, (0,), output)
        assert output == b"".join(decoded[i] for i in (0, 4, 0, 5))
        assert batch_sizes == [3, 2]
    finally:
        lookup.close()

    embedding = host_staging.ArtifactHostTokenEmbedding(
        weight, {**desc, "host_shape": [1, 32], "offset": 0, "nbytes": 204, "padding_idx": 0}, 6, pin_memory=True,
    )
    try:
        # Q8_0 token embeddings stay mmap-backed and decode rows lazily on demand.
        assert embedding._weight is None
        assert batch_sizes == [3, 2]
        output = bytearray(stride)
        for token in range(6):
            embedding.gather_into(token, (), output)
            assert output == (bytes(stride) if token == 0 else decoded[token])
        # Padding token (0) skips decoding; tokens 1..5 decode once each and hit LRU cache on repeat.
        assert batch_sizes == [3, 2, 1, 1, 1, 1, 1]
        for token in range(6):
            embedding.gather_into(token, (), output)
            assert output == (bytes(stride) if token == 0 else decoded[token])
        assert batch_sizes == [3, 2, 1, 1, 1, 1, 1]
    finally:
        embedding.close()


def test_q8_ple_batch_prefetch_coalesces_mapped_pages(monkeypatch):
    import mmap

    import numpy as np

    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable

    advice = object()
    monkeypatch.setattr(mmap, "MADV_WILLNEED", advice, raising=False)
    page = mmap.PAGESIZE
    calls = []

    class Mapping:
        def __len__(self):
            return 300 * page + page // 4

        def madvise(self, option, start, size):
            calls.append((option, start, size))

    table = ArtifactHostLookupTable.__new__(ArtifactHostLookupTable)
    table._sources = ("ple.bin",)
    table._files = {"ple.bin": (Mapping(), None)}
    table._row_bytes = page // 2

    table._prefetch_shard_rows({"source": 0, "offset": 3 * page // 4}, np.array([10, 1, 598, 0, 5, 2, 1]))

    assert calls == [(advice, 0, 4 * page), (advice, 5 * page, 2 * page), (advice, 299 * page, 5 * page // 4)]


@pytest.mark.parametrize("tokens", [32, 1024])
def test_q8_ple_batch_gather_matches_tokenwise(tmp_path, tokens):
    import numpy as np
    from time import perf_counter

    torch = pytest.importorskip("torch")
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable

    rng = np.random.default_rng(471)
    packed = rng.integers(0, 256, (8192, 4, 34), dtype=np.uint8)
    scales = rng.uniform(-2, 2, (8192, 4)).astype("<f2")
    scales[0, :] = [0.0, -0.0, np.nan, 1.0]
    packed[..., :2] = scales.view(np.uint8).reshape(8192, 4, 2)
    path = tmp_path / "ple.bin"
    path.write_bytes(packed.tobytes())
    row_bytes = packed[0].nbytes
    split = 4096
    descriptor = {
        "encoding": "q8_0", "host_dtype": "bfloat16", "host_shape": [1, 2048], "row_bytes": row_bytes,
        "multipliers": [23703573157769, 20109073645365, 8052911324071], "sizes": [509] * 16,
        "offsets": list(range(0, 8192, 512)),
        "shards": [
            {"source": 0, "offset": 0, "nbytes": split * row_bytes, "row_end": split},
            {"source": 0, "offset": split * row_bytes, "nbytes": split * row_bytes, "row_end": 8192},
        ],
    }
    lookup = ArtifactHostLookupTable([path], descriptor, eos=1, heads_per_ngram=8)
    try:
        prompts = (Path(__file__).resolve().parents[2] / "examples/04-qwen4-35b-a3b"
                   / "nvidia-rtx5060ti-nvfp4/benchmark/prompts.json")
        prompt = torch.tensor(json.loads(prompts.read_text())[str(tokens)])
        output = torch.empty((tokens, 2048), dtype=torch.bfloat16)
        reference = torch.empty_like(output)
        context = (4, 13)
        history = context
        for i, token in enumerate(prompt.tolist()):
            lookup.gather_into(token, history, memoryview(reference[i].view(torch.uint8).numpy()).cast("B"))
            history = (*history[1:], token)
        timings = []
        for _ in range(5):
            start = perf_counter()
            lookup.gather_batch_into(prompt, context, output)
            timings.append(perf_counter() - start)
        assert torch.equal(output.view(torch.uint8), reference.view(torch.uint8))
        if tokens == 1024:
            # Keep a loose wall-clock guard: shared CI runners vary by ~2x
            # (observed 6-12 ms), while this still catches an order-of-magnitude
            # regression in the batched gather path.
            assert min(timings) < 0.05, timings
    finally:
        lookup.close()


@pytest.mark.parametrize("padding_idx", [None, 0])
def test_host_embedding_batch_matches_tokenwise_padding(tmp_path, padding_idx):
    torch = pytest.importorskip("torch")
    from flagmega.runtime.memory.host_staging import ArtifactHostTokenEmbedding

    weights = torch.arange(1, 9, dtype=torch.bfloat16).reshape(4, 2)
    path = tmp_path / "embedding.bin"
    path.write_bytes(weights.view(torch.uint8).numpy().tobytes())
    embedding = ArtifactHostTokenEmbedding(
        path, {"host_shape": [1, 2], "offset": 0, "nbytes": 16, "padding_idx": padding_idx},
        4, pin_memory=False,
    )
    try:
        tokens = torch.tensor([0, 3, 0, 2])
        output = torch.empty_like(weights)
        embedding.gather_batch_into(tokens, (), output)
        expected = torch.empty_like(output)
        for index, token in enumerate(tokens.tolist()):
            embedding.gather_into(token, (), memoryview(expected[index].view(torch.uint8).numpy()).cast("B"))
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
    finally:
        embedding.close()


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("padding_idx", [None, 0])
def test_q8_host_embedding_lazy_batch_matches_tokenwise(tmp_path, dtype, padding_idx):
    import numpy as np

    torch = pytest.importorskip("torch")
    from flagmega.runtime.memory.host_staging import ArtifactHostTokenEmbedding

    rng = np.random.default_rng(123)
    packed = rng.integers(0, 256, (16, 4, 34), dtype=np.uint8)
    scales = rng.uniform(-2, 2, (16, 4)).astype("<f2")
    scales[1, :] = [0.0, -0.0, np.nan, 1.0]
    packed[..., :2] = scales.view(np.uint8).reshape(16, 4, 2)
    path = tmp_path / "q8_embedding.bin"
    path.write_bytes(packed.tobytes())
    row_bytes = packed[0].nbytes
    descriptor = {
        "encoding": "q8_0",
        "host_dtype": dtype,
        "host_shape": [1, 128],
        "row_bytes": row_bytes,
        "offset": 0,
        "nbytes": packed.nbytes,
        "padding_idx": padding_idx,
    }
    embedding = ArtifactHostTokenEmbedding(path, descriptor, 16, pin_memory=True)
    try:
        tokens = torch.tensor([0, 1, 5, 1, 15, 0, 7])
        tdtype = getattr(torch, dtype)
        output = torch.empty((len(tokens), 128), dtype=tdtype)
        expected = torch.empty_like(output)
        embedding.gather_batch_into(tokens, (), output)
        for index, token in enumerate(tokens.tolist()):
            embedding.gather_into(token, (), memoryview(expected[index].view(torch.uint8).numpy()).cast("B"))
        assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
    finally:
        embedding.close()
