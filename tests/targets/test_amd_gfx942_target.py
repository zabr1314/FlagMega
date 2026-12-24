# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU verification for the AMD CDNA3 (gfx942 / Instinct MI300X) target, HAL, and serving hooks."""

import ast
from dataclasses import replace
from types import SimpleNamespace

import pytest

from flagmega import ir as fm
from flagmega import targets
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.codegen.triton import render_triton_package
from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError, IRSchemaError, IRVerificationError, RuntimeContractError, StageError
from flagmega.importer import VLLM_INDUCTOR_LEVEL3, apply_numerical_profile, import_qwen3_model
from flagmega.options import CompileOptions, parse_placement
from flagmega.runtime.core.module import _validate_artifact_device
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.hal.amd.hal import AmdDeviceHal, rdna_resident_launch
from flagmega.serving.hardware import detect_hardware, parse_hardware_spec, resolve_hardware
from flagmega.targets.amd import AmdCapability, AmdGfx942Machine, gfx942_capability
from flagmega.targets.amd.gfx942.target import AmdGfx942Target
from tests.targets.test_amd_gguf_compilation import assert_rdna_source, projection

torch = pytest.importorskip("torch")


def _fake_rocm_torch(arch, *, hip="6.4.0", sm_count=304, l2_cache=4 << 20, name="AMD Instinct MI300X"):
    # Match real PyTorch _CudaDeviceProperties attributes (no shared_memory_per_multiprocessor).
    props = SimpleNamespace(
        name=name,
        major=9,
        minor=4,
        multi_processor_count=sm_count,
        L2_cache_size=l2_cache,
        total_memory=192 * 1024**3,
        gcnArchName=arch,
        max_threads_per_multi_processor=2048,
    )
    cuda = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_properties=lambda _device: props,
    )
    return SimpleNamespace(
        cuda=cuda,
        version=SimpleNamespace(hip=hip),
        device=lambda value: SimpleNamespace(index=0, name=value),
    )


def test_amd_gfx942_target_registration_and_capability():
    assert "amd-gfx942" in targets.target_names()
    assert "amd-mi300x" in targets.topology_preset_names()
    assert "amd-mi308x" in targets.topology_preset_names()

    target = targets.get_target("amd-gfx942")
    assert isinstance(target, AmdGfx942Target)
    assert target.name == "amd-gfx942"
    assert target.codegen_platform == "amd"
    assert target.codegen_architecture == "gfx942"
    assert target.policy_version == "pyftt-amd-gfx942/v0"

    cap = target.capability
    assert cap == gfx942_capability()
    assert cap.gfx_arch == "gfx942"
    assert cap.package_profile == "amd-gfx942"
    assert cap.warp_size == 64
    assert cap.max_registers_per_sm == 131072
    assert cap.max_shared_memory_bytes == 65536
    assert cap.supports_wmma is True
    assert cap.supports_fp8 is False
    assert cap.supports_fp8_mma is False
    assert cap.supports_async_copy is False
    assert AmdCapability.from_data(cap.to_data()) == cap

    assert target.machine.topology == targets.AMD_MI300X_304CU
    assert target.machine.roofline_topology == targets.AMD_MI300X_304CU
    assert target.machine.topology.tensor_core_mac_per_sm_cycle == 1024
    assert target.options.placements == (fm.Placement((18, 16), "yx", "bb"),)
    cost = target.machine.distributed_operation_cost_model()
    assert cost.physical_sm_count == 304
    assert cost.tensor_core_mac_per_cycle == 1024
    assert cost.chip_global_read_bytes_per_cycle == round(5300.0 / 2.1)


def test_amd_gfx942_with_placement_and_with_topology(monkeypatch):
    base = AmdGfx942Target()
    explicit = fm.Placement((16, 16), "yx", "bb")
    rebound = base.with_placement(explicit)
    assert type(rebound) is AmdGfx942Target
    assert rebound.options.placements == (explicit,)
    assert rebound.machine.topology == targets.AMD_MI300X_304CU
    with pytest.raises(TypeError):
        base.with_placement("yx=16x16/bb")

    smaller = replace(targets.AMD_MI300X_304CU, profile_id="amd-mi300a-test", sm_count=228)
    assert base.with_topology(smaller).options.placements == (fm.Placement((14, 16), "yx", "bb"),)
    assert rebound.with_topology(smaller).options.placements == (explicit,)

    # Explicit 80-CU MI308X preset selects power-of-2 4x16 (64-CTA) cooperative grid <= 80 CUs.
    mi308x_target = base.with_topology("amd-mi308x")
    assert mi308x_target.machine.topology == targets.AMD_MI308X_80CU
    assert mi308x_target.options.placements == (fm.Placement((4, 16), "yx", "bb"),)
    assert mi308x_target.machine.distributed_operation_cost_model().physical_sm_count == 80
    assert rebound.with_topology("amd-mi308x").options.placements == (explicit,)

    for foreign in ("nvidia-h800-sxm", "ascend-910c-24aic"):
        with pytest.raises(IRSchemaError, match="does not match"):
            AmdGfx942Target(topology=foreign)
        with pytest.raises(IRSchemaError, match="does not match"):
            base.with_topology(foreign)

    # Even when ROCm reports per-XCD 4 MiB L2_cache_size, MI300X keeps its 256 MiB MALL preset identity.
    fake = _fake_rocm_torch("gfx942:sramecc+:xnack-", l2_cache=4 << 20, name="AMD Instinct MI300X")
    monkeypatch.setattr(torch, "cuda", fake.cuda)
    monkeypatch.setattr(torch.version, "hip", fake.version.hip, raising=False)
    detected = targets.detect_device_topology_for_target(base)
    assert detected is targets.AMD_MI300X_304CU
    assert detected.l2_cache_bytes == 256 << 20

    # Named 80-CU MI308X matches AMD_MI308X_80CU identity and preserves 256 MiB MALL over per-XCD 4 MiB L2.
    mi308x_named = _fake_rocm_torch(
        "gfx942:sramecc+:xnack-", sm_count=80, l2_cache=4 << 20, name="AMD Instinct MI308X",
    )
    monkeypatch.setattr(torch, "cuda", mi308x_named.cuda)
    detected_308 = targets.detect_device_topology_for_target(base)
    assert detected_308 is targets.AMD_MI308X_80CU
    assert detected_308.l2_cache_bytes == 256 << 20

    # Containerized MI308X where HIP reports empty or None props.name keeps live 80-CU count and 256 MiB MALL
    # without guessing an unverified SKU name, and sizes the cooperative grid to 4x16 (64 CTAs).
    for raw_name in ("", None):
        mi308x_unnamed = _fake_rocm_torch("gfx942:sramecc+:xnack-", sm_count=80, l2_cache=4 << 20, name=raw_name)
        monkeypatch.setattr(torch, "cuda", mi308x_unnamed.cuda)
        detected_unnamed = targets.detect_device_topology_for_target(base)
        assert detected_unnamed.profile_id == "auto-amd-gfx942-80cu"
        assert detected_unnamed.sm_count == 80
        assert detected_unnamed.l2_cache_bytes == 256 << 20
        assert base.with_topology(detected_unnamed).options.placements == (fm.Placement((4, 16), "yx", "bb"),)

    # Full-model runtime integration helper must auto-detect 80-CU MI308X on both default and supplied-model paths.
    from tests.integration.qwen3.test_amd_full_model_runtime import _compiler_for

    for supplied_model in (False, True):
        compiler = _compiler_for("amd-gfx942", supplied_model=supplied_model)
        assert compiler.target.machine.topology.sm_count == 80
        assert compiler.target.options.placements == (fm.Placement((4, 16), "yx", "bb"),)

    # Zero CU count falls back to default sm_count cleanly.
    zero_cu = _fake_rocm_torch("gfx942:sramecc+:xnack-", sm_count=0, l2_cache=4 << 20, name="")
    monkeypatch.setattr(torch, "cuda", zero_cu.cuda)
    assert targets.detect_device_topology_for_target(base).sm_count == 304

    # Non-gfx942 RDNA targets use their own roofline_topology (never fabricating MI300X HBM3/MALL specs).
    rdna_fake = _fake_rocm_torch("gfx1100:sramecc+:xnack-", sm_count=48, l2_cache=6 << 20, name="Radeon PRO W7900")
    monkeypatch.setattr(torch, "cuda", rdna_fake.cuda)
    rdna_detected = targets.detect_device_topology_for_target(targets.get_target("amd-gfx1100"))
    assert rdna_detected.profile_id == "auto-amd-gfx1100-48cu"
    assert rdna_detected.dram_bandwidth_gbps == 960
    assert rdna_detected.l2_cache_bytes == 6 << 20
    with pytest.raises(StageError, match="no default profile"):
        targets.detect_device_topology(expected_platform="amd", target_name="amd-gfx1100")

    # MI325X (different SKU name) falls back to auto profile rather than silently binding MI300X preset.
    mi325x = _fake_rocm_torch("gfx942:sramecc+:xnack-", l2_cache=256 << 20, name="AMD Instinct MI325X")
    monkeypatch.setattr(torch, "cuda", mi325x.cuda)
    assert targets.detect_device_topology_for_target(base).profile_id == "auto-amd-gfx942-304cu"

    wrong_arch = _fake_rocm_torch("gfx1201:sramecc+:xnack-", sm_count=32, name="AMD Radeon AI PRO R9700")
    monkeypatch.setattr(torch, "cuda", wrong_arch.cuda)
    with pytest.raises(StageError, match="does not match"):
        targets.detect_device_topology_for_target(base)

    # CUDA-not-ROCm (hip=None) must fail cleanly before querying CUDA properties.
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(
        torch,
        "cuda",
        SimpleNamespace(is_available=lambda: (_ for _ in ()).throw(AssertionError("should not probe CUDA"))),
    )
    with pytest.raises(StageError, match="ROCm/HIP"):
        targets.detect_device_topology_for_target(base)


def test_amd_gfx942_annotate_workspaces_forwards_topology():
    from tests.integration.qwen3.helpers import full_checkpoint_wmma

    checkpoint = full_checkpoint_wmma(
        num_hidden_layers=1,
        hidden=128,
        intermediate=128,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=8,
        vocab=64,
    )
    imported = import_qwen3_model(checkpoint, block_size=256, num_blocks=16)
    pa_node = next(node for node in imported.nodes if node.op == "nn.paged_attention")
    impl = next(
        item
        for item in portable_triton_implementation_model().implementations
        if item.id == "tir.paged_attention_split.ordinary_split_kv"
    )
    candidate = fm.Candidate(
        impl.id,
        parameters={**dict(impl.parameters), "family": impl.family, "variant": impl.variant},
    )
    ws_304 = AmdGfx942Machine(topology="amd-mi300x").annotate_workspaces(
        pa_node, (candidate,), imported, mesh_hierarchy=(1,),
    )[0].parameters["workspaces"]
    ws_80 = AmdGfx942Machine(topology="amd-mi308x").annotate_workspaces(
        pa_node, (candidate,), imported, mesh_hierarchy=(1,),
    )[0].parameters["workspaces"]
    assert ws_304 and ws_80
    # 16 heads: MI300X (304 CUs) -> min(8, ceil(304/16)) = 8 splits; MI308X (80 CUs) -> 5 splits.
    assert tuple(dim.fixed_value for dim in ws_304[0]["type"].shape) == (16, 8)
    assert tuple(dim.fixed_value for dim in ws_80[0]["type"].shape) == (16, 5)


def test_amd_gfx942_implementation_model_invariants():
    cap = AmdGfx942Machine._COOPERATIVE_MAX_WARPS
    for target in (AmdGfx942Target(), AmdGfx942Target(triton_implementation_model=portable_triton_implementation_model())):
        model = target.triton_implementation_model
        assert all(impl.variant != "packed_k_major_threaded_fma" for impl in model.implementations)
        for impl in model.implementations:
            warps = dict(impl.parameters).get("compute_num_warps")
            assert warps is None or warps <= cap
            # Wave32 async-copy pipelines must never be admitted on wave64 CDNA3.
            if target.capability.supports(impl.requires):
                assert "async_copy" not in impl.requires


@pytest.mark.parametrize(("heads", "placement", "expected_split"), [
    (16, None, {(0, 18)}),
    (32, None, {(0, 18)}),
    (24, "yx=12x24/bb", {(0, 12)}),
    (16, "yx=4x16/bb", {(0, 4)}),
    (24, "yx=4x16/bb", {(1, 16)}),
])
def test_amd_gfx942_paged_attention_split_plan(heads, placement, expected_split):
    from tests.integration.qwen3.helpers import full_checkpoint_wmma

    checkpoint = full_checkpoint_wmma(
        num_hidden_layers=1,
        hidden=heads * 8,
        intermediate=128,
        num_attention_heads=heads,
        num_key_value_heads=4,
        head_dim=8,
        vocab=64,
    )
    opts = CompileOptions(
        target="amd-gfx942",
        placement=parse_placement(placement) if placement else None,
        shape_bucket_segment=0,
    )
    module = Compiler(opts).compile(import_qwen3_model(checkpoint), stop_after="decompose-paged-attention").module
    partials = [node for node in module.nodes if node.op == "ftt.paged_attention_partial"]
    assert partials
    assert {(node.attrs["split_hierarchy_axis"], node.attrs["split_count"]) for node in partials} == expected_split


@pytest.mark.parametrize(("segment", "label", "placement", "use_l3"), [
    (0, "decode-default", None, True),
    (0, "decode-16x16", "yx=16x16/bb", False),
    (1, "prefill-16x16", "yx=16x16/bb", False),
])
def test_amd_gfx942_qwen3_bf16_prefill_and_decode_compile_clean_artifacts(tmp_path, segment, label, placement, use_l3):
    from tests.integration.qwen3.helpers import full_checkpoint

    checkpoint = full_checkpoint(num_hidden_layers=1)
    imported = import_qwen3_model(checkpoint)
    if use_l3:
        imported = apply_numerical_profile(imported, VLLM_INDUCTOR_LEVEL3)
    compiled = Compiler(
        CompileOptions(
            target="amd-gfx942",
            shape_bucket_segment=segment,
            placement=parse_placement(placement) if placement else None,
        )
    ).compile(imported).module
    assert compiled.stage == "bufferized_tir"

    artifact = write_artifact(
        compiled, tmp_path / f"qwen3-gfx942-{label}", target="amd-gfx942", checkpoint=checkpoint, emit_executable=True,
    )
    manifest, loaded = load_artifact(artifact)
    assert loaded.semantic_hash == compiled.semantic_hash
    assert manifest["codegen"]["platform"] == "amd"
    source = (artifact / "generated_kernels.py").read_text()
    ast.parse(source)
    assert "s_prefetch_data" not in source
    assert "_flagmega_amd_uniform_parameter" not in source
    assert "tl.float8e4nv" not in source
    assert "BlockEncoding" not in source


@pytest.mark.parametrize(("family", "encoding"), [
    ("block_fp8", "IQ4_XS"),
    ("block_fp8", "Q4_K"),
    ("matmul_glu", "IQ4_XS"),
])
def test_amd_gfx942_gguf_compiles_with_portable_amd_source(tmp_path, family, encoding):
    compiler = Compiler(CompileOptions(target="amd-gfx942"))
    proposed = compiler.compile(projection(family, encoding), stop_after="propose-tir").module
    final = compiler.compile(proposed).module
    package = render_triton_package(final, tmp_path)
    source = (tmp_path / package["source"]).read_text()
    compile(source, package["source"], "exec")
    assert_rdna_source(source)


def test_amd_gfx942_rejects_ocp_fp8_e4m3fn():
    with pytest.raises(IRVerificationError, match="fp8"):
        Compiler(CompileOptions(target="amd-gfx942")).compile(projection("block_fp8", None), stop_after="propose-tir")


def test_amd_gfx942_hal_validation_wave64_contract_and_launch_admission(monkeypatch):
    _validate_artifact_device(_fake_rocm_torch("gfx942"), "cuda:0", "amd-gfx942")
    _validate_artifact_device(_fake_rocm_torch("gfx942:sramecc+:xnack-"), "cuda:0", "amd-gfx942")

    for bad_arch in ("gfx1100", "gfx1201", ""):
        with pytest.raises(RuntimeContractError):
            _validate_artifact_device(_fake_rocm_torch(bad_arch), "cuda:0", "amd-gfx942")
    with pytest.raises(RuntimeContractError, match="ROCm/HIP"):
        _validate_artifact_device(_fake_rocm_torch("gfx942", hip=None), "cuda:0", "amd-gfx942")

    hal = builtin_device_hal("amd-gfx942")
    assert isinstance(hal, AmdDeviceHal)
    assert hal.shared_memory_capacity("amd-gfx942") == 65536

    cdna_contract = hal.build_resource_contract(
        {"num_warps": 4}, "amd-gfx942", capability_snapshot=gfx942_capability().to_data(),
    )
    assert cdna_contract.warp_size == 64
    assert cdna_contract.register_file_capacity_per_sm == 131072
    assert cdna_contract.registers_per_thread_limit == 512
    assert cdna_contract.shared_memory_capacity_bytes == 65536
    assert cdna_contract.forbid_spills is False
    assert cdna_contract.reports_ptxas_resource_fields is False

    rdna_contract = hal.build_resource_contract({"num_warps": 4}, "amd-gfx1201")
    assert rdna_contract.warp_size == 32
    assert rdna_contract.register_file_capacity_per_sm == 65536
    assert rdna_contract.registers_per_thread_limit == 256

    fake = _fake_rocm_torch("gfx942:sramecc+:xnack-")
    monkeypatch.setattr(torch, "cuda", fake.cuda)
    monkeypatch.setattr(torch.version, "hip", fake.version.hip, raising=False)
    props = hal.query_device_properties("cuda:0", "amd-gfx942")
    assert props.warp_size == 64
    assert props.sm_count == 304
    assert props.max_shared_memory_bytes == 65536
    assert props.max_threads_per_sm == 2048
    assert hal.query_device_properties("cuda:0", "amd-gfx1201").warp_size == 32

    with hal.compilation_knobs("amd-gfx942"):
        pass

    compiled = SimpleNamespace(
        metadata=SimpleNamespace(launch_cooperative_grid=True, num_ctas=1, num_warps=4, warp_size=64, shared=26688),
        function=0x1234,
    )
    assert rdna_resident_launch(compiled, (288, 1, 1), 0, occupancy=lambda *_: 1) is None


def test_amd_gfx942_serving_hardware_detection_and_aliases():
    for device_name, sm_count, expected_hw in (
        ("AMD Instinct MI300X", 304, "amd-mi300x"),
        ("AMD Instinct MI300X VF", 304, "amd-mi300x"),
        ("AMD Instinct MI308X", 80, "amd-mi308x"),
        ("AMD Instinct MI325X", 304, "amd-mi325x"),
        ("AMD Instinct MI300A", 228, "amd-mi300a"),
    ):
        fake = _fake_rocm_torch("gfx942:sramecc+:xnack-", sm_count=sm_count, name=device_name)
        profile = detect_hardware(torch_module=fake)
        assert profile.vendor == "amd"
        assert profile.target == "amd-gfx942"
        assert profile.hardware == expected_hw
        assert profile.arch == "gfx942"

    # Ambiguous or empty gfx942 device names must NOT blindly guess a specific SKU.
    unnamed = detect_hardware(torch_module=_fake_rocm_torch("gfx942:sramecc+:xnack-", sm_count=80, name=""))
    assert unnamed.target == "amd-gfx942"
    assert unnamed.hardware == "amd-gfx942-unknown"
    generic = detect_hardware(
        torch_module=_fake_rocm_torch("gfx942:sramecc+:xnack-", sm_count=80, name="AMD Instinct Graphics")
    )
    assert generic.target == "amd-gfx942"
    assert generic.hardware == "amd-instinct-graphics"

    assert parse_hardware_spec("mi300x") == ("amd", "amd-gfx942", "gfx942", "amd-mi300x")
    assert parse_hardware_spec("instinct-mi300x") == ("amd", "amd-gfx942", "gfx942", "amd-mi300x")
    assert parse_hardware_spec("mi308x") == ("amd", "amd-gfx942", "gfx942", "amd-mi308x")
    assert parse_hardware_spec("instinct-mi308x") == ("amd", "amd-gfx942", "gfx942", "amd-mi308x")
    resolved = resolve_hardware(hardware="mi300x")
    assert resolved.target == "amd-gfx942"
    assert resolved.hardware == "amd-mi300x"
    assert resolved.device == "cuda:0"
    resolved_308 = resolve_hardware(hardware="mi308x")
    assert resolved_308.target == "amd-gfx942"
    assert resolved_308.hardware == "amd-mi308x"
    assert resolved_308.device == "cuda:0"

    for arch_only in ("amd-gfx942", "gfx942"):
        with pytest.raises(ArtifactError, match="architecture target, not a specific hardware card model"):
            resolve_hardware(hardware=arch_only)
