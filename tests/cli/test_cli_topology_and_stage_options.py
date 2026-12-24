# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from flagmega.cli import _options, _parser
from flagmega.codegen.triton.candidates import default_triton_candidate_registry
from flagmega.codegen.triton.selection import TritonTirSelectionPolicy
from flagmega.compiler import Compiler
from flagmega.errors import StageError
from flagmega.ir import Placement
from flagmega.options import CompileOptions
from flagmega.targets.nvidia.sm89.target import NvidiaSm89Target
from flagmega.targets.nvidia.sm90.target import NvidiaSm90Target
from flagmega.targets.nvidia.sm120.target import NvidiaSm120Target
from flagmega.targets.core.topology import (
    H20_SXM_78SM, H800_SXM_132SM, RTX_4090_128SM, RTX_5060TI_36SM, RTX_5090_170SM,
)
from tests.passes.test_form_dsa_attention import attention_graph


def _parse(command, *flags):
    return _parser().parse_args([*command.split(), "--input", "in.py", "--output", "out", *flags])


@pytest.mark.parametrize("command", ["compile", "resume", "replay", "stage propose-tir"])
@pytest.mark.parametrize("topology", ["auto", "nvidia-h20-sxm"])
def test_cli_topology_option(command, topology):
    options = _options(_parse(command, "--topology", topology))
    assert options.topology == topology
    assert options.codegen_backend == (None if command.startswith("stage ") else "triton")


@pytest.mark.parametrize("placement", [None, Placement((2, 4), "yx", "bb")])
def test_compiler_topology_and_placement(placement):
    target = Compiler(CompileOptions(topology="nvidia-h20-sxm", placement=placement)).target
    assert target.machine.topology is H20_SXM_78SM
    assert target.options.placements == (placement or Placement((4, 16), "yx", "bb"),)


def test_cli_h20_topology_sizes_gqa_split_kv_workspaces():
    options = _options(_parse("compile", "--target", "nvidia-sm90", "--topology", "nvidia-h20-sxm"))
    graph, _ = attention_graph(width=4096)
    module = Compiler(options).compile(graph).module
    attention = next(item.dispatch for item in module.kernel_definitions
                     if item.dispatch.semantic_op == "nn.dsa_paged_attention_gated")
    workspace = next(item for item in attention.workspaces if item.name == "partial_max")
    assert workspace.type.shape[1].fixed_value == 39


@pytest.mark.parametrize("target_cls", [
    NvidiaSm90Target, NvidiaSm120Target, NvidiaSm89Target,
])
def test_topology_and_placement_commute(target_cls):
    target = target_cls()
    configured = target.with_topology("nvidia-h20-sxm")
    assert configured.bufferization_policy is target.bufferization_policy
    p = Placement((2, 4), "yx", "bb")
    for changed, placement in (
        (configured, Placement((4, 16), "yx", "bb")),
        (target.with_placement(p).with_topology("nvidia-h20-sxm"), p),
        (configured.with_placement(p), p),
    ):
        assert changed.machine.topology is H20_SXM_78SM
        assert changed.options.placements == (placement,)
        assert changed.operation_cost_model.physical_sm_count == H20_SXM_78SM.sm_count
        assert changed.tir_selection_policy.workspace_annotator == changed.machine.annotate_workspaces
        assert changed.tir_selection_policy.registry is target.tir_selection_policy.registry


def test_reconfiguration_preserves_custom_workspace_policy_and_registry():
    placement = Placement((2, 4), "yx", "bb")
    target = NvidiaSm90Target()
    registry = default_triton_candidate_registry()
    target.tir_selection_policy = TritonTirSelectionPolicy(target.machine.annotate_workspaces, registry)
    configured = target.with_topology("nvidia-h20-sxm").with_placement(placement)
    assert configured.tir_selection_policy.workspace_annotator == configured.machine.annotate_workspaces
    assert configured.tir_selection_policy.registry is registry

    def custom_annotator(node, candidates, module, *, mesh_hierarchy):
        return candidates

    custom = TritonTirSelectionPolicy(custom_annotator)
    target = NvidiaSm90Target(tir_selection_policy=custom)
    assert target.with_placement(placement).with_topology("nvidia-h20-sxm").tir_selection_policy is custom


def _mock_device(monkeypatch, major, minor, sm_count, name="Unknown GPU"):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)

    def properties(device):
        assert device == 0
        return SimpleNamespace(name=name, major=major, minor=minor, multi_processor_count=sm_count, L2_cache_size=1024)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)


@pytest.mark.parametrize(("target", "cc", "name", "preset"), [
    ("nvidia-sm90", (9, 0), "NVIDIA H20", H20_SXM_78SM),
    ("nvidia-sm90", (9, 0), "NVIDIA H800 SXM5", H800_SXM_132SM),
    ("nvidia-sm89", (8, 9), "NVIDIA GeForce RTX 4090", RTX_4090_128SM),
    ("nvidia-sm120", (12, 0), "NVIDIA GeForce RTX 5060 Ti", RTX_5060TI_36SM),
    ("nvidia-sm120", (12, 0), "NVIDIA GeForce RTX 5060Ti", RTX_5060TI_36SM),
    ("nvidia-sm120", (12, 0), "NVIDIA GeForce RTX 5090", RTX_5090_170SM),
])
def test_auto_uses_calibrated_preset(monkeypatch, target, cc, name, preset):
    _mock_device(monkeypatch, *cc, preset.sm_count, name)
    assert Compiler(CompileOptions(target=target, topology="auto")).target.machine.topology is preset


def test_auto_distinguishes_h100_from_h800_with_same_sm_count(monkeypatch):
    options = CompileOptions(target="nvidia-sm90", topology="auto")
    _mock_device(monkeypatch, 9, 0, 132, "NVIDIA H100 80GB HBM3")
    topology = Compiler(options).target.machine.topology
    assert (topology.profile_id, topology.sm_count, topology.l2_cache_bytes) == ("auto-nvidia-sm90-132sm", 132, 1024)

    _mock_device(monkeypatch, 9, 0, 132, "NVIDIA H800 SXM5")
    assert Compiler(options).target.machine.topology is H800_SXM_132SM


def test_auto_unknown_device_inherits_target_defaults(monkeypatch):
    _mock_device(monkeypatch, 12, 0, 80)
    target = Compiler(CompileOptions(target="nvidia-sm120", topology="auto")).target
    topology = target.machine.topology
    assert (topology.profile_id, topology.sm_count, topology.l2_cache_bytes) == ("auto-nvidia-sm120-80sm", 80, 1024)
    assert topology.dram_bandwidth_gbps == NvidiaSm120Target().machine.topology.dram_bandwidth_gbps


@pytest.mark.parametrize(("target", "major", "minor"), [
    ("nvidia-sm90", 12, 0), ("nvidia-sm89", 8, 6), ("nvidia-sm120", 12, 1),
])
def test_auto_rejects_wrong_architecture(monkeypatch, target, major, minor):
    _mock_device(monkeypatch, major, minor, 80)
    with pytest.raises(StageError, match="compute capability .* does not match target"):
        Compiler(CompileOptions(target=target, topology="auto"))


def test_auto_requires_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(StageError, match="requires an available CUDA device"):
        Compiler(CompileOptions(topology="auto"))


@pytest.mark.parametrize("target", ["amd-gfx1100", "iluvatar-bi-v150"])
def test_target_without_topology_support(target):
    with pytest.raises(StageError, match="does not support explicit device topologies"):
        Compiler(CompileOptions(target=target, topology="nvidia-h20-sxm"))


@pytest.mark.parametrize("value", ["unknown", 1])
def test_topology_option_validation(value):
    with pytest.raises(ValueError, match="registered preset"):
        Compiler(CompileOptions(topology=value))


@pytest.mark.parametrize("backend", [None, "triton", "cpp"])
def test_stage_codegen_backend(backend):
    flags = () if backend is None else ("--codegen-backend", backend)
    options = _options(_parse("stage propose-tir", "--target", "nvidia-sm90", *flags))
    assert options.codegen_backend == backend
    target = Compiler(options).target
    assert getattr(target, "codegen_backend", None) == backend
    graph, _ = attention_graph(width=4096)
    rewritten = target.form_dsa_attention(graph)
    assert any(node.op == "nn.dsa_paged_attention_gated" for node in rewritten.nodes) == (backend != "cpp")


def test_stage_codegen_backend_help_describes_target_defaults(capsys):
    with pytest.raises(SystemExit) as error:
        _parser().parse_args(["stage", "--help"])
    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Omitting this option leaves codegen_backend unset (None) and preserves target-defined stage defaults." in help_text


@pytest.mark.parametrize(("option", "value"), [
    ("--cpp-max-registers", "128"), ("--cpp-operator-profile", "cta-globaltimer-v1"),
])
def test_stage_rejects_executable_only_options(option, value):
    with pytest.raises(SystemExit) as error:
        _parse("stage propose-tir", option, value)
    assert error.value.code == 2


def test_ascend_with_topology_rebuilds_default_selection_policy_and_preserves_explicit():
    from flagmega.targets.ascend.c220.target import Ascend910Target
    from flagmega.targets.ascend.machine import AscendSelectionPolicy

    base = Ascend910Target()
    assert base.selection_policy.vector_cores == 48
    rebound = base.with_topology("ascend-910b-20aic")
    assert rebound.capability.vector_core_num == 40
    assert rebound.selection_policy.vector_cores == 40

    custom_selection = AscendSelectionPolicy(16)
    explicit = Ascend910Target(selection_policy=custom_selection).with_topology("ascend-910b-20aic")
    assert explicit.selection_policy is custom_selection


@pytest.mark.parametrize(("target_cls", "topology_preset"), [
    (NvidiaSm90Target, "nvidia-h20-sxm"),
    (NvidiaSm120Target, "nvidia-rtx5090"),
    (NvidiaSm89Target, "nvidia-rtx4090"),
])
def test_reconfiguration_updates_rdata_chip_sharding_and_preserves_bufferize_opt_level(target_cls, topology_preset):
    from flagmega.passes.tir.bufferize import FttBufferizationPolicy

    multi_chip = Placement((2, 2, 2), "cyx", "cbb")
    single_chip = Placement((2, 2), "yx", "bb")

    base = target_cls(bufferize_opt_level="fast")
    assert base.bufferization_policy.options.rdata_chip_sharding is False
    assert base.bufferization_policy.options.optimization_level == "fast"

    chained = base.with_topology(topology_preset).with_placement(multi_chip)
    assert chained.bufferization_policy.options.rdata_chip_sharding is True
    assert chained.bufferization_policy.options.optimization_level == "fast"

    back_to_single = chained.with_placement(single_chip)
    assert back_to_single.bufferization_policy.options.rdata_chip_sharding is False
    assert back_to_single.bufferization_policy.options.optimization_level == "fast"

    via_method = target_cls().with_bufferize_opt_level("fast").with_placement(multi_chip)
    assert via_method.bufferization_policy.options.rdata_chip_sharding is True
    assert via_method.bufferization_policy.options.optimization_level == "fast"

    custom_buf = FttBufferizationPolicy(base.machine.bufferization_options())
    explicit = target_cls(bufferization_policy=custom_buf).with_placement(multi_chip)
    assert explicit.bufferization_policy is custom_buf


def test_reconfiguration_preserves_codegen_backend_overrides_and_custom_policies():
    from flagmega.dialects.ftt.rules.promote_packing import FttPackingPolicy
    from flagmega.dialects.ftt.rules.vectorize.policy import FttVectorizationPolicy
    from flagmega.targets.amd.gfx1100.target import AmdGfx1100Target
    from flagmega.targets.amd.gfx1201.target import AmdGfx1201Target
    from flagmega.targets.ascend.c220.target import Ascend910Target

    mesh = Placement((2, 4), "yx", "bb")
    multi_chip = Placement((2, 2, 2), "cyx", "cbb")

    # SM90: codegen_backend, bufferize_opt_level, custom policies, and PDL override + annotator rebinding.
    vec = FttVectorizationPolicy(lane_bytes=8, max_axes=1)
    pack = FttPackingPolicy(vector_bytes=8, k_pack=2)
    sm90 = NvidiaSm90Target(
        codegen_backend="cpp",
        bufferize_opt_level="fast",
        vectorization_policy=vec,
        packing_policy=pack,
        sm90_pdl_ordinary_decode=True,
    )
    for reconfigured in (sm90.with_topology("nvidia-h20-sxm"), sm90.with_placement(mesh)):
        assert reconfigured.codegen_backend == "cpp"
        assert reconfigured.bufferize_opt_level == "fast"
        assert reconfigured.bufferization_policy.options.optimization_level == "fast"
        assert reconfigured.vectorization_policy is vec
        assert reconfigured.packing_policy is pack
        assert reconfigured.sm90_pdl_ordinary_decode is True
        assert reconfigured.tir_selection_policy.workspace_annotator == reconfigured._annotate_pdl_workspaces

    # SM120: codegen_backend, bufferize_opt_level, ordinary_decode, iq4_q8_preparation, explicit catalog.
    custom_catalog = NvidiaSm120Target().triton_implementation_model
    sm120 = NvidiaSm120Target(
        codegen_backend="cpp",
        bufferize_opt_level="fast",
        ordinary_decode=True,
        enable_iq4_q8_preparation=True,
        triton_implementation_model=custom_catalog,
    )
    assert sm120.machine._implementation_model is custom_catalog
    for reconfigured in (sm120.with_topology("nvidia-rtx5090"), sm120.with_placement(mesh)):
        assert reconfigured.codegen_backend == "cpp"
        assert reconfigured.bufferize_opt_level == "fast"
        assert reconfigured.ordinary_decode is True
        assert reconfigured.enable_iq4_q8_preparation is True
        assert reconfigured.triton_implementation_model is custom_catalog
        assert reconfigured.machine._implementation_model is custom_catalog

    # Ascend: codegen_backend, bufferize_opt_level, and multi-chip rdata_chip_sharding.
    ascend = Ascend910Target(codegen_backend="cpp", bufferize_opt_level="fast")
    ascend_mc = ascend.with_topology("ascend-910b-20aic").with_placement(multi_chip)
    assert ascend_mc.codegen_backend == "cpp"
    assert ascend_mc.bufferize_opt_level == "fast"
    assert ascend_mc.bufferization_policy.options.rdata_chip_sharding is True
    assert ascend_mc.selection_policy.vector_cores == 40

    # AMD RDNA: with_placement preserves policies, codegen_backend, bufferize_opt_level, and updates rdata sharding.
    for rdna_cls in (AmdGfx1100Target, AmdGfx1201Target):
        rdna = rdna_cls(codegen_backend="cpp", bufferize_opt_level="fast", vectorization_policy=vec)
        rdna_mc = rdna.with_placement(multi_chip)
        assert rdna_mc.codegen_backend == "cpp"
        assert rdna_mc.bufferize_opt_level == "fast"
        assert rdna_mc.vectorization_policy is vec
        assert rdna_mc.bufferization_policy.options.rdata_chip_sharding is True
        assert rdna_mc.bufferization_policy.options.optimization_level == "fast"


def test_for_profile_reconfiguration_keeps_profile_and_annotator_coherent():
    from dataclasses import replace

    from flagmega import ir as fm
    from tests.compiler_host import compiler_for_target
    from flagmega.contracts.target import ModuleProfile
    from flagmega.targets.ftt.triton_policies import FttExecutionDomainPolicy
    from flagmega.targets.nvidia.sm90.pdl_policy import Sm90PdlExecutionDomainPolicy

    # P0-2: non-PDL for_profile() -> with_topology("nvidia-h20-sxm") must rebind annotator end-to-end.
    graph, _ = attention_graph(width=4096)
    t_after = NvidiaSm90Target().for_profile(ModuleProfile.from_module(graph)).with_topology("nvidia-h20-sxm")
    assert t_after.tir_selection_policy.workspace_annotator == t_after.machine.annotate_workspaces
    assert t_after.tir_selection_policy.workspace_annotator.__self__.topology is H20_SXM_78SM
    compiled = compiler_for_target(t_after).compile(graph).module
    attention = next(
        item.dispatch for item in compiled.kernel_definitions
        if item.dispatch.semantic_op == "nn.dsa_paged_attention_gated"
    )
    workspace = next(item for item in attention.workspaces if item.name == "partial_max")
    assert workspace.type.shape[1].fixed_value == 39

    sm120_after = NvidiaSm120Target().for_profile(ModuleProfile.from_module(graph)).with_topology("nvidia-rtx5090")
    assert sm120_after.tir_selection_policy.workspace_annotator == sm120_after.machine.annotate_workspaces
    assert sm120_after.tir_selection_policy.workspace_annotator.__self__.topology is RTX_5090_170SM

    # P0-1 (SM90 PDL): for_profile(pdl_profile) -> with_topology keeps PDL coherent; with_placement disables PDL cleanly.
    b = fm.IRBuilder(dialect="ftt", stage="graph")
    x = b.var("x", fm.tensor_type("bfloat16", (1, 128)), id="x")
    out = b.call("math.silu", [x], fm.tensor_type("bfloat16", (1, 128)), id="out")
    b.function("main", (x,), (out,))
    pdl_mod = replace(b.build(entry="main"), metadata={"sm90_pdl_ordinary_decode": True, "tokens_per_call": 1})
    t_pdl = NvidiaSm90Target().for_profile(ModuleProfile.from_module(pdl_mod))
    assert t_pdl.sm90_pdl_ordinary_decode is True
    assert isinstance(t_pdl.execution_domain_policy, Sm90PdlExecutionDomainPolicy)

    t_pdl_h20 = t_pdl.with_topology("nvidia-h20-sxm")
    assert t_pdl_h20.sm90_pdl_ordinary_decode is True
    assert isinstance(t_pdl_h20.execution_domain_policy, Sm90PdlExecutionDomainPolicy)
    assert t_pdl_h20.tir_selection_policy.workspace_annotator == t_pdl_h20._annotate_pdl_workspaces
    assert t_pdl_h20.tir_selection_policy.workspace_annotator.__self__ is t_pdl_h20

    t_pdl_mc = t_pdl.with_placement(Placement((2, 2, 2), "cyx", "cbb"))
    assert t_pdl_mc.sm90_pdl_ordinary_decode is False
    assert type(t_pdl_mc.execution_domain_policy) is FttExecutionDomainPolicy
    assert t_pdl_mc.tir_selection_policy.workspace_annotator == t_pdl_mc.machine.annotate_workspaces
    assert t_pdl_mc.tir_selection_policy.registry.provider_for("nn.rms_qkv_proj") is None

    # P0-1 (SM120 decode & prefill): with_topology keeps profile flags; multi-block with_placement drops decode registry.
    sm120_dec_mod = replace(
        b.build(entry="main"),
        metadata={"scope": "text-decoder", "hidden_size": 5120, "tokens_per_call": 1, "fp32_residual_fusions": True},
    )
    s0 = NvidiaSm120Target().with_placement(Placement((1,), "x", "b")).for_profile(
        ModuleProfile.from_module(sm120_dec_mod),
    )
    assert s0.ordinary_decode is True
    assert s0.enable_iq4_q8_preparation is True
    assert s0.fp32_residual_fusions is True
    s_topo = s0.with_topology("nvidia-rtx5090")
    assert s_topo.ordinary_decode is True
    assert s_topo.enable_iq4_q8_preparation is True
    assert s_topo.fp32_residual_fusions is True
    assert s_topo.tir_selection_policy.workspace_annotator == s_topo.machine.annotate_workspaces
    assert s_topo.tir_selection_policy.workspace_annotator.__self__.topology is RTX_5090_170SM

    s_multi = s0.with_placement(Placement((2, 4), "yx", "bb"))
    assert s_multi.ordinary_decode is False
    assert s_multi.enable_iq4_q8_preparation is False
    assert s_multi.fp32_residual_fusions is False
    assert s_multi.tir_selection_policy.registry.provider_for("nn.gqa_decode_attn") is None

    sm120_prefill_mod = replace(
        b.build(entry="main"),
        metadata={"shape_bucket": {"bucket": "prefill_short"}, "fp32_residual_fusions": True},
    )
    sp0 = NvidiaSm120Target().with_placement(Placement((1,), "x", "b")).for_profile(
        ModuleProfile.from_module(sm120_prefill_mod),
    )
    assert sp0.symbolic_prefill is True
    sp_topo = sp0.with_topology("nvidia-rtx5090")
    assert sp_topo.symbolic_prefill is True
    assert sp_topo.tir_selection_policy.workspace_annotator.__self__.topology is RTX_5090_170SM

    # P0-3: PDL target -> with_bufferize_opt_level("fast") -> with_topology("nvidia-h20-sxm") rebinds PDL annotator.
    p2 = NvidiaSm90Target(sm90_pdl_ordinary_decode=True).with_bufferize_opt_level("fast").with_topology("nvidia-h20-sxm")
    assert p2.sm90_pdl_ordinary_decode is True
    assert p2.bufferize_opt_level == "fast"
    assert p2.tir_selection_policy.workspace_annotator == p2._annotate_pdl_workspaces
    assert p2.tir_selection_policy.workspace_annotator.__self__ is p2
    assert p2.tir_selection_policy.workspace_annotator.__self__.machine.topology is H20_SXM_78SM


def test_reconfiguration_preserves_post_init_mutations_and_duck_typed_bufferization_policy():
    from dataclasses import replace

    from flagmega.passes.tir.bufferize import FttBufferizationPolicy
    from flagmega.targets.amd.gfx1100.target import AmdGfx1100Target
    from flagmega.targets.ascend.c220.target import Ascend910Target
    from flagmega.targets.ascend.machine import AscendSelectionPolicy

    # P1-1: post-init mutations must survive with_placement / with_topology.
    sm90 = NvidiaSm90Target()
    custom_sm90_cat = replace(sm90.triton_implementation_model, name="mutated-custom")
    sm90.triton_implementation_model = custom_sm90_cat
    assert sm90.with_placement(Placement((2, 4), "yx", "bb")).triton_implementation_model is custom_sm90_cat

    rdna = AmdGfx1100Target()
    custom_rdna_cat = replace(rdna.triton_implementation_model, name="mutated-amd")
    rdna.triton_implementation_model = custom_rdna_cat
    assert rdna.with_placement(Placement((8, 24), "yx", "bb")).triton_implementation_model.name == "mutated-amd"

    asc = Ascend910Target()
    custom_sel = AscendSelectionPolicy(16)
    asc.selection_policy = custom_sel
    assert asc.with_topology("ascend-910b-20aic").selection_policy is custom_sel

    sm90_buf = NvidiaSm90Target()
    custom_buf = FttBufferizationPolicy(sm90_buf.machine.bufferization_options())
    sm90_buf.bufferization_policy = custom_buf
    assert sm90_buf.with_placement(Placement((2, 2, 2), "cyx", "cbb")).bufferization_policy is custom_buf

    # P1-2: duck-typed bufferization_policy lacking .options must still work with bufferize_opt_level.
    class _StubBufferizationPolicy:
        def with_optimization_level(self, level):
            return ("rebuilt", level)

    stub_target = NvidiaSm90Target(bufferization_policy=_StubBufferizationPolicy(), bufferize_opt_level="fast")
    assert stub_target.bufferization_policy == ("rebuilt", "fast")
