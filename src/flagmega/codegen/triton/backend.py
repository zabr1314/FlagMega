# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton implementation of the artifact code generation contract."""

import os
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from flagmega.abi.package.package_descriptor import describe_execution_package
from flagmega.abi.programs.contracts import PROGRAM_SOURCE_KIND, program_source_records, program_source_section_name
from flagmega.codegen.artifact_sections import program_source_sections, verify_program_source_sections
from flagmega.codegen.backend_options import validate_builtin_options
from flagmega.codegen.package_diagnostics import dump_schedules
from flagmega.codegen.triton.layout.platforms.nvidia.readonly_layout import validate_layout_section
from flagmega.codegen.triton.renderer import render_triton_package
from flagmega.contracts.codegen import ArtifactSectionSpec, CodegenRenderRequest
from flagmega.errors import ArtifactError
from flagmega.io.artifact_paths import resolve_artifact_path
from flagmega.io.file_integrity import hash_file


class TritonCodegenBackend:
    name = "triton"
    package_kind = "tir_call_graph/v1"
    source_section_kind = "codegen.triton-python/v1"

    def validate_options(self, backend_options, *, target, emit_executable):
        validate_builtin_options(
            backend_options, target=target, backend=self.name, emit_executable=emit_executable,
        )

    def supports_expert_bank(self, target):
        return target == "nvidia-sm120"

    def plan_package(self, module, target, kernels):
        return target.plan_execution_programs(module, kernels)

    def describe_package_abi(self, module):
        return describe_execution_package(
            module, pool_function_arguments=module.metadata["codegen_template_target"]["platform"] != "ascend"
        ).to_data()

    def render_artifact(self, request: CodegenRenderRequest):
        codegen = render_triton_package(
            request.module, request.destination, dumper=request.dumper,
            triton_trace=request.backend_options.get("triton_trace"),
            readonly_layout_policy=request.backend_options.get("readonly_layout_policy"),
        )
        sections = list(program_source_sections(codegen))
        layout = codegen.get("triton_readonly_layout")
        if layout is not None:
            sections.append(ArtifactSectionSpec(
                "codegen.readonly_layout", "flagmega.triton-readonly-layout/v1", layout["file"],
            ))
        trace = codegen.get("triton_trace")
        if trace is not None:
            sections.extend(ArtifactSectionSpec(
                f"diagnostic.trace.{field}", f"diagnostic.trace-{field}/v1", trace[field + "_file"],
            ) for field in ("config", "dictionary"))
        return codegen, tuple(sections)

    def required_sections(self, manifest):
        codegen = manifest.get("codegen")
        programs = program_source_sections(codegen) if isinstance(codegen, dict) else ()
        return {"codegen.source": self.source_section_kind, **{spec.name: spec.kind for spec in programs}}

    def verify_manifest_codegen(self, artifact, manifest, sections_by_name):
        codegen = manifest["codegen"]
        validate_layout_section(artifact, codegen, sections_by_name, manifest["semantic_hash"])
        verify_program_source_sections(codegen, sections_by_name, supported=True)

    def verify_artifact_module(self, artifact, manifest, module):
        codegen = manifest["codegen"]
        if any("q8_schedule" in scope for scope in (manifest.get("metadata", {}), module.metadata, codegen)):
            from flagmega.codegen.triton.programs.kernel_programs import verify_q8_schedule_export

            verify_q8_schedule_export(
                manifest, module, program_source_records(codegen),
            )

    def validate_refresh(self, manifest):
        if manifest["codegen"].get("triton_trace") is not None:
            raise ArtifactError(
                "Diagnostic trace artifacts require fresh emission with an explicit trace configuration."
            )
        if manifest["codegen"].get("triton_readonly_layout") is not None:
            raise ArtifactError("Readonly device-layout artifacts require fresh emission with an explicit policy.")

    def refresh_artifact(self, artifact, manifest, module, *, dumper=None, kernel_rewrite=None):
        self.validate_refresh(manifest)
        with TemporaryDirectory(prefix=".flagmega-codegen-", dir=artifact) as directory:
            staging = Path(directory)
            codegen = render_triton_package(module, staging, dumper=dumper)
            source = f"codegen/{codegen['source_sha256']}.py"
            source_path = resolve_artifact_path(artifact, source)
            source_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(resolve_artifact_path(staging, codegen["source"]), source_path)
            program_records = []
            sections = []
            for record in program_source_records(codegen):
                relative = f"codegen/programs/{record['source_sha256']}/{record['symbol']}.py"
                destination = resolve_artifact_path(artifact, relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    os.replace(resolve_artifact_path(staging, record["source"]), destination)
                if hash_file(destination) != record["source_sha256"]:
                    raise ArtifactError("Existing program source differs from the rendered source identity.")
                program_records.append({**record, "source": relative})
                sections.append(ArtifactSectionSpec(program_source_section_name(record), PROGRAM_SOURCE_KIND, relative))
        return {**codegen, "source": source,
                **({"program_sources": program_records} if program_records else {})}, tuple(sections)

    def dump_schedules(self, module, dumper):
        dump_schedules(module, dumper)


@cache
def builtin_tir_backend_services():
    """Compose the TIR policies used by the built-in target families."""
    from flagmega.codegen.triton.candidates.platforms.nvidia.decode import (
        sm90_pdl_selection_policy,
        sm120_selection_policy,
    )
    from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import launch_geometries
    from flagmega.codegen.triton.candidates.workspaces import attach_workspace_requirements
    from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
    from flagmega.codegen.triton.catalogs.platforms.ascend.c220 import ascend_triton_implementation_model
    from flagmega.codegen.triton.catalogs.platforms.enflame.gcu400 import enflame_triton_implementation_model
    from flagmega.codegen.triton.catalogs.platforms.espressif.esp32p4 import scalar_catalog
    from flagmega.codegen.triton.catalogs.platforms.iluvatar.bi_v150 import iluvatar_triton_implementation_model
    from flagmega.codegen.triton.catalogs.platforms.nvidia.common import _ordinary_portable_model
    from flagmega.codegen.triton.catalogs.platforms.nvidia.sm90 import _sm90_implementation_model
    from flagmega.codegen.triton.catalogs.platforms.nvidia.sm120 import sm120_catalog
    from flagmega.codegen.triton.layout.fusion import fusion_rules
    from flagmega.codegen.triton.lowering import TritonTirLoweringPolicy
    from flagmega.codegen.triton.microkernels import (
        TritonMicroKernelSelectionPolicy,
        default_triton_microkernel_registry,
    )
    from flagmega.codegen.triton.selection import TritonTirSelectionPolicy, rebind_selection_policy
    from flagmega.contracts.tir_backend import TirBackendServices

    return TirBackendServices(
        portable_catalog=portable_triton_implementation_model,
        ordinary_catalog=_ordinary_portable_model,
        catalogs={
            "nvidia-sm90": _sm90_implementation_model,
            "nvidia-sm120": sm120_catalog,
            "ascend": ascend_triton_implementation_model,
            "enflame": enflame_triton_implementation_model,
            "espressif-esp32p4": scalar_catalog,
            "iluvatar": iluvatar_triton_implementation_model,
        },
        selection=TritonTirSelectionPolicy,
        lowering=TritonTirLoweringPolicy,
        microkernel_selection=lambda: TritonMicroKernelSelectionPolicy(default_triton_microkernel_registry()),
        rebind_selection=rebind_selection_policy,
        selection_policies={
            "nvidia-sm90-pdl": sm90_pdl_selection_policy,
            "nvidia-sm120": sm120_selection_policy,
        },
        geometry_providers={"nvidia-sm120": launch_geometries},
        annotate_workspaces=attach_workspace_requirements,
        fusion_rules=fusion_rules,
    )
