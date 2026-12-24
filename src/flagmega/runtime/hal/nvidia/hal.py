# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA device validation and Triton compilation bounds."""

from collections.abc import Mapping
from dataclasses import replace

from flagmega.abi.memory.residency_contracts import SM120_MAX_SHARED_MEMORY_BYTES
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
from flagmega.runtime.hal.base import BaseDeviceHal
from flagmega.runtime.hal.nvidia import residency as nvidia_residency


class NvidiaDeviceHal(BaseDeviceHal):
    platform = "nvidia"
    compute_capabilities = {"nvidia-sm89": (8, 9), "nvidia-sm90": (9, 0), "nvidia-sm120": (12, 0)}
    shared_memory_limits = {
        "nvidia-sm89": 101376, "nvidia-sm90": 227328, "nvidia-sm120": SM120_MAX_SHARED_MEMORY_BYTES,
    }

    def validate_device(self, torch, device, target):
        super().validate_device(torch, device, target)
        capability = tuple(torch.cuda.get_device_capability(torch.device(device)))
        expected = self.compute_capabilities[target]
        if capability != expected:
            raise RuntimeContractError(f"Artifact target {target} requires capability {expected}, got {capability}.")

    def verify_joint_dag_device(self, device, target):
        if not self.supports_target(target):
            return super().verify_joint_dag_device(device, target)
        props = self.query_device_properties(device, target)
        if props.compute_capability != self.compute_capabilities[target]:
            architecture = target.removeprefix("nvidia-").upper()
            raise RuntimeContractError(f"Concurrent kernel programs require an {architecture} device.")
        return props

    def configure_joint_shared_carveout(self, prepared, required_bytes, physical_capacity):
        from flagmega.runtime.hal.nvidia.function_config import configure_joint_shared_carveout

        return configure_joint_shared_carveout(prepared, required_bytes, physical_capacity)

    def build_resource_contract(self, codegen, target, *, capability_snapshot=None,
                                requires_grid_wide_sync=False, device=None, diagnostic_resources=None):
        if diagnostic_resources is not None and target != "nvidia-sm90":
            raise ArtifactError("Diagnostic resources require the NVIDIA SM90 Triton runtime.")
        contract = super().build_resource_contract(
            codegen, target, capability_snapshot=capability_snapshot,
            requires_grid_wide_sync=requires_grid_wide_sync, device=device,
        )
        return replace(contract, diagnostic_resources=diagnostic_resources)

    def compilation_options(self, contract, target, *, floating_point_contract=None,
                            num_stages=None, launch_pdl=None):
        options = super().compilation_options(
            contract, target, floating_point_contract=floating_point_contract, num_stages=num_stages,
        )
        libraries: dict[str, str] = {}
        if not self._direct_cubin_active():
            try:
                from triton.backends.nvidia.distributed import Distributed

                libraries = Distributed().get_extern_libs()
            except ImportError:
                libraries = {}
        if libraries:
            # Dependencies must participate in the JIT cache key.
            options["extern_libs"] = dict(sorted(libraries.items()))
        if launch_pdl is not None:
            if type(launch_pdl) is not bool:
                raise ValueError("launch_pdl requires a strict bool and NVIDIA target.")
            if launch_pdl and contract.requires_grid_wide_sync:
                raise ValueError("PDL cannot be combined with grid-wide synchronization.")
            options["launch_pdl"] = launch_pdl
        options["ptx_options"] = f"--minnctapersm={contract.resident_blocks_per_sm}"
        return options

    def supports_triton_step_graph(self, device):
        return str(device).startswith("cuda")

    def minimum_workspace_bytes(self, codegen: Mapping[str, object]) -> int:
        return 32768 if nvidia_residency.needs_trace_workspace(codegen) else 0

    def triton_program_context(self, module):
        v2_calls = nvidia_residency.four_row_calls(module)
        from flagmega.abi.formats.iq4_xs_q8_1 import warp_per_row as wpr
        planned_calls = module.metadata.get('codegen_package_plan', {}).get('calls', ())
        wpr_calls = {call["call"]: call for call in planned_calls if call.get("variant") in wpr.WPR_VARIANTS}
        from flagmega.abi.formats.iq4_xs_q8_1 import warp_row
        warp_row_calls = {call["call"]: call for call in planned_calls
                          if call.get("variant") in warp_row.VARIANTS}
        from flagmega.abi.memory.residency_contracts import MLP_DOWN_ALL_VARIANTS
        down_calls = {call["call"] for call in planned_calls if call.get("variant") in MLP_DOWN_ALL_VARIANTS}
        return v2_calls, wpr_calls, warp_row_calls, down_calls

    def _program_residency(self, module, target, spec, grid, contract, context):
        from flagmega.abi.formats.iq4_xs_q8_1 import warp_per_row as wpr
        from flagmega.abi.formats.iq4_xs_q8_1 import warp_row

        v2_calls, wpr_calls, warp_row_calls, down_calls = context
        contract = nvidia_residency.residency_contract(
            module, spec, target, grid, contract, v2_calls,
        )
        declared_occupancy = spec.get("compile_options", {})
        if (target == "nvidia-sm120" and down_calls.intersection(spec.get("calls", ()))
                and isinstance(declared_occupancy, Mapping)
                and declared_occupancy.get("ptx_options", "").startswith("--minnctapersm=")):
            try:
                min_ctas = int(declared_occupancy["ptx_options"].removeprefix("--minnctapersm="))
            except ValueError as exc:
                raise ArtifactError("Invalid down-projection residency option.") from exc
            if min_ctas < 1:
                raise ArtifactError("Invalid down-projection residency option.")
            contract = replace(contract, resident_blocks_per_sm=min_ctas)
        warp_row_entries = warp_row_calls.keys() & set(spec.get("calls", ()))
        if warp_row_entries:
            name = next(iter(warp_row_entries))
            dispatch = kernel_dispatch_for_call(module, module.node_map[name])
            call = warp_row_calls[name]
            if dispatch is None or dispatch.microkernel.variant != call["variant"]:
                raise ArtifactError("Missing typed warp-row Q8 call.")
            from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
            from flagmega.ir.types.distributed_inference import tensor_of

            node = module.node_map[name]
            rows = tensor_of(module.node_map[node.inputs[0]].type).shape[0].fixed_value
            params = dispatch.microkernel.parameters
            checked = warp_row.parameters(call["family"], dispatch.semantic_attrs,
                                          rows=rows, variant=call["variant"],
                                          num_warps=params["num_warps"], maxnreg=params["maxnreg"])
            expected = {key: checked[key] for key in (
                "num_warps", "num_ctas", "num_stages", "maxnreg",
                "enable_fp_fusion", "enable_static_shared", "ptx_options")}
            recipe = TaskLaunchRecipe.from_data(checked["task_mapping"])
            if (len(spec["calls"]) != 1 or target != "nvidia-sm120"
                    or contract.requires_grid_wide_sync or spec.get("program_kind") != "ordinary"
                    or tuple(grid) != recipe.grid_upper_bound or declared_occupancy != expected):
                raise ArtifactError("Invalid warp-row Q8 compile options.")
            contract = replace(contract, resident_blocks_per_sm=int(
                expected["ptx_options"].removeprefix("--minnctapersm=")))
        wpr_entries = wpr_calls.keys() & set(spec.get("calls", ()))
        if wpr_entries:
            from flagmega.ir.types.distributed_inference import tensor_of

            name = next(iter(wpr_entries))
            call = wpr_calls[name]
            node = module.node_map[name]
            dispatch = kernel_dispatch_for_call(module, node)
            if dispatch is None or dispatch.microkernel.variant != call["variant"]:
                raise ArtifactError("Missing typed warp-per-row Q8 call.")
            family = call["family"]
            rows = tensor_of(module.node_map[node.inputs[0]].type).shape[0].fixed_value
            if rows not in range(1, 7) or call["variant"] != wpr.variant_for(family, rows):
                raise ArtifactError("Invalid token extent for warp-per-row Q8.")
            recipe = wpr.recipe(family, dispatch.semantic_attrs, rows=rows)
            expected = wpr.compile_options(family, call["variant"], rows=rows)
            if (len(spec["calls"]) != 1 or target != "nvidia-sm120"
                    or contract.requires_grid_wide_sync or spec.get("program_kind") != "ordinary"
                    or spec.get("launch_recipe") != recipe.to_data()
                    or tuple(grid) != recipe.grid_upper_bound
                    or declared_occupancy != expected):
                raise ArtifactError("Invalid warp-per-row Q8 launch or compile options.")
            # The frozen ptxas CTA target also bounds resources when preparing the cubin.
            min_ctas = int(expected["ptx_options"].removeprefix("--minnctapersm="))
            contract = replace(contract, resident_blocks_per_sm=min_ctas)
        return contract

    def triton_program_options(self, module, target, device, spec, grid, contract, context):
        contract = self._program_residency(module, target, spec, grid, contract, context)
        _, _, _, down_calls = context
        if 'launch_pdl' in spec:
            import torch

            pdl = spec['launch_pdl']
            if self._direct_cubin_active():
                supports_pdl = True
            else:
                try:
                    from triton.backends.nvidia.compiler import CUDAOptions

                    supports_pdl = 'launch_pdl' in CUDAOptions.__dataclass_fields__
                except ImportError:
                    supports_pdl = True
            if (type(pdl) is not bool
                    or not supports_pdl
                    or (pdl and (contract.requires_grid_wide_sync
                                 or torch.cuda.get_device_capability(device)[0] < 9))):
                raise ArtifactError('launch_pdl requires a strict bool and a compatible NVIDIA backend/device.')
        calls = spec.get("calls", ())
        dispatch = None
        if len(calls) == 1 and not contract.requires_grid_wide_sync:
            node = module.node_map.get(calls[0])
            if node is not None:
                dispatch = kernel_dispatch_for_call(module, node)
        default_occupancy = dispatch is not None and dispatch.facts.get("use_default_ptxas_occupancy") is True
        options = self.compilation_options(
            contract, target,
            floating_point_contract=module.metadata.get("floating_point_contract"),
            num_stages=dispatch.resolved_parameters.get("num_stages") if default_occupancy else None,
            launch_pdl=spec.get("launch_pdl"),
        )
        if default_occupancy:
            options.pop("ptx_options", None)
        if dispatch is not None and dispatch.microkernel is not None:
            from flagmega.abi.programs.routed_experts import NATIVE_FAMILIES

            if dispatch.microkernel.family in NATIVE_FAMILIES:
                options["enable_fp_fusion"] = dispatch.resolved_parameters["enable_fp_fusion"]
        if self._is_whole_head_gdn(module, target, spec):
            options["enable_fp_fusion"] = False
        if 'maxnreg' in spec:
            contract = replace(contract, registers_per_thread_limit=min(
                contract.registers_per_thread_limit, spec['maxnreg']))
            options['maxnreg'] = spec['maxnreg']
        contract = nvidia_residency.register_limit(spec, contract)
        if 'enable_static_shared' in spec:
            if type(spec['enable_static_shared']) is not bool:
                raise ArtifactError('enable_static_shared requires a strict bool and NVIDIA target.')
            if self._direct_cubin_active():
                supports_static_shared = True
            else:
                try:
                    from triton.backends.nvidia.compiler import CUDAOptions

                    supports_static_shared = 'enable_static_shared' in CUDAOptions.__dataclass_fields__
                except ImportError:
                    supports_static_shared = True
            if not supports_static_shared:
                raise ArtifactError('Backend has no enable_static_shared compilation option.')
            options['enable_static_shared'] = spec['enable_static_shared']
        if (target == "nvidia-sm120" and len(spec.get("calls", ())) == 1
                and down_calls.intersection(spec["calls"])
                and spec.get("compile_options", {}).get("ptx_options") == ""):
            options.pop("ptx_options", None)
        nvidia_residency.apply_program_compile_options(module, spec, target, options)
        return contract, options

    def _is_whole_head_gdn(self, module, target, spec):
        for call in spec.get("calls", ()):
            node = module.node_map.get(call)
            if getattr(node, "metadata", {}).get("lowered_from") != "nn.gdn_recurrent_core":
                continue
            if spec.get("task_owner_partition"):
                return True
            if target == "nvidia-sm90":
                dispatch = kernel_dispatch_for_call(module, node)
                if dispatch is not None and dispatch.microkernel.facts.get("phased_whole_head") is True:
                    return True
        return False

    @staticmethod
    def _direct_cubin_active() -> bool:
        from flagmega.runtime.backends.triton.precompiled_cubins import active_cubin_bundle

        bundle = active_cubin_bundle()
        return bundle is not None and bundle.direct_launch

    def verify_triton_program_resources(self, spec, instance, context):
        nvidia_residency.verify_prepared_residency(spec, instance)
        if context[1].keys() & set(spec.get("calls", ())):
            resources = instance.resource_report
            compiled = instance.compiled_kernel
            if (resources["shared_memory_bytes"] or compiled.n_spills
                    or getattr(compiled.metadata, "ptxas_spill_store_bytes", 0)
                    or getattr(compiled.metadata, "ptxas_spill_load_bytes", 0)):
                raise ArtifactError("Warp-per-row Q8 requires zero shared memory and register spills.")
