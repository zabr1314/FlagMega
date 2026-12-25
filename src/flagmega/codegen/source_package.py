# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project a verified execution ABI into the source template call graph."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import prod

from flagmega.abi.diagnostics.trace_schema import LAYER_ARGUMENT
from flagmega.abi.memory.descriptor_resources import DescriptorResources
from flagmega.abi.package.call_abi import dynamic_grid_expressions
from flagmega.abi.package.dim_format import emit_triton_scalar_type
from flagmega.abi.package.package_descriptor import ExecutionPackageDescriptor
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.runtime_binding import (
    DEVICE_CONTEXT_ABI,
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    DEVICE_CONTEXT_MODE,
    runtime_dimension_arguments,
)
from flagmega.abi.programs.counter_lifetime import (
    call_writes_published_before_next_statement,
    counter_call_is_grid_fenced,
)
from flagmega.abi.programs.prefetch import PREFETCH_PROGRESS_SLOTS
from flagmega.abi.programs.schedule import memory_barriers_for_function
from flagmega.codegen.block_scaled_precision import block_scaled_precision_supports_target
from flagmega.contracts.codegen import load_source_package_services
from flagmega.errors import CodegenError
from flagmega.ir import IRModule, execution_calls_of

COUNTER_SLOT_ARGUMENT = "_flagmega_counters"


@dataclass(frozen=True)
class SourcePackageServices:
    prepare_kernel_calls: Callable
    build_pipeline_source_schedule: Callable
    describe_kernel_programs: Callable
    function_call_storage_roots: Callable
    emit_function_call_arguments: Callable
    counter_contract: Callable
    attach_flat_sme_calls: Callable
    add_next_invocation_qkv_prefetch: Callable
    add_split_k_weight_tile_prefetch: Callable
    amd_uniform_parameters: Callable
    trace_plan: Callable
    plan_readonly_layout: Callable
    finish_layout_data: Callable
    select_iluvatar_readonly_layouts: Callable


def default_source_services() -> SourcePackageServices:
    return load_source_package_services()


def project_source_package(
    module: IRModule,
    abi: ExecutionPackageDescriptor,
    *,
    services: SourcePackageServices,
    resolve_templates: Callable,
    descriptor_schema: str,
    pool_function_arguments: bool,
    template_target: tuple[str, str] | None = None,
    specialize_readonly_layout: bool = False,
    triton_trace=None,
    readonly_layout_policy=None,
) -> dict[str, object]:
    """Extend the execution ABI with source expressions and program namespaces."""
    platform, architecture = template_target or (abi.target_platform, abi.target_architecture)
    abi = abi.source_data()
    package_plan = abi["package_plan"]
    launch = abi["launch_contract"]
    plan_launch = package_plan["launch"]
    root_schedule = abi["root_schedule"]
    function_names = [abi["entry"], *abi["reachable_functions"]]
    bindings = abi["runtime_bindings"]
    encoded_calls, nvidia_readonly_plan = _project_kernel_calls(
        module, abi, services, bindings, function_names, platform, readonly_layout_policy
    )

    trace_plan = None
    if triton_trace is not None:
        trace_plan = services.trace_plan(module, bindings, encoded_calls, triton_trace)

    cooperative = bool(plan_launch.get("cooperative_grid", False))
    mesh = _mesh_context(launch.get("grid_mesh")) if cooperative else _local_mesh(launch.get("grid_mesh"))
    # A chip/node coordinate comes from the FlagCX runtime context rather
    # than the per-rank Triton launch grid.  Thread that context through every
    # generated wrapper as one tuple of runtime handles so nested calls and
    # kernel helpers observe the same topology without address specialization.
    needs_device_dptr = bool(mesh.get("mesh_requires_device_dptr", False))
    _thread_device_context(bindings, encoded_calls, needs_device_dptr)

    counter_slots = _attach_device_counters(
        module, services, platform, architecture, encoded_calls, function_names, bindings
    )

    # Templates and validators that read a pool by its storage ask for the name runtime
    # binding gave it, since a user argument spelled like the storage may have moved it.
    for function_name, function_calls in encoded_calls.items():
        pool_names = {str(pool["storage"]): str(pool["name"]) for pool in bindings[function_name]["pools"]}
        for call in function_calls:
            call["pool_arguments"] = {
                storage: name for storage, name in pool_names.items() if name in call["arguments"]
            }
    root_binding = bindings[module.entry]
    replicated_block_runtime_pool = any(
        int(pool.get("scope_count", 1)) > 1
        and pool.get("scope") == "block"
        and pool.get("scope_index") == "program_id_x"
        for pool in root_binding["pools"]
    )
    root_signature = [str(value) for value in root_binding["signature"]]
    dimension_names = list(runtime_dimension_arguments(root_binding).values())
    generated_descriptor_specs = DescriptorResources()
    source_schedule, pipeline_schedule, entry_events = _project_entry_schedule(
        services,
        module,
        bindings,
        encoded_calls,
        generated_descriptor_specs,
        pool_function_arguments,
        cooperative,
        triton_trace,
        platform,
        architecture,
        mesh,
    )

    wrappers = [call for name in function_names for call in encoded_calls[name]]
    _annotate_wrappers(source_schedule, wrappers, encoded_calls)

    grid_barrier_axis_groups = _attach_grid_barrier_axis_groups(
        entry_events,
        source_schedule,
        mesh,
    )
    device_window_storage = _device_window_storage(wrappers, root_binding)
    # Ordinary entries execute one program. Cooperative wrappers retain the
    # chip-local reduction groups derived from their physical buffer ABI;
    # logical mesh_size also counts device/node replicas of the allocation.
    if not cooperative:
        for call in wrappers:
            if call["family"] == "add_norm_stats":
                call["owner_count"] = 1
                call["owner_index"] = "0"
            elif call["family"] == "greedy_sample":
                call["partial_owner_count"] = 1
                call["partial_owner_index"] = "0"

    readonly_layout = None if nvidia_readonly_plan is None else dict(nvidia_readonly_plan.data["device_layout"])
    if platform == "iluvatar" and architecture == "bi_v150" and int(plan_launch["num_warps"]) == 16:
        services.attach_flat_sme_calls(encoded_calls, source_schedule)
        # A shared image must have one canonical weight layout. The
        # decode-only SME repack changes the byte offsets for prefill.
        if specialize_readonly_layout and not module.metadata.get("shared_bucket_readonly"):
            readonly_layout = services.select_iluvatar_readonly_layouts(module, wrappers)
    amd_prefetch = services.add_next_invocation_qkv_prefetch(
        source_schedule["device_functions"] if source_schedule else (),
        encoded_calls,
        platform=platform,
        architecture=architecture,
    )
    if cooperative:
        amd_prefetch = (
            services.add_split_k_weight_tile_prefetch(
                wrappers,
                mesh,
                platform=platform,
                architecture=architecture,
            )
            or amd_prefetch
        )
    _validate_call_targets(platform, architecture, encoded_calls, plan_launch)

    (
        raw_templates,
        kernel_templates,
        descriptor_specs,
        offset_tables,
        signature,
        scalar_arguments,
        typed_signature_arguments,
        typed_signature,
        dynamic_descriptors,
    ) = _project_entry_signature(
        package_plan,
        resolve_templates,
        platform,
        architecture,
        generated_descriptor_specs,
        root_signature,
        source_schedule,
        needs_device_dptr,
        root_binding,
    )

    descriptor = {
        "schema": descriptor_schema,
        "symbol": str(launch["entry"]),
        "grid": [int(value) for value in plan_launch["grid"]],
        "num_warps": int(plan_launch["num_warps"]),
        "dynamic_argument_indices": [
            *range(len(root_binding["arguments"])), *dynamic_descriptors,
            *range(len(signature) - len(dimension_names), len(signature)),
        ],
        "signature_arguments": [name for name in signature],
        "pool_arguments": {str(pool["storage"]): str(pool["name"]) for pool in root_binding["pools"]},
        "typed_signature_arguments": typed_signature_arguments,
        "signature": typed_signature,
        "scalar_arguments": list(scalar_arguments),
        "host_tensor_descriptor_specs": plain_package_value(descriptor_specs),
        "function_offset_tables": plain_package_value(offset_tables),
        "function_schedule": plain_package_value(root_schedule),
        # The logical context is not an external buffer or memory-pool root.
        # Only the generated entry expands it into two runtime scalar handles.
        "runtime_binding": plain_package_value(
            {
                **root_binding,
                "signature": [
                    name for name in root_binding["signature"] if name not in {"device_dptr", COUNTER_SLOT_ARGUMENT}
                ],
            }
        ),
        "replicated_block_runtime_pool": replicated_block_runtime_pool,
        "render_calls": wrappers,
        "mtp_state_snapshots": bool(module.metadata.get("mtp_state_snapshots", False)),
        **({"triton_readonly_device_layout": readonly_layout} if readonly_layout is not None else {}),
        **(
            {
                "triton_readonly_layout": services.finish_layout_data(
                    nvidia_readonly_plan, plain_package_value(descriptor_specs)
                )
            }
            if nvidia_readonly_plan is not None
            else {}
        ),
        "entry_events": entry_events,
        "pipeline_schedule": pipeline_schedule,
        "device_functions": source_schedule["device_functions"] if source_schedule else [],
        "amd_prefetch": amd_prefetch,
        **({"counter_slots": counter_slots, "counter_slot_argument": COUNTER_SLOT_ARGUMENT} if counter_slots else {}),
        "amd_uniform_parameters": services.amd_uniform_parameters(platform, architecture),
        "use_tle": pipeline_schedule is not None or cooperative,
        "kernel_templates": kernel_templates,
        "kernel_template_specs": plain_package_value(raw_templates),
        "platform": platform,
        "target_architecture": architecture,
        "distributed_entry": cooperative,
        "distributed_device_dptr": needs_device_dptr,
        "device_context_abi": DEVICE_CONTEXT_ABI if needs_device_dptr else None,
        # A kernel that reads a peer chip's instance addresses it inside the
        # FlagCX symmetric window, so the runtime has to register this pool
        # itself rather than a placeholder allocation.
        "device_window_storage": device_window_storage,
        "grid_barrier_axis_groups": grid_barrier_axis_groups,
        **mesh,
        **_shared_template_context(wrappers),
    }
    if trace_plan is not None:
        trace_plan.finish(descriptor)
    descriptor.update(services.describe_kernel_programs(module, package_plan, descriptor))
    if dimension_names:
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        for spec in descriptor.get("kernels", ()):
            if "launch_recipe" in spec:
                grid = dynamic_grid_expressions(TaskLaunchRecipe.from_data(spec["launch_recipe"]))
                if grid is not None:
                    spec["dynamic_grid_expressions"] = grid
    if "persistent_window_resources" in module.metadata:
        from flagmega.ir.schemas.persistent_window import plan_window_resources

        descriptor["persistent_window_resources"] = plan_window_resources(
            module.metadata["persistent_window_resources"],
            root_binding["pools"],
            descriptor.get("kernels"),
            device_window_storage,
        )
    return descriptor


def _project_entry_signature(
    package_plan,
    resolve_templates,
    platform,
    architecture,
    generated_descriptor_specs,
    root_signature,
    source_schedule,
    needs_device_dptr,
    root_binding,
):
    raw_templates = package_plan.get("kernel_templates")
    if not isinstance(raw_templates, (tuple, list)):
        raise CodegenError("TIR package plan has no kernel-template closure.")
    kernel_templates = resolve_templates(raw_templates, platform, architecture)
    descriptor_specs = _merge_host_tensor_descriptor_specs(
        _host_tensor_descriptor_specs(package_plan, root_signature),
        tuple(generated_descriptor_specs),
        root_signature,
    )
    descriptor_names = [str(value["name"]) for value in descriptor_specs]
    offset_tables = source_schedule["function_offset_tables"] if source_schedule else []
    entry_signature = [
        field for name in root_signature for field in (DEVICE_CONTEXT_ARGUMENTS if name == "device_dptr" else (name,))
    ]
    dimensions = runtime_dimension_arguments(root_binding).values()
    signature = [*entry_signature, *descriptor_names, *(table["name"] for table in offset_tables), *dimensions]
    if len(signature) != len(set(signature)):
        raise CodegenError(
            "TIR entry ABI requires unique argument names across buffers, "
            "device context, descriptors and function offset tables."
        )
    scalar_arguments = {
        str(value["name"]): str(value["scalar_dtype"])
        for value in root_binding["arguments"]
        if value.get("runtime_value_kind") == "scalar"
    }
    scalar_arguments.update(dict.fromkeys(dimensions, "int32"))
    if needs_device_dptr:
        scalar_arguments.update({name: "int64" for name in DEVICE_CONTEXT_HANDLES})
    typed_signature_arguments = [
        f"{name}: tl.constexpr" if needs_device_dptr and name == DEVICE_CONTEXT_MODE else name for name in signature
    ]
    typed_signature = ",\n    ".join(
        f"{name}: {emit_triton_scalar_type(scalar_arguments[name])}"
        if name in scalar_arguments and name not in dimensions else typed_name
        for name, typed_name in zip(signature, typed_signature_arguments, strict=True)
    )
    external_names = {str(value["name"]) for value in root_binding["arguments"]}
    descriptor_base = len(entry_signature)
    dynamic_descriptors = [
        descriptor_base + index for index, spec in enumerate(descriptor_specs) if str(spec["source"]) in external_names
    ]
    return (
        raw_templates,
        kernel_templates,
        descriptor_specs,
        offset_tables,
        signature,
        scalar_arguments,
        typed_signature_arguments,
        typed_signature,
        dynamic_descriptors,
    )


def _validate_call_targets(platform, architecture, encoded_calls, plan_launch):
    if platform != "nvidia":
        for calls in encoded_calls.values():
            for call in calls:
                if call.get("arithmetic") == "chunk_bf16" or call.get("request_prefill") is not None:
                    raise CodegenError("KDA chunk_bf16 requires NVIDIA PTX fast math.")
                if call.get("family") == "rotary_embedding" and call.get("parameters", {}).get("bounded_accurate_trig"):
                    raise CodegenError("Bounded accurate rotary trigonometry requires NVIDIA PTX.")
                if any(
                    call.get(key)
                    for key in (
                        "iq4_xs_dp4a",
                        "iq4_schedule",
                        "q6_k_dp4a",
                        "q6_k_dp4a_prequantized",
                        "q5_k_dp4a",
                        "q5_k_dp4a_v2",
                        "q5_k_dp4a_v3",
                        "q5_k_dp4a_v4",
                    )
                ):
                    raise CodegenError("The selected quantized kernel requires NVIDIA PTX.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("decode_schedule") == "bf16_mma" for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("DSA bf16_mma requires the NVIDIA SM90 target.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("kda_reduction_layout") == "warp_k" for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("KDA warp_k requires the NVIDIA SM90 target.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("norm_stats_reduction_algorithm") == "fma_1024" for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("NormStats fma_1024 requires the NVIDIA SM90 target.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("norm_stats_reduction_layout") == "contiguous_8" or call.get("norm_partial_reduction") == "global_tree"
        for calls in encoded_calls.values()
        for call in calls
    ):
        raise CodegenError("Contiguous NormStats/global-tree finalization requires the NVIDIA SM90 target.")
    if int(plan_launch["num_warps"]) < 2 and any(
        call.get("norm_stats_reduction_algorithm") == "fma_1024" for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("NormStats fma_1024 requires at least two compute warps.")
    # A resumed raw TIR call also has to satisfy the approximation's target
    # contract; candidate filtering alone cannot protect this entry point.
    if any(
        not block_scaled_precision_supports_target(call.get("semantic_attrs", {}), platform, architecture)
        for calls in encoded_calls.values()
        for call in calls
    ):
        raise CodegenError("SM90 reciprocal activation quantization requires the NVIDIA SM90 target.")


def _annotate_wrappers(source_schedule, wrappers, encoded_calls):
    device_function_names = (
        {definition["function"] for definition in source_schedule.get("device_functions", ())}
        if source_schedule is not None
        else set()
    )
    for name, calls in encoded_calls.items():
        for call in calls:
            call["device_function_parent"] = name in device_function_names
    # A stage the schedule invokes once per loop trip shares one pipe instance
    # across trips, so its template renders a trip-base offset and leaves the
    # stream open; mark those wrappers before any template sees them.
    if source_schedule is not None:
        trip_scoped, trip_dynamic = _trip_scoped_stage_calls(source_schedule)
        for call in wrappers:
            call_id = str(call.get("call"))
            if call_id in trip_scoped:
                call["trip_scoped_pipe"] = True
            if call_id in trip_dynamic:
                call["trip_scoped_dynamic"] = True


def _project_entry_schedule(
    services,
    module,
    bindings,
    encoded_calls,
    generated_descriptor_specs,
    pool_function_arguments,
    cooperative,
    triton_trace,
    platform,
    architecture,
    mesh,
):
    if runtime_dimension_arguments(bindings[module.entry]):
        bindings = {
            name: {**binding, "signature": [*binding["signature"], *runtime_dimension_arguments(binding).values()]}
            for name, binding in bindings.items()
        }
    root_signature = bindings[module.entry]["signature"]
    root_actuals = {str(name): str(name) for name in root_signature}
    root_storage = {str(name): (str(name), 0) for name in root_signature}
    source_schedule = services.build_pipeline_source_schedule(
        module,
        bindings,
        encoded_calls,
        lambda function_name, call, actuals, storage, path, descriptor_specs: _kernel_source_event(
            call,
            actuals,
            storage,
            descriptor_specs,
            path,
            memory_dependencies=(),
        ),
        _instantiate_descriptor_requests,
        pool_function_arguments=pool_function_arguments,
        reuse_cta_pipes=(
            cooperative
            and pool_function_arguments
            and triton_trace is None
            and platform == "nvidia"
            and architecture == "sm90"
            and not mesh.get("mesh_requires_device_dptr")
        ),
    )
    pipeline_schedule = source_schedule if source_schedule and source_schedule["stages"] else None
    if source_schedule is not None:
        generated_descriptor_specs.extend(source_schedule["host_tensor_descriptor_specs"])
    entry_events = (
        _expand_entry_events(
            module,
            module.entry,
            bindings,
            encoded_calls,
            root_actuals,
            (),
            root_storage,
            generated_descriptor_specs,
            (),
            services=services,
        )
        if source_schedule is None
        else source_schedule["consumer_events"]
    )
    return source_schedule, pipeline_schedule, entry_events


def _attach_device_counters(module, services, platform, architecture, encoded_calls, function_names, bindings):
    # Template-requested device counters (see TritonTemplateRegistry.counter_slots)
    # reach only the calls that use them and the functions on paths to those.
    # Each call gets its own counters, and only when the execution IR proves that
    # a grid-wide barrier separates its executions (counter_lifetime); a call
    # without that proof gets no counter_base and must not use counters.
    counters_per_call, counter_families = services.counter_contract(platform, architecture)
    if counters_per_call < 0:
        raise CodegenError("A template registry requested a negative number of counters.")
    counter_slots = 0
    counter_users = set()
    for name, calls in encoded_calls.items():
        for call in calls:
            if str(call.get("family")) in counter_families and counter_call_is_grid_fenced(
                module, name, str(call.get("call", ""))
            ):
                call["counter_base"] = counter_slots
                counter_slots += counters_per_call
                # Whether blocks may write rows other blocks own (the tile queue).
                call["writes_published"] = call_writes_published_before_next_statement(
                    module, name, str(call.get("call", ""))
                )
                counter_users.add(name)
    while True:
        callers = {
            name
            for name in function_names
            if name not in counter_users
            and any(
                event["kind"] == "function_call" and str(event["callee"]) in counter_users
                for event in bindings[name]["call_abi"]["events"]
            )
        }
        if not callers:
            break
        counter_users |= callers
    if module.entry not in counter_users:
        counter_slots = 0
        counter_users = set()
        for calls in encoded_calls.values():
            for call in calls:
                call.pop("counter_base", None)
                call.pop("writes_published", None)
    for name in counter_users:
        bindings[name]["signature"] = [*bindings[name]["signature"], COUNTER_SLOT_ARGUMENT]
        for call in encoded_calls[name]:
            if "counter_base" not in call:
                continue
            descriptor_parameters = tuple(call.get("descriptor_parameters", ()))
            pointer_count = len(call["arguments"]) - len(descriptor_parameters)
            call["arguments"] = [
                *call["arguments"][:pointer_count],
                COUNTER_SLOT_ARGUMENT,
                *call["arguments"][pointer_count:],
            ]
            call["signature"] = ", ".join(call["arguments"])
    return counter_slots


def _thread_device_context(bindings, encoded_calls, needs_device_dptr):
    if needs_device_dptr:
        for binding in bindings.values():
            binding["signature"] = [*binding["signature"], "device_dptr"]
        for calls in encoded_calls.values():
            for call in calls:
                descriptor_parameters = tuple(call.get("descriptor_parameters", ()))
                pointer_count = len(call["arguments"]) - len(descriptor_parameters)
                pointer_arguments = list(call["arguments"][:pointer_count])
                descriptors = list(call["arguments"][pointer_count:])
                if "device_dptr" not in pointer_arguments:
                    pointer_arguments.append("device_dptr")
                call["arguments"] = [*pointer_arguments, *descriptors]
                call["signature"] = ", ".join(call["arguments"])


def _project_kernel_calls(module, abi, services, bindings, function_names, platform, readonly_layout_policy):
    owned_origins = abi["owned_pool_origins"]
    prepare_kernel_calls = services.prepare_kernel_calls
    target_capability = module.metadata.get("target_capability")
    encoded_calls = {
        name: prepare_kernel_calls(
            bindings[name]["call_abi"]["kernel_calls"],
            function_name=name,
            owned_pool_origins=owned_origins.get(name),
            platform=platform,
            runtime_dimensions=runtime_dimension_arguments(bindings[name]),
            target_capability=target_capability,
        )
        for name in function_names
    }
    nvidia_readonly_plan = None
    if readonly_layout_policy is not None:
        nvidia_readonly_plan = services.plan_readonly_layout(
            module, (call for calls in encoded_calls.values() for call in calls), readonly_layout_policy
        )
        encoded_calls = {
            name: prepare_kernel_calls(
                bindings[name]["call_abi"]["kernel_calls"],
                function_name=name,
                readonly_device_views=nvidia_readonly_plan.views,
                platform=platform,
                runtime_dimensions=runtime_dimension_arguments(bindings[name]),
                owned_pool_origins=owned_origins.get(name),
                target_capability=target_capability,
            )
            for name in function_names
        }
    for calls in encoded_calls.values():
        for call in calls:
            if call["family"] == "greedy_sample" and call["variant"] == "distributed_argmax":
                _attach_greedy_sample_workspace_slots(call)
    return encoded_calls, nvidia_readonly_plan


def _host_tensor_descriptor_specs(
    package_plan: Mapping[str, object],
    root_signature: list[str],
) -> tuple[Mapping[str, object], ...]:
    raw = package_plan.get("host_tensor_descriptor_specs", ())
    if not isinstance(raw, (tuple, list)):
        raise CodegenError("TIR package host_tensor_descriptor_specs must be a sequence.")
    specs = tuple(raw)
    if any(not isinstance(value, Mapping) for value in specs):
        raise CodegenError("TIR package host tensor descriptor specs must be mappings.")
    names = tuple(str(value.get("name", "")) for value in specs)
    sources = tuple(str(value.get("source", "")) for value in specs)
    if (
        any(not value for value in (*names, *sources))
        or len(set(names)) != len(names)
        or set(names).intersection(root_signature)
    ):
        raise CodegenError(
            "TIR package host tensor descriptors require unique non-empty ABI names disjoint from pointer arguments."
        )
    unknown_sources = sorted(set(sources) - set(root_signature))
    if unknown_sources:
        raise CodegenError(f"TIR package host tensor descriptors reference unknown roots: {unknown_sources}.")
    return specs


def _merge_host_tensor_descriptor_specs(
    explicit: tuple[Mapping[str, object], ...],
    generated: tuple[Mapping[str, object], ...],
    root_signature: list[str],
) -> tuple[Mapping[str, object], ...]:
    specs = (*explicit, *generated)
    names = tuple(str(value.get("name", "")) for value in specs)
    sources = tuple(str(value.get("source", "")) for value in specs)
    if any(not value for value in (*names, *sources)):
        raise CodegenError("TIR package host tensor descriptors require non-empty names and sources.")
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise CodegenError(f"TIR package host tensor descriptor names are duplicated: {duplicates}.")
    conflicts = sorted(set(names).intersection(root_signature))
    if conflicts:
        raise CodegenError(f"TIR package host tensor descriptor names conflict with pointer arguments: {conflicts}.")
    unknown_sources = sorted(set(sources) - set(root_signature))
    if unknown_sources:
        raise CodegenError(f"TIR package host tensor descriptors reference unknown roots: {unknown_sources}.")
    return tuple(specs)


def _trip_scoped_stage_calls(source_schedule):
    """Return call ids of stages invoked once per counted-loop trip.

    The first set scales its pipe iteration by a statically known commit
    count; the second has to compute its own base at run time because the
    stream length is only known on the device.
    """

    found: set[str] = set()
    dynamic: set[str] = set()

    def walk(events):
        for event in events or ():
            if event.get("trip_scoped_pipe"):
                found.add(str(event.get("call")))
            if event.get("trip_scoped_dynamic"):
                dynamic.add(str(event.get("call")))
            if event.get("kind") == "loop":
                walk(event.get("events"))

    for role in ("consumer_events", "producer_events", "auxiliary_events"):
        walk(source_schedule.get(role))
    for definition in source_schedule.get("device_functions", ()) or ():
        schedule = definition.get("schedule") or {}
        for role in ("consumer_events", "producer_events", "auxiliary_events"):
            walk(schedule.get(role))
    return found, dynamic


def _attach_greedy_sample_workspace_slots(call):
    partials = {
        binding["formal"]: binding["buffers"][0]["abi"]
        for binding in call["workspaces"]
        if binding["formal"] in ("partial_max", "partial_index") and len(binding["buffers"]) == 1
    }
    if len(partials) != 2:
        return
    shape = tuple(partials["partial_max"]["local_capacity_shape"])
    if len(shape) != 2 or shape[0] != call["batch_capacity"]:
        return
    slots = shape[1]
    if all(
        tuple(abi["local_capacity_shape"]) == shape
        and abi.get("pool_scope_stride_bytes", 0) == 0
        and tuple(abi["scalar_storage_strides"]) == (slots, 1)
        for abi in partials.values()
    ):
        call["partial_workspace_slots"] = slots


def _expand_entry_events(
    module: IRModule,
    function_name: str,
    bindings: Mapping[str, Mapping[str, object]],
    encoded_calls: Mapping[str, list[dict[str, object]]],
    actual_by_formal: Mapping[str, str],
    active: tuple[str, ...],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
    *,
    services: SourcePackageServices,
) -> list[dict[str, object]]:
    if function_name in active:
        raise CodegenError("Recursive TIR source schedule: " + " -> ".join((*active, function_name)))
    binding = bindings[function_name]
    call_by_id = {str(value["call"]): value for value in encoded_calls[function_name]}
    synchronization_before = memory_barriers_for_function(module, function_name)
    result: list[dict[str, object]] = []
    for event in _execution_events(module, function_name, binding):
        if event["kind"] == "kernel_call":
            call = call_by_id[str(event["call"])]
            result.append(
                _kernel_source_event(
                    call,
                    actual_by_formal,
                    storage_roots,
                    descriptor_specs,
                    (*call_path, str(event["call"])),
                    memory_dependencies=synchronization_before.get(str(event["call"]), ()),
                )
            )
            continue
        if event["kind"] != "function_call":
            raise CodegenError(f"TIR function @{function_name} has unknown event {event['kind']!r}.")
        callee = str(event["callee"])
        if callee not in bindings:
            raise CodegenError(f"TIR function @{function_name} calls unplanned @{callee}.")
        local_actuals = services.emit_function_call_arguments(module, binding, event, callee_binding=bindings[callee])
        callee_signature = bindings[callee]["signature"]
        if len(local_actuals) != len(callee_signature):
            raise CodegenError(f"TIR call {event['call']!r} does not match @{callee} signature.")
        callee_actuals = {
            str(formal): _substitute(actual, actual_by_formal)
            for formal, actual in zip(callee_signature, local_actuals, strict=True)
        }
        callee_storage_roots = services.function_call_storage_roots(
            binding,
            bindings[callee],
            event,
            storage_roots,
        )
        nested = _expand_entry_events(
            module,
            callee,
            bindings,
            encoded_calls,
            callee_actuals,
            (*active, function_name),
            callee_storage_roots,
            descriptor_specs,
            (*call_path, str(event["call"])),
            services=services,
        )
        dependencies = synchronization_before.get(str(event["call"]), ())
        if nested and dependencies:
            nested[0]["memory_dependencies"] = plain_package_value(
                (
                    *tuple(nested[0].get("memory_dependencies", ())),
                    *dependencies,
                )
            )
            scope, axes = _merge_barrier_requirements(
                (
                    str(nested[0].get("barrier_scope", "block")),
                    tuple(nested[0].get("barrier_axis_group_axes", ())),
                )
                if nested[0].get("barrier_before")
                else None,
                _dependency_barrier_requirement(dependencies),
            )
            nested[0]["barrier_before"] = True
            nested[0]["barrier_scope"] = scope
            nested[0]["barrier_axis_group_axes"] = axes
        for value in nested:
            value["call"] = f"{event['call']}::{value['call']}"
        result.extend(nested)
    return result


def _kernel_source_event(
    call: Mapping[str, object],
    actual_by_formal: Mapping[str, str],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
    *,
    memory_dependencies,
) -> dict[str, object]:
    if "trace_layer_actual" in call:
        actual_by_formal = {
            **actual_by_formal,
            LAYER_ARGUMENT: _substitute(str(call["trace_layer_actual"]), actual_by_formal),
        }
    descriptor_arguments = _instantiate_descriptor_requests(call, storage_roots, descriptor_specs, call_path)
    descriptor_parameters = tuple(call.get("descriptor_parameters", ()))
    pointer_argument_count = len(call["arguments"]) - len(descriptor_parameters)
    pointer_arguments = call["arguments"][:pointer_argument_count]
    dependencies = tuple(memory_dependencies)
    requirement = _dependency_barrier_requirement(
        dependencies,
        force_full_grid=call["execution_kind"] == "collective",
    )
    barrier_scope, barrier_axis_group_axes = (None, ()) if requirement is None else requirement
    return {
        "kind": "tir.kernel_call",
        "call": str(call["call"]),
        "family": str(call["family"]),
        "variant": str(call["variant"]),
        "execution_kind": str(call["execution_kind"]),
        "participation_active": str(call.get("participation_active", "True")),
        "barrier_before": (call["execution_kind"] == "collective" or bool(dependencies)),
        "barrier_scope": barrier_scope,
        "barrier_axis_group_axes": barrier_axis_group_axes,
        "memory_dependencies": plain_package_value(dependencies),
        "symbol": str(call["symbol"]),
        "pipeline_channels": call.get("pipeline_channels", ()),
        # How many pipe iterations one invocation consumes; a counted
        # loop needs it to advance the stage's iteration base per trip.
        "pipeline_commits_per_invocation": call.get("pipeline_commits_per_invocation", 0),
        "pipeline_consumer_workspaces": call.get("pipeline_consumer_workspaces", ()),
        "pipeline_consumer_parameters": call.get("pipeline_consumer_parameters", ()),
        "pipeline_producer_parameters": call.get("pipeline_producer_parameters", ()),
        "pipeline_auxiliary_consumer": call.get("pipeline_auxiliary_consumer"),
        **(
            {
                "whole_head_core_operands": {
                    name: _substitute(value, actual_by_formal)
                    for name, value in call["whole_head_core_operands"].items()
                }
            }
            if "whole_head_core_operands" in call
            else {}
        ),
        "arguments": ", ".join(
            (
                *(_substitute(value, actual_by_formal) for value in pointer_arguments),
                *descriptor_arguments,
            )
        ),
    }


def _dependency_barrier_requirement(
    dependencies,
    *,
    force_full_grid: bool = False,
) -> tuple[str, tuple[int, ...]] | None:
    dependencies = tuple(dependencies)
    # A device dependency outranks the collective promotion below: a chip-local
    # grid barrier orders nothing between chips.
    if any(str(value.get("scope", "grid")) == "device" for value in dependencies):
        return "device", ()
    if force_full_grid:
        return "grid", ()
    if not dependencies:
        return None
    grid_axes = []
    for dependency in dependencies:
        if str(dependency.get("scope", "grid")) != "grid":
            continue
        axes = tuple(int(value) for value in dependency.get("axis_group_axes", ()))
        if not axes:
            return "grid", ()
        grid_axes.extend(axes)
    if grid_axes:
        return "grid", tuple(sorted(set(grid_axes)))
    return "block", ()


def _merge_barrier_requirements(
    lhs: tuple[str, tuple[int, ...]] | None,
    rhs: tuple[str, tuple[int, ...]] | None,
) -> tuple[str, tuple[int, ...]]:
    if lhs is None:
        assert rhs is not None
        return rhs
    if rhs is None:
        return lhs
    if "device" in {lhs[0], rhs[0]}:
        return "device", ()
    if lhs[0] == "block":
        return rhs
    if rhs[0] == "block":
        return lhs
    if not lhs[1] or not rhs[1]:
        return "grid", ()
    return "grid", tuple(sorted(set((*lhs[1], *rhs[1]))))


def _device_window_storage(
    wrappers: list[dict[str, object]],
    root_binding: Mapping[str, object],
) -> str | None:
    """Return the pool a kernel reads through peer chips, if any.

    Remote reads address the peer's instance at this pool's own offsets, so the
    registered FlagCX symmetric window has to be the pool allocation itself.
    One window exists per process, so two pools read remotely cannot both be
    registered.
    """

    storages = {
        str(leaf["remote_window_pool"])
        for call in wrappers
        for leaf in (call, *call.get("leaves", ()))
        if "remote_window_pool" in leaf
    }
    if not storages:
        return None
    if len(storages) > 1:
        raise CodegenError(
            "One FlagCX symmetric window exists per process, but cross-chip "
            f"reads span memory spaces {sorted(storages)}."
        )
    storage = storages.pop()
    pools = {str(pool["storage"]): pool for pool in root_binding["pools"]}
    pool = pools.get(storage)
    if pool is None:
        raise CodegenError(
            f"Cross-chip reads target memory space {storage!r}, which the entry "
            "runtime binding does not allocate as a pool."
        )
    if int(pool.get("scope_count", 1)) != 1:
        raise CodegenError(
            f"Cross-chip reads require a chip-scoped pool, but {storage!r} is replicated per {pool.get('scope')}."
        )
    return storage


def _attach_grid_barrier_axis_groups(
    entry_events: list[dict[str, object]],
    pipeline_schedule: Mapping[str, object] | None,
    mesh: Mapping[str, object],
) -> tuple[dict[str, object], ...]:
    """Validate axis-group barriers, attach symbols, and deduplicate globals."""

    event_lists = [entry_events]
    if pipeline_schedule is not None:
        event_lists = [
            pipeline_schedule["consumer_events"],
            pipeline_schedule["producer_events"],
            pipeline_schedule["auxiliary_events"],
        ]
        event_lists.extend(
            definition["schedule"][role]
            for definition in pipeline_schedule["device_functions"]
            for role in ("consumer_events", "producer_events", "auxiliary_events")
        )
    physical_axes = tuple(
        int(value["placement_axis"]) for value in mesh.get("mesh_axes", ()) if str(value["level"]) == "b"
    )
    hierarchy = tuple(int(value) for value in mesh.get("mesh_hierarchy", ()))
    axis_names = tuple(str(value) for value in mesh.get("mesh_axis_names", ()))
    groups: dict[tuple[int, ...], dict[str, object]] = {}
    seen_events: set[int] = set()
    for events in event_lists:
        for event in events:
            # consumer_events is also entry_events for a pipeline package.
            if id(event) in seen_events:
                continue
            seen_events.add(id(event))
            axes = tuple(
                int(value)
                for value in (
                    event.get("axis_group_axes", ())
                    if event.get("kind") == "barrier"
                    else event.get("barrier_axis_group_axes", ())
                )
            )
            if not axes:
                continue
            if tuple(sorted(set(axes))) != axes:
                raise CodegenError(f"Grid barrier axis-group axes must be sorted and unique: {axes}.")
            unknown = tuple(axis for axis in axes if axis not in physical_axes)
            if unknown:
                raise CodegenError(
                    f"Grid barrier axes {unknown} are not physical block axes of the launch mesh {physical_axes}."
                )
            if axes == physical_axes:
                axes = ()
                if event.get("kind") == "barrier":
                    event["axis_group_axes"] = ()
                else:
                    event["barrier_axis_group_axes"] = ()
                continue
            shape = tuple(hierarchy[axis] for axis in axes)
            key = "_".join(f"{axis}x{extent}" for axis, extent in zip(axes, shape, strict=True))
            event["barrier_axis_group_key"] = key
            groups[axes] = {
                "key": key,
                "axis_names_repr": repr(tuple(axis_names[axis] for axis in axes)),
                "shape_repr": repr(shape),
                "axes": axes,
                "shape": shape,
            }
    return tuple(groups[axes] for axes in sorted(groups))


def _instantiate_descriptor_requests(
    call: Mapping[str, object],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
) -> tuple[str, ...]:
    requests = call.get("host_tensor_descriptor_requests", ())
    if not isinstance(requests, (tuple, list)):
        raise CodegenError("TIR call host tensor descriptor requests must be a sequence.")
    result: list[str] = []
    for request in requests:
        if not isinstance(request, Mapping):
            raise CodegenError("TIR call host tensor descriptor request must be a mapping.")
        parameter = str(request.get("parameter", ""))
        local_source = str(request.get("source", ""))
        try:
            root_source, root_offset = storage_roots[local_source]
        except KeyError as error:
            raise CodegenError(
                f"TIR descriptor parameter {parameter!r} cannot resolve local "
                f"storage source {local_source!r} to an entry ABI root."
            ) from error
        kind = str(request.get("kind", ""))
        name = _descriptor_instance_name(call_path, parameter)
        expected = (
            {
                "parameter",
                "source",
                "kind",
                "offset_bytes",
                "dtype",
                "shape",
                "strides",
                "block_shape",
                "source_shape_axes",
                "padding",
            }
            if kind == "single"
            else {
                "parameter",
                "source",
                "kind",
                "dtype",
                "block_shape",
                "padding",
                "swizzle_mode",
                "entry_size_bytes",
                "entries",
            }
            if kind == "table"
            else None
        )
        if expected is None:
            raise CodegenError(f"Automatically generated descriptor {parameter!r} has unsupported kind {kind!r}.")
        fields = set(request)
        if "rebase_axis" in fields:
            expected = expected | {"rebase_axis"}
        if kind == "single" and request.get("storage") == "device":
            expected = expected | {"storage", "box_shape", "swizzle_mode"}
        if fields != expected:
            raise CodegenError(
                f"TIR descriptor request {parameter!r} fields differ: "
                f"missing={sorted(expected - fields)}, "
                f"unexpected={sorted(fields - expected)}."
            )
        if kind == "single":
            spec = {
                key: value
                for key, value in request.items()
                if key not in {"parameter", "source", "offset_bytes", "rebase_axis"}
            }
            spec.update(
                {
                    "name": name,
                    "source": root_source,
                    "offset_bytes": root_offset + int(request["offset_bytes"]),
                }
            )
        else:
            spec = _rebase_descriptor_table(request, parameter, root_offset, storage_roots, name, root_source)
        if isinstance(descriptor_specs, DescriptorResources):
            result.extend(descriptor_specs.bind(spec, request.get("rebase_axis")))
            continue
        if "rebase_axis" in request:
            raise CodegenError("Rebased descriptor calls require a DescriptorResources ABI.")
        # Legacy callers without an origin ABI can still intern exact views.
        identical = next(
            (
                value
                for value in descriptor_specs
                if {key: item for key, item in value.items() if key != "name"}
                == {key: item for key, item in spec.items() if key != "name"}
            ),
            None,
        )
        if identical is not None:
            result.append(str(identical["name"]))
            continue
        if any(str(value.get("name", "")) == name for value in descriptor_specs):
            raise CodegenError(f"Duplicate instantiated host tensor descriptor {name!r}.")
        descriptor_specs.append(spec)
        result.append(name)
    return tuple(result)


def _rebase_descriptor_table(request, parameter, root_offset, storage_roots, name, root_source):
    entries = request["entries"]
    if not isinstance(entries, (tuple, list)) or not entries:
        raise CodegenError(f"TIR descriptor table {parameter!r} requires entries.")
    rebased_entries = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise CodegenError(f"TIR descriptor table {parameter!r} entry {index} must be a mapping.")
        entry_expected = {
            "offset_bytes",
            "shape",
            "strides",
            "source_shape_axes",
        }
        entry_view_fields = {"source", "block_shape", "swizzle_mode"}
        if set(entry) not in (entry_expected, entry_expected | entry_view_fields):
            raise CodegenError(f"TIR descriptor table {parameter!r} entry {index} fields differ.")
        entry = dict(entry)
        entry_offset = root_offset
        if "source" in entry:
            local_entry_source = entry["source"]
            try:
                entry["source"], entry_offset = storage_roots[local_entry_source]
            except KeyError as error:
                raise CodegenError(
                    f"Tensor-map table {parameter!r} cannot resolve entry source {local_entry_source!r}."
                ) from error
        entry["offset_bytes"] = entry_offset + int(entry["offset_bytes"])
        rebased_entries.append(entry)
    spec = {
        key: value
        for key, value in request.items()
        if key not in {"parameter", "source", "entries", "rebase_axis"}
    }
    spec.update(
        {
            "name": name,
            "source": root_source,
            "entries": tuple(rebased_entries),
        }
    )
    return spec


def _descriptor_instance_name(call_path: tuple[str, ...], parameter: str) -> str:
    raw = "__".join((*call_path, parameter))
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", raw).strip("_").lower()
    if not stem:
        raise CodegenError("A host tensor descriptor requires a named call path.")
    if stem[0].isdigit():
        stem = f"call_{stem}"
    return f"_flagmega_{stem}_descriptor"


def _execution_events(module, function_name, binding):
    abi_events = binding["call_abi"]["events"]
    function = module.execution_function_map.get(function_name)
    if function is None:
        return tuple(abi_events)
    by_id = {str(value["call"]): value for value in abi_events}
    calls = execution_calls_of(function)
    if {call.call_id for call in calls} != set(by_id):
        raise CodegenError(f"ExecutionFunction @{function_name} call closure differs from its runtime binding ABI.")
    return tuple(by_id[call.call_id] for call in calls)


def _substitute(expression: str, values: Mapping[str, str]) -> str:
    if expression in values:
        return values[expression]
    names = tuple(sorted(values, key=len, reverse=True))
    if not names:
        return expression
    pattern = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, names)) + r")(?![A-Za-z0-9_])")
    return pattern.sub(lambda match: f"({values[match.group(1)]})", expression)


def _local_mesh(value: object = None) -> dict[str, object]:
    if value is None:
        return {
            "grid_mesh": None,
            "mesh_hierarchy": (),
            "mesh_axis_names": (),
            "mesh_levels": (),
            "mesh_axes": (),
            "mesh_rank": 0,
            "mesh_size": 1,
            "mesh_axis_sources": (),
            "mesh_coordinate_strides": (),
            "mesh_device_extent": 1,
            "mesh_node_extent": 1,
            "mesh_requires_device_dptr": False,
            "mesh_topology_repr": "{}",
            "mesh_axes_repr": "[]",
        }
    topology = _mesh_context(value)
    return {
        **topology,
        "grid_mesh": None,
        # An ordinary launch executes one logical owner.  Retain placement
        # coordinates for generated address/writer expressions but do not turn
        # their logical topology into a multi-CTA launch.
        "mesh_size": 1,
    }


def _mesh_context(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise CodegenError("Cooperative TIR codegen requires grid_mesh metadata.")
    hierarchy = tuple(int(item) for item in value.get("hierarchy", ()))
    names = str(value.get("name", ""))
    levels = str(value.get("hierarchy_levels", ""))
    if not hierarchy or len(names) != len(hierarchy) or len(levels) != len(hierarchy):
        raise CodegenError(
            "Triton distributed codegen requires a non-empty placement whose "
            "axis names and hierarchy levels match its rank."
        )
    if any(item <= 0 for item in hierarchy):
        raise CodegenError("Triton grid-mesh dimensions must be positive.")
    if any(level not in {"c", "d", "b"} for level in levels):
        raise CodegenError("Triton grid-mesh levels must be drawn from c/d/b.")
    if "b" not in levels:
        raise CodegenError("Triton distributed launch has no physical block axis.")
    # ``c``/``d`` coordinates identify a device/node rank through FlagCX;
    # only ``b`` coordinates are materialized by the per-rank Triton grid.
    # Keep placement rank/order for address arithmetic while exposing the
    # canonical TLE names for runtime shard queries.
    axis_names = tuple(
        "device" if level == "c" else "node" if level == "d" else f"block_{name}"
        for name, level in zip(names, levels, strict=True)
    )
    if len({name for name, level in zip(axis_names, levels, strict=True) if level == "b"}) != levels.count("b"):
        raise CodegenError("Triton physical grid-mesh axis names must be unique.")
    device_extent = prod(hierarchy[index] for index, level in enumerate(levels) if level == "c")
    node_extent = prod(hierarchy[index] for index, level in enumerate(levels) if level == "d")
    topology: dict[str, object] = {}
    if node_extent > 1:
        topology["node"] = node_extent
    if device_extent > 1:
        topology["device"] = device_extent
    topology["block"] = [(axis_names[index], hierarchy[index]) for index, level in enumerate(levels) if level == "b"]
    mesh_axis_sources = tuple(
        "device" if level == "c" and hierarchy[index] > 1 else "node" if level == "d" and hierarchy[index] > 1 else None
        for index, level in enumerate(levels)
    )
    mesh_coordinate_strides = tuple(
        prod(
            hierarchy[next_index]
            for next_index in range(index + 1, len(hierarchy))
            if mesh_axis_sources[next_index] == mesh_axis_sources[index]
        )
        if mesh_axis_sources[index] is not None
        else 1
        for index in range(len(hierarchy))
    )
    axes = tuple(
        {
            "placement_axis": index,
            "name": name,
            "size": hierarchy[index],
            "level": levels[index],
        }
        for index, name in enumerate(axis_names)
    )
    return {
        "grid_mesh": {
            "hierarchy": list(hierarchy),
            "name": names,
            "hierarchy_levels": levels,
        },
        "mesh_hierarchy": hierarchy,
        "mesh_axis_names": axis_names,
        "mesh_levels": tuple(levels),
        "mesh_axes": axes,
        "mesh_rank": len(hierarchy),
        "mesh_size": prod(hierarchy),
        "mesh_axis_sources": mesh_axis_sources,
        "mesh_coordinate_strides": mesh_coordinate_strides,
        "mesh_device_extent": device_extent,
        "mesh_node_extent": node_extent,
        "mesh_requires_device_dptr": device_extent > 1 or node_extent > 1,
        "mesh_topology_repr": repr(topology),
        "mesh_axes_repr": repr(
            [(axis_names[index], hierarchy[index]) for index, level in enumerate(levels) if level == "b"]
        ),
    }


def _shared_template_context(
    calls: list[dict[str, object]],
) -> dict[str, object]:
    matrix_calls = [call for call in calls if call["family"] in {"block_fp8", "matmul_glu"}]
    recurrent = next(
        (call for call in calls if call["family"] == "gdn_recurrent"),
        {},
    )
    elementwise = next(
        (call for call in calls if call["family"] == "elementwise"),
        {},
    )
    return {
        "shared_silu": any(call["family"] in {"gdn_convolution", "gdn_recurrent", "matmul_glu"} for call in calls),
        "tn": max(
            (int(call.get("tile_n", 128)) for call in matrix_calls),
            default=128,
        ),
        "recurrent_value_tile": int(recurrent.get("value_tile", 4)),
        "gdn_helper_variant": recurrent.get("variant", "persistent"),
        "head_block": int(recurrent.get("head_block", 128)),
        "projection_tile": int(recurrent.get("projection_tile", 128)),
        "query_scale_repr": str(recurrent.get("query_scale", "1.0")),
        "elementwise_block": int(elementwise.get("tile", 256)),
        "elementwise_packed_axes": False,
        "fastest_axis_order": (),
        "padded_shape": (),
        "logical_strides": (),
        "logical_shape": (),
        "prefetch_slots": PREFETCH_PROGRESS_SLOTS,
    }
