# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit execution programs over a verified physical TIR schedule.

The target owns the requested cut and warp geometry. This projection preserves
all calls and their order, retains device rendezvous, and replaces only an
incoming chip/CTA boundary with the preceding kernel's stream completion.
Explicit concurrency requires the corresponding lifetime/dependency proof.
"""

import hashlib
import re
from collections import Counter
from collections.abc import Mapping
from math import prod

from flagmega.abi.formats.q8_0.schedule import q8_k256_tile as q8_k256_tile
from flagmega.abi.formats.q8_0.schedule import verify_vectorized_q8_views
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.platforms.nvidia.sm120.projection import int8_gemv_task_geometry as int8_gemv_task_geometry
from flagmega.abi.platforms.nvidia.sm120.projection import nvfp4_gemv_schedule as nvfp4_gemv_schedule
from flagmega.abi.platforms.nvidia.sm120.projection import nvfp4_gemv_task_geometry as nvfp4_gemv_task_geometry
from flagmega.abi.programs.contracts import ASCEND_PROGRAM_OPTIONS as ASCEND_PROGRAM_OPTIONS
from flagmega.abi.programs.contracts import (
    KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA,
    KERNEL_PROGRAM_MESH_DAG_SCHEMA,
    KERNEL_PROGRAM_MESH_SCHEMA,
    KERNEL_PROGRAM_SCHEMA,
    ascend_launch_options,
    ascend_program_options,
)
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_DAG_SCHEMA as KERNEL_PROGRAM_DAG_SCHEMA
from flagmega.abi.programs.launch import _valid_symbol
from flagmega.abi.programs.launch import target_kernel_programs as target_kernel_programs
from flagmega.codegen.triton.implementation import ascend_wide_proj_geometry
from flagmega.codegen.triton.programs.owner_task_partition import (
    verify_owner_local_task_writes as _verify_owner_local_task_writes,
)
from flagmega.codegen.triton.programs.owner_task_partition import (
    verify_whole_head_partition as _verify_whole_head_partition,
)
from flagmega.codegen.triton.programs.synchronization import (
    corex_single_owner,
    verify_corex_local_barriers,
)
from flagmega.codegen.triton.programs.synchronization import (
    single_cta_barriers as _single_cta_barriers,
)
from flagmega.errors import ArtifactError, CodegenError, IRVerificationError
from flagmega.ir.formats.block_formats import (
    Q5_V4_SPLIT_GEOMETRIES,
)
from flagmega.ir.formats.block_formats import (
    iq4_schedule_supports_k as iq4_schedule_supports_k,
)
from flagmega.ir.formats.block_formats import (
    q5_v4_geometry_supports_k as q5_v4_geometry_supports_k,
)
from flagmega.ir.schemas.decode_geometry import is_exact_single_token
from flagmega.ir.schemas.launch_geometry import is_register_budget as is_register_budget


# (selection suffix, output rows per CTA, warps per CTA)
def _q8_program_options(calls, launch):
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.dispatch import q8_program_options

    return q8_program_options(calls, launch)


IQ4_V2_ROW_GEOMETRIES = (
    ("", 4, 4),
    ("_t8w8", 8, 8),
    ("_t8w4", 8, 4),
    ("_t16w8", 16, 8),
    ("_t16w16", 16, 16),
    ("_t32w16", 32, 16),
    ("_t32w32", 32, 32),
)
IQ4_V2_SPLIT_K_GEOMETRIES = (
    ("_t16w32", 16, 32),
    ("_t8w16", 8, 16),
    ("_t8w32", 8, 32),
    ("_t4w16", 4, 16),
)


def _events(events):
    for event in events:
        yield event
        if event["kind"] == "loop":
            yield from _events(event["events"])


def _incoming_completion(events):
    events = [dict(v) for v in events]
    while events and events[0]["kind"] == "barrier" and events[0]["scope"] in {"grid", "block"}:
        events.pop(0)
    if events and events[0]["kind"] != "barrier" and events[0].get("barrier_scope") in {"grid", "block"}:
        events[0]["barrier_before"] = False
    return events


def _entry_item_id(event, function):
    # Match the structured identity used by describe_function_schedule.
    # A loop is one indivisible region; its body is never unrolled for cuts.
    return f"{function}.{event['loop_var']}" if event["kind"] == "loop" else str(event["call"])


def _amd_native_gemv_geometry(encoding, rows, width, amd_tile):
    if (
        encoding in ("Q4_K", "Q4_0X8", "Q6_K")
        and rows == 1
        and amd_tile >= 4
        and amd_tile % 4 == 0
        and width > amd_tile
        and width % amd_tile == 0
    ):
        return width // amd_tile, 4
    return None


def native_gemv_task_geometry(
    encoding,
    rows,
    width,
    serial_tile,
    *,
    q8_k=None,
    q5_tile=None,
    q5_warps=None,
    prepared_warps=None,
    iq4_tile=None,
    iq4_warps=None,
    iq4_gated=False,
    iq4_scheduled=False,
    amd_tile=None,
):
    """Return the CTA count and warps for a complete native GEMV partition."""
    if amd_tile is not None:
        return _amd_native_gemv_geometry(encoding, rows, width, amd_tile)
    if prepared_warps is not None:
        if (
            encoding == "Q6_K"
            and rows == 1
            and serial_tile in (4, 8)
            and width > serial_tile
            and width % serial_tile == 0
            and prepared_warps in (2, 4, 8)
            and serial_tile % prepared_warps == 0
        ):
            return width // serial_tile, prepared_warps
        return None
    if encoding not in ("Q8_0", "Q6_K", "Q5_K", "IQ4_XS") or rows != 1 or serial_tile != 16:
        return None
    # The K256 fold uses four output rows per warp. Two warps admit more
    # resident CTAs at the head's register footprint.
    tile, warps = (8, 2) if encoding == "Q6_K" else (16, 4)
    if encoding == "IQ4_XS" and iq4_scheduled:
        from flagmega.codegen.triton.catalogs.quantized.block_fp8 import IQ4_DP4A_GEOMETRIES

        tile, warps = iq4_tile, 4 if iq4_warps is None else iq4_warps
        if (tile, warps) not in IQ4_DP4A_GEOMETRIES:
            return None
    elif encoding == "IQ4_XS":
        if iq4_warps is None and iq4_tile not in (1, 2, 4):
            return None
        if iq4_warps is not None:
            if not iq4_v2_geometry_supported(iq4_tile, iq4_warps, gated=iq4_gated):
                return None
            warps = iq4_warps
        tile = iq4_tile
    if encoding == "Q5_K":
        if q5_warps is None and q5_tile not in (4, 8):
            return None
        if q5_warps is not None:
            if (q5_tile, q5_warps) not in (
                (16, 8),
                (32, 8),
                (16, 4),
                (8, 4),
                (24, 8),
                (32, 16),
                (16, 16),
                (4, 4),
                *Q5_V4_SPLIT_GEOMETRIES,
            ):
                return None
            warps = q5_warps
        tile = q5_tile
    if q8_k is not None:
        tile = q8_k256_tile(width, q8_k) if encoding == "Q8_0" else None
        if tile is None:
            return None
        warps = tile // 4
    if width > tile and width % tile == 0:
        return width // tile, warps
    return None


def iq4_v2_geometry_supported(tile, warps, *, gated):
    geometries = IQ4_V2_ROW_GEOMETRIES + (IQ4_V2_SPLIT_K_GEOMETRIES if gated else ())
    return any((tile, warps) == (rows_per_cta, warps_per_cta) for _, rows_per_cta, warps_per_cta in geometries)


def greedy_sample_chunk(vocab_size, vocab_tile, owner_ctas):
    total_tiles = -(-vocab_size // vocab_tile)
    return -(-total_tiles // owner_ctas) * vocab_tile


def greedy_sample_strided_workers(vocab_size, vocab_tile, core_count):
    return min(core_count, -(-vocab_size // vocab_tile))


def greedy_sample_phase_geometry(vocab_size, vocab_tile, workspace_slots, sm_count):
    if vocab_size <= 0 or vocab_tile <= 0 or workspace_slots <= 1:
        return None
    if -(-vocab_size // vocab_tile) <= 4:
        return None
    max_owners = min(workspace_slots, sm_count) if sm_count and sm_count > 0 else workspace_slots
    if max_owners <= 1:
        return None
    chunk = greedy_sample_chunk(vocab_size, vocab_tile, max_owners)
    owner_ctas = -(-vocab_size // chunk)
    return (owner_ctas, chunk, 4, 1) if owner_ctas > 1 else None


def _task_owner_partition(request, descriptor, selected, *, events=(), target_capability=None):
    """Validate interleaved CTA tasks against each callee's write partition."""
    tasks = request.get("tasks_per_owner", 1)
    if type(tasks) is not int or tasks < 1:
        raise CodegenError("Kernel program tasks_per_owner must be a positive integer.")
    grid = list(request.get("grid", descriptor["grid"]))
    logical = descriptor["grid"]
    vectorized = [call for call in selected if call.get("q8_schedule") == "vectorized"]
    if vectorized and (len(selected) != 1 or tasks == 1 or "grid" not in request or "launch_recipe" in request):
        raise CodegenError("Vectorized Q8_0 requires one explicit ordinary task-owner launch.")
    _verify_whole_head_partition(request, selected, tasks, grid)

    native = [call for call in selected if "routed_grid" in call]
    if native:
        # The native call owns its output tiles within one complete buffer
        # owner. Its physical grid is independent of the distribution mesh.
        if (
            len(selected) != 1
            or grid != native[0]["routed_grid"]
            or tasks != 1
            or request["num_warps"] != 4
            or request.get("program_kind", "ordinary") != "ordinary"
            or "launch_recipe" in request
        ):
            raise CodegenError("Routed experts require an independent four-warp launch on the native grid.")
        return None
    if "launch_recipe" in request or any(call.get("requires_task_launch") for call in selected):
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        recipe = TaskLaunchRecipe.from_data(request.get("launch_recipe"))
        if (
            tasks != 1
            or tuple(grid) != recipe.grid_upper_bound
            or len(selected) != 1
            or plain_package_value(selected[0].get("task_launch_recipe")) != recipe.to_data()
        ):
            raise CodegenError("Dynamic program task/tail coverage differs from its selected callee ABI.")
        if any(
            int(buffer.get("abi", {}).get("pool_scope_stride_bytes", 0))
            for call in selected
            for side in ("inputs", "outputs")
            for binding in call.get(side, ())
            for buffer in binding.get("buffers", ())
        ):
            raise CodegenError("Independent task entries require CHIP storage across their callee ABI.")
        return None
    if "execution_mesh" in request:
        from flagmega.ir.types.distributed_type import placement_from_data

        domain = placement_from_data(request["data_placement"])
        logical = [domain.physical_level_size("b"), 1, 1]
    if (
        tasks == 1
        and "execution_mesh" in request
        and (grid != logical or request["execution_mesh"].get("mapping") == "x-fast")
    ):
        mesh_shape = tuple(request["execution_mesh"].get("shape", ()))
        expected = list((*mesh_shape, *(1 for _ in range(3 - len(mesh_shape)))))
        if (
            not 1 <= len(mesh_shape) <= 3
            or grid != expected
            or prod(grid) != logical[0]
            or not selected
            or not all(
                tuple(c.get("parameters", {}).get("program_grid", ())) == tuple(grid)
                and c.get("parameters", {}).get("program_owner_mapping") == "x-fast"
                and c.get("task_partition", {}).get("tasks_per_owner", 1) == 1
                and not c.get("internal_grid_barriers", 0)
                and not c.get("facts", {}).get("internal_grid_barriers", 0)
                and "grid_sync" not in c.get("facts", {}).get("requires", ())
                for c in selected
            )
            or any(
                int(buffer.get("abi", {}).get("pool_scope_stride_bytes", 0))
                for call in selected
                for side in ("inputs", "outputs")
                for binding in call.get(side, ())
                for buffer in binding.get("buffers", ())
            )
        ):
            raise CodegenError(
                "Kernel program physical grid requires an explicit task-to-owner ABI: mesh/mapping/barrier/pool "
                "mismatch."
            )
        if request["execution_mesh"].get("mapping") == "x-fast" or len(mesh_shape) == 3:
            raise CodegenError("Custom x-fast program requires the complete per-scalar writer proof.")
        return None
    if (
        len(grid) != 3
        or any(type(v) is not int or v <= 0 for v in grid)
        or tasks == 1
        and grid != logical
        or tasks > 1
        and (logical[1:] != [1, 1] or grid != [logical[0] * tasks, 1, 1])
    ):
        raise CodegenError("Kernel program physical grid requires an explicit task-to-owner ABI.")
    if tasks == 1:
        if any(c.get("task_partition", {}).get("tasks_per_owner", 1) != 1 for c in selected):
            raise CodegenError("Kernel program task count differs from its callee write partition.")
        return None
    if descriptor.get("platform") == "ascend":
        return _ascend_task_owner_partition(request, descriptor, selected, logical, tasks, target_capability)

    if not descriptor["distributed_entry"] or descriptor["grid_barrier_axis_groups"]:
        raise CodegenError("Task-to-owner programs require a flat full grid and owner-addressable pools.")
    from flagmega.codegen.triton.renderers.attention.paged_attention_mesh import (
        ATTENTION_MESH,
        verify_attention_head_mesh,
    )

    if plain_package_value(request.get("execution_mesh")) == ATTENTION_MESH.to_data():
        return verify_attention_head_mesh(request, descriptor, selected, events)
    _verify_owner_local_task_writes(
        request,
        logical,
        selected,
        tasks,
        vectorized,
        greedy_sample_chunk=greedy_sample_chunk,
        native_gemv_task_geometry=native_gemv_task_geometry,
    )

    return {"tasks_per_owner": tasks, "owner_count": logical[0], "order": "owner-then-task"}


def _ascend_task_owner_partition(request, descriptor, selected, logical, tasks, target_capability):
    if len(selected) != 1 or logical != [1, 1, 1] or request.get("program_kind") != "ordinary":
        raise CodegenError("Ascend row tasks require one isolated ordinary call.")
    call = selected[0]
    width, tile, strided_convolution, greedy, strided, total_tiles = _ascend_task_extents(
        call, descriptor, tasks, target_capability
    )

    expected_tasks = -(-width // tile)
    if strided:
        expected_tasks = min(total_tiles, (target_capability or {}).get("vector_core_num", 0))
    elif greedy:
        cores = call["parameters"]["ascend_greedy_cores"]
        vector_cores = (target_capability or {}).get("vector_core_num")
        if vector_cores is not None and cores != vector_cores:
            raise CodegenError("Ascend greedy tasks must match the target vector core capacity.")
        expected_tasks = greedy_sample_strided_workers(width, tile, cores)
    elif call["family"] == "hyper_inject" and call["variant"] == "ascend_tiles":
        from flagmega.codegen.triton.renderers.residual.hyper_inject import resolve_ascend_hyper_inject_cores

        cap = (target_capability or {}).get("vector_core_num")
        cores = resolve_ascend_hyper_inject_cores(call["parameters"], cap) if cap is not None else 0
        expected_tasks = min(expected_tasks, cores)
    elif call["family"] == "rms_norm_rope" or call["family"] == "hyper_inject":
        expected_tasks = min(expected_tasks, (target_capability or {}).get("vector_core_num", 0))
    elif call.get("wide_schedule") == "proj":
        parameters = call["parameters"]
        cores = parameters["ascend_vector_cores"]
        expected_tile, expected_tasks = ascend_wide_proj_geometry(width, parameters, cores)
        if tile != expected_tile:
            raise CodegenError("Ascend projection task tile differs from its selected geometry.")
    covers_tiles = 1 < tasks <= expected_tasks if strided_convolution else tasks == expected_tasks
    if (
        not covers_tiles
        or request["num_warps"] != 4
        or call.get("facts", {}).get("internal_grid_barriers", 0)
        or any(
            int(buffer.get("abi", {}).get("pool_scope_stride_bytes", 0))
            for side in ("inputs", "outputs")
            for binding in call[side]
            for buffer in binding.get("buffers", ())
        )
    ):
        raise CodegenError("Ascend row tasks must cover disjoint owner-local tiles.")
    partition = {"tasks_per_owner": tasks, "owner_count": 1, "order": "owner-then-task"}
    parameters = call["parameters"]
    stages = parameters.get("ascend_num_stages")
    if parameters.get("wide_schedule") == "vocab" and call.get("wide_schedule") != "vocab":
        stages = None
    if stages is not None:
        if type(stages) is not int or not 1 <= stages <= 8:
            raise CodegenError("Ascend pipeline stages must be an integer in [1, 8].")
        partition["ascend_num_stages"] = stages
    if "ascend_npu_options" in parameters:
        from flagmega.codegen.triton.implementation import ascend_npu_options

        partition["ascend_npu_options"] = ascend_npu_options(parameters["ascend_npu_options"])
    persistent = parameters.get("persistent_ascend", False)
    if type(persistent) is not bool:
        raise CodegenError("Ascend persistence must be a bool.")
    if persistent and call.get("wide_schedule") == "vocab" and call.get("persistent_ascend") is True:
        partition["persistent_ascend"] = True
    return partition


def _ascend_task_extents(call, descriptor, tasks, target_capability):
    strided_convolution = False
    total_tiles = None
    greedy = call["family"] == "greedy_sample" and call["variant"] == "distributed_argmax"
    strided = call["family"] in ("elementwise", "concat", "broadcast_to", "slice")
    if strided:
        tile = call["tile"]
        if call["family"] == "concat":
            width = sum(entry["capacity"] for entry in call["entries"])
            total_tiles = call["total_tiles"]
        else:
            width = call["local_capacity"] if call["family"] == "elementwise" else call["capacity"]
            total_tiles = -(-width // tile)
        if (
            descriptor.get("target_architecture") != "c220"
            or width < 2 * tile
            or call.get("task_launch_recipe") is not None
            or tasks != min(total_tiles, (target_capability or {}).get("vector_core_num", 0))
        ):
            raise CodegenError("Ascend strided tasks must match the tile count and vector core capacity.")
    elif call.get("whole_head_cta"):
        width = call["task_partition"]["owner_extent"]
        tile = call["task_partition"]["task_extent"]
    elif call["family"] == "hyper_inject" and call["variant"] == "ascend_tiles":
        tile = call["tile"]
        width = call["local_width"] * call["tokens"]
        if (
            descriptor.get("target_architecture") != "c220"
            or call["width"] % tile
            or call["local_width"] != call["width"] * call["gates"]
        ):
            raise CodegenError("Ascend HyperInject requires aligned tiles over complete streams.")
    elif call["family"] == "gated_residual_inject" and call["variant"] == "q4_0_planar":
        tile = call["chunk"]
        width = tasks * tile
        if (
            tasks != call["tasks"]
            or tasks != (target_capability or {}).get("vector_core_num")
            or tile != -(-call["d"] // tasks)
        ):
            raise CodegenError("Ascend injection tasks must partition the projected columns.")
    elif call["family"] == "dense_matmul" and call["variant"] == "warp_gemv":
        width, tile = call["local_n_capacity"], call["tile_n"]
    elif greedy:
        if (
            not call.get("single_owner")
            or tasks != call.get("partial_workspace_slots")
            or "ascend_greedy_cores" not in call["parameters"]
        ):
            raise CodegenError("Ascend greedy tasks require one owner and one workspace slot per worker.")
        width, tile = call["local_capacity"], call["tile"]
    elif call["family"] == "embedding" and call.get("weight_encoding") in ("Q4_0", "Q8_0"):
        width, tile = call["rows"], 1
    elif call["family"] == "embedding" and call["byte_feature_tile"]:
        width, tile = call["local_capacity"], call["byte_feature_tile"]
    else:
        width, tile, strided_convolution = _ascend_projection_task_extents(call)
    return width, tile, strided_convolution, greedy, strided, total_tiles


def _ascend_projection_task_extents(call):
    strided_convolution = False
    if call["family"] == "gdn_recurrent" and call["variant"] in ("persistent", "contiguous"):
        width, tile = call["local_capacity"], call["value_dim"]
        if (
            width != call["value_heads"] * tile
            or call["variant"] == "persistent"
            and not call["uniform_projection_rows"]
        ):
            raise CodegenError("Ascend recurrent tasks require complete, disjoint value heads.")
    elif call["family"] == "gdn_convolution" and call["variant"] == "contiguous":
        width, tile = call["local_capacity"], call["tile"]
        strided_convolution = True
    elif call["variant"] == "simt" and call.get("weight_encoding") in ("Q4_0", "Q8_0"):
        if call["family"] in ("block_fp8", "gated_block_fp8", "interleaved_projection"):
            width, tile = call["local_n_capacity"], call["tile_n"]
        elif call["family"] in ("sparse_experts_gate_up", "sparse_experts_down"):
            width, tile = call["scalar_n"], call["block_n"]
        else:
            raise CodegenError("Unsupported Ascend quantized row partition.")
    else:
        raise CodegenError("Unsupported Ascend row partition.")
    return width, tile, strided_convolution


def _ascend_sibling_partition(module, request, descriptor, selected, events, function):
    from flagmega.abi.programs.composition import ascend_sibling_tasks

    tasks = request["tasks_per_owner"]
    call_tasks = ascend_sibling_tasks(module, request["calls"], module.function_map[function])
    mesh = request.get("execution_mesh", {})
    if (
        descriptor.get("target_architecture") != "c220"
        or request.get("program_kind") != "ordinary"
        or request.get("requires_grid_wide_sync") is not False
        or mesh.get("kind") != "fixed"
        or mesh.get("mapping") != "row_major"
        or tuple(mesh.get("shape", ())) != (1,)
        or "launch_recipe" in request
        or tuple(request["grid"]) != (tasks, 1, 1)
        or call_tasks is None
        or max(call_tasks) != tasks
        or tuple(selected) != tuple(request["calls"])
        or len(events) != len(selected)
        or any(
            event["kind"] != "tir.kernel_call"
            or event.get("barrier_before")
            or event.get("participation_active", "True") != "True"
            for event in events
        )
        or any(
            int(buffer.get("abi", {}).get("pool_scope_stride_bytes", 0))
            for call in selected.values()
            for side in ("inputs", "outputs")
            for buffer in _hc_buffers(call, side)
        )
    ):
        raise CodegenError("Ascend sibling tasks require two independent, barrier-free AIV calls.")

    partition = None
    for event, count in zip(events, call_tasks, strict=True):
        if count > 1:
            part = _task_owner_partition(
                {**request, "tasks_per_owner": count, "grid": (count, 1, 1)},
                descriptor,
                [selected[event["call"]]],
                target_capability=module.metadata.get("target_capability"),
            )
            if count == tasks:
                partition = part
        if count < tasks:
            event["participation_active"] = f"_flagmega_task_index < {count}"
    return partition


def _verify_q8_k256_views(call, descriptor, plan):
    verify_vectorized_q8_views(call, descriptor["runtime_binding"], plan, descriptor["target_architecture"])


def _hc_single_call(program):
    if (
        program is None
        or program.get("pipeline_schedule")
        or program["device_functions"]
        or len(program["render_calls"]) != 1
        or len(program["entry_events"]) != 1
    ):
        return None
    (event,) = program["entry_events"]
    (call,) = program["render_calls"]
    if (
        event["kind"] != "tir.kernel_call"
        or event["call"] != call["call"]
        or event.get("barrier_before")
        or event.get("participation_active") != "True"
    ):
        return None
    scoped = {v["name"] for v in program.get("scoped_entry_arguments", ())}
    if scoped:
        import ast

        arguments = ast.parse(f"_({event['arguments']})", mode="eval")
        if any(isinstance(node, ast.Name) and node.id in scoped for node in ast.walk(arguments)):
            return None
    return call


def _hc_static_view(binding, buffers):
    abi = binding["abi"]
    view = buffers.get(binding["actual"])
    if (
        view is None
        or not view.mem_span.absolute_start.is_fixed
        or not view.mem_span.size.is_fixed
        or "view_byte_offset" in abi
        or abi.get("pool_scope_stride_bytes")
        or abi.get("owner_count") != 1
        or abi.get("placement_owner_count") != 1
    ):
        return None
    return view


def _hc_buffers(call, side):
    return (buffer for group in call.get(side, ()) for buffer in group["buffers"])


def _hc_same_value(left, right):
    return (
        left.mem_span.buffer.id == right.mem_span.buffer.id
        and left.offset == right.offset
        and left.mem_span.nbytes == right.mem_span.nbytes
    )


def _hc_overlaps(left, right):
    return (
        left.storage == right.storage
        and left.offset < right.offset + right.mem_span.nbytes
        and right.offset < left.offset + left.mem_span.nbytes
        and (left.mem_span.buffer.memory_space != "external" or left.mem_span.buffer.id == right.mem_span.buffer.id)
    )


def _hc_available_earlier(view, start, elided, allocations):
    """Prove an earlier write against allocator reuse within the function pool."""
    physical = view.mem_span.buffer
    if physical.live_start is None:
        return physical.role == "function_result"
    return all(
        other.id in elided
        or other.memory_space != physical.memory_space
        or other.live_start is not None
        and (other.live_end < start or other.live_start > physical.live_start)
        or other.start.is_fixed
        and other.size.is_fixed
        and (other.offset + other.nbytes <= view.offset or view.offset + view.mem_span.nbytes <= other.offset)
        for other in allocations
    )


def _hc_arguments(program, call):
    # The source event already resolved the typed bindings in this function
    # frame. Split the rendered argument list without interpreting its pointers.
    import ast

    source = f"_({program['entry_events'][0]['arguments']})"
    arguments = ast.parse(source, mode="eval").body.args
    return dict(zip(call["arguments"], (ast.get_source_segment(source, a) for a in arguments), strict=True))


def _hc_epilogue_program(program, call, consumer, epilogue, **metadata):
    from flagmega.codegen.triton.tir_package import _substitute

    arguments = _hc_arguments(program, call)
    extra = _hc_arguments(consumer, epilogue)
    names = {}
    for formal, expression in extra.items():
        if formal in arguments and arguments[formal] != expression:
            name = f"_hc_epilogue_{len(arguments)}"
            while name in arguments or name in extra:
                name += "_"
            names[formal] = name
        arguments[names.get(formal, formal)] = expression
    for key, fields in metadata.items():
        metadata[key] = {
            field: _substitute(value, names) if isinstance(value, str) else value for field, value in fields.items()
        }
    (event,) = program["entry_events"]
    return {
        **program,
        "entry_events": [{**event, "arguments": ", ".join(arguments.values())}],
        "render_calls": [{**call, **metadata, "arguments": list(arguments), "signature": ", ".join(arguments)}],
    }


def _fuse_structured_hc_epilogues(module, projected):
    """Fold stream-ordered HC pairs after assigning the program identities.

    The selected implementation advertises epilogue support in TIR, so
    runtime verification can also reproduce artifacts emitted before fusion.
    """
    from collections import Counter, defaultdict
    from itertools import pairwise

    from flagmega.codegen.triton.kernel_call_renderers import _buffer, _pointer
    from flagmega.ir import verify_buffer_plan

    programs = {p["symbol"]: p for p in projected["programs"]}
    launches = projected["kernels"]
    indices = defaultdict(list)
    for index, launch in enumerate(launches):
        indices[launch["entry_symbol"]].append(index)
    if not any(
        c["family"] in ("hc_pre_down_gate", "hc_pre_collapse") for p in programs.values() for c in p["render_calls"]
    ):
        return projected

    buffers = verify_buffer_plan(module)
    removed = set()
    for function in projected["program_execution"]["functions"]:
        name = function["function"]
        frame = buffers.function_map[name]
        allocations = [a for a in buffers.physical_buffers if a.function == name]
        readers, definitions = _count_hc_storage_uses(Counter, programs, name, buffers, frame)

        gates = {}
        steps = function["steps"]
        for step_index, (first, second) in enumerate(pairwise(steps)):
            match = _match_hc_epilogue(
                first, second, removed, programs, indices, definitions, name, launches, _buffer, buffers, readers
            )
            if match is None:
                continue
            a, b, pa, pb, ca, cb, down_gate, tile, n, source_binding, result_binding, source, intermediate, outputs = (
                match
            )

            start = intermediate.mem_span.buffer.live_start
            elided = {intermediate.mem_span.buffer.id, *(v.mem_span.buffer.id for v in outputs)}
            geometry = {}
            int8 = ca.get("int8_weight_only") and ca.get("int8_chunk_k") and ca.get("int8_vector_load")
            if down_gate:
                if (
                    cb["rank"] != n
                    or any(_hc_overlaps(source, v) for v in outputs)
                    or not all(_hc_available_earlier(v, start, elided, allocations) for v in outputs)
                ):
                    continue
                metadata = {key: cb[key] for key in ("up_rank", "down_scale", "inject_in_scale", "inject_out_scale")}
                metadata["up_result"] = cb["result"]
                metadata["rank"] = cb["rank"]
                if "inject" in cb:
                    metadata["inject_result"] = cb["inject"]
                if int8 and ca["parameters"].get("int8_reuse_rows") and ca["k"] == 8192 and tile == 4:
                    metadata["k_unroll"] = 4
                    if module.metadata.get("dense_projection_encoding") == "Q6_K":
                        metadata["k_unroll"] = 2
                        geometry["maxnreg"] = 80
                    elif module.metadata.get("sm120_decode_tuning") == "seeded":
                        metadata["k_unroll"] = 2
                        geometry["maxnreg"] = 72
                    elif module.metadata.get("sm120_decode_tuning") is True:
                        metadata["k_unroll"] = 2
                        geometry["num_warps"] = 8
                    pa = {**pa, **geometry}
                elif int8 and ca["parameters"].get("int8_reuse_rows") and ca["k"] == 8192 and tile == 1:
                    metadata["k_unroll"] = 2
                programs[a] = _hc_epilogue_program(pa, ca, pb, cb, fused_down_gate=metadata)
                gates[b] = (a, source, intermediate, outputs)
            else:
                previous_gate = gates.get(steps[step_index - 1].get("symbol")) if step_index else None
                geometry = _fuse_hc_collapse(
                    match, int8, programs, buffers, readers, allocations, previous_gate,
                    launches[indices[a][0]]["task_owner_partition"], _buffer, _pointer,
                )
                if geometry is None:
                    continue
            for i, j in zip(indices[a], indices[b], strict=True):
                launches[i] = {**launches[i], **geometry, "calls": [*launches[i]["calls"], *launches[j]["calls"]]}
            programs[a]["calls"] = launches[indices[a][0]]["calls"]
            removed.add(b)

    return _finalize_hc_epilogue_rewrites(removed, projected, programs, launches)


def _fuse_hc_collapse(
    match, int8, programs, buffers, readers, allocations, previous_gate, owner_partition, _buffer, _pointer,
):
    a, _, pa, pb, ca, cb, _, tile, n, source_binding, result_binding, source, intermediate, outputs = match
    start = intermediate.mem_span.buffer.live_start
    elided = {intermediate.mem_span.buffer.id, *(v.mem_span.buffer.id for v in outputs)}
    count, width = cb["hc_count"], cb["width"]
    tile_c = max(1, tile // count)
    quantized = "q8_result" in cb
    if (ca["k"] != 256 or n != count * width or tile % count or width % tile_c
            or width == tile_c or quantized and (not int8 or width % 32)):
        return
    if quantized:
        tile_c = 32
    result, *packed = outputs
    norm = _hc_static_view(_buffer(cb, "inputs", "norm_x"), buffers.buffer_map)
    if norm is None or any(_hc_overlaps(norm, v) for v in outputs):
        return
    if any(_hc_overlaps(source, v) for v in packed):
        return
    if _hc_overlaps(source, result):
        # The immediately preceding gate may write a replacement
        # activation into the otherwise dead up projection slot.
        gate = previous_gate
        if gate is None:
            return
        down_symbol, down_norm, down, (up_act, *inject) = gate
        if (not _hc_same_value(source, up_act) or readers[source.mem_span.buffer.id] != 1
                or intermediate.mem_span.nbytes < up_act.mem_span.nbytes
                or result_binding["abi"]["alignment_bytes"] < source_binding["abi"]["alignment_bytes"]
                or any(_hc_overlaps(intermediate, v) for v in (down_norm, *inject, norm, *outputs))
                or not _hc_available_earlier(
                    intermediate, down.mem_span.buffer.live_start,
                    {intermediate.mem_span.buffer.id, down.mem_span.buffer.id}, allocations)):
            return
        elided.add(source.mem_span.buffer.id)
        down_program = programs[down_symbol]
        (down_call,) = down_program["render_calls"]
        pool = result_binding["runtime_argument"]
        if (
            pool not in down_call["arguments"]
            or pool not in ca["arguments"]
            or _hc_arguments(down_program, down_call)[pool] != _hc_arguments(pa, ca)[pool]
        ):
            return
        redirect = _pointer(result_binding)
    else:
        redirect = None
    if not all(_hc_available_earlier(v, start, elided, allocations) for v in outputs):
        return
    if redirect is not None:
        gate_fields = {**down_call["fused_down_gate"], "up_result": redirect}
        programs[down_symbol] = {
            **down_program,
            "render_calls": [{**down_call, "fused_down_gate": gate_fields}],
        }
        ca = {**ca, "value": redirect}
        if "value_row" in ca:
            ca["value_row"] = redirect
    tasks = width // tile_c
    geometry = {"grid": [tasks, 1, 1]}
    if quantized:
        geometry["num_warps"] = 8
    pa = {**pa, **geometry, "tasks_per_owner": tasks}
    collapse_fields = ("norm", "result", "width", "hc_count", "stream_scale")
    if quantized:
        collapse_fields += ("q8_result",)
    programs[a] = _hc_epilogue_program(
        pa, ca, pb, cb, fused_collapse={**{key: cb[key] for key in collapse_fields}, "tile_c": tile_c})
    geometry["task_owner_partition"] = {**owner_partition,
                                        "tasks_per_owner": tasks}
    return geometry


def _finalize_hc_epilogue_rewrites(removed, projected, programs, launches):
    if not removed:
        return projected
    for function in projected["program_execution"]["functions"]:
        function["steps"] = [
            step for step in function["steps"] if step["kind"] != "program" or step["symbol"] not in removed
        ]
    return {
        **projected,
        "programs": [p for symbol, p in programs.items() if symbol not in removed],
        "kernels": [launch for launch in launches if launch["entry_symbol"] not in removed],
    }


def _count_hc_storage_uses(counter_type, programs, name, buffers, frame):
    readers = counter_type()
    definitions = counter_type()
    seen = set()
    for program in programs.values():
        if program["owning_function"] != name:
            continue
        for call in program["render_calls"]:
            definitions[call["call"]] += 1
            if call["call"] in seen:
                continue
            seen.add(call["call"])
            for binding in _hc_buffers(call, "inputs"):
                if (view := buffers.buffer_map.get(binding["actual"])) is not None:
                    readers[view.mem_span.buffer.id] += 1
    for identity in (identity for _, identities in frame.outputs for identity in identities):
        readers[buffers.buffer_map[identity].mem_span.buffer.id] += 1
    for edge in frame.calls:
        for _, identity in edge.arguments:
            readers[buffers.buffer_map[identity].mem_span.buffer.id] += 1
    return readers, definitions


def _match_hc_epilogue(
    first, second, removed, programs, indices, definitions, name, launches, _buffer, buffers, readers
):
    a, b = first.get("symbol"), second.get("symbol")
    if (
        first["kind"] != "program"
        or second["kind"] != "program"
        or {a, b} & removed
        or a not in programs
        or b not in programs
        or not indices[a]
        or not indices[b]
        or len(indices[a]) != len(indices[b])
    ):
        return
    pa, pb = programs[a], programs[b]
    ca, cb = _hc_single_call(pa), _hc_single_call(pb)
    # A scoped function can instantiate one program with different
    # physical entry signatures. Replace a definition only when all
    # of its invocations share the same projected signature.
    if (
        ca is None
        or cb is None
        or ca["family"] != "block_fp8"
        or ca["variant"] != "simt"
        or definitions[ca["call"]] != 1
        or definitions[cb["call"]] != 1
        or not ca["parameters"].get("hc_epilogue_fusion")
        or ca["local_m"] != 1
        or cb.get("tokens") != 1
        or cb["family"] not in ("hc_pre_down_gate", "hc_pre_collapse")
        or pa["owning_function"] != name
        or pb["owning_function"] != name
        or pa["signature_arguments"] != pb["signature_arguments"]
    ):
        return
    if any(
        j != i + 1
        or launches[i]["call_path"] != launches[j]["call_path"]
        or launches[i]["argument_bindings"] != launches[j]["argument_bindings"]
        or any(
            launch["requires_grid_wide_sync"]
            or launch.get("stream_index", 0)
            or launch.get("invocation_kind") != "program"
            for launch in (launches[i], launches[j])
        )
        for i, j in zip(indices[a], indices[b], strict=True)
    ):
        return

    down_gate = cb["family"] == "hc_pre_down_gate"
    iq4 = ca.get("weight_encoding") == "IQ4_XS" and ca.get("iq4_schedule") == "fp32_simt"
    q5 = ca.get("weight_encoding") == "Q5_K" and ca.get("q5_k_dp4a_v4")
    ascend = ca.get("wide_schedule") == "proj" and ca.get("weight_encoding") in ("Q4_0", "Q8_0") and down_gate
    int8 = ca.get("int8_weight_only") and ca.get("int8_chunk_k") and ca.get("int8_vector_load")
    if not (int8 or iq4 or down_gate and q5 or ascend):
        return
    n = ca["local_n_capacity"]
    tile = n // pa.get("tasks_per_owner", 1) if int8 else (ca["tile_n"] if ascend else ca["dp4a_tile_n"])
    if ascend:
        # Each tile completes K before either gate is computed. The
        # head/gate boundary must be aligned, but the last tile may be masked.
        if ca.get("ascend_split_k_vocab") or cb["up_rank"] % tile or ca["active_n"] != str(n):
            return
    elif pa.get("tasks_per_owner", 1) <= 1 or pa["tasks_per_owner"] * tile != n:
        return
    source_binding = _buffer(ca, "inputs", "value")
    result_binding = _buffer(ca, "outputs", "result")
    intermediate_binding = _buffer(cb, "inputs", "down" if down_gate else "up")
    source, intermediate, use = (
        _hc_static_view(binding, buffers.buffer_map)
        for binding in (source_binding, result_binding, intermediate_binding)
    )
    outputs = [_hc_static_view(binding, buffers.buffer_map) for binding in _hc_buffers(cb, "outputs")]
    if (
        source is None
        or intermediate is None
        or use is None
        or any(v is None for v in outputs)
        or result_binding["abi"]["scalar_dtype"] != "float32"
        or not _hc_same_value(intermediate, use)
        or readers[intermediate.mem_span.buffer.id] != 1
        or intermediate.mem_span.buffer.live_start is None
    ):
        return
    return a, b, pa, pb, ca, cb, down_gate, tile, n, source_binding, result_binding, source, intermediate, outputs


def _project_inline_f16_arguments(projected):
    """Bind only the typed buffer views that each Split-K phase accesses."""
    views = {}
    for program in projected["programs"]:
        for call in program["render_calls"]:
            plan = call.get("ascend_split_k_vocab", {})
            if plan.get("prepare", True):
                continue
            if call["ascend_vocab_phase"] == "gemv":
                names = ["_fm_value", "_fm_weight", "_fm_partials"]
                operands = plan["gemv_bindings"]
            else:
                names = ["_fm_partials", "_fm_result"]
                operands = plan["reduce_bindings"]
            arguments = program["signature_arguments"]
            views[program["symbol"]] = [(arguments.index(root), dtype, offset) for root, dtype, offset in operands]
            signature = ", ".join(names)
            (event,) = program["entry_events"]
            program.update(
                signature_arguments=names,
                typed_signature_arguments=names,
                signature=signature,
                scalar_arguments=[],
                scoped_entry_arguments=[],
                render_calls=[{**call, "arguments": names, "signature": signature}],
                entry_events=[{**event, "arguments": signature}],
            )
    for launch in projected["kernels"]:
        if launch["entry_symbol"] not in views:
            continue
        bindings = []
        dynamic = []
        for index, dtype, offset in views[launch["entry_symbol"]]:
            base = launch["argument_bindings"][index]
            if base["kind"] not in {"argument", "pointer"} or base.get("scope_stride_bytes", 0):
                raise CodegenError("Inline Split-K Ascend GEMV requires an unscoped pointer binding.")
            if index in launch["dynamic_argument_indices"]:
                dynamic.append(len(bindings))
            bindings.append(
                dict(
                    kind="pointer",
                    source=base["source"],
                    dtype=dtype,
                    byte_offset=base.get("byte_offset", 0) + offset,
                    scope_stride_bytes=0,
                )
            )
        launch.update(argument_bindings=bindings, dynamic_argument_indices=dynamic)
    return projected


def describe_kernel_programs(module, plan, descriptor):
    """Bind complete entries or project cuts without changing buffer ownership."""
    raw = plan.get("programs")
    if module.metadata.get("kernel_program_execution") is not None:
        from .structured_programs import describe_structured_programs

        projected = describe_structured_programs(module, plan, descriptor)
        projected = _fuse_structured_hc_epilogues(module, projected)
        if module.metadata.get("sm120_ordinary_decode"):
            _reuse_screened_candidates(projected["programs"], projected["kernels"])
        if module.metadata.get("sm120_nvfp4_overlap_gather"):
            return _overlap_nvfp4_gather(module, projected, descriptor["runtime_binding"])
        if descriptor.get("platform") == "ascend":
            return _project_inline_f16_arguments(projected)
        return projected
    requested = module.metadata.get("kernel_program_partition")
    if raw is None:
        if requested is not None:
            raise CodegenError("Kernel program request has no matching target package plan.")
        if any(c.get("task_partition", {}).get("tasks_per_owner", 1) > 1 for c in descriptor["render_calls"]):
            raise CodegenError("Task-partitioned callees require an explicit execution program.")
        if any("routed_grid" in c for c in descriptor["render_calls"]):
            raise CodegenError("Routed experts require explicit native program cuts.")
        return {}
    if plain_package_value(raw) != plain_package_value(requested):
        raise CodegenError("Kernel program plan differs from its target-owned partition request.")
    projected = _describe_program_partition(module, raw, descriptor)
    for program, launch in zip(projected["programs"], projected["kernels"], strict=True):
        launch.update(ascend_program_options(descriptor.get("platform"), program["render_calls"]))
    return projected


def _overlap_nvfp4_gather(module, projected, runtime_binding):
    """Fork between route selection and the first routed projection."""
    from flagmega.abi.programs.dependencies import verify_program_dependencies

    launches = projected["kernels"]
    by_entry = {program["symbol"]: program for program in projected["programs"]}
    starts = [i for i, launch in enumerate(launches) if launch.get("expert_cache_phase") == "plan"]
    split_hits = module.metadata.get("sm120_nvfp4_overlap_hits") is True
    gates = [i for i, launch in enumerate(launches) if launch.get("expert_projection_phase") != "miss" and any(
        call["family"] == "routed_experts_nvfp4_gate_up"
        for call in by_entry[launch["entry_symbol"]]["render_calls"])]
    if not starts or len(starts) != len(gates):
        raise CodegenError("Overlapped NVFP4 gather requires one cache plan and routed gate per layer.")
    proof = []
    prior_layer = []
    for start, gate in zip(starts, gates, strict=True):
        plan, copy = launches[start:start + 2]
        shared = launches[start + 2:gate]
        plan_call, = by_entry[plan["entry_symbol"]]["render_calls"]
        layer = plan_call["constexprs"]["LAYER"]
        shared_gate = f"layer_{layer}_shared_gate_up"
        if (copy.get("expert_cache_phase") != "copy" or not shared
                or any(launch["requires_grid_wide_sync"] or launch["call_path"]
                       or launch.get("invocation_kind") != "program" for launch in (plan, copy, *shared))
                or not any(call in (shared_gate, f"{shared_gate}.packed")
                           for launch in shared for call in launch["calls"])):
            raise CodegenError("NVFP4 gather and the shared expert must form adjacent ordinary branches.")
        proof.extend((
            {"symbol": plan["symbol"], "calls": plan["calls"], "depends_on": prior_layer},
            {"symbol": copy["symbol"], "calls": copy["calls"], "depends_on": [plan["symbol"]]},
        ))
        previous = [plan["symbol"]] if split_hits else prior_layer
        for launch in shared:
            proof.append({"symbol": launch["symbol"], "calls": launch["calls"], "depends_on": previous})
            previous = [launch["symbol"]]
        prior_layer = [copy["symbol"], *previous]
        if split_hits:
            gate_hit, gate_miss, down_hit, down_miss = launches[gate:gate + 4]
            phases = (gate_hit, gate_miss, down_hit, down_miss)
            calls = [by_entry[p["entry_symbol"]]["render_calls"][0] for p in phases]
            _, layers, offsets, ids, stage = plan_call["pointers"]
            if (tuple(p.get("expert_projection_phase") for p in phases) != ("hit", "miss", "hit", "miss")
                    or any(p["call_path"] or p["requires_grid_wide_sync"] for p in phases)
                    or any(c["constexprs"]["LAYER"] != layer for c in calls)
                    or any(c["pointers"][1:5] != [stage, layers, offsets, ids] for c in calls)
                    or any(c["family"] != "routed_experts_nvfp4_down" for c in calls[2:])):
                details = [(p["entry_symbol"], p.get("expert_projection_phase"), c["family"])
                           for p, c in zip(phases, calls, strict=True)]
                raise CodegenError(
                    f"NVFP4 cache overlap requires adjacent gate and down phases for layer {layer}. "
                    f"Found {details}."
                )
            # The copy only touches missed routes' Stage slices or cache slots.
            # The planner excludes all selected experts' slots from eviction.
            # Hit kernels read resident slots only, and gate/down writes are
            # indexed by route. A miss can read fetched weights after the join.
            launches[start + 1] = {**copy, "stream_index": 1, "fork_gather": True}
            launches[gate:gate + 4] = [gate_hit, down_hit, {**gate_miss, "join_gather": True}, down_miss]
        else:
            launches[start] = {**plan, "stream_index": 1, "fork_gather": True}
            launches[start + 1] = {**copy, "stream_index": 1}
            launches[gate] = {**launches[gate], "join_gather": True}
    _, completion = verify_program_dependencies(module, proof, runtime_binding, with_device_completion=True)
    if any(completion.values()):
        raise CodegenError("Overlapped NVFP4 gather cannot cross a device completion boundary.")
    if split_hits and (module.metadata.get("nvfp4_dynamic_slots") == 0 or "nvfp4_cache_victims" in module.metadata):
        _fuse_expert_plans(projected, by_entry, starts)
    return projected


def _fuse_expert_plans(projected, programs, starts):
    """Pass the selected IDs directly from the routing warp to the cache planner."""
    launches = projected["kernels"]
    removed = set()
    for start in starts:
        route, plan = launches[start - 1:start + 1]
        route_program, plan_program = (programs[k["entry_symbol"]] for k in (route, plan))
        call = _hc_single_call(route_program)
        cache, = plan_program["render_calls"]
        constants = cache["constexprs"]
        _, _, offsets, ids, _ = cache["pointers"]
        if (call is None or call["family"] != "staged_routing" or call["variant"] != "warp"
                or call["rows"] != 1 or call["k"] != constants["TOP_K"]
                or call["capacity"] != constants["NUM_EXPERTS"] or call["indices_pointer"] != ids
                or route["grid"] != [1, 1, 1] or route["requires_grid_wide_sync"]
                or route["call_path"] or route.get("stream_index", 0) or route.get("invocation_kind") != "program"
                or route["argument_bindings"] != plan["argument_bindings"]
                or route_program["signature_arguments"] != plan_program["signature_arguments"]):
            continue
        fused = _hc_epilogue_program(route_program, call, plan_program, cache, expert_cache_plan={
            "offsets": offsets, "layer": constants["LAYER"], "layers": constants["NUM_LAYERS"],
            "slot_bytes": constants["STAGE_SLOT_BYTES"], "slot_tile": constants["SLOT_TILE"],
            "ranked": constants.get("RANKED_VICTIMS", False),
        })
        combined_calls = [*route["calls"], *plan["calls"]]
        route_program.update(fused, calls=combined_calls)
        launches[start - 1] = {**route, "calls": combined_calls, "expert_cache_phase": "plan"}
        removed.add(plan["entry_symbol"])
    projected["programs"] = [p for p in projected["programs"] if p["symbol"] not in removed]
    projected["kernels"] = [k for k in launches if k["entry_symbol"] not in removed]


def _describe_program_partition(module, raw, descriptor, *, function_name=None, complete_scope=True):
    """Project an already verified partition in its actual function scope."""
    function_name = module.entry if function_name is None else function_name
    from flagmega.abi.programs.dependencies import elide_completed_device_barriers, verify_program_dependencies
    from flagmega.ir.schemas.program_order import program_ancestors, program_stream_indices

    streams = program_stream_indices(
        raw, policy=module.metadata.get("kernel_program_stream_policy", "minimum_chains_v1")
    )
    external_writes = device_completion = accesses = None
    if streams is not None:
        external_writes, device_completion, accesses = verify_program_dependencies(
            module, raw, descriptor["runtime_binding"], with_accesses=True
        )
    if (
        not isinstance(raw, (tuple, list))
        or not raw
        or any(
            not isinstance(p, Mapping) or not isinstance(p.get("calls"), (tuple, list)) or not p["calls"] for p in raw
        )
    ):
        raise CodegenError("Kernel program cuts must be non-empty mappings with calls.")
    complete_entry = len(raw) == 1 and complete_scope
    events = descriptor["entry_events"]
    control_events = {"barrier", "drain", "handoff"}
    if any(
        e["kind"] not in control_events | {"tir.kernel_call", "pipeline_kernel_call", "function_call", "loop"}
        for e in events
    ):
        raise CodegenError("Kernel program cuts require complete executable entry regions.")
    if not complete_entry and any(e["kind"] == "handoff" for e in events):
        raise CodegenError("Kernel program cuts cannot cross a root handoff without an inter-program lifetime ABI.")
    root_calls = [_entry_item_id(e, function_name) for e in events if e["kind"] not in control_events]
    flat = [str(c) for request in raw for c in request["calls"]]
    if flat != root_calls or len(flat) != len(set(flat)):
        raise CodegenError(
            "Kernel program calls must exactly partition executable entry calls in their original order."
        )
    calls = {str(c["call"]): c for c in descriptor["render_calls"]}
    schedule = module.metadata.get("q8_schedule")
    vectorized = ()
    if schedule is not None:
        vectorized = tuple(schedule.get("vectorized_calls", ()))
        if (
            set(schedule) != {"requested", "resolved", "vectorized_calls"}
            or schedule["requested"] not in ("legacy", "vectorized")
            or schedule["resolved"] != ("vectorized" if vectorized else "legacy")
            or (vectorized and schedule["requested"] != "vectorized")
            or len(set(vectorized)) != len(vectorized)
        ):
            raise CodegenError("The requested and resolved Q8_0 schedules disagree.")
    buffer_plan = None
    if vectorized:
        from flagmega.ir import verify_buffer_plan

        if not is_exact_single_token(module):
            raise CodegenError("Vectorized Q8_0 requires batch-one decode.")
        buffer_plan = verify_buffer_plan(module)
    vectorized_set = set(vectorized)
    seen_vectorized = []
    definitions = {str(d["function"]): d for d in descriptor["device_functions"]}
    programs = []
    launches = []
    cursor = 0
    symbols = set()
    device_channels = {}
    for request in raw:
        symbol = request["symbol"]
        warps = request["num_warps"]
        if (
            not _valid_symbol(symbol)
            or symbol in symbols
            or type(warps) is not int
            or warps not in (1, 2, 4, 8, 16, 32)
        ):
            raise CodegenError("Kernel program symbols/num_warps are invalid.")
        symbols.add(symbol)
        grid = list(request.get("grid", descriptor["grid"]))
        corex_local = (
            request.get("program_kind") == "ordinary" and request.get("tasks_per_owner", 1) == 1
            and corex_single_owner(request.get("data_placement", {}), descriptor.get("platform"))
        )
        corex_single_cta = corex_local and grid == [1, 1, 1] and request["execution_mesh"]["kind"] == "fixed"
        segment, cursor, completion_elisions = _slice_program_events(
            request,
            events,
            cursor,
            control_events,
            programs,
            raw,
            streams,
            elide_completed_device_barriers,
            symbol,
            accesses,
            device_completion,
            grid,
        )
        selected, used_functions, visited_events, pipeline = _project_program_calls(
            calls,
            definitions,
            segment,
            vectorized_set,
            descriptor,
            buffer_plan,
            seen_vectorized,
            module,
            complete_entry,
        )
        mesh_context, task_owner, contiguous_gdn, attention_head_mesh = _resolve_task_owner_geometry(
            request, descriptor, pipeline, visited_events, module, selected, segment, function_name, corex_local
        )
        launch = _build_program_launch(
            streams,
            device_completion,
            symbol,
            segment,
            device_channels,
            visited_events,
            warps,
            selected,
            request,
            task_owner,
            descriptor,
            grid,
            external_writes,
            module,
            contiguous_gdn,
            corex_local,
            corex_single_cta,
        )
        launches.append(launch)
        _emit_program_definition(
            selected,
            used_functions,
            attention_head_mesh,
            descriptor,
            module,
            task_owner,
            contiguous_gdn,
            mesh_context,
            programs,
            symbol,
            warps,
            segment,
            request,
            pipeline,
            completion_elisions,
        )
    _verify_program_stream_channels(streams, program_ancestors, raw, device_channels, seen_vectorized, vectorized)
    programs, launches = _expand_phased_programs(
        programs, streams, module, launches, descriptor.get("target_architecture"),
    )
    if module.metadata.get("sm120_ordinary_decode"):
        tile_convolution = not module.metadata.get("untiled_gdn_convolution", False)
        tiled = [_tile_decode_elementwise(program, launch, tile_gdn_convolution=tile_convolution)
                 for program, launch in zip(programs, launches, strict=True)]
        programs, launches = (list(values) for values in zip(*tiled, strict=True))
    from flagmega.codegen.triton.programs.function_programs import (
        KERNEL_PROGRAM_FUNCTION_SCHEMA,
        project_function_programs,
    )

    has_mesh = any("execution_mesh" in p for p in raw)
    if has_mesh and not all("execution_mesh" in p for p in raw):
        raise CodegenError("Mesh program plans require complete mesh contracts.")
    expert_bank = module.metadata.get("expert_bank") is not None
    shared = (
        streams is not None
        and (not has_mesh or expert_bank)
        and project_function_programs(module, descriptor, programs, launches)
    )
    structured_bank = (
        expert_bank and module.metadata["expert_bank"].get("nvfp4") is not None
        and "kernel_program_execution" in module.metadata
    )
    if expert_bank and not shared and not structured_bank:
        raise CodegenError("Expert bank programs require a verified function projection and dependency DAG.")
    if any(p.get("tasks_per_owner", 1) > 1 and p.get("scoped_entry_arguments") for p in programs):
        raise CodegenError("Task-to-owner programs cannot share writable CTA-private entry frames.")
    result = {
        "kernel_program_schema": KERNEL_PROGRAM_MESH_DAG_SCHEMA
        if has_mesh and streams is not None
        else KERNEL_PROGRAM_MESH_SCHEMA
        if has_mesh
        else KERNEL_PROGRAM_FUNCTION_SCHEMA
        if shared
        else KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA
        if streams is not None
        else KERNEL_PROGRAM_SCHEMA,
        "kernels": launches,
        "programs": programs,
        **({"q8_schedule": plain_package_value(schedule)} if schedule is not None else {}),
    }
    if module.metadata.get("continuous_iq4_stream") is True:
        from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.continuous_stream import fuse_programs

        result = fuse_programs(module, result)
    return result


def _verify_program_stream_channels(streams, program_ancestors, raw, device_channels, seen_vectorized, vectorized):
    if streams is not None:
        ancestors = program_ancestors(raw)
        for index, request in enumerate(raw):
            if device_channels[request["symbol"]] and any(
                device_channels[previous["symbol"]] and previous["symbol"] not in ancestors[request["symbol"]]
                for previous in raw[:index]
            ):
                raise CodegenError("Unordered device rendezvous require distinct distributed synchronization channels.")
    if tuple(seen_vectorized) != vectorized:
        raise CodegenError("Vectorized Q8_0 schedule differs from its ordered launch bindings.")

def _slice_program_events(
    request,
    events,
    cursor,
    control_events,
    programs,
    raw,
    streams,
    elide_completed_device_barriers,
    symbol,
    accesses,
    device_completion,
    grid,
):
    segment = []
    remaining = len(request["calls"])
    while remaining:
        event = events[cursor]
        cursor += 1
        segment.append(event)
        remaining -= event["kind"] not in control_events
    # Drains use the preceding call's pipe instances. Keep them with
    # that call so their endpoint pointers never escape its kernel.
    while cursor < len(events) and events[cursor]["kind"] == "drain":
        segment.append(events[cursor])
        cursor += 1
    if len(programs) == len(raw) - 1:
        segment.extend(events[cursor:])
        cursor = len(events)
    segment = _incoming_completion(segment)
    completion_elisions = []
    if streams is not None:
        segment, completion_elisions = elide_completed_device_barriers(
            segment, symbol, raw, accesses, device_completion
        )
        segment = _incoming_completion(segment)
    if (
        grid == [1, 1, 1]
        and request.get("program_kind") == "ordinary"
        and "launch_recipe" not in request
        and request.get("tasks_per_owner", 1) == 1
    ):
        segment = _single_cta_barriers(segment)
    return segment, cursor, completion_elisions


def _project_program_calls(
    calls, definitions, segment, vectorized_set, descriptor, buffer_plan, seen_vectorized, module, complete_entry
):
    selected = {}
    used_functions = {}
    visited_events = []

    def visit(local_events, *, selected=selected, used_functions=used_functions, visited_events=visited_events):
        for event in _events(local_events):
            visited_events.append(event)
            if event["kind"] in {"tir.kernel_call", "pipeline_kernel_call"}:
                selected[event["call"]] = calls[event["call"]]
            elif event["kind"] == "function_call":
                name = str(event["callee"])
                if name in used_functions:
                    continue
                definition = definitions[name]
                used_functions[name] = definition
                schedule = definition["schedule"]
                visit(schedule["consumer_events"])

    visit(segment)
    for call_id in selected.keys() & vectorized_set:
        call = selected[call_id]
        _verify_q8_k256_views(call, descriptor, buffer_plan)
        selected[call_id] = {**call, "q8_schedule": "vectorized"}
        seen_vectorized.append(call_id)
    from flagmega.codegen.triton.programs.pipeline_programs import project_pipeline_schedule

    pipeline = project_pipeline_schedule(
        module, descriptor["pipeline_schedule"], segment, complete_entry=complete_entry
    )
    return selected, used_functions, visited_events, pipeline


def _resolve_task_owner_geometry(
    request, descriptor, pipeline, visited_events, module, selected, segment, function_name, corex_local
):
    mesh_context = {}
    if corex_local or ("execution_mesh" in request and descriptor.get("platform") == "ascend"):
        from flagmega.codegen.triton.tir_package import _local_mesh

        mesh_context = _local_mesh(request["data_placement"])
        if (
            any(extent != 1 for extent in mesh_context["mesh_hierarchy"])
            or request.get("requires_grid_wide_sync")
            or pipeline is not None
        ):
            raise CodegenError(
                "Local Triton programs require a single data owner and no transfer pipeline or grid wait."
            )
        mesh_context.update(
            distributed_entry=False,
            use_tle=False,
            grid_barrier_axis_groups=(),
            dynamic_execution=request["execution_mesh"]["kind"] == "dynamic",
            single_owner_cta_tasks=request.get("tasks_per_owner", 1) > 1,
        )
    elif "execution_mesh" in request:
        from flagmega.codegen.triton.tir_package import _attach_grid_barrier_axis_groups, _mesh_context

        mesh_context = _mesh_context(request["data_placement"])
        mesh_context.update(
            distributed_entry=True, use_tle=True, dynamic_execution=request["execution_mesh"]["kind"] == "dynamic"
        )
        # Scope the rendezvous to the events reached by this program.
        mesh_context["grid_barrier_axis_groups"] = _attach_grid_barrier_axis_groups(
            visited_events, None, mesh_context
        )
    task_descriptor = {**descriptor, **mesh_context}
    if (
        descriptor.get("platform") == "ascend"
        and request.get("tasks_per_owner", 1) > 1
        and len(request["calls"]) > 1
    ):
        task_owner = _ascend_sibling_partition(module, request, task_descriptor, selected, segment, function_name)
    else:
        task_owner = _task_owner_partition(
            request,
            task_descriptor,
            list(selected.values()),
            events=segment,
            target_capability=module.metadata.get("target_capability"),
        )
    contiguous_gdn = next(
        (
            call
            for call in selected.values()
            if (call.get("family"), call.get("variant")) == ("gdn_recurrent", "contiguous")
        ),
        None,
    )
    if contiguous_gdn:
        if not task_owner or task_owner["tasks_per_owner"] <= 1:
            raise CodegenError("Contiguous GDN requires independent Ascend head tasks.")
        mesh_context["use_tle"] = contiguous_gdn["value_tile"] < contiguous_gdn["head_value_block"]
    attention_head_mesh = bool(task_owner and "attention_writers" in task_owner)
    if attention_head_mesh:
        # The event verifier proved this call follows the full-grid
        # barrier. Only the combine invocation is predicated.
        segment[-1]["participation_active"] = "_flagmega_task_index == 0"
    return mesh_context, task_owner, contiguous_gdn, attention_head_mesh


def _build_program_launch(
    streams,
    device_completion,
    symbol,
    segment,
    device_channels,
    visited_events,
    warps,
    selected,
    request,
    task_owner,
    descriptor,
    grid,
    external_writes,
    module,
    contiguous_gdn,
    corex_local,
    corex_single_cta,
):
    completes_device = streams is not None and device_completion[symbol]
    if completes_device:
        segment.append({"kind": "barrier", "scope": "device", "reason": "program_device_completion"})
    device_channels[symbol] = completes_device or any(
        e["kind"] == "barrier"
        and e.get("scope") == "device"
        or e.get("barrier_before")
        and e.get("barrier_scope") == "device"
        for e in visited_events
    )
    if any(warps < int(c.get("parameters", {}).get("compute_num_warps", 1)) for c in selected.values()):
        raise CodegenError("Kernel program warp count is below a selected callee requirement.")
    synchronized = any(
        (e["kind"] == "barrier" and e.get("scope") in {"grid", "device"})
        or (e.get("barrier_before") and e.get("barrier_scope") in {"grid", "device"})
        for e in visited_events
    )
    internal_grid_sync = [
        c for c in selected.values()
        if int(c.get("facts", {}).get("internal_grid_barriers", 0)) > 0
        # Boxing orders peer reads through the emitted barriers and program dependencies.
        or (c.get("family") != "distributed_boxing" and "grid_sync" in c.get("facts", {}).get("requires", ()))
    ]
    if corex_single_cta:
        verify_corex_local_barriers(internal_grid_sync)
    else:
        synchronized |= bool(internal_grid_sync)
    synchronized |= completes_device
    if corex_local and synchronized:
        raise CodegenError("CoreX ordinary launches cannot contain grid or device waits.")
    if (
        "launch_recipe" in request or task_owner and any(c["family"] == "block_fp8" for c in selected.values())
    ) and synchronized:
        raise CodegenError("Independent dynamic tiles cannot contain grid/device waits.")
    if request.get("launch_pdl") and synchronized:
        raise CodegenError("PDL programs cannot require grid-wide synchronization.")
    if "requires_grid_wide_sync" in request and request["requires_grid_wide_sync"] != bool(synchronized):
        raise CodegenError("Program requires_grid_wide_sync differs from its internal barriers.")
    if descriptor.get("platform") == "ascend" and synchronized:
        raise CodegenError("Ascend Triton programs cannot request a grid or device barrier.")
    launch = {
        "symbol": symbol,
        "grid": grid,
        "num_warps": warps,
        "dynamic_argument_indices": list(descriptor["dynamic_argument_indices"]),
        "requires_grid_wide_sync": bool(synchronized),
        "calls": list(request["calls"]),
        **(
            {key: plain_package_value(request[key]) for key in ("execution_mesh", "program_kind", "data_placement")}
            if "execution_mesh" in request
            else {}
        ),
        **({"launch_recipe": plain_package_value(request["launch_recipe"])} if "launch_recipe" in request else {}),
        **({"launch_pdl": request["launch_pdl"]} if "launch_pdl" in request else {}),
        **({"maxnreg": request["maxnreg"]} if "maxnreg" in request else {}),
        **({"enable_static_shared": request["enable_static_shared"]} if "enable_static_shared" in request else {}),
        **({"task_owner_partition": task_owner} if task_owner else {}),
        **(
            {
                "depends_on": list(request["depends_on"]),
                "stream_index": streams[symbol],
                "external_writes": list(external_writes[symbol]),
                "device_completion": bool(completes_device),
            }
            if streams is not None
            else {}
        ),
    }
    if task_owner and task_owner.get("persistent_ascend"):
        # The partition retains the complete logical tile count for verification.
        cores = module.metadata["target_capability"]["vector_core_num"]
        launch["grid"] = [min(cores, task_owner["tasks_per_owner"]), 1, 1]
    if synchronized and any("routed_grid" in c for c in selected.values()):
        raise CodegenError("Routed expert launches publish through program completion.")
    _q8_program_options(list(selected.values()), launch)
    if contiguous_gdn:
        launch["compile_options"] = {"num_stages": contiguous_gdn["num_stages"]}
    stages = {
        call["parameters"]["num_stages"] for call in selected.values()
        if call.get("facts", {}).get("independent_prefill") and "num_stages" in call["parameters"]
    }
    if stages:
        (stage_count,) = stages
        launch["compile_options"] = {"num_stages": stage_count}
    return launch



def _emit_program_definition(
    selected,
    used_functions,
    attention_head_mesh,
    descriptor,
    module,
    task_owner,
    contiguous_gdn,
    mesh_context,
    programs,
    symbol,
    warps,
    segment,
    request,
    pipeline,
    completion_elisions,
):
    inline_function = None
    if any(c.get("facts", {}).get("warp_specialized_entry") for c in selected.values()) and used_functions:
        # Native warp specialization must be lowered in the kernel entry,
        # including through an ordinary distributed ABI wrapper.
        if len(used_functions) != 1:
            raise CodegenError("Warp-specialized entries require one direct inline function boundary.")
        inline_function = next(iter(used_functions))
    templates = {}
    whole_head_cta = any(call.get("whole_head_cta") for call in selected.values())
    if attention_head_mesh or descriptor.get("platform") == "ascend":
        families = {(call["family"], call["variant"]) for call in selected.values()}
        templates["kernel_templates"] = tuple(
            template
            for spec, template in zip(
                descriptor["kernel_template_specs"], descriptor["kernel_templates"], strict=True
            )
            if (spec["kernel"], spec["variant"]) in families
        )
        if attention_head_mesh and module.metadata.get("paged_attention_kv_lookahead") is True:
            templates["paged_attention_kv_lookahead"] = True
    if task_owner and (
        whole_head_cta
        or any(call["family"] in ("fp32_router_logits", "greedy_sample") for call in selected.values())
    ):
        (callee,) = selected.values()
        # These standalone entries use a family-specific task count.
        # Dense GEMV templates interpret it as an output tile schedule.
        (template,) = (
            template
            for spec, template in zip(
                descriptor["kernel_template_specs"], descriptor["kernel_templates"], strict=True
            )
            if (spec["kernel"], spec["variant"]) == (callee["family"], callee["variant"])
        )
        templates["kernel_templates"] = (template,)
    if contiguous_gdn:
        templates["shared_silu"] = True
    if whole_head_cta:
        mesh_context["single_owner_cta_tasks"] = True
        if not any(call.get("phased_whole_head") for call in selected.values()):
            templates.update(gdn_helper_variant="persistent", shared_silu=True)
    programs.append(
        {
            "symbol": symbol,
            "num_warps": warps,
            "entry_events": segment,
            **(
                {
                    key: request[key]
                    for key in (
                        "grid",
                        "maxnreg",
                        "enable_static_shared",
                        "launch_pdl",
                        "requires_grid_wide_sync",
                        "depends_on",
                        "program_kind",
                    )
                    if key in request
                }
            ),
            "render_calls": list(selected.values()),
            "device_functions": list(used_functions.values()),
            "pipeline_schedule": pipeline,
            **({"tasks_per_owner": task_owner["tasks_per_owner"]} if task_owner else {}),
            **({"attention_head_mesh": True} if attention_head_mesh else {}),
            "completed_device_barriers": completion_elisions,
            **({"mesh_context": mesh_context} if mesh_context else {}),
            **({"entry_inline_function": inline_function} if inline_function else {}),
            **templates,
        }
    )



def _expand_phased_programs(programs, streams, module, launches, architecture):
    from flagmega.codegen.triton.renderers.matmul.platforms.nvidia.sm90.pdl_gemv import (
        expand_rms_lm_head_argmax_phases,
    )

    cache_layout = (module.metadata.get("expert_bank", {}).get("nvfp4")
                    if streams is None and "kernel_program_execution" in module.metadata
                    and module.metadata.get("nvfp4_expert_cache") is True else None)
    full_k_down = module.metadata.get("nvfp4_routed_full_k") is True
    overlap_hits = module.metadata.get("sm120_nvfp4_overlap_hits") is True
    if any(_is_phased_greedy_sample(program) or any(
            call.get("phased_whole_head") or call.get("phased_qsa") or call.get("corex_dsa_phased")
            or call.get("int8_plane_screen") or call.get("pooled_prefill") or call.get("pooled_decode")
            or call.get("ascend_split_k_vocab") or call.get("routed_partials") or call.get("grouped_phases")
            or call.get("swiglu_split_k") or call.get("gdn_split_v") or call.get("family") == "sm90_pdl_gemv"
            for call in program["render_calls"])
           or cache_layout is not None and any(
               "nvfp4_cache_top_k" in call for call in program["render_calls"])
           or full_k_down and any(call["family"] == "routed_experts_nvfp4_down"
                                  for call in program["render_calls"])
           or overlap_hits and any(call["family"] in ("routed_experts_nvfp4_gate_up", "routed_experts_nvfp4_down")
                                   for call in program["render_calls"])
           for program in programs):
        if streams is not None or "kernel_program_execution" not in module.metadata:
            raise CodegenError("Phased kernels require serial structured program execution.")
        from flagmega.codegen.triton.renderers.attention.dsa import expand_corex_dsa_phases
        from flagmega.codegen.triton.renderers.moe.routed import expert_cache_phases
        from flagmega.codegen.triton.renderers.moe.routed_grouped import expand_grouped

        expanded = [
            phase
            for program, launch in zip(programs, launches, strict=True)
            for head_program, head_launch in _expand_whole_head_phases(program, launch)
            for qsa_program, qsa_launch in _expand_qsa_phases(head_program, head_launch)
            for dsa_program, dsa_launch in expand_corex_dsa_phases(qsa_program, qsa_launch)
            for greedy_program, greedy_launch in _expand_greedy_sample_phases(dsa_program, dsa_launch)
            for vocab_program, vocab_launch in _expand_ascend_vocab_phases(greedy_program, greedy_launch)
            for routed_program, routed_launch in _expand_routed_bank_phases(vocab_program, vocab_launch)
            for swiglu_program, swiglu_launch in _expand_swiglu_phases(routed_program, routed_launch)
            for recurrent_program, recurrent_launch in _expand_gdn_recurrent_phases(swiglu_program, swiglu_launch)
            for screen_program, screen_launch in _expand_int8_head_phases(
                recurrent_program, recurrent_launch, module.metadata.get("sm120_decode_tuning"))
            for cache_program, cache_launch in expert_cache_phases(
                screen_program, screen_launch, cache_layout, full_k_down,
                module.metadata.get("sm120_nvfp4_overlap_gather") is True,
                overlap_hits, module.metadata.get("nvfp4_dynamic_slots"), "nvfp4_cache_victims" in module.metadata,
                module.metadata.get("sm120_decode_tuning"))
            for grouped_program, grouped_launch in expand_grouped(cache_program, cache_launch)
            for phase in expand_rms_lm_head_argmax_phases(grouped_program, grouped_launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if any(call.get("prefill_cache_update") for program in programs for call in program["render_calls"]):
        if streams is not None:
            raise CodegenError("Prefill cache update phases require ordered program launches.")
        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in _expand_prefill_cache_update(program, launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if any(call.get("has_union_sparse") for program in programs for call in program["render_calls"]):
        from flagmega.codegen.triton.renderers.attention.phased_qsa import expand_sm120_paged_flash

        if streams is not None:
            raise CodegenError("SM120 sparse union flash attention requires ordered program launches.")
        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in expand_sm120_paged_flash(program, launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if any(call.get("variant") == "sm120_chunked_wy" for program in programs
           for call in program["render_calls"]):
        if streams is not None:
            raise CodegenError("SM120 chunked WY requires ordered program launches.")
        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in _expand_sm120_wy(program, launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if any(call.get("prefill_recipe")
           for program in programs for call in program["render_calls"]):
        if streams is not None:
            raise CodegenError("SM120 prefill projections require ordered program launches.")
        expanded = [
            phase for program, launch in zip(programs, launches, strict=True)
            for phase in _expand_sm120_prefill_projection(program, launch)
        ]
        programs, launches = (list(values) for values in zip(*expanded, strict=True))
    if architecture == "sm120" and "kernel_program_execution" in module.metadata:
        tiled = [_tile_prefill_slice(program, launch) for program, launch in zip(programs, launches, strict=True)]
        programs, launches = (list(values) for values in zip(*tiled, strict=True))
    return programs, launches


def _tile_prefill_slice(program, launch):
    from flagmega.abi.programs.prefill_projection import prefill_slice_recipe

    calls = program["render_calls"]
    if (len(calls) != 1 or calls[0]["family"] != "slice" or not calls[0].get("tile_task")
            or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]):
        return program, launch
    recipe = prefill_slice_recipe(launch.get("launch_recipe"))
    if recipe is None:
        return program, launch
    geometry = {"grid": list(recipe.grid_upper_bound)}
    return ({**program, **geometry, "render_calls": [{**calls[0], "tile": recipe.tile_size}]},
            {**launch, **geometry, "launch_recipe": recipe.to_data()})


def _expand_sm120_wy(program, launch):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    calls = program["render_calls"]
    if not any(call.get("variant") == "sm120_chunked_wy" for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]):
        raise CodegenError("SM120 chunked WY requires one isolated recurrent call.")
    call, = calls
    parent = program["symbol"]
    chunk_recipe = TaskLaunchRecipe.from_data(call["parameters"]["wy_chunk_recipe"])
    update_tasks = 32 * (128 // call["value_tile"])
    for phase, symbol in (("prepare", f"{parent}_prepare"), ("update", parent), ("finish", f"{parent}_finish")):
        grid = (update_tasks, 1, 1) if phase == "update" else chunk_recipe.grid_upper_bound
        geometry = {"symbol": symbol, "grid": list(grid)}
        phase_launch = {**launch, **geometry}
        phase_launch.pop("launch_recipe", None)
        phase_launch.pop("task_owner_partition", None)
        if phase != "update":
            phase_launch["launch_recipe"] = chunk_recipe.to_data()
        yield ({**program, **geometry, "phased_parent": parent,
                "render_calls": [{**call, "wy_phase": phase}]}, phase_launch)


def _expand_sm120_prefill_projection(program, launch):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    calls = program["render_calls"]
    if not any(call.get("prefill_recipe") for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or "launch_recipe" not in launch):
        raise CodegenError("SM120 prefill projection requires an isolated kernel.")
    call, = calls
    parent = program["symbol"]
    for tasks_key, flag_key in (("q6_k_unpack_tasks", "q6_k_unpack"), ("hc8_unpack_tasks", "hc8_unpack")):
        if tasks := call.get(tasks_key):
            geometry = {"symbol": f"{parent}_unpack", "grid": [tasks, 1, 1], "num_warps": 8}
            unpack = {**launch, **geometry}
            del unpack["launch_recipe"]
            unpack.pop("task_owner_partition", None)
            yield ({**program, **geometry, "phased_parent": parent,
                    "render_calls": [{**call, flag_key: True}]}, unpack)
            break
    recipe = TaskLaunchRecipe.from_data(call["prefill_recipe"])
    geometry = {"grid": list(recipe.grid_upper_bound)}
    if call.get("q6_k_affine") or (
        call.get("weight_encoding") == "Q6_K" and tuple(call.get("prefill_tile", ())) == (64, 128, 64)
    ):
        geometry["num_warps"] = 8
    yield {**program, **geometry}, {**launch, **geometry, "launch_recipe": recipe.to_data()}


def _reuse_screened_candidates(programs, launches):
    entries = {p["symbol"]: i for i, p in enumerate(programs)}
    launch_counts = Counter(launch["entry_symbol"] for launch in launches)
    for index in range(1, len(launches)):
        before, after = launches[index - 1:index + 1]
        if (before["call_path"] or after["call_path"] or launch_counts[after["entry_symbol"]] != 1
                or before["invocation_kind"] != "program" or after["invocation_kind"] != "program"
                or before["argument_bindings"] != after["argument_bindings"]):
            continue
        producer = programs[entries[before["entry_symbol"]]]
        consumer_index = entries[after["entry_symbol"]]
        consumer = programs[consumer_index]
        producer_calls, consumer_calls = producer["render_calls"], consumer["render_calls"]
        if len(producer_calls) != 1 or len(consumer_calls) != 1:
            continue
        head, = producer_calls
        sample, = consumer_calls
        if (head.get("screen_phase") not in ("refine", "refine3") or sample["family"] != "greedy_sample"
                or sample["variant"] != "distributed_argmax" or not sample["single_owner"]
                or len(consumer["entry_events"]) != 1 or consumer["device_functions"]
                or consumer["pipeline_schedule"] is not None or launches[index]["requires_grid_wide_sync"]
                or launches[index]["grid"] != [1, 1, 1]
                or sample["batch_capacity"] != 1 or sample["result_capacity"] != 1
                or head["result"] != sample["logits"] or head["local_n_capacity"] != sample["vocab_size"]):
            continue
        # Direct consecutive invocations share the same physical frame.
        # Greedy writes only its scalar result and leaves the head workspace live.
        bounds = head["int8_plane_screen"]
        programs[consumer_index] = {**consumer, "num_warps": 1, "render_calls": [
            {**sample, "screened_candidates": bounds.get("final_candidates", bounds["candidates"]),
             "screened_count": bounds.get("final_count", bounds["count"])},
        ]}
        launches[index] = {**launches[index], "num_warps": 1}


def _tile_decode_elementwise(program, launch, *, tile_gdn_convolution):
    calls = program["render_calls"]
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or launch.get("program_kind") != "ordinary"
            or launch.get("execution_mesh", {}).get("shape") != [1]):
        return program, launch
    call, = calls
    partition = launch.get("task_owner_partition")
    if (call["family"] == "block_fp8" and call.get("int8_weight_only") and call["local_m"] == 1
            and call["k"] == 2048 and call["local_n_capacity"] in (2048, 8192)
            and call["parameters"].get("int8_reuse_rows") and partition is not None
            and launch["num_warps"] == 1):
        width = call["local_n_capacity"]
        tile, warps = 8, 2
        tasks = width // tile
        geometry = {"grid": [tasks, 1, 1], "num_warps": warps}
        return ({**program, **geometry, "tasks_per_owner": tasks,
                 "render_calls": [{**call, "int8_preserve_k_fold": True}]},
                {**launch, **geometry, "task_owner_partition": {**partition, "tasks_per_owner": tasks}})
    if launch["grid"] != [1, 1, 1]:
        return program, launch
    if tile_gdn_convolution and call["family"] == "gdn_convolution" and call["variant"] == "persistent":
        width = call["local_capacity"]
        flag = "channel_tile_cta"
    elif call["family"] == "hyper_inject" and call["variant"] == "local":
        width = call["local_width"]
        flag = "element_tile_cta"
    else:
        return program, launch
    if call["tokens"] != 1 or width < 2048:
        return program, launch
    tile = 256
    geometry = {"grid": [-(-width // tile), 1, 1]}
    return ({**program, **geometry, "render_calls": [{**call, "tile": tile, flag: True}]},
            {**launch, **geometry})


def _is_phased_greedy_sample(program):
    calls = program["render_calls"]
    return (
        program.get("tasks_per_owner", 1) > 1
        and len(calls) == 1
        and calls[0]["family"] == "greedy_sample"
        and calls[0]["variant"] == "distributed_argmax"
    )


def _expand_int8_head_phases(program, launch, cascade=False):
    calls = program["render_calls"]
    if not any(call.get("int8_plane_screen") for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or launch.get("program_kind") != "ordinary" or "launch_recipe" in launch):
        raise CodegenError("INT8 head screening requires one isolated ordinary projection.")
    call, = calls
    parent, n = program["symbol"], call["local_n_capacity"]
    dp4a3 = call.get("int8_plane_screen_layout") == "dp4a_3_3_2"
    tighten_ctas, compact_ctas, seeded = (128 if dp4a3 else 256), -(-n // 1024), cascade == "seeded"
    if dp4a3 and seeded:
        phases = (
            ("prep_x", 1, 2), ("screen3", n // 8, 8), ("select_seeds", compact_ctas, 4),
            ("seed3", -(-compact_ctas // 8), 8), ("threshold", 1, 1), ("compact", compact_ctas, 4),
            ("tighten6", tighten_ctas, 8), ("tightened_threshold", 1, 4), ("compact_final", compact_ctas, 4),
            ("refine3", 32, 8),
        )
    elif seeded:
        phases = (
            ("screen", n // 8, 2), ("select_seeds", compact_ctas, 4), ("seed", -(-compact_ctas // 8), 2),
            ("threshold", 1, 1), ("compact", compact_ctas, 4), ("tighten", tighten_ctas, 2),
            ("tightened_threshold", 1, 4), ("compact_final", compact_ctas, 4), ("refine", 64, 2),
        )
    else:
        tail = (("tighten", tighten_ctas, 2), ("tightened_threshold", 1, 4), ("refine", 256, 2))
        phases = (
            ("screen", n // 8, 2), ("max", call["screen_partial_size"], 4),
            ("threshold", 1, 1), ("compact", compact_ctas, 4), *(tail if cascade else (("refine", 64, 2),)),
        )
    for phase, grid, warps in phases:
        symbol = parent if phase in ("screen", "screen3") else f"{parent}_{phase}"
        geometry = {"symbol": symbol, "grid": [grid, 1, 1], "num_warps": warps}
        phase_launch = {**launch, **geometry}
        phase_launch.pop("task_owner_partition", None)
        yield ({**program, **geometry, "phased_parent": parent, "tasks_per_owner": 1,
                "render_calls": [{**call, "screen_phase": phase,
                                  **({"screen_tighten_ctas": tighten_ctas} if cascade else {}),
                                  **({"screen_seed_count": compact_ctas} if seeded else {}),
                                  "screen_refine_ctas": grid if phase in ("refine", "refine3") else 0}]}, phase_launch)


def _expand_routed_bank_phases(program, launch):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    calls = program["render_calls"]
    if not any(call.get("routed_partials") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or launch.get("program_kind") != "ordinary"
        or "launch_recipe" not in launch
    ):
        raise CodegenError("Routed Q4_0 partials require an isolated ordinary launch.")
    (event,) = program["entry_events"]
    if event["kind"] != "tir.kernel_call" or event.get("barrier_before"):
        raise CodegenError("Routed Q4_0 phases require direct stream-ordered calls.")
    (call,) = calls
    parent = program["symbol"]
    yield {**program, "phased_parent": parent}, launch

    recipe = TaskLaunchRecipe(call["routed_reduce_elements"], call["routed_reduce_tile"], "ordinary")
    geometry = {"symbol": f"{parent}_reduce", "grid": list(recipe.grid_upper_bound)}
    yield (
        {**program, **geometry, "phased_parent": parent, "render_calls": [{**call, "routed_phase": "reduce"}]},
        {**launch, **geometry, "launch_recipe": recipe.to_data(), "compile_options": {"num_stages": 1}},
    )


def _expand_swiglu_phases(program, launch):
    calls = program["render_calls"]
    if not any(call.get("swiglu_split_k") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
    ):
        raise CodegenError("Split-K SwiGLU requires an isolated, barrier-free call.")
    (call,) = calls
    plan = call["swiglu_split_k"]
    parent = program["symbol"]
    phases = (("partials", 2 * plan["tiles"] * plan["splits"]), ("finalize", plan["tiles"]))
    for phase, blocks in phases:
        symbol = parent if phase == "finalize" else f"{parent}_partials"
        geometry = {"symbol": symbol, "grid": [blocks, 1, 1]}
        phase_launch = {**launch, **geometry}
        if phase == "partials":
            phase_launch.pop("launch_recipe", None)
            phase_launch["enable_ubuf_saving"] = True
        yield (
            {**program, **geometry, "phased_parent": parent, "render_calls": [{**call, "swiglu_phase": phase}]},
            phase_launch,
        )


def _expand_ascend_vocab_phases(program, launch):
    calls = program["render_calls"]
    if not any(call.get("ascend_split_k_vocab") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
    ):
        raise CodegenError("Split-K Ascend GEMV requires an isolated, barrier-free call.")
    (call,) = calls
    plan = call["ascend_split_k_vocab"]
    parent = program["symbol"]
    phases = ([("prepare", 1)] if plan.get("prepare", True) else []) + [("gemv", plan["cores"])]
    if plan["tail"]:
        phases.append(("reduce", plan["tail"]))
    for phase, blocks in phases:
        symbol = parent if phase == "gemv" else f"{parent}_{phase}"
        geometry = {"symbol": symbol, "grid": [blocks, 1, 1]}
        phase_launch = {**launch, **geometry}
        partition = phase_launch.pop("task_owner_partition")
        phase_call = {**call, "ascend_vocab_phase": phase}
        if phase == "gemv":
            # The workspace and K partition use the selected static launch grid.
            phase_launch["task_owner_partition"] = {
                key: value for key, value in partition.items() if key != "persistent_ascend"
            }
        else:
            phase_launch["compile_options"] = {"num_stages": 1}
            phase_call["parameters"] = {**call["parameters"], "ascend_num_stages": 1}
        yield (
            {**program, **geometry, "phased_parent": parent, "render_calls": [phase_call]},
            phase_launch,
        )


def _expand_greedy_sample_phases(program, launch):
    if not _is_phased_greedy_sample(program):
        yield program, launch
        return
    if (
        len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or "launch_recipe" in launch
    ):
        raise CodegenError("Phased greedy argmax requires an isolated, barrier-free call.")
    (event,) = program["entry_events"]
    if event["kind"] != "tir.kernel_call" or event.get("barrier_before"):
        raise CodegenError("Phased greedy argmax requires a direct call with stream-ordered phases.")
    (call,) = program["render_calls"]
    parent = program["symbol"]
    owner_ctas = program["tasks_per_owner"]
    capacity = call["local_capacity"]
    call = {**call, "partial_owner_count": owner_ctas}
    if "ascend_greedy_cores" in call["parameters"]:
        waves = -(-capacity // (call["tile"] * owner_ctas))
        partials = {**call, "greedy_phase": "partials", "greedy_waves": waves}
        call["greedy_phase"] = "finalize"
    else:
        chunk = greedy_sample_chunk(capacity, call["tile"], owner_ctas)
        vocab_index = f"(_flagmega_task_index * {chunk} + vocab_offsets)"
        partials = {**call, "local_capacity": chunk, "partial_owner_index": "_flagmega_task_index"}
        for field in ("active", "logits_offset", "logical_index"):
            partials[field] = re.sub(r"\bvocab_offsets\b", vocab_index, call[field])
        partials["active"] = f"({partials['active']}) & ({vocab_index} < {capacity})"
    partial_geometry = {"symbol": f"{parent}_partials", "grid": [owner_ctas, 1, 1], "num_warps": 4}
    yield (
        {
            **program,
            **partial_geometry,
            "phased_parent": parent,
            "single_owner_cta_tasks": True,
            "mesh_context": {**program.get("mesh_context", {}), "single_owner_cta_tasks": True},
            "render_calls": [partials],
            "entry_events": [{**event, "symbol": f"{event['symbol']}__partials"}],
        },
        {**launch, **partial_geometry},
    )
    finalize_geometry = {"grid": [1, 1, 1], "num_warps": 1}
    finalize_launch = {**launch, **finalize_geometry}
    finalize_launch.pop("task_owner_partition")
    yield (
        {
            **program,
            **finalize_geometry,
            "tasks_per_owner": 1,
            "phased_parent": parent,
            "render_calls": [call],
            "entry_events": [{**event, "symbol": f"{event['symbol']}__finalize"}],
        },
        finalize_launch,
    )


def _expand_prefill_cache_update(program, launch):
    calls = program["render_calls"]
    if not any(call.get("prefill_cache_update") for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or "launch_recipe" not in launch):
        raise CodegenError("SM120 prefill cache update requires one isolated task launch.")
    (call,) = calls
    parent = program["symbol"]
    metadata = {"symbol": f"{parent}_metadata", "grid": [1, 1, 1]}
    metadata_launch = {**launch, **metadata}
    del metadata_launch["launch_recipe"]
    yield (
        {**program, **metadata, "phased_parent": parent, "render_calls": [{**call, "cache_metadata_phase": True}]},
        metadata_launch,
    )
    yield program, launch
    if call.get("pooled_ratio"):
        tail = {"symbol": f"{parent}_tail", "grid": [1, 1, 1]}
        tail_launch = {**launch, **tail}
        del tail_launch["launch_recipe"]
        yield (
            {**program, **tail, "phased_parent": parent, "render_calls": [{**call, "cache_tail_phase": True}]},
            tail_launch,
        )


def _expand_qsa_phases(program, launch):
    calls = program["render_calls"]
    if any(call.get("pooled_prefill") or call.get("pooled_decode") for call in calls):
        from flagmega.codegen.triton.renderers.attention.phased_qsa import expand_pooled_qsa_phases

        yield from expand_pooled_qsa_phases(program, launch)
        return
    if not any(call.get("phased_qsa") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or launch["grid"] != [1, 1, 1]
        or launch.get("program_kind") != "ordinary"
    ):
        raise CodegenError("Phased QSA requires one isolated ordinary owner.")
    (call,) = calls
    parent = program["symbol"]
    phases = [("merge", 1)]
    if call["can_rank"]:
        phases.insert(0, ("score", call["score_tasks"]))
        if call.get("ascend_ordered_qsa"):
            phases.append(("order", 1))
    for i, (phase, tasks) in enumerate(phases):
        geometry = {"symbol": parent if i == len(phases) - 1 else f"{parent}_{phase}", "grid": [tasks, 1, 1]}
        yield (
            {**program, **geometry, "phased_parent": parent, "render_calls": [{**call, "qsa_phase": phase}]},
            {**launch, **geometry},
        )


def _expand_whole_head_phases(program, launch):
    if not any(call.get("phased_whole_head") for call in program["render_calls"]):
        yield program, launch
        return
    if (
        len(program["render_calls"]) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or "launch_recipe" in launch
    ):
        raise CodegenError("Phased whole-head GDN requires an isolated, barrier-free call.")
    (call,) = program["render_calls"]
    parent = program["symbol"]
    for phase, tasks, warps in call["phase_launches"]:
        symbol = parent if phase == "core" else f"{parent}_{phase}"
        geometry = dict(symbol=symbol, grid=[tasks, 1, 1], num_warps=warps)
        phase_program = {
            **program,
            **geometry,
            "tasks_per_owner": tasks,
            "phased_parent": parent,
            "render_calls": [{**call, "whole_head_phase": phase}],
        }
        if phase == "core" and "whole_head_core_operands" in call:
            event, = program["entry_events"]
            core = {**event["whole_head_core_operands"], "grid": tasks, "warps": warps,
                    "load_modifier": call["state_load_modifier"], "store_modifier": call["state_store_modifier"],
                    "grouped_value_heads": call["grouped_value_heads"],
                    **{key: call[key] for key in ("key_heads", "value_heads", "key_dim", "value_dim")}}
            phase_program["entry_events"] = [{**event, "whole_head_core": core}]
        phase_options = ascend_launch_options(call.get("phase_options", {}).get(phase, {}))
        phase_launch = {**launch, **geometry, **phase_options}
        if phase != "core":
            phase_program.pop("maxnreg", None)
            phase_launch.pop("maxnreg", None)
            phase_launch.pop("task_owner_partition", None)
        cap = call.get("phase_maxnreg", {}).get(phase)
        if cap is not None:
            phase_program["maxnreg"] = phase_launch["maxnreg"] = cap
        yield phase_program, phase_launch


def _expand_gdn_recurrent_phases(program, launch):
    calls = program["render_calls"]
    if not any(call.get("gdn_split_v") for call in calls):
        yield program, launch
        return
    if (
        len(calls) != 1
        or len(program["entry_events"]) != 1
        or program["device_functions"]
        or program["pipeline_schedule"] is not None
        or launch["requires_grid_wide_sync"]
        or "launch_recipe" in launch
    ):
        raise CodegenError("Split-V GDN requires one isolated, barrier-free recurrent call.")
    (call,) = calls
    (event,) = program["entry_events"]
    partition = launch.get("task_owner_partition")
    heads = call["value_heads"]
    if (
        event["kind"] != "tir.kernel_call"
        or event.get("barrier_before")
        or partition is None
        or partition["tasks_per_owner"] != heads
    ):
        raise CodegenError("Split-V GDN requires independent, complete heads in one data owner.")
    parent = program["symbol"]
    phases = [("update", call["gdn_vector_cores"]), ("finish", heads)]
    if call["gdn_prepare_heads"]:
        phases.insert(0, ("prepare", heads))
    for phase, tasks in phases:
        symbol = parent if phase == "update" else f"{parent}_{phase}"
        geometry = {"symbol": symbol, "grid": [tasks, 1, 1]}
        yield (
            {
                **program,
                **geometry,
                "phased_parent": parent,
                "tasks_per_owner": tasks,
                "render_calls": [{**call, "gdn_phase": phase}],
            },
            {**launch, **geometry, "task_owner_partition": {**partition, "tasks_per_owner": tasks}},
        )


def verify_q8_schedule_export(manifest, module, records):
    """Re-derive the schedule and exact Q8 sources from the final typed IR."""
    from flagmega.codegen.triton.renderer import RENDERER_VERSION
    from flagmega.codegen.triton.tir_package import describe_tir_package, prepare_tir_package, render_tir_package

    codegen = manifest["codegen"]
    schedule = plain_package_value(module.metadata.get("q8_schedule"))
    if (
        schedule is None
        or schedule != manifest.get("metadata", {}).get("q8_schedule")
        or schedule != codegen.get("q8_schedule")
        or codegen.get("renderer") != RENDERER_VERSION
    ):
        raise ArtifactError("Artifact Q8_0 schedule does not match its final IR or renderer.")
    try:
        descriptor = describe_tir_package(module, specialize_readonly_layout=True)
    except (CodegenError, IRVerificationError) as error:
        raise ArtifactError(f"Cannot rederive the exported Q8_0 schedule. {error}") from error
    if descriptor.get("q8_schedule") != schedule or plain_package_value(descriptor.get("kernels")) != codegen.get(
        "kernels"
    ):
        raise ArtifactError("Artifact Q8_0 launch geometry differs from its final IR.")
    launches = {}
    for launch in descriptor["kernels"]:
        launches.setdefault(launch.get("entry_symbol", launch["symbol"]), []).append(launch)
    sources = {record["symbol"]: record for record in records}
    programs = [
        program
        for program in descriptor["programs"]
        if any(
            call.get("weight_encoding") == "Q8_0" and call["family"] == "block_fp8" for call in program["render_calls"]
        )
    ]
    prepared = prepare_tir_package({**descriptor, "programs": programs}, RENDERER_VERSION)
    for program in prepared["programs"]:
        symbol = program["symbol"]
        invocations = launches[symbol]
        context = {**prepared, "programs": (program,), "kernels": invocations, "source_invocations": tuple(invocations)}
        source = render_tir_package(context, RENDERER_VERSION).encode("utf-8")
        record = sources.get(symbol)
        if record is not None and hashlib.sha256(source).hexdigest() == record["source_sha256"]:
            continue
        message = f"Artifact Q8_0 source differs from the resolved schedule for {symbol}."
        raise ArtifactError(message)


def _same_program_contract(actual, expected):
    if isinstance(expected, dict):
        return (
            isinstance(actual, Mapping)
            and actual.keys() == expected.keys()
            and all(_same_program_contract(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(_same_program_contract(left, right) for left, right in zip(actual, expected, strict=True))
        )
    return type(actual) is type(expected) and actual == expected


def verified_option_programs(codegen, kernels, module):
    """Reload options by rebuilding the authoritative typed package, losslessly."""
    from flagmega.abi.programs.contracts import verify_source_program_literals
    from flagmega.codegen.triton.tir_package import describe_tir_package

    expected = describe_tir_package(module)
    raw = codegen.get("kernels")
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != len(kernels)
        or expected.get("kernel_program_schema") != codegen.get("kernel_program_schema")
        or not _same_program_contract(raw, plain_package_value(expected.get("kernels")))
    ):
        raise ArtifactError("Program options/resources differ from the rebuilt typed package.")
    verify_source_program_literals(codegen, raw, kernels)
    return tuple(
        {**spec, "grid": tuple(spec["grid"]), "dynamic_argument_indices": tuple(spec["dynamic_argument_indices"])}
        for spec in raw
    )
