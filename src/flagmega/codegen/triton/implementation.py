# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-injected implementation catalog for generic Triton candidates."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import prod
from types import MappingProxyType

from flagmega.abi.platforms.ascend.geometry import (
    ASCEND_BYTE_EMBEDDING_TILE as ASCEND_BYTE_EMBEDDING_TILE,
)
from flagmega.abi.platforms.ascend.geometry import (
    ASCEND_GDN_CORE_ROWS_PER_LINE as ASCEND_GDN_CORE_ROWS_PER_LINE,
)
from flagmega.abi.platforms.ascend.geometry import (
    ascend_gdn_v_split_geometry as ascend_gdn_v_split_geometry,
)
from flagmega.abi.platforms.ascend.geometry import (
    ascend_inline_f16_projection_geometry as ascend_inline_f16_projection_geometry,
)
from flagmega.abi.platforms.ascend.geometry import (
    ascend_npu_options as ascend_npu_options,
)
from flagmega.abi.platforms.ascend.geometry import (
    ascend_small_block_tile_n as ascend_small_block_tile_n,
)
from flagmega.abi.platforms.ascend.geometry import (
    ascend_split_k_vocab_geometry as ascend_split_k_vocab_geometry,
)
from flagmega.abi.platforms.ascend.geometry import (
    ascend_wide_proj_geometry as ascend_wide_proj_geometry,
)
from flagmega.errors import CodegenError
from flagmega.ir import DType, VectorType, logical_type
from flagmega.ir.tir.kernels.microkernel_selection import TIRMicroKernelSelection
from flagmega.ir.tir.memory.shared_workspace_descriptor import TIRSharedWorkspaceDescriptor
from flagmega.ir.tir.pipeline.transfer_pipeline_contract import TIRTransferPipelineContract


@dataclass(frozen=True)
class TaskProgramCut:
    task_count: int
    num_warps: int
    symbol_kind: str
    default_maxnreg: int | None
    requires_grid_wide_sync: bool


@dataclass(frozen=True)
class TritonImplementation:
    """One target-owned implementation of a semantic TIR kernel family.

    ``contract`` describes the semantic situations in which a generic
    candidate provider may use the implementation. ``parameters`` and
    ``requires`` describe the concrete implementation and machine features.
    Providers therefore do not need to know target-specific candidate ids,
    tile suffixes, or resource geometry.
    """

    id: str
    family: str
    variant: str
    parameters: Mapping[str, object] = field(default_factory=dict)
    contract: Mapping[str, object] = field(default_factory=dict)
    requires: Sequence[str] = field(default_factory=tuple)
    facts: Mapping[str, object] = field(default_factory=dict)
    shared_workspaces: Sequence[TIRSharedWorkspaceDescriptor] = field(default_factory=tuple)
    transfer_pipeline: TIRTransferPipelineContract | None = None

    def supports_projection_dtypes(self, source, weights, outputs) -> bool:
        def element_dtype(value):
            dtype = logical_type(value).dtype
            return (dtype.elem_type if isinstance(dtype, VectorType) else dtype).value

        for role, types in (("input", (source,)), ("weight", weights), ("output", outputs)):
            required = self.contract.get(f"required_{role}_dtype")
            supported = self.contract.get(f"supported_{role}_dtypes")
            for dtype in map(element_dtype, types):
                if (required is not None and dtype != required) or (supported is not None and dtype not in supported):
                    return False
        return True

    def __post_init__(self) -> None:
        if not self.id or not self.family or not self.variant:
            raise CodegenError("A Triton implementation requires non-empty id, family, and variant.")
        parameters = MappingProxyType(dict(self.parameters))
        contract = MappingProxyType(dict(self.contract))
        requires = tuple(str(value) for value in self.requires)
        facts = MappingProxyType(dict(self.facts))
        shared_workspaces = tuple(self.shared_workspaces)
        if len(set(requires)) != len(requires) or any(not value for value in requires):
            raise CodegenError(f"Triton implementation {self.id!r} requirements must be non-empty and unique.")
        overlap = set(parameters) & {"family", "variant"}
        if overlap:
            raise CodegenError(f"Triton implementation {self.id!r} parameters contain reserved keys {overlap}.")
        if "requires" in facts:
            raise CodegenError(f"Triton implementation {self.id!r} must use requires, not a facts entry.")
        _plain(parameters)
        _plain(contract)
        _plain(requires)
        _plain(facts)
        if any(not isinstance(value, TIRSharedWorkspaceDescriptor) for value in shared_workspaces):
            raise CodegenError(f"Triton implementation {self.id!r} shared workspaces must be typed descriptors.")
        if self.transfer_pipeline is not None and not isinstance(self.transfer_pipeline, TIRTransferPipelineContract):
            raise CodegenError(f"Triton implementation {self.id!r} transfer pipeline must be typed.")
        try:
            TIRMicroKernelSelection(
                self.id,
                self.family,
                self.variant,
                parameters,
                facts,
                requires,
                shared_workspaces,
                self.transfer_pipeline,
            )
        except Exception as error:
            raise CodegenError(
                f"Triton implementation {self.id!r} has an invalid target resource contract: {error}"
            ) from error
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "contract", contract)
        object.__setattr__(self, "requires", requires)
        object.__setattr__(self, "facts", facts)
        object.__setattr__(self, "shared_workspaces", shared_workspaces)

    def prefill_task_work(self, node, module):
        """Return independent work for a supported single-sequence prefill ABI."""
        if self.contract.get("prefill_op") != node.op:
            return None
        from flagmega.ir.types.distributed_inference import tensor_of

        gdn = self.family in ("gdn_convolution", "gdn_recurrent")
        first = module.node_map[node.inputs[int(self.family == "gdn_recurrent")]].type
        tokens = tensor_of(first).shape[0]
        if tokens.minimum is None or tokens.minimum < 2 or tokens.maximum is None or tokens.maximum > 8192:
            return None
        if gdn:
            from flagmega.codegen.triton.candidates.recurrent.gdn import gdn_prefill_work
            return gdn_prefill_work(node, module)
        from flagmega.codegen.triton.candidates.attention.attention_primitives import attention_prefill_work
        return attention_prefill_work(node, module, corex=self.variant == "bi_v150_prefill")

    def matches_whole_head_domain(self, node, module) -> bool:
        if self.facts.get("whole_head_cta") is not True:
            return False
        if self.family == "dsa_paged_attention" and node.op in (
            "nn.dsa_paged_attention",
            "nn.dsa_paged_attention_gated",
        ):
            from flagmega.codegen.triton.catalogs.attention.dsa_paged_attention import dsa_decode_extents

            return dsa_decode_extents(node.attrs, tuple(module.node_map[arg].type for arg in node.inputs)) is not None
        if self.family == "rms_norm_rope" and node.op == "nn.rms_norm_rope":
            from flagmega.ir.ops.nn.attention.rms_norm_rope import scalar_tensor

            shape = scalar_tensor(node.type).shape
            return shape[0].value == 1 and all(dim.is_fixed for dim in shape)
        if node.op != "nn.gdn_recurrent_core":
            return False
        if self.facts.get("packed_head_projection") is True:
            from flagmega.codegen.triton.catalogs.recurrent.gdn import matches_sm90_direct_kernel

            return matches_sm90_direct_kernel(node, module, self)
        from flagmega.codegen.triton.candidates.recurrent.gdn_head_cta import matches_task_domain

        return matches_task_domain(node, module)

    def plan_task_launch(
        self,
        *,
        semantic_attrs,
        resolved_parameters,
        result_type,
        input_types,
        capability,
        topology,
        requested_warps=None,
        q8_vectorized=False,
        workspaces=(),
    ) -> TaskProgramCut | None:
        """Resolve a selected implementation's independent program geometry."""
        params = {**self.parameters, **resolved_parameters}
        cap = self.facts.get("default_maxnreg")
        if self.facts.get("internal_grid_barriers") or "grid_sync" in self.requires:
            return None
        if self.family == "sm90_pdl_gemv":
            from flagmega.codegen.triton.catalogs.matmul.platforms.nvidia.sm90.pdl_gemv import (
                plan_sm90_pdl_gemv_task_launch,
            )

            return plan_sm90_pdl_gemv_task_launch(
                self,
                semantic_attrs=semantic_attrs,
                resolved_parameters=resolved_parameters,
                result_type=result_type,
                input_types=input_types,
                capability=capability,
                topology=topology,
                requested_warps=requested_warps,
                workspaces=workspaces,
            )
        request = _TaskLaunchRequest(
            semantic_attrs,
            resolved_parameters,
            result_type,
            input_types,
            capability,
            topology,
            requested_warps,
            q8_vectorized,
            workspaces,
            params,
        )
        for matches, plan in _TASK_LAUNCH_PLANNERS.values():
            if matches(self, request):
                launch = plan(self, request)
                break
        else:
            return None
        if launch is None:
            return None
        geometry, kind = launch
        if geometry is None or geometry[0] < 1 or requested_warps not in (None, geometry[1]):
            return None
        if capability is not None and geometry[1] * capability.warp_size > capability.max_threads_per_block:
            return None
        if "maxnreg" not in getattr(capability, "supported_program_compile_options", ()):
            cap = None
        return TaskProgramCut(*geometry, kind, cap, False)


@dataclass(frozen=True)
class _TaskLaunchRequest:
    semantic_attrs: Mapping
    resolved_parameters: Mapping
    result_type: object
    input_types: tuple
    capability: object
    topology: object
    requested_warps: int | None
    q8_vectorized: bool
    workspaces: tuple
    params: Mapping


def _plan_sm120_projection(self, request):
    semantic_attrs = request.semantic_attrs
    input_types = request.input_types
    params = request.params

    from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection import task_geometry

    tasks, _ = task_geometry(self.family, {**params, **semantic_attrs}, input_types)
    if tasks <= 1:
        return None
    geometry, kind = (tasks, params["num_warps"]), "tensor"
    return geometry, kind


def _plan_compact_tensor(self, request):
    result_type = request.result_type
    params = request.params

    from flagmega.codegen.triton.families.static_tensor import FUSED_TENSOR_FAMILIES, plan_task_geometry

    geometry = plan_task_geometry(self.family, result_type, params["num_warps"], parameters=params)
    if geometry[0] <= 1 and self.family not in FUSED_TENSOR_FAMILIES:
        return None
    kind = "tensor"
    return geometry, kind


def _plan_fixed_tensor(self, request):
    result_type = request.result_type
    params = request.params

    from flagmega.codegen.triton.families.fixed_tensor_tiles import fixed_tensor_tile_count

    tasks = fixed_tensor_tile_count(result_type, params["fixed_tensor_tile"], params.get("vector_schedule"))
    if tasks <= 1:
        return None
    geometry, kind = (tasks, 4), "tensor"
    return geometry, kind


def _plan_amd_block_fp8_wmma(self, request):
    from flagmega.ir import DistributedType, TensorType, VectorType, local_tensor_type

    result_type = request.result_type
    params = request.params
    result = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if not isinstance(result, TensorType) or result.rank != 2 or any(not dim.is_fixed for dim in result.shape):
        return None
    rows, width = (dim.fixed_value for dim in result.shape)
    if isinstance(result.dtype, VectorType):
        width *= prod(result.dtype.lanes)
    tiles = -(-rows // params["tile_m"]) * -(-width // params["tile_n"])
    return (tiles, params["compute_num_warps"]), "wmma_tiles"


def _plan_amd_routed_wmma(self, request):
    from flagmega.ir import DistributedType, local_tensor_type
    from flagmega.ir.ops.nn.moe.group_routes import group_layout

    params = request.params
    bank = request.input_types[2]
    bank = local_tensor_type(bank) if isinstance(bank, DistributedType) else bank
    experts, rows = bank.shape[0].fixed_value, bank.shape[1].fixed_value
    result_type = request.result_type
    value = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    tiles = group_layout(value.shape[0].fixed_value, experts, request.semantic_attrs["group_rows"])[3]
    tasks = tiles * (rows // params["tile_n"] if self.family == "routed_bank_gate_up" else params["column_splits"])
    return (tasks, params["compute_num_warps"]), "wmma_tiles"


def _plan_dsa_prefill_rows(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    params = request.params
    query = request.input_types[0]
    query = local_tensor_type(query) if isinstance(query, DistributedType) else query
    state = request.input_types[2]
    cache = (
        next(value for _, value in state.fields)
        if hasattr(state, "fields") and not hasattr(state, "shape")
        else state
    )
    cache = local_tensor_type(cache) if isinstance(cache, DistributedType) else cache
    tasks = query.shape[0].fixed_value * cache.shape[-2].fixed_value
    return (-(-tasks // params["rows_per_cta"]), params["compute_num_warps"]), "tensor"


def _plan_amd_split_wmma(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    params = request.params
    result_type = request.result_type
    result = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    rows, width = (dim.fixed_value for dim in result.shape)
    return (-(-rows // params["tile_m"]) * (width // params["tile_n"]), params["compute_num_warps"]), "wmma_tiles"


def _plan_hc_inject_norm_rows(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    inverse = request.result_type.fields[-1]
    inverse = local_tensor_type(inverse) if isinstance(inverse, DistributedType) else inverse
    return (prod(dim.fixed_value for dim in inverse.shape), request.params["compute_num_warps"]), "rows"


def _plan_hyper_inject_routed_rows(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    streams = request.input_types[0]
    streams = local_tensor_type(streams) if isinstance(streams, DistributedType) else streams
    return (streams.shape[0].fixed_value, request.params["compute_num_warps"]), "rows"


def _plan_token_rows(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    first = request.input_types[0]
    rows = local_tensor_type(first) if isinstance(first, DistributedType) else first
    return (rows.shape[0].fixed_value // request.params["tokens_per_cta"], request.params["compute_num_warps"]), "rows"


def _plan_gdn_prefill_tiles(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    params = request.params
    value = request.input_types[0]
    value = local_tensor_type(value) if isinstance(value, DistributedType) else value
    rows, channels = (dim.fixed_value for dim in value.shape)
    tasks = -(-rows // params["tile_tokens"]) * (channels // params["tile_channels"])
    return (tasks // params["warps_per_cta"], params["warps_per_cta"]), "tensor"


def _plan_gdn_whole_head(self, request):
    semantic_attrs = request.semantic_attrs
    params = request.params

    tasks = self.facts.get("tasks_per_owner", semantic_attrs.get("num_value_heads"))
    if self.facts.get("packed_head_projection"):
        tasks *= semantic_attrs["value_head_dim"] // params["tile_state"][1]
    if not tasks:
        return None
    geometry = tasks, params["num_warps"]
    kind = "recurrent"
    return geometry, kind


def _plan_dense_warp_gemv(self, request):
    from flagmega.ir import DistributedType, TensorType, local_tensor_type

    result_type = request.result_type
    params = request.params
    kind = "gemv"

    value = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if not isinstance(value, TensorType) or not value.shape[-1].is_fixed:
        return None
    geometry = value.shape[-1].fixed_value // params["tile_n"], params["compute_num_warps"]
    if self.contract.get("architecture") == "c220":
        kind = "ascend_rows"
    return geometry, kind


def _plan_greedy_sample(self, request):
    from flagmega.ir import DistributedType, TensorType, local_tensor_type

    input_types = request.input_types
    capability = request.capability
    topology = request.topology
    workspaces = request.workspaces
    params = request.params

    from flagmega.codegen.triton.programs.kernel_programs import greedy_sample_phase_geometry

    (logits,) = input_types
    logits = local_tensor_type(logits) if isinstance(logits, DistributedType) else logits
    if not isinstance(logits, TensorType) or logits.rank != 2 or not all(dim.is_fixed for dim in logits.shape):
        return None
    batch, vocab_size = (dim.fixed_value for dim in logits.shape)
    scratch = {workspace.name: workspace.type.shape for workspace in workspaces}
    shape = scratch.get("partial_max", ())
    if (
        len(shape) != 2
        or scratch.get("partial_index") != shape
        or not all(dim.is_fixed for dim in shape)
        or shape[0].fixed_value != batch
    ):
        return None
    if "ascend_greedy_cores" in params:
        from flagmega.codegen.triton.programs.kernel_programs import greedy_sample_strided_workers

        cores = getattr(capability, "vector_core_num", None) or getattr(topology, "sm_count", None)
        if cores != params["ascend_greedy_cores"]:
            return None
        workers = greedy_sample_strided_workers(vocab_size, params["vocab_tile"], cores)
        if workers <= 1 or workers != shape[1].fixed_value:
            return None
        geometry, kind = (workers, 4), "ascend_greedy_sample"
    else:
        if getattr(capability, "arch", None) == "c220":
            return None
        phased = greedy_sample_phase_geometry(
            vocab_size,
            params["vocab_tile"],
            shape[1].fixed_value,
            getattr(topology, "sm_count", None),
        )
        if phased is None:
            return None
        owner_ctas, _, partials_warps, _ = phased
        geometry, kind = (owner_ctas, partials_warps), "greedy_sample"
    return geometry, kind


def _plan_rms_norm_rope(self, request):
    result_type = request.result_type
    params = request.params

    from flagmega.ir.ops.nn.attention.rms_norm_rope import scalar_tensor

    shape = scalar_tensor(result_type).shape
    if shape[0].value != 1 or not shape[1].is_fixed:
        return None
    heads = shape[1].fixed_value
    geometry, kind = (min(heads, params.get("vector_cores", heads)), params["num_warps"]), "rms_norm_rope"
    return geometry, kind


def _plan_dsa_split_kv(self, request):
    semantic_attrs = request.semantic_attrs
    input_types = request.input_types
    topology = request.topology
    params = request.params

    from flagmega.codegen.triton.catalogs.attention.dsa_paged_attention import dsa_decode_geometry

    split = dsa_decode_geometry(semantic_attrs, input_types, params, topology)
    if split is None:
        return None
    geometry, kind = (split.combine_grid, params["num_warps"]), "gqa_split_kv"
    return geometry, kind


def _plan_fp32_router_logits(self, request):
    from flagmega.ir import DistributedType, TensorType, local_tensor_type

    result_type = request.result_type
    params = request.params

    result = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if not isinstance(result, TensorType) or result.rank != 2 or not result.shape[1].is_fixed:
        return None
    experts = result.shape[1].fixed_value
    weights = logical_type(request.input_types[1])
    rows_per_cta = (
        4 if weights.dtype == DType.BFLOAT16 and experts >= 128 and experts % 4 == 0
        and weights.shape[-1].fixed_value % 256 == 0 and params["tile_k"] == 256 else 1
    )
    geometry = experts // rows_per_cta, params["num_warps"]
    kind = "router_logits"
    return geometry, kind


def _plan_weight_only_gemv(self, request):
    from flagmega.ir import DistributedType, TensorType, local_tensor_type

    params = request.params
    result_type = request.result_type
    input_types = request.input_types
    semantic_attrs = request.semantic_attrs

    from flagmega.codegen.triton.programs.kernel_programs import (
        int8_gemv_task_geometry,
        nvfp4_gemv_task_geometry,
    )

    result = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if (not isinstance(result, TensorType) or result.rank != 2
            or any(not dim.is_fixed for dim in result.shape)):
        return None
    rows, width = (dim.fixed_value for dim in result.shape)
    width *= prod(semantic_attrs.get("output_lanes", ()))
    value = input_types[0]
    value = local_tensor_type(value) if isinstance(value, DistributedType) else value
    if not isinstance(value, TensorType) or value.rank != 2 or not value.shape[-1].is_fixed:
        return None
    owners = (result_type.placement.physical_level_size("b")
              if isinstance(result_type, DistributedType) else 1)
    if params.get("nvfp4_gemv"):
        geometry = nvfp4_gemv_task_geometry(rows, width, value.shape[-1].fixed_value)
        kind = "nvfp4_gemv"
    else:
        geometry = int8_gemv_task_geometry(
            rows, width, value.shape[-1].fixed_value, owners,
            shape_tuning=params.get("int8_shape_tuning", False),
            reuse_rows=params.get("int8_reuse_rows", False),
            block_k=semantic_attrs.get("weight_block_k", 128),
        )
        kind = "int8_gemv" if width < 32768 else "gemv"
    return geometry, kind


def _plan_ascend_hyper_inject(self, request):
    input_types = request.input_types
    capability = request.capability
    params = request.params

    from flagmega.codegen.triton.renderers.residual.hyper_inject import (
        ascend_hyper_inject_tiles,
        resolve_ascend_hyper_inject_cores,
    )

    cores = resolve_ascend_hyper_inject_cores(params, capability.vector_core_num)
    tasks = min(ascend_hyper_inject_tiles(input_types, params["elements_per_program"], cores), cores)
    if tasks < 2:
        return None
    geometry, kind = (tasks, 4), "ascend_rows"
    return geometry, kind


def _plan_ascend_tensor(self, request):
    from flagmega.ir import DistributedType, TensorType, VectorType, local_tensor_type

    result_type = request.result_type
    input_types = request.input_types
    capability = request.capability
    params = request.params

    from flagmega.abi.package.vectorization import elementwise_work_size

    tensors = input_types if self.family == "concat" else (result_type,)
    tensors = tuple(local_tensor_type(value) if isinstance(value, DistributedType) else value for value in tensors)
    if any(not isinstance(value, TensorType) or any(not dim.is_fixed for dim in value.shape) for value in tensors):
        return None
    if self.family == "elementwise":
        schedule = params["vector_schedule"]
        tile = schedule["physical"]["elements_per_program"]
        elements = (elementwise_work_size(tensors[0], schedule["contract"]),)
    else:
        tile = params["elements_per_program"]
        elements = tuple(
            prod(dim.fixed_value for dim in value.shape)
            * (value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1)
            for value in tensors
        )
    if tile <= 0 or sum(elements) < 2 * tile:
        return None
    total_tiles = sum(-(-size // tile) for size in elements)
    tasks = min(total_tiles, capability.vector_core_num)
    if tasks < 2:
        return None
    geometry, kind = (tasks, 4), "ascend_rows"
    return geometry, kind


def _plan_ascend_quantized(self, request):
    from flagmega.ir import DistributedType, TensorType, TupleType, VectorType, local_tensor_type

    result_type = request.result_type
    capability = request.capability
    params = request.params

    interleaved = self.family == "interleaved_projection"
    sparse = self.family.startswith("sparse_experts_")
    if interleaved and not isinstance(result_type, TupleType):
        return None
    result = result_type.fields[0] if interleaved else result_type
    result = local_tensor_type(result) if isinstance(result, DistributedType) else result
    if not isinstance(result, TensorType) or any(not d.is_fixed for d in result.shape):
        return None
    width = result.shape[-1].fixed_value
    if isinstance(result.dtype, VectorType):
        width *= prod(result.dtype.lanes)
    if interleaved:
        width *= result.shape[-2].fixed_value * 2
    elif self.family == "gated_block_fp8":
        width //= 4
    tile = params["block_n" if sparse else "tile_n"]
    if self.family == "block_fp8" and params.get("wide_schedule") == "proj":
        _, tasks = ascend_wide_proj_geometry(width, params, capability.vector_core_num)
    else:
        if width <= tile:
            return None
        tasks = -(-width // tile)
    geometry, kind = (tasks, 4), "ascend_rows"
    return geometry, kind


def _plan_ascend_gdn_convolution(self, request):
    from flagmega.ir import DistributedType, TensorType, TupleType, local_tensor_type

    result_type = request.result_type
    capability = request.capability
    topology = request.topology
    params = request.params

    if not isinstance(result_type, TupleType):
        return None
    result = result_type.fields[0]
    result = local_tensor_type(result) if isinstance(result, DistributedType) else result
    if not isinstance(result, TensorType) or result.rank != 2 or not all(d.is_fixed for d in result.shape):
        return None
    width, tile = result.shape[1].fixed_value, params["tile_channels"]
    num_tiles = -(-width // tile)
    if num_tiles <= 1:
        return None
    cores = getattr(capability, "vector_core_num", None) or (2 * getattr(topology, "sm_count", 24))
    geometry, kind = (min(cores, num_tiles), 4), "ascend_rows"
    return geometry, kind


def _plan_ascend_recurrent_or_embedding(self, request):
    from flagmega.ir import DistributedType, DType, TensorType, TupleType, local_tensor_type

    semantic_attrs = request.semantic_attrs
    result_type = request.result_type
    capability = request.capability
    params = request.params

    recurrent = self.family == "gdn_recurrent"
    if recurrent and not isinstance(result_type, TupleType):
        return None
    result = result_type.fields[0] if recurrent else result_type
    result = local_tensor_type(result) if isinstance(result, DistributedType) else result
    if not isinstance(result, TensorType) or result.rank != 2 or any(not d.is_fixed for d in result.shape):
        return None
    rows, width = (d.fixed_value for d in result.shape)
    if recurrent:
        heads = semantic_attrs["num_value_heads"]
        head_dim = semantic_attrs["value_head_dim"]
        if params.get("gdn_split_v") and params["gdn_vector_cores"] != capability.vector_core_num:
            raise CodegenError("Ascend split-V GDN must use the selected topology's vector cores.")
        if (
            self.variant not in ("persistent", "contiguous")
            or heads <= 1
            or width != heads * head_dim
            or self.variant == "persistent"
            and head_dim % params["tile_state"][1]
        ):
            return None
        geometry = heads, 4
    elif rows > 1 and semantic_attrs.get("weight_encoding") in ("Q4_0", "Q8_0"):
        geometry = rows, 4
    elif (
        rows == 1
        and result.dtype == DType.UINT8
        and width > ASCEND_BYTE_EMBEDDING_TILE
        and semantic_attrs.get("weight_encoding") is None
        and not semantic_attrs.get("post_ops")
    ):
        geometry = -(-width // ASCEND_BYTE_EMBEDDING_TILE), 4
    else:
        return None
    kind = "ascend_rows"
    return geometry, kind


def _plan_native_quantized_gemv(self, request):
    from flagmega.codegen.triton.programs.kernel_programs import native_gemv_task_geometry, q8_k256_tile
    from flagmega.ir import DistributedType, DType, TensorType, TupleType, VectorType, local_tensor_type

    semantic_attrs = request.semantic_attrs
    result_type = request.result_type
    input_types = request.input_types
    requested_warps = request.requested_warps
    q8_vectorized = request.q8_vectorized
    params = request.params
    kind = "gemv"

    attrs = semantic_attrs
    interleaved = self.family == "interleaved_projection"
    if interleaved and (not params.get("iq4_xs_dp4a") or not isinstance(result_type, TupleType)):
        return None
    result = result_type.fields[0] if interleaved else result_type
    result = local_tensor_type(result) if isinstance(result, DistributedType) else result
    if (
        not isinstance(result, TensorType)
        or result.rank != (3 if interleaved else 2)
        or any(not dim.is_fixed for dim in result.shape)
    ):
        return None
    rows, *features = (dim.fixed_value for dim in result.shape)
    lanes = attrs.get("output_lanes", ((), ()) if interleaved else ())
    width = prod(features) * prod(lanes[0] if interleaved else lanes)
    if interleaved:
        width *= 2
    if self.family == "gated_block_fp8":
        width //= 4
    encoding = attrs.get("weight_encoding")
    k = None
    if encoding == "Q8_0" and q8_vectorized and input_types:
        value = input_types[0]
        value = local_tensor_type(value) if isinstance(value, DistributedType) else value
        output_dtype = result.dtype.elem_type if isinstance(result.dtype, VectorType) else result.dtype
        if (
            isinstance(value, TensorType)
            and value.rank == 2
            and all(d.is_fixed for d in value.shape)
            and value.shape[0].fixed_value == 1
            and value.dtype in (DType.BFLOAT16, DType.FLOAT32)
            and output_dtype in (DType.BFLOAT16, DType.FLOAT32)
        ):
            k = value.shape[1].fixed_value
        if q8_k256_tile(width, k) is None:
            return None
    elif encoding not in ("Q6_K", "Q5_K", "IQ4_XS", "Q4_K", "Q4_0X8"):
        return None
    prepared = params.get("prequantize_q8_1")
    amd_dp4a = params.get("amd_q4_k_dp4a") or params.get("amd_q6_k_dp4a")
    geometry = native_gemv_task_geometry(
        encoding,
        rows,
        width,
        params["tile_n"],
        q8_k=k,
        q5_tile=params.get("dp4a_tile_n"),
        q5_warps=params.get("dp4a_warps"),
        iq4_tile=params.get("dp4a_tile_n") if params.get("iq4_xs_dp4a") else None,
        iq4_warps=params.get("dp4a_warps") if params.get("iq4_xs_dp4a") else None,
        iq4_gated=self.family == "gated_block_fp8",
        iq4_scheduled=bool(params.get("iq4_schedule")),
        prepared_warps=(requested_warps or 4) if prepared else None,
        amd_tile=params.get("dp4a_tile_n") if amd_dp4a else None,
    )
    if prepared:
        kind = "prepared_gemv"
    return geometry, kind


_TASK_LAUNCH_PLANNERS = {
    "sm120_projection": (
        lambda self, request: self.facts.get("sm120_projection") is True,
        _plan_sm120_projection,
    ),
    "compact_tensor": (
        lambda self, request: self.facts.get("compact_tensor_tasks") is True,
        _plan_compact_tensor,
    ),
    "amd_block_fp8_wmma": (
        lambda self, request: self.family == "block_fp8" and bool(request.params.get("amd_q4_0x8_wmma")),
        _plan_amd_block_fp8_wmma,
    ),
    "fixed_tensor": (
        lambda self, request: self.family in {"elementwise", "slice"} and "fixed_tensor_tile" in request.params,
        _plan_fixed_tensor,
    ),
    "amd_routed_wmma": (
        lambda self, request: self.family in ("routed_bank_gate_up", "routed_bank_down")
        and bool(request.params.get("q4_wmma")),
        _plan_amd_routed_wmma,
    ),
    "dsa_prefill_rows": (
        lambda self, request: self.family == "dsa_paged_attention" and self.variant == "prefill_rows",
        _plan_dsa_prefill_rows,
    ),
    "amd_split_wmma": (
        lambda self, request: (self.family, self.variant) in (
            ("dense_matmul", "split_wmma"), ("hc_pre_collapse", "q4_wmma"),
        ),
        _plan_amd_split_wmma,
    ),
    "hc_inject_norm_rows": (
        lambda self, request: self.family == "hc_pre_norm" and self.variant == "inject_norm_rows",
        _plan_hc_inject_norm_rows,
    ),
    "hyper_inject_routed_rows": (
        lambda self, request: self.family == "hyper_inject" and self.variant == "routed_rows",
        _plan_hyper_inject_routed_rows,
    ),
    "group_routes": (
        lambda self, request: self.variant == "group_routes",
        lambda self, request: ((1, request.params["compute_num_warps"]), "rows"),
    ),
    "token_rows": (
        lambda self, request: self.variant in ("query_norm_rope", "gated_attention", "gate_dot"),
        _plan_token_rows,
    ),
    "gdn_prefill_tiles": (
        lambda self, request: self.family == "gdn_convolution" and self.variant == "prefill_tiles",
        _plan_gdn_prefill_tiles,
    ),
    "gdn_sequence_head": (
        lambda self, request: self.family == "gdn_recurrent" and self.facts.get("sequence_head_cta") is True,
        lambda self, request: (
            (int(request.semantic_attrs["num_value_heads"]), request.params["num_warps"]),
            "recurrent",
        ),
    ),
    "gdn_whole_head": (
        lambda self, request: self.family == "gdn_recurrent" and self.facts.get("whole_head_cta") is True,
        _plan_gdn_whole_head,
    ),
    "dense_warp_gemv": (
        lambda self, request: self.variant == "warp_gemv" and self.family == "dense_matmul",
        _plan_dense_warp_gemv,
    ),
    "phased_qsa": (
        lambda self, request: self.family == "qsa_indexer" and self.facts.get("phased_qsa"),
        lambda self, request: ((1, request.params["compute_num_warps"]), "qsa"),
    ),
    "greedy_sample": (
        lambda self, request: (
            self.family == "greedy_sample"
            and self.variant == "distributed_argmax"
            and request.params.get("single_owner")
        ),
        _plan_greedy_sample,
    ),
    "residual_inject": (
        lambda self, request: self.family == "gated_residual_inject",
        lambda self, request: ((request.params["inject_ctas"], request.params["compute_num_warps"]), "inject"),
    ),
    "rms_norm_rope": (
        lambda self, request: self.family == "rms_norm_rope",
        _plan_rms_norm_rope,
    ),
    "dsa_split_kv": (
        lambda self, request: self.family == "dsa_paged_attention" and self.variant == "gqa_split_kv",
        _plan_dsa_split_kv,
    ),
    "weight_only_gemv": (
        lambda self, request: self.family == "block_fp8"
        and (request.params.get("int8_chunk_k") or request.params.get("nvfp4_gemv")),
        _plan_weight_only_gemv,
    ),
    "fp32_router_logits": (
        lambda self, request: self.family == "fp32_router_logits" and self.variant == "row_k256_v1",
        _plan_fp32_router_logits,
    ),
    "q6_k_prepare": (
        lambda self, request: self.family == "q6_k_q8_1_prepare",
        lambda self, request: ((request.semantic_attrs["k"] // 128, request.params["num_warps"]), "q8_prepare"),
    ),
    "ascend_hyper_inject": (
        lambda self, request: self.family == "hyper_inject" and self.variant == "ascend_tiles",
        _plan_ascend_hyper_inject,
    ),
    "ascend_tensor": (
        lambda self, request: (
            getattr(request.capability, "package_profile", None) == "ascend-c220"
            and self.family in ("elementwise", "concat", "broadcast_to", "slice")
            and ("task_mapping" not in request.resolved_parameters)
        ),
        _plan_ascend_tensor,
    ),
    "ascend_quantized": (
        lambda self, request: (
            self.variant == "simt"
            and getattr(request.capability, "package_profile", None) == "ascend-c220"
            and (request.semantic_attrs.get("weight_encoding") in ("Q4_0", "Q8_0"))
            and (
                self.family
                in (
                    "block_fp8",
                    "gated_block_fp8",
                    "interleaved_projection",
                    "sparse_experts_gate_up",
                    "sparse_experts_down",
                )
            )
        ),
        _plan_ascend_quantized,
    ),
    "ascend_gdn_convolution": (
        lambda self, request: (
            self.family == "gdn_convolution"
            and self.variant == "contiguous"
            and (getattr(request.capability, "package_profile", None) == "ascend-c220")
        ),
        _plan_ascend_gdn_convolution,
    ),
    "ascend_recurrent_or_embedding": (
        lambda self, request: (
            self.family in ("gdn_recurrent", "embedding")
            and getattr(request.capability, "package_profile", None) == "ascend-c220"
        ),
        _plan_ascend_recurrent_or_embedding,
    ),
    "native_quantized_gemv": (
        lambda self, request: (
            self.variant == "simt" and self.family in ("block_fp8", "gated_block_fp8", "interleaved_projection")
        ),
        _plan_native_quantized_gemv,
    ),
}


@dataclass(frozen=True)
class TritonImplementationModel:
    """Concrete implementations separated from semantic candidate providers.

    This is the Python equivalent of nncase's target-owned
    ``ITIRMicroKernelSelector`` catalog boundary. Generic providers enumerate
    implementations by family and semantic contract; the target owns concrete
    ids, template variants, tile/pipeline geometry, requirements, and ordering.
    """

    backend_name = "triton"
    implementations: Sequence[TritonImplementation] = field(default_factory=tuple)
    preferences: Mapping[str, Sequence[str]] = field(default_factory=dict)
    name: str = "unspecified"
    use_cost_model: bool = False
    _cost_model_preferences: Mapping[str, Sequence[str]] | None = field(default=None, repr=False, compare=False)
    iq4_q8_variant: Callable | None = field(default=None, repr=False, compare=False)
    iq4_q8_projection_shapes: Callable | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise CodegenError("A Triton implementation model requires a non-empty name.")
        implementations = tuple(self.implementations)
        if any(not isinstance(value, TritonImplementation) for value in implementations):
            raise CodegenError("Triton implementation models require TritonImplementation entries.")
        by_id = {value.id: value for value in implementations}
        if len(by_id) != len(implementations):
            duplicates = tuple(
                sorted(
                    {
                        value.id
                        for value in implementations
                        if sum(other.id == value.id for other in implementations) > 1
                    }
                )
            )
            raise CodegenError(f"Triton implementation candidate ids must be unique: {duplicates}.")
        preferences = {
            str(family): tuple(str(candidate_id) for candidate_id in candidate_ids)
            for family, candidate_ids in self.preferences.items()
        }
        for family, candidate_ids in preferences.items():
            if not family or not candidate_ids or len(set(candidate_ids)) != len(candidate_ids):
                raise CodegenError(f"Triton implementation preference {family!r} must be non-empty and unique.")
            missing = tuple(value for value in candidate_ids if value not in by_id)
            if missing:
                raise CodegenError(f"Triton implementation preference {family!r} references missing {missing}.")
            wrong_family = tuple(value for value in candidate_ids if by_id[value].family != family)
            if wrong_family:
                raise CodegenError(
                    f"Triton implementation preference {family!r} contains entries from another family: {wrong_family}."
                )
        if self.use_cost_model:
            if self._cost_model_preferences is None:
                object.__setattr__(self, "_cost_model_preferences", MappingProxyType(preferences))
            elif self._cost_model_preferences != preferences:
                # A caller who edits the catalog preferences owns selection.
                object.__setattr__(self, "use_cost_model", False)
        object.__setattr__(self, "implementations", implementations)
        object.__setattr__(self, "preferences", MappingProxyType(preferences))
        object.__setattr__(self, "_by_id", MappingProxyType(by_id))

    @property
    def variants(self) -> Mapping[str, Mapping[str, object]]:
        """Physical parameter view retained for verifier and inspection APIs."""

        return MappingProxyType(
            {implementation.id: implementation.parameters for implementation in self.implementations}
        )

    def implementation(self, candidate_id: str) -> TritonImplementation | None:
        return self._by_id.get(candidate_id)

    def parameters(self, candidate_id: str) -> Mapping[str, object] | None:
        """Return physical parameters, or ``None`` when target has no implementation."""

        implementation = self.implementation(candidate_id)
        return None if implementation is None else implementation.parameters

    def find(
        self,
        family: str,
        **contract: object,
    ) -> tuple[TritonImplementation, ...]:
        """Enumerate implementations whose target-owned contract matches exactly."""

        return tuple(
            implementation
            for implementation in self.implementations
            if implementation.family == family
            and all(implementation.contract.get(key) == value for key, value in contract.items())
        )

    def snapshot(self) -> Mapping[str, object]:
        """Return a stable identity for editable selected-TIR checkpoints."""

        payload = {
            "name": self.name,
            "implementations": [
                {
                    "id": implementation.id,
                    "family": implementation.family,
                    "variant": implementation.variant,
                    "parameters": _plain(implementation.parameters),
                    "contract": _plain(implementation.contract),
                    "requires": list(implementation.requires),
                    "facts": _plain(implementation.facts),
                    "shared_workspaces": [value.to_data() for value in implementation.shared_workspaces],
                    "transfer_pipeline": (
                        None if implementation.transfer_pipeline is None else implementation.transfer_pipeline.to_data()
                    ),
                }
                for implementation in sorted(self.implementations, key=lambda value: value.id)
            ],
            "preferences": {family: list(candidate_ids) for family, candidate_ids in sorted(self.preferences.items())},
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return MappingProxyType(
            {
                "schema": "flagmega.triton-implementation-model/v3",
                "name": self.name,
                "sha256": hashlib.sha256(encoded).hexdigest(),
            }
        )

    def choose_default(
        self,
        family: str,
        candidate_ids: Sequence[str],
        *,
        portable_fallback: str | None = None,
        cost_context=None,
    ) -> str:
        available = tuple(candidate_ids)
        if not available:
            raise CodegenError(f"Triton family {family!r} has no applicable candidate.")
        if self.use_cost_model and cost_context is not None:
            from flagmega.codegen.triton.cost_model import choose_best_implementation

            best = choose_best_implementation(self, family, available, cost_context)
            if best is not None:
                return best
        if len(available) == 1 and self.use_cost_model:
            return available[0]
        for candidate_id in self.preferences.get(family, ()):
            if candidate_id in available:
                return candidate_id
        if portable_fallback in available:
            return str(portable_fallback)
        raise CodegenError(
            f"Implementation model {self.name!r} has no default for Triton family "
            f"{family!r}; applicable candidates={available}."
        )


def implementation_catalog_for(target):
    """Resolve the selected Triton catalog while accepting legacy target objects."""
    resolve = getattr(target, "implementation_catalog", None)
    model = resolve("triton") if resolve is not None else getattr(target, "triton_implementation_model", None)
    if model is None:
        raise CodegenError(f"Target {target.name!r} has no Triton implementation catalog.")
    return model


def _plain(value):
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in sorted(value.items())}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise CodegenError(f"Triton implementation model contains non-serializable value {value!r}.")


__all__ = ["TaskProgramCut", "TritonImplementation", "TritonImplementationModel"]
