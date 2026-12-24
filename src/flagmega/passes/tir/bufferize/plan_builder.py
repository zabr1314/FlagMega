# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the physical buffer plan for each function."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import (
    dataclass,
    replace,
)
from math import isfinite

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import (
    AliasKind,
    AllocationPolicy,
    AllocationStrategy,
    BufferDescriptor,
    BufferPlan,
    CallBufferBinding,
    CallMemoryPoolBinding,
    FunctionBufferPlan,
    FunctionMemoryPool,
    KernelCallBufferBinding,
    MemoryAllocationScope,
    MemorySharingScope,
    MemorySpace,
    MemSpan,
    PhysicalBuffer,
)
from flagmega.ir.bufferization.loop_carry import LoopCarryBinding
from flagmega.ir.bufferization.memory_pool import ExpertBank
from flagmega.ir.core.model import DistributedType, Function, IRModule, RefType, TupleType, VectorType, logical_type
from flagmega.ir.schemas.pinned_readonly import (
    PinnedReadonlyPlan as PinnedReadonlyPlan,
)
from flagmega.ir.schemas.pinned_readonly import (
    extract_pinned_readonly_plan as extract_pinned_readonly_plan,
)
from flagmega.ir.schemas.pinned_readonly import (
    readonly_plan,
)
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import launch_chip_count
from flagmega.passes.tir.bufferize.allocation import BufferLifetime
from flagmega.passes.tir.bufferize.allocation_session import AllocationSession
from flagmega.passes.tir.bufferize.allocators.affine import (
    AffineSizeSpec,
    allocate_affine_pool,
    combine_affine_sizes,
    descriptor_affine_size,
)
from flagmega.passes.tir.bufferize.allocators.arena import ArenaAllocator as ArenaAllocator
from flagmega.passes.tir.bufferize.allocators.arena import _component_nbytes as _component_nbytes
from flagmega.passes.tir.bufferize.allocators.arena import _component_shape as _component_shape
from flagmega.passes.tir.bufferize.allocators.arena import _dense_strides as _dense_strides
from flagmega.passes.tir.bufferize.allocators.arena import _is_scalar_constant as _is_scalar_constant
from flagmega.passes.tir.bufferize.allocators.arena import _physical_nbytes as _physical_nbytes
from flagmega.passes.tir.bufferize.analysis.alias_analysis import AliasAnalysis
from flagmega.passes.tir.bufferize.analysis.alias_solver import AliasSolver as AliasSolver
from flagmega.passes.tir.bufferize.analysis.alignment import transfer_source_alignment_requirements
from flagmega.passes.tir.bufferize.analysis.call_input_ownership import non_consumable_parameters
from flagmega.passes.tir.bufferize.analysis.call_storage import canonical_call_storage_values
from flagmega.passes.tir.bufferize.analysis.graph import callee_first_functions, function_nodes
from flagmega.passes.tir.bufferize.analysis.liveness import BufferLiveness as BufferLiveness
from flagmega.passes.tir.bufferize.analysis.liveness import _canonical_global_values as _canonical_global_values
from flagmega.passes.tir.bufferize.analysis.liveness import _descriptor_matches_type as _descriptor_matches_type
from flagmega.passes.tir.bufferize.analysis.liveness import _distributed_storage_kind as _distributed_storage_kind
from flagmega.passes.tir.bufferize.analysis.liveness import _field_binding as _field_binding
from flagmega.passes.tir.bufferize.analysis.liveness import (
    _function_argument_leaf_requirements as _function_argument_leaf_requirements,
)
from flagmega.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.passes.tir.bufferize.analysis.liveness import _maximum_shape as _maximum_shape
from flagmega.passes.tir.bufferize.analysis.liveness import (
    _metadata_only_structural_values as _metadata_only_structural_values,
)
from flagmega.passes.tir.bufferize.analysis.liveness import _tensor_type as _tensor_type
from flagmega.passes.tir.bufferize.analysis.liveness import _top_level_leaf_indices as _top_level_leaf_indices
from flagmega.passes.tir.bufferize.analysis.readonly_groups import ReadonlyGroupResolver


@dataclass(frozen=True)
class BufferizationOptions:
    memory_spaces: tuple[MemorySpace, ...]
    workspace: str = "workspace"
    readonly_data: str = "rdata"
    solver_time_seconds: float = 30.0
    block_local: str | None = None
    optimization_level: str = "optimized"
    barrier_bytes_budget: int = 0
    barrier_fixpoint_rounds: int = 1
    # Target launch meshes with c/d axes load module readonly data by chip.
    # This is supplied before bufferization, when launch_contract metadata has
    # not yet been finalized.
    rdata_chip_sharding: bool = False
    pinned_readonly_plan: PinnedReadonlyPlan | None = None

    def __post_init__(self):
        if self.optimization_level not in {"fast", "optimized"}:
            raise ValueError("Bufferization optimization_level must be 'fast' or 'optimized'.")
        if not isfinite(self.solver_time_seconds) or self.solver_time_seconds <= 0:
            raise ValueError("Bufferization solver_time_seconds must be finite and positive.")
        if (
            isinstance(self.barrier_bytes_budget, bool)
            or not isinstance(self.barrier_bytes_budget, int)
            or self.barrier_bytes_budget < 0
        ):
            raise ValueError("Bufferization barrier_bytes_budget must be a non-negative integer.")
        if (
            isinstance(self.barrier_fixpoint_rounds, bool)
            or not isinstance(self.barrier_fixpoint_rounds, int)
            or self.barrier_fixpoint_rounds < 1
        ):
            raise ValueError("Bufferization barrier_fixpoint_rounds must be a positive integer.")

    @classmethod
    def generic(cls, *, alignment: int = 256) -> BufferizationOptions:
        if alignment <= 0 or alignment & (alignment - 1):
            raise IRVerificationError(f"Buffer alignment must be a positive power of two, got {alignment}.")
        maximum = (1 << 62) - 1
        return cls(
            (
                MemorySpace(
                    "workspace",
                    "device",
                    alignment,
                    maximum,
                    AllocationStrategy.REUSE,
                    AllocationPolicy.GRANULARITY_ALIGNED,
                    MemoryAllocationScope.FUNCTION,
                    MemorySharingScope.BLOCK,
                ),
                MemorySpace(
                    "rdata",
                    "readonly_device",
                    alignment,
                    maximum,
                    AllocationStrategy.LINEAR,
                    AllocationPolicy.GRANULARITY_ALIGNED,
                    MemoryAllocationScope.MODULE,
                    MemorySharingScope.CHIP,
                ),
                MemorySpace(
                    "external",
                    "external",
                    1,
                    maximum,
                    AllocationStrategy.EXTERNAL,
                    AllocationPolicy.GRANULARITY_ALIGNED,
                    MemoryAllocationScope.EXTERNAL,
                    MemorySharingScope.CHIP,
                ),
            ),
            block_local="workspace",
        )

    @property
    def memory_space_map(self) -> Mapping[str, MemorySpace]:
        return {value.name: value for value in self.memory_spaces}


class BufferPlanner(AliasSolver, ArenaAllocator, BufferLiveness):
    """Build a MemSpan-based buffer plan without mutating semantic TIR nodes."""

    def __init__(
        self,
        module: IRModule,
        options: BufferizationOptions,
        *,
        reuse_preferences=None,
        allocation_session=None,
        completion_ends=None,
    ) -> None:
        self.module = module
        from flagmega.ir.tir import auxiliary_workspace_memory_space, kernel_dispatch_of

        existing_names = set(options.memory_space_map)
        extra_spaces = []
        for function in module.kernel_callable_map.values():
            dispatch = kernel_dispatch_of(function)
            if dispatch is None:
                continue
            for workspace in dispatch.workspaces:
                name = workspace.memory_space
                if name in existing_names:
                    continue
                auxiliary = auxiliary_workspace_memory_space(name)
                if auxiliary is not None:
                    extra_spaces.append(auxiliary)
                    existing_names.add(name)
        if extra_spaces:
            options = replace(options, memory_spaces=(*options.memory_spaces, *extra_spaces))
        self.options = options
        self.reuse_preferences = reuse_preferences or {}
        self.completion_ends = completion_ends or {}
        spaces = options.memory_space_map
        try:
            self.workspace_space = spaces[options.workspace]
            self.rdata_space = spaces[options.readonly_data]
        except KeyError as error:
            raise IRVerificationError(f"Missing required buffer memory space {error.args[0]!r}.") from error
        if not self.workspace_space.supports_lifetime_reuse:
            raise IRVerificationError("Workspace memory must support lifetime reuse.")
        if self.rdata_space.strategy is not AllocationStrategy.LINEAR:
            raise IRVerificationError("Readonly data memory must use linear allocation.")
        self.function_pool_spaces = {
            value.name: value
            for value in options.memory_spaces
            if value.supports_lifetime_reuse
            and value.allocation_scope is MemoryAllocationScope.FUNCTION
            and value.kind != "shared"
        }
        if self.workspace_space.name not in self.function_pool_spaces:
            raise IRVerificationError("Default workspace must be a non-shared function-scoped lifetime pool.")
        self.allocator = allocation_session or AllocationSession(options)
        if (
            self.allocator.optimization_level != options.optimization_level
            or self.allocator.solver_time_seconds != options.solver_time_seconds
        ):
            raise IRVerificationError("Allocation session does not match bufferization options.")
        self.allocation_records = []
        self.shared_space = spaces.get("shared")
        self.alias_analysis = AliasAnalysis()
        self.non_consumable_parameters = non_consumable_parameters(module)
        from flagmega.ir.schemas.program_order import program_ancestors

        self.concurrent_programs = program_ancestors(module.metadata.get("kernel_program_partition")) is not None
        self.non_consumable_physical_buffers: set[str] = set()
        self.required_alignments = transfer_source_alignment_requirements(module)
        self.descriptors: dict[str, BufferDescriptor] = {}
        self.bindings: dict[str, tuple[str, ...]] = {}
        self.physical_buffers: dict[str, PhysicalBuffer] = {}
        bank = module.metadata.get("expert_bank")
        self.expert_bank = None if bank is None else ExpertBank.from_data(bank)
        self.bank_spaces = ()
        self.bank_roots = {} if self.expert_bank is None else self.expert_bank.roots
        if self.bank_roots:
            if set(spaces).intersection(self.bank_roots):
                raise IRVerificationError("Expert bank root names collide with target memory spaces.")
            self.bank_spaces = tuple(
                MemorySpace(
                    root.name,
                    root.provenance,
                    root.alignment,
                    root.nbytes,
                    AllocationStrategy.LINEAR,
                    allocation_scope=MemoryAllocationScope.MODULE,
                )
                for root in self.bank_roots.values()
            )
            self.physical_buffers.update(
                {
                    f"expert_bank:{root.name}": PhysicalBuffer(
                        f"expert_bank:{root.name}",
                        root.name,
                        root.nbytes,
                        root.alignment,
                        role="expert_bank",
                    )
                    for root in self.bank_roots.values()
                }
            )
        self.function_plans: dict[str, FunctionBufferPlan] = {}
        self.persistent_workspace_spaces: dict[str, set[str]] = {}
        self.readonly_result_views: dict[str, frozenset[tuple[str, str]]] = {}
        self.rdata_offset = 0
        self._physical_serial = 0
        # Tensor-descriptor transfers address a module-global tensor map.  A
        # chip-local component cannot be passed to those kernels because the
        # descriptor's base/stride contract is canonical.  Compute this from
        # selected-kernel capabilities and propagate it through graph-call
        # boundaries so both the formal parameter and its rdata source keep
        # the same physical representation.
        self.canonical_global_values = canonical_call_storage_values(module, _canonical_global_values(module))
        # A module-scoped readonly pool is loaded once per process.  When the
        # launch mesh has device/node axes, rdata descriptors use one segment
        # per chip and retain only block-owner components in each segment.
        self.rdata_chip_sharding = bool(options.rdata_chip_sharding or launch_chip_count(module) > 1)

    def _is_function_pool_storage(self, storage: str) -> bool:
        return storage in self.function_pool_spaces

    def _temporary_memory_space(self, node) -> MemorySpace | None:
        raw = node.metadata.get("bufferization.memory_space")
        if raw is None:
            return None
        name = str(raw)
        try:
            return self.function_pool_spaces[name]
        except KeyError as error:
            raise IRVerificationError(
                f"Node {node.id!r} requests invalid function memory space {name!r}.",
                stage=self.module.stage,
                node_id=node.id,
            ) from error

    def run(self) -> BufferPlan:
        self._plan_prim_function_shared_workspaces()
        self._plan_rdata()
        pinned = self.options.pinned_readonly_plan
        if pinned is not None:
            pinned.verify_matches(readonly_plan(
                self.module, self.descriptors.values(),
                segment_nbytes=pinned.segment_nbytes, alignment=self.rdata_space.granularity,
            ), stage=self.module.stage)
        for function in callee_first_functions(self.module):
            self._plan_function(function)
        entry_plan = self.function_plans[self.module.entry]
        entry_workspace = entry_plan.memory_pool_map[self.workspace_space.name]
        entry = self.module.function_map[self.module.entry]
        plan = BufferPlan(
            buffers=tuple(self.descriptors.values()),
            physical_buffers=tuple(self.physical_buffers.values()),
            memory_spaces=(*self.options.memory_spaces, *self.bank_spaces),
            functions=tuple(self.function_plans[value.name] for value in self.module.functions),
            workspace_bytes=entry_workspace.scope_bytes,
            rdata_bytes=(pinned.segment_nbytes if pinned is not None
                         else self.rdata_space.allocation_bytes(self.rdata_offset)),
            alignment=entry_workspace.alignment,
            entry_inputs=tuple((node_id, self.bindings[node_id]) for node_id in entry.parameters),
            entry_outputs=tuple((node_id, self.bindings[node_id]) for node_id in entry.outputs),
            allocator=self.allocator.name,
            default_workspace=self.workspace_space.name,
            optimization_level=self.options.optimization_level,
            allocation_records=tuple(self.allocation_records),
            expert_bank=self.expert_bank,
        )
        if self.expert_bank is not None:
            from flagmega.passes.tir.bufferize.analysis.completion_lifetimes import expert_bank_epochs

            plan = replace(plan, expert_bank_epochs=expert_bank_epochs(self.module, plan))
        return plan

    def _bind_expert_bank_root(self, function, buffer_id, value_type, name):
        from flagmega.ir.core.model import tensor_type

        root = self.bank_roots[name]
        if logical_type(value_type) != tensor_type(root.dtype, root.shape):
            raise IRVerificationError(f"Expert bank root {name!r} has the wrong tensor type.", node_id=buffer_id)
        storage_kind = (DistributedBufferStorageKind.CANONICAL_GLOBAL
                        if isinstance(value_type, DistributedType) else None)
        return self._add_descriptor(
            buffer_id,
            value_type,
            root.shape,
            name,
            buffer_id,
            physical_id=f"expert_bank:{name}",
            function=function.name,
            alignment=root.alignment,
            role="expert_bank",
            distributed_storage_kind=storage_kind,
        )

    def _plan_rdata(self) -> None:
        pinned = self.options.pinned_readonly_plan
        self.pinned_readonly_allocations = None if pinned is None else pinned.physical_by_owner
        nodes = tuple(
            node for node in self.module.nodes if node.op in {"builtin.weight", "builtin.const_asset", "tir.buffer"}
        )
        # A parameter bank is readonly storage whose rows repeat one schema,
        # which is exactly the layout an rdata group describes. Expand each
        # field into per-row members so a row access becomes a byte offset.
        bank_nodes = self._parameter_bank_rdata_nodes()
        nodes = (*nodes, *bank_nodes)
        # Members are synthesized after canonical-global analysis ran, so
        # inherit the requirement from the row projection that consumes the
        # field: a descriptor kernel needs a module-global base address.
        for member in bank_nodes:
            if str(member.metadata.get("canonical_global", "")) == "true":
                self.canonical_global_values = self.canonical_global_values | {member.id}
        grouped: dict[str, list[tuple[object, Mapping[str, object]]]] = {}
        group_order: list[str] = []
        ungrouped = []
        group_resolver = ReadonlyGroupResolver(self.module)
        for node in nodes:
            hint = node.metadata.get("rdata_group")
            if hint is None:
                ungrouped.append(node)
                continue
            if not isinstance(hint, Mapping) or not str(hint.get("name", "")):
                raise IRVerificationError(
                    "rdata_group metadata requires a non-empty name.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            name = group_resolver.name_for(node, str(hint["name"]))
            if name not in grouped:
                grouped[name] = []
                group_order.append(name)
            grouped[name].append((node, hint))

        # Identical ungrouped WeightRefs share one immutable physical range.
        deduplicated: dict[tuple[object, ...], str] = {}
        for node in ungrouped:
            key = self._rdata_key(node)
            leaves = _leaf_types(node.id, node.type)
            ids = []
            for buffer_id, value_type, field in leaves:
                shape = _maximum_shape(value_type, self.module.stage, node.id)
                required_alignment = self._required_alignment(node.id, leaf=buffer_id)
                identity = (
                    str(node.attrs.get("source", "")),
                    str(node.attrs.get("source_hash", "")),
                    key,
                    field,
                    _tensor_type(value_type).dtype,
                    shape,
                    required_alignment,
                )
                physical_id = deduplicated.get(identity)
                if physical_id is None:
                    physical_id = self._new_physical("rdata")
                    deduplicated[identity] = physical_id
                    storage_kind = (
                        DistributedBufferStorageKind.CANONICAL_GLOBAL
                        if self._requires_canonical_global(node, value_type)
                        else _distributed_storage_kind(
                            value_type,
                            "rdata",
                            "readonly_data",
                            rdata_chip_sharding=self.rdata_chip_sharding,
                        )
                    )
                    self._allocate_readonly_owner(
                        buffer_id, physical_id,
                        _physical_nbytes(
                            value_type,
                            shape,
                            "rdata",
                            "readonly_data",
                            storage_kind=storage_kind,
                        ),
                        alignment=required_alignment,
                    )
                ids.append(
                    self._add_descriptor(
                        buffer_id,
                        value_type,
                        shape,
                        "rdata",
                        node.id,
                        field=field,
                        physical_id=physical_id,
                        weight_key=key,
                        offset=self._allocation(physical_id).offset,
                        role="readonly_data",
                        alignment=required_alignment,
                    )
                )
            self.bindings[node.id] = tuple(ids)

        for group_name in group_order:
            members = grouped[group_name]
            counts = {int(hint.get("count", -1)) for _, hint in members}
            if len(counts) != 1 or next(iter(counts)) <= 0:
                raise IRVerificationError(
                    f"rdata group {group_name!r} must declare one positive member count.",
                    stage=self.module.stage,
                )
            count = next(iter(counts))
            by_index = {int(hint.get("index", -1)): node for node, hint in members}
            if set(by_index) != set(range(count)) or len(by_index) != len(members):
                raise IRVerificationError(
                    f"rdata group {group_name!r} requires indices 0..{count - 1} with no duplicates.",
                    stage=self.module.stage,
                )
            reference = by_index[0].type
            for index in range(count):
                node = by_index[index]
                if node.type != reference:
                    raise IRVerificationError(
                        f"rdata group {group_name!r} members must have one physical type.",
                        stage=self.module.stage,
                        node_id=node.id,
                    )
                ids = []
                for _leaf, (buffer_id, value_type, field) in enumerate(_leaf_types(node.id, node.type)):
                    shape = _maximum_shape(value_type, self.module.stage, node.id)
                    required_alignment = self._required_alignment(node.id, leaf=buffer_id)
                    # Group members keep independent physical identities so
                    # layout equivalence can never deduplicate distinct layer
                    # values; their offsets stay contiguous.
                    physical_id = self._new_physical("rdata")
                    storage_kind = (
                        DistributedBufferStorageKind.CANONICAL_GLOBAL
                        if self._requires_canonical_global(node, value_type)
                        else _distributed_storage_kind(
                            value_type,
                            "rdata",
                            "readonly_data_group_member",
                            rdata_chip_sharding=self.rdata_chip_sharding,
                        )
                    )
                    member_nbytes = _physical_nbytes(
                        value_type,
                        shape,
                        "rdata",
                        "readonly_data_group_member",
                        storage_kind=storage_kind,
                    )
                    self._allocate_readonly_owner(
                        buffer_id, physical_id,
                        member_nbytes,
                        alignment=required_alignment,
                    )
                    ids.append(
                        self._add_descriptor(
                            buffer_id,
                            value_type,
                            shape,
                            "rdata",
                            node.id,
                            field=field,
                            physical_id=physical_id,
                            weight_key=self._rdata_key(node),
                            offset=self._allocation(physical_id).offset,
                            rdata_group=group_name,
                            group_index=index,
                            group_count=count,
                            role="readonly_data_group_member",
                            alignment=required_alignment,
                            distributed_storage_kind=storage_kind,
                            fused_weight_keys=node.attrs.get("fused_keys", ()),
                        )
                    )
                self.bindings[node.id] = tuple(ids)

        # Index each bank field's row-0 member so a row access can bind to it
        # and let codegen stride by the runtime row index.
        self.bank_group_members = {}
        self.bank_group_rows = {}
        for node in bank_nodes:
            bank_id = str(node.metadata["parameter_bank"])
            field_index = int(node.metadata["bank_field_index"])
            leaves = self.bindings.get(node.id, ())
            row_index = int(node.metadata["bank_row"])
            self.bank_group_rows.setdefault(bank_id, {}).setdefault(field_index, {}).setdefault(row_index, []).extend(
                leaves
            )
            if row_index != 0:
                continue
            self.bank_group_members.setdefault(bank_id, {}).setdefault(field_index, []).extend(leaves)
        self.bank_group_members = {
            bank: {index: tuple(values) for index, values in fields.items()}
            for bank, fields in self.bank_group_members.items()
        }

    def _allocate_readonly_owner(self, buffer_id, physical_id, nbytes, *, alignment):
        if self.pinned_readonly_allocations is None:
            self._allocate_rdata_physical(physical_id, nbytes, alignment=alignment)
            return
        allocation = self.pinned_readonly_allocations.get(buffer_id)
        if (allocation is None or allocation.nbytes != nbytes
                or allocation.memory_space != self.rdata_space.name
                or allocation.alignment != max(self.rdata_space.granularity, alignment)):
            raise IRVerificationError(
                f"Pinned readonly allocation does not match owner {buffer_id!r}.",
                stage=self.module.stage, node_id=buffer_id,
            )
        self.physical_buffers[physical_id] = replace(allocation, id=physical_id)

    def _plan_function(self, function: Function) -> None:
        nodes = function_nodes(self.module, function)
        metadata_only_structural_values = _metadata_only_structural_values(self.module, nodes, function)
        local_index = {node.id: index for index, node in enumerate(nodes)}
        last_use, function_end, use_ends = self._compute_value_lifetimes(function, nodes, local_index)
        get_items = {
            node.id: (node.inputs[0], int(node.attrs["index"])) for node in nodes if node.op == "builtin.get_item"
        }
        get_item_users: dict[tuple[str, int], list[str]] = {}
        for get_item_id, source in get_items.items():
            get_item_users.setdefault(source, []).append(get_item_id)
        output_leaf_ids = self._output_leaf_ids(function, get_items)
        function_argument_leaves = _function_argument_leaf_requirements(
            nodes,
            self.module.node_map,
            frozenset(self.module.function_map),
        )

        self._bind_function_parameters(function)

        lifetimes_by_space: dict[str, list[BufferLifetime]] = {name: [] for name in self.function_pool_spaces}
        call_records: list[CallBufferBinding] = []
        kernel_records: list[KernelCallBufferBinding] = []
        for index, node in enumerate(nodes):
            if node.id in function.parameters or node.op in {
                "builtin.weight",
                "builtin.const_asset",
                "builtin.parameter_bank",
                "tir.parameter_bank",
                "tir.buffer",
            }:
                # A parameter bank is a readonly storage root, like a weight:
                # its Ref value names stored rows rather than aliasing another
                # reference, so it owns no planned buffer of its own.
                continue
            if self._bind_existing_storage(
                node, metadata_only_structural_values, function, index, last_use, get_items, output_leaf_ids
            ):
                continue
            if self._bind_delegated_storage(
                node,
                function,
                index,
                last_use,
                get_item_users,
                output_leaf_ids,
                function_argument_leaves,
                function_end,
                use_ends,
                call_records,
                lifetimes_by_space,
            ):
                continue
            if (self.expert_bank is not None and self.expert_bank.nvfp4 is not None
                    and function.name == self.module.entry and node.op in {"tir.call", "tir.kernel"}):
                from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

                dispatch = kernel_dispatch_for_call(self.module, node)
                if dispatch is not None and dispatch.semantic_op == "nn.routed_experts_gather":
                    self.bindings[node.id] = (self._bind_expert_bank_root(function, node.id, node.type, "stage_base"),)
                    kernel_record = self._plan_kernel_workspaces(
                        function, node, index, function_end, call_end=use_ends.get(node.id, index)
                    )
                    if kernel_record is not None:
                        kernel_records.append(kernel_record)
                    continue
            ids = []
            if isinstance(node.type, TupleType):
                leaf_offset = 0
                for field_index, field_type in enumerate(node.type.fields):
                    field_leaf_count = len(_leaf_types("field", field_type))
                    next_leaf_offset = leaf_offset + field_leaf_count
                    is_function_argument = any(
                        ordinal in function_argument_leaves.get(node.id, ())
                        for ordinal in range(leaf_offset, next_leaf_offset)
                    )
                    leaf_offset = next_leaf_offset
                    ref_alias = self._ref_alias(node, field_type)
                    if ref_alias is not None:
                        # Ref values are physical identities, not newly
                        # allocated logical tensors.  Forwarding the binding
                        # also makes entry state outputs identical to inputs.
                        ids.extend(ref_alias)
                        continue
                    alias = self._named_inplace_alias(
                        function,
                        node,
                        index,
                        last_use,
                        output_leaf_ids,
                        result_index=field_index,
                    )
                    field_ids = self._plan_value(
                        function,
                        node.id,
                        field_type,
                        index,
                        self._field_live_end(node.id, field_index, index, last_use, get_item_users),
                        output_leaf_ids,
                        prefix=f"{node.id}.{field_index}",
                        field=str(field_index),
                        alias=alias,
                        role=("function_argument" if is_function_argument else None),
                        memory_space=self._temporary_memory_space(node),
                    )
                    ids.extend(field_ids)
            elif isinstance(logical_type(node.type), RefType):
                ref_alias = self._ref_alias(node, node.type)
                if ref_alias is None:
                    raise IRVerificationError(
                        f"Ref value {node.id!r} has no reference identity source.",
                        stage=self.module.stage,
                        node_id=node.id,
                    )
                # A state update returns the same physical reference.  Forward
                # its leaf bindings verbatim so function result_aliases and
                # nested CallBufferBinding edges preserve the MemSpan identity.
                ids.extend(ref_alias)
            else:
                alias = self._named_inplace_alias(function, node, index, last_use, output_leaf_ids)
                ids.extend(
                    self._plan_value(
                        function,
                        node.id,
                        node.type,
                        index,
                        last_use[node.id],
                        output_leaf_ids,
                        prefix=node.id,
                        alias=alias,
                        role=("function_argument" if function_argument_leaves.get(node.id) else None),
                        memory_space=self._temporary_memory_space(node),
                    )
                )
            self.bindings[node.id] = tuple(ids)
            kernel_record = self._plan_kernel_workspaces(
                function, node, index, function_end, call_end=use_ends.get(node.id, index)
            )
            if kernel_record is not None:
                kernel_records.append(kernel_record)

        # Build one lifetime per physical allocation.  Alias chains extend the
        # root interval instead of creating overlapping rectangles. Identity-
        # forwarded Ref/call results do not create descriptors, so collect
        # physical uses from every resolved value binding as well as SSA ids.
        affine_specs = self._extend_physical_lifetimes(
            nodes, function, use_ends, function_end, lifetimes_by_space, call_records
        )

        allocation_results, pool_affines, function_allocations, resolved_calls = self._materialize_function_pools(
            lifetimes_by_space, affine_specs, function, call_records
        )
        # A readonly parameter bank contributes no buffer, so it does not
        # appear in the physical parameter list at all.
        parameters = tuple(
            (node_id, self.bindings[node_id]) for node_id in function.parameters if node_id in self.bindings
        )
        outputs = tuple((node_id, self.bindings[node_id]) for node_id in function.outputs)
        parameter_ids = {value for _, values in parameters for value in values}
        result_ids = {value for _, values in outputs for value in values}
        result_aliases = tuple(
            (result, parameter)
            for result in sorted(result_ids)
            for parameter in sorted(parameter_ids)
            if self.descriptors[result].mem_span.must_alias(self.descriptors[parameter].mem_span)
        )
        self.readonly_result_views[function.name] = frozenset(
            (result, parameter)
            for result, parameter in result_aliases
            if result != parameter
            and all(node.effect.is_pure for node in nodes)
            and self._readonly_view_path(result, parameter)
        )
        self.function_plans[function.name] = FunctionBufferPlan(
            name=function.name,
            parameters=parameters,
            outputs=outputs,
            memory_pools=(
                FunctionMemoryPool(
                    name,
                    allocation_results[name].pool_bytes,
                    max(
                        (value.alignment for value in lifetimes_by_space[name]),
                        default=space.granularity,
                    ),
                    tuple(function_allocations[name]),
                    affine=pool_affines.get(name),
                )
                for name, space in self.function_pool_spaces.items()
            ),
            calls=resolved_calls,
            kernel_calls=tuple(kernel_records),
            result_aliases=result_aliases,
            values=tuple((node.id, self.bindings[node.id]) for node in nodes if self.bindings.get(node.id)),
        )

    def _compute_value_lifetimes(self, function, nodes, local_index):
        from flagmega.passes.tir.bufferize.analysis.program_lifetimes import program_use_ends

        use_ends = program_use_ends(self.module, function, nodes)
        function_end = len(nodes)
        concurrent_entry = function.name == self.module.entry and self.concurrent_programs
        last_use = {node.id: use_ends.get(node.id, index) for index, node in enumerate(nodes)}
        for index, node in enumerate(nodes):
            for input_id in node.inputs:
                if input_id in local_index:
                    last_use[input_id] = max(last_use[input_id], use_ends.get(node.id, index))
        if concurrent_entry:
            # Returned aliases remain observable after all programs finish.
            for output_id in function.outputs:
                last_use[output_id] = function_end
        # A view op aliases its source's storage rather than copying it, so the
        # source is still being read wherever the view is read.  Propagate each
        # view's last use back to its source until it settles; without this a
        # row access dies at its own get_items while the call consuming those
        # views runs later, and that call's pool frame may be placed over the
        # bytes it is reading.
        aliasing = {"builtin.get_item", "builtin.tuple"}
        for _ in range(len(nodes)):
            changed = False
            for node in nodes:
                if node.op not in aliasing:
                    continue
                reach = last_use.get(node.id)
                if reach is None:
                    continue
                for input_id in node.inputs:
                    if input_id in local_index and last_use[input_id] < reach:
                        last_use[input_id] = reach
                        changed = True
            if not changed:
                break
        for output_id in function.outputs:
            last_use[output_id] = function_end
        return last_use, function_end, use_ends

    def _bind_function_parameters(self, function):
        for parameter_id in function.parameters:
            if parameter_id in self.bindings and self.module.node_map[parameter_id].op != "builtin.var":
                continue
            node = self.module.node_map[parameter_id]
            if function.name == self.module.entry and parameter_id in self.bank_roots and parameter_id != "stage_base":
                self.bindings[node.id] = (self._bind_expert_bank_root(function, node.id, node.type, node.id),)
                self.non_consumable_physical_buffers.add(f"expert_bank:{node.id}")
                continue
            if _is_parameter_bank(logical_type(node.type)):
                # Readonly bank storage is addressed by row access inside the
                # callee, exactly as a weight root is in its own function, so
                # it owns no planned buffer on either side of the call.
                continue
            ids = []
            for buffer_id, value_type, field in _leaf_types(node.id, node.type):
                shape = _maximum_shape(value_type, self.module.stage, node.id)
                # A rank-zero tensor of vectors still owns all element lanes
                # in memory; it cannot be passed as one scalar SSA value.
                scalar = not shape and not isinstance(logical_type(value_type).dtype, VectorType)
                storage = (
                    "scalar"
                    if scalar
                    else (
                        "state"
                        if isinstance(logical_type(node.type), RefType) and function.name == self.module.entry
                        else "input"
                        if function.name == self.module.entry
                        else "parameter"
                    )
                )
                ids.append(
                    self._add_descriptor(
                        buffer_id,
                        value_type,
                        shape,
                        storage,
                        node.id,
                        field=field,
                        physical_id=f"external:{function.name}:{buffer_id}",
                        function=function.name,
                        role="scalar_parameter" if scalar else "parameter",
                        alignment=self._required_alignment(node.id, leaf=buffer_id),
                    )
                )
            self.bindings[node.id] = tuple(ids)

            if node.id in self.non_consumable_parameters[function.name]:
                self.non_consumable_physical_buffers.update(self.descriptors[value].mem_span.buffer.id for value in ids)

    def _bind_existing_storage(
        self, node, metadata_only_structural_values, function, index, last_use, get_items, output_leaf_ids
    ):
        if node.id in self.bindings:
            # Constants and their zero-copy views may be reachable from a
            # reusable callee and its caller after function-boundary
            # propagation.  Reuse only storage that is physically global;
            # overlapping ownership of function-local workspace remains a
            # verifier error instead of silently sharing an allocation.
            descriptors = tuple(self.descriptors[value] for value in self.bindings[node.id])
            if all(value.mem_span.buffer.memory_space not in self.function_pool_spaces for value in descriptors):
                return True
            raise IRVerificationError(
                f"Value {node.id!r} is owned by multiple functions but uses function-local workspace.",
                stage=self.module.stage,
                node_id=node.id,
            )
        if node.id in metadata_only_structural_values:
            # Structural values used exclusively by metadata-only kernel
            # operands carry type/shape information but have no physical
            # executable ABI.  Recording an empty binding avoids forcing
            # their source alias group into canonical-global storage.
            self.bindings[node.id] = ()
            return True
        if node.op in {"control.bank_get", "tir.bank_get"}:
            # A row access is a readonly view selected at runtime: bind it
            # to its fields' rdata group members so the generated code
            # addresses them as "group base + index * per-row stride"
            # rather than copying a row into workspace.
            self.bindings[node.id] = self._plan_bank_row(function, node, index, last_use[node.id])
            return True
        if node.op == "builtin.get_item":
            source, field_index = get_items[node.id]
            self.bindings[node.id] = _field_binding(
                self.bindings[source], self.module.node_map[source].type, field_index
            )
            return True
        if node.op == "builtin.tuple":
            # A tuple is an SSA aggregate, not a tensor-producing
            # operation. Its leaf ABI is exactly the concatenation of its
            # operands' existing buffer identities. Allocating fresh
            # leaves here disconnects a later get_item from the producer
            # that populated the operand (for example packed Q/K/V views).
            ids = tuple(buffer_id for input_id in node.inputs for buffer_id in self.bindings[input_id])
            expected_arity = len(_leaf_types(node.id, node.type))
            if len(ids) != expected_arity:
                raise IRVerificationError(
                    f"Tuple {node.id!r} has {len(ids)} physical leaves; its type requires {expected_arity}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            self.bindings[node.id] = ids
            return True
        if node.op == "tir.ref_slice":
            self._plan_ref_slice(function, node)
            return True
        if node.op == "tir.buffer_subspan":
            self._plan_tensor_subspan(function, node, index, last_use[node.id])
            return True
        if node.op in {"distributed.sharded_view", "tir.buffer_view"}:
            if len(node.inputs) != 1 or len(self.bindings[node.inputs[0]]) != 1:
                raise IRVerificationError(
                    "A buffer view requires one tensor buffer binding.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            alias_kind = (
                "sharded_view" if node.op == "distributed.sharded_view" else str(node.attrs.get("alias_kind", ""))
            )
            source_id = self.bindings[node.inputs[0]][0]
            sharded_storage_kind = None
            sharded_backing_type = None
            if alias_kind == "sharded_view":
                (
                    sharded_storage_kind,
                    sharded_backing_type,
                ) = self._ensure_sharded_view_backing(source_id, node.id)
            self.bindings[node.id] = self._plan_value(
                function,
                node.id,
                node.type,
                index,
                last_use[node.id],
                output_leaf_ids,
                prefix=node.id,
                alias=source_id,
                role=alias_kind,
                reinterpret=alias_kind in {"vector_reinterpret", "reshape"},
                alias_kind=AliasKind.VIEW,
                distributed_storage_kind=(sharded_storage_kind if alias_kind == "sharded_view" else None),
                distributed_backing_type=(sharded_backing_type if alias_kind == "sharded_view" else None),
                memory_space=self._temporary_memory_space(node),
            )
            return True
        return False

    def _bind_delegated_storage(
        self,
        node,
        function,
        index,
        last_use,
        get_item_users,
        output_leaf_ids,
        function_argument_leaves,
        function_end,
        use_ends,
        call_records,
        lifetimes_by_space,
    ):
        if node.op == "builtin.call" or (
            node.op in {"tir.call", "control.for"} and str(node.attrs.get("callee", "")) in self.module.function_map
        ):
            # A structured loop calls its body region once per iteration,
            # so it needs the same argument/result buffer binding as an
            # ordinary call. Without it the loop has nothing to render.
            call, call_lifetimes = self._plan_call(
                function,
                node,
                index,
                last_use,
                get_item_users,
                output_leaf_ids,
                function_argument_leaves,
                function_end=function_end,
                call_end=use_ends.get(node.id, index),
            )
            call_records.append(call)
            for memory_space, values in call_lifetimes.items():
                lifetimes_by_space[memory_space].extend(values)
            return True
        if _is_scalar_constant(node.op, node.type):
            ids = []
            for buffer_id, value_type, field in _leaf_types(node.id, node.type):
                ids.append(
                    self._add_descriptor(
                        buffer_id,
                        value_type,
                        (),
                        "scalar",
                        node.id,
                        field=field,
                        physical_id=f"scalar:{buffer_id}",
                        function=None,
                        role="immediate",
                    )
                )
            self.bindings[node.id] = tuple(ids)
            return True
        return False

    def _extend_physical_lifetimes(self, nodes, function, use_ends, function_end, lifetimes_by_space, call_records):
        physical_use_end: dict[str, int] = {}
        for use_index, node in enumerate(nodes):
            if node.op == "builtin.get_item":
                # Projection is an SSA binding operation, not a read of every
                # field in the tuple. Consumers of the projected binding carry
                # the selected field's real physical use.
                continue
            for input_id in node.inputs:
                for buffer_id in self.bindings.get(input_id, ()):
                    descriptor = self.descriptors[buffer_id]
                    if descriptor.function == function.name and self._is_function_pool_storage(descriptor.storage):
                        physical_use_end[descriptor.mem_span.buffer.id] = max(
                            physical_use_end.get(descriptor.mem_span.buffer.id, 0), use_ends.get(node.id, use_index)
                        )
        for output_id in function.outputs:
            for buffer_id in self.bindings[output_id]:
                descriptor = self.descriptors[buffer_id]
                if descriptor.function == function.name and self._is_function_pool_storage(descriptor.storage):
                    physical_use_end[descriptor.mem_span.buffer.id] = function_end
        physical_descriptors: dict[str, list[BufferDescriptor]] = {}
        for descriptor in self.descriptors.values():
            if descriptor.function == function.name and self._is_function_pool_storage(descriptor.storage):
                physical_descriptors.setdefault(descriptor.mem_span.buffer.id, []).append(descriptor)
        affine_specs: dict[str, dict[str, AffineSizeSpec]] = {name: {} for name in self.function_pool_spaces}
        for call in call_records:
            callee_plan = self.function_plans[call.callee]
            for pool in call.memory_pools:
                if pool.allocation is None:
                    continue
                callee_pool = callee_plan.memory_pool_map[pool.memory_space]
                if callee_pool.affine is not None:
                    affine_specs[pool.memory_space][pool.allocation] = AffineSizeSpec(
                        callee_pool.affine.symbol,
                        callee_pool.affine.lower_bound,
                        callee_pool.affine.upper_bound,
                        callee_pool.affine.fixed_bytes,
                        callee_pool.affine.linear_bytes,
                    )
        for physical_id, values in physical_descriptors.items():
            memory_space = values[0].mem_span.buffer.memory_space
            max_nbytes = max(value.mem_span.buffer.nbytes for value in values)
            affine_specs[memory_space][physical_id] = combine_affine_sizes(
                tuple(descriptor_affine_size(value) for value in values),
                max_nbytes,
            )
            lifetimes_by_space[memory_space].append(
                BufferLifetime(
                    physical_id,
                    max_nbytes,
                    max(value.alignment for value in values),
                    min(int(value.live_start) for value in values),
                    max(
                        max(int(value.live_end) for value in values),
                        physical_use_end.get(physical_id, 0),
                        self.completion_ends.get(physical_id, 0),
                    ),
                )
            )

        if self.completion_ends:
            from flagmega.passes.tir.bufferize.analysis.completion_lifetimes import verify_completion_capacity

            verify_completion_capacity(lifetimes_by_space, self.function_pool_spaces)
        return affine_specs

    def _allows_affine_pool(self, space: MemorySpace) -> bool:
        if space.sharing_scope is MemorySharingScope.CHIP:
            return True
        if space.sharing_scope is not MemorySharingScope.BLOCK:
            return False
        launch = self.module.metadata.get("launch_contract")
        mesh = launch.get("grid_mesh") if isinstance(launch, Mapping) else None
        if not isinstance(mesh, Mapping):
            return True
        hierarchy = tuple(int(value) for value in mesh.get("hierarchy", ()))
        levels = str(mesh.get("hierarchy_levels", ""))
        if not hierarchy or len(hierarchy) != len(levels):
            return False
        blocks = 1
        for extent, level in zip(hierarchy, levels, strict=True):
            if level == "b":
                blocks *= extent
        return blocks == 1

    def _materialize_function_pools(self, lifetimes_by_space, affine_specs, function, call_records):
        allocation_results = {}
        pool_affines = {}
        affine_placements = {}
        for name, space in self.function_pool_spaces.items():
            lifetimes = tuple(lifetimes_by_space[name])
            avoid = self.reuse_preferences.get((function.name, name), ())
            affine_outcome = (
                allocate_affine_pool(
                    lifetimes,
                    affine_specs[name],
                    space,
                    self.allocator,
                    avoid_reuse=avoid,
                    bytes_budget=self.options.barrier_bytes_budget,
                )
                if self._allows_affine_pool(space)
                else None
            )
            if affine_outcome is not None:
                pool_affine, placements, result = affine_outcome
                pool_affines[name] = pool_affine
                affine_placements.update(placements)
                allocation_results[name] = result
            else:
                allocation_results[name] = self.allocator.allocate(
                    lifetimes,
                    space,
                    avoid_reuse=avoid,
                    bytes_budget=self.options.barrier_bytes_budget,
                )

        for name, result in allocation_results.items():
            self._record_allocation(function.name, name, result)
        offsets = {
            allocation_id: offset for result in allocation_results.values() for allocation_id, offset in result.offsets
        }
        function_allocations: dict[str, list[str]] = {name: [] for name in self.function_pool_spaces}
        for memory_space, lifetimes in lifetimes_by_space.items():
            pool_affine = pool_affines.get(memory_space)
            for lifetime in lifetimes:
                placement = affine_placements.get(lifetime.id)
                nbytes = (
                    placement.size_at(pool_affine.upper_bound)
                    if placement is not None and pool_affine is not None
                    else lifetime.nbytes
                )
                allocation = PhysicalBuffer(
                    lifetime.id,
                    memory_space,
                    nbytes,
                    lifetime.alignment,
                    offsets[lifetime.id],
                    function.name,
                    lifetime.live_start,
                    lifetime.live_end,
                    lifetime.role,
                    affine=placement,
                )
                self.physical_buffers[allocation.id] = allocation
                function_allocations[memory_space].append(allocation.id)
        for buffer_id, descriptor in tuple(self.descriptors.items()):
            if descriptor.function == function.name and self._is_function_pool_storage(descriptor.storage):
                physical = self.physical_buffers[descriptor.mem_span.buffer.id]
                self.descriptors[buffer_id] = replace(
                    descriptor,
                    mem_span=MemSpan(
                        physical,
                        descriptor.mem_span.start,
                        descriptor.mem_span.size,
                    ),
                )
        resolved_calls = tuple(
            replace(
                call,
                memory_pools=tuple(
                    replace(
                        pool,
                        offset=(0 if pool.allocation is None else offsets[pool.allocation]),
                        affine=(None if pool.allocation is None else affine_placements.get(pool.allocation)),
                    )
                    for pool in call.memory_pools
                ),
            )
            for call in call_records
        )
        return allocation_results, pool_affines, function_allocations, resolved_calls

    def _plan_call(
        self,
        function,
        node,
        index,
        last_use,
        get_item_users,
        output_leaf_ids,
        function_argument_leaves,
        *,
        function_end,
        call_end=None,
    ) -> tuple[CallBufferBinding, list[BufferLifetime]]:
        callee_name = str(node.attrs["callee"])
        callee = self.module.function_map[callee_name]
        callee_plan = self.function_plans[callee_name]
        # A For's first three operands are its bounds and its body's first
        # parameter is the induction value, which the loop supplies rather
        # than the caller. Everything after that binds positionally.
        is_loop = node.op == "control.for"
        # The loop's own induction value binds the body's first formal, so it
        # is planned as a scalar the loop produces rather than a caller edge.
        induction = callee.parameters[0] if is_loop else None
        formals = tuple(callee.parameters[1:]) if is_loop else tuple(callee.parameters)
        actuals = tuple(node.inputs[3:]) if is_loop else tuple(node.inputs)
        if len(actuals) != len(formals):
            raise IRVerificationError(
                f"Call {node.id!r} passes {len(actuals)} arguments to @{callee_name}, which requires {len(formals)}.",
                stage=self.module.stage,
                node_id=node.id,
            )
        arguments, carries, actual_node_for_formal = self._bind_call_arguments(
            induction, formals, actuals, node, is_loop, function, index, last_use
        )
        alias_results, view_results, formal_to_actual = self._resolve_call_result_aliases(
            arguments, callee_name, callee_plan, actual_node_for_formal, node, last_use, index, function
        )

        actual_results, ids, formal_results = self._bind_call_results(
            callee_plan,
            node,
            is_loop,
            callee_name,
            function,
            alias_results,
            index,
            last_use,
            get_item_users,
            output_leaf_ids,
            view_results,
            function_argument_leaves,
        )
        loop_carries = []
        if is_loop:
            public_ids = []
            field_indices = _top_level_leaf_indices(node.type)
            carry_position = 0
            for ordinal, ((buffer_id, value_type, field), (_, yielded)) in enumerate(
                zip(_leaf_types(node.id, node.type), actual_results, strict=True)
            ):
                field_index = field_indices[ordinal]
                field_type = node.type.fields[field_index] if field_index is not None else node.type
                if isinstance(logical_type(field_type), RefType):
                    public_ids.append(yielded)
                    continue
                formal, initial, current, staging = carries[carry_position]
                carry_position += 1
                (public,) = self._plan_value(
                    function,
                    node.id,
                    value_type,
                    index,
                    self._field_live_end(node.id, field_index, index, last_use, get_item_users),
                    output_leaf_ids,
                    prefix=buffer_id,
                    field=field,
                    role="loop_result",
                    alignment=self.descriptors[yielded].alignment,
                    distributed_storage_kind=self.descriptors[yielded].distributed_storage_kind,
                    distributed_backing_type=self.descriptors[yielded].distributed_backing_type,
                    owner_stride_bytes=self.descriptors[yielded].owner_stride_bytes,
                )
                public_ids.append(public)
                loop_carries.append(LoopCarryBinding(formal, initial, current, staging, yielded, public))
            ids = public_ids
        self.bindings[node.id] = tuple(ids)
        lifetimes: dict[str, list[BufferLifetime]] = {name: [] for name in self.function_pool_spaces}
        # A callee's pool frame holds results the caller keeps reading after the
        # call returns.  Reserving it for the call step alone lets the caller
        # place its own buffers inside the frame, on top of data a later step
        # still reads, so the frame stays live until the last use of anything
        # the call produced.
        frame_live_end = max(
            [index, last_use.get(node.id, index)]
            + [last_use.get(user, index) for user in get_item_users.get(node.id, ())]
        )
        # Non-loop calls release scratch after completion. Pools backing
        # formal results stay live through the last use of those results.
        reuse_call_scratch = (function.name == self.module.entry and self.concurrent_programs) or not is_loop
        memory_pools = self._allocate_call_frames(
            callee_plan,
            node,
            function,
            frame_live_end,
            reuse_call_scratch,
            formal_results,
            index,
            call_end,
            callee_name,
            lifetimes,
            function_end,
        )
        return CallBufferBinding(
            node.id,
            function.name,
            callee_name,
            tuple(arguments),
            tuple(actual_results),
            memory_pools=tuple(memory_pools),
            loop_carries=tuple(loop_carries),
        ), lifetimes

    def _bind_call_arguments(self, induction, formals, actuals, node, is_loop, function, index, last_use):
        arguments = []
        carries = []
        actual_node_for_formal: dict[str, str] = {}
        if induction is not None:
            # The induction value is produced by the loop, so its formal is
            # its own actual: one scalar slot the loop writes each iteration.
            for formal in self.bindings.get(induction, ()):
                arguments.append((formal, formal))
                actual_node_for_formal[formal] = induction
        for argument_index, (formal_id, actual_id) in enumerate(zip(formals, actuals, strict=True)):
            if formal_id not in self.bindings or actual_id not in self.bindings:
                # Readonly parameter-bank storage is addressed by row access
                # inside the callee, so neither side owns a planned buffer and
                # there is nothing to bind for this argument position.
                continue
            # Keep distinct names: the pair being iterated is the whole
            # argument list, so rebinding it here would truncate the walk.
            formal_leaves = self.bindings[formal_id]
            actual_leaves = self.bindings[actual_id]
            if len(formal_leaves) != len(actual_leaves):
                raise IRVerificationError(
                    f"Call {node.id!r} argument {actual_id!r} does not match formal {formal_id!r}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            for formal, actual in zip(formal_leaves, actual_leaves, strict=True):
                self._reconcile_call_argument_storage_abi(formal, actual)
                self._verify_call_argument_physical_abi(node.id, formal, actual)
            if (
                is_loop
                and argument_index < int(node.attrs["iter_count"])
                and not isinstance(logical_type(self.module.node_map[actual_id].type), RefType)
            ):
                current_leaves = []
                for leaf_index, (formal, initial) in enumerate(zip(formal_leaves, actual_leaves, strict=True)):
                    kind = _leaf_types(actual_id, self.module.node_map[actual_id].type)[leaf_index][1]
                    descriptor = self.descriptors[formal]
                    slots = []
                    for role in ("current", "staging"):
                        (slot,) = self._plan_value(
                            function,
                            node.id,
                            kind,
                            index,
                            last_use[node.id],
                            set(),
                            prefix=f"{node.id}.carry{argument_index}.{leaf_index}.{role}",
                            role="loop_carry",
                            memory_space=self.workspace_space,
                            alignment=descriptor.alignment,
                            distributed_storage_kind=descriptor.distributed_storage_kind,
                            distributed_backing_type=descriptor.distributed_backing_type,
                            owner_stride_bytes=descriptor.owner_stride_bytes,
                        )
                        self._verify_call_argument_physical_abi(node.id, formal, slot)
                        slots.append(slot)
                    current_leaves.append(slots[0])
                    carries.append((formal, initial, *slots))
                actual_leaves = tuple(current_leaves)
            arguments.extend(zip(formal_leaves, actual_leaves, strict=True))
            actual_node_for_formal.update((formal, actual_id) for formal in formal_leaves)
        return arguments, carries, actual_node_for_formal

    def _resolve_call_result_aliases(
        self, arguments, callee_name, callee_plan, actual_node_for_formal, node, last_use, index, function
    ):
        formal_to_actual = dict(arguments)
        alias_results = {}
        readonly_views = self.readonly_result_views[callee_name]
        view_results = set()
        for result, parameter in callee_plan.result_aliases:
            actual = formal_to_actual[parameter]
            descriptor = self.descriptors[actual]
            actual_node = actual_node_for_formal[parameter]
            readonly_view = (result, parameter) in readonly_views
            if readonly_view:
                view_results.add(result)
            identity_passthrough = result == parameter or readonly_view
            if (
                not identity_passthrough
                and descriptor.storage not in {"parameter", "state"}
                and not self._is_function_pool_storage(descriptor.storage)
            ):
                raise IRVerificationError(
                    f"Call {node.id!r} passes non-writable {descriptor.storage} buffer "
                    f"{actual!r} to destructive result/formal alias {result!r}->{parameter!r}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            if (
                not identity_passthrough
                and descriptor.storage != "state"
                and last_use.get(actual_node) != index
                # Concurrent entry lifetimes deliberately extend to the
                # final join for allocation. A callee's chosen destructive
                # alias instead carries the all-call-sites ownership proof,
                # including every unordered DAG reader. Do not confuse that
                # conservative allocation interval with observable reads.
                and not (
                    function.name == self.module.entry
                    and self.concurrent_programs
                    and self.descriptors[parameter].mem_span.buffer.id not in self.non_consumable_physical_buffers
                )
            ):
                raise IRVerificationError(
                    f"Call {node.id!r} cannot overwrite still-live argument {actual_node!r}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            alias_results[result] = actual
        return alias_results, view_results, formal_to_actual

    def _bind_call_results(
        self,
        callee_plan,
        node,
        is_loop,
        callee_name,
        function,
        alias_results,
        index,
        last_use,
        get_item_users,
        output_leaf_ids,
        view_results,
        function_argument_leaves,
    ):
        actual_results = []
        ids = []
        formal_results = [value for _, values in callee_plan.outputs for value in values]
        result_leaves = _leaf_types(node.id + ".yield" if is_loop else node.id, node.type)
        result_top_fields = _top_level_leaf_indices(node.type)
        if len(formal_results) != len(result_leaves):
            raise IRVerificationError(
                f"Call {node.id!r} result arity does not match @{callee_name}.",
                stage=self.module.stage,
                node_id=node.id,
            )
        bank_gather = False
        if self.expert_bank is not None and function.name == self.module.entry and not is_loop:
            from flagmega.passes.tir.bufferize.analysis.call_accesses import outlined_routed_stage

            stage = outlined_routed_stage(self.module, callee_plan)
            bank_gather = stage is not None and stage[0] == "gather"
        for ordinal, ((buffer_id, value_type, field), formal_result) in enumerate(
            zip(result_leaves, formal_results, strict=True)
        ):
            alias = alias_results.get(formal_result)
            # A constant returned by the callee is already materialized in
            # the module's immutable pool. No kernel writes a caller-owned
            # result for it. Preserve that allocation as the call binding,
            # just as an identity result preserves its actual parameter.
            if alias is None and self.descriptors[formal_result].storage == self.rdata_space.name:
                alias = formal_result
            # Distinct output leaves may expose the same produced storage,
            # including a tuple leaf and its sharded/reshaped view.  The
            # callee writes one span, so instantiate that span only once per
            # invocation.  Result/parameter aliases alone do not describe
            # this relation: neither output has to alias a parameter.
            result_view = None
            if alias is None:
                result_span = self.descriptors[formal_result].mem_span
                result_view = next(
                    (
                        actual
                        for formal, actual in actual_results
                        if result_span.must_alias(self.descriptors[formal].mem_span)
                    ),
                    None,
                )
                alias = result_view
            field_index = result_top_fields[ordinal]
            live_end = (
                self._field_live_end(node.id, field_index, index, last_use, get_item_users)
                if field_index is not None
                else last_use[node.id]
            )
            if bank_gather:
                planned = (self._bind_expert_bank_root(function, buffer_id, value_type, "stage_base"),)
            elif alias is not None and _descriptor_matches_type(self.descriptors[alias], value_type):
                planned = (alias,)
            else:
                planned = self._plan_value(
                    function,
                    node.id,
                    value_type,
                    index,
                    live_end,
                    set() if is_loop else output_leaf_ids,
                    prefix=buffer_id,
                    field=field,
                    alias=alias,
                    reinterpret=formal_result in view_results or result_view is not None,
                    alias_kind=(
                        AliasKind.VIEW
                        if formal_result in view_results or result_view is not None
                        else AliasKind.RESULT
                        if alias is not None
                        else None
                    ),
                    role=(
                        "function_argument"
                        if ordinal in function_argument_leaves.get(node.id, ())
                        else "call_result_alias"
                        if alias is not None
                        else None
                    ),
                    memory_space=(None if result_view is not None else self._temporary_memory_space(node)),
                    alignment=(self.descriptors[formal_result].alignment if alias is None else None),
                    distributed_storage_kind=(self.descriptors[formal_result].distributed_storage_kind),
                    distributed_backing_type=(self.descriptors[formal_result].distributed_backing_type),
                    owner_stride_bytes=(self.descriptors[formal_result].owner_stride_bytes if alias is None else None),
                )
            ids.extend(planned)
            if len(planned) != 1:
                raise IRVerificationError("Nested call result ABI leaves are not supported.")
            self._verify_call_argument_physical_abi(node.id, formal_result, planned[0])
            actual_results.append((formal_result, planned[0]))
        return actual_results, ids, formal_results

    def _allocate_call_frames(
        self,
        callee_plan,
        node,
        function,
        frame_live_end,
        reuse_call_scratch,
        formal_results,
        index,
        call_end,
        callee_name,
        lifetimes,
        function_end,
    ):
        memory_pools = []
        for pool in callee_plan.memory_pools:
            if not pool.requires_binding:
                continue
            if pool.memory_space not in self.function_pool_spaces:
                raise IRVerificationError(
                    f"Call {node.id!r} requires unavailable function memory space {pool.memory_space!r}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            allocation = f"callframe:{function.name}:{node.id}:{pool.memory_space}"
            pool_live_end = frame_live_end
            if reuse_call_scratch:
                holds_result = any(
                    self.descriptors[result].mem_span.buffer.memory_space == pool.memory_space
                    for result in formal_results
                )
                pool_live_end = max(index if call_end is None else call_end, frame_live_end if holds_result else index)
            persistent = pool.memory_space in self.persistent_workspace_spaces.get(callee_name, ())
            if persistent:
                # An entry-lived child must remain outside every invocation
                # allocation in each enclosing function, even between calls.
                self.persistent_workspace_spaces.setdefault(function.name, set()).add(pool.memory_space)
            lifetimes[pool.memory_space].append(
                BufferLifetime(
                    allocation,
                    pool.scope_bytes,
                    pool.alignment,
                    0 if persistent else index,
                    function_end if persistent else pool_live_end,
                    "call_memory_pool",
                )
            )
            memory_pools.append(
                CallMemoryPoolBinding(
                    pool.memory_space,
                    allocation,
                    0,
                    pool.scope_bytes,
                )
            )
        return memory_pools

    def _verify_call_argument_physical_abi(
        self,
        call_id: str,
        formal_id: str,
        actual_id: str,
    ) -> None:
        """Require caller storage to match the callee's pointer interpretation."""

        formal = self.descriptors[formal_id]
        actual = self.descriptors[actual_id]
        if (
            formal.dtype != actual.dtype
            or formal.shape != actual.shape
            or formal.strides != actual.strides
            or formal.distributed_type != actual.distributed_type
            or formal.distributed_storage_kind is not actual.distributed_storage_kind
            or formal.distributed_backing_type != actual.distributed_backing_type
            or formal.component_stride_bytes != actual.component_stride_bytes
        ):
            raise IRVerificationError(
                f"Call {call_id!r} actual buffer {actual_id!r} does not match "
                f"formal buffer {formal_id!r} physical ABI "
                "(dtype/shape/stride/distribution/storage kind/backing).",
                stage=self.module.stage,
                node_id=call_id,
            )

    def _plan_value(
        self,
        function,
        source_node,
        value_type,
        live_start,
        live_end,
        output_leaf_ids,
        *,
        prefix,
        field=None,
        alias=None,
        alignment=None,
        role=None,
        reinterpret=False,
        alias_kind=None,
        distributed_storage_kind=None,
        distributed_backing_type=None,
        owner_stride_bytes=None,
        memory_space: MemorySpace | None = None,
    ) -> tuple[str, ...]:
        # Each leaf of an aggregate is its own buffer with its own declared
        # contract. Resolving the requirement per leaf below keeps a strict
        # field from padding the per-owner stride of its siblings.
        requested_alignment = int(alignment or 1)
        leaves = _leaf_types(prefix, value_type)
        if alias is not None and len(leaves) != 1:
            # Ref aliases are already flattened by _ref_alias.
            if isinstance(alias, tuple) and len(alias) == len(leaves):
                result = []
                for leaf, source in zip(leaves, alias, strict=True):
                    result.extend(
                        self._plan_value(
                            function,
                            source_node,
                            leaf[1],
                            live_start,
                            live_end,
                            output_leaf_ids,
                            prefix=leaf[0],
                            field=leaf[2],
                            alias=source,
                            alignment=requested_alignment,
                            role=role,
                            reinterpret=reinterpret,
                            alias_kind=alias_kind,
                            distributed_storage_kind=distributed_storage_kind,
                            distributed_backing_type=distributed_backing_type,
                            owner_stride_bytes=owner_stride_bytes,
                            memory_space=memory_space,
                        )
                    )
                return tuple(result)
            raise IRVerificationError(f"Alias arity mismatch for value {prefix!r}.")
        result = []
        for buffer_id, tensor_type, leaf_field in leaves:
            alignment = max(
                requested_alignment,
                self._required_alignment(source_node, leaf=buffer_id),
            )
            shape = _maximum_shape(tensor_type, self.module.stage, source_node)
            is_output = buffer_id in output_leaf_ids
            if alias is not None:
                source = self.descriptors[str(alias)]
                if memory_space is not None and source.storage != memory_space.name:
                    raise IRVerificationError(
                        f"Alias {buffer_id!r} requests memory space "
                        f"{memory_space.name!r}, but its source is in "
                        f"{source.storage!r}.",
                        stage=self.module.stage,
                        node_id=source_node,
                    )
                if is_output and self._is_function_pool_storage(source.storage):
                    self._promote_workspace_alias_group_to_result(function, source, buffer_id)
                    source = self.descriptors[str(alias)]
                    if role == "sharded_view":
                        # Publication may replace a private replica by a
                        # canonical caller allocation. Resolve this view
                        # against the promoted source, not its former pool.
                        distributed_storage_kind, distributed_backing_type = self._ensure_sharded_view_backing(
                            source.id, source_node
                        )
                target_tensor = _tensor_type(tensor_type)
                if reinterpret and source.distributed_backing_type is not None:
                    # A coarser shard backing names axes of the source type.
                    # Reshape/Bitcast may change those axes and element bytes;
                    # expose canonical coordinates for the whole alias group
                    # rather than dropping the backing and shrinking the span.
                    self._promote_alias_group_to_canonical(source.id, source_node)
                    source = self.descriptors[str(alias)]
                    distributed_storage_kind = DistributedBufferStorageKind.CANONICAL_GLOBAL
                    distributed_backing_type = None
                # A view never changes physical storage. In particular, a
                # sharded coordinate view over a canonical parameter/rdata
                # buffer remains canonical-global; compact-per-owner storage
                # is created only by an allocating producer.
                target_kind = (
                    source.distributed_storage_kind
                    if distributed_storage_kind is None
                    else DistributedBufferStorageKind(distributed_storage_kind)
                )
                target_backing_type = distributed_backing_type
                if (
                    target_backing_type is None
                    and not reinterpret
                    and isinstance(tensor_type, DistributedType)
                    and tensor_type == source.distributed_type
                    and not target_kind.exposes_logical_coordinates
                ):
                    target_backing_type = source.distributed_backing_type
                # Equal semantic and storage types have identical owner origins
                # and component extents. Retaining an identity parent would
                # mislabel direct local storage as a refined shard ABI, even
                # though no parent-coordinate adjustment is required.
                if target_backing_type == tensor_type:
                    target_backing_type = None
                target_component_shape = _component_shape(
                    tensor_type,
                    shape,
                    target_kind,
                    distributed_backing_type=target_backing_type,
                )
                target_nbytes = _component_nbytes(
                    tensor_type,
                    shape,
                    target_kind,
                    distributed_backing_type=target_backing_type,
                )
                if (
                    source.nbytes != target_nbytes
                    or (
                        not reinterpret
                        and (
                            source.dtype != target_tensor.dtype
                            or source.shape != shape
                            or source.strides != _dense_strides(target_component_shape)
                        )
                    )
                    or (
                        target_kind
                        in {
                            DistributedBufferStorageKind.COMPACT_PER_OWNER,
                            DistributedBufferStorageKind.COMPACT_PER_CHIP,
                        }
                        and source.distributed_storage_kind
                        not in {
                            DistributedBufferStorageKind.COMPACT_PER_OWNER,
                            DistributedBufferStorageKind.COMPACT_PER_CHIP,
                        }
                    )
                ):
                    raise IRVerificationError(
                        f"Alias {buffer_id!r} is physically incompatible with {source.id!r}.",
                        stage=self.module.stage,
                        node_id=source_node,
                    )
                result.append(
                    self._add_descriptor(
                        buffer_id,
                        tensor_type,
                        shape,
                        source.storage,
                        source_node,
                        field=leaf_field if leaf_field is not None else field,
                        alias_of=source.id,
                        physical_id=source.physical_id,
                        # A runtime-indexed parent (a parameter-bank row) has no
                        # fixed byte offset; carry its symbolic start instead.
                        byte_offset=(
                            source.mem_span.start if not source.mem_span.start.is_fixed else source.byte_offset
                        ),
                        offset=(0 if not source.mem_span.start.is_fixed else source.offset),
                        live_start=live_start if self._is_function_pool_storage(source.storage) else None,
                        live_end=live_end if self._is_function_pool_storage(source.storage) else None,
                        function=function.name,
                        role=role or "alias",
                        alignment=alignment,
                        distributed_storage_kind=target_kind,
                        distributed_backing_type=target_backing_type,
                        owner_stride_bytes=source.owner_stride_bytes,
                        offset_bindings=source.offset_bindings,
                        alias_kind=alias_kind,
                    )
                )
                continue
            selected_space = memory_space or self.workspace_space
            storage = (
                "output"
                if is_output and function.name == self.module.entry
                else ("return" if is_output else selected_space.name)
            )
            physical_id = (
                f"external:{function.name}:result:{buffer_id}"
                if storage in {"output", "return"}
                else self._new_physical(selected_space.name)
            )
            result.append(
                self._add_descriptor(
                    buffer_id,
                    tensor_type,
                    shape,
                    storage,
                    source_node,
                    field=leaf_field if leaf_field is not None else field,
                    physical_id=physical_id,
                    live_start=live_start if self._is_function_pool_storage(storage) else None,
                    live_end=live_end if self._is_function_pool_storage(storage) else None,
                    function=function.name,
                    role=role or ("function_result" if is_output else "temporary"),
                    alignment=alignment,
                    distributed_storage_kind=distributed_storage_kind,
                    distributed_backing_type=distributed_backing_type,
                    owner_stride_bytes=owner_stride_bytes,
                )
            )
        return tuple(result)

    def _semantic_op(self, node):
        if node.op == "tir.kernel":
            return str(node.attrs.get("semantic_op", ""))
        if node.op == "tir.call":
            from flagmega.ir.tir import kernel_dispatch_of

            function = self.module.kernel_callable_map.get(str(node.attrs.get("callee", "")))
            if function is not None:
                dispatch = kernel_dispatch_of(function)
                return "" if dispatch is None else dispatch.semantic_op
        return node.op

    def _plan_bank_row(self, function, node, live_start, live_end):
        """Resolve constants exactly; retain the supported loop-row ABI.

        The group members are contiguous and identically typed, so a runtime
        row index is a byte stride away. Codegen reads the row index from the
        loop and applies that stride; recording the group identity here is
        what lets it do so.
        """
        bank_id = self._bank_of_value(node.inputs[0])
        if bank_id is None:
            raise IRVerificationError(
                f"Bank row {node.id!r} does not resolve to parameter-bank storage.",
                stage=self.module.stage,
                node_id=node.id,
            )
        members = self.bank_group_members.get(bank_id, {})
        schema = self.module.node_map[bank_id].attrs["schema"]
        from flagmega.passes.tir.bufferize.analysis.bank_indexing import bank_row_index

        selected_row = bank_row_index(self.module, function, node, bank_id)
        row_types = {
            index: value for index, value in enumerate(node.type.fields if hasattr(node.type, "fields") else ())
        }
        ids: list[str] = []
        for index, field in enumerate(schema.fields):
            leaves = members.get(index)
            if leaves is not None and selected_row is not None:
                leaves = tuple(self.bank_group_rows[bank_id][index][selected_row])
            if leaves is None:
                # A literal field, or one whose transform was absorbed into a
                # fused field, has no stored rows. Plan it at the type the row
                # declares so the value binding still matches its IR type.
                declared = row_types.get(index, field.type)
                # A row view is consumed by a later call, so its storage must
                # stay live until that last use.  Planning it at [0, 0] lets a
                # callee's pool frame overlap bytes the call itself still
                # reads, which corrupts the row during the call.
                ids.extend(
                    self._plan_value(
                        function,
                        f"{node.id}.{index}",
                        declared,
                        live_start,
                        live_end,
                        frozenset(),
                        prefix=f"{node.id}.{index}",
                    )
                )
                continue
            for leaf_index, source_id in enumerate(leaves):
                source = self.descriptors[source_id]
                buffer_id = f"{node.id}.{index}" + (f".{leaf_index}" if len(leaves) > 1 else "")
                view = source.subview(
                    buffer_id,
                    dtype=source.dtype,
                    shape=source.shape,
                    strides=source.strides,
                    byte_offset=0,
                    byte_size=source.nbytes,
                    source_node=node.id,
                    role="parameter_bank_row",
                    logical_shape=source.logical_shape,
                )
                self.descriptors[buffer_id] = view
                self.alias_analysis.add_alias(
                    buffer_id, source_id, byte_offset=0, nbytes=source.nbytes, kind=AliasKind.VIEW
                )
                ids.append(buffer_id)
        return tuple(ids)

    def _bank_of_value(self, value_id):
        node = self.module.node_map.get(value_id)
        if node is None:
            return None
        if node.op in {"builtin.parameter_bank", "tir.parameter_bank"}:
            return node.id
        for owner in self.module.nodes:
            if owner.op != "control.for":
                continue
            region = self.module.function_map.get(str(owner.attrs.get("callee", "")))
            if region is None:
                continue
            for parameter, actual in zip(region.parameters[1:], owner.inputs[3:], strict=True):
                if parameter == value_id:
                    return self._bank_of_value(actual)
        return None

    def _parameter_bank_rdata_nodes(self):
        """Synthesize one readonly member per bank row and field."""
        from flagmega.ir.core.model import Node

        result = []
        for node in self.module.nodes:
            if node.op not in {"builtin.parameter_bank", "tir.parameter_bank"}:
                continue
            schema = node.attrs["schema"]
            rows = node.attrs["rows"]
            source = str(node.attrs["source"])
            # Only a field some row projection actually reads needs storage.
            # A field whose transform was absorbed into a fused one is dead,
            # and giving it rdata would claim the same checkpoint tensor twice.
            consumed = self._consumed_bank_field_indices(node.id)
            canonical_fields = self._canonical_bank_field_indices(node.id)
            consumed_types = self._consumed_bank_field_types(node.id)
            for index, field in enumerate(schema.fields):
                if field.transform != "checkpoint" or index not in consumed:
                    continue
                for row_index, row in enumerate(rows):
                    keys = row[index] if isinstance(row[index], tuple) else (row[index],)
                    # A fused field is one physical buffer per row: the
                    # program concatenates its parts offline, so storage holds
                    # the fused result, not the individual sources.
                    entries = (
                        tuple(zip(keys, field.stored_types, strict=True)) if len(keys) == 1 else ((keys, field.type),)
                    )
                    for _part, (key, stored) in enumerate(entries):
                        suffix = ""
                        # One stored source keeps the type its row projection
                        # is consumed at, including any distribution, so the
                        # projection aliases the member directly; a fused
                        # field keeps each part's own stored type.
                        member_type = consumed_types.get(index, stored)
                        result.append(
                            Node(
                                f"{node.id}.{field.name}{suffix}.row{row_index}",
                                "builtin.weight",
                                (),
                                member_type,
                                attrs={
                                    "name": key if isinstance(key, str) else key[0],
                                    "source": source,
                                    "key": key if isinstance(key, str) else key[0],
                                    **({} if isinstance(key, str) else {"fused_keys": tuple(key)}),
                                },
                                metadata={
                                    "parameter_bank": node.id,
                                    "bank_field": field.name,
                                    "bank_field_index": index,
                                    "bank_row": row_index,
                                    "canonical_global": ("true" if index in canonical_fields else "false"),
                                    "rdata_group": {
                                        "name": f"{node.id}.{field.name}{suffix}",
                                        "index": row_index,
                                        "count": len(rows),
                                    },
                                },
                            )
                        )
        return tuple(result)

    def _requires_canonical_global(self, node, value_type) -> bool:
        """Whether an rdata root must expose module-global coordinates.

        A parameter-bank row is selected at runtime, so every consumer
        addresses it from the module-global base instead of a shard-local
        origin. That holds whether or not the stored member itself carries a
        distribution, which is why this is checked before the distributed
        storage-kind rules.
        """
        if not isinstance(value_type, DistributedType):
            # An undistributed root already exposes its whole allocation;
            # canonical-global is only representable for distributed storage.
            return False
        return node.id in self.canonical_global_values or str(node.metadata.get("canonical_global", "")) == "true"

    def _consumed_bank_field_types(self, bank_id: str) -> dict:
        """Return the type each field's row projection is consumed at.

        AutoDistributed gives a projection its own distributed type while the
        schema records the logical one. Storage must match the consumer so a
        row access can alias the member without a physical conversion.
        """
        banks = {bank_id}
        for node in self.module.nodes:
            if node.op != "control.for":
                continue
            region = self.module.function_map.get(str(node.attrs.get("callee", "")))
            if region is None:
                continue
            for parameter, actual in zip(region.parameters[1:], node.inputs[3:], strict=True):
                if actual in banks:
                    banks.add(parameter)
        rows = {
            node.id
            for node in self.module.nodes
            if node.op in {"control.bank_get", "tir.bank_get"} and node.inputs[0] in banks
        }
        return {
            int(node.attrs["index"]): node.type
            for node in self.module.nodes
            if node.op == "builtin.get_item" and node.inputs and node.inputs[0] in rows
        }

    def _canonical_bank_field_indices(self, bank_id: str) -> frozenset[int]:
        """Return the field indices whose row projection needs a global base.

        A row is selected at runtime, so every consumer addresses it from the
        module-global rdata base rather than from a shard-local origin. Views
        built on such a row therefore require canonical coordinates, exactly
        as an undistributed rdata root does.
        """
        return self._consumed_bank_field_indices(bank_id)

    def _consumed_bank_field_indices(self, bank_id: str) -> frozenset[int]:
        """Return the field indices read through this bank's row accesses."""
        banks = {bank_id}
        for node in self.module.nodes:
            if node.op != "control.for":
                continue
            region = self.module.function_map.get(str(node.attrs.get("callee", "")))
            if region is None:
                continue
            for parameter, actual in zip(region.parameters[1:], node.inputs[3:], strict=True):
                if actual in banks:
                    banks.add(parameter)
        rows = {
            node.id
            for node in self.module.nodes
            if node.op in {"control.bank_get", "tir.bank_get"} and node.inputs[0] in banks
        }
        return frozenset(
            int(node.attrs["index"])
            for node in self.module.nodes
            if node.op == "builtin.get_item" and node.inputs and node.inputs[0] in rows
        )

    @staticmethod
    def _rdata_key(node):
        return (
            node.id
            if node.op == "builtin.const_asset"
            else str(node.attrs.get("key", node.attrs.get("weight_key", node.id)))
        )


def plan_buffers(
    module: IRModule,
    *,
    alignment: int = 256,
    options: BufferizationOptions | None = None,
    allocation_session: AllocationSession | None = None,
) -> BufferPlan:
    from flagmega.passes.tir.bufferize.allocators.reuse_preferences import (
        collect_reuse_preferences,
        dominates_memory_schedule,
    )

    resolved_options = options or BufferizationOptions.generic(alignment=alignment)
    session = allocation_session or AllocationSession(resolved_options)
    baseline = BufferPlanner(module, resolved_options, allocation_session=session).run()
    if resolved_options.optimization_level == "fast":
        return baseline
    from flagmega.passes.tir.bufferize.analysis.completion_lifetimes import (
        CompletionCapacityUnavailableError,
        completion_lifetime_ends,
    )

    best = baseline
    completion_ends = {}
    seen = []
    for include_chip_local in (False, True):
        proposed_ends = completion_lifetime_ends(module, baseline, include_chip_local=include_chip_local)
        if not proposed_ends or proposed_ends in seen:
            continue
        seen.append(proposed_ends)
        try:
            proposal = BufferPlanner(
                module, resolved_options, allocation_session=session, completion_ends=proposed_ends
            ).run()
        except CompletionCapacityUnavailableError as error:
            import logging

            logging.getLogger(__name__).debug("Completion-lifetime proposal not generated: %s", error)
        else:
            if dominates_memory_schedule(
                module, proposal, best, pool_baseline=baseline, bytes_budget=resolved_options.barrier_bytes_budget
            ):
                best = proposal
                completion_ends = proposed_ends
    preferences = collect_reuse_preferences(module, best)
    if not preferences:
        return best
    # Always include the zero-spend placement. A positive local SAT budget can
    # expose new hazards or compound through callee frames; rejecting that
    # proposal must not discard an already feasible synchronization improvement.
    budget = resolved_options.barrier_bytes_budget
    local_budgets = tuple(dict.fromkeys((0, budget, budget // 2, budget // 4)))
    for _ in range(resolved_options.barrier_fixpoint_rounds):
        changed = False
        for local_budget in local_budgets:
            candidate = BufferPlanner(
                module,
                replace(resolved_options, barrier_bytes_budget=local_budget),
                reuse_preferences=preferences,
                allocation_session=session,
                completion_ends=completion_ends,
            ).run()
            # The original pool sizes define an absolute cap across all rounds.
            # Compare actual entry rendezvous, including composed callee costs;
            # allocation preferences alone are not a synchronization proof.
            if dominates_memory_schedule(
                module,
                candidate,
                best,
                bytes_budget=budget,
                pool_baseline=baseline,
            ):
                best = candidate
            # Even a rejected layout is a counterexample: relocation can expose
            # a different real reuse hazard. Retain its pairs for the next solve
            # while retaining only verified, globally feasible improvements.
            collected = collect_reuse_preferences(module, candidate)
            updated = {
                key: tuple(sorted(set(preferences.get(key, ())) | set(collected.get(key, ()))))
                for key in sorted(preferences.keys() | collected.keys())
            }
            changed |= updated != preferences
            preferences = updated
        if not changed:
            break
    return best


def _is_parameter_bank(value_type) -> bool:
    """Return whether a type is readonly parameter-bank storage."""
    return isinstance(value_type, RefType) and value_type.name == "parameter_bank"
